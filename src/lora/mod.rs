//! The LoRA of Incubator: LoRALinear, targets and layer filters, the TIE/mask claim
//! and the masked delta over base-claim (magnitude-mask), the witness-gated expert LoRA, PEFT
//! safetensors IO and the offline TIES/priority merge (port of the Python reference).
//!
//! Everything here is the CPU F32 reference: the shape every Vulkan kernel is read against. `Mat` is a plain row-major F32
//! matrix, defined once here for the module; trainer-core's device tensor replaces it at the kernel seam.

pub mod expert;
pub mod gguf;
pub mod linear;
pub mod mask;
pub mod peft;
pub mod targets;
pub mod ties;

pub use expert::{
    ExpertLoraSet, ExpertShape, ExpertWitness, FormBody, ProjWriter,
    SharedAExpertLora, SharedAProj,
};
pub use linear::{Dtype, LoraGrads, LoraLinear};
pub use mask::{
    keep_unless_new, mask_grad, round_claim, Claim, ClaimKind, ClaimStack, GoldenClaim, Held, KeepUnlessNew, MaskedLora,
    CLAIM_DENSITY, BASE_CLAIM_SHA256_PREFIX,
};
pub use peft::{PeftAdapter, PeftConfig};
pub use targets::{
    canonical_tml, gguf_name, hf_name, hf_short_name, parse_layers, parse_targets, parse_targets_extended,
    resolve_module, resolve_module_for_layers, tml_name, Proj, Targets, EXTENDED_NAME_TABLE, NAME_TABLE,
};
pub use ties::{claim_mask, exclusive_merge, ties, MergeRow};

use thiserror::Error;

#[derive(Debug, Error)]
pub enum LoraError {
    #[error("io {path}: {source}")]
    Io { path: String, source: std::io::Error },
    #[error("safetensors {0}")]
    Safetensors(String),
    #[error("json {0}")]
    Json(String),
    #[error("shape {0}")]
    Shape(String),
    #[error("spec {0}")]
    Spec(String),
    #[error("refused: {0}")]
    Refused(String),
    /// a module base-claim wears, held on a stack that does not carry base-claim's claim on it: the earlier teaching's
    /// coordinates would read as free (magnitude-mask, preserve-prior-weights). Refused, never held.
    #[error("golden unclaimed: {0} is a base-claim module and the stack carries no base-claim claim on it")]
    GoldenUnclaimed(String),
    /// a base-claim module on a stack whose Golden claim on it is another keep's (its sha is not base-claim's): that keep's
    /// claim is not base-claim's coordinates, and a new adapter folded under it would write the model's. Refused by name.
    #[error("not base-claim: {module} is a base-claim module and its Golden claim is {who} (sha256 {sha256}), not base-claim ({golden})")]
    ClaimMismatch { module: String, who: String, sha256: String, golden: String },
}

pub type Result<T> = std::result::Result<T, LoraError>;

pub(crate) fn io_err(path: &std::path::Path) -> impl FnOnce(std::io::Error) -> LoraError + '_ {
    move |source| LoraError::Io { path: path.display().to_string(), source }
}

/// A row-major F32 matrix: `rows` x `cols`.
#[derive(Clone, Debug, PartialEq)]
pub struct Mat {
    pub rows: usize,
    pub cols: usize,
    pub data: Vec<f32>,
}

impl Mat {
    pub fn zeros(rows: usize, cols: usize) -> Self {
        Mat { rows, cols, data: vec![0.0; rows * cols] }
    }

    pub fn from_vec(rows: usize, cols: usize, data: Vec<f32>) -> Result<Self> {
        if data.len() != rows * cols {
            return Err(LoraError::Shape(format!("{} values for [{rows}, {cols}]", data.len())));
        }
        Ok(Mat { rows, cols, data })
    }

    pub fn numel(&self) -> usize {
        self.data.len()
    }

    #[inline]
    pub fn at(&self, r: usize, c: usize) -> f32 {
        self.data[r * self.cols + c]
    }

    pub fn same_shape(&self, o: &Mat) -> bool {
        self.rows == o.rows && self.cols == o.cols
    }

    /// self @ o
    pub fn mm(&self, o: &Mat) -> Mat {
        assert_eq!(self.cols, o.rows, "mm [{}, {}] @ [{}, {}]", self.rows, self.cols, o.rows, o.cols);
        let mut out = Mat::zeros(self.rows, o.cols);
        for i in 0..self.rows {
            for k in 0..self.cols {
                let a = self.data[i * self.cols + k];
                if a == 0.0 {
                    continue;
                }
                let orow = &o.data[k * o.cols..(k + 1) * o.cols];
                let dst = &mut out.data[i * o.cols..(i + 1) * o.cols];
                for (d, b) in dst.iter_mut().zip(orow) {
                    *d += a * b;
                }
            }
        }
        out
    }

    /// self @ o^T
    pub fn mm_t(&self, o: &Mat) -> Mat {
        assert_eq!(self.cols, o.cols, "mm_t [{}, {}] @ [{}, {}]^T", self.rows, self.cols, o.rows, o.cols);
        let mut out = Mat::zeros(self.rows, o.rows);
        for i in 0..self.rows {
            let a = &self.data[i * self.cols..(i + 1) * self.cols];
            for j in 0..o.rows {
                let b = &o.data[j * o.cols..(j + 1) * o.cols];
                out.data[i * o.rows + j] = a.iter().zip(b).map(|(x, y)| x * y).sum();
            }
        }
        out
    }

    /// self^T @ o
    pub fn t_mm(&self, o: &Mat) -> Mat {
        assert_eq!(self.rows, o.rows, "t_mm [{}, {}]^T @ [{}, {}]", self.rows, self.cols, o.rows, o.cols);
        let mut out = Mat::zeros(self.cols, o.cols);
        for k in 0..self.rows {
            for i in 0..self.cols {
                let a = self.data[k * self.cols + i];
                if a == 0.0 {
                    continue;
                }
                let orow = &o.data[k * o.cols..(k + 1) * o.cols];
                let dst = &mut out.data[i * o.cols..(i + 1) * o.cols];
                for (d, b) in dst.iter_mut().zip(orow) {
                    *d += a * b;
                }
            }
        }
        out
    }

    pub fn scale(mut self, s: f32) -> Mat {
        self.data.iter_mut().for_each(|v| *v *= s);
        self
    }

    pub fn add(&self, o: &Mat) -> Mat {
        assert!(self.same_shape(o));
        Mat { rows: self.rows, cols: self.cols, data: self.data.iter().zip(&o.data).map(|(a, b)| a + b).collect() }
    }

    /// keep where `m` is true, 0 elsewhere
    pub fn masked(&self, m: &[bool]) -> Mat {
        assert_eq!(m.len(), self.numel());
        Mat {
            rows: self.rows,
            cols: self.cols,
            data: self.data.iter().zip(m).map(|(v, &k)| if k { *v } else { 0.0 }).collect(),
        }
    }
}

/// Python's `int(round(x))`: half to even, as the Python reference's `k = max(1, int(round(density * numel)))` reads.
pub fn round_half_even(x: f64) -> i64 {
    x.round_ties_even() as i64
}

/// A deterministic generator for adapter init (splitmix64). Torch's generator is not reproduced: the init pins the
/// distribution (kaiming-uniform, a = sqrt 5), not torch's draws.
#[derive(Clone, Debug)]
pub struct InitRng(u64);

impl InitRng {
    pub fn new(seed: u64) -> Self {
        InitRng(seed)
    }

    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// uniform in [lo, hi)
    pub fn uniform(&mut self, lo: f32, hi: f32) -> f32 {
        let u = (self.next_u64() >> 40) as f32 / (1u64 << 24) as f32;
        lo + (hi - lo) * u
    }
}

#[cfg(test)]
#[allow(dead_code)]
pub(crate) mod testutil {
    use std::path::PathBuf;

    pub fn scratch(tag: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("kith-incubator-lora-test-{}-{tag}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }
}
