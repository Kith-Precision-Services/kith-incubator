//! Its RoPE tables, as `NanoModel.rope()` makes them.
//!
//! ```text
//!   inv_freq = 1 / 10000 ** (arange(0, d, 2).float() / d)      in float32, then cast with the model (.to(dtype))
//!   pos      = arange(T, dtype=inv_freq.dtype)                  bf16 rounds the integers past 256
//!   freqs    = outer(pos, inv_freq); emb = cat(freqs, freqs)    each product rounded to the dtype
//!   cos, sin = emb.cos(), emb.sin()                             in the dtype
//! ```
//!
//! The body applies them as `q * cos + rotate_half(q) * sin` (rotate_half(x) = cat(-x2, x1)).

/// The dtype model weights is held in, which its tables are made in.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Dtype {
    F64,
    F32,
    BF16,
}

impl Dtype {
    /// `v` as it reads back from storage of this dtype.
    pub fn round(self, v: f64) -> f64 {
        match self {
            Dtype::F64 => v,
            Dtype::F32 => v as f32 as f64,
            Dtype::BF16 => half::bf16::from_f64(v).to_f64(),
        }
    }

    pub fn parse(s: &str) -> Option<Dtype> {
        match s {
            "float64" | "f64" => Some(Dtype::F64),
            "float32" | "f32" => Some(Dtype::F32),
            "bfloat16" | "bf16" => Some(Dtype::BF16),
            _ => None,
        }
    }
}

/// `inv_freq` at `head_dim`, made in float32 and cast to `dt`.
pub fn inv_freq(head_dim: usize, theta: f64, dt: Dtype) -> Vec<f64> {
    (0..head_dim)
        .step_by(2)
        .map(|i| {
            let e = i as f32 / head_dim as f32;
            let p = theta.powf(e as f64) as f32;
            dt.round((1.0f32 / p) as f64)
        })
        .collect()
}

/// `[T, d]` cos and sin tables, row-major.
#[derive(Clone, Debug, PartialEq)]
pub struct Tables {
    pub t: usize,
    pub d: usize,
    pub cos: Vec<f64>,
    pub sin: Vec<f64>,
}

impl Tables {
    pub fn new(t: usize, head_dim: usize, theta: f64, dt: Dtype) -> Tables {
        let inv = inv_freq(head_dim, theta, dt);
        let half = head_dim / 2;
        let (mut cos, mut sin) = (Vec::with_capacity(t * head_dim), Vec::with_capacity(t * head_dim));
        for p in 0..t {
            let pos = dt.round(p as f64);
            for j in 0..head_dim {
                // a bf16 product is made in f32 then rounded; f32 and f64 are their own
                let f = match dt {
                    Dtype::BF16 => dt.round((pos as f32 * inv[j % half] as f32) as f64),
                    Dtype::F32 => (pos as f32 * inv[j % half] as f32) as f64,
                    Dtype::F64 => pos * inv[j % half],
                };
                let (c, s) = match dt {
                    Dtype::F64 => (f.cos(), f.sin()),
                    _ => (dt.round(f.cos()), dt.round(f.sin())),
                };
                cos.push(c);
                sin.push(s);
            }
        }
        Tables { t, d: head_dim, cos, sin }
    }

    /// The first `t` rows (a shorter run reads the head of a longer table, as torch's arange does).
    pub fn head(&self, t: usize) -> (Vec<f64>, Vec<f64>) {
        self.slice(0, t)
    }

    /// Rows `start..start + len` of the precomputed RoPE tables.
    pub fn slice(&self, start: usize, len: usize) -> (Vec<f64>, Vec<f64>) {
        let end = start.checked_add(len).expect("rope table slice overflow");
        assert!(end <= self.t, "a table of {} rows read for {start}..{end}", self.t);
        (
            self.cos[start * self.d..end * self.d].to_vec(),
            self.sin[start * self.d..end * self.d].to_vec(),
        )
    }
}

/// `R [d, d]` with `x @ R = rotate_half(x) = cat(-x[d/2..], x[..d/2])`: one signed one per column, so the product is exact.
pub fn rotate_half_matrix(d: usize) -> Vec<f64> {
    let h = d / 2;
    let mut r = vec![0.0; d * d];
    for j in 0..d {
        if j < h {
            r[(j + h) * d + j] = -1.0;
        } else {
            r[(j - h) * d + j] = 1.0;
        }
    }
    r
}
