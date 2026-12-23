//! lora_well on model weights's tape (the Python reference: `lora_well`, `WELL_LORA_TARGETS`, `_well_delta`; design
//! arm B): a layered adapter beside the frozen body, never merged into it.
//!
//! ```text
//!   rooms ..... attention (qkv, o) on the upper half of its blocks, the MLP (gate, up, down) on the top four
//!   delta ..... lin(m, h) = h @ W^T + (h @ A^T @ B^T) * alpha / r          A [r, in], B [out, r]; r 16, alpha 32
//!   birth ..... B = 0 (the keep's bytes until it learns), A ~ U(+-1/sqrt(in)) (torch's kaiming_uniform_(a = sqrt 5))
//! ```
//!
//! The body sit's API (the F1 sit drives it; nothing here steps):
//!
//! ```text
//!   let well = WellLora::birth(&mut tape, &body.cfg, seed)?      (or WellLora::load from a torch lora_well state)
//!   let h = body.encode_well(&mut tape, ids, &tables, tag, Some(&well))?    [T, h], on the tape
//!   let p = pool(&mut tape, &h, Pool::Mean)?                                 [h] (its heads' input), on the tape
//!   ... the head and the loss ...; tape.backward(&loss, None)?
//!   tape.grad(&well.params["b8_qkv_A"])                                     each adapter's grad; the body has none
//!   tape.end_step()?; vk.settle()?                                         (on VkDevice with record on, as pair.rs walks)
//! ```
//!
//! A step's buffers are bumped in the device's step block, which resets only when it empties: one row forward + backward holds
//! ~15 MB a token at its shape (T 128: 1.9 GB of a block the driver caps near 4 GB), so a row is its own step; T past ~250 owes
//! the step block a reuse (a free list or a per-region reset) before it fits.
//!
//! The body is loaded frozen (`Body::load(.., trainable = false)`), so the tape walks back only from the first block with an
//! adapter: no gradient is made for a frozen weight and none flows below the adapters' lowest block. Every op here is one the
//! device tape already routes (Matmul, Scale, Add, MeanRows, GetRows): the adapter adds shapes (rank 16), no kernels.

use std::collections::BTreeMap;
use std::rc::Rc;

use anyhow::{bail, Context, Result};

use crate::core::{DType, Device, Life, Op, Tape, Tensor};
use crate::lora::linear::LoraLinear;

use super::body::Cfg;
use super::tensors::T64;

/// WELL_LORA_R, WELL_LORA_ALPHA (the Python reference)
pub const R: usize = 16;
pub const ALPHA: f64 = 32.0;

/// Layer & module scope for a `WellLora` adapter bank.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LoraScope {
    /// Legacy `WELL_LORA_TARGETS`: upper-half attention (`qkv, o` on `layers/2..layers`)
    /// plus top-4 MLP (`gate, up, down` on `layers-4..layers`).
    /// On Gemma-4 KV-shared trunks: `q, o` on KV-shared layers (`first_kv_shared..layers`).
    UpperAttn,
    /// Upper-half attention + MLP (`qkv/q, o, gate, up, down` on upper/KV-shared layers).
    UpperMlp,
    /// On Gemma-4 KV-shared trunks: up to 8 lower KV-producing layers (`q, k, v, o`) PLUS
    /// upper KV-shared layers (`q, o, gate, up, down`). On standard trunks: same as `UpperMlp`.
    FullKv,
    /// Attention (`qkv, o`) across ALL layers `0..layers`.
    AllAttn,
    /// Full attention + MLP (`qkv, o, gate, up, down`) across ALL layers `0..layers`.
    AllMlp,
}

impl LoraScope {
    pub fn parse(s: &str) -> Result<Self> {
        match s {
            "upper-attn" | "upper_attn" | "well" => Ok(Self::UpperAttn),
            "upper-mlp" | "upper_mlp" => Ok(Self::UpperMlp),
            "full-kv" | "full_kv" => Ok(Self::FullKv),
            "all-attn" | "all_attn" => Ok(Self::AllAttn),
            "all-mlp" | "all_mlp" | "all" => Ok(Self::AllMlp),
            other => bail!(
                "unknown --lora-scope {other:?} (expected upper-attn|upper-mlp|full-kv|all-attn|all-mlp)"
            ),
        }
    }

    pub fn as_str(&self) -> &'static str {
        match self {
            Self::UpperAttn => "upper-attn",
            Self::UpperMlp => "upper-mlp",
            Self::FullKv => "full-kv",
            Self::AllAttn => "all-attn",
            Self::AllMlp => "all-mlp",
        }
    }
}

/// `(block, module)` target list for an explicit `LoraScope`.
pub fn targets_for_scope(layers: usize, scope: LoraScope) -> Vec<(usize, &'static str)> {
    let mut out = Vec::new();
    match scope {
        LoraScope::UpperAttn => {
            for i in 0..layers {
                if i >= layers / 2 {
                    out.extend([(i, "qkv"), (i, "o")]);
                }
                if i + 4 >= layers {
                    out.extend([(i, "gate"), (i, "up"), (i, "down")]);
                }
            }
        }
        LoraScope::UpperMlp | LoraScope::FullKv => {
            for i in (layers / 2)..layers {
                out.extend([(i, "qkv"), (i, "o"), (i, "gate"), (i, "up"), (i, "down")]);
            }
        }
        LoraScope::AllAttn => {
            for i in 0..layers {
                out.extend([(i, "qkv"), (i, "o")]);
            }
        }
        LoraScope::AllMlp => {
            for i in 0..layers {
                out.extend([(i, "qkv"), (i, "o"), (i, "gate"), (i, "up"), (i, "down")]);
            }
        }
    }
    out
}

/// WELL_LORA_TARGETS: (block, module) in torch's order
pub fn targets(layers: usize) -> Vec<(usize, &'static str)> {
    targets_for_scope(layers, LoraScope::UpperAttn)
}

/// `_well_shape`: (in, out) of block module `m` (GQA-aware for `qkv`)
pub fn shape(cfg: &Cfg, m: &str) -> Result<(usize, usize)> {
    let (h, nd, nkv_d, f) = (
        cfg.hidden,
        cfg.heads * cfg.head_dim,
        cfg.effective_kv_heads() * cfg.head_dim,
        cfg.ffn,
    );
    Ok(match m {
        "qkv" => (h, nd + 2 * nkv_d),
        "o" => (nd, h),
        "gate" | "up" => (h, f),
        "down" => (f, h),
        _ => bail!("not a lora_well module: {m}"),
    })
}

/// Adapter parameter names (`b{i}_{m}_A`, `b{i}_{m}_B`) for an explicit `LoraScope`.
pub fn names_for_scope(layers: usize, scope: LoraScope) -> Vec<String> {
    targets_for_scope(layers, scope)
        .iter()
        .flat_map(|(i, m)| [format!("b{i}_{m}_A"), format!("b{i}_{m}_B")])
        .collect()
}

/// The adapter's parameter names, torch's ParameterDict keys in its order: `b{i}_{m}_A` then `b{i}_{m}_B` per target.
pub fn names(layers: usize) -> Vec<String> {
    names_for_scope(layers, LoraScope::UpperAttn)
}

/// Its adapter on a tape: every A and B Persistent, f32, trainable.
pub struct WellLora {
    pub r: usize,
    pub alpha: f64,
    pub params: BTreeMap<String, Tensor>,
}

impl WellLora {
    /// A first sit's adapter: B = 0, A drawn as `LoraLinear::new` draws it (torch's kaiming bound; our seeded draw, never
    /// torch's stream: a replay of a torch sit loads its A by `load`).
    pub fn birth<D: Device + 'static>(tape: &mut Tape<D>, cfg: &Cfg, seed: u64) -> Result<WellLora> {
        Self::birth_with_scope(tape, cfg, R, ALPHA, LoraScope::UpperAttn, seed)
    }

    /// Birth a layered adapter with explicit rank `r` and scaling `alpha` (`B = 0`, `A` Kaiming-uniform).
    pub fn birth_with_rank<D: Device + 'static>(
        tape: &mut Tape<D>,
        cfg: &Cfg,
        r: usize,
        alpha: f64,
        seed: u64,
    ) -> Result<WellLora> {
        Self::birth_with_scope(tape, cfg, r, alpha, LoraScope::UpperAttn, seed)
    }

    /// Birth a layered adapter with explicit rank `r`, scaling `alpha`, and layer/module `scope`.
    pub fn birth_with_scope<D: Device + 'static>(
        tape: &mut Tape<D>,
        cfg: &Cfg,
        r: usize,
        alpha: f64,
        scope: LoraScope,
        seed: u64,
    ) -> Result<WellLora> {
        if r == 0 {
            bail!("WellLora rank r must be >= 1");
        }
        if !alpha.is_finite() || alpha <= 0.0 {
            bail!("WellLora alpha must be finite > 0, got {alpha}");
        }
        let mut w = BTreeMap::new();
        for (k, (i, m)) in targets_for_scope(cfg.layers, scope).into_iter().enumerate() {
            let (fin, fout) = shape(cfg, m)?;
            let l = LoraLinear::new(format!("b{i}_{m}"), fin, fout, r, alpha as f32, seed.wrapping_add(k as u64))
                .map_err(|e| anyhow::anyhow!("{e:?}"))?;
            w.insert(format!("b{i}_{m}_A"), T64 { shape: vec![r, fin], data: l.a().data.iter().map(|&v| v as f64).collect() });
            w.insert(format!("b{i}_{m}_B"), T64 { shape: vec![fout, r], data: vec![0.0; fout * r] });
        }
        Self::load_with_scope(tape, cfg, &w, "", r, alpha, scope)
    }

    /// Its adapter from torch names (`prefix` before each, e.g. "lora_well."), each shape read against its cfg.
    pub fn load<D: Device + 'static>(tape: &mut Tape<D>, cfg: &Cfg, weights: &BTreeMap<String, T64>, prefix: &str) -> Result<WellLora> {
        Self::load_with_scope(tape, cfg, weights, prefix, R, ALPHA, LoraScope::UpperAttn)
    }

    /// Load a layered adapter at explicit rank `r` and scaling `alpha`.
    pub fn load_with_rank<D: Device + 'static>(
        tape: &mut Tape<D>,
        cfg: &Cfg,
        weights: &BTreeMap<String, T64>,
        prefix: &str,
        r: usize,
        alpha: f64,
    ) -> Result<WellLora> {
        Self::load_with_scope(tape, cfg, weights, prefix, r, alpha, LoraScope::UpperAttn)
    }

    /// Load a layered adapter at explicit rank `r`, scaling `alpha`, and layer/module `scope`.
    pub fn load_with_scope<D: Device + 'static>(
        tape: &mut Tape<D>,
        cfg: &Cfg,
        weights: &BTreeMap<String, T64>,
        prefix: &str,
        r: usize,
        alpha: f64,
        scope: LoraScope,
    ) -> Result<WellLora> {
        if r == 0 {
            bail!("WellLora rank r must be >= 1");
        }
        if !alpha.is_finite() || alpha <= 0.0 {
            bail!("WellLora alpha must be finite > 0, got {alpha}");
        }
        let mut params = BTreeMap::new();
        for (i, m) in targets_for_scope(cfg.layers, scope) {
            let (fin, fout) = shape(cfg, m)?;
            for (side, want) in [("A", vec![r, fin]), ("B", vec![fout, r])] {
                let n = format!("b{i}_{m}_{side}");
                let w = weights.get(&format!("{prefix}{n}")).with_context(|| format!("no adapter tensor {prefix}{n}"))?;
                if w.shape != want {
                    bail!("{n}: shape {:?}, arm B at r {r} says {want:?}", w.shape);
                }
                params.insert(n.clone(), tape.leaf(&format!("nano.lora_well.{n}"), &want, DType::F32, &w.data, Life::Persistent, true)?);
            }
        }
        Ok(WellLora { r, alpha, params })
    }

    /// `_well_delta`: `(x @ A^T @ B^T) * alpha / r` for block `i`'s module `m`, None where the adapter has no room there.
    pub fn delta<D: Device + 'static>(&self, tape: &mut Tape<D>, i: usize, m: &str, x: &Tensor) -> Result<Option<Tensor>> {
        let (Some(a), Some(b)) = (self.params.get(&format!("b{i}_{m}_A")), self.params.get(&format!("b{i}_{m}_B"))) else {
            return Ok(None);
        };
        let xa = tape.op(Op::Matmul { ta: false, tb: true }, &[x, a])?;
        let xab = tape.op(Op::Matmul { ta: false, tb: true }, &[&xa, b])?;
        Ok(Some(tape.op(Op::Scale(self.alpha / self.r as f64), &[&xab])?))
    }

    /// Every adapter's gradient after a backward, by name (zeros where none flowed).
    pub fn grads<D: Device + 'static>(&self, tape: &Tape<D>) -> Result<BTreeMap<String, Vec<f64>>> {
        let mut out = BTreeMap::new();
        for (n, p) in &self.params {
            let g = match tape.grad(p) {
                Some(g) => tape.read(&g)?,
                None => vec![0.0; p.shape.iter().product()],
            };
            out.insert(n.clone(), g);
        }
        Ok(out)
    }
}

/// Its heads' pools, on the tape so a loss reaches the body: the mean (`hseq.mean(dim=1)`) or the last token.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Pool {
    Mean,
    Last,
}

/// `[T, h]` -> `[h]`
pub fn pool<D: Device + 'static>(tape: &mut Tape<D>, h: &Tensor, how: Pool) -> Result<Tensor> {
    let (t, d) = match h.shape[..] {
        [t, d] => (t, d),
        _ => bail!("pool reads [T, h], got {:?}", h.shape),
    };
    Ok(match how {
        Pool::Mean => tape.op(Op::MeanRows, &[h])?,
        Pool::Last => {
            let r = tape.op(Op::GetRows { ids: Rc::from(vec![(t - 1) as u32]) }, &[h])?;
            tape.op(Op::Reshape { shape: Rc::from(vec![d]) }, &[&r])?
        }
    })
}

/// The microbenches' T (NANO_LORA_BENCH_T, comma-separated; 64,128,256,512 by default)
pub fn bench_ts() -> Vec<usize> {
    std::env::var("NANO_LORA_BENCH_T").ok().map(|v| v.split(',').filter_map(|x| x.parse().ok()).collect()).unwrap_or(vec![64, 128, 256, 512])
}
