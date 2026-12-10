//! Shared tape building blocks and host feature helpers for Nano's composable head-sit layer.
//!
//! Defined once, composed across every Nano leg (`urgency`, `score_trim`, `which_tool`, `route_attr`, `lora_well`):
//! every op here already lives in `core::Op` on both `CpuDevice<f32>` and `VkDevice` (zero new shaders).

use std::rc::Rc;
use std::sync::atomic::{AtomicU64, Ordering};

use anyhow::{bail, Result};
use rand_chacha::ChaCha20Rng;

use super::attr::draw;
use super::pair::{LN_EPS, SD_CLAMP};
use crate::core::{DType, Device, Op, Tape, Tensor};

static BLOCK_TAG: AtomicU64 = AtomicU64::new(0);

/// `x @ w^T` (+ optional broadcast `b`), matching `torch.nn.Linear`.
pub fn linear<D: Device + 'static>(tape: &mut Tape<D>, x: &Tensor, w: &Tensor, b: Option<&Tensor>) -> Result<Tensor> {
    let y = tape.op(Op::Matmul { ta: false, tb: true }, &[x, w])?;
    match b {
        Some(bias) => Ok(tape.op(Op::Add, &[&y, bias])?),
        None => Ok(y),
    }
}

/// `LayerNorm(eps=1e-5) -> Linear -> GELU -> Linear`, matching `route_attr`, `choice_pair`, `noul_well`, etc.
/// `p` holds `[ln.w, ln.b, fc1.w, fc1.b, fc2.w, fc2.b]`.
pub fn mlp_ln<D: Device + 'static>(tape: &mut Tape<D>, p: &[Tensor], x: &Tensor) -> Result<Tensor> {
    if p.len() != 6 {
        bail!("mlp_ln expects 6 tensors [ln.w, ln.b, fc1.w, fc1.b, fc2.w, fc2.b], got {}", p.len());
    }
    let y = tape.op(Op::LayerNorm { eps: LN_EPS }, &[x])?;
    let y = tape.op(Op::Mul, &[&y, &p[0]])?;
    let y = tape.op(Op::Add, &[&y, &p[1]])?;
    let y = linear(tape, &y, &p[2], Some(&p[3]))?;
    let y = tape.op(Op::Gelu, &[&y])?;
    linear(tape, &y, &p[4], Some(&p[5]))
}

/// `Linear -> GELU -> Linear` (with optional dropout mask applied after GELU).
/// `p` holds `[fc1.w, fc1.b, fc2.w, fc2.b]`.
pub fn mlp_plain<D: Device + 'static>(
    tape: &mut Tape<D>,
    p: &[Tensor],
    x: &Tensor,
    drop_after_gelu: Option<&[f64]>,
) -> Result<Tensor> {
    if p.len() != 4 {
        bail!("mlp_plain expects 4 tensors [fc1.w, fc1.b, fc2.w, fc2.b], got {}", p.len());
    }
    let y = linear(tape, x, &p[0], Some(&p[1]))?;
    let mut y = tape.op(Op::Gelu, &[&y])?;
    if let Some(mask) = drop_after_gelu {
        let tag = BLOCK_TAG.fetch_add(1, Ordering::Relaxed);
        y = apply_mask(tape, &y, mask, &format!("blocks.drop.{tag}"))?;
    }
    linear(tape, &y, &p[2], Some(&p[3]))
}

/// Exact `tanh(x)` via `Op::Softcap { cap: 1.0 }` (`1.0 * tanh(x / 1.0)`).
pub fn tanh_tape<D: Device + 'static>(tape: &mut Tape<D>, x: &Tensor) -> Result<Tensor> {
    Ok(tape.op(Op::Softcap { cap: 1.0 }, &[x])?)
}

/// Exact `ReLU(x) = 0.5 * (x + |x|)` via `Op::Abs` (grad 1 for x > 0, 0 for x < 0, 0.5 at exact 0).
pub fn relu_tape<D: Device + 'static>(tape: &mut Tape<D>, x: &Tensor) -> Result<Tensor> {
    let a = tape.op(Op::Abs, &[x])?;
    let s = tape.op(Op::Add, &[x, &a])?;
    Ok(tape.op(Op::Scale(0.5), &[&s])?)
}

/// `F.normalize(x, dim=-1)` via `RmsNorm` + `Scale(1 / sqrt(d))`:
/// `RmsNorm(x) = x / sqrt((1/d) sum(x^2) + eps)` => dividing by `sqrt(d)` gives `x / sqrt(sum(x^2) + d*eps)`.
pub fn l2_normalize<D: Device + 'static>(tape: &mut Tape<D>, x: &Tensor) -> Result<Tensor> {
    let d = *x.shape.last().ok_or_else(|| anyhow::anyhow!("l2_normalize on scalar"))?;
    let y = tape.op(Op::RmsNorm { eps: 1e-24 / d.max(1) as f64 }, &[x])?;
    Ok(tape.op(Op::Scale(1.0 / (d as f64).sqrt()), &[&y])?)
}

/// Finite mask value for padded slots before Softmax / LogSoftmax (`exp(-1e4) == 0.0` in f32 without `0 * -inf = NaN`).
pub const PAD_MASK: f64 = -1e4;

/// Learned attention pool over unit-normalized token embeddings (the Python reference):
/// `e_unit [B, L, h]`, `pad_mask [B, L]` (`0.0` real, `PAD_MASK` padded), `qatt = [w [1, h], b [1]]` -> `[B, h]`.
pub fn attn_pool_embed<D: Device + 'static>(
    tape: &mut Tape<D>,
    e_unit: &Tensor,
    pad_mask: &Tensor,
    qatt_w: &Tensor,
    qatt_b: &Tensor,
) -> Result<Tensor> {
    let (b, l, h) = match e_unit.shape[..] {
        [b, l, h] => (b, l, h),
        _ => bail!("attn_pool_embed expects e_unit [B, L, h], got {:?}", e_unit.shape),
    };
    let flat = tape.op(Op::Reshape { shape: Rc::from(vec![b * l, h]) }, &[e_unit])?;
    let w = linear(tape, &flat, qatt_w, Some(qatt_b))?;
    let w = tape.op(Op::Reshape { shape: Rc::from(vec![b, l]) }, &[&w])?;
    let w = tape.op(Op::Add, &[&w, pad_mask])?;
    let att = tape.op(Op::SoftmaxSink, &[&w])?;
    let att = tape.op(Op::Reshape { shape: Rc::from(vec![b, 1, l]) }, &[&att])?;
    let pooled = tape.op(Op::Bmm { ta: false, tb: false }, &[&att, e_unit])?;
    Ok(tape.op(Op::Reshape { shape: Rc::from(vec![b, h]) }, &[&pooled])?)
}

/// Elementwise mask multiply on the tape (e.g. inverted dropout).
pub fn apply_mask<D: Device + 'static>(tape: &mut Tape<D>, x: &Tensor, mask: &[f64], name: &str) -> Result<Tensor> {
    let mt = tape.input(name, &x.shape, DType::F32, mask)?;
    Ok(tape.op(Op::Mul, &[x, &mt])?)
}

/// Broadcast z-score on the tape: `(x + neg_mu) * inv_sd`.
pub fn zscore_tape<D: Device + 'static>(tape: &mut Tape<D>, x: &Tensor, neg_mu: &Tensor, inv_sd: &Tensor) -> Result<Tensor> {
    let c = tape.op(Op::Add, &[x, neg_mu])?;
    Ok(tape.op(Op::Mul, &[&c, inv_sd])?)
}

/// Host f32 z-score matching the Python reference: `(x - mu) / sd.max(1e-4)`.
pub fn zscore_host(x: &[f32], mu: &[f32], sd: &[f32]) -> Vec<f32> {
    x.iter()
        .zip(mu)
        .zip(sd)
        .map(|((&v, &m), &s)| (v - m) / if s < SD_CLAMP { SD_CLAMP } else { s })
        .collect()
}

/// Draw an inverted dropout mask (`1/(1-p)` when kept, `0.0` when dropped) from ChaCha20.
pub fn dropout_mask(rng: &mut ChaCha20Rng, len: usize, drop_p: f64) -> Option<Vec<f64>> {
    if drop_p <= 0.0 {
        return None;
    }
    let keep_p = 1.0 - drop_p;
    let scale = 1.0 / keep_p;
    Some((0..len).map(|_| if draw(rng) < keep_p { scale } else { 0.0 }).collect())
}

/// Fit column-wise `(mean, std)` on `rows` (`N x dim`) using Bessel's correction (`N - 1`, clamped >= `1e-4`),
/// matching PyTorch's `X.mean(0)` and `X.std(0).clamp_min(1e-4)`.
pub fn fit_mean_sd(rows: &[Vec<f32>], dim: usize) -> (Vec<f32>, Vec<f32>) {
    let n = rows.len();
    if n == 0 {
        return (vec![0.0; dim], vec![1.0; dim]);
    }
    let mut sum = vec![0.0f64; dim];
    for r in rows {
        for j in 0..dim {
            sum[j] += r[j] as f64;
        }
    }
    let mu64: Vec<f64> = sum.iter().map(|&s| s / n as f64).collect();
    let mut sq = vec![0.0f64; dim];
    for r in rows {
        for j in 0..dim {
            let d = r[j] as f64 - mu64[j];
            sq[j] += d * d;
        }
    }
    let denom = if n > 1 { (n - 1) as f64 } else { 1.0 };
    let mu: Vec<f32> = mu64.iter().map(|&v| v as f32).collect();
    let sd: Vec<f32> = sq.iter().map(|&s| ((s / denom).sqrt() as f32).max(SD_CLAMP)).collect();
    (mu, sd)
}

/// `torch.nn.Linear` default Kaiming-uniform init (`bound = 1 / sqrt(fan_in)`), deterministic from ChaCha20.
pub fn kaiming_linear_init(rng: &mut ChaCha20Rng, fan_in: usize, fan_out: usize) -> (Vec<f32>, Vec<f32>) {
    let bound = 1.0 / (fan_in.max(1) as f64).sqrt();
    let w = (0..fan_out * fan_in).map(|_| ((draw(rng) * 2.0 - 1.0) * bound) as f32).collect();
    let b = (0..fan_out).map(|_| ((draw(rng) * 2.0 - 1.0) * bound) as f32).collect();
    (w, b)
}

/// Sum all elements of a tensor to `[1]` on the tape via `Reshape([n, 1]) -> MeanRows -> Scale(n)`.
pub fn sum_all<D: Device + 'static>(tape: &mut Tape<D>, x: &Tensor) -> Result<Tensor> {
    let n = x.numel();
    let col = tape.op(Op::Reshape { shape: Rc::from(vec![n, 1]) }, &[x])?;
    let m = tape.op(Op::MeanRows, &[&col])?;
    Ok(tape.op(Op::Scale(n as f64), &[&m])?)
}

/// Mean of all elements of a tensor to `[1]` on the tape via `Reshape([n, 1]) -> MeanRows`.
pub fn mean_all<D: Device + 'static>(tape: &mut Tape<D>, x: &Tensor) -> Result<Tensor> {
    let n = x.numel();
    let col = tape.op(Op::Reshape { shape: Rc::from(vec![n, 1]) }, &[x])?;
    Ok(tape.op(Op::MeanRows, &[&col])?)
}

/// Pairwise ROC-AUC matching the Python reference.
/// Returns `f64::NAN` when either class is empty.
pub fn auc(scores: &[f64], pos: &[bool]) -> f64 {
    let p: Vec<f64> = scores.iter().zip(pos).filter(|(_, &y)| y).map(|(&s, _)| s).collect();
    let n: Vec<f64> = scores.iter().zip(pos).filter(|(_, &y)| !y).map(|(&s, _)| s).collect();
    if p.is_empty() || n.is_empty() {
        return f64::NAN;
    }
    let mut hits = 0.0f64;
    for &sp in &p {
        for &sn in &n {
            if sp > sn {
                hits += 1.0;
            } else if sp == sn {
                hits += 0.5;
            }
        }
    }
    hits / (p.len() * n.len()) as f64
}
