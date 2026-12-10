//! Shared tape loss functions and host calibration helpers for Nano's composable head-sit layer.
//!
//! Every tape loss composes existing `core::Op` primitives (`LogSoftmax`, `SoftmaxSink`, `Concat`, `Mul`,
//! `Add`, `Scale`, `MeanRows`, `GetRows`, `Abs`), so every leg runs identically on `CpuDevice<f32>` and `VkDevice`.

use std::rc::Rc;
use std::sync::atomic::{AtomicU64, Ordering};

use anyhow::{bail, Result};

use super::blocks::{mean_all, relu_tape, sum_all, PAD_MASK};
use crate::core::{DType, Device, Op, Tape, Tensor};

static LOSS_TAG: AtomicU64 = AtomicU64::new(0);
fn next_tag() -> u64 {
    LOSS_TAG.fetch_add(1, Ordering::Relaxed)
}

/// How per-row losses are reduced to a scalar `[1]`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Reduce {
    /// Arithmetic mean over rows (`sum / B`).
    Mean,
    /// Weighted mean (`sum(w_i * l_i) / sum(w_i)`).
    MeanWeighted,
    /// Unnormalized sum (`sum(w_i * l_i)`).
    Sum,
}

/// Exact `F.binary_cross_entropy_with_logits(z, y, pos_weight=pos_w)` on the tape, `z [B, 1]` -> `[1]`.
///
/// Uses `Concat([0, z]) -> LogSoftmax` so `lp[:, 0] = log(1 - sigmoid(z))` and `lp[:, 1] = log(sigmoid(z))`
/// with full log-sum-exp numerical stability and zero new shaders.
pub fn bce_with_logits<D: Device + 'static>(
    tape: &mut Tape<D>,
    z: &Tensor,
    y: &[f64],
    row_w: Option<&[f64]>,
    pos_weight: f64,
    reduce: Reduce,
) -> Result<Tensor> {
    let b = y.len();
    if z.shape != [b, 1] && z.shape != [b] {
        bail!("bce_with_logits expects z [{b}, 1] or [{b}], got {:?}", z.shape);
    }
    let zcol = if z.shape == [b, 1] {
        z.clone()
    } else {
        tape.op(Op::Reshape { shape: Rc::from(vec![b, 1]) }, &[z])?
    };
    let tag = next_tag();
    let zeros = tape.input(&format!("loss.bce.zero.{tag}"), &[b, 1], DType::F32, &vec![0.0; b])?;
    let pair = tape.op(Op::Concat, &[&zeros, &zcol])?;
    let lp = tape.op(Op::LogSoftmax { chunk: b }, &[&pair])?;
    let denom = match (reduce, row_w) {
        (Reduce::Mean, _) => b.max(1) as f64,
        (Reduce::MeanWeighted, Some(rw)) => rw.iter().sum::<f64>().max(1e-12),
        (Reduce::MeanWeighted, None) => b.max(1) as f64,
        (Reduce::Sum, _) => 1.0,
    };
    let mut coeff = Vec::with_capacity(2 * b);
    for i in 0..b {
        let w = row_w.map(|rw| rw[i]).unwrap_or(1.0) / denom;
        coeff.push(-w * (1.0 - y[i]));
        coeff.push(-w * pos_weight * y[i]);
    }
    let wt = tape.input(&format!("loss.bce.w.{tag}"), &[b, 2], DType::F32, &coeff)?;
    let prod = tape.op(Op::Mul, &[&lp, &wt])?;
    sum_all(tape, &prod)
}

/// Exact `F.cross_entropy(z, y, weight=class_w, label_smoothing=smooth)` (with optional per-row weights) on `[B, C]`.
///
/// Matches PyTorch's weighted label-smoothing formula bit for bit:
/// `loss_i = (1 - smooth) * (-w[y_i] * lp[i, y_i]) + smooth * (-mean_c(w[c] * lp[i, c]))`,
/// normalized by `sum_i (row_w[i] * w[y_i])` (for `MeanWeighted`) or `B` (for `Mean` without class weights).
pub fn ce_logits<D: Device + 'static>(
    tape: &mut Tape<D>,
    z: &Tensor,
    y: &[usize],
    class_w: Option<&[f64]>,
    row_w: Option<&[f64]>,
    smooth: f64,
    reduce: Reduce,
) -> Result<Tensor> {
    let (b, c) = match z.shape[..] {
        [b, c] if b == y.len() && c >= 2 => (b, c),
        _ => bail!("ce_logits expects z [{}, C>=2], got {:?}", y.len(), z.shape),
    };
    if !smooth.is_finite() || !(0.0..=1.0).contains(&smooth) {
        bail!("ce_logits smooth {smooth} must be finite in [0, 1]");
    }
    if let Some(cw) = class_w {
        if cw.len() != c {
            bail!("ce_logits class_w len {} != C {c}", cw.len());
        }
        if cw.iter().any(|v| !v.is_finite() || *v < 0.0) {
            bail!("ce_logits class_w must be finite and non-negative");
        }
    }
    if let Some(rw) = row_w {
        if rw.len() != b {
            bail!("ce_logits row_w len {} != B {b}", rw.len());
        }
        if rw.iter().any(|v| !v.is_finite() || *v < 0.0) {
            bail!("ce_logits row_w must be finite and non-negative");
        }
    }
    for (i, &yi) in y.iter().enumerate() {
        if yi >= c {
            bail!("ce_logits target y[{i}]={yi} >= C {c}");
        }
    }
    let lp = tape.op(Op::LogSoftmax { chunk: b }, &[z])?;
    let denom = match reduce {
        Reduce::Sum => 1.0,
        Reduce::Mean if class_w.is_none() && row_w.is_none() => b.max(1) as f64,
        Reduce::Mean | Reduce::MeanWeighted => {
            let mut s = 0.0f64;
            for i in 0..b {
                let cw = class_w.map(|w| w[y[i]]).unwrap_or(1.0);
                let rw = row_w.map(|w| w[i]).unwrap_or(1.0);
                s += cw * rw;
            }
            s.max(1e-12)
        }
    };
    let mut coeff = vec![0.0f64; b * c];
    for i in 0..b {
        let rw = row_w.map(|w| w[i]).unwrap_or(1.0) / denom;
        let sm_scale = smooth / c as f64;
        for j in 0..c {
            let cw_j = class_w.map(|w| w[j]).unwrap_or(1.0);
            let mut w = sm_scale * cw_j;
            if j == y[i] {
                w += (1.0 - smooth) * cw_j;
            }
            coeff[i * c + j] = -rw * w;
        }
    }
    let tag = next_tag();
    let wt = tape.input(&format!("loss.ce.w.{tag}"), &[b, c], DType::F32, &coeff)?;
    let prod = tape.op(Op::Mul, &[&lp, &wt])?;
    sum_all(tape, &prod)
}

/// Masked variable-length listwise label-smoothed CE (the Python reference):
/// `z [B, nmax]`, `mask [B * nmax]` (`true` = valid rung, `false` = padded), `y [B]` target index among valid rungs.
/// Uses finite `PAD_MASK = -1e4` so masked positions contribute zero loss and zero grad without `0 * -inf = NaN`.
pub fn ce_logits_masked<D: Device + 'static>(
    tape: &mut Tape<D>,
    z: &Tensor,
    mask: &[bool],
    y: &[usize],
    row_w: Option<&[f64]>,
    smooth: f64,
    reduce: Reduce,
) -> Result<Tensor> {
    let (b, nmax) = match z.shape[..] {
        [b, nmax] if b == y.len() && nmax >= 1 => (b, nmax),
        _ => bail!("ce_logits_masked expects z [{}, nmax>=1], got {:?}", y.len(), z.shape),
    };
    if mask.len() != b * nmax {
        bail!("ce_logits_masked mask len {} != B*nmax ({})", mask.len(), b * nmax);
    }
    if !smooth.is_finite() || !(0.0..=1.0).contains(&smooth) {
        bail!("ce_logits_masked smooth {smooth} must be finite in [0, 1]");
    }
    if let Some(rw) = row_w {
        if rw.len() != b || rw.iter().any(|v| !v.is_finite() || *v < 0.0) {
            bail!("ce_logits_masked row_w invalid");
        }
    }
    let mut pad_add = Vec::with_capacity(b * nmax);
    let mut n_valid = Vec::with_capacity(b);
    for i in 0..b {
        let mut nv = 0usize;
        for r in 0..nmax {
            let valid = mask[i * nmax + r];
            pad_add.push(if valid { 0.0 } else { PAD_MASK });
            if valid {
                nv += 1;
            }
        }
        if nv == 0 {
            bail!("ce_logits_masked row {i} has 0 valid rungs");
        }
        if y[i] >= nmax || !mask[i * nmax + y[i]] {
            bail!("ce_logits_masked target y[{i}]={} is masked or >= nmax {nmax}", y[i]);
        }
        n_valid.push(nv);
    }
    let tag = next_tag();
    let mt = tape.input(&format!("loss.cem.pad.{tag}"), &[b, nmax], DType::F32, &pad_add)?;
    let zm = tape.op(Op::Add, &[z, &mt])?;
    let lp = tape.op(Op::LogSoftmax { chunk: b }, &[&zm])?;
    let denom = match (reduce, row_w) {
        (Reduce::Mean, _) => b.max(1) as f64,
        (Reduce::MeanWeighted, Some(rw)) => rw.iter().sum::<f64>().max(1e-12),
        (Reduce::MeanWeighted, None) => b.max(1) as f64,
        (Reduce::Sum, _) => 1.0,
    };
    let mut coeff = vec![0.0f64; b * nmax];
    for i in 0..b {
        let rw = row_w.map(|w| w[i]).unwrap_or(1.0) / denom;
        let sm_each = smooth / n_valid[i] as f64;
        for r in 0..nmax {
            if !mask[i * nmax + r] {
                continue;
            }
            let mut tgt = sm_each;
            if r == y[i] {
                tgt += 1.0 - smooth;
            }
            coeff[i * nmax + r] = -rw * tgt;
        }
    }
    let wt = tape.input(&format!("loss.cem.w.{tag}"), &[b, nmax], DType::F32, &coeff)?;
    let prod = tape.op(Op::Mul, &[&lp, &wt])?;
    sum_all(tape, &prod)
}

/// `mean(x^2)` on the tape (`[1]`), for L2 residual penalties (e.g. `the Python reference --l2`).
pub fn l2_mean<D: Device + 'static>(tape: &mut Tape<D>, x: &Tensor) -> Result<Tensor> {
    let sq = tape.op(Op::Mul, &[x, x])?;
    mean_all(tape, &sq)
}

/// `mean((a - b)^2)` on the tape (`[1]`).
pub fn mse<D: Device + 'static>(tape: &mut Tape<D>, a: &Tensor, b: &Tensor) -> Result<Tensor> {
    let nb = tape.op(Op::Scale(-1.0), &[b])?;
    let diff = tape.op(Op::Add, &[a, &nb])?;
    l2_mean(tape, &diff)
}

/// Expected rung `softmax(z) @ rung_vals` on `[B, C]` -> `[B, 1]`.
pub fn expected_rung<D: Device + 'static>(tape: &mut Tape<D>, z: &Tensor, rung_vals: &[f64]) -> Result<Tensor> {
    let c = rung_vals.len();
    let p = tape.op(Op::SoftmaxSink, &[z])?;
    let tag = next_tag();
    let rv = tape.input(&format!("loss.rungs.{tag}"), &[c, 1], DType::F32, rung_vals)?;
    Ok(tape.op(Op::Matmul { ta: false, tb: false }, &[&p, &rv])?)
}

/// Pairwise ranking BCE (`mean(BCE((s[i] - s[j]) / tau, 1.0))`) for within-ask ranking / Spearman optimization.
/// `scores` has shape `[B, 1]`; `pairs` holds `(higher_idx, lower_idx)`.
pub fn pairwise_rank_bce<D: Device + 'static>(
    tape: &mut Tape<D>,
    scores: &Tensor,
    pairs: &[(usize, usize)],
    tau: f64,
) -> Result<Tensor> {
    if pairs.is_empty() {
        let tag = next_tag();
        return Ok(tape.input(&format!("loss.rank.zero.{tag}"), &[1], DType::F32, &[0.0])?);
    }
    let hi_ids: Rc<[u32]> = pairs.iter().map(|&(i, _)| i as u32).collect::<Vec<_>>().into();
    let lo_ids: Rc<[u32]> = pairs.iter().map(|&(_, j)| j as u32).collect::<Vec<_>>().into();
    let sh = tape.op(Op::GetRows { ids: hi_ids }, &[scores])?;
    let sl = tape.op(Op::GetRows { ids: lo_ids }, &[scores])?;
    let nsl = tape.op(Op::Scale(-1.0), &[&sl])?;
    let diff = tape.op(Op::Add, &[&sh, &nsl])?;
    let scaled = tape.op(Op::Scale(1.0 / tau.max(1e-6)), &[&diff])?;
    let ones = vec![1.0; pairs.len()];
    bce_with_logits(tape, &scaled, &ones, None, 1.0, Reduce::Mean)
}

/// Squared hinge `mean(ReLU(target - x)^2)` when `lower_bound` is true, or `mean(ReLU(x - target)^2)` when false.
/// Matches `sit_read_head` margin penalties (`kind 1` lower bound, `kind 0` upper bound).
pub fn squared_hinge<D: Device + 'static>(
    tape: &mut Tape<D>,
    x: &Tensor,
    bound: &Tensor,
    lower_bound: bool,
) -> Result<Tensor> {
    let diff = if lower_bound {
        let nx = tape.op(Op::Scale(-1.0), &[x])?;
        tape.op(Op::Add, &[bound, &nx])?
    } else {
        let nb = tape.op(Op::Scale(-1.0), &[bound])?;
        tape.op(Op::Add, &[x, &nb])?
    };
    let h = relu_tape(tape, &diff)?;
    l2_mean(tape, &h)
}

/// Host f64 BCE with logits (exact stable formula: `max(z, 0) - z*y + ln(1 + exp(-|z|))`).
pub fn host_bce_with_logits(z: f64, y: f64) -> f64 {
    z.max(0.0) - z * y + (-z.abs()).exp().ln_1p()
}

/// Host f64 log-softmax over one row.
pub fn host_log_softmax(z: &[f64]) -> Vec<f64> {
    let m = z.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let lse = m + z.iter().map(|&v| (v - m).exp()).sum::<f64>().ln();
    z.iter().map(|&v| v - lse).collect()
}

/// Host f64 softmax over one row.
pub fn host_softmax(z: &[f64]) -> Vec<f64> {
    host_log_softmax(z).into_iter().map(f64::exp).collect()
}

/// Fit scalar temperature `T > 0` minimizing BCE NLL `mean(w_i * BCE(z_i / T, y_i))` on held-out logits over `[0.05, 50.0]`.
pub fn fit_temp_bce(logits: &[f64], y: &[f64], weights: Option<&[f64]>) -> Result<f64> {
    fit_temp_bce_bounded(logits, y, weights, 0.05, 50.0)
}

/// Fit scalar temperature `T` in `[t_min, t_max]` minimizing BCE NLL `mean(w_i * BCE(z_i / T, y_i))`.
/// Returns `Ok(1.0)` on empty or identically-zero logits; returns `Err` on non-finite inputs or mismatched lengths.
pub fn fit_temp_bce_bounded(
    logits: &[f64],
    y: &[f64],
    weights: Option<&[f64]>,
    t_min: f64,
    t_max: f64,
) -> Result<f64> {
    if !(t_min.is_finite() && t_max.is_finite() && t_min > 0.0 && t_max >= t_min) {
        bail!("fit_temp_bce_bounded invalid bounds [{t_min}, {t_max}]");
    }
    if logits.len() != y.len() {
        bail!("fit_temp_bce logits len {} != y len {}", logits.len(), y.len());
    }
    if let Some(ws) = weights {
        if ws.len() != logits.len() {
            bail!("fit_temp_bce weights len {} != logits len {}", ws.len(), logits.len());
        }
        if ws.iter().any(|v| !v.is_finite() || *v < 0.0) {
            bail!("fit_temp_bce weights must be finite and non-negative");
        }
    }
    if logits.iter().any(|v| !v.is_finite()) || y.iter().any(|v| !v.is_finite()) {
        bail!("fit_temp_bce received non-finite logits or labels");
    }
    if logits.is_empty() || logits.iter().all(|&z| z == 0.0) {
        return Ok(1.0);
    }
    let eval = |log_t: f64| -> f64 {
        let inv_t = (-log_t).exp();
        let (mut num, mut den) = (0.0f64, 0.0f64);
        for i in 0..logits.len() {
            let w = weights.map(|ws| ws[i]).unwrap_or(1.0);
            num += w * host_bce_with_logits(logits[i] * inv_t, y[i]);
            den += w;
        }
        num / den.max(1e-12)
    };
    let (lo_all, hi_all, n_grid) = (t_min.ln(), t_max.ln(), 400usize);
    let mut best_k = 0usize;
    let mut best_v = f64::INFINITY;
    for k in 0..=n_grid {
        let lt = lo_all + (hi_all - lo_all) * (k as f64 / n_grid as f64);
        let v = eval(lt);
        if v < best_v {
            best_v = v;
            best_k = k;
        }
    }
    let step = (hi_all - lo_all) / n_grid as f64;
    let mut a = (lo_all + best_k as f64 * step - step).max(lo_all);
    let mut b = (lo_all + best_k as f64 * step + step).min(hi_all);
    let phi = 0.5 * (5.0f64.sqrt() - 1.0);
    let mut c = b - phi * (b - a);
    let mut d = a + phi * (b - a);
    let (mut fc, mut fd) = (eval(c), eval(d));
    for _ in 0..50 {
        if fc < fd {
            b = d;
            d = c;
            fd = fc;
            c = b - phi * (b - a);
            fc = eval(c);
        } else {
            a = c;
            c = d;
            fc = fd;
            d = a + phi * (b - a);
            fd = eval(d);
        }
    }
    Ok((0.5 * (a + b)).exp())
}

/// Fit scalar temperature `T` in `[t_min, t_max]` (e.g. `[0.25, 20.0]`) minimizing masked multi-class CE NLL
/// (the Python reference). Returns `Ok(1.0)` on empty or all-zero valid logits; `Err` on non-finite inputs.
pub fn fit_temp_ce_masked(
    logits: &[f64],
    mask: &[bool],
    y: &[usize],
    nmax: usize,
    t_min: f64,
    t_max: f64,
) -> Result<f64> {
    let b = y.len();
    if logits.len() != b * nmax || mask.len() != b * nmax {
        bail!("fit_temp_ce_masked shape mismatch: logits {} mask {} for {b}x{nmax}", logits.len(), mask.len());
    }
    if !(t_min.is_finite() && t_max.is_finite() && t_min > 0.0 && t_max >= t_min) {
        bail!("fit_temp_ce_masked invalid bounds [{t_min}, {t_max}]");
    }
    let mut all_zero = true;
    for i in 0..b {
        if y[i] >= nmax || !mask[i * nmax + y[i]] {
            bail!("fit_temp_ce_masked target y[{i}]={} invalid", y[i]);
        }
        for r in 0..nmax {
            if mask[i * nmax + r] {
                let v = logits[i * nmax + r];
                if !v.is_finite() {
                    bail!("fit_temp_ce_masked non-finite logit at ({i}, {r})");
                }
                if v != 0.0 {
                    all_zero = false;
                }
            }
        }
    }
    if b == 0 || all_zero {
        return Ok(1.0);
    }
    let eval = |log_t: f64| -> f64 {
        let inv_t = (-log_t).exp();
        let mut tot = 0.0f64;
        for i in 0..b {
            let mut vals = Vec::with_capacity(nmax);
            let mut tgt_pos = 0usize;
            for r in 0..nmax {
                if mask[i * nmax + r] {
                    if r == y[i] {
                        tgt_pos = vals.len();
                    }
                    vals.push(logits[i * nmax + r] * inv_t);
                }
            }
            tot -= host_log_softmax(&vals)[tgt_pos];
        }
        tot / b as f64
    };
    let (lo_all, hi_all, n_grid) = (t_min.ln(), t_max.ln(), 300usize);
    let mut best_k = 0usize;
    let mut best_v = f64::INFINITY;
    for k in 0..=n_grid {
        let lt = lo_all + (hi_all - lo_all) * (k as f64 / n_grid as f64);
        let v = eval(lt);
        if v < best_v {
            best_v = v;
            best_k = k;
        }
    }
    let step = (hi_all - lo_all) / n_grid as f64;
    let mut a = (lo_all + best_k as f64 * step - step).max(lo_all);
    let mut b_hi = (lo_all + best_k as f64 * step + step).min(hi_all);
    let phi = 0.5 * (5.0f64.sqrt() - 1.0);
    let mut c = b_hi - phi * (b_hi - a);
    let mut d = a + phi * (b_hi - a);
    let (mut fc, mut fd) = (eval(c), eval(d));
    for _ in 0..40 {
        if fc < fd {
            b_hi = d;
            d = c;
            fd = fc;
            c = b_hi - phi * (b_hi - a);
            fc = eval(c);
        } else {
            a = c;
            c = d;
            fc = fd;
            d = a + phi * (b_hi - a);
            fd = eval(d);
        }
    }
    Ok((0.5 * (a + b_hi)).exp())
}
