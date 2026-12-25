// SPDX-License-Identifier: Apache-2.0
//! Clean-room SoloSpec block-diffusion draft losses and exact analytical reverse-mode gradients.
//!
//! Two objectives are provided over the active set `A` (accepted prefix plus first disagreement):
//! - **Total Variation + Cross-Entropy (`L_TV_CE`)**:
//!   `L_TV_CE = sum_{j in A} exp(-gamma * j) * (lambda_tv * 0.5 * ||p_j - q_j||_1 + lambda_ce * CE(p_j, q_j))`
//! - **Expected-Length + Cross-Entropy (`L_EL_CE`)**:
//!   `L_EL = 1 - (1 / |A|) * sum_{j in A} prod_{k <= j} (1 - TV(p_k, q_k))`
//!   `L = lambda_tv * L_EL + sum_{j in A} exp(-gamma * j) * lambda_ce * CE(p_j, q_j)`
//!
//! Both share the exact per-position TV and CE building blocks and compute division-free analytical
//! gradients `dL / d(draft_logits)` in `f64` (no division by `1 - TV_k`, so `TV_k = 1` stays finite).

use serde::{Deserialize, Serialize};

use super::LossError;

/// Default TV weight in SoloSpec (`2.7`).
pub const DEFAULT_LAMBDA_TV: f64 = 2.7;
/// Default CE weight in SoloSpec (`0.3`).
pub const DEFAULT_LAMBDA_CE: f64 = 0.3;
/// Default non-zero positional discount `gamma` (`0.043`).
pub const DEFAULT_GAMMA_DECAY: f64 = 0.043;

/// SoloSpec draft training objective variant.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SoloSpecLossKind {
    /// Position-discounted Total Variation + Cross-Entropy (`L_TV_CE`).
    TvCe,
    /// Expected Accepted Length + Cross-Entropy (`L_EL_CE`).
    ElCe,
}

/// Cross-entropy target mode for the CE term.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SoloSpecCeMode {
    /// Hard greedy target `-log q_j(argmax_v p_j(v))` (default SoloSpec specification).
    HardArgmax,
    /// Full soft target cross-entropy `-sum_v p_j(v) log q_j(v)`.
    SoftDist,
}

/// Hyperparameters for SoloSpec draft loss computation.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct SoloSpecLossConfig {
    pub kind: SoloSpecLossKind,
    pub lambda_tv: f64,
    pub lambda_ce: f64,
    pub gamma: f64,
    pub ce_mode: SoloSpecCeMode,
}

impl Default for SoloSpecLossConfig {
    fn default() -> Self {
        Self::tv_ce()
    }
}

impl SoloSpecLossConfig {
    /// Default `L_TV_CE` (`lambda_tv = 2.7`, `lambda_ce = 0.3`, `gamma = 0.0`, hard argmax CE).
    pub fn tv_ce() -> Self {
        Self {
            kind: SoloSpecLossKind::TvCe,
            lambda_tv: DEFAULT_LAMBDA_TV,
            lambda_ce: DEFAULT_LAMBDA_CE,
            gamma: 0.0,
            ce_mode: SoloSpecCeMode::HardArgmax,
        }
    }

    /// Discounted `L_TV_CE` with `gamma = 0.043`.
    pub fn tv_ce_decayed() -> Self {
        Self {
            gamma: DEFAULT_GAMMA_DECAY,
            ..Self::tv_ce()
        }
    }

    /// Default `L_EL_CE` (`lambda_tv = 2.7`, `lambda_ce = 0.3`, `gamma = 0.0`, hard argmax CE).
    pub fn el_ce() -> Self {
        Self {
            kind: SoloSpecLossKind::ElCe,
            lambda_tv: DEFAULT_LAMBDA_TV,
            lambda_ce: DEFAULT_LAMBDA_CE,
            gamma: 0.0,
            ce_mode: SoloSpecCeMode::HardArgmax,
        }
    }

    /// Validate that all hyperparameters are finite and non-negative.
    pub fn validate(&self) -> Result<(), LossError> {
        if !self.lambda_tv.is_finite() || self.lambda_tv < 0.0 {
            return Err(LossError::NonFinite("lambda_tv must be finite and >= 0"));
        }
        if !self.lambda_ce.is_finite() || self.lambda_ce < 0.0 {
            return Err(LossError::NonFinite("lambda_ce must be finite and >= 0"));
        }
        if !self.gamma.is_finite() || self.gamma < 0.0 {
            return Err(LossError::NonFinite("gamma must be finite and >= 0"));
        }
        Ok(())
    }
}

/// Output of a SoloSpec draft loss evaluation: scalar loss, diagnostics, and exact logit gradients.
#[derive(Clone, Debug)]
pub struct SoloSpecLossOut {
    /// Total scalar loss `L`.
    pub loss: f64,
    /// Unscaled TV/EL objective component (summed discounted TV for `TvCe`, or `L_EL` for `ElCe`).
    pub tv_component: f64,
    /// Unscaled discounted CE sum `sum_{j in A} exp(-gamma * j) * CE(p_j, q_j)`.
    pub ce_component: f64,
    /// Expected accepted prefix length `sum_{j in A} prod_{k <= j} (1 - TV_k)`.
    pub expected_length: f64,
    /// Mean Total Variation distance across active positions `A`.
    pub mean_tv: f64,
    /// Number of active positions `|A|`.
    pub active_count: usize,
    /// Exact analytical gradient `dL / d(draft_logits)` in row-major `[block_len, vocab]`.
    /// Rows not in `A` are identically `0.0`.
    pub d_logits: Vec<f64>,
}

/// Count how many leading tokens of `draft_tokens` match `verifier_tokens`.
pub fn accepted_prefix_len(draft_tokens: &[u32], verifier_tokens: &[u32]) -> Result<usize, LossError> {
    if draft_tokens.len() != verifier_tokens.len() {
        return Err(LossError::Shape(format!(
            "draft_tokens ({}) and verifier_tokens ({}) length mismatch",
            draft_tokens.len(),
            verifier_tokens.len()
        )));
    }
    let mut accepted = 0usize;
    for (&d, &v) in draft_tokens.iter().zip(verifier_tokens.iter()) {
        if d == v {
            accepted += 1;
        } else {
            break;
        }
    }
    Ok(accepted)
}

/// Construct the SoloSpec active position set `A`: accepted prefix `0..accepted` plus the first
/// disagreement at `accepted` (when `accepted < block_len`), yielding `0..min(accepted + 1, block_len)`.
pub fn active_positions_from_accepted(accepted: usize, block_len: usize) -> Result<Vec<usize>, LossError> {
    if block_len == 0 {
        return Err(LossError::Shape("block_len must be >= 1".into()));
    }
    if accepted > block_len {
        return Err(LossError::Shape(format!(
            "accepted ({accepted}) exceeds block_len ({block_len})"
        )));
    }
    let active_len = (accepted + 1).min(block_len);
    Ok((0..active_len).collect())
}

/// Numerically stable softmax + log-softmax over a single logit row in `f64`.
pub fn softmax_and_log_softmax(logits: &[f64]) -> Result<(Vec<f64>, Vec<f64>), LossError> {
    if logits.is_empty() {
        return Err(LossError::Shape("empty logit row".into()));
    }
    let mut max_v = f64::NEG_INFINITY;
    for &x in logits {
        if !x.is_finite() {
            return Err(LossError::NonFinite("draft logit"));
        }
        if x > max_v {
            max_v = x;
        }
    }
    let mut probs = Vec::with_capacity(logits.len());
    let mut sum = 0.0f64;
    for &x in logits {
        let e = (x - max_v).exp();
        probs.push(e);
        sum += e;
    }
    let log_z = max_v + sum.ln();
    let inv_sum = 1.0 / sum;
    let mut log_probs = Vec::with_capacity(logits.len());
    for (&x, p) in logits.iter().zip(probs.iter_mut()) {
        *p *= inv_sum;
        log_probs.push(x - log_z);
    }
    Ok((probs, log_probs))
}

/// Exact Total Variation distance `0.5 * ||p - q||_1` between two probability distributions.
pub fn total_variation(p: &[f64], q: &[f64]) -> f64 {
    debug_assert_eq!(p.len(), q.len());
    0.5 * p.iter().zip(q.iter()).map(|(&pv, &qv)| (pv - qv).abs()).sum::<f64>()
}

/// Argmax token index of a probability distribution (deterministic lowest-index tie break).
fn argmax_index(p: &[f64]) -> usize {
    let mut best_i = 0usize;
    let mut best_v = f64::NEG_INFINITY;
    for (i, &v) in p.iter().enumerate() {
        if v > best_v {
            best_v = v;
            best_i = i;
        }
    }
    best_i
}

/// Compute per-position TV value, CE value, and write the weighted gradient
/// `tv_weight * dTV/dz + ce_weight * dCE/dz` into `d_row`.
fn accumulate_row_grad(
    p: &[f64],
    q: &[f64],
    ce_mode: SoloSpecCeMode,
    tv_weight: f64,
    ce_weight: f64,
    d_row: &mut [f64],
) {
    // TV gradient through softmax:
    //   dTV/dq_v = 0.5 * sign(q_v - p_v)
    //   dTV/dz_u = q_u * (dTV/dq_u - sum_v q_v * dTV/dq_v)
    let mut mean_g = 0.0f64;
    if tv_weight != 0.0 {
        for (&pv, &qv) in p.iter().zip(q.iter()) {
            let s = if qv > pv {
                0.5
            } else if qv < pv {
                -0.5
            } else {
                0.0
            };
            mean_g += qv * s;
        }
    }

    let argmax_p = match ce_mode {
        SoloSpecCeMode::HardArgmax => Some(argmax_index(p)),
        SoloSpecCeMode::SoftDist => None,
    };

    for (u, ((&pv, &qv), dst)) in p.iter().zip(q.iter()).zip(d_row.iter_mut()).enumerate() {
        let mut grad = 0.0f64;
        if tv_weight != 0.0 {
            let s = if qv > pv {
                0.5
            } else if qv < pv {
                -0.5
            } else {
                0.0
            };
            grad += tv_weight * qv * (s - mean_g);
        }
        if ce_weight != 0.0 {
            let d_ce = match argmax_p {
                Some(t) => qv - if u == t { 1.0 } else { 0.0 },
                None => qv - pv,
            };
            grad += ce_weight * d_ce;
        }
        *dst = grad;
    }
}

/// Shared objective reduction from per-active-position TV values to `(expected_length, mean_tv, tv_component, tv_weights)`.
pub fn compute_solospec_tv_weights(
    tvs: &[f64],
    active_positions: &[usize],
    cfg: &SoloSpecLossConfig,
) -> (f64, f64, f64, Vec<f64>) {
    let m = tvs.len();
    let accept: Vec<f64> = tvs.iter().map(|&tv| (1.0 - tv).clamp(0.0, 1.0)).collect();
    let mut prefix_prod = Vec::with_capacity(m);
    let mut running = 1.0f64;
    for &a in &accept {
        running *= a;
        prefix_prod.push(running);
    }
    let expected_length: f64 = prefix_prod.iter().sum();
    let mean_tv = tvs.iter().sum::<f64>() / (m as f64);

    let (tv_component, tv_weights): (f64, Vec<f64>) = match cfg.kind {
        SoloSpecLossKind::TvCe => {
            let mut tv_sum = 0.0f64;
            let mut wts = Vec::with_capacity(m);
            for (&j, &tv) in active_positions.iter().zip(tvs.iter()) {
                let disc = (-cfg.gamma * j as f64).exp();
                tv_sum += disc * tv;
                wts.push(cfg.lambda_tv * disc);
            }
            (tv_sum, wts)
        }
        SoloSpecLossKind::ElCe => {
            // R_{m-1} = 1; R_k = 1 + a_{k+1} * R_{k+1}
            let mut suffix = vec![1.0f64; m];
            for k in (0..m.saturating_sub(1)).rev() {
                suffix[k] = 1.0 + accept[k + 1] * suffix[k + 1];
            }
            // dL_EL / dTV_k = (1 / |A|) * P_{k-1} * R_k (with P_{-1} = 1)
            let inv_m = 1.0 / (m as f64);
            let mut wts = Vec::with_capacity(m);
            for k in 0..m {
                let prev_p = if k == 0 { 1.0 } else { prefix_prod[k - 1] };
                wts.push(cfg.lambda_tv * inv_m * prev_p * suffix[k]);
            }
            let l_el = 1.0 - expected_length * inv_m;
            (l_el, wts)
        }
    };
    (expected_length, mean_tv, tv_component, tv_weights)
}

/// Merge and validate sparse verifier `(token_id, prob)` pairs into sorted unique `(usize, f64)` entries.
pub fn normalize_sparse_verifier_row(
    entries: &[(u32, f64)],
    vocab: usize,
) -> Result<(Vec<(usize, f64)>, usize), LossError> {
    let mut merged: Vec<(usize, f64)> = Vec::with_capacity(entries.len());
    for &(tid, prob) in entries {
        let idx = tid as usize;
        if idx >= vocab {
            return Err(LossError::Id { id: tid, vocab });
        }
        if !prob.is_finite() || prob < 0.0 {
            return Err(LossError::NonFinite("verifier probability"));
        }
        if prob > 0.0 {
            merged.push((idx, prob));
        }
    }
    merged.sort_unstable_by_key(|&(id, _)| id);
    let mut unique: Vec<(usize, f64)> = Vec::with_capacity(merged.len());
    for (id, p) in merged {
        if let Some(last) = unique.last_mut() {
            if last.0 == id {
                last.1 += p;
                continue;
            }
        }
        unique.push((id, p));
    }
    let p_sum: f64 = unique.iter().map(|&(_, p)| p).sum();
    if (p_sum - 1.0).abs() > 1e-3 {
        return Err(LossError::Shape(format!(
            "sparse verifier row sums to {p_sum}, expected ~1.0"
        )));
    }
    let mut best_i = 0usize;
    let mut best_p = -1.0f64;
    for &(id, p) in &unique {
        if p > best_p || (p == best_p && id < best_i) {
            best_p = p;
            best_i = id;
        }
    }
    Ok((unique, best_i))
}

/// Sparse-verifier SoloSpec draft loss (`L_TV_CE` or `L_EL_CE`) avoiding dense `[block_len, vocab]`
/// verifier probability allocation and `log_q` buffers. Writes softmax probabilities directly into
/// `d_logits` and converts them to exact analytical gradients in place.
///
/// `sparse_rows[idx]` corresponds to `active_positions[idx]`.
pub fn solospec_loss_and_grad_sparse(
    draft_logits: &[f64],
    sparse_rows: &[&[(u32, f64)]],
    block_len: usize,
    vocab: usize,
    active_positions: &[usize],
    cfg: &SoloSpecLossConfig,
) -> Result<SoloSpecLossOut, LossError> {
    cfg.validate()?;
    if block_len == 0 || vocab == 0 {
        return Err(LossError::Shape(format!(
            "block_len ({block_len}) and vocab ({vocab}) must both be >= 1"
        )));
    }
    let expected = block_len * vocab;
    if draft_logits.len() != expected {
        return Err(LossError::Shape(format!(
            "expected {expected} draft logits ([{block_len}, {vocab}]), got {}",
            draft_logits.len()
        )));
    }
    if sparse_rows.len() != active_positions.len() {
        return Err(LossError::Shape(format!(
            "sparse_rows len {} != active_positions len {}",
            sparse_rows.len(),
            active_positions.len()
        )));
    }
    for (idx, &pos) in active_positions.iter().enumerate() {
        if pos >= block_len {
            return Err(LossError::Shape(format!(
                "active position {pos} out of bounds for block_len {block_len}"
            )));
        }
        if idx > 0 && pos <= active_positions[idx - 1] {
            return Err(LossError::Shape(
                "active_positions must be strictly increasing and unique".into(),
            ));
        }
    }

    let mut d_logits = vec![0.0f64; expected];
    let m = active_positions.len();
    if m == 0 {
        return Ok(SoloSpecLossOut {
            loss: 0.0,
            tv_component: 0.0,
            ce_component: 0.0,
            expected_length: 0.0,
            mean_tv: 0.0,
            active_count: 0,
            d_logits,
        });
    }

    let mut unique_rows = Vec::with_capacity(m);
    let mut argmax_ps = Vec::with_capacity(m);
    for row in sparse_rows {
        let (u, am) = normalize_sparse_verifier_row(row, vocab)?;
        unique_rows.push(u);
        argmax_ps.push(am);
    }

    let mut tvs = vec![0.0f64; m];
    let mut mean_gs = vec![0.0f64; m];
    let mut ces = vec![0.0f64; m];
    let mut d_rows_mut: Vec<&mut [f64]> = Vec::with_capacity(m);
    {
        let mut rem = d_logits.as_mut_slice();
        let mut cur_start = 0usize;
        for &j in active_positions {
            let skip = (j - cur_start) * vocab;
            let (_, after_skip) = rem.split_at_mut(skip);
            let (row_s, tail) = after_skip.split_at_mut(vocab);
            d_rows_mut.push(row_s);
            rem = tail;
            cur_start = j + 1;
        }
    }

    let run_fwd = |idx: usize, d_row: &mut [f64]| -> Result<(f64, f64, f64), LossError> {
        let j = active_positions[idx];
        let z_row = &draft_logits[j * vocab..(j + 1) * vocab];
        let mut max_v = f64::NEG_INFINITY;
        for &x in z_row {
            if !x.is_finite() {
                return Err(LossError::NonFinite("draft logit"));
            }
            if x > max_v {
                max_v = x;
            }
        }
        let mut sum = 0.0f64;
        for (dst, &x) in d_row.iter_mut().zip(z_row.iter()) {
            let e = (x - max_v).exp();
            *dst = e;
            sum += e;
        }
        let inv_sum = 1.0 / sum;
        let log_z = max_v + sum.ln();
        let mut q_sum = 0.0f64;
        for dst in d_row.iter_mut() {
            let qv = *dst * inv_sum;
            *dst = qv;
            q_sum += qv;
        }
        let mut l1 = q_sum;
        let mut mean_g = 0.5 * q_sum;
        for &(tok, pv) in &unique_rows[idx] {
            let qv = d_row[tok];
            l1 += (pv - qv).abs() - qv;
            let s = if qv > pv {
                0.5
            } else if qv < pv {
                -0.5
            } else {
                0.0
            };
            mean_g += qv * (s - 0.5);
        }
        let tv = 0.5 * l1.max(0.0);
        let ce = match cfg.ce_mode {
            SoloSpecCeMode::HardArgmax => -(z_row[argmax_ps[idx]] - log_z),
            SoloSpecCeMode::SoftDist => unique_rows[idx]
                .iter()
                .map(|&(tok, pv)| -pv * (z_row[tok] - log_z))
                .sum::<f64>(),
        };
        Ok((tv, mean_g, ce))
    };

    let parallel = m > 1 && vocab >= 8192;
    if !parallel {
        for (idx, d_row) in d_rows_mut.iter_mut().enumerate() {
            let (tv, mg, ce) = run_fwd(idx, d_row)?;
            tvs[idx] = tv;
            mean_gs[idx] = mg;
            ces[idx] = ce;
        }
    } else {
        let res: Vec<Result<(f64, f64, f64), LossError>> = std::thread::scope(|sc| {
            let handles: Vec<_> = d_rows_mut
                .iter_mut()
                .enumerate()
                .map(|(idx, d_row)| sc.spawn(move || run_fwd(idx, d_row)))
                .collect();
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });
        for (idx, r) in res.into_iter().enumerate() {
            let (tv, mg, ce) = r?;
            tvs[idx] = tv;
            mean_gs[idx] = mg;
            ces[idx] = ce;
        }
    }

    let mut ce_sum = 0.0f64;
    for (&j, &ce) in active_positions.iter().zip(ces.iter()) {
        ce_sum += (-cfg.gamma * j as f64).exp() * ce;
    }
    let (expected_length, mean_tv, tv_component, tv_weights) =
        compute_solospec_tv_weights(&tvs, active_positions, cfg);
    let loss = cfg.lambda_tv * tv_component + cfg.lambda_ce * ce_sum;

    let run_bwd = |idx: usize, d_row: &mut [f64]| {
        let j = active_positions[idx];
        let tv_w = tv_weights[idx];
        let ce_w = cfg.lambda_ce * (-cfg.gamma * j as f64).exp();
        let mean_g = mean_gs[idx];
        let base_coeff = tv_w * (0.5 - mean_g) + ce_w;
        let q_overrides: Vec<(usize, f64, f64)> = unique_rows[idx]
            .iter()
            .map(|&(tok, pv)| (tok, pv, d_row[tok]))
            .collect();
        for dst in d_row.iter_mut() {
            *dst *= base_coeff;
        }
        for &(tok, pv, qv) in &q_overrides {
            let mut grad = 0.0f64;
            if tv_w != 0.0 {
                let s = if qv > pv {
                    0.5
                } else if qv < pv {
                    -0.5
                } else {
                    0.0
                };
                grad += tv_w * qv * (s - mean_g);
            }
            if ce_w != 0.0 {
                let d_ce = match cfg.ce_mode {
                    SoloSpecCeMode::HardArgmax => {
                        qv - if tok == argmax_ps[idx] { 1.0 } else { 0.0 }
                    }
                    SoloSpecCeMode::SoftDist => qv - pv,
                };
                grad += ce_w * d_ce;
            }
            d_row[tok] = grad;
        }
        if matches!(cfg.ce_mode, SoloSpecCeMode::HardArgmax) && ce_w != 0.0 {
            let am = argmax_ps[idx];
            if q_overrides.binary_search_by_key(&am, |x| x.0).is_err() {
                d_row[am] -= ce_w;
            }
        }
    };

    if !parallel {
        for (idx, d_row) in d_rows_mut.iter_mut().enumerate() {
            run_bwd(idx, d_row);
        }
    } else {
        std::thread::scope(|sc| {
            for (idx, d_row) in d_rows_mut.iter_mut().enumerate() {
                sc.spawn(move || run_bwd(idx, d_row));
            }
        });
    }

    Ok(SoloSpecLossOut {
        loss,
        tv_component,
        ce_component: ce_sum,
        expected_length,
        mean_tv,
        active_count: m,
        d_logits,
    })
}

/// Compute SoloSpec draft loss (`L_TV_CE` or `L_EL_CE`) and exact analytical gradient
/// `dL / d(draft_logits)` over active positions `active_positions`.
///
/// Layouts:
/// - `draft_logits`: row-major `[block_len, vocab]`
/// - `verifier_probs`: row-major `[block_len, vocab]`, each active row a valid probability distribution
/// - `active_positions`: strictly ascending unique indices in `0..block_len` (accepted prefix + first disagreement)
pub fn solospec_loss_and_grad(
    draft_logits: &[f64],
    verifier_probs: &[f64],
    block_len: usize,
    vocab: usize,
    active_positions: &[usize],
    cfg: &SoloSpecLossConfig,
) -> Result<SoloSpecLossOut, LossError> {
    cfg.validate()?;
    if block_len == 0 || vocab == 0 {
        return Err(LossError::Shape(format!(
            "block_len ({block_len}) and vocab ({vocab}) must both be >= 1"
        )));
    }
    let expected = block_len * vocab;
    if draft_logits.len() != expected || verifier_probs.len() != expected {
        return Err(LossError::Shape(format!(
            "expected {expected} elements ([{block_len}, {vocab}]), got draft={} verifier={}",
            draft_logits.len(),
            verifier_probs.len()
        )));
    }
    for (idx, &pos) in active_positions.iter().enumerate() {
        if pos >= block_len {
            return Err(LossError::Shape(format!(
                "active position {pos} out of bounds for block_len {block_len}"
            )));
        }
        if idx > 0 && pos <= active_positions[idx - 1] {
            return Err(LossError::Shape(
                "active_positions must be strictly increasing and unique".into(),
            ));
        }
    }

    let mut d_logits = vec![0.0f64; expected];
    let m = active_positions.len();
    if m == 0 {
        return Ok(SoloSpecLossOut {
            loss: 0.0,
            tv_component: 0.0,
            ce_component: 0.0,
            expected_length: 0.0,
            mean_tv: 0.0,
            active_count: 0,
            d_logits,
        });
    }

    // Forward pass on active positions only: compute q_j, TV_j, and CE_j (no log_q allocation).
    let mut qs: Vec<Vec<f64>> = Vec::with_capacity(m);
    let mut tvs: Vec<f64> = Vec::with_capacity(m);
    let mut ce_sum = 0.0f64;

    for &j in active_positions {
        let p_row = &verifier_probs[j * vocab..(j + 1) * vocab];
        let mut p_sum = 0.0f64;
        for &pv in p_row {
            if !pv.is_finite() || pv < 0.0 {
                return Err(LossError::NonFinite("verifier probability"));
            }
            p_sum += pv;
        }
        if (p_sum - 1.0).abs() > 1e-3 {
            return Err(LossError::Shape(format!(
                "verifier_probs row {j} sums to {p_sum}, expected ~1.0"
            )));
        }
        let z_row = &draft_logits[j * vocab..(j + 1) * vocab];
        let mut max_v = f64::NEG_INFINITY;
        for &x in z_row {
            if !x.is_finite() {
                return Err(LossError::NonFinite("draft logit"));
            }
            if x > max_v {
                max_v = x;
            }
        }
        let mut q_row = Vec::with_capacity(vocab);
        let mut sum = 0.0f64;
        for &x in z_row {
            let e = (x - max_v).exp();
            q_row.push(e);
            sum += e;
        }
        let inv_sum = 1.0 / sum;
        let log_z = max_v + sum.ln();
        for qv in &mut q_row {
            *qv *= inv_sum;
        }
        let tv = total_variation(p_row, &q_row);
        let ce = match cfg.ce_mode {
            SoloSpecCeMode::HardArgmax => {
                let t = argmax_index(p_row);
                -(z_row[t] - log_z)
            }
            SoloSpecCeMode::SoftDist => -p_row
                .iter()
                .zip(z_row.iter())
                .map(|(&pv, &zv)| if pv > 0.0 { pv * (zv - log_z) } else { 0.0 })
                .sum::<f64>(),
        };
        let disc = (-cfg.gamma * j as f64).exp();
        ce_sum += disc * ce;
        tvs.push(tv);
        qs.push(q_row);
    }

    let (expected_length, mean_tv, tv_component, tv_weights) =
        compute_solospec_tv_weights(&tvs, active_positions, cfg);
    let loss = cfg.lambda_tv * tv_component + cfg.lambda_ce * ce_sum;

    for (idx, &j) in active_positions.iter().enumerate() {
        let p_row = &verifier_probs[j * vocab..(j + 1) * vocab];
        let ce_weight = cfg.lambda_ce * (-cfg.gamma * j as f64).exp();
        let d_row = &mut d_logits[j * vocab..(j + 1) * vocab];
        accumulate_row_grad(
            p_row,
            &qs[idx],
            cfg.ce_mode,
            tv_weights[idx],
            ce_weight,
            d_row,
        );
    }

    Ok(SoloSpecLossOut {
        loss,
        tv_component,
        ce_component: ce_sum,
        expected_length,
        mean_tv,
        active_count: m,
        d_logits,
    })
}

/// Convenience wrapper accepting raw `verifier_logits` (`[block_len, vocab]`) instead of
/// pre-normalized probabilities.
pub fn solospec_loss_from_logits(
    draft_logits: &[f64],
    verifier_logits: &[f64],
    block_len: usize,
    vocab: usize,
    active_positions: &[usize],
    cfg: &SoloSpecLossConfig,
) -> Result<SoloSpecLossOut, LossError> {
    if verifier_logits.len() != block_len * vocab {
        return Err(LossError::Shape(format!(
            "verifier_logits len {} != [{block_len}, {vocab}]",
            verifier_logits.len()
        )));
    }
    let mut verifier_probs = vec![0.0f64; block_len * vocab];
    for &j in active_positions {
        if j >= block_len {
            return Err(LossError::Shape(format!(
                "active position {j} out of bounds for block_len {block_len}"
            )));
        }
        let (p_row, _) = softmax_and_log_softmax(&verifier_logits[j * vocab..(j + 1) * vocab])?;
        verifier_probs[j * vocab..(j + 1) * vocab].copy_from_slice(&p_row);
    }
    solospec_loss_and_grad(draft_logits, &verifier_probs, block_len, vocab, active_positions, cfg)
}

/// End-to-end head projection + optional logit softcap (`tanh(x / cap) * cap`) + SoloSpec loss,
/// returning `(SoloSpecLossOut, dh)` where `dh` (`[block_len, hidden]`) seeds `Body::adapter_grads_seeded`.
#[allow(clippy::too_many_arguments)]
pub fn solospec_loss_and_hidden_grad(
    draft_hidden: &[f64],
    lm_head: &[f32],
    softcap: Option<f64>,
    verifier_probs: &[f64],
    block_len: usize,
    hidden: usize,
    vocab: usize,
    active_positions: &[usize],
    cfg: &SoloSpecLossConfig,
) -> Result<(SoloSpecLossOut, Vec<f64>), LossError> {
    if draft_hidden.len() != block_len * hidden {
        return Err(LossError::Shape(format!(
            "draft_hidden len {} != [{block_len}, {hidden}]",
            draft_hidden.len()
        )));
    }
    if lm_head.len() != vocab * hidden {
        return Err(LossError::Shape(format!(
            "lm_head len {} != [{vocab}, {hidden}]",
            lm_head.len()
        )));
    }
    if let Some(cap) = softcap {
        if !cap.is_finite() || cap <= 0.0 {
            return Err(LossError::NonFinite("softcap must be finite and > 0"));
        }
    }

    let mut raw_logits = vec![0.0f64; block_len * vocab];
    let mut capped_logits = vec![0.0f64; block_len * vocab];
    for j in 0..block_len {
        let h_row = &draft_hidden[j * hidden..(j + 1) * hidden];
        for v in 0..vocab {
            let w_row = &lm_head[v * hidden..(v + 1) * hidden];
            let mut acc = 0.0f64;
            for (&hv, &wv) in h_row.iter().zip(w_row.iter()) {
                acc += hv * (wv as f64);
            }
            raw_logits[j * vocab + v] = acc;
            capped_logits[j * vocab + v] = match softcap {
                Some(cap) => (acc / cap).tanh() * cap,
                None => acc,
            };
        }
    }

    let out = solospec_loss_and_grad(
        &capped_logits,
        verifier_probs,
        block_len,
        vocab,
        active_positions,
        cfg,
    )?;

    let mut dh = vec![0.0f64; block_len * hidden];
    for &j in active_positions {
        let dh_row = &mut dh[j * hidden..(j + 1) * hidden];
        for v in 0..vocab {
            let dz = out.d_logits[j * vocab + v];
            if dz == 0.0 {
                continue;
            }
            let dy = match softcap {
                Some(cap) => {
                    let t = (raw_logits[j * vocab + v] / cap).tanh();
                    dz * (1.0 - t * t)
                }
                None => dz,
            };
            let w_row = &lm_head[v * hidden..(v + 1) * hidden];
            for (dst, &wv) in dh_row.iter_mut().zip(w_row.iter()) {
                *dst += dy * (wv as f64);
            }
        }
    }

    Ok((out, dh))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn det_vec(n: usize, seed: u64, scale: f64) -> Vec<f64> {
        let mut s = seed;
        let mut out = Vec::with_capacity(n);
        for _ in 0..n {
            s = s.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = s;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^= z >> 31;
            let u = ((z >> 11) as f64) / ((1u64 << 53) as f64);
            out.push((u * 2.0 - 1.0) * scale);
        }
        out
    }

    fn rows_softmax(logits: &[f64], rows: usize, vocab: usize) -> Vec<f64> {
        let mut out = vec![0.0; rows * vocab];
        for r in 0..rows {
            let (p, _) = softmax_and_log_softmax(&logits[r * vocab..(r + 1) * vocab]).unwrap();
            out[r * vocab..(r + 1) * vocab].copy_from_slice(&p);
        }
        out
    }

    fn assert_gradcheck(
        draft_logits: &[f64],
        verifier_probs: &[f64],
        block_len: usize,
        vocab: usize,
        active: &[usize],
        cfg: &SoloSpecLossConfig,
        tol: f64,
    ) {
        let res = solospec_loss_and_grad(draft_logits, verifier_probs, block_len, vocab, active, cfg)
            .expect("solospec_loss_and_grad");
        let eps = 1e-6f64;
        let mut max_err = 0.0f64;
        let mut z = draft_logits.to_vec();
        for i in 0..z.len() {
            let orig = z[i];
            z[i] = orig + eps;
            let lp = solospec_loss_and_grad(&z, verifier_probs, block_len, vocab, active, cfg)
                .unwrap()
                .loss;
            z[i] = orig - eps;
            let lm = solospec_loss_and_grad(&z, verifier_probs, block_len, vocab, active, cfg)
                .unwrap()
                .loss;
            z[i] = orig;
            let num = (lp - lm) / (2.0 * eps);
            let err = (res.d_logits[i] - num).abs();
            if err > max_err {
                max_err = err;
            }
            assert!(
                err < tol,
                "grad mismatch at idx {i} ({:?}, gamma={}): analytical={} numerical={} err={err}",
                cfg.kind,
                cfg.gamma,
                res.d_logits[i],
                num
            );
        }
        assert!(max_err < tol, "max_err {max_err} >= {tol}");
    }

    #[test]
    fn tv_ce_exact_gradcheck_gamma_zero_and_decayed() {
        let (b, v) = (5, 11);
        let draft = det_vec(b * v, 101, 1.4);
        let verifier = rows_softmax(&det_vec(b * v, 202, 1.7), b, v);
        let active = active_positions_from_accepted(2, b).unwrap(); // [0, 1, 2]
        assert_eq!(active, vec![0, 1, 2]);

        for cfg in [
            SoloSpecLossConfig::tv_ce(),
            SoloSpecLossConfig::tv_ce_decayed(),
            SoloSpecLossConfig {
                ce_mode: SoloSpecCeMode::SoftDist,
                ..SoloSpecLossConfig::tv_ce_decayed()
            },
        ] {
            assert_gradcheck(&draft, &verifier, b, v, &active, &cfg, 1e-5);
        }
    }

    #[test]
    fn el_ce_exact_gradcheck_hard_and_soft_ce() {
        let (b, v) = (6, 9);
        let draft = det_vec(b * v, 303, 1.2);
        let verifier = rows_softmax(&det_vec(b * v, 404, 1.6), b, v);
        let active = active_positions_from_accepted(3, b).unwrap(); // [0, 1, 2, 3]
        assert_eq!(active, vec![0, 1, 2, 3]);

        for cfg in [
            SoloSpecLossConfig::el_ce(),
            SoloSpecLossConfig {
                gamma: DEFAULT_GAMMA_DECAY,
                ..SoloSpecLossConfig::el_ce()
            },
            SoloSpecLossConfig {
                gamma: DEFAULT_GAMMA_DECAY,
                ce_mode: SoloSpecCeMode::SoftDist,
                ..SoloSpecLossConfig::el_ce()
            },
        ] {
            assert_gradcheck(&draft, &verifier, b, v, &active, &cfg, 1e-5);
        }
    }

    #[test]
    fn active_set_masks_rejected_suffix_to_exact_zero() {
        let (b, v) = (6, 8);
        let draft_tokens = [10, 20, 30, 40, 50, 60];
        let verifier_tokens = [10, 20, 99, 40, 50, 60];
        let accepted = accepted_prefix_len(&draft_tokens, &verifier_tokens).unwrap();
        assert_eq!(accepted, 2);
        let active = active_positions_from_accepted(accepted, b).unwrap();
        assert_eq!(active, vec![0, 1, 2], "accepted prefix + first disagreement only");

        let mut draft = det_vec(b * v, 505, 1.1);
        let verifier = rows_softmax(&det_vec(b * v, 606, 1.3), b, v);

        for cfg in [SoloSpecLossConfig::tv_ce_decayed(), SoloSpecLossConfig::el_ce()] {
            let base = solospec_loss_and_grad(&draft, &verifier, b, v, &active, &cfg).unwrap();
            for j in 3..b {
                for u in 0..v {
                    assert_eq!(base.d_logits[j * v + u], 0.0, "inactive row {j} must have exact zero grad");
                }
            }
            // Perturbing inactive rows must not change loss at all.
            for j in 3..b {
                for u in 0..v {
                    draft[j * v + u] += 7.5;
                }
            }
            let perturbed = solospec_loss_and_grad(&draft, &verifier, b, v, &active, &cfg).unwrap();
            assert_eq!(base.loss, perturbed.loss);
            assert_eq!(base.d_logits, perturbed.d_logits);
        }

        // All accepted case: accepted == B => active = 0..B.
        assert_eq!(active_positions_from_accepted(b, b).unwrap(), vec![0, 1, 2, 3, 4, 5]);
        // Zero accepted case: accepted == 0 => active = [0] (first disagreement only).
        assert_eq!(active_positions_from_accepted(0, b).unwrap(), vec![0]);
    }

    #[test]
    fn el_ce_handles_zero_acceptance_without_nan() {
        // Construct verifier one-hot on token 0, draft strongly peaked on token 1 so TV ~ 1, a_k ~ 0.
        let (b, v) = (3, 4);
        let mut verifier = vec![0.0; b * v];
        let mut draft = vec![0.0; b * v];
        for j in 0..b {
            verifier[j * v] = 1.0;
            draft[j * v + 1] = 100.0; // softmax puts ~1.0 on token 1, 0.0 on token 0 -> TV = 1.0
        }
        let active = vec![0, 1, 2];
        let out = solospec_loss_and_grad(&draft, &verifier, b, v, &active, &SoloSpecLossConfig::el_ce()).unwrap();
        assert!(out.loss.is_finite());
        assert!(out.d_logits.iter().all(|x| x.is_finite()));
        assert!((out.tv_component - 1.0).abs() < 1e-12);
    }

    #[test]
    fn solospec_hidden_grad_matches_finite_diff_with_softcap() {
        let (b, h, v) = (4, 6, 9);
        let hidden = det_vec(b * h, 707, 0.9);
        let lm_head: Vec<f32> = det_vec(v * h, 808, 0.6).into_iter().map(|x| x as f32).collect();
        let verifier = rows_softmax(&det_vec(b * v, 909, 1.2), b, v);
        let active = vec![0, 1, 2];
        let cfg = SoloSpecLossConfig::el_ce();

        let (base, dh) = solospec_loss_and_hidden_grad(
            &hidden,
            &lm_head,
            Some(30.0),
            &verifier,
            b,
            h,
            v,
            &active,
            &cfg,
        )
        .unwrap();
        assert_eq!(base.active_count, 3);
        let eps = 1e-6f64;
        let mut hh = hidden.clone();
        for i in 0..hh.len() {
            let orig = hh[i];
            hh[i] = orig + eps;
            let lp = solospec_loss_and_hidden_grad(&hh, &lm_head, Some(30.0), &verifier, b, h, v, &active, &cfg)
                .unwrap()
                .0
                .loss;
            hh[i] = orig - eps;
            let lm = solospec_loss_and_hidden_grad(&hh, &lm_head, Some(30.0), &verifier, b, h, v, &active, &cfg)
                .unwrap()
                .0
                .loss;
            hh[i] = orig;
            let num = (lp - lm) / (2.0 * eps);
            let err = (dh[i] - num).abs();
            assert!(err < 1e-5, "hidden grad mismatch at {i}: analytical={} numerical={} err={err}", dh[i], num);
        }
    }

    #[test]
    fn solospec_loss_and_grad_sparse_matches_dense_all_modes() {
        let (b, v) = (4usize, 64usize);
        let draft = det_vec(b * v, 1313, 2.5);
        // Include duplicate token IDs in sparse rows to verify deduplication.
        let sp0: Vec<(u32, f64)> = vec![(5, 0.35), (12, 0.25), (5, 0.10), (47, 0.30)];
        let sp1: Vec<(u32, f64)> = vec![(0, 0.50), (63, 0.50)];
        let sp2: Vec<(u32, f64)> = vec![(19, 1.0)];
        let sparse_rows: [&[(u32, f64)]; 3] = [&sp0, &sp1, &sp2];
        let active = [0usize, 1, 2];

        let mut dense = vec![0.0f64; b * v];
        for (idx, &j) in active.iter().enumerate() {
            for &(tok, p) in sparse_rows[idx] {
                dense[j * v + tok as usize] += p;
            }
        }
        for j in 3..b {
            dense[j * v] = 1.0;
        }

        for kind in [SoloSpecLossKind::TvCe, SoloSpecLossKind::ElCe] {
            for ce_mode in [SoloSpecCeMode::HardArgmax, SoloSpecCeMode::SoftDist] {
                let cfg = SoloSpecLossConfig {
                    kind,
                    lambda_tv: 2.7,
                    lambda_ce: 0.3,
                    gamma: 0.043,
                    ce_mode,
                };
                let d_out = solospec_loss_and_grad(&draft, &dense, b, v, &active, &cfg).unwrap();
                let s_out = solospec_loss_and_grad_sparse(&draft, &sparse_rows, b, v, &active, &cfg).unwrap();
                assert!((d_out.loss - s_out.loss).abs() < 1e-12, "{kind:?}/{ce_mode:?} loss");
                assert!((d_out.tv_component - s_out.tv_component).abs() < 1e-12);
                assert!((d_out.ce_component - s_out.ce_component).abs() < 1e-12);
                assert!((d_out.expected_length - s_out.expected_length).abs() < 1e-12);
                let max_g = d_out
                    .d_logits
                    .iter()
                    .zip(&s_out.d_logits)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f64, f64::max);
                assert!(max_g < 1e-12, "{kind:?}/{ce_mode:?} grad max_err={max_g:.3e}");
            }
        }
    }
}
