// SPDX-License-Identifier: Apache-2.0
//! Stage-3 pure-Rust `SmallChord` deep-decision head & fusion-gate trainer (`small-chord-sit`)
//! and Dual-Depth decision board evaluator (`small-decide-eval`, standalone vs after long history).
//!
//! Strictly read-only on frozen Nano weights (`0` Nano weight writes), zero `unsafe`, zero PyTorch,
//! 100% Apache-2.0 clean-room implementation.

use std::collections::{BTreeMap, HashSet};
use std::fs::{self, File};
use std::io::{BufRead, BufReader};
use std::path::Path;
use std::time::Instant;

use anyhow::{anyhow, bail, Context, Result};
use serde::{Deserialize, Serialize};

use crate::cpu::CpuDevice;
use crate::nano::infer::engine::{EngineOptions, NanoEngine};

use super::chord::{
    build_nano_proj_features, ChordGateConfig, SmallChord, SmallDecideHead, DEFAULT_CHORD_BIAS_INIT,
};
use super::config::FinalBranch;
use super::inkling_dual::{
    projected_kv_bytes_for_len, InklingDualGenerator, InklingGeneratorOptions, KvQuantMode,
    DEFAULT_PREFILL_CHUNK_SIZE,
};
use super::inkling_eval::{
    ensure_kv_decode_device, load_and_validate_inkling_cfg, preflight_inkling_eval_ram,
    preflight_inkling_eval_ram_with_extra,
};
use super::nano_bridge::eval_decide_on_engine;
use super::serve::SmallDecideRequest;

// ---------------------------------------------------------------------------
// Generic Decision Board Schema
// ---------------------------------------------------------------------------

/// One labeled decision row for `small-chord-sit` or `small-decide-eval`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct DecideBoardRow {
    pub id: String,
    pub state: String,
    #[serde(default)]
    pub ask: Option<String>,
    /// Ground-truth class label (e.g. `"yes"` / `"no"`, `"allow"` / `"block"`).
    pub label: String,
    /// Optional pre-scored frozen Nano probabilities keyed by class label.
    #[serde(default)]
    pub nano_probs: Option<BTreeMap<String, f64>>,
    /// Optional pre-extracted Small hidden vector `[hidden_dim]`.
    #[serde(default)]
    pub small_hidden: Option<Vec<f32>>,
    /// Optional category slice name (e.g. `"calm"`, `"outage"`, `"judge"`).
    #[serde(default)]
    pub category: Option<String>,
    /// Optional explicit calm/negative indicator for false-alarm-rate (FAR) accounting.
    #[serde(default)]
    pub is_calm: Option<bool>,
}

impl DecideBoardRow {
    pub fn prompt_text(&self) -> String {
        match self.ask.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
            Some(ask) => format!("State:\n{}\nAsk:\n{ask}", self.state),
            None => self.state.clone(),
        }
    }

    pub fn is_calm_row(&self, calm_label: &str) -> bool {
        if let Some(flag) = self.is_calm {
            return flag;
        }
        if self
            .category
            .as_deref()
            .is_some_and(|c| c.eq_ignore_ascii_case("calm"))
        {
            return true;
        }
        self.label.eq_ignore_ascii_case(calm_label)
    }
}

/// Load a generic decision JSONL file, failing closed on empty/duplicate IDs or bad probabilities.
pub fn load_decide_board(path: &Path, limit: Option<usize>) -> Result<Vec<DecideBoardRow>> {
    if limit == Some(0) {
        bail!("load_decide_board: --limit must be >= 1 when specified");
    }
    let f = File::open(path).with_context(|| format!("open board {}", path.display()))?;
    let mut rows = Vec::new();
    let mut seen_ids = HashSet::new();
    for (idx, line) in BufReader::new(f).lines().enumerate() {
        let s = line.with_context(|| format!("read {}:{}", path.display(), idx + 1))?;
        let t = s.trim();
        if t.is_empty() {
            continue;
        }
        let row: DecideBoardRow = serde_json::from_str(t)
            .with_context(|| format!("parse {}:{}: invalid JSON row", path.display(), idx + 1))?;
        if row.id.trim().is_empty() {
            bail!("{}:{}: row has empty id", path.display(), idx + 1);
        }
        if !seen_ids.insert(row.id.clone()) {
            bail!("{}:{}: duplicate row id {:?}", path.display(), idx + 1, row.id);
        }
        if row.state.trim().is_empty() {
            bail!("{}:{}: row {:?} has empty state", path.display(), idx + 1, row.id);
        }
        if row.label.trim().is_empty() {
            bail!("{}:{}: row {:?} has empty label", path.display(), idx + 1, row.id);
        }
        if let Some(np) = &row.nano_probs {
            let mut sum = 0.0f64;
            for (k, &v) in np {
                if !v.is_finite() || v < 0.0 {
                    bail!(
                        "{}:{}: row {:?} nano_probs[{k:?}] must be finite >= 0, got {v}",
                        path.display(),
                        idx + 1,
                        row.id
                    );
                }
                sum += v;
            }
            if sum <= 0.0 {
                bail!(
                    "{}:{}: row {:?} nano_probs sums to 0",
                    path.display(),
                    idx + 1,
                    row.id
                );
            }
        }
        rows.push(row);
        if let Some(lim) = limit {
            if rows.len() >= lim {
                break;
            }
        }
    }
    if rows.is_empty() {
        bail!("board {} contained 0 rows", path.display());
    }
    Ok(rows)
}

// ---------------------------------------------------------------------------
// Frozen Nano Read-Only Scorer (ZERO writes to Nano weights)
// ---------------------------------------------------------------------------

/// Shared fail-closed validator & normalizer for `nano_probs` maps against `labels`.
/// Defined once and composed by `score_row_on_frozen_nano`, `run_chord_sit`, and `run_dual_depth_decide_eval`.
fn align_nano_probs(
    np: &BTreeMap<String, f64>,
    labels: &[String],
    row_id: &str,
) -> Result<BTreeMap<String, f64>> {
    for (k, &v) in np {
        if !v.is_finite() || v < 0.0 {
            bail!(
                "row {row_id:?}: nano_probs[{k:?}] must be finite >= 0, got {v}"
            );
        }
    }
    let mut aligned = BTreeMap::new();
    let mut sum = 0.0f64;
    for lbl in labels {
        let v = np.get(lbl).copied().unwrap_or(0.0);
        aligned.insert(lbl.clone(), v);
        sum += v;
    }
    if !sum.is_finite() || sum <= 0.0 {
        bail!("row {row_id:?}: nano_probs does not overlap labels {labels:?}");
    }
    for v in aligned.values_mut() {
        *v /= sum;
    }
    Ok(aligned)
}

fn score_row_on_frozen_nano(
    engine: &mut NanoEngine<CpuDevice<f32>>,
    row: &DecideBoardRow,
    nano_use: &str,
    labels: &[String],
) -> Result<BTreeMap<String, f64>> {
    let (use_name, kind, criteria) = match nano_use {
        "noul" | "noul_pairm" | "want_look" | "well_trim" => ("want_look", "noul", None),
        "ns_noul" | "ns" => ("ns_noul", "noul", None),
        "urgency" => ("urgency", "score", None),
        "choice" => ("choice", "choice", Some(serde_json::json!(labels))),
        other => bail!("unsupported --nano-use {other:?}; expected noul, ns_noul, urgency, or choice"),
    };
    let req = SmallDecideRequest {
        use_name: use_name.to_string(),
        kind: kind.to_string(),
        state: row.state.clone(),
        ask: row.ask.clone(),
        criteria,
        temps: None,
        tool_required: false,
        offers_none: false,
        chord_enabled: false,
    };
    let eval = eval_decide_on_engine(engine, &req)?;
    let probs = eval.head_probs.ok_or_else(|| {
        anyhow!(
            "frozen Nano ({nano_use}) returned no probabilities on row {:?}",
            row.id
        )
    })?;
    align_nano_probs(&probs, labels, &row.id)
}

// ---------------------------------------------------------------------------
// Frozen-Nano Fitter (`small-chord-sit`)
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ChordSitConfig {
    /// Head name stored in `SmallChord::decide_heads` (matches `use` or `head` in `decide-switch.json`).
    pub head_name: String,
    /// Ordered class labels (`len >= 2`); inferred sorted from training rows when empty.
    pub labels: Vec<String>,
    pub small_proj_dim: usize,
    pub nano_proj_dim: usize,
    pub bias_init: f64,
    pub head_epochs: usize,
    pub gate_epochs: usize,
    pub lr_head: f64,
    pub lr_gate: f64,
    pub l2_reg: f64,
    /// Optional explicit middle loop pass override (`>= 1`); `None` resolves to `gen.effective_loop_passes()`
    /// (native `cfg.loop_num_passes`, e.g. `K = 3`) so Stage-3 training matches `serve-small` 1:1.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub loop_passes: Option<usize>,
    pub branch: FinalBranch,
}

impl Default for ChordSitConfig {
    fn default() -> Self {
        Self {
            head_name: "default".to_string(),
            labels: Vec::new(),
            small_proj_dim: 16,
            nano_proj_dim: 16,
            bias_init: DEFAULT_CHORD_BIAS_INIT,
            head_epochs: 120,
            gate_epochs: 120,
            lr_head: 5e-2,
            lr_gate: 5e-2,
            l2_reg: 1e-3,
            loop_passes: None,
            branch: FinalBranch::Deterministic,
        }
    }
}

impl ChordSitConfig {
    pub fn validate(&self) -> Result<()> {
        if self.head_name.trim().is_empty() {
            bail!("chord_sit.head_name must be non-empty");
        }
        if self.small_proj_dim == 0 || self.nano_proj_dim == 0 {
            bail!("chord_sit proj dims must be >= 1");
        }
        if !self.bias_init.is_finite() {
            bail!("chord_sit.bias_init must be finite");
        }
        if self.head_epochs == 0 {
            bail!("chord_sit.head_epochs must be >= 1");
        }
        if !self.lr_head.is_finite() || self.lr_head <= 0.0 {
            bail!("chord_sit.lr_head must be finite > 0");
        }
        if !self.lr_gate.is_finite() || self.lr_gate <= 0.0 {
            bail!("chord_sit.lr_gate must be finite > 0");
        }
        if !self.l2_reg.is_finite() || self.l2_reg < 0.0 {
            bail!("chord_sit.l2_reg must be finite >= 0");
        }
        if self.loop_passes == Some(0) {
            bail!("chord_sit.loop_passes must be >= 1 when set");
        }
        Ok(())
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ChordSitSummary {
    pub head_name: String,
    pub labels: Vec<String>,
    pub hidden_dim: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub loop_passes: Option<usize>,
    pub train_rows: usize,
    pub nano_paired_rows: usize,
    pub nano_weights_modified: bool,
    pub train_nll_small: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub train_nll_nano: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub train_nll_chord: Option<f64>,
    pub train_acc_small: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub train_acc_nano: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub train_acc_chord: Option<f64>,
    pub b_g_init: f64,
    pub b_g_final: f64,
    pub mean_gate_g: f64,
    pub elapsed_ms: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub out_path: Option<String>,
}

struct PreparedTrainSample {
    hidden: Vec<f32>,
    label_idx: usize,
    nano_probs_vec: Option<Vec<f64>>,
    nano_probs_map: Option<BTreeMap<String, f64>>,
    nano_h_proj: Option<Vec<f64>>,
}

struct AdamState {
    m: Vec<f64>,
    v: Vec<f64>,
    t: u64,
}

impl AdamState {
    fn new(n: usize) -> Self {
        Self {
            m: vec![0.0; n],
            v: vec![0.0; n],
            t: 0,
        }
    }

    fn step(&mut self, params: &mut [f64], grads: &[f64], lr: f64) -> Result<()> {
        if params.len() != grads.len() || params.len() != self.m.len() {
            bail!("adam state length mismatch");
        }
        for (i, &g) in grads.iter().enumerate() {
            if !g.is_finite() {
                bail!("non-finite gradient at parameter {i}");
            }
        }
        self.t += 1;
        let b1 = 0.9f64;
        let b2 = 0.999f64;
        let eps = 1e-8f64;
        let bc1 = 1.0 - b1.powi(self.t as i32);
        let bc2 = 1.0 - b2.powi(self.t as i32);
        for i in 0..params.len() {
            self.m[i] = b1 * self.m[i] + (1.0 - b1) * grads[i];
            self.v[i] = b2 * self.v[i] + (1.0 - b2) * grads[i] * grads[i];
            let mh = self.m[i] / bc1;
            let vh = self.v[i] / bc2;
            let next = params[i] - lr * mh / (vh.sqrt() + eps);
            if !next.is_finite() {
                bail!("non-finite parameter after adam step at {i}");
            }
            params[i] = next;
        }
        Ok(())
    }
}

#[inline]
fn sigmoid_f64(x: f64) -> f64 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let ex = x.exp();
        ex / (1.0 + ex)
    }
}

fn infer_labels(rows: &[DecideBoardRow], explicit: &[String]) -> Result<Vec<String>> {
    let labels: Vec<String> = if !explicit.is_empty() {
        let mut seen = HashSet::new();
        for lbl in explicit {
            if lbl.trim().is_empty() {
                bail!("chord sit explicit labels contain an empty/whitespace entry");
            }
            if !seen.insert(lbl.as_str()) {
                bail!("chord sit explicit labels contain duplicate label {lbl:?}");
            }
        }
        explicit.to_vec()
    } else {
        let mut set: Vec<String> = rows.iter().map(|r| r.label.clone()).collect();
        set.sort();
        set.dedup();
        set
    };
    if labels.len() < 2 {
        bail!("chord sit requires >= 2 distinct class labels, found {labels:?}");
    }
    Ok(labels)
}

/// Fit a `SmallDecideHead` + `SmallChord` probability-space fusion gate (`b_g` init `-6.0`) over
/// Small's frozen hidden vectors and optional frozen Nano probabilities (NEVER mutates Nano).
pub fn run_chord_sit(
    rows: &[DecideBoardRow],
    cfg: &ChordSitConfig,
    gen: Option<&InklingDualGenerator>,
    mut frozen_nano: Option<(&mut NanoEngine<CpuDevice<f32>>, &str)>,
    out_path: Option<&Path>,
) -> Result<(SmallChord, ChordSitSummary)> {
    cfg.validate()?;
    if rows.is_empty() {
        bail!("run_chord_sit: rows must be non-empty");
    }
    let t0 = Instant::now();
    let labels = infer_labels(rows, &cfg.labels)?;
    let n_cls = labels.len();

    let mut samples = Vec::with_capacity(rows.len());
    let mut hidden_dim: Option<usize> = None;

    for row in rows {
        let label_idx = labels
            .iter()
            .position(|l| l == &row.label)
            .ok_or_else(|| {
                anyhow!(
                    "row {:?} has label {:?} not in configured labels {:?}",
                    row.id,
                    row.label,
                    labels
                )
            })?;
        let hidden = match &row.small_hidden {
            Some(h) if !h.is_empty() => h.clone(),
            _ => {
                let g = gen.ok_or_else(|| {
                    anyhow!(
                        "row {:?} has no small_hidden and no InklingDualGenerator was provided",
                        row.id
                    )
                })?;
                let lp = cfg
                    .loop_passes
                    .unwrap_or_else(|| g.effective_loop_passes())
                    .max(1);
                g.score_decide_hidden(None, &row.prompt_text(), cfg.branch, lp)?
                    .hidden
            }
        };
        if let Some(hd) = hidden_dim {
            if hidden.len() != hd {
                bail!(
                    "row {:?} hidden len {} != previous hidden_dim {hd}",
                    row.id,
                    hidden.len()
                );
            }
        } else {
            hidden_dim = Some(hidden.len());
        }
        if hidden.iter().any(|v| !v.is_finite()) {
            bail!("row {:?} contains non-finite hidden feature", row.id);
        }

        let nano_map = match &row.nano_probs {
            Some(np) => Some(align_nano_probs(np, &labels, &row.id)?),
            None => match frozen_nano.as_mut() {
                Some((eng, use_name)) => Some(score_row_on_frozen_nano(eng, row, use_name, &labels)?),
                None => None,
            },
        };
        let nano_vec = nano_map
            .as_ref()
            .map(|m| labels.iter().map(|l| m[l]).collect::<Vec<f64>>());
        let nano_h_proj = nano_map
            .as_ref()
            .map(|m| build_nano_proj_features(m, cfg.nano_proj_dim));
        samples.push(PreparedTrainSample {
            hidden,
            label_idx,
            nano_probs_vec: nano_vec,
            nano_probs_map: nano_map,
            nano_h_proj,
        });
    }

    let h_dim = hidden_dim.ok_or_else(|| anyhow!("empty hidden_dim"))?;
    let mut head = SmallDecideHead::zero_init(
        cfg.head_name.clone(),
        labels.clone(),
        h_dim,
        cfg.small_proj_dim,
    )?;

    // Deterministic strided small-scale initialization for `proj_w` so `small_h_proj` starts active
    let proj_scale = 0.25 / (h_dim as f64).sqrt();
    for d in 0..cfg.small_proj_dim {
        for i in (d..h_dim).step_by(cfg.small_proj_dim.max(1)) {
            head.proj_w[d * h_dim + i] = proj_scale;
        }
    }

    // Phase 1: Fit `SmallDecideHead` (`cls_w, cls_b`) on frozen Small hidden states via Adam + L2
    let n_cls_params = n_cls * h_dim + n_cls;
    let mut cls_params = vec![0.0f64; n_cls_params];
    let mut adam_cls = AdamState::new(n_cls_params);
    let inv_n = 1.0 / (samples.len() as f64);

    for _epoch in 0..cfg.head_epochs {
        let mut grads = vec![0.0f64; n_cls_params];
        for s in &samples {
            let mut logits = vec![0.0f64; n_cls];
            let mut mx = f64::NEG_INFINITY;
            for c in 0..n_cls {
                let base = c * h_dim;
                let mut z = cls_params[n_cls * h_dim + c];
                for i in 0..h_dim {
                    z += cls_params[base + i] * (s.hidden[i] as f64);
                }
                mx = mx.max(z);
                logits[c] = z;
            }
            let mut z_sum = 0.0f64;
            for z in &mut logits {
                *z = (*z - mx).exp();
                z_sum += *z;
            }
            for c in 0..n_cls {
                let p = logits[c] / z_sum;
                let diff = (p - if c == s.label_idx { 1.0 } else { 0.0 }) * inv_n;
                grads[n_cls * h_dim + c] += diff;
                let base = c * h_dim;
                for i in 0..h_dim {
                    grads[base + i] += diff * (s.hidden[i] as f64);
                }
            }
        }
        // L2 decay on weights (not biases)
        for i in 0..(n_cls * h_dim) {
            grads[i] += cfg.l2_reg * cls_params[i];
        }
        adam_cls.step(&mut cls_params, &grads, cfg.lr_head)?;
    }
    head.cls_w.copy_from_slice(&cls_params[..n_cls * h_dim]);
    head.cls_b.copy_from_slice(&cls_params[n_cls * h_dim..]);

    // Precompute Small predictions from the fitted head
    let mut small_preds: Vec<(Vec<f64>, f64)> = Vec::with_capacity(samples.len());
    for s in &samples {
        let (pv, _) = head.predict_vec(&s.hidden)?;
        let top = pv.iter().copied().fold(0.0f64, f64::max);
        small_preds.push((pv, top));
    }

    let gate_cfg = ChordGateConfig {
        small_proj_dim: cfg.small_proj_dim,
        nano_proj_dim: cfg.nano_proj_dim,
        bias_init: cfg.bias_init,
        gate_enabled: true,
    };
    let mut chord = SmallChord::zero_init(gate_cfg.clone(), h_dim, &[])?;

    // Phase 2: Fit `SmallChord` gate (`w_g, b_g` anchored at `bias_init = -6.0`) + `proj_w, proj_b`
    let paired_indices: Vec<usize> = samples
        .iter()
        .enumerate()
        .filter_map(|(i, s)| s.nano_probs_vec.as_ref().map(|_| i))
        .collect();

    if !paired_indices.is_empty() && cfg.gate_epochs > 0 {
        let in_dim = gate_cfg.input_dim();
        let proj_w_len = cfg.small_proj_dim * h_dim;
        let proj_b_len = cfg.small_proj_dim;
        // Pack `[w_g (in_dim), b_g (1), proj_w (proj_w_len), proj_b (proj_b_len)]`
        let off_bg = in_dim;
        let off_pw = in_dim + 1;
        let off_pb = off_pw + proj_w_len;
        let total_p = off_pb + proj_b_len;

        let mut g_params = vec![0.0f64; total_p];
        g_params[off_bg] = cfg.bias_init;
        g_params[off_pw..off_pb].copy_from_slice(&head.proj_w);
        g_params[off_pb..].copy_from_slice(&head.proj_b);

        let mut adam_gate = AdamState::new(total_p);
        let inv_np = 1.0 / (paired_indices.len() as f64);

        for _epoch in 0..cfg.gate_epochs {
            let mut grads = vec![0.0f64; total_p];
            for &si in &paired_indices {
                let s = &samples[si];
                let (ref ps, ps_top) = small_preds[si];
                let pn = s.nano_probs_vec.as_ref().unwrap();
                let pn_top = pn.iter().copied().fold(0.0f64, f64::max);
                let nh = s.nano_h_proj.as_ref().unwrap();

                // Compute `small_h_proj = tanh(proj_w * h + proj_b)`
                let mut sh = vec![0.0f64; cfg.small_proj_dim];
                for d in 0..cfg.small_proj_dim {
                    let base = off_pw + d * h_dim;
                    let mut acc = g_params[off_pb + d];
                    for i in 0..h_dim {
                        acc += g_params[base + i] * (s.hidden[i] as f64);
                    }
                    sh[d] = acc.tanh();
                }

                // Gate input `x = [sh; nh; |ps_top - 0.5|; |pn_top - 0.5|]`
                let mut z = g_params[off_bg];
                for d in 0..cfg.small_proj_dim {
                    z += g_params[d] * sh[d];
                }
                for d in 0..cfg.nano_proj_dim {
                    z += g_params[cfg.small_proj_dim + d] * nh[d];
                }
                let f_s = (ps_top - 0.5).abs();
                let f_n = (pn_top - 0.5).abs();
                z += g_params[cfg.small_proj_dim + cfg.nano_proj_dim] * f_s;
                z += g_params[cfg.small_proj_dim + cfg.nano_proj_dim + 1] * f_n;

                let g = sigmoid_f64(z);
                let p_s_y = ps[s.label_idx];
                let p_n_y = pn[s.label_idx];
                let p_c_y = ((1.0 - g) * p_s_y + g * p_n_y).max(1e-12);
                let dl_dz = -((p_n_y - p_s_y) / p_c_y) * g * (1.0 - g) * inv_np;

                grads[off_bg] += dl_dz;
                for d in 0..cfg.small_proj_dim {
                    grads[d] += dl_dz * sh[d];
                }
                for d in 0..cfg.nano_proj_dim {
                    grads[cfg.small_proj_dim + d] += dl_dz * nh[d];
                }
                grads[cfg.small_proj_dim + cfg.nano_proj_dim] += dl_dz * f_s;
                grads[cfg.small_proj_dim + cfg.nano_proj_dim + 1] += dl_dz * f_n;

                // Backprop through `sh[d] = tanh(...)` into `proj_w, proj_b`
                for d in 0..cfg.small_proj_dim {
                    let dl_da = dl_dz * g_params[d] * (1.0 - sh[d] * sh[d]);
                    grads[off_pb + d] += dl_da;
                    let base = off_pw + d * h_dim;
                    for i in 0..h_dim {
                        grads[base + i] += dl_da * (s.hidden[i] as f64);
                    }
                }
            }
            // L2 regularization anchoring w_g -> 0 and b_g -> bias_init
            for i in 0..in_dim {
                grads[i] += cfg.l2_reg * g_params[i];
            }
            grads[off_bg] += cfg.l2_reg * (g_params[off_bg] - cfg.bias_init);
            for i in off_pw..total_p {
                grads[i] += cfg.l2_reg * g_params[i];
            }
            adam_gate.step(&mut g_params, &grads, cfg.lr_gate)?;
        }

        chord.gate.w_g.copy_from_slice(&g_params[..in_dim]);
        chord.gate.b_g = g_params[off_bg];
        head.proj_w.copy_from_slice(&g_params[off_pw..off_pb]);
        head.proj_b.copy_from_slice(&g_params[off_pb..]);
    }

    chord.decide_heads.insert(head.name.clone(), head);
    chord.validate()?;

    // Compute exact final training metrics
    let head_ref = &chord.decide_heads[&cfg.head_name];
    let mut nll_s = 0.0f64;
    let mut acc_s = 0usize;
    let mut nll_n = 0.0f64;
    let mut acc_n = 0usize;
    let mut nll_c = 0.0f64;
    let mut acc_c = 0usize;
    let mut g_sum = 0.0f64;

    for s in &samples {
        let (sp_map, sh_proj) = head_ref.predict(&s.hidden)?;
        let true_lbl = &labels[s.label_idx];
        nll_s -= sp_map[true_lbl].max(1e-12).ln();
        let pred_s = sp_map
            .iter()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map(|(k, _)| k.as_str())
            .unwrap_or("");
        if pred_s == true_lbl {
            acc_s += 1;
        }
        if let (Some(np_map), Some(nh_proj)) = (&s.nano_probs_map, &s.nano_h_proj) {
            nll_n -= np_map[true_lbl].max(1e-12).ln();
            let pred_n = np_map
                .iter()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .map(|(k, _)| k.as_str())
                .unwrap_or("");
            if pred_n == true_lbl {
                acc_n += 1;
            }
            let fused = chord.fuse_probs(&sp_map, np_map, &sh_proj, nh_proj)?;
            nll_c -= fused.probs[true_lbl].max(1e-12).ln();
            if fused.verdict == *true_lbl {
                acc_c += 1;
            }
            g_sum += fused.gate_g;
        }
    }

    if let Some(p) = out_path {
        chord.save_safetensors(p)?;
    }

    let n_pair = paired_indices.len();
    let summary = ChordSitSummary {
        head_name: cfg.head_name.clone(),
        labels,
        hidden_dim: h_dim,
        loop_passes: cfg
            .loop_passes
            .or_else(|| gen.map(|g| g.effective_loop_passes())),
        train_rows: samples.len(),
        nano_paired_rows: n_pair,
        nano_weights_modified: false,
        train_nll_small: nll_s / samples.len() as f64,
        train_nll_nano: (n_pair > 0).then(|| nll_n / n_pair as f64),
        train_nll_chord: (n_pair > 0).then(|| nll_c / n_pair as f64),
        train_acc_small: acc_s as f64 / samples.len() as f64,
        train_acc_nano: (n_pair > 0).then(|| acc_n as f64 / n_pair as f64),
        train_acc_chord: (n_pair > 0).then(|| acc_c as f64 / n_pair as f64),
        b_g_init: cfg.bias_init,
        b_g_final: chord.gate.b_g,
        mean_gate_g: if n_pair > 0 {
            g_sum / n_pair as f64
        } else {
            sigmoid_f64(chord.gate.b_g)
        },
        elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
        out_path: out_path.map(|p| p.display().to_string()),
    };
    Ok((chord, summary))
}

/// CLI entrypoint for `incubator small-chord-sit`.
#[allow(clippy::too_many_arguments)]
pub fn run_small_chord_sit_cli(
    train_board: &Path,
    out_path: &Path,
    model_dir: Option<&Path>,
    dual_ckpt: Option<&Path>,
    nano_bundle: Option<&Path>,
    nano_use: &str,
    k_layers: usize,
    kv_quant: KvQuantMode,
    device: &str,
    limit: Option<usize>,
    cfg: &ChordSitConfig,
) -> Result<ChordSitSummary> {
    cfg.validate()?;
    let rows = load_decide_board(train_board, limit)?;
    let gen = match model_dir {
        Some(mdir) => {
            let _dev = ensure_kv_decode_device("small-chord-sit", device)?;
            let _mcfg = preflight_inkling_eval_ram("small-chord-sit", mdir, k_layers)?;
            Some(InklingDualGenerator::open_from_dir(
                mdir,
                None,
                None,
                dual_ckpt,
                k_layers,
                InklingGeneratorOptions {
                    default_max_tokens: 1,
                    kv_quant,
                    prefill_chunk_size: DEFAULT_PREFILL_CHUNK_SIZE,
                    override_loop_passes: cfg.loop_passes,
                },
            )?)
        }
        None => None,
    };
    let mut nano_engine = match nano_bundle {
        Some(bdir) => Some(NanoEngine::open(
            CpuDevice::<f32>::new(),
            bdir,
            EngineOptions::default(),
        )?),
        None => None,
    };
    let nano_ref = nano_engine.as_mut().map(|e| (e, nano_use));
    let (_chord, summary) = run_chord_sit(&rows, cfg, gen.as_ref(), nano_ref, Some(out_path))?;
    Ok(summary)
}

// ---------------------------------------------------------------------------
// Dual-Depth Board Evaluator (`small-decide-eval`)
// ---------------------------------------------------------------------------

/// Calibration, discrimination, and calm false-alarm metrics for one model slice.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct DecideSliceMetrics {
    pub n_rows: usize,
    pub accuracy: f64,
    pub ece: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub auroc: Option<f64>,
    pub calm_total: usize,
    pub calm_false_alarms: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub calm_far: Option<f64>,
}

/// Metrics at one context depth (`shallow` standalone vs `deep` after long history).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct DecideDepthReport {
    pub depth_label: String,
    pub prefix_tokens: usize,
    pub small_only: DecideSliceMetrics,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub nano_only: Option<DecideSliceMetrics>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub chord: Option<DecideSliceMetrics>,
    pub mean_gate_g: f64,
    pub prefix_cache_hits: usize,
    pub prefix_cache_misses: usize,
    pub prefill_tokens_recomputed_after_first: usize,
    pub elapsed_ms: f64,
}

/// Delta (`deep - shallow`) summary proving long history does not dull decision calibration.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct DualDepthDelta {
    pub small_acc_delta: f64,
    pub small_ece_delta: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub small_auroc_delta: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub chord_acc_delta: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub chord_ece_delta: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub chord_auroc_delta: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub chord_calm_far_delta: Option<f64>,
}

/// Complete Dual-Depth board evaluation report (`shallow` standalone + `deep` after history).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct DualDepthEvalReport {
    pub head_name: String,
    pub labels: Vec<String>,
    pub calm_label: String,
    pub loop_passes: usize,
    pub shallow: DecideDepthReport,
    pub deep: DecideDepthReport,
    pub delta_deep_minus_shallow: DualDepthDelta,
}

#[derive(Clone, Debug)]
pub struct DecideEvalConfig {
    pub head_name: String,
    pub calm_label: String,
    /// Optional explicit middle loop pass override (`>= 1`); `None` resolves to `gen.effective_loop_passes()`
    /// (native `cfg.loop_num_passes`, e.g. `K = 3`) so Stage-3 eval matches `serve-small` 1:1.
    pub loop_passes: Option<usize>,
    pub branch: FinalBranch,
    /// Shared history text prepended in the deep pass (when `deep_prefix_ids` is None).
    pub deep_history_text: Option<String>,
    /// Exact token IDs prepended in the deep pass (takes precedence over `deep_history_text`).
    pub deep_prefix_ids: Option<Vec<u32>>,
    /// Synthetic history length in tokens used when neither `deep_history_text` nor `deep_prefix_ids` is set.
    pub synthetic_history_tokens: usize,
}

impl Default for DecideEvalConfig {
    fn default() -> Self {
        Self {
            head_name: "default".to_string(),
            calm_label: "no".to_string(),
            loop_passes: None,
            branch: FinalBranch::Deterministic,
            deep_history_text: None,
            deep_prefix_ids: None,
            synthetic_history_tokens: 65_536,
        }
    }
}

fn binary_auroc(scores_and_labels: &[(f64, bool)]) -> Option<f64> {
    let mut n_pos = 0usize;
    let mut n_neg = 0usize;
    for &(_, is_pos) in scores_and_labels {
        if is_pos {
            n_pos += 1;
        } else {
            n_neg += 1;
        }
    }
    if n_pos == 0 || n_neg == 0 {
        return None;
    }
    let mut pairs = scores_and_labels.to_vec();
    pairs.sort_by(|a, b| a.0.total_cmp(&b.0));
    // Mann-Whitney U with exact average rank on ties
    let mut rank_sum_pos = 0.0f64;
    let mut i = 0usize;
    while i < pairs.len() {
        let mut j = i + 1;
        while j < pairs.len() && pairs[j].0 == pairs[i].0 {
            j += 1;
        }
        let avg_rank = 0.5 * ((i + 1) as f64 + (j as f64));
        for &(_, is_pos) in &pairs[i..j] {
            if is_pos {
                rank_sum_pos += avg_rank;
            }
        }
        i = j;
    }
    let u = rank_sum_pos - (n_pos * (n_pos + 1)) as f64 * 0.5;
    Some((u / (n_pos as f64 * n_neg as f64)).clamp(0.0, 1.0))
}

fn compute_slice_metrics(
    labels: &[String],
    calm_label: &str,
    rows: &[DecideBoardRow],
    preds: &[BTreeMap<String, f64>],
) -> DecideSliceMetrics {
    let n = rows.len();
    let mut correct = 0usize;
    let mut calm_total = 0usize;
    let mut calm_fa = 0usize;

    // 10-bin Expected Calibration Error (ECE) on top predicted confidence
    let mut bin_count = [0usize; 10];
    let mut bin_conf = [0.0f64; 10];
    let mut bin_acc = [0.0f64; 10];

    for (row, pm) in rows.iter().zip(preds.iter()) {
        let (pred_lbl, pred_conf) = pm
            .iter()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map(|(k, &v)| (k.as_str(), v))
            .unwrap_or(("", 0.0));
        let is_ok = pred_lbl == row.label;
        if is_ok {
            correct += 1;
        }
        let b = ((pred_conf.clamp(0.0, 0.999999) * 10.0) as usize).min(9);
        bin_count[b] += 1;
        bin_conf[b] += pred_conf;
        if is_ok {
            bin_acc[b] += 1.0;
        }
        if row.is_calm_row(calm_label) {
            calm_total += 1;
            if !pred_lbl.eq_ignore_ascii_case(calm_label) {
                calm_fa += 1;
            }
        }
    }

    let mut ece = 0.0f64;
    if n > 0 {
        for b in 0..10 {
            if bin_count[b] > 0 {
                let c = bin_count[b] as f64;
                ece += (c / n as f64) * ((bin_acc[b] / c) - (bin_conf[b] / c)).abs();
            }
        }
    }

    // Exact AUROC: binary on positive (non-calm) class, or macro OvR across classes
    let auroc = if labels.len() == 2 {
        let pos_lbl = labels
            .iter()
            .find(|l| !l.eq_ignore_ascii_case(calm_label))
            .unwrap_or(&labels[1]);
        let pairs: Vec<(f64, bool)> = rows
            .iter()
            .zip(preds.iter())
            .map(|(r, pm)| (pm.get(pos_lbl).copied().unwrap_or(0.0), r.label == *pos_lbl))
            .collect();
        binary_auroc(&pairs)
    } else {
        let mut sum = 0.0f64;
        let mut cnt = 0usize;
        for lbl in labels {
            let pairs: Vec<(f64, bool)> = rows
                .iter()
                .zip(preds.iter())
                .map(|(r, pm)| (pm.get(lbl).copied().unwrap_or(0.0), r.label == *lbl))
                .collect();
            if let Some(a) = binary_auroc(&pairs) {
                sum += a;
                cnt += 1;
            }
        }
        (cnt > 0).then(|| sum / cnt as f64)
    };

    DecideSliceMetrics {
        n_rows: n,
        accuracy: if n > 0 { correct as f64 / n as f64 } else { 0.0 },
        ece,
        auroc,
        calm_total,
        calm_false_alarms: calm_fa,
        calm_far: (calm_total > 0).then(|| calm_fa as f64 / calm_total as f64),
    }
}

fn synthetic_history_ids(vocab: usize, eos: Option<u64>, len: usize) -> Vec<u32> {
    let v = vocab.max(4) as u32;
    let eos_u32 = eos.map(|e| e as u32);
    let mut ids = Vec::with_capacity(len);
    for i in 0..len {
        let mut tok = 1 + ((i as u32).wrapping_mul(31).wrapping_add(7)) % (v - 1);
        if eos_u32 == Some(tok) {
            tok = 1 + (tok % (v - 1));
        }
        ids.push(tok);
    }
    ids
}

fn eval_one_depth(
    depth_label: &str,
    gen: &InklingDualGenerator,
    chord: &SmallChord,
    head: &SmallDecideHead,
    rows: &[DecideBoardRow],
    nano_probs_per_row: &[Option<BTreeMap<String, f64>>],
    cfg: &DecideEvalConfig,
    use_deep_prefix: bool,
) -> Result<DecideDepthReport> {
    let t0 = Instant::now();
    let mut small_preds = Vec::with_capacity(rows.len());
    let mut nano_preds = Vec::new();
    let mut chord_preds = Vec::new();
    let mut nano_rows_sub = Vec::new();
    let mut g_sum = 0.0f64;
    let mut cache_hits = 0usize;
    let mut cache_misses = 0usize;
    let mut recomputed_after_first = 0usize;
    let mut observed_prefix_tokens = 0usize;

    let deep_ids = if use_deep_prefix {
        match (&cfg.deep_prefix_ids, &cfg.deep_history_text) {
            (Some(ids), _) => Some(ids.clone()),
            (None, Some(_)) => None,
            (None, None) => Some(synthetic_history_ids(
                gen.cfg().unpadded_vocab_size,
                gen.cfg().eos_token_id,
                cfg.synthetic_history_tokens.max(1),
            )),
        }
    } else {
        None
    };

    let effective_k = cfg
        .loop_passes
        .unwrap_or_else(|| gen.effective_loop_passes())
        .max(1);

    for (idx, row) in rows.iter().enumerate() {
        let ext = if use_deep_prefix {
            if let Some(ref pids) = deep_ids {
                // Always tokenize `row.prompt_text()` via the generator's real `tokenizer.json`
                // so shallow & deep passes use identical suffix tokens with zero truncation skew.
                gen.score_decide_hidden_with_prefix_ids(
                    pids.clone(),
                    &row.prompt_text(),
                    cfg.branch,
                    effective_k,
                )?
            } else {
                gen.score_decide_hidden(
                    cfg.deep_history_text.as_deref(),
                    &row.prompt_text(),
                    cfg.branch,
                    effective_k,
                )?
            }
        } else {
            gen.score_decide_hidden(None, &row.prompt_text(), cfg.branch, effective_k)?
        };

        if ext.prefix_cache_hit {
            cache_hits += 1;
        } else {
            cache_misses += 1;
        }
        if idx > 0 {
            recomputed_after_first += ext.prefill_tokens_recomputed;
        }
        observed_prefix_tokens = observed_prefix_tokens.max(ext.prefix_tokens);

        let (sp, sh_proj) = head.predict(&ext.hidden)?;
        small_preds.push(sp.clone());

        if let Some(np) = &nano_probs_per_row[idx] {
            let nh_proj = build_nano_proj_features(np, chord.gate_cfg.nano_proj_dim);
            let fused = chord.fuse_probs(&sp, np, &sh_proj, &nh_proj)?;
            g_sum += fused.gate_g;
            nano_preds.push(np.clone());
            chord_preds.push(fused.probs);
            nano_rows_sub.push(row.clone());
        }
    }

    let small_only = compute_slice_metrics(&head.labels, &cfg.calm_label, rows, &small_preds);
    let has_nano = !nano_preds.is_empty();
    let nano_only = has_nano.then(|| {
        compute_slice_metrics(&head.labels, &cfg.calm_label, &nano_rows_sub, &nano_preds)
    });
    let chord_m = has_nano.then(|| {
        compute_slice_metrics(&head.labels, &cfg.calm_label, &nano_rows_sub, &chord_preds)
    });
    let mean_gate_g = if has_nano {
        g_sum / nano_preds.len() as f64
    } else {
        sigmoid_f64(chord.gate.b_g)
    };

    Ok(DecideDepthReport {
        depth_label: depth_label.to_string(),
        prefix_tokens: observed_prefix_tokens,
        small_only,
        nano_only,
        chord: chord_m,
        mean_gate_g,
        prefix_cache_hits: cache_hits,
        prefix_cache_misses: cache_misses,
        prefill_tokens_recomputed_after_first: recomputed_after_first,
        elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
    })
}

/// Evaluate a decision board TWICE — standalone (`shallow`) AND after shared long history (`deep`),
/// reusing `InklingSharedPrefixCache` across every deep row (`0` prefix re-eval after row 0).
pub fn run_dual_depth_decide_eval(
    gen: &InklingDualGenerator,
    chord: &SmallChord,
    rows: &[DecideBoardRow],
    mut frozen_nano: Option<(&mut NanoEngine<CpuDevice<f32>>, &str)>,
    cfg: &DecideEvalConfig,
) -> Result<DualDepthEvalReport> {
    if rows.is_empty() {
        bail!("run_dual_depth_decide_eval: rows must be non-empty");
    }
    if cfg.loop_passes == Some(0) {
        bail!("run_dual_depth_decide_eval: loop_passes must be >= 1 when set");
    }
    let effective_k = cfg
        .loop_passes
        .unwrap_or_else(|| gen.effective_loop_passes())
        .max(1);
    chord.validate()?;
    let head = chord
        .lookup_decide_head(&cfg.head_name, &cfg.head_name)
        .ok_or_else(|| {
            anyhow!(
                "small_chord has no decide_head named {:?} (available: {:?})",
                cfg.head_name,
                chord.decide_heads.keys().collect::<Vec<_>>()
            )
        })?;

    // Collect frozen Nano probabilities once per row (Nano is depth-invariant & 100% read-only).
    let mut nano_probs_per_row = Vec::with_capacity(rows.len());
    for row in rows {
        if !head.labels.iter().any(|l| l == &row.label) {
            bail!(
                "row {:?} label {:?} not in head {:?} labels {:?}",
                row.id,
                row.label,
                head.name,
                head.labels
            );
        }
        let np = match &row.nano_probs {
            Some(m) => Some(align_nano_probs(m, &head.labels, &row.id)?),
            None => match frozen_nano.as_mut() {
                Some((eng, use_name)) => {
                    Some(score_row_on_frozen_nano(eng, row, use_name, &head.labels)?)
                }
                None => None,
            },
        };
        nano_probs_per_row.push(np);
    }

    let shallow = eval_one_depth(
        "shallow_standalone",
        gen,
        chord,
        head,
        rows,
        &nano_probs_per_row,
        cfg,
        false,
    )?;
    let deep = eval_one_depth(
        "deep_after_history",
        gen,
        chord,
        head,
        rows,
        &nano_probs_per_row,
        cfg,
        true,
    )?;

    let delta = DualDepthDelta {
        small_acc_delta: deep.small_only.accuracy - shallow.small_only.accuracy,
        small_ece_delta: deep.small_only.ece - shallow.small_only.ece,
        small_auroc_delta: match (deep.small_only.auroc, shallow.small_only.auroc) {
            (Some(d), Some(s)) => Some(d - s),
            _ => None,
        },
        chord_acc_delta: match (&deep.chord, &shallow.chord) {
            (Some(d), Some(s)) => Some(d.accuracy - s.accuracy),
            _ => None,
        },
        chord_ece_delta: match (&deep.chord, &shallow.chord) {
            (Some(d), Some(s)) => Some(d.ece - s.ece),
            _ => None,
        },
        chord_auroc_delta: match (&deep.chord, &shallow.chord) {
            (Some(d), Some(s)) => match (d.auroc, s.auroc) {
                (Some(da), Some(sa)) => Some(da - sa),
                _ => None,
            },
            _ => None,
        },
        chord_calm_far_delta: match (&deep.chord, &shallow.chord) {
            (Some(d), Some(s)) => match (d.calm_far, s.calm_far) {
                (Some(df), Some(sf)) => Some(df - sf),
                _ => None,
            },
            _ => None,
        },
    };

    Ok(DualDepthEvalReport {
        head_name: head.name.clone(),
        labels: head.labels.clone(),
        calm_label: cfg.calm_label.clone(),
        loop_passes: effective_k,
        shallow,
        deep,
        delta_deep_minus_shallow: delta,
    })
}

/// CLI entrypoint for `incubator small-decide-eval`.
#[allow(clippy::too_many_arguments)]
pub fn run_small_decide_eval_cli(
    model_dir: &Path,
    dual_ckpt: Option<&Path>,
    chord_ckpt: &Path,
    board: &Path,
    nano_bundle: Option<&Path>,
    nano_use: &str,
    history_file: Option<&Path>,
    history_tokens: usize,
    k_layers: usize,
    kv_quant: KvQuantMode,
    chunk_size: usize,
    device: &str,
    limit: Option<usize>,
    head_name: &str,
    calm_label: &str,
    override_loop_passes: Option<usize>,
    branch: FinalBranch,
) -> Result<DualDepthEvalReport> {
    if chunk_size == 0 {
        bail!("small-decide-eval: --chunk-size must be >= 1");
    }
    if override_loop_passes == Some(0) {
        bail!("small-decide-eval: --override-loop-passes must be >= 1");
    }
    if history_file.is_none() && history_tokens == 0 {
        bail!("small-decide-eval: --history-tokens must be >= 1 when --history-file is omitted");
    }
    let _dev = ensure_kv_decode_device("small-decide-eval", device)?;
    let rows = load_decide_board(board, limit)?;
    let deep_history_text = match history_file {
        Some(p) => {
            let txt = fs::read_to_string(p)
                .with_context(|| format!("read --history-file {}", p.display()))?;
            if txt.trim().is_empty() {
                bail!("--history-file {} is empty", p.display());
            }
            Some(txt)
        }
        None => None,
    };
    let mcfg = load_and_validate_inkling_cfg("small-decide-eval", model_dir, k_layers)?;
    let effective_k = override_loop_passes
        .unwrap_or_else(|| mcfg.loop_num_passes.max(1))
        .max(1);
    let start_layer = mcfg.num_hidden_layers - k_layers;
    let est_prefix_toks = match deep_history_text.as_deref() {
        Some(txt) => (txt.len() / 3).max(1),
        None => history_tokens,
    };
    let est_max_suffix_toks = rows
        .iter()
        .map(|r| (r.prompt_text().len() / 3).max(1))
        .max()
        .unwrap_or(1)
        .max(256);
    let est_deep_seq = est_prefix_toks.saturating_add(est_max_suffix_toks);
    let (g_bytes, s_bytes) =
        projected_kv_bytes_for_len(&mcfg, start_layer, effective_k, est_deep_seq, kv_quant);
    let kv_gib = (g_bytes.saturating_add(s_bytes)) as f64 / (1024.0 * 1024.0 * 1024.0);
    let _mcfg = preflight_inkling_eval_ram_with_extra(
        "small-decide-eval",
        model_dir,
        k_layers,
        kv_gib,
    )?;
    let chord = SmallChord::load_safetensors(chord_ckpt)?;
    let gen = InklingDualGenerator::open_from_dir(
        model_dir,
        None,
        None,
        dual_ckpt,
        k_layers,
        InklingGeneratorOptions {
            default_max_tokens: 1,
            kv_quant,
            prefill_chunk_size: chunk_size,
            override_loop_passes,
        },
    )?;
    let mut nano_engine = match nano_bundle {
        Some(bdir) => Some(NanoEngine::open(
            CpuDevice::<f32>::new(),
            bdir,
            EngineOptions::default(),
        )?),
        None => None,
    };
    let nano_ref = nano_engine.as_mut().map(|e| (e, nano_use));
    let eval_cfg = DecideEvalConfig {
        head_name: head_name.to_string(),
        calm_label: calm_label.to_string(),
        loop_passes: Some(effective_k),
        branch,
        deep_history_text,
        deep_prefix_ids: None,
        synthetic_history_tokens: history_tokens,
    };
    run_dual_depth_decide_eval(&gen, &chord, &rows, nano_ref, &eval_cfg)
}

// ---------------------------------------------------------------------------
// Unit & Loopback HTTP Integration Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use std::io::{Read, Write};
    use std::net::{SocketAddr, TcpStream};
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::sync::Arc;
    use std::time::Duration;

    use serde_json::Value;

    use super::*;
    use crate::inkling2::config::Config as InklingConfig;
    use crate::inkling2::held::Tensor as HeldTensor;
    use crate::nano::infer::serve::{DeviceChoice, ServeConfig};
    use crate::small::inkling_dual::tests::synthetic_tiny_inkling;
    use crate::small::inkling_dual::{
        cpu_linear_with_threads, cpu_moe_expert_with_threads, InklingDualTailSnapshot,
    };
    use crate::small::nano_bridge::tests::{minimal_bridge_pack, write_tiny_nano_bundle};
    use crate::small::nano_bridge::{EmbeddedNanoBackend, SmallGenerator};
    use crate::small::serve::spawn_small_server;

    static TEST_SEQ: AtomicU64 = AtomicU64::new(0);

    fn tiny_cfg() -> InklingConfig {
        InklingConfig {
            vocab_size: 48,
            unpadded_vocab_size: 40,
            hidden_size: 16,
            num_hidden_layers: 6,
            num_attention_heads: 4,
            num_key_value_heads: 2,
            head_dim: 4,
            swa_num_attention_heads: 4,
            swa_num_key_value_heads: 2,
            swa_head_dim: 4,
            sliding_window_size: 8,
            d_rel: 4,
            rel_extent: 8,
            log_scaling_n_floor: 4,
            log_scaling_alpha: 0.1,
            sliding: vec![true, true, true, false, true, false],
            rms_norm_eps: 1e-6,
            conv_kernel_size: 2,
            moe_intermediate_size: 16,
            n_routed_experts: 4,
            num_experts_per_tok: 2,
            route_scale: 1.0,
            qk_l2_clip_threshold: 10.0,
            rel_l2_clip_threshold: 10.0,
            n_layers_per_attn_res_block: 2,
            mlp_gate_softcap: 15.0,
            mlp_up_softcap: 15.0,
            final_logit_softcapping: 30.0,
            loop_layer_index_start: 1,
            loop_layer_index_end: 4,
            loop_num_passes: 2,
            loop_gate_rank: 4,
            eos_token_id: Some(7),
        }
    }

    fn http_post_json(addr: SocketAddr, path: &str, body: &str) -> (u16, Value) {
        let raw = format!(
            "POST {path} HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
            body.len()
        );
        let mut s = TcpStream::connect_timeout(&addr, Duration::from_secs(2)).unwrap();
        s.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
        s.write_all(raw.as_bytes()).unwrap();
        let mut buf = Vec::new();
        s.read_to_end(&mut buf).unwrap();
        let txt = String::from_utf8(buf).unwrap();
        let (head, b) = txt.split_once("\r\n\r\n").unwrap();
        let status: u16 = head
            .lines()
            .next()
            .unwrap()
            .split_whitespace()
            .nth(1)
            .unwrap()
            .parse()
            .unwrap();
        (status, serde_json::from_str(b).unwrap())
    }

    #[test]
    fn parallel_cpu_linear_and_moe_match_single_thread_bit_exact() {
        // Large enough to trigger multi-threaded `std::thread::scope` paths for t=1, t=2, t=8!
        let (out, inn) = (512usize, 256usize);
        let w_vals: Vec<f32> = (0..out * inn)
            .map(|i| ((i as f32 * 0.0137).sin()) * 0.25)
            .collect();
        let w = HeldTensor::bf16_from(vec![out, inn], &w_vals);

        for t in [1usize, 2, 8] {
            let x: Vec<f32> = (0..t * inn)
                .map(|i| ((i as f32 * 0.0311).cos()) * 0.5)
                .collect();
            let y1 = cpu_linear_with_threads(&x, t, &w, 1);
            let y4 = cpu_linear_with_threads(&x, t, &w, 4);
            assert_eq!(y1.len(), y4.len());
            let max_d = y1
                .iter()
                .zip(y4.iter())
                .fold(0.0f32, |m, (&a, &b)| m.max((a - b).abs()));
            assert_eq!(
                max_d, 0.0,
                "parallel cpu_linear (t={t}) must be bit-exact with single-threaded: max_d={max_d}"
            );
        }

        // MoE expert parallel parity (`inter * h = 256 * 256 = 65536 >= 32768`)
        let (h, inter) = (256usize, 256usize);
        let xrow: Vec<f32> = (0..h).map(|i| ((i as f32 * 0.07).sin()) * 0.4).collect();
        let gu_vals: Vec<f32> = (0..2 * inter * h)
            .map(|i| ((i as f32 * 0.019).cos()) * 0.1)
            .collect();
        let dn_vals: Vec<f32> = (0..h * inter)
            .map(|i| ((i as f32 * 0.023).sin()) * 0.1)
            .collect();
        let gu = HeldTensor::bf16_from(vec![1, 2 * inter, h], &gu_vals);
        let dn = HeldTensor::bf16_from(vec![1, h, inter], &dn_vals);
        let m1 = cpu_moe_expert_with_threads(&xrow, &gu, &dn, 0, h, inter, 15.0, 15.0, 1);
        let m4 = cpu_moe_expert_with_threads(&xrow, &gu, &dn, 0, h, inter, 15.0, 15.0, 4);
        let max_m = m1
            .iter()
            .zip(m4.iter())
            .fold(0.0f32, |m, (&a, &b)| m.max((a - b).abs()));
        assert_eq!(
            max_m, 0.0,
            "parallel MoE expert must be bit-exact with single-threaded: max_m={max_m}"
        );
    }

    #[test]
    fn small_chord_safetensors_roundtrip_and_fail_closed_guards() {
        let gate_cfg = ChordGateConfig {
            small_proj_dim: 4,
            nano_proj_dim: 4,
            bias_init: DEFAULT_CHORD_BIAS_INIT,
            gate_enabled: true,
        };
        let mut chord = SmallChord::zero_init(gate_cfg, 8, &["hop0"]).unwrap();
        chord.gate.w_g[0] = 0.5;
        chord.gate.b_g = -2.25;
        chord.lens.hops[0].delta_e[0] = 0.125;

        let mut head = SmallDecideHead::zero_init(
            "noul_pairm",
            vec!["no".into(), "yes".into()],
            8,
            4,
        )
        .unwrap();
        head.cls_w[0] = 0.75;
        head.cls_b[1] = -0.25;
        head.proj_w[0] = 0.5;
        chord.decide_heads.insert(head.name.clone(), head);

        let path = std::env::temp_dir().join(format!(
            "small-chord-rt-{}-{}.safetensors",
            std::process::id(),
            TEST_SEQ.fetch_add(1, Ordering::Relaxed)
        ));
        chord.save_safetensors(&path).unwrap();
        let loaded = SmallChord::load_safetensors(&path).unwrap();
        assert_eq!(loaded.gate_cfg, chord.gate_cfg);
        assert!((loaded.gate.b_g - chord.gate.b_g).abs() < 1e-6);
        assert!((loaded.gate.w_g[0] - 0.5).abs() < 1e-6);
        assert!((loaded.lens.hops[0].delta_e[0] - 0.125).abs() < 1e-6);
        assert_eq!(loaded.decide_heads["noul_pairm"].labels, vec!["no", "yes"]);
        assert!((loaded.decide_heads["noul_pairm"].cls_w[0] - 0.75).abs() < 1e-6);

        // Fail-closed on corrupt/wrong-format safetensors
        let bad_path = path.with_extension("bad.safetensors");
        fs::write(&bad_path, b"not-a-safetensors-file").unwrap();
        assert!(SmallChord::load_safetensors(&bad_path).is_err());

        // Fail-closed on NaN injection into chord gate before save
        let mut nan_chord = chord.clone();
        nan_chord.gate.w_g[0] = f64::NAN;
        assert!(nan_chord.save_safetensors(&bad_path).is_err());

        let _ = fs::remove_file(&path);
        let _ = fs::remove_file(&bad_path);
    }

    #[test]
    fn small_chord_sit_learns_head_and_gate_with_frozen_nano() {
        // Construct a clean synthetic dataset where:
        // - For cases 0..8, Small's hidden feature h[0] separates yes/no perfectly.
        // - For cases 8..16, Small's hidden vector is ambiguous (h[0]=0, h[1]=+1) while frozen Nano is crisp!
        //   So the Chord gate learns to shift `g` up on h[1]=+1 and beat Small-only AND Nano-only!
        let mut rows = Vec::new();
        for i in 0..8 {
            let is_yes = i % 2 == 1;
            let mut np = BTreeMap::new();
            np.insert("no".into(), 0.5);
            np.insert("yes".into(), 0.5);
            rows.push(DecideBoardRow {
                id: format!("s_{i}"),
                state: format!("small clear {i}"),
                ask: None,
                label: if is_yes { "yes".into() } else { "no".into() },
                nano_probs: Some(np),
                small_hidden: Some(vec![if is_yes { 2.0 } else { -2.0 }, -1.0, 0.0, 0.0]),
                category: Some(if is_yes { "alert".into() } else { "calm".into() }),
                is_calm: Some(!is_yes),
            });
        }
        for i in 0..8 {
            let is_yes = i % 2 == 1;
            let mut np = BTreeMap::new();
            np.insert("no".into(), if is_yes { 0.05 } else { 0.95 });
            np.insert("yes".into(), if is_yes { 0.95 } else { 0.05 });
            rows.push(DecideBoardRow {
                id: format!("n_{i}"),
                state: format!("nano sharp {i}"),
                ask: None,
                label: if is_yes { "yes".into() } else { "no".into() },
                nano_probs: Some(np),
                small_hidden: Some(vec![0.0, 2.0, 0.0, 0.0]),
                category: Some(if is_yes { "alert".into() } else { "calm".into() }),
                is_calm: Some(!is_yes),
            });
        }

        let cfg = ChordSitConfig {
            head_name: "noul_pairm".into(),
            labels: vec!["no".into(), "yes".into()],
            small_proj_dim: 4,
            nano_proj_dim: 4,
            bias_init: DEFAULT_CHORD_BIAS_INIT,
            head_epochs: 120,
            gate_epochs: 200,
            lr_head: 0.1,
            lr_gate: 0.15,
            l2_reg: 1e-4,
            loop_passes: None,
            branch: FinalBranch::Deterministic,
        };
        let out_p = std::env::temp_dir().join(format!(
            "small-chord-sit-{}-{}.safetensors",
            std::process::id(),
            TEST_SEQ.fetch_add(1, Ordering::Relaxed)
        ));
        let (chord, sum) = run_chord_sit(&rows, &cfg, None, None, Some(&out_p)).unwrap();
        assert!(!sum.nano_weights_modified);
        assert_eq!(sum.train_rows, 16);
        assert_eq!(sum.nano_paired_rows, 16);
        assert!(
            sum.train_acc_chord.unwrap() > sum.train_acc_small,
            "Chord must beat Small-only when Nano resolves ambiguous slice: chord={:?} small={}",
            sum.train_acc_chord,
            sum.train_acc_small
        );
        assert!(
            sum.train_nll_chord.unwrap() < sum.train_nll_small,
            "Chord NLL must beat Small-only NLL: chord={:?} small={}",
            sum.train_nll_chord,
            sum.train_nll_small
        );
        assert!(chord.gate.b_g > DEFAULT_CHORD_BIAS_INIT);
        assert!(out_p.is_file());
        let reloaded = SmallChord::load_safetensors(&out_p).unwrap();
        assert_eq!(reloaded.decide_heads.len(), 1);
        let _ = fs::remove_file(&out_p);
    }

    #[test]
    fn dual_depth_decide_eval_reuses_shared_prefix_cache_and_reports_metrics() {
        let cfg = tiny_cfg();
        let body = synthetic_tiny_inkling(&cfg, 707);
        let tails = InklingDualTailSnapshot::from_body(&body, 2).unwrap();
        let gen = InklingDualGenerator::spawn_with_options(
            body,
            tails,
            None,
            InklingGeneratorOptions {
                default_max_tokens: 1,
                kv_quant: KvQuantMode::Q8_0,
                prefill_chunk_size: 8,
                ..InklingGeneratorOptions::default()
            },
        )
        .unwrap();

        let mut chord = SmallChord::zero_init(
            ChordGateConfig {
                small_proj_dim: 4,
                nano_proj_dim: 4,
                bias_init: DEFAULT_CHORD_BIAS_INIT,
                gate_enabled: true,
            },
            cfg.hidden_size,
            &[],
        )
        .unwrap();
        let mut head = SmallDecideHead::zero_init(
            "small_judge",
            vec!["no".into(), "yes".into()],
            cfg.hidden_size,
            4,
        )
        .unwrap();
        head.cls_w[0] = 0.2;
        head.cls_w[cfg.hidden_size + 1] = 0.2;
        chord.decide_heads.insert(head.name.clone(), head);

        let mut np_calm = BTreeMap::new();
        np_calm.insert("no".into(), 0.9);
        np_calm.insert("yes".into(), 0.1);
        let mut np_alert = BTreeMap::new();
        np_alert.insert("no".into(), 0.1);
        np_alert.insert("yes".into(), 0.9);

        let rows = vec![
            DecideBoardRow {
                id: "r1".into(),
                state: "service healthy steady".into(),
                ask: Some("is there an outage?".into()),
                label: "no".into(),
                nano_probs: Some(np_calm.clone()),
                small_hidden: None,
                category: Some("calm".into()),
                is_calm: Some(true),
            },
            DecideBoardRow {
                id: "r2".into(),
                state: "oom-killed crash loop".into(),
                ask: Some("is there an outage?".into()),
                label: "yes".into(),
                nano_probs: Some(np_alert.clone()),
                small_hidden: None,
                category: Some("outage".into()),
                is_calm: Some(false),
            },
            DecideBoardRow {
                id: "r3".into(),
                state: "normal heartbeat".into(),
                ask: Some("is there an outage?".into()),
                label: "no".into(),
                nano_probs: Some(np_calm),
                small_hidden: None,
                category: Some("calm".into()),
                is_calm: Some(true),
            },
        ];

        // Deep pass uses 24 shared prefix tokens (> chunk_size=8 and > SWA window=8!)
        let deep_ids: Vec<u32> = (0..24).map(|i| 1 + ((i * 7 + 3) % 35) as u32).collect();
        let eval_cfg = DecideEvalConfig {
            head_name: "small_judge".into(),
            calm_label: "no".into(),
            loop_passes: None,
            branch: FinalBranch::Deterministic,
            deep_history_text: None,
            deep_prefix_ids: Some(deep_ids),
            synthetic_history_tokens: 24,
        };
        let rep = run_dual_depth_decide_eval(&gen, &chord, &rows, None, &eval_cfg).unwrap();
        assert_eq!(rep.loop_passes, cfg.loop_num_passes);
        assert_eq!(rep.shallow.prefix_tokens, 0);
        assert_eq!(rep.deep.prefix_tokens, 24);
        assert_eq!(rep.deep.prefix_cache_misses, 1);
        assert_eq!(rep.deep.prefix_cache_hits, 2);
        assert_eq!(rep.deep.prefill_tokens_recomputed_after_first, 0);
        assert!(rep.shallow.small_only.ece.is_finite());
        assert!(rep.deep.small_only.ece.is_finite());
        assert!(rep.deep.chord.is_some());
        assert!(rep.deep.nano_only.is_some());
        assert!(rep.delta_deep_minus_shallow.chord_acc_delta.is_some());
    }

    #[test]
    fn serve_small_with_chord_ckpt_fuses_live_nano_and_small_over_http() {
        let cfg = tiny_cfg();
        let body = synthetic_tiny_inkling(&cfg, 808);
        let tails = InklingDualTailSnapshot::from_body(&body, 2).unwrap();
        let gen = Arc::new(InklingDualGenerator::spawn(body, tails, None, 3).unwrap());

        let bdir = std::env::temp_dir().join(format!(
            "chord-http-nano-{}-{}",
            std::process::id(),
            TEST_SEQ.fetch_add(1, Ordering::Relaxed)
        ));
        write_tiny_nano_bundle(&bdir);
        let nano_weights_before = fs::read(bdir.join("model.safetensors")).unwrap();

        // Build and save a real `small-chord-v1` checkpoint with active gate + `noul_pairm` head
        let mut chord = SmallChord::zero_init(
            ChordGateConfig {
                small_proj_dim: 4,
                nano_proj_dim: 4,
                bias_init: 0.0,
                gate_enabled: true,
            },
            cfg.hidden_size,
            &[],
        )
        .unwrap();
        chord.gate.b_g = 0.0; // g = 0.50 fusion between Small and Nano
        let mut head = SmallDecideHead::zero_init(
            "noul_pairm",
            vec!["no".into(), "yes".into()],
            cfg.hidden_size,
            4,
        )
        .unwrap();
        head.cls_b = vec![-2.0, 2.0];
        chord.decide_heads.insert(head.name.clone(), head);
        let ckpt_p = bdir.join("small_chord.safetensors");
        chord.save_safetensors(&ckpt_p).unwrap();
        let loaded_chord = SmallChord::load_safetensors(&ckpt_p).unwrap();

        let pack = minimal_bridge_pack();
        let backend = Arc::new(
            EmbeddedNanoBackend::open_device(
                &bdir,
                DeviceChoice::Cpu,
                None,
                EngineOptions::default(),
                Some("small-chord-stage3".into()),
                "chord",
                Some(Arc::clone(&gen) as Arc<dyn SmallGenerator>),
            )
            .unwrap()
            .with_decide_heads(
                loaded_chord.decide_heads.clone(),
                loaded_chord.gate_cfg.nano_proj_dim,
            ),
        );
        let srv = spawn_small_server(
            pack,
            loaded_chord,
            backend,
            ServeConfig {
                host: "127.0.0.1".into(),
                port: 0,
                device_label: "nano:cpu+small:cpu".into(),
                max_body_bytes: 65536,
                max_queue: 8,
                timeout_ms: 5000,
            },
        )
        .unwrap();
        let addr = srv.addr();

        // 1a. Confident Nano (`sure >= fast_path_sure_floor`) takes the Embedded Nano fast path
        let (cd_fast, rd_fast) = http_post_json(
            addr,
            "/v1/decide",
            r#"{"use":"well_trim","kind":"noul","state":"hello world","ask":"yes","chord_enabled":true}"#,
        );
        assert_eq!(cd_fast, 200);
        assert_eq!(rd_fast["status"], "answered");
        assert_eq!(rd_fast["used_chord"], false);

        // 1b. Unsure Nano (`temps.noul=4.0` lowers `sure` below fast_path_sure_floor)
        //     triggers live Small hidden extraction + Chord probability fusion (`used_chord=true, chord_g≈0.5`)!
        let (cd, rd) = http_post_json(
            addr,
            "/v1/decide",
            r#"{"use":"well_trim","kind":"noul","state":"hello world","ask":"yes","temps":{"noul":4.0},"chord_enabled":true}"#,
        );
        assert_eq!(cd, 200);
        assert_eq!(rd["status"], "answered");
        assert_eq!(rd["used_chord"], true);
        assert_eq!(rd["verdict"], "yes");
        let cg = rd.get("chord_g").and_then(Value::as_f64).unwrap_or(0.0);
        assert!(
            (cg - 0.5).abs() < 1e-3,
            "expected live chord_g ~ 0.5 from --chord-ckpt, got {cg} (resp={rd})"
        );

        // 2. Live `POST /v1/chat/completions` works simultaneously on the same server
        let (cc, rc) = http_post_json(
            addr,
            "/v1/chat/completions",
            r#"{"messages":[{"role":"user","content":"Think step by step: hello"}],"explicit_mode":"auto","max_tokens":3}"#,
        );
        assert_eq!(cc, 200);
        assert_eq!(rc["final_branch"], "reasoning");

        drop(srv);
        // 3. Frozen Nano weights are 100% byte-for-byte untouched!
        let nano_weights_after = fs::read(bdir.join("model.safetensors")).unwrap();
        assert_eq!(nano_weights_before, nano_weights_after);
        let _ = fs::remove_dir_all(&bdir);
    }

    #[test]
    fn red_review_guards_deep_tok_parity_fast_path_cache_and_strict_ckpt() {
        use std::collections::HashMap;
        use safetensors::tensor::{Dtype as StDtype, TensorView};
        use tokenizers::Tokenizer;

        // HIGH-1: Real tokenizer + >256-byte prompt MUST produce identical suffix_tokens in
        //         both shallow `score_decide_hidden(None, ...)` and deep `score_decide_hidden_with_prefix_ids`.
        let tok_json = serde_json::json!({
            "version": "1.0",
            "model": {
                "type": "WordLevel",
                "vocab": {
                    "<unk>": 0, "alpha": 1, "beta": 2, "gamma": 3, "delta": 4, "omega": 5
                },
                "unk_token": "<unk>"
            },
            "pre_tokenizer": { "type": "Whitespace" }
        });
        let tok = Tokenizer::from_bytes(tok_json.to_string().as_bytes()).unwrap();
        let cfg = tiny_cfg();
        let body = synthetic_tiny_inkling(&cfg, 909);
        let tails = InklingDualTailSnapshot::from_body(&body, 2).unwrap();
        let gen_tok = InklingDualGenerator::spawn_with_options(
            body.clone(),
            tails.clone(),
            Some(tok),
            InklingGeneratorOptions {
                default_max_tokens: 1,
                kv_quant: KvQuantMode::F32,
                prefill_chunk_size: 16,
                ..InklingGeneratorOptions::default()
            },
        )
        .unwrap();
        // > 300 bytes of repeating known tokens (60 words = 60 tokens; raw byte truncation at 256 would differ!)
        let long_ask = std::iter::repeat_n("alpha beta gamma delta omega", 12)
            .collect::<Vec<_>>()
            .join(" ");
        assert!(long_ask.len() > 300);
        let shallow_ext = gen_tok
            .score_decide_hidden(None, &long_ask, FinalBranch::Deterministic, 2)
            .unwrap();
        let deep_ext = gen_tok
            .score_decide_hidden_with_prefix_ids(
                vec![1, 2, 3, 4, 5, 1, 2, 3, 4, 5],
                &long_ask,
                FinalBranch::Deterministic,
                2,
            )
            .unwrap();
        assert_eq!(shallow_ext.suffix_tokens, 60);
        assert_eq!(deep_ext.suffix_tokens, 60);
        assert_eq!(deep_ext.prefix_tokens, 10);

        // HIGH-2: Confident Nano fast-path AND `chord_enabled: false` MUST skip Small hidden
        //         extraction (`0` cache evictions -> chat prefix cache hit preserved!).
        let bdir = std::env::temp_dir().join(format!(
            "chord-fastpath-guard-{}-{}",
            std::process::id(),
            TEST_SEQ.fetch_add(1, Ordering::Relaxed)
        ));
        write_tiny_nano_bundle(&bdir);
        let gen_chat = Arc::new(InklingDualGenerator::spawn(body, tails, None, 2).unwrap());
        let mut chord = SmallChord::zero_init(
            ChordGateConfig {
                small_proj_dim: 4,
                nano_proj_dim: 4,
                bias_init: 0.0,
                gate_enabled: true,
            },
            cfg.hidden_size,
            &[],
        )
        .unwrap();
        let mut head = SmallDecideHead::zero_init(
            "noul_pairm",
            vec!["no".into(), "yes".into()],
            cfg.hidden_size,
            4,
        )
        .unwrap();
        head.cls_b = vec![-2.0, 2.0];
        chord.decide_heads.insert(head.name.clone(), head);
        let pack = minimal_bridge_pack();
        let backend = Arc::new(
            EmbeddedNanoBackend::open_device(
                &bdir,
                DeviceChoice::Cpu,
                None,
                EngineOptions::default(),
                Some("fastpath-guard".into()),
                "chord",
                Some(Arc::clone(&gen_chat) as Arc<dyn SmallGenerator>),
            )
            .unwrap()
            .with_decide_heads(chord.decide_heads.clone(), chord.gate_cfg.nano_proj_dim),
        );
        let srv = spawn_small_server(
            pack,
            chord.clone(),
            backend,
            ServeConfig {
                host: "127.0.0.1".into(),
                port: 0,
                device_label: "nano:cpu+small:cpu".into(),
                max_body_bytes: 65536,
                max_queue: 8,
                timeout_ms: 5000,
            },
        )
        .unwrap();
        let addr = srv.addr();

        // Populate Small chat prefix cache on Final 1 K=3 (no critic escalation -> miss=1, hit=0)
        let (c_chat1, _) = http_post_json(
            addr,
            "/v1/chat/completions",
            r#"{"messages":[{"role":"user","content":"cached chat prompt"}],"explicit_mode":"reasoning","max_tokens":2}"#,
        );
        assert_eq!(c_chat1, 200);
        assert_eq!(gen_chat.prefix_cache_misses(), 1);
        assert_eq!(gen_chat.prefix_cache_hits(), 0);

        // Interleave confident Nano fast-path decide AND unsure `chord_enabled: false` decide:
        // NEITHER may touch Small or evict the chat prefix cache!
        let (c_d1, r_d1) = http_post_json(
            addr,
            "/v1/decide",
            r#"{"use":"well_trim","kind":"noul","state":"hello world","ask":"yes","chord_enabled":true}"#,
        );
        assert_eq!(c_d1, 200);
        assert_eq!(r_d1["used_chord"], false);
        let (c_d2, r_d2) = http_post_json(
            addr,
            "/v1/decide",
            r#"{"use":"well_trim","kind":"noul","state":"hello world","ask":"yes","temps":{"noul":4.0},"chord_enabled":false}"#,
        );
        assert_eq!(c_d2, 200);
        assert_eq!(r_d2["used_chord"], false);
        assert_eq!(gen_chat.prefix_cache_misses(), 1);
        assert_eq!(gen_chat.prefix_cache_hits(), 0);

        // Repeat exact same chat prompt -> MUST still be a prefix cache HIT (misses=1, hits=1)!
        let (c_chat2, _) = http_post_json(
            addr,
            "/v1/chat/completions",
            r#"{"messages":[{"role":"user","content":"cached chat prompt"}],"explicit_mode":"reasoning","max_tokens":2}"#,
        );
        assert_eq!(c_chat2, 200);
        assert_eq!(gen_chat.prefix_cache_misses(), 1);
        assert_eq!(gen_chat.prefix_cache_hits(), 1);
        drop(srv);

        // MEDIUM-1: `SmallChord::load_safetensors` MUST reject extra unconsumed tensors AND duplicate `hm.idx`
        let extra_path = bdir.join("extra_tensor.safetensors");
        let w_g_b: Vec<u8> = vec![0.0f32; chord.gate_cfg.input_dim()]
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect();
        let b_g_b: Vec<u8> = 0.0f32.to_le_bytes().to_vec();
        let extra_b: Vec<u8> = 1.0f32.to_le_bytes().to_vec();
        let mut meta = HashMap::new();
        meta.insert("format".to_string(), "small-chord-v1".to_string());
        meta.insert("gate_cfg".to_string(), serde_json::to_string(&chord.gate_cfg).unwrap());
        meta.insert("mode_router".to_string(), serde_json::to_string(&chord.mode_router).unwrap());
        meta.insert("lens_hidden".to_string(), chord.lens.hidden.to_string());
        meta.insert("lens_hop_names".to_string(), "[]".to_string());
        meta.insert("heads_meta".to_string(), "[]".to_string());
        let raw_extra = safetensors::serialize(
            vec![
                (
                    "chord.gate.w_g".to_string(),
                    TensorView::new(StDtype::F32, vec![chord.gate_cfg.input_dim()], &w_g_b).unwrap(),
                ),
                (
                    "chord.gate.b_g".to_string(),
                    TensorView::new(StDtype::F32, vec![1], &b_g_b).unwrap(),
                ),
                (
                    "chord.rogue.extra".to_string(),
                    TensorView::new(StDtype::F32, vec![1], &extra_b).unwrap(),
                ),
            ],
            Some(meta.clone()),
        )
        .unwrap();
        fs::write(&extra_path, raw_extra).unwrap();
        let err_extra = SmallChord::load_safetensors(&extra_path).unwrap_err().to_string();
        assert!(err_extra.contains("chord.rogue.extra"), "unexpected err: {err_extra}");

        let dup_idx_path = bdir.join("dup_idx.safetensors");
        let cls_w_b = vec![0u8; 2 * 4 * 4];
        let cls_b_b = vec![0u8; 2 * 4];
        let proj_w_b = vec![0u8; 4 * 4 * 4];
        let proj_b_b = vec![0u8; 4 * 4];
        let mut meta_dup = meta;
        meta_dup.insert(
            "heads_meta".to_string(),
            serde_json::json!([
                {"idx": 0, "name": "h_a", "labels": ["no", "yes"], "hidden_dim": 4, "proj_dim": 4, "temperature": 1.0},
                {"idx": 0, "name": "h_b", "labels": ["no", "yes"], "hidden_dim": 4, "proj_dim": 4, "temperature": 1.0}
            ])
            .to_string(),
        );
        let raw_dup = safetensors::serialize(
            vec![
                (
                    "chord.gate.w_g".to_string(),
                    TensorView::new(StDtype::F32, vec![chord.gate_cfg.input_dim()], &w_g_b).unwrap(),
                ),
                (
                    "chord.gate.b_g".to_string(),
                    TensorView::new(StDtype::F32, vec![1], &b_g_b).unwrap(),
                ),
                ("chord.head.0.cls_w".to_string(), TensorView::new(StDtype::F32, vec![2, 4], &cls_w_b).unwrap()),
                ("chord.head.0.cls_b".to_string(), TensorView::new(StDtype::F32, vec![2], &cls_b_b).unwrap()),
                ("chord.head.0.proj_w".to_string(), TensorView::new(StDtype::F32, vec![4, 4], &proj_w_b).unwrap()),
                ("chord.head.0.proj_b".to_string(), TensorView::new(StDtype::F32, vec![4], &proj_b_b).unwrap()),
            ],
            Some(meta_dup),
        )
        .unwrap();
        fs::write(&dup_idx_path, raw_dup).unwrap();
        assert!(SmallChord::load_safetensors(&dup_idx_path).is_err());

        // LOW-1: `align_nano_probs` rejects NaN/negative values; `infer_labels` rejects empty/duplicate explicit labels
        let mut bad_np = BTreeMap::new();
        bad_np.insert("no".into(), -0.1);
        bad_np.insert("yes".into(), 1.1);
        assert!(align_nano_probs(&bad_np, &["no".into(), "yes".into()], "r_neg").is_err());
        let mut nan_np = BTreeMap::new();
        nan_np.insert("no".into(), f64::NAN);
        nan_np.insert("yes".into(), 1.0);
        assert!(align_nano_probs(&nan_np, &["no".into(), "yes".into()], "r_nan").is_err());
        assert!(infer_labels(&[], &["yes".into(), "yes".into()]).is_err());
        assert!(infer_labels(&[], &["yes".into(), " ".into()]).is_err());

        let _ = fs::remove_dir_all(&bdir);
    }

    #[test]
    fn chord_sit_and_decide_eval_default_to_native_k3_and_fail_closed_on_zero() {
        let mut cfg = tiny_cfg();
        cfg.loop_num_passes = 3;
        let body = synthetic_tiny_inkling(&cfg, 919);
        let tails = InklingDualTailSnapshot::from_body(&body, 2).unwrap();
        let gen = InklingDualGenerator::spawn_with_options(
            body,
            tails,
            None,
            InklingGeneratorOptions {
                default_max_tokens: 1,
                kv_quant: KvQuantMode::F32,
                prefill_chunk_size: 8,
                override_loop_passes: None,
            },
        )
        .unwrap();
        assert_eq!(gen.effective_loop_passes(), 3);

        let rows = vec![
            DecideBoardRow {
                id: "k3_r1".into(),
                state: "service nominal all checks green".into(),
                ask: Some("is there an outage?".into()),
                label: "no".into(),
                nano_probs: None,
                small_hidden: None,
                category: Some("calm".into()),
                is_calm: Some(true),
            },
            DecideBoardRow {
                id: "k3_r2".into(),
                state: "fatal crash loop oom killed".into(),
                ask: Some("is there an outage?".into()),
                label: "yes".into(),
                nano_probs: None,
                small_hidden: None,
                category: Some("outage".into()),
                is_calm: Some(false),
            },
        ];

        // 1. Default ChordSitConfig (`loop_passes: None`) resolves to native K = 3 and matches explicit Some(3)
        let sit_default_cfg = ChordSitConfig {
            head_name: "k3_head".into(),
            labels: vec!["no".into(), "yes".into()],
            small_proj_dim: 4,
            nano_proj_dim: 4,
            head_epochs: 10,
            gate_epochs: 5,
            ..ChordSitConfig::default()
        };
        assert_eq!(sit_default_cfg.loop_passes, None);
        let (chord_def, sum_def) = run_chord_sit(&rows, &sit_default_cfg, Some(&gen), None, None).unwrap();
        assert_eq!(sum_def.loop_passes, Some(3));

        let sit_k3_cfg = ChordSitConfig {
            loop_passes: Some(3),
            ..sit_default_cfg.clone()
        };
        let (chord_k3, sum_k3) = run_chord_sit(&rows, &sit_k3_cfg, Some(&gen), None, None).unwrap();
        assert_eq!(sum_k3.loop_passes, Some(3));
        assert_eq!(
            chord_def.decide_heads["k3_head"].cls_w,
            chord_k3.decide_heads["k3_head"].cls_w,
            "default loop_passes=None must match explicit K=3 bit-for-bit"
        );

        // Fail closed on Some(0) in ChordSitConfig
        let bad_sit = ChordSitConfig {
            loop_passes: Some(0),
            ..sit_default_cfg
        };
        assert!(run_chord_sit(&rows, &bad_sit, Some(&gen), None, None).is_err());

        // 2. Default DecideEvalConfig (`loop_passes: None`) resolves to native K = 3 and fails closed on Some(0)
        let eval_def = DecideEvalConfig {
            head_name: "k3_head".into(),
            calm_label: "no".into(),
            synthetic_history_tokens: 12,
            ..DecideEvalConfig::default()
        };
        assert_eq!(eval_def.loop_passes, None);
        let rep_def = run_dual_depth_decide_eval(&gen, &chord_def, &rows, None, &eval_def).unwrap();
        assert_eq!(rep_def.loop_passes, 3);

        let eval_k1 = DecideEvalConfig {
            loop_passes: Some(1),
            ..eval_def.clone()
        };
        let rep_k1 = run_dual_depth_decide_eval(&gen, &chord_def, &rows, None, &eval_k1).unwrap();
        assert_eq!(rep_k1.loop_passes, 1);

        let bad_eval = DecideEvalConfig {
            loop_passes: Some(0),
            ..eval_def
        };
        assert!(run_dual_depth_decide_eval(&gen, &chord_def, &rows, None, &bad_eval).is_err());
    }
}
