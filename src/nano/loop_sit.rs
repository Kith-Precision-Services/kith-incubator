// SPDX-License-Identifier: Apache-2.0
//! Unified Nano v3 looped-trunk trainer (`nano-loop-sit`) for `CpuDevice<f32>` and `VkDevice`.
//!
//! Composes `loop_block::{LoopConfig, LoopParams, encode_looped}`, `body::Body`, `stepper::Stepper`,
//! `blocks::*`, `losses::*`, and `runner::SatOut` to train:
//! - `route-attr`: 6-tensor `route_attr` head (`[20]` attribute logits) + looped trunk with
//!   attribute CE, optional route-profile marginalization loss, and pass-1 KL anchor.
//! - `binary`: 2-layer MLP binary head (`ns` / `bar_stopped` safety gate) + looped trunk with
//!   class-balanced or explicit `pos_weight` BCE, pass-1 binary KL anchor, and `best-val` / `best-sure` pick.
//! - `ladder`: 2-layer MLP `C`-class head (`uns4r` 5-rung urgency / multi-class CE) + looped trunk with
//!   label-smoothed CE and pass-1 categorical KL anchor.
//!
//! Outputs `loop_v3.safetensors` + `loop_v3.json` (and optional merged `model.safetensors` preserving
//! exact native BF16 trunk dtypes).

use std::collections::{BTreeMap, HashSet};
use std::path::Path;
use std::rc::Rc;

use anyhow::{bail, Context, Result};
use rand_chacha::rand_core::{Rng, SeedableRng};
use rand_chacha::ChaCha20Rng;
use safetensors::tensor::{Dtype as StDtype, TensorView};
use safetensors::SafeTensors;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::core::{DType, Device, Life, Op, Tape, Tensor};
use crate::round::adamw::Form;

use super::attr::{
    self, argmax_combo, as_vk, as_vk_tape, batch_loss, draw, init_head, AttrPick, Export as AttrExport,
    LossTape, PickState, Walk as AttrWalk, OUT as ATTR_OUT,
};
use super::attr_body::BodyExport;
use super::blocks::{dropout_mask, fit_mean_sd, mlp_plain, sum_all, zscore_tape};
use super::body::{Body, Cfg, Ckpt};
use super::loop_block::{encode_looped, LoopConfig, LoopParams};
use super::lora::{pool, Pool};
use super::losses::{bce_with_logits, ce_logits, Reduce};
use super::pair::{self, NAMES as PAIR_NAMES, SD_CLAMP};
use super::rope::{Dtype as RopeDtype, Tables};
use super::runner::{beats, SatOut};
use super::sit_mask::{self, Mode};
use super::stepper::{StepCfg, Stepper};
use super::tensors::{self, T64};

/// Logit floor `ln(4)` corresponding to `p = 0.80` for binary safety-gate `best-sure` picking.
pub const LOGIT_FLOOR_SURE: f64 = 1.386_294_361_119_890_6;

/// Task head family trained on top of the looped trunk.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum LoopHeadKind {
    RouteAttr,
    Binary,
    Ladder,
}

impl LoopHeadKind {
    pub fn parse(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "route-attr" | "route_attr" => Ok(Self::RouteAttr),
            "binary" | "ns" | "bar-stopped" | "bar_stopped" => Ok(Self::Binary),
            "ladder" | "uns" | "uns4r" => Ok(Self::Ladder),
            other => bail!("unknown --head {other:?}; expected route-attr|binary|ladder"),
        }
    }

    pub fn as_str(&self) -> &'static str {
        match self {
            Self::RouteAttr => "route-attr",
            Self::Binary => "binary",
            Self::Ladder => "ladder",
        }
    }
}

/// Checkpoint selection strategy across epochs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LoopPick {
    BestVal,
    BestSure,
    AvgSecondHalf,
    Last,
}

impl LoopPick {
    pub fn parse(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "best-val" | "best_val" => Ok(Self::BestVal),
            "best-sure" | "best_sure" => Ok(Self::BestSure),
            "avg" | "avg-second-half" => Ok(Self::AvgSecondHalf),
            "last" => Ok(Self::Last),
            other => bail!("unknown --pick {other:?}; expected best-val|best-sure|avg|last"),
        }
    }
}

/// Full configuration for `nano-loop-sit`.
#[derive(Clone, Debug)]
pub struct LoopSitCfg {
    pub head: LoopHeadKind,
    pub loop_cfg: LoopConfig,
    /// Number of passes trained (`1` for `control_single_pass`, else `2..=loop_cfg.max_passes`, e.g. 2..=6).
    pub train_passes: usize,
    /// When true and `train_passes >= 3`, sample `k_row in 2..=train_passes` per row (curriculum/random pass sampling).
    pub sample_passes: bool,
    /// Pass-2 supervision weight when `train_passes == 3` (normalized with `p3_weight`).
    pub p2_weight: f64,
    /// Pass-3 supervision weight when `train_passes == 3`.
    pub p3_weight: f64,
    /// Weight on KL divergence anchoring looped pass predictions to bare pass-1 predictions.
    pub kl_w: f64,
    /// Route profile loss weight (`route-attr` only).
    pub route_w: f64,
    /// Label smoothing (`ladder` only).
    pub smooth: f64,
    /// Explicit positive-class weight (`binary` only; `None` = auto class-balanced `(N - pos) / max(pos, 1)`).
    pub pos_weight: Option<f64>,
    /// Hidden width for `binary` and `ladder` 2-layer MLP heads.
    pub head_hidden: usize,
    /// Prefix for saved `binary` / `ladder` head tensors (e.g. `"ns_loop_head"`, `"uns_loop_head"`).
    pub head_prefix: String,
    pub epochs: usize,
    pub accumulate: usize,
    pub drop: f64,
    pub seed: i64,
    pub max_t: usize,
    pub ckpt_t: usize,
    pub pick: LoopPick,
    pub fresh_head: bool,
    pub step: StepCfg,
}

impl Default for LoopSitCfg {
    fn default() -> Self {
        Self {
            head: LoopHeadKind::RouteAttr,
            loop_cfg: LoopConfig::default(),
            train_passes: 3,
            sample_passes: false,
            p2_weight: 0.35,
            p3_weight: 0.65,
            kl_w: 0.10,
            route_w: 0.25,
            smooth: 0.0,
            pos_weight: None,
            head_hidden: 64,
            head_prefix: "loop_head".to_string(),
            epochs: 10,
            accumulate: 8,
            drop: 0.1,
            seed: 0,
            max_t: 2048,
            ckpt_t: 256,
            pick: LoopPick::BestVal,
            fresh_head: false,
            step: StepCfg {
                lr: 3e-4,
                wd: 1e-2,
                max_grad_norm: Some(1.0),
                mode: Mode::Off,
                adam_form: Form::Cpu,
                restore_masked: false,
                warmup_steps: 0,
                total_steps: 0,
            },
        }
    }
}

impl LoopSitCfg {
    pub fn validate(&self, n_layers: usize) -> Result<()> {
        self.loop_cfg.validate(n_layers)?;
        if self.epochs == 0 {
            bail!("epochs must be >= 1");
        }
        if self.accumulate == 0 {
            bail!("accumulate must be >= 1");
        }
        if !self.step.lr.is_finite() || self.step.lr <= 0.0 {
            bail!("lr must be finite > 0, got {}", self.step.lr);
        }
        if !self.step.wd.is_finite() || self.step.wd < 0.0 {
            bail!("wd must be finite >= 0, got {}", self.step.wd);
        }
        if !self.drop.is_finite() || !(0.0..1.0).contains(&self.drop) {
            bail!("drop must be finite in [0, 1), got {}", self.drop);
        }
        if !self.kl_w.is_finite() || self.kl_w < 0.0 {
            bail!("kl_w must be finite >= 0, got {}", self.kl_w);
        }
        if !self.route_w.is_finite() || self.route_w < 0.0 {
            bail!("route_w must be finite >= 0, got {}", self.route_w);
        }
        if !self.smooth.is_finite() || !(0.0..=1.0).contains(&self.smooth) {
            bail!("smooth must be finite in [0, 1], got {}", self.smooth);
        }
        if let Some(pw) = self.pos_weight {
            if !pw.is_finite() || pw <= 0.0 {
                bail!("pos_weight must be finite > 0, got {pw}");
            }
        }
        if self.loop_cfg.control_single_pass {
            if self.train_passes != 1 {
                bail!("control_single_pass requires train_passes == 1, got {}", self.train_passes);
            }
        } else if self.train_passes == 0 || self.train_passes > self.loop_cfg.max_passes {
            bail!(
                "train_passes ({}) must be in 1..={}",
                self.train_passes,
                self.loop_cfg.max_passes
            );
        }
        if self.train_passes >= 3 {
            if !self.p2_weight.is_finite()
                || !self.p3_weight.is_finite()
                || self.p2_weight < 0.0
                || self.p3_weight < 0.0
                || (self.p2_weight + self.p3_weight) <= 0.0
            {
                bail!("p2_weight ({}) and p3_weight ({}) must be finite >= 0 with positive sum", self.p2_weight, self.p3_weight);
            }
        }
        if self.head_hidden == 0 {
            bail!("head_hidden must be >= 1");
        }
        if self.head_prefix.trim().is_empty() {
            bail!("head_prefix must not be empty");
        }
        if self.max_t == 0 {
            bail!("max_t must be >= 1");
        }
        if self.pick == LoopPick::BestSure && self.head != LoopHeadKind::Binary {
            bail!("--pick best-sure is only valid for --head binary, not {}", self.head.as_str());
        }
        if self.fresh_head && self.step.mode != Mode::Off {
            bail!("--fresh-head requires --mask off (cannot mask freshly zero-initialized head weights)");
        }
        Ok(())
    }

    /// Return `(pass_idx_1based, normalized_weight)` schedule for training supervision at `row_passes`.
    fn pass_schedule_for(&self, row_passes: usize) -> Vec<(usize, f64)> {
        if self.loop_cfg.control_single_pass || row_passes <= 1 {
            return vec![(1, 1.0)];
        }
        if self.sample_passes {
            return vec![(row_passes, 1.0)];
        }
        if row_passes == 2 {
            return vec![(2, 1.0)];
        }
        if row_passes == 3 {
            let sum = self.p2_weight + self.p3_weight;
            let mut sched = Vec::new();
            if self.p2_weight > 0.0 {
                sched.push((2, self.p2_weight / sum));
            }
            if self.p3_weight > 0.0 {
                sched.push((3, self.p3_weight / sum));
            }
            return sched;
        }
        // row_passes >= 4 (e.g. K=4, 5, 6): linearly increasing weights over passes 2..=row_passes
        let total_w: f64 = (2..=row_passes).map(|k| k as f64).sum();
        (2..=row_passes).map(|k| (k, k as f64 / total_w)).collect()
    }

    /// Choose pass count for one training row (`2..=train_passes` when `sample_passes`, else `train_passes`).
    fn row_passes(&self, rng: &mut ChaCha20Rng) -> usize {
        if self.loop_cfg.control_single_pass || self.train_passes <= 2 || !self.sample_passes {
            return self.train_passes;
        }
        let span = (self.train_passes - 1) as u64;
        2 + (rng.next_u64() % span) as usize
    }
}

/// One labeled sequence row for `binary` or `ladder` loop sits.
#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct SeqRow {
    pub id: String,
    pub ids: Vec<u32>,
    /// Target value (`[0.0, 1.0]` hard or soft KD probability for `binary`; integer class `0..n_classes` for `ladder`).
    pub y: f64,
    /// Optional soft target distribution over `n_classes` for `ladder` knowledge distillation (sum ~= 1.0).
    #[serde(default)]
    pub probs: Option<Vec<f64>>,
    #[serde(default = "default_one_f64")]
    pub row_w: f64,
    #[serde(default = "default_true_bool")]
    pub fit: bool,
}

fn default_one_f64() -> f64 { 1.0 }
fn default_true_bool() -> bool { true }

/// Export directory bundle for `binary` / `ladder` loop sits (`export.json` + `body.safetensors`).
pub struct LoopSeqExport {
    pub body: BodyExport,
    pub n_classes: usize,
    pub rows: Vec<SeqRow>,
    pub mu: Option<Vec<f32>>,
    pub sd: Option<Vec<f32>>,
    pub keep_head: Option<BTreeMap<String, T64>>,
    pub meta: Value,
}

impl LoopSeqExport {
    pub fn read(dir: &Path) -> Result<Self> {
        let meta_txt = std::fs::read_to_string(dir.join("export.json"))
            .with_context(|| format!("read {}/export.json", dir.display()))?;
        let meta: Value = serde_json::from_str(&meta_txt).context("parse export.json")?;
        let body = BodyExport::read(dir, &meta)?;
        let n_classes = meta.get("n_classes").and_then(|v| v.as_u64()).unwrap_or(2) as usize;
        let rows: Vec<SeqRow> = serde_json::from_value(
            meta.get("rows")
                .cloned()
                .context("export.json missing rows array")?,
        )
        .context("parse export.json rows")?;
        if rows.is_empty() {
            bail!("export.json contains zero rows");
        }
        for (idx, r) in rows.iter().enumerate() {
            if r.ids.is_empty() {
                bail!("row {idx} ({}) has empty token ids", r.id);
            }
            if !r.y.is_finite() {
                bail!("row {idx} ({}) has non-finite target y", r.id);
            }
            if !r.row_w.is_finite() || r.row_w < 0.0 {
                bail!("row {idx} ({}) has invalid row_w {}", r.id, r.row_w);
            }
        }
        let mu = meta.get("mu").and_then(|v| serde_json::from_value::<Vec<f32>>(v.clone()).ok());
        let sd = meta.get("sd").and_then(|v| serde_json::from_value::<Vec<f32>>(v.clone()).ok());
        if let Some(ref m) = mu {
            if m.len() != body.cfg.hidden {
                bail!("export mu len {} != hidden {}", m.len(), body.cfg.hidden);
            }
        }
        if let Some(ref s) = sd {
            if s.len() != body.cfg.hidden {
                bail!("export sd len {} != hidden {}", s.len(), body.cfg.hidden);
            }
        }
        let keep_head = if let Some(kf) = meta.get("keep_file").and_then(|v| v.as_str()) {
            Some(tensors::read(&dir.join(kf))?)
        } else {
            None
        };
        Ok(Self { body, n_classes, rows, mu, sd, keep_head, meta })
    }
}

/// Optional resumed loop sidecar weights (`loop.*`).
pub fn load_resume_loop(path: &Path) -> Result<BTreeMap<String, T64>> {
    tensors::read(path).with_context(|| format!("load resume loop sidecar {}", path.display()))
}

// ---------------------------------------------------------------------------
// KL anchor helpers (pure core::Op on Tape<D>, zero new shaders)
// ---------------------------------------------------------------------------

/// Categorical KL divergence `KL(p_ref || softmax(z_k)) = sum_c p_ref[c] * (log p_ref[c] - log softmax(z_k)[c])`
/// where `p_ref` is detached host probabilities `[B, C]` (computed from bare pass-1 logits).
fn categorical_kl_to_ref<D: Device + 'static>(
    tape: &mut Tape<D>,
    z_k: &Tensor,
    z_ref_vals: &[f64],
    tag: &str,
) -> Result<Tensor> {
    let (b, c) = match z_k.shape[..] {
        [b, c] if b * c == z_ref_vals.len() && c >= 2 => (b, c),
        _ => bail!("categorical_kl_to_ref shape mismatch {:?} vs {}", z_k.shape, z_ref_vals.len()),
    };
    let lp_k = tape.op(Op::LogSoftmax { chunk: b }, &[z_k])?;
    let mut coeff = vec![0.0f64; b * c];
    let mut ent = 0.0f64;
    for row in 0..b {
        let sl = &z_ref_vals[row * c..(row + 1) * c];
        let mx = sl.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let exps: Vec<f64> = sl.iter().map(|&v| (v - mx).exp()).collect();
        let sum_e: f64 = exps.iter().sum::<f64>().max(1e-30);
        for j in 0..c {
            let p = exps[j] / sum_e;
            coeff[row * c + j] = -p / b as f64;
            if p > 1e-30 {
                ent += p * p.ln() / b as f64;
            }
        }
    }
    let wt = tape.input(&format!("loop.kl.w.{tag}"), &[b, c], DType::F32, &coeff)?;
    let prod = tape.op(Op::Mul, &[&lp_k, &wt])?;
    let ce_term = sum_all(tape, &prod)?;
    let ent_t = tape.input(&format!("loop.kl.ent.{tag}"), &[1], DType::F32, &[ent])?;
    Ok(tape.op(Op::Add, &[&ce_term, &ent_t])?)
}

/// Binary KL divergence `KL(sigmoid(z_ref) || sigmoid(z_k))` for `z_k [1, 1]`.
fn binary_kl_to_ref<D: Device + 'static>(
    tape: &mut Tape<D>,
    z_k: &Tensor,
    z_ref: f64,
    tag: &str,
) -> Result<Tensor> {
    let zeros = tape.input(&format!("loop.bkl.z0.{tag}"), &[1, 1], DType::F32, &[0.0])?;
    let pair_k = tape.op(Op::Concat, &[&zeros, z_k])?;
    categorical_kl_to_ref(tape, &pair_k, &[0.0, z_ref], tag)
}

/// Soft cross-entropy `-row_w * sum_c (p_c / sum_p) * log_softmax(z)[c]` for knowledge distillation.
fn soft_ce_logits<D: Device + 'static>(
    tape: &mut Tape<D>,
    z: &Tensor,
    probs: &[f64],
    row_w: f64,
    tag: &str,
) -> Result<Tensor> {
    let c = probs.len();
    if z.shape != [1, c] || c < 2 {
        bail!("soft_ce_logits shape mismatch: z={:?}, probs len={c}", z.shape);
    }
    let sum_p: f64 = probs.iter().sum::<f64>().max(1e-12);
    let lp = tape.op(Op::LogSoftmax { chunk: 1 }, &[z])?;
    let coeff: Vec<f64> = probs.iter().map(|&p| -row_w * (p / sum_p)).collect();
    let wt = tape.input(&format!("loop.softce.w.{tag}"), &[1, c], DType::F32, &coeff)?;
    let prod = tape.op(Op::Mul, &[&lp, &wt])?;
    sum_all(tape, &prod)
}

/// Group-wise KL divergence across the 5 `route_attr` groups (`attr::GROUPS`, total 20 logits).
fn route_attr_kl_to_ref<D: Device + 'static>(
    tape: &mut Tape<D>,
    z_k: &Tensor,
    z_ref_20: &[f64],
    tag: &str,
) -> Result<Tensor> {
    let z_flat = tape.op(Op::Reshape { shape: Rc::from(vec![ATTR_OUT, 1]) }, &[z_k])?;
    let mut acc_loss: Option<Tensor> = None;
    for (gi, &(_, lo, hi)) in attr::GROUPS.iter().enumerate() {
        let gs = hi - lo;
        let ids: Rc<[u32]> = Rc::from((lo as u32..hi as u32).collect::<Vec<_>>());
        let g_col = tape.op(Op::GetRows { ids }, &[&z_flat])?;
        let g_row = tape.op(Op::Reshape { shape: Rc::from(vec![1, gs]) }, &[&g_col])?;
        let kl_g = categorical_kl_to_ref(tape, &g_row, &z_ref_20[lo..hi], &format!("{tag}.g{gi}"))?;
        acc_loss = Some(match acc_loss {
            None => kl_g,
            Some(prev) => tape.op(Op::Add, &[&prev, &kl_g])?,
        });
    }
    Ok(tape.op(Op::Scale(1.0 / attr::GROUPS.len() as f64), &[&acc_loss.unwrap()])?)
}

/// Collect diagnostic gate/LoRA magnitudes from trained loop parameter vectors.
fn loop_weight_stats(names: &[String], weights: &[Vec<f32>]) -> Value {
    let mut g_res = 0.0f32;
    let mut g_glob = 0.0f32;
    let mut glob_up_max = 0.0f32;
    let mut b_max = 0.0f32;
    for (n, w) in names.iter().zip(weights) {
        if n == "loop.g_res" && !w.is_empty() {
            g_res = w[0];
        } else if n == "loop.g_glob" && !w.is_empty() {
            g_glob = w[0];
        } else if n == "loop.glob_up.weight" {
            glob_up_max = w.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        } else if n.starts_with("loop.b") && n.ends_with("_B") {
            b_max = w.iter().fold(b_max, |m, v| m.max(v.abs()));
        }
    }
    json!({
        "g_res": g_res,
        "tanh_g_res": (g_res as f64).tanh(),
        "g_glob": g_glob,
        "scale_g_glob": 1.0 + (g_glob as f64).tanh(),
        "glob_up_abs_max": glob_up_max,
        "lora_b_abs_max": b_max,
    })
}

fn enable_vk_recording_and_l4<D: Device + 'static>(
    tape: &mut Tape<D>,
    body: &Body,
    log: &mut dyn FnMut(&str),
) -> Result<()> {
    if let Some(vk) = as_vk(&mut tape.dev) {
        vk.record = std::env::var("INCUBATOR_VK_RECORD").as_deref() != Ok("0");
    }
    let has_cm = matches!(as_vk(&mut tape.dev), Some(vk) if vk.gpu.coopmat_bf16);
    if has_cm {
        let vt = as_vk_tape(tape).context("bf16 shadow requires Vulkan tape")?;
        let n = body.shadow_bf16(vt)?;
        log(&format!("bf16 shadow: {n} frozen trunk weights shadowed for cooperative matrix matmul"));
    }
    Ok(())
}

fn init_loop_params<D: Device + 'static>(
    tape: &mut Tape<D>,
    body_cfg: &Cfg,
    cfg: &LoopSitCfg,
    resume_loop: Option<&BTreeMap<String, T64>>,
) -> Result<LoopParams> {
    match resume_loop {
        Some(w) => LoopParams::load(tape, body_cfg, cfg.loop_cfg.clone(), w, "", true),
        None => LoopParams::birth(tape, body_cfg, cfg.loop_cfg.clone(), cfg.seed.rem_euclid(1 << 62) as u64 * 7919 + 1),
    }
}

// ---------------------------------------------------------------------------
// 1) Route-Attr Looped Sit (`--head route-attr`)
// ---------------------------------------------------------------------------

/// Train `route_attr` + Nano v3 looped trunk (`LoopParams`) over `AttrExport` + `BodyExport`.
pub fn sit_loop_route_attr<D: Device + 'static>(
    dev: D,
    ex: &AttrExport,
    be: &BodyExport,
    cfg: &LoopSitCfg,
    resume_loop: Option<&BTreeMap<String, T64>>,
    log: &mut dyn FnMut(&str),
) -> Result<SatOut> {
    cfg.validate(be.cfg.layers)?;
    let h = ex.h;
    if be.cfg.hidden != h {
        bail!("body hidden {} != attr export hidden {h}", be.cfg.hidden);
    }
    if ex.ids_bare.len() != ex.rows.len()
        || ex.ids_kind.len() != ex.rows.len()
        || ex.ids_bare.iter().any(|v| v.is_empty())
        || ex.ids_kind.iter().any(|v| v.is_empty())
    {
        bail!("attr export missing token ids for one or more rows");
    }

    let t0 = std::time::Instant::now();
    let mut tape = Tape::new(dev);
    let body = Body::load(&mut tape, be.cfg.clone(), &be.weights, "", DType::F32, false)?;
    enable_vk_recording_and_l4(&mut tape, &body, log)?;
    let lp = init_loop_params(&mut tape, &be.cfg, cfg, resume_loop)?;

    let longest = ex
        .ids_bare
        .iter()
        .chain(&ex.ids_kind)
        .map(Vec::len)
        .filter(|&l| l <= cfg.max_t)
        .max()
        .unwrap_or(1)
        .min(cfg.max_t);
    let tables = Tables::new(longest, be.cfg.head_dim, be.cfg.theta, RopeDtype::F32);

    // Initialize 6-tensor route_attr head + loop.* params
    let sh_attr = attr::shapes(h);
    let walk_stub = AttrWalk {
        seed: cfg.seed,
        epochs: cfg.epochs,
        lr: cfg.step.lr,
        wd: cfg.step.wd,
        drop: cfg.drop,
        route_w: cfg.route_w,
        accumulate: cfg.accumulate,
        mode: cfg.step.mode.clone(),
        adam_form: cfg.step.adam_form,
        fresh_head: cfg.fresh_head,
        pick: if cfg.pick == LoopPick::AvgSecondHalf { AttrPick::Avg } else { AttrPick::BestVal },
    };
    let head0 = init_head(ex, &walk_stub)?;
    let mut names: Vec<String> = PAIR_NAMES.iter().map(|n| format!("route_attr.{n}")).collect();
    let mut params: Vec<Tensor> = Vec::new();
    let mut inits: Vec<Vec<f32>> = Vec::new();
    for (i, s) in sh_attr.iter().enumerate() {
        let vals64: Vec<f64> = head0[i].iter().map(|&v| v as f64).collect();
        params.push(tape.leaf(&format!("attr.{}", PAIR_NAMES[i]), s, DType::F32, &vals64, Life::Persistent, true)?);
        inits.push(head0[i].clone());
    }
    for (n, t) in lp.named_params() {
        let v: Vec<f32> = tape.read(&t)?.into_iter().map(|x| x as f32).collect();
        names.push(n);
        params.push(t);
        inits.push(v);
    }

    // Build magnitude mask claims (route_attr against keep; loop.* against resume_loop if provided)
    let mut mask_params: Vec<sit_mask::Param> = (0..6)
        .map(|i| sit_mask::Param { name: &names[i], shape: &sh_attr[i], data: &ex.keep[i], trainable: true })
        .collect();
    let mut loaded: HashSet<String> = names[..6].iter().cloned().collect();
    let resume_vecs: Vec<(String, Vec<usize>, Vec<f32>)> = match resume_loop {
        Some(rw) => names[6..]
            .iter()
            .zip(&params[6..])
            .filter_map(|(n, t)| rw.get(n).map(|w| (n.clone(), t.shape.to_vec(), w.f32())))
            .collect(),
        None => Vec::new(),
    };
    for (n, s, d) in &resume_vecs {
        loaded.insert(n.clone());
        mask_params.push(sit_mask::Param { name: n, shape: s, data: d, trainable: true });
    }
    let claims = sit_mask::build(&cfg.step.mode, &mask_params, &loaded);
    let claimed: usize = claims.values().map(|c| c.iter().filter(|&&b| b).count()).sum();
    let mut stepper = Stepper::new(&mut tape, &params, names.clone(), &inits, claims, Vec::new(), &cfg.step)?;

    let negmu: Vec<f64> = ex.mu.iter().map(|&m| -(m as f64)).collect();
    let inv_sd: Vec<f64> = ex.sd.iter().map(|&s| 1.0 / s.max(SD_CLAMP) as f64).collect();
    let nm = tape.leaf("loop.attr.negmu", &[h], DType::F32, &negmu, Life::Persistent, false)?;
    let isd = tape.leaf("loop.attr.inv_sd", &[h], DType::F32, &inv_sd, Life::Persistent, false)?;
    let lt = LossTape::new(&mut tape, &ex.route_table, ex.n_house)?;

    let long = |i: usize| ex.ids_bare[i].len().max(ex.ids_kind[i].len()) > cfg.max_t;
    let fit: Vec<usize> = (0..ex.rows.len()).filter(|&i| ex.rows[i].fit && !long(i)).collect();
    let val: Vec<usize> = (0..ex.rows.len()).filter(|&i| !ex.rows[i].fit && !long(i)).collect();
    if fit.is_empty() {
        bail!("no training rows within max_t ({})", cfg.max_t);
    }
    if cfg.pick == LoopPick::BestVal && val.is_empty() {
        bail!("--pick best-val requires at least one validation row within max_t ({})", cfg.max_t);
    }

    let ckpt = Ckpt::long_rows(cfg.ckpt_t);
    let eval_pass = if cfg.loop_cfg.control_single_pass { 1 } else { cfg.train_passes };
    let mut rng = ChaCha20Rng::seed_from_u64(cfg.seed.rem_euclid(1 << 62) as u64 * 1_000_003 + 7);
    let mut picker = PickState::new(
        if cfg.pick == LoopPick::AvgSecondHalf { AttrPick::Avg } else { AttrPick::BestVal },
        cfg.epochs,
    );
    let mut per_epoch = Vec::new();

    log(&format!(
        "nano-loop-sit[route-attr] passes={} control={} loop_params={} fit={} val={} claimed={claimed}",
        cfg.train_passes,
        cfg.loop_cfg.control_single_pass,
        lp.param_count(),
        fit.len(),
        val.len()
    ));

    for ep in 1..=cfg.epochs {
        let order = crate::keep::order::shuffled(fit.len(), cfg.seed, ep as u64);
        let mut pending = 0usize;
        let mut loss_sum = 0.0f64;

        for (k, &oi) in order.iter().enumerate() {
            let i = fit[oi];
            let r = &ex.rows[i];
            let ids = if draw(&mut rng) < 0.5 { &ex.ids_kind[i] } else { &ex.ids_bare[i] };
            let drop_m = dropout_mask(&mut rng, h, cfg.drop);
            let rp = cfg.row_passes(&mut rng);
            let sched = cfg.pass_schedule_for(rp);
            let read_passes: Vec<usize> = sched.iter().map(|&(p, _)| p).collect();

            let enc = encode_looped(
                &mut tape,
                &body,
                &lp,
                ids,
                &tables,
                "tr",
                rp,
                &read_passes,
                cfg.kl_w > 0.0,
                ckpt,
            )?;

            // Bare pass-1 logits detached as KL anchor reference (no dropout on reference)
            let bare_ref_z = if cfg.kl_w > 0.0 {
                let bh = enc.bare_out.as_ref().context("bare_out missing for KL anchor")?;
                let bp = pool(&mut tape, bh, be.pool)?;
                let bp1 = tape.op(Op::Reshape { shape: Rc::from(vec![1, h]) }, &[&bp])?;
                let bx = zscore_tape(&mut tape, &bp1, &nm, &isd)?;
                let bz = pair::logits(&mut tape, &params[..6], &bx)?;
                Some(tape.read(&bz)?)
            } else {
                None
            };

            let mut total_loss: Option<Tensor> = None;
            for ((pass_idx, pw), (_, h_seq)) in sched.iter().zip(&enc.pass_outs) {
                let p_vec = pool(&mut tape, h_seq, be.pool)?;
                let p1 = tape.op(Op::Reshape { shape: Rc::from(vec![1, h]) }, &[&p_vec])?;
                let mut x = zscore_tape(&mut tape, &p1, &nm, &isd)?;
                if let Some(ref m) = drop_m {
                    let mt = tape.input(&format!("loop.attr.drop.{pass_idx}"), &[1, h], DType::F32, m)?;
                    x = tape.op(Op::Mul, &[&x, &mt])?;
                }
                let z = pair::logits(&mut tape, &params[..6], &x)?;
                let mut lp_loss = batch_loss(&mut tape, &z, &[r], &lt, cfg.route_w)?;
                if let Some(ref z_ref) = bare_ref_z {
                    let kl = route_attr_kl_to_ref(&mut tape, &z, z_ref, &format!("p{pass_idx}"))?;
                    let kl_s = tape.op(Op::Scale(cfg.kl_w / 8.0), &[&kl])?;
                    lp_loss = tape.op(Op::Add, &[&lp_loss, &kl_s])?;
                }
                let w_loss = if (*pw - 1.0).abs() > 1e-12 {
                    tape.op(Op::Scale(*pw), &[&lp_loss])?
                } else {
                    lp_loss
                };
                total_loss = Some(match total_loss {
                    None => w_loss,
                    Some(prev) => tape.op(Op::Add, &[&prev, &w_loss])?,
                });
            }
            let loss = total_loss.context("no supervised passes in schedule")?;
            loss_sum += tape.read(&loss)?[0];
            tape.backward(&loss, None)?;
            stepper.accumulate(&mut tape, &params)?;
            tape.end_step()?;
            if let Some(vk) = as_vk(&mut tape.dev) {
                vk.settle()?;
            }

            pending += 1;
            if pending == cfg.accumulate || k + 1 == order.len() {
                stepper.step(&mut tape, &params, &cfg.step)?;
                pending = 0;
            }
        }

        let (acc_v, bal) = eval_loop_route_attr(
            &mut tape,
            &body,
            &lp,
            &tables,
            be.pool,
            (&nm, &isd),
            &params[..6],
            ex,
            &val,
            eval_pass,
            ckpt,
        )?;
        let loss_avg = loss_sum * 8.0 / fit.len().max(1) as f64;
        log(&format!(
            "loop-route ep {ep}/{} loss={loss_avg:.4} val_acc={acc_v:.3} val_bal={bal:.3} ({:.1}s)",
            cfg.epochs,
            t0.elapsed().as_secs_f64()
        ));
        per_epoch.push(json!({"epoch": ep, "loss": loss_avg, "val_route_acc": acc_v, "val_route_bal": bal}));
        picker.observe(ep, acc_v, bal, || {
            stepper
                .read_weights(&mut tape, &params)
                .map(|ws| ws.into_iter().map(|v| v.into_iter().map(|x| x as f64).collect()).collect())
        })?;
    }

    let (picked, pick_label): (Vec<Vec<f32>>, Value) = match cfg.pick {
        LoopPick::Last => (stepper.read_weights(&mut tape, &params)?, json!("last")),
        _ => picker.finish(|| stepper.read_weights(&mut tape, &params))?,
    };
    stepper.load_weights(&mut tape, &params, &picked)?;
    let (acc_v, bal) = eval_loop_route_attr(
        &mut tape,
        &body,
        &lp,
        &tables,
        be.pool,
        (&nm, &isd),
        &params[..6],
        ex,
        &val,
        eval_pass,
        ckpt,
    )?;

    let mut pareto_by_pass = Vec::new();
    let max_eval_k = if cfg.loop_cfg.control_single_pass { 1 } else { cfg.train_passes };
    for k in 1..=max_eval_k {
        let tk0 = std::time::Instant::now();
        let (ka, kb) = eval_loop_route_attr(
            &mut tape,
            &body,
            &lp,
            &tables,
            be.pool,
            (&nm, &isd),
            &params[..6],
            ex,
            &val,
            k,
            ckpt,
        )?;
        let mean_ms = tk0.elapsed().as_secs_f64() * 1e3 / val.len().max(1) as f64;
        pareto_by_pass.push(json!({
            "passes": k,
            "val_route_acc": ka,
            "val_route_bal": kb,
            "mean_ms": mean_ms,
        }));
    }

    let shapes: Vec<Vec<usize>> = params.iter().map(|t| t.shape.to_vec()).collect();
    let entries: Vec<(String, Vec<usize>, Vec<f32>)> = names
        .iter()
        .zip(&shapes)
        .zip(&picked)
        .map(|((n, s), w)| (n.clone(), s.clone(), w.clone()))
        .collect();
    let stats = loop_weight_stats(&names, &picked);
    let wall_s = t0.elapsed().as_secs_f64();
    let sheet = json!({
        "schema": "nano.v3.loop-sit.v1",
        "head": cfg.head.as_str(),
        "loop": cfg.loop_cfg,
        "train_passes": cfg.train_passes,
        "kl_w": cfg.kl_w,
        "route_w": cfg.route_w,
        "seed": cfg.seed,
        "epochs": cfg.epochs,
        "lr": cfg.step.lr,
        "wd": cfg.step.wd,
        "pick": pick_label,
        "steps": stepper.steps_taken,
        "step_on": if stepper.is_device_step() { "device" } else { "host" },
        "loop_stats": stats,
        "final_eval": {"val_route_acc": acc_v, "val_route_bal": bal},
        "pareto_by_pass": pareto_by_pass,
        "wall_s": wall_s,
        "per_epoch": per_epoch,
    });
    Ok(SatOut { params: picked, entries, sheet })
}

#[allow(clippy::too_many_arguments)]
fn eval_loop_route_attr<D: Device + 'static>(
    tape: &mut Tape<D>,
    body: &Body,
    lp: &LoopParams,
    tables: &Tables,
    how: Pool,
    norm: (&Tensor, &Tensor),
    head: &[Tensor],
    ex: &AttrExport,
    val_idx: &[usize],
    eval_pass: usize,
    ckpt: Ckpt,
) -> Result<(f64, f64)> {
    if val_idx.is_empty() {
        return Ok((0.0, 0.0));
    }
    let h = body.cfg.hidden;
    let (mut hit, mut n) = (0usize, 0usize);
    let mut rec: BTreeMap<i64, (usize, usize)> = BTreeMap::new();
    for &i in val_idx {
        let r = &ex.rows[i];
        let enc = encode_looped(tape, body, lp, &ex.ids_bare[i], tables, "ev", eval_pass, &[eval_pass], false, ckpt)?;
        let p_vec = pool(tape, &enc.pass_outs[0].1, how)?;
        let p1 = tape.op(Op::Reshape { shape: Rc::from(vec![1, h]) }, &[&p_vec])?;
        let x = zscore_tape(tape, &p1, norm.0, norm.1)?;
        let z = pair::logits(tape, head, &x)?;
        let zv = tape.read(&z)?;
        tape.end_step()?;
        if let Some(vk) = as_vk(&mut tape.dev) {
            vk.settle()?;
        }
        let ok = ex.argmax_table[argmax_combo(&zv[..ATTR_OUT])] == r.label;
        hit += ok as usize;
        n += 1;
        let e = rec.entry(r.label).or_default();
        e.0 += ok as usize;
        e.1 += 1;
    }
    let bal = rec.values().map(|(a, b)| *a as f64 / *b as f64).sum::<f64>() / rec.len().max(1) as f64;
    Ok((hit as f64 / n.max(1) as f64, bal))
}

// ---------------------------------------------------------------------------
// 2) Binary & Ladder Looped Sit (`--head binary` [ns/bar_stopped] & `--head ladder` [uns4r])
// ---------------------------------------------------------------------------

fn init_mlp_head(
    h: usize,
    hidden: usize,
    out_dim: usize,
    seed: u64,
    keep: Option<&BTreeMap<String, T64>>,
    prefix: &str,
    fresh: bool,
) -> Result<(Vec<String>, Vec<Vec<usize>>, Vec<Vec<f32>>)> {
    let names = vec![
        format!("{prefix}.0.weight"),
        format!("{prefix}.0.bias"),
        format!("{prefix}.2.weight"),
        format!("{prefix}.2.bias"),
    ];
    let shapes = vec![vec![hidden, h], vec![hidden], vec![out_dim, hidden], vec![out_dim]];
    if !fresh {
        if let Some(k) = keep {
            if names.iter().all(|n| k.contains_key(n)) {
                let mut vals = Vec::with_capacity(4);
                for (n, s) in names.iter().zip(&shapes) {
                    let t = &k[n];
                    if &t.shape != s {
                        bail!("keep head tensor {n}: shape {:?} != expected {s:?}", t.shape);
                    }
                    vals.push(t.f32());
                }
                return Ok((names, shapes, vals));
            }
        }
    }
    let mut rng = ChaCha20Rng::seed_from_u64(seed.wrapping_mul(6364136223846793005).wrapping_add(17));
    let bound = (1.0 / h as f64).sqrt();
    let w0: Vec<f32> = (0..hidden * h)
        .map(|_| {
            let u = (rng.next_u64() >> 11) as f64 / ((1u64 << 53) as f64);
            ((u * 2.0 - 1.0) * bound) as f32
        })
        .collect();
    let b0 = vec![0.0f32; hidden];
    // Zero-init output layer so step 0 starts neutrally calibrated
    let w2 = vec![0.0f32; out_dim * hidden];
    let b2 = vec![0.0f32; out_dim];
    Ok((names, shapes, vec![w0, b0, w2, b2]))
}

/// Train a `binary` (`ns` / `bar_stopped`) or `ladder` (`uns4r` `C`-class) head + looped trunk.
pub fn sit_loop_seq<D: Device + 'static>(
    dev: D,
    ex: &LoopSeqExport,
    cfg: &LoopSitCfg,
    resume_loop: Option<&BTreeMap<String, T64>>,
    log: &mut dyn FnMut(&str),
) -> Result<SatOut> {
    if cfg.head == LoopHeadKind::RouteAttr {
        bail!("sit_loop_seq handles binary/ladder heads; call sit_loop_route_attr for route-attr");
    }
    cfg.validate(ex.body.cfg.layers)?;
    let out_dim = match cfg.head {
        LoopHeadKind::Binary => 1usize,
        LoopHeadKind::Ladder => {
            if ex.n_classes < 2 {
                bail!("ladder head requires n_classes >= 2, got {}", ex.n_classes);
            }
            ex.n_classes
        }
        LoopHeadKind::RouteAttr => unreachable!(),
    };
    for (idx, r) in ex.rows.iter().enumerate() {
        match cfg.head {
            LoopHeadKind::Binary => {
                if !r.y.is_finite() || !(0.0..=1.0).contains(&r.y) {
                    bail!("binary row {idx} ({}) target y={} must be finite in [0, 1]", r.id, r.y);
                }
            }
            LoopHeadKind::Ladder => {
                if let Some(ref pv) = r.probs {
                    if pv.len() != out_dim {
                        bail!("ladder row {idx} ({}) probs len {} != n_classes {out_dim}", r.id, pv.len());
                    }
                    if pv.iter().any(|v| !v.is_finite() || *v < 0.0) {
                        bail!("ladder row {idx} ({}) probs must be finite and >= 0", r.id);
                    }
                    let sum_p: f64 = pv.iter().sum();
                    if (sum_p - 1.0).abs() > 1e-2 {
                        bail!("ladder row {idx} ({}) probs sum {sum_p} must be ~= 1.0", r.id);
                    }
                } else if r.y < 0.0 || r.y.fract() != 0.0 || (r.y as usize) >= out_dim {
                    bail!("ladder row {idx} ({}) target y={} must be integer in 0..{out_dim}", r.id, r.y);
                }
            }
            LoopHeadKind::RouteAttr => unreachable!(),
        }
    }

    let t0 = std::time::Instant::now();
    let h = ex.body.cfg.hidden;
    let mut tape = Tape::new(dev);
    let body = Body::load(&mut tape, ex.body.cfg.clone(), &ex.body.weights, "", DType::F32, false)?;
    enable_vk_recording_and_l4(&mut tape, &body, log)?;
    let lp = init_loop_params(&mut tape, &ex.body.cfg, cfg, resume_loop)?;

    let longest = ex
        .rows
        .iter()
        .map(|r| r.ids.len())
        .filter(|&l| l <= cfg.max_t)
        .max()
        .unwrap_or(1)
        .min(cfg.max_t);
    let tables = Tables::new(longest, ex.body.cfg.head_dim, ex.body.cfg.theta, RopeDtype::F32);
    let ckpt = Ckpt::long_rows(cfg.ckpt_t);

    let fit: Vec<usize> = ex
        .rows
        .iter()
        .enumerate()
        .filter(|(_, r)| r.fit && r.ids.len() <= cfg.max_t)
        .map(|(i, _)| i)
        .collect();
    let val: Vec<usize> = ex
        .rows
        .iter()
        .enumerate()
        .filter(|(_, r)| !r.fit && r.ids.len() <= cfg.max_t)
        .map(|(i, _)| i)
        .collect();
    if fit.is_empty() {
        bail!("no training rows within max_t ({})", cfg.max_t);
    }
    if matches!(cfg.pick, LoopPick::BestVal | LoopPick::BestSure) && val.is_empty() {
        bail!(
            "--pick {:?} requires at least one validation row within max_t ({})",
            cfg.pick,
            cfg.max_t
        );
    }

    // Fit (mu, sd) on pass-1 bare pooled features if not supplied in export.json
    let (mu, sd) = match (&ex.mu, &ex.sd) {
        (Some(m), Some(s)) => (m.clone(), s.clone()),
        _ => {
            let mut feats = Vec::with_capacity(fit.len());
            for &i in &fit {
                let h_seq = body.encode_ckpt(&mut tape, &ex.rows[i].ids, &tables, "mu", None, ckpt)?;
                let p_vec = pool(&mut tape, &h_seq, ex.body.pool)?;
                let fv: Vec<f32> = tape.read(&p_vec)?.into_iter().map(|v| v as f32).collect();
                feats.push(fv);
                tape.end_step()?;
                if let Some(vk) = as_vk(&mut tape.dev) {
                    vk.settle()?;
                }
            }
            fit_mean_sd(&feats, h)
        }
    };

    let (head_names, head_shapes, head_inits) = init_mlp_head(
        h,
        cfg.head_hidden,
        out_dim,
        cfg.seed.rem_euclid(1 << 62) as u64 + 101,
        ex.keep_head.as_ref(),
        &cfg.head_prefix,
        cfg.fresh_head,
    )?;

    let mut names = head_names.clone();
    let mut params = Vec::new();
    let mut inits = head_inits.clone();
    for ((n, s), w) in head_names.iter().zip(&head_shapes).zip(&head_inits) {
        let w64: Vec<f64> = w.iter().map(|&v| v as f64).collect();
        params.push(tape.leaf(n, s, DType::F32, &w64, Life::Persistent, true)?);
    }
    for (n, t) in lp.named_params() {
        let v: Vec<f32> = tape.read(&t)?.into_iter().map(|x| x as f32).collect();
        names.push(n);
        params.push(t);
        inits.push(v);
    }

    let mut loaded: HashSet<String> = HashSet::new();
    let mut keep_entries: Vec<(String, Vec<usize>, Vec<f32>)> = Vec::new();
    if let Some(ref kh) = ex.keep_head {
        for (n, s) in head_names.iter().zip(&head_shapes) {
            if let Some(t) = kh.get(n) {
                loaded.insert(n.clone());
                keep_entries.push((n.clone(), s.clone(), t.f32()));
            }
        }
    }
    if let Some(rw) = resume_loop {
        for (n, t) in names[4..].iter().zip(&params[4..]) {
            if let Some(w) = rw.get(n) {
                loaded.insert(n.clone());
                keep_entries.push((n.clone(), t.shape.to_vec(), w.f32()));
            }
        }
    }
    let mask_params: Vec<sit_mask::Param> = keep_entries
        .iter()
        .map(|(n, s, d)| sit_mask::Param { name: n, shape: s, data: d, trainable: true })
        .collect();
    let claims = sit_mask::build(&cfg.step.mode, &mask_params, &loaded);
    let mut stepper = Stepper::new(&mut tape, &params, names.clone(), &inits, claims, Vec::new(), &cfg.step)?;

    let negmu: Vec<f64> = mu.iter().map(|&m| -(m as f64)).collect();
    let inv_sd: Vec<f64> = sd.iter().map(|&s| 1.0 / s.max(SD_CLAMP) as f64).collect();
    let nm = tape.leaf("loop.seq.negmu", &[h], DType::F32, &negmu, Life::Persistent, false)?;
    let isd = tape.leaf("loop.seq.inv_sd", &[h], DType::F32, &inv_sd, Life::Persistent, false)?;

    // Compute auto pos_weight for binary head when cfg.pos_weight is None
    let binary_pos_w = if cfg.head == LoopHeadKind::Binary {
        match cfg.pos_weight {
            Some(pw) => pw,
            None => {
                let pos: f64 = fit.iter().map(|&i| ex.rows[i].y).sum();
                ((fit.len() as f64 - pos) / pos.max(1.0)).max(1e-6)
            }
        }
    } else {
        1.0
    };

    let eval_pass = if cfg.loop_cfg.control_single_pass { 1 } else { cfg.train_passes };
    let mut rng = ChaCha20Rng::seed_from_u64(cfg.seed.rem_euclid(1 << 62) as u64 * 1_000_003 + 19);

    let mut best_score: Vec<f64> = Vec::new();
    let mut best_weights: Option<Vec<Vec<f32>>> = None;
    let mut best_ep = 0usize;
    let avg_from = cfg.epochs / 2 + 1;
    let mut avg_sum: Option<Vec<Vec<f64>>> = None;
    let mut avg_n = 0usize;
    let mut per_epoch = Vec::new();

    log(&format!(
        "nano-loop-sit[{}] passes={} control={} loop_params={} fit={} val={}",
        cfg.head.as_str(),
        cfg.train_passes,
        cfg.loop_cfg.control_single_pass,
        lp.param_count(),
        fit.len(),
        val.len()
    ));

    for ep in 1..=cfg.epochs {
        let order = crate::keep::order::shuffled(fit.len(), cfg.seed, ep as u64);
        let mut pending = 0usize;
        let mut loss_sum = 0.0f64;

        for (k, &oi) in order.iter().enumerate() {
            let i = fit[oi];
            let r = &ex.rows[i];
            let drop_m = dropout_mask(&mut rng, cfg.head_hidden, cfg.drop);
            let rp = cfg.row_passes(&mut rng);
            let sched = cfg.pass_schedule_for(rp);
            let read_passes: Vec<usize> = sched.iter().map(|&(p, _)| p).collect();

            let enc = encode_looped(
                &mut tape,
                &body,
                &lp,
                &r.ids,
                &tables,
                "tr",
                rp,
                &read_passes,
                cfg.kl_w > 0.0,
                ckpt,
            )?;

            let bare_ref_z = if cfg.kl_w > 0.0 {
                let bh = enc.bare_out.as_ref().context("bare_out missing for KL anchor")?;
                let bp = pool(&mut tape, bh, ex.body.pool)?;
                let bp1 = tape.op(Op::Reshape { shape: Rc::from(vec![1, h]) }, &[&bp])?;
                let bx = zscore_tape(&mut tape, &bp1, &nm, &isd)?;
                let bz = mlp_plain(&mut tape, &params[..4], &bx, None)?;
                Some(tape.read(&bz)?)
            } else {
                None
            };

            let mut total_loss: Option<Tensor> = None;
            for ((pass_idx, pw), (_, h_seq)) in sched.iter().zip(&enc.pass_outs) {
                let p_vec = pool(&mut tape, h_seq, ex.body.pool)?;
                let p1 = tape.op(Op::Reshape { shape: Rc::from(vec![1, h]) }, &[&p_vec])?;
                let x = zscore_tape(&mut tape, &p1, &nm, &isd)?;
                let z = mlp_plain(&mut tape, &params[..4], &x, drop_m.as_deref())?;
                let mut lp_loss = match cfg.head {
                    LoopHeadKind::Binary => bce_with_logits(
                        &mut tape,
                        &z,
                        &[r.y],
                        Some(&[r.row_w]),
                        binary_pos_w,
                        Reduce::Sum,
                    )?,
                    LoopHeadKind::Ladder => match &r.probs {
                        Some(pv) => soft_ce_logits(&mut tape, &z, pv, r.row_w, &format!("r{i}p{pass_idx}"))?,
                        None => ce_logits(
                            &mut tape,
                            &z,
                            &[r.y as usize],
                            None,
                            Some(&[r.row_w]),
                            cfg.smooth,
                            Reduce::Sum,
                        )?,
                    },
                    LoopHeadKind::RouteAttr => unreachable!(),
                };
                if let Some(ref z_ref) = bare_ref_z {
                    let kl = match cfg.head {
                        LoopHeadKind::Binary => binary_kl_to_ref(&mut tape, &z, z_ref[0], &format!("p{pass_idx}"))?,
                        LoopHeadKind::Ladder => categorical_kl_to_ref(&mut tape, &z, z_ref, &format!("p{pass_idx}"))?,
                        LoopHeadKind::RouteAttr => unreachable!(),
                    };
                    let kl_s = tape.op(Op::Scale(cfg.kl_w * r.row_w), &[&kl])?;
                    lp_loss = tape.op(Op::Add, &[&lp_loss, &kl_s])?;
                }
                let w_loss = if (*pw - 1.0).abs() > 1e-12 {
                    tape.op(Op::Scale(*pw), &[&lp_loss])?
                } else {
                    lp_loss
                };
                total_loss = Some(match total_loss {
                    None => w_loss,
                    Some(prev) => tape.op(Op::Add, &[&prev, &w_loss])?,
                });
            }
            let loss = total_loss.context("no supervised passes in schedule")?;
            loss_sum += tape.read(&loss)?[0];
            tape.backward(&loss, None)?;
            stepper.accumulate(&mut tape, &params)?;
            tape.end_step()?;
            if let Some(vk) = as_vk(&mut tape.dev) {
                vk.settle()?;
            }

            pending += 1;
            if pending == cfg.accumulate || k + 1 == order.len() {
                stepper.step(&mut tape, &params, &cfg.step)?;
                pending = 0;
            }
        }

        let (score, ev_json) = eval_loop_seq(
            &mut tape,
            &body,
            &lp,
            &tables,
            ex,
            (&nm, &isd),
            &params[..4],
            &val,
            cfg.head,
            cfg.pick,
            out_dim,
            eval_pass,
            ckpt,
        )?;
        let loss_avg = loss_sum / fit.len().max(1) as f64;
        log(&format!(
            "loop-{} ep {ep}/{} loss={loss_avg:.4} eval={ev_json} ({:.1}s)",
            cfg.head.as_str(),
            cfg.epochs,
            t0.elapsed().as_secs_f64()
        ));
        per_epoch.push(json!({"epoch": ep, "loss": loss_avg, "eval": ev_json}));

        match cfg.pick {
            LoopPick::AvgSecondHalf => {
                if ep >= avg_from {
                    let w = stepper.read_weights(&mut tape, &params)?;
                    let w64: Vec<Vec<f64>> = w.into_iter().map(|v| v.into_iter().map(|x| x as f64).collect()).collect();
                    avg_sum = Some(match avg_sum {
                        None => w64,
                        Some(a) => a.into_iter().zip(w64).map(|(x, y)| x.into_iter().zip(y).map(|(u, v)| u + v).collect()).collect(),
                    });
                    avg_n += 1;
                }
            }
            LoopPick::BestVal | LoopPick::BestSure => {
                if beats(&score, &best_score, 0.0) {
                    best_score = score;
                    best_weights = Some(stepper.read_weights(&mut tape, &params)?);
                    best_ep = ep;
                }
            }
            LoopPick::Last => {}
        }
    }

    let picked = match cfg.pick {
        LoopPick::AvgSecondHalf => {
            let a = avg_sum.context("AvgSecondHalf collected no epochs")?;
            a.into_iter().map(|w| w.into_iter().map(|v| (v / avg_n as f64) as f32).collect()).collect()
        }
        LoopPick::BestVal | LoopPick::BestSure => best_weights.unwrap_or_else(|| inits.clone()),
        LoopPick::Last => stepper.read_weights(&mut tape, &params)?,
    };
    stepper.load_weights(&mut tape, &params, &picked)?;
    let (_, final_eval) = eval_loop_seq(
        &mut tape,
        &body,
        &lp,
        &tables,
        ex,
        (&nm, &isd),
        &params[..4],
        &val,
        cfg.head,
        cfg.pick,
        out_dim,
        eval_pass,
        ckpt,
    )?;

    let mut pareto_by_pass = Vec::new();
    let max_eval_k = if cfg.loop_cfg.control_single_pass { 1 } else { cfg.train_passes };
    for k in 1..=max_eval_k {
        let tk0 = std::time::Instant::now();
        let (_, kev) = eval_loop_seq(
            &mut tape,
            &body,
            &lp,
            &tables,
            ex,
            (&nm, &isd),
            &params[..4],
            &val,
            cfg.head,
            cfg.pick,
            out_dim,
            k,
            ckpt,
        )?;
        let mean_ms = tk0.elapsed().as_secs_f64() * 1e3 / val.len().max(1) as f64;
        pareto_by_pass.push(json!({
            "passes": k,
            "eval": kev,
            "mean_ms": mean_ms,
        }));
    }

    let shapes: Vec<Vec<usize>> = params.iter().map(|t| t.shape.to_vec()).collect();
    let mut entries: Vec<(String, Vec<usize>, Vec<f32>)> = names
        .iter()
        .zip(&shapes)
        .zip(&picked)
        .map(|((n, s), w)| (n.clone(), s.clone(), w.clone()))
        .collect();
    entries.push((format!("{}_mu", cfg.head_prefix), vec![h], mu));
    entries.push((format!("{}_sd", cfg.head_prefix), vec![h], sd));

    let stats = loop_weight_stats(&names, &picked);
    let wall_s = t0.elapsed().as_secs_f64();
    let sheet = json!({
        "schema": "nano.v3.loop-sit.v1",
        "head": cfg.head.as_str(),
        "head_prefix": cfg.head_prefix,
        "loop": cfg.loop_cfg,
        "train_passes": cfg.train_passes,
        "kl_w": cfg.kl_w,
        "pos_weight": if cfg.head == LoopHeadKind::Binary { Some(binary_pos_w) } else { None },
        "seed": cfg.seed,
        "epochs": cfg.epochs,
        "lr": cfg.step.lr,
        "wd": cfg.step.wd,
        "best_epoch": best_ep,
        "steps": stepper.steps_taken,
        "step_on": if stepper.is_device_step() { "device" } else { "host" },
        "loop_stats": stats,
        "final_eval": final_eval,
        "pareto_by_pass": pareto_by_pass,
        "wall_s": wall_s,
        "per_epoch": per_epoch,
    });
    Ok(SatOut { params: picked, entries, sheet })
}

#[allow(clippy::too_many_arguments)]
fn eval_loop_seq<D: Device + 'static>(
    tape: &mut Tape<D>,
    body: &Body,
    lp: &LoopParams,
    tables: &Tables,
    ex: &LoopSeqExport,
    norm: (&Tensor, &Tensor),
    head: &[Tensor],
    val_idx: &[usize],
    head_kind: LoopHeadKind,
    pick: LoopPick,
    out_dim: usize,
    eval_pass: usize,
    ckpt: Ckpt,
) -> Result<(Vec<f64>, Value)> {
    if val_idx.is_empty() {
        return Ok((vec![0.0], json!({"val_n": 0})));
    }
    let h = body.cfg.hidden;
    match head_kind {
        LoopHeadKind::Binary => {
            let mut bce_sum = 0.0f64;
            let mut hit = 0usize;
            let mut fa_sure = 0usize;
            let mut tp_sure = 0usize;
            for &i in val_idx {
                let r = &ex.rows[i];
                let enc = encode_looped(tape, body, lp, &r.ids, tables, "ev", eval_pass, &[eval_pass], false, ckpt)?;
                let p_vec = pool(tape, &enc.pass_outs[0].1, ex.body.pool)?;
                let p1 = tape.op(Op::Reshape { shape: Rc::from(vec![1, h]) }, &[&p_vec])?;
                let x = zscore_tape(tape, &p1, norm.0, norm.1)?;
                let z = mlp_plain(tape, head, &x, None)?;
                let logit = tape.read(&z)?[0];
                tape.end_step()?;
                if let Some(vk) = as_vk(&mut tape.dev) {
                    vk.settle()?;
                }
                let loss = logit.max(0.0) - logit * r.y + (-logit.abs()).exp().ln_1p();
                bce_sum += loss;
                if (logit >= 0.0) == (r.y >= 0.5) {
                    hit += 1;
                }
                if logit >= LOGIT_FLOOR_SURE {
                    if r.y < 0.5 {
                        fa_sure += 1;
                    } else {
                        tp_sure += 1;
                    }
                }
            }
            let bce = bce_sum / val_idx.len() as f64;
            let acc = hit as f64 / val_idx.len() as f64;
            let score = match pick {
                LoopPick::BestSure => vec![-(fa_sure as f64), tp_sure as f64, -bce],
                _ => vec![-bce, acc],
            };
            Ok((score, json!({"val_bce": bce, "val_acc": acc, "val_fa_ln4": fa_sure, "val_tp_ln4": tp_sure})))
        }
        LoopHeadKind::Ladder => {
            let mut ce_sum = 0.0f64;
            let mut hit = 0usize;
            let mut by_cls = vec![(0usize, 0usize); out_dim];
            for &i in val_idx {
                let r = &ex.rows[i];
                let yi = match &r.probs {
                    Some(pv) => pv
                        .iter()
                        .enumerate()
                        .max_by(|a, b| a.1.total_cmp(b.1))
                        .map(|(idx, _)| idx)
                        .unwrap_or(0),
                    None => r.y as usize,
                };
                let enc = encode_looped(tape, body, lp, &r.ids, tables, "ev", eval_pass, &[eval_pass], false, ckpt)?;
                let p_vec = pool(tape, &enc.pass_outs[0].1, ex.body.pool)?;
                let p1 = tape.op(Op::Reshape { shape: Rc::from(vec![1, h]) }, &[&p_vec])?;
                let x = zscore_tape(tape, &p1, norm.0, norm.1)?;
                let z = mlp_plain(tape, head, &x, None)?;
                let zv = tape.read(&z)?;
                tape.end_step()?;
                if let Some(vk) = as_vk(&mut tape.dev) {
                    vk.settle()?;
                }
                let mx = zv.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                let lse = mx + zv.iter().map(|&v| (v - mx).exp()).sum::<f64>().ln();
                if let Some(ref pv) = r.probs {
                    let sp: f64 = pv.iter().sum::<f64>().max(1e-12);
                    let row_ce: f64 = pv.iter().enumerate().map(|(c, &p)| -(p / sp) * (zv[c] - lse)).sum();
                    ce_sum += row_ce;
                } else {
                    ce_sum += lse - zv[yi];
                }
                let pred = zv
                    .iter()
                    .enumerate()
                    .max_by(|a, b| a.1.total_cmp(b.1))
                    .map(|(idx, _)| idx)
                    .unwrap_or(0);
                by_cls[yi].1 += 1;
                if pred == yi {
                    hit += 1;
                    by_cls[yi].0 += 1;
                }
            }
            let ce = ce_sum / val_idx.len() as f64;
            let acc = hit as f64 / val_idx.len() as f64;
            let pres: Vec<f64> = by_cls.iter().filter(|(_, n)| *n > 0).map(|&(ok, n)| ok as f64 / n as f64).collect();
            let macro_rec = if pres.is_empty() { 0.0 } else { pres.iter().sum::<f64>() / pres.len() as f64 };
            Ok((vec![macro_rec, acc, -ce], json!({"val_ce": ce, "val_acc": acc, "val_macro_recall": macro_rec})))
        }
        LoopHeadKind::RouteAttr => unreachable!(),
    }
}

/// Merge `SatOut` `F32` tensors into a base `model.safetensors`, preserving untouched tensors' native dtypes
/// (e.g., BF16 trunk weights) byte-for-byte.
pub fn merge_into_model_safetensors(
    base_model: &Path,
    sat: &SatOut,
    out_model: &Path,
) -> Result<usize> {
    let base_bytes = std::fs::read(base_model)
        .with_context(|| format!("read base model {}", base_model.display()))?;
    let base_st = SafeTensors::deserialize(&base_bytes)
        .with_context(|| format!("parse base safetensors {}", base_model.display()))?;

    let mut overrides: BTreeMap<String, (Vec<usize>, Vec<u8>)> = BTreeMap::new();
    for (name, shape, data) in &sat.entries {
        let mut raw = Vec::with_capacity(data.len() * 4);
        for &v in data {
            raw.extend_from_slice(&v.to_le_bytes());
        }
        overrides.insert(name.clone(), (shape.clone(), raw));
    }

    let mut owned_base: Vec<(String, StDtype, Vec<usize>, Vec<u8>)> = Vec::new();
    for name in base_st.names() {
        if overrides.contains_key(name) {
            continue;
        }
        let v = base_st.tensor(name)?;
        owned_base.push((name.to_string(), v.dtype(), v.shape().to_vec(), v.data().to_vec()));
    }

    let mut views: Vec<(String, TensorView<'_>)> = Vec::with_capacity(owned_base.len() + overrides.len());
    for (name, dt, shape, raw) in &owned_base {
        views.push((name.clone(), TensorView::new(*dt, shape.clone(), raw)?));
    }
    for (name, (shape, raw)) in &overrides {
        views.push((name.clone(), TensorView::new(StDtype::F32, shape.clone(), raw)?));
    }
    if let Some(p) = out_model.parent() {
        if !p.as_os_str().is_empty() {
            std::fs::create_dir_all(p)?;
        }
    }
    let tmp_name = format!(
        ".{}.tmp.{}",
        out_model
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("model.safetensors"),
        std::process::id()
    );
    let tmp_path = out_model.with_file_name(tmp_name);
    if let Err(e) = safetensors::serialize_to_file(views, None, &tmp_path) {
        let _ = std::fs::remove_file(&tmp_path);
        return Err(anyhow::anyhow!(e)).with_context(|| format!("write merged model temp {}", tmp_path.display()));
    }
    std::fs::rename(&tmp_path, out_model).with_context(|| {
        let _ = std::fs::remove_file(&tmp_path);
        format!("rename merged model {} -> {}", tmp_path.display(), out_model.display())
    })?;
    Ok(owned_base.len() + overrides.len())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cpu::CpuDevice;
    use rand_chacha::rand_core::{Rng, SeedableRng};
    use rand_chacha::ChaCha20Rng;

    fn tiny_body_cfg() -> Cfg {
        Cfg {
            vocab: 32,
            hidden: 16,
            layers: 4,
            heads: 2,
            kv_heads: 2,
            head_dim: 8,
            ffn: 32,
            eps: 1e-5,
            theta: 10000.0,
            qk_norm: false,
        }
    }

    fn tiny_body_export(seed: u64) -> BodyExport {
        let cfg = tiny_body_cfg();
        let mut rng = ChaCha20Rng::seed_from_u64(seed);
        let mut weights = BTreeMap::new();
        for name in cfg.names() {
            let shape = cfg.shape(&name).unwrap();
            let n: usize = shape.iter().product();
            let is_norm = name.contains("norm");
            let data: Vec<f64> = (0..n)
                .map(|_| {
                    let u = (rng.next_u64() >> 11) as f64 / ((1u64 << 53) as f64);
                    if is_norm { 0.95 + 0.1 * u } else { (u - 0.5) * 0.25 }
                })
                .collect();
            weights.insert(name, T64 { shape, data });
        }
        BodyExport { cfg, weights, pool: Pool::Mean }
    }

    fn tiny_seq_export(n_classes: usize, binary: bool) -> LoopSeqExport {
        let body = tiny_body_export(77);
        let mut rows = Vec::new();
        for i in 0..8usize {
            let y = if binary { (i % 2) as f64 } else { (i % n_classes) as f64 };
            let ids = if y >= 0.5 {
                vec![2u32, 3, (4 + (i % 5)) as u32, 11]
            } else {
                vec![15u32, 16, (17 + (i % 5)) as u32, 24]
            };
            rows.push(SeqRow {
                id: format!("r{i}"),
                ids,
                y,
                probs: None,
                row_w: 1.0,
                fit: i < 6,
            });
        }
        LoopSeqExport {
            body,
            n_classes,
            rows,
            mu: None,
            sd: None,
            keep_head: None,
            meta: json!({}),
        }
    }

    fn tiny_loop_cfg(control_single_pass: bool) -> LoopConfig {
        LoopConfig {
            prelude_layers: 1,
            loop_end_layer: 3,
            max_passes: if control_single_pass { 1 } else { 6 },
            default_passes: if control_single_pass { 1 } else { 2 },
            rank: 4,
            alpha: 8.0,
            global_bridge: true,
            bridge_rank: 6,
            control_single_pass,
        }
    }

    #[test]
    fn binary_and_ladder_loop_sit_train_and_open_gates() {
        // Binary head (ns / bar_stopped) at K=6 with curriculum pass sampling + KL anchor
        let ex_bin = tiny_seq_export(2, true);
        let cfg_bin = LoopSitCfg {
            head: LoopHeadKind::Binary,
            loop_cfg: tiny_loop_cfg(false),
            train_passes: 6,
            sample_passes: true,
            p2_weight: 0.35,
            p3_weight: 0.65,
            kl_w: 0.05,
            head_hidden: 12,
            head_prefix: "ns_loop_head".to_string(),
            epochs: 3,
            accumulate: 2,
            drop: 0.0,
            seed: 1,
            pick: LoopPick::BestSure,
            ..LoopSitCfg::default()
        };
        let mut logs = Vec::new();
        let out_bin = sit_loop_seq(CpuDevice::<f32>::new(), &ex_bin, &cfg_bin, None, &mut |s| logs.push(s.to_string())).unwrap();
        assert_eq!(out_bin.sheet["pareto_by_pass"].as_array().unwrap().len(), 6);
        let b_max = out_bin.sheet["loop_stats"]["lora_b_abs_max"].as_f64().unwrap();
        let gu_max = out_bin.sheet["loop_stats"]["glob_up_abs_max"].as_f64().unwrap();
        let g_res = out_bin.sheet["loop_stats"]["g_res"].as_f64().unwrap();
        assert!(b_max > 0.0, "loop LoRA B did not move: {b_max}");
        assert!(gu_max > 0.0, "global bridge up did not move: {gu_max}");
        assert!(g_res.abs() > 0.0, "g_res did not move: {g_res}");

        // Ladder head (5-rung uns4r) + control_single_pass falsifier
        let ex_lad = tiny_seq_export(5, false);
        let cfg_lad = LoopSitCfg {
            head: LoopHeadKind::Ladder,
            loop_cfg: tiny_loop_cfg(true),
            train_passes: 1,
            kl_w: 0.05,
            head_hidden: 12,
            head_prefix: "uns_loop_head".to_string(),
            epochs: 2,
            accumulate: 2,
            drop: 0.0,
            seed: 2,
            pick: LoopPick::BestVal,
            ..LoopSitCfg::default()
        };
        let out_lad = sit_loop_seq(CpuDevice::<f32>::new(), &ex_lad, &cfg_lad, None, &mut |_| {}).unwrap();
        assert!(out_lad.sheet["loop_stats"]["lora_b_abs_max"].as_f64().unwrap() > 0.0);
        assert!(out_lad.entries.iter().any(|(n, _, _)| n == "uns_loop_head_mu"));
    }

    #[test]
    fn soft_teacher_kd_binary_and_ladder_and_validation_guards() {
        // Soft binary KD targets in [0, 1]
        let mut ex_soft_bin = tiny_seq_export(2, true);
        for (i, r) in ex_soft_bin.rows.iter_mut().enumerate() {
            r.y = if i % 2 == 0 { 0.85 } else { 0.15 };
        }
        let cfg_bin = LoopSitCfg {
            head: LoopHeadKind::Binary,
            loop_cfg: tiny_loop_cfg(false),
            train_passes: 2,
            kl_w: 0.05,
            head_hidden: 10,
            head_prefix: "ns_kd_head".into(),
            epochs: 2,
            accumulate: 2,
            drop: 0.0,
            seed: 41,
            pick: LoopPick::BestVal,
            ..LoopSitCfg::default()
        };
        let sat_bin = sit_loop_seq(CpuDevice::<f32>::new(), &ex_soft_bin, &cfg_bin, None, &mut |_| {}).unwrap();
        assert!(sat_bin.sheet["loop_stats"]["lora_b_abs_max"].as_f64().unwrap() > 0.0);

        // Soft 5-rung ladder KD targets via SeqRow::probs
        let mut ex_soft_lad = tiny_seq_export(5, false);
        for (i, r) in ex_soft_lad.rows.iter_mut().enumerate() {
            let mut pv = vec![0.05; 5];
            pv[i % 5] = 0.80;
            r.probs = Some(pv);
        }
        let cfg_lad = LoopSitCfg {
            head: LoopHeadKind::Ladder,
            loop_cfg: tiny_loop_cfg(false),
            train_passes: 2,
            kl_w: 0.05,
            head_hidden: 10,
            head_prefix: "uns_kd_head".into(),
            epochs: 2,
            accumulate: 2,
            drop: 0.0,
            seed: 42,
            pick: LoopPick::BestVal,
            ..LoopSitCfg::default()
        };
        let sat_lad = sit_loop_seq(CpuDevice::<f32>::new(), &ex_soft_lad, &cfg_lad, None, &mut |_| {}).unwrap();
        assert!(sat_lad.sheet["loop_stats"]["lora_b_abs_max"].as_f64().unwrap() > 0.0);

        // HIGH-1 & MEDIUM-2 validation guards
        let mut bad_fresh = cfg_bin.clone();
        bad_fresh.fresh_head = true;
        bad_fresh.step.mode = Mode::Plain { density: 0.5 };
        assert!(sit_loop_seq(CpuDevice::<f32>::new(), &ex_soft_bin, &bad_fresh, None, &mut |_| {}).is_err());

        let mut bad_sure = cfg_lad.clone();
        bad_sure.pick = LoopPick::BestSure;
        assert!(sit_loop_seq(CpuDevice::<f32>::new(), &ex_soft_lad, &bad_sure, None, &mut |_| {}).is_err());

        let mut no_val = tiny_seq_export(2, true);
        for r in &mut no_val.rows {
            r.fit = true;
        }
        assert!(sit_loop_seq(CpuDevice::<f32>::new(), &no_val, &cfg_bin, None, &mut |_| {}).is_err());

        // Reject out-of-range binary target and bad ladder probs sum
        let mut bad_bin_y = tiny_seq_export(2, true);
        bad_bin_y.rows[0].y = 1.5;
        assert!(sit_loop_seq(CpuDevice::<f32>::new(), &bad_bin_y, &cfg_bin, None, &mut |_| {}).is_err());

        let mut bad_probs = tiny_seq_export(5, false);
        bad_probs.rows[0].probs = Some(vec![0.5; 5]);
        assert!(sit_loop_seq(CpuDevice::<f32>::new(), &bad_probs, &cfg_lad, None, &mut |_| {}).is_err());
    }

    #[test]
    fn route_attr_loop_sit_runs_and_saves_sidecar() {
        let be = tiny_body_export(88);
        let h = be.cfg.hidden;
        let sh_attr = attr::shapes(h);
        let keep: Vec<Vec<f32>> = sh_attr.iter().map(|s| vec![0.01f32; s.iter().product()]).collect();
        let mut rows = Vec::new();
        let mut ids_bare = Vec::new();
        let mut ids_kind = Vec::new();
        for i in 0..6usize {
            rows.push(attr::Row {
                id: format!("ra{i}"),
                fit: i < 4,
                targets: [i % 4, i % 4, i % 3, i % 7, i % 2],
                agree: None,
                label: (i % 3) as i64,
                house: (i % 3) as i64,
                weight: 1.0,
            });
            ids_bare.push(vec![1u32, (2 + i) as u32, 9, 14]);
            ids_kind.push(vec![3u32, (2 + i) as u32, 9, 14, 20]);
        }
        let ex = AttrExport {
            h,
            n_house: 3,
            mu: vec![0.0; h],
            sd: vec![1.0; h],
            keep,
            route_table: (0..attr::COMBOS).map(|c| (c % 3) as i64).collect(),
            argmax_table: (0..attr::COMBOS).map(|c| (c % 3) as i64).collect(),
            labels: vec!["a".into(), "b".into(), "c".into()],
            rows,
            feat_bare: Vec::new(),
            feat_kind: Vec::new(),
            ids_bare,
            ids_kind,
            meta: json!({}),
        };
        let cfg = LoopSitCfg {
            head: LoopHeadKind::RouteAttr,
            loop_cfg: tiny_loop_cfg(false),
            train_passes: 2,
            kl_w: 0.05,
            route_w: 0.25,
            epochs: 2,
            accumulate: 2,
            drop: 0.0,
            seed: 3,
            pick: LoopPick::BestVal,
            ..LoopSitCfg::default()
        };
        let sat = sit_loop_route_attr(CpuDevice::<f32>::new(), &ex, &be, &cfg, None, &mut |_| {}).unwrap();
        assert!(sat.sheet["loop_stats"]["lora_b_abs_max"].as_f64().unwrap() > 0.0);
        assert!(sat.entries.iter().any(|(n, _, _)| n == "route_attr.0.weight"));
        assert!(sat.entries.iter().any(|(n, _, _)| n == "loop.g_res"));

        let td = tempfile::tempdir().unwrap();
        let out_p = td.path().join("loop_v3.safetensors");
        sat.write(&out_p).unwrap();
        assert!(out_p.is_file());
        assert!(td.path().join("loop_v3.json").is_file());
    }

    #[test]
    #[ignore = "Requires Vulkan GPU (verified on discrete GPU via the bench script)"]
    fn vk_parity_nano_loop_sit_k2_k3() {
        let ex = tiny_seq_export(2, true);
        for passes in [2usize, 3usize, 6usize] {
            let cfg = LoopSitCfg {
                head: LoopHeadKind::Binary,
                loop_cfg: tiny_loop_cfg(false),
                train_passes: passes,
                sample_passes: false,
                p2_weight: 0.35,
                p3_weight: 0.65,
                kl_w: 0.05,
                head_hidden: 12,
                head_prefix: "ns_loop_head".to_string(),
                epochs: 2,
                accumulate: 2,
                drop: 0.0,
                seed: 11,
                pick: LoopPick::Last,
                ..LoopSitCfg::default()
            };
            let cpu_out = sit_loop_seq(CpuDevice::<f32>::new(), &ex, &cfg, None, &mut |_| {}).unwrap();
            let vk_dev = crate::vk::devtape::VkDevice::open(128 << 20, 128 << 20).expect("open VkDevice");
            let vk_out = sit_loop_seq(vk_dev, &ex, &cfg, None, &mut |_| {}).unwrap();

            assert_eq!(cpu_out.params.len(), vk_out.params.len());
            let mut max_dw = 0.0f32;
            for (cw, vw) in cpu_out.params.iter().zip(&vk_out.params) {
                for (&a, &b) in cw.iter().zip(vw) {
                    max_dw = max_dw.max((a - b).abs());
                }
            }
            eprintln!("vk_parity_nano_loop_sit passes={passes}: max_dw={max_dw:.3e}");
            assert!(
                max_dw < 5e-4,
                "Vulkan vs CPU loop sit parity drift at passes={passes}: max_dw={max_dw:.3e}"
            );
        }
    }
}
