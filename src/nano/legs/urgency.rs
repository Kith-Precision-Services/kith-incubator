//! Urgency legs over frozen `ns_enc` features (the Python reference):
//!
//! - `ReadHeadLeg` (`rh_<read_id>_head.*`, e.g. `rh_bar_harm_head.*`): the v2.6+ urgency safety-gate residual head
//!   (`z0 + fc2(drop(gelu(fc1((h - mu)/sd))))`), 24,641 fp32 params (`768 -> 32 -> 1`), full-batch class-balanced BCE
//!   + optional margin protection + `pick="sure"` (`LOGIT_FLOOR_RH = ln 4`).
//! - `UrgencyNsLeg` (`uns_head.*`): the 5-bin urgency combiner (`proj(pool) -> tanh -> drop -> concat(reads, facts) ->
//!   mlp(43 -> 64 -> 5)`), full-batch class-balanced label-smoothed CE (`0.05`), balanced calm/urgent picker.

use std::path::Path;

use anyhow::{bail, Context, Result};
use rand_chacha::rand_core::SeedableRng;
use rand_chacha::ChaCha20Rng;
use serde_json::{json, Value};

use super::{parse_class_labels, read_mat_f32, read_protect_spaces, read_shaped_f32, read_vec_f32};
use crate::core::{DType, Device, Op, Tape, Tensor};
use crate::nano::attr::as_vk;
use crate::nano::blocks::{
    apply_mask, dropout_mask, fit_mean_sd, kaiming_linear_init, linear, mlp_plain, tanh_tape, zscore_host,
};
use crate::nano::losses::{bce_with_logits, ce_logits, host_bce_with_logits, host_log_softmax, mse, squared_hinge, Reduce};
use crate::nano::runner::{EvalReport, NanoLeg, ParamSpec};
use crate::nano::stepper::{ProtectSpace, Stepper};
use crate::nano::tensors;

/// `LOGIT_FLOOR_RH = ln(4)` (the Python reference): a read is sure at `|logit| >= ln 4`.
pub const LOGIT_FLOOR_RH: f64 = std::f64::consts::LN_2 * 2.0;

// ───────────────────────────── ReadHead (`rh_<id>_head.*`) ─────────────────────────────

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReadPick {
    /// Fewest sure-yes (`>= ln 4`) on hold no-rows, then most sure-yes on hold yes-rows, then lower hold BCE.
    Sure,
    /// Highest rounded balanced accuracy at logit 0, then lower hold BCE.
    Acc,
    /// Lowest hold BCE.
    Loss,
}

impl ReadPick {
    pub fn parse(s: &str) -> Result<Self> {
        match s {
            "sure" => Ok(Self::Sure),
            "acc" => Ok(Self::Acc),
            "loss" => Ok(Self::Loss),
            other => bail!("unknown read_head pick {other:?}: expected sure|acc|loss"),
        }
    }
}

/// Configuration for `ReadHeadLeg`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ReadHeadCfg {
    pub pick: ReadPick,
    /// Optional explicit positive-class weight in `bce_with_logits`. `None` uses the automatic
    /// class-balanced `(N - sum(y)) / max(sum(y), 1.0)`.
    pub pos_weight: Option<f32>,
}

impl Default for ReadHeadCfg {
    fn default() -> Self {
        Self { pick: ReadPick::Sure, pos_weight: None }
    }
}

/// Optional margin-protection rows for a later `ReadHead` sit (`sit_read_head` lines 424-435).
#[derive(Clone, Debug)]
pub struct MarginBank {
    pub h: Vec<Vec<f32>>,
    pub z0: Vec<f32>,
    pub keep: Vec<f32>,
    /// 1 = yes floor (`min(ln 4, keep)`), 0 = no ceiling (`keep`), 2 = exact canary (`keep`).
    pub kind: Vec<u8>,
    pub weight: f64,
}

/// Export payload for `ReadHeadLeg`.
#[derive(Clone, Debug)]
pub struct ReadHeadExport {
    pub read_id: String,
    pub d: usize,
    pub hidden: usize,
    pub drop: f64,
    pub h_train: Vec<Vec<f32>>,
    pub z0_train: Vec<f32>,
    pub y_train: Vec<f32>,
    pub row_w_train: Option<Vec<f32>>,
    pub h_hold: Vec<Vec<f32>>,
    pub z0_hold: Vec<f32>,
    pub y_hold: Vec<f32>,
    /// Present on a later sit: `mu`, `sd`, and `[fc1.w, fc1.b, fc2.w, fc2.b]`.
    pub keep: Option<(Vec<f32>, Vec<f32>, [Vec<f32>; 4])>,
    pub protect: Vec<ProtectSpace>,
    pub margin: Option<MarginBank>,
}

const RH_NAMES: [&str; 4] = ["fc1.weight", "fc1.bias", "fc2.weight", "fc2.bias"];

impl ReadHeadExport {
    pub fn read(dir: &Path) -> Result<Self> {
        let meta: Value = serde_json::from_str(&std::fs::read_to_string(dir.join("export.json")).context("export.json")?)?;
        let t = tensors::read(&dir.join("export.safetensors"))?;
        let read_id = meta["read_id"].as_str().unwrap_or("bar").to_string();
        let hidden = meta["hidden"].as_u64().unwrap_or(32) as usize;
        let drop = meta["drop"].as_f64().unwrap_or(0.1);
        let (h_train, d) = read_mat_f32(&t, "H_train")?;
        let n_tr = h_train.len();
        if n_tr == 0 || d == 0 {
            bail!("H_train must be non-empty, got [{n_tr}, {d}]");
        }
        let z0_train = read_vec_f32(&t, "z0_train")?;
        let y_train = read_vec_f32(&t, "y_train")?;
        if z0_train.len() != n_tr || y_train.len() != n_tr {
            bail!("train length mismatch: H_train={n_tr} z0_train={} y_train={}", z0_train.len(), y_train.len());
        }
        if y_train.iter().any(|v| !v.is_finite() || *v < 0.0 || *v > 1.0) {
            bail!("y_train values must be finite in [0, 1]");
        }
        let row_w_train = if t.contains_key("row_w_train") {
            let rw = read_vec_f32(&t, "row_w_train")?;
            if rw.len() != n_tr {
                bail!("row_w_train len {} != H_train len {n_tr}", rw.len());
            }
            if rw.iter().any(|v| !v.is_finite() || *v < 0.0) {
                bail!("row_w_train values must be finite and non-negative");
            }
            Some(rw)
        } else {
            None
        };
        let (h_hold, dh) = read_mat_f32(&t, "H_hold")?;
        let n_ho = h_hold.len();
        if dh != d {
            bail!("H_hold dim {dh} != H_train dim {d}");
        }
        let z0_hold = read_vec_f32(&t, "z0_hold")?;
        let y_hold = read_vec_f32(&t, "y_hold")?;
        if z0_hold.len() != n_ho || y_hold.len() != n_ho {
            bail!("hold length mismatch: H_hold={n_ho} z0_hold={} y_hold={}", z0_hold.len(), y_hold.len());
        }
        if y_hold.iter().any(|v| !v.is_finite() || *v < 0.0 || *v > 1.0) {
            bail!("y_hold values must be finite in [0, 1]");
        }

        let keep = if t.contains_key("keep.fc1.weight") {
            let mu = read_shaped_f32(&t, "keep.mu", &[d])?;
            let sd = read_shaped_f32(&t, "keep.sd", &[d])?;
            let w = [
                read_shaped_f32(&t, "keep.fc1.weight", &[hidden, d])?,
                read_shaped_f32(&t, "keep.fc1.bias", &[hidden])?,
                read_shaped_f32(&t, "keep.fc2.weight", &[1, hidden])?,
                read_shaped_f32(&t, "keep.fc2.bias", &[1])?,
            ];
            Some((mu, sd, w))
        } else {
            None
        };
        let protect = if let Some((_, _, ref kw)) = keep {
            let inits: Vec<Vec<f32>> = kw.iter().cloned().collect();
            read_protect_spaces(&t, &inits, &[(&["fc1"], 0, Some(1), hidden, d), (&["fc2"], 2, Some(3), 1, hidden)])?
        } else {
            Vec::new()
        };
        let margin = if t.contains_key("margin.H") {
            let (mh, md) = read_mat_f32(&t, "margin.H")?;
            let nm = mh.len();
            if md != d {
                bail!("margin.H dim {md} != d {d}");
            }
            let mz = read_vec_f32(&t, "margin.z")?;
            let mk = read_vec_f32(&t, "margin.keep")?;
            let raw_kind = read_vec_f32(&t, "margin.kind")?;
            if mz.len() != nm || mk.len() != nm || raw_kind.len() != nm {
                bail!("margin length mismatch: H={nm} z={} keep={} kind={}", mz.len(), mk.len(), raw_kind.len());
            }
            let mkind: Vec<u8> = parse_class_labels(&raw_kind, 3, "margin.kind")?.into_iter().map(|c| c as u8).collect();
            let weight = meta.get("margin_weight").and_then(|v| v.as_f64()).unwrap_or(10.0);
            if !weight.is_finite() || weight < 0.0 {
                bail!("margin_weight {weight} must be finite and non-negative");
            }
            Some(MarginBank { h: mh, z0: mz, keep: mk, kind: mkind, weight })
        } else {
            None
        };
        Ok(Self { read_id, d, hidden, drop, h_train, z0_train, y_train, row_w_train, h_hold, z0_hold, y_hold, keep, protect, margin })
    }
}

pub struct ReadHeadLeg {
    ex: ReadHeadExport,
    pick: ReadPick,
    mu: Vec<f32>,
    sd: Vec<f32>,
    z_train: Vec<Vec<f32>>,
    z_hold: Vec<Vec<f32>>,
    z_margin: Option<Vec<Vec<f32>>>,
    init_params: [Vec<f32>; 4],
    pos_weight: f64,
    first_sit: bool,
}

impl ReadHeadLeg {
    pub fn with_cfg(ex: ReadHeadExport, cfg: ReadHeadCfg, seed: i64) -> Result<Self> {
        let pos_weight = match cfg.pos_weight {
            Some(pw) => {
                if !pw.is_finite() || pw <= 0.0 {
                    bail!("pos_weight {pw} must be finite and > 0");
                }
                pw as f64
            }
            None => {
                let pos: f64 = ex.y_train.iter().map(|&v| v as f64).sum();
                (ex.y_train.len() as f64 - pos) / pos.max(1.0)
            }
        };
        let first_sit = ex.keep.is_none();
        let (mu, sd, init_params) = match &ex.keep {
            Some((m, s, kw)) => (m.clone(), s.clone(), kw.clone()),
            None => {
                let (m, s) = fit_mean_sd(&ex.h_train, ex.d);
                let mut rng = ChaCha20Rng::seed_from_u64(seed.rem_euclid(1 << 62) as u64 * 997 + 17);
                let (w1, b1) = kaiming_linear_init(&mut rng, ex.d, ex.hidden);
                let w2 = vec![0.0f32; ex.hidden];
                let b2 = vec![0.0f32; 1];
                (m, s, [w1, b1, w2, b2])
            }
        };
        let z_train: Vec<Vec<f32>> = ex.h_train.iter().map(|r| zscore_host(r, &mu, &sd)).collect();
        let z_hold: Vec<Vec<f32>> = ex.h_hold.iter().map(|r| zscore_host(r, &mu, &sd)).collect();
        let z_margin = ex.margin.as_ref().map(|mb| mb.h.iter().map(|r| zscore_host(r, &mu, &sd)).collect());
        Ok(Self { ex, pick: cfg.pick, mu, sd, z_train, z_hold, z_margin, init_params, pos_weight, first_sit })
    }

    pub fn new(ex: ReadHeadExport, pick: ReadPick, seed: i64) -> Self {
        Self::with_cfg(ex, ReadHeadCfg { pick, pos_weight: None }, seed)
            .expect("auto class-balanced pos_weight is always valid")
    }

    pub fn pos_weight(&self) -> f64 {
        self.pos_weight
    }

    fn prefix(&self) -> String {
        format!("rh_{}_head.", self.ex.read_id)
    }

    /// Forward `z0 + fc2(drop(gelu(fc1(z_in))))` on the tape -> `[B, 1]`.
    pub fn forward_tape<D: Device + 'static>(
        tape: &mut Tape<D>,
        params: &[Tensor],
        z_in: &[f64],
        z0: &[f64],
        b: usize,
        d: usize,
        drop_mask: Option<&[f64]>,
        tag: &str,
    ) -> Result<Tensor> {
        let xt = tape.input(&format!("rh.x.{tag}"), &[b, d], DType::F32, z_in)?;
        let delta = mlp_plain(tape, params, &xt, drop_mask)?;
        let z0t = tape.input(&format!("rh.z0.{tag}"), &[b, 1], DType::F32, z0)?;
        Ok(tape.op(Op::Add, &[&z0t, &delta])?)
    }
}

impl NanoLeg for ReadHeadLeg {
    fn leg_name(&self) -> &'static str {
        "urgency-read"
    }

    fn schema(&self) -> &'static str {
        "nano.urgency_read.rust-sit.v1"
    }

    fn param_specs(&self) -> Vec<ParamSpec> {
        let pre = self.prefix();
        let shapes = [vec![self.ex.hidden, self.ex.d], vec![self.ex.hidden], vec![1, self.ex.hidden], vec![1]];
        (0..4)
            .map(|i| {
                let name = format!("{pre}{}", RH_NAMES[i]);
                ParamSpec {
                    claim_src: if self.first_sit { None } else { Some(name.clone()) },
                    name,
                    shape: shapes[i].clone(),
                    init: self.init_params[i].clone(),
                }
            })
            .collect()
    }

    fn protect_spaces(&self) -> Vec<ProtectSpace> {
        self.ex.protect.clone()
    }

    fn exact_round_claims(&self) -> bool {
        true
    }

    fn n_train(&self) -> usize {
        self.ex.h_train.len()
    }

    fn step_batch<D: Device + 'static>(
        &mut self,
        tape: &mut Tape<D>,
        params: &[Tensor],
        stepper: &Stepper,
        batch: &[usize],
        rng: &mut ChaCha20Rng,
    ) -> Result<f64> {
        let b = batch.len();
        let d = self.ex.d;
        let mut x = Vec::with_capacity(b * d);
        let mut z0 = Vec::with_capacity(b);
        let mut y = Vec::with_capacity(b);
        let mut rw_vec = self.ex.row_w_train.as_ref().map(|_| Vec::with_capacity(b));
        for &i in batch {
            x.extend(self.z_train[i].iter().map(|&v| v as f64));
            z0.push(self.ex.z0_train[i] as f64);
            y.push(self.ex.y_train[i] as f64);
            if let (Some(src), Some(dst)) = (&self.ex.row_w_train, &mut rw_vec) {
                dst.push(src[i] as f64);
            }
        }
        let drop = dropout_mask(rng, b * self.ex.hidden, self.ex.drop);
        let logits = Self::forward_tape(tape, params, &x, &z0, b, d, drop.as_deref(), "tr")?;
        let reduce = if rw_vec.is_some() { Reduce::MeanWeighted } else { Reduce::Mean };
        let mut loss = bce_with_logits(tape, &logits, &y, rw_vec.as_deref(), self.pos_weight, reduce)?;

        // Optional margin protection (`sit_read_head` lines 424-435)
        if let (Some(mb), Some(zm)) = (&self.ex.margin, &self.z_margin) {
            let mut pen: Option<Tensor> = None;
            for target_kind in [1u8, 0u8, 2u8] {
                let idxs: Vec<usize> = (0..mb.kind.len()).filter(|&i| mb.kind[i] == target_kind).collect();
                if idxs.is_empty() {
                    continue;
                }
                let m = idxs.len();
                let mut mx = Vec::with_capacity(m * d);
                let mut mz0 = Vec::with_capacity(m);
                let mut bound = Vec::with_capacity(m);
                for &i in &idxs {
                    mx.extend(zm[i].iter().map(|&v| v as f64));
                    mz0.push(mb.z0[i] as f64);
                    let kl = mb.keep[i] as f64;
                    bound.push(if target_kind == 1 { kl.min(LOGIT_FLOOR_RH) } else { kl });
                }
                let dm = dropout_mask(rng, m * self.ex.hidden, self.ex.drop);
                let tag = format!("m{target_kind}");
                let lm = Self::forward_tape(tape, params, &mx, &mz0, m, d, dm.as_deref(), &tag)?;
                let bt = tape.input(&format!("rh.margin.b.{target_kind}"), &[m, 1], DType::F32, &bound)?;
                let term = match target_kind {
                    1 => squared_hinge(tape, &lm, &bt, true)?,
                    0 => squared_hinge(tape, &lm, &bt, false)?,
                    _ => mse(tape, &lm, &bt)?,
                };
                pen = Some(match pen {
                    None => term,
                    Some(acc) => tape.op(Op::Add, &[&acc, &term])?,
                });
            }
            if let Some(p) = pen {
                let sp = tape.op(Op::Scale(mb.weight), &[&p])?;
                loss = tape.op(Op::Add, &[&loss, &sp])?;
            }
        }

        let lv = tape.read(&loss)?[0];
        tape.backward(&loss, None)?;
        stepper.accumulate(tape, params)?;
        tape.end_step()?;
        if let Some(vk) = as_vk(&mut tape.dev) {
            vk.settle()?;
        }
        Ok(lv)
    }

    fn eval<D: Device + 'static>(&mut self, tape: &mut Tape<D>, params: &[Tensor]) -> Result<EvalReport> {
        let b = self.z_hold.len();
        let d = self.ex.d;
        let x: Vec<f64> = self.z_hold.iter().flat_map(|r| r.iter().map(|&v| v as f64)).collect();
        let z0: Vec<f64> = self.ex.z0_hold.iter().map(|&v| v as f64).collect();
        let lt = Self::forward_tape(tape, params, &x, &z0, b, d, None, "ev")?;
        let lh = tape.read(&lt)?;
        tape.end_step()?;
        if let Some(vk) = as_vk(&mut tape.dev) {
            vk.settle()?;
        }
        let mut hl_sum = 0.0f64;
        let (mut yes_ok, mut yes_n, mut no_ok, mut no_n) = (0usize, 0usize, 0usize, 0usize);
        let (mut false_sure, mut true_sure) = (0usize, 0usize);
        for i in 0..b {
            let y = self.ex.y_hold[i] as f64;
            hl_sum += host_bce_with_logits(lh[i], y);
            if y >= 0.5 {
                yes_n += 1;
                if lh[i] > 0.0 {
                    yes_ok += 1;
                }
                if lh[i] >= LOGIT_FLOOR_RH {
                    true_sure += 1;
                }
            } else {
                no_n += 1;
                if lh[i] <= 0.0 {
                    no_ok += 1;
                }
                if lh[i] >= LOGIT_FLOOR_RH {
                    false_sure += 1;
                }
            }
        }
        let hl = hl_sum / b.max(1) as f64;
        let yes_acc = if yes_n > 0 { yes_ok as f64 / yes_n as f64 } else { 1.0 };
        let no_acc = if no_n > 0 { no_ok as f64 / no_n as f64 } else { 1.0 };
        let bal = 0.5 * (yes_acc + no_acc);
        let bal_r = (bal * 10000.0).round() / 10000.0;
        let score = match self.pick {
            ReadPick::Sure => vec![-(false_sure as f64), true_sure as f64, -hl],
            ReadPick::Acc => vec![bal_r, -hl],
            ReadPick::Loss => vec![-hl],
        };
        Ok(EvalReport {
            score,
            halt_why: Vec::new(),
            metrics: json!({
                "hold_loss": hl, "hold_balanced": bal_r, "false_sure": false_sure, "true_sure": true_sure,
                "yes_n": yes_n, "no_n": no_n,
            }),
        })
    }

    fn finalize<D: Device + 'static>(
        &mut self,
        _tape: &mut Tape<D>,
        _params: &[Tensor],
    ) -> Result<(Vec<(String, Vec<usize>, Vec<f32>)>, Value)> {
        let pre = self.prefix();
        let entries = vec![
            (format!("{pre}mu"), vec![self.ex.d], self.mu.clone()),
            (format!("{pre}sd"), vec![self.ex.d], self.sd.clone()),
        ];
        let extra = json!({
            "read_id": self.ex.read_id, "d": self.ex.d, "hidden": self.ex.hidden,
            "first_sit": self.first_sit, "pick": format!("{:?}", self.pick),
            "pos_weight": self.pos_weight,
        });
        Ok((entries, extra))
    }
}

// ───────────────────────────── UrgencyNSHead (`uns_head.*`) ─────────────────────────────

pub const UNS_BINS: usize = 5;
const UNS_NAMES: [&str; 6] = ["proj.weight", "proj.bias", "mlp.0.weight", "mlp.0.bias", "mlp.2.weight", "mlp.2.bias"];

#[derive(Clone, Debug)]
pub struct UrgencyNsExport {
    pub d: usize,
    pub k: usize,
    pub nf: usize,
    pub proj: usize,
    pub hidden: usize,
    pub drop: f64,
    pub use_pool: bool,
    pub x_train: Vec<Vec<f32>>,
    pub y_train: Vec<usize>,
    pub pick_rows: Option<Vec<usize>>,
    pub x_hold: Vec<Vec<f32>>,
    pub y_hold: Vec<usize>,
    pub keep: Option<(Vec<f32>, Vec<f32>, bool, [Vec<f32>; 6])>,
    pub protect: Vec<ProtectSpace>,
}

impl UrgencyNsExport {
    pub fn read(dir: &Path) -> Result<Self> {
        let meta: Value = serde_json::from_str(&std::fs::read_to_string(dir.join("export.json")).context("export.json")?)?;
        let t = tensors::read(&dir.join("export.safetensors"))?;
        let d = meta["d"].as_u64().context("meta.d")? as usize;
        let k = meta["k"].as_u64().unwrap_or(3) as usize;
        let nf = meta["nf"].as_u64().unwrap_or(8) as usize;
        let proj = meta["proj"].as_u64().unwrap_or(32) as usize;
        let hidden = meta["hidden"].as_u64().unwrap_or(64) as usize;
        let drop = meta["drop"].as_f64().unwrap_or(0.1);
        let use_pool = meta["use_pool"].as_bool().unwrap_or(true);
        let (x_train, dim) = read_mat_f32(&t, "X_train")?;
        if x_train.is_empty() || dim != d + k + nf {
            bail!("X_train shape [{}, {dim}] invalid (want non-empty, cols={})", x_train.len(), d + k + nf);
        }
        let y_train = parse_class_labels(&read_vec_f32(&t, "y_train")?, UNS_BINS, "y_train")?;
        if y_train.len() != x_train.len() {
            bail!("y_train len {} != X_train len {}", y_train.len(), x_train.len());
        }
        let (x_hold, dimh) = read_mat_f32(&t, "X_hold")?;
        if dimh != dim {
            bail!("X_hold dim {dimh} != {dim}");
        }
        let y_hold = parse_class_labels(&read_vec_f32(&t, "y_hold")?, UNS_BINS, "y_hold")?;
        if y_hold.len() != x_hold.len() {
            bail!("y_hold len {} != X_hold len {}", y_hold.len(), x_hold.len());
        }
        let pick_rows = match meta.get("pick_rows") {
            None | Some(Value::Null) => None,
            Some(Value::Array(a)) => {
                let mut idx = Vec::with_capacity(a.len());
                for x in a {
                    let u = x.as_u64().context("pick_rows entries must be non-negative integers")? as usize;
                    if u >= x_train.len() {
                        bail!("pick_rows index {u} >= X_train len {}", x_train.len());
                    }
                    idx.push(u);
                }
                Some(idx)
            }
            Some(_) => bail!("meta.pick_rows must be an array of indices"),
        };
        let keep = if t.contains_key("keep.proj.weight") {
            let mu = read_shaped_f32(&t, "keep.mu", &[d])?;
            let sd = read_shaped_f32(&t, "keep.sd", &[d])?;
            let up = t.get("keep.use_pool").map(|v| v.data[0] >= 0.5).unwrap_or(use_pool);
            let rd = proj + k + nf;
            let w = [
                read_shaped_f32(&t, "keep.proj.weight", &[proj, d])?,
                read_shaped_f32(&t, "keep.proj.bias", &[proj])?,
                read_shaped_f32(&t, "keep.mlp.0.weight", &[hidden, rd])?,
                read_shaped_f32(&t, "keep.mlp.0.bias", &[hidden])?,
                read_shaped_f32(&t, "keep.mlp.2.weight", &[UNS_BINS, hidden])?,
                read_shaped_f32(&t, "keep.mlp.2.bias", &[UNS_BINS])?,
            ];
            Some((mu, sd, up, w))
        } else {
            None
        };
        let protect = if let Some((_, _, up, ref kw)) = keep {
            let inits: Vec<Vec<f32>> = kw.iter().cloned().collect();
            let mut layers: Vec<(&[&str], usize, Option<usize>, usize, usize)> = vec![
                (&["mlp.0", "mlp0"], 2, Some(3), hidden, proj + k + nf),
                (&["mlp.2", "mlp2"], 4, Some(5), UNS_BINS, hidden),
            ];
            if up {
                layers.insert(0, (&["proj"], 0, Some(1), proj, d));
            }
            read_protect_spaces(&t, &inits, &layers)?
        } else {
            Vec::new()
        };
        Ok(Self { d, k, nf, proj, hidden, drop, use_pool, x_train, y_train, pick_rows, x_hold, y_hold, keep, protect })
    }
}

pub struct UrgencyNsLeg {
    ex: UrgencyNsExport,
    mu: Vec<f32>,
    sd: Vec<f32>,
    use_pool: bool,
    pool_train: Vec<Vec<f32>>,
    rest_train: Vec<Vec<f32>>,
    pool_hold: Vec<Vec<f32>>,
    rest_hold: Vec<Vec<f32>>,
    init_params: [Vec<f32>; 6],
    class_w: Vec<f64>,
    first_sit: bool,
}

fn split_uns_rows(rows: &[Vec<f32>], d: usize, k: usize, mu: &[f32], sd: &[f32]) -> (Vec<Vec<f32>>, Vec<Vec<f32>>) {
    let mut pools = Vec::with_capacity(rows.len());
    let mut rests = Vec::with_capacity(rows.len());
    for r in rows {
        pools.push(zscore_host(&r[..d], mu, sd));
        let mut rest = Vec::with_capacity(r.len() - d);
        for j in 0..k {
            rest.push(r[d + j].clamp(-12.0, 12.0) / 4.0);
        }
        rest.extend_from_slice(&r[d + k..]);
        rests.push(rest);
    }
    (pools, rests)
}

impl UrgencyNsLeg {
    pub fn new(ex: UrgencyNsExport, seed: i64) -> Self {
        let first_sit = ex.keep.is_none();
        let (mu, sd, use_pool, init_params) = match &ex.keep {
            Some((m, s, up, kw)) => (m.clone(), s.clone(), *up, kw.clone()),
            None => {
                let raw_pool: Vec<Vec<f32>> = ex.x_train.iter().map(|r| r[..ex.d].to_vec()).collect();
                let (m, s) = fit_mean_sd(&raw_pool, ex.d);
                let mut rng = ChaCha20Rng::seed_from_u64(seed.rem_euclid(1 << 62) as u64 * 991 + 29);
                let (pw, pb) = kaiming_linear_init(&mut rng, ex.d, ex.proj);
                let (m0w, m0b) = kaiming_linear_init(&mut rng, ex.proj + ex.k + ex.nf, ex.hidden);
                let m2w = vec![0.0f32; UNS_BINS * ex.hidden];
                let m2b = vec![0.0f32; UNS_BINS];
                (m, s, ex.use_pool, [pw, pb, m0w, m0b, m2w, m2b])
            }
        };
        let (pool_train, rest_train) = split_uns_rows(&ex.x_train, ex.d, ex.k, &mu, &sd);
        let (pool_hold, rest_hold) = split_uns_rows(&ex.x_hold, ex.d, ex.k, &mu, &sd);
        let mut cnt = [0usize; UNS_BINS];
        for &y in &ex.y_train {
            if y < UNS_BINS {
                cnt[y] += 1;
            }
        }
        let n = ex.y_train.len() as f64;
        let class_w: Vec<f64> = cnt.iter().map(|&c| if c > 0 { n / (UNS_BINS as f64 * c as f64) } else { 0.0 }).collect();
        Self { ex, mu, sd, use_pool, pool_train, rest_train, pool_hold, rest_hold, init_params, class_w, first_sit }
    }

    pub fn forward_tape<D: Device + 'static>(
        tape: &mut Tape<D>,
        params: &[Tensor],
        pool_z: &[f64],
        rest: &[f64],
        b: usize,
        d: usize,
        rest_d: usize,
        use_pool: bool,
        drop_mask: Option<&[f64]>,
    ) -> Result<Tensor> {
        let pt = tape.input("uns.pool", &[b, d], DType::F32, pool_z)?;
        let pr = linear(tape, &pt, &params[0], Some(&params[1]))?;
        let mut z = tanh_tape(tape, &pr)?;
        if let Some(m) = drop_mask {
            z = apply_mask(tape, &z, m, "uns.drop")?;
        }
        if !use_pool {
            z = tape.op(Op::Scale(0.0), &[&z])?;
        }
        let rt = tape.input("uns.rest", &[b, rest_d], DType::F32, rest)?;
        let cat = tape.op(Op::Concat, &[&z, &rt])?;
        mlp_plain(tape, &params[2..6], &cat, None)
    }

    fn eval_slice<D: Device + 'static>(
        &self,
        tape: &mut Tape<D>,
        params: &[Tensor],
        pools: &[Vec<f32>],
        rests: &[Vec<f32>],
        ys: &[usize],
    ) -> Result<(f64, f64, f64, f64)> {
        let b = pools.len();
        let rd = self.ex.k + self.ex.nf;
        let p: Vec<f64> = pools.iter().flat_map(|r| r.iter().map(|&v| v as f64)).collect();
        let r: Vec<f64> = rests.iter().flat_map(|r| r.iter().map(|&v| v as f64)).collect();
        let lt = Self::forward_tape(tape, params, &p, &r, b, self.ex.d, rd, self.use_pool, None)?;
        let logits = tape.read(&lt)?;
        tape.end_step()?;
        if let Some(vk) = as_vk(&mut tape.dev) {
            vk.settle()?;
        }
        let (mut ce_sum, mut calm_mass, mut urg_mass) = (0.0f64, 0.0f64, 0.0f64);
        let (mut calm_ok, mut calm_n, mut urg_ok, mut urg_n) = (0usize, 0usize, 0usize, 0usize);
        for i in 0..b {
            let row = &logits[i * UNS_BINS..(i + 1) * UNS_BINS];
            let lp = host_log_softmax(row);
            ce_sum -= lp[ys[i]];
            let pr: Vec<f64> = lp.iter().map(|&v| v.exp()).collect();
            let u_mass = pr[3] + pr[4];
            let c_mass = pr[0] + pr[1] + pr[2];
            let pred_urg = u_mass > 0.5;
            if ys[i] >= 3 {
                urg_n += 1;
                urg_mass += u_mass;
                if pred_urg {
                    urg_ok += 1;
                }
            } else {
                calm_n += 1;
                calm_mass += c_mass;
                if !pred_urg {
                    calm_ok += 1;
                }
            }
        }
        let hl = ce_sum / b.max(1) as f64;
        let calm = if calm_n > 0 { calm_mass / calm_n as f64 } else { 1.0 };
        let urg = if urg_n > 0 { urg_mass / urg_n as f64 } else { 1.0 };
        let bal = 0.5 * (if calm_n > 0 { calm_ok as f64 / calm_n as f64 } else { 1.0 })
            + 0.5 * (if urg_n > 0 { urg_ok as f64 / urg_n as f64 } else { 1.0 });
        Ok((hl, bal, calm, urg))
    }
}

impl NanoLeg for UrgencyNsLeg {
    fn leg_name(&self) -> &'static str {
        "urgency-ns"
    }

    fn schema(&self) -> &'static str {
        "nano.urgency_ns.rust-sit.v1"
    }

    fn param_specs(&self) -> Vec<ParamSpec> {
        let rd = self.ex.proj + self.ex.k + self.ex.nf;
        let shapes = [
            vec![self.ex.proj, self.ex.d],
            vec![self.ex.proj],
            vec![self.ex.hidden, rd],
            vec![self.ex.hidden],
            vec![UNS_BINS, self.ex.hidden],
            vec![UNS_BINS],
        ];
        (0..6)
            .map(|i| {
                let name = format!("uns_head.{}", UNS_NAMES[i]);
                ParamSpec {
                    claim_src: if self.first_sit { None } else { Some(name.clone()) },
                    name,
                    shape: shapes[i].clone(),
                    init: self.init_params[i].clone(),
                }
            })
            .collect()
    }

    fn protect_spaces(&self) -> Vec<ProtectSpace> {
        self.ex.protect.clone()
    }

    fn exact_round_claims(&self) -> bool {
        true
    }

    fn n_train(&self) -> usize {
        self.ex.x_train.len()
    }

    fn step_batch<D: Device + 'static>(
        &mut self,
        tape: &mut Tape<D>,
        params: &[Tensor],
        stepper: &Stepper,
        batch: &[usize],
        rng: &mut ChaCha20Rng,
    ) -> Result<f64> {
        let b = batch.len();
        let rd = self.ex.k + self.ex.nf;
        let mut p = Vec::with_capacity(b * self.ex.d);
        let mut r = Vec::with_capacity(b * rd);
        let mut y = Vec::with_capacity(b);
        for &i in batch {
            p.extend(self.pool_train[i].iter().map(|&v| v as f64));
            r.extend(self.rest_train[i].iter().map(|&v| v as f64));
            y.push(self.ex.y_train[i]);
        }
        let drop = dropout_mask(rng, b * self.ex.proj, self.ex.drop);
        let logits = Self::forward_tape(tape, params, &p, &r, b, self.ex.d, rd, self.use_pool, drop.as_deref())?;
        let loss = ce_logits(tape, &logits, &y, Some(&self.class_w), None, 0.05, Reduce::MeanWeighted)?;
        let lv = tape.read(&loss)?[0];
        tape.backward(&loss, None)?;
        stepper.accumulate(tape, params)?;
        tape.end_step()?;
        if let Some(vk) = as_vk(&mut tape.dev) {
            vk.settle()?;
        }
        Ok(lv)
    }

    fn eval<D: Device + 'static>(&mut self, tape: &mut Tape<D>, params: &[Tensor]) -> Result<EvalReport> {
        let (hl, bal, calm, urg) = self.eval_slice(tape, params, &self.pool_hold, &self.rest_hold, &self.ex.y_hold)?;
        let first = if let Some(ref pick_idx) = self.ex.pick_rows {
            if !pick_idx.is_empty() {
                let pp: Vec<Vec<f32>> = pick_idx.iter().map(|&i| self.pool_train[i].clone()).collect();
                let rr: Vec<Vec<f32>> = pick_idx.iter().map(|&i| self.rest_train[i].clone()).collect();
                let yy: Vec<usize> = pick_idx.iter().map(|&i| self.ex.y_train[i]).collect();
                let (_, gbal, _, _) = self.eval_slice(tape, params, &pp, &rr, &yy)?;
                0.5 * (bal + gbal)
            } else {
                bal
            }
        } else {
            bal
        };
        let first_r = (first * 10000.0).round() / 10000.0;
        Ok(EvalReport {
            score: vec![first_r, calm.min(urg), -hl],
            halt_why: Vec::new(),
            metrics: json!({
                "hold_loss": hl, "hold_balanced": first_r, "hold_calm": calm, "hold_urgent": urg,
            }),
        })
    }

    fn finalize<D: Device + 'static>(
        &mut self,
        _tape: &mut Tape<D>,
        _params: &[Tensor],
    ) -> Result<(Vec<(String, Vec<usize>, Vec<f32>)>, Value)> {
        let entries = vec![
            ("uns_head.use_pool".into(), vec![1], vec![if self.use_pool { 1.0 } else { 0.0 }]),
            ("uns_head.mu".into(), vec![self.ex.d], self.mu.clone()),
            ("uns_head.sd".into(), vec![self.ex.d], self.sd.clone()),
        ];
        let extra = json!({
            "d": self.ex.d, "k": self.ex.k, "nf": self.ex.nf, "proj": self.ex.proj,
            "hidden": self.ex.hidden, "use_pool": self.use_pool, "first_sit": self.first_sit,
        });
        Ok((entries, extra))
    }
}
