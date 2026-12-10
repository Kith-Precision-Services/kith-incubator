//! Noul legs (the Python reference):
//!
//! - `NoulFlipsLeg` (`noul_pairm.*` + `noul_pairm_x.*` + optional `neg` gate):
//!   Base `noul_pairm` (`LN(3h)->Lin(3h,256)->GELU->Lin(256,1)`) + v2 flip channel
//!   (`qpool` attention over unit token embeddings, `qproj`/`sproj`/`aproj` -> `j: LN(201)->Lin(201,128)->GELU->Lin(128,1)`)
//!   + negation gate `z = r * (1 - 2 * sigmoid(neg([qn, az])))`.
//!   Loss: domain/class-balanced smoothed BCE + `neg_w * BCE(nl, NEG)` + `neg_w * BCE(bank_nl, BY)`.
//!   Eval: minimax or mean domain BCE, plus `heldout_auc`, `heldout_neg_flip`, `heldout_swap_d`, `heldout_gate_acc`.
//! - `NoulWellLeg` (`noul_well.*` | `noul_w5p.*` | `ns_head2.*`):
//!   Residual MLP `LN(5h+8)->Lin(5h+8,256)->GELU->Lin(256,1)` on `z_base`, with smoothed BCE on taught rows
//!   + `l2_keep * mean(r^2)` + `l2_anchor * mean(r[anchor]^2)`.

use std::collections::BTreeMap;
use std::path::Path;
use std::rc::Rc;

use anyhow::{bail, Context, Result};
use rand_chacha::rand_core::{Rng, SeedableRng};
use rand_chacha::ChaCha20Rng;
use serde_json::{json, Value};

use super::{read_mat_f32, read_shaped_f32, read_vec_f32};
use crate::core::{DType, Device, Op, Tape, Tensor};
use crate::nano::attr::as_vk;
use crate::nano::blocks::{attn_pool_embed, auc, kaiming_linear_init, linear, mlp_ln, zscore_host, PAD_MASK};
use crate::nano::losses::{
    bce_with_logits, fit_temp_bce_bounded, host_bce_with_logits, l2_mean, Reduce,
};
use crate::nano::runner::{EvalReport, NanoLeg, ParamSpec};
use crate::nano::stepper::Stepper;
use crate::nano::tensors;

pub const NOUL_HID: usize = 256;
pub const NOUL_PROJ: usize = 64;
pub const NOUL_J_IN: usize = 8 + 3 * NOUL_PROJ + 1; // 201
pub const NOUL_J_HID: usize = 128;
pub const NOUL_NEG_HID: usize = 64;

pub const NOUL_BASE_NAMES: [&str; 6] = [
    "noul_pairm.0.weight",
    "noul_pairm.0.bias",
    "noul_pairm.1.weight",
    "noul_pairm.1.bias",
    "noul_pairm.3.weight",
    "noul_pairm.3.bias",
];

pub const NOUL_X_NAMES: [&str; 14] = [
    "noul_pairm_x.qatt.weight",
    "noul_pairm_x.qatt.bias",
    "noul_pairm_x.qproj.weight",
    "noul_pairm_x.qproj.bias",
    "noul_pairm_x.sproj.weight",
    "noul_pairm_x.sproj.bias",
    "noul_pairm_x.aproj.weight",
    "noul_pairm_x.aproj.bias",
    "noul_pairm_x.j.0.weight",
    "noul_pairm_x.j.0.bias",
    "noul_pairm_x.j.1.weight",
    "noul_pairm_x.j.1.bias",
    "noul_pairm_x.j.3.weight",
    "noul_pairm_x.j.3.bias",
];

pub const NOUL_NEG_NAMES: [&str; 6] = [
    "noul_pairm_x.neg.0.weight",
    "noul_pairm_x.neg.0.bias",
    "noul_pairm_x.neg.1.weight",
    "noul_pairm_x.neg.1.bias",
    "noul_pairm_x.neg.3.weight",
    "noul_pairm_x.neg.3.bias",
];

pub fn noul_base_shapes(h: usize) -> [Vec<usize>; 6] {
    [vec![3 * h], vec![3 * h], vec![NOUL_HID, 3 * h], vec![NOUL_HID], vec![1, NOUL_HID], vec![1]]
}

pub fn noul_x_shapes(h: usize) -> [Vec<usize>; 14] {
    [
        vec![1, h],
        vec![1],
        vec![NOUL_PROJ, h],
        vec![NOUL_PROJ],
        vec![NOUL_PROJ, h],
        vec![NOUL_PROJ],
        vec![NOUL_PROJ, h],
        vec![NOUL_PROJ],
        vec![NOUL_J_IN],
        vec![NOUL_J_IN],
        vec![NOUL_J_HID, NOUL_J_IN],
        vec![NOUL_J_HID],
        vec![1, NOUL_J_HID],
        vec![1],
    ]
}

pub fn noul_neg_shapes(h: usize) -> [Vec<usize>; 6] {
    [vec![2 * h], vec![2 * h], vec![NOUL_NEG_HID, 2 * h], vec![NOUL_NEG_HID], vec![1, NOUL_NEG_HID], vec![1]]
}

#[derive(Clone, Debug)]
pub struct NoulFlipRow {
    pub id: String,
    pub s_idx: usize,
    pub a_idx: usize,
    /// Index into `Export::q_embeds` for question+criteria (`qp`) and instruction-only (`qn`).
    pub q_idx: usize,
    pub n_idx: usize,
    pub m8: [f32; 8],
    pub y: f64,
    pub neg: f64,
    pub weight: f64,
    pub dom: usize,
    pub is_train: bool,
    /// `""` | `"neg"` | `"swap"`, and base row id for twin flip/swap metrics.
    pub twin: String,
    pub of: String,
}

#[derive(Clone, Debug)]
pub struct GateBankRow {
    pub a_idx: usize,
    pub q_idx: usize,
    pub y: f64,
}

#[derive(Clone, Debug)]
pub struct NoulFlipsExport {
    pub h: usize,
    pub q_len: usize,
    pub texts_v: Vec<Vec<f32>>,
    /// Unique question token unit-embedding tables `[n_q][q_len * h]` + `[n_q][q_len]` real-token bool mask.
    pub q_embeds: Vec<Vec<f32>>,
    pub q_masks: Vec<Vec<bool>>,
    pub mu: Vec<f32>,
    pub sd: Vec<f32>,
    pub mmu: [f32; 8],
    pub msd: [f32; 8],
    pub rows: Vec<NoulFlipRow>,
    pub bank: Vec<GateBankRow>,
    pub n_doms: usize,
    /// Optional warm base `noul_pairm` (6 tensors); required when `room_gate = true`.
    pub keep_base: Option<Vec<Vec<f32>>>,
    /// Optional keep `noul_pairm_x` (14 tensors) + `neg` (6 tensors) for later sits.
    pub keep_x: Option<Vec<Vec<f32>>>,
    pub keep_neg: Option<Vec<Vec<f32>>>,
    pub keep_temp: f32,
}

impl NoulFlipsExport {
    pub fn read(dir: &Path) -> Result<Self> {
        let meta: Value = serde_json::from_str(&std::fs::read_to_string(dir.join("export.json")).context("export.json")?)?;
        let t = tensors::read(&dir.join("export.safetensors"))?;
        let (texts_v, h) = read_mat_f32(&t, "V")?;
        if texts_v.is_empty() || h == 0 {
            bail!("V must be non-empty");
        }
        let qe = tensors::get(&t, "Q_embeds")?;
        if qe.shape.len() != 3 || qe.shape[2] != h || qe.shape[0] == 0 || qe.shape[1] == 0 {
            bail!("Q_embeds expected [n_q, L, {h}], got {:?}", qe.shape);
        }
        let (n_q, q_len) = (qe.shape[0], qe.shape[1]);
        let q_embeds: Vec<Vec<f32>> = qe.f32().chunks_exact(q_len * h).map(|c| c.to_vec()).collect();
        let (qm_raw, qm_l) = read_mat_f32(&t, "Q_mask")?;
        if qm_raw.len() != n_q || qm_l != q_len {
            bail!("Q_mask shape [{}, {qm_l}] != [{n_q}, {q_len}]", qm_raw.len());
        }
        let q_masks: Vec<Vec<bool>> = qm_raw.into_iter().map(|r| r.into_iter().map(|v| v >= 0.5).collect()).collect();
        for (i, m) in q_masks.iter().enumerate() {
            if !m.iter().any(|&v| v) {
                bail!("Q_mask[{i}] has no unmasked tokens");
            }
        }
        let mu = read_shaped_f32(&t, "noul_pairm_mu", &[h])?;
        let sd = read_shaped_f32(&t, "noul_pairm_sd", &[h])?;
        let mmu_v = read_shaped_f32(&t, "noul_pairm_mmu", &[8])?;
        let msd_v = read_shaped_f32(&t, "noul_pairm_msd", &[8])?;
        let mut mmu = [0.0f32; 8];
        let mut msd = [1.0f32; 8];
        mmu.copy_from_slice(&mmu_v);
        msd.copy_from_slice(&msd_v);
        let (m8_all, m8_c) = read_mat_f32(&t, "M8")?;
        if m8_c != 8 {
            bail!("M8 cols {m8_c} != 8");
        }
        let r_arr = meta["rows"].as_array().context("meta.rows")?;
        if r_arr.len() != m8_all.len() || r_arr.is_empty() {
            bail!("rows len {} != M8 len {} (or empty)", r_arr.len(), m8_all.len());
        }
        let mut rows = Vec::with_capacity(r_arr.len());
        let mut max_dom = 0usize;
        for (i, r) in r_arr.iter().enumerate() {
            let s_idx = r["s"].as_u64().context("row.s")? as usize;
            let a_idx = r["a"].as_u64().context("row.a")? as usize;
            let q_idx = r["q"].as_u64().context("row.q")? as usize;
            let n_idx = r["n"].as_u64().context("row.n")? as usize;
            if s_idx >= texts_v.len() || a_idx >= texts_v.len() || q_idx >= n_q || n_idx >= n_q {
                bail!("row[{i}] index out of bounds");
            }
            let y = r["y"].as_f64().context("row.y")?;
            let neg = r.get("neg").and_then(|v| v.as_f64()).unwrap_or(0.0);
            let weight = r.get("weight").and_then(|v| v.as_f64()).unwrap_or(1.0);
            if !y.is_finite() || !(0.0..=1.0).contains(&y) || !neg.is_finite() || !(0.0..=1.0).contains(&neg) || !weight.is_finite() || weight < 0.0 {
                bail!("row[{i}] invalid y={y} neg={neg} weight={weight}");
            }
            let dom = r.get("dom").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
            max_dom = max_dom.max(dom);
            let mut m8 = [0.0f32; 8];
            m8.copy_from_slice(&m8_all[i]);
            rows.push(NoulFlipRow {
                id: r.get("id").and_then(|v| v.as_str()).unwrap_or("").to_string(),
                s_idx,
                a_idx,
                q_idx,
                n_idx,
                m8,
                y,
                neg,
                weight,
                dom,
                is_train: r["split"].as_str().unwrap_or("train") == "train",
                twin: r.get("twin").and_then(|v| v.as_str()).unwrap_or("").to_string(),
                of: r.get("of").and_then(|v| v.as_str()).unwrap_or("").to_string(),
            });
        }
        let mut bank = Vec::new();
        if let Some(ba) = meta.get("bank").and_then(|v| v.as_array()) {
            for (i, b) in ba.iter().enumerate() {
                let a_idx = b["a"].as_u64().context("bank.a")? as usize;
                let q_idx = b["q"].as_u64().context("bank.q")? as usize;
                let y = b["y"].as_f64().context("bank.y")?;
                if a_idx >= texts_v.len() || q_idx >= n_q || !y.is_finite() || !(0.0..=1.0).contains(&y) {
                    bail!("bank[{i}] invalid");
                }
                bank.push(GateBankRow { a_idx, q_idx, y });
            }
        }
        let read_group = |names: &[&str], sh: &[Vec<usize>]| -> Result<Option<Vec<Vec<f32>>>> {
            if !t.contains_key(names[0]) {
                return Ok(None);
            }
            let mut out = Vec::with_capacity(names.len());
            for (n, s) in names.iter().zip(sh) {
                out.push(read_shaped_f32(&t, n, s)?);
            }
            Ok(Some(out))
        };
        let keep_base = read_group(&NOUL_BASE_NAMES, &noul_base_shapes(h))?;
        let keep_x = read_group(&NOUL_X_NAMES, &noul_x_shapes(h))?;
        let keep_neg = read_group(&NOUL_NEG_NAMES, &noul_neg_shapes(h))?;
        let keep_temp_f64 = meta.get("keep_temp").and_then(|v| v.as_f64()).unwrap_or(1.0);
        if !keep_temp_f64.is_finite() || keep_temp_f64 <= 0.0 {
            bail!("noul_flips keep_temp {keep_temp_f64} must be finite and > 0");
        }
        let keep_temp = keep_temp_f64 as f32;
        if !rows.iter().any(|r| r.is_train) {
            bail!("noul_flips export has zero train rows");
        }
        Ok(Self {
            h,
            q_len,
            texts_v,
            q_embeds,
            q_masks,
            mu,
            sd,
            mmu,
            msd,
            rows,
            bank,
            n_doms: max_dom + 1,
            keep_base,
            keep_x,
            keep_neg,
            keep_temp,
        })
    }
}

#[derive(Clone, Debug)]
pub struct NoulFlipsCfg {
    pub smooth: f64,
    pub gate: bool,
    pub neg_w: f64,
    pub room_gate: bool,
    pub stop_minimax: bool,
    pub calibrate: bool,
}

impl Default for NoulFlipsCfg {
    fn default() -> Self {
        Self { smooth: 0.1, gate: true, neg_w: 1.0, room_gate: false, stop_minimax: true, calibrate: true }
    }
}

pub struct NoulFlipsLeg {
    ex: NoulFlipsExport,
    cfg: NoulFlipsCfg,
    zv: Vec<Vec<f32>>,
    mz: Vec<[f32; 8]>,
    train_idx: Vec<usize>,
    hold_idx: Vec<usize>,
    specs: Vec<ParamSpec>,
    /// Precomputed frozen base logits `z0` when `room_gate = true` (base `noul_pairm` frozen).
    frozen_z0: Option<Vec<f32>>,
}

fn eval_base_host(w: &[Vec<f32>], h: usize, s_z: &[f32], a_z: &[f32]) -> f32 {
    let mut x = Vec::with_capacity(3 * h);
    x.extend_from_slice(a_z);
    x.extend((0..h).map(|j| s_z[j] * a_z[j]));
    x.extend((0..h).map(|j| (s_z[j] - a_z[j]).abs()));
    let n = 3 * h;
    let mean = x.iter().map(|&v| v as f64).sum::<f64>() / n as f64;
    let var = x.iter().map(|&v| (v as f64 - mean).powi(2)).sum::<f64>() / n as f64;
    let inv_std = 1.0 / (var + 1e-5).sqrt();
    let mut y = vec![0.0f64; n];
    for j in 0..n {
        y[j] = (x[j] as f64 - mean) * inv_std * w[0][j] as f64 + w[1][j] as f64;
    }
    let mut h1 = vec![0.0f64; NOUL_HID];
    for o in 0..NOUL_HID {
        let mut s = w[3][o] as f64;
        for j in 0..n {
            s += y[j] * w[2][o * n + j] as f64;
        }
        // exact GELU: 0.5 * x * (1 + erf(x / sqrt(2)))
        h1[o] = 0.5 * s * (1.0 + erf_approx(s * std::f64::consts::FRAC_1_SQRT_2));
    }
    let mut out = w[5][0] as f64;
    for o in 0..NOUL_HID {
        out += h1[o] * w[4][o] as f64;
    }
    out as f32
}

fn erf_approx(x: f64) -> f64 {
    // Abramowitz & Stegun 7.1.26 (< 1.5e-7 max error)
    let sign = if x < 0.0 { -1.0 } else { 1.0 };
    let ax = x.abs();
    let t = 1.0 / (1.0 + 0.3275911 * ax);
    let y = 1.0 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * (-ax * ax).exp();
    sign * y
}

impl NoulFlipsLeg {
    pub fn new(ex: NoulFlipsExport, cfg: NoulFlipsCfg, seed: i64) -> Result<Self> {
        if !cfg.smooth.is_finite() || !(0.0..1.0).contains(&cfg.smooth) {
            bail!("noul-flips smooth {} must be finite in [0, 1)", cfg.smooth);
        }
        if !cfg.neg_w.is_finite() || cfg.neg_w < 0.0 {
            bail!("noul-flips neg_w {} must be finite and >= 0", cfg.neg_w);
        }
        if !ex.keep_temp.is_finite() || ex.keep_temp <= 0.0 {
            bail!("noul-flips keep_temp {} must be finite and > 0", ex.keep_temp);
        }
        let h = ex.h;
        if cfg.room_gate && ex.keep_base.is_none() {
            bail!("noul-flips with room_gate=true requires warm keep_base (noul_pairm.*)");
        }
        let zv: Vec<Vec<f32>> = ex.texts_v.iter().map(|v| zscore_host(v, &ex.mu, &ex.sd)).collect();
        let mz: Vec<[f32; 8]> = ex
            .rows
            .iter()
            .map(|r| {
                let v = zscore_host(&r.m8, &ex.mmu, &ex.msd);
                let mut a = [0.0f32; 8];
                a.copy_from_slice(&v);
                a
            })
            .collect();
        let train_idx: Vec<usize> = (0..ex.rows.len()).filter(|&i| ex.rows[i].is_train).collect();
        if train_idx.is_empty() {
            bail!("noul-flips has zero train rows");
        }
        let hold_idx: Vec<usize> = (0..ex.rows.len()).filter(|&i| !ex.rows[i].is_train).collect();
        let frozen_z0 = if cfg.room_gate {
            let kb = ex.keep_base.as_ref().unwrap();
            Some(ex.rows.iter().map(|r| eval_base_host(kb, h, &zv[r.s_idx], &zv[r.a_idx])).collect())
        } else {
            None
        };

        let mut rng = ChaCha20Rng::seed_from_u64(seed.rem_euclid(1 << 62) as u64 * 971 + 61);
        let mut specs = Vec::new();
        if !cfg.room_gate {
            let bsh = noul_base_shapes(h);
            let b_init = match &ex.keep_base {
                Some(kb) => kb.clone(),
                None => {
                    let (w1, b1) = kaiming_linear_init(&mut rng, 3 * h, NOUL_HID);
                    vec![vec![1.0; 3 * h], vec![0.0; 3 * h], w1, b1, vec![0.0; NOUL_HID], vec![0.0; 1]]
                }
            };
            let has_kb = ex.keep_base.is_some();
            for i in 0..6 {
                specs.push(ParamSpec {
                    name: NOUL_BASE_NAMES[i].into(),
                    shape: bsh[i].clone(),
                    init: b_init[i].clone(),
                    claim_src: if has_kb { Some(NOUL_BASE_NAMES[i].into()) } else { None },
                });
            }
        }
        let xsh = noul_x_shapes(h);
        let x_init = match &ex.keep_x {
            Some(kx) => kx.clone(),
            None => {
                let (qpw, qpb) = kaiming_linear_init(&mut rng, h, NOUL_PROJ);
                let (spw, spb) = kaiming_linear_init(&mut rng, h, NOUL_PROJ);
                let (apw, apb) = kaiming_linear_init(&mut rng, h, NOUL_PROJ);
                let (j1w, j1b) = kaiming_linear_init(&mut rng, NOUL_J_IN, NOUL_J_HID);
                vec![
                    vec![0.0; h],
                    vec![0.0; 1],
                    qpw,
                    qpb,
                    spw,
                    spb,
                    apw,
                    apb,
                    vec![1.0; NOUL_J_IN],
                    vec![0.0; NOUL_J_IN],
                    j1w,
                    j1b,
                    vec![0.0; NOUL_J_HID], // j[3] zero-init
                    vec![0.0; 1],
                ]
            }
        };
        let has_kx = ex.keep_x.is_some();
        for i in 0..14 {
            specs.push(ParamSpec {
                name: NOUL_X_NAMES[i].into(),
                shape: xsh[i].clone(),
                init: x_init[i].clone(),
                claim_src: if has_kx { Some(NOUL_X_NAMES[i].into()) } else { None },
            });
        }
        if cfg.gate {
            let nsh = noul_neg_shapes(h);
            let n_init = match &ex.keep_neg {
                Some(kn) => kn.clone(),
                None => {
                    let (n1w, n1b) = kaiming_linear_init(&mut rng, 2 * h, NOUL_NEG_HID);
                    vec![
                        vec![1.0; 2 * h],
                        vec![0.0; 2 * h],
                        n1w,
                        n1b,
                        vec![0.0; NOUL_NEG_HID],
                        vec![-6.0; 1], // neg[3].bias = -6.0 (sigmoid ~ 0.0025 at birth)
                    ]
                }
            };
            let has_kn = ex.keep_neg.is_some();
            for i in 0..6 {
                specs.push(ParamSpec {
                    name: NOUL_NEG_NAMES[i].into(),
                    shape: nsh[i].clone(),
                    init: n_init[i].clone(),
                    claim_src: if has_kn { Some(NOUL_NEG_NAMES[i].into()) } else { None },
                });
            }
        }
        Ok(Self { ex, cfg, zv, mz, train_idx, hold_idx, specs, frozen_z0 })
    }

    fn x_offset(&self) -> usize {
        if self.cfg.room_gate { 0 } else { 6 }
    }

    /// Forward `(final_logit [B, 1], optional neg_logit [B, 1])` on the tape for `row_idxs`.
    pub fn forward_rows<D: Device + 'static>(
        &self,
        tape: &mut Tape<D>,
        params: &[Tensor],
        row_idxs: &[usize],
        tag: &str,
    ) -> Result<(Tensor, Option<Tensor>)> {
        let b = row_idxs.len();
        let (h, ql) = (self.ex.h, self.ex.q_len);
        let xoff = self.x_offset();
        let px = &params[xoff..xoff + 14];

        let mut sz_flat = Vec::with_capacity(b * h);
        let mut az_flat = Vec::with_capacity(b * h);
        let mut pair_flat = if !self.cfg.room_gate { Vec::with_capacity(b * 3 * h) } else { Vec::new() };
        let mut mz_flat = Vec::with_capacity(b * 8);
        let mut eq_flat = Vec::with_capacity(b * ql * h);
        let mut mq_flat = Vec::with_capacity(b * ql);
        let mut en_flat = if self.cfg.gate { Vec::with_capacity(b * ql * h) } else { Vec::new() };
        let mut mn_flat = if self.cfg.gate { Vec::with_capacity(b * ql) } else { Vec::new() };

        for &i in row_idxs {
            let r = &self.ex.rows[i];
            let s = &self.zv[r.s_idx];
            let a = &self.zv[r.a_idx];
            sz_flat.extend(s.iter().map(|&v| v as f64));
            az_flat.extend(a.iter().map(|&v| v as f64));
            if !self.cfg.room_gate {
                pair_flat.extend(a.iter().map(|&v| v as f64));
                pair_flat.extend((0..h).map(|j| (s[j] * a[j]) as f64));
                pair_flat.extend((0..h).map(|j| (s[j] - a[j]).abs() as f64));
            }
            mz_flat.extend(self.mz[i].iter().map(|&v| v as f64));
            eq_flat.extend(self.ex.q_embeds[r.q_idx].iter().map(|&v| v as f64));
            mq_flat.extend(self.ex.q_masks[r.q_idx].iter().map(|&m| if m { 0.0 } else { PAD_MASK }));
            if self.cfg.gate {
                en_flat.extend(self.ex.q_embeds[r.n_idx].iter().map(|&v| v as f64));
                mn_flat.extend(self.ex.q_masks[r.n_idx].iter().map(|&m| if m { 0.0 } else { PAD_MASK }));
            }
        }

        let z0 = if let Some(ref fz0) = self.frozen_z0 {
            let z0v: Vec<f64> = row_idxs.iter().map(|&i| fz0[i] as f64).collect();
            tape.input(&format!("nf.z0.{tag}"), &[b, 1], DType::F32, &z0v)?
        } else {
            let pt = tape.input(&format!("nf.pair.{tag}"), &[b, 3 * h], DType::F32, &pair_flat)?;
            mlp_ln(tape, &params[0..6], &pt)?
        };

        let eq = tape.input(&format!("nf.eq.{tag}"), &[b, ql, h], DType::F32, &eq_flat)?;
        let mq = tape.input(&format!("nf.mq.{tag}"), &[b, ql], DType::F32, &mq_flat)?;
        let qp = attn_pool_embed(tape, &eq, &mq, &px[0], &px[1])?;
        let szt = tape.input(&format!("nf.sz.{tag}"), &[b, h], DType::F32, &sz_flat)?;
        let azt = tape.input(&format!("nf.az.{tag}"), &[b, h], DType::F32, &az_flat)?;
        let mzt = tape.input(&format!("nf.mz.{tag}"), &[b, 8], DType::F32, &mz_flat)?;

        let qpr = linear(tape, &qp, &px[2], Some(&px[3]))?;
        let spr = linear(tape, &szt, &px[4], Some(&px[5]))?;
        let apr = linear(tape, &azt, &px[6], Some(&px[7]))?;
        let c1 = tape.op(Op::Concat, &[&mzt, &qpr])?;
        let c2 = tape.op(Op::Concat, &[&c1, &spr])?;
        let c3 = tape.op(Op::Concat, &[&c2, &apr])?;
        let j_in = tape.op(Op::Concat, &[&c3, &z0])?;
        let dj = mlp_ln(tape, &px[8..14], &j_in)?;
        let r_logit = tape.op(Op::Add, &[&z0, &dj])?;

        if !self.cfg.gate {
            return Ok((r_logit, None));
        }
        let pneg = &params[xoff + 14..xoff + 20];
        let en = tape.input(&format!("nf.en.{tag}"), &[b, ql, h], DType::F32, &en_flat)?;
        let mn = tape.input(&format!("nf.mn.{tag}"), &[b, ql], DType::F32, &mn_flat)?;
        let qn = attn_pool_embed(tape, &en, &mn, &px[0], &px[1])?;
        let n_in = tape.op(Op::Concat, &[&qn, &azt])?;
        let nl = mlp_ln(tape, pneg, &n_in)?;
        // z = r * (1 - 2 * sigmoid(nl))
        let sig = tape.op(Op::Sigmoid, &[&nl])?;
        let m2s = tape.op(Op::Scale(-2.0), &[&sig])?;
        let ones = tape.input(&format!("nf.one.{tag}"), &[b, 1], DType::F32, &vec![1.0; b])?;
        let gate = tape.op(Op::Add, &[&ones, &m2s])?;
        let z = tape.op(Op::Mul, &[&r_logit, &gate])?;
        Ok((z, Some(nl)))
    }

    pub fn forward_bank<D: Device + 'static>(
        &self,
        tape: &mut Tape<D>,
        params: &[Tensor],
        bank_idxs: &[usize],
        tag: &str,
    ) -> Result<Tensor> {
        let b = bank_idxs.len();
        let (h, ql) = (self.ex.h, self.ex.q_len);
        let xoff = self.x_offset();
        let px = &params[xoff..xoff + 14];
        let pneg = &params[xoff + 14..xoff + 20];
        let mut eq_flat = Vec::with_capacity(b * ql * h);
        let mut mq_flat = Vec::with_capacity(b * ql);
        let mut az_flat = Vec::with_capacity(b * h);
        for &bi in bank_idxs {
            let br = &self.ex.bank[bi];
            eq_flat.extend(self.ex.q_embeds[br.q_idx].iter().map(|&v| v as f64));
            mq_flat.extend(self.ex.q_masks[br.q_idx].iter().map(|&m| if m { 0.0 } else { PAD_MASK }));
            az_flat.extend(self.zv[br.a_idx].iter().map(|&v| v as f64));
        }
        let eq = tape.input(&format!("nf.bq.{tag}"), &[b, ql, h], DType::F32, &eq_flat)?;
        let mq = tape.input(&format!("nf.bm.{tag}"), &[b, ql], DType::F32, &mq_flat)?;
        let qn = attn_pool_embed(tape, &eq, &mq, &px[0], &px[1])?;
        let az = tape.input(&format!("nf.ba.{tag}"), &[b, h], DType::F32, &az_flat)?;
        let n_in = tape.op(Op::Concat, &[&qn, &az])?;
        mlp_ln(tape, pneg, &n_in)
    }

    fn eval_hold_raw<D: Device + 'static>(&self, tape: &mut Tape<D>, params: &[Tensor]) -> Result<(Vec<f64>, Option<Vec<f64>>)> {
        let (zt, nlt) = self.forward_rows(tape, params, &self.hold_idx, "ev")?;
        let zv = tape.read(&zt)?;
        let nlv = match nlt {
            Some(ref t) => Some(tape.read(t)?),
            None => None,
        };
        tape.end_step()?;
        if let Some(vk) = as_vk(&mut tape.dev) {
            vk.settle()?;
        }
        Ok((zv, nlv))
    }
}

impl NanoLeg for NoulFlipsLeg {
    fn leg_name(&self) -> &'static str {
        "noul-flips"
    }

    fn schema(&self) -> &'static str {
        "nano.noul_flips.rust-sit.v1"
    }

    fn param_specs(&self) -> Vec<ParamSpec> {
        self.specs.clone()
    }

    fn n_train(&self) -> usize {
        self.train_idx.len()
    }

    fn step_batch<D: Device + 'static>(
        &mut self,
        tape: &mut Tape<D>,
        params: &[Tensor],
        stepper: &Stepper,
        batch: &[usize],
        rng: &mut ChaCha20Rng,
    ) -> Result<f64> {
        let rows: Vec<usize> = batch.iter().map(|&bi| self.train_idx[bi]).collect();
        let y_s: Vec<f64> = rows
            .iter()
            .map(|&i| self.ex.rows[i].y * (1.0 - self.cfg.smooth) + 0.5 * self.cfg.smooth)
            .collect();
        let ws: Vec<f64> = rows.iter().map(|&i| self.ex.rows[i].weight).collect();
        let (z, nl) = self.forward_rows(tape, params, &rows, "tr")?;
        let mut loss = bce_with_logits(tape, &z, &y_s, Some(&ws), 1.0, Reduce::Mean)?;

        if let Some(nl_t) = nl {
            if self.cfg.neg_w > 0.0 {
                let neg_y: Vec<f64> = rows.iter().map(|&i| self.ex.rows[i].neg).collect();
                let lneg = bce_with_logits(tape, &nl_t, &neg_y, None, 1.0, Reduce::Mean)?;
                let sln = tape.op(Op::Scale(self.cfg.neg_w), &[&lneg])?;
                loss = tape.op(Op::Add, &[&loss, &sln])?;
                if !self.ex.bank.is_empty() {
                    let bn = self.ex.bank.len().min(rows.len());
                    let b_idx: Vec<usize> = (0..bn).map(|_| (rng.next_u64() as usize) % self.ex.bank.len()).collect();
                    let by: Vec<f64> = b_idx.iter().map(|&i| self.ex.bank[i].y).collect();
                    let bl = self.forward_bank(tape, params, &b_idx, "tr")?;
                    let lb = bce_with_logits(tape, &bl, &by, None, 1.0, Reduce::Mean)?;
                    let slb = tape.op(Op::Scale(self.cfg.neg_w), &[&lb])?;
                    loss = tape.op(Op::Add, &[&loss, &slb])?;
                }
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
        if self.hold_idx.is_empty() {
            return Ok(EvalReport { score: vec![0.0], halt_why: Vec::new(), metrics: json!({}) });
        }
        let (zh, nlh) = self.eval_hold_raw(tape, params)?;
        let mut by_dom: BTreeMap<usize, (f64, usize)> = BTreeMap::new();
        let mut hard = Vec::with_capacity(zh.len());
        let mut p_of: BTreeMap<&str, f64> = BTreeMap::new();
        for (k, &i) in self.hold_idx.iter().enumerate() {
            let r = &self.ex.rows[i];
            let h_y = if r.y >= 0.5 { 1.0 } else { 0.0 };
            hard.push(r.y >= 0.5);
            let e = by_dom.entry(r.dom).or_default();
            e.0 += host_bce_with_logits(zh[k], h_y) * r.weight;
            e.1 += 1;
            let p = 1.0 / (1.0 + (-zh[k]).exp());
            if !r.id.is_empty() {
                p_of.insert(r.id.as_str(), p);
            }
        }
        let dom_means: Vec<f64> = by_dom.values().map(|&(s, n)| s / n.max(1) as f64).collect();
        let hl = if self.cfg.stop_minimax {
            dom_means.iter().cloned().fold(f64::NEG_INFINITY, f64::max)
        } else {
            dom_means.iter().sum::<f64>() / dom_means.len().max(1) as f64
        };
        let mut flips = 0usize;
        let mut n_flips = 0usize;
        let mut swap_sum = 0.0f64;
        let mut n_swaps = 0usize;
        for &i in &self.hold_idx {
            let r = &self.ex.rows[i];
            if !r.twin.is_empty() {
                if let (Some(&pb), Some(&pt)) = (p_of.get(r.of.as_str()), p_of.get(r.id.as_str())) {
                    if r.twin == "neg" {
                        n_flips += 1;
                        if (pb - 0.5) * (pt - 0.5) < 0.0 {
                            flips += 1;
                        }
                    } else if r.twin == "swap" {
                        n_swaps += 1;
                        swap_sum += (pb - pt).abs();
                    }
                }
            }
        }
        let neg_flip = if n_flips > 0 { flips as f64 / n_flips as f64 } else { f64::NAN };
        let swap_d = if n_swaps > 0 { swap_sum / n_swaps as f64 } else { f64::NAN };
        let gate_acc = nlh.as_ref().map(|nl| {
            let ok = nl
                .iter()
                .zip(&self.hold_idx)
                .filter(|(&v, &i)| (v >= 0.0) == (self.ex.rows[i].neg >= 0.5))
                .count();
            ok as f64 / nl.len().max(1) as f64
        });
        Ok(EvalReport {
            score: vec![-hl],
            halt_why: Vec::new(),
            metrics: json!({
                "heldout_bce": hl,
                "heldout_auc": auc(&zh, &hard),
                "heldout_neg_flip": neg_flip,
                "heldout_swap_d": swap_d,
                "heldout_gate_acc": gate_acc,
            }),
        })
    }

    fn finalize<D: Device + 'static>(
        &mut self,
        tape: &mut Tape<D>,
        params: &[Tensor],
    ) -> Result<(Vec<(String, Vec<usize>, Vec<f32>)>, Value)> {
        let temp = if self.cfg.calibrate && self.hold_idx.len() >= 4 {
            let (zh, _) = self.eval_hold_raw(tape, params)?;
            let yh: Vec<f64> = self.hold_idx.iter().map(|&i| if self.ex.rows[i].y >= 0.5 { 1.0 } else { 0.0 }).collect();
            let wh: Vec<f64> = self.hold_idx.iter().map(|&i| self.ex.rows[i].weight).collect();
            fit_temp_bce_bounded(&zh, &yh, Some(&wh), 0.25, 20.0)? as f32
        } else {
            self.ex.keep_temp
        };
        let entries = vec![
            ("noul_pairm_mu".into(), vec![self.ex.h], self.ex.mu.clone()),
            ("noul_pairm_sd".into(), vec![self.ex.h], self.ex.sd.clone()),
            ("noul_pairm_mmu".into(), vec![8], self.ex.mmu.to_vec()),
            ("noul_pairm_msd".into(), vec![8], self.ex.msd.to_vec()),
            ("noul_pairm_temp".into(), vec![1], vec![temp]),
            ("noul_pairm_v2".into(), vec![1], vec![1.0]),
            ("noul_pairm_gate".into(), vec![1], vec![if self.cfg.gate { 1.0 } else { 0.0 }]),
            ("noul_pairm_roomgate".into(), vec![1], vec![if self.cfg.room_gate { 1.0 } else { 0.0 }]),
        ];
        let extra = json!({
            "h": self.ex.h, "temp": temp, "gate": self.cfg.gate, "room_gate": self.cfg.room_gate,
            "neg_w": self.cfg.neg_w, "smooth": self.cfg.smooth, "stop_minimax": self.cfg.stop_minimax,
        });
        Ok((entries, extra))
    }
}

// ───────────────────────────── NoulWell (`noul_well` | `noul_w5p` | `ns_head2`) ─────────────────────────────

#[derive(Clone, Debug)]
pub struct NoulWellExport {
    /// `"noul_well"` | `"noul_w5p"` | `"ns_head2"`.
    pub head_name: String,
    pub d_in: usize, // 5*h + 8
    pub x_train: Vec<Vec<f32>>,
    pub base_train: Vec<f32>,
    pub y_train: Vec<f32>,
    pub is_anchor_train: Vec<bool>,
    pub x_dev: Vec<Vec<f32>>,
    pub base_dev: Vec<f32>,
    pub y_dev: Vec<f32>,
    pub keep: Option<[Vec<f32>; 6]>,
}

const WELL_SUFFIXES: [&str; 6] = ["0.weight", "0.bias", "1.weight", "1.bias", "3.weight", "3.bias"];

pub fn noul_well_shapes(d_in: usize) -> [Vec<usize>; 6] {
    [vec![d_in], vec![d_in], vec![NOUL_HID, d_in], vec![NOUL_HID], vec![1, NOUL_HID], vec![1]]
}

impl NoulWellExport {
    pub fn read(dir: &Path) -> Result<Self> {
        let meta: Value = serde_json::from_str(&std::fs::read_to_string(dir.join("export.json")).context("export.json")?)?;
        let t = tensors::read(&dir.join("export.safetensors"))?;
        let head_name = meta.get("head").and_then(|v| v.as_str()).unwrap_or("noul_well").to_string();
        if !matches!(head_name.as_str(), "noul_well" | "noul_w5p" | "ns_head2") {
            bail!("noul_well export head {head_name:?} not in noul_well|noul_w5p|ns_head2");
        }
        let (x_train, d_in) = read_mat_f32(&t, "X_train")?;
        let n_tr = x_train.len();
        if n_tr == 0 || d_in == 0 {
            bail!("X_train must be non-empty");
        }
        let base_train = read_vec_f32(&t, "base_train")?;
        let y_train = read_vec_f32(&t, "y_train")?;
        if base_train.len() != n_tr || y_train.len() != n_tr {
            bail!("noul_well train len mismatch");
        }
        if y_train.iter().any(|v| !v.is_finite() || *v < 0.0 || *v > 1.0) {
            bail!("y_train must be finite in [0, 1]");
        }
        let is_anchor_train = if t.contains_key("is_anchor_train") {
            let a = read_vec_f32(&t, "is_anchor_train")?;
            if a.len() != n_tr {
                bail!("is_anchor_train len {} != {n_tr}", a.len());
            }
            a.into_iter().map(|v| v >= 0.5).collect()
        } else {
            vec![false; n_tr]
        };
        let (x_dev, d_dev) = read_mat_f32(&t, "X_dev")?;
        if d_dev != d_in {
            bail!("X_dev dim {d_dev} != {d_in}");
        }
        let base_dev = read_vec_f32(&t, "base_dev")?;
        let y_dev = read_vec_f32(&t, "y_dev")?;
        if base_dev.len() != x_dev.len() || y_dev.len() != x_dev.len() {
            bail!("noul_well dev len mismatch");
        }
        if y_dev.iter().any(|v| !v.is_finite() || *v < 0.0 || *v > 1.0) {
            bail!("y_dev must be finite in [0, 1]");
        }
        let sh = noul_well_shapes(d_in);
        let keep = if t.contains_key("keep.0.weight") {
            Some([
                read_shaped_f32(&t, "keep.0.weight", &sh[0])?,
                read_shaped_f32(&t, "keep.0.bias", &sh[1])?,
                read_shaped_f32(&t, "keep.1.weight", &sh[2])?,
                read_shaped_f32(&t, "keep.1.bias", &sh[3])?,
                read_shaped_f32(&t, "keep.3.weight", &sh[4])?,
                read_shaped_f32(&t, "keep.3.bias", &sh[5])?,
            ])
        } else {
            None
        };
        Ok(Self { head_name, d_in, x_train, base_train, y_train, is_anchor_train, x_dev, base_dev, y_dev, keep })
    }
}

#[derive(Clone, Debug)]
pub struct NoulWellCfg {
    pub smooth: f64,
    pub l2_keep: f64,
    pub l2_anchor: f64,
}

impl Default for NoulWellCfg {
    fn default() -> Self {
        Self { smooth: 0.1, l2_keep: 0.0, l2_anchor: 0.0 }
    }
}

pub struct NoulWellLeg {
    ex: NoulWellExport,
    cfg: NoulWellCfg,
    init_params: [Vec<f32>; 6],
    first_sit: bool,
}

impl NoulWellLeg {
    pub fn new(ex: NoulWellExport, cfg: NoulWellCfg, seed: i64) -> Result<Self> {
        if ex.x_train.is_empty() {
            bail!("noul-well has zero train rows");
        }
        if !cfg.smooth.is_finite() || !(0.0..1.0).contains(&cfg.smooth) {
            bail!("noul-well smooth {} must be finite in [0, 1)", cfg.smooth);
        }
        if !cfg.l2_keep.is_finite() || cfg.l2_keep < 0.0 {
            bail!("noul-well l2_keep {} must be finite and >= 0", cfg.l2_keep);
        }
        if !cfg.l2_anchor.is_finite() || cfg.l2_anchor < 0.0 {
            bail!("noul-well l2_anchor {} must be finite and >= 0", cfg.l2_anchor);
        }
        let first_sit = ex.keep.is_none();
        let init_params = match &ex.keep {
            Some(kw) => kw.clone(),
            None => {
                let mut rng = ChaCha20Rng::seed_from_u64(seed.rem_euclid(1 << 62) as u64 * 967 + 71);
                let (w1, b1) = kaiming_linear_init(&mut rng, ex.d_in, NOUL_HID);
                [vec![1.0; ex.d_in], vec![0.0; ex.d_in], w1, b1, vec![0.0; NOUL_HID], vec![0.0; 1]]
            }
        };
        Ok(Self { ex, cfg, init_params, first_sit })
    }
}

impl NanoLeg for NoulWellLeg {
    fn leg_name(&self) -> &'static str {
        "noul-well"
    }

    fn schema(&self) -> &'static str {
        "nano.noul_well.rust-sit.v1"
    }

    fn param_specs(&self) -> Vec<ParamSpec> {
        let sh = noul_well_shapes(self.ex.d_in);
        (0..6)
            .map(|i| {
                let name = format!("{}.{}", self.ex.head_name, WELL_SUFFIXES[i]);
                ParamSpec {
                    claim_src: if self.first_sit { None } else { Some(name.clone()) },
                    name,
                    shape: sh[i].clone(),
                    init: self.init_params[i].clone(),
                }
            })
            .collect()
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
        _rng: &mut ChaCha20Rng,
    ) -> Result<f64> {
        let b = batch.len();
        let d = self.ex.d_in;
        let mut x = Vec::with_capacity(b * d);
        let mut base = Vec::with_capacity(b);
        let mut taught_pos = Vec::new();
        let mut anchor_pos = Vec::new();
        let mut y_taught = Vec::new();
        for (pos, &i) in batch.iter().enumerate() {
            x.extend(self.ex.x_train[i].iter().map(|&v| v as f64));
            base.push(self.ex.base_train[i] as f64);
            if self.ex.is_anchor_train[i] {
                anchor_pos.push(pos as u32);
            } else {
                taught_pos.push(pos as u32);
                let ys = self.ex.y_train[i] as f64 * (1.0 - self.cfg.smooth) + 0.5 * self.cfg.smooth;
                y_taught.push(ys);
            }
        }
        let xt = tape.input("nw.x", &[b, d], DType::F32, &x)?;
        let r = mlp_ln(tape, params, &xt)?;
        let bt = tape.input("nw.base", &[b, 1], DType::F32, &base)?;
        let z = tape.op(Op::Add, &[&bt, &r])?;

        let mut loss: Option<Tensor> = None;
        if !taught_pos.is_empty() {
            let zt = tape.op(Op::GetRows { ids: Rc::from(taught_pos) }, &[&z])?;
            let bce = bce_with_logits(tape, &zt, &y_taught, None, 1.0, Reduce::Mean)?;
            loss = Some(bce);
        }
        if self.cfg.l2_keep > 0.0 {
            let l2 = l2_mean(tape, &r)?;
            let sl2 = tape.op(Op::Scale(self.cfg.l2_keep), &[&l2])?;
            loss = Some(match loss {
                None => sl2,
                Some(a) => tape.op(Op::Add, &[&a, &sl2])?,
            });
        }
        if self.cfg.l2_anchor > 0.0 && !anchor_pos.is_empty() {
            let ra = tape.op(Op::GetRows { ids: Rc::from(anchor_pos) }, &[&r])?;
            let la = l2_mean(tape, &ra)?;
            let sla = tape.op(Op::Scale(self.cfg.l2_anchor), &[&la])?;
            loss = Some(match loss {
                None => sla,
                Some(a) => tape.op(Op::Add, &[&a, &sla])?,
            });
        }
        let loss = match loss {
            Some(l) => l,
            None => tape.input("nw.zero", &[1], DType::F32, &[0.0])?,
        };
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
        let b = self.ex.x_dev.len();
        if b == 0 {
            return Ok(EvalReport { score: vec![0.0], halt_why: Vec::new(), metrics: json!({}) });
        }
        let x: Vec<f64> = self.ex.x_dev.iter().flat_map(|r| r.iter().map(|&v| v as f64)).collect();
        let xt = tape.input("nw.xdev", &[b, self.ex.d_in], DType::F32, &x)?;
        let rt = mlp_ln(tape, params, &xt)?;
        let rv = tape.read(&rt)?;
        tape.end_step()?;
        if let Some(vk) = as_vk(&mut tape.dev) {
            vk.settle()?;
        }
        let mut bce_sum = 0.0f64;
        let mut zs = Vec::with_capacity(b);
        let mut zk = Vec::with_capacity(b);
        let mut hard = Vec::with_capacity(b);
        for i in 0..b {
            let z = self.ex.base_dev[i] as f64 + rv[i];
            let ys = self.ex.y_dev[i] as f64 * (1.0 - self.cfg.smooth) + 0.5 * self.cfg.smooth;
            bce_sum += host_bce_with_logits(z, ys);
            zs.push(z);
            zk.push(self.ex.base_dev[i] as f64);
            hard.push(self.ex.y_dev[i] >= 0.5);
        }
        let dl = bce_sum / b as f64;
        Ok(EvalReport {
            score: vec![-dl],
            halt_why: Vec::new(),
            metrics: json!({ "dev_bce": dl, "dev_auc": auc(&zs, &hard), "keep_auc": auc(&zk, &hard) }),
        })
    }

    fn finalize<D: Device + 'static>(
        &mut self,
        _tape: &mut Tape<D>,
        _params: &[Tensor],
    ) -> Result<(Vec<(String, Vec<usize>, Vec<f32>)>, Value)> {
        let entries = vec![(format!("{}_on", self.ex.head_name), vec![1], vec![1.0])];
        let extra = json!({
            "head": self.ex.head_name, "d_in": self.ex.d_in, "smooth": self.cfg.smooth,
            "l2_keep": self.cfg.l2_keep, "l2_anchor": self.cfg.l2_anchor, "first_sit": self.first_sit,
        });
        Ok((entries, extra))
    }
}
