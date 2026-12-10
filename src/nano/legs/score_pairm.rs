//! `score_pairm` leg (the Python reference).
//!
//! Ladder-reading score organ over cached frozen-body mean-pooled features:
//!   `ctx  = LN(5h)->Lin(5h,256)->GELU->Lin(256,128)` on `[hd, tl, a, hd*tl, |hd-tl|]`
//!        `+ Lin(4,64)->GELU->Lin(64,128)` on standardized match scalars `mz`
//!   `rung = LN(3h)->Lin(3h,256)->GELU->Lin(256,128)` (zero-init last) on `[g, g-gbar, a*g]`
//!   `z[b, r] = (<ctx[b], rung[b, r]> / sqrt(128)) / lock_t`
//!
//! Loss: masked variable-length ladder label-smoothed CE (`bloss`) + optional Spearman rank term
//! (`spearman_w * (MSE(e, y_norm) + PairwiseBCE(e_i - e_j))` on expected normalized rung `e`).
//! Supports magnitude-mask sit mask (`Plain | KeepUnlessNew`) + `ProtectSpace` + held-out temperature calibration (`0.25..20.0`).

use std::path::Path;
use std::rc::Rc;

use anyhow::{bail, Context, Result};
use rand_chacha::rand_core::SeedableRng;
use rand_chacha::ChaCha20Rng;
use serde_json::{json, Value};

use super::{parse_class_labels, read_mat_f32, read_protect_spaces, read_shaped_f32};
use crate::core::{DType, Device, Op, Tape, Tensor};
use crate::nano::attr::as_vk;
use crate::nano::blocks::{kaiming_linear_init, mlp_ln, mlp_plain, zscore_host, PAD_MASK};
use crate::nano::losses::{
    ce_logits_masked, fit_temp_ce_masked, host_log_softmax, mse, pairwise_rank_bce, Reduce,
};
use crate::nano::runner::{grouped_train_batches, EvalReport, NanoLeg, ParamSpec, SitCfg};
use crate::nano::stepper::{ProtectSpace, Stepper};
use crate::nano::tensors;

pub const SP_CTX_HID: usize = 256;
pub const SP_EMB: usize = 128;
pub const SP_MATCH_IN: usize = 4;
pub const SP_MATCH_HID: usize = 64;

pub const SP_NAMES: [&str; 16] = [
    "score_pairm.ctx.0.weight",
    "score_pairm.ctx.0.bias",
    "score_pairm.ctx.1.weight",
    "score_pairm.ctx.1.bias",
    "score_pairm.ctx.3.weight",
    "score_pairm.ctx.3.bias",
    "score_pairm.rung.0.weight",
    "score_pairm.rung.0.bias",
    "score_pairm.rung.1.weight",
    "score_pairm.rung.1.bias",
    "score_pairm.rung.3.weight",
    "score_pairm.rung.3.bias",
    "score_pairm.match.0.weight",
    "score_pairm.match.0.bias",
    "score_pairm.match.2.weight",
    "score_pairm.match.2.bias",
];

pub fn sp_shapes(h: usize) -> [Vec<usize>; 16] {
    [
        vec![5 * h],
        vec![5 * h],
        vec![SP_CTX_HID, 5 * h],
        vec![SP_CTX_HID],
        vec![SP_EMB, SP_CTX_HID],
        vec![SP_EMB],
        vec![3 * h],
        vec![3 * h],
        vec![SP_CTX_HID, 3 * h],
        vec![SP_CTX_HID],
        vec![SP_EMB, SP_CTX_HID],
        vec![SP_EMB],
        vec![SP_MATCH_HID, SP_MATCH_IN],
        vec![SP_MATCH_HID],
        vec![SP_EMB, SP_MATCH_HID],
        vec![SP_EMB],
    ]
}

/// One packed ladder sample (pre-built from cached frozen body vectors `V` and match scalars `MT`).
#[derive(Clone, Debug)]
pub struct ScoreSample {
    /// Text index of head-line, tail/rest, and ask in `Export::texts_v`.
    pub hd: usize,
    pub tl: usize,
    pub ask: usize,
    /// Gloss indices in `Export::texts_v` (length `<= nmax`, at least 1).
    pub glosses: Vec<usize>,
    /// Target rung index in `0..glosses.len()`.
    pub y: usize,
    /// 4 raw match scalars (standardized with `mmu/msd`).
    pub mt: [f32; 4],
    /// Per-sample loss weight.
    pub weight: f64,
    /// Optional group/ask id (for within-ask Spearman pairwise ranking).
    pub group: String,
    /// True = train, false = held-out.
    pub is_train: bool,
}

#[derive(Clone, Debug)]
pub struct ScorePairmExport {
    pub h: usize,
    pub nmax: usize,
    pub texts_v: Vec<Vec<f32>>,
    pub mu: Vec<f32>,
    pub sd: Vec<f32>,
    pub mmu: [f32; 4],
    pub msd: [f32; 4],
    pub samples: Vec<ScoreSample>,
    /// Present on a later sit: 16 tensors matching `SP_NAMES`.
    pub keep: Option<Vec<Vec<f32>>>,
    pub keep_temp: f32,
    pub protect: Vec<ProtectSpace>,
}

impl ScorePairmExport {
    pub fn read(dir: &Path) -> Result<Self> {
        let meta: Value = serde_json::from_str(&std::fs::read_to_string(dir.join("export.json")).context("export.json")?)?;
        let t = tensors::read(&dir.join("export.safetensors"))?;
        let (texts_v, h) = read_mat_f32(&t, "V")?;
        if texts_v.is_empty() || h == 0 {
            bail!("V must be non-empty, got [{}, {h}]", texts_v.len());
        }
        let mu = read_shaped_f32(&t, "score_pairm_mu", &[h])?;
        let sd = read_shaped_f32(&t, "score_pairm_sd", &[h])?;
        let mmu_v = read_shaped_f32(&t, "score_pairm_mmu", &[4])?;
        let msd_v = read_shaped_f32(&t, "score_pairm_msd", &[4])?;
        let mmu = [mmu_v[0], mmu_v[1], mmu_v[2], mmu_v[3]];
        let msd = [msd_v[0], msd_v[1], msd_v[2], msd_v[3]];
        let (mt_all, mt_c) = read_mat_f32(&t, "MT")?;
        if mt_c != 4 {
            bail!("MT cols {mt_c} != 4");
        }
        let rows = meta["samples"].as_array().context("meta.samples")?;
        if rows.len() != mt_all.len() || rows.is_empty() {
            bail!("samples len {} != MT len {} (or empty)", rows.len(), mt_all.len());
        }
        let mut samples = Vec::with_capacity(rows.len());
        let mut nmax = 0usize;
        for (idx, r) in rows.iter().enumerate() {
            let hd = r["hd"].as_u64().context("sample.hd")? as usize;
            let tl = r["tl"].as_u64().context("sample.tl")? as usize;
            let ask = r["ask"].as_u64().context("sample.ask")? as usize;
            if hd >= texts_v.len() || tl >= texts_v.len() || ask >= texts_v.len() {
                bail!("sample[{idx}] text idx out of bounds (V len {})", texts_v.len());
            }
            let gl_arr = r["glosses"].as_array().context("sample.glosses")?;
            if gl_arr.is_empty() {
                bail!("sample[{idx}] has empty glosses");
            }
            let mut glosses = Vec::with_capacity(gl_arr.len());
            for g in gl_arr {
                let gi = g.as_u64().context("gloss idx")? as usize;
                if gi >= texts_v.len() {
                    bail!("sample[{idx}] gloss idx {gi} >= V len {}", texts_v.len());
                }
                glosses.push(gi);
            }
            nmax = nmax.max(glosses.len());
            let y_raw = r["y"].as_f64().context("sample.y")? as f32;
            let y = parse_class_labels(&[y_raw], glosses.len(), &format!("sample[{idx}].y"))?[0];
            let weight = r.get("weight").and_then(|v| v.as_f64()).unwrap_or(1.0);
            if !weight.is_finite() || weight < 0.0 {
                bail!("sample[{idx}].weight {weight} invalid");
            }
            let is_train = r["split"].as_str().unwrap_or("train") == "train";
            let group = r.get("group").and_then(|v| v.as_str()).unwrap_or("").to_string();
            let mt = [mt_all[idx][0], mt_all[idx][1], mt_all[idx][2], mt_all[idx][3]];
            samples.push(ScoreSample { hd, tl, ask, glosses, y, mt, weight, group, is_train });
        }
        let sh = sp_shapes(h);
        let keep = if t.contains_key("keep.ctx.0.weight") || t.contains_key(SP_NAMES[0]) {
            let mut kw = Vec::with_capacity(16);
            for (i, full) in SP_NAMES.iter().enumerate() {
                let short = format!("keep.{}", full.strip_prefix("score_pairm.").unwrap());
                let key = if t.contains_key(&short) { short.as_str() } else { *full };
                kw.push(read_shaped_f32(&t, key, &sh[i])?);
            }
            Some(kw)
        } else {
            None
        };
        let keep_temp_f64 = meta.get("keep_temp").and_then(|v| v.as_f64()).unwrap_or(1.0);
        if !keep_temp_f64.is_finite() || keep_temp_f64 <= 0.0 {
            bail!("score_pairm keep_temp {keep_temp_f64} must be finite and > 0");
        }
        let keep_temp = keep_temp_f64 as f32;
        if !samples.iter().any(|s| s.is_train) {
            bail!("score_pairm export has zero train samples");
        }
        let protect = if let Some(ref kw) = keep {
            read_protect_spaces(
                &t,
                kw,
                &[
                    (&["ctx.1"], 2, Some(3), SP_CTX_HID, 5 * h),
                    (&["ctx.3"], 4, Some(5), SP_EMB, SP_CTX_HID),
                    (&["rung.1"], 8, Some(9), SP_CTX_HID, 3 * h),
                    (&["rung.3"], 10, Some(11), SP_EMB, SP_CTX_HID),
                    (&["match.0"], 12, Some(13), SP_MATCH_HID, SP_MATCH_IN),
                    (&["match.2"], 14, Some(15), SP_EMB, SP_MATCH_HID),
                ],
            )?
        } else {
            Vec::new()
        };
        Ok(Self { h, nmax, texts_v, mu, sd, mmu, msd, samples, keep, keep_temp, protect })
    }
}

#[derive(Clone, Debug)]
pub struct ScorePairmCfg {
    pub smooth: f64,
    /// Optional serve temperature lock during training (`NANO_SCORE_TEMP_LOCK`, 1.0 = unlocked).
    pub lock_t: f64,
    /// Optional Spearman expected-rung ranking weight (MSE + pairwise BCE; 0.0 = pure the Python reference).
    pub spearman_w: f64,
    pub rank_tau: f64,
    pub calibrate: bool,
}

impl Default for ScorePairmCfg {
    fn default() -> Self {
        Self { smooth: 0.1, lock_t: 1.0, spearman_w: 0.0, rank_tau: 0.5, calibrate: true }
    }
}

struct PrecomputedSample {
    ctx_x: Vec<f32>,
    mz: [f32; 4],
    rung_x: Vec<f32>, // [nmax * 3h]
    mask: Vec<bool>,  // [nmax]
    n_valid: usize,
    y: usize,
    weight: f64,
}

pub struct ScorePairmLeg {
    ex: ScorePairmExport,
    cfg: ScorePairmCfg,
    pre: Vec<PrecomputedSample>,
    train_idx: Vec<usize>,
    hold_idx: Vec<usize>,
    init_params: Vec<Vec<f32>>,
    first_sit: bool,
}

impl ScorePairmLeg {
    pub fn new(ex: ScorePairmExport, cfg: ScorePairmCfg, seed: i64) -> Result<Self> {
        if !cfg.smooth.is_finite() || !(0.0..1.0).contains(&cfg.smooth) {
            bail!("score_pairm smooth {} must be finite in [0, 1)", cfg.smooth);
        }
        if !cfg.lock_t.is_finite() || cfg.lock_t <= 0.0 {
            bail!("score_pairm lock_t {} must be finite and > 0", cfg.lock_t);
        }
        if !cfg.spearman_w.is_finite() || cfg.spearman_w < 0.0 {
            bail!("score_pairm spearman_w {} must be finite and >= 0", cfg.spearman_w);
        }
        if !cfg.rank_tau.is_finite() || cfg.rank_tau <= 0.0 {
            bail!("score_pairm rank_tau {} must be finite and > 0", cfg.rank_tau);
        }
        if !ex.keep_temp.is_finite() || ex.keep_temp <= 0.0 {
            bail!("score_pairm keep_temp {} must be finite and > 0", ex.keep_temp);
        }
        let h = ex.h;
        let nmax = ex.nmax;
        let zv: Vec<Vec<f32>> = ex.texts_v.iter().map(|v| zscore_host(v, &ex.mu, &ex.sd)).collect();
        let mut pre = Vec::with_capacity(ex.samples.len());
        let mut train_idx = Vec::new();
        let mut hold_idx = Vec::new();
        for (i, s) in ex.samples.iter().enumerate() {
            if s.is_train {
                train_idx.push(i);
            } else {
                hold_idx.push(i);
            }
            let hd = &zv[s.hd];
            let tl = &zv[s.tl];
            let a = &zv[s.ask];
            let mut ctx_x = Vec::with_capacity(5 * h);
            ctx_x.extend_from_slice(hd);
            ctx_x.extend_from_slice(tl);
            ctx_x.extend_from_slice(a);
            ctx_x.extend((0..h).map(|j| hd[j] * tl[j]));
            ctx_x.extend((0..h).map(|j| (hd[j] - tl[j]).abs()));
            let mz_v = zscore_host(&s.mt, &ex.mmu, &ex.msd);
            let mz = [mz_v[0], mz_v[1], mz_v[2], mz_v[3]];

            // Mean of raw V[glosses] z-scored equals mean of zv[glosses] (affine invariance of mean)
            let nv = s.glosses.len();
            let mut gbar = vec![0.0f32; h];
            for &gi in &s.glosses {
                for j in 0..h {
                    gbar[j] += zv[gi][j];
                }
            }
            for j in 0..h {
                gbar[j] /= nv as f32;
            }
            let mut rung_x = vec![0.0f32; nmax * 3 * h];
            let mut mask = vec![false; nmax];
            for (r, &gi) in s.glosses.iter().enumerate() {
                mask[r] = true;
                let g = &zv[gi];
                let off = r * 3 * h;
                rung_x[off..off + h].copy_from_slice(g);
                for j in 0..h {
                    rung_x[off + h + j] = g[j] - gbar[j];
                    rung_x[off + 2 * h + j] = a[j] * g[j];
                }
            }
            pre.push(PrecomputedSample { ctx_x, mz, rung_x, mask, n_valid: nv, y: s.y, weight: s.weight });
        }
        if train_idx.is_empty() {
            bail!("score_pairm has zero train samples");
        }

        let first_sit = ex.keep.is_none();
        let init_params = match &ex.keep {
            Some(kw) => kw.clone(),
            None => {
                let mut rng = ChaCha20Rng::seed_from_u64(seed.rem_euclid(1 << 62) as u64 * 977 + 53);
                let (c1w, c1b) = kaiming_linear_init(&mut rng, 5 * h, SP_CTX_HID);
                let (c3w, c3b) = kaiming_linear_init(&mut rng, SP_CTX_HID, SP_EMB);
                let (r1w, r1b) = kaiming_linear_init(&mut rng, 3 * h, SP_CTX_HID);
                let (m0w, m0b) = kaiming_linear_init(&mut rng, SP_MATCH_IN, SP_MATCH_HID);
                let (m2w, m2b) = kaiming_linear_init(&mut rng, SP_MATCH_HID, SP_EMB);
                vec![
                    vec![1.0; 5 * h],
                    vec![0.0; 5 * h],
                    c1w,
                    c1b,
                    c3w,
                    c3b,
                    vec![1.0; 3 * h],
                    vec![0.0; 3 * h],
                    r1w,
                    r1b,
                    vec![0.0; SP_EMB * SP_CTX_HID], // rung[3] zero-init
                    vec![0.0; SP_EMB],
                    m0w,
                    m0b,
                    m2w,
                    m2b,
                ]
            }
        };
        Ok(Self { ex, cfg, pre, train_idx, hold_idx, init_params, first_sit })
    }

    /// Forward raw score logits `[B, nmax]` on the tape (before padding mask).
    pub fn forward_tape<D: Device + 'static>(
        tape: &mut Tape<D>,
        params: &[Tensor],
        ctx_x: &[f64],
        mz: &[f64],
        rung_x: &[f64],
        b: usize,
        h: usize,
        nmax: usize,
        lock_t: f64,
    ) -> Result<Tensor> {
        let ct = tape.input("sp.ctx", &[b, 5 * h], DType::F32, ctx_x)?;
        let mt = tape.input("sp.mt", &[b, SP_MATCH_IN], DType::F32, mz)?;
        let rt = tape.input("sp.rung", &[b * nmax, 3 * h], DType::F32, rung_x)?;
        let c0 = mlp_ln(tape, &params[0..6], &ct)?;
        let cm = mlp_plain(tape, &params[12..16], &mt, None)?;
        let c = tape.op(Op::Add, &[&c0, &cm])?;
        let r = mlp_ln(tape, &params[6..12], &rt)?;
        let c3 = tape.op(Op::Reshape { shape: Rc::from(vec![b, 1, SP_EMB]) }, &[&c])?;
        let r3 = tape.op(Op::Reshape { shape: Rc::from(vec![b, nmax, SP_EMB]) }, &[&r])?;
        let dot = tape.op(Op::Bmm { ta: false, tb: true }, &[&c3, &r3])?;
        let flat = tape.op(Op::Reshape { shape: Rc::from(vec![b, nmax]) }, &[&dot])?;
        let scale = 1.0 / ((SP_EMB as f64).sqrt() * lock_t.max(1e-6));
        Ok(tape.op(Op::Scale(scale), &[&flat])?)
    }

    fn eval_logits<D: Device + 'static>(&self, tape: &mut Tape<D>, params: &[Tensor], idxs: &[usize]) -> Result<(Vec<f64>, Vec<bool>, Vec<usize>)> {
        let b = idxs.len();
        let (h, nmax) = (self.ex.h, self.ex.nmax);
        let mut ctx_x = Vec::with_capacity(b * 5 * h);
        let mut mz = Vec::with_capacity(b * 4);
        let mut rung_x = Vec::with_capacity(b * nmax * 3 * h);
        let mut mask = Vec::with_capacity(b * nmax);
        let mut ys = Vec::with_capacity(b);
        for &i in idxs {
            let s = &self.pre[i];
            ctx_x.extend(s.ctx_x.iter().map(|&v| v as f64));
            mz.extend(s.mz.iter().map(|&v| v as f64));
            rung_x.extend(s.rung_x.iter().map(|&v| v as f64));
            mask.extend_from_slice(&s.mask);
            ys.push(s.y);
        }
        let lt = Self::forward_tape(tape, params, &ctx_x, &mz, &rung_x, b, h, nmax, 1.0)?;
        let vals = tape.read(&lt)?;
        tape.end_step()?;
        if let Some(vk) = as_vk(&mut tape.dev) {
            vk.settle()?;
        }
        Ok((vals, mask, ys))
    }
}

/// Host Spearman rank correlation between two slices (returns `NaN` when `< 2` or zero variance).
pub fn spearman_rho(a: &[f64], b: &[f64]) -> f64 {
    let n = a.len();
    if n < 2 || b.len() != n {
        return f64::NAN;
    }
    let ranks = |xs: &[f64]| -> Vec<f64> {
        let mut ord: Vec<usize> = (0..n).collect();
        ord.sort_by(|&i, &j| xs[i].total_cmp(&xs[j]));
        let mut r = vec![0.0; n];
        let mut i = 0;
        while i < n {
            let mut j = i;
            while j + 1 < n && xs[ord[j + 1]] == xs[ord[i]] {
                j += 1;
            }
            let avg = 0.5 * (i + j) as f64;
            for k in i..=j {
                r[ord[k]] = avg;
            }
            i = j + 1;
        }
        r
    };
    let ra = ranks(a);
    let rb = ranks(b);
    let ma = ra.iter().sum::<f64>() / n as f64;
    let mb = rb.iter().sum::<f64>() / n as f64;
    let (mut num, mut da, mut db) = (0.0, 0.0, 0.0);
    for i in 0..n {
        let xa = ra[i] - ma;
        let xb = rb[i] - mb;
        num += xa * xb;
        da += xa * xa;
        db += xb * xb;
    }
    if da <= 1e-18 || db <= 1e-18 {
        return f64::NAN;
    }
    num / (da.sqrt() * db.sqrt())
}

impl NanoLeg for ScorePairmLeg {
    fn leg_name(&self) -> &'static str {
        "score-pairm"
    }

    fn schema(&self) -> &'static str {
        "nano.score_pairm.rust-sit.v1"
    }

    fn param_specs(&self) -> Vec<ParamSpec> {
        let sh = sp_shapes(self.ex.h);
        (0..16)
            .map(|i| ParamSpec {
                name: SP_NAMES[i].into(),
                shape: sh[i].clone(),
                init: self.init_params[i].clone(),
                claim_src: if self.first_sit { None } else { Some(SP_NAMES[i].into()) },
            })
            .collect()
    }

    fn protect_spaces(&self) -> Vec<ProtectSpace> {
        self.ex.protect.clone()
    }

    fn frozen_param_indices(&self) -> Vec<usize> {
        if self.ex.protect.is_empty() {
            Vec::new()
        } else {
            // Hold 100% of ctx.0.{weight,bias} and rung.0.{weight,bias} at keep (the Python reference PROTECT_NORMS)
            // so protected SVD input subspaces `Q` stay exact.
            vec![0, 1, 6, 7]
        }
    }

    fn train_batches(&self, cfg: &SitCfg, ep: usize) -> Option<Vec<Vec<usize>>> {
        if self.cfg.spearman_w <= 0.0 {
            return None;
        }
        let groups: Vec<&str> = self.train_idx.iter().map(|&i| self.ex.samples[i].group.as_str()).collect();
        grouped_train_batches(&groups, cfg.batch_size, cfg.seed, ep)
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
        _rng: &mut ChaCha20Rng,
    ) -> Result<f64> {
        let b = batch.len();
        let (h, nmax) = (self.ex.h, self.ex.nmax);
        let mut ctx_x = Vec::with_capacity(b * 5 * h);
        let mut mz = Vec::with_capacity(b * 4);
        let mut rung_x = Vec::with_capacity(b * nmax * 3 * h);
        let mut mask = Vec::with_capacity(b * nmax);
        let mut ys = Vec::with_capacity(b);
        let mut ws = Vec::with_capacity(b);
        let mut n_valids = Vec::with_capacity(b);
        for &bi in batch {
            let s = &self.pre[self.train_idx[bi]];
            ctx_x.extend(s.ctx_x.iter().map(|&v| v as f64));
            mz.extend(s.mz.iter().map(|&v| v as f64));
            rung_x.extend(s.rung_x.iter().map(|&v| v as f64));
            mask.extend_from_slice(&s.mask);
            ys.push(s.y);
            ws.push(s.weight);
            n_valids.push(s.n_valid);
        }
        let z = Self::forward_tape(tape, params, &ctx_x, &mz, &rung_x, b, h, nmax, self.cfg.lock_t)?;
        let mut loss = ce_logits_masked(tape, &z, &mask, &ys, Some(&ws), self.cfg.smooth, Reduce::Mean)?;

        // Optional Spearman expected-rung loss: MSE(e, y_norm) + PairwiseBCE(e_i - e_j)
        if self.cfg.spearman_w > 0.0 {
            let pad_add: Vec<f64> = mask.iter().map(|&m| if m { 0.0 } else { PAD_MASK }).collect();
            let pm = tape.input("sp.rank.pad", &[b, nmax], DType::F32, &pad_add)?;
            let zm = tape.op(Op::Add, &[&z, &pm])?;
            let pr = tape.op(Op::SoftmaxSink, &[&zm])?;
            let mut rv = vec![0.0f64; b * nmax];
            let mut y_norm = Vec::with_capacity(b);
            for i in 0..b {
                let den = n_valids[i].saturating_sub(1).max(1) as f64;
                y_norm.push(ys[i] as f64 / den);
                for r in 0..nmax {
                    if mask[i * nmax + r] {
                        rv[i * nmax + r] = r as f64 / den;
                    }
                }
            }
            let rvt = tape.input("sp.rank.rv", &[b, nmax], DType::F32, &rv)?;
            let pr_rv = tape.op(Op::Mul, &[&pr, &rvt])?;
            let ones = tape.input("sp.rank.ones", &[nmax, 1], DType::F32, &vec![1.0; nmax])?;
            let er = tape.op(Op::Matmul { ta: false, tb: false }, &[&pr_rv, &ones])?;
            let ynt = tape.input("sp.rank.yn", &[b, 1], DType::F32, &y_norm)?;
            let mut rk = mse(tape, &er, &ynt)?;
            let mut pairs = Vec::new();
            for a in 0..b {
                let ga = &self.ex.samples[self.train_idx[batch[a]]].group;
                for c in 0..b {
                    let gc = &self.ex.samples[self.train_idx[batch[c]]].group;
                    if !ga.is_empty() && ga == gc && y_norm[a] > y_norm[c] + 1e-6 {
                        pairs.push((a, c));
                    }
                }
            }
            if !pairs.is_empty() {
                let pb = pairwise_rank_bce(tape, &er, &pairs, self.cfg.rank_tau)?;
                rk = tape.op(Op::Add, &[&rk, &pb])?;
            }
            let srk = tape.op(Op::Scale(self.cfg.spearman_w), &[&rk])?;
            loss = tape.op(Op::Add, &[&loss, &srk])?;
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
        let (vals, mask, ys) = self.eval_logits(tape, params, &self.hold_idx)?;
        let nmax = self.ex.nmax;
        let inv_t = 1.0 / self.cfg.lock_t.max(1e-6);
        let mut nll = 0.0f64;
        let mut exp_rungs = Vec::with_capacity(ys.len());
        let mut gold_norm = Vec::with_capacity(ys.len());
        let mut exact = 0usize;
        for (i, &idx) in self.hold_idx.iter().enumerate() {
            let mut v_row = Vec::with_capacity(nmax);
            let mut tgt = 0usize;
            for r in 0..nmax {
                if mask[i * nmax + r] {
                    if r == ys[i] {
                        tgt = v_row.len();
                    }
                    v_row.push(vals[i * nmax + r] * inv_t);
                }
            }
            let lp = host_log_softmax(&v_row);
            nll -= lp[tgt];
            let best = v_row.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).map(|(k, _)| k).unwrap_or(0);
            if best == tgt {
                exact += 1;
            }
            let den = self.pre[idx].n_valid.saturating_sub(1).max(1) as f64;
            let er: f64 = lp.iter().enumerate().map(|(k, &l)| l.exp() * (k as f64 / den)).sum();
            exp_rungs.push(er);
            gold_norm.push(tgt as f64 / den);
        }
        let hl = nll / ys.len() as f64;
        let rho = spearman_rho(&exp_rungs, &gold_norm);
        let acc = exact as f64 / ys.len() as f64;
        Ok(EvalReport {
            score: vec![-hl],
            halt_why: Vec::new(),
            metrics: json!({ "heldout_nll": hl, "heldout_acc": acc, "heldout_spearman": rho }),
        })
    }

    fn finalize<D: Device + 'static>(
        &mut self,
        tape: &mut Tape<D>,
        params: &[Tensor],
    ) -> Result<(Vec<(String, Vec<usize>, Vec<f32>)>, Value)> {
        let temp = if self.cfg.calibrate && !self.hold_idx.is_empty() {
            let (vals, mask, ys) = self.eval_logits(tape, params, &self.hold_idx)?;
            fit_temp_ce_masked(&vals, &mask, &ys, self.ex.nmax, 0.25, 20.0)? as f32
        } else {
            self.ex.keep_temp
        };
        let entries = vec![
            ("score_pairm_mu".into(), vec![self.ex.h], self.ex.mu.clone()),
            ("score_pairm_sd".into(), vec![self.ex.h], self.ex.sd.clone()),
            ("score_pairm_mmu".into(), vec![4], self.ex.mmu.to_vec()),
            ("score_pairm_msd".into(), vec![4], self.ex.msd.to_vec()),
            ("score_pairm_temp".into(), vec![1], vec![temp]),
        ];
        let extra = json!({
            "h": self.ex.h, "nmax": self.ex.nmax, "temp": temp,
            "lock_t": self.cfg.lock_t, "smooth": self.cfg.smooth,
            "spearman_w": self.cfg.spearman_w, "first_sit": self.first_sit,
        });
        Ok((entries, extra))
    }
}
