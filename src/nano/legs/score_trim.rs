//! `score_trim` leg (`ScoreTrimHead`, the Python reference).
//!
//! Reads ONLY the last 5 features `g = [base_logits(4), rerank_z(1)]` (104 fp32 params):
//!   `resid = skip(g) + mlp(g)`  (`skip: Linear(5->4)` zero-init; `mlp: Linear(5->8)->GELU->Linear(8->4)` zero-init last)
//!   `logits = base + resid` (+ optional fixed `tilt * rz * [0, 1, 2, 3]`)
//!
//! Loss: weighted 4-rung CE + `l2 * mean(resid^2)` + optional within-ask pairwise ranking BCE (`rank_w > 0`) on
//! expected rung `e = softmax(logits) @ [0, 1, 2, 3]`. Pick: held-unseen (or held-all) expected-rung AUC (`y >= 2`),
//! dual-eval reporting held-seen AUC beside it.

use std::path::Path;

use anyhow::{bail, Context, Result};
use rand_chacha::rand_core::SeedableRng;
use rand_chacha::ChaCha20Rng;
use serde_json::{json, Value};

use super::{parse_class_labels, read_mat_f32, read_vec_f32};
use crate::core::{DType, Device, Op, Tape, Tensor};
use crate::nano::attr::as_vk;
use crate::nano::blocks::{auc, kaiming_linear_init, linear, mlp_plain};
use crate::nano::losses::{ce_logits, expected_rung, host_softmax, l2_mean, pairwise_rank_bce, Reduce};
use crate::nano::pair::SD_CLAMP;
use crate::nano::runner::{grouped_train_batches, EvalReport, NanoLeg, ParamSpec, SitCfg};
use crate::nano::stepper::Stepper;
use crate::nano::tensors;

pub const TRIM_RUNGS: usize = 4;
const TRIM_IN: usize = 5;
const TRIM_NAMES: [&str; 6] = [
    "score_trim.skip.weight",
    "score_trim.skip.bias",
    "score_trim.mlp.0.weight",
    "score_trim.mlp.0.bias",
    "score_trim.mlp.2.weight",
    "score_trim.mlp.2.bias",
];

#[derive(Clone, Debug)]
pub struct ScoreTrimExport {
    pub hid: usize,
    pub base: Vec<[f32; 4]>,
    pub rr: Vec<f32>,
    pub y: Vec<usize>,
    pub weight: Vec<f32>,
    /// Ask/group id per row (for within-ask pairwise ranking).
    pub group: Vec<String>,
    /// 0 = train, 1 = held-seen, 2 = held-unseen.
    pub split: Vec<u8>,
    pub rr_mu: f32,
    pub rr_sd: f32,
    pub tilt: f32,
    pub select_unseen: bool,
}

impl ScoreTrimExport {
    pub fn read(dir: &Path) -> Result<Self> {
        let meta: Value = serde_json::from_str(&std::fs::read_to_string(dir.join("export.json")).context("export.json")?)?;
        let t = tensors::read(&dir.join("export.safetensors"))?;
        let hid = meta["hid"].as_u64().unwrap_or(8) as usize;
        let (base_v, cols) = read_mat_f32(&t, "BASE")?;
        if cols != TRIM_RUNGS {
            bail!("BASE cols {cols} != {TRIM_RUNGS}");
        }
        let base: Vec<[f32; 4]> = base_v.into_iter().map(|r| [r[0], r[1], r[2], r[3]]).collect();
        let n = base.len();
        let rr = read_vec_f32(&t, "RR")?;
        let y = parse_class_labels(&read_vec_f32(&t, "Y")?, TRIM_RUNGS, "Y")?;
        let weight = if t.contains_key("W") { read_vec_f32(&t, "W")? } else { vec![1.0; n] };
        if weight.iter().any(|v| !v.is_finite() || *v < 0.0) {
            bail!("W values must be finite and non-negative");
        }
        let split: Vec<u8> = parse_class_labels(&read_vec_f32(&t, "split")?, 3, "split")?.into_iter().map(|c| c as u8).collect();
        let group: Vec<String> = match meta.get("groups").and_then(|v| v.as_array()) {
            Some(a) => a.iter().map(|x| x.as_str().unwrap_or("").to_string()).collect(),
            None => (0..n).map(|i| i.to_string()).collect(),
        };
        if rr.len() != n || y.len() != n || weight.len() != n || split.len() != n || group.len() != n {
            bail!("score_trim export length mismatch for n={n}");
        }
        let (rr_mu, rr_sd) = match (meta.get("rr_mu").and_then(|v| v.as_f64()), meta.get("rr_sd").and_then(|v| v.as_f64())) {
            (Some(m), Some(s)) => (m as f32, (s as f32).max(SD_CLAMP)),
            _ => {
                let mean = rr.iter().map(|&v| v as f64).sum::<f64>() / n.max(1) as f64;
                let var = rr.iter().map(|&v| (v as f64 - mean).powi(2)).sum::<f64>() / n.saturating_sub(1).max(1) as f64;
                (mean as f32, (var.sqrt() as f32).max(SD_CLAMP))
            }
        };
        let tilt = meta.get("tilt").and_then(|v| v.as_f64()).unwrap_or(0.0) as f32;
        let select_unseen = meta.get("select").and_then(|v| v.as_str()) == Some("unseen");
        Ok(Self { hid, base, rr, y, weight, group, split, rr_mu, rr_sd, tilt, select_unseen })
    }
}

#[derive(Clone, Debug)]
pub struct ScoreTrimCfg {
    pub l2: f64,
    /// Optional within-ask pairwise ranking loss weight on expected rung (0.0 = exact the Python reference).
    pub rank_w: f64,
    pub rank_tau: f64,
}

impl Default for ScoreTrimCfg {
    fn default() -> Self {
        Self { l2: 1e-2, rank_w: 0.0, rank_tau: 0.5 }
    }
}

pub struct ScoreTrimLeg {
    ex: ScoreTrimExport,
    cfg: ScoreTrimCfg,
    train_idx: Vec<usize>,
    hold_all: Vec<usize>,
    hold_unseen: Vec<usize>,
    hold_seen: Vec<usize>,
    g_all: Vec<[f32; TRIM_IN]>,
    init_params: [Vec<f32>; 6],
}

impl ScoreTrimLeg {
    pub fn new(ex: ScoreTrimExport, cfg: ScoreTrimCfg, seed: i64) -> Self {
        let sd = ex.rr_sd.max(SD_CLAMP);
        let g_all: Vec<[f32; TRIM_IN]> = (0..ex.base.len())
            .map(|i| {
                let rz = (ex.rr[i] - ex.rr_mu) / sd;
                [ex.base[i][0], ex.base[i][1], ex.base[i][2], ex.base[i][3], rz]
            })
            .collect();
        let train_idx: Vec<usize> = (0..ex.split.len()).filter(|&i| ex.split[i] == 0).collect();
        let hold_seen: Vec<usize> = (0..ex.split.len()).filter(|&i| ex.split[i] == 1).collect();
        let hold_unseen: Vec<usize> = (0..ex.split.len()).filter(|&i| ex.split[i] == 2).collect();
        let hold_all: Vec<usize> = (0..ex.split.len()).filter(|&i| ex.split[i] > 0).collect();
        let mut rng = ChaCha20Rng::seed_from_u64(seed.rem_euclid(1 << 62) as u64 * 983 + 41);
        let (m0w, m0b) = kaiming_linear_init(&mut rng, TRIM_IN, ex.hid);
        let init_params = [
            vec![0.0f32; TRIM_RUNGS * TRIM_IN],
            vec![0.0f32; TRIM_RUNGS],
            m0w,
            m0b,
            vec![0.0f32; TRIM_RUNGS * ex.hid],
            vec![0.0f32; TRIM_RUNGS],
        ];
        Self { ex, cfg, train_idx, hold_all, hold_unseen, hold_seen, g_all, init_params }
    }

    /// Forward `resid = skip(g) + mlp(g) + tilt * rz * [0,1,2,3]` -> `[B, 4]`.
    pub fn resid_tape<D: Device + 'static>(
        tape: &mut Tape<D>,
        params: &[Tensor],
        g: &[f64],
        b: usize,
        tilt: f64,
    ) -> Result<Tensor> {
        let gt = tape.input("trim.g", &[b, TRIM_IN], DType::F32, g)?;
        let sk = linear(tape, &gt, &params[0], Some(&params[1]))?;
        let ml = mlp_plain(tape, &params[2..6], &gt, None)?;
        let mut out = tape.op(Op::Add, &[&sk, &ml])?;
        if tilt != 0.0 {
            let mut tvec = Vec::with_capacity(b * TRIM_RUNGS);
            for i in 0..b {
                let rz = g[i * TRIM_IN + 4];
                for r in 0..TRIM_RUNGS {
                    tvec.push(tilt * rz * r as f64);
                }
            }
            let tt = tape.input("trim.tilt", &[b, TRIM_RUNGS], DType::F32, &tvec)?;
            out = tape.op(Op::Add, &[&out, &tt])?;
        }
        Ok(out)
    }

    fn eval_auc<D: Device + 'static>(&self, tape: &mut Tape<D>, params: &[Tensor], idxs: &[usize]) -> Result<f64> {
        if idxs.is_empty() {
            return Ok(f64::NAN);
        }
        let b = idxs.len();
        let mut g = Vec::with_capacity(b * TRIM_IN);
        for &i in idxs {
            g.extend(self.g_all[i].iter().map(|&v| v as f64));
        }
        let rt = Self::resid_tape(tape, params, &g, b, self.ex.tilt as f64)?;
        let rv = tape.read(&rt)?;
        tape.end_step()?;
        if let Some(vk) = as_vk(&mut tape.dev) {
            vk.settle()?;
        }
        let mut exp_scores = Vec::with_capacity(b);
        let mut pos = Vec::with_capacity(b);
        for (k, &i) in idxs.iter().enumerate() {
            let z: Vec<f64> = (0..TRIM_RUNGS).map(|r| self.ex.base[i][r] as f64 + rv[k * TRIM_RUNGS + r]).collect();
            let pr = host_softmax(&z);
            let e: f64 = pr.iter().enumerate().map(|(r, &p)| p * r as f64).sum();
            exp_scores.push(e);
            pos.push(self.ex.y[i] >= 2);
        }
        Ok(auc(&exp_scores, &pos))
    }
}

impl NanoLeg for ScoreTrimLeg {
    fn leg_name(&self) -> &'static str {
        "score-trim"
    }

    fn schema(&self) -> &'static str {
        "nano.score_trim.rust-sit.v1"
    }

    fn param_specs(&self) -> Vec<ParamSpec> {
        let shapes = [
            vec![TRIM_RUNGS, TRIM_IN],
            vec![TRIM_RUNGS],
            vec![self.ex.hid, TRIM_IN],
            vec![self.ex.hid],
            vec![TRIM_RUNGS, self.ex.hid],
            vec![TRIM_RUNGS],
        ];
        (0..6)
            .map(|i| ParamSpec {
                name: TRIM_NAMES[i].into(),
                shape: shapes[i].clone(),
                init: self.init_params[i].clone(),
                claim_src: None, // first sit free (magnitude-mask, zero-init residual)
            })
            .collect()
    }

    fn n_train(&self) -> usize {
        self.train_idx.len()
    }

    /// When within-ask ranking (`rank_w > 0`) is enabled with mini-batching, pack whole ask groups into
    /// mini-batches so rows of the same ask always appear together for pairwise comparisons.
    fn train_batches(&self, cfg: &SitCfg, ep: usize) -> Option<Vec<Vec<usize>>> {
        if self.cfg.rank_w <= 0.0 {
            return None;
        }
        let groups: Vec<&str> = self.train_idx.iter().map(|&i| self.ex.group[i].as_str()).collect();
        grouped_train_batches(&groups, cfg.batch_size, cfg.seed, ep)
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
        let mut g = Vec::with_capacity(b * TRIM_IN);
        let mut base = Vec::with_capacity(b * TRIM_RUNGS);
        let mut y = Vec::with_capacity(b);
        let mut w = Vec::with_capacity(b);
        let mut rows = Vec::with_capacity(b);
        for &bi in batch {
            let i = self.train_idx[bi];
            rows.push(i);
            g.extend(self.g_all[i].iter().map(|&v| v as f64));
            base.extend(self.ex.base[i].iter().map(|&v| v as f64));
            y.push(self.ex.y[i]);
            w.push(self.ex.weight[i] as f64);
        }
        let resid = Self::resid_tape(tape, params, &g, b, self.ex.tilt as f64)?;
        let bt = tape.input("trim.base", &[b, TRIM_RUNGS], DType::F32, &base)?;
        let logits = tape.op(Op::Add, &[&bt, &resid])?;
        let ce = ce_logits(tape, &logits, &y, None, Some(&w), 0.0, Reduce::MeanWeighted)?;
        let mut loss = if self.cfg.l2 > 0.0 {
            let l2 = l2_mean(tape, &resid)?;
            let sl2 = tape.op(Op::Scale(self.cfg.l2), &[&l2])?;
            tape.op(Op::Add, &[&ce, &sl2])?
        } else {
            ce
        };
        if self.cfg.rank_w > 0.0 {
            let mut pairs = Vec::new();
            for a in 0..b {
                for c in 0..b {
                    if self.ex.group[rows[a]] == self.ex.group[rows[c]] && y[a] > y[c] {
                        pairs.push((a, c));
                    }
                }
            }
            if !pairs.is_empty() {
                let er = expected_rung(tape, &logits, &[0.0, 1.0, 2.0, 3.0])?;
                let rk = pairwise_rank_bce(tape, &er, &pairs, self.cfg.rank_tau)?;
                let srk = tape.op(Op::Scale(self.cfg.rank_w), &[&rk])?;
                loss = tape.op(Op::Add, &[&loss, &srk])?;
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
        let h_all = self.eval_auc(tape, params, &self.hold_all)?;
        let h_un = self.eval_auc(tape, params, &self.hold_unseen)?;
        let h_se = self.eval_auc(tape, params, &self.hold_seen)?;
        let sel = if self.ex.select_unseen && !self.hold_unseen.is_empty() { h_un } else { h_all };
        Ok(EvalReport {
            score: vec![sel],
            halt_why: Vec::new(),
            metrics: json!({ "held_all_auc": h_all, "held_unseen_auc": h_un, "held_seen_auc": h_se, "selected_auc": sel }),
        })
    }

    fn finalize<D: Device + 'static>(
        &mut self,
        _tape: &mut Tape<D>,
        _params: &[Tensor],
    ) -> Result<(Vec<(String, Vec<usize>, Vec<f32>)>, Value)> {
        let entries = vec![
            ("score_trim_on".into(), vec![1], vec![1.0]),
            ("score_trim_rr_mu".into(), vec![1], vec![self.ex.rr_mu]),
            ("score_trim_rr_sd".into(), vec![1], vec![self.ex.rr_sd]),
            ("score_trim_tilt".into(), vec![1], vec![self.ex.tilt]),
        ];
        let extra = json!({
            "hid": self.ex.hid, "rr_mu": self.ex.rr_mu, "rr_sd": self.ex.rr_sd, "tilt": self.ex.tilt,
            "l2": self.cfg.l2, "rank_w": self.cfg.rank_w, "select_unseen": self.ex.select_unseen,
        });
        Ok((entries, extra))
    }
}
