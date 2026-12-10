//! route_attr's sit in Rust: the head the PROFILE route reads, re-sat on gpt-oss-120b's ratings, masked
//! keep_unless_new from the keep's own head (magnitude-mask), the sit running itself: our own seeded draws, never a torch tape.
//!
//! The torch recipe this walks is the Python reference under the Python reference's NANO_ROUTE_ATTR_RESIT=1:
//!
//! ```text
//!   rows ...... the Python reference: judged_attr_rows (each|consensus) over teach + replay, A.split by the id's hash; each row's
//!               request features bare and with its kind (the frozen body's pooled encode), its five targets, the groups its
//!               judges agree on, its profile route (the val read) and its routed model (the route loss)
//!   x ......... (h_req - mu) / sd.clamp_min(1e-4) (the keep's choice_pair stats); the sit's input dropout p, kept x/(1-p)
//!   head ...... LayerNorm(h) -> Linear(h, h) -> GELU -> Linear(h, 20) on the tape (pair::logits, the same shape)
//!   loss ...... sum over taught groups of CE(z[lo:hi], t) / 8, plus route_w * -log p(route | z) / 8, p(model) the joint of the
//!               five group softmaxes summed through the route table (the Python reference); value and dL/dz on the host in
//!               f64, the tape's backward seeded with dL/dz (the tape has no exp or log, and 20 logits ask for none)
//!   walk ...... each epoch a seeded order (keep::order::shuffled), each row a seeded with-kind coin and dropout; grads summed on the
//!               device, a step every 8 rows and at the epoch's end (a step with no grad takes nothing, as torch's AdamW skips a
//!               None grad), the sit mask (sit_mask::apply) on the summed grads, then AdamW (no weight decay on what it holds)
//!   pick ...... "avg": the mean of the head over epochs > E/2 (f64 sums); "last": the head at the end
//! ```
//!
//! Two walks of the one recipe: `sit` (a row at a time, the loss and dL/dz on the host, the step on the host: the reference) and
//! `sit_dev` (the sit's own loop: each 8-row step one batch on the tape, the loss on the tape as tape ops, the sit mask and
//! AdamW on the device with E1's kernels, nothing read home but the loss once an epoch and the heads the pick averages).
//! On the tape the route loss is log-space: lj = sum_k log_softmax(z_k) @ S_k (each group's one-hot over the 672), and
//! -log p(h) = log_softmax(lj + M_h)[c] - log_softmax(lj + M_valid)[c] at any c of h, M a 0 / -1e4 mask (pair::loss_hit's trick).
//!
//! The body is frozen in this walk (its features cached by the export). F1's body LoRA reads the same walk: the request's
//! features become the body's forward on the tape and dL/dx flows on into it (seam: `Walk::x_of`), when the body backward lands.

use std::collections::{BTreeMap, HashSet};
use std::io::Write;
use std::path::Path;

use anyhow::{bail, Context, Result};
use rand_chacha::rand_core::{Rng, SeedableRng};
use rand_chacha::ChaCha20Rng;
use serde_json::{json, Value};

use super::pair::{self, NAMES, SD_CLAMP};
use super::sit_mask::{self, Mode};
use super::tensors;
use crate::core::{DType, Device, Life, Op, Tape, Tensor};
use crate::round::adamw::{AdamW, Form};

/// depth[0:4] stakes[4:8] horizon[8:11] domain[11:18] bulk[18:20] (the Python reference)
pub const GROUPS: [(&str, usize, usize); 5] = [("depth", 0, 4), ("stakes", 4, 8), ("horizon", 8, 11), ("domain", 11, 18), ("bulk", 18, 20)];
pub const OUT: usize = 20;
/// the joint's combinations, C order over (4, 4, 3, 7, 2): the Python reference's reshape(-1)
pub const COMBOS: usize = 4 * 4 * 3 * 7 * 2;
const CLAMP: f64 = 1e-9;

pub fn shapes(h: usize) -> [Vec<usize>; 6] {
    [vec![h], vec![h], vec![h, h], vec![h], vec![OUT, h], vec![OUT]]
}

/// One row as the export wrote it.
#[derive(Clone, Debug)]
pub struct Row {
    pub id: String,
    pub fit: bool,
    pub targets: [usize; 5],
    /// the groups taught (None: every group)
    pub agree: Option<[bool; 5]>,
    /// the profile route's label index (val read), -1 none
    pub label: i64,
    /// the routed model index (route loss), -1 none
    pub house: i64,
    /// the row's weight in the loss (the export's "weight"; 1 when absent): F1's title rows weighted beside the brief rows
    pub weight: f64,
}

/// What the export hands the sit.
pub struct Export {
    pub h: usize,
    pub rows: Vec<Row>,
    pub feat_bare: Vec<Vec<f32>>,
    pub feat_kind: Vec<Vec<f32>>,
    pub mu: Vec<f32>,
    pub sd: Vec<f32>,
    pub keep: Vec<Vec<f32>>,
    pub route_table: Vec<i64>,
    pub argmax_table: Vec<i64>,
    pub n_house: usize,
    pub labels: Vec<String>,
    pub meta: Value,
    /// each row's token ids, bare and with its kind (the export's own tokenizer read; empty in an export without them)
    pub ids_bare: Vec<Vec<u32>>,
    pub ids_kind: Vec<Vec<u32>>,
}

fn rows_of(n: usize, t: &tensors::T64, h: usize) -> Result<Vec<Vec<f32>>> {
    if t.shape != [n, h] {
        bail!("features {:?}, want [{n}, {h}]", t.shape);
    }
    Ok(t.data.chunks_exact(h).map(|c| c.iter().map(|&v| v as f32).collect()).collect())
}

impl Export {
    pub fn read(dir: &Path) -> Result<Export> {
        let meta: Value = serde_json::from_str(&std::fs::read_to_string(dir.join("export.json")).context("export.json")?)?;
        if meta["schema"] != "nano.route_attr.export.v1" {
            bail!("export schema {}", meta["schema"]);
        }
        let t = tensors::read(&dir.join("export.safetensors"))?;
        let mu = tensors::get(&t, "choice_pair_mu")?.f32();
        let sd = tensors::get(&t, "choice_pair_sd")?.f32();
        let h = mu.len();
        let mut rows = Vec::new();
        for r in meta["rows"].as_array().context("rows")? {
            let tg: Vec<usize> = r["targets"].as_array().context("targets")?.iter().map(|v| v.as_u64().unwrap_or(0) as usize).collect();
            if tg.len() != 5 || GROUPS.iter().zip(&tg).any(|((_, lo, hi), &t)| t >= hi - lo) {
                bail!("row {} targets {tg:?} outside the groups", r["id"]);
            }
            let agree = match r["agree"].as_array() {
                None => None,
                Some(a) => {
                    let on: HashSet<&str> = a.iter().filter_map(|v| v.as_str()).collect();
                    Some(GROUPS.map(|(g, _, _)| on.contains(g)))
                }
            };
            rows.push(Row {
                id: r["id"].as_str().unwrap_or("").to_string(),
                fit: r["split"] == "fit",
                targets: [tg[0], tg[1], tg[2], tg[3], tg[4]],
                agree,
                label: r["label"].as_i64().unwrap_or(-1),
                house: r["house"].as_i64().unwrap_or(-1),
                weight: r["weight"].as_f64().unwrap_or(1.0),
            });
        }
        let ids_of = |k: &str| -> Vec<Vec<u32>> {
            meta["rows"].as_array().map(|a| a.iter().map(|r| r[k].as_array().map(|v| v.iter().map(|x| x.as_u64().unwrap_or(0) as u32).collect()).unwrap_or_default()).collect()).unwrap_or_default()
        };
        let (ids_bare, ids_kind) = (ids_of("ids_bare"), ids_of("ids_kind"));
        let n = rows.len();
        let feat_bare = rows_of(n, tensors::get(&t, "feat_bare")?, h)?;
        let feat_kind = rows_of(n, tensors::get(&t, "feat_kind")?, h)?;
        let sh = shapes(h);
        let mut keep = Vec::new();
        for (i, name) in NAMES.iter().enumerate() {
            let v = tensors::get(&t, &format!("route_attr.{name}"))?;
            if v.shape != sh[i] {
                bail!("route_attr.{name} {:?}, want {:?}", v.shape, sh[i]);
            }
            keep.push(v.f32());
        }
        let ints = |k: &str| -> Result<Vec<i64>> {
            Ok(meta[k].as_array().with_context(|| k.to_string())?.iter().map(|v| v.as_i64().unwrap_or(-1)).collect())
        };
        let route_table = ints("route_table")?;
        let argmax_table = ints("argmax_table")?;
        if route_table.len() != COMBOS || argmax_table.len() != COMBOS {
            bail!("tables of {} and {}, want {COMBOS}", route_table.len(), argmax_table.len());
        }
        let n_house = meta["house_models"].as_array().context("house_models")?.len();
        let labels = meta["labels"].as_array().context("labels")?.iter().map(|v| v.as_str().unwrap_or("").to_string()).collect();
        Ok(Export { h, rows, feat_bare, feat_kind, mu, sd, keep, route_table, argmax_table, n_house, labels, meta, ids_bare, ids_kind })
    }
}

/// Which epoch's weights a route_attr sit keeps.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AttrPick {
    /// Mean of weights over the second half of epochs (`epochs/2 + 1 ..= epochs`).
    Avg,
    /// Epoch maximizing held-out `val_route_acc` (tie-breaking on `val_route_bal`, earlier epoch on exact tie).
    BestVal,
    /// Final epoch's weights.
    Last,
}

/// Shared epoch-selection accumulator composed across `sit`, `sit_dev`, and `attr_body::sit_body`.
pub(crate) struct PickState {
    pick: AttrPick,
    epochs: usize,
    avg_from: usize,
    avg: Option<Vec<Vec<f64>>>,
    avg_n: usize,
    best: Option<(f64, f64, usize, Vec<Vec<f32>>)>,
}

impl PickState {
    pub(crate) fn new(pick: AttrPick, epochs: usize) -> Self {
        Self { pick, epochs, avg_from: epochs / 2 + 1, avg: None, avg_n: 0, best: None }
    }

    pub(crate) fn observe(
        &mut self,
        ep: usize,
        acc_v: f64,
        bal: f64,
        read_w: impl FnOnce() -> Result<Vec<Vec<f64>>>,
    ) -> Result<()> {
        match self.pick {
            AttrPick::Avg => {
                if ep >= self.avg_from {
                    let w = read_w()?;
                    self.avg = Some(match self.avg.take() {
                        None => w,
                        Some(a) => a.into_iter().zip(w).map(|(a, b)| a.into_iter().zip(b).map(|(x, y)| x + y).collect()).collect(),
                    });
                    self.avg_n += 1;
                }
            }
            AttrPick::BestVal => {
                if acc_v.is_finite() && bal.is_finite() {
                    let beats = match &self.best {
                        None => true,
                        Some((ba, bb, _, _)) => acc_v > *ba || (acc_v == *ba && bal > *bb),
                    };
                    if beats {
                        let w = read_w()?.into_iter().map(|t| t.into_iter().map(|v| v as f32).collect()).collect();
                        self.best = Some((acc_v, bal, ep, w));
                    }
                }
            }
            AttrPick::Last => {}
        }
        Ok(())
    }

    pub(crate) fn finish(self, read_last: impl FnOnce() -> Result<Vec<Vec<f32>>>) -> Result<(Vec<Vec<f32>>, Value)> {
        match self.pick {
            AttrPick::Avg => {
                let a = self.avg.context("an averaged pick over no epochs")?;
                let head = a.into_iter().map(|w| w.into_iter().map(|v| (v / self.avg_n as f64) as f32).collect()).collect();
                Ok((head, json!({"avg_epochs": [self.avg_from, self.epochs]})))
            }
            AttrPick::BestVal => {
                let (acc_v, bal, ep, head) = self.best.context("best-val pick saw no finite validation epoch")?;
                Ok((head, json!({"best_val_epoch": ep, "val_route_acc": acc_v, "val_route_bal": bal})))
            }
            AttrPick::Last => Ok((read_last()?, json!({"last": self.epochs}))),
        }
    }
}

/// Validate walk hyperparameters and split preconditions before starting a route_attr sit.
pub(crate) fn validate_walk(ex: &Export, cfg: &Walk) -> Result<()> {
    if !cfg.lr.is_finite() || cfg.lr <= 0.0 {
        bail!("walk lr {} must be finite and > 0", cfg.lr);
    }
    if !cfg.wd.is_finite() || cfg.wd < 0.0 {
        bail!("walk wd {} must be finite and >= 0", cfg.wd);
    }
    if !cfg.drop.is_finite() || !(0.0..1.0).contains(&cfg.drop) {
        bail!("walk drop {} must be finite and in [0, 1)", cfg.drop);
    }
    if !cfg.route_w.is_finite() || cfg.route_w < 0.0 {
        bail!("walk route_w {} must be finite and >= 0", cfg.route_w);
    }
    if cfg.fresh_head && cfg.mode != Mode::Off {
        bail!("--fresh-head requires --mask off (zero-initing route_attr.3 is only for a clean first sit)");
    }
    if cfg.pick == AttrPick::BestVal && !ex.rows.iter().any(|r| !r.fit) {
        bail!("--pick best-val requires at least one validation row (fit=false)");
    }
    Ok(())
}

/// Initial `route_attr` weights for a sit: validates walk config, clones `keep`, and if `fresh_head`
/// (which requires `Mode::Off`) zero-inits `route_attr.3.{weight,bias}` (`head[4..6]`) for a clean first-sit.
pub(crate) fn init_head(ex: &Export, cfg: &Walk) -> Result<Vec<Vec<f32>>> {
    validate_walk(ex, cfg)?;
    let mut head = ex.keep.clone();
    if cfg.fresh_head {
        head[4].fill(0.0);
        head[5].fill(0.0);
    }
    Ok(head)
}

/// The sit's settings (the torch attr resit's: lr 3e-4, no decay, drop 0.1, 30 epochs, a step every 8 rows, the loss over 8).
#[derive(Clone, Debug)]
pub struct Walk {
    pub epochs: usize,
    pub lr: f64,
    pub wd: f64,
    pub drop: f64,
    pub route_w: f64,
    pub seed: i64,
    pub accumulate: usize,
    pub pick: AttrPick,
    pub mode: Mode,
    pub fresh_head: bool,
    pub adam_form: Form,
}

impl Default for Walk {
    fn default() -> Walk {
        Walk {
            epochs: 30,
            lr: 3e-4,
            wd: 0.0,
            drop: 0.1,
            route_w: 0.0,
            seed: 0,
            accumulate: 8,
            pick: AttrPick::Avg,
            mode: Mode::KeepUnlessNew { keep: 0.25, new: 0.5 },
            fresh_head: false,
            adam_form: Form::Cpu,
        }
    }
}

/// log-softmax of one group, in f64.
fn log_softmax(z: &[f64]) -> Vec<f64> {
    let m = z.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let lse = m + z.iter().map(|v| (v - m).exp()).sum::<f64>().ln();
    z.iter().map(|v| v - lse).collect()
}

/// the Python reference: log p(model) through the route table, and d(-log p(h))/dz for `h`.
pub fn route_logp(z: &[f64], table: &[i64], n_models: usize, h: Option<usize>) -> (Vec<f64>, Option<Vec<f64>>) {
    let g: Vec<Vec<f64>> = GROUPS.iter().map(|&(_, lo, hi)| log_softmax(&z[lo..hi]).iter().map(|v| v.exp()).collect()).collect();
    let dims = [4usize, 4, 3, 7, 2];
    let mut pm = vec![0.0f64; n_models];
    let mut joint = vec![0.0f64; COMBOS];
    let mut idx = [0usize; 5];
    for (c, j) in joint.iter_mut().enumerate() {
        let mut r = c;
        for k in (0..5).rev() {
            idx[k] = r % dims[k];
            r /= dims[k];
        }
        *j = (0..5).map(|k| g[k][idx[k]]).product();
        if table[c] >= 0 {
            pm[table[c] as usize] += *j;
        }
    }
    let s: f64 = pm.iter().sum();
    let logp: Vec<f64> = pm.iter().map(|&p| (p.max(CLAMP) / s.max(CLAMP)).ln()).collect();
    let Some(h) = h else { return (logp, None) };
    // dL/dJ(c) for L = -log(pm[h]) + log(S), each clamp's flat side carrying no grad
    let dph = if pm[h] > CLAMP { -1.0 / pm[h] } else { 0.0 };
    let ds = if s > CLAMP { 1.0 / s } else { 0.0 };
    let mut dg: Vec<Vec<f64>> = dims.iter().map(|&d| vec![0.0; d]).collect();
    for c in 0..COMBOS {
        if table[c] < 0 {
            continue;
        }
        let dj = ds + if table[c] as usize == h { dph } else { 0.0 };
        if dj == 0.0 {
            continue;
        }
        let mut r = c;
        for k in (0..5).rev() {
            idx[k] = r % dims[k];
            r /= dims[k];
        }
        for k in 0..5 {
            let others: f64 = (0..5).filter(|&l| l != k).map(|l| g[l][idx[l]]).product();
            dg[k][idx[k]] += dj * others;
        }
    }
    let mut dz = vec![0.0f64; OUT];
    for (k, &(_, lo, _)) in GROUPS.iter().enumerate() {
        let dot: f64 = dg[k].iter().zip(&g[k]).map(|(a, b)| a * b).sum();
        for j in 0..dims[k] {
            dz[lo + j] = g[k][j] * (dg[k][j] - dot);
        }
    }
    (logp, Some(dz))
}

/// One row's loss and dL/dz: the taught groups' CE over 8, the route term route_w * -log p(route) / 8.
pub fn row_loss(z: &[f64], r: &Row, route_w: f64, table: &[i64], n_models: usize) -> (f64, Vec<f64>) {
    let mut loss = 0.0;
    let mut dz = vec![0.0f64; OUT];
    for (k, &(_, lo, hi)) in GROUPS.iter().enumerate() {
        if r.agree.is_some_and(|a| !a[k]) {
            continue;
        }
        let lp = log_softmax(&z[lo..hi]);
        loss -= r.weight * lp[r.targets[k]] / 8.0;
        for j in 0..hi - lo {
            dz[lo + j] += r.weight * (lp[j].exp() - if j == r.targets[k] { 1.0 } else { 0.0 }) / 8.0;
        }
    }
    if route_w > 0.0 && r.house >= 0 {
        let h = r.house as usize;
        let (lp, d) = route_logp(z, table, n_models, Some(h));
        loss += r.weight * route_w * -lp[h] / 8.0;
        for (a, b) in dz.iter_mut().zip(d.unwrap()) {
            *a += r.weight * route_w * b / 8.0;
        }
    }
    (loss, dz)
}

/// The z-scored request (the Python reference): (h - mu) / sd.clamp_min(1e-4), in f32.
pub fn zscore(h: &[f32], mu: &[f32], sd: &[f32]) -> Vec<f32> {
    h.iter().zip(mu).zip(sd).map(|((&v, &m), &s)| (v - m) / if s < SD_CLAMP { SD_CLAMP } else { s }).collect()
}

/// The combination a head's argmax attributes name (C order over (4, 4, 3, 7, 2)).
pub fn argmax_combo(z: &[f64]) -> usize {
    let mut c = 0usize;
    for &(_, lo, hi) in &GROUPS {
        let mut best = 0usize;
        for j in 1..hi - lo {
            if z[lo + j] > z[lo + best] {
                best = j;
            }
        }
        c = c * (hi - lo) + best;
    }
    c
}

pub(crate) fn draw(rng: &mut ChaCha20Rng) -> f64 {
    (rng.next_u64() >> 11) as f64 / (1u64 << 53) as f64
}

/// What a sit returns: the picked head, and its sheet.
pub struct Sat {
    pub head: Vec<Vec<f32>>,
    pub sheet: Value,
}

fn val_read<D: Device + 'static>(tape: &mut Tape<D>, p: &[Tensor], ex: &Export) -> Result<(f64, f64)> {
    let (mut hit, mut n) = (0usize, 0usize);
    let mut rec: BTreeMap<i64, (usize, usize)> = BTreeMap::new();
    for (i, r) in ex.rows.iter().enumerate() {
        if r.fit {
            continue;
        }
        let x = zscore(&ex.feat_bare[i], &ex.mu, &ex.sd);
        let xt = tape.input("attr.x", &[1, ex.h], DType::F32, &x.iter().map(|&v| v as f64).collect::<Vec<_>>())?;
        let z = pair::logits(tape, p, &xt)?;
        let zv = tape.read(&z)?;
        tape.end_step()?;
        let pick = ex.argmax_table[argmax_combo(&zv)];
        let ok = pick == r.label;
        hit += ok as usize;
        n += 1;
        let e = rec.entry(r.label).or_default();
        e.0 += ok as usize;
        e.1 += 1;
    }
    let bal = rec.values().map(|(a, b)| *a as f64 / *b as f64).sum::<f64>() / rec.len().max(1) as f64;
    Ok((hit as f64 / n.max(1) as f64, bal))
}

/// The sit: route_attr from the keep's head, masked keep_unless_new on its own claims, walked on `dev`.
pub fn sit<D: Device + 'static>(dev: D, ex: &Export, cfg: &Walk, log: &mut dyn FnMut(&str)) -> Result<Sat> {
    let h = ex.h;
    let sh = shapes(h);
    let mut tape = Tape::new(dev);
    let mut head: Vec<Vec<f32>> = init_head(ex, cfg)?;
    let mut p = Vec::new();
    for (i, s) in sh.iter().enumerate() {
        p.push(tape.leaf(&format!("attr.{}", NAMES[i]), s, DType::F32, &head[i].iter().map(|&v| v as f64).collect::<Vec<_>>(), Life::Persistent, true)?);
    }
    let mut acc = Vec::new();
    for (i, s) in sh.iter().enumerate() {
        acc.push(tape.dev.alloc(&format!("attr.grad-sum.{}", NAMES[i]), s, DType::F32, Life::Persistent)?);
        tape.dev.upload(&acc[i], &vec![0.0; s.iter().product()])?;
    }
    // the sit mask's claims from the keep's own head (build_sit_masks: route_attr claims from itself)
    let names: Vec<String> = NAMES.iter().map(|n| format!("route_attr.{n}")).collect();
    let params: Vec<sit_mask::Param> = (0..6).map(|i| sit_mask::Param { name: &names[i], shape: &sh[i], data: &ex.keep[i], trainable: true }).collect();
    let loaded: HashSet<String> = names.iter().cloned().collect();
    let claims = sit_mask::build(&cfg.mode, &params, &loaded);
    let claimed: usize = claims.values().map(|c| c.iter().filter(|&&b| b).count()).sum();
    let total: usize = sh.iter().map(|s| s.iter().product::<usize>()).sum();
    log(&format!("sit_mask={:?} tensors={} keep_claim={claimed}/{total} frac={:.3}", cfg.mode, claims.len(), claimed as f64 / total as f64));
    let mut opt = AdamW::with_weight_decay(&sh.iter().map(|s| s.iter().product()).collect::<Vec<usize>>(), cfg.wd);
    opt.form = cfg.adam_form;
    let fit: Vec<usize> = (0..ex.rows.len()).filter(|&i| ex.rows[i].fit).collect();
    let mut rng = ChaCha20Rng::seed_from_u64(cfg.seed.rem_euclid(1 << 62) as u64 * 1_000_003 + 7);
    let keep_p = 1.0 - cfg.drop;
    let scale = (1.0 / keep_p) as f32;
    let mut picker = PickState::new(cfg.pick, cfg.epochs);
    let mut epochs = Vec::new();
    let t0 = std::time::Instant::now();
    let mut steps = 0usize;
    for ep in 1..=cfg.epochs {
        let order = crate::keep::order::shuffled(fit.len(), cfg.seed, ep as u64);
        let (mut tot, mut k, mut pending) = (0.0f64, 0usize, 0usize);
        for &oi in &order {
            let i = fit[oi];
            let r = &ex.rows[i];
            let with_kind = draw(&mut rng) < 0.5;
            let mut x = zscore(if with_kind { &ex.feat_kind[i] } else { &ex.feat_bare[i] }, &ex.mu, &ex.sd);
            if cfg.drop > 0.0 {
                for v in x.iter_mut() {
                    *v = if draw(&mut rng) < keep_p { *v * scale } else { 0.0 };
                }
            }
            let xt = tape.input("attr.x", &[1, h], DType::F32, &x.iter().map(|&v| v as f64).collect::<Vec<_>>())?;
            let z = pair::logits(&mut tape, &p, &xt)?;
            let zv = tape.read(&z)?;
            let (loss, dz) = row_loss(&zv, r, cfg.route_w, &ex.route_table, ex.n_house);
            tape.backward(&z, Some(&dz))?;
            for (j, t) in p.iter().enumerate() {
                if let Some(g) = tape.grad(t) {
                    tape.dev.backward(&Op::Add, &[&acc[j], &g], &g, &[Some(&acc[j]), None])?;
                }
            }
            tape.end_step()?;
            tot += loss * 8.0;
            k += 1;
            pending += 1;
            if k % cfg.accumulate == 0 {
                step(&mut tape, &p, &mut head, &mut opt, &acc, cfg, &claims, &names)?;
                pending = 0;
                steps += 1;
            }
        }
        if pending > 0 {
            step(&mut tape, &p, &mut head, &mut opt, &acc, cfg, &claims, &names)?;
            steps += 1;
        }
        let (acc_v, bal) = val_read(&mut tape, &p, ex)?;
        let line = format!("attr epoch {ep} loss {:.4} val_route_acc {acc_v:.3} val_route_bal {bal:.3} ({:.1} s)", tot / k.max(1) as f64, t0.elapsed().as_secs_f64());
        log(&line);
        epochs.push(json!({"epoch": ep, "loss": tot / k.max(1) as f64, "val_route_acc": acc_v, "val_route_bal": bal}));
        picker.observe(ep, acc_v, bal, || Ok(head.iter().map(|w| w.iter().map(|&v| v as f64).collect()).collect()))?;
    }
    let (picked, pick) = picker.finish(|| Ok(head.clone()))?;
    head = picked;
    if cfg.pick != AttrPick::Last {
        for (t, w) in p.iter().zip(&head) {
            tape.dev.upload(t, &w.iter().map(|&v| v as f64).collect::<Vec<_>>())?;
        }
    }
    let (acc_v, bal) = val_read(&mut tape, &p, ex)?;
    log(&format!("attr pick {pick} val_route_acc {acc_v:.3} val_route_bal {bal:.3} steps {steps} wall {:.1} s", t0.elapsed().as_secs_f64()));
    let sheet = json!({
        "schema": "nano.route_attr.rust-sit.v1", "seed": cfg.seed, "epochs": cfg.epochs, "lr": cfg.lr, "wd": cfg.wd, "drop": cfg.drop,
        "route_w": cfg.route_w, "accumulate": cfg.accumulate, "mask": format!("{:?}", cfg.mode), "fresh_head": cfg.fresh_head, "keep_claim": [claimed, total],
        "adam_form": format!("{:?}", cfg.adam_form), "fit": fit.len(), "val": ex.rows.len() - fit.len(), "pick": pick,
        "val_route_acc": acc_v, "val_route_bal": bal, "steps": steps, "wall_s": t0.elapsed().as_secs_f64(), "per_epoch": epochs,
        "export_keep": ex.meta["keep"], "export_profile": ex.meta["profile"], "rng": "ChaCha20 (the sit's own; never torch's draws)",
    });
    Ok(Sat { head, sheet })
}

/// The loss's constants on the tape: each group's one-hot over the 672 combinations ([n_k, 672]), the valid mask, and per routed model
/// its mask row and its first combination.
pub struct LossTape {
    sel: Vec<Tensor>,
    valid: Tensor,
    house_mask: Vec<Vec<f64>>,
    house_first: Vec<u32>,
}

const MASKED: f64 = -1e4;

impl LossTape {
    pub fn new<D: Device + 'static>(tape: &mut Tape<D>, route_table: &[i64], n_house: usize) -> Result<LossTape> {
        let dims = [4usize, 4, 3, 7, 2];
        let mut sel = Vec::new();
        for (k, &(g, _, _)) in GROUPS.iter().enumerate() {
            let mut m = vec![0.0f64; dims[k] * COMBOS];
            for c in 0..COMBOS {
                let mut r = c;
                let mut idx = [0usize; 5];
                for j in (0..5).rev() {
                    idx[j] = r % dims[j];
                    r /= dims[j];
                }
                m[idx[k] * COMBOS + c] = 1.0;
            }
            sel.push(tape.leaf(&format!("attr.sel.{g}"), &[dims[k], COMBOS], DType::F32, &m, Life::Persistent, false)?);
        }
        let vm: Vec<f64> = route_table.iter().map(|&t| if t >= 0 { 0.0 } else { MASKED }).collect();
        let valid = tape.leaf("attr.valid", &[COMBOS], DType::F32, &vm, Life::Persistent, false)?;
        let mut house_mask = Vec::new();
        let mut house_first = Vec::new();
        for h in 0..n_house {
            house_mask.push(route_table.iter().map(|&t| if t == h as i64 { 0.0 } else { MASKED }).collect());
            house_first.push(route_table.iter().position(|&t| t == h as i64).map(|c| c as u32).unwrap_or(0));
        }
        Ok(LossTape { sel, valid, house_mask, house_first })
    }
}

/// The batch's loss on the tape, `z [b, 20]` -> `[1]`: each row's taught groups' CE over 8 plus route_w * -log p(route) / 8,
/// summed over the rows (torch's grads summed row by row).
pub fn batch_loss<D: Device + 'static>(tape: &mut Tape<D>, z: &Tensor, rows: &[&Row], lt: &LossTape, route_w: f64) -> Result<Tensor> {
    use std::rc::Rc;
    let b = rows.len();
    let zt = tape.op(Op::Permute { perm: Rc::from(vec![1usize, 0]) }, &[z])?;
    let mut total: Option<Tensor> = None;
    let mut lj: Option<Tensor> = None;
    let sum_rows = |tape: &mut Tape<D>, v: &Tensor, w: &[f64], name: &str, scale: f64| -> Result<Tensor> {
        let wt = tape.input(name, &[b], DType::F32, w)?;
        let v = tape.op(Op::Mul, &[v, &wt])?;
        let col = tape.op(Op::Reshape { shape: Rc::from(vec![b, 1]) }, &[&v])?;
        let mean = tape.op(Op::MeanRows, &[&col])?;
        Ok(tape.op(Op::Scale(scale * b as f64), &[&mean])?)
    };
    for (k, &(g, lo, hi)) in GROUPS.iter().enumerate() {
        let zg = tape.op(Op::GetRows { ids: (lo as u32..hi as u32).collect::<Vec<_>>().into() }, &[&zt])?;
        let zg = tape.op(Op::Permute { perm: Rc::from(vec![1usize, 0]) }, &[&zg])?;
        let lp = tape.op(Op::LogSoftmax { chunk: b }, &[&zg])?;
        let nll = tape.op(Op::GatherTarget { ids: rows.iter().map(|r| r.targets[k] as u32).collect::<Vec<_>>().into() }, &[&lp])?;
        let w: Vec<f64> = rows.iter().map(|r| if r.agree.is_some_and(|a| !a[k]) { 0.0 } else { r.weight }).collect();
        let t = sum_rows(tape, &nll, &w, &format!("attr.w.{g}"), -1.0 / 8.0)?;
        total = Some(match total {
            None => t,
            Some(a) => tape.op(Op::Add, &[&a, &t])?,
        });
        if route_w > 0.0 {
            let j = tape.op(Op::Matmul { ta: false, tb: false }, &[&lp, &lt.sel[k]])?;
            lj = Some(match lj {
                None => j,
                Some(a) => tape.op(Op::Add, &[&a, &j])?,
            });
        }
    }
    let mut total = total.context("no group")?;
    if let Some(lj) = lj {
        let hs: Vec<usize> = rows.iter().map(|r| if r.house >= 0 { r.house as usize } else { 0 }).collect();
        let mut hm = Vec::with_capacity(b * COMBOS);
        for &h in &hs {
            hm.extend_from_slice(&lt.house_mask[h]);
        }
        let hmt = tape.input("attr.house-mask", &[b, COMBOS], DType::F32, &hm)?;
        let at = tape.op(Op::Add, &[&lj, &lt.valid])?;
        let a = tape.op(Op::LogSoftmax { chunk: b }, &[&at])?;
        let bt = tape.op(Op::Add, &[&lj, &hmt])?;
        let bb = tape.op(Op::LogSoftmax { chunk: b }, &[&bt])?;
        let ids: Rc<[u32]> = hs.iter().map(|&h| lt.house_first[h]).collect::<Vec<_>>().into();
        let ga = tape.op(Op::GatherTarget { ids: ids.clone() }, &[&a])?;
        let gb = tape.op(Op::GatherTarget { ids }, &[&bb])?;
        let na = tape.op(Op::Scale(-1.0), &[&ga])?;
        let term = tape.op(Op::Add, &[&gb, &na])?;
        let w: Vec<f64> = rows.iter().map(|r| if r.house >= 0 { r.weight } else { 0.0 }).collect();
        let t = sum_rows(tape, &term, &w, "attr.w.route", route_w / 8.0)?;
        total = tape.op(Op::Add, &[&total, &t])?;
    }
    Ok(total)
}

pub(crate) fn as_vk<D: Device + 'static>(d: &mut D) -> Option<&mut crate::vk::devtape::VkDevice> {
    (d as &mut dyn std::any::Any).downcast_mut::<crate::vk::devtape::VkDevice>()
}

/// The tape itself when its device is Vulkan (a door that needs the tape and the device together: Body::shadow_bf16)
pub(crate) fn as_vk_tape<D: Device + 'static>(t: &mut crate::core::Tape<D>) -> Option<&mut crate::core::Tape<crate::vk::devtape::VkDevice>> {
    (t as &mut dyn std::any::Any).downcast_mut::<crate::core::Tape<crate::vk::devtape::VkDevice>>()
}

/// The sit mask and AdamW on the device (E1's kernels: keep_unless_new's cut by the device's radix select, the mask, AdamW, the
/// sums zeroed); on any other device the host step.
pub(crate) struct DevAdam {
    st: Vec<Tensor>,
    m: Vec<Tensor>,
    v: Vec<Tensor>,
    claim: Vec<Option<Tensor>>,
    hist: Tensor,
    state: Vec<Tensor>,
    counters: Tensor,
}

impl DevAdam {
    pub(crate) fn new(vk: &mut crate::vk::devtape::VkDevice, sh: &[Vec<usize>], claims: &BTreeMap<String, Vec<bool>>, names: &[String]) -> Result<DevAdam> {
        let mut d = DevAdam {
            st: Vec::new(),
            m: Vec::new(),
            v: Vec::new(),
            claim: Vec::new(),
            hist: vk.alloc("attr.step.hist", &[257], DType::F32, Life::Persistent)?,
            state: Vec::new(),
            counters: vk.alloc("attr.step.counters", &[4 * sh.len().max(1)], DType::F32, Life::Persistent)?,
        };
        for (i, s) in sh.iter().enumerate() {
            let n: usize = s.iter().product();
            d.st.push(vk.alloc(&format!("attr.stepped.{i}"), s, DType::F32, Life::Persistent)?);
            d.state.push(vk.alloc(&format!("attr.step.state.{i}"), &[4], DType::F32, Life::Persistent)?);
            for (dst, nm) in [(&mut d.m, "m"), (&mut d.v, "v")] {
                let t = vk.alloc(&format!("attr.adam-{nm}.{i}"), s, DType::F32, Life::Persistent)?;
                vk.upload(&t, &vec![0.0; n])?;
                dst.push(t);
            }
            d.claim.push(match claims.get(&names[i]) {
                Some(c) => {
                    let words: Vec<u32> = c.chunks(32).map(|ch| ch.iter().enumerate().fold(0u32, |w, (b, &x)| w | ((x as u32) << b))).collect();
                    let t = vk.alloc(&format!("attr.claim.{i}"), &[words.len()], DType::F32, Life::Persistent)?;
                    vk.upload_words(&t, &words)?;
                    Some(t)
                }
                None => None,
            });
        }
        Ok(d)
    }

    pub(crate) fn step(&mut self, vk: &mut crate::vk::devtape::VkDevice, p: &[Tensor], acc: &[Tensor], mode: &Mode, consts: crate::round::adamw::StepConsts) -> Result<()> {
        for i in 0..p.len() {
            let n = acc[i].numel();
            match (mode, self.claim[i].as_ref()) {
                (Mode::KeepUnlessNew { new, .. }, Some(c)) => {
                    vk.rs_kth(&acc[i], sit_mask::top_k(*new, n), &self.hist, &self.state[i])?;
                    vk.rs_mask(&acc[i], &self.st[i], Some(c), &self.state[i], &self.counters, 4 * i as u32, 0.0)?;
                }
                (Mode::Plain { .. }, Some(c)) => {
                    vk.sit_mask(&acc[i], &self.st[i], Some(c), f32::INFINITY, 0.0)?;
                }
                _ => {
                    vk.rs_mask(&acc[i], &self.st[i], None, &self.state[i], &self.counters, 4 * i as u32, 0.0)?;
                }
            }
            vk.sit_adamw(&self.st[i], &p[i], &self.m[i], &self.v[i], consts)?;
            vk.zero_tensor(&acc[i])?;
        }
        Ok(())
    }
}

/// The sit's own loop (see the module's head): batches of `accumulate` rows, the loss on the tape, the step on the device where it
/// is a VkDevice (host otherwise), read home: the loss once an epoch, the val z once an epoch, the heads the pick averages.
pub fn sit_dev<D: Device + 'static>(dev: D, ex: &Export, cfg: &Walk, log: &mut dyn FnMut(&str)) -> Result<Sat> {
    let h = ex.h;
    let sh = shapes(h);
    let mut tape = Tape::new(dev);
    if let Some(vk) = as_vk(&mut tape.dev) {
        vk.record = std::env::var("INCUBATOR_VK_RECORD").as_deref() != Ok("0");
    }
    let mut head: Vec<Vec<f32>> = init_head(ex, cfg)?;
    let mut p = Vec::new();
    for (i, s) in sh.iter().enumerate() {
        p.push(tape.leaf(&format!("attr.{}", NAMES[i]), s, DType::F32, &head[i].iter().map(|&v| v as f64).collect::<Vec<_>>(), Life::Persistent, true)?);
    }
    let mut acc = Vec::new();
    for (i, s) in sh.iter().enumerate() {
        acc.push(tape.dev.alloc(&format!("attr.grad-sum.{}", NAMES[i]), s, DType::F32, Life::Persistent)?);
        tape.dev.upload(&acc[i], &vec![0.0; s.iter().product()])?;
    }
    let lacc = tape.dev.alloc("attr.loss-sum", &[1], DType::F32, Life::Persistent)?;
    tape.dev.upload(&lacc, &[0.0])?;
    let lt = LossTape::new(&mut tape, &ex.route_table, ex.n_house)?;
    let names: Vec<String> = NAMES.iter().map(|n| format!("route_attr.{n}")).collect();
    let params: Vec<sit_mask::Param> = (0..6).map(|i| sit_mask::Param { name: &names[i], shape: &sh[i], data: &ex.keep[i], trainable: true }).collect();
    let loaded: HashSet<String> = names.iter().cloned().collect();
    let claims = sit_mask::build(&cfg.mode, &params, &loaded);
    let claimed: usize = claims.values().map(|c| c.iter().filter(|&&b| b).count()).sum();
    let total: usize = sh.iter().map(|s| s.iter().product::<usize>()).sum();
    log(&format!("sit_mask={:?} tensors={} keep_claim={claimed}/{total} frac={:.3}", cfg.mode, claims.len(), claimed as f64 / total as f64));
    let mut opt = AdamW::with_weight_decay(&sh.iter().map(|s| s.iter().product()).collect::<Vec<usize>>(), cfg.wd);
    opt.form = cfg.adam_form;
    let mut dstep = match as_vk(&mut tape.dev) {
        Some(vk) if std::env::var("INCUBATOR_SIT_STEP").as_deref() != Ok("host") => Some(DevAdam::new(vk, &sh, &claims, &names)?),
        _ => None,
    };
    let fit: Vec<usize> = (0..ex.rows.len()).filter(|&i| ex.rows[i].fit).collect();
    let mut rng = ChaCha20Rng::seed_from_u64(cfg.seed.rem_euclid(1 << 62) as u64 * 1_000_003 + 7);
    let keep_p = 1.0 - cfg.drop;
    let scale = (1.0 / keep_p) as f32;
    let mut picker = PickState::new(cfg.pick, cfg.epochs);
    let mut epochs = Vec::new();
    let t0 = std::time::Instant::now();
    let mut steps = 0usize;
    for ep in 1..=cfg.epochs {
        let order = crate::keep::order::shuffled(fit.len(), cfg.seed, ep as u64);
        for chunk in order.chunks(cfg.accumulate) {
            let mut x = Vec::with_capacity(chunk.len() * h);
            let mut rows = Vec::with_capacity(chunk.len());
            for &oi in chunk {
                let i = fit[oi];
                rows.push(&ex.rows[i]);
                let with_kind = draw(&mut rng) < 0.5;
                let mut xi = zscore(if with_kind { &ex.feat_kind[i] } else { &ex.feat_bare[i] }, &ex.mu, &ex.sd);
                if cfg.drop > 0.0 {
                    for v in xi.iter_mut() {
                        *v = if draw(&mut rng) < keep_p { *v * scale } else { 0.0 };
                    }
                }
                x.extend(xi.iter().map(|&v| v as f64));
            }
            let xt = tape.input("attr.x", &[rows.len(), h], DType::F32, &x)?;
            let z = pair::logits(&mut tape, &p, &xt)?;
            let l = batch_loss(&mut tape, &z, &rows, &lt, cfg.route_w)?;
            tape.dev.backward(&Op::Add, &[&lacc, &l], &l, &[Some(&lacc), None])?;
            tape.backward(&l, None)?;
            for (j, t) in p.iter().enumerate() {
                if let Some(g) = tape.grad(t) {
                    tape.dev.backward(&Op::Add, &[&acc[j], &g], &g, &[Some(&acc[j]), None])?;
                }
            }
            tape.end_step()?;
            if let Some(vk) = as_vk(&mut tape.dev) {
                vk.settle()?;
            }
            match (&mut dstep, as_vk(&mut tape.dev)) {
                (Some(ds), Some(vk)) => {
                    let c = opt.next_consts(cfg.lr);
                    ds.step(vk, &p, &acc, &cfg.mode, c)?;
                    vk.settle()?; // the step's temporaries go back to the arena, as the pair walk settles each row
                }
                _ => step(&mut tape, &p, &mut head, &mut opt, &acc, cfg, &claims, &names)?,
            }
            steps += 1;
        }
        let loss_sum = tape.read(&lacc)?[0];
        tape.dev.upload(&lacc, &[0.0])?;
        let (acc_v, bal) = val_read_batched(&mut tape, &p, ex)?;
        let line = format!("attr epoch {ep} loss {:.4} val_route_acc {acc_v:.3} val_route_bal {bal:.3} ({:.1} s)", loss_sum * 8.0 / fit.len().max(1) as f64, t0.elapsed().as_secs_f64());
        log(&line);
        epochs.push(json!({"epoch": ep, "loss": loss_sum * 8.0 / fit.len().max(1) as f64, "val_route_acc": acc_v, "val_route_bal": bal}));
        picker.observe(ep, acc_v, bal, || p.iter().map(|t| Ok(tape.read(t)?)).collect())?;
    }
    let (picked, pick) = picker.finish(|| p.iter().map(|t| Ok(tape.read(t)?.iter().map(|&v| v as f32).collect())).collect())?;
    head = picked;
    for (t, w) in p.iter().zip(&head) {
        tape.dev.upload(t, &w.iter().map(|&v| v as f64).collect::<Vec<_>>())?;
    }
    let (acc_v, bal) = val_read_batched(&mut tape, &p, ex)?;
    let wall = t0.elapsed().as_secs_f64();
    log(&format!("attr pick {pick} val_route_acc {acc_v:.3} val_route_bal {bal:.3} steps {steps} wall {wall:.1} s step {}", if dstep.is_some() { "device" } else { "host" }));
    let sheet = json!({
        "schema": "nano.route_attr.rust-sit.v1", "loop": "sit_dev (batched, loss on the tape)", "step": if dstep.is_some() { "device" } else { "host" },
        "seed": cfg.seed, "epochs": cfg.epochs, "lr": cfg.lr, "wd": cfg.wd, "drop": cfg.drop,
        "route_w": cfg.route_w, "accumulate": cfg.accumulate, "mask": format!("{:?}", cfg.mode), "fresh_head": cfg.fresh_head, "keep_claim": [claimed, total],
        "adam_form": format!("{:?}", cfg.adam_form), "fit": fit.len(), "val": ex.rows.len() - fit.len(), "pick": pick,
        "val_route_acc": acc_v, "val_route_bal": bal, "steps": steps, "wall_s": wall, "per_epoch": epochs,
        "export_keep": ex.meta["keep"], "export_profile": ex.meta["profile"], "rng": "ChaCha20 (the sit's own; never torch's draws)",
    });
    Ok(Sat { head, sheet })
}

/// The val read in one batch (the bare request, no dropout): accuracy and balanced accuracy of the profile route of the argmax.
fn val_read_batched<D: Device + 'static>(tape: &mut Tape<D>, p: &[Tensor], ex: &Export) -> Result<(f64, f64)> {
    let val: Vec<usize> = (0..ex.rows.len()).filter(|&i| !ex.rows[i].fit).collect();
    if val.is_empty() {
        return Ok((0.0, 0.0));
    }
    let mut x = Vec::with_capacity(val.len() * ex.h);
    for &i in &val {
        x.extend(zscore(&ex.feat_bare[i], &ex.mu, &ex.sd).iter().map(|&v| v as f64));
    }
    let xt = tape.input("attr.xval", &[val.len(), ex.h], DType::F32, &x)?;
    let z = pair::logits(tape, p, &xt)?;
    let zv = tape.read(&z)?;
    tape.end_step()?;
    let (mut hit, mut rec) = (0usize, BTreeMap::<i64, (usize, usize)>::new());
    for (j, &i) in val.iter().enumerate() {
        let r = &ex.rows[i];
        let ok = ex.argmax_table[argmax_combo(&zv[j * OUT..(j + 1) * OUT])] == r.label;
        hit += ok as usize;
        let e = rec.entry(r.label).or_default();
        e.0 += ok as usize;
        e.1 += 1;
    }
    let bal = rec.values().map(|(a, b)| *a as f64 / *b as f64).sum::<f64>() / rec.len().max(1) as f64;
    Ok((hit as f64 / val.len() as f64, bal))
}

#[allow(clippy::too_many_arguments)]
fn step<D: Device + 'static>(
    tape: &mut Tape<D>,
    p: &[Tensor],
    head: &mut [Vec<f32>],
    opt: &mut AdamW,
    acc: &[Tensor],
    cfg: &Walk,
    claims: &BTreeMap<String, Vec<bool>>,
    names: &[String],
) -> Result<()> {
    let mut grads: Vec<Vec<f32>> = acc.iter().map(|a| Ok(tape.read(a)?.iter().map(|&v| v as f32).collect())).collect::<Result<_>>()?;
    for (g, n) in grads.iter_mut().zip(names) {
        if let Some(c) = claims.get(n) {
            sit_mask::apply(&cfg.mode, c, g);
        }
    }
    {
        let mut ws: Vec<&mut [f32]> = head.iter_mut().map(|v| v.as_mut_slice()).collect();
        let gs: Vec<&[f32]> = grads.iter().map(|g| g.as_slice()).collect();
        opt.step(&mut ws, &gs, cfg.lr);
    }
    for (t, w) in p.iter().zip(head.iter()) {
        tape.dev.upload(t, &w.iter().map(|&v| v as f64).collect::<Vec<_>>())?;
    }
    for a in acc {
        tape.dev.upload(a, &vec![0.0; a.numel()])?;
    }
    Ok(())
}

/// The sat head as safetensors (route_attr.* f32 and route_attr_on = 1), for the Python reference.
pub fn write_head(path: &Path, h: usize, head: &[Vec<f32>], sheet: &Value) -> Result<()> {
    let sh = shapes(h);
    let mut entries: Vec<(String, Vec<usize>, Vec<f32>)> = (0..6).map(|i| (format!("route_attr.{}", NAMES[i]), sh[i].clone(), head[i].clone())).collect();
    entries.push(("route_attr_on".into(), vec![1], vec![1.0]));
    write_entries(path, &entries, sheet)
}

/// f32 tensors by name as one safetensors file, the sheet in its metadata.
pub fn write_entries(path: &Path, entries: &[(String, Vec<usize>, Vec<f32>)], sheet: &Value) -> Result<()> {
    let mut header = serde_json::Map::new();
    header.insert("__metadata__".into(), json!({"sheet": sheet.to_string()}));
    let mut off = 0usize;
    for (n, s, d) in entries {
        if s.iter().product::<usize>() != d.len() {
            bail!("{n}: {} values for {s:?}", d.len());
        }
        header.insert(n.clone(), json!({"dtype": "F32", "shape": s, "data_offsets": [off, off + 4 * d.len()]}));
        off += 4 * d.len();
    }
    let mut hb = serde_json::to_vec(&Value::Object(header))?;
    while hb.len() % 8 != 0 {
        hb.push(b' ');
    }
    let mut f = std::io::BufWriter::new(std::fs::File::create(path).with_context(|| format!("create {}", path.display()))?);
    f.write_all(&(hb.len() as u64).to_le_bytes())?;
    f.write_all(&hb)?;
    for (_, _, d) in entries {
        for v in d {
            f.write_all(&v.to_le_bytes())?;
        }
    }
    f.flush()?;
    Ok(())
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::cpu::CpuDevice;

    pub(crate) fn table_mod(n: usize) -> Vec<i64> {
        (0..COMBOS).map(|c| if c % 11 == 0 { -1 } else { (c % n) as i64 }).collect()
    }

    /// route_logp's grad against central differences of its own value
    #[test]
    fn route_logp_grad_is_its_value_differentiated() {
        let z: Vec<f64> = (0..OUT).map(|i| ((i * 37 % 13) as f64 - 6.0) / 4.0).collect();
        let t = table_mod(4);
        for h in 0..4 {
            let (_, d) = route_logp(&z, &t, 4, Some(h));
            let d = d.unwrap();
            for i in 0..OUT {
                let e = 1e-6;
                let mut a = z.clone();
                a[i] += e;
                let mut b = z.clone();
                b[i] -= e;
                let num = (-route_logp(&a, &t, 4, None).0[h] + route_logp(&b, &t, 4, None).0[h]) / (2.0 * e);
                assert!((num - d[i]).abs() < 1e-6, "h {h} z{i}: numeric {num} analytic {}", d[i]);
            }
        }
    }

    /// the Python reference (f64, autograd) on the same z and table: the value and d(-log p(2))/dz
    #[test]
    fn route_logp_reads_as_torch() {
        let z: Vec<f64> = (0..OUT).map(|i| ((i * 37 % 13) as f64 - 6.0) / 4.0).collect();
        let want_lp = [-1.1328398116779006, -1.6134971848718822, -1.2246304715190173, -1.6883364733403154];
        let want_d = [
            -0.0033386745290381447, -0.005143274445556099, -0.01383915324408045, 0.022321102218674692, -0.02262425718696743,
            -0.004871586018697253, -0.004724326830108742, 0.032220170035773425, 0.04590739116671914, -0.08516275661961249,
            0.03925536545289337, -0.017050037046405134, 0.006416735649244966, -0.009672947982311214, 0.08452207507343355,
            -0.04850835971507267, 0.01772306123521094, -0.033430527214100426, -0.38401652364878286, 0.3840165236487829,
        ];
        let (lp, d) = route_logp(&z, &table_mod(4), 4, Some(2));
        for (a, b) in lp.iter().zip(want_lp) {
            assert!((a - b).abs() < 1e-12, "logp {a} vs torch {b}");
        }
        for (a, b) in d.unwrap().iter().zip(want_d) {
            assert!((a - b).abs() < 1e-12, "grad {a} vs torch {b}");
        }
    }

    /// p(model) sums to one over the routed models and is the joint's mass (uniform logits: each model's share of the valid combos)
    #[test]
    fn route_logp_is_the_joint_through_the_table() {
        let t = table_mod(3);
        let (lp, _) = route_logp(&[0.0; OUT], &t, 3, None);
        let p: Vec<f64> = lp.iter().map(|v| v.exp()).collect();
        assert!((p.iter().sum::<f64>() - 1.0).abs() < 1e-12);
        let valid = t.iter().filter(|&&v| v >= 0).count() as f64;
        for m in 0..3 {
            let share = t.iter().filter(|&&v| v == m as i64).count() as f64 / valid;
            assert!((p[m] - share).abs() < 1e-12);
        }
    }

    /// the row loss's dL/dz against central differences, groups masked by agree and the route term on
    #[test]
    fn row_loss_grad_is_its_value_differentiated() {
        let z: Vec<f64> = (0..OUT).map(|i| ((i * 29 % 17) as f64 - 8.0) / 5.0).collect();
        let t = table_mod(4);
        let r = Row { id: "x".into(), fit: true, targets: [1, 3, 2, 6, 0], agree: Some([true, false, true, true, false]), label: 0, house: 2, weight: 1.0 };
        let (_, d) = row_loss(&z, &r, 0.5, &t, 4);
        for i in 0..OUT {
            let e = 1e-6;
            let mut a = z.clone();
            a[i] += e;
            let mut b = z.clone();
            b[i] -= e;
            let num = (row_loss(&a, &r, 0.5, &t, 4).0 - row_loss(&b, &r, 0.5, &t, 4).0) / (2.0 * e);
            assert!((num - d[i]).abs() < 1e-6, "z{i}: numeric {num} analytic {}", d[i]);
        }
    }

    /// the tape's batched loss is the host's row_loss summed over the rows: value and dL/dz, groups masked and the route on
    #[test]
    fn batch_loss_on_the_tape_is_the_hosts() {
        let table = table_mod(4);
        let mut tape = Tape::new(CpuDevice::<f32>::new());
        let lt = LossTape::new(&mut tape, &table, 4).unwrap();
        let rows = vec![
            Row { id: "a".into(), fit: true, targets: [1, 3, 2, 6, 0], agree: Some([true, false, true, true, false]), label: 0, house: 2, weight: 1.0 },
            Row { id: "b".into(), fit: true, targets: [0, 0, 1, 2, 1], agree: None, label: 1, house: 0, weight: 1.0 },
            Row { id: "c".into(), fit: true, targets: [3, 2, 0, 4, 1], agree: None, label: 1, house: -1, weight: 1.0 },
        ];
        let zv: Vec<f64> = (0..3 * OUT).map(|i| ((i * 29 % 17) as f64 - 8.0) / 5.0).collect();
        let z = tape.leaf("z", &[3, OUT], DType::F32, &zv, Life::Persistent, true).unwrap();
        let refs: Vec<&Row> = rows.iter().collect();
        let l = batch_loss(&mut tape, &z, &refs, &lt, 0.5).unwrap();
        let got = tape.read(&l).unwrap()[0];
        tape.backward(&l, None).unwrap();
        let g = tape.read(&tape.grad(&z).unwrap()).unwrap();
        let mut want = 0.0;
        for (j, r) in rows.iter().enumerate() {
            let zf: Vec<f64> = zv[j * OUT..(j + 1) * OUT].iter().map(|&v| v as f32 as f64).collect();
            let (lv, d) = row_loss(&zf, r, 0.5, &table, 4);
            want += lv;
            for i in 0..OUT {
                assert!((g[j * OUT + i] - d[i]).abs() < 2e-5, "row {j} z{i}: tape {} host {}", g[j * OUT + i], d[i]);
            }
        }
        assert!((got - want).abs() < 1e-4 * want.abs().max(1.0), "loss tape {got} host {want}");
    }

    /// the sit's own loop on the CPU tape: learns, one seed one head, another seed parts; the same mask claim as the reference
    #[test]
    fn sit_dev_learns_and_repeats() {
        let ex = tiny_export(80, 16);
        let cfg = Walk { epochs: 6, lr: 3e-3, route_w: 0.25, ..Walk::default() };
        let a = sit_dev(CpuDevice::<f32>::new(), &ex, &cfg, &mut |_| {}).unwrap();
        let b = sit_dev(CpuDevice::<f32>::new(), &ex, &cfg, &mut |_| {}).unwrap();
        assert_eq!(a.head, b.head);
        let c = sit_dev(CpuDevice::<f32>::new(), &ex, &Walk { seed: 1, ..cfg.clone() }, &mut |_| {}).unwrap();
        assert_ne!(a.head, c.head);
        let l: Vec<f64> = a.sheet["per_epoch"].as_array().unwrap().iter().map(|e| e["loss"].as_f64().unwrap()).collect();
        assert!(l.last().unwrap() < &l[0], "loss falls: {l:?}");
        let r = sit(CpuDevice::<f32>::new(), &ex, &cfg, &mut |_| {}).unwrap();
        assert_eq!(a.sheet["keep_claim"], r.sheet["keep_claim"]);
    }

    /// the device step (E1's kernels) against the host step on the same batches: the discrete GPU where one is present
    #[test]
    #[ignore = "SKIPPED (not run): opens a Vulkan device; run with -- --include-ignored where one is present"]
    fn sit_dev_on_the_device_reads_as_the_host_step() {
        let ex = tiny_export(80, 16);
        let cfg = Walk { epochs: 2, lr: 3e-3, route_w: 0.25, pick: AttrPick::Last, ..Walk::default() };
        let Some(dev) = crate::vk::devtape::VkDevice::for_test("sit_dev_on_the_device", 1 << 24, 1 << 24) else { return };
        let d = sit_dev(dev, &ex, &cfg, &mut |s| eprintln!("{s}")).unwrap();
        let hst = sit_dev(CpuDevice::<f32>::new(), &ex, &cfg, &mut |_| {}).unwrap();
        let worst = d.head.iter().zip(&hst.head).flat_map(|(a, b)| a.iter().zip(b).map(|(x, y)| (x - y).abs())).fold(0.0f32, f32::max);
        eprintln!("device vs host step after 2 epochs: max |dw| {worst}");
        assert!(worst < 1e-3, "{worst}");
    }

    /// a row's weight scales its whole loss and dL/dz (F1's title rows weighted beside the brief rows)
    #[test]
    fn a_row_weight_scales_its_loss_and_grad() {
        let z: Vec<f64> = (0..OUT).map(|i| ((i * 29 % 17) as f64 - 8.0) / 5.0).collect();
        let t = table_mod(4);
        let r1 = Row { id: "x".into(), fit: true, targets: [1, 3, 2, 6, 0], agree: None, label: 0, house: 2, weight: 1.0 };
        let r2 = Row { weight: 2.0, ..r1.clone() };
        let (l1, d1) = row_loss(&z, &r1, 0.5, &t, 4);
        let (l2, d2) = row_loss(&z, &r2, 0.5, &t, 4);
        assert!((l2 - 2.0 * l1).abs() < 1e-12);
        assert!(d1.iter().zip(&d2).all(|(a, b)| (b - 2.0 * a).abs() < 1e-12));
    }

    #[test]
    fn argmax_combo_is_c_order() {
        let mut z = vec![0.0; OUT];
        z[3] = 1.0; // depth 3
        z[5] = 1.0; // stakes 1
        z[10] = 1.0; // horizon 2
        z[11 + 4] = 1.0; // domain 4
        z[19] = 1.0; // bulk 1
        assert_eq!(argmax_combo(&z), (((3 * 4 + 1) * 3 + 2) * 7 + 4) * 2 + 1);
    }

    pub(crate) fn tiny_export(n: usize, h: usize) -> Export {
        let mut s = 1u64;
        let mut nx = || {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((s >> 33) as f64 / (1u64 << 31) as f64 - 0.5) as f32
        };
        let rows: Vec<Row> = (0..n)
            .map(|i| Row { id: format!("r{i}"), fit: i % 5 != 0, targets: [i % 4, (i / 2) % 4, i % 3, i % 7, i % 2], agree: None, label: (i % 3) as i64, house: (i % 4) as i64, weight: 1.0 })
            .collect();
        // features that carry the targets, so a walk can learn them
        let feat: Vec<Vec<f32>> = rows.iter().map(|r| (0..h).map(|j| nx() + if j < 5 { r.targets[j] as f32 } else { 0.0 }).collect()).collect();
        let sh = shapes(h);
        let mut keep: Vec<Vec<f32>> = sh.iter().map(|s| (0..s.iter().product::<usize>()).map(|_| nx() * 0.2).collect()).collect();
        keep[0] = vec![1.0; h];
        keep[1] = vec![0.0; h];
        Export {
            h,
            feat_kind: feat.clone(),
            feat_bare: feat,
            rows,
            mu: vec![0.0; h],
            sd: vec![1.0; h],
            keep,
            route_table: table_mod(4),
            argmax_table: (0..COMBOS).map(|c| (c % 3) as i64).collect(),
            n_house: 4,
            labels: vec!["a".into(), "b".into(), "c".into()],
            meta: json!({}),
            ids_bare: Vec::new(),
            ids_kind: Vec::new(),
        }
    }

    /// a sit on the CPU tape: the loss falls, the same seed repeats bit for bit, another seed parts, and the masked
    /// keep_unless_new claims the keep's strongest quarter
    #[test]
    fn a_sit_learns_repeats_and_parts_by_seed() {
        let ex = tiny_export(80, 16);
        let cfg = Walk { epochs: 6, lr: 3e-3, route_w: 0.25, ..Walk::default() };
        let mut lines = Vec::new();
        let a = sit(CpuDevice::<f32>::new(), &ex, &cfg, &mut |s| lines.push(s.to_string())).unwrap();
        let b = sit(CpuDevice::<f32>::new(), &ex, &cfg, &mut |_| {}).unwrap();
        assert_eq!(a.head, b.head, "one seed, one head");
        let c = sit(CpuDevice::<f32>::new(), &ex, &Walk { seed: 1, ..cfg.clone() }, &mut |_| {}).unwrap();
        assert_ne!(a.head, c.head, "another seed parts");
        let l: Vec<f64> = a.sheet["per_epoch"].as_array().unwrap().iter().map(|e| e["loss"].as_f64().unwrap()).collect();
        assert!(l.last().unwrap() < &l[0], "loss falls: {l:?}");
        assert!(lines[0].contains("keep_claim="), "{}", lines[0]);
        let claim = a.sheet["keep_claim"].as_array().unwrap();
        let frac = claim[0].as_f64().unwrap() / claim[1].as_f64().unwrap();
        assert!((frac - 0.25).abs() < 0.02, "claim {frac}");
    }

    /// what the mask claims barely moves under keep_unless_new and a plain mask holds it exactly
    #[test]
    fn a_plain_mask_holds_the_keeps_claim_whole() {
        let ex = tiny_export(40, 16);
        let cfg = Walk { epochs: 2, lr: 1e-2, mode: Mode::Plain { density: 0.5 }, pick: AttrPick::Last, ..Walk::default() };
        let sat = sit(CpuDevice::<f32>::new(), &ex, &cfg, &mut |_| {}).unwrap();
        let names: Vec<String> = NAMES.iter().map(|n| format!("route_attr.{n}")).collect();
        let sh = shapes(16);
        let params: Vec<sit_mask::Param> = (0..6).map(|i| sit_mask::Param { name: &names[i], shape: &sh[i], data: &ex.keep[i], trainable: true }).collect();
        let claims = sit_mask::build(&cfg.mode, &params, &names.iter().cloned().collect());
        let mut held = 0;
        for (i, n) in names.iter().enumerate() {
            let Some(c) = claims.get(n) else { continue };
            for j in 0..c.len() {
                if c[j] {
                    assert_eq!(sat.head[i][j].to_bits(), ex.keep[i][j].to_bits(), "{n}[{j}] claimed and moved");
                    held += 1;
                }
            }
        }
        assert!(held > 0);
    }

    #[test]
    fn the_head_file_is_safetensors_the_reader_reads() {
        let ex = tiny_export(10, 8);
        let d = tempdir();
        let p = d.join("head.safetensors");
        write_head(&p, 8, &ex.keep, &json!({"a": 1})).unwrap();
        let t = tensors::read(&p).unwrap();
        for (i, n) in NAMES.iter().enumerate() {
            assert_eq!(tensors::get(&t, &format!("route_attr.{n}")).unwrap().f32(), ex.keep[i]);
        }
        assert_eq!(tensors::get(&t, "route_attr_on").unwrap().data, vec![1.0]);
        std::fs::remove_dir_all(d).ok();
    }

    fn tempdir() -> std::path::PathBuf {
        let d = std::env::temp_dir().join(format!("nano-attr-{}-{}", std::process::id(), std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos()));
        std::fs::create_dir_all(&d).unwrap();
        d
    }
}
