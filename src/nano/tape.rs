//! A sit's tape replayed: what its torch sit saw (the Python reference, written under NANO_ROUTE_TAPE) walked again
//! through [`pair::walk_with`] on any device, and every row and step held against what torch read.
//!
//! ```text
//!   tape.json ......... hidden, params, tie, claimed, hyper (lr, wd, drop, smooth, epochs, loss: tier | minds), accumulate, loss_scale, drop_scale,
//!                       mask_env (the sit's NANO_SIT_* as the door read them), rows [{epoch, req, menu, target, loss, drop, hit}],
//!                       steps [{after_row, epoch, no_grad, w {name: fp}, grad {name: fp}, zeroed {name: n}}],
//!                       epochs [{epoch, val_*, last_step}], pick {best_epoch, ...}; fp = [sum, sum of squares, max |v|] in f64
//!   tape.safetensors .. feats [N, h] (every cached text's pooled feature), mu, sd, w0.*, keep.*, claim.*, drop (the rows' masks,
//!                       packed big-endian), z (the rows' logits, concatenated), step{s}.w.* and step{s}.grad.* (the first
//!                       steps whole), epoch{e}.w.* (some epochs' ends whole), best.* (the head the sit kept)
//! ```
//!
//! The replay builds its own claims from the keep (held exactly to the door's) and its own mask each step; the epoch pick
//! is the door's (the val read is not walked here), and the head at that epoch's end is held to the head the sit kept.
//! The output bias is a null direction of the softmax (pair.rs, NULL): its grad is float noise on both sides, so it is
//! held as a bounded drift, never to the other tensors' bars.

use std::collections::{BTreeMap, HashSet};
use std::path::Path;

use anyhow::{bail, ensure, Context, Result};
use serde_json::Value;

use super::pair::{self, Head, Row, StepView, Walk};
use super::sit_mask::{self, Mode, Param};
use super::tensors::{self, T64};
use crate::core::Device;

/// The worst of each read, with where it was.
#[derive(Clone, Debug, Default)]
pub struct Report {
    pub rows: usize,
    pub steps: usize,
    pub features: usize,
    pub claims_equal: bool,
    pub z_rel: (f64, usize),
    pub loss_abs: (f64, usize),
    pub grad_rel: (f64, String),
    pub param_rel: (f64, String),
    pub fp_rel: (f64, String),
    pub epoch_rel: (f64, String),
    pub best_rel: f64,
    pub best_epoch: usize,
    pub zeroed: (usize, usize, String),
    pub bias_drift: f64,
    /// the loss held through the logits (the `loss_lip` bar): each row's |d loss| over what its logits' own difference allows,
    /// loss_scale * 2 * max |d z| centred (the smoothed cross entropy is 2-Lipschitz in max-norm: its grad p - y sums to 1 in
    /// |.| on each side) plus 4 f32 ulps of the loss's own rounding; and |d loss| over |loss| beside it, a read
    pub loss_lip: (f64, usize),
    pub loss_rel: (f64, usize),
    /// a tensor born all zero in a span from its birth (the LayerNorm's bias, the tie's B=0 halves) read against lr, never its
    /// own largest value (the `born_lr` bar): worst max |d w| / lr at a whole step, with where
    pub born_lr: (f64, String),
    pub secs: f64,
    /// NANO_TAPE_STOP_AFTER cut the walk short: an instrument read, never a verdict
    pub stopped: bool,
    /// a replay with keep_unless_new re-cut (NANO_TAPE_MUTATE_NEW_DENSITY or a test): an instrument, so hold never reads it green
    pub mutated: bool,
    /// the walk's span: "whole", or a segment re-seated at a held epoch end ("epochs 6..6 from epoch 5's end")
    pub span: String,
    /// the picked epoch's end fell inside the span, so the kept head was read
    pub best_read: bool,
    /// the tie record (SitTape.TIE_BAND): its band, torch's decisions adopted, how many were not ours, our near-cut elements
    /// the record did not hold, and the most of each in one step (with where)
    pub tie_band: f64,
    pub ties_adopted: usize,
    pub ties_flipped: usize,
    pub ties_outside: usize,
    pub tie_step_most: (usize, String),
    pub outside_step_most: (usize, String),
    /// where the walk first parts from torch: the first step whose masked count differs, whose fingerprint passes 1e-4, and
    /// with an element of ours near our cut outside the record (with its distance from the cut)
    pub first_zeroed: Option<String>,
    /// the most of torch's recorded decisions that were not ours in one step, with where
    pub flipped_step_most: (usize, String),
    /// each tensor's worst masked-count gap in a step (ours against torch's), by name
    pub zeroed_by: BTreeMap<String, usize>,
    pub first_fp: Option<String>,
    pub first_outside: Option<String>,
}

impl Report {
    pub fn lines(&self) -> String {
        format!(
            "route tape replay ({}): {} rows, {} steps, {} features, {:.1}s\n  claims equal {}\n  logits (centred) worst rel {:e} (row {})\n  \
             loss worst |d| {:e} (row {})\n  whole steps: grad worst rel {:e} ({}), param worst rel {:e} ({})\n  every step's \
             fingerprint worst rel {:e} ({})\n  whole epoch ends worst rel {:e} ({})\n  the kept head (epoch {}) rel {:e}\n  masked \
             count: {} steps differ, worst {} ({})\n  output bias worst |w| {:e}\n  ties (band {:e}): {} adopted, {} not ours, \
             {} outside the record; most adopted in a step {} ({}), most outside {} ({}), most not ours {} ({})\n  masked count \
             worst by tensor {:?}\n  first parted: masked count {} · \
             fingerprint over 1e-4 {} · outside the record {}\n  loss through the logits worst {:.3} of its bound (row {}), \
             over |loss| worst {:e} (row {}) · born at zero: worst |d w| {:e} lr ({})",
            self.span, self.rows, self.steps, self.features, self.secs, self.claims_equal, self.z_rel.0, self.z_rel.1, self.loss_abs.0,
            self.loss_abs.1, self.grad_rel.0, self.grad_rel.1, self.param_rel.0, self.param_rel.1, self.fp_rel.0, self.fp_rel.1,
            self.epoch_rel.0, self.epoch_rel.1, self.best_epoch, self.best_rel, self.zeroed.0, self.zeroed.1, self.zeroed.2,
            self.bias_drift,
            self.tie_band,
            self.ties_adopted,
            self.ties_flipped,
            self.ties_outside,
            self.tie_step_most.0,
            self.tie_step_most.1,
            self.outside_step_most.0,
            self.outside_step_most.1,
            self.flipped_step_most.0,
            self.flipped_step_most.1,
            self.zeroed_by,
            self.first_zeroed.as_deref().unwrap_or("never"),
            self.first_fp.as_deref().unwrap_or("never"),
            self.first_outside.as_deref().unwrap_or("never"),
            self.loss_lip.0,
            self.loss_lip.1,
            self.loss_rel.0,
            self.loss_rel.1,
            self.born_lr.0,
            self.born_lr.1
        )
    }
}

/// max |a - b| over the reference's own largest value (floor 1e-6), the crate's parity read
pub fn rel(a: &[f32], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len(), "lengths differ");
    let scale = b.iter().fold(0.0f64, |m, v| m.max(v.abs())).max(1e-6);
    a.iter().zip(b).fold(0.0f64, |m, (x, y)| m.max((*x as f64 - y).abs())) / scale
}

/// The softmax over a menu is blind to a shift of every logit: read centred, over the logits' own size.
fn shift_free(ours: &[f32], torch: &[f64]) -> f64 {
    let c = |v: Vec<f64>| -> Vec<f64> {
        let m = v.iter().sum::<f64>() / v.len() as f64;
        v.into_iter().map(|x| x - m).collect()
    };
    let (a, b) = (c(ours.iter().map(|&v| v as f64).collect()), c(torch.to_vec()));
    let d = a.iter().zip(&b).fold(0.0f64, |m, (x, y)| m.max((x - y).abs()));
    d / torch.iter().fold(0.0f64, |m, v| m.max(v.abs())).max(1e-6)
}

/// [sum, sum of squares, max |v|] in f64, as the tape writes them
pub fn fingerprint(v: &[f32]) -> [f64; 3] {
    v.iter().fold([0.0, 0.0, 0.0], |[s, q, m], &x| {
        let x = x as f64;
        [s + x, q + x * x, m.max(x.abs())]
    })
}

/// Ours against the tape's fingerprint: the sum over the tensor's norm, the sum of squares and the max each relative.
fn fp_rel(ours: [f64; 3], torch: &Value) -> f64 {
    let t: Vec<f64> = torch.as_array().map(|a| a.iter().filter_map(Value::as_f64).collect()).unwrap_or_default();
    if t.len() != 3 {
        return f64::INFINITY;
    }
    let norm = t[1].sqrt().max(1e-12);
    ((ours[0] - t[0]).abs() / norm).max((ours[1] - t[1]).abs() / t[1].max(1e-12)).max((ours[2] - t[2]).abs() / t[2].max(1e-12))
}

fn unpack_bits(bytes: &[f64], from: usize, n: usize) -> Vec<bool> {
    (from..from + n).map(|i| (bytes[i / 8] as u8) >> (7 - (i % 8)) & 1 == 1).collect()
}

fn get<'a>(t: &'a BTreeMap<String, T64>, k: &str) -> Result<&'a T64> {
    tensors::get(t, k)
}

/// Replay the tape in `dir` on `dev`, whole.
pub fn replay<D: Device + 'static>(dir: &Path, dev: D) -> Result<Report> {
    let meta: Value = serde_json::from_str(&std::fs::read_to_string(dir.join("tape.json")).context("tape.json")?)?;
    let t = tensors::read(&dir.join("tape.safetensors"))?;
    replay_span(&meta, &t, dev, 0, None)
}

/// The tape's segments: birth, then each epoch end it holds whole with AdamW's state beside it (SitTape records epoch{e}.m/.v
/// and adam_step there). Each is re-seated as torch stood and walks `len` epochs.
pub fn segments(meta: &Value, t: &BTreeMap<String, T64>) -> Vec<usize> {
    let mut out = vec![0];
    for e in meta["epochs"].as_array().into_iter().flatten() {
        let ep = e["epoch"].as_u64().unwrap_or(0) as usize;
        let last = meta["hyper"]["epochs"].as_u64().unwrap_or(0) as usize;
        if e.get("adam_step").is_some() && ep < last && t.contains_key(&format!("epoch{ep}.m.0.weight")) {
            out.push(ep);
        }
    }
    out
}

/// Read a tape once for many walks: (tape.json, tape.safetensors).
pub fn read(dir: &Path) -> Result<(Value, BTreeMap<String, T64>)> {
    let meta: Value = serde_json::from_str(&std::fs::read_to_string(dir.join("tape.json")).context("tape.json")?)?;
    Ok((meta, tensors::read(&dir.join("tape.safetensors"))?))
}

/// Replay `len` epochs (None: to the end) from epoch `from`'s end (0: its birth), re-seated as torch stood there: the head
/// from epoch{from}.w, AdamW's moments and step from epoch{from}.m/.v and adam_step, the tie record from that step on. Every
/// row and step in the span is held to the tape as the whole replay holds them.
pub fn replay_span<D: Device + 'static>(meta: &Value, t: &BTreeMap<String, T64>, dev: D, from: usize, len: Option<usize>) -> Result<Report> {
    let mutate = std::env::var("NANO_TAPE_MUTATE_NEW_DENSITY").ok().and_then(|v| v.parse::<f64>().ok());
    replay_span_cut(meta, t, dev, from, len, mutate)
}

/// [`replay_span`] with keep_unless_new re-cut at `mutate` (the new density) in place of the sit's: the mutation instrument, a
/// read that must go red, never a sit (NANO_TAPE_MUTATE_NEW_DENSITY names it to the walk; a test names it here).
pub fn replay_span_cut<D: Device + 'static>(
    meta: &Value,
    t: &BTreeMap<String, T64>,
    dev: D,
    from: usize,
    len: Option<usize>,
    mutate: Option<f64>,
) -> Result<Report> {
    let t0 = std::time::Instant::now();
    ensure!(meta["schema"] == "nano.route_sit_tape.v1", "a tape of schema {}", meta["schema"]);
    if let Some(vk) = (&dev as &dyn std::any::Any).downcast_ref::<crate::vk::devtape::VkDevice>() {
        vk.refuse_flushed_subnormals("the route tape replay")?;
    }
    let h = meta["hidden"].as_u64().context("hidden")? as usize;
    let names: Vec<String> = serde_json::from_value(meta["params"].clone())?;
    ensure!(names == pair::NAMES.to_vec(), "the head's tensors, in torch's order: {names:?}");
    let feats = get(&t, "feats")?;
    ensure!(feats.shape.len() == 2 && feats.shape[1] == h, "feats {:?} at hidden {h}", feats.shape);
    let feats: Vec<Vec<f32>> = feats.f32().chunks(h).map(|c| c.to_vec()).collect();
    let v = |k: &str| -> Result<Vec<f32>> { Ok(get(&t, k)?.f32()) };
    let born = |n: &String| if from == 0 { format!("w0.{n}") } else { format!("epoch{from}.w.{n}") };
    let mut head = Head::new(h, names.iter().map(|n| v(&born(n))).collect::<Result<_>>()?)?;
    let hyper = &meta["hyper"];
    // the mutation instruments on the step (a red read, never a sit): NANO_TAPE_MUTATE_LR=<factor> and NANO_TAPE_MUTATE_WD=<factor>
    // scale the sit's lr and weight decay, so a replay that holds its bars must go red on a step that is not the sit's
    let factor = |k: &str| std::env::var(k).ok().and_then(|v| v.parse::<f64>().ok());
    let (mut_lr, mut_wd) = (factor("NANO_TAPE_MUTATE_LR"), factor("NANO_TAPE_MUTATE_WD"));
    let f = |k: &str| -> Result<f64> {
        let x = hyper[k].as_f64().with_context(|| format!("hyper.{k}"))?;
        Ok(x * match k { "lr" => mut_lr.unwrap_or(1.0), "wd" => mut_wd.unwrap_or(1.0), _ => 1.0 })
    };
    let mut rep = Report { features: feats.len(), claims_equal: true, ..Report::default() };
    if mut_lr.is_some() || mut_wd.is_some() {
        eprintln!("route tape replay: MUTATED lr x{} wd x{} (an instrument)", mut_lr.unwrap_or(1.0), mut_wd.unwrap_or(1.0));
        rep.mutated = true;
    }
    // the span: epochs [from, to) of the sit (0-based lists; epoch e's end is the tape's epoch e), its steps [s0, s1)
    let ep_meta = meta["epochs"].as_array().context("epochs")?;
    let n_ep = f("epochs")? as usize;
    let to = len.map_or(n_ep, |l| (from + l).min(n_ep));
    ensure!(from < to && from <= ep_meta.len() && to <= ep_meta.len(), "a span of epochs {from}..{to} in a tape of {}", ep_meta.len());
    let last = |e: usize| ep_meta[e - 1]["last_step"].as_u64().map(|v| v as usize + 1).context("last_step");
    let (s0, s1) = (if from == 0 { 0 } else { last(from)? }, last(to)?);
    rep.span = if from == 0 && to == n_ep { "whole".into() } else { format!("epochs {}..{} from {}", from + 1, to, if from == 0 { "its birth".to_string() } else { format!("epoch {from}'s end") }) };
    // a mutated cut names itself in the span, so no line it prints (a SEGMENT GREEN among them) reads as the sit's own replay
    if let Some(d) = mutate {
        rep.span += &format!(" MUTATED (keep_unless_new re-cut at {d}: an instrument, never a verdict)");
        rep.mutated = true;
    }
    if mut_lr.is_some() || mut_wd.is_some() {
        rep.span += &format!(" MUTATED (lr x{}, wd x{}: an instrument, never a verdict)", mut_lr.unwrap_or(1.0), mut_wd.unwrap_or(1.0));
    }
    let opt0 = if from == 0 {
        None
    } else {
        let mut o = crate::round::adamw::AdamW::with_weight_decay(&Head::shapes(h).iter().map(|s| s.iter().product()).collect::<Vec<usize>>(), f("wd")?);
        o.t = ep_meta[from - 1]["adam_step"].as_u64().with_context(|| format!("epoch {from} holds no adam_step: a tape before the segment record"))?;
        for (i, n) in names.iter().enumerate() {
            o.state[i].m = v(&format!("epoch{from}.m.{n}"))?;
            o.state[i].v = v(&format!("epoch{from}.v.{n}"))?;
        }
        Some(o)
    };

    let tie = if meta["tie"].as_bool() == Some(true) {
        let env: BTreeMap<String, Option<String>> = serde_json::from_value(meta["mask_env"].clone())?;
        let mut mode = Mode::from_env(&|k| env.get(k).cloned().flatten()).map_err(anyhow::Error::msg)?;
        // the mutation instrument (a red read, never a sit): NANO_TAPE_MUTATE_NEW_DENSITY re-cuts keep_unless_new at another
        // density than the sit's, so a replay that holds its tie bars must go red on it
        if let (Some(d), Mode::KeepUnlessNew { new, .. }) = (mutate, &mut mode) {
            eprintln!("route tape replay: MUTATED keep_unless_new density {new} -> {d} (an instrument)");
            *new = d;
        }
        let keep: Vec<Vec<f32>> = names.iter().map(|n| v(&format!("keep.{n}"))).collect::<Result<_>>()?;
        let shapes = Head::shapes(h);
        let tie_names: Vec<String> = names.iter().map(|n| format!("route_pair_tie.{n}")).collect();
        let keep_names: Vec<String> = names.iter().map(|n| format!("route_pair.{n}")).collect();
        let mut params: Vec<Param> = Vec::new();
        for i in 0..6 {
            params.push(Param { name: &keep_names[i], shape: &shapes[i], data: &keep[i], trainable: false });
            params.push(Param { name: &tie_names[i], shape: &shapes[i], data: &head.w[i], trainable: true });
        }
        let loaded: HashSet<String> = keep_names.iter().cloned().collect();
        let claims = sit_mask::build(&mode, &params, &loaded);
        let want: Vec<String> = serde_json::from_value(meta["claimed"].clone())?;
        rep.claims_equal = claims.keys().cloned().collect::<Vec<_>>() == want;
        for (n, c) in &claims {
            let door: Vec<bool> = get(&t, &format!("claim.{n}"))?.data.iter().map(|&b| b != 0.0).collect();
            rep.claims_equal &= c == &door;
        }
        let claims = tie_names.iter().map(|n| claims.get(n).cloned()).collect();
        // torch's decisions at the cut (a tape from SitTape.TIE_BAND on): ties.idx / ties.kept in step order, each step's tensors
        // in the head's order, each step's ties naming its counts
        let mut ties: Vec<Vec<Vec<(usize, bool)>>> = Vec::new();
        if let Some(band) = meta["tie_band"].as_f64() {
            rep.tie_band = band;
            let (idx, kept) = (&get(&t, "ties.idx")?.data, &get(&t, "ties.kept")?.data);
            ensure!(idx.len() == kept.len() && Some(idx.len() as u64) == meta["tie_count"].as_u64(), "the tie record: {} indices, {} decisions, tie_count {}", idx.len(), kept.len(), meta["tie_count"]);
            let mut at = 0usize;
            for st in meta["steps"].as_array().context("steps")? {
                let mut per: Vec<Vec<(usize, bool)>> = vec![Vec::new(); 6];
                for (i, n) in names.iter().enumerate() {
                    let c = st["ties"][n].as_u64().unwrap_or(0) as usize;
                    ensure!(at + c <= idx.len(), "the tie record ends before step {}'s {n}", ties.len());
                    per[i] = (at..at + c).map(|j| (idx[j] as usize, kept[j] != 0.0)).collect();
                    at += c;
                }
                ties.push(per);
            }
            ensure!(at == idx.len(), "the tie record: {at} read of {}", idx.len());
        }
        if !ties.is_empty() {
            ties.truncate(s1);
            ties.drain(..s0);
        }
        Some(pair::Tie { keep: Head::new(h, keep)?, mode, claims, ties, band: rep.tie_band })
    } else {
        None
    };

    let rows: Vec<Value> = serde_json::from_value(meta["rows"].clone())?;
    // the sit's loss (regression): "tier" (a tape before it names none) or "minds", each row then carrying its hit
    let minds = match hyper["loss"].as_str().unwrap_or("tier") {
        "tier" => false,
        "minds" => true,
        l => bail!("a tape of loss {l:?}: the replay knows tier and minds"),
    };
    let n_epochs = f("epochs")? as usize;
    let mut epochs: Vec<Vec<Row>> = vec![Vec::new(); n_epochs];
    let drop_bits = &get(&t, "drop")?.data;
    let mut bit = 0usize;
    for r in &rows {
        let menu: Vec<usize> = serde_json::from_value(r["menu"].clone())?;
        let drop = if r["drop"].as_bool() == Some(true) {
            let n = menu.len() * 3 * h;
            let m = unpack_bits(drop_bits, bit, n);
            bit += n;
            Some(m)
        } else {
            None
        };
        let e = r["epoch"].as_u64().context("row epoch")? as usize;
        ensure!(e < n_epochs, "a row in epoch {e} of {n_epochs}");
        let hit: Option<Vec<usize>> = match (minds, r.get("hit")) {
            (true, Some(h)) => Some(serde_json::from_value(h.clone())?),
            (true, None) => bail!("a minds tape's row without its hit"),
            (false, _) => None,
        };
        let anchor = r["anchor"].as_bool() == Some(true);
        epochs[e].push(Row { req: r["req"].as_u64().context("req")? as usize, menu, target: r["target"].as_u64().context("target")? as usize, drop, hit, anchor });
    }
    ensure!(bit == meta["drop_bits"].as_u64().unwrap_or(0) as usize, "the drop masks read {bit} bits of {}", meta["drop_bits"]);
    let cfg = Walk {
        lr: f("lr")?,
        wd: f("wd")?,
        smooth: f("smooth")?,
        accumulate: meta["accumulate"].as_u64().context("accumulate")? as usize,
        loss_scale: meta["loss_scale"].as_f64().context("loss_scale")?,
        drop_scale: meta["drop_scale"].as_f64().unwrap_or(1.0) as f32,
        // ROUTE_ANCHOR (0 on a tape before it; an anchored row says so in its own record)
        anchor: hyper["anchor"].as_f64().unwrap_or(0.0),
        instruments: true,
        // the AdamW kernels the sit ran: the tape names them (SitTape's adam_form); a tape before it was sat on gpu-host's discrete GPU
        adam_form: match meta["adam_form"].as_str().unwrap_or("rocm") {
            "rocm" => crate::round::adamw::Form::Rocm,
            "cpu" => crate::round::adamw::Form::Cpu,
            f => bail!("a tape of adam_form {f:?}: the replay knows rocm and cpu"),
        },
    };

    let steps: Vec<Value> = serde_json::from_value(meta["steps"].clone())?;
    let ep_end: BTreeMap<usize, usize> = meta["epochs"]
        .as_array()
        .context("epochs")?
        .iter()
        .map(|e| (e["last_step"].as_u64().unwrap_or(u64::MAX) as usize, e["epoch"].as_u64().unwrap_or(0) as usize))
        .collect();
    let ep_of = |s: usize| ep_end.range(s..).next().map_or(n_epochs.saturating_sub(1), |(_, &e)| e);
    // the pick: the best epoch's head, or (ROUTE_PICK=avg) the mean head over its epochs [a, b], summed in f64 as the door does
    let avg: Option<(usize, usize)> = meta["pick"]["avg_epochs"].as_array().and_then(|a| Some((a.first()?.as_u64()? as usize, a.get(1)?.as_u64()? as usize)));
    rep.best_epoch = match avg {
        Some(_) => 0,
        None => meta["pick"]["best_epoch"].as_u64().context("pick.best_epoch")? as usize,
    };
    let best_ep = rep.best_epoch;
    let mut avg_sum: Vec<Vec<f64>> = Vec::new();
    let mut avg_n = 0usize;
    let mut best: Option<Vec<Vec<f32>>> = None;
    let mut s = s0;
    let r0 = rows.iter().filter(|r| (r["epoch"].as_u64().unwrap_or(0) as usize) < from).count();
    let r1 = rows.iter().filter(|r| (r["epoch"].as_u64().unwrap_or(0) as usize) < to).count();
    // a long replay is never silent: rows and steps against the tape's, the wall so far and the rest at this pace, to stderr
    // every twentieth of the steps (NANO_TAPE_PROGRESS_EVERY=<n> steps overrides; 0 is quiet)
    let (n_rows, n_steps) = (r1, s1);
    let every = std::env::var("NANO_TAPE_PROGRESS_EVERY").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or((n_steps / 20).max(1));
    let walk_t0 = std::time::Instant::now();
    // the instrument at a tear: NANO_TAPE_TRACE=<n> prints each tensor of the first n steps (grad and param against the tape where
    // it holds them whole, the masked counts, and how the elements that moved a whole step apart sit against the mask's cut);
    // NANO_TAPE_STOP_AFTER=<n> ends the walk after n steps (a read, never a verdict)
    let env_n = |k: &str| std::env::var(k).ok().and_then(|v| v.parse::<usize>().ok());
    let (trace, stop_after) = (env_n("NANO_TAPE_TRACE").unwrap_or(0), env_n("NANO_TAPE_STOP_AFTER"));
    let lr = f("lr")?;
    // the tensors born all zero (a span from its birth only): read against lr at a whole step, never against their own largest
    let born_zero: Vec<bool> = names.iter().map(|n| from == 0 && v(&born(n)).is_ok_and(|w| w.iter().all(|x| *x == 0.0))).collect();
    const STOP: &str = "NANO_TAPE_STOP_AFTER reached";
    eprintln!("route tape replay: {n_rows} rows, {n_steps} steps, {} features; read in {:.1}s", feats.len(), t0.elapsed().as_secs_f64());
    let mut sink = |sv: StepView| -> Result<()> {
        if every > 0 && ((s + 1) % every == 0 || s + 1 == n_steps) {
            let el = walk_t0.elapsed().as_secs_f64();
            let eta = el / (s + 1 - s0) as f64 * n_steps.saturating_sub(s + 1) as f64;
            let walked: f64 = sv.phase.iter().sum();
            let by: Vec<String> = pair::PHASES.iter().zip(sv.phase).map(|(n, t)| format!("{n} {t:.1}s")).collect();
            eprintln!(
                "  progress: row {}/{n_rows} step {}/{n_steps} epoch {} · {el:.1}s walked, ~{eta:.0}s to go · {} · the tape's reads {:.1}s · ties {} adopted, {} not ours, {} outside",
                r0 + sv.after_row + 1,
                s + 1,
                ep_of(s),
                by.join(", "),
                el - walked,
                rep.ties_adopted,
                rep.ties_flipped,
                rep.ties_outside
            );
        }
        let want = steps.get(s).with_context(|| format!("step {s} past the tape's {}", steps.len()))?;
        let (mut adopted, mut outside) = (0usize, 0usize);
        let mut flipped = 0usize;
        for tr in &sv.ties {
            adopted += tr.adopted;
            outside += tr.outside;
            flipped += tr.flipped;
        }
        rep.ties_flipped += flipped;
        if flipped > rep.flipped_step_most.0 {
            rep.flipped_step_most = (flipped, format!("step {s}"));
        }
        rep.ties_adopted += adopted;
        rep.ties_outside += outside;
        if adopted > rep.tie_step_most.0 {
            rep.tie_step_most = (adopted, format!("step {s}"));
        }
        if outside > rep.outside_step_most.0 {
            rep.outside_step_most = (outside, format!("step {s}"));
        }
        if outside > 0 && rep.first_outside.is_none() {
            let near = sv.ties.iter().map(|t| t.outside_nearest).fold(1.0f64, f64::min);
            let by: Vec<String> = names.iter().zip(&sv.ties).filter(|(_, t)| t.outside > 0).map(|(n, t)| format!("{n} {} (nearest {:e} of the cut)", t.outside, t.outside_nearest)).collect();
            rep.first_outside = Some(format!("step {s}: {outside}, nearest {near:e}: {}", by.join(", ")));
        }
        ensure!((r0 + sv.after_row) as u64 == want["after_row"].as_u64().unwrap_or(u64::MAX), "step {s}: after row {} against {}", r0 + sv.after_row, want["after_row"]);
        ensure!(sv.no_grad == (want["no_grad"].as_bool() == Some(true)), "step {s}: found no grad differs");
        let worse = |slot: &mut (f64, String), r: f64, what: String| {
            if r > slot.0 || r.is_nan() {
                *slot = (r, what);
            }
        };
        for (i, n) in names.iter().enumerate() {
            if n == "3.bias" {
                rep.bias_drift = rep.bias_drift.max(sv.fp[i].w0.abs() as f64);
                continue;
            }
            let fw = fp_rel(sv.fp[i].w, &want["w"][n]);
            if fw > 1e-4 && rep.first_fp.is_none() {
                rep.first_fp = Some(format!("step {s} w {n} {fw:e}"));
            }
            worse(&mut rep.fp_rel, fw, format!("step {s} w {n}"));
            if let (Ok(tw), Some(w)) = (get(&t, &format!("step{s}.w.{n}")), sv.w) {
                if born_zero[i] {
                    let d = w[i].iter().zip(&tw.data).fold(0.0f64, |m, (a, b)| m.max((*a as f64 - b).abs()));
                    worse(&mut rep.born_lr, d / lr, format!("step {s} {n}"));
                } else {
                    worse(&mut rep.param_rel, rel(&w[i], &tw.data), format!("step {s} {n}"));
                }
            }
            if let (Some(gfp), Some(ours)) = (sv.fp[i].g, sv.fp[i].zeroed) {
                worse(&mut rep.fp_rel, fp_rel(gfp, &want["grad"][n]), format!("step {s} grad {n}"));
                if let (Ok(tg), Some(g)) = (get(&t, &format!("step{s}.grad.{n}")), sv.grads) {
                    worse(&mut rep.grad_rel, rel(&g[i], &tg.data), format!("step {s} {n}"));
                }
                let theirs = want["zeroed"][n].as_u64().unwrap_or(0) as usize;
                let d = ours.abs_diff(theirs);
                let by = rep.zeroed_by.entry(n.clone()).or_insert(0);
                *by = (*by).max(d);
                if d > 0 && rep.first_zeroed.is_none() {
                    rep.first_zeroed = Some(format!("step {s} {n}: ours {ours} torch {theirs}"));
                }
                if d > 0 {
                    rep.zeroed.0 += 1;
                    if d > rep.zeroed.1 {
                        rep.zeroed = (rep.zeroed.0, d, format!("step {s} {n}: ours {ours} torch {theirs}"));
                    }
                }
            }
        }
        if let (true, Some(sw)) = (s < trace, sv.w) {
            for (i, n) in names.iter().enumerate() {
                let mut line = format!("  trace step {s} {n}:");
                if let Some(g) = sv.grads {
                    if let Ok(tg) = get(&t, &format!("step{s}.grad.{n}")) {
                        let zt = g[i].iter().zip(&tg.data).filter(|(a, b)| **a != 0.0 && **b == 0.0).count();
                        let zo = g[i].iter().zip(&tg.data).filter(|(a, b)| **a == 0.0 && **b != 0.0).count();
                        line += &format!(" grad rel {:e} (torch 0 where ours is not {zt}, ours 0 where torch is not {zo})", rel(&g[i], &tg.data));
                    }
                    let ours = g[i].iter().zip(sv.stepped.unwrap()[i].iter()).filter(|(a, b)| **a != 0.0 && **b == 0.0).count();
                    line += &format!(" zeroed ours {ours} (the step's own count {:?}) torch {}", sv.fp[i].zeroed, want["zeroed"][n]);
                    // f32 subnormals in the summed grad (a device that flushes them holds none), and a 2-D grad's rows that are
                    // exactly zero: a hidden unit whose whole row of the grad is gone
                    let sub = g[i].iter().filter(|x| **x != 0.0 && x.abs() < f32::MIN_POSITIVE).count();
                    let tiny = g[i].iter().filter(|x| **x != 0.0 && x.abs() < 1e-30).count();
                    line += &format!(" · subnormal {sub}, nonzero under 1e-30 {tiny}");
                    let shape = &pair::Head::shapes(h)[i];
                    if shape.len() == 2 {
                        let zero_rows: Vec<usize> = g[i].chunks(shape[1]).enumerate().filter(|(_, r)| r.iter().all(|x| *x == 0.0)).map(|(j, _)| j).collect();
                        line += &format!(" · zero rows {} {:?}", zero_rows.len(), &zero_rows[..zero_rows.len().min(8)]);
                    }
                    // the mask's cut as ours fell: the least |g| it let through among the claimed, the most it zeroed
                    if let Some(Some(c)) = tie.as_ref().map(|t| &t.claims[i]) {
                        let st = &sv.stepped.unwrap()[i];
                        let (mut through, mut zeroed) = (f64::INFINITY, 0.0f64);
                        for j in 0..c.len() {
                            if c[j] && g[i][j] != 0.0 {
                                let a = g[i][j].abs() as f64;
                                if st[j] != 0.0 { through = through.min(a) } else { zeroed = zeroed.max(a) }
                            }
                        }
                        line += &format!(" cut: least through {through:e}, most zeroed {zeroed:e}");
                        if let (Ok(tw), Ok(tg)) = (get(&t, &format!("step{s}.w.{n}")), get(&t, &format!("step{s}.grad.{n}"))) {
                            // elements a whole step apart (more than lr/2): their torch |g| over our cut, the closest and the farthest
                            let (mut k, mut lo, mut hi) = (0usize, f64::INFINITY, 0.0f64);
                            for j in 0..c.len() {
                                if ((sw[i][j] as f64) - tw.data[j]).abs() > lr / 2.0 {
                                    k += 1;
                                    let r = tg.data[j].abs() / through.max(1e-30);
                                    lo = lo.min(r);
                                    hi = hi.max(r);
                                }
                            }
                            line += &format!(" · {k} elements a whole step apart (|g torch|/cut {lo:.6}..{hi:.6}, claimed {})", (0..c.len()).filter(|&j| c[j] && ((sw[i][j] as f64) - tw.data[j]).abs() > lr / 2.0).count());
                        }
                    }
                }
                if let Ok(tw) = get(&t, &format!("step{s}.w.{n}")) {
                    line += &format!(" param rel {:e}", rel(&sw[i], &tw.data));
                }
                eprintln!("{line}");
            }
        }
        if let Some(&ep) = ep_end.get(&s) {
            for (i, n) in names.iter().enumerate() {
                if n == "3.bias" {
                    continue;
                }
                if let Ok(tw) = get(&t, &format!("epoch{ep}.w.{n}")) {
                    let w = sv.w.with_context(|| format!("step {s} ends a held epoch and the walk did not read it whole"))?;
                    worse(&mut rep.epoch_rel, rel(&w[i], &tw.data), format!("epoch {ep} {n}"));
                }
            }
            if avg.is_none() && ep == rep.best_epoch {
                best = Some(sv.w.with_context(|| format!("step {s} ends the picked epoch and the walk did not read it whole"))?.to_vec());
            }
            if let Some((a, b)) = avg {
                if ep >= a && ep <= b {
                    let w = sv.w.with_context(|| format!("step {s} ends an averaged epoch and the walk did not read it whole"))?;
                    if avg_sum.is_empty() {
                        avg_sum = w.iter().map(|v| vec![0.0; v.len()]).collect();
                    }
                    for (acc, v) in avg_sum.iter_mut().zip(w) {
                        acc.iter_mut().zip(v).for_each(|(a, x)| *a += *x as f64);
                    }
                    avg_n += 1;
                }
            }
        }
        s += 1;
        if stop_after == Some(s) {
            bail!(STOP);
        }
        Ok(())
    };
    // whole tensors are read only where the tape holds them whole (its first steps, its held epoch ends, the pick) or a trace asks
    let held_end: HashSet<usize> = ep_meta
        .iter()
        .filter(|e| {
            let ep = e["epoch"].as_u64().unwrap_or(0) as usize;
            t.contains_key(&format!("epoch{ep}.w.0.weight")) || (avg.is_none() && ep == best_ep) || avg.is_some_and(|(a, b)| ep >= a && ep <= b)
        })
        .filter_map(|e| e["last_step"].as_u64().map(|v| v as usize))
        .collect();
    let whole = |si: usize| { let g = s0 + si; g < trace || t.contains_key(&format!("step{g}.w.0.weight")) || held_end.contains(&g) };
    // the sit's own loop (NANO_TAPE_SIT_LOOP=1, a timing, never a verdict): the same rows, draws and mask, no tie record (a sit
    // of its own has none) and no instruments (no row's logits, no step's fingerprints or counts read home)
    if std::env::var("NANO_TAPE_SIT_LOOP").as_deref() == Ok("1") {
        drop(sink);
        let bare = tie.as_ref().map(|tt| pair::Tie { keep: Head { h: tt.keep.h, w: tt.keep.w.clone() }, mode: tt.mode.clone(), claims: tt.claims.clone(), ties: Vec::new(), band: tt.band });
        let loop_cfg = Walk { instruments: false, ..cfg.clone() };
        let tl = std::time::Instant::now();
        pair::walk_with(dev, &mut head, &feats, &feats, &v("mu")?, &v("sd")?, &epochs[from..to], &loop_cfg, bare.as_ref(), opt0, &|_| false, &mut |_| Ok(()))?;
        let secs = tl.elapsed().as_secs_f64();
        eprintln!("the sit's own loop (instruments off, no tie record): {secs:.1}s for {} steps", s1 - s0);
        return Ok(Report { span: "the sit's own loop".into(), steps: s1 - s0, secs, stopped: true, ..Report::default() });
    }
    let read = match pair::walk_with(dev, &mut head, &feats, &feats, &v("mu")?, &v("sd")?, &epochs[from..to], &cfg, tie.as_ref(), opt0, &whole, &mut sink) {
        Err(e) if e.to_string() == STOP => {
            rep.steps = s - s0;
            rep.stopped = true;
            rep.secs = t0.elapsed().as_secs_f64();
            eprintln!("route tape replay: stopped after {s} steps (NANO_TAPE_STOP_AFTER), {:.1}s", rep.secs);
            return Ok(rep);
        }
        r => r?,
    };
    ensure!(s == s1, "the walk took it to step {s}, the span ends at {s1}");
    rep.steps = s1 - s0;
    rep.rows = read.z.len();
    ensure!(rep.rows == r1 - r0, "the walk read {} rows, the span {}", rep.rows, r1 - r0);
    let z = &get(&t, "z")?.data;
    let mut at: usize = rows[..r0].iter().map(|r| r["menu"].as_array().map_or(0, |m| m.len())).sum();
    for (i, r) in rows[r0..r1].iter().enumerate() {
        let n = read.z[i].len();
        let zr = shift_free(&read.z[i], &z[at..at + n]);
        at += n;
        let tl = r["loss"].as_f64().unwrap_or(f64::NAN);
        let dl = (read.loss[i] - tl).abs();
        // the loss through its row's logits: what their centred difference allows, and the loss's own few ulps
        let dz = {
            let d: Vec<f64> = read.z[i].iter().zip(&z[at - n..at]).map(|(a, b)| *a as f64 - b).collect();
            let m = d.iter().sum::<f64>() / n as f64;
            d.iter().fold(0.0f64, |w, x| w.max((x - m).abs()))
        };
        let lip = dl / (2.0 * cfg.loss_scale * dz + 4.0 * f32::EPSILON as f64 * tl.abs()).max(1e-30);
        if lip > rep.loss_lip.0 || lip.is_nan() {
            rep.loss_lip = (lip, r0 + i);
        }
        let lr_ = dl / tl.abs().max(1e-30);
        if lr_ > rep.loss_rel.0 || lr_.is_nan() {
            rep.loss_rel = (lr_, r0 + i);
        }
        if zr > rep.z_rel.0 || zr.is_nan() {
            rep.z_rel = (zr, r0 + i);
        }
        if dl > rep.loss_abs.0 || dl.is_nan() {
            rep.loss_abs = (dl, r0 + i);
        }
    }
    if r1 == rows.len() {
        ensure!(at == z.len(), "the rows' logits: {at} of {}", z.len());
    }
    // ROUTE_PICK=avg: the mean of our own epoch heads over [a, b] (cast to f32 as the door's load_state_dict), read when the span
    // walked them all
    if let Some((a, b)) = avg {
        if from < a && to >= b {
            ensure!(avg_n == b + 1 - a, "the averaged epochs: {avg_n} of {a}..={b}");
            best = Some(avg_sum.iter().map(|v| v.iter().map(|x| (x / avg_n as f64) as f32).collect()).collect());
        }
    }
    // the kept head is read when the picked epoch's end (or the averaged span) fell in the span
    if let Some(best) = best {
        rep.best_read = true;
        for (i, n) in names.iter().enumerate() {
            if n != "3.bias" {
                rep.best_rel = rep.best_rel.max(rel(&best[i], &get(&t, &format!("best.{n}"))?.data));
            }
        }
    } else if avg.is_none() {
        ensure!(rep.best_epoch <= from || rep.best_epoch > to, "no step ended the picked epoch {}", rep.best_epoch);
    }
    rep.secs = t0.elapsed().as_secs_f64();
    eprintln!("route tape replay: walked in {:.1}s, {:.1}s whole", walk_t0.elapsed().as_secs_f64(), rep.secs);
    Ok(rep)
}

/// The bars every replay holds whatever a caller's `bars` name (a caller may set its own value for each). Their reasons:
///   LOSS_LIP .... a row's loss is a function of its logits: the smoothed cross entropy moves at most 2 max |d z| (centred) for
///                 a change d z of its logits (its grad p - y has 1 of mass on each side), scaled by loss_scale; the loss's own
///                 f32 rounding adds a few ulps of |loss|. Its error is the logits' error carried through, so it is held to that
///                 bound (1.0 of it), and the logits themselves to `z_rel`. A bar on |d loss| alone (1e-6) or on |d loss| /
///                 |loss| reads the logits' size, not the loss's: rtie1-seed-tie2's rows part by 2.5e-7 to 5.9e-6 of |loss|
///                 (2 to 50 f32 ulps) while their logits hold within 7.4e-6 of their own size.
///   BORN_LR ..... a tensor born all zero, at a whole step of a span from its birth: AdamW's step is lr m^ / (sqrt v^ + eps),
///                 about lr per element whatever its grad's size, so a small element carries its own grad's relative error
///                 into a step of lr while its tensor's largest value is only (steps) lr: held against lr, never against
///                 itself. In the first steps the step's sensitivity to a grad's relative error d is lr d eps |g| / (|g| +
///                 eps)^2 <= lr d / 4, so each step adds at most lr d / 4; 1e-3 lr holds the summed grads' element error
///                 under ~4e-4 over the first three steps.
///   ZEROED_ABS .. the masked count, per tensor per step, ours against torch's. With subnormals kept, rtie1-seed-tie2's seven
///                 segments part by at most 1 on 1.weight (an element of ours near the cut outside torch's band) and by 0 to
///                 20 on 3.weight, ours always the more (read: GELU's dead tail, torch's 0.5 u (1 + erf) exactly 0 past
///                 u ~ -5.5 where our erfc form leaves a value under 1e-7, so ours masks claimed elements torch's grad never
///                 had; not yet proven by a trace). A whole unit flushed away (2175 on 1.weight, a device flushing f32
///                 subnormals) is far past it.
pub const LOSS_LIP: f64 = 1.0;
pub const BORN_LR: f64 = 1e-3;
pub const ZEROED_ABS: f64 = 32.0;
/// TIES ........ torch's recorded decisions at keep_unless_new's cut (SitTape.TIE_BAND), per step: how many were not ours,
///               and how many of our own claimed elements near our cut the record did not hold. A cut in the wrong place
///               (red's mutation: the new density 0.49995 for 0.5, the cut off by 354 elements) floods both by thousands a
///               step while every other bar still reads green. Set from the true tape (rtie1-seed-tie2, its seven one-epoch
///               segments on gpu-host's discrete GPU with GELU and AdamW in torch's form): not ours at most 7 in a step,
///               outside at most 10 (21 before those heals); 32 is ~4x the first and ~3x the second.
pub const TIES_FLIPPED_STEP: f64 = 32.0;
pub const TIES_OUTSIDE_STEP: f64 = 32.0;
/// ZEROED_BY ... the masked count's gap per tensor per step, from the same seven segments: 1.weight at most 1 (an element of
///               ours near the cut outside torch's band), every other tensor 0 (3.weight's 0 to 20 was GELU's dead tail, healed
///               to torch's form). Bars: 1.weight 2, the rest 1; a tensor not named here is held to ZEROED_ABS.
pub const ZEROED_BY: [(&str, usize); 6] = [("0.weight", 1), ("0.bias", 1), ("1.weight", 2), ("1.bias", 1), ("3.weight", 1), ("3.bias", 1)];

/// The report held to bars (the caller's `bars`, each named; LOSS_LIP, BORN_LR and ZEROED_ABS where the caller names none):
/// every bar by name, the claims exact.
pub fn hold(rep: &Report, bars: &Value) -> Result<()> {
    let b = |k: &str| bars[k].as_f64().with_context(|| format!("bar {k}"));
    let or = |k: &str, d: f64| bars.get(k).and_then(Value::as_f64).unwrap_or(d);
    let mut red = Vec::new();
    if rep.stopped {
        red.push(format!("the walk was stopped after {} steps (NANO_TAPE_STOP_AFTER): a read, never a verdict", rep.steps));
    }
    // red's second pass (regression): a mutation mild enough to pass every bar printed SEGMENT GREEN with exit 0; a re-cut is never a verdict
    if rep.mutated {
        red.push("a mutated replay (NANO_TAPE_MUTATE_*): an instrument, never a verdict".to_string());
    }
    if !rep.claims_equal {
        red.push("the claims differ from the door's".to_string());
    }
    for (what, got, bar) in [
        ("logits", rep.z_rel.0, b("z_rel")?),
        ("loss through its logits", rep.loss_lip.0, or("loss_lip", LOSS_LIP)),
        ("born-zero param (in lr)", rep.born_lr.0, or("born_lr", BORN_LR)),
        ("masked count (any tensor)", rep.zeroed.1 as f64, or("zeroed_abs", ZEROED_ABS)),
        ("ties not ours in a step", rep.flipped_step_most.0 as f64, or("ties_flipped_step", TIES_FLIPPED_STEP)),
        ("ties outside the record in a step", rep.outside_step_most.0 as f64, or("ties_outside_step", TIES_OUTSIDE_STEP)),
        ("grad", rep.grad_rel.0, b("grad_rel")?),
        ("param", rep.param_rel.0, b("param_rel")?),
        ("fingerprint", rep.fp_rel.0, b("fp_rel")?),
        ("epoch head", rep.epoch_rel.0, b("best_rel")?),
        ("kept head", rep.best_rel, b("best_rel")?),
    ] {
        if !(got <= bar) {
            red.push(format!("{what} {got:e} over {bar:e}"));
        }
    }
    // the masked count per tensor (ZEROED_BY), unless the caller names one bar for all (zeroed_abs)
    if bars.get("zeroed_abs").is_none() {
        for (n, &d) in &rep.zeroed_by {
            let bar = ZEROED_BY.iter().find(|(k, _)| k == n).map_or(ZEROED_ABS as usize, |(_, b)| *b);
            if d > bar {
                red.push(format!("masked count {n} {d} over {bar}"));
            }
        }
    }
    // |d loss| alone, where a caller names it (the tiny fixtures' tapes, whose logits are of order 1)
    if let Some(bar) = bars.get("loss_abs").and_then(Value::as_f64) {
        if !(rep.loss_abs.0 <= bar) {
            red.push(format!("loss {:e} over {bar:e}", rep.loss_abs.0));
        }
    }
    if !red.is_empty() {
        bail!("route tape replay red: {}\n{}", red.join("; "), rep.lines());
    }
    Ok(())
}
