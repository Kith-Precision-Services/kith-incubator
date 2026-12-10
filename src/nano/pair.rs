//! Its request x option pair head and its sit walk: route_pair's shape (the Python reference `route_pair_score`) walked as
//! the Python reference walks it.
//!
//! ```text
//!   features (host, f32, the Python reference): sd = sd.clamp_min(1e-4); a = (h_req - mu) / sd; b = (h_opt - mu) / sd
//!                                                x = [b, a*b, |a-b|] per option; the sit's dropout: x * mask * 1/(1-p)
//!   head (tape): LayerNorm(3h) -> Linear(3h, h) -> GELU -> Linear(h, 1)            one logit an option
//!   loss: cross_entropy(z, target, label_smoothing) / 8 = ((1-e) nll + e mean_c(-log p_c)) / 8
//!   walk: grads summed over rows (torch's .grad +=); opt.step every `accumulate` rows and once at the epoch's end, a step
//!         that finds no grad moving nothing; AdamW(lr, weight_decay) as torch's single-tensor AdamW
//! ```
//!
//! The rows' menus are handed in (the door draws them with Python's random; a fixed walk replays its draws, a sit of ours
//! draws its own; the tie's replay of the keep's teach is a choice of rows, so it arrives as rows). A later sit of a kept head is
//! its tie (design note; the Python reference with tie=True, regression): the keep's head frozen,
//! the tie (the same shape, zero last layer) its only moving tensors, the logit keep(x) + tie(x), the sit mask (sit_mask, its
//! claims built from the keep) applied to the summed grads before each AdamW step, as the Python reference applies it.

use std::rc::Rc;

use anyhow::{bail, Context, Result};

use crate::core::{DType, Device, Life, Op, Tape, Tensor};
use crate::round::adamw::AdamW;

/// The head's tensors in torch's order (`route_pair.<name>`), and the LayerNorm's eps (nn.LayerNorm's default).
pub const NAMES: [&str; 6] = ["0.weight", "0.bias", "1.weight", "1.bias", "3.weight", "3.bias"];
pub const LN_EPS: f64 = 1e-5;
pub const SD_CLAMP: f32 = 1e-4;

/// The head's weights, f32 as it sits (choice_pair_fp32).
#[derive(Clone, Debug, PartialEq)]
pub struct Head {
    pub h: usize,
    pub w: Vec<Vec<f32>>,
}

impl Head {
    pub fn shapes(h: usize) -> [Vec<usize>; 6] {
        [vec![3 * h], vec![3 * h], vec![h, 3 * h], vec![h], vec![1, h], vec![1]]
    }

    pub fn new(h: usize, w: Vec<Vec<f32>>) -> Result<Head> {
        let s = Head::shapes(h);
        if w.len() != 6 || w.iter().zip(&s).any(|(v, s)| v.len() != s.iter().product::<usize>()) {
            bail!("a pair head at h {h} holds six tensors of {:?}", s);
        }
        Ok(Head { h, w })
    }
}

/// `[n, 3h]` features of one request against `opts`, in f32 as the Python reference makes them.
pub fn features(req: &[f32], opts: &[&[f32]], mu: &[f32], sd: &[f32]) -> Vec<f32> {
    let h = req.len();
    let sd: Vec<f32> = sd.iter().map(|&s| if s < SD_CLAMP { SD_CLAMP } else { s }).collect();
    let a: Vec<f32> = (0..h).map(|j| (req[j] - mu[j]) / sd[j]).collect();
    let mut x = Vec::with_capacity(opts.len() * 3 * h);
    for o in opts {
        let b: Vec<f32> = (0..h).map(|j| (o[j] - mu[j]) / sd[j]).collect();
        x.extend_from_slice(&b);
        x.extend((0..h).map(|j| a[j] * b[j]));
        x.extend((0..h).map(|j| (a[j] - b[j]).abs()));
    }
    x
}

/// The sit's input dropout replayed: a kept element times `scale` (torch's `1/(1-p)` in f32), a dropped one zero.
pub fn dropout(x: &mut [f32], keep: &[bool], scale: f32) {
    assert_eq!(x.len(), keep.len());
    for (v, &k) in x.iter_mut().zip(keep) {
        *v = if k { *v * scale } else { 0.0 };
    }
}

/// `[n, 1]` logits of `x [n, 3h]` through the head's tensors on the tape.
pub fn logits<D: Device + 'static>(tape: &mut Tape<D>, p: &[Tensor], x: &Tensor) -> Result<Tensor> {
    let y = tape.op(Op::LayerNorm { eps: LN_EPS }, &[x])?;
    let y = tape.op(Op::Mul, &[&y, &p[0]])?;
    let y = tape.op(Op::Add, &[&y, &p[1]])?;
    let y = tape.op(Op::Matmul { ta: false, tb: true }, &[&y, &p[2]])?;
    let y = tape.op(Op::Add, &[&y, &p[3]])?;
    let y = tape.op(Op::Gelu, &[&y])?;
    let y = tape.op(Op::Matmul { ta: false, tb: true }, &[&y, &p[4]])?;
    Ok(tape.op(Op::Add, &[&y, &p[5]])?)
}

/// `cross_entropy(z, target, label_smoothing=smooth) * scale` on the tape, `z [n, 1]` -> `[1]`.
pub fn loss<D: Device + 'static>(tape: &mut Tape<D>, z: &Tensor, target: usize, smooth: f64, scale: f64) -> Result<Tensor> {
    let n = z.shape[0];
    if target >= n {
        bail!("target {target} past a menu of {n}");
    }
    let zr = tape.op(Op::Reshape { shape: Rc::from(vec![1, n]) }, &[z])?;
    let lp = tape.op(Op::LogSoftmax { chunk: 1 }, &[&zr])?;
    let nll = tape.op(Op::GatherTarget { ids: Rc::from(vec![target as u32]) }, &[&lp])?;
    let col = tape.op(Op::Reshape { shape: Rc::from(vec![n, 1]) }, &[&lp])?;
    let mean = tape.op(Op::MeanRows, &[&col])?;
    let a = tape.op(Op::Scale(-(1.0 - smooth) * scale), &[&nll])?;
    let b = tape.op(Op::Scale(-smooth * scale), &[&mean])?;
    Ok(tape.op(Op::Add, &[&a, &b])?)
}

/// the Python reference under NANO_ROUTE_LOSS=minds (regression): `(1-e) * -log(sum of p over hit) + e * mean_c(-log p_c)`, times
/// `scale`, `z [n, 1]` -> `[1]`. `-log P(hit) = -lp[h] + lp_hit[h]` for h = hit[0]: the menu's log-softmax at h, and the log-softmax over
/// the hit options alone (gathered by row) at h, so no exp or log op is asked of the tape. One hit is the tier loss.
pub fn loss_hit<D: Device + 'static>(tape: &mut Tape<D>, z: &Tensor, hit: &[usize], smooth: f64, scale: f64) -> Result<Tensor> {
    let n = z.shape[0];
    if hit.is_empty() || hit.iter().any(|&h| h >= n) {
        bail!("hit {hit:?} on a menu of {n}");
    }
    if hit.len() == 1 {
        return loss(tape, z, hit[0], smooth, scale);
    }
    let zr = tape.op(Op::Reshape { shape: Rc::from(vec![1, n]) }, &[z])?;
    let lp = tape.op(Op::LogSoftmax { chunk: 1 }, &[&zr])?;
    let at = tape.op(Op::GatherTarget { ids: Rc::from(vec![hit[0] as u32]) }, &[&lp])?;
    let zh = tape.op(Op::GetRows { ids: hit.iter().map(|&h| h as u32).collect::<Vec<_>>().into() }, &[z])?;
    let zh = tape.op(Op::Reshape { shape: Rc::from(vec![1, hit.len()]) }, &[&zh])?;
    let lph = tape.op(Op::LogSoftmax { chunk: 1 }, &[&zh])?;
    let ath = tape.op(Op::GatherTarget { ids: Rc::from(vec![0u32]) }, &[&lph])?;
    let col = tape.op(Op::Reshape { shape: Rc::from(vec![n, 1]) }, &[&lp])?;
    let mean = tape.op(Op::MeanRows, &[&col])?;
    let a = tape.op(Op::Scale(-(1.0 - smooth) * scale), &[&at])?;
    let b = tape.op(Op::Scale((1.0 - smooth) * scale), &[&ath])?;
    let c = tape.op(Op::Scale(-smooth * scale), &[&mean])?;
    let ab = tape.op(Op::Add, &[&a, &b])?;
    Ok(tape.op(Op::Add, &[&ab, &c])?)
}

/// ROUTE_ANCHOR's term (the Python reference: F.kl_div(log_softmax(z), log_softmax(zk), log_target=True, reduction="sum")), times
/// `scale`: sum_j q_j (log q_j - log_softmax(z)_j) with q = softmax(zk), the keep's own logits read as constants (the keep is
/// frozen; the grad reaches the tie through z alone). `z [n, 1]` -> `[1]`.
pub fn anchor_kl<D: Device + 'static>(tape: &mut Tape<D>, z: &Tensor, zk: &[f64], scale: f64) -> Result<Tensor> {
    let n = z.shape[0];
    if zk.len() != n {
        bail!("the keep's logits: {} for a menu of {n}", zk.len());
    }
    let mx = zk.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let lse = mx + zk.iter().map(|v| (v - mx).exp()).sum::<f64>().ln();
    let lq: Vec<f64> = zk.iter().map(|v| v - lse).collect();
    let q: Vec<f64> = lq.iter().map(|v| v.exp()).collect();
    let c: f64 = q.iter().zip(&lq).map(|(a, b)| a * b).sum();
    let zr = tape.op(Op::Reshape { shape: Rc::from(vec![1, n]) }, &[z])?;
    let lp = tape.op(Op::LogSoftmax { chunk: 1 }, &[&zr])?;
    let qt = tape.input("pair.anchor.q", &[1, n], DType::F32, &q)?;
    let w = tape.op(Op::Mul, &[&lp, &qt])?;
    let col = tape.op(Op::Reshape { shape: Rc::from(vec![n, 1]) }, &[&w])?;
    let mean = tape.op(Op::MeanRows, &[&col])?;
    let cross = tape.op(Op::Scale(-(n as f64) * scale), &[&mean])?;
    let ct = tape.input("pair.anchor.c", &[1], DType::F32, &[c * scale])?;
    Ok(tape.op(Op::Add, &[&cross, &ct])?)
}

/// One row of a walk: the request, the options of its menu (indices into the option features), the gold's place in the
/// menu, the dropout the door drew for it (None: no dropout), and under the minds loss the menu positions on the gold's mind
/// (None: the tier loss on `target`).
#[derive(Clone, Debug)]
pub struct Row {
    pub req: usize,
    pub menu: Vec<usize>,
    pub target: usize,
    pub drop: Option<Vec<bool>>,
    pub hit: Option<Vec<usize>>,
    /// the row carries ROUTE_ANCHOR's KL to the keep's own logits (the door's choice: the keep routed it to the label's mind)
    pub anchor: bool,
}

/// The walk's settings (the Python reference's: lr 3e-4, wd 1e-2, smooth 0.1, a step every 8 rows; the loss over 8).
#[derive(Clone, Debug)]
pub struct Walk {
    pub lr: f64,
    pub wd: f64,
    pub smooth: f64,
    pub accumulate: usize,
    pub loss_scale: f64,
    pub drop_scale: f32,
    /// which of torch's AdamW kernels the sit ran (round::adamw::Form): a tape sat on gpu-host's discrete GPU is Rocm, a CPU fixture Cpu
    pub adam_form: crate::round::adamw::Form,
    /// ROUTE_ANCHOR's weight (0: none): an anchored row's loss adds anchor * KL(keep || ours) over its menu, sum reduced
    pub anchor: f64,
    /// the replay's reads: each row's logits and loss, a step's fingerprints and tie counts (off: the sit's own loop, nothing
    /// read home but what the sit itself needs)
    pub instruments: bool,
}

/// One opt.step as it was taken: after which row, whether it found no grad, the summed grads it stepped on, the head after.
#[derive(Clone, Debug)]
pub struct Step {
    pub after_row: usize,
    pub no_grad: bool,
    pub grads: Option<Vec<Vec<f32>>>,
    pub w: Vec<Vec<f32>>,
}

/// What a walk read: each row's logits and loss, and each step.
#[derive(Clone, Debug, Default)]
pub struct Read {
    pub z: Vec<Vec<f32>>,
    pub loss: Vec<f64>,
    pub steps: Vec<Step>,
}

/// A tie sit: the keep's head (frozen), the mask's mode and each tie tensor's claim (NAMES order; None: no claim on it).
pub struct Tie {
    pub keep: Head,
    pub mode: super::sit_mask::Mode,
    pub claims: Vec<Option<Vec<bool>>>,
    /// torch's own decisions at keep_unless_new's cut (SitTape.TIE_BAND): for each step, each tensor's (flat index, kept),
    /// adopted over ours there. Empty: no record (a tape before it), the mask is ours everywhere.
    pub ties: Vec<Vec<Vec<(usize, bool)>>>,
    /// the band the record was taken in (relative to the cut): ours near our cut and not in the record is counted outside it
    pub band: f64,
}

/// One tensor at one step, read where it lives: [sum, sum of squares, max |v|] in f64 of the head after the step and of the
/// summed grad (None: no grad), the mask's zeroed count (grad != 0, stepped == 0), and the tensor's first value.
#[derive(Clone, Copy, Debug, Default)]
pub struct StepFp {
    pub w: [f64; 3],
    pub g: Option<[f64; 3]>,
    pub zeroed: Option<usize>,
    pub w0: f32,
}

fn fp_of(v: &[f32]) -> [f64; 3] {
    v.iter().fold([0.0, 0.0, 0.0], |[s, q, m], &x| {
        let x = x as f64;
        [s + x, q + x * x, m.max(x.abs())]
    })
}

/// One tensor's tie read at one step: torch's decisions adopted, how many of them were not ours, and our own elements within
/// the band of our cut that torch's record did not hold (a tie outside the record).
#[derive(Clone, Copy, Debug, Default)]
pub struct TieRead {
    pub adopted: usize,
    pub flipped: usize,
    pub outside: usize,
    /// of the outside ones, the nearest to our cut: | |g|/cut - 1 | (1.0 when none)
    pub outside_nearest: f64,
}

/// One opt.step as the walk takes it, lent to a sink: after which row, the summed grads (None: no grad found), the grads the
/// step read (after the mask), and the head after it.
pub struct StepView<'a> {
    pub after_row: usize,
    /// no grad was found this step (torch's step is then a no-op)
    pub no_grad: bool,
    /// whole tensors, where the walk's `whole` asked for them (every step on the host path)
    pub grads: Option<&'a [Vec<f32>]>,
    pub stepped: Option<&'a [Vec<f32>]>,
    pub w: Option<&'a [Vec<f32>]>,
    /// every step: each tensor's fingerprint after the step, its summed grad's, and how many the mask zeroed
    pub fp: [StepFp; 6],
    /// the walk's wall so far by phase, in [`PHASES`] order (seconds): where a long walk spends itself
    pub phase: &'a [f64; 6],
    /// this step's tie read, per tensor (all zero without a record)
    pub ties: [TieRead; 6],
}

/// The walk's phases, as [`StepView::phase`] counts them: a row's forward (its ops recorded and dispatched) and its logits
/// and loss read back, its backward, its grads summed on the device (and the step's buffers freed), the step's summed grads
/// read back once with the mask and AdamW on the host, and the head uploaded (and the sums zeroed) after it.
pub const PHASES: [&str; 6] = ["forward", "read z+loss", "backward", "grad sum", "read+mask+adamw", "upload"];

/// Walk `epochs` (each a list of rows) over the head on `dev`, as the Python reference does; the head is moved in place. With
/// `tie`, the head is the tie: the keep's head is read beside it, frozen, and the mask is applied before each step. Every
/// step is held whole in the read (a fixture's size); a sit at its size walks [`walk_with`].
#[allow(clippy::too_many_arguments)]
pub fn walk<D: Device + 'static>(
    dev: D,
    head: &mut Head,
    reqs: &[Vec<f32>],
    opts: &[Vec<f32>],
    mu: &[f32],
    sd: &[f32],
    epochs: &[Vec<Row>],
    cfg: &Walk,
    tie: Option<&Tie>,
) -> Result<Read> {
    let mut steps = Vec::new();
    let mut read = walk_with(dev, head, reqs, opts, mu, sd, epochs, cfg, tie, None, &|_| true, &mut |v: StepView| {
        let w = v.w.context("a whole walk reads every step whole")?.to_vec();
        steps.push(Step { after_row: v.after_row, no_grad: v.no_grad, grads: if v.no_grad { None } else { v.grads.map(|g| g.to_vec()) }, w });
        Ok(())
    })?;
    read.steps = steps;
    Ok(read)
}

/// [`walk`], each step lent to `sink` as it is taken and never held (the read's `steps` stays empty): its sit's head is
/// 7M weights a step.
#[allow(clippy::too_many_arguments)]
pub fn walk_with<D: Device + 'static>(
    dev: D,
    head: &mut Head,
    reqs: &[Vec<f32>],
    opts: &[Vec<f32>],
    mu: &[f32],
    sd: &[f32],
    epochs: &[Vec<Row>],
    cfg: &Walk,
    tie: Option<&Tie>,
    opt0: Option<AdamW>,
    whole: &dyn Fn(usize) -> bool,
    sink: &mut dyn FnMut(StepView) -> Result<()>,
) -> Result<Read> {
    let h = head.h;
    let shapes = Head::shapes(h);
    let mut tape = Tape::new(dev);
    let mut p = Vec::new();
    for (i, s) in shapes.iter().enumerate() {
        let data: Vec<f64> = head.w[i].iter().map(|&v| v as f64).collect();
        p.push(tape.leaf(&format!("pair.{}", NAMES[i]), s, DType::F32, &data, Life::Persistent, true)?);
    }
    let mut keep = Vec::new();
    if let Some(tie) = tie {
        if tie.keep.h != h || tie.claims.len() != 6 {
            bail!("a tie sits beside a keep head of its own width, with a claim slot for each of its six tensors");
        }
        for (i, s) in shapes.iter().enumerate() {
            let data: Vec<f64> = tie.keep.w[i].iter().map(|&v| v as f64).collect();
            keep.push(tape.leaf(&format!("pair.keep.{}", NAMES[i]), s, DType::F32, &data, Life::Persistent, false)?);
        }
    }
    // `opt0`: AdamW as torch stood at a segment's start (its moments and step), else born fresh
    let mut opt = opt0.unwrap_or_else(|| AdamW::with_weight_decay(&shapes.iter().map(|s| s.iter().product()).collect::<Vec<usize>>(), cfg.wd));
    opt.form = cfg.adam_form;
    // the grads are summed where they are made, one buffer a tensor for the walk's life, in torch's order (p.grad += each row's,
    // in f32): a row's grad is added by the device's own Add backward (gins += gout), and read once a step
    let mut acc: Vec<Tensor> = Vec::new();
    for (i, s) in shapes.iter().enumerate() {
        acc.push(tape.dev.alloc(&format!("pair.grad-sum.{}", NAMES[i]), s, DType::F32, Life::Persistent)?);
    }
    let mut had = [false; 6];
    let mut s_i = 0usize;
    // the step on the device where the device can take it (the discrete GPU's VkDevice): mask, ties, AdamW and fingerprints there,
    // the grads never read whole; INCUBATOR_SIT_STEP=host keeps it on the host
    // on a VkDevice the walk records its dispatches and submits them at each host read (INCUBATOR_VK_RECORD=0 submits each alone)
    if let Some(vk) = as_vk(&mut tape.dev) {
        vk.record = std::env::var("INCUBATOR_VK_RECORD").as_deref() != Ok("0");
    }
    let mut ds = if std::env::var("INCUBATOR_SIT_STEP").as_deref() != Ok("host") && as_vk(&mut tape.dev).is_some() {
        Some(DevStep::new(&mut tape, &shapes, tie, &opt, cfg.instruments)?)
    } else {
        None
    };
    let mut out = Read::default();
    let mut row_i = 0usize;
    let mut ph = [0.0f64; 6];
    let mut lap = std::time::Instant::now();
    let mark = |ph: &mut [f64; 6], lap: &mut std::time::Instant, i: usize| {
        ph[i] += lap.elapsed().as_secs_f64();
        *lap = std::time::Instant::now();
    };
    // the device's share of each phase (a VkDevice only): its submits, its dispatches, the flushes' wait (the device's work and the
    // submit) and their recording; phase 4 here is the whole step (mask, AdamW, its reads, the sums zeroed)
    let mut dv = DevPhases::default();
    let mut last = dev_counts(&mut tape);
    for rows in epochs {
        let mut k = 0usize;
        for r in rows {
            let o: Vec<&[f32]> = r.menu.iter().map(|&j| opts[j].as_slice()).collect();
            let mut x = features(&reqs[r.req], &o, mu, sd);
            if let Some(keep) = &r.drop {
                dropout(&mut x, keep, cfg.drop_scale);
            }
            let xd: Vec<f64> = x.iter().map(|&v| v as f64).collect();
            let xt = tape.input("pair.x", &[o.len(), 3 * h], DType::F32, &xd)?;
            let mut zk_read = None;
            let z = if tie.is_some() {
                let zk = logits(&mut tape, &keep, &xt)?;
                if r.anchor && cfg.anchor > 0.0 {
                    zk_read = Some(tape.read(&zk)?);
                }
                let zt = logits(&mut tape, &p, &xt)?;
                tape.op(Op::Add, &[&zk, &zt])?
            } else {
                logits(&mut tape, &p, &xt)?
            };
            let mut l = match &r.hit {
                Some(hit) => loss_hit(&mut tape, &z, hit, cfg.smooth, cfg.loss_scale)?,
                None => loss(&mut tape, &z, r.target, cfg.smooth, cfg.loss_scale)?,
            };
            if let Some(zk) = zk_read {
                let kl = anchor_kl(&mut tape, &z, &zk, cfg.anchor * cfg.loss_scale)?;
                l = tape.op(Op::Add, &[&l, &kl])?;
            }
            mark(&mut ph, &mut lap, 0);
            dv.add(0, &mut last, dev_counts(&mut tape));
            if cfg.instruments {
                out.z.push(tape.read(&z)?.iter().map(|&v| v as f32).collect());
                out.loss.push(tape.read(&l)?[0]);
            }
            mark(&mut ph, &mut lap, 1);
            dv.add(1, &mut last, dev_counts(&mut tape));
            tape.backward(&l, None)?;
            mark(&mut ph, &mut lap, 2);
            dv.add(2, &mut last, dev_counts(&mut tape));
            for (i, t) in p.iter().enumerate() {
                if let Some(g) = tape.grad(t) {
                    tape.dev.backward(&Op::Add, &[&acc[i], &g], &g, &[Some(&acc[i]), None])?;
                    had[i] = true;
                }
            }
            tape.end_step()?;
            if let Some(vk) = as_vk(&mut tape.dev) {
                vk.settle()?;
            }
            mark(&mut ph, &mut lap, 3);
            dv.add(3, &mut last, dev_counts(&mut tape));
            row_i += 1;
            k += 1;
            if k % cfg.accumulate == 0 {
                step(&mut tape, &p, head, &mut opt, &acc, &mut had, cfg.lr, row_i, tie, s_i, whole(s_i), ds.as_mut(), &mut ph, sink)?;
                dv.add(4, &mut last, dev_counts(&mut tape));
                s_i += 1;
                lap = std::time::Instant::now();
            }
        }
        step(&mut tape, &p, head, &mut opt, &acc, &mut had, cfg.lr, row_i, tie, s_i, whole(s_i), ds.as_mut(), &mut ph, sink)?;
        dv.add(4, &mut last, dev_counts(&mut tape));
        s_i += 1;
        lap = std::time::Instant::now();
    }
    if let Some(vk) = as_vk(&mut tape.dev) {
        eprintln!("walk on {}: {} dispatches in {} submits ({}), {} rows", vk.name(), vk.dispatches, vk.flushes.get(), if vk.record { "recorded" } else { "each alone" }, row_i);
        let walls = [ph[0], ph[1], ph[2], ph[3], ph[4] + ph[5]];
        let names = ["forward", "read z+loss", "backward", "grad sum+settle", "step (mask, adamw, reads, zero)"];
        eprintln!("  phase                              wall s   submits  dispatches  device wait s  flush prep s  host s");
        for i in 0..5 {
            let host = walls[i] - dv.wait[i] - dv.prep[i];
            eprintln!("  {:<34} {:>7.1} {:>9} {:>11} {:>14.1} {:>13.1} {:>7.1}", names[i], walls[i], dv.submits[i], dv.dispatches[i], dv.wait[i], dv.prep[i], host);
        }
    }
    if ds.is_some() {
        // the head lived on the device: read it home once
        for (i, t) in p.iter().enumerate() {
            head.w[i] = tape.read(t)?.iter().map(|&v| v as f32).collect();
        }
    }
    Ok(out)
}

#[allow(clippy::too_many_arguments)]
fn step<D: Device + 'static>(
    tape: &mut Tape<D>,
    p: &[Tensor],
    head: &mut Head,
    opt: &mut AdamW,
    acc: &[Tensor],
    had: &mut [bool; 6],
    lr: f64,
    after_row: usize,
    tie: Option<&Tie>,
    s_i: usize,
    whole: bool,
    ds: Option<&mut DevStep>,
    ph: &mut [f64; 6],
    sink: &mut dyn FnMut(StepView) -> Result<()>,
) -> Result<()> {
    let mut ties = [TieRead::default(); 6];
    if had.iter().all(|h| !h) {
        let mut fp = [StepFp::default(); 6];
        if let Some(ds) = ds {
            let vk = as_vk(&mut tape.dev).unwrap();
            for (i, t) in p.iter().enumerate() {
                fp[i].w = vk.fingerprint(t, None)?.0;
            }
            let w = if whole { Some(read_all(tape, p)?) } else { None };
            let _ = ds;
            return sink(StepView { after_row, no_grad: true, grads: None, stepped: None, w: w.as_deref(), fp, phase: ph, ties });
        }
        for (i, w) in head.w.iter().enumerate() {
            fp[i] = StepFp { w: fp_of(w), g: None, zeroed: None, w0: w[0] };
        }
        return sink(StepView { after_row, no_grad: true, grads: None, stepped: None, w: Some(&head.w), fp, phase: ph, ties });
    }
    let t0 = std::time::Instant::now();
    if had.iter().any(|h| !h) {
        bail!("a step where some of the head's tensors had no grad: torch would step only those that did");
    }
    *had = [false; 6];
    if let Some(ds) = ds {
        return ds.step(tape, p, opt, acc, lr, after_row, tie, s_i, whole, ph, t0, sink);
    }
    let grads: Vec<Vec<f32>> = acc.iter().map(|a| Ok(tape.read(a)?.iter().map(|&v| v as f32).collect())).collect::<Result<_>>()?;
    // the sit mask on the summed grads, before the step (the Python reference: apply_sit_mask, then opt.step); the step reads
    // the masked grads, the record keeps them as they were summed (the door reads them before its step)
    let mut stepped = grads.clone();
    if let Some(tie) = tie {
        let record = tie.ties.get(s_i);
        if !tie.ties.is_empty() && record.is_none() {
            bail!("step {s_i} past the tie record's {} steps", tie.ties.len());
        }
        for (i, (g, c)) in stepped.iter_mut().zip(&tie.claims).enumerate() {
            let Some(c) = c else { continue };
            let cut = super::sit_mask::apply(&tie.mode, c, g);
            let Some(rec) = record.map(|r| &r[i]) else { continue };
            // torch's decision where the record holds it, ours everywhere else
            for &(j, kept) in rec {
                let want = if kept { grads[i][j] } else { 0.0 };
                if g[j].to_bits() != want.to_bits() {
                    ties[i].flipped += 1;
                }
                g[j] = want;
            }
            ties[i].adopted = rec.len();
            if let Some(cut) = cut {
                let held: std::collections::HashSet<usize> = rec.iter().map(|&(j, _)| j).collect();
                let band = tie.band * cut as f64;
                ties[i].outside_nearest = 1.0;
                for j in 0..c.len() {
                    let d = ((grads[i][j].abs() - cut) as f64).abs();
                    if c[j] && d <= band && !held.contains(&j) {
                        ties[i].outside += 1;
                        ties[i].outside_nearest = ties[i].outside_nearest.min(d / cut as f64);
                    }
                }
            }
        }
    }
    {
        let mut ws: Vec<&mut [f32]> = head.w.iter_mut().map(|v| v.as_mut_slice()).collect();
        let gs: Vec<&[f32]> = stepped.iter().map(|g| g.as_slice()).collect();
        opt.step(&mut ws, &gs, lr);
    }
    ph[4] += t0.elapsed().as_secs_f64();
    let t1 = std::time::Instant::now();
    for (t, w) in p.iter().zip(&head.w) {
        tape.dev.upload(t, &w.iter().map(|&v| v as f64).collect::<Vec<_>>())?;
    }
    for a in acc {
        tape.dev.upload(a, &vec![0.0; a.numel()])?;
    }
    ph[5] += t1.elapsed().as_secs_f64();
    let mut fp = [StepFp::default(); 6];
    for i in 0..6 {
        let zeroed = grads[i].iter().zip(&stepped[i]).filter(|(a, b)| **a != 0.0 && **b == 0.0).count();
        fp[i] = StepFp { w: fp_of(&head.w[i]), g: Some(fp_of(&grads[i])), zeroed: Some(zeroed), w0: head.w[i][0] };
    }
    sink(StepView { after_row, no_grad: false, grads: Some(&grads), stepped: Some(&stepped), w: Some(&head.w), fp, phase: ph, ties })
}

/// The device's counters at a moment: (submits, dispatches, flush wait s, flush prep s); zeros off a VkDevice.
fn dev_counts<D: Device + 'static>(tape: &mut Tape<D>) -> (u64, u64, f64, f64) {
    as_vk(&mut tape.dev).map_or((0, 0, 0.0, 0.0), |v| (v.flushes.get(), v.dispatches, v.flush_wait_secs.get(), v.flush_prep_secs.get()))
}

/// The device's share of the walk's phases: what each phase's span of the counters moved.
#[derive(Default)]
struct DevPhases {
    submits: [u64; 5],
    dispatches: [u64; 5],
    wait: [f64; 5],
    prep: [f64; 5],
}

impl DevPhases {
    fn add(&mut self, i: usize, last: &mut (u64, u64, f64, f64), now: (u64, u64, f64, f64)) {
        self.submits[i] += now.0 - last.0;
        self.dispatches[i] += now.1 - last.1;
        self.wait[i] += now.2 - last.2;
        self.prep[i] += now.3 - last.3;
        *last = now;
    }
}

fn as_vk<D: Device + 'static>(d: &mut D) -> Option<&mut crate::vk::devtape::VkDevice> {
    (d as &mut dyn std::any::Any).downcast_mut::<crate::vk::devtape::VkDevice>()
}

fn read_all<D: Device + 'static>(tape: &Tape<D>, ts: &[Tensor]) -> Result<Vec<Vec<f32>>> {
    ts.iter().map(|t| Ok(tape.read(t)?.iter().map(|&v| v as f32).collect())).collect()
}

/// The step on the device: each tensor's stepped grad, AdamW's moments, and the claims as bits, held there for the walk.
struct DevStep {
    st: Vec<Tensor>,
    m: Vec<Tensor>,
    v: Vec<Tensor>,
    claim: Vec<Option<Tensor>>,
    /// the step on the device, recorded end to end (E1-SPEED): the radix select's histogram and each tensor's state [prefix,
    /// rem, max key, cut key]; the instruments' counters (near, not ours, recorded near; 4 a tensor), the fingerprints reduced
    /// on the device (readout: a tensor's summed grad at 8 i, its weights at 8 i + 4) and their partials
    hist: Tensor,
    state: Vec<Tensor>,
    counters: Tensor,
    readout: Tensor,
    part: Tensor,
    zc: Tensor,
    /// the replay's reads (fingerprints, tie counts, the output bias): off, a step reads nothing home (the sit's own loop)
    instruments: bool,
}

impl DevStep {
    fn new<D: Device + 'static>(tape: &mut Tape<D>, shapes: &[Vec<usize>], tie: Option<&Tie>, opt: &AdamW, instruments: bool) -> Result<DevStep> {
        let vk = as_vk(&mut tape.dev).context("the device step runs on a VkDevice")?;
        let most = shapes.iter().map(|s| s.iter().product::<usize>()).max().unwrap_or(1);
        let ng = most.div_ceil(256);
        let mut ds = DevStep {
            st: Vec::new(),
            m: Vec::new(),
            v: Vec::new(),
            claim: Vec::new(),
            hist: vk.alloc("pair.step.hist", &[257], DType::F32, Life::Persistent)?,
            state: Vec::new(),
            counters: vk.alloc("pair.step.counters", &[24], DType::F32, Life::Persistent)?,
            readout: vk.alloc("pair.step.readout", &[48], DType::F32, Life::Persistent)?,
            part: vk.alloc("pair.step.part", &[3 * ng], DType::F32, Life::Persistent)?,
            zc: vk.alloc("pair.step.zc", &[ng], DType::F32, Life::Persistent)?,
            instruments,
        };
        for (i, s) in shapes.iter().enumerate() {
            ds.st.push(vk.alloc(&format!("pair.stepped.{}", NAMES[i]), s, DType::F32, Life::Persistent)?);
            ds.state.push(vk.alloc(&format!("pair.step.state.{}", NAMES[i]), &[4], DType::F32, Life::Persistent)?);
            let m = vk.alloc(&format!("pair.adam-m.{}", NAMES[i]), s, DType::F32, Life::Persistent)?;
            let v = vk.alloc(&format!("pair.adam-v.{}", NAMES[i]), s, DType::F32, Life::Persistent)?;
            // AdamW as it stands (a segment's opening moments, else zeros)
            vk.upload(&m, &opt.state[i].m.iter().map(|&x| x as f64).collect::<Vec<_>>())?;
            vk.upload(&v, &opt.state[i].v.iter().map(|&x| x as f64).collect::<Vec<_>>())?;
            ds.m.push(m);
            ds.v.push(v);
            let claim = match tie.and_then(|t| t.claims[i].as_ref()) {
                Some(c) => {
                    let words: Vec<u32> = c.chunks(32).map(|ch| ch.iter().enumerate().fold(0u32, |w, (b, &x)| w | ((x as u32) << b))).collect();
                    let t = vk.alloc(&format!("pair.claim.{}", NAMES[i]), &[words.len()], DType::F32, Life::Persistent)?;
                    vk.upload_words(&t, &words)?;
                    Some(t)
                }
                None => None,
            };
            ds.claim.push(claim);
        }
        Ok(ds)
    }

    /// One step on the device, every kernel recorded: keep_unless_new's cut by the device's own radix select, the mask, torch's
    /// ties adopted (a replay's record), AdamW, the sums zeroed. With instruments on, the fingerprints and counts reduce on the
    /// device and are read home once at the step's end; off, nothing is read.
    #[allow(clippy::too_many_arguments)]
    fn step<D: Device + 'static>(
        &mut self,
        tape: &mut Tape<D>,
        p: &[Tensor],
        opt: &mut AdamW,
        acc: &[Tensor],
        lr: f64,
        after_row: usize,
        tie: Option<&Tie>,
        s_i: usize,
        whole: bool,
        ph: &mut [f64; 6],
        t0: std::time::Instant,
        sink: &mut dyn FnMut(StepView) -> Result<()>,
    ) -> Result<()> {
        use super::sit_mask::{top_k, Mode};
        let mut ties = [TieRead::default(); 6];
        let mut rec_on = [false; 6];
        let mut fp = [StepFp::default(); 6];
        // AdamW's scalars as round::adamw hands them (its update count moves here, its loop runs on the device)
        let consts = opt.next_consts(lr);
        let record = tie.and_then(|t| t.ties.get(s_i));
        if let Some(t) = tie {
            if !t.ties.is_empty() && record.is_none() {
                bail!("step {s_i} past the tie record's {} steps", t.ties.len());
            }
        }
        let grads = if whole { Some(read_all(tape, acc)?) } else { None };
        let ins = self.instruments;
        let vk = as_vk(&mut tape.dev).unwrap();
        if ins {
            vk.zero_tensor(&self.counters)?;
        }
        let band = tie.map_or(0.0, |t| t.band) as f32;
        for i in 0..6 {
            let n = acc[i].numel();
            let claim = self.claim[i].as_ref();
            let at = 4 * i as u32;
            match (tie.map(|t| &t.mode), claim) {
                (Some(Mode::KeepUnlessNew { new, .. }), Some(c)) => {
                    vk.rs_kth(&acc[i], top_k(*new, n), &self.hist, &self.state[i])?;
                    vk.rs_mask(&acc[i], &self.st[i], Some(c), &self.state[i], &self.counters, at, band)?;
                    if let Some(rec) = record.map(|r| &r[i]) {
                        vk.rs_adopt(&acc[i], &self.st[i], rec, &self.state[i], &self.counters, at, band)?;
                        ties[i].adopted = rec.len();
                        rec_on[i] = true;
                    }
                }
                (Some(Mode::Plain { .. }), Some(c)) => {
                    vk.sit_mask(&acc[i], &self.st[i], Some(c), f32::INFINITY, 0.0)?;
                }
                _ => {
                    vk.rs_mask(&acc[i], &self.st[i], None, &self.state[i], &self.counters, at, 0.0)?;
                }
            }
            if ins {
                vk.rs_fingerprint(&acc[i], Some(&self.st[i]), &self.part, &self.zc, &self.readout, 8 * i as u32)?;
            }
            vk.sit_adamw(&self.st[i], &p[i], &self.m[i], &self.v[i], consts)?;
        }
        ph[4] += t0.elapsed().as_secs_f64();
        let t1 = std::time::Instant::now();
        for i in 0..6 {
            if ins {
                vk.rs_fingerprint(&p[i], None, &self.part, &self.zc, &self.readout, 8 * i as u32 + 4)?;
            }
            vk.zero_tensor(&acc[i])?;
        }
        if ins {
            // one read home a step: the readout, the counters, the output bias (each after the one flush)
            let r = vk.download(&self.readout)?;
            let c = vk.read_words(&self.counters)?;
            let b = vk.download(&p[5])?;
            for i in 0..6 {
                let (g, w) = (&r[8 * i..8 * i + 4], &r[8 * i + 4..8 * i + 8]);
                fp[i].g = Some([g[0], g[1], g[2]]);
                fp[i].zeroed = Some(g[3] as usize);
                fp[i].w = [w[0], w[1], w[2]];
                if rec_on[i] {
                    let (near, flipped, rec_near) = (c[4 * i], c[4 * i + 1], c[4 * i + 2]);
                    ties[i] = TieRead { adopted: ties[i].adopted, flipped: flipped as usize, outside: near.saturating_sub(rec_near) as usize, outside_nearest: 1.0 };
                }
            }
            fp[5].w0 = b[0] as f32;
        }
        vk.settle()?;
        ph[5] += t1.elapsed().as_secs_f64();
        let (stepped, w) = if whole { (Some(read_all(tape, &self.st)?), Some(read_all(tape, p)?)) } else { (None, None) };
        sink(StepView { after_row, no_grad: false, grads: grads.as_deref(), stepped: stepped.as_deref(), w: w.as_deref(), fp, phase: ph, ties })
    }
}
