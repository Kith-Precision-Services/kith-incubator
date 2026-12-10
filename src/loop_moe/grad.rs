//! Its backward on P3's tape: the walk from the first adapter visit to the loss written as the fixed op set, so the
//! o_proj LoRA gradients are the tape's reverse, never a finite difference of the forward.
//!
//! The visits before the first one an adapter acts at carry no gradient to it; they are walked once off the tape (the
//! prefix, `Body::prefix`, up to `Body::first_adapter_visit`) and handed in as inputs. From the fork on every visit
//! is ops on the tape: its attention (L2-clipped heads, dynamic and static short convolutions, relative bias by
//! distance, the sliding or causal mask, a sink per row), the attn_res reads, the message gates, its router (the
//! choice read off the forward, the chosen weights carrying gradient) and its fused experts, the final read and norm,
//! and its lean head with its softcap. Each attention site's A and B (C1: q, k, v and o) are leaves with gradient; a
//! looped site is one pair worn on each of its passes, so the tape sums its three passes into one gradient.
//!
//! Composed from P3 (`core::Tape`, `core::Op`, `cpu::CpuDevice`): no op of its own. The masked-delta form (P7's TIE/mask)
//! is walked as `free . (s B A)` with `free` an input, so no claimed coordinate moves A or B, on every walk: plain,
//! seeded and checkpointed alike (a region's replay walks the same `site`). P5a's expert LoRA is refused here: off until
//! the witness.
//!
//! `Body::adapter_grads_checkpointed` walks each visit inside one of P3's checkpoint regions: its activations are freed
//! and the backward replays the visit, one region at a time (`Tape::run_backward` drops a replay's nodes before the next),
//! so at most one layer's recompute is live (architecture spec 4c). Its router chooses again in the replay, so the replay's
//! top-k must be the forward's at every visit (architecture spec T2, F2): the CPU reference is deterministic, so it is, and
//! the `route` and `live` records (tests only, no cost in a build) are how the tests read it. With L1 on
//! (INCUBATOR_LIFT_LOOP_RECOMPUTE, `Walk::Lifted`) the replay instead walks the route its forward kept (T2, the law that holds
//! when a later lift changes a kernel under the recompute), and a later pass's message read is made inside its visit's
//! region from the previous pass's states, so its attention is recomputed in the backward and never held (T1). The step's backward is
//! this walk seeded with the loss module's dh (`Body::adapter_grads_checkpointed_seeded`). The inputs a region uploads
//! (the visit's experts) live until `end_step`, so on its real body the region frees its activations but not its
//! experts' f32 copies yet.

use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::rc::Rc;
use std::sync::Arc;

use crate::core::{DType, Life, MaskKind, Op, Tape, Tensor};
use crate::cpu::{CpuDevice, Real as CpuReal};
use crate::lora::Proj;

use super::adapter::Adapter;
use super::body::{Attn, Body, Gate, InNorm, Layer, Sconv, W};
use super::forward::{Prefix, Stream, Visit};
use super::held::Tensor as Held;
use super::BodyError;

/// The loss its targets read and the gradient of every o_proj site, in the adapter's order.
#[derive(Debug, Clone)]
pub struct Grads {
    /// summed cross-entropy of the targets (`F.cross_entropy(..., reduction="sum")`)
    pub loss: f64,
    /// per site: `(dA [r, in], dB [out, r])`
    pub sites: Vec<(Vec<f64>, Vec<f64>)>,
    /// the first visit on the tape (the fork); None when nothing is worn
    pub fork: Option<usize>,
    /// seeded by targets: the cross-entropy's own gradient on its hidden states (`[T, hidden]`, what the lean head handed
    /// the reverse). Seeding `adapter_grads_seeded` with it is `adapter_grads`, bit for bit (R-SEEDED: one reverse, the
    /// seed its only difference). None when the seed was the loss module's dh (the caller holds it).
    pub dh: Option<Vec<f64>>,
}

fn walk_err(e: crate::core::CoreError) -> BodyError {
    BodyError::Walk(format!("tape: {e}"))
}

type R<T> = Result<T, BodyError>;

fn ids(v: impl IntoIterator<Item = usize>) -> Rc<[u32]> {
    v.into_iter().map(|i| i as u32).collect::<Vec<_>>().into()
}

fn shape(v: &[usize]) -> Rc<[usize]> {
    Rc::from(v.to_vec())
}

#[derive(Clone)]
struct TStream {
    h: Tensor,
    blocks: Vec<Tensor>,
    pre_loop: Option<(Tensor, Vec<Tensor>)>,
    prev: Option<(Tensor, Vec<Tensor>)>,
}

/// Where the walk stands: the visit's index in `Body::visits`, its loop pass, and which run of it (0 the forward, 1 a
/// checkpoint region's replay in the backward).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct At {
    pub visit: usize,
    pub pass: usize,
    pub run: usize,
}

/// What a checkpoint region's replay owns: the body and the adapter, since a region outlives the walker's borrows.
struct Owned {
    body: Body,
    adapter: Adapter,
}

type Held2 = Rc<RefCell<HashMap<(usize, Vec<usize>), Tensor>>>;

/// L6 (INCUBATOR_LIFT_KEEP_BASE, architecture spec T7): its base expert outputs (each visit's two grouped matmuls, gate_up then
/// down) kept from its region's forward and read by the replay instead of recomputed (`Tape::op_kept`: the backward is the
/// op's own), under a byte budget (the bytes it really holds: f64 values, KEEP_VALUE_BYTES each); past it the earliest visits are dropped first, since the replay
/// walks back from the last. A replay with nothing kept for its visit computes as arc 1 does, and so does one whose route is
/// not the one its output was kept under (arc 1's replay chooses again, and a near tie can flip it: the kept output is the
/// forward route's, never the replay's), counted in `missed`.
#[derive(Clone, Debug, Default)]
pub(crate) struct KeepBase {
    pub budget: usize,
    pub used: usize,
    pub peak: usize,
    held: std::collections::BTreeMap<(usize, u8), (Rc<[u32]>, Vec<f64>)>,
    /// how many outputs were kept, dropped (evicted or never fit) and read back by a replay; the (visit, proj) each replay read
    pub kept: usize,
    pub dropped: usize,
    pub hits: Vec<(usize, u8)>,
    /// a replay whose route was not the kept output's (computed as arc 1 does, the kept output dropped)
    pub missed: usize,
}

/// The bytes KeepBase holds a kept value at: the replay reads back the forward's f64 read of it (red on regression: the budget counts
/// what is really held, never the f32 it would store it as).
const KEEP_VALUE_BYTES: usize = std::mem::size_of::<f64>();

impl KeepBase {
    pub fn new(budget: usize) -> Self {
        KeepBase { budget, ..Default::default() }
    }

    fn put(&mut self, key: (usize, u8), ids: Rc<[u32]>, v: Vec<f64>) {
        // a key put again (a second run 0 of one visit) gives its old output's bytes back first: never counted twice
        if let Some((_, old)) = self.held.remove(&key) {
            self.used -= old.len() * KEEP_VALUE_BYTES;
        }
        let b = v.len() * KEEP_VALUE_BYTES;
        while self.used + b > self.budget {
            match self.held.keys().next().copied().filter(|&first| first < key) {
                Some(first) => {
                    let (_, gone) = self.held.remove(&first).expect("the first key is held");
                    self.used -= gone.len() * KEEP_VALUE_BYTES;
                    self.dropped += 1;
                }
                None => {
                    self.dropped += 1;
                    return;
                }
            }
        }
        self.used += b;
        self.peak = self.peak.max(self.used);
        self.kept += 1;
        self.held.insert(key, (ids, v));
    }

    /// The output kept for `key`, only when it was kept under the same route `ids`
    fn take(&mut self, key: (usize, u8), ids: &[u32]) -> Option<Vec<f64>> {
        let (kept_ids, v) = self.held.remove(&key)?;
        self.used -= v.len() * KEEP_VALUE_BYTES;
        if *kept_ids != *ids {
            self.missed += 1;
            return None;
        }
        self.hits.push(key);
        Some(v)
    }
}

/// L6's budget for a checkpointed walk as the process's INCUBATOR_LIFT_KEEP_BASE names it: off (unset) none; on, 4% of the
/// memory the box can give (the GTT's free bytes, else MemAvailable: fused-kernel's "4% budget", their evidence); a box that reads
/// neither, or a value other than unset or 1, refused by name.
fn keep_base_budget() -> Result<Option<usize>, BodyError> {
    match crate::lift::on(crate::lift::Lift::KeepBase) {
        Ok(false) => Ok(None),
        Ok(true) => match crate::vk::gtt::gtt_free().or_else(crate::vk::gtt::mem_available) {
            Some(free) => Ok(Some((free / 25) as usize)),
            None => Err(BodyError::Walk("L6 on: neither the GTT nor MemAvailable reads on this box, so no budget is named".into())),
        },
        Err(e) => Err(BodyError::Walk(e.to_string())),
    }
}

#[cfg(test)]
thread_local! {
    /// the last checkpointed walk's L6 record on this thread (tests read the budget, the drops and the replay's hits)
    pub(crate) static LAST_KEEP: RefCell<Option<KeepBase>> = const { RefCell::new(None) };
}

/// L1's kept route: each visit's (token, expert) choices as its forward (run 0) made them, read by the replay.
type Routes = Rc<RefCell<HashMap<usize, Vec<(usize, usize)>>>>;

/// How its backward is walked: plain (every activation on the tape), checkpointed (each visit a region, arc 1), or
/// checkpointed with L1 (INCUBATOR_LIFT_LOOP_RECOMPUTE, architecture spec T1 + T2): the loop's message read made inside the
/// visit's region from the previous pass's states (so its attention is recomputed, never held), and the replay walking the
/// forward's kept route instead of choosing again.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Walk {
    Plain,
    Checkpointed,
    Lifted,
}

impl Walk {
    /// The checkpointed walk as the process's INCUBATOR_LIFT_LOOP_RECOMPUTE names it (a value other than unset or `1`
    /// refused by name).
    fn checkpointed() -> Result<Walk, BodyError> {
        match crate::lift::on(crate::lift::Lift::LoopRecompute) {
            Ok(true) => Ok(Walk::Lifted),
            Ok(false) => Ok(Walk::Checkpointed),
            Err(e) => Err(BodyError::Walk(e.to_string())),
        }
    }
}

/// The messages a visit's layer reads: none (the first pass), made on the tape before the region, or (L1) made inside the
/// region from the previous pass's h and blocks at query offset `off`.
enum Msgs<'b> {
    None,
    Made(&'b [Tensor]),
    Recompute { ph: &'b Tensor, pb: &'b [Tensor], off: usize },
}

struct Walker<'a, D: CpuReal> {
    body: &'a Body,
    tape: &'a mut Tape<CpuDevice<D>>,
    t: usize,
    /// one counter for every input name this walk issues, its regions' replays too (a tape name is never reused)
    seq: Rc<Cell<usize>>,
    /// a held weight uploaded once per walk, by its Arc and the shape it is read as (inputs outlive a region)
    held: Held2,
    /// per attention site (q, k, v or o): (A, B) leaves
    sites: Vec<(Tensor, Tensor)>,
    adapter: &'a Adapter,
    at: At,
    /// Some: each visit is walked inside a checkpoint region (`Body::adapter_grads_checkpointed`)
    ckpt: Option<Rc<Owned>>,
    /// L1 on (`Walk::Lifted`): messages made in the region, the replay on the kept route
    lift1: bool,
    routes: Routes,
    /// L6 on (a checkpointed walk with a budget): the base expert outputs kept for the replay
    keep: Option<Rc<RefCell<KeepBase>>>,
}

impl<'a, D: CpuReal + 'static> Walker<'a, D> {
    fn name(&mut self, tag: &str) -> String {
        let n = self.seq.get() + 1;
        self.seq.set(n);
        format!("{tag}.{n}")
    }

    fn op(&mut self, op: Op, ins: &[&Tensor]) -> R<Tensor> {
        self.tape.op(op, ins).map_err(walk_err)
    }

    fn input(&mut self, tag: &str, shape: &[usize], data: &[f64]) -> R<Tensor> {
        let n = self.name(tag);
        self.tape.input(&n, shape, DType::F32, data).map_err(walk_err)
    }

    fn zeros(&mut self, shape: &[usize]) -> R<Tensor> {
        let n: usize = shape.iter().product();
        self.input("zeros", shape, &vec![0.0; n])
    }

    /// A held weight read as `shape` (its element count), uploaded once per walk.
    fn w(&mut self, t: &W, shape: &[usize]) -> R<Tensor> {
        let key = (Arc::as_ptr(t) as usize, shape.to_vec());
        if let Some(x) = self.held.borrow().get(&key) {
            return Ok(x.clone());
        }
        if shape.iter().product::<usize>() != t.len() {
            return Err(BodyError::Walk(format!("weight of {} values read as {shape:?}", t.len())));
        }
        let data: Vec<f64> = (0..t.len()).map(|i| t.at(i) as f64).collect();
        let x = self.input("w", shape, &data)?;
        self.held.borrow_mut().insert(key, x.clone());
        Ok(x)
    }

    fn w2(&mut self, t: &W) -> R<Tensor> {
        let s = [t.rows(), t.cols()];
        self.w(t, &s)
    }

    fn linear(&mut self, x: &Tensor, w: &W) -> R<Tensor> {
        let wt = self.w2(w)?;
        self.op(Op::Matmul { ta: false, tb: true }, &[x, &wt])
    }

    fn reshape(&mut self, x: &Tensor, s: &[usize]) -> R<Tensor> {
        self.op(Op::Reshape { shape: shape(s) }, &[x])
    }

    fn permute(&mut self, x: &Tensor, p: &[usize]) -> R<Tensor> {
        self.op(Op::Permute { perm: shape(p) }, &[x])
    }

    fn add(&mut self, a: &Tensor, b: &Tensor) -> R<Tensor> {
        self.op(Op::Add, &[a, b])
    }

    fn mul(&mut self, a: &Tensor, b: &Tensor) -> R<Tensor> {
        self.op(Op::Mul, &[a, b])
    }

    fn scale(&mut self, a: &Tensor, s: f64) -> R<Tensor> {
        self.op(Op::Scale(s), &[a])
    }

    /// RMSNorm over rows of width `d` (the tensor's last dim), weighted or not.
    fn rms(&mut self, x: &Tensor, w: Option<&W>, eps: f64) -> R<Tensor> {
        let y = self.op(Op::RmsNorm { eps }, &[x])?;
        match w {
            Some(w) => {
                let d = *x.shape.last().expect("a row");
                let wt = self.w(w, &[d])?;
                self.mul(&y, &wt)
            }
            None => Ok(y),
        }
    }

    /// Rows `rows` of `x [N, D]` gathered.
    fn rows(&mut self, x: &Tensor, rows: impl IntoIterator<Item = usize>) -> R<Tensor> {
        self.op(Op::GetRows { ids: ids(rows) }, &[x])
    }

    /// `[S]` tensors of `[T, D]` stacked into `[S * T, D]` (source-major).
    fn stack(&mut self, parts: &[Tensor]) -> R<Tensor> {
        let (t, d) = (parts[0].shape[0], parts[0].shape[1]);
        let mut acc = self.zeros(&[parts.len() * t, d])?;
        for (s, p) in parts.iter().enumerate() {
            acc = self.op(Op::ScatterAdd { ids: ids(s * t..(s + 1) * t) }, &[&acc, p])?;
        }
        Ok(acc)
    }

    /// Scale each head vector by `scale[head]` (when given), clip its L2 norm to `thr`, and with `log` scale it by
    /// `1 + alpha * ln(max((pos + 1) / n_floor, 1))`.
    fn head_norm(&mut self, x: &Tensor, heads: usize, d: usize, scale: Option<&W>, thr: f64, log: Option<(f64, usize)>) -> R<Tensor> {
        let t = self.t;
        let mut y = self.reshape(x, &[t, heads, d])?;
        if let Some(s) = scale {
            let st = self.w(s, &[heads, d])?;
            y = self.mul(&y, &st)?;
        }
        y = self.op(Op::L2Clip { thr, eps: 1e-6 }, &[&y])?;
        if let Some((alpha, floor)) = log {
            let tau: Vec<f64> = (0..t)
                .flat_map(|ti| {
                    let ratio = ((ti + 1) as f64 / floor as f64).max(1.0);
                    std::iter::repeat_n(1.0 + alpha * ratio.ln(), heads * d)
                })
                .collect();
            let tt = self.input("tau", &[t, heads, d], &tau)?;
            y = self.mul(&y, &tt)?;
        }
        self.reshape(&y, &[t, heads * d])
    }

    /// Its static short conv on `[T, C]` with `w [C, K]` oldest tap first: `(conv + x) / sqrt(K + 1)`.
    fn static_conv(&mut self, x: &Tensor, w: &Tensor, k: usize) -> R<Tensor> {
        let c = self.op(Op::ConvShort, &[x, w])?;
        let y = self.add(&c, x)?;
        self.scale(&y, 1.0 / ((k + 1) as f64).sqrt())
    }

    /// `x [T, C]` shifted down by `lag` rows, zeros before 0.
    fn shifted(&mut self, x: &Tensor, lag: usize) -> R<Tensor> {
        let (t, c) = (x.shape[0], x.shape[1]);
        if lag == 0 {
            return Ok(x.clone());
        }
        let z = self.zeros(&[t, c])?;
        let src = self.rows(x, 0..t - lag)?;
        self.op(Op::ScatterAdd { ids: ids(lag..t) }, &[&z, &src])
    }

    /// Its dynamic short conv: taps `static[lag][ch] + proj(input)[t][head * K + lag]`, lag 0 the current token, then
    /// `(conv + x) / sqrt(2K + 1)`.
    fn dynamic_conv(&mut self, x: &Tensor, dyn_in: &Tensor, heads: usize, sw: &W, proj: &W, k: usize) -> R<Tensor> {
        let (t, c) = (x.shape[0], x.shape[1]);
        let per = c / heads;
        let dw = self.linear(dyn_in, proj)?; // [T, heads * K]
        let mut w = vec![0f64; c * k];
        for lag in 0..k {
            for ch in 0..c {
                w[ch * k + (k - 1 - lag)] = sw.at(lag * c + ch) as f64;
            }
        }
        let wst = self.input("sconv.static", &[c, k], &w)?;
        let mut y = self.op(Op::ConvShort, &[x, &wst])?;
        let dwt = self.permute(&dw, &[1, 0])?; // [heads * K, T]
        for lag in 0..k.min(t) {
            let sh = self.shifted(x, lag)?;
            let taps = self.rows(&dwt, (0..c).map(|ch| (ch / per) * k + lag))?; // [C, T]
            let taps = self.permute(&taps, &[1, 0])?;
            let term = self.mul(&sh, &taps)?;
            y = self.add(&y, &term)?;
        }
        let y = self.add(&y, x)?;
        self.scale(&y, 1.0 / ((2 * k + 1) as f64).sqrt())
    }

    /// attn_res: each of `nq` queries (rows `q_off..` of `queries`, `[nq, hidden]`) reads the normed sources (the block
    /// states and the partial state) by softmax over `q . s / sqrt(hidden)`.
    fn attn_res(&mut self, blocks: &[Tensor], partial: &Tensor, queries: &W, q_off: usize, nq: usize) -> R<Vec<Tensor>> {
        let (t, h) = (self.t, self.body.cfg.hidden_size);
        let mut srcs = Vec::with_capacity(blocks.len() + 1);
        for b in blocks.iter().chain(std::iter::once(partial)) {
            srcs.push(self.rms(b, None, 1e-6)?);
        }
        let ns = srcs.len();
        let st = self.stack(&srcs)?; // [S * T, h]
        let st = self.reshape(&st, &[ns, t, h])?;
        let st = self.permute(&st, &[1, 0, 2])?; // [T, S, h]
        let q: Vec<f64> = (0..nq * h).map(|i| queries.at(q_off + i) as f64).collect();
        let qt = self.input("attn_res.q", &[nq, h], &q)?;
        let flat = self.reshape(&st, &[t * ns, h])?;
        let lg = self.op(Op::Matmul { ta: false, tb: true }, &[&flat, &qt])?; // [T * S, nq]
        let lg = self.reshape(&lg, &[t, ns, nq])?;
        let lg = self.permute(&lg, &[0, 2, 1])?; // [T, nq, S]
        let lg = self.scale(&lg, (h as f64).powf(-0.5))?;
        let lg = self.reshape(&lg, &[t * nq, ns])?;
        let p = self.op(Op::SoftmaxSink, &[&lg])?;
        let p = self.reshape(&p, &[t, nq, ns])?;
        let o = self.op(Op::Bmm { ta: false, tb: false }, &[&p, &st])?; // [T, nq, h]
        let o = self.permute(&o, &[1, 0, 2])?;
        let o = self.reshape(&o, &[nq, t * h])?;
        let mut out = Vec::with_capacity(nq);
        for qi in 0..nq {
            let r = self.rows(&o, [qi])?;
            out.push(self.reshape(&r, &[t, h])?);
        }
        Ok(out)
    }

    fn message_gate(&mut self, x: &Tensor, msg: &Tensor, g: &Gate) -> R<Tensor> {
        let body = self.body;
        let c = &body.cfg;
        let (h, eps) = (c.hidden_size, c.rms_norm_eps);
        let nx = self.rms(x, None, eps)?;
        let nm = self.rms(msg, None, eps)?;
        // down over [nx | nm]: the weight's two halves, so no concat is walked
        let r = g.down.rows();
        let half = |o: usize| -> Vec<f64> {
            (0..r).flat_map(|row| (0..h).map(move |i| (row, i))).map(|(row, i)| g.down.at(row * 2 * h + o + i) as f64).collect()
        };
        let (d1, d2) = (half(0), half(h));
        let w1 = self.input("gate.down.x", &[r, h], &d1)?;
        let w2 = self.input("gate.down.m", &[r, h], &d2)?;
        let a = self.op(Op::Matmul { ta: false, tb: true }, &[&nx, &w1])?;
        let b = self.op(Op::Matmul { ta: false, tb: true }, &[&nm, &w2])?;
        let low = self.add(&a, &b)?;
        let forget = self.linear(&low, &g.forget)?;
        let gain = self.linear(&low, &g.message)?;
        let tf = self.op(Op::Softcap { cap: 1.0 }, &[&forget])?;
        let tg = self.op(Op::Softcap { cap: 1.0 }, &[&gain])?;
        let fx = self.mul(&tf, x)?;
        let fx = self.scale(&fx, -1.0)?;
        let gm = self.mul(&tg, msg)?;
        let y = self.add(x, &fx)?;
        self.add(&y, &gm)
    }

    /// `[T, heads, d]` per-head rows laid head-major `[heads, T, d]`, a key/value head repeated over its query group.
    fn heads(&mut self, x: &Tensor, heads: usize, d: usize, group: usize) -> R<Tensor> {
        let t = self.t;
        let y = self.reshape(x, &[t, heads, d])?;
        let y = self.permute(&y, &[1, 0, 2])?;
        if group == 1 {
            return Ok(y);
        }
        let y = self.reshape(&y, &[heads, t * d])?;
        let y = self.rows(&y, (0..heads * group).map(|hq| hq / group))?;
        self.reshape(&y, &[heads * group, t, d])
    }

    #[allow(clippy::too_many_arguments)]
    fn core(&mut self, l: &Layer, q: &Tensor, k: &Tensor, v: &Tensor, rel: &Tensor, sinks: &Tensor) -> R<Tensor> {
        let body = self.body;
        let c = &body.cfg;
        let t = self.t;
        let (nh, nkv, hd) = c.attn_shape(l.idx);
        let (d_rel, ext) = (c.d_rel, c.rel_extent_of(l.idx));
        let window = l.sliding.then_some(c.sliding_window_size);
        let group = nh / nkv;
        let qh = self.heads(q, nh, hd, 1)?;
        let kh = self.heads(k, nkv, hd, group)?;
        let vh = self.heads(v, nkv, hd, group)?;
        let s = self.op(Op::Bmm { ta: false, tb: true }, &[&qh, &kh])?; // [nh, T, T]
        let s = self.scale(&s, (hd as f64).powf(-0.5))?;
        // its relative bias: table[h, i, dist] = rel[i, h] . rel_proj[:, dist], read at dist = i - j < ext
        let relh = self.heads(rel, nh, d_rel, 1)?;
        let relh = self.reshape(&relh, &[nh * t, d_rel])?;
        let rp = self.w(&l.attn.rel_proj, &[d_rel, ext])?;
        let table = self.op(Op::Matmul { ta: false, tb: false }, &[&relh, &rp])?; // [nh * T, ext]
        let n = nh * t * ext;
        let table = self.reshape(&table, &[n, 1])?;
        let pad = self.zeros(&[n + 1, 1])?;
        let table = self.op(Op::ScatterAdd { ids: ids(0..n) }, &[&pad, &table])?;
        let at: Vec<usize> = (0..nh)
            .flat_map(|h| (0..t).flat_map(move |i| (0..t).map(move |j| (h, i, j))))
            .map(|(h, i, j)| if j <= i && i - j < ext { (h * t + i) * ext + (i - j) } else { n })
            .collect();
        let bias = self.rows(&table, at)?;
        let bias = self.reshape(&bias, &[nh, t, t])?;
        let s = self.add(&s, &bias)?;
        let kind = match window {
            Some(window) => MaskKind::Sliding { window, offset: 0 },
            None => MaskKind::Causal { offset: 0 },
        };
        let s = self.op(Op::Mask { kind }, &[&s])?;
        let s = self.reshape(&s, &[nh * t, t])?;
        let sk = self.permute(sinks, &[1, 0])?; // [nh, T]
        let sk = self.reshape(&sk, &[nh * t])?;
        let p = self.op(Op::SoftmaxSink, &[&s, &sk])?; // one sink per row
        let p = self.reshape(&p, &[nh, t, t])?;
        let o = self.op(Op::Bmm { ta: false, tb: false }, &[&p, &vh])?; // [nh, T, hd]
        let o = self.permute(&o, &[1, 0, 2])?;
        self.reshape(&o, &[t, nh * hd])
    }

    fn conv(&mut self, x: &Tensor, input: &Tensor, s: &Sconv, kv_heads: usize) -> R<Tensor> {
        let k = self.body.cfg.conv_kernel_size;
        match s {
            Sconv::Static(w) => {
                let wt = self.w(w, &[x.shape[1], k])?;
                self.static_conv(x, &wt, k)
            }
            Sconv::Dynamic { static_w, proj } => self.dynamic_conv(x, input, kv_heads, static_w, proj, k),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn attention(&mut self, l: &Layer, q_in: &Tensor, k_in: &Tensor, v_in: &Tensor, pass: usize) -> R<Tensor> {
        let body = self.body;
        let c = &body.cfg;
        let a: &Attn = &l.attn;
        let (nh, nkv, hd) = c.attn_shape(l.idx);
        let log = (!l.sliding).then_some((c.log_scaling_alpha, c.log_scaling_n_floor));
        let (qk_thr, rel_thr, d_rel, eps, h) = (c.qk_l2_clip_threshold, c.rel_l2_clip_threshold, c.d_rel, c.rms_norm_eps, c.hidden_size);
        let q = self.site(q_in, &a.wq, Proj::Q, l.idx, pass)?;
        let q = self.head_norm(&q, nh, hd, Some(&a.q_scale), qk_thr, log)?;
        let k = self.site(k_in, &a.wk, Proj::K, l.idx, pass)?;
        let k = self.conv(&k, k_in, &a.k_sconv, nkv)?;
        let k = self.head_norm(&k, nkv, hd, None, qk_thr, None)?;
        let v = self.site(v_in, &a.wv, Proj::V, l.idx, pass)?;
        let v = self.conv(&v, v_in, &a.v_sconv, nkv)?;
        let v = self.reshape(&v, &[self.t * nkv, hd])?;
        let v = self.rms(&v, None, eps)?;
        let v = self.reshape(&v, &[self.t, nkv * hd])?;
        let rel = self.linear(q_in, &a.wr)?;
        let rel = self.head_norm(&rel, nh, d_rel, Some(&a.rel_scale), rel_thr, log)?;
        let sinks = self.linear(q_in, &a.sink)?;
        let o = self.core(l, &q, &k, &v, &rel, &sinks)?;
        let gate = self.linear(q_in, &a.gate)?;
        let gate = self.op(Op::Sigmoid, &[&gate])?;
        let o = self.mul(&o, &gate)?;
        let y = self.site(&o, &a.wo, Proj::O, l.idx, pass)?;
        debug_assert_eq!(y.shape, vec![self.t, h]);
        Ok(y)
    }

    /// `x @ w^T` plus every attention LoRA site worn on `proj` at this visit, its A and B leaves on the tape: the factor
    /// path `s (x A^T) B^T`, or the masked form `x (free . s B A)^T` (P7's TIE/mask: `free` is an input with no gradient,
    /// so A and B are moved only through the coordinates no earlier teaching claims)
    fn site(&mut self, x: &Tensor, w: &W, proj: Proj, layer: usize, pass: usize) -> R<Tensor> {
        let mut y = self.linear(x, w)?;
        let worn: Vec<usize> =
            (0..self.adapter.o_proj.len()).filter(|&i| self.adapter.o_proj[i].proj == proj && self.adapter.o_proj[i].worn_on(layer, pass)).collect();
        for i in worn {
            let s = &self.adapter.o_proj[i];
            let sc = s.scale();
            let (a_t, b_t) = self.sites[i].clone();
            let d = match (&s.masked, &s.free) {
                (None, _) => {
                    let mid = self.op(Op::Matmul { ta: false, tb: true }, &[x, &a_t])?; // [T, r]
                    self.op(Op::Matmul { ta: false, tb: true }, &[&mid, &b_t])? // [T, out]
                }
                (Some(_), Some(free)) => {
                    let ba = self.op(Op::Matmul { ta: false, tb: false }, &[&b_t, &a_t])?; // [out, in]
                    let mask: Vec<f64> = free.iter().map(|&f| if f { 1.0 } else { 0.0 }).collect();
                    let m = self.input("free", &ba.shape.clone(), &mask)?;
                    let dw = self.mul(&ba, &m)?;
                    self.op(Op::Matmul { ta: false, tb: true }, &[x, &dw])? // [T, out]
                }
                (Some(_), None) => {
                    return Err(BodyError::Adapter(format!(
                        "{} at layer {}: a masked delta with no free mask beside it is not walked (Adapter::from_masked carries both)",
                        s.proj.tml(),
                        s.layer
                    )))
                }
            };
            let d = self.scale(&d, sc)?;
            y = self.add(&y, &d)?;
        }
        Ok(y)
    }

    /// One of its base expert matmuls (`proj` 0 gate_up, 1 down): with L6 on, a region's forward keeps its output and the
    /// replay reads it back (`Tape::op_kept`), else computed as arc 1 does.
    fn grouped(&mut self, op: Op, ins: &[&Tensor], proj: u8) -> R<Tensor> {
        let Some(keep) = self.keep.clone() else { return self.op(op, ins) };
        let Op::GroupedMatmul { ids, .. } = &op else { return self.op(op, ins) };
        let (key, ids) = ((self.at.visit, proj), Rc::clone(ids));
        if self.at.run >= 1 {
            let kept = keep.borrow_mut().take(key, &ids);
            return match kept {
                Some(v) => self.tape.op_kept(op, ins, &v).map_err(walk_err),
                None => self.op(op, ins),
            };
        }
        let y = self.op(op, ins)?;
        let v = self.tape.read(&y).map_err(walk_err)?;
        keep.borrow_mut().put(key, ids, v);
        Ok(y)
    }

    /// A held tensor `[E, ..]` cut to the experts `hit` (in that order), read as `[hit, n, k]`.
    fn experts(&mut self, w: &Held, hit: &[usize], n: usize, k: usize) -> R<Tensor> {
        let per = n * k;
        if hit.iter().any(|&e| (e + 1) * per > w.len()) {
            return Err(BodyError::Walk("its experts are slid, not held (open_body_slid): its backward reads held experts".into()));
        }
        let data: Vec<f64> = hit.iter().flat_map(|&e| (0..per).map(move |i| w.at(e * per + i) as f64)).collect();
        self.input("experts", &[hit.len(), n, k], &data)
    }

    /// Its routed experts: the sigmoid router's choice read off the forward (scores + e_score_correction_bias, top-k),
    /// the chosen scores normed and scaled (gradient flows through them), each routed row through its expert.
    fn moe(&mut self, l: &Layer, x: &Tensor) -> R<Tensor> {
        let body = self.body;
        let c = &body.cfg;
        let (t, h, e, k, inter) = (self.t, c.hidden_size, c.n_routed_experts, c.num_experts_per_tok, c.moe_intermediate_size);
        let (gcap, ucap, route_scale) = (c.mlp_gate_softcap, c.mlp_up_softcap, c.route_scale);
        let logits = self.linear(x, &l.router)?;
        let scores = self.op(Op::Sigmoid, &[&logits])?;
        let sv = self.tape.read(&scores).map_err(walk_err)?;
        let bump = route::bump(self.at, l.idx);
        // L1 (T2): a replay walks the route its forward kept, never chooses again; a forward keeps what it chose
        let chosen: Vec<(usize, usize)> = if self.lift1 && self.at.run >= 1 {
            self.routes.borrow().get(&self.at.visit).cloned().ok_or_else(|| {
                BodyError::Walk(format!("visit {} (layer {}): a replay with no route kept by its forward", self.at.visit, l.idx))
            })?
        } else {
            let mut chosen = Vec::with_capacity(t * k); // (token, expert), token-major
            for ti in 0..t {
                let key = |i: usize| {
                    let x = sv[ti * e + i] + l.router_bias.at(i) as f64;
                    match bump {
                        Some((ei, d)) if ei == i => x + d,
                        _ => x,
                    }
                };
                let mut order: Vec<usize> = (0..e).collect();
                order.sort_by(|&a, &b| key(b).partial_cmp(&key(a)).unwrap_or(std::cmp::Ordering::Equal));
                chosen.extend(order[..k].iter().map(|&i| (ti, i)));
            }
            if self.lift1 {
                self.routes.borrow_mut().insert(self.at.visit, chosen.clone());
            }
            chosen
        };
        route::seen(self.at, l, &sv, &chosen);
        let flat = self.reshape(&scores, &[t * e, 1])?;
        let picked = self.rows(&flat, chosen.iter().map(|&(ti, i)| ti * e + i))?;
        let picked = self.reshape(&picked, &[t, k])?;
        let wts = self.op(Op::SumNorm { eps: 1e-20 }, &[&picked])?;
        let wts = self.scale(&wts, route_scale)?;
        let wts = self.reshape(&wts, &[t * k, 1])?;
        let mut hit: Vec<usize> = chosen.iter().map(|&(_, i)| i).collect();
        hit.sort_unstable();
        hit.dedup();
        let slot: HashMap<usize, usize> = hit.iter().enumerate().map(|(s, &i)| (i, s)).collect();
        let route: Rc<[u32]> = chosen.iter().map(|&(_, i)| slot[&i] as u32).collect::<Vec<_>>().into();
        let gu_w = self.experts(&l.gate_up, &hit, 2 * inter, h)?;
        let dn_w = self.experts(&l.down, &hit, h, inter)?;
        let rows = t * k;
        let xs = self.rows(x, chosen.iter().map(|&(ti, _)| ti))?; // [R, h]
        let gu = self.grouped(Op::GroupedMatmul { ids: route.clone(), tw: true }, &[&xs, &gu_w], 0)?; // [R, 2 inter]
        let gu = self.reshape(&gu, &[rows, 2, inter])?;
        let gu = self.permute(&gu, &[1, 0, 2])?;
        let gu = self.reshape(&gu, &[2, rows * inter])?;
        let g = self.rows(&gu, [0])?;
        let g = self.reshape(&g, &[rows, inter])?;
        let u = self.rows(&gu, [1])?;
        let u = self.reshape(&u, &[rows, inter])?;
        let gc = self.op(Op::Softcap { cap: gcap }, &[&g])?;
        let gs = self.op(Op::Sigmoid, &[&g])?;
        let uc = self.op(Op::Softcap { cap: ucap }, &[&u])?;
        let act = self.mul(&gc, &gs)?;
        let act = self.mul(&act, &uc)?;
        let out = self.grouped(Op::GroupedMatmul { ids: route, tw: true }, &[&act, &dn_w], 1)?; // [R, h]
        let ones = self.input("ones", &[1, h], &vec![1.0; h])?;
        let wx = self.op(Op::Matmul { ta: false, tb: false }, &[&wts, &ones])?; // [R, h]
        let out = self.mul(&out, &wx)?;
        let z = self.zeros(&[t, h])?;
        self.op(Op::ScatterAdd { ids: ids(chosen.iter().map(|&(ti, _)| ti)) }, &[&z, &out])
    }

    /// One decoder layer, as `Body::layer` reads it.
    fn layer(&mut self, l: &Layer, hs: &Tensor, blocks: &[Tensor], msgs: Option<&[Tensor]>, pass: usize) -> R<Tensor> {
        let body = self.body;
        let c = &body.cfg;
        let (eps, k) = (c.rms_norm_eps, c.conv_kernel_size);
        let h = c.hidden_size;
        let gates = l.gates.as_ref().filter(|_| msgs.is_some());
        let msg = |i: usize| msgs.expect("messages with gates")[i].clone();
        let (q_in, k_in, v_in) = match &l.in_norm {
            InNorm::One(w) => {
                let x = match &l.attention_query {
                    Some(q) => self.attn_res(blocks, hs, q, 0, 1)?.swap_remove(0),
                    None => hs.clone(),
                };
                match gates {
                    Some(g) => {
                        let q = self.message_gate(&x, &msg(0), &g.q)?;
                        let kk = self.message_gate(&x, &msg(1), &g.k)?;
                        let v = self.message_gate(&x, &msg(2), &g.v)?;
                        (self.rms(&q, Some(w), eps)?, self.rms(&kk, Some(w), eps)?, self.rms(&v, Some(w), eps)?)
                    }
                    None => {
                        let y = self.rms(&x, Some(w), eps)?;
                        (y.clone(), y.clone(), y)
                    }
                }
            }
            InNorm::Three(wq, wk, wv) => {
                let (mut qh, mut kh, mut vh) = match &l.attention_query {
                    Some(q) => {
                        let mut o = self.attn_res(blocks, hs, q, 0, 3)?;
                        let vh = o.pop().expect("three");
                        let kh = o.pop().expect("three");
                        (o.pop().expect("three"), kh, vh)
                    }
                    None => (hs.clone(), hs.clone(), hs.clone()),
                };
                if let Some(g) = gates {
                    qh = self.message_gate(&qh, &msg(0), &g.q)?;
                    kh = self.message_gate(&kh, &msg(1), &g.k)?;
                    vh = self.message_gate(&vh, &msg(2), &g.v)?;
                }
                (self.rms(&qh, Some(wq), eps)?, self.rms(&kh, Some(wk), eps)?, self.rms(&vh, Some(wv), eps)?)
            }
        };
        let a = self.attention(l, &q_in, &k_in, &v_in, pass)?;
        let pc = self.w(&l.post_attn_conv, &[h, k])?;
        let a = self.static_conv(&a, &pc, k)?;
        let mut own;
        let (blocks, residual): (&[Tensor], Tensor) = if l.boundary {
            own = blocks.to_vec();
            own.push(hs.clone());
            (&own, a)
        } else {
            let res = self.add(&a, hs)?;
            (blocks, res)
        };
        let mut x = self.attn_res(blocks, &residual, &l.mlp_query, 0, 1)?.swap_remove(0);
        if let Some(g) = gates {
            x = self.message_gate(&x, &msg(3), &g.mlp)?;
        }
        let xn = self.rms(&x, Some(&l.post_attn_norm), eps)?;
        let m = self.moe(l, &xn)?;
        let pm = self.w(&l.post_mlp_conv, &[h, k])?;
        let out = self.static_conv(&m, &pm, k)?;
        self.add(&out, &residual)
    }

    fn step(&mut self, s: &mut TStream, at: usize, v: Visit, pass_layers: (usize, usize)) -> R<()> {
        let body = self.body;
        self.at = At { visit: at, pass: v.pass, run: 0 };
        let h = body.cfg.hidden_size;
        let (start, _) = pass_layers;
        if v.pass >= 1 && v.layer == start {
            if v.pass == 1 {
                s.pre_loop = Some((s.h.clone(), s.blocks.clone()));
            } else {
                let (ph, pb) = s.pre_loop.clone().expect("the first pass keeps the pre-loop states");
                let prev_blocks = s.blocks[pb.len() + 1..].to_vec();
                s.prev = Some((std::mem::replace(&mut s.h, ph), prev_blocks));
                s.blocks = pb;
            }
        }
        let prev = (v.pass >= 2).then(|| s.prev.clone().expect("a later pass reads the one before"));
        // the message read's offset into a pass's kept outputs: read only on a loop pass (its layer is never below `start`,
        // Body::visits); a prelude or tail visit (pass 0) has none, and a walk forked in the prelude visits those too
        let off = if v.pass >= 1 { (v.layer - start) * 4 * h } else { 0 };
        let l = &body.layers[v.layer];
        let next = match (self.ckpt.clone(), prev) {
            (Some(own), Some((ph, pb))) if self.lift1 => self.region(own, v.layer, &s.h, &s.blocks, Msgs::Recompute { ph: &ph, pb: &pb, off })?,
            (ckpt, prev) => {
                let msgs = match prev {
                    Some((ph, pb)) => Some(self.attn_res(&pb, &ph, &body.message_query, off, 4)?),
                    None => None,
                };
                match ckpt {
                    None => self.layer(l, &s.h, &s.blocks, msgs.as_deref(), v.pass)?,
                    Some(own) => self.region(own, v.layer, &s.h, &s.blocks, msgs.as_deref().map_or(Msgs::None, Msgs::Made))?,
                }
            }
        };
        if l.boundary {
            let cur = std::mem::replace(&mut s.h, next);
            s.blocks.push(cur);
        } else {
            s.h = next;
        }
        Ok(())
    }

    /// One visit's layer inside a checkpoint region: handed the stream it reads (`h`, the blocks, the messages) and every
    /// site's A and B, it keeps only the layer's output; the backward runs the same closure again (run 1, the replay).
    fn region(&mut self, own: Rc<Owned>, layer: usize, h: &Tensor, blocks: &[Tensor], msgs: Msgs) -> R<Tensor> {
        let nb = blocks.len();
        let mut ins = Vec::with_capacity(2 + 2 * nb + 4 + 2 * self.sites.len());
        ins.push(h.clone());
        ins.extend_from_slice(blocks);
        // what follows the blocks: the made messages (nm of them), or L1's previous pass (its h, then its npb blocks)
        let (nm, npb, off) = match msgs {
            Msgs::None => (0, None, 0),
            Msgs::Made(m) => {
                ins.extend_from_slice(m);
                (m.len(), None, 0)
            }
            Msgs::Recompute { ph, pb, off } => {
                ins.push(ph.clone());
                ins.extend_from_slice(pb);
                (1 + pb.len(), Some(pb.len()), off)
            }
        };
        for (a, b) in &self.sites {
            ins.push(a.clone());
            ins.push(b.clone());
        }
        let (at, t, seq, held, routes, lift1, keep) = (self.at, self.t, Rc::clone(&self.seq), Rc::clone(&self.held), Rc::clone(&self.routes), self.lift1, self.keep.clone());
        let runs = Cell::new(0usize);
        let f = move |tape: &mut Tape<CpuDevice<D>>, ins: &[Tensor]| -> crate::core::Result<Vec<Tensor>> {
            let run = runs.get();
            runs.set(run + 1);
            let (h, rest) = ins.split_first().expect("the region is handed its stream");
            let (blocks, rest) = rest.split_at(nb);
            let (msgs, sites) = rest.split_at(nm);
            let mut w = Walker {
                body: &own.body,
                tape,
                t,
                seq: Rc::clone(&seq),
                held: Rc::clone(&held),
                sites: sites.chunks(2).map(|p| (p[0].clone(), p[1].clone())).collect(),
                adapter: &own.adapter,
                at: At { run, ..at },
                ckpt: None,
                lift1,
                routes: Rc::clone(&routes),
                keep: keep.clone(),
            };
            let l = &own.body.layers[layer];
            let before = live::count(&w.tape.dev);
            let made;
            let msgs = match npb {
                None => (nm > 0).then_some(msgs),
                Some(_) => {
                    let (ph, pb) = msgs.split_first().expect("L1's region is handed the previous pass");
                    made = w.attn_res(pb, ph, &own.body.message_query, off, 4).map_err(|e| crate::core::CoreError::Region(format!("visit {} (layer {layer}) message read: {e}", at.visit)))?;
                    Some(made.as_slice())
                }
            };
            match w.layer(l, h, blocks, msgs, at.pass) {
                Ok(y) => {
                    live::region(At { run, ..at }, layer, before, live::count(&w.tape.dev));
                    Ok(vec![y])
                }
                Err(e) => Err(crate::core::CoreError::Region(format!("visit {} (layer {layer}): {e}", at.visit))),
            }
        };
        let mut out = self.tape.checkpoint(&ins, f).map_err(walk_err)?;
        Ok(out.remove(0))
    }

    /// The prefix's streams handed in: inputs with no gradient (nothing before the fork wears an adapter).
    fn take(&mut self, s: &Stream<f64>) -> R<TStream> {
        let (t, h) = (self.t, self.body.cfg.hidden_size);
        let up = |w: &mut Self, x: &[f64]| w.input("prefix", &[t, h], x);
        let many = |w: &mut Self, xs: &[Vec<f64>]| -> R<Vec<Tensor>> { xs.iter().map(|x| w.input("prefix", &[t, h], x)).collect() };
        let hh = up(self, &s.h)?;
        let blocks = many(self, &s.blocks)?;
        let pre_loop = match &s.pre_loop {
            Some((a, b)) => Some((up(self, a)?, many(self, b)?)),
            None => None,
        };
        let prev = match &s.prev {
            Some((a, b)) => Some((up(self, a)?, many(self, b)?)),
            None => None,
        };
        Ok(TStream { h: hh, blocks, pre_loop, prev })
    }
}

impl Body {
    /// The summed cross-entropy of `targets` and every o_proj LoRA gradient, by the reverse of P3's tape over its walk
    /// from the first adapter visit (`D`: the CPU reference's scalar, f64 for the reads against torch autograd, f32 for
    /// its real body). A looped site's gradient is the sum over the passes it is worn on, as the tape sums a leaf read
    /// three times.
    pub fn adapter_grads<D: CpuReal + 'static>(&self, ids: &[u32], targets: &[u32], adapter: &Adapter) -> Result<Grads, BodyError> {
        self.walk_grads::<D>(ids, targets, adapter, Walk::Plain, None)
    }

    /// `adapter_grads` with every visit from the fork walked inside one of P3's checkpoint regions: the same loss and
    /// gradients bit for bit, each visit's activations freed and replayed in the backward, its route replayed with them
    /// (the replay's top-k the forward's at every visit: `checkpoint_recompute_replays_the_route`). The masked-delta form
    /// (P7's TIE/mask, every C1 site its sit wears) is walked in the region exactly as on the plain walk.
    pub fn adapter_grads_checkpointed<D: CpuReal + 'static>(&self, ids: &[u32], targets: &[u32], adapter: &Adapter) -> Result<Grads, BodyError> {
        self.walk_grads::<D>(ids, targets, adapter, Walk::checkpointed()?, keep_base_budget()?)
    }

    /// `adapter_grads` walked as `walk` names with L6's budget `keep` (None: off), the lifts handed in rather than read from
    /// the process (the tests' door).
    #[cfg(test)]
    #[allow(dead_code)]
    pub(crate) fn adapter_grads_walked<D: CpuReal + 'static>(&self, ids: &[u32], targets: &[u32], adapter: &Adapter, walk: Walk, keep: Option<usize>) -> Result<Grads, BodyError> {
        self.walk_grads::<D>(ids, targets, adapter, walk, keep)
    }

    /// The step's backward (`round::body::HerBody::step_backward`): the checkpointed walk above, seeded with the loss
    /// module's `dh` (`[T, hidden]`) instead of a cross-entropy of targets. One region's recompute is live at a time.
    pub fn adapter_grads_checkpointed_seeded<D: CpuReal + 'static>(&self, ids: &[u32], adapter: &Adapter, dh: &[f64]) -> Result<Grads, BodyError> {
        self.check_dh(ids, dh)?;
        self.grads_on_tape::<D>(ids, adapter, Seed::Hidden(dh), Walk::checkpointed()?, keep_base_budget()?)
    }

    /// The cross-entropy of targets through its lean head, plain or checkpointed: the one door both callers above share.
    fn walk_grads<D: CpuReal + 'static>(&self, ids: &[u32], targets: &[u32], adapter: &Adapter, walk: Walk, keep: Option<usize>) -> Result<Grads, BodyError> {
        if targets.len() != ids.len() {
            return Err(BodyError::Walk(format!("{} targets for {} tokens", targets.len(), ids.len())));
        }
        self.grads_on_tape::<D>(ids, adapter, Seed::Targets(targets), walk, keep)
    }

    /// Every o_proj LoRA gradient of a loss the loss module reads off its hidden states (`loss::success_ce_step`,
    /// `loss::opd_sampled_step`): the same reverse of P3's tape, seeded with that module's `dh` (`[T, hidden]`, the loss's
    /// gradient on the hidden states its head reads, exactly 0 on every context row: R10's seam) instead of a
    /// cross-entropy of targets. `Grads::loss` is 0 here: the loss is the loss module's own number.
    ///
    /// Not the step's path (that is `adapter_grads_checkpointed_seeded`): its caller is the parity group read
    /// (`parity::group`), which reads the whole tape at f64 against torch autograd.
    pub fn adapter_grads_seeded<D: CpuReal + 'static>(&self, ids: &[u32], adapter: &Adapter, dh: &[f64]) -> Result<Grads, BodyError> {
        self.check_dh(ids, dh)?;
        self.grads_on_tape::<D>(ids, adapter, Seed::Hidden(dh), Walk::Plain, None)
    }

    /// a seed of `[T, hidden]`, or refused by name
    fn check_dh(&self, ids: &[u32], dh: &[f64]) -> Result<(), BodyError> {
        let (t, h) = (ids.len(), self.cfg.hidden_size);
        if dh.len() != t * h {
            return Err(BodyError::Walk(format!("{} hidden gradients for {t} tokens x {h}", dh.len())));
        }
        Ok(())
    }

    fn grads_on_tape<D: CpuReal + 'static>(&self, ids: &[u32], adapter: &Adapter, seed: Seed, walk: Walk, keep: Option<usize>) -> Result<Grads, BodyError> {
        let ckpt = walk != Walk::Plain;
        // L6 keeps for a replay, so only a checkpointed walk carries it
        let keep = keep.filter(|_| ckpt).map(|b| Rc::new(RefCell::new(KeepBase::new(b))));
        let t = ids.len();
        if adapter.experts.as_ref().is_some_and(|x| x.is_on()) {
            return Err(BodyError::Adapter(
                "the expert LoRA's gradient is not walked on the tape: it is off until the witness (P5a), its step owed (P14)".into(),
            ));
        }
        let Prefix { stream, fork, .. } = self.prefix::<f64>(ids, adapter)?;
        let mut tape = Tape::new(CpuDevice::<D>::new());
        let own = ckpt.then(|| Rc::new(Owned { body: self.clone(), adapter: adapter.clone() }));
        let mut w = Walker {
            body: self,
            tape: &mut tape,
            t,
            seq: Rc::new(Cell::new(0)),
            held: Rc::new(RefCell::new(HashMap::new())),
            sites: Vec::new(),
            adapter,
            at: At::default(),
            ckpt: own,
            lift1: walk == Walk::Lifted,
            routes: Rc::new(RefCell::new(HashMap::new())),
            keep: keep.clone(),
        };
        for (i, s) in adapter.o_proj.iter().enumerate() {
            let (out, inn) = Adapter::dims(&self.cfg, s.proj, s.layer);
            let a = w.tape.leaf(&format!("site{i}.A"), &[s.r, inn], DType::F32, &s.a, Life::Step, true).map_err(walk_err)?;
            let b = w.tape.leaf(&format!("site{i}.B"), &[out, s.r], DType::F32, &s.b, Life::Step, true).map_err(walk_err)?;
            w.sites.push((a, b));
        }
        let mut s = w.take(&stream)?;
        let visits = self.visits();
        let loop_layers = (self.cfg.loop_layer_index_start, self.cfg.loop_layer_index_end);
        for (at, &v) in visits.iter().enumerate().skip(fork.unwrap_or(visits.len())) {
            w.step(&mut s, at, v, loop_layers)?;
        }
        let x = w.attn_res(&s.blocks, &s.h, &self.final_query, 0, 1)?.swap_remove(0);
        let hidden = w.rms(&x, Some(&self.norm), self.cfg.rms_norm_eps)?;
        let (loss, dh) = match seed {
            Seed::Targets(targets) => {
                let head = w.w2(&self.lm_head)?;
                let lp = w.op(
                    Op::LeanHead { targets: ids_u32(targets), chunk: t, cap: Some(self.cfg.final_logit_softcapping) },
                    &[&hidden, &head],
                )?;
                let loss = -w.tape.read(&lp).map_err(walk_err)?.iter().sum::<f64>();
                live::seeded(live::count(&w.tape.dev));
                w.tape.backward(&lp, Some(&vec![-1.0; t])).map_err(walk_err)?;
                let dh = match w.tape.grad(&hidden) {
                    Some(g) => w.tape.read(&g).map_err(walk_err)?,
                    None => vec![0.0; hidden.numel()],
                };
                (loss, Some(dh))
            }
            Seed::Hidden(dh) => {
                live::seeded(live::count(&w.tape.dev));
                w.tape.backward(&hidden, Some(dh)).map_err(walk_err)?;
                (0.0, None)
            }
        };
        let mut sites = Vec::with_capacity(w.sites.len());
        for (a, b) in &w.sites {
            let read = |x: &Tensor| -> R<Vec<f64>> {
                match w.tape.grad(x) {
                    Some(g) => w.tape.read(&g).map_err(walk_err),
                    None => Ok(vec![0.0; x.numel()]),
                }
            };
            sites.push((read(a)?, read(b)?));
        }
        w.tape.end_step().map_err(walk_err)?;
        #[cfg(test)]
        LAST_KEEP.with(|k| *k.borrow_mut() = keep.map(|k| k.borrow().clone()));
        Ok(Grads { loss, sites, fork, dh })
    }
}

/// What its backward is seeded with: the summed cross-entropy of targets through its lean head, or the loss module's
/// gradient on its hidden states.
enum Seed<'a> {
    Targets(&'a [u32]),
    Hidden(&'a [f64]),
}

fn ids_u32(v: &[u32]) -> Rc<[u32]> {
    Rc::from(v.to_vec())
}

/// Its route, made observable (architecture spec T2, F2): each router choice the walk makes, the forward's and a checkpoint
/// region's replay's, recorded on this thread while a test holds `route::record` open. In a build the record and the
/// bump are empty inline functions: no cost when off.
pub(crate) mod route {
    use super::At;
    use crate::loop_moe::body::Layer;

    /// One router choice: where (the visit, its layer and pass, the run), the token-major top-k ids, and the biased scores
    /// it chose them by (`[T, E]`, score + e_score_correction_bias).
    #[cfg(test)]
    #[derive(Clone, Debug, PartialEq)]
    pub(crate) struct Read {
        pub at: At,
        pub layer: usize,
        pub ids: Vec<u32>,
        pub keys: Vec<f64>,
    }

    #[cfg(test)]
    thread_local! {
        static SEEN: std::cell::RefCell<Option<Vec<Read>>> = const { std::cell::RefCell::new(None) };
        static BUMP: std::cell::Cell<Option<(usize, usize, f64)>> = const { std::cell::Cell::new(None) };
    }

    /// Record every router choice `f` makes on this thread, and hand them back.
    #[cfg(test)]
    #[allow(dead_code)]
    pub(crate) fn record<T>(f: impl FnOnce() -> T) -> (T, Vec<Read>) {
        SEEN.with(|s| *s.borrow_mut() = Some(Vec::new()));
        let out = f();
        let seen = SEEN.with(|s| s.borrow_mut().take()).unwrap_or_default();
        (out, seen)
    }

    /// The tests' flip: in a replay only (run >= 1), expert `e` of `layer` is read `d` higher, as a recompute through another
    /// kernel might round it. Proves the route assertion can fail; never set outside a test.
    #[cfg(test)]
    #[allow(dead_code)]
    pub(crate) fn set_replay_bump(b: Option<(usize, usize, f64)>) {
        BUMP.with(|c| c.set(b));
    }

    #[cfg(test)]
    pub(super) fn bump(at: At, layer: usize) -> Option<(usize, f64)> {
        BUMP.with(|c| c.get()).filter(|&(l, _, _)| at.run >= 1 && l == layer).map(|(_, e, d)| (e, d))
    }

    #[cfg(not(test))]
    #[inline(always)]
    pub(super) fn bump(_: At, _: usize) -> Option<(usize, f64)> {
        None
    }

    #[cfg(test)]
    pub(super) fn seen(at: At, l: &Layer, sv: &[f64], chosen: &[(usize, usize)]) {
        SEEN.with(|s| {
            if let Some(v) = s.borrow_mut().as_mut() {
                let e = l.router_bias.len();
                let keys = sv.iter().enumerate().map(|(i, &x)| x + l.router_bias.at(i % e) as f64).collect();
                v.push(Read { at, layer: l.idx, ids: chosen.iter().map(|&(_, i)| i as u32).collect(), keys });
            }
        });
    }

    #[cfg(not(test))]
    #[inline(always)]
    pub(super) fn seen(_: At, _: &Layer, _: &[f64], _: &[(usize, usize)]) {}
}

/// Its activations, counted (architecture spec 4c, "one layer's recompute live"): the op outputs (`op#n`, the tape's own
/// activation names; their gradients, `grad:op#n`, are not activations) live in the arena when the backward is seeded, and before and after each checkpoint region's run
/// (run 0 the forward, run 1 the backward's replay), recorded on this thread while a test holds `live::record` open. In a
/// build every hook is an empty inline function and nothing is counted.
pub(crate) mod live {
    use super::At;
    use crate::core::Device;

    /// One region run: where it stood, its layer, and the activations live as it began and as it ended.
    #[cfg(test)]
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(crate) struct Read {
        pub at: At,
        pub layer: usize,
        pub before: usize,
        pub after: usize,
    }

    /// What the walks showed: the activations live as each backward was seeded, and every region run, in order.
    #[cfg(test)]
    #[derive(Clone, Debug, Default, PartialEq)]
    pub(crate) struct Seen {
        pub seeds: Vec<usize>,
        pub regions: Vec<Read>,
    }

    #[cfg(test)]
    thread_local! {
        static SEEN: std::cell::RefCell<Option<Seen>> = const { std::cell::RefCell::new(None) };
    }

    /// Record what `f`'s walks show on this thread, and hand it back.
    #[cfg(test)]
    #[allow(dead_code)]
    pub(crate) fn record<T>(f: impl FnOnce() -> T) -> (T, Seen) {
        SEEN.with(|s| *s.borrow_mut() = Some(Seen::default()));
        let out = f();
        let seen = SEEN.with(|s| s.borrow_mut().take()).unwrap_or_default();
        (out, seen)
    }

    /// the activations live in `dev`'s arena, counted only while a test records
    #[cfg(test)]
    pub(super) fn count<D: Device>(dev: &D) -> Option<usize> {
        let on = SEEN.with(|s| s.borrow().is_some());
        on.then(|| dev.arena().live_names().iter().filter(|n| n.contains('#') && !n.starts_with("grad:")).count())
    }

    #[cfg(not(test))]
    #[inline(always)]
    pub(super) fn count<D: Device>(_: &D) -> Option<usize> {
        None
    }

    #[cfg(test)]
    pub(super) fn region(at: At, layer: usize, before: Option<usize>, after: Option<usize>) {
        if let (Some(before), Some(after)) = (before, after) {
            SEEN.with(|s| s.borrow_mut().as_mut().map(|v| v.regions.push(Read { at, layer, before, after })));
        }
    }

    #[cfg(not(test))]
    #[inline(always)]
    pub(super) fn region(_: At, _: usize, _: Option<usize>, _: Option<usize>) {}

    #[cfg(test)]
    pub(super) fn seeded(n: Option<usize>) {
        if let Some(n) = n {
            SEEN.with(|s| s.borrow_mut().as_mut().map(|v| v.seeds.push(n)));
        }
    }

    #[cfg(not(test))]
    #[inline(always)]
    pub(super) fn seeded(_: Option<usize>) {}
}

#[cfg(test)]
mod keep_tests {
    use super::{KeepBase, KEEP_VALUE_BYTES};
    use std::rc::Rc;

    /// L6's budget counts the bytes it really holds (f64 values), and a key put twice gives its old bytes back first (red on
    /// regression): two outputs of 10 values under room for exactly two; the same key put again holds one, never two.
    #[test]
    fn keep_base_counts_what_it_holds_and_a_second_put_never_doubles() {
        let ids: Rc<[u32]> = Rc::from(vec![1u32, 2]);
        let mut k = KeepBase::new(2 * 10 * KEEP_VALUE_BYTES);
        k.put((0, 0), Rc::clone(&ids), vec![1.0; 10]);
        k.put((0, 0), Rc::clone(&ids), vec![2.0; 10]);
        assert_eq!(k.used, 10 * KEEP_VALUE_BYTES, "a second put of one key holds one output");
        k.put((0, 1), Rc::clone(&ids), vec![3.0; 10]);
        assert_eq!((k.used, k.dropped), (2 * 10 * KEEP_VALUE_BYTES, 0), "two outputs fit the room for two");
        k.put((1, 0), Rc::clone(&ids), vec![4.0; 10]);
        assert_eq!((k.used, k.dropped), (2 * 10 * KEEP_VALUE_BYTES, 1), "a third drops the earliest");
        assert_eq!(k.take((1, 0), &ids), Some(vec![4.0; 10]));
        assert_eq!(k.used, 10 * KEEP_VALUE_BYTES);
    }
}
