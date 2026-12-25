//! Its walk on the CPU, the reference: transformers 5.24.1 `Inkling2LoopTextModel.forward` and its layers, read line
//! by line, in f32 (the reference) or f64 (the math itself). Rows are tokens, row-major `[T, width]`.
//!
//! The walk is a list of visits: layers 0-5, the loop 6-17 three times over shared weights (each pass after the first
//! restarts from the pre-loop states and reads the previous pass through the message gates), layers 18-23. Then the
//! final attn_res read, the norm, and the head (lm_head, then `tanh(x / 30) * 30`).
//!
//! The prefix (`prefix`): every visit before the first one an adapter acts at (`first_adapter_visit`) is walked with
//! nothing worn, and its backward on P3's tape (`grad`) begins there. I3 ("one base pass": the policy and its bare self
//! sharing a walk) is not built here; a bare read is its own `walk`.
//!
//! Composed, not rebuilt: in f32 its attention core runs through P5b's `attn::blocked_forward` (query blocks, never
//! T x T) and its short convolutions through P5b's `sconv::forward`; its experts can be slid (P13, `walk_slid`);
//! the expert LoRA is P5a's shared-A form. The f64 walk keeps its own loops: it is the reading of the math itself that
//! the gradient checks difference.

use std::any::TypeId;
use std::cell::{Cell, RefCell};

use serde::Serialize;

use crate::lora::expert::ExpertProj;
use crate::lora::{Mat, Proj, SharedAExpertLora};

use super::adapter::Adapter;
use super::attn as p5b_attn;
use super::body::{Attn, Body, Gate, InNorm, Layer, Sconv};
use super::held::Tensor;
use super::real::Real;
use super::sconv as p5b_sconv;
use super::slid::SlidExperts;
use super::BodyError;

/// What a walk carries beside its streams: the base matmuls it ran (a LoRA's own small matmuls are not base matmuls),
/// where its experts are read from (held, or slid), and the first fault a step met (the walk returns it).
#[derive(Default)]
pub struct Counter<'a> {
    n: Cell<u64>,
    slid: Option<&'a SlidExperts>,
    fault: RefCell<Option<BodyError>>,
    /// the visit being walked (its router's loop pass), and the smallest router margin met on a loop visit (R-MARGIN)
    at: Cell<Option<Visit>>,
    margin: Cell<Option<RouteMargin>>,
    /// a read of every visit's states and routes (`walk_slid_probed`); None on every other walk
    probe: Option<&'a Probe>,
}

/// A read beside the walk, never part of it: after every visit, the hidden states of every token (f32, `[T, hidden]`),
/// and at its experts each token's chosen experts (its order: highest key first), their route weights and the gap between
/// its k-th and (k+1)-th key. It changes no bit of the walk.
#[derive(Default)]
pub struct Probe {
    pub visits: RefCell<Vec<ProbeVisit>>,
    routes: RefCell<Vec<ProbeRoute>>,
}

pub struct ProbeVisit {
    pub layer: usize,
    pub pass: usize,
    pub h: Vec<f32>,
    pub routes: Vec<ProbeRoute>,
}

#[derive(Clone, Debug, Serialize)]
pub struct ProbeRoute {
    pub experts: Vec<usize>,
    pub weights: Vec<f64>,
    pub gap: f64,
}

/// R-MARGIN: the smallest gap between its k-th and (k+1)-th router key (sigmoid score + e_score_correction_bias: its
/// choice) over every loop visit (layers loop_layer_index_start..end, every pass) and every token of a walk. Near zero,
/// rounding alone chooses the expert, and two doors may choose apart: a read beside the parity, never a bar.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RouteMargin {
    pub gap: f64,
    pub layer: usize,
    pub pass: usize,
    pub token: usize,
}

impl<'a> Counter<'a> {
    fn slid(s: &'a SlidExperts) -> Self {
        Counter { slid: Some(s), ..Default::default() }
    }
    fn bump(&self) {
        self.n.set(self.n.get() + 1);
    }
    pub fn get(&self) -> u64 {
        self.n.get()
    }
    fn fault(&self, e: BodyError) {
        self.fault.borrow_mut().get_or_insert(e);
    }
    fn take_fault(&self) -> Result<(), BodyError> {
        self.fault.borrow_mut().take().map_or(Ok(()), Err)
    }
    /// a router margin met at `token` of the visit being walked: kept when it is a loop visit's and the smallest yet
    fn route_gap(&self, gap: f64, token: usize) {
        let Some(v) = self.at.get().filter(|v| v.pass >= 1) else { return };
        if self.margin.get().is_none_or(|m| gap < m.gap) {
            self.margin.set(Some(RouteMargin { gap, layer: v.layer, pass: v.pass, token }));
        }
    }
}

/// The f32 walk composes P5b's kernels; the f64 walk is the math read by its own loops.
fn is_f32<R: Real>() -> bool {
    TypeId::of::<R>() == TypeId::of::<f32>()
}

/// exact for R = f32 (the only caller)
fn f32s<R: Real>(x: &[R]) -> Vec<f32> {
    x.iter().map(|v| v.to_f64() as f32).collect()
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Visit {
    pub layer: usize,
    /// 0 outside the loop; 1..=passes inside it
    pub pass: usize,
}

pub struct Walk<R> {
    pub t: usize,
    /// `[T, hidden]` after the final attn_res read and the norm: what its head reads
    pub hidden: Vec<R>,
    pub base_matmuls: u64,
    pub per_visit: Vec<u64>,
    /// R-MARGIN: the smallest router margin over its loop visits and every token (None: no loop visit routed)
    pub route_margin: Option<RouteMargin>,
}

/// Its streams between visits: the hidden states, the attn_res block states, the pre-loop states a later pass restarts
/// from, and the previous pass's states its message gates read.
#[derive(Clone)]
pub(super) struct Stream<R> {
    pub(super) h: Vec<R>,
    pub(super) blocks: Vec<Vec<R>>,
    pub(super) pre_loop: Option<(Vec<R>, Vec<Vec<R>>)>,
    pub(super) prev: Option<(Vec<R>, Vec<Vec<R>>)>,
}

/// The visits before the first one `adapter` acts at, walked with nothing worn: where its backward on the tape begins
/// (`grad`). `fork` is that first visit (None: nothing worn).
pub(super) struct Prefix<R> {
    pub(super) stream: Stream<R>,
    pub(super) fork: Option<usize>,
}

#[inline]
fn r<R: Real>(x: f32) -> R {
    R::from_f32(x)
}

/// Output rows `o0..o1` of `mm`, laid out `[o - o0][t]`; every element one sequential sum, so the threads never change
/// a bit.
fn mm_rows<R: Real>(x: &[R], t: usize, w: &Tensor, off: usize, o0: usize, o1: usize, inn: usize) -> Vec<R> {
    let mut y = Vec::with_capacity((o1 - o0) * t);
    for o in o0..o1 {
        let row = off + o * inn;
        for ti in 0..t {
            let mut acc = R::zero();
            for (i, &xv) in x[ti * inn..(ti + 1) * inn].iter().enumerate() {
                acc += xv * r::<R>(w.at(row + i));
            }
            y.push(acc);
        }
    }
    y
}

/// `x [t, in] @ w[off..][out, in]^T -> [t, out]`, one base matmul; split over the cores by output row when large (its
/// real body on the CPU), bit-identical to one thread.
fn mm<R: Real>(x: &[R], t: usize, w: &Tensor, off: usize, out: usize, inn: usize, n: &Counter) -> Vec<R> {
    n.bump();
    let cores = std::thread::available_parallelism().map_or(1, |c| c.get());
    let parts = if t * out * inn < (1 << 22) { 1 } else { cores.min(out) };
    let per = out.div_ceil(parts);
    let chunks: Vec<(usize, Vec<R>)> = if parts == 1 {
        vec![(0, mm_rows(x, t, w, off, 0, out, inn))]
    } else {
        std::thread::scope(|s| {
            let hs: Vec<_> = (0..out)
                .step_by(per)
                .map(|o0| s.spawn(move || (o0, mm_rows(x, t, w, off, o0, (o0 + per).min(out), inn))))
                .collect();
            hs.into_iter().map(|h| h.join().expect("a matmul thread")).collect()
        })
    };
    let mut y = vec![R::zero(); t * out];
    for (o0, part) in chunks {
        for (k, v) in part.into_iter().enumerate() {
            let (o, ti) = (o0 + k / t, k % t);
            y[ti * out + o] = v;
        }
    }
    y
}

fn linear<R: Real>(x: &[R], t: usize, w: &Tensor, n: &Counter) -> Vec<R> {
    mm(x, t, w, 0, w.rows(), w.cols(), n)
}

/// `x [t, in] @ a^T [in, r] @ b^T [r, out] * s`: a LoRA path, not a base matmul.
#[allow(clippy::too_many_arguments)]
fn lora<R: Real>(x: &[R], t: usize, inn: usize, out: usize, rank: usize, a: &[f64], b: &[f64], s: f64) -> Vec<R> {
    let mut mid = vec![R::zero(); t * rank];
    for ti in 0..t {
        for k in 0..rank {
            let mut acc = R::zero();
            for i in 0..inn {
                acc += x[ti * inn + i] * R::from_f64(a[k * inn + i]);
            }
            mid[ti * rank + k] = acc;
        }
    }
    let s = R::from_f64(s);
    let mut y = vec![R::zero(); t * out];
    for ti in 0..t {
        for o in 0..out {
            let mut acc = R::zero();
            for k in 0..rank {
                acc += mid[ti * rank + k] * R::from_f64(b[o * rank + k]);
            }
            y[ti * out + o] = acc * s;
        }
    }
    y
}

/// `x [t, in] @ d^T` for a dense delta `d [out, in]` (P7's masked delta): a LoRA path, not a base matmul.
fn dense<R: Real>(x: &[R], t: usize, inn: usize, out: usize, d: &[f64]) -> Vec<R> {
    let mut y = vec![R::zero(); t * out];
    for ti in 0..t {
        for o in 0..out {
            let mut acc = R::zero();
            for i in 0..inn {
                acc += x[ti * inn + i] * R::from_f64(d[o * inn + i]);
            }
            y[ti * out + o] = acc;
        }
    }
    y
}

/// `y += ` every attention LoRA site `ad` wears on `proj` at this visit (its masked dense delta, or its factors), `x` the
/// projection's input `[t, in]` and `y` its linear output `[t, out]` (in and out: `Adapter::dims`)
#[allow(clippy::too_many_arguments)]
fn wear<R: Real>(y: &mut [R], x: &[R], t: usize, cfg: &super::config::Config, ad: Option<&Adapter>, proj: Proj, layer: usize, pass: usize) {
    let Some(ad) = ad else { return };
    let (out, inn) = Adapter::dims(cfg, proj, layer);
    for s in ad.on(proj, layer, pass) {
        match &s.masked {
            Some(d) => add_into(y, &dense(x, t, inn, out, d)),
            None => add_into(y, &lora(x, t, inn, out, s.r, &s.a, &s.b, s.scale())),
        }
    }
}

/// P5a's expert LoRA on the rows routed to expert `e` (its F32 path; zero where `e` is unlit), or None when it does not
/// wear this projection here.
#[allow(clippy::too_many_arguments)]
fn expert_lora<R: Real>(xl: &SharedAExpertLora, layer: usize, p: ExpertProj, x: &[R], m: usize, inn: usize, e: usize, n: &Counter) -> Option<Vec<R>> {
    let mat = Mat::from_vec(m, inn, f32s(x)).ok()?;
    match xl.lora_out_routed(layer, p, &mat, &vec![e; m]) {
        Ok(o) => o.map(|o| o.data.into_iter().map(R::from_f32).collect()),
        Err(err) => {
            n.fault(BodyError::Adapter(format!("expert LoRA at layer {layer}: {err}")));
            None
        }
    }
}

fn add_into<R: Real>(y: &mut [R], d: &[R]) {
    for (a, b) in y.iter_mut().zip(d) {
        *a += *b;
    }
}

/// RMSNorm over rows of width `d`, weighted (`w`) or not.
fn rms<R: Real>(x: &[R], d: usize, w: Option<&Tensor>, eps: f64) -> Vec<R> {
    let eps = R::from_f64(eps);
    let mut y = vec![R::zero(); x.len()];
    for (row, out) in x.chunks_exact(d).zip(y.chunks_exact_mut(d)) {
        let mut ss = R::zero();
        for &v in row {
            ss += v * v;
        }
        let inv = R::one() / (ss / R::from_f64(d as f64) + eps).sqrt();
        for (i, (&v, o)) in row.iter().zip(out.iter_mut()).enumerate() {
            *o = match w {
                Some(w) => r::<R>(w.at(i)) * (v * inv),
                None => v * inv,
            };
        }
    }
    y
}

fn softcap<R: Real>(x: R, cap: f64) -> R {
    let c = R::from_f64(cap);
    (x / c).tanh() * c
}

/// Scale each head vector by `scale[head]` (when given), clip its L2 norm to `thr`, and with `log` scale it by
/// `1 + alpha * ln(max((pos + 1) / n_floor, 1))` (Inkling2Loop{Scaled,LogScaled}L2Clip).
fn head_norm<R: Real>(x: &mut [R], t: usize, heads: usize, d: usize, scale: Option<&Tensor>, thr: f64, log: Option<(f64, usize)>) {
    let thr = R::from_f64(thr);
    let eps = R::from_f64(1e-6);
    for ti in 0..t {
        let tau = log.map(|(alpha, floor)| {
            let ratio = ((ti + 1) as f64 / floor as f64).max(1.0);
            R::from_f64(1.0 + alpha * ratio.ln())
        });
        for h in 0..heads {
            let v = &mut x[(ti * heads + h) * d..(ti * heads + h + 1) * d];
            if let Some(s) = scale {
                for (i, e) in v.iter_mut().enumerate() {
                    *e = *e * r::<R>(s.at(h * d + i));
                }
            }
            let mut ss = R::zero();
            for &e in v.iter() {
                ss += e * e;
            }
            let f = (thr / (ss.sqrt() + eps)).min(R::one());
            for e in v.iter_mut() {
                *e = *e * f;
            }
            if let Some(tau) = tau {
                for e in v.iter_mut() {
                    *e = *e * tau;
                }
            }
        }
    }
}

/// Inkling2LoopShortConvolution: depthwise causal conv `[c, 1, k]`, then `(conv + x) / sqrt(k + 1)`.
fn static_conv<R: Real>(x: &[R], t: usize, c: usize, w: &Tensor, k: usize) -> Vec<R> {
    if is_f32::<R>() {
        // P5b's short conv, w [c, k] as its conv1d holds it: (x + sum_l w[c, l] x[t - (k - 1) + l]) / sqrt(k + 1)
        let sh = p5b_sconv::Shape { t, c, l: k, heads: 1 };
        return p5b_sconv::forward(&f32s(x), &w.to_f32(), None, &sh).into_iter().map(R::from_f32).collect();
    }
    let norm = R::from_f64(((k + 1) as f64).sqrt());
    let mut y = vec![R::zero(); t * c];
    for ti in 0..t {
        for ch in 0..c {
            let mut acc = R::zero();
            for j in 0..k {
                let src = ti as isize - (k - 1) as isize + j as isize;
                if src >= 0 {
                    acc += r::<R>(w.at(ch * k + j)) * x[src as usize * c + ch];
                }
            }
            y[ti * c + ch] = (acc + x[ti * c + ch]) / norm;
        }
    }
    y
}

/// Inkling2LoopDynamicShortConvolution: taps `static[lag][ch] + proj(input)[t][head * k + lag]`, lag 0 the current
/// token, then `(conv + x) / sqrt(2k + 1)`.
#[allow(clippy::too_many_arguments)]
fn dynamic_conv<R: Real>(x: &[R], dyn_in: &[R], t: usize, c: usize, heads: usize, sw: &Tensor, proj: &Tensor, k: usize, n: &Counter) -> Vec<R> {
    let dw = linear(dyn_in, t, proj, n);
    if is_f32::<R>() {
        // P5b's dynamic short conv: its static taps [k, c] (lag 0 the current token) laid as [c, k] oldest first
        let mut w = vec![0f32; c * k];
        for lag in 0..k {
            for ch in 0..c {
                w[ch * k + (k - 1 - lag)] = sw.at(lag * c + ch);
            }
        }
        let sh = p5b_sconv::Shape { t, c, l: k, heads };
        return p5b_sconv::forward(&f32s(x), &w, Some(&f32s(&dw)), &sh).into_iter().map(R::from_f32).collect();
    }
    let per = c / heads;
    let norm = R::from_f64(((2 * k + 1) as f64).sqrt());
    let mut y = vec![R::zero(); t * c];
    for ti in 0..t {
        for ch in 0..c {
            let head = ch / per;
            let mut acc = R::zero();
            for lag in 0..k.min(ti + 1) {
                let tap = r::<R>(sw.at(lag * c + ch)) + dw[ti * heads * k + head * k + lag];
                acc += x[(ti - lag) * c + ch] * tap;
            }
            y[ti * c + ch] = (acc + x[ti * c + ch]) / norm;
        }
    }
    y
}

/// Inkling2Loop{Block,Message}AttentionResidual: at each token, each query reads the normed sources (the block
/// states and the partial state) by softmax over `q . s / sqrt(hidden)`, values the normed sources.
fn attn_res<R: Real>(blocks: &[Vec<R>], partial: &[R], t: usize, h: usize, queries: &Tensor, q_off: usize, nq: usize) -> Vec<Vec<R>> {
    let ns = blocks.len() + 1;
    let srcs: Vec<Vec<R>> = blocks.iter().map(|b| rms(b, h, None, 1e-6)).chain(std::iter::once(rms(partial, h, None, 1e-6))).collect();
    let scale = R::from_f64((h as f64).powf(-0.5));
    let mut out = vec![vec![R::zero(); t * h]; nq];
    let mut logits = vec![R::zero(); ns];
    for ti in 0..t {
        for (qi, o) in out.iter_mut().enumerate() {
            let qb = q_off + qi * h;
            let mut m = R::from_f64(f64::NEG_INFINITY);
            for (s, l) in srcs.iter().zip(logits.iter_mut()) {
                let mut acc = R::zero();
                for i in 0..h {
                    acc += r::<R>(queries.at(qb + i)) * s[ti * h + i];
                }
                *l = acc * scale;
                m = m.max(*l);
            }
            let mut z = R::zero();
            for l in logits.iter_mut() {
                *l = (*l - m).exp();
                z += *l;
            }
            for (s, &p) in srcs.iter().zip(logits.iter()) {
                let p = p / z;
                for i in 0..h {
                    o[ti * h + i] += p * s[ti * h + i];
                }
            }
        }
    }
    out
}

impl Body {
    /// Every visit of its walk for an explicit `loop_passes >= 1`, in order.
    pub fn visits_for_passes(&self, loop_passes: usize) -> Vec<Visit> {
        let c = &self.cfg;
        let (s, e) = (c.loop_layer_index_start, c.loop_layer_index_end);
        let mut v: Vec<Visit> = (0..s).map(|layer| Visit { layer, pass: 0 }).collect();
        for pass in 1..=loop_passes.max(1) {
            v.extend((s..e).map(|layer| Visit { layer, pass }));
        }
        v.extend((e..c.num_hidden_layers).map(|layer| Visit { layer, pass: 0 }));
        v
    }

    /// Every visit of its walk, in order.
    pub fn visits(&self) -> Vec<Visit> {
        self.visits_for_passes(self.cfg.loop_num_passes)
    }

    /// Walk frozen prefix visits strictly before `stop_layer` (which must be `>= loop_layer_index_end`),
    /// returning `(h [T, H], blocks: Vec<[T, H]>)` right at the entrance of `stop_layer`.
    pub fn walk_prefix_to<R: Real>(
        &self,
        ids: &[u32],
        stop_layer: usize,
        loop_passes: usize,
    ) -> Result<(Vec<R>, Vec<Vec<R>>), BodyError> {
        if stop_layer < self.cfg.loop_layer_index_end || stop_layer > self.cfg.num_hidden_layers {
            return Err(BodyError::Walk(format!(
                "stop_layer ({stop_layer}) must be in {}..={}",
                self.cfg.loop_layer_index_end, self.cfg.num_hidden_layers
            )));
        }
        let t = ids.len();
        let n = Counter::default();
        let mut s = self.start::<R>(ids)?;
        for v in self.visits_for_passes(loop_passes) {
            if v.layer >= stop_layer {
                break;
            }
            self.step(&mut s, v, t, None, &n);
        }
        n.take_fault()?;
        Ok((s.h, s.blocks))
    }

    /// Its message gate (the Python reference): `(1 - tanh(forget)) * h + tanh(gain) * msg`. The walk at `R`
    /// is its module at `R` (the door's own `model.float()` / `model.double()` reads), so the cast at :92,
    /// `.to(self.down_proj.weight.dtype)`, is to `R` and the down projection's output is read at `R` (`.float()`). The
    /// forget and gain projections are on its F32 map: held F32 bits, never narrowed, multiplied at `R` >= f32.
    pub(super) fn message_gate<R: Real>(&self, x: &[R], msg: &[R], t: usize, g: &Gate, n: &Counter) -> Vec<R> {
        let h = self.cfg.hidden_size;
        let (nx, nm) = (rms(x, h, None, self.cfg.rms_norm_eps), rms(msg, h, None, self.cfg.rms_norm_eps));
        let mut cat = Vec::with_capacity(t * 2 * h);
        for ti in 0..t {
            cat.extend_from_slice(&nx[ti * h..(ti + 1) * h]);
            cat.extend_from_slice(&nm[ti * h..(ti + 1) * h]);
        }
        let low = linear(&cat, t, &g.down, n);
        let forget = linear(&low, t, &g.forget, n);
        let gain = linear(&low, t, &g.message, n);
        (0..t * h).map(|i| (R::one() - forget[i].tanh()) * x[i] + gain[i].tanh() * msg[i]).collect()
    }

    #[allow(clippy::too_many_arguments)]
    fn attention<R: Real>(&self, l: &Layer, q_in: &[R], k_in: &[R], v_in: &[R], t: usize, pass: usize, ad: Option<&Adapter>, n: &Counter) -> Vec<R> {
        let c = &self.cfg;
        let a: &Attn = &l.attn;
        let (nh, nkv, hd) = c.attn_shape(l.idx);
        let full = !l.sliding;
        let log = full.then_some((c.log_scaling_alpha, c.log_scaling_n_floor));
        let site = |x: &[R], w: &Tensor, p: Proj| {
            let mut y = linear(x, t, w, n);
            wear(&mut y, x, t, c, ad, p, l.idx, pass);
            y
        };
        let mut q = site(q_in, &a.wq, Proj::Q);
        head_norm(&mut q, t, nh, hd, Some(&a.q_scale), c.qk_l2_clip_threshold, log);
        let kvw = nkv * hd;
        let conv = |x: Vec<R>, input: &[R], s: &Sconv| match s {
            Sconv::Static(w) => static_conv(&x, t, kvw, w, c.conv_kernel_size),
            Sconv::Dynamic { static_w, proj } => dynamic_conv(&x, input, t, kvw, nkv, static_w, proj, c.conv_kernel_size, n),
        };
        let mut k = conv(site(k_in, &a.wk, Proj::K), k_in, &a.k_sconv);
        head_norm(&mut k, t, nkv, hd, None, c.qk_l2_clip_threshold, None);
        let v = rms(&conv(site(v_in, &a.wv, Proj::V), v_in, &a.v_sconv), hd, None, c.rms_norm_eps);
        let mut rel = site(q_in, &a.wr, Proj::Rel);
        head_norm(&mut rel, t, nh, c.d_rel, Some(&a.rel_scale), c.rel_l2_clip_threshold, log);
        let sinks = site(q_in, &a.sink, Proj::Sink);
        let ext = c.rel_extent_of(l.idx);
        let window = l.sliding.then_some(c.sliding_window_size);
        let mut o = if is_f32::<R>() {
            p5b_core(&q, &k, &v, &rel, &sinks, &a.rel_proj, (t, nh, nkv, hd, c.d_rel, ext), window).unwrap_or_else(|e| {
                n.fault(e);
                vec![R::zero(); t * nh * hd]
            })
        } else {
            own_core(&q, &k, &v, &rel, &sinks, &a.rel_proj, (t, nh, nkv, hd, c.d_rel, ext), window)
        };
        let gate = site(q_in, &a.gate, Proj::Gate);
        for (x, g) in o.iter_mut().zip(gate) {
            *x = *x * g.sigmoid();
        }
        site(&o, &a.wo, Proj::O)
    }
}

/// `(t, heads, kv heads, head dim, d_rel, extent)`
type AttnDims = (usize, usize, usize, usize, usize, usize);

/// Its attention core in f32 through P5b's reference: `softmax([q k^T s + bias + mask, sink])[:, :-1] @ v` in query
/// blocks. Rows here are tokens (`[T, H, D]`); P5b's are heads (`[H, T, D]`), so the call lays them out and back.
/// A shape P5b refuses (a window or a query block of zero) is the walk's fault, by name, never a silent read.
/// Its relative bias is P5b's per-distance table: `table[h, i, dist] = rel[i, h] . rel_proj[:, dist]`.
#[allow(clippy::too_many_arguments)]
fn p5b_core<R: Real>(q: &[R], k: &[R], v: &[R], rel: &[R], sinks: &[R], rel_proj: &Tensor, dims: AttnDims, window: Option<usize>) -> Result<Vec<R>, BodyError> {
    let (t, nh, nkv, hd, d_rel, ext) = dims;
    let heads_first = |x: &[R], heads: usize, d: usize| {
        let mut y = vec![0f32; x.len()];
        for i in 0..t {
            for h in 0..heads {
                for e in 0..d {
                    y[(h * t + i) * d + e] = x[(i * heads + h) * d + e].to_f64() as f32;
                }
            }
        }
        y
    };
    let rp = rel_proj.to_f32();
    let relh = heads_first(rel, nh, d_rel);
    let mut table = vec![0f32; nh * t * ext];
    for h in 0..nh {
        for i in 0..t {
            let rs = &relh[(h * t + i) * d_rel..(h * t + i + 1) * d_rel];
            for dist in 0..ext.min(i + 1) {
                let mut b = 0f32;
                for (dr, &r) in rs.iter().enumerate() {
                    b += r * rp[dr * ext + dist];
                }
                table[(h * t + i) * ext + dist] = b;
            }
        }
    }
    let (qh, kh, vh, sk) = (heads_first(q, nh, hd), heads_first(k, nkv, hd), heads_first(v, nkv, hd), heads_first(sinks, nh, 1));
    let shape = p5b_attn::Shape { h: nh, kvh: nkv, d: hd, t, extent: ext, window, scale: (hd as f32).powf(-0.5) };
    let inputs = p5b_attn::Inputs { q: &qh, k: &kh, v: &vh, table: &table, sinks: &sk };
    let (out, _) = p5b_attn::blocked_forward(&shape, &inputs, QBLOCK).map_err(|e| BodyError::Walk(format!("P5b's attention refused its shape: {e:?}")))?;
    let mut o = vec![R::zero(); t * nh * hd];
    for h in 0..nh {
        for i in 0..t {
            for e in 0..hd {
                o[(i * nh + h) * hd + e] = R::from_f32(out[(h * t + i) * hd + e]);
            }
        }
    }
    Ok(o)
}

/// query rows per block in the f32 core (P5b's walk)
const QBLOCK: usize = 16;

/// Its attention core read by its own loops (the f64 math the gradient checks difference): the same formula.
#[allow(clippy::too_many_arguments)]
fn own_core<R: Real>(q: &[R], k: &[R], v: &[R], rel: &[R], sinks: &[R], rel_proj: &Tensor, dims: AttnDims, window: Option<usize>) -> Vec<R> {
    let (t, nh, nkv, hd, d_rel, ext) = dims;
    let scaling = R::from_f64((hd as f64).powf(-0.5));
    let group = nh / nkv;
    let mut o = vec![R::zero(); t * nh * hd];
    let mut logits = vec![R::zero(); t];
    for head in 0..nh {
        let kh = head / group;
        for i in 0..t {
            let lo = window.map_or(0, |w| (i + 1).saturating_sub(w));
            let qv = &q[(i * nh + head) * hd..(i * nh + head + 1) * hd];
            let rs = &rel[(i * nh + head) * d_rel..(i * nh + head + 1) * d_rel];
            let sink = sinks[i * nh + head];
            let mut m = sink;
            for j in lo..=i {
                let kv = &k[(j * nkv + kh) * hd..(j * nkv + kh + 1) * hd];
                let mut s = R::zero();
                for d in 0..hd {
                    s += qv[d] * kv[d];
                }
                s = s * scaling;
                let dist = i - j;
                if dist < ext {
                    let mut b = R::zero();
                    for (dr, &rv) in rs.iter().enumerate() {
                        b += rv * r::<R>(rel_proj.at(dr * ext + dist));
                    }
                    s += b;
                }
                logits[j] = s;
                m = m.max(s);
            }
            let mut z = (sink - m).exp();
            for lj in logits[lo..=i].iter_mut() {
                *lj = (*lj - m).exp();
                z += *lj;
            }
            let out = &mut o[(i * nh + head) * hd..(i * nh + head + 1) * hd];
            for j in lo..=i {
                let p = logits[j] / z;
                let vv = &v[(j * nkv + kh) * hd..(j * nkv + kh + 1) * hd];
                for d in 0..hd {
                    out[d] += p * vv[d];
                }
            }
        }
    }
    o
}

impl Body {
    /// Its routed experts: sigmoid router over the e_score_correction_bias for the choice, weights normed and scaled by
    /// route_scale; each hit expert walked once over its routed rows (gate_up, the softcapped SwiGLU, down).
    fn moe<R: Real>(&self, l: &Layer, x: &[R], t: usize, ad: Option<&Adapter>, n: &Counter) -> Vec<R> {
        match n.slid {
            None if l.gate_up.is_empty() || l.down.is_empty() => {
                n.fault(BodyError::Walk(format!("layer {}: its experts are slid, not held (open_body_slid): walk_slid walks it", l.idx)));
                vec![R::zero(); t * self.cfg.hidden_size]
            }
            None => self.moe_on(l, &l.gate_up, &l.down, x, t, ad, n),
            Some(s) => s.with(l.idx, |gu, dn| self.moe_on(l, gu, dn, x, t, ad, n)).unwrap_or_else(|e| {
                n.fault(e);
                vec![R::zero(); t * self.cfg.hidden_size]
            }),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn moe_on<R: Real>(&self, l: &Layer, gate_up: &Tensor, down: &Tensor, x: &[R], t: usize, ad: Option<&Adapter>, n: &Counter) -> Vec<R> {
        let c = &self.cfg;
        let (h, e, k, inter) = (c.hidden_size, c.n_routed_experts, c.num_experts_per_tok, c.moe_intermediate_size);
        let logits = linear(x, t, &l.router, n);
        let mut picks: Vec<Vec<(usize, R)>> = vec![Vec::new(); e];
        for ti in 0..t {
            let scores: Vec<R> = logits[ti * e..(ti + 1) * e].iter().map(|v| v.sigmoid()).collect();
            let mut order: Vec<usize> = (0..e).collect();
            let key = |i: usize| scores[i] + r::<R>(l.router_bias.at(i));
            order.sort_by(|&a, &b| key(b).partial_cmp(&key(a)).unwrap_or(std::cmp::Ordering::Equal));
            if k < e {
                n.route_gap((key(order[k - 1]) - key(order[k])).to_f64(), ti);
            }
            let chosen = &order[..k];
            let mut z = R::zero();
            for &i in chosen {
                z += scores[i];
            }
            let z = z + R::from_f64(1e-20);
            for &i in chosen {
                picks[i].push((ti, scores[i] / z * R::from_f64(c.route_scale)));
            }
            if let Some(p) = n.probe {
                p.routes.borrow_mut().push(ProbeRoute {
                    experts: chosen.to_vec(),
                    weights: chosen.iter().map(|&i| (scores[i] / z * R::from_f64(c.route_scale)).to_f64()).collect(),
                    gap: if k < e { (key(order[k - 1]) - key(order[k])).to_f64() } else { f64::INFINITY },
                });
            }
        }
        let xl = ad.and_then(|a| a.experts_on(l.idx));
        let mut y = vec![R::zero(); t * h];
        for (ex, rows) in picks.iter().enumerate() {
            if rows.is_empty() {
                continue;
            }
            let xs: Vec<R> = rows.iter().flat_map(|&(ti, _)| x[ti * h..(ti + 1) * h].iter().copied()).collect();
            let m = rows.len();
            let mut gu = mm(&xs, m, gate_up, ex * 2 * inter * h, 2 * inter, h, n);
            if let Some(d) = xl.and_then(|xl| expert_lora(xl, l.idx, ExpertProj::GateUp, &xs, m, h, ex, n)) {
                add_into(&mut gu, &d);
            }
            let mut act = vec![R::zero(); m * inter];
            for ri in 0..m {
                for j in 0..inter {
                    let g = gu[ri * 2 * inter + j];
                    let u = gu[ri * 2 * inter + inter + j];
                    act[ri * inter + j] = softcap(g, c.mlp_gate_softcap) * g.sigmoid() * softcap(u, c.mlp_up_softcap);
                }
            }
            let mut out = mm(&act, m, down, ex * h * inter, h, inter, n);
            if let Some(d) = xl.and_then(|xl| expert_lora(xl, l.idx, ExpertProj::Down, &act, m, inter, ex, n)) {
                add_into(&mut out, &d);
            }
            for (ri, &(ti, w)) in rows.iter().enumerate() {
                for i in 0..h {
                    y[ti * h + i] += out[ri * h + i] * w;
                }
            }
        }
        y
    }

    /// One decoder layer: the four classes of transformers' Inkling2Loop{Sliding,Full}{,Loop}DecoderLayer.
    #[allow(clippy::too_many_arguments)]
    fn layer<R: Real>(&self, l: &Layer, hs: &[R], blocks: &[Vec<R>], msgs: Option<&[Vec<R>]>, t: usize, pass: usize, ad: Option<&Adapter>, n: &Counter) -> Vec<R> {
        let c = &self.cfg;
        let h = c.hidden_size;
        let eps = c.rms_norm_eps;
        let gates = l.gates.as_ref().filter(|_| msgs.is_some());
        let msg = |i: usize| &msgs.expect("messages with gates")[i][..];
        let (q_in, k_in, v_in) = match &l.in_norm {
            InNorm::One(w) => {
                let x = match &l.attention_query {
                    Some(q) => attn_res(blocks, hs, t, h, q, 0, 1).swap_remove(0),
                    None => hs.to_vec(),
                };
                match gates {
                    Some(g) => (
                        rms(&self.message_gate(&x, msg(0), t, &g.q, n), h, Some(w), eps),
                        rms(&self.message_gate(&x, msg(1), t, &g.k, n), h, Some(w), eps),
                        rms(&self.message_gate(&x, msg(2), t, &g.v, n), h, Some(w), eps),
                    ),
                    None => {
                        let y = rms(&x, h, Some(w), eps);
                        (y.clone(), y.clone(), y)
                    }
                }
            }
            InNorm::Three(wq, wk, wv) => {
                let (mut qh, mut kh, mut vh) = match &l.attention_query {
                    Some(q) => {
                        let mut o = attn_res(blocks, hs, t, h, q, 0, 3);
                        let vh = o.pop().expect("three");
                        let kh = o.pop().expect("three");
                        (o.pop().expect("three"), kh, vh)
                    }
                    None => (hs.to_vec(), hs.to_vec(), hs.to_vec()),
                };
                if let Some(g) = gates {
                    qh = self.message_gate(&qh, msg(0), t, &g.q, n);
                    kh = self.message_gate(&kh, msg(1), t, &g.k, n);
                    vh = self.message_gate(&vh, msg(2), t, &g.v, n);
                }
                (rms(&qh, h, Some(wq), eps), rms(&kh, h, Some(wk), eps), rms(&vh, h, Some(wv), eps))
            }
        };
        let a = self.attention(l, &q_in, &k_in, &v_in, t, pass, ad, n);
        let a = static_conv(&a, t, h, &l.post_attn_conv, c.conv_kernel_size);
        let mut own;
        let (blocks, residual): (&[Vec<R>], Vec<R>) = if l.boundary {
            own = blocks.to_vec();
            own.push(hs.to_vec());
            (&own, a)
        } else {
            let mut res = a;
            add_into(&mut res, hs);
            (blocks, res)
        };
        let mut x = attn_res(blocks, &residual, t, h, &l.mlp_query, 0, 1).swap_remove(0);
        if let Some(g) = gates {
            x = self.message_gate(&x, msg(3), t, &g.mlp, n);
        }
        let m = self.moe(l, &rms(&x, h, Some(&l.post_attn_norm), eps), t, ad, n);
        let mut out = static_conv(&m, t, h, &l.post_mlp_conv, c.conv_kernel_size);
        add_into(&mut out, &residual);
        out
    }

    fn step<R: Real>(&self, s: &mut Stream<R>, v: Visit, t: usize, ad: Option<&Adapter>, n: &Counter) {
        n.at.set(Some(v));
        let c = &self.cfg;
        let h = c.hidden_size;
        if v.pass >= 1 && v.layer == c.loop_layer_index_start {
            if v.pass == 1 {
                s.pre_loop = Some((s.h.clone(), s.blocks.clone()));
            } else {
                let (ph, pb) = s.pre_loop.clone().expect("the first pass keeps the pre-loop states");
                // the states appended by the previous pass, less the first (the pre-loop hidden states)
                let prev_blocks = s.blocks[pb.len() + 1..].to_vec();
                s.prev = Some((std::mem::replace(&mut s.h, ph), prev_blocks));
                s.blocks = pb;
            }
        }
        let msgs = (v.pass >= 2).then(|| {
            let (ph, pb) = s.prev.as_ref().expect("a later pass reads the one before");
            attn_res(pb, ph, t, h, &self.message_query, (v.layer - c.loop_layer_index_start) * 4 * h, 4)
        });
        let l = &self.layers[v.layer];
        let next = self.layer(l, &s.h, &s.blocks, msgs.as_deref(), t, v.pass, ad, n);
        if l.boundary {
            let cur = std::mem::replace(&mut s.h, next);
            s.blocks.push(cur);
        } else {
            s.h = next;
        }
        if let Some(p) = n.probe {
            let routes = std::mem::take(&mut *p.routes.borrow_mut());
            p.visits.borrow_mut().push(ProbeVisit { layer: v.layer, pass: v.pass, h: s.h.iter().map(|x| x.to_f64() as f32).collect(), routes });
        }
    }

    fn start<R: Real>(&self, ids: &[u32]) -> Result<Stream<R>, BodyError> {
        let h = self.cfg.hidden_size;
        if ids.is_empty() {
            return Err(BodyError::Walk("no tokens".into()));
        }
        let mut x = Vec::with_capacity(ids.len() * h);
        for &id in ids {
            if id as usize >= self.cfg.unpadded_vocab_size {
                return Err(BodyError::Walk(format!("token {id} is outside its vocabulary")));
            }
            x.extend((0..h).map(|i| r::<R>(self.embed.at(id as usize * h + i))));
        }
        Ok(Stream { h: rms(&x, h, Some(&self.embed_norm), self.cfg.rms_norm_eps), blocks: Vec::new(), pre_loop: None, prev: None })
    }

    fn finish<R: Real>(&self, s: &Stream<R>, t: usize) -> Vec<R> {
        let h = self.cfg.hidden_size;
        let x = attn_res(&s.blocks, &s.h, t, h, &self.final_query, 0, 1).swap_remove(0);
        rms(&x, h, Some(&self.norm), self.cfg.rms_norm_eps)
    }

    /// Its walk with `adapter` worn (None: its bare self).
    pub fn walk<R: Real>(&self, ids: &[u32], adapter: Option<&Adapter>) -> Result<Walk<R>, BodyError> {
        self.walk_in(ids, adapter, Counter::default())
    }

    /// Its walk with its experts slid (P13): each layer's experts brought for its call and freed after; the same bits
    /// as the held walk.
    pub fn walk_slid<R: Real>(&self, ids: &[u32], adapter: Option<&Adapter>, slid: &SlidExperts) -> Result<Walk<R>, BodyError> {
        self.walk_in(ids, adapter, Counter::slid(slid))
    }

    /// `walk_slid` with `probe` reading every visit's states and routes beside it (the same bits as `walk_slid`).
    pub fn walk_slid_probed<R: Real>(&self, ids: &[u32], slid: &SlidExperts, probe: &Probe) -> Result<Walk<R>, BodyError> {
        self.walk_in(ids, None, Counter { slid: Some(slid), probe: Some(probe), ..Default::default() })
    }

    /// `walk` (its experts held) with `probe` beside it: the tiny body's read of the same tap.
    pub fn walk_probed<R: Real>(&self, ids: &[u32], probe: &Probe) -> Result<Walk<R>, BodyError> {
        self.walk_in(ids, None, Counter { probe: Some(probe), ..Default::default() })
    }

    fn walk_in<R: Real>(&self, ids: &[u32], adapter: Option<&Adapter>, n: Counter) -> Result<Walk<R>, BodyError> {
        let t = ids.len();
        if let Some(a) = adapter {
            a.check(&self.cfg)?;
        }
        let mut s = self.start::<R>(ids)?;
        let mut per_visit = Vec::new();
        for v in self.visits() {
            let before = n.get();
            self.step(&mut s, v, t, adapter, &n);
            per_visit.push(n.get() - before);
        }
        n.take_fault()?;
        Ok(Walk { t, hidden: self.finish(&s, t), base_matmuls: n.get(), per_visit, route_margin: n.margin.get() })
    }

    /// The first of its visits `adapter` acts at (None: nothing worn).
    pub fn first_adapter_visit(&self, adapter: &Adapter) -> Option<usize> {
        self.visits().iter().position(|v| adapter.acts_at(v.layer, v.pass))
    }

    /// The prefix: its visits before the first one `adapter` acts at, walked with nothing worn (the tape's start).
    pub(super) fn prefix<R: Real>(&self, ids: &[u32], adapter: &Adapter) -> Result<Prefix<R>, BodyError> {
        let t = ids.len();
        adapter.check(&self.cfg)?;
        let n = Counter::default();
        let visits = self.visits();
        let fork = self.first_adapter_visit(adapter);
        let mut s = self.start::<R>(ids)?;
        for &v in &visits[..fork.unwrap_or(visits.len())] {
            self.step(&mut s, v, t, None, &n);
        }
        n.take_fault()?;
        Ok(Prefix { stream: s, fork })
    }

    /// Its full head on `[T, hidden]`: lm_head (bf16 held), the logits in float, then `tanh(x / 30) * 30`. The
    /// trainer's chunked head (loss::LmHead, `lm_head_parts`) reads the same weights; this is the reference.
    pub fn logits<R: Real>(&self, hidden: &[R], t: usize) -> Vec<R> {
        let n = Counter::default();
        let cap = self.cfg.final_logit_softcapping;
        linear(hidden, t, &self.lm_head, &n).into_iter().map(|x| softcap(x, cap)).collect()
    }

    /// `(hidden, vocab, lm_head row-major [vocab, hidden] in f32, softcap)`: what the lean head is built from.
    pub fn lm_head_parts(&self) -> (usize, usize, Vec<f32>, f32) {
        (self.cfg.hidden_size, self.cfg.unpadded_vocab_size, self.lm_head.to_f32(), self.cfg.final_logit_softcapping as f32)
    }

    /// Its head as the loss reads it (P8's `loss::LmHead`): lm_head then `tanh(x / 30) * 30`, a chunk of positions at a
    /// time, never [T, V] whole.
    pub fn lean_head(&self) -> Result<crate::loss::LmHead, BodyError> {
        let (d, v, w, cap) = self.lm_head_parts();
        crate::loss::LmHead::new(d, v, w, Some(cap)).map_err(|e| BodyError::Walk(format!("its head: {e}")))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_matmul_split_over_the_cores_is_bit_identical() {
        let (t, out, inn) = (64, 257, 300); // over the split threshold
        let w = Tensor::bf16_from(vec![out, inn], &(0..out * inn).map(|i| ((i * 7919) % 1013) as f32 / 1013.0 - 0.5).collect::<Vec<_>>());
        let x: Vec<f32> = (0..t * inn).map(|i| ((i * 104_729) % 997) as f32 / 997.0 - 0.5).collect();
        let n = Counter::default();
        let split = mm(&x, t, &w, 0, out, inn, &n);
        let one = mm_rows(&x, t, &w, 0, 0, out, inn);
        for o in 0..out {
            for ti in 0..t {
                assert_eq!(split[ti * out + o].to_bits(), one[o * t + ti].to_bits());
            }
        }
        assert_eq!(n.get(), 1);
    }
}
