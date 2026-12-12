//! The reference kernels, one forward and one backward for every op of the fixed set.
//!
//! Inputs arrive as `(values, shape)` already checked by `Op::out_shape`. Backward returns each wanted input's
//! grad contribution in that input's own layout; the device adds it in. Loops are plain and in a fixed order so
//! a recompute reads the same bits.

use crate::core::op::mm_dims;
use crate::core::{numel, Op};

use super::mutant::{self, Mutant};
use super::real::Real;

pub type In<'a, R> = (&'a [R], &'a [usize]);

fn last(shape: &[usize]) -> usize {
    shape[shape.len() - 1]
}

/// `op(a)[M,K] . op(b)[K,N]`; `ta` reads `a` stored `[K,M]`, `tb` reads `b` stored `[N,K]`.
#[allow(clippy::too_many_arguments)]
pub fn mm<R: Real>(m: usize, k: usize, n: usize, a: &[R], ta: bool, b: &[R], tb: bool) -> Vec<R> {
    let mut c = vec![R::zero(); m * n];
    for i in 0..m {
        for j in 0..n {
            let mut acc = R::zero();
            for p in 0..k {
                let av = if ta { a[p * m + i] } else { a[i * k + p] };
                let bv = if tb { b[j * k + p] } else { b[p * n + j] };
                acc += av * bv;
            }
            c[i * n + j] = acc;
        }
    }
    c
}

/// `[rows, cols] -> [cols, rows]`.
pub fn transpose<R: Real>(rows: usize, cols: usize, x: &[R]) -> Vec<R> {
    let mut y = vec![R::zero(); rows * cols];
    for r in 0..rows {
        for c in 0..cols {
            y[c * rows + r] = x[r * cols + c];
        }
    }
    y
}

/// The grads of one `mm`: `(dA, dB)` in their stored layouts, each only when wanted.
#[allow(clippy::too_many_arguments)]
/// One head of `Op::Attention` as the composed ops run it, in their order (Bmm, Scale, Mask(Causal 0), SoftmaxSink, Bmm), so
/// the CPU reads the fused op bit for bit as the composition: `(scores masked and scaled, probabilities, output)`.
fn attention_head<R: Real>(q: &[R], k: &[R], v: &[R], t: usize, d: usize, scale: f64) -> (Vec<R>, Vec<R>) {
    let sc = R::from_f64(scale);
    let causal = crate::core::MaskKind::Causal { offset: 0 };
    let s: Vec<R> = mm(t, d, t, q, false, k, true)
        .into_iter()
        .enumerate()
        .map(|(i, a)| if causal.visible(i, t, t) { a * sc } else { R::neg_inf() })
        .collect();
    let p = softmax_rows(&s, t, None).0;
    let o = mm(t, t, d, &p, false, v, false);
    (p, o)
}

/// The grads of one head of `Op::Attention` as the composed ops' backward reads them: `(dq, dk, dv)`.
#[allow(clippy::too_many_arguments)]
fn attention_head_back<R: Real>(q: &[R], k: &[R], v: &[R], g: &[R], t: usize, d: usize, scale: f64) -> (Vec<R>, Vec<R>, Vec<R>) {
    let (p, _) = attention_head(q, k, v, t, d, scale);
    // y = p v: dp = g v^T, dv = p^T g
    let (dp, dv) = mm_back(t, t, d, &p, false, v, false, g, true, true);
    let (dp, dv) = (dp.unwrap(), dv.unwrap());
    let causal = crate::core::MaskKind::Causal { offset: 0 };
    let sc = R::from_f64(scale);
    let mut ds = vec![R::zero(); t * t];
    for r in 0..t {
        let mut dot = R::zero();
        for j in 0..t {
            dot += dp[r * t + j] * p[r * t + j];
        }
        for j in 0..t {
            let i = r * t + j;
            // softmax's backward, then the mask's (zero where unseen), then the scale's
            ds[i] = if causal.visible(i, t, t) { p[i] * (dp[i] - dot) * sc } else { R::zero() };
        }
    }
    // s = q k^T
    let (dq, dk) = mm_back(t, d, t, q, false, k, true, &ds, true, true);
    (dq.unwrap(), dk.unwrap(), dv)
}

fn mm_back<R: Real>(
    m: usize,
    k: usize,
    n: usize,
    a: &[R],
    ta: bool,
    b: &[R],
    tb: bool,
    g: &[R],
    want_a: bool,
    want_b: bool,
) -> (Option<Vec<R>>, Option<Vec<R>>) {
    let da = want_a.then(|| {
        let d = mm(m, n, k, g, false, b, !tb);
        if ta {
            transpose(m, k, &d)
        } else {
            d
        }
    });
    let db = want_b.then(|| {
        let d = mm(k, m, n, a, !ta, g, false);
        if tb {
            transpose(k, n, &d)
        } else {
            d
        }
    });
    (da, db)
}

fn sigmoid<R: Real>(x: R) -> R {
    R::one() / (R::one() + (-x).exp())
}

/// `(min(1, thr / (n + eps)), n, clipped)` of one vector, `n` its L2 norm.
fn l2_clip_factor<R: Real>(row: &[R], thr: f64, eps: f64) -> (R, R, bool) {
    let mut ss = R::zero();
    for &v in row {
        ss += v * v;
    }
    let n = ss.sqrt();
    let thr = if mutant::on(Mutant::L2ClipThrSign) { -thr } else { thr };
    let eps = if mutant::on(Mutant::L2ClipEps) { 0.0 } else { eps };
    let f = R::from_f64(thr) / (n + R::from_f64(eps));
    if f < R::one() {
        (f, n, true)
    } else {
        (R::one(), n, false)
    }
}

/// A row's sum plus `eps`.
fn sum_eps<R: Real>(row: &[R], eps: f64) -> R {
    let mut z = R::zero();
    for &v in row {
        z += v;
    }
    z + R::from_f64(if mutant::on(Mutant::SumNormEps) { 0.0 } else { eps })
}

/// The refusal a kernel's inputs can earn before it runs: `SumNorm` divides each row by `sum + eps`, so a row whose
/// divisor reads zero (or not a number) has no share to give. Named, never a divide-by-zero in the loss. The Python
/// door has no sum-norm to copy (the Python reference normalizes through softmax only), so the
/// refusal is this crate's own, taken by `CpuDevice` before forward and backward alike.
pub fn check_inputs<R: Real>(op: &Op, ins: &[In<R>]) -> std::result::Result<(), String> {
    if let Op::SumNorm { eps } = op {
        let (x, xs) = ins[0];
        let d = last(xs);
        for (r, row) in x.chunks_exact(d).enumerate() {
            let z = sum_eps(row, *eps).to_f64();
            if z == 0.0 || !z.is_finite() {
                return Err(format!(
                    "sum_norm: row {r} sums to {z} with eps {eps}: a zero divisor leaves no share to normalize"
                ));
            }
        }
    }
    Ok(())
}

/// erf in f64, to about 2e-15: the Taylor series under |x| < 2, erfc's continued fraction (modified Lentz) past it.
pub fn erf(x: f64) -> f64 {
    if x.is_nan() {
        return x;
    }
    let a = x.abs();
    let v = if a < 2.0 {
        let (mut term, mut sum, x2) = (a, a, a * a);
        for n in 1..200 {
            term *= -x2 / n as f64;
            let t = term / (2 * n + 1) as f64;
            sum += t;
            if t.abs() < 1e-17 * sum.abs() {
                break;
            }
        }
        sum * std::f64::consts::FRAC_2_SQRT_PI
    } else {
        // erfc(a) = exp(-a^2)/sqrt(pi) * 1 / (a + (1/2) / (a + 1 / (a + (3/2) / (a + 2 / (a + ...)))))
        let tiny = 1e-300;
        let mut f = a;
        let (mut c, mut d) = (a, 0.0);
        for k in 1..500 {
            let ak = k as f64 / 2.0;
            d = a + ak * d;
            d = if d.abs() < tiny { tiny } else { d };
            c = a + ak / c;
            c = if c.abs() < tiny { tiny } else { c };
            d = 1.0 / d;
            let delta = c * d;
            f *= delta;
            if (delta - 1.0).abs() < 1e-16 {
                break;
            }
        }
        1.0 - (-a * a).exp() / (f * std::f64::consts::PI.sqrt())
    };
    if x < 0.0 {
        -v
    } else {
        v
    }
}

/// GELU and its slope in torch's form and order, in the tape's own precision R (ATen's GeLU: x * 0.5 * (1 + erf(x * M_SQRT1_2)),
/// GeluBackward: cdf + x * exp(-0.5 x x) kBeta): erf rounded to R, so in f32 it is exactly -1 past x ~ -5.54 and the activation
/// exactly 0 there, as torch's f32 kernel holds it; in f64 it stays smooth for the gradcheck.
fn gelu_r<R: Real>(x: R) -> (R, R) {
    let half = R::from_f64(0.5);
    let e = R::from_f64(erf((x * R::from_f64(std::f64::consts::FRAC_1_SQRT_2)).to_f64()));
    let cdf = half * (R::one() + e);
    let k_beta = R::from_f64(std::f64::consts::FRAC_2_SQRT_PI * std::f64::consts::FRAC_1_SQRT_2 * 0.5);
    let pdf = R::from_f64((R::from_f64(-0.5) * x * x).to_f64().exp()) * k_beta;
    (x * half * (R::one() + e), cdf + x * pdf)
}

/// A row's `(x - mean) * inv` and `inv = 1 / sqrt(var + eps)`, the variance biased, summed in R in index order.
fn layer_norm_row<R: Real>(row: &[R], eps: f64) -> (Vec<R>, R) {
    let dn = R::from_f64(row.len() as f64);
    let mut s = R::zero();
    for &v in row {
        s += v;
    }
    let mean = s / dn;
    let mut ss = R::zero();
    for &v in row {
        ss += (v - mean) * (v - mean);
    }
    let inv = R::one() / (ss / dn + R::from_f64(eps)).sqrt();
    (row.iter().map(|&v| (v - mean) * inv).collect(), inv)
}

/// `[.., T, D]` read as `(outer, T, D)`.
fn rows3(xs: &[usize]) -> (usize, usize, usize) {
    let (t, d) = (xs[xs.len() - 2], xs[xs.len() - 1]);
    (numel(xs) / (t * d), t, d)
}

/// Softmax rows with an optional per-head sink; returns `(y, p_sink per row)`.
fn softmax_rows<R: Real>(x: &[R], c: usize, sink: Option<&[R]>) -> (Vec<R>, Vec<R>) {
    let rows = x.len() / c;
    let mut y = vec![R::zero(); x.len()];
    let mut ps = vec![R::zero(); rows];
    for r in 0..rows {
        let row = &x[r * c..(r + 1) * c];
        let s = sink.map(|s| s[r / (rows / s.len())]);
        let mut m = R::neg_inf();
        for &v in row {
            m = m.max(v);
        }
        if let Some(s) = s {
            m = m.max(s);
        }
        if m.partial_cmp(&R::neg_inf()) != Some(std::cmp::Ordering::Greater) {
            // every key unseen and no finite sink: the row reads zeros (its grads zero), never NaN
            continue;
        }
        let mut z = R::zero();
        for (j, &v) in row.iter().enumerate() {
            let e = (v - m).exp();
            y[r * c + j] = e;
            z += e;
        }
        let es = s.map(|s| (s - m).exp());
        if let Some(es) = es {
            z += es;
        }
        for j in 0..c {
            y[r * c + j] = y[r * c + j] / z;
        }
        if let Some(es) = es {
            ps[r] = es / z;
        }
    }
    (y, ps)
}

fn rope_angle(pos: i64, i: usize, d: usize, theta: f64) -> (f64, f64) {
    let two = if mutant::on(Mutant::RopeTheta) {
        1.0
    } else {
        2.0
    };
    let freq = theta.powf(-two * i as f64 / d as f64);
    let a = pos as f64 * freq;
    (a.cos(), a.sin())
}

/// Rotate `x [T,H,D]` by `sign * angle`.
fn rope<R: Real>(
    x: &[R],
    shape: &[usize],
    pos: &[i64],
    theta: f64,
    neox: bool,
    sign: f64,
) -> Vec<R> {
    let (h, d) = (shape[1], shape[2]);
    let half = d / 2;
    let mut y = vec![R::zero(); x.len()];
    for (ti, &p) in pos.iter().enumerate().take(shape[0]) {
        for hi in 0..h {
            let base = (ti * h + hi) * d;
            for i in 0..half {
                let (c, s) = rope_angle(p, i, d, theta);
                let (c, s) = (R::from_f64(c), R::from_f64(sign * s));
                let (i0, i1) = if neox {
                    (i, i + half)
                } else {
                    (2 * i, 2 * i + 1)
                };
                let (x0, x1) = (x[base + i0], x[base + i1]);
                y[base + i0] = x0 * c - x1 * s;
                y[base + i1] = x0 * s + x1 * c;
            }
        }
    }
    y
}

fn rms_eps(eps: f64) -> f64 {
    if mutant::on(Mutant::RmsEps) {
        0.0
    } else {
        eps
    }
}

/// `out[o] = x[src(o)]` for `out.shape[k] = shape[perm[k]]`; `inverse` scatters back (`out[src(o)] = x[o]`, `x`
/// then in the permuted layout).
fn permute<R: Real>(x: &[R], shape: &[usize], perm: &[usize], inverse: bool) -> Vec<R> {
    let rank = shape.len();
    let mut stride = vec![1usize; rank];
    for k in (0..rank.saturating_sub(1)).rev() {
        stride[k] = stride[k + 1] * shape[k + 1];
    }
    let out_shape: Vec<usize> = perm.iter().map(|&p| shape[p]).collect();
    let mut y = vec![R::zero(); x.len()];
    let mut idx = vec![0usize; rank];
    for o in 0..x.len() {
        let src: usize = (0..rank).map(|k| idx[k] * stride[perm[k]]).sum();
        if inverse {
            y[src] = x[o];
        } else {
            y[o] = x[src];
        }
        for k in (0..rank).rev() {
            idx[k] += 1;
            if idx[k] < out_shape[k] {
                break;
            }
            idx[k] = 0;
        }
    }
    y
}

/// Additive F32 delta over a contiguous slice of `lm_head` rows (`start..start + rows`), applied before softcap.
#[derive(Clone, Copy)]
pub(crate) struct SpecialHeadSlice<'a, R> {
    pub start: usize,
    pub rows: usize,
    pub delta: &'a [R],
}

/// Its capped logits for the positions `rows` of `h [T,d]` into `z [rows.len(),V]`: `h . w[v]`, then its softcap
/// `cap * tanh(x / cap)` when it has one. The one definition of the head's logits, read by the lean head's one
/// chunk walk below (the tape's `LeanHead` / `LeanHeadSpecial` ops and `loss::head` all compose it).
#[allow(clippy::too_many_arguments)]
fn head_logits_with_special<R: Real>(
    h: &[R],
    w: &[R],
    d: usize,
    v: usize,
    rows: std::ops::Range<usize>,
    cap: Option<f64>,
    special: Option<SpecialHeadSlice<'_, R>>,
    z: &mut [R],
) {
    let s_end = special.as_ref().map_or(0, |s| s.start + s.rows);
    for (r, t) in rows.enumerate() {
        let hr = &h[t * d..(t + 1) * d];
        for (vi, zv) in z[r * v..(r + 1) * v].iter_mut().enumerate() {
            let wr = &w[vi * d..(vi + 1) * d];
            let mut a = R::zero();
            for k in 0..d {
                a += hr[k] * wr[k];
            }
            if let Some(sp) = special.as_ref() {
                if vi >= sp.start && vi < s_end {
                    let sr = &sp.delta[(vi - sp.start) * d..(vi - sp.start + 1) * d];
                    let mut da = R::zero();
                    for k in 0..d {
                        da += hr[k] * sr[k];
                    }
                    a += da;
                }
            }
            if let Some(c) = cap {
                let c = R::from_f64(c);
                a = c * (a / c).tanh();
            }
            *zv = a;
        }
    }
}

/// `cap * tanh(x / cap)` when it has one.
#[allow(dead_code)]
pub(crate) fn head_logits<R: Real>(
    h: &[R],
    w: &[R],
    d: usize,
    v: usize,
    rows: std::ops::Range<usize>,
    cap: Option<f64>,
    z: &mut [R],
) {
    head_logits_with_special(h, w, d, v, rows, cap, None, z);
}

/// The one softcap derivative: d(cap * tanh(x / cap))/dx read from `t = tanh(x / cap)`, the capped value over its
/// cap: `1 - t^2`. `Op::Softcap`'s backward, the lean head's and (through it) `loss::head` all read it.
pub(crate) fn softcap_slope<R: Real>(t: R) -> R {
    R::one() - t * t
}

/// One row's log-normaliser, the head's one: the row's max, then the sum of exps accumulated in f64.
fn row_lse<R: Real>(zr: &[R]) -> f64 {
    let m = zr.iter().fold(R::neg_inf(), |m, &a| m.max(a)).to_f64();
    let s: f64 = zr.iter().map(|&a| (a.to_f64() - m).exp()).sum();
    m + s.ln()
}

/// The bare self beside it: its hidden states `h [T,d]` read with the adapter off, and a `[chunk,V]` scratch
/// for its logits. The bare side takes no gradient.
pub(crate) struct Bare<'a, R> {
    pub h: &'a [R],
    pub z: &'a mut [R],
}

/// What one read of the lean head gives: log p of each target; when its terms are asked, its entropy at each
/// position and, beside a bare self, KL(it || bare) at each position (f64, exact over the vocabulary).
pub(crate) struct LeanRead<R> {
    pub lp: Vec<R>,
    pub entropy: Vec<f64>,
    pub kl: Vec<f64>,
}

/// One chunk as the walk hands it over: its positions, its capped logits `z [rows,V]` (the backward turns them into
/// dlogits in place), each row's lse, and the bare self's logits and lse when the chunk asked for them.
struct Chunk<'z, R> {
    rows: std::ops::Range<usize>,
    z: &'z mut [R],
    lse: Vec<f64>,
    bare: Option<(&'z [R], Vec<f64>)>,
}

/// The one chunk loop of its head: for each chunk of positions that `live` keeps (`(hers, bare)`), its capped logits
/// and each row's lse, the bare self's beside them when asked, then `each`. Nothing `[T,V]` is ever made.
#[allow(clippy::too_many_arguments)]
fn walk_chunks<R: Real>(
    h: &[R],
    w: &[R],
    (t, d, v): (usize, usize, usize),
    step: usize,
    cap: Option<f64>,
    special: Option<SpecialHeadSlice<'_, R>>,
    z: &mut [R],
    mut bare: Option<Bare<'_, R>>,
    live: impl Fn(std::ops::Range<usize>) -> (bool, bool),
    mut each: impl FnMut(Chunk<'_, R>),
) {
    let lse_of = |z: &[R], n: usize| (0..n).map(|r| row_lse(&z[r * v..(r + 1) * v])).collect::<Vec<f64>>();
    for c0 in (0..t).step_by(step) {
        let rows = c0..(c0 + step).min(t);
        let (hers, with_bare) = live(rows.clone());
        if !hers {
            continue;
        }
        let n = rows.len();
        head_logits_with_special(h, w, d, v, rows.clone(), cap, special, z);
        let lse = lse_of(z, n);
        let bare = match bare.as_mut().filter(|_| with_bare) {
            Some(b) => {
                head_logits_with_special(b.h, w, d, v, rows.clone(), cap, None, b.z);
                Some((&*b.z, lse_of(b.z, n)))
            }
            None => None,
        };
        each(Chunk { rows, z, lse, bare });
    }
}

/// The lean head's forward: log p of each target, a chunk of positions at a time. With `terms`, its entropy
/// and, beside `bare`, KL(it || bare) per position, in f64. `Op::LeanHead` reads `lp`; `loss::head` reads all three.
#[allow(clippy::too_many_arguments)]
pub(crate) fn lean_head_forward<R: Real>(
    h: &[R],
    hs: &[usize],
    w: &[R],
    ws: &[usize],
    targets: &[u32],
    step: usize,
    cap: Option<f64>,
    z: &mut [R],
    terms: bool,
    bare: Option<Bare<'_, R>>,
) -> LeanRead<R> {
    lean_head_forward_special(h, hs, w, ws, targets, step, cap, None, z, terms, bare)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn lean_head_forward_special<R: Real>(
    h: &[R],
    hs: &[usize],
    w: &[R],
    ws: &[usize],
    targets: &[u32],
    step: usize,
    cap: Option<f64>,
    special: Option<SpecialHeadSlice<'_, R>>,
    z: &mut [R],
    terms: bool,
    bare: Option<Bare<'_, R>>,
) -> LeanRead<R> {
    let (t, d, v) = (hs[0], hs[1], ws[0]);
    let with_bare = terms && bare.is_some();
    let mut out = LeanRead {
        lp: Vec::with_capacity(t),
        entropy: Vec::new(),
        kl: Vec::new(),
    };
    walk_chunks(h, w, (t, d, v), step, cap, special, z, bare, |_| (true, with_bare), |c| {
        for (r, ti) in c.rows.enumerate() {
            let zr = &c.z[r * v..(r + 1) * v];
            let lse = c.lse[r];
            out.lp.push(R::from_f64(zr[targets[ti] as usize].to_f64() - lse));
            if !terms {
                continue;
            }
            let qr = c.bare.as_ref().map(|(zb, lb)| (&zb[r * v..(r + 1) * v], lb[r]));
            let (mut ent, mut kl) = (0.0f64, 0.0f64);
            for (j, &a) in zr.iter().enumerate() {
                let ls = a.to_f64() - lse;
                let p = ls.exp();
                ent -= p * ls;
                if let Some((zb, lb)) = qr {
                    kl += p * (ls - (zb[j].to_f64() - lb));
                }
            }
            out.entropy.push(ent);
            if qr.is_some() {
                out.kl.push(kl);
            }
        }
    });
    out
}

/// The coefficient on KL(it || bare) at each position, and the bare self it reads against.
pub(crate) struct KlCoef<'a, R> {
    pub coef: &'a [R],
    pub bare: Bare<'a, R>,
}

/// The lean head's backward: the gradient of `sum_t g[t] * log p_t + sum_t kl[t] * KL_t` on `h` and on `w`, added
/// into `dh` and `dw` when given. Per chunk the logits are recomputed into `z`, turned into dlogits in place (f64,
/// then the compute scalar), and read into the two matmuls. A chunk with no live coefficient is never recomputed;
/// the bare self's logits only where a KL coefficient is live.
#[allow(clippy::too_many_arguments)]
pub(crate) fn lean_head_backward<R: Real>(
    h: &[R],
    hs: &[usize],
    w: &[R],
    ws: &[usize],
    targets: &[u32],
    step: usize,
    cap: Option<f64>,
    g: &[R],
    kl: Option<KlCoef<'_, R>>,
    dh: Option<&mut [R]>,
    dw: Option<&mut [R]>,
    z: &mut [R],
) {
    lean_head_backward_special(h, hs, w, ws, targets, step, cap, None, g, kl, dh, dw, None, z);
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn lean_head_backward_special<R: Real>(
    h: &[R],
    hs: &[usize],
    w: &[R],
    ws: &[usize],
    targets: &[u32],
    step: usize,
    cap: Option<f64>,
    special: Option<SpecialHeadSlice<'_, R>>,
    g: &[R],
    kl: Option<KlCoef<'_, R>>,
    mut dh: Option<&mut [R]>,
    mut dw: Option<&mut [R]>,
    mut d_special: Option<&mut [R]>,
    z: &mut [R],
) {
    let (t, d, v) = (hs[0], hs[1], ws[0]);
    let cap_grad = cap.filter(|_| !mutant::on(Mutant::LeanHeadCapGrad));
    let (ck, bare) = match kl {
        Some(k) => (Some(k.coef), Some(k.bare)),
        None => (None, None),
    };
    let ckf = |ti: usize| ck.map_or(0.0, |c| c[ti].to_f64());
    let live = |rows: std::ops::Range<usize>| {
        let wants_kl = rows.clone().any(|ti| ckf(ti) != 0.0);
        (wants_kl || rows.into_iter().any(|ti| g[ti].to_f64() != 0.0), wants_kl)
    };
    walk_chunks(h, w, (t, d, v), step, cap, special, z, bare, live, |c| {
        for (r, ti) in c.rows.clone().enumerate() {
            let (ca, cc) = (g[ti].to_f64(), ckf(ti));
            let zr = &mut c.z[r * v..(r + 1) * v];
            if ca == 0.0 && cc == 0.0 {
                zr.iter_mut().for_each(|x| *x = R::zero());
                continue;
            }
            let lse = c.lse[r];
            let tg = targets[ti] as usize;
            // KL_t first: its gradient on logit j is p_j (log p_j - log q_j - KL_t)
            let qr = c.bare.as_ref().filter(|_| cc != 0.0).map(|(zb, lb)| (&zb[r * v..(r + 1) * v], lb[r]));
            let kl_t: f64 = qr.map_or(0.0, |(zb, lb)| {
                zr.iter()
                    .zip(zb)
                    .map(|(&a, &b)| {
                        let ls = a.to_f64() - lse;
                        ls.exp() * (ls - (b.to_f64() - lb))
                    })
                    .sum()
            });
            for (j, zv) in zr.iter_mut().enumerate() {
                let zf = zv.to_f64();
                let ls = zf - lse;
                let p = ls.exp();
                let one = if j == tg { 1.0 } else { 0.0 };
                let mut da = ca * (one - p);
                if let Some((zb, lb)) = qr {
                    da += cc * p * (ls - (zb[j].to_f64() - lb) - kl_t);
                }
                if let Some(cp) = cap_grad {
                    da *= softcap_slope(zf / cp);
                }
                *zv = R::from_f64(da);
            }
        }
        for (r, ti) in c.rows.enumerate() {
            let zr = &c.z[r * v..(r + 1) * v];
            if let Some(dh) = dh.as_deref_mut() {
                let dr = &mut dh[ti * d..(ti + 1) * d];
                for (vi, &da) in zr.iter().enumerate() {
                    if da == R::zero() {
                        continue;
                    }
                    let wr = &w[vi * d..(vi + 1) * d];
                    for k in 0..d {
                        dr[k] += da * wr[k];
                    }
                }
                if let Some(sp) = special.as_ref() {
                    for si in 0..sp.rows {
                        let da = zr[sp.start + si];
                        if da == R::zero() {
                            continue;
                        }
                        let sr = &sp.delta[si * d..(si + 1) * d];
                        for k in 0..d {
                            dr[k] += da * sr[k];
                        }
                    }
                }
            }
            if let Some(dw) = dw.as_deref_mut() {
                let hr = &h[ti * d..(ti + 1) * d];
                for (vi, &da) in zr.iter().enumerate() {
                    if da == R::zero() {
                        continue;
                    }
                    let dr = &mut dw[vi * d..(vi + 1) * d];
                    for k in 0..d {
                        dr[k] += da * hr[k];
                    }
                }
            }
            if let (Some(sp), Some(dsp)) = (special.as_ref(), d_special.as_deref_mut()) {
                let hr = &h[ti * d..(ti + 1) * d];
                for si in 0..sp.rows {
                    let da = zr[sp.start + si];
                    if da == R::zero() {
                        continue;
                    }
                    let dr = &mut dsp[si * d..(si + 1) * d];
                    for k in 0..d {
                        dr[k] += da * hr[k];
                    }
                }
            }
        }
    });
}

/// The scratch elements an op walks in (`[chunk,V]` for the lean head), zero for every other op. A device hands
/// [`forward`] and [`backward`] a scratch of this length from its arena.
pub fn scratch_len(op: &Op, in_shapes: &[&[usize]]) -> usize {
    match op {
        Op::LeanHead { chunk, .. } | Op::LeanHeadSpecial { chunk, .. } => {
            (*chunk).min(in_shapes[0][0]) * in_shapes[1][0]
        }
        _ => 0,
    }
}

/// The scratch the device handed in, or a local one when it handed none (a direct kernel call).
fn scratch_or<'a, R: Real>(
    scratch: Option<&'a mut [R]>,
    local: &'a mut Vec<R>,
    n: usize,
) -> &'a mut [R] {
    match scratch {
        Some(s) if s.len() >= n => s,
        _ => {
            local.resize(n, R::zero());
            local.as_mut_slice()
        }
    }
}

fn conv_short<R: Real>(x: &[R], w: &[R], t: usize, c: usize, k: usize) -> Vec<R> {
    let mut y = vec![R::zero(); t * c];
    for ti in 0..t {
        for ci in 0..c {
            let mut acc = R::zero();
            for ki in 0..k {
                if let Some(src) = (ti + ki).checked_sub(k - 1) {
                    acc += w[ci * k + ki] * x[src * c + ci];
                }
            }
            y[ti * c + ci] = acc;
        }
    }
    y
}

pub fn forward<R: Real>(
    op: &Op,
    ins: &[In<R>],
    out_shape: &[usize],
    scratch: Option<&mut [R]>,
) -> Vec<R> {
    let (x, xs) = ins[0];
    match op {
        Op::Matmul { ta, tb } => {
            let (b, bs) = ins[1];
            let (m, k, _, n) = mm_dims(xs, *ta, bs, *tb);
            mm(m, k, n, x, *ta, b, *tb)
        }
        Op::Bmm { ta, tb } => {
            let (b, bs) = ins[1];
            let (m, k, _, n) = mm_dims(xs, *ta, bs, *tb);
            let mut y = Vec::with_capacity(numel(out_shape));
            for bi in 0..xs[0] {
                let xa = &x[bi * m * k..(bi + 1) * m * k];
                let wb = &b[bi * k * n..(bi + 1) * k * n];
                y.extend(mm(m, k, n, xa, *ta, wb, *tb));
            }
            y
        }
        Op::GroupedMatmul { ids, tw } => {
            let (w, ws) = ins[1];
            let (k, n) = (xs[1], out_shape[1]);
            let per = ws[1] * ws[2];
            let mut y = Vec::with_capacity(numel(out_shape));
            for (r, &e) in ids.iter().enumerate() {
                let we = &w[e as usize * per..(e as usize + 1) * per];
                y.extend(mm(1, k, n, &x[r * k..(r + 1) * k], false, we, *tw));
            }
            y
        }
        Op::Add | Op::Mul => {
            let (b, _) = ins[1];
            let nb = b.len();
            let add = matches!(op, Op::Add);
            x.iter()
                .enumerate()
                .map(|(i, &a)| if add { a + b[i % nb] } else { a * b[i % nb] })
                .collect()
        }
        Op::Scale(s) => {
            let s = R::from_f64(*s);
            x.iter().map(|&v| v * s).collect()
        }
        Op::RmsNorm { eps } => {
            let d = last(xs);
            let eps = R::from_f64(rms_eps(*eps));
            let mut y = vec![R::zero(); x.len()];
            for r in 0..x.len() / d {
                let row = &x[r * d..(r + 1) * d];
                let mut ss = R::zero();
                for &v in row {
                    ss += v * v;
                }
                let inv = R::one() / (ss / R::from_f64(d as f64) + eps).sqrt();
                for j in 0..d {
                    y[r * d + j] = row[j] * inv;
                }
            }
            y
        }
        Op::Silu => x.iter().map(|&v| v * sigmoid(v)).collect(),
        Op::L2Clip { thr, eps } => {
            let d = last(xs);
            let mut y = x.to_vec();
            for row in y.chunks_exact_mut(d) {
                let f = l2_clip_factor(row, *thr, *eps).0;
                row.iter_mut().for_each(|v| *v = *v * f);
            }
            y
        }
        Op::SumNorm { eps } => {
            let d = last(xs);
            let mut y = x.to_vec();
            for row in y.chunks_exact_mut(d) {
                let z = sum_eps(row, *eps);
                row.iter_mut().for_each(|v| *v = *v / z);
            }
            y
        }
        Op::Attention { scale } => {
            let (h, t, d) = (xs[0], xs[1], xs[2]);
            let (k, v) = (ins[1].0, ins[2].0);
            let w = t * d;
            (0..h).flat_map(|hi| attention_head(&x[hi * w..(hi + 1) * w], &k[hi * w..(hi + 1) * w], &v[hi * w..(hi + 1) * w], t, d, *scale).1).collect()
        }
        Op::SoftmaxSink => softmax_rows(x, last(xs), ins.get(1).map(|s| s.0)).0,
        Op::Rope { pos, theta, neox } => rope(x, xs, pos, *theta, *neox, 1.0),
        Op::GetRows { ids } => {
            let d = xs[1];
            let mut y = Vec::with_capacity(ids.len() * d);
            for &i in ids.iter() {
                y.extend_from_slice(&x[i as usize * d..(i as usize + 1) * d]);
            }
            y
        }
        Op::ScatterAdd { ids } => {
            let (s, _) = ins[1];
            let d = xs[1];
            let mut y = x.to_vec();
            for (r, &i) in ids.iter().enumerate() {
                for j in 0..d {
                    y[i as usize * d + j] += s[r * d + j];
                }
            }
            y
        }
        Op::ConvShort => {
            let (w, ws) = ins[1];
            conv_short(x, w, xs[0], xs[1], ws[1])
        }
        Op::Softcap { cap } => {
            let cap = R::from_f64(*cap);
            x.iter().map(|&v| cap * (v / cap).tanh()).collect()
        }
        Op::LogSoftmax { chunk } => {
            let v = last(xs);
            let rows = x.len() / v;
            let mut y = vec![R::zero(); x.len()];
            for c0 in (0..rows).step_by(*chunk) {
                for r in c0..(c0 + chunk).min(rows) {
                    let row = &x[r * v..(r + 1) * v];
                    let mut m = R::neg_inf();
                    for &a in row {
                        m = m.max(a);
                    }
                    let mut z = R::zero();
                    for &a in row {
                        z += (a - m).exp();
                    }
                    let lz = m + z.ln();
                    for j in 0..v {
                        y[r * v + j] = row[j] - lz;
                    }
                }
            }
            y
        }
        Op::Mask { kind } => {
            let (tq, tk) = (xs[xs.len() - 2], xs[xs.len() - 1]);
            x.iter()
                .enumerate()
                .map(|(i, &a)| {
                    if kind.visible(i, tq, tk) {
                        a
                    } else {
                        R::neg_inf()
                    }
                })
                .collect()
        }
        Op::Reshape { .. } => x.to_vec(),
        Op::Permute { perm } => permute(x, xs, perm, false),
        Op::Sigmoid => x.iter().map(|&v| sigmoid(v)).collect(),
        Op::LayerNorm { eps } => {
            let d = last(xs);
            x.chunks_exact(d).flat_map(|row| layer_norm_row(row, *eps).0).collect()
        }
        Op::Gelu => x.iter().map(|&v| gelu_r(v).0).collect(),
        Op::Abs => x.iter().map(|&v| if v < R::zero() { -v } else { v }).collect(),
        Op::Concat => {
            let (b, bs) = ins[1];
            let (da, db) = (last(xs), last(bs));
            let mut y = Vec::with_capacity(x.len() + b.len());
            for (ra, rb) in x.chunks_exact(da).zip(b.chunks_exact(db)) {
                y.extend_from_slice(ra);
                y.extend_from_slice(rb);
            }
            y
        }
        Op::MeanRows => {
            let (o, t, d) = rows3(xs);
            let tn = R::from_f64(t as f64);
            let mut y = vec![R::zero(); o * d];
            for oi in 0..o {
                for ti in 0..t {
                    for j in 0..d {
                        y[oi * d + j] += x[(oi * t + ti) * d + j];
                    }
                }
                for j in 0..d {
                    y[oi * d + j] = y[oi * d + j] / tn;
                }
            }
            y
        }
        Op::GatherTarget { ids } => {
            let v = xs[1];
            ids.iter()
                .enumerate()
                .map(|(t, &i)| x[t * v + i as usize])
                .collect()
        }
        Op::LeanHead {
            targets,
            chunk,
            cap,
        } => {
            let (w, ws) = ins[1];
            let mut local = Vec::new();
            let z = scratch_or(scratch, &mut local, scratch_len(op, &[xs, ws]));
            lean_head_forward(x, xs, w, ws, targets, *chunk, *cap, z, false, None).lp
        }
        Op::LeanHeadSpecial {
            targets,
            chunk,
            cap,
            special_start,
        } => {
            let (w, ws) = ins[1];
            let (sp, sps) = ins[2];
            let mut local = Vec::new();
            let z = scratch_or(scratch, &mut local, scratch_len(op, &[xs, ws]));
            lean_head_forward_special(
                x,
                xs,
                w,
                ws,
                targets,
                *chunk,
                *cap,
                Some(SpecialHeadSlice { start: *special_start, rows: sps[0], delta: sp }),
                z,
                false,
                None,
            )
            .lp
        }
        Op::ClampSwiGlu { gate_max, up_lim, alpha } => {
            let (u, _) = ins[1];
            let (gmax, ulim, a) = (R::from_f64(*gate_max), R::from_f64(*up_lim), R::from_f64(*alpha));
            x.iter()
                .zip(u)
                .map(|(&gv, &uv)| {
                    let gc = if gv > gmax { gmax } else { gv };
                    let uc = if uv < -ulim { -ulim } else if uv > ulim { ulim } else { uv };
                    gc * sigmoid(a * gc) * (uc + R::one())
                })
                .collect()
        }
        Op::RopeTable => {
            let (cs, _) = ins[1];
            rope_table(x, xs, cs, 1.0)
        }
        Op::GroupedMatmulMxfp4 { .. } | Op::GroupedMatmulIq2Xxs { .. } | Op::GroupedMatmulIq2S { .. } => {
            unreachable!("handled directly by CpuDevice with U8 blocks")
        }
    }
}

/// Each wanted input's grad contribution, in that input's layout.
pub fn backward<R: Real>(
    op: &Op,
    ins: &[In<R>],
    g: &[R],
    want: &[bool],
    scratch: Option<&mut [R]>,
) -> Vec<Option<Vec<R>>> {
    let (x, xs) = ins[0];
    let w0 = want[0];
    let w1 = want.get(1).copied().unwrap_or(false);
    match op {
        Op::Matmul { ta, tb } => {
            let (b, bs) = ins[1];
            let (m, k, _, n) = mm_dims(xs, *ta, bs, *tb);
            let (da, db) = mm_back(m, k, n, x, *ta, b, *tb, g, w0, w1);
            vec![da, db]
        }
        Op::Bmm { ta, tb } => {
            let (b, bs) = ins[1];
            let (m, k, _, n) = mm_dims(xs, *ta, bs, *tb);
            let mut da = w0.then(Vec::new);
            let mut db = w1.then(Vec::new);
            for bi in 0..xs[0] {
                let xa = &x[bi * m * k..(bi + 1) * m * k];
                let wb = &b[bi * k * n..(bi + 1) * k * n];
                let gb = &g[bi * m * n..(bi + 1) * m * n];
                let (a1, b1) = mm_back(m, k, n, xa, *ta, wb, *tb, gb, w0, w1);
                if let (Some(d), Some(v)) = (da.as_mut(), a1) {
                    d.extend(v);
                }
                if let (Some(d), Some(v)) = (db.as_mut(), b1) {
                    d.extend(v);
                }
            }
            vec![da, db]
        }
        Op::GroupedMatmul { ids, tw } => {
            let (w, ws) = ins[1];
            let (k, n) = (xs[1], if *tw { ws[1] } else { ws[2] });
            let per = ws[1] * ws[2];
            let mut dx = w0.then(|| vec![R::zero(); x.len()]);
            let mut dw = w1.then(|| vec![R::zero(); w.len()]);
            for (r, &e) in ids.iter().enumerate() {
                let e = e as usize;
                let we = &w[e * per..(e + 1) * per];
                let xr = &x[r * k..(r + 1) * k];
                let gr = &g[r * n..(r + 1) * n];
                let (a1, b1) = mm_back(1, k, n, xr, false, we, *tw, gr, w0, w1);
                if let (Some(d), Some(v)) = (dx.as_mut(), a1) {
                    d[r * k..(r + 1) * k].copy_from_slice(&v);
                }
                if let (Some(d), Some(v)) = (dw.as_mut(), b1) {
                    for (dst, src) in d[e * per..(e + 1) * per].iter_mut().zip(v) {
                        *dst += src;
                    }
                }
            }
            vec![dx, dw]
        }
        Op::Add | Op::Mul => {
            let (b, _) = ins[1];
            let nb = b.len();
            let add = matches!(op, Op::Add);
            let da = w0.then(|| {
                if add {
                    g.to_vec()
                } else {
                    g.iter()
                        .enumerate()
                        .map(|(i, &gv)| gv * b[i % nb])
                        .collect()
                }
            });
            let db = w1.then(|| {
                let mut d = vec![R::zero(); nb];
                for (i, &gv) in g.iter().enumerate() {
                    d[i % nb] += if add { gv } else { gv * x[i] };
                }
                d
            });
            vec![da, db]
        }
        Op::Scale(s) => {
            let s = R::from_f64(*s);
            vec![w0.then(|| g.iter().map(|&gv| gv * s).collect())]
        }
        Op::RmsNorm { eps } => {
            let d = last(xs);
            let eps = R::from_f64(rms_eps(*eps));
            let dn = R::from_f64(d as f64);
            let dx = w0.then(|| {
                let mut out = vec![R::zero(); x.len()];
                for r in 0..x.len() / d {
                    let row = &x[r * d..(r + 1) * d];
                    let gr = &g[r * d..(r + 1) * d];
                    let mut ss = R::zero();
                    for &v in row {
                        ss += v * v;
                    }
                    let inv = R::one() / (ss / dn + eps).sqrt();
                    let mut dot = R::zero();
                    for j in 0..d {
                        dot += gr[j] * row[j] * inv;
                    }
                    for j in 0..d {
                        out[r * d + j] = (gr[j] - row[j] * inv * dot / dn) * inv;
                    }
                }
                out
            });
            vec![dx]
        }
        Op::L2Clip { thr, eps } => {
            let d = last(xs);
            vec![w0.then(|| {
                let mut dx = g.to_vec();
                for (r, row) in x.chunks_exact(d).enumerate() {
                    let (f, n, clipped) = l2_clip_factor(row, *thr, *eps);
                    // a zero row is never clipped (thr > eps at construction); n > 0 keeps its backward finite
                    // even so
                    if !clipped || n <= R::zero() {
                        continue;
                    }
                    // y = f(n) x, f = thr / (n + eps): dx = f g - thr / ((n + eps)^2 n) (g . x) x
                    let gr = &g[r * d..(r + 1) * d];
                    let mut gx = R::zero();
                    for j in 0..d {
                        gx += gr[j] * row[j];
                    }
                    let ne = n + R::from_f64(*eps);
                    let c = R::from_f64(*thr) / (ne * ne * n) * gx;
                    for j in 0..d {
                        dx[r * d + j] = f * gr[j] - c * row[j];
                    }
                }
                dx
            })]
        }
        Op::SumNorm { eps } => {
            let d = last(xs);
            vec![w0.then(|| {
                let mut dx = vec![R::zero(); x.len()];
                for (r, row) in x.chunks_exact(d).enumerate() {
                    let z = sum_eps(row, *eps);
                    let gr = &g[r * d..(r + 1) * d];
                    let mut gx = R::zero();
                    for j in 0..d {
                        gx += gr[j] * row[j];
                    }
                    for j in 0..d {
                        dx[r * d + j] = gr[j] / z - gx / (z * z);
                    }
                }
                dx
            })]
        }
        Op::Silu => vec![w0.then(|| {
            x.iter()
                .zip(g)
                .map(|(&v, &gv)| {
                    let s = sigmoid(v);
                    gv * s * (R::one() + v * (R::one() - s))
                })
                .collect()
        })],
        Op::Attention { scale } => {
            let (h, t, d) = (xs[0], xs[1], xs[2]);
            let (k, v) = (ins[1].0, ins[2].0);
            let w = t * d;
            let (mut dq, mut dk, mut dv) = (Vec::with_capacity(x.len()), Vec::with_capacity(x.len()), Vec::with_capacity(x.len()));
            for hi in 0..h {
                let r = hi * w..(hi + 1) * w;
                let (a, b, c) = attention_head_back(&x[r.clone()], &k[r.clone()], &v[r.clone()], &g[r], t, d, *scale);
                dq.extend(a);
                dk.extend(b);
                dv.extend(c);
            }
            let w2 = want.get(2).copied().unwrap_or(false);
            vec![w0.then_some(dq), w1.then_some(dk), w2.then_some(dv)]
        }
        Op::SoftmaxSink => {
            let c = last(xs);
            let sink = ins.get(1).map(|s| s.0);
            let (y, ps) = softmax_rows(x, c, sink);
            let rows = x.len() / c;
            let mut dx = w0.then(|| vec![R::zero(); x.len()]);
            let mut ds = sink.filter(|_| w1).map(|s| vec![R::zero(); s.len()]);
            for r in 0..rows {
                let mut dot = R::zero();
                for j in 0..c {
                    dot += g[r * c + j] * y[r * c + j];
                }
                if let Some(d) = dx.as_mut() {
                    for j in 0..c {
                        d[r * c + j] = y[r * c + j] * (g[r * c + j] - dot);
                    }
                }
                if let Some(d) = ds.as_mut() {
                    let h = r / (rows / d.len());
                    d[h] += -(ps[r] * dot);
                }
            }
            if ins.len() == 2 {
                vec![dx, ds]
            } else {
                vec![dx]
            }
        }
        Op::Rope { pos, theta, neox } => vec![w0.then(|| rope(g, xs, pos, *theta, *neox, -1.0))],
        Op::GetRows { ids } => {
            let d = xs[1];
            vec![w0.then(|| {
                let mut dt = vec![R::zero(); x.len()];
                for (r, &i) in ids.iter().enumerate() {
                    for j in 0..d {
                        dt[i as usize * d + j] += g[r * d + j];
                    }
                }
                dt
            })]
        }
        Op::ScatterAdd { ids } => {
            let d = xs[1];
            let dbase = w0.then(|| g.to_vec());
            let dsrc = w1.then(|| {
                let mut out = Vec::with_capacity(ids.len() * d);
                for &i in ids.iter() {
                    out.extend_from_slice(&g[i as usize * d..(i as usize + 1) * d]);
                }
                out
            });
            vec![dbase, dsrc]
        }
        Op::ConvShort => {
            let (w, ws) = ins[1];
            let (t, c, k) = (xs[0], xs[1], ws[1]);
            let mut dx = w0.then(|| vec![R::zero(); x.len()]);
            let mut dw = w1.then(|| vec![R::zero(); w.len()]);
            for ti in 0..t {
                for ci in 0..c {
                    let gv = g[ti * c + ci];
                    for ki in 0..k {
                        if let Some(src) = (ti + ki).checked_sub(k - 1) {
                            if let Some(d) = dx.as_mut() {
                                d[src * c + ci] += gv * w[ci * k + ki];
                            }
                            if let Some(d) = dw.as_mut() {
                                d[ci * k + ki] += gv * x[src * c + ci];
                            }
                        }
                    }
                }
            }
            vec![dx, dw]
        }
        Op::Softcap { cap } => {
            let cap = R::from_f64(*cap);
            vec![w0.then(|| {
                x.iter()
                    .zip(g)
                    .map(|(&v, &gv)| gv * softcap_slope((v / cap).tanh()))
                    .collect()
            })]
        }
        Op::LogSoftmax { chunk } => {
            let v = last(xs);
            let rows = x.len() / v;
            vec![w0.then(|| {
                let mut dx = vec![R::zero(); x.len()];
                for c0 in (0..rows).step_by(*chunk) {
                    for r in c0..(c0 + chunk).min(rows) {
                        let row = &x[r * v..(r + 1) * v];
                        let gr = &g[r * v..(r + 1) * v];
                        let mut m = R::neg_inf();
                        for &a in row {
                            m = m.max(a);
                        }
                        let mut z = R::zero();
                        for &a in row {
                            z += (a - m).exp();
                        }
                        let mut gs = R::zero();
                        for &gv in gr {
                            gs += gv;
                        }
                        for j in 0..v {
                            dx[r * v + j] = gr[j] - (row[j] - m).exp() / z * gs;
                        }
                    }
                }
                dx
            })]
        }
        Op::Mask { kind } => {
            let (tq, tk) = (xs[xs.len() - 2], xs[xs.len() - 1]);
            vec![w0.then(|| {
                g.iter()
                    .enumerate()
                    .map(|(i, &gv)| {
                        if kind.visible(i, tq, tk) || mutant::on(Mutant::MaskGradPassThrough) {
                            gv
                        } else {
                            R::zero()
                        }
                    })
                    .collect()
            })]
        }
        Op::Reshape { .. } => vec![w0.then(|| g.to_vec())],
        Op::Permute { perm } => vec![w0.then(|| permute(g, xs, perm, true))],
        Op::LayerNorm { eps } => {
            let d = last(xs);
            let dn = R::from_f64(d as f64);
            vec![w0.then(|| {
                let mut dx = vec![R::zero(); x.len()];
                for (r, row) in x.chunks_exact(d).enumerate() {
                    let (xh, inv) = layer_norm_row(row, *eps);
                    let gr = &g[r * d..(r + 1) * d];
                    let (mut sg, mut sgx) = (R::zero(), R::zero());
                    for j in 0..d {
                        sg += gr[j];
                        sgx += gr[j] * xh[j];
                    }
                    for j in 0..d {
                        dx[r * d + j] = inv / dn * (dn * gr[j] - sg - xh[j] * sgx);
                    }
                }
                dx
            })]
        }
        Op::Gelu => vec![w0.then(|| {
            x.iter()
                .zip(g)
                .map(|(&v, &gv)| gv * gelu_r(v).1)
                .collect()
        })],
        Op::Abs => vec![w0.then(|| {
            x.iter()
                .zip(g)
                .map(|(&v, &gv)| {
                    if v > R::zero() {
                        gv
                    } else if v < R::zero() {
                        -gv
                    } else {
                        R::zero()
                    }
                })
                .collect()
        })],
        Op::Concat => {
            let (_, bs) = ins[1];
            let (da, db) = (last(xs), last(bs));
            let rows = x.len() / da;
            let w = da + db;
            let ga = w0.then(|| (0..rows).flat_map(|r| g[r * w..r * w + da].to_vec()).collect());
            let gb = w1.then(|| (0..rows).flat_map(|r| g[r * w + da..(r + 1) * w].to_vec()).collect());
            vec![ga, gb]
        }
        Op::MeanRows => {
            let (o, t, d) = rows3(xs);
            let tn = R::from_f64(t as f64);
            vec![w0.then(|| {
                let mut dx = vec![R::zero(); x.len()];
                for oi in 0..o {
                    for ti in 0..t {
                        for j in 0..d {
                            dx[(oi * t + ti) * d + j] = g[oi * d + j] / tn;
                        }
                    }
                }
                dx
            })]
        }
        Op::Sigmoid => vec![w0.then(|| {
            x.iter()
                .zip(g)
                .map(|(&v, &gv)| {
                    let s = sigmoid(v);
                    gv * s * (R::one() - s)
                })
                .collect()
        })],
        Op::GatherTarget { ids } => {
            let v = xs[1];
            let shift = usize::from(mutant::on(Mutant::GatherTargetGrad));
            vec![w0.then(|| {
                let mut dx = vec![R::zero(); x.len()];
                for (t, &i) in ids.iter().enumerate() {
                    dx[t * v + (i as usize + shift) % v] += g[t];
                }
                dx
            })]
        }
        Op::LeanHead {
            targets,
            chunk,
            cap,
        } => {
            let (w, ws) = ins[1];
            let mut local = Vec::new();
            let z = scratch_or(scratch, &mut local, scratch_len(op, &[xs, ws]));
            let mut dh = w0.then(|| vec![R::zero(); x.len()]);
            let mut dw = w1.then(|| vec![R::zero(); w.len()]);
            lean_head_backward(
                x,
                xs,
                w,
                ws,
                targets,
                *chunk,
                *cap,
                g,
                None,
                dh.as_deref_mut(),
                dw.as_deref_mut(),
                z,
            );
            vec![dh, dw]
        }
        Op::LeanHeadSpecial {
            targets,
            chunk,
            cap,
            special_start,
        } => {
            let (w, ws) = ins[1];
            let (sp, sps) = ins[2];
            let w2 = want.get(2).copied().unwrap_or(false);
            let mut local = Vec::new();
            let z = scratch_or(scratch, &mut local, scratch_len(op, &[xs, ws]));
            let mut dh = w0.then(|| vec![R::zero(); x.len()]);
            let mut dw = w1.then(|| vec![R::zero(); w.len()]);
            let mut dsp = w2.then(|| vec![R::zero(); sp.len()]);
            lean_head_backward_special(
                x,
                xs,
                w,
                ws,
                targets,
                *chunk,
                *cap,
                Some(SpecialHeadSlice { start: *special_start, rows: sps[0], delta: sp }),
                g,
                None,
                dh.as_deref_mut(),
                dw.as_deref_mut(),
                dsp.as_deref_mut(),
                z,
            );
            vec![dh, dw, dsp]
        }
        Op::ClampSwiGlu { gate_max, up_lim, alpha } => {
            let (u, _) = ins[1];
            let (gmax, ulim, a) = (R::from_f64(*gate_max), R::from_f64(*up_lim), R::from_f64(*alpha));
            let dg = w0.then(|| {
                x.iter()
                    .zip(u)
                    .zip(g)
                    .map(|((&gv, &uv), &go)| {
                        if gv > gmax {
                            R::zero()
                        } else {
                            let uc = if uv < -ulim { -ulim } else if uv > ulim { ulim } else { uv };
                            let s = sigmoid(a * gv);
                            go * s * (R::one() + a * gv * (R::one() - s)) * (uc + R::one())
                        }
                    })
                    .collect()
            });
            let du = w1.then(|| {
                x.iter()
                    .zip(u)
                    .zip(g)
                    .map(|((&gv, &uv), &go)| {
                        if uv < -ulim || uv > ulim {
                            R::zero()
                        } else {
                            let gc = if gv > gmax { gmax } else { gv };
                            go * gc * sigmoid(a * gc)
                        }
                    })
                    .collect()
            });
            vec![dg, du]
        }
        Op::RopeTable => {
            let (cs, _) = ins[1];
            let dx = w0.then(|| rope_table(g, xs, cs, -1.0));
            let dcs = w1.then(|| rope_table_dcs(x, xs, g));
            vec![dx, dcs]
        }
        Op::GroupedMatmulMxfp4 { .. } | Op::GroupedMatmulIq2Xxs { .. } | Op::GroupedMatmulIq2S { .. } => {
            unreachable!("handled directly by CpuDevice with U8 blocks")
        }
    }
}

fn rope_table<R: Real>(x: &[R], xs: &[usize], cs: &[R], sign: f64) -> Vec<R> {
    let (t_len, h_len, d) = (xs[0], xs[1], xs[2]);
    let hd = d / 2;
    let sgn = R::from_f64(sign);
    let mut y = vec![R::zero(); x.len()];
    for t in 0..t_len {
        let cos = &cs[t * d..t * d + hd];
        let sin = &cs[t * d + hd..(t + 1) * d];
        for h in 0..h_len {
            let base = (t * h_len + h) * d;
            for j in 0..hd {
                let (x1, x2) = (x[base + j], x[base + hd + j]);
                let (c, s) = (cos[j], sin[j] * sgn);
                y[base + j] = x1 * c - x2 * s;
                y[base + hd + j] = x2 * c + x1 * s;
            }
        }
    }
    y
}

fn rope_table_dcs<R: Real>(x: &[R], xs: &[usize], g: &[R]) -> Vec<R> {
    let (t_len, h_len, d) = (xs[0], xs[1], xs[2]);
    let hd = d / 2;
    let mut dcs = vec![R::zero(); t_len * d];
    for t in 0..t_len {
        for h in 0..h_len {
            let base = (t * h_len + h) * d;
            for j in 0..hd {
                let (x1, x2) = (x[base + j], x[base + hd + j]);
                let (g1, g2) = (g[base + j], g[base + hd + j]);
                dcs[t * d + j] += g1 * x1 + g2 * x2;
                dcs[t * d + hd + j] += -g1 * x2 + g2 * x1;
            }
        }
    }
    dcs
}

/// Shared CPU reference for packed quantized grouped expert matmuls (`MXFP4`, `IQ2_XXS`, `IQ2_S`).
pub fn grouped_quant_fwd<R: Real>(
    x: &[R],
    blocks: &[u8],
    ids: &[u32],
    e: usize,
    n: usize,
    k: usize,
    block_elems: usize,
    block_bytes: usize,
    dequant: fn(&[u8], usize) -> std::result::Result<Vec<f32>, String>,
) -> std::result::Result<Vec<R>, String> {
    let exp_bytes = n * (k / block_elems) * block_bytes;
    if blocks.len() != e * exp_bytes {
        return Err(format!("grouped_quant_fwd: {} bytes for [{e}, {n}, {k}]", blocks.len()));
    }
    let mut cache: std::collections::HashMap<u32, Vec<f32>> = std::collections::HashMap::new();
    let mut y = vec![R::zero(); ids.len() * n];
    for (r, &eid) in ids.iter().enumerate() {
        let w = match cache.entry(eid) {
            std::collections::hash_map::Entry::Occupied(ent) => ent.into_mut(),
            std::collections::hash_map::Entry::Vacant(ent) => {
                let off = eid as usize * exp_bytes;
                let dq = dequant(&blocks[off..off + exp_bytes], n * k)?;
                ent.insert(dq)
            }
        };
        let xr = &x[r * k..(r + 1) * k];
        let yr = &mut y[r * n..(r + 1) * n];
        for j in 0..n {
            let mut acc = R::zero();
            let row = &w[j * k..(j + 1) * k];
            for p in 0..k {
                acc += xr[p] * R::from_f64(row[p] as f64);
            }
            yr[j] = acc;
        }
    }
    Ok(y)
}

pub fn grouped_quant_dx<R: Real>(
    g: &[R],
    blocks: &[u8],
    ids: &[u32],
    e: usize,
    n: usize,
    k: usize,
    block_elems: usize,
    block_bytes: usize,
    dequant: fn(&[u8], usize) -> std::result::Result<Vec<f32>, String>,
) -> std::result::Result<Vec<R>, String> {
    let exp_bytes = n * (k / block_elems) * block_bytes;
    if blocks.len() != e * exp_bytes {
        return Err(format!("grouped_quant_dx: {} bytes for [{e}, {n}, {k}]", blocks.len()));
    }
    let mut cache: std::collections::HashMap<u32, Vec<f32>> = std::collections::HashMap::new();
    let mut dx = vec![R::zero(); ids.len() * k];
    for (r, &eid) in ids.iter().enumerate() {
        let w = match cache.entry(eid) {
            std::collections::hash_map::Entry::Occupied(ent) => ent.into_mut(),
            std::collections::hash_map::Entry::Vacant(ent) => {
                let off = eid as usize * exp_bytes;
                let dq = dequant(&blocks[off..off + exp_bytes], n * k)?;
                ent.insert(dq)
            }
        };
        let gr = &g[r * n..(r + 1) * n];
        let dxr = &mut dx[r * k..(r + 1) * k];
        for j in 0..n {
            let gj = gr[j];
            let row = &w[j * k..(j + 1) * k];
            for p in 0..k {
                dxr[p] += gj * R::from_f64(row[p] as f64);
            }
        }
    }
    Ok(dx)
}

fn dequant_mxfp4_str(raw: &[u8], n: usize) -> std::result::Result<Vec<f32>, String> {
    crate::inkling2::dequant::mxfp4(raw, n).map_err(|e| e.to_string())
}

/// CPU reference for `Op::GroupedMatmulMxfp4` forward: `y[r] = x[r] . W_{ids[r]}^T` from raw reference MXFP4 blocks `[E, N, K]`.
pub fn grouped_mxfp4_fwd<R: Real>(x: &[R], blocks: &[u8], ids: &[u32], e: usize, n: usize, k: usize) -> std::result::Result<Vec<R>, String> {
    grouped_quant_fwd(x, blocks, ids, e, n, k, 32, crate::inkling2::dequant::MXFP4_BLOCK_BYTES, dequant_mxfp4_str)
}

/// CPU reference for `Op::GroupedMatmulMxfp4` backward `dX`: `dx[r] = g[r] . W_{ids[r]}` from raw reference MXFP4 blocks `[E, N, K]`.
pub fn grouped_mxfp4_dx<R: Real>(g: &[R], blocks: &[u8], ids: &[u32], e: usize, n: usize, k: usize) -> std::result::Result<Vec<R>, String> {
    grouped_quant_dx(g, blocks, ids, e, n, k, 32, crate::inkling2::dequant::MXFP4_BLOCK_BYTES, dequant_mxfp4_str)
}

pub fn grouped_iq2_xxs_fwd<R: Real>(x: &[R], blocks: &[u8], ids: &[u32], e: usize, n: usize, k: usize) -> std::result::Result<Vec<R>, String> {
    grouped_quant_fwd(x, blocks, ids, e, n, k, crate::inkling2::iq2::IQ2_XXS_BLOCK_ELEMS, crate::inkling2::iq2::IQ2_XXS_BLOCK_BYTES, crate::inkling2::iq2::dequant_iq2_xxs)
}

pub fn grouped_iq2_xxs_dx<R: Real>(g: &[R], blocks: &[u8], ids: &[u32], e: usize, n: usize, k: usize) -> std::result::Result<Vec<R>, String> {
    grouped_quant_dx(g, blocks, ids, e, n, k, crate::inkling2::iq2::IQ2_XXS_BLOCK_ELEMS, crate::inkling2::iq2::IQ2_XXS_BLOCK_BYTES, crate::inkling2::iq2::dequant_iq2_xxs)
}

pub fn grouped_iq2_s_fwd<R: Real>(x: &[R], blocks: &[u8], ids: &[u32], e: usize, n: usize, k: usize) -> std::result::Result<Vec<R>, String> {
    grouped_quant_fwd(x, blocks, ids, e, n, k, crate::inkling2::iq2::IQ2_S_BLOCK_ELEMS, crate::inkling2::iq2::IQ2_S_BLOCK_BYTES, crate::inkling2::iq2::dequant_iq2_s)
}

pub fn grouped_iq2_s_dx<R: Real>(g: &[R], blocks: &[u8], ids: &[u32], e: usize, n: usize, k: usize) -> std::result::Result<Vec<R>, String> {
    grouped_quant_dx(g, blocks, ids, e, n, k, crate::inkling2::iq2::IQ2_S_BLOCK_ELEMS, crate::inkling2::iq2::IQ2_S_BLOCK_BYTES, crate::inkling2::iq2::dequant_iq2_s)
}
