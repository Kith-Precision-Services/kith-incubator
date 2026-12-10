//! Its attention on the CPU, f32: the reference every Vulkan kernel is read against.
//!
//! ```text
//! out = softmax([q k^T * s + bias + mask , sink])[:, :-1] @ v          (the Python reference)
//! ```
//!
//! bias(h, i, j) = table[h, i, i - j] when 0 <= i - j < extent, else 0: its relative bias as per-distance logits learned
//! from its hidden states (`rel_table_forward`). A key is allowed when 0 <= i - j (full) and i - j < window (sliding).
//! The sink is one more logit per (head, query) whose value is zero: it takes its share of the softmax and adds nothing.
//!
//! Layouts (row-major): q, out [H, T, D] · k, v [KVH, T, D] (query head h reads KV head h / (H / KVH)) · table [H, T, E]
//! · sinks [H, T]. `blocked_forward` / `blocked_backward` run one block of query rows at a time against that block's
//! keys only (a sliding layer's window, a full layer's causal prefix) and the backward recomputes each block; nothing
//! T x T is ever live. `eager_*` builds the whole T x T and is the reference only.

/// One attention call's shape.
#[derive(Clone, Copy, Debug)]
pub struct Shape {
    pub h: usize,
    pub kvh: usize,
    pub d: usize,
    pub t: usize,
    pub extent: usize,
    pub window: Option<usize>,
    pub scale: f32,
}

impl Shape {
    /// a sliding window holds at least one key: Some(0) is refused by name. On the CPU it would mask every key (the
    /// sink alone left), and on the device a window of 0 is how the shaders say "no window", so the two would read one
    /// shape as two different layers.
    pub fn check_window(&self) -> Result<(), WindowZero> {
        if self.window == Some(0) {
            return Err(WindowZero);
        }
        Ok(())
    }
    pub fn group(&self) -> usize {
        assert!(self.kvh > 0 && self.h.is_multiple_of(self.kvh), "query heads must be a multiple of KV heads");
        self.h / self.kvh
    }
    /// the keys a block of query rows [q0, q1) can see: [k0, q1)
    pub fn key_range(&self, q0: usize, q1: usize) -> (usize, usize) {
        let k0 = match self.window {
            None => 0,
            Some(w) => (q0 + 1).saturating_sub(w),
        };
        (k0, q1)
    }
    pub fn allowed(&self, i: usize, j: usize) -> bool {
        j <= i && self.window.is_none_or(|w| i - j < w)
    }
}

/// The inputs of one call (see the module's layouts).
#[derive(Clone, Copy)]
pub struct Inputs<'a> {
    pub q: &'a [f32],
    pub k: &'a [f32],
    pub v: &'a [f32],
    pub table: &'a [f32],
    pub sinks: &'a [f32],
}

/// Every gradient of one call.
#[derive(Clone, Debug, Default)]
pub struct Grads {
    pub dq: Vec<f32>,
    pub dk: Vec<f32>,
    pub dv: Vec<f32>,
    pub dtable: Vec<f32>,
    pub dsinks: Vec<f32>,
}

impl Grads {
    fn zeros(s: &Shape) -> Self {
        Grads {
            dq: vec![0.0; s.h * s.t * s.d],
            dk: vec![0.0; s.kvh * s.t * s.d],
            dv: vec![0.0; s.kvh * s.t * s.d],
            dtable: vec![0.0; s.h * s.t * s.extent],
            dsinks: vec![0.0; s.h * s.t],
        }
    }
}

/// the inputs' lengths against the shape; every public call reads the window first, by name (Shape::check_window)
fn check(s: &Shape, x: &Inputs) {
    assert_eq!(x.q.len(), s.h * s.t * s.d, "q");
    assert_eq!(x.k.len(), s.kvh * s.t * s.d, "k");
    assert_eq!(x.v.len(), s.kvh * s.t * s.d, "v");
    assert_eq!(x.table.len(), s.h * s.t * s.extent, "table");
    assert_eq!(x.sinks.len(), s.h * s.t, "sinks");
    let _ = s.group();
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// The scores of query row i (head h) against keys [k0, k1), with the sink last; masked keys are None.
fn row_scores(s: &Shape, x: &Inputs, h: usize, i: usize, k0: usize, k1: usize, buf: &mut Vec<Option<f32>>) {
    let g = h / s.group();
    let q = &x.q[(h * s.t + i) * s.d..][..s.d];
    buf.clear();
    for j in k0..k1 {
        if !s.allowed(i, j) {
            buf.push(None);
            continue;
        }
        let kj = &x.k[(g * s.t + j) * s.d..][..s.d];
        let dist = i - j;
        let bias = if dist < s.extent { x.table[(h * s.t + i) * s.extent + dist] } else { 0.0 };
        buf.push(Some(dot(q, kj) * s.scale + bias));
    }
}

/// softmax over the allowed scores and the sink: fills p over [k0, k1); returns (p_sink, log-sum-exp)
fn row_probs(scores: &[Option<f32>], sink: f32, p: &mut Vec<f32>) -> (f32, f32) {
    let m = scores.iter().flatten().fold(sink, |m, &x| m.max(x));
    p.clear();
    let mut z = (sink - m).exp();
    for sc in scores {
        let e = sc.map_or(0.0, |x| (x - m).exp());
        z += e;
        p.push(e);
    }
    for e in p.iter_mut() {
        *e /= z;
    }
    ((sink - m).exp() / z, m + z.ln())
}

/// ln(l + e^r), stably on either side of the row's largest key (r = sink - that key's score, l the keys' sum relative to
/// it); floor.glsl's ln_join, the same form.
pub fn ln_join(l: f32, r: f32) -> f32 {
    if r > 0.0 {
        r + (l * (-r).exp()).ln_1p()
    } else {
        (l + r.exp()).ln()
    }
}

/// Its sink joins a row once: out = acc / (l + e^r), acc an element of the keys' sum and l their weight, both relative to
/// the row's largest key, r = sink - that key's score. With the sink above its keys (r > 0) the scale e^-r is taken as
/// e^(-r/2) twice around acc, so nothing on the way is a subnormal: e^-r alone is one past a gap of 87.34 (f32's
/// smallest normal is e^-87.34) and a device that flushes would write 0 where the true value is normal. (acc w) w is
/// normal whenever the true result is (acc w = out z e^(r/2) >= out), and w = e^(-r/2) is normal through a gap of 174,
/// past every row the sink gate passes (|acc| <= f32::MAX = e^88.72 and the floor -80.43 hold r under 169.2).
/// floor.glsl's sink_join is the same form, its second w applied as mantissa times ldexp of its exponent so a compiler
/// that reassociates (Metal's fast math) cannot fold w w = e^-r back in (it did: rows at a gap of 87.5 read 0).
pub fn sink_join(acc: f32, l: f32, r: f32) -> f32 {
    if r > 0.0 {
        let w = (-0.5 * r).exp();
        (acc * w) * w / (1.0 + (l * w) * w)
    } else {
        acc / (l + r.exp())
    }
}

/// Our kernel's tile over its keys (attn_common.glsl WG): attn_fwd.comp walks a row's keys in tiles of this many, the
/// running max moving tile by tile. A test holds the two equal.
pub const KERNEL_TILE: usize = 64;

/// One row's f32 sum in our kernel's order (attn_fwd.comp): its keys in tiles of KERNEL_TILE from the row's first key,
/// each tile's terms relative to the running largest score m, the sum rescaled by e^(m - m') as m moves. Fills acc (the
/// unnormalised output, [D]) and returns (m, l). The CPU forward and the sink gate read a row through this one walk, so
/// an f32 sum that overflows on the device (+3e38 + 3e38 is inf, and - 3e38 leaves it inf) overflows here the same.
fn row_sum(s: &Shape, x: &Inputs, h: usize, i: usize, sc: &mut Vec<Option<f32>>, acc: &mut [f32]) -> (f32, f32) {
    let g = h / s.group();
    let (j0, j1) = s.key_range(i, i + 1);
    row_scores(s, x, h, i, j0, j1, sc);
    acc.iter_mut().for_each(|a| *a = 0.0);
    let (mut m, mut l) = (f32::NEG_INFINITY, 0.0f32);
    for t0 in (j0..j1).step_by(KERNEL_TILE) {
        let tile = &sc[t0 - j0..(t0 + KERNEL_TILE).min(j1) - j0];
        let mt = tile.iter().flatten().fold(m, |a, &b| a.max(b));
        let alpha = if t0 == j0 { 0.0 } else { (m - mt).exp() };
        l *= alpha;
        acc.iter_mut().for_each(|a| *a *= alpha);
        for (jj, sj) in tile.iter().enumerate() {
            let Some(sj) = sj else { continue };
            let pj = (sj - mt).exp();
            l += pj;
            let vj = &x.v[(g * s.t + t0 + jj) * s.d..][..s.d];
            acc.iter_mut().zip(vj).for_each(|(a, v)| *a += pj * v);
        }
        m = mt;
    }
    (m, l)
}

/// Rows [q0, q1) of its attention, each against its own keys (the shape's mask): writes out and lse, and pushes onto
/// `overflow` every row ([H, T] index) whose f32 sum or output is not finite (SinkOverflow's rows).
fn rows_forward(s: &Shape, x: &Inputs, q0: usize, q1: usize, out: &mut [f32], lse: &mut [f32], overflow: &mut Vec<usize>) {
    // as the kernels sum (row_sum): relative to the row's largest key, the sink joined once at the write (sink_join), so
    // no term is ever taken relative to a sink far above its keys and nothing on the way is a subnormal
    let mut sc = Vec::new();
    let mut acc = vec![0.0f32; s.d];
    for h in 0..s.h {
        for i in q0..q1 {
            let (mk, l) = row_sum(s, x, h, i, &mut sc, &mut acc);
            let r = x.sinks[h * s.t + i] - mk;
            lse[h * s.t + i] = mk + ln_join(l, r);
            let o = &mut out[(h * s.t + i) * s.d..][..s.d];
            for (ov, a) in o.iter_mut().zip(&acc) {
                *ov = sink_join(*a, l, r);
            }
            if !l.is_finite() || acc.iter().chain(o.iter()).any(|v| !v.is_finite()) {
                overflow.push(h * s.t + i);
            }
        }
    }
}

/// One block's backward, recomputed from its inputs: adds into every gradient (dk, dv accumulate across blocks).
fn block_backward(s: &Shape, x: &Inputs, dout: &[f32], q0: usize, q1: usize, gr: &mut Grads) {
    let (k0, k1) = s.key_range(q0, q1);
    block_backward_range(s, x, dout, q0, q1, k0, k1, gr);
}

/// Its eager attention, the whole T x T at once (the reference; never the training path). A window of 0 is an Err.
pub fn eager_forward(s: &Shape, x: &Inputs) -> Result<Vec<f32>, WindowZero> {
    s.check_window()?;
    check(s, x);
    let mut out = vec![0.0; s.h * s.t * s.d];
    let mut lse = vec![0.0; s.h * s.t];
    rows_forward(s, x, 0, s.t, &mut out, &mut lse, &mut Vec::new());
    Ok(out)
}

/// Its eager attention's backward, the whole T x T (the reference). A window of 0 is an Err.
pub fn eager_backward(s: &Shape, x: &Inputs, dout: &[f32]) -> Result<Grads, WindowZero> {
    s.check_window()?;
    check(s, x);
    let mut gr = Grads::zeros(s);
    block_backward_range(s, x, dout, 0, s.t, 0, s.t, &mut gr);
    Ok(gr)
}

/// block_backward against an explicit key range (the eager reference reads [0, T))
#[allow(clippy::too_many_arguments)] // a block's rows and keys, each named
fn block_backward_range(s: &Shape, x: &Inputs, dout: &[f32], q0: usize, q1: usize, k0: usize, k1: usize, gr: &mut Grads) {
    let (mut sc, mut p) = (Vec::new(), Vec::new());
    let mut dp = Vec::new();
    for h in 0..s.h {
        let g = h / s.group();
        for i in q0..q1 {
            row_scores(s, x, h, i, k0, k1, &mut sc);
            let psink = row_probs(&sc, x.sinks[h * s.t + i], &mut p).0;
            let doi = &dout[(h * s.t + i) * s.d..][..s.d];
            dp.clear();
            let mut delta = 0.0f32;
            for (jj, pj) in p.iter().enumerate() {
                let vj = &x.v[(g * s.t + k0 + jj) * s.d..][..s.d];
                let d = if *pj == 0.0 { 0.0 } else { dot(doi, vj) };
                delta += pj * d;
                dp.push(d);
            }
            gr.dsinks[h * s.t + i] += -psink * delta;
            let qi = &x.q[(h * s.t + i) * s.d..][..s.d];
            for (jj, pj) in p.iter().enumerate() {
                if *pj == 0.0 {
                    continue;
                }
                let j = k0 + jj;
                let ds = pj * (dp[jj] - delta);
                if i - j < s.extent {
                    gr.dtable[(h * s.t + i) * s.extent + (i - j)] += ds;
                }
                let kj = &x.k[(g * s.t + j) * s.d..][..s.d];
                for (a, b) in gr.dq[(h * s.t + i) * s.d..][..s.d].iter_mut().zip(kj) {
                    *a += ds * s.scale * b;
                }
                for (a, b) in gr.dk[(g * s.t + j) * s.d..][..s.d].iter_mut().zip(qi) {
                    *a += ds * s.scale * b;
                }
                for (a, b) in gr.dv[(g * s.t + j) * s.d..][..s.d].iter_mut().zip(doi) {
                    *a += pj * b;
                }
            }
        }
    }
}

/// A sliding window of 0 keys, refused: its windows hold at least one key (the model's is 1024); the device reads 0 as "no window".
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WindowZero;

impl std::fmt::Display for WindowZero {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        write!(f, "window 0 refused: a sliding layer's window holds at least one key (the model's is 1024); 0 is how the shaders say no window")
    }
}

impl std::error::Error for WindowZero {}

/// Why a CPU blocked call refused its shape, each by name.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ShapeRefused {
    QBlock(QBlockZero),
    Window(WindowZero),
    /// gated_forward: rows under the sink gate's floor
    Sink(SinkSubnormal),
    /// gated_forward: rows whose f32 sum or output is not finite
    Overflow(SinkOverflow),
}

impl From<SinkOverflow> for ShapeRefused {
    fn from(e: SinkOverflow) -> ShapeRefused {
        ShapeRefused::Overflow(e)
    }
}

impl From<SinkSubnormal> for ShapeRefused {
    fn from(e: SinkSubnormal) -> ShapeRefused {
        ShapeRefused::Sink(e)
    }
}

impl From<QBlockZero> for ShapeRefused {
    fn from(e: QBlockZero) -> ShapeRefused {
        ShapeRefused::QBlock(e)
    }
}

impl From<WindowZero> for ShapeRefused {
    fn from(e: WindowZero) -> ShapeRefused {
        ShapeRefused::Window(e)
    }
}

impl std::fmt::Display for ShapeRefused {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        match self {
            ShapeRefused::QBlock(e) => write!(f, "{e}"),
            ShapeRefused::Window(e) => write!(f, "{e}"),
            ShapeRefused::Sink(e) => write!(f, "{e}"),
            ShapeRefused::Overflow(e) => write!(f, "{e}"),
        }
    }
}

impl std::error::Error for ShapeRefused {}

/// A query block of 0 rows, refused: a block holds at least one row (MINI_ATTN_QBLOCK is 1024 by default).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct QBlockZero;

impl std::fmt::Display for QBlockZero {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        write!(f, "qblock 0 refused: a query block holds at least one row (the model's is 1024, MINI_ATTN_QBLOCK)")
    }
}

impl std::error::Error for QBlockZero {}

/// Its query blocks over [0, t): [q0, q1) of at most `qblock` rows each, the CPU's and the device's one split.
pub fn query_blocks(t: usize, qblock: usize) -> Result<Vec<(usize, usize)>, QBlockZero> {
    if qblock == 0 {
        return Err(QBlockZero);
    }
    Ok((0..t).step_by(qblock).map(|q0| (q0, (q0 + qblock).min(t))).collect())
}

/// Its attention in query blocks of `qblock` rows (MINI_ATTN_QBLOCK, 1024 by default): (out, lse [H, T]).
/// Ungated: a row whose f32 sum left the range is written as the kernel writes it (inf or NaN); gated_forward refuses it.
pub fn blocked_forward(s: &Shape, x: &Inputs, qblock: usize) -> Result<(Vec<f32>, Vec<f32>), ShapeRefused> {
    blocked_rows(s, x, qblock).map(|(out, lse, _)| (out, lse))
}

/// blocked_forward, with the rows ([H, T] indices) whose f32 sum or output is not finite
type BlockedRows = (Vec<f32>, Vec<f32>, Vec<usize>);
fn blocked_rows(s: &Shape, x: &Inputs, qblock: usize) -> Result<BlockedRows, ShapeRefused> {
    s.check_window()?;
    check(s, x);
    let blocks = query_blocks(s.t, qblock)?;
    let mut out = vec![0.0; s.h * s.t * s.d];
    let mut lse = vec![0.0; s.h * s.t];
    let mut overflow = Vec::new();
    for (q0, q1) in blocks {
        rows_forward(s, x, q0, q1, &mut out, &mut lse, &mut overflow);
    }
    overflow.sort_unstable();
    Ok((out, lse, overflow))
}

/// The backward in query blocks, each block recomputed from its inputs (nothing kept from the forward but the output).
pub fn blocked_backward(s: &Shape, x: &Inputs, dout: &[f32], qblock: usize) -> Result<Grads, ShapeRefused> {
    s.check_window()?;
    check(s, x);
    assert_eq!(dout.len(), s.h * s.t * s.d);
    let blocks = query_blocks(s.t, qblock)?;
    let mut gr = Grads::zeros(s);
    for (q0, q1) in blocks {
        block_backward(s, x, dout, q0, q1, &mut gr);
    }
    Ok(gr)
}

/// A decode row: query i against keys [0, i] only, as a cached forward reads it: [H, D]. A window of 0 is an Err.
pub fn decode_row(s: &Shape, x: &Inputs, i: usize) -> Result<Vec<f32>, WindowZero> {
    s.check_window()?;
    check(s, x);
    let mut out = vec![0.0; s.h * s.t * s.d];
    let mut lse = vec![0.0; s.h * s.t];
    rows_forward(s, x, i, i + 1, &mut out, &mut lse, &mut Vec::new());
    Ok((0..s.h).flat_map(|h| out[(h * s.t + i) * s.d..][..s.d].to_vec()).collect())
}

// ---- the sink gate: a row the device would flush, or whose f32 sum overflowed, refused by name -----------------------

/// The share of the 5e-3 bar a row's flush may take: every kernel that writes its output (ours, and reference split join)
/// accumulates relative to the row's largest key and writes each element once, in f32, so an element the device flushes
/// errs by at most f32's smallest normal. A row read at its own scale R keeps that under SINK_FLUSH_SHARE * R while
/// R >= f32::MIN_POSITIVE / SINK_FLUSH_SHARE; reference f16 reads take at most 3.6e-3 at its mask bound, so the two stay
/// inside 5e-3.
pub const SINK_FLUSH_SHARE: f32 = 1e-3;

/// ln(f32::MIN_POSITIVE / SINK_FLUSH_SHARE) = -87.33654 + 6.90776: the least log-magnitude a row's output may hold on the
/// device. floor.glsl carries the same number for the kernels (a test holds the two equal and to this formula).
pub const SINK_LN_FLOOR: f32 = -80.428_79;

/// ln(f32::MAX) = 88.72284: the most log-magnitude a row's f32 sum may hold (floor.glsl carries the same number).
pub const SINK_LN_CEIL: f32 = 88.722_84;

/// A row under the floor (SinkSubnormal): its output's log-magnitude ln R (R = max over d of |out_d|, read in log space
/// so nothing flushes on the way) under SINK_LN_FLOOR. A row whose output is exactly zero (ln R = -inf: every value it
/// reads is 0) is held by both sides and passes. Under the continuous model (exact exp and ln, each element rounded once)
/// the gate is conservative: it refuses every row a flush could move past SINK_FLUSH_SHARE of its own scale, and some a
/// device that keeps subnormals would hold.
pub fn sink_under_floor(ln_mag: f32) -> bool {
    ln_mag != f32::NEG_INFINITY && ln_mag < SINK_LN_FLOOR
}

/// A row past the ceiling (SinkOverflow): its f32 sum, read in kernel order (row_sum), is not finite, so ln R is +inf or
/// not a number (its output is a convex mix of its values, so only the unnormalised sum can leave the range upward).
pub fn sink_overflows(ln_mag: f32) -> bool {
    ln_mag.is_nan() || ln_mag > SINK_LN_CEIL
}

/// The gate on one row, either side of f32's range: a row whose output is not finite (an overflow on the way) or is
/// subnormal (under the floor) is refused. That is the whole claim: the refusal covers the non-finite and subnormal
/// paths only. OWED: a finite cancellation that loses a small term to a large one (+3e37, 1, -3e37 sums to 0.0 in f32
/// where the true row is 0.25) stays finite and passes; the ignored test sink_finite_cancellation_owed reads the tear.
pub fn sink_refuses(ln_mag: f32) -> bool {
    sink_under_floor(ln_mag) || sink_overflows(ln_mag)
}

/// Each row's output log-magnitude ln R, [H, T]. The floor side in f64 and in log space: R = max_d |sum_j e^(s_j - mk)
/// v_jd| / (sum_j e^(s_j - mk) + e^(sink - mk)), mk the row's largest key score, so the gap (sink - mk) and its values'
/// size enter it together, as they enter its output. The ceiling side from the f32 sum in our kernel's order (row_sum),
/// the very sum the CPU forward and the device write: a row whose f32 sum is not finite is +inf here, so a sum that
/// cancels back into range in f64 (+3e38 + 3e38 - 3e38) is refused as the device's is, never passed for its true value.
pub fn row_ln_magnitude(s: &Shape, x: &Inputs) -> Result<Vec<f32>, WindowZero> {
    s.check_window()?;
    check(s, x);
    let mut sc = Vec::new();
    let mut acc32 = vec![0.0f32; s.d];
    let mut out = vec![0.0f32; s.h * s.t];
    for h in 0..s.h {
        let g = h / s.group();
        for i in 0..s.t {
            let (_, l32) = row_sum(s, x, h, i, &mut sc, &mut acc32);
            if !l32.is_finite() || acc32.iter().any(|a| !a.is_finite()) {
                out[h * s.t + i] = if acc32.iter().chain([&l32]).any(|a| a.is_nan()) { f32::NAN } else { f32::INFINITY };
                continue;
            }
            // row_sum left the row's scores in sc, keys [k0, i]
            let k0 = s.key_range(i, i + 1).0;
            let mk = sc.iter().flatten().fold(f64::NEG_INFINITY, |m, &v| m.max(v as f64));
            let mut acc = vec![0.0f64; s.d];
            let mut lk = 0.0f64;
            for (jj, sj) in sc.iter().enumerate() {
                let Some(sj) = sj else { continue };
                let w = (*sj as f64 - mk).exp();
                lk += w;
                let vj = &x.v[(g * s.t + k0 + jj) * s.d..][..s.d];
                acc.iter_mut().zip(vj).for_each(|(a, v)| *a += w * *v as f64);
            }
            let amax = acc.iter().fold(0.0f64, |m, a| m.max(a.abs()));
            let r = x.sinks[h * s.t + i] as f64 - mk;
            // ln(lk + e^r), stably on either side of the largest key
            let lnz = if r > 0.0 { r + (lk * (-r).exp()).ln_1p() } else { (lk + r.exp()).ln() };
            out[h * s.t + i] = (amax.ln() - lnz) as f32;
        }
    }
    Ok(out)
}

/// The rows ([H, T] indices) under the floor: their output sits under SINK_LN_FLOOR, so a device that flushes
/// subnormals writes zero (or a value off by more than the gate's share) where the CPU holds it.
pub fn sink_subnormal_rows(s: &Shape, x: &Inputs) -> Result<Vec<usize>, WindowZero> {
    rows_where(s, x, sink_under_floor)
}

/// The rows ([H, T] indices) whose f32 sum, in kernel order, is not finite: the device writes inf or NaN there.
pub fn sink_overflow_rows(s: &Shape, x: &Inputs) -> Result<Vec<usize>, WindowZero> {
    rows_where(s, x, sink_overflows)
}

fn rows_where(s: &Shape, x: &Inputs, refused: fn(f32) -> bool) -> Result<Vec<usize>, WindowZero> {
    Ok(row_ln_magnitude(s, x)?.iter().enumerate().filter(|(_, &l)| refused(l)).map(|(r, _)| r).collect())
}

/// blocked_forward behind the sink gate, the CPU's side of what both device forwards do, never Ok carrying a row whose
/// output is not finite or is subnormal (the non-finite and subnormal paths; the finite cancellation is OWED, see
/// sink_refuses): a row whose f32 sum or output is not finite (read from the forward's own f32
/// sums, in kernel order) is Err(ShapeRefused::Overflow) by name, SinkOverflow first; then a row under the floor
/// (sink_subnormal_rows) is Err(ShapeRefused::Sink), SinkSubnormal. The device reads the two in the same order.
pub fn gated_forward(s: &Shape, x: &Inputs, qblock: usize) -> Result<(Vec<f32>, Vec<f32>), ShapeRefused> {
    let (out, lse, overflow) = blocked_rows(s, x, qblock)?;
    if !overflow.is_empty() {
        return Err(SinkOverflow { rows: overflow.len() as u32 }.into());
    }
    match sink_subnormal_rows(s, x)?.len() {
        0 => Ok((out, lse)),
        rows => Err(SinkSubnormal { rows: rows as u32 }.into()),
    }
}

/// `rows` (head, query) rows whose output falls under SINK_LN_FLOOR: refused by name, the output then unread.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SinkSubnormal {
    pub rows: u32,
}

impl std::fmt::Display for SinkSubnormal {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        write!(
            f,
            "its attention refused (SinkSubnormal): {} rows have an output under e^{SINK_LN_FLOOR} (f32's smallest normal \
             over the flush share {SINK_FLUSH_SHARE}): its sink sits so far above its keys, for the size of its values, \
             that the device would flush what the CPU holds (its weight manifest's sinks reach 106)",
            self.rows
        )
    }
}

impl std::error::Error for SinkSubnormal {}

/// `rows` (head, query) rows whose f32 sum, in kernel order, left f32's range (inf, or NaN from inf - inf), or whose
/// output is not finite: refused by name, the output then unread. Its output is a convex mix of its values, so its true
/// value may be finite (+3e38, +3e38, -3e38 is 1e38 over three keys) while every f32 side that sums in this order holds inf.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SinkOverflow {
    pub rows: u32,
}

impl std::fmt::Display for SinkOverflow {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        write!(
            f,
            "its attention refused (SinkOverflow): {} rows have an f32 sum past e^{SINK_LN_CEIL} (f32's largest) in kernel \
             order, or an output that is not finite: its values' sum overflowed on its way, and the row would be written \
             inf or NaN",
            self.rows
        )
    }
}

impl std::error::Error for SinkOverflow {}

// ---- its relative bias, learned from its hidden states ----------------------------------------------------------------

/// Its norm on the relative states, between its linear and its proj (modeling_inkling2_loop Inkling2LoopScaledL2Clip on a
/// sliding layer, Inkling2LoopLogScaledL2Clip on a global one): y = r * scale (per head, per channel); each head's y
/// scaled down to an L2 norm of `threshold` when longer, y * min(1, threshold / (|y| + 1e-6)); then, on a global layer,
/// times tau(pos) = 1 + alpha ln(max((pos + 1) / floor, 1)) (it::tau), positions 0..T.
#[derive(Clone, Copy, Debug)]
pub struct RelNorm<'a> {
    /// [heads, d_rel], its learned scale (rel_l2_clip.scale)
    pub scale: &'a [f32],
    /// its rel_l2_clip_threshold (8.0)
    pub threshold: f32,
    /// Some((alpha, floor)) on a global layer: its log scaling
    pub log_scaling: Option<(f32, f32)>,
}

/// Its L2 clip's epsilon (Inkling2LoopL2Clip: threshold / (norm + 1e-6)).
pub const CLIP_EPS: f32 = 1e-6;

impl RelNorm<'_> {
    fn tau(&self, pos: usize) -> f32 {
        self.log_scaling.map_or(1.0, |(alpha, floor)| 1.0 + alpha * (((pos + 1) as f32) / floor).max(1.0).ln())
    }
}

/// Every gradient of the relative bias chain.
#[derive(Clone, Debug, Default)]
pub struct RelGrads {
    pub dh: Vec<f32>,
    pub dwr: Vec<f32>,
    pub dproj: Vec<f32>,
    pub dscale: Vec<f32>,
}

/// its normed relative states [T, H * d_rel] from the raw r = h Wr^T
fn rel_norm_forward(r: &[f32], norm: &RelNorm, t: usize, heads: usize, d_rel: usize) -> Vec<f32> {
    let mut out = vec![0.0; t * heads * d_rel];
    for ti in 0..t {
        let tau = norm.tau(ti);
        for hh in 0..heads {
            let o = (ti * heads + hh) * d_rel;
            let s = &norm.scale[hh * d_rel..][..d_rel];
            let y: Vec<f32> = (0..d_rel).map(|d| r[o + d] * s[d]).collect();
            let n = y.iter().map(|v| v * v).sum::<f32>().sqrt();
            let c = (norm.threshold / (n + CLIP_EPS)).min(1.0);
            for d in 0..d_rel {
                out[o + d] = y[d] * c * tau;
            }
        }
    }
    out
}

/// The chain: r = h Wr^T viewed [T, H, d_rel]; z = norm(r) (RelNorm); table[h, t, e] = z[t, h, :] . proj[:, e].
/// h [T, hidden] · wr [H * d_rel, hidden] · proj [d_rel, E] -> table [H, T, E].
#[allow(clippy::too_many_arguments)]
pub fn rel_table_forward(h: &[f32], wr: &[f32], proj: &[f32], norm: &RelNorm, t: usize, hidden: usize, heads: usize, d_rel: usize, e: usize) -> Vec<f32> {
    assert_eq!(norm.scale.len(), heads * d_rel, "its norm's scale is [heads, d_rel]");
    let r = matmul_bt(h, wr, t, hidden, heads * d_rel);
    let z = rel_norm_forward(&r, norm, t, heads, d_rel);
    let mut table = vec![0.0; heads * t * e];
    for ti in 0..t {
        for hh in 0..heads {
            let zz = &z[ti * heads * d_rel + hh * d_rel..][..d_rel];
            for ei in 0..e {
                let mut acc = 0.0f32;
                for d in 0..d_rel {
                    acc += zz[d] * proj[d * e + ei];
                }
                table[(hh * t + ti) * e + ei] = acc;
            }
        }
    }
    table
}

/// The chain's backward from dtable: dh, dwr, dproj and its norm's dscale. Its clip passes its gradient through the
/// clip factor wherever threshold / (|y| + eps) <= 1 (torch's clamp, inclusive at its bound).
#[allow(clippy::too_many_arguments)]
pub fn rel_table_backward(h: &[f32], wr: &[f32], proj: &[f32], norm: &RelNorm, dtable: &[f32], t: usize, hidden: usize, heads: usize, d_rel: usize, e: usize) -> RelGrads {
    let n = heads * d_rel;
    let r = matmul_bt(h, wr, t, hidden, n);
    let z = rel_norm_forward(&r, norm, t, heads, d_rel);
    let mut dz = vec![0.0; t * n];
    let mut dproj = vec![0.0; d_rel * e];
    for ti in 0..t {
        for hh in 0..heads {
            for ei in 0..e {
                let g = dtable[(hh * t + ti) * e + ei];
                for d in 0..d_rel {
                    dz[ti * n + hh * d_rel + d] += g * proj[d * e + ei];
                    dproj[d * e + ei] += g * z[ti * n + hh * d_rel + d];
                }
            }
        }
    }
    // back through its norm: dz -> dr, dscale
    let mut dr = vec![0.0; t * n];
    let mut dscale = vec![0.0; n];
    for ti in 0..t {
        let tau = norm.tau(ti);
        for hh in 0..heads {
            let o = ti * n + hh * d_rel;
            let s = &norm.scale[hh * d_rel..][..d_rel];
            let y: Vec<f32> = (0..d_rel).map(|d| r[o + d] * s[d]).collect();
            let ny = y.iter().map(|v| v * v).sum::<f32>().sqrt();
            let ratio = norm.threshold / (ny + CLIP_EPS);
            let dc: Vec<f32> = (0..d_rel).map(|d| dz[o + d] * tau).collect(); // into the clip's output
            let dy: Vec<f32> = if ratio <= 1.0 {
                // c = threshold / (|y| + eps): dy = c dc - threshold (dc . y) / ((|y| + eps)^2 |y|) y
                let dot: f32 = dc.iter().zip(&y).map(|(a, b)| a * b).sum();
                let k = norm.threshold * dot / ((ny + CLIP_EPS) * (ny + CLIP_EPS) * ny);
                (0..d_rel).map(|d| ratio * dc[d] - k * y[d]).collect()
            } else {
                dc
            };
            for d in 0..d_rel {
                dr[o + d] = dy[d] * s[d];
                dscale[hh * d_rel + d] += dy[d] * r[o + d];
            }
        }
    }
    let mut dh = vec![0.0; t * hidden];
    let mut dwr = vec![0.0; n * hidden];
    for ti in 0..t {
        for o in 0..n {
            let g = dr[ti * n + o];
            for xi in 0..hidden {
                dh[ti * hidden + xi] += g * wr[o * hidden + xi];
                dwr[o * hidden + xi] += g * h[ti * hidden + xi];
            }
        }
    }
    RelGrads { dh, dwr, dproj, dscale }
}

/// a [m, k] times b [n, k]^T -> [m, n]
pub fn matmul_bt(a: &[f32], b: &[f32], m: usize, k: usize, n: usize) -> Vec<f32> {
    let mut c = vec![0.0; m * n];
    for i in 0..m {
        for j in 0..n {
            c[i * n + j] = dot(&a[i * k..][..k], &b[j * k..][..k]);
        }
    }
    c
}

// ---- the message residual's call: no bias, no sink, a wide head ------------------------------------------------------

/// At each of P positions, NQ queries over NS states (keys = values = kv), softmax(q kv^T s) kv. q [P, NQ, D], kv [P, NS, D].
pub fn plain_forward(q: &[f32], kv: &[f32], p: usize, nq: usize, ns: usize, d: usize, scale: f32) -> Vec<f32> {
    let mut out = vec![0.0; p * nq * d];
    for pi in 0..p {
        for qi in 0..nq {
            let qq = &q[(pi * nq + qi) * d..][..d];
            let sc: Vec<f32> = (0..ns).map(|j| dot(qq, &kv[(pi * ns + j) * d..][..d]) * scale).collect();
            let m = sc.iter().fold(f32::NEG_INFINITY, |m, &x| m.max(x));
            let z: f32 = sc.iter().map(|x| (x - m).exp()).sum();
            for j in 0..ns {
                let pj = (sc[j] - m).exp() / z;
                for (o, v) in out[(pi * nq + qi) * d..][..d].iter_mut().zip(&kv[(pi * ns + j) * d..][..d]) {
                    *o += pj * v;
                }
            }
        }
    }
    out
}

/// plain_forward's backward: (dq, dkv), the key and value gradients both landing in dkv.
#[allow(clippy::too_many_arguments)] // the message residual's call, its widths named
pub fn plain_backward(q: &[f32], kv: &[f32], dout: &[f32], p: usize, nq: usize, ns: usize, d: usize, scale: f32) -> (Vec<f32>, Vec<f32>) {
    let mut dq = vec![0.0; q.len()];
    let mut dkv = vec![0.0; kv.len()];
    for pi in 0..p {
        for qi in 0..nq {
            let qq = &q[(pi * nq + qi) * d..][..d];
            let doo = &dout[(pi * nq + qi) * d..][..d];
            let sc: Vec<f32> = (0..ns).map(|j| dot(qq, &kv[(pi * ns + j) * d..][..d]) * scale).collect();
            let m = sc.iter().fold(f32::NEG_INFINITY, |m, &x| m.max(x));
            let z: f32 = sc.iter().map(|x| (x - m).exp()).sum();
            let pr: Vec<f32> = sc.iter().map(|x| (x - m).exp() / z).collect();
            let dp: Vec<f32> = (0..ns).map(|j| dot(doo, &kv[(pi * ns + j) * d..][..d])).collect();
            let delta: f32 = pr.iter().zip(&dp).map(|(a, b)| a * b).sum();
            for j in 0..ns {
                let ds = pr[j] * (dp[j] - delta) * scale;
                for x in 0..d {
                    let kx = kv[(pi * ns + j) * d + x];
                    dq[(pi * nq + qi) * d + x] += ds * kx;
                    dkv[(pi * ns + j) * d + x] += ds * qq[x] + pr[j] * doo[x];
                }
            }
        }
    }
    (dq, dkv)
}
