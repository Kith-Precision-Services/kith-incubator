//! The fixed op set. Its forward is a known graph, so the tape is closed over these ops and no others.
//!
//! Tensors are row-major and contiguous. Index lists (expert ids, token ids, positions, keep bits) are op
//! parameters, never differentiated. Every op's backward is a function of its inputs alone.

use std::rc::Rc;

use super::error::{CoreError, Result};
use super::tensor::numel;

/// Which key positions a query sees, over the last two dims `[.., Tq, Tk]`. Query row `i` stands at absolute
/// position `i + offset` (a cached prefix of `offset` keys before the block).
#[derive(Clone, Debug, PartialEq)]
pub enum MaskKind {
    /// key `j` seen iff `j <= i + offset`.
    Causal { offset: usize },
    /// causal, and `i + offset - j < window`.
    Sliding { window: usize, offset: usize },
    /// an explicit keep bit per element of the whole tensor.
    Keep(Rc<[bool]>),
}

impl MaskKind {
    /// Whether flat element `idx` of a tensor whose last two dims are `[tq, tk]` is seen.
    pub fn visible(&self, idx: usize, tq: usize, tk: usize) -> bool {
        let i = (idx / tk) % tq;
        let j = idx % tk;
        match self {
            MaskKind::Causal { offset } => j <= i + offset,
            MaskKind::Sliding { window, offset } => {
                let q = i + offset;
                j <= q && q - j < *window
            }
            MaskKind::Keep(bits) => bits[idx],
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum Op {
    /// `[a, b]`: `op(a)[M,K] . op(b)[K,N]`, `ta`/`tb` read the stored matrix transposed.
    Matmul { ta: bool, tb: bool },
    /// `[a [B,..], b [B,..]]`: one matmul per batch index, same transpose flags.
    Bmm { ta: bool, tb: bool },
    /// `[x [R,K], w [E,K,N]]` (or `w [E,N,K]` with `tw`): row `r` through expert `ids[r]` (mul_mm_id's shape).
    GroupedMatmul { ids: Rc<[u32]>, tw: bool },
    /// `[a, b]`, `b`'s shape a suffix of `a`'s (broadcast over the leading dims).
    Add,
    /// `[a, b]`, broadcast as `Add`.
    Mul,
    /// `[x]`: `s * x`.
    Scale(f64),
    /// `[x]`: `x / sqrt(mean(x^2) + eps)` over the last dim (no weight; a weight is a broadcast `Mul`).
    RmsNorm { eps: f64 },
    /// `[x]`: `x * sigmoid(x)`.
    Silu,
    /// `[x]` or `[x, sink [H]]`: softmax over the last dim; with a sink, each row's denominator also carries
    /// `exp(sink[h])` (rows head-major, `R / H` rows a head) and the sink column is dropped from the output.
    SoftmaxSink,
    /// `[x [T,H,D]]`: rotary embedding at `pos[t]`, frequency `theta^(-2i/D)`; `neox` rotates halves
    /// `(i, i + D/2)`, else adjacent pairs `(2i, 2i+1)`.
    Rope {
        pos: Rc<[i64]>,
        theta: f64,
        neox: bool,
    },
    /// `[table [V,D]]`: rows `ids` -> `[n, D]` (get_rows).
    GetRows { ids: Rc<[u32]> },
    /// `[base [N,D], src [n,D]]`: `base` with `src[i]` added into row `ids[i]`.
    ScatterAdd { ids: Rc<[u32]> },
    /// `[x [T,C], w [C,K]]`: depthwise causal short conv, `y[t,c] = sum_k w[c,k] x[t-K+1+k, c]`, zero before 0.
    ConvShort,
    /// `[x]`: `cap * tanh(x / cap)`.
    Softcap { cap: f64 },
    /// `[x [.., V]]`: log-softmax over the last dim, walked `chunk` rows at a time (the head, never `[T,V]` whole).
    LogSoftmax { chunk: usize },
    /// `[x [.., Tq, Tk]]`: unseen positions set to -inf, their grads zero.
    Mask { kind: MaskKind },
    /// `[x]`: the same values in `shape` (same element count). A contiguous copy on the reference; a device may
    /// alias.
    Reshape { shape: Rc<[usize]> },
    /// `[x]`: axes reordered, `out.shape[k] = x.shape[perm[k]]`.
    Permute { perm: Rc<[usize]> },
    /// `[x]`: `1 / (1 + exp(-x))` (the o_proj gate, the loop's message gates).
    Sigmoid,
    /// `[x [T,V]]`: `y[t] = x[t, ids[t]]` -> `[T]` (the target's log p out of a log-softmax).
    GatherTarget { ids: Rc<[u32]> },
    /// `[h [T,D], w [V,D]]`: the lean head. `lp[t] = log_softmax(softcap(h[t] . w^T))[targets[t]]` -> `[T]`,
    /// walked `chunk` positions at a time; forward and backward each hold one `[chunk,V]` and never `[T,V]`,
    /// the backward recomputing its chunk's logits. `cap: None` is no softcap.
    LeanHead {
        targets: Rc<[u32]>,
        chunk: usize,
        cap: Option<f64>,
    },
    /// `[h [T,D], w [V,D], delta [S,D]]`: chunked lean head with an additive F32 delta on vocab rows
    /// `special_start..special_start + S` applied before softcap. `w` stays frozen while `delta` receives
    /// exact gradients (`d_raw_spec^T @ h`) and contributes `d_raw_spec @ delta` to `d_h`.
    LeanHeadSpecial {
        targets: Rc<[u32]>,
        chunk: usize,
        cap: Option<f64>,
        special_start: usize,
    },
    /// `[x]`: each last-dim vector scaled by `min(1, thr / (||x|| + eps))` (its q, k and relative heads' L2 clip,
    /// Inkling2Loop{Scaled,LogScaled}L2Clip).
    L2Clip { thr: f64, eps: f64 },
    /// `[x]`: each last-dim row divided by its sum plus `eps` (its router's chosen weights, `s / (sum s + eps)`).
    SumNorm { eps: f64 },
    /// `[x]`: `(x - mean) / sqrt(var + eps)` over the last dim, the variance biased (torch's LayerNorm without its affine;
    /// a weight is a broadcast `Mul`, a bias a broadcast `Add`). Nano's pair heads open with it.
    LayerNorm { eps: f64 },
    /// `[x]`: `0.5 x (1 + erf(x / sqrt 2))`, the exact GELU (torch's `nn.GELU()` default, never the tanh form).
    Gelu,
    /// `[x]`: `|x|`; its grad is `sign(x)`, zero at zero as torch's.
    Abs,
    /// `[a [.., Da], b [.., Db]]`: the last dims joined, `[.., Da + Db]`; the leading dims must agree.
    Concat,
    /// `[x [.., T, D]]`: the mean over `T` -> `[.., D]` (Nano's mean pool, `hseq.mean(dim=1)`).
    MeanRows,
    /// `[q [H, T, D], k [H, T, D], v [H, T, D]]`: causal attention, no sink, no bias, every head its own keys:
    /// `softmax(causal(q k^T * scale)) v` -> `[H, T, D]`, the composed `Bmm . Scale . Mask(Causal 0) . SoftmaxSink . Bmm`
    /// as one op, so a device may run it by tiles and never hold `[H, T, T]` (E3's L3, Nano's form).
    Attention { scale: f64 },
    /// `[gate, up]` (same shape): `clamp(gate, max=gate_max) * sigmoid(alpha * clamp(gate, max=gate_max)) * (clamp(up, -up_lim, up_lim) + 1)`.
    ClampSwiGlu { gate_max: f64, up_lim: f64, alpha: f64 },
    /// `[x [T, H, D], cos_sin [T, D]]` (`D` even, first `D/2` = cos, second `D/2` = sin): rotary embedding from a precomputed table (YaRN / NTK / standard).
    RopeTable,
    /// `[x [R, K] (F32), blocks [e * n * (k / 32) * 17] (U8)]`: routed MXFP4 expert matmul `y[r] = x[r] . W_e^T` directly from packed reference blocks (frozen experts: `dX` only).
    GroupedMatmulMxfp4 { ids: Rc<[u32]>, e: usize, n: usize, k: usize },
    /// `[x [R, K] (F32), blocks [e * n * (k / 256) * 66] (U8)]`: routed IQ2_XXS expert matmul `y[r] = x[r] . W_e^T` (frozen experts: `dX` only).
    GroupedMatmulIq2Xxs { ids: Rc<[u32]>, e: usize, n: usize, k: usize },
    /// `[x [R, K] (F32), blocks [e * n * (k / 256) * 82] (U8)]`: routed IQ2_S expert matmul `y[r] = x[r] . W_e^T` (frozen experts: `dX` only).
    GroupedMatmulIq2S { ids: Rc<[u32]>, e: usize, n: usize, k: usize },
}

/// The one softcap validator: its cap is a finite number above zero. `Op::Softcap`, `Op::LeanHead` and the loss's
/// head all read it, so a zero, negative, NaN or infinite cap is refused the same way everywhere.
pub fn check_softcap(cap: f64) -> std::result::Result<(), String> {
    if cap.is_finite() && cap > 0.0 {
        Ok(())
    } else {
        Err(format!("softcap {cap} is not a positive number"))
    }
}

/// The one L2Clip threshold validator: a finite number above zero, refused by name like `check_softcap`.
pub fn check_thr(thr: f64) -> std::result::Result<(), String> {
    if thr.is_finite() && thr > 0.0 {
        Ok(())
    } else {
        Err(format!("thr {thr} is not a positive number"))
    }
}

/// The one eps validator for `L2Clip` and `SumNorm`: a finite number at or above zero.
pub fn check_eps(eps: f64) -> std::result::Result<(), String> {
    if eps.is_finite() && eps >= 0.0 {
        Ok(())
    } else {
        Err(format!("eps {eps} is not a non-negative number"))
    }
}

/// `L2Clip` needs its threshold above its eps: a zero row then sits under the threshold (`thr / eps > 1`) and is
/// never clipped, so its backward never divides by a zero norm.
pub fn check_l2clip(thr: f64, eps: f64) -> std::result::Result<(), String> {
    check_thr(thr)?;
    check_eps(eps)?;
    if thr > eps {
        Ok(())
    } else {
        Err(format!("thr {thr} is not above eps {eps}"))
    }
}

fn shape_err<T>(op: &Op, msg: String) -> Result<T> {
    Err(CoreError::Shape(format!("{}: {msg}", op.name())))
}

/// `(m, k, n)` of `op(a) . op(b)` over the last two dims.
pub fn mm_dims(a: &[usize], ta: bool, b: &[usize], tb: bool) -> (usize, usize, usize, usize) {
    let (a0, a1) = (a[a.len() - 2], a[a.len() - 1]);
    let (b0, b1) = (b[b.len() - 2], b[b.len() - 1]);
    let (m, k) = if ta { (a1, a0) } else { (a0, a1) };
    let (k2, n) = if tb { (b1, b0) } else { (b0, b1) };
    (m, k, k2, n)
}

impl Op {
    pub fn name(&self) -> &'static str {
        match self {
            Op::Matmul { .. } => "matmul",
            Op::Bmm { .. } => "bmm",
            Op::GroupedMatmul { .. } => "grouped_matmul",
            Op::Add => "add",
            Op::Mul => "mul",
            Op::Scale(_) => "scale",
            Op::RmsNorm { .. } => "rms_norm",
            Op::Silu => "silu",
            Op::SoftmaxSink => "softmax_sink",
            Op::Rope { .. } => "rope",
            Op::GetRows { .. } => "get_rows",
            Op::ScatterAdd { .. } => "scatter_add",
            Op::ConvShort => "conv_short",
            Op::Softcap { .. } => "softcap",
            Op::LogSoftmax { .. } => "log_softmax",
            Op::Mask { .. } => "mask",
            Op::Reshape { .. } => "reshape",
            Op::Permute { .. } => "permute",
            Op::Sigmoid => "sigmoid",
            Op::GatherTarget { .. } => "gather_target",
            Op::LeanHead { .. } => "lean_head",
            Op::LeanHeadSpecial { .. } => "lean_head_special",
            Op::L2Clip { .. } => "l2_clip",
            Op::SumNorm { .. } => "sum_norm",
            Op::LayerNorm { .. } => "layer_norm",
            Op::Gelu => "gelu",
            Op::Abs => "abs",
            Op::Concat => "concat",
            Op::MeanRows => "mean_rows",
            Op::Attention { .. } => "attention",
            Op::ClampSwiGlu { .. } => "clamp_swiglu",
            Op::RopeTable => "rope_table",
            Op::GroupedMatmulMxfp4 { .. } => "grouped_matmul_mxfp4",
            Op::GroupedMatmulIq2Xxs { .. } => "grouped_matmul_iq2_xxs",
            Op::GroupedMatmulIq2S { .. } => "grouped_matmul_iq2_s",
        }
    }

    /// The output shape, every input checked; a refusal names the op and the shapes it was handed.
    pub fn out_shape(&self, ins: &[&[usize]]) -> Result<Vec<usize>> {
        let arity_ok = match self {
            Op::Matmul { .. } | Op::Bmm { .. } | Op::GroupedMatmul { .. } | Op::Add | Op::Mul => {
                ins.len() == 2
            }
            Op::ScatterAdd { .. }
            | Op::ConvShort
            | Op::LeanHead { .. }
            | Op::Concat
            | Op::ClampSwiGlu { .. }
            | Op::RopeTable
            | Op::GroupedMatmulMxfp4 { .. }
            | Op::GroupedMatmulIq2Xxs { .. }
            | Op::GroupedMatmulIq2S { .. } => ins.len() == 2,
            Op::SoftmaxSink => ins.len() == 1 || ins.len() == 2,
            Op::Attention { .. } | Op::LeanHeadSpecial { .. } => ins.len() == 3,
            _ => ins.len() == 1,
        };
        if !arity_ok {
            return shape_err(
                self,
                format!("takes a different input count than {}", ins.len()),
            );
        }
        let x = ins[0];
        match self {
            Op::Matmul { ta, tb } => {
                if x.len() != 2 || ins[1].len() != 2 {
                    return shape_err(self, format!("rank-2 inputs, got {:?} {:?}", x, ins[1]));
                }
                let (m, k, k2, n) = mm_dims(x, *ta, ins[1], *tb);
                if k != k2 {
                    return shape_err(
                        self,
                        format!("inner dims {k} != {k2} ({:?} {:?})", x, ins[1]),
                    );
                }
                Ok(vec![m, n])
            }
            Op::Bmm { ta, tb } => {
                if x.len() != 3 || ins[1].len() != 3 || x[0] != ins[1][0] {
                    return shape_err(
                        self,
                        format!("rank-3 inputs sharing a batch, got {:?} {:?}", x, ins[1]),
                    );
                }
                let (m, k, k2, n) = mm_dims(x, *ta, ins[1], *tb);
                if k != k2 {
                    return shape_err(self, format!("inner dims {k} != {k2}"));
                }
                Ok(vec![x[0], m, n])
            }
            Op::GroupedMatmul { ids, tw } => {
                let w = ins[1];
                if x.len() != 2 || w.len() != 3 {
                    return shape_err(self, format!("x [R,K] and w [E,..], got {:?} {:?}", x, w));
                }
                let (k, n) = if *tw { (w[2], w[1]) } else { (w[1], w[2]) };
                if x[1] != k || ids.len() != x[0] {
                    return shape_err(self, format!("x {:?} w {:?} ids {}", x, w, ids.len()));
                }
                if let Some(e) = ids.iter().find(|&&e| e as usize >= w[0]) {
                    return shape_err(self, format!("expert id {e} past {}", w[0]));
                }
                Ok(vec![x[0], n])
            }
            Op::Add | Op::Mul => {
                let b = ins[1];
                if b.len() > x.len() || x[x.len() - b.len()..] != *b {
                    return shape_err(self, format!("{:?} is not a suffix of {:?}", b, x));
                }
                Ok(x.to_vec())
            }
            Op::Softcap { cap } => match check_softcap(*cap) {
                Ok(()) => Ok(x.to_vec()),
                Err(m) => shape_err(self, m),
            },
            Op::Scale(_) | Op::Silu | Op::Sigmoid | Op::Gelu | Op::Abs => Ok(x.to_vec()),
            Op::Concat => {
                let b = ins[1];
                if x.is_empty() || b.len() != x.len() || x[..x.len() - 1] != b[..b.len() - 1] {
                    return shape_err(self, format!("leading dims must agree, got {:?} {:?}", x, b));
                }
                // an empty side has no rows to join: refused here, where every device reads the rule (the red team's
                // red_an_empty_last_dim_never_panics: both devices divided by it)
                if x[x.len() - 1] == 0 || b[b.len() - 1] == 0 {
                    return shape_err(self, format!("a side with an empty last dim, got {:?} {:?}", x, b));
                }
                let mut y = x.to_vec();
                *y.last_mut().unwrap() += b[b.len() - 1];
                Ok(y)
            }
            Op::Attention { scale } => {
                if !(scale.is_finite() && *scale > 0.0) {
                    return shape_err(self, format!("scale {scale} is not a positive number"));
                }
                if x.len() != 3 || numel(x) == 0 || ins[1] != x || ins[2] != x {
                    return shape_err(self, format!("q, k, v of one non-empty [H, T, D], got {:?}", ins));
                }
                Ok(x.to_vec())
            }
            Op::MeanRows => {
                if x.len() < 2 || x[x.len() - 2] == 0 || x[x.len() - 1] == 0 {
                    return shape_err(self, format!("[.., T, D] with T > 0 and D > 0, got {:?}", x));
                }
                let mut y = x[..x.len() - 2].to_vec();
                y.push(x[x.len() - 1]);
                Ok(y)
            }
            Op::Reshape { shape } => {
                if numel(shape) != numel(x) {
                    return shape_err(self, format!("{:?} into {:?}", x, shape));
                }
                Ok(shape.to_vec())
            }
            Op::Permute { perm } => {
                let mut seen = vec![false; x.len()];
                let ok = perm.len() == x.len()
                    && perm
                        .iter()
                        .all(|&p| p < x.len() && !std::mem::replace(&mut seen[p], true));
                if !ok {
                    return shape_err(self, format!("perm {:?} for {:?}", perm, x));
                }
                Ok(perm.iter().map(|&p| x[p]).collect())
            }
            Op::GatherTarget { ids } => {
                if x.len() != 2 || ids.len() != x[0] {
                    return shape_err(
                        self,
                        format!("x [T,V] with T ids, got {:?} {}", x, ids.len()),
                    );
                }
                if let Some(i) = ids.iter().find(|&&i| i as usize >= x[1]) {
                    return shape_err(self, format!("target {i} past {}", x[1]));
                }
                Ok(vec![x[0]])
            }
            Op::LeanHead {
                targets,
                chunk,
                cap,
            }
            | Op::LeanHeadSpecial {
                targets,
                chunk,
                cap,
                ..
            } => {
                let w = ins[1];
                if x.len() != 2 || w.len() != 2 || x[1] != w[1] || w[0] == 0 {
                    return shape_err(self, format!("h [T,D] w [V,D], got {:?} {:?}", x, w));
                }
                if *chunk == 0 || targets.len() != x[0] {
                    return shape_err(
                        self,
                        format!("chunk {chunk}, {} targets for T {}", targets.len(), x[0]),
                    );
                }
                if let Some(Err(m)) = cap.map(check_softcap) {
                    return shape_err(self, m);
                }
                if let Some(i) = targets.iter().find(|&&i| i as usize >= w[0]) {
                    return shape_err(self, format!("target {i} past V {}", w[0]));
                }
                if let Op::LeanHeadSpecial { special_start, .. } = self {
                    let delta = ins[2];
                    if delta.len() != 2 || delta[0] == 0 || delta[1] != w[1] {
                        return shape_err(
                            self,
                            format!("special delta [S>0, D={}], got {:?}", w[1], delta),
                        );
                    }
                    let end = special_start.checked_add(delta[0]);
                    if end.is_none_or(|e| e > w[0]) {
                        return shape_err(
                            self,
                            format!(
                                "special_start={special_start} + S={} exceeds vocab V={}",
                                delta[0], w[0]
                            ),
                        );
                    }
                }
                Ok(vec![x[0]])
            }
            Op::RmsNorm { .. }
            | Op::LogSoftmax { .. }
            | Op::L2Clip { .. }
            | Op::SumNorm { .. }
            | Op::LayerNorm { .. } => {
                if x.is_empty() || x[x.len() - 1] == 0 {
                    return shape_err(self, format!("a non-empty last dim, got {:?}", x));
                }
                if let Op::LogSoftmax { chunk: 0 } = self {
                    return shape_err(self, "chunk 0".into());
                }
                let bad = match self {
                    Op::L2Clip { thr, eps } => check_l2clip(*thr, *eps).err(),
                    Op::SumNorm { eps } | Op::LayerNorm { eps } => check_eps(*eps).err(),
                    _ => None,
                };
                if let Some(m) = bad {
                    return shape_err(self, m);
                }
                Ok(x.to_vec())
            }
            Op::SoftmaxSink => {
                if x.is_empty() || numel(x) == 0 {
                    return shape_err(self, format!("a non-empty tensor, got {:?}", x));
                }
                if ins.len() == 2 {
                    let rows = numel(x) / x[x.len() - 1];
                    let s = ins[1];
                    if s.len() != 1 || s[0] == 0 || !rows.is_multiple_of(s[0]) {
                        return shape_err(self, format!("sink {:?} for {rows} rows", s));
                    }
                }
                Ok(x.to_vec())
            }
            Op::Rope { pos, .. } => {
                if x.len() != 3 || !x[2].is_multiple_of(2) || pos.len() != x[0] {
                    return shape_err(
                        self,
                        format!("x [T,H,D even] with T positions, got {:?} {}", x, pos.len()),
                    );
                }
                Ok(x.to_vec())
            }
            Op::GetRows { ids } => {
                if x.len() != 2 {
                    return shape_err(self, format!("table [V,D], got {:?}", x));
                }
                if let Some(i) = ids.iter().find(|&&i| i as usize >= x[0]) {
                    return shape_err(self, format!("row {i} past {}", x[0]));
                }
                Ok(vec![ids.len(), x[1]])
            }
            Op::ScatterAdd { ids } => {
                let s = ins[1];
                if x.len() != 2 || s.len() != 2 || x[1] != s[1] || ids.len() != s[0] {
                    return shape_err(self, format!("base {:?} src {:?} ids {}", x, s, ids.len()));
                }
                if let Some(i) = ids.iter().find(|&&i| i as usize >= x[0]) {
                    return shape_err(self, format!("row {i} past {}", x[0]));
                }
                Ok(x.to_vec())
            }
            Op::ConvShort => {
                let w = ins[1];
                if x.len() != 2 || w.len() != 2 || w[0] != x[1] || w[1] == 0 {
                    return shape_err(self, format!("x [T,C] w [C,K], got {:?} {:?}", x, w));
                }
                Ok(x.to_vec())
            }
            Op::Mask { kind } => {
                if x.len() < 2 {
                    return shape_err(self, format!("[.., Tq, Tk], got {:?}", x));
                }
                if let MaskKind::Keep(bits) = kind {
                    if bits.len() != numel(x) {
                        return shape_err(self, format!("{} keep bits for {:?}", bits.len(), x));
                    }
                }
                Ok(x.to_vec())
            }
            Op::ClampSwiGlu { gate_max, up_lim, alpha } => {
                let u = ins[1];
                if x != u {
                    return shape_err(self, format!("gate {:?} != up {:?}", x, u));
                }
                if !gate_max.is_finite() || !up_lim.is_finite() || *up_lim <= 0.0 || !alpha.is_finite() || *alpha <= 0.0 {
                    return shape_err(self, format!("bad clamp_swiglu params ({gate_max}, {up_lim}, {alpha})"));
                }
                Ok(x.to_vec())
            }
            Op::RopeTable => {
                let cs = ins[1];
                if x.len() != 3 || !x[2].is_multiple_of(2) || cs != [x[0], x[2]] {
                    return shape_err(self, format!("x [T,H,D even] and cos_sin [T,D], got {:?} {:?}", x, cs));
                }
                Ok(x.to_vec())
            }
            Op::GroupedMatmulMxfp4 { ids, e, n, k } => {
                let b = ins[1];
                if x.len() != 2 || x[1] != *k || ids.len() != x[0] || !k.is_multiple_of(32) || *e == 0 || *n == 0 {
                    return shape_err(self, format!("x {:?} ids {} for [{e}, {n}, {k}]", x, ids.len()));
                }
                let want_bytes = e * n * (k / 32) * crate::inkling2::dequant::MXFP4_BLOCK_BYTES;
                if b != [want_bytes] {
                    return shape_err(self, format!("blocks {:?}, want [{want_bytes}] for [{e}, {n}, {k}]", b));
                }
                if let Some(id) = ids.iter().find(|&&id| id as usize >= *e) {
                    return shape_err(self, format!("expert id {id} past {e}"));
                }
                Ok(vec![x[0], *n])
            }
            Op::GroupedMatmulIq2Xxs { ids, e, n, k } => {
                let b = ins[1];
                if x.len() != 2 || x[1] != *k || ids.len() != x[0] || !k.is_multiple_of(256) || *e == 0 || *n == 0 {
                    return shape_err(self, format!("x {:?} ids {} for [{e}, {n}, {k}]", x, ids.len()));
                }
                let want_bytes = e * n * (k / 256) * crate::inkling2::iq2::IQ2_XXS_BLOCK_BYTES;
                if b != [want_bytes] {
                    return shape_err(self, format!("blocks {:?}, want [{want_bytes}] for [{e}, {n}, {k}]", b));
                }
                if let Some(id) = ids.iter().find(|&&id| id as usize >= *e) {
                    return shape_err(self, format!("expert id {id} past {e}"));
                }
                Ok(vec![x[0], *n])
            }
            Op::GroupedMatmulIq2S { ids, e, n, k } => {
                let b = ins[1];
                if x.len() != 2 || x[1] != *k || ids.len() != x[0] || !k.is_multiple_of(256) || *e == 0 || *n == 0 {
                    return shape_err(self, format!("x {:?} ids {} for [{e}, {n}, {k}]", x, ids.len()));
                }
                let want_bytes = e * n * (k / 256) * crate::inkling2::iq2::IQ2_S_BLOCK_BYTES;
                if b != [want_bytes] {
                    return shape_err(self, format!("blocks {:?}, want [{want_bytes}] for [{e}, {n}, {k}]", b));
                }
                if let Some(id) = ids.iter().find(|&&id| id as usize >= *e) {
                    return shape_err(self, format!("expert id {id} past {e}"));
                }
                Ok(vec![x[0], *n])
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shapes_inferred() {
        let mm = Op::Matmul {
            ta: true,
            tb: false,
        };
        assert_eq!(mm.out_shape(&[&[3, 2], &[3, 4]]).unwrap(), vec![2, 4]);
        let g = Op::GroupedMatmul {
            ids: Rc::from(vec![0u32, 2, 1]),
            tw: true,
        };
        assert_eq!(g.out_shape(&[&[3, 4], &[3, 5, 4]]).unwrap(), vec![3, 5]);
        assert_eq!(
            Op::Add.out_shape(&[&[2, 3, 4], &[4]]).unwrap(),
            vec![2, 3, 4]
        );
        let gr = Op::GetRows {
            ids: Rc::from(vec![1u32, 1]),
        };
        assert_eq!(gr.out_shape(&[&[3, 4]]).unwrap(), vec![2, 4]);
    }

    #[test]
    fn shapes_refused() {
        let mm = Op::Matmul {
            ta: false,
            tb: false,
        };
        assert!(mm.out_shape(&[&[3, 2], &[3, 4]]).is_err());
        assert!(Op::Add.out_shape(&[&[2, 3], &[2]]).is_err());
        let g = Op::GroupedMatmul {
            ids: Rc::from(vec![0u32, 9]),
            tw: false,
        };
        assert!(g.out_shape(&[&[2, 4], &[3, 4, 5]]).is_err());
        assert!(Op::SoftmaxSink.out_shape(&[&[3, 4], &[2]]).is_err());
        assert!(Op::LogSoftmax { chunk: 0 }.out_shape(&[&[3, 4]]).is_err());
        assert!(Op::Silu.out_shape(&[&[3], &[3]]).is_err());
    }

    #[test]
    fn softmax_sink_zero_dim_refused() {
        for s in [&[3usize, 0][..], &[0, 4], &[2, 0, 3]] {
            assert!(Op::SoftmaxSink.out_shape(&[s]).is_err(), "{s:?}");
            assert!(
                Op::SoftmaxSink.out_shape(&[s, &[1]]).is_err(),
                "{s:?} with sink"
            );
        }
        assert!(Op::SoftmaxSink.out_shape(&[&[]]).is_err());
    }

    #[test]
    fn view_gate_gather_head_shapes() {
        let r = Op::Reshape {
            shape: Rc::from(vec![6usize, 2]),
        };
        assert_eq!(r.out_shape(&[&[3, 4]]).unwrap(), vec![6, 2]);
        assert!(r.out_shape(&[&[3, 5]]).is_err());
        let p = Op::Permute {
            perm: Rc::from(vec![2usize, 0, 1]),
        };
        assert_eq!(p.out_shape(&[&[2, 3, 4]]).unwrap(), vec![4, 2, 3]);
        for bad in [vec![0usize, 0, 1], vec![0, 1], vec![0, 1, 3]] {
            let p = Op::Permute {
                perm: Rc::from(bad),
            };
            assert!(p.out_shape(&[&[2, 3, 4]]).is_err());
        }
        assert_eq!(Op::Sigmoid.out_shape(&[&[2, 3]]).unwrap(), vec![2, 3]);
        let g = Op::GatherTarget {
            ids: Rc::from(vec![0u32, 4]),
        };
        assert_eq!(g.out_shape(&[&[2, 5]]).unwrap(), vec![2]);
        assert!(g.out_shape(&[&[2, 4]]).is_err());
        assert!(g.out_shape(&[&[3, 5]]).is_err());
        let head = |chunk, cap, t: Vec<u32>| Op::LeanHead {
            targets: Rc::from(t),
            chunk,
            cap,
        };
        assert_eq!(
            head(2, Some(30.0), vec![0, 6, 1])
                .out_shape(&[&[3, 4], &[7, 4]])
                .unwrap(),
            vec![3]
        );
        assert!(head(0, None, vec![0, 1, 2])
            .out_shape(&[&[3, 4], &[7, 4]])
            .is_err());
        assert!(head(2, None, vec![0, 7, 1])
            .out_shape(&[&[3, 4], &[7, 4]])
            .is_err());
        assert!(head(2, None, vec![0, 1])
            .out_shape(&[&[3, 4], &[7, 4]])
            .is_err());
        assert!(head(2, None, vec![0, 1, 2])
            .out_shape(&[&[3, 4], &[7, 5]])
            .is_err());
        assert!(head(2, Some(0.0), vec![0, 1, 2])
            .out_shape(&[&[3, 4], &[7, 4]])
            .is_err());
    }

    #[test]
    fn softcap_refuses_a_bad_cap_as_the_lean_head_does() {
        for bad in [0.0, -1.0, f64::NAN, f64::INFINITY] {
            let soft = Op::Softcap { cap: bad }
                .out_shape(&[&[2, 3]])
                .unwrap_err()
                .to_string();
            let lean = Op::LeanHead {
                targets: Rc::from(vec![0u32, 1]),
                chunk: 1,
                cap: Some(bad),
            }
            .out_shape(&[&[2, 3], &[4, 3]])
            .unwrap_err()
            .to_string();
            let why = check_softcap(bad).unwrap_err();
            assert!(
                soft.ends_with(&why) && lean.ends_with(&why),
                "{soft} | {lean} | {why}"
            );
        }
        assert_eq!(
            Op::Softcap { cap: 30.0 }.out_shape(&[&[2, 3]]).unwrap(),
            vec![2, 3]
        );
    }

    #[test]
    fn refuses_bad_thr() {
        for bad in [0.0, -1.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let why = check_thr(bad).unwrap_err();
            let got = Op::L2Clip { thr: bad, eps: 0.0 }
                .out_shape(&[&[2, 3]])
                .unwrap_err()
                .to_string();
            assert!(got.contains("l2_clip"), "{got}");
            assert!(got.ends_with(&why), "{got} | {why}");
        }
        assert_eq!(
            Op::L2Clip { thr: 2.0, eps: 1e-6 }.out_shape(&[&[2, 3]]).unwrap(),
            vec![2, 3]
        );
    }

    #[test]
    fn refuses_bad_eps() {
        for bad in [-1e-9, -1.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let why = check_eps(bad).unwrap_err();
            let clip = Op::L2Clip { thr: 2.0, eps: bad }
                .out_shape(&[&[2, 3]])
                .unwrap_err()
                .to_string();
            let sum = Op::SumNorm { eps: bad }
                .out_shape(&[&[2, 3]])
                .unwrap_err()
                .to_string();
            assert!(clip.ends_with(&why) && clip.contains("l2_clip"), "{clip}");
            assert!(sum.ends_with(&why) && sum.contains("sum_norm"), "{sum}");
        }
        // eps zero is allowed on both; thr must stand above eps for the clip
        assert!(Op::SumNorm { eps: 0.0 }.out_shape(&[&[2, 3]]).is_ok());
        assert!(Op::L2Clip { thr: 1.0, eps: 0.0 }.out_shape(&[&[2, 3]]).is_ok());
        for (thr, eps) in [(1e-6, 1e-6), (1e-7, 1e-6)] {
            let e = Op::L2Clip { thr, eps }.out_shape(&[&[2, 3]]).unwrap_err().to_string();
            assert!(e.ends_with(&check_l2clip(thr, eps).unwrap_err()), "{e}");
        }
    }

    #[test]
    fn mask_visibility() {
        let c = MaskKind::Causal { offset: 0 };
        assert!(c.visible(0, 3, 3));
        assert!(!c.visible(1, 3, 3));
        let s = MaskKind::Sliding {
            window: 2,
            offset: 0,
        };
        // row 2 sees keys 1 and 2 only
        assert!(!s.visible(6, 3, 3));
        assert!(s.visible(7, 3, 3));
        assert!(s.visible(8, 3, 3));
    }
}
