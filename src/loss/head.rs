//! Its output head in chunks (R10; Python: the Python reference, `head_logits`).
//!
//! Its head is `lm_head`, then float32, then its softcap `cap * tanh(x / cap)` (cap 30). At 10,350 tokens the full head kept
//! float32 logits [T, 200,058] (8.28 GB) and tanh's saved copy (8.28 GB). Here log p, the bare-self KL and its entropy are
//! read from its hidden states a chunk of positions at a time through the head and the softcap inside the chunk, and the
//! backward recomputes each chunk: no [T, V] is ever made. Its math is unchanged.
//!
//! The bare self is the adapter switched off (scale 0), so the caller hands the bare hidden states from the same base
//! matmuls; no second body is held here, and the bare side takes no gradient.
//!
//! This is the CPU f32 reference the device kernels read against. It has no chunk loop of its own: it composes the
//! lean head kernel (`cpu::kernels::lean_head_forward` / `lean_head_backward`), so the op on the tape and this loss read
//! its head through one chunk walk, one log-normaliser (f64 accumulate) and one softcap derivative.

use super::LossError;
use crate::core::op::check_softcap;
use crate::cpu::kernels::{lean_head_backward, lean_head_forward, Bare, KlCoef};

/// positions read per chunk: 512 x 200,058 x f32 is about 0.4 GB live, never [T, V] whole
pub const DEFAULT_CHUNK: usize = 512;

/// its lm_head: `w` is [vocab, d] row-major; `softcap` is its cap (30), or None for a head without one
#[derive(Debug, Clone)]
pub struct LmHead {
    d: usize,
    vocab: usize,
    w: Vec<f32>,
    softcap: Option<f32>,
}

impl LmHead {
    pub fn new(d: usize, vocab: usize, w: Vec<f32>, softcap: Option<f32>) -> Result<Self, LossError> {
        if d == 0 || vocab == 0 || w.len() != d * vocab {
            return Err(LossError::Shape(format!("lm_head weight {} is not {vocab} x {d}", w.len())));
        }
        if let Some(Err(m)) = softcap.map(|c| check_softcap(c as f64)) {
            return Err(LossError::Shape(m));
        }
        Ok(Self { d, vocab, w, softcap })
    }

    pub fn d(&self) -> usize {
        self.d
    }

    pub fn vocab(&self) -> usize {
        self.vocab
    }

    pub fn softcap(&self) -> Option<f32> {
        self.softcap
    }

    pub(crate) fn weight(&self) -> &[f32] {
        &self.w
    }

    fn cap(&self) -> Option<f64> {
        self.softcap.map(f64::from)
    }

    fn shapes(&self, n: usize) -> ([usize; 2], [usize; 2]) {
        ([n, self.d], [self.vocab, self.d])
    }
}

/// what a read of its head gives: log p of its tokens (graded by the caller's loss), the bare KL summed, its entropy summed
#[derive(Debug, Clone)]
pub struct HeadTerms {
    pub lp: Vec<f32>,
    /// sum over positions of KL(it || bare), exact over the vocabulary; None when no bare states came
    pub kl_sum: Option<f64>,
    pub entropy_sum: f64,
    pub n: usize,
}

impl HeadTerms {
    pub fn entropy_mean(&self) -> f64 {
        self.entropy_sum / self.n.max(1) as f64
    }
}

/// the shapes a read of its head is owed; the chunk size is checked by the caller beside its scratch
fn check(head: &LmHead, h: &[f32], ids: &[u32], bare_h: Option<&[f32]>) -> Result<usize, LossError> {
    let n = ids.len();
    if h.len() != n * head.d {
        return Err(LossError::Shape(format!("{} hidden values are not {n} positions x {}", h.len(), head.d)));
    }
    if let Some(b) = bare_h {
        if b.len() != h.len() {
            return Err(LossError::Shape("bare hidden states are not the shape of the model's".into()));
        }
    }
    if let Some(&id) = ids.iter().find(|&&i| i as usize >= head.vocab) {
        return Err(LossError::Id { id, vocab: head.vocab });
    }
    Ok(n)
}

/// log p(ids), the bare KL and its entropy from hidden states `h` [n, d] (the positions that predict `ids`) and, when
/// asked, the bare self's `bare_h`, a chunk of positions at a time through the lean head kernel. Nothing larger than
/// [chunk, vocab] is made.
pub fn head_terms(
    head: &LmHead,
    h: &[f32],
    ids: &[u32],
    bare_h: Option<&[f32]>,
    chunk: usize,
) -> Result<HeadTerms, LossError> {
    let n = check(head, h, ids, bare_h)?;
    if chunk == 0 {
        return Err(LossError::Shape("chunk is 0".into()));
    }
    let (hs, ws) = head.shapes(n);
    let rows = chunk.min(n.max(1));
    let mut z = vec![0.0f32; rows * head.vocab];
    let mut zb = if bare_h.is_some() { vec![0.0f32; rows * head.vocab] } else { Vec::new() };
    let bare = bare_h.map(|b| Bare { h: b, z: &mut zb });
    let read = lean_head_forward(h, &hs, &head.w, &ws, ids, chunk, head.cap(), &mut z, true, bare);
    Ok(HeadTerms {
        lp: read.lp,
        kl_sum: bare_h.map(|_| read.kl.iter().sum()),
        entropy_sum: read.entropy.iter().sum(),
        n,
    })
}

/// The backward of `head_terms`, recomputing each chunk through the lean head kernel: the gradient on its hidden
/// states `h` of
///   sum_i coef_lp[i] * log p_i  +  sum_i coef_kl[i] * KL_i
/// (the caller's coefficients carry the loss's signs and its mean). Returns `dh` [n, d]. The bare side takes no gradient.
/// `dw`, when given, accumulates the gradient on the head's own weight [vocab, d] (a witness for tests; its head is frozen).
#[allow(clippy::too_many_arguments)]
pub fn head_backward(
    head: &LmHead,
    h: &[f32],
    ids: &[u32],
    bare_h: Option<&[f32]>,
    coef_lp: &[f32],
    coef_kl: &[f32],
    chunk: usize,
    dw: Option<&mut [f32]>,
) -> Result<Vec<f32>, LossError> {
    let n = check(head, h, ids, bare_h)?;
    if chunk == 0 {
        return Err(LossError::Shape("chunk is 0".into()));
    }
    if coef_lp.len() != n || coef_kl.len() != n {
        return Err(LossError::Shape("a coefficient for every position is owed".into()));
    }
    if bare_h.is_none() && coef_kl.iter().any(|&c| c != 0.0) {
        return Err(LossError::BareMissing);
    }
    if dw.as_deref().is_some_and(|w| w.len() != head.w.len()) {
        return Err(LossError::Shape("dw is not the head's shape".into()));
    }
    let (hs, ws) = head.shapes(n);
    let rows = chunk.min(n.max(1));
    let mut z = vec![0.0f32; rows * head.vocab];
    let mut zb = if bare_h.is_some() { vec![0.0f32; rows * head.vocab] } else { Vec::new() };
    let kl = bare_h.map(|b| KlCoef { coef: coef_kl, bare: Bare { h: b, z: &mut zb } });
    let mut dh = vec![0.0f32; n * head.d];
    lean_head_backward(h, &hs, &head.w, &ws, ids, chunk, head.cap(), coef_lp, kl, Some(&mut dh), dw, &mut z);
    Ok(dh)
}
