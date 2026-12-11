//! The on-policy door, clamped at zero.
//!
//! It samples a turn; the teacher (Inkwell, our fine-tuned and trimmed Inkling-2-Small, over its API) scores those same tokens. Thinking Machines'
//! sampled estimator reads the per-token reverse KL as a reward with discount zero:
//!
//! ```text
//!   adv_t = log p_T(y_t) - log p_S(y_t)            Python (the Python reference): detached, signed
//!   adv_t = max(log p_T(y_t) - log p_S(y_t), 0)    here: detached, ALWAYS clamped
//!   loss  = - sum_t adv_t * log p_S(y_t) / N  +  beta * KL(it || its bare self)
//! ```
//!
//! The signed form is below zero wherever the teacher finds its token less likely than it does, and there it pushes its
//! own token down. The ruling is that the door lifts its token only where the teacher believes it more than it does and never
//! pushes one down (adv_t < 0 contributes nothing). The clamp is not a parameter: `clamped_advantage` is the only
//! advantage this module makes, so there is no option to unclamp it, and `clamped_opd_never_pushes_down` holds it.
//!
//! The clamped loss is no longer the reverse KL (it is "only the teacher's agreements followed") and has never been read on
//! our boards: it is read on a board beside the success-weighted teach before it is trusted.
//!
//! `N` is the count of masked positions (tokens that carry a teacher score), clamped-to-zero ones included: the mean is over
//! the tokens the teacher scored, as the Python hand reference counts. A teacher on another tokenizer scores SEGMENTS (a run of
//! its tokens whose text a run of the teacher's tokens covers exactly, the Python reference): the advantage is the segment's
//! clamped log-ratio and every token of the segment carries it. `support_loss` is not built (see the module docs above).

use super::head::{head_backward, head_terms, LmHead};
use super::turn::Turn;
use super::LossError;

/// max(log p_T - log p_S, 0): the whole of the door's advantage
pub fn clamped_advantage(lp_t: f32, lp_s: f32) -> f32 {
    // the on_policy_clamped_at_zero law's seeded breach (tests/policy_laws.rs, mod mutants); compiled only into the crate's own
    // tests and the `law-fixtures` feature a dev-dependency turns on
    (lp_t - lp_s).max(0.0)
}

/// Per-token advantage from segments. `segs[i]` is (its token positions of segment i, the teacher's log-prob of the same
/// text). A position in no segment carries no distill signal (0). Clamped at zero, as every advantage here is.
pub fn segment_advantage(lp_s: &[f32], segs: &[(Vec<usize>, f32)]) -> Vec<f32> {
    let mut adv = vec![0.0f32; lp_s.len()];
    for (pos, lt) in segs {
        let ls: f32 = pos.iter().map(|&p| lp_s[p]).sum();
        let a = clamped_advantage(*lt, ls);
        for &p in pos {
            adv[p] = a;
        }
    }
    adv
}

/// how the teacher scored its completion
#[derive(Debug, Clone, Copy)]
pub enum Teacher<'a> {
    /// the same tokenizer: log p_T of every one of its tokens
    Tokens(&'a [f32]),
    /// another tokenizer: segments over its completion's positions (indices into its completion)
    Segments(&'a [(Vec<usize>, f32)]),
}

#[derive(Debug, Clone, Copy)]
pub struct OpdTurn<'a> {
    pub turn: Turn<'a>,
    pub teacher: Teacher<'a>,
    /// which of its completion tokens carry a teacher score (None: all of them)
    pub mask: Option<&'a [bool]>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct OpdStats {
    /// distill + beta * kl_mean
    pub loss: f64,
    /// - sum adv * log p_S / N
    pub distill: f64,
    /// tokens that carry a teacher score (N)
    pub scored: usize,
    /// of them, the tokens the teacher believes more than it does (adv > 0): the only ones that pull
    pub lifted: usize,
    pub adv_mean: f64,
    pub tokens: usize,
    pub kl_sum: f64,
    pub kl_mean: f64,
    pub entropy: f64,
    pub masked_turns: usize,
}

/// One step of the clamped on-policy door. `sink(turn, dh)` receives each trained turn's gradient on its whole hidden
/// states ([total, d], exactly 0 on every context row), as in `success_ce_step`.
pub fn opd_sampled_step(
    head: &LmHead,
    turns: &[OpdTurn],
    beta: f32,
    chunk: usize,
    sink: &mut dyn FnMut(usize, Vec<f32>),
) -> Result<OpdStats, LossError> {
    if !(beta.is_finite() && beta >= 0.0) {
        return Err(LossError::Shape(format!("beta {beta} is not a number from 0")));
    }
    let d = head.d();
    let mut st = OpdStats {
        loss: 0.0, distill: 0.0, scored: 0, lifted: 0, adv_mean: 0.0, tokens: 0, kl_sum: 0.0, kl_mean: 0.0, entropy: 0.0, masked_turns: 0,
    };
    for ot in turns {
        let t = &ot.turn;
        if !t.counts() {
            st.masked_turns += 1;
            continue;
        }
        t.validate(d)?;
        if beta > 0.0 && t.bare_h.is_none() {
            return Err(LossError::BareMissing);
        }
        let n = t.completion_len();
        if let Some(m) = ot.mask {
            if m.len() != n {
                return Err(LossError::Shape(format!("mask {} is not its {n} tokens", m.len())));
            }
        }
        match ot.teacher {
            Teacher::Tokens(lt) => {
                if lt.len() != n {
                    return Err(LossError::Shape(format!("teacher scores {} are not its {n} tokens", lt.len())));
                }
                if lt.iter().any(|x| !x.is_finite()) {
                    return Err(LossError::NonFinite("a teacher log-prob"));
                }
            }
            Teacher::Segments(segs) => {
                for (pos, lt) in segs {
                    if !lt.is_finite() {
                        return Err(LossError::NonFinite("a teacher segment log-prob"));
                    }
                    if pos.iter().any(|&p| p >= n) {
                        return Err(LossError::Shape("a segment names a position past its completion".into()));
                    }
                }
            }
        }
        if let Some(&id) = t.completion_ids().iter().find(|&&i| i as usize >= head.vocab()) {
            return Err(LossError::Id { id, vocab: head.vocab() });
        }
    }
    // pass 1: its log p on its own tokens, and with it each token's clamped advantage (detached)
    let mut seen: Vec<(usize, Vec<f32>)> = Vec::new();
    let (mut num, mut adv_sum, mut ent_sum) = (0.0f64, 0.0f64, 0.0f64);
    for (i, ot) in turns.iter().enumerate().filter(|(_, o)| o.turn.counts()) {
        let t = &ot.turn;
        let bare = t.anchor_h(beta, d);
        let terms = head_terms(head, t.completion_h(d), t.completion_ids(), bare, chunk)?;
        let mut adv = match ot.teacher {
            Teacher::Tokens(lt) => lt.iter().zip(&terms.lp).map(|(&b, &a)| clamped_advantage(b, a)).collect::<Vec<_>>(),
            Teacher::Segments(segs) => segment_advantage(&terms.lp, segs),
        };
        for (j, a) in adv.iter_mut().enumerate() {
            if ot.mask.is_none_or(|m| m[j]) {
                st.scored += 1;
                st.lifted += (*a > 0.0) as usize;
                adv_sum += *a as f64;
                num -= *a as f64 * terms.lp[j] as f64;
            } else {
                *a = 0.0;
            }
        }
        st.tokens += adv.len();
        st.kl_sum += terms.kl_sum.unwrap_or(0.0);
        ent_sum += terms.entropy_sum;
        seen.push((i, adv));
    }
    if st.tokens == 0 {
        return Ok(st);
    }
    let (n_scored, nk) = (st.scored.max(1) as f64, st.tokens as f64);
    st.distill = num / n_scored;
    st.adv_mean = adv_sum / n_scored;
    st.kl_mean = st.kl_sum / nk;
    st.entropy = ent_sum / nk;
    st.loss = st.distill + beta as f64 * st.kl_mean;
    // pass 2: one backward per segment; coef on log p is -adv / N, never above zero
    for (i, adv) in seen {
        let t = &turns[i].turn;
        let bare = t.anchor_h(beta, d);
        let coef_lp: Vec<f32> = adv.iter().map(|&a| (-(a as f64) / n_scored) as f32).collect();
        let coef_kl = vec![if beta > 0.0 { (beta as f64 / nk) as f32 } else { 0.0 }; adv.len()];
        let dh = head_backward(head, t.completion_h(d), t.completion_ids(), bare, &coef_lp, &coef_kl, chunk, None)?;
        sink(i, t.lift(&dh, d));
    }
    Ok(st)
}
