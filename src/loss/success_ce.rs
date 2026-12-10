//! The success-only teach (R7a, ruled (a) and (b), design note): cross-entropy on its own winning turns.
//!
//! ```text
//!   loss = sum_rows w * sum_tokens(-log p(y_t)) / (sum_rows w * tokens)  +  beta * KL(it || its bare self) per token
//! ```
//!
//! * a row is one successful draw of the model's, weighted by its graded success `w` in [0, 1] (Runtime: a verified done 1.0, a
//!   judge-only done 0.7, a turn kept without rewind 0.5; the Runner's partial credit). `w = 0` is dropped, never trained.
//!   A `w` below 0, above 1 or not a number is REFUSED, never clamped into range: the whole step refuses and trains nothing.
//! * its failed turns never reach this module (they feed the gap tracker, R26), so there is no negative weight to give them.
//! * only the tokens it wrote are in the loss (R1): system, user, tool results and the help that got it there are context
//!   (ruling (b): the help is part of the trained context, never part of the loss). See `Turn`.
//! * ONE mean over the step's weighted tokens: the denominator is `sum w * tokens` over every admitted whole turn of the
//!   step, so a long row does not outvote a short one per token and a half-weight row teaches half as hard.
//! * the KL anchor is a per-token mean over the same admitted tokens, unweighted, as the Python reference carries it
//!   (`bare_sum / bare_n`): the restraint toward its bare self is the same on every token it wrote.
//! * a turn that did not end whole (finish != stop) is masked whole, counted, never patched (R1; Python `mask_truncated`).
//! * all rows dropped is a STILL step: nothing trains, nothing backward, and the stats say so.

use super::head::{head_backward, head_terms, LmHead};
use super::turn::Turn;
use super::LossError;

/// one successful row: its graded success and the turns of the model's it carries (each whole, each with its context)
#[derive(Debug, Clone, Copy)]
pub struct SuccessRow<'a> {
    pub w: f32,
    pub turns: &'a [Turn<'a>],
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Admit {
    /// w = 0: dropped, never trained
    Dropped,
    /// w in (0, 1]: trained at this weight
    Weighted(f32),
}

/// what a step will train, known before any forward (the denominators come from token counts alone)
#[derive(Debug, Clone, PartialEq)]
pub struct SuccessPlan {
    pub admit: Vec<Admit>,
    /// sum over admitted rows of w * (tokens it wrote in its whole turns): the one mean's denominator
    pub weighted_tokens: f64,
    /// tokens it wrote in admitted whole turns: the KL's denominator
    pub tokens: usize,
    pub dropped_rows: usize,
    pub masked_turns: usize,
}

impl SuccessPlan {
    /// nothing to train: every row dropped, or no whole turn left
    pub fn still(&self) -> bool {
        self.tokens == 0
    }
}

/// admit each row by its weight (refusing any weight outside [0, 1]) and count what the step will train
pub fn plan_success_step(rows: &[SuccessRow]) -> Result<SuccessPlan, LossError> {
    let mut plan = SuccessPlan { admit: Vec::with_capacity(rows.len()), weighted_tokens: 0.0, tokens: 0, dropped_rows: 0, masked_turns: 0 };
    for (i, r) in rows.iter().enumerate() {
        if r.w.is_nan() || r.w < 0.0 || r.w > 1.0 {
            return Err(LossError::Weight { row: i, w: r.w });
        }
    }
    for r in rows {
        if r.w == 0.0 {
            plan.admit.push(Admit::Dropped);
            plan.dropped_rows += 1;
            continue;
        }
        plan.admit.push(Admit::Weighted(r.w));
        for t in r.turns {
            if t.counts() {
                plan.tokens += t.completion_len();
                plan.weighted_tokens += r.w as f64 * t.completion_len() as f64;
            } else {
                plan.masked_turns += 1;
            }
        }
    }
    Ok(plan)
}

#[derive(Debug, Clone, PartialEq)]
pub struct SuccessStats {
    pub plan: SuccessPlan,
    /// the step's loss: ce + beta * kl_mean
    pub loss: f64,
    /// sum w * sum(-log p) / weighted_tokens
    pub ce: f64,
    /// KL(it || bare) summed over the trained tokens, and its per-token mean
    pub kl_sum: f64,
    pub kl_mean: f64,
    /// its mean entropy over the trained tokens (a read, never in the loss)
    pub entropy: f64,
}

/// One step of the success-only teach. `sink(row, turn, dh)` receives each trained turn's gradient on its whole hidden
/// states ([total, d], exactly 0 on every context row): the tape's backward takes it as its seed, one segment at a time,
/// and frees that segment's graph before the next (R10). Nothing is sunk when the step is refused or still.
pub fn success_ce_step(
    head: &LmHead,
    rows: &[SuccessRow],
    beta: f32,
    chunk: usize,
    sink: &mut dyn FnMut(usize, usize, Vec<f32>),
) -> Result<SuccessStats, LossError> {
    if !(beta.is_finite() && beta >= 0.0) {
        return Err(LossError::Shape(format!("beta {beta} is not a number from 0")));
    }
    let plan = plan_success_step(rows)?;
    let d = head.d();
    for (r, a) in rows.iter().zip(&plan.admit) {
        if matches!(a, Admit::Dropped) {
            continue;
        }
        for t in r.turns.iter().filter(|t| t.counts()) {
            t.validate(d)?;
            if beta > 0.0 && t.bare_h.is_none() {
                return Err(LossError::BareMissing);
            }
            if let Some(&id) = t.completion_ids().iter().find(|&&i| i as usize >= head.vocab()) {
                return Err(LossError::Id { id, vocab: head.vocab() });
            }
        }
    }
    let mut st = SuccessStats { plan, loss: 0.0, ce: 0.0, kl_sum: 0.0, kl_mean: 0.0, entropy: 0.0 };
    if st.plan.still() {
        return Ok(st);
    }
    let (dw, nk) = (st.plan.weighted_tokens, st.plan.tokens as f64);
    let (mut ce_sum, mut ent_sum) = (0.0f64, 0.0f64);
    for (ri, (r, a)) in rows.iter().zip(st.plan.admit.clone()).enumerate() {
        let Admit::Weighted(w) = a else { continue };
        for (ti, t) in r.turns.iter().enumerate().filter(|(_, t)| t.counts()) {
            let (h, ids) = (t.completion_h(d), t.completion_ids());
            let bare = t.anchor_h(beta, d);
            let terms = head_terms(head, h, ids, bare, chunk)?;
            ce_sum += w as f64 * terms.lp.iter().map(|&x| -(x as f64)).sum::<f64>();
            st.kl_sum += terms.kl_sum.unwrap_or(0.0);
            ent_sum += terms.entropy_sum;
            let n = ids.len();
            let coef_lp = vec![(-(w as f64) / dw) as f32; n];
            let coef_kl = vec![if beta > 0.0 { (beta as f64 / nk) as f32 } else { 0.0 }; n];
            let dh = head_backward(head, h, ids, bare, &coef_lp, &coef_kl, chunk, None)?;
            sink(ri, ti, t.lift(&dh, d));
        }
    }
    st.ce = ce_sum / dw;
    st.kl_mean = st.kl_sum / nk;
    st.entropy = ent_sum / nk;
    st.loss = st.ce + beta as f64 * st.kl_mean;
    Ok(st)
}
