//! One turn it wrote, as the loss meets it (R1; ruling (b), the help is kept).
//!
//! `ids` is its whole rendered sequence for the turn: the context (system, user, any tool result it did not write, and
//! the injected help that got it there) and then its completion. Only the completion is in the loss: its thinking, its
//! seam, its answer, its close, every structural token of its template. The context is read by its forward as context and
//! by nothing here: the loss slices its completion's positions out of `h`, and no function in this module touches a context
//! token's id or hidden state (a test sets them to NaN and nothing moves).
//!
//! `h` holds its hidden state at every position of `ids`; the hidden state at position t predicts `ids[t + 1]`, so its
//! completion is read from the rows `ctx_len - 1 .. total - 1` (Python: `hidden[len(p) - 1 : total - 1]`).

use super::LossError;

#[derive(Debug, Clone, Copy)]
pub struct Turn<'a> {
    pub ids: &'a [u32],
    /// how many of `ids` are context (at least 1: the completion's first token needs a position before it)
    pub ctx_len: usize,
    /// its hidden states, [ids.len(), d]
    pub h: &'a [f32],
    /// its bare self's hidden states (adapter scale 0), same shape; only read when beta > 0
    pub bare_h: Option<&'a [f32]>,
    /// the turn ended whole (finish == stop). A turn that did not is masked whole, never patched (R1)
    pub whole: bool,
}

impl<'a> Turn<'a> {
    pub fn validate(&self, d: usize) -> Result<(), LossError> {
        if self.ctx_len == 0 || self.ctx_len > self.ids.len() {
            return Err(LossError::Shape(format!("ctx_len {} of {} tokens", self.ctx_len, self.ids.len())));
        }
        if self.h.len() != self.ids.len() * d {
            return Err(LossError::Shape(format!("{} hidden values are not {} positions x {d}", self.h.len(), self.ids.len())));
        }
        if let Some(b) = self.bare_h {
            if b.len() != self.h.len() {
                return Err(LossError::Shape("bare hidden states are not the shape of the model's".into()));
            }
        }
        Ok(())
    }

    /// the tokens it wrote
    pub fn completion_ids(&self) -> &'a [u32] {
        &self.ids[self.ctx_len..]
    }

    pub fn completion_len(&self) -> usize {
        self.ids.len() - self.ctx_len
    }

    /// the hidden states that predict its completion's tokens
    pub fn completion_h(&self, d: usize) -> &'a [f32] {
        &self.h[(self.ctx_len - 1) * d..(self.ids.len() - 1) * d]
    }

    pub fn completion_bare_h(&self, d: usize) -> Option<&'a [f32]> {
        self.bare_h.map(|b| &b[(self.ctx_len - 1) * d..(self.ids.len() - 1) * d])
    }

    /// the bare hidden states the anchor reads: only when beta asks for the KL, so a beta of 0 never reads (or needs) them
    pub(crate) fn anchor_h(&self, beta: f32, d: usize) -> Option<&'a [f32]> {
        if beta > 0.0 {
            self.completion_bare_h(d)
        } else {
            None
        }
    }

    /// put the completion's gradient back where its rows live; every context row (and the last row) gets exactly 0
    pub fn lift(&self, dh_completion: &[f32], d: usize) -> Vec<f32> {
        let mut full = vec![0.0f32; self.ids.len() * d];
        full[(self.ctx_len - 1) * d..(self.ids.len() - 1) * d].copy_from_slice(dh_completion);
        full
    }

    /// does this turn take part: a whole turn with at least one token it wrote
    pub(crate) fn counts(&self) -> bool {
        self.whole && self.completion_len() > 0
    }
}
