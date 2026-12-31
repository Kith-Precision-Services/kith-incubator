//! The losses.
//!
//! ```text
//!   head ........ head_terms / head_backward: its lm_head and softcap read a chunk of positions at a time (512 by
//!                 default), giving log p, the bare KL and its entropy. No [T, V] is ever kept: a chunk's logits live
//!                 only while the chunk is read, and the backward recomputes them.
//!   turn ........ one turn it wrote: system + user + any help are CONTEXT, only its written tokens are in the loss.
//!   success_ce .. THE teach: cross-entropy on its own winning turns, each row weighted by graded success w in
//!                 [0, 1]; w = 0 dropped; anything outside [0, 1] refused; one mean over the step's weighted tokens;
//!                 + beta * KL to its bare self.
//!   opd ......... the on-policy door, CLAMPED AT ZERO: adv_t =
//!                 max(log pT - log pS, 0), detached; it lifts its token only where the teacher believes it more than it
//!                 does and never pushes one down. There is no option to unclamp it.
//!   navier_torus  self-similar Navier-Onsager selector loss, Lagrange exterior 2-form bivector loop vorticity,
//!                 Alpöge-Buckmaster shifted cell weights (|m| + 1/2)^2, and 5-irrational Weyl-Klein / Williams-DNA
//!                 torus schedules; returns w in [0, 1] for SuccessRow and sparse option-only dh over LmHead.
//!   reference ... the whole-vocabulary f64 witnesses the tests read against (the Python door's hand references).
//! ```
//!
//! NOT BUILT, on purpose: the signed GRPO loss with its group advantage `(r - mean) / (std + 1e-4)` (its push-down of
//! weaker draws is the shape we do not build, neither signed nor clipped), and `support_loss` (the exact reverse KL over the
//! teacher's top-k: mode-seeking, an avoidance by construction; it does not fit the clamped door). Both stay read in
//! as what today's Python does, never a gate this module reproduces.
//!
//! The seam to the tape: every function here takes its hidden states at the positions that predict its tokens and
//! hands back `dh`, the gradient of the step's loss on those hidden states. The trainer's backward takes `dh` as its seed,
//! one segment at a time, and frees that segment's graph before the next ("one backward per segment").

pub mod head;
pub mod navier_torus;
pub mod opd;
pub mod reference;
pub mod solospec;
pub mod success_ce;
pub mod turn;

#[cfg(test)]
mod fixtures;
#[cfg(test)]
mod lean_tests;
#[cfg(test)]
mod opd_tests;
#[cfg(test)]
mod success_ce_tests;
#[cfg(test)]
mod witness;

pub use head::{head_backward, head_terms, HeadTerms, LmHead, DEFAULT_CHUNK};
pub use navier_torus::{
    align_permuted_to_canonical, alpoge_buckmaster_shifted_cell_weights, bivector_loop_vorticity,
    bivector_loop_vorticity_and_grad, cole_hopf_vorticity_damping, embed_selector_grad_into_vocab,
    invert_option_permutation, kronecker_torus_point, loop_trajectory_vorticity_loss_and_grad,
    navier_self_similar_backward, navier_self_similar_normalize, navier_torus_hidden_pair_step,
    navier_torus_pair_step, tropical_min_plus_envelope, weyl_klein_option_permutation,
    LoopTrajectoryVorticityOut, NavierHiddenStepOut, NavierTorusConfig, NavierTorusPairOut,
    TropicalEnvelopeOut, B_DNA_GROOVE, DEFAULT_FLIP_MARGIN_TARGET, DEFAULT_NAVIER_EPS0,
    DEFAULT_ONSAGER_GAMMA, DEFAULT_VORTICITY_EPS, FRAC_E, FRAC_PI, FRAC_SQRT2, FRAC_SQRT3,
    OMEGA_KPS, PHI_INV2, WILLIAMS_DNA_4X4,
};
pub use opd::{clamped_advantage, opd_sampled_step, segment_advantage, OpdStats, OpdTurn, Teacher};
pub use solospec::{
    accepted_prefix_len, active_positions_from_accepted, softmax_and_log_softmax,
    solospec_loss_and_grad, solospec_loss_and_grad_sparse, solospec_loss_and_hidden_grad,
    solospec_loss_from_logits, total_variation, SoloSpecCeMode, SoloSpecLossConfig,
    SoloSpecLossKind, SoloSpecLossOut, DEFAULT_GAMMA_DECAY, DEFAULT_LAMBDA_CE, DEFAULT_LAMBDA_TV,
};
pub use success_ce::{plan_success_step, success_ce_step, Admit, SuccessPlan, SuccessRow, SuccessStats};
pub use turn::Turn;

use std::fmt;

/// Why a loss call refused. A refusal trains nothing.
#[derive(Debug, Clone, PartialEq)]
pub enum LossError {
    /// a shape or length that does not hold (the message names which)
    Shape(String),
    /// a success weight outside [0, 1], or not a number: refused, never clamped into range
    Weight { row: usize, w: f32 },
    /// beta > 0 asked for the bare KL and no bare hidden states came
    BareMissing,
    /// a token id past its vocabulary
    Id { id: u32, vocab: usize },
    /// a teacher log-prob that is not finite
    NonFinite(&'static str),
}

impl fmt::Display for LossError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            LossError::Shape(m) => write!(f, "shape: {m}"),
            LossError::Weight { row, w } => {
                write!(f, "row {row}: success weight {w} is outside [0, 1]; a weight is never negative and never above one")
            }
            LossError::BareMissing => write!(f, "beta > 0 needs its bare hidden states (adapter scale 0)"),
            LossError::Id { id, vocab } => write!(f, "token id {id} is past its vocabulary ({vocab})"),
            LossError::NonFinite(w) => write!(f, "{w} is not finite"),
        }
    }
}

impl std::error::Error for LossError {}
