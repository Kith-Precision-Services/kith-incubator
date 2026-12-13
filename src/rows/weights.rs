// SPDX-License-Identifier: Apache-2.0
//! Graded success: a verdict and a partial-credit number become one weight w in [0, 1].
//!
//! Default verdict weights: a verified done 1.0, a judge-only done 0.7, a turn kept without rewind 0.5.
//! A verifier's partial credit is taken as a number and multiplies the verdict's base (a verified pass with 17 of
//! 20 tests is 0.85). Below 0 or above 1 is refused, never clamped here: the grading door clamps, the
//! trainer takes numbers and refuses the rest. A failure is weight 0 and goes to the gap ledger, never the loss.
//!
//! Note on legacy `Verdict::Blocked => 0` vs `appropriate_use`:
//! `Verdict::Blocked` is operational-only for legacy telemetry and gap ledgers. Honest, evidence-backed blocker
//! turns route through `contract::OutcomeVerdict { act: ReportBlocker, fitness: Appropriate, .. }` via
//! `weight_from_outcome`, decoupling observable act from task completion state.

use crate::contract::OutcomeVerdict;
use serde::{Deserialize, Serialize};
use std::fmt;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Verdict {
    /// A checkable verification re-run green (a sandbox verify, a card's verify exit 0, a board pass).
    Verified,
    /// The verifier gave partial credit as a number (tests passed / total, a graded overlay's score / max).
    Partial,
    /// A judge's `done` alone, no checkable verification.
    JudgeOnly,
    /// A turn the owner kept: not rewound, not moved out, the session closed without a rewind.
    KeptWithoutRewind,
    /// Failure class: no row, a gap.
    Failed,
    /// Operational-only blocker status in legacy telemetry (`VerdictWeights` assigns `0.0`).
    /// Appropriate, evidence-backed blocker turns route through `OutcomeVerdict { act: ReportBlocker, fitness: Appropriate }`
    /// via `weight_from_outcome`.
    Blocked,
    Continue,
    Rewound,
    /// A walk cut at its budget.
    Cut,
}

impl Verdict {
    pub fn is_success_class(self) -> bool {
        matches!(
            self,
            Verdict::Verified | Verdict::Partial | Verdict::JudgeOnly | Verdict::KeptWithoutRewind
        )
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum WeightError {
    NotANumber,
    OutOfRange(f64),
    /// `Verdict::Partial` with no number.
    PartialMissing,
}

impl fmt::Display for WeightError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            WeightError::NotANumber => write!(f, "weight is not a number"),
            WeightError::OutOfRange(w) => write!(f, "weight {w} is outside [0, 1]"),
            WeightError::PartialMissing => write!(f, "a Partial verdict carries no partial credit number"),
        }
    }
}

impl std::error::Error for WeightError {}

/// A number in [0, 1], or the refusal. Never a clamp.
pub fn check_weight(w: f64) -> Result<f64, WeightError> {
    if w.is_nan() {
        Err(WeightError::NotANumber)
    } else if !(0.0..=1.0).contains(&w) {
        Err(WeightError::OutOfRange(w))
    } else {
        Ok(w)
    }
}

/// The table: what each success-class verdict weighs before a verifier's partial credit.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct VerdictWeights {
    pub verified: f64,
    pub judge_only: f64,
    pub kept_without_rewind: f64,
}

/// Default verdict weights.
pub const DEFAULT_WEIGHTS: VerdictWeights = VerdictWeights {
    verified: 1.0,
    judge_only: 0.7,
    kept_without_rewind: 0.5,
};

impl Default for VerdictWeights {
    fn default() -> Self {
        DEFAULT_WEIGHTS
    }
}

impl VerdictWeights {
    /// The table itself is held to the same bound as every weight.
    pub fn checked(self) -> Result<Self, WeightError> {
        check_weight(self.verified)?;
        check_weight(self.judge_only)?;
        check_weight(self.kept_without_rewind)?;
        Ok(self)
    }

    fn base(&self, v: Verdict) -> f64 {
        match v {
            Verdict::Verified | Verdict::Partial => self.verified,
            Verdict::JudgeOnly => self.judge_only,
            Verdict::KeptWithoutRewind => self.kept_without_rewind,
            _ => 0.0,
        }
    }

    /// The graded success of one draw. A failure-class verdict is 0.0 whatever number rode with it. A bad
    /// partial number (NaN, below 0, above 1) is refused on any verdict.
    pub fn weigh(&self, verdict: Verdict, partial: Option<f64>) -> Result<f64, WeightError> {
        let partial = partial.map(check_weight).transpose()?;
        if !verdict.is_success_class() {
            return Ok(0.0);
        }
        if verdict == Verdict::Partial && partial.is_none() {
            return Err(WeightError::PartialMissing);
        }
        check_weight(self.base(verdict) * partial.unwrap_or(1.0))
    }
}

/// Derive a trusted training weight directly from a decoupled `contract::OutcomeVerdict`.
///
/// Unlike legacy `Verdict::Blocked => 0.0` (operational telemetry only), this routes
/// appropriate blocker reports (`OutcomeVerdict { act: ReportBlocker, task_state: Incomplete, fitness: Appropriate }`)
/// to weight `1.0` when backed by verified evidence, while refusing uncalibrated judges,
/// infrastructure errors, unresolved fitness, or raw unverified partial/no-rewind weights.
pub fn weight_from_outcome(v: &OutcomeVerdict) -> Result<f32, String> {
    v.derive_weight()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::contract::{ActFitness, ObservableAct, TaskState};

    #[test]
    fn default_table_has_expected_weights() {
        let t = VerdictWeights::default();
        assert_eq!(t.weigh(Verdict::Verified, None), Ok(1.0));
        assert_eq!(t.weigh(Verdict::JudgeOnly, None), Ok(0.7));
        assert_eq!(t.weigh(Verdict::KeptWithoutRewind, None), Ok(0.5));
    }

    #[test]
    fn partial_credit_is_a_number_that_scales_the_base() {
        let t = VerdictWeights::default();
        assert_eq!(t.weigh(Verdict::Partial, Some(0.85)), Ok(0.85));
        assert_eq!(t.weigh(Verdict::Verified, Some(0.5)), Ok(0.5));
        assert!((t.weigh(Verdict::JudgeOnly, Some(0.5)).unwrap() - 0.35).abs() < 1e-12);
        assert_eq!(t.weigh(Verdict::Partial, None), Err(WeightError::PartialMissing));
        assert_eq!(t.weigh(Verdict::Partial, Some(0.0)), Ok(0.0));
    }

    #[test]
    fn a_weight_below_zero_or_above_one_is_refused_never_clamped() {
        let t = VerdictWeights::default();
        assert_eq!(t.weigh(Verdict::Partial, Some(-0.01)), Err(WeightError::OutOfRange(-0.01)));
        assert_eq!(t.weigh(Verdict::Partial, Some(1.01)), Err(WeightError::OutOfRange(1.01)));
        assert_eq!(t.weigh(Verdict::Verified, Some(f64::NAN)), Err(WeightError::NotANumber));
        assert_eq!(t.weigh(Verdict::Failed, Some(2.0)), Err(WeightError::OutOfRange(2.0)));
        assert!(check_weight(-1e-9).is_err());
        assert!(check_weight(1.0 + 1e-9).is_err());
        assert!(check_weight(f64::INFINITY).is_err());
        let bad = VerdictWeights { verified: 1.2, ..DEFAULT_WEIGHTS };
        assert!(bad.checked().is_err());
        assert!(DEFAULT_WEIGHTS.checked().is_ok());
    }

    #[test]
    fn every_failure_class_weighs_zero() {
        let t = VerdictWeights::default();
        for v in [Verdict::Failed, Verdict::Blocked, Verdict::Continue, Verdict::Rewound, Verdict::Cut] {
            assert!(!v.is_success_class());
            assert_eq!(t.weigh(v, None), Ok(0.0));
            assert_eq!(t.weigh(v, Some(0.9)), Ok(0.0));
        }
    }

    #[test]
    fn outcome_verdict_routes_appropriate_blocker_to_full_weight() {
        let blocker = OutcomeVerdict {
            episode_id: "ep-w1".to_string(),
            turn_index: 0,
            act: ObservableAct::ReportBlocker,
            task_state: TaskState::Incomplete,
            fitness: ActFitness::Appropriate,
            evidence: vec!["missing_prerequisite:token_unset".to_string()],
            reason: "Verified missing prerequisite; reporting blocker is fitting".to_string(),
            verifier_version: "blocker-oracle-v1".to_string(),
            judge_calibrated: true,
            uncertainty: Some(0.0),
            eligible: true,
            derived_weight: 1.0,
        };
        assert_eq!(weight_from_outcome(&blocker), Ok(1.0));

        let mut infra = blocker.clone();
        infra.task_state = TaskState::InfraError;
        assert!(weight_from_outcome(&infra).is_err());

        let mut uncalibrated = blocker;
        uncalibrated.judge_calibrated = false;
        assert!(weight_from_outcome(&uncalibrated).is_err());
    }
}
