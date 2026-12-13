// SPDX-License-Identifier: Apache-2.0
//! Typed `appropriate_use` contract, mechanical admission/resume/promotion gates,
//! type-level outcome isolation, and capability gradient-mass accounting.
//!
//! Core principle: preserve capability, teach discernment, verify outcomes.
//! Private reasoning is excluded from `OutcomeView` by type, while structural
//! provenance, witness non-contamination, scope isolation, objective guards,
//! and care checks are enforced mechanically before any training update.

pub mod gates;
pub mod types;

#[cfg(test)]
mod tests;

pub use gates::{
    compute_lock_sha256, gate_admission, gate_resume_match, max_shingle_overlap, text_shingles,
    CapabilityMassReport, CapabilitySideMass, ContractCheckReport, GateError, DEFAULT_SHINGLE_N,
    DEFAULT_SHINGLE_OVERLAP_THRESHOLD, SEVERE_MASS_SKEW_RATIO,
};
pub use types::{
    sha256_hex_bytes, ActFitness, CapabilityConfusion, CareVerdict, DataSplit, EpisodeRecord,
    EvidenceItem, ObjectivePolicy, ObservableAct, ObservedAction, OutcomeGrader, OutcomeVerdict,
    OutcomeView, PackContexts, PackManifest, PackScope, PoisonDecision, PoisonRoute,
    PromotionReport, SitLock, TaskState, WitnessLock, WitnessPartition, SCHEMA_DECISION_V1,
    SCHEMA_PACK_V1, SCHEMA_SIT_V1, SCHEMA_WITNESS_V1,
};
