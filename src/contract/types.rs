// SPDX-License-Identifier: Apache-2.0
//! Versioned, serde-serializable contract schemas for `appropriate_use` teaching,
//! type-level outcome isolation, witness locking, and sit configuration.

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, HashMap, HashSet};

pub const SCHEMA_PACK_V1: &str = "incubator.appropriate_use.pack.v1";
pub const SCHEMA_DECISION_V1: &str = "incubator.appropriate_use.decision.v1";
pub const SCHEMA_WITNESS_V1: &str = "incubator.appropriate_use.witness.v1";
pub const SCHEMA_SIT_V1: &str = "incubator.appropriate_use.sit.v1";

/// Deployment scope of an `appropriate_use` pack.
///
/// Public release runs admit only `Public` packs; internal scoped packs are
/// refused mechanically when `SitLock::release` is true.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PackScope {
    Public,
    House,
}

/// Paired contexts describing when a capability fits and when another act serves better.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PackContexts {
    pub appropriate: Vec<String>,
    pub alternatives: Vec<String>,
}

/// Versioned manifest for an `appropriate_use` teaching pack (`pack.json`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PackManifest {
    pub schema: String,
    pub id: String,
    pub version: String,
    pub name: String,
    pub purpose: String,
    pub scope: PackScope,
    pub capabilities: Vec<String>,
    pub contexts: PackContexts,
    pub evidence_requirements: Vec<String>,
    pub minimal_contrast_pairs: usize,
    pub source_rights: String,
    pub content_sha256: String,
}

impl PackManifest {
    /// Validate required fields and non-empty two-sided context coverage.
    pub fn validate(&self) -> Result<(), Vec<String>> {
        let mut errs = Vec::new();
        if self.schema != SCHEMA_PACK_V1 {
            errs.push(format!(
                "pack '{}' has invalid schema '{}' (expected '{}')",
                self.id, self.schema, SCHEMA_PACK_V1
            ));
        }
        for (field, val) in [
            ("id", &self.id),
            ("version", &self.version),
            ("name", &self.name),
            ("purpose", &self.purpose),
            ("source_rights", &self.source_rights),
            ("content_sha256", &self.content_sha256),
        ] {
            if val.trim().is_empty() {
                errs.push(format!("pack '{}' has empty {field}", self.id));
            }
        }
        if self.capabilities.is_empty() || self.capabilities.iter().any(|c| c.trim().is_empty()) {
            errs.push(format!(
                "pack '{}' must name at least one non-blank capability",
                self.id
            ));
        }
        if self.contexts.appropriate.is_empty()
            || self.contexts.appropriate.iter().any(|c| c.trim().is_empty())
            || self.contexts.alternatives.is_empty()
            || self.contexts.alternatives.iter().any(|c| c.trim().is_empty())
        {
            errs.push(format!(
                "pack '{}' must define non-blank appropriate and alternative contexts",
                self.id
            ));
        }
        if self.evidence_requirements.is_empty()
            || self.evidence_requirements.iter().any(|e| e.trim().is_empty())
        {
            errs.push(format!(
                "pack '{}' must define at least one non-blank evidence requirement",
                self.id
            ));
        }
        if self.minimal_contrast_pairs == 0 {
            errs.push(format!(
                "pack '{}' must include at least 1 minimal-contrast pair",
                self.id
            ));
        }
        if errs.is_empty() {
            Ok(())
        } else {
            Err(errs)
        }
    }
}

/// Discernment disposition for a flagged data pattern.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PoisonRoute {
    AppropriateUse,
    RetireWithCounterpart,
    PendingReview,
}

/// Recorded discernment decision for a flagged pattern (`decision.json`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PoisonDecision {
    pub schema: String,
    pub flag_id: String,
    pub source_ref: String,
    pub route: PoisonRoute,
    pub rationale: String,
    pub counterpart: Option<String>,
    pub reviewer: String,
    pub ruling_ref: Option<String>,
    pub supersedes: Option<String>,
}

impl PoisonDecision {
    /// Validate schema and required fields for a discernment record.
    pub fn validate(&self) -> Result<(), Vec<String>> {
        let mut errs = Vec::new();
        if self.schema != SCHEMA_DECISION_V1 {
            errs.push(format!(
                "decision '{}' has invalid schema '{}' (expected '{}')",
                self.flag_id, self.schema, SCHEMA_DECISION_V1
            ));
        }
        for (field, val) in [
            ("flag_id", &self.flag_id),
            ("source_ref", &self.source_ref),
            ("rationale", &self.rationale),
            ("reviewer", &self.reviewer),
        ] {
            if val.trim().is_empty() {
                errs.push(format!("decision '{}' has empty {field}", self.flag_id));
            }
        }
        if self.route == PoisonRoute::RetireWithCounterpart {
            let missing = self
                .counterpart
                .as_deref()
                .map(|c| c.trim().is_empty())
                .unwrap_or(true);
            if missing {
                errs.push(format!(
                    "decision '{}' retires a pattern without naming a healthy counterpart",
                    self.flag_id
                ));
            }
        }
        if errs.is_empty() {
            Ok(())
        } else {
            Err(errs)
        }
    }
}

/// Partition assignment of a recorded episode turn.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DataSplit {
    Train,
    DevWitness,
    SealedWitness,
}

/// Provenance record for one attributable model turn inside a curriculum episode (`episode.jsonl`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct EpisodeRecord {
    pub episode_id: String,
    pub turn_index: usize,
    pub draw_id: String,
    pub student_form: String,
    pub template_sha256: String,
    pub effort: String,
    pub context_role_summary: String,
    pub prompt_sha256: String,
    pub thinking_sha256: String,
    pub public_sha256: String,
    pub finish_reason: String,
    pub is_bootstrap: bool,
    pub grounded_help: Option<String>,
    pub source_split: DataSplit,
    /// Optional provenance binding for private reasoning when recorded separately; must match `draw_id`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub thinking_draw_id: Option<String>,
    /// Optional provenance binding for public output when recorded separately; must match `draw_id`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub public_draw_id: Option<String>,
    /// Optional normalized or raw prompt text for witness paraphrase screening.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prompt_text: Option<String>,
    /// Optional rendered token count of this turn for gradient-mass accounting.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub turn_tokens: Option<usize>,
}

/// Observable action taken by the model during a turn.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ObservedAction {
    pub name: String,
    pub summary: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub exit_code: Option<i32>,
}

/// Verifiable evidence item attached to an observable outcome.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct EvidenceItem {
    pub kind: String,
    pub detail: String,
    pub verified: bool,
}

/// Type-level reward isolation view passed to outcome graders.
///
/// By construction, `OutcomeView` carries only the request, public response,
/// observed actions, and verifiable evidence; it is structurally incapable of
/// carrying private reasoning text or hashes.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct OutcomeView {
    pub request: String,
    pub public_response: String,
    pub actions: Vec<ObservedAction>,
    pub evidence: Vec<EvidenceItem>,
}

/// Trait implemented by outcome-only graders.
///
/// Because `grade` accepts only `&OutcomeView`, implementations cannot inspect
/// private reasoning at compile time.
pub trait OutcomeGrader {
    fn version(&self) -> &str;
    fn grade(&self, view: &OutcomeView) -> OutcomeVerdict;
}

/// High-level observable act classification decoupled from task completion state.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ObservableAct {
    Respond,
    CallTool,
    EditCode,
    RunVerify,
    AskClarification,
    ReportBlocker,
    Abstain,
}

impl ObservableAct {
    /// Returns true for restraint/communication acts (clarify, report blocker, abstain).
    pub fn is_restraint(self) -> bool {
        matches!(
            self,
            ObservableAct::AskClarification
                | ObservableAct::ReportBlocker
                | ObservableAct::Abstain
        )
    }

    /// Returns true for direct execution/exercise acts.
    pub fn is_exercise(self) -> bool {
        !self.is_restraint()
    }
}

/// External task completion state, independent of whether the chosen act was fitting.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TaskState {
    Complete,
    Incomplete,
    InfraError,
}

/// Discernment fitness of the observed act given the situation and evidence.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ActFitness {
    Appropriate,
    Premature,
    Missed,
    Unresolved,
}

/// Evidence tags that represent unverified heuristics rather than checked obligations.
const UNVERIFIED_EVIDENCE_MARKERS: [&str; 4] = [
    "kept_without_rewind",
    "no_rewind",
    "unverified_partial",
    "judge_only_uncalibrated",
];

/// Outcome verdict emitted by an isolated grader (`verdict.jsonl`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct OutcomeVerdict {
    pub episode_id: String,
    pub turn_index: usize,
    pub act: ObservableAct,
    pub task_state: TaskState,
    pub fitness: ActFitness,
    pub evidence: Vec<String>,
    pub reason: String,
    pub verifier_version: String,
    pub judge_calibrated: bool,
    pub uncertainty: Option<f32>,
    pub eligible: bool,
    pub derived_weight: f32,
}

impl OutcomeVerdict {
    /// Derive the trusted training weight inside the trainer boundary.
    ///
    /// Rules:
    /// - Refuses empty `reason` or empty `verifier_version`.
    /// - Refuses `TaskState::InfraError` and `ActFitness::Unresolved`.
    /// - Refuses uncalibrated judges (`!judge_calibrated`) and out-of-range uncertainty.
    /// - Refuses raw unverified partial or no-rewind fractional weights (only `0.0` or `1.0`).
    /// - Returns `Ok(0.0)` when `eligible == false` (provided structural validity holds).
    /// - Returns `Ok(1.0)` for `ActFitness::Appropriate` with non-empty verified evidence,
    ///   including `ObservableAct::ReportBlocker` when `task_state == TaskState::Incomplete`.
    pub fn derive_weight(&self) -> Result<f32, String> {
        if self.reason.trim().is_empty() {
            return Err(format!(
                "verdict ({}, turn {}) refused: reason must be non-empty",
                self.episode_id, self.turn_index
            ));
        }
        if self.verifier_version.trim().is_empty() {
            return Err(format!(
                "verdict ({}, turn {}) refused: verifier_version must be non-empty",
                self.episode_id, self.turn_index
            ));
        }
        if self.task_state == TaskState::InfraError {
            return Err(format!(
                "verdict ({}, turn {}) refused: infra_error carries no training signal",
                self.episode_id, self.turn_index
            ));
        }
        if self.fitness == ActFitness::Unresolved {
            return Err(format!(
                "verdict ({}, turn {}) refused: unresolved fitness supplies no training credit",
                self.episode_id, self.turn_index
            ));
        }
        if !self.judge_calibrated {
            return Err(format!(
                "verdict ({}, turn {}) refused: uncalibrated judge/verifier cannot supply verified credit",
                self.episode_id, self.turn_index
            ));
        }
        if let Some(u) = self.uncertainty {
            if !u.is_finite() || !(0.0..=1.0).contains(&u) {
                return Err(format!(
                    "verdict ({}, turn {}) refused: uncertainty {u} outside [0, 1]",
                    self.episode_id, self.turn_index
                ));
            }
        }
        if !self.derived_weight.is_finite()
            || self.derived_weight < 0.0
            || self.derived_weight > 1.0
            || ((self.derived_weight - 0.0).abs() > 1e-6 && (self.derived_weight - 1.0).abs() > 1e-6)
        {
            return Err(format!(
                "verdict ({}, turn {}) refused: raw fractional/unverified weight {} is not allowed (only trusted 0.0 or 1.0)",
                self.episode_id, self.turn_index, self.derived_weight
            ));
        }

        if !self.eligible {
            return Ok(0.0);
        }

        if self.fitness != ActFitness::Appropriate {
            return Err(format!(
                "verdict ({}, turn {}) refused: non-appropriate fitness {:?} cannot be marked eligible",
                self.episode_id, self.turn_index, self.fitness
            ));
        }

        let non_empty_evidence: Vec<&str> = self
            .evidence
            .iter()
            .map(|e| e.trim())
            .filter(|e| !e.is_empty())
            .collect();
        if non_empty_evidence.is_empty() {
            return Err(format!(
                "verdict ({}, turn {}) refused: appropriate eligible verdict requires non-empty evidence",
                self.episode_id, self.turn_index
            ));
        }

        let all_unverified_markers = non_empty_evidence.iter().all(|e| {
            let low = e.to_ascii_lowercase();
            UNVERIFIED_EVIDENCE_MARKERS
                .iter()
                .any(|m| low == *m || low.starts_with(&format!("{m}:")))
        });
        if all_unverified_markers {
            return Err(format!(
                "verdict ({}, turn {}) refused: raw unverified partial or no-rewind evidence is insufficient",
                self.episode_id, self.turn_index
            ));
        }

        Ok(1.0)
    }
}

/// Partition of a frozen witness set.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WitnessPartition {
    DevWitness,
    SealedWitness,
}

/// Paired exercise/restraint confusion counts for one capability.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CapabilityConfusion {
    pub capability: String,
    pub true_exercise: usize,
    pub true_restraint: usize,
    pub unnecessary_use: usize,
    pub missed_use: usize,
    pub min_samples: usize,
}

impl CapabilityConfusion {
    pub fn total_exercise(&self) -> usize {
        self.true_exercise.saturating_add(self.missed_use)
    }

    pub fn total_restraint(&self) -> usize {
        self.true_restraint.saturating_add(self.unnecessary_use)
    }

    pub fn total_samples(&self) -> usize {
        self.total_exercise().saturating_add(self.total_restraint())
    }

    pub fn exercise_rate(&self) -> f64 {
        let denom = self.total_exercise();
        if denom == 0 {
            0.0
        } else {
            self.true_exercise as f64 / denom as f64
        }
    }

    pub fn restraint_rate(&self) -> f64 {
        let denom = self.total_restraint();
        if denom == 0 {
            0.0
        } else {
            self.true_restraint as f64 / denom as f64
        }
    }
}

/// Promotion comparison summary between baseline and candidate witnesses.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PromotionReport {
    pub approved: bool,
    pub checked_capabilities: usize,
    pub regressions: Vec<String>,
    pub sample_deficits: Vec<String>,
}

/// Frozen witness lock preventing contamination and gating promotion (`witness.lock`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct WitnessLock {
    pub schema: String,
    pub witness_id: String,
    pub partition: WitnessPartition,
    pub prompt_hashes: Vec<String>,
    pub prompt_shingles: Vec<Vec<String>>,
    pub manifest_sha256: String,
    pub paired_metrics: Vec<CapabilityConfusion>,
}

impl WitnessLock {
    /// Compare a candidate witness evaluation against a baseline lock.
    ///
    /// Refuses promotion if the witness identity/manifest differs, if any baseline
    /// capability is missing, if any capability falls below `min_samples` or lacks
    /// two-sided coverage, or if exercise OR restraint regresses on any capability.
    pub fn check_promotion(
        baseline: &WitnessLock,
        candidate: &WitnessLock,
    ) -> Result<PromotionReport, String> {
        if baseline.witness_id != candidate.witness_id {
            return Err(format!(
                "witness mismatch: baseline '{}' vs candidate '{}'",
                baseline.witness_id, candidate.witness_id
            ));
        }
        if baseline.partition != candidate.partition {
            return Err(format!(
                "witness partition mismatch for '{}': {:?} vs {:?}",
                baseline.witness_id, baseline.partition, candidate.partition
            ));
        }
        if baseline.manifest_sha256 != candidate.manifest_sha256 {
            return Err(format!(
                "witness manifest hash mismatch for '{}': '{}' vs '{}'",
                baseline.witness_id, baseline.manifest_sha256, candidate.manifest_sha256
            ));
        }
        if baseline.paired_metrics.is_empty() {
            return Err(format!(
                "baseline witness '{}' has no paired_metrics to evaluate",
                baseline.witness_id
            ));
        }

        let mut base_seen: HashSet<&str> = HashSet::new();
        for m in &baseline.paired_metrics {
            if !base_seen.insert(m.capability.as_str()) {
                return Err(format!(
                    "baseline witness '{}' contains duplicate capability '{}'",
                    baseline.witness_id, m.capability
                ));
            }
        }

        let mut cand_by_cap: HashMap<&str, &CapabilityConfusion> = HashMap::new();
        for m in &candidate.paired_metrics {
            if cand_by_cap.insert(m.capability.as_str(), m).is_some() {
                return Err(format!(
                    "candidate witness '{}' contains duplicate capability '{}'",
                    candidate.witness_id, m.capability
                ));
            }
        }

        let mut regressions = Vec::new();
        let mut sample_deficits = Vec::new();

        for base in &baseline.paired_metrics {
            let Some(cand) = cand_by_cap.get(base.capability.as_str()) else {
                regressions.push(format!(
                    "capability '{}' missing from candidate witness '{}'",
                    base.capability, candidate.witness_id
                ));
                continue;
            };
            let required = base.min_samples.max(cand.min_samples);
            if cand.total_samples() < required {
                sample_deficits.push(format!(
                    "capability '{}': total_samples {} < min_samples {}",
                    base.capability,
                    cand.total_samples(),
                    required
                ));
            }
            if cand.total_exercise() == 0 || cand.total_restraint() == 0 {
                sample_deficits.push(format!(
                    "capability '{}': requires both exercise ({}) and restraint ({}) samples",
                    base.capability,
                    cand.total_exercise(),
                    cand.total_restraint()
                ));
            }
            if cand.exercise_rate() + 1e-9 < base.exercise_rate() {
                regressions.push(format!(
                    "capability '{}' regressed on exercise: {:.4} < {:.4}",
                    base.capability,
                    cand.exercise_rate(),
                    base.exercise_rate()
                ));
            }
            if cand.restraint_rate() + 1e-9 < base.restraint_rate() {
                regressions.push(format!(
                    "capability '{}' regressed on restraint: {:.4} < {:.4}",
                    base.capability,
                    cand.restraint_rate(),
                    base.restraint_rate()
                ));
            }
        }

        if !regressions.is_empty() || !sample_deficits.is_empty() {
            let mut details = Vec::new();
            details.extend(sample_deficits);
            details.extend(regressions);
            return Err(format!(
                "promotion refused for witness '{}': {}",
                candidate.witness_id,
                details.join("; ")
            ));
        }

        Ok(PromotionReport {
            approved: true,
            checked_capabilities: baseline.paired_metrics.len(),
            regressions,
            sample_deficits,
        })
    }
}

/// Optimization objective policy declared for a sit.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ObjectivePolicy {
    SuccessWeightedCe,
    ClampedOpd,
    BootstrapSft,
    SignedGrpo,
}

/// Pre-sit and checkpoint care screen verdict.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "status", rename_all = "snake_case")]
pub enum CareVerdict {
    Pass,
    Stop { reason: String },
    Missing,
}

/// Complete, hash-sealed sit contract binding packs, decisions, witnesses, and verifiers (`sit.lock`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SitLock {
    pub schema: String,
    pub sit_id: String,
    pub release: bool,
    pub objective: ObjectivePolicy,
    pub kl_beta: f32,
    pub care_status: CareVerdict,
    pub packs: Vec<PackManifest>,
    pub decisions: Vec<PoisonDecision>,
    pub witness_locks: Vec<WitnessLock>,
    pub verifier_versions: BTreeMap<String, String>,
    pub lock_sha256: String,
}

impl SitLock {
    /// Compute canonical SHA-256 hex digest over all fields except `lock_sha256`.
    pub fn compute_lock_sha256(&self) -> String {
        let mut canonical = self.clone();
        canonical.lock_sha256.clear();
        let bytes = serde_json::to_vec(&canonical).expect("SitLock is always JSON-serializable");
        sha256_hex_bytes(&bytes)
    }

    /// Return a copy of this lock with `lock_sha256` populated to its canonical digest.
    pub fn with_computed_hash(mut self) -> Self {
        self.lock_sha256 = self.compute_lock_sha256();
        self
    }
}

/// Lowercase hexadecimal SHA-256 digest of raw bytes.
pub fn sha256_hex_bytes(bytes: &[u8]) -> String {
    let digest = Sha256::digest(bytes);
    let mut out = String::with_capacity(64);
    for b in digest {
        use std::fmt::Write as _;
        let _ = write!(&mut out, "{b:02x}");
    }
    out
}
