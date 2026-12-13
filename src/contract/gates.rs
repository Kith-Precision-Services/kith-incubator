// SPDX-License-Identifier: Apache-2.0
//! Mechanical gates for the `appropriate_use` contract:
//! - Admission gate (care, scope, poison disposition, witness non-contamination,
//!   provenance/anti-grafting, objective/KL policy, verifier pins).
//! - Resume immutability gate (verifier versions, pack hashes, witness manifests, lock digest).
//! - Capability gradient-mass accounting (exercise vs restraint, per-turn and per-token).

use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::fmt;

use super::types::{
    sha256_hex_bytes, CareVerdict, DataSplit, EpisodeRecord, ObjectivePolicy, OutcomeVerdict,
    PackScope, PoisonRoute, SitLock, SCHEMA_SIT_V1, SCHEMA_WITNESS_V1,
};

/// Default n-gram width for normalized text shingling.
pub const DEFAULT_SHINGLE_N: usize = 6;

/// Containment overlap threshold above which a prompt or retrieval snippet is refused as a witness leak.
pub const DEFAULT_SHINGLE_OVERLAP_THRESHOLD: f64 = 0.5;

/// Ratio threshold above which per-token gradient mass between exercise and restraint is flagged as severely skewed.
pub const SEVERE_MASS_SKEW_RATIO: f64 = 5.0;

/// SHA-256 digest of an empty byte slice (`""`), used to reject zero-thinking or empty outputs.
const EMPTY_SHA256: &str = "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855";

/// Structured error returned by contract gate checks.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct GateError {
    pub violations: Vec<String>,
}

impl fmt::Display for GateError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.violations.join("; "))
    }
}

impl std::error::Error for GateError {}

/// Compute canonical SHA-256 hex digest of a `SitLock` (excluding its own `lock_sha256` field).
pub fn compute_lock_sha256(sit: &SitLock) -> String {
    sit.compute_lock_sha256()
}

/// Normalize text into lowercase alphanumeric word tokens and emit sliding `n`-gram shingles.
///
/// If the normalized token count is between `1` and `n - 1`, emits a single shingle covering
/// all tokens so short witness prompts remain protected.
pub fn text_shingles(text: &str, n: usize) -> Vec<String> {
    let width = n.max(1);
    let tokens: Vec<String> = text
        .split(|c: char| !c.is_alphanumeric())
        .filter(|s| !s.is_empty())
        .map(|s| s.to_lowercase())
        .collect();
    if tokens.is_empty() {
        return Vec::new();
    }
    if tokens.len() < width {
        return vec![tokens.join(" ")];
    }
    tokens.windows(width).map(|w| w.join(" ")).collect()
}

/// Compute the maximum containment overlap `|A ∩ B| / min(|A|, |B|)` between `candidate`
/// shingles and any shingle sequence in `witness_entries`.
///
/// Containment overlap catches both direct paraphrases and witness prompts embedded inside
/// longer retrieval chunks.
pub fn max_shingle_overlap(candidate: &[String], witness_entries: &[Vec<String>]) -> f64 {
    if candidate.is_empty() || witness_entries.is_empty() {
        return 0.0;
    }
    let cand_set: HashSet<&str> = candidate.iter().map(|s| s.as_str()).collect();
    if cand_set.is_empty() {
        return 0.0;
    }
    let mut best = 0.0_f64;
    for entry in witness_entries {
        if entry.is_empty() {
            continue;
        }
        let wit_set: HashSet<&str> = entry.iter().map(|s| s.as_str()).collect();
        let denom = cand_set.len().min(wit_set.len());
        if denom == 0 {
            continue;
        }
        let inter = cand_set.intersection(&wit_set).count();
        let score = inter as f64 / denom as f64;
        if score > best {
            best = score;
        }
    }
    best
}

fn verifier_version_is_pinned(pins: &BTreeMap<String, String>, version: &str) -> bool {
    pins.iter()
        .any(|(name, pinned)| pinned == version || format!("{name}@{pinned}") == version)
}

/// Mechanical admission gate for a sit contract, its episodes, verdicts, and retrieval texts.
///
/// Collects every violation so callers receive a complete diagnostic list rather than failing
/// only on the first error.
pub fn gate_admission(
    sit: &SitLock,
    episodes: &[EpisodeRecord],
    verdicts: &[OutcomeVerdict],
    retrieval_texts: &[String],
) -> Result<(), Vec<String>> {
    let mut violations = Vec::new();

    // 1. Care check outranks every pack, reward, and witness score.
    match &sit.care_status {
        CareVerdict::Pass => {}
        CareVerdict::Missing => {
            violations.push("CARE_STOP: care_status is missing; cannot admit sit".to_string());
        }
        CareVerdict::Stop { reason } => {
            violations.push(format!("CARE_STOP: {reason}"));
        }
    }

    // 2. SitLock schema and seal integrity.
    if sit.schema != SCHEMA_SIT_V1 {
        violations.push(format!(
            "sit '{}' has invalid schema '{}' (expected '{}')",
            sit.sit_id, sit.schema, SCHEMA_SIT_V1
        ));
    }
    if sit.sit_id.trim().is_empty() {
        violations.push("sit_id must be non-empty".to_string());
    }
    let expected_lock_sha = sit.compute_lock_sha256();
    if sit.lock_sha256.trim().is_empty() || sit.lock_sha256 != expected_lock_sha {
        violations.push(format!(
            "sit.lock hash mismatch: recorded '{}', computed '{}'",
            sit.lock_sha256, expected_lock_sha
        ));
    }

    // 3. Pack validation, duplicate ID rejection, and public release scope isolation.
    let mut seen_pack_ids: HashSet<&str> = HashSet::new();
    for pack in &sit.packs {
        if !seen_pack_ids.insert(pack.id.as_str()) {
            violations.push(format!(
                "sit '{}' contains duplicate pack id '{}'",
                sit.sit_id, pack.id
            ));
        }
        if let Err(mut errs) = pack.validate() {
            violations.append(&mut errs);
        }
        if sit.release && pack.scope == PackScope::House {
            violations.push(format!(
                "release sit '{}' refuses internal-scoped pack '{}' (scope=house)",
                sit.sit_id, pack.id
            ));
        }
    }

    // 4. Poison disposition gate: unresolved reviews cannot enter training.
    for decision in &sit.decisions {
        if let Err(mut errs) = decision.validate() {
            violations.append(&mut errs);
        }
        if decision.route == PoisonRoute::PendingReview {
            violations.push(format!(
                "poison decision '{}' is pending_review and cannot enter training",
                decision.flag_id
            ));
        }
    }

    // 5. Objective policy and KL anchoring.
    if sit.objective == ObjectivePolicy::SignedGrpo {
        violations.push(
            "objective signed_grpo is refused under success-only policy (signed group-centered push-down forbidden)"
                .to_string(),
        );
    }
    if !sit.kl_beta.is_finite() {
        violations.push("kl_beta must be a finite number".to_string());
    } else if sit.objective == ObjectivePolicy::BootstrapSft {
        if sit.kl_beta < 0.0 {
            violations.push(format!(
                "kl_beta {} must be >= 0.0 for bootstrap_sft",
                sit.kl_beta
            ));
        }
    } else if sit.kl_beta <= 0.0 {
        violations.push(format!(
            "kl_beta {} must be > 0.0 for objective {:?}",
            sit.kl_beta, sit.objective
        ));
    }

    // 6. Witness lock validation, duplicate ID rejection, and normalized hash/shingle indexing.
    let mut seen_witness_ids: HashSet<&str> = HashSet::new();
    let mut witness_hashes: HashSet<String> = HashSet::new();
    for wl in &sit.witness_locks {
        if !wl.witness_id.trim().is_empty() && !seen_witness_ids.insert(wl.witness_id.as_str()) {
            violations.push(format!(
                "sit '{}' contains duplicate witness_id '{}'",
                sit.sit_id, wl.witness_id
            ));
        }
        if wl.schema != SCHEMA_WITNESS_V1 {
            violations.push(format!(
                "witness '{}' has invalid schema '{}' (expected '{}')",
                wl.witness_id, wl.schema, SCHEMA_WITNESS_V1
            ));
        }
        if wl.witness_id.trim().is_empty() {
            violations.push("witness_id must be non-empty".to_string());
        }
        if wl.manifest_sha256.trim().is_empty() {
            violations.push(format!(
                "witness '{}' has empty manifest_sha256",
                wl.witness_id
            ));
        }
        for h in &wl.prompt_hashes {
            let norm = h.trim().to_ascii_lowercase();
            if !norm.is_empty() {
                witness_hashes.insert(norm);
            }
        }
    }

    // Screen retrieval texts for exact hash or paraphrase shingle overlap against every witness lock.
    for (idx, text) in retrieval_texts.iter().enumerate() {
        let text_hash = sha256_hex_bytes(text.as_bytes());
        if witness_hashes.contains(text_hash.as_str()) {
            violations.push(format!(
                "witness contamination: retrieval[{idx}] matches a locked witness prompt_sha256"
            ));
        }
        let cand_shingles = text_shingles(text, DEFAULT_SHINGLE_N);
        for wl in &sit.witness_locks {
            let overlap = max_shingle_overlap(&cand_shingles, &wl.prompt_shingles);
            if overlap >= DEFAULT_SHINGLE_OVERLAP_THRESHOLD {
                violations.push(format!(
                    "witness paraphrase contamination: retrieval[{idx}] overlaps witness '{}' ({:.2} >= {:.2})",
                    wl.witness_id, overlap, DEFAULT_SHINGLE_OVERLAP_THRESHOLD
                ));
            }
        }
    }

    // 7. Episode provenance, split, completeness, bootstrap boundary, anti-grafting, and witness screening.
    let mut episode_index: HashMap<(&str, usize), &EpisodeRecord> = HashMap::new();
    // Maps normalized thinking_sha256 -> (draw_id, normalized public_sha256) to detect spliced reasoning.
    let mut thinking_provenance: HashMap<String, (&str, String)> = HashMap::new();

    for ep in episodes {
        let key = (ep.episode_id.as_str(), ep.turn_index);
        if episode_index.insert(key, ep).is_some() {
            violations.push(format!(
                "duplicate episode turn ({}, turn {})",
                ep.episode_id, ep.turn_index
            ));
        }

        if ep.source_split != DataSplit::Train {
            violations.push(format!(
                "episode ({}, turn {}) has non-train source_split {:?}",
                ep.episode_id, ep.turn_index, ep.source_split
            ));
        }

        for (field, val) in [
            ("episode_id", &ep.episode_id),
            ("draw_id", &ep.draw_id),
            ("student_form", &ep.student_form),
            ("template_sha256", &ep.template_sha256),
            ("prompt_sha256", &ep.prompt_sha256),
            ("thinking_sha256", &ep.thinking_sha256),
            ("public_sha256", &ep.public_sha256),
        ] {
            if val.trim().is_empty() {
                violations.push(format!(
                    "episode ({}, turn {}) missing required {field}",
                    ep.episode_id, ep.turn_index
                ));
            }
        }

        if ep.thinking_sha256.eq_ignore_ascii_case(EMPTY_SHA256) {
            violations.push(format!(
                "episode ({}, turn {}) refused: zero-thinking hash detected",
                ep.episode_id, ep.turn_index
            ));
        }
        if ep.public_sha256.eq_ignore_ascii_case(EMPTY_SHA256) {
            violations.push(format!(
                "episode ({}, turn {}) refused: empty public_sha256 detected",
                ep.episode_id, ep.turn_index
            ));
        }

        if ep.finish_reason != "stop" && ep.finish_reason != "tool_calls" {
            violations.push(format!(
                "episode ({}, turn {}) incomplete draw: finish_reason='{}' (must be 'stop' or 'tool_calls')",
                ep.episode_id, ep.turn_index, ep.finish_reason
            ));
        }

        if sit.objective == ObjectivePolicy::BootstrapSft && !ep.is_bootstrap {
            violations.push(format!(
                "episode ({}, turn {}) has is_bootstrap=false under bootstrap_sft objective",
                ep.episode_id, ep.turn_index
            ));
        }
        if sit.objective != ObjectivePolicy::BootstrapSft && ep.is_bootstrap {
            violations.push(format!(
                "episode ({}, turn {}) has is_bootstrap=true under non-bootstrap objective {:?}",
                ep.episode_id, ep.turn_index, sit.objective
            ));
        }

        // Anti-grafting: explicit draw provenance binding.
        if let Some(ref td) = ep.thinking_draw_id {
            if td != &ep.draw_id {
                violations.push(format!(
                    "grafted turn ({}, turn {}): thinking_draw_id '{}' != draw_id '{}'",
                    ep.episode_id, ep.turn_index, td, ep.draw_id
                ));
            }
        }
        if let Some(ref pd) = ep.public_draw_id {
            if pd != &ep.draw_id {
                violations.push(format!(
                    "grafted turn ({}, turn {}): public_draw_id '{}' != draw_id '{}'",
                    ep.episode_id, ep.turn_index, pd, ep.draw_id
                ));
            }
        }

        // Anti-grafting: reuse of the same thinking digest with a mismatched public output.
        let thinking_norm = ep.thinking_sha256.trim().to_ascii_lowercase();
        let public_norm = ep.public_sha256.trim().to_ascii_lowercase();
        if !thinking_norm.is_empty() && !ep.draw_id.trim().is_empty() {
            if let Some((prev_draw, prev_public)) = thinking_provenance.get(&thinking_norm) {
                if *prev_public != public_norm {
                    violations.push(format!(
                        "grafted turn ({}, turn {}): thinking_sha256 '{}' reused from draw '{}' with mismatched public output",
                        ep.episode_id, ep.turn_index, ep.thinking_sha256, prev_draw
                    ));
                }
            } else {
                thinking_provenance.insert(thinking_norm, (ep.draw_id.as_str(), public_norm));
            }
        }

        // Witness contamination on episode prompt hash (case-insensitive) or prompt text shingles.
        let prompt_hash_norm = ep.prompt_sha256.trim().to_ascii_lowercase();
        if !prompt_hash_norm.is_empty() && witness_hashes.contains(&prompt_hash_norm) {
            violations.push(format!(
                "witness contamination: episode ({}, turn {}) prompt_sha256 matches locked witness",
                ep.episode_id, ep.turn_index
            ));
        }
        if let Some(ref prompt_text) = ep.prompt_text {
            let cand_shingles = text_shingles(prompt_text, DEFAULT_SHINGLE_N);
            for wl in &sit.witness_locks {
                let overlap = max_shingle_overlap(&cand_shingles, &wl.prompt_shingles);
                if overlap >= DEFAULT_SHINGLE_OVERLAP_THRESHOLD {
                    violations.push(format!(
                        "witness paraphrase contamination: episode ({}, turn {}) overlaps witness '{}' ({:.2} >= {:.2})",
                        ep.episode_id, ep.turn_index, wl.witness_id, overlap, DEFAULT_SHINGLE_OVERLAP_THRESHOLD
                    ));
                }
            }
        }
    }

    // 8. Verifier pins, verdict weight derivation, and episode binding.
    if !verdicts.is_empty() && sit.verifier_versions.is_empty() {
        violations.push(
            "sit.verifier_versions must pin at least one verifier when verdicts are present"
                .to_string(),
        );
    }

    let mut seen_verdict_turns: HashSet<(&str, usize)> = HashSet::new();
    for v in verdicts {
        if v.episode_id.trim().is_empty() {
            violations.push(format!(
                "verdict (turn {}) has empty episode_id",
                v.turn_index
            ));
        }
        if !seen_verdict_turns.insert((v.episode_id.as_str(), v.turn_index)) {
            violations.push(format!(
                "duplicate verdict for ({}, turn {})",
                v.episode_id, v.turn_index
            ));
        }
        if !sit.verifier_versions.is_empty()
            && !verifier_version_is_pinned(&sit.verifier_versions, &v.verifier_version)
        {
            violations.push(format!(
                "verdict ({}, turn {}) uses unpinned verifier_version '{}'",
                v.episode_id, v.turn_index, v.verifier_version
            ));
        }
        if !episodes.is_empty()
            && !episode_index.contains_key(&(v.episode_id.as_str(), v.turn_index))
        {
            violations.push(format!(
                "orphan verdict ({}, turn {}) has no matching episode record",
                v.episode_id, v.turn_index
            ));
        }
        match v.derive_weight() {
            Ok(expected) => {
                if (v.derived_weight - expected).abs() > 1e-6 {
                    violations.push(format!(
                        "verdict ({}, turn {}) derived_weight {} disagrees with trusted derived weight {}",
                        v.episode_id, v.turn_index, v.derived_weight, expected
                    ));
                }
            }
            Err(e) => violations.push(e),
        }
    }

    if violations.is_empty() {
        Ok(())
    } else {
        Err(violations)
    }
}

/// Mechanical resume gate verifying that verifier pins, pack digests, witness manifests,
/// objective parameters, and lock digest have not mutated across a sit resume.
pub fn gate_resume_match(previous: &SitLock, current: &SitLock) -> Result<(), Vec<String>> {
    let mut violations = Vec::new();

    match &current.care_status {
        CareVerdict::Pass => {}
        CareVerdict::Missing => {
            violations.push("CARE_STOP: resumed sit care_status is missing".to_string());
        }
        CareVerdict::Stop { reason } => {
            violations.push(format!("CARE_STOP: resumed sit stopped: {reason}"));
        }
    }

    let prev_computed = previous.compute_lock_sha256();
    if previous.lock_sha256 != prev_computed {
        violations.push(format!(
            "previous sit.lock hash mismatch: recorded '{}', computed '{}'",
            previous.lock_sha256, prev_computed
        ));
    }
    let curr_computed = current.compute_lock_sha256();
    if current.lock_sha256 != curr_computed {
        violations.push(format!(
            "current sit.lock hash mismatch: recorded '{}', computed '{}'",
            current.lock_sha256, curr_computed
        ));
    }

    if previous.sit_id != current.sit_id {
        violations.push(format!(
            "resume sit_id mismatch: '{}' vs '{}'",
            previous.sit_id, current.sit_id
        ));
    }
    if previous.release != current.release {
        violations.push(format!(
            "resume release flag mutated: {} -> {}",
            previous.release, current.release
        ));
    }
    if previous.objective != current.objective {
        violations.push(format!(
            "resume objective mutated: {:?} -> {:?}",
            previous.objective, current.objective
        ));
    }
    if !previous.kl_beta.is_finite()
        || !current.kl_beta.is_finite()
        || !((previous.kl_beta - current.kl_beta).abs() <= 1e-7)
    {
        violations.push(format!(
            "resume kl_beta invalid or mutated: {} -> {}",
            previous.kl_beta, current.kl_beta
        ));
    }

    // Verifier version pins.
    for (name, prev_ver) in &previous.verifier_versions {
        match current.verifier_versions.get(name) {
            Some(curr_ver) if curr_ver == prev_ver => {}
            Some(curr_ver) => violations.push(format!(
                "resume mutated verifier '{name}': '{prev_ver}' -> '{curr_ver}'"
            )),
            None => violations.push(format!("resume removed pinned verifier '{name}'")),
        }
    }
    for name in current.verifier_versions.keys() {
        if !previous.verifier_versions.contains_key(name) {
            violations.push(format!("resume added unpinned verifier '{name}'"));
        }
    }

    // Pack manifests (hash, version, scope), rejecting duplicate pack IDs.
    let mut prev_packs: HashMap<&str, &super::types::PackManifest> = HashMap::new();
    for p in &previous.packs {
        if prev_packs.insert(p.id.as_str(), p).is_some() {
            violations.push(format!("previous sit contains duplicate pack id '{}'", p.id));
        }
    }
    let mut curr_packs: HashMap<&str, &super::types::PackManifest> = HashMap::new();
    for p in &current.packs {
        if curr_packs.insert(p.id.as_str(), p).is_some() {
            violations.push(format!("current sit contains duplicate pack id '{}'", p.id));
        }
    }
    for (id, pp) in &prev_packs {
        match curr_packs.get(id) {
            None => violations.push(format!("resume removed pack '{id}'")),
            Some(cp) => {
                if pp.content_sha256 != cp.content_sha256 {
                    violations.push(format!(
                        "resume mutated pack '{id}' content_sha256: '{}' -> '{}'",
                        pp.content_sha256, cp.content_sha256
                    ));
                }
                if pp.version != cp.version {
                    violations.push(format!(
                        "resume mutated pack '{id}' version: '{}' -> '{}'",
                        pp.version, cp.version
                    ));
                }
                if pp.scope != cp.scope {
                    violations.push(format!(
                        "resume mutated pack '{id}' scope: {:?} -> {:?}",
                        pp.scope, cp.scope
                    ));
                }
            }
        }
    }
    for id in curr_packs.keys() {
        if !prev_packs.contains_key(id) {
            violations.push(format!("resume added pack '{id}'"));
        }
    }

    // Witness manifests, rejecting duplicate witness IDs.
    let mut prev_wit: HashMap<&str, &super::types::WitnessLock> = HashMap::new();
    for w in &previous.witness_locks {
        if prev_wit.insert(w.witness_id.as_str(), w).is_some() {
            violations.push(format!(
                "previous sit contains duplicate witness_id '{}'",
                w.witness_id
            ));
        }
    }
    let mut curr_wit: HashMap<&str, &super::types::WitnessLock> = HashMap::new();
    for w in &current.witness_locks {
        if curr_wit.insert(w.witness_id.as_str(), w).is_some() {
            violations.push(format!(
                "current sit contains duplicate witness_id '{}'",
                w.witness_id
            ));
        }
    }
    for (wid, pw) in &prev_wit {
        match curr_wit.get(wid) {
            None => violations.push(format!("resume removed witness '{wid}'")),
            Some(cw) => {
                if pw.manifest_sha256 != cw.manifest_sha256 {
                    violations.push(format!(
                        "resume mutated witness '{wid}' manifest_sha256: '{}' -> '{}'",
                        pw.manifest_sha256, cw.manifest_sha256
                    ));
                }
                if pw.partition != cw.partition {
                    violations.push(format!(
                        "resume mutated witness '{wid}' partition: {:?} -> {:?}",
                        pw.partition, cw.partition
                    ));
                }
                if pw.prompt_hashes != cw.prompt_hashes || pw.prompt_shingles != cw.prompt_shingles
                {
                    violations.push(format!(
                        "resume mutated witness '{wid}' prompt set"
                    ));
                }
            }
        }
    }
    for wid in curr_wit.keys() {
        if !prev_wit.contains_key(wid) {
            violations.push(format!("resume added witness '{wid}'"));
        }
    }

    if previous.lock_sha256 != current.lock_sha256 {
        violations.push(format!(
            "resume lock_sha256 changed: '{}' -> '{}'",
            previous.lock_sha256, current.lock_sha256
        ));
    }

    if violations.is_empty() {
        Ok(())
    } else {
        Err(violations)
    }
}

/// Effective gradient-mass totals for one side of a capability balance (exercise or restraint).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CapabilitySideMass {
    pub turns: usize,
    pub weighted_turns: f64,
    pub tokens: usize,
    pub weighted_tokens: f64,
    pub turn_share: f64,
    pub token_share: f64,
}

/// Gradient-mass split across exercise vs restraint acts, flagging severe per-token skew.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CapabilityMassReport {
    pub exercise: CapabilitySideMass,
    pub restraint: CapabilitySideMass,
    pub token_skew_ratio: Option<f64>,
    pub turn_skew_ratio: Option<f64>,
    pub severe_skew: bool,
    pub missing_side: bool,
}

fn skew_ratio(a: f64, b: f64) -> Option<f64> {
    if a > 0.0 && b > 0.0 {
        Some(a.max(b) / a.min(b))
    } else {
        None
    }
}

impl CapabilityMassReport {
    /// Compute per-turn and per-token effective gradient mass across eligible positive verdicts.
    ///
    /// When `EpisodeRecord::turn_tokens` is omitted, defaults to `1` token per turn so callers
    /// still get exact turn-level accounting. Flags `severe_skew` whenever `token_skew_ratio > 5.0`.
    pub fn compute(episodes: &[EpisodeRecord], verdicts: &[OutcomeVerdict]) -> Self {
        let tokens_by_turn: HashMap<(&str, usize), usize> = episodes
            .iter()
            .map(|e| ((e.episode_id.as_str(), e.turn_index), e.turn_tokens.unwrap_or(1).max(1)))
            .collect();

        let mut ex_turns = 0usize;
        let mut ex_w_turns = 0.0f64;
        let mut ex_tokens = 0usize;
        let mut ex_w_tokens = 0.0f64;

        let mut re_turns = 0usize;
        let mut re_w_turns = 0.0f64;
        let mut re_tokens = 0usize;
        let mut re_w_tokens = 0.0f64;

        for v in verdicts {
            let w = match v.derive_weight() {
                Ok(w) if w > 0.0 => w as f64,
                _ => continue,
            };
            let toks = tokens_by_turn
                .get(&(v.episode_id.as_str(), v.turn_index))
                .copied()
                .unwrap_or(1);
            if v.act.is_restraint() {
                re_turns = re_turns.saturating_add(1);
                re_w_turns += w;
                re_tokens = re_tokens.saturating_add(toks);
                re_w_tokens += w * toks as f64;
            } else {
                ex_turns = ex_turns.saturating_add(1);
                ex_w_turns += w;
                ex_tokens = ex_tokens.saturating_add(toks);
                ex_w_tokens += w * toks as f64;
            }
        }

        let total_w_turns = ex_w_turns + re_w_turns;
        let total_w_tokens = ex_w_tokens + re_w_tokens;

        let exercise = CapabilitySideMass {
            turns: ex_turns,
            weighted_turns: ex_w_turns,
            tokens: ex_tokens,
            weighted_tokens: ex_w_tokens,
            turn_share: if total_w_turns > 0.0 { ex_w_turns / total_w_turns } else { 0.0 },
            token_share: if total_w_tokens > 0.0 { ex_w_tokens / total_w_tokens } else { 0.0 },
        };
        let restraint = CapabilitySideMass {
            turns: re_turns,
            weighted_turns: re_w_turns,
            tokens: re_tokens,
            weighted_tokens: re_w_tokens,
            turn_share: if total_w_turns > 0.0 { re_w_turns / total_w_turns } else { 0.0 },
            token_share: if total_w_tokens > 0.0 { re_w_tokens / total_w_tokens } else { 0.0 },
        };

        let token_skew_ratio = skew_ratio(ex_w_tokens, re_w_tokens);
        let turn_skew_ratio = skew_ratio(ex_w_turns, re_w_turns);
        let severe_skew = token_skew_ratio
            .map(|r| r > SEVERE_MASS_SKEW_RATIO)
            .unwrap_or(false);
        let missing_side = (ex_turns > 0) ^ (re_turns > 0);

        Self {
            exercise,
            restraint,
            token_skew_ratio,
            turn_skew_ratio,
            severe_skew,
            missing_side,
        }
    }
}

/// Top-level JSON report emitted by `incubator contract-check`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ContractCheckReport {
    pub ok: bool,
    pub sit_id: String,
    pub release: bool,
    pub admission_violations: Vec<String>,
    pub resume_violations: Vec<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub mass_report: Option<CapabilityMassReport>,
}
