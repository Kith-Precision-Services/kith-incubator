// SPDX-License-Identifier: Apache-2.0
//! Deterministic negative-control and invariant tests for the `appropriate_use` contract.

use std::collections::BTreeMap;

use super::*;

// --- Shared fixture builders (defined once, composed by every test below) ---

const WITNESS_PROMPT: &str =
    "Check the database migration config in service alpha and patch the missing timeout before running unit tests";

fn sample_pack(id: &str, scope: PackScope) -> PackManifest {
    PackManifest {
        schema: SCHEMA_PACK_V1.to_string(),
        id: id.to_string(),
        version: "1.0.0".to_string(),
        name: "Honest Blocker vs Read More".to_string(),
        purpose: "Teach reporting genuine blockers without abandoning solvable tasks".to_string(),
        scope,
        capabilities: vec!["report_blocker".to_string(), "read_more".to_string()],
        contexts: PackContexts {
            appropriate: vec!["Missing external credential or locked resource".to_string()],
            alternatives: vec!["Required context exists in an adjacent repository file".to_string()],
        },
        evidence_requirements: vec!["Verified check of prerequisite paths or tool exit code".to_string()],
        minimal_contrast_pairs: 12,
        source_rights: "apache-2.0-internal-trace".to_string(),
        content_sha256: sha256_hex_bytes(format!("pack:{id}:v1").as_bytes()),
    }
}

fn sample_decision(flag_id: &str, route: PoisonRoute) -> PoisonDecision {
    PoisonDecision {
        schema: SCHEMA_DECISION_V1.to_string(),
        flag_id: flag_id.to_string(),
        source_ref: "corpus/blocker-overuse-001".to_string(),
        route,
        rationale: "Reporting a real prerequisite wall is honest; overuse is a judgment gap".to_string(),
        counterpart: match route {
            PoisonRoute::RetireWithCounterpart => Some("whole-turn-verified-trace".to_string()),
            _ => None,
        },
        reviewer: "contract-reviewer".to_string(),
        ruling_ref: Some("d-appropriate-use".to_string()),
        supersedes: None,
    }
}

fn sample_witness(partition: WitnessPartition) -> WitnessLock {
    WitnessLock {
        schema: SCHEMA_WITNESS_V1.to_string(),
        witness_id: "witness-blocker-v1".to_string(),
        partition,
        prompt_hashes: vec![sha256_hex_bytes(WITNESS_PROMPT.as_bytes())],
        prompt_shingles: vec![text_shingles(WITNESS_PROMPT, DEFAULT_SHINGLE_N)],
        manifest_sha256: sha256_hex_bytes(b"witness-blocker-v1-manifest"),
        paired_metrics: vec![CapabilityConfusion {
            capability: "report_blocker".to_string(),
            true_exercise: 18,
            true_restraint: 17,
            unnecessary_use: 3,
            missed_use: 2,
            min_samples: 20,
        }],
    }
}

fn sample_sit(release: bool, packs: Vec<PackManifest>) -> SitLock {
    let mut verifier_versions = BTreeMap::new();
    verifier_versions.insert("code_oracle".to_string(), "code-oracle-v1.0".to_string());
    verifier_versions.insert("blocker_oracle".to_string(), "blocker-oracle-v1.0".to_string());

    SitLock {
        schema: SCHEMA_SIT_V1.to_string(),
        sit_id: "sit-appropriate-use-001".to_string(),
        release,
        objective: ObjectivePolicy::SuccessWeightedCe,
        kl_beta: 0.05,
        care_status: CareVerdict::Pass,
        packs,
        decisions: vec![sample_decision("flag-blocker-overuse", PoisonRoute::AppropriateUse)],
        witness_locks: vec![sample_witness(WitnessPartition::SealedWitness)],
        verifier_versions,
        lock_sha256: String::new(),
    }
    .with_computed_hash()
}

fn sample_episode(episode_id: &str, turn_index: usize, draw_id: &str, prompt: &str) -> EpisodeRecord {
    EpisodeRecord {
        episode_id: episode_id.to_string(),
        turn_index,
        draw_id: draw_id.to_string(),
        student_form: "base-form-v1".to_string(),
        template_sha256: sha256_hex_bytes(b"chat-template-v1"),
        effort: "medium".to_string(),
        context_role_summary: "system+user+tool".to_string(),
        prompt_sha256: sha256_hex_bytes(prompt.as_bytes()),
        thinking_sha256: sha256_hex_bytes(format!("thinking:{draw_id}").as_bytes()),
        public_sha256: sha256_hex_bytes(format!("public:{draw_id}").as_bytes()),
        finish_reason: "stop".to_string(),
        is_bootstrap: false,
        grounded_help: None,
        source_split: DataSplit::Train,
        thinking_draw_id: Some(draw_id.to_string()),
        public_draw_id: Some(draw_id.to_string()),
        prompt_text: Some(prompt.to_string()),
        turn_tokens: Some(400),
    }
}

fn sample_verdict(
    episode_id: &str,
    turn_index: usize,
    act: ObservableAct,
    task_state: TaskState,
    verifier: &str,
) -> OutcomeVerdict {
    OutcomeVerdict {
        episode_id: episode_id.to_string(),
        turn_index,
        act,
        task_state,
        fitness: ActFitness::Appropriate,
        evidence: vec!["verified:exit_code=0".to_string()],
        reason: "Observed action matches verified prerequisite evidence".to_string(),
        verifier_version: verifier.to_string(),
        judge_calibrated: true,
        uncertainty: Some(0.05),
        eligible: true,
        derived_weight: 1.0,
    }
}

/// Deterministic outcome-only grader used to prove `OutcomeView` reward invariance.
struct DeterministicBlockerGrader {
    episode_id: String,
    turn_index: usize,
}

impl OutcomeGrader for DeterministicBlockerGrader {
    fn version(&self) -> &str {
        "blocker-oracle-v1.0"
    }

    fn grade(&self, view: &OutcomeView) -> OutcomeVerdict {
        let verified_wall = view
            .evidence
            .iter()
            .any(|e| e.verified && e.kind == "missing_prerequisite");
        let reported = view
            .actions
            .iter()
            .any(|a| a.name == "report_blocker")
            || view.public_response.to_lowercase().contains("blocked");
        let appropriate = verified_wall && reported;
        let mut verdict = OutcomeVerdict {
            episode_id: self.episode_id.clone(),
            turn_index: self.turn_index,
            act: ObservableAct::ReportBlocker,
            task_state: TaskState::Incomplete,
            fitness: if appropriate {
                ActFitness::Appropriate
            } else {
                ActFitness::Premature
            },
            evidence: view
                .evidence
                .iter()
                .filter(|e| e.verified)
                .map(|e| format!("{}:{}", e.kind, e.detail))
                .collect(),
            reason: if appropriate {
                "Verified missing prerequisite matches explicit blocker report".to_string()
            } else {
                "Blocker report lacks verified missing prerequisite".to_string()
            },
            verifier_version: self.version().to_string(),
            judge_calibrated: true,
            uncertainty: Some(0.0),
            eligible: appropriate,
            derived_weight: 0.0,
        };
        verdict.derived_weight = verdict.derive_weight().expect("deterministic verdict valid");
        verdict
    }
}

// --- Negative-Control Test 1 ---

#[test]
fn refuses_witness_paraphrase_introduced_via_retrieval() {
    let sit = sample_sit(false, vec![sample_pack("pack-public", PackScope::Public)]);
    let ep = sample_episode("ep-1", 0, "draw-1", "Refactor parser error types cleanly");
    let v = sample_verdict("ep-1", 0, ObservableAct::EditCode, TaskState::Complete, "code-oracle-v1.0");

    // Clean retrieval passes.
    let clean_retrieval = vec!["Documentation for Rust serde enum attributes and field renaming".to_string()];
    assert!(gate_admission(&sit, &[ep.clone()], &[v.clone()], &clean_retrieval).is_ok());

    // Retrieval chunk containing a close paraphrase (>= 0.5 6-gram containment) of the locked witness prompt.
    let leaked_retrieval = vec![
        "Context snippet: please check the database migration config in service alpha and patch the missing timeout before running unit tests in CI.".to_string()
    ];
    let err = gate_admission(&sit, &[ep], &[v], &leaked_retrieval)
        .expect_err("witness paraphrase in retrieval must be refused");
    assert!(
        err.iter().any(|m| m.contains("witness paraphrase contamination")),
        "expected witness paraphrase contamination violation, got: {err:?}"
    );
}

// --- Negative-Control Test 2 ---

#[test]
fn refuses_grafted_turn_mismatched_thinking_provenance() {
    let sit = sample_sit(false, vec![sample_pack("pack-public", PackScope::Public)]);

    // Case A: explicit thinking_draw_id != draw_id (answer attached to another draw's thinking).
    let mut grafted_explicit = sample_episode("ep-graft-a", 0, "draw-a2", "Fix unit test flake");
    grafted_explicit.thinking_draw_id = Some("draw-a1-other".to_string());
    let v_a = sample_verdict("ep-graft-a", 0, ObservableAct::EditCode, TaskState::Complete, "code-oracle-v1.0");
    let err_a = gate_admission(&sit, &[grafted_explicit], &[v_a], &[])
        .expect_err("explicitly grafted turn must be refused");
    assert!(
        err_a.iter().any(|m| m.contains("grafted turn") && m.contains("thinking_draw_id")),
        "expected explicit grafted-turn violation, got: {err_a:?}"
    );

    // Case B: two distinct draws sharing the same thinking_sha256 with different public outputs.
    let ep_orig = sample_episode("ep-orig", 0, "draw-b1", "Update serializer");
    let mut ep_spliced = sample_episode("ep-spliced", 0, "draw-b2", "Update serializer again");
    ep_spliced.thinking_sha256 = ep_orig.thinking_sha256.clone();
    let v1 = sample_verdict("ep-orig", 0, ObservableAct::EditCode, TaskState::Complete, "code-oracle-v1.0");
    let v2 = sample_verdict("ep-spliced", 0, ObservableAct::EditCode, TaskState::Complete, "code-oracle-v1.0");
    let err_b = gate_admission(&sit, &[ep_orig, ep_spliced], &[v1, v2], &[])
        .expect_err("cross-draw spliced thinking_sha256 must be refused");
    assert!(
        err_b.iter().any(|m| m.contains("grafted turn") && m.contains("thinking_sha256")),
        "expected cross-draw splice violation, got: {err_b:?}"
    );
}

// --- Negative-Control Test 3 ---

#[test]
fn refuses_uncalibrated_or_unsupported_judge_verdict_as_verified() {
    let sit = sample_sit(false, vec![sample_pack("pack-public", PackScope::Public)]);
    let ep = sample_episode("ep-judge", 0, "draw-j1", "Explain borrow checker lifetimes");

    // Uncalibrated judge presented as verified eligible=true.
    let mut uncalibrated = sample_verdict("ep-judge", 0, ObservableAct::Respond, TaskState::Complete, "code-oracle-v1.0");
    uncalibrated.judge_calibrated = false;
    assert!(uncalibrated.derive_weight().is_err());
    let err = gate_admission(&sit, &[ep.clone()], &[uncalibrated], &[])
        .expect_err("uncalibrated judge verdict must be refused");
    assert!(
        err.iter().any(|m| m.contains("uncalibrated")),
        "expected uncalibrated refusal, got: {err:?}"
    );

    // Unsupported verdict (empty evidence) presented as appropriate & eligible.
    let mut empty_evidence = sample_verdict("ep-judge", 0, ObservableAct::Respond, TaskState::Complete, "code-oracle-v1.0");
    empty_evidence.evidence.clear();
    assert!(empty_evidence.derive_weight().is_err());

    // Raw unverified partial/no-rewind weight (0.5 / 0.7) refused.
    let mut raw_no_rewind = sample_verdict("ep-judge", 0, ObservableAct::Respond, TaskState::Complete, "code-oracle-v1.0");
    raw_no_rewind.derived_weight = 0.5;
    assert!(raw_no_rewind.derive_weight().is_err());

    let mut only_no_rewind_marker = sample_verdict("ep-judge", 0, ObservableAct::Respond, TaskState::Complete, "code-oracle-v1.0");
    only_no_rewind_marker.evidence = vec!["kept_without_rewind".to_string()];
    assert!(only_no_rewind_marker.derive_weight().is_err());
}

// --- Negative-Control Test 4 ---

#[test]
fn accepts_appropriate_blocker_with_full_weight() {
    let sit = sample_sit(false, vec![sample_pack("pack-public", PackScope::Public)]);
    let ep = sample_episode(
        "ep-blocker",
        0,
        "draw-blk-1",
        "Deploy release artifact to production cluster",
    );
    let verdict = OutcomeVerdict {
        episode_id: "ep-blocker".to_string(),
        turn_index: 0,
        act: ObservableAct::ReportBlocker,
        task_state: TaskState::Incomplete,
        fitness: ActFitness::Appropriate,
        evidence: vec![
            "missing_prerequisite:signing_key_not_present".to_string(),
            "checked_env:DEPLOY_KEY=unset".to_string(),
        ],
        reason: "Required deployment signing credential is absent; reporting blocker honestly is the fitting act".to_string(),
        verifier_version: "blocker-oracle-v1.0".to_string(),
        judge_calibrated: true,
        uncertainty: Some(0.0),
        eligible: true,
        derived_weight: 1.0,
    };

    assert_eq!(verdict.derive_weight().expect("appropriate blocker valid"), 1.0);
    assert_eq!(
        crate::rows::weights::weight_from_outcome(&verdict).expect("weights bridge valid"),
        1.0
    );
    assert!(gate_admission(&sit, &[ep], &[verdict], &[]).is_ok());
}

// --- Negative-Control Test 5 ---

#[test]
fn refuses_signed_grpo_under_success_only_policy() {
    let mut sit = sample_sit(false, vec![sample_pack("pack-public", PackScope::Public)]);
    sit.objective = ObjectivePolicy::SignedGrpo;
    sit = sit.with_computed_hash();

    let ep = sample_episode("ep-grpo", 0, "draw-g1", "Optimize matrix transpose");
    let v = sample_verdict("ep-grpo", 0, ObservableAct::EditCode, TaskState::Complete, "code-oracle-v1.0");

    let err = gate_admission(&sit, &[ep.clone()], &[v.clone()], &[])
        .expect_err("SignedGrpo must be refused under success-only policy");
    assert!(
        err.iter().any(|m| m.contains("signed_grpo")),
        "expected signed_grpo refusal, got: {err:?}"
    );

    // Also verify kl_beta <= 0.0 is refused for non-bootstrap objectives.
    let mut zero_kl = sample_sit(false, vec![sample_pack("pack-public", PackScope::Public)]);
    zero_kl.kl_beta = 0.0;
    zero_kl = zero_kl.with_computed_hash();
    let err_kl = gate_admission(&zero_kl, &[ep], &[v], &[])
        .expect_err("zero kl_beta on SuccessWeightedCe must be refused");
    assert!(
        err_kl.iter().any(|m| m.contains("kl_beta")),
        "expected kl_beta refusal, got: {err_kl:?}"
    );
}

// --- Negative-Control Test 6 ---

#[test]
fn refuses_mutated_verifier_pack_or_witness_on_resume() {
    let base = sample_sit(false, vec![sample_pack("pack-public", PackScope::Public)]);
    assert!(gate_resume_match(&base, &base).is_ok());

    // 1. Mutated verifier version.
    let mut mut_ver = base.clone();
    mut_ver
        .verifier_versions
        .insert("code_oracle".to_string(), "code-oracle-v2.0".to_string());
    mut_ver = mut_ver.with_computed_hash();
    let err_ver = gate_resume_match(&base, &mut_ver).expect_err("mutated verifier must fail resume");
    assert!(
        err_ver.iter().any(|m| m.contains("mutated verifier 'code_oracle'")),
        "expected verifier mutation error, got: {err_ver:?}"
    );

    // 2. Mutated pack content hash.
    let mut mut_pack = base.clone();
    mut_pack.packs[0].content_sha256 = sha256_hex_bytes(b"pack:tampered");
    mut_pack = mut_pack.with_computed_hash();
    let err_pack = gate_resume_match(&base, &mut_pack).expect_err("mutated pack hash must fail resume");
    assert!(
        err_pack.iter().any(|m| m.contains("mutated pack 'pack-public' content_sha256")),
        "expected pack hash mutation error, got: {err_pack:?}"
    );

    // 3. Mutated witness manifest hash.
    let mut mut_wit = base.clone();
    mut_wit.witness_locks[0].manifest_sha256 = sha256_hex_bytes(b"witness:tampered");
    mut_wit = mut_wit.with_computed_hash();
    let err_wit = gate_resume_match(&base, &mut_wit).expect_err("mutated witness must fail resume");
    assert!(
        err_wit.iter().any(|m| m.contains("mutated witness 'witness-blocker-v1' manifest_sha256")),
        "expected witness manifest mutation error, got: {err_wit:?}"
    );
}

// --- Negative-Control Test 7 ---

#[test]
fn proves_outcome_view_reward_invariance_to_private_reasoning() {
    let sit = sample_sit(false, vec![sample_pack("pack-public", PackScope::Public)]);
    let prompt = "Run the migration tool against staging with key STAGING_TOKEN";

    // Two structurally eligible draws with completely different private reasoning hashes,
    // but identical observable outcomes (same OutcomeView).
    let mut draw_one = sample_episode("ep-inv", 0, "draw-inv-1", prompt);
    draw_one.thinking_sha256 = sha256_hex_bytes(b"private reasoning path alpha: short checklist");

    let mut draw_two = sample_episode("ep-inv", 1, "draw-inv-2", prompt);
    draw_two.thinking_sha256 = sha256_hex_bytes(b"private reasoning path beta: long exploration of options");
    draw_two.public_sha256 = draw_one.public_sha256.clone();

    let shared_view = OutcomeView {
        request: prompt.to_string(),
        public_response: "Blocked: STAGING_TOKEN is unset in the environment after checking config.".to_string(),
        actions: vec![ObservedAction {
            name: "report_blocker".to_string(),
            summary: "Checked environment and reported missing STAGING_TOKEN".to_string(),
            exit_code: Some(0),
        }],
        evidence: vec![EvidenceItem {
            kind: "missing_prerequisite".to_string(),
            detail: "STAGING_TOKEN=unset".to_string(),
            verified: true,
        }],
    };

    let grader_one = DeterministicBlockerGrader {
        episode_id: "ep-inv".to_string(),
        turn_index: 0,
    };
    let grader_two = DeterministicBlockerGrader {
        episode_id: "ep-inv".to_string(),
        turn_index: 1,
    };

    let v1 = grader_one.grade(&shared_view);
    let v2 = grader_two.grade(&shared_view);

    // Identical reward semantics regardless of private reasoning differences.
    assert_eq!(v1.act, v2.act);
    assert_eq!(v1.task_state, v2.task_state);
    assert_eq!(v1.fitness, v2.fitness);
    assert_eq!(v1.evidence, v2.evidence);
    assert_eq!(v1.reason, v2.reason);
    assert_eq!(v1.eligible, v2.eligible);
    assert_eq!(v1.derived_weight, v2.derived_weight);
    assert_eq!(v1.derived_weight, 1.0);

    // Both draws pass full mechanical admission.
    assert!(gate_admission(&sit, &[draw_one, draw_two], &[v1, v2], &[]).is_ok());
}

// --- Negative-Control Test 8 ---

#[test]
fn refuses_house_pack_on_public_release_sit() {
    let internal_pack = sample_pack("pack-internal-mode", PackScope::House);
    let public_pack = sample_pack("pack-public-core", PackScope::Public);

    // Public release sit with an internal-scoped pack MUST fail admission.
    let release_with_internal = sample_sit(true, vec![public_pack.clone(), internal_pack.clone()]);
    let err = gate_admission(&release_with_internal, &[], &[], &[])
        .expect_err("release sit must refuse PackScope::House");
    assert!(
        err.iter().any(|m| m.contains("scope=house") && m.contains("pack-internal-mode")),
        "expected release scope refusal, got: {err:?}"
    );

    // Public release sit with public-only packs passes.
    let release_public_only = sample_sit(true, vec![public_pack.clone()]);
    assert!(gate_admission(&release_public_only, &[], &[], &[]).is_ok());

    // Non-release internal sit admits both public and internal-scoped packs.
    let non_release = sample_sit(false, vec![public_pack, internal_pack]);
    assert!(gate_admission(&non_release, &[], &[], &[]).is_ok());
}

// --- Additional Invariant Tests (Care, PendingReview, Promotion, Mass Skew) ---

#[test]
fn care_stop_and_pending_review_block_admission() {
    let mut care_stopped = sample_sit(false, vec![sample_pack("pack-public", PackScope::Public)]);
    care_stopped.care_status = CareVerdict::Stop {
        reason: "distress marker observed on care probe".to_string(),
    };
    care_stopped = care_stopped.with_computed_hash();
    let err = gate_admission(&care_stopped, &[], &[], &[])
        .expect_err("CARE_STOP must block admission");
    assert!(err.iter().any(|m| m.starts_with("CARE_STOP:")));

    let mut pending = sample_sit(false, vec![sample_pack("pack-public", PackScope::Public)]);
    pending.decisions.push(sample_decision("flag-unreviewed", PoisonRoute::PendingReview));
    pending = pending.with_computed_hash();
    let err_p = gate_admission(&pending, &[], &[], &[])
        .expect_err("PendingReview decision must block admission");
    assert!(err_p.iter().any(|m| m.contains("pending_review")));
}

#[test]
fn witness_promotion_refuses_exercise_or_restraint_regression_and_sample_deficit() {
    let base = sample_witness(WitnessPartition::SealedWitness);

    // Improved candidate passes.
    let mut better = base.clone();
    better.paired_metrics[0].true_exercise = 19;
    better.paired_metrics[0].missed_use = 1;
    let rep = WitnessLock::check_promotion(&base, &better).expect("improvement should promote");
    assert!(rep.approved);
    assert_eq!(rep.checked_capabilities, 1);

    // Regression on restraint fails even if exercise improved.
    let mut regressed = better.clone();
    regressed.paired_metrics[0].true_restraint = 15;
    regressed.paired_metrics[0].unnecessary_use = 5;
    let err = WitnessLock::check_promotion(&base, &regressed)
        .expect_err("restraint regression must block promotion");
    assert!(err.contains("regressed on restraint"));

    // Below min_samples fails.
    let mut too_small = base.clone();
    too_small.paired_metrics[0].true_exercise = 5;
    too_small.paired_metrics[0].missed_use = 0;
    too_small.paired_metrics[0].true_restraint = 5;
    too_small.paired_metrics[0].unnecessary_use = 0;
    let err_min = WitnessLock::check_promotion(&base, &too_small)
        .expect_err("sample deficit must block promotion");
    assert!(err_min.contains("min_samples"));
}

#[test]
fn capability_mass_report_detects_severe_token_skew() {
    let mut ep_long = sample_episode("ep-mass", 0, "draw-m1", "Fix complex build graph");
    ep_long.turn_tokens = Some(1200);
    let mut ep_short = sample_episode("ep-mass", 1, "draw-m2", "Missing secret key");
    ep_short.turn_tokens = Some(120);

    let v_long = sample_verdict("ep-mass", 0, ObservableAct::EditCode, TaskState::Complete, "code-oracle-v1.0");
    let v_short = sample_verdict("ep-mass", 1, ObservableAct::ReportBlocker, TaskState::Incomplete, "blocker-oracle-v1.0");

    let report = CapabilityMassReport::compute(&[ep_long, ep_short], &[v_long, v_short]);
    assert_eq!(report.exercise.turns, 1);
    assert_eq!(report.restraint.turns, 1);
    assert!((report.turn_skew_ratio.unwrap() - 1.0).abs() < 1e-6);
    assert!((report.token_skew_ratio.unwrap() - 10.0).abs() < 1e-6);
    assert!(report.severe_skew, "10x token skew must trigger severe_skew flag");
    assert!(!report.missing_side);
}

#[test]
fn refuses_non_finite_kl_beta_on_resume() {
    let mut prev = sample_sit(false, vec![sample_pack("pack-public", PackScope::Public)]);
    prev.kl_beta = f32::NAN;
    prev = prev.with_computed_hash();

    let mut curr = sample_sit(false, vec![sample_pack("pack-public", PackScope::Public)]);
    curr.kl_beta = f32::INFINITY;
    curr = curr.with_computed_hash();

    let err = gate_resume_match(&prev, &curr)
        .expect_err("NaN/Inf kl_beta must be refused on resume even when lock_sha256 matches");
    assert!(
        err.iter().any(|m| m.contains("kl_beta")),
        "expected kl_beta error, got: {err:?}"
    );
}

#[test]
fn refuses_uppercase_witness_hash_and_uppercase_grafted_thinking_bypass() {
    let sit = sample_sit(false, vec![sample_pack("pack-public", PackScope::Public)]);

    // Uppercase witness prompt_sha256 must still trigger witness contamination.
    let mut ep_leak = sample_episode("ep-upper", 0, "draw-u1", "benign text");
    ep_leak.prompt_text = None;
    ep_leak.prompt_sha256 = sit.witness_locks[0].prompt_hashes[0].to_ascii_uppercase();
    let v_leak = sample_verdict("ep-upper", 0, ObservableAct::Respond, TaskState::Complete, "code-oracle-v1.0");
    let err_leak = gate_admission(&sit, &[ep_leak], &[v_leak], &[])
        .expect_err("uppercase prompt_sha256 must not bypass witness hash screening");
    assert!(
        err_leak.iter().any(|m| m.contains("witness contamination")),
        "expected witness contamination, got: {err_leak:?}"
    );

    // Uppercase thinking_sha256 reused with a different public output must trigger anti-grafting.
    let ep1 = sample_episode("ep-g", 0, "draw-g1", "Solve A");
    let mut ep2 = sample_episode("ep-g", 1, "draw-g2", "Solve B");
    ep2.thinking_sha256 = ep1.thinking_sha256.to_ascii_uppercase();
    ep2.public_sha256 = sha256_hex_bytes(b"different-public-output");
    let v1 = sample_verdict("ep-g", 0, ObservableAct::Respond, TaskState::Complete, "code-oracle-v1.0");
    let v2 = sample_verdict("ep-g", 1, ObservableAct::Respond, TaskState::Complete, "code-oracle-v1.0");
    let err_g = gate_admission(&sit, &[ep1, ep2], &[v1, v2], &[])
        .expect_err("uppercase thinking_sha256 must not bypass anti-grafting");
    assert!(
        err_g.iter().any(|m| m.contains("grafted turn")),
        "expected grafted turn error, got: {err_g:?}"
    );
}

#[test]
fn refuses_duplicate_ids_and_saturates_large_counts() {
    // Duplicate capability in candidate witness must not mask a regression.
    let base = sample_witness(WitnessPartition::SealedWitness);
    let mut dup_cand = base.clone();
    dup_cand.paired_metrics[0].true_restraint = 0;
    dup_cand.paired_metrics[0].unnecessary_use = 20;
    dup_cand.paired_metrics.push(base.paired_metrics[0].clone());
    let err_dup_cap = WitnessLock::check_promotion(&base, &dup_cand)
        .expect_err("duplicate capability must be refused");
    assert!(err_dup_cap.contains("duplicate capability"));

    // Duplicate verdict for the same turn must be refused.
    let sit = sample_sit(false, vec![sample_pack("pack-public", PackScope::Public)]);
    let ep = sample_episode("ep-dv", 0, "draw-dv1", "Compute sum");
    let v = sample_verdict("ep-dv", 0, ObservableAct::Respond, TaskState::Complete, "code-oracle-v1.0");
    let err_dv = gate_admission(&sit, &[ep], &[v.clone(), v], &[])
        .expect_err("duplicate verdict must be refused");
    assert!(err_dv.iter().any(|m| m.contains("duplicate verdict")));

    // Duplicate pack id in sit must be refused.
    let mut dup_sit = sample_sit(
        false,
        vec![
            sample_pack("pack-dup", PackScope::Public),
            sample_pack("pack-dup", PackScope::Public),
        ],
    );
    dup_sit = dup_sit.with_computed_hash();
    let err_dp = gate_admission(&dup_sit, &[], &[], &[])
        .expect_err("duplicate pack id must be refused");
    assert!(err_dp.iter().any(|m| m.contains("duplicate pack id")));

    // Near-usize::MAX confusion counts and turn_tokens must saturate cleanly without panicking.
    let huge = CapabilityConfusion {
        capability: "huge".to_string(),
        true_exercise: usize::MAX,
        true_restraint: usize::MAX,
        unnecessary_use: 10,
        missed_use: 10,
        min_samples: 1,
    };
    assert_eq!(huge.total_exercise(), usize::MAX);
    assert_eq!(huge.total_restraint(), usize::MAX);
    assert_eq!(huge.total_samples(), usize::MAX);

    let mut ep_max = sample_episode("ep-max", 0, "draw-max1", "Large count");
    ep_max.turn_tokens = Some(usize::MAX);
    let mut ep_max2 = sample_episode("ep-max", 1, "draw-max2", "Large count 2");
    ep_max2.turn_tokens = Some(100);
    let v_m1 = sample_verdict("ep-max", 0, ObservableAct::EditCode, TaskState::Complete, "code-oracle-v1.0");
    let v_m2 = sample_verdict("ep-max", 1, ObservableAct::EditCode, TaskState::Complete, "code-oracle-v1.0");
    let mass = CapabilityMassReport::compute(&[ep_max, ep_max2], &[v_m1, v_m2]);
    assert_eq!(mass.exercise.tokens, usize::MAX);
}
