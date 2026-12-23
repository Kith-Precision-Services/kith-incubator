// SPDX-License-Identifier: Apache-2.0
//! Clean-room pure-Rust declarative JSON graph & decision-tree pack, and the two fixed flows it charts.
//!
//! Loads and validates (fail-closed) a pack (`decide-switch.json`, `triggers.json`, `waking.graph.json`,
//! `loop_dance.graph.json`, `mode_select.tree.json`, `partner_critic.tree.json`, and purpose `*.tree.json`), then runs
//! two fixed Rust flows over it: [`ChartPack::run_decide`] and [`ChartPack::run_loop_dance`]. From the pack they read the
//! switch rows, `triggers`, `fast_path_sure_floor`, `max_escalations` and the machine ids; the pack's states and guards
//! are validated, not interpreted, so a pack that charts another route is refused or runs these flows.

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::path::Path;

use anyhow::{bail, Context, Result};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::nano::infer::substrates::{competing_log_odds, JournalFacts, JournalState, TriggerMatcher};

use super::config::{FinalBranch, FinalMode};

/// Default competing log-odds fast-path floor (`2 * ln(4) ≈ 2.772589`).
pub const DEFAULT_SURE_FLOOR: f64 = 2.772588722239781;

// ---------------------------------------------------------------------------
// Declarative JSON schema types
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct SwitchRow {
    #[serde(rename = "use")]
    pub use_name: String,
    pub kind: String,
    #[serde(default)]
    pub facets: Vec<String>,
    pub subtree: String,
    pub head: String,
    #[serde(default)]
    pub status: Option<String>,
}

impl SwitchRow {
    pub fn is_held(&self) -> bool {
        matches!(
            self.status.as_deref(),
            Some("WAIT_CORPUS") | Some("DATA_MISSING")
        )
    }
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct DecideSwitch {
    pub id: String,
    pub version: String,
    #[serde(default)]
    pub form: Option<String>,
    #[serde(default)]
    pub fast_path_sure_floor: Option<f64>,
    pub rows: Vec<SwitchRow>,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(untagged)]
pub enum GuardSpec {
    Name(String),
    Typed {
        #[serde(rename = "type")]
        kind: String,
        #[serde(default)]
        params: BTreeMap<String, Value>,
    },
}

impl GuardSpec {
    pub fn name(&self) -> &str {
        match self {
            GuardSpec::Name(s) => s.as_str(),
            GuardSpec::Typed { kind, .. } => kind.as_str(),
        }
    }

    pub fn param_str(&self, key: &str) -> Option<&str> {
        match self {
            GuardSpec::Name(_) => None,
            GuardSpec::Typed { params, .. } => params.get(key).and_then(|v| v.as_str()),
        }
    }
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct TransitionSpec {
    #[serde(default)]
    pub guard: Option<GuardSpec>,
    pub target: String,
    #[serde(default)]
    pub actions: Option<Value>,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(untagged)]
pub enum AlwaysSpec {
    One(TransitionSpec),
    Many(Vec<TransitionSpec>),
}

impl AlwaysSpec {
    pub fn as_slice(&self) -> &[TransitionSpec] {
        match self {
            AlwaysSpec::One(t) => std::slice::from_ref(t),
            AlwaysSpec::Many(v) => v.as_slice(),
        }
    }
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct InvokeEdge {
    pub target: String,
    #[serde(default)]
    pub actions: Option<Value>,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct InvokeSpec {
    pub src: String,
    #[serde(default)]
    pub input: Option<String>,
    #[serde(rename = "onDone", default)]
    pub on_done: Option<InvokeEdge>,
    #[serde(rename = "onError", default)]
    pub on_error: Option<InvokeEdge>,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct StateSpec {
    #[serde(rename = "type", default)]
    pub state_type: Option<String>,
    #[serde(default)]
    pub meta: Option<Value>,
    #[serde(default)]
    pub entry: Option<Value>,
    #[serde(default)]
    pub always: Option<AlwaysSpec>,
    #[serde(default)]
    pub invoke: Option<InvokeSpec>,
}

impl StateSpec {
    pub fn is_final(&self) -> bool {
        self.state_type.as_deref() == Some("final")
    }
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct MachineSpec {
    pub id: String,
    pub version: String,
    #[serde(default)]
    pub description: Option<String>,
    pub initial: String,
    #[serde(default)]
    pub meta: Option<Value>,
    pub states: BTreeMap<String, StateSpec>,
}

// ---------------------------------------------------------------------------
// Validated ChartPack
// ---------------------------------------------------------------------------

/// Loaded, fail-closed validated declarative graph & decision-tree pack.
#[derive(Clone, Debug)]
pub struct ChartPack {
    pub switch: DecideSwitch,
    pub triggers: TriggerMatcher,
    pub machines: BTreeMap<String, MachineSpec>,
    pub fast_path_sure_floor: f64,
    pub max_escalations: usize,
}

impl ChartPack {
    /// Load and validate all JSON charts in `dir` (fail-closed on any schema or reference error).
    pub fn load_dir(dir: &Path) -> Result<Self> {
        let mut files = BTreeMap::new();
        for entry in std::fs::read_dir(dir)
            .with_context(|| format!("read chart pack directory {}", dir.display()))?
        {
            let entry = entry?;
            let path = entry.path();
            if path.extension().and_then(|s| s.to_str()) != Some("json") {
                continue;
            }
            let name = path
                .file_name()
                .and_then(|s| s.to_str())
                .ok_or_else(|| anyhow::anyhow!("non-UTF8 chart filename"))?
                .to_string();
            let raw = std::fs::read_to_string(&path)
                .with_context(|| format!("read chart {}", path.display()))?;
            let val: Value = serde_json::from_str(&raw)
                .with_context(|| format!("parse JSON in {}", path.display()))?;
            files.insert(name, val);
        }
        Self::from_json_map(files)
    }

    /// Construct and validate a `ChartPack` from an in-memory map of `filename -> JSON value`.
    pub fn from_json_map(files: BTreeMap<String, Value>) -> Result<Self> {
        let sw_val = files
            .get("decide-switch.json")
            .ok_or_else(|| anyhow::anyhow!("chart pack missing decide-switch.json"))?;
        let switch: DecideSwitch = serde_json::from_value(sw_val.clone())
            .context("parse decide-switch.json")?;
        let triggers = TriggerMatcher::from_json(files.get("triggers.json"))?;

        let mut machines = BTreeMap::new();
        for (name, val) in &files {
            if name.ends_with(".graph.json") || name.ends_with(".tree.json") {
                let m: MachineSpec = serde_json::from_value(val.clone())
                    .with_context(|| format!("parse state machine {name}"))?;
                machines.insert(name.clone(), m);
            }
        }

        for req in [
            "waking.graph.json",
            "loop_dance.graph.json",
            "mode_select.tree.json",
            "partner_critic.tree.json",
            "which_tool.tree.json",
        ] {
            if !machines.contains_key(req) {
                bail!("chart pack missing required state machine {req}");
            }
        }

        let fast_path_sure_floor = switch
            .fast_path_sure_floor
            .or_else(|| {
                machines["waking.graph.json"]
                    .meta
                    .as_ref()
                    .and_then(|m| m.get("fast_path_sure_floor"))
                    .and_then(|v| v.as_f64())
            })
            .unwrap_or(DEFAULT_SURE_FLOOR);
        if !fast_path_sure_floor.is_finite() || fast_path_sure_floor < 0.0 {
            bail!("fast_path_sure_floor must be finite >= 0, got {fast_path_sure_floor}");
        }

        let max_escalations = match machines["loop_dance.graph.json"]
            .meta
            .as_ref()
            .and_then(|m| m.get("max_escalations"))
        {
            None => 1usize,
            Some(v) => {
                let n = v.as_u64().ok_or_else(|| {
                    anyhow::anyhow!(
                        "loop_dance.graph.json: meta.max_escalations must be a non-negative integer, got {v}"
                    )
                })?;
                if n > 4 {
                    bail!("loop_dance.graph.json: meta.max_escalations must be <= 4, got {n}");
                }
                n as usize
            }
        };

        let pack = Self {
            switch,
            triggers,
            machines,
            fast_path_sure_floor,
            max_escalations,
        };
        pack.validate()?;
        Ok(pack)
    }

    /// Fail-closed structural and safety invariant validator run at pack load.
    pub fn validate(&self) -> Result<()> {
        // 1. Validate every state machine: initial, targets, child chart refs, reachability
        for (fname, m) in &self.machines {
            if !m.states.contains_key(&m.initial) {
                bail!("{fname}: missing initial state {:?}", m.initial);
            }
            let mut edges: BTreeMap<&str, Vec<&str>> = BTreeMap::new();
            for (sname, sdef) in &m.states {
                if sdef.is_final() {
                    continue;
                }
                let mut targets: Vec<&str> = Vec::new();
                if let Some(alw) = &sdef.always {
                    for tr in alw.as_slice() {
                        targets.push(tr.target.as_str());
                    }
                }
                if let Some(inv) = &sdef.invoke {
                    if inv.src.ends_with(".tree") || inv.src.ends_with(".graph") {
                        let child_file = format!("{}.json", inv.src);
                        if !self.machines.contains_key(&child_file) {
                            bail!("{fname}.{sname}: dangling child chart reference {child_file}");
                        }
                    }
                    if let Some(ed) = &inv.on_done {
                        targets.push(ed.target.as_str());
                    }
                    if let Some(er) = &inv.on_error {
                        targets.push(er.target.as_str());
                    }
                }
                if targets.is_empty() {
                    bail!("{fname}.{sname}: non-final state has zero outgoing transitions");
                }
                for &t in &targets {
                    if !m.states.contains_key(t) {
                        bail!("{fname}.{sname}: dangling transition target {t:?}");
                    }
                }
                edges.insert(sname.as_str(), targets);
            }
            let mut visited: BTreeSet<&str> = BTreeSet::new();
            let mut q = VecDeque::new();
            visited.insert(m.initial.as_str());
            q.push_back(m.initial.as_str());
            while let Some(cur) = q.pop_front() {
                if let Some(nxts) = edges.get(cur) {
                    for &nxt in nxts {
                        if visited.insert(nxt) {
                            q.push_back(nxt);
                        }
                    }
                }
            }
            let unreachable: Vec<&String> = m
                .states
                .keys()
                .filter(|k| !visited.contains(k.as_str()))
                .collect();
            if !unreachable.is_empty() {
                bail!("{fname}: unreachable states {unreachable:?}");
            }
        }

        // 2. Validate every decide-switch row points to an existing subtree routed in waking.graph.json
        let waking = &self.machines["waking.graph.json"];
        let dispatch = waking
            .states
            .get("dispatch_subtree")
            .ok_or_else(|| anyhow::anyhow!("waking.graph.json missing dispatch_subtree state"))?;
        let mut routed_subtrees: BTreeSet<String> = BTreeSet::new();
        if let Some(alw) = &dispatch.always {
            for tr in alw.as_slice() {
                if let Some(g) = &tr.guard {
                    if g.name() == "subtreeIs" {
                        if let Some(st) = g.param_str("subtree") {
                            routed_subtrees.insert(st.to_string());
                        }
                    }
                }
            }
        }
        let mut seen_switch_keys: BTreeSet<(&str, &str)> = BTreeSet::new();
        for row in &self.switch.rows {
            if !seen_switch_keys.insert((row.use_name.as_str(), row.kind.as_str())) {
                bail!(
                    "decide-switch.json: duplicate switch row ({}, {})",
                    row.use_name,
                    row.kind
                );
            }
            let file = format!("{}.json", row.subtree);
            if !self.machines.contains_key(&file) {
                bail!("decide-switch.json: dangling subtree {file} for ({}, {})", row.use_name, row.kind);
            }
            if !routed_subtrees.contains(&row.subtree) {
                bail!(
                    "decide-switch.json: subtree {} not routed in waking.graph.json",
                    row.subtree
                );
            }
        }

        // 3. Validate loop_dance.graph.json fail-closed `treeFailed -> torn` guards after every child .tree
        let ld = &self.machines["loop_dance.graph.json"];
        for state_name in ["tool_guard_check", "tool_guard_read", "critic_read"] {
            let st = ld
                .states
                .get(state_name)
                .ok_or_else(|| anyhow::anyhow!("loop_dance.graph.json missing state {state_name}"))?;
            let first = st
                .always
                .as_ref()
                .and_then(|a| a.as_slice().first())
                .ok_or_else(|| anyhow::anyhow!("loop_dance.graph.json.{state_name} missing always guards"))?;
            let ok = first.guard.as_ref().is_some_and(|g| g.name() == "treeFailed")
                && first.target == "torn";
            if !ok {
                bail!(
                    "loop_dance.graph.json.{state_name} must begin with fail-closed `treeFailed -> torn` guard"
                );
            }
        }

        // 4. Validate which_tool.tree.json never permits `none` in its `required` state
        let wt = &self.machines["which_tool.tree.json"];
        let req = wt
            .states
            .get("required")
            .ok_or_else(|| anyhow::anyhow!("which_tool.tree.json missing required state"))?;
        if let Some(alw) = &req.always {
            for tr in alw.as_slice() {
                if tr.target != "look" && tr.target != "make" {
                    bail!(
                        "which_tool.tree.json.required may only target look or make, found {:?}",
                        tr.target
                    );
                }
            }
        }

        Ok(())
    }

    pub fn lookup_row(&self, use_name: &str, kind: &str) -> Option<&SwitchRow> {
        self.switch
            .rows
            .iter()
            .find(|r| r.use_name == use_name && r.kind == kind)
    }
}

// ---------------------------------------------------------------------------
// Execution telemetry & I/O contracts
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WakeStatus {
    Answered,
    Unrouted,
    Torn,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct GraphTrace {
    pub machine: String,
    pub steps: Vec<String>,
    pub escalations: usize,
    pub escalation_capped: bool,
    pub final_state: String,
}

impl GraphTrace {
    fn new(machine: &str) -> Self {
        Self {
            machine: machine.to_string(),
            steps: Vec::new(),
            escalations: 0,
            escalation_capped: false,
            final_state: String::new(),
        }
    }

    fn push(&mut self, step: impl Into<String>) {
        self.steps.push(step.into());
    }

    fn finish(&mut self, state: &str) {
        self.steps.push(state.to_string());
        self.final_state = state.to_string();
    }
}

/// Inputs supplied to `ChartPack::run_decide`: the Nano prelude's head, and optionally a second classifier's
/// probabilities (`chord_*`), consulted when the head is not sure.
#[derive(Clone, Debug, Default)]
pub struct DecideInput {
    pub use_name: String,
    pub kind: String,
    pub state: String,
    pub tool_required: bool,
    pub offers_none: bool,
    pub head_probs: Option<BTreeMap<String, f64>>,
    pub head_verdict: Option<String>,
    pub head_failed: bool,
    pub chord_probs: Option<BTreeMap<String, f64>>,
    pub chord_enabled: bool,
}

#[derive(Clone, Debug)]
pub struct DecideOutcome {
    pub status: WakeStatus,
    pub verdict: Option<String>,
    pub probs: BTreeMap<String, f64>,
    pub confidence: f64,
    pub sure: f64,
    pub used_chord: bool,
    pub journal_facts: JournalFacts,
    pub why: Option<String>,
    pub trace: GraphTrace,
}

/// Embedded Nano `"auto"` probe signals for `mode_select.tree.json`.
#[derive(Clone, Debug, Default)]
pub struct ModeProbeSignals {
    pub deep_reasoning_or_planning: bool,
    pub moderate_reasoning: bool,
    pub direct_json_or_simple_tool: bool,
}

/// Post-turn Embedded Nano critic signals for `partner_critic.tree.json` (the post-turn critic).
#[derive(Clone, Debug, Default)]
pub struct CriticSignals {
    pub tool_contract_tear: bool,
    pub negation_mismatch: bool,
    pub silent_stall: bool,
}

/// Inputs supplied to `ChartPack::run_loop_dance`.
#[derive(Clone, Debug)]
pub struct LoopDanceInput {
    pub explicit_mode: FinalMode,
    pub reasoning_effort: Option<String>,
    pub state: String,
    pub has_tool_context: bool,
    pub tool_required: bool,
    pub mode_probe: ModeProbeSignals,
    pub mode_tree_failed: bool,
    pub tool_tree_failed: bool,
    pub critic_signals_per_attempt: Vec<CriticSignals>,
    pub critic_tree_failed: bool,
    /// Relative hidden-state contraction `||h_k - h_{k-1}|| / ||h_k||` after each pass (pass 2, pass 3, ...).
    pub pass_deltas: Vec<f64>,
    pub eps_halt: f64,
    /// Optional fixed loop pass count pinned by the mounted generative model (e.g. `K = 3`).
    pub fixed_loop_passes: Option<usize>,
}

impl Default for LoopDanceInput {
    fn default() -> Self {
        Self {
            explicit_mode: FinalMode::Auto,
            reasoning_effort: None,
            state: String::new(),
            has_tool_context: false,
            tool_required: false,
            mode_probe: ModeProbeSignals::default(),
            mode_tree_failed: false,
            tool_tree_failed: false,
            critic_signals_per_attempt: vec![CriticSignals::default()],
            critic_tree_failed: false,
            pass_deltas: Vec::new(),
            eps_halt: 0.02,
            fixed_loop_passes: None,
        }
    }
}

#[derive(Clone, Debug)]
pub struct LoopDanceOutcome {
    pub status: WakeStatus,
    pub final_branch: Option<FinalBranch>,
    pub auto_routed: bool,
    pub loop_budget: usize,
    pub loop_passes_used: usize,
    pub escalations: usize,
    pub escalation_capped: bool,
    pub journal_facts: JournalFacts,
    pub why: Option<String>,
    pub trace: GraphTrace,
}

/// Returns `(best_label, best_prob, competing_log_odds, valid)`.
/// `valid` is `false` whenever any entry is non-finite or negative, or `sure` is non-finite.
fn probs_summary(probs: &BTreeMap<String, f64>) -> (Option<String>, f64, f64, bool) {
    if probs.is_empty() {
        return (None, 0.0, 0.0, true);
    }
    for &p in probs.values() {
        if !p.is_finite() || p < 0.0 {
            return (None, 0.0, 0.0, false);
        }
    }
    let vals: Vec<f64> = probs.values().copied().collect();
    let sure = competing_log_odds(&vals);
    if !sure.is_finite() {
        return (None, 0.0, 0.0, false);
    }
    let mut best_k: Option<&String> = None;
    let mut best_p = f64::NEG_INFINITY;
    for (k, &p) in probs {
        if p > best_p {
            best_p = p;
            best_k = Some(k);
        }
    }
    (best_k.cloned(), best_p.max(0.0), sure, true)
}

impl ChartPack {
    /// The decide flow charted by `waking.graph.json`, for a `/v1/decide` or `/v1/advise` ask.
    pub fn run_decide(&self, input: &DecideInput) -> DecideOutcome {
        let mut trace = GraphTrace::new(&self.machines["waking.graph.json"].id);
        trace.push("classify");
        let journal_facts = self.triggers.extract_journal_facts(&input.state);

        let Some(row) = self.lookup_row(&input.use_name, &input.kind) else {
            trace.finish("unrouted");
            return DecideOutcome {
                status: WakeStatus::Unrouted,
                verdict: None,
                probs: BTreeMap::new(),
                confidence: 0.0,
                sure: 0.0,
                used_chord: false,
                journal_facts,
                why: Some(format!("no switch row for ({}, {})", input.use_name, input.kind)),
                trace,
            };
        };
        if row.is_held() {
            trace.finish("unrouted");
            return DecideOutcome {
                status: WakeStatus::Unrouted,
                verdict: None,
                probs: BTreeMap::new(),
                confidence: 0.0,
                sure: 0.0,
                used_chord: false,
                journal_facts,
                why: Some(format!(
                    "switch row ({}, {}) held ({})",
                    row.use_name,
                    row.kind,
                    row.status.as_deref().unwrap_or("held")
                )),
                trace,
            };
        }

        trace.push("nano_prelude");
        trace.push("dispatch_subtree");
        trace.push(format!("subtree:{}", row.subtree));

        if input.head_failed {
            trace.push("check_chord");
            trace.finish("torn");
            return DecideOutcome {
                status: WakeStatus::Torn,
                verdict: None,
                probs: BTreeMap::new(),
                confidence: 0.0,
                sure: 0.0,
                used_chord: false,
                journal_facts,
                why: Some(format!("subtree {} failed", row.subtree)),
                trace,
            };
        }

        let mut probs = input.head_probs.clone().unwrap_or_default();
        let (mut verdict, mut confidence, mut sure, probs_valid) = probs_summary(&probs);
        if !probs_valid {
            trace.finish("unrouted");
            return DecideOutcome {
                status: WakeStatus::Unrouted,
                verdict: None,
                probs,
                confidence: 0.0,
                sure: 0.0,
                used_chord: false,
                journal_facts,
                why: Some("non-finite or negative head probability".into()),
                trace,
            };
        }
        if verdict.is_none() {
            verdict = input.head_verdict.clone();
        }

        // Specialize which_tool.tree invariants (`toolRequired` flip switch & belowFloor -> not_sure/unrouted)
        if row.subtree == "which_tool.tree" {
            if probs.is_empty() && verdict.is_none() {
                trace.finish("unrouted");
                return DecideOutcome {
                    status: WakeStatus::Unrouted,
                    verdict: None,
                    probs,
                    confidence: 0.0,
                    sure: 0.0,
                    used_chord: false,
                    journal_facts,
                    why: Some("no answer from which_tool head".into()),
                    trace,
                };
            }
            if input.tool_required {
                // Exclude `"none"` and renormalize over `{look, make}` BEFORE computing `confidence`,
                // `sure`, and the `belowFloor` check so `P(none)` never masks a `look`/`make` tie.
                trace.push("which_tool:required");
                if !probs.is_empty() {
                    let p_look = probs.get("look").copied().unwrap_or(0.0);
                    let p_make = probs.get("make").copied().unwrap_or(0.0);
                    let sum = p_look + p_make;
                    if !sum.is_finite() || sum <= 0.0 {
                        trace.push("which_tool:not_sure");
                        trace.finish("unrouted");
                        return DecideOutcome {
                            status: WakeStatus::Unrouted,
                            verdict: None,
                            probs: BTreeMap::new(),
                            confidence: 0.0,
                            sure: 0.0,
                            used_chord: false,
                            journal_facts,
                            why: Some("tool_required: zero probability mass on look/make".into()),
                            trace,
                        };
                    }
                    let mut filtered = BTreeMap::new();
                    filtered.insert("look".into(), p_look / sum);
                    filtered.insert("make".into(), p_make / sum);
                    probs = filtered;
                    let (fv, fc, fs, fvalid) = probs_summary(&probs);
                    if !fvalid {
                        trace.push("which_tool:not_sure");
                        trace.finish("unrouted");
                        return DecideOutcome {
                            status: WakeStatus::Unrouted,
                            verdict: None,
                            probs,
                            confidence: 0.0,
                            sure: 0.0,
                            used_chord: false,
                            journal_facts,
                            why: Some("tool_required: non-finite renormalized probabilities".into()),
                            trace,
                        };
                    }
                    verdict = fv;
                    confidence = fc;
                    sure = fs;
                }
                if !sure.is_finite() || sure < self.fast_path_sure_floor {
                    trace.push("which_tool:not_sure");
                    trace.finish("unrouted");
                    return DecideOutcome {
                        status: WakeStatus::Unrouted,
                        verdict: None,
                        probs,
                        confidence: 0.0,
                        sure: if sure.is_finite() { sure } else { 0.0 },
                        used_chord: false,
                        journal_facts,
                        why: Some("not sure — look/make below competing_log_odds floor under tool_required".into()),
                        trace,
                    };
                }
                let settled = match verdict.as_deref() {
                    Some("look") => "look",
                    Some("make") => "make",
                    _ => {
                        let p_look = probs.get("look").copied().unwrap_or(0.0);
                        let p_make = probs.get("make").copied().unwrap_or(0.0);
                        if p_look >= p_make { "look" } else { "make" }
                    }
                };
                verdict = Some(settled.to_string());
                trace.push(format!("which_tool:{settled}"));
            } else {
                if !sure.is_finite() || sure < self.fast_path_sure_floor {
                    trace.push("which_tool:not_sure");
                    trace.finish("unrouted");
                    return DecideOutcome {
                        status: WakeStatus::Unrouted,
                        verdict: None,
                        probs,
                        confidence: 0.0,
                        sure: if sure.is_finite() { sure } else { 0.0 },
                        used_chord: false,
                        journal_facts,
                        why: Some("not sure — below competing_log_odds floor; never mapped to none".into()),
                        trace,
                    };
                }
                if verdict.as_deref() == Some("none") {
                    if !input.offers_none {
                        trace.finish("torn");
                        return DecideOutcome {
                            status: WakeStatus::Torn,
                            verdict: None,
                            probs,
                            confidence: 0.0,
                            sure,
                            used_chord: false,
                            journal_facts,
                            why: Some("head named none when ask did not offer none".into()),
                            trace,
                        };
                    }
                    trace.push("which_tool:none");
                } else if matches!(verdict.as_deref(), Some("look") | Some("make")) {
                    trace.push(format!("which_tool:{}", verdict.as_deref().unwrap()));
                } else {
                    trace.finish("torn");
                    return DecideOutcome {
                        status: WakeStatus::Torn,
                        verdict: None,
                        probs,
                        confidence: 0.0,
                        sure,
                        used_chord: false,
                        journal_facts,
                        why: Some("head named an option which_tool.tree does not chart".into()),
                        trace,
                    };
                }
            }
        } else if (row.subtree == "extras_route.tree" || row.subtree == "extras_explore.tree")
            && !probs.is_empty()
            && (!sure.is_finite() || sure < self.fast_path_sure_floor)
        {
            trace.push("not_sure");
            trace.finish("unrouted");
            return DecideOutcome {
                status: WakeStatus::Unrouted,
                verdict: None,
                probs,
                confidence: 0.0,
                sure: if sure.is_finite() { sure } else { 0.0 },
                used_chord: false,
                journal_facts,
                why: Some(format!("{} below competing_log_odds floor", row.subtree)),
                trace,
            };
        }

        trace.push("check_chord");
        let mut used_chord = false;
        let fast_path_clear = sure.is_finite() && sure >= self.fast_path_sure_floor;
        if !fast_path_clear && input.chord_enabled {
            if let Some(cp) = &input.chord_probs {
                trace.push("chord_decide");
                let (cv, cc, cs, cvalid) = probs_summary(cp);
                if !cvalid {
                    trace.finish("unrouted");
                    return DecideOutcome {
                        status: WakeStatus::Unrouted,
                        verdict: None,
                        probs: cp.clone(),
                        confidence: 0.0,
                        sure: 0.0,
                        used_chord: true,
                        journal_facts,
                        why: Some("non-finite or negative chord probability".into()),
                        trace,
                    };
                }
                probs = cp.clone();
                verdict = cv;
                confidence = cc;
                sure = cs;
                used_chord = true;
            }
        }

        trace.push("assemble");
        if probs.is_empty() && verdict.is_none() {
            trace.finish("unrouted");
            return DecideOutcome {
                status: WakeStatus::Unrouted,
                verdict: None,
                probs,
                confidence: 0.0,
                sure: 0.0,
                used_chord,
                journal_facts,
                why: Some("no answer produced".into()),
                trace,
            };
        }

        trace.finish("answered");
        DecideOutcome {
            status: WakeStatus::Answered,
            verdict,
            probs,
            confidence,
            sure,
            used_chord,
            journal_facts,
            why: None,
            trace,
        }
    }

    /// The chat-turn flow charted by `loop_dance.graph.json`: choose a final branch, answer, read the post-turn critic,
    /// and escalate Deterministic -> Reasoning within `max_escalations`.
    pub fn run_loop_dance(&self, input: &LoopDanceInput) -> LoopDanceOutcome {
        let mut trace = GraphTrace::new(&self.machines["loop_dance.graph.json"].id);
        let journal_facts = self.triggers.extract_journal_facts(&input.state);

        // Sync Point 1: pre_wake (`mode_select.tree`)
        trace.push("pre_wake");
        trace.push("tool_guard_check");
        if input.mode_tree_failed {
            trace.finish("torn");
            return LoopDanceOutcome {
                status: WakeStatus::Torn,
                final_branch: None,
                auto_routed: false,
                loop_budget: 0,
                loop_passes_used: 0,
                escalations: 0,
                escalation_capped: false,
                journal_facts,
                why: Some("mode_select.tree failed".into()),
                trace,
            };
        }

        let (mut branch, mut loop_budget, auto_routed) = match input.explicit_mode {
            FinalMode::Reasoning => (FinalBranch::Reasoning, 3usize, false),
            FinalMode::Deterministic => (FinalBranch::Deterministic, 1usize, false),
            FinalMode::Auto => {
                if let Some((b, k)) = input
                    .reasoning_effort
                    .as_deref()
                    .and_then(FinalMode::branch_from_effort)
                {
                    (b, k, false)
                } else if input.mode_probe.deep_reasoning_or_planning {
                    (FinalBranch::Reasoning, 3, true)
                } else if input.mode_probe.moderate_reasoning {
                    (FinalBranch::Reasoning, 2, true)
                } else if input.mode_probe.direct_json_or_simple_tool {
                    (FinalBranch::Deterministic, 1, true)
                } else {
                    (FinalBranch::Deterministic, 2, true)
                }
            }
        };
        if let Some(k) = input.fixed_loop_passes {
            loop_budget = k.max(1);
        }

        if input.has_tool_context {
            trace.push("tool_guard");
            trace.push("tool_guard_read");
            if input.tool_tree_failed {
                trace.finish("torn");
                return LoopDanceOutcome {
                    status: WakeStatus::Torn,
                    final_branch: Some(branch),
                    auto_routed,
                    loop_budget,
                    loop_passes_used: 0,
                    escalations: 0,
                    escalation_capped: false,
                    journal_facts,
                    why: Some("which_tool.tree failed".into()),
                    trace,
                };
            }
        }

        let mut total_passes_used = 0usize;
        let mut escalations = 0usize;
        let mut escalation_capped = false;
        let mut attempt = 0usize;

        loop {
            // Sync Point 2: trunk_pass -> in_loop_lens -> loop_decide
            let mut pass = 1usize;
            loop {
                trace.push(format!("trunk_pass:k={pass}"));
                trace.push("in_loop_lens");
                trace.push("loop_decide");
                total_passes_used += 1;

                let delta = if pass >= 2 {
                    input.pass_deltas.get(pass - 2).copied()
                } else {
                    None
                };
                let converged = delta.is_some_and(|d| d < input.eps_halt);
                if pass < loop_budget && !converged {
                    pass += 1;
                    continue;
                }
                break;
            }

            match branch {
                FinalBranch::Reasoning => trace.push("final_reasoning"),
                FinalBranch::Deterministic => trace.push("final_deterministic"),
            }

            // Sync Point 3: post_turn (`partner_critic.tree`)
            trace.push("post_turn");
            trace.push("critic_read");
            if input.critic_tree_failed {
                trace.finish("torn");
                return LoopDanceOutcome {
                    status: WakeStatus::Torn,
                    final_branch: Some(branch),
                    auto_routed,
                    loop_budget,
                    loop_passes_used: total_passes_used,
                    escalations,
                    escalation_capped,
                    journal_facts,
                    why: Some("partner_critic.tree failed".into()),
                    trace,
                };
            }

            let sig = input
                .critic_signals_per_attempt
                .get(attempt)
                .cloned()
                .unwrap_or_default();
            let bar_stopped_down = journal_facts.journal_state == JournalState::Down;
            let critic_wants_escalation =
                sig.tool_contract_tear || sig.negation_mismatch || sig.silent_stall || bar_stopped_down;

            if !critic_wants_escalation {
                trace.escalations = escalations;
                trace.escalation_capped = escalation_capped;
                trace.finish("done");
                return LoopDanceOutcome {
                    status: WakeStatus::Answered,
                    final_branch: Some(branch),
                    auto_routed,
                    loop_budget,
                    loop_passes_used: total_passes_used,
                    escalations,
                    escalation_capped,
                    journal_facts,
                    why: None,
                    trace,
                };
            }

            if branch == FinalBranch::Deterministic && escalations < self.max_escalations {
                escalations += 1;
                attempt += 1;
                trace.push("escalate_to_reasoning");
                // forceReasoningAndFullLoop: switch to Final 1 (reasoning) and raise loop_budget -> 3 (or pinned K)
                branch = FinalBranch::Reasoning;
                loop_budget = input.fixed_loop_passes.unwrap_or(3).max(1);
                continue;
            }

            escalation_capped = true;
            trace.escalations = escalations;
            trace.escalation_capped = true;
            trace.finish("done");
            return LoopDanceOutcome {
                status: WakeStatus::Answered,
                final_branch: Some(branch),
                auto_routed,
                loop_budget,
                loop_passes_used: total_passes_used,
                escalations,
                escalation_capped,
                journal_facts,
                why: Some("escalation cap reached".into()),
                trace,
            };
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn minimal_pack_files() -> BTreeMap<String, Value> {
        let mut m = BTreeMap::new();
        m.insert(
            "decide-switch.json".into(),
            json!({
                "id": "small-pack-decide-switch",
                "version": "v1.0.0-small-pack",
                "fast_path_sure_floor": 2.772589,
                "rows": [
                    { "use": "want_look", "kind": "choice", "subtree": "which_tool.tree", "head": "which_tool" },
                    { "use": "well_trim", "kind": "noul", "subtree": "noul.tree", "head": "noul_pairm" },
                    { "use": "future_leg", "kind": "choice", "subtree": "which_tool.tree", "head": "choice", "status": "WAIT_CORPUS" }
                ]
            }),
        );
        m.insert(
            "triggers.json".into(),
            json!({
                "version": "v1.0.0-small-pack",
                "outage": ["oom-killed", "not answering"],
                "calm": []
            }),
        );
        m.insert(
            "waking.graph.json".into(),
            json!({
                "id": "small-pack-decide",
                "version": "v1.0.0-small-pack",
                "initial": "classify",
                "meta": { "fast_path_sure_floor": 2.772589, "sure_metric": "competing_log_odds" },
                "states": {
                    "classify": {
                        "always": [
                            { "guard": "isChatCompletion", "target": "loop_dance" },
                            { "guard": "unrouted", "target": "unrouted" },
                            { "target": "nano_prelude" }
                        ]
                    },
                    "loop_dance": { "invoke": { "src": "loop_dance.graph", "onDone": { "target": "answered" }, "onError": { "target": "torn" } } },
                    "nano_prelude": { "invoke": { "src": "nanoPrelude", "onDone": { "target": "dispatch_subtree" }, "onError": { "target": "torn" } } },
                    "dispatch_subtree": {
                        "always": [
                            { "guard": { "type": "subtreeIs", "params": { "subtree": "which_tool.tree" } }, "target": "which_tool" },
                            { "guard": { "type": "subtreeIs", "params": { "subtree": "noul.tree" } }, "target": "noul" },
                            { "target": "torn" }
                        ]
                    },
                    "which_tool": { "invoke": { "src": "which_tool.tree", "onDone": { "target": "assemble" }, "onError": { "target": "torn" } } },
                    "noul": { "invoke": { "src": "noul.tree", "onDone": { "target": "assemble" }, "onError": { "target": "torn" } } },
                    "assemble": {
                        "always": [
                            { "guard": "treeFailed", "target": "torn" },
                            { "guard": "treeDeclined", "target": "unrouted" },
                            { "target": "answered" }
                        ]
                    },
                    "answered": { "type": "final" },
                    "unrouted": { "type": "final", "meta": { "confidence": 0.0 } },
                    "torn": { "type": "final" }
                }
            }),
        );
        m.insert(
            "loop_dance.graph.json".into(),
            json!({
                "id": "small-pack-chat-turn",
                "version": "v1.0.0-small-pack",
                "initial": "pre_wake",
                "meta": { "max_escalations": 1 },
                "states": {
                    "pre_wake": { "invoke": { "src": "mode_select.tree", "onDone": { "target": "tool_guard_check" }, "onError": { "target": "torn" } } },
                    "tool_guard_check": {
                        "always": [
                            { "guard": "treeFailed", "target": "torn" },
                            { "guard": "hasToolContext", "target": "tool_guard" },
                            { "target": "trunk_pass" }
                        ]
                    },
                    "tool_guard": { "invoke": { "src": "which_tool.tree", "onDone": { "target": "tool_guard_read" }, "onError": { "target": "torn" } } },
                    "tool_guard_read": {
                        "always": [
                            { "guard": "treeFailed", "target": "torn" },
                            { "target": "trunk_pass" }
                        ]
                    },
                    "trunk_pass": { "invoke": { "src": "smallTrunkPass", "onDone": { "target": "in_loop_lens" }, "onError": { "target": "torn" } } },
                    "in_loop_lens": { "invoke": { "src": "presetTreeLens", "onDone": { "target": "loop_decide" }, "onError": { "target": "torn" } } },
                    "loop_decide": {
                        "always": [
                            { "guard": "shouldContinueLoop", "target": "trunk_pass" },
                            { "guard": "branchIsReasoning", "target": "final_reasoning" },
                            { "target": "final_deterministic" }
                        ]
                    },
                    "final_reasoning": { "invoke": { "src": "finalBranchReasoning", "onDone": { "target": "post_turn" }, "onError": { "target": "torn" } } },
                    "final_deterministic": { "invoke": { "src": "finalBranchDeterministic", "onDone": { "target": "post_turn" }, "onError": { "target": "torn" } } },
                    "post_turn": { "invoke": { "src": "partner_critic.tree", "onDone": { "target": "critic_read" }, "onError": { "target": "torn" } } },
                    "critic_read": {
                        "always": [
                            { "guard": "treeFailed", "target": "torn" },
                            { "guard": "criticPassed", "target": "done" },
                            { "guard": "canEscalateToReasoning", "target": "escalate_to_reasoning" },
                            { "target": "done" }
                        ]
                    },
                    "escalate_to_reasoning": { "entry": "forceReasoningAndFullLoop", "always": { "target": "trunk_pass" } },
                    "done": { "type": "final" },
                    "torn": { "type": "final" }
                }
            }),
        );
        m.insert(
            "mode_select.tree.json".into(),
            json!({
                "id": "small-mode-select",
                "version": "v1.0.0-small-pack",
                "initial": "check",
                "states": {
                    "check": { "always": [{ "target": "done" }] },
                    "done": { "type": "final" }
                }
            }),
        );
        m.insert(
            "partner_critic.tree.json".into(),
            json!({
                "id": "small-partner-critic",
                "version": "v1.0.0-small-pack",
                "initial": "check",
                "states": {
                    "check": { "always": [{ "target": "clear" }] },
                    "clear": { "type": "final" }
                }
            }),
        );
        m.insert(
            "which_tool.tree.json".into(),
            json!({
                "id": "small-pack-which-tool",
                "version": "v1.0.0-small-pack",
                "initial": "ask",
                "states": {
                    "ask": { "invoke": { "src": "head", "onDone": { "target": "read" }, "onError": { "target": "failed" } } },
                    "read": {
                        "always": [
                            { "guard": "belowFloor", "target": "not_sure" },
                            { "guard": "toolRequired", "target": "required" },
                            { "guard": "namedNoneOffered", "target": "none" },
                            { "target": "look" }
                        ]
                    },
                    "required": { "always": [{ "guard": "lookHeavier", "target": "look" }, { "target": "make" }] },
                    "not_sure": { "type": "final" },
                    "look": { "type": "final" },
                    "make": { "type": "final" },
                    "none": { "type": "final" },
                    "failed": { "type": "final" }
                }
            }),
        );
        m.insert(
            "noul.tree.json".into(),
            json!({
                "id": "small-pack-noul",
                "version": "v1.0.0-small-pack",
                "initial": "ask",
                "states": {
                    "ask": { "invoke": { "src": "head", "onDone": { "target": "done" }, "onError": { "target": "failed" } } },
                    "done": { "type": "final" },
                    "failed": { "type": "final" }
                }
            }),
        );
        m
    }

    #[test]
    fn decide_and_chat_turn_deterministic_routing_and_escalation_bound() {
        let pack = ChartPack::from_json_map(minimal_pack_files()).unwrap();

        // 1. explicit_mode=Deterministic -> K=1, clean critic -> done with 0 escalations
        let clean = pack.run_loop_dance(&LoopDanceInput {
            explicit_mode: FinalMode::Deterministic,
            critic_signals_per_attempt: vec![CriticSignals::default()],
            ..LoopDanceInput::default()
        });
        assert_eq!(clean.status, WakeStatus::Answered);
        assert_eq!(clean.final_branch, Some(FinalBranch::Deterministic));
        assert!(!clean.auto_routed);
        assert_eq!(clean.loop_passes_used, 1);
        assert_eq!(clean.escalations, 0);

        // 2. Auto mode selects Deterministic (K=1), critic catches tool tear -> escalates ONCE to Reasoning (K=3),
        //    and even if critic still flags on attempt 2, max_escalations=1 caps cleanly (never spins!)
        let esc = pack.run_loop_dance(&LoopDanceInput {
            explicit_mode: FinalMode::Auto,
            mode_probe: ModeProbeSignals { direct_json_or_simple_tool: true, ..Default::default() },
            has_tool_context: true,
            critic_signals_per_attempt: vec![
                CriticSignals { tool_contract_tear: true, ..Default::default() },
                CriticSignals { silent_stall: true, ..Default::default() },
            ],
            pass_deltas: vec![0.20, 0.15], // no early convergence -> runs all 3 escalated passes
            eps_halt: 0.02,
            ..LoopDanceInput::default()
        });
        assert_eq!(esc.status, WakeStatus::Answered);
        assert_eq!(esc.final_branch, Some(FinalBranch::Reasoning));
        assert!(esc.auto_routed);
        assert_eq!(esc.loop_budget, 3);
        assert_eq!(esc.loop_passes_used, 1 + 3);
        assert_eq!(esc.escalations, 1);
        assert!(esc.escalation_capped);
        assert!(esc.trace.steps.iter().any(|s| s == "escalate_to_reasoning"));

        // 3. Adaptive early-exit convergence halts Reasoning at K=2 when pass_delta < eps_halt
        let early = pack.run_loop_dance(&LoopDanceInput {
            explicit_mode: FinalMode::Reasoning,
            pass_deltas: vec![0.005],
            eps_halt: 0.02,
            ..LoopDanceInput::default()
        });
        assert_eq!(early.final_branch, Some(FinalBranch::Reasoning));
        assert_eq!(early.loop_passes_used, 2);

        // 4. Child .tree failure in pre_wake, tool_guard, or post_turn MUST fail closed to Torn
        for (mode_fail, tool_fail, critic_fail) in [
            (true, false, false),
            (false, true, false),
            (false, false, true),
        ] {
            let torn = pack.run_loop_dance(&LoopDanceInput {
                explicit_mode: FinalMode::Deterministic,
                has_tool_context: true,
                mode_tree_failed: mode_fail,
                tool_tree_failed: tool_fail,
                critic_tree_failed: critic_fail,
                ..LoopDanceInput::default()
            });
            assert_eq!(torn.status, WakeStatus::Torn);
            assert_eq!(torn.trace.final_state, "torn");
            assert_eq!(torn.escalations, 0);
        }
    }

    #[test]
    fn tool_required_blocks_none_and_unrouted_returns_zero_conf() {
        let pack = ChartPack::from_json_map(minimal_pack_files()).unwrap();

        // 1. Unmapped (use, kind) -> Unrouted with confidence 0.0
        let unmapped = pack.run_decide(&DecideInput {
            use_name: "unknown_use".into(),
            kind: "choice".into(),
            ..Default::default()
        });
        assert_eq!(unmapped.status, WakeStatus::Unrouted);
        assert_eq!(unmapped.confidence, 0.0);

        // 2. WAIT_CORPUS row -> Unrouted with confidence 0.0
        let held = pack.run_decide(&DecideInput {
            use_name: "future_leg".into(),
            kind: "choice".into(),
            ..Default::default()
        });
        assert_eq!(held.status, WakeStatus::Unrouted);
        assert_eq!(held.confidence, 0.0);

        // 3. which_tool: toolRequired=true excludes "none" & renormalizes over {look, make} BEFORE floor check:
        //    (a) Clear 19:1 make/look split (after dropping none) settles to "make" with renormalized confidence 0.95
        let mut probs_none_clear = BTreeMap::new();
        probs_none_clear.insert("none".into(), 0.80);
        probs_none_clear.insert("make".into(), 0.19);
        probs_none_clear.insert("look".into(), 0.01);
        let req = pack.run_decide(&DecideInput {
            use_name: "want_look".into(),
            kind: "choice".into(),
            tool_required: true,
            offers_none: true,
            head_probs: Some(probs_none_clear.clone()),
            ..Default::default()
        });
        assert_eq!(req.status, WakeStatus::Answered);
        assert_eq!(req.verdict.as_deref(), Some("make"));
        assert!((req.confidence - 0.95).abs() < 1e-9);
        assert!(!req.probs.contains_key("none"));

        //    (b) High P(none)=0.90 with tied look=0.05/make=0.05 MUST fail closed to Unrouted (confidence 0.0, sure 0.0)
        let mut probs_none_tie = BTreeMap::new();
        probs_none_tie.insert("none".into(), 0.90);
        probs_none_tie.insert("make".into(), 0.05);
        probs_none_tie.insert("look".into(), 0.05);
        let req_tie = pack.run_decide(&DecideInput {
            use_name: "want_look".into(),
            kind: "choice".into(),
            tool_required: true,
            offers_none: true,
            head_probs: Some(probs_none_tie.clone()),
            ..Default::default()
        });
        assert_eq!(req_tie.status, WakeStatus::Unrouted);
        assert_eq!(req_tie.confidence, 0.0);
        assert!(req_tie.sure.abs() < 1e-12);

        // 4. which_tool: toolRequired=false & offers_none=true & sure >= floor -> legal "none"
        let free = pack.run_decide(&DecideInput {
            use_name: "want_look".into(),
            kind: "choice".into(),
            tool_required: false,
            offers_none: true,
            head_probs: Some(probs_none_tie),
            ..Default::default()
        });
        assert_eq!(free.status, WakeStatus::Answered);
        assert_eq!(free.verdict.as_deref(), Some("none"));

        // 4b. NaN / Inf / negative probabilities MUST fail closed to Unrouted (never bypass floor check!)
        for bad_val in [f64::NAN, f64::INFINITY, -0.1] {
            let mut bad_p = BTreeMap::new();
            bad_p.insert("look".into(), bad_val);
            bad_p.insert("make".into(), 0.5);
            let res = pack.run_decide(&DecideInput {
                use_name: "want_look".into(),
                kind: "choice".into(),
                tool_required: false,
                head_probs: Some(bad_p),
                ..Default::default()
            });
            assert_eq!(res.status, WakeStatus::Unrouted);
            assert_eq!(res.confidence, 0.0);
            assert_eq!(res.sure, 0.0);
        }

        // 5. which_tool below floor -> Unrouted (confidence 0.0), NEVER "none"
        let mut probs_unsure = BTreeMap::new();
        probs_unsure.insert("none".into(), 0.55);
        probs_unsure.insert("look".into(), 0.45);
        let unsure = pack.run_decide(&DecideInput {
            use_name: "want_look".into(),
            kind: "choice".into(),
            tool_required: false,
            offers_none: true,
            head_probs: Some(probs_unsure),
            ..Default::default()
        });
        assert_eq!(unsure.status, WakeStatus::Unrouted);
        assert_eq!(unsure.confidence, 0.0);

        // 6. Uncertain noul (< floor) falls through to the second classifier's probabilities when enabled
        let mut noul_unsure = BTreeMap::new();
        noul_unsure.insert("yes".into(), 0.55);
        noul_unsure.insert("no".into(), 0.45);
        let mut chord_clear = BTreeMap::new();
        chord_clear.insert("yes".into(), 0.96);
        chord_clear.insert("no".into(), 0.04);
        let fused = pack.run_decide(&DecideInput {
            use_name: "well_trim".into(),
            kind: "noul".into(),
            head_probs: Some(noul_unsure),
            chord_probs: Some(chord_clear),
            chord_enabled: true,
            ..Default::default()
        });
        assert_eq!(fused.status, WakeStatus::Answered);
        assert!(fused.used_chord);
        assert_eq!(fused.verdict.as_deref(), Some("yes"));
    }

    #[test]
    fn fail_closed_validation_catches_broken_refs_and_missing_guards() {
        // Dangling target fails closed
        let mut bad_target = minimal_pack_files();
        bad_target.get_mut("noul.tree.json").unwrap()["states"]["ask"]["invoke"]["onDone"]["target"] =
            json!("nonexistent");
        assert!(ChartPack::from_json_map(bad_target).is_err());

        // Dangling switch subtree fails closed
        let mut bad_sub = minimal_pack_files();
        bad_sub.get_mut("decide-switch.json").unwrap()["rows"][0]["subtree"] = json!("ghost.tree");
        assert!(ChartPack::from_json_map(bad_sub).is_err());

        // Missing first-priority treeFailed -> torn guard in critic_read fails closed
        let mut bad_guard = minimal_pack_files();
        bad_guard.get_mut("loop_dance.graph.json").unwrap()["states"]["critic_read"]["always"] =
            json!([{ "guard": "criticPassed", "target": "done" }, { "target": "done" }]);
        assert!(ChartPack::from_json_map(bad_guard).is_err());

        // Duplicate (use, kind) row in decide-switch.json fails closed
        let mut dup_row = minimal_pack_files();
        let row0 = dup_row["decide-switch.json"]["rows"][0].clone();
        dup_row.get_mut("decide-switch.json").unwrap()["rows"].as_array_mut().unwrap().push(row0);
        assert!(ChartPack::from_json_map(dup_row).is_err());

        // Non-integer or > 4 meta.max_escalations in loop_dance.graph.json fails closed
        for bad_esc in [json!("1"), json!(1.5), json!(-1), json!(5)] {
            let mut bad_max = minimal_pack_files();
            bad_max.get_mut("loop_dance.graph.json").unwrap()["meta"]["max_escalations"] = bad_esc;
            assert!(ChartPack::from_json_map(bad_max).is_err());
        }

        // load_dir roundtrip from filesystem directory
        let td = tempfile::tempdir().unwrap();
        for (fname, val) in minimal_pack_files() {
            std::fs::write(td.path().join(fname), serde_json::to_string_pretty(&val).unwrap()).unwrap();
        }
        let disk_pack = ChartPack::load_dir(td.path()).unwrap();
        assert_eq!(disk_pack.switch.rows.len(), 3);
        assert_eq!(disk_pack.max_escalations, 1);
    }
}
