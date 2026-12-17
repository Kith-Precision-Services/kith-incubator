// SPDX-License-Identifier: Apache-2.0
//! Pure-Rust probability-space Harmony Chord fusion, unrolled preset-tree inner lens,
//! and Embedded Nano auto-mode router.
//!
//! Three clean-room building blocks:
//! 1. `SmallChord`: zero-init probability-space fusion gate
//!    `g = sigmoid(W_g * [small_h_proj; nano_h_proj; |p_s - 0.5|; |p_n - 0.5|] + b_g)`
//!    (`b_g = -6.0` default, or exact identity `g = 0` when `gate_enabled = false`),
//!    `p_chord = (1 - g) * p_small + g * p_nano` (renormalized, NaN-guarded, calibration-preserving).
//! 2. `PresetTreeLens`: unrolled inner preset-tree lens
//!    `a_i = sigmoid(apply_i(h))`, `h' = h + sum_i a_i * e_i` (zero-init exact identity).
//! 3. `AutoModeRouter`: maps Embedded Nano `route` / `which_tool` / `urgency` / `JournalFacts`
//!    signals to `(FinalBranch, loop_budget)` while strictly honoring explicit caller overrides.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};

use anyhow::{anyhow, bail, Context, Result};
use safetensors::tensor::{Dtype as StDtype, SafeTensors, TensorView};
use serde::{Deserialize, Serialize};

use crate::nano::infer::substrates::{competing_log_odds, JournalFacts, JournalState};

use super::config::{FinalBranch, FinalMode};
use super::graph::ModeProbeSignals;

static CHORD_ST_SEQ: AtomicU64 = AtomicU64::new(0);

/// Default fusion gate bias (`sigmoid(-6.0) ≈ 0.00247262`), keeping Small dominant at init.
pub const DEFAULT_CHORD_BIAS_INIT: f64 = -6.0;

#[inline]
fn sigmoid(x: f64) -> f64 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let ex = x.exp();
        ex / (1.0 + ex)
    }
}

fn validate_finite_slice(name: &str, xs: &[f64]) -> Result<()> {
    for (i, &v) in xs.iter().enumerate() {
        if !v.is_finite() {
            bail!("{name}[{i}] must be finite, got {v}");
        }
    }
    Ok(())
}

fn normalize_probs(name: &str, probs: &BTreeMap<String, f64>) -> Result<(BTreeMap<String, f64>, f64)> {
    if probs.is_empty() {
        bail!("{name}: probability map must be non-empty");
    }
    let mut sum = 0.0f64;
    for (k, &p) in probs {
        if !p.is_finite() || p < 0.0 {
            bail!("{name}[{k:?}] must be finite >= 0, got {p}");
        }
        sum += p;
    }
    if !sum.is_finite() || sum <= 0.0 {
        bail!("{name}: probability sum must be finite > 0, got {sum}");
    }
    let mut out = BTreeMap::new();
    let mut top = 0.0f64;
    for (k, &p) in probs {
        let q = p / sum;
        if q > top {
            top = q;
        }
        out.insert(k.clone(), q);
    }
    Ok((out, top))
}

// ---------------------------------------------------------------------------
// 1. Probability-space Chord fusion gate
// ---------------------------------------------------------------------------

/// Configuration for the probability-space fusion gate.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ChordGateConfig {
    pub small_proj_dim: usize,
    pub nano_proj_dim: usize,
    pub bias_init: f64,
    /// When `false`, forces exact identity `g = 0.0` (`p_chord = p_small`).
    pub gate_enabled: bool,
}

impl Default for ChordGateConfig {
    fn default() -> Self {
        Self {
            small_proj_dim: 16,
            nano_proj_dim: 16,
            bias_init: DEFAULT_CHORD_BIAS_INIT,
            gate_enabled: true,
        }
    }
}

impl ChordGateConfig {
    pub fn input_dim(&self) -> usize {
        self.small_proj_dim + self.nano_proj_dim + 2
    }

    pub fn validate(&self) -> Result<()> {
        if !self.bias_init.is_finite() {
            bail!("chord_gate.bias_init must be finite, got {}", self.bias_init);
        }
        Ok(())
    }
}

/// Learnable linear gate parameters `[small_h_proj; nano_h_proj; |p_s - 0.5|; |p_n - 0.5|] -> g`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ChordGateWeights {
    pub w_g: Vec<f64>,
    pub b_g: f64,
}

impl ChordGateWeights {
    /// Zero-initialized weights with `b_g = cfg.bias_init` (default `-6.0`).
    pub fn zero_init(cfg: &ChordGateConfig) -> Self {
        Self {
            w_g: vec![0.0; cfg.input_dim()],
            b_g: cfg.bias_init,
        }
    }

    pub fn validate(&self, cfg: &ChordGateConfig) -> Result<()> {
        if self.w_g.len() != cfg.input_dim() {
            bail!(
                "chord_gate.w_g len {} != expected input_dim {}",
                self.w_g.len(),
                cfg.input_dim()
            );
        }
        validate_finite_slice("chord_gate.w_g", &self.w_g)?;
        if !self.b_g.is_finite() {
            bail!("chord_gate.b_g must be finite, got {}", self.b_g);
        }
        Ok(())
    }
}

/// Output of probability-space Chord fusion.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ChordFusionResult {
    pub probs: BTreeMap<String, f64>,
    pub verdict: String,
    pub confidence: f64,
    pub sure: f64,
    pub gate_g: f64,
}

// ---------------------------------------------------------------------------
// 2. Unrolled Preset-Tree Inner Lens (`h' = h + sum_i a_i * e_i`)
// ---------------------------------------------------------------------------

/// One hop of the unrolled preset-tree inner lens:
/// `a_i = sigmoid(dot(apply_w, h) + apply_b)`, contribution `a_i * delta_e`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PresetTreeHop {
    pub name: String,
    pub apply_w: Vec<f64>,
    pub apply_b: f64,
    /// Residual shift `e_i` (zero-init so step-0 lens is exact identity `h' == h`).
    pub delta_e: Vec<f64>,
}

impl PresetTreeHop {
    pub fn zero_init(name: impl Into<String>, hidden: usize) -> Self {
        Self {
            name: name.into(),
            apply_w: vec![0.0; hidden],
            apply_b: 0.0,
            delta_e: vec![0.0; hidden],
        }
    }

    pub fn validate(&self, hidden: usize) -> Result<()> {
        if self.name.trim().is_empty() {
            bail!("preset_tree_hop.name must be non-empty");
        }
        if self.apply_w.len() != hidden {
            bail!(
                "preset_tree_hop {:?} apply_w len {} != hidden {hidden}",
                self.name,
                self.apply_w.len()
            );
        }
        if self.delta_e.len() != hidden {
            bail!(
                "preset_tree_hop {:?} delta_e len {} != hidden {hidden}",
                self.name,
                self.delta_e.len()
            );
        }
        validate_finite_slice("preset_tree_hop.apply_w", &self.apply_w)?;
        validate_finite_slice("preset_tree_hop.delta_e", &self.delta_e)?;
        if !self.apply_b.is_finite() {
            bail!("preset_tree_hop {:?} apply_b must be finite", self.name);
        }
        Ok(())
    }
}

/// Unrolled inner preset-tree lens operating in hidden space (`0` extra tokens):
/// `h' = h + sum_i sigmoid(apply_i(h)) * e_i`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PresetTreeLens {
    pub hidden: usize,
    pub hops: Vec<PresetTreeHop>,
}

impl PresetTreeLens {
    pub fn zero_init(hidden: usize, hop_names: &[&str]) -> Self {
        Self {
            hidden,
            hops: hop_names
                .iter()
                .map(|&n| PresetTreeHop::zero_init(n, hidden))
                .collect(),
        }
    }

    pub fn validate(&self) -> Result<()> {
        for hop in &self.hops {
            hop.validate(self.hidden)?;
        }
        Ok(())
    }

    /// Apply the unrolled preset-tree lens to `h`, returning `(h_prime, activations)`.
    pub fn apply(&self, h: &[f64]) -> Result<(Vec<f64>, Vec<f64>)> {
        if h.len() != self.hidden {
            bail!("preset_tree_lens: input hidden len {} != expected {}", h.len(), self.hidden);
        }
        validate_finite_slice("preset_tree_lens.h", h)?;
        let mut out = h.to_vec();
        let mut acts = Vec::with_capacity(self.hops.len());
        for hop in &self.hops {
            hop.validate(self.hidden)?;
            let mut dot = hop.apply_b;
            for (&w, &x) in hop.apply_w.iter().zip(h.iter()) {
                dot += w * x;
            }
            let a_i = sigmoid(dot);
            acts.push(a_i);
            for (y, &e) in out.iter_mut().zip(hop.delta_e.iter()) {
                *y += a_i * e;
            }
        }
        validate_finite_slice("preset_tree_lens.h_prime", &out)?;
        Ok((out, acts))
    }
}

// ---------------------------------------------------------------------------
// 3. Embedded Nano Auto-Mode Router
// ---------------------------------------------------------------------------

/// Signals produced by Embedded Nano pre-wake organs (`route_attr`, `which_tool`, `urgency`, `JournalFacts`)
/// plus deterministic request-intent detectors.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct NanoModeSignals {
    /// Route depth / planning complexity score in `[0.0, 1.0]`.
    pub route_depth: f64,
    /// Route stakes / blast-radius score in `[0.0, 1.0]`.
    pub route_stakes: f64,
    /// `which_tool` confidence in `[0.0, 1.0]`.
    pub which_tool_conf: f64,
    /// Optional `which_tool` verdict (`"look" | "make" | "none"`).
    pub which_tool_verdict: Option<String>,
    /// Urgency score in `[0.0, 1.0]`.
    pub urgency_score: f64,
    /// Deterministic `JournalFacts` extracted from request text.
    pub journal_facts: JournalFacts,
    /// Caller requested strict JSON / structured schema output.
    pub direct_json_requested: bool,
    /// Prompt explicitly asks the model to think or reason step-by-step (always routes `auto` -> Final 1).
    #[serde(default)]
    pub explicit_think_requested: bool,
    /// Prompt is a coding, planning, or tool-use turn (`tool_required`, `tools` attached, or coding/SWE cues;
    /// always routes `auto` -> Final 1).
    #[serde(default)]
    pub coding_or_tool_intent: bool,
}

/// Detect explicit user requests to think or show reasoning (e.g. `"think step by step"`).
/// Defined once and composed by both `serve.rs` and `nano_bridge.rs` so `auto` ALWAYS honours
/// explicit thinking requests on Final 1 (`FinalBranch::Reasoning`).
pub fn prompt_requests_thinking(text: &str) -> bool {
    let low = text.to_ascii_lowercase();
    const PHRASES: &[&str] = &[
        "think step by step",
        "think step-by-step",
        "step by step",
        "step-by-step",
        "reason step by step",
        "reason step-by-step",
        "show your reasoning",
        "show your work",
        "think through",
        "chain of thought",
        "chain-of-thought",
        "explain your reasoning",
        "<think>",
        "scratchpad",
        "step 1, step 2",
    ];
    PHRASES.iter().any(|p| low.contains(p))
}

/// Detect coding, software engineering, planning, or tool-use turns so `auto` ALWAYS routes
/// them to Final 1 (`FinalBranch::Reasoning`) and reserves Final 2 (`FinalBranch::Deterministic`)
/// for simple decide / strict JSON / route / direct lookup turns.
pub fn prompt_is_coding_or_tool(text: &str, tool_required: bool, has_tool_context: bool) -> bool {
    if tool_required || has_tool_context || text.contains("```") {
        return true;
    }
    let low = text.trim_start().to_ascii_lowercase();
    if low.starts_with("plan ") || low.starts_with("design a ") || low.starts_with("tools:") {
        return true;
    }
    const CUES: &[&str] = &[
        "tools:",
        "refactor",
        "debug ",
        "debugging",
        "stack trace",
        "traceback",
        "pull request",
        "git diff",
        "unit test",
        "cargo ",
        "pytest",
        "compile error",
        "compiler error",
        "fix the bug",
        "fix bug",
        "fix the panic",
        "write a function",
        "write code",
        "write rust",
        "write c++",
        "write typescript",
        "pub fn ",
        "pub struct ",
        "code review",
        "implement ",
        "implementing ",
        "migration plan",
        "rotation plan",
        "gate table",
        "src/",
        ".rs",
        ".py",
        ".ts",
        ".tsx",
        ".js",
        ".go",
        ".cpp",
        ".hpp",
        ".sql",
    ];
    CUES.iter().any(|c| low.contains(c))
}

/// Resolved dual-final branch & loop pass budget from `AutoModeRouter`.
#[derive(Clone, Debug)]
pub struct ModeRouteDecision {
    pub branch: FinalBranch,
    pub loop_budget: usize,
    pub auto_routed: bool,
    pub mode_probe: ModeProbeSignals,
    pub reason: String,
}

/// Routes `(explicit_mode, reasoning_effort, NanoModeSignals) -> (FinalBranch, loop_budget)`.
/// Strictly enforces precedence: explicit `explicit_mode` > `reasoning_effort` > Nano `"auto"`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct AutoModeRouter {
    pub deep_threshold: f64,
    pub moderate_threshold: f64,
    pub urgency_threshold: f64,
    pub simple_tool_conf: f64,
    /// Optional fixed middle loop pass count pinned for fixed-K looped architectures (e.g. `K = 3`
    /// on 24-layer `6..18 × 3` looped bodies pre-trained exclusively at native `loop_num_passes`).
    /// When `Some(k)`, every routing path preserves `k` instead of downgrading Final 2 or
    /// low-effort turns to `K = 1` / `K = 2`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fixed_loop_passes: Option<usize>,
}

impl Default for AutoModeRouter {
    fn default() -> Self {
        Self {
            deep_threshold: 0.65,
            moderate_threshold: 0.40,
            urgency_threshold: 0.70,
            simple_tool_conf: 0.85,
            fixed_loop_passes: None,
        }
    }
}

impl AutoModeRouter {
    pub fn with_fixed_loop_passes(mut self, k: usize) -> Self {
        self.fixed_loop_passes = Some(k);
        self
    }

    pub fn validate(&self) -> Result<()> {
        for (name, v) in [
            ("deep_threshold", self.deep_threshold),
            ("moderate_threshold", self.moderate_threshold),
            ("urgency_threshold", self.urgency_threshold),
            ("simple_tool_conf", self.simple_tool_conf),
        ] {
            if !v.is_finite() || !(0.0..=1.0).contains(&v) {
                bail!("auto_mode_router.{name} must be finite in [0, 1], got {v}");
            }
        }
        if self.moderate_threshold > self.deep_threshold {
            bail!(
                "auto_mode_router.moderate_threshold ({}) > deep_threshold ({})",
                self.moderate_threshold,
                self.deep_threshold
            );
        }
        if self.fixed_loop_passes == Some(0) {
            bail!("auto_mode_router.fixed_loop_passes must be >= 1 when set");
        }
        Ok(())
    }

    pub fn route(
        &self,
        explicit_mode: FinalMode,
        reasoning_effort: Option<&str>,
        sig: &NanoModeSignals,
    ) -> Result<ModeRouteDecision> {
        self.route_with_fixed_loop_passes(
            explicit_mode,
            reasoning_effort,
            sig,
            self.fixed_loop_passes,
        )
    }

    pub fn route_with_fixed_loop_passes(
        &self,
        explicit_mode: FinalMode,
        reasoning_effort: Option<&str>,
        sig: &NanoModeSignals,
        fixed_loop_passes: Option<usize>,
    ) -> Result<ModeRouteDecision> {
        self.validate()?;
        if fixed_loop_passes == Some(0) {
            bail!("fixed_loop_passes must be >= 1 when set");
        }
        let pin = |dynamic_k: usize| fixed_loop_passes.unwrap_or(dynamic_k).max(1);
        for (name, v) in [
            ("route_depth", sig.route_depth),
            ("route_stakes", sig.route_stakes),
            ("which_tool_conf", sig.which_tool_conf),
            ("urgency_score", sig.urgency_score),
        ] {
            if !v.is_finite() {
                bail!("nano_mode_signals.{name} must be finite, got {v}");
            }
        }

        // 1. Explicit caller `explicit_mode` always wins unconditionally
        match explicit_mode {
            FinalMode::Reasoning => {
                return Ok(ModeRouteDecision {
                    branch: FinalBranch::Reasoning,
                    loop_budget: pin(3),
                    auto_routed: false,
                    mode_probe: ModeProbeSignals::default(),
                    reason: "explicit explicit_mode=reasoning".into(),
                });
            }
            FinalMode::Deterministic => {
                return Ok(ModeRouteDecision {
                    branch: FinalBranch::Deterministic,
                    loop_budget: pin(1),
                    auto_routed: false,
                    mode_probe: ModeProbeSignals::default(),
                    reason: "explicit explicit_mode=deterministic".into(),
                });
            }
            FinalMode::Auto => {}
        }

        // 2. OpenAI `reasoning_effort` (`none` -> deterministic; `low|medium|high` -> reasoning)
        if let Some(eff) = reasoning_effort {
            let trimmed = eff.trim();
            if !trimmed.is_empty() {
                let Some((branch, budget)) = FinalMode::branch_from_effort(trimmed) else {
                    bail!(
                        "unsupported reasoning_effort {trimmed:?}; expected none|low|medium|high"
                    );
                };
                return Ok(ModeRouteDecision {
                    branch,
                    loop_budget: pin(budget),
                    auto_routed: false,
                    mode_probe: ModeProbeSignals::default(),
                    reason: format!("reasoning_effort={}", trimmed.to_ascii_lowercase()),
                });
            }
        }

        // 3. Embedded Nano `auto` routing:
        //    Explicit think requests, coding/planning/tool-use, high depth/stakes/urgency, or active outages
        //    ALWAYS route to Final 1 (`FinalBranch::Reasoning`). Final 2 (`FinalBranch::Deterministic`) is
        //    reserved for simple decide / strict JSON / route / direct lookup turns.
        let active_down = sig.journal_facts.journal_state == JournalState::Down;
        let tool_action = sig.coding_or_tool_intent
            || matches!(
                sig.which_tool_verdict.as_deref(),
                Some("look") | Some("make")
            );
        let deep = sig.explicit_think_requested
            || tool_action
            || sig.route_depth >= self.deep_threshold
            || sig.route_stakes >= self.deep_threshold
            || sig.urgency_score >= self.urgency_threshold
            || active_down;
        let moderate = !deep
            && (sig.route_depth >= self.moderate_threshold
                || sig.route_stakes >= self.moderate_threshold);
        let simple_direct = !deep
            && !moderate
            && (sig.direct_json_requested
                || (sig.which_tool_conf >= self.simple_tool_conf
                    && sig.which_tool_verdict.as_deref() == Some("none")));

        let mode_probe = ModeProbeSignals {
            deep_reasoning_or_planning: deep,
            moderate_reasoning: moderate,
            direct_json_or_simple_tool: simple_direct,
        };

        let (branch, loop_budget, reason) = if deep {
            let k = pin(3);
            let why = if sig.explicit_think_requested {
                format!("nano auto: explicit think request -> reasoning K={k}")
            } else if tool_action {
                format!("nano auto: coding/planning/tool-use -> reasoning K={k}")
            } else if active_down {
                format!("nano auto: unrecovered JournalState::Down -> reasoning K={k}")
            } else if sig.urgency_score >= self.urgency_threshold {
                format!("nano auto: high urgency -> reasoning K={k}")
            } else {
                format!("nano auto: deep planning/stakes -> reasoning K={k}")
            };
            (FinalBranch::Reasoning, k, why)
        } else if moderate {
            let k = pin(2);
            (
                FinalBranch::Reasoning,
                k,
                format!("nano auto: moderate reasoning -> reasoning K={k}"),
            )
        } else if simple_direct {
            let k = pin(1);
            (
                FinalBranch::Deterministic,
                k,
                format!("nano auto: direct JSON or simple no-tool lookup -> deterministic K={k}"),
            )
        } else {
            let k = pin(2);
            (
                FinalBranch::Deterministic,
                k,
                format!("nano auto: default simple lookup -> deterministic K={k}"),
            )
        };

        Ok(ModeRouteDecision {
            branch,
            loop_budget,
            auto_routed: true,
            mode_probe,
            reason,
        })
    }
}

// ---------------------------------------------------------------------------
// 4. Small Deep-Decision Head + Probability Feature Helpers
// ---------------------------------------------------------------------------

/// Linear classification + gate-projection head operating over Small's frozen final
/// normalized hidden state `h [hidden_dim]`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SmallDecideHead {
    pub name: String,
    pub labels: Vec<String>,
    pub hidden_dim: usize,
    pub proj_dim: usize,
    /// `[n_classes * hidden_dim]` row-major.
    pub cls_w: Vec<f64>,
    /// `[n_classes]`.
    pub cls_b: Vec<f64>,
    /// `[proj_dim * hidden_dim]` row-major; maps Small hidden state to `small_h_proj`.
    pub proj_w: Vec<f64>,
    /// `[proj_dim]`.
    pub proj_b: Vec<f64>,
    /// Positive softmax temperature (`default 1.0`).
    pub temperature: f64,
}

impl SmallDecideHead {
    pub fn zero_init(
        name: impl Into<String>,
        labels: Vec<String>,
        hidden_dim: usize,
        proj_dim: usize,
    ) -> Result<Self> {
        let n = labels.len();
        let head = Self {
            name: name.into(),
            labels,
            hidden_dim,
            proj_dim,
            cls_w: vec![0.0; n.saturating_mul(hidden_dim)],
            cls_b: vec![0.0; n],
            proj_w: vec![0.0; proj_dim.saturating_mul(hidden_dim)],
            proj_b: vec![0.0; proj_dim],
            temperature: 1.0,
        };
        head.validate()?;
        Ok(head)
    }

    pub fn validate(&self) -> Result<()> {
        if self.name.trim().is_empty() {
            bail!("small_decide_head.name must be non-empty");
        }
        if self.labels.len() < 2 {
            bail!(
                "small_decide_head {:?} must have >= 2 labels, got {}",
                self.name,
                self.labels.len()
            );
        }
        let mut seen = HashSet::new();
        for lbl in &self.labels {
            if lbl.trim().is_empty() {
                bail!("small_decide_head {:?} contains empty label", self.name);
            }
            if !seen.insert(lbl.as_str()) {
                bail!(
                    "small_decide_head {:?} contains duplicate label {:?}",
                    self.name,
                    lbl
                );
            }
        }
        if self.hidden_dim == 0 {
            bail!("small_decide_head {:?} hidden_dim must be >= 1", self.name);
        }
        let n = self.labels.len();
        let exp_cls_w = n
            .checked_mul(self.hidden_dim)
            .ok_or_else(|| anyhow!("cls_w size overflow"))?;
        let exp_proj_w = self
            .proj_dim
            .checked_mul(self.hidden_dim)
            .ok_or_else(|| anyhow!("proj_w size overflow"))?;
        if self.cls_w.len() != exp_cls_w {
            bail!(
                "small_decide_head {:?} cls_w len {} != expected {exp_cls_w}",
                self.name,
                self.cls_w.len()
            );
        }
        if self.cls_b.len() != n {
            bail!(
                "small_decide_head {:?} cls_b len {} != expected {n}",
                self.name,
                self.cls_b.len()
            );
        }
        if self.proj_w.len() != exp_proj_w {
            bail!(
                "small_decide_head {:?} proj_w len {} != expected {exp_proj_w}",
                self.name,
                self.proj_w.len()
            );
        }
        if self.proj_b.len() != self.proj_dim {
            bail!(
                "small_decide_head {:?} proj_b len {} != expected {}",
                self.name,
                self.proj_b.len(),
                self.proj_dim
            );
        }
        if !self.temperature.is_finite() || self.temperature <= 0.0 {
            bail!(
                "small_decide_head {:?} temperature must be finite > 0, got {}",
                self.name,
                self.temperature
            );
        }
        validate_finite_slice("small_decide_head.cls_w", &self.cls_w)?;
        validate_finite_slice("small_decide_head.cls_b", &self.cls_b)?;
        validate_finite_slice("small_decide_head.proj_w", &self.proj_w)?;
        validate_finite_slice("small_decide_head.proj_b", &self.proj_b)?;
        Ok(())
    }

    /// Predict calibrated class probabilities (aligned with `self.labels`) and bounded
    /// `tanh` gate projection `small_h_proj [proj_dim]` from Small's hidden state `h [hidden_dim]`.
    pub fn predict_vec(&self, h: &[f32]) -> Result<(Vec<f64>, Vec<f64>)> {
        if h.len() != self.hidden_dim {
            bail!(
                "small_decide_head {:?}: hidden len {} != expected {}",
                self.name,
                h.len(),
                self.hidden_dim
            );
        }
        for (i, &v) in h.iter().enumerate() {
            if !v.is_finite() {
                bail!("small_decide_head {:?}: hidden[{i}] is non-finite ({v})", self.name);
            }
        }
        let n = self.labels.len();
        let inv_t = 1.0 / self.temperature;
        let mut logits = Vec::with_capacity(n);
        let mut mx = f64::NEG_INFINITY;
        for c in 0..n {
            let base = c * self.hidden_dim;
            let mut acc = self.cls_b[c];
            for i in 0..self.hidden_dim {
                acc += self.cls_w[base + i] * (h[i] as f64);
            }
            let z = acc * inv_t;
            if !z.is_finite() {
                bail!("small_decide_head {:?}: non-finite logit at class {c}", self.name);
            }
            mx = mx.max(z);
            logits.push(z);
        }
        let mut probs = Vec::with_capacity(n);
        let mut sum = 0.0f64;
        for z in logits {
            let e = (z - mx).exp();
            probs.push(e);
            sum += e;
        }
        if !sum.is_finite() || sum <= 0.0 {
            bail!("small_decide_head {:?}: degenerate softmax partition", self.name);
        }
        for p in &mut probs {
            *p /= sum;
        }
        let mut proj = Vec::with_capacity(self.proj_dim);
        for d in 0..self.proj_dim {
            let base = d * self.hidden_dim;
            let mut acc = self.proj_b[d];
            for i in 0..self.hidden_dim {
                acc += self.proj_w[base + i] * (h[i] as f64);
            }
            proj.push(acc.tanh());
        }
        Ok((probs, proj))
    }

    /// Map-form prediction `(small_probs, small_h_proj)` ready for `SmallChord::fuse_probs`.
    pub fn predict(&self, h: &[f32]) -> Result<(BTreeMap<String, f64>, Vec<f64>)> {
        let (pv, proj) = self.predict_vec(h)?;
        let mut map = BTreeMap::new();
        for (lbl, p) in self.labels.iter().zip(pv.into_iter()) {
            map.insert(lbl.clone(), p);
        }
        Ok((map, proj))
    }
}

/// Deterministic, calibration-safe feature vector derived solely from frozen Nano probabilities
/// (`[sorted_probs..., entropy_norm, margin]`, zero-padded/truncated to `nano_proj_dim`).
/// Defined once and composed by both `nano_bridge.rs` and `chord_sit.rs`.
pub fn build_nano_proj_features(nano_probs: &BTreeMap<String, f64>, nano_proj_dim: usize) -> Vec<f64> {
    if nano_proj_dim == 0 {
        return Vec::new();
    }
    let mut out = vec![0.0f64; nano_proj_dim];
    let vals: Vec<f64> = nano_probs
        .values()
        .copied()
        .map(|v| if v.is_finite() { v.clamp(0.0, 1.0) } else { 0.0 })
        .collect();
    let mut idx = 0usize;
    for &p in &vals {
        if idx >= nano_proj_dim {
            break;
        }
        out[idx] = p;
        idx += 1;
    }
    if idx < nano_proj_dim && vals.len() >= 2 {
        let mut ent = 0.0f64;
        for &p in &vals {
            if p > 1e-12 {
                ent -= p * p.ln();
            }
        }
        let max_ent = (vals.len() as f64).ln().max(1e-12);
        out[idx] = (ent / max_ent).clamp(0.0, 1.0);
        idx += 1;
    }
    if idx < nano_proj_dim && vals.len() >= 2 {
        let mut sorted = vals;
        sorted.sort_by(|a, b| b.total_cmp(a));
        out[idx] = (sorted[0] - sorted[1]).clamp(0.0, 1.0);
    }
    out
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct HeadMetaEntry {
    idx: usize,
    name: String,
    labels: Vec<String>,
    hidden_dim: usize,
    proj_dim: usize,
    temperature: f64,
}

fn f64_slice_to_f32_bytes(xs: &[f64]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(xs.len() * 4);
    for &x in xs {
        bytes.extend_from_slice(&(x as f32).to_le_bytes());
    }
    bytes
}

fn read_chord_st_f64(st: &SafeTensors<'_>, name: &str, expected_shape: &[usize]) -> Result<Vec<f64>> {
    let view = st
        .tensor(name)
        .map_err(|e| anyhow!("small_chord safetensors missing tensor {name:?}: {e}"))?;
    if view.shape() != expected_shape {
        bail!(
            "small_chord tensor {name:?} shape {:?} != expected {expected_shape:?}",
            view.shape()
        );
    }
    let data = view.data();
    let vals: Vec<f64> = match view.dtype() {
        StDtype::F32 => data
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]) as f64)
            .collect(),
        StDtype::BF16 => data
            .chunks_exact(2)
            .map(|c| half::bf16::from_le_bytes([c[0], c[1]]).to_f32() as f64)
            .collect(),
        other => bail!("small_chord tensor {name:?} unsupported dtype {other:?}; expected F32 or BF16"),
    };
    validate_finite_slice(name, &vals)?;
    Ok(vals)
}

// ---------------------------------------------------------------------------
// Unified SmallChord
// ---------------------------------------------------------------------------

/// Unified two-being coordinator: probability-space fusion gate,
/// unrolled preset-tree inner lens, Embedded Nano auto-mode router,
/// and optional Small deep-decision heads.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SmallChord {
    pub gate_cfg: ChordGateConfig,
    pub gate: ChordGateWeights,
    pub lens: PresetTreeLens,
    pub mode_router: AutoModeRouter,
    #[serde(default)]
    pub decide_heads: BTreeMap<String, SmallDecideHead>,
}

impl SmallChord {
    pub fn zero_init(gate_cfg: ChordGateConfig, lens_hidden: usize, hop_names: &[&str]) -> Result<Self> {
        gate_cfg.validate()?;
        let gate = ChordGateWeights::zero_init(&gate_cfg);
        let lens = PresetTreeLens::zero_init(lens_hidden, hop_names);
        let mode_router = AutoModeRouter::default();
        let chord = Self {
            gate_cfg,
            gate,
            lens,
            mode_router,
            decide_heads: BTreeMap::new(),
        };
        chord.validate()?;
        Ok(chord)
    }

    pub fn validate(&self) -> Result<()> {
        self.gate_cfg.validate()?;
        self.gate.validate(&self.gate_cfg)?;
        self.lens.validate()?;
        self.mode_router.validate()?;
        for (k, head) in &self.decide_heads {
            head.validate()?;
            if k != &head.name {
                bail!(
                    "small_chord decide_heads map key {:?} != head.name {:?}",
                    k,
                    head.name
                );
            }
            if head.proj_dim != self.gate_cfg.small_proj_dim {
                bail!(
                    "small_chord decide_head {:?} proj_dim {} != gate_cfg.small_proj_dim {}",
                    head.name,
                    head.proj_dim,
                    self.gate_cfg.small_proj_dim
                );
            }
        }
        Ok(())
    }

    /// Look up a Small deep-decision head by `(use_name, row_head_name)`, falling back to `"default"`.
    pub fn lookup_decide_head(&self, use_name: &str, row_head_name: &str) -> Option<&SmallDecideHead> {
        self.decide_heads
            .get(use_name)
            .or_else(|| self.decide_heads.get(row_head_name))
            .or_else(|| self.decide_heads.get("default"))
    }

    /// Atomically serialize `SmallChord` (fusion gate, preset-tree lens hops, and all
    /// `SmallDecideHead`s) to a canonical F32 safetensors file (`format = "small-chord-v1"`).
    pub fn save_safetensors(&self, path: &Path) -> Result<()> {
        self.validate()?;
        let mut owned: Vec<(String, Vec<usize>, Vec<u8>)> = Vec::new();
        owned.push((
            "chord.gate.w_g".to_string(),
            vec![self.gate.w_g.len()],
            f64_slice_to_f32_bytes(&self.gate.w_g),
        ));
        owned.push((
            "chord.gate.b_g".to_string(),
            vec![1],
            f64_slice_to_f32_bytes(&[self.gate.b_g]),
        ));
        let mut hop_names = Vec::with_capacity(self.lens.hops.len());
        for (i, hop) in self.lens.hops.iter().enumerate() {
            hop_names.push(hop.name.clone());
            owned.push((
                format!("chord.lens.{i}.apply_w"),
                vec![self.lens.hidden],
                f64_slice_to_f32_bytes(&hop.apply_w),
            ));
            owned.push((
                format!("chord.lens.{i}.apply_b"),
                vec![1],
                f64_slice_to_f32_bytes(&[hop.apply_b]),
            ));
            owned.push((
                format!("chord.lens.{i}.delta_e"),
                vec![self.lens.hidden],
                f64_slice_to_f32_bytes(&hop.delta_e),
            ));
        }
        let mut heads_meta = Vec::with_capacity(self.decide_heads.len());
        for (h_idx, head) in self.decide_heads.values().enumerate() {
            let n = head.labels.len();
            heads_meta.push(HeadMetaEntry {
                idx: h_idx,
                name: head.name.clone(),
                labels: head.labels.clone(),
                hidden_dim: head.hidden_dim,
                proj_dim: head.proj_dim,
                temperature: head.temperature,
            });
            owned.push((
                format!("chord.head.{h_idx}.cls_w"),
                vec![n, head.hidden_dim],
                f64_slice_to_f32_bytes(&head.cls_w),
            ));
            owned.push((
                format!("chord.head.{h_idx}.cls_b"),
                vec![n],
                f64_slice_to_f32_bytes(&head.cls_b),
            ));
            owned.push((
                format!("chord.head.{h_idx}.proj_w"),
                vec![head.proj_dim, head.hidden_dim],
                f64_slice_to_f32_bytes(&head.proj_w),
            ));
            owned.push((
                format!("chord.head.{h_idx}.proj_b"),
                vec![head.proj_dim],
                f64_slice_to_f32_bytes(&head.proj_b),
            ));
        }

        let mut meta = HashMap::new();
        meta.insert("format".to_string(), "small-chord-v1".to_string());
        meta.insert("gate_cfg".to_string(), serde_json::to_string(&self.gate_cfg)?);
        meta.insert("mode_router".to_string(), serde_json::to_string(&self.mode_router)?);
        meta.insert("lens_hidden".to_string(), self.lens.hidden.to_string());
        meta.insert("lens_hop_names".to_string(), serde_json::to_string(&hop_names)?);
        meta.insert("heads_meta".to_string(), serde_json::to_string(&heads_meta)?);

        let views: Vec<(String, TensorView<'_>)> = owned
            .iter()
            .map(|(n, sh, b)| Ok((n.clone(), TensorView::new(StDtype::F32, sh.clone(), b)?)))
            .collect::<Result<Vec<_>>>()?;
        let raw = safetensors::serialize(views, Some(meta))?;

        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)
                    .with_context(|| format!("create parent dir {}", parent.display()))?;
            }
        }
        let seq = CHORD_ST_SEQ.fetch_add(1, Ordering::Relaxed);
        let tmp = path.with_extension(format!("safetensors.tmp.{}.{seq}", std::process::id()));
        fs::write(&tmp, &raw).with_context(|| format!("write {}", tmp.display()))?;
        fs::rename(&tmp, path)
            .with_context(|| format!("rename {} -> {}", tmp.display(), path.display()))?;
        Ok(())
    }

    /// Load and fail-closed validate a `small-chord-v1` safetensors checkpoint.
    pub fn load_safetensors(path: &Path) -> Result<Self> {
        let bytes = fs::read(path).with_context(|| format!("read {}", path.display()))?;
        let (_hdr_len, header) = SafeTensors::read_metadata(&bytes)
            .with_context(|| format!("read safetensors metadata {}", path.display()))?;
        let meta = header
            .metadata()
            .as_ref()
            .ok_or_else(|| anyhow!("{}: missing __metadata__ header", path.display()))?;
        let fmt = meta
            .get("format")
            .map(String::as_str)
            .unwrap_or("");
        if fmt != "small-chord-v1" {
            bail!(
                "{}: unsupported chord checkpoint format {fmt:?}; expected \"small-chord-v1\"",
                path.display()
            );
        }
        let gate_cfg: ChordGateConfig = serde_json::from_str(
            meta.get("gate_cfg")
                .ok_or_else(|| anyhow!("{}: missing gate_cfg metadata", path.display()))?,
        )
        .context("parse gate_cfg metadata")?;
        gate_cfg.validate()?;
        let mode_router: AutoModeRouter = serde_json::from_str(
            meta.get("mode_router")
                .ok_or_else(|| anyhow!("{}: missing mode_router metadata", path.display()))?,
        )
        .context("parse mode_router metadata")?;
        let lens_hidden: usize = meta
            .get("lens_hidden")
            .ok_or_else(|| anyhow!("{}: missing lens_hidden metadata", path.display()))?
            .parse()
            .context("parse lens_hidden")?;
        let hop_names: Vec<String> = serde_json::from_str(
            meta.get("lens_hop_names")
                .ok_or_else(|| anyhow!("{}: missing lens_hop_names metadata", path.display()))?,
        )
        .context("parse lens_hop_names")?;
        let heads_meta: Vec<HeadMetaEntry> = serde_json::from_str(
            meta.get("heads_meta")
                .ok_or_else(|| anyhow!("{}: missing heads_meta metadata", path.display()))?,
        )
        .context("parse heads_meta")?;

        let st = SafeTensors::deserialize(&bytes)
            .with_context(|| format!("deserialize {}", path.display()))?;
        let mut consumed: HashSet<String> = HashSet::new();
        let mut read_t = |name: &str, shape: &[usize]| -> Result<Vec<f64>> {
            consumed.insert(name.to_string());
            read_chord_st_f64(&st, name, shape)
        };

        let w_g = read_t("chord.gate.w_g", &[gate_cfg.input_dim()])?;
        let b_g = read_t("chord.gate.b_g", &[1])?[0];
        let mut hops = Vec::with_capacity(hop_names.len());
        for (i, hname) in hop_names.into_iter().enumerate() {
            let apply_w = read_t(&format!("chord.lens.{i}.apply_w"), &[lens_hidden])?;
            let apply_b = read_t(&format!("chord.lens.{i}.apply_b"), &[1])?[0];
            let delta_e = read_t(&format!("chord.lens.{i}.delta_e"), &[lens_hidden])?;
            hops.push(PresetTreeHop {
                name: hname,
                apply_w,
                apply_b,
                delta_e,
            });
        }
        let mut decide_heads = BTreeMap::new();
        let mut seen_head_idx: HashSet<usize> = HashSet::new();
        for hm in heads_meta {
            if !seen_head_idx.insert(hm.idx) {
                bail!("{}: duplicate decide_head idx {}", path.display(), hm.idx);
            }
            let n = hm.labels.len();
            let cls_w = read_t(
                &format!("chord.head.{}.cls_w", hm.idx),
                &[n, hm.hidden_dim],
            )?;
            let cls_b = read_t(&format!("chord.head.{}.cls_b", hm.idx), &[n])?;
            let proj_w = read_t(
                &format!("chord.head.{}.proj_w", hm.idx),
                &[hm.proj_dim, hm.hidden_dim],
            )?;
            let proj_b = read_t(&format!("chord.head.{}.proj_b", hm.idx), &[hm.proj_dim])?;
            let head = SmallDecideHead {
                name: hm.name.clone(),
                labels: hm.labels,
                hidden_dim: hm.hidden_dim,
                proj_dim: hm.proj_dim,
                cls_w,
                cls_b,
                proj_w,
                proj_b,
                temperature: hm.temperature,
            };
            head.validate()?;
            if decide_heads.insert(hm.name.clone(), head).is_some() {
                bail!("{}: duplicate decide_head name {:?}", path.display(), hm.name);
            }
        }
        if consumed.len() != st.len() {
            let mut extra: Vec<String> = st
                .names()
                .into_iter()
                .filter(|n| !consumed.contains(*n))
                .map(|n| n.to_string())
                .collect();
            extra.sort();
            bail!(
                "{}: unexpected extra tensor(s) in small-chord-v1 checkpoint: {extra:?}",
                path.display()
            );
        }

        let chord = Self {
            gate_cfg,
            gate: ChordGateWeights { w_g, b_g },
            lens: PresetTreeLens {
                hidden: lens_hidden,
                hops,
            },
            mode_router,
            decide_heads,
        };
        chord.validate()?;
        Ok(chord)
    }

    /// Compute the scalar fusion gate `g in [0, 1]`.
    /// When `gate_cfg.gate_enabled == false`, returns exact `0.0` (Small identity).
    pub fn gate_value(
        &self,
        small_h_proj: &[f64],
        nano_h_proj: &[f64],
        p_small_top: f64,
        p_nano_top: f64,
    ) -> Result<f64> {
        if small_h_proj.len() != self.gate_cfg.small_proj_dim {
            bail!(
                "chord gate: small_h_proj len {} != expected {}",
                small_h_proj.len(),
                self.gate_cfg.small_proj_dim
            );
        }
        if nano_h_proj.len() != self.gate_cfg.nano_proj_dim {
            bail!(
                "chord gate: nano_h_proj len {} != expected {}",
                nano_h_proj.len(),
                self.gate_cfg.nano_proj_dim
            );
        }
        validate_finite_slice("small_h_proj", small_h_proj)?;
        validate_finite_slice("nano_h_proj", nano_h_proj)?;
        if !p_small_top.is_finite()
            || !p_nano_top.is_finite()
            || !(0.0..=1.0).contains(&p_small_top)
            || !(0.0..=1.0).contains(&p_nano_top)
        {
            bail!(
                "chord gate: top probabilities must be finite in [0, 1] (p_small={p_small_top}, p_nano={p_nano_top})"
            );
        }
        if !self.gate_cfg.gate_enabled {
            return Ok(0.0);
        }
        self.gate.validate(&self.gate_cfg)?;

        let mut z = self.gate.b_g;
        let mut idx = 0usize;
        for &v in small_h_proj {
            z += self.gate.w_g[idx] * v;
            idx += 1;
        }
        for &v in nano_h_proj {
            z += self.gate.w_g[idx] * v;
            idx += 1;
        }
        z += self.gate.w_g[idx] * (p_small_top - 0.5).abs();
        z += self.gate.w_g[idx + 1] * (p_nano_top - 0.5).abs();
        Ok(sigmoid(z).clamp(0.0, 1.0))
    }

    /// Probability-space fusion: `p_chord = (1 - g) * p_small + g * p_nano`
    /// (normalized, NaN-guarded, calibration-preserving, never raw logit blending).
    pub fn fuse_probs(
        &self,
        small_probs: &BTreeMap<String, f64>,
        nano_probs: &BTreeMap<String, f64>,
        small_h_proj: &[f64],
        nano_h_proj: &[f64],
    ) -> Result<ChordFusionResult> {
        let (ps, ps_top) = normalize_probs("small_probs", small_probs)?;
        let (pn, pn_top) = normalize_probs("nano_probs", nano_probs)?;
        let g = self.gate_value(small_h_proj, nano_h_proj, ps_top, pn_top)?;

        let (normed, conf) = if !self.gate_cfg.gate_enabled {
            // Strict identity mode: return `ps` directly without injecting any nano-only keys.
            (ps, ps_top)
        } else {
            if ps.len() != pn.len() || !ps.keys().all(|k| pn.contains_key(k)) {
                bail!(
                    "chord fusion: small_probs labels ({:?}) do not match nano_probs labels ({:?})",
                    ps.keys().collect::<Vec<_>>(),
                    pn.keys().collect::<Vec<_>>()
                );
            }
            let mut fused = BTreeMap::new();
            for (k, &s) in &ps {
                let n = pn[k];
                let p = (1.0 - g) * s + g * n;
                fused.insert(k.clone(), p.max(0.0));
            }
            normalize_probs("chord_fused", &fused)?
        };
        let vals: Vec<f64> = normed.values().copied().collect();
        let sure = competing_log_odds(&vals);
        if !sure.is_finite() {
            bail!("chord_fused produced non-finite competing_log_odds");
        }
        let mut best_k = String::new();
        let mut best_p = f64::NEG_INFINITY;
        for (k, &p) in &normed {
            if p > best_p {
                best_p = p;
                best_k = k.clone();
            }
        }
        Ok(ChordFusionResult {
            probs: normed,
            verdict: best_k,
            confidence: conf,
            sure,
            gate_g: g,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn zero_init_gate_identity_and_probability_calibration() {
        let cfg = ChordGateConfig {
            small_proj_dim: 4,
            nano_proj_dim: 4,
            bias_init: DEFAULT_CHORD_BIAS_INIT,
            gate_enabled: true,
        };
        let mut chord = SmallChord::zero_init(cfg.clone(), 8, &["hop_a", "hop_b"]).unwrap();

        let mut ps = BTreeMap::new();
        ps.insert("yes".into(), 0.80);
        ps.insert("no".into(), 0.20);
        let mut pn = BTreeMap::new();
        pn.insert("yes".into(), 0.10);
        pn.insert("no".into(), 0.90);
        let sh = [0.3, -0.2, 0.5, 0.1];
        let nh = [-0.4, 0.7, 0.2, -0.1];

        // 1. Zero-init b_g = -6.0 -> g = sigmoid(-6.0) ≈ 0.00247262, Small dominates & calibration sums to 1.0
        let res = chord.fuse_probs(&ps, &pn, &sh, &nh).unwrap();
        let expected_g = sigmoid(-6.0);
        assert!((res.gate_g - expected_g).abs() < 1e-12);
        let expected_yes = (1.0 - expected_g) * 0.80 + expected_g * 0.10;
        assert!((res.probs["yes"] - expected_yes).abs() < 1e-12);
        assert!((res.probs.values().sum::<f64>() - 1.0).abs() < 1e-12);
        assert_eq!(res.verdict, "yes");
        assert!(res.sure.is_finite() && res.sure > 0.0);

        // 2. gate_enabled = false -> exact identity (g = 0.0, p_chord == p_small, zero nano-only key leakage)
        chord.gate_cfg.gate_enabled = false;
        let mut pn_extra = pn.clone();
        pn_extra.insert("nano_only_label".into(), 0.50);
        let id = chord.fuse_probs(&ps, &pn_extra, &sh, &nh).unwrap();
        assert_eq!(id.gate_g, 0.0);
        assert_eq!(id.probs.len(), 2);
        assert!(!id.probs.contains_key("nano_only_label"));
        assert_eq!(id.probs["yes"], 0.80);
        assert_eq!(id.probs["no"], 0.20);

        // 2b. When gate_enabled = true, mismatched / disjoint label sets fail closed
        chord.gate_cfg.gate_enabled = true;
        assert!(chord.fuse_probs(&ps, &pn_extra, &sh, &nh).is_err());
        let mut pn_disjoint = BTreeMap::new();
        pn_disjoint.insert("look".into(), 0.70);
        pn_disjoint.insert("make".into(), 0.30);
        assert!(chord.fuse_probs(&ps, &pn_disjoint, &sh, &nh).is_err());

        // 2c. Out-of-range top probabilities fail closed in gate_value
        assert!(chord.gate_value(&sh, &nh, 1.2, 0.5).is_err());
        assert!(chord.gate_value(&sh, &nh, -0.1, 0.5).is_err());
        assert!(chord.gate_value(&sh, &nh, 0.5, 1.5).is_err());

        // 3. Learned gate responds to |p_s - 0.5| and |p_n - 0.5| and shifts weight toward Nano when Nano is surer
        chord.gate_cfg.gate_enabled = true;
        chord.gate.b_g = 0.0;
        chord.gate.w_g[8] = -8.0; // small certainty weight
        chord.gate.w_g[9] = 10.0; // nano certainty weight
        let mut ps_uncertain = BTreeMap::new();
        ps_uncertain.insert("yes".into(), 0.52);
        ps_uncertain.insert("no".into(), 0.48);
        let mut pn_sure = BTreeMap::new();
        pn_sure.insert("yes".into(), 0.02);
        pn_sure.insert("no".into(), 0.98);
        let shifted = chord.fuse_probs(&ps_uncertain, &pn_sure, &sh, &nh).unwrap();
        assert!(shifted.gate_g > 0.95, "expected gate to favor sure Nano, got {}", shifted.gate_g);
        assert_eq!(shifted.verdict, "no");
        assert!((shifted.probs.values().sum::<f64>() - 1.0).abs() < 1e-12);

        // 4. Fail-closed on NaN / Inf / negative probabilities or wrong projection dims
        let mut bad_p = ps.clone();
        bad_p.insert("yes".into(), f64::NAN);
        assert!(chord.fuse_probs(&bad_p, &pn, &sh, &nh).is_err());
        let mut neg_p = ps.clone();
        neg_p.insert("no".into(), -0.1);
        assert!(chord.fuse_probs(&neg_p, &pn, &sh, &nh).is_err());
        assert!(chord.fuse_probs(&ps, &pn, &[0.1, 0.2], &nh).is_err());
    }

    #[test]
    fn preset_tree_lens_zero_init_identity() {
        let mut lens = PresetTreeLens::zero_init(6, &["scope", "stakes", "verify"]);
        let h = [0.25, -0.5, 1.0, 0.0, -0.75, 0.125];

        // 1. At zero-init (delta_e == 0), h' == h bit-for-bit and activations == 0.5
        let (hp, acts) = lens.apply(&h).unwrap();
        assert_eq!(hp, h);
        assert_eq!(acts.len(), 3);
        for &a in &acts {
            assert!((a - 0.5).abs() < 1e-12);
        }

        // 2. Non-zero hop shifts hidden state smoothly: h' = h + sum_i sigmoid(apply_i(h)) * e_i
        lens.hops[0].apply_w = vec![1.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        lens.hops[0].apply_b = 0.75;
        lens.hops[0].delta_e = vec![0.0, 2.0, 0.0, -1.0, 0.0, 0.5];
        let (hp2, acts2) = lens.apply(&h).unwrap();
        let a0 = sigmoid(0.25 + 0.75);
        assert!((acts2[0] - a0).abs() < 1e-12);
        assert!((hp2[1] - (h[1] + a0 * 2.0)).abs() < 1e-12);
        assert!((hp2[3] - (h[3] - a0)).abs() < 1e-12);
        assert_eq!(hp2[0], h[0]);

        // 3. Reject wrong hidden dim or NaN input cleanly
        assert!(lens.apply(&[0.0; 5]).is_err());
        assert!(lens.apply(&[0.0, f64::NAN, 0.0, 0.0, 0.0, 0.0]).is_err());
    }

    #[test]
    fn auto_mode_router_explicit_override_and_nano_signal() {
        let router = AutoModeRouter::default();

        // 1. Explicit explicit_mode=Deterministic ALWAYS overrides high-depth/down/think/coding Nano signals
        let mut deep_sig = NanoModeSignals {
            route_depth: 0.95,
            route_stakes: 0.90,
            urgency_score: 0.92,
            explicit_think_requested: true,
            coding_or_tool_intent: true,
            ..Default::default()
        };
        deep_sig.journal_facts.journal_state = JournalState::Down;
        let det = router.route(FinalMode::Deterministic, Some("high"), &deep_sig).unwrap();
        assert_eq!(det.branch, FinalBranch::Deterministic);
        assert_eq!(det.loop_budget, 1);
        assert!(!det.auto_routed);

        // 2. Explicit explicit_mode=Reasoning ALWAYS overrides simple JSON / effort=none
        let simple_sig = NanoModeSignals {
            direct_json_requested: true,
            which_tool_conf: 0.99,
            which_tool_verdict: Some("none".into()),
            ..Default::default()
        };
        let reas = router.route(FinalMode::Reasoning, Some("none"), &simple_sig).unwrap();
        assert_eq!(reas.branch, FinalBranch::Reasoning);
        assert_eq!(reas.loop_budget, 3);
        assert!(!reas.auto_routed);

        // 3. OpenAI reasoning_effort="none" -> Deterministic K=1 (not auto_routed)
        let eff_none = router.route(FinalMode::Auto, Some("none"), &deep_sig).unwrap();
        assert_eq!(eff_none.branch, FinalBranch::Deterministic);
        assert_eq!(eff_none.loop_budget, 1);
        assert!(!eff_none.auto_routed);

        // 4. OpenAI reasoning_effort="low" -> Reasoning K=2; invalid effort fails closed
        let eff_low = router.route(FinalMode::Auto, Some("low"), &simple_sig).unwrap();
        assert_eq!(eff_low.branch, FinalBranch::Reasoning);
        assert_eq!(eff_low.loop_budget, 2);
        assert!(!eff_low.auto_routed);
        assert!(router.route(FinalMode::Auto, Some("ultra"), &simple_sig).is_err());

        // 5. Auto mode routes deep / JournalState::Down -> Reasoning K=3, explicit think -> Reasoning K=3,
        //    coding/tool-use -> Reasoning K=3, moderate -> Reasoning K=2,
        //    simple direct JSON/no-tool lookup -> Deterministic K=1, default -> Deterministic K=2
        let auto_deep = router.route(FinalMode::Auto, None, &deep_sig).unwrap();
        assert_eq!(auto_deep.branch, FinalBranch::Reasoning);
        assert_eq!(auto_deep.loop_budget, 3);
        assert!(auto_deep.auto_routed);

        // 5a. Explicit "think step by step" ALWAYS routes auto -> Reasoning K=3 even on simple JSON asks
        assert!(prompt_requests_thinking("Please think step by step and emit json."));
        assert!(!prompt_requests_thinking("emit json with status ok"));
        let think_sig = NanoModeSignals {
            direct_json_requested: true,
            explicit_think_requested: true,
            ..Default::default()
        };
        let auto_think = router.route(FinalMode::Auto, None, &think_sig).unwrap();
        assert_eq!(auto_think.branch, FinalBranch::Reasoning);
        assert_eq!(auto_think.loop_budget, 3);
        assert!(auto_think.auto_routed);

        // 5b. Coding / SWE / tool-use turns ALWAYS route auto -> Reasoning K=3 (NEVER Final 2!)
        assert!(prompt_is_coding_or_tool("Fix the panic in src/lib.rs", false, false));
        assert!(prompt_is_coding_or_tool("emit json", true, false));
        assert!(prompt_is_coding_or_tool("emit json", false, true));
        assert!(!prompt_is_coding_or_tool("emit json with status ok", false, false));
        let coding_sig = NanoModeSignals {
            direct_json_requested: true,
            coding_or_tool_intent: true,
            ..Default::default()
        };
        let auto_code = router.route(FinalMode::Auto, None, &coding_sig).unwrap();
        assert_eq!(auto_code.branch, FinalBranch::Reasoning);
        assert_eq!(auto_code.loop_budget, 3);
        assert!(auto_code.auto_routed);

        let tool_pred_sig = NanoModeSignals {
            direct_json_requested: true,
            which_tool_conf: 0.99,
            which_tool_verdict: Some("make".into()),
            ..Default::default()
        };
        let auto_tool = router.route(FinalMode::Auto, None, &tool_pred_sig).unwrap();
        assert_eq!(auto_tool.branch, FinalBranch::Reasoning);
        assert_eq!(auto_tool.loop_budget, 3);
        assert!(auto_tool.auto_routed);

        let mod_sig = NanoModeSignals { route_depth: 0.50, ..Default::default() };
        let auto_mod = router.route(FinalMode::Auto, None, &mod_sig).unwrap();
        assert_eq!(auto_mod.branch, FinalBranch::Reasoning);
        assert_eq!(auto_mod.loop_budget, 2);
        assert!(auto_mod.auto_routed);

        let auto_simple = router.route(FinalMode::Auto, None, &simple_sig).unwrap();
        assert_eq!(auto_simple.branch, FinalBranch::Deterministic);
        assert_eq!(auto_simple.loop_budget, 1);
        assert!(auto_simple.auto_routed);

        let auto_bal = router.route(FinalMode::Auto, None, &NanoModeSignals::default()).unwrap();
        assert_eq!(auto_bal.branch, FinalBranch::Deterministic);
        assert_eq!(auto_bal.loop_budget, 2);
        assert!(auto_bal.auto_routed);

        // 6. Reject NaN signal fail-closed
        let nan_sig = NanoModeSignals { route_depth: f64::NAN, ..Default::default() };
        assert!(router.route(FinalMode::Auto, None, &nan_sig).is_err());

        // 7. Pinned fixed_loop_passes (e.g. K=3 for fixed-K looped architectures) preserves K=3
        //    across strict_json, direct_qa, explicit_mode=deterministic, reasoning_effort=none/low,
        //    while preserving branch selection and failing closed on 0.
        let pinned = AutoModeRouter::default().with_fixed_loop_passes(3);
        let p_det = pinned.route(FinalMode::Deterministic, None, &deep_sig).unwrap();
        assert_eq!(p_det.branch, FinalBranch::Deterministic);
        assert_eq!(p_det.loop_budget, 3);
        let p_none = pinned.route(FinalMode::Auto, Some("none"), &simple_sig).unwrap();
        assert_eq!(p_none.branch, FinalBranch::Deterministic);
        assert_eq!(p_none.loop_budget, 3);
        let p_low = pinned.route(FinalMode::Auto, Some("low"), &simple_sig).unwrap();
        assert_eq!(p_low.branch, FinalBranch::Reasoning);
        assert_eq!(p_low.loop_budget, 3);
        let p_json = pinned.route(FinalMode::Auto, None, &simple_sig).unwrap();
        assert_eq!(p_json.branch, FinalBranch::Deterministic);
        assert_eq!(p_json.loop_budget, 3);
        assert!(p_json.reason.contains("K=3"));
        let p_qa = pinned.route(FinalMode::Auto, None, &NanoModeSignals::default()).unwrap();
        assert_eq!(p_qa.branch, FinalBranch::Deterministic);
        assert_eq!(p_qa.loop_budget, 3);
        assert!(p_qa.reason.contains("K=3"));
        assert!(AutoModeRouter::default().with_fixed_loop_passes(0).validate().is_err());
        assert!(router.route_with_fixed_loop_passes(FinalMode::Auto, None, &simple_sig, Some(0)).is_err());

        // 8. Legacy JSON without `fixed_loop_passes` deserializes cleanly as `None`
        let legacy: AutoModeRouter = serde_json::from_str(
            r#"{"deep_threshold":0.65,"moderate_threshold":0.4,"urgency_threshold":0.7,"simple_tool_conf":0.85}"#,
        )
        .unwrap();
        assert_eq!(legacy.fixed_loop_passes, None);
    }
}
