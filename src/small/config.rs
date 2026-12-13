// SPDX-License-Identifier: Apache-2.0
//! Configuration types for the pure-Rust Small engine.

use anyhow::{bail, Result};
use serde::{Deserialize, Serialize};

use crate::gpt_oss::config::GptOssConfig;
use crate::lora::ExpertShape;

/// Supported Small backbone architectures (100% Apache-2.0).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SmallArch {
    /// Pre-trained looped MoE backbone (`inkling2` family, 6..17 x 3 loop).
    Inkling2Mini,
    /// 12-layer depth-folded wide-expert GPT-OSS backbone (`12L, H=2880, E=32, I=3328`).
    GptOss12lWide,
}

/// Inbound request mode for dual-final routing (the caller's `explicit_mode`, else its `reasoning_effort`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FinalMode {
    #[default]
    Auto,
    Reasoning,
    Deterministic,
}

/// Final exit branch executed after shared trunk layers `0..L-k-1`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FinalBranch {
    /// Trained with reasoning traces for deep planning, engineering, and multi-step tool use.
    Reasoning,
    /// Trained without reasoning traces + turn-start suppression for 0% leaked thinking tokens.
    Deterministic,
}

impl FinalBranch {
    pub fn as_str(self) -> &'static str {
        match self {
            FinalBranch::Reasoning => "reasoning",
            FinalBranch::Deterministic => "deterministic",
        }
    }

    /// Canonical per-layer tensor prefix (`blk.{il}.reasoning` or `blk.{il}.deterministic`).
    pub fn block_prefix(self, il: usize) -> String {
        format!("blk.{il}.{}", self.as_str())
    }

    /// Canonical final RMSNorm weight name (`output_norm.{reasoning,deterministic}.weight`).
    pub fn output_norm_name(self) -> String {
        format!("output_norm.{}.weight", self.as_str())
    }
}

impl FinalMode {
    /// Map OpenAI-style `reasoning_effort` (`"none"` -> `Deterministic`, `"low"|"medium"|"high"` -> `Reasoning`).
    pub fn branch_from_effort(effort: &str) -> Option<(FinalBranch, usize)> {
        match effort.trim().to_ascii_lowercase().as_str() {
            "none" => Some((FinalBranch::Deterministic, 1)),
            "low" => Some((FinalBranch::Reasoning, 2)),
            "medium" | "high" => Some((FinalBranch::Reasoning, 3)),
            _ => None,
        }
    }
}

/// Configuration for the Dual Final Layer exit (`k in {1, 2}`): disjoint F32 parameters per branch; with no raw expert
/// bytes supplied, both branches share the trunk's expert buffers.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DualFinalConfig {
    /// Number of final layers cloned into separate `reasoning` and `deterministic` branches.
    pub k_layers: usize,
    /// Default inbound mode when neither `explicit_mode` nor `reasoning_effort` is specified.
    #[serde(default)]
    pub default_mode: FinalMode,
}

impl Default for DualFinalConfig {
    fn default() -> Self {
        Self {
            k_layers: 1,
            default_mode: FinalMode::Auto,
        }
    }
}

impl DualFinalConfig {
    pub fn validate(&self, n_layers: usize) -> Result<()> {
        if self.k_layers == 0 || self.k_layers >= n_layers {
            bail!(
                "dual_final.k_layers ({}) must satisfy 1 <= k_layers < n_layers ({n_layers})",
                self.k_layers
            );
        }
        Ok(())
    }
}

/// Adaptive loop pass budget and hidden-state contraction early-exit thresholds.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct LoopHaltConfig {
    pub min_passes: usize,
    pub max_passes: usize,
    /// Early-exit threshold on relative hidden-state contraction `||h_k - h_{k-1}|| / ||h_k||`.
    pub eps_halt: f64,
}

impl Default for LoopHaltConfig {
    fn default() -> Self {
        Self {
            min_passes: 1,
            max_passes: 3,
            eps_halt: 0.02,
        }
    }
}

impl LoopHaltConfig {
    pub fn validate(&self) -> Result<()> {
        if self.min_passes == 0 || self.min_passes > self.max_passes || self.max_passes > 6 {
            bail!(
                "loop_halt passes must satisfy 1 <= min_passes ({}) <= max_passes ({}) <= 6",
                self.min_passes,
                self.max_passes
            );
        }
        if !self.eps_halt.is_finite() || self.eps_halt < 0.0 {
            bail!("loop_halt.eps_halt must be finite >= 0, got {}", self.eps_halt);
        }
        Ok(())
    }
}

/// Modular embedded Nano bundle configuration (kept separate on disk; never baked into Small's trunk).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct EmbeddedNanoConfig {
    pub enabled: bool,
    pub bundle_subdir: String,
    /// Competing log-odds threshold (`2 * ln(4) ≈ 2.772589`) above which Nano answers directly.
    pub fast_path_sure_floor: f64,
}

impl Default for EmbeddedNanoConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            bundle_subdir: "nano".to_string(),
            fast_path_sure_floor: 2.0 * 4.0f64.ln(),
        }
    }
}

impl EmbeddedNanoConfig {
    pub fn validate(&self) -> Result<()> {
        if !self.fast_path_sure_floor.is_finite() || self.fast_path_sure_floor < 0.0 {
            bail!(
                "embedded_nano.fast_path_sure_floor must be finite >= 0, got {}",
                self.fast_path_sure_floor
            );
        }
        if self.enabled && self.bundle_subdir.trim().is_empty() {
            bail!("embedded_nano.bundle_subdir must be non-empty when enabled");
        }
        Ok(())
    }
}

/// Declarative graph pack configuration, loaded before serving.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct GraphPackConfig {
    pub pack_subdir: String,
    /// Hard upper bound on post-turn critic escalations from Deterministic -> Reasoning per turn.
    pub max_escalations: usize,
}

impl Default for GraphPackConfig {
    fn default() -> Self {
        Self {
            pack_subdir: "profiles/graphs".to_string(),
            max_escalations: 1,
        }
    }
}

impl GraphPackConfig {
    pub fn validate(&self) -> Result<()> {
        if self.pack_subdir.trim().is_empty() {
            bail!("graph_pack.pack_subdir must be non-empty");
        }
        if self.max_escalations > 4 {
            bail!(
                "graph_pack.max_escalations ({}) exceeds safety cap 4",
                self.max_escalations
            );
        }
        Ok(())
    }
}

/// Top-level Small configuration.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SmallConfig {
    pub arch: SmallArch,
    pub n_layers: usize,
    pub hidden: usize,
    pub moe_intermediate_size: usize,
    pub dual_final: DualFinalConfig,
    pub loop_halt: LoopHaltConfig,
    pub embedded_nano: EmbeddedNanoConfig,
    pub graph_pack: GraphPackConfig,
}

impl SmallConfig {
    pub fn gpt_oss_12l_wide() -> Self {
        let g = GptOssConfig::gpt_oss_12l_wide();
        Self {
            arch: SmallArch::GptOss12lWide,
            n_layers: g.n_layers,
            hidden: g.hidden,
            moe_intermediate_size: g.moe_inter(),
            dual_final: DualFinalConfig::default(),
            loop_halt: LoopHaltConfig::default(),
            embedded_nano: EmbeddedNanoConfig::default(),
            graph_pack: GraphPackConfig::default(),
        }
    }

    /// The crate's own Inkling-2-Mini shape ([`ExpertShape::MINI`]): its layers, hidden size and expert width.
    pub fn inkling2_mini_default() -> Self {
        let mini = ExpertShape::MINI;
        Self {
            arch: SmallArch::Inkling2Mini,
            n_layers: mini.n_layers,
            hidden: mini.down.0,
            moe_intermediate_size: mini.down.1,
            dual_final: DualFinalConfig::default(),
            loop_halt: LoopHaltConfig::default(),
            embedded_nano: EmbeddedNanoConfig::default(),
            graph_pack: GraphPackConfig::default(),
        }
    }

    pub fn validate(&self) -> Result<()> {
        if self.n_layers < 2 || self.hidden == 0 || self.moe_intermediate_size == 0 {
            bail!(
                "invalid small dimensions: n_layers={}, hidden={}, moe_intermediate_size={}",
                self.n_layers,
                self.hidden,
                self.moe_intermediate_size
            );
        }
        self.dual_final.validate(self.n_layers)?;
        self.loop_halt.validate()?;
        self.embedded_nano.validate()?;
        self.graph_pack.validate()?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn config_roundtrip_and_validation_guards() {
        let cfg = SmallConfig::gpt_oss_12l_wide();
        cfg.validate().unwrap();
        let js = serde_json::to_string(&cfg).unwrap();
        let back: SmallConfig = serde_json::from_str(&js).unwrap();
        assert_eq!(back.arch, SmallArch::GptOss12lWide);
        assert_eq!(back.n_layers, 12);
        assert_eq!(back.moe_intermediate_size, 3328);

        assert_eq!(FinalBranch::Reasoning.block_prefix(11), "blk.11.reasoning");
        assert_eq!(FinalBranch::Deterministic.output_norm_name(), "output_norm.deterministic.weight");
        assert_eq!(FinalMode::branch_from_effort("none"), Some((FinalBranch::Deterministic, 1)));
        assert_eq!(FinalMode::branch_from_effort("low"), Some((FinalBranch::Reasoning, 2)));
        assert_eq!(FinalMode::branch_from_effort("high"), Some((FinalBranch::Reasoning, 3)));
        assert_eq!(FinalMode::branch_from_effort("unknown"), None);

        // Invalid dual_final k_layers fails closed
        let mut bad = cfg.clone();
        bad.dual_final.k_layers = 0;
        assert!(bad.validate().is_err());
        bad.dual_final.k_layers = bad.n_layers;
        assert!(bad.validate().is_err());

        // Invalid loop_halt fails closed
        let mut bad_loop = cfg.clone();
        bad_loop.loop_halt.min_passes = 4;
        bad_loop.loop_halt.max_passes = 3;
        assert!(bad_loop.validate().is_err());
    }

    #[test]
    fn inkling2_mini_default_is_the_crates_own_mini() {
        let mini = SmallConfig::inkling2_mini_default();
        let body = crate::inkling2::config::Config::from_json("{}").unwrap();
        assert_eq!((mini.n_layers, mini.hidden, mini.moe_intermediate_size), (body.num_hidden_layers, body.hidden_size, body.moe_intermediate_size));
        mini.validate().unwrap();
    }
}
