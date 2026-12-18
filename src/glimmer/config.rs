// SPDX-License-Identifier: Apache-2.0
//! Muse Glimmer 1.5 (`muse_glimmer`) configuration parsed from Hugging Face `config.json`.

use std::path::Path;

use anyhow::{bail, Context, Result};
use serde::{Deserialize, Serialize};

/// Per-layer attention pattern.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LayerKind {
    SlidingAttention,
    FullAttention,
}

/// Complete text-backbone configuration for `MuseGlimmerForConditionalGeneration`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct GlimmerConfig {
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub vocab_size: usize,
    pub max_position_embeddings: usize,
    pub sliding_window: usize,
    pub layer_types: Vec<LayerKind>,
    pub layer_rope_theta: Vec<f64>,
    pub rms_norm_eps: f64,
    pub post_norm_eps: f64,
    pub qk_scale_factor: f64,
    pub output_multiplier: f64,
    pub final_logit_softcapping: f64,
    pub tie_word_embeddings: bool,
    pub bos_token_id: u32,
    pub eos_token_ids: Vec<u32>,
    pub eom_token_id: u32,
    pub pad_token_id: u32,
    pub start_token_id: u32,
    pub message_token_id: u32,
}

#[derive(Deserialize)]
struct HfRootConfig {
    #[serde(default)]
    text_config: Option<HfTextConfig>,
    #[serde(flatten)]
    flat: Option<HfTextConfig>,
}

#[derive(Deserialize)]
struct HfTextConfig {
    hidden_size: usize,
    intermediate_size: usize,
    num_hidden_layers: usize,
    num_attention_heads: usize,
    num_key_value_heads: usize,
    head_dim: usize,
    vocab_size: usize,
    #[serde(default = "default_max_pos")]
    max_position_embeddings: usize,
    #[serde(default = "default_swa")]
    sliding_window: usize,
    layer_types: Vec<LayerKind>,
    #[serde(default)]
    layer_rope_theta: Vec<f64>,
    #[serde(default = "default_rms_eps")]
    rms_norm_eps: f64,
    #[serde(default = "default_post_norm_eps")]
    post_norm_eps: f64,
    #[serde(default = "default_qk_scale")]
    qk_scale_factor: f64,
    #[serde(default = "default_output_mult")]
    output_multiplier: f64,
    #[serde(default)]
    final_logit_softcapping: f64,
    #[serde(default)]
    tie_word_embeddings: bool,
    #[serde(default = "default_bos")]
    bos_token_id: u32,
    #[serde(default = "default_eos")]
    eos_token_id: EosField,
    #[serde(default = "default_pad")]
    pad_token_id: Option<u32>,
    #[serde(default)]
    rope_parameters: Option<RopeParams>,
}

#[derive(Deserialize)]
struct RopeParams {
    #[serde(default = "default_rope_theta")]
    rope_theta: f64,
}

#[derive(Deserialize)]
#[serde(untagged)]
enum EosField {
    One(u32),
    Many(Vec<u32>),
}

fn default_max_pos() -> usize {
    1_048_576
}
fn default_swa() -> usize {
    2048
}
fn default_rms_eps() -> f64 {
    1e-5
}
fn default_post_norm_eps() -> f64 {
    1e-8
}
fn default_qk_scale() -> f64 {
    3.87
}
fn default_output_mult() -> f64 {
    0.196_116_135_138_184_04
}
fn default_bos() -> u32 {
    200_000
}
fn default_eos() -> EosField {
    EosField::Many(vec![200_001, 200_008])
}
fn default_pad() -> Option<u32> {
    Some(200_018)
}
fn default_rope_theta() -> f64 {
    500_000.0
}

impl GlimmerConfig {
    /// Exact configuration of `meta-models/Muse-Glimmer-1.5-30B`.
    pub fn muse_glimmer_1_5_30b() -> Self {
        let mut layer_types = Vec::with_capacity(52);
        let mut layer_rope_theta = Vec::with_capacity(52);
        for i in 0..52 {
            if (i + 1) % 4 == 0 {
                layer_types.push(LayerKind::FullAttention);
                layer_rope_theta.push(0.0);
            } else {
                layer_types.push(LayerKind::SlidingAttention);
                layer_rope_theta.push(500_000.0);
            }
        }
        Self {
            hidden_size: 6656,
            intermediate_size: 19_968,
            num_hidden_layers: 52,
            num_attention_heads: 32,
            num_key_value_heads: 2,
            head_dim: 128,
            vocab_size: 202_048,
            max_position_embeddings: 1_048_576,
            sliding_window: 2048,
            layer_types,
            layer_rope_theta,
            rms_norm_eps: 1e-5,
            post_norm_eps: 1e-8,
            qk_scale_factor: 3.87,
            output_multiplier: 0.196_116_135_138_184_04,
            final_logit_softcapping: 20.0,
            tie_word_embeddings: false,
            bos_token_id: 200_000,
            eos_token_ids: vec![200_001, 200_008],
            eom_token_id: 200_007,
            pad_token_id: 200_018,
            start_token_id: 200_022,
            message_token_id: 200_023,
        }
    }

    /// Tiny 4-layer config (`3` sliding + `1` full NoPE) for fast CPU `f64` parity and grad checks.
    pub fn tiny() -> Self {
        Self {
            hidden_size: 32,
            intermediate_size: 48,
            num_hidden_layers: 4,
            num_attention_heads: 4,
            num_key_value_heads: 2,
            head_dim: 8,
            vocab_size: 64,
            max_position_embeddings: 128,
            sliding_window: 4,
            layer_types: vec![
                LayerKind::SlidingAttention,
                LayerKind::SlidingAttention,
                LayerKind::SlidingAttention,
                LayerKind::FullAttention,
            ],
            layer_rope_theta: vec![500_000.0, 500_000.0, 500_000.0, 0.0],
            rms_norm_eps: 1e-5,
            post_norm_eps: 1e-8,
            qk_scale_factor: 3.87,
            output_multiplier: 0.196_116_135_138_184_04,
            final_logit_softcapping: 20.0,
            tie_word_embeddings: false,
            bos_token_id: 1,
            eos_token_ids: vec![2, 3],
            eom_token_id: 4,
            pad_token_id: 0,
            start_token_id: 5,
            message_token_id: 6,
        }
    }

    /// Parse from a Hugging Face `config.json` file (either root multimodal or bare `text_config`).
    pub fn from_json_file(path: &Path) -> Result<Self> {
        let text = std::fs::read_to_string(path)
            .with_context(|| format!("read glimmer config {}", path.display()))?;
        Self::from_json_str(&text)
            .with_context(|| format!("parse glimmer config {}", path.display()))
    }

    /// Parse from a Hugging Face `config.json` string.
    pub fn from_json_str(json: &str) -> Result<Self> {
        let root: HfRootConfig = serde_json::from_str(json)?;
        let tc = root
            .text_config
            .or(root.flat)
            .context("missing text_config or text model fields")?;
        let default_theta = tc
            .rope_parameters
            .as_ref()
            .map(|r| r.rope_theta)
            .unwrap_or_else(default_rope_theta);
        let layer_rope_theta = if tc.layer_rope_theta.is_empty() {
            tc.layer_types
                .iter()
                .map(|t| match t {
                    LayerKind::SlidingAttention => default_theta,
                    LayerKind::FullAttention => 0.0,
                })
                .collect()
        } else {
            tc.layer_rope_theta
        };
        let eos_token_ids = match tc.eos_token_id {
            EosField::One(id) => vec![id],
            EosField::Many(ids) => ids,
        };
        let cfg = Self {
            hidden_size: tc.hidden_size,
            intermediate_size: tc.intermediate_size,
            num_hidden_layers: tc.num_hidden_layers,
            num_attention_heads: tc.num_attention_heads,
            num_key_value_heads: tc.num_key_value_heads,
            head_dim: tc.head_dim,
            vocab_size: tc.vocab_size,
            max_position_embeddings: tc.max_position_embeddings,
            sliding_window: tc.sliding_window,
            layer_types: tc.layer_types,
            layer_rope_theta,
            rms_norm_eps: tc.rms_norm_eps,
            post_norm_eps: tc.post_norm_eps,
            qk_scale_factor: tc.qk_scale_factor,
            output_multiplier: tc.output_multiplier,
            final_logit_softcapping: tc.final_logit_softcapping,
            tie_word_embeddings: tc.tie_word_embeddings,
            bos_token_id: tc.bos_token_id,
            eos_token_ids,
            eom_token_id: 200_007,
            pad_token_id: tc.pad_token_id.unwrap_or(200_018),
            start_token_id: 200_022,
            message_token_id: 200_023,
        };
        cfg.validate()?;
        Ok(cfg)
    }

    /// Fail-closed validation of dimensions, layer arrays, and positive numerical parameters.
    pub fn validate(&self) -> Result<()> {
        if self.hidden_size == 0 || self.intermediate_size == 0 || self.num_hidden_layers == 0 {
            bail!("glimmer dimensions must be positive");
        }
        if self.num_attention_heads == 0 || self.num_key_value_heads == 0 || self.head_dim == 0 {
            bail!("glimmer head configuration must be positive");
        }
        if !self.num_attention_heads.is_multiple_of(self.num_key_value_heads) {
            bail!(
                "num_attention_heads ({}) must be divisible by num_key_value_heads ({})",
                self.num_attention_heads,
                self.num_key_value_heads
            );
        }
        if !self.head_dim.is_multiple_of(2) {
            bail!("head_dim ({}) must be even for rotate_half RoPE", self.head_dim);
        }
        if self.vocab_size == 0 {
            bail!("vocab_size must be positive");
        }
        if self.sliding_window == 0 {
            bail!("sliding_window must be positive");
        }
        if self.layer_types.len() != self.num_hidden_layers {
            bail!(
                "layer_types len ({}) != num_hidden_layers ({})",
                self.layer_types.len(),
                self.num_hidden_layers
            );
        }
        if self.layer_rope_theta.len() != self.num_hidden_layers {
            bail!(
                "layer_rope_theta len ({}) != num_hidden_layers ({})",
                self.layer_rope_theta.len(),
                self.num_hidden_layers
            );
        }
        for &theta in &self.layer_rope_theta {
            if !theta.is_finite() || theta < 0.0 {
                bail!("invalid layer_rope_theta {theta}");
            }
        }
        if !self.rms_norm_eps.is_finite() || self.rms_norm_eps <= 0.0 {
            bail!("invalid rms_norm_eps {}", self.rms_norm_eps);
        }
        if !self.post_norm_eps.is_finite() || self.post_norm_eps <= 0.0 {
            bail!("invalid post_norm_eps {}", self.post_norm_eps);
        }
        if !self.qk_scale_factor.is_finite() || self.qk_scale_factor <= 0.0 {
            bail!("invalid qk_scale_factor {}", self.qk_scale_factor);
        }
        if !self.output_multiplier.is_finite() || self.output_multiplier <= 0.0 {
            bail!("invalid output_multiplier {}", self.output_multiplier);
        }
        if !self.final_logit_softcapping.is_finite() || self.final_logit_softcapping < 0.0 {
            bail!("invalid final_logit_softcapping {}", self.final_logit_softcapping);
        }
        Ok(())
    }

    #[inline]
    pub fn q_dim(&self) -> usize {
        self.num_attention_heads * self.head_dim
    }

    #[inline]
    pub fn kv_dim(&self) -> usize {
        self.num_key_value_heads * self.head_dim
    }

    #[inline]
    pub fn kv_group_size(&self) -> usize {
        self.num_attention_heads / self.num_key_value_heads
    }

    #[inline]
    pub fn is_sliding(&self, layer: usize) -> bool {
        self.layer_types[layer] == LayerKind::SlidingAttention
    }

    /// Per-layer RoPE base theta, or `None` when `layer_rope_theta[layer] == 0.0` (NoPE).
    #[inline]
    pub fn rope_theta(&self, layer: usize) -> Option<f64> {
        let t = self.layer_rope_theta[layer];
        if t > 0.0 {
            Some(t)
        } else {
            None
        }
    }

    /// Additive shift stored in HF safetensors for Muse Glimmer norms:
    /// all four block layer norms use `weight + 1.0`; final `norm.weight` is unshifted (`0.0`).
    #[inline]
    pub fn norm_shift(tensor_name: &str) -> f64 {
        if tensor_name.ends_with("layernorm.weight") {
            1.0
        } else {
            0.0
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn preset_30b_matches_released_geometry() {
        let c = GlimmerConfig::muse_glimmer_1_5_30b();
        c.validate().unwrap();
        assert_eq!(c.hidden_size, 6656);
        assert_eq!(c.intermediate_size, 19_968);
        assert_eq!(c.q_dim(), 4096);
        assert_eq!(c.kv_dim(), 256);
        assert_eq!(c.kv_group_size(), 16);
        assert_eq!(
            c.layer_types
                .iter()
                .filter(|t| **t == LayerKind::SlidingAttention)
                .count(),
            39
        );
        assert_eq!(
            c.layer_types
                .iter()
                .filter(|t| **t == LayerKind::FullAttention)
                .count(),
            13
        );
        assert!(c.is_sliding(0));
        assert_eq!(c.rope_theta(0), Some(500_000.0));
        assert!(!c.is_sliding(3));
        assert_eq!(c.rope_theta(3), None);
        assert_eq!(
            GlimmerConfig::norm_shift("model.language_model.layers.0.input_layernorm.weight"),
            1.0
        );
        assert_eq!(
            GlimmerConfig::norm_shift(
                "model.language_model.layers.0.post_feedforward_layernorm.weight"
            ),
            1.0
        );
        assert_eq!(GlimmerConfig::norm_shift("model.language_model.norm.weight"), 0.0);
    }

    #[test]
    fn parses_wrapped_hf_text_config() {
        let json = r#"{
            "architectures": ["MuseGlimmerForConditionalGeneration"],
            "model_type": "muse_glimmer",
            "text_config": {
                "hidden_size": 32,
                "intermediate_size": 48,
                "num_hidden_layers": 4,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "head_dim": 8,
                "vocab_size": 64,
                "sliding_window": 4,
                "layer_types": ["sliding_attention", "sliding_attention", "sliding_attention", "full_attention"],
                "layer_rope_theta": [500000.0, 500000.0, 500000.0, 0],
                "rms_norm_eps": 1e-5,
                "post_norm_eps": 1e-8,
                "qk_scale_factor": 3.87,
                "output_multiplier": 0.19611613513818404,
                "final_logit_softcapping": 20.0,
                "tie_word_embeddings": false,
                "bos_token_id": 200000,
                "eos_token_id": 200001,
                "pad_token_id": 200018
            }
        }"#;
        let c = GlimmerConfig::from_json_str(json).unwrap();
        assert_eq!(c.num_hidden_layers, 4);
        assert_eq!(c.eos_token_ids, vec![200_001]);
        assert_eq!(c.rope_theta(3), None);
        assert_eq!(c.rope_theta(2), Some(500_000.0));
    }
}
