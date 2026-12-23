// SPDX-License-Identifier: Apache-2.0
//! Zero-pickle safetensors bundle loader for Nano v2 inference.
//!
//! Loads `config.json`, memory-mapped `model.safetensors` and optional `ns_enc.safetensors`
//! (with O(1) cached byte-offset index), declarative JSON profiles (`route_profile.json`,
//! `triggers.json`), DeBERTa encoder config, and both HuggingFace `tokenizer.json` files
//! without Python or pickle.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fs::File;
use std::path::{Component, Path, PathBuf};

use anyhow::{bail, Context, Result};
use half::{bf16, f16};
use memmap2::Mmap;
use safetensors::{Dtype as StDtype, SafeTensors};
use serde::{Deserialize, Serialize};
use tokenizers::{Tokenizer, TruncationDirection, TruncationParams, TruncationStrategy};

use super::super::loop_block::LoopConfig;

/// Trunk transformer hyperparameters (`config.json -> trunk`).
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub struct TrunkConfig {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub n_layers: usize,
    pub n_heads: usize,
    pub head_dim: usize,
    pub intermediate_size: usize,
    #[serde(default = "default_rms_eps")]
    pub rms_eps: f64,
    #[serde(default = "default_max_seq")]
    pub max_seq: usize,
    #[serde(default = "default_rope_theta")]
    pub rope_theta: f64,
    #[serde(default = "default_dtype")]
    pub dtype: String,
    /// Optional number of KV heads for GQA (`None` => MHA where `n_kv_heads == n_heads`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub n_kv_heads: Option<usize>,
    /// Optional per-head RMSNorm on Q and K before RoPE (Qwen3 `q_norm` / `k_norm`).
    #[serde(default)]
    pub qk_norm: bool,
}

fn default_rms_eps() -> f64 { 1e-5 }
fn default_max_seq() -> usize { 2048 }
fn default_rope_theta() -> f64 { 10000.0 }
fn default_dtype() -> String { "bfloat16".to_string() }

impl TrunkConfig {
    /// Effective number of KV heads (`n_kv_heads`, defaulting to `n_heads` for MHA).
    pub fn effective_n_kv_heads(&self) -> usize {
        self.n_kv_heads.unwrap_or(self.n_heads)
    }

    /// Convert to `body::Cfg` for interoperability with training/shared code.
    pub fn to_body_cfg(&self) -> super::super::body::Cfg {
        super::super::body::Cfg {
            vocab: self.vocab_size,
            hidden: self.hidden_size,
            layers: self.n_layers,
            heads: self.n_heads,
            kv_heads: self.effective_n_kv_heads(),
            head_dim: self.head_dim,
            ffn: self.intermediate_size,
            eps: self.rms_eps,
            theta: self.rope_theta,
            qk_norm: self.qk_norm,
        }
    }

    pub fn validate(&self) -> Result<()> {
        if self.vocab_size == 0 || self.hidden_size == 0 || self.n_layers == 0
            || self.n_heads == 0 || self.head_dim == 0 || self.intermediate_size == 0
        {
            bail!("trunk config dimensions must all be > 0: {self:?}");
        }
        let n_kv = self.effective_n_kv_heads();
        if n_kv == 0 || self.n_heads % n_kv != 0 {
            bail!(
                "trunk config n_heads ({}) must be a positive multiple of n_kv_heads ({n_kv})",
                self.n_heads
            );
        }
        if self.n_heads * self.head_dim != self.hidden_size {
            bail!(
                "trunk config n_heads * head_dim ({}) != hidden_size ({})",
                self.n_heads * self.head_dim,
                self.hidden_size
            );
        }
        if self.head_dim % 2 != 0 {
            bail!("trunk config head_dim ({}) must be even for RoPE", self.head_dim);
        }
        if !self.rms_eps.is_finite() || self.rms_eps <= 0.0 {
            bail!("trunk config rms_eps must be finite > 0, got {}", self.rms_eps);
        }
        if !self.rope_theta.is_finite() || self.rope_theta <= 0.0 {
            bail!("trunk config rope_theta must be finite > 0, got {}", self.rope_theta);
        }
        if self.max_seq == 0 {
            bail!("trunk config max_seq must be > 0");
        }
        Ok(())
    }
}

/// Raw serde helper for `DefaultTemps` so Nano v3 (`choice_lm`) can distinguish
/// operator-configured per-organ temperatures from legacy v2.0 defaults.
#[derive(Deserialize)]
struct DefaultTempsRaw {
    #[serde(default)]
    score: Option<f64>,
    #[serde(default)]
    noul: Option<f64>,
    #[serde(default)]
    choice: Option<f64>,
    #[serde(default)]
    choice_pool: Option<String>,
    #[serde(default)]
    choice_temp_linear: Option<bool>,
    #[serde(default)]
    urgency: Option<f64>,
    #[serde(default)]
    ns: Option<f64>,
    #[serde(default)]
    noul_pairm_temp_base: Option<f64>,
}

/// Default per-organ temperatures and pool settings (`config.json -> default_temps`).
/// Note: `Serialize` always emits all numeric temperature fields, so serializing `DefaultTemps::default()`
/// and deserializing it back marks those fields as explicit (`*_explicit = true`); Nano v3 bundles
/// should either omit `default_temps` in JSON or use `DefaultTemps::v3_unit()`.
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(from = "DefaultTempsRaw")]
pub struct DefaultTemps {
    pub score: f64,
    pub noul: f64,
    pub choice: f64,
    pub choice_pool: String,
    pub choice_temp_linear: bool,
    pub urgency: f64,
    pub ns: f64,
    pub noul_pairm_temp_base: Option<f64>,
    #[serde(skip)]
    score_explicit: bool,
    #[serde(skip)]
    noul_explicit: bool,
    #[serde(skip)]
    choice_explicit: bool,
    #[serde(skip)]
    urgency_explicit: bool,
}

impl From<DefaultTempsRaw> for DefaultTemps {
    fn from(raw: DefaultTempsRaw) -> Self {
        Self {
            score: raw.score.unwrap_or_else(default_score_temp),
            noul: raw.noul.unwrap_or_else(default_noul_temp),
            choice: raw.choice.unwrap_or_else(default_choice_temp),
            choice_pool: raw.choice_pool.unwrap_or_else(default_choice_pool),
            choice_temp_linear: raw.choice_temp_linear.unwrap_or_else(default_true),
            urgency: raw.urgency.unwrap_or_else(default_urgency_temp),
            ns: raw.ns.unwrap_or_else(default_ns_temp),
            noul_pairm_temp_base: raw.noul_pairm_temp_base,
            score_explicit: raw.score.is_some(),
            noul_explicit: raw.noul.is_some(),
            choice_explicit: raw.choice.is_some(),
            urgency_explicit: raw.urgency.is_some(),
        }
    }
}

fn default_score_temp() -> f64 { 0.23 }
fn default_noul_temp() -> f64 { 0.23 }
fn default_choice_temp() -> f64 { 0.30 }
fn default_choice_pool() -> String { "mean".to_string() }
fn default_true() -> bool { true }
fn default_urgency_temp() -> f64 { 0.30 }
fn default_ns_temp() -> f64 { 1.00 }

impl Default for DefaultTemps {
    fn default() -> Self {
        Self {
            score: default_score_temp(),
            noul: default_noul_temp(),
            choice: default_choice_temp(),
            choice_pool: default_choice_pool(),
            choice_temp_linear: true,
            urgency: default_urgency_temp(),
            ns: default_ns_temp(),
            noul_pairm_temp_base: None,
            score_explicit: false,
            noul_explicit: false,
            choice_explicit: false,
            urgency_explicit: false,
        }
    }
}

impl DefaultTemps {
    /// Unit (`1.0`) per-organ multipliers suitable for calibrated Nano v3 (`choice_lm`) bundles.
    pub fn v3_unit() -> Self {
        Self {
            score: 1.0,
            noul: 1.0,
            choice: 1.0,
            choice_pool: default_choice_pool(),
            choice_temp_linear: true,
            urgency: 1.0,
            ns: 1.0,
            noul_pairm_temp_base: None,
            score_explicit: true,
            noul_explicit: true,
            choice_explicit: true,
            urgency_explicit: true,
        }
    }

    /// Pre-serve temperature multiplier on top of calibrated `choice_lm.tau()` for `organ`.
    /// Returns `1.0` unless the operator explicitly set `config.default_temps.<organ>`.
    pub fn choice_lm_scale(&self, organ: &str) -> f64 {
        match organ {
            "choice" if self.choice_explicit => self.choice,
            "noul" if self.noul_explicit => self.noul,
            "score" if self.score_explicit => self.score,
            "urgency" if self.urgency_explicit => self.urgency,
            _ => 1.0,
        }
    }

    pub fn validate(&self) -> Result<()> {
        for (name, v) in [
            ("default_temps.score", self.score),
            ("default_temps.noul", self.noul),
            ("default_temps.choice", self.choice),
            ("default_temps.urgency", self.urgency),
            ("default_temps.ns", self.ns),
        ] {
            if !v.is_finite() || v <= 0.0 {
                bail!("{name} must be finite > 0, got {v}");
            }
        }
        if let Some(tb) = self.noul_pairm_temp_base {
            if !tb.is_finite() || tb <= 0.0 {
                bail!("default_temps.noul_pairm_temp_base must be finite > 0, got {tb}");
            }
        }
        Ok(())
    }

    pub fn choice_pair_mean_pool(&self) -> bool {
        matches!(
            self.choice_pool.trim().to_ascii_lowercase().as_str(),
            "mean" | "1" | "true" | "yes"
        )
    }
}

/// Relative paths to weight files (`config.json -> weights`).
#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct WeightsConfig {
    pub model: String,
    #[serde(default)]
    pub ns_enc: Option<String>,
}

/// NLI encoder metadata (`config.json -> ns_enc`).
#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct NsEncMeta {
    pub tpl: String,
    #[serde(default = "default_num_labels")]
    pub num_labels: usize,
    #[serde(default = "default_ns_max_len")]
    pub max_len: usize,
    pub config_path: String,
}

fn default_num_labels() -> usize { 1 }
fn default_ns_max_len() -> usize { 192 }

/// Urgency head metadata (`config.json -> uns`).
#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct UnsMeta {
    pub asks: Vec<String>,
    pub d: usize,
    #[serde(default = "default_nf")]
    pub nf: usize,
    #[serde(default = "default_proj")]
    pub proj: usize,
    #[serde(default = "default_uns_hidden")]
    pub hidden: usize,
    #[serde(default)]
    pub temp: Option<f64>,
    #[serde(default)]
    pub pool: bool,
}

fn default_nf() -> usize { 8 }
fn default_proj() -> usize { 32 }
fn default_uns_hidden() -> usize { 64 }

/// Per-read residual head metadata (`config.json -> rh.reads.<id>`).
#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct ReadHeadMeta {
    pub d: usize,
    #[serde(default = "default_rh_hidden")]
    pub hidden: usize,
    #[serde(default)]
    pub ask: Option<String>,
}

fn default_rh_hidden() -> usize { 32 }

#[derive(Clone, Debug, Default, Deserialize, Serialize)]
pub struct RhMeta {
    #[serde(default)]
    pub reads: BTreeMap<String, ReadHeadMeta>,
}

#[derive(Clone, Debug, Default, Deserialize, Serialize)]
pub struct TokenizersConfig {
    #[serde(default)]
    pub trunk: Option<String>,
    #[serde(default)]
    pub ns_enc: Option<String>,
}

#[derive(Clone, Debug, Default, Deserialize, Serialize)]
pub struct ProfilesConfig {
    #[serde(default)]
    pub route_profile: Option<String>,
    #[serde(default)]
    pub triggers: Option<String>,
}

/// Optional upper-layer latent loop configuration (`config.json -> gemma4.upper_loop`).
/// Enables configurable multi-pass refinement (`passes in 1..=max_passes`) over the upper
/// layers `[start_layer..end_layer)` while keeping `passes == 1` an exact identity pass.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub struct Gemma4UpperLoopConfig {
    #[serde(default = "default_upper_loop_start")]
    pub start_layer: usize,
    #[serde(default = "default_upper_loop_end")]
    pub end_layer: usize,
    #[serde(default = "default_upper_loop_default_passes")]
    pub default_passes: usize,
    #[serde(default = "default_upper_loop_max_passes")]
    pub max_passes: usize,
    #[serde(default = "default_upper_loop_damping")]
    pub damping_alpha: f64,
    #[serde(default)]
    pub has_g_res: bool,
}

fn default_upper_loop_start() -> usize { 15 }
fn default_upper_loop_end() -> usize { 35 }
fn default_upper_loop_default_passes() -> usize { 1 }
fn default_upper_loop_max_passes() -> usize { 4 }
fn default_upper_loop_damping() -> f64 { 0.25 }

impl Default for Gemma4UpperLoopConfig {
    fn default() -> Self {
        Self {
            start_layer: default_upper_loop_start(),
            end_layer: default_upper_loop_end(),
            default_passes: default_upper_loop_default_passes(),
            max_passes: default_upper_loop_max_passes(),
            damping_alpha: default_upper_loop_damping(),
            has_g_res: false,
        }
    }
}

impl Gemma4UpperLoopConfig {
    pub fn validate(
        &self,
        num_hidden_layers: usize,
        first_kv_shared: usize,
        archive_has_g_res: bool,
    ) -> Result<()> {
        if self.start_layer >= self.end_layer || self.end_layer > num_hidden_layers {
            bail!(
                "gemma4.upper_loop layer range [{}..{}) invalid for num_hidden_layers={num_hidden_layers}",
                self.start_layer,
                self.end_layer
            );
        }
        if self.max_passes > 1 && self.start_layer < first_kv_shared {
            bail!(
                "gemma4.upper_loop start_layer ({}) must be >= first_kv_shared_layer_idx ({first_kv_shared}) when max_passes={} > 1",
                self.start_layer,
                self.max_passes
            );
        }
        if self.default_passes == 0 || self.max_passes < self.default_passes {
            bail!(
                "gemma4.upper_loop invalid pass bounds default={} max={}",
                self.default_passes,
                self.max_passes
            );
        }
        if !self.damping_alpha.is_finite() || self.damping_alpha < 0.0 || self.damping_alpha > 1.0 {
            bail!(
                "gemma4.upper_loop damping_alpha must be in [0.0, 1.0], got {}",
                self.damping_alpha
            );
        }
        if self.max_passes > 1 && self.damping_alpha == 0.0 && !archive_has_g_res {
            bail!(
                "gemma4.upper_loop damping_alpha=0.0 requires trained upper_loop.g_res when max_passes={} > 1",
                self.max_passes
            );
        }
        Ok(())
    }

    pub fn resolve_passes(&self, req: Option<usize>) -> Result<usize> {
        let p = req.unwrap_or(self.default_passes);
        if p == 0 || p > self.max_passes {
            bail!(
                "requested loop_passes={p} outside allowed range 1..={}",
                self.max_passes
            );
        }
        Ok(p)
    }
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub struct Gemma4RopeParams {
    #[serde(default = "default_vision_rope_theta")]
    pub rope_theta: f64,
}

impl Default for Gemma4RopeParams {
    fn default() -> Self {
        Self {
            rope_theta: default_vision_rope_theta(),
        }
    }
}

fn default_vision_hidden_size() -> usize { 768 }
fn default_vision_layers() -> usize { 16 }
fn default_vision_heads() -> usize { 12 }
fn default_vision_head_dim() -> usize { 64 }
fn default_vision_intermediate() -> usize { 3072 }
fn default_vision_patch_size() -> usize { 16 }
fn default_vision_pool_kernel() -> usize { 3 }
fn default_vision_pos_emb_size() -> usize { 10240 }
fn default_vision_max_soft_tokens() -> usize { 280 }
fn default_vision_rms_eps() -> f64 { 1e-6 }
fn default_vision_rope_theta() -> f64 { 100.0 }
fn default_gelu_tanh() -> String { "gelu_pytorch_tanh".to_string() }

/// Gemma-4 vision-tower configuration (`vision_config`).
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub struct Gemma4VisionConfig {
    #[serde(default = "default_vision_hidden_size")]
    pub hidden_size: usize,
    #[serde(default = "default_vision_layers")]
    pub num_hidden_layers: usize,
    #[serde(default = "default_vision_heads")]
    pub num_attention_heads: usize,
    #[serde(default = "default_vision_heads")]
    pub num_key_value_heads: usize,
    #[serde(default = "default_vision_head_dim")]
    pub head_dim: usize,
    #[serde(default = "default_vision_intermediate")]
    pub intermediate_size: usize,
    #[serde(default = "default_vision_patch_size")]
    pub patch_size: usize,
    #[serde(default = "default_vision_pool_kernel")]
    pub pooling_kernel_size: usize,
    #[serde(default = "default_vision_pos_emb_size")]
    pub position_embedding_size: usize,
    #[serde(default = "default_vision_max_soft_tokens", alias = "default_output_length")]
    pub max_soft_tokens: usize,
    #[serde(default = "default_vision_rms_eps")]
    pub rms_norm_eps: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rope_theta: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rope_parameters: Option<Gemma4RopeParams>,
    #[serde(default = "default_true")]
    pub use_clipped_linears: bool,
    #[serde(default)]
    pub standardize: bool,
    #[serde(default = "default_gelu_tanh")]
    pub hidden_activation: String,
}

impl Default for Gemma4VisionConfig {
    fn default() -> Self {
        Self {
            hidden_size: default_vision_hidden_size(),
            num_hidden_layers: default_vision_layers(),
            num_attention_heads: default_vision_heads(),
            num_key_value_heads: default_vision_heads(),
            head_dim: default_vision_head_dim(),
            intermediate_size: default_vision_intermediate(),
            patch_size: default_vision_patch_size(),
            pooling_kernel_size: default_vision_pool_kernel(),
            position_embedding_size: default_vision_pos_emb_size(),
            max_soft_tokens: default_vision_max_soft_tokens(),
            rms_norm_eps: default_vision_rms_eps(),
            rope_theta: Some(default_vision_rope_theta()),
            rope_parameters: None,
            use_clipped_linears: true,
            standardize: false,
            hidden_activation: default_gelu_tanh(),
        }
    }
}

impl Gemma4VisionConfig {
    pub fn effective_rope_theta(&self) -> f64 {
        self.rope_theta
            .or_else(|| self.rope_parameters.as_ref().map(|p| p.rope_theta))
            .unwrap_or_else(default_vision_rope_theta)
    }

    pub fn validate(&self) -> Result<()> {
        if self.hidden_size == 0
            || self.num_hidden_layers == 0
            || self.num_attention_heads == 0
            || self.num_key_value_heads == 0
            || self.head_dim == 0
            || self.intermediate_size == 0
            || self.patch_size == 0
            || self.pooling_kernel_size == 0
            || self.position_embedding_size == 0
            || self.max_soft_tokens == 0
        {
            bail!("gemma4 vision_config dimensions must all be > 0");
        }
        if self.head_dim % 4 != 0 {
            bail!("gemma4 vision_config head_dim ({}) must be divisible by 4 for 2D axial RoPE", self.head_dim);
        }
        if self.num_attention_heads % self.num_key_value_heads != 0 {
            bail!("gemma4 vision_config num_attention_heads must divide by num_key_value_heads");
        }
        if !self.rms_norm_eps.is_finite() || self.rms_norm_eps <= 0.0 {
            bail!("gemma4 vision_config rms_norm_eps must be finite > 0");
        }
        let theta = self.effective_rope_theta();
        if !theta.is_finite() || theta <= 0.0 {
            bail!("gemma4 vision_config rope_theta must be finite > 0");
        }
        Ok(())
    }
}

fn default_audio_hidden_size() -> usize { 1024 }
fn default_audio_layers() -> usize { 12 }
fn default_audio_heads() -> usize { 8 }
fn default_audio_head_dim() -> usize { 128 }
fn default_audio_subsampling_channels() -> Vec<usize> { vec![128, 32] }
fn default_audio_conv_kernel() -> usize { 5 }
fn default_audio_chunk_size() -> usize { 12 }
fn default_audio_context_left() -> usize { 13 }
fn default_audio_logit_cap() -> f64 { 50.0 }
fn default_audio_residual_weight() -> f64 { 0.5 }
fn default_audio_grad_clip() -> f64 { 1e10 }
fn default_audio_rms_eps() -> f64 { 1e-6 }
fn default_audio_output_proj() -> usize { 1536 }
fn default_audio_input_feat() -> usize { 128 }
fn default_audio_max_mel_frames() -> usize { 1500 }

/// Gemma-4 conformer audio-tower configuration (`audio_config`).
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub struct Gemma4AudioConfig {
    #[serde(default = "default_audio_hidden_size")]
    pub hidden_size: usize,
    #[serde(default = "default_audio_layers")]
    pub num_hidden_layers: usize,
    #[serde(default = "default_audio_heads")]
    pub num_attention_heads: usize,
    #[serde(default = "default_audio_head_dim")]
    pub head_dim: usize,
    #[serde(default = "default_audio_subsampling_channels")]
    pub subsampling_conv_channels: Vec<usize>,
    #[serde(default = "default_audio_conv_kernel")]
    pub conv_kernel_size: usize,
    #[serde(default = "default_audio_chunk_size")]
    pub attention_chunk_size: usize,
    #[serde(default = "default_audio_context_left")]
    pub attention_context_left: usize,
    #[serde(default)]
    pub attention_context_right: usize,
    #[serde(default = "default_audio_logit_cap")]
    pub attention_logit_cap: f64,
    #[serde(default = "default_audio_residual_weight")]
    pub residual_weight: f64,
    #[serde(default = "default_audio_grad_clip")]
    pub gradient_clipping: f64,
    #[serde(default = "default_audio_rms_eps")]
    pub rms_norm_eps: f64,
    #[serde(default = "default_true")]
    pub use_clipped_linears: bool,
    #[serde(default = "default_audio_output_proj")]
    pub output_proj_dims: usize,
    #[serde(default = "default_audio_input_feat")]
    pub input_feat_size: usize,
    #[serde(default = "default_audio_max_mel_frames")]
    pub max_mel_frames: usize,
}

impl Default for Gemma4AudioConfig {
    fn default() -> Self {
        Self {
            hidden_size: default_audio_hidden_size(),
            num_hidden_layers: default_audio_layers(),
            num_attention_heads: default_audio_heads(),
            head_dim: default_audio_head_dim(),
            subsampling_conv_channels: default_audio_subsampling_channels(),
            conv_kernel_size: default_audio_conv_kernel(),
            attention_chunk_size: default_audio_chunk_size(),
            attention_context_left: default_audio_context_left(),
            attention_context_right: 0,
            attention_logit_cap: default_audio_logit_cap(),
            residual_weight: default_audio_residual_weight(),
            gradient_clipping: default_audio_grad_clip(),
            rms_norm_eps: default_audio_rms_eps(),
            use_clipped_linears: true,
            output_proj_dims: default_audio_output_proj(),
            input_feat_size: default_audio_input_feat(),
            max_mel_frames: default_audio_max_mel_frames(),
        }
    }
}

impl Gemma4AudioConfig {
    pub fn validate(&self) -> Result<()> {
        if self.hidden_size == 0
            || self.num_hidden_layers == 0
            || self.num_attention_heads == 0
            || self.head_dim == 0
            || self.conv_kernel_size == 0
            || self.attention_chunk_size == 0
            || self.output_proj_dims == 0
            || self.input_feat_size == 0
            || self.max_mel_frames == 0
        {
            bail!("gemma4 audio_config dimensions must all be > 0");
        }
        if self.subsampling_conv_channels.len() != 2 {
            bail!(
                "gemma4 audio_config subsampling_conv_channels must have length 2, got {}",
                self.subsampling_conv_channels.len()
            );
        }
        if !self.rms_norm_eps.is_finite() || self.rms_norm_eps <= 0.0 {
            bail!("gemma4 audio_config rms_norm_eps must be finite > 0");
        }
        if !self.attention_logit_cap.is_finite() || self.attention_logit_cap <= 0.0 {
            bail!("gemma4 audio_config attention_logit_cap must be finite > 0");
        }
        Ok(())
    }
}

/// Gemma-4 text-tower architecture config (`config.json -> gemma4`), supporting per-layer
/// embeddings (PLE), hybrid sliding/full attention with distinct head dimensions, proportional
/// RoPE on full layers, double-wide KV-shared upper layers, optional upper-layer loop depth,
/// optional vision/audio towers, and final logit softcapping.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub struct Gemma4TextConfig {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub global_head_dim: usize,
    pub intermediate_size: usize,
    pub hidden_size_per_layer_input: usize,
    pub vocab_size_per_layer_input: usize,
    pub num_kv_shared_layers: usize,
    #[serde(default)]
    pub use_double_wide_mlp: bool,
    pub sliding_window: usize,
    #[serde(default = "default_gemma4_rms_eps")]
    pub rms_norm_eps: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub final_logit_softcapping: Option<f64>,
    #[serde(default = "default_gemma4_slide_theta")]
    pub sliding_rope_theta: f64,
    #[serde(default = "default_gemma4_full_theta")]
    pub full_rope_theta: f64,
    #[serde(default = "default_gemma4_partial_rotary")]
    pub full_partial_rotary_factor: f64,
    pub layer_types: Vec<String>,
    #[serde(default = "default_gemma4_max_seq")]
    pub max_seq: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bos_token_id: Option<u32>,
    /// Prompt framing for `choice_lm`: `"base"` (clean completion, default) or `"gemma4-chat"`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prompt_style: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub upper_loop: Option<Gemma4UpperLoopConfig>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vision_config: Option<Gemma4VisionConfig>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub audio_config: Option<Gemma4AudioConfig>,
    #[serde(default = "default_gemma4_pad_id")]
    pub pad_token_id: u32,
    #[serde(default = "default_gemma4_boi_id")]
    pub boi_token_id: u32,
    #[serde(default = "default_gemma4_image_id")]
    pub image_token_id: u32,
    #[serde(default = "default_gemma4_eoi_id")]
    pub eoi_token_id: u32,
    #[serde(default = "default_gemma4_boa_id")]
    pub boa_token_id: u32,
    #[serde(default = "default_gemma4_audio_id")]
    pub audio_token_id: u32,
    #[serde(default = "default_gemma4_eoa_id")]
    pub eoa_token_id: u32,
}

fn default_gemma4_rms_eps() -> f64 { 1e-6 }
fn default_gemma4_slide_theta() -> f64 { 10000.0 }
fn default_gemma4_full_theta() -> f64 { 1000000.0 }
fn default_gemma4_partial_rotary() -> f64 { 0.25 }
fn default_gemma4_max_seq() -> usize { 4096 }
fn default_gemma4_pad_id() -> u32 { 0 }
fn default_gemma4_boi_id() -> u32 { 255_999 }
fn default_gemma4_image_id() -> u32 { 258_880 }
fn default_gemma4_eoi_id() -> u32 { 258_882 }
fn default_gemma4_boa_id() -> u32 { 256_000 }
fn default_gemma4_audio_id() -> u32 { 258_881 }
fn default_gemma4_eoa_id() -> u32 { 258_883 }

impl Gemma4TextConfig {
    pub fn first_kv_shared_layer_idx(&self) -> usize {
        self.num_hidden_layers.saturating_sub(self.num_kv_shared_layers)
    }

    pub fn is_kv_shared_layer(&self, layer_idx: usize) -> bool {
        layer_idx >= self.first_kv_shared_layer_idx()
    }

    pub fn is_full_layer(&self, layer_idx: usize) -> bool {
        self.layer_types
            .get(layer_idx)
            .is_some_and(|s| s == "full_attention")
    }

    pub fn head_dim_for_layer(&self, layer_idx: usize) -> usize {
        if self.is_full_layer(layer_idx) {
            self.global_head_dim
        } else {
            self.head_dim
        }
    }

    pub fn mlp_dim_for_layer(&self, layer_idx: usize) -> usize {
        if self.use_double_wide_mlp && self.is_kv_shared_layer(layer_idx) {
            self.intermediate_size * 2
        } else {
            self.intermediate_size
        }
    }

    /// Last non-KV-shared layer index of `layer_type` (`"sliding_attention"` or `"full_attention"`).
    pub fn last_kv_source_layer(&self, is_full: bool) -> Option<usize> {
        let limit = self.first_kv_shared_layer_idx();
        (0..limit).rev().find(|&i| self.is_full_layer(i) == is_full)
    }

    pub fn validate(&self) -> Result<()> {
        if self.vocab_size == 0
            || self.hidden_size == 0
            || self.num_hidden_layers == 0
            || self.num_attention_heads == 0
            || self.num_key_value_heads == 0
            || self.head_dim == 0
            || self.global_head_dim == 0
            || self.intermediate_size == 0
            || self.sliding_window == 0
            || self.max_seq == 0
        {
            bail!("gemma4 config dimensions must all be > 0: {self:?}");
        }
        if self.num_attention_heads % self.num_key_value_heads != 0 {
            bail!(
                "gemma4 num_attention_heads ({}) must be a multiple of num_key_value_heads ({})",
                self.num_attention_heads,
                self.num_key_value_heads
            );
        }
        if self.head_dim % 2 != 0 || self.global_head_dim % 2 != 0 {
            bail!(
                "gemma4 head_dim ({}) and global_head_dim ({}) must be even",
                self.head_dim,
                self.global_head_dim
            );
        }
        if self.layer_types.len() != self.num_hidden_layers {
            bail!(
                "gemma4 layer_types len ({}) != num_hidden_layers ({})",
                self.layer_types.len(),
                self.num_hidden_layers
            );
        }
        for (i, lt) in self.layer_types.iter().enumerate() {
            if lt != "sliding_attention" && lt != "full_attention" {
                bail!("gemma4 layer_types[{i}] invalid: {lt:?}");
            }
        }
        if self.num_kv_shared_layers >= self.num_hidden_layers {
            bail!(
                "gemma4 num_kv_shared_layers ({}) must be < num_hidden_layers ({})",
                self.num_kv_shared_layers,
                self.num_hidden_layers
            );
        }
        let first_shared = self.first_kv_shared_layer_idx();
        for i in first_shared..self.num_hidden_layers {
            let is_full = self.is_full_layer(i);
            if self.last_kv_source_layer(is_full).is_none() {
                bail!(
                    "gemma4 kv-shared layer {i} ({}) has no prior non-shared source layer",
                    self.layer_types[i]
                );
            }
        }
        if self.hidden_size_per_layer_input > 0 && self.vocab_size_per_layer_input == 0 {
            bail!("gemma4 vocab_size_per_layer_input must be > 0 when hidden_size_per_layer_input > 0");
        }
        if !self.rms_norm_eps.is_finite() || self.rms_norm_eps <= 0.0 {
            bail!("gemma4 rms_norm_eps must be finite > 0, got {}", self.rms_norm_eps);
        }
        if !self.sliding_rope_theta.is_finite() || self.sliding_rope_theta <= 0.0 {
            bail!("gemma4 sliding_rope_theta must be finite > 0");
        }
        if !self.full_rope_theta.is_finite() || self.full_rope_theta <= 0.0 {
            bail!("gemma4 full_rope_theta must be finite > 0");
        }
        if !self.full_partial_rotary_factor.is_finite()
            || self.full_partial_rotary_factor <= 0.0
            || self.full_partial_rotary_factor > 1.0
        {
            bail!(
                "gemma4 full_partial_rotary_factor must be in (0, 1], got {}",
                self.full_partial_rotary_factor
            );
        }
        if let Some(cap) = self.final_logit_softcapping {
            if !cap.is_finite() || cap <= 0.0 {
                bail!("gemma4 final_logit_softcapping must be finite > 0, got {cap}");
            }
        }
        if let Some(ref ps) = self.prompt_style {
            if ps != "base" && ps != "gemma4-chat" {
                bail!("gemma4 prompt_style must be 'base' or 'gemma4-chat', got {ps:?}");
            }
        }
        if let Some(ref ul) = self.upper_loop {
            ul.validate(
                self.num_hidden_layers,
                self.first_kv_shared_layer_idx(),
                ul.has_g_res,
            )?;
        }
        if let Some(ref vc) = self.vision_config {
            vc.validate()?;
        }
        if let Some(ref ac) = self.audio_config {
            ac.validate()?;
        }
        Ok(())
    }
}

/// Top-level bundle `config.json`.
#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct BundleConfig {
    pub format: String,
    #[serde(default, alias = "model")]
    pub model_name: Option<String>,
    #[serde(default = "default_fmt_ver")]
    pub format_version: u32,
    pub trunk: TrunkConfig,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gemma4: Option<Gemma4TextConfig>,
    #[serde(rename = "loop", default)]
    pub loop_cfg: Option<LoopConfig>,
    #[serde(default)]
    pub active_heads: Vec<String>,
    #[serde(default)]
    pub default_temps: DefaultTemps,
    #[serde(default)]
    pub score_trim_tilt: Option<f64>,
    #[serde(default)]
    pub noul_room_neg_gate: Option<bool>,
    pub weights: WeightsConfig,
    #[serde(default)]
    pub ns_enc: Option<NsEncMeta>,
    #[serde(default)]
    pub uns: Option<UnsMeta>,
    #[serde(default)]
    pub rh: Option<RhMeta>,
    #[serde(default)]
    pub tokenizers: TokenizersConfig,
    #[serde(default)]
    pub profiles: ProfilesConfig,
}

fn default_fmt_ver() -> u32 { 1 }

impl BundleConfig {
    pub fn is_gemma4(&self) -> bool {
        self.gemma4.is_some()
    }

    pub fn has_active_head(&self, name: &str) -> bool {
        self.active_heads.iter().any(|h| h == name)
    }

    pub fn validate(&self) -> Result<()> {
        if let Some(ref g4) = self.gemma4 {
            if self.loop_cfg.is_some() {
                bail!("gemma4 config cannot be combined with loop_cfg (unsupported combination)");
            }
            g4.validate()?;
            if self.trunk.hidden_size != g4.hidden_size
                || self.trunk.vocab_size != g4.vocab_size
                || self.trunk.max_seq != g4.max_seq
            {
                bail!(
                    "gemma4 config mismatch with trunk summary: trunk=({}, {}, {}) vs gemma4=({}, {}, {})",
                    self.trunk.vocab_size,
                    self.trunk.hidden_size,
                    self.trunk.max_seq,
                    g4.vocab_size,
                    g4.hidden_size,
                    g4.max_seq
                );
            }
        } else {
            self.trunk.validate()?;
        }
        if let Some(ref lc) = self.loop_cfg {
            lc.validate(self.trunk.n_layers)?;
        }
        self.default_temps.validate()?;
        if let Some(tilt) = self.score_trim_tilt {
            if !tilt.is_finite() {
                bail!("config.score_trim_tilt must be finite, got {tilt}");
            }
        }
        if let Some(ns) = &self.ns_enc {
            if ns.max_len == 0 {
                bail!("ns_enc.max_len must be > 0");
            }
            if ns.num_labels == 0 {
                bail!("ns_enc.num_labels must be > 0");
            }
        }
        if let Some(uns) = &self.uns {
            if let Some(t) = uns.temp {
                if !t.is_finite() || t <= 0.0 {
                    bail!("uns.temp must be finite > 0, got {t}");
                }
            }
        }
        Ok(())
    }
}

#[derive(Clone, Debug)]
struct TensorMeta {
    dtype: StDtype,
    shape: Vec<usize>,
    start: usize,
    end: usize,
}

/// Memory-mapped safetensors archive with an O(1) pre-indexed tensor offset map
/// and checked BF16/F16/F32/F64 decoding.
pub struct MmapArchive {
    path: PathBuf,
    mmap: Mmap,
    index: HashMap<String, TensorMeta>,
}

impl MmapArchive {
    pub fn open(path: &Path) -> Result<Self> {
        let f = File::open(path).with_context(|| format!("open safetensors {}", path.display()))?;
        // Safety: archive files in a bundle are immutable during inference.
        let mmap = unsafe { Mmap::map(&f) }
            .with_context(|| format!("mmap safetensors {}", path.display()))?;
        let st = SafeTensors::deserialize(&mmap)
            .with_context(|| format!("parse safetensors header {}", path.display()))?;
        let base_ptr = mmap.as_ptr() as usize;
        let mmap_len = mmap.len();
        let mut index = HashMap::with_capacity(st.len());
        for (name, view) in st.tensors() {
            let data = view.data();
            let ptr = data.as_ptr() as usize;
            let start = ptr
                .checked_sub(base_ptr)
                .ok_or_else(|| anyhow::anyhow!("tensor {name} pointer precedes mmap base"))?;
            let end = start
                .checked_add(data.len())
                .ok_or_else(|| anyhow::anyhow!("tensor {name} byte range overflows"))?;
            if end > mmap_len {
                bail!("tensor {name} byte range [{start}..{end}] exceeds mmap len {mmap_len}");
            }
            index.insert(
                name,
                TensorMeta { dtype: view.dtype(), shape: view.shape().to_vec(), start, end },
            );
        }
        Ok(Self { path: path.to_path_buf(), mmap, index })
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn names(&self) -> BTreeSet<String> {
        self.index.keys().cloned().collect()
    }

    pub fn contains(&self, name: &str) -> bool {
        self.index.contains_key(name)
    }

    fn meta(&self, name: &str) -> Result<&TensorMeta> {
        self.index
            .get(name)
            .with_context(|| format!("missing tensor {name} in {}", self.path.display()))
    }

    pub fn shape(&self, name: &str) -> Result<Vec<usize>> {
        Ok(self.meta(name)?.shape.clone())
    }

    /// Zero-copy view of a tensor's `(dtype, shape, raw_bytes)` straight from the memory map.
    pub fn raw_tensor(&self, name: &str) -> Result<(StDtype, &[usize], &[u8])> {
        let m = self.meta(name)?;
        let raw = self
            .mmap
            .get(m.start..m.end)
            .with_context(|| format!("tensor {name} slice out of bounds"))?;
        Ok((m.dtype, m.shape.as_slice(), raw))
    }

    /// Return safetensors `__metadata__` key-value pairs (empty map if absent).
    pub fn metadata(&self) -> Result<BTreeMap<String, String>> {
        let (_, meta_hdr) = SafeTensors::read_metadata(&self.mmap)
            .with_context(|| format!("read safetensors metadata {}", self.path.display()))?;
        Ok(meta_hdr
            .metadata()
            .as_ref()
            .map(|m| m.iter().map(|(k, v)| (k.clone(), v.clone())).collect())
            .unwrap_or_default())
    }

    /// Read a tensor whole as `f32` (supports `F32`, `BF16`, `F16`, `F64`), validating expected shape if given.
    pub fn read_f32(&self, name: &str, expect_shape: Option<&[usize]>) -> Result<(Vec<usize>, Vec<f32>)> {
        let m = self.meta(name)?;
        if let Some(want) = expect_shape {
            if m.shape.as_slice() != want {
                bail!(
                    "tensor {name} in {} has shape {:?}, expected {want:?}",
                    self.path.display(),
                    m.shape
                );
            }
        }
        let raw = self
            .mmap
            .get(m.start..m.end)
            .with_context(|| format!("tensor {name} slice out of bounds"))?;
        let data = decode_slice_f32(m.dtype, raw, name)?;
        Ok((m.shape.clone(), data))
    }

    /// Read a 1-element scalar tensor as `f32`.
    pub fn read_scalar_f32(&self, name: &str) -> Result<f32> {
        let (shape, data) = self.read_f32(name, None)?;
        if data.len() != 1 {
            bail!("tensor {name} expected 1 scalar element, got shape {shape:?}");
        }
        Ok(data[0])
    }

    /// Read a boolean switch tensor (`>= 0.5`), returning `false` when absent.
    pub fn read_flag(&self, name: &str) -> Result<bool> {
        if !self.contains(name) {
            return Ok(false);
        }
        Ok(self.read_scalar_f32(name)? >= 0.5)
    }

    /// Gather specific rows from a 2D `[V, D]` embedding matrix directly from the memory map
    /// in O(T * D) with checked arithmetic and zero header reparsing.
    pub fn gather_rows_f32(&self, name: &str, ids: &[u32]) -> Result<(usize, Vec<f32>)> {
        let m = self.meta(name)?;
        let (rows, cols) = match m.shape.as_slice() {
            [r, c] => (*r, *c),
            other => bail!("gather_rows_f32: {name} must be 2D, got {other:?}"),
        };
        let elem_bytes = dtype_bytes(m.dtype, name)?;
        let row_bytes = cols
            .checked_mul(elem_bytes)
            .ok_or_else(|| anyhow::anyhow!("gather_rows_f32: row byte size overflow for {name}"))?;
        let raw = self
            .mmap
            .get(m.start..m.end)
            .with_context(|| format!("gather_rows_f32: tensor {name} slice out of bounds"))?;
        let cap = ids
            .len()
            .checked_mul(cols)
            .ok_or_else(|| anyhow::anyhow!("gather_rows_f32: output capacity overflow for {name}"))?;
        let mut out = Vec::with_capacity(cap);
        for &id in ids {
            let r = id as usize;
            if r >= rows {
                bail!("gather_rows_f32: id {r} out of range for {name} [{rows}, {cols}]");
            }
            let start = r
                .checked_mul(row_bytes)
                .ok_or_else(|| anyhow::anyhow!("gather_rows_f32: row offset overflow for {name}"))?;
            let end = start
                .checked_add(row_bytes)
                .ok_or_else(|| anyhow::anyhow!("gather_rows_f32: row end overflow for {name}"))?;
            let slice = raw
                .get(start..end)
                .ok_or_else(|| anyhow::anyhow!("gather_rows_f32: row {r} out of bounds in {name}"))?;
            decode_into_f32(m.dtype, slice, name, &mut out)?;
        }
        Ok((cols, out))
    }

    /// Gather specific scalar elements from a 1D `[V]` vector (e.g. IDF tables) directly from mmap.
    pub fn gather_1d_f32(&self, name: &str, ids: &[u32]) -> Result<Vec<f32>> {
        let m = self.meta(name)?;
        let n = match m.shape.as_slice() {
            [n] => *n,
            other => bail!("gather_1d_f32: {name} must be 1D, got {other:?}"),
        };
        let elem_bytes = dtype_bytes(m.dtype, name)?;
        let raw = self
            .mmap
            .get(m.start..m.end)
            .with_context(|| format!("gather_1d_f32: tensor {name} slice out of bounds"))?;
        let mut out = Vec::with_capacity(ids.len());
        for &id in ids {
            let idx = id as usize;
            if idx >= n {
                bail!("gather_1d_f32: id {idx} out of range for {name} [{n}]");
            }
            let start = idx
                .checked_mul(elem_bytes)
                .ok_or_else(|| anyhow::anyhow!("gather_1d_f32: offset overflow for {name}"))?;
            let end = start
                .checked_add(elem_bytes)
                .ok_or_else(|| anyhow::anyhow!("gather_1d_f32: end overflow for {name}"))?;
            let slice = raw
                .get(start..end)
                .ok_or_else(|| anyhow::anyhow!("gather_1d_f32: index {idx} out of bounds in {name}"))?;
            decode_into_f32(m.dtype, slice, name, &mut out)?;
        }
        Ok(out)
    }
}

fn dtype_bytes(dt: StDtype, name: &str) -> Result<usize> {
    match dt {
        StDtype::F32 => Ok(4),
        StDtype::BF16 | StDtype::F16 => Ok(2),
        StDtype::F64 => Ok(8),
        other => bail!("unsupported safetensors dtype {other:?} for {name}"),
    }
}

fn decode_slice_f32(dt: StDtype, bytes: &[u8], name: &str) -> Result<Vec<f32>> {
    let eb = dtype_bytes(dt, name)?;
    if bytes.len() % eb != 0 {
        bail!("corrupt byte length {} for {name} ({dt:?})", bytes.len());
    }
    let mut out = Vec::with_capacity(bytes.len() / eb);
    decode_into_f32(dt, bytes, name, &mut out)?;
    Ok(out)
}

fn decode_into_f32(dt: StDtype, bytes: &[u8], name: &str, out: &mut Vec<f32>) -> Result<()> {
    match dt {
        StDtype::F32 => {
            for ch in bytes.chunks_exact(4) {
                out.push(f32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]));
            }
        }
        StDtype::BF16 => {
            for ch in bytes.chunks_exact(2) {
                out.push(bf16::from_le_bytes([ch[0], ch[1]]).to_f32());
            }
        }
        StDtype::F16 => {
            for ch in bytes.chunks_exact(2) {
                out.push(f16::from_le_bytes([ch[0], ch[1]]).to_f32());
            }
        }
        StDtype::F64 => {
            for ch in bytes.chunks_exact(8) {
                out.push(f64::from_le_bytes([
                    ch[0], ch[1], ch[2], ch[3], ch[4], ch[5], ch[6], ch[7],
                ]) as f32);
            }
        }
        other => bail!("unsupported safetensors dtype {other:?} for {name}"),
    }
    Ok(())
}

/// Resolve a relative path from `config.json`, refusing empty strings, absolute paths,
/// `..` segments, and symlink escapes outside `root`.
pub fn resolve_rel_path(root: &Path, rel: &str, label: &str) -> Result<PathBuf> {
    if rel.trim().is_empty() {
        bail!("{label}: path must not be empty");
    }
    let p = Path::new(rel);
    if p.is_absolute() {
        bail!("{label}: path {rel:?} must be relative to bundle root");
    }
    let mut saw_normal = false;
    for comp in p.components() {
        match comp {
            Component::ParentDir | Component::RootDir | Component::Prefix(_) => {
                bail!("{label}: path {rel:?} escapes bundle root");
            }
            Component::Normal(_) => saw_normal = true,
            Component::CurDir => {}
        }
    }
    if !saw_normal {
        bail!("{label}: path {rel:?} must name a file or subdirectory inside bundle root");
    }
    let joined = root.join(p);
    let canon_root = std::fs::canonicalize(root)
        .with_context(|| format!("{label}: canonicalize bundle root {}", root.display()))?;
    if joined.exists() {
        let canon_target = std::fs::canonicalize(&joined)
            .with_context(|| format!("{label}: canonicalize {}", joined.display()))?;
        if !canon_target.starts_with(&canon_root) {
            bail!("{label}: resolved path {} escapes bundle root {}", canon_target.display(), canon_root.display());
        }
        return Ok(canon_target);
    }
    Ok(joined)
}

fn load_tokenizer_from_dir(dir: &Path, label: &str) -> Result<Tokenizer> {
    let tok_json = dir.join("tokenizer.json");
    if !tok_json.is_file() {
        bail!("{label}: missing {}", tok_json.display());
    }
    Tokenizer::from_file(&tok_json)
        .map_err(|e| anyhow::anyhow!("{label}: failed to load {}: {e}", tok_json.display()))
}

fn resolve_pad_token_id(tok: &Tokenizer, dir: &Path) -> u32 {
    if let Some(p) = tok.get_padding() {
        return p.pad_id;
    }
    let tc_path = dir.join("tokenizer_config.json");
    if let Ok(txt) = std::fs::read_to_string(&tc_path) {
        if let Ok(v) = serde_json::from_str::<serde_json::Value>(&txt) {
            if let Some(pad_tok) = v.get("pad_token").and_then(|x| x.as_str()) {
                if let Some(id) = tok.token_to_id(pad_tok) {
                    return id;
                }
            }
        }
    }
    0
}

/// Complete zero-pickle Nano v2 safetensors bundle.
pub struct NanoBundle {
    pub root: PathBuf,
    pub config: BundleConfig,
    pub model: MmapArchive,
    pub ns_enc: Option<MmapArchive>,
    pub ns_config: Option<super::deberta::DebertaConfig>,
    pub trunk_tok: Tokenizer,
    pub trunk_pad_id: u32,
    pub ns_tok: Option<Tokenizer>,
    pub ns_organ_loaded: bool,
    pub route_profile: Option<serde_json::Value>,
    pub triggers: Option<serde_json::Value>,
}

impl NanoBundle {
    /// Open and strictly validate a Nano v2 safetensors bundle directory (loading `ns_enc` when configured).
    pub fn open(root: impl AsRef<Path>) -> Result<Self> {
        Self::open_with_options(root, true)
    }

    /// Open a Nano v2 safetensors bundle directory; when `load_ns_organ` is `false`,
    /// skips mmapping `ns_enc.safetensors`, parsing `ns_enc` config, and loading `ns_tok`.
    pub fn open_with_options(root: impl AsRef<Path>, load_ns_organ: bool) -> Result<Self> {
        let root = root.as_ref().to_path_buf();
        let cfg_path = root.join("config.json");
        if !cfg_path.is_file() {
            bail!("missing bundle config: {}", cfg_path.display());
        }
        let cfg_text = std::fs::read_to_string(&cfg_path)
            .with_context(|| format!("read {}", cfg_path.display()))?;
        let raw_cfg: serde_json::Value = serde_json::from_str(&cfg_text)
            .with_context(|| format!("parse raw json {}", cfg_path.display()))?;
        let mut config: BundleConfig = serde_json::from_value(raw_cfg.clone())
            .with_context(|| format!("parse {}", cfg_path.display()))?;
        if let (Some(g4), Some(obj)) = (config.gemma4.as_mut(), raw_cfg.as_object()) {
            if g4.upper_loop.is_none() {
                if let Some(v) = obj.get("upper_loop") {
                    g4.upper_loop = Some(serde_json::from_value(v.clone()).context("parse top-level upper_loop")?);
                }
            }
            if g4.vision_config.is_none() {
                if let Some(v) = obj.get("vision_config") {
                    g4.vision_config = Some(serde_json::from_value(v.clone()).context("parse top-level vision_config")?);
                }
            }
            if g4.audio_config.is_none() {
                if let Some(v) = obj.get("audio_config") {
                    g4.audio_config = Some(serde_json::from_value(v.clone()).context("parse top-level audio_config")?);
                }
            }
            let merge_u32 = |field: &mut u32, key: &str| {
                if let Some(val) = obj.get(key).and_then(|v| v.as_u64()) {
                    if let Ok(id) = u32::try_from(val) {
                        *field = id;
                    }
                }
            };
            merge_u32(&mut g4.pad_token_id, "pad_token_id");
            merge_u32(&mut g4.boi_token_id, "boi_token_id");
            merge_u32(&mut g4.image_token_id, "image_token_id");
            merge_u32(&mut g4.eoi_token_id, "eoi_token_id");
            merge_u32(&mut g4.boa_token_id, "boa_token_id");
            merge_u32(&mut g4.audio_token_id, "audio_token_id");
            merge_u32(&mut g4.eoa_token_id, "eoa_token_id");
        }

        let model_path = resolve_rel_path(&root, &config.weights.model, "weights.model")?;
        let model = MmapArchive::open(&model_path)?;
        if let Some(ref mut g4) = config.gemma4 {
            let archive_has_g_res = model.contains("upper_loop.g_res")
                || model.contains("upper_loop.g_res.weight");
            if let Some(ref mut ul) = g4.upper_loop {
                if ul.has_g_res && !archive_has_g_res {
                    bail!("gemma4.upper_loop sets has_g_res=true but upper_loop.g_res weight is absent");
                }
                ul.has_g_res = archive_has_g_res;
            }
        }
        config.validate()?;
        // Validate core trunk embedding & final norm shapes immediately
        let emb_key = if config.is_gemma4() {
            "model.language_model.embed_tokens.weight"
        } else {
            "embed.weight"
        };
        let emb_shape = model.shape(emb_key)?;
        let want_emb = [config.trunk.vocab_size, config.trunk.hidden_size];
        if emb_shape.as_slice() != want_emb {
            bail!("embed.weight shape {emb_shape:?} != expected {want_emb:?}");
        }
        let fn_key = if config.is_gemma4() {
            "model.language_model.norm.weight"
        } else {
            "final_norm.weight"
        };
        let fn_shape = model.shape(fn_key)?;
        if fn_shape.as_slice() != [config.trunk.hidden_size] {
            bail!("{fn_key} shape {fn_shape:?} != [{}]", config.trunk.hidden_size);
        }

        // Load trunk tokenizer (config path or fallback directories)
        let trunk_tok_dir = if let Some(rel) = &config.tokenizers.trunk {
            resolve_rel_path(&root, rel, "tokenizers.trunk")?
        } else if root.join("tokenizers/trunk/tokenizer.json").is_file() {
            root.join("tokenizers/trunk")
        } else {
            root.join("gemma-4-tok")
        };
        let mut trunk_tok = load_tokenizer_from_dir(&trunk_tok_dir, "trunk tokenizer")?;
        let _ = trunk_tok.with_truncation(None);
        let trunk_pad_id = resolve_pad_token_id(&trunk_tok, &trunk_tok_dir);

        // Optional DeBERTa NLI encoder archive, config, and pre-configured tokenizer
        let (ns_enc, ns_config, ns_tok) = if load_ns_organ {
            if let Some(ns_meta) = &config.ns_enc {
                let ns_w_rel = config
                    .weights
                    .ns_enc
                    .as_deref()
                    .context("config.json carries ns_enc but weights.ns_enc is missing")?;
                let ns_w_path = resolve_rel_path(&root, ns_w_rel, "weights.ns_enc")?;
                let ns_archive = MmapArchive::open(&ns_w_path)?;

                let ns_cfg_path = resolve_rel_path(&root, &ns_meta.config_path, "ns_enc.config_path")?;
                let ns_cfg_text = std::fs::read_to_string(&ns_cfg_path)
                    .with_context(|| format!("read {}", ns_cfg_path.display()))?;
                let mut ns_cfg: super::deberta::DebertaConfig = serde_json::from_str(&ns_cfg_text)
                    .with_context(|| format!("parse {}", ns_cfg_path.display()))?;
                ns_cfg.num_labels = ns_meta.num_labels;
                ns_cfg.validate()?;

                let ns_tok_dir = if let Some(rel) = &config.tokenizers.ns_enc {
                    resolve_rel_path(&root, rel, "tokenizers.ns_enc")?
                } else if root.join("tokenizers/ns_enc/tokenizer.json").is_file() {
                    root.join("tokenizers/ns_enc")
                } else {
                    root.join("ns-enc-tok")
                };
                let mut ns_t = load_tokenizer_from_dir(&ns_tok_dir, "ns_enc tokenizer")?;
                // Configure longest-first truncation ONCE at bundle open (never clone 128K vocab per call)
                ns_t.with_truncation(Some(TruncationParams {
                    max_length: ns_meta.max_len,
                    strategy: TruncationStrategy::LongestFirst,
                    stride: 0,
                    direction: TruncationDirection::Right,
                }))
                .map_err(|e| anyhow::anyhow!("ns_enc tokenizer truncation config failed: {e}"))?;
                (Some(ns_archive), Some(ns_cfg), Some(ns_t))
            } else {
                (None, None, None)
            }
        } else {
            (None, None, None)
        };

        // Optional declarative profiles
        let route_profile = if let Some(rel) = &config.profiles.route_profile {
            let p = resolve_rel_path(&root, rel, "profiles.route_profile")?;
            let txt = std::fs::read_to_string(&p).with_context(|| format!("read {}", p.display()))?;
            Some(serde_json::from_str(&txt).with_context(|| format!("parse {}", p.display()))?)
        } else if root.join("route_profile.json").is_file() {
            let txt = std::fs::read_to_string(root.join("route_profile.json"))?;
            Some(serde_json::from_str(&txt)?)
        } else {
            None
        };

        let triggers = if let Some(rel) = &config.profiles.triggers {
            let p = resolve_rel_path(&root, rel, "profiles.triggers")?;
            let txt = std::fs::read_to_string(&p).with_context(|| format!("read {}", p.display()))?;
            Some(serde_json::from_str(&txt).with_context(|| format!("parse {}", p.display()))?)
        } else if root.join("triggers.json").is_file() {
            let txt = std::fs::read_to_string(root.join("triggers.json"))?;
            Some(serde_json::from_str(&txt)?)
        } else {
            None
        };

        let ns_organ_loaded = ns_enc.is_some();
        Ok(Self {
            root,
            config,
            model,
            ns_enc,
            ns_config,
            trunk_tok,
            trunk_pad_id,
            ns_tok,
            ns_organ_loaded,
            route_profile,
            triggers,
        })
    }

    /// Encode text with the trunk tokenizer without special tokens (`add_special_tokens=False`)
    /// and WITHOUT truncating to `max_seq` or inserting `[trunk_pad_id]` for empty input.
    pub fn encode_trunk_ids_raw_with_offsets(
        &self,
        text: &str,
    ) -> Result<(Vec<u32>, Vec<(usize, usize)>)> {
        let enc = self
            .trunk_tok
            .encode(text, false)
            .map_err(|e| anyhow::anyhow!("trunk tokenizer encode failed: {e}"))?;
        Ok((enc.get_ids().to_vec(), enc.get_offsets().to_vec()))
    }

    /// Encode text with the trunk tokenizer without special tokens (`add_special_tokens=False`)
    /// and WITHOUT truncating to `max_seq`, returning `(ids, byte_offsets)` where each offset is
    /// `(start_byte, end_byte)` in UTF-8 bytes of `text`. Falls back to `([trunk_pad_id], [(0, 0)])`
    /// when empty.
    pub fn encode_trunk_ids_with_offsets_untruncated(
        &self,
        text: &str,
    ) -> Result<(Vec<u32>, Vec<(usize, usize)>)> {
        let (mut ids, mut offsets) = self.encode_trunk_ids_raw_with_offsets(text)?;
        if ids.is_empty() {
            ids.push(self.trunk_pad_id);
            offsets.push((0, 0));
        }
        Ok((ids, offsets))
    }

    /// Encode text with the trunk tokenizer without special tokens (`add_special_tokens=False`)
    /// and WITHOUT truncating to `max_seq`, falling back to `[trunk_pad_id]` when empty.
    pub fn encode_trunk_ids_untruncated(&self, text: &str) -> Result<Vec<u32>> {
        Ok(self.encode_trunk_ids_with_offsets_untruncated(text)?.0)
    }

    /// Encode text with the trunk tokenizer without special tokens (`add_special_tokens=False`),
    /// truncated to `max_seq`, falling back to `[trunk_pad_id]` when empty.
    pub fn encode_trunk_ids(&self, text: &str) -> Result<Vec<u32>> {
        let mut ids = self.encode_trunk_ids_untruncated(text)?;
        if ids.len() > self.config.trunk.max_seq {
            ids.truncate(self.config.trunk.max_seq);
        }
        Ok(ids)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_gemma4_cfg() -> Gemma4TextConfig {
        Gemma4TextConfig {
            vocab_size: 256,
            hidden_size: 16,
            num_hidden_layers: 35,
            num_attention_heads: 4,
            num_key_value_heads: 1,
            head_dim: 4,
            global_head_dim: 8,
            intermediate_size: 32,
            hidden_size_per_layer_input: 4,
            vocab_size_per_layer_input: 256,
            num_kv_shared_layers: 20,
            use_double_wide_mlp: true,
            sliding_window: 16,
            rms_norm_eps: 1e-6,
            final_logit_softcapping: Some(30.0),
            sliding_rope_theta: 10000.0,
            full_rope_theta: 1000000.0,
            full_partial_rotary_factor: 0.25,
            layer_types: (0..35)
                .map(|i| if (i + 1) % 5 == 0 { "full_attention".to_string() } else { "sliding_attention".to_string() })
                .collect(),
            max_seq: 128,
            bos_token_id: Some(2),
            prompt_style: Some("base".to_string()),
            upper_loop: None,
            vision_config: None,
            audio_config: None,
            pad_token_id: 0,
            boi_token_id: 255_999,
            image_token_id: 258_880,
            eoi_token_id: 258_882,
            boa_token_id: 256_000,
            audio_token_id: 258_881,
            eoa_token_id: 258_883,
        }
    }

    #[test]
    fn gemma4_upper_loop_validation_fail_closed() {
        let mut g4 = sample_gemma4_cfg();
        g4.upper_loop = Some(Gemma4UpperLoopConfig {
            start_layer: 15,
            end_layer: 35,
            default_passes: 1,
            max_passes: 4,
            damping_alpha: 0.25,
            has_g_res: false,
        });
        g4.validate().expect("valid default upper_loop passes");

        // Fail closed if damping_alpha == 0.0 without trained g_res when max_passes > 1
        g4.upper_loop.as_mut().unwrap().damping_alpha = 0.0;
        let err = g4.validate().unwrap_err().to_string();
        assert!(err.contains("upper_loop.g_res"), "unexpected error: {err}");

        // Allowed if g_res exists
        g4.upper_loop.as_mut().unwrap().has_g_res = true;
        g4.validate().expect("valid with g_res");

        // Allowed if max_passes == 1 even when damping_alpha == 0.0
        g4.upper_loop.as_mut().unwrap().has_g_res = false;
        g4.upper_loop.as_mut().unwrap().max_passes = 1;
        g4.validate().expect("valid when max_passes=1");

        // Bad layer bounds
        g4.upper_loop.as_mut().unwrap().end_layer = 36;
        assert!(g4.validate().is_err());

        // start_layer < first_kv_shared_layer_idx when max_passes > 1 must fail closed
        g4.upper_loop = Some(Gemma4UpperLoopConfig {
            start_layer: 14,
            end_layer: 35,
            default_passes: 1,
            max_passes: 2,
            damping_alpha: 0.25,
            has_g_res: false,
        });
        assert!(g4.validate().is_err());
    }

    #[test]
    fn gemma4_backwards_compatible_json_without_multimodal_or_loop() {
        let json = serde_json::json!({
            "vocab_size": 256,
            "hidden_size": 16,
            "num_hidden_layers": 35,
            "num_attention_heads": 4,
            "num_key_value_heads": 1,
            "head_dim": 4,
            "global_head_dim": 8,
            "intermediate_size": 32,
            "hidden_size_per_layer_input": 4,
            "vocab_size_per_layer_input": 256,
            "num_kv_shared_layers": 20,
            "sliding_window": 16,
            "layer_types": vec!["sliding_attention", "sliding_attention", "sliding_attention", "sliding_attention", "full_attention"]
                .into_iter().cycle().take(35).collect::<Vec<_>>()
        });
        let cfg: Gemma4TextConfig = serde_json::from_value(json).expect("deserializes text-only json");
        assert!(cfg.upper_loop.is_none());
        assert!(cfg.vision_config.is_none());
        assert!(cfg.audio_config.is_none());
        assert_eq!(cfg.image_token_id, 258_880);
        assert_eq!(cfg.audio_token_id, 258_881);
        cfg.validate().unwrap();
    }
}
