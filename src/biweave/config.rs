// SPDX-License-Identifier: Apache-2.0
//! Architecture presets and training hyperparameters for Biweave v0.2.0 connectors.

use anyhow::{bail, ensure, Result};
use serde::{Deserialize, Serialize};

/// Modality trunk feeding a Biweave connector.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BiweaveModality {
    /// Qwen4-35B-A3B 27-layer ViT after 2x2 spatial merge (`1152 * 4 = 4608`).
    Vision,
    /// Qwen3-ASR-1.7B 24-layer AuT audio trunk (`1024`).
    Audio,
}

impl BiweaveModality {
    /// Default frozen trunk output dimension.
    pub const fn default_in_dim(self) -> usize {
        match self {
            Self::Vision => 4608,
            Self::Audio => 1024,
        }
    }

    /// Safetensors tensor key prefix loaded by Annul.
    pub const fn tensor_prefix(self) -> &'static str {
        match self {
            Self::Vision => "vision_proj",
            Self::Audio => "audio_proj",
        }
    }

    /// Safetensors `__metadata__.biweave_format` tag.
    pub const fn format_tag(self) -> &'static str {
        match self {
            Self::Vision => "vision_proj_v1",
            Self::Audio => "audio_proj_v1",
        }
    }

    /// Parse CLI modality string (`vision` | `audio`).
    pub fn parse(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "vision" | "vis" | "image" => Ok(Self::Vision),
            "audio" | "aud" | "hearing" => Ok(Self::Audio),
            other => bail!("biweave: unknown modality `{other}` (expected `vision` or `audio`)"),
        }
    }
}

/// Output RMSNorm calibration mode matching `BiweaveAdapterNormMode` in Annul.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum NormMode {
    /// Weightless per-token RMSNorm (`RMS = 1.0`, `norm.gamma` omitted from safetensors).
    WeightlessRmsNorm,
    /// Per-token RMSNorm scaled by learned `norm.gamma` initialized to target embedding RMS.
    LearnedGammaRmsNorm,
}

impl NormMode {
    pub const fn metadata_str(self) -> &'static str {
        match self {
            Self::WeightlessRmsNorm => "weightless_rms_norm",
            Self::LearnedGammaRmsNorm => "learned_gamma_rms_norm",
        }
    }
}

/// Target language model connector geometry and RMS calibration.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TargetSpec {
    /// Stable target identifier stored in safetensors metadata.
    pub name: String,
    /// Modality trunk feeding the connector.
    pub modality: BiweaveModality,
    /// Frozen trunk feature dimension (`4608` vision, `1024` audio, or custom).
    pub in_dim: usize,
    /// Target language model hidden dimension `H`.
    pub out_dim: usize,
    /// Output normalization mode.
    pub norm_mode: NormMode,
    /// Epsilon inside per-token RMSNorm (`1e-5` across all Annul targets).
    pub norm_eps: f32,
    /// Initial value for `norm.gamma` when `norm_mode == LearnedGammaRmsNorm`.
    pub gamma_init: f32,
    /// Optional backbone repository identifier recorded in safetensors metadata.
    pub backbone: Option<String>,
}

impl TargetSpec {
    /// Dory 2.0 4B (`H = 3072`, calibrated RMS `0.020`).
    pub fn dory2(modality: BiweaveModality) -> Self {
        Self {
            name: "dory2".to_string(),
            modality,
            in_dim: modality.default_in_dim(),
            out_dim: 3072,
            norm_mode: NormMode::LearnedGammaRmsNorm,
            norm_eps: 1e-5,
            gamma_init: 0.020,
            backbone: None,
        }
    }

    /// Muse Glimmer 1.5 30B (`H = 6656`, weightless RMSNorm `RMS = 1.0`).
    pub fn muse_glimmer_15(modality: BiweaveModality) -> Self {
        Self {
            name: "muse_glimmer_1.5".to_string(),
            modality,
            in_dim: modality.default_in_dim(),
            out_dim: 6656,
            norm_mode: NormMode::WeightlessRmsNorm,
            norm_eps: 1e-5,
            gamma_init: 1.0,
            backbone: None,
        }
    }

    /// gpt-oss-120b (`H = 2880`, calibrated RMS `0.080`).
    pub fn gpt_oss_120b(modality: BiweaveModality) -> Self {
        Self {
            name: "gpt_oss_120b".to_string(),
            modality,
            in_dim: modality.default_in_dim(),
            out_dim: 2880,
            norm_mode: NormMode::LearnedGammaRmsNorm,
            norm_eps: 1e-5,
            gamma_init: 0.080,
            backbone: None,
        }
    }

    /// Mistral 5 Nano 95B (`H = 3072`, calibrated RMS `0.040`).
    pub fn mistral_nano(modality: BiweaveModality) -> Self {
        Self {
            name: "mistral_nano".to_string(),
            modality,
            in_dim: modality.default_in_dim(),
            out_dim: 3072,
            norm_mode: NormMode::LearnedGammaRmsNorm,
            norm_eps: 1e-5,
            gamma_init: 0.040,
            backbone: None,
        }
    }

    /// Build a target preset by canonical name (`dory2`, `muse`, `gpt-oss-120b`, `mistral-nano`).
    pub fn from_preset(preset: &str, modality: BiweaveModality) -> Result<Self> {
        match preset.trim().to_ascii_lowercase().as_str() {
            "dory2" => Ok(Self::dory2(modality)),
            "muse" | "muse_glimmer_1.5" | "muse-glimmer-1.5" => Ok(Self::muse_glimmer_15(modality)),
            "gpt-oss-120b" | "gpt_oss_120b" | "oss120b" => Ok(Self::gpt_oss_120b(modality)),
            "mistral-nano" | "mistral_nano" | "mistral5-nano" => Ok(Self::mistral_nano(modality)),
            other => bail!(
                "biweave: unknown target preset `{other}` (expected dory2, muse, gpt-oss-120b, mistral-nano)"
            ),
        }
    }

    /// Validate geometry and numerical parameters.
    pub fn validate(&self) -> Result<()> {
        ensure!(!self.name.trim().is_empty(), "biweave: target name must be non-empty");
        ensure!(self.in_dim > 0, "biweave: in_dim must be > 0");
        ensure!(self.out_dim > 0, "biweave: out_dim must be > 0");
        ensure!(
            self.norm_eps.is_finite() && self.norm_eps > 0.0,
            "biweave: norm_eps must be finite and > 0"
        );
        ensure!(
            self.gamma_init.is_finite() && self.gamma_init > 0.0,
            "biweave: gamma_init must be finite and > 0"
        );
        Ok(())
    }
}

/// Objective function for connector feature alignment.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum LossKind {
    /// Mean squared error over projected hidden vectors.
    Mse,
    /// `1 - cos_sim(pred, target)` averaged over tokens.
    Cosine,
    /// Combined `(1 - cos_sim) + mse_weight * mse` (aligns both direction and RMS scale).
    CosineMse { mse_weight: f32 },
}

impl Default for LossKind {
    fn default() -> Self {
        Self::CosineMse { mse_weight: 1.0 }
    }
}

/// Training hyperparameters for a pure-Rust Biweave connector run.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TrainConfig {
    pub target: TargetSpec,
    pub steps: usize,
    pub batch_size: usize,
    pub lr: f32,
    pub min_lr: f32,
    pub warmup_steps: usize,
    pub beta1: f32,
    pub beta2: f32,
    pub adam_eps: f32,
    pub weight_decay: f32,
    pub grad_clip: f32,
    pub seed: u64,
    pub eval_every: usize,
    pub loss: LossKind,
    /// Export `fc1.weight` and `fc2.weight` in BF16 (biases and `norm.gamma` stay F32).
    pub export_bf16: bool,
    /// Stage label recorded in safetensors metadata.
    pub stage: String,
    /// Weight license tag recorded in safetensors metadata (`openmdw-1.1` by default).
    pub license: String,
}

impl TrainConfig {
    pub fn default_for(target: TargetSpec) -> Self {
        Self {
            target,
            steps: 1000,
            batch_size: 32,
            lr: 3e-4,
            min_lr: 3e-5,
            warmup_steps: 50,
            beta1: 0.9,
            beta2: 0.999,
            adam_eps: 1e-8,
            weight_decay: 0.01,
            grad_clip: 1.0,
            seed: 20270101,
            eval_every: 100,
            loss: LossKind::default(),
            export_bf16: true,
            stage: "stage1a_feature_align".to_string(),
            license: "openmdw-1.1".to_string(),
        }
    }

    pub fn validate(&self) -> Result<()> {
        self.target.validate()?;
        ensure!(self.steps > 0, "biweave: steps must be > 0");
        ensure!(self.batch_size > 0, "biweave: batch_size must be > 0");
        ensure!(self.lr.is_finite() && self.lr > 0.0, "biweave: lr must be > 0");
        ensure!(
            self.min_lr.is_finite() && self.min_lr >= 0.0 && self.min_lr <= self.lr,
            "biweave: min_lr must be in [0, lr]"
        );
        ensure!(self.beta1 > 0.0 && self.beta1 < 1.0, "biweave: beta1 must be in (0, 1)");
        ensure!(self.beta2 > 0.0 && self.beta2 < 1.0, "biweave: beta2 must be in (0, 1)");
        ensure!(self.adam_eps > 0.0 && self.adam_eps.is_finite(), "biweave: adam_eps must be > 0");
        ensure!(self.weight_decay >= 0.0 && self.weight_decay.is_finite(), "biweave: weight_decay >= 0");
        ensure!(self.grad_clip >= 0.0 && self.grad_clip.is_finite(), "biweave: grad_clip >= 0");
        if let LossKind::CosineMse { mse_weight } = self.loss {
            ensure!(mse_weight.is_finite() && mse_weight >= 0.0, "biweave: mse_weight >= 0");
        }
        Ok(())
    }

    /// Linear warmup followed by cosine decay learning rate schedule.
    pub fn lr_at_step(&self, step: usize) -> f32 {
        if self.warmup_steps > 0 && step < self.warmup_steps {
            return self.lr * ((step + 1) as f32 / self.warmup_steps as f32);
        }
        let decay_steps = self.steps.saturating_sub(self.warmup_steps).max(1);
        let prog = (step.saturating_sub(self.warmup_steps) as f32 / decay_steps as f32).clamp(0.0, 1.0);
        let cos = 0.5 * (1.0 + (std::f32::consts::PI * prog).cos());
        self.min_lr + (self.lr - self.min_lr) * cos
    }
}
