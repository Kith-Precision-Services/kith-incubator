//! GPT-OSS model configuration and YaRN RoPE tables matching Annul's `rope_yarn_corr_dims`.

use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct GptOssConfig {
    pub arch: String,
    pub hidden: usize,
    /// MoE expert intermediate width `I` (`exp_gate`/`exp_up`: `[E, I, H]`, `exp_down`: `[E, H, I]`).
    /// Defaults to `hidden` when omitted or zero for backward compatibility.
    #[serde(default)]
    pub moe_intermediate_size: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    pub n_experts: usize,
    pub top_k: usize,
    pub n_layers: usize,
    pub swa_window: usize,
    pub vocab: usize,
    pub rms_eps: f64,
    pub rope_base: f64,
    pub yarn_factor: f64,
    pub yarn_orig_ctx: usize,
    pub yarn_beta_fast: f64,
    pub yarn_beta_slow: f64,
    pub gate_max: f64,
    pub up_lim: f64,
    pub swiglu_alpha: f64,
}

impl GptOssConfig {
    /// `gpt-oss-120b`: 36 layers alternating sliding-128 / full, H=2880, 64/8 heads (hd=64), 128 top-4 MXFP4 experts.
    pub fn gpt_oss_120b() -> Self {
        GptOssConfig {
            arch: "gpt-oss".to_string(),
            hidden: 2880,
            moe_intermediate_size: 2880,
            n_heads: 64,
            n_kv_heads: 8,
            head_dim: 64,
            n_experts: 128,
            top_k: 4,
            n_layers: 36,
            swa_window: 128,
            vocab: 201_088,
            rms_eps: 1e-5,
            rope_base: 150_000.0,
            yarn_factor: 32.0,
            yarn_orig_ctx: 4096,
            yarn_beta_fast: 32.0,
            yarn_beta_slow: 1.0,
            gate_max: 7.0,
            up_lim: 7.0,
            swiglu_alpha: 1.702,
        }
    }

    /// `gpt-oss-20b`: 24 layers alternating sliding-128 / full, H=2880, 64/8 heads (hd=64), 32 top-4 MXFP4 experts (I=2880).
    pub fn gpt_oss_20b() -> Self {
        GptOssConfig {
            n_experts: 32,
            n_layers: 24,
            ..Self::gpt_oss_120b()
        }
    }

    /// 12-layer depth-folded wide-expert GPT-OSS body (`12L, H=2880, 64/8 heads, hd=64, E=32, top_k=4, I=3328`).
    pub fn gpt_oss_12l_wide() -> Self {
        GptOssConfig {
            moe_intermediate_size: 3328,
            n_experts: 32,
            n_layers: 12,
            ..Self::gpt_oss_120b()
        }
    }

    /// Tiny synthetic config (`H=32` multiple of 32 for MXFP4 blocks) for fast CPU + Vulkan end-to-end tests.
    pub fn tiny() -> Self {
        GptOssConfig {
            arch: "gpt-oss".to_string(),
            hidden: 32,
            moe_intermediate_size: 32,
            n_heads: 4,
            n_kv_heads: 2,
            head_dim: 8,
            n_experts: 4,
            top_k: 2,
            n_layers: 6,
            swa_window: 4,
            vocab: 64,
            rms_eps: 1e-5,
            rope_base: 150_000.0,
            yarn_factor: 32.0,
            yarn_orig_ctx: 4096,
            yarn_beta_fast: 32.0,
            yarn_beta_slow: 1.0,
            gate_max: 7.0,
            up_lim: 7.0,
            swiglu_alpha: 1.702,
        }
    }

    /// Effective MoE expert intermediate width `I` (defaults to `hidden` when `moe_intermediate_size == 0`).
    pub fn moe_inter(&self) -> usize {
        if self.moe_intermediate_size == 0 {
            self.hidden
        } else {
            self.moe_intermediate_size
        }
    }

    pub fn is_swa(&self, il: usize) -> bool {
        il.is_multiple_of(2)
    }
}

/// Precompute `[t_len, head_dim]` packed `[cos (hd/2), sin (hd/2)]` YaRN RoPE table matching Annul's
/// `rope_yarn_corr_dims` (floored start, ceiled end, `mscale = 1 + 0.1 * ln(factor)`).
pub fn yarn_cos_sin(t_len: usize, cfg: &GptOssConfig) -> Vec<f64> {
    let hd = cfg.head_dim;
    let half = hd / 2;
    let base = cfg.rope_base;
    let factor = cfg.yarn_factor;
    let orig = cfg.yarn_orig_ctx as f64;
    let lo = ((hd as f64) * (orig / (cfg.yarn_beta_fast * 2.0 * std::f64::consts::PI)).ln() / (2.0 * base.ln()))
        .floor()
        .max(0.0);
    let hi = ((hd as f64) * (orig / (cfg.yarn_beta_slow * 2.0 * std::f64::consts::PI)).ln() / (2.0 * base.ln()))
        .ceil()
        .min((hd - 1) as f64);
    let conc = if factor > 1.0 { 0.1 * factor.ln() + 1.0 } else { 1.0 };

    let mut inv = vec![0.0f64; half];
    for j in 0..half {
        let base_inv = 1.0 / base.powf((2 * j) as f64 / hd as f64);
        let ramp = (((j as f64) - lo) / (hi - lo).max(1e-3)).clamp(0.0, 1.0);
        inv[j] = if factor > 1.0 {
            (base_inv / factor) * ramp + base_inv * (1.0 - ramp)
        } else {
            base_inv
        };
    }

    let mut out = vec![0.0f64; t_len * hd];
    for t in 0..t_len {
        let tf = t as f64;
        for j in 0..half {
            let ang = tf * inv[j];
            out[t * hd + j] = (ang.cos() * conc) as f32 as f64;
            out[t * hd + half + j] = (ang.sin() * conc) as f32 as f64;
        }
    }
    out
}
