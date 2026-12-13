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
    /// Drop RoPE on Full global attention layers (`!is_swa(il)`) while preserving local RoPE on
    /// SWA layers (`DroPE` NoPE long-context arm). Defaults to `false`.
    #[serde(default)]
    pub nope_full_layers: bool,
    /// Context length floor `n_floor` for Full global attention `log_scaling`:
    /// `s(pos) = 1 + alpha * ln(max(pos + 1, n_floor) / n_floor)`. `0` (default) disables scaling.
    #[serde(default)]
    pub log_scaling_n_floor: usize,
    /// Slope `alpha >= 0.0` for Full global attention `log_scaling`. `0.0` (default) disables scaling.
    #[serde(default)]
    pub log_scaling_alpha: f64,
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
            nope_full_layers: false,
            log_scaling_n_floor: 0,
            log_scaling_alpha: 0.0,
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
            nope_full_layers: false,
            log_scaling_n_floor: 0,
            log_scaling_alpha: 0.0,
        }
    }

    /// Return a copy configured for long-context sweeps (configurable `swa_window`, optional
    /// `DroPE` NoPE on Full global layers, and global attention `log_scaling`).
    pub fn with_long_context(
        mut self,
        swa_window: usize,
        nope_full_layers: bool,
        log_scaling_n_floor: usize,
        log_scaling_alpha: f64,
    ) -> Self {
        self.swa_window = swa_window;
        self.nope_full_layers = nope_full_layers;
        self.log_scaling_n_floor = log_scaling_n_floor;
        self.log_scaling_alpha = log_scaling_alpha;
        self
    }

    /// Validate long-context attention parameters fail-closed.
    pub fn validate_long_context(&self) -> std::result::Result<(), String> {
        if self.swa_window == 0 {
            return Err("swa_window must be >= 1".to_string());
        }
        if !self.log_scaling_alpha.is_finite() || self.log_scaling_alpha < 0.0 {
            return Err(format!(
                "log_scaling_alpha must be finite >= 0.0, got {}",
                self.log_scaling_alpha
            ));
        }
        if self.log_scaling_alpha > 0.0 && self.log_scaling_n_floor == 0 {
            return Err(
                "log_scaling_n_floor must be >= 1 when log_scaling_alpha > 0.0".to_string(),
            );
        }
        Ok(())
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

    /// Whether a layer applies RoPE to Q and K. Under `DroPE` (`nope_full_layers == true`),
    /// SWA layers keep local RoPE while Full global layers run pure NoPE.
    pub fn uses_rope(&self, is_swa: bool) -> bool {
        is_swa || !self.nope_full_layers
    }

    /// Whether Full global attention `log_scaling` is active on a layer.
    /// SWA layers never grow past `swa_window` and stay unscaled (`1.0`).
    pub fn log_scaling_active_for(&self, is_swa: bool) -> bool {
        !is_swa && self.log_scaling_alpha > 0.0 && self.log_scaling_n_floor > 0
    }

    /// Per-position attention scale multiplier `1 + alpha * ln(max(pos + 1, n_floor) / n_floor)`.
    pub fn log_scale_at(&self, pos: usize) -> f64 {
        if self.log_scaling_alpha <= 0.0 || self.log_scaling_n_floor == 0 {
            return 1.0;
        }
        let n = (pos + 1) as f64;
        let floor = self.log_scaling_n_floor as f64;
        if n <= floor {
            1.0
        } else {
            1.0 + self.log_scaling_alpha * (n / floor).ln()
        }
    }

    /// Vector of `q_len` per-position `log_scaling` multipliers for positions `[pos_offset .. pos_offset + q_len)`.
    pub fn log_scaling_factors(&self, pos_offset: usize, q_len: usize) -> Vec<f64> {
        (0..q_len).map(|t| self.log_scale_at(pos_offset + t)).collect()
    }
}

/// Precompute `[t_len, head_dim]` packed `[cos (hd/2), sin (hd/2)]` YaRN RoPE table matching Annul's
/// `rope_yarn_corr_dims` (floored start, ceiled end, `mscale = 1 + 0.1 * ln(factor)`).
pub fn yarn_cos_sin(t_len: usize, cfg: &GptOssConfig) -> Vec<f64> {
    yarn_cos_sin_range(0, t_len, cfg)
}

/// Compute `[q_len, head_dim]` packed `[cos (hd/2), sin (hd/2)]` YaRN RoPE rows for absolute
/// positions `[pos_offset .. pos_offset + q_len)` directly in `O(q_len)` time and memory
/// (bit-identical to `&yarn_cos_sin(pos_offset + q_len, cfg)[pos_offset * hd..]`).
pub fn yarn_cos_sin_range(pos_offset: usize, q_len: usize, cfg: &GptOssConfig) -> Vec<f64> {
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

    let mut out = vec![0.0f64; q_len * hd];
    for i in 0..q_len {
        let tf = (pos_offset + i) as f64;
        for j in 0..half {
            let ang = tf * inv[j];
            out[i * hd + j] = (ang.cos() * conc) as f32 as f64;
            out[i * hd + half + j] = (ang.sin() * conc) as f32 as f64;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn long_context_config_validation_and_log_scaling_formula() {
        // Defaults remain backward-compatible (RoPE on all layers, no log scaling)
        let base = GptOssConfig::gpt_oss_12l_wide();
        assert!(!base.nope_full_layers);
        assert_eq!(base.log_scaling_n_floor, 0);
        assert_eq!(base.log_scaling_alpha, 0.0);
        assert!(base.uses_rope(true));
        assert!(base.uses_rope(false));
        assert!(!base.log_scaling_active_for(true));
        assert!(!base.log_scaling_active_for(false));
        base.validate_long_context().unwrap();

        // DroPE + SWA-8192 + log_scaling
        let lc = base.with_long_context(8192, true, 8192, 0.25);
        lc.validate_long_context().unwrap();
        assert_eq!(lc.swa_window, 8192);
        assert!(lc.uses_rope(true), "SWA layers must keep local RoPE under DroPE");
        assert!(!lc.uses_rope(false), "Full layers must drop RoPE under DroPE");
        assert!(!lc.log_scaling_active_for(true), "SWA layers must never apply log_scaling");
        assert!(lc.log_scaling_active_for(false), "Full layers must apply log_scaling");
        assert_eq!(lc.log_scale_at(0), 1.0);
        assert_eq!(lc.log_scale_at(8191), 1.0);
        let expected_2x = 1.0 + 0.25 * 2.0f64.ln();
        assert!((lc.log_scale_at(16383) - expected_2x).abs() < 1e-12);

        // Fail-closed validation
        assert!(GptOssConfig::tiny().with_long_context(0, false, 0, 0.0).validate_long_context().is_err());
        assert!(GptOssConfig::tiny().with_long_context(4096, true, 4096, -0.1).validate_long_context().is_err());
        assert!(GptOssConfig::tiny().with_long_context(4096, true, 4096, f64::NAN).validate_long_context().is_err());
        assert!(GptOssConfig::tiny().with_long_context(4096, true, 0, 0.2).validate_long_context().is_err());

        // O(q_len) yarn_cos_sin_range matches full yarn_cos_sin slice bit-for-bit (and scales cleanly to 500K+)
        let full = yarn_cos_sin(128, &lc);
        let hd = lc.head_dim;
        for (off, qlen) in [(0usize, 1usize), (0, 17), (37, 1), (37, 19), (120, 8)] {
            let ranged = yarn_cos_sin_range(off, qlen, &lc);
            let sliced = &full[off * hd..(off + qlen) * hd];
            assert_eq!(ranged.len(), sliced.len());
            for (i, (a, b)) in ranged.iter().zip(sliced).enumerate() {
                assert_eq!(a.to_bits(), b.to_bits(), "yarn_cos_sin_range({off}, {qlen}) mismatch at {i}");
            }
        }
        let at_500k = yarn_cos_sin_range(500_000, 1, &lc);
        assert_eq!(at_500k.len(), hd);
        assert!(at_500k.iter().all(|v| v.is_finite()));
    }
}
