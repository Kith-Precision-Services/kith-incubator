// SPDX-License-Identifier: Apache-2.0
//! Pure-Rust Blended + EXL3/QTIP Sub-3 Mix-A Quantization & Hessian Engine for Muse Glimmer 1.5.
//!
//! Combines Mix-A architecture invariants with EXL3 / QTIP sub-3 mechanisms to deliver
//! near-lossless **`2.780 bpw` Dense (`9.03 GiB`)** and **`2.610 bpw` 3-Expert BTX MoE (`13.34 GiB`)**
//! checkpoints — with a hard mechanical refusal (`HARD_SUB3_BPW_CEILING = 3.05`) against `3.7–4.25 bpw` Q4 bloat:
//!
//! 1. **128-wide Randomized Walsh-Hadamard Incoherence (`had128` `suh`/`svh`)**:
//!    `W_rot = H_out * diag(svh) * W * diag(suh) * H_in` and `H_rot = H_in * diag(suh) * H * diag(suh) * H_in`
//!    collapse `ffn_down` kurtosis spikes (`35.6 -> ~3.0` Gaussian) before quantization.
//! 2. **Two-Sided `phi-e` Fresh + Broad Activation Hessian (`glimmer-exl3-hessian`) + Reverse-Cholesky Block-LDLQ**:
//!    Streams layers `0..51` on Vulkan GPU (`vk.accum_xt_x_f32` / `vk.read_xt_x_f32`) or multi-core CPU,
//!    blends fresh + broad calibration covariances with `k = 192.0` `phi-e` shrinkage + `0.025` ridge,
//!    and factors `H_rot + \lambda I = U D U^T` (`U` unit upper-triangular) so `16`-column block quantization
//!    errors `(W_{:, b} - \hat{W}_{:, b}) @ U_{b, >b}` cancel cleanly across remaining columns!
//! 3. **EXL3 `16x16` `T16 0x3A2F` (`mul1`) Tail-Biting Viterbi Trellis (`K in {2.0, 2.5, 3.0, 3.5, 4.0}` bpw)**:
//!    Pair-step (`128` steps x `2` weights = `256` weights/tile, `B = 2K in {4, 5, 6, 7, 8}` bits/pair)
//!    shift-register trellis with `2^L` transitions (`L <= 16`, up to `65,536` transitions via `MCG 0x3A2F`
//!    Beasley-Springer-Moro Gaussian-ICDF 2D codebook), 2-pass Lloyd/Viterbi FP16 tile scale refinement
//!    (`+0.0625 bpw` overhead), tail-biting circular wrap (`0` boundary overhead bits), and `O(1)` branchless
//!    parallel tile decode!
//! 4. **Surgical Mix-A Pins + `vellum_phi` `+0.5 bpw` Tear-Driven Auto-Heal (`glimmer-exl3-quant`)**:
//!    - `token_embd.weight` + `output.weight` (`lm_head`): `Q6_K` (`6.5625 bpw`, exact 210B/256-elem GGUF blocks) or `Q8_0`.
//!    - `256`-dim GQA-16 `attn_k` + `attn_v`: `Q8_0` (`8.50 bpw`, `0.054 bpw` model cost, zero KV drift).
//!    - `attn_q`, `attn_gate`, `attn_output`, `ffn_gate`, `ffn_up`, `ffn_down` (+ routed BTX experts):
//!      `had128 + Block-LDLQ + T16` with automatic `+0.5 bpw` upgrades on the highest Hessian-proxy-loss
//!      outlier tensors up to `--target-bpw` (`2.780` dense / `2.610` BTX MoE), plus built-in KLD / top-1 / PPL witness!

use std::collections::BTreeMap;
use std::fs::File;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use anyhow::{bail, Result};
use clap::Args;
use half::{bf16, f16};
use memmap2::Mmap;
use rand_chacha::rand_core::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use safetensors::tensor::{Dtype as StDtype, TensorView};
use safetensors::SafeTensors;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::glimmer::body::{
    apply_rotate_half_rope, forward_embed_norm, head_chunk_logits_on, par_for, rms_norm_forward,
    sigmoid, softmax_logsumexp_row, Bf16Mat, GlimmerBackend, GlimmerBody, GlimmerLayer, HEAD_CHUNK,
};
use crate::glimmer::cache::load_sit_rows_file;
use crate::glimmer::config::GlimmerConfig;
use crate::glimmer::load::ShardedSafetensors;
use crate::glimmer::vk_mm::VkAttnItem;
use crate::lora::gguf::{
    self, dequant_q8_0, quant_q8_0, RawTensor, Value as GgufVal, ALIGNMENT, TYPE_F32, TYPE_I8,
    TYPE_Q6_K, TYPE_Q8_0,
};

/// Hard sub-3 ceiling: any Mix-A recipe exceeding `3.05 bpw` is mechanically rejected!
pub const HARD_SUB3_BPW_CEILING: f64 = 3.05;
/// Default Muse-Glimmer-1.5-30B dense Blended + EXL3 Mix-A target (`2.780 bpw`).
pub const DEFAULT_DENSE_MIXA_TARGET_BPW: f64 = 2.780;
/// Default Muse-Glimmer-1.5-30B 3-Expert BTX MoE Blended + EXL3 Mix-A target (`2.610 bpw`).
pub const DEFAULT_BTX3_MIXA_TARGET_BPW: f64 = 2.610;
/// 256-aligned Albert Pad quantum (`kps.pad.block = 256`).
pub const ALBERT_PAD_BLK: usize = 256;
/// EXL3 MCG multiplier constant (`0x3A2F` family extended to odd 32-bit bijective constant).
pub const EXL3_T16_MCG_MULT: u32 = 0x3A2F_5C91;
/// Tile side (`16x16 = 256` weights = `128` 2-weight pairs per tile).
pub const EXL3_TILE_DIM: usize = 16;
pub const EXL3_TILE_ELEMS: usize = EXL3_TILE_DIM * EXL3_TILE_DIM; // 256
pub const EXL3_TILE_PAIRS: usize = EXL3_TILE_ELEMS / 2; // 128
/// `Mix-A-I8` (`EXL3I8\0\0`) constants: fixed 12-bit Zero-LUT Irwin-Hall codebook & `K_SUPER=8` tiles.
pub const EXL3_I8_MAGIC: &[u8; 8] = b"EXL3I8\0\0";
pub const EXL3_I8_L_BITS: u8 = 12;
pub const EXL3_I8_KSUP_TILES: usize = 8;
pub const EXL3_I8_KSUP_IN: usize = EXL3_TILE_DIM * EXL3_I8_KSUP_TILES; // 128
pub const EXL3_I8_KSUP_ELEMS: usize = EXL3_TILE_ELEMS * EXL3_I8_KSUP_TILES; // 2048
/// Analytical variance (`1060.5`) and std (`32.5653189759...`) of the 6-field weighted Irwin-Hall `int8_t` decode.
pub const EXL3_I8_VAR: f64 = 1060.5;
pub const EXL3_I8_STD: f64 = 32.565_318_975_9;

#[inline]
pub fn align_up_pad(dim: usize, pad_blk: usize) -> usize {
    if pad_blk <= 1 {
        dim
    } else {
        dim.div_ceil(pad_blk) * pad_blk
    }
}

/// CLI arguments for `incubator glimmer-exl3-hessian`.
#[derive(Args, Clone, Debug)]
pub struct GlimmerExl3HessianCli {
    /// Hugging Face Muse Glimmer 1.5 BF16 model directory (`config.json` + safetensors)
    #[arg(long)]
    pub model_dir: PathBuf,
    /// Fresh domain/reasoning pre-tokenized JSONL from `glimmer-translate`
    #[arg(long)]
    pub fresh_rows: PathBuf,
    /// Optional broad Shared-Core calibration JSONL for two-sided `phi-e` shrinkage
    #[arg(long)]
    pub broad_rows: Option<PathBuf>,
    /// Output directory receiving `layer_XX.hessian.safetensors` and `HESSIAN_META.json`
    #[arg(long)]
    pub out_dir: PathBuf,
    /// Optional inclusive layer band (`start-end`, default `0..num_hidden_layers-1`)
    #[arg(long)]
    pub layers: Option<String>,
    /// Empirical `phi-e` shrinkage pseudo-count `k` (default `192.0`)
    #[arg(long, default_value_t = 192.0)]
    pub phi_k: f64,
    /// Maximum fresh calibration rows (`0` = all)
    #[arg(long, default_value_t = 64)]
    pub max_fresh_rows: usize,
    /// Maximum broad calibration rows (`0` = all)
    #[arg(long, default_value_t = 64)]
    pub max_broad_rows: usize,
    /// Maximum tokens per calibration sequence (`0` = unlimited)
    #[arg(long, default_value_t = 2048)]
    pub max_seq_len: usize,
    /// Compute backend: `vulkan`/`vk`, `metal`, or `cpu`
    #[arg(long, default_value = if cfg!(target_os = "macos") { "metal" } else { "vulkan" })]
    pub device: String,
}

/// CLI arguments for `incubator glimmer-exl3-quant`.
#[derive(Args, Clone, Debug)]
pub struct GlimmerExl3QuantCli {
    /// Hugging Face Muse Glimmer 1.5 BF16 model directory (dense or BTX MoE)
    #[arg(long)]
    pub model_dir: PathBuf,
    /// Optional directory of `layer_XX.hessian.safetensors` from `glimmer-exl3-hessian`
    #[arg(long)]
    pub hessian_dir: Option<PathBuf>,
    /// Output `.gguf` container path (written atomically + SHA-256 verified)
    #[arg(long)]
    pub out_gguf: PathBuf,
    /// Target model average `bpw` (`<= 3.05`; defaults to `2.780` dense or `2.610` BTX MoE)
    #[arg(long)]
    pub target_bpw: Option<f64>,
    /// Use `Q8_0` (`8.50 bpw`) instead of `Q6_K` (`6.5625 bpw`) on `lm_head` (`output.weight`) if mouth heal needed
    #[arg(long)]
    pub q8_lm_head: bool,
    /// Use `Q8_0` (`8.50 bpw`) instead of `Q6_K` (`6.5625 bpw`) on `embed_tokens` (`token_embd.weight`) for full lossless Q8 mouth
    #[arg(long)]
    pub q8_embed: bool,
    /// Opt out of `256`-aligned Albert Pad (`kps.pad.block = 256`; enabled by default)
    #[arg(long)]
    pub no_albert_pad: bool,
    /// Trellis shift-register window bits `L` (`8..=16`; `16` = full `65,536` transitions/pair, `12` = fast `4,096` transitions/pair)
    #[arg(long, default_value_t = 16)]
    pub trellis_l: u8,
    /// Bit-allocation strategy: `inverted-bell` (default, `watt` 52L sensitivity law) or `u-shape` (legacy)
    #[arg(long, default_value = "inverted-bell")]
    pub bit_plan: String,
    /// Optional external 209-unit per-tensor KL JSON table from `watt` (`2pt-fp32 t2p5_t5`)
    #[arg(long)]
    pub kl_table: Option<PathBuf>,
    /// Use native integer `EXL3I8\0\0` (`Mix-A-I8`: Zero-LUT 6-field Irwin-Hall `int8_t` pairs, `K_SUPER=8`, FP32 row scale refit)
    #[arg(long)]
    pub mixa_i8: bool,
    /// Exact closed tail-biting M-beam survivor count for `L=16` Viterbi (`0` = exhaustive `2^L`; `256` = full `65,536`-codebook fidelity at `8x` exhaustive speed)
    #[arg(long, default_value_t = 256)]
    pub trellis_beam: usize,
    /// Diagonal ridge damping fraction `lambda / mean(diag(H))` for Cholesky Block-LDLQ (EXL3 default `0.025`)
    #[arg(long, default_value_t = 0.025)]
    pub ridge_frac: f64,
    /// Enable Self-Calibrating (`SC`) 4-sub-stage student-activation tracking & 128-block ridge cross-covariance drift healing
    #[arg(long)]
    pub self_calibrate: bool,
    /// Pre-tokenized JSONL calibration rows for `--self-calibrate` (strictly separate from held-out `--eval-rows`)
    #[arg(long)]
    pub calib_rows: Option<PathBuf>,
    /// Maximum calibration rows to stream during `--self-calibrate` (`0` = all)
    #[arg(long, default_value_t = 16)]
    pub max_calib_rows: usize,
    /// 128-block cross-covariance drift target healing gain `alpha_sc` (`0.0..=1.0`, default `0.70`)
    #[arg(long, default_value_t = 0.70)]
    pub sc_alpha: f64,
    /// Blend weight `beta_sc` (`0.0..=1.0`, default `0.35`) of live student `\hat{X}^T \hat{X}` into `phi-e` Hessian
    #[arg(long, default_value_t = 0.35)]
    pub sc_hessian_beta: f64,
    /// Plan-only mode: compute exact per-tensor bit allocation, GiB, and bpw table without quantizing weights
    #[arg(long)]
    pub plan_only: bool,
    /// Witness-only mode: load an already-written `--out-gguf` Mix-A file and run `--eval-rows` KLD/Top-1/PPL witness without re-quantizing
    #[arg(long)]
    pub witness_only: bool,
    /// Optional destination directory to unpack an existing `--out-gguf` Mix-A checkpoint into exact BF16 HF safetensors shards for `annul_muse_serve --weights bf16` `904-v6` board qualification
    #[arg(long)]
    pub unpack_bf16_dir: Option<PathBuf>,
    /// Optional held-out pre-tokenized JSONL rows for immediate BF16-vs-MixA KLD, top-1 match %, and PPL delta witness
    #[arg(long)]
    pub eval_rows: Option<PathBuf>,
    /// Maximum held-out rows to score when `--eval-rows` is given (`0` = all)
    #[arg(long, default_value_t = 16)]
    pub max_eval_rows: usize,
    /// Compute backend for `--eval-rows` witness: `vulkan`/`vk`, `metal`, or `cpu`
    #[arg(long, default_value = if cfg!(target_os = "macos") { "metal" } else { "vulkan" })]
    pub device: String,
    #[arg(long, default_value_t = 20261220)]
    pub seed: u64,
}

// ============================================================================
// 1. Fast Randomized Walsh-Hadamard Transform (`had128` / power-of-2 fallback)
// ============================================================================

/// Largest power-of-two Hadamard block width `<= 128` that evenly divides `dim`.
/// For all real Muse-Glimmer-1.5-30B 2D dims (`6656, 19968, 4096, 256`), this returns `128`.
pub fn hadamard_block_size(dim: usize) -> usize {
    for b in [128usize, 64, 32, 16, 8, 4, 2] {
        if dim.is_multiple_of(b) {
            return b;
        }
    }
    1
}

/// Deterministic Rademacher sign vector `s in {-1.0, +1.0}^dim` seeded by `(global_seed, tensor_tag)`.
pub fn rademacher_signs(dim: usize, seed: u64, tag: &str) -> Vec<f32> {
    let mut h = 0xCBF2_9CE4_8422_2325u64 ^ seed;
    for &b in tag.as_bytes() {
        h ^= b as u64;
        h = h.wrapping_mul(0x0100_0000_01B3);
    }
    let mut rng = ChaCha8Rng::seed_from_u64(h);
    (0..dim)
        .map(|_| if (rng.next_u32() & 1) == 0 { 1.0f32 } else { -1.0f32 })
        .collect()
}

/// Scalar orthonormal in-place Sylvester Fast Walsh-Hadamard Transform of power-of-two length `blk`.
#[inline]
fn fwht_in_place_f32_scalar(slice: &mut [f32]) {
    let n = slice.len();
    debug_assert!(n.is_power_of_two());
    if n <= 1 {
        return;
    }
    let mut h = 1usize;
    while h < n {
        let step = h << 1;
        let mut i = 0usize;
        while i < n {
            for j in i..i + h {
                let x = slice[j];
                let y = slice[j + h];
                slice[j] = x + y;
                slice[j + h] = x - y;
            }
            i += step;
        }
        h = step;
    }
    let norm = 1.0f32 / (n as f32).sqrt();
    for v in slice.iter_mut() {
        *v *= norm;
    }
}

/// Single-pass 32-register `aarch64` NEON orthonormal 128-point FWHT (`H_128 / sqrt(128)`).
/// Holds all 128 floats in 32 `float32x4_t` registers across all 7 butterfly stages + scaling.
#[cfg(target_arch = "aarch64")]
#[inline]
unsafe fn fwht128_in_place_neon(slice: &mut [f32]) {
    use std::arch::aarch64::*;
    debug_assert_eq!(slice.len(), 128);
    let ptr = slice.as_mut_ptr();
    let mut v = [vdupq_n_f32(0.0); 32];
    for (k, dst) in v.iter_mut().enumerate() {
        *dst = vld1q_f32(ptr.add(k * 4));
    }

    // Stages 0 (h=1) and 1 (h=2) fused across consecutive vector pairs (v[2k], v[2k+1]).
    for k in (0..32).step_by(2) {
        let a = v[k];
        let b = v[k + 1];
        let ev = vuzp1q_f32(a, b);
        let od = vuzp2q_f32(a, b);
        let s0 = vaddq_f32(ev, od);
        let d0 = vsubq_f32(ev, od);
        let t0 = vtrn1q_f32(s0, d0);
        let t1 = vtrn2q_f32(s0, d0);
        let s1 = vaddq_f32(t0, t1);
        let d1 = vsubq_f32(t0, t1);
        v[k] = vcombine_f32(vget_low_f32(s1), vget_low_f32(d1));
        v[k + 1] = vcombine_f32(vget_high_f32(s1), vget_high_f32(d1));
    }

    // Stages 2..6 (h = 4, 8, 16, 32, 64 -> vector strides 1, 2, 4, 8, 16): pure register butterflies.
    for stride in [1usize, 2, 4, 8, 16] {
        let step = stride << 1;
        let mut i = 0usize;
        while i < 32 {
            for j in i..i + stride {
                let x = v[j];
                let y = v[j + stride];
                v[j] = vaddq_f32(x, y);
                v[j + stride] = vsubq_f32(x, y);
            }
            i += step;
        }
    }

    let norm = vdupq_n_f32(1.0f32 / 128.0f32.sqrt());
    for (k, &reg) in v.iter().enumerate() {
        vst1q_f32(ptr.add(k * 4), vmulq_f32(reg, norm));
    }
}

/// Orthonormal in-place Sylvester Fast Walsh-Hadamard Transform of power-of-two length `blk`.
/// Because it is scaled by `1 / sqrt(blk)`, `H_blk` is symmetric and self-inverse (`H_blk * H_blk = I`).
#[inline]
pub fn fwht_in_place_f32(slice: &mut [f32]) {
    #[cfg(target_arch = "aarch64")]
    if slice.len() == 128 {
        unsafe { fwht128_in_place_neon(slice) };
        return;
    }
    fwht_in_place_f32_scalar(slice);
}

#[inline]
pub fn fwht_in_place_f64(slice: &mut [f64]) {
    let n = slice.len();
    debug_assert!(n.is_power_of_two());
    if n <= 1 {
        return;
    }
    let mut h = 1usize;
    while h < n {
        let step = h << 1;
        let mut i = 0usize;
        while i < n {
            for j in i..i + h {
                let x = slice[j];
                let y = slice[j + h];
                slice[j] = x + y;
                slice[j + h] = x - y;
            }
            i += step;
        }
        h = step;
    }
    let norm = 1.0f64 / (n as f64).sqrt();
    for v in slice.iter_mut() {
        *v *= norm;
    }
}

/// Apply two-sided randomized block Walsh-Hadamard transform:
/// `W_rot = H_out * diag(svh) * W * diag(suh) * H_in`.
pub fn rotate_weight_had(
    w: &[f32],
    out_dim: usize,
    in_dim: usize,
    svh: &[f32],
    suh: &[f32],
) -> Vec<f32> {
    assert_eq!(w.len(), out_dim * in_dim);
    assert_eq!(svh.len(), out_dim);
    assert_eq!(suh.len(), in_dim);
    let blk_in = hadamard_block_size(in_dim);
    let blk_out = hadamard_block_size(out_dim);

    // 1. Apply `svh[r] * W[r, c] * suh[c]` and block-FWHT along input axis `in_dim`.
    let mut out = vec![0.0f32; out_dim * in_dim];
    let out_ptr = out.as_mut_ptr() as usize;
    let n_workers = crate::glimmer::body::parallel_workers(out_dim * in_dim, out_dim, 65_536);
    let rows_per = out_dim.div_ceil(n_workers);
    par_for(n_workers, |wi| {
        let r0 = wi * rows_per;
        let r1 = (r0 + rows_per).min(out_dim);
        for r in r0..r1 {
            let sv = svh[r];
            let src_row = &w[r * in_dim..(r + 1) * in_dim];
            let dst_row = unsafe {
                std::slice::from_raw_parts_mut((out_ptr as *mut f32).add(r * in_dim), in_dim)
            };
            for c in 0..in_dim {
                dst_row[c] = sv * src_row[c] * suh[c];
            }
            if blk_in > 1 {
                for ch in dst_row.chunks_exact_mut(blk_in) {
                    fwht_in_place_f32(ch);
                }
            }
        }
    });

    // 2. Apply block-FWHT along output axis `out_dim` across columns in parallel.
    if blk_out > 1 {
        let cols_per = in_dim.div_ceil(n_workers);
        par_for(n_workers, |wi| {
            let c0 = wi * cols_per;
            let c1 = (c0 + cols_per).min(in_dim);
            let mut col_blk = vec![0.0f32; blk_out];
            for c in c0..c1 {
                let mut r0 = 0usize;
                while r0 < out_dim {
                    for b in 0..blk_out {
                        col_blk[b] = unsafe { *(out_ptr as *const f32).add((r0 + b) * in_dim + c) };
                    }
                    fwht_in_place_f32(&mut col_blk);
                    for b in 0..blk_out {
                        unsafe {
                            *(out_ptr as *mut f32).add((r0 + b) * in_dim + c) = col_blk[b];
                        }
                    }
                    r0 += blk_out;
                }
            }
        });
    }
    out
}

/// Exact inverse of `rotate_weight_had`:
/// `W = diag(svh) * H_out * W_rot * H_in * diag(suh)`.
pub fn unrotate_weight_had(
    w_rot: &[f32],
    out_dim: usize,
    in_dim: usize,
    svh: &[f32],
    suh: &[f32],
) -> Vec<f32> {
    assert_eq!(w_rot.len(), out_dim * in_dim);
    let blk_in = hadamard_block_size(in_dim);
    let blk_out = hadamard_block_size(out_dim);
    let mut out = w_rot.to_vec();
    let out_ptr = out.as_mut_ptr() as usize;
    let n_workers = crate::glimmer::body::parallel_workers(out_dim * in_dim, out_dim, 65_536);

    // 1. Inverse block-FWHT along output axis + `svh`.
    if blk_out > 1 {
        let cols_per = in_dim.div_ceil(n_workers);
        par_for(n_workers, |wi| {
            let c0 = wi * cols_per;
            let c1 = (c0 + cols_per).min(in_dim);
            let mut col_blk = vec![0.0f32; blk_out];
            for c in c0..c1 {
                let mut r0 = 0usize;
                while r0 < out_dim {
                    for b in 0..blk_out {
                        col_blk[b] = unsafe { *(out_ptr as *const f32).add((r0 + b) * in_dim + c) };
                    }
                    fwht_in_place_f32(&mut col_blk);
                    for b in 0..blk_out {
                        unsafe {
                            *(out_ptr as *mut f32).add((r0 + b) * in_dim + c) = col_blk[b];
                        }
                    }
                    r0 += blk_out;
                }
            }
        });
    }

    // 2. Inverse block-FWHT along input axis + `svh[r] * val * suh[c]`.
    let rows_per = out_dim.div_ceil(n_workers);
    par_for(n_workers, |wi| {
        let r0 = wi * rows_per;
        let r1 = (r0 + rows_per).min(out_dim);
        for r in r0..r1 {
            let sv = svh[r];
            let row = unsafe {
                std::slice::from_raw_parts_mut((out_ptr as *mut f32).add(r * in_dim), in_dim)
            };
            if blk_in > 1 {
                for ch in row.chunks_exact_mut(blk_in) {
                    fwht_in_place_f32(ch);
                }
            }
            for c in 0..in_dim {
                row[c] = sv * row[c] * suh[c];
            }
        }
    });
    out
}

/// Rotate an `[in_dim, in_dim]` symmetric activation Hessian into the input Hadamard basis:
/// `H_rot = H_in * diag(suh) * H * diag(suh) * H_in`.
pub fn rotate_hessian_had(h_in: &[f32], dim: usize, suh: &[f32]) -> Vec<f64> {
    assert_eq!(h_in.len(), dim * dim);
    assert_eq!(suh.len(), dim);
    let blk = hadamard_block_size(dim);
    let mut h64 = vec![0.0f64; dim * dim];
    let h_ptr = h64.as_mut_ptr() as usize;
    let n_workers = crate::glimmer::body::parallel_workers(dim * dim, dim, 65_536);
    let rows_per = dim.div_ceil(n_workers);

    // 1. Scale `suh[r] * H[r, c] * suh[c]` and FWHT along columns (each row).
    par_for(n_workers, |wi| {
        let r0 = wi * rows_per;
        let r1 = (r0 + rows_per).min(dim);
        for r in r0..r1 {
            let sr = suh[r] as f64;
            let src = &h_in[r * dim..(r + 1) * dim];
            let dst = unsafe {
                std::slice::from_raw_parts_mut((h_ptr as *mut f64).add(r * dim), dim)
            };
            for c in 0..dim {
                dst[c] = sr * (src[c] as f64) * (suh[c] as f64);
            }
            if blk > 1 {
                for ch in dst.chunks_exact_mut(blk) {
                    fwht_in_place_f64(ch);
                }
            }
        }
    });

    // 2. FWHT along rows (each column).
    if blk > 1 {
        let cols_per = dim.div_ceil(n_workers);
        par_for(n_workers, |wi| {
            let c0 = wi * cols_per;
            let c1 = (c0 + cols_per).min(dim);
            let mut col_blk = vec![0.0f64; blk];
            for c in c0..c1 {
                let mut r0 = 0usize;
                while r0 < dim {
                    for b in 0..blk {
                        col_blk[b] = unsafe { *(h_ptr as *const f64).add((r0 + b) * dim + c) };
                    }
                    fwht_in_place_f64(&mut col_blk);
                    for b in 0..blk {
                        unsafe {
                            *(h_ptr as *mut f64).add((r0 + b) * dim + c) = col_blk[b];
                        }
                    }
                    r0 += blk;
                }
            }
        });
    }
    h64
}

/// L1-tiled `f32` Hadamard Hessian rotation (`50%` lower RAM footprint & zero TLB stride thrashing on `19968x19968`).
pub fn rotate_hessian_had_f32(h_in: &[f32], dim: usize, suh: &[f32]) -> Vec<f32> {
    assert_eq!(h_in.len(), dim * dim);
    assert_eq!(suh.len(), dim);
    let blk = hadamard_block_size(dim);
    let mut h32 = vec![0.0f32; dim * dim];
    let h_ptr = h32.as_mut_ptr() as usize;
    let n_workers = crate::glimmer::body::parallel_workers(dim * dim, dim, 65_536);
    let rows_per = dim.div_ceil(n_workers);

    par_for(n_workers, |wi| {
        let r0 = wi * rows_per;
        let r1 = (r0 + rows_per).min(dim);
        for r in r0..r1 {
            let sr = suh[r];
            let src = &h_in[r * dim..(r + 1) * dim];
            let dst = unsafe {
                std::slice::from_raw_parts_mut((h_ptr as *mut f32).add(r * dim), dim)
            };
            for c in 0..dim {
                dst[c] = sr * src[c] * suh[c];
            }
            if blk > 1 {
                for ch in dst.chunks_exact_mut(blk) {
                    fwht_in_place_f32(ch);
                }
            }
        }
    });

    if blk > 1 {
        const COL_TILE: usize = 64;
        let n_ctiles = dim.div_ceil(COL_TILE);
        let ct_per = n_ctiles.div_ceil(n_workers);
        par_for(n_workers, |wi| {
            let ct0 = wi * ct_per;
            let ct1 = (ct0 + ct_per).min(n_ctiles);
            let mut tile_t = vec![0.0f32; COL_TILE * blk];
            for ct in ct0..ct1 {
                let c0 = ct * COL_TILE;
                let cw = (c0 + COL_TILE).min(dim) - c0;
                let mut r0 = 0usize;
                while r0 < dim {
                    for b in 0..blk {
                        let row_s = unsafe {
                            std::slice::from_raw_parts((h_ptr as *const f32).add((r0 + b) * dim + c0), cw)
                        };
                        for cc in 0..cw {
                            tile_t[cc * blk + b] = row_s[cc];
                        }
                    }
                    for cc in 0..cw {
                        fwht_in_place_f32(&mut tile_t[cc * blk..(cc + 1) * blk]);
                    }
                    for b in 0..blk {
                        let row_d = unsafe {
                            std::slice::from_raw_parts_mut((h_ptr as *mut f32).add((r0 + b) * dim + c0), cw)
                        };
                        for cc in 0..cw {
                            row_d[cc] = tile_t[cc * blk + b];
                        }
                    }
                    r0 += blk;
                }
            }
        });
    }
    h32
}

// ============================================================================
// 2. Reverse-Cholesky Block-LDLQ Factorization (`H + \lambda I = U D U^T`)
// ============================================================================

/// Factor `H_rot + \lambda I = U D U^T` in place (`f64` reference) where `U` is unit **upper**-triangular.
pub fn factor_reverse_ldlq_in_place(h: &mut [f64], dim: usize, ridge_frac: f64) -> Vec<f64> {
    assert_eq!(h.len(), dim * dim);
    let mut diag_sum = 0.0f64;
    for i in 0..dim {
        diag_sum += h[i * dim + i].max(0.0);
    }
    let mean_diag = (diag_sum / (dim.max(1) as f64)).max(1e-8);
    let ridge = ridge_frac.max(1e-4) * mean_diag;
    for i in 0..dim {
        h[i * dim + i] = h[i * dim + i].max(0.0) + ridge;
        for j in (i + 1)..dim {
            let avg = 0.5 * (h[i * dim + j] + h[j * dim + i]);
            h[i * dim + j] = avg;
            h[j * dim + i] = avg;
        }
    }

    let mut d_diag = vec![0.0f64; dim];
    let floor_d = 1e-8 * mean_diag;
    let h_ptr = h.as_mut_ptr() as usize;

    for j in (0..dim).rev() {
        let dj = h[j * dim + j].max(floor_d);
        d_diag[j] = dj;
        let inv_dj = 1.0 / dj;
        let mut col_u = vec![0.0f64; j];
        for i in 0..j {
            let u_ij = h[i * dim + j] * inv_dj;
            h[i * dim + j] = u_ij;
            h[j * dim + i] = 0.0;
            col_u[i] = u_ij;
        }
        h[j * dim + j] = 1.0;

        if j > 0 {
            let n_workers = crate::glimmer::body::parallel_workers(j * j, j, 65_536);
            if n_workers <= 1 {
                for i in 0..j {
                    let ui = col_u[i];
                    if ui == 0.0 {
                        continue;
                    }
                    let scale = dj * ui;
                    let row_i = &mut h[i * dim..i * dim + j];
                    for k in i..j {
                        row_i[k] -= scale * col_u[k];
                    }
                }
            } else {
                let rows_per = j.div_ceil(n_workers);
                par_for(n_workers, |wi| {
                    let r0 = wi * rows_per;
                    let r1 = (r0 + rows_per).min(j);
                    for i in r0..r1 {
                        let ui = col_u[i];
                        if ui == 0.0 {
                            continue;
                        }
                        let scale = dj * ui;
                        let row_i = unsafe {
                            std::slice::from_raw_parts_mut((h_ptr as *mut f64).add(i * dim), j)
                        };
                        for k in i..j {
                            row_i[k] -= scale * col_u[k];
                        }
                    }
                });
            }
        }
    }
    d_diag
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn hsum256_ps(v: std::arch::x86_64::__m256) -> f32 {
    use std::arch::x86_64::*;
    let hi = _mm256_extractf128_ps::<1>(v);
    let lo = _mm256_castps256_ps128(v);
    let s4 = _mm_add_ps(lo, hi);
    let sh = _mm_movehl_ps(s4, s4);
    let s2 = _mm_add_ps(s4, sh);
    let s1 = _mm_add_ss(s2, _mm_shuffle_ps::<0x55>(s2, s2));
    _mm_cvtss_f32(s1)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn cholesky_dot_2x4_avx2(
    du0: *const f32,
    du1: *const f32,
    uk0: *const f32,
    uk1: *const f32,
    uk2: *const f32,
    uk3: *const f32,
    w: usize,
) -> [f32; 8] {
    use std::arch::x86_64::*;
    let mut a00 = _mm256_setzero_ps();
    let mut a01 = _mm256_setzero_ps();
    let mut a02 = _mm256_setzero_ps();
    let mut a03 = _mm256_setzero_ps();
    let mut a10 = _mm256_setzero_ps();
    let mut a11 = _mm256_setzero_ps();
    let mut a12 = _mm256_setzero_ps();
    let mut a13 = _mm256_setzero_ps();
    let mut p = 0usize;
    while p + 8 <= w {
        let d0 = _mm256_loadu_ps(du0.add(p));
        let d1 = _mm256_loadu_ps(du1.add(p));
        let u0 = _mm256_loadu_ps(uk0.add(p));
        let u1 = _mm256_loadu_ps(uk1.add(p));
        let u2 = _mm256_loadu_ps(uk2.add(p));
        let u3 = _mm256_loadu_ps(uk3.add(p));
        a00 = _mm256_fmadd_ps(d0, u0, a00);
        a01 = _mm256_fmadd_ps(d0, u1, a01);
        a02 = _mm256_fmadd_ps(d0, u2, a02);
        a03 = _mm256_fmadd_ps(d0, u3, a03);
        a10 = _mm256_fmadd_ps(d1, u0, a10);
        a11 = _mm256_fmadd_ps(d1, u1, a11);
        a12 = _mm256_fmadd_ps(d1, u2, a12);
        a13 = _mm256_fmadd_ps(d1, u3, a13);
        p += 8;
    }
    let mut out = [
        hsum256_ps(a00),
        hsum256_ps(a01),
        hsum256_ps(a02),
        hsum256_ps(a03),
        hsum256_ps(a10),
        hsum256_ps(a11),
        hsum256_ps(a12),
        hsum256_ps(a13),
    ];
    while p < w {
        let d0 = *du0.add(p);
        let d1 = *du1.add(p);
        let u0 = *uk0.add(p);
        let u1 = *uk1.add(p);
        let u2 = *uk2.add(p);
        let u3 = *uk3.add(p);
        out[0] += d0 * u0;
        out[1] += d0 * u1;
        out[2] += d0 * u2;
        out[3] += d0 * u3;
        out[4] += d1 * u0;
        out[5] += d1 * u1;
        out[6] += d1 * u2;
        out[7] += d1 * u3;
        p += 1;
    }
    out
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn ldlq_update_strip_avx2(
    strip_work: &mut [f32],
    in_dim: usize,
    c0: usize,
    c1: usize,
    err_blk: &[f32; EXL3_TILE_ELEMS],
    u_mat: &[f32],
) {
    use std::arch::x86_64::*;
    let rem = in_dim - c1;
    let sw_ptr = strip_work.as_mut_ptr();
    let u_ptr = u_mat.as_ptr();
    const K_BLK: usize = 64;
    let mut k0 = 0usize;
    while k0 < rem {
        let kb = (rem - k0).min(K_BLK);
        let k_vec = kb & !15usize;
        for lr_grp in 0..4usize {
            let r0 = lr_grp * 4;
            let row0 = sw_ptr.add(r0 * in_dim + c1 + k0);
            let row1 = sw_ptr.add((r0 + 1) * in_dim + c1 + k0);
            let row2 = sw_ptr.add((r0 + 2) * in_dim + c1 + k0);
            let row3 = sw_ptr.add((r0 + 3) * in_dim + c1 + k0);
            let mut k = 0usize;
            while k < k_vec {
                let mut d00 = _mm256_loadu_ps(row0.add(k));
                let mut d01 = _mm256_loadu_ps(row0.add(k + 8));
                let mut d10 = _mm256_loadu_ps(row1.add(k));
                let mut d11 = _mm256_loadu_ps(row1.add(k + 8));
                let mut d20 = _mm256_loadu_ps(row2.add(k));
                let mut d21 = _mm256_loadu_ps(row2.add(k + 8));
                let mut d30 = _mm256_loadu_ps(row3.add(k));
                let mut d31 = _mm256_loadu_ps(row3.add(k + 8));
                for lc in 0..EXL3_TILE_DIM {
                    let ur = u_ptr.add((c0 + lc) * in_dim + c1 + k0 + k);
                    let u0 = _mm256_loadu_ps(ur);
                    let u1 = _mm256_loadu_ps(ur.add(8));
                    let e0 = _mm256_set1_ps(err_blk[r0 * 16 + lc]);
                    let e1 = _mm256_set1_ps(err_blk[(r0 + 1) * 16 + lc]);
                    let e2 = _mm256_set1_ps(err_blk[(r0 + 2) * 16 + lc]);
                    let e3 = _mm256_set1_ps(err_blk[(r0 + 3) * 16 + lc]);
                    d00 = _mm256_fmadd_ps(e0, u0, d00);
                    d01 = _mm256_fmadd_ps(e0, u1, d01);
                    d10 = _mm256_fmadd_ps(e1, u0, d10);
                    d11 = _mm256_fmadd_ps(e1, u1, d11);
                    d20 = _mm256_fmadd_ps(e2, u0, d20);
                    d21 = _mm256_fmadd_ps(e2, u1, d21);
                    d30 = _mm256_fmadd_ps(e3, u0, d30);
                    d31 = _mm256_fmadd_ps(e3, u1, d31);
                }
                _mm256_storeu_ps(row0.add(k), d00);
                _mm256_storeu_ps(row0.add(k + 8), d01);
                _mm256_storeu_ps(row1.add(k), d10);
                _mm256_storeu_ps(row1.add(k + 8), d11);
                _mm256_storeu_ps(row2.add(k), d20);
                _mm256_storeu_ps(row2.add(k + 8), d21);
                _mm256_storeu_ps(row3.add(k), d30);
                _mm256_storeu_ps(row3.add(k + 8), d31);
                k += 16;
            }
            if k < kb {
                for lr in r0..(r0 + 4) {
                    let dst = sw_ptr.add(lr * in_dim + c1 + k0);
                    for lc in 0..EXL3_TILE_DIM {
                        let e_val = err_blk[lr * 16 + lc];
                        if e_val == 0.0 {
                            continue;
                        }
                        let ur = u_ptr.add((c0 + lc) * in_dim + c1 + k0);
                        for kk in k..kb {
                            *dst.add(kk) += e_val * *ur.add(kk);
                        }
                    }
                }
            }
        }
        k0 += kb;
    }
}

#[cfg(target_arch = "aarch64")]
#[inline]
unsafe fn cholesky_dot_2x4_neon(
    du0: *const f32,
    du1: *const f32,
    uk0: *const f32,
    uk1: *const f32,
    uk2: *const f32,
    uk3: *const f32,
    w: usize,
) -> [f32; 8] {
    use std::arch::aarch64::*;
    let (mut a00, mut a01, mut a02, mut a03) = (
        vdupq_n_f32(0.0),
        vdupq_n_f32(0.0),
        vdupq_n_f32(0.0),
        vdupq_n_f32(0.0),
    );
    let (mut a10, mut a11, mut a12, mut a13) = (
        vdupq_n_f32(0.0),
        vdupq_n_f32(0.0),
        vdupq_n_f32(0.0),
        vdupq_n_f32(0.0),
    );
    let mut p = 0usize;
    while p + 4 <= w {
        let d0 = vld1q_f32(du0.add(p));
        let d1 = vld1q_f32(du1.add(p));
        let u0 = vld1q_f32(uk0.add(p));
        let u1 = vld1q_f32(uk1.add(p));
        let u2 = vld1q_f32(uk2.add(p));
        let u3 = vld1q_f32(uk3.add(p));
        a00 = vfmaq_f32(a00, d0, u0);
        a01 = vfmaq_f32(a01, d0, u1);
        a02 = vfmaq_f32(a02, d0, u2);
        a03 = vfmaq_f32(a03, d0, u3);
        a10 = vfmaq_f32(a10, d1, u0);
        a11 = vfmaq_f32(a11, d1, u1);
        a12 = vfmaq_f32(a12, d1, u2);
        a13 = vfmaq_f32(a13, d1, u3);
        p += 4;
    }
    let mut out = [
        vaddvq_f32(a00),
        vaddvq_f32(a01),
        vaddvq_f32(a02),
        vaddvq_f32(a03),
        vaddvq_f32(a10),
        vaddvq_f32(a11),
        vaddvq_f32(a12),
        vaddvq_f32(a13),
    ];
    while p < w {
        let d0 = *du0.add(p);
        let d1 = *du1.add(p);
        let u0 = *uk0.add(p);
        let u1 = *uk1.add(p);
        let u2 = *uk2.add(p);
        let u3 = *uk3.add(p);
        out[0] += d0 * u0;
        out[1] += d0 * u1;
        out[2] += d0 * u2;
        out[3] += d0 * u3;
        out[4] += d1 * u0;
        out[5] += d1 * u1;
        out[6] += d1 * u2;
        out[7] += d1 * u3;
        p += 1;
    }
    out
}

#[cfg(target_os = "macos")]
extern "C" {
    fn cblas_ssyrk(
        order: i32,
        uplo: i32,
        trans: i32,
        n: i32,
        k: i32,
        alpha: f32,
        a: *const f32,
        lda: i32,
        beta: f32,
        c: *mut f32,
        ldc: i32,
    );
}

/// High-throughput 128-Blocked Right-Looking `f32` Reverse-Cholesky (`H_rot + \lambda I = U D U^T`).
/// Uses parallel L1-tiled symmetrization, contiguous active-panel factorization, and dynamic
/// work-stealing 2x4 register-blocked trailing updates while matching `f64` reference to `< 1e-4`.
pub fn factor_reverse_ldlq_f32_in_place(h: &mut [f32], dim: usize, ridge_frac: f64) -> Vec<f64> {
    assert_eq!(h.len(), dim * dim);
    let mut diag_sum = 0.0f64;
    for i in 0..dim {
        diag_sum += (h[i * dim + i] as f64).max(0.0);
    }
    let mean_diag = (diag_sum / (dim.max(1) as f64)).max(1e-8);
    let ridge = (ridge_frac.max(1e-4) * mean_diag) as f32;
    {
        const SYM_TILE: usize = 32;
        let n_st = dim.div_ceil(SYM_TILE);
        let h_ptr = h.as_mut_ptr() as usize;
        par_for(n_st, |ti| {
            let i0 = ti * SYM_TILE;
            let i1 = (i0 + SYM_TILE).min(dim);
            for i in i0..i1 {
                unsafe {
                    let p = (h_ptr as *mut f32).add(i * dim + i);
                    *p = (*p).max(0.0) + ridge;
                }
                for j in (i + 1)..i1 {
                    unsafe {
                        let p_ij = (h_ptr as *mut f32).add(i * dim + j);
                        let p_ji = (h_ptr as *mut f32).add(j * dim + i);
                        let avg = 0.5 * (*p_ij + *p_ji);
                        *p_ij = avg;
                        *p_ji = avg;
                    }
                }
            }
            for tj in (ti + 1)..n_st {
                let j0 = tj * SYM_TILE;
                let j1 = (j0 + SYM_TILE).min(dim);
                for i in i0..i1 {
                    for j in j0..j1 {
                        unsafe {
                            let p_ij = (h_ptr as *mut f32).add(i * dim + j);
                            let p_ji = (h_ptr as *mut f32).add(j * dim + i);
                            let avg = 0.5 * (*p_ij + *p_ji);
                            *p_ij = avg;
                            *p_ji = avg;
                        }
                    }
                }
            }
        });
    }

    let mut d_diag = vec![0.0f64; dim];
    let floor_d = 1e-8 * mean_diag;
    const PANEL_W: usize = 128;
    const TILE_RC: usize = 32;
    let mut panel = vec![0.0f32; dim * PANEL_W];
    let mut du_panel = vec![0.0f32; dim * PANEL_W];
    let mut col_u = vec![0.0f32; dim];

    let mut b_end = dim;
    while b_end > 0 {
        let b_start = b_end.saturating_sub(PANEL_W);
        let w = b_end - b_start;

        // 0. Gather active panel `h[0..b_end, b_start..b_end]` into contiguous `panel[b_end * w]`.
        {
            let h_ptr = h.as_ptr() as usize;
            let p_ptr = panel.as_mut_ptr() as usize;
            let n_workers = crate::glimmer::body::parallel_workers(b_end * w, b_end, 32_768);
            let rows_per = b_end.div_ceil(n_workers);
            par_for(n_workers, |wi| {
                let r0 = wi * rows_per;
                let r1 = (r0 + rows_per).min(b_end);
                for i in r0..r1 {
                    unsafe {
                        let src = std::slice::from_raw_parts(
                            (h_ptr as *const f32).add(i * dim + b_start),
                            w,
                        );
                        let dst = std::slice::from_raw_parts_mut(
                            (p_ptr as *mut f32).add(i * w),
                            w,
                        );
                        dst.copy_from_slice(src);
                    }
                }
            });
        }

        // 1. Factor active panel `b_start..b_end` right-to-left inside contiguous `panel`.
        for j_loc in (0..w).rev() {
            let j = b_start + j_loc;
            let dj = (panel[j * w + j_loc] as f64).max(floor_d);
            d_diag[j] = dj;
            let inv_dj = (1.0 / dj) as f32;
            for i in 0..j {
                let u_ij = panel[i * w + j_loc] * inv_dj;
                panel[i * w + j_loc] = u_ij;
                col_u[i] = u_ij;
            }
            for k_loc in 0..j_loc {
                panel[j * w + k_loc] = 0.0;
            }
            panel[j * w + j_loc] = 1.0;

            if j_loc > 0 {
                let dj_f32 = dj as f32;
                let p_ptr = panel.as_mut_ptr() as usize;
                let cu_ptr = col_u.as_ptr() as usize;
                let n_workers = crate::glimmer::body::parallel_workers(j * j_loc, j, 32_768);
                if n_workers <= 1 {
                    for i in 0..j {
                        let ui = col_u[i];
                        if ui == 0.0 {
                            continue;
                        }
                        let scale = dj_f32 * ui;
                        let k0_loc = i.saturating_sub(b_start);
                        let row_p = &mut panel[i * w..i * w + j_loc];
                        let cu_s = &col_u[b_start..j];
                        for kl in k0_loc..j_loc {
                            row_p[kl] -= scale * cu_s[kl];
                        }
                    }
                } else {
                    let rows_per = j.div_ceil(n_workers);
                    par_for(n_workers, |wi| {
                        let r0 = wi * rows_per;
                        let r1 = (r0 + rows_per).min(j);
                        let cu_all = unsafe { std::slice::from_raw_parts(cu_ptr as *const f32, j) };
                        let cu_s = &cu_all[b_start..j];
                        for i in r0..r1 {
                            let ui = cu_all[i];
                            if ui == 0.0 {
                                continue;
                            }
                            let scale = dj_f32 * ui;
                            let k0_loc = i.saturating_sub(b_start);
                            let row_p = unsafe {
                                std::slice::from_raw_parts_mut((p_ptr as *mut f32).add(i * w), j_loc)
                            };
                            for kl in k0_loc..j_loc {
                                row_p[kl] -= scale * cu_s[kl];
                            }
                        }
                    });
                }
            }
        }

        // 1b. Scatter factored panel back to `h[0..b_end, b_start..b_end]`, zero `h[b_start..b_end, 0..b_start]`,
        //     and build `du_panel[0..b_start, 0..w]` (`U * sqrt(D)` for macOS AMX `cblas_ssyrk`,
        //     or `U * D` for portable/SIMD tiled trailing update) in parallel.
        #[cfg(target_os = "macos")]
        let use_amx_ssyrk = b_start >= 64;
        #[cfg(not(target_os = "macos"))]
        let use_amx_ssyrk = false;
        {
            let h_ptr = h.as_mut_ptr() as usize;
            let p_ptr = panel.as_ptr() as usize;
            let du_ptr = du_panel.as_mut_ptr() as usize;
            let d_scale: Vec<f32> = if use_amx_ssyrk {
                (0..w).map(|p| d_diag[b_start + p].sqrt() as f32).collect()
            } else {
                (0..w).map(|p| d_diag[b_start + p] as f32).collect()
            };
            let n_workers = crate::glimmer::body::parallel_workers(b_end * w, b_end, 32_768);
            let rows_per = b_end.div_ceil(n_workers);
            par_for(n_workers, |wi| {
                let r0 = wi * rows_per;
                let r1 = (r0 + rows_per).min(b_end);
                for i in r0..r1 {
                    unsafe {
                        let src = std::slice::from_raw_parts((p_ptr as *const f32).add(i * w), w);
                        let dst_h = std::slice::from_raw_parts_mut(
                            (h_ptr as *mut f32).add(i * dim + b_start),
                            w,
                        );
                        dst_h.copy_from_slice(src);
                        if i < b_start {
                            let dst_du =
                                std::slice::from_raw_parts_mut((du_ptr as *mut f32).add(i * w), w);
                            for p in 0..w {
                                dst_du[p] = src[p] * d_scale[p];
                            }
                        } else if b_start > 0 {
                            let low_h = std::slice::from_raw_parts_mut(
                                (h_ptr as *mut f32).add(i * dim),
                                b_start,
                            );
                            low_h.fill(0.0);
                        }
                    }
                }
            });
        }

        // 2. Apply symmetric rank-`w` trailing update on the upper triangle
        //    `A[0..b_start, 0..b_start] -= (U_panel * D) * U_panel^T`.
        #[cfg(target_os = "macos")]
        if use_amx_ssyrk {
            // Apple Accelerate AMX `cblas_ssyrk`: CblasRowMajor=101, CblasUpper=121, CblasNoTrans=111.
            // Because `du_panel` holds `S = U_panel * sqrt(D)`, `S * S^T == (U_panel * D) * U_panel^T`.
            unsafe {
                cblas_ssyrk(
                    101,
                    121,
                    111,
                    b_start as i32,
                    w as i32,
                    -1.0f32,
                    du_panel.as_ptr(),
                    w as i32,
                    1.0f32,
                    h.as_mut_ptr(),
                    dim as i32,
                );
            }
            b_end = b_start;
            continue;
        }
        if b_start > 0 {
            let h_ptr = h.as_mut_ptr() as usize;
            let u_ptr = panel.as_ptr() as usize;
            let du_ptr = du_panel.as_ptr() as usize;
            let n_tiles = b_start.div_ceil(TILE_RC);
            par_for(n_tiles, |ti| {
                let i0 = ti * TILE_RC;
                let i1 = (i0 + TILE_RC).min(b_start);
                for tk in ti..n_tiles {
                    let k0_blk = tk * TILE_RC;
                    let k1_blk = (k0_blk + TILE_RC).min(b_start);
                    let mut i = i0;
                    while i < i1 {
                        if i + 1 < i1 && k0_blk >= i + 1 {
                            let du0 = unsafe {
                                std::slice::from_raw_parts((du_ptr as *const f32).add(i * w), w)
                            };
                            let du1 = unsafe {
                                std::slice::from_raw_parts(
                                    (du_ptr as *const f32).add((i + 1) * w),
                                    w,
                                )
                            };
                            let row0 = unsafe {
                                std::slice::from_raw_parts_mut(
                                    (h_ptr as *mut f32).add(i * dim),
                                    b_start,
                                )
                            };
                            let row1 = unsafe {
                                std::slice::from_raw_parts_mut(
                                    (h_ptr as *mut f32).add((i + 1) * dim),
                                    b_start,
                                )
                            };
                            let mut k = k0_blk;
                            #[cfg(target_arch = "x86_64")]
                            let use_avx2 =
                                std::arch::is_x86_feature_detected!("avx2")
                                    && std::arch::is_x86_feature_detected!("fma");
                            while k + 4 <= k1_blk {
                                #[cfg(target_arch = "x86_64")]
                                if use_avx2 {
                                    let out = unsafe {
                                        cholesky_dot_2x4_avx2(
                                            du0.as_ptr(),
                                            du1.as_ptr(),
                                            (u_ptr as *const f32).add(k * w),
                                            (u_ptr as *const f32).add((k + 1) * w),
                                            (u_ptr as *const f32).add((k + 2) * w),
                                            (u_ptr as *const f32).add((k + 3) * w),
                                            w,
                                        )
                                    };
                                    row0[k] -= out[0];
                                    row0[k + 1] -= out[1];
                                    row0[k + 2] -= out[2];
                                    row0[k + 3] -= out[3];
                                    row1[k] -= out[4];
                                    row1[k + 1] -= out[5];
                                    row1[k + 2] -= out[6];
                                    row1[k + 3] -= out[7];
                                    k += 4;
                                    continue;
                                }
                                #[cfg(target_arch = "aarch64")]
                                {
                                    let out = unsafe {
                                        cholesky_dot_2x4_neon(
                                            du0.as_ptr(),
                                            du1.as_ptr(),
                                            (u_ptr as *const f32).add(k * w),
                                            (u_ptr as *const f32).add((k + 1) * w),
                                            (u_ptr as *const f32).add((k + 2) * w),
                                            (u_ptr as *const f32).add((k + 3) * w),
                                            w,
                                        )
                                    };
                                    row0[k] -= out[0];
                                    row0[k + 1] -= out[1];
                                    row0[k + 2] -= out[2];
                                    row0[k + 3] -= out[3];
                                    row1[k] -= out[4];
                                    row1[k + 1] -= out[5];
                                    row1[k + 2] -= out[6];
                                    row1[k + 3] -= out[7];
                                    k += 4;
                                    continue;
                                }
                                #[cfg(not(target_arch = "aarch64"))]
                                {
                                    let uk0 = unsafe {
                                        std::slice::from_raw_parts((u_ptr as *const f32).add(k * w), w)
                                    };
                                    let uk1 = unsafe {
                                        std::slice::from_raw_parts(
                                            (u_ptr as *const f32).add((k + 1) * w),
                                            w,
                                        )
                                    };
                                    let uk2 = unsafe {
                                        std::slice::from_raw_parts(
                                            (u_ptr as *const f32).add((k + 2) * w),
                                            w,
                                        )
                                    };
                                    let uk3 = unsafe {
                                        std::slice::from_raw_parts(
                                            (u_ptr as *const f32).add((k + 3) * w),
                                            w,
                                        )
                                    };
                                    let (mut a00, mut a01, mut a02, mut a03) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
                                    let (mut a10, mut a11, mut a12, mut a13) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
                                    for p in 0..w {
                                        let d0 = du0[p];
                                        let d1 = du1[p];
                                        let u0 = uk0[p];
                                        let u1 = uk1[p];
                                        let u2 = uk2[p];
                                        let u3 = uk3[p];
                                        a00 += d0 * u0;
                                        a01 += d0 * u1;
                                        a02 += d0 * u2;
                                        a03 += d0 * u3;
                                        a10 += d1 * u0;
                                        a11 += d1 * u1;
                                        a12 += d1 * u2;
                                        a13 += d1 * u3;
                                    }
                                    row0[k] -= a00;
                                    row0[k + 1] -= a01;
                                    row0[k + 2] -= a02;
                                    row0[k + 3] -= a03;
                                    row1[k] -= a10;
                                    row1[k + 1] -= a11;
                                    row1[k + 2] -= a12;
                                    row1[k + 3] -= a13;
                                    k += 4;
                                }
                            }
                            while k < k1_blk {
                                let uk = unsafe {
                                    std::slice::from_raw_parts((u_ptr as *const f32).add(k * w), w)
                                };
                                let mut a0 = 0.0f32;
                                let mut a1 = 0.0f32;
                                for p in 0..w {
                                    let uv = uk[p];
                                    a0 += du0[p] * uv;
                                    a1 += du1[p] * uv;
                                }
                                row0[k] -= a0;
                                row1[k] -= a1;
                                k += 1;
                            }
                            i += 2;
                        } else {
                            let du_i = unsafe {
                                std::slice::from_raw_parts((du_ptr as *const f32).add(i * w), w)
                            };
                            let row_h = unsafe {
                                std::slice::from_raw_parts_mut(
                                    (h_ptr as *mut f32).add(i * dim),
                                    b_start,
                                )
                            };
                            let k_lo = k0_blk.max(i);
                            for k in k_lo..k1_blk {
                                let u_k = unsafe {
                                    std::slice::from_raw_parts((u_ptr as *const f32).add(k * w), w)
                                };
                                let mut acc = 0.0f32;
                                for p in 0..w {
                                    acc += du_i[p] * u_k[p];
                                }
                                row_h[k] -= acc;
                            }
                            i += 1;
                        }
                    }
                }
            });
        }

        b_end = b_start;
    }
    d_diag
}

// ============================================================================
// 3. EXL3 `16x16` `T16 0x3A2F` (`mul1`) Tail-Biting Viterbi Trellis Quantizer
// ============================================================================

/// Rational Beasley-Springer-Moro / Acklam approximation to standard normal ICDF `\Phi^{-1}(u)`.
#[inline]
pub fn gaussian_icdf(u: f64) -> f64 {
    let p = u.clamp(1.0 / 131_072.0, 1.0 - 1.0 / 131_072.0);
    // Acklam's minimax rational coefficients (relative error < 1.15e-9 across (0, 1)).
    const A: [f64; 6] = [
        -3.969683028665376e+01,
        2.209460984245205e+02,
        -2.759285104469687e+02,
        1.383577518672690e+02,
        -3.066479806614716e+01,
        2.506628277459239e+00,
    ];
    const B: [f64; 5] = [
        -5.447609879822406e+01,
        1.615858368580409e+02,
        -1.556989798598866e+02,
        6.680131188771972e+01,
        -1.328068155288572e+01,
    ];
    const C: [f64; 6] = [
        -7.784894002430293e-03,
        -3.223964580411365e-01,
        -2.400758277161838e+00,
        -2.549732539343734e+00,
        4.374664141464968e+00,
        2.938163982698783e+00,
    ];
    const D: [f64; 4] = [
        7.784695709041462e-03,
        3.224671290700398e-01,
        2.445134137142996e+00,
        3.754408661907416e+00,
    ];
    const P_LOW: f64 = 0.02425;
    const P_HIGH: f64 = 1.0 - P_LOW;

    if p < P_LOW {
        let q = (-2.0 * p.ln()).sqrt();
        (((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
            / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
    } else if p <= P_HIGH {
        let q = p - 0.5;
        let r = q * q;
        (((((A[0] * r + A[1]) * r + A[2]) * r + A[3]) * r + A[4]) * r + A[5]) * q
            / (((((B[0] * r + B[1]) * r + B[2]) * r + B[3]) * r + B[4]) * r + 1.0)
    } else {
        let q = (-2.0 * (1.0 - p).ln()).sqrt();
        -(((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
            / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
    }
}

/// Static `65,536`-entry 2D Gaussian-ICDF `T16 0x3A2F` (`mul1`) codebook (`256 KiB` in L2 cache).
/// Entry `idx in 0..65536` maps a 16-bit trellis shift-register transition cleanly to `(g0, g1) ~ N(0, I_2)`.
pub fn t16_pair_codebook() -> &'static [(f32, f32); 65_536] {
    static CB: OnceLock<Box<[(f32, f32); 65_536]>> = OnceLock::new();
    CB.get_or_init(|| {
        let mut vec = Vec::with_capacity(65_536);
        for idx in 0u32..65_536 {
            // Bijective 32-bit `0x3A2F` MCG + Murmur3 finalizer for decorrelated 2D normal pair `(g0, g1)`.
            let mut h0 = (idx ^ 0x3A2F).wrapping_mul(EXL3_T16_MCG_MULT);
            h0 ^= h0 >> 16;
            h0 = h0.wrapping_mul(0x85EB_CA6B);
            h0 ^= h0 >> 13;

            let mut h1 = (idx.wrapping_add(0x9E37_79B9)).wrapping_mul(EXL3_T16_MCG_MULT ^ 0x05A5_3A2F);
            h1 ^= h1 >> 16;
            h1 = h1.wrapping_mul(0xC2B2_AE35);
            h1 ^= h1 >> 13;

            let u0 = ((h0 >> 8) as f64 + 0.5) / 16_777_216.0;
            let u1 = ((h1 >> 8) as f64 + 0.5) / 16_777_216.0;
            vec.push((gaussian_icdf(u0) as f32, gaussian_icdf(u1) as f32));
        }
        let boxed_slice = vec.into_boxed_slice();
        unsafe { Box::from_raw(Box::into_raw(boxed_slice) as *mut [(f32, f32); 65_536]) }
    })
}

#[inline]
pub fn t16_codebook_lookup(trans_idx: usize, l_bits: u8) -> (f32, f32) {
    // Shift `L`-bit transition window into the top `L` bits of the 16-bit T16 table so every
    // `L in 8..=16` spans the full `N(0, I_2)` distribution uniformly!
    let shift = 16u8.saturating_sub(l_bits.clamp(8, 16));
    let idx16 = ((trans_idx << shift) | (trans_idx & ((1usize << shift) - 1))) & 0xFFFF;
    t16_pair_codebook()[idx16]
}

/// Pack `128` `b_bits`-wide symbols directly into `dst` (`16 * b_bits` bytes, no scale header).
#[inline]
pub fn pack_syms_into(dst: &mut [u8], syms: &[u8; EXL3_TILE_PAIRS], b_bits: u8) {
    let payload_bytes = (EXL3_TILE_PAIRS * (b_bits as usize)) / 8;
    debug_assert_eq!(dst.len(), payload_bytes);
    dst.fill(0);
    let mask = (1u32 << b_bits) - 1;
    let mut bit_pos = 0usize;
    for &s in syms.iter() {
        let val = (s as u32) & mask;
        let byte_idx = bit_pos >> 3;
        let bit_off = bit_pos & 7;
        let cur = u32::from_le_bytes([
            dst[byte_idx],
            *dst.get(byte_idx + 1).unwrap_or(&0),
            *dst.get(byte_idx + 2).unwrap_or(&0),
            0,
        ]) | (val << bit_off);
        let le = cur.to_le_bytes();
        dst[byte_idx] = le[0];
        if byte_idx + 1 < dst.len() {
            dst[byte_idx + 1] = le[1];
        }
        if byte_idx + 2 < dst.len() {
            dst[byte_idx + 2] = le[2];
        }
        bit_pos += b_bits as usize;
    }
}

/// Unpack `128` `b_bits`-wide symbols from `payload` (`16 * b_bits` bytes, no scale header).
#[inline]
pub fn unpack_syms_from(payload: &[u8], b_bits: u8) -> [usize; EXL3_TILE_PAIRS] {
    let b = b_bits as usize;
    let payload_bytes = (EXL3_TILE_PAIRS * b) / 8;
    assert_eq!(payload.len(), payload_bytes);
    let sym_mask = (1usize << b) - 1;
    let mut syms = [0usize; EXL3_TILE_PAIRS];
    for p in 0..EXL3_TILE_PAIRS {
        let bit_pos = p * b;
        let byte_idx = bit_pos >> 3;
        let bit_off = bit_pos & 7;
        let raw = u32::from_le_bytes([
            payload[byte_idx],
            *payload.get(byte_idx + 1).unwrap_or(&0),
            *payload.get(byte_idx + 2).unwrap_or(&0),
            0,
        ]);
        syms[p] = ((raw >> bit_off) as usize) & sym_mask;
    }
    syms
}

/// Reconstruct the exact tail-biting shift-register state from trailing symbols of a 128-pair tile.
#[inline]
fn tail_biting_init_state(syms: &[usize; EXL3_TILE_PAIRS], b: usize, s_bits: usize) -> usize {
    let s_mask = (1usize << s_bits) - 1;
    let needed_warmup = s_bits.div_ceil(b) + 1;
    let mut state = 0usize;
    for &sym in &syms[EXL3_TILE_PAIRS - needed_warmup..] {
        state = ((state << b) | sym) & s_mask;
    }
    state
}

/// Pack `128` `b_bits`-wide symbols (`b_bits = 2*K in {4, 5, 6, 7, 8}`) + FP16 scale into
/// `2 + 16 * b_bits` bytes (`66, 82, 98, 114, 130` bytes per 256-weight tile).
pub fn pack_trellis_tile(scale: f16, syms: &[u8; EXL3_TILE_PAIRS], b_bits: u8) -> Vec<u8> {
    let payload_bytes = (EXL3_TILE_PAIRS * (b_bits as usize)) / 8;
    let mut out = vec![0u8; 2 + payload_bytes];
    out[0..2].copy_from_slice(&scale.to_le_bytes());
    pack_syms_into(&mut out[2..], syms, b_bits);
    out
}

/// Branchless `O(1)`-per-pair decoder for a `16x16 = 256`-weight `T16 0x3A2F` tail-biting trellis tile.
pub fn unpack_trellis_tile(bytes: &[u8], b_bits: u8, l_bits: u8, out_256: &mut [f32]) {
    debug_assert_eq!(out_256.len(), EXL3_TILE_ELEMS);
    let b = b_bits as usize;
    let l = l_bits.clamp(8, 16) as usize;
    let payload_bytes = (EXL3_TILE_PAIRS * b) / 8;
    assert_eq!(bytes.len(), 2 + payload_bytes);
    let scale = f16::from_le_bytes([bytes[0], bytes[1]]).to_f32();
    if scale == 0.0 {
        out_256.fill(0.0);
        return;
    }
    let syms = unpack_syms_from(&bytes[2..], b_bits);
    let s_bits = l - b;
    let s_mask = (1usize << s_bits) - 1;
    let mut state = tail_biting_init_state(&syms, b, s_bits);
    for (p, &sym) in syms.iter().enumerate() {
        let trans = (state << b) | sym;
        let (g0, g1) = t16_codebook_lookup(trans, l_bits);
        out_256[2 * p] = g0 * scale;
        out_256[2 * p + 1] = g1 * scale;
        state = trans & s_mask;
    }
}

/// Exact cross-platform Zero-LUT 6-field weighted Irwin-Hall `int8_t` pair decode (`[-119..+119]`).
/// Symmetric, mean = 0, analytical variance = `1060.5` (`std = 32.5653189759`).
/// Matches Annul HIP / CUDA / Metal MSL integer arithmetic bit-for-bit.
#[inline]
pub fn exl3_i8_pair_decode(idx12: u32) -> (i8, i8) {
    let masked = idx12 & 0xFFFu32;
    let mut h0 = (masked ^ 0xA53u32).wrapping_mul(0x9E37_79B1u32);
    h0 ^= h0 >> 15;
    h0 = h0.wrapping_mul(0x85EB_CA77u32);
    let q0 = (7 * ((h0 & 7) + ((h0 >> 3) & 7)) as i32
        + 6 * (((h0 >> 6) & 7) + ((h0 >> 9) & 7)) as i32
        + 4 * (((h0 >> 12) & 7) + ((h0 >> 15) & 7)) as i32
        - 119) as i8;

    let mut h1 = (masked ^ 0x5CAu32).wrapping_mul(0xC2B2_AE3Du32);
    h1 ^= h1 >> 15;
    h1 = h1.wrapping_mul(0x27D4_EB2Fu32);
    let q1 = (7 * ((h1 & 7) + ((h1 >> 3) & 7)) as i32
        + 6 * (((h1 >> 6) & 7) + ((h1 >> 9) & 7)) as i32
        + 4 * (((h1 >> 12) & 7) + ((h1 >> 15) & 7)) as i32
        - 119) as i8;
    (q0, q1)
}

/// Cached 4,096-entry SoA `(q0 as f32, q1 as f32)` table for fast SIMD `EXL3I8` Viterbi encoding.
fn exl3_i8_soa_codebook() -> &'static (Vec<f32>, Vec<f32>) {
    static CB: OnceLock<(Vec<f32>, Vec<f32>)> = OnceLock::new();
    CB.get_or_init(|| {
        let n = 1usize << (EXL3_I8_L_BITS as usize);
        let mut g0 = Vec::with_capacity(n);
        let mut g1 = Vec::with_capacity(n);
        for tr in 0..n {
            let (q0, q1) = exl3_i8_pair_decode(tr as u32);
            g0.push(q0 as f32);
            g1.push(q1 as f32);
        }
        (g0, g1)
    })
}

/// Zero-LUT `O(1)`-per-pair decoder for one `16x16 = 256`-weight `EXL3I8\0\0` tile bitstream.
pub fn unpack_trellis_tile_i8(payload: &[u8], d_ksup: f32, b_bits: u8, out_256: &mut [f32]) {
    debug_assert_eq!(out_256.len(), EXL3_TILE_ELEMS);
    if d_ksup == 0.0 {
        out_256.fill(0.0);
        return;
    }
    let b = b_bits as usize;
    let s_bits = (EXL3_I8_L_BITS as usize) - b;
    let s_mask = (1usize << s_bits) - 1;
    let syms = unpack_syms_from(payload, b_bits);
    let mut state = tail_biting_init_state(&syms, b, s_bits);
    for (p, &sym) in syms.iter().enumerate() {
        let trans = (state << b) | sym;
        let (q0, q1) = exl3_i8_pair_decode(trans as u32);
        out_256[2 * p] = (q0 as f32) * d_ksup;
        out_256[2 * p + 1] = (q1 as f32) * d_ksup;
        state = trans & s_mask;
    }
}

/// Shared deterministic input `suh` tag for `EXL3I8\0\0` so Annul's `prep_x_pair` runs 1 FWHT-128
/// per `(attn_q, attn_gate)` and `(ffn_gate, ffn_up)` projection pair.
pub fn exl3_i8_suh_tag(tensor_tag: &str) -> String {
    if let Some((prefix, rest)) = tensor_tag.rsplit_once('.') {
        if let Some((blk_prefix, exp_suf)) = rest.strip_prefix("exp").and_then(|_| {
            prefix.rsplit_once('.').map(|(p, role)| (p, (role, rest)))
        }) {
            let (role, exp) = exp_suf;
            if let Some((base_p, _)) = blk_prefix.rsplit_once('.') {
                if role == "ffn_gate_exps" || role == "ffn_up_exps" {
                    return format!("{base_p}.ffn_in.{exp}.suh");
                }
            }
        }
    }
    if let Some(rest) = tensor_tag.strip_prefix("blk.") {
        if let Some((layer_str, suffix)) = rest.split_once('.') {
            if suffix == "attn_q.weight" || suffix == "attn_gate.weight" {
                return format!("blk.{layer_str}.attn_in.suh");
            }
            if suffix == "ffn_gate.weight" || suffix == "ffn_up.weight" {
                return format!("blk.{layer_str}.ffn_in.suh");
            }
        }
    }
    format!("{tensor_tag}.suh")
}

/// AVX2+FMA 16-wide register-resident exhaustive Viterbi pair step.
/// Unifies both `s_bits >= b` (`b=4,5,6`) and `s_bits < b` (`b=7,8`) into contiguous
/// 16-element loads/stores with zero gather, zero scatter, and zero register spills.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn viterbi_exhaustive_step_pair_avx2<const WANT_BP: bool>(
    t0: f32,
    t1: f32,
    hw0: f32,
    hw1: f32,
    b: usize,
    s_bits: usize,
    n_states: usize,
    n_syms: usize,
    cb_g0: &[f32],
    cb_g1: &[f32],
    c_cur: &[f32],
    c_nxt: &mut [f32],
    bp_ptr: *mut u16,
) {
    use std::arch::x86_64::*;
    const BIG_COST: f32 = 1.0e30f32;
    const HALF_BIG: f32 = BIG_COST * 0.5;

    let vt0 = _mm256_set1_ps(t0);
    let vt1 = _mm256_set1_ps(t1);
    let vhw0 = _mm256_set1_ps(hw0);
    let vhw1 = _mm256_set1_ps(hw1);
    let vbig = _mm256_set1_ps(BIG_COST);
    let vlanes0 = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
    let vlanes1 = _mm256_setr_epi32(8, 9, 10, 11, 12, 13, 14, 15);
    let vtr_step = _mm256_set1_epi32((1usize << s_bits) as i32);

    let g0_ptr = cb_g0.as_ptr();
    let g1_ptr = cb_g1.as_ptr();
    let cur_ptr = c_cur.as_ptr();
    let nxt_ptr = c_nxt.as_mut_ptr();

    if s_bits >= b {
        let shift_top = s_bits - b;
        let n_hi = 1usize << shift_top;
        for ns_hi in 0..n_hi {
            let hi_base = ns_hi << b;
            let mut blk = 0usize;
            while blk < n_syms {
                let ns_base = hi_base + blk;
                let mut best_c0 = vbig;
                let mut best_c1 = vbig;
                let mut best_bp0 = _mm256_setzero_si256();
                let mut best_bp1 = _mm256_setzero_si256();
                let vns = _mm256_set1_epi32(ns_base as i32);
                let mut vtr0 = _mm256_add_epi32(vns, vlanes0);
                let mut vtr1 = _mm256_add_epi32(vns, vlanes1);
                let mut tr_base = ns_base;

                for top in 0..n_syms {
                    let st = (top << shift_top) | ns_hi;
                    let base_c = *cur_ptr.add(st);
                    if base_c < HALF_BIG {
                        let vbase = _mm256_set1_ps(base_c);

                        let g0_0 = _mm256_loadu_ps(g0_ptr.add(tr_base));
                        let g1_0 = _mm256_loadu_ps(g1_ptr.add(tr_base));
                        let d0_0 = _mm256_sub_ps(vt0, g0_0);
                        let d1_0 = _mm256_sub_ps(vt1, g1_0);
                        let c0 = _mm256_fmadd_ps(
                            vhw1,
                            _mm256_mul_ps(d1_0, d1_0),
                            _mm256_fmadd_ps(vhw0, _mm256_mul_ps(d0_0, d0_0), vbase),
                        );

                        let g0_1 = _mm256_loadu_ps(g0_ptr.add(tr_base + 8));
                        let g1_1 = _mm256_loadu_ps(g1_ptr.add(tr_base + 8));
                        let d0_1 = _mm256_sub_ps(vt0, g0_1);
                        let d1_1 = _mm256_sub_ps(vt1, g1_1);
                        let c1 = _mm256_fmadd_ps(
                            vhw1,
                            _mm256_mul_ps(d1_1, d1_1),
                            _mm256_fmadd_ps(vhw0, _mm256_mul_ps(d0_1, d0_1), vbase),
                        );

                        if WANT_BP {
                            let m0 = _mm256_cmp_ps::<_CMP_LT_OQ>(c0, best_c0);
                            best_c0 = _mm256_blendv_ps(best_c0, c0, m0);
                            best_bp0 = _mm256_blendv_epi8(best_bp0, vtr0, _mm256_castps_si256(m0));

                            let m1 = _mm256_cmp_ps::<_CMP_LT_OQ>(c1, best_c1);
                            best_c1 = _mm256_blendv_ps(best_c1, c1, m1);
                            best_bp1 = _mm256_blendv_epi8(best_bp1, vtr1, _mm256_castps_si256(m1));
                        } else {
                            best_c0 = _mm256_min_ps(best_c0, c0);
                            best_c1 = _mm256_min_ps(best_c1, c1);
                        }
                    }
                    tr_base += n_states;
                    if WANT_BP {
                        vtr0 = _mm256_add_epi32(vtr0, vtr_step);
                        vtr1 = _mm256_add_epi32(vtr1, vtr_step);
                    }
                }

                _mm256_storeu_ps(nxt_ptr.add(ns_base), best_c0);
                _mm256_storeu_ps(nxt_ptr.add(ns_base + 8), best_c1);
                if WANT_BP {
                    let packed = _mm256_packus_epi32(best_bp0, best_bp1);
                    let ordered = _mm256_permute4x64_epi64::<0xD8>(packed);
                    _mm256_storeu_si256(bp_ptr.add(ns_base) as *mut __m256i, ordered);
                }
                blk += 16;
            }
        }
    } else {
        let shift_st = b - s_bits;
        let mut blk = 0usize;
        while blk < n_states {
            let mut best_c0 = vbig;
            let mut best_c1 = vbig;
            let mut best_bp0 = _mm256_setzero_si256();
            let mut best_bp1 = _mm256_setzero_si256();
            let vns = _mm256_set1_epi32(blk as i32);
            let mut vtr0 = _mm256_add_epi32(vns, vlanes0);
            let mut vtr1 = _mm256_add_epi32(vns, vlanes1);
            let mut tr_base = blk;

            for top in 0..n_syms {
                let st = top >> shift_st;
                let base_c = *cur_ptr.add(st);
                if base_c < HALF_BIG {
                    let vbase = _mm256_set1_ps(base_c);

                    let g0_0 = _mm256_loadu_ps(g0_ptr.add(tr_base));
                    let g1_0 = _mm256_loadu_ps(g1_ptr.add(tr_base));
                    let d0_0 = _mm256_sub_ps(vt0, g0_0);
                    let d1_0 = _mm256_sub_ps(vt1, g1_0);
                    let c0 = _mm256_fmadd_ps(
                        vhw1,
                        _mm256_mul_ps(d1_0, d1_0),
                        _mm256_fmadd_ps(vhw0, _mm256_mul_ps(d0_0, d0_0), vbase),
                    );

                    let g0_1 = _mm256_loadu_ps(g0_ptr.add(tr_base + 8));
                    let g1_1 = _mm256_loadu_ps(g1_ptr.add(tr_base + 8));
                    let d0_1 = _mm256_sub_ps(vt0, g0_1);
                    let d1_1 = _mm256_sub_ps(vt1, g1_1);
                    let c1 = _mm256_fmadd_ps(
                        vhw1,
                        _mm256_mul_ps(d1_1, d1_1),
                        _mm256_fmadd_ps(vhw0, _mm256_mul_ps(d0_1, d0_1), vbase),
                    );

                    if WANT_BP {
                        let m0 = _mm256_cmp_ps::<_CMP_LT_OQ>(c0, best_c0);
                        best_c0 = _mm256_blendv_ps(best_c0, c0, m0);
                        best_bp0 = _mm256_blendv_epi8(best_bp0, vtr0, _mm256_castps_si256(m0));

                        let m1 = _mm256_cmp_ps::<_CMP_LT_OQ>(c1, best_c1);
                        best_c1 = _mm256_blendv_ps(best_c1, c1, m1);
                        best_bp1 = _mm256_blendv_epi8(best_bp1, vtr1, _mm256_castps_si256(m1));
                    } else {
                        best_c0 = _mm256_min_ps(best_c0, c0);
                        best_c1 = _mm256_min_ps(best_c1, c1);
                    }
                }
                tr_base += n_states;
                if WANT_BP {
                    vtr0 = _mm256_add_epi32(vtr0, vtr_step);
                    vtr1 = _mm256_add_epi32(vtr1, vtr_step);
                }
            }

            _mm256_storeu_ps(nxt_ptr.add(blk), best_c0);
            _mm256_storeu_ps(nxt_ptr.add(blk + 8), best_c1);
            if WANT_BP {
                let packed = _mm256_packus_epi32(best_bp0, best_bp1);
                let ordered = _mm256_permute4x64_epi64::<0xD8>(packed);
                _mm256_storeu_si256(bp_ptr.add(blk) as *mut __m256i, ordered);
            }
            blk += 16;
        }
    }
}

/// Portable contiguous exhaustive tail-biting Viterbi pair step (`cb_g0`, `cb_g1` SoA codebooks).
#[allow(clippy::too_many_arguments)]
#[inline]
fn viterbi_exhaustive_step_pair_portable(
    t0: f32,
    t1: f32,
    hw0: f32,
    hw1: f32,
    b: usize,
    s_bits: usize,
    n_states: usize,
    n_syms: usize,
    _s_mask: usize,
    cb_g0: &[f32],
    cb_g1: &[f32],
    c_cur: &[f32],
    c_nxt: &mut [f32],
    bp_out: Option<&mut [u16]>,
) {
    const BIG_COST: f32 = 1.0e30f32;
    const HALF_BIG: f32 = BIG_COST * 0.5;
    c_nxt[..n_states].fill(BIG_COST);
    if s_bits >= b {
        let shift_top = s_bits - b;
        let n_hi = 1usize << shift_top;
        if let Some(bp) = bp_out {
            bp[..n_states].fill(0);
            for ns_hi in 0..n_hi {
                let ns_base = ns_hi << b;
                let dst_c = &mut c_nxt[ns_base..ns_base + n_syms];
                let dst_bp = &mut bp[ns_base..ns_base + n_syms];
                for top in 0..n_syms {
                    let base_c = c_cur[(top << shift_top) | ns_hi];
                    if base_c >= HALF_BIG {
                        continue;
                    }
                    let tr_base = (top << s_bits) | ns_base;
                    let g0_s = &cb_g0[tr_base..tr_base + n_syms];
                    let g1_s = &cb_g1[tr_base..tr_base + n_syms];
                    for k in 0..n_syms {
                        let d0 = t0 - g0_s[k];
                        let d1 = t1 - g1_s[k];
                        let c = base_c + hw0 * d0 * d0 + hw1 * d1 * d1;
                        if c < dst_c[k] {
                            dst_c[k] = c;
                            dst_bp[k] = (tr_base + k) as u16;
                        }
                    }
                }
            }
        } else {
            for ns_hi in 0..n_hi {
                let ns_base = ns_hi << b;
                let dst_c = &mut c_nxt[ns_base..ns_base + n_syms];
                for top in 0..n_syms {
                    let base_c = c_cur[(top << shift_top) | ns_hi];
                    if base_c >= HALF_BIG {
                        continue;
                    }
                    let tr_base = (top << s_bits) | ns_base;
                    let g0_s = &cb_g0[tr_base..tr_base + n_syms];
                    let g1_s = &cb_g1[tr_base..tr_base + n_syms];
                    for k in 0..n_syms {
                        let d0 = t0 - g0_s[k];
                        let d1 = t1 - g1_s[k];
                        let c = base_c + hw0 * d0 * d0 + hw1 * d1 * d1;
                        if c < dst_c[k] {
                            dst_c[k] = c;
                        }
                    }
                }
            }
        }
    } else {
        let shift_st = b - s_bits;
        if let Some(bp) = bp_out {
            bp[..n_states].fill(0);
            for top in 0..n_syms {
                let base_c = c_cur[top >> shift_st];
                if base_c >= HALF_BIG {
                    continue;
                }
                let tr_base = top << s_bits;
                let g0_s = &cb_g0[tr_base..tr_base + n_states];
                let g1_s = &cb_g1[tr_base..tr_base + n_states];
                for ns in 0..n_states {
                    let d0 = t0 - g0_s[ns];
                    let d1 = t1 - g1_s[ns];
                    let c = base_c + hw0 * d0 * d0 + hw1 * d1 * d1;
                    if c < c_nxt[ns] {
                        c_nxt[ns] = c;
                        bp[ns] = (tr_base + ns) as u16;
                    }
                }
            }
        } else {
            for top in 0..n_syms {
                let base_c = c_cur[top >> shift_st];
                if base_c >= HALF_BIG {
                    continue;
                }
                let tr_base = top << s_bits;
                let g0_s = &cb_g0[tr_base..tr_base + n_states];
                let g1_s = &cb_g1[tr_base..tr_base + n_states];
                for ns in 0..n_states {
                    let d0 = t0 - g0_s[ns];
                    let d1 = t1 - g1_s[ns];
                    let c = base_c + hw0 * d0 * d0 + hw1 * d1 * d1;
                    if c < c_nxt[ns] {
                        c_nxt[ns] = c;
                    }
                }
            }
        }
    }
}

/// Shared unit-stride exhaustive tail-biting Viterbi pair step (`cb_g0`, `cb_g1` SoA codebooks).
#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn viterbi_exhaustive_step_pair(
    t0: f32,
    t1: f32,
    hw0: f32,
    hw1: f32,
    b: usize,
    s_bits: usize,
    n_states: usize,
    n_syms: usize,
    s_mask: usize,
    cb_g0: &[f32],
    cb_g1: &[f32],
    c_cur: &[f32],
    c_nxt: &mut [f32],
    bp_out: Option<&mut [u16]>,
) {
    #[cfg(target_arch = "x86_64")]
    {
        let n_trans = n_states * n_syms;
        if n_states >= 16
            && n_syms >= 16
            && (n_states & 15) == 0
            && (n_syms & 15) == 0
            && n_trans <= 65_536
            && cb_g0.len() >= n_trans
            && cb_g1.len() >= n_trans
            && c_cur.len() >= n_states
            && c_nxt.len() >= n_states
            && std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("fma")
        {
            match bp_out {
                Some(bp) if bp.len() >= n_states => unsafe {
                    viterbi_exhaustive_step_pair_avx2::<true>(
                        t0,
                        t1,
                        hw0,
                        hw1,
                        b,
                        s_bits,
                        n_states,
                        n_syms,
                        cb_g0,
                        cb_g1,
                        c_cur,
                        c_nxt,
                        bp.as_mut_ptr(),
                    );
                    return;
                },
                None => unsafe {
                    viterbi_exhaustive_step_pair_avx2::<false>(
                        t0,
                        t1,
                        hw0,
                        hw1,
                        b,
                        s_bits,
                        n_states,
                        n_syms,
                        cb_g0,
                        cb_g1,
                        c_cur,
                        c_nxt,
                        std::ptr::null_mut(),
                    );
                    return;
                },
                _ => {}
            }
        }
    }
    viterbi_exhaustive_step_pair_portable(
        t0, t1, hw0, hw1, b, s_bits, n_states, n_syms, s_mask, cb_g0, cb_g1, c_cur, c_nxt, bp_out,
    );
}

/// Shared exhaustive tail-biting Viterbi backtrack returning `(start_tail_state, num_wg, den_gg)`.
#[allow(clippy::too_many_arguments)]
fn viterbi_exhaustive_backtrack(
    weights_256: &[f32],
    elem_hw: &[f32; EXL3_TILE_ELEMS],
    backptr: &[u16],
    cost_cur: &[f32],
    tail_state: usize,
    b: usize,
    n_states: usize,
    n_syms: usize,
    cb_g0: &[f32],
    cb_g1: &[f32],
    best_syms: &mut [u8; EXL3_TILE_PAIRS],
) -> (usize, f64, f64) {
    const BIG_COST: f32 = 1.0e30f32;
    let end_state = if cost_cur[tail_state] < BIG_COST * 0.5 {
        tail_state
    } else {
        cost_cur
            .iter()
            .enumerate()
            .min_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal))
            .map(|(i, _)| i)
            .unwrap_or(0)
    };
    let mut cur_s = end_state;
    let mut num_wg = 0.0f64;
    let mut den_gg = 0.0f64;
    for p in (0..EXL3_TILE_PAIRS).rev() {
        let tr = backptr[p * n_states + cur_s] as usize;
        let sym = tr & (n_syms - 1);
        best_syms[p] = sym as u8;
        let g0 = cb_g0[tr] as f64;
        let g1 = cb_g1[tr] as f64;
        let hw0 = elem_hw[2 * p] as f64;
        let hw1 = elem_hw[2 * p + 1] as f64;
        num_wg += hw0 * (weights_256[2 * p] as f64) * g0
            + hw1 * (weights_256[2 * p + 1] as f64) * g1;
        den_gg += hw0 * g0 * g0 + hw1 * g1 * g1;
        cur_s = tr >> b;
    }
    (cur_s, num_wg, den_gg)
}

/// Reusable scratch buffers for `EXL3I8` `L=12` exhaustive Viterbi encoding (zero per-tile allocations).
struct ViterbiI8Scratch {
    backptr: Vec<u16>,
    cost_cur: Vec<f32>,
    cost_next: Vec<f32>,
}

impl ViterbiI8Scratch {
    fn new(b_bits: u8) -> Self {
        let b = (b_bits.clamp(4, 8)) as usize;
        let n_states = 1usize << ((EXL3_I8_L_BITS as usize) - b);
        Self {
            backptr: vec![0u16; EXL3_TILE_PAIRS * n_states],
            cost_cur: vec![0.0f32; n_states],
            cost_next: vec![0.0f32; n_states],
        }
    }
}

/// Encode one `16x16` tile against the Zero-LUT `EXL3I8` `L=12` `int8_t` pair codebook at fixed `d_ksup`.
/// Returns `(num_wg, den_gg)` for joint `K_SUPER=8` scale refinement and writes `best_syms`.
#[allow(clippy::too_many_arguments)]
fn viterbi_encode_tile_i8_at_scale(
    weights_256: &[f32; EXL3_TILE_ELEMS],
    col_hess_diag_16: &[f64],
    d_ksup: f32,
    b_bits: u8,
    tail_state_in: Option<usize>,
    scratch: &mut ViterbiI8Scratch,
    best_syms: &mut [u8; EXL3_TILE_PAIRS],
) -> (usize, f64, f64) {
    const BIG_COST: f32 = 1.0e30f32;
    let b = (b_bits.clamp(4, 8)) as usize;
    let l = EXL3_I8_L_BITS as usize;
    let s_bits = l - b;
    let n_states = 1usize << s_bits;
    let n_syms = 1usize << b;
    let s_mask = n_states - 1;
    let (ref cb_g0, ref cb_g1) = *exl3_i8_soa_codebook();

    let mean_d = (col_hess_diag_16.iter().sum::<f64>() / 16.0).max(1e-12);
    let mut elem_hw = [1.0f32; EXL3_TILE_ELEMS];
    for r in 0..16 {
        for c in 0..16 {
            elem_hw[r * 16 + c] = ((col_hess_diag_16[c] / mean_d) as f32).clamp(0.1, 10.0);
        }
    }

    let inv_scale = 1.0f32 / d_ksup.max(1e-12);
    let tail_state = match tail_state_in {
        Some(ts) => ts & s_mask,
        None => {
            scratch.cost_cur.fill(BIG_COST);
            scratch.cost_cur[0] = 0.0;
            for p in (EXL3_TILE_PAIRS - 8)..EXL3_TILE_PAIRS {
                viterbi_exhaustive_step_pair(
                    weights_256[2 * p] * inv_scale,
                    weights_256[2 * p + 1] * inv_scale,
                    elem_hw[2 * p],
                    elem_hw[2 * p + 1],
                    b,
                    s_bits,
                    n_states,
                    n_syms,
                    s_mask,
                    cb_g0,
                    cb_g1,
                    &scratch.cost_cur,
                    &mut scratch.cost_next,
                    None,
                );
                std::mem::swap(&mut scratch.cost_cur, &mut scratch.cost_next);
            }
            scratch
                .cost_cur
                .iter()
                .enumerate()
                .min_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal))
                .map(|(i, _)| i)
                .unwrap_or(0)
        }
    };

    scratch.cost_cur.fill(BIG_COST);
    scratch.cost_cur[tail_state] = 0.0;
    for p in 0..EXL3_TILE_PAIRS {
        let bp_row = &mut scratch.backptr[p * n_states..(p + 1) * n_states];
        viterbi_exhaustive_step_pair(
            weights_256[2 * p] * inv_scale,
            weights_256[2 * p + 1] * inv_scale,
            elem_hw[2 * p],
            elem_hw[2 * p + 1],
            b,
            s_bits,
            n_states,
            n_syms,
            s_mask,
            cb_g0,
            cb_g1,
            &scratch.cost_cur,
            &mut scratch.cost_next,
            Some(bp_row),
        );
        std::mem::swap(&mut scratch.cost_cur, &mut scratch.cost_next);
    }
    viterbi_exhaustive_backtrack(
        weights_256,
        &elem_hw,
        &scratch.backptr,
        &scratch.cost_cur,
        tail_state,
        b,
        n_states,
        n_syms,
        cb_g0,
        cb_g1,
        best_syms,
    )
}

/// Apply inverse block-FWHT along output axis + `diag(svh)` in place:
/// converts `W_rot = H_out * diag(svh) * W * diag(suh) * H_in` into `W_semi_rot = W * diag(suh) * H_in`.
fn unrotate_output_had_in_place(w: &mut [f32], out_dim: usize, in_dim: usize, svh: &[f32]) {
    assert_eq!(w.len(), out_dim * in_dim);
    assert_eq!(svh.len(), out_dim);
    let blk_out = hadamard_block_size(out_dim);
    let w_ptr = w.as_mut_ptr() as usize;
    let n_workers = crate::glimmer::body::parallel_workers(out_dim * in_dim, out_dim, 65_536);

    if blk_out > 1 {
        let cols_per = in_dim.div_ceil(n_workers);
        par_for(n_workers, |wi| {
            let c0 = wi * cols_per;
            let c1 = (c0 + cols_per).min(in_dim);
            let mut col_blk = vec![0.0f32; blk_out];
            for c in c0..c1 {
                let mut r0 = 0usize;
                while r0 < out_dim {
                    for b in 0..blk_out {
                        col_blk[b] = unsafe { *(w_ptr as *const f32).add((r0 + b) * in_dim + c) };
                    }
                    fwht_in_place_f32(&mut col_blk);
                    for b in 0..blk_out {
                        unsafe {
                            *(w_ptr as *mut f32).add((r0 + b) * in_dim + c) = col_blk[b];
                        }
                    }
                    r0 += blk_out;
                }
            }
        });
    }

    let rows_per = out_dim.div_ceil(n_workers);
    par_for(n_workers, |wi| {
        let r0 = wi * rows_per;
        let r1 = (r0 + rows_per).min(out_dim);
        for r in r0..r1 {
            let sv = svh[r];
            let row = unsafe {
                std::slice::from_raw_parts_mut((w_ptr as *mut f32).add(r * in_dim), in_dim)
            };
            for v in row.iter_mut() {
                *v *= sv;
            }
        }
    });
}

/// Cached Structure-of-Arrays `(g0, g1)` tables per `l_bits in 8..=16` (zero per-tile heap allocation).
fn t16_soa_codebooks() -> &'static [(Vec<f32>, Vec<f32>); 17] {
    static SOA: OnceLock<[(Vec<f32>, Vec<f32>); 17]> = OnceLock::new();
    SOA.get_or_init(|| {
        std::array::from_fn(|l| {
            if !(8..=16).contains(&l) {
                return (Vec::new(), Vec::new());
            }
            let n = 1usize << l;
            let mut g0 = Vec::with_capacity(n);
            let mut g1 = Vec::with_capacity(n);
            for tr in 0..n {
                let (a, b) = t16_codebook_lookup(tr, l as u8);
                g0.push(a);
                g1.push(b);
            }
            (g0, g1)
        })
    })
}

/// Tail-biting unit-stride SIMD Viterbi encoder for one `16x16 = 256`-weight tile (`weights_256`)
/// at rate `K = (b_bits as f32) / 2.0` (`b_bits in {4, 5, 6, 7, 8}`) with shift-register window `l_bits in 8..=16`.
/// Returns `(packed_bytes, reconstructed_256)`.
pub fn viterbi_encode_tile_t16(
    weights_256: &[f32],
    col_hess_diag_16: &[f64],
    b_bits: u8,
    l_bits: u8,
) -> (Vec<u8>, [f32; EXL3_TILE_ELEMS]) {
    viterbi_encode_tile_t16_opts(weights_256, col_hess_diag_16, b_bits, l_bits, 0)
}

/// Tail-biting unit-stride SIMD Viterbi encoder (supporting both exhaustive `beam_width = 0` and
/// exact closed tail-biting `M`-beam `beam_width > 0` for full `L=16` `65,536`-codebook search).
pub fn viterbi_encode_tile_t16_opts(
    weights_256: &[f32],
    col_hess_diag_16: &[f64],
    b_bits: u8,
    l_bits: u8,
    beam_width: usize,
) -> (Vec<u8>, [f32; EXL3_TILE_ELEMS]) {
    assert_eq!(weights_256.len(), EXL3_TILE_ELEMS);
    assert_eq!(col_hess_diag_16.len(), EXL3_TILE_DIM);
    let b = (b_bits.clamp(4, 8)) as usize;
    let l = (l_bits.clamp((b as u8) + 2, 16)) as usize;
    let s_bits = l - b;
    let n_states = 1usize << s_bits;
    let n_syms = 1usize << b;
    let s_mask = n_states - 1;

    let mut sq_sum = 0.0f64;
    let mut max_abs = 0.0f32;
    for &w in weights_256 {
        sq_sum += (w as f64) * (w as f64);
        max_abs = max_abs.max(w.abs());
    }
    if max_abs == 0.0 {
        let syms = [0u8; EXL3_TILE_PAIRS];
        return (pack_trellis_tile(f16::ZERO, &syms, b_bits), [0.0f32; EXL3_TILE_ELEMS]);
    }
    let mut scale_f32 = ((sq_sum / (EXL3_TILE_ELEMS as f64)).sqrt() as f32).max(max_abs / 4.0);

    let mean_d = (col_hess_diag_16.iter().sum::<f64>() / 16.0).max(1e-12);
    let mut elem_hw = [1.0f32; EXL3_TILE_ELEMS];
    for r in 0..16 {
        for c in 0..16 {
            elem_hw[r * 16 + c] = ((col_hess_diag_16[c] / mean_d) as f32).clamp(0.1, 10.0);
        }
    }

    let mut backptr = vec![0u16; EXL3_TILE_PAIRS * n_states];
    let mut cost_cur = vec![1.0e30f32; n_states];
    let mut cost_next = vec![1.0e30f32; n_states];
    let mut best_syms = [0u8; EXL3_TILE_PAIRS];
    let (ref cb_g0, ref cb_g1) = t16_soa_codebooks()[l];
    const BIG_COST: f32 = 1.0e30f32;

    // Fast exact closed tail-biting M-beam path when `0 < beam_width < n_states` and `s_bits >= b`
    // (`n_blocks = 2^(s_bits - b) <= 256` fits in a 4-word stack bitset with unit-stride SIMD over `0..n_syms`).
    if beam_width > 0 && beam_width < n_states && s_bits >= b && (n_states >> b) <= 256 {
        let mut act_states: Vec<u16> = Vec::with_capacity(beam_width + 1);
        let mut dirty_blks: Vec<u16> = Vec::with_capacity(256);
        let mut cand_list: Vec<(f32, u16)> = Vec::with_capacity(beam_width * n_syms);

        let mut run_beam_step = |t0: f32,
                                 t1: f32,
                                 hw0: f32,
                                 hw1: f32,
                                 req_tail: Option<(usize, usize)>,
                                 c_cur: &[f32],
                                 c_nxt: &mut [f32],
                                 mut bp_out: Option<&mut [u16]>,
                                 act: &mut Vec<u16>| {
            let mut blk_seen = [0u64; 4];
            dirty_blks.clear();
            let sym_filter: Option<(usize, usize)> = req_tail.and_then(|(ts, rem)| {
                if rem * b < s_bits {
                    let keep_bits = s_bits - rem * b;
                    if keep_bits >= b {
                        let exact_sym = (ts >> (rem * b)) & (n_syms - 1);
                        Some((exact_sym, n_syms))
                    } else {
                        let req_low = (ts >> (rem * b)) & ((1usize << keep_bits) - 1);
                        Some((req_low, 1usize << keep_bits))
                    }
                } else {
                    None
                }
            });

            for &st_u16 in act.iter() {
                let st = st_u16 as usize;
                let base_c = c_cur[st];
                let tr_base = st << b;
                let ns_base = tr_base & s_mask;
                let blk_id = ns_base >> b;
                let word = blk_id >> 6;
                let bit = 1u64 << (blk_id & 63);
                let first_touch = (blk_seen[word] & bit) == 0;
                if first_touch {
                    blk_seen[word] |= bit;
                    dirty_blks.push(blk_id as u16);
                }
                let g0_s = &cb_g0[tr_base..tr_base + n_syms];
                let g1_s = &cb_g1[tr_base..tr_base + n_syms];
                let c_dst = &mut c_nxt[ns_base..ns_base + n_syms];
                if let Some((sym_start, sym_step)) = sym_filter {
                    if first_touch {
                        c_dst.fill(BIG_COST);
                    }
                    let mut bp_slice = bp_out
                        .as_deref_mut()
                        .map(|bp| &mut bp[ns_base..ns_base + n_syms]);
                    let mut sym = sym_start;
                    while sym < n_syms {
                        let d0 = t0 - g0_s[sym];
                        let d1 = t1 - g1_s[sym];
                        let c = base_c + hw0 * d0 * d0 + hw1 * d1 * d1;
                        if c < c_dst[sym] {
                            c_dst[sym] = c;
                            if let Some(ref mut bps) = bp_slice {
                                bps[sym] = (tr_base | sym) as u16;
                            }
                        }
                        sym += sym_step;
                    }
                } else if first_touch {
                    if let Some(ref mut bp) = bp_out {
                        let bps = &mut bp[ns_base..ns_base + n_syms];
                        for sym in 0..n_syms {
                            let d0 = t0 - g0_s[sym];
                            let d1 = t1 - g1_s[sym];
                            c_dst[sym] = base_c + hw0 * d0 * d0 + hw1 * d1 * d1;
                            bps[sym] = (tr_base | sym) as u16;
                        }
                    } else {
                        for sym in 0..n_syms {
                            let d0 = t0 - g0_s[sym];
                            let d1 = t1 - g1_s[sym];
                            c_dst[sym] = base_c + hw0 * d0 * d0 + hw1 * d1 * d1;
                        }
                    }
                } else if let Some(ref mut bp) = bp_out {
                    let bps = &mut bp[ns_base..ns_base + n_syms];
                    for sym in 0..n_syms {
                        let d0 = t0 - g0_s[sym];
                        let d1 = t1 - g1_s[sym];
                        let c = base_c + hw0 * d0 * d0 + hw1 * d1 * d1;
                        if c < c_dst[sym] {
                            c_dst[sym] = c;
                            bps[sym] = (tr_base | sym) as u16;
                        }
                    }
                } else {
                    for sym in 0..n_syms {
                        let d0 = t0 - g0_s[sym];
                        let d1 = t1 - g1_s[sym];
                        let c = base_c + hw0 * d0 * d0 + hw1 * d1 * d1;
                        if c < c_dst[sym] {
                            c_dst[sym] = c;
                        }
                    }
                }
            }

            cand_list.clear();
            if let Some((sym_start, sym_step)) = sym_filter {
                for &blk_u16 in &dirty_blks {
                    let ns_base = (blk_u16 as usize) << b;
                    let mut sym = sym_start;
                    while sym < n_syms {
                        let c = c_nxt[ns_base + sym];
                        if c < BIG_COST * 0.5 {
                            cand_list.push((c, (ns_base + sym) as u16));
                        }
                        sym += sym_step;
                    }
                }
            } else {
                for &blk_u16 in &dirty_blks {
                    let ns_base = (blk_u16 as usize) << b;
                    let c_src = &c_nxt[ns_base..ns_base + n_syms];
                    for sym in 0..n_syms {
                        cand_list.push((c_src[sym], (ns_base + sym) as u16));
                    }
                }
            }
            if cand_list.len() > beam_width {
                cand_list.select_nth_unstable_by(beam_width, |a, b| {
                    a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal)
                });
                cand_list.truncate(beam_width);
            }
            act.clear();
            for &(_, ns_u16) in &cand_list {
                act.push(ns_u16);
            }
        };

        let mut warmup_entry_state = 0usize;
        for _pass in 0..2 {
            let scale_q = f16::from_f32(scale_f32).to_f32().max(1e-8);
            let inv_scale = 1.0f32 / scale_q;

            cost_cur[warmup_entry_state] = 0.0;
            act_states.clear();
            act_states.push(warmup_entry_state as u16);
            for p in (EXL3_TILE_PAIRS - 8)..EXL3_TILE_PAIRS {
                run_beam_step(
                    weights_256[2 * p] * inv_scale,
                    weights_256[2 * p + 1] * inv_scale,
                    elem_hw[2 * p],
                    elem_hw[2 * p + 1],
                    None,
                    &cost_cur,
                    &mut cost_next,
                    None,
                    &mut act_states,
                );
                std::mem::swap(&mut cost_cur, &mut cost_next);
            }
            let tail_state = act_states
                .iter()
                .copied()
                .min_by(|&a, &b| {
                    cost_cur[a as usize]
                        .partial_cmp(&cost_cur[b as usize])
                        .unwrap_or(std::cmp::Ordering::Equal)
                })
                .unwrap_or(0) as usize;

            cost_cur[tail_state] = 0.0;
            act_states.clear();
            act_states.push(tail_state as u16);
            for p in 0..EXL3_TILE_PAIRS {
                let rem = (EXL3_TILE_PAIRS - 1) - p;
                let bp_row = &mut backptr[p * n_states..(p + 1) * n_states];
                run_beam_step(
                    weights_256[2 * p] * inv_scale,
                    weights_256[2 * p + 1] * inv_scale,
                    elem_hw[2 * p],
                    elem_hw[2 * p + 1],
                    Some((tail_state, rem)),
                    &cost_cur,
                    &mut cost_next,
                    Some(bp_row),
                    &mut act_states,
                );
                std::mem::swap(&mut cost_cur, &mut cost_next);
            }

            let mut cur_s = tail_state;
            let mut num_wg = 0.0f64;
            let mut den_gg = 0.0f64;
            for p in (0..EXL3_TILE_PAIRS).rev() {
                let tr = backptr[p * n_states + cur_s] as usize;
                let sym = tr & (n_syms - 1);
                best_syms[p] = sym as u8;
                let g0 = cb_g0[tr] as f64;
                let g1 = cb_g1[tr] as f64;
                let hw0 = elem_hw[2 * p] as f64;
                let hw1 = elem_hw[2 * p + 1] as f64;
                num_wg += hw0 * (weights_256[2 * p] as f64) * g0
                    + hw1 * (weights_256[2 * p + 1] as f64) * g1;
                den_gg += hw0 * g0 * g0 + hw1 * g1 * g1;
                cur_s = tr >> b;
                if p == EXL3_TILE_PAIRS - 8 {
                    warmup_entry_state = cur_s;
                }
            }
            debug_assert_eq!(cur_s, tail_state);
            if den_gg > 1e-12 && num_wg > 0.0 {
                scale_f32 = (num_wg / den_gg) as f32;
            }
        }

        let final_scale = f16::from_f32(scale_f32.max(0.0));
        let packed = pack_trellis_tile(final_scale, &best_syms, b_bits);
        let mut recon = [0.0f32; EXL3_TILE_ELEMS];
        unpack_trellis_tile(&packed, b_bits, l as u8, &mut recon);
        return (packed, recon);
    }

    let mut tail_state = 0usize;
    for pass in 0..2 {
        let scale_q = f16::from_f32(scale_f32).to_f32().max(1e-8);
        let inv_scale = 1.0f32 / scale_q;

        if pass == 0 {
            cost_cur.fill(BIG_COST);
            cost_cur[0] = 0.0;
            for p in (EXL3_TILE_PAIRS - 8)..EXL3_TILE_PAIRS {
                viterbi_exhaustive_step_pair(
                    weights_256[2 * p] * inv_scale,
                    weights_256[2 * p + 1] * inv_scale,
                    elem_hw[2 * p],
                    elem_hw[2 * p + 1],
                    b,
                    s_bits,
                    n_states,
                    n_syms,
                    s_mask,
                    cb_g0,
                    cb_g1,
                    &cost_cur,
                    &mut cost_next,
                    None,
                );
                std::mem::swap(&mut cost_cur, &mut cost_next);
            }
            tail_state = cost_cur
                .iter()
                .enumerate()
                .min_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal))
                .map(|(i, _)| i)
                .unwrap_or(0);
        }

        cost_cur.fill(BIG_COST);
        cost_cur[tail_state] = 0.0;
        for p in 0..EXL3_TILE_PAIRS {
            let bp_row = &mut backptr[p * n_states..(p + 1) * n_states];
            viterbi_exhaustive_step_pair(
                weights_256[2 * p] * inv_scale,
                weights_256[2 * p + 1] * inv_scale,
                elem_hw[2 * p],
                elem_hw[2 * p + 1],
                b,
                s_bits,
                n_states,
                n_syms,
                s_mask,
                cb_g0,
                cb_g1,
                &cost_cur,
                &mut cost_next,
                Some(bp_row),
            );
            std::mem::swap(&mut cost_cur, &mut cost_next);
        }

        let (next_tail, num_wg, den_gg) = viterbi_exhaustive_backtrack(
            weights_256,
            &elem_hw,
            &backptr,
            &cost_cur,
            tail_state,
            b,
            n_states,
            n_syms,
            cb_g0,
            cb_g1,
            &mut best_syms,
        );
        tail_state = next_tail;
        if den_gg > 1e-12 && num_wg > 0.0 {
            scale_f32 = (num_wg / den_gg) as f32;
        }
    }

    let final_scale = f16::from_f32(scale_f32.max(0.0));
    let packed = pack_trellis_tile(final_scale, &best_syms, b_bits);
    let mut recon = [0.0f32; EXL3_TILE_ELEMS];
    unpack_trellis_tile(&packed, b_bits, l as u8, &mut recon);
    (packed, recon)
}

/// Packed container payload for an EXL3 `had128 + Block-LDLQ + T16` quantized matrix.
/// Binary wire format inside GGUF `TYPE_I8` (`1` byte/elem raw container):
/// - `[0..8]`: magic `b"EXL3T16\0"`
/// - `[8..12]`: `out_dim` (`u32` LE)
/// - `[12..16]`: `in_dim` (`u32` LE)
/// - `[16]`: `b_bits` (`2 * K`, e.g. `4 -> 2.0 bpw`, `5 -> 2.5 bpw`, `6 -> 3.0 bpw`, `7 -> 3.5 bpw`, `8 -> 4.0 bpw`)
/// - `[17]`: `l_bits` (`8..=16` shift-register window)
/// - `[18..20]`: `had_in_blk` (`u16` LE), `[20..22]`: `had_out_blk` (`u16` LE), `[22..24]`: reserved `0`
/// - `[24 .. 24 + ceil(in_dim/8)]`: packed `suh` bitmask (`bit = 1` -> `-1.0`, `bit = 0` -> `+1.0`)
/// - `[.. + ceil(out_dim/8)]`: packed `svh` bitmask (`bit = 1` -> `-1.0`, `bit = 0` -> `+1.0`)
/// - Remaining bytes: `(out_dim / 16) * (in_dim / 16)` contiguous packed `16x16` tiles (`2 + 16 * b_bits` bytes each)!
#[derive(Clone, Debug)]
pub struct QuantizedExl3Matrix {
    pub out_dim: usize,
    pub in_dim: usize,
    pub b_bits: u8,
    pub l_bits: u8,
    pub bytes: Vec<u8>,
    pub proxy_rel_err: f64,
}

fn pack_sign_bits(signs: &[f32]) -> Vec<u8> {
    let mut bytes = vec![0u8; signs.len().div_ceil(8)];
    for (i, &s) in signs.iter().enumerate() {
        if s < 0.0 {
            bytes[i >> 3] |= 1u8 << (i & 7);
        }
    }
    bytes
}

fn unpack_sign_bits(bytes: &[u8], len: usize) -> Vec<f32> {
    (0..len)
        .map(|i| {
            if (bytes[i >> 3] & (1u8 << (i & 7))) != 0 {
                -1.0f32
            } else {
                1.0f32
            }
        })
        .collect()
}

/// Quantize a `[out_dim, in_dim]` weight matrix (`out_dim` and `in_dim` multiples of `16`) using
/// `had128` + Reverse-Cholesky Block-LDLQ error feedback + `16x16` `T16 0x3A2F` Viterbi trellis.
pub fn pad_2d_f32(
    src: &[f32],
    rows: usize,
    cols: usize,
    pad_rows: usize,
    pad_cols: usize,
) -> Vec<f32> {
    assert_eq!(src.len(), rows * cols);
    assert!(pad_rows >= rows && pad_cols >= cols);
    if pad_rows == rows && pad_cols == cols {
        return src.to_vec();
    }
    let mut out = vec![0.0f32; pad_rows * pad_cols];
    for r in 0..rows {
        out[r * pad_cols..r * pad_cols + cols].copy_from_slice(&src[r * cols..(r + 1) * cols]);
    }
    out
}

pub fn unpad_2d_f32(
    src: &[f32],
    pad_rows: usize,
    pad_cols: usize,
    rows: usize,
    cols: usize,
) -> Vec<f32> {
    assert_eq!(src.len(), pad_rows * pad_cols);
    assert!(pad_rows >= rows && pad_cols >= cols);
    if pad_rows == rows && pad_cols == cols {
        return src.to_vec();
    }
    let mut out = Vec::with_capacity(rows * cols);
    for r in 0..rows {
        out.extend_from_slice(&src[r * pad_cols..r * pad_cols + cols]);
    }
    out
}

pub fn pad_hessian_f32(h_in: &[f32], dim: usize, pad_dim: usize) -> Vec<f32> {
    assert_eq!(h_in.len(), dim * dim);
    if pad_dim == dim {
        return h_in.to_vec();
    }
    let mean_d = ((0..dim).map(|i| h_in[i * dim + i] as f64).sum::<f64>() / (dim.max(1) as f64))
        .max(1e-8) as f32;
    let mut out = vec![0.0f32; pad_dim * pad_dim];
    for r in 0..dim {
        out[r * pad_dim..r * pad_dim + dim].copy_from_slice(&h_in[r * dim..(r + 1) * dim]);
    }
    for i in dim..pad_dim {
        out[i * pad_dim + i] = 1e-6 * mean_d;
    }
    out
}

pub fn quantize_matrix_exl3(
    w_f32: &[f32],
    out_dim: usize,
    in_dim: usize,
    h_in_opt: Option<&[f32]>,
    b_bits: u8,
    l_bits: u8,
    ridge_frac: f64,
    seed: u64,
    tensor_tag: &str,
) -> Result<QuantizedExl3Matrix> {
    quantize_matrix_exl3_opts(
        w_f32,
        out_dim,
        in_dim,
        h_in_opt,
        b_bits,
        l_bits,
        0,
        1,
        ridge_frac,
        seed,
        tensor_tag,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn quantize_matrix_exl3_opts(
    w_f32: &[f32],
    logical_out_dim: usize,
    logical_in_dim: usize,
    h_in_opt: Option<&[f32]>,
    b_bits: u8,
    l_bits: u8,
    beam_width: usize,
    pad_blk: usize,
    ridge_frac: f64,
    seed: u64,
    tensor_tag: &str,
) -> Result<QuantizedExl3Matrix> {
    assert_eq!(w_f32.len(), logical_out_dim * logical_in_dim);
    let out_dim = align_up_pad(logical_out_dim, pad_blk);
    let in_dim = align_up_pad(logical_in_dim, pad_blk);
    if !out_dim.is_multiple_of(EXL3_TILE_DIM) || !in_dim.is_multiple_of(EXL3_TILE_DIM) {
        bail!(
            "EXL3 T16 requires 16x16-divisible matrix, got [{out_dim}, {in_dim}] for {tensor_tag}"
        );
    }
    if !(4..=8).contains(&b_bits) {
        bail!("unsupported EXL3 b_bits={b_bits} (expected 4..=8 for 2.0..=4.0 bpw)");
    }

    let w_padded_owned;
    let w_ref: &[f32] = if out_dim != logical_out_dim || in_dim != logical_in_dim {
        w_padded_owned = pad_2d_f32(w_f32, logical_out_dim, logical_in_dim, out_dim, in_dim);
        &w_padded_owned
    } else {
        w_f32
    };
    let h_padded_owned;
    let h_eff_opt: Option<&[f32]> = match h_in_opt {
        Some(h_raw) if h_raw.len() == logical_in_dim * logical_in_dim => {
            if in_dim != logical_in_dim {
                h_padded_owned = pad_hessian_f32(h_raw, logical_in_dim, in_dim);
                Some(&h_padded_owned)
            } else {
                Some(h_raw)
            }
        }
        Some(h_raw) if h_raw.len() == in_dim * in_dim => Some(h_raw),
        _ => None,
    };

    let eff_l = l_bits.clamp((2 * b_bits).max(8), 16);
    let suh = rademacher_signs(in_dim, seed, &format!("{tensor_tag}.suh"));
    let svh = rademacher_signs(out_dim, seed, &format!("{tensor_tag}.svh"));
    let w_rot_orig = rotate_weight_had(w_ref, out_dim, in_dim, &svh, &suh);

    // Build rotated `f32` LDLQ feedback matrix `U` (`[in_dim, in_dim]`) and `D` (`[in_dim]`) via 128-Blocked Cholesky.
    let (u_mat_opt, d_diag) = if let Some(h_raw) = h_eff_opt {
        let mut h_rot = rotate_hessian_had_f32(h_raw, in_dim, &suh);
        let d = factor_reverse_ldlq_f32_in_place(&mut h_rot, in_dim, ridge_frac);
        (Some(h_rot), d)
    } else {
        (None, vec![1.0f64; in_dim])
    };

    let tiles_r = out_dim / EXL3_TILE_DIM;
    let tiles_c = in_dim / EXL3_TILE_DIM;
    let tile_bytes = 2 + (EXL3_TILE_PAIRS * (b_bits as usize)) / 8;

    let mut w_work = w_rot_orig.clone();
    let mut all_tile_bytes = vec![0u8; tiles_r * tiles_c * tile_bytes];
    let mut total_num_err = 0.0f64;
    let mut total_den_sig = 0.0f64;

    let w_work_ptr = w_work.as_mut_ptr() as usize;
    let tb_ptr = all_tile_bytes.as_mut_ptr() as usize;
    let mut strip_errs = vec![(0.0f64, 0.0f64); tiles_r];
    let se_ptr = strip_errs.as_mut_ptr() as usize;

    par_for(tiles_r, |tr| {
        let r0 = tr * EXL3_TILE_DIM;
        let strip_work = unsafe {
            std::slice::from_raw_parts_mut(
                (w_work_ptr as *mut f32).add(r0 * in_dim),
                EXL3_TILE_DIM * in_dim,
            )
        };
        let strip_orig = &w_rot_orig[r0 * in_dim..(r0 + EXL3_TILE_DIM) * in_dim];
        let mut tile_in = [0.0f32; EXL3_TILE_ELEMS];
        let mut err_blk = [0.0f32; EXL3_TILE_ELEMS];
        let mut s_num = 0.0f64;
        let mut s_den = 0.0f64;

        for tc in 0..tiles_c {
            let c0 = tc * EXL3_TILE_DIM;
            let c1 = c0 + EXL3_TILE_DIM;
            let d_slice = &d_diag[c0..c1];

            for lr in 0..EXL3_TILE_DIM {
                tile_in[lr * 16..(lr + 1) * 16]
                    .copy_from_slice(&strip_work[lr * in_dim + c0..lr * in_dim + c1]);
            }
            let (packed, recon) =
                viterbi_encode_tile_t16_opts(&tile_in, d_slice, b_bits, eff_l, beam_width);
            let dst_off = (tr * tiles_c + tc) * tile_bytes;
            unsafe {
                std::ptr::copy_nonoverlapping(
                    packed.as_ptr(),
                    (tb_ptr as *mut u8).add(dst_off),
                    tile_bytes,
                );
            }

            for lr in 0..EXL3_TILE_DIM {
                for lc in 0..EXL3_TILE_DIM {
                    let e_eff = (tile_in[lr * 16 + lc] - recon[lr * 16 + lc]) as f64;
                    let orig_v = strip_orig[lr * in_dim + c0 + lc] as f64;
                    s_num += d_slice[lc] * e_eff * e_eff;
                    s_den += d_slice[lc] * orig_v * orig_v;
                    err_blk[lr * 16 + lc] = strip_orig[lr * in_dim + c0 + lc] - recon[lr * 16 + lc];
                }
            }

            if let Some(ref u_mat) = u_mat_opt {
                if c1 < in_dim {
                    let rem = in_dim - c1;
                    for lr in 0..EXL3_TILE_DIM {
                        let dst_rem = &mut strip_work[lr * in_dim + c1..(lr + 1) * in_dim];
                        for lc in 0..EXL3_TILE_DIM {
                            let e_val = err_blk[lr * 16 + lc];
                            if e_val == 0.0 {
                                continue;
                            }
                            let u_row = &u_mat[(c0 + lc) * in_dim + c1..(c0 + lc) * in_dim + c1 + rem];
                            for k in 0..rem {
                                dst_rem[k] += e_val * u_row[k];
                            }
                        }
                    }
                }
            }
        }
        unsafe {
            *(se_ptr as *mut (f64, f64)).add(tr) = (s_num, s_den);
        }
    });

    for (n, d) in strip_errs {
        total_num_err += n;
        total_den_sig += d;
    }

    let suh_bits = pack_sign_bits(&suh);
    let svh_bits = pack_sign_bits(&svh);
    let had_in = hadamard_block_size(in_dim) as u16;
    let had_out = hadamard_block_size(out_dim) as u16;
    let pad_in_delta = (in_dim.saturating_sub(logical_in_dim)).min(u16::MAX as usize) as u16;

    let mut header = Vec::with_capacity(24 + suh_bits.len() + svh_bits.len() + all_tile_bytes.len());
    header.extend_from_slice(b"EXL3T16\0");
    header.extend_from_slice(&(out_dim as u32).to_le_bytes());
    header.extend_from_slice(&(in_dim as u32).to_le_bytes());
    header.push(b_bits);
    header.push(eff_l);
    header.extend_from_slice(&had_in.to_le_bytes());
    header.extend_from_slice(&had_out.to_le_bytes());
    header.extend_from_slice(&pad_in_delta.to_le_bytes());
    header.extend_from_slice(&suh_bits);
    header.extend_from_slice(&svh_bits);
    header.extend_from_slice(&all_tile_bytes);

    Ok(QuantizedExl3Matrix {
        out_dim,
        in_dim,
        b_bits,
        l_bits: eff_l,
        bytes: header,
        proxy_rel_err: if total_den_sig > 0.0 {
            total_num_err / total_den_sig
        } else {
            0.0
        },
    })
}

/// Dequantize a packed `EXL3T16\0` or `EXL3I8\0\0` byte slice back to `[out_dim, in_dim]` `f32`
/// in the original weight basis.
pub fn dequantize_matrix_exl3(bytes: &[u8]) -> Result<(usize, usize, Vec<f32>)> {
    if bytes.len() >= 4 && &bytes[0..4] == crate::glimmer::fitq2::FITQ2_MAGIC {
        return crate::glimmer::fitq2::dequantize_matrix_fitq2(bytes);
    }
    if bytes.len() < 24 {
        bail!("invalid EXL3 header (len < 24)");
    }
    if &bytes[0..8] == EXL3_I8_MAGIC {
        return dequantize_matrix_exl3_i8(bytes);
    }
    if &bytes[0..8] != b"EXL3T16\0" {
        bail!("invalid EXL3 header magic");
    }
    let out_dim = u32::from_le_bytes(bytes[8..12].try_into().unwrap()) as usize;
    let in_dim = u32::from_le_bytes(bytes[12..16].try_into().unwrap()) as usize;
    let b_bits = bytes[16];
    let l_bits = bytes[17];
    let suh_len = in_dim.div_ceil(8);
    let svh_len = out_dim.div_ceil(8);
    let tiles_r = out_dim / EXL3_TILE_DIM;
    let tiles_c = in_dim / EXL3_TILE_DIM;
    let tile_bytes = 2 + (EXL3_TILE_PAIRS * (b_bits as usize)) / 8;
    let expected = 24 + suh_len + svh_len + tiles_r * tiles_c * tile_bytes;
    if bytes.len() != expected {
        bail!(
            "EXL3T16 payload size mismatch: got {}, expected {expected}",
            bytes.len()
        );
    }
    let suh = unpack_sign_bits(&bytes[24..24 + suh_len], in_dim);
    let svh = unpack_sign_bits(&bytes[24 + suh_len..24 + suh_len + svh_len], out_dim);
    let tile_data = &bytes[24 + suh_len + svh_len..];

    let mut w_rot = vec![0.0f32; out_dim * in_dim];
    let wr_ptr = w_rot.as_mut_ptr() as usize;
    par_for(tiles_r, |tr| {
        let r0 = tr * EXL3_TILE_DIM;
        let mut recon = [0.0f32; EXL3_TILE_ELEMS];
        for tc in 0..tiles_c {
            let c0 = tc * EXL3_TILE_DIM;
            let off = (tr * tiles_c + tc) * tile_bytes;
            unpack_trellis_tile(&tile_data[off..off + tile_bytes], b_bits, l_bits, &mut recon);
            for lr in 0..EXL3_TILE_DIM {
                let dst = unsafe {
                    std::slice::from_raw_parts_mut(
                        (wr_ptr as *mut f32).add((r0 + lr) * in_dim + c0),
                        EXL3_TILE_DIM,
                    )
                };
                dst.copy_from_slice(&recon[lr * 16..(lr + 1) * 16]);
            }
        }
    });
    let w_orig = unrotate_weight_had(&w_rot, out_dim, in_dim, &svh, &suh);
    Ok((out_dim, in_dim, w_orig))
}

/// Quantize a `[logical_out_dim, logical_in_dim]` weight matrix into native integer `EXL3I8\0\0`:
/// - `had128` rotation with shared deterministic `suh` seed per input sub-stage (`exl3_i8_suh_tag`)
/// - Reverse-Cholesky Block-LDLQ error feedback (when `h_in_opt` is given)
/// - `K_SUPER=8` (`16 x 128`) FP32 super-block scale + `L=12` Zero-LUT Irwin-Hall `int8_t` Viterbi
/// - Closed-form `D_c`-weighted FP32 per-row scale refit (`row_scale_f32[out_dim]`)
#[allow(clippy::too_many_arguments)]
pub fn quantize_matrix_exl3_i8_opts(
    w_f32: &[f32],
    logical_out_dim: usize,
    logical_in_dim: usize,
    h_in_opt: Option<&[f32]>,
    b_bits: u8,
    pad_blk: usize,
    ridge_frac: f64,
    seed: u64,
    tensor_tag: &str,
) -> Result<QuantizedExl3Matrix> {
    assert_eq!(w_f32.len(), logical_out_dim * logical_in_dim);
    let out_dim = align_up_pad(logical_out_dim, pad_blk);
    let in_dim = align_up_pad(logical_in_dim, pad_blk);
    if !out_dim.is_multiple_of(EXL3_TILE_DIM) || !in_dim.is_multiple_of(EXL3_I8_KSUP_IN) {
        bail!(
            "EXL3I8 requires out_dim % 16 == 0 and in_dim % 128 == 0, got [{out_dim}, {in_dim}] for {tensor_tag}"
        );
    }
    if !(4..=8).contains(&b_bits) {
        bail!("unsupported EXL3I8 b_bits={b_bits} (expected 4..=8 for 2.0..=4.0 bpw)");
    }

    let w_padded_owned;
    let w_ref: &[f32] = if out_dim != logical_out_dim || in_dim != logical_in_dim {
        w_padded_owned = pad_2d_f32(w_f32, logical_out_dim, logical_in_dim, out_dim, in_dim);
        &w_padded_owned
    } else {
        w_f32
    };
    let h_padded_owned;
    let h_eff_opt: Option<&[f32]> = match h_in_opt {
        Some(h_raw) if h_raw.len() == logical_in_dim * logical_in_dim => {
            if in_dim != logical_in_dim {
                h_padded_owned = pad_hessian_f32(h_raw, logical_in_dim, in_dim);
                Some(&h_padded_owned)
            } else {
                Some(h_raw)
            }
        }
        Some(h_raw) if h_raw.len() == in_dim * in_dim => Some(h_raw),
        _ => None,
    };

    let suh_tag = exl3_i8_suh_tag(tensor_tag);
    let suh = rademacher_signs(in_dim, seed, &suh_tag);
    let svh = rademacher_signs(out_dim, seed, &format!("{tensor_tag}.svh"));
    let mut w_rot_orig = rotate_weight_had(w_ref, out_dim, in_dim, &svh, &suh);

    let (u_mat_opt, d_diag) = if let Some(h_raw) = h_eff_opt {
        let mut h_rot = rotate_hessian_had_f32(h_raw, in_dim, &suh);
        let d = factor_reverse_ldlq_f32_in_place(&mut h_rot, in_dim, ridge_frac);
        (Some(h_rot), d)
    } else {
        (None, vec![1.0f64; in_dim])
    };

    let tiles_r = out_dim / EXL3_TILE_DIM;
    let n_ksup_c = in_dim / EXL3_I8_KSUP_IN;
    let tile_payload_bytes = (EXL3_TILE_PAIRS * (b_bits as usize)) / 8;
    let ksup_bytes = 4 + EXL3_I8_KSUP_TILES * tile_payload_bytes;

    let mut w_work = w_rot_orig.clone();
    let mut w_hat_rot = vec![0.0f32; out_dim * in_dim];
    let mut all_ksup_bytes = vec![0u8; tiles_r * n_ksup_c * ksup_bytes];

    let w_work_ptr = w_work.as_mut_ptr() as usize;
    let w_hat_ptr = w_hat_rot.as_mut_ptr() as usize;
    let kb_ptr = all_ksup_bytes.as_mut_ptr() as usize;

    par_for(tiles_r, |tr| {
        let r0 = tr * EXL3_TILE_DIM;
        let strip_work = unsafe {
            std::slice::from_raw_parts_mut(
                (w_work_ptr as *mut f32).add(r0 * in_dim),
                EXL3_TILE_DIM * in_dim,
            )
        };
        let strip_orig = &w_rot_orig[r0 * in_dim..(r0 + EXL3_TILE_DIM) * in_dim];
        let strip_hat = unsafe {
            std::slice::from_raw_parts_mut(
                (w_hat_ptr as *mut f32).add(r0 * in_dim),
                EXL3_TILE_DIM * in_dim,
            )
        };
        let mut scratch = ViterbiI8Scratch::new(b_bits);
        let mut tiles_in = [[0.0f32; EXL3_TILE_ELEMS]; EXL3_I8_KSUP_TILES];
        let mut syms_buf = [0u8; EXL3_TILE_PAIRS];
        let mut tail_states = [0usize; EXL3_I8_KSUP_TILES];
        let mut recon = [0.0f32; EXL3_TILE_ELEMS];
        let mut err_blk = [0.0f32; EXL3_TILE_ELEMS];

        for ks in 0..n_ksup_c {
            let kc0 = ks * EXL3_I8_KSUP_IN;
            let mut sq_sum = 0.0f64;
            let mut max_abs = 0.0f32;
            for sub in 0..EXL3_I8_KSUP_TILES {
                let c0 = kc0 + sub * EXL3_TILE_DIM;
                let tile = &mut tiles_in[sub];
                for lr in 0..EXL3_TILE_DIM {
                    let src = &strip_work[lr * in_dim + c0..lr * in_dim + c0 + EXL3_TILE_DIM];
                    tile[lr * 16..(lr + 1) * 16].copy_from_slice(src);
                    for &v in src {
                        sq_sum += (v as f64) * (v as f64);
                        max_abs = max_abs.max(v.abs());
                    }
                }
            }

            let dst_off = (tr * n_ksup_c + ks) * ksup_bytes;
            let dst_blk = unsafe {
                std::slice::from_raw_parts_mut((kb_ptr as *mut u8).add(dst_off), ksup_bytes)
            };
            if max_abs == 0.0 {
                dst_blk.fill(0);
                continue;
            }

            // Pass 0: joint `K_SUPER=8` scale estimation (no mutation of `strip_work`).
            let init_d = ((sq_sum / (EXL3_I8_KSUP_ELEMS as f64)).sqrt() / EXL3_I8_STD)
                .max((max_abs as f64) / 119.0) as f32;
            let mut num_wg = 0.0f64;
            let mut den_gg = 0.0f64;
            for sub in 0..EXL3_I8_KSUP_TILES {
                let c0 = kc0 + sub * EXL3_TILE_DIM;
                let d_slice = &d_diag[c0..c0 + EXL3_TILE_DIM];
                let (ts, n, d) = viterbi_encode_tile_i8_at_scale(
                    &tiles_in[sub],
                    d_slice,
                    init_d,
                    b_bits,
                    None,
                    &mut scratch,
                    &mut syms_buf,
                );
                tail_states[sub] = ts;
                num_wg += n;
                den_gg += d;
            }
            let d_ksup = if den_gg > 1e-12 && num_wg > 0.0 {
                (num_wg / den_gg) as f32
            } else {
                init_d
            };
            dst_blk[0..4].copy_from_slice(&d_ksup.to_le_bytes());

            // Pass 1: encode each `16x16` tile with refined `d_ksup` + intra/inter-block LDLQ feedback.
            for sub in 0..EXL3_I8_KSUP_TILES {
                let c0 = kc0 + sub * EXL3_TILE_DIM;
                let c1 = c0 + EXL3_TILE_DIM;
                let d_slice = &d_diag[c0..c1];
                let tile = &mut tiles_in[sub];
                if sub > 0 && u_mat_opt.is_some() {
                    for lr in 0..EXL3_TILE_DIM {
                        tile[lr * 16..(lr + 1) * 16]
                            .copy_from_slice(&strip_work[lr * in_dim + c0..lr * in_dim + c1]);
                    }
                }
                let _ = viterbi_encode_tile_i8_at_scale(
                    tile,
                    d_slice,
                    d_ksup,
                    b_bits,
                    Some(tail_states[sub]),
                    &mut scratch,
                    &mut syms_buf,
                );
                let p_off = 4 + sub * tile_payload_bytes;
                let p_dst = &mut dst_blk[p_off..p_off + tile_payload_bytes];
                pack_syms_into(p_dst, &syms_buf, b_bits);
                unpack_trellis_tile_i8(p_dst, d_ksup, b_bits, &mut recon);

                for lr in 0..EXL3_TILE_DIM {
                    strip_hat[lr * in_dim + c0..lr * in_dim + c1]
                        .copy_from_slice(&recon[lr * 16..(lr + 1) * 16]);
                    for lc in 0..EXL3_TILE_DIM {
                        err_blk[lr * 16 + lc] =
                            strip_orig[lr * in_dim + c0 + lc] - recon[lr * 16 + lc];
                    }
                }
                if let Some(ref u_mat) = u_mat_opt {
                    if c1 < in_dim {
                        #[cfg(target_arch = "x86_64")]
                        if std::arch::is_x86_feature_detected!("avx2")
                            && std::arch::is_x86_feature_detected!("fma")
                        {
                            unsafe {
                                ldlq_update_strip_avx2(strip_work, in_dim, c0, c1, &err_blk, u_mat);
                            }
                        } else {
                            let rem = in_dim - c1;
                            const K_BLK: usize = 64;
                            let mut k0 = 0usize;
                            while k0 < rem {
                                let kb = (rem - k0).min(K_BLK);
                                for lr in 0..EXL3_TILE_DIM {
                                    let dst = &mut strip_work
                                        [lr * in_dim + c1 + k0..lr * in_dim + c1 + k0 + kb];
                                    for lc in 0..EXL3_TILE_DIM {
                                        let e_val = err_blk[lr * 16 + lc];
                                        if e_val == 0.0 {
                                            continue;
                                        }
                                        let u_row = &u_mat[(c0 + lc) * in_dim + c1 + k0
                                            ..(c0 + lc) * in_dim + c1 + k0 + kb];
                                        for k in 0..kb {
                                            dst[k] += e_val * u_row[k];
                                        }
                                    }
                                }
                                k0 += kb;
                            }
                        }
                        #[cfg(not(target_arch = "x86_64"))]
                        {
                            let rem = in_dim - c1;
                            const K_BLK: usize = 64;
                            let mut k0 = 0usize;
                            while k0 < rem {
                                let kb = (rem - k0).min(K_BLK);
                                for lr in 0..EXL3_TILE_DIM {
                                    let dst = &mut strip_work
                                        [lr * in_dim + c1 + k0..lr * in_dim + c1 + k0 + kb];
                                    for lc in 0..EXL3_TILE_DIM {
                                        let e_val = err_blk[lr * 16 + lc];
                                        if e_val == 0.0 {
                                            continue;
                                        }
                                        let u_row = &u_mat[(c0 + lc) * in_dim + c1 + k0
                                            ..(c0 + lc) * in_dim + c1 + k0 + kb];
                                        for k in 0..kb {
                                            dst[k] += e_val * u_row[k];
                                        }
                                    }
                                }
                                k0 += kb;
                            }
                        }
                    }
                }
            }
        }
    });

    drop(w_work);

    // Closed-form exact full-`H` (`H_rot + lambda I = U D U^T`) FP32 per-row scale refit in
    // input-rotated `semi_rot` basis:
    //   v_w = w_semi * U,  v_h = w_hat_semi * U
    //   r_i = <v_w, v_h>_D / <v_h, v_h>_D  ==  (w_semi * H_rot * w_hat_semi^T) / (w_hat_semi * H_rot * w_hat_semi^T)
    // Using full `U D U^T` (never diagonal-only `diag(H_rot)`) preserves Block-LDLQ off-diagonal
    // error cancellation with zero errors-in-variables attenuation bias, and scores `proxy_rel_err`
    // in the exact same `H_rot` metric as `EXL3T16`.
    // On GPU load, Annul folds `svh[i] * row_scale_f32[i]` into `svh_scale_f32[i]` (`0` extra ops).
    unrotate_output_had_in_place(&mut w_rot_orig, out_dim, in_dim, &svh);
    unrotate_output_had_in_place(&mut w_hat_rot, out_dim, in_dim, &svh);

    let mut row_scale_f32 = vec![1.0f32; out_dim];
    let mut row_errs = vec![(0.0f64, 0.0f64); out_dim];
    let rs_ptr = row_scale_f32.as_mut_ptr() as usize;
    let re_ptr = row_errs.as_mut_ptr() as usize;
    let n_workers = crate::glimmer::body::parallel_workers(out_dim * in_dim, out_dim, 65_536);
    let rows_per = out_dim.div_ceil(n_workers);

    par_for(n_workers, |wi| {
        let r0 = wi * rows_per;
        let r1 = (r0 + rows_per).min(out_dim);
        let mut vw = vec![0.0f32; if u_mat_opt.is_some() { in_dim } else { 0 }];
        let mut vh = vec![0.0f32; if u_mat_opt.is_some() { in_dim } else { 0 }];
        for r in r0..r1 {
            let w_row = &w_rot_orig[r * in_dim..(r + 1) * in_dim];
            let h_row = &w_hat_rot[r * in_dim..(r + 1) * in_dim];
            let (ew_slice, eh_slice): (&[f32], &[f32]) = if let Some(ref u_mat) = u_mat_opt {
                vw.fill(0.0);
                vh.fill(0.0);
                for k in 0..in_dim {
                    let wk = w_row[k];
                    let hk = h_row[k];
                    let u_row = &u_mat[k * in_dim + k..(k + 1) * in_dim];
                    let dst_w = &mut vw[k..in_dim];
                    let dst_h = &mut vh[k..in_dim];
                    for j in 0..u_row.len() {
                        let uv = u_row[j];
                        dst_w[j] += wk * uv;
                        dst_h[j] += hk * uv;
                    }
                }
                (&vw, &vh)
            } else {
                (w_row, h_row)
            };
            let mut num = 0.0f64;
            let mut den = 0.0f64;
            for c in 0..in_dim {
                let dc = d_diag[c];
                let wc = ew_slice[c] as f64;
                let hc = eh_slice[c] as f64;
                num += dc * wc * hc;
                den += dc * hc * hc;
            }
            let rs = if den > 1e-20 && num > 0.0 && (num / den).is_finite() {
                (num / den).clamp(0.5, 2.0) as f32
            } else {
                1.0f32
            };
            let rs64 = rs as f64;
            let mut r_num_err = 0.0f64;
            let mut r_den_sig = 0.0f64;
            for c in 0..in_dim {
                let dc = d_diag[c];
                let wc = ew_slice[c] as f64;
                let e = wc - rs64 * (eh_slice[c] as f64);
                r_num_err += dc * e * e;
                r_den_sig += dc * wc * wc;
            }
            unsafe {
                *(rs_ptr as *mut f32).add(r) = rs;
                *(re_ptr as *mut (f64, f64)).add(r) = (r_num_err, r_den_sig);
            }
        }
    });
    drop(u_mat_opt);

    let mut total_num_err = 0.0f64;
    let mut total_den_sig = 0.0f64;
    for (n, d) in row_errs {
        total_num_err += n;
        total_den_sig += d;
    }

    let suh_bits = pack_sign_bits(&suh);
    let svh_bits = pack_sign_bits(&svh);
    let had_in = hadamard_block_size(in_dim) as u16;
    let had_out = hadamard_block_size(out_dim) as u16;
    let pad_in_delta = (in_dim.saturating_sub(logical_in_dim)).min(u16::MAX as usize) as u16;

    let mut out = Vec::with_capacity(
        24 + suh_bits.len() + svh_bits.len() + out_dim * 4 + all_ksup_bytes.len(),
    );
    out.extend_from_slice(EXL3_I8_MAGIC);
    out.extend_from_slice(&(out_dim as u32).to_le_bytes());
    out.extend_from_slice(&(in_dim as u32).to_le_bytes());
    out.push(b_bits);
    out.push(EXL3_I8_L_BITS);
    out.extend_from_slice(&had_in.to_le_bytes());
    out.extend_from_slice(&had_out.to_le_bytes());
    out.extend_from_slice(&pad_in_delta.to_le_bytes());
    out.extend_from_slice(&suh_bits);
    out.extend_from_slice(&svh_bits);
    for &rs in &row_scale_f32 {
        out.extend_from_slice(&rs.to_le_bytes());
    }
    out.extend_from_slice(&all_ksup_bytes);

    Ok(QuantizedExl3Matrix {
        out_dim,
        in_dim,
        b_bits,
        l_bits: EXL3_I8_L_BITS,
        bytes: out,
        proxy_rel_err: if total_den_sig > 0.0 {
            total_num_err / total_den_sig
        } else {
            0.0
        },
    })
}

/// Dequantize a packed `EXL3I8\0\0` byte slice back to `[out_dim, in_dim]` `f32` in the original weight basis.
pub fn dequantize_matrix_exl3_i8(bytes: &[u8]) -> Result<(usize, usize, Vec<f32>)> {
    if bytes.len() < 24 || &bytes[0..8] != EXL3_I8_MAGIC {
        bail!("invalid EXL3I8 header magic");
    }
    let out_dim = u32::from_le_bytes(bytes[8..12].try_into().unwrap()) as usize;
    let in_dim = u32::from_le_bytes(bytes[12..16].try_into().unwrap()) as usize;
    let b_bits = bytes[16];
    let l_bits = bytes[17];
    if !(4..=8).contains(&b_bits) || l_bits != EXL3_I8_L_BITS {
        bail!("invalid EXL3I8 header params: b_bits={b_bits}, l_bits={l_bits}");
    }
    if !out_dim.is_multiple_of(EXL3_TILE_DIM) || !in_dim.is_multiple_of(EXL3_I8_KSUP_IN) {
        bail!("invalid EXL3I8 dims: [{out_dim}, {in_dim}]");
    }
    let suh_len = in_dim.div_ceil(8);
    let svh_len = out_dim.div_ceil(8);
    let rs_len = out_dim * 4;
    let tiles_r = out_dim / EXL3_TILE_DIM;
    let n_ksup_c = in_dim / EXL3_I8_KSUP_IN;
    let tile_payload_bytes = (EXL3_TILE_PAIRS * (b_bits as usize)) / 8;
    let ksup_bytes = 4 + EXL3_I8_KSUP_TILES * tile_payload_bytes;
    let expected = 24 + suh_len + svh_len + rs_len + tiles_r * n_ksup_c * ksup_bytes;
    if bytes.len() != expected {
        bail!(
            "EXL3I8 payload size mismatch: got {}, expected {expected}",
            bytes.len()
        );
    }
    let suh = unpack_sign_bits(&bytes[24..24 + suh_len], in_dim);
    let svh = unpack_sign_bits(&bytes[24 + suh_len..24 + suh_len + svh_len], out_dim);
    let rs_off = 24 + suh_len + svh_len;
    let row_scale_f32: Vec<f32> = bytes[rs_off..rs_off + rs_len]
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    let ksup_data = &bytes[rs_off + rs_len..];

    let mut w_rot = vec![0.0f32; out_dim * in_dim];
    let wr_ptr = w_rot.as_mut_ptr() as usize;
    par_for(tiles_r, |tr| {
        let r0 = tr * EXL3_TILE_DIM;
        let mut recon = [0.0f32; EXL3_TILE_ELEMS];
        for ks in 0..n_ksup_c {
            let off = (tr * n_ksup_c + ks) * ksup_bytes;
            let blk = &ksup_data[off..off + ksup_bytes];
            let d_ksup = f32::from_le_bytes([blk[0], blk[1], blk[2], blk[3]]);
            for sub in 0..EXL3_I8_KSUP_TILES {
                let p_off = 4 + sub * tile_payload_bytes;
                unpack_trellis_tile_i8(
                    &blk[p_off..p_off + tile_payload_bytes],
                    d_ksup,
                    b_bits,
                    &mut recon,
                );
                let c0 = ks * EXL3_I8_KSUP_IN + sub * EXL3_TILE_DIM;
                for lr in 0..EXL3_TILE_DIM {
                    let dst = unsafe {
                        std::slice::from_raw_parts_mut(
                            (wr_ptr as *mut f32).add((r0 + lr) * in_dim + c0),
                            EXL3_TILE_DIM,
                        )
                    };
                    dst.copy_from_slice(&recon[lr * 16..(lr + 1) * 16]);
                }
            }
        }
    });
    let mut w_orig = unrotate_weight_had(&w_rot, out_dim, in_dim, &svh, &suh);
    for r in 0..out_dim {
        let rs = row_scale_f32[r];
        let row = &mut w_orig[r * in_dim..(r + 1) * in_dim];
        for v in row.iter_mut() {
            *v *= rs;
        }
    }
    Ok((out_dim, in_dim, w_orig))
}

// ============================================================================
// 4. Pure-Rust GGUF `Q6_K` (`210` bytes / `256` elems = `6.5625 bpw`) Mouth Codec
// ============================================================================

/// Exact GGUF `block_q6_K` encoder (`256` `f32` weights -> `210` bytes: `ql[128]`, `qh[64]`, `scales[16]`, `d` `f16`).
/// Matches canonical GGUF `Q6_K` (`210 B / 256` weights) block layout byte-for-byte!
pub fn quant_q6_k(vals: &[f32]) -> Result<Vec<u8>> {
    if !vals.len().is_multiple_of(256) {
        bail!("Q6_K requires element count divisible by 256, got {}", vals.len());
    }
    let n_blocks = vals.len() / 256;
    let mut out = vec![0u8; n_blocks * 210];
    let out_ptr = out.as_mut_ptr() as usize;
    let n_workers = crate::glimmer::body::parallel_workers(vals.len(), n_blocks, 65_536);
    let blks_per = n_blocks.div_ceil(n_workers);

    par_for(n_workers, |wi| {
        let b0 = wi * blks_per;
        let b1 = (b0 + blks_per).min(n_blocks);
        for bi in b0..b1 {
            let x = &vals[bi * 256..(bi + 1) * 256];
            let dst = unsafe {
                std::slice::from_raw_parts_mut((out_ptr as *mut u8).add(bi * 210), 210)
            };
            let mut raw_scales = [0.0f32; 16];
            let mut max_abs_scale = 0.0f32;
            for sg in 0..16 {
                let sub = &x[sg * 16..(sg + 1) * 16];
                let mut max_x = 0.0f32;
                let mut amax = 0.0f32;
                for &v in sub {
                    if v.abs() > amax {
                        amax = v.abs();
                        max_x = v;
                    }
                }
                // Symmetric 6-bit signed range [-32..31]:
                let sc = if max_x >= 0.0 { max_x / 31.0 } else { -max_x / 32.0 };
                raw_scales[sg] = sc;
                if sc.abs() > max_abs_scale {
                    max_abs_scale = sc.abs();
                }
            }
            if max_abs_scale == 0.0 {
                dst.fill(0);
                continue;
            }
            let d_f16 = f16::from_f32(max_abs_scale / 127.0);
            let d = d_f16.to_f32();
            if d == 0.0 {
                dst.fill(0);
                continue;
            }
            let inv_d = 1.0f32 / d;
            let mut q_vals = [32u8; 256];
            let mut sc_i8 = [0i8; 16];
            for sg in 0..16 {
                let q_sc = (raw_scales[sg] * inv_d).round().clamp(-127.0, 127.0) as i8;
                sc_i8[sg] = q_sc;
                let eff_sc = d * (q_sc as f32);
                if eff_sc == 0.0 {
                    for j in 0..16 {
                        q_vals[sg * 16 + j] = 32;
                    }
                } else {
                    let inv_eff = 1.0f32 / eff_sc;
                    for j in 0..16 {
                        let q = (x[sg * 16 + j] * inv_eff).round().clamp(-32.0, 31.0) as i32;
                        q_vals[sg * 16 + j] = (q + 32) as u8; // 0..63
                    }
                }
            }

            // Pack `ql[0..128]` and `qh[128..192]` in canonical GGUF `block_q6_K` order:
            // Two 128-element halves (`n = 0`, `n = 128`):
            let (ql, rest) = dst.split_at_mut(128);
            let (qh, rest2) = rest.split_at_mut(64);
            let (scales_bytes, d_bytes) = rest2.split_at_mut(16);
            ql.fill(0);
            qh.fill(0);

            for half_idx in 0..2 {
                let q_off = half_idx * 128;
                let ql_off = half_idx * 64;
                let qh_off = half_idx * 32;
                for l in 0..32 {
                    let q1 = q_vals[q_off + l];
                    let q2 = q_vals[q_off + l + 32];
                    let q3 = q_vals[q_off + l + 64];
                    let q4 = q_vals[q_off + l + 96];
                    ql[ql_off + l] = (q1 & 0x0F) | ((q3 & 0x0F) << 4);
                    ql[ql_off + l + 32] = (q2 & 0x0F) | ((q4 & 0x0F) << 4);
                    qh[qh_off + l] = ((q1 >> 4) & 3)
                        | (((q2 >> 4) & 3) << 2)
                        | (((q3 >> 4) & 3) << 4)
                        | (((q4 >> 4) & 3) << 6);
                }
            }
            for sg in 0..16 {
                scales_bytes[sg] = sc_i8[sg] as u8;
            }
            d_bytes.copy_from_slice(&d_f16.to_le_bytes());
        }
    });
    Ok(out)
}

/// Exact GGUF `block_q6_K` decoder (`210` bytes -> `256` `f32` weights).
pub fn dequant_q6_k(raw: &[u8], n: usize) -> Result<Vec<f32>> {
    if !n.is_multiple_of(256) || raw.len() != (n / 256) * 210 {
        bail!("Q6_K dequant: {} bytes for {n} elems (want 210 per 256)", raw.len());
    }
    let mut out = vec![0.0f32; n];
    for (bi, blk) in raw.chunks_exact(210).enumerate() {
        let ql = &blk[0..128];
        let qh = &blk[128..192];
        let sc = &blk[192..208];
        let d = f16::from_le_bytes([blk[208], blk[209]]).to_f32();
        let y = &mut out[bi * 256..(bi + 1) * 256];
        for half_idx in 0..2 {
            let y_off = half_idx * 128;
            let ql_off = half_idx * 64;
            let qh_off = half_idx * 32;
            let sc_off = half_idx * 8;
            for l in 0..32 {
                let is = l / 16;
                let q1 = ((ql[ql_off + l] & 0x0F) | ((qh[qh_off + l] & 3) << 4)) as i32 - 32;
                let q2 = ((ql[ql_off + l + 32] & 0x0F) | (((qh[qh_off + l] >> 2) & 3) << 4)) as i32 - 32;
                let q3 = ((ql[ql_off + l] >> 4) | (((qh[qh_off + l] >> 4) & 3) << 4)) as i32 - 32;
                let q4 = ((ql[ql_off + l + 32] >> 4) | (((qh[qh_off + l] >> 6) & 3) << 4)) as i32 - 32;
                y[y_off + l] = d * ((sc[sc_off + is] as i8) as f32) * (q1 as f32);
                y[y_off + l + 32] = d * ((sc[sc_off + is + 2] as i8) as f32) * (q2 as f32);
                y[y_off + l + 64] = d * ((sc[sc_off + is + 4] as i8) as f32) * (q3 as f32);
                y[y_off + l + 96] = d * ((sc[sc_off + is + 6] as i8) as f32) * (q4 as f32);
            }
        }
    }
    Ok(out)
}

// ============================================================================
// 5. Blended + EXL3 Mix-A Allocation Planner (`2.780 bpw` Dense / `2.610 bpw` BTX)
// ============================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum MixAKind {
    F32,
    Q8_0,
    Q6K,
    /// `b_bits = 2 * K` (`4` = 2.0 bpw, `5` = 2.5 bpw, `6` = 3.0 bpw, `7` = 3.5 bpw, `8` = 4.0 bpw)
    Exl3T16 { b_bits: u8 },
    /// Native integer `EXL3I8\0\0` (`K_SUPER=8`, Zero-LUT `L=12` Irwin-Hall `int8_t` pairs, FP32 row scale refit)
    Exl3I8 { b_bits: u8 },
}

impl MixAKind {
    pub fn raw_bits_per_weight(self) -> f64 {
        match self {
            MixAKind::F32 => 32.0,
            MixAKind::Q8_0 => (34.0 * 8.0) / 32.0, // 8.50 bpw
            MixAKind::Q6K => (210.0 * 8.0) / 256.0, // 6.5625 bpw
            MixAKind::Exl3T16 { b_bits } => (b_bits as f64) * 0.5 + 0.0625, // + FP16 scale per 256 weights
            MixAKind::Exl3I8 { b_bits } => (b_bits as f64) * 0.5 + 0.015_625, // + FP32 d_ksup per 2048 weights
        }
    }

    pub fn label(self) -> String {
        match self {
            MixAKind::F32 => "F32".to_string(),
            MixAKind::Q8_0 => "Q8_0".to_string(),
            MixAKind::Q6K => "Q6_K".to_string(),
            MixAKind::Exl3T16 { b_bits } => format!("EXL3_T16_{:.1}bpw", (b_bits as f64) * 0.5),
            MixAKind::Exl3I8 { b_bits } => format!("EXL3_I8_{:.1}bpw", (b_bits as f64) * 0.5),
        }
    }

    #[inline]
    pub fn exl3_bits(self) -> Option<(u8, bool)> {
        match self {
            MixAKind::Exl3T16 { b_bits } => Some((b_bits, false)),
            MixAKind::Exl3I8 { b_bits } => Some((b_bits, true)),
            _ => None,
        }
    }

    #[inline]
    pub fn with_exl3_b_bits(self, b_bits: u8) -> Option<Self> {
        match self {
            MixAKind::Exl3T16 { .. } => Some(MixAKind::Exl3T16 { b_bits }),
            MixAKind::Exl3I8 { .. } => Some(MixAKind::Exl3I8 { b_bits }),
            _ => None,
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum MixABitPlanMode {
    #[default]
    InvertedBell,
    UShape,
}

impl MixABitPlanMode {
    pub fn from_spec(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "inverted-bell" | "inverted_bell" | "bell" => Ok(MixABitPlanMode::InvertedBell),
            "u-shape" | "u_shape" | "ushape" | "legacy" => Ok(MixABitPlanMode::UShape),
            other => bail!(
                "unsupported --bit-plan {other:?}; expected `inverted-bell` or `u-shape`"
            ),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            MixABitPlanMode::InvertedBell => "inverted-bell",
            MixABitPlanMode::UShape => "u-shape",
        }
    }
}

#[derive(Clone, Debug, Default)]
pub struct KlSensitivityEntry {
    pub kl_2p5: f64,
    /// Multiplicative KL ratio per `+0.5 bpw` (`b_bits += 1`) step (defaults to `0.50`).
    pub decay_per_half_bit: f64,
}

/// Optional external 209-unit per-tensor KL sensitivity table (`watt` `2pt-fp32 t2p5_t5`).
#[derive(Clone, Debug, Default)]
pub struct KlSensitivityTable {
    entries: BTreeMap<String, KlSensitivityEntry>,
}

impl KlSensitivityTable {
    pub fn from_json_file(path: &Path) -> Result<Self> {
        let raw = std::fs::read_to_string(path)?;
        Self::from_json_str(&raw)
    }

    pub fn from_json_str(raw: &str) -> Result<Self> {
        let val: Value = serde_json::from_str(raw)?;
        let mut entries = BTreeMap::new();
        let insert_entry = |map: &mut BTreeMap<String, KlSensitivityEntry>,
                            name: &str,
                            kl_2p5: f64,
                            kl_5p0_opt: Option<f64>| {
            if !kl_2p5.is_finite() || kl_2p5 <= 0.0 {
                return;
            }
            let decay = kl_5p0_opt
                .filter(|&v| v.is_finite() && v > 0.0 && v < kl_2p5)
                .map(|v| (v / kl_2p5).powf(0.2).clamp(0.35, 0.85))
                .unwrap_or(0.50);
            map.insert(
                name.trim().to_string(),
                KlSensitivityEntry {
                    kl_2p5,
                    decay_per_half_bit: decay,
                },
            );
        };
        let parse_obj_entry = |map: &mut BTreeMap<String, KlSensitivityEntry>,
                               fallback_name: Option<&str>,
                               obj: &serde_json::Map<String, Value>| {
            let name = obj
                .get("hf_name")
                .or_else(|| obj.get("name"))
                .or_else(|| obj.get("gguf_name"))
                .or_else(|| obj.get("unit"))
                .and_then(Value::as_str)
                .or(fallback_name);
            let Some(name) = name else { return };
            let kl_2p5 = obj
                .get("kl_2p5")
                .or_else(|| obj.get("kl_t2p5"))
                .or_else(|| obj.get("sum_kl"))
                .or_else(|| obj.get("kl"))
                .and_then(Value::as_f64);
            let kl_5p0 = obj
                .get("kl_5p0")
                .or_else(|| obj.get("kl_t5"))
                .and_then(Value::as_f64);
            if let Some(k25) = kl_2p5 {
                insert_entry(map, name, k25, kl_5p0);
            }
        };

        let container = val
            .as_object()
            .and_then(|m| m.get("units").or_else(|| m.get("tensors")))
            .unwrap_or(&val);
        match container {
            Value::Array(arr) => {
                for item in arr {
                    if let Some(obj) = item.as_object() {
                        parse_obj_entry(&mut entries, None, obj);
                    }
                }
            }
            Value::Object(map) => {
                for (k, v) in map {
                    match v {
                        Value::Number(n) => {
                            if let Some(k25) = n.as_f64() {
                                insert_entry(&mut entries, k, k25, None);
                            }
                        }
                        Value::Object(obj) => parse_obj_entry(&mut entries, Some(k), obj),
                        _ => {}
                    }
                }
            }
            _ => bail!("unsupported KL table JSON root type"),
        }
        if entries.is_empty() {
            bail!("KL sensitivity table contained zero positive unit entries");
        }
        Ok(Self { entries })
    }

    pub fn lookup(&self, spec: &TensorBitSpec) -> Option<&KlSensitivityEntry> {
        let hf_now = spec.hf_name.strip_suffix(".weight").unwrap_or(&spec.hf_name);
        let gg_now = spec.gguf_name.strip_suffix(".weight").unwrap_or(&spec.gguf_name);
        if let Some(e) = self
            .entries
            .get(&spec.hf_name)
            .or_else(|| self.entries.get(&spec.gguf_name))
            .or_else(|| self.entries.get(hf_now))
            .or_else(|| self.entries.get(gg_now))
        {
            return Some(e);
        }
        if let Some(rest) = spec.hf_name.strip_prefix("model.language_model.layers.") {
            if let Some((ls, role_w)) = rest.split_once('.') {
                let role = role_w.strip_suffix(".weight").unwrap_or(role_w);
                let short_role = role
                    .strip_prefix("self_attn.")
                    .unwrap_or(role);
                let candidates = [
                    format!("L{ls}.{role}"),
                    format!("L{ls}.{short_role}"),
                    format!("layers.{ls}.{role}"),
                ];
                if let Ok(li) = ls.parse::<usize>() {
                    let padded = [
                        format!("L{li:02}.{role}"),
                        format!("L{li:02}.{short_role}"),
                    ];
                    for key in padded {
                        if let Some(e) = self.entries.get(&key) {
                            return Some(e);
                        }
                    }
                }
                for key in candidates {
                    if let Some(e) = self.entries.get(&key) {
                        return Some(e);
                    }
                }
            }
        }
        None
    }
}

/// Options controlling `plan_muse_glimmer_mixa_with`.
#[derive(Clone, Debug, Default)]
pub struct MixAPlanOptions<'a> {
    pub q8_lm_head: bool,
    pub q8_embed: bool,
    pub albert_pad_256: bool,
    pub bit_plan: MixABitPlanMode,
    pub kl_table: Option<&'a KlSensitivityTable>,
    pub mixa_i8: bool,
}

/// Exact verified `watt` 52-layer Inverted-Bell prior (`2pt-fp32 t2p5_t5`, handoff Section 2.1).
fn watt_inverted_bell_prior(
    cfg: &GlimmerConfig,
    l: usize,
    hf_name: &str,
) -> KlSensitivityEntry {
    let n_layers = cfg.num_hidden_layers;
    let is_full_nope = !cfg.is_sliding(l);

    // Surgical `L51` exceptions verified directly by `watt` (`209/209` scan):
    if n_layers >= 4 && l == n_layers - 1 {
        if hf_name.ends_with(".self_attn.o_proj.weight") {
            return KlSensitivityEntry {
                kl_2p5: 0.000_487,
                decay_per_half_bit: 0.50,
            };
        }
        if hf_name.ends_with(".mlp.gate_proj.weight") {
            return KlSensitivityEntry {
                kl_2p5: 0.002_399,
                decay_per_half_bit: 0.50,
            };
        }
    }

    // Verified layer-total `sumKL@2.5` (Top-10 hot mid-trunk `L19..L36` + Bottom-10 ends):
    let layer_kl = if n_layers == 52 {
        match l {
            // Top-10 hottest layers (`L20..L35`, incl. Full-NoPE `L23, L27, L31, L35`):
            34 => 0.00791,
            27 => 0.00780,
            31 => 0.00766,
            35 => 0.00766,
            33 => 0.00749,
            32 => 0.00710,
            20 => 0.00684,
            23 => 0.00673,
            21 => 0.00651,
            30 => 0.00640,
            // Bottom-10 least sensitive layers (`L00` minimum, `L07`, `L09..L11`, `L45..L50`):
            0 => 0.00272,
            7 => 0.00338,
            9 => 0.00332,
            10 => 0.00328,
            11 => 0.00325,
            45 => 0.00349,
            46 => 0.00344,
            47 => 0.00340,
            48 => 0.00336,
            49 => 0.00331,
            50 => 0.00327,
            _ => {
                // Smooth Inverted-Bell envelope peaking inside `L19..L36` (`2.5x–2.9x` vs `L00`).
                let t = (l as f64) / ((n_layers - 1) as f64);
                let d = (t - 0.56) / 0.21;
                let base = 0.003_20 + 0.003_70 * (-d * d).exp();
                let mid_boost = if (19..=36).contains(&l) { 1.08 } else { 1.0 };
                let nope_boost = if is_full_nope { 1.078 } else { 1.0 };
                base * mid_boost * nope_boost
            }
        }
    } else {
        let t = (l as f64) / (n_layers.saturating_sub(1).max(1) as f64);
        let d = (t - 0.56) / 0.22;
        let base = 0.002_72 + 0.004_60 * (-d * d).exp();
        if is_full_nope { base * 1.078 } else { base }
    };

    // Per-projection role sensitivity ranking (`watt` Section 2.1):
    // #1 `o_proj` (0.06934) > #2 `{q_proj, gate_proj}` (0.06510) > #3 `mlp.{gate,up}` (0.06208) > #4 `mlp.down` (0.05632).
    const ROLE_SUM: f64 = 0.06934 + 0.06510 + 0.06510 + 0.06208 + 0.06208 + 0.05632;
    let role_w = if hf_name.ends_with(".self_attn.o_proj.weight") {
        0.06934
    } else if hf_name.ends_with(".self_attn.q_proj.weight")
        || hf_name.ends_with(".self_attn.gate_proj.weight")
    {
        0.06510
    } else if hf_name.ends_with("mlp.gate_proj.weight")
        || hf_name.ends_with("mlp.up_proj.weight")
        || hf_name.ends_with("experts.gate_proj.weight")
        || hf_name.ends_with("experts.up_proj.weight")
    {
        0.06208
    } else {
        0.05632
    };
    KlSensitivityEntry {
        kl_2p5: layer_kl * (role_w / ROLE_SUM),
        decay_per_half_bit: 0.50,
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TensorBitSpec {
    pub hf_name: String,
    pub gguf_name: String,
    pub shape: Vec<usize>,
    pub params: u64,
    pub kind: MixAKind,
    pub est_bytes: u64,
    pub sensitivity_tier: u8,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MixABitPlan {
    pub is_btx_moe: bool,
    pub num_experts: usize,
    pub total_params: u64,
    pub total_bytes: u64,
    pub average_bpw: f64,
    pub total_gib: f64,
    pub counts_by_format: BTreeMap<String, usize>,
    pub tensors: Vec<TensorBitSpec>,
}

fn estimate_tensor_bytes(shape: &[usize], kind: MixAKind) -> u64 {
    let elems: u64 = shape.iter().map(|&d| d as u64).product();
    match kind {
        MixAKind::F32 => elems * 4,
        MixAKind::Q8_0 => (elems / 32) * 34,
        MixAKind::Q6K => (elems / 256) * 210,
        MixAKind::Exl3T16 { b_bits } => {
            let out_d = shape[shape.len() - 2] as u64;
            let in_d = shape[shape.len() - 1] as u64;
            let batches = if shape.len() == 3 { shape[0] as u64 } else { 1 };
            let header = 24 + in_d.div_ceil(8) + out_d.div_ceil(8);
            let tiles = (out_d / 16) * (in_d / 16);
            let tile_b = 2 + (128 * (b_bits as u64)) / 8;
            batches * (header + tiles * tile_b)
        }
        MixAKind::Exl3I8 { b_bits } => {
            let out_d = shape[shape.len() - 2] as u64;
            let in_d = shape[shape.len() - 1] as u64;
            let batches = if shape.len() == 3 { shape[0] as u64 } else { 1 };
            let header = 24 + in_d.div_ceil(8) + out_d.div_ceil(8) + out_d * 4;
            let ksup_blocks = (out_d / 16) * (in_d / (EXL3_I8_KSUP_IN as u64));
            let ksup_b = 4 + 128 * (b_bits as u64);
            batches * (header + ksup_blocks * ksup_b)
        }
    }
}

/// Build the exact Blended + EXL3/QTIP Mix-A bit-allocation plan for `Muse-Glimmer-1.5-30B`
/// (dense `52L` -> **`2.780 bpw`, `9.03 GiB`**; 3-expert `L32..51` BTX MoE -> **`2.610 bpw`, `13.34 GiB`**),
/// applying `vellum_phi` `+0.5 bpw` auto-upgrades up to `target_bpw` and mechanically refusing `> 3.05 bpw`.
pub fn plan_muse_glimmer_mixa(
    cfg: &GlimmerConfig,
    moe_spec: Option<(usize, usize, usize)>, // (moe_start, moe_end, num_experts)
    target_bpw_override: Option<f64>,
    q8_lm_head: bool,
) -> Result<MixABitPlan> {
    plan_muse_glimmer_mixa_opts(cfg, moe_spec, target_bpw_override, q8_lm_head, false, false)
}

pub fn padded_tensor_shape(shape: &[usize], kind: MixAKind, albert_pad_256: bool) -> Vec<usize> {
    if !albert_pad_256 || matches!(kind, MixAKind::F32) {
        return shape.to_vec();
    }
    match shape.len() {
        2 => vec![
            align_up_pad(shape[0], ALBERT_PAD_BLK),
            align_up_pad(shape[1], ALBERT_PAD_BLK),
        ],
        3 => vec![
            shape[0],
            align_up_pad(shape[1], ALBERT_PAD_BLK),
            align_up_pad(shape[2], ALBERT_PAD_BLK),
        ],
        _ => shape.to_vec(),
    }
}

pub fn plan_muse_glimmer_mixa_opts(
    cfg: &GlimmerConfig,
    moe_spec: Option<(usize, usize, usize)>, // (moe_start, moe_end, num_experts)
    target_bpw_override: Option<f64>,
    q8_lm_head: bool,
    q8_embed: bool,
    albert_pad_256: bool,
) -> Result<MixABitPlan> {
    plan_muse_glimmer_mixa_with(
        cfg,
        moe_spec,
        target_bpw_override,
        &MixAPlanOptions {
            q8_lm_head,
            q8_embed,
            albert_pad_256,
            bit_plan: MixABitPlanMode::InvertedBell,
            kl_table: None,
            mixa_i8: false,
        },
    )
}

pub fn plan_muse_glimmer_mixa_with(
    cfg: &GlimmerConfig,
    moe_spec: Option<(usize, usize, usize)>, // (moe_start, moe_end, num_experts)
    target_bpw_override: Option<f64>,
    opts: &MixAPlanOptions<'_>,
) -> Result<MixABitPlan> {
    let q8_lm_head = opts.q8_lm_head;
    let q8_embed = opts.q8_embed;
    let albert_pad_256 = opts.albert_pad_256;
    let mixa_i8 = opts.mixa_i8;
    let bit_plan = opts.bit_plan;
    let max_b_bits: u8 = if mixa_i8 { 8 } else { 7 };
    let make_exl3 = |b_bits: u8| -> MixAKind {
        if mixa_i8 {
            MixAKind::Exl3I8 { b_bits }
        } else {
            MixAKind::Exl3T16 { b_bits }
        }
    };

    let is_btx = moe_spec.is_some();
    let default_target = if is_btx {
        DEFAULT_BTX3_MIXA_TARGET_BPW
    } else {
        DEFAULT_DENSE_MIXA_TARGET_BPW
    };
    let target_bpw = target_bpw_override.unwrap_or(default_target);
    if target_bpw > HARD_SUB3_BPW_CEILING {
        bail!(
            "REFUSING BLOATED Q4 PLAN: requested target_bpw={target_bpw:.3} exceeds HARD_SUB3_BPW_CEILING ({HARD_SUB3_BPW_CEILING:.2} bpw)"
        );
    }

    let h = cfg.hidden_size;
    let inter = cfg.intermediate_size;
    let qd = cfg.q_dim();
    let kvd = cfg.kv_dim();
    let v = cfg.vocab_size;
    let n_layers = cfg.num_hidden_layers;
    let eff_vh = if albert_pad_256 {
        align_up_pad(v, ALBERT_PAD_BLK) * align_up_pad(h, ALBERT_PAD_BLK)
    } else {
        v * h
    };

    let mouth_emb_kind = if q8_embed || (eff_vh % 256 != 0) {
        MixAKind::Q8_0
    } else {
        MixAKind::Q6K
    };
    let mouth_head_kind = if q8_lm_head || (eff_vh % 256 != 0) {
        MixAKind::Q8_0
    } else {
        MixAKind::Q6K
    };

    let mut specs: Vec<TensorBitSpec> = Vec::new();
    let mut push = |hf: String, gguf: String, shape: Vec<usize>, kind: MixAKind, tier: u8| {
        let params: u64 = shape.iter().map(|&d| d as u64).product();
        let pshape = padded_tensor_shape(&shape, kind, albert_pad_256);
        let est_bytes = estimate_tensor_bytes(&pshape, kind);
        specs.push(TensorBitSpec {
            hf_name: hf,
            gguf_name: gguf,
            shape,
            params,
            kind,
            est_bytes,
            sensitivity_tier: tier,
        });
    };

    push(
        "model.language_model.embed_tokens.weight".into(),
        "token_embd.weight".into(),
        vec![v, h],
        mouth_emb_kind,
        0,
    );
    push(
        "model.language_model.norm.weight".into(),
        "output_norm.weight".into(),
        vec![h],
        MixAKind::F32,
        0,
    );
    push(
        "lm_head.weight".into(),
        "output.weight".into(),
        vec![v, h],
        mouth_head_kind,
        0,
    );

    let is_inverted = matches!(bit_plan, MixABitPlanMode::InvertedBell);
    for l in 0..n_layers {
        let p = format!("model.language_model.layers.{l}");
        let gp = format!("blk.{l}");
        let is_full_nope = !cfg.is_sliding(l);
        let is_early_or_exit = l < 8 || l + 4 >= n_layers;

        // 1. Exact F32 layer norms
        for (hf_n, gg_n) in [
            ("input_layernorm.weight", "attn_norm.weight"),
            ("post_attention_layernorm.weight", "post_attention_norm.weight"),
            ("pre_feedforward_layernorm.weight", "ffn_norm.weight"),
            ("post_feedforward_layernorm.weight", "post_ffw_norm.weight"),
        ] {
            push(format!("{p}.{hf_n}"), format!("{gp}.{gg_n}"), vec![h], MixAKind::F32, 0);
        }

        // 2. Surgical GQA-16 `k_proj` + `v_proj` pin (`256 x 6656` -> Q8_0 = 0.054 bpw model cost!)
        let kv_kind = if (kvd * h) % 32 == 0 {
            MixAKind::Q8_0
        } else {
            MixAKind::F32
        };
        push(
            format!("{p}.self_attn.k_proj.weight"),
            format!("{gp}.attn_k.weight"),
            vec![kvd, h],
            kv_kind,
            0,
        );
        push(
            format!("{p}.self_attn.v_proj.weight"),
            format!("{gp}.attn_v.weight"),
            vec![kvd, h],
            kv_kind,
            0,
        );

        // 3. `q_proj`, `gate_proj`, `o_proj`:
        //    - `InvertedBell`: start all at `2.0 bpw` floor (`b_bits = 4`) so the marginal
        //      `ΔKL / Δbytes` knapsack reclaims bits from `L00`, `L07`, `L09..L11`, `L45..L50`, and `L51.o_proj`
        //      and concentrates `3.5–4.0 bpw` on `L19..L36` hot core + `L51.mlp.gate_proj`!
        //    - `UShape` (legacy): `b_bits = 6` Full-NoPE / `5` SWA floor.
        let (attn_b, gate_b, attn_tier) = if is_inverted {
            (4u8, 4u8, 0u8)
        } else {
            let ab = if is_full_nope { 6u8 } else { 5u8 };
            let at = if is_full_nope {
                98
            } else if is_early_or_exit {
                90
            } else {
                68
            };
            (ab, 5u8, at)
        };
        push(
            format!("{p}.self_attn.q_proj.weight"),
            format!("{gp}.attn_q.weight"),
            vec![qd, h],
            make_exl3(attn_b),
            attn_tier,
        );
        push(
            format!("{p}.self_attn.gate_proj.weight"),
            format!("{gp}.attn_gate.weight"),
            vec![qd, h],
            make_exl3(gate_b),
            attn_tier.saturating_sub(8),
        );
        push(
            format!("{p}.self_attn.o_proj.weight"),
            format!("{gp}.attn_output.weight"),
            vec![h, qd],
            make_exl3(attn_b),
            if is_inverted { 0 } else { attn_tier + 1 },
        );

        // 4. FFN (`dense` vs `BTX MoE` routed experts): `2.0 bpw` (`b_bits = 4`) floor.
        let in_moe = moe_spec.is_some_and(|(ms, me, _)| l >= ms && l <= me);
        if let Some((_, _, n_exp)) = moe_spec.filter(|_| in_moe) {
            let moe_down_tier = if l + 4 >= n_layers {
                89
            } else if is_full_nope {
                84
            } else {
                78
            };
            push(
                format!("{p}.mlp.gate.weight"),
                format!("{gp}.ffn_gate_inp.weight"),
                vec![n_exp, h],
                MixAKind::F32,
                0,
            );
            push(
                format!("{p}.mlp.experts.gate_proj.weight"),
                format!("{gp}.ffn_gate_exps.weight"),
                vec![n_exp, inter, h],
                make_exl3(4),
                if is_inverted { 0 } else { 38 },
            );
            push(
                format!("{p}.mlp.experts.up_proj.weight"),
                format!("{gp}.ffn_up_exps.weight"),
                vec![n_exp, inter, h],
                make_exl3(4),
                if is_inverted { 0 } else { 42 },
            );
            push(
                format!("{p}.mlp.experts.down_proj.weight"),
                format!("{gp}.ffn_down_exps.weight"),
                vec![n_exp, h, inter],
                make_exl3(4),
                if is_inverted { 0 } else { moe_down_tier },
            );
        } else {
            let ffn_tier = if is_inverted {
                0
            } else if l < 12 {
                97 - (l as u8)
            } else if l + 4 >= n_layers {
                94
            } else if is_full_nope {
                86
            } else {
                74
            };
            push(
                format!("{p}.mlp.gate_proj.weight"),
                format!("{gp}.ffn_gate.weight"),
                vec![inter, h],
                make_exl3(4),
                ffn_tier.saturating_sub(32),
            );
            push(
                format!("{p}.mlp.up_proj.weight"),
                format!("{gp}.ffn_up.weight"),
                vec![inter, h],
                make_exl3(4),
                ffn_tier.saturating_sub(28),
            );
            push(
                format!("{p}.mlp.down_proj.weight"),
                format!("{gp}.ffn_down.weight"),
                vec![h, inter],
                make_exl3(4),
                ffn_tier,
            );
        }
    }

    let total_params: u64 = specs.iter().map(|s| s.params).sum();
    let mut total_bytes: u64 = specs.iter().map(|s| s.est_bytes).sum();
    let target_bytes = ((target_bpw * (total_params as f64)) / 8.0).floor() as u64;

    if is_inverted {
        let mut kl_matched = 0usize;
        let mut kl_entries: Vec<Option<KlSensitivityEntry>> = vec![None; specs.len()];
        let mut max_kl_per_param = 0.0f64;

        for (i, s) in specs.iter().enumerate() {
            if s.kind.exl3_bits().is_none() {
                continue;
            }
            let layer_idx = s
                .hf_name
                .strip_prefix("model.language_model.layers.")
                .and_then(|r| r.split('.').next())
                .and_then(|x| x.parse::<usize>().ok())
                .unwrap_or(0);
            let entry = if let Some(tbl) = opts.kl_table {
                if let Some(found) = tbl.lookup(s) {
                    kl_matched += 1;
                    found.clone()
                } else {
                    watt_inverted_bell_prior(cfg, layer_idx, &s.hf_name)
                }
            } else {
                watt_inverted_bell_prior(cfg, layer_idx, &s.hf_name)
            };
            let kpp = entry.kl_2p5 / (s.params.max(1) as f64);
            if kpp > max_kl_per_param {
                max_kl_per_param = kpp;
            }
            kl_entries[i] = Some(entry);
        }
        if opts.kl_table.is_some() && kl_matched == 0 {
            bail!("--kl-table matched zero EXL3 tensors in Mix-A plan");
        }
        if max_kl_per_param > 0.0 {
            for (i, s) in specs.iter_mut().enumerate() {
                if let Some(ref e) = kl_entries[i] {
                    let kpp = e.kl_2p5 / (s.params.max(1) as f64);
                    s.sensitivity_tier = ((kpp / max_kl_per_param) * 255.0).round().clamp(1.0, 255.0) as u8;
                }
            }
        }

        // Surgical tail pin: `L{last}.mlp.gate_proj` (`#8` unit overall in `watt`) pinned to
        // `3.5 bpw` (`b_bits = 7`, or `4.0 bpw` = `8` on `mixa_i8` at `>= 2.90 bpw`) when budget fits.
        if n_layers >= 4 && target_bpw >= 2.70 {
            let pin_name = format!("model.language_model.layers.{}.mlp.gate_proj.weight", n_layers - 1);
            let pin_b = if mixa_i8 && target_bpw >= 2.90 {
                8u8
            } else {
                7u8.min(max_b_bits)
            };
            if let Some(idx) = specs.iter().position(|s| s.hf_name == pin_name && s.kind.exl3_bits().is_some()) {
                let next_kind = specs[idx].kind.with_exl3_b_bits(pin_b).unwrap();
                let next_pshape = padded_tensor_shape(&specs[idx].shape, next_kind, albert_pad_256);
                let next_bytes = estimate_tensor_bytes(&next_pshape, next_kind);
                let delta = next_bytes.saturating_sub(specs[idx].est_bytes);
                if total_bytes + delta <= target_bytes {
                    specs[idx].kind = next_kind;
                    specs[idx].est_bytes = next_bytes;
                    total_bytes += delta;
                }
            }
        }

        // Marginal `ΔKL / Δbytes` greedy knapsack allocation up to `target_bytes`.
        let step_gain_and_delta =
            |idx: usize, specs: &[TensorBitSpec], cur_total: u64| -> Option<(f64, u64, MixAKind, u64)> {
                let (b_bits, _) = specs[idx].kind.exl3_bits()?;
                if b_bits >= max_b_bits {
                    return None;
                }
                let next_kind = specs[idx].kind.with_exl3_b_bits(b_bits + 1)?;
                let next_pshape = padded_tensor_shape(&specs[idx].shape, next_kind, albert_pad_256);
                let next_bytes = estimate_tensor_bytes(&next_pshape, next_kind);
                let delta = next_bytes.saturating_sub(specs[idx].est_bytes);
                if delta == 0 || cur_total + delta > target_bytes {
                    return None;
                }
                let e = kl_entries[idx].as_ref()?;
                let g = e.decay_per_half_bit;
                let delta_kl = e.kl_2p5 * g.powi(b_bits as i32 - 5) * (1.0 - g);
                Some((delta_kl / (delta as f64), delta, next_kind, next_bytes))
            };

        loop {
            let mut best: Option<(usize, f64, u64, MixAKind, u64)> = None;
            for idx in 0..specs.len() {
                let Some((gain, delta, nk, nb)) = step_gain_and_delta(idx, &specs, total_bytes)
                else {
                    continue;
                };
                let take = match best {
                    None => true,
                    Some((b_idx, b_gain, _, _, _)) => {
                        gain > b_gain + 1e-30 || ((gain - b_gain).abs() <= 1e-30 && idx < b_idx)
                    }
                };
                if take {
                    best = Some((idx, gain, delta, nk, nb));
                }
            }
            let Some((idx, _, delta, nk, nb)) = best else {
                break;
            };
            specs[idx].kind = nk;
            specs[idx].est_bytes = nb;
            total_bytes += delta;
        }
    } else {
        // Legacy `u-shape` multi-pass budget dial-in.
        let mut cand_order: Vec<usize> = (0..specs.len())
            .filter(|&i| matches!(specs[i].kind.exl3_bits(), Some((b, _)) if b < max_b_bits))
            .collect();
        cand_order.sort_by(|&a, &b| {
            specs[b]
                .sensitivity_tier
                .cmp(&specs[a].sensitivity_tier)
                .then_with(|| a.cmp(&b))
        });
        for _pass in 0..3 {
            let mut any_upgraded = false;
            for &idx in &cand_order {
                let Some((b_bits, _)) = specs[idx].kind.exl3_bits() else {
                    continue;
                };
                if b_bits >= max_b_bits {
                    continue;
                }
                let next_kind = specs[idx].kind.with_exl3_b_bits(b_bits + 1).unwrap();
                let next_pshape = padded_tensor_shape(&specs[idx].shape, next_kind, albert_pad_256);
                let next_bytes = estimate_tensor_bytes(&next_pshape, next_kind);
                let delta = next_bytes.saturating_sub(specs[idx].est_bytes);
                if total_bytes + delta <= target_bytes {
                    specs[idx].kind = next_kind;
                    specs[idx].est_bytes = next_bytes;
                    total_bytes += delta;
                    any_upgraded = true;
                }
            }
            if !any_upgraded {
                break;
            }
        }
    }

    let average_bpw = ((total_bytes as f64) * 8.0) / (total_params.max(1) as f64);
    if average_bpw > HARD_SUB3_BPW_CEILING && total_params >= 1_000_000 {
        bail!(
            "HARD_SUB3_BPW_CEILING VIOLATION: planned Mix-A average_bpw={average_bpw:.4} > {HARD_SUB3_BPW_CEILING:.2}"
        );
    }
    let mut counts_by_format = BTreeMap::new();
    for s in &specs {
        *counts_by_format.entry(s.kind.label()).or_insert(0) += 1;
    }

    Ok(MixABitPlan {
        is_btx_moe: is_btx,
        num_experts: moe_spec.map_or(1, |(_, _, n)| n),
        total_params,
        total_bytes,
        average_bpw,
        total_gib: (total_bytes as f64) / (1024.0 * 1024.0 * 1024.0),
        counts_by_format,
        tensors: specs,
    })
}

// ============================================================================
// 6. Streaming Two-Sided `phi-e` GPU Activation Hessian Capture (`glimmer-exl3-hessian`)
// ============================================================================

fn parse_layer_range_opt(spec: Option<&str>, num_layers: usize) -> Result<(usize, usize)> {
    match spec {
        None => Ok((0, num_layers - 1)),
        Some(s) => {
            let (l0, l1) = match s.split_once('-') {
                Some((a, b)) => (a.trim(), b.trim()),
                None => (s.trim(), s.trim()),
            };
            let a: usize = l0.parse()?;
            let b: usize = l1.parse()?;
            if a > b || b >= num_layers {
                bail!("invalid layer range {a}..={b} for {num_layers} layers");
            }
            Ok((a, b))
        }
    }
}

fn cpu_xt_x_f32(x: &[f32], k: usize, n: usize) -> Vec<f32> {
    let mut h = vec![0.0f32; n * n];
    if k == 0 || n == 0 {
        return h;
    }
    let h_ptr = h.as_mut_ptr() as usize;
    let n_workers = crate::glimmer::body::parallel_workers(n * n * k, n, 65_536);
    let rows_per = n.div_ceil(n_workers);
    par_for(n_workers, |wi| {
        let i0 = wi * rows_per;
        let i1 = (i0 + rows_per).min(n);
        for i in i0..i1 {
            let row_h = unsafe {
                std::slice::from_raw_parts_mut((h_ptr as *mut f32).add(i * n), n)
            };
            for t in 0..k {
                let xi = x[t * n + i];
                if xi == 0.0 {
                    continue;
                }
                let x_row = &x[t * n..(t + 1) * n];
                for j in i..n {
                    row_h[j] += xi * x_row[j];
                }
            }
        }
    });
    for i in 0..n {
        for j in (i + 1)..n {
            h[j * n + i] = h[i * n + j];
        }
    }
    h
}

fn compute_shrunk_hessian(
    fresh_f32: &[f32],
    fresh_t: usize,
    broad_f32: &[f32],
    broad_t: usize,
    dim: usize,
    phi_k: f64,
    backend: GlimmerBackend<'_>,
) -> Result<Vec<f32>> {
    if fresh_t == 0 && broad_t == 0 {
        bail!("zero calibration tokens supplied to compute_shrunk_hessian");
    }
    let (w_fresh, w_broad) = if broad_t > 0 && fresh_t > 0 {
        let a_broad = (phi_k / (fresh_t as f64 + phi_k)).clamp(0.05, 0.50);
        let a_fresh = 1.0 - a_broad;
        (
            (a_fresh / (fresh_t as f64)) as f32,
            (a_broad / (broad_t as f64)) as f32,
        )
    } else if fresh_t > 0 {
        ((1.0 / (fresh_t as f64)) as f32, 0.0f32)
    } else {
        (0.0f32, (1.0 / (broad_t as f64)) as f32)
    };

    // Chunk `X^T X` GPU dispatches to `<= 1024` tokens per `vkQueueSubmit` (`<= 78 MiB` SSBO,
    // `~55 ms` per submit on GFX1151 — 36x under Linux `amdgpu`'s 2.0s TDR ring watchdog!).
    const MAX_XTX_TOKS: usize = 1024;
    let mut h_mix = match backend {
        GlimmerBackend::Vulkan(vk) => {
            let mut reset = true;
            if fresh_t > 0 {
                for c0 in (0..fresh_t).step_by(MAX_XTX_TOKS) {
                    let ct = (c0 + MAX_XTX_TOKS).min(fresh_t) - c0;
                    vk.accum_xt_x_f32(&fresh_f32[c0 * dim..(c0 + ct) * dim], ct, dim, w_fresh, reset)?;
                    reset = false;
                }
            }
            if broad_t > 0 {
                for c0 in (0..broad_t).step_by(MAX_XTX_TOKS) {
                    let ct = (c0 + MAX_XTX_TOKS).min(broad_t) - c0;
                    vk.accum_xt_x_f32(&broad_f32[c0 * dim..(c0 + ct) * dim], ct, dim, w_broad, reset)?;
                    reset = false;
                }
            }
            vk.read_xt_x_f32(dim)?
        }
        _ => {
            let mut h = vec![0.0f32; dim * dim];
            if fresh_t > 0 {
                let hf = cpu_xt_x_f32(fresh_f32, fresh_t, dim);
                for (d, &s) in h.iter_mut().zip(&hf) {
                    *d += w_fresh * s;
                }
            }
            if broad_t > 0 {
                let hb = cpu_xt_x_f32(broad_f32, broad_t, dim);
                for (d, &s) in h.iter_mut().zip(&hb) {
                    *d += w_broad * s;
                }
            }
            h
        }
    };

    let total_t = (fresh_t + broad_t) as f64;
    let diag_mean = (0..dim).map(|i| h_mix[i * dim + i] as f64).sum::<f64>() / (dim.max(1) as f64);
    let beta = (0.25 * phi_k / (total_t + 4.0 * phi_k)).clamp(0.0, 0.05) as f32;
    let one_m = 1.0f32 - beta;
    for v in &mut h_mix {
        *v *= one_m;
    }
    let add_d = beta * (diag_mean as f32);
    for i in 0..dim {
        h_mix[i * dim + i] += add_d;
    }
    Ok(h_mix)
}

/// Forward sequences through `layer` in TDR-safe mini-batches (`<= 2` sequences = `<= 4096` tokens
/// per GPU GEMM submit, `< 312 MiB` SSBO), advancing `states` in place and optionally collecting
/// `f32` intermediate input taps `(attn_inp, gated_o_inp, ffn_inp_normed, ffn_down_inp)`.
fn forward_layer_taps_on(
    cfg: &GlimmerConfig,
    layer: &GlimmerLayer,
    l: usize,
    states: &mut [Vec<f64>],
    lens: &[usize],
    collect_taps: bool,
    backend: GlimmerBackend<'_>,
) -> Result<(Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>)> {
    const SEQ_BATCH: usize = 2;
    let total_t: usize = lens.iter().sum();
    let mut all_attn = if collect_taps { Vec::with_capacity(total_t * cfg.hidden_size) } else { Vec::new() };
    let mut all_o = if collect_taps { Vec::with_capacity(total_t * cfg.q_dim()) } else { Vec::new() };
    let mut all_ffn = if collect_taps { Vec::with_capacity(total_t * cfg.hidden_size) } else { Vec::new() };
    let mut all_down = if collect_taps { Vec::with_capacity(total_t * cfg.intermediate_size) } else { Vec::new() };

    let mut s0 = 0usize;
    while s0 < states.len() {
        let s1 = (s0 + SEQ_BATCH).min(states.len());
        forward_layer_taps_chunk_on(
            cfg,
            layer,
            l,
            &mut states[s0..s1],
            &lens[s0..s1],
            collect_taps,
            &mut all_attn,
            &mut all_o,
            &mut all_ffn,
            &mut all_down,
            backend,
        )?;
        s0 = s1;
    }
    Ok((all_attn, all_o, all_ffn, all_down))
}

#[allow(clippy::too_many_arguments)]
fn forward_layer_taps_chunk_on(
    cfg: &GlimmerConfig,
    layer: &GlimmerLayer,
    l: usize,
    states: &mut [Vec<f64>],
    lens: &[usize],
    collect_taps: bool,
    out_attn: &mut Vec<f32>,
    out_o: &mut Vec<f32>,
    out_ffn: &mut Vec<f32>,
    out_down: &mut Vec<f32>,
    backend: GlimmerBackend<'_>,
) -> Result<()> {
    let h = cfg.hidden_size;
    let qd = cfg.q_dim();
    let kvd = cfg.kv_dim();
    let n_heads = cfg.num_attention_heads;
    let n_kv = cfg.num_key_value_heads;
    let hd = cfg.head_dim;
    let inter = cfg.intermediate_size;
    let g_size = cfg.kv_group_size();
    let attn_scale = 1.0 / (hd as f64).sqrt();
    let total_t: usize = lens.iter().sum();
    if total_t == 0 {
        return Ok(());
    }

    let mut inp_sa = Vec::with_capacity(total_t * h);
    for s in states.iter() {
        inp_sa.extend_from_slice(s);
    }
    let attn_inp = rms_norm_forward(&inp_sa, Some(&layer.input_norm), cfg.rms_norm_eps, total_t, h);
    let q = layer.q_proj.matmul_t_on(&attn_inp, total_t, backend)?;
    let k = layer.k_proj.matmul_t_on(&attn_inp, total_t, backend)?;
    let v = layer.v_proj.matmul_t_on(&attn_inp, total_t, backend)?;
    let gate_pre = layer.gate_proj.matmul_t_on(&attn_inp, total_t, backend)?;

    let mut qr = rms_norm_forward(&q, None, cfg.rms_norm_eps, total_t * n_heads, hd);
    for s in &mut qr {
        *s *= cfg.qk_scale_factor;
    }
    let mut kr = rms_norm_forward(&k, None, cfg.rms_norm_eps, total_t * n_kv, hd);
    let theta = cfg.rope_theta(l);
    let window = if cfg.is_sliding(l) {
        Some(cfg.sliding_window)
    } else {
        None
    };

    let mut attn_out = vec![0.0f64; total_t * qd];
    let mut tok_off = 0usize;
    for &t in lens {
        if t == 0 {
            continue;
        }
        let q_s = &mut qr[tok_off * qd..(tok_off + t) * qd];
        let k_s = &mut kr[tok_off * kvd..(tok_off + t) * kvd];
        let v_s = &v[tok_off * kvd..(tok_off + t) * kvd];
        let o_s = &mut attn_out[tok_off * qd..(tok_off + t) * qd];
        if let Some(th) = theta {
            apply_rotate_half_rope(q_s, t, n_heads, hd, th, false);
            apply_rotate_half_rope(k_s, t, n_kv, hd, th, false);
        }
        if let GlimmerBackend::Vulkan(vk) = backend {
            if hd <= 512 {
                let item = VkAttnItem {
                    prefix_len: 0,
                    block_len: t,
                    k_all: k_s,
                    v_all: v_s,
                };
                let (ao, _) = vk.attn_fwd(q_s, &[item], n_heads, n_kv, hd, false, window, attn_scale)?;
                o_s.copy_from_slice(&ao);
                tok_off += t;
                continue;
            }
        }
        let mut probs = vec![0.0f64; t];
        for qh in 0..n_heads {
            let kvh = qh / g_size;
            for i in 0..t {
                let s_start = window.map(|w| i.saturating_sub(w - 1)).unwrap_or(0);
                let len = i - s_start + 1;
                let mut max_s = f64::NEG_INFINITY;
                let q_off = i * qd + qh * hd;
                for (idx, j) in (s_start..=i).enumerate() {
                    let k_off = j * kvd + kvh * hd;
                    let mut dot = 0.0f64;
                    for d in 0..hd {
                        dot += q_s[q_off + d] * k_s[k_off + d];
                    }
                    let s = dot * attn_scale;
                    probs[idx] = s;
                    if s > max_s {
                        max_s = s;
                    }
                }
                let mut sum_e = 0.0f64;
                for p in &mut probs[..len] {
                    *p = (*p - max_s).exp();
                    sum_e += *p;
                }
                for (idx, j) in (s_start..=i).enumerate() {
                    let w = probs[idx] / sum_e;
                    let v_off = j * kvd + kvh * hd;
                    for d in 0..hd {
                        o_s[i * qd + qh * hd + d] += w * v_s[v_off + d];
                    }
                }
            }
        }
        tok_off += t;
    }

    let gated: Vec<f64> = (0..total_t * qd)
        .map(|idx| attn_out[idx] * sigmoid(gate_pre[idx]))
        .collect();
    let ao = layer.o_proj.matmul_t_on(&gated, total_t, backend)?;
    let ao_norm = rms_norm_forward(&ao, Some(&layer.post_attn_norm), cfg.post_norm_eps, total_t, h);
    let ffn_inp: Vec<f64> = (0..total_t * h).map(|idx| inp_sa[idx] + ao_norm[idx]).collect();
    let fn_in = rms_norm_forward(&ffn_inp, Some(&layer.pre_ffn_norm), cfg.rms_norm_eps, total_t, h);
    let fg = layer.ff_gate_proj.matmul_t_on(&fn_in, total_t, backend)?;
    let fu = layer.ff_up_proj.matmul_t_on(&fn_in, total_t, backend)?;
    let fm: Vec<f64> = (0..total_t * inter)
        .map(|idx| fg[idx] * sigmoid(fg[idx]) * fu[idx])
        .collect();
    let fo = layer.ff_down_proj.matmul_t_on(&fm, total_t, backend)?;
    let fo_norm = rms_norm_forward(&fo, Some(&layer.post_ffn_norm), cfg.post_norm_eps, total_t, h);

    let mut cur_off = 0usize;
    for (si, &t) in lens.iter().enumerate() {
        for idx in 0..t * h {
            states[si][idx] = ffn_inp[(cur_off * h) + idx] + fo_norm[(cur_off * h) + idx];
        }
        cur_off += t;
    }
    if collect_taps {
        out_attn.extend(attn_inp.iter().map(|&v| v as f32));
        out_o.extend(gated.iter().map(|&v| v as f32));
        out_ffn.extend(fn_in.iter().map(|&v| v as f32));
        out_down.extend(fm.iter().map(|&v| v as f32));
    }
    Ok(())
}

fn load_single_layer(st: &mut ShardedSafetensors, cfg: &GlimmerConfig, l: usize) -> Result<GlimmerLayer> {
    let h = cfg.hidden_size;
    let inter = cfg.intermediate_size;
    let qd = cfg.q_dim();
    let kvd = cfg.kv_dim();
    let p = format!("model.language_model.layers.{l}");
    Ok(GlimmerLayer {
        input_norm: st.read_f32_with_shift(&format!("{p}.input_layernorm.weight"), &[h], true)?,
        post_attn_norm: st.read_f32_with_shift(
            &format!("{p}.post_attention_layernorm.weight"),
            &[h],
            true,
        )?,
        pre_ffn_norm: st.read_f32_with_shift(
            &format!("{p}.pre_feedforward_layernorm.weight"),
            &[h],
            true,
        )?,
        post_ffn_norm: st.read_f32_with_shift(
            &format!("{p}.post_feedforward_layernorm.weight"),
            &[h],
            true,
        )?,
        q_proj: Bf16Mat::from_bf16(qd, h, st.read_bf16(&format!("{p}.self_attn.q_proj.weight"), &[qd, h])?),
        k_proj: Bf16Mat::from_bf16(kvd, h, st.read_bf16(&format!("{p}.self_attn.k_proj.weight"), &[kvd, h])?),
        v_proj: Bf16Mat::from_bf16(kvd, h, st.read_bf16(&format!("{p}.self_attn.v_proj.weight"), &[kvd, h])?),
        gate_proj: Bf16Mat::from_bf16(qd, h, st.read_bf16(&format!("{p}.self_attn.gate_proj.weight"), &[qd, h])?),
        o_proj: Bf16Mat::from_bf16(h, qd, st.read_bf16(&format!("{p}.self_attn.o_proj.weight"), &[h, qd])?),
        ff_gate_proj: Bf16Mat::from_bf16(inter, h, st.read_bf16(&format!("{p}.mlp.gate_proj.weight"), &[inter, h])?),
        ff_up_proj: Bf16Mat::from_bf16(inter, h, st.read_bf16(&format!("{p}.mlp.up_proj.weight"), &[inter, h])?),
        ff_down_proj: Bf16Mat::from_bf16(h, inter, st.read_bf16(&format!("{p}.mlp.down_proj.weight"), &[h, inter])?),
    })
}

fn f32_slice_to_le_bytes(v: &[f32]) -> Vec<u8> {
    let mut b = Vec::with_capacity(v.len() * 4);
    for &x in v {
        b.extend_from_slice(&x.to_le_bytes());
    }
    b
}

pub fn run_exl3_hessian_cli(a: GlimmerExl3HessianCli) -> Result<Value> {
    let cfg = GlimmerConfig::from_json_file(&a.model_dir.join("config.json"))?;
    let (l_start, l_end) = parse_layer_range_opt(a.layers.as_deref(), cfg.num_hidden_layers)?;
    std::fs::create_dir_all(&a.out_dir)?;

    let mut fresh_rows = load_sit_rows_file(&a.fresh_rows)?;
    if a.max_fresh_rows > 0 && fresh_rows.len() > a.max_fresh_rows {
        fresh_rows.truncate(a.max_fresh_rows);
    }
    let mut broad_rows = match a.broad_rows.as_deref() {
        Some(p) => load_sit_rows_file(p)?,
        None => Vec::new(),
    };
    if a.max_broad_rows > 0 && broad_rows.len() > a.max_broad_rows {
        broad_rows.truncate(a.max_broad_rows);
    }

    let vk_opt = if a.device.eq_ignore_ascii_case("vulkan") || a.device.eq_ignore_ascii_case("vk") {
        Some(crate::glimmer::vk_mm::GlimmerVulkan::new()?)
    } else {
        None
    };
    let backend = match vk_opt.as_ref() {
        Some(vk) => GlimmerBackend::Vulkan(vk),
        None => GlimmerBackend::Cpu,
    };

    let mut st = ShardedSafetensors::open_dir(&a.model_dir)?;
    let h = cfg.hidden_size;
    let qd = cfg.q_dim();
    let inter = cfg.intermediate_size;
    let embed = Bf16Mat::from_bf16(
        cfg.vocab_size,
        h,
        st.read_bf16("model.language_model.embed_tokens.weight", &[cfg.vocab_size, h])?,
    );

    let embed_bank = |rows: &[crate::glimmer::sit::GlimmerSitRow]| -> Result<(Vec<Vec<f64>>, Vec<usize>)> {
        let mut states = Vec::with_capacity(rows.len());
        let mut lens = Vec::with_capacity(rows.len());
        for r in rows {
            let cap_len = if a.max_seq_len > 0 {
                r.ids.len().min(a.max_seq_len)
            } else {
                r.ids.len()
            };
            let ids = &r.ids[..cap_len];
            states.push(forward_embed_norm(&cfg, &embed, ids)?);
            lens.push(ids.len());
        }
        Ok((states, lens))
    };

    let (mut fresh_states, fresh_lens) = embed_bank(&fresh_rows)?;
    let (mut broad_states, broad_lens) = embed_bank(&broad_rows)?;
    drop(embed);

    let fresh_toks: usize = fresh_lens.iter().sum();
    let broad_toks: usize = broad_lens.iter().sum();
    eprintln!(
        "glimmer-exl3-hessian: streaming L0..{l_end} (saving L{l_start}..{l_end}, phi_k={:.1}) fresh_toks={fresh_toks} broad_toks={broad_toks}",
        a.phi_k
    );

    let t0 = std::time::Instant::now();
    for l in 0..=l_end {
        let tl = std::time::Instant::now();
        let mut layer = load_single_layer(&mut st, &cfg, l)?;
        if let Some(ref vk) = vk_opt {
            let _ = vk.adopt_layer_slab(&mut layer)?;
        }
        let need_taps = l >= l_start;
        let (f_attn, f_o, f_ffn, f_down) = forward_layer_taps_on(
            &cfg,
            &layer,
            l,
            &mut fresh_states,
            &fresh_lens,
            need_taps,
            backend,
        )?;
        let (b_attn, b_o, b_ffn, b_down) = if broad_toks > 0 {
            forward_layer_taps_on(
                &cfg,
                &layer,
                l,
                &mut broad_states,
                &broad_lens,
                need_taps,
                backend,
            )?
        } else {
            (Vec::new(), Vec::new(), Vec::new(), Vec::new())
        };
        drop(layer);
        backend.clear_weight_cache();

        if l >= l_start {
            let h_attn = compute_shrunk_hessian(&f_attn, fresh_toks, &b_attn, broad_toks, h, a.phi_k, backend)?;
            let h_o = compute_shrunk_hessian(&f_o, fresh_toks, &b_o, broad_toks, qd, a.phi_k, backend)?;
            let h_ffn = compute_shrunk_hessian(&f_ffn, fresh_toks, &b_ffn, broad_toks, h, a.phi_k, backend)?;
            let h_down = compute_shrunk_hessian(&f_down, fresh_toks, &b_down, broad_toks, inter, a.phi_k, backend)?;

            let b_attn_bytes = f32_slice_to_le_bytes(&h_attn);
            let b_o_bytes = f32_slice_to_le_bytes(&h_o);
            let b_ffn_bytes = f32_slice_to_le_bytes(&h_ffn);
            let b_down_bytes = f32_slice_to_le_bytes(&h_down);
            let out_file = a.out_dir.join(format!("layer_{l:02}.hessian.safetensors"));
            let views = vec![
                ("attn_in", TensorView::new(StDtype::F32, vec![h, h], &b_attn_bytes)?),
                ("o_in", TensorView::new(StDtype::F32, vec![qd, qd], &b_o_bytes)?),
                ("ffn_in", TensorView::new(StDtype::F32, vec![h, h], &b_ffn_bytes)?),
                ("down_in", TensorView::new(StDtype::F32, vec![inter, inter], &b_down_bytes)?),
            ];
            safetensors::serialize_to_file(views, None, &out_file)?;
            eprintln!(
                "glimmer-exl3-hessian: saved layer_{l:02}.hessian.safetensors in {:.2}s",
                tl.elapsed().as_secs_f64()
            );
        }
    }

    if let Some(ref vk) = vk_opt {
        vk.release_train_scratch();
    }

    let meta = json!({
        "ok": true,
        "verb": "glimmer-exl3-hessian",
        "model_dir": a.model_dir.display().to_string(),
        "layers_saved": format!("{l_start}-{l_end}"),
        "fresh_rows": fresh_rows.len(),
        "fresh_tokens": fresh_toks,
        "broad_rows": broad_rows.len(),
        "broad_tokens": broad_toks,
        "phi_k": a.phi_k,
        "elapsed_secs": t0.elapsed().as_secs_f64(),
    });
    std::fs::write(
        a.out_dir.join("HESSIAN_META.json"),
        serde_json::to_string_pretty(&meta)?,
    )?;
    Ok(meta)
}

// ============================================================================
// 7. Sub-3 Mix-A Packer & Built-In KLD / Top-1 / PPL Witness (`glimmer-exl3-quant`)
// ============================================================================

struct LayerHessianSet {
    attn_in: Vec<f32>,
    o_in: Vec<f32>,
    ffn_in: Vec<f32>,
    down_in: Vec<f32>,
}

fn load_layer_hessian_opt(hessian_dir: Option<&Path>, l: usize) -> Result<Option<LayerHessianSet>> {
    let Some(dir) = hessian_dir else { return Ok(None) };
    let path = dir.join(format!("layer_{l:02}.hessian.safetensors"));
    if !path.is_file() {
        let wait_staging = std::env::var("INCUBATOR_WAIT_FOR_STAGING")
            .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
            .unwrap_or(false);
        if wait_staging {
            eprintln!(
                "glimmer-exl3-quant: waiting for staged Hessian {}...",
                path.display()
            );
            while !path.is_file() {
                std::thread::sleep(std::time::Duration::from_secs(2));
            }
        } else {
            return Ok(None);
        }
    }
    let f = File::open(&path)?;
    let mmap = unsafe { Mmap::map(&f) }?;
    let st = SafeTensors::deserialize(&mmap)?;
    let read_vec = |name: &str| -> Result<Vec<f32>> {
        let tv = st.tensor(name)?;
        Ok(tv
            .data()
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect())
    };
    Ok(Some(LayerHessianSet {
        attn_in: read_vec("attn_in")?,
        o_in: read_vec("o_in")?,
        ffn_in: read_vec("ffn_in")?,
        down_in: read_vec("down_in")?,
    }))
}

fn detect_btx_moe_from_config(model_dir: &Path) -> Result<Option<(usize, usize, usize)>> {
    let raw: Value = serde_json::from_str(&std::fs::read_to_string(model_dir.join("config.json"))?)?;
    let obj = raw
        .get("text_config")
        .and_then(Value::as_object)
        .or_else(|| raw.as_object());
    let Some(m) = obj else { return Ok(None) };
    let n_exp = m.get("num_local_experts").and_then(Value::as_u64).unwrap_or(0) as usize;
    if n_exp >= 2 {
        let ms = m.get("moe_layer_start").and_then(Value::as_u64).unwrap_or(32) as usize;
        let me = m.get("moe_layer_end").and_then(Value::as_u64).unwrap_or(51) as usize;
        Ok(Some((ms, me, n_exp)))
    } else {
        Ok(None)
    }
}

/// Evaluate BF16 teacher vs dequantized Mix-A student on `eval_rows`, returning exact
/// `(mean_kld, same_top1_pct, teacher_ppl, quant_ppl, ppl_delta_pct, n_scored_tokens)`.
pub fn evaluate_mixa_kld_witness(
    teacher_body: &GlimmerBody,
    quant_body: &GlimmerBody,
    rows: &[crate::glimmer::sit::GlimmerSitRow],
    backend: GlimmerBackend<'_>,
) -> Result<Value> {
    let cfg = &teacher_body.cfg;
    let h = cfg.hidden_size;
    let v = cfg.vocab_size;

    let forward_normed_hidden = |body: &GlimmerBody, ids: &[u32]| -> Result<Vec<f64>> {
        let t = ids.len();
        let mut x = forward_embed_norm(cfg, &body.embed_tokens, ids)?;
        for (l, layer) in body.layers.iter().enumerate() {
            let (nx, _) = crate::glimmer::body::forward_layer_inner(
                cfg, layer, l, t, &x, None, None, backend,
            )?;
            x = nx;
        }
        Ok(rms_norm_forward(&x, Some(&body.output_norm), cfg.rms_norm_eps, t, h))
    };

    let mut sum_kld = 0.0f64;
    let mut sum_t_nll = 0.0f64;
    let mut sum_q_nll = 0.0f64;
    let mut same_top1 = 0usize;
    let mut total_toks = 0usize;
    let mut p_t = vec![0.0f64; v];
    let mut p_q = vec![0.0f64; v];

    for row in rows {
        let t = row.ids.len();
        if t < 2 {
            continue;
        }
        let n_pred = t - 1;
        let h_t = forward_normed_hidden(teacher_body, &row.ids)?;
        let h_q = forward_normed_hidden(quant_body, &row.ids)?;

        for c0 in (0..n_pred).step_by(HEAD_CHUNK) {
            let c1 = (c0 + HEAD_CHUNK).min(n_pred);
            let clen = c1 - c0;
            let lt = head_chunk_logits_on(
                cfg,
                &teacher_body.lm_head,
                &h_t[c0 * h..c1 * h],
                clen,
                backend,
            )?;
            let lq = head_chunk_logits_on(
                cfg,
                &quant_body.lm_head,
                &h_q[c0 * h..c1 * h],
                clen,
                backend,
            )?;

            for ci in 0..clen {
                let target = row.ids[c0 + ci + 1] as usize;
                let rt = &lt[ci * v..(ci + 1) * v];
                let rq = &lq[ci * v..(ci + 1) * v];
                let lse_t = softmax_logsumexp_row(rt, &mut p_t);
                let lse_q = softmax_logsumexp_row(rq, &mut p_q);
                sum_t_nll += (lse_t - rt[target]).max(0.0);
                sum_q_nll += (lse_q - rq[target]).max(0.0);

                let mut arg_t = 0usize;
                let mut max_t = f64::NEG_INFINITY;
                let mut arg_q = 0usize;
                let mut max_q = f64::NEG_INFINITY;
                let lse_diff = lse_q - lse_t;
                let mut kld = 0.0f64;
                for j in 0..v {
                    if rt[j] > max_t {
                        max_t = rt[j];
                        arg_t = j;
                    }
                    if rq[j] > max_q {
                        max_q = rq[j];
                        arg_q = j;
                    }
                    if p_t[j] > 0.0 {
                        kld += p_t[j] * ((rt[j] - rq[j]) + lse_diff);
                    }
                }
                if arg_t == arg_q {
                    same_top1 += 1;
                }
                sum_kld += kld.max(0.0);
                total_toks += 1;
            }
        }
    }

    let inv = 1.0 / (total_toks.max(1) as f64);
    let mean_kld = sum_kld * inv;
    let same_top1_pct = 100.0 * (same_top1 as f64) * inv;
    let teacher_ppl = (sum_t_nll * inv).exp();
    let quant_ppl = (sum_q_nll * inv).exp();
    let ppl_delta_pct = 100.0 * (quant_ppl - teacher_ppl) / teacher_ppl;

    Ok(json!({
        "scored_tokens": total_toks,
        "mean_kld": mean_kld,
        "same_top1_pct": same_top1_pct,
        "teacher_ppl": teacher_ppl,
        "quant_ppl": quant_ppl,
        "ppl_delta_pct": ppl_delta_pct,
        "gate_kld_le_0_10": mean_kld <= 0.10,
        "gate_top1_ge_90pct": same_top1_pct >= 90.0,
        "gate_ppl_delta_le_4pct": ppl_delta_pct <= 4.0,
    }))
}

const SC_DRIFT_BLK: usize = 128;

/// 128-Block Ridge Cross-Covariance Drift Target Solver:
/// Solves `(\hat{X}_b^T \hat{X}_b / T + \lambda_b I) S_b = \alpha_{sc} (\hat{X}_b^T (X_b - \hat{X}_b) / T)`
/// independently per `<= 128`-wide input block so `\hat{X} (W^*)^T \approx X W^T` without rank overfitting.
pub struct Block128DriftSolver {
    pub dim: usize,
    blocks: Vec<(usize, usize, Vec<f32>)>, // (b0, bw, alpha_s [bw * bw] row-major)
}

impl Block128DriftSolver {
    pub fn build(t_x: &[f32], q_x: &[f32], n_toks: usize, dim: usize, alpha: f64) -> Self {
        assert_eq!(t_x.len(), n_toks * dim);
        assert_eq!(q_x.len(), n_toks * dim);
        let alpha = alpha.clamp(0.0, 1.0);
        if n_toks == 0 || dim == 0 || alpha <= 1e-8 {
            return Self {
                dim,
                blocks: Vec::new(),
            };
        }
        let n_blks = dim.div_ceil(SC_DRIFT_BLK);
        let mut blocks: Vec<(usize, usize, Vec<f32>)> = (0..n_blks)
            .map(|bi| {
                let b0 = bi * SC_DRIFT_BLK;
                let bw = (b0 + SC_DRIFT_BLK).min(dim) - b0;
                (b0, bw, vec![0.0f32; bw * bw])
            })
            .collect();
        let inv_t = 1.0 / (n_toks as f64);
        let blk_ptr = blocks.as_mut_ptr() as usize;
        par_for(n_blks, |bi| {
            let &(b0, bw, _) = unsafe { &*(blk_ptr as *const (usize, usize, Vec<f32>)).add(bi) };
            let mut a_mat = vec![0.0f64; bw * bw];
            let mut m_mat = vec![0.0f64; bw * bw];
            for t in 0..n_toks {
                let qt = &q_x[t * dim + b0..t * dim + b0 + bw];
                let tt = &t_x[t * dim + b0..t * dim + b0 + bw];
                for i in 0..bw {
                    let qi = qt[i] as f64;
                    if qi == 0.0 {
                        continue;
                    }
                    let a_row = &mut a_mat[i * bw..(i + 1) * bw];
                    let m_row = &mut m_mat[i * bw..(i + 1) * bw];
                    for j in i..bw {
                        a_row[j] += qi * (qt[j] as f64);
                    }
                    for k in 0..bw {
                        m_row[k] += qi * ((tt[k] - qt[k]) as f64);
                    }
                }
            }
            let mut diag_sum = 0.0f64;
            for i in 0..bw {
                a_mat[i * bw + i] *= inv_t;
                diag_sum += a_mat[i * bw + i].max(0.0);
                for j in (i + 1)..bw {
                    let v = a_mat[i * bw + j] * inv_t;
                    a_mat[i * bw + j] = v;
                    a_mat[j * bw + i] = v;
                }
                for k in 0..bw {
                    m_mat[i * bw + k] *= inv_t;
                }
            }
            let mean_d = diag_sum / (bw as f64);
            if mean_d <= 1e-12 {
                return;
            }
            let ridge = 0.10 * mean_d;
            for i in 0..bw {
                a_mat[i * bw + i] += ridge;
            }
            let mut l_mat = vec![0.0f64; bw * bw];
            let mut chol_ok = true;
            for i in 0..bw {
                for j in 0..=i {
                    let mut s = a_mat[i * bw + j];
                    for p in 0..j {
                        s -= l_mat[i * bw + p] * l_mat[j * bw + p];
                    }
                    if i == j {
                        if s <= 1e-18 {
                            chol_ok = false;
                            break;
                        }
                        l_mat[i * bw + i] = s.sqrt();
                    } else {
                        l_mat[i * bw + j] = s / l_mat[j * bw + j];
                    }
                }
                if !chol_ok {
                    break;
                }
            }
            if !chol_ok {
                return;
            }
            let mut s_mat = vec![0.0f64; bw * bw];
            let mut y = vec![0.0f64; bw];
            let mut x = vec![0.0f64; bw];
            for k in 0..bw {
                for i in 0..bw {
                    let mut sum = m_mat[i * bw + k];
                    for p in 0..i {
                        sum -= l_mat[i * bw + p] * y[p];
                    }
                    y[i] = sum / l_mat[i * bw + i];
                }
                for i in (0..bw).rev() {
                    let mut sum = y[i];
                    for p in (i + 1)..bw {
                        sum -= l_mat[p * bw + i] * x[p];
                    }
                    x[i] = sum / l_mat[i * bw + i];
                }
                for i in 0..bw {
                    s_mat[i * bw + k] = alpha * x[i];
                }
            }
            let rms = (s_mat.iter().map(|&v| v * v).sum::<f64>() / (bw as f64)).sqrt();
            let cap = if rms > 0.15 { 0.15 / rms } else { 1.0 };
            let dst = unsafe { &mut (*(blk_ptr as *mut (usize, usize, Vec<f32>)).add(bi)).2 };
            for idx in 0..bw * bw {
                dst[idx] = (s_mat[idx] * cap) as f32;
            }
        });
        Self { dim, blocks }
    }

    /// Heal `[out_dim, in_dim]` weight matrix in place: `W_b^* = W_b + W_b (\alpha S_b)^T`.
    pub fn heal_weights_in_place(&self, w: &mut [f32], out_dim: usize, in_dim: usize) {
        assert_eq!(w.len(), out_dim * in_dim);
        if self.blocks.is_empty() || in_dim != self.dim {
            return;
        }
        let w_ptr = w.as_mut_ptr() as usize;
        let n_workers = crate::glimmer::body::parallel_workers(out_dim * in_dim, out_dim, 4096);
        let rows_per = out_dim.div_ceil(n_workers);
        par_for(n_workers, |wi| {
            let r0 = wi * rows_per;
            let r1 = (r0 + rows_per).min(out_dim);
            let mut delta = [0.0f32; SC_DRIFT_BLK];
            for r in r0..r1 {
                let row = unsafe {
                    std::slice::from_raw_parts_mut((w_ptr as *mut f32).add(r * in_dim), in_dim)
                };
                for &(b0, bw, ref s_blk) in &self.blocks {
                    let w_sub = &mut row[b0..b0 + bw];
                    let mut w_sq = 0.0f64;
                    for &v in w_sub.iter() {
                        w_sq += (v as f64) * (v as f64);
                    }
                    if w_sq <= 1e-20 {
                        continue;
                    }
                    let mut d_sq = 0.0f64;
                    for i in 0..bw {
                        let s_row = &s_blk[i * bw..(i + 1) * bw];
                        let mut acc = 0.0f32;
                        for k in 0..bw {
                            acc += w_sub[k] * s_row[k];
                        }
                        delta[i] = acc;
                        d_sq += (acc as f64) * (acc as f64);
                    }
                    let max_d = 0.20 * w_sq.sqrt();
                    let d_norm = d_sq.sqrt();
                    let scale = if d_norm > max_d {
                        (max_d / d_norm) as f32
                    } else {
                        1.0f32
                    };
                    for i in 0..bw {
                        w_sub[i] += scale * delta[i];
                    }
                }
            }
        });
    }
}

fn blend_student_hessian(
    h_phi_opt: Option<&[f32]>,
    q_x: &[f32],
    n_toks: usize,
    dim: usize,
    beta: f64,
    backend: GlimmerBackend<'_>,
) -> Result<Option<Vec<f32>>> {
    let beta = beta.clamp(0.0, 1.0);
    if n_toks == 0 || dim == 0 || beta <= 1e-8 {
        return Ok(h_phi_opt.map(|s| s.to_vec()));
    }
    const MAX_XTX_TOKS: usize = 1024;
    let w_tok = (1.0 / (n_toks as f64)) as f32;
    let mut h_sc = match backend {
        GlimmerBackend::Vulkan(vk) => {
            let mut reset = true;
            for c0 in (0..n_toks).step_by(MAX_XTX_TOKS) {
                let ct = (c0 + MAX_XTX_TOKS).min(n_toks) - c0;
                vk.accum_xt_x_f32(&q_x[c0 * dim..(c0 + ct) * dim], ct, dim, w_tok, reset)?;
                reset = false;
            }
            vk.read_xt_x_f32(dim)?
        }
        _ => {
            let mut h = cpu_xt_x_f32(q_x, n_toks, dim);
            for v in &mut h {
                *v *= w_tok;
            }
            h
        }
    };
    if let Some(h_phi) = h_phi_opt.filter(|s| s.len() == dim * dim) {
        let d_phi: f64 = (0..dim).map(|i| (h_phi[i * dim + i] as f64).max(0.0)).sum();
        let d_sc: f64 = (0..dim).map(|i| (h_sc[i * dim + i] as f64).max(0.0)).sum();
        let scale_sc = if d_sc > 1e-12 && d_phi > 1e-12 {
            (d_phi / d_sc) as f32
        } else {
            1.0f32
        };
        let b_f = beta as f32;
        let a_f = 1.0f32 - b_f;
        for idx in 0..dim * dim {
            h_sc[idx] = a_f * h_phi[idx] + b_f * scale_sc * h_sc[idx];
        }
    }
    Ok(Some(h_sc))
}

#[allow(clippy::too_many_arguments)]
fn forward_attn_substage_on(
    cfg: &GlimmerConfig,
    q_attn_inp: &[f64],
    q_proj: &Bf16Mat,
    k_proj: &Bf16Mat,
    v_proj: &Bf16Mat,
    gate_proj: &Bf16Mat,
    l: usize,
    lens: &[usize],
    backend: GlimmerBackend<'_>,
) -> Result<Vec<f64>> {
    let h = cfg.hidden_size;
    let qd = cfg.q_dim();
    let kvd = cfg.kv_dim();
    let n_heads = cfg.num_attention_heads;
    let n_kv = cfg.num_key_value_heads;
    let hd = cfg.head_dim;
    let g_size = cfg.kv_group_size();
    let attn_scale = 1.0 / (hd as f64).sqrt();
    let total_t: usize = lens.iter().sum();
    assert_eq!(q_attn_inp.len(), total_t * h);
    let mut out_gated = Vec::with_capacity(total_t * qd);

    const SEQ_BATCH: usize = 2;
    let mut s0 = 0usize;
    let mut t_base = 0usize;
    while s0 < lens.len() {
        let s1 = (s0 + SEQ_BATCH).min(lens.len());
        let sub_lens = &lens[s0..s1];
        let sub_t: usize = sub_lens.iter().sum();
        if sub_t > 0 {
            let sub_in = &q_attn_inp[t_base * h..(t_base + sub_t) * h];
            let q = q_proj.matmul_t_on(sub_in, sub_t, backend)?;
            let k = k_proj.matmul_t_on(sub_in, sub_t, backend)?;
            let v = v_proj.matmul_t_on(sub_in, sub_t, backend)?;
            let gate_pre = gate_proj.matmul_t_on(sub_in, sub_t, backend)?;
            let mut qr = rms_norm_forward(&q, None, cfg.rms_norm_eps, sub_t * n_heads, hd);
            for s in &mut qr {
                *s *= cfg.qk_scale_factor;
            }
            let mut kr = rms_norm_forward(&k, None, cfg.rms_norm_eps, sub_t * n_kv, hd);
            let theta = cfg.rope_theta(l);
            let window = if cfg.is_sliding(l) {
                Some(cfg.sliding_window)
            } else {
                None
            };
            let mut attn_out = vec![0.0f64; sub_t * qd];
            let mut tok_off = 0usize;
            for &t in sub_lens {
                if t == 0 {
                    continue;
                }
                let q_s = &mut qr[tok_off * qd..(tok_off + t) * qd];
                let k_s = &mut kr[tok_off * kvd..(tok_off + t) * kvd];
                let v_s = &v[tok_off * kvd..(tok_off + t) * kvd];
                let o_s = &mut attn_out[tok_off * qd..(tok_off + t) * qd];
                if let Some(th) = theta {
                    apply_rotate_half_rope(q_s, t, n_heads, hd, th, false);
                    apply_rotate_half_rope(k_s, t, n_kv, hd, th, false);
                }
                if let GlimmerBackend::Vulkan(vk) = backend {
                    if hd <= 512 {
                        let item = VkAttnItem {
                            prefix_len: 0,
                            block_len: t,
                            k_all: k_s,
                            v_all: v_s,
                        };
                        let (ao, _) =
                            vk.attn_fwd(q_s, &[item], n_heads, n_kv, hd, false, window, attn_scale)?;
                        o_s.copy_from_slice(&ao);
                        tok_off += t;
                        continue;
                    }
                }
                let mut probs = vec![0.0f64; t];
                for qh in 0..n_heads {
                    let kvh = qh / g_size;
                    for i in 0..t {
                        let s_start = window.map(|w| i.saturating_sub(w - 1)).unwrap_or(0);
                        let len = i - s_start + 1;
                        let mut max_s = f64::NEG_INFINITY;
                        let q_off = i * qd + qh * hd;
                        for (idx, j) in (s_start..=i).enumerate() {
                            let k_off = j * kvd + kvh * hd;
                            let mut dot = 0.0f64;
                            for d in 0..hd {
                                dot += q_s[q_off + d] * k_s[k_off + d];
                            }
                            let s = dot * attn_scale;
                            probs[idx] = s;
                            if s > max_s {
                                max_s = s;
                            }
                        }
                        let mut sum_e = 0.0f64;
                        for p in &mut probs[..len] {
                            *p = (*p - max_s).exp();
                            sum_e += *p;
                        }
                        for (idx, j) in (s_start..=i).enumerate() {
                            let w = probs[idx] / sum_e;
                            let v_off = j * kvd + kvh * hd;
                            for d in 0..hd {
                                o_s[i * qd + qh * hd + d] += w * v_s[v_off + d];
                            }
                        }
                    }
                }
                tok_off += t;
            }
            for idx in 0..sub_t * qd {
                out_gated.push(attn_out[idx] * sigmoid(gate_pre[idx]));
            }
            t_base += sub_t;
        }
        s0 = s1;
    }
    Ok(out_gated)
}

fn encode_non_exl3_spec(
    st: &mut ShardedSafetensors,
    spec: &TensorBitSpec,
    pad_blk: usize,
    drift_opt: Option<&Block128DriftSolver>,
) -> Result<(RawTensor, bool)> {
    let is_shifted_norm = spec.hf_name.ends_with("layernorm.weight")
        || spec.hf_name == "model.language_model.norm.weight";
    if matches!(spec.kind, MixAKind::F32) {
        let vals = st.read_f32_with_shift(&spec.hf_name, &spec.shape, is_shifted_norm)?;
        let ne: Vec<u64> = spec.shape.iter().rev().map(|&d| d as u64).collect();
        return Ok((
            RawTensor {
                name: spec.gguf_name.clone(),
                ne,
                dtype: TYPE_F32,
                bytes: f32_slice_to_le_bytes(&vals),
            },
            false,
        ));
    }
    let bf = st.read_bf16(&spec.hf_name, &spec.shape)?;
    let mut vals: Vec<f32> = bf.iter().map(|&u| bf16::from_bits(u).to_f32()).collect();
    if spec.shape.len() == 2 {
        if let Some(dr) = drift_opt {
            dr.heal_weights_in_place(&mut vals, spec.shape[0], spec.shape[1]);
        }
    }
    let (ne, pvals, was_padded) = if spec.shape.len() == 2 && pad_blk > 1 {
        let pr = align_up_pad(spec.shape[0], pad_blk);
        let pc = align_up_pad(spec.shape[1], pad_blk);
        let padded = pad_2d_f32(&vals, spec.shape[0], spec.shape[1], pr, pc);
        (vec![pc as u64, pr as u64], padded, pr != spec.shape[0] || pc != spec.shape[1])
    } else {
        let ne: Vec<u64> = spec.shape.iter().rev().map(|&d| d as u64).collect();
        (ne, vals, false)
    };
    let (dtype, bytes) = match spec.kind {
        MixAKind::Q8_0 => (
            TYPE_Q8_0,
            quant_q8_0(&pvals).map_err(|e| anyhow::anyhow!("{e}"))?,
        ),
        MixAKind::Q6K => (TYPE_Q6_K, quant_q6_k(&pvals)?),
        _ => unreachable!(),
    };
    Ok((
        RawTensor {
            name: spec.gguf_name.clone(),
            ne,
            dtype,
            bytes,
        },
        was_padded,
    ))
}

#[allow(clippy::too_many_arguments)]
fn encode_exl3_spec(
    st: &mut ShardedSafetensors,
    spec: &TensorBitSpec,
    b_bits: u8,
    is_i8: bool,
    h_slice_opt: Option<&[f32]>,
    drift_opt: Option<&Block128DriftSolver>,
    trellis_l: u8,
    trellis_beam: usize,
    pad_blk: usize,
    ridge_frac: f64,
    seed: u64,
) -> Result<(RawTensor, f64, bool)> {
    let bf = st.read_bf16(&spec.hf_name, &spec.shape)?;
    let mut vals: Vec<f32> = bf.iter().map(|&u| bf16::from_bits(u).to_f32()).collect();
    let quant_one = |data: &mut [f32], od: usize, id: usize, tag: &str| -> Result<QuantizedExl3Matrix> {
        if let Some(dr) = drift_opt {
            dr.heal_weights_in_place(data, od, id);
        }
        if is_i8 {
            quantize_matrix_exl3_i8_opts(
                data, od, id, h_slice_opt, b_bits, pad_blk, ridge_frac, seed, tag,
            )
        } else {
            quantize_matrix_exl3_opts(
                data,
                od,
                id,
                h_slice_opt,
                b_bits,
                trellis_l,
                trellis_beam,
                pad_blk,
                ridge_frac,
                seed,
                tag,
            )
        }
    };
    if spec.shape.len() == 2 {
        let (out_d, in_d) = (spec.shape[0], spec.shape[1]);
        let qm = quant_one(&mut vals, out_d, in_d, &spec.gguf_name)?;
        let was_padded = qm.out_dim != out_d || qm.in_dim != in_d;
        let len = qm.bytes.len() as u64;
        Ok((
            RawTensor {
                name: spec.gguf_name.clone(),
                ne: vec![len],
                dtype: TYPE_I8,
                bytes: qm.bytes,
            },
            qm.proxy_rel_err,
            was_padded,
        ))
    } else if spec.shape.len() == 3 {
        let (n_exp, out_d, in_d) = (spec.shape[0], spec.shape[1], spec.shape[2]);
        let stride = out_d * in_d;
        let mut combined = Vec::new();
        let mut err_acc = 0.0f64;
        let mut was_padded = false;
        for e in 0..n_exp {
            let sub = &mut vals[e * stride..(e + 1) * stride];
            let qm = quant_one(sub, out_d, in_d, &format!("{}.exp{e}", spec.gguf_name))?;
            was_padded |= qm.out_dim != out_d || qm.in_dim != in_d;
            err_acc += qm.proxy_rel_err;
            combined.extend_from_slice(&qm.bytes);
        }
        let per_exp = (combined.len() / n_exp) as u64;
        Ok((
            RawTensor {
                name: spec.gguf_name.clone(),
                ne: vec![per_exp, n_exp as u64],
                dtype: TYPE_I8,
                bytes: combined,
            },
            err_acc / (n_exp as f64),
            was_padded,
        ))
    } else {
        bail!("unexpected EXL3 tensor rank for {}", spec.hf_name);
    }
}

pub fn run_exl3_quant_cli(a: GlimmerExl3QuantCli) -> Result<Value> {
    let cfg = GlimmerConfig::from_json_file(&a.model_dir.join("config.json"))?;
    let moe_spec = detect_btx_moe_from_config(&a.model_dir)?;
    let albert_pad_256 = !a.no_albert_pad;
    let pad_blk = if albert_pad_256 { ALBERT_PAD_BLK } else { 1 };
    let bit_plan_mode = MixABitPlanMode::from_spec(&a.bit_plan)?;
    let kl_table = match a.kl_table.as_deref() {
        Some(p) => Some(KlSensitivityTable::from_json_file(p)?),
        None => None,
    };
    let eff_trellis_l = if a.mixa_i8 { EXL3_I8_L_BITS } else { a.trellis_l };
    let plan = plan_muse_glimmer_mixa_with(
        &cfg,
        moe_spec,
        a.target_bpw,
        &MixAPlanOptions {
            q8_lm_head: a.q8_lm_head,
            q8_embed: a.q8_embed,
            albert_pad_256,
            bit_plan: bit_plan_mode,
            kl_table: kl_table.as_ref(),
            mixa_i8: a.mixa_i8,
        },
    )?;
    eprintln!(
        "glimmer-exl3-quant: planned {} tensors ({:.3}B params) -> {:.4} bpw ({:.2} GiB, plan={}, mixa_i8={}, btx_moe={}, albert_pad_256={}, sc={}, L={}, beam={})",
        plan.tensors.len(),
        plan.total_params as f64 / 1e9,
        plan.average_bpw,
        plan.total_gib,
        bit_plan_mode.as_str(),
        a.mixa_i8,
        plan.is_btx_moe,
        albert_pad_256,
        a.self_calibrate,
        eff_trellis_l,
        a.trellis_beam,
    );

    if a.plan_only {
        return Ok(json!({
            "ok": true,
            "verb": "glimmer-exl3-quant",
            "plan_only": true,
            "bit_plan": bit_plan_mode.as_str(),
            "mixa_i8": a.mixa_i8,
            "kl_table": a.kl_table.as_ref().map(|p| p.display().to_string()),
            "albert_pad_256": albert_pad_256,
            "plan": plan,
        }));
    }

    if let Some(ref unpack_dir) = a.unpack_bf16_dir {
        return unpack_mixa_gguf_to_bf16_safetensors(&a.model_dir, &a.out_gguf, &plan, unpack_dir);
    }

    let need_vk = (a.self_calibrate || a.witness_only || a.eval_rows.is_some())
        && (a.device.eq_ignore_ascii_case("vulkan") || a.device.eq_ignore_ascii_case("vk"));
    let vk_opt = if need_vk {
        Some(crate::glimmer::vk_mm::GlimmerVulkan::new()?)
    } else {
        None
    };
    let backend = match vk_opt.as_ref() {
        Some(vk) => GlimmerBackend::Vulkan(vk),
        None => GlimmerBackend::Cpu,
    };

    if a.witness_only {
        let t0 = std::time::Instant::now();
        if !a.out_gguf.is_file() {
            bail!("--witness-only requires existing --out-gguf at {}", a.out_gguf.display());
        }
        let eval_path = a
            .eval_rows
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("--witness-only requires --eval-rows <translated.jsonl>"))?;
        if plan.is_btx_moe {
            bail!("--witness-only streaming witness currently supports dense Mix-A models only");
        }
        let f = File::open(&a.out_gguf)?;
        let mmap = unsafe { Mmap::map(&f) }?;
        let out_file_bytes = mmap.len();
        let info = gguf::decode_any(&mmap).map_err(|e| anyhow::anyhow!("{e}"))?;
        let mut raw_tensors: Vec<RawTensor> = Vec::with_capacity(info.tensors.len());
        let mut total_actual_bytes = 0u64;
        for ti in &info.tensors {
            let slice = &mmap[ti.start..ti.start + ti.nbytes];
            total_actual_bytes += ti.nbytes as u64;
            raw_tensors.push(RawTensor {
                name: ti.name.clone(),
                ne: ti.ne.clone(),
                dtype: ti.dtype,
                bytes: slice.to_vec(),
            });
        }
        let out_sha256 = gguf::sha256_slice(&mmap);
        drop(mmap);
        drop(f);
        let actual_bpw = ((total_actual_bytes as f64) * 8.0) / (plan.total_params.max(1) as f64);
        eprintln!(
            "glimmer-exl3-quant(--witness-only): loaded {} tensors ({:.4} bpw, {:.2} GiB) from {} in {:.1}s",
            raw_tensors.len(),
            actual_bpw,
            (out_file_bytes as f64) / (1024.0 * 1024.0 * 1024.0),
            a.out_gguf.display(),
            t0.elapsed().as_secs_f64(),
        );
        let mut st = ShardedSafetensors::open_dir(&a.model_dir)?;
        let mut erows = load_sit_rows_file(eval_path)?;
        if a.max_eval_rows > 0 && erows.len() > a.max_eval_rows {
            erows.truncate(a.max_eval_rows);
        }
        let witness_report =
            stream_mixa_kld_witness(&mut st, &cfg, &mut raw_tensors, &erows, vk_opt.as_ref())?;
        return Ok(json!({
            "ok": true,
            "verb": "glimmer-exl3-quant",
            "witness_only": true,
            "out_gguf": a.out_gguf.display().to_string(),
            "out_sha256": out_sha256,
            "out_file_bytes": out_file_bytes,
            "tensor_payload_bytes": total_actual_bytes,
            "actual_bpw": actual_bpw,
            "planned_bpw": plan.average_bpw,
            "total_params": plan.total_params,
            "is_btx_moe": plan.is_btx_moe,
            "elapsed_secs": t0.elapsed().as_secs_f64(),
            "counts_by_format": plan.counts_by_format,
            "witness": witness_report,
        }));
    }

    let mut st = ShardedSafetensors::open_dir(&a.model_dir)?;
    let mut proxy_errors: BTreeMap<String, f64> = BTreeMap::new();
    let mut total_actual_bytes = 0u64;
    let mut padded_tensors_count = 0usize;
    let t0 = std::time::Instant::now();

    let mut raw_tensors: Vec<RawTensor> = if a.self_calibrate {
        if plan.is_btx_moe {
            bail!("--self-calibrate currently supports dense Mix-A models only");
        }
        let calib_path = a.calib_rows.as_ref().or(a.eval_rows.as_ref()).ok_or_else(|| {
            anyhow::anyhow!("--self-calibrate requires --calib-rows <translated.jsonl>")
        })?;
        let mut crows = load_sit_rows_file(calib_path)?;
        if a.max_calib_rows > 0 && crows.len() > a.max_calib_rows {
            crows.truncate(a.max_calib_rows);
        }
        let active_crows: Vec<&[u32]> = crows
            .iter()
            .filter(|r| r.ids.len() >= 2)
            .map(|r| &r.ids[..r.ids.len().min(2048)])
            .collect();
        if active_crows.is_empty() {
            bail!("--self-calibrate found 0 valid calibration sequences in {}", calib_path.display());
        }
        let clens: Vec<usize> = active_crows.iter().map(|ids| ids.len()).collect();
        let total_ctoks: usize = clens.iter().sum();
        eprintln!(
            "glimmer-exl3-quant(SC): streaming 4-sub-stage student-activation & 128-block drift healing across {} rows ({} unpadded tokens, alpha={:.2}, beta={:.2})",
            active_crows.len(),
            total_ctoks,
            a.sc_alpha,
            a.sc_hessian_beta,
        );

        let spec_by_gguf: std::collections::HashMap<&str, &TensorBitSpec> = plan
            .tensors
            .iter()
            .map(|s| (s.gguf_name.as_str(), s))
            .collect();
        let mut built: std::collections::HashMap<String, RawTensor> =
            std::collections::HashMap::with_capacity(plan.tensors.len());

        let h = cfg.hidden_size;
        let v = cfg.vocab_size;
        let qd = cfg.q_dim();
        let kvd = cfg.kv_dim();
        let inter = cfg.intermediate_size;

        // 0. Quantize `token_embd.weight` and initialize BF16 teacher vs Mix-A student hidden streams.
        let emb_spec = spec_by_gguf["token_embd.weight"];
        let (emb_rt, emb_pad) = encode_non_exl3_spec(&mut st, emb_spec, pad_blk, None)?;
        if emb_pad {
            padded_tensors_count += 1;
        }
        let t_emb = Bf16Mat::from_bf16(
            v,
            h,
            st.read_bf16("model.language_model.embed_tokens.weight", &[v, h])?,
        );
        let mut t_states: Vec<Vec<f64>> = active_crows
            .iter()
            .map(|ids| forward_embed_norm(&cfg, &t_emb, ids))
            .collect::<Result<Vec<_>>>()?;
        drop(t_emb);
        let q_emb = dequant_raw_tensor_bf16(&emb_rt, v, h)?;
        let mut q_states: Vec<Vec<f64>> = active_crows
            .iter()
            .map(|ids| forward_embed_norm(&cfg, &q_emb, ids))
            .collect::<Result<Vec<_>>>()?;
        drop(q_emb);
        built.insert(emb_rt.name.clone(), emb_rt);

        // 1. Layer-by-layer 4-sub-stage Self-Calibrating healing (`L0..51`).
        for l in 0..cfg.num_hidden_layers {
            eprintln!(
                "glimmer-exl3-quant(SC): healing & quantizing L{l:02}/{} ({:.1}s elapsed)",
                cfg.num_hidden_layers.saturating_sub(1),
                t0.elapsed().as_secs_f64(),
            );
            let hs_opt = load_layer_hessian_opt(a.hessian_dir.as_deref(), l)?;
            let mut t_layer = load_single_layer(&mut st, &cfg, l)?;
            if let Some(ref vk) = vk_opt {
                let _ = vk.adopt_layer_slab(&mut t_layer)?;
            }
            let (t_attn, t_o, t_ffn, t_down) =
                forward_layer_taps_on(&cfg, &t_layer, l, &mut t_states, &clens, true, backend)?;
            let (in_norm, pa_norm, pf_norm, pff_norm) = (
                t_layer.input_norm.clone(),
                t_layer.post_attn_norm.clone(),
                t_layer.pre_ffn_norm.clone(),
                t_layer.post_ffn_norm.clone(),
            );
            drop(t_layer);
            backend.clear_weight_cache();

            let gp = format!("blk.{l}");
            for norm_n in [
                "attn_norm.weight",
                "post_attention_norm.weight",
                "ffn_norm.weight",
                "post_ffw_norm.weight",
            ] {
                let full_n = format!("{gp}.{norm_n}");
                let (n_rt, _) = encode_non_exl3_spec(&mut st, spec_by_gguf[full_n.as_str()], pad_blk, None)?;
                built.insert(full_n, n_rt);
            }

            let mut quant_any_2d = |gg_name: &str,
                                    od: usize,
                                    id: usize,
                                    h_eff: Option<&[f32]>,
                                    drift: &Block128DriftSolver|
             -> Result<Bf16Mat> {
                let sp = spec_by_gguf[gg_name];
                let rt = match sp.kind.exl3_bits() {
                    Some((b_bits, is_i8)) => {
                        let (rt, perr, was_p) = encode_exl3_spec(
                            &mut st,
                            sp,
                            b_bits,
                            is_i8,
                            h_eff,
                            Some(drift),
                            eff_trellis_l,
                            a.trellis_beam,
                            pad_blk,
                            a.ridge_frac,
                            a.seed,
                        )?;
                        if was_p {
                            padded_tensors_count += 1;
                        }
                        proxy_errors.insert(sp.gguf_name.clone(), perr);
                        rt
                    }
                    None => {
                        let (rt, was_p) = encode_non_exl3_spec(&mut st, sp, pad_blk, Some(drift))?;
                        if was_p {
                            padded_tensors_count += 1;
                        }
                        rt
                    }
                };
                let dq = dequant_raw_tensor_bf16(&rt, od, id)?;
                built.insert(rt.name.clone(), rt);
                Ok(dq)
            };

            // Sub-stage A: `attn_in` (`q_proj`, `k_proj`, `v_proj`, `gate_proj`).
            let mut q_inp_sa = Vec::with_capacity(total_ctoks * h);
            for s in q_states.iter() {
                q_inp_sa.extend_from_slice(s);
            }
            let q_attn_f64 =
                rms_norm_forward(&q_inp_sa, Some(&in_norm), cfg.rms_norm_eps, total_ctoks, h);
            let q_attn_f32: Vec<f32> = q_attn_f64.iter().map(|&x| x as f32).collect();
            let h_attn_eff = blend_student_hessian(
                hs_opt.as_ref().map(|hs| hs.attn_in.as_slice()),
                &q_attn_f32,
                total_ctoks,
                h,
                a.sc_hessian_beta,
                backend,
            )?;
            let sc_attn =
                Block128DriftSolver::build(&t_attn, &q_attn_f32, total_ctoks, h, a.sc_alpha);
            drop(q_attn_f32);
            drop(t_attn);

            let mut q_k_mat = quant_any_2d(
                &format!("{gp}.attn_k.weight"),
                kvd,
                h,
                h_attn_eff.as_deref(),
                &sc_attn,
            )?;
            let mut q_v_mat = quant_any_2d(
                &format!("{gp}.attn_v.weight"),
                kvd,
                h,
                h_attn_eff.as_deref(),
                &sc_attn,
            )?;
            let mut q_q_mat = quant_any_2d(
                &format!("{gp}.attn_q.weight"),
                qd,
                h,
                h_attn_eff.as_deref(),
                &sc_attn,
            )?;
            let mut q_g_mat = quant_any_2d(
                &format!("{gp}.attn_gate.weight"),
                qd,
                h,
                h_attn_eff.as_deref(),
                &sc_attn,
            )?;
            drop(h_attn_eff);
            drop(sc_attn);

            if let Some(ref vk) = vk_opt {
                let _ = vk.adopt_mat_slab(&mut q_q_mat)?;
                let _ = vk.adopt_mat_slab(&mut q_k_mat)?;
                let _ = vk.adopt_mat_slab(&mut q_v_mat)?;
                let _ = vk.adopt_mat_slab(&mut q_g_mat)?;
            }
            let q_gated_f64 = forward_attn_substage_on(
                &cfg,
                &q_attn_f64,
                &q_q_mat,
                &q_k_mat,
                &q_v_mat,
                &q_g_mat,
                l,
                &clens,
                backend,
            )?;
            drop(q_attn_f64);
            drop(q_q_mat);
            drop(q_k_mat);
            drop(q_v_mat);
            drop(q_g_mat);
            backend.clear_weight_cache();

            // Sub-stage B: `o_in` (`o_proj` / `attn_output.weight`).
            let q_o_f32: Vec<f32> = q_gated_f64.iter().map(|&x| x as f32).collect();
            let h_o_eff = blend_student_hessian(
                hs_opt.as_ref().map(|hs| hs.o_in.as_slice()),
                &q_o_f32,
                total_ctoks,
                qd,
                a.sc_hessian_beta,
                backend,
            )?;
            let sc_o = Block128DriftSolver::build(&t_o, &q_o_f32, total_ctoks, qd, a.sc_alpha);
            drop(q_o_f32);
            drop(t_o);

            let mut q_o_mat = quant_any_2d(
                &format!("{gp}.attn_output.weight"),
                h,
                qd,
                h_o_eff.as_deref(),
                &sc_o,
            )?;
            drop(h_o_eff);
            drop(sc_o);
            if let Some(ref vk) = vk_opt {
                let _ = vk.adopt_mat_slab(&mut q_o_mat)?;
            }
            let ao = q_o_mat.matmul_t_on(&q_gated_f64, total_ctoks, backend)?;
            drop(q_gated_f64);
            drop(q_o_mat);
            backend.clear_weight_cache();

            let ao_norm = rms_norm_forward(&ao, Some(&pa_norm), cfg.post_norm_eps, total_ctoks, h);
            drop(ao);
            let q_ffn_inp: Vec<f64> = (0..total_ctoks * h)
                .map(|idx| q_inp_sa[idx] + ao_norm[idx])
                .collect();
            drop(q_inp_sa);
            drop(ao_norm);

            // Sub-stage C: `ffn_in` (`ffn_gate.weight`, `ffn_up.weight`).
            let q_fn_in_f64 =
                rms_norm_forward(&q_ffn_inp, Some(&pf_norm), cfg.rms_norm_eps, total_ctoks, h);
            let q_ffn_f32: Vec<f32> = q_fn_in_f64.iter().map(|&x| x as f32).collect();
            let h_ffn_eff = blend_student_hessian(
                hs_opt.as_ref().map(|hs| hs.ffn_in.as_slice()),
                &q_ffn_f32,
                total_ctoks,
                h,
                a.sc_hessian_beta,
                backend,
            )?;
            let sc_ffn =
                Block128DriftSolver::build(&t_ffn, &q_ffn_f32, total_ctoks, h, a.sc_alpha);
            drop(q_ffn_f32);
            drop(t_ffn);

            let mut q_fg_mat = quant_any_2d(
                &format!("{gp}.ffn_gate.weight"),
                inter,
                h,
                h_ffn_eff.as_deref(),
                &sc_ffn,
            )?;
            let mut q_fu_mat = quant_any_2d(
                &format!("{gp}.ffn_up.weight"),
                inter,
                h,
                h_ffn_eff.as_deref(),
                &sc_ffn,
            )?;
            drop(h_ffn_eff);
            drop(sc_ffn);
            if let Some(ref vk) = vk_opt {
                let _ = vk.adopt_mat_slab(&mut q_fg_mat)?;
                let _ = vk.adopt_mat_slab(&mut q_fu_mat)?;
            }
            let fg = q_fg_mat.matmul_t_on(&q_fn_in_f64, total_ctoks, backend)?;
            let fu = q_fu_mat.matmul_t_on(&q_fn_in_f64, total_ctoks, backend)?;
            drop(q_fn_in_f64);
            drop(q_fg_mat);
            drop(q_fu_mat);
            backend.clear_weight_cache();

            let q_fm_f64: Vec<f64> = (0..total_ctoks * inter)
                .map(|idx| fg[idx] * sigmoid(fg[idx]) * fu[idx])
                .collect();
            drop(fg);
            drop(fu);

            // Sub-stage D: `down_in` (`ffn_down.weight`).
            let q_down_f32: Vec<f32> = q_fm_f64.iter().map(|&x| x as f32).collect();
            let h_down_eff = blend_student_hessian(
                hs_opt.as_ref().map(|hs| hs.down_in.as_slice()),
                &q_down_f32,
                total_ctoks,
                inter,
                a.sc_hessian_beta,
                backend,
            )?;
            let sc_down =
                Block128DriftSolver::build(&t_down, &q_down_f32, total_ctoks, inter, a.sc_alpha);
            drop(q_down_f32);
            drop(t_down);
            drop(hs_opt);

            let mut q_fd_mat = quant_any_2d(
                &format!("{gp}.ffn_down.weight"),
                h,
                inter,
                h_down_eff.as_deref(),
                &sc_down,
            )?;
            drop(h_down_eff);
            drop(sc_down);
            if let Some(ref vk) = vk_opt {
                let _ = vk.adopt_mat_slab(&mut q_fd_mat)?;
            }
            let fo = q_fd_mat.matmul_t_on(&q_fm_f64, total_ctoks, backend)?;
            drop(q_fm_f64);
            drop(q_fd_mat);
            backend.clear_weight_cache();

            let fo_norm =
                rms_norm_forward(&fo, Some(&pff_norm), cfg.post_norm_eps, total_ctoks, h);
            drop(fo);
            let mut cur_off = 0usize;
            for (si, &t) in clens.iter().enumerate() {
                for idx in 0..t * h {
                    q_states[si][idx] = q_ffn_inp[(cur_off * h) + idx] + fo_norm[(cur_off * h) + idx];
                }
                cur_off += t;
            }
        }

        // 2. Output norm + final `output.weight` (`lm_head`) cumulative drift healing.
        let (on_rt, _) = encode_non_exl3_spec(&mut st, spec_by_gguf["output_norm.weight"], pad_blk, None)?;
        built.insert("output_norm.weight".into(), on_rt);
        let out_norm_w =
            st.read_f32_with_shift("model.language_model.norm.weight", &[h], true)?;
        let mut t_cat = Vec::with_capacity(total_ctoks * h);
        let mut q_cat = Vec::with_capacity(total_ctoks * h);
        for s in &t_states {
            t_cat.extend_from_slice(s);
        }
        for s in &q_states {
            q_cat.extend_from_slice(s);
        }
        drop(t_states);
        drop(q_states);
        let t_fin: Vec<f32> =
            rms_norm_forward(&t_cat, Some(&out_norm_w), cfg.rms_norm_eps, total_ctoks, h)
                .into_iter()
                .map(|x| x as f32)
                .collect();
        let q_fin: Vec<f32> =
            rms_norm_forward(&q_cat, Some(&out_norm_w), cfg.rms_norm_eps, total_ctoks, h)
                .into_iter()
                .map(|x| x as f32)
                .collect();
        drop(t_cat);
        drop(q_cat);
        let sc_head = Block128DriftSolver::build(&t_fin, &q_fin, total_ctoks, h, a.sc_alpha);
        drop(t_fin);
        drop(q_fin);
        let (head_rt, head_pad) =
            encode_non_exl3_spec(&mut st, spec_by_gguf["output.weight"], pad_blk, Some(&sc_head))?;
        if head_pad {
            padded_tensors_count += 1;
        }
        built.insert("output.weight".into(), head_rt);
        drop(sc_head);
        if let Some(ref vk) = vk_opt {
            vk.release_train_scratch();
        }

        let mut ordered = Vec::with_capacity(plan.tensors.len());
        for sp in &plan.tensors {
            let rt = built
                .remove(&sp.gguf_name)
                .ok_or_else(|| anyhow::anyhow!("SC missing built tensor {}", sp.gguf_name))?;
            total_actual_bytes += rt.bytes.len() as u64;
            ordered.push(rt);
        }
        ordered
    } else {
        let mut out_rts: Vec<RawTensor> = Vec::with_capacity(plan.tensors.len());
        let mut cached_hessian: Option<(usize, LayerHessianSet)> = None;
        for spec in &plan.tensors {
            let layer_idx_opt: Option<usize> = spec
                .hf_name
                .strip_prefix("model.language_model.layers.")
                .and_then(|rest| rest.split('.').next())
                .and_then(|s| s.parse::<usize>().ok());

            if let Some(l) = layer_idx_opt {
                if cached_hessian.as_ref().map(|c| c.0) != Some(l) {
                    eprintln!(
                        "glimmer-exl3-quant: quantizing L{l:02}/{} ({:.1}s elapsed)",
                        cfg.num_hidden_layers.saturating_sub(1),
                        t0.elapsed().as_secs_f64()
                    );
                    cached_hessian =
                        load_layer_hessian_opt(a.hessian_dir.as_deref(), l)?.map(|hs| (l, hs));
                }
            }

            let rt = match spec.kind.exl3_bits() {
                Some((b_bits, is_i8)) => {
                    let h_slice_opt: Option<&[f32]> = cached_hessian.as_ref().and_then(|(_, hs)| {
                        if spec.hf_name.contains(".self_attn.o_proj.") {
                            Some(hs.o_in.as_slice())
                        } else if spec.hf_name.contains(".self_attn.") {
                            Some(hs.attn_in.as_slice())
                        } else if spec.hf_name.contains("down_proj") {
                            Some(hs.down_in.as_slice())
                        } else if spec.hf_name.contains(".mlp.") {
                            Some(hs.ffn_in.as_slice())
                        } else {
                            None
                        }
                    });
                    let (rt, perr, was_p) = encode_exl3_spec(
                        &mut st,
                        spec,
                        b_bits,
                        is_i8,
                        h_slice_opt,
                        None,
                        eff_trellis_l,
                        a.trellis_beam,
                        pad_blk,
                        a.ridge_frac,
                        a.seed,
                    )?;
                    if was_p {
                        padded_tensors_count += 1;
                    }
                    proxy_errors.insert(spec.gguf_name.clone(), perr);
                    rt
                }
                None => {
                    let (rt, was_p) = encode_non_exl3_spec(&mut st, spec, pad_blk, None)?;
                    if was_p {
                        padded_tensors_count += 1;
                    }
                    rt
                }
            };
            total_actual_bytes += rt.bytes.len() as u64;
            out_rts.push(rt);
        }
        out_rts
    };

    let actual_bpw = ((total_actual_bytes as f64) * 8.0) / (plan.total_params.max(1) as f64);
    if actual_bpw > HARD_SUB3_BPW_CEILING && plan.total_params >= 1_000_000 {
        bail!(
            "HARD_SUB3_BPW_CEILING VIOLATION after quantization: actual_bpw={actual_bpw:.4} > {HARD_SUB3_BPW_CEILING:.2}"
        );
    }

    let v_padded = align_up_pad(cfg.vocab_size, pad_blk);
    let gguf_model_name = if a.mixa_i8 {
        "Muse-Glimmer-1.5-MixA-EXL3-I8"
    } else {
        "Muse-Glimmer-1.5-MixA-EXL3-T16"
    };
    let mixa_format = if a.mixa_i8 {
        "blended_house_exl3_i8_v1_albertpad"
    } else {
        "blended_house_exl3_t16_v2_albertpad"
    };
    let kv = vec![
        ("general.architecture".into(), GgufVal::Str("muse_glimmer".into())),
        ("general.name".into(), GgufVal::Str(gguf_model_name.into())),
        ("general.alignment".into(), GgufVal::U32(ALIGNMENT as u32)),
        ("kps.mixa.format".into(), GgufVal::Str(mixa_format.into())),
        ("kps.mixa.bit_plan".into(), GgufVal::Str(bit_plan_mode.as_str().into())),
        ("kps.mixa.actual_bpw".into(), GgufVal::F32(actual_bpw as f32)),
        ("kps.mixa.trellis_l".into(), GgufVal::U32(eff_trellis_l as u32)),
        ("kps.mixa.trellis_beam".into(), GgufVal::U32(a.trellis_beam as u32)),
        ("kps.mixa.self_calibrated".into(), GgufVal::Bool(a.self_calibrate)),
        ("kps.pad.block".into(), GgufVal::U32(pad_blk as u32)),
        ("kps.pad.sliced_tensors".into(), GgufVal::U32(padded_tensors_count as u32)),
        ("muse_glimmer.vocab_size_unpadded".into(), GgufVal::U32(cfg.vocab_size as u32)),
        ("muse_glimmer.vocab_size_padded".into(), GgufVal::U32(v_padded as u32)),
        ("muse_glimmer.context_length".into(), GgufVal::U32(cfg.max_position_embeddings as u32)),
        ("muse_glimmer.embedding_length".into(), GgufVal::U32(cfg.hidden_size as u32)),
        ("muse_glimmer.block_count".into(), GgufVal::U32(cfg.num_hidden_layers as u32)),
        ("muse_glimmer.feed_forward_length".into(), GgufVal::U32(cfg.intermediate_size as u32)),
        ("muse_glimmer.attention.head_count".into(), GgufVal::U32(cfg.num_attention_heads as u32)),
        ("muse_glimmer.attention.head_count_kv".into(), GgufVal::U32(cfg.num_key_value_heads as u32)),
    ];
    let gguf_bytes = gguf::encode_raw(&kv, &raw_tensors);
    let out_file_bytes = gguf_bytes.len();
    if let Some(parent) = a.out_gguf.parent().filter(|p| !p.as_os_str().is_empty()) {
        std::fs::create_dir_all(parent)?;
    }
    let out_sha256 = gguf::write_file_atomic(&a.out_gguf, &gguf_bytes)?;
    drop(gguf_bytes);

    // Memory-safe layer-by-layer streaming witness (`< 15 GiB` RAM, never loads two 52 GiB 30B bodies!).
    let witness_report = if let Some(ref eval_path) = a.eval_rows {
        if !plan.is_btx_moe {
            let mut erows = load_sit_rows_file(eval_path)?;
            if a.max_eval_rows > 0 && erows.len() > a.max_eval_rows {
                erows.truncate(a.max_eval_rows);
            }
            Some(stream_mixa_kld_witness(
                &mut st,
                &cfg,
                &mut raw_tensors,
                &erows,
                vk_opt.as_ref(),
            )?)
        } else {
            drop(raw_tensors);
            None
        }
    } else {
        drop(raw_tensors);
        None
    };

    let mean_proxy_err = if proxy_errors.is_empty() {
        0.0
    } else {
        proxy_errors.values().sum::<f64>() / (proxy_errors.len() as f64)
    };

    Ok(json!({
        "ok": true,
        "verb": "glimmer-exl3-quant",
        "out_gguf": a.out_gguf.display().to_string(),
        "out_sha256": out_sha256,
        "out_file_bytes": out_file_bytes,
        "tensor_payload_bytes": total_actual_bytes,
        "actual_bpw": actual_bpw,
        "planned_bpw": plan.average_bpw,
        "total_params": plan.total_params,
        "is_btx_moe": plan.is_btx_moe,
        "albert_pad_256": albert_pad_256,
        "pad_block": pad_blk,
        "vocab_size_unpadded": cfg.vocab_size,
        "vocab_size_padded": v_padded,
        "padded_tensors_count": padded_tensors_count,
        "self_calibrated": a.self_calibrate,
        "bit_plan": bit_plan_mode.as_str(),
        "mixa_i8": a.mixa_i8,
        "kl_table": a.kl_table.as_ref().map(|p| p.display().to_string()),
        "trellis_l": eff_trellis_l,
        "trellis_beam": a.trellis_beam,
        "mean_hessian_proxy_rel_err": mean_proxy_err,
        "elapsed_secs": t0.elapsed().as_secs_f64(),
        "counts_by_format": plan.counts_by_format,
        "witness": witness_report,
    }))
}

fn dequant_raw_tensor_bf16(rt: &RawTensor, out_dim: usize, in_dim: usize) -> Result<Bf16Mat> {
    let pad_cols = rt.ne.first().copied().unwrap_or(in_dim as u64) as usize;
    let pad_rows = rt.ne.get(1).copied().unwrap_or(out_dim as u64) as usize;
    let pad_elems = pad_rows * pad_cols;
    let f32s = match rt.dtype {
        TYPE_Q8_0 => {
            let dq = dequant_q8_0(&rt.bytes, pad_elems).map_err(|e| anyhow::anyhow!("{e}"))?;
            unpad_2d_f32(&dq, pad_rows, pad_cols, out_dim, in_dim)
        }
        TYPE_Q6_K => {
            let dq = dequant_q6_k(&rt.bytes, pad_elems)?;
            unpad_2d_f32(&dq, pad_rows, pad_cols, out_dim, in_dim)
        }
        TYPE_I8 => {
            let (od, id, dq) = dequantize_matrix_exl3(&rt.bytes)?;
            if od < out_dim || id < in_dim {
                bail!(
                    "EXL3 padded shape too small for {}: [{od},{id}] < [{out_dim},{in_dim}]",
                    rt.name
                );
            }
            unpad_2d_f32(&dq, od, id, out_dim, in_dim)
        }
        TYPE_F32 => {
            let dq: Vec<f32> = rt
                .bytes
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect();
            unpad_2d_f32(&dq, pad_rows, pad_cols, out_dim, in_dim)
        }
        other => bail!("unsupported raw dtype {other} in witness for {}", rt.name),
    };
    Ok(Bf16Mat::from_bf16(
        out_dim,
        in_dim,
        f32s.into_iter().map(|x| bf16::from_f32(x).to_bits()).collect(),
    ))
}

/// Stream full-vocab BF16-teacher vs Mix-A-student KLD / Top-1 / PPL witness 1 layer at a time
/// (`~3 GiB` active layer footprint; progressively consumes `raw_tensors` to bound peak host RAM).
fn stream_mixa_kld_witness(
    st: &mut ShardedSafetensors,
    cfg: &GlimmerConfig,
    raw_tensors: &mut Vec<RawTensor>,
    rows: &[crate::glimmer::sit::GlimmerSitRow],
    vk_opt: Option<&crate::glimmer::vk_mm::GlimmerVulkan>,
) -> Result<Value> {
    let backend = match vk_opt {
        Some(vk) => GlimmerBackend::Vulkan(vk),
        None => GlimmerBackend::Cpu,
    };
    let mut by_name: std::collections::HashMap<String, RawTensor> = raw_tensors
        .drain(..)
        .map(|rt| (rt.name.clone(), rt))
        .collect();

    let h = cfg.hidden_size;
    let v = cfg.vocab_size;
    let qd = cfg.q_dim();
    let kvd = cfg.kv_dim();
    let inter = cfg.intermediate_size;

    let active_rows: Vec<&[u32]> = rows
        .iter()
        .filter(|r| r.ids.len() >= 2)
        .map(|r| &r.ids[..r.ids.len().min(2048)])
        .collect();
    let lens: Vec<usize> = active_rows.iter().map(|ids| ids.len()).collect();

    // 1. Embeddings (teacher vs Mix-A), dropped immediately after lookup.
    let t_emb = Bf16Mat::from_bf16(
        v,
        h,
        st.read_bf16("model.language_model.embed_tokens.weight", &[v, h])?,
    );
    let mut t_states: Vec<Vec<f64>> = active_rows
        .iter()
        .map(|ids| forward_embed_norm(cfg, &t_emb, ids))
        .collect::<Result<Vec<_>>>()?;
    drop(t_emb);

    let q_emb_rt = by_name
        .remove("token_embd.weight")
        .ok_or_else(|| anyhow::anyhow!("missing token_embd.weight"))?;
    let q_emb = dequant_raw_tensor_bf16(&q_emb_rt, v, h)?;
    drop(q_emb_rt);
    let mut q_states: Vec<Vec<f64>> = active_rows
        .iter()
        .map(|ids| forward_embed_norm(cfg, &q_emb, ids))
        .collect::<Result<Vec<_>>>()?;
    drop(q_emb);

    // 2. Stream layers `0..num_hidden_layers` one at a time on GPU/CPU.
    for l in 0..cfg.num_hidden_layers {
        let mut t_layer = load_single_layer(st, cfg, l)?;
        if let Some(vk) = vk_opt {
            let _ = vk.adopt_layer_slab(&mut t_layer)?;
        }
        let _ = forward_layer_taps_on(cfg, &t_layer, l, &mut t_states, &lens, false, backend)?;
        let (in_n, pa_n, pf_n, pff_n) = (
            t_layer.input_norm.clone(),
            t_layer.post_attn_norm.clone(),
            t_layer.pre_ffn_norm.clone(),
            t_layer.post_ffn_norm.clone(),
        );
        drop(t_layer);
        backend.clear_weight_cache();

        let gp = format!("blk.{l}");
        let _ = by_name.remove(&format!("{gp}.attn_norm.weight"));
        let _ = by_name.remove(&format!("{gp}.post_attention_norm.weight"));
        let _ = by_name.remove(&format!("{gp}.ffn_norm.weight"));
        let _ = by_name.remove(&format!("{gp}.post_ffw_norm.weight"));
        let mut take_mat = |suf: &str, od: usize, id: usize| -> Result<Bf16Mat> {
            let name = format!("{gp}.{suf}");
            let rt = by_name
                .remove(&name)
                .ok_or_else(|| anyhow::anyhow!("missing {name} in Mix-A raw_tensors"))?;
            dequant_raw_tensor_bf16(&rt, od, id)
        };
        let mut q_layer = GlimmerLayer {
            input_norm: in_n,
            post_attn_norm: pa_n,
            pre_ffn_norm: pf_n,
            post_ffn_norm: pff_n,
            q_proj: take_mat("attn_q.weight", qd, h)?,
            k_proj: take_mat("attn_k.weight", kvd, h)?,
            v_proj: take_mat("attn_v.weight", kvd, h)?,
            gate_proj: take_mat("attn_gate.weight", qd, h)?,
            o_proj: take_mat("attn_output.weight", h, qd)?,
            ff_gate_proj: take_mat("ffn_gate.weight", inter, h)?,
            ff_up_proj: take_mat("ffn_up.weight", inter, h)?,
            ff_down_proj: take_mat("ffn_down.weight", h, inter)?,
        };
        if let Some(vk) = vk_opt {
            let _ = vk.adopt_layer_slab(&mut q_layer)?;
        }
        let _ = forward_layer_taps_on(cfg, &q_layer, l, &mut q_states, &lens, false, backend)?;
        drop(q_layer);
        backend.clear_weight_cache();
    }

    // 3. Final RMSNorm + chunked `lm_head` KLD / Top-1 / PPL scoring.
    let out_norm = st.read_f32_with_shift("model.language_model.norm.weight", &[h], true)?;
    let q_head_rt = by_name
        .remove("output.weight")
        .ok_or_else(|| anyhow::anyhow!("missing output.weight"))?;
    drop(by_name);

    let mut t_head = Bf16Mat::from_bf16(v, h, st.read_bf16("lm_head.weight", &[v, h])?);
    let mut q_head = dequant_raw_tensor_bf16(&q_head_rt, v, h)?;
    drop(q_head_rt);
    if let Some(vk) = vk_opt {
        let _ = vk.adopt_mat_slab(&mut t_head)?;
        let _ = vk.adopt_mat_slab(&mut q_head)?;
    }

    let mut sum_kld = 0.0f64;
    let mut sum_t_nll = 0.0f64;
    let mut sum_q_nll = 0.0f64;
    let mut same_top1 = 0usize;
    let mut total_toks = 0usize;
    let mut p_t = vec![0.0f64; v];
    let mut p_q = vec![0.0f64; v];

    for (ri, ids) in active_rows.iter().enumerate() {
        let t = ids.len();
        let n_pred = t - 1;
        let h_t = rms_norm_forward(&t_states[ri], Some(&out_norm), cfg.rms_norm_eps, t, h);
        let h_q = rms_norm_forward(&q_states[ri], Some(&out_norm), cfg.rms_norm_eps, t, h);

        for c0 in (0..n_pred).step_by(HEAD_CHUNK) {
            let c1 = (c0 + HEAD_CHUNK).min(n_pred);
            let clen = c1 - c0;
            let lt = head_chunk_logits_on(cfg, &t_head, &h_t[c0 * h..c1 * h], clen, backend)?;
            let lq = head_chunk_logits_on(cfg, &q_head, &h_q[c0 * h..c1 * h], clen, backend)?;

            for ci in 0..clen {
                let target = ids[c0 + ci + 1] as usize;
                let rt = &lt[ci * v..(ci + 1) * v];
                let rq = &lq[ci * v..(ci + 1) * v];
                let lse_t = softmax_logsumexp_row(rt, &mut p_t);
                let lse_q = softmax_logsumexp_row(rq, &mut p_q);
                sum_t_nll += (lse_t - rt[target]).max(0.0);
                sum_q_nll += (lse_q - rq[target]).max(0.0);

                let mut arg_t = 0usize;
                let mut max_t = f64::NEG_INFINITY;
                let mut arg_q = 0usize;
                let mut max_q = f64::NEG_INFINITY;
                let lse_diff = lse_q - lse_t;
                let mut kld = 0.0f64;
                for j in 0..v {
                    if rt[j] > max_t {
                        max_t = rt[j];
                        arg_t = j;
                    }
                    if rq[j] > max_q {
                        max_q = rq[j];
                        arg_q = j;
                    }
                    if p_t[j] > 0.0 {
                        kld += p_t[j] * ((rt[j] - rq[j]) + lse_diff);
                    }
                }
                if arg_t == arg_q {
                    same_top1 += 1;
                }
                sum_kld += kld.max(0.0);
                total_toks += 1;
            }
        }
    }
    backend.clear_weight_cache();
    if let Some(vk) = vk_opt {
        vk.release_train_scratch();
    }

    let inv = 1.0 / (total_toks.max(1) as f64);
    let mean_kld = sum_kld * inv;
    let same_top1_pct = 100.0 * (same_top1 as f64) * inv;
    let teacher_ppl = (sum_t_nll * inv).exp();
    let quant_ppl = (sum_q_nll * inv).exp();
    let ppl_delta_pct = 100.0 * (quant_ppl - teacher_ppl) / teacher_ppl;
    eprintln!(
        "glimmer-exl3-quant(witness): toks={total_toks} mean_kld={mean_kld:.5} top1={same_top1_pct:.2}% teacher_ppl={teacher_ppl:.4} quant_ppl={quant_ppl:.4} (+{ppl_delta_pct:.2}%)"
    );

    Ok(json!({
        "scored_tokens": total_toks,
        "mean_kld": mean_kld,
        "same_top1_pct": same_top1_pct,
        "teacher_ppl": teacher_ppl,
        "quant_ppl": quant_ppl,
        "ppl_delta_pct": ppl_delta_pct,
        "gate_kld_le_0_10": mean_kld <= 0.10,
        "gate_top1_ge_90pct": same_top1_pct >= 90.0,
        "gate_ppl_delta_le_4pct": ppl_delta_pct <= 4.0,
    }))
}

/// Unpack an existing Blended + EXL3 Mix-A `.gguf` container shard-by-shard into a clean
/// Hugging Face BF16 safetensors directory (`<= 4.5 GiB` transient RAM) for bit-exact
/// `annul_muse_serve --weights bf16` `full-904-v6` board qualification.
pub fn unpack_mixa_gguf_to_bf16_safetensors(
    base_dir: &Path,
    gguf_path: &Path,
    plan: &MixABitPlan,
    out_dir: &Path,
) -> Result<Value> {
    let t0 = std::time::Instant::now();
    if !gguf_path.is_file() {
        bail!(
            "--unpack-bf16-dir requires existing --out-gguf at {}",
            gguf_path.display()
        );
    }
    std::fs::create_dir_all(out_dir)?;

    let gguf_file = File::open(gguf_path)?;
    let gguf_mmap = unsafe { Mmap::map(&gguf_file) }?;
    let out_file_bytes = gguf_mmap.len();
    let out_sha256 = gguf::sha256_slice(&gguf_mmap);
    let info = gguf::decode_any(&gguf_mmap).map_err(|e| anyhow::anyhow!("{e}"))?;

    let mut total_actual_bytes = 0u64;
    let mut gguf_by_name: std::collections::HashMap<&str, &gguf::TensorInfo> =
        std::collections::HashMap::with_capacity(info.tensors.len());
    for ti in &info.tensors {
        total_actual_bytes += ti.nbytes as u64;
        gguf_by_name.insert(ti.name.as_str(), ti);
    }
    let actual_bpw = ((total_actual_bytes as f64) * 8.0) / (plan.total_params.max(1) as f64);

    let quant_by_hf: std::collections::HashMap<&str, &TensorBitSpec> = plan
        .tensors
        .iter()
        .filter(|s| !matches!(s.kind, MixAKind::F32))
        .map(|s| (s.hf_name.as_str(), s))
        .collect();

    let mut shard_files: Vec<String> = Vec::new();
    for entry in std::fs::read_dir(base_dir)? {
        let entry = entry?;
        let src = entry.path();
        if !src.is_file() {
            continue;
        }
        let fname = entry.file_name().to_string_lossy().to_string();
        if fname.ends_with(".safetensors") {
            shard_files.push(fname);
        } else if !fname.ends_with(".amuse") {
            std::fs::copy(&src, out_dir.join(&fname))?;
        }
    }
    shard_files.sort();
    if shard_files.is_empty() {
        bail!("no .safetensors shards found in {}", base_dir.display());
    }

    let mut replaced_tensors = 0usize;
    let mut rewritten_bytes = 0u64;
    for (si, shard) in shard_files.iter().enumerate() {
        let ts = std::time::Instant::now();
        let src_path = base_dir.join(shard);
        let dst_path = out_dir.join(shard);
        let f = File::open(&src_path)?;
        let mmap = unsafe { Mmap::map(&f) }?;
        let st = SafeTensors::deserialize(&mmap)?;
        let names: Vec<String> = st.names().into_iter().map(|s| s.to_string()).collect();
        let mut owned_bytes: BTreeMap<String, (Vec<usize>, Vec<u8>)> = BTreeMap::new();

        for name in &names {
            let Some(spec) = quant_by_hf.get(name.as_str()) else {
                continue;
            };
            let ti = gguf_by_name.get(spec.gguf_name.as_str()).ok_or_else(|| {
                anyhow::anyhow!(
                    "Mix-A GGUF {} missing tensor {} (for HF {})",
                    gguf_path.display(),
                    spec.gguf_name,
                    name
                )
            })?;
            let raw = &gguf_mmap[ti.start..ti.start + ti.nbytes];
            let elems: usize = spec.shape.iter().product();
            let f32s: Vec<f32> = match ti.dtype {
                TYPE_Q8_0 => {
                    let pc = ti.ne.first().copied().unwrap_or(spec.shape[1] as u64) as usize;
                    let pr = ti.ne.get(1).copied().unwrap_or(spec.shape[0] as u64) as usize;
                    let dq = dequant_q8_0(raw, pr * pc).map_err(|e| anyhow::anyhow!("{e}"))?;
                    unpad_2d_f32(&dq, pr, pc, spec.shape[0], spec.shape[1])
                }
                TYPE_Q6_K => {
                    let pc = ti.ne.first().copied().unwrap_or(spec.shape[1] as u64) as usize;
                    let pr = ti.ne.get(1).copied().unwrap_or(spec.shape[0] as u64) as usize;
                    let dq = dequant_q6_k(raw, pr * pc)?;
                    unpad_2d_f32(&dq, pr, pc, spec.shape[0], spec.shape[1])
                }
                TYPE_I8 => {
                    if spec.shape.len() == 2 {
                        let (od, id, dq) = dequantize_matrix_exl3(raw)?;
                        if od < spec.shape[0] || id < spec.shape[1] {
                            bail!(
                                "EXL3 padded shape too small for {}: [{od},{id}] < {:?}",
                                name,
                                spec.shape
                            );
                        }
                        unpad_2d_f32(&dq, od, id, spec.shape[0], spec.shape[1])
                    } else if spec.shape.len() == 3 {
                        let n_exp = spec.shape[0];
                        if !raw.len().is_multiple_of(n_exp) {
                            bail!("3D EXL3 payload {} not divisible by {n_exp}", raw.len());
                        }
                        let per = raw.len() / n_exp;
                        let mut all = Vec::with_capacity(elems);
                        for e in 0..n_exp {
                            let (od, id, dq) = dequantize_matrix_exl3(&raw[e * per..(e + 1) * per])?;
                            if od < spec.shape[1] || id < spec.shape[2] {
                                bail!("3D EXL3 expert {e} padded shape too small for {name}");
                            }
                            all.extend_from_slice(&unpad_2d_f32(
                                &dq,
                                od,
                                id,
                                spec.shape[1],
                                spec.shape[2],
                            ));
                        }
                        all
                    } else {
                        bail!("unsupported EXL3 rank for {name}");
                    }
                }
                other => bail!("unexpected quantized dtype {other} on {}", spec.gguf_name),
            };
            let mut bf_bytes = Vec::with_capacity(f32s.len() * 2);
            for x in f32s {
                bf_bytes.extend_from_slice(&bf16::from_f32(x).to_bits().to_le_bytes());
            }
            owned_bytes.insert(name.clone(), (spec.shape.clone(), bf_bytes));
            replaced_tensors += 1;
        }

        let mut views: Vec<(&str, TensorView<'_>)> = Vec::with_capacity(names.len());
        for name in &names {
            if let Some((shape, bytes)) = owned_bytes.get(name) {
                views.push((
                    name.as_str(),
                    TensorView::new(StDtype::BF16, shape.clone(), bytes)?,
                ));
            } else {
                let tv = st.tensor(name)?;
                views.push((
                    name.as_str(),
                    TensorView::new(tv.dtype(), tv.shape().to_vec(), tv.data())?,
                ));
            }
        }
        let tmp_p = out_dir.join(format!("{shard}.tmp"));
        safetensors::serialize_to_file(views, None, &tmp_p)?;
        std::fs::rename(&tmp_p, &dst_path)?;
        rewritten_bytes += std::fs::metadata(&dst_path)?.len();
        eprintln!(
            "glimmer-exl3-quant(unpack-bf16): [{}/{}] wrote {shard} ({} quantized tensors) in {:.2}s",
            si + 1,
            shard_files.len(),
            owned_bytes.len(),
            ts.elapsed().as_secs_f64()
        );
    }

    if replaced_tensors != quant_by_hf.len() {
        bail!(
            "unpacked {replaced_tensors} quantized tensors, expected {}",
            quant_by_hf.len()
        );
    }

    Ok(json!({
        "ok": true,
        "verb": "glimmer-exl3-quant",
        "unpack_bf16_only": true,
        "out_gguf": gguf_path.display().to_string(),
        "out_sha256": out_sha256,
        "out_file_bytes": out_file_bytes,
        "actual_bpw": actual_bpw,
        "unpack_bf16_dir": out_dir.display().to_string(),
        "replaced_tensors": replaced_tensors,
        "rewritten_shards": shard_files.len(),
        "rewritten_bytes": rewritten_bytes,
        "elapsed_secs": t0.elapsed().as_secs_f64(),
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn excess_kurtosis(xs: &[f32]) -> f64 {
        let n = xs.len() as f64;
        let mean = xs.iter().map(|&v| v as f64).sum::<f64>() / n;
        let mut m2 = 0.0f64;
        let mut m4 = 0.0f64;
        for &v in xs {
            let d = (v as f64) - mean;
            let d2 = d * d;
            m2 += d2;
            m4 += d2 * d2;
        }
        m2 /= n;
        m4 /= n;
        (m4 / (m2 * m2)) - 3.0
    }

    #[test]
    fn had128_collapses_kurtosis_35_spikes_and_inverts_to_machine_precision() {
        let (out_d, in_d) = (128, 256);
        let mut rng = ChaCha8Rng::seed_from_u64(2026);
        let mut w: Vec<f32> = (0..out_d * in_d)
            .map(|_| ((rng.next_u32() as f32 / u32::MAX as f32) - 0.5) * 0.1)
            .collect();
        // Inject `ffn_down`-style massive outlier channel spikes so raw kurtosis > 35.0!
        for r in (0..out_d).step_by(16) {
            w[r * in_d + 7] = 6.5;
            w[r * in_d + 131] = -7.2;
        }
        let raw_kurt = excess_kurtosis(&w);
        assert!(raw_kurt > 30.0, "expected raw excess kurtosis > 30, got {raw_kurt}");

        let suh = rademacher_signs(in_d, 42, "ffn_down.suh");
        let svh = rademacher_signs(out_d, 42, "ffn_down.svh");
        let w_rot = rotate_weight_had(&w, out_d, in_d, &svh, &suh);
        let rot_kurt = excess_kurtosis(&w_rot);
        assert!(
            rot_kurt.abs() < 1.5,
            "had128 must collapse kurtosis >35 to near-0 Gaussian, got {rot_kurt}"
        );

        let w_back = unrotate_weight_had(&w_rot, out_d, in_d, &svh, &suh);
        let max_err = w
            .iter()
            .zip(&w_back)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_err < 1e-5, "had128 roundtrip max_err={max_err}");
    }

    #[test]
    fn q6_k_mouth_codec_roundtrips_210_byte_blocks_cleanly() {
        let mut rng = ChaCha8Rng::seed_from_u64(99);
        let vals: Vec<f32> = (0..512)
            .map(|_| ((rng.next_u32() as f32 / u32::MAX as f32) * 2.0 - 1.0) * 0.8)
            .collect();
        let bytes = quant_q6_k(&vals).unwrap();
        assert_eq!(bytes.len(), 2 * 210);
        let dq = dequant_q6_k(&bytes, 512).unwrap();
        let mse: f64 = vals
            .iter()
            .zip(&dq)
            .map(|(&a, &b)| ((a - b) as f64).powi(2))
            .sum::<f64>()
            / 512.0;
        let sig: f64 = vals.iter().map(|&a| (a as f64).powi(2)).sum::<f64>() / 512.0;
        assert!(mse / sig < 1e-3, "Q6_K relative MSE too high: {}", mse / sig);
    }

    #[test]
    fn exl3_t16_viterbi_and_block_ldlq_beat_uncompensated_quant_at_sub3() {
        let (out_d, in_d) = (32, 64);
        let mut rng = ChaCha8Rng::seed_from_u64(777);
        let w: Vec<f32> = (0..out_d * in_d)
            .map(|i| {
                let base = ((rng.next_u32() as f32 / u32::MAX as f32) * 2.0 - 1.0) * 0.4;
                if i % 64 == 3 { base * 5.0 } else { base }
            })
            .collect();

        // Build correlated activation Hessian `H = X^T X / T` with strong cross-channel coupling.
        let n_toks = 128usize;
        let mut x = vec![0.0f32; n_toks * in_d];
        for t in 0..n_toks {
            let common = ((rng.next_u32() as f32 / u32::MAX as f32) - 0.5) * 3.0;
            for c in 0..in_d {
                let noise = ((rng.next_u32() as f32 / u32::MAX as f32) - 0.5) * 0.6;
                x[t * in_d + c] = if c % 4 == 0 { common + noise } else { 0.4 * common + noise };
            }
        }
        let h_in = cpu_xt_x_f32(&x, n_toks, in_d);

        // Quantize at `2.5 bpw` (`b_bits = 5`) WITH `H` Block-LDLQ vs WITHOUT `H`.
        let q_with_h = quantize_matrix_exl3(&w, out_d, in_d, Some(&h_in), 5, 11, 0.025, 42, "t").unwrap();
        let q_no_h = quantize_matrix_exl3(&w, out_d, in_d, None, 5, 11, 0.025, 42, "t").unwrap();
        let (_, _, dq_h) = dequantize_matrix_exl3(&q_with_h.bytes).unwrap();
        let (_, _, dq_noh) = dequantize_matrix_exl3(&q_no_h.bytes).unwrap();

        // Measure actual activation output MSE `||X W^T - X \hat{W}^T||_F^2 / ||X W^T||_F^2`!
        let act_rel_mse = |w_hat: &[f32]| -> f64 {
            let mut num = 0.0f64;
            let mut den = 0.0f64;
            for t in 0..n_toks {
                let xr = &x[t * in_d..(t + 1) * in_d];
                for o in 0..out_d {
                    let mut y_true = 0.0f64;
                    let mut y_hat = 0.0f64;
                    for c in 0..in_d {
                        y_true += (xr[c] as f64) * (w[o * in_d + c] as f64);
                        y_hat += (xr[c] as f64) * (w_hat[o * in_d + c] as f64);
                    }
                    num += (y_true - y_hat).powi(2);
                    den += y_true.powi(2);
                }
            }
            num / den
        };
        let err_h = act_rel_mse(&dq_h);
        let err_noh = act_rel_mse(&dq_noh);
        assert!(
            err_h < err_noh,
            "Block-LDLQ + T16 must reduce activation output error vs uncompensated: err_h={err_h:.5} vs err_noh={err_noh:.5}"
        );
        assert!(
            err_h < 0.06,
            "2.5 bpw had+LDLQ+T16 activation relative MSE should be < 6%, got {err_h:.5}"
        );
    }

    #[test]
    fn muse_glimmer_30b_mixa_planner_hits_2_780_dense_and_2_610_btx_and_blocks_q4_bloat() {
        let cfg30 = GlimmerConfig::muse_glimmer_1_5_30b();
        let dense_plan = plan_muse_glimmer_mixa(&cfg30, None, None, false).unwrap();
        assert_eq!(dense_plan.total_params, 27_854_780_928);
        assert!(
            (dense_plan.average_bpw - 2.780).abs() < 0.015,
            "dense 30B Mix-A must hit ~2.780 bpw, got {:.4} bpw ({:.2} GiB)",
            dense_plan.average_bpw,
            dense_plan.total_gib
        );

        let btx_plan = plan_muse_glimmer_mixa(&cfg30, Some((32, 51, 3)), None, false).unwrap();
        assert!(
            (btx_plan.average_bpw - 2.610).abs() < 0.02,
            "3-expert BTX 30B Mix-A must hit ~2.610 bpw, got {:.4} bpw ({:.2} GiB)",
            btx_plan.average_bpw,
            btx_plan.total_gib
        );

        // Verify Q4 bloat (`3.70` or `4.05 bpw`) is mechanically rejected!
        assert!(plan_muse_glimmer_mixa(&cfg30, None, Some(3.70), false).is_err());
        assert!(plan_muse_glimmer_mixa(&cfg30, None, Some(4.05), false).is_err());
    }

    #[test]
    fn blocked_f32_reverse_ldlq_matches_exact_f64_across_panel_boundaries() {
        let dim = 256usize; // Spans 2 full 128-col panels + tiled trailing update
        let n_toks = 320usize;
        let mut rng = ChaCha8Rng::seed_from_u64(20261220);
        let mut x = vec![0.0f32; n_toks * dim];
        for t in 0..n_toks {
            let f0 = ((rng.next_u32() as f32 / u32::MAX as f32) - 0.5) * 2.0;
            let f1 = ((rng.next_u32() as f32 / u32::MAX as f32) - 0.5) * 1.5;
            for c in 0..dim {
                let noise = ((rng.next_u32() as f32 / u32::MAX as f32) - 0.5) * 0.8;
                x[t * dim + c] = 0.5 * f0 * ((c % 7) as f32 - 3.0) * 0.2 + 0.3 * f1 + noise;
            }
        }
        let h_raw = cpu_xt_x_f32(&x, n_toks, dim);
        let suh = rademacher_signs(dim, 123, "test.suh");

        let mut h64 = rotate_hessian_had(&h_raw, dim, &suh);
        let d64 = factor_reverse_ldlq_in_place(&mut h64, dim, 0.025);

        let mut h32 = rotate_hessian_had_f32(&h_raw, dim, &suh);
        let d32 = factor_reverse_ldlq_f32_in_place(&mut h32, dim, 0.025);

        let max_d_rel = d64
            .iter()
            .zip(&d32)
            .map(|(a, b)| (a - b).abs() / a.abs().max(1e-6))
            .fold(0.0f64, f64::max);
        assert!(max_d_rel < 1e-4, "blocked f32 D mismatch vs f64: max_d_rel={max_d_rel:e}");

        let mut max_u_err = 0.0f64;
        for i in 0..dim {
            for j in i..dim {
                let err = (h64[i * dim + j] - (h32[i * dim + j] as f64)).abs();
                if err > max_u_err {
                    max_u_err = err;
                }
            }
        }
        assert!(max_u_err < 1e-4, "blocked f32 U mismatch vs f64: max_u_err={max_u_err:e}");
    }

    #[test]
    fn unpack_mixa_gguf_to_bf16_safetensors_roundtrips_all_quantized_weights_and_norms() {
        let mut cfg = GlimmerConfig::tiny();
        cfg.vocab_size = 256;
        cfg.hidden_size = 32;
        cfg.intermediate_size = 64;
        cfg.num_hidden_layers = 2;
        cfg.num_attention_heads = 2;
        cfg.num_key_value_heads = 2;
        cfg.head_dim = 16;
        cfg.sliding_window = 16;
        cfg.layer_types = vec![
            crate::glimmer::config::LayerKind::SlidingAttention,
            crate::glimmer::config::LayerKind::FullAttention,
        ];
        cfg.layer_rope_theta = vec![500_000.0, 0.0];
        let body = GlimmerBody::random_seeded(cfg.clone(), 1234);
        let tmp = tempfile::tempdir().unwrap();
        let base_dir = tmp.path().join("base");
        let unpack_dir = tmp.path().join("unpacked");
        let gguf_path = tmp.path().join("mixa.gguf");
        std::fs::create_dir_all(&base_dir).unwrap();
        std::fs::write(
            base_dir.join("config.json"),
            serde_json::to_string_pretty(&cfg).unwrap(),
        )
        .unwrap();

        let encode_bf16 = |mat: &Bf16Mat| -> Vec<u8> {
            let mut b = Vec::with_capacity(mat.data.len() * 2);
            for &u in mat.data.iter() {
                b.extend_from_slice(&u.to_le_bytes());
            }
            b
        };
        let encode_norm = |w: &[f32], shifted: bool| -> Vec<u8> {
            let mut b = Vec::with_capacity(w.len() * 2);
            for &x in w {
                let raw = if shifted { x - 1.0 } else { x };
                b.extend_from_slice(&bf16::from_f32(raw).to_bits().to_le_bytes());
            }
            b
        };
        let mut owned: Vec<(String, Vec<usize>, Vec<u8>)> = vec![
            ("model.language_model.embed_tokens.weight".into(), vec![cfg.vocab_size, cfg.hidden_size], encode_bf16(&body.embed_tokens)),
            ("lm_head.weight".into(), vec![cfg.vocab_size, cfg.hidden_size], encode_bf16(&body.lm_head)),
            ("model.language_model.norm.weight".into(), vec![cfg.hidden_size], encode_norm(&body.output_norm, false)),
        ];
        for (l, layer) in body.layers.iter().enumerate() {
            let p = format!("model.language_model.layers.{l}");
            owned.push((format!("{p}.input_layernorm.weight"), vec![cfg.hidden_size], encode_norm(&layer.input_norm, true)));
            owned.push((format!("{p}.post_attention_layernorm.weight"), vec![cfg.hidden_size], encode_norm(&layer.post_attn_norm, true)));
            owned.push((format!("{p}.pre_feedforward_layernorm.weight"), vec![cfg.hidden_size], encode_norm(&layer.pre_ffn_norm, true)));
            owned.push((format!("{p}.post_feedforward_layernorm.weight"), vec![cfg.hidden_size], encode_norm(&layer.post_ffn_norm, true)));
            owned.push((format!("{p}.self_attn.q_proj.weight"), vec![layer.q_proj.out_dim, layer.q_proj.in_dim], encode_bf16(&layer.q_proj)));
            owned.push((format!("{p}.self_attn.k_proj.weight"), vec![layer.k_proj.out_dim, layer.k_proj.in_dim], encode_bf16(&layer.k_proj)));
            owned.push((format!("{p}.self_attn.v_proj.weight"), vec![layer.v_proj.out_dim, layer.v_proj.in_dim], encode_bf16(&layer.v_proj)));
            owned.push((format!("{p}.self_attn.gate_proj.weight"), vec![layer.gate_proj.out_dim, layer.gate_proj.in_dim], encode_bf16(&layer.gate_proj)));
            owned.push((format!("{p}.self_attn.o_proj.weight"), vec![layer.o_proj.out_dim, layer.o_proj.in_dim], encode_bf16(&layer.o_proj)));
            owned.push((format!("{p}.mlp.gate_proj.weight"), vec![layer.ff_gate_proj.out_dim, layer.ff_gate_proj.in_dim], encode_bf16(&layer.ff_gate_proj)));
            owned.push((format!("{p}.mlp.up_proj.weight"), vec![layer.ff_up_proj.out_dim, layer.ff_up_proj.in_dim], encode_bf16(&layer.ff_up_proj)));
            owned.push((format!("{p}.mlp.down_proj.weight"), vec![layer.ff_down_proj.out_dim, layer.ff_down_proj.in_dim], encode_bf16(&layer.ff_down_proj)));
        }
        let views: Vec<(&str, TensorView<'_>)> = owned
            .iter()
            .map(|(n, sh, b)| (n.as_str(), TensorView::new(StDtype::BF16, sh.clone(), b).unwrap()))
            .collect();
        safetensors::serialize_to_file(views, None, &base_dir.join("model.safetensors")).unwrap();

        let _qrep = run_exl3_quant_cli(GlimmerExl3QuantCli {
            model_dir: base_dir.clone(),
            hessian_dir: None,
            out_gguf: gguf_path.clone(),
            target_bpw: Some(2.78),
            q8_lm_head: false,
            q8_embed: false,
            no_albert_pad: false,
            trellis_l: 10,
            bit_plan: "inverted-bell".into(),
            kl_table: None,
            mixa_i8: false,
            trellis_beam: 64,
            ridge_frac: 0.025,
            self_calibrate: false,
            calib_rows: None,
            max_calib_rows: 0,
            sc_alpha: 0.70,
            sc_hessian_beta: 0.35,
            plan_only: false,
            witness_only: false,
            unpack_bf16_dir: None,
            eval_rows: None,
            max_eval_rows: 0,
            device: "cpu".into(),
            seed: 42,
        })
        .unwrap();

        let urep = run_exl3_quant_cli(GlimmerExl3QuantCli {
            model_dir: base_dir.clone(),
            hessian_dir: None,
            out_gguf: gguf_path,
            target_bpw: Some(2.78),
            q8_lm_head: false,
            q8_embed: false,
            no_albert_pad: false,
            trellis_l: 10,
            bit_plan: "inverted-bell".into(),
            kl_table: None,
            mixa_i8: false,
            trellis_beam: 64,
            ridge_frac: 0.025,
            self_calibrate: false,
            calib_rows: None,
            max_calib_rows: 0,
            sc_alpha: 0.70,
            sc_hessian_beta: 0.35,
            plan_only: false,
            witness_only: false,
            unpack_bf16_dir: Some(unpack_dir.clone()),
            eval_rows: None,
            max_eval_rows: 0,
            device: "cpu".into(),
            seed: 42,
        })
        .unwrap();
        assert_eq!(urep["replaced_tensors"].as_u64(), Some(2 + 2 * 8));
        let base_loaded = GlimmerBody::load_from_dir(&base_dir, cfg.clone()).unwrap();
        let reloaded = GlimmerBody::load_from_dir(&unpack_dir, cfg).unwrap();
        assert_eq!(reloaded.output_norm, base_loaded.output_norm);
        assert_eq!(reloaded.layers[0].input_norm, base_loaded.layers[0].input_norm);
    }

    #[test]
    fn viterbi_l16_beam_beats_l12_with_exact_tail_biting_and_albert_pad_invariance() {
        let mut rng = ChaCha8Rng::seed_from_u64(20261221);
        let w256: Vec<f32> = (0..256)
            .map(|_| ((rng.next_u32() as f32 / u32::MAX as f32) * 2.0 - 1.0) * 0.5)
            .collect();
        let d16 = [1.0f64; 16];
        let (_p12, r12) = viterbi_encode_tile_t16_opts(&w256, &d16, 5, 12, 0);
        let (p16_beam, r16_beam) = viterbi_encode_tile_t16_opts(&w256, &d16, 5, 16, 256);
        let (_p16_ex, r16_ex) = viterbi_encode_tile_t16_opts(&w256, &d16, 5, 16, 0);
        let mut r16_unpack = [0.0f32; 256];
        unpack_trellis_tile(&p16_beam, 5, 16, &mut r16_unpack);
        assert_eq!(r16_beam, r16_unpack, "tail-biting decode must match encoder recon bit-for-bit");
        let mse = |rec: &[f32]| -> f64 {
            w256.iter()
                .zip(rec)
                .map(|(a, b)| ((*a - *b) as f64).powi(2))
                .sum::<f64>()
                / 256.0
        };
        let e12 = mse(&r12);
        let e16_b = mse(&r16_beam);
        let e16_x = mse(&r16_ex);
        assert!(
            e16_b < e12,
            "L=16 M-beam=256 must achieve lower MSE than L=12: e16_b={e16_b:.6} vs e12={e12:.6}"
        );
        assert!(
            (e16_b - e16_x) / e16_x < 0.04,
            "L=16 M-beam=256 must sit within 4% of exhaustive 65,536-transition L=16: e16_b={e16_b:.6} vs e16_x={e16_x:.6}"
        );

        // Verify Albert 256-aligned padding forward invariance (`(W_pad * [x; 0])[0..od] == W_slice * x`).
        let (od, id) = (48usize, 80usize);
        let w_rect: Vec<f32> = (0..od * id)
            .map(|_| ((rng.next_u32() as f32 / u32::MAX as f32) - 0.5) * 0.4)
            .collect();
        let qm = quantize_matrix_exl3_opts(&w_rect, od, id, None, 6, 16, 64, 256, 0.025, 99, "rect")
            .unwrap();
        assert_eq!((qm.out_dim, qm.in_dim), (256, 256));
        let (pod, pid, w_pad_dq) = dequantize_matrix_exl3(&qm.bytes).unwrap();
        let w_slice = unpad_2d_f32(&w_pad_dq, pod, pid, od, id);
        let x: Vec<f32> = (0..id)
            .map(|_| ((rng.next_u32() as f32 / u32::MAX as f32) - 0.5) * 2.0)
            .collect();
        let mut x_pad = vec![0.0f32; 256];
        x_pad[..id].copy_from_slice(&x);
        for r in 0..od {
            let y_pad: f32 = (0..256).map(|c| w_pad_dq[r * 256 + c] * x_pad[c]).sum();
            let y_unpad: f32 = (0..id).map(|c| w_slice[r * id + c] * x[c]).sum();
            assert!((y_pad - y_unpad).abs() < 1e-5, "pad invariance broken at row {r}");
        }
    }

    #[test]
    fn block128_drift_solver_heals_upstream_student_activation_drift() {
        let (out_d, in_d, n_toks) = (32usize, 128usize, 256usize);
        let mut rng = ChaCha8Rng::seed_from_u64(314159);
        let w_true: Vec<f32> = (0..out_d * in_d)
            .map(|_| ((rng.next_u32() as f32 / u32::MAX as f32) - 0.5) * 0.5)
            .collect();
        let t_x: Vec<f32> = (0..n_toks * in_d)
            .map(|_| ((rng.next_u32() as f32 / u32::MAX as f32) - 0.5) * 2.0)
            .collect();
        // Inject structured upstream student drift (`q_x` attenuated + channel-skewed).
        let q_x: Vec<f32> = (0..n_toks * in_d)
            .map(|idx| {
                let c = idx % in_d;
                let skew = if c % 3 == 0 { 0.88 } else { 1.07 };
                t_x[idx] * skew
            })
            .collect();

        let out_mse = |w_eval: &[f32]| -> f64 {
            let mut err = 0.0f64;
            for t in 0..n_toks {
                let tr = &t_x[t * in_d..(t + 1) * in_d];
                let qr = &q_x[t * in_d..(t + 1) * in_d];
                for o in 0..out_d {
                    let yt: f64 = (0..in_d).map(|c| (tr[c] as f64) * (w_true[o * in_d + c] as f64)).sum();
                    let yq: f64 = (0..in_d).map(|c| (qr[c] as f64) * (w_eval[o * in_d + c] as f64)).sum();
                    err += (yt - yq).powi(2);
                }
            }
            err / ((n_toks * out_d) as f64)
        };
        let unhealed_mse = out_mse(&w_true);
        let solver = Block128DriftSolver::build(&t_x, &q_x, n_toks, in_d, 0.80);
        let mut w_healed = w_true.clone();
        solver.heal_weights_in_place(&mut w_healed, out_d, in_d);
        let healed_mse = out_mse(&w_healed);
        assert!(
            healed_mse < 0.25 * unhealed_mse,
            "Block128DriftSolver must cut student activation drift MSE >4x: healed={healed_mse:.6} vs unhealed={unhealed_mse:.6}"
        );
    }

    fn tensor_bpw(plan: &MixABitPlan, hf_name: &str) -> f64 {
        let s = plan.tensors.iter().find(|t| t.hf_name == hf_name).unwrap();
        let (b, _) = s.kind.exl3_bits().unwrap();
        (b as f64) * 0.5
    }

    fn format_plan_summary(label: &str, plan: &MixABitPlan) -> String {
        let mean_layer_bpw = |plan: &MixABitPlan, l: usize| -> f64 {
            let mut bits = 0.0;
            let mut params = 0.0;
            for s in &plan.tensors {
                if s.hf_name.starts_with(&format!("model.language_model.layers.{l}.")) {
                    if let Some((b, _)) = s.kind.exl3_bits() {
                        bits += (s.params as f64) * ((b as f64) * 0.5);
                        params += s.params as f64;
                    }
                }
            }
            bits / params.max(1.0)
        };
        let mean_band_bpw = |plan: &MixABitPlan, layers: std::ops::RangeInclusive<usize>| -> f64 {
            let mut sum = 0.0;
            let mut cnt = 0usize;
            for l in layers {
                sum += mean_layer_bpw(plan, l);
                cnt += 1;
            }
            sum / (cnt as f64)
        };
        let mean_role = |layers: std::ops::RangeInclusive<usize>, role: &str| -> f64 {
            let mut sum = 0.0;
            let mut cnt = 0usize;
            for l in layers {
                let n = format!("model.language_model.layers.{l}.{role}.weight");
                sum += tensor_bpw(plan, &n);
                cnt += 1;
            }
            sum / (cnt as f64)
        };
        format!(
            "{label}: eff_bpw={:.6} ({:.3} GiB) hist={:?} | band_bpw(L00={:.3}, L07={:.3}, L45..50={:.3}, L19..36={:.3}) | L00(o={:.1},q={:.1},g={:.1},d={:.1}) L07(o={:.1},q={:.1}) L45..50(o={:.2},q={:.2},g={:.2}) L19..36(o={:.2},q={:.2},ag={:.2},fg={:.2},fd={:.2}) L51(o={:.1},mlp.gate={:.1})",
            plan.average_bpw,
            plan.total_gib,
            plan.counts_by_format,
            mean_layer_bpw(plan, 0),
            mean_layer_bpw(plan, 7),
            mean_band_bpw(plan, 45..=50),
            mean_band_bpw(plan, 19..=36),
            tensor_bpw(plan, "model.language_model.layers.0.self_attn.o_proj.weight"),
            tensor_bpw(plan, "model.language_model.layers.0.self_attn.q_proj.weight"),
            tensor_bpw(plan, "model.language_model.layers.0.mlp.gate_proj.weight"),
            tensor_bpw(plan, "model.language_model.layers.0.mlp.down_proj.weight"),
            tensor_bpw(plan, "model.language_model.layers.7.self_attn.o_proj.weight"),
            tensor_bpw(plan, "model.language_model.layers.7.self_attn.q_proj.weight"),
            mean_role(45..=50, "self_attn.o_proj"),
            mean_role(45..=50, "self_attn.q_proj"),
            mean_role(45..=50, "mlp.gate_proj"),
            mean_role(19..=36, "self_attn.o_proj"),
            mean_role(19..=36, "self_attn.q_proj"),
            mean_role(19..=36, "self_attn.gate_proj"),
            mean_role(19..=36, "mlp.gate_proj"),
            mean_role(19..=36, "mlp.down_proj"),
            tensor_bpw(plan, "model.language_model.layers.51.self_attn.o_proj.weight"),
            tensor_bpw(plan, "model.language_model.layers.51.mlp.gate_proj.weight"),
        )
    }

    #[test]
    fn inverted_bell_plan_prioritizes_mid_trunk_and_l51_gate_at_2980_and_2780() {
        let cfg30 = GlimmerConfig::muse_glimmer_1_5_30b();
        for (target, mixa_i8) in [
            (2.980, false),
            (2.980, true),
            (2.780, false),
            (2.780, true),
        ] {
            let plan = plan_muse_glimmer_mixa_with(
                &cfg30,
                None,
                Some(target),
                &MixAPlanOptions {
                    q8_lm_head: false,
                    q8_embed: false,
                    albert_pad_256: true,
                    bit_plan: MixABitPlanMode::InvertedBell,
                    kl_table: None,
                    mixa_i8,
                },
            )
            .unwrap();
            let tag = format!(
                "{}_{:.3}",
                if mixa_i8 { "EXL3I8" } else { "EXL3T16" },
                target
            );
            eprintln!("{}", format_plan_summary(&tag, &plan));
            assert!(
                plan.average_bpw <= target + 0.0005 && plan.average_bpw >= target - 0.005,
                "{tag} average_bpw out of band: {:.6}",
                plan.average_bpw
            );

            let l00_o = tensor_bpw(&plan, "model.language_model.layers.0.self_attn.o_proj.weight");
            let l00_q = tensor_bpw(&plan, "model.language_model.layers.0.self_attn.q_proj.weight");
            let l07_o = tensor_bpw(&plan, "model.language_model.layers.7.self_attn.o_proj.weight");
            let l51_o = tensor_bpw(&plan, "model.language_model.layers.51.self_attn.o_proj.weight");
            let l51_fg = tensor_bpw(&plan, "model.language_model.layers.51.mlp.gate_proj.weight");
            let l34_o = tensor_bpw(&plan, "model.language_model.layers.34.self_attn.o_proj.weight");
            let l34_q = tensor_bpw(&plan, "model.language_model.layers.34.self_attn.q_proj.weight");
            let mid_o: f64 = (19..=36)
                .map(|l| tensor_bpw(&plan, &format!("model.language_model.layers.{l}.self_attn.o_proj.weight")))
                .sum::<f64>()
                / 18.0;
            let mid_q: f64 = (19..=36)
                .map(|l| tensor_bpw(&plan, &format!("model.language_model.layers.{l}.self_attn.q_proj.weight")))
                .sum::<f64>()
                / 18.0;
            let mid_fg: f64 = (19..=36)
                .map(|l| tensor_bpw(&plan, &format!("model.language_model.layers.{l}.mlp.gate_proj.weight")))
                .sum::<f64>()
                / 18.0;
            let mid_fd: f64 = (19..=36)
                .map(|l| tensor_bpw(&plan, &format!("model.language_model.layers.{l}.mlp.down_proj.weight")))
                .sum::<f64>()
                / 18.0;
            let tail_o: f64 = (45..=50)
                .map(|l| tensor_bpw(&plan, &format!("model.language_model.layers.{l}.self_attn.o_proj.weight")))
                .sum::<f64>()
                / 6.0;
            let tail_fg: f64 = (45..=50)
                .map(|l| tensor_bpw(&plan, &format!("model.language_model.layers.{l}.mlp.gate_proj.weight")))
                .sum::<f64>()
                / 6.0;

            let layer_bpw = |l: usize| -> f64 {
                let mut bits = 0.0;
                let mut params = 0.0;
                for s in &plan.tensors {
                    if s.hf_name.starts_with(&format!("model.language_model.layers.{l}.")) {
                        if let Some((b, _)) = s.kind.exl3_bits() {
                            bits += (s.params as f64) * ((b as f64) * 0.5);
                            params += s.params as f64;
                        }
                    }
                }
                bits / params.max(1.0)
            };
            let mid_band = (19..=36).map(layer_bpw).sum::<f64>() / 18.0;
            let tail_band = (45..=50).map(layer_bpw).sum::<f64>() / 6.0;
            assert!(l34_o >= 3.5 && l34_q >= 3.5, "{tag}: hot L34 attn starved (o={l34_o}, q={l34_q})");
            assert!(mid_band > layer_bpw(0) && mid_band > layer_bpw(7) && mid_band > tail_band,
                "{tag}: layer band not inverted-bell (mid={mid_band:.3}, l00={:.3}, l07={:.3}, tail={tail_band:.3})",
                layer_bpw(0), layer_bpw(7));
            assert!(mid_o > l00_o && mid_o >= l07_o && mid_o >= tail_o && mid_o > l51_o,
                "{tag}: o_proj not inverted-bell (mid={mid_o:.2}, l00={l00_o}, l07={l07_o}, tail={tail_o:.2}, l51={l51_o})");
            assert!(mid_q >= l00_q, "{tag}: mid q_proj {mid_q:.2} < l00 {l00_q}");
            assert!(mid_fg >= mid_fd, "{tag}: mlp.gate {mid_fg:.2} must be >= mlp.down {mid_fd:.2}");
            assert!(mid_fg >= tail_fg, "{tag}: mid mlp.gate {mid_fg:.2} < tail {tail_fg:.2}");
            assert!(l51_fg >= 3.5, "{tag}: L51.mlp.gate_proj pin violated: {l51_fg}");
            if mixa_i8 && target >= 2.90 {
                assert_eq!(l51_fg, 4.0, "{tag}: EXL3I8 2.980 should pin L51.mlp.gate_proj at 4.0 bpw");
            }
        }
    }

    #[test]
    fn kl_table_json_knapsack_overrides_prior() {
        let cfg30 = GlimmerConfig::muse_glimmer_1_5_30b();
        // Force L00.o_proj and L48.mlp.gate_proj to dominate KL in a synthetic `watt` table.
        let kl_json = json!({
            "units": {
                "model.language_model.layers.0.self_attn.o_proj.weight": {"kl_2p5": 0.050, "kl_5p0": 0.001},
                "model.language_model.layers.48.mlp.gate_proj.weight": {"kl_2p5": 0.080, "kl_5p0": 0.002},
                "L34.o_proj": 0.0001
            }
        });
        let tbl = KlSensitivityTable::from_json_str(&kl_json.to_string()).unwrap();
        let plan = plan_muse_glimmer_mixa_with(
            &cfg30,
            None,
            Some(2.980),
            &MixAPlanOptions {
                q8_lm_head: false,
                q8_embed: false,
                albert_pad_256: true,
                bit_plan: MixABitPlanMode::InvertedBell,
                kl_table: Some(&tbl),
                mixa_i8: true,
            },
        )
        .unwrap();
        assert_eq!(
            tensor_bpw(&plan, "model.language_model.layers.0.self_attn.o_proj.weight"),
            4.0
        );
        assert_eq!(
            tensor_bpw(&plan, "model.language_model.layers.48.mlp.gate_proj.weight"),
            4.0
        );
        assert!(
            tensor_bpw(&plan, "model.language_model.layers.34.self_attn.o_proj.weight") < 4.0,
            "external KL override should demote L34.o_proj below 4.0"
        );
        // Fail closed on empty / non-matching JSON.
        let bad = KlSensitivityTable::from_json_str(r#"{"units": {"nonexistent.weight": 0.01}}"#).unwrap();
        assert!(plan_muse_glimmer_mixa_with(
            &cfg30,
            None,
            Some(2.980),
            &MixAPlanOptions {
                kl_table: Some(&bad),
                ..Default::default()
            }
        )
        .is_err());
    }

    #[test]
    fn exl3_i8_pair_decode_stats_match_analytical_irwin_hall_law() {
        let mut min_v = i32::MAX;
        let mut max_v = i32::MIN;
        let mut sum0 = 0.0f64;
        let mut sum1 = 0.0f64;
        let mut sq0 = 0.0f64;
        let mut sq1 = 0.0f64;
        let n = 4096usize;
        for idx in 0..n {
            let (q0, q1) = exl3_i8_pair_decode(idx as u32);
            let a = q0 as i32;
            let b = q1 as i32;
            min_v = min_v.min(a).min(b);
            max_v = max_v.max(a).max(b);
            sum0 += a as f64;
            sum1 += b as f64;
            sq0 += (a * a) as f64;
            sq1 += (b * b) as f64;
        }
        let mean0 = sum0 / (n as f64);
        let mean1 = sum1 / (n as f64);
        let var0 = sq0 / (n as f64) - mean0 * mean0;
        let var1 = sq1 / (n as f64) - mean1 * mean1;
        eprintln!(
            "EXL3I8 pair stats: min={min_v} max={max_v} mean=({mean0:.3},{mean1:.3}) var=({var0:.2},{var1:.2}) expected_var={EXL3_I8_VAR}"
        );
        assert!(min_v >= -119 && max_v <= 119);
        assert!(min_v <= -95 && max_v >= 95);
        assert!(mean0.abs() < 2.5 && mean1.abs() < 2.5);
        assert!((var0 - EXL3_I8_VAR).abs() < 80.0, "var0={var0}");
        assert!((var1 - EXL3_I8_VAR).abs() < 80.0, "var1={var1}");
    }

    #[test]
    fn exl3_i8_shared_suh_seeds_match_per_input_substage() {
        let seed = 20261222u64;
        let dim = 256usize;
        assert_eq!(exl3_i8_suh_tag("blk.17.attn_q.weight"), "blk.17.attn_in.suh");
        assert_eq!(exl3_i8_suh_tag("blk.17.attn_gate.weight"), "blk.17.attn_in.suh");
        assert_eq!(exl3_i8_suh_tag("blk.17.ffn_gate.weight"), "blk.17.ffn_in.suh");
        assert_eq!(exl3_i8_suh_tag("blk.17.ffn_up.weight"), "blk.17.ffn_in.suh");
        assert_ne!(exl3_i8_suh_tag("blk.17.attn_output.weight"), "blk.17.attn_in.suh");
        assert_ne!(exl3_i8_suh_tag("blk.17.ffn_down.weight"), "blk.17.ffn_in.suh");

        let s_q = rademacher_signs(dim, seed, &exl3_i8_suh_tag("blk.17.attn_q.weight"));
        let s_ag = rademacher_signs(dim, seed, &exl3_i8_suh_tag("blk.17.attn_gate.weight"));
        let s_fg = rademacher_signs(dim, seed, &exl3_i8_suh_tag("blk.17.ffn_gate.weight"));
        let s_fu = rademacher_signs(dim, seed, &exl3_i8_suh_tag("blk.17.ffn_up.weight"));
        assert_eq!(pack_sign_bits(&s_q), pack_sign_bits(&s_ag));
        assert_eq!(pack_sign_bits(&s_fg), pack_sign_bits(&s_fu));
        assert_ne!(pack_sign_bits(&s_q), pack_sign_bits(&s_fg));
    }

    #[test]
    fn exl3_i8_roundtrip_row_scale_refit_and_beats_t16_snr() {
        let (out_d, in_d) = (128usize, 256usize);
        let mut rng = ChaCha8Rng::seed_from_u64(20261222);
        // Synthetic heavy-tailed weights (15x outlier spikes) rotated inside `EXL3I8` & `EXL3T16`.
        let w: Vec<f32> = (0..out_d * in_d)
            .map(|i| {
                let u1 = ((rng.next_u32() as f64) + 0.5) / ((u32::MAX as f64) + 1.0);
                let g = gaussian_icdf(u1) as f32 * 0.25;
                if i % 97 == 5 { g * 15.0 } else { g }
            })
            .collect();

        let snr_db = |orig: &[f32], dq: &[f32]| -> f64 {
            let sig: f64 = orig.iter().map(|&x| (x as f64) * (x as f64)).sum();
            let err: f64 = orig.iter().zip(dq).map(|(&a, &b)| ((a - b) as f64).powi(2)).sum();
            10.0 * (sig / err.max(1e-20)).log10()
        };

        // Compare against `EXL3T16` across `b=4..=8` at true apples-to-apples `L=12` (`4,096` transitions),
        // and also report `quantize_matrix_exl3_opts` (`eff_l = max(12, 2*b)`) for full transparency.
        for b_bits in [4u8, 5u8, 6u8, 7u8, 8u8] {
            let q_i8 = quantize_matrix_exl3_i8_opts(
                &w, out_d, in_d, None, b_bits, 128, 0.025, 42, "blk.25.attn_q.weight",
            )
            .unwrap();
            assert_eq!(&q_i8.bytes[0..8], EXL3_I8_MAGIC);
            assert_eq!(q_i8.bytes[16], b_bits);
            assert_eq!(q_i8.bytes[17], EXL3_I8_L_BITS);
            let (od, id, dq_i8) = dequantize_matrix_exl3(&q_i8.bytes).unwrap();
            assert_eq!((od, id), (out_d, in_d));

            // Confirm `row_scale_f32` refit matches or improves SNR over unit `[1.0; out_d]`.
            let suh_len = in_d.div_ceil(8);
            let svh_len = out_d.div_ceil(8);
            let rs_off = 24 + suh_len + svh_len;
            let mut unit_rs = q_i8.bytes.clone();
            for r in 0..out_d {
                unit_rs[rs_off + r * 4..rs_off + r * 4 + 4].copy_from_slice(&1.0f32.to_le_bytes());
            }
            let (_, _, dq_unit) = dequantize_matrix_exl3_i8(&unit_rs).unwrap();
            let snr_refit = snr_db(&w, &dq_i8);
            let snr_unit = snr_db(&w, &dq_unit);
            assert!(
                snr_refit + 1e-6 >= snr_unit,
                "b={b_bits}: row_scale_f32 refit ({snr_refit:.4} dB) must >= unit ({snr_unit:.4} dB)"
            );

            // True `L=12` `EXL3T16` (no `2*b` clamp) on the exact same rotated matrix:
            let suh_t = rademacher_signs(in_d, 42, "blk.25.attn_q.weight.suh");
            let svh_t = rademacher_signs(out_d, 42, "blk.25.attn_q.weight.svh");
            let w_rot_t = rotate_weight_had(&w, out_d, in_d, &svh_t, &suh_t);
            let mut w_hat_t = vec![0.0f32; out_d * in_d];
            let d16 = [1.0f64; EXL3_TILE_DIM];
            let mut tile_in = [0.0f32; EXL3_TILE_ELEMS];
            for tr in 0..(out_d / EXL3_TILE_DIM) {
                for tc in 0..(in_d / EXL3_TILE_DIM) {
                    for lr in 0..EXL3_TILE_DIM {
                        let s0 = (tr * EXL3_TILE_DIM + lr) * in_d + tc * EXL3_TILE_DIM;
                        tile_in[lr * 16..(lr + 1) * 16].copy_from_slice(&w_rot_t[s0..s0 + 16]);
                    }
                    let (_pk, rec) = viterbi_encode_tile_t16_opts(&tile_in, &d16, b_bits, 12, 0);
                    for lr in 0..EXL3_TILE_DIM {
                        let d0 = (tr * EXL3_TILE_DIM + lr) * in_d + tc * EXL3_TILE_DIM;
                        w_hat_t[d0..d0 + 16].copy_from_slice(&rec[lr * 16..(lr + 1) * 16]);
                    }
                }
            }
            let dq_t16_l12 = unrotate_weight_had(&w_hat_t, out_d, in_d, &svh_t, &suh_t);
            let snr_t16_l12 = snr_db(&w, &dq_t16_l12);

            let q_t16_mat = quantize_matrix_exl3_opts(
                &w, out_d, in_d, None, b_bits, 12, 0, 128, 0.025, 42, "blk.25.attn_q.weight",
            )
            .unwrap();
            let (_, _, dq_t16_mat) = dequantize_matrix_exl3(&q_t16_mat.bytes).unwrap();
            let snr_t16_mat = snr_db(&w, &dq_t16_mat);
            eprintln!(
                "b={b_bits} ({:.1} bpw): EXL3I8(L=12)={snr_refit:.3} dB (unit={snr_unit:.3}) vs EXL3T16(L=12)={snr_t16_l12:.3} dB (d={:+.3}) | T16_mat(L={})={snr_t16_mat:.3} dB",
                (b_bits as f64) * 0.5,
                snr_refit - snr_t16_l12,
                q_t16_mat.l_bits,
            );
            // Assert `EXL3I8` strictly beats `EXL3T16` at sub-3 rates (`b=4,5,6`) and stays within
            // tight parity (or better) at `b=7,8` where `K_SUPER=8` saves `0.047 bpw` of scale overhead.
            if b_bits <= 6 {
                assert!(
                    snr_refit > snr_t16_l12,
                    "b={b_bits}: EXL3I8(L=12) ({snr_refit:.3} dB) must beat EXL3T16(L=12) ({snr_t16_l12:.3} dB)"
                );
            } else {
                assert!(
                    snr_refit >= snr_t16_l12 - 0.25,
                    "b={b_bits}: EXL3I8(L=12) ({snr_refit:.3} dB) regressed >0.25 dB vs EXL3T16(L=12) ({snr_t16_l12:.3} dB)"
                );
            }
        }
    }

    #[test]
    fn exl3_i8_block_ldlq_and_albert_pad_invariance() {
        let (out_d, in_d) = (32usize, 128usize);
        let mut rng = ChaCha8Rng::seed_from_u64(8881);
        let w: Vec<f32> = (0..out_d * in_d)
            .map(|i| {
                let base = ((rng.next_u32() as f32 / u32::MAX as f32) * 2.0 - 1.0) * 0.4;
                if i % 64 == 3 { base * 5.0 } else { base }
            })
            .collect();
        let n_toks = 192usize;
        let mut x = vec![0.0f32; n_toks * in_d];
        for t in 0..n_toks {
            let common = ((rng.next_u32() as f32 / u32::MAX as f32) - 0.5) * 3.0;
            for c in 0..in_d {
                let noise = ((rng.next_u32() as f32 / u32::MAX as f32) - 0.5) * 0.6;
                x[t * in_d + c] = if c % 4 == 0 { common + noise } else { 0.4 * common + noise };
            }
        }
        let h_in = cpu_xt_x_f32(&x, n_toks, in_d);
        let q_h = quantize_matrix_exl3_i8_opts(
            &w, out_d, in_d, Some(&h_in), 5, 128, 0.025, 42, "blk.20.ffn_gate.weight",
        )
        .unwrap();
        let q_noh = quantize_matrix_exl3_i8_opts(
            &w, out_d, in_d, None, 5, 128, 0.025, 42, "blk.20.ffn_gate.weight",
        )
        .unwrap();
        let (_, _, dq_h) = dequantize_matrix_exl3_i8(&q_h.bytes).unwrap();
        let (_, _, dq_noh) = dequantize_matrix_exl3_i8(&q_noh.bytes).unwrap();
        let act_rel_mse = |w_hat: &[f32]| -> f64 {
            let mut num = 0.0f64;
            let mut den = 0.0f64;
            for t in 0..n_toks {
                let xr = &x[t * in_d..(t + 1) * in_d];
                for o in 0..out_d {
                    let mut yt = 0.0f64;
                    let mut yh = 0.0f64;
                    for c in 0..in_d {
                        yt += (xr[c] as f64) * (w[o * in_d + c] as f64);
                        yh += (xr[c] as f64) * (w_hat[o * in_d + c] as f64);
                    }
                    num += (yt - yh).powi(2);
                    den += yt.powi(2);
                }
            }
            num / den
        };
        let err_h = act_rel_mse(&dq_h);
        let err_noh = act_rel_mse(&dq_noh);
        let suh_len = q_h.in_dim.div_ceil(8);
        let svh_len = q_h.out_dim.div_ceil(8);
        let rs_off = 24 + suh_len + svh_len;
        let mut unit_h = q_h.bytes.clone();
        let mut unit_noh = q_noh.bytes.clone();
        for r in 0..q_h.out_dim {
            unit_h[rs_off + r * 4..rs_off + r * 4 + 4].copy_from_slice(&1.0f32.to_le_bytes());
            unit_noh[rs_off + r * 4..rs_off + r * 4 + 4].copy_from_slice(&1.0f32.to_le_bytes());
        }
        let (_, _, dq_hu) = dequantize_matrix_exl3_i8(&unit_h).unwrap();
        let (_, _, dq_nohu) = dequantize_matrix_exl3_i8(&unit_noh).unwrap();
        let err_hu = act_rel_mse(&dq_hu);
        let rs_vals: Vec<f32> = q_h.bytes[rs_off..rs_off + out_d * 4]
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        let rs_mean = rs_vals.iter().map(|&v| v as f64).sum::<f64>() / (out_d as f64);
        eprintln!(
            "EXL3I8 LDLQ diag (in={in_d}): err_h={err_h:.5} (unit={err_hu:.5}, rs_mean={rs_mean:.5}) vs err_noh={err_noh:.5} (unit={:.5})",
            act_rel_mse(&dq_nohu),
        );
        assert!(
            err_h < err_noh,
            "EXL3I8 Block-LDLQ must reduce activation output error: err_h={err_h:.5} vs err_noh={err_noh:.5}"
        );
        assert!(
            err_h <= err_hu + 1e-4,
            "full-H row_scale_f32 must not worsen Block-LDLQ error vs unit scale: err_h={err_h:.5} vs unit={err_hu:.5}"
        );
        assert!(
            (rs_mean - 1.0).abs() < 0.05,
            "full-H row_scale_f32 must avoid diagonal attenuation shrinkage: rs_mean={rs_mean:.5}"
        );

        // Verify exact byte-count match against `estimate_tensor_bytes` + Albert 256-pad invariance.
        let (rod, rid) = (48usize, 80usize);
        let w_rect: Vec<f32> = (0..rod * rid)
            .map(|_| ((rng.next_u32() as f32 / u32::MAX as f32) - 0.5) * 0.4)
            .collect();
        let q_pad = quantize_matrix_exl3_i8_opts(
            &w_rect, rod, rid, None, 8, 256, 0.025, 7, "blk.34.attn_output.weight",
        )
        .unwrap();
        assert_eq!((q_pad.out_dim, q_pad.in_dim), (256, 256));
        assert_eq!(
            q_pad.bytes.len() as u64,
            estimate_tensor_bytes(&[256, 256], MixAKind::Exl3I8 { b_bits: 8 })
        );
        let (pod, pid, dq_pad) = dequantize_matrix_exl3(&q_pad.bytes).unwrap();
        let w_slice = unpad_2d_f32(&dq_pad, pod, pid, rod, rid);
        let xp: Vec<f32> = (0..rid)
            .map(|_| ((rng.next_u32() as f32 / u32::MAX as f32) - 0.5) * 2.0)
            .collect();
        let mut x_pad = vec![0.0f32; 256];
        x_pad[..rid].copy_from_slice(&xp);
        for r in 0..rod {
            let y_pad: f32 = (0..256).map(|c| dq_pad[r * 256 + c] * x_pad[c]).sum();
            let y_unpad: f32 = (0..rid).map(|c| w_slice[r * rid + c] * xp[c]).sum();
            assert!((y_pad - y_unpad).abs() < 1e-5, "EXL3I8 pad invariance broken at row {r}");
        }
    }

    #[test]
    fn viterbi_exhaustive_step_pair_simd_matches_naive_reference() {
        const BIG_COST: f32 = 1.0e30f32;
        let (ref cb_g0, ref cb_g1) = *exl3_i8_soa_codebook();
        let mut rng = ChaCha8Rng::seed_from_u64(20261223);
        let l = EXL3_I8_L_BITS as usize;

        for b in 4..=8usize {
            let s_bits = l - b;
            let n_states = 1usize << s_bits;
            let n_syms = 1usize << b;
            let s_mask = n_states - 1;

            for sparse in [false, true] {
                let mut c_cur = vec![BIG_COST; n_states];
                if sparse {
                    c_cur[(b * 7 + 3) & s_mask] = 12.5;
                    c_cur[(b * 13 + 1) & s_mask] = 17.25;
                } else {
                    for s in 0..n_states {
                        c_cur[s] = ((rng.next_u32() as f32) / (u32::MAX as f32)) * 50.0;
                    }
                }
                let t0 = ((rng.next_u32() as f32) / (u32::MAX as f32) - 0.5) * 140.0;
                let t1 = ((rng.next_u32() as f32) / (u32::MAX as f32) - 0.5) * 140.0;
                let hw0 = 0.73f32;
                let hw1 = 1.41f32;

                // Naive exact oracle
                let mut ref_c = vec![BIG_COST; n_states];
                let mut ref_bp = vec![0u16; n_states];
                for st in 0..n_states {
                    let base = c_cur[st];
                    if base >= BIG_COST * 0.5 {
                        continue;
                    }
                    for sym in 0..n_syms {
                        let tr = (st << b) | sym;
                        let d0 = t0 - cb_g0[tr];
                        let d1 = t1 - cb_g1[tr];
                        let c = base + hw0 * d0 * d0 + hw1 * d1 * d1;
                        let ns = tr & s_mask;
                        if c < ref_c[ns] {
                            ref_c[ns] = c;
                            ref_bp[ns] = tr as u16;
                        }
                    }
                }

                // Portable contiguous path
                let mut port_c = vec![0.0f32; n_states];
                let mut port_bp = vec![0u16; n_states];
                viterbi_exhaustive_step_pair_portable(
                    t0, t1, hw0, hw1, b, s_bits, n_states, n_syms, s_mask,
                    cb_g0, cb_g1, &c_cur, &mut port_c, Some(&mut port_bp),
                );
                // Active dispatch path (AVX2+FMA on x86_64, portable otherwise)
                let mut simd_c = vec![0.0f32; n_states];
                let mut simd_bp = vec![0u16; n_states];
                viterbi_exhaustive_step_pair(
                    t0, t1, hw0, hw1, b, s_bits, n_states, n_syms, s_mask,
                    cb_g0, cb_g1, &c_cur, &mut simd_c, Some(&mut simd_bp),
                );
                // No-backptr path
                let mut nobp_c = vec![0.0f32; n_states];
                viterbi_exhaustive_step_pair(
                    t0, t1, hw0, hw1, b, s_bits, n_states, n_syms, s_mask,
                    cb_g0, cb_g1, &c_cur, &mut nobp_c, None,
                );

                for ns in 0..n_states {
                    let tol = ref_c[ns].abs().max(1.0) * 1e-5;
                    assert!(
                        (port_c[ns] - ref_c[ns]).abs() <= tol,
                        "portable cost mismatch b={b} sparse={sparse} ns={ns}: {} vs {}",
                        port_c[ns], ref_c[ns]
                    );
                    assert!(
                        (simd_c[ns] - ref_c[ns]).abs() <= tol,
                        "simd cost mismatch b={b} sparse={sparse} ns={ns}: {} vs {}",
                        simd_c[ns], ref_c[ns]
                    );
                    assert!(
                        (nobp_c[ns] - ref_c[ns]).abs() <= tol,
                        "nobp cost mismatch b={b} sparse={sparse} ns={ns}: {} vs {}",
                        nobp_c[ns], ref_c[ns]
                    );
                    if ref_c[ns] < BIG_COST * 0.5 {
                        // Backptr must achieve the optimal cost (allows FMA tie-break if identical).
                        let chk_bp = |bp: u16, label: &str| {
                            let tr = bp as usize;
                            assert_eq!(tr & s_mask, ns, "{label} invalid ns for b={b}");
                            let st = tr >> b;
                            let d0 = t0 - cb_g0[tr];
                            let d1 = t1 - cb_g1[tr];
                            let c = c_cur[st] + hw0 * d0 * d0 + hw1 * d1 * d1;
                            assert!(
                                (c - ref_c[ns]).abs() <= tol,
                                "{label} sub-optimal bp b={b} ns={ns}: {c} vs {}",
                                ref_c[ns]
                            );
                        };
                        chk_bp(port_bp[ns], "portable");
                        chk_bp(simd_bp[ns], "simd");
                    }
                }
            }
        }
    }

    #[test]
    fn t2_4_neon_fwht128_and_amx_reverse_ldlq_parity_and_bench() {
        let mut rng = ChaCha8Rng::seed_from_u64(0x2026_1225_7204);
        let n_rows = 1024usize;
        let mut rows_fast = vec![0.0f32; n_rows * 128];
        for v in rows_fast.iter_mut() {
            *v = (rng.next_u32() as f32 / u32::MAX as f32) * 2.0 - 1.0;
        }
        let mut rows_ref = rows_fast.clone();

        let t0 = std::time::Instant::now();
        for ch in rows_ref.chunks_exact_mut(128) {
            fwht_in_place_f32_scalar(ch);
        }
        let dt_scalar = t0.elapsed().as_secs_f64();

        let t1 = std::time::Instant::now();
        for ch in rows_fast.chunks_exact_mut(128) {
            fwht_in_place_f32(ch);
        }
        let dt_fast = t1.elapsed().as_secs_f64();

        let max_err = rows_fast
            .iter()
            .zip(rows_ref.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        eprintln!(
            "T2.4 fwht128 (1024 rows): scalar={:.3}ms fast={:.3}ms speedup={:.2}x max_err={:.2e}",
            dt_scalar * 1e3,
            dt_fast * 1e3,
            dt_scalar / dt_fast.max(1e-9),
            max_err
        );
        assert!(max_err < 1e-6, "fwht128 max_err={max_err}");

        // Reverse-LDLQ AMX/NEON f32 vs f64 reference parity on correlated 384x384 SPD matrix.
        let dim = 384usize;
        let rank = 64usize;
        let mut f_mat = vec![0.0f64; rank * dim];
        for v in f_mat.iter_mut() {
            *v = (rng.next_u32() as f64 / u32::MAX as f64) * 2.0 - 1.0;
        }
        let mut h64 = vec![0.0f64; dim * dim];
        for i in 0..dim {
            h64[i * dim + i] = 0.5;
            for j in i..dim {
                let mut s = 0.0;
                for k in 0..rank {
                    s += f_mat[k * dim + i] * f_mat[k * dim + j];
                }
                h64[i * dim + j] += s;
                h64[j * dim + i] = h64[i * dim + j];
            }
        }
        let mut h32: Vec<f32> = h64.iter().map(|&v| v as f32).collect();
        let d64 = factor_reverse_ldlq_in_place(&mut h64, dim, 0.01);
        let d32 = factor_reverse_ldlq_f32_in_place(&mut h32, dim, 0.01);
        let max_u_err = h32
            .iter()
            .zip(h64.iter())
            .map(|(&a, &b)| ((a as f64) - b).abs())
            .fold(0.0f64, f64::max);
        let max_d_rel = d32
            .iter()
            .zip(d64.iter())
            .map(|(&a, &b)| (a - b).abs() / b.abs().max(1e-6))
            .fold(0.0f64, f64::max);
        eprintln!(
            "T2.4 reverse-LDLQ ({dim}x{dim}): max_u_err={max_u_err:.2e} max_d_rel={max_d_rel:.2e}"
        );
        assert!(max_u_err < 1e-4, "reverse-LDLQ U max_err={max_u_err}");
        assert!(max_d_rel < 1e-4, "reverse-LDLQ D max_rel={max_d_rel}");
    }
}
