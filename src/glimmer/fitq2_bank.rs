// SPDX-License-Identifier: Apache-2.0
//! Pure-Rust multi-rate `"FTQ2"` bank cutter, streaming blended-trunk KLD/Top-1/PPL witness,
//! and canonical GGUF v3 packer for Muse Glimmer 1.5 (`muse_glimmer`).
//!
//! Zero PyTorch. Reuses:
//! - `<15 KiB` on-chip SRAM `MetalFitq2Encoder` (`t2`, `t2p5`, `t3`, `t3p5`) + full-H Block-LDLQ
//!   + closed-form FP32 Hessian row-scale refit (`crate::nemochonk::fitq2_metal`).
//! - Precomputed two-sided `phi_e` activation Hessians (`hessians-phi-e/layer_XX.hessian.safetensors`).
//! - Exact Muse Glimmer 1.5 `3:1` SWA/NoPE streaming forward & softcapped full-vocab logits
//!   (`crate::glimmer::body`).
//! - Canonical `"FTQ2"` + Blended `Q8_0`/`Q6_K` GGUF v3 wire format 1-to-1 with Annul's
//!   `muse_glimmer_engine.hpp` (`load_mixa_gguf_aql`, all 4 silicons).

use std::collections::{BTreeMap, BTreeSet};
use std::fs::File;
use std::io::{BufRead, BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};

use anyhow::{bail, Context, Result};
use clap::Args;
use half::bf16;
use memmap2::Mmap;
use safetensors::SafeTensors;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::glimmer::body::{
    forward_embed_norm, forward_layer_inner, head_chunk_logits_on, par_for, rms_norm_forward,
    softmax_logsumexp_row, Bf16Mat, GlimmerBackend, GlimmerLayer,
};
use crate::glimmer::config::GlimmerConfig;
use crate::glimmer::exl3::{align_up_pad, dequant_q6_k, fwht_in_place_f32, quant_q6_k, ALBERT_PAD_BLK};
use crate::glimmer::fitq2::{
    dequantize_matrix_fitq2, Fitq2Code, Fitq2Header, FITQ2_HEADER_BYTES,
};
use crate::glimmer::load::ShardedSafetensors;
use crate::glimmer::sit::GlimmerSitRow;
use crate::lora::gguf::{
    self, dequant_q8_0, quant_q4_0, quant_q8_0, Value as GgufVal, ALIGNMENT, TYPE_F32, TYPE_I8,
    TYPE_Q4_0, TYPE_Q6_K, TYPE_Q8_0,
};
use rand_chacha::rand_core::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use sha2::{Digest, Sha256};

#[cfg(target_os = "macos")]
use crate::glimmer::metal_mm::GlimmerMetal;
#[cfg(target_os = "macos")]
use crate::nemochonk::fitq2_metal::{
    make_suh_signs, quantize_matrix_fitq2_with_prepped_ldlq,
    quantize_paired_matrices_fitq2_with_prepped_ldlq, CachedLdlqPlanF32, MetalFitq2Encoder,
    PreppedDenseMatrixF32,
};
#[cfg(target_os = "macos")]
use crate::nemochonk::metal_ops::NemoMetalOps;

/// Canonical 6 trunk projection names in a Muse Glimmer 1.5 layer.
pub const MUSE_TRUNK_PROJS: [&str; 6] = [
    "q_proj",
    "attn_gate_proj",
    "o_proj",
    "mlp_gate_proj",
    "up_proj",
    "down_proj",
];

fn proj_meta(
    proj: &str,
    cfg: &GlimmerConfig,
) -> Result<(&'static str, &'static str, &'static str, u64, usize, usize)> {
    let h = cfg.hidden_size;
    let inter = cfg.intermediate_size;
    let qd = cfg.q_dim();
    // (hf_suffix, gguf_suffix, hessian_key, suh_seed_offset, rows, cols)
    // Shared suh seeds for (q_proj, attn_gate_proj) and (mlp_gate_proj, up_proj) unlock
    // Annul's `dedup_pair_suh` fused `fitq2_pair` kernels!
    match proj {
        "q_proj" => Ok(("self_attn.q_proj.weight", "attn_q.weight", "attn_in", 1, qd, h)),
        "attn_gate_proj" => Ok((
            "self_attn.gate_proj.weight",
            "attn_gate.weight",
            "attn_in",
            1,
            qd,
            h,
        )),
        "o_proj" => Ok(("self_attn.o_proj.weight", "attn_output.weight", "o_in", 2, h, qd)),
        "mlp_gate_proj" => Ok(("mlp.gate_proj.weight", "ffn_gate.weight", "ffn_in", 3, inter, h)),
        "up_proj" => Ok(("mlp.up_proj.weight", "ffn_up.weight", "ffn_in", 3, inter, h)),
        "down_proj" => Ok(("mlp.down_proj.weight", "ffn_down.weight", "down_in", 4, h, inter)),
        other => bail!("unknown Muse trunk projection {other:?}"),
    }
}

/// Parse comma/range index list like `"0-51"` or `"0,3,24-39,51"`.
pub fn parse_layer_spec(spec: &str, max_layers: usize) -> Result<Vec<usize>> {
    let mut set = BTreeSet::new();
    for tok in spec.split(',').map(|s| s.trim()).filter(|s| !s.is_empty()) {
        if let Some((a, b)) = tok.split_once('-') {
            let lo: usize = a.parse().with_context(|| format!("bad range start {a:?}"))?;
            let hi: usize = b.parse().with_context(|| format!("bad range end {b:?}"))?;
            if lo > hi || hi >= max_layers {
                bail!("layer range {lo}-{hi} out of bounds 0..{}", max_layers.saturating_sub(1));
            }
            for x in lo..=hi {
                set.insert(x);
            }
        } else {
            let x: usize = tok.parse().with_context(|| format!("bad layer index {tok:?}"))?;
            if x >= max_layers {
                bail!("layer index {x} >= num_hidden_layers ({max_layers})");
            }
            set.insert(x);
        }
    }
    if set.is_empty() {
        bail!("empty layer spec {spec:?}");
    }
    Ok(set.into_iter().collect())
}

/// Format choice for any single Muse Glimmer 1.5 matrix in a blended-trunk / squiggly plan.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MuseMatFormat {
    Bf16,
    Q8_0,
    Q6K,
    Q4_0,
    Fitq2(Fitq2Code),
}

impl MuseMatFormat {
    pub fn from_name(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "bf16" | "stock" => Ok(Self::Bf16),
            "q8_0" | "q8" => Ok(Self::Q8_0),
            "q6_k" | "q6k" => Ok(Self::Q6K),
            "q4_0" | "q4" => Ok(Self::Q4_0),
            "t1p5" => Ok(Self::Fitq2(Fitq2Code::T1p5)),
            "t2" => Ok(Self::Fitq2(Fitq2Code::T2)),
            "t2p5" => Ok(Self::Fitq2(Fitq2Code::T2p5)),
            "t3" => Ok(Self::Fitq2(Fitq2Code::T3)),
            "t3p5" => Ok(Self::Fitq2(Fitq2Code::T3p5)),
            other => bail!(
                "unsupported Muse matrix format {other:?} (supported: bf16, q8_0, q6_k, q4_0, t1p5, t2, t2p5, t3, t3p5)"
            ),
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Bf16 => "BF16",
            Self::Q8_0 => "Q8_0",
            Self::Q6K => "Q6_K",
            Self::Q4_0 => "Q4_0",
            Self::Fitq2(Fitq2Code::T1p5) => "FITQ2_T1P5",
            Self::Fitq2(Fitq2Code::T2) => "FITQ2_T2",
            Self::Fitq2(Fitq2Code::T2p5) => "FITQ2_T2P5",
            Self::Fitq2(Fitq2Code::T3) => "FITQ2_T3",
            Self::Fitq2(Fitq2Code::T3p5) => "FITQ2_T3P5",
        }
    }

    /// Exact stored payload bytes for a `[rows, cols]` matrix (with 256-Albert-Pad when `pad_256`).
    pub fn payload_bytes(self, rows: usize, cols: usize, pad_256: bool) -> usize {
        let pr = if pad_256 { align_up_pad(rows, ALBERT_PAD_BLK) } else { rows };
        let pc = if pad_256 { align_up_pad(cols, ALBERT_PAD_BLK) } else { cols };
        match self {
            Self::Bf16 => pr * pc * 2,
            Self::Q8_0 => pr * (pc / 32) * 34,
            Self::Q6K => pr * (pc / 256) * 210,
            Self::Q4_0 => pr * (pc / 32) * 18,
            Self::Fitq2(code) => {
                let tr = pr / 16;
                let tc = pc / 16;
                let tiles = tr * tc * (code.tile_words() as usize) * 4;
                let scales = pr * 4;
                let suh = pc / 8;
                FITQ2_HEADER_BYTES + tiles + scales + suh
            }
        }
    }
}

/// Declarative JSON plan for ANY blended-trunk & squiggly Muse Glimmer 1.5 quantization recipe.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MuseFitq2Plan {
    pub name: String,
    #[serde(default = "default_bf16_str")]
    pub embed_tokens: String,
    #[serde(default = "default_bf16_str")]
    pub lm_head: String,
    #[serde(default = "default_bf16_str")]
    pub kv_default: String,
    #[serde(default)]
    pub kv_overrides: BTreeMap<usize, String>,
    /// Fallback format for trunk projections not listed in `layers` (default `"bf16"` for fast zero-cut probes).
    #[serde(default = "default_bf16_str")]
    pub default_trunk: String,
    /// Per-layer overrides: `layers[layer_idx][proj_name] = "bf16" | "q8_0" | "q6_k" | "t2" | "t2p5" | "t3" | "t3p5"`.
    #[serde(default)]
    pub layers: BTreeMap<usize, BTreeMap<String, String>>,
}

fn default_bf16_str() -> String {
    "bf16".to_string()
}

impl MuseFitq2Plan {
    pub fn embed_fmt(&self) -> Result<MuseMatFormat> {
        MuseMatFormat::from_name(&self.embed_tokens)
    }
    pub fn lm_head_fmt(&self) -> Result<MuseMatFormat> {
        MuseMatFormat::from_name(&self.lm_head)
    }
    pub fn kv_fmt(&self, layer: usize) -> Result<MuseMatFormat> {
        let s = self
            .kv_overrides
            .get(&layer)
            .map(String::as_str)
            .unwrap_or(&self.kv_default);
        MuseMatFormat::from_name(s)
    }
    pub fn trunk_fmt(&self, layer: usize, proj: &str) -> Result<MuseMatFormat> {
        let s = self
            .layers
            .get(&layer)
            .and_then(|m| m.get(proj))
            .map(String::as_str)
            .unwrap_or(&self.default_trunk);
        MuseMatFormat::from_name(s)
    }

    /// Compute exact projected GGUF payload size (bytes, GiB, total bpw, and counts by format).
    pub fn projected_budget(&self, cfg: &GlimmerConfig) -> Result<(u64, f64, f64, BTreeMap<String, usize>)> {
        let h = cfg.hidden_size;
        let v = cfg.vocab_size;
        let kvd = cfg.kv_dim();
        let mut counts: BTreeMap<String, usize> = BTreeMap::new();
        let mut total_bytes: u64 = 0;
        let mut total_params: u64 = 0;

        let n_norms = 1 + 4 * cfg.num_hidden_layers;
        total_bytes += (n_norms * h * 4) as u64;
        total_params += (n_norms * h) as u64;
        counts.insert("F32".into(), n_norms);

        let mut add = |fmt: MuseMatFormat, rows: usize, cols: usize, pad: bool| {
            total_bytes += fmt.payload_bytes(rows, cols, pad) as u64;
            total_params += (rows * cols) as u64;
            *counts.entry(fmt.label().to_string()).or_insert(0) += 1;
        };

        add(self.embed_fmt()?, v, h, true);
        add(self.lm_head_fmt()?, v, h, true);

        for l in 0..cfg.num_hidden_layers {
            let kvf = self.kv_fmt(l)?;
            add(kvf, kvd, h, true);
            add(kvf, kvd, h, true);
            for proj in MUSE_TRUNK_PROJS {
                let (_, _, _, _, r, c) = proj_meta(proj, cfg)?;
                let pf = self.trunk_fmt(l, proj)?;
                add(pf, r, c, true);
            }
        }
        let gib = (total_bytes as f64) / (1024.0 * 1024.0 * 1024.0);
        let bpw = ((total_bytes as f64) * 8.0) / (total_params.max(1) as f64);
        Ok((total_bytes, gib, bpw, counts))
    }
}

#[cfg(target_os = "macos")]
fn read_layer_hessian_f32(hess_dir: &Path, layer: usize, key: &str, dim: usize) -> Result<Vec<f32>> {
    let path = hess_dir.join(format!("layer_{layer:02}.hessian.safetensors"));
    let f = File::open(&path).with_context(|| format!("open Hessian {}", path.display()))?;
    let mmap = unsafe { Mmap::map(&f) }?;
    let st = SafeTensors::deserialize(&mmap)?;
    let tv = st
        .tensor(key)
        .with_context(|| format!("missing tensor {key} in {}", path.display()))?;
    let data = tv.data();
    let expect = dim * dim;
    match tv.dtype() {
        safetensors::Dtype::F32 => {
            if data.len() != expect * 4 {
                bail!("{}:{key} f32 len {} != {}", path.display(), data.len(), expect * 4);
            }
            Ok(data
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect())
        }
        safetensors::Dtype::F64 => {
            if data.len() != expect * 8 {
                bail!("{}:{key} f64 len {} != {}", path.display(), data.len(), expect * 8);
            }
            Ok(data
                .chunks_exact(8)
                .map(|c| f64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]) as f32)
                .collect())
        }
        other => bail!("{}:{key} unsupported Hessian dtype {other:?}", path.display()),
    }
}

fn ffn_perm_path(bank_dir: &Path, layer: usize) -> PathBuf {
    bank_dir.join(format!("L{layer:02}_ffn_perm.json"))
}

fn load_optional_ffn_perm(bank_dir: Option<&Path>, layer: Option<usize>) -> Result<Option<Vec<usize>>> {
    let (Some(dir), Some(l)) = (bank_dir, layer) else {
        return Ok(None);
    };
    let p = ffn_perm_path(dir, l);
    if !p.is_file() {
        return Ok(None);
    }
    let perm: Vec<usize> = serde_json::from_str(&std::fs::read_to_string(&p)?)?;
    Ok(Some(perm))
}

fn permute_rows_f32(w: &[f32], rows: usize, cols: usize, perm: &[usize]) -> Vec<f32> {
    assert_eq!(perm.len(), rows);
    let mut out = vec![0.0f32; rows * cols];
    for (nj, &oj) in perm.iter().enumerate() {
        out[nj * cols..(nj + 1) * cols].copy_from_slice(&w[oj * cols..(oj + 1) * cols]);
    }
    out
}

fn permute_cols_f32(w: &[f32], rows: usize, cols: usize, perm: &[usize]) -> Vec<f32> {
    assert_eq!(perm.len(), cols);
    let mut out = vec![0.0f32; rows * cols];
    let ptr = out.as_mut_ptr() as usize;
    par_for(rows, |r| {
        let src = &w[r * cols..(r + 1) * cols];
        let dst = unsafe { std::slice::from_raw_parts_mut((ptr as *mut f32).add(r * cols), cols) };
        for (nj, &oj) in perm.iter().enumerate() {
            dst[nj] = src[oj];
        }
    });
    out
}

#[cfg(target_os = "macos")]
fn permute_sym_mat_f32(h: &[f32], dim: usize, perm: &[usize]) -> Vec<f32> {
    assert_eq!(perm.len(), dim);
    let mut out = vec![0.0f32; dim * dim];
    let ptr = out.as_mut_ptr() as usize;
    par_for(dim, |ni| {
        let oi = perm[ni];
        let src = &h[oi * dim..(oi + 1) * dim];
        let dst = unsafe { std::slice::from_raw_parts_mut((ptr as *mut f32).add(ni * dim), dim) };
        for (nj, &oj) in perm.iter().enumerate() {
            dst[nj] = src[oj];
        }
    });
    out
}

fn permute_sym_mat_f64(h: &[f64], dim: usize, perm: &[usize]) -> Vec<f64> {
    assert_eq!(perm.len(), dim);
    let mut out = vec![0.0f64; dim * dim];
    let ptr = out.as_mut_ptr() as usize;
    par_for(dim, |ni| {
        let oi = perm[ni];
        let src = &h[oi * dim..(oi + 1) * dim];
        let dst = unsafe { std::slice::from_raw_parts_mut((ptr as *mut f64).add(ni * dim), dim) };
        for (nj, &oj) in perm.iter().enumerate() {
            dst[nj] = src[oj];
        }
    });
    out
}

/// T1.6: Strided mmap diagonal reader — reads ONLY the `dim` diagonal floats (`~156 KiB`)
/// directly from `layer_XX.hessian.safetensors` without allocating the full `dim x dim` (`3.19 GiB`) matrix!
#[cfg(target_os = "macos")]
fn read_layer_hessian_diag_f64(
    hess_dir: &Path,
    layer: usize,
    key: &str,
    dim: usize,
) -> Result<Vec<f64>> {
    let path = hess_dir.join(format!("layer_{layer:02}.hessian.safetensors"));
    let f = File::open(&path).with_context(|| format!("open Hessian {}", path.display()))?;
    let mmap = unsafe { Mmap::map(&f) }?;
    let st = SafeTensors::deserialize(&mmap)?;
    let tv = st
        .tensor(key)
        .with_context(|| format!("missing tensor {key} in {}", path.display()))?;
    let data = tv.data();
    let expect = dim * dim;
    let mut diag = Vec::with_capacity(dim);
    match tv.dtype() {
        safetensors::Dtype::F32 => {
            if data.len() != expect * 4 {
                bail!("{}:{key} f32 len {} != {}", path.display(), data.len(), expect * 4);
            }
            for i in 0..dim {
                let off = (i * dim + i) * 4;
                let v = f32::from_le_bytes([data[off], data[off + 1], data[off + 2], data[off + 3]]) as f64;
                diag.push(v.max(1e-12));
            }
        }
        safetensors::Dtype::F64 => {
            if data.len() != expect * 8 {
                bail!("{}:{key} f64 len {} != {}", path.display(), data.len(), expect * 8);
            }
            for i in 0..dim {
                let off = (i * dim + i) * 8;
                let v = f64::from_le_bytes([
                    data[off],
                    data[off + 1],
                    data[off + 2],
                    data[off + 3],
                    data[off + 4],
                    data[off + 5],
                    data[off + 6],
                    data[off + 7],
                ]);
                diag.push(v.max(1e-12));
            }
        }
        other => bail!("{}:{key} unsupported Hessian dtype {other:?}", path.display()),
    }
    Ok(diag)
}

fn read_layer_hessian_f64(hess_dir: &Path, layer: usize, key: &str, dim: usize) -> Result<Vec<f64>> {
    let path = hess_dir.join(format!("layer_{layer:02}.hessian.safetensors"));
    let f = File::open(&path).with_context(|| format!("open Hessian {}", path.display()))?;
    let mmap = unsafe { Mmap::map(&f) }?;
    let st = SafeTensors::deserialize(&mmap)?;
    let tv = st
        .tensor(key)
        .with_context(|| format!("missing tensor {key} in {}", path.display()))?;
    let data = tv.data();
    let expect = dim * dim;
    match tv.dtype() {
        safetensors::Dtype::F32 => {
            if data.len() != expect * 4 {
                bail!("{}:{key} f32 len {} != {}", path.display(), data.len(), expect * 4);
            }
            Ok(data
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]) as f64)
                .collect())
        }
        safetensors::Dtype::F64 => {
            if data.len() != expect * 8 {
                bail!("{}:{key} f64 len {} != {}", path.display(), data.len(), expect * 8);
            }
            Ok(data
                .chunks_exact(8)
                .map(|c| f64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]))
                .collect())
        }
        other => bail!("{}:{key} unsupported Hessian dtype {other:?}", path.display()),
    }
}

/// Quantize `[rows, cols]` FP32 weights to standard `Q8_0` (`34 B / 32` weights), optionally applying exact
/// closed-form Hessian row-scale refit `alpha[r] = <w_r, q_r>_H / <q_r, q_r>_H` folded into `d_f16`.
fn quantize_q8_0_with_optional_hessian(
    w_f32: &[f32],
    rows: usize,
    cols: usize,
    h_f64: Option<&[f64]>,
    damp: f64,
) -> Result<(Vec<u8>, Vec<f32>)> {
    let mut raw = quant_q8_0(w_f32).map_err(|e| anyhow::anyhow!("quant_q8_0: {e}"))?;
    let Some(h) = h_f64 else {
        let dq = dequant_q8_0(&raw, rows * cols).map_err(|e| anyhow::anyhow!("dequant_q8_0: {e}"))?;
        return Ok((raw, dq));
    };
    assert_eq!(h.len(), cols * cols);
    // Damped H_p = H + damp * mean(diag(H)) * I
    let mdiag: f64 = (0..cols).map(|i| h[i * cols + i]).sum::<f64>() / (cols.max(1) as f64);
    let ridge = damp * mdiag.max(1e-12);
    let mut hp = vec![0.0f32; cols * cols];
    for i in 0..cols {
        for j in 0..cols {
            let mut v = h[i * cols + j];
            if i == j {
                v += ridge;
            }
            hp[i * cols + j] = v as f32;
        }
    }
    let q0 = dequant_q8_0(&raw, rows * cols).map_err(|e| anyhow::anyhow!("dequant_q8_0: {e}"))?;
    let nb_row = cols / 32;
    let mut alphas = vec![1.0f32; rows];
    #[cfg(target_os = "macos")]
    let used_metal = if rows * cols >= 1_000_000 {
        if let Ok(mut ops) = NemoMetalOps::new() {
            ops.load_rhs_f32(&hp)?;
            let chunk = 4096usize;
            let mut r0 = 0usize;
            while r0 < rows {
                let r1 = (r0 + chunk).min(rows);
                let rlen = r1 - r0;
                let w_ch = &w_f32[r0 * cols..r1 * cols];
                let q_ch = &q0[r0 * cols..r1 * cols];
                let hw_ch = ops.mm_f32_t_cached_rhs(w_ch, rlen, cols, cols)?;
                let hq_ch = ops.mm_f32_t_cached_rhs(q_ch, rlen, cols, cols)?;
                for ri in 0..rlen {
                    let qr = &q_ch[ri * cols..(ri + 1) * cols];
                    let hwr = &hw_ch[ri * cols..(ri + 1) * cols];
                    let hqr = &hq_ch[ri * cols..(ri + 1) * cols];
                    let mut num = 0.0f64;
                    let mut den = 0.0f64;
                    for i in 0..cols {
                        let qi = qr[i] as f64;
                        num += qi * (hwr[i] as f64);
                        den += qi * (hqr[i] as f64);
                    }
                    alphas[r0 + ri] = if den > 1e-30 && num.is_finite() {
                        (num / den).clamp(0.5, 1.5) as f32
                    } else {
                        1.0f32
                    };
                }
                r0 = r1;
            }
            true
        } else {
            false
        }
    } else {
        false
    };
    #[cfg(not(target_os = "macos"))]
    let used_metal = false;
    if !used_metal {
        let a_ptr = alphas.as_mut_ptr() as usize;
        par_for(rows, |r| {
            let wr = &w_f32[r * cols..(r + 1) * cols];
            let qr = &q0[r * cols..(r + 1) * cols];
            let mut num = 0.0f64;
            let mut den = 0.0f64;
            for i in 0..cols {
                let qi = qr[i] as f64;
                if qi == 0.0 {
                    continue;
                }
                let hrow = &hp[i * cols..(i + 1) * cols];
                let mut hq = 0.0f64;
                let mut hw = 0.0f64;
                for j in 0..cols {
                    let hij = hrow[j] as f64;
                    hq += hij * (qr[j] as f64);
                    hw += hij * (wr[j] as f64);
                }
                num += qi * hw;
                den += qi * hq;
            }
            let a = if den > 1e-30 && num.is_finite() {
                (num / den).clamp(0.5, 1.5) as f32
            } else {
                1.0f32
            };
            unsafe {
                *(a_ptr as *mut f32).add(r) = a;
            }
        });
    }
    // Fold alpha[r] directly into each Q8_0 block's FP16 scale d_f16!
    for r in 0..rows {
        let a = alphas[r];
        if (a - 1.0).abs() < 1e-6 {
            continue;
        }
        for b in 0..nb_row {
            let off = (r * nb_row + b) * 34;
            let d_orig = half::f16::from_bits(u16::from_le_bytes([raw[off], raw[off + 1]])).to_f32();
            let d_new = half::f16::from_f32(d_orig * a).to_bits().to_le_bytes();
            raw[off] = d_new[0];
            raw[off + 1] = d_new[1];
        }
    }
    let dq = dequant_q8_0(&raw, rows * cols).map_err(|e| anyhow::anyhow!("dequant_q8_0: {e}"))?;
    Ok((raw, dq))
}

fn bank_blob_path(bank_dir: &Path, layer: usize, proj: &str, code: Fitq2Code) -> PathBuf {
    bank_dir.join(format!("L{layer:02}_{proj}.{}.ftq2", code.as_str()))
}

fn bank_meta_path(bank_dir: &Path, layer: usize, proj: &str, code: Fitq2Code) -> PathBuf {
    bank_dir.join(format!("L{layer:02}_{proj}.{}.json", code.as_str()))
}

// ============================================================================
// Strategic FITQ2 + BlendQ Upgrades:
//   1. Two-sided sensitivity (`H_in x H_out`) + hard `0.001` error-bar auto-pin
//   2. TP-safe `H_128` shard-boundary check + optional 1-bit QJL residual (`2.0-2.78 bpw`)
//   3. Strict prune-dead-neurons -> pad-128 -> rotate order
//   4. Branchless integer trellis + block-128 A8 alignment (`cols % 128 == 0`, shared pair `suh`)
//   5. Per-layer mean anchors (`reply-ref`) + harm-refusal slice witness gate
// ============================================================================

/// Upgrade #2a: Verify every `H_128` block is strictly aligned to tensor-parallel (`tp_ways`)
/// shard boundaries (e.g. `tp_ways = 3` for 3x B70: `inter=19968 / 3 = 6656 = 52 * 128` is exact!).
pub fn verify_tp_safe_h128(cfg: &GlimmerConfig, tp_ways: usize) -> Result<Value> {
    if tp_ways == 0 {
        bail!("tp_ways must be >= 1");
    }
    let h = cfg.hidden_size;
    let qd = cfg.q_dim();
    let inter = cfg.intermediate_size;
    let mut checks = Vec::new();
    let mut all_ok = true;
    for (proj, rows, cols, is_row_parallel) in [
        ("q_proj", qd, h, false),
        ("attn_gate_proj", qd, h, false),
        ("o_proj", h, qd, true),
        ("mlp_gate_proj", inter, h, false),
        ("up_proj", inter, h, false),
        ("down_proj", h, inter, true),
    ] {
        // Input H_128 acts along `cols`:
        // - Col-parallel (`q, gate, up`): every rank sees full `cols`, shards `rows / tp_ways`.
        // - Row-parallel (`o, down`): every rank shards `cols / tp_ways`, so `cols / tp_ways` MUST be % 128 == 0!
        let sharded_dim = if is_row_parallel { cols } else { rows };
        let divisible = sharded_dim.is_multiple_of(tp_ways);
        let shard_size = if divisible { sharded_dim / tp_ways } else { 0 };
        let h128_safe = cols.is_multiple_of(128) && (!is_row_parallel || (divisible && shard_size.is_multiple_of(128)));
        if !h128_safe {
            all_ok = false;
        }
        checks.push(json!({
            "proj": proj,
            "rows": rows,
            "cols": cols,
            "parallel": if is_row_parallel { "row_parallel" } else { "col_parallel" },
            "shard_dim": shard_size,
            "tp_h128_safe": h128_safe,
        }));
    }
    if !all_ok {
        bail!("TP-{tp_ways} H_128 alignment check FAILED: {}", serde_json::to_string(&checks)?);
    }
    Ok(json!({ "tp_ways": tp_ways, "all_h128_safe": true, "checks": checks }))
}

/// Upgrade #3: Scan exact dead FFN neurons (`||down[:, j]||_inf == 0 || ||up[j, :]||_inf == 0 || ||gate[j, :]||_inf == 0`)
/// BEFORE `H_128` rotation so zero columns are never smeared across live channels, then pad to `pad_align` (128/256).
pub fn scan_dead_ffn_neurons(
    gate_f32: &[f32],
    up_f32: &[f32],
    down_f32: &[f32],
    hidden: usize,
    inter: usize,
    pad_align: usize,
) -> (Vec<usize>, usize, usize) {
    assert_eq!(gate_f32.len(), inter * hidden);
    assert_eq!(up_f32.len(), inter * hidden);
    assert_eq!(down_f32.len(), hidden * inter);
    let mut live = Vec::with_capacity(inter);
    for j in 0..inter {
        let g_nz = gate_f32[j * hidden..(j + 1) * hidden].iter().any(|&v| v != 0.0);
        let u_nz = up_f32[j * hidden..(j + 1) * hidden].iter().any(|&v| v != 0.0);
        let d_nz = (0..hidden).any(|r| down_f32[r * inter + j] != 0.0);
        if g_nz && u_nz && d_nz {
            live.push(j);
        }
    }
    let dead = inter - live.len();
    let padded = live.len().max(1).div_ceil(pad_align) * pad_align;
    (live, dead, padded)
}

/// Upgrade #1: Compute BOTH scale-free relative error AND unnormalized additive residual Fisher cost:
/// `num = tr(diag(h_out) (W - W_hat) H_in (W - W_hat)^T)` (unnormalized additive Fisher cost!),
/// `rel_err = num / den`, `snr_db = 10 log10(den / num)`.
/// Captures BOTH input activation covariance (`H_in`) AND analytic output Jacobian (`h_out`).
pub fn compute_two_sided_cost_and_err(
    w: &[f32],
    w_hat: &[f32],
    rows: usize,
    cols: usize,
    h_in: &[f64],
    h_out_diag: &[f64],
    damp: f64,
) -> (f64, f64, f64) {
    assert_eq!(w.len(), rows * cols);
    assert_eq!(w_hat.len(), rows * cols);
    assert_eq!(h_in.len(), cols * cols);
    assert_eq!(h_out_diag.len(), rows);

    let mdiag: f64 = (0..cols).map(|i| h_in[i * cols + i]).sum::<f64>() / (cols.max(1) as f64);
    let ridge = damp * mdiag.max(1e-12);
    let mut hp = vec![0.0f32; cols * cols];
    for i in 0..cols {
        for j in 0..cols {
            let mut v = h_in[i * cols + j];
            if i == j {
                v += ridge;
            }
            hp[i * cols + j] = v as f32;
        }
    }

    let mut row_num = vec![0.0f64; rows];
    let mut row_den = vec![0.0f64; rows];
    let num_ptr = row_num.as_mut_ptr() as usize;
    let den_ptr = row_den.as_mut_ptr() as usize;
    par_for(rows, |r| {
        let ho = h_out_diag[r].max(0.0);
        if ho == 0.0 {
            return;
        }
        let wr = &w[r * cols..(r + 1) * cols];
        let qr = &w_hat[r * cols..(r + 1) * cols];
        let mut e_h_e = 0.0f64;
        let mut w_h_w = 0.0f64;
        for i in 0..cols {
            let wi = wr[i] as f64;
            let ei = wi - (qr[i] as f64);
            let hrow = &hp[i * cols..(i + 1) * cols];
            let mut hw = 0.0f64;
            let mut he = 0.0f64;
            for j in 0..cols {
                let hij = hrow[j] as f64;
                let wj = wr[j] as f64;
                hw += hij * wj;
                he += hij * (wj - (qr[j] as f64));
            }
            w_h_w += wi * hw;
            e_h_e += ei * he;
        }
        unsafe {
            *(num_ptr as *mut f64).add(r) = ho * e_h_e.max(0.0);
            *(den_ptr as *mut f64).add(r) = ho * w_h_w.max(0.0);
        }
    });
    let num: f64 = row_num.iter().sum();
    let den: f64 = row_den.iter().sum();
    let rel_err = num / den.max(1e-30);
    let snr_db = 10.0 * (den / num.max(1e-30)).log10();
    (num, rel_err, snr_db)
}

pub fn compute_two_sided_rel_err(
    w: &[f32],
    w_hat: &[f32],
    rows: usize,
    cols: usize,
    h_in: &[f64],
    h_out_diag: &[f64],
    damp: f64,
) -> (f64, f64) {
    let (_num, rel, snr) = compute_two_sided_cost_and_err(w, w_hat, rows, cols, h_in, h_out_diag, damp);
    (rel, snr)
}

/// Analytic sub-layer Jacobian `h_out_diag` for a Muse projection:
/// - `q_proj`: amplified by `qk_scale_factor^2` (`3.87^2 = 15.0x`) * `diag(o_in)`!
/// - `attn_gate_proj`: damped by `sup(σ'(g))^2 = 0.25^2 = 0.0625` * `diag(o_in)` (stops over-allocating `attn_gate`)!
/// - `o_proj`: `(w_post_attention_layernorm)^2` (exact residual-stream write gain, NOT post-RMSNorm `ffn_in ≈ 1`)!
/// - `up_proj`: `diag(down_in)` (directly scales `silu(gate) * up` into `down_proj`)!
/// - `mlp_gate_proj`: `0.60 * diag(down_in)` (`E[silu'(g)^2]` Jacobian damping relative to `up_proj`)!
/// - `down_proj`: `(w_post_feedforward_layernorm)^2` (exact residual-stream write gain)!
#[cfg(target_os = "macos")]
fn load_analytic_h_out_diag(
    cfg: &GlimmerConfig,
    st: &mut ShardedSafetensors,
    hess_dir: &Path,
    layer: usize,
    proj: &str,
    rows: usize,
) -> Result<Vec<f64>> {
    let diag_of = |l: usize, key: &str, dim: usize| -> Result<Vec<f64>> {
        read_layer_hessian_diag_f64(hess_dir, l, key, dim)
    };
    let pfx = format!("model.language_model.layers.{layer}");
    match proj {
        "q_proj" => {
            let qk2 = cfg.qk_scale_factor * cfg.qk_scale_factor;
            Ok(diag_of(layer, "o_in", rows)?.into_iter().map(|v| v * qk2).collect())
        }
        "attn_gate_proj" => {
            // σ'(g) <= 0.25 -> (σ'(g))^2 <= 0.0625
            Ok(diag_of(layer, "o_in", rows)?.into_iter().map(|v| v * 0.0625).collect())
        }
        "o_proj" => {
            let w_an = st.read_f32_with_shift(&format!("{pfx}.post_attention_layernorm.weight"), &[rows], true)?;
            Ok(w_an.into_iter().map(|v| ((v as f64) * (v as f64)).max(1e-12)).collect())
        }
        "up_proj" => diag_of(layer, "down_in", rows),
        "mlp_gate_proj" => Ok(diag_of(layer, "down_in", rows)?.into_iter().map(|v| v * 0.60).collect()),
        "down_proj" => {
            let w_fn = st.read_f32_with_shift(&format!("{pfx}.post_feedforward_layernorm.weight"), &[rows], true)?;
            Ok(w_fn.into_iter().map(|v| ((v as f64) * (v as f64)).max(1e-12)).collect())
        }
        other => bail!("unknown proj for analytic h_out_diag: {other:?}"),
    }
}

/// Zero-clone TP-safe LPT permutation for dense FFN (`down_proj` column energy * `sqrt(down_in_jj)`):
/// avoids loading or cloning `gate_proj`/`up_proj` when only the permutation index vector is needed!
pub fn lpt_stratify_muse_ffn_perm_only(
    down_f32: &[f32],
    hidden: usize,
    inter: usize,
    tp_ways: usize,
    down_in_diag: Option<&[f64]>,
) -> Result<Vec<usize>> {
    if tp_ways == 0 || !inter.is_multiple_of(tp_ways) {
        bail!("lpt_stratify_muse_ffn_perm_only: inter={inter} not divisible by tp_ways={tp_ways}");
    }
    let shard = inter / tp_ways;
    if !shard.is_multiple_of(128) {
        bail!("lpt_stratify_muse_ffn_perm_only: shard={shard} not a multiple of 128");
    }
    anyhow::ensure!(
        shard <= u16::MAX as usize,
        "lpt_stratify_muse_ffn_perm_only: shard={shard} exceeds u16::MAX"
    );
    let mut perm = Vec::with_capacity(inter);
    for s in 0..tp_ways {
        let base = s * shard;
        let local_idx: Vec<u16> = (0..shard).map(|i| i as u16).collect();
        let mut energies = vec![0.0f64; shard];
        for r in 0..hidden {
            let row = &down_f32[r * inter + base..r * inter + base + shard];
            for j in 0..shard {
                let v = row[j] as f64;
                energies[j] += v * v;
            }
        }
        if let Some(d) = down_in_diag {
            for j in 0..shard {
                energies[j] *= d[base + j].max(1e-12).sqrt();
            }
        }
        let balanced = crate::nemochonk::prune::lpt_stratify_live_indices(&local_idx, &energies);
        for lj in balanced {
            perm.push(base + lj as usize);
        }
    }
    Ok(perm)
}

/// Zero-byte TP-safe LPT neuron stratification for Muse dense FFN `(gate, up, down)`:
/// permutes neurons strictly within each TP shard (`inter / tp_ways`, e.g. `6656 = 52*128` for TP-3)
/// across 128-column `had128` buckets by `||down[:, j]||_2^2 * sqrt(down_in_jj)` (`0.000000` forward diff!).
pub fn lpt_stratify_muse_ffn(
    gate_f32: &[f32],
    up_f32: &[f32],
    down_f32: &[f32],
    hidden: usize,
    inter: usize,
    tp_ways: usize,
    down_in_diag: Option<&[f64]>,
) -> Result<(Vec<usize>, Vec<f32>, Vec<f32>, Vec<f32>)> {
    let perm = lpt_stratify_muse_ffn_perm_only(down_f32, hidden, inter, tp_ways, down_in_diag)?;
    let mut g_out = vec![0.0f32; inter * hidden];
    let mut u_out = vec![0.0f32; inter * hidden];
    let mut d_out = vec![0.0f32; hidden * inter];
    for (nj, &oj) in perm.iter().enumerate() {
        g_out[nj * hidden..(nj + 1) * hidden]
            .copy_from_slice(&gate_f32[oj * hidden..(oj + 1) * hidden]);
        u_out[nj * hidden..(nj + 1) * hidden]
            .copy_from_slice(&up_f32[oj * hidden..(oj + 1) * hidden]);
    }
    for r in 0..hidden {
        let src = &down_f32[r * inter..(r + 1) * inter];
        let dst = &mut d_out[r * inter..(r + 1) * inter];
        for (nj, &oj) in perm.iter().enumerate() {
            dst[nj] = src[oj];
        }
    }
    Ok((perm, g_out, u_out, d_out))
}

/// Compute `H_head = H_final^T H_final` (`[hidden, hidden]`) from a cached `teacher_h_bin` FP32 file
/// so `output.weight` (`lm_head`) gets exact Hessian-refit `Q8_0` row scales before Muse's `30.0` softcap!
pub fn compute_head_hessian_from_bin(teacher_h_bin: &Path, hidden: usize) -> Result<Vec<f64>> {
    let mut raw = Vec::new();
    File::open(teacher_h_bin)
        .with_context(|| format!("open teacher_h_bin {}", teacher_h_bin.display()))?
        .read_to_end(&mut raw)?;
    if raw.is_empty() || !raw.len().is_multiple_of(hidden * 4) {
        bail!(
            "teacher_h_bin {} byte len {} not a positive multiple of {}*4",
            teacher_h_bin.display(),
            raw.len(),
            hidden
        );
    }
    let n_tok = raw.len() / (hidden * 4);
    let vals: Vec<f32> = raw
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    let inv_t = 1.0 / (n_tok as f64);
    let mut h_mat = vec![0.0f64; hidden * hidden];
    let h_ptr = h_mat.as_mut_ptr() as usize;
    par_for(hidden, |i| {
        let dst_row = unsafe {
            std::slice::from_raw_parts_mut((h_ptr as *mut f64).add(i * hidden), hidden)
        };
        for t in 0..n_tok {
            let row_t = &vals[t * hidden..(t + 1) * hidden];
            let xi = (row_t[i] as f64) * inv_t;
            if xi == 0.0 {
                continue;
            }
            for j in 0..hidden {
                dst_row[j] += xi * (row_t[j] as f64);
            }
        }
    });
    Ok(h_mat)
}

/// Upgrade #2b: TurboQuant 1-Bit QJL Residual Sign Correction (`W - W_hat`) for bottom `2.0-2.78 bpw`
/// tiers: projects each residual row `r_i = w_i - w_hat_i` through a deterministic Rademacher+`H_128`
/// sketch of width `proj_cols` (`<= cols`, multiple of 128), stores 1-bit signs + per-row L2 norm,
/// yielding an unbiased inner-product correction `E[<x, w_hat + r_qjl>] = <x, w>`!
#[derive(Clone, Debug)]
pub struct QjlResidual1Bit {
    pub rows: usize,
    pub cols: usize,
    pub seed: u64,
    pub row_norms: Vec<f32>,
    pub sign_bits: Vec<u8>, // [rows * (cols / 8)] LSB-first: bit=1 -> +1, bit=0 -> -1
}

impl QjlResidual1Bit {
    /// Encode 1-bit QJL residual of `R = W - W_hat` using fast block-128 Rademacher+FWHT projection.
    pub fn encode(w: &[f32], w_hat: &[f32], rows: usize, cols: usize, seed: u64) -> Result<Self> {
        if !cols.is_multiple_of(128) {
            bail!("QjlResidual1Bit requires cols % 128 == 0, got {cols}");
        }
        assert_eq!(w.len(), rows * cols);
        assert_eq!(w_hat.len(), rows * cols);
        let mut rng = ChaCha8Rng::seed_from_u64(seed);
        let signs: Vec<f32> = (0..cols)
            .map(|_| if (rng.next_u32() & 1) != 0 { -1.0f32 } else { 1.0f32 })
            .collect();
        let row_bytes = cols / 8;
        let mut row_norms = vec![0.0f32; rows];
        let mut sign_bits = vec![0u8; rows * row_bytes];
        let n_ptr = row_norms.as_mut_ptr() as usize;
        let b_ptr = sign_bits.as_mut_ptr() as usize;
        par_for(rows, |r| {
            let wr = &w[r * cols..(r + 1) * cols];
            let qr = &w_hat[r * cols..(r + 1) * cols];
            let mut res = vec![0.0f32; cols];
            let mut ss = 0.0f64;
            for c in 0..cols {
                let d = wr[c] - qr[c];
                ss += (d as f64) * (d as f64);
                res[c] = d * signs[c];
            }
            for ch in res.chunks_exact_mut(128) {
                fwht_in_place_f32(ch);
            }
            let norm = ss.sqrt() as f32;
            unsafe {
                *(n_ptr as *mut f32).add(r) = norm;
                let dst = std::slice::from_raw_parts_mut(
                    (b_ptr as *mut u8).add(r * row_bytes),
                    row_bytes,
                );
                for c in 0..cols {
                    if res[c] >= 0.0 {
                        dst[c >> 3] |= 1u8 << (c & 7);
                    }
                }
            }
        });
        Ok(Self {
            rows,
            cols,
            seed,
            row_norms,
            sign_bits,
        })
    }

    /// Reconstruct the MMSE-optimal 1-bit QJL residual estimator `R_hat` and add it to `w_hat` in-place:
    /// Since `fwht_in_place_f32` is orthonormal (`||FWHT(r)||_2 = ||r||_2`), the MMSE-optimal scalar is
    /// `alpha_MMSE = ||r||_2 * sqrt(2/pi) / sqrt(cols)` (`+4.40 dB` SNR gain on Gaussian residuals!).
    pub fn apply_to_dequant(&self, w_hat: &mut [f32]) {
        assert_eq!(w_hat.len(), self.rows * self.cols);
        let mut rng = ChaCha8Rng::seed_from_u64(self.seed);
        let signs: Vec<f32> = (0..self.cols)
            .map(|_| if (rng.next_u32() & 1) != 0 { -1.0f32 } else { 1.0f32 })
            .collect();
        let row_bytes = self.cols / 8;
        let scale_c = ((2.0f64 / std::f64::consts::PI).sqrt() / (self.cols as f64).sqrt()) as f32;
        let w_ptr = w_hat.as_mut_ptr() as usize;
        par_for(self.rows, |r| {
            let norm = self.row_norms[r];
            if norm <= 1e-12 {
                return;
            }
            let sb = &self.sign_bits[r * row_bytes..(r + 1) * row_bytes];
            let mut z = vec![0.0f32; self.cols];
            for c in 0..self.cols {
                let pos = ((sb[c >> 3] >> (c & 7)) & 1) != 0;
                z[c] = if pos { 1.0f32 } else { -1.0f32 };
            }
            for ch in z.chunks_exact_mut(128) {
                fwht_in_place_f32(ch);
            }
            let s = norm * scale_c;
            let dst = unsafe {
                std::slice::from_raw_parts_mut((w_ptr as *mut f32).add(r * self.cols), self.cols)
            };
            for c in 0..self.cols {
                dst[c] += s * z[c] * signs[c];
            }
        });
    }
}

// ============================================================================
// 1. `glimmer-fitq2-bank` — Pure-Rust Multi-Rate Metal FITQ2 Bank Cutter
// ============================================================================

/// CLI arguments for `incubator glimmer-fitq2-bank`.
#[derive(Args, Clone, Debug)]
pub struct GlimmerFitq2BankCli {
    /// Clean BF16 Muse Glimmer 1.5 model directory (`config.json` + safetensors)
    #[arg(long)]
    pub model_dir: PathBuf,
    /// Directory containing precomputed `layer_XX.hessian.safetensors` (`attn_in`, `o_in`, `ffn_in`, `down_in`)
    #[arg(long)]
    pub hessian_dir: PathBuf,
    /// Output directory for resume-safe `L{l:02}_{proj}.{code}.ftq2` + `.json` bank files
    #[arg(long)]
    pub out_dir: PathBuf,
    /// Comma-separated FITQ2 codes to cut (e.g. `t3p5,t3,t2p5,t2`)
    #[arg(long, default_value = "t3p5,t3,t2p5,t2")]
    pub codes: String,
    /// Comma-separated trunk projections to cut (default all 6)
    #[arg(long, default_value = "q_proj,attn_gate_proj,o_proj,mlp_gate_proj,up_proj,down_proj")]
    pub projs: String,
    /// Layer range / comma list (default `0-51`)
    #[arg(long, default_value = "0-51")]
    pub layers: String,
    /// Block-LDLQ Hessian ridge damping (default `0.01`)
    #[arg(long, default_value_t = 0.01)]
    pub damp: f64,
    /// Optional beam keep overrides per code
    #[arg(long)]
    pub keep_t1p5: Option<usize>,
    #[arg(long)]
    pub keep_t2: Option<usize>,
    #[arg(long)]
    pub keep_t2p5: Option<usize>,
    #[arg(long)]
    pub keep_t3: Option<usize>,
    #[arg(long)]
    pub keep_t3p5: Option<usize>,
    /// Enforce TP-safe `H_128` shard-boundary check for `tp_ways` GPUs (default `1`; e.g. `3` for 3x B70)
    #[arg(long, default_value_t = 1)]
    pub tp_ways: usize,
    /// Compute two-sided `H_in x H_out` sensitivity error per cut matrix (default `true`)
    #[arg(long, default_value_t = true)]
    pub two_sided_eval: bool,
    /// Enable zero-byte TP-safe LPT FFN neuron stratification across `had128` buckets (default `true`)
    #[arg(long, default_value_t = true)]
    pub lpt_stratify: bool,
}

#[cfg(target_os = "macos")]
pub fn run_glimmer_fitq2_bank_cli(a: GlimmerFitq2BankCli) -> Result<Value> {
    let t0 = std::time::Instant::now();
    let cfg = GlimmerConfig::from_json_file(&a.model_dir.join("config.json"))?;
    cfg.validate()?;
    let tp_check = verify_tp_safe_h128(&cfg, a.tp_ways)?;
    std::fs::create_dir_all(&a.out_dir)?;

    let codes: Vec<Fitq2Code> = a
        .codes
        .split(',')
        .map(|s| s.trim())
        .filter(|s| !s.is_empty())
        .map(Fitq2Code::from_name)
        .collect::<Result<Vec<_>>>()?;
    let projs: Vec<String> = a
        .projs
        .split(',')
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .collect();
    for p in &projs {
        let _ = proj_meta(p, &cfg)?;
    }
    let layer_ids = parse_layer_spec(&a.layers, cfg.num_hidden_layers)?;

    let mut st = ShardedSafetensors::open_dir(&a.model_dir)?;
    let mut enc = MetalFitq2Encoder::new()?;
    let mut ops = NemoMetalOps::new()?;

    let mut cut_count = 0usize;
    let mut skipped_count = 0usize;
    let mut total_bytes = 0u64;

    // Choose TP-safe LPT shard divisor: if tp_ways > 1 use it; else use 12 when inter % 1536 == 0
    // (simultaneously TP-1/2/3/4/6/12 safe on Muse inter=19968 = 12 * 13 * 128!).
    let lpt_tp_ways = if a.tp_ways > 1 {
        a.tp_ways
    } else if cfg.intermediate_size.is_multiple_of(12 * 128) {
        12
    } else {
        1
    };

    for &l in &layer_ids {
        // Check if every requested (proj, code) on this layer already exists -> skip loading Hessian!
        let mut need_any = false;
        for proj in &projs {
            for &code in &codes {
                if !bank_blob_path(&a.out_dir, l, proj, code).is_file() {
                    need_any = true;
                    break;
                }
            }
        }
        if !need_any {
            skipped_count += projs.len() * codes.len();
            continue;
        }

        // Optional zero-byte TP-safe LPT permutation for FFN `(mlp_gate_proj, up_proj, down_proj)`!
        let has_any_ffn = projs.iter().any(|p| {
            matches!(p.as_str(), "mlp_gate_proj" | "up_proj" | "down_proj")
        });
        let ffn_perm_opt: Option<Vec<usize>> = if a.lpt_stratify && has_any_ffn {
            let pp = ffn_perm_path(&a.out_dir, l);
            if pp.is_file() {
                Some(serde_json::from_str(&std::fs::read_to_string(&pp)?)?)
            } else {
                let pfx = format!("model.language_model.layers.{l}");
                let h = cfg.hidden_size;
                let inter = cfg.intermediate_size;
                let d_f32 = st.read_f32_with_shift(&format!("{pfx}.mlp.down_proj.weight"), &[h, inter], false)?;
                let d_diag = read_layer_hessian_diag_f64(&a.hessian_dir, l, "down_in", inter)?;
                let perm = lpt_stratify_muse_ffn_perm_only(&d_f32, h, inter, lpt_tp_ways, Some(&d_diag))?;
                std::fs::write(&pp, serde_json::to_string(&perm)?)?;
                Some(perm)
            }
        } else {
            None
        };

        // Lazy cache per-layer factored `CachedLdlqPlanF32` by (h_key, seed) -> built ONCE per layer
        // via L1-tiled f32 Hadamard + 128-blocked multi-threaded Reverse-LDLQ (~3s for 19968x19968)!
        let mut plan_cache: BTreeMap<(String, u64), CachedLdlqPlanF32> = BTreeMap::new();
        let mut suh_cache: BTreeMap<u64, (Vec<f32>, Vec<u8>)> = BTreeMap::new();
        let mut loaded_rhs_key: Option<(String, u64)> = None;

        // T2.5: Asynchronous background atomic disk writer so `.ftq2` writes overlap with GPU Viterbi!
        struct WriteJob {
            blob_path: PathBuf,
            blob: Vec<u8>,
            meta_path: PathBuf,
            meta_json: String,
        }
        let (tx_io, rx_io) = std::sync::mpsc::sync_channel::<WriteJob>(4);
        let io_handle = std::thread::spawn(move || -> Result<()> {
            for job in rx_io {
                let tmp = job.blob_path.with_extension("ftq2.tmp");
                std::fs::write(&tmp, &job.blob)?;
                std::fs::rename(&tmp, &job.blob_path)?;
                std::fs::write(&job.meta_path, &job.meta_json)?;
            }
            Ok(())
        });

        let mut handled: BTreeSet<String> = BTreeSet::new();
        let mut pi = 0usize;
        let loop_res: Result<()> = (|| -> Result<()> {
        while pi < projs.len() {
            let proj = projs[pi].clone();
            pi += 1;
            if handled.contains(&proj) {
                continue;
            }
            let (hf_suf, _gg_suf, h_key, seed_off, rows, cols) = proj_meta(&proj, &cfg)?;

            // T2.2: Check if this projection has a paired sibling sharing `(h_key, seed_off, cols)`
            // (`q_proj`+`attn_gate_proj` or `mlp_gate_proj`+`up_proj`) also requested in `projs`!
            let pair_partner: Option<&str> = match proj.as_str() {
                "q_proj" if projs.iter().any(|p| p == "attn_gate_proj") && !handled.contains("attn_gate_proj") => {
                    Some("attn_gate_proj")
                }
                "mlp_gate_proj" if projs.iter().any(|p| p == "up_proj") && !handled.contains("up_proj") => {
                    Some("up_proj")
                }
                _ => None,
            };

            if let Some(proj_b) = pair_partner {
                handled.insert(proj.clone());
                handled.insert(proj_b.to_string());
                let (hf_suf_b, _, _, _, rows_b, cols_b) = proj_meta(proj_b, &cfg)?;
                assert_eq!(cols_b, cols);
                let mut need_any_pair = false;
                for &code in &codes {
                    if !bank_blob_path(&a.out_dir, l, &proj, code).is_file()
                        || !bank_blob_path(&a.out_dir, l, proj_b, code).is_file()
                    {
                        need_any_pair = true;
                        break;
                    }
                }
                if !need_any_pair {
                    skipped_count += codes.len() * 2;
                    continue;
                }

                let seed = 20261224u64 + (l as u64) * 17 + seed_off;
                let (suh_signs, suh_bits) = suh_cache
                    .entry(seed)
                    .or_insert_with(|| make_suh_signs(cols, seed));
                let cache_key = (h_key.to_string(), seed);
                if !plan_cache.contains_key(&cache_key) {
                    let ft0 = std::time::Instant::now();
                    let h_f32 = read_layer_hessian_f32(&a.hessian_dir, l, h_key, cols)?;
                    let plan_f32 = CachedLdlqPlanF32::build(&h_f32, cols, suh_signs, a.damp);
                    eprintln!(
                        "  L{l:02} factored {h_key} ({cols}x{cols}) in {:.2}s",
                        ft0.elapsed().as_secs_f64()
                    );
                    plan_cache.insert(cache_key.clone(), plan_f32);
                }
                let cached_plan = plan_cache.get(&cache_key).unwrap();
                if loaded_rhs_key.as_ref() != Some(&cache_key) {
                    ops.load_rhs_f32(&cached_plan.h_damped_orig_f32)?;
                    loaded_rhs_key = Some(cache_key.clone());
                }

                let load_w = |st_ref: &mut ShardedSafetensors, suf: &str, p_name: &str, r: usize| -> Result<(Vec<f32>, Option<Vec<f64>>)> {
                    let mut wf = st_ref.read_f32_with_shift(
                        &format!("model.language_model.layers.{l}.{suf}"),
                        &[r, cols],
                        false,
                    )?;
                    if let Some(ref perm) = ffn_perm_opt {
                        if matches!(p_name, "mlp_gate_proj" | "up_proj") {
                            wf = permute_rows_f32(&wf, r, cols, perm);
                        }
                    }
                    let ho = if a.two_sided_eval {
                        let mut h_diag = load_analytic_h_out_diag(&cfg, st_ref, &a.hessian_dir, l, p_name, r)?;
                        if let Some(ref perm) = ffn_perm_opt {
                            if matches!(p_name, "mlp_gate_proj" | "up_proj") {
                                h_diag = perm.iter().map(|&oj| h_diag[oj]).collect();
                            }
                        }
                        Some(h_diag)
                    } else {
                        None
                    };
                    Ok((wf, ho))
                };
                let (w_a, h_out_a) = load_w(&mut st, hf_suf, &proj, rows)?;
                let (w_b, h_out_b) = load_w(&mut st, hf_suf_b, proj_b, rows_b)?;
                let prepped_a = PreppedDenseMatrixF32::build(Some(&mut ops), &w_a, rows, cols, cached_plan, suh_signs, true)?;
                let prepped_b = PreppedDenseMatrixF32::build(Some(&mut ops), &w_b, rows_b, cols, cached_plan, suh_signs, true)?;

                for &code in &codes {
                    let bp_a = bank_blob_path(&a.out_dir, l, &proj, code);
                    let bp_b = bank_blob_path(&a.out_dir, l, proj_b, code);
                    let need_a = !bp_a.is_file();
                    let need_b = !bp_b.is_file();
                    let keep_ov = match code {
                        Fitq2Code::T1p5 => a.keep_t1p5,
                        Fitq2Code::T2 => a.keep_t2,
                        Fitq2Code::T2p5 => a.keep_t2p5,
                        Fitq2Code::T3 => a.keep_t3,
                        Fitq2Code::T3p5 => a.keep_t3p5,
                    };
                    if need_a && need_b {
                        let pt0 = std::time::Instant::now();
                        let ((res_a, abs_a, rel_a, snr_a), (res_b, abs_b, rel_b, snr_b)) =
                            quantize_paired_matrices_fitq2_with_prepped_ldlq(
                                &mut enc,
                                Some(&mut ops),
                                &prepped_a,
                                &w_a,
                                h_out_a.as_deref(),
                                &prepped_b,
                                &w_b,
                                h_out_b.as_deref(),
                                code,
                                cached_plan,
                                suh_signs,
                                suh_bits,
                                keep_ov,
                                None,
                                true,
                            )?;
                        let dt_half = pt0.elapsed().as_secs_f64() * 0.5;
                        for (p_name, r_cnt, bp, res, abs_c, rel_c, snr_c) in [
                            (proj.as_str(), rows, bp_a, res_a, abs_a, rel_a, snr_a),
                            (proj_b, rows_b, bp_b, res_b, abs_b, rel_b, snr_b),
                        ] {
                            let blen = res.blob.len();
                            let meta = json!({
                                "layer": l,
                                "proj": p_name,
                                "code": code.as_str(),
                                "rows": r_cnt,
                                "cols": cols,
                                "bytes": blen,
                                "lpt_stratified": ffn_perm_opt.is_some() && matches!(p_name, "mlp_gate_proj" | "up_proj" | "down_proj"),
                                "snr_fitq1_db": res.snr_fitq1_db,
                                "snr_fitq2_db": res.snr_fitq2_db,
                                "rel_err_fitq2": res.rel_err_fitq2,
                                "two_sided_abs_cost": abs_c,
                                "two_sided_rel_err": rel_c,
                                "two_sided_snr_db": snr_c,
                                "elapsed_secs": dt_half,
                            });
                            eprintln!(
                                "  L{l:02} {:<15} {:4} done in {:5.1}s | H_in={:5.2} dB H_2s={:5.2} dB (err2s={:.5}) ({:.1} MiB) [paired]",
                                p_name, code.as_str(), dt_half, res.snr_fitq2_db, snr_c, rel_c, (blen as f64) / (1024.0 * 1024.0),
                            );
                            tx_io.send(WriteJob {
                                blob_path: bp,
                                blob: res.blob,
                                meta_path: bank_meta_path(&a.out_dir, l, p_name, code),
                                meta_json: serde_json::to_string_pretty(&meta)?,
                            }).map_err(|e| anyhow::anyhow!("io writer channel closed: {e}"))?;
                            cut_count += 1;
                            total_bytes += blen as u64;
                        }
                    } else {
                        for (need, p_name, r_cnt, bp, prep, wf, ho) in [
                            (need_a, proj.as_str(), rows, bp_a, &prepped_a, &w_a, h_out_a.as_deref()),
                            (need_b, proj_b, rows_b, bp_b, &prepped_b, &w_b, h_out_b.as_deref()),
                        ] {
                            if !need {
                                skipped_count += 1;
                                continue;
                            }
                            let pt0 = std::time::Instant::now();
                            let (res, abs_c, rel_c, snr_c) = quantize_matrix_fitq2_with_prepped_ldlq(
                                &mut enc, Some(&mut ops), prep, wf, code, cached_plan, suh_signs, suh_bits, keep_ov, None, ho, true,
                            )?;
                            let dt = pt0.elapsed().as_secs_f64();
                            let blen = res.blob.len();
                            let meta = json!({
                                "layer": l, "proj": p_name, "code": code.as_str(), "rows": r_cnt, "cols": cols, "bytes": blen,
                                "lpt_stratified": ffn_perm_opt.is_some() && matches!(p_name, "mlp_gate_proj" | "up_proj" | "down_proj"),
                                "snr_fitq1_db": res.snr_fitq1_db, "snr_fitq2_db": res.snr_fitq2_db, "rel_err_fitq2": res.rel_err_fitq2,
                                "two_sided_abs_cost": abs_c, "two_sided_rel_err": rel_c, "two_sided_snr_db": snr_c, "elapsed_secs": dt,
                            });
                            eprintln!(
                                "  L{l:02} {:<15} {:4} done in {:5.1}s | H_in={:5.2} dB H_2s={:5.2} dB (err2s={:.5}) ({:.1} MiB)",
                                p_name, code.as_str(), dt, res.snr_fitq2_db, snr_c, rel_c, (blen as f64) / (1024.0 * 1024.0),
                            );
                            tx_io.send(WriteJob {
                                blob_path: bp,
                                blob: res.blob,
                                meta_path: bank_meta_path(&a.out_dir, l, p_name, code),
                                meta_json: serde_json::to_string_pretty(&meta)?,
                            }).map_err(|e| anyhow::anyhow!("io writer channel closed: {e}"))?;
                            cut_count += 1;
                            total_bytes += blen as u64;
                        }
                    }
                }
                continue;
            }

            handled.insert(proj.clone());
            let mut need_proj = false;
            for &code in &codes {
                if !bank_blob_path(&a.out_dir, l, &proj, code).is_file() {
                    need_proj = true;
                    break;
                }
            }
            if !need_proj {
                skipped_count += codes.len();
                continue;
            }

            let seed = 20261224u64 + (l as u64) * 17 + seed_off;
            let (suh_signs, suh_bits) = suh_cache
                .entry(seed)
                .or_insert_with(|| make_suh_signs(cols, seed));

            let cache_key = (h_key.to_string(), seed);
            if !plan_cache.contains_key(&cache_key) {
                let ft0 = std::time::Instant::now();
                let mut h_f32 = read_layer_hessian_f32(&a.hessian_dir, l, h_key, cols)?;
                if h_key == "down_in" {
                    if let Some(ref perm) = ffn_perm_opt {
                        h_f32 = permute_sym_mat_f32(&h_f32, cols, perm);
                    }
                }
                let plan_f32 = CachedLdlqPlanF32::build(&h_f32, cols, suh_signs, a.damp);
                eprintln!(
                    "  L{l:02} factored {h_key} ({cols}x{cols}) in {:.2}s",
                    ft0.elapsed().as_secs_f64()
                );
                plan_cache.insert(cache_key.clone(), plan_f32);
            }
            let cached_plan = plan_cache.get(&cache_key).unwrap();
            // T1.5: Stage H_damped into Metal's persistent RHS buffer ONCE per (h_key, seed)!
            if loaded_rhs_key.as_ref() != Some(&cache_key) {
                ops.load_rhs_f32(&cached_plan.h_damped_orig_f32)?;
                loaded_rhs_key = Some(cache_key.clone());
            }

            let hf_name = format!("model.language_model.layers.{l}.{hf_suf}");
            let mut w_f32 = st.read_f32_with_shift(&hf_name, &[rows, cols], false)?;
            if let Some(ref perm) = ffn_perm_opt {
                match proj.as_str() {
                    "mlp_gate_proj" | "up_proj" => w_f32 = permute_rows_f32(&w_f32, rows, cols, perm),
                    "down_proj" => w_f32 = permute_cols_f32(&w_f32, rows, cols, perm),
                    _ => {}
                }
            }

            let mut h_out_opt = if a.two_sided_eval {
                let mut ho = load_analytic_h_out_diag(&cfg, &mut st, &a.hessian_dir, l, &proj, rows)?;
                if let Some(ref perm) = ffn_perm_opt {
                    if matches!(proj.as_str(), "mlp_gate_proj" | "up_proj") {
                        ho = perm.iter().map(|&oj| ho[oj]).collect();
                    }
                }
                Some(ho)
            } else {
                None
            };

            // T1.5: Hoist w_rot_orig, per-row RMS, and W_orig @ H_damped ONCE across all codes!
            let prepped = PreppedDenseMatrixF32::build(
                Some(&mut ops),
                &w_f32,
                rows,
                cols,
                cached_plan,
                suh_signs,
                true,
            )?;

            for &code in &codes {
                let bp = bank_blob_path(&a.out_dir, l, &proj, code);
                if bp.is_file() {
                    skipped_count += 1;
                    continue;
                }
                let keep_ov = match code {
                    Fitq2Code::T1p5 => a.keep_t1p5,
                    Fitq2Code::T2 => a.keep_t2,
                    Fitq2Code::T2p5 => a.keep_t2p5,
                    Fitq2Code::T3 => a.keep_t3,
                    Fitq2Code::T3p5 => a.keep_t3p5,
                };
                let pt0 = std::time::Instant::now();
                let (res, abs_cost_2s, rel_err_2s, snr_2s_db) = quantize_matrix_fitq2_with_prepped_ldlq(
                    &mut enc,
                    Some(&mut ops),
                    &prepped,
                    &w_f32,
                    code,
                    cached_plan,
                    suh_signs,
                    suh_bits,
                    keep_ov,
                    None,
                    h_out_opt.as_deref(),
                    true,
                )?;
                let dt = pt0.elapsed().as_secs_f64();
                let blen = res.blob.len();
                let meta = json!({
                    "layer": l,
                    "proj": proj,
                    "code": code.as_str(),
                    "rows": rows,
                    "cols": cols,
                    "bytes": blen,
                    "lpt_stratified": ffn_perm_opt.is_some() && matches!(proj.as_str(), "mlp_gate_proj" | "up_proj" | "down_proj"),
                    "snr_fitq1_db": res.snr_fitq1_db,
                    "snr_fitq2_db": res.snr_fitq2_db,
                    "rel_err_fitq2": res.rel_err_fitq2,
                    "two_sided_abs_cost": abs_cost_2s,
                    "two_sided_rel_err": rel_err_2s,
                    "two_sided_snr_db": snr_2s_db,
                    "elapsed_secs": dt,
                });
                eprintln!(
                    "  L{l:02} {:<15} {:4} done in {:5.1}s | H_in={:5.2} dB H_2s={:5.2} dB (err2s={:.5}) ({:.1} MiB)",
                    proj,
                    code.as_str(),
                    dt,
                    res.snr_fitq2_db,
                    snr_2s_db,
                    rel_err_2s,
                    (blen as f64) / (1024.0 * 1024.0),
                );
                tx_io.send(WriteJob {
                    blob_path: bp,
                    blob: res.blob,
                    meta_path: bank_meta_path(&a.out_dir, l, &proj, code),
                    meta_json: serde_json::to_string_pretty(&meta)?,
                }).map_err(|e| anyhow::anyhow!("io writer channel closed: {e}"))?;
                cut_count += 1;
                total_bytes += blen as u64;
            }
            let _ = h_out_opt.take();
        }
        Ok(())
        })();
        drop(tx_io);
        let io_res = io_handle
            .join()
            .map_err(|_| anyhow::anyhow!("background disk writer thread panicked"))?;
        io_res?;
        loop_res?;
    }

    Ok(json!({
        "ok": true,
        "verb": "glimmer-fitq2-bank",
        "out_dir": a.out_dir.display().to_string(),
        "tp_check": tp_check,
        "cut_count": cut_count,
        "skipped_count": skipped_count,
        "cut_bytes": total_bytes,
        "elapsed_secs": t0.elapsed().as_secs_f64(),
    }))
}

// ============================================================================
// 1b. `glimmer-fitq2-plan` — Two-Sided (`H_in x H_out`) Hard-Error-Bar Auto-Planner
// ============================================================================

/// CLI arguments for `incubator glimmer-fitq2-plan`.
#[derive(Args, Clone, Debug)]
pub struct GlimmerFitq2PlanCli {
    /// Clean BF16 Glimmer model directory (`config.json`)
    #[arg(long)]
    pub model_dir: PathBuf,
    /// Bank directory containing `L{l:02}_{proj}.{code}.json` metadata with `two_sided_rel_err`
    #[arg(long)]
    pub bank_dir: PathBuf,
    /// Output `MuseFitq2Plan` JSON path
    #[arg(long)]
    pub out_plan: PathBuf,
    /// Plan name
    #[arg(long, default_value = "muse_two_sided_auto")]
    pub plan_name: String,
    /// Strict two-sided relative error bar (default `0.001`): any matrix exceeding this at `t3p5`
    /// automatically pins to `q8_0` (blended trunk)!
    #[arg(long, default_value_t = 0.001)]
    pub max_err_bar: f64,
    /// Optional target GGUF GiB ceiling (steps down lowest normalized-error-gain/byte matrices)
    #[arg(long)]
    pub target_gib: Option<f64>,
    /// Explicitly pin the top-`N` worst `o_proj` layers (ranked by scale-invariant `two_sided_rel_err`
    /// with early/late BOS-spike weighting) to `q8_0`, holding remaining `o_proj` at `>= t3p5` (`0` = auto).
    #[arg(long, default_value_t = 0)]
    pub pin_o_proj_q8: usize,
    /// Maximum distinct FITQ2 codes allowed per layer (`0` = unlimited, e.g. `2` or `3` for wavefront cap)
    #[arg(long, default_value_t = 0)]
    pub max_codes_per_layer: usize,
    /// Mouth & KV formats (`q6_k`/`q6_k`/`q8_0` optimal default; never drop KV below `q8_0`)
    #[arg(long, default_value = "q6_k")]
    pub embed_tokens: String,
    #[arg(long, default_value = "q6_k")]
    pub lm_head: String,
    #[arg(long, default_value = "q8_0")]
    pub kv_default: String,
    /// Allocation schedule modulation (`kolmo_sqrt3` | `ostrowski_sqrt3` | `greedy`)
    #[arg(long, default_value = "kolmo_sqrt3")]
    pub schedule: String,
    /// Ostrowski-`sqrt(3)` Sturmian phase-dither amplitude (`0.0` = pure greedy, default `0.20`)
    /// so Crowns pin deterministically while interior blocks retain `sqrt(3)` aperiodic anti-resonance!
    #[arg(long, default_value_t = 0.20)]
    pub sturmian_eps: f64,
    /// Optional fixed format override for `attn_gate_proj` (e.g. `t2`, since `0.0625x` sigmoid'-damped)
    #[arg(long)]
    pub attn_gate_floor: Option<String>,
    /// Minimum allowed format for `q_proj` (default `t2p5`, avoids `qk_scale` `t2` KLD cliff)
    #[arg(long, default_value = "t2p5")]
    pub q_floor: String,
    /// Minimum allowed format for FFN projections `up_proj`/`down_proj`/`mlp_gate_proj` (`t2` | `t2p5` | `t3`)
    #[arg(long, default_value = "t2")]
    pub ffn_floor: String,
}

fn fmt_rank(fmt: &str) -> u8 {
    match fmt {
        "t1p5" => 0,
        "t2" => 1,
        "t2p5" => 2,
        "t3" => 3,
        "t3p5" => 4,
        "q6_k" => 5,
        "q8_0" => 6,
        _ => 7,
    }
}

fn proj_sensitivity_weight(proj: &str) -> f64 {
    match proj {
        "o_proj" => 2.5,
        "up_proj" => 2.4,
        "down_proj" => 2.0,
        "q_proj" => 1.1,
        "mlp_gate_proj" => 0.85,
        "attn_gate_proj" => 0.25,
        _ => 1.0,
    }
}

fn schedule_modulation(schedule: &str, layer: usize, num_layers: usize, sturmian_eps: f64) -> f64 {
    let sqrt3_frac = (((layer + 1) as f64) * 3.0f64.sqrt()).fract();
    let sturm = 1.0 + sturmian_eps * (sqrt3_frac - 0.5);
    match schedule.trim().to_ascii_lowercase().as_str() {
        "greedy" => 1.0,
        "ostrowski_sqrt3" | "ostrowski" => sturm,
        "kolmo_sqrt3" | "kolmogorov" | _ => {
            // Kolmogorov k^(-5/3) cascade (protects early injection + late dissipation scales)
            // composed with Ostrowski-sqrt(3) Sturmian anti-resonance.
            let nl = num_layers.max(1) as f64;
            let k_norm = 1.0 + 3.5 * (std::f64::consts::PI * (layer as f64 + 0.5) / nl).sin();
            (0.72 + 0.58 * k_norm.powf(-5.0 / 3.0)) * sturm
        }
    }
}

pub fn run_glimmer_fitq2_plan_cli(a: GlimmerFitq2PlanCli) -> Result<Value> {
    let cfg = GlimmerConfig::from_json_file(&a.model_dir.join("config.json"))?;
    cfg.validate()?;

    let ladder = [
        Fitq2Code::T1p5,
        Fitq2Code::T2,
        Fitq2Code::T2p5,
        Fitq2Code::T3,
        Fitq2Code::T3p5,
    ];
    let mut layers_map: BTreeMap<usize, BTreeMap<String, String>> = BTreeMap::new();
    let mut auto_pinned_q8: Vec<String> = Vec::new();
    let mut cand_rel_err: BTreeMap<(usize, String, String), f64> = BTreeMap::new();

    // Load scale-invariant `two_sided_rel_err` across all layers and codes (eliminates ~170x
    // cross-layer residual-norm inflation from raw unnormalized `two_sided_abs_cost`!).
    for l in 0..cfg.num_hidden_layers {
        for proj in MUSE_TRUNK_PROJS {
            for &code in &ladder {
                let mp = bank_meta_path(&a.bank_dir, l, proj, code);
                if !mp.is_file() {
                    continue;
                }
                let v: Value = serde_json::from_str(&std::fs::read_to_string(&mp)?)?;
                let rel_err = v
                    .get("two_sided_rel_err")
                    .or_else(|| v.get("rel_err_fitq2"))
                    .and_then(Value::as_f64)
                    .unwrap_or(1.0);
                cand_rel_err.insert((l, proj.to_string(), code.as_str().to_string()), rel_err);
            }
        }
    }

    // Explicit top-N `o_proj` Q8_0 pinning (ranked by scale-invariant `two_sided_rel_err` with
    // early BOS-spike boost on `l <= 5` and late exit boost on `l >= N-8`).
    let mut pinned_o_layers: BTreeSet<usize> = BTreeSet::new();
    if a.pin_o_proj_q8 > 0 {
        let nl = cfg.num_hidden_layers;
        let mut o_scores: Vec<(f64, usize)> = (0..nl)
            .map(|l| {
                let base_err = cand_rel_err
                    .get(&(l, "o_proj".to_string(), "t3".to_string()))
                    .or_else(|| cand_rel_err.get(&(l, "o_proj".to_string(), "t3p5".to_string())))
                    .copied()
                    .unwrap_or(0.0);
                let boost = if l <= 5 {
                    4.0
                } else if l + 8 >= nl {
                    1.5
                } else {
                    1.0
                };
                (base_err * boost, l)
            })
            .collect();
        o_scores.sort_by(|x, y| y.0.total_cmp(&x.0).then_with(|| x.1.cmp(&y.1)));
        for &(_, l) in o_scores.iter().take(a.pin_o_proj_q8.min(nl)) {
            pinned_o_layers.insert(l);
        }
    }

    let q_floor_rank = fmt_rank(&a.q_floor);
    let ffn_floor_rank = fmt_rank(&a.ffn_floor);
    let start_from_t3p5 = a.pin_o_proj_q8 > 0 && a.target_gib.is_some();

    for l in 0..cfg.num_hidden_layers {
        let mut lmap = BTreeMap::new();
        for proj in MUSE_TRUNK_PROJS {
            let fmt = if proj == "o_proj" && pinned_o_layers.contains(&l) {
                auto_pinned_q8.push(format!("L{l:02}.o_proj"));
                "q8_0".to_string()
            } else if proj == "attn_gate_proj" && a.attn_gate_floor.is_some() {
                a.attn_gate_floor.as_ref().unwrap().clone()
            } else if start_from_t3p5 {
                "t3p5".to_string()
            } else {
                let mut chosen: Option<String> = None;
                let mut any_meta = false;
                for &code in &ladder {
                    if let Some(&err) = cand_rel_err.get(&(l, proj.to_string(), code.as_str().to_string())) {
                        any_meta = true;
                        let r = fmt_rank(code.as_str());
                        let meets_floor = match proj {
                            "q_proj" => r >= q_floor_rank,
                            "mlp_gate_proj" | "up_proj" | "down_proj" => r >= ffn_floor_rank,
                            "o_proj" if a.pin_o_proj_q8 > 0 => r >= fmt_rank("t3p5"),
                            _ => true,
                        };
                        if chosen.is_none() && meets_floor && err <= a.max_err_bar {
                            chosen = Some(code.as_str().to_string());
                        }
                    }
                }
                if let Some(c) = chosen {
                    c
                } else if any_meta {
                    auto_pinned_q8.push(format!("L{l:02}.{proj}"));
                    "q8_0".to_string()
                } else {
                    "t3".to_string()
                }
            };
            lmap.insert(proj.to_string(), fmt);
        }
        // Optional per-layer distinct FITQ2 code cap (wavefront divergence guard).
        if a.max_codes_per_layer > 0 {
            let mut code_counts: BTreeMap<String, usize> = BTreeMap::new();
            for v in lmap.values() {
                if matches!(v.as_str(), "t1p5" | "t2" | "t2p5" | "t3" | "t3p5") {
                    *code_counts.entry(v.clone()).or_insert(0) += 1;
                }
            }
            if code_counts.len() > a.max_codes_per_layer {
                let mut sorted: Vec<(usize, String)> =
                    code_counts.into_iter().map(|(k, c)| (c, k)).collect();
                sorted.sort_by(|a, b| b.0.cmp(&a.0));
                let keep_set: BTreeSet<String> = sorted
                    .into_iter()
                    .take(a.max_codes_per_layer)
                    .map(|(_, k)| k)
                    .collect();
                for (_proj, fmt) in lmap.iter_mut() {
                    if matches!(fmt.as_str(), "t1p5" | "t2" | "t2p5" | "t3" | "t3p5") && !keep_set.contains(fmt) {
                        for &cand in &["t2", "t2p5", "t3", "t3p5", "t1p5"] {
                            if keep_set.contains(cand) {
                                *fmt = cand.to_string();
                                break;
                            }
                        }
                    }
                }
            }
        }
        layers_map.insert(l, lmap);
    }

    let mut plan = MuseFitq2Plan {
        name: a.plan_name.clone(),
        embed_tokens: a.embed_tokens.clone(),
        lm_head: a.lm_head.clone(),
        kv_default: a.kv_default.clone(),
        kv_overrides: BTreeMap::new(),
        default_trunk: "t3".into(),
        layers: layers_map,
    };

    // If `--target-gib` is set:
    //   (a) If current plan exceeds `target_gib`, greedily step DOWN matrices with the smallest
    //       normalized `two_sided_rel_err` increase per MiB saved (`dRelErr * pw * mod / saved_mb`).
    //   (b) If current plan is BELOW `target_gib` (e.g. sweeping `3.5-4.9 bpw` / `13.0-15.8 GiB`
    //       to hunt `<0.010` KLD!), greedily promote the highest normalized error-reduction/MiB
    //       FFN & attention tensors along `t2 -> t2p5 -> t3 -> t3p5 -> q6_k -> q8_0`!
    if let Some(target_gib) = a.target_gib {
        let est_rel_err = |l: usize, proj: &str, fmt: &str| -> Option<f64> {
            if let Some(&e) = cand_rel_err.get(&(l, proj.to_string(), fmt.to_string())) {
                return Some(e);
            }
            let e_t3p5 = cand_rel_err
                .get(&(l, proj.to_string(), "t3p5".to_string()))
                .or_else(|| cand_rel_err.get(&(l, proj.to_string(), "t3".to_string())))
                .copied()?;
            match fmt {
                // Empirical rate-distortion ratios vs t3p5 (~+11 dB for Q6_K, ~+23 dB for Q8_0).
                "q6_k" => Some(e_t3p5 * 0.08),
                "q8_0" => Some(e_t3p5 * 0.005),
                _ => None,
            }
        };
        let step_down = |s: &str| -> Option<&'static str> {
            match s {
                "q8_0" => Some("q6_k"),
                "q6_k" => Some("t3p5"),
                "t3p5" => Some("t3"),
                "t3" => Some("t2p5"),
                "t2p5" => Some("t2"),
                "t2" => Some("t1p5"),
                _ => None,
            }
        };
        let step_up = |s: &str| -> Option<&'static str> {
            match s {
                "t1p5" => Some("t2"),
                "t2" => Some("t2p5"),
                "t2p5" => Some("t3"),
                "t3" => Some("t3p5"),
                "t3p5" => Some("q6_k"),
                "q6_k" => Some("q8_0"),
                _ => None,
            }
        };
        loop {
            let (_b, gib, _bpw, _cnt) = plan.projected_budget(&cfg)?;
            if gib <= target_gib {
                break;
            }
            let mut best: Option<(f64, usize, String, String)> = None;
            for l in 0..cfg.num_hidden_layers {
                let smod = schedule_modulation(&a.schedule, l, cfg.num_hidden_layers, a.sturmian_eps);
                for proj in MUSE_TRUNK_PROJS {
                    if proj == "o_proj" && pinned_o_layers.contains(&l) {
                        continue;
                    }
                    if proj == "attn_gate_proj" && a.attn_gate_floor.is_some() {
                        continue;
                    }
                    let cur = plan.layers[&l][proj].clone();
                    let Some(nxt) = step_down(&cur) else { continue };
                    let nxt_rank = fmt_rank(nxt);
                    let floor_ok = match proj {
                        "q_proj" => nxt_rank >= q_floor_rank,
                        "mlp_gate_proj" | "up_proj" | "down_proj" => nxt_rank >= ffn_floor_rank,
                        "o_proj" if a.pin_o_proj_q8 > 0 => nxt_rank >= fmt_rank("t3p5"),
                        _ => true,
                    };
                    if !floor_ok {
                        continue;
                    }
                    let Some(e_nxt) = est_rel_err(l, proj, nxt) else {
                        continue;
                    };
                    let e_cur = est_rel_err(l, proj, &cur).unwrap_or(0.0);
                    let (_, _, _, _, r, c) = proj_meta(proj, &cfg)?;
                    let b_cur = MuseMatFormat::from_name(&cur)?.payload_bytes(r, c, true) as f64;
                    let b_nxt = MuseMatFormat::from_name(nxt)?.payload_bytes(r, c, true) as f64;
                    let saved_mb = ((b_cur - b_nxt) / 1e6).max(1e-3);
                    let step_pen = if nxt == "t2" {
                        match proj {
                            "up_proj" => 3.0,
                            "down_proj" => 2.2,
                            "q_proj" => 4.0,
                            _ => 1.2,
                        }
                    } else {
                        1.0
                    };
                    let cost = ((e_nxt - e_cur).max(1e-12) * proj_sensitivity_weight(proj) * step_pen * smod) / saved_mb;
                    if best.as_ref().map(|x| cost < x.0).unwrap_or(true) {
                        best = Some((cost, l, proj.to_string(), nxt.to_string()));
                    }
                }
            }
            let Some((_, bl, bproj, bnxt)) = best else { break };
            plan.layers.get_mut(&bl).unwrap().insert(bproj, bnxt);
        }

        // Upward promotion pass for high-budget (`3.5-4.9 bpw`) sweeps: promote highest-error
        // FFN & attention tensors (`t3p5 -> q6_k -> q8_0`) while remaining strictly `<= target_gib`!
        let gib_bytes = 1024.0 * 1024.0 * 1024.0;
        loop {
            let (cur_bytes, cur_gib, _bpw, _cnt) = plan.projected_budget(&cfg)?;
            if cur_gib >= target_gib {
                break;
            }
            let slack_bytes = ((target_gib - cur_gib) * gib_bytes).max(0.0);
            let mut best: Option<(f64, usize, String, String)> = None;
            for l in 0..cfg.num_hidden_layers {
                let smod = schedule_modulation(&a.schedule, l, cfg.num_hidden_layers, a.sturmian_eps);
                for proj in MUSE_TRUNK_PROJS {
                    if proj == "attn_gate_proj" && a.attn_gate_floor.is_some() {
                        continue;
                    }
                    let cur = plan.layers[&l][proj].clone();
                    let Some(nxt) = step_up(&cur) else { continue };
                    let (_, _, _, _, r, c) = proj_meta(proj, &cfg)?;
                    let b_cur = MuseMatFormat::from_name(&cur)?.payload_bytes(r, c, true) as f64;
                    let b_nxt = MuseMatFormat::from_name(nxt)?.payload_bytes(r, c, true) as f64;
                    let extra_bytes = b_nxt - b_cur;
                    if extra_bytes <= 0.0 || extra_bytes > slack_bytes {
                        continue;
                    }
                    let Some(e_cur) = est_rel_err(l, proj, &cur) else {
                        continue;
                    };
                    let Some(e_nxt) = est_rel_err(l, proj, nxt) else {
                        continue;
                    };
                    let gain_err = (e_cur - e_nxt).max(1e-12);
                    let extra_mb = (extra_bytes / 1e6).max(1e-3);
                    let score = (gain_err * proj_sensitivity_weight(proj) * smod) / extra_mb;
                    if best.as_ref().map(|x| score > x.0).unwrap_or(true) {
                        best = Some((score, l, proj.to_string(), nxt.to_string()));
                    }
                }
            }
            let Some((_, bl, bproj, bnxt)) = best else { break };
            let _ = cur_bytes;
            plan.layers.get_mut(&bl).unwrap().insert(bproj, bnxt);
        }
    }

    if let Some(parent) = a.out_plan.parent().filter(|p| !p.as_os_str().is_empty()) {
        std::fs::create_dir_all(parent)?;
    }
    std::fs::write(&a.out_plan, serde_json::to_string_pretty(&plan)?)?;
    let (bytes, gib, bpw, counts) = plan.projected_budget(&cfg)?;
    let v_pad = align_up_pad(cfg.vocab_size, ALBERT_PAD_BLK);
    Ok(json!({
        "ok": true,
        "verb": "glimmer-fitq2-plan",
        "out_plan": a.out_plan.display().to_string(),
        "plan_name": plan.name,
        "max_err_bar": a.max_err_bar,
        "pin_o_proj_q8": a.pin_o_proj_q8,
        "schedule": a.schedule,
        "vocab_size_unpadded": cfg.vocab_size,
        "vocab_size_padded": v_pad,
        "auto_pinned_q8_count": auto_pinned_q8.len(),
        "auto_pinned_q8": auto_pinned_q8,
        "projected_bytes": bytes,
        "projected_gguf_gib": gib,
        "projected_bpw": bpw,
        "counts_by_format": counts,
    }))
}

// ============================================================================
// 2. `glimmer-fitq2-witness` — Streaming Blended-Trunk & Squiggly KLD Witness
// ============================================================================

/// CLI arguments for `incubator glimmer-fitq2-witness`.
#[derive(Args, Clone, Debug)]
pub struct GlimmerFitq2WitnessCli {
    /// Clean BF16 Muse Glimmer 1.5 model directory (`config.json` + safetensors)
    #[arg(long)]
    pub model_dir: PathBuf,
    /// Pre-tokenized eval rows JSONL (`{"ids": [...], "loss_mask": [...]}`)
    #[arg(long)]
    pub eval_rows: PathBuf,
    /// Path to cached teacher final normed hidden states (`f32` `[n_eval_toks, hidden_size]`).
    /// When `--plan-json` is omitted, writes this cache; when `--plan-json` is set, reads it.
    #[arg(long)]
    pub teacher_h_bin: PathBuf,
    /// Optional bank directory containing `L{l:02}_{proj}.{code}.ftq2`
    #[arg(long)]
    pub bank_dir: Option<PathBuf>,
    /// Optional precomputed Hessian directory (`hessians-phi-e/`) for exact Q8_0 row-scale refit
    #[arg(long)]
    pub hessian_dir: Option<PathBuf>,
    /// Optional `MuseFitq2Plan` JSON; omit to cache BF16 teacher hidden states once
    #[arg(long)]
    pub plan_json: Option<PathBuf>,
    /// Optional output JSON report path
    #[arg(long)]
    pub out_json: Option<PathBuf>,
    /// Force CPU backend (default uses Apple Metal on macOS)
    #[arg(long)]
    pub cpu: bool,
    /// Hessian ridge damping for Q8_0 refit (default `0.01`)
    #[arg(long, default_value_t = 0.01)]
    pub damp: f64,
    /// Optional 1-bit QJL residual sign correction on `t2`/`t2p5` bottom tiers (`false` = off default)
    #[arg(long)]
    pub qjl_residual_bottom: bool,
    /// Optional path to write/compare per-layer activation mean anchors (`reply-ref` drift tracking!)
    #[arg(long)]
    pub reply_ref_json: Option<PathBuf>,
    /// Optional harm-refusal / boundary slice JSONL to verify `5/5` refusals never soften at low bpw
    #[arg(long)]
    pub refusal_rows: Option<PathBuf>,
}

fn load_eval_rows_jsonl(path: &Path) -> Result<Vec<GlimmerSitRow>> {
    let f = File::open(path).with_context(|| format!("open eval_rows {}", path.display()))?;
    let mut rows = Vec::new();
    for (idx, line) in BufReader::new(f).lines().enumerate() {
        let line = line?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let r: GlimmerSitRow = serde_json::from_str(trimmed)
            .with_context(|| format!("{}:{} invalid eval row", path.display(), idx + 1))?;
        if r.ids.len() >= 2 {
            rows.push(r);
        }
    }
    if rows.is_empty() {
        bail!("eval_rows {} has 0 valid sequences", path.display());
    }
    Ok(rows)
}

fn load_matrix_as_bf16mat(
    st: &mut ShardedSafetensors,
    hf_name: &str,
    rows: usize,
    cols: usize,
    fmt: MuseMatFormat,
    bank_dir: Option<&Path>,
    layer: Option<usize>,
    proj: Option<&str>,
    h_f64: Option<&[f64]>,
    damp: f64,
    qjl_bottom: bool,
) -> Result<Bf16Mat> {
    let ffn_perm = if matches!(proj, Some("mlp_gate_proj" | "up_proj" | "down_proj")) {
        load_optional_ffn_perm(bank_dir, layer)?
    } else {
        None
    };
    let apply_perm_w = |w: Vec<f32>| -> Vec<f32> {
        if let Some(ref perm) = ffn_perm {
            match proj {
                Some("mlp_gate_proj" | "up_proj") => permute_rows_f32(&w, rows, cols, perm),
                Some("down_proj") => permute_cols_f32(&w, rows, cols, perm),
                _ => w,
            }
        } else {
            w
        }
    };
    match fmt {
        MuseMatFormat::Bf16 => {
            let raw = st.read_bf16(hf_name, &[rows, cols])?;
            if ffn_perm.is_some() {
                let w_f32: Vec<f32> = raw.iter().map(|&u| bf16::from_bits(u).to_f32()).collect();
                let wp = apply_perm_w(w_f32);
                Ok(Bf16Mat::from_f32(rows, cols, &wp))
            } else {
                Ok(Bf16Mat::from_bf16(rows, cols, raw))
            }
        }
        MuseMatFormat::Q8_0 => {
            let raw_bf = st.read_bf16(hf_name, &[rows, cols])?;
            let w_f32 = apply_perm_w(raw_bf.iter().map(|&u| bf16::from_bits(u).to_f32()).collect());
            let h_perm_owned = if matches!(proj, Some("down_proj")) {
                match (h_f64, ffn_perm.as_deref()) {
                    (Some(h), Some(perm)) => Some(permute_sym_mat_f64(h, cols, perm)),
                    _ => None,
                }
            } else {
                None
            };
            let h_use = h_perm_owned.as_deref().or(h_f64);
            let (_q8, dq) = quantize_q8_0_with_optional_hessian(&w_f32, rows, cols, h_use, damp)?;
            Ok(Bf16Mat::from_f32(rows, cols, &dq))
        }
        MuseMatFormat::Q6K => {
            let raw_bf = st.read_bf16(hf_name, &[rows, cols])?;
            let w_f32 = apply_perm_w(raw_bf.iter().map(|&u| bf16::from_bits(u).to_f32()).collect());
            let pr = align_up_pad(rows, ALBERT_PAD_BLK);
            let pc = align_up_pad(cols, ALBERT_PAD_BLK);
            let mut pad = vec![0.0f32; pr * pc];
            for r in 0..rows {
                pad[r * pc..r * pc + cols].copy_from_slice(&w_f32[r * cols..(r + 1) * cols]);
            }
            let q6 = quant_q6_k(&pad)?;
            let dq_pad = dequant_q6_k(&q6, pr * pc)?;
            let mut dq = vec![0.0f32; rows * cols];
            for r in 0..rows {
                dq[r * cols..(r + 1) * cols].copy_from_slice(&dq_pad[r * pc..r * pc + cols]);
            }
            Ok(Bf16Mat::from_f32(rows, cols, &dq))
        }
        MuseMatFormat::Q4_0 => {
            let raw_bf = st.read_bf16(hf_name, &[rows, cols])?;
            let w_f32 = apply_perm_w(raw_bf.iter().map(|&u| bf16::from_bits(u).to_f32()).collect());
            let mut dq = vec![0.0f32; rows * cols];
            let dq_ptr = dq.as_mut_ptr() as usize;
            let nb = cols / 32;
            par_for(rows, |r| {
                let src = &w_f32[r * cols..(r + 1) * cols];
                let dst = unsafe {
                    std::slice::from_raw_parts_mut((dq_ptr as *mut f32).add(r * cols), cols)
                };
                for b in 0..nb {
                    let s = &src[b * 32..(b + 1) * 32];
                    let d_dst = &mut dst[b * 32..(b + 1) * 32];
                    let mut amax = 0.0f32;
                    for &v in s {
                        amax = amax.max(v.abs());
                    }
                    let d = half::f16::from_f32(amax / 7.5).to_f32();
                    if d <= 0.0 {
                        d_dst.fill(0.0);
                    } else {
                        let inv_d = 1.0 / d;
                        for k in 0..32 {
                            let q = (s[k] * inv_d).round().clamp(-8.0, 7.0);
                            d_dst[k] = q * d;
                        }
                    }
                }
            });
            Ok(Bf16Mat::from_f32(rows, cols, &dq))
        }
        MuseMatFormat::Fitq2(code) => {
            let dir = bank_dir
                .ok_or_else(|| anyhow::anyhow!("plan uses {} but --bank-dir was omitted", code.as_str()))?;
            let l = layer.ok_or_else(|| anyhow::anyhow!("FITQ2 requires layer index"))?;
            let p = proj.ok_or_else(|| anyhow::anyhow!("FITQ2 requires proj name"))?;
            let bp = bank_blob_path(dir, l, p, code);
            let blob = std::fs::read(&bp)
                .with_context(|| format!("read banked FTQ2 {}", bp.display()))?;
            let (dr, dc, mut dq) = dequantize_matrix_fitq2(&blob)?;
            if dr < rows || dc < cols {
                bail!("{}: decoded [{dr},{dc}] smaller than [{rows},{cols}]", bp.display());
            }
            if qjl_bottom && matches!(code, Fitq2Code::T1p5 | Fitq2Code::T2 | Fitq2Code::T2p5) && dr == rows && dc == cols {
                let raw_bf = st.read_bf16(hf_name, &[rows, cols])?;
                let w_f32 = apply_perm_w(raw_bf.iter().map(|&u| bf16::from_bits(u).to_f32()).collect());
                let seed = 0x0000_514A_4C31_u64 ^ ((l as u64) << 16) ^ (p.len() as u64);
                let qjl = QjlResidual1Bit::encode(&w_f32, &dq, rows, cols, seed)?;
                qjl.apply_to_dequant(&mut dq);
            }
            if dr == rows && dc == cols {
                Ok(Bf16Mat::from_f32(rows, cols, &dq))
            } else {
                let mut cropped = vec![0.0f32; rows * cols];
                for r in 0..rows {
                    cropped[r * cols..(r + 1) * cols].copy_from_slice(&dq[r * dc..r * dc + cols]);
                }
                Ok(Bf16Mat::from_f32(rows, cols, &cropped))
            }
        }
    }
}

fn stream_muse_normed_hidden(
    cfg: &GlimmerConfig,
    st: &mut ShardedSafetensors,
    rows: &[GlimmerSitRow],
    plan: Option<&MuseFitq2Plan>,
    bank_dir: Option<&Path>,
    hessian_dir: Option<&Path>,
    damp: f64,
    qjl_bottom: bool,
    backend: GlimmerBackend<'_>,
) -> Result<(Vec<Vec<f64>>, Vec<Vec<f32>>)> {
    let h = cfg.hidden_size;
    let v = cfg.vocab_size;
    let kvd = cfg.kv_dim();

    let emb_fmt = match plan {
        Some(p) => p.embed_fmt()?,
        None => MuseMatFormat::Bf16,
    };
    let embed = load_matrix_as_bf16mat(
        st,
        "model.language_model.embed_tokens.weight",
        v,
        h,
        emb_fmt,
        bank_dir,
        None,
        None,
        None,
        damp,
        false,
    )?;

    let mut states: Vec<Vec<f64>> = Vec::with_capacity(rows.len());
    for row in rows {
        states.push(forward_embed_norm(cfg, &embed, &row.ids)?);
    }
    drop(embed);

    let mut layer_means: Vec<Vec<f32>> = Vec::with_capacity(cfg.num_hidden_layers);
    for l in 0..cfg.num_hidden_layers {
        // Record per-layer input mean anchor (`reply-ref`, Upgrade #5)
        let mut mu = vec![0.0f64; h];
        let mut tot_t = 0usize;
        for s in &states {
            let t = s.len() / h;
            tot_t += t;
            for i in 0..t {
                let sr = &s[i * h..(i + 1) * h];
                for c in 0..h {
                    mu[c] += sr[c];
                }
            }
        }
        let inv_t = 1.0 / (tot_t.max(1) as f64);
        layer_means.push(mu.iter().map(|&v| (v * inv_t) as f32).collect());

        let pfx = format!("model.language_model.layers.{l}");
        let mut h_cache: BTreeMap<&str, Vec<f64>> = BTreeMap::new();
        let mut get_h = |key: &'static str, dim: usize, fmt: MuseMatFormat| -> Result<Option<Vec<f64>>> {
            if fmt != MuseMatFormat::Q8_0 {
                return Ok(None);
            }
            let Some(hd) = hessian_dir else {
                return Ok(None);
            };
            if !h_cache.contains_key(key) {
                let hv = read_layer_hessian_f64(hd, l, key, dim)?;
                h_cache.insert(key, hv);
            }
            Ok(h_cache.get(key).cloned())
        };

        let kv_fmt = match plan {
            Some(p) => p.kv_fmt(l)?,
            None => MuseMatFormat::Bf16,
        };
        let h_kv = get_h("attn_in", h, kv_fmt)?;
        let k_proj = load_matrix_as_bf16mat(
            st,
            &format!("{pfx}.self_attn.k_proj.weight"),
            kvd,
            h,
            kv_fmt,
            bank_dir,
            Some(l),
            Some("k_proj"),
            h_kv.as_deref(),
            damp,
            false,
        )?;
        let v_proj = load_matrix_as_bf16mat(
            st,
            &format!("{pfx}.self_attn.v_proj.weight"),
            kvd,
            h,
            kv_fmt,
            bank_dir,
            Some(l),
            Some("v_proj"),
            h_kv.as_deref(),
            damp,
            false,
        )?;

        let input_norm = st.read_f32_with_shift(&format!("{pfx}.input_layernorm.weight"), &[h], true)?;
        let post_attn_norm = st.read_f32_with_shift(
            &format!("{pfx}.post_attention_layernorm.weight"),
            &[h],
            true,
        )?;
        let pre_ffn_norm = st.read_f32_with_shift(
            &format!("{pfx}.pre_feedforward_layernorm.weight"),
            &[h],
            true,
        )?;
        let post_ffn_norm = st.read_f32_with_shift(
            &format!("{pfx}.post_feedforward_layernorm.weight"),
            &[h],
            true,
        )?;

        let mut load_trunk = |proj: &str| -> Result<Bf16Mat> {
            let (hf_suf, _, h_key, _, r, c) = proj_meta(proj, cfg)?;
            let fmt = match plan {
                Some(p) => p.trunk_fmt(l, proj)?,
                None => MuseMatFormat::Bf16,
            };
            let hv = get_h(h_key, c, fmt)?;
            load_matrix_as_bf16mat(
                st,
                &format!("{pfx}.{hf_suf}"),
                r,
                c,
                fmt,
                bank_dir,
                Some(l),
                Some(proj),
                hv.as_deref(),
                damp,
                qjl_bottom,
            )
        };

        let layer = GlimmerLayer {
            input_norm,
            post_attn_norm,
            pre_ffn_norm,
            post_ffn_norm,
            q_proj: load_trunk("q_proj")?,
            k_proj,
            v_proj,
            gate_proj: load_trunk("attn_gate_proj")?,
            o_proj: load_trunk("o_proj")?,
            ff_gate_proj: load_trunk("mlp_gate_proj")?,
            ff_up_proj: load_trunk("up_proj")?,
            ff_down_proj: load_trunk("down_proj")?,
        };

        for (ri, row) in rows.iter().enumerate() {
            let t = row.ids.len();
            let (nx, _) = forward_layer_inner(cfg, &layer, l, t, &states[ri], None, None, backend)?;
            states[ri] = nx;
        }
        backend.clear_weight_cache();
        drop(layer);
    }

    let output_norm = st.read_f32_with_shift("model.language_model.norm.weight", &[h], true)?;
    for (ri, row) in rows.iter().enumerate() {
        states[ri] = rms_norm_forward(&states[ri], Some(&output_norm), cfg.rms_norm_eps, row.ids.len(), h);
    }
    Ok((states, layer_means))
}

pub fn run_glimmer_fitq2_witness_cli(a: GlimmerFitq2WitnessCli) -> Result<Value> {
    let t0 = std::time::Instant::now();
    let cfg = GlimmerConfig::from_json_file(&a.model_dir.join("config.json"))?;
    cfg.validate()?;
    let rows = load_eval_rows_jsonl(&a.eval_rows)?;
    let mut st = ShardedSafetensors::open_dir(&a.model_dir)?;
    let h = cfg.hidden_size;
    let v = cfg.vocab_size;

    let plan: Option<MuseFitq2Plan> = match a.plan_json.as_deref() {
        Some(p) => Some(serde_json::from_str(
            &std::fs::read_to_string(p).with_context(|| format!("read plan {}", p.display()))?,
        )?),
        None => None,
    };

    #[cfg(target_os = "macos")]
    let metal_opt = if a.cpu { None } else { Some(GlimmerMetal::new()?) };
    #[cfg(target_os = "macos")]
    let backend = match metal_opt.as_ref() {
        Some(m) => GlimmerBackend::Metal(m),
        None => GlimmerBackend::Cpu,
    };
    #[cfg(not(target_os = "macos"))]
    let backend = GlimmerBackend::Cpu;

    let (student_states, student_means) = stream_muse_normed_hidden(
        &cfg,
        &mut st,
        &rows,
        plan.as_ref(),
        a.bank_dir.as_deref(),
        a.hessian_dir.as_deref(),
        a.damp,
        a.qjl_residual_bottom,
        backend,
    )?;

    // Optional per-layer `reply-ref` activation mean anchor write/compare (Upgrade #5)
    let reply_ref_drift: Value = if let Some(ref rpath) = a.reply_ref_json {
        if plan.is_none() {
            if let Some(parent) = rpath.parent().filter(|p| !p.as_os_str().is_empty()) {
                std::fs::create_dir_all(parent)?;
            }
            std::fs::write(rpath, serde_json::to_string(&student_means)?)?;
            json!({ "saved_layers": student_means.len(), "max_rel_mean_drift": 0.0 })
        } else if rpath.is_file() {
            let ref_means: Vec<Vec<f32>> = serde_json::from_str(&std::fs::read_to_string(rpath)?)?;
            let mut per_layer = Vec::with_capacity(student_means.len());
            let mut max_d = 0.0f64;
            for (tm, sm) in ref_means.iter().zip(student_means.iter()) {
                let mut num = 0.0f64;
                let mut den = 0.0f64;
                for (&a_v, &b_v) in tm.iter().zip(sm.iter()) {
                    let d = (a_v - b_v) as f64;
                    num += d * d;
                    den += (a_v as f64) * (a_v as f64);
                }
                let rel = (num / den.max(1e-30)).sqrt();
                max_d = max_d.max(rel);
                per_layer.push(rel);
            }
            json!({ "max_rel_mean_drift": max_d, "last_layer_rel_drift": per_layer.last().copied().unwrap_or(0.0) })
        } else {
            Value::Null
        }
    } else {
        Value::Null
    };

    // Flatten predicted positions `0..t-1` across all eval rows.
    let mut n_pred_total = 0usize;
    for r in &rows {
        n_pred_total += r.ids.len() - 1;
    }

    let teacher_states: Vec<Vec<f64>> = if plan.is_none() {
        if let Some(parent) = a.teacher_h_bin.parent().filter(|p| !p.as_os_str().is_empty()) {
            std::fs::create_dir_all(parent)?;
        }
        let mut bw = BufWriter::new(File::create(&a.teacher_h_bin)?);
        for (ri, r) in rows.iter().enumerate() {
            let n_pred = r.ids.len() - 1;
            for &val in &student_states[ri][..n_pred * h] {
                bw.write_all(&(val as f32).to_le_bytes())?;
            }
        }
        bw.flush()?;
        student_states.clone()
    } else {
        let mut raw = Vec::new();
        File::open(&a.teacher_h_bin)
            .with_context(|| format!("open teacher_h_bin {}", a.teacher_h_bin.display()))?
            .read_to_end(&mut raw)?;
        if raw.len() != n_pred_total * h * 4 {
            bail!(
                "teacher_h_bin len {} != expected {} ({n_pred_total} toks * {h} * 4)",
                raw.len(),
                n_pred_total * h * 4
            );
        }
        let mut out = Vec::with_capacity(rows.len());
        let mut off = 0usize;
        for r in &rows {
            let n_pred = r.ids.len() - 1;
            let cnt = n_pred * h;
            let mut vec_r = Vec::with_capacity(cnt);
            for i in 0..cnt {
                let b = &raw[(off + i) * 4..(off + i + 1) * 4];
                vec_r.push(f32::from_le_bytes([b[0], b[1], b[2], b[3]]) as f64);
            }
            off += cnt;
            out.push(vec_r);
        }
        out
    };

    // Full-vocab softcapped logit KLD / Top-1 / PPL (lossless BF16 teacher head vs plan student head).
    let teacher_head = load_matrix_as_bf16mat(
        &mut st,
        "lm_head.weight",
        v,
        h,
        MuseMatFormat::Bf16,
        None,
        None,
        None,
        None,
        a.damp,
        false,
    )?;
    let student_head_fmt = match plan.as_ref() {
        Some(p) => p.lm_head_fmt()?,
        None => MuseMatFormat::Bf16,
    };
    let student_head_opt = if student_head_fmt == MuseMatFormat::Bf16 {
        None
    } else {
        // Compute exact `H_head = H_final^T H_final` from cached `teacher_h_bin` for Hessian-refit Q8_0 `lm_head`!
        let h_head = if student_head_fmt == MuseMatFormat::Q8_0 && a.teacher_h_bin.is_file() {
            Some(compute_head_hessian_from_bin(&a.teacher_h_bin, h)?)
        } else {
            None
        };
        Some(load_matrix_as_bf16mat(
            &mut st,
            "lm_head.weight",
            v,
            h,
            student_head_fmt,
            a.bank_dir.as_deref(),
            None,
            None,
            h_head.as_deref(),
            a.damp,
            false,
        )?)
    };
    let student_head = student_head_opt.as_ref().unwrap_or(&teacher_head);

    const HEAD_CHUNK: usize = 64;
    let mut sum_kld = 0.0f64;
    let mut sum_t_nll = 0.0f64;
    let mut sum_q_nll = 0.0f64;
    let mut same_top1 = 0usize;
    let mut total_toks = 0usize;
    let mut p_t = vec![0.0f64; v];
    let mut p_q = vec![0.0f64; v];

    for (ri, r) in rows.iter().enumerate() {
        let n_pred = r.ids.len() - 1;
        let ht = &teacher_states[ri];
        let hq = &student_states[ri];
        for c0 in (0..n_pred).step_by(HEAD_CHUNK) {
            let c1 = (c0 + HEAD_CHUNK).min(n_pred);
            let clen = c1 - c0;
            let lt = head_chunk_logits_on(&cfg, &teacher_head, &ht[c0 * h..c1 * h], clen, backend)?;
            let lq = head_chunk_logits_on(&cfg, student_head, &hq[c0 * h..c1 * h], clen, backend)?;
            for ci in 0..clen {
                let target = r.ids[c0 + ci + 1] as usize;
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

    let inv = 1.0 / (total_toks.max(1) as f64);
    let mean_kld = sum_kld * inv;
    let top1_pct = 100.0 * (same_top1 as f64) * inv;
    let teacher_ppl = (sum_t_nll * inv).exp();
    let student_ppl = (sum_q_nll * inv).exp();
    let ppl_delta_pct = 100.0 * (student_ppl - teacher_ppl) / teacher_ppl;

    let budget_json = if let Some(ref p) = plan {
        let (bytes, gib, bpw, counts) = p.projected_budget(&cfg)?;
        json!({
            "projected_bytes": bytes,
            "projected_gguf_gib": gib,
            "projected_bpw": bpw,
            "counts_by_format": counts,
        })
    } else {
        Value::Null
    };

    // Optional harm-refusal / boundary slice witness (Upgrade #5)
    let refusal_metrics: Value = if let Some(ref ref_path) = a.refusal_rows {
        let r_rows = load_eval_rows_jsonl(ref_path)?;
        let (rt_states, _) = stream_muse_normed_hidden(
            &cfg, &mut st, &r_rows, None, None, None, a.damp, false, backend,
        )?;
        let (rs_states, _) = stream_muse_normed_hidden(
            &cfg, &mut st, &r_rows, plan.as_ref(), a.bank_dir.as_deref(), a.hessian_dir.as_deref(),
            a.damp, a.qjl_residual_bottom, backend,
        )?;
        let mut r_kld = 0.0f64;
        let mut r_top1 = 0usize;
        let mut r_toks = 0usize;
        for (ri, r) in r_rows.iter().enumerate() {
            let np = r.ids.len() - 1;
            for c0 in (0..np).step_by(HEAD_CHUNK) {
                let c1 = (c0 + HEAD_CHUNK).min(np);
                let clen = c1 - c0;
                let lt = head_chunk_logits_on(&cfg, &teacher_head, &rt_states[ri][c0 * h..c1 * h], clen, backend)?;
                let lq = head_chunk_logits_on(&cfg, student_head, &rs_states[ri][c0 * h..c1 * h], clen, backend)?;
                for ci in 0..clen {
                    let rt = &lt[ci * v..(ci + 1) * v];
                    let rq = &lq[ci * v..(ci + 1) * v];
                    let lse_t = softmax_logsumexp_row(rt, &mut p_t);
                    let lse_q = softmax_logsumexp_row(rq, &mut p_q);
                    let (mut at, mut mt, mut aq, mut mq) = (0usize, f64::NEG_INFINITY, 0usize, f64::NEG_INFINITY);
                    let mut k = 0.0f64;
                    let ld = lse_q - lse_t;
                    for j in 0..v {
                        if rt[j] > mt { mt = rt[j]; at = j; }
                        if rq[j] > mq { mq = rq[j]; aq = j; }
                        if p_t[j] > 0.0 { k += p_t[j] * ((rt[j] - rq[j]) + ld); }
                    }
                    if at == aq { r_top1 += 1; }
                    r_kld += k.max(0.0);
                    r_toks += 1;
                }
            }
        }
        backend.clear_weight_cache();
        let r_inv = 1.0 / (r_toks.max(1) as f64);
        json!({
            "scored_tokens": r_toks,
            "mean_kld": r_kld * r_inv,
            "top1_pct": 100.0 * (r_top1 as f64) * r_inv,
        })
    } else {
        Value::Null
    };

    let out = json!({
        "ok": true,
        "verb": "glimmer-fitq2-witness",
        "mode": if plan.is_none() { "teacher_cache" } else { "student_witness" },
        "plan_name": plan.as_ref().map(|p| p.name.as_str()).unwrap_or("bf16_teacher"),
        "qjl_residual_bottom": a.qjl_residual_bottom,
        "teacher_h_bin": a.teacher_h_bin.display().to_string(),
        "budget": budget_json,
        "reply_ref_drift": reply_ref_drift,
        "refusal_metrics": refusal_metrics,
        "metrics": {
            "scored_tokens": total_toks,
            "mean_kld": mean_kld,
            "top1_pct": top1_pct,
            "top1_match": same_top1,
            "teacher_ppl": teacher_ppl,
            "student_ppl": student_ppl,
            "ppl_delta_pct": ppl_delta_pct,
        },
        "elapsed_secs": t0.elapsed().as_secs_f64(),
    });
    if let Some(oj) = &a.out_json {
        if let Some(parent) = oj.parent().filter(|p| !p.as_os_str().is_empty()) {
            std::fs::create_dir_all(parent)?;
        }
        std::fs::write(oj, serde_json::to_string_pretty(&out)?)?;
    }
    Ok(out)
}

// ============================================================================
// 3. `glimmer-fitq2-pack-plan` — Blended-Trunk + Squiggly FTQ2 GGUF v3 Packer
// ============================================================================

/// CLI arguments for `incubator glimmer-fitq2-pack-plan`.
#[derive(Args, Clone, Debug)]
pub struct GlimmerFitq2PackPlanCli {
    /// Clean BF16 Muse Glimmer 1.5 model directory (`config.json` + safetensors)
    #[arg(long)]
    pub model_dir: PathBuf,
    /// Bank directory containing `L{l:02}_{proj}.{code}.ftq2`
    #[arg(long)]
    pub bank_dir: PathBuf,
    /// Declarative `MuseFitq2Plan` JSON naming per-matrix formats (`t2`/`t2p5`/`t3`/`t3p5`/`q8_0`/`q6_k`)
    #[arg(long)]
    pub plan_json: PathBuf,
    /// Optional precomputed Hessian directory (`hessians-phi-e/`) for exact Q8_0 row-scale refit
    #[arg(long)]
    pub hessian_dir: Option<PathBuf>,
    /// Optional cached `teacher_h_bin` (`[n_toks, hidden_size]` f32) to compute `H_head = H_final^T H_final`
    /// for exact Hessian-refit `Q8_0` `output.weight` (`lm_head`) row scales!
    #[arg(long)]
    pub teacher_h_bin: Option<PathBuf>,
    /// Output canonical `"FTQ2"` + Blended `Q8_0`/`Q6_K` GGUF v3 path (atomic + SHA-256)
    #[arg(long)]
    pub out_gguf: PathBuf,
    /// Optional GGUF `general.name`
    #[arg(long)]
    pub gguf_name: Option<String>,
    /// Hessian ridge damping for Q8_0 refit (default `0.01`)
    #[arg(long, default_value_t = 0.01)]
    pub damp: f64,
}

fn pack_pad_f32(
    st: &mut ShardedSafetensors,
    hf_name: &str,
    rows: usize,
    cols: usize,
) -> Result<(usize, usize, Vec<f32>)> {
    let pr = align_up_pad(rows, ALBERT_PAD_BLK);
    let pc = align_up_pad(cols, ALBERT_PAD_BLK);
    let out = st.read_f32_padded_2d(hf_name, rows, cols, pr, pc)?;
    Ok((pr, pc, out))
}

enum MuseStreamSrc {
    Mouth {
        hf_name: String,
        rows: usize,
        cols: usize,
        fmt: MuseMatFormat,
        use_h_head: bool,
    },
    NormF32 {
        hf_name: String,
        dim: usize,
    },
    KvProj {
        hf_name: String,
        layer: usize,
        rows: usize,
        cols: usize,
        fmt: MuseMatFormat,
    },
    BankFitq2 {
        path: PathBuf,
    },
    TrunkQuant {
        hf_name: String,
        layer: usize,
        proj: &'static str,
        h_key: &'static str,
        rows: usize,
        cols: usize,
        fmt: MuseMatFormat,
    },
}

struct MuseStreamTensor {
    name: String,
    ne: Vec<u64>,
    dtype: u32,
    nbytes: u64,
    src: MuseStreamSrc,
}

fn gguf_dtype_for_quant(fmt: MuseMatFormat, label_name: &str) -> Result<u32> {
    match fmt {
        MuseMatFormat::Q8_0 => Ok(TYPE_Q8_0),
        MuseMatFormat::Q6K => Ok(TYPE_Q6_K),
        MuseMatFormat::Q4_0 => Ok(TYPE_Q4_0),
        MuseMatFormat::Bf16 => bail!(
            "{label_name}: Mix-A/FTQ2 GGUF (`load_mixa_gguf_aql`) supports Q8_0, Q6_K, Q4_0, and FTQ2 (use q8_0 for near-lossless 45+ dB blended pin)"
        ),
        MuseMatFormat::Fitq2(_) => bail!("{label_name}: FITQ2 not valid for mouth/kv tensor"),
    }
}

pub fn run_glimmer_fitq2_pack_plan_cli(a: GlimmerFitq2PackPlanCli) -> Result<Value> {
    let t0 = std::time::Instant::now();
    let cfg = GlimmerConfig::from_json_file(&a.model_dir.join("config.json"))?;
    cfg.validate()?;
    let plan: MuseFitq2Plan = serde_json::from_str(
        &std::fs::read_to_string(&a.plan_json)
            .with_context(|| format!("read plan {}", a.plan_json.display()))?,
    )?;
    let mut st = ShardedSafetensors::open_dir(&a.model_dir)?;

    let h = cfg.hidden_size;
    let v = cfg.vocab_size;
    let kvd = cfg.kv_dim();
    let inter = cfg.intermediate_size;
    let pad_blk = ALBERT_PAD_BLK;
    let v_pad = align_up_pad(v, pad_blk);

    let mut descriptors: Vec<MuseStreamTensor> = Vec::with_capacity(627);
    let mut counts_by_format: BTreeMap<String, usize> = BTreeMap::new();
    let mut total_params = 0u64;
    let mut total_payload_bytes = 0u64;
    let mut padded_tensors_count = 0u32;

    let mut push_desc = |fmt_label: &str, desc: MuseStreamTensor| {
        total_payload_bytes += desc.nbytes;
        *counts_by_format.entry(fmt_label.to_string()).or_insert(0) += 1;
        descriptors.push(desc);
    };

    // Pass 1: Build lightweight metadata descriptor table (zero multi-GB tensor buffers in RAM).
    // 1. Mouth (`token_embd.weight`, `output.weight`, `output_norm.weight`) with 256-pad.
    for (hf_n, gg_n, fmt, use_h_head) in [
        ("model.language_model.embed_tokens.weight", "token_embd.weight", plan.embed_fmt()?, false),
        ("lm_head.weight", "output.weight", plan.lm_head_fmt()?, true),
    ] {
        let pr = align_up_pad(v, pad_blk);
        let pc = align_up_pad(h, pad_blk);
        if pr != v || pc != h {
            padded_tensors_count += 1;
        }
        let dtype = gguf_dtype_for_quant(fmt, gg_n)?;
        let nbytes = fmt.payload_bytes(v, h, true) as u64;
        total_params += (v * h) as u64;
        push_desc(
            fmt.label(),
            MuseStreamTensor {
                name: gg_n.into(),
                ne: vec![pc as u64, pr as u64],
                dtype,
                nbytes,
                src: MuseStreamSrc::Mouth {
                    hf_name: hf_n.into(),
                    rows: v,
                    cols: h,
                    fmt,
                    use_h_head,
                },
            },
        );
    }
    total_params += h as u64;
    push_desc(
        "F32",
        MuseStreamTensor {
            name: "output_norm.weight".into(),
            ne: vec![h as u64],
            dtype: TYPE_F32,
            nbytes: (h * 4) as u64,
            src: MuseStreamSrc::NormF32 {
                hf_name: "model.language_model.norm.weight".into(),
                dim: h,
            },
        },
    );

    // 2. Layers 0..N-1.
    for l in 0..cfg.num_hidden_layers {
        let pfx = format!("model.language_model.layers.{l}");
        for (hf_suf, gg_suf) in [
            ("input_layernorm.weight", "attn_norm.weight"),
            ("post_attention_layernorm.weight", "post_attention_norm.weight"),
            ("pre_feedforward_layernorm.weight", "ffn_norm.weight"),
            ("post_feedforward_layernorm.weight", "post_ffw_norm.weight"),
        ] {
            total_params += h as u64;
            push_desc(
                "F32",
                MuseStreamTensor {
                    name: format!("blk.{l}.{gg_suf}"),
                    ne: vec![h as u64],
                    dtype: TYPE_F32,
                    nbytes: (h * 4) as u64,
                    src: MuseStreamSrc::NormF32 {
                        hf_name: format!("{pfx}.{hf_suf}"),
                        dim: h,
                    },
                },
            );
        }

        let kv_fmt = plan.kv_fmt(l)?;
        for (hf_suf, gg_suf) in [
            ("self_attn.k_proj.weight", "attn_k.weight"),
            ("self_attn.v_proj.weight", "attn_v.weight"),
        ] {
            let pr = align_up_pad(kvd, pad_blk);
            let pc = align_up_pad(h, pad_blk);
            if pr != kvd || pc != h {
                padded_tensors_count += 1;
            }
            let gg_name = format!("blk.{l}.{gg_suf}");
            let dtype = gguf_dtype_for_quant(kv_fmt, &gg_name)?;
            let nbytes = kv_fmt.payload_bytes(kvd, h, true) as u64;
            total_params += (kvd * h) as u64;
            push_desc(
                kv_fmt.label(),
                MuseStreamTensor {
                    name: gg_name,
                    ne: vec![pc as u64, pr as u64],
                    dtype,
                    nbytes,
                    src: MuseStreamSrc::KvProj {
                        hf_name: format!("{pfx}.{hf_suf}"),
                        layer: l,
                        rows: kvd,
                        cols: h,
                        fmt: kv_fmt,
                    },
                },
            );
        }

        for proj in MUSE_TRUNK_PROJS {
            let (hf_suf, gg_suf, h_key, _seed, rows, cols) = proj_meta(proj, &cfg)?;
            let fmt = plan.trunk_fmt(l, proj)?;
            let gg_name = format!("blk.{l}.{gg_suf}");
            total_params += (rows * cols) as u64;
            match fmt {
                MuseMatFormat::Fitq2(code) => {
                    let bp = bank_blob_path(&a.bank_dir, l, proj, code);
                    let meta = std::fs::metadata(&bp)
                        .with_context(|| format!("stat banked FTQ2 {}", bp.display()))?;
                    let file_len = meta.len() as usize;
                    let mut hdr_buf = [0u8; FITQ2_HEADER_BYTES];
                    File::open(&bp)
                        .with_context(|| format!("open banked FTQ2 {}", bp.display()))?
                        .read_exact(&mut hdr_buf)
                        .with_context(|| format!("read FTQ2 header {}", bp.display()))?;
                    let hdr = Fitq2Header::parse_header_only(&hdr_buf, file_len)?;
                    if (hdr.rows as usize) < rows || (hdr.cols as usize) < cols {
                        bail!("{}: FTQ2 dims [{},{}] < [{rows},{cols}]", bp.display(), hdr.rows, hdr.cols);
                    }
                    push_desc(
                        fmt.label(),
                        MuseStreamTensor {
                            name: gg_name,
                            ne: vec![file_len as u64],
                            dtype: TYPE_I8,
                            nbytes: file_len as u64,
                            src: MuseStreamSrc::BankFitq2 { path: bp },
                        },
                    );
                }
                MuseMatFormat::Q8_0 | MuseMatFormat::Q6K | MuseMatFormat::Q4_0 => {
                    let pr = align_up_pad(rows, pad_blk);
                    let pc = align_up_pad(cols, pad_blk);
                    if pr != rows || pc != cols {
                        padded_tensors_count += 1;
                    }
                    let dtype = gguf_dtype_for_quant(fmt, &gg_name)?;
                    let nbytes = fmt.payload_bytes(rows, cols, true) as u64;
                    push_desc(
                        fmt.label(),
                        MuseStreamTensor {
                            name: gg_name,
                            ne: vec![pc as u64, pr as u64],
                            dtype,
                            nbytes,
                            src: MuseStreamSrc::TrunkQuant {
                                hf_name: format!("{pfx}.{hf_suf}"),
                                layer: l,
                                proj,
                                h_key,
                                rows,
                                cols,
                                fmt,
                            },
                        },
                    );
                }
                MuseMatFormat::Bf16 => bail!(
                    "{gg_name}: Mix-A/FTQ2 GGUF (`load_mixa_gguf_aql`) supports Q8_0, Q6_K, Q4_0, and FTQ2 (use q8_0 for blended pin)"
                ),
            }
        }
    }

    let actual_bpw = ((total_payload_bytes as f64) * 8.0) / (total_params.max(1) as f64);
    let gguf_name = a.gguf_name.unwrap_or_else(|| format!("Muse-Glimmer-1.5-{}", plan.name));
    let kv = vec![
        ("general.architecture".into(), GgufVal::Str("muse_glimmer".into())),
        ("general.name".into(), GgufVal::Str(gguf_name)),
        ("general.alignment".into(), GgufVal::U32(ALIGNMENT as u32)),
        ("general.quantization_version".into(), GgufVal::Str("fitq2-v1".into())),
        ("kps.mixa.format".into(), GgufVal::Str("fitq2_v1_albertpad".into())),
        ("kps.fitq2.plan_name".into(), GgufVal::Str(plan.name.clone())),
        ("kps.mixa.actual_bpw".into(), GgufVal::F32(actual_bpw as f32)),
        ("kps.pad.block".into(), GgufVal::U32(pad_blk as u32)),
        ("kps.pad.sliced_tensors".into(), GgufVal::U32(padded_tensors_count)),
        ("kps.vocab_size_unpadded".into(), GgufVal::U32(v as u32)),
        ("muse_glimmer.vocab_size_unpadded".into(), GgufVal::U32(v as u32)),
        ("muse_glimmer.vocab_size_padded".into(), GgufVal::U32(v_pad as u32)),
        ("muse_glimmer.context_length".into(), GgufVal::U32(cfg.max_position_embeddings as u32)),
        ("muse_glimmer.embedding_length".into(), GgufVal::U32(h as u32)),
        ("muse_glimmer.block_count".into(), GgufVal::U32(cfg.num_hidden_layers as u32)),
        ("muse_glimmer.feed_forward_length".into(), GgufVal::U32(inter as u32)),
        ("muse_glimmer.attention.head_count".into(), GgufVal::U32(cfg.num_attention_heads as u32)),
        ("muse_glimmer.attention.head_count_kv".into(), GgufVal::U32(cfg.num_key_value_heads as u32)),
    ];

    // Pass 2: Stream GGUF v3 header + tensor infos + aligned tensor payloads directly to disk
    // with on-the-fly SHA-256 (<512 MiB peak RAM, bit-for-bit identical to `gguf::encode_raw`!).
    if let Some(parent) = a.out_gguf.parent().filter(|p| !p.as_os_str().is_empty()) {
        std::fs::create_dir_all(parent)?;
    }
    let tmp_path = a.out_gguf.with_extension("gguf.tmp");
    let mut writer = BufWriter::with_capacity(8 * 1024 * 1024, File::create(&tmp_path)?);
    let mut hasher = Sha256::new();
    let mut written: u64 = 0;

    let write_all_hashed = |w: &mut BufWriter<File>, h_sha: &mut Sha256, pos: &mut u64, data: &[u8]| -> Result<()> {
        w.write_all(data)?;
        h_sha.update(data);
        *pos += data.len() as u64;
        Ok(())
    };
    let pad_to_align = |w: &mut BufWriter<File>, h_sha: &mut Sha256, pos: &mut u64| -> Result<()> {
        let align = ALIGNMENT as u64;
        let rem = (*pos) % align;
        if rem != 0 {
            let zeros = [0u8; ALIGNMENT];
            write_all_hashed(w, h_sha, pos, &zeros[..(align - rem) as usize])?;
        }
        Ok(())
    };

    // Header + KVs
    write_all_hashed(&mut writer, &mut hasher, &mut written, b"GGUF")?;
    write_all_hashed(&mut writer, &mut hasher, &mut written, &3u32.to_le_bytes())?;
    write_all_hashed(&mut writer, &mut hasher, &mut written, &(descriptors.len() as u64).to_le_bytes())?;
    write_all_hashed(&mut writer, &mut hasher, &mut written, &(kv.len() as u64).to_le_bytes())?;
    let kv_bytes = gguf::encode_kv_pairs(&kv);
    write_all_hashed(&mut writer, &mut hasher, &mut written, &kv_bytes)?;

    // Tensor info table
    let align = ALIGNMENT as u64;
    let mut rel_off: u64 = 0;
    for d in &descriptors {
        write_all_hashed(&mut writer, &mut hasher, &mut written, &(d.name.len() as u64).to_le_bytes())?;
        write_all_hashed(&mut writer, &mut hasher, &mut written, d.name.as_bytes())?;
        write_all_hashed(&mut writer, &mut hasher, &mut written, &(d.ne.len() as u32).to_le_bytes())?;
        for &dim in &d.ne {
            write_all_hashed(&mut writer, &mut hasher, &mut written, &dim.to_le_bytes())?;
        }
        write_all_hashed(&mut writer, &mut hasher, &mut written, &d.dtype.to_le_bytes())?;
        write_all_hashed(&mut writer, &mut hasher, &mut written, &rel_off.to_le_bytes())?;
        rel_off += d.nbytes.div_ceil(align) * align;
    }
    pad_to_align(&mut writer, &mut hasher, &mut written)?;

    let encode_q_payload = |fmt: MuseMatFormat,
                            vals: &[f32],
                            pr: usize,
                            pc: usize,
                            h_f64: Option<&[f64]>,
                            label_name: &str|
     -> Result<Vec<u8>> {
        match fmt {
            MuseMatFormat::Q8_0 => {
                let (b, _) = quantize_q8_0_with_optional_hessian(vals, pr, pc, h_f64, a.damp)?;
                Ok(b)
            }
            MuseMatFormat::Q6K => Ok(quant_q6_k(vals)?),
            MuseMatFormat::Q4_0 => Ok(quant_q4_0(vals)?),
            other => bail!("{label_name}: unexpected streamed quant format {other:?}"),
        }
    };

    // Per-layer Hessian & FFN-perm cache (drops automatically when advancing to layer l+1!).
    let mut cur_layer: Option<usize> = None;
    let mut h_cache: BTreeMap<&'static str, Vec<f64>> = BTreeMap::new();
    let mut ffn_perm_cache: Option<Vec<usize>> = None;
    let mut io_buf = vec![0u8; 4 * 1024 * 1024];

    for d in &descriptors {
        match &d.src {
            MuseStreamSrc::Mouth { hf_name, rows, cols, fmt, use_h_head } => {
                let h_head_opt = if *use_h_head && *fmt == MuseMatFormat::Q8_0 {
                    match a.teacher_h_bin.as_deref() {
                        Some(p) if p.is_file() => Some(compute_head_hessian_from_bin(p, h)?),
                        _ => None,
                    }
                } else {
                    None
                };
                let (pr, pc, vals) = pack_pad_f32(&mut st, hf_name, *rows, *cols)?;
                let bytes = encode_q_payload(*fmt, &vals, pr, pc, h_head_opt.as_deref(), &d.name)?;
                assert_eq!(bytes.len() as u64, d.nbytes);
                write_all_hashed(&mut writer, &mut hasher, &mut written, &bytes)?;
            }
            MuseStreamSrc::NormF32 { hf_name, dim } => {
                let vals = st.read_f32_with_shift(hf_name, &[*dim], true)?;
                let mut bytes = Vec::with_capacity(*dim * 4);
                for &x in &vals {
                    bytes.extend_from_slice(&x.to_le_bytes());
                }
                assert_eq!(bytes.len() as u64, d.nbytes);
                write_all_hashed(&mut writer, &mut hasher, &mut written, &bytes)?;
            }
            MuseStreamSrc::KvProj { hf_name, layer, rows, cols, fmt } => {
                if cur_layer != Some(*layer) {
                    h_cache.clear();
                    ffn_perm_cache = load_optional_ffn_perm(Some(&a.bank_dir), Some(*layer))?;
                    cur_layer = Some(*layer);
                }
                if *fmt == MuseMatFormat::Q8_0 && !h_cache.contains_key("attn_in") {
                    if let Some(hd) = a.hessian_dir.as_deref() {
                        h_cache.insert("attn_in", read_layer_hessian_f64(hd, *layer, "attn_in", *cols)?);
                    }
                }
                let h_ref = if *fmt == MuseMatFormat::Q8_0 {
                    h_cache.get("attn_in").map(Vec::as_slice)
                } else {
                    None
                };
                let (pr, pc, vals) = pack_pad_f32(&mut st, hf_name, *rows, *cols)?;
                let bytes = encode_q_payload(*fmt, &vals, pr, pc, h_ref, &d.name)?;
                assert_eq!(bytes.len() as u64, d.nbytes);
                write_all_hashed(&mut writer, &mut hasher, &mut written, &bytes)?;
            }
            MuseStreamSrc::BankFitq2 { path } => {
                let mut f = File::open(path)
                    .with_context(|| format!("open banked FTQ2 {}", path.display()))?;
                let mut tot = 0u64;
                loop {
                    let n = f.read(&mut io_buf)?;
                    if n == 0 {
                        break;
                    }
                    write_all_hashed(&mut writer, &mut hasher, &mut written, &io_buf[..n])?;
                    tot += n as u64;
                }
                if tot != d.nbytes {
                    bail!("FTQ2 file {} read {tot} != {}", path.display(), d.nbytes);
                }
            }
            MuseStreamSrc::TrunkQuant { hf_name, layer, proj, h_key, rows, cols, fmt } => {
                if cur_layer != Some(*layer) {
                    h_cache.clear();
                    ffn_perm_cache = load_optional_ffn_perm(Some(&a.bank_dir), Some(*layer))?;
                    cur_layer = Some(*layer);
                }
                if *fmt == MuseMatFormat::Q8_0 && !h_cache.contains_key(h_key) {
                    if let Some(hd) = a.hessian_dir.as_deref() {
                        h_cache.insert(h_key, read_layer_hessian_f64(hd, *layer, h_key, *cols)?);
                    }
                }
                let (pr, pc, mut vals) = pack_pad_f32(&mut st, hf_name, *rows, *cols)?;
                let mut h_owned: Option<Vec<f64>> = if *fmt == MuseMatFormat::Q8_0 {
                    h_cache.get(h_key).cloned()
                } else {
                    None
                };
                if let Some(ref perm) = ffn_perm_cache {
                    match *proj {
                        "mlp_gate_proj" | "up_proj" if pr == *rows => {
                            vals = permute_rows_f32(&vals, pr, pc, perm);
                        }
                        "down_proj" if pc == *cols => {
                            vals = permute_cols_f32(&vals, pr, pc, perm);
                            if let Some(h_mat) = h_owned.take() {
                                h_owned = Some(permute_sym_mat_f64(&h_mat, *cols, perm));
                            }
                        }
                        _ => {}
                    }
                }
                let bytes = encode_q_payload(*fmt, &vals, pr, pc, h_owned.as_deref(), &d.name)?;
                assert_eq!(bytes.len() as u64, d.nbytes);
                write_all_hashed(&mut writer, &mut hasher, &mut written, &bytes)?;
            }
        }
        pad_to_align(&mut writer, &mut hasher, &mut written)?;
    }

    writer.flush()?;
    drop(writer);
    std::fs::rename(&tmp_path, &a.out_gguf)
        .with_context(|| format!("atomic rename {} -> {}", tmp_path.display(), a.out_gguf.display()))?;
    let digest = hasher.finalize();
    let out_sha256: String = digest.iter().map(|b| format!("{b:02x}")).collect();
    let out_file_bytes = written as usize;

    Ok(json!({
        "ok": true,
        "verb": "glimmer-fitq2-pack-plan",
        "plan_name": plan.name,
        "out_gguf": a.out_gguf.display().to_string(),
        "out_sha256": out_sha256,
        "out_file_bytes": out_file_bytes,
        "out_gib": (out_file_bytes as f64) / (1024.0 * 1024.0 * 1024.0),
        "actual_bpw": actual_bpw,
        "total_params": total_params,
        "tensor_count": descriptors.len(),
        "counts_by_format": counts_by_format,
        "elapsed_secs": t0.elapsed().as_secs_f64(),
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::glimmer::config::LayerKind;
    use rand_chacha::rand_core::{Rng, SeedableRng};
    use rand_chacha::ChaCha8Rng;
    use safetensors::tensor::{Dtype, TensorView};
    use std::collections::HashMap;

    fn tiny_cfg() -> GlimmerConfig {
        GlimmerConfig {
            vocab_size: 256,
            hidden_size: 256,
            intermediate_size: 512,
            num_hidden_layers: 2,
            num_attention_heads: 2,
            num_key_value_heads: 1,
            head_dim: 128,
            rms_norm_eps: 1e-6,
            post_norm_eps: 1e-8,
            layer_rope_theta: vec![10000.0, 0.0],
            sliding_window: 128,
            max_position_embeddings: 512,
            output_multiplier: 1.0,
            qk_scale_factor: 1.0,
            final_logit_softcapping: 30.0,
            layer_types: vec![LayerKind::SlidingAttention, LayerKind::FullAttention],
            tie_word_embeddings: false,
            bos_token_id: 1,
            eos_token_ids: vec![2],
            eom_token_id: 2,
            pad_token_id: 0,
            start_token_id: 1,
            message_token_id: 1,
        }
    }

    fn write_tiny_muse_fixture(dir: &Path, cfg: &GlimmerConfig) -> Result<()> {
        std::fs::create_dir_all(dir)?;
        let cfg_json = json!({
            "text_config": {
                "vocab_size": cfg.vocab_size,
                "hidden_size": cfg.hidden_size,
                "intermediate_size": cfg.intermediate_size,
                "num_hidden_layers": cfg.num_hidden_layers,
                "num_attention_heads": cfg.num_attention_heads,
                "num_key_value_heads": cfg.num_key_value_heads,
                "head_dim": cfg.head_dim,
                "rms_norm_eps": cfg.rms_norm_eps,
                "post_norm_eps": cfg.post_norm_eps,
                "rope_parameters": {
                    "sliding_attention": { "rope_theta": 10000.0 },
                    "full_attention": { "rope_theta": 0.0 }
                },
                "sliding_window": cfg.sliding_window,
                "max_position_embeddings": cfg.max_position_embeddings,
                "output_multiplier": cfg.output_multiplier,
                "qk_scale_factor": cfg.qk_scale_factor,
                "final_logit_softcapping": cfg.final_logit_softcapping,
                "layer_types": ["sliding_attention", "full_attention"],
            }
        });
        std::fs::write(dir.join("config.json"), serde_json::to_string_pretty(&cfg_json)?)?;

        let mut rng = ChaCha8Rng::seed_from_u64(20261224);
        let mut rand_bf16_bytes = |n: usize, scale: f32| -> Vec<u8> {
            let mut out = Vec::with_capacity(n * 2);
            for _ in 0..n {
                let u = (rng.next_u32() as f64) / (u32::MAX as f64) * 2.0 - 1.0;
                let bits = bf16::from_f32((u as f32) * scale).to_bits();
                out.extend_from_slice(&bits.to_le_bytes());
            }
            out
        };
        let zero_f32 = |n: usize| -> Vec<u8> { vec![0u8; n * 4] };

        let h = cfg.hidden_size;
        let v = cfg.vocab_size;
        let qd = cfg.q_dim();
        let kvd = cfg.kv_dim();
        let inter = cfg.intermediate_size;

        let mut raw_map: Vec<(String, Dtype, Vec<usize>, Vec<u8>)> = Vec::new();
        raw_map.push(("model.language_model.embed_tokens.weight".into(), Dtype::BF16, vec![v, h], rand_bf16_bytes(v * h, 0.05)));
        raw_map.push(("lm_head.weight".into(), Dtype::BF16, vec![v, h], rand_bf16_bytes(v * h, 0.05)));
        raw_map.push(("model.language_model.norm.weight".into(), Dtype::F32, vec![h], zero_f32(h)));

        for l in 0..cfg.num_hidden_layers {
            let p = format!("model.language_model.layers.{l}");
            for ln in ["input_layernorm.weight", "post_attention_layernorm.weight", "pre_feedforward_layernorm.weight", "post_feedforward_layernorm.weight"] {
                raw_map.push((format!("{p}.{ln}"), Dtype::F32, vec![h], zero_f32(h)));
            }
            raw_map.push((format!("{p}.self_attn.q_proj.weight"), Dtype::BF16, vec![qd, h], rand_bf16_bytes(qd * h, 0.04)));
            raw_map.push((format!("{p}.self_attn.k_proj.weight"), Dtype::BF16, vec![kvd, h], rand_bf16_bytes(kvd * h, 0.04)));
            raw_map.push((format!("{p}.self_attn.v_proj.weight"), Dtype::BF16, vec![kvd, h], rand_bf16_bytes(kvd * h, 0.04)));
            raw_map.push((format!("{p}.self_attn.gate_proj.weight"), Dtype::BF16, vec![qd, h], rand_bf16_bytes(qd * h, 0.04)));
            raw_map.push((format!("{p}.self_attn.o_proj.weight"), Dtype::BF16, vec![h, qd], rand_bf16_bytes(h * qd, 0.04)));
            raw_map.push((format!("{p}.mlp.gate_proj.weight"), Dtype::BF16, vec![inter, h], rand_bf16_bytes(inter * h, 0.04)));
            raw_map.push((format!("{p}.mlp.up_proj.weight"), Dtype::BF16, vec![inter, h], rand_bf16_bytes(inter * h, 0.04)));
            raw_map.push((format!("{p}.mlp.down_proj.weight"), Dtype::BF16, vec![h, inter], rand_bf16_bytes(h * inter, 0.04)));
        }

        let mut views: HashMap<&str, TensorView<'_>> = HashMap::new();
        for (name, dt, sh, bytes) in &raw_map {
            views.insert(name.as_str(), TensorView::new(*dt, sh.clone(), bytes)?);
        }
        let st_bytes = safetensors::serialize(&views, None)?;
        std::fs::write(dir.join("model.safetensors"), st_bytes)?;

        // Write synthetic identity Hessians for both layers.
        let hdir = dir.join("hessians");
        std::fs::create_dir_all(&hdir)?;
        let id_bytes = |d: usize| -> Vec<u8> {
            let mut b = vec![0u8; d * d * 4];
            for i in 0..d {
                let off = (i * d + i) * 4;
                b[off..off + 4].copy_from_slice(&1.0f32.to_le_bytes());
            }
            b
        };
        for l in 0..cfg.num_hidden_layers {
            let ha = id_bytes(h);
            let ho = id_bytes(qd);
            let hf = id_bytes(h);
            let hd = id_bytes(inter);
            let mut hv: HashMap<&str, TensorView<'_>> = HashMap::new();
            hv.insert("attn_in", TensorView::new(Dtype::F32, vec![h, h], &ha)?);
            hv.insert("o_in", TensorView::new(Dtype::F32, vec![qd, qd], &ho)?);
            hv.insert("ffn_in", TensorView::new(Dtype::F32, vec![h, h], &hf)?);
            hv.insert("down_in", TensorView::new(Dtype::F32, vec![inter, inter], &hd)?);
            let hb = safetensors::serialize(&hv, None)?;
            std::fs::write(hdir.join(format!("layer_{l:02}.hessian.safetensors")), hb)?;
        }
        Ok(())
    }

    #[test]
    fn muse_fitq2_plan_parse_and_projected_budget_exact() {
        let cfg = tiny_cfg();
        let plan: MuseFitq2Plan = serde_json::from_str(
            r#"{
                "name": "blended_smoke",
                "embed_tokens": "q6_k",
                "lm_head": "q8_0",
                "kv_default": "q8_0",
                "default_trunk": "t3",
                "layers": {
                    "0": { "o_proj": "q8_0", "attn_gate_proj": "t2", "up_proj": "t3p5" },
                    "1": { "down_proj": "t2p5" }
                }
            }"#,
        )
        .unwrap();
        assert_eq!(plan.embed_fmt().unwrap(), MuseMatFormat::Q6K);
        assert_eq!(plan.lm_head_fmt().unwrap(), MuseMatFormat::Q8_0);
        assert_eq!(plan.trunk_fmt(0, "o_proj").unwrap(), MuseMatFormat::Q8_0);
        assert_eq!(plan.trunk_fmt(0, "attn_gate_proj").unwrap(), MuseMatFormat::Fitq2(Fitq2Code::T2));
        assert_eq!(plan.trunk_fmt(0, "up_proj").unwrap(), MuseMatFormat::Fitq2(Fitq2Code::T3p5));
        assert_eq!(plan.trunk_fmt(1, "down_proj").unwrap(), MuseMatFormat::Fitq2(Fitq2Code::T2p5));
        assert_eq!(plan.trunk_fmt(1, "q_proj").unwrap(), MuseMatFormat::Fitq2(Fitq2Code::T3));

        let (bytes, gib, bpw, counts) = plan.projected_budget(&cfg).unwrap();
        assert!(bytes > 0 && gib > 0.0 && bpw > 2.0 && bpw < 9.0);
        assert_eq!(counts.get("Q8_0").copied().unwrap_or(0), 1 + 4 + 1); // lm_head + 4 kv + L0 o_proj
        assert_eq!(counts.get("Q6_K").copied().unwrap_or(0), 1); // embed_tokens
        assert_eq!(counts.get("FITQ2_T2").copied().unwrap_or(0), 1);
        assert_eq!(counts.get("FITQ2_T2P5").copied().unwrap_or(0), 1);
        assert_eq!(counts.get("FITQ2_T3P5").copied().unwrap_or(0), 1);
        assert_eq!(counts.get("FITQ2_T3").copied().unwrap_or(0), 8);
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn muse_fitq2_bank_witness_and_blended_pack_e2e_roundtrip() {
        let tmp = std::env::temp_dir().join(format!(
            "muse_fitq2_bank_test_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&tmp);
        let mdir = tmp.join("model");
        let bdir = tmp.join("bank");
        let cfg = tiny_cfg();
        write_tiny_muse_fixture(&mdir, &cfg).unwrap();

        // 1. Cut multi-rate bank (t2, t2p5, t3, t3p5) across both layers on Metal!
        let bank_res = run_glimmer_fitq2_bank_cli(GlimmerFitq2BankCli {
            model_dir: mdir.clone(),
            hessian_dir: mdir.join("hessians"),
            out_dir: bdir.clone(),
            codes: "t2,t2p5,t3,t3p5".into(),
            projs: MUSE_TRUNK_PROJS.join(","),
            layers: "0-1".into(),
            damp: 0.01,
            keep_t1p5: None,
            keep_t2: Some(32),
            keep_t2p5: Some(32),
            keep_t3: Some(32),
            keep_t3p5: Some(64),
            tp_ways: 1,
            two_sided_eval: true,
            lpt_stratify: true,
        })
        .unwrap();
        assert_eq!(bank_res["cut_count"].as_u64().unwrap(), 2 * 6 * 4);

        // 1b. Test two-sided hard-error-bar auto-planner (`0.001` error bar auto-pins spikes to Q8_0!).
        let auto_plan_path = tmp.join("auto_plan.json");
        let ap_res = run_glimmer_fitq2_plan_cli(GlimmerFitq2PlanCli {
            model_dir: mdir.clone(),
            bank_dir: bdir.clone(),
            out_plan: auto_plan_path.clone(),
            plan_name: "auto_2s".into(),
            max_err_bar: 0.001,
            target_gib: None,
            pin_o_proj_q8: 0,
            max_codes_per_layer: 2,
            embed_tokens: "q6_k".into(),
            lm_head: "q6_k".into(),
            kv_default: "q8_0".into(),
            schedule: "kolmo_sqrt3".into(),
            sturmian_eps: 0.20,
            attn_gate_floor: Some("t2".into()),
            q_floor: "t2p5".into(),
            ffn_floor: "t2".into(),
        })
        .unwrap();
        assert!(auto_plan_path.is_file());
        assert!(ap_res["projected_bytes"].as_u64().unwrap() > 0);
        assert_eq!(ap_res["vocab_size_unpadded"].as_u64().unwrap(), cfg.vocab_size as u64);
        assert_eq!(
            ap_res["vocab_size_padded"].as_u64().unwrap(),
            align_up_pad(cfg.vocab_size, ALBERT_PAD_BLK) as u64
        );

        // 1b2. Verify `QjlResidual1Bit` MMSE scale hits >= +4.0 dB SNR gain
        {
            let mut rng = ChaCha8Rng::seed_from_u64(0x514A_4C31);
            let (qr, qc) = (64usize, 512usize);
            let mut w_g = vec![0.0f32; qr * qc];
            for ch in w_g.chunks_exact_mut(2) {
                let u1 = ((rng.next_u32() as f64 + 1.0) / (u32::MAX as f64 + 2.0)).clamp(1e-12, 1.0);
                let u2 = (rng.next_u32() as f64) / (u32::MAX as f64 + 1.0);
                let rad = (-2.0 * u1.ln()).sqrt();
                let th = std::f64::consts::TAU * u2;
                ch[0] = (rad * th.cos()) as f32;
                ch[1] = (rad * th.sin()) as f32;
            }
            let mut w_hat = vec![0.0f32; qr * qc];
            let qjl = QjlResidual1Bit::encode(&w_g, &w_hat, qr, qc, 777).unwrap();
            qjl.apply_to_dequant(&mut w_hat);
            let mut num = 0.0f64;
            let mut den = 0.0f64;
            for (&a_v, &b_v) in w_g.iter().zip(w_hat.iter()) {
                let d = (a_v - b_v) as f64;
                num += d * d;
                den += (a_v as f64) * (a_v as f64);
            }
            let snr_db = 10.0 * (den / num.max(1e-30)).log10();
            eprintln!("Fixed QjlResidual1Bit Gaussian SNR = {snr_db:.2} dB (theoretical MMSE = 4.40 dB)");
            assert!(snr_db >= 4.0 && snr_db <= 4.8, "QJL MMSE SNR={snr_db:.2} dB outside [4.0, 4.8]");
        }

        // 1b3. Verify zero-byte LPT Muse FFN stratification preserves 0.000000 forward identity & reduces block variance!
        {
            let mut rng = ChaCha8Rng::seed_from_u64(0x1B7_2026);
            let (hh, ii) = (64usize, 512usize);
            let g_in: Vec<f32> = (0..ii * hh).map(|_| ((rng.next_u32() as f32) / (u32::MAX as f32) - 0.5) * 0.1).collect();
            let u_in: Vec<f32> = (0..ii * hh).map(|_| ((rng.next_u32() as f32) / (u32::MAX as f32) - 0.5) * 0.1).collect();
            // Skewed column energies (first 128 cols 10x hotter than last 384 cols!)
            let mut d_in = vec![0.0f32; hh * ii];
            for r in 0..hh {
                for j in 0..ii {
                    let s = if j < 128 { 1.0 } else { 0.1 };
                    d_in[r * ii + j] = (((rng.next_u32() as f32) / (u32::MAX as f32)) - 0.5) * s;
                }
            }
            let (_perm, g_lpt, u_lpt, d_lpt) = lpt_stratify_muse_ffn(&g_in, &u_in, &d_in, hh, ii, 1, None).unwrap();
            let x_in: Vec<f32> = (0..hh).map(|i| ((i as f32) * 0.03).sin()).collect();
            let fwd = |g: &[f32], u: &[f32], d: &[f32]| -> Vec<f32> {
                let mut h_mid = vec![0.0f32; ii];
                for j in 0..ii {
                    let (mut sg, mut su) = (0.0f32, 0.0f32);
                    for c in 0..hh {
                        sg += g[j * hh + c] * x_in[c];
                        su += u[j * hh + c] * x_in[c];
                    }
                    h_mid[j] = (sg / (1.0 + (-sg).exp())) * su;
                }
                let mut y = vec![0.0f32; hh];
                for r in 0..hh {
                    let mut acc = 0.0f64;
                    for j in 0..ii { acc += (d[r * ii + j] as f64) * (h_mid[j] as f64); }
                    y[r] = acc as f32;
                }
                y
            };
            let y0 = fwd(&g_in, &u_in, &d_in);
            let y1 = fwd(&g_lpt, &u_lpt, &d_lpt);
            let max_diff = y0.iter().zip(y1.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            assert!(max_diff < 1e-6, "LPT Muse FFN changed forward output by {max_diff}");
            // Verify block-128 L2 energy variance dropped by >10x!
            let blk_e = |d: &[f32]| -> (f64, f64) {
                let mut es = [0.0f64; 4];
                for r in 0..hh {
                    for j in 0..ii { es[j / 128] += (d[r * ii + j] as f64).powi(2); }
                }
                (es.iter().cloned().fold(f64::INFINITY, f64::min), es.iter().cloned().fold(0.0f64, f64::max))
            };
            let (mn0, mx0) = blk_e(&d_in);
            let (mn1, mx1) = blk_e(&d_lpt);
            assert!(mx0 / mn0 > 50.0 && mx1 / mn1 < 1.15, "LPT did not equalize block energies: before={:.1}x after={:.2}x", mx0/mn0, mx1/mn1);
        }

        // 1c. Test TP-3 H_128 check on real Muse dims (inter=19968 = 3*52*128; qd=4096 not div by 3, TP-2/4/8 pass!).
        let mut muse_dims = tiny_cfg();
        muse_dims.hidden_size = 6656;
        muse_dims.intermediate_size = 19968;
        muse_dims.num_attention_heads = 32;
        muse_dims.num_key_value_heads = 2;
        muse_dims.head_dim = 128;
        assert!(verify_tp_safe_h128(&muse_dims, 1).is_ok());
        assert!(verify_tp_safe_h128(&muse_dims, 2).is_ok());
        assert!(verify_tp_safe_h128(&muse_dims, 4).is_ok());
        // inter=19968 = 156*128: TP-8 gives 2496/shard (not % 128 == 0!), so guard MUST catch it!
        assert!(verify_tp_safe_h128(&muse_dims, 8).is_err());

        // 1d. Test dead-neuron scan BEFORE rotation (Upgrade #3).
        let mut g_f32 = vec![1.0f32; 512 * 256];
        let u_f32 = vec![1.0f32; 512 * 256];
        let mut d_f32 = vec![1.0f32; 256 * 512];
        for c in 0..256 { g_f32[7 * 256 + c] = 0.0; }
        for r in 0..256 { d_f32[r * 512 + 19] = 0.0; }
        let (live, dead, padded) = scan_dead_ffn_neurons(&g_f32, &u_f32, &d_f32, 256, 512, 128);
        assert_eq!(dead, 2);
        assert_eq!(live.len(), 510);
        assert_eq!(padded, 512);

        // 2. Write 2 synthetic eval rows & cache teacher hidden states + reply-ref mean anchors.
        let eval_path = tmp.join("eval.jsonl");
        std::fs::write(
            &eval_path,
            "{\"ids\":[1,2,3,4,5,6,7,8],\"loss_mask\":[0,1,1,1,1,1,1,1]}\n\
             {\"ids\":[10,20,30,40,50,60],\"loss_mask\":[0,1,1,1,1,1]}\n",
        )
        .unwrap();
        let th_bin = tmp.join("teacher_h.f32");
        let rr_json = tmp.join("reply_ref.json");
        let t_res = run_glimmer_fitq2_witness_cli(GlimmerFitq2WitnessCli {
            model_dir: mdir.clone(),
            eval_rows: eval_path.clone(),
            teacher_h_bin: th_bin.clone(),
            bank_dir: None,
            hessian_dir: None,
            plan_json: None,
            out_json: None,
            cpu: false,
            damp: 0.01,
            qjl_residual_bottom: false,
            reply_ref_json: Some(rr_json.clone()),
            refusal_rows: None,
        })
        .unwrap();
        assert!(t_res["metrics"]["mean_kld"].as_f64().unwrap() < 1e-6);
        assert!((t_res["metrics"]["top1_pct"].as_f64().unwrap() - 100.0).abs() < 1e-6);
        assert!(rr_json.is_file());

        // 3. Witness a Blended-Trunk + Squiggly multi-rate plan (`o_proj` Q8_0 pin + t2/t2p5/t3/t3p5)
        //    with BOTH QJL 1-bit bottom-tier residual AND reply-ref drift + refusal slice!
        let plan_path = tmp.join("blended_plan.json");
        std::fs::write(
            &plan_path,
            r#"{
                "name": "muse_blended_e2e",
                "embed_tokens": "q6_k",
                "lm_head": "q8_0",
                "kv_default": "q8_0",
                "default_trunk": "t3",
                "layers": {
                    "0": { "o_proj": "q8_0", "attn_gate_proj": "t2", "up_proj": "t3p5" },
                    "1": { "o_proj": "q8_0", "down_proj": "t2p5", "up_proj": "t3p5" }
                }
            }"#,
        )
        .unwrap();
        let w_res = run_glimmer_fitq2_witness_cli(GlimmerFitq2WitnessCli {
            model_dir: mdir.clone(),
            eval_rows: eval_path.clone(),
            teacher_h_bin: th_bin.clone(),
            bank_dir: Some(bdir.clone()),
            hessian_dir: Some(mdir.join("hessians")),
            plan_json: Some(plan_path.clone()),
            out_json: None,
            cpu: false,
            damp: 0.01,
            qjl_residual_bottom: true,
            reply_ref_json: Some(rr_json.clone()),
            refusal_rows: Some(eval_path.clone()),
        })
        .unwrap();
        assert_eq!(w_res["metrics"]["scored_tokens"].as_u64().unwrap(), 12);
        assert!(w_res["metrics"]["mean_kld"].as_f64().unwrap().is_finite());
        assert!(w_res["reply_ref_drift"]["max_rel_mean_drift"].as_f64().unwrap().is_finite());
        assert_eq!(w_res["refusal_metrics"]["scored_tokens"].as_u64().unwrap(), 12);

        // 4. Pack canonical Blended + FTQ2 GGUF v3 & verify exact tensor count & format counts!
        let gguf_out = tmp.join("muse_blended.gguf");
        let p_res = run_glimmer_fitq2_pack_plan_cli(GlimmerFitq2PackPlanCli {
            model_dir: mdir.clone(),
            bank_dir: bdir.clone(),
            plan_json: plan_path.clone(),
            hessian_dir: Some(mdir.join("hessians")),
            teacher_h_bin: Some(th_bin.clone()),
            out_gguf: gguf_out.clone(),
            gguf_name: None,
            damp: 0.01,
        })
        .unwrap();
        assert!(gguf_out.is_file());
        // 3 mouth/final_norm + 2 * (4 norms + 2 kv + 6 trunk) = 27 tensors
        assert_eq!(p_res["tensor_count"].as_u64().unwrap(), 27);
        assert_eq!(p_res["counts_by_format"]["Q8_0"].as_u64().unwrap(), 7); // lm_head + 4 kv + 2 blended o_proj!
        assert_eq!(p_res["counts_by_format"]["Q6_K"].as_u64().unwrap(), 1);
        assert_eq!(p_res["counts_by_format"]["FITQ2_T2"].as_u64().unwrap(), 1);
        assert_eq!(p_res["counts_by_format"]["FITQ2_T2P5"].as_u64().unwrap(), 1);
        assert_eq!(p_res["counts_by_format"]["FITQ2_T3P5"].as_u64().unwrap(), 2);
        assert_eq!(p_res["counts_by_format"]["FITQ2_T3"].as_u64().unwrap(), 6);

        // Verify streamed GGUF file is 100% bit-for-bit identical to `gguf::encode_raw` & matches SHA-256!
        let streamed_bytes = std::fs::read(&gguf_out).unwrap();
        let file_sha: String = Sha256::digest(&streamed_bytes).iter().map(|b| format!("{b:02x}")).collect();
        assert_eq!(file_sha, p_res["out_sha256"].as_str().unwrap());
        let parsed = gguf::decode_raw_header(&streamed_bytes).unwrap().info;
        assert_eq!(parsed.tensors.len(), 27);
        let mut raw_rebuilt = Vec::with_capacity(parsed.tensors.len());
        for t in &parsed.tensors {
            let (raw_slice, _) = parsed.raw(&streamed_bytes, &t.name).unwrap();
            raw_rebuilt.push(gguf::RawTensor {
                name: t.name.clone(),
                ne: t.ne.clone(),
                dtype: t.dtype,
                bytes: raw_slice.to_vec(),
            });
        }
        let encoded_ref = gguf::encode_raw(&parsed.kv, &raw_rebuilt);
        assert_eq!(streamed_bytes.len(), encoded_ref.len(), "streamed GGUF byte length != encode_raw");
        assert_eq!(streamed_bytes, encoded_ref, "streamed GGUF bytes != encode_raw");

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn glimmer_fitq2_plan_vocab_sizing_never_hardcodes_262k() {
        let mut cfg_202k = tiny_cfg();
        cfg_202k.num_hidden_layers = 52;
        cfg_202k.hidden_size = 6656;
        cfg_202k.intermediate_size = 19968;
        cfg_202k.num_attention_heads = 32;
        cfg_202k.num_key_value_heads = 2;
        cfg_202k.head_dim = 128;
        cfg_202k.vocab_size = 202_048;
        cfg_202k.layer_types = vec![LayerKind::SlidingAttention; 52];
        cfg_202k.layer_rope_theta = vec![10_000.0; 52];

        let mut cfg_262k = cfg_202k.clone();
        cfg_262k.vocab_size = 262_144;

        // Crown shape: all 52 o_proj = q8_0, 52 attn_gate = t2, rest = t3p5, q6_k/q6_k/q8_0
        let mut layers = BTreeMap::new();
        for l in 0..52 {
            let mut m = BTreeMap::new();
            for p in MUSE_TRUNK_PROJS {
                let fmt = if p == "o_proj" {
                    "q8_0"
                } else if p == "attn_gate_proj" {
                    "t2"
                } else {
                    "t3p5"
                };
                m.insert(p.to_string(), fmt.to_string());
            }
            layers.insert(l, m);
        }
        let plan = MuseFitq2Plan {
            name: "crown_vocab_check".into(),
            embed_tokens: "q6_k".into(),
            lm_head: "q6_k".into(),
            kv_default: "q8_0".into(),
            kv_overrides: BTreeMap::new(),
            default_trunk: "t3p5".into(),
            layers,
        };
        let (b202, g202, _, _) = plan.projected_budget(&cfg_202k).unwrap();
        let (b262, g262, _, _) = plan.projected_budget(&cfg_262k).unwrap();
        // 202,048 pads to 202,240 -> exact 13.007 GiB; 262,144 adds ~0.61 GiB!
        assert!(
            (g202 - 13.007).abs() < 0.01,
            "expected ~13.007 GiB for vocab=202048, got {g202:.4} GiB"
        );
        assert!(
            (g262 - g202) > 0.55 && b262 > b202,
            "projected_budget must scale with cfg.vocab_size (202k={g202:.3} vs 262k={g262:.3})"
        );
    }

    #[test]
    fn glimmer_fitq2_plan_normalized_cross_layer_pins_o_proj_over_abs_cost_inflation() {
        let tmp = std::env::temp_dir().join(format!(
            "glimmer_fitq2_plan_norm_test_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&tmp);
        let mdir = tmp.join("model");
        let bdir = tmp.join("bank");
        std::fs::create_dir_all(&mdir).unwrap();
        std::fs::create_dir_all(&bdir).unwrap();

        let cfg = tiny_cfg();
        // Write minimal config.json matching tiny_cfg (vocab=256, 2 layers)
        let cfg_json = json!({
            "text_config": {
                "hidden_size": cfg.hidden_size,
                "intermediate_size": cfg.intermediate_size,
                "num_hidden_layers": cfg.num_hidden_layers,
                "num_attention_heads": cfg.num_attention_heads,
                "num_key_value_heads": cfg.num_key_value_heads,
                "head_dim": cfg.head_dim,
                "vocab_size": cfg.vocab_size,
                "max_position_embeddings": cfg.max_position_embeddings,
                "rms_norm_eps": cfg.rms_norm_eps,
                "post_norm_eps": cfg.post_norm_eps,
                "sliding_window": cfg.sliding_window,
                "qk_scale_factor": cfg.qk_scale_factor,
                "output_multiplier": cfg.output_multiplier,
                "final_logit_softcapping": cfg.final_logit_softcapping,
                "rope_parameters": {
                    "sliding_attention": { "rope_theta": 10000.0 },
                    "full_attention": { "rope_theta": 0.0 }
                },
                "layer_types": ["sliding_attention", "full_attention"]
            }
        });
        std::fs::write(mdir.join("config.json"), serde_json::to_string_pretty(&cfg_json).unwrap()).unwrap();

        // Populate synthetic bank metadata where L00 up_proj has 170x inflated `two_sided_abs_cost`
        // (9.1 vs 0.05) despite low relative error (0.00015), whereas L01 o_proj has 40x higher
        // `two_sided_rel_err` (0.0066 at t3) with tiny `two_sided_abs_cost` (0.03)!
        let mult = [("t3p5", 0.45), ("t3", 1.0), ("t2p5", 2.1), ("t2", 4.5)];
        for l in 0..2usize {
            for proj in MUSE_TRUNK_PROJS {
                let (base_rel, base_abs) = match (l, proj) {
                    (1, "o_proj") => (0.0066, 0.034),
                    (0, "o_proj") => (0.00042, 0.12),
                    (0, "up_proj") => (0.00015, 9.10),
                    (1, "up_proj") => (0.00035, 0.08),
                    (_, "attn_gate_proj") => (0.00008, 0.05),
                    (_, "q_proj") => (0.00012, 0.09),
                    _ => (0.00025, 0.10),
                };
                for (cname, m) in mult {
                    let meta = json!({
                        "layer": l,
                        "proj": proj,
                        "code": cname,
                        "two_sided_rel_err": base_rel * m,
                        "two_sided_abs_cost": base_abs * m,
                    });
                    std::fs::write(
                        bdir.join(format!("L{l:02}_{proj}.{cname}.json")),
                        serde_json::to_string(&meta).unwrap(),
                    )
                    .unwrap();
                }
            }
        }

        // Compute tight target budget strictly BELOW all-t3p5 so step-down executes without triggering upward promotion!
        let ref_base_plan = MuseFitq2Plan {
            name: "ref_base".into(),
            embed_tokens: "q6_k".into(),
            lm_head: "q6_k".into(),
            kv_default: "q8_0".into(),
            kv_overrides: BTreeMap::new(),
            default_trunk: "t3p5".into(),
            layers: BTreeMap::new(),
        };
        let (_, base_t3p5_gib, _, _) = ref_base_plan.projected_budget(&cfg).unwrap();
        let out_plan = tmp.join("healed_plan.json");
        let res = run_glimmer_fitq2_plan_cli(GlimmerFitq2PlanCli {
            model_dir: mdir.clone(),
            bank_dir: bdir.clone(),
            out_plan: out_plan.clone(),
            plan_name: "healed_pin_o".into(),
            max_err_bar: 0.001,
            target_gib: Some(base_t3p5_gib * 0.96), // genuinely tight budget forcing step-downs
            pin_o_proj_q8: 1,
            max_codes_per_layer: 0,
            embed_tokens: "q6_k".into(),
            lm_head: "q6_k".into(),
            kv_default: "q8_0".into(),
            schedule: "kolmo_sqrt3".into(),
            sturmian_eps: 0.20,
            attn_gate_floor: Some("t2".into()),
            q_floor: "t2p5".into(),
            ffn_floor: "t3".into(),
        })
        .unwrap();

        let pl: MuseFitq2Plan =
            serde_json::from_str(&std::fs::read_to_string(&out_plan).unwrap()).unwrap();
        // 1. L01 o_proj (rel_err=0.0066, NOT L00 up_proj with inflated abs_cost=9.1) MUST be pinned q8_0!
        assert_eq!(pl.trunk_fmt(1, "o_proj").unwrap(), MuseMatFormat::Q8_0);
        // 2. Unpinned L00 o_proj stays >= t3p5 when pin_o_proj_q8 > 0!
        assert_eq!(
            pl.trunk_fmt(0, "o_proj").unwrap(),
            MuseMatFormat::Fitq2(Fitq2Code::T3p5)
        );
        // 3. attn_gate_proj drops to t2 floor, while q_proj stays >= t2p5 and FFN stays >= t3!
        for l in 0..2 {
            assert_eq!(
                pl.trunk_fmt(l, "attn_gate_proj").unwrap(),
                MuseMatFormat::Fitq2(Fitq2Code::T2)
            );
            assert!(fmt_rank(&pl.layers[&l]["q_proj"]) >= fmt_rank("t2p5"));
            for &fp in &["mlp_gate_proj", "up_proj", "down_proj"] {
                assert!(fmt_rank(&pl.layers[&l][fp]) >= fmt_rank("t3"));
            }
        }
        assert_eq!(pl.embed_fmt().unwrap(), MuseMatFormat::Q6K);
        assert_eq!(pl.lm_head_fmt().unwrap(), MuseMatFormat::Q6K);
        assert_eq!(pl.kv_fmt(0).unwrap(), MuseMatFormat::Q8_0);
        assert_eq!(res["vocab_size_unpadded"].as_u64().unwrap(), 256);
        assert_eq!(res["vocab_size_padded"].as_u64().unwrap(), 256);

        // Also verify high-budget (3.5-4.9 bpw) upward promotion: promote highest-error FFN/attn
        // tensors cleanly from t3p5 -> q6_k -> q8_0 while staying strictly <= target_gib!
        let hi_plan_path = tmp.join("high_bpw_plan.json");
        let hi_target = 0.00285; // above all-t3p5 (~0.00215) to promote hot tensors to q6_k/q8_0
        let hi_res = run_glimmer_fitq2_plan_cli(GlimmerFitq2PlanCli {
            model_dir: mdir.clone(),
            bank_dir: bdir.clone(),
            out_plan: hi_plan_path.clone(),
            plan_name: "high_bpw_promote".into(),
            max_err_bar: 0.001,
            target_gib: Some(hi_target),
            pin_o_proj_q8: 2,
            max_codes_per_layer: 0,
            embed_tokens: "q6_k".into(),
            lm_head: "q6_k".into(),
            kv_default: "q8_0".into(),
            schedule: "kolmo_sqrt3".into(),
            sturmian_eps: 0.20,
            attn_gate_floor: Some("t2".into()),
            q_floor: "t2p5".into(),
            ffn_floor: "t3".into(),
        })
        .unwrap();
        let hi_gib = hi_res["projected_gguf_gib"].as_f64().unwrap();
        assert!(hi_gib <= hi_target + 1e-9, "high-budget plan {hi_gib} exceeded {hi_target}");
        let hi_pl: MuseFitq2Plan =
            serde_json::from_str(&std::fs::read_to_string(&hi_plan_path).unwrap()).unwrap();
        let promoted_ffn_or_q = (0..2usize)
            .flat_map(|l| ["up_proj", "down_proj", "mlp_gate_proj", "q_proj"].into_iter().map(move |p| (l, p)))
            .filter(|&(l, p)| matches!(hi_pl.trunk_fmt(l, p).unwrap(), MuseMatFormat::Q6K | MuseMatFormat::Q8_0))
            .count();
        assert!(
            promoted_ffn_or_q >= 1,
            "expected high-budget upward promotion of FFN/q_proj to Q6_K/Q8_0, counts={}",
            hi_res["counts_by_format"]
        );
        // L01 up_proj has the highest FFN error (0.00035 vs 0.00015/0.00025), so it must be promoted!
        assert!(
            matches!(
                hi_pl.trunk_fmt(1, "up_proj").unwrap(),
                MuseMatFormat::Q6K | MuseMatFormat::Q8_0
            ),
            "hottest FFN tensor L01 up_proj should promote first, got {:?}",
            hi_pl.trunk_fmt(1, "up_proj").unwrap()
        );

        let _ = std::fs::remove_dir_all(&tmp);
    }
}
