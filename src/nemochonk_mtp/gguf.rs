// SPDX-License-Identifier: Apache-2.0
//! Clean-room GGUF v3 mmap loader for Mistral 5 NemoChonk-Nano's native 1-layer MTP (`blk.40`),
//! embedding/LM-head BF16 tables, optional `d2t` hot-vocabulary slicing, and `FM2E` packed `FITQ2` MoE experts.

use std::collections::BTreeMap;
use std::fs::File;
use std::path::Path;

use anyhow::{bail, Context, Result};
use half::{bf16, f16};
use memmap2::Mmap;
use safetensors::tensor::{Dtype as StDtype, TensorView};
use safetensors::SafeTensors;
use serde::{Deserialize, Serialize};

use crate::glimmer::body::{par_for, parallel_workers, Bf16Mat};
use crate::glimmer::fitq2::{dequant_q8_0_to_bf16_rows, Fitq2Matrix};
use crate::lora::gguf::{self, Info, Value, TYPE_BF16, TYPE_F16, TYPE_F32, TYPE_I8, TYPE_Q8_0};
use crate::nemochonk::D2tMap;

pub const FM2E_MAGIC: [u8; 4] = *b"FM2E";
pub const FM2E_HEADER_BYTES: usize = 16;
pub const FM2E_ENTRY_BYTES: usize = 32;

/// Architecture hyperparameters parsed dynamically from GGUF metadata + `blk.{mtp}` tensors.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct NemoChonkMtpConfig {
    pub dim: usize,
    pub n_trunk_blocks: usize,
    pub mtp_block_idx: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    pub vocab_size: usize,
    pub norm_eps: f64,
    pub dsa_topk: usize,
    pub n_experts: usize,
    pub top_k: usize,
    pub moe_latent_dim: usize,
    pub expert_hidden_dim: usize,
    pub shared_ffn_dim: usize,
    pub routed_scale: f64,
    pub clamp_scale: f64,
    pub router_bias_in_score_space: bool,
}

impl NemoChonkMtpConfig {
    /// Synthetic tiny config for unit tests and finite-difference gradient verification.
    pub fn tiny_for_test() -> Self {
        Self {
            dim: 32,
            n_trunk_blocks: 1,
            mtp_block_idx: 1,
            n_heads: 4,
            n_kv_heads: 1,
            head_dim: 8,
            vocab_size: 48,
            norm_eps: 1e-5,
            dsa_topk: 16,
            n_experts: 4,
            top_k: 2,
            moe_latent_dim: 16,
            expert_hidden_dim: 16,
            shared_ffn_dim: 32,
            routed_scale: 2.0,
            clamp_scale: 16.0,
            router_bias_in_score_space: true,
        }
    }

    #[inline]
    pub fn q_dim(&self) -> usize {
        self.n_heads * self.head_dim
    }

    #[inline]
    pub fn kv_dim(&self) -> usize {
        self.n_kv_heads * self.head_dim
    }
}

/// One 32-byte entry from an `FM2E` v1 packed MoE expert blob.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Fm2eEntry {
    pub byte_offset: u64,
    pub byte_len: u32,
    pub rows: u32,
    pub cols: u32,
    pub live_dim: u32,
    pub code_id: u8,
}

/// Parse and validate an `FM2E` v1 multi-expert container into per-expert byte slices.
pub fn parse_fm2e_entries(blob: &[u8], is_w1: bool) -> Result<Vec<Fm2eEntry>> {
    if blob.len() < FM2E_HEADER_BYTES || blob[0..4] != FM2E_MAGIC {
        bail!("expected FM2E magic header");
    }
    let ver = u32::from_le_bytes(blob[4..8].try_into().unwrap());
    let n_experts = u32::from_le_bytes(blob[8..12].try_into().unwrap()) as usize;
    if ver != 1 || n_experts == 0 {
        bail!("invalid FM2E version={ver} n_experts={n_experts}");
    }
    let hdr_end = FM2E_HEADER_BYTES
        .checked_add(
            n_experts
                .checked_mul(FM2E_ENTRY_BYTES)
                .context("FM2E header overflow")?,
        )
        .context("FM2E header end overflow")?;
    if blob.len() < hdr_end {
        bail!("FM2E blob truncated before entry table ({} < {hdr_end})", blob.len());
    }
    let mut out = Vec::with_capacity(n_experts);
    for e in 0..n_experts {
        let base = FM2E_HEADER_BYTES + e * FM2E_ENTRY_BYTES;
        let byte_offset = u64::from_le_bytes(blob[base..base + 8].try_into().unwrap());
        let byte_len = u32::from_le_bytes(blob[base + 8..base + 12].try_into().unwrap());
        let rows = u32::from_le_bytes(blob[base + 12..base + 16].try_into().unwrap());
        let cols = u32::from_le_bytes(blob[base + 16..base + 20].try_into().unwrap());
        let live_dim = u32::from_le_bytes(blob[base + 20..base + 24].try_into().unwrap());
        let code_id = blob[base + 24];
        let live_cap = if is_w1 { rows } else { cols };
        let end = (byte_offset as usize)
            .checked_add(byte_len as usize)
            .context("FM2E entry range overflow")?;
        if (byte_offset as usize) < hdr_end
            || (byte_offset & 31) != 0
            || end > blob.len()
            || code_id > 4
            || rows == 0
            || cols == 0
            || (rows & 15) != 0
            || (cols & 127) != 0
            || live_dim > live_cap
        {
            bail!(
                "invalid FM2E entry {e}: off={byte_offset} len={byte_len} shape={rows}x{cols} live={live_dim} code={code_id}"
            );
        }
        out.push(Fm2eEntry {
            byte_offset,
            byte_len,
            rows,
            cols,
            live_dim,
            code_id,
        });
    }
    Ok(out)
}

/// Canonical GGUF tensor suffixes for zero-overhead `blk.{L}` MTP override safetensors.
pub const OVERRIDE_TENSOR_NAMES: &[&str] = &[
    "nextn.eh_proj.weight",
    "nextn.enorm.weight",
    "nextn.hnorm.weight",
    "nextn.shared_head_norm.weight",
    "attn_norm.weight",
    "attn_q.weight",
    "attn_k.weight",
    "attn_v.weight",
    "attn_output.weight",
    "ffn_norm.weight",
    "ffn_pre_exp_norm.weight",
    "ffn_routed_norm.weight",
    "ffn_up_shexp.weight",
    "ffn_down_shexp.weight",
    "ffn_latent_down.weight",
    "ffn_latent_up.weight",
    "ffn_gate_inp.weight",
    "exp_probs_b.bias",
];

/// Full loaded weights for `blk.40` (native 1-layer MTP) plus shared embedding and LM head.
pub struct NemoChonkMtpWeights {
    pub cfg: NemoChonkMtpConfig,
    /// `[vocab_size, dim]` BF16 token embedding table (always full vocab for input lookup).
    pub token_embd: Bf16Mat,
    /// `[head_vocab, dim]` BF16 output head (full vocab, or sliced to `d2t.draft_vocab()`).
    pub output_weight: Bf16Mat,
    /// Optional hot-vocabulary `d2t` mapping (`output_weight.out_dim == d2t.draft_vocab()`).
    pub d2t: Option<D2tMap>,
    /// Dense linear matrices (`f32`, row-major `[rows, cols]`):
    pub eh_proj: Vec<f32>,         // [D, 2D]
    pub attn_q: Vec<f32>,          // [q_dim, D]
    pub attn_k: Vec<f32>,          // [kv_dim, D]
    pub attn_v: Vec<f32>,          // [kv_dim, D]
    pub attn_out: Vec<f32>,        // [D, q_dim]
    pub ffn_up_shexp: Vec<f32>,    // [H_sh, D]
    pub ffn_down_shexp: Vec<f32>,  // [D, H_sh]
    pub ffn_latent_down: Vec<f32>, // [L, D]
    pub ffn_latent_up: Vec<f32>,   // [D, L]
    /// 1D RMSNorm scales (`f32`).
    pub enorm: Vec<f32>,            // [D]
    pub hnorm: Vec<f32>,            // [D]
    pub shared_head_norm: Vec<f32>, // [D]
    pub attn_norm: Vec<f32>,        // [D]
    pub ffn_norm: Vec<f32>,         // [D]
    pub ffn_pre_exp_norm: Vec<f32>, // [D] (empty when non-shortcut MoE)
    pub ffn_routed_norm: Vec<f32>,  // [L]
    /// MoE router (`f32`).
    pub ffn_gate_inp: Vec<f32>, // [n_experts, D]
    pub exp_probs_b: Vec<f32>,  // [n_experts]
    /// Frozen routed experts: either packed `Fitq2Matrix` (production GGUF) or dense `f32` fallback.
    pub up_exps_fitq2: Vec<Fitq2Matrix>,
    pub down_exps_fitq2: Vec<Fitq2Matrix>,
    pub up_exps_f32: Vec<Vec<f32>>,
    pub down_exps_f32: Vec<Vec<f32>>,
}

impl NemoChonkMtpWeights {
    #[inline]
    pub fn has_shortcut_moe(&self) -> bool {
        !self.ffn_pre_exp_norm.is_empty()
    }

    #[inline]
    pub fn head_vocab(&self) -> usize {
        self.output_weight.out_dim
    }

    /// Slice `output_weight` down to the `K` hot rows specified by `d2t` (keeping `token_embd` full).
    pub fn apply_d2t(&mut self, d2t: D2tMap) -> Result<()> {
        if d2t.full_vocab != self.cfg.vocab_size {
            bail!(
                "d2t full_vocab {} != model vocab_size {}",
                d2t.full_vocab,
                self.cfg.vocab_size
            );
        }
        let sliced = d2t.slice_bf16_mat(&self.output_weight)?;
        self.output_weight = sliced;
        self.d2t = Some(d2t);
        Ok(())
    }

    #[inline]
    pub fn expert_up_matmul_t(&self, expert_id: usize, x: &[f64], t: usize) -> Vec<f64> {
        if !self.up_exps_fitq2.is_empty() {
            self.up_exps_fitq2[expert_id].matmul_t(x, t)
        } else {
            let w = &self.up_exps_f32[expert_id];
            let k = self.cfg.moe_latent_dim;
            let n = self.cfg.expert_hidden_dim;
            dense_f32_matmul_t(w, n, k, x, t)
        }
    }

    #[inline]
    pub fn expert_up_add_dx(&self, expert_id: usize, dy: &[f64], t: usize, dx: &mut [f64]) {
        if !self.up_exps_fitq2.is_empty() {
            self.up_exps_fitq2[expert_id].matmul_add_dx(dy, t, dx);
        } else {
            let w = &self.up_exps_f32[expert_id];
            let k = self.cfg.moe_latent_dim;
            let n = self.cfg.expert_hidden_dim;
            dense_f32_add_dx(w, n, k, dy, t, dx);
        }
    }

    #[inline]
    pub fn expert_down_matmul_t(&self, expert_id: usize, x: &[f64], t: usize) -> Vec<f64> {
        if !self.down_exps_fitq2.is_empty() {
            self.down_exps_fitq2[expert_id].matmul_t(x, t)
        } else {
            let w = &self.down_exps_f32[expert_id];
            let k = self.cfg.expert_hidden_dim;
            let n = self.cfg.moe_latent_dim;
            dense_f32_matmul_t(w, n, k, x, t)
        }
    }

    #[inline]
    pub fn expert_down_add_dx(&self, expert_id: usize, dy: &[f64], t: usize, dx: &mut [f64]) {
        if !self.down_exps_fitq2.is_empty() {
            self.down_exps_fitq2[expert_id].matmul_add_dx(dy, t, dx);
        } else {
            let w = &self.down_exps_f32[expert_id];
            let k = self.cfg.expert_hidden_dim;
            let n = self.cfg.moe_latent_dim;
            dense_f32_add_dx(w, n, k, dy, t, dx);
        }
    }
}

pub(crate) fn dense_f32_matmul_t(w: &[f32], rows: usize, cols: usize, x: &[f64], t: usize) -> Vec<f64> {
    let mut y = vec![0.0f64; t * rows];
    let work = t.saturating_mul(rows).saturating_mul(cols);
    let workers = parallel_workers(rows, work, 131_072).min(rows).max(1);
    if workers <= 1 {
        for m in 0..t {
            let xm = &x[m * cols..(m + 1) * cols];
            let ym = &mut y[m * rows..(m + 1) * rows];
            for r in 0..rows {
                let wr = &w[r * cols..(r + 1) * cols];
                let mut acc = 0.0f64;
                for c in 0..cols {
                    acc += xm[c] * wr[c] as f64;
                }
                ym[r] = acc;
            }
        }
        return y;
    }
    let y_addr = y.as_mut_ptr() as usize;
    let chunk = rows.div_ceil(workers);
    par_for(workers, |wi| {
        let r0 = wi * chunk;
        let r1 = (r0 + chunk).min(rows);
        for m in 0..t {
            let xm = &x[m * cols..(m + 1) * cols];
            for r in r0..r1 {
                let wr = &w[r * cols..(r + 1) * cols];
                let mut acc = 0.0f64;
                for c in 0..cols {
                    acc += xm[c] * wr[c] as f64;
                }
                unsafe {
                    *(y_addr as *mut f64).add(m * rows + r) = acc;
                }
            }
        }
    });
    y
}

pub(crate) fn dense_f32_add_dx(w: &[f32], rows: usize, cols: usize, dy: &[f64], t: usize, dx: &mut [f64]) {
    let work = t.saturating_mul(rows).saturating_mul(cols);
    let workers = parallel_workers(cols, work, 131_072).min(cols).max(1);
    if workers <= 1 {
        for m in 0..t {
            let dym = &dy[m * rows..(m + 1) * rows];
            let dxm = &mut dx[m * cols..(m + 1) * cols];
            for r in 0..rows {
                let g = dym[r];
                if g == 0.0 {
                    continue;
                }
                let wr = &w[r * cols..(r + 1) * cols];
                for c in 0..cols {
                    dxm[c] += g * wr[c] as f64;
                }
            }
        }
        return;
    }
    let dx_addr = dx.as_mut_ptr() as usize;
    let chunk = cols.div_ceil(workers);
    par_for(workers, |wi| {
        let c0 = wi * chunk;
        let c1 = (c0 + chunk).min(cols);
        for m in 0..t {
            let dym = &dy[m * rows..(m + 1) * rows];
            for r in 0..rows {
                let g = dym[r];
                if g == 0.0 {
                    continue;
                }
                let wr = &w[r * cols..(r + 1) * cols];
                for c in c0..c1 {
                    unsafe {
                        *(dx_addr as *mut f64).add(m * cols + c) += g * wr[c] as f64;
                    }
                }
            }
        }
    });
}

fn kv_usize(info: &Info, keys: &[&str], default: usize) -> usize {
    for k in keys {
        match info.get(k) {
            Some(Value::U32(v)) => return *v as usize,
            Some(Value::U64(v)) => return *v as usize,
            Some(Value::U32Array(arr)) if !arr.is_empty() => {
                return *arr.last().unwrap() as usize;
            }
            _ => {}
        }
    }
    default
}

fn kv_f64(info: &Info, keys: &[&str], default: f64) -> f64 {
    for k in keys {
        if let Some(Value::F32(v)) = info.get(k) {
            return *v as f64;
        }
    }
    default
}

fn read_tensor_f32_vec(bytes: &[u8], info: &Info, name: &str) -> Result<Vec<f32>> {
    let (raw, t) = info
        .raw(bytes, name)
        .with_context(|| format!("missing GGUF tensor {name}"))?;
    let n: usize = t
        .ne
        .iter()
        .try_fold(1usize, |acc, &d| {
            let du = usize::try_from(d).context("tensor dimension overflow")?;
            acc.checked_mul(du).context("tensor element count overflow")
        })?;
    let need_bytes = |elem_bytes: usize| -> Result<usize> {
        let need = n.checked_mul(elem_bytes).context("tensor byte size overflow")?;
        if raw.len() < need {
            bail!("tensor {name} truncated: {} bytes < expected {need}", raw.len());
        }
        Ok(need)
    };
    match t.dtype {
        TYPE_F32 => {
            need_bytes(4)?;
            Ok(raw
                .chunks_exact(4)
                .take(n)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect())
        }
        TYPE_BF16 => {
            need_bytes(2)?;
            Ok(raw
                .chunks_exact(2)
                .take(n)
                .map(|c| bf16::from_bits(u16::from_le_bytes([c[0], c[1]])).to_f32())
                .collect())
        }
        TYPE_F16 => {
            need_bytes(2)?;
            Ok(raw
                .chunks_exact(2)
                .take(n)
                .map(|c| f16::from_le_bytes([c[0], c[1]]).to_f32())
                .collect())
        }
        TYPE_Q8_0 => gguf::dequant_q8_0(raw, n).map_err(|e| anyhow::anyhow!("{name}: {e}")),
        other => bail!("unsupported dtype {other} for dense tensor {name}"),
    }
}

fn read_tensor_opt_f32_vec(bytes: &[u8], info: &Info, names: &[String]) -> Result<Vec<f32>> {
    for n in names {
        if info.tensor(n).is_some() {
            return read_tensor_f32_vec(bytes, info, n);
        }
    }
    Ok(Vec::new())
}

fn read_bf16_mat(bytes: &[u8], info: &Info, name: &str) -> Result<Bf16Mat> {
    let (raw, t) = info
        .raw(bytes, name)
        .with_context(|| format!("missing GGUF tensor {name}"))?;
    if t.ne.len() != 2 {
        bail!("tensor {name} expected 2D shape, got {:?}", t.ne);
    }
    let cols = usize::try_from(t.ne[0]).context("tensor cols overflow")?;
    let rows = usize::try_from(t.ne[1]).context("tensor rows overflow")?;
    if rows == 0 || cols == 0 {
        bail!("tensor {name} has zero dimension [{rows}, {cols}]");
    }
    let n = rows.checked_mul(cols).context("BF16 matrix element count overflow")?;
    let need_bytes = |elem_bytes: usize| -> Result<()> {
        let need = n.checked_mul(elem_bytes).context("BF16 matrix byte size overflow")?;
        if raw.len() < need {
            bail!("tensor {name} truncated: {} bytes < expected {need}", raw.len());
        }
        Ok(())
    };
    let bits = match t.dtype {
        TYPE_BF16 => {
            need_bytes(2)?;
            raw.chunks_exact(2)
                .take(n)
                .map(|c| u16::from_le_bytes([c[0], c[1]]))
                .collect()
        }
        TYPE_F16 => {
            need_bytes(2)?;
            raw.chunks_exact(2)
                .take(n)
                .map(|c| bf16::from_f32(f16::from_le_bytes([c[0], c[1]]).to_f32()).to_bits())
                .collect()
        }
        TYPE_F32 => {
            need_bytes(4)?;
            raw.chunks_exact(4)
                .take(n)
                .map(|c| bf16::from_f32(f32::from_le_bytes([c[0], c[1], c[2], c[3]])).to_bits())
                .collect()
        }
        TYPE_Q8_0 => dequant_q8_0_to_bf16_rows(raw, cols, rows)?,
        other => bail!("unsupported dtype {other} for BF16 matrix {name}"),
    };
    Ok(Bf16Mat::from_bf16(rows, cols, bits))
}

fn load_fm2e_experts(bytes: &[u8], info: &Info, name: &str, is_w1: bool) -> Result<(Vec<Fitq2Matrix>, usize, usize)> {
    let (raw, t) = info
        .raw(bytes, name)
        .with_context(|| format!("missing FM2E tensor {name}"))?;
    if t.dtype != TYPE_I8 {
        bail!("expected TYPE_I8 (24) FM2E container for {name}, got {}", t.dtype);
    }
    let entries = parse_fm2e_entries(raw, is_w1)?;
    let mut mats = Vec::with_capacity(entries.len());
    let mut max_rows = 0usize;
    let mut max_cols = 0usize;
    for (ei, ent) in entries.iter().enumerate() {
        let start = ent.byte_offset as usize;
        let end = start + ent.byte_len as usize;
        let l_rows = if is_w1 { ent.live_dim as usize } else { ent.rows as usize };
        let l_cols = if is_w1 { ent.cols as usize } else { ent.live_dim as usize };
        let mat = Fitq2Matrix::from_blob(raw[start..end].to_vec(), l_rows, l_cols)
            .with_context(|| format!("{name} expert {ei}"))?;
        max_rows = max_rows.max(l_rows);
        max_cols = max_cols.max(l_cols);
        mats.push(mat);
    }
    Ok((mats, max_rows, max_cols))
}

/// Zero-copy mmap loader for `NemoChonk-Nano` `FITQ2` GGUF v3 (`blk.40` native MTP + shared heads).
pub fn load_mtp_weights_from_gguf(gguf_path: &Path) -> Result<NemoChonkMtpWeights> {
    let f = File::open(gguf_path).with_context(|| format!("open {}", gguf_path.display()))?;
    let mmap = unsafe { Mmap::map(&f) }.with_context(|| format!("mmap {}", gguf_path.display()))?;
    let info = gguf::decode_any(&mmap).with_context(|| format!("parse GGUF {}", gguf_path.display()))?;

    let arch = info.get_str("general.architecture").unwrap_or("nemochonk");
    if arch != "nemochonk" {
        bail!("expected general.architecture='nemochonk', got '{arch}'");
    }
    let total_blocks = kv_usize(&info, &["nemochonk.block_count"], 41);
    let n_mtp = kv_usize(&info, &["nemochonk.nextn_predict_layers"], 0);
    if n_mtp == 0 || total_blocks < n_mtp {
        bail!("GGUF has no native MTP block (block_count={total_blocks}, nextn_predict_layers={n_mtp})");
    }
    let n_trunk_blocks = total_blocks - n_mtp;
    let mtp_block_idx = n_trunk_blocks;
    let p = format!("blk.{mtp_block_idx}.");

    let token_embd = read_bf16_mat(&mmap, &info, "token_embd.weight")?;
    let vocab_size = token_embd.out_dim;
    let dim = token_embd.in_dim;
    if dim == 0 || vocab_size == 0 {
        bail!("invalid token_embd shape [{vocab_size}, {dim}]");
    }
    let output_weight = if info.tensor("output.weight").is_some() {
        let ow = read_bf16_mat(&mmap, &info, "output.weight")?;
        if ow.out_dim != vocab_size || ow.in_dim != dim {
            bail!(
                "output.weight shape [{}, {}] != token_embd [{vocab_size}, {dim}]",
                ow.out_dim,
                ow.in_dim
            );
        }
        ow
    } else {
        Bf16Mat::from_bf16(token_embd.out_dim, token_embd.in_dim, token_embd.data.to_vec())
    };

    let eh_proj = read_tensor_f32_vec(&mmap, &info, &format!("{p}nextn.eh_proj.weight"))?;
    let attn_q = read_tensor_f32_vec(&mmap, &info, &format!("{p}attn_q.weight"))?;
    let attn_k = read_tensor_f32_vec(&mmap, &info, &format!("{p}attn_k.weight"))?;
    let attn_v = read_tensor_f32_vec(&mmap, &info, &format!("{p}attn_v.weight"))?;
    let attn_out = read_tensor_f32_vec(&mmap, &info, &format!("{p}attn_output.weight"))?;
    let ffn_up_shexp = read_tensor_f32_vec(&mmap, &info, &format!("{p}ffn_up_shexp.weight"))?;
    let ffn_down_shexp = read_tensor_f32_vec(&mmap, &info, &format!("{p}ffn_down_shexp.weight"))?;
    let ffn_latent_down = read_tensor_f32_vec(&mmap, &info, &format!("{p}ffn_latent_down.weight"))?;
    let ffn_latent_up = read_tensor_f32_vec(&mmap, &info, &format!("{p}ffn_latent_up.weight"))?;

    let enorm = read_tensor_f32_vec(&mmap, &info, &format!("{p}nextn.enorm.weight"))?;
    let hnorm = read_tensor_f32_vec(&mmap, &info, &format!("{p}nextn.hnorm.weight"))?;
    let shared_head_norm = read_tensor_f32_vec(&mmap, &info, &format!("{p}nextn.shared_head_norm.weight"))?;
    let attn_norm = read_tensor_f32_vec(&mmap, &info, &format!("{p}attn_norm.weight"))?;
    let ffn_norm = read_tensor_f32_vec(&mmap, &info, &format!("{p}ffn_norm.weight"))?;
    let ffn_pre_exp_norm = read_tensor_opt_f32_vec(&mmap, &info, &[format!("{p}ffn_pre_exp_norm.weight")])?;
    let ffn_routed_norm = read_tensor_f32_vec(&mmap, &info, &format!("{p}ffn_routed_norm.weight"))?;

    let ffn_gate_inp = read_tensor_f32_vec(&mmap, &info, &format!("{p}ffn_gate_inp.weight"))?;
    let n_experts = kv_usize(&info, &["nemochonk.expert_count"], 512);
    let mut exp_probs_b = read_tensor_opt_f32_vec(
        &mmap,
        &info,
        &[
            format!("{p}exp_probs_b.bias"),
            format!("{p}ffn_exp_probs_b.bias"),
            format!("{p}exp_probs_b"),
            format!("{p}ffn_exp_probs_b"),
        ],
    )?;
    if exp_probs_b.is_empty() {
        exp_probs_b = vec![0.0f32; n_experts];
    }

    let (up_exps_fitq2, exp_h, lat_dim) = load_fm2e_experts(&mmap, &info, &format!("{p}ffn_up_exps.weight"), true)?;
    let (down_exps_fitq2, _dl, _dh) = load_fm2e_experts(&mmap, &info, &format!("{p}ffn_down_exps.weight"), false)?;
    if up_exps_fitq2.len() != down_exps_fitq2.len() {
        bail!("FM2E expert count mismatch up={} down={}", up_exps_fitq2.len(), down_exps_fitq2.len());
    }
    let n_exps_loaded = up_exps_fitq2.len();
    if exp_probs_b.len() != n_exps_loaded {
        bail!("exp_probs_b len {} != expert count {n_exps_loaded}", exp_probs_b.len());
    }
    for (ei, (up, dn)) in up_exps_fitq2.iter().zip(down_exps_fitq2.iter()).enumerate() {
        if up.logical_cols != lat_dim || dn.logical_rows != lat_dim || up.logical_rows != dn.logical_cols {
            bail!(
                "FM2E expert {ei} dim mismatch: up=[{}, {}] down=[{}, {}] lat_dim={lat_dim}",
                up.logical_rows,
                up.logical_cols,
                dn.logical_rows,
                dn.logical_cols
            );
        }
    }

    let n_heads = kv_usize(&info, &["nemochonk.attention.head_count"], 16);
    let head_dim = kv_usize(&info, &["nemochonk.attention.key_length"], 256);
    let n_kv_heads = kv_usize(&info, &["nemochonk.attention.head_count_kv"], 1);
    if n_heads == 0 || n_kv_heads == 0 || head_dim == 0 || !n_heads.is_multiple_of(n_kv_heads) {
        bail!("invalid attention head config: n_heads={n_heads} n_kv_heads={n_kv_heads} head_dim={head_dim}");
    }
    let q_dim = n_heads.checked_mul(head_dim).context("q_dim overflow")?;
    let kv_dim = n_kv_heads.checked_mul(head_dim).context("kv_dim overflow")?;
    if ffn_up_shexp.is_empty() || !ffn_up_shexp.len().is_multiple_of(dim) {
        bail!("ffn_up_shexp len {} not a positive multiple of dim {dim}", ffn_up_shexp.len());
    }
    let shared_ffn_dim = ffn_up_shexp.len() / dim;
    let check_len = |label: &str, got: usize, expected: usize| -> Result<()> {
        if got != expected {
            bail!("{p}{label} length {got} != expected {expected}");
        }
        Ok(())
    };
    check_len("nextn.eh_proj.weight", eh_proj.len(), dim.checked_mul(2 * dim).context("eh_proj size overflow")?)?;
    check_len("attn_q.weight", attn_q.len(), q_dim.checked_mul(dim).context("attn_q size overflow")?)?;
    check_len("attn_k.weight", attn_k.len(), kv_dim.checked_mul(dim).context("attn_k size overflow")?)?;
    check_len("attn_v.weight", attn_v.len(), kv_dim.checked_mul(dim).context("attn_v size overflow")?)?;
    check_len("attn_output.weight", attn_out.len(), dim.checked_mul(q_dim).context("attn_out size overflow")?)?;
    check_len("ffn_down_shexp.weight", ffn_down_shexp.len(), dim.checked_mul(shared_ffn_dim).context("ffn_down_shexp size overflow")?)?;
    check_len("ffn_latent_down.weight", ffn_latent_down.len(), lat_dim.checked_mul(dim).context("ffn_latent_down size overflow")?)?;
    check_len("ffn_latent_up.weight", ffn_latent_up.len(), dim.checked_mul(lat_dim).context("ffn_latent_up size overflow")?)?;
    check_len("ffn_gate_inp.weight", ffn_gate_inp.len(), n_exps_loaded.checked_mul(dim).context("ffn_gate_inp size overflow")?)?;
    check_len("nextn.enorm.weight", enorm.len(), dim)?;
    check_len("nextn.hnorm.weight", hnorm.len(), dim)?;
    check_len("nextn.shared_head_norm.weight", shared_head_norm.len(), dim)?;
    check_len("attn_norm.weight", attn_norm.len(), dim)?;
    check_len("ffn_norm.weight", ffn_norm.len(), dim)?;
    if !ffn_pre_exp_norm.is_empty() {
        check_len("ffn_pre_exp_norm.weight", ffn_pre_exp_norm.len(), dim)?;
    }
    check_len("ffn_routed_norm.weight", ffn_routed_norm.len(), lat_dim)?;
    let router_bias_in_score_space = info
        .get_str("nemochonk.router_bias_space")
        .map(|s| s != "logit")
        .unwrap_or(true);

    let cfg = NemoChonkMtpConfig {
        dim,
        n_trunk_blocks,
        mtp_block_idx,
        n_heads,
        n_kv_heads,
        head_dim,
        vocab_size,
        norm_eps: kv_f64(&info, &["nemochonk.attention.layer_norm_rms_epsilon"], 1e-5),
        dsa_topk: kv_usize(&info, &["nemochonk.attention.indexer.top_k", "nemochonk.indexer.top_k"], 2048),
        n_experts: up_exps_fitq2.len(),
        top_k: kv_usize(&info, &["nemochonk.expert_used_count"], 10),
        moe_latent_dim: lat_dim,
        expert_hidden_dim: exp_h,
        shared_ffn_dim,
        routed_scale: kv_f64(&info, &["nemochonk.expert_weights_scale"], 3.16),
        clamp_scale: kv_f64(&info, &["nemochonk.ffn_activation_clamp"], 16.0),
        router_bias_in_score_space,
    };

    Ok(NemoChonkMtpWeights {
        cfg,
        token_embd,
        output_weight,
        d2t: None,
        eh_proj,
        attn_q,
        attn_k,
        attn_v,
        attn_out,
        ffn_up_shexp,
        ffn_down_shexp,
        ffn_latent_down,
        ffn_latent_up,
        enorm,
        hnorm,
        shared_head_norm,
        attn_norm,
        ffn_norm,
        ffn_pre_exp_norm,
        ffn_routed_norm,
        ffn_gate_inp,
        exp_probs_b,
        up_exps_fitq2,
        down_exps_fitq2,
        up_exps_f32: Vec::new(),
        down_exps_f32: Vec::new(),
    })
}

/// Export merged zero-overhead `blk.{L}` MTP override weights as `F32` or `BF16` safetensors.
/// Key format: `blk.{mtp_block_idx}.{suffix}` (exact GGUF tensor names for `annul --mtp-override`).
pub fn save_override_safetensors(
    path: &Path,
    weights: &NemoChonkMtpWeights,
    as_bf16: bool,
) -> Result<()> {
    let c = &weights.cfg;
    let p = format!("blk.{}.", c.mtp_block_idx);
    let q_dim = c.q_dim();
    let kv_dim = c.kv_dim();
    let mut owned_bytes: Vec<(String, Vec<usize>, StDtype, Vec<u8>)> = Vec::new();
    let mut push = |suffix: &str, shape: Vec<usize>, vals: &[f32], allow_bf16: bool| {
        if vals.is_empty() {
            return;
        }
        let name = format!("{p}{suffix}");
        if allow_bf16 && as_bf16 {
            let mut b = Vec::with_capacity(vals.len() * 2);
            for &v in vals {
                b.extend_from_slice(&bf16::from_f32(v).to_bits().to_le_bytes());
            }
            owned_bytes.push((name, shape, StDtype::BF16, b));
        } else {
            let mut b = Vec::with_capacity(vals.len() * 4);
            for &v in vals {
                b.extend_from_slice(&v.to_le_bytes());
            }
            owned_bytes.push((name, shape, StDtype::F32, b));
        }
    };

    push("nextn.eh_proj.weight", vec![c.dim, 2 * c.dim], &weights.eh_proj, true);
    push("attn_q.weight", vec![q_dim, c.dim], &weights.attn_q, true);
    push("attn_k.weight", vec![kv_dim, c.dim], &weights.attn_k, true);
    push("attn_v.weight", vec![kv_dim, c.dim], &weights.attn_v, true);
    push("attn_output.weight", vec![c.dim, q_dim], &weights.attn_out, true);
    push("ffn_up_shexp.weight", vec![c.shared_ffn_dim, c.dim], &weights.ffn_up_shexp, true);
    push("ffn_down_shexp.weight", vec![c.dim, c.shared_ffn_dim], &weights.ffn_down_shexp, true);
    push("ffn_latent_down.weight", vec![c.moe_latent_dim, c.dim], &weights.ffn_latent_down, true);
    push("ffn_latent_up.weight", vec![c.dim, c.moe_latent_dim], &weights.ffn_latent_up, true);
    // Keep 1D norms and router bias strictly F32.
    push("nextn.enorm.weight", vec![c.dim], &weights.enorm, false);
    push("nextn.hnorm.weight", vec![c.dim], &weights.hnorm, false);
    push("nextn.shared_head_norm.weight", vec![c.dim], &weights.shared_head_norm, false);
    push("attn_norm.weight", vec![c.dim], &weights.attn_norm, false);
    push("ffn_norm.weight", vec![c.dim], &weights.ffn_norm, false);
    push("ffn_pre_exp_norm.weight", vec![c.dim], &weights.ffn_pre_exp_norm, false);
    push("ffn_routed_norm.weight", vec![c.moe_latent_dim], &weights.ffn_routed_norm, false);
    push("ffn_gate_inp.weight", vec![c.n_experts, c.dim], &weights.ffn_gate_inp, false);
    push("exp_probs_b.bias", vec![c.n_experts], &weights.exp_probs_b, false);

    let mut views: BTreeMap<String, TensorView<'_>> = BTreeMap::new();
    for (name, shape, dt, bytes) in &owned_bytes {
        views.insert(name.clone(), TensorView::new(*dt, shape.clone(), bytes)?);
    }
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
    }
    let meta = std::collections::HashMap::from([
        ("architecture".to_string(), "nemochonk-mtp".to_string()),
        ("mtp_block_idx".to_string(), c.mtp_block_idx.to_string()),
        ("format".to_string(), "blk_mtp_override_v1".to_string()),
    ]);
    safetensors::serialize_to_file(&views, Some(meta), path)
        .with_context(|| format!("write {}", path.display()))?;
    Ok(())
}

/// Apply an exported `blk.{L}` MTP override safetensors file onto loaded base weights.
pub fn load_override_safetensors(path: &Path, weights: &mut NemoChonkMtpWeights) -> Result<usize> {
    let raw = std::fs::read(path).with_context(|| format!("read {}", path.display()))?;
    let st = SafeTensors::deserialize(&raw).with_context(|| format!("parse {}", path.display()))?;
    let p = format!("blk.{}.", weights.cfg.mtp_block_idx);
    let mut loaded = 0usize;

    let read_into = |suffix: &str, dst: &mut [f32]| -> Result<bool> {
        let name = format!("{p}{suffix}");
        let Ok(tv) = st.tensor(&name) else {
            return Ok(false);
        };
        let vals: Vec<f32> = match tv.dtype() {
            StDtype::F32 => tv
                .data()
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect(),
            StDtype::BF16 => tv
                .data()
                .chunks_exact(2)
                .map(|c| bf16::from_bits(u16::from_le_bytes([c[0], c[1]])).to_f32())
                .collect(),
            other => bail!("unsupported override dtype {other:?} for {name}"),
        };
        if vals.len() != dst.len() {
            bail!("override shape mismatch for {name}: got {} expected {}", vals.len(), dst.len());
        }
        dst.copy_from_slice(&vals);
        Ok(true)
    };

    for (suf, dst) in [
        ("nextn.eh_proj.weight", weights.eh_proj.as_mut_slice()),
        ("attn_q.weight", weights.attn_q.as_mut_slice()),
        ("attn_k.weight", weights.attn_k.as_mut_slice()),
        ("attn_v.weight", weights.attn_v.as_mut_slice()),
        ("attn_output.weight", weights.attn_out.as_mut_slice()),
        ("ffn_up_shexp.weight", weights.ffn_up_shexp.as_mut_slice()),
        ("ffn_down_shexp.weight", weights.ffn_down_shexp.as_mut_slice()),
        ("ffn_latent_down.weight", weights.ffn_latent_down.as_mut_slice()),
        ("ffn_latent_up.weight", weights.ffn_latent_up.as_mut_slice()),
        ("nextn.enorm.weight", weights.enorm.as_mut_slice()),
        ("nextn.hnorm.weight", weights.hnorm.as_mut_slice()),
        ("nextn.shared_head_norm.weight", weights.shared_head_norm.as_mut_slice()),
        ("attn_norm.weight", weights.attn_norm.as_mut_slice()),
        ("ffn_norm.weight", weights.ffn_norm.as_mut_slice()),
        ("ffn_pre_exp_norm.weight", weights.ffn_pre_exp_norm.as_mut_slice()),
        ("ffn_routed_norm.weight", weights.ffn_routed_norm.as_mut_slice()),
        ("ffn_gate_inp.weight", weights.ffn_gate_inp.as_mut_slice()),
        ("exp_probs_b.bias", weights.exp_probs_b.as_mut_slice()),
    ] {
        if !dst.is_empty() && read_into(suf, dst)? {
            loaded += 1;
        }
    }
    Ok(loaded)
}
