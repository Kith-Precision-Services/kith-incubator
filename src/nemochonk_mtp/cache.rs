// SPDX-License-Identifier: Apache-2.0
//! Compact teacher-cache reader for NemoChonk-Nano native `blk.40` MTP alignment.
//!
//! Expected layout produced by `annul_nemochonk_mtp_cache` (`meta.json` + `mtp_cache.safetensors`):
//! - `meta.json`:
//!   `{ "hidden_size": 3072, "kv_dim": 256, "top_k": 64, "rows": [ { "row_index": 0, "prompt_id": "...", "ids": [...], "p0": 120, "n_pos": 256, "kv_start": 0 } ] }`
//! - `mtp_cache.safetensors`:
//!   - `r.{i}.trunk_h`    BF16 `[n_pos, D]`         (trunk_last_h post-`output_norm` for `p0..p0+n_pos`)
//!   - `r.{i}.k`          BF16 `[cap_len-kv_start, kv_dim]` (base `blk.40` K cache prefix)
//!   - `r.{i}.v`          BF16 `[cap_len-kv_start, kv_dim]` (base `blk.40` V cache prefix)
//!   - `r.{i}.topk_ids`   U32  `[n_pos, top_k]`     (exact served `FITQ2` target token IDs)
//!   - `r.{i}.topk_probs` F32  `[n_pos, top_k]`     (exact served `FITQ2` probs at `temp=1.0`)

use std::collections::BTreeSet;
use std::fs::File;
use std::path::Path;

use anyhow::{bail, Context, Result};
use half::bf16;
use memmap2::Mmap;
use safetensors::SafeTensors;
use serde::Deserialize;

#[derive(Clone, Debug, Deserialize)]
struct RawMeta {
    hidden_size: usize,
    kv_dim: usize,
    top_k: usize,
    rows: Vec<RawMetaRow>,
}

#[derive(Clone, Debug, Deserialize)]
struct RawMetaRow {
    row_index: usize,
    #[serde(default)]
    prompt_id: String,
    ids: Vec<u32>,
    p0: usize,
    n_pos: usize,
    #[serde(default)]
    kv_start: usize,
}

#[derive(Clone, Debug)]
pub struct MtpTeacherRow {
    pub row_index: usize,
    pub prompt_id: String,
    pub ids: Vec<u32>,
    pub p0: usize,
    pub n_pos: usize,
    pub kv_start: usize,
    /// `[n_pos, hidden_size]` BF16 bits.
    pub trunk_h_bf16: Vec<u16>,
    /// `[kv_rows, kv_dim]` BF16 bits.
    pub k_pre_bf16: Vec<u16>,
    /// `[kv_rows, kv_dim]` BF16 bits.
    pub v_pre_bf16: Vec<u16>,
    /// `[n_pos, top_k]` token IDs.
    pub topk_ids: Vec<u32>,
    /// `[n_pos, top_k]` target probabilities (raw served `FITQ2` at `temp=1.0`).
    pub topk_probs: Vec<f32>,
}

impl MtpTeacherRow {
    #[inline]
    pub fn trunk_h_f64(&self, local_pos: usize, dim: usize, dst: &mut [f64]) {
        let src = &self.trunk_h_bf16[local_pos * dim..(local_pos + 1) * dim];
        for (d, &b) in dst.iter_mut().zip(src.iter()) {
            *d = bf16::from_bits(b).to_f32() as f64;
        }
    }

    #[inline]
    pub fn kv_prefix_slice_f64(
        &self,
        win_start_abs: usize,
        end_excl_abs: usize,
        kv_dim: usize,
    ) -> (Vec<f64>, Vec<f64>) {
        if kv_dim == 0 || end_excl_abs <= win_start_abs {
            return (Vec::new(), Vec::new());
        }
        let max_rows = (self.k_pre_bf16.len() / kv_dim).min(self.v_pre_bf16.len() / kv_dim);
        let rel0 = win_start_abs.saturating_sub(self.kv_start).min(max_rows);
        let n = end_excl_abs.saturating_sub(win_start_abs).min(max_rows - rel0);
        let mut k_out = vec![0.0f64; n * kv_dim];
        let mut v_out = vec![0.0f64; n * kv_dim];
        for t in 0..n {
            let src_base = (rel0 + t) * kv_dim;
            let dst_base = t * kv_dim;
            for c in 0..kv_dim {
                k_out[dst_base + c] = bf16::from_bits(self.k_pre_bf16[src_base + c]).to_f32() as f64;
                v_out[dst_base + c] = bf16::from_bits(self.v_pre_bf16[src_base + c]).to_f32() as f64;
            }
        }
        (k_out, v_out)
    }

    #[inline]
    pub fn sparse_target_row(&self, local_pos: usize, top_k: usize) -> Vec<(u32, f64)> {
        let base = local_pos * top_k;
        let mut out = Vec::with_capacity(top_k);
        for j in 0..top_k {
            let p = self.topk_probs[base + j] as f64;
            if p > 0.0 && p.is_finite() {
                out.push((self.topk_ids[base + j], p));
            }
        }
        out
    }
}

#[derive(Clone, Debug)]
pub struct MtpTeacherCache {
    pub hidden_size: usize,
    pub kv_dim: usize,
    pub top_k: usize,
    pub rows: Vec<MtpTeacherRow>,
}

impl MtpTeacherCache {
    /// Deterministic leak-free train/val split strictly by `prompt_id`.
    pub fn split_by_prompt_id(&self, val_frac: f64) -> (Vec<usize>, Vec<usize>) {
        let mut pids: BTreeSet<String> = BTreeSet::new();
        for r in &self.rows {
            let pid = if r.prompt_id.is_empty() {
                format!("row_{}", r.row_index)
            } else {
                r.prompt_id.clone()
            };
            pids.insert(pid);
        }
        let n_val_pids = if pids.len() <= 1 || val_frac <= 0.0 {
            0
        } else {
            ((pids.len() as f64 * val_frac).round() as usize).clamp(1, pids.len() - 1)
        };
        let ordered: Vec<String> = pids.into_iter().collect();
        let stride = if n_val_pids > 0 {
            (ordered.len() / n_val_pids).max(1)
        } else {
            ordered.len() + 1
        };
        let mut val_pids: BTreeSet<String> = BTreeSet::new();
        if n_val_pids > 0 {
            for (i, pid) in ordered.iter().enumerate() {
                if i % stride == 0 && val_pids.len() < n_val_pids {
                    val_pids.insert(pid.clone());
                }
            }
        }
        let mut train = Vec::new();
        let mut val = Vec::new();
        for (idx, r) in self.rows.iter().enumerate() {
            let pid = if r.prompt_id.is_empty() {
                format!("row_{}", r.row_index)
            } else {
                r.prompt_id.clone()
            };
            if val_pids.contains(&pid) {
                val.push(idx);
            } else {
                train.push(idx);
            }
        }
        (train, val)
    }
}

fn decode_u16_vec(raw: &[u8]) -> Vec<u16> {
    raw.chunks_exact(2)
        .map(|c| u16::from_le_bytes([c[0], c[1]]))
        .collect()
}

fn decode_u32_vec(raw: &[u8]) -> Vec<u32> {
    raw.chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn decode_f32_vec(raw: &[u8]) -> Vec<f32> {
    raw.chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

/// Load `meta.json` + `mtp_cache.safetensors` from a cache directory.
pub fn load_mtp_teacher_cache(dir: &Path) -> Result<MtpTeacherCache> {
    let meta_path = dir.join("meta.json");
    let st_path = dir.join("mtp_cache.safetensors");
    let meta_txt = std::fs::read_to_string(&meta_path)
        .with_context(|| format!("read {}", meta_path.display()))?;
    let meta: RawMeta = serde_json::from_str(&meta_txt)
        .with_context(|| format!("parse {}", meta_path.display()))?;
    let f = File::open(&st_path).with_context(|| format!("open {}", st_path.display()))?;
    let mmap = unsafe { Mmap::map(&f) }.with_context(|| format!("mmap {}", st_path.display()))?;
    let st = SafeTensors::deserialize(&mmap)
        .with_context(|| format!("parse {}", st_path.display()))?;

    if meta.hidden_size == 0 || meta.kv_dim == 0 || meta.top_k == 0 {
        bail!(
            "invalid MTP teacher cache metadata: hidden_size={} kv_dim={} top_k={}",
            meta.hidden_size,
            meta.kv_dim,
            meta.top_k
        );
    }
    let mut rows = Vec::with_capacity(meta.rows.len());
    for mr in meta.rows {
        let i = mr.row_index;
        let cap = mr
            .p0
            .checked_add(mr.n_pos)
            .with_context(|| format!("row {i}: p0 + n_pos overflow"))?;
        if mr.n_pos == 0 || cap > mr.ids.len() || mr.kv_start > cap {
            bail!(
                "row {i}: invalid p0={} n_pos={} kv_start={} ids_len={}",
                mr.p0,
                mr.n_pos,
                mr.kv_start,
                mr.ids.len()
            );
        }
        let kv_rows_max = cap - mr.kv_start;
        let kv_rows_min = kv_rows_max.saturating_sub(1);
        let exp_th = mr
            .n_pos
            .checked_mul(meta.hidden_size)
            .and_then(|v| v.checked_mul(2))
            .with_context(|| format!("row {i}: trunk_h size overflow"))?;
        let exp_kv_max = kv_rows_max
            .checked_mul(meta.kv_dim)
            .and_then(|v| v.checked_mul(2))
            .with_context(|| format!("row {i}: kv size overflow"))?;
        let exp_kv_min = kv_rows_min
            .checked_mul(meta.kv_dim)
            .and_then(|v| v.checked_mul(2))
            .with_context(|| format!("row {i}: kv size overflow"))?;
        let exp_tk = mr
            .n_pos
            .checked_mul(meta.top_k)
            .and_then(|v| v.checked_mul(4))
            .with_context(|| format!("row {i}: topk size overflow"))?;

        let check_t = |name: &str, dt: safetensors::Dtype, exp_bytes: usize| -> Result<&[u8]> {
            let tv = st.tensor(name).with_context(|| format!("missing tensor {name}"))?;
            if tv.dtype() != dt {
                bail!("tensor {name}: expected dtype {dt:?}, got {:?}", tv.dtype());
            }
            if tv.data().len() != exp_bytes {
                bail!("tensor {name}: expected {exp_bytes} bytes, got {}", tv.data().len());
            }
            Ok(tv.data())
        };
        let check_kv = |name: &str| -> Result<&[u8]> {
            let tv = st.tensor(name).with_context(|| format!("missing tensor {name}"))?;
            if tv.dtype() != safetensors::Dtype::BF16 {
                bail!("tensor {name}: expected dtype BF16, got {:?}", tv.dtype());
            }
            let got = tv.data().len();
            if got != exp_kv_max && got != exp_kv_min {
                bail!(
                    "tensor {name}: expected {exp_kv_min} or {exp_kv_max} bytes, got {got}"
                );
            }
            Ok(tv.data())
        };
        let th_data = check_t(&format!("r.{i}.trunk_h"), safetensors::Dtype::BF16, exp_th)?;
        let kp_data = check_kv(&format!("r.{i}.k"))?;
        let vp_data = check_kv(&format!("r.{i}.v"))?;
        if kp_data.len() != vp_data.len() {
            bail!(
                "row {i}: k/v byte length mismatch ({} vs {})",
                kp_data.len(),
                vp_data.len()
            );
        }
        let ti_data = check_t(&format!("r.{i}.topk_ids"), safetensors::Dtype::U32, exp_tk)?;
        let tp_data = check_t(&format!("r.{i}.topk_probs"), safetensors::Dtype::F32, exp_tk)?;
        rows.push(MtpTeacherRow {
            row_index: i,
            prompt_id: if mr.prompt_id.is_empty() { format!("row_{i}") } else { mr.prompt_id },
            ids: mr.ids,
            p0: mr.p0,
            n_pos: mr.n_pos,
            kv_start: mr.kv_start,
            trunk_h_bf16: decode_u16_vec(th_data),
            k_pre_bf16: decode_u16_vec(kp_data),
            v_pre_bf16: decode_u16_vec(vp_data),
            topk_ids: decode_u32_vec(ti_data),
            topk_probs: decode_f32_vec(tp_data),
        });
    }
    Ok(MtpTeacherCache {
        hidden_size: meta.hidden_size,
        kv_dim: meta.kv_dim,
        top_k: meta.top_k,
        rows,
    })
}
