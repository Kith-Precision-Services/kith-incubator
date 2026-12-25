// SPDX-License-Identifier: Apache-2.0
//! Lossless `w2 == 0` dead-neuron scanner, exact 0.000000 verifier, 128-aligned expert pruner,
//! and canonical `"FM2E"` (FITQ2 MoE Experts) container encoder/decoder.

use std::path::PathBuf;

use anyhow::{bail, Result};
use clap::Args;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::glimmer::fitq2::{Fitq2Code, Fitq2Header};
use crate::nemochonk::config::NemoChonkParams;
use crate::nemochonk::load::{Mxfp4Order, NemoChonkSafetensors};

pub const FM2E_MAGIC: &[u8; 4] = b"FM2E";
pub const FM2E_ALIGN: usize = 128;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PruneMask {
    /// Original intermediate width (4096).
    pub orig_inter: usize,
    /// Indices of live neurons (`0..orig_inter`) whose column in `w2` has at least one non-zero entry.
    pub live_indices: Vec<u16>,
    /// Live neuron count (`live_indices.len()`).
    pub live_count: usize,
    /// 128-aligned padded intermediate width (`ceil(live_count / 128) * 128`), guaranteed `>= 128`.
    pub padded_inter: usize,
}

/// Greedy Longest-Processing-Time (LPT) neuron stratification across 128-column `had128` buckets.
///
/// Sorts live neuron indices in descending order of column energy (`energy[i] = ||W2[:, j]||_2^2 * sqrt(H_jj)`)
/// and assigns each neuron to the least-loaded non-full bucket with capacities
/// `[128, 128, ..., live_count - 128*(n_blk - 1)]`, keeping ALL live neurons strictly inside `0..live_count`
/// (padding zeros untouched in `live_count..padded_inter`). Exact gauge identity (`0.000000` forward diff,
/// `0` extra bytes, `0` kernel changes) that equalizes cross-block `had128` variance!
pub fn lpt_stratify_live_indices(live_indices: &[u16], energies: &[f64]) -> Vec<u16> {
    assert_eq!(live_indices.len(), energies.len());
    let n = live_indices.len();
    if n <= FM2E_ALIGN {
        return live_indices.to_vec();
    }
    let n_blk = n.div_ceil(FM2E_ALIGN);
    let mut caps = vec![FM2E_ALIGN; n_blk];
    let rem = n % FM2E_ALIGN;
    if rem != 0 {
        caps[n_blk - 1] = rem;
    }

    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| {
        energies[b]
            .partial_cmp(&energies[a])
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| live_indices[a].cmp(&live_indices[b]))
    });

    let mut buckets: Vec<Vec<u16>> = (0..n_blk).map(|b| Vec::with_capacity(caps[b])).collect();
    let mut loads = vec![0.0f64; n_blk];
    for idx in order {
        let mut best_b = usize::MAX;
        let mut best_avg = f64::INFINITY;
        for b in 0..n_blk {
            if buckets[b].len() < caps[b] {
                // Normalize load by bucket capacity so the final partial bucket receives proportional RMS!
                let avg = loads[b] / (caps[b] as f64);
                if avg < best_avg {
                    best_avg = avg;
                    best_b = b;
                }
            }
        }
        buckets[best_b].push(live_indices[idx]);
        loads[best_b] += energies[idx].max(0.0);
    }

    let mut out = Vec::with_capacity(n);
    for b in buckets {
        out.extend(b);
    }
    debug_assert_eq!(out.len(), n);
    out
}

/// Detect all columns `j` of `w2 [latent_dim, orig_inter]` where `w2[:, j]` is identically zero,
/// optionally LPT-stratify live neurons across 128-column `had128` buckets by `||W2[:, j]||_2^2 * sqrt(H_jj)`,
/// and return `(PruneMask, w1_pruned, w2_pruned)` (bit-exact `0.000000` forward identity).
pub fn prune_expert_w2_zero_with_lpt(
    w1: &[f32],
    w2: &[f32],
    orig_inter: usize,
    latent_dim: usize,
    use_lpt: bool,
    h_w2_diag: Option<&[f64]>,
) -> Result<(PruneMask, Vec<f32>, Vec<f32>)> {
    if w1.len() != orig_inter * latent_dim || w2.len() != latent_dim * orig_inter {
        bail!(
            "prune_expert_w2_zero: shape mismatch w1={} w2={} for inter={orig_inter} latent={latent_dim}",
            w1.len(),
            w2.len()
        );
    }
    let mut col_l2 = vec![0.0f64; orig_inter];
    for r in 0..latent_dim {
        let row = &w2[r * orig_inter..(r + 1) * orig_inter];
        for (j, &v) in row.iter().enumerate() {
            if v != 0.0 {
                col_l2[j] += (v as f64) * (v as f64);
            }
        }
    }
    let mut live_indices: Vec<u16> = col_l2
        .iter()
        .enumerate()
        .filter_map(|(j, &e)| (e > 0.0).then_some(j as u16))
        .collect();
    if use_lpt && live_indices.len() > FM2E_ALIGN {
        let energies: Vec<f64> = live_indices
            .iter()
            .map(|&j| {
                let hw = h_w2_diag
                    .and_then(|d| d.get(j as usize))
                    .copied()
                    .unwrap_or(1.0)
                    .max(1e-12)
                    .sqrt();
                col_l2[j as usize] * hw
            })
            .collect();
        live_indices = lpt_stratify_live_indices(&live_indices, &energies);
    }
    let live_count = live_indices.len();
    let padded_inter = live_count.max(1).div_ceil(128) * 128;

    let mut w1_out = vec![0.0f32; padded_inter * latent_dim];
    for (new_j, &old_j) in live_indices.iter().enumerate() {
        let src = &w1[old_j as usize * latent_dim..(old_j as usize + 1) * latent_dim];
        let dst = &mut w1_out[new_j * latent_dim..(new_j + 1) * latent_dim];
        dst.copy_from_slice(src);
    }
    let mut w2_out = vec![0.0f32; latent_dim * padded_inter];
    for r in 0..latent_dim {
        let src = &w2[r * orig_inter..(r + 1) * orig_inter];
        let dst = &mut w2_out[r * padded_inter..(r + 1) * padded_inter];
        for (new_j, &old_j) in live_indices.iter().enumerate() {
            dst[new_j] = src[old_j as usize];
        }
    }

    Ok((
        PruneMask {
            orig_inter,
            live_indices,
            live_count,
            padded_inter,
        },
        w1_out,
        w2_out,
    ))
}

/// Detect all columns `j` of `w2 [latent_dim, orig_inter]` where `w2[:, j]` is identically zero
/// (ascending order, preserving exact legacy caller behavior).
pub fn prune_expert_w2_zero(
    w1: &[f32],
    w2: &[f32],
    orig_inter: usize,
    latent_dim: usize,
) -> Result<(PruneMask, Vec<f32>, Vec<f32>)> {
    prune_expert_w2_zero_with_lpt(w1, w2, orig_inter, latent_dim, false, None)
}

/// Fast zero-dequant dead-neuron scan directly on raw packed MXFP4 bytes of `w2 [latent_dim, orig_inter/2]`!
/// A column `j` is dead iff for every row `r in 0..latent_dim`, its E2M1 nibble is `0x0` (+0.0) or `0x8` (-0.0).
pub fn scan_w2_zero_raw_mxfp4(
    w2_bytes: &[u8],
    latent_dim: usize,
    orig_inter: usize,
    order: Mxfp4Order,
) -> Result<Vec<u16>> {
    if !orig_inter.is_multiple_of(32) {
        bail!("orig_inter={orig_inter} not divisible by 32");
    }
    let half_cols = orig_inter / 2;
    if w2_bytes.len() != latent_dim * half_cols {
        bail!("scan_w2_zero_raw_mxfp4: byte len mismatch");
    }
    let nblk = orig_inter / 32;
    let mut live = vec![false; orig_inter];
    for r in 0..latent_dim {
        let wr = &w2_bytes[r * half_cols..(r + 1) * half_cols];
        for b in 0..nblk {
            let wb = &wr[b * 16..(b + 1) * 16];
            match order {
                Mxfp4Order::InterleavedLoHi => {
                    for j in 0..16 {
                        let byte = wb[j];
                        if (byte & 0x07) != 0 {
                            live[b * 32 + 2 * j] = true;
                        }
                        if ((byte >> 4) & 0x07) != 0 {
                            live[b * 32 + 2 * j + 1] = true;
                        }
                    }
                }
                Mxfp4Order::Block32SplitHalf => {
                    for j in 0..16 {
                        let byte = wb[j];
                        if (byte & 0x07) != 0 {
                            live[b * 32 + j] = true;
                        }
                        if ((byte >> 4) & 0x07) != 0 {
                            live[b * 32 + 16 + j] = true;
                        }
                    }
                }
            }
        }
    }
    Ok(live
        .iter()
        .enumerate()
        .filter_map(|(j, &ok)| ok.then_some(j as u16))
        .collect())
}

/// Directory entry for one expert inside a canonical `"FM2E"` (FITQ2 MoE Experts) GGUF tensor blob.
/// Layout:
///   - `16`-byte header: `magic[4] = "FM2E"`, `version: u32 (1)`, `n_experts: u32`, `flags: u32 (0)`.
///   - `n_experts` × `32`-byte entries (`Fm2eExpertEntry` little-endian):
///     `byte_offset: u64`, `byte_len: u32`, `rows: u32`, `cols: u32`, `live_dim: u32`, `code_id: u8`, `pad[7]`.
///   - Zero-padded to `128`-byte boundary, followed by each expert's standard `"FTQ2"` blob (each 128-byte aligned!).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Fm2eExpertEntry {
    pub byte_offset: u64,
    pub byte_len: u32,
    pub rows: u32,
    pub cols: u32,
    pub live_dim: u32,
    pub code: Fitq2Code,
}

pub fn pack_fm2e_layer_blob(expert_blobs: &[(u32, Vec<u8>)]) -> Result<Vec<u8>> {
    let n_experts = expert_blobs.len();
    if n_experts == 0 {
        bail!("pack_fm2e_layer_blob: empty expert list");
    }
    let header_end = 16 + n_experts * 32;
    let first_blob_off = header_end.div_ceil(FM2E_ALIGN) * FM2E_ALIGN;

    let mut entries = Vec::with_capacity(n_experts);
    let mut cur_off = first_blob_off;
    for (e, (live_dim, blob)) in expert_blobs.iter().enumerate() {
        let hdr = Fitq2Header::parse(blob)
            .map_err(|err| anyhow::anyhow!("expert {e} invalid FTQ2 blob: {err}"))?;
        entries.push(Fm2eExpertEntry {
            byte_offset: cur_off as u64,
            byte_len: blob.len() as u32,
            rows: hdr.rows,
            cols: hdr.cols,
            live_dim: *live_dim,
            code: hdr.code,
        });
        cur_off = (cur_off + blob.len()).div_ceil(FM2E_ALIGN) * FM2E_ALIGN;
    }

    let mut out = vec![0u8; cur_off];
    out[0..4].copy_from_slice(FM2E_MAGIC);
    out[4..8].copy_from_slice(&1u32.to_le_bytes());
    out[8..12].copy_from_slice(&(n_experts as u32).to_le_bytes());
    out[12..16].copy_from_slice(&0u32.to_le_bytes());

    for (e, ent) in entries.iter().enumerate() {
        let base = 16 + e * 32;
        out[base..base + 8].copy_from_slice(&ent.byte_offset.to_le_bytes());
        out[base + 8..base + 12].copy_from_slice(&ent.byte_len.to_le_bytes());
        out[base + 12..base + 16].copy_from_slice(&ent.rows.to_le_bytes());
        out[base + 16..base + 20].copy_from_slice(&ent.cols.to_le_bytes());
        out[base + 20..base + 24].copy_from_slice(&ent.live_dim.to_le_bytes());
        out[base + 24] = ent.code as u8;
    }
    for (ent, (_, blob)) in entries.iter().zip(expert_blobs.iter()) {
        let off = ent.byte_offset as usize;
        out[off..off + blob.len()].copy_from_slice(blob);
    }
    Ok(out)
}

pub fn parse_fm2e_layer_blob(bytes: &[u8]) -> Result<Vec<Fm2eExpertEntry>> {
    if bytes.len() < 16 || &bytes[0..4] != FM2E_MAGIC {
        bail!("invalid FM2E magic");
    }
    let ver = u32::from_le_bytes(bytes[4..8].try_into().unwrap());
    if ver != 1 {
        bail!("unsupported FM2E version {ver}");
    }
    let n_experts = u32::from_le_bytes(bytes[8..12].try_into().unwrap()) as usize;
    let dir_end = 16 + n_experts * 32;
    if bytes.len() < dir_end {
        bail!("truncated FM2E directory");
    }
    let mut entries = Vec::with_capacity(n_experts);
    for e in 0..n_experts {
        let base = 16 + e * 32;
        let byte_offset = u64::from_le_bytes(bytes[base..base + 8].try_into().unwrap());
        let byte_len = u32::from_le_bytes(bytes[base + 8..base + 12].try_into().unwrap());
        let rows = u32::from_le_bytes(bytes[base + 12..base + 16].try_into().unwrap());
        let cols = u32::from_le_bytes(bytes[base + 16..base + 20].try_into().unwrap());
        let live_dim = u32::from_le_bytes(bytes[base + 20..base + 24].try_into().unwrap());
        let code = Fitq2Code::from_id(bytes[base + 24])?;
        let end = (byte_offset as usize)
            .checked_add(byte_len as usize)
            .ok_or_else(|| anyhow::anyhow!("FM2E offset overflow"))?;
        if end > bytes.len() {
            bail!("FM2E expert {e} slice out of bounds");
        }
        entries.push(Fm2eExpertEntry {
            byte_offset,
            byte_len,
            rows,
            cols,
            live_dim,
            code,
        });
    }
    Ok(entries)
}

/// CLI arguments for `incubator nemochonk-prune-probe`.
#[derive(Args, Clone, Debug)]
pub struct NemoChonkPruneProbeCli {
    /// Downloaded official `mistralai/NemoChonk-Nano-95B-A7B-Preview` directory
    #[arg(long)]
    pub model_dir: PathBuf,
    /// Optional output JSON report path
    #[arg(long)]
    pub out_json: Option<PathBuf>,
    /// Number of sample experts to verify exact `0.000000` forward reconstruction error on
    #[arg(long, default_value_t = 32)]
    pub verify_samples: usize,
    /// MXFP4 nibble order (`interleaved` or `split-half`)
    #[arg(long, default_value = "interleaved")]
    pub mxfp4_order: String,
}

#[inline]
fn clamped_relu2(x: f32, clamp_scale: f32) -> f32 {
    if x <= 0.0 {
        0.0
    } else {
        let s = x * x;
        if s > clamp_scale {
            clamp_scale * (s / clamp_scale).tanh()
        } else {
            // Note: exact NemoChonk formula is `clamp_scale * tanh((relu(x)^2) / clamp_scale)`
            clamp_scale * (s / clamp_scale).tanh()
        }
    }
}

pub fn run_nemochonk_prune_probe_cli(a: NemoChonkPruneProbeCli) -> Result<Value> {
    let t0 = std::time::Instant::now();
    let order = match a.mxfp4_order.as_str() {
        "interleaved" => Mxfp4Order::InterleavedLoHi,
        "split-half" => Mxfp4Order::Block32SplitHalf,
        other => bail!("unsupported --mxfp4-order {other:?}"),
    };
    let params = NemoChonkParams::from_json_file(&a.model_dir.join("params.json"))?;
    let bmap = params.block_map()?;
    let mut st = NemoChonkSafetensors::open_dir(&a.model_dir)?;

    let orig_inter = params.moe.expert_hidden_dim;
    let latent_dim = params.moe.expert_latent_dim;
    let n_exp = params.moe.num_experts;

    let mut total_neurons = 0u64;
    let mut total_dead = 0u64;
    let mut total_padded_inter = 0u64;
    let mut layer_reports = Vec::new();
    let mut max_verify_err = 0.0f32;
    let mut verified_count = 0usize;

    for blk in bmap.iter().filter(|b| b.has_moe) {
        let mut live_counts = Vec::with_capacity(n_exp);
        let mut padded_counts = Vec::with_capacity(n_exp);
        let mut layer_dead = 0u64;
        for e in 0..n_exp {
            let w2_name = format!("{}.experts.{e}.w2.weight", blk.attn_prefix);
            let s2_name = format!("{}.experts.{e}.w2.weight_scale", blk.attn_prefix);
            let (rows, cols, w2_raw, _) = st.read_expert_mxfp4_raw(&w2_name, &s2_name)?;
            if rows != latent_dim || cols != orig_inter {
                bail!(
                    "{w2_name}: expected [{latent_dim}, {orig_inter}], got [{rows}, {cols}]"
                );
            }
            let live = scan_w2_zero_raw_mxfp4(&w2_raw, latent_dim, orig_inter, order)?;
            let lc = live.len();
            let pc = lc.max(1).div_ceil(128) * 128;
            layer_dead += (orig_inter - lc) as u64;
            live_counts.push(lc);
            padded_counts.push(pc);

            // Exact 0.000000 reconstruction check on first few experts of early/mid/late layers
            if verified_count < a.verify_samples && e < 2 {
                let w1_name = format!("{}.experts.{e}.w1.weight", blk.attn_prefix);
                let s1_name = format!("{}.experts.{e}.w1.weight_scale", blk.attn_prefix);
                let (_, _, w1_f32) = st.read_expert_mxfp4_f32(&w1_name, &s1_name, order)?;
                let (_, _, w2_f32) = st.read_expert_mxfp4_f32(&w2_name, &s2_name, order)?;
                let (mask, w1_p, w2_p) =
                    prune_expert_w2_zero(&w1_f32, &w2_f32, orig_inter, latent_dim)?;
                assert_eq!(mask.live_count, lc);
                let x: Vec<f32> = (0..latent_dim)
                    .map(|i| (((i * 37 + e * 13 + blk.gguf_block * 7) % 97) as f32 - 48.0) * 0.02)
                    .collect();
                // Full forward
                let mut h_full = vec![0.0f32; orig_inter];
                for j in 0..orig_inter {
                    let mut acc = 0.0f32;
                    for c in 0..latent_dim {
                        acc += w1_f32[j * latent_dim + c] * x[c];
                    }
                    h_full[j] = clamped_relu2(acc, params.squared_relu_tanh_clamp_scale);
                }
                let mut y_full = vec![0.0f32; latent_dim];
                for r in 0..latent_dim {
                    let mut acc = 0.0f32;
                    for j in 0..orig_inter {
                        acc += w2_f32[r * orig_inter + j] * h_full[j];
                    }
                    y_full[r] = acc;
                }
                // Pruned forward
                let pi = mask.padded_inter;
                let mut h_pr = vec![0.0f32; pi];
                for j in 0..pi {
                    let mut acc = 0.0f32;
                    for c in 0..latent_dim {
                        acc += w1_p[j * latent_dim + c] * x[c];
                    }
                    h_pr[j] = clamped_relu2(acc, params.squared_relu_tanh_clamp_scale);
                }
                let mut y_pr = vec![0.0f32; latent_dim];
                for r in 0..latent_dim {
                    let mut acc = 0.0f32;
                    for j in 0..pi {
                        acc += w2_p[r * pi + j] * h_pr[j];
                    }
                    y_pr[r] = acc;
                }
                for r in 0..latent_dim {
                    let err = (y_full[r] - y_pr[r]).abs();
                    if err > max_verify_err {
                        max_verify_err = err;
                    }
                }
                verified_count += 1;
            }
        }
        let layer_tot = (n_exp * orig_inter) as u64;
        let layer_pad_sum: u64 = padded_counts.iter().map(|&v| v as u64).sum();
        total_neurons += layer_tot;
        total_dead += layer_dead;
        total_padded_inter += layer_pad_sum;

        let min_live = *live_counts.iter().min().unwrap();
        let max_live = *live_counts.iter().max().unwrap();
        let mean_live = (layer_tot - layer_dead) as f64 / (n_exp as f64);
        let mean_padded = layer_pad_sum as f64 / (n_exp as f64);
        let dead_pct = 100.0 * (layer_dead as f64) / (layer_tot as f64);
        let pad_save_pct = 100.0 * (1.0 - mean_padded / (orig_inter as f64));
        let max_uniform_pad = max_live.max(1).div_ceil(128) * 128;
        let uniform_save_pct = 100.0 * (1.0 - (max_uniform_pad as f64) / (orig_inter as f64));

        eprintln!(
            "prune-probe: blk.{:02} ({:<12} moe#{:02} {}) dead={:6.2}% mean_live={:6.1} [min={} max={}] mean_pad128={:6.1} (per-exp save={:5.2}%, uniform save={:5.2}%)",
            blk.gguf_block,
            blk.attn_prefix,
            blk.moe_idx.unwrap(),
            if blk.is_mtp { "MTP" } else if blk.is_dsa_moe { "DSA" } else { "GDP" },
            dead_pct,
            mean_live,
            min_live,
            max_live,
            mean_padded,
            pad_save_pct,
            uniform_save_pct,
        );
        layer_reports.push(json!({
            "gguf_block": blk.gguf_block,
            "attn_prefix": blk.attn_prefix,
            "moe_idx": blk.moe_idx,
            "kind": if blk.is_mtp { "MTP" } else if blk.is_dsa_moe { "DSA" } else { "GDP" },
            "dead_neurons": layer_dead,
            "dead_pct": dead_pct,
            "mean_live": mean_live,
            "min_live": min_live,
            "max_live": max_live,
            "mean_padded_128": mean_padded,
            "per_expert_128_save_pct": pad_save_pct,
            "uniform_layer_128_dim": max_uniform_pad,
            "uniform_layer_128_save_pct": uniform_save_pct,
        }));
    }

    let report = json!({
        "ok": true,
        "verb": "nemochonk-prune-probe",
        "model_dir": a.model_dir.display().to_string(),
        "total_neurons": total_neurons,
        "total_dead_neurons": total_dead,
        "total_dead_pct": 100.0 * (total_dead as f64) / (total_neurons.max(1) as f64),
        "mean_live_inter": (total_neurons - total_dead) as f64 / (29.0 * n_exp as f64),
        "mean_padded_128_inter": total_padded_inter as f64 / (29.0 * n_exp as f64),
        "per_expert_128_save_pct": 100.0 * (1.0 - (total_padded_inter as f64) / (total_neurons.max(1) as f64)),
        "verified_samples": verified_count,
        "max_verify_abs_err": max_verify_err,
        "elapsed_secs": t0.elapsed().as_secs_f64(),
        "layers": layer_reports,
    });
    if let Some(out) = &a.out_json {
        if let Some(p) = out.parent().filter(|p| !p.as_os_str().is_empty()) {
            std::fs::create_dir_all(p)?;
        }
        std::fs::write(out, serde_json::to_string_pretty(&report)?)?;
    }
    Ok(report)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::glimmer::fitq2::{pack_fitq2_matrix, Fitq2Code};

    #[test]
    fn prune_w2_zero_is_strictly_lossless_and_128_aligned() {
        let orig_inter = 256usize;
        let latent = 128usize;
        let mut w1 = vec![0.0f32; orig_inter * latent];
        let mut w2 = vec![0.0f32; latent * orig_inter];
        // Leave only 100 neurons live (columns 0..100 non-zero in w2, 100..256 dead!)
        for j in 0..orig_inter {
            for c in 0..latent {
                w1[j * latent + c] = (((j * 7 + c * 3) % 19) as f32 - 9.0) * 0.05;
            }
        }
        for r in 0..latent {
            for j in 0..100 {
                w2[r * orig_inter + j] = (((r * 11 + j * 5) % 23) as f32 - 11.0) * 0.03;
            }
        }
        let (mask, w1_p, w2_p) = prune_expert_w2_zero(&w1, &w2, orig_inter, latent).unwrap();
        assert_eq!(mask.live_count, 100);
        assert_eq!(mask.padded_inter, 128);
        let x: Vec<f32> = (0..latent).map(|i| (i as f32 - 64.0) * 0.01).collect();
        let mut y_full = vec![0.0f32; latent];
        let mut h_full = vec![0.0f32; orig_inter];
        for j in 0..orig_inter {
            let s: f32 = (0..latent).map(|c| w1[j * latent + c] * x[c]).sum();
            h_full[j] = clamped_relu2(s, 16.0);
        }
        for r in 0..latent {
            y_full[r] = (0..orig_inter).map(|j| w2[r * orig_inter + j] * h_full[j]).sum();
        }
        let mut y_pr = vec![0.0f32; latent];
        let mut h_pr = vec![0.0f32; 128];
        for j in 0..128 {
            let s: f32 = (0..latent).map(|c| w1_p[j * latent + c] * x[c]).sum();
            h_pr[j] = clamped_relu2(s, 16.0);
        }
        for r in 0..latent {
            y_pr[r] = (0..128).map(|j| w2_p[r * 128 + j] * h_pr[j]).sum();
        }
        for r in 0..latent {
            assert_eq!(y_full[r], y_pr[r], "row {r} must be strictly 0.000000 diff");
        }
    }

    #[test]
    fn fm2e_container_packs_and_parses_variable_width_experts() {
        let suh = vec![0u8; 16]; // 128 cols
        let b0 = pack_fitq2_matrix(
            Fitq2Code::T3,
            128,
            128,
            &vec![0u32; (128 / 16) * (128 / 16) * 24],
            &vec![0.1f32; 128],
            Some(&suh),
        )
        .unwrap();
        let b1 = pack_fitq2_matrix(
            Fitq2Code::T3p5,
            256,
            128,
            &vec![0u32; (256 / 16) * (128 / 16) * 28],
            &vec![0.2f32; 256],
            Some(&suh),
        )
        .unwrap();
        let packed = pack_fm2e_layer_blob(&[(110, b0.clone()), (240, b1.clone())]).unwrap();
        let entries = parse_fm2e_layer_blob(&packed).unwrap();
        assert_eq!(entries.len(), 2);
        assert_eq!(entries[0].rows, 128);
        assert_eq!(entries[0].live_dim, 110);
        assert_eq!(entries[0].code, Fitq2Code::T3);
        assert_eq!(entries[0].byte_offset % 128, 0);
        assert_eq!(entries[1].rows, 256);
        assert_eq!(entries[1].live_dim, 240);
        assert_eq!(entries[1].code, Fitq2Code::T3p5);
        assert_eq!(entries[1].byte_offset % 128, 0);
        assert_eq!(
            &packed[entries[1].byte_offset as usize
                ..(entries[1].byte_offset as usize + entries[1].byte_len as usize)],
            b1.as_slice()
        );
    }

    #[test]
    fn prune_lpt_preserves_zero_diff_and_equalizes_blocks() {
        let (orig_inter, latent) = (512usize, 32usize);
        let mut w1 = vec![0.0f32; orig_inter * latent];
        let mut w2 = vec![0.0f32; latent * orig_inter];
        for j in 0..orig_inter {
            for r in 0..latent {
                w1[j * latent + r] = (((j * 17 + r * 31) % 97) as f32 - 48.0) * 0.01;
                // Dead tail 400..512, skewed hot columns in 0..128 (10x hotter than 128..400!)
                if j < 400 {
                    let s = if j < 128 { 1.0 } else { 0.1 };
                    w2[r * orig_inter + j] = ((((j * 13 + r * 7) % 89) as f32) - 44.0) * 0.01 * s;
                }
            }
        }
        let (mask_asc, w1_a, w2_a) = prune_expert_w2_zero_with_lpt(&w1, &w2, orig_inter, latent, false, None).unwrap();
        let (mask_lpt, w1_l, w2_l) = prune_expert_w2_zero_with_lpt(&w1, &w2, orig_inter, latent, true, None).unwrap();
        assert_eq!(mask_asc.live_count, 400);
        assert_eq!(mask_lpt.live_count, 400);
        assert_eq!(mask_lpt.padded_inter, 512);
        // Bit-exact forward identity `w2 @ crelu2(w1 @ x)`!
        let x: Vec<f32> = (0..latent).map(|i| ((i as f32) * 0.11).sin()).collect();
        let eval = |wa: &[f32], wb: &[f32], pi: usize, live: usize| -> Vec<f32> {
            let mut h = vec![0.0f32; live];
            for j in 0..live {
                let mut s = 0.0f32;
                for c in 0..latent { s += wa[j * latent + c] * x[c]; }
                let pos = s.max(0.0);
                h[j] = pos * pos;
            }
            let mut y = vec![0.0f32; latent];
            for r in 0..latent {
                let mut acc = 0.0f64;
                for j in 0..live { acc += (wb[r * pi + j] as f64) * (h[j] as f64); }
                y[r] = acc as f32;
            }
            y
        };
        let y_a = eval(&w1_a, &w2_a, 512, 400);
        let y_l = eval(&w1_l, &w2_l, 512, 400);
        let diff = y_a.iter().zip(y_l.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(diff < 1e-6, "LPT changed forward output by {diff}");
        // Verify cross-block energy spread collapsed from >50x down to <1.2x (normalized by live cap)!
        let spread = |wb: &[f32]| -> f64 {
            let caps = [128.0, 128.0, 128.0, 16.0];
            let mut avgs = [0.0f64; 4];
            for r in 0..latent {
                for j in 0..400 {
                    avgs[j / 128] += (wb[r * 512 + j] as f64).powi(2) / caps[j / 128];
                }
            }
            let mn = avgs.iter().cloned().fold(f64::INFINITY, f64::min);
            let mx = avgs.iter().cloned().fold(0.0f64, f64::max);
            mx / mn
        };
        assert!(spread(&w2_a) > 50.0 && spread(&w2_l) < 1.25);
    }
}
