// SPDX-License-Identifier: Apache-2.0
//! Adapter bridging unrolled `blk.40` MTP hidden states/logits into `glimmer::litetree`
//! (`SoloSpecLiteTreeHead`, `--max-depth 6`, leak-free `prompt_id` split).

use anyhow::Result;
use half::bf16;

use crate::glimmer::litetree::LiteTreeSample;
use crate::glimmer::vk_mm::GlimmerVulkan;
use crate::nemochonk_mtp::cache::MtpTeacherCache;
use crate::nemochonk_mtp::gguf::NemoChonkMtpWeights;
use crate::nemochonk_mtp::model::{apply_min_p_filter, forward_mtp_unrolled, MtpLora};

/// Collect `(row_index, LiteTreeSample)` pairs from unrolled `blk.40` draft passes over a teacher cache
/// so downstream training splits cleanly without prompt leakage.
#[allow(clippy::too_many_arguments)]
pub fn collect_mtp_litetree_samples(
    weights: &NemoChonkMtpWeights,
    lora: Option<&MtpLora>,
    cache: &MtpTeacherCache,
    max_depth: usize,
    top_k_cands: usize,
    min_p: f64,
    stride: usize,
    vk: Option<&GlimmerVulkan>,
) -> Result<Vec<(usize, LiteTreeSample)>> {
    let d_dim = weights.cfg.dim;
    let kv_dim = weights.cfg.kv_dim();
    let dsa_topk = weights.cfg.dsa_topk;
    let mut samples = Vec::new();
    let step_stride = stride.max(1);

    for (ri, row) in cache.rows.iter().enumerate() {
        let max_start = row.n_pos.saturating_sub(max_depth);
        let mut local = 0usize;
        while local < max_start {
            let abs_pos = row.p0 + local;
            let m_pos0 = abs_pos.saturating_sub(1);
            let win_start = abs_pos.saturating_sub(dsa_topk).max(row.kv_start);
            let (k_pre, v_pre) = row.kv_prefix_slice_f64(win_start, m_pos0, kv_dim);
            let mut trunk_h = vec![0.0f64; d_dim];
            row.trunk_h_f64(local, d_dim, &mut trunk_h);
            let step_tokens: Vec<u32> = (0..max_depth).map(|d| row.ids[abs_pos + d]).collect();

            let out = forward_mtp_unrolled(weights, lora, &step_tokens, &trunk_h, &k_pre, &v_pre, vk)?;
            for d in 0..max_depth {
                let raw_t = row.sparse_target_row(local + d, cache.top_k);
                let pf = apply_min_p_filter(&raw_t, min_p);
                if pf.is_empty() {
                    continue;
                }
                let logits = &out.logits[d];
                let max_z = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                let sum_e: f64 = logits.iter().map(|&z| (z - max_z).exp()).sum();
                let log_z = max_z + sum_e.ln();

                let mut order: Vec<(f64, u32)> = logits
                    .iter()
                    .enumerate()
                    .map(|(v, &z)| (z, v as u32))
                    .collect();
                let k_eff = top_k_cands.min(order.len());
                order.select_nth_unstable_by(k_eff.saturating_sub(1), |a, b| b.0.total_cmp(&a.0));
                order.truncate(k_eff);
                order.sort_by(|a, b| b.0.total_cmp(&a.0));

                // Map draft-space candidate IDs back to full target token IDs when d2t is active.
                let cand_tokens: Vec<u32> = order
                    .iter()
                    .map(|&(_, id)| {
                        weights
                            .d2t
                            .as_ref()
                            .and_then(|m| m.draft_to_target(id))
                            .unwrap_or(id)
                    })
                    .collect();
                let cand_log_q: Vec<f32> = order.iter().map(|&(z, _)| (z - log_z) as f32).collect();
                let cand_target_probs: Vec<f32> = cand_tokens
                    .iter()
                    .map(|tid| pf.iter().find(|&&(t, _)| t == *tid).map(|&(_, p)| p as f32).unwrap_or(0.0))
                    .collect();
                let t_sum: f32 = cand_target_probs.iter().sum();
                let target_token = pf.first().map(|&(t, _)| t);
                let hidden_bf16: Vec<u16> = out.h_outs[d].iter().map(|&v| bf16::from_f32(v as f32).to_bits()).collect();
                let norm_probs = if t_sum > 0.0 {
                    cand_target_probs.iter().map(|&p| p / t_sum).collect()
                } else {
                    Vec::new()
                };

                samples.push((
                    ri,
                    LiteTreeSample {
                        parent_token: step_tokens[d],
                        draft_depth: (d + 1).min(31),
                        cand_tokens,
                        cand_log_q,
                        cand_target_probs: norm_probs,
                        target_token,
                        hidden_bf16,
                    },
                ));
            }
            local += step_stride;
        }
    }
    Ok(samples)
}
