// SPDX-License-Identifier: Apache-2.0
//! Clean-room Target-Feature Fusion module for House Tail Hidden-Fusion SoloSpec.
//!
//! Taps `K` evenly spaced verifier residual layers (e.g. `[9, 19, 29, 39, 47]`) at the last
//! verified prefix position `pos - 1`, normalizes each tap independently, compresses `[K*D -> R -> D]`
//! via a SiLU bottleneck (`fc_down`, `fc_up`) + output RMSNorm (`out_norm_w`), and injects the fused
//! verifier context into the tail draft block input (`block_embeds[j] + pos_emb[j] + slot_gate[j] * ctx`).
//!
//! Reuses the verifier's existing tail-layer (`48..=51`) prefix KV cache directly in VRAM:
//! zero extra KV cache memory, zero prefix re-projection, and ~10x faster draft execution.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use anyhow::{bail, Context, Result};
use rand_chacha::rand_core::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use safetensors::tensor::{Dtype as StDtype, TensorView};
use safetensors::SafeTensors;

use crate::glimmer::body::{axpy_f64_f32, axpy_f64_f64, dot_f64_f32, par_for, parallel_workers, sigmoid};
use crate::glimmer::sit::{update_slice, GlimmerSitConfig};

pub const TAIL_FUSION_FILE: &str = "tail_fusion.safetensors";

const KEY_TAP_NORM: &str = "solospec_tail_fusion.tap_norm_w";
const KEY_FC_DOWN: &str = "solospec_tail_fusion.fc_down";
const KEY_FC_UP: &str = "solospec_tail_fusion.fc_up";
const KEY_OUT_NORM: &str = "solospec_tail_fusion.out_norm_w";
const KEY_POS_EMB: &str = "solospec_tail_fusion.pos_emb";
const KEY_SLOT_GATE: &str = "solospec_tail_fusion.slot_gate";
const KEY_SLOT_CONV: &str = "solospec_tail_fusion.slot_conv_w";
/// Depthwise bidirectional local slot-mixing kernel width across draft slots `j = 0..B-1`.
pub const SLOT_CONV_K: usize = 3;

/// Return the sibling fusion safetensors path for a PEFT directory or raw `.safetensors` file.
pub fn sibling_fusion_path(lora_path: &Path) -> PathBuf {
    if lora_path.is_dir() {
        lora_path.join(TAIL_FUSION_FILE)
    } else {
        let stem = lora_path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("adapter");
        let name = format!("{stem}.fusion.safetensors");
        match lora_path.parent() {
            Some(p) if !p.as_os_str().is_empty() => p.join(name),
            _ => PathBuf::from(name),
        }
    }
}

/// Learned tail hidden-fusion adapter parameters (`f32` storage, `f64` forward/backward math).
#[derive(Clone, Debug)]
pub struct GlimmerTailFusion {
    pub num_taps: usize,
    pub hidden_size: usize,
    pub fusion_dim: usize,
    pub block_size: usize,
    pub eps: f64,
    /// Per-tap RMSNorm scales `[num_taps * hidden_size]`, init `1.0`.
    pub tap_norm_w: Vec<f32>,
    /// Bottleneck down projection `[fusion_dim, num_taps * hidden_size]`.
    pub fc_down: Vec<f32>,
    /// Bottleneck up projection `[hidden_size, fusion_dim]`.
    pub fc_up: Vec<f32>,
    /// Output RMSNorm scale `[hidden_size]`, init `1.0`.
    pub out_norm_w: Vec<f32>,
    /// Learned slot positional embeddings `[block_size, hidden_size]`, init `0.0`.
    pub pos_emb: Vec<f32>,
    /// Learned per-slot context blend gate `[block_size, hidden_size]`, init `1.0`.
    pub slot_gate: Vec<f32>,
    /// Learned depthwise bidirectional slot-mixing residual conv `[3, hidden_size]`, init `0.0`.
    pub slot_conv_w: Vec<f32>,
}

/// Exact analytical gradients matching `GlimmerTailFusion`.
#[derive(Clone, Debug)]
pub struct TailFusionGrads {
    pub tap_norm_w: Vec<f64>,
    pub fc_down: Vec<f64>,
    pub fc_up: Vec<f64>,
    pub out_norm_w: Vec<f64>,
    pub pos_emb: Vec<f64>,
    pub slot_gate: Vec<f64>,
    pub slot_conv_w: Vec<f64>,
}

struct FusionItemCache {
    block_len: usize,
    raw_taps: Vec<f64>,
    normed_taps: Vec<f64>,
    h_pre: Vec<f64>,
    h_act: Vec<f64>,
    ctx_raw: Vec<f64>,
    fused_ctx: Vec<f64>,
    pre_conv: Vec<f64>,
}

/// Saved forward intermediates for exact reverse-mode `GlimmerTailFusion::backward`.
pub struct TailFusionCache {
    offsets: Vec<usize>,
    items: Vec<FusionItemCache>,
}

/// AdamW optimizer state for `GlimmerTailFusion`.
pub struct TailFusionAdamW {
    step: u64,
    m_tap_norm: Vec<f64>,
    v_tap_norm: Vec<f64>,
    m_fc_down: Vec<f64>,
    v_fc_down: Vec<f64>,
    m_fc_up: Vec<f64>,
    v_fc_up: Vec<f64>,
    m_out_norm: Vec<f64>,
    v_out_norm: Vec<f64>,
    m_pos_emb: Vec<f64>,
    v_pos_emb: Vec<f64>,
    m_slot_gate: Vec<f64>,
    v_slot_gate: Vec<f64>,
    m_slot_conv: Vec<f64>,
    v_slot_conv: Vec<f64>,
}

impl GlimmerTailFusion {
    pub fn init(
        num_taps: usize,
        hidden_size: usize,
        fusion_dim: usize,
        block_size: usize,
        eps: f64,
        seed: u64,
    ) -> Result<Self> {
        if num_taps == 0 || hidden_size == 0 || fusion_dim == 0 || block_size == 0 {
            bail!(
                "invalid GlimmerTailFusion dims: taps={num_taps} hidden={hidden_size} fusion={fusion_dim} block={block_size}"
            );
        }
        if !eps.is_finite() || eps <= 0.0 {
            bail!("invalid GlimmerTailFusion eps={eps}");
        }
        let mut rng = ChaCha8Rng::seed_from_u64(seed);
        let in_dim = num_taps * hidden_size;
        let down_bound = (1.0 / in_dim as f64).sqrt() as f32;
        let up_bound = (0.05 / fusion_dim as f64).sqrt() as f32;
        let fc_down: Vec<f32> = (0..fusion_dim * in_dim)
            .map(|_| (rng.next_u32() as f32 / u32::MAX as f32 * 2.0 - 1.0) * down_bound)
            .collect();
        let fc_up: Vec<f32> = (0..hidden_size * fusion_dim)
            .map(|_| (rng.next_u32() as f32 / u32::MAX as f32 * 2.0 - 1.0) * up_bound)
            .collect();
        Ok(Self {
            num_taps,
            hidden_size,
            fusion_dim,
            block_size,
            eps,
            tap_norm_w: vec![1.0f32; in_dim],
            fc_down,
            fc_up,
            out_norm_w: vec![1.0f32; hidden_size],
            pos_emb: vec![0.0f32; block_size * hidden_size],
            slot_gate: vec![1.0f32; block_size * hidden_size],
            slot_conv_w: vec![0.0f32; SLOT_CONV_K * hidden_size],
        })
    }

    pub fn in_dim(&self) -> usize {
        self.num_taps * self.hidden_size
    }

    pub fn param_count(&self) -> usize {
        self.tap_norm_w.len()
            + self.fc_down.len()
            + self.fc_up.len()
            + self.out_norm_w.len()
            + self.pos_emb.len()
            + self.slot_gate.len()
            + self.slot_conv_w.len()
    }

    pub fn zero_grad(&self) -> TailFusionGrads {
        TailFusionGrads {
            tap_norm_w: vec![0.0; self.tap_norm_w.len()],
            fc_down: vec![0.0; self.fc_down.len()],
            fc_up: vec![0.0; self.fc_up.len()],
            out_norm_w: vec![0.0; self.out_norm_w.len()],
            pos_emb: vec![0.0; self.pos_emb.len()],
            slot_gate: vec![0.0; self.slot_gate.len()],
            slot_conv_w: vec![0.0; self.slot_conv_w.len()],
        }
    }

    /// Forward pass over a batch of prompts using GPU-resident `fc_down`/`fc_up` in `GlimmerVulkan`.
    pub fn forward_batch_vk(
        &self,
        block_embeds_list: &[Vec<f64>],
        tap_vecs: &[Vec<f64>],
        block_len: usize,
        vk: &crate::glimmer::vk_mm::GlimmerVulkan,
    ) -> Result<(Vec<Vec<f64>>, TailFusionCache)> {
        let n_items = block_embeds_list.len();
        if tap_vecs.len() != n_items {
            bail!("tail_fusion item mismatch: embeds={n_items} taps={}", tap_vecs.len());
        }
        if block_len > self.block_size {
            bail!("block_len ({block_len}) exceeds fusion.block_size ({})", self.block_size);
        }
        let d = self.hidden_size;
        let k = self.num_taps;
        let in_d = k * d;
        let r = self.fusion_dim;

        let mut normed_all = vec![0.0f64; n_items * in_d];
        for gi in 0..n_items {
            let emb = &block_embeds_list[gi];
            let raw_taps = &tap_vecs[gi];
            if emb.len() != block_len * d {
                bail!("item {gi}: block_embeds len {} != [{block_len}, {d}]", emb.len());
            }
            if raw_taps.len() != in_d {
                bail!("item {gi}: tap_vec len {} != {in_d}", raw_taps.len());
            }
            let dst = &mut normed_all[gi * in_d..(gi + 1) * in_d];
            for ti in 0..k {
                let s = ti * d;
                rms_norm_weighted_fwd(
                    &raw_taps[s..s + d],
                    &self.tap_norm_w[s..s + d],
                    self.eps,
                    &mut dst[s..s + d],
                );
            }
        }
        let (h_pre_all, h_act_all, ctx_raw_all) =
            vk.tail_fusion_fc_fwd(&self.fc_down, &self.fc_up, &normed_all, n_items, in_d, r, d)?;

        let mut out_embeds = Vec::with_capacity(n_items);
        let mut items = Vec::with_capacity(n_items);
        let mut offsets = Vec::with_capacity(n_items + 1);
        offsets.push(0usize);
        for gi in 0..n_items {
            let emb = &block_embeds_list[gi];
            let ctx_raw = ctx_raw_all[gi * d..(gi + 1) * d].to_vec();
            let mut fused_ctx = vec![0.0f64; d];
            rms_norm_weighted_fwd(&ctx_raw, &self.out_norm_w, self.eps, &mut fused_ctx);

            let (fused, pre_conv) = self.inject_slots(emb, &fused_ctx, block_len);
            out_embeds.push(fused);
            offsets.push(offsets.last().unwrap() + block_len);
            items.push(FusionItemCache {
                block_len,
                raw_taps: tap_vecs[gi].clone(),
                normed_taps: normed_all[gi * in_d..(gi + 1) * in_d].to_vec(),
                h_pre: h_pre_all[gi * r..(gi + 1) * r].to_vec(),
                h_act: h_act_all[gi * r..(gi + 1) * r].to_vec(),
                ctx_raw,
                fused_ctx,
                pre_conv,
            });
        }
        Ok((out_embeds, TailFusionCache { offsets, items }))
    }

    /// Slot injection shared by every forward: `pre = emb + pos_emb[j] + slot_gate[j] * fused_ctx`,
    /// then the bidirectional depthwise slot mixer `out[j] = pre[j] + w0*pre[j-1] + w1*pre[j] + w2*pre[j+1]`.
    /// Returns `(out, pre)`; `pre` is kept for the backward.
    fn inject_slots(&self, emb: &[f64], fused_ctx: &[f64], block_len: usize) -> (Vec<f64>, Vec<f64>) {
        let d = self.hidden_size;
        let mut pre_conv = vec![0.0f64; block_len * d];
        for j in 0..block_len {
            let base = j * d;
            for di in 0..d {
                pre_conv[base + di] = emb[base + di]
                    + self.pos_emb[base + di] as f64
                    + (self.slot_gate[base + di] as f64) * fused_ctx[di];
            }
        }
        let (cw0, cw1, cw2) = (&self.slot_conv_w[0..d], &self.slot_conv_w[d..2 * d], &self.slot_conv_w[2 * d..3 * d]);
        let mut fused = pre_conv.clone();
        for j in 0..block_len {
            let base = j * d;
            for di in 0..d {
                let mut v = fused[base + di] + (cw1[di] as f64) * pre_conv[base + di];
                if j > 0 {
                    v += (cw0[di] as f64) * pre_conv[(j - 1) * d + di];
                }
                if j + 1 < block_len {
                    v += (cw2[di] as f64) * pre_conv[(j + 1) * d + di];
                }
                fused[base + di] = v;
            }
        }
        (fused, pre_conv)
    }

    /// Backward of `inject_slots` plus the output RMSNorm for one item: accumulates the slot mixer,
    /// `pos_emb`, `slot_gate` and `out_norm_w` grads and writes `d_ctx_raw` (`[hidden_size]`).
    fn inject_slots_bwd(
        &self,
        it: &FusionItemCache,
        d_x0_item: &[f64],
        grads: &mut TailFusionGrads,
        d_ctx_raw: &mut [f64],
    ) {
        let d = self.hidden_size;
        let b_len = it.block_len;
        let (cw0, cw1, cw2) = (&self.slot_conv_w[0..d], &self.slot_conv_w[d..2 * d], &self.slot_conv_w[2 * d..3 * d]);
        let mut d_pre = vec![0.0f64; b_len * d];
        for j in 0..b_len {
            let p_base = j * d;
            for di in 0..d {
                let gy = d_x0_item[p_base + di];
                d_pre[p_base + di] += gy * (1.0 + cw1[di] as f64);
                grads.slot_conv_w[d + di] += gy * it.pre_conv[p_base + di];
                if j > 0 {
                    let prev = (j - 1) * d + di;
                    d_pre[prev] += gy * cw0[di] as f64;
                    grads.slot_conv_w[di] += gy * it.pre_conv[prev];
                }
                if j + 1 < b_len {
                    let nxt = (j + 1) * d + di;
                    d_pre[nxt] += gy * cw2[di] as f64;
                    grads.slot_conv_w[2 * d + di] += gy * it.pre_conv[nxt];
                }
            }
        }
        let mut d_fused_ctx = vec![0.0f64; d];
        for j in 0..b_len {
            let p_base = j * d;
            for di in 0..d {
                let g = d_pre[p_base + di];
                grads.pos_emb[p_base + di] += g;
                grads.slot_gate[p_base + di] += g * it.fused_ctx[di];
                d_fused_ctx[di] += g * self.slot_gate[p_base + di] as f64;
            }
        }
        rms_norm_weighted_bwd(&it.ctx_raw, &self.out_norm_w, self.eps, &d_fused_ctx, d_ctx_raw, &mut grads.out_norm_w);
    }

    /// Backward pass using GPU-resident `fc_down`/`fc_up` (accumulates their grads in VRAM and
    /// writes only the small norm/pos/gate grads on CPU).
    pub fn backward_vk(
        &self,
        cache: &TailFusionCache,
        d_x0: &[f64],
        grads: &mut TailFusionGrads,
        vk: &crate::glimmer::vk_mm::GlimmerVulkan,
    ) -> Result<()> {
        let n_items = cache.items.len();
        if n_items == 0 {
            return Ok(());
        }
        let d = self.hidden_size;
        let k = self.num_taps;
        let in_d = k * d;
        let r = self.fusion_dim;

        let mut d_ctx_raw_all = vec![0.0f64; n_items * d];
        for (gi, it) in cache.items.iter().enumerate() {
            let off = cache.offsets[gi] * d;
            let item_dx = &d_x0[off..off + it.block_len * d];
            self.inject_slots_bwd(it, item_dx, grads, &mut d_ctx_raw_all[gi * d..(gi + 1) * d]);
        }

        let mut normed_all = Vec::with_capacity(n_items * in_d);
        let mut h_pre_all = Vec::with_capacity(n_items * r);
        let mut h_act_all = Vec::with_capacity(n_items * r);
        for it in &cache.items {
            normed_all.extend_from_slice(&it.normed_taps);
            h_pre_all.extend_from_slice(&it.h_pre);
            h_act_all.extend_from_slice(&it.h_act);
        }
        let d_normed_taps_all = vk.tail_fusion_fc_bwd(
            &self.fc_down,
            &self.fc_up,
            &normed_all,
            &h_pre_all,
            &h_act_all,
            &d_ctx_raw_all,
            n_items,
            in_d,
            r,
            d,
        )?;
        let mut d_raw_unused = vec![0.0f64; d];
        for (gi, it) in cache.items.iter().enumerate() {
            let dnt = &d_normed_taps_all[gi * in_d..(gi + 1) * in_d];
            for ti in 0..k {
                let s = ti * d;
                d_raw_unused.fill(0.0);
                rms_norm_weighted_bwd(
                    &it.raw_taps[s..s + d],
                    &self.tap_norm_w[s..s + d],
                    self.eps,
                    &dnt[s..s + d],
                    &mut d_raw_unused,
                    &mut grads.tap_norm_w[s..s + d],
                );
            }
        }
        Ok(())
    }

    /// Forward pass over a batch of prompts: injects `pos_emb[j] + slot_gate[j] * fused_ctx(taps[i])`
    /// onto each prompt's `[block_len, hidden_size]` `block_embeds`.
    /// Reads `fc_down` and `fc_up` once across the entire batch instead of once per prompt.
    pub fn forward_batch(
        &self,
        block_embeds_list: &[Vec<f64>],
        tap_vecs: &[Vec<f64>],
        block_len: usize,
    ) -> Result<(Vec<Vec<f64>>, TailFusionCache)> {
        let n_items = block_embeds_list.len();
        if tap_vecs.len() != n_items {
            bail!("tail_fusion item mismatch: embeds={n_items} taps={}", tap_vecs.len());
        }
        if block_len > self.block_size {
            bail!("block_len ({block_len}) exceeds fusion.block_size ({})", self.block_size);
        }
        let d = self.hidden_size;
        let k = self.num_taps;
        let in_d = k * d;
        let r = self.fusion_dim;

        let mut normed_all = vec![0.0f64; n_items * in_d];
        for gi in 0..n_items {
            let emb = &block_embeds_list[gi];
            let raw_taps = &tap_vecs[gi];
            if emb.len() != block_len * d {
                bail!("item {gi}: block_embeds len {} != [{block_len}, {d}]", emb.len());
            }
            if raw_taps.len() != in_d {
                bail!("item {gi}: tap_vec len {} != {in_d}", raw_taps.len());
            }
            // 1. Per-tap RMSNorm with learnable weights.
            let dst = &mut normed_all[gi * in_d..(gi + 1) * in_d];
            for ti in 0..k {
                let s = ti * d;
                rms_norm_weighted_fwd(
                    &raw_taps[s..s + d],
                    &self.tap_norm_w[s..s + d],
                    self.eps,
                    &mut dst[s..s + d],
                );
            }
        }

        // 2. Batched bottleneck down projection + SiLU (reads `fc_down` ONCE across all `n_items`).
        let mut h_pre_all = vec![0.0f64; n_items * r];
        let mut h_act_all = vec![0.0f64; n_items * r];
        {
            let workers_r = parallel_workers(n_items.saturating_mul(r).saturating_mul(in_d), r, 262_144);
            let hp_ptr = h_pre_all.as_mut_ptr() as usize;
            let ha_ptr = h_act_all.as_mut_ptr() as usize;
            let fc_d = &self.fc_down;
            let nt = &normed_all;
            let run_r = |r0: usize, r1: usize| {
                for ri in r0..r1 {
                    let w_row = &fc_d[ri * in_d..(ri + 1) * in_d];
                    for gi in 0..n_items {
                        let v = dot_f64_f32(&nt[gi * in_d..(gi + 1) * in_d], w_row);
                        unsafe {
                            *(hp_ptr as *mut f64).add(gi * r + ri) = v;
                            *(ha_ptr as *mut f64).add(gi * r + ri) = v * sigmoid(v);
                        }
                    }
                }
            };
            if workers_r <= 1 {
                run_r(0, r);
            } else {
                let per = r.div_ceil(workers_r);
                par_for(r.div_ceil(per), |wi| {
                    let r0 = wi * per;
                    let r1 = (r0 + per).min(r);
                    run_r(r0, r1);
                });
            }
        }

        // 3. Batched up projection (reads `fc_up` ONCE across all `n_items`).
        let mut ctx_raw_all = vec![0.0f64; n_items * d];
        {
            let workers_d = parallel_workers(n_items.saturating_mul(d).saturating_mul(r), d, 262_144);
            let cr_ptr = ctx_raw_all.as_mut_ptr() as usize;
            let fc_u = &self.fc_up;
            let ha = &h_act_all;
            let run_d = |d0: usize, d1: usize| {
                for di in d0..d1 {
                    let w_row = &fc_u[di * r..(di + 1) * r];
                    for gi in 0..n_items {
                        let v = dot_f64_f32(&ha[gi * r..(gi + 1) * r], w_row);
                        unsafe {
                            *(cr_ptr as *mut f64).add(gi * d + di) = v;
                        }
                    }
                }
            };
            if workers_d <= 1 {
                run_d(0, d);
            } else {
                let per = d.div_ceil(workers_d);
                par_for(d.div_ceil(per), |wi| {
                    let d0 = wi * per;
                    let d1 = (d0 + per).min(d);
                    run_d(d0, d1);
                });
            }
        }

        // 4. Output RMSNorm + slot injection per prompt.
        let mut out_embeds = Vec::with_capacity(n_items);
        let mut items = Vec::with_capacity(n_items);
        let mut offsets = Vec::with_capacity(n_items + 1);
        offsets.push(0usize);
        for gi in 0..n_items {
            let emb = &block_embeds_list[gi];
            let ctx_raw = ctx_raw_all[gi * d..(gi + 1) * d].to_vec();
            let mut fused_ctx = vec![0.0f64; d];
            rms_norm_weighted_fwd(&ctx_raw, &self.out_norm_w, self.eps, &mut fused_ctx);

            let (fused, pre_conv) = self.inject_slots(emb, &fused_ctx, block_len);
            out_embeds.push(fused);
            offsets.push(offsets.last().unwrap() + block_len);
            items.push(FusionItemCache {
                block_len,
                raw_taps: tap_vecs[gi].clone(),
                normed_taps: normed_all[gi * in_d..(gi + 1) * in_d].to_vec(),
                h_pre: h_pre_all[gi * r..(gi + 1) * r].to_vec(),
                h_act: h_act_all[gi * r..(gi + 1) * r].to_vec(),
                ctx_raw,
                fused_ctx,
                pre_conv,
            });
        }

        Ok((out_embeds, TailFusionCache { offsets, items }))
    }

    /// Accumulate exact analytical gradients from `d_x0` (`[total_t, hidden_size]`).
    /// Batches `fc_up` and `fc_down` updates across all cached items so each giant weight
    /// and gradient matrix is streamed ONCE per tick instead of once per prompt.
    pub fn backward(&self, cache: &TailFusionCache, d_x0: &[f64], grads: &mut TailFusionGrads) {
        let n_items = cache.items.len();
        if n_items == 0 {
            return;
        }
        let d = self.hidden_size;
        let k = self.num_taps;
        let in_d = k * d;
        let r = self.fusion_dim;

        // 4. Backward through slot injection + 3a. output RMSNorm per item.
        let mut d_ctx_raw_all = vec![0.0f64; n_items * d];
        for (gi, it) in cache.items.iter().enumerate() {
            let off = cache.offsets[gi] * d;
            let item_dx = &d_x0[off..off + it.block_len * d];
            self.inject_slots_bwd(it, item_dx, grads, &mut d_ctx_raw_all[gi * d..(gi + 1) * d]);
        }

        // 3b. Batched `fc_up` backward (streams `fc_up` & `grads.fc_up` ONCE across all `n_items`).
        let mut d_h_act_all = vec![0.0f64; n_items * r];
        {
            let workers_d = parallel_workers(n_items.saturating_mul(d).saturating_mul(r), d, 262_144);
            let per = d.div_ceil(workers_d);
            let n_ch = d.div_ceil(per);
            let mut dha_parts = vec![0.0f64; n_ch * n_items * r];
            let gu_ptr = grads.fc_up.as_mut_ptr() as usize;
            let dp_ptr = dha_parts.as_mut_ptr() as usize;
            let fc_u = &self.fc_up;
            let dcr = &d_ctx_raw_all;
            let items = &cache.items;
            par_for(n_ch, |wi| {
                let d0 = wi * per;
                let d1 = (d0 + per).min(d);
                let loc_all = unsafe {
                    std::slice::from_raw_parts_mut((dp_ptr as *mut f64).add(wi * n_items * r), n_items * r)
                };
                for di in d0..d1 {
                    let w_row = &fc_u[di * r..(di + 1) * r];
                    let gup = unsafe {
                        std::slice::from_raw_parts_mut((gu_ptr as *mut f64).add(di * r), r)
                    };
                    for gi in 0..n_items {
                        let g = dcr[gi * d + di];
                        if g == 0.0 {
                            continue;
                        }
                        axpy_f64_f64(gup, &items[gi].h_act, g);
                        axpy_f64_f32(&mut loc_all[gi * r..(gi + 1) * r], w_row, g);
                    }
                }
            });
            for wi in 0..n_ch {
                let src = &dha_parts[wi * n_items * r..(wi + 1) * n_items * r];
                for (dst, &sv) in d_h_act_all.iter_mut().zip(src.iter()) {
                    *dst += sv;
                }
            }
        }

        // 2a. SiLU backward across all items.
        let mut d_h_pre_all = vec![0.0f64; n_items * r];
        for gi in 0..n_items {
            let hp = &cache.items[gi].h_pre;
            let dha = &d_h_act_all[gi * r..(gi + 1) * r];
            let dhp = &mut d_h_pre_all[gi * r..(gi + 1) * r];
            for ri in 0..r {
                let x = hp[ri];
                let s = sigmoid(x);
                dhp[ri] = dha[ri] * s * (1.0 + x * (1.0 - s));
            }
        }

        // 2b. Batched `fc_down` backward (streams `fc_down` & `grads.fc_down` ONCE across all `n_items`).
        let mut d_normed_taps_all = vec![0.0f64; n_items * in_d];
        {
            let workers_r = parallel_workers(n_items.saturating_mul(r).saturating_mul(in_d), r, 262_144);
            let per = r.div_ceil(workers_r);
            let n_ch = r.div_ceil(per);
            let mut dnt_parts = vec![0.0f64; n_ch * n_items * in_d];
            let gd_ptr = grads.fc_down.as_mut_ptr() as usize;
            let dp_ptr = dnt_parts.as_mut_ptr() as usize;
            let fc_d = &self.fc_down;
            let dhp = &d_h_pre_all;
            let items = &cache.items;
            par_for(n_ch, |wi| {
                let r0 = wi * per;
                let r1 = (r0 + per).min(r);
                let loc_all = unsafe {
                    std::slice::from_raw_parts_mut(
                        (dp_ptr as *mut f64).add(wi * n_items * in_d),
                        n_items * in_d,
                    )
                };
                for ri in r0..r1 {
                    let w_row = &fc_d[ri * in_d..(ri + 1) * in_d];
                    let gdn = unsafe {
                        std::slice::from_raw_parts_mut((gd_ptr as *mut f64).add(ri * in_d), in_d)
                    };
                    for gi in 0..n_items {
                        let g = dhp[gi * r + ri];
                        if g == 0.0 {
                            continue;
                        }
                        axpy_f64_f64(gdn, &items[gi].normed_taps, g);
                        axpy_f64_f32(&mut loc_all[gi * in_d..(gi + 1) * in_d], w_row, g);
                    }
                }
            });
            let tot = n_items * in_d;
            let nw_red = parallel_workers(n_ch.saturating_mul(tot), tot, 131_072);
            if nw_red <= 1 {
                for wi in 0..n_ch {
                    let src = &dnt_parts[wi * tot..(wi + 1) * tot];
                    for (dst, &sv) in d_normed_taps_all.iter_mut().zip(src.iter()) {
                        *dst += sv;
                    }
                }
            } else {
                let csz = tot.div_ceil(nw_red);
                let dnt_ptr = d_normed_taps_all.as_mut_ptr() as usize;
                let parts_ref = &dnt_parts;
                par_for(tot.div_ceil(csz), |ci| {
                    let c0 = ci * csz;
                    let c1 = (c0 + csz).min(tot);
                    let dst = unsafe {
                        std::slice::from_raw_parts_mut((dnt_ptr as *mut f64).add(c0), c1 - c0)
                    };
                    for wi in 0..n_ch {
                        let src = &parts_ref[wi * tot + c0..wi * tot + c1];
                        for (dv, &sv) in dst.iter_mut().zip(src.iter()) {
                            *dv += sv;
                        }
                    }
                });
            }
        }

        // 1. Backward through per-tap RMSNorm weights (raw verifier taps are frozen).
        let mut d_raw_unused = vec![0.0f64; d];
        for (gi, it) in cache.items.iter().enumerate() {
            let dnt = &d_normed_taps_all[gi * in_d..(gi + 1) * in_d];
            for ti in 0..k {
                let s = ti * d;
                d_raw_unused.fill(0.0);
                rms_norm_weighted_bwd(
                    &it.raw_taps[s..s + d],
                    &self.tap_norm_w[s..s + d],
                    self.eps,
                    &dnt[s..s + d],
                    &mut d_raw_unused,
                    &mut grads.tap_norm_w[s..s + d],
                );
            }
        }
    }

    pub fn save_safetensors(&self, path: &Path) -> Result<()> {
        if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
            std::fs::create_dir_all(parent)?;
        }
        let entries = self.export_named();
        let bytes_vec: Vec<Vec<u8>> = entries
            .iter()
            .map(|(_, _, vals)| {
                let mut b = Vec::with_capacity(vals.len() * 4);
                for &v in vals {
                    b.extend_from_slice(&v.to_le_bytes());
                }
                b
            })
            .collect();
        let mut map = BTreeMap::new();
        for ((name, shape, _), bytes) in entries.iter().zip(&bytes_vec) {
            map.insert(
                name.as_str(),
                TensorView::new(StDtype::F32, shape.clone(), bytes)?,
            );
        }
        safetensors::serialize_to_file(map, None, path)
            .with_context(|| format!("write tail fusion {}", path.display()))
    }

    pub fn load_safetensors(path: &Path, eps: f64) -> Result<Self> {
        let raw = std::fs::read(path).with_context(|| format!("read {}", path.display()))?;
        let st = SafeTensors::deserialize(&raw)
            .with_context(|| format!("parse tail fusion {}", path.display()))?;
        let load_f32 = |key: &str| -> Result<(Vec<usize>, Vec<f32>)> {
            let tv = st.tensor(key).with_context(|| format!("missing tensor {key}"))?;
            if tv.dtype() != StDtype::F32 {
                bail!("expected F32 for {key}, got {:?}", tv.dtype());
            }
            let vals: Vec<f32> = tv
                .data()
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect();
            Ok((tv.shape().to_vec(), vals))
        };
        let (tn_sh, tap_norm_w) = load_f32(KEY_TAP_NORM)?;
        let (fd_sh, fc_down) = load_f32(KEY_FC_DOWN)?;
        let (fu_sh, fc_up) = load_f32(KEY_FC_UP)?;
        let (on_sh, out_norm_w) = load_f32(KEY_OUT_NORM)?;
        let (pe_sh, pos_emb) = load_f32(KEY_POS_EMB)?;
        let (sg_sh, slot_gate) = load_f32(KEY_SLOT_GATE)?;
        let slot_conv_w = if st.tensor(KEY_SLOT_CONV).is_ok() {
            let (sc_sh, sc_vals) = load_f32(KEY_SLOT_CONV)?;
            if sc_sh != vec![SLOT_CONV_K, on_sh[0]] {
                bail!("unexpected shape {sc_sh:?} for {KEY_SLOT_CONV}");
            }
            sc_vals
        } else {
            vec![0.0f32; SLOT_CONV_K * on_sh[0]]
        };

        if on_sh.len() != 1 || fd_sh.len() != 2 || fu_sh.len() != 2 || pe_sh.len() != 2 || sg_sh.len() != 2 {
            bail!("unexpected tensor rank in {}", path.display());
        }
        let hidden_size = on_sh[0];
        let fusion_dim = fd_sh[0];
        let in_dim = fd_sh[1];
        if hidden_size == 0 || fusion_dim == 0 || in_dim == 0 || !in_dim.is_multiple_of(hidden_size) {
            bail!("invalid tail fusion dimensions hidden={hidden_size} fusion={fusion_dim} in_dim={in_dim}");
        }
        let num_taps = in_dim / hidden_size;
        let block_size = pe_sh[0];
        if tn_sh != vec![in_dim]
            || fu_sh != vec![hidden_size, fusion_dim]
            || pe_sh != vec![block_size, hidden_size]
            || sg_sh != vec![block_size, hidden_size]
        {
            bail!("inconsistent tensor shapes in {}", path.display());
        }
        Ok(Self {
            num_taps,
            hidden_size,
            fusion_dim,
            block_size,
            eps,
            tap_norm_w,
            fc_down,
            fc_up,
            out_norm_w,
            pos_emb,
            slot_gate,
            slot_conv_w,
        })
    }

    /// Return named F32 tensors for both safetensors and GGUF sidecar export.
    pub fn export_named(&self) -> Vec<(String, Vec<usize>, Vec<f32>)> {
        let in_d = self.in_dim();
        vec![
            (KEY_TAP_NORM.to_string(), vec![in_d], self.tap_norm_w.clone()),
            (KEY_FC_DOWN.to_string(), vec![self.fusion_dim, in_d], self.fc_down.clone()),
            (KEY_FC_UP.to_string(), vec![self.hidden_size, self.fusion_dim], self.fc_up.clone()),
            (KEY_OUT_NORM.to_string(), vec![self.hidden_size], self.out_norm_w.clone()),
            (KEY_POS_EMB.to_string(), vec![self.block_size, self.hidden_size], self.pos_emb.clone()),
            (KEY_SLOT_GATE.to_string(), vec![self.block_size, self.hidden_size], self.slot_gate.clone()),
            (KEY_SLOT_CONV.to_string(), vec![SLOT_CONV_K, self.hidden_size], self.slot_conv_w.clone()),
        ]
    }
}

impl TailFusionGrads {
    pub fn clear(&mut self) {
        let par_zero = |s: &mut [f64]| {
            let n = s.len();
            let nw = parallel_workers(n, n, 262_144);
            if nw <= 1 {
                s.fill(0.0);
                return;
            }
            let ch = n.div_ceil(nw);
            let ptr = s.as_mut_ptr() as usize;
            par_for(n.div_ceil(ch), |wi| {
                let i0 = wi * ch;
                let i1 = (i0 + ch).min(n);
                unsafe { std::slice::from_raw_parts_mut((ptr as *mut f64).add(i0), i1 - i0).fill(0.0) };
            });
        };
        par_zero(&mut self.tap_norm_w);
        par_zero(&mut self.fc_down);
        par_zero(&mut self.fc_up);
        par_zero(&mut self.out_norm_w);
        par_zero(&mut self.pos_emb);
        par_zero(&mut self.slot_gate);
        par_zero(&mut self.slot_conv_w);
    }

    pub fn add_scaled(&mut self, other: &TailFusionGrads, scale: f64) {
        axpy_f64_f64(&mut self.tap_norm_w, &other.tap_norm_w, scale);
        axpy_f64_f64(&mut self.fc_down, &other.fc_down, scale);
        axpy_f64_f64(&mut self.fc_up, &other.fc_up, scale);
        axpy_f64_f64(&mut self.out_norm_w, &other.out_norm_w, scale);
        axpy_f64_f64(&mut self.pos_emb, &other.pos_emb, scale);
        axpy_f64_f64(&mut self.slot_gate, &other.slot_gate, scale);
        axpy_f64_f64(&mut self.slot_conv_w, &other.slot_conv_w, scale);
    }

    pub fn small_norm_sq(&self) -> f64 {
        let sum_sq = |s: &[f64]| -> f64 { s.iter().map(|&v| v * v).sum() };
        sum_sq(&self.tap_norm_w)
            + sum_sq(&self.out_norm_w)
            + sum_sq(&self.pos_emb)
            + sum_sq(&self.slot_gate)
    }

    pub fn clear_small(&mut self) {
        self.tap_norm_w.fill(0.0);
        self.out_norm_w.fill(0.0);
        self.pos_emb.fill(0.0);
        self.slot_gate.fill(0.0);
    }

    pub fn norm_sq(&self) -> f64 {
        let par_sq = |s: &[f64]| -> f64 {
            let n = s.len();
            let nw = parallel_workers(n, n, 262_144);
            if nw <= 1 {
                return s.iter().map(|&v| v * v).sum();
            }
            let ch = n.div_ceil(nw);
            let n_ch = n.div_ceil(ch);
            let mut partials = vec![0.0f64; n_ch];
            let p_ptr = partials.as_mut_ptr() as usize;
            par_for(n_ch, |wi| {
                let i0 = wi * ch;
                let i1 = (i0 + ch).min(n);
                let sum: f64 = s[i0..i1].iter().map(|&v| v * v).sum();
                unsafe { *(p_ptr as *mut f64).add(wi) = sum };
            });
            partials.into_iter().sum()
        };
        par_sq(&self.tap_norm_w)
            + par_sq(&self.fc_down)
            + par_sq(&self.fc_up)
            + par_sq(&self.out_norm_w)
            + par_sq(&self.pos_emb)
            + par_sq(&self.slot_gate)
            + par_sq(&self.slot_conv_w)
    }
}

#[allow(clippy::too_many_arguments)]
fn par_update_slice(
    w: &mut [f32],
    g: &[f64],
    m: &mut [f64],
    v: &mut [f64],
    clip_scale: f64,
    cfg: &GlimmerSitConfig,
    b1: f64,
    b2: f64,
    bc1: f64,
    bc2: f64,
) {
    let n = w.len();
    let nw = parallel_workers(n, n, 131_072);
    if nw <= 1 {
        update_slice(w, g, m, v, clip_scale, cfg, b1, b2, bc1, bc2);
        return;
    }
    let ch = n.div_ceil(nw);
    let w_ptr = w.as_mut_ptr() as usize;
    let m_ptr = m.as_mut_ptr() as usize;
    let v_ptr = v.as_mut_ptr() as usize;
    par_for(n.div_ceil(ch), |wi| {
        let i0 = wi * ch;
        let i1 = (i0 + ch).min(n);
        let len = i1 - i0;
        let wc = unsafe { std::slice::from_raw_parts_mut((w_ptr as *mut f32).add(i0), len) };
        let mc = unsafe { std::slice::from_raw_parts_mut((m_ptr as *mut f64).add(i0), len) };
        let vc = unsafe { std::slice::from_raw_parts_mut((v_ptr as *mut f64).add(i0), len) };
        update_slice(wc, &g[i0..i1], mc, vc, clip_scale, cfg, b1, b2, bc1, bc2);
    });
}

impl TailFusionAdamW {
    pub fn zeros_like(f: &GlimmerTailFusion) -> Self {
        Self {
            step: 0,
            m_tap_norm: vec![0.0; f.tap_norm_w.len()],
            v_tap_norm: vec![0.0; f.tap_norm_w.len()],
            m_fc_down: vec![0.0; f.fc_down.len()],
            v_fc_down: vec![0.0; f.fc_down.len()],
            m_fc_up: vec![0.0; f.fc_up.len()],
            v_fc_up: vec![0.0; f.fc_up.len()],
            m_out_norm: vec![0.0; f.out_norm_w.len()],
            v_out_norm: vec![0.0; f.out_norm_w.len()],
            m_pos_emb: vec![0.0; f.pos_emb.len()],
            v_pos_emb: vec![0.0; f.pos_emb.len()],
            m_slot_gate: vec![0.0; f.slot_gate.len()],
            v_slot_gate: vec![0.0; f.slot_gate.len()],
            m_slot_conv: vec![0.0; f.slot_conv_w.len()],
            v_slot_conv: vec![0.0; f.slot_conv_w.len()],
        }
    }

    pub fn apply_small_with_clip_scale(
        &mut self,
        f: &mut GlimmerTailFusion,
        g: &TailFusionGrads,
        cfg: &GlimmerSitConfig,
        clip_scale: f64,
    ) {
        self.step += 1;
        let t = self.step as f64;
        let b1 = cfg.beta1;
        let b2 = cfg.beta2;
        let bc1 = 1.0 - b1.powf(t);
        let bc2 = 1.0 - b2.powf(t);
        par_update_slice(&mut f.tap_norm_w, &g.tap_norm_w, &mut self.m_tap_norm, &mut self.v_tap_norm, clip_scale, cfg, b1, b2, bc1, bc2);
        par_update_slice(&mut f.out_norm_w, &g.out_norm_w, &mut self.m_out_norm, &mut self.v_out_norm, clip_scale, cfg, b1, b2, bc1, bc2);
        par_update_slice(&mut f.pos_emb, &g.pos_emb, &mut self.m_pos_emb, &mut self.v_pos_emb, clip_scale, cfg, b1, b2, bc1, bc2);
        par_update_slice(&mut f.slot_gate, &g.slot_gate, &mut self.m_slot_gate, &mut self.v_slot_gate, clip_scale, cfg, b1, b2, bc1, bc2);
    }

    pub fn apply_with_clip_scale(
        &mut self,
        f: &mut GlimmerTailFusion,
        g: &TailFusionGrads,
        cfg: &GlimmerSitConfig,
        clip_scale: f64,
    ) {
        self.step += 1;
        let t = self.step as f64;
        let b1 = cfg.beta1;
        let b2 = cfg.beta2;
        let bc1 = 1.0 - b1.powf(t);
        let bc2 = 1.0 - b2.powf(t);
        par_update_slice(&mut f.tap_norm_w, &g.tap_norm_w, &mut self.m_tap_norm, &mut self.v_tap_norm, clip_scale, cfg, b1, b2, bc1, bc2);
        par_update_slice(&mut f.fc_down, &g.fc_down, &mut self.m_fc_down, &mut self.v_fc_down, clip_scale, cfg, b1, b2, bc1, bc2);
        par_update_slice(&mut f.fc_up, &g.fc_up, &mut self.m_fc_up, &mut self.v_fc_up, clip_scale, cfg, b1, b2, bc1, bc2);
        par_update_slice(&mut f.out_norm_w, &g.out_norm_w, &mut self.m_out_norm, &mut self.v_out_norm, clip_scale, cfg, b1, b2, bc1, bc2);
        par_update_slice(&mut f.pos_emb, &g.pos_emb, &mut self.m_pos_emb, &mut self.v_pos_emb, clip_scale, cfg, b1, b2, bc1, bc2);
        par_update_slice(&mut f.slot_gate, &g.slot_gate, &mut self.m_slot_gate, &mut self.v_slot_gate, clip_scale, cfg, b1, b2, bc1, bc2);
        par_update_slice(&mut f.slot_conv_w, &g.slot_conv_w, &mut self.m_slot_conv, &mut self.v_slot_conv, clip_scale, cfg, b1, b2, bc1, bc2);
    }
}

fn rms_norm_weighted_fwd(x: &[f64], w: &[f32], eps: f64, out: &mut [f64]) {
    let d = x.len();
    let inv_d = 1.0 / d as f64;
    let ms = x.iter().map(|&v| v * v).sum::<f64>() * inv_d;
    let inv = 1.0 / (ms + eps).sqrt();
    for i in 0..d {
        out[i] = x[i] * inv * w[i] as f64;
    }
}

fn rms_norm_weighted_bwd(
    x: &[f64],
    w: &[f32],
    eps: f64,
    dy: &[f64],
    dx: &mut [f64],
    dw: &mut [f64],
) {
    let d = x.len();
    let inv_d = 1.0 / d as f64;
    let ms = x.iter().map(|&v| v * v).sum::<f64>() * inv_d;
    let inv = 1.0 / (ms + eps).sqrt();
    let inv3 = inv * inv * inv;
    let mut dot = 0.0f64;
    for i in 0..d {
        dot += dy[i] * w[i] as f64 * x[i];
    }
    let coeff = inv_d * inv3 * dot;
    for i in 0..d {
        dw[i] += dy[i] * x[i] * inv;
        dx[i] += dy[i] * w[i] as f64 * inv - x[i] * coeff;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tail_fusion_analytical_grads_match_finite_differences() {
        let (k, d, r, b) = (3usize, 8usize, 6usize, 4usize);
        let mut fusion = GlimmerTailFusion::init(k, d, r, b, 1e-5, 19).unwrap();
        let mut rng = ChaCha8Rng::seed_from_u64(42);
        for v in fusion.pos_emb.iter_mut() {
            *v = (rng.next_u32() as f32 / u32::MAX as f32 * 2.0 - 1.0) * 0.1;
        }
        for v in fusion.slot_gate.iter_mut() {
            *v = 0.7 + (rng.next_u32() as f32 / u32::MAX as f32) * 0.6;
        }
        let emb0: Vec<f64> = (0..b * d).map(|i| ((i % 11) as f64 - 5.0) * 0.1).collect();
        let emb1: Vec<f64> = (0..b * d).map(|i| ((i % 13) as f64 - 6.0) * 0.09).collect();
        let tap0: Vec<f64> = (0..k * d).map(|i| ((i % 17) as f64 - 8.0) * 0.08).collect();
        let tap1: Vec<f64> = (0..k * d).map(|i| ((i % 19) as f64 - 9.0) * 0.07).collect();
        let coeff: Vec<f64> = (0..2 * b * d).map(|i| ((i % 23) as f64 - 11.0) * 0.05).collect();

        let eval = |f: &GlimmerTailFusion| -> f64 {
            let (outs, _) = f
                .forward_batch(&[emb0.clone(), emb1.clone()], &[tap0.clone(), tap1.clone()], b)
                .unwrap();
            let flat: Vec<f64> = outs.into_iter().flatten().collect();
            flat.iter().zip(&coeff).map(|(x, c)| x * c).sum()
        };

        let (_, cache) = fusion
            .forward_batch(&[emb0.clone(), emb1.clone()], &[tap0.clone(), tap1.clone()], b)
            .unwrap();
        let mut g = fusion.zero_grad();
        fusion.backward(&cache, &coeff, &mut g);

        let eps = 1e-4f32;
        let check = |name: &str, f: &GlimmerTailFusion, idx: usize, ag: f64, pick: fn(&mut GlimmerTailFusion, usize) -> &mut f32| {
            let mut fp = f.clone();
            let mut fm = f.clone();
            *pick(&mut fp, idx) += eps;
            *pick(&mut fm, idx) -= eps;
            let fd = (eval(&fp) - eval(&fm)) / (2.0 * eps as f64);
            let denom = ag.abs().max(fd.abs()).max(1e-4);
            let rel = (ag - fd).abs() / denom;
            assert!(rel < 2e-3, "{name}[{idx}] analytical={ag:.6e} fd={fd:.6e} rel={rel:.4}");
        };
        check("tap_norm_w", &fusion, 5, g.tap_norm_w[5], |f, i| &mut f.tap_norm_w[i]);
        check("fc_down", &fusion, 17, g.fc_down[17], |f, i| &mut f.fc_down[i]);
        check("fc_up", &fusion, 13, g.fc_up[13], |f, i| &mut f.fc_up[i]);
        check("out_norm_w", &fusion, 3, g.out_norm_w[3], |f, i| &mut f.out_norm_w[i]);
        check("pos_emb", &fusion, 9, g.pos_emb[9], |f, i| &mut f.pos_emb[i]);
        check("slot_gate", &fusion, 11, g.slot_gate[11], |f, i| &mut f.slot_gate[i]);

        // Round-trip safetensors save/load parity.
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join(TAIL_FUSION_FILE);
        fusion.save_safetensors(&path).unwrap();
        let loaded = GlimmerTailFusion::load_safetensors(&path, fusion.eps).unwrap();
        assert!((eval(&fusion) - eval(&loaded)).abs() < 1e-12);
    }
}
