// SPDX-License-Identifier: Apache-2.0
//! Streaming front-cache (`glimmer-cache`) and tail-only LoRA sit support for Muse Glimmer 1.5.
//!
//! Because House Extra writes only `48..=51` and Register Kit writes only `40..=47`, the frozen
//! prefix `0..split_layer` runs **once**, streaming one transformer layer at a time off disk
//! (peak RAM ≈ 1 layer + embeddings). The resulting BF16 hidden states feed tail-only sits
//! that hold just `split_layer..num_hidden_layers` + `output_norm` + `lm_head` in memory.

use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::Path;

use anyhow::{bail, Context, Result};
use half::bf16;
use safetensors::tensor::{Dtype as StDtype, TensorView};
use safetensors::SafeTensors;
use serde::{Deserialize, Serialize};

use crate::glimmer::body::{GlimmerBackend, GlimmerBody, GlimmerLayer, GlimmerLora, GlimmerLoraGrads};
use crate::glimmer::config::GlimmerConfig;
use crate::glimmer::load::ShardedSafetensors;
use crate::glimmer::sit::GlimmerSitRow;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct HiddenCacheMeta {
    pub split_layer: usize,
    pub hidden_size: usize,
    pub rows: Vec<CachedRowMeta>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CachedRowMeta {
    pub row_index: usize,
    pub ids: Vec<u32>,
    pub loss_mask: Vec<bool>,
}

/// One row's cached entry hidden state entering `split_layer` (`[T, hidden_size]` BF16).
#[derive(Clone, Debug)]
pub struct CachedHiddenRow {
    pub ids: Vec<u32>,
    pub loss_mask: Vec<bool>,
    pub h_bf16: Vec<u16>,
}

/// Load a single transformer layer `i` from a sharded safetensors reader.
pub fn load_single_layer(st: &mut ShardedSafetensors, cfg: &GlimmerConfig, i: usize) -> Result<GlimmerLayer> {
    use crate::glimmer::body::Bf16Mat;
    let h = cfg.hidden_size;
    let inter = cfg.intermediate_size;
    let qd = cfg.q_dim();
    let kvd = cfg.kv_dim();
    let p = format!("model.language_model.layers.{i}");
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
        q_proj: Bf16Mat::from_bf16(
            qd,
            h,
            st.read_bf16(&format!("{p}.self_attn.q_proj.weight"), &[qd, h])?,
        ),
        k_proj: Bf16Mat::from_bf16(
            kvd,
            h,
            st.read_bf16(&format!("{p}.self_attn.k_proj.weight"), &[kvd, h])?,
        ),
        v_proj: Bf16Mat::from_bf16(
            kvd,
            h,
            st.read_bf16(&format!("{p}.self_attn.v_proj.weight"), &[kvd, h])?,
        ),
        gate_proj: Bf16Mat::from_bf16(
            qd,
            h,
            st.read_bf16(&format!("{p}.self_attn.gate_proj.weight"), &[qd, h])?,
        ),
        o_proj: Bf16Mat::from_bf16(
            h,
            qd,
            st.read_bf16(&format!("{p}.self_attn.o_proj.weight"), &[h, qd])?,
        ),
        ff_gate_proj: Bf16Mat::from_bf16(
            inter,
            h,
            st.read_bf16(&format!("{p}.mlp.gate_proj.weight"), &[inter, h])?,
        ),
        ff_up_proj: Bf16Mat::from_bf16(
            inter,
            h,
            st.read_bf16(&format!("{p}.mlp.up_proj.weight"), &[inter, h])?,
        ),
        ff_down_proj: Bf16Mat::from_bf16(
            h,
            inter,
            st.read_bf16(&format!("{p}.mlp.down_proj.weight"), &[h, inter])?,
        ),
    })
}

/// Stream layers `0..split_layer` one layer at a time over `rows` and save BF16 hidden states
/// to `out_dir/hid.safetensors` + `out_dir/meta.json`.
pub fn build_hidden_cache(
    model_dir: &Path,
    cfg: &GlimmerConfig,
    rows: &[GlimmerSitRow],
    split_layer: usize,
    out_dir: &Path,
    backend: GlimmerBackend<'_>,
) -> Result<()> {
    use crate::glimmer::body::{forward_embed_norm, Bf16Mat};
    cfg.validate()?;
    if split_layer == 0 || split_layer >= cfg.num_hidden_layers {
        bail!(
            "split_layer ({split_layer}) must be in 1..{}",
            cfg.num_hidden_layers
        );
    }
    if rows.is_empty() {
        bail!("cannot build hidden cache from empty rows");
    }
    let mut st = ShardedSafetensors::open_dir(model_dir)?;
    let v = cfg.vocab_size;
    let h = cfg.hidden_size;
    let embed = Bf16Mat::from_bf16(
        v,
        h,
        st.read_bf16("model.language_model.embed_tokens.weight", &[v, h])?,
    );
    let mut states: Vec<Vec<f64>> = rows
        .iter()
        .map(|r| forward_embed_norm(cfg, &embed, &r.ids))
        .collect::<Result<Vec<_>>>()?;
    drop(embed);

    for l in 0..split_layer {
        let t0 = std::time::Instant::now();
        let layer = load_single_layer(&mut st, cfg, l)?;
        // Pack sequences up to MAX_CHUNK_TOKENS (and MAX_CHUNK_ROWS) so peak scratch stays bounded
        // on long-context packs while still reading each weight matrix only a few times per layer.
        const MAX_CHUNK_ROWS: usize = 64;
        const MAX_CHUNK_TOKENS: usize = 16_384;
        let mut start = 0;
        while start < rows.len() {
            let mut end = start;
            let mut tok_sum = 0usize;
            while end < rows.len() && (end - start) < MAX_CHUNK_ROWS {
                let n = rows[end].ids.len();
                if end > start && tok_sum + n > MAX_CHUNK_TOKENS {
                    break;
                }
                tok_sum += n;
                end += 1;
            }
            let lens: Vec<usize> = rows[start..end].iter().map(|r| r.ids.len()).collect();
            crate::glimmer::body::forward_one_layer_batch_on(
                cfg,
                &layer,
                l,
                &mut states[start..end],
                &lens,
                backend,
            )?;
            start = end;
        }
        // Release streamed layer weights from GPU before loading the next layer (peak ≈ 1 layer).
        backend.clear_weight_cache();
        eprintln!(
            "glimmer-cache layer={l}/{} done in {:.2}s",
            split_layer - 1,
            t0.elapsed().as_secs_f64()
        );
    }

    write_hidden_cache(out_dir, split_layer, h, rows, &states)
}

pub fn write_hidden_cache(
    out_dir: &Path,
    split_layer: usize,
    hidden_size: usize,
    rows: &[GlimmerSitRow],
    states: &[Vec<f64>],
) -> Result<()> {
    std::fs::create_dir_all(out_dir)?;
    let mut raw_owned: Vec<(String, Vec<usize>, Vec<u8>)> = Vec::with_capacity(rows.len());
    let mut meta_rows = Vec::with_capacity(rows.len());
    for (i, (r, s)) in rows.iter().zip(states).enumerate() {
        let mut bytes = Vec::with_capacity(s.len() * 2);
        for &val in s {
            bytes.extend_from_slice(&bf16::from_f32(val as f32).to_bits().to_le_bytes());
        }
        raw_owned.push((format!("h.{i}"), vec![r.ids.len(), hidden_size], bytes));
        meta_rows.push(CachedRowMeta {
            row_index: i,
            ids: r.ids.clone(),
            loss_mask: r.loss_mask.clone(),
        });
    }
    let views: Vec<(&str, TensorView<'_>)> = raw_owned
        .iter()
        .map(|(n, shape, b)| Ok((n.as_str(), TensorView::new(StDtype::BF16, shape.clone(), b)?)))
        .collect::<Result<Vec<_>>>()?;
    safetensors::serialize_to_file(views, None, &out_dir.join("hid.safetensors"))
        .with_context(|| format!("write hid.safetensors in {}", out_dir.display()))?;
    let meta = HiddenCacheMeta {
        split_layer,
        hidden_size,
        rows: meta_rows,
    };
    std::fs::write(out_dir.join("meta.json"), serde_json::to_string_pretty(&meta)?)?;
    Ok(())
}

/// Read a hidden cache directory back into memory.
pub fn load_hidden_cache(dir: &Path) -> Result<(usize, Vec<CachedHiddenRow>)> {
    let meta: HiddenCacheMeta = serde_json::from_str(
        &std::fs::read_to_string(dir.join("meta.json"))
            .with_context(|| format!("read meta.json in {}", dir.display()))?,
    )?;
    let bytes = std::fs::read(dir.join("hid.safetensors"))
        .with_context(|| format!("read hid.safetensors in {}", dir.display()))?;
    let st = SafeTensors::deserialize(&bytes)?;
    let mut out = Vec::with_capacity(meta.rows.len());
    for rm in meta.rows {
        let view = st.tensor(&format!("h.{}", rm.row_index))?;
        if view.dtype() != StDtype::BF16 {
            bail!("expected BF16 hidden cache tensor h.{}", rm.row_index);
        }
        let h_bf16: Vec<u16> = view
            .data()
            .chunks_exact(2)
            .map(|c| u16::from_le_bytes([c[0], c[1]]))
            .collect();
        out.push(CachedHiddenRow {
            ids: rm.ids,
            loss_mask: rm.loss_mask,
            h_bf16,
        });
    }
    Ok((meta.split_layer, out))
}

/// Tail-only body holding only layers `start_layer..num_hidden_layers`, `output_norm`, and `lm_head`.
pub struct GlimmerTail {
    pub cfg: GlimmerConfig,
    pub start_layer: usize,
    pub layers: Vec<GlimmerLayer>,
    pub output_norm: Vec<f32>,
    pub lm_head: crate::glimmer::body::Bf16Mat,
}

impl GlimmerTail {
    pub fn load_from_dir(dir: &Path, cfg: GlimmerConfig, start_layer: usize) -> Result<Self> {
        Self::load_from_dir_on(dir, cfg, start_layer, GlimmerBackend::Cpu)
    }

    /// Load tail layers `start_layer..num_hidden_layers` and `lm_head`, optionally adopting each
    /// layer and `lm_head` directly into resident backend slabs as it loads so peak RAM stays ~1x
    /// instead of 2x (`~21.5 GiB` instead of `~41 GiB` for a 20-layer 30B tail on Vulkan UMA).
    pub fn load_from_dir_on(
        dir: &Path,
        cfg: GlimmerConfig,
        start_layer: usize,
        backend: GlimmerBackend<'_>,
    ) -> Result<Self> {
        use crate::glimmer::body::Bf16Mat;
        cfg.validate()?;
        if start_layer >= cfg.num_hidden_layers {
            bail!(
                "start_layer ({start_layer}) >= num_hidden_layers ({})",
                cfg.num_hidden_layers
            );
        }
        let mut st = ShardedSafetensors::open_dir(dir)?;
        let h = cfg.hidden_size;
        let v = cfg.vocab_size;
        let mut lm_head = Bf16Mat::from_bf16(v, h, st.read_bf16("lm_head.weight", &[v, h])?);
        let mut adopted_bytes = 0usize;
        let mut adopted_slabs = 0usize;
        if let Some(b) = backend.adopt_mat_slab(&mut lm_head)? {
            adopted_bytes += b;
            adopted_slabs += 1;
        }
        let output_norm = st.read_f32_with_shift("model.language_model.norm.weight", &[h], true)?;
        let mut layers = Vec::with_capacity(cfg.num_hidden_layers - start_layer);
        for l in start_layer..cfg.num_hidden_layers {
            let mut layer = load_single_layer(&mut st, &cfg, l)?;
            if let Some(b) = backend.adopt_layer_slab(&mut layer)? {
                adopted_bytes += b;
                adopted_slabs += 1;
            }
            layers.push(layer);
        }
        if adopted_slabs > 0 {
            eprintln!(
                "GlimmerVulkan: streamed {} slabs ({:.2} GiB) directly into resident DEVICE_LOCAL+HOST_VISIBLE memory",
                adopted_slabs,
                adopted_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            );
        }
        Ok(Self {
            cfg,
            start_layer,
            layers,
            output_norm,
            lm_head,
        })
    }

    pub fn from_body(body: &GlimmerBody, start_layer: usize) -> Self {
        Self {
            cfg: body.cfg.clone(),
            start_layer,
            layers: body.layers[start_layer..].to_vec(),
            output_norm: body.output_norm.clone(),
            lm_head: body.lm_head.clone(),
        }
    }

    /// Forward + backward through `start_layer..num_hidden_layers` only, optionally carrying a
    /// frozen `keep_lora` (e.g. House Extra on `48..=51` while training Register Kit on `40..=47`).
    pub fn forward_loss_and_grads(
        &self,
        row: &CachedHiddenRow,
        lora: &GlimmerLora,
        keep_lora: Option<&GlimmerLora>,
    ) -> Result<(f64, usize, GlimmerLoraGrads)> {
        self.forward_loss_and_grads_on(row, lora, keep_lora, GlimmerBackend::Cpu)
    }

    pub fn forward_loss_and_grads_on(
        &self,
        row: &CachedHiddenRow,
        lora: &GlimmerLora,
        keep_lora: Option<&GlimmerLora>,
        backend: GlimmerBackend<'_>,
    ) -> Result<(f64, usize, GlimmerLoraGrads)> {
        let (ce, _kl, n_sup, grads) = self.forward_ce_kl_loss_and_grads_on(
            row, lora, keep_lora, 0.0, false, backend,
        )?;
        Ok((ce, n_sup, grads))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn compute_ref_sup_in_on(
        &self,
        row: &CachedHiddenRow,
        keep_lora: Option<&GlimmerLora>,
        backend: GlimmerBackend<'_>,
    ) -> Result<Vec<f32>> {
        let h0: Vec<f64> = row
            .h_bf16
            .iter()
            .map(|&b| bf16::from_bits(b).to_f32() as f64)
            .collect();
        crate::glimmer::body::tail_compute_ref_sup_in_on(
            &self.cfg,
            self.start_layer,
            &self.layers,
            &self.output_norm,
            &row.ids,
            &row.loss_mask,
            &h0,
            keep_lora,
            backend,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn forward_ce_kl_loss_and_grads_on(
        &self,
        row: &CachedHiddenRow,
        lora: &GlimmerLora,
        keep_lora: Option<&GlimmerLora>,
        kl_beta: f64,
        need_kl_metric: bool,
        backend: GlimmerBackend<'_>,
    ) -> Result<(f64, f64, usize, GlimmerLoraGrads)> {
        self.forward_ce_kl_loss_and_grads_with_ref_on(
            row, None, lora, keep_lora, kl_beta, need_kl_metric, backend,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn forward_ce_kl_loss_and_grads_with_ref_on(
        &self,
        row: &CachedHiddenRow,
        cached_ref_sup_in: Option<&[f32]>,
        lora: &GlimmerLora,
        keep_lora: Option<&GlimmerLora>,
        kl_beta: f64,
        need_kl_metric: bool,
        backend: GlimmerBackend<'_>,
    ) -> Result<(f64, f64, usize, GlimmerLoraGrads)> {
        let h0: Vec<f64> = row
            .h_bf16
            .iter()
            .map(|&b| bf16::from_bits(b).to_f32() as f64)
            .collect();
        crate::glimmer::body::tail_ce_kl_loss_and_grads_with_ref_on(
            &self.cfg,
            self.start_layer,
            &self.layers,
            &self.output_norm,
            &self.lm_head,
            &row.ids,
            &row.loss_mask,
            &h0,
            lora,
            keep_lora,
            kl_beta,
            need_kl_metric,
            cached_ref_sup_in,
            backend,
        )
    }

    pub fn eval_ce_kl_on(
        &self,
        row: &CachedHiddenRow,
        lora: &GlimmerLora,
        keep_lora: Option<&GlimmerLora>,
        backend: GlimmerBackend<'_>,
    ) -> Result<(f64, f64, usize)> {
        self.eval_ce_kl_with_ref_on(row, None, lora, keep_lora, backend)
    }

    pub fn eval_ce_kl_with_ref_on(
        &self,
        row: &CachedHiddenRow,
        cached_ref_sup_in: Option<&[f32]>,
        lora: &GlimmerLora,
        keep_lora: Option<&GlimmerLora>,
        backend: GlimmerBackend<'_>,
    ) -> Result<(f64, f64, usize)> {
        let h0: Vec<f64> = row
            .h_bf16
            .iter()
            .map(|&b| bf16::from_bits(b).to_f32() as f64)
            .collect();
        crate::glimmer::body::tail_eval_ce_kl_with_ref_on(
            &self.cfg,
            self.start_layer,
            &self.layers,
            &self.output_norm,
            &self.lm_head,
            &row.ids,
            &row.loss_mask,
            &h0,
            lora,
            keep_lora,
            cached_ref_sup_in,
            backend,
        )
    }
}

pub fn load_sit_rows_file(path: &Path) -> Result<Vec<GlimmerSitRow>> {
    let f = File::open(path).with_context(|| format!("open {}", path.display()))?;
    let mut rows = Vec::new();
    for (i, line_res) in BufReader::new(f).lines().enumerate() {
        let line = line_res?;
        if line.trim().is_empty() {
            continue;
        }
        let r: GlimmerSitRow = serde_json::from_str(&line)
            .with_context(|| format!("parse row {} in {}", i + 1, path.display()))?;
        rows.push(r);
    }
    Ok(rows)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::glimmer::body::{forward_embed_norm, forward_one_layer_batch_on, forward_one_layer_f64, GlimmerBackend, GlimmerLora, GlimmerLoraTargets};
    use crate::glimmer::orth::OrthSubspace;
    use crate::glimmer::sit::{run_glimmer_tail_sft_step, GlimmerAdamW, GlimmerSitConfig};
    use rand_chacha::rand_core::{Rng, SeedableRng};
    use rand_chacha::ChaCha8Rng;

    #[test]
    fn hidden_cache_tail_sit_matches_full_and_preserves_orth_after_adamw() {
        let cfg = GlimmerConfig::tiny();
        let body = GlimmerBody::random_seeded(cfg.clone(), 77);
        let rows = vec![GlimmerSitRow {
            ids: vec![1, 6, 11, 16, 21, 2],
            loss_mask: vec![false, true, true, true, true, false],
        }];
        let split = 1usize;

        let mut h_split = forward_embed_norm(&cfg, &body.embed_tokens, &rows[0].ids).unwrap();
        for l in 0..split {
            h_split = forward_one_layer_f64(&cfg, &body.layers[l], l, rows[0].ids.len(), &h_split, None, None);
        }
        let tmp = tempfile::tempdir().unwrap();
        write_hidden_cache(tmp.path(), split, cfg.hidden_size, &rows, &[h_split]).unwrap();
        let (loaded_split, cached) = load_hidden_cache(tmp.path()).unwrap();
        assert_eq!(loaded_split, split);

        // Frozen parent Extra on layer 3, trainable Register Kit on layers 1..=2.
        let mut parent =
            GlimmerLora::init_layers(&cfg, 3, 3, 3, 6.0, &GlimmerLoraTargets::o_proj_only(), 101);
        let mut rng = ChaCha8Rng::seed_from_u64(202);
        parent.for_each_mut(|m| {
            for b in &mut m.b {
                *b = (rng.next_u32() as f32 / u32::MAX as f32 * 2.0 - 1.0) * 0.1;
            }
        });
        let orth = OrthSubspace::from_parent_lora(&parent, 1e-10);
        let mut child =
            GlimmerLora::init_layers(&cfg, 1, 2, 3, 6.0, &GlimmerLoraTargets::o_proj_only(), 303);
        orth.project_lora(&mut child);

        let tail = GlimmerTail::from_body(&body, split);
        let (loss_tail, n_tail, _) = tail.forward_loss_and_grads(&cached[0], &child, Some(&parent)).unwrap();
        let (loss_full, n_full, _) = body
            .forward_loss_and_grads_with_keep(&rows[0].ids, &rows[0].loss_mask, &child, Some(&parent))
            .unwrap();
        assert_eq!(n_tail, n_full);
        // BF16 rounding of the cached boundary hidden state introduces small (~1e-2) tolerance.
        assert!((loss_tail - loss_full).abs() < 5e-2, "tail={loss_tail:.5} full={loss_full:.5}");

        let mut opt = GlimmerAdamW::zeros_like(&child);
        let scfg = GlimmerSitConfig { lr: 5e-3, ..Default::default() };
        let l0 = run_glimmer_tail_sft_step(&tail, &mut child, &mut opt, &cached, &scfg, Some(&parent), Some(&orth)).unwrap();
        let mut l_last = l0;
        for _ in 0..4 {
            l_last = run_glimmer_tail_sft_step(&tail, &mut child, &mut opt, &cached, &scfg, Some(&parent), Some(&orth)).unwrap();
        }
        assert!(l_last < l0, "expected tail loss drop: {l0:.4} -> {l_last:.4}");
        let (or, ow) = orth.max_overlap(&child);
        assert!(or < 1e-11 && ow < 1e-11, "overlap drifted after AdamW: read={or:.3e} write={ow:.3e}");
    }

    #[test]
    fn batched_cache_layer_matches_single_row_forward() {
        let cfg = GlimmerConfig::tiny();
        let body = GlimmerBody::random_seeded(cfg.clone(), 555);
        let seqs = vec![vec![1u32, 4, 7], vec![2u32, 5, 8, 11, 14], vec![3u32, 6, 9, 12]];
        let lens: Vec<usize> = seqs.iter().map(Vec::len).collect();
        let mut batched: Vec<Vec<f64>> = seqs
            .iter()
            .map(|s| forward_embed_norm(&cfg, &body.embed_tokens, s).unwrap())
            .collect();
        let mut single = batched.clone();
        for l in [0usize, 3usize] {
            forward_one_layer_batch_on(&cfg, &body.layers[l], l, &mut batched, &lens, GlimmerBackend::Cpu).unwrap();
            for (i, s) in single.iter_mut().enumerate() {
                *s = forward_one_layer_f64(&cfg, &body.layers[l], l, lens[i], s, None, None);
            }
        }
        for i in 0..seqs.len() {
            let max_err = batched[i]
                .iter()
                .zip(&single[i])
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f64, f64::max);
            assert!(max_err < 1e-12, "seq {i} batched mismatch {max_err:.3e}");
        }
    }
}
