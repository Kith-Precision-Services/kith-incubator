// SPDX-License-Identifier: Apache-2.0
//! Zero-grad Nano trunk inference over any `core::Device` (CPU, Metal, Vulkan),
//! exact IDF-weighted `maxsim4` token similarity, pooling, and bounded encode LRU cache.

use std::collections::{BTreeMap, VecDeque};
use std::rc::Rc;

use anyhow::{bail, Result};

use super::bundle::{MmapArchive, NanoBundle, TrunkConfig};
use super::substrates::{encode_cache_key, MediaDigestKey};
use super::{InferCtx, InferScope};
use crate::core::{Device, MaskKind, Op, Tensor};
use crate::nano::choice_body::{encode_text_with_media_slots, MediaSlotSpec};
use crate::nano::gemma4::{DecodedAudio, DecodedImage, Gemma4Infer, MediaEmbedSpan};
use crate::nano::loop_block::LoopInferWeights;
use crate::nano::rope::{rotate_half_matrix, Dtype as RopeDtype, Tables};

/// Minimum common token prefix length before activating shared-prefix KV caching.
pub const SHARED_PREFIX_MIN_TOKENS: usize = 8;

/// Layer-interval flush cadence so Metal/GPU scratch stays bounded at long sequences
/// (`seq >= 1024 -> every 1 layer`, `>= 512 -> every 2`, shorter -> every 4).
fn layer_flush_every(seq: usize) -> usize {
    if seq >= 1024 {
        1
    } else if seq >= 512 {
        2
    } else {
        4
    }
}

/// Longest common token-ID prefix length across `seqs` (immune to BPE boundary merges).
pub fn longest_common_prefix_len(seqs: &[&[u32]]) -> usize {
    let Some(first) = seqs.first() else {
        return 0;
    };
    let min_len = seqs.iter().map(|s| s.len()).min().unwrap_or(0);
    let mut i = 0usize;
    while i < min_len {
        let tok = first[i];
        if seqs[1..].iter().all(|s| s[i] == tok) {
            i += 1;
        } else {
            break;
        }
    }
    i
}

/// Adapter bank active during a trunk encode call.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum AdapterMode {
    None,
    Well,
    Route,
    Choice,
}

/// Pooled hidden-state outputs of a single trunk encode call.
#[derive(Clone, Debug)]
pub struct PooledEncode {
    pub ids: Vec<u32>,
    pub mean: Vec<f32>,
    pub last: Vec<f32>,
}

struct BlockWeights {
    attn_norm: Tensor,
    qkv: Tensor,
    q_norm: Option<Tensor>,
    k_norm: Option<Tensor>,
    o: Tensor,
    mlp_norm: Tensor,
    gate: Tensor,
    up: Tensor,
    down: Tensor,
}

struct LoraBank {
    /// `(layer_idx, module_name)` -> `(A [r, fin], B [fout, r])`
    pairs: BTreeMap<(usize, &'static str), (Tensor, Tensor)>,
    scale: f64,
    active: bool,
}

const LORA_MODULES: [&str; 5] = ["qkv", "o", "gate", "up", "down"];
const WELL_LORA_ALPHA: f64 = 32.0;
const WELL_LORA_R: f64 = 16.0;

/// Inference-only Nano trunk engine running without backward graph or gradient buffers.
pub struct TrunkInfer<D: Device> {
    cfg: TrunkConfig,
    blocks: Vec<BlockWeights>,
    final_norm: Option<Tensor>,
    lora_well: Option<LoraBank>,
    lora_route: Option<LoraBank>,
    lora_choice: Option<LoraBank>,
    loop_weights: Option<LoopInferWeights>,
    tables: Option<Tables>,
    rot_mat: Option<Tensor>,
    gemma4: Option<Gemma4Infer<D>>,
    pub choice_pair_mean_pool: bool,
    _marker: std::marker::PhantomData<D>,
}

impl<D: Device> TrunkInfer<D> {
    /// Load all trunk block weights, `final_norm`, and active LoRA banks onto `ctx.dev`.
    /// `embed.weight` remains memory-mapped in `bundle.model` so only active token rows are uploaded.
    pub fn load(ctx: &mut InferCtx<D>, bundle: &NanoBundle) -> Result<Self> {
        let cfg = bundle.config.trunk.clone();
        let choice_pair_mean_pool = bundle.config.default_temps.choice_pair_mean_pool();
        if bundle.config.is_gemma4() {
            let g4 = Gemma4Infer::load(ctx, bundle)?;
            return Ok(Self {
                cfg,
                blocks: Vec::new(),
                final_norm: None,
                lora_well: None,
                lora_route: None,
                lora_choice: None,
                loop_weights: None,
                tables: None,
                rot_mat: None,
                gemma4: Some(g4),
                choice_pair_mean_pool,
                _marker: std::marker::PhantomData,
            });
        }
        cfg.validate()?;
        let (h, nd, nkv_d, f) = (
            cfg.hidden_size,
            cfg.n_heads * cfg.head_dim,
            cfg.effective_n_kv_heads() * cfg.head_dim,
            cfg.intermediate_size,
        );

        let mut blocks = Vec::with_capacity(cfg.n_layers);
        for i in 0..cfg.n_layers {
            let load_w = |ctx: &mut InferCtx<D>, m: &str, shape: &[usize]| -> Result<Tensor> {
                let name = format!("blocks.{i}.{m}.weight");
                let (_, data) = bundle.model.read_f32(&name, Some(shape))?;
                ctx.upload_persist(&format!("trunk.{name}"), shape, &data)
            };
            let q_norm = if cfg.qk_norm {
                Some(load_w(ctx, "q_norm", &[cfg.head_dim])?)
            } else {
                None
            };
            let k_norm = if cfg.qk_norm {
                Some(load_w(ctx, "k_norm", &[cfg.head_dim])?)
            } else {
                None
            };
            blocks.push(BlockWeights {
                attn_norm: load_w(ctx, "attn_norm", &[h])?,
                qkv: load_w(ctx, "qkv", &[nd + 2 * nkv_d, h])?,
                q_norm,
                k_norm,
                o: load_w(ctx, "o", &[h, nd])?,
                mlp_norm: load_w(ctx, "mlp_norm", &[h])?,
                gate: load_w(ctx, "gate", &[f, h])?,
                up: load_w(ctx, "up", &[f, h])?,
                down: load_w(ctx, "down", &[h, f])?,
            });
        }
        let (_, fn_data) = bundle.model.read_f32("final_norm.weight", Some(&[h]))?;
        let final_norm = ctx.upload_persist("trunk.final_norm.weight", &[h], &fn_data)?;

        // Respect config.json["active_heads"]: skip disabled LoRA banks and force inactive.
        let lora_well = if bundle.config.has_active_head("lora_well") {
            load_optional_lora(ctx, &bundle.model, "lora_well", "lora_well_on", &cfg)?
        } else {
            None
        };
        let lora_route = if bundle.config.has_active_head("lora_route") {
            load_optional_lora(ctx, &bundle.model, "lora_route", "lora_route_on", &cfg)?
        } else {
            None
        };
        let lora_choice = if bundle.config.has_active_head("lora_choice") {
            load_optional_lora(ctx, &bundle.model, "lora_choice", "lora_choice_on", &cfg)?
        } else {
            None
        };
        let loop_weights = match &bundle.config.loop_cfg {
            Some(lc) => Some(LoopInferWeights::load(ctx, &bundle.model, &cfg, lc)?),
            None => None,
        };

        let tables = Tables::new(cfg.max_seq, cfg.head_dim, cfg.rope_theta, RopeDtype::F32);
        let rot_f32: Vec<f32> = rotate_half_matrix(cfg.head_dim).into_iter().map(|v| v as f32).collect();
        let rot_mat = ctx.upload_persist("trunk.rot_mat", &[cfg.head_dim, cfg.head_dim], &rot_f32)?;

        // Apply `default_temps.choice_pool` override (matching the Python reference).
        Ok(Self {
            cfg,
            blocks,
            final_norm: Some(final_norm),
            lora_well,
            lora_route,
            lora_choice,
            loop_weights,
            tables: Some(tables),
            rot_mat: Some(rot_mat),
            gemma4: None,
            choice_pair_mean_pool,
            _marker: std::marker::PhantomData,
        })
    }

    pub fn cfg(&self) -> &TrunkConfig {
        &self.cfg
    }

    pub fn well_lora_open(&self) -> bool {
        self.lora_well.as_ref().is_some_and(|l| l.active)
    }

    pub fn route_lora_open(&self) -> bool {
        self.lora_route.as_ref().is_some_and(|l| l.active)
    }

    pub fn choice_lora_open(&self) -> bool {
        if let Some(ref g4) = self.gemma4 {
            return g4.choice_lora_open();
        }
        self.lora_choice.as_ref().is_some_and(|l| l.active)
    }

    pub fn has_loop(&self) -> bool {
        self.loop_weights.is_some()
    }

    /// Encode token IDs `[T]` -> `[T, hidden]` hidden states (f32) using 1 pass (v2.0 compatibility).
    pub fn encode_ids(
        &self,
        ctx: &mut InferCtx<D>,
        archive: &MmapArchive,
        ids: &[u32],
        adapter: AdapterMode,
    ) -> Result<Vec<f32>> {
        self.encode_ids_with_passes(ctx, archive, ids, adapter, 1)
    }

    pub fn has_vision(&self) -> bool {
        self.gemma4.as_ref().is_some_and(|g| g.has_vision())
    }

    pub fn has_audio(&self) -> bool {
        self.gemma4.as_ref().is_some_and(|g| g.has_audio())
    }

    pub fn upper_loop_max_passes(&self) -> usize {
        self.gemma4.as_ref().map(|g| g.upper_loop_max_passes()).unwrap_or(1)
    }

    pub fn upper_loop_default_passes(&self) -> usize {
        self.gemma4.as_ref().map(|g| g.upper_loop_default_passes()).unwrap_or(1)
    }

    pub fn encode_image_tokens(
        &self,
        ctx: &mut InferCtx<D>,
        img: &DecodedImage,
        soft_budget_override: Option<usize>,
    ) -> Result<(usize, Vec<f32>)> {
        let g4 = self
            .gemma4
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("image encoding requires a gemma4 trunk"))?;
        g4.encode_image_tokens(ctx, img, soft_budget_override)
    }

    pub fn encode_audio_tokens(
        &self,
        ctx: &mut InferCtx<D>,
        audio: &DecodedAudio,
    ) -> Result<(usize, Vec<f32>)> {
        let g4 = self
            .gemma4
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("audio encoding requires a gemma4 trunk"))?;
        g4.encode_audio_tokens(ctx, audio)
    }

    /// Encode token IDs `[T]` -> `[T, hidden]` hidden states (f32) with `passes` loop iterations.
    ///
    /// - When `passes == 1` and not `control_single_pass`, executes the exact single-pass v2.0 trunk
    ///   (bit-identical, zero loop ops).
    /// - When `passes >= 2` (or `control_single_pass`), caches prelude `0..prelude_layers` once,
    ///   iterates `prelude_layers..loop_end_layer` with prelude anchor + global context bridge + tied
    ///   loop LoRA on passes `k >= 2`, then runs coda `loop_end_layer..n_layers` + `final_norm` once.
    pub fn encode_ids_with_passes(
        &self,
        ctx: &mut InferCtx<D>,
        archive: &MmapArchive,
        ids: &[u32],
        adapter: AdapterMode,
        passes: usize,
    ) -> Result<Vec<f32>> {
        if let Some(ref g4) = self.gemma4 {
            let pos: Vec<usize> = (0..ids.len()).collect();
            return g4.encode_positions_with_passes(
                ctx,
                archive,
                ids,
                &pos,
                adapter == AdapterMode::Choice,
                passes,
            );
        }
        let mut scope = ctx.scope();
        let out = self.encode_ids_scoped(&mut scope, archive, ids, adapter, passes)?;
        scope.download_f32(&out)
    }

    /// Encode token IDs `[T]` in ONE trunk pass and return hidden states ONLY at `positions`
    /// (`[positions.len(), hidden]` row-major f32), gathering on-device before download so
    /// single-pass multi-option choice pays one forward pass and `O(K)` transfer bytes.
    pub fn encode_positions(
        &self,
        ctx: &mut InferCtx<D>,
        archive: &MmapArchive,
        ids: &[u32],
        positions: &[usize],
        adapter: AdapterMode,
        passes: usize,
    ) -> Result<Vec<f32>> {
        self.encode_positions_mm(ctx, archive, ids, positions, adapter, passes, &[])
    }

    /// Multimodal variant of `encode_positions` accepting scattered vision/audio soft spans.
    pub fn encode_positions_mm(
        &self,
        ctx: &mut InferCtx<D>,
        archive: &MmapArchive,
        ids: &[u32],
        positions: &[usize],
        adapter: AdapterMode,
        passes: usize,
        media_spans: &[MediaEmbedSpan],
    ) -> Result<Vec<f32>> {
        if let Some(ref g4) = self.gemma4 {
            return g4.encode_positions_with_media_and_passes(
                ctx,
                archive,
                ids,
                positions,
                adapter == AdapterMode::Choice,
                passes,
                media_spans,
            );
        }
        if !media_spans.is_empty() {
            bail!("multimodal media spans require a gemma4 trunk");
        }
        let t = ids.len();
        if t == 0 {
            bail!("trunk encode_positions: empty token sequence");
        }
        if positions.is_empty() {
            return Ok(Vec::new());
        }
        let mut pos_u32 = Vec::with_capacity(positions.len());
        for &p in positions {
            if p >= t {
                bail!("trunk encode_positions: position {p} out of bounds for seq len {t}");
            }
            pos_u32.push(p as u32);
        }
        let mut scope = ctx.scope();
        let out = self.encode_ids_scoped(&mut scope, archive, ids, adapter, passes)?;
        let picked = scope.op(Op::GetRows { ids: Rc::from(pos_u32) }, &[&out])?;
        scope.download_f32(&picked)
    }

    fn encode_ids_scoped(
        &self,
        scope: &mut InferScope<'_, D>,
        archive: &MmapArchive,
        ids: &[u32],
        adapter: AdapterMode,
        passes: usize,
    ) -> Result<Tensor> {
        let t = ids.len();
        if t == 0 {
            bail!("trunk encode_ids: empty token sequence");
        }
        if t > self.cfg.max_seq {
            bail!("trunk encode_ids: sequence length {t} exceeds max_seq {}", self.cfg.max_seq);
        }
        if passes == 0 {
            bail!("trunk encode_ids: passes must be >= 1");
        }
        let lw_active = match &self.loop_weights {
            Some(lw) => {
                lw.cfg.resolve_passes(Some(passes))?;
                if passes >= 2 || lw.cfg.control_single_pass {
                    Some(lw)
                } else {
                    None
                }
            }
            None => {
                if passes > 1 {
                    bail!("trunk encode_ids: passes={passes} requested on a bundle with no loop weights");
                }
                None
            }
        };

        let (h, d) = (self.cfg.hidden_size, self.cfg.head_dim);
        let (cols, emb_rows) = archive.gather_rows_f32("embed.weight", ids)?;
        if cols != h {
            bail!("embed.weight hidden dim {cols} != cfg.hidden_size {h}");
        }

        let bank = self.active_bank(adapter);

        let (cos_f64, sin_f64) = self.tables.as_ref().expect("standard tables").head(t);
        let cos_f32: Vec<f32> = cos_f64.into_iter().map(|v| v as f32).collect();
        let sin_f32: Vec<f32> = sin_f64.into_iter().map(|v| v as f32).collect();

        let cos = scope.input(&[t, d], &cos_f32)?;
        let sin = scope.input(&[t, d], &sin_f32)?;
        let mut x = scope.input(&[t, h], &emb_rows)?;

        let flush_every = layer_flush_every(t);
        let run_range = |scope: &mut InferScope<'_, D>,
                         mut x: Tensor,
                         range: std::ops::Range<usize>,
                         loop_lora: Option<&LoopInferWeights>|
         -> Result<Tensor> {
            let total = range.len();
            for (step, layer_idx) in range.enumerate() {
                let layer_mark = scope.checkpoint();
                let (next_x, _) = self.run_layer_step(
                    scope,
                    x,
                    layer_idx,
                    t,
                    &cos,
                    &sin,
                    bank,
                    loop_lora,
                    None,
                    false,
                    0,
                )?;
                scope.truncate_except(layer_mark, &[next_x.id])?;
                if (step + 1) % flush_every == 0 || step + 1 == total {
                    scope.flush()?;
                }
                x = next_x;
            }
            Ok(x)
        };

        x = match lw_active {
            None => run_range(scope, x, 0..self.blocks.len(), None)?,
            Some(lw) => {
                let pre_end = lw.cfg.prelude_layers;
                let loop_end = lw.cfg.loop_end_layer;
                // Prelude runs ONCE and is cached across passes
                let prelude = run_range(scope, x, 0..pre_end, None)?;
                let h_core = if lw.cfg.control_single_pass {
                    let h_in = lw.mix_pass_input(scope, &prelude, &prelude)?;
                    run_range(scope, h_in, pre_end..loop_end, Some(lw))?
                } else {
                    let mut h_prev = run_range(scope, prelude.clone(), pre_end..loop_end, None)?;
                    for _pass in 2..=passes {
                        let h_in = lw.mix_pass_input(scope, &prelude, &h_prev)?;
                        h_prev = run_range(scope, h_in, pre_end..loop_end, Some(lw))?;
                    }
                    h_prev
                };
                run_range(scope, h_core, loop_end..self.blocks.len(), None)?
            }
        };

        scope.rms_norm(&x, self.final_norm.as_ref().expect("standard final_norm"), self.cfg.rms_eps)
    }

    fn active_bank(&self, adapter: AdapterMode) -> Option<&LoraBank> {
        match adapter {
            AdapterMode::None => None,
            AdapterMode::Well => self.lora_well.as_ref().filter(|l| l.active),
            AdapterMode::Route => self.lora_route.as_ref().filter(|l| l.active),
            AdapterMode::Choice => self.lora_choice.as_ref().filter(|l| l.active),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn run_layer_step(
        &self,
        scope: &mut InferScope<'_, D>,
        x: Tensor,
        layer_idx: usize,
        t: usize,
        cos: &Tensor,
        sin: &Tensor,
        bank: Option<&LoraBank>,
        loop_lora: Option<&LoopInferWeights>,
        kv_past: Option<&(Tensor, Tensor)>,
        capture_kv: bool,
        mask_offset: usize,
    ) -> Result<(Tensor, Option<(Tensor, Tensor)>)> {
        let (n, n_kv, d) = (self.cfg.n_heads, self.cfg.effective_n_kv_heads(), self.cfg.head_dim);
        let scale = (d as f64).powf(-0.5);
        let blk = &self.blocks[layer_idx];

        let a = scope.rms_norm(&x, &blk.attn_norm, self.cfg.rms_eps)?;
        let qkv = apply_lin(scope, &a, &blk.qkv, bank, loop_lora, layer_idx, "qkv")?;
        let (mut q, mut k, v) = if n_kv == n {
            let qkv = scope.op(Op::Reshape { shape: Rc::from(vec![t, 3, n, d]) }, &[&qkv])?;
            let qkv = scope.op(Op::Permute { perm: Rc::from(vec![1usize, 2, 0, 3]) }, &[&qkv])?;
            let qkv = scope.op(Op::Reshape { shape: Rc::from(vec![3, n * t * d]) }, &[&qkv])?;

            let q = {
                let p = scope.op(Op::GetRows { ids: Rc::from(vec![0u32]) }, &[&qkv])?;
                scope.op(Op::Reshape { shape: Rc::from(vec![n, t, d]) }, &[&p])?
            };
            let k = {
                let p = scope.op(Op::GetRows { ids: Rc::from(vec![1u32]) }, &[&qkv])?;
                scope.op(Op::Reshape { shape: Rc::from(vec![n, t, d]) }, &[&p])?
            };
            let v = {
                let p = scope.op(Op::GetRows { ids: Rc::from(vec![2u32]) }, &[&qkv])?;
                scope.op(Op::Reshape { shape: Rc::from(vec![n, t, d]) }, &[&p])?
            };
            (q, k, v)
        } else {
            let total_h = n + 2 * n_kv;
            let qkv = scope.op(Op::Reshape { shape: Rc::from(vec![t, total_h, d]) }, &[&qkv])?;
            let qkv = scope.op(Op::Permute { perm: Rc::from(vec![1usize, 0, 2]) }, &[&qkv])?;
            let qkv = scope.op(Op::Reshape { shape: Rc::from(vec![total_h, t * d]) }, &[&qkv])?;
            let mut slice_h = |start: usize, cnt: usize| -> Result<Tensor> {
                let ids: Vec<u32> = (start..start + cnt).map(|h| h as u32).collect();
                let p = scope.op(Op::GetRows { ids: Rc::from(ids) }, &[&qkv])?;
                scope.op(Op::Reshape { shape: Rc::from(vec![cnt, t, d]) }, &[&p])
            };
            (slice_h(0, n)?, slice_h(n, n_kv)?, slice_h(n + n_kv, n_kv)?)
        };

        if let (Some(ref qn), Some(ref kn)) = (&blk.q_norm, &blk.k_norm) {
            let q2 = scope.op(Op::Reshape { shape: Rc::from(vec![n * t, d]) }, &[&q])?;
            let q2 = scope.rms_norm(&q2, qn, self.cfg.rms_eps)?;
            q = scope.op(Op::Reshape { shape: Rc::from(vec![n, t, d]) }, &[&q2])?;
            let k2 = scope.op(Op::Reshape { shape: Rc::from(vec![n_kv * t, d]) }, &[&k])?;
            let k2 = scope.rms_norm(&k2, kn, self.cfg.rms_eps)?;
            k = scope.op(Op::Reshape { shape: Rc::from(vec![n_kv, t, d]) }, &[&k2])?;
        }

        let rot_mat = self.rot_mat.as_ref().expect("standard rot_mat");
        let q = apply_rope(scope, &q, cos, sin, rot_mat, n, t, d)?;
        let k = apply_rope(scope, &k, cos, sin, rot_mat, n_kv, t, d)?;

        let expand_gqa = |scope: &mut InferScope<'_, D>, x: &Tensor| -> Result<Tensor> {
            if n_kv == n {
                return Ok(x.clone());
            }
            let gqa = n / n_kv;
            let d1 = x.shape[1];
            let d2 = x.shape[2];
            let gqa_ids: Rc<[u32]> = Rc::from((0..n).map(|h| (h / gqa) as u32).collect::<Vec<_>>());
            let xf = scope.op(Op::Reshape { shape: Rc::from(vec![n_kv, d1 * d2]) }, &[x])?;
            let xe = scope.op(Op::GetRows { ids: gqa_ids }, &[&xf])?;
            scope.op(Op::Reshape { shape: Rc::from(vec![n, d1, d2]) }, &[&xe])
        };

        let (y, captured) = if let Some((k_pref_t, v_pref_t)) = kv_past {
            let k_t = scope.op(Op::Permute { perm: Rc::from(vec![0usize, 2, 1]) }, &[&k])?;
            let v_t = scope.op(Op::Permute { perm: Rc::from(vec![0usize, 2, 1]) }, &[&v])?;
            let k_cat_t = scope.op(Op::Concat, &[k_pref_t, &k_t])?;
            let v_cat_t = scope.op(Op::Concat, &[v_pref_t, &v_t])?;
            let k_att_t = expand_gqa(scope, &k_cat_t)?;
            let v_att_t = expand_gqa(scope, &v_cat_t)?;
            let scores = scope.op(Op::Bmm { ta: false, tb: false }, &[&q, &k_att_t])?;
            let scores = scope.op(Op::Scale(scale), &[&scores])?;
            let scores = scope.op(Op::Mask { kind: MaskKind::Causal { offset: mask_offset } }, &[&scores])?;
            let att = scope.op(Op::SoftmaxSink, &[&scores])?;
            let y = scope.op(Op::Bmm { ta: false, tb: true }, &[&att, &v_att_t])?;
            (y, None)
        } else if capture_kv {
            let k_t = scope.op(Op::Permute { perm: Rc::from(vec![0usize, 2, 1]) }, &[&k])?;
            let v_t = scope.op(Op::Permute { perm: Rc::from(vec![0usize, 2, 1]) }, &[&v])?;
            let k_att_t = expand_gqa(scope, &k_t)?;
            let v_att_t = expand_gqa(scope, &v_t)?;
            let scores = scope.op(Op::Bmm { ta: false, tb: false }, &[&q, &k_att_t])?;
            let scores = scope.op(Op::Scale(scale), &[&scores])?;
            let scores = scope.op(Op::Mask { kind: MaskKind::Causal { offset: 0 } }, &[&scores])?;
            let att = scope.op(Op::SoftmaxSink, &[&scores])?;
            let y = scope.op(Op::Bmm { ta: false, tb: true }, &[&att, &v_att_t])?;
            (y, Some((k_t, v_t)))
        } else {
            let k_att = expand_gqa(scope, &k)?;
            let v_att = expand_gqa(scope, &v)?;
            let scores = scope.op(Op::Bmm { ta: false, tb: true }, &[&q, &k_att])?;
            let scores = scope.op(Op::Scale(scale), &[&scores])?;
            let scores = scope.op(Op::Mask { kind: MaskKind::Causal { offset: 0 } }, &[&scores])?;
            let att = scope.op(Op::SoftmaxSink, &[&scores])?;
            let y = scope.op(Op::Bmm { ta: false, tb: false }, &[&att, &v_att])?;
            (y, None)
        };

        let y = scope.op(Op::Permute { perm: Rc::from(vec![1usize, 0, 2]) }, &[&y])?;
        let y = scope.op(Op::Reshape { shape: Rc::from(vec![t, n * d]) }, &[&y])?;
        let o = apply_lin(scope, &y, &blk.o, bank, loop_lora, layer_idx, "o")?;
        let x = scope.op(Op::Add, &[&x, &o])?;

        let m = scope.rms_norm(&x, &blk.mlp_norm, self.cfg.rms_eps)?;
        let g = apply_lin(scope, &m, &blk.gate, bank, loop_lora, layer_idx, "gate")?;
        let g = scope.op(Op::Silu, &[&g])?;
        let u = apply_lin(scope, &m, &blk.up, bank, loop_lora, layer_idx, "up")?;
        let gu = scope.op(Op::Mul, &[&g, &u])?;
        let dn = apply_lin(scope, &gu, &blk.down, bank, loop_lora, layer_idx, "down")?;
        let x = scope.op(Op::Add, &[&x, &dn])?;
        Ok((x, captured))
    }

    /// Encode a batch of token sequences returning `(mean_pool, last_pool)` per sequence,
    /// reusing a single shared-prefix KV prefill whenever `id_seqs.len() >= 2`,
    /// single-pass causal mode is active, and longest common token prefix `T_p >= SHARED_PREFIX_MIN_TOKENS`.
    pub fn encode_shared_prefix_batch(
        &self,
        ctx: &mut InferCtx<D>,
        archive: &MmapArchive,
        id_seqs: &[&[u32]],
        adapter: AdapterMode,
        passes: usize,
    ) -> Result<Vec<(Vec<f32>, Vec<f32>)>> {
        if let Some(ref g4) = self.gemma4 {
            let mut out = Vec::with_capacity(id_seqs.len());
            for ids in id_seqs {
                out.push(g4.encode_mean_and_last_with_passes(
                    ctx,
                    archive,
                    ids,
                    adapter == AdapterMode::Choice,
                    passes,
                )?);
            }
            return Ok(out);
        }
        if id_seqs.is_empty() {
            return Ok(Vec::new());
        }
        if passes == 0 {
            bail!("trunk encode_shared_prefix_batch: passes must be >= 1");
        }
        for (idx, ids) in id_seqs.iter().enumerate() {
            if ids.is_empty() {
                bail!("trunk encode_shared_prefix_batch: empty token sequence at index {idx}");
            }
            if ids.len() > self.cfg.max_seq {
                bail!(
                    "trunk encode_shared_prefix_batch: sequence {idx} length {} exceeds max_seq {}",
                    ids.len(),
                    self.cfg.max_seq
                );
            }
        }
        let lw_active = match &self.loop_weights {
            Some(lw) => {
                lw.cfg.resolve_passes(Some(passes))?;
                passes >= 2 || lw.cfg.control_single_pass
            }
            None => {
                if passes > 1 {
                    bail!("trunk encode_shared_prefix_batch: passes={passes} requested on a bundle with no loop weights");
                }
                false
            }
        };

        let min_len = id_seqs.iter().map(|s| s.len()).min().unwrap_or(0);
        // Reserve at least 1 suffix token per sequence so Concat never sees an empty second side
        // and last_pool always lands inside the suffix output.
        let t_p = longest_common_prefix_len(id_seqs).min(min_len.saturating_sub(1));

        if id_seqs.len() < 2 || t_p < SHARED_PREFIX_MIN_TOKENS || lw_active {
            let mut out = Vec::with_capacity(id_seqs.len());
            for &ids in id_seqs {
                out.push(self.encode_pooled_with_passes(ctx, archive, ids, adapter, passes)?);
            }
            return Ok(out);
        }

        let (h, d) = (self.cfg.hidden_size, self.cfg.head_dim);
        let bank = self.active_bank(adapter);
        let pref_ids = &id_seqs[0][..t_p];
        let (cols, pref_emb) = archive.gather_rows_f32("embed.weight", pref_ids)?;
        if cols != h {
            bail!("embed.weight hidden dim {cols} != cfg.hidden_size {h}");
        }

        let (cos_p_f64, sin_p_f64) = self.tables.as_ref().expect("standard tables").head(t_p);
        let cos_p_f32: Vec<f32> = cos_p_f64.into_iter().map(|v| v as f32).collect();
        let sin_p_f32: Vec<f32> = sin_p_f64.into_iter().map(|v| v as f32).collect();

        let mut scope = ctx.scope();
        let cos_p = scope.input(&[t_p, d], &cos_p_f32)?;
        let sin_p = scope.input(&[t_p, d], &sin_p_f32)?;
        let mut x_p = scope.input(&[t_p, h], &pref_emb)?;

        let pref_flush_every = layer_flush_every(t_p);
        let n_blocks = self.blocks.len();
        let mut kv_cache: Vec<(Tensor, Tensor)> = Vec::with_capacity(n_blocks);
        for layer_idx in 0..n_blocks {
            let layer_mark = scope.checkpoint();
            let (next_x, cap) = self.run_layer_step(
                &mut scope,
                x_p,
                layer_idx,
                t_p,
                &cos_p,
                &sin_p,
                bank,
                None,
                None,
                true,
                0,
            )?;
            let (k_t, v_t) = cap.expect("capture_kv=true always captures KV pair");
            scope.truncate_except(layer_mark, &[next_x.id, k_t.id, v_t.id])?;
            if (layer_idx + 1) % pref_flush_every == 0 || layer_idx + 1 == n_blocks {
                scope.flush()?;
            }
            x_p = next_x;
            kv_cache.push((k_t, v_t));
        }

        let pref_out = scope.rms_norm(&x_p, self.final_norm.as_ref().expect("standard final_norm"), self.cfg.rms_eps)?;
        let pref_hidden = scope.download_f32(&pref_out)?;
        let mut pref_sum_f64 = vec![0.0f64; h];
        for r in 0..t_p {
            let row = &pref_hidden[r * h..(r + 1) * h];
            for j in 0..h {
                pref_sum_f64[j] += row[j] as f64;
            }
        }

        // Keep prefix KV tensors pinned; truncate suffix temps back to this mark after each option.
        let kv_mark = scope.checkpoint();
        let mut results = Vec::with_capacity(id_seqs.len());

        for &ids in id_seqs {
            let suf_ids = &ids[t_p..];
            let t_s = suf_ids.len();
            let (scols, suf_emb) = archive.gather_rows_f32("embed.weight", suf_ids)?;
            if scols != h {
                bail!("embed.weight hidden dim {scols} != cfg.hidden_size {h}");
            }
            let (cos_s_f64, sin_s_f64) = self.tables.as_ref().expect("standard tables").slice(t_p, t_s);
            let cos_s_f32: Vec<f32> = cos_s_f64.into_iter().map(|v| v as f32).collect();
            let sin_s_f32: Vec<f32> = sin_s_f64.into_iter().map(|v| v as f32).collect();

            let cos_s = scope.input(&[t_s, d], &cos_s_f32)?;
            let sin_s = scope.input(&[t_s, d], &sin_s_f32)?;
            let mut x_s = scope.input(&[t_s, h], &suf_emb)?;

            let suf_flush_every = layer_flush_every(t_p + t_s);
            for (layer_idx, kv_pair) in kv_cache.iter().enumerate() {
                let layer_mark = scope.checkpoint();
                let (next_x, _) = self.run_layer_step(
                    &mut scope,
                    x_s,
                    layer_idx,
                    t_s,
                    &cos_s,
                    &sin_s,
                    bank,
                    None,
                    Some(kv_pair),
                    false,
                    t_p,
                )?;
                scope.truncate_except(layer_mark, &[next_x.id])?;
                if (layer_idx + 1) % suf_flush_every == 0 || layer_idx + 1 == n_blocks {
                    scope.flush()?;
                }
                x_s = next_x;
            }

            let suf_out = scope.rms_norm(&x_s, self.final_norm.as_ref().expect("standard final_norm"), self.cfg.rms_eps)?;
            let suf_hidden = scope.download_f32(&suf_out)?;
            scope.truncate(kv_mark);

            let inv_total = 1.0 / ((t_p + t_s) as f64);
            let mut mean = vec![0.0f32; h];
            for j in 0..h {
                let mut acc = pref_sum_f64[j];
                for r in 0..t_s {
                    acc += suf_hidden[r * h + j] as f64;
                }
                mean[j] = (acc * inv_total) as f32;
            }
            let last = suf_hidden[(t_s - 1) * h..t_s * h].to_vec();
            results.push((mean, last));
        }

        Ok(results)
    }

    /// Encode `ids` and return `(mean_pool, last_pool)` using 1 pass.
    pub fn encode_pooled(
        &self,
        ctx: &mut InferCtx<D>,
        archive: &MmapArchive,
        ids: &[u32],
        adapter: AdapterMode,
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        self.encode_pooled_with_passes(ctx, archive, ids, adapter, 1)
    }

    /// Encode `ids` with `passes` loop iterations and return `(mean_pool, last_pool)`.
    pub fn encode_pooled_with_passes(
        &self,
        ctx: &mut InferCtx<D>,
        archive: &MmapArchive,
        ids: &[u32],
        adapter: AdapterMode,
        passes: usize,
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        self.encode_pooled_mm_with_passes(ctx, archive, ids, adapter, passes, &[])
    }

    /// Multimodal variant of `encode_pooled_with_passes`.
    pub fn encode_pooled_mm_with_passes(
        &self,
        ctx: &mut InferCtx<D>,
        archive: &MmapArchive,
        ids: &[u32],
        adapter: AdapterMode,
        passes: usize,
        media_spans: &[MediaEmbedSpan],
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        if let Some(ref g4) = self.gemma4 {
            return g4.encode_mean_and_last_with_media_and_passes(
                ctx,
                archive,
                ids,
                adapter == AdapterMode::Choice,
                passes,
                media_spans,
            );
        }
        if !media_spans.is_empty() {
            bail!("multimodal media spans require a gemma4 trunk");
        }
        let hidden = self.encode_ids_with_passes(ctx, archive, ids, adapter, passes)?;
        Ok((
            mean_pool(&hidden, ids.len(), self.cfg.hidden_size)?,
            last_pool(&hidden, ids.len(), self.cfg.hidden_size)?,
        ))
    }

    /// Pool hidden sequence according to `choice_pair_pool` (`mean` when `true`, else `last`).
    pub fn choice_pair_feat(&self, hidden: &[f32], t: usize) -> Result<Vec<f32>> {
        if self.choice_pair_mean_pool {
            mean_pool(hidden, t, self.cfg.hidden_size)
        } else {
            last_pool(hidden, t, self.cfg.hidden_size)
        }
    }
}

fn lora_module_dims(cfg: &TrunkConfig, module: &str) -> (usize, usize) {
    let (h, nd, nkv_d, f) = (
        cfg.hidden_size,
        cfg.n_heads * cfg.head_dim,
        cfg.effective_n_kv_heads() * cfg.head_dim,
        cfg.intermediate_size,
    );
    match module {
        "qkv" => (h, nd + 2 * nkv_d),
        "o" => (nd, h),
        "gate" | "up" => (h, f),
        "down" => (f, h),
        _ => (0, 0),
    }
}

fn load_optional_lora<D: Device>(
    ctx: &mut InferCtx<D>,
    archive: &MmapArchive,
    prefix: &str,
    flag_name: &str,
    cfg: &TrunkConfig,
) -> Result<Option<LoraBank>> {
    let names = archive.names();
    let pref = format!("{prefix}.");
    if !names.iter().any(|n| n.starts_with(&pref)) {
        return Ok(None);
    }
    let active = archive.read_flag(flag_name)?;
    let mut pairs = BTreeMap::new();
    let mut r_seen: Option<usize> = None;
    for i in 0..cfg.n_layers {
        for &m in &LORA_MODULES {
            let ka = format!("{prefix}.b{i}_{m}_A");
            let kb = format!("{prefix}.b{i}_{m}_B");
            let has_a = archive.contains(&ka);
            let has_b = archive.contains(&kb);
            if has_a != has_b {
                bail!("half-present LoRA adapter pair in {prefix}: {ka}={has_a}, {kb}={has_b}");
            }
            if has_a && has_b {
                let (want_in, want_out) = lora_module_dims(cfg, m);
                let (sa, da) = archive.read_f32(&ka, None)?;
                let (sb, db) = archive.read_f32(&kb, None)?;
                if sa.len() != 2 || sb.len() != 2 || sa[0] == 0 || sa[0] != sb[1] {
                    bail!("invalid LoRA shapes for {ka} {sa:?} / {kb} {sb:?}");
                }
                if sa[1] != want_in || sb[0] != want_out {
                    bail!(
                        "LoRA {prefix}.b{i}_{m} dims mismatch: A={sa:?} B={sb:?}, expected A=[r,{want_in}] B=[{want_out},r]"
                    );
                }
                if let Some(prev_r) = r_seen {
                    if prev_r != sa[0] {
                        bail!("inconsistent LoRA rank in {prefix}: {prev_r} vs {}", sa[0]);
                    }
                } else {
                    r_seen = Some(sa[0]);
                }
                let ta = ctx.upload_persist(&format!("trunk.{ka}"), &sa, &da)?;
                let tb = ctx.upload_persist(&format!("trunk.{kb}"), &sb, &db)?;
                pairs.insert((i, m), (ta, tb));
            }
        }
    }
    let r = r_seen.unwrap_or(WELL_LORA_R as usize) as f64;
    let alpha_key = format!("{prefix}_alpha");
    let alpha = if archive.contains(&alpha_key) {
        let (sh, d) = archive.read_f32(&alpha_key, None)?;
        if d.len() != 1 || !(sh.is_empty() || sh == [1]) || !d[0].is_finite() || d[0] <= 0.0 {
            bail!("{alpha_key} must be a finite positive scalar, got shape {sh:?} val {d:?}");
        }
        d[0] as f64
    } else if prefix == "lora_choice" {
        2.0 * r
    } else {
        WELL_LORA_ALPHA
    };
    Ok(Some(LoraBank { pairs, scale: alpha / r, active }))
}

#[allow(clippy::too_many_arguments)]
fn apply_lin<D: Device>(
    scope: &mut InferScope<'_, D>,
    x: &Tensor,
    w: &Tensor,
    bank: Option<&LoraBank>,
    loop_lora: Option<&LoopInferWeights>,
    layer: usize,
    module: &'static str,
) -> Result<Tensor> {
    let mut y = scope.op(Op::Matmul { ta: false, tb: true }, &[x, w])?;
    if let Some(b) = bank {
        if let Some((la, lb)) = b.pairs.get(&(layer, module)) {
            let xa = scope.op(Op::Matmul { ta: false, tb: true }, &[x, la])?;
            let xab = scope.op(Op::Matmul { ta: false, tb: true }, &[&xa, lb])?;
            let dl = scope.op(Op::Scale(b.scale), &[&xab])?;
            y = scope.op(Op::Add, &[&y, &dl])?;
        }
    }
    if let Some(lw) = loop_lora {
        if let Some((la, lb)) = lw.lora_pair(layer, module) {
            let xa = scope.op(Op::Matmul { ta: false, tb: true }, &[x, la])?;
            let xab = scope.op(Op::Matmul { ta: false, tb: true }, &[&xa, lb])?;
            let dl = scope.op(Op::Scale(lw.cfg.lora_scale()), &[&xab])?;
            y = scope.op(Op::Add, &[&y, &dl])?;
        }
    }
    Ok(y)
}

#[allow(clippy::too_many_arguments)]
fn apply_rope<D: Device>(
    scope: &mut InferScope<'_, D>,
    x: &Tensor,
    cos: &Tensor,
    sin: &Tensor,
    rot: &Tensor,
    n: usize,
    t: usize,
    d: usize,
) -> Result<Tensor> {
    let xc = scope.op(Op::Mul, &[x, cos])?;
    let flat = scope.op(Op::Reshape { shape: Rc::from(vec![n * t, d]) }, &[x])?;
    let r = scope.op(Op::Matmul { ta: false, tb: false }, &[&flat, rot])?;
    let r = scope.op(Op::Reshape { shape: Rc::from(vec![n, t, d]) }, &[&r])?;
    let rs = scope.op(Op::Mul, &[&r, sin])?;
    scope.op(Op::Add, &[&xc, &rs])
}

/// Mean pool `[T, h]` -> `[h]` in f64 accumulation (cast to f32), validating slice shape.
pub fn mean_pool(hidden: &[f32], t: usize, h: usize) -> Result<Vec<f32>> {
    if t == 0 || h == 0 {
        bail!("mean_pool: expected t > 0 and h > 0, got t={t}, h={h}");
    }
    let want = t.checked_mul(h).ok_or_else(|| anyhow::anyhow!("mean_pool: t*h overflow"))?;
    if hidden.len() != want {
        bail!("mean_pool: hidden len {} != t*h ({want})", hidden.len());
    }
    let mut out = vec![0.0f64; h];
    for r in 0..t {
        let row = &hidden[r * h..(r + 1) * h];
        for j in 0..h {
            out[j] += row[j] as f64;
        }
    }
    let inv = 1.0 / (t as f64);
    Ok(out.into_iter().map(|v| (v * inv) as f32).collect())
}

/// Last-token pool `[T, h]` -> `[h]`, validating slice shape.
pub fn last_pool(hidden: &[f32], t: usize, h: usize) -> Result<Vec<f32>> {
    if t == 0 || h == 0 {
        bail!("last_pool: expected t > 0 and h > 0, got t={t}, h={h}");
    }
    let want = t.checked_mul(h).ok_or_else(|| anyhow::anyhow!("last_pool: t*h overflow"))?;
    if hidden.len() != want {
        bail!("last_pool: hidden len {} != t*h ({want})", hidden.len());
    }
    Ok(hidden[(t - 1) * h..t * h].to_vec())
}

/// Exact IDF-weighted token cosine max-similarity `[wf, wb, mean(fwd), mean(bwd)]`,
/// matching `NanoModel.maxsim4` over memory-mapped `embed.weight` and `[V]` IDF table.
pub fn maxsim4(archive: &MmapArchive, ids_a: &[u32], ids_b: &[u32], idf_tensor: &str) -> Result<[f32; 4]> {
    if ids_a.is_empty() || ids_b.is_empty() {
        return Ok([0.0; 4]);
    }
    let (h, emb_a) = archive.gather_rows_f32("embed.weight", ids_a)?;
    let (hb, emb_b) = archive.gather_rows_f32("embed.weight", ids_b)?;
    if h != hb {
        bail!("maxsim4: embed hidden dim mismatch {h} vs {hb}");
    }
    let wa = archive.gather_1d_f32(idf_tensor, ids_a)?;
    let wr = archive.gather_1d_f32(idf_tensor, ids_b)?;
    Ok(maxsim4_from_rows(&emb_a, ids_a.len(), &emb_b, ids_b.len(), h, &wa, &wr))
}

/// Pure in-memory `maxsim4` core (shared by archive loader and unit tests).
pub fn maxsim4_from_rows(
    emb_a: &[f32],
    na: usize,
    emb_b: &[f32],
    nb: usize,
    h: usize,
    wa: &[f32],
    wr: &[f32],
) -> [f32; 4] {
    if na == 0 || nb == 0 || h == 0
        || emb_a.len() < na.saturating_mul(h)
        || emb_b.len() < nb.saturating_mul(h)
        || wa.len() < na
        || wr.len() < nb
    {
        return [0.0; 4];
    }
    let norm_rows = |src: &[f32], n: usize| -> Vec<f32> {
        let mut out = vec![0.0f32; n * h];
        for i in 0..n {
            let row = &src[i * h..(i + 1) * h];
            let norm = row.iter().map(|&v| v * v).sum::<f32>().sqrt().max(1e-12);
            let dst = &mut out[i * h..(i + 1) * h];
            for j in 0..h {
                dst[j] = row[j] / norm;
            }
        }
        out
    };
    let a = norm_rows(emb_a, na);
    let b = norm_rows(emb_b, nb);

    let mut fwd = vec![f32::NEG_INFINITY; na];
    let mut bwd = vec![f32::NEG_INFINITY; nb];
    for i in 0..na {
        let ra = &a[i * h..(i + 1) * h];
        for j in 0..nb {
            let rb = &b[j * h..(j + 1) * h];
            let mut dot = 0.0f32;
            for k in 0..h {
                dot += ra[k] * rb[k];
            }
            if dot > fwd[i] {
                fwd[i] = dot;
            }
            if dot > bwd[j] {
                bwd[j] = dot;
            }
        }
    }

    let wa_sum: f64 = wa[..na].iter().map(|&w| w as f64).sum();
    let wr_sum: f64 = wr[..nb].iter().map(|&w| w as f64).sum();
    let wf = if wa_sum > 0.0 {
        (fwd.iter().zip(&wa[..na]).map(|(&f, &w)| f as f64 * w as f64).sum::<f64>() / wa_sum) as f32
    } else {
        0.0
    };
    let wb = if wr_sum > 0.0 {
        (bwd.iter().zip(&wr[..nb]).map(|(&f, &w)| f as f64 * w as f64).sum::<f64>() / wr_sum) as f32
    } else {
        0.0
    };
    let mean_fwd = (fwd.iter().map(|&v| v as f64).sum::<f64>() / na as f64) as f32;
    let mean_bwd = (bwd.iter().map(|&v| v as f64).sum::<f64>() / nb as f64) as f32;
    [wf, wb, mean_fwd, mean_bwd]
}

/// Bounded deterministic LRU cache for trunk pooled encodings `(AdapterMode, text) -> PooledEncode`.
pub struct EncodeCache {
    cap: usize,
    entries: BTreeMap<(u8, String), PooledEncode>,
    order: VecDeque<(u8, String)>,
}

impl EncodeCache {
    pub fn new(cap: usize) -> Self {
        Self { cap: cap.max(1), entries: BTreeMap::new(), order: VecDeque::new() }
    }

    fn key(mode: AdapterMode, text: &str) -> (u8, String) {
        let tag = match mode {
            AdapterMode::None => 0,
            AdapterMode::Well => 1,
            AdapterMode::Route => 2,
            AdapterMode::Choice => 3,
        };
        (tag, text.to_string())
    }

    pub fn get(&mut self, mode: AdapterMode, text: &str) -> Option<&PooledEncode> {
        let k = Self::key(mode, text);
        if self.entries.contains_key(&k) {
            if let Some(pos) = self.order.iter().position(|x| x == &k) {
                self.order.remove(pos);
            }
            self.order.push_back(k.clone());
            return self.entries.get(&k);
        }
        None
    }

    pub fn insert(&mut self, mode: AdapterMode, text: &str, val: PooledEncode) {
        let k = Self::key(mode, text);
        if self.entries.contains_key(&k) {
            if let Some(pos) = self.order.iter().position(|x| x == &k) {
                self.order.remove(pos);
            }
        } else if self.entries.len() >= self.cap {
            if let Some(oldest) = self.order.pop_front() {
                self.entries.remove(&oldest);
            }
        }
        self.order.push_back(k.clone());
        self.entries.insert(k, val);
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Encode with cache hit reuse via `bundle` + `trunk` (1 pass).
    pub fn get_or_encode<D: Device>(
        &mut self,
        ctx: &mut InferCtx<D>,
        bundle: &NanoBundle,
        trunk: &TrunkInfer<D>,
        text: &str,
        mode: AdapterMode,
    ) -> Result<PooledEncode> {
        self.get_or_encode_with_passes(ctx, bundle, trunk, text, mode, 1)
    }

    /// Encode with cache hit reuse via `bundle` + `trunk` at `passes` loop iterations.
    pub fn get_or_encode_with_passes<D: Device>(
        &mut self,
        ctx: &mut InferCtx<D>,
        bundle: &NanoBundle,
        trunk: &TrunkInfer<D>,
        text: &str,
        mode: AdapterMode,
        passes: usize,
    ) -> Result<PooledEncode> {
        self.get_or_encode_with_media_and_passes(
            ctx,
            bundle,
            trunk,
            text,
            mode,
            passes,
            &[],
            &[],
            &[],
        )
    }

    /// Encode with length-framed cache hit reuse covering `passes`, adapter revision,
    /// KV profile, text, and ordered `(modality, sha256, preproc_version)` media digests.
    /// Never populates the cache on failed/cancelled encode calls.
    #[allow(clippy::too_many_arguments)]
    pub fn get_or_encode_with_media_and_passes<D: Device>(
        &mut self,
        ctx: &mut InferCtx<D>,
        bundle: &NanoBundle,
        trunk: &TrunkInfer<D>,
        text: &str,
        mode: AdapterMode,
        passes: usize,
        media_keys: &[MediaDigestKey],
        media_slots: &[MediaSlotSpec],
        media_embeds: &[Vec<f32>],
    ) -> Result<PooledEncode> {
        if media_keys.len() != media_slots.len() || media_slots.len() != media_embeds.len() {
            bail!("media cache inputs length mismatch");
        }
        let eff_keys: Vec<MediaDigestKey> = media_keys
            .iter()
            .zip(media_slots.iter())
            .map(|(mk, slot)| {
                let mut k = mk.clone();
                if k.soft_count == 0 {
                    k.soft_count = slot.soft_count;
                }
                k
            })
            .collect();
        let cache_key = Self::build_framed_key(bundle, mode, passes, text, &eff_keys);
        if let Some(hit) = self.get(mode, &cache_key) {
            return Ok(hit.clone());
        }
        let (ids, spans) = if media_slots.is_empty() {
            (bundle.encode_trunk_ids(text)?, Vec::new())
        } else {
            let (ids, placements) =
                encode_text_with_media_slots(bundle, text, media_slots, bundle.config.trunk.max_seq)?;
            let spans: Vec<MediaEmbedSpan> = placements
                .into_iter()
                .map(|p| MediaEmbedSpan {
                    start_pos: p.soft_start,
                    count: p.soft_count,
                    embeds: media_embeds[p.slot_idx].clone(),
                })
                .collect();
            (ids, spans)
        };
        let (mean, last) =
            trunk.encode_pooled_mm_with_passes(ctx, &bundle.model, &ids, mode, passes, &spans)?;
        let val = PooledEncode { ids, mean, last };
        self.insert(mode, &cache_key, val.clone());
        Ok(val)
    }

    fn build_framed_key(
        bundle: &NanoBundle,
        mode: AdapterMode,
        passes: usize,
        text: &str,
        media_keys: &[MediaDigestKey],
    ) -> String {
        let adapter_rev = format!("{mode:?}:{}", bundle.config.active_heads.join(","));
        let kv_profile = if let Some(ref g4) = bundle.config.gemma4 {
            format!(
                "g4:kv{}:sw{}",
                g4.num_kv_shared_layers, g4.sliding_window
            )
        } else {
            format!("tr:l{}:{}", bundle.config.trunk.n_layers, bundle.config.trunk.dtype)
        };
        encode_cache_key(passes, &adapter_rev, &kv_profile, text, media_keys)
    }

    /// Encode a batch of texts with cache hit reuse and shared-prefix KV caching for cache misses.
    pub fn get_or_encode_batch_with_passes<D: Device>(
        &mut self,
        ctx: &mut InferCtx<D>,
        bundle: &NanoBundle,
        trunk: &TrunkInfer<D>,
        texts: &[String],
        mode: AdapterMode,
        passes: usize,
    ) -> Result<Vec<PooledEncode>> {
        if texts.is_empty() {
            return Ok(Vec::new());
        }
        let mut out: Vec<Option<PooledEncode>> = vec![None; texts.len()];
        let mut miss_keys: Vec<String> = Vec::new();
        let mut miss_ids: Vec<Vec<u32>> = Vec::new();
        let mut miss_slots: Vec<(usize, usize)> = Vec::new();
        let mut miss_dedup: BTreeMap<String, usize> = BTreeMap::new();

        for (idx, text) in texts.iter().enumerate() {
            let cache_text = Self::build_framed_key(bundle, mode, passes, text, &[]);
            if let Some(hit) = self.get(mode, &cache_text) {
                out[idx] = Some(hit.clone());
            } else if let Some(&m_idx) = miss_dedup.get(&cache_text) {
                miss_slots.push((idx, m_idx));
            } else {
                let m_idx = miss_keys.len();
                miss_dedup.insert(cache_text.clone(), m_idx);
                miss_keys.push(cache_text);
                miss_ids.push(bundle.encode_trunk_ids(text)?);
                miss_slots.push((idx, m_idx));
            }
        }

        if !miss_ids.is_empty() {
            let slices: Vec<&[u32]> = miss_ids.iter().map(|v| v.as_slice()).collect();
            let encoded = trunk.encode_shared_prefix_batch(ctx, &bundle.model, &slices, mode, passes)?;
            let mut vals: Vec<PooledEncode> = Vec::with_capacity(encoded.len());
            for ((cache_text, ids), (mean, last)) in
                miss_keys.into_iter().zip(miss_ids.into_iter()).zip(encoded.into_iter())
            {
                let val = PooledEncode { ids, mean, last };
                self.insert(mode, &cache_text, val.clone());
                vals.push(val);
            }
            for (idx, m_idx) in miss_slots {
                out[idx] = Some(vals[m_idx].clone());
            }
        }

        Ok(out.into_iter().map(|v| v.expect("every batch slot filled")).collect())
    }

    pub fn capacity(&self) -> usize {
        self.cap
    }
}
