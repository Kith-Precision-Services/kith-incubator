// SPDX-License-Identifier: Apache-2.0
//! Clean-room SoloSpec block-diffusion draft training, SVD rank compression, and PEFT/GGUF
//! sidecar export for Muse Glimmer 1.5 (`muse_glimmer`).
//!
//! Features:
//! - Configurable `draft_layer_ids` subset (e.g. 12–16 layers for high-bandwidth decode or all 52).
//! - `BlockMaskMode::BidirectionalBlock`: causal over verifier prefix KV `[0..P)`, bidirectional
//!   within the `B`-token draft block `[P..P+B)`, respecting per-layer `SlidingAttention` windows
//!   and `rotate_half` RoPE (`pos_offset = P`) vs Full NoPE layers.
//! - Soft-embedding prediction canvas (`bonus_token` at `j = 0`, verifier `TopKCarry` soft
//!   embeddings at `1 <= j < B - a`, `mask_token_id` on remaining tail, weightless `embed_norm`).
//! - Exact analytical backward from `crate::loss::solospec_loss_and_grad` (`L_TV_CE` / `L_EL_CE`)
//!   into `GlimmerLora` (`q_proj`, `k_proj`, `v_proj`, `gate_proj`, `o_proj`), verified by
//!   finite-difference gradient checks.
//! - Both live on-policy verifier rollout (`GlimmerBody`) and streamed teacher-trajectory cache
//!   (`build_solospec_teacher_cache` -> `GlimmerDraftBody` + `TeacherCache`), plus thin QR + Jacobi
//!   SVD rank compression (`r_train -> r_deploy`) and PEFT + `solospec_config.json` + Annul GGUF
//!   (`blk.<l>.attn_{q,k,v,output,gate}.lora_{a,b}`) export matching `vellum_solospec.hpp`.

use std::collections::{BTreeMap, HashMap};
use std::fs::File;
use std::path::{Path, PathBuf};
use std::sync::Mutex;

use anyhow::{bail, Context, Result};
use half::bf16;
use memmap2::Mmap;
use rand_chacha::rand_core::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use safetensors::tensor::{Dtype as StDtype, TensorView};
use safetensors::SafeTensors;
use serde::{Deserialize, Serialize};

use crate::glimmer::body::{
    apply_rotate_half_rope_with_offset, forward_embed_norm, par_for, parallel_workers,
    rms_norm_backward, rms_norm_forward, sigmoid, Bf16Mat, GlimmerBackend, GlimmerBody,
    GlimmerLayer, GlimmerLora, GlimmerLoraGrads, GlimmerLoraMat, GlimmerLoraTargets, LayerLora,
};
use crate::glimmer::cache::load_single_layer;
use crate::glimmer::config::GlimmerConfig;
use crate::glimmer::load::ShardedSafetensors;
use crate::glimmer::orth::load_lora_safetensors;
use crate::glimmer::sit::{save_lora_safetensors, GlimmerAdamW, GlimmerSitConfig, GlimmerSitRow};
use crate::glimmer::tail_fusion::{
    sibling_fusion_path, GlimmerTailFusion, TailFusionAdamW, TailFusionGrads, TAIL_FUSION_FILE,
};
use crate::glimmer::vk_mm::GlimmerVkHeadLogits;
use crate::lora::gguf::{self, TypedTensor, Value, TYPE_F32};
use crate::lora::peft::{PeftAdapter, PeftConfig};
use crate::lora::Mat;
use crate::loss::{
    accepted_prefix_len, active_positions_from_accepted, softmax_and_log_softmax,
    solospec_loss_and_grad, solospec_loss_and_grad_sparse, SoloSpecCeMode, SoloSpecLossConfig,
    SoloSpecLossKind, DEFAULT_LAMBDA_CE, DEFAULT_LAMBDA_TV,
};
use crate::round::adamw::lr_at;

/// Default Muse Glimmer 1.5 reserved mask token ID (`<|reserved_special_token_1818|>`).
pub const DEFAULT_MUSE_MASK_TOKEN_ID: u32 = 201_818;
/// Default SoloSpec draft block width `B`.
pub const DEFAULT_SOLOSPEC_BLOCK_SIZE: usize = 16;
/// Default SoloSpec verify tree node cap.
pub const DEFAULT_SOLOSPEC_VERIFY_NODES: usize = 12;
/// Default top-K verifier carry count.
pub const DEFAULT_SOLOSPEC_CARRY_TOP_K: usize = 8;
/// SoloSpec config schema version.
pub const SOLOSPEC_FORMAT_VERSION: u32 = 1;
/// Filename for SoloSpec metadata inside a PEFT directory.
pub const SOLOSPEC_CONFIG_FILE: &str = "solospec_config.json";

/// Attention mask mode inside the `B`-token draft block (prefix KV is always causal).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BlockMaskMode {
    Causal,
    BidirectionalBlock,
}

fn is_zero_usize(v: &usize) -> bool {
    *v == 0
}

/// Complete SoloSpec configuration written to `solospec_config.json` and GGUF KV metadata.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct GlimmerSoloSpecConfig {
    pub format_version: u32,
    pub architecture: String,
    pub block_size: usize,
    pub verify_nodes: usize,
    pub mask_token_id: u32,
    pub carry_top_k: usize,
    pub draft_shared_experts: usize,
    pub draft_shared_eta: f64,
    pub draft_single_loop: bool,
    pub bidir_rel_bias_mode: String,
    pub block_mask_mode: BlockMaskMode,
    pub litetree_top_k: usize,
    pub hedge_weight: f64,
    pub loss_kind: SoloSpecLossKind,
    pub lambda_tv: f64,
    pub lambda_ce: f64,
    pub gamma: f64,
    pub lora_rank: usize,
    pub lora_rank_train: usize,
    pub lora_rank_deploy: usize,
    pub lora_alpha: u32,
    pub target_projections: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub draft_layer_ids: Vec<usize>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tap_layers: Vec<usize>,
    #[serde(default, skip_serializing_if = "is_zero_usize")]
    pub fusion_dim: usize,
    #[serde(default)]
    pub tail_fusion: bool,
}

impl GlimmerSoloSpecConfig {
    pub fn for_glimmer(
        cfg: &GlimmerConfig,
        block_size: usize,
        verify_nodes: usize,
        mask_token_id: u32,
        rank_train: usize,
        rank_deploy: usize,
        alpha: u32,
        draft_layer_ids: Vec<usize>,
        targets: &GlimmerLoraTargets,
    ) -> Result<Self> {
        validate_draft_layer_ids(&draft_layer_ids, cfg.num_hidden_layers)?;
        let mut target_projections = Vec::new();
        if targets.q {
            target_projections.push("attn_q".to_string());
        }
        if targets.k {
            target_projections.push("attn_k".to_string());
        }
        if targets.v {
            target_projections.push("attn_v".to_string());
        }
        if targets.o {
            target_projections.push("attn_output".to_string());
        }
        if targets.gate {
            target_projections.push("attn_gate".to_string());
        }
        if targets.ff_gate {
            target_projections.push("ffn_gate".to_string());
        }
        if targets.ff_up {
            target_projections.push("ffn_up".to_string());
        }
        if targets.ff_down {
            target_projections.push("ffn_down".to_string());
        }
        if target_projections.is_empty() {
            bail!("SoloSpec requires at least one projection target");
        }
        let out = Self {
            format_version: SOLOSPEC_FORMAT_VERSION,
            architecture: "muse_glimmer".into(),
            block_size,
            verify_nodes,
            mask_token_id,
            carry_top_k: DEFAULT_SOLOSPEC_CARRY_TOP_K,
            draft_shared_experts: 0,
            draft_shared_eta: 0.8,
            draft_single_loop: true,
            bidir_rel_bias_mode: "zero".into(),
            block_mask_mode: BlockMaskMode::BidirectionalBlock,
            litetree_top_k: 20,
            hedge_weight: 0.5,
            loss_kind: SoloSpecLossKind::TvCe,
            lambda_tv: DEFAULT_LAMBDA_TV,
            lambda_ce: DEFAULT_LAMBDA_CE,
            gamma: 0.0,
            lora_rank: rank_deploy,
            lora_rank_train: rank_train,
            lora_rank_deploy: rank_deploy,
            lora_alpha: alpha,
            target_projections,
            draft_layer_ids,
            tap_layers: Vec::new(),
            fusion_dim: 0,
            tail_fusion: false,
        };
        out.validate(cfg.num_hidden_layers)?;
        Ok(out)
    }

    pub fn loss_config(&self) -> SoloSpecLossConfig {
        SoloSpecLossConfig {
            kind: self.loss_kind,
            lambda_tv: self.lambda_tv,
            lambda_ce: self.lambda_ce,
            gamma: self.gamma,
            ce_mode: SoloSpecCeMode::HardArgmax,
        }
    }

    pub fn effective_draft_layers(&self, num_layers: usize) -> Vec<usize> {
        if self.draft_layer_ids.is_empty() {
            (0..num_layers).collect()
        } else {
            self.draft_layer_ids.clone()
        }
    }

    pub fn validate(&self, num_layers: usize) -> Result<()> {
        if self.block_size < 2 || self.block_size > 32 {
            bail!("block_size ({}) must be in 2..=32", self.block_size);
        }
        if self.verify_nodes < 1 || self.verify_nodes > 16 {
            bail!("verify_nodes ({}) must be in 1..=16", self.verify_nodes);
        }
        if self.lora_rank_train == 0 || self.lora_rank_deploy == 0 {
            bail!("lora_rank_train and lora_rank_deploy must be >= 1");
        }
        if self.lora_rank_deploy > self.lora_rank_train {
            bail!(
                "lora_rank_deploy ({}) exceeds lora_rank_train ({})",
                self.lora_rank_deploy,
                self.lora_rank_train
            );
        }
        validate_draft_layer_ids(&self.draft_layer_ids, num_layers)?;
        self.loss_config()
            .validate()
            .map_err(|e| anyhow::anyhow!("invalid SoloSpecLossConfig: {e}"))?;
        Ok(())
    }

    pub fn to_json(&self) -> Result<String> {
        let mut s = serde_json::to_string_pretty(self)?;
        s.push('\n');
        Ok(s)
    }

    pub fn from_json(text: &str) -> Result<Self> {
        Ok(serde_json::from_str(text)?)
    }
}

pub fn validate_draft_layer_ids(ids: &[usize], num_layers: usize) -> Result<()> {
    let mut prev: Option<usize> = None;
    for (idx, &id) in ids.iter().enumerate() {
        if id >= num_layers {
            bail!("draft_layer_ids[{idx}]={id} out of range 0..{num_layers}");
        }
        if let Some(p) = prev {
            if id <= p {
                bail!("draft_layer_ids must be strictly increasing (saw {p} then {id})");
            }
        }
        prev = Some(id);
    }
    Ok(())
}

/// Parse a comma/range layer list (e.g. `"0,3,7,11,51"` or `"36-51"` or `"all"`/`""`).
pub fn parse_draft_layer_spec(spec: &str, num_layers: usize) -> Result<Vec<usize>> {
    let trimmed = spec.trim();
    if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("all") {
        return Ok((0..num_layers).collect());
    }
    let mut out = Vec::new();
    for part in trimmed.split(',') {
        let tok = part.trim();
        if tok.is_empty() {
            continue;
        }
        if let Some((a_s, b_s)) = tok.split_once('-') {
            let a: usize = a_s
                .trim()
                .parse()
                .with_context(|| format!("invalid layer start {a_s:?} in {spec:?}"))?;
            let b: usize = b_s
                .trim()
                .parse()
                .with_context(|| format!("invalid layer end {b_s:?} in {spec:?}"))?;
            if a > b || b >= num_layers {
                bail!("invalid layer range {a}..={b} for num_hidden_layers={num_layers}");
            }
            out.extend(a..=b);
        } else {
            let id: usize = tok
                .parse()
                .with_context(|| format!("invalid layer id {tok:?} in {spec:?}"))?;
            if id >= num_layers {
                bail!("layer id {id} >= num_hidden_layers={num_layers}");
            }
            out.push(id);
        }
    }
    out.sort_unstable();
    out.dedup();
    if out.is_empty() {
        bail!("empty layer selection from {spec:?}");
    }
    Ok(out)
}

/// Top-K verifier token distribution `(token_id, normalized_prob)` for soft-embedding carry.
#[derive(Clone, Debug, PartialEq)]
pub struct TopKCarry {
    pub entries: Vec<(u32, f64)>,
}

impl TopKCarry {
    pub fn from_probs(probs: &[f64], top_k: usize) -> Result<Self> {
        if probs.is_empty() || top_k == 0 {
            bail!("invalid TopKCarry: vocab={} top_k={top_k}", probs.len());
        }
        let k = top_k.min(probs.len());
        let mut top: Vec<(u32, f64)> = Vec::with_capacity(k + 1);
        for (v, &p) in probs.iter().enumerate() {
            if !p.is_finite() || p < 0.0 {
                bail!("non-finite or negative prob {p} at token {v}");
            }
            if p == 0.0 && top.len() >= k {
                continue;
            }
            if top.len() < k || p > top.last().map(|x| x.1).unwrap_or(-1.0) {
                let pos = top
                    .binary_search_by(|a| {
                        p.partial_cmp(&a.1)
                            .unwrap_or(std::cmp::Ordering::Equal)
                            .then_with(|| a.0.cmp(&(v as u32)))
                    })
                    .unwrap_or_else(|e| e);
                top.insert(pos, (v as u32, p));
                if top.len() > k {
                    top.pop();
                }
            }
        }
        let sum: f64 = top.iter().map(|&(_, p)| p).sum();
        if sum <= 0.0 {
            bail!("top-k probabilities sum to 0");
        }
        let entries = top.into_iter().map(|(id, p)| (id, p / sum)).collect();
        Ok(Self { entries })
    }

    pub fn from_sparse(entries: &[(u32, f32)], top_k: usize) -> Result<Self> {
        if entries.is_empty() || top_k == 0 {
            bail!("empty sparse entries for TopKCarry");
        }
        let take = top_k.min(entries.len());
        let mut sum = 0.0f64;
        let mut raw = Vec::with_capacity(take);
        for &(id, p) in entries.iter().take(take) {
            let pf = p as f64;
            if !pf.is_finite() || pf < 0.0 {
                bail!("invalid sparse carry prob {pf} for token {id}");
            }
            sum += pf;
            raw.push((id, pf));
        }
        if sum <= 0.0 {
            bail!("sparse carry probabilities sum to 0");
        }
        Ok(Self {
            entries: raw.into_iter().map(|(id, p)| (id, p / sum)).collect(),
        })
    }

    /// Extract top-`top_k` normalized `(token_id, prob)` pairs directly from a logit row without
    /// running `exp()` across the entire vocabulary.
    pub fn from_logits_f64(logits: &[f64], top_k: usize) -> Result<Self> {
        if logits.is_empty() || top_k == 0 {
            bail!("invalid from_logits_f64: vocab={} top_k={top_k}", logits.len());
        }
        let k = top_k.min(logits.len());
        let mut top: Vec<(u32, f64)> = Vec::with_capacity(k + 1);
        for (tid, &lv) in logits.iter().enumerate() {
            if !lv.is_finite() {
                continue;
            }
            if top.len() < k || lv > top.last().map(|x| x.1).unwrap_or(f64::NEG_INFINITY) {
                let ins = top
                    .binary_search_by(|a| {
                        lv.partial_cmp(&a.1)
                            .unwrap_or(std::cmp::Ordering::Equal)
                            .then_with(|| a.0.cmp(&(tid as u32)))
                    })
                    .unwrap_or_else(|e| e);
                top.insert(ins, (tid as u32, lv));
                if top.len() > k {
                    top.pop();
                }
            }
        }
        if top.is_empty() {
            bail!("all logits non-finite in from_logits_f64");
        }
        let max_l = top[0].1;
        let mut sum_e = 0.0f64;
        let exps: Vec<f64> = top
            .iter()
            .map(|&(_, lv)| {
                let e = (lv - max_l).exp();
                sum_e += e;
                e
            })
            .collect();
        if sum_e <= 0.0 {
            bail!("top-k logit softmax sum to 0");
        }
        Ok(Self {
            entries: top
                .into_iter()
                .zip(exps)
                .map(|((id, _), e)| (id, e / sum_e))
                .collect(),
        })
    }
}

/// Build `[block_size, hidden]` normalized SoloSpec draft canvas embeddings:
/// - `j = 0`: hard embedding of `bonus_token`
/// - `1 <= j < block_size - accepted`: soft prediction carry `sum_k pi_k E[tok_k]`
/// - `max(1, block_size - accepted) <= j < block_size`: hard embedding of `mask_token_id`
/// followed by Muse Glimmer's weightless RMSNorm (`embed_norm`).
#[allow(clippy::too_many_arguments)]
pub fn build_glimmer_draft_canvas(
    cfg: &GlimmerConfig,
    embed_tokens: &Bf16Mat,
    bonus_token: u32,
    accepted: usize,
    block_size: usize,
    mask_token_id: u32,
    rejected_suffix_carry: &[TopKCarry],
) -> Result<Vec<f64>> {
    if block_size == 0 {
        bail!("block_size must be >= 1");
    }
    if accepted > block_size {
        bail!("accepted ({accepted}) exceeds block_size ({block_size})");
    }
    let h = cfg.hidden_size;
    let v = cfg.vocab_size;
    let check_id = |id: u32| -> Result<usize> {
        let u = id as usize;
        if u >= v {
            bail!("token {id} out of vocab {v}");
        }
        Ok(u)
    };
    let bonus = check_id(bonus_token)?;
    let mask = check_id(mask_token_id)?;

    let mut raw = vec![0.0f64; block_size * h];
    let write_hard = |dst: &mut [f64], tok: usize| {
        for c in 0..h {
            dst[c] = embed_tokens.get_f64(tok, c);
        }
    };
    write_hard(&mut raw[0..h], bonus);

    let carry_end = block_size.saturating_sub(accepted);
    for j in 1..block_size {
        let dst = &mut raw[j * h..(j + 1) * h];
        if j < carry_end {
            if let Some(carry) = rejected_suffix_carry.get(j - 1) {
                if !carry.entries.is_empty() {
                    let mut w_sum = 0.0f64;
                    for &(tok_id, pi) in &carry.entries {
                        let u = check_id(tok_id)?;
                        if !pi.is_finite() || pi < 0.0 {
                            bail!("invalid carry weight {pi}");
                        }
                        w_sum += pi;
                        for c in 0..h {
                            dst[c] += pi * embed_tokens.get_f64(u, c);
                        }
                    }
                    if w_sum <= 0.0 {
                        bail!("carry weights sum to 0 at slot {j}");
                    }
                    if (w_sum - 1.0).abs() > 1e-6 {
                        for val in dst.iter_mut() {
                            *val /= w_sum;
                        }
                    }
                    continue;
                }
            }
        }
        write_hard(dst, mask);
    }

    Ok(rms_norm_forward(&raw, None, cfg.rms_norm_eps, block_size, h))
}

/// Subset-capable Muse Glimmer 1.5 backbone holding only the active `draft_layer_ids`
/// plus `embed_tokens`, `output_norm`, and `lm_head` (saving ~3.2x RAM for 16-layer drafts).
#[derive(Clone, Debug)]
pub struct GlimmerDraftBody {
    pub cfg: GlimmerConfig,
    pub embed_tokens: Bf16Mat,
    pub draft_layer_ids: Vec<usize>,
    /// Layers indexed by position in `draft_layer_ids` (`layers[k]` is physical layer `draft_layer_ids[k]`).
    pub layers: Vec<GlimmerLayer>,
    pub output_norm: Vec<f32>,
    pub lm_head: Bf16Mat,
}

impl GlimmerDraftBody {
    pub fn load_from_dir(dir: &Path, cfg: GlimmerConfig, draft_layer_ids: &[usize]) -> Result<Self> {
        Self::load_from_dir_on(dir, cfg, draft_layer_ids, GlimmerBackend::Cpu)
    }

    /// Load a draft body and stream each layer (plus `lm_head`) straight into resident backend
    /// slabs when supported with headroom, dropping CPU `Vec<u16>` copies immediately so peak
    /// load RAM stays ~1x instead of spiking to ~2x during post-load migration.
    pub fn load_from_dir_on(
        dir: &Path,
        cfg: GlimmerConfig,
        draft_layer_ids: &[usize],
        backend: GlimmerBackend<'_>,
    ) -> Result<Self> {
        cfg.validate()?;
        validate_draft_layer_ids(draft_layer_ids, cfg.num_hidden_layers)?;
        let active_ids = if draft_layer_ids.is_empty() {
            (0..cfg.num_hidden_layers).collect::<Vec<_>>()
        } else {
            draft_layer_ids.to_vec()
        };
        let mut st = ShardedSafetensors::open_dir(dir)?;
        let h = cfg.hidden_size;
        let inter = cfg.intermediate_size;
        let qd = cfg.q_dim();
        let kvd = cfg.kv_dim();
        let v = cfg.vocab_size;

        let lm_head_elems = v.saturating_mul(h);
        let layer_elems = qd.saturating_mul(h)
            .saturating_add(kvd.saturating_mul(h))
            .saturating_add(kvd.saturating_mul(h))
            .saturating_add(qd.saturating_mul(h))
            .saturating_add(h.saturating_mul(qd))
            .saturating_add(inter.saturating_mul(h))
            .saturating_add(inter.saturating_mul(h))
            .saturating_add(h.saturating_mul(inter));
        let needed_bytes = lm_head_elems
            .saturating_add(layer_elems.saturating_mul(active_ids.len()))
            .saturating_mul(2);
        let mut stream_adopt = backend.can_adopt_bytes(needed_bytes);
        let mut adopted_bytes = 0usize;
        let mut slabs = 0usize;

        let embed_tokens = Bf16Mat::from_bf16(
            v,
            h,
            st.read_bf16("model.language_model.embed_tokens.weight", &[v, h])?,
        );
        let mut lm_head = Bf16Mat::from_bf16(v, h, st.read_bf16("lm_head.weight", &[v, h])?);
        if stream_adopt {
            match backend.adopt_mat_slab(&mut lm_head)? {
                Some(b) if b > 0 => {
                    adopted_bytes += b;
                    slabs += 1;
                }
                Some(_) => {}
                None => stream_adopt = false,
            }
        }
        let output_norm =
            st.read_f32_with_shift("model.language_model.norm.weight", &[h], true)?;
        let mut layers = Vec::with_capacity(active_ids.len());
        for &l in &active_ids {
            let mut layer = load_single_layer(&mut st, &cfg, l)?;
            if stream_adopt {
                match backend.adopt_layer_slab(&mut layer)? {
                    Some(b) if b > 0 => {
                        adopted_bytes += b;
                        slabs += 1;
                    }
                    Some(_) => {}
                    None => {
                        eprintln!(
                            "GlimmerVulkan: stopped stream slab adoption at slab {slabs} ({:.2} GiB adopted); remaining layers use LRU copy cache",
                            adopted_bytes as f64 / (1024.0 * 1024.0 * 1024.0)
                        );
                        stream_adopt = false;
                    }
                }
            }
            layers.push(layer);
        }
        if slabs > 0 {
            eprintln!(
                "GlimmerVulkan: stream-loaded {} layers + lm_head ({:.2} GiB) into {slabs} resident DEVICE_LOCAL slabs",
                layers.len(),
                adopted_bytes as f64 / (1024.0 * 1024.0 * 1024.0)
            );
        }
        Ok(Self {
            cfg,
            embed_tokens,
            draft_layer_ids: active_ids,
            layers,
            output_norm,
            lm_head,
        })
    }

    pub fn from_body(body: &GlimmerBody, draft_layer_ids: &[usize]) -> Result<Self> {
        validate_draft_layer_ids(draft_layer_ids, body.cfg.num_hidden_layers)?;
        let active_ids = if draft_layer_ids.is_empty() {
            (0..body.cfg.num_hidden_layers).collect::<Vec<_>>()
        } else {
            draft_layer_ids.to_vec()
        };
        let layers = active_ids
            .iter()
            .map(|&l| body.layers[l].clone())
            .collect();
        Ok(Self {
            cfg: body.cfg.clone(),
            embed_tokens: body.embed_tokens.clone(),
            draft_layer_ids: active_ids,
            layers,
            output_norm: body.output_norm.clone(),
            lm_head: body.lm_head.clone(),
        })
    }
}

/// Per-layer cached verifier prefix KV (`[prefix_len, kv_dim]`, post-QK-norm & post-RoPE).
#[derive(Clone, Debug)]
pub struct GlimmerPrefixLayerKv {
    pub k: Vec<f64>,
    pub v: Vec<f64>,
}

/// Cached verifier prefix KV for a set of physical layers (`[0..num_hidden_layers]`, `None` if unused).
#[derive(Clone, Debug)]
pub struct GlimmerVerifierCache {
    pub prefix_len: usize,
    pub layers: Vec<Option<GlimmerPrefixLayerKv>>,
    stashed: Vec<Option<(Vec<f64>, Vec<f64>)>>,
}

impl GlimmerVerifierCache {
    pub fn empty(num_layers: usize) -> Self {
        Self {
            prefix_len: 0,
            layers: vec![None; num_layers],
            stashed: vec![None; num_layers],
        }
    }

    pub fn from_prefix_kv(prefix_len: usize, layers: Vec<Option<GlimmerPrefixLayerKv>>) -> Self {
        let n = layers.len();
        Self {
            prefix_len,
            layers,
            stashed: vec![None; n],
        }
    }

    pub fn commit_stashed(&mut self, n_commit: usize, kv_dim: usize) -> Result<()> {
        for (l, slot) in self.stashed.iter_mut().enumerate() {
            let Some((k_new, v_new)) = slot.take() else {
                continue;
            };
            let take_elems = n_commit * kv_dim;
            if k_new.len() < take_elems || v_new.len() < take_elems {
                bail!("layer {l}: stashed KV smaller than n_commit={n_commit}");
            }
            let dst = self.layers[l].get_or_insert_with(|| GlimmerPrefixLayerKv {
                k: Vec::new(),
                v: Vec::new(),
            });
            dst.k.extend_from_slice(&k_new[..take_elems]);
            dst.v.extend_from_slice(&v_new[..take_elems]);
        }
        self.prefix_len += n_commit;
        Ok(())
    }
}

/// Run causal verifier prefill over `prefix_ids`, returning `(cache, last_token_logits)`.
pub fn prefill_verifier_cache(
    body: &GlimmerBody,
    prefix_ids: &[u32],
    keep_lora: Option<&GlimmerLora>,
    backend: GlimmerBackend<'_>,
) -> Result<(GlimmerVerifierCache, Vec<f64>)> {
    if prefix_ids.is_empty() {
        bail!("prefix_ids must be non-empty");
    }
    let mut cache = GlimmerVerifierCache::empty(body.cfg.num_hidden_layers);
    let all_logits = verify_block_stashed(body, &mut cache, prefix_ids, keep_lora, backend)?;
    let v = body.cfg.vocab_size;
    let last_logits = all_logits[(prefix_ids.len() - 1) * v..prefix_ids.len() * v].to_vec();
    cache.commit_stashed(prefix_ids.len(), body.cfg.kv_dim())?;
    Ok((cache, last_logits))
}

/// Run causal verifier forward on `tokens` (`[M]`) reading `cache` and stashing candidate KV.
pub fn verify_block_stashed(
    body: &GlimmerBody,
    cache: &mut GlimmerVerifierCache,
    tokens: &[u32],
    keep_lora: Option<&GlimmerLora>,
    backend: GlimmerBackend<'_>,
) -> Result<Vec<f64>> {
    let cfg = &body.cfg;
    let m = tokens.len();
    if m == 0 {
        bail!("verify_block_stashed: tokens must be non-empty");
    }
    let p_len = cache.prefix_len;
    let h = cfg.hidden_size;
    let qd = cfg.q_dim();
    let kvd = cfg.kv_dim();
    let n_heads = cfg.num_attention_heads;
    let n_kv = cfg.num_key_value_heads;
    let hd = cfg.head_dim;
    let g_size = cfg.kv_group_size();
    let attn_scale = 1.0 / (hd as f64).sqrt();

    let mut x = forward_embed_norm(cfg, &body.embed_tokens, tokens)?;
    for (l, layer) in body.layers.iter().enumerate() {
        let kl = keep_lora.map(|a| &a.layers[l]);
        let attn_inp = rms_norm_forward(&x, Some(&layer.input_norm), cfg.rms_norm_eps, m, h);
        let mut q = layer.q_proj.matmul_t_on(&attn_inp, m, backend)?;
        let mut k = layer.k_proj.matmul_t_on(&attn_inp, m, backend)?;
        let mut v_blk = layer.v_proj.matmul_t_on(&attn_inp, m, backend)?;
        let mut gate_pre = layer.gate_proj.matmul_t_on(&attn_inp, m, backend)?;
        if let Some(src) = kl {
            if let Some(mat) = &src.q {
                mat.add_forward(&attn_inp, m, &mut q);
            }
            if let Some(mat) = &src.k {
                mat.add_forward(&attn_inp, m, &mut k);
            }
            if let Some(mat) = &src.v {
                mat.add_forward(&attn_inp, m, &mut v_blk);
            }
            if let Some(mat) = &src.gate {
                mat.add_forward(&attn_inp, m, &mut gate_pre);
            }
        }
        let mut qr = rms_norm_forward(&q, None, cfg.rms_norm_eps, m * n_heads, hd);
        for s in &mut qr {
            *s *= cfg.qk_scale_factor;
        }
        let mut kr = rms_norm_forward(&k, None, cfg.rms_norm_eps, m * n_kv, hd);
        if let Some(theta) = cfg.rope_theta(l) {
            apply_rotate_half_rope_with_offset(&mut qr, m, p_len, n_heads, hd, theta, false);
            apply_rotate_half_rope_with_offset(&mut kr, m, p_len, n_kv, hd, theta, false);
        }

        let (k_all, v_all) = if let Some(pc) = &cache.layers[l] {
            let mut ka = Vec::with_capacity((p_len + m) * kvd);
            ka.extend_from_slice(&pc.k);
            ka.extend_from_slice(&kr);
            let mut va = Vec::with_capacity((p_len + m) * kvd);
            va.extend_from_slice(&pc.v);
            va.extend_from_slice(&v_blk);
            (ka, va)
        } else {
            (kr.clone(), v_blk.clone())
        };
        cache.stashed[l] = Some((kr, v_blk));

        let window = cfg.is_sliding(l).then_some(cfg.sliding_window);
        let mut attn_out = vec![0.0f64; m * qd];
        for qh in 0..n_heads {
            let kvh = qh / g_size;
            for bi in 0..m {
                let abs_i = p_len + bi;
                let s_start = window.map(|w| (abs_i + 1).saturating_sub(w)).unwrap_or(0);
                let len = abs_i - s_start + 1;
                let mut probs = vec![0.0f64; len];
                let mut max_s = f64::NEG_INFINITY;
                let q_off = bi * qd + qh * hd;
                for (idx, j) in (s_start..=abs_i).enumerate() {
                    let k_off = j * kvd + kvh * hd;
                    let mut dot = 0.0f64;
                    for d in 0..hd {
                        dot += qr[q_off + d] * k_all[k_off + d];
                    }
                    let sc = dot * attn_scale;
                    probs[idx] = sc;
                    if sc > max_s {
                        max_s = sc;
                    }
                }
                let mut sum_e = 0.0f64;
                for p in &mut probs {
                    *p = (*p - max_s).exp();
                    sum_e += *p;
                }
                let inv_e = 1.0 / sum_e;
                let out_off = bi * qd + qh * hd;
                for (idx, j) in (s_start..=abs_i).enumerate() {
                    let w = probs[idx] * inv_e;
                    let v_off = j * kvd + kvh * hd;
                    for d in 0..hd {
                        attn_out[out_off + d] += w * v_all[v_off + d];
                    }
                }
            }
        }

        let gated: Vec<f64> = (0..m * qd)
            .map(|idx| attn_out[idx] * sigmoid(gate_pre[idx]))
            .collect();
        let mut ao = layer.o_proj.matmul_t_on(&gated, m, backend)?;
        if let Some(src) = kl {
            if let Some(mat) = &src.o {
                mat.add_forward(&gated, m, &mut ao);
            }
        }
        let ao_norm = rms_norm_forward(&ao, Some(&layer.post_attn_norm), cfg.post_norm_eps, m, h);
        let ffn_inp: Vec<f64> = (0..m * h).map(|idx| x[idx] + ao_norm[idx]).collect();
        let fn_in = rms_norm_forward(&ffn_inp, Some(&layer.pre_ffn_norm), cfg.rms_norm_eps, m, h);
        let fg = layer.ff_gate_proj.matmul_t_on(&fn_in, m, backend)?;
        let fu = layer.ff_up_proj.matmul_t_on(&fn_in, m, backend)?;
        let fm: Vec<f64> = (0..m * cfg.intermediate_size)
            .map(|idx| fg[idx] * sigmoid(fg[idx]) * fu[idx])
            .collect();
        let fo = layer.ff_down_proj.matmul_t_on(&fm, m, backend)?;
        let fo_norm = rms_norm_forward(&fo, Some(&layer.post_ffn_norm), cfg.post_norm_eps, m, h);
        x = (0..m * h).map(|idx| ffn_inp[idx] + fo_norm[idx]).collect();
    }

    let out_normed = rms_norm_forward(&x, Some(&body.output_norm), cfg.rms_norm_eps, m, h);
    let mut logits = body.lm_head.matmul_t_on(&out_normed, m, backend)?;
    let om = cfg.output_multiplier;
    let cap = cfg.final_logit_softcapping;
    for z in &mut logits {
        let mut val = *z * om;
        if cap > 0.0 {
            val = cap * (val / cap).tanh();
        }
        *z = val;
    }
    Ok(logits)
}

/// One independent prompt block in a cross-prompt batched SoloSpec draft forward/backward pass.
pub struct DraftBatchItem<'a> {
    pub prefix_kv: Option<&'a [Option<GlimmerPrefixLayerKv>]>,
    pub prefix_len: usize,
    pub block_embeds: &'a [f64],
    pub block_len: usize,
}

struct DraftLayerCache {
    phys_layer: usize,
    inp_sa: Vec<f64>,
    attn_inp: Vec<f64>,
    q: Vec<f64>,
    k: Vec<f64>,
    qr: Vec<f64>,
    k_all: Vec<Vec<f64>>,
    v_all: Vec<Vec<f64>>,
    attn_out: Vec<f64>,
    attn_lse: Vec<f32>,
    gate: Vec<f64>,
    gated: Vec<f64>,
    ao: Vec<f64>,
    ffn_inp: Vec<f64>,
    fn_in: Vec<f64>,
    fg: Vec<f64>,
    fu: Vec<f64>,
    fm: Vec<f64>,
    fo: Vec<f64>,
}

/// Saved intermediate activations for exact reverse-mode draft LoRA backward
/// (supports both single-prompt and cross-prompt batched passes).
pub struct DraftForwardCache {
    prefix_lens: Vec<usize>,
    block_lens: Vec<usize>,
    pub(crate) offsets: Vec<usize>,
    pub(crate) total_t: usize,
    vocab_size: usize,
    mask_mode: BlockMaskMode,
    pub(crate) pre_out_norm: Vec<f64>,
    capped_logits: Vec<f64>,
    vk_head: Option<GlimmerVkHeadLogits>,
    layers: Vec<DraftLayerCache>,
}

fn par_map_vec<T: Copy + Send + Sync, U: Copy + Send>(
    src: &[T],
    min_work: usize,
    f: impl Fn(T) -> U + Sync,
) -> Vec<U> {
    let n = src.len();
    let workers = parallel_workers(n, n, min_work);
    if workers <= 1 {
        return src.iter().map(|&v| f(v)).collect();
    }
    let chunk = n.div_ceil(workers);
    let mut out = Vec::<U>::with_capacity(n);
    let out_ptr = out.spare_capacity_mut().as_mut_ptr() as usize;
    par_for(n.div_ceil(chunk), |wi| {
        let s0 = wi * chunk;
        let s1 = (s0 + chunk).min(n);
        let d_ch = unsafe { std::slice::from_raw_parts_mut((out_ptr as *mut U).add(s0), s1 - s0) };
        for (d, &s) in d_ch.iter_mut().zip(&src[s0..s1]) {
            *d = f(s);
        }
    });
    // Every slot in 0..n was initialized above.
    unsafe { out.set_len(n) };
    out
}

fn par_gate_gated_fwd(attn_out: &[f64], gate_pre: &[f64]) -> (Vec<f64>, Vec<f64>) {
    let n = gate_pre.len();
    let mut gate = Vec::<f64>::with_capacity(n);
    let mut gated = Vec::<f64>::with_capacity(n);
    let g_ptr = gate.spare_capacity_mut().as_mut_ptr() as usize;
    let gt_ptr = gated.spare_capacity_mut().as_mut_ptr() as usize;
    let workers = parallel_workers(n, n, 65_536);
    if workers <= 1 {
        let gs = unsafe { std::slice::from_raw_parts_mut(g_ptr as *mut f64, n) };
        let gts = unsafe { std::slice::from_raw_parts_mut(gt_ptr as *mut f64, n) };
        for i in 0..n {
            let g = sigmoid(gate_pre[i]);
            gs[i] = g;
            gts[i] = attn_out[i] * g;
        }
    } else {
        let chunk = n.div_ceil(workers);
        par_for(n.div_ceil(chunk), |wi| {
            let s0 = wi * chunk;
            let s1 = (s0 + chunk).min(n);
            let gs = unsafe { std::slice::from_raw_parts_mut((g_ptr as *mut f64).add(s0), s1 - s0) };
            let gts = unsafe { std::slice::from_raw_parts_mut((gt_ptr as *mut f64).add(s0), s1 - s0) };
            for i in 0..(s1 - s0) {
                let s = sigmoid(gate_pre[s0 + i]);
                gs[i] = s;
                gts[i] = attn_out[s0 + i] * s;
            }
        });
    }
    unsafe {
        gate.set_len(n);
        gated.set_len(n);
    }
    (gate, gated)
}

fn par_gate_bwd(gate: &[f64], attn_out: &[f64], d_gated: &[f64]) -> (Vec<f64>, Vec<f64>) {
    let n = gate.len();
    let mut d_attn_out = Vec::<f64>::with_capacity(n);
    let mut d_gate_pre = Vec::<f64>::with_capacity(n);
    let dao_ptr = d_attn_out.spare_capacity_mut().as_mut_ptr() as usize;
    let dgp_ptr = d_gate_pre.spare_capacity_mut().as_mut_ptr() as usize;
    let workers = parallel_workers(n, n, 65_536);
    if workers <= 1 {
        let daos = unsafe { std::slice::from_raw_parts_mut(dao_ptr as *mut f64, n) };
        let dgps = unsafe { std::slice::from_raw_parts_mut(dgp_ptr as *mut f64, n) };
        for i in 0..n {
            let g = gate[i];
            daos[i] = d_gated[i] * g;
            dgps[i] = d_gated[i] * attn_out[i] * g * (1.0 - g);
        }
    } else {
        let chunk = n.div_ceil(workers);
        par_for(n.div_ceil(chunk), |wi| {
            let s0 = wi * chunk;
            let s1 = (s0 + chunk).min(n);
            let daos = unsafe { std::slice::from_raw_parts_mut((dao_ptr as *mut f64).add(s0), s1 - s0) };
            let dgps = unsafe { std::slice::from_raw_parts_mut((dgp_ptr as *mut f64).add(s0), s1 - s0) };
            for i in 0..(s1 - s0) {
                let gi = gate[s0 + i];
                daos[i] = d_gated[s0 + i] * gi;
                dgps[i] = d_gated[s0 + i] * attn_out[s0 + i] * gi * (1.0 - gi);
            }
        });
    }
    unsafe {
        d_attn_out.set_len(n);
        d_gate_pre.set_len(n);
    }
    (d_attn_out, d_gate_pre)
}

fn par_swiglu_fwd(fg: &[f64], fu: &[f64]) -> Vec<f64> {
    let n = fg.len();
    let mut fm = Vec::<f64>::with_capacity(n);
    let fm_ptr = fm.spare_capacity_mut().as_mut_ptr() as usize;
    let workers = parallel_workers(n, n, 65_536);
    if workers <= 1 {
        let dst = unsafe { std::slice::from_raw_parts_mut(fm_ptr as *mut f64, n) };
        for i in 0..n {
            dst[i] = fg[i] * sigmoid(fg[i]) * fu[i];
        }
    } else {
        let chunk = n.div_ceil(workers);
        par_for(n.div_ceil(chunk), |wi| {
            let s0 = wi * chunk;
            let s1 = (s0 + chunk).min(n);
            let dst = unsafe { std::slice::from_raw_parts_mut((fm_ptr as *mut f64).add(s0), s1 - s0) };
            for i in 0..(s1 - s0) {
                let g = fg[s0 + i];
                dst[i] = g * sigmoid(g) * fu[s0 + i];
            }
        });
    }
    unsafe { fm.set_len(n) };
    fm
}

fn par_swiglu_bwd(fg: &[f64], fu: &[f64], d_fm: &[f64]) -> (Vec<f64>, Vec<f64>) {
    let n = fg.len();
    let mut d_fg = Vec::<f64>::with_capacity(n);
    let mut d_fu = Vec::<f64>::with_capacity(n);
    let dfg_ptr = d_fg.spare_capacity_mut().as_mut_ptr() as usize;
    let dfu_ptr = d_fu.spare_capacity_mut().as_mut_ptr() as usize;
    let workers = parallel_workers(n, n, 65_536);
    if workers <= 1 {
        let dg = unsafe { std::slice::from_raw_parts_mut(dfg_ptr as *mut f64, n) };
        let du = unsafe { std::slice::from_raw_parts_mut(dfu_ptr as *mut f64, n) };
        for i in 0..n {
            let g = fg[i];
            let s = sigmoid(g);
            du[i] = d_fm[i] * g * s;
            dg[i] = d_fm[i] * fu[i] * s * (1.0 + g * (1.0 - s));
        }
    } else {
        let chunk = n.div_ceil(workers);
        par_for(n.div_ceil(chunk), |wi| {
            let s0 = wi * chunk;
            let s1 = (s0 + chunk).min(n);
            let dg = unsafe { std::slice::from_raw_parts_mut((dfg_ptr as *mut f64).add(s0), s1 - s0) };
            let du = unsafe { std::slice::from_raw_parts_mut((dfu_ptr as *mut f64).add(s0), s1 - s0) };
            for i in 0..(s1 - s0) {
                let g = fg[s0 + i];
                let s = sigmoid(g);
                let dm = d_fm[s0 + i];
                du[i] = dm * g * s;
                dg[i] = dm * fu[s0 + i] * s * (1.0 + g * (1.0 - s));
            }
        });
    }
    unsafe {
        d_fg.set_len(n);
        d_fu.set_len(n);
    }
    (d_fg, d_fu)
}

fn par_add_vec(a: &[f64], b: &[f64]) -> Vec<f64> {
    let n = a.len();
    let mut out = Vec::<f64>::with_capacity(n);
    let o_ptr = out.spare_capacity_mut().as_mut_ptr() as usize;
    let workers = parallel_workers(n, n, 65_536);
    if workers <= 1 {
        let dst = unsafe { std::slice::from_raw_parts_mut(o_ptr as *mut f64, n) };
        for i in 0..n {
            dst[i] = a[i] + b[i];
        }
    } else {
        let chunk = n.div_ceil(workers);
        par_for(n.div_ceil(chunk), |wi| {
            let s0 = wi * chunk;
            let s1 = (s0 + chunk).min(n);
            let dst = unsafe { std::slice::from_raw_parts_mut((o_ptr as *mut f64).add(s0), s1 - s0) };
            for i in 0..(s1 - s0) {
                dst[i] = a[s0 + i] + b[s0 + i];
            }
        });
    }
    unsafe { out.set_len(n) };
    out
}

impl DraftForwardCache {
    pub fn capped_logits(&self) -> &[f64] {
        &self.capped_logits
    }

    pub fn num_items(&self) -> usize {
        self.block_lens.len()
    }

    pub fn item_capped_logits(&self, item_idx: usize) -> &[f64] {
        let start = self.offsets[item_idx] * self.vocab_size;
        let end = self.offsets[item_idx + 1] * self.vocab_size;
        &self.capped_logits[start..end]
    }
}

/// Run the SoloSpec draft forward pass over `block_embeds` (`[block_len, hidden]`) through
/// `draft.draft_layer_ids` attending causally to `prefix_kv[0..prefix_len]` and with
/// `mask_mode` inside the draft block.
#[allow(clippy::too_many_arguments)]
pub fn forward_solospec_draft(
    draft: &GlimmerDraftBody,
    prefix_kv: Option<&[Option<GlimmerPrefixLayerKv>]>,
    prefix_len: usize,
    block_embeds: &[f64],
    block_len: usize,
    mask_mode: BlockMaskMode,
    lora: Option<&GlimmerLora>,
    keep_lora: Option<&GlimmerLora>,
    backend: GlimmerBackend<'_>,
) -> Result<DraftForwardCache> {
    let item = DraftBatchItem {
        prefix_kv,
        prefix_len,
        block_embeds,
        block_len,
    };
    forward_solospec_draft_batch(draft, &[item], mask_mode, lora, keep_lora, backend)
}

/// Cross-prompt batched SoloSpec draft forward pass: concatenates all `items` along the token
/// dimension so every dense BF16 projection (`q, k, v, gate, o, ff_gate, ff_up, ff_down, lm_head`)
/// reads the base weights ONCE per rollout tick. Attention and RoPE remain strictly per-item.
#[allow(clippy::too_many_arguments)]
pub fn forward_solospec_draft_batch(
    draft: &GlimmerDraftBody,
    items: &[DraftBatchItem<'_>],
    mask_mode: BlockMaskMode,
    lora: Option<&GlimmerLora>,
    keep_lora: Option<&GlimmerLora>,
    backend: GlimmerBackend<'_>,
) -> Result<DraftForwardCache> {
    forward_solospec_draft_batch_inner(draft, items, mask_mode, lora, keep_lora, backend, true, false)
}

fn vk_site(opt: Option<&crate::glimmer::body::GlimmerLoraMat>) -> Option<crate::glimmer::vk_mm::VkLoraSite<'_>> {
    opt.map(|m| crate::glimmer::vk_mm::VkLoraSite {
        a: m.a.as_slice(),
        b: m.b.as_slice(),
        rank: m.rank,
        scale: m.scale as f32,
    })
}

fn site_registered(
    vk: &crate::glimmer::vk_mm::GlimmerVulkan,
    opt: Option<&crate::glimmer::body::GlimmerLoraMat>,
) -> bool {
    match opt {
        Some(m) => vk.has_train_param(&m.a) && vk.has_train_param(&m.b),
        None => true,
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn forward_solospec_draft_batch_inner(
    draft: &GlimmerDraftBody,
    items: &[DraftBatchItem<'_>],
    mask_mode: BlockMaskMode,
    lora: Option<&GlimmerLora>,
    keep_lora: Option<&GlimmerLora>,
    backend: GlimmerBackend<'_>,
    keep_bwd_cache: bool,
    resident_head: bool,
) -> Result<DraftForwardCache> {
    forward_solospec_draft_batch_impl(
        draft,
        items,
        mask_mode,
        lora,
        keep_lora,
        backend,
        keep_bwd_cache,
        resident_head,
        None,
    )
}

#[allow(clippy::too_many_arguments)]
fn forward_solospec_draft_batch_impl(
    draft: &GlimmerDraftBody,
    items: &[DraftBatchItem<'_>],
    mask_mode: BlockMaskMode,
    lora: Option<&GlimmerLora>,
    keep_lora: Option<&GlimmerLora>,
    backend: GlimmerBackend<'_>,
    keep_bwd_cache: bool,
    resident_head: bool,
    mut prof: Option<&mut StepProfile>,
) -> Result<DraftForwardCache> {
    let cfg = &draft.cfg;
    let h = cfg.hidden_size;
    if items.is_empty() {
        bail!("forward_solospec_draft_batch requires at least one item");
    }
    let mut prefix_lens = Vec::with_capacity(items.len());
    let mut block_lens = Vec::with_capacity(items.len());
    let mut offsets = Vec::with_capacity(items.len() + 1);
    offsets.push(0usize);
    let mut total_t = 0usize;
    for (gi, it) in items.iter().enumerate() {
        if it.block_len == 0 || it.block_embeds.len() != it.block_len * h {
            bail!(
                "item {gi}: block_embeds len {} != [{}, {h}]",
                it.block_embeds.len(),
                it.block_len
            );
        }
        prefix_lens.push(it.prefix_len);
        block_lens.push(it.block_len);
        total_t += it.block_len;
        offsets.push(total_t);
    }

    let qd = cfg.q_dim();
    let kvd = cfg.kv_dim();
    let n_heads = cfg.num_attention_heads;
    let n_kv = cfg.num_key_value_heads;
    let hd = cfg.head_dim;
    let g_size = cfg.kv_group_size();
    let attn_scale = 1.0 / (hd as f64).sqrt();
    let n_items = items.len();

    let mut x = Vec::with_capacity(total_t * h);
    for it in items {
        x.extend_from_slice(it.block_embeds);
    }
    let mut layer_caches = Vec::with_capacity(if keep_bwd_cache { draft.layers.len() } else { 0 });

    for (&phys_l, layer) in draft.draft_layer_ids.iter().zip(&draft.layers) {
        let ll = lora.map(|a| &a.layers[phys_l]);
        let kl = keep_lora.map(|a| &a.layers[phys_l]);
        let inp_sa = x;
        let t_norm = prof.as_ref().map(|_| std::time::Instant::now());
        let attn_inp = rms_norm_forward(&inp_sa, Some(&layer.input_norm), cfg.rms_norm_eps, total_t, h);
        if let (Some(t0), Some(ref mut p)) = (t_norm, prof.as_deref_mut()) {
            p.fwd_norm_ms += t0.elapsed().as_secs_f64() * 1e3;
        }

        let t_mm = prof.as_ref().map(|_| std::time::Instant::now());
        let (mut q, mut k, mut v_blk, mut gate_pre, qkv_lora_done) = match backend {
            GlimmerBackend::Vulkan(vk) => {
                let use_gpu_lora = kl.is_none()
                    && ll.is_some_and(|s| {
                        (s.q.is_some() || s.k.is_some() || s.v.is_some() || s.gate.is_some())
                            && site_registered(vk, s.q.as_ref())
                            && site_registered(vk, s.k.as_ref())
                            && site_registered(vk, s.v.as_ref())
                            && site_registered(vk, s.gate.as_ref())
                    });
                let jobs = [
                    (&*layer.q_proj.data, layer.q_proj.out_dim),
                    (&*layer.k_proj.data, layer.k_proj.out_dim),
                    (&*layer.v_proj.data, layer.v_proj.out_dim),
                    (&*layer.gate_proj.data, layer.gate_proj.out_dim),
                ];
                let mut outs = if use_gpu_lora {
                    let s = ll.unwrap();
                    let loras = [
                        vk_site(s.q.as_ref()),
                        vk_site(s.k.as_ref()),
                        vk_site(s.v.as_ref()),
                        vk_site(s.gate.as_ref()),
                    ];
                    vk.proj_and_lora_fwd_multi(&attn_inp, &jobs, &loras, total_t, h)?
                } else {
                    vk.matmul_t_multi(&attn_inp, &jobs, total_t, h)?
                };
                let gate_pre = outs.pop().unwrap();
                let v_blk = outs.pop().unwrap();
                let k = outs.pop().unwrap();
                let q = outs.pop().unwrap();
                (q, k, v_blk, gate_pre, use_gpu_lora)
            }
            _ => (
                layer.q_proj.matmul_t_on(&attn_inp, total_t, backend)?,
                layer.k_proj.matmul_t_on(&attn_inp, total_t, backend)?,
                layer.v_proj.matmul_t_on(&attn_inp, total_t, backend)?,
                layer.gate_proj.matmul_t_on(&attn_inp, total_t, backend)?,
                false,
            ),
        };
        if let (Some(t0), Some(ref mut p)) = (t_mm, prof.as_deref_mut()) {
            p.fwd_mm_ms += t0.elapsed().as_secs_f64() * 1e3;
        }
        if !qkv_lora_done {
            let t_lora = prof.as_ref().map(|_| std::time::Instant::now());
            for src in [ll, kl].into_iter().flatten() {
                if let Some(m) = &src.q {
                    m.add_forward(&attn_inp, total_t, &mut q);
                }
                if let Some(m) = &src.k {
                    m.add_forward(&attn_inp, total_t, &mut k);
                }
                if let Some(m) = &src.v {
                    m.add_forward(&attn_inp, total_t, &mut v_blk);
                }
                if let Some(m) = &src.gate {
                    m.add_forward(&attn_inp, total_t, &mut gate_pre);
                }
            }
            if let (Some(t0), Some(ref mut p)) = (t_lora, prof.as_deref_mut()) {
                p.fwd_lora_ms += t0.elapsed().as_secs_f64() * 1e3;
            }
        }

        let t_attn = prof.as_ref().map(|_| std::time::Instant::now());
        let mut qr = rms_norm_forward(&q, None, cfg.rms_norm_eps, total_t * n_heads, hd);
        for s in &mut qr {
            *s *= cfg.qk_scale_factor;
        }
        let mut kr = rms_norm_forward(&k, None, cfg.rms_norm_eps, total_t * n_kv, hd);
        let theta = cfg.rope_theta(phys_l);
        let window = cfg.is_sliding(phys_l).then_some(cfg.sliding_window);

        // Validate prefix KV up front before splitting slices across threads.
        let mut k_all_vec: Vec<Vec<f64>> = Vec::with_capacity(n_items);
        let mut v_all_vec: Vec<Vec<f64>> = Vec::with_capacity(n_items);
        for (gi, it) in items.iter().enumerate() {
            let b_len = it.block_len;
            let p_len = it.prefix_len;
            let off = offsets[gi];
            let qr_slice = &mut qr[off * qd..(off + b_len) * qd];
            let kr_slice = &mut kr[off * kvd..(off + b_len) * kvd];
            if let Some(th) = theta {
                apply_rotate_half_rope_with_offset(qr_slice, b_len, p_len, n_heads, hd, th, false);
                apply_rotate_half_rope_with_offset(kr_slice, b_len, p_len, n_kv, hd, th, false);
            }
            let v_slice = &v_blk[off * kvd..(off + b_len) * kvd];
            if p_len > 0 {
                let pkv = it
                    .prefix_kv
                    .and_then(|arr| arr.get(phys_l))
                    .and_then(|opt| opt.as_ref())
                    .with_context(|| {
                        format!("item {gi}: missing verifier prefix KV for draft layer {phys_l} (prefix_len={p_len})")
                    })?;
                if pkv.k.len() < p_len * kvd || pkv.v.len() < p_len * kvd {
                    bail!("item {gi} layer {phys_l}: prefix KV shorter than prefix_len={p_len}");
                }
                let mut ka = Vec::with_capacity((p_len + b_len) * kvd);
                ka.extend_from_slice(&pkv.k[..p_len * kvd]);
                ka.extend_from_slice(kr_slice);
                let mut va = Vec::with_capacity((p_len + b_len) * kvd);
                va.extend_from_slice(&pkv.v[..p_len * kvd]);
                va.extend_from_slice(v_slice);
                k_all_vec.push(ka);
                v_all_vec.push(va);
            } else {
                k_all_vec.push(kr_slice.to_vec());
                v_all_vec.push(v_slice.to_vec());
            }
        }

        let run_attn_item = |p_len: usize,
                             b_len: usize,
                             qr_s: &[f64],
                             ka: &[f64],
                             va: &[f64],
                             out_s: &mut [f64]| {
            let total = p_len + b_len;
            let mut scores = vec![f64::NEG_INFINITY; total];
            for qh in 0..n_heads {
                let kvh = qh / g_size;
                for bi in 0..b_len {
                    let abs_i = p_len + bi;
                    let j_hi = match mask_mode {
                        BlockMaskMode::Causal => abs_i + 1,
                        BlockMaskMode::BidirectionalBlock => total,
                    };
                    let j_lo = window.map_or(0, |w| (abs_i + 1).saturating_sub(w));
                    for s in &mut scores[j_lo..j_hi] {
                        *s = f64::NEG_INFINITY;
                    }
                    let mut max_s = f64::NEG_INFINITY;
                    let q_off = bi * qd + qh * hd;
                    for j in j_lo..j_hi {
                        if let Some(w) = window {
                            if abs_i.abs_diff(j) >= w {
                                continue;
                            }
                        }
                        let k_off = j * kvd + kvh * hd;
                        let mut dot = 0.0f64;
                        for d in 0..hd {
                            dot += qr_s[q_off + d] * ka[k_off + d];
                        }
                        let sc = dot * attn_scale;
                        scores[j] = sc;
                        if sc > max_s {
                            max_s = sc;
                        }
                    }
                    let mut sum_e = 0.0f64;
                    for j in j_lo..j_hi {
                        if scores[j].is_finite() {
                            let e = (scores[j] - max_s).exp();
                            scores[j] = e;
                            sum_e += e;
                        } else {
                            scores[j] = 0.0;
                        }
                    }
                    let inv_e = 1.0 / sum_e;
                    let out_off = bi * qd + qh * hd;
                    for j in j_lo..j_hi {
                        let w = scores[j] * inv_e;
                        if w == 0.0 {
                            continue;
                        }
                        let v_off = j * kvd + kvh * hd;
                        for d in 0..hd {
                            out_s[out_off + d] += w * va[v_off + d];
                        }
                    }
                }
            }
        };

        let (attn_out, attn_lse) = match backend {
            GlimmerBackend::Vulkan(vk) if hd <= 512 => {
                let vk_items: Vec<crate::glimmer::vk_mm::VkAttnItem<'_>> = (0..n_items)
                    .map(|gi| crate::glimmer::vk_mm::VkAttnItem {
                        prefix_len: prefix_lens[gi],
                        block_len: block_lens[gi],
                        k_all: k_all_vec[gi].as_slice(),
                        v_all: v_all_vec[gi].as_slice(),
                    })
                    .collect();
                vk.attn_fwd(
                    &qr,
                    &vk_items,
                    n_heads,
                    n_kv,
                    hd,
                    matches!(mask_mode, BlockMaskMode::BidirectionalBlock),
                    window,
                    attn_scale,
                )?
            }
            _ => {
                let mut ao_cpu = vec![0.0f64; total_t * qd];
                if n_items <= 1 {
                    run_attn_item(prefix_lens[0], block_lens[0], &qr, &k_all_vec[0], &v_all_vec[0], &mut ao_cpu);
                } else {
                    let out_ptr = ao_cpu.as_mut_ptr() as usize;
                    par_for(n_items, |gi| {
                        let b_len = block_lens[gi];
                        let off = offsets[gi];
                        let os = unsafe {
                            std::slice::from_raw_parts_mut((out_ptr as *mut f64).add(off * qd), b_len * qd)
                        };
                        run_attn_item(
                            prefix_lens[gi],
                            b_len,
                            &qr[off * qd..(off + b_len) * qd],
                            k_all_vec[gi].as_slice(),
                            v_all_vec[gi].as_slice(),
                            os,
                        );
                    });
                }
                (ao_cpu, Vec::new())
            }
        };
        if let (Some(t0), Some(ref mut p)) = (t_attn, prof.as_deref_mut()) {
            p.fwd_attn_ms += t0.elapsed().as_secs_f64() * 1e3;
        }

        let t_norm2 = prof.as_ref().map(|_| std::time::Instant::now());
        let (gate, gated) = par_gate_gated_fwd(&attn_out, &gate_pre);
        if let (Some(t0), Some(ref mut p)) = (t_norm2, prof.as_deref_mut()) {
            p.fwd_norm_ms += t0.elapsed().as_secs_f64() * 1e3;
        }
        let t_mm_o = prof.as_ref().map(|_| std::time::Instant::now());
        let (mut ao, o_lora_done) = match backend {
            GlimmerBackend::Vulkan(vk) if kl.is_none() && ll.is_some_and(|s| s.o.is_some() && site_registered(vk, s.o.as_ref())) => {
                let s = ll.unwrap();
                let mut outs = vk.proj_and_lora_fwd_multi(
                    &gated,
                    &[(&*layer.o_proj.data, layer.o_proj.out_dim)],
                    &[vk_site(s.o.as_ref())],
                    total_t,
                    qd,
                )?;
                (outs.pop().unwrap(), true)
            }
            _ => (layer.o_proj.matmul_t_on(&gated, total_t, backend)?, false),
        };
        if let (Some(t0), Some(ref mut p)) = (t_mm_o, prof.as_deref_mut()) {
            p.fwd_mm_ms += t0.elapsed().as_secs_f64() * 1e3;
        }
        if !o_lora_done {
            let t_lora_o = prof.as_ref().map(|_| std::time::Instant::now());
            for src in [ll, kl].into_iter().flatten() {
                if let Some(m) = &src.o {
                    m.add_forward(&gated, total_t, &mut ao);
                }
            }
            if let (Some(t0), Some(ref mut p)) = (t_lora_o, prof.as_deref_mut()) {
                p.fwd_lora_ms += t0.elapsed().as_secs_f64() * 1e3;
            }
        }
        let t_norm3 = prof.as_ref().map(|_| std::time::Instant::now());
        let ao_norm = rms_norm_forward(&ao, Some(&layer.post_attn_norm), cfg.post_norm_eps, total_t, h);
        let ffn_inp = par_add_vec(&inp_sa, &ao_norm);

        let fn_in = rms_norm_forward(&ffn_inp, Some(&layer.pre_ffn_norm), cfg.rms_norm_eps, total_t, h);
        if let (Some(t0), Some(ref mut p)) = (t_norm3, prof.as_deref_mut()) {
            p.fwd_norm_ms += t0.elapsed().as_secs_f64() * 1e3;
        }
        let t_mm_ff = prof.as_ref().map(|_| std::time::Instant::now());
        let (mut fg, mut fu, ff_lora_done) = match backend {
            GlimmerBackend::Vulkan(vk) => {
                let use_gpu_lora = kl.is_none()
                    && ll.is_some_and(|s| {
                        (s.ff_gate.is_some() || s.ff_up.is_some())
                            && site_registered(vk, s.ff_gate.as_ref())
                            && site_registered(vk, s.ff_up.as_ref())
                    });
                let jobs = [
                    (&*layer.ff_gate_proj.data, layer.ff_gate_proj.out_dim),
                    (&*layer.ff_up_proj.data, layer.ff_up_proj.out_dim),
                ];
                let mut outs = if use_gpu_lora {
                    let s = ll.unwrap();
                    vk.proj_and_lora_fwd_multi(
                        &fn_in,
                        &jobs,
                        &[vk_site(s.ff_gate.as_ref()), vk_site(s.ff_up.as_ref())],
                        total_t,
                        h,
                    )?
                } else {
                    vk.matmul_t_multi(&fn_in, &jobs, total_t, h)?
                };
                let fu = outs.pop().unwrap();
                let fg = outs.pop().unwrap();
                (fg, fu, use_gpu_lora)
            }
            _ => (
                layer.ff_gate_proj.matmul_t_on(&fn_in, total_t, backend)?,
                layer.ff_up_proj.matmul_t_on(&fn_in, total_t, backend)?,
                false,
            ),
        };
        if let (Some(t0), Some(ref mut p)) = (t_mm_ff, prof.as_deref_mut()) {
            p.fwd_mm_ms += t0.elapsed().as_secs_f64() * 1e3;
        }
        if !ff_lora_done {
            let t_lora_ff = prof.as_ref().map(|_| std::time::Instant::now());
            for src in [ll, kl].into_iter().flatten() {
                if let Some(m) = &src.ff_gate {
                    m.add_forward(&fn_in, total_t, &mut fg);
                }
                if let Some(m) = &src.ff_up {
                    m.add_forward(&fn_in, total_t, &mut fu);
                }
            }
            if let (Some(t0), Some(ref mut p)) = (t_lora_ff, prof.as_deref_mut()) {
                p.fwd_lora_ms += t0.elapsed().as_secs_f64() * 1e3;
            }
        }
        let t_norm4 = prof.as_ref().map(|_| std::time::Instant::now());
        let fm = par_swiglu_fwd(&fg, &fu);
        if let (Some(t0), Some(ref mut p)) = (t_norm4, prof.as_deref_mut()) {
            p.fwd_norm_ms += t0.elapsed().as_secs_f64() * 1e3;
        }
        let t_mm_fd = prof.as_ref().map(|_| std::time::Instant::now());
        let (mut fo, fd_lora_done) = match backend {
            GlimmerBackend::Vulkan(vk) if kl.is_none() && ll.is_some_and(|s| s.ff_down.is_some() && site_registered(vk, s.ff_down.as_ref())) => {
                let s = ll.unwrap();
                let mut outs = vk.proj_and_lora_fwd_multi(
                    &fm,
                    &[(&*layer.ff_down_proj.data, layer.ff_down_proj.out_dim)],
                    &[vk_site(s.ff_down.as_ref())],
                    total_t,
                    cfg.intermediate_size,
                )?;
                (outs.pop().unwrap(), true)
            }
            _ => (layer.ff_down_proj.matmul_t_on(&fm, total_t, backend)?, false),
        };
        if let (Some(t0), Some(ref mut p)) = (t_mm_fd, prof.as_deref_mut()) {
            p.fwd_mm_ms += t0.elapsed().as_secs_f64() * 1e3;
        }
        if !fd_lora_done {
            let t_lora_fd = prof.as_ref().map(|_| std::time::Instant::now());
            for src in [ll, kl].into_iter().flatten() {
                if let Some(m) = &src.ff_down {
                    m.add_forward(&fm, total_t, &mut fo);
                }
            }
            if let (Some(t0), Some(ref mut p)) = (t_lora_fd, prof.as_deref_mut()) {
                p.fwd_lora_ms += t0.elapsed().as_secs_f64() * 1e3;
            }
        }
        let t_norm5 = prof.as_ref().map(|_| std::time::Instant::now());
        let fo_norm = rms_norm_forward(&fo, Some(&layer.post_ffn_norm), cfg.post_norm_eps, total_t, h);
        x = par_add_vec(&ffn_inp, &fo_norm);
        if let (Some(t0), Some(ref mut p)) = (t_norm5, prof.as_deref_mut()) {
            p.fwd_norm_ms += t0.elapsed().as_secs_f64() * 1e3;
        }

        if keep_bwd_cache {
            let need_mlp_in = [ll, kl].into_iter().flatten().any(|s| {
                s.ff_gate.is_some() || s.ff_up.is_some() || s.ff_down.is_some()
            });
            layer_caches.push(DraftLayerCache {
                phys_layer: phys_l,
                inp_sa,
                attn_inp,
                q,
                k,
                qr,
                k_all: k_all_vec,
                v_all: v_all_vec,
                attn_out,
                attn_lse,
                gate,
                gated,
                ao,
                ffn_inp,
                fn_in: if need_mlp_in { fn_in } else { Vec::new() },
                fg,
                fu,
                fm: if need_mlp_in { fm } else { Vec::new() },
                fo,
            });
        }
    }

    let t_norm_out = prof.as_ref().map(|_| std::time::Instant::now());
    let out_normed = rms_norm_forward(&x, Some(&draft.output_norm), cfg.rms_norm_eps, total_t, h);
    if let (Some(t0), Some(ref mut p)) = (t_norm_out, prof.as_deref_mut()) {
        p.fwd_norm_ms += t0.elapsed().as_secs_f64() * 1e3;
    }
    let om = cfg.output_multiplier;
    let cap = cfg.final_logit_softcapping;
    let t_head = prof.as_ref().map(|_| std::time::Instant::now());
    let (capped_logits, vk_head) = match (resident_head, backend) {
        (true, GlimmerBackend::Vulkan(vk)) => {
            let head = vk.head_forward_softcap_argmax(
                &out_normed,
                &draft.lm_head.data,
                total_t,
                cfg.vocab_size,
                h,
                om,
                cap,
            )?;
            (Vec::new(), Some(head))
        }
        _ => {
            let raw_logits = draft.lm_head.matmul_t_on(&out_normed, total_t, backend)?;
            let capped = par_map_vec(&raw_logits, 65_536, |l| {
                let z = l * om;
                if cap > 0.0 {
                    cap * (z / cap).tanh()
                } else {
                    z
                }
            });
            (capped, None)
        }
    };
    if let (Some(t0), Some(ref mut p)) = (t_head, prof.as_deref_mut()) {
        p.fwd_head_ms += t0.elapsed().as_secs_f64() * 1e3;
    }

    Ok(DraftForwardCache {
        prefix_lens,
        block_lens,
        offsets,
        total_t,
        vocab_size: cfg.vocab_size,
        mask_mode,
        pre_out_norm: x,
        capped_logits,
        vk_head,
        layers: layer_caches,
    })
}

/// Exact analytical backward pass from `d_capped_logits` (`[block_len, vocab]`) through
/// `draft.draft_layer_ids` into `GlimmerLoraGrads`.
#[allow(clippy::too_many_arguments)]
pub fn backward_solospec_draft(
    draft: &GlimmerDraftBody,
    cache: &DraftForwardCache,
    d_capped_logits: &[f64],
    active_positions: &[usize],
    lora: &GlimmerLora,
    keep_lora: Option<&GlimmerLora>,
    backend: GlimmerBackend<'_>,
) -> Result<GlimmerLoraGrads> {
    backward_solospec_draft_batch(
        draft,
        cache,
        &[d_capped_logits],
        &[active_positions],
        lora,
        keep_lora,
        backend,
    )
}

/// Cross-prompt batched exact analytical backward pass matching `forward_solospec_draft_batch`.
/// Every dense BF16 backward projection reads base weights ONCE across all prompts in the batch.
#[allow(clippy::too_many_arguments)]
pub fn backward_solospec_draft_batch(
    draft: &GlimmerDraftBody,
    cache: &DraftForwardCache,
    d_capped_logits: &[&[f64]],
    active_positions: &[&[usize]],
    lora: &GlimmerLora,
    keep_lora: Option<&GlimmerLora>,
    backend: GlimmerBackend<'_>,
) -> Result<GlimmerLoraGrads> {
    let cfg = &draft.cfg;
    let n_items = cache.block_lens.len();
    if d_capped_logits.len() != n_items || active_positions.len() != n_items {
        bail!(
            "backward_solospec_draft_batch item count mismatch: cache={n_items}, d_logits={}, active={}",
            d_capped_logits.len(),
            active_positions.len()
        );
    }
    let v = cfg.vocab_size;
    let h = cfg.hidden_size;
    let sum_n_act: usize = active_positions.iter().map(|a| a.len()).sum();
    if sum_n_act == 0 {
        return Ok(GlimmerLoraGrads::zeros_like(lora));
    }

    let om = cfg.output_multiplier;
    let cap = cfg.final_logit_softcapping;
    let mut act_dst_rows = Vec::with_capacity(sum_n_act);
    for (gi, &pos_list) in active_positions.iter().enumerate() {
        let base_t = cache.offsets[gi];
        for &pos in pos_list {
            act_dst_rows.push(base_t + pos);
        }
    }
    let mut d_act_logits = vec![0.0f64; sum_n_act * v];
    {
        let mut pairs = Vec::with_capacity(sum_n_act);
        let mut rem = d_act_logits.as_mut_slice();
        for (gi, &pos_list) in active_positions.iter().enumerate() {
            let base_t = cache.offsets[gi];
            let src_item = d_capped_logits[gi];
            for &pos in pos_list {
                let abs_row = base_t + pos;
                let (dst, tail) = rem.split_at_mut(v);
                rem = tail;
                pairs.push((
                    &src_item[pos * v..(pos + 1) * v],
                    &cache.capped_logits[abs_row * v..(abs_row + 1) * v],
                    dst,
                ));
            }
        }
        let workers = parallel_workers(sum_n_act.saturating_mul(v), pairs.len(), 65_536);
        let run_row = |(src, cap_row, dst): (&[f64], &[f64], &mut [f64])| {
            for j in 0..v {
                let mut g = src[j];
                if g == 0.0 {
                    continue;
                }
                if cap > 0.0 {
                    let s = cap_row[j] / cap;
                    g *= 1.0 - s * s;
                }
                dst[j] = g * om;
            }
        };
        if workers <= 1 {
            for p in pairs {
                run_row(p);
            }
        } else {
            let per = pairs.len().div_ceil(workers);
            std::thread::scope(|sc| {
                for ch in pairs.chunks_mut(per) {
                    sc.spawn(move || {
                        for (src, cap_row, dst) in ch.iter_mut() {
                            for j in 0..v {
                                let mut g = src[j];
                                if g == 0.0 {
                                    continue;
                                }
                                if cap > 0.0 {
                                    let s = cap_row[j] / cap;
                                    g *= 1.0 - s * s;
                                }
                                dst[j] = g * om;
                            }
                        }
                    });
                }
            });
        }
    }
    let mut d_act_h = vec![0.0f64; sum_n_act * h];
    draft.lm_head.matmul_add_dx_on(&d_act_logits, sum_n_act, &mut d_act_h, backend)?;
    backward_solospec_draft_from_dh(draft, cache, &act_dst_rows, &d_act_h, lora, keep_lora, backend)
}

#[allow(clippy::too_many_arguments)]
fn backward_solospec_draft_from_dh(
    draft: &GlimmerDraftBody,
    cache: &DraftForwardCache,
    act_dst_rows: &[usize],
    d_act_h: &[f64],
    lora: &GlimmerLora,
    keep_lora: Option<&GlimmerLora>,
    backend: GlimmerBackend<'_>,
) -> Result<GlimmerLoraGrads> {
    let (grads, _) = backward_solospec_draft_from_dh_with_dx0(
        draft,
        cache,
        act_dst_rows,
        d_act_h,
        lora,
        keep_lora,
        backend,
        false,
    )?;
    Ok(grads)
}

#[allow(clippy::too_many_arguments)]
fn backward_solospec_draft_from_dh_with_dx0(
    draft: &GlimmerDraftBody,
    cache: &DraftForwardCache,
    act_dst_rows: &[usize],
    d_act_h: &[f64],
    lora: &GlimmerLora,
    keep_lora: Option<&GlimmerLora>,
    backend: GlimmerBackend<'_>,
    want_dx0: bool,
) -> Result<(GlimmerLoraGrads, Option<Vec<f64>>)> {
    let mut grads = GlimmerLoraGrads::zeros_like(lora);
    let dx0 = backward_solospec_draft_from_dh_into(
        draft,
        cache,
        act_dst_rows,
        d_act_h,
        lora,
        keep_lora,
        backend,
        &mut grads,
        want_dx0,
    )?;
    Ok((grads, dx0))
}

#[allow(clippy::too_many_arguments)]
fn backward_solospec_draft_from_dh_into_impl(
    draft: &GlimmerDraftBody,
    cache: &DraftForwardCache,
    act_dst_rows: &[usize],
    d_act_h: &[f64],
    lora: &GlimmerLora,
    keep_lora: Option<&GlimmerLora>,
    backend: GlimmerBackend<'_>,
    grads: &mut GlimmerLoraGrads,
    want_dx0: bool,
    mut prof: Option<&mut StepProfile>,
) -> Result<Option<Vec<f64>>> {
    let cfg = &draft.cfg;
    let total_t = cache.total_t;
    let n_items = cache.block_lens.len();
    let h = cfg.hidden_size;
    if act_dst_rows.is_empty() {
        return Ok(want_dx0.then(|| vec![0.0f64; total_t * h]));
    }
    let mut d_h = vec![0.0f64; total_t * h];
    for (ai_idx, &abs_row) in act_dst_rows.iter().enumerate() {
        d_h[abs_row * h..(abs_row + 1) * h].copy_from_slice(&d_act_h[ai_idx * h..(ai_idx + 1) * h]);
    }

    let mut d_x = vec![0.0f64; total_t * h];
    rms_norm_backward(
        &cache.pre_out_norm,
        Some(&draft.output_norm),
        cfg.rms_norm_eps,
        total_t,
        h,
        &d_h,
        &mut d_x,
    );

    let first_idx = if want_dx0 {
        0
    } else {
        match cache.layers.iter().position(|lc| lora.layers[lc.phys_layer].has_any()) {
            Some(i) => i,
            None => return Ok(None),
        }
    };

    let n_heads = cfg.num_attention_heads;
    let n_kv = cfg.num_key_value_heads;
    let hd = cfg.head_dim;
    let qd = cfg.q_dim();
    let kvd = cfg.kv_dim();
    let inter = cfg.intermediate_size;
    let g_size = cfg.kv_group_size();
    let attn_scale = 1.0 / (hd as f64).sqrt();

    let backward_dx_only = |m: &GlimmerLoraMat, x: &[f64], dy: &[f64], dx: &mut [f64]| {
        let mut throwaway = m.zero_grad();
        m.backward(x, dy, total_t, dx, &mut throwaway);
    };

    for idx in (first_idx..draft.layers.len()).rev() {
        let layer = &draft.layers[idx];
        let lc = &cache.layers[idx];
        let phys_l = lc.phys_layer;
        let ll = &lora.layers[phys_l];
        let kl = keep_lora.map(|k| &k.layers[phys_l]);
        let lg = &mut grads.layers[phys_l];

        let t_norm = prof.as_ref().map(|_| std::time::Instant::now());
        let mut d_fo = vec![0.0f64; total_t * h];
        rms_norm_backward(&lc.fo, Some(&layer.post_ffn_norm), cfg.post_norm_eps, total_t, h, &d_x, &mut d_fo);
        let mut d_ffn_inp = d_x.clone();
        if let (Some(t0), Some(ref mut p)) = (t_norm, prof.as_deref_mut()) {
            p.bwd_norm_ms += t0.elapsed().as_secs_f64() * 1e3;
        }

        let t_mm_fd = prof.as_ref().map(|_| std::time::Instant::now());
        let mut d_fm = vec![0.0f64; total_t * inter];
        let fd_lora_done = match backend {
            GlimmerBackend::Vulkan(vk) if kl.is_none() && ll.ff_down.is_some() && site_registered(vk, ll.ff_down.as_ref()) => {
                vk.proj_and_lora_bwd_multi(
                    &lc.fm,
                    &[(&d_fo, &*layer.ff_down_proj.data, layer.ff_down_proj.out_dim)],
                    &[vk_site(ll.ff_down.as_ref())],
                    total_t,
                    inter,
                    &mut d_fm,
                    false,
                )?;
                true
            }
            _ => {
                layer.ff_down_proj.matmul_add_dx_on(&d_fo, total_t, &mut d_fm, backend)?;
                false
            }
        };
        if let (Some(t0), Some(ref mut p)) = (t_mm_fd, prof.as_deref_mut()) {
            p.bwd_mm_ms += t0.elapsed().as_secs_f64() * 1e3;
        }
        if !fd_lora_done {
            let t_lora_fd = prof.as_ref().map(|_| std::time::Instant::now());
            if let (Some(a), Some(g)) = (&ll.ff_down, &mut lg.ff_down) {
                a.backward(&lc.fm, &d_fo, total_t, &mut d_fm, g);
            }
            if let Some(a) = kl.and_then(|k| k.ff_down.as_ref()) {
                backward_dx_only(a, &lc.fm, &d_fo, &mut d_fm);
            }
            if let (Some(t0), Some(ref mut p)) = (t_lora_fd, prof.as_deref_mut()) {
                p.bwd_lora_ms += t0.elapsed().as_secs_f64() * 1e3;
            }
        }

        let t_sw = prof.as_ref().map(|_| std::time::Instant::now());
        let (d_fg, d_fu) = par_swiglu_bwd(&lc.fg, &lc.fu, &d_fm);
        if let (Some(t0), Some(ref mut p)) = (t_sw, prof.as_deref_mut()) {
            p.bwd_norm_ms += t0.elapsed().as_secs_f64() * 1e3;
        }

        let t_mm_ff = prof.as_ref().map(|_| std::time::Instant::now());
        let mut d_fn_in = vec![0.0f64; total_t * h];
        let ff_lora_done = match backend {
            GlimmerBackend::Vulkan(vk) => {
                let use_gpu_lora = kl.is_none()
                    && (ll.ff_gate.is_some() || ll.ff_up.is_some())
                    && site_registered(vk, ll.ff_gate.as_ref())
                    && site_registered(vk, ll.ff_up.as_ref());
                let jobs = [
                    (&d_fg[..], &*layer.ff_gate_proj.data, layer.ff_gate_proj.out_dim),
                    (&d_fu[..], &*layer.ff_up_proj.data, layer.ff_up_proj.out_dim),
                ];
                if use_gpu_lora {
                    vk.proj_and_lora_bwd_multi(
                        &lc.fn_in,
                        &jobs,
                        &[vk_site(ll.ff_gate.as_ref()), vk_site(ll.ff_up.as_ref())],
                        total_t,
                        h,
                        &mut d_fn_in,
                        false,
                    )?;
                } else {
                    vk.matmul_add_dx_multi(&jobs, total_t, h, &mut d_fn_in, false)?;
                }
                use_gpu_lora
            }
            _ => {
                layer.ff_gate_proj.matmul_add_dx_on(&d_fg, total_t, &mut d_fn_in, backend)?;
                layer.ff_up_proj.matmul_add_dx_on(&d_fu, total_t, &mut d_fn_in, backend)?;
                false
            }
        };
        if let (Some(t0), Some(ref mut p)) = (t_mm_ff, prof.as_deref_mut()) {
            p.bwd_mm_ms += t0.elapsed().as_secs_f64() * 1e3;
        }
        if !ff_lora_done {
            let t_lora_ff = prof.as_ref().map(|_| std::time::Instant::now());
            if let (Some(a), Some(g)) = (&ll.ff_gate, &mut lg.ff_gate) {
                a.backward(&lc.fn_in, &d_fg, total_t, &mut d_fn_in, g);
            }
            if let Some(a) = kl.and_then(|k| k.ff_gate.as_ref()) {
                backward_dx_only(a, &lc.fn_in, &d_fg, &mut d_fn_in);
            }
            if let (Some(a), Some(g)) = (&ll.ff_up, &mut lg.ff_up) {
                a.backward(&lc.fn_in, &d_fu, total_t, &mut d_fn_in, g);
            }
            if let Some(a) = kl.and_then(|k| k.ff_up.as_ref()) {
                backward_dx_only(a, &lc.fn_in, &d_fu, &mut d_fn_in);
            }
            if let (Some(t0), Some(ref mut p)) = (t_lora_ff, prof.as_deref_mut()) {
                p.bwd_lora_ms += t0.elapsed().as_secs_f64() * 1e3;
            }
        }
        let t_norm2 = prof.as_ref().map(|_| std::time::Instant::now());
        rms_norm_backward(&lc.ffn_inp, Some(&layer.pre_ffn_norm), cfg.rms_norm_eps, total_t, h, &d_fn_in, &mut d_ffn_inp);

        let mut d_ao = vec![0.0f64; total_t * h];
        rms_norm_backward(&lc.ao, Some(&layer.post_attn_norm), cfg.post_norm_eps, total_t, h, &d_ffn_inp, &mut d_ao);
        let mut d_inp_sa = d_ffn_inp;
        if let (Some(t0), Some(ref mut p)) = (t_norm2, prof.as_deref_mut()) {
            p.bwd_norm_ms += t0.elapsed().as_secs_f64() * 1e3;
        }

        let t_mm_o = prof.as_ref().map(|_| std::time::Instant::now());
        let mut d_gated = vec![0.0f64; total_t * qd];
        let o_lora_done = match backend {
            GlimmerBackend::Vulkan(vk) if kl.is_none() && ll.o.is_some() && site_registered(vk, ll.o.as_ref()) => {
                vk.proj_and_lora_bwd_multi(
                    &lc.gated,
                    &[(&d_ao, &*layer.o_proj.data, layer.o_proj.out_dim)],
                    &[vk_site(ll.o.as_ref())],
                    total_t,
                    qd,
                    &mut d_gated,
                    false,
                )?;
                true
            }
            _ => {
                layer.o_proj.matmul_add_dx_on(&d_ao, total_t, &mut d_gated, backend)?;
                false
            }
        };
        if let (Some(t0), Some(ref mut p)) = (t_mm_o, prof.as_deref_mut()) {
            p.bwd_mm_ms += t0.elapsed().as_secs_f64() * 1e3;
        }
        if !o_lora_done {
            let t_lora_o = prof.as_ref().map(|_| std::time::Instant::now());
            if let (Some(a), Some(g)) = (&ll.o, &mut lg.o) {
                a.backward(&lc.gated, &d_ao, total_t, &mut d_gated, g);
            }
            if let Some(a) = kl.and_then(|k| k.o.as_ref()) {
                backward_dx_only(a, &lc.gated, &d_ao, &mut d_gated);
            }
            if let (Some(t0), Some(ref mut p)) = (t_lora_o, prof.as_deref_mut()) {
                p.bwd_lora_ms += t0.elapsed().as_secs_f64() * 1e3;
            }
        }

        let t_gate = prof.as_ref().map(|_| std::time::Instant::now());
        let (d_attn_out, d_gate_pre) = par_gate_bwd(&lc.gate, &lc.attn_out, &d_gated);
        if let (Some(t0), Some(ref mut p)) = (t_gate, prof.as_deref_mut()) {
            p.bwd_norm_ms += t0.elapsed().as_secs_f64() * 1e3;
        }

        let t_attn = prof.as_ref().map(|_| std::time::Instant::now());

        let window = cfg.is_sliding(phys_l).then_some(cfg.sliding_window);
        let theta = cfg.rope_theta(phys_l);
        let mut d_qr = vec![0.0f64; total_t * qd];
        let mut d_kr = vec![0.0f64; total_t * kvd];
        let mut d_v_blk = vec![0.0f64; total_t * kvd];

        let run_attn_bwd_item = |p_len: usize,
                                 b_len: usize,
                                 qr_s: &[f64],
                                 ka: &[f64],
                                 va: &[f64],
                                 d_ao_s: &[f64],
                                 d_qr_s: &mut [f64],
                                 d_kr_s: &mut [f64],
                                 d_vb_s: &mut [f64]| {
            let total = p_len + b_len;
            let mut scores = vec![0.0f64; total];
            let mut d_probs = vec![0.0f64; total];
            for qh in 0..n_heads {
                let kvh = qh / g_size;
                for bi in 0..b_len {
                    let abs_i = p_len + bi;
                    let j_hi = match cache.mask_mode {
                        BlockMaskMode::Causal => abs_i + 1,
                        BlockMaskMode::BidirectionalBlock => total,
                    };
                    let j_lo = window.map_or(0, |w| (abs_i + 1).saturating_sub(w));
                    for s in &mut scores[j_lo..j_hi] {
                        *s = f64::NEG_INFINITY;
                    }
                    let mut max_s = f64::NEG_INFINITY;
                    let q_off = bi * qd + qh * hd;
                    for j in j_lo..j_hi {
                        if let Some(w) = window {
                            if abs_i.abs_diff(j) >= w {
                                continue;
                            }
                        }
                        let k_off = j * kvd + kvh * hd;
                        let mut dot = 0.0f64;
                        for d in 0..hd {
                            dot += qr_s[q_off + d] * ka[k_off + d];
                        }
                        let sc = dot * attn_scale;
                        scores[j] = sc;
                        if sc > max_s {
                            max_s = sc;
                        }
                    }
                    let mut sum_e = 0.0f64;
                    for j in j_lo..j_hi {
                        if scores[j].is_finite() {
                            let e = (scores[j] - max_s).exp();
                            scores[j] = e;
                            sum_e += e;
                        } else {
                            scores[j] = 0.0;
                        }
                    }
                    let inv_e = 1.0 / sum_e;
                    for j in j_lo..j_hi {
                        scores[j] *= inv_e;
                    }

                    let out_off = bi * qd + qh * hd;
                    let mut dot_dp = 0.0f64;
                    for j in j_lo..j_hi {
                        let p = scores[j];
                        if p == 0.0 {
                            d_probs[j] = 0.0;
                            continue;
                        }
                        let v_off = j * kvd + kvh * hd;
                        let mut dp = 0.0f64;
                        for d in 0..hd {
                            dp += d_ao_s[out_off + d] * va[v_off + d];
                        }
                        if j >= p_len {
                            let jb = j - p_len;
                            let vb_off = jb * kvd + kvh * hd;
                            for d in 0..hd {
                                d_vb_s[vb_off + d] += p * d_ao_s[out_off + d];
                            }
                        }
                        d_probs[j] = dp;
                        dot_dp += p * dp;
                    }
                    for j in j_lo..j_hi {
                        let p = scores[j];
                        if p == 0.0 {
                            continue;
                        }
                        let ds = p * (d_probs[j] - dot_dp) * attn_scale;
                        let k_off = j * kvd + kvh * hd;
                        for d in 0..hd {
                            d_qr_s[q_off + d] += ds * ka[k_off + d];
                        }
                        if j >= p_len {
                            let jb = j - p_len;
                            let kb_off = jb * kvd + kvh * hd;
                            for d in 0..hd {
                                d_kr_s[kb_off + d] += ds * qr_s[q_off + d];
                            }
                        }
                    }
                }
            }
            if let Some(th) = theta {
                apply_rotate_half_rope_with_offset(d_qr_s, b_len, p_len, n_heads, hd, th, true);
                apply_rotate_half_rope_with_offset(d_kr_s, b_len, p_len, n_kv, hd, th, true);
            }
        };

        let (d_qr, d_kr, d_v_blk) = match backend {
            GlimmerBackend::Vulkan(vk) if hd <= 512 && !lc.attn_lse.is_empty() => {
                let vk_items: Vec<crate::glimmer::vk_mm::VkAttnItem<'_>> = (0..n_items)
                    .map(|gi| crate::glimmer::vk_mm::VkAttnItem {
                        prefix_len: cache.prefix_lens[gi],
                        block_len: cache.block_lens[gi],
                        k_all: lc.k_all[gi].as_slice(),
                        v_all: lc.v_all[gi].as_slice(),
                    })
                    .collect();
                let (mut dqr, mut dkr, dvb) = vk.attn_bwd(
                    &lc.qr,
                    &lc.attn_out,
                    &d_attn_out,
                    &lc.attn_lse,
                    &vk_items,
                    n_heads,
                    n_kv,
                    hd,
                    matches!(cache.mask_mode, BlockMaskMode::BidirectionalBlock),
                    window,
                    attn_scale,
                )?;
                if let Some(th) = theta {
                    let dqr_ptr = dqr.as_mut_ptr() as usize;
                    let dkr_ptr = dkr.as_mut_ptr() as usize;
                    par_for(n_items, |gi| {
                        let b_len = cache.block_lens[gi];
                        let off = cache.offsets[gi];
                        let dqr_s = unsafe {
                            std::slice::from_raw_parts_mut((dqr_ptr as *mut f64).add(off * qd), b_len * qd)
                        };
                        let dkr_s = unsafe {
                            std::slice::from_raw_parts_mut((dkr_ptr as *mut f64).add(off * kvd), b_len * kvd)
                        };
                        apply_rotate_half_rope_with_offset(dqr_s, b_len, cache.prefix_lens[gi], n_heads, hd, th, true);
                        apply_rotate_half_rope_with_offset(dkr_s, b_len, cache.prefix_lens[gi], n_kv, hd, th, true);
                    });
                }
                (dqr, dkr, dvb)
            }
            _ => {
                if n_items <= 1 {
                    run_attn_bwd_item(
                        cache.prefix_lens[0],
                        cache.block_lens[0],
                        &lc.qr,
                        &lc.k_all[0],
                        &lc.v_all[0],
                        &d_attn_out,
                        &mut d_qr,
                        &mut d_kr,
                        &mut d_v_blk,
                    );
                } else {
                    let dqr_ptr = d_qr.as_mut_ptr() as usize;
                    let dkr_ptr = d_kr.as_mut_ptr() as usize;
                    let dvb_ptr = d_v_blk.as_mut_ptr() as usize;
                    par_for(n_items, |gi| {
                        let b_len = cache.block_lens[gi];
                        let off = cache.offsets[gi];
                        let dqr_s = unsafe {
                            std::slice::from_raw_parts_mut((dqr_ptr as *mut f64).add(off * qd), b_len * qd)
                        };
                        let dkr_s = unsafe {
                            std::slice::from_raw_parts_mut((dkr_ptr as *mut f64).add(off * kvd), b_len * kvd)
                        };
                        let dvb_s = unsafe {
                            std::slice::from_raw_parts_mut((dvb_ptr as *mut f64).add(off * kvd), b_len * kvd)
                        };
                        run_attn_bwd_item(
                            cache.prefix_lens[gi],
                            b_len,
                            &lc.qr[off * qd..(off + b_len) * qd],
                            lc.k_all[gi].as_slice(),
                            lc.v_all[gi].as_slice(),
                            &d_attn_out[off * qd..(off + b_len) * qd],
                            dqr_s,
                            dkr_s,
                            dvb_s,
                        );
                    });
                }
                (d_qr, d_kr, d_v_blk)
            }
        };

        let (mut d_qn, d_kn) = (d_qr, d_kr);
        for s in &mut d_qn {
            *s *= cfg.qk_scale_factor;
        }
        let mut d_q = vec![0.0f64; total_t * qd];
        let mut d_k = vec![0.0f64; total_t * kvd];
        rms_norm_backward(&lc.q, None, cfg.rms_norm_eps, total_t * n_heads, hd, &d_qn, &mut d_q);
        rms_norm_backward(&lc.k, None, cfg.rms_norm_eps, total_t * n_kv, hd, &d_kn, &mut d_k);
        if let (Some(t0), Some(ref mut p)) = (t_attn, prof.as_deref_mut()) {
            p.bwd_attn_ms += t0.elapsed().as_secs_f64() * 1e3;
        }

        let t_mm_qkv = prof.as_ref().map(|_| std::time::Instant::now());
        let mut d_attn_inp = vec![0.0f64; total_t * h];
        let qkv_lora_done = match backend {
            GlimmerBackend::Vulkan(vk) => {
                let use_gpu_lora = kl.is_none()
                    && (ll.q.is_some() || ll.k.is_some() || ll.v.is_some() || ll.gate.is_some())
                    && site_registered(vk, ll.q.as_ref())
                    && site_registered(vk, ll.k.as_ref())
                    && site_registered(vk, ll.v.as_ref())
                    && site_registered(vk, ll.gate.as_ref());
                let jobs = [
                    (&d_q[..], &*layer.q_proj.data, layer.q_proj.out_dim),
                    (&d_k[..], &*layer.k_proj.data, layer.k_proj.out_dim),
                    (&d_v_blk[..], &*layer.v_proj.data, layer.v_proj.out_dim),
                    (&d_gate_pre[..], &*layer.gate_proj.data, layer.gate_proj.out_dim),
                ];
                if use_gpu_lora {
                    vk.proj_and_lora_bwd_multi(
                        &lc.attn_inp,
                        &jobs,
                        &[
                            vk_site(ll.q.as_ref()),
                            vk_site(ll.k.as_ref()),
                            vk_site(ll.v.as_ref()),
                            vk_site(ll.gate.as_ref()),
                        ],
                        total_t,
                        h,
                        &mut d_attn_inp,
                        false,
                    )?;
                } else {
                    vk.matmul_add_dx_multi(&jobs, total_t, h, &mut d_attn_inp, false)?;
                }
                use_gpu_lora
            }
            _ => {
                layer.q_proj.matmul_add_dx_on(&d_q, total_t, &mut d_attn_inp, backend)?;
                layer.k_proj.matmul_add_dx_on(&d_k, total_t, &mut d_attn_inp, backend)?;
                layer.v_proj.matmul_add_dx_on(&d_v_blk, total_t, &mut d_attn_inp, backend)?;
                layer.gate_proj.matmul_add_dx_on(&d_gate_pre, total_t, &mut d_attn_inp, backend)?;
                false
            }
        };
        if let (Some(t0), Some(ref mut p)) = (t_mm_qkv, prof.as_deref_mut()) {
            p.bwd_mm_ms += t0.elapsed().as_secs_f64() * 1e3;
        }
        if !qkv_lora_done {
            let t_lora_qkv = prof.as_ref().map(|_| std::time::Instant::now());
            if let (Some(a), Some(g)) = (&ll.q, &mut lg.q) {
                a.backward(&lc.attn_inp, &d_q, total_t, &mut d_attn_inp, g);
            }
            if let Some(a) = kl.and_then(|k| k.q.as_ref()) {
                backward_dx_only(a, &lc.attn_inp, &d_q, &mut d_attn_inp);
            }
            if let (Some(a), Some(g)) = (&ll.k, &mut lg.k) {
                a.backward(&lc.attn_inp, &d_k, total_t, &mut d_attn_inp, g);
            }
            if let Some(a) = kl.and_then(|k| k.k.as_ref()) {
                backward_dx_only(a, &lc.attn_inp, &d_k, &mut d_attn_inp);
            }
            if let (Some(a), Some(g)) = (&ll.v, &mut lg.v) {
                a.backward(&lc.attn_inp, &d_v_blk, total_t, &mut d_attn_inp, g);
            }
            if let Some(a) = kl.and_then(|k| k.v.as_ref()) {
                backward_dx_only(a, &lc.attn_inp, &d_v_blk, &mut d_attn_inp);
            }
            if let (Some(a), Some(g)) = (&ll.gate, &mut lg.gate) {
                a.backward(&lc.attn_inp, &d_gate_pre, total_t, &mut d_attn_inp, g);
            }
            if let Some(a) = kl.and_then(|k| k.gate.as_ref()) {
                backward_dx_only(a, &lc.attn_inp, &d_gate_pre, &mut d_attn_inp);
            }
            if let (Some(t0), Some(ref mut p)) = (t_lora_qkv, prof.as_deref_mut()) {
                p.bwd_lora_ms += t0.elapsed().as_secs_f64() * 1e3;
            }
        }

        let t_norm3 = prof.as_ref().map(|_| std::time::Instant::now());
        rms_norm_backward(
            &lc.inp_sa,
            Some(&layer.input_norm),
            cfg.rms_norm_eps,
            total_t,
            h,
            &d_attn_inp,
            &mut d_inp_sa,
        );
        if let (Some(t0), Some(ref mut p)) = (t_norm3, prof.as_deref_mut()) {
            p.bwd_norm_ms += t0.elapsed().as_secs_f64() * 1e3;
        }
        d_x = d_inp_sa;
    }

    Ok(want_dx0.then_some(d_x))
}

#[allow(clippy::too_many_arguments)]
fn backward_solospec_draft_from_dh_into(
    draft: &GlimmerDraftBody,
    cache: &DraftForwardCache,
    act_dst_rows: &[usize],
    d_act_h: &[f64],
    lora: &GlimmerLora,
    keep_lora: Option<&GlimmerLora>,
    backend: GlimmerBackend<'_>,
    grads: &mut GlimmerLoraGrads,
    want_dx0: bool,
) -> Result<Option<Vec<f64>>> {
    backward_solospec_draft_from_dh_into_impl(
        draft,
        cache,
        act_dst_rows,
        d_act_h,
        lora,
        keep_lora,
        backend,
        grads,
        want_dx0,
        None,
    )
}

// ---------------------------------------------------------------------------
// Streamed Teacher-Trajectory Cache (`glimmer-solospec-cache`)
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TeacherCacheRowMeta {
    pub row_index: usize,
    pub ids: Vec<u32>,
    /// Index of the first supervised predicting position (`ids[0..=p0]` is the prompt).
    pub p0: usize,
    /// Number of teacher logit positions cached (`p0 .. p0 + n_pos`).
    pub n_pos: usize,
    /// First sequence position stored in `r.{i}.htap.{l}` (defaults to 0 for legacy caches).
    #[serde(default)]
    pub tap_start: usize,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TeacherCacheMeta {
    pub draft_layer_ids: Vec<usize>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tap_layer_ids: Vec<usize>,
    #[serde(default)]
    pub hidden_size: usize,
    pub top_k: usize,
    pub kv_dim: usize,
    pub rows: Vec<TeacherCacheRowMeta>,
}

struct LoadedShard {
    shard_idx: usize,
    mmap: Mmap,
    tensor_bytes: HashMap<String, (StDtype, Vec<usize>, usize, usize)>,
}

impl LoadedShard {
    fn open(shard_idx: usize, dir: &Path) -> Result<Self> {
        let st_path = dir.join("solospec_cache.safetensors");
        let f = File::open(&st_path).with_context(|| format!("open {}", st_path.display()))?;
        let mmap = unsafe { Mmap::map(&f) }?;
        let st = SafeTensors::deserialize(&mmap)?;
        let base_ptr = mmap.as_ptr() as usize;
        let mut tensor_bytes = HashMap::new();
        for (name, tv) in st.tensors() {
            let ptr = tv.data().as_ptr() as usize;
            let off = ptr - base_ptr;
            let len = tv.data().len();
            tensor_bytes.insert(name.to_string(), (tv.dtype(), tv.shape().to_vec(), off, len));
        }
        Ok(Self {
            shard_idx,
            mmap,
            tensor_bytes,
        })
    }

    fn tensor_slice(&self, name: &str) -> Result<(StDtype, &[usize], &[u8])> {
        let (dt, shape, off, len) = self
            .tensor_bytes
            .get(name)
            .with_context(|| format!("missing tensor {name} in solospec teacher cache"))?;
        Ok((*dt, shape.as_slice(), &self.mmap[*off..*off + *len]))
    }
}

fn is_teacher_cache_shard_dir(dir: &Path) -> bool {
    dir.is_dir()
        && dir.join("meta.json").is_file()
        && dir.join("solospec_cache.safetensors").is_file()
}

fn resolve_teacher_cache_shards(spec: &Path) -> Result<Vec<PathBuf>> {
    let raw = spec.to_string_lossy();
    let entries: Vec<PathBuf> = if raw.contains(',') {
        raw.split(',')
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(PathBuf::from)
            .collect()
    } else {
        vec![spec.to_path_buf()]
    };
    if entries.is_empty() {
        bail!("empty teacher cache specification");
    }
    let mut shards = Vec::new();
    for entry in entries {
        if is_teacher_cache_shard_dir(&entry) {
            shards.push(entry);
            continue;
        }
        if !entry.is_dir() {
            bail!("teacher cache path {} is not a directory", entry.display());
        }
        let mut subdirs = Vec::new();
        for dent in std::fs::read_dir(&entry)
            .with_context(|| format!("read teacher cache parent dir {}", entry.display()))?
        {
            let p = dent?.path();
            if is_teacher_cache_shard_dir(&p) {
                subdirs.push(p);
            }
        }
        subdirs.sort();
        if subdirs.is_empty() {
            bail!(
                "teacher cache dir {} contains neither solospec_cache.safetensors nor shard subdirectories",
                entry.display()
            );
        }
        shards.extend(subdirs);
    }
    Ok(shards)
}

/// Loaded single- or multi-shard teacher cache backed by `memmap2`.
/// Keeps at most one shard's `Mmap` mapped at a time so multi-thousand-row
/// sharded caches stay strictly bounded in memory.
pub struct GlimmerTeacherCache {
    pub meta: TeacherCacheMeta,
    shards: Vec<PathBuf>,
    /// Maps global `row_index` -> `(shard_idx, local_row_index)`.
    row_sources: Vec<(usize, usize)>,
    active: Mutex<Option<LoadedShard>>,
}

impl GlimmerTeacherCache {
    /// Open a single shard directory, a parent directory containing shard subdirectories,
    /// or a comma-separated list of shard directories.
    pub fn open(spec: &Path) -> Result<Self> {
        let shards = resolve_teacher_cache_shards(spec)?;
        let mut merged_meta: Option<TeacherCacheMeta> = None;
        let mut row_sources = Vec::new();
        for (shard_idx, dir) in shards.iter().enumerate() {
            let meta_path = dir.join("meta.json");
            let meta_txt = std::fs::read_to_string(&meta_path)
                .with_context(|| format!("read {}", meta_path.display()))?;
            let smeta: TeacherCacheMeta = serde_json::from_str(&meta_txt)
                .with_context(|| format!("parse {}", meta_path.display()))?;
            match merged_meta.as_mut() {
                None => {
                    let mut m = TeacherCacheMeta {
                        draft_layer_ids: smeta.draft_layer_ids,
                        tap_layer_ids: smeta.tap_layer_ids,
                        hidden_size: smeta.hidden_size,
                        top_k: smeta.top_k,
                        kv_dim: smeta.kv_dim,
                        rows: Vec::new(),
                    };
                    for mut row in smeta.rows {
                        let local_ri = row.row_index;
                        row.row_index = row_sources.len();
                        row_sources.push((shard_idx, local_ri));
                        m.rows.push(row);
                    }
                    merged_meta = Some(m);
                }
                Some(m) => {
                    if smeta.draft_layer_ids != m.draft_layer_ids
                        || smeta.tap_layer_ids != m.tap_layer_ids
                        || smeta.hidden_size != m.hidden_size
                        || smeta.top_k != m.top_k
                        || smeta.kv_dim != m.kv_dim
                    {
                        bail!(
                            "teacher cache shard {} schema mismatch vs first shard {}",
                            dir.display(),
                            shards[0].display()
                        );
                    }
                    for mut row in smeta.rows {
                        let local_ri = row.row_index;
                        row.row_index = row_sources.len();
                        row_sources.push((shard_idx, local_ri));
                        m.rows.push(row);
                    }
                }
            }
        }
        let meta = merged_meta.context("no teacher cache shards resolved")?;
        let first_shard = LoadedShard::open(0, &shards[0])?;
        Ok(Self {
            meta,
            shards,
            row_sources,
            active: Mutex::new(Some(first_shard)),
        })
    }

    pub fn shard_count(&self) -> usize {
        self.shards.len()
    }

    pub fn shard_for_row(&self, row_idx: usize) -> usize {
        self.row_sources.get(row_idx).map(|&(si, _)| si).unwrap_or(0)
    }

    fn with_row_shard<T>(
        &self,
        row_idx: usize,
        f: impl FnOnce(&LoadedShard, usize) -> Result<T>,
    ) -> Result<T> {
        let &(shard_idx, local_ri) = self
            .row_sources
            .get(row_idx)
            .with_context(|| format!("teacher cache row_index {row_idx} out of range"))?;
        let mut guard = self
            .active
            .lock()
            .map_err(|_| anyhow::anyhow!("teacher cache shard mutex poisoned"))?;
        let need_open = guard.as_ref().map_or(true, |s| s.shard_idx != shard_idx);
        if need_open {
            // Drop previous shard mmap before mapping the next shard.
            *guard = None;
            *guard = Some(LoadedShard::open(shard_idx, &self.shards[shard_idx])?);
        }
        f(guard.as_ref().unwrap(), local_ri)
    }

    pub fn load_row_kv_prefix(&self, row_idx: usize, prefix_len: usize) -> Result<Vec<Option<GlimmerPrefixLayerKv>>> {
        let max_layer = self.meta.draft_layer_ids.iter().copied().max().unwrap_or(0);
        let kvd = self.meta.kv_dim;
        let need_elems = prefix_len * kvd;
        let draft_ids = &self.meta.draft_layer_ids;
        self.with_row_shard(row_idx, |shard, local_ri| {
            let mut out: Vec<Option<GlimmerPrefixLayerKv>> = vec![None; max_layer + 1];
            for &l in draft_ids {
                let (_, _, kb) = shard.tensor_slice(&format!("r.{local_ri}.k.{l}"))?;
                let (_, _, vb) = shard.tensor_slice(&format!("r.{local_ri}.v.{l}"))?;
                if kb.len() < need_elems * 2 || vb.len() < need_elems * 2 {
                    bail!("row {row_idx} layer {l}: cached KV smaller than prefix_len={prefix_len}");
                }
                let k: Vec<f64> = kb[..need_elems * 2]
                    .chunks_exact(2)
                    .map(|c| bf16::from_bits(u16::from_le_bytes([c[0], c[1]])).to_f32() as f64)
                    .collect();
                let v: Vec<f64> = vb[..need_elems * 2]
                    .chunks_exact(2)
                    .map(|c| bf16::from_bits(u16::from_le_bytes([c[0], c[1]])).to_f32() as f64)
                    .collect();
                out[l] = Some(GlimmerPrefixLayerKv { k, v });
            }
            Ok(out)
        })
    }

    pub fn load_row_topk(&self, row_idx: usize) -> Result<(Vec<u32>, Vec<f32>)> {
        self.with_row_shard(row_idx, |shard, local_ri| {
            let (_, _, ib) = shard.tensor_slice(&format!("r.{local_ri}.topk_ids"))?;
            let (_, _, pb) = shard.tensor_slice(&format!("r.{local_ri}.topk_probs"))?;
            let ids: Vec<u32> = ib
                .chunks_exact(4)
                .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect();
            let probs: Vec<f32> = pb
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect();
            Ok((ids, probs))
        })
    }

    /// Load the concatenated `[tap_layer_ids.len() * hidden_size]` BF16 verifier hidden states
    /// at sequence position `pos` as `f64`.
    pub fn load_row_htap_vec(&self, row_idx: usize, pos: usize) -> Result<Vec<f64>> {
        if self.meta.tap_layer_ids.is_empty() || self.meta.hidden_size == 0 {
            bail!("teacher cache does not contain tapped hidden states (`--tap-layers`)");
        }
        let h = self.meta.hidden_size;
        let row_bytes = h * 2;
        let tap_start = self
            .meta
            .rows
            .get(row_idx)
            .map(|r| r.tap_start)
            .unwrap_or(0);
        let rel = pos.checked_sub(tap_start).with_context(|| {
            format!("row {row_idx}: requested htap pos={pos} < tap_start={tap_start}")
        })?;
        let byte_off = rel * row_bytes;
        let tap_ids = &self.meta.tap_layer_ids;
        self.with_row_shard(row_idx, |shard, local_ri| {
            let mut out = Vec::with_capacity(tap_ids.len() * h);
            for &l in tap_ids {
                let (_, shape, bytes) = shard.tensor_slice(&format!("r.{local_ri}.htap.{l}"))?;
                if shape.len() != 2 || shape[1] != h || byte_off + row_bytes > bytes.len() {
                    bail!("row {row_idx} tap layer {l}: invalid htap shape {shape:?} for pos={pos}");
                }
                for c in bytes[byte_off..byte_off + row_bytes].chunks_exact(2) {
                    out.push(bf16::from_bits(u16::from_le_bytes([c[0], c[1]])).to_f32() as f64);
                }
            }
            Ok(out)
        })
    }
}

/// Stream the 52-layer model one layer at a time to build a compact SoloSpec teacher cache
/// (`k, v` BF16 for `draft_layer_ids`, optional `htap` BF16 hidden states for `tap_layer_ids`,
/// and top-K teacher probabilities at supervised positions).
#[allow(clippy::too_many_arguments)]
pub fn build_solospec_teacher_cache(
    model_dir: &Path,
    cfg: &GlimmerConfig,
    rows: &[GlimmerSitRow],
    draft_layer_ids: &[usize],
    top_k: usize,
    max_turn_tokens: Option<usize>,
    keep_lora: Option<&GlimmerLora>,
    out_dir: &Path,
    backend: GlimmerBackend<'_>,
) -> Result<TeacherCacheMeta> {
    build_solospec_teacher_cache_with_taps(
        model_dir,
        cfg,
        rows,
        draft_layer_ids,
        &[],
        top_k,
        max_turn_tokens,
        keep_lora,
        out_dir,
        backend,
    )
}

/// Stream the model one layer at a time to build a SoloSpec teacher cache that also captures
/// verifier residual hidden states at `tap_layer_ids` (for House Tail Hidden-Fusion SoloSpec).
#[allow(clippy::too_many_arguments)]
pub fn build_solospec_teacher_cache_with_taps(
    model_dir: &Path,
    cfg: &GlimmerConfig,
    rows: &[GlimmerSitRow],
    draft_layer_ids: &[usize],
    tap_layer_ids: &[usize],
    top_k: usize,
    max_turn_tokens: Option<usize>,
    keep_lora: Option<&GlimmerLora>,
    out_dir: &Path,
    backend: GlimmerBackend<'_>,
) -> Result<TeacherCacheMeta> {
    cfg.validate()?;
    validate_draft_layer_ids(draft_layer_ids, cfg.num_hidden_layers)?;
    validate_draft_layer_ids(tap_layer_ids, cfg.num_hidden_layers)?;
    if rows.is_empty() {
        bail!("cannot build solospec teacher cache from empty rows");
    }
    if top_k == 0 {
        bail!("top_k must be >= 1");
    }
    let active_ids = if draft_layer_ids.is_empty() {
        (0..cfg.num_hidden_layers).collect::<Vec<_>>()
    } else {
        draft_layer_ids.to_vec()
    };
    let mut is_draft_layer = vec![false; cfg.num_hidden_layers];
    for &l in &active_ids {
        is_draft_layer[l] = true;
    }
    let mut is_tap_layer = vec![false; cfg.num_hidden_layers];
    for &l in tap_layer_ids {
        is_tap_layer[l] = true;
    }

    // Compute supervised spans [p0 .. end_pos) per row.
    let mut p0s = Vec::with_capacity(rows.len());
    let mut n_poss = Vec::with_capacity(rows.len());
    for (ri, r) in rows.iter().enumerate() {
        if r.ids.len() < 2 || r.loss_mask.len() != r.ids.len() {
            bail!("row {ri}: invalid ids/loss_mask lengths");
        }
        let p0 = r
            .loss_mask
            .iter()
            .position(|&b| b)
            .with_context(|| format!("row {ri} has zero supervised tokens"))?;
        let avail = r.ids.len() - 1 - p0;
        let n_pos = max_turn_tokens.map_or(avail, |lim| avail.min(lim.max(1)));
        p0s.push(p0);
        n_poss.push(n_pos);
    }

    let mut st = ShardedSafetensors::open_dir(model_dir)?;
    let v = cfg.vocab_size;
    let h = cfg.hidden_size;
    let kvd = cfg.kv_dim();
    let qd = cfg.q_dim();
    let n_heads = cfg.num_attention_heads;
    let n_kv = cfg.num_key_value_heads;
    let hd = cfg.head_dim;
    let g_size = cfg.kv_group_size();
    let attn_scale = 1.0 / (hd as f64).sqrt();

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

    let mut raw_tensors: Vec<(String, StDtype, Vec<usize>, Vec<u8>)> = Vec::new();
    const MAX_CHUNK_ROWS: usize = 64;
    const MAX_CHUNK_TOKENS: usize = 16_384;

    for l in 0..cfg.num_hidden_layers {
        let t0 = std::time::Instant::now();
        let layer = load_single_layer(&mut st, cfg, l)?;
        let kl = keep_lora.map(|a| &a.layers[l]);
        let capture = is_draft_layer[l];
        let theta = cfg.rope_theta(l);
        let window = cfg.is_sliding(l).then_some(cfg.sliding_window);

        let mut start = 0usize;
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
            let total_t: usize = lens.iter().sum();
            let mut inp_sa = Vec::with_capacity(total_t * h);
            for s in &states[start..end] {
                inp_sa.extend_from_slice(s);
            }
            let attn_inp = rms_norm_forward(&inp_sa, Some(&layer.input_norm), cfg.rms_norm_eps, total_t, h);
            let mut q = layer.q_proj.matmul_t_on(&attn_inp, total_t, backend)?;
            let mut k = layer.k_proj.matmul_t_on(&attn_inp, total_t, backend)?;
            let mut v_all = layer.v_proj.matmul_t_on(&attn_inp, total_t, backend)?;
            let mut gate_pre = layer.gate_proj.matmul_t_on(&attn_inp, total_t, backend)?;
            if let Some(src) = kl {
                if let Some(m) = &src.q {
                    m.add_forward(&attn_inp, total_t, &mut q);
                }
                if let Some(m) = &src.k {
                    m.add_forward(&attn_inp, total_t, &mut k);
                }
                if let Some(m) = &src.v {
                    m.add_forward(&attn_inp, total_t, &mut v_all);
                }
                if let Some(m) = &src.gate {
                    m.add_forward(&attn_inp, total_t, &mut gate_pre);
                }
            }
            let mut qr = rms_norm_forward(&q, None, cfg.rms_norm_eps, total_t * n_heads, hd);
            for s in &mut qr {
                *s *= cfg.qk_scale_factor;
            }
            let mut kr = rms_norm_forward(&k, None, cfg.rms_norm_eps, total_t * n_kv, hd);

            let mut attn_out = vec![0.0f64; total_t * qd];
            let mut seq_slices: Vec<(usize, usize, &mut [f64], &mut [f64], &mut [f64], &[f64])> =
                Vec::with_capacity(end - start);
            {
                let mut qr_rem = qr.as_mut_slice();
                let mut kr_rem = kr.as_mut_slice();
                let mut v_rem = v_all.as_slice();
                let mut o_rem = attn_out.as_mut_slice();
                for (local_i, &t) in lens.iter().enumerate() {
                    let (q_s, q_r) = qr_rem.split_at_mut(t * qd);
                    let (k_s, k_r) = kr_rem.split_at_mut(t * kvd);
                    let (v_s, v_r) = v_rem.split_at(t * kvd);
                    let (o_s, o_r) = o_rem.split_at_mut(t * qd);
                    seq_slices.push((start + local_i, t, q_s, k_s, o_s, v_s));
                    qr_rem = q_r;
                    kr_rem = k_r;
                    v_rem = v_r;
                    o_rem = o_r;
                }
            }
            let n_workers = std::thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(1)
                .min(seq_slices.len())
                .max(1);
            let work = |batch: &mut [(usize, usize, &mut [f64], &mut [f64], &mut [f64], &[f64])]| {
                let mut probs = Vec::new();
                for (_ri, t_ref, q_s, k_s, out_s, v_s) in batch.iter_mut() {
                    let t = *t_ref;
                    if let Some(th) = theta {
                        apply_rotate_half_rope_with_offset(q_s, t, 0, n_heads, hd, th, false);
                        apply_rotate_half_rope_with_offset(k_s, t, 0, n_kv, hd, th, false);
                    }
                    for qh in 0..n_heads {
                        let kvh = qh / g_size;
                        for i in 0..t {
                            let s_start = window.map(|w| i.saturating_sub(w - 1)).unwrap_or(0);
                            let len = i - s_start + 1;
                            probs.clear();
                            probs.resize(len, 0.0f64);
                            let mut max_s = f64::NEG_INFINITY;
                            let q_off = i * qd + qh * hd;
                            for (idx, j) in (s_start..=i).enumerate() {
                                let k_off = j * kvd + kvh * hd;
                                let mut dot = 0.0f64;
                                for d in 0..hd {
                                    dot += q_s[q_off + d] * k_s[k_off + d];
                                }
                                let sc = dot * attn_scale;
                                probs[idx] = sc;
                                if sc > max_s {
                                    max_s = sc;
                                }
                            }
                            let mut sum_e = 0.0f64;
                            for p in &mut probs {
                                *p = (*p - max_s).exp();
                                sum_e += *p;
                            }
                            let inv_e = 1.0 / sum_e;
                            let out_off = i * qd + qh * hd;
                            for (idx, j) in (s_start..=i).enumerate() {
                                let w = probs[idx] * inv_e;
                                let v_off = j * kvd + kvh * hd;
                                for d in 0..hd {
                                    out_s[out_off + d] += w * v_s[v_off + d];
                                }
                            }
                        }
                    }
                }
            };
            if n_workers <= 1 {
                work(&mut seq_slices);
            } else {
                let per = seq_slices.len().div_ceil(n_workers);
                std::thread::scope(|sc| {
                    for ch in seq_slices.chunks_mut(per) {
                        sc.spawn(|| work(ch));
                    }
                });
            }

            if capture {
                let mut off = 0usize;
                for (local_i, &t) in lens.iter().enumerate() {
                    let ri = start + local_i;
                    let max_p = p0s[ri] + n_poss[ri];
                    let cap_len = max_p.min(t);
                    let k_slice = &kr[off * kvd..(off + cap_len) * kvd];
                    let v_slice = &v_all[off * kvd..(off + cap_len) * kvd];
                    let mut kb = Vec::with_capacity(k_slice.len() * 2);
                    for &val in k_slice {
                        kb.extend_from_slice(&bf16::from_f32(val as f32).to_bits().to_le_bytes());
                    }
                    let mut vb = Vec::with_capacity(v_slice.len() * 2);
                    for &val in v_slice {
                        vb.extend_from_slice(&bf16::from_f32(val as f32).to_bits().to_le_bytes());
                    }
                    raw_tensors.push((format!("r.{ri}.k.{l}"), StDtype::BF16, vec![cap_len, kvd], kb));
                    raw_tensors.push((format!("r.{ri}.v.{l}"), StDtype::BF16, vec![cap_len, kvd], vb));
                    off += t;
                }
            }

            let (_, gated) = par_gate_gated_fwd(&attn_out, &gate_pre);
            let mut ao = layer.o_proj.matmul_t_on(&gated, total_t, backend)?;
            if let Some(m) = kl.and_then(|s| s.o.as_ref()) {
                m.add_forward(&gated, total_t, &mut ao);
            }
            let ao_norm = rms_norm_forward(&ao, Some(&layer.post_attn_norm), cfg.post_norm_eps, total_t, h);
            let ffn_inp = par_add_vec(&inp_sa, &ao_norm);
            let fn_in = rms_norm_forward(&ffn_inp, Some(&layer.pre_ffn_norm), cfg.rms_norm_eps, total_t, h);
            let fg = layer.ff_gate_proj.matmul_t_on(&fn_in, total_t, backend)?;
            let fu = layer.ff_up_proj.matmul_t_on(&fn_in, total_t, backend)?;
            let fm = par_swiglu_fwd(&fg, &fu);
            let fo = layer.ff_down_proj.matmul_t_on(&fm, total_t, backend)?;
            let fo_norm = rms_norm_forward(&fo, Some(&layer.post_ffn_norm), cfg.post_norm_eps, total_t, h);

            let capture_tap = is_tap_layer[l];
            let mut off = 0usize;
            for (local_i, &t) in lens.iter().enumerate() {
                let dst = &mut states[start + local_i];
                for idx in 0..t * h {
                    dst[idx] = ffn_inp[off * h + idx] + fo_norm[off * h + idx];
                }
                if capture_tap {
                    let ri = start + local_i;
                    let cap_len = (p0s[ri] + n_poss[ri]).min(t);
                    let t_start = p0s[ri].saturating_sub(1).min(cap_len);
                    let n_rows = cap_len.saturating_sub(t_start);
                    let mut hb = Vec::with_capacity(n_rows * h * 2);
                    for &val in &dst[t_start * h..cap_len * h] {
                        hb.extend_from_slice(&bf16::from_f32(val as f32).to_bits().to_le_bytes());
                    }
                    raw_tensors.push((format!("r.{ri}.htap.{l}"), StDtype::BF16, vec![n_rows, h], hb));
                }
                off += t;
            }
            start = end;
        }
        backend.clear_weight_cache();
        eprintln!(
            "glimmer-solospec-cache layer={l}/{} done in {:.2}s",
            cfg.num_hidden_layers - 1,
            t0.elapsed().as_secs_f64()
        );
    }

    // Score output_norm + lm_head over supervised windows [p0 .. p0 + n_pos).
    let output_norm = st.read_f32_with_shift("model.language_model.norm.weight", &[h], true)?;
    let lm_head = Bf16Mat::from_bf16(v, h, st.read_bf16("lm_head.weight", &[v, h])?);
    let k_keep = top_k.min(v);
    let om = cfg.output_multiplier;
    let cap = cfg.final_logit_softcapping;

    let mut row_metas = Vec::with_capacity(rows.len());
    const MAX_LOGIT_TOKENS: usize = 256;
    let mut ri = 0usize;
    while ri < rows.len() {
        let mut r_end = ri;
        let mut batch_in = Vec::new();
        let mut batch_counts = Vec::new();
        while r_end < rows.len() && (batch_counts.is_empty() || batch_in.len() / h + n_poss[r_end] <= MAX_LOGIT_TOKENS) {
            let p0 = p0s[r_end];
            let n_pos = n_poss[r_end];
            let normed = rms_norm_forward(
                &states[r_end][p0 * h..(p0 + n_pos) * h],
                Some(&output_norm),
                cfg.rms_norm_eps,
                n_pos,
                h,
            );
            batch_in.extend_from_slice(&normed);
            batch_counts.push((r_end, n_pos));
            r_end += 1;
        }
        let n_tot = batch_in.len() / h;
        let mut logits = lm_head.matmul_t_on(&batch_in, n_tot, backend)?;
        for z in &mut logits {
            let mut val = *z * om;
            if cap > 0.0 {
                val = cap * (val / cap).tanh();
            }
            *z = val;
        }
        let mut l_off = 0usize;
        for (row_idx, n_pos) in batch_counts {
            let mut id_bytes = Vec::with_capacity(n_pos * k_keep * 4);
            let mut pr_bytes = Vec::with_capacity(n_pos * k_keep * 4);
            for j in 0..n_pos {
                let row_l = &logits[(l_off + j) * v..(l_off + j + 1) * v];
                let (probs, _) = softmax_and_log_softmax(row_l)
                    .map_err(|e| anyhow::anyhow!("softmax: {e}"))?;
                let carry = TopKCarry::from_probs(&probs, k_keep)?;
                for &(tid, p) in &carry.entries {
                    id_bytes.extend_from_slice(&tid.to_le_bytes());
                    pr_bytes.extend_from_slice(&(p as f32).to_le_bytes());
                }
            }
            raw_tensors.push((format!("r.{row_idx}.topk_ids"), StDtype::U32, vec![n_pos, k_keep], id_bytes));
            raw_tensors.push((format!("r.{row_idx}.topk_probs"), StDtype::F32, vec![n_pos, k_keep], pr_bytes));
            row_metas.push(TeacherCacheRowMeta {
                row_index: row_idx,
                ids: rows[row_idx].ids.clone(),
                p0: p0s[row_idx],
                n_pos,
                tap_start: p0s[row_idx].saturating_sub(1).min((p0s[row_idx] + n_pos).min(rows[row_idx].ids.len())),
            });
            l_off += n_pos;
        }
        ri = r_end;
    }
    backend.clear_weight_cache();

    std::fs::create_dir_all(out_dir)?;
    let views: Vec<(&str, TensorView<'_>)> = raw_tensors
        .iter()
        .map(|(n, dt, shape, bytes)| Ok((n.as_str(), TensorView::new(*dt, shape.clone(), bytes)?)))
        .collect::<Result<Vec<_>>>()?;
    safetensors::serialize_to_file(views, None, &out_dir.join("solospec_cache.safetensors"))?;
    let meta = TeacherCacheMeta {
        draft_layer_ids: active_ids,
        tap_layer_ids: tap_layer_ids.to_vec(),
        hidden_size: h,
        top_k: k_keep,
        kv_dim: kvd,
        rows: row_metas,
    };
    std::fs::write(out_dir.join("meta.json"), serde_json::to_string_pretty(&meta)?)?;
    Ok(meta)
}

// ---------------------------------------------------------------------------
// Exact QR-SVD Rank Compression (r_train -> r_deploy)
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct GlimmerSvdReport {
    pub layer: usize,
    pub proj: String,
    pub r_train: usize,
    pub r_deploy: usize,
    pub retained_energy_ratio: f64,
    pub frob_err: f64,
}

fn thin_qr(x: &[f64], m: usize, r: usize) -> (Vec<f64>, Vec<f64>) {
    let mut q = vec![0.0f64; m * r];
    let mut r_mat = vec![0.0f64; r * r];
    let mut v = vec![0.0f64; m];
    for j in 0..r {
        for i in 0..m {
            v[i] = x[i * r + j];
        }
        for _ in 0..2 {
            for k in 0..j {
                let mut dot = 0.0f64;
                for i in 0..m {
                    dot += q[i * r + k] * v[i];
                }
                r_mat[k * r + j] += dot;
                for i in 0..m {
                    v[i] -= dot * q[i * r + k];
                }
            }
        }
        let norm = v.iter().map(|&val| val * val).sum::<f64>().sqrt();
        r_mat[j * r + j] = norm;
        if norm > 1e-15 {
            let inv = 1.0 / norm;
            for i in 0..m {
                q[i * r + j] = v[i] * inv;
            }
        }
    }
    (q, r_mat)
}

fn jacobi_svd_square(m: &[f64], r: usize) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let mut w = m.to_vec();
    let mut v = vec![0.0f64; r * r];
    for i in 0..r {
        v[i * r + i] = 1.0;
    }
    for _sweep in 0..60 {
        let mut converged = true;
        for p in 0..r {
            for q in (p + 1)..r {
                let (mut a, mut b, mut c) = (0.0f64, 0.0f64, 0.0f64);
                for i in 0..r {
                    let wp = w[i * r + p];
                    let wq = w[i * r + q];
                    a += wp * wp;
                    b += wq * wq;
                    c += wp * wq;
                }
                let scale = (a * b).sqrt();
                if scale == 0.0 || c.abs() <= 1e-14 * scale {
                    continue;
                }
                converged = false;
                let tau = (b - a) / (2.0 * c);
                let t = if tau >= 0.0 {
                    1.0 / (tau + (1.0 + tau * tau).sqrt())
                } else {
                    -1.0 / (-tau + (1.0 + tau * tau).sqrt())
                };
                let cos = 1.0 / (1.0 + t * t).sqrt();
                let sin = t * cos;
                for i in 0..r {
                    let wp = w[i * r + p];
                    let wq = w[i * r + q];
                    w[i * r + p] = cos * wp - sin * wq;
                    w[i * r + q] = sin * wp + cos * wq;
                    let vp = v[i * r + p];
                    let vq = v[i * r + q];
                    v[i * r + p] = cos * vp - sin * vq;
                    v[i * r + q] = sin * vp + cos * vq;
                }
            }
        }
        if converged {
            break;
        }
    }
    let mut cols: Vec<(f64, usize)> = (0..r)
        .map(|k| {
            let norm = (0..r).map(|i| w[i * r + k] * w[i * r + k]).sum::<f64>().sqrt();
            (norm, k)
        })
        .collect();
    cols.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
    let mut u_out = vec![0.0f64; r * r];
    let mut s_out = vec![0.0f64; r];
    let mut v_out = vec![0.0f64; r * r];
    for (nk, &(sigma, ok)) in cols.iter().enumerate() {
        s_out[nk] = sigma;
        for i in 0..r {
            v_out[i * r + nk] = v[i * r + ok];
            u_out[i * r + nk] = if sigma > 1e-15 { w[i * r + ok] / sigma } else { 0.0 };
        }
    }
    (u_out, s_out, v_out)
}

/// Compress a `GlimmerLoraMat` from `mat.rank` to `r_deploy` at `alpha_deploy` via exact QR-SVD.
pub fn svd_compress_lora_mat(
    mat: &GlimmerLoraMat,
    r_deploy: usize,
    alpha_deploy: f64,
) -> Result<(GlimmerLoraMat, f64, f64)> {
    let r_train = mat.rank;
    if r_deploy == 0 || r_deploy > r_train {
        bail!("invalid SVD rank compression r_train={r_train} -> r_deploy={r_deploy}");
    }
    if !alpha_deploy.is_finite() || alpha_deploy <= 0.0 {
        bail!("invalid alpha_deploy={alpha_deploy}");
    }
    let in_d = mat.in_dim;
    let out_d = mat.out_dim;
    let scale_train = mat.scale;
    let scale_deploy = alpha_deploy / (r_deploy as f64);

    let b_f64: Vec<f64> = mat.b.iter().map(|&x| x as f64).collect();
    let (q_b, r_b) = thin_qr(&b_f64, out_d, r_train);

    let mut a_t = vec![0.0f64; in_d * r_train];
    for r in 0..r_train {
        for i in 0..in_d {
            a_t[i * r_train + r] = mat.a[r * in_d + i] as f64;
        }
    }
    let (q_a, r_a) = thin_qr(&a_t, in_d, r_train);

    let mut core = vec![0.0f64; r_train * r_train];
    for i in 0..r_train {
        for j in 0..r_train {
            let mut acc = 0.0f64;
            for k in 0..r_train {
                acc += r_b[i * r_train + k] * r_a[j * r_train + k];
            }
            core[i * r_train + j] = acc * scale_train;
        }
    }
    let (u, s, v) = jacobi_svd_square(&core, r_train);
    let total_e: f64 = s.iter().map(|&sv| sv * sv).sum();
    let kept_e: f64 = s.iter().take(r_deploy).map(|&sv| sv * sv).sum();
    let tail_e: f64 = s.iter().skip(r_deploy).map(|&sv| sv * sv).sum();
    let retained = if total_e > 0.0 {
        (kept_e / total_e).clamp(0.0, 1.0)
    } else {
        1.0
    };
    let frob_err = tail_e.sqrt();

    let inv_sd = 1.0 / scale_deploy;
    let mut b_new = vec![0.0f32; out_d * r_deploy];
    let mut a_new = vec![0.0f32; r_deploy * in_d];
    for k in 0..r_deploy {
        let eff = s[k] * inv_sd;
        let rb = eff.abs().sqrt() * if eff < 0.0 { -1.0 } else { 1.0 };
        let ra = eff.abs().sqrt();
        for o in 0..out_d {
            let mut acc = 0.0f64;
            for r in 0..r_train {
                acc += q_b[o * r_train + r] * u[r * r_train + k];
            }
            b_new[o * r_deploy + k] = (acc * rb) as f32;
        }
        for i in 0..in_d {
            let mut acc = 0.0f64;
            for r in 0..r_train {
                acc += q_a[i * r_train + r] * v[r * r_train + k];
            }
            a_new[k * in_d + i] = (acc * ra) as f32;
        }
    }

    Ok((
        GlimmerLoraMat {
            in_dim: in_d,
            out_dim: out_d,
            rank: r_deploy,
            scale: scale_deploy,
            a: a_new,
            b: b_new,
        },
        retained,
        frob_err,
    ))
}

/// Compress every active LoRA site in `lora` from `r_train` to `r_deploy` at `alpha_deploy`.
pub fn compress_glimmer_lora_svd(
    lora: &GlimmerLora,
    r_deploy: usize,
    alpha_deploy: f64,
) -> Result<(GlimmerLora, Vec<GlimmerSvdReport>)> {
    let mut layers = Vec::with_capacity(lora.layers.len());
    let mut reports = Vec::new();
    for (l, ll) in lora.layers.iter().enumerate() {
        let mut comp_one = |opt: &Option<GlimmerLoraMat>, proj: &str| -> Result<Option<GlimmerLoraMat>> {
            let Some(m) = opt else { return Ok(None) };
            let target_r = r_deploy.min(m.rank);
            let (nm, retained, frob_err) = svd_compress_lora_mat(m, target_r, alpha_deploy)?;
            reports.push(GlimmerSvdReport {
                layer: l,
                proj: proj.to_string(),
                r_train: m.rank,
                r_deploy: target_r,
                retained_energy_ratio: retained,
                frob_err,
            });
            Ok(Some(nm))
        };
        layers.push(LayerLora {
            q: comp_one(&ll.q, "q_proj")?,
            k: comp_one(&ll.k, "k_proj")?,
            v: comp_one(&ll.v, "v_proj")?,
            gate: comp_one(&ll.gate, "gate_proj")?,
            o: comp_one(&ll.o, "o_proj")?,
            ff_gate: comp_one(&ll.ff_gate, "mlp.gate_proj")?,
            ff_up: comp_one(&ll.ff_up, "mlp.up_proj")?,
            ff_down: comp_one(&ll.ff_down, "mlp.down_proj")?,
        });
    }
    Ok((
        GlimmerLora {
            rank: r_deploy,
            alpha: alpha_deploy,
            layers,
        },
        reports,
    ))
}

// ---------------------------------------------------------------------------
// PEFT + solospec_config.json + Annul GGUF Sidecar Export / Import
// ---------------------------------------------------------------------------

/// Export a Muse SoloSpec `GlimmerLora` to a clean PEFT directory containing:
/// - `adapter_model.safetensors` (`base_model.model.model.language_model.layers.<l>.self_attn.<proj>.lora_{A,B}.weight`)
/// - `adapter_config.json` (PEFT v0.x compatible)
/// - `solospec_config.json` (including `draft_layer_ids`, `mask_token_id`, `block_size`, `lora_rank`, `lora_alpha`)
pub fn export_glimmer_solospec_peft(
    lora: &GlimmerLora,
    spec_cfg: &GlimmerSoloSpecConfig,
    dir: &Path,
    base_model: &str,
) -> Result<()> {
    export_glimmer_solospec_peft_with_fusion(lora, None, spec_cfg, dir, base_model)
}

/// Export a Muse SoloSpec `GlimmerLora` (attn + optional MLP targets) plus optional
/// `GlimmerTailFusion` (`tail_fusion.safetensors`) to a PEFT directory.
pub fn export_glimmer_solospec_peft_with_fusion(
    lora: &GlimmerLora,
    fusion: Option<&GlimmerTailFusion>,
    spec_cfg: &GlimmerSoloSpecConfig,
    dir: &Path,
    base_model: &str,
) -> Result<()> {
    let mut target_modules: Vec<String> = Vec::new();
    let mut layers_set: Vec<usize> = Vec::new();
    let mut modules: BTreeMap<String, (Mat, Mat)> = BTreeMap::new();

    for (l, ll) in lora.layers.iter().enumerate() {
        for (sub, leaf, opt) in [
            ("self_attn", "q_proj", &ll.q),
            ("self_attn", "k_proj", &ll.k),
            ("self_attn", "v_proj", &ll.v),
            ("self_attn", "gate_proj", &ll.gate),
            ("self_attn", "o_proj", &ll.o),
            ("mlp", "gate_proj", &ll.ff_gate),
            ("mlp", "up_proj", &ll.ff_up),
            ("mlp", "down_proj", &ll.ff_down),
        ] {
            let Some(m) = opt else { continue };
            if !target_modules.iter().any(|t| t == leaf) {
                target_modules.push(leaf.to_string());
            }
            if !layers_set.contains(&l) {
                layers_set.push(l);
            }
            let mod_name = format!("model.language_model.layers.{l}.{sub}.{leaf}");
            let a_mat = Mat::from_vec(m.rank, m.in_dim, m.a.clone())
                .map_err(|e| anyhow::anyhow!("{mod_name} A: {e}"))?;
            let b_mat = Mat::from_vec(m.out_dim, m.rank, m.b.clone())
                .map_err(|e| anyhow::anyhow!("{mod_name} B: {e}"))?;
            modules.insert(mod_name, (a_mat, b_mat));
        }
    }
    if modules.is_empty() {
        bail!("cannot export empty SoloSpec PEFT adapter");
    }
    target_modules.sort();
    layers_set.sort_unstable();
    let layers_to_transform = if layers_set.len() == lora.layers.len() {
        None
    } else {
        Some(layers_set)
    };
    let peft_cfg = PeftConfig::lora(
        lora.rank,
        lora.alpha.round().max(1.0) as u32,
        target_modules,
        layers_to_transform,
        base_model,
    );
    let peft = PeftAdapter {
        config: peft_cfg,
        modules,
    };
    peft.write(dir)
        .map_err(|e| anyhow::anyhow!("write PEFT {}: {e}", dir.display()))?;
    if let Some(f) = fusion {
        f.save_safetensors(&dir.join(TAIL_FUSION_FILE))?;
    }
    std::fs::write(dir.join(SOLOSPEC_CONFIG_FILE), spec_cfg.to_json()?)?;
    Ok(())
}

/// Import a Muse SoloSpec PEFT directory (`adapter_config.json`, `adapter_model.safetensors`, `solospec_config.json`).
pub fn import_glimmer_solospec_peft(
    dir: &Path,
    cfg: &GlimmerConfig,
) -> Result<(GlimmerLora, GlimmerSoloSpecConfig)> {
    let (lora, _, spec_cfg) = import_glimmer_solospec_peft_with_fusion(dir, cfg)?;
    Ok((lora, spec_cfg))
}

/// Import a Muse SoloSpec PEFT directory and optional `tail_fusion.safetensors`.
pub fn import_glimmer_solospec_peft_with_fusion(
    dir: &Path,
    cfg: &GlimmerConfig,
) -> Result<(GlimmerLora, Option<GlimmerTailFusion>, GlimmerSoloSpecConfig)> {
    let spec_txt = std::fs::read_to_string(dir.join(SOLOSPEC_CONFIG_FILE))
        .with_context(|| format!("read {}", dir.join(SOLOSPEC_CONFIG_FILE).display()))?;
    let spec_cfg = GlimmerSoloSpecConfig::from_json(&spec_txt)?;
    let peft_txt = std::fs::read_to_string(dir.join("adapter_config.json"))
        .with_context(|| format!("read {}", dir.join("adapter_config.json").display()))?;
    let peft_cfg: PeftConfig = serde_json::from_str(&peft_txt)?;
    let lora = load_lora_safetensors(
        &dir.join("adapter_model.safetensors"),
        cfg,
        peft_cfg.lora_alpha as f64,
    )?;
    let fusion_path = dir.join(TAIL_FUSION_FILE);
    let fusion = if fusion_path.is_file() {
        Some(GlimmerTailFusion::load_safetensors(&fusion_path, cfg.rms_norm_eps)?)
    } else {
        None
    };
    Ok((lora, fusion, spec_cfg))
}

/// Export a Muse SoloSpec `GlimmerLora` to an Annul-compatible GGUF v3 LoRA sidecar
/// (`blk.<l>.attn_{q,k,v,output,gate}.lora_{a,b}` + `solospec.*` KV metadata including
/// `solospec.draft_layer_ids`), matching `SoloSpecAdapter::load_from_gguf` in `vellum_solospec.hpp`.
pub fn export_glimmer_solospec_gguf(
    lora: &GlimmerLora,
    spec_cfg: &GlimmerSoloSpecConfig,
    path: &Path,
) -> Result<String> {
    export_glimmer_solospec_gguf_with_fusion(lora, None, spec_cfg, path)
}

/// Export a Muse SoloSpec adapter (attn + optional MLP LoRA targets) and optional
/// `GlimmerTailFusion` weights + KV metadata into a single GGUF v3 sidecar.
pub fn export_glimmer_solospec_gguf_with_fusion(
    lora: &GlimmerLora,
    fusion: Option<&GlimmerTailFusion>,
    spec_cfg: &GlimmerSoloSpecConfig,
    path: &Path,
) -> Result<String> {
    let mut kv = vec![
        ("general.type".to_string(), Value::Str("adapter".into())),
        ("general.architecture".to_string(), Value::Str(spec_cfg.architecture.clone())),
        ("general.quantization_version".to_string(), Value::U32(2)),
        ("adapter.type".to_string(), Value::Str("lora".into())),
        ("adapter.lora.alpha".to_string(), Value::F32(lora.alpha as f32)),
        ("adapter.lora.rank".to_string(), Value::U32(lora.rank as u32)),
        ("solospec.format_version".to_string(), Value::U32(spec_cfg.format_version)),
        ("solospec.block_size".to_string(), Value::U32(spec_cfg.block_size as u32)),
        ("solospec.verify_nodes".to_string(), Value::U32(spec_cfg.verify_nodes as u32)),
        ("solospec.mask_token_id".to_string(), Value::U32(spec_cfg.mask_token_id)),
        ("solospec.carry_top_k".to_string(), Value::U32(spec_cfg.carry_top_k as u32)),
        ("solospec.draft_shared_experts".to_string(), Value::U32(spec_cfg.draft_shared_experts as u32)),
        ("solospec.draft_shared_eta".to_string(), Value::F32(spec_cfg.draft_shared_eta as f32)),
        ("solospec.draft_single_loop".to_string(), Value::Bool(spec_cfg.draft_single_loop)),
        (
            "solospec.block_mask_mode".to_string(),
            Value::Str(match spec_cfg.block_mask_mode {
                BlockMaskMode::Causal => "causal".into(),
                BlockMaskMode::BidirectionalBlock => "bidirectional_block".into(),
            }),
        ),
        (
            "solospec.bidir_rel_bias_mode".to_string(),
            Value::Str(spec_cfg.bidir_rel_bias_mode.clone()),
        ),
    ];
    if !spec_cfg.draft_layer_ids.is_empty() {
        kv.push((
            "solospec.draft_layer_ids".to_string(),
            Value::U32Array(spec_cfg.draft_layer_ids.iter().map(|&l| l as u32).collect()),
        ));
    }
    if spec_cfg.tail_fusion || fusion.is_some() {
        kv.push(("solospec.tail_fusion".to_string(), Value::Bool(true)));
        if !spec_cfg.tap_layers.is_empty() {
            kv.push((
                "solospec.tap_layers".to_string(),
                Value::U32Array(spec_cfg.tap_layers.iter().map(|&l| l as u32).collect()),
            ));
        }
        if let Some(f) = fusion {
            kv.push(("solospec.fusion_dim".to_string(), Value::U32(f.fusion_dim as u32)));
            kv.push(("solospec.fusion_eps".to_string(), Value::F32(f.eps as f32)));
        }
    }

    let mut tensors = Vec::new();
    for (l, ll) in lora.layers.iter().enumerate() {
        for (stem, opt) in [
            ("attn_q", &ll.q),
            ("attn_k", &ll.k),
            ("attn_v", &ll.v),
            ("attn_output", &ll.o),
            ("attn_gate", &ll.gate),
            ("ffn_gate", &ll.ff_gate),
            ("ffn_up", &ll.ff_up),
            ("ffn_down", &ll.ff_down),
        ] {
            let Some(m) = opt else { continue };
            let base = format!("blk.{l}.{stem}");
            tensors.push(
                TypedTensor::from_shape(
                    format!("{base}.lora_a"),
                    &[m.rank, m.in_dim],
                    TYPE_F32,
                    m.a.clone(),
                )
                .map_err(|e| anyhow::anyhow!("gguf {base}.lora_a: {e}"))?,
            );
            tensors.push(
                TypedTensor::from_shape(
                    format!("{base}.lora_b"),
                    &[m.out_dim, m.rank],
                    TYPE_F32,
                    m.b.clone(),
                )
                .map_err(|e| anyhow::anyhow!("gguf {base}.lora_b: {e}"))?,
            );
        }
    }
    if let Some(f) = fusion {
        for (name, shape, data) in f.export_named() {
            tensors.push(
                TypedTensor::from_shape(name.clone(), &shape, TYPE_F32, data)
                    .map_err(|e| anyhow::anyhow!("gguf {name}: {e}"))?,
            );
        }
    }
    if tensors.is_empty() {
        bail!("cannot export empty SoloSpec GGUF adapter");
    }
    let bytes = gguf::encode_typed(&kv, &tensors);
    let sha = gguf::write_file_atomic(path, &bytes)
        .map_err(|e| anyhow::anyhow!("write {}: {e}", path.display()))?;
    Ok(sha)
}

// ---------------------------------------------------------------------------
// Training Loop & Step Drivers (`glimmer-solospec-sit`)
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SoloSpecActiveMode {
    /// Standard accepted prefix plus first disagreement `(0..raw_acc + 1)`.
    Prefix,
    /// All valid positions `(0..eval_b)` in the block (prevents gradient starvation when `raw_acc == 0`).
    All,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum SoloSpecCarryMode {
    /// Leak-free on-policy draft carry: populates `prev_carry` strictly from the drafter's own
    /// top-K distribution on the preceding tick (never from teacher `topk_ids`/`topk_probs`).
    OnPolicy,
    /// Legacy oracle teacher carry (opt-in for ablation/comparison only).
    Oracle,
}

impl Default for SoloSpecCarryMode {
    fn default() -> Self {
        Self::OnPolicy
    }
}

#[derive(Default)]
struct StepProfile {
    load_ms: f64,
    tf_fwd_ms: f64,
    fwd_ms: f64,
    fwd_mm_ms: f64,
    fwd_head_ms: f64,
    fwd_attn_ms: f64,
    fwd_lora_ms: f64,
    fwd_norm_ms: f64,
    carry_ms: f64,
    bwd_ms: f64,
    bwd_mm_ms: f64,
    bwd_head_ms: f64,
    bwd_attn_ms: f64,
    bwd_lora_ms: f64,
    bwd_norm_ms: f64,
    tf_bwd_ms: f64,
    adamw_ms: f64,
}

#[derive(Clone, Debug)]
pub struct GlimmerSoloSpecSitOpts {
    pub block_size: usize,
    pub verify_nodes: usize,
    pub mask_token_id: u32,
    pub carry_top_k: usize,
    pub carry_mode: SoloSpecCarryMode,
    pub loss_cfg: SoloSpecLossConfig,
    pub active_mode: SoloSpecActiveMode,
    pub pos_offset: usize,
    pub random_pos_offset: bool,
    pub mask_anchor_prob: f64,
    pub rank: usize,
    pub deploy_rank: usize,
    pub alpha: u32,
    pub deploy_alpha: u32,
    pub draft_layer_ids: Vec<usize>,
    pub tap_layers: Vec<usize>,
    pub fusion_dim: usize,
    pub tail_fusion: bool,
    pub targets: GlimmerLoraTargets,
    pub steps: usize,
    pub lr: f64,
    pub warmup_steps: u64,
    pub grad_accum: usize,
    pub blocks_per_prompt: usize,
    pub grad_clip: f64,
    pub weight_decay: f64,
    pub val_frac: f64,
    pub save_every: usize,
    pub profile_steps: bool,
    pub seed: u64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct GlimmerSoloSpecReport {
    pub ok: bool,
    pub verb: String,
    pub mode: String,
    pub draft_layers: Vec<usize>,
    pub sites: usize,
    pub train_rows: usize,
    pub val_rows: usize,
    pub steps: usize,
    pub initial_loss: f64,
    pub final_loss: f64,
    pub final_tv: f64,
    pub final_ce: f64,
    pub initial_expected_length: f64,
    pub final_expected_length: f64,
    pub initial_mean_acc: f64,
    pub final_mean_acc: f64,
    pub initial_val_mean_acc: Option<f64>,
    pub final_val_mean_acc: Option<f64>,
    pub rank_train: usize,
    pub rank_deploy: usize,
    pub svd_mean_retained_energy: Option<f64>,
    pub out_peft: Option<String>,
    pub out_gguf: Option<String>,
    pub out_gguf_sha256: Option<String>,
}

struct BlockStepStats {
    loss: f64,
    tv: f64,
    ce: f64,
    el: f64,
    n_acc: usize,
    hit_eos: bool,
    next_bonus: u32,
    next_carry: Vec<TopKCarry>,
}

#[allow(clippy::too_many_arguments)]
fn run_live_block_step(
    body: &GlimmerBody,
    draft: &GlimmerDraftBody,
    cache: &mut GlimmerVerifierCache,
    lora: &GlimmerLora,
    keep_lora: Option<&GlimmerLora>,
    spec_cfg: &GlimmerSoloSpecConfig,
    loss_cfg: &SoloSpecLossConfig,
    bonus_token: u32,
    prev_acc: usize,
    prev_carry: &[TopKCarry],
    row_weight: f64,
    acc_grads: Option<&mut GlimmerLoraGrads>,
    backend: GlimmerBackend<'_>,
) -> Result<BlockStepStats> {
    let b = spec_cfg.block_size;
    let v = body.cfg.vocab_size;
    let embeds = build_glimmer_draft_canvas(
        &body.cfg,
        &body.embed_tokens,
        bonus_token,
        prev_acc,
        b,
        spec_cfg.mask_token_id,
        prev_carry,
    )?;

    let fcache = forward_solospec_draft(
        draft,
        Some(&cache.layers),
        cache.prefix_len,
        &embeds,
        b,
        spec_cfg.block_mask_mode,
        Some(lora),
        keep_lora,
        backend,
    )?;
    let draft_tokens: Vec<u32> = (0..b)
        .map(|j| argmax_f64(&fcache.capped_logits[j * v..(j + 1) * v]) as u32)
        .collect();

    let mut verify_tokens = Vec::with_capacity(b + 1);
    verify_tokens.push(bonus_token);
    verify_tokens.extend_from_slice(&draft_tokens);
    let v_logits = verify_block_stashed(body, cache, &verify_tokens, keep_lora, backend)?;
    let verifier_tokens: Vec<u32> = (0..b)
        .map(|j| argmax_f64(&v_logits[j * v..(j + 1) * v]) as u32)
        .collect();

    let n_acc = accepted_prefix_len(&draft_tokens, &verifier_tokens)
        .map_err(|e| anyhow::anyhow!("{e}"))?;
    let active = active_positions_from_accepted(n_acc, b).map_err(|e| anyhow::anyhow!("{e}"))?;

    let mut verifier_probs = vec![0.0f64; b * v];
    for j in 0..b {
        if j < active.len() || (spec_cfg.carry_top_k > 0 && j > n_acc && j < b) {
            let (p_row, _) = softmax_and_log_softmax(&v_logits[j * v..(j + 1) * v])
                .map_err(|e| anyhow::anyhow!("{e}"))?;
            verifier_probs[j * v..(j + 1) * v].copy_from_slice(&p_row);
        }
    }

    let loss_out = solospec_loss_and_grad(
        &fcache.capped_logits,
        &verifier_probs,
        b,
        v,
        &active,
        loss_cfg,
    )
    .map_err(|e| anyhow::anyhow!("{e}"))?;
    if !loss_out.loss.is_finite() {
        bail!("non-finite SoloSpec loss");
    }

    if let Some(acc) = acc_grads {
        let grads = backward_solospec_draft(
            draft,
            &fcache,
            &loss_out.d_logits,
            &active,
            lora,
            keep_lora,
            backend,
        )?;
        acc.add_scaled(&grads, row_weight);
    }

    let n_commit = n_acc + 1;
    cache.commit_stashed(n_commit, body.cfg.kv_dim())?;
    let hit_eos = verify_tokens[..n_commit]
        .iter()
        .any(|t| body.cfg.eos_token_ids.contains(t));
    let next_bonus = argmax_f64(&v_logits[n_acc * v..(n_acc + 1) * v]) as u32;
    let mut next_carry = Vec::new();
    let carry_end = b.saturating_sub(n_acc);
    if spec_cfg.carry_top_k > 0 && carry_end > 1 {
        for j_next in 1..carry_end {
            let j_src = n_acc + j_next;
            if j_src < b {
                next_carry.push(TopKCarry::from_probs(
                    &verifier_probs[j_src * v..(j_src + 1) * v],
                    spec_cfg.carry_top_k,
                )?);
            }
        }
    }

    Ok(BlockStepStats {
        loss: loss_out.loss,
        tv: loss_out.tv_component,
        ce: loss_out.ce_component,
        el: loss_out.expected_length,
        n_acc,
        hit_eos,
        next_bonus,
        next_carry,
    })
}

/// Live on-policy SoloSpec training on a full `GlimmerBody` (and `GlimmerDraftBody` view).
pub fn run_live_solospec_sit(
    body: &GlimmerBody,
    train_rows: &[GlimmerSitRow],
    val_rows: &[GlimmerSitRow],
    opts: &GlimmerSoloSpecSitOpts,
    keep_lora: Option<&GlimmerLora>,
    out_peft: Option<&Path>,
    out_gguf: Option<&Path>,
    base_label: &str,
    backend: GlimmerBackend<'_>,
) -> Result<(GlimmerLora, GlimmerSoloSpecConfig, GlimmerSoloSpecReport)> {
    if train_rows.is_empty() {
        bail!("train_rows must not be empty");
    }
    let active_layers = if opts.draft_layer_ids.is_empty() {
        (0..body.cfg.num_hidden_layers).collect()
    } else {
        opts.draft_layer_ids.clone()
    };
    let draft = GlimmerDraftBody::from_body(body, &active_layers)?;
    let mut spec_cfg = GlimmerSoloSpecConfig::for_glimmer(
        &body.cfg,
        opts.block_size,
        opts.verify_nodes,
        opts.mask_token_id,
        opts.rank,
        opts.deploy_rank,
        opts.alpha,
        active_layers.clone(),
        &opts.targets,
    )?;
    spec_cfg.carry_top_k = opts.carry_top_k;
    spec_cfg.loss_kind = opts.loss_cfg.kind;
    spec_cfg.lambda_tv = opts.loss_cfg.lambda_tv;
    spec_cfg.lambda_ce = opts.loss_cfg.lambda_ce;
    spec_cfg.gamma = opts.loss_cfg.gamma;

    let mut lora = GlimmerLora::init_draft_layers(
        &body.cfg,
        &active_layers,
        opts.rank,
        opts.alpha as f64,
        &opts.targets,
        opts.seed,
    );
    let mut opt = GlimmerAdamW::zeros_like(&lora);

    let eval_fn = |rows: &[GlimmerSitRow], lora_cur: &GlimmerLora| -> Result<Option<f64>> {
        if rows.is_empty() {
            return Ok(None);
        }
        let mut tot_acc = 0.0f64;
        let mut n_blk = 0usize;
        for r in rows {
            let p0 = r.loss_mask.iter().position(|&b| b).unwrap_or(r.ids.len() / 2);
            let prefix = &r.ids[..=p0];
            let (mut cache, v_last) = prefill_verifier_cache(body, prefix, keep_lora, backend)?;
            let mut bonus = argmax_f64(&v_last) as u32;
            let mut prev_acc = 0usize;
            let mut prev_carry = Vec::new();
            for _ in 0..opts.blocks_per_prompt {
                let st = run_live_block_step(
                    body,
                    &draft,
                    &mut cache,
                    lora_cur,
                    keep_lora,
                    &spec_cfg,
                    &opts.loss_cfg,
                    bonus,
                    prev_acc,
                    &prev_carry,
                    1.0,
                    None,
                    backend,
                )?;
                tot_acc += st.n_acc as f64;
                n_blk += 1;
                if st.hit_eos {
                    break;
                }
                bonus = st.next_bonus;
                prev_acc = st.n_acc;
                prev_carry = st.next_carry;
            }
        }
        Ok(Some(tot_acc / n_blk.max(1) as f64))
    };

    let initial_val_mean_acc = eval_fn(val_rows, &lora)?;
    let mut initial_loss = 0.0f64;
    let mut initial_el = 0.0f64;
    let mut initial_mean_acc = 0.0f64;
    let mut final_loss = 0.0f64;
    let mut final_tv = 0.0f64;
    let mut final_ce = 0.0f64;
    let mut final_el = 0.0f64;
    let mut final_mean_acc = 0.0f64;
    let mut rng = ChaCha8Rng::seed_from_u64(opts.seed);

    for step in 1..=opts.steps {
        let mut accum = GlimmerLoraGrads::zeros_like(&lora);
        let mut sum_loss = 0.0f64;
        let mut sum_tv = 0.0f64;
        let mut sum_ce = 0.0f64;
        let mut sum_el = 0.0f64;
        let mut sum_acc = 0.0f64;
        let mut blocks = 0usize;

        for _ in 0..opts.grad_accum {
            let ri = (rng.next_u64() as usize) % train_rows.len();
            let r = &train_rows[ri];
            let p0 = r.loss_mask.iter().position(|&b| b).unwrap_or(r.ids.len() / 2);
            let prefix = &r.ids[..=p0];
            let (mut cache, v_last) = prefill_verifier_cache(body, prefix, keep_lora, backend)?;
            let mut bonus = argmax_f64(&v_last) as u32;
            let mut prev_acc = 0usize;
            let mut prev_carry = Vec::new();
            let row_w = 1.0 / ((opts.grad_accum * opts.blocks_per_prompt) as f64);
            for _ in 0..opts.blocks_per_prompt {
                let st = run_live_block_step(
                    body,
                    &draft,
                    &mut cache,
                    &lora,
                    keep_lora,
                    &spec_cfg,
                    &opts.loss_cfg,
                    bonus,
                    prev_acc,
                    &prev_carry,
                    row_w,
                    Some(&mut accum),
                    backend,
                )?;
                sum_loss += st.loss;
                sum_tv += st.tv;
                sum_ce += st.ce;
                sum_el += st.el;
                sum_acc += st.n_acc as f64;
                blocks += 1;
                if st.hit_eos {
                    break;
                }
                bonus = st.next_bonus;
                prev_acc = st.n_acc;
                prev_carry = st.next_carry;
            }
        }

        let lr_step = lr_at(step as u64 - 1, opts.lr, opts.warmup_steps, opts.steps as u64);
        let scfg = GlimmerSitConfig {
            lr: lr_step,
            grad_clip: opts.grad_clip,
            weight_decay: opts.weight_decay,
            ..Default::default()
        };
        opt.apply(&mut lora, &accum, &scfg);

        let denom = blocks.max(1) as f64;
        final_loss = sum_loss / denom;
        final_tv = sum_tv / denom;
        final_ce = sum_ce / denom;
        final_el = sum_el / denom;
        final_mean_acc = sum_acc / denom;
        if step == 1 {
            initial_loss = final_loss;
            initial_el = final_el;
            initial_mean_acc = final_mean_acc;
        }
        eprintln!(
            "glimmer-solospec-sit(live) step={step}/{} lr={lr_step:.2e} loss={final_loss:.4} tv={final_tv:.4} ce={final_ce:.4} el={final_el:.2} acc={final_mean_acc:.2}",
            opts.steps
        );
    }

    let final_val_mean_acc = eval_fn(val_rows, &lora)?;
    finalize_and_export_solospec(
        lora,
        spec_cfg,
        opts,
        out_peft,
        out_gguf,
        base_label,
        "live_rollout",
        train_rows.len(),
        val_rows.len(),
        initial_loss,
        final_loss,
        final_tv,
        final_ce,
        initial_el,
        final_el,
        initial_mean_acc,
        final_mean_acc,
        initial_val_mean_acc,
        final_val_mean_acc,
    )
}

/// Fast streamed-teacher-cache SoloSpec training on `GlimmerDraftBody` (loads only `draft_layer_ids`).
#[allow(clippy::too_many_arguments)]
pub fn run_cached_solospec_sit(
    draft: &GlimmerDraftBody,
    tcache: &GlimmerTeacherCache,
    train_indices: &[usize],
    val_indices: &[usize],
    opts: &GlimmerSoloSpecSitOpts,
    resume_lora: Option<GlimmerLora>,
    keep_lora: Option<&GlimmerLora>,
    out_peft: Option<&Path>,
    out_gguf: Option<&Path>,
    base_label: &str,
    backend: GlimmerBackend<'_>,
) -> Result<(GlimmerLora, GlimmerSoloSpecConfig, GlimmerSoloSpecReport)> {
    let (lora, _, spec_cfg, rep) = run_cached_solospec_sit_with_fusion(
        draft,
        tcache,
        train_indices,
        val_indices,
        opts,
        resume_lora,
        None,
        keep_lora,
        out_peft,
        out_gguf,
        base_label,
        backend,
    )?;
    Ok((lora, spec_cfg, rep))
}

/// Fast streamed-teacher-cache SoloSpec training with optional House Tail Hidden-Fusion
/// (`GlimmerTailFusion`, tapping verifier residual states at `pos - 1` into tail layers `48..=51`
/// while reusing the verifier's existing tail-layer prefix KV cache).
#[allow(clippy::too_many_arguments)]
pub fn run_cached_solospec_sit_with_fusion(
    draft: &GlimmerDraftBody,
    tcache: &GlimmerTeacherCache,
    train_indices: &[usize],
    val_indices: &[usize],
    opts: &GlimmerSoloSpecSitOpts,
    resume_lora: Option<GlimmerLora>,
    resume_fusion: Option<GlimmerTailFusion>,
    keep_lora: Option<&GlimmerLora>,
    out_peft: Option<&Path>,
    out_gguf: Option<&Path>,
    base_label: &str,
    backend: GlimmerBackend<'_>,
) -> Result<(GlimmerLora, Option<GlimmerTailFusion>, GlimmerSoloSpecConfig, GlimmerSoloSpecReport)> {
    if train_indices.is_empty() {
        bail!("train_indices must not be empty");
    }
    let mut spec_cfg = GlimmerSoloSpecConfig::for_glimmer(
        &draft.cfg,
        opts.block_size,
        opts.verify_nodes,
        opts.mask_token_id,
        opts.rank,
        opts.deploy_rank,
        opts.alpha,
        draft.draft_layer_ids.clone(),
        &opts.targets,
    )?;
    spec_cfg.carry_top_k = opts.carry_top_k;
    spec_cfg.loss_kind = opts.loss_cfg.kind;
    spec_cfg.lambda_tv = opts.loss_cfg.lambda_tv;
    spec_cfg.lambda_ce = opts.loss_cfg.lambda_ce;
    spec_cfg.gamma = opts.loss_cfg.gamma;

    let mut fusion: Option<GlimmerTailFusion> = if opts.tail_fusion {
        let tap_ids = if opts.tap_layers.is_empty() {
            tcache.meta.tap_layer_ids.clone()
        } else {
            opts.tap_layers.clone()
        };
        if tap_ids.is_empty() {
            bail!("--tail-fusion requires tapped hidden states (`--tap-layers` in teacher cache)");
        }
        if tcache.meta.tap_layer_ids != tap_ids {
            bail!(
                "requested tap_layers {:?} does not match cached tap_layer_ids {:?}",
                tap_ids,
                tcache.meta.tap_layer_ids
            );
        }
        let f = match resume_fusion {
            Some(loaded) => {
                if loaded.num_taps != tap_ids.len() || loaded.hidden_size != draft.cfg.hidden_size {
                    bail!(
                        "resumed tail fusion shape mismatch: got taps={} hidden={}, expected taps={} hidden={}",
                        loaded.num_taps,
                        loaded.hidden_size,
                        tap_ids.len(),
                        draft.cfg.hidden_size
                    );
                }
                loaded
            }
            None => GlimmerTailFusion::init(
                tap_ids.len(),
                draft.cfg.hidden_size,
                opts.fusion_dim.max(64),
                opts.block_size,
                draft.cfg.rms_norm_eps,
                opts.seed ^ 0x5A17_F051_0000_0001,
            )?,
        };
        spec_cfg.tail_fusion = true;
        spec_cfg.tap_layers = tap_ids;
        spec_cfg.fusion_dim = f.fusion_dim;
        Some(f)
    } else {
        None
    };

    let mut lora = match resume_lora {
        Some(loaded) => loaded,
        None => GlimmerLora::init_draft_layers(
            &draft.cfg,
            &draft.draft_layer_ids,
            opts.rank,
            opts.alpha as f64,
            &opts.targets,
            opts.seed,
        ),
    };
    let mut opt = GlimmerAdamW::zeros_like(&lora);
    let mut fusion_opt = fusion.as_ref().map(TailFusionAdamW::zeros_like);
    let v = draft.cfg.vocab_size;
    let b = opts.block_size;
    let k_top = tcache.meta.top_k;

    const MAX_SOLOSPEC_BATCH_PROMPTS: usize = 8;

    struct LoadedPrompt<'a> {
        rmeta: &'a TeacherCacheRowMeta,
        prefix_kv: Vec<Option<GlimmerPrefixLayerKv>>,
        topk_ids: Vec<u32>,
        topk_probs: Vec<f32>,
        pos: usize,
        end_pos: usize,
        mask_anchor: bool,
        prev_acc: usize,
        prev_carry: Vec<TopKCarry>,
    }

    #[allow(clippy::too_many_arguments)]
    fn build_carry_for_tick(
        carry_mode: SoloSpecCarryMode,
        carry_top_k: usize,
        block_size: usize,
        k_top: usize,
        fcache: &DraftForwardCache,
        backend: GlimmerBackend<'_>,
        prompt_meta: &[(usize, usize, usize)], // (g, row_off, raw_acc)
        prompts: &mut [LoadedPrompt<'_>],
    ) -> Result<()> {
        if carry_top_k == 0 {
            for &(g, _, _) in prompt_meta {
                prompts[g].prev_carry.clear();
            }
            return Ok(());
        }
        match carry_mode {
            SoloSpecCarryMode::Oracle => {
                for &(g, _, raw_acc) in prompt_meta {
                    let pr = &mut prompts[g];
                    let mut next_carry = Vec::new();
                    let carry_end = block_size.saturating_sub(raw_acc);
                    if carry_end > 1 {
                        for j_next in 1..carry_end {
                            let j_src = raw_acc + j_next;
                            let t_idx = (pr.pos - pr.rmeta.p0) + j_src;
                            if j_src < block_size && t_idx < pr.rmeta.n_pos {
                                let pairs: Vec<(u32, f32)> = pr.topk_ids[t_idx * k_top..(t_idx + 1) * k_top]
                                    .iter()
                                    .copied()
                                    .zip(pr.topk_probs[t_idx * k_top..(t_idx + 1) * k_top].iter().copied())
                                    .collect();
                                if let Ok(c) = TopKCarry::from_sparse(&pairs, carry_top_k) {
                                    next_carry.push(c);
                                }
                            }
                        }
                    }
                    pr.prev_carry = next_carry;
                }
            }
            SoloSpecCarryMode::OnPolicy => {
                // Strictly derive carry from the drafter's own predicted logits at the rejected
                // suffix (never reading `tcache` teacher `topk_ids` / `topk_probs`).
                let v = fcache.vocab_size;
                let mut req_map: Vec<(usize, usize)> = Vec::new();
                for &(g, row_off, raw_acc) in prompt_meta {
                    prompts[g].prev_carry.clear();
                    let carry_end = block_size.saturating_sub(raw_acc);
                    if carry_end > 1 {
                        for j_next in 1..carry_end {
                            let j_src = raw_acc + j_next;
                            if j_src < block_size {
                                req_map.push((g, row_off + j_src));
                            }
                        }
                    }
                }
                if req_map.is_empty() {
                    return Ok(());
                }
                match (&fcache.vk_head, backend) {
                    (Some(vk_head), GlimmerBackend::Vulkan(vk)) => {
                        let abs_rows: Vec<usize> = req_map.iter().map(|&(_, r)| r).collect();
                        let topks = vk.head_rows_topk(vk_head, &abs_rows, carry_top_k)?;
                        for ((g, _), pairs) in req_map.into_iter().zip(topks) {
                            if let Ok(c) = TopKCarry::from_sparse(&pairs, carry_top_k) {
                                prompts[g].prev_carry.push(c);
                            }
                        }
                    }
                    _ => {
                        let logits_all = fcache.capped_logits();
                        for (g, abs_row) in req_map {
                            let row = &logits_all[abs_row * v..(abs_row + 1) * v];
                            if let Ok(c) = TopKCarry::from_logits_f64(row, carry_top_k) {
                                prompts[g].prev_carry.push(c);
                            }
                        }
                    }
                }
            }
        }
        Ok(())
    }

    let run_rows_batched = |row_specs: &[(usize, usize, bool)],
                            lora_cur: &GlimmerLora,
                            fusion_cur: Option<&GlimmerTailFusion>,
                            mut acc_grads: Option<&mut GlimmerLoraGrads>,
                            mut acc_fusion: Option<&mut TailFusionGrads>,
                            mut prof: Option<&mut StepProfile>|
     -> Result<(f64, f64, f64, f64, f64, usize)> {
        let mut sum_loss = 0.0f64;
        let mut sum_tv = 0.0f64;
        let mut sum_ce = 0.0f64;
        let mut sum_el = 0.0f64;
        let mut sum_acc = 0.0f64;
        let mut n_blk = 0usize;
        let need_bwd = acc_grads.is_some();

        for chunk in row_specs.chunks(MAX_SOLOSPEC_BATCH_PROMPTS) {
            let t_load = std::time::Instant::now();
            // Load rows grouped by shard so each shard mmap swaps at most once per chunk,
            // while preserving exact original chunk ordering.
            let mut load_order: Vec<usize> = (0..chunk.len()).collect();
            load_order.sort_by_key(|&i| tcache.shard_for_row(tcache.meta.rows[chunk[i].0].row_index));
            let mut slots: Vec<Option<LoadedPrompt<'_>>> = (0..chunk.len()).map(|_| None).collect();
            for ci in load_order {
                let (row_pos_in_meta, start_pos_offset, mask_anchor) = chunk[ci];
                let rmeta = &tcache.meta.rows[row_pos_in_meta];
                let end_pos = rmeta.p0 + rmeta.n_pos;
                let prefix_kv = tcache.load_row_kv_prefix(rmeta.row_index, end_pos)?;
                let (topk_ids, topk_probs) = tcache.load_row_topk(rmeta.row_index)?;
                let pos = (rmeta.p0 + start_pos_offset).min(end_pos.saturating_sub(1));
                slots[ci] = Some(LoadedPrompt {
                    rmeta,
                    prefix_kv,
                    topk_ids,
                    topk_probs,
                    pos,
                    end_pos,
                    mask_anchor,
                    prev_acc: 0,
                    prev_carry: Vec::new(),
                });
            }
            let mut prompts: Vec<LoadedPrompt<'_>> =
                slots.into_iter().map(|p| p.expect("prompt loaded")).collect();
            if let Some(ref mut p) = prof {
                p.load_ms += t_load.elapsed().as_secs_f64() * 1e3;
            }

            // Cross-prompt batched rollout: each tick `k` runs ONE forward (+ ONE backward) over
            // all still-active prompts in the chunk, preserving exact per-prompt `prev_carry`.
            for tick in 0..opts.blocks_per_prompt {
                let active_g: Vec<usize> = (0..prompts.len())
                    .filter(|&g| prompts[g].pos < prompts[g].end_pos)
                    .collect();
                if active_g.is_empty() {
                    break;
                }
                let mut embeds_list = Vec::with_capacity(active_g.len());
                for &g in &active_g {
                    let pr = &prompts[g];
                    let bonus_token = if pr.mask_anchor {
                        spec_cfg.mask_token_id
                    } else {
                        pr.rmeta.ids[pr.pos]
                    };
                    embeds_list.push(build_glimmer_draft_canvas(
                        &draft.cfg,
                        &draft.embed_tokens,
                        bonus_token,
                        pr.prev_acc,
                        b,
                        spec_cfg.mask_token_id,
                        &pr.prev_carry,
                    )?);
                }
                let fusion_cache = if let Some(f) = fusion_cur {
                    // Causal alignment: at anchor position `pr.pos`, the verifier has only
                    // processed tokens `0..pr.pos`, so tap hidden states from `pr.pos - 1`.
                    let t_tf = std::time::Instant::now();
                    let mut tap_vecs = Vec::with_capacity(active_g.len());
                    for &g in &active_g {
                        let pr = &prompts[g];
                        let tv = if pr.pos > 0 {
                            tcache.load_row_htap_vec(pr.rmeta.row_index, pr.pos - 1)?
                        } else {
                            vec![0.0f64; f.in_dim()]
                        };
                        tap_vecs.push(tv);
                    }
                    let (fused, fc) = match backend {
                        GlimmerBackend::Vulkan(vk)
                            if vk.has_train_param(&f.fc_down) && vk.has_train_param(&f.fc_up) =>
                        {
                            f.forward_batch_vk(&embeds_list, &tap_vecs, b, vk)?
                        }
                        _ => f.forward_batch(&embeds_list, &tap_vecs, b)?,
                    };
                    if let Some(ref mut p) = prof {
                        p.tf_fwd_ms += t_tf.elapsed().as_secs_f64() * 1e3;
                    }
                    embeds_list = fused;
                    Some(fc)
                } else {
                    None
                };
                let items: Vec<DraftBatchItem<'_>> = active_g
                    .iter()
                    .enumerate()
                    .map(|(bi, &g)| DraftBatchItem {
                        prefix_kv: Some(&prompts[g].prefix_kv),
                        prefix_len: prompts[g].pos,
                        block_embeds: &embeds_list[bi],
                        block_len: b,
                    })
                    .collect();
                let use_vk_head = matches!(backend, GlimmerBackend::Vulkan(_));
                let t_fwd = std::time::Instant::now();
                let fcache = forward_solospec_draft_batch_impl(
                    draft,
                    &items,
                    spec_cfg.block_mask_mode,
                    Some(lora_cur),
                    keep_lora,
                    backend,
                    need_bwd,
                    use_vk_head,
                    prof.as_deref_mut(),
                )?;
                if let Some(ref mut p) = prof {
                    p.fwd_ms += t_fwd.elapsed().as_secs_f64() * 1e3;
                }

                let mut active_lists: Vec<Vec<usize>> = Vec::with_capacity(if need_bwd { active_g.len() } else { 0 });
                let mut sparse_per_item: Vec<Vec<Vec<(u32, f64)>>> =
                    Vec::with_capacity(if need_bwd { active_g.len() } else { 0 });
                let mut base_rows: Vec<usize> = Vec::with_capacity(if need_bwd { active_g.len() } else { 0 });

                let cpu_draft_tokens: Vec<u32> = if fcache.vk_head.is_none() {
                    let tot = fcache.total_t;
                    let logits_all = fcache.capped_logits();
                    let workers = parallel_workers(tot.saturating_mul(v), tot, 65_536);
                    if workers <= 1 {
                        (0..tot).map(|r| argmax_f64(&logits_all[r * v..(r + 1) * v]) as u32).collect()
                    } else {
                        let mut out = vec![0u32; tot];
                        let per = tot.div_ceil(workers);
                        let out_ptr = out.as_mut_ptr() as usize;
                        par_for(tot.div_ceil(per), |wi| {
                            let r0 = wi * per;
                            let r1 = (r0 + per).min(tot);
                            for r in r0..r1 {
                                let am = argmax_f64(&logits_all[r * v..(r + 1) * v]) as u32;
                                unsafe { *(out_ptr as *mut u32).add(r) = am };
                            }
                        });
                        out
                    }
                } else {
                    Vec::new()
                };
                let all_draft_tokens: &[u32] = match &fcache.vk_head {
                    Some(vh) => &vh.draft_tokens,
                    None => &cpu_draft_tokens,
                };

                let mut carry_meta: Vec<(usize, usize, usize)> = Vec::with_capacity(active_g.len());
                for (bi, &g) in active_g.iter().enumerate() {
                    let pr = &mut prompts[g];
                    let row_off = fcache.offsets[bi];
                    let rem = pr.end_pos - pr.pos;
                    let eval_b = rem.min(b);
                    let draft_tokens = &all_draft_tokens[row_off..row_off + eval_b];
                    let teacher_tokens: Vec<u32> = (0..eval_b)
                        .map(|j| {
                            let t_idx = (pr.pos - pr.rmeta.p0) + j;
                            pr.topk_ids[t_idx * k_top]
                        })
                        .collect();
                    let raw_acc = accepted_prefix_len(draft_tokens, &teacher_tokens)
                        .map_err(|e| anyhow::anyhow!("{e}"))?;
                    let active_cap = match opts.active_mode {
                        SoloSpecActiveMode::Prefix => (raw_acc + 1).min(eval_b),
                        SoloSpecActiveMode::All => eval_b,
                    };
                    let active: Vec<usize> = (0..active_cap).collect();
                    if need_bwd {
                        let srows: Vec<Vec<(u32, f64)>> = active
                            .iter()
                            .map(|&j| {
                                let t_idx = (pr.pos - pr.rmeta.p0) + j;
                                pr.topk_ids[t_idx * k_top..(t_idx + 1) * k_top]
                                    .iter()
                                    .zip(pr.topk_probs[t_idx * k_top..(t_idx + 1) * k_top].iter())
                                    .map(|(&tid, &prob)| (tid, prob as f64))
                                    .collect()
                            })
                            .collect();
                        base_rows.push(row_off);
                        active_lists.push(active);
                        sparse_per_item.push(srows);
                    }
                    sum_acc += raw_acc as f64;
                    n_blk += 1;
                    carry_meta.push((g, row_off, raw_acc));
                }

                if tick + 1 < opts.blocks_per_prompt {
                    let t_carry = std::time::Instant::now();
                    build_carry_for_tick(
                        opts.carry_mode,
                        spec_cfg.carry_top_k,
                        b,
                        k_top,
                        &fcache,
                        backend,
                        &carry_meta,
                        &mut prompts,
                    )?;
                    if let Some(ref mut p) = prof {
                        p.carry_ms += t_carry.elapsed().as_secs_f64() * 1e3;
                    }
                }
                for &(g, _, raw_acc) in &carry_meta {
                    let pr = &mut prompts[g];
                    pr.prev_acc = raw_acc;
                    pr.pos += raw_acc + 1;
                }

                if let Some(ref mut acc) = acc_grads {
                    let want_dx0 = fusion_cache.is_some() && acc_fusion.is_some();
                    let act_refs: Vec<&[usize]> = active_lists.iter().map(Vec::as_slice).collect();
                    let t_bwd = std::time::Instant::now();
                    let dx0_opt = match (&fcache.vk_head, backend) {
                        (Some(vk_head), GlimmerBackend::Vulkan(vk)) => {
                            let sp_inner: Vec<Vec<&[(u32, f64)]>> = sparse_per_item
                                .iter()
                                .map(|rows| rows.iter().map(Vec::as_slice).collect())
                                .collect();
                            let sp_refs: Vec<&[&[(u32, f64)]]> =
                                sp_inner.iter().map(Vec::as_slice).collect();
                            let t_hb = prof.as_ref().map(|_| std::time::Instant::now());
                            let (summaries, act_abs_rows, d_act_h) = vk.head_solospec_loss_and_dx(
                                vk_head,
                                &draft.lm_head.data,
                                draft.cfg.hidden_size,
                                &base_rows,
                                &act_refs,
                                &sp_refs,
                                &opts.loss_cfg,
                            )?;
                            if let (Some(t0), Some(ref mut p)) = (t_hb, prof.as_deref_mut()) {
                                p.bwd_head_ms += t0.elapsed().as_secs_f64() * 1e3;
                            }
                            for s in summaries {
                                sum_loss += s.loss;
                                sum_tv += s.tv_component;
                                sum_ce += s.ce_component;
                                sum_el += s.expected_length;
                            }
                            backward_solospec_draft_from_dh_into_impl(
                                draft,
                                &fcache,
                                &act_abs_rows,
                                &d_act_h,
                                lora_cur,
                                keep_lora,
                                backend,
                                acc,
                                want_dx0,
                                prof.as_deref_mut(),
                            )?
                        }
                        _ => {
                            let t_hb = prof.as_ref().map(|_| std::time::Instant::now());
                            let mut d_logits_list = Vec::with_capacity(active_g.len());
                            for bi in 0..active_g.len() {
                                let sp_refs: Vec<&[(u32, f64)]> =
                                    sparse_per_item[bi].iter().map(Vec::as_slice).collect();
                                let loss_out = solospec_loss_and_grad_sparse(
                                    fcache.item_capped_logits(bi),
                                    &sp_refs,
                                    b,
                                    v,
                                    &active_lists[bi],
                                    &opts.loss_cfg,
                                )
                                .map_err(|e| anyhow::anyhow!("{e}"))?;
                                sum_loss += loss_out.loss;
                                sum_tv += loss_out.tv_component;
                                sum_ce += loss_out.ce_component;
                                sum_el += loss_out.expected_length;
                                d_logits_list.push(loss_out.d_logits);
                            }
                            let om = draft.cfg.output_multiplier;
                            let cap = draft.cfg.final_logit_softcapping;
                            let mut act_dst_rows = Vec::new();
                            let sum_n_act: usize = active_lists.iter().map(Vec::len).sum();
                            let mut d_act_logits = vec![0.0f64; sum_n_act * v];
                            let mut ai = 0usize;
                            for bi in 0..active_g.len() {
                                let base_t = fcache.offsets[bi];
                                for &pos in &active_lists[bi] {
                                    let abs_row = base_t + pos;
                                    let src = &d_logits_list[bi][pos * v..(pos + 1) * v];
                                    let cap_row = &fcache.capped_logits[abs_row * v..(abs_row + 1) * v];
                                    let dst = &mut d_act_logits[ai * v..(ai + 1) * v];
                                    for j in 0..v {
                                        let mut g = src[j];
                                        if g == 0.0 {
                                            continue;
                                        }
                                        if cap > 0.0 {
                                            let s = cap_row[j] / cap;
                                            g *= 1.0 - s * s;
                                        }
                                        dst[j] = g * om;
                                    }
                                    act_dst_rows.push(abs_row);
                                    ai += 1;
                                }
                            }
                            let mut d_act_h = vec![0.0f64; sum_n_act * draft.cfg.hidden_size];
                            draft.lm_head.matmul_add_dx_on(
                                &d_act_logits,
                                sum_n_act,
                                &mut d_act_h,
                                backend,
                            )?;
                            if let (Some(t0), Some(ref mut p)) = (t_hb, prof.as_deref_mut()) {
                                p.bwd_head_ms += t0.elapsed().as_secs_f64() * 1e3;
                            }
                            backward_solospec_draft_from_dh_into_impl(
                                draft,
                                &fcache,
                                &act_dst_rows,
                                &d_act_h,
                                lora_cur,
                                keep_lora,
                                backend,
                                acc,
                                want_dx0,
                                prof.as_deref_mut(),
                            )?
                        }
                    };
                    if let Some(ref mut p) = prof {
                        p.bwd_ms += t_bwd.elapsed().as_secs_f64() * 1e3;
                    }
                    if let (Some(f), Some(fc), Some(dx0), Some(ref mut fg_acc)) =
                        (fusion_cur, fusion_cache.as_ref(), dx0_opt.as_deref(), acc_fusion.as_mut())
                    {
                        let t_tfb = std::time::Instant::now();
                        match backend {
                            GlimmerBackend::Vulkan(vk)
                                if vk.has_train_param(&f.fc_down) && vk.has_train_param(&f.fc_up) =>
                            {
                                f.backward_vk(fc, dx0, fg_acc, vk)?;
                            }
                            _ => f.backward(fc, dx0, fg_acc),
                        }
                        if let Some(ref mut p) = prof {
                            p.tf_bwd_ms += t_tfb.elapsed().as_secs_f64() * 1e3;
                        }
                    }
                }
            }
        }
        Ok((sum_loss, sum_tv, sum_ce, sum_el, sum_acc, n_blk))
    };

    let eval_fn = |indices: &[usize], lora_cur: &GlimmerLora, fusion_cur: Option<&GlimmerTailFusion>| -> Result<Option<f64>> {
        if indices.is_empty() {
            return Ok(None);
        }
        let specs: Vec<(usize, usize, bool)> = indices
            .iter()
            .map(|&idx| (idx, opts.pos_offset, false))
            .collect();
        let (_, _, _, _, tot_acc, tot_blk) = run_rows_batched(&specs, lora_cur, fusion_cur, None, None, None)?;
        Ok(Some(tot_acc / tot_blk.max(1) as f64))
    };

    struct VkTrainClearGuard<'a>(&'a crate::glimmer::vk_mm::GlimmerVulkan);
    impl Drop for VkTrainClearGuard<'_> {
        fn drop(&mut self) {
            self.0.train_clear();
        }
    }
    let vk_train_guard: Option<VkTrainClearGuard<'_>> = match backend {
        GlimmerBackend::Vulkan(vk) if keep_lora.is_none() => {
            for ll in &lora.layers {
                for m in [
                    &ll.q, &ll.k, &ll.v, &ll.gate, &ll.o, &ll.ff_gate, &ll.ff_up, &ll.ff_down,
                ]
                .into_iter()
                .flatten()
                {
                    vk.register_train_param(&m.a)?;
                    vk.register_train_param(&m.b)?;
                }
            }
            if let Some(ref f) = fusion {
                vk.register_train_param(&f.fc_down)?;
                vk.register_train_param(&f.fc_up)?;
            }
            Some(VkTrainClearGuard(vk))
        }
        _ => None,
    };
    let vk_train_active = vk_train_guard.is_some();

    let sync_vk_weights = |lora_cur: &mut GlimmerLora,
                           fusion_cur: &mut Option<GlimmerTailFusion>|
     -> Result<()> {
        if let Some(ref g) = vk_train_guard {
            let mut slices: Vec<&mut [f32]> = Vec::new();
            for ll in &mut lora_cur.layers {
                for opt in [
                    &mut ll.q, &mut ll.k, &mut ll.v, &mut ll.gate, &mut ll.o,
                    &mut ll.ff_gate, &mut ll.ff_up, &mut ll.ff_down,
                ] {
                    if let Some(m) = opt {
                        slices.push(m.a.as_mut_slice());
                        slices.push(m.b.as_mut_slice());
                    }
                }
            }
            if let Some(ref mut f) = fusion_cur {
                slices.push(f.fc_down.as_mut_slice());
                slices.push(f.fc_up.as_mut_slice());
            }
            g.0.train_sync_to_host(&mut slices)?;
        }
        Ok(())
    };

    let initial_val_mean_acc = eval_fn(val_indices, &lora, fusion.as_ref())?;
    let mut initial_loss = 0.0f64;
    let mut initial_el = 0.0f64;
    let mut initial_mean_acc = 0.0f64;
    let mut final_loss = 0.0f64;
    let mut final_tv = 0.0f64;
    let mut final_ce = 0.0f64;
    let mut final_el = 0.0f64;
    let mut final_mean_acc = 0.0f64;
    let mut rng = ChaCha8Rng::seed_from_u64(opts.seed);
    let mut accum = GlimmerLoraGrads::zeros_like(&lora);
    let mut fusion_accum = fusion.as_ref().map(GlimmerTailFusion::zero_grad);

    for step in 1..=opts.steps {
        let t_step = std::time::Instant::now();
        let mut prof = (step == 1 || opts.profile_steps).then(StepProfile::default);
        if prof.is_some() {
            if let GlimmerBackend::Vulkan(vk) = backend {
                vk.reset_step_counters();
            }
        }
        if step > 1 {
            if vk_train_active {
                if let Some(ref mut fg) = fusion_accum {
                    fg.clear_small();
                }
            } else {
                accum.clear();
                if let Some(ref mut fg) = fusion_accum {
                    fg.clear();
                }
            }
        }
        let row_w = 1.0 / ((opts.grad_accum * opts.blocks_per_prompt) as f64);

        // Preserve exact RNG draw order across `grad_accum` prompts before running batched ticks.
        let mut step_specs = Vec::with_capacity(opts.grad_accum);
        for _ in 0..opts.grad_accum {
            let idx = train_indices[(rng.next_u64() as usize) % train_indices.len()];
            let off = if opts.random_pos_offset {
                let rmeta = &tcache.meta.rows[idx];
                let min_off = opts.pos_offset.min(rmeta.n_pos.saturating_sub(1));
                let span = rmeta.n_pos.saturating_sub(min_off).max(1);
                min_off + ((rng.next_u64() as usize) % span)
            } else {
                opts.pos_offset
            };
            let mask_anchor = opts.mask_anchor_prob > 0.0
                && ((rng.next_u64() as f64) / (u64::MAX as f64)) < opts.mask_anchor_prob;
            step_specs.push((idx, off, mask_anchor));
        }
        let (sum_loss, sum_tv, sum_ce, sum_el, sum_acc, blocks) = run_rows_batched(
            &step_specs,
            &lora,
            fusion.as_ref(),
            Some(&mut accum),
            fusion_accum.as_mut(),
            prof.as_mut(),
        )?;

        let t_adam = std::time::Instant::now();
        let lr_step = lr_at(step as u64 - 1, opts.lr, opts.warmup_steps, opts.steps as u64);
        let scfg = GlimmerSitConfig {
            lr: lr_step,
            grad_clip: opts.grad_clip,
            weight_decay: opts.weight_decay,
            ..Default::default()
        };
        if let Some(ref g) = vk_train_guard {
            let mut raw_norm_sq = g.0.train_grad_norm_sq()?;
            if let Some(ref fg) = fusion_accum {
                raw_norm_sq += fg.small_norm_sq();
            }
            let gnorm = raw_norm_sq.sqrt() * row_w;
            let clip_scale = if scfg.grad_clip > 0.0 && gnorm > scfg.grad_clip {
                scfg.grad_clip / gnorm
            } else {
                1.0
            };
            let eff_scale = row_w * clip_scale;
            g.0.train_adamw_step(
                scfg.lr,
                scfg.beta1,
                scfg.beta2,
                step as u64,
                scfg.eps,
                scfg.weight_decay,
                eff_scale,
            )?;
            if let (Some(ref mut f), Some(ref mut fopt), Some(ref fg)) =
                (&mut fusion, &mut fusion_opt, &fusion_accum)
            {
                fopt.apply_small_with_clip_scale(f, fg, &scfg, eff_scale);
            }
        } else {
            let mut raw_norm_sq = opt.grad_norm_sq(&accum);
            if let Some(ref fg) = fusion_accum {
                raw_norm_sq += fg.norm_sq();
            }
            let gnorm = raw_norm_sq.sqrt() * row_w;
            let clip_scale = if scfg.grad_clip > 0.0 && gnorm > scfg.grad_clip {
                scfg.grad_clip / gnorm
            } else {
                1.0
            };
            let eff_scale = row_w * clip_scale;
            opt.apply_with_clip_scale(&mut lora, &accum, &scfg, eff_scale);
            if let (Some(ref mut f), Some(ref mut fopt), Some(ref fg)) =
                (&mut fusion, &mut fusion_opt, &fusion_accum)
            {
                fopt.apply_with_clip_scale(f, fg, &scfg, eff_scale);
            }
        }
        if let Some(ref mut p) = prof {
            p.adamw_ms = t_adam.elapsed().as_secs_f64() * 1e3;
            let step_ms = t_step.elapsed().as_secs_f64() * 1e3;
            eprintln!(
                "glimmer-solospec-sit(profile) step={step} load={:.1}ms tf_fwd={:.1}ms fwd={:.1}ms carry={:.1}ms bwd={:.1}ms tf_bwd={:.1}ms adamw={:.1}ms total={step_ms:.1}ms",
                p.load_ms, p.tf_fwd_ms, p.fwd_ms, p.carry_ms, p.bwd_ms, p.tf_bwd_ms, p.adamw_ms
            );
            let vk_c = match backend {
                GlimmerBackend::Vulkan(vk) => Some(vk.take_step_counters()),
                _ => None,
            };
            if let Some(c) = vk_c {
                eprintln!(
                    "glimmer-solospec-sit(profile-sub) step={step} fwd(mm={:.1} head={:.1} attn={:.1} lora={:.1} norm={:.1}) bwd(mm={:.1} head={:.1} attn={:.1} lora={:.1} norm={:.1}) vk(disp={} w_up={} t={} cm={} cvt={:.1}ms carry_gpu={:.1}ms)",
                    p.fwd_mm_ms, p.fwd_head_ms, p.fwd_attn_ms, p.fwd_lora_ms, p.fwd_norm_ms,
                    p.bwd_mm_ms, p.bwd_head_ms, p.bwd_attn_ms, p.bwd_lora_ms, p.bwd_norm_ms,
                    c.dispatches, c.weight_uploads, c.last_t, u8::from(c.cm_active), c.cvt_ms, c.carry_gpu_ms
                );
            } else {
                eprintln!(
                    "glimmer-solospec-sit(profile-sub) step={step} fwd(mm={:.1} head={:.1} attn={:.1} lora={:.1} norm={:.1}) bwd(mm={:.1} head={:.1} attn={:.1} lora={:.1} norm={:.1})",
                    p.fwd_mm_ms, p.fwd_head_ms, p.fwd_attn_ms, p.fwd_lora_ms, p.fwd_norm_ms,
                    p.bwd_mm_ms, p.bwd_head_ms, p.bwd_attn_ms, p.bwd_lora_ms, p.bwd_norm_ms
                );
            }
        }

        let denom = blocks.max(1) as f64;
        final_loss = sum_loss / denom;
        final_tv = sum_tv / denom;
        final_ce = sum_ce / denom;
        final_el = sum_el / denom;
        final_mean_acc = sum_acc / denom;
        if step == 1 {
            initial_loss = final_loss;
            initial_el = final_el;
            initial_mean_acc = final_mean_acc;
        }
        eprintln!(
            "glimmer-solospec-sit(cached) step={step}/{} lr={lr_step:.2e} loss={final_loss:.4} tv={final_tv:.4} ce={final_ce:.4} el={final_el:.2} acc={final_mean_acc:.2}",
            opts.steps
        );
        if opts.save_every > 0 && step % opts.save_every == 0 {
            if let Some(dir) = out_peft {
                sync_vk_weights(&mut lora, &mut fusion)?;
                std::fs::create_dir_all(dir)?;
                let ckpt = dir.join(format!("ckpt-step-{step}.safetensors"));
                save_lora_safetensors(&lora, &ckpt)?;
                if let Some(ref f) = fusion {
                    f.save_safetensors(&sibling_fusion_path(&ckpt))?;
                }
            }
        }
    }

    sync_vk_weights(&mut lora, &mut fusion)?;
    let final_val_mean_acc = eval_fn(val_indices, &lora, fusion.as_ref())?;
    drop(vk_train_guard);
    let (export_lora, spec_cfg, rep) = finalize_and_export_solospec_with_fusion(
        lora,
        fusion.as_ref(),
        spec_cfg,
        opts,
        out_peft,
        out_gguf,
        base_label,
        if fusion.is_some() { "tail_fusion_cache" } else { "teacher_cache" },
        train_indices.len(),
        val_indices.len(),
        initial_loss,
        final_loss,
        final_tv,
        final_ce,
        initial_el,
        final_el,
        initial_mean_acc,
        final_mean_acc,
        initial_val_mean_acc,
        final_val_mean_acc,
    )?;
    Ok((export_lora, fusion, spec_cfg, rep))
}

#[allow(clippy::too_many_arguments)]
fn finalize_and_export_solospec(
    lora: GlimmerLora,
    spec_cfg: GlimmerSoloSpecConfig,
    opts: &GlimmerSoloSpecSitOpts,
    out_peft: Option<&Path>,
    out_gguf: Option<&Path>,
    base_label: &str,
    mode: &str,
    train_rows: usize,
    val_rows: usize,
    initial_loss: f64,
    final_loss: f64,
    final_tv: f64,
    final_ce: f64,
    initial_el: f64,
    final_el: f64,
    initial_mean_acc: f64,
    final_mean_acc: f64,
    initial_val_mean_acc: Option<f64>,
    final_val_mean_acc: Option<f64>,
) -> Result<(GlimmerLora, GlimmerSoloSpecConfig, GlimmerSoloSpecReport)> {
    finalize_and_export_solospec_with_fusion(
        lora,
        None,
        spec_cfg,
        opts,
        out_peft,
        out_gguf,
        base_label,
        mode,
        train_rows,
        val_rows,
        initial_loss,
        final_loss,
        final_tv,
        final_ce,
        initial_el,
        final_el,
        initial_mean_acc,
        final_mean_acc,
        initial_val_mean_acc,
        final_val_mean_acc,
    )
}

#[allow(clippy::too_many_arguments)]
fn finalize_and_export_solospec_with_fusion(
    lora: GlimmerLora,
    fusion: Option<&GlimmerTailFusion>,
    mut spec_cfg: GlimmerSoloSpecConfig,
    opts: &GlimmerSoloSpecSitOpts,
    out_peft: Option<&Path>,
    out_gguf: Option<&Path>,
    base_label: &str,
    mode: &str,
    train_rows: usize,
    val_rows: usize,
    initial_loss: f64,
    final_loss: f64,
    final_tv: f64,
    final_ce: f64,
    initial_el: f64,
    final_el: f64,
    initial_mean_acc: f64,
    final_mean_acc: f64,
    initial_val_mean_acc: Option<f64>,
    final_val_mean_acc: Option<f64>,
) -> Result<(GlimmerLora, GlimmerSoloSpecConfig, GlimmerSoloSpecReport)> {
    let (export_lora, mean_energy) = if opts.deploy_rank < opts.rank {
        let (compressed, reps) =
            compress_glimmer_lora_svd(&lora, opts.deploy_rank, opts.deploy_alpha as f64)?;
        let mean_e = reps.iter().map(|r| r.retained_energy_ratio).sum::<f64>()
            / (reps.len().max(1) as f64);
        spec_cfg.lora_rank = opts.deploy_rank;
        spec_cfg.lora_rank_deploy = opts.deploy_rank;
        spec_cfg.lora_alpha = opts.deploy_alpha;
        (compressed, Some(mean_e))
    } else {
        (lora, None)
    };

    if let Some(dir) = out_peft {
        export_glimmer_solospec_peft_with_fusion(&export_lora, fusion, &spec_cfg, dir, base_label)?;
    }
    let gguf_sha = match out_gguf {
        Some(path) => Some(export_glimmer_solospec_gguf_with_fusion(&export_lora, fusion, &spec_cfg, path)?),
        None => None,
    };

    let sites: usize = export_lora
        .layers
        .iter()
        .map(|l| {
            [&l.q, &l.k, &l.v, &l.gate, &l.o, &l.ff_gate, &l.ff_up, &l.ff_down]
                .into_iter()
                .filter(|m| m.is_some())
                .count()
        })
        .sum();
    let report = GlimmerSoloSpecReport {
        ok: true,
        verb: "glimmer-solospec-sit".into(),
        mode: mode.into(),
        draft_layers: spec_cfg.draft_layer_ids.clone(),
        sites,
        train_rows,
        val_rows,
        steps: opts.steps,
        initial_loss,
        final_loss,
        final_tv,
        final_ce,
        initial_expected_length: initial_el,
        final_expected_length: final_el,
        initial_mean_acc,
        final_mean_acc,
        initial_val_mean_acc,
        final_val_mean_acc,
        rank_train: opts.rank,
        rank_deploy: opts.deploy_rank,
        svd_mean_retained_energy: mean_energy,
        out_peft: out_peft.map(|p| p.display().to_string()),
        out_gguf: out_gguf.map(|p| p.display().to_string()),
        out_gguf_sha256: gguf_sha,
    };
    Ok((export_lora, spec_cfg, report))
}

fn argmax_f64(row: &[f64]) -> usize {
    let mut best_i = 0usize;
    let mut best_v = f64::NEG_INFINITY;
    for (i, &v) in row.iter().enumerate() {
        if v > best_v {
            best_v = v;
            best_i = i;
        }
    }
    best_i
}

/// CLI options for `glimmer-solospec-cache`.
#[derive(clap::Args)]
pub struct GlimmerSolospecCacheCli {
    #[arg(long)]
    pub model_dir: PathBuf,
    #[arg(long)]
    pub rows: PathBuf,
    /// Draft layer subset (e.g. `0,3,7,11,15,19,23,27,31,35,39,43,47,49,50,51`, `48-51`, or `all`)
    #[arg(long, default_value = "all")]
    pub draft_layers: String,
    /// Optional verifier hidden-state tap layers for House Tail Hidden-Fusion SoloSpec (e.g. `9,19,29,39,47`)
    #[arg(long)]
    pub tap_layers: Option<String>,
    #[arg(long, default_value_t = 64)]
    pub top_k: usize,
    #[arg(long)]
    pub max_turn_tokens: Option<usize>,
    #[arg(long)]
    pub max_rows: Option<usize>,
    #[arg(long)]
    pub keep_lora: Option<PathBuf>,
    #[arg(long, default_value_t = 16.0)]
    pub keep_alpha: f64,
    #[arg(long)]
    pub out_dir: PathBuf,
    /// Compute backend: `metal` (default on macOS), `vulkan`/`vk`, or `cpu` (default elsewhere)
    #[arg(long, default_value = if cfg!(target_os = "macos") { "metal" } else { "cpu" })]
    pub device: String,
}

/// CLI options for `glimmer-solospec-sit`.
#[derive(clap::Args)]
pub struct GlimmerSolospecSitCli {
    #[arg(long)]
    pub model_dir: PathBuf,
    #[arg(long)]
    pub rows: Option<PathBuf>,
    /// Single teacher cache dir, parent dir of shard subdirs, or comma-separated shard dirs
    #[arg(long)]
    pub teacher_cache: Option<PathBuf>,
    #[arg(long, default_value = "all")]
    pub draft_layers: String,
    /// Enable House Tail Hidden-Fusion SoloSpec (taps verifier hidden states into tail layers; defaults to all 8 LoRA targets)
    #[arg(long, default_value_t = false)]
    pub tail_fusion: bool,
    /// Verifier residual tap layers (e.g. `9,19,29,39,47`; defaults to cached `tap_layer_ids` when `--tail-fusion` is set)
    #[arg(long)]
    pub tap_layers: Option<String>,
    /// Bottleneck dimension `R` for `GlimmerTailFusion` (`[K*D -> R -> D]`)
    #[arg(long, default_value_t = 1024)]
    pub fusion_dim: usize,
    /// Train all 8 attention + MLP LoRA projections instead of attention-only
    #[arg(long, default_value_t = false)]
    pub all_targets: bool,
    #[arg(long, default_value_t = DEFAULT_SOLOSPEC_BLOCK_SIZE)]
    pub block_size: usize,
    #[arg(long, default_value_t = DEFAULT_SOLOSPEC_VERIFY_NODES)]
    pub verify_nodes: usize,
    #[arg(long, default_value_t = DEFAULT_MUSE_MASK_TOKEN_ID)]
    pub mask_token_id: u32,
    #[arg(long, default_value_t = DEFAULT_SOLOSPEC_CARRY_TOP_K)]
    pub carry_top_k: usize,
    /// Carry source for subsequent draft blocks: `on-policy` (drafter's own top-K, default) or `oracle` (legacy teacher top-K)
    #[arg(long, default_value = "on-policy")]
    pub carry_mode: String,
    #[arg(long, default_value = "tv_ce")]
    pub loss_kind: String,
    #[arg(long, default_value_t = DEFAULT_LAMBDA_TV)]
    pub lambda_tv: f64,
    #[arg(long, default_value_t = DEFAULT_LAMBDA_CE)]
    pub lambda_ce: f64,
    #[arg(long, default_value_t = 0.0)]
    pub gamma: f64,
    /// Cross-entropy target mode: `hard` (argmax token) or `soft` (full top-K teacher dist)
    #[arg(long, default_value = "hard")]
    pub ce_mode: String,
    #[arg(long, default_value_t = 64)]
    pub rank: usize,
    #[arg(long)]
    pub deploy_rank: Option<usize>,
    #[arg(long, default_value_t = 64)]
    pub alpha: u32,
    #[arg(long)]
    pub deploy_alpha: Option<u32>,
    #[arg(long, default_value_t = 100)]
    pub steps: usize,
    #[arg(long, default_value_t = 3e-4)]
    pub lr: f64,
    #[arg(long, default_value_t = 8)]
    pub warmup_steps: u64,
    #[arg(long, default_value_t = 4)]
    pub grad_accum: usize,
    #[arg(long, default_value_t = 4)]
    pub blocks_per_prompt: usize,
    #[arg(long, default_value_t = 1.0)]
    pub grad_clip: f64,
    #[arg(long, default_value_t = 0.0)]
    pub weight_decay: f64,
    #[arg(long, default_value_t = 0.1)]
    pub val_frac: f64,
    #[arg(long, default_value_t = 0)]
    pub save_every: usize,
    /// Print per-phase timing breakdown (`load/tf_fwd/fwd/carry/bwd/tf_bwd/adamw`) on every step (step 1 always prints)
    #[arg(long, default_value_t = false)]
    pub profile_steps: bool,
    /// Active position set: `prefix` `(0..raw_acc+1)` or `all` `(0..eval_b)`
    #[arg(long, default_value = "prefix")]
    pub active_mode: String,
    /// Starting offset from `p0` (e.g. `6` skips `<|eot|><|start|>assistant to=...<|message|>`)
    #[arg(long, default_value_t = 0)]
    pub pos_offset: usize,
    /// Uniformly sample starting offset inside `[pos_offset .. n_pos)` per block
    #[arg(long, default_value_t = false)]
    pub random_pos_offset: bool,
    /// Probability in `[0, 1]` of replacing anchor `j = 0` with `mask_token_id` (carried-in-verify training)
    #[arg(long, default_value_t = 0.0)]
    pub mask_anchor_prob: f64,
    /// Resume from an existing PEFT directory or raw `.safetensors` checkpoint
    #[arg(long)]
    pub resume: Option<PathBuf>,
    #[arg(long)]
    pub keep_lora: Option<PathBuf>,
    #[arg(long, default_value_t = 16.0)]
    pub keep_alpha: f64,
    #[arg(long)]
    pub out_peft: Option<PathBuf>,
    #[arg(long)]
    pub out_gguf: Option<PathBuf>,
    /// Compute backend: `metal` (default on macOS), `vulkan`/`vk`, or `cpu` (default elsewhere)
    #[arg(long, default_value = if cfg!(target_os = "macos") { "metal" } else { "cpu" })]
    pub device: String,
    #[arg(long, default_value_t = 42)]
    pub seed: u64,
}

/// CLI options for `glimmer-solospec-probe` (offline parity, per-depth CE/TV/top-1/top-8, and checkpoint audit).
#[derive(clap::Args)]
pub struct GlimmerSolospecProbeCli {
    #[arg(long)]
    pub model_dir: PathBuf,
    #[arg(long)]
    pub teacher_cache: PathBuf,
    /// PEFT dir, `.safetensors` checkpoint, or `"zero"` for unadapted draft body baseline
    #[arg(long, default_value = "zero")]
    pub adapter: String,
    #[arg(long, default_value = "all")]
    pub draft_layers: String,
    /// Enable House Tail Hidden-Fusion SoloSpec (taps verifier hidden states into tail layers; defaults to all 8 LoRA targets)
    #[arg(long, default_value_t = false)]
    pub tail_fusion: bool,
    /// Verifier residual tap layers (e.g. `9,19,29,39,47`; defaults to cached `tap_layer_ids` when `--tail-fusion` is set)
    #[arg(long)]
    pub tap_layers: Option<String>,
    /// Bottleneck dimension `R` for `GlimmerTailFusion` (`[K*D -> R -> D]`)
    #[arg(long, default_value_t = 1024)]
    pub fusion_dim: usize,
    /// Train all 8 attention + MLP LoRA projections instead of attention-only
    #[arg(long, default_value_t = false)]
    pub all_targets: bool,
    #[arg(long, default_value_t = DEFAULT_SOLOSPEC_BLOCK_SIZE)]
    pub block_size: usize,
    #[arg(long, default_value_t = DEFAULT_MUSE_MASK_TOKEN_ID)]
    pub mask_token_id: u32,
    #[arg(long, default_value_t = 64.0)]
    pub alpha: f64,
    #[arg(long, default_value_t = 0.1)]
    pub val_frac: f64,
    #[arg(long, default_value_t = 42)]
    pub seed: u64,
    /// Split to evaluate: `val`, `train`, or `all`
    #[arg(long, default_value = "val")]
    pub split: String,
    /// Offset from `p0` (`0` = `<|eot|>`, `6` = content start)
    #[arg(long, default_value_t = 0)]
    pub pos_offset: usize,
    /// Replace anchor `j = 0` with `mask_token_id` (emulates carried-in-verify `[MASK_0..MASK_{B-1}]`)
    #[arg(long, default_value_t = false)]
    pub mask_anchor: bool,
    /// Optional single row index in `meta.json` to dump per-depth top-1/top-8 predictions
    #[arg(long)]
    pub dump_row: Option<usize>,
    #[arg(long)]
    pub keep_lora: Option<PathBuf>,
    #[arg(long, default_value_t = 16.0)]
    pub keep_alpha: f64,
    /// Compute backend: `metal` (default on macOS), `vulkan`/`vk`, or `cpu` (default elsewhere)
    #[arg(long, default_value = if cfg!(target_os = "macos") { "metal" } else { "cpu" })]
    pub device: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ProbeRowDump {
    pub row_index: usize,
    pub pos: usize,
    pub bonus_token: u32,
    pub raw_acc: usize,
    pub slots: Vec<ProbeSlotDump>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ProbeSlotDump {
    pub j: usize,
    pub draft_top1: u32,
    pub draft_top1_prob: f64,
    pub draft_top8: Vec<u32>,
    pub teacher_top1: u32,
    pub teacher_top1_prob: f64,
    pub in_top1: bool,
    pub in_top8: bool,
    pub tv: f64,
    pub ce: f64,
}

/// Evaluate per-depth SoloSpec accuracy/TV/CE/top-8 coverage over a teacher cache without training.
#[allow(clippy::too_many_arguments)]
pub fn probe_solospec_teacher_cache(
    draft: &GlimmerDraftBody,
    tcache: &GlimmerTeacherCache,
    indices: &[usize],
    lora: Option<&GlimmerLora>,
    keep_lora: Option<&GlimmerLora>,
    block_size: usize,
    mask_token_id: u32,
    pos_offset: usize,
    mask_anchor: bool,
    dump_row: Option<usize>,
    backend: GlimmerBackend<'_>,
) -> Result<serde_json::Value> {
    probe_solospec_teacher_cache_with_fusion(
        draft,
        tcache,
        indices,
        lora,
        None,
        keep_lora,
        block_size,
        mask_token_id,
        pos_offset,
        mask_anchor,
        dump_row,
        backend,
    )
}

/// Evaluate per-depth SoloSpec accuracy/TV/CE/top-8 coverage with optional `GlimmerTailFusion`.
#[allow(clippy::too_many_arguments)]
pub fn probe_solospec_teacher_cache_with_fusion(
    draft: &GlimmerDraftBody,
    tcache: &GlimmerTeacherCache,
    indices: &[usize],
    lora: Option<&GlimmerLora>,
    fusion: Option<&GlimmerTailFusion>,
    keep_lora: Option<&GlimmerLora>,
    block_size: usize,
    mask_token_id: u32,
    pos_offset: usize,
    mask_anchor: bool,
    dump_row: Option<usize>,
    backend: GlimmerBackend<'_>,
) -> Result<serde_json::Value> {
    let v = draft.cfg.vocab_size;
    let b = block_size;
    let k_top = tcache.meta.top_k;
    let loss_cfg = SoloSpecLossConfig::tv_ce();

    let mut top1_hits = vec![0usize; b];
    let mut top8_hits = vec![0usize; b];
    let mut ce_sums = vec![0.0f64; b];
    let mut tv_sums = vec![0.0f64; b];
    let mut slot_counts = vec![0usize; b];
    let mut total_acc = 0.0f64;
    let mut total_el = 0.0f64;
    let mut dumps: Vec<ProbeRowDump> = Vec::new();

    for &idx in indices {
        let rmeta = &tcache.meta.rows[idx];
        let end_pos = rmeta.p0 + rmeta.n_pos;
        let pos = (rmeta.p0 + pos_offset).min(end_pos.saturating_sub(1));
        let prefix_kv = tcache.load_row_kv_prefix(rmeta.row_index, pos)?;
        let (topk_ids, topk_probs) = tcache.load_row_topk(rmeta.row_index)?;
        let eval_b = (end_pos - pos).min(b);
        let bonus_token = if mask_anchor {
            mask_token_id
        } else {
            rmeta.ids[pos]
        };
        let mut embeds = build_glimmer_draft_canvas(
            &draft.cfg,
            &draft.embed_tokens,
            bonus_token,
            0,
            b,
            mask_token_id,
            &[],
        )?;
        if let Some(f) = fusion {
            let tv = if pos > 0 {
                tcache.load_row_htap_vec(rmeta.row_index, pos - 1)?
            } else {
                vec![0.0f64; f.in_dim()]
            };
            let (mut fused, _) = f.forward_batch(&[embeds], &[tv], b)?;
            embeds = fused.pop().unwrap();
        }
        let fcache = forward_solospec_draft(
            draft,
            Some(&prefix_kv),
            pos,
            &embeds,
            b,
            BlockMaskMode::BidirectionalBlock,
            lora,
            keep_lora,
            backend,
        )?;
        let mut draft_tokens = Vec::with_capacity(eval_b);
        let mut teacher_tokens = Vec::with_capacity(eval_b);
        let mut slot_dumps = Vec::new();
        let want_dump = dump_row == Some(rmeta.row_index);
        let mut el = 0.0f64;
        let mut prod = 1.0f64;

        for j in 0..eval_b {
            let row_l = &fcache.capped_logits[j * v..(j + 1) * v];
            let (q_probs, log_q) = softmax_and_log_softmax(row_l)
                .map_err(|e| anyhow::anyhow!("{e}"))?;
            let top8 = TopKCarry::from_probs(&q_probs, 8)?;
            let d_top1 = top8.entries[0].0;
            let d_top1_p = top8.entries[0].1;
            let d_top8_ids: Vec<u32> = top8.entries.iter().map(|&(id, _)| id).collect();
            draft_tokens.push(d_top1);

            let t_idx = (pos - rmeta.p0) + j;
            let id_slice = &topk_ids[t_idx * k_top..(t_idx + 1) * k_top];
            let pr_slice = &topk_probs[t_idx * k_top..(t_idx + 1) * k_top];
            let t_top1 = id_slice[0];
            let t_top1_p = pr_slice[0] as f64;
            teacher_tokens.push(t_top1);

            let mut p_row = vec![0.0f64; v];
            for (&tid, &pr) in id_slice.iter().zip(pr_slice) {
                p_row[tid as usize] += pr as f64;
            }
            let tv = crate::loss::total_variation(&p_row, &q_probs);
            let ce = -log_q[t_top1 as usize];
            let in1 = d_top1 == t_top1;
            let in8 = d_top8_ids.contains(&t_top1);
            top1_hits[j] += usize::from(in1);
            top8_hits[j] += usize::from(in8);
            ce_sums[j] += ce;
            tv_sums[j] += tv;
            slot_counts[j] += 1;
            prod *= (1.0 - tv).clamp(0.0, 1.0);
            el += prod;

            if want_dump {
                slot_dumps.push(ProbeSlotDump {
                    j,
                    draft_top1: d_top1,
                    draft_top1_prob: d_top1_p,
                    draft_top8: d_top8_ids,
                    teacher_top1: t_top1,
                    teacher_top1_prob: t_top1_p,
                    in_top1: in1,
                    in_top8: in8,
                    tv,
                    ce,
                });
            }
        }
        let raw_acc = accepted_prefix_len(&draft_tokens, &teacher_tokens)
            .map_err(|e| anyhow::anyhow!("{e}"))?;
        total_acc += raw_acc as f64;
        total_el += el;
        let _ = &loss_cfg;
        if want_dump {
            dumps.push(ProbeRowDump {
                row_index: rmeta.row_index,
                pos,
                bonus_token,
                raw_acc,
                slots: slot_dumps,
            });
        }
    }

    let n_rows = indices.len().max(1) as f64;
    let top1_by_depth: Vec<f64> = (0..b)
        .map(|j| top1_hits[j] as f64 / slot_counts[j].max(1) as f64)
        .collect();
    let top8_by_depth: Vec<f64> = (0..b)
        .map(|j| top8_hits[j] as f64 / slot_counts[j].max(1) as f64)
        .collect();
    let ce_by_depth: Vec<f64> = (0..b)
        .map(|j| ce_sums[j] / slot_counts[j].max(1) as f64)
        .collect();
    let tv_by_depth: Vec<f64> = (0..b)
        .map(|j| tv_sums[j] / slot_counts[j].max(1) as f64)
        .collect();
    let tot_slots: usize = slot_counts.iter().sum();
    let mean_ce = ce_sums.iter().sum::<f64>() / tot_slots.max(1) as f64;
    let mean_tv = tv_sums.iter().sum::<f64>() / tot_slots.max(1) as f64;

    Ok(serde_json::json!({
        "ok": true,
        "verb": "glimmer-solospec-probe",
        "rows_evaluated": indices.len(),
        "pos_offset": pos_offset,
        "draft_layers": draft.draft_layer_ids,
        "mean_acc": total_acc / n_rows,
        "mean_expected_length": total_el / n_rows,
        "mean_ce": mean_ce,
        "mean_tv": mean_tv,
        "top1_by_depth": top1_by_depth,
        "top8_by_depth": top8_by_depth,
        "ce_by_depth": ce_by_depth,
        "tv_by_depth": tv_by_depth,
        "dump": dumps,
    }))
}

/// CLI options for `glimmer-solospec-compress`.
#[derive(clap::Args)]
pub struct GlimmerSolospecCompressCli {
    #[arg(long)]
    pub model_config: PathBuf,
    #[arg(long)]
    pub in_peft: PathBuf,
    #[arg(long)]
    pub deploy_rank: usize,
    #[arg(long)]
    pub deploy_alpha: Option<u32>,
    #[arg(long)]
    pub out_peft: Option<PathBuf>,
    #[arg(long)]
    pub out_gguf: Option<PathBuf>,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::glimmer::body::GlimmerBody;

    #[test]
    fn causal_solospec_draft_matches_full_body_logits_exactly() {
        let cfg = GlimmerConfig::tiny();
        let body = GlimmerBody::random_seeded(cfg.clone(), 101);
        let mut lora = GlimmerLora::init(&cfg, 2, 4.0, &GlimmerLoraTargets::attn_only(), 7);
        let mut rng = ChaCha8Rng::seed_from_u64(88);
        lora.for_each_mut(|m| {
            for b in &mut m.b {
                *b = (rng.next_u32() as f32 / u32::MAX as f32 * 2.0 - 1.0) * 0.05;
            }
        });
        let tokens = [1u32, 7, 13, 19, 25, 31];
        let full_logits = body.forward_logits(&tokens, Some(&lora)).unwrap();

        let p = 3usize;
        let (vcache, _) = prefill_verifier_cache(&body, &tokens[..p], Some(&lora), GlimmerBackend::Cpu).unwrap();
        let all_layers: Vec<usize> = (0..cfg.num_hidden_layers).collect();
        let draft = GlimmerDraftBody::from_body(&body, &all_layers).unwrap();

        let h0_full = forward_embed_norm(&cfg, &body.embed_tokens, &tokens).unwrap();
        let block_embeds = h0_full[p * cfg.hidden_size..].to_vec();
        let fcache = forward_solospec_draft(
            &draft,
            Some(&vcache.layers),
            p,
            &block_embeds,
            tokens.len() - p,
            BlockMaskMode::Causal,
            Some(&lora),
            None,
            GlimmerBackend::Cpu,
        )
        .unwrap();

        let v = cfg.vocab_size;
        let max_err = full_logits[p * v..]
            .iter()
            .zip(fcache.capped_logits())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f64, f64::max);
        assert!(max_err < 1e-12, "causal draft mismatch max_err={max_err:.3e}");
    }

    #[test]
    fn bidirectional_block_mask_attends_to_future_block_tokens_not_future_prefix() {
        let cfg = GlimmerConfig::tiny();
        let body = GlimmerBody::random_seeded(cfg.clone(), 202);
        let prefix = [1u32, 5, 9];
        let (vcache, _) = prefill_verifier_cache(&body, &prefix, None, GlimmerBackend::Cpu).unwrap();
        let draft_layers = vec![0, 2, 3];
        let draft = GlimmerDraftBody::from_body(&body, &draft_layers).unwrap();

        let e1 = build_glimmer_draft_canvas(&cfg, &body.embed_tokens, 11, 0, 4, 0, &[]).unwrap();
        let mut e2 = e1.clone();
        // Perturb the LAST draft block token (j=3) only.
        for c in 0..cfg.hidden_size {
            e2[3 * cfg.hidden_size + c] += 0.5;
        }
        let fc_causal_1 = forward_solospec_draft(
            &draft,
            Some(&vcache.layers),
            prefix.len(),
            &e1,
            4,
            BlockMaskMode::Causal,
            None,
            None,
            GlimmerBackend::Cpu,
        )
        .unwrap();
        let fc_causal_2 = forward_solospec_draft(
            &draft,
            Some(&vcache.layers),
            prefix.len(),
            &e2,
            4,
            BlockMaskMode::Causal,
            None,
            None,
            GlimmerBackend::Cpu,
        )
        .unwrap();
        let v = cfg.vocab_size;
        let causal_diff_j0 = fc_causal_1.capped_logits()[0..v]
            .iter()
            .zip(&fc_causal_2.capped_logits()[0..v])
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f64, f64::max);
        assert!(causal_diff_j0 < 1e-12, "causal j=0 must ignore j=3");

        let fc_bidir_1 = forward_solospec_draft(
            &draft,
            Some(&vcache.layers),
            prefix.len(),
            &e1,
            4,
            BlockMaskMode::BidirectionalBlock,
            None,
            None,
            GlimmerBackend::Cpu,
        )
        .unwrap();
        let fc_bidir_2 = forward_solospec_draft(
            &draft,
            Some(&vcache.layers),
            prefix.len(),
            &e2,
            4,
            BlockMaskMode::BidirectionalBlock,
            None,
            None,
            GlimmerBackend::Cpu,
        )
        .unwrap();
        let bidir_diff_j0 = fc_bidir_1.capped_logits()[0..v]
            .iter()
            .zip(&fc_bidir_2.capped_logits()[0..v])
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f64, f64::max);
        assert!(bidir_diff_j0 > 1e-3, "bidir j=0 must attend to j=3 (diff={bidir_diff_j0})");
    }

    #[test]
    fn analytical_solospec_draft_grads_match_finite_diff_across_all_5_targets() {
        let cfg = GlimmerConfig::tiny();
        let body = GlimmerBody::random_seeded(cfg.clone(), 303);
        let draft_layers = vec![0, 3]; // 1 Sliding+RoPE, 1 Full+NoPE
        let draft = GlimmerDraftBody::from_body(&body, &draft_layers).unwrap();
        let mut lora = GlimmerLora::init_draft_layers(
            &cfg,
            &draft_layers,
            2,
            4.0,
            &GlimmerLoraTargets::attn_only(),
            17,
        );
        let mut rng = ChaCha8Rng::seed_from_u64(99);
        lora.for_each_mut(|m| {
            for b in &mut m.b {
                *b = (rng.next_u32() as f32 / u32::MAX as f32 * 2.0 - 1.0) * 0.05;
            }
        });

        let prefix = [1u32, 7, 13];
        let (vcache, _) = prefill_verifier_cache(&body, &prefix, None, GlimmerBackend::Cpu).unwrap();
        let carry = vec![TopKCarry {
            entries: vec![(11, 0.7), (15, 0.3)],
        }];
        let b = 4usize;
        let v = cfg.vocab_size;
        let embeds = build_glimmer_draft_canvas(&cfg, &body.embed_tokens, 5, 1, b, 0, &carry).unwrap();
        let active = vec![0usize, 1, 2];

        // Build fixed target distributions.
        let mut verifier_probs = vec![0.0f64; b * v];
        for j in 0..b {
            let mut sum = 0.0;
            for k in 0..v {
                let val = (((j * 13 + k * 7) % 19) + 1) as f64;
                verifier_probs[j * v + k] = val;
                sum += val;
            }
            for k in 0..v {
                verifier_probs[j * v + k] /= sum;
            }
        }
        let loss_cfg = SoloSpecLossConfig::tv_ce();

        let eval_loss = |cand: &GlimmerLora| -> f64 {
            let fc = forward_solospec_draft(
                &draft,
                Some(&vcache.layers),
                prefix.len(),
                &embeds,
                b,
                BlockMaskMode::BidirectionalBlock,
                Some(cand),
                None,
                GlimmerBackend::Cpu,
            )
            .unwrap();
            solospec_loss_and_grad(fc.capped_logits(), &verifier_probs, b, v, &active, &loss_cfg)
                .unwrap()
                .loss
        };

        let fc = forward_solospec_draft(
            &draft,
            Some(&vcache.layers),
            prefix.len(),
            &embeds,
            b,
            BlockMaskMode::BidirectionalBlock,
            Some(&lora),
            None,
            GlimmerBackend::Cpu,
        )
        .unwrap();
        let loss_out = solospec_loss_and_grad(
            fc.capped_logits(),
            &verifier_probs,
            b,
            v,
            &active,
            &loss_cfg,
        )
        .unwrap();
        let grads = backward_solospec_draft(
            &draft,
            &fc,
            &loss_out.d_logits,
            &active,
            &lora,
            None,
            GlimmerBackend::Cpu,
        )
        .unwrap();

        let eps = 1e-4f32;
        fn pick_lora_weight<'a>(
            x: &'a mut GlimmerLora,
            layer: usize,
            proj: &str,
            is_b: bool,
            idx: usize,
        ) -> &'a mut f32 {
            let ll = &mut x.layers[layer];
            let m = match proj {
                "q" => ll.q.as_mut().unwrap(),
                "k" => ll.k.as_mut().unwrap(),
                "v" => ll.v.as_mut().unwrap(),
                "gate" => ll.gate.as_mut().unwrap(),
                "o" => ll.o.as_mut().unwrap(),
                _ => unreachable!(),
            };
            if is_b { &mut m.b[idx] } else { &mut m.a[idx] }
        }
        for &layer in &draft_layers {
            let lg = &grads.layers[layer];
            for (proj, og) in [
                ("q", &lg.q),
                ("k", &lg.k),
                ("v", &lg.v),
                ("gate", &lg.gate),
                ("o", &lg.o),
            ] {
                let g = og.as_ref().unwrap();
                for is_b in [false, true] {
                    let idx = 3usize;
                    let ag = if is_b { g.b[idx] } else { g.a[idx] };
                    let mut lp = lora.clone();
                    let mut lm = lora.clone();
                    *pick_lora_weight(&mut lp, layer, proj, is_b, idx) += eps;
                    *pick_lora_weight(&mut lm, layer, proj, is_b, idx) -= eps;
                    let fd = (eval_loss(&lp) - eval_loss(&lm)) / (2.0 * eps as f64);
                    let denom = ag.abs().max(fd.abs()).max(1e-4);
                    let rel = (ag - fd).abs() / denom;
                    assert!(
                        rel < 2e-2,
                        "solospec grad mismatch layer={layer} proj={proj} is_b={is_b}: analytical={ag:.6e} fd={fd:.6e} rel={rel:.4}"
                    );
                }
            }
        }
    }

    #[test]
    fn synthetic_solospec_sit_drops_loss_compresses_svd_and_exports_peft_and_gguf() {
        let cfg = GlimmerConfig::tiny();
        let body = GlimmerBody::random_seeded(cfg.clone(), 404);
        let rows = vec![
            GlimmerSitRow {
                ids: vec![1, 5, 9, 13, 17, 21, 25, 29, 33, 37],
                loss_mask: vec![false, false, true, true, true, true, true, true, true, false],
            },
            GlimmerSitRow {
                ids: vec![1, 6, 10, 14, 18, 22, 26, 30, 34, 38],
                loss_mask: vec![false, false, true, true, true, true, true, true, true, false],
            },
        ];

        let tmp = tempfile::tempdir().unwrap();
        let peft_dir = tmp.path().join("peft");
        let gguf_path = tmp.path().join("adapter.gguf");

        let opts = GlimmerSoloSpecSitOpts {
            block_size: 4,
            verify_nodes: 4,
            mask_token_id: 0,
            carry_top_k: 4,
            carry_mode: SoloSpecCarryMode::OnPolicy,
            loss_cfg: SoloSpecLossConfig::tv_ce(),
            active_mode: SoloSpecActiveMode::Prefix,
            pos_offset: 0,
            random_pos_offset: false,
            mask_anchor_prob: 0.0,
            rank: 4,
            deploy_rank: 2,
            alpha: 8,
            deploy_alpha: 4,
            draft_layer_ids: vec![0, 3],
            tap_layers: Vec::new(),
            fusion_dim: 0,
            tail_fusion: false,
            targets: GlimmerLoraTargets::attn_only(),
            steps: 10,
            lr: 5e-3,
            warmup_steps: 2,
            grad_accum: 2,
            blocks_per_prompt: 1,
            grad_clip: 1.0,
            weight_decay: 0.0,
            val_frac: 0.0,
            save_every: 0,
            profile_steps: false,
            seed: 42,
        };

        let (exported, spec_cfg, rep) = run_live_solospec_sit(
            &body,
            &rows,
            &[],
            &opts,
            None,
            Some(&peft_dir),
            Some(&gguf_path),
            "muse-tiny",
            GlimmerBackend::Cpu,
        )
        .unwrap();

        assert!(rep.ok);
        assert!(
            rep.final_loss < rep.initial_loss,
            "expected SoloSpec loss drop: init={:.4} final={:.4}",
            rep.initial_loss,
            rep.final_loss
        );
        assert_eq!(rep.sites, 2 * 5, "2 draft layers x 5 attn targets");
        assert_eq!(exported.rank, 2);
        assert!(rep.svd_mean_retained_energy.unwrap() > 0.5);

        // Verify PEFT directory schema + round-trip.
        assert!(peft_dir.join("adapter_config.json").is_file());
        assert!(peft_dir.join("adapter_model.safetensors").is_file());
        assert!(peft_dir.join("solospec_config.json").is_file());
        let (reloaded_peft, reloaded_spec) = import_glimmer_solospec_peft(&peft_dir, &cfg).unwrap();
        assert_eq!(reloaded_peft.rank, 2);
        assert_eq!(reloaded_spec.draft_layer_ids, vec![0, 3]);
        assert_eq!(reloaded_spec.lora_rank, 2);
        assert_eq!(reloaded_spec.lora_alpha, 4);

        // Verify Annul GGUF sidecar schema.
        let gguf_bytes = std::fs::read(&gguf_path).unwrap();
        let info = gguf::decode_any(&gguf_bytes).unwrap();
        assert_eq!(info.get_str("general.architecture"), Some("muse_glimmer"));
        assert_eq!(
            info.get("solospec.draft_layer_ids"),
            Some(&Value::U32Array(vec![0, 3]))
        );
        assert!(info.tensor("blk.0.attn_q.lora_a").is_some());
        assert!(info.tensor("blk.0.attn_gate.lora_b").is_some());
        assert!(info.tensor("blk.3.attn_output.lora_a").is_some());
        assert!(info.tensor("blk.1.attn_q.lora_a").is_none());
        let _ = spec_cfg;
    }

    fn write_synthetic_glimmer_dir(model_dir: &Path, body: &GlimmerBody) {
        let cfg = &body.cfg;
        std::fs::create_dir_all(model_dir).unwrap();
        let h = cfg.hidden_size;
        let inter = cfg.intermediate_size;
        let qd = cfg.q_dim();
        let kvd = cfg.kv_dim();
        let v = cfg.vocab_size;
        let to_bytes = |xs: &[u16]| -> Vec<u8> {
            xs.iter().flat_map(|u| u.to_le_bytes()).collect()
        };
        let f32_to_bf16_bytes = |xs: &[f32], shift: f32| -> Vec<u8> {
            xs.iter()
                .flat_map(|&x| bf16::from_f32(x - shift).to_bits().to_le_bytes())
                .collect()
        };
        let mut tensors = vec![
            ("model.language_model.embed_tokens.weight".to_string(), vec![v, h], to_bytes(&body.embed_tokens.data)),
            ("lm_head.weight".to_string(), vec![v, h], to_bytes(&body.lm_head.data)),
            ("model.language_model.norm.weight".to_string(), vec![h], f32_to_bf16_bytes(&body.output_norm, 0.0)),
        ];
        for (i, l) in body.layers.iter().enumerate() {
            let p = format!("model.language_model.layers.{i}");
            tensors.push((format!("{p}.input_layernorm.weight"), vec![h], f32_to_bf16_bytes(&l.input_norm, 1.0)));
            tensors.push((format!("{p}.post_attention_layernorm.weight"), vec![h], f32_to_bf16_bytes(&l.post_attn_norm, 1.0)));
            tensors.push((format!("{p}.pre_feedforward_layernorm.weight"), vec![h], f32_to_bf16_bytes(&l.pre_ffn_norm, 1.0)));
            tensors.push((format!("{p}.post_feedforward_layernorm.weight"), vec![h], f32_to_bf16_bytes(&l.post_ffn_norm, 1.0)));
            tensors.push((format!("{p}.self_attn.q_proj.weight"), vec![qd, h], to_bytes(&l.q_proj.data)));
            tensors.push((format!("{p}.self_attn.k_proj.weight"), vec![kvd, h], to_bytes(&l.k_proj.data)));
            tensors.push((format!("{p}.self_attn.v_proj.weight"), vec![kvd, h], to_bytes(&l.v_proj.data)));
            tensors.push((format!("{p}.self_attn.gate_proj.weight"), vec![qd, h], to_bytes(&l.gate_proj.data)));
            tensors.push((format!("{p}.self_attn.o_proj.weight"), vec![h, qd], to_bytes(&l.o_proj.data)));
            tensors.push((format!("{p}.mlp.gate_proj.weight"), vec![inter, h], to_bytes(&l.ff_gate_proj.data)));
            tensors.push((format!("{p}.mlp.up_proj.weight"), vec![inter, h], to_bytes(&l.ff_up_proj.data)));
            tensors.push((format!("{p}.mlp.down_proj.weight"), vec![h, inter], to_bytes(&l.ff_down_proj.data)));
        }
        let views: Vec<(&str, TensorView<'_>)> = tensors
            .iter()
            .map(|(n, s, b)| (n.as_str(), TensorView::new(StDtype::BF16, s.clone(), b).unwrap()))
            .collect();
        safetensors::serialize_to_file(views, None, &model_dir.join("model.safetensors")).unwrap();
    }

    #[test]
    fn teacher_cache_solospec_sit_reduces_loss_on_subset_layers() {
        let cfg = GlimmerConfig::tiny();
        let body = GlimmerBody::random_seeded(cfg.clone(), 505);
        let dir = tempfile::tempdir().unwrap();
        let model_dir = dir.path().join("model");
        write_synthetic_glimmer_dir(&model_dir, &body);

        let rows = vec![
            GlimmerSitRow {
                ids: vec![1, 5, 9, 13, 17, 21, 25, 29],
                loss_mask: vec![false, false, true, true, true, true, true, false],
            },
            GlimmerSitRow {
                ids: vec![1, 6, 10, 14, 18, 22, 26, 30],
                loss_mask: vec![false, false, true, true, true, true, true, false],
            },
        ];
        let draft_layers = vec![0usize, 3usize];
        let cache_dir = dir.path().join("tcache");
        let meta = build_solospec_teacher_cache(
            &model_dir,
            &cfg,
            &rows,
            &draft_layers,
            16,
            None,
            None,
            &cache_dir,
            GlimmerBackend::Cpu,
        )
        .unwrap();
        assert_eq!(meta.rows.len(), 2);

        let draft = GlimmerDraftBody::load_from_dir(&model_dir, cfg.clone(), &draft_layers).unwrap();
        let tcache = GlimmerTeacherCache::open(&cache_dir).unwrap();
        let opts = GlimmerSoloSpecSitOpts {
            block_size: 4,
            verify_nodes: 4,
            mask_token_id: 0,
            carry_top_k: 4,
            carry_mode: SoloSpecCarryMode::OnPolicy,
            loss_cfg: SoloSpecLossConfig::tv_ce(),
            active_mode: SoloSpecActiveMode::Prefix,
            pos_offset: 0,
            random_pos_offset: false,
            mask_anchor_prob: 0.0,
            rank: 4,
            deploy_rank: 2,
            alpha: 8,
            deploy_alpha: 4,
            draft_layer_ids: draft_layers,
            tap_layers: Vec::new(),
            fusion_dim: 0,
            tail_fusion: false,
            targets: GlimmerLoraTargets::attn_only(),
            steps: 10,
            lr: 5e-3,
            warmup_steps: 2,
            grad_accum: 2,
            blocks_per_prompt: 1,
            grad_clip: 1.0,
            weight_decay: 0.0,
            val_frac: 0.5,
            save_every: 0,
            profile_steps: false,
            seed: 42,
        };
        let peft_dir = dir.path().join("peft");
        let (_, _, rep) = run_cached_solospec_sit(
            &draft,
            &tcache,
            &[0],
            &[1],
            &opts,
            None,
            None,
            Some(&peft_dir),
            None,
            "muse-tiny",
            GlimmerBackend::Cpu,
        )
        .unwrap();
        assert!(
            rep.final_expected_length > rep.initial_expected_length
                || rep.final_mean_acc > rep.initial_mean_acc
                || rep.final_loss < rep.initial_loss,
            "cached solospec failed to improve: init_loss={:.4} final_loss={:.4} init_el={:.3} final_el={:.3} init_acc={:.2} final_acc={:.2}",
            rep.initial_loss,
            rep.final_loss,
            rep.initial_expected_length,
            rep.final_expected_length,
            rep.initial_mean_acc,
            rep.final_mean_acc,
        );

        let mut opts_masked = opts.clone();
        opts_masked.steps = 2;
        opts_masked.carry_top_k = 6;
        opts_masked.blocks_per_prompt = 2;
        opts_masked.mask_anchor_prob = 0.5;
        let masked_peft = dir.path().join("peft_carry6");
        let masked_gguf = dir.path().join("carry6.gguf");
        let (lora_m, sc_m, _) = run_cached_solospec_sit(
            &draft,
            &tcache,
            &[0],
            &[1],
            &opts_masked,
            None,
            None,
            Some(&masked_peft),
            Some(&masked_gguf),
            "muse-tiny",
            GlimmerBackend::Cpu,
        )
        .unwrap();
        assert_eq!(sc_m.carry_top_k, 6);
        let sc_json: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(masked_peft.join(SOLOSPEC_CONFIG_FILE)).unwrap()).unwrap();
        assert_eq!(sc_json["carry_top_k"].as_u64(), Some(6));
        let gguf_bytes = std::fs::read(&masked_gguf).unwrap();
        assert!(gguf_bytes.windows(b"solospec.carry_top_k".len()).any(|w| w == b"solospec.carry_top_k"));
        if let Ok(vk) = crate::glimmer::vk_mm::GlimmerVulkan::new() {
            let (lora_vk, sc_vk, rep_vk) = run_cached_solospec_sit(
                &draft,
                &tcache,
                &[0],
                &[1],
                &opts_masked,
                None,
                None,
                None,
                None,
                "muse-tiny",
                GlimmerBackend::Vulkan(&vk),
            )
            .unwrap();
            assert_eq!(sc_vk.carry_top_k, 6);
            assert!(rep_vk.final_loss.is_finite());
            let mut max_diff = 0.0f32;
            for (lc, lv) in lora_m.layers.iter().zip(lora_vk.layers.iter()) {
                if let (Some(mc), Some(mv)) = (&lc.q, &lv.q) {
                    for (&a, &b) in mc.b.iter().zip(mv.b.iter()) {
                        max_diff = max_diff.max((a - b).abs());
                    }
                }
            }
            assert!(max_diff < 1e-4, "vulkan carry_top_k=6 mask_anchor=0.5 diverged from CPU: {max_diff}");
        }
        let p_unmasked = probe_solospec_teacher_cache(
            &draft,
            &tcache,
            &[1],
            Some(&lora_m),
            None,
            4,
            0,
            0,
            false,
            None,
            GlimmerBackend::Cpu,
        )
        .unwrap();
        let p_masked = probe_solospec_teacher_cache(
            &draft,
            &tcache,
            &[1],
            Some(&lora_m),
            None,
            4,
            0,
            0,
            true,
            None,
            GlimmerBackend::Cpu,
        )
        .unwrap();
        assert!(p_unmasked["ce_by_depth"][0].as_f64().unwrap().is_finite());
        assert!(p_masked["ce_by_depth"][0].as_f64().unwrap().is_finite());
    }

    #[test]
    fn multi_shard_teacher_cache_trains_identically_to_single_concat_cache() {
        let dir = tempfile::tempdir().unwrap();
        let cfg = GlimmerConfig::tiny();
        let body = GlimmerBody::random_seeded(cfg.clone(), 314);
        let model_dir = dir.path().join("model");
        write_synthetic_glimmer_dir(&model_dir, &body);

        let all_rows = vec![
            GlimmerSitRow {
                ids: vec![1, 5, 8, 12, 16, 20, 24, 2],
                loss_mask: vec![false, true, true, true, true, true, true, false],
            },
            GlimmerSitRow {
                ids: vec![3, 7, 11, 15, 19, 23, 27, 2],
                loss_mask: vec![false, true, true, true, true, true, true, false],
            },
            GlimmerSitRow {
                ids: vec![4, 9, 13, 17, 21, 25, 29, 2],
                loss_mask: vec![false, true, true, true, true, true, true, false],
            },
            GlimmerSitRow {
                ids: vec![6, 10, 14, 18, 22, 26, 30, 2],
                loss_mask: vec![false, true, true, true, true, true, true, false],
            },
        ];
        let draft_layers = vec![0usize, 1];
        let single_dir = dir.path().join("single");
        let shards_root = dir.path().join("shards");
        let shard0 = shards_root.join("shard_00");
        let shard1 = shards_root.join("shard_01");
        // Add a stray non-shard dir to confirm discovery ignores it cleanly.
        std::fs::create_dir_all(shards_root.join("notes")).unwrap();

        build_solospec_teacher_cache(&model_dir, &cfg, &all_rows, &draft_layers, 8, None, None, &single_dir, GlimmerBackend::Cpu).unwrap();
        build_solospec_teacher_cache(&model_dir, &cfg, &all_rows[..2], &draft_layers, 8, None, None, &shard0, GlimmerBackend::Cpu).unwrap();
        build_solospec_teacher_cache(&model_dir, &cfg, &all_rows[2..], &draft_layers, 8, None, None, &shard1, GlimmerBackend::Cpu).unwrap();

        let tc_single = GlimmerTeacherCache::open(&single_dir).unwrap();
        let tc_parent = GlimmerTeacherCache::open(&shards_root).unwrap();
        let csv_spec = PathBuf::from(format!("{}, {}", shard0.display(), shard1.display()));
        let tc_csv = GlimmerTeacherCache::open(&csv_spec).unwrap();

        assert_eq!(tc_single.shard_count(), 1);
        assert_eq!(tc_parent.shard_count(), 2);
        assert_eq!(tc_csv.shard_count(), 2);
        assert_eq!(tc_parent.meta.rows.len(), 4);
        assert_eq!(tc_csv.meta.rows.len(), 4);

        let draft = GlimmerDraftBody::load_from_dir(&model_dir, cfg, &draft_layers).unwrap();
        let opts = GlimmerSoloSpecSitOpts {
            block_size: 4,
            verify_nodes: 4,
            mask_token_id: 0,
            carry_top_k: 4,
            carry_mode: SoloSpecCarryMode::OnPolicy,
            loss_cfg: SoloSpecLossConfig::tv_ce(),
            active_mode: SoloSpecActiveMode::All,
            pos_offset: 0,
            random_pos_offset: false,
            mask_anchor_prob: 0.5,
            rank: 4,
            deploy_rank: 4,
            alpha: 8,
            deploy_alpha: 8,
            draft_layer_ids: draft_layers,
            tap_layers: Vec::new(),
            fusion_dim: 0,
            tail_fusion: false,
            targets: GlimmerLoraTargets::attn_only(),
            steps: 3,
            lr: 5e-3,
            warmup_steps: 1,
            grad_accum: 3,
            blocks_per_prompt: 2,
            grad_clip: 1.0,
            weight_decay: 0.0,
            val_frac: 0.25,
            save_every: 0,
            profile_steps: false,
            seed: 77,
        };
        let (lora_s, _, rep_s) = run_cached_solospec_sit(&draft, &tc_single, &[0, 1, 2], &[3], &opts, None, None, None, None, "tiny", GlimmerBackend::Cpu).unwrap();
        let (lora_p, _, rep_p) = run_cached_solospec_sit(&draft, &tc_parent, &[0, 1, 2], &[3], &opts, None, None, None, None, "tiny", GlimmerBackend::Cpu).unwrap();
        let (lora_c, _, rep_c) = run_cached_solospec_sit(&draft, &tc_csv, &[0, 1, 2], &[3], &opts, None, None, None, None, "tiny", GlimmerBackend::Cpu).unwrap();

        assert_eq!(rep_s.initial_loss, rep_p.initial_loss);
        assert_eq!(rep_s.final_loss, rep_p.final_loss);
        assert_eq!(rep_s.final_loss, rep_c.final_loss);
        assert_eq!(rep_s.final_val_mean_acc, rep_p.final_val_mean_acc);
        for ((ls, lp), lc) in lora_s.layers.iter().zip(&lora_p.layers).zip(&lora_c.layers) {
            if let (Some(ms), Some(mp), Some(mc)) = (&ls.q, &lp.q, &lc.q) {
                assert_eq!(ms.a, mp.a);
                assert_eq!(ms.b, mp.b);
                assert_eq!(ms.a, mc.a);
                assert_eq!(ms.b, mc.b);
            }
        }
        // Verify LiteTree collection also traverses across both shards identically.
        let s1 = crate::glimmer::litetree::collect_litetree_samples_from_cache(
            &draft, &tc_single, &[0, 1, 2, 3], Some(&lora_s), None, None, 4, 8, 0, 0, 2, 4, 0.0, 64, 9, GlimmerBackend::Cpu,
        ).unwrap();
        let s2 = crate::glimmer::litetree::collect_litetree_samples_from_cache(
            &draft, &tc_parent, &[0, 1, 2, 3], Some(&lora_p), None, None, 4, 8, 0, 0, 2, 4, 0.0, 64, 9, GlimmerBackend::Cpu,
        ).unwrap();
        assert_eq!(s1.len(), s2.len());
        for (a, b) in s1.iter().zip(&s2) {
            assert_eq!(a.parent_token, b.parent_token);
            assert_eq!(a.cand_tokens, b.cand_tokens);
            assert_eq!(a.cand_log_q, b.cand_log_q);
            assert_eq!(a.hidden_bf16, b.hidden_bf16);
        }
    }

    #[test]
    fn batched_solospec_draft_matches_single_prompt_cpu_and_vulkan() {
        let cfg = GlimmerConfig::tiny();
        let body = GlimmerBody::random_seeded(cfg.clone(), 4242);
        let draft_layers: Vec<usize> = (0..cfg.num_hidden_layers).collect();
        let draft = GlimmerDraftBody::from_body(&body, &draft_layers).unwrap();
        let lora = GlimmerLora::init_draft_layers(
            &cfg,
            &draft_layers,
            3,
            6.0,
            &GlimmerLoraTargets::attn_only(),
            999,
        );
        let b = 4usize;
        let v = cfg.vocab_size;

        // Three prompts with distinct prefix lengths, distinct active sets, and non-empty prev_carry.
        let p0_toks = vec![1u32, 3, 5, 7, 9];
        let p1_toks = vec![2u32, 4, 6, 8, 10, 12, 14];
        let p2_toks = vec![3u32, 6, 9];
        let (vc0, _) = prefill_verifier_cache(&body, &p0_toks, Some(&lora), GlimmerBackend::Cpu).unwrap();
        let (vc1, _) = prefill_verifier_cache(&body, &p1_toks, Some(&lora), GlimmerBackend::Cpu).unwrap();
        let (vc2, _) = prefill_verifier_cache(&body, &p2_toks, Some(&lora), GlimmerBackend::Cpu).unwrap();

        let carry0 = vec![TopKCarry { entries: vec![(11, 0.7), (13, 0.3)] }];
        let carry1 = vec![
            TopKCarry { entries: vec![(5, 0.6), (17, 0.4)] },
            TopKCarry { entries: vec![(21, 1.0)] },
        ];
        let e0 = build_glimmer_draft_canvas(&cfg, &body.embed_tokens, 15, 1, b, 0, &carry0).unwrap();
        let e1 = build_glimmer_draft_canvas(&cfg, &body.embed_tokens, 16, 0, b, 0, &carry1).unwrap();
        let e2 = build_glimmer_draft_canvas(&cfg, &body.embed_tokens, 12, 2, b, 0, &[]).unwrap();

        let d0: Vec<f64> = (0..b * v).map(|i| ((i % 13) as f64 - 6.0) * 0.02).collect();
        let d1: Vec<f64> = (0..b * v).map(|i| ((i % 17) as f64 - 8.0) * 0.015).collect();
        let d2: Vec<f64> = (0..b * v).map(|i| ((i % 11) as f64 - 5.0) * 0.025).collect();
        let a0: Vec<usize> = vec![0, 1];
        let a1: Vec<usize> = vec![0, 1, 2, 3];
        let a2: Vec<usize> = vec![0];

        let items = [
            DraftBatchItem { prefix_kv: Some(&vc0.layers), prefix_len: p0_toks.len(), block_embeds: &e0, block_len: b },
            DraftBatchItem { prefix_kv: Some(&vc1.layers), prefix_len: p1_toks.len(), block_embeds: &e1, block_len: b },
            DraftBatchItem { prefix_kv: Some(&vc2.layers), prefix_len: p2_toks.len(), block_embeds: &e2, block_len: b },
        ];
        let d_refs: [&[f64]; 3] = [&d0, &d1, &d2];
        let a_refs: [&[usize]; 3] = [&a0, &a1, &a2];

        // Single-prompt CPU reference.
        let mut ref_logits = Vec::new();
        let mut ref_grads = GlimmerLoraGrads::zeros_like(&lora);
        for gi in 0..3 {
            let fc = forward_solospec_draft(
                &draft,
                items[gi].prefix_kv,
                items[gi].prefix_len,
                items[gi].block_embeds,
                b,
                BlockMaskMode::BidirectionalBlock,
                Some(&lora),
                None,
                GlimmerBackend::Cpu,
            )
            .unwrap();
            let gs = backward_solospec_draft(
                &draft,
                &fc,
                d_refs[gi],
                a_refs[gi],
                &lora,
                None,
                GlimmerBackend::Cpu,
            )
            .unwrap();
            ref_logits.push(fc.capped_logits().to_vec());
            ref_grads.add_scaled(&gs, 1.0);
        }

        let max_grad_diff = |g1: &GlimmerLoraGrads, g2: &GlimmerLoraGrads| -> f64 {
            let mut mx = 0.0f64;
            for (l1, l2) in g1.layers.iter().zip(&g2.layers) {
                for (m1, m2) in [
                    (&l1.q, &l2.q),
                    (&l1.k, &l2.k),
                    (&l1.v, &l2.v),
                    (&l1.gate, &l2.gate),
                    (&l1.o, &l2.o),
                ] {
                    if let (Some(a), Some(b)) = (m1, m2) {
                        for (x, y) in a.a.iter().zip(&b.a).chain(a.b.iter().zip(&b.b)) {
                            mx = mx.max((x - y).abs());
                        }
                    }
                }
            }
            mx
        };

        // Batched CPU parity (< 1e-10).
        let bc = forward_solospec_draft_batch(
            &draft,
            &items,
            BlockMaskMode::BidirectionalBlock,
            Some(&lora),
            None,
            GlimmerBackend::Cpu,
        )
        .unwrap();
        for gi in 0..3 {
            let ml = ref_logits[gi]
                .iter()
                .zip(bc.item_capped_logits(gi))
                .map(|(x, y)| (x - y).abs())
                .fold(0.0f64, f64::max);
            assert!(ml < 1e-10, "cpu batch logit diff item {gi}: {ml:.3e}");
        }
        let bg = backward_solospec_draft_batch(
            &draft,
            &bc,
            &d_refs,
            &a_refs,
            &lora,
            None,
            GlimmerBackend::Cpu,
        )
        .unwrap();
        let mg = max_grad_diff(&ref_grads, &bg);
        assert!(mg < 1e-10, "cpu batch grad diff: {mg:.3e}");

        // Batched Vulkan parity (< 1e-4), skipped cleanly if no Vulkan device is available.
        let vk = match crate::glimmer::vk_mm::GlimmerVulkan::new() {
            Ok(v) => v,
            Err(e) => {
                eprintln!("skipping Vulkan batch parity check: {e}");
                return;
            }
        };
        let bcv = forward_solospec_draft_batch(
            &draft,
            &items,
            BlockMaskMode::BidirectionalBlock,
            Some(&lora),
            None,
            GlimmerBackend::Vulkan(&vk),
        )
        .unwrap();
        for gi in 0..3 {
            let ml = ref_logits[gi]
                .iter()
                .zip(bcv.item_capped_logits(gi))
                .map(|(x, y)| (x - y).abs())
                .fold(0.0f64, f64::max);
            assert!(ml < 1e-4, "vk batch logit diff item {gi}: {ml:.3e}");
        }
        let bgv = backward_solospec_draft_batch(
            &draft,
            &bcv,
            &d_refs,
            &a_refs,
            &lora,
            None,
            GlimmerBackend::Vulkan(&vk),
        )
        .unwrap();
        vk.clear_weight_cache();
        let mgv = max_grad_diff(&ref_grads, &bgv);
        assert!(mgv < 1e-4, "vk batch grad diff: {mgv:.3e}");
    }

    #[test]
    #[ignore = "real-shape CPU hotspot benchmark for SoloSpec 52L T=64"]
    fn cpu_solospec_hotspot_bench() {
        use std::time::Instant;
        let t = 64usize;
        let b = 8usize;
        let g = 8usize;
        let h = 6656usize;
        let qd = 4096usize;
        let inter = 19_968usize;
        let v = 262_144usize;
        let r = 64usize;
        let n_layers = 52usize;
        let ticks = 4usize;

        let x_h: Vec<f64> = (0..t * h).map(|i| ((i % 97) as f64 - 48.0) * 0.01).collect();
        let x_qd: Vec<f64> = (0..t * qd).map(|i| ((i % 89) as f64 - 44.0) * 0.01).collect();
        let dy_qd: Vec<f64> = (0..t * qd).map(|i| ((i % 73) as f64 - 36.0) * 0.001).collect();
        let dy_h: Vec<f64> = (0..t * h).map(|i| ((i % 67) as f64 - 33.0) * 0.001).collect();
        let fg: Vec<f64> = (0..t * inter).map(|i| ((i % 101) as f64 - 50.0) * 0.03).collect();
        let fu: Vec<f64> = (0..t * inter).map(|i| ((i % 83) as f64 - 41.0) * 0.02).collect();
        let d_fm: Vec<f64> = (0..t * inter).map(|i| ((i % 59) as f64 - 29.0) * 0.001).collect();
        let norm_w = vec![1.0f32; h];
        let raw_logits: Vec<f64> = (0..t * v).map(|i| ((i % 127) as f64 - 63.0) * 0.1).collect();
        let mut rng = ChaCha8Rng::seed_from_u64(123);
        let lora_q = GlimmerLoraMat::new(h, qd, r, 64.0, &mut rng);
        let mut lora_q_g = lora_q.zero_grad();
        let mut y_qd = vec![0.0f64; t * qd];
        let mut dx_h = vec![0.0f64; t * h];

        // Warm up persistent pool once outside timings (matches steady-state training).
        par_for(15, |_| {});

        // 1. rms_norm fwd + bwd (per layer: 4x hidden norms)
        let t0 = Instant::now();
        let yn = rms_norm_forward(&x_h, Some(&norm_w), 1e-5, t, h);
        let t_rn_fwd = t0.elapsed().as_secs_f64() * 1000.0;
        let t0 = Instant::now();
        rms_norm_backward(&x_h, Some(&norm_w), 1e-5, t, h, &dy_h, &mut dx_h);
        let t_rn_bwd = t0.elapsed().as_secs_f64() * 1000.0;
        let _ = yn;

        // 2. SwiGLU fwd + bwd (production parallel helpers)
        let t0 = Instant::now();
        let fm = par_swiglu_fwd(&fg, &fu);
        let t_swi_fwd = t0.elapsed().as_secs_f64() * 1000.0;
        let t0 = Instant::now();
        let (d_fg, d_fu) = par_swiglu_bwd(&fg, &fu, &d_fm);
        let t_swi_bwd = t0.elapsed().as_secs_f64() * 1000.0;
        let mut sink = yn[0] + fm[0] + d_fg[0] + d_fu[0] + dx_h[0];

        // 3. LoRA fwd + bwd (q-sized [6656 -> 4096], scale proxy for 5 sites)
        let t0 = Instant::now();
        lora_q.add_forward(&x_h, t, &mut y_qd);
        let t_lora_fwd = t0.elapsed().as_secs_f64() * 1000.0;
        let t0 = Instant::now();
        lora_q.backward(&x_h, &dy_qd, t, &mut dx_h, &mut lora_q_g);
        let t_lora_bwd = t0.elapsed().as_secs_f64() * 1000.0;
        sink += y_qd[0] + dx_h[0] + lora_q_g.a[0] + lora_q_g.b[0];
        let _ = x_qd;

        // 4. final_logit_softcapping (tanh) + d_act_logits
        let om = 0.196_116_135_138_184_04f64;
        let cap = 20.0f64;
        let t0 = Instant::now();
        let capped = par_map_vec(&raw_logits, 65_536, |l| cap * ((l * om) / cap).tanh());
        let t_softcap = t0.elapsed().as_secs_f64() * 1000.0;
        let t0 = Instant::now();
        let mut d_act = vec![0.0f64; t * v];
        let workers = parallel_workers(t * v, t, 65_536);
        let per = t.div_ceil(workers);
        std::thread::scope(|sc| {
            for (c_ch, d_ch) in capped.chunks(per * v).zip(d_act.chunks_mut(per * v)) {
                sc.spawn(move || {
                    for (dst, &cv) in d_ch.iter_mut().zip(c_ch) {
                        let s = cv / cap;
                        *dst = 1e-4 * (1.0 - s * s) * om;
                    }
                });
            }
        });
        let t_dact = t0.elapsed().as_secs_f64() * 1000.0;
        sink += std::hint::black_box(d_act[0] + d_act[t * v - 1]);

        // 5. Sparse solospec_loss_and_grad_sparse across 8 prompts (CPU/Metal path)
        let active: Vec<usize> = (0..b).collect();
        let loss_cfg = SoloSpecLossConfig::tv_ce();
        let sparse_row: Vec<(u32, f64)> = (0..64usize).map(|kk| ((kk * 3001) as u32, 1.0 / 64.0)).collect();
        let sparse_refs: Vec<&[(u32, f64)]> = (0..b).map(|_| sparse_row.as_slice()).collect();
        let t0 = Instant::now();
        for gi in 0..g {
            let lg = &capped[gi * b * v..(gi + 1) * b * v];
            let out = solospec_loss_and_grad_sparse(lg, &sparse_refs, b, v, &active, &loss_cfg).unwrap();
            sink += out.loss;
        }
        let t_loss_sparse = t0.elapsed().as_secs_f64() * 1000.0;

        // 6. Parallel argmax_f64 over 64 rows
        let t0 = Instant::now();
        let per_am = t.div_ceil(parallel_workers(t * v, t, 65_536));
        let am_sink: usize = std::thread::scope(|sc| {
            let hs: Vec<_> = (0..t)
                .step_by(per_am)
                .map(|r0| {
                    let r1 = (r0 + per_am).min(t);
                    let capped_ref = &capped;
                    sc.spawn(move || (r0..r1).map(|ri| argmax_f64(&capped_ref[ri * v..(ri + 1) * v])).sum::<usize>())
                })
                .collect();
            hs.into_iter().map(|h| h.join().unwrap()).sum()
        });
        let t_argmax = t0.elapsed().as_secs_f64() * 1000.0;

        let step_ms = |ms: f64, mult: f64| ms * mult * ticks as f64;
        let lora_site_mult = (46080.0 / 10752.0) * n_layers as f64;
        println!(
            "HOTSPOT(PAR) T=64 H=6656 qd=4096 inter=19968 V=262144 r=64 (sink={sink:.3} am={am_sink})"
        );
        println!(
            "  rms_norm_fwd  1 call={t_rn_fwd:7.2} ms | step(4*52L*4t)={:7.2} s",
            step_ms(t_rn_fwd, 4.0 * n_layers as f64) / 1000.0
        );
        println!(
            "  rms_norm_bwd  1 call={t_rn_bwd:7.2} ms | step(4*52L*4t)={:7.2} s",
            step_ms(t_rn_bwd, 4.0 * n_layers as f64) / 1000.0
        );
        println!(
            "  swiglu_fwd    1 call={t_swi_fwd:7.2} ms | step(52L*4t)  ={:7.2} s",
            step_ms(t_swi_fwd, n_layers as f64) / 1000.0
        );
        println!(
            "  swiglu_bwd    1 call={t_swi_bwd:7.2} ms | step(52L*4t)  ={:7.2} s",
            step_ms(t_swi_bwd, n_layers as f64) / 1000.0
        );
        println!(
            "  lora_fwd(q)   1 call={t_lora_fwd:7.2} ms | step(5s*52L*4t)={:7.2} s",
            step_ms(t_lora_fwd, lora_site_mult) / 1000.0
        );
        println!(
            "  lora_bwd(q)   1 call={t_lora_bwd:7.2} ms | step(5s*52L*4t)={:7.2} s",
            step_ms(t_lora_bwd, lora_site_mult) / 1000.0
        );
        println!(
            "  softcap_fwd   1 tick={t_softcap:7.2} ms | step(4t)      ={:7.2} s",
            step_ms(t_softcap, 1.0) / 1000.0
        );
        println!(
            "  d_act_logits  1 tick={t_dact:7.2} ms | step(4t)      ={:7.2} s",
            step_ms(t_dact, 1.0) / 1000.0
        );
        println!(
            "  argmax_64     1 tick={t_argmax:7.2} ms | step(4t)      ={:7.2} s",
            step_ms(t_argmax, 1.0) / 1000.0
        );
        println!(
            "  loss_sparse8  1 tick={t_loss_sparse:7.2} ms | step(4t)      ={:7.2} s",
            step_ms(t_loss_sparse, 1.0) / 1000.0
        );
        let body_total = step_ms(t_rn_fwd + t_rn_bwd, 4.0 * n_layers as f64)
            + step_ms(t_swi_fwd + t_swi_bwd, n_layers as f64)
            + step_ms(t_lora_fwd + t_lora_bwd, lora_site_mult);
        let head_total = step_ms(t_softcap + t_dact + t_argmax + t_loss_sparse, 1.0);
        println!(
            "  PROJECTED CPU TOTAL: body={:.2} s + cpu_head={:.2} s = {:.2} s/step (with GPU head: ~{:.2} s/step)",
            body_total / 1000.0,
            head_total / 1000.0,
            (body_total + head_total) / 1000.0,
            body_total / 1000.0
        );
    }

    #[test]
    fn tail_fusion_solospec_draft_matches_finite_diff_across_all_8_targets_and_fusion() {
        let cfg = GlimmerConfig::tiny();
        let body = GlimmerBody::random_seeded(cfg.clone(), 211);
        let tail_ids = vec![3usize];
        let draft = GlimmerDraftBody::from_body(&body, &tail_ids).unwrap();
        let (k, b, r) = (2usize, 3usize, 6usize);
        let h = cfg.hidden_size;
        let v = cfg.vocab_size;

        let mut lora = GlimmerLora::init_draft_layers(&cfg, &tail_ids, 2, 4.0, &GlimmerLoraTargets::all(), 17);
        let mut rng = ChaCha8Rng::seed_from_u64(31);
        lora.for_each_mut(|m| {
            for x in &mut m.b {
                *x = (rng.next_u32() as f32 / u32::MAX as f32 * 2.0 - 1.0) * 0.05;
            }
        });
        let mut fusion = GlimmerTailFusion::init(k, h, r, b, cfg.rms_norm_eps, 53).unwrap();
        for x in &mut fusion.pos_emb {
            *x = (rng.next_u32() as f32 / u32::MAX as f32 * 2.0 - 1.0) * 0.05;
        }
        for x in &mut fusion.slot_gate {
            *x = 0.7 + (rng.next_u32() as f32 / u32::MAX as f32) * 0.6;
        }

        let (vcache, _) = prefill_verifier_cache(&body, &[2, 5, 9], None, GlimmerBackend::Cpu).unwrap();
        let raw_emb = build_glimmer_draft_canvas(&cfg, &body.embed_tokens, 11, 0, b, 0, &[]).unwrap();
        let tap_vec: Vec<f64> = (0..k * h).map(|i| ((i % 17) as f64 - 8.0) * 0.1).collect();
        let mut verifier_probs = vec![0.0f64; b * v];
        for j in 0..b {
            verifier_probs[j * v + (j * 5 + 3) % v] += 0.6;
            verifier_probs[j * v + (j * 7 + 1) % v] += 0.4;
        }
        let active = [0usize, 1, 2];
        let loss_cfg = SoloSpecLossConfig::tv_ce();

        let eval = |l: &GlimmerLora, f: &GlimmerTailFusion| -> (f64, GlimmerLoraGrads, TailFusionGrads, Vec<f64>) {
            let (fused, fcache) = f.forward_batch(&[raw_emb.clone()], &[tap_vec.clone()], b).unwrap();
            let dc = forward_solospec_draft(
                &draft,
                Some(&vcache.layers),
                3,
                &fused[0],
                b,
                BlockMaskMode::BidirectionalBlock,
                Some(l),
                None,
                GlimmerBackend::Cpu,
            )
            .unwrap();
            let lo = solospec_loss_and_grad(dc.capped_logits(), &verifier_probs, b, v, &active, &loss_cfg).unwrap();
            let om = cfg.output_multiplier;
            let cap = cfg.final_logit_softcapping;
            let mut d_act_logits = vec![0.0f64; active.len() * v];
            for (ai, &pos) in active.iter().enumerate() {
                for c in 0..v {
                    let mut g = lo.d_logits[pos * v + c];
                    if cap > 0.0 {
                        let s = dc.capped_logits()[pos * v + c] / cap;
                        g *= 1.0 - s * s;
                    }
                    d_act_logits[ai * v + c] = g * om;
                }
            }
            let mut d_act_h = vec![0.0f64; active.len() * h];
            draft.lm_head.matmul_add_dx(&d_act_logits, active.len(), &mut d_act_h);
            let (lg, dx0) = backward_solospec_draft_from_dh_with_dx0(
                &draft,
                &dc,
                &active,
                &d_act_h,
                l,
                None,
                GlimmerBackend::Cpu,
                true,
            )
            .unwrap();
            let mut fg = f.zero_grad();
            f.backward(&fcache, dx0.as_deref().unwrap(), &mut fg);
            (lo.loss, lg, fg, dc.capped_logits().to_vec())
        };

        let (_, lg, fg, ref_logits) = eval(&lora, &fusion);
        let eps = 1e-4f32;

        // Check all 8 LoRA targets (including ff_gate, ff_up, ff_down!) on layer 3.
        fn pick_lora<'a>(l: &'a mut GlimmerLora, proj: &str, is_b: bool, idx: usize) -> &'a mut f32 {
            let ll = &mut l.layers[3];
            let m = match proj {
                "q" => ll.q.as_mut().unwrap(),
                "k" => ll.k.as_mut().unwrap(),
                "v" => ll.v.as_mut().unwrap(),
                "gate" => ll.gate.as_mut().unwrap(),
                "o" => ll.o.as_mut().unwrap(),
                "ff_gate" => ll.ff_gate.as_mut().unwrap(),
                "ff_up" => ll.ff_up.as_mut().unwrap(),
                "ff_down" => ll.ff_down.as_mut().unwrap(),
                _ => unreachable!(),
            };
            if is_b { &mut m.b[idx] } else { &mut m.a[idx] }
        }
        let ll_g = &lg.layers[3];
        for (proj, og) in [
            ("q", &ll_g.q),
            ("k", &ll_g.k),
            ("v", &ll_g.v),
            ("gate", &ll_g.gate),
            ("o", &ll_g.o),
            ("ff_gate", &ll_g.ff_gate),
            ("ff_up", &ll_g.ff_up),
            ("ff_down", &ll_g.ff_down),
        ] {
            let g = og.as_ref().unwrap();
            for (is_b, idx, ag) in [(false, 3, g.a[3]), (true, 5, g.b[5])] {
                let mut lp = lora.clone();
                let mut lm = lora.clone();
                *pick_lora(&mut lp, proj, is_b, idx) += eps;
                *pick_lora(&mut lm, proj, is_b, idx) -= eps;
                let fd = (eval(&lp, &fusion).0 - eval(&lm, &fusion).0) / (2.0 * eps as f64);
                let denom = ag.abs().max(fd.abs()).max(1e-4);
                let rel = (ag - fd).abs() / denom;
                assert!(rel < 5e-3, "tail lora {proj} is_b={is_b} ag={ag:.6e} fd={fd:.6e} rel={rel:.4}");
            }
        }

        // Check all 6 GlimmerTailFusion parameter tensors end-to-end through layer 3 + lm_head.
        let check_f = |name: &str, idx: usize, ag: f64, pick: fn(&mut GlimmerTailFusion, usize) -> &mut f32| {
            let mut fp = fusion.clone();
            let mut fm = fusion.clone();
            *pick(&mut fp, idx) += eps;
            *pick(&mut fm, idx) -= eps;
            let fd = (eval(&lora, &fp).0 - eval(&lora, &fm).0) / (2.0 * eps as f64);
            let denom = ag.abs().max(fd.abs()).max(1e-4);
            let rel = (ag - fd).abs() / denom;
            assert!(rel < 5e-3, "tail fusion {name}[{idx}] ag={ag:.6e} fd={fd:.6e} rel={rel:.4}");
        };
        check_f("tap_norm_w", 5, fg.tap_norm_w[5], |f, i| &mut f.tap_norm_w[i]);
        check_f("fc_down", 17, fg.fc_down[17], |f, i| &mut f.fc_down[i]);
        check_f("fc_up", 13, fg.fc_up[13], |f, i| &mut f.fc_up[i]);
        check_f("out_norm_w", 3, fg.out_norm_w[3], |f, i| &mut f.out_norm_w[i]);
        check_f("pos_emb", 9, fg.pos_emb[9], |f, i| &mut f.pos_emb[i]);
        check_f("slot_gate", 11, fg.slot_gate[11], |f, i| &mut f.slot_gate[i]);

        // Vulkan parity check (skipped cleanly if no Vulkan device exists).
        if let Ok(vk) = crate::glimmer::vk_mm::GlimmerVulkan::new() {
            let (fused, _) = fusion.forward_batch(&[raw_emb], &[tap_vec], b).unwrap();
            let dcv = forward_solospec_draft(
                &draft,
                Some(&vcache.layers),
                3,
                &fused[0],
                b,
                BlockMaskMode::BidirectionalBlock,
                Some(&lora),
                None,
                GlimmerBackend::Vulkan(&vk),
            )
            .unwrap();
            let ml = ref_logits
                .iter()
                .zip(dcv.capped_logits())
                .map(|(x, y)| (x - y).abs())
                .fold(0.0f64, f64::max);
            vk.clear_weight_cache();
            assert!(ml < 1e-4, "tail fusion vk logit diff: {ml:.3e}");
        }
    }

    #[test]
    fn tail_fusion_teacher_cache_sit_reduces_loss_and_exports_peft_and_gguf() {
        let cfg = GlimmerConfig::tiny();
        let body = GlimmerBody::random_seeded(cfg.clone(), 313);
        let dir = tempfile::tempdir().unwrap();
        let model_dir = dir.path().join("model");
        std::fs::create_dir_all(&model_dir).unwrap();
        std::fs::write(model_dir.join("config.json"), serde_json::to_string(&cfg).unwrap()).unwrap();

        let mut raw_bufs: Vec<(String, Vec<usize>, Vec<u8>)> = Vec::new();
        fn push_bf16(out: &mut Vec<(String, Vec<usize>, Vec<u8>)>, name: String, m: &Bf16Mat) {
            let mut b = Vec::with_capacity(m.data.len() * 2);
            for &w in m.data.iter() {
                b.extend_from_slice(&w.to_le_bytes());
            }
            out.push((name, vec![m.out_dim, m.in_dim], b));
        }
        fn push_norm(out: &mut Vec<(String, Vec<usize>, Vec<u8>)>, name: String, v: &[f32], shift: f32) {
            let mut b = Vec::with_capacity(v.len() * 2);
            for &x in v {
                b.extend_from_slice(&bf16::from_f32(x - shift).to_bits().to_le_bytes());
            }
            out.push((name, vec![v.len()], b));
        }
        push_bf16(&mut raw_bufs, "model.language_model.embed_tokens.weight".into(), &body.embed_tokens);
        push_bf16(&mut raw_bufs, "lm_head.weight".into(), &body.lm_head);
        push_norm(&mut raw_bufs, "model.language_model.norm.weight".into(), &body.output_norm, 0.0);
        for (i, l) in body.layers.iter().enumerate() {
            let p = format!("model.language_model.layers.{i}");
            push_norm(&mut raw_bufs, format!("{p}.input_layernorm.weight"), &l.input_norm, 1.0);
            push_norm(&mut raw_bufs, format!("{p}.post_attention_layernorm.weight"), &l.post_attn_norm, 1.0);
            push_norm(&mut raw_bufs, format!("{p}.pre_feedforward_layernorm.weight"), &l.pre_ffn_norm, 1.0);
            push_norm(&mut raw_bufs, format!("{p}.post_feedforward_layernorm.weight"), &l.post_ffn_norm, 1.0);
            push_bf16(&mut raw_bufs, format!("{p}.self_attn.q_proj.weight"), &l.q_proj);
            push_bf16(&mut raw_bufs, format!("{p}.self_attn.k_proj.weight"), &l.k_proj);
            push_bf16(&mut raw_bufs, format!("{p}.self_attn.v_proj.weight"), &l.v_proj);
            push_bf16(&mut raw_bufs, format!("{p}.self_attn.gate_proj.weight"), &l.gate_proj);
            push_bf16(&mut raw_bufs, format!("{p}.self_attn.o_proj.weight"), &l.o_proj);
            push_bf16(&mut raw_bufs, format!("{p}.mlp.gate_proj.weight"), &l.ff_gate_proj);
            push_bf16(&mut raw_bufs, format!("{p}.mlp.up_proj.weight"), &l.ff_up_proj);
            push_bf16(&mut raw_bufs, format!("{p}.mlp.down_proj.weight"), &l.ff_down_proj);
        }
        let views: Vec<(&str, TensorView<'_>)> = raw_bufs
            .iter()
            .map(|(n, s, b)| (n.as_str(), TensorView::new(StDtype::BF16, s.clone(), b).unwrap()))
            .collect();
        safetensors::serialize_to_file(views, None, &model_dir.join("model.safetensors")).unwrap();

        let rows = vec![
            GlimmerSitRow { ids: vec![1, 4, 8, 12, 16, 20, 24, 28], loss_mask: vec![false, false, true, true, true, true, true, false] },
            GlimmerSitRow { ids: vec![2, 6, 10, 14, 18, 22, 26, 30], loss_mask: vec![false, false, true, true, true, true, true, false] },
        ];
        let draft_layers = vec![3usize];
        let tap_layers = vec![0usize, 2usize];
        let cache_dir = dir.path().join("tcache");
        let meta = build_solospec_teacher_cache_with_taps(
            &model_dir,
            &cfg,
            &rows,
            &draft_layers,
            &tap_layers,
            16,
            None,
            None,
            &cache_dir,
            GlimmerBackend::Cpu,
        )
        .unwrap();
        assert_eq!(meta.tap_layer_ids, tap_layers);
        assert_eq!(meta.hidden_size, cfg.hidden_size);

        let draft = GlimmerDraftBody::load_from_dir(&model_dir, cfg.clone(), &draft_layers).unwrap();
        let tcache = GlimmerTeacherCache::open(&cache_dir).unwrap();
        let opts = GlimmerSoloSpecSitOpts {
            block_size: 4,
            verify_nodes: 4,
            mask_token_id: 0,
            carry_top_k: 4,
            carry_mode: SoloSpecCarryMode::OnPolicy,
            loss_cfg: SoloSpecLossConfig::tv_ce(),
            active_mode: SoloSpecActiveMode::All,
            pos_offset: 0,
            random_pos_offset: false,
            mask_anchor_prob: 0.0,
            rank: 4,
            deploy_rank: 4,
            alpha: 8,
            deploy_alpha: 8,
            draft_layer_ids: draft_layers.clone(),
            tap_layers: tap_layers.clone(),
            fusion_dim: 16,
            tail_fusion: true,
            targets: GlimmerLoraTargets::all(),
            steps: 12,
            lr: 5e-3,
            warmup_steps: 2,
            grad_accum: 2,
            blocks_per_prompt: 1,
            grad_clip: 1.0,
            weight_decay: 0.0,
            val_frac: 0.5,
            save_every: 6,
            profile_steps: false,
            seed: 42,
        };
        let peft_dir = dir.path().join("peft");
        let gguf_path = dir.path().join("tail_fusion.gguf");
        let (_, fusion_opt, spec_cfg, rep) = run_cached_solospec_sit_with_fusion(
            &draft,
            &tcache,
            &[0],
            &[1],
            &opts,
            None,
            None,
            None,
            Some(&peft_dir),
            Some(&gguf_path),
            "tiny",
            GlimmerBackend::Cpu,
        )
        .unwrap();
        assert!(fusion_opt.is_some());
        assert_eq!(rep.mode, "tail_fusion_cache");
        assert_eq!(rep.sites, 8);
        assert!(rep.final_loss < rep.initial_loss, "loss did not drop: {} -> {}", rep.initial_loss, rep.final_loss);
        assert!(peft_dir.join(TAIL_FUSION_FILE).is_file());
        assert!(peft_dir.join("ckpt-step-6.fusion.safetensors").is_file());
        assert!(gguf_path.is_file());
        assert!(spec_cfg.tail_fusion);
        assert_eq!(spec_cfg.tap_layers, tap_layers);

        let (imp_lora, imp_fusion, imp_spec) = import_glimmer_solospec_peft_with_fusion(&peft_dir, &cfg).unwrap();
        assert!(imp_fusion.is_some());
        assert!(imp_spec.tail_fusion);
        let probe = probe_solospec_teacher_cache_with_fusion(
            &draft,
            &tcache,
            &[0, 1],
            Some(&imp_lora),
            imp_fusion.as_ref(),
            None,
            4,
            0,
            0,
            false,
            None,
            GlimmerBackend::Cpu,
        )
        .unwrap();
        assert_eq!(probe["ok"], true);
    }

    #[test]
    fn on_policy_carry_ignores_teacher_topk_at_rejected_suffix() {
        let cfg = GlimmerConfig::tiny();
        let body = GlimmerBody::random_seeded(cfg.clone(), 909);
        let dir = tempfile::tempdir().unwrap();
        let model_dir = dir.path().join("model");
        write_synthetic_glimmer_dir(&model_dir, &body);

        let rows = vec![GlimmerSitRow {
            ids: vec![1, 5, 9, 13, 17, 21, 25, 29],
            loss_mask: vec![false, true, true, true, true, true, true, false],
        }];
        let draft_layers = vec![0usize, 1usize];
        let cache_a = dir.path().join("tcache_a");
        let cache_b = dir.path().join("tcache_b");
        build_solospec_teacher_cache(&model_dir, &cfg, &rows, &draft_layers, 8, None, None, &cache_a, GlimmerBackend::Cpu).unwrap();

        // Clone cache_a into cache_b and scramble teacher topk_ids/probs at positions 2..6
        // (strictly beyond tick 0's and tick 1's accepted prefix when raw_acc == 0).
        std::fs::create_dir_all(&cache_b).unwrap();
        std::fs::copy(cache_a.join("meta.json"), cache_b.join("meta.json")).unwrap();
        let st_bytes = std::fs::read(cache_a.join("solospec_cache.safetensors")).unwrap();
        let st = SafeTensors::deserialize(&st_bytes).unwrap();
        let mut rebuilt: Vec<(String, StDtype, Vec<usize>, Vec<u8>)> = Vec::new();
        for (name, tv) in st.tensors() {
            let mut data = tv.data().to_vec();
            if name == "r.0.topk_ids" {
                let k = tv.shape()[1];
                for pos in 2..tv.shape()[0] {
                    for j in 0..k {
                        let new_id = ((pos * 13 + j * 7 + 3) % cfg.vocab_size) as u32;
                        let off = (pos * k + j) * 4;
                        data[off..off + 4].copy_from_slice(&new_id.to_le_bytes());
                    }
                }
            } else if name == "r.0.topk_probs" {
                let k = tv.shape()[1];
                for pos in 2..tv.shape()[0] {
                    let w = 1.0f32 / (k as f32);
                    for j in 0..k {
                        let off = (pos * k + j) * 4;
                        data[off..off + 4].copy_from_slice(&w.to_le_bytes());
                    }
                }
            }
            rebuilt.push((name.to_string(), tv.dtype(), tv.shape().to_vec(), data));
        }
        let views: Vec<(&str, TensorView<'_>)> = rebuilt
            .iter()
            .map(|(n, dt, sh, b)| (n.as_str(), TensorView::new(*dt, sh.clone(), b).unwrap()))
            .collect();
        safetensors::serialize_to_file(views, None, &cache_b.join("solospec_cache.safetensors")).unwrap();

        let tc_a = GlimmerTeacherCache::open(&cache_a).unwrap();
        let tc_b = GlimmerTeacherCache::open(&cache_b).unwrap();
        let draft = GlimmerDraftBody::load_from_dir(&model_dir, cfg.clone(), &draft_layers).unwrap();

        let base_opts = |carry_mode: SoloSpecCarryMode| GlimmerSoloSpecSitOpts {
            block_size: 4,
            verify_nodes: 4,
            mask_token_id: 0,
            carry_top_k: 4,
            carry_mode,
            loss_cfg: SoloSpecLossConfig::tv_ce(),
            active_mode: SoloSpecActiveMode::Prefix,
            pos_offset: 0,
            random_pos_offset: false,
            mask_anchor_prob: 0.0,
            rank: 4,
            deploy_rank: 4,
            alpha: 8,
            deploy_alpha: 8,
            draft_layer_ids: draft_layers.clone(),
            tap_layers: Vec::new(),
            fusion_dim: 0,
            tail_fusion: false,
            targets: GlimmerLoraTargets::attn_only(),
            steps: 1,
            lr: 5e-3,
            warmup_steps: 1,
            grad_accum: 1,
            blocks_per_prompt: 2,
            grad_clip: 1.0,
            weight_decay: 0.0,
            val_frac: 0.0,
            save_every: 0,
            profile_steps: false,
            seed: 55,
        };

        // Sanity check: confirm oracle mode leaks scrambled teacher topk_ids at pos 2.. into tick 1!
        let (lora_oa, _, rep_oa) = run_cached_solospec_sit(&draft, &tc_a, &[0], &[], &base_opts(SoloSpecCarryMode::Oracle), None, None, None, None, "tiny", GlimmerBackend::Cpu).unwrap();
        let (lora_ob, _, rep_ob) = run_cached_solospec_sit(&draft, &tc_b, &[0], &[], &base_opts(SoloSpecCarryMode::Oracle), None, None, None, None, "tiny", GlimmerBackend::Cpu).unwrap();
        assert_eq!(rep_oa.initial_mean_acc, 0.0, "expected raw_acc==0 for random tiny draft");
        assert!(
            (rep_oa.final_loss - rep_ob.final_loss).abs() > 1e-6
                || lora_oa.layers[0].q.as_ref().unwrap().b != lora_ob.layers[0].q.as_ref().unwrap().b,
            "oracle carry should have leaked scrambled teacher topk_ids"
        );

        // On-policy mode MUST produce bit-exact identical loss and LoRA weights.
        let (lora_pa, _, rep_pa) = run_cached_solospec_sit(&draft, &tc_a, &[0], &[], &base_opts(SoloSpecCarryMode::OnPolicy), None, None, None, None, "tiny", GlimmerBackend::Cpu).unwrap();
        let (lora_pb, _, rep_pb) = run_cached_solospec_sit(&draft, &tc_b, &[0], &[], &base_opts(SoloSpecCarryMode::OnPolicy), None, None, None, None, "tiny", GlimmerBackend::Cpu).unwrap();
        assert_eq!(rep_pa.final_loss, rep_pb.final_loss, "on-policy carry leaked teacher topk_ids into loss!");
        for (la, lb) in lora_pa.layers.iter().zip(&lora_pb.layers) {
            if let (Some(ma), Some(mb)) = (&la.q, &lb.q) {
                assert_eq!(ma.a, mb.a, "on-policy carry leaked teacher topk_ids into q.a!");
                assert_eq!(ma.b, mb.b, "on-policy carry leaked teacher topk_ids into q.b!");
            }
        }

        // Verify Vulkan head_rows_topk matches CPU TopKCarry::from_logits_f64.
        if let Ok(vk) = crate::glimmer::vk_mm::GlimmerVulkan::new() {
            let (lora_vk, _, rep_vk) = run_cached_solospec_sit(&draft, &tc_a, &[0], &[], &base_opts(SoloSpecCarryMode::OnPolicy), None, None, None, None, "tiny", GlimmerBackend::Vulkan(&vk)).unwrap();
            assert!((rep_pa.final_loss - rep_vk.final_loss).abs() < 1e-4, "vk on-policy loss mismatch: {} vs {}", rep_pa.final_loss, rep_vk.final_loss);
            let mut max_diff = 0.0f32;
            for (lc, lv) in lora_pa.layers.iter().zip(&lora_vk.layers) {
                if let (Some(mc), Some(mv)) = (&lc.q, &lv.q) {
                    for (&a, &b) in mc.b.iter().zip(mv.b.iter()) {
                        max_diff = max_diff.max((a - b).abs());
                    }
                }
            }
            assert!(max_diff < 1e-4, "vk on-policy LoRA mismatch: {max_diff}");
        }
    }
}
