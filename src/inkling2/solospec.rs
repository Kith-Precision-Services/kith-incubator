// SPDX-License-Identifier: Apache-2.0
//! Clean-room SoloSpec block-diffusion draft primitives, routing, prediction carry, SVD rank compression,
//! and PEFT + `solospec_config.json` + Annul GGUF LoRA sidecar export for Inkling-2 (looped Mini / Vellum
//! and non-looped Small / Inkwell).
//!
//! Components:
//! - **1-Loop Lossy Draft Schedule** (`DraftSchedule`): prelude `0..loop_start` -> single looped core
//!   `loop_start..loop_end` reading the verifier's last-loop KV & ShortConv state -> coda `loop_end..n_layers`
//!   (halving 48 -> 24 visits on 3-pass looped models; single full pass on non-looped models).
//! - **Bidirectional Block Attention Mask** (`BlockMaskMode`, `RelBiasNegMode`): causal over prefix KV,
//!   bidirectional inside the `B`-token draft block, with config-gated `dist < 0` relative bias (`Zero` vs `AbsDist`).
//! - **Block-Shared Top-Ke MoE Routing** (`BlockMoeRoutingConfig`, `route_block_shared_moe`): early-position
//!   reserve `delta_e` + depth-weighted router pool + `eta = 0.8` damped renormalization.
//! - **Verifier Top-K Prediction Carry** (`TopKCarry`, `build_draft_block_embeddings`): soft embedding
//!   `sum_v pi(v) E[v]` for rejected suffix `1 <= j < B - a`, bonus token at `j = 0`, mask token on remaining tail.
//! - **Exact QR-SVD Rank Compression** (`svd_compress_lora`, `compress_adapter_svd`): compresses trained rank
//!   `r_train -> r_deploy` via thin QR + tiny `r x r` Jacobi SVD (Eckart-Young optimal).
//! - **PEFT + `solospec_config.json` + GGUF Sidecar Export/Import**: supports both TML (`model.llm.layers.<l>.attn.*`)
//!   and HF (`model.layers.<l>.self_attn.*`) PEFT naming plus Annul's `vellum_solospec.hpp` GGUF naming
//!   (`blk.<l>.attn_{q,k,v,output,rel,gate,sink_proj}.lora_{a,b}`).

use std::collections::BTreeMap;
use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::lora::gguf::{self, TypedTensor, Value, TYPE_F32};
use crate::lora::{
    gguf_name, hf_short_name, resolve_module_for_layers, tml_name, InitRng, Mat, PeftAdapter,
    PeftConfig, Proj, Targets,
};
use crate::loss::{
    softmax_and_log_softmax, SoloSpecLossConfig, SoloSpecLossKind, DEFAULT_LAMBDA_CE,
    DEFAULT_LAMBDA_TV,
};

use super::adapter::{Adapter, OprojLora};
use super::body::{Attn, Body, Gate, InNorm, Layer, Sconv};
use super::config::Config;
use super::forward::Visit;
use super::held::Tensor;
use super::BodyError;

/// SoloSpec config schema version written to `solospec_config.json`.
pub const SOLOSPEC_FORMAT_VERSION: u32 = 1;
/// Filename for the SoloSpec sidecar configuration beside PEFT adapters.
pub const SOLOSPEC_CONFIG_FILE: &str = "solospec_config.json";
/// Default MoE damped renormalization factor `eta`.
pub const DEFAULT_MOE_RENORM_ETA: f64 = 0.8;
/// Default early-position expert reserve `delta_e`.
pub const DEFAULT_MOE_EARLY_RESERVE: usize = 4;
/// Default block depth decay `beta` for depth-weighted MoE pooling.
pub const DEFAULT_MOE_DEPTH_DECAY: f64 = 0.25;

/// Attention mask mode inside the `B`-token draft block (prefix KV is always causal).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BlockMaskMode {
    /// Standard causal attention across prefix and draft block (`j <= i`).
    Causal,
    /// Causal over prefix KV (`j < P`), bidirectional inside the `B`-token draft block (`P <= i, j < P + B`).
    BidirectionalBlock,
}

/// How Inkling-2's relative position bias handles negative distances `dist = i - j < 0`
/// (which arise when bidirectional draft queries attend to future keys inside the block).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RelBiasNegMode {
    /// Zero relative bias whenever `j > i` (`dist < 0`).
    Zero,
    /// Symmetric distance lookup using `|i - j|` when `|i - j| < extent`.
    AbsDist,
}

/// PEFT module naming scheme for SoloSpec exports.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PeftNaming {
    /// TML canonical names: `model.llm.layers.<l>.attn.{wq_du,wk_dv,wv_dv,wo_ud,wr_du,gate_attn,attn_sink_proj}`.
    Tml,
    /// Standard HF PEFT names: `model.layers.<l>.self_attn.{q_proj,k_proj,v_proj,o_proj,r_proj,gate_proj,sink_proj}`.
    Hf,
}

/// GGUF LoRA tensor naming scheme for Annul sidecars.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GgufLoraNaming {
    /// Annul `vellum_solospec.hpp` contract: `blk.<l>.attn_{q,k,v,output,rel,gate,sink_proj}.lora_{a,b}`.
    SoloSpec,
    /// Legacy `.weight` form: `blk.<l>.attn_{q,k,v,output,rel,gate,sink_proj}.weight.lora_{a,b}`.
    WithWeightSuffix,
}

/// Configuration for block-shared Top-Ke MoE routing during draft block execution.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct BlockMoeRoutingConfig {
    /// Maximum shared expert pool size `K_e` across the draft block (`None` = standard per-token unconstrained routing).
    pub top_ke: Option<usize>,
    /// Early-position expert reserve `delta_e` guaranteed from the earliest draft token(s).
    pub early_reserve: usize,
    /// Exponential position decay `beta >= 0` (`weight(j) = exp(-beta * j)`) for pool aggregation.
    pub depth_decay: f64,
    /// Damped renormalization blend `eta in [0, 1]` (`0.8` default):
    /// `Z_eff = eta * Z_pool + (1 - eta) * Z_full`.
    pub renorm_eta: f64,
}

impl Default for BlockMoeRoutingConfig {
    fn default() -> Self {
        Self {
            top_ke: None,
            early_reserve: DEFAULT_MOE_EARLY_RESERVE,
            depth_decay: DEFAULT_MOE_DEPTH_DECAY,
            renorm_eta: DEFAULT_MOE_RENORM_ETA,
        }
    }
}

impl BlockMoeRoutingConfig {
    pub fn validate(&self) -> Result<(), BodyError> {
        if let Some(ke) = self.top_ke {
            if ke == 0 {
                return Err(BodyError::Config("moe_block_top_ke must be >= 1 when set".into()));
            }
        }
        if !self.depth_decay.is_finite() || self.depth_decay < 0.0 {
            return Err(BodyError::Config(format!(
                "moe_depth_decay must be finite and >= 0, got {}",
                self.depth_decay
            )));
        }
        if !self.renorm_eta.is_finite() || !(0.0..=1.0).contains(&self.renorm_eta) {
            return Err(BodyError::Config(format!(
                "moe_renorm_eta must be finite in [0, 1], got {}",
                self.renorm_eta
            )));
        }
        Ok(())
    }
}

/// Complete SoloSpec draft adapter configuration written to `solospec_config.json`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SoloSpecConfig {
    pub format_version: u32,
    pub architecture: String,
    pub block_size: usize,
    pub mask_token_id: u32,
    pub draft_loop_passes: usize,
    pub verifier_loop_passes: usize,
    pub block_mask_mode: BlockMaskMode,
    pub rel_bias_neg_mode: RelBiasNegMode,
    pub moe: BlockMoeRoutingConfig,
    pub carry_top_k: usize,
    pub loss_kind: SoloSpecLossKind,
    pub lambda_tv: f64,
    pub lambda_ce: f64,
    pub gamma: f64,
    pub lora_rank_train: usize,
    pub lora_rank_deploy: usize,
    pub lora_alpha: u32,
    pub target_projections: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub layers: Option<Vec<usize>>,
}

impl SoloSpecConfig {
    /// Build a default SoloSpec config matching an Inkling-2 body config (looped or non-looped).
    pub fn for_body(cfg: &Config, block_size: usize, mask_token_id: u32, rank: usize, alpha: u32) -> Self {
        Self {
            format_version: SOLOSPEC_FORMAT_VERSION,
            architecture: "inkling2".into(),
            block_size,
            mask_token_id,
            draft_loop_passes: 1,
            verifier_loop_passes: cfg.loop_num_passes,
            block_mask_mode: BlockMaskMode::BidirectionalBlock,
            rel_bias_neg_mode: RelBiasNegMode::Zero,
            moe: BlockMoeRoutingConfig::default(),
            carry_top_k: 16,
            loss_kind: SoloSpecLossKind::TvCe,
            lambda_tv: DEFAULT_LAMBDA_TV,
            lambda_ce: DEFAULT_LAMBDA_CE,
            gamma: 0.0,
            lora_rank_train: rank,
            lora_rank_deploy: rank,
            lora_alpha: alpha,
            target_projections: Proj::ALL_SOLOSPEC
                .iter()
                .map(|p| p.gguf_stem().to_string())
                .collect(),
            layers: None,
        }
    }

    pub fn loss_config(&self) -> SoloSpecLossConfig {
        SoloSpecLossConfig {
            kind: self.loss_kind,
            lambda_tv: self.lambda_tv,
            lambda_ce: self.lambda_ce,
            gamma: self.gamma,
            ..SoloSpecLossConfig::default()
        }
    }

    pub fn validate(&self) -> Result<(), BodyError> {
        if self.block_size == 0 {
            return Err(BodyError::Config("solospec block_size must be >= 1".into()));
        }
        if self.draft_loop_passes == 0 || self.verifier_loop_passes == 0 {
            return Err(BodyError::Config("draft_loop_passes and verifier_loop_passes must be >= 1".into()));
        }
        if self.lora_rank_train == 0 || self.lora_rank_deploy == 0 {
            return Err(BodyError::Config("lora_rank_train and lora_rank_deploy must be >= 1".into()));
        }
        if self.lora_rank_deploy > self.lora_rank_train {
            return Err(BodyError::Config(format!(
                "lora_rank_deploy ({}) exceeds lora_rank_train ({})",
                self.lora_rank_deploy, self.lora_rank_train
            )));
        }
        self.moe.validate()?;
        self.loss_config()
            .validate()
            .map_err(|e| BodyError::Config(format!("solospec loss config: {e}")))?;
        Ok(())
    }

    pub fn to_json(&self) -> Result<String, BodyError> {
        let mut s = serde_json::to_string_pretty(self)
            .map_err(|e| BodyError::Config(format!("serialize solospec_config: {e}")))?;
        s.push('\n');
        Ok(s)
    }

    pub fn from_json(text: &str) -> Result<Self, BodyError> {
        let cfg: Self = serde_json::from_str(text)
            .map_err(|e| BodyError::Config(format!("parse solospec_config: {e}")))?;
        cfg.validate()?;
        Ok(cfg)
    }
}

// ---- 1-Loop Lossy Draft Schedule -----------------------------------------------------------------------------------

/// Execution schedule for SoloSpec draft forward vs full verifier forward.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DraftSchedule {
    /// Ordered layer visits executed by the draft pass (`len == n_layers` for 1-loop draft).
    pub visits: Vec<Visit>,
    /// True when the underlying body is a multi-pass looped model (`loop_num_passes > 1`).
    pub is_looped_body: bool,
    /// Total layer visits of the full verifier pass (e.g. 48 for 24L 3-pass looped Mini; 24 for non-looped).
    pub verifier_visits: usize,
    /// Total layer visits of the SoloSpec draft pass (e.g. 24 for both Mini and Small).
    pub draft_visits: usize,
    /// Per physical layer `l in 0..n_layers`, which verifier pass's KV & ShortConv state the draft reads:
    /// - `0` for unlooped prelude (`0..loop_start`) and coda (`loop_end..n_layers`),
    /// - `cfg.loop_num_passes` (the verifier's LAST loop pass) for looped core layers (`loop_start..loop_end`).
    pub kv_source_pass: Vec<usize>,
}

impl DraftSchedule {
    /// Construct the 1-loop lossy draft schedule for a looped Inkling-2 body, or the single full pass
    /// for a non-looped body (`loop_num_passes == 1`).
    pub fn for_config(cfg: &Config) -> Self {
        let (s, e) = (cfg.loop_layer_index_start, cfg.loop_layer_index_end);
        let is_looped_body = cfg.loop_num_passes > 1;
        let mut visits = Vec::with_capacity(cfg.num_hidden_layers);
        let mut kv_source_pass = Vec::with_capacity(cfg.num_hidden_layers);
        for l in 0..cfg.num_hidden_layers {
            if (s..e).contains(&l) {
                visits.push(Visit { layer: l, pass: 1 });
                kv_source_pass.push(cfg.loop_num_passes);
            } else {
                visits.push(Visit { layer: l, pass: 0 });
                kv_source_pass.push(0);
            }
        }
        let core_len = e - s;
        let verifier_visits = (cfg.num_hidden_layers - core_len) + core_len * cfg.loop_num_passes;
        let draft_visits = visits.len();
        DraftSchedule {
            visits,
            is_looped_body,
            verifier_visits,
            draft_visits,
            kv_source_pass,
        }
    }
}

// ---- Verifier Prefix KV & ShortConv Cache --------------------------------------------------------------------------

/// Cached per-layer verifier prefix KV and ShortConv tail states captured from `kv_source_pass[l]`.
#[derive(Clone, Debug)]
pub struct LayerPrefixCache {
    pub layer: usize,
    /// Verifier pass from which this layer's KV & ShortConv state was captured (`0` or `loop_num_passes`).
    pub source_pass: usize,
    /// Cached keys `[prefix_len, nkv * hd]` (after ShortConv and L2-clip head_norm).
    pub k: Vec<f64>,
    /// Cached values `[prefix_len, nkv * hd]` (after ShortConv and RMSNorm).
    pub v: Vec<f64>,
    /// Last `tail_len = min(prefix_len, conv_k - 1)` pre-conv key inputs `[tail_len, nkv * hd]`.
    pub k_conv_tail: Vec<f64>,
    /// Last `tail_len` pre-conv value inputs `[tail_len, nkv * hd]`.
    pub v_conv_tail: Vec<f64>,
    /// Last `tail_len` pre-conv post-attention inputs `[tail_len, hidden]`.
    pub post_attn_conv_tail: Vec<f64>,
    /// Last `tail_len` pre-conv post-MLP inputs `[tail_len, hidden]`.
    pub post_mlp_conv_tail: Vec<f64>,
}

/// Complete prefix cache produced by a full verifier pass over `prefix_len` tokens.
#[derive(Clone, Debug)]
pub struct VerifierPrefixCache {
    pub prefix_len: usize,
    pub conv_tail_len: usize,
    pub layers: Vec<LayerPrefixCache>,
    /// Verifier final normalized hidden states `[prefix_len, hidden]`.
    pub verifier_hidden: Vec<f64>,
}

// ---- Block-Shared Top-Ke MoE Routing -------------------------------------------------------------------------------

/// Result of block-shared Top-Ke MoE routing over a `B`-token draft block at one layer.
#[derive(Clone, Debug)]
pub struct BlockMoeRouting {
    /// Selected shared expert pool (size `<= K_e`, ordered by reserve then aggregate score).
    pub pool: Vec<usize>,
    /// Per block token `j in 0..B`: list of `(expert_id, weight)` pairs (all `expert_id in pool`).
    pub token_routes: Vec<Vec<(usize, f64)>>,
    /// Number of distinct experts actually routed across all tokens in the block (`<= pool.len()`).
    pub unique_experts_used: usize,
}

/// Route a `B`-token block through a shared Top-Ke MoE expert pool with early-position reserve `delta_e`,
/// exponential depth-weighted router pooling, and `eta`-damped weight renormalization.
///
/// - `scores`: row-major `[block_len, n_experts]` post-sigmoid router scores `s_{j, e}`.
/// - `bias`: `[n_experts]` `e_score_correction_bias` `b_e` (selection key is `s_{j, e} + b_e`).
pub fn route_block_shared_moe(
    scores: &[f64],
    bias: &[f64],
    block_len: usize,
    n_experts: usize,
    top_k: usize,
    route_scale: f64,
    cfg: &BlockMoeRoutingConfig,
) -> Result<BlockMoeRouting, BodyError> {
    cfg.validate()?;
    if block_len == 0 || n_experts == 0 || top_k == 0 || top_k > n_experts {
        return Err(BodyError::Walk(format!(
            "invalid MoE shape: block_len={block_len}, n_experts={n_experts}, top_k={top_k}"
        )));
    }
    if scores.len() != block_len * n_experts || bias.len() != n_experts {
        return Err(BodyError::Walk(format!(
            "MoE router buffers mismatch: scores={} bias={} for [{block_len}, {n_experts}]",
            scores.len(),
            bias.len()
        )));
    }

    let rank_token = |j: usize| -> Vec<usize> {
        let row = &scores[j * n_experts..(j + 1) * n_experts];
        let mut order: Vec<usize> = (0..n_experts).collect();
        order.sort_by(|&a, &b| {
            let ka = row[a] + bias[a];
            let kb = row[b] + bias[b];
            kb.partial_cmp(&ka)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.cmp(&b))
        });
        order
    };

    // Unconstrained path when top_ke is None: exact standard Inkling-2 per-token top-k routing.
    let Some(raw_ke) = cfg.top_ke else {
        let mut used = vec![false; n_experts];
        let mut token_routes = Vec::with_capacity(block_len);
        for j in 0..block_len {
            let row = &scores[j * n_experts..(j + 1) * n_experts];
            let order = rank_token(j);
            let chosen = &order[..top_k];
            let z: f64 = chosen.iter().map(|&e| row[e]).sum::<f64>() + 1e-20;
            let routes: Vec<(usize, f64)> = chosen
                .iter()
                .map(|&e| {
                    used[e] = true;
                    (e, row[e] / z * route_scale)
                })
                .collect();
            token_routes.push(routes);
        }
        let pool: Vec<usize> = (0..n_experts).filter(|&e| used[e]).collect();
        let unique_experts_used = pool.len();
        return Ok(BlockMoeRouting {
            pool,
            token_routes,
            unique_experts_used,
        });
    };

    let ke = raw_ke.min(n_experts);
    let reserve_target = cfg.early_reserve.min(ke);
    let mut in_pool = vec![false; n_experts];
    let mut pool = Vec::with_capacity(ke);

    // 1. Early-position reserve delta_e: guarantee earliest block position(s)' top experts first.
    let token_orders: Vec<Vec<usize>> = (0..block_len).map(rank_token).collect();
    if reserve_target > 0 {
        'reserve: for order in &token_orders {
            for &e in order.iter().take(top_k) {
                if !in_pool[e] {
                    in_pool[e] = true;
                    pool.push(e);
                    if pool.len() >= reserve_target {
                        break 'reserve;
                    }
                }
            }
        }
    }

    // 2. Depth-weighted router pool fill for remaining (ke - pool.len()) slots.
    if pool.len() < ke {
        let mut agg = vec![0.0f64; n_experts];
        for j in 0..block_len {
            let w_pos = (-cfg.depth_decay * (j as f64)).exp();
            let row = &scores[j * n_experts..(j + 1) * n_experts];
            for e in 0..n_experts {
                agg[e] += w_pos * (row[e] + bias[e]);
            }
        }
        let mut candidates: Vec<usize> = (0..n_experts).filter(|&e| !in_pool[e]).collect();
        candidates.sort_by(|&a, &b| {
            agg[b]
                .partial_cmp(&agg[a])
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.cmp(&b))
        });
        for e in candidates {
            if pool.len() >= ke {
                break;
            }
            in_pool[e] = true;
            pool.push(e);
        }
    }

    // 3. Per-token top-k within the shared pool + eta-damped renormalization.
    let k_eff = top_k.min(pool.len());
    let mut used = vec![false; n_experts];
    let mut token_routes = Vec::with_capacity(block_len);
    for (j, order) in token_orders.iter().enumerate() {
        let row = &scores[j * n_experts..(j + 1) * n_experts];
        let z_full: f64 = order.iter().take(top_k).map(|&e| row[e]).sum();
        let mut chosen = Vec::with_capacity(k_eff);
        for &e in order {
            if in_pool[e] {
                chosen.push(e);
                if chosen.len() == k_eff {
                    break;
                }
            }
        }
        let z_pool: f64 = chosen.iter().map(|&e| row[e]).sum();
        let z_eff = cfg.renorm_eta * z_pool + (1.0 - cfg.renorm_eta) * z_full + 1e-20;
        let routes: Vec<(usize, f64)> = chosen
            .iter()
            .map(|&e| {
                used[e] = true;
                (e, row[e] / z_eff * route_scale)
            })
            .collect();
        token_routes.push(routes);
    }

    let unique_experts_used = used.iter().filter(|&&u| u).count();
    Ok(BlockMoeRouting {
        pool,
        token_routes,
        unique_experts_used,
    })
}

// ---- Verifier Top-K Prediction Carry -------------------------------------------------------------------------------

/// Top-K verifier token distribution `(token_id, normalized_prob)` carried into a rejected suffix slot.
#[derive(Clone, Debug, PartialEq)]
pub struct TopKCarry {
    pub entries: Vec<(u32, f64)>,
}

impl TopKCarry {
    /// Extract top-K `(token_id, pi)` pairs from a probability row, renormalized so `sum pi == 1`.
    pub fn from_probs(probs: &[f64], top_k: usize) -> Result<Self, BodyError> {
        if probs.is_empty() || top_k == 0 {
            return Err(BodyError::Walk(format!(
                "invalid TopKCarry: vocab={} top_k={top_k}",
                probs.len()
            )));
        }
        let mut idx: Vec<usize> = (0..probs.len()).collect();
        let k = top_k.min(probs.len());
        idx.sort_by(|&a, &b| {
            probs[b]
                .partial_cmp(&probs[a])
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.cmp(&b))
        });
        let mut sum = 0.0f64;
        let mut raw = Vec::with_capacity(k);
        for &v in idx.iter().take(k) {
            let p = probs[v];
            if !p.is_finite() || p < 0.0 {
                return Err(BodyError::Walk(format!("non-finite or negative prob {p} at token {v}")));
            }
            raw.push((v as u32, p));
            sum += p;
        }
        if sum <= 0.0 {
            return Err(BodyError::Walk("top-k probabilities sum to 0".into()));
        }
        let entries = raw.into_iter().map(|(id, p)| (id, p / sum)).collect();
        Ok(TopKCarry { entries })
    }

    /// Extract top-K `(token_id, pi)` pairs directly from raw logits.
    pub fn from_logits(logits: &[f64], top_k: usize) -> Result<Self, BodyError> {
        let (probs, _) = softmax_and_log_softmax(logits)
            .map_err(|e| BodyError::Walk(format!("carry softmax: {e}")))?;
        Self::from_probs(&probs, top_k)
    }
}

/// Build the `[block_size, hidden]` input embeddings (with `embed_norm` applied) for a SoloSpec draft block:
/// - `j = 0`: hard embedding of `bonus_token` (the verifier's accepted/corrected next token),
/// - `1 <= j < block_size - accepted`: soft prediction carry `sum_v pi(v) E[v]` from `rejected_suffix_carry[j - 1]`,
/// - `max(1, block_size - accepted) <= j < block_size`: hard embedding of `mask_token_id`.
pub fn build_draft_block_embeddings(
    body: &Body,
    bonus_token: u32,
    accepted: usize,
    block_size: usize,
    mask_token_id: u32,
    rejected_suffix_carry: &[TopKCarry],
) -> Result<Vec<f64>, BodyError> {
    if block_size == 0 {
        return Err(BodyError::Walk("block_size must be >= 1".into()));
    }
    if accepted > block_size {
        return Err(BodyError::Walk(format!(
            "accepted ({accepted}) exceeds block_size ({block_size})"
        )));
    }
    let h = body.cfg.hidden_size;
    let vocab = body.cfg.vocab_size;
    let check_id = |id: u32| -> Result<usize, BodyError> {
        let u = id as usize;
        if u >= vocab {
            return Err(BodyError::Walk(format!("token {id} is outside vocab ({vocab})")));
        }
        Ok(u)
    };
    let bonus = check_id(bonus_token)?;
    let mask = check_id(mask_token_id)?;

    let mut raw = vec![0.0f64; block_size * h];
    let write_hard = |dst: &mut [f64], tok: usize| {
        for i in 0..h {
            dst[i] = body.embed.at(tok * h + i) as f64;
        }
    };

    // j = 0: bonus / corrected token
    write_hard(&mut raw[0..h], bonus);

    // 1 <= j < B - a: soft prediction carry (when provided)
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
                            return Err(BodyError::Walk(format!("invalid carry weight {pi}")));
                        }
                        w_sum += pi;
                        for i in 0..h {
                            dst[i] += pi * (body.embed.at(u * h + i) as f64);
                        }
                    }
                    if w_sum <= 0.0 {
                        return Err(BodyError::Walk(format!("carry weights sum to 0 at slot {j}")));
                    }
                    if (w_sum - 1.0).abs() > 1e-6 {
                        for v in dst.iter_mut() {
                            *v /= w_sum;
                        }
                    }
                    continue;
                }
            }
        }
        write_hard(dst, mask);
    }

    Ok(rms_f64(&raw, h, Some(&body.embed_norm), body.cfg.rms_norm_eps))
}

/// Build `[tokens.len(), hidden]` normalized hard embeddings (helper for causal parity checks & training).
pub fn hard_token_embeddings(body: &Body, tokens: &[u32]) -> Result<Vec<f64>, BodyError> {
    if tokens.is_empty() {
        return Err(BodyError::Walk("tokens must be non-empty".into()));
    }
    let h = body.cfg.hidden_size;
    let vocab = body.cfg.vocab_size;
    let mut raw = vec![0.0f64; tokens.len() * h];
    for (ti, &id) in tokens.iter().enumerate() {
        let u = id as usize;
        if u >= vocab {
            return Err(BodyError::Walk(format!("token {id} is outside vocab ({vocab})")));
        }
        for i in 0..h {
            raw[ti * h + i] = body.embed.at(u * h + i) as f64;
        }
    }
    Ok(rms_f64(&raw, h, Some(&body.embed_norm), body.cfg.rms_norm_eps))
}

// ---- Exact f64 math primitives for SoloSpec Draft & Verifier Cache -------------------------------------------------

fn add_into_f64(y: &mut [f64], d: &[f64]) {
    for (a, b) in y.iter_mut().zip(d.iter()) {
        *a += *b;
    }
}

fn linear_f64(x: &[f64], t: usize, w: &Tensor) -> Vec<f64> {
    let (out, inn) = (w.rows(), w.cols());
    let mut y = vec![0.0f64; t * out];
    for ti in 0..t {
        let xrow = &x[ti * inn..(ti + 1) * inn];
        for o in 0..out {
            let mut acc = 0.0f64;
            let row = o * inn;
            for i in 0..inn {
                acc += xrow[i] * (w.at(row + i) as f64);
            }
            y[ti * out + o] = acc;
        }
    }
    y
}

fn mm_slice_f64(x: &[f64], t: usize, w: &Tensor, off: usize, out: usize, inn: usize) -> Vec<f64> {
    let mut y = vec![0.0f64; t * out];
    for ti in 0..t {
        let xrow = &x[ti * inn..(ti + 1) * inn];
        for o in 0..out {
            let mut acc = 0.0f64;
            let row = off + o * inn;
            for i in 0..inn {
                acc += xrow[i] * (w.at(row + i) as f64);
            }
            y[ti * out + o] = acc;
        }
    }
    y
}

fn wear_f64(
    y: &mut [f64],
    x: &[f64],
    t: usize,
    cfg: &Config,
    ad: Option<&Adapter>,
    proj: Proj,
    layer: usize,
    pass: usize,
) {
    let Some(ad) = ad else { return };
    let (out, inn) = Adapter::dims(cfg, proj, layer);
    for s in ad.on(proj, layer, pass) {
        if let Some(d) = &s.masked {
            for ti in 0..t {
                for o in 0..out {
                    let mut acc = 0.0f64;
                    for i in 0..inn {
                        acc += x[ti * inn + i] * d[o * inn + i];
                    }
                    y[ti * out + o] += acc;
                }
            }
        } else {
            let mut mid = vec![0.0f64; t * s.r];
            for ti in 0..t {
                for k in 0..s.r {
                    let mut acc = 0.0f64;
                    for i in 0..inn {
                        acc += x[ti * inn + i] * s.a[k * inn + i];
                    }
                    mid[ti * s.r + k] = acc;
                }
            }
            let sc = s.scale();
            for ti in 0..t {
                for o in 0..out {
                    let mut acc = 0.0f64;
                    for k in 0..s.r {
                        acc += mid[ti * s.r + k] * s.b[o * s.r + k];
                    }
                    y[ti * out + o] += acc * sc;
                }
            }
        }
    }
}

fn rms_f64(x: &[f64], d: usize, w: Option<&Tensor>, eps: f64) -> Vec<f64> {
    let mut y = vec![0.0f64; x.len()];
    for (row, out) in x.chunks_exact(d).zip(y.chunks_exact_mut(d)) {
        let ss: f64 = row.iter().map(|v| v * v).sum();
        let inv = 1.0 / (ss / (d as f64) + eps).sqrt();
        for (i, (&v, o)) in row.iter().zip(out.iter_mut()).enumerate() {
            *o = match w {
                Some(w) => (w.at(i) as f64) * (v * inv),
                None => v * inv,
            };
        }
    }
    y
}

fn softcap_f64(x: f64, cap: f64) -> f64 {
    (x / cap).tanh() * cap
}

fn sigmoid_f64(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}

#[allow(clippy::too_many_arguments)]
fn head_norm_offset_f64(
    x: &mut [f64],
    t: usize,
    pos_offset: usize,
    heads: usize,
    d: usize,
    scale: Option<&Tensor>,
    thr: f64,
    log: Option<(f64, usize)>,
) {
    let eps = 1e-6f64;
    for ti in 0..t {
        let abs_pos = pos_offset + ti;
        let tau = log.map(|(alpha, floor)| {
            let ratio = ((abs_pos + 1) as f64 / floor as f64).max(1.0);
            1.0 + alpha * ratio.ln()
        });
        for h in 0..heads {
            let v = &mut x[(ti * heads + h) * d..(ti * heads + h + 1) * d];
            if let Some(s) = scale {
                for (i, e) in v.iter_mut().enumerate() {
                    *e *= s.at(h * d + i) as f64;
                }
            }
            let ss: f64 = v.iter().map(|e| e * e).sum();
            let f = (thr / (ss.sqrt() + eps)).min(1.0);
            for e in v.iter_mut() {
                *e *= f;
            }
            if let Some(tau) = tau {
                for e in v.iter_mut() {
                    *e *= tau;
                }
            }
        }
    }
}

/// Causal static ShortConv over `[tail || x]` returning the `t` output rows corresponding to `x`.
fn static_conv_with_tail_f64(tail: &[f64], tail_len: usize, x: &[f64], t: usize, c: usize, w: &Tensor, k: usize) -> Vec<f64> {
    let norm = ((k + 1) as f64).sqrt();
    let get = |pos: isize, ch: usize| -> f64 {
        let idx = pos + (tail_len as isize);
        if idx < 0 {
            0.0
        } else if (idx as usize) < tail_len {
            tail[(idx as usize) * c + ch]
        } else {
            x[(idx as usize - tail_len) * c + ch]
        }
    };
    let mut y = vec![0.0f64; t * c];
    for ti in 0..t {
        for ch in 0..c {
            let mut acc = 0.0f64;
            for j in 0..k {
                let src = (ti as isize) - ((k - 1) as isize) + (j as isize);
                acc += (w.at(ch * k + j) as f64) * get(src, ch);
            }
            y[ti * c + ch] = (acc + x[ti * c + ch]) / norm;
        }
    }
    y
}

/// Causal dynamic ShortConv over `[tail || x]` returning the `t` output rows corresponding to `x`.
#[allow(clippy::too_many_arguments)]
fn dynamic_conv_with_tail_f64(
    tail: &[f64],
    tail_len: usize,
    x: &[f64],
    dyn_in: &[f64],
    t: usize,
    c: usize,
    heads: usize,
    sw: &Tensor,
    proj: &Tensor,
    k: usize,
) -> Vec<f64> {
    let dw = linear_f64(dyn_in, t, proj);
    let per = c / heads;
    let norm = ((2 * k + 1) as f64).sqrt();
    let mut y = vec![0.0f64; t * c];
    for ti in 0..t {
        for ch in 0..c {
            let head = ch / per;
            let mut acc = 0.0f64;
            let max_lag = k.min(tail_len + ti + 1);
            for lag in 0..max_lag {
                let tap = (sw.at(lag * c + ch) as f64) + dw[ti * heads * k + head * k + lag];
                let src = if lag <= ti {
                    x[(ti - lag) * c + ch]
                } else {
                    tail[(tail_len + ti - lag) * c + ch]
                };
                acc += src * tap;
            }
            y[ti * c + ch] = (acc + x[ti * c + ch]) / norm;
        }
    }
    y
}

fn take_tail(x: &[f64], t: usize, c: usize, tail_len: usize) -> Vec<f64> {
    if tail_len == 0 || t == 0 {
        return Vec::new();
    }
    let start = t.saturating_sub(tail_len);
    x[start * c..t * c].to_vec()
}

fn attn_res_f64(blocks: &[Vec<f64>], partial: &[f64], t: usize, h: usize, queries: &Tensor, q_off: usize, nq: usize) -> Vec<Vec<f64>> {
    let ns = blocks.len() + 1;
    let srcs: Vec<Vec<f64>> = blocks
        .iter()
        .map(|b| rms_f64(b, h, None, 1e-6))
        .chain(std::iter::once(rms_f64(partial, h, None, 1e-6)))
        .collect();
    let scale = (h as f64).powf(-0.5);
    let mut out = vec![vec![0.0f64; t * h]; nq];
    let mut logits = vec![0.0f64; ns];
    for ti in 0..t {
        for (qi, o) in out.iter_mut().enumerate() {
            let qb = q_off + qi * h;
            let mut m = f64::NEG_INFINITY;
            for (s, l) in srcs.iter().zip(logits.iter_mut()) {
                let mut acc = 0.0f64;
                for i in 0..h {
                    acc += (queries.at(qb + i) as f64) * s[ti * h + i];
                }
                *l = acc * scale;
                if *l > m {
                    m = *l;
                }
            }
            let mut z = 0.0f64;
            for l in logits.iter_mut() {
                *l = (*l - m).exp();
                z += *l;
            }
            for (s, &p) in srcs.iter().zip(logits.iter()) {
                let p = p / z;
                for i in 0..h {
                    o[ti * h + i] += p * s[ti * h + i];
                }
            }
        }
    }
    out
}

fn message_gate_f64(x: &[f64], msg: &[f64], t: usize, h: usize, eps: f64, g: &Gate) -> Vec<f64> {
    let nx = rms_f64(x, h, None, eps);
    let nm = rms_f64(msg, h, None, eps);
    let mut cat = Vec::with_capacity(t * 2 * h);
    for ti in 0..t {
        cat.extend_from_slice(&nx[ti * h..(ti + 1) * h]);
        cat.extend_from_slice(&nm[ti * h..(ti + 1) * h]);
    }
    let low = linear_f64(&cat, t, &g.down);
    let forget = linear_f64(&low, t, &g.forget);
    let gain = linear_f64(&low, t, &g.message);
    (0..t * h)
        .map(|i| (1.0 - forget[i].tanh()) * x[i] + gain[i].tanh() * msg[i])
        .collect()
}

/// Core attention over `b` block queries attending to `total = prefix_len + b` keys (`[prefix_kv || block_kv]`),
/// supporting both `BlockMaskMode::Causal` and `BlockMaskMode::BidirectionalBlock`, sliding windows,
/// and config-gated `RelBiasNegMode` (`Zero` vs `AbsDist`).
#[allow(clippy::too_many_arguments)]
pub fn block_attention_core_f64(
    q: &[f64],
    k_all: &[f64],
    v_all: &[f64],
    rel: &[f64],
    sinks: &[f64],
    rel_proj: &Tensor,
    prefix_len: usize,
    block_len: usize,
    nh: usize,
    nkv: usize,
    hd: usize,
    d_rel: usize,
    ext: usize,
    window: Option<usize>,
    mask_mode: BlockMaskMode,
    neg_mode: RelBiasNegMode,
) -> Vec<f64> {
    let total = prefix_len + block_len;
    let scaling = (hd as f64).powf(-0.5);
    let group = nh / nkv;
    let mut out = vec![0.0f64; block_len * nh * hd];
    let mut scores = vec![f64::NEG_INFINITY; total];

    for head in 0..nh {
        let kh = head / group;
        for bi in 0..block_len {
            let abs_i = prefix_len + bi;
            let qv = &q[(bi * nh + head) * hd..(bi * nh + head + 1) * hd];
            let rs = &rel[(bi * nh + head) * d_rel..(bi * nh + head + 1) * d_rel];
            let sink = sinks[bi * nh + head];
            let mut m = sink;

            let j_hi = match mask_mode {
                BlockMaskMode::Causal => abs_i + 1,
                BlockMaskMode::BidirectionalBlock => total,
            };
            let j_lo = window.map_or(0, |w| (abs_i + 1).saturating_sub(w));

            for s in scores.iter_mut() {
                *s = f64::NEG_INFINITY;
            }
            for j in j_lo..j_hi {
                if let Some(w) = window {
                    if abs_i.abs_diff(j) >= w {
                        continue;
                    }
                }
                let kv = &k_all[(j * nkv + kh) * hd..(j * nkv + kh + 1) * hd];
                let mut sc = 0.0f64;
                for d in 0..hd {
                    sc += qv[d] * kv[d];
                }
                sc *= scaling;
                let signed_dist = (abs_i as isize) - (j as isize);
                let bias_dist = if signed_dist >= 0 {
                    let d = signed_dist as usize;
                    (d < ext).then_some(d)
                } else {
                    match neg_mode {
                        RelBiasNegMode::Zero => None,
                        RelBiasNegMode::AbsDist => {
                            let d = (-signed_dist) as usize;
                            (d < ext).then_some(d)
                        }
                    }
                };
                if let Some(dist) = bias_dist {
                    let mut b = 0.0f64;
                    for (dr, &rv) in rs.iter().enumerate() {
                        b += rv * (rel_proj.at(dr * ext + dist) as f64);
                    }
                    sc += b;
                }
                scores[j] = sc;
                if sc > m {
                    m = sc;
                }
            }

            let mut z = (sink - m).exp();
            for j in j_lo..j_hi {
                if scores[j].is_finite() {
                    scores[j] = (scores[j] - m).exp();
                    z += scores[j];
                } else {
                    scores[j] = 0.0;
                }
            }
            let dst = &mut out[(bi * nh + head) * hd..(bi * nh + head + 1) * hd];
            for j in j_lo..j_hi {
                let p = scores[j] / z;
                if p == 0.0 {
                    continue;
                }
                let vv = &v_all[(j * nkv + kh) * hd..(j * nkv + kh + 1) * hd];
                for d in 0..hd {
                    dst[d] += p * vv[d];
                }
            }
        }
    }
    out
}

/// Output of a SoloSpec draft forward pass over a `B`-token draft block.
#[derive(Clone, Debug)]
pub struct SoloSpecDraftOut {
    pub block_len: usize,
    pub hidden: Vec<f64>,
    pub logits: Vec<f64>,
    pub schedule: DraftSchedule,
    pub per_layer_unique_experts: Vec<usize>,
}

impl Body {
    /// Run the full verifier forward over `prefix_ids` and cache per-layer KV & ShortConv tails
    /// from each layer's `kv_source_pass[l]` (i.e. pass 0 for prelude/coda, and the LAST loop pass
    /// `loop_num_passes` for looped core layers).
    pub fn build_verifier_prefix_cache(
        &self,
        prefix_ids: &[u32],
        adapter: Option<&Adapter>,
    ) -> Result<VerifierPrefixCache, BodyError> {
        if !self.experts_held() {
            return Err(BodyError::Walk(
                "build_verifier_prefix_cache requires held experts (open_body / load_body)".into(),
            ));
        }
        if let Some(a) = adapter {
            a.check(&self.cfg)?;
        }
        let p = prefix_ids.len();
        let c = &self.cfg;
        let h = c.hidden_size;
        let eps = c.rms_norm_eps;
        let k_conv = c.conv_kernel_size;
        let tail_len = p.min(k_conv.saturating_sub(1));
        let schedule = DraftSchedule::for_config(c);

        let mut layer_caches: Vec<Option<LayerPrefixCache>> = vec![None; c.num_hidden_layers];
        let mut hs = hard_token_embeddings(self, prefix_ids)?;
        let mut blocks: Vec<Vec<f64>> = Vec::new();
        let mut pre_loop: Option<(Vec<f64>, Vec<Vec<f64>>)> = None;
        let mut prev: Option<(Vec<f64>, Vec<Vec<f64>>)> = None;

        for v in self.visits() {
            if v.pass >= 1 && v.layer == c.loop_layer_index_start {
                if v.pass == 1 {
                    pre_loop = Some((hs.clone(), blocks.clone()));
                } else {
                    let (ph, pb) = pre_loop.clone().expect("first pass records pre-loop");
                    let prev_blocks = blocks[pb.len() + 1..].to_vec();
                    prev = Some((std::mem::replace(&mut hs, ph), prev_blocks));
                    blocks = pb;
                }
            }
            let msgs = (v.pass >= 2).then(|| {
                let (ph, pb) = prev.as_ref().expect("later pass reads previous pass");
                attn_res_f64(
                    pb,
                    ph,
                    p,
                    h,
                    &self.message_query,
                    (v.layer - c.loop_layer_index_start) * 4 * h,
                    4,
                )
            });
            let l = &self.layers[v.layer];
            let capture = schedule.kv_source_pass[v.layer] == v.pass;
            let (next, captured) = self.verifier_prefix_layer(
                l,
                &hs,
                &blocks,
                msgs.as_deref(),
                p,
                v.pass,
                tail_len,
                adapter,
                capture,
            )?;
            if let Some(cache) = captured {
                layer_caches[v.layer] = Some(cache);
            }
            if l.boundary {
                let cur = std::mem::replace(&mut hs, next);
                blocks.push(cur);
            } else {
                hs = next;
            }
        }

        let x = attn_res_f64(&blocks, &hs, p, h, &self.final_query, 0, 1).swap_remove(0);
        let verifier_hidden = rms_f64(&x, h, Some(&self.norm), eps);
        let layers: Vec<LayerPrefixCache> = layer_caches
            .into_iter()
            .enumerate()
            .map(|(idx, opt)| {
                opt.ok_or_else(|| BodyError::Walk(format!("layer {idx}: missing prefix cache")))
            })
            .collect::<Result<_, _>>()?;

        Ok(VerifierPrefixCache {
            prefix_len: p,
            conv_tail_len: tail_len,
            layers,
            verifier_hidden,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn verifier_prefix_layer(
        &self,
        l: &Layer,
        hs: &[f64],
        blocks: &[Vec<f64>],
        msgs: Option<&[Vec<f64>]>,
        t: usize,
        pass: usize,
        tail_len: usize,
        ad: Option<&Adapter>,
        capture: bool,
    ) -> Result<(Vec<f64>, Option<LayerPrefixCache>), BodyError> {
        let c = &self.cfg;
        let h = c.hidden_size;
        let eps = c.rms_norm_eps;
        let (q_in, k_in, v_in) = self.layer_attn_inputs(l, hs, blocks, msgs, t);

        let a: &Attn = &l.attn;
        let (nh, nkv, hd) = c.attn_shape(l.idx);
        let kvw = nkv * hd;
        let log = (!l.sliding).then_some((c.log_scaling_alpha, c.log_scaling_n_floor));
        let site = |x: &[f64], w: &Tensor, p: Proj| {
            let mut y = linear_f64(x, t, w);
            wear_f64(&mut y, x, t, c, ad, p, l.idx, pass);
            y
        };

        let mut q = site(&q_in, &a.wq, Proj::Q);
        head_norm_offset_f64(&mut q, t, 0, nh, hd, Some(&a.q_scale), c.qk_l2_clip_threshold, log);
        let k_raw = site(&k_in, &a.wk, Proj::K);
        let v_raw = site(&v_in, &a.wv, Proj::V);

        let conv = |x: &[f64], input: &[f64], s: &Sconv| match s {
            Sconv::Static(w) => static_conv_with_tail_f64(&[], 0, x, t, kvw, w, c.conv_kernel_size),
            Sconv::Dynamic { static_w, proj } => {
                dynamic_conv_with_tail_f64(&[], 0, x, input, t, kvw, nkv, static_w, proj, c.conv_kernel_size)
            }
        };
        let mut k = conv(&k_raw, &k_in, &a.k_sconv);
        head_norm_offset_f64(&mut k, t, 0, nkv, hd, None, c.qk_l2_clip_threshold, None);
        let v = rms_f64(&conv(&v_raw, &v_in, &a.v_sconv), hd, None, eps);

        let mut rel = site(&q_in, &a.wr, Proj::Rel);
        head_norm_offset_f64(&mut rel, t, 0, nh, c.d_rel, Some(&a.rel_scale), c.rel_l2_clip_threshold, log);
        let sinks = site(&q_in, &a.sink, Proj::Sink);
        let ext = c.rel_extent_of(l.idx);
        let window = l.sliding.then_some(c.sliding_window_size);
        let mut o = block_attention_core_f64(
            &q,
            &k,
            &v,
            &rel,
            &sinks,
            &a.rel_proj,
            0,
            t,
            nh,
            nkv,
            hd,
            c.d_rel,
            ext,
            window,
            BlockMaskMode::Causal,
            RelBiasNegMode::Zero,
        );
        let gate = site(&q_in, &a.gate, Proj::Gate);
        for (ov, g) in o.iter_mut().zip(gate.iter()) {
            *ov *= sigmoid_f64(*g);
        }
        let a_raw = site(&o, &a.wo, Proj::O);
        let a_conv = static_conv_with_tail_f64(&[], 0, &a_raw, t, h, &l.post_attn_conv, c.conv_kernel_size);

        let mut own;
        let (eff_blocks, residual): (&[Vec<f64>], Vec<f64>) = if l.boundary {
            own = blocks.to_vec();
            own.push(hs.to_vec());
            (&own, a_conv)
        } else {
            let mut res = a_conv;
            add_into_f64(&mut res, hs);
            (blocks, res)
        };
        let mut x = attn_res_f64(eff_blocks, &residual, t, h, &l.mlp_query, 0, 1).swap_remove(0);
        if let Some(g) = l.gates.as_ref().filter(|_| msgs.is_some()) {
            x = message_gate_f64(&x, &msgs.expect("msgs")[3], t, h, eps, &g.mlp);
        }
        let m_in = rms_f64(&x, h, Some(&l.post_attn_norm), eps);
        let (m_raw, _) = self.moe_block_f64(l, &m_in, t, &BlockMoeRoutingConfig::default())?;
        let mut out = static_conv_with_tail_f64(&[], 0, &m_raw, t, h, &l.post_mlp_conv, c.conv_kernel_size);
        add_into_f64(&mut out, &residual);

        let cache = capture.then(|| LayerPrefixCache {
            layer: l.idx,
            source_pass: pass,
            k,
            v,
            k_conv_tail: take_tail(&k_raw, t, kvw, tail_len),
            v_conv_tail: take_tail(&v_raw, t, kvw, tail_len),
            post_attn_conv_tail: take_tail(&a_raw, t, h, tail_len),
            post_mlp_conv_tail: take_tail(&m_raw, t, h, tail_len),
        });
        Ok((out, cache))
    }

    fn layer_attn_inputs(
        &self,
        l: &Layer,
        hs: &[f64],
        blocks: &[Vec<f64>],
        msgs: Option<&[Vec<f64>]>,
        t: usize,
    ) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
        let h = self.cfg.hidden_size;
        let eps = self.cfg.rms_norm_eps;
        let gates = l.gates.as_ref().filter(|_| msgs.is_some());
        let msg = |i: usize| &msgs.expect("messages with gates")[i][..];
        match &l.in_norm {
            InNorm::One(w) => {
                let x = match &l.attention_query {
                    Some(q) => attn_res_f64(blocks, hs, t, h, q, 0, 1).swap_remove(0),
                    None => hs.to_vec(),
                };
                match gates {
                    Some(g) => (
                        rms_f64(&message_gate_f64(&x, msg(0), t, h, eps, &g.q), h, Some(w), eps),
                        rms_f64(&message_gate_f64(&x, msg(1), t, h, eps, &g.k), h, Some(w), eps),
                        rms_f64(&message_gate_f64(&x, msg(2), t, h, eps, &g.v), h, Some(w), eps),
                    ),
                    None => {
                        let y = rms_f64(&x, h, Some(w), eps);
                        (y.clone(), y.clone(), y)
                    }
                }
            }
            InNorm::Three(wq, wk, wv) => {
                let (mut qh, mut kh, mut vh) = match &l.attention_query {
                    Some(q) => {
                        let mut o = attn_res_f64(blocks, hs, t, h, q, 0, 3);
                        let vh = o.pop().expect("three");
                        let kh = o.pop().expect("three");
                        (o.pop().expect("three"), kh, vh)
                    }
                    None => (hs.to_vec(), hs.to_vec(), hs.to_vec()),
                };
                if let Some(g) = gates {
                    qh = message_gate_f64(&qh, msg(0), t, h, eps, &g.q);
                    kh = message_gate_f64(&kh, msg(1), t, h, eps, &g.k);
                    vh = message_gate_f64(&vh, msg(2), t, h, eps, &g.v);
                }
                (
                    rms_f64(&qh, h, Some(wq), eps),
                    rms_f64(&kh, h, Some(wk), eps),
                    rms_f64(&vh, h, Some(wv), eps),
                )
            }
        }
    }

    fn moe_block_f64(
        &self,
        l: &Layer,
        x: &[f64],
        t: usize,
        moe_cfg: &BlockMoeRoutingConfig,
    ) -> Result<(Vec<f64>, usize), BodyError> {
        let c = &self.cfg;
        let (h, e, k, inter) = (c.hidden_size, c.n_routed_experts, c.num_experts_per_tok, c.moe_intermediate_size);
        let logits = linear_f64(x, t, &l.router);
        let scores: Vec<f64> = logits.into_iter().map(sigmoid_f64).collect();
        let bias: Vec<f64> = (0..e).map(|i| l.router_bias.at(i) as f64).collect();
        let routing = route_block_shared_moe(&scores, &bias, t, e, k, c.route_scale, moe_cfg)?;

        let mut picks: Vec<Vec<(usize, f64)>> = vec![Vec::new(); e];
        for (ti, routes) in routing.token_routes.iter().enumerate() {
            for &(ex, w) in routes {
                picks[ex].push((ti, w));
            }
        }

        let mut y = vec![0.0f64; t * h];
        for (ex, rows) in picks.iter().enumerate() {
            if rows.is_empty() {
                continue;
            }
            let m = rows.len();
            let xs: Vec<f64> = rows
                .iter()
                .flat_map(|&(ti, _)| x[ti * h..(ti + 1) * h].iter().copied())
                .collect();
            let gu = mm_slice_f64(&xs, m, &l.gate_up, ex * 2 * inter * h, 2 * inter, h);
            let mut act = vec![0.0f64; m * inter];
            for ri in 0..m {
                for j in 0..inter {
                    let g = gu[ri * 2 * inter + j];
                    let u = gu[ri * 2 * inter + inter + j];
                    act[ri * inter + j] =
                        softcap_f64(g, c.mlp_gate_softcap) * sigmoid_f64(g) * softcap_f64(u, c.mlp_up_softcap);
                }
            }
            let out = mm_slice_f64(&act, m, &l.down, ex * h * inter, h, inter);
            for (ri, &(ti, w)) in rows.iter().enumerate() {
                for i in 0..h {
                    y[ti * h + i] += out[ri * h + i] * w;
                }
            }
        }
        Ok((y, routing.unique_experts_used))
    }

    /// Execute the 1-loop SoloSpec draft forward pass over a `B`-token draft block given a
    /// `VerifierPrefixCache` (or `None` when drafting from position 0) and normalized block embeddings
    /// `[block_len, hidden]`.
    pub fn solospec_draft_forward(
        &self,
        prefix_cache: Option<&VerifierPrefixCache>,
        block_embeds: &[f64],
        block_len: usize,
        adapter: Option<&Adapter>,
        spec_cfg: &SoloSpecConfig,
    ) -> Result<SoloSpecDraftOut, BodyError> {
        spec_cfg.validate()?;
        if !self.experts_held() {
            return Err(BodyError::Walk(
                "solospec_draft_forward requires held experts (open_body / load_body)".into(),
            ));
        }
        if let Some(a) = adapter {
            a.check(&self.cfg)?;
        }
        let c = &self.cfg;
        let h = c.hidden_size;
        if block_len == 0 || block_embeds.len() != block_len * h {
            return Err(BodyError::Walk(format!(
                "block_embeds len {} does not match [{block_len}, {h}]",
                block_embeds.len()
            )));
        }
        let prefix_len = prefix_cache.map_or(0, |pc| pc.prefix_len);
        let tail_len = prefix_cache.map_or(0, |pc| pc.conv_tail_len);
        if let Some(pc) = prefix_cache {
            if pc.layers.len() != c.num_hidden_layers {
                return Err(BodyError::Walk(format!(
                    "prefix_cache has {} layers, body has {}",
                    pc.layers.len(),
                    c.num_hidden_layers
                )));
            }
        }

        let schedule = DraftSchedule::for_config(c);
        let mut hs = block_embeds.to_vec();
        let mut blocks: Vec<Vec<f64>> = Vec::new();
        let mut per_layer_unique_experts = Vec::with_capacity(schedule.visits.len());

        for &v in &schedule.visits {
            let l = &self.layers[v.layer];
            let lcache = prefix_cache.map(|pc| &pc.layers[v.layer]);
            let (q_in, k_in, v_in) = self.layer_attn_inputs(l, &hs, &blocks, None, block_len);

            let a: &Attn = &l.attn;
            let (nh, nkv, hd) = c.attn_shape(l.idx);
            let kvw = nkv * hd;
            let log = (!l.sliding).then_some((c.log_scaling_alpha, c.log_scaling_n_floor));
            let site = |x: &[f64], w: &Tensor, p: Proj| {
                let mut y = linear_f64(x, block_len, w);
                wear_f64(&mut y, x, block_len, c, adapter, p, l.idx, v.pass);
                y
            };

            let mut q = site(&q_in, &a.wq, Proj::Q);
            head_norm_offset_f64(
                &mut q,
                block_len,
                prefix_len,
                nh,
                hd,
                Some(&a.q_scale),
                c.qk_l2_clip_threshold,
                log,
            );

            let k_raw = site(&k_in, &a.wk, Proj::K);
            let v_raw = site(&v_in, &a.wv, Proj::V);
            let k_tail = lcache.map_or(&[][..], |lc| &lc.k_conv_tail[..]);
            let v_tail = lcache.map_or(&[][..], |lc| &lc.v_conv_tail[..]);
            let conv = |tail: &[f64], x: &[f64], input: &[f64], s: &Sconv| match s {
                Sconv::Static(w) => static_conv_with_tail_f64(tail, tail_len, x, block_len, kvw, w, c.conv_kernel_size),
                Sconv::Dynamic { static_w, proj } => dynamic_conv_with_tail_f64(
                    tail,
                    tail_len,
                    x,
                    input,
                    block_len,
                    kvw,
                    nkv,
                    static_w,
                    proj,
                    c.conv_kernel_size,
                ),
            };
            let mut k_blk = conv(k_tail, &k_raw, &k_in, &a.k_sconv);
            head_norm_offset_f64(&mut k_blk, block_len, prefix_len, nkv, hd, None, c.qk_l2_clip_threshold, None);
            let v_blk = rms_f64(&conv(v_tail, &v_raw, &v_in, &a.v_sconv), hd, None, c.rms_norm_eps);

            // Concatenate verifier prefix KV + draft block KV.
            let mut k_all = Vec::with_capacity((prefix_len + block_len) * kvw);
            let mut v_all = Vec::with_capacity((prefix_len + block_len) * kvw);
            if let Some(lc) = lcache {
                k_all.extend_from_slice(&lc.k);
                v_all.extend_from_slice(&lc.v);
            }
            k_all.extend_from_slice(&k_blk);
            v_all.extend_from_slice(&v_blk);

            let mut rel = site(&q_in, &a.wr, Proj::Rel);
            head_norm_offset_f64(
                &mut rel,
                block_len,
                prefix_len,
                nh,
                c.d_rel,
                Some(&a.rel_scale),
                c.rel_l2_clip_threshold,
                log,
            );
            let sinks = site(&q_in, &a.sink, Proj::Sink);
            let ext = c.rel_extent_of(l.idx);
            let window = l.sliding.then_some(c.sliding_window_size);
            let mut o = block_attention_core_f64(
                &q,
                &k_all,
                &v_all,
                &rel,
                &sinks,
                &a.rel_proj,
                prefix_len,
                block_len,
                nh,
                nkv,
                hd,
                c.d_rel,
                ext,
                window,
                spec_cfg.block_mask_mode,
                spec_cfg.rel_bias_neg_mode,
            );
            let gate = site(&q_in, &a.gate, Proj::Gate);
            for (ov, g) in o.iter_mut().zip(gate.iter()) {
                *ov *= sigmoid_f64(*g);
            }
            let a_raw = site(&o, &a.wo, Proj::O);
            let pa_tail = lcache.map_or(&[][..], |lc| &lc.post_attn_conv_tail[..]);
            let a_conv = static_conv_with_tail_f64(
                pa_tail,
                tail_len,
                &a_raw,
                block_len,
                h,
                &l.post_attn_conv,
                c.conv_kernel_size,
            );

            let mut own;
            let (eff_blocks, residual): (&[Vec<f64>], Vec<f64>) = if l.boundary {
                own = blocks.to_vec();
                own.push(hs.clone());
                (&own, a_conv)
            } else {
                let mut res = a_conv;
                add_into_f64(&mut res, &hs);
                (&blocks, res)
            };
            let x = attn_res_f64(eff_blocks, &residual, block_len, h, &l.mlp_query, 0, 1).swap_remove(0);
            let m_in = rms_f64(&x, h, Some(&l.post_attn_norm), c.rms_norm_eps);
            let (m_raw, unique_ex) = self.moe_block_f64(l, &m_in, block_len, &spec_cfg.moe)?;
            per_layer_unique_experts.push(unique_ex);
            let pm_tail = lcache.map_or(&[][..], |lc| &lc.post_mlp_conv_tail[..]);
            let mut next = static_conv_with_tail_f64(
                pm_tail,
                tail_len,
                &m_raw,
                block_len,
                h,
                &l.post_mlp_conv,
                c.conv_kernel_size,
            );
            add_into_f64(&mut next, &residual);

            if l.boundary {
                let cur = std::mem::replace(&mut hs, next);
                blocks.push(cur);
            } else {
                hs = next;
            }
        }

        let x = attn_res_f64(&blocks, &hs, block_len, h, &self.final_query, 0, 1).swap_remove(0);
        let hidden = rms_f64(&x, h, Some(&self.norm), c.rms_norm_eps);
        let cap = c.final_logit_softcapping;
        let logits = linear_f64(&hidden, block_len, &self.lm_head)
            .into_iter()
            .map(|v| softcap_f64(v, cap))
            .collect();

        Ok(SoloSpecDraftOut {
            block_len,
            hidden,
            logits,
            schedule,
            per_layer_unique_experts,
        })
    }
}

// ---- Adapter Initialization ----------------------------------------------------------------------------------------

/// Initialize a SoloSpec `Adapter` (Kaiming-uniform `A`, zero `B`, so initial delta = 0)
/// for all requested attention projections and layers.
pub fn init_solospec_adapter(cfg: &Config, targets: &Targets, seed: u64) -> Adapter {
    let mut rng = InitRng::new(seed);
    let mut sites = Vec::new();
    for layer in 0..cfg.num_hidden_layers {
        if !targets.wears_layer(layer) {
            continue;
        }
        for &proj in &targets.projs {
            let (out_d, in_d) = Adapter::dims(cfg, proj, layer);
            let bound = (1.0f64 / (in_d as f64)).sqrt() as f32;
            let a: Vec<f64> = (0..targets.r * in_d)
                .map(|_| rng.uniform(-bound, bound) as f64)
                .collect();
            let b = vec![0.0f64; out_d * targets.r];
            sites.push(OprojLora::at(proj, layer, targets.r, targets.alpha as f64, a, b));
        }
    }
    Adapter {
        o_proj: sites,
        experts: None,
    }
}

// ---- Exact QR-SVD Rank Compression (r_train -> r_deploy) -----------------------------------------------------------

/// Diagnostics returned by SVD rank compression of one LoRA factor pair.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SvdCompressionReport {
    pub r_train: usize,
    pub r_deploy: usize,
    /// Fraction of squared Frobenius energy retained (`sum_{k < r_deploy} sigma_k^2 / sum_k sigma_k^2`).
    pub retained_energy_ratio: f64,
    /// Exact Frobenius truncation error `sqrt(sum_{k >= r_deploy} sigma_k^2)`.
    pub frob_err: f64,
    /// Leading singular values of the scaled delta `(alpha_train / r_train) * B @ A`.
    pub singular_values: Vec<f64>,
}

/// Thin modified Gram-Schmidt QR with second reorthogonalization pass:
/// `X [m, r] = Q [m, r] @ R [r, r]` (row-major).
fn thin_qr(x: &[f64], m: usize, r: usize) -> (Vec<f64>, Vec<f64>) {
    let mut q = vec![0.0f64; m * r];
    let mut r_mat = vec![0.0f64; r * r];
    let mut v = vec![0.0f64; m];

    for j in 0..r {
        for i in 0..m {
            v[i] = x[i * r + j];
        }
        // Two passes of classical/modified GS for near-machine-epsilon orthogonality.
        for _pass in 0..2 {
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
        let norm: f64 = v.iter().map(|&val| val * val).sum::<f64>().sqrt();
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

/// One-sided Jacobi SVD of a square `r x r` matrix `M = U @ diag(S) @ V^T` (sorted descending by `S`).
/// Returns `(u [r, r], s [r], v [r, r])`, all row-major.
fn jacobi_svd_square(m: &[f64], r: usize) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let mut w = m.to_vec(); // columns become U * diag(S)
    let mut v = vec![0.0f64; r * r];
    for i in 0..r {
        v[i * r + i] = 1.0;
    }

    let max_sweeps = 60;
    let tol = 1e-14;
    for _sweep in 0..max_sweeps {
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
                if scale == 0.0 || c.abs() <= tol * scale {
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
            let norm: f64 = (0..r).map(|i| w[i * r + k] * w[i * r + k]).sum::<f64>().sqrt();
            (norm, k)
        })
        .collect();
    cols.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));

    let mut u_out = vec![0.0f64; r * r];
    let mut s_out = vec![0.0f64; r];
    let mut v_out = vec![0.0f64; r * r];
    for (new_k, &(sigma, old_k)) in cols.iter().enumerate() {
        s_out[new_k] = sigma;
        for i in 0..r {
            v_out[i * r + new_k] = v[i * r + old_k];
            u_out[i * r + new_k] = if sigma > 1e-15 { w[i * r + old_k] / sigma } else { 0.0 };
        }
    }
    (u_out, s_out, v_out)
}

/// Compress a LoRA factor pair `(a: [r_train, in_d], b: [out_d, r_train])` at `(alpha_train, r_train)`
/// to `(a_new: [r_deploy, in_d], b_new: [out_d, r_deploy])` at `(alpha_deploy, r_deploy)` via exact QR-SVD.
///
/// Preserves the effective delta `(alpha_deploy / r_deploy) * B_new @ A_new ~= (alpha_train / r_train) * B @ A`
/// with Eckart-Young minimum Frobenius error.
#[allow(clippy::too_many_arguments)]
pub fn svd_compress_lora(
    a: &[f64],
    b: &[f64],
    in_d: usize,
    out_d: usize,
    r_train: usize,
    alpha_train: f64,
    r_deploy: usize,
    alpha_deploy: f64,
) -> Result<(Vec<f64>, Vec<f64>, SvdCompressionReport), BodyError> {
    if r_train == 0 || r_deploy == 0 || r_deploy > r_train {
        return Err(BodyError::Adapter(format!(
            "invalid SVD rank compression r_train={r_train} -> r_deploy={r_deploy}"
        )));
    }
    if a.len() != r_train * in_d || b.len() != out_d * r_train {
        return Err(BodyError::Adapter(format!(
            "factor shape mismatch: a={} b={} for [{out_d}, {in_d}] r={r_train}",
            a.len(),
            b.len()
        )));
    }
    if !alpha_train.is_finite() || !alpha_deploy.is_finite() || alpha_deploy == 0.0 {
        return Err(BodyError::Adapter(format!(
            "invalid alpha_train={alpha_train} alpha_deploy={alpha_deploy}"
        )));
    }

    let scale_train = alpha_train / (r_train as f64);
    let scale_deploy = alpha_deploy / (r_deploy as f64);

    // 1. Thin QR of B [out_d, r_train] = Q_B @ R_B
    let (q_b, r_b) = thin_qr(b, out_d, r_train);

    // 2. Thin QR of A^T [in_d, r_train] = Q_A @ R_A
    let mut a_t = vec![0.0f64; in_d * r_train];
    for r in 0..r_train {
        for i in 0..in_d {
            a_t[i * r_train + r] = a[r * in_d + i];
        }
    }
    let (q_a, r_a) = thin_qr(&a_t, in_d, r_train);

    // 3. Core matrix M = scale_train * (R_B @ R_A^T) [r_train, r_train]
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

    // 4. Exact Jacobi SVD on M = U @ diag(S) @ V^T
    let (u, s, v) = jacobi_svd_square(&core, r_train);

    let total_energy: f64 = s.iter().map(|&sv| sv * sv).sum();
    let kept_energy: f64 = s.iter().take(r_deploy).map(|&sv| sv * sv).sum();
    let tail_energy: f64 = s.iter().skip(r_deploy).map(|&sv| sv * sv).sum();
    let retained_energy_ratio = if total_energy > 0.0 {
        (kept_energy / total_energy).clamp(0.0, 1.0)
    } else {
        1.0
    };
    let frob_err = tail_energy.sqrt();

    // 5. Reconstruct B_new [out_d, r_deploy] and A_new [r_deploy, in_d] dividing out scale_deploy.
    //    B_new @ A_new * scale_deploy = Q_B @ U[:, :r'] @ diag(S[:r']) @ V[:, :r']^T @ Q_A^T
    let inv_scale_deploy = 1.0 / scale_deploy;
    let mut b_new = vec![0.0f64; out_d * r_deploy];
    let mut a_new = vec![0.0f64; r_deploy * in_d];
    for k in 0..r_deploy {
        let eff_sigma = s[k] * inv_scale_deploy;
        let root_b = eff_sigma.abs().sqrt() * if eff_sigma < 0.0 { -1.0 } else { 1.0 };
        let root_a = eff_sigma.abs().sqrt();
        for o in 0..out_d {
            let mut acc = 0.0f64;
            for r in 0..r_train {
                acc += q_b[o * r_train + r] * u[r * r_train + k];
            }
            b_new[o * r_deploy + k] = acc * root_b;
        }
        for i in 0..in_d {
            let mut acc = 0.0f64;
            for r in 0..r_train {
                acc += q_a[i * r_train + r] * v[r * r_train + k];
            }
            a_new[k * in_d + i] = acc * root_a;
        }
    }

    Ok((
        a_new,
        b_new,
        SvdCompressionReport {
            r_train,
            r_deploy,
            retained_energy_ratio,
            frob_err,
            singular_values: s,
        },
    ))
}

/// Compress every attention LoRA site in `adapter` from its current rank to `r_deploy` at `alpha_deploy`.
pub fn compress_adapter_svd(
    adapter: &Adapter,
    cfg: &Config,
    r_deploy: usize,
    alpha_deploy: f64,
) -> Result<(Adapter, Vec<(usize, Proj, SvdCompressionReport)>), BodyError> {
    adapter.check(cfg)?;
    let mut sites = Vec::with_capacity(adapter.o_proj.len());
    let mut reports = Vec::with_capacity(adapter.o_proj.len());
    for s in &adapter.o_proj {
        let (out_d, in_d) = Adapter::dims(cfg, s.proj, s.layer);
        let target_r = r_deploy.min(s.r);
        let (a_new, b_new, rep) = svd_compress_lora(
            &s.a,
            &s.b,
            in_d,
            out_d,
            s.r,
            s.alpha,
            target_r,
            alpha_deploy,
        )?;
        let mut ns = OprojLora::at(s.proj, s.layer, target_r, alpha_deploy, a_new, b_new);
        ns.passes = s.passes.clone();
        sites.push(ns);
        reports.push((s.layer, s.proj, rep));
    }
    Ok((
        Adapter {
            o_proj: sites,
            experts: adapter.experts.clone(),
        },
        reports,
    ))
}

// ---- SoloSpec PEFT + solospec_config.json + GGUF LoRA Sidecar Export / Import --------------------------------------

fn f64_to_f32(v: &[f64]) -> Vec<f32> {
    v.iter().map(|&x| x as f32).collect()
}

/// Export a SoloSpec `Adapter` to a PEFT directory containing:
/// - `adapter_model.safetensors` (F32, `base_model.model.<name>.lora_{A,B}.weight`)
/// - `adapter_config.json` (PEFT v0.x compatible)
/// - `solospec_config.json` (SoloSpec draft schedule, mask, MoE, carry, and loss metadata)
pub fn export_solospec_peft(
    adapter: &Adapter,
    body_cfg: &Config,
    spec_cfg: &SoloSpecConfig,
    dir: &Path,
    naming: PeftNaming,
    base_model: &str,
) -> Result<(), BodyError> {
    adapter.check(body_cfg)?;
    spec_cfg.validate()?;
    if adapter.o_proj.is_empty() {
        return Err(BodyError::Adapter("cannot export empty SoloSpec adapter".into()));
    }

    let r_default = adapter.o_proj[0].r;
    let alpha_default = adapter.o_proj[0].alpha.round() as u32;
    let mut target_modules: Vec<String> = Vec::new();
    let mut layers_set: Vec<usize> = Vec::new();
    let mut modules: BTreeMap<String, (Mat, Mat)> = BTreeMap::new();
    let mut rank_pattern: BTreeMap<String, usize> = BTreeMap::new();

    for s in &adapter.o_proj {
        let (out_d, in_d) = Adapter::dims(body_cfg, s.proj, s.layer);
        let mod_name = match naming {
            PeftNaming::Tml => tml_name(s.layer, s.proj),
            PeftNaming::Hf => hf_short_name(s.layer, s.proj),
        };
        let leaf = match naming {
            PeftNaming::Tml => s.proj.tml().to_string(),
            PeftNaming::Hf => s.proj.hf_short().to_string(),
        };
        if !target_modules.contains(&leaf) {
            target_modules.push(leaf);
        }
        if !layers_set.contains(&s.layer) {
            layers_set.push(s.layer);
        }
        if s.r != r_default {
            rank_pattern.insert(mod_name.clone(), s.r);
        }
        let a_mat = Mat::from_vec(s.r, in_d, f64_to_f32(&s.a))
            .map_err(|e| BodyError::Adapter(format!("{mod_name} A: {e}")))?;
        let b_mat = Mat::from_vec(out_d, s.r, f64_to_f32(&s.b))
            .map_err(|e| BodyError::Adapter(format!("{mod_name} B: {e}")))?;
        if modules.insert(mod_name.clone(), (a_mat, b_mat)).is_some() {
            return Err(BodyError::Adapter(format!("duplicate SoloSpec module {mod_name}")));
        }
    }
    target_modules.sort();
    layers_set.sort_unstable();
    let layers_to_transform = if layers_set.len() == body_cfg.num_hidden_layers {
        None
    } else {
        Some(layers_set)
    };

    let mut peft_cfg = PeftConfig::lora(r_default, alpha_default, target_modules, layers_to_transform, base_model);
    peft_cfg.rank_pattern = rank_pattern;
    let peft = PeftAdapter {
        config: peft_cfg,
        modules,
    };
    peft.write(dir)
        .map_err(|e| BodyError::Adapter(format!("write PEFT {}: {e}", dir.display())))?;
    let cfg_path = dir.join(SOLOSPEC_CONFIG_FILE);
    std::fs::write(&cfg_path, spec_cfg.to_json()?)
        .map_err(|e| BodyError::Load(format!("write {}: {e}", cfg_path.display())))?;
    Ok(())
}

/// Import a SoloSpec PEFT directory (`adapter_model.safetensors`, `adapter_config.json`, `solospec_config.json`)
/// supporting both TML and HF naming and arbitrary decoder depth `n_layers`.
pub fn import_solospec_peft(dir: &Path, n_layers: usize) -> Result<(Adapter, SoloSpecConfig), BodyError> {
    let peft = PeftAdapter::read(dir)
        .map_err(|e| BodyError::Adapter(format!("read PEFT {}: {e}", dir.display())))?;
    let cfg_path = dir.join(SOLOSPEC_CONFIG_FILE);
    let cfg_txt = std::fs::read_to_string(&cfg_path)
        .map_err(|e| BodyError::Load(format!("read {}: {e}", cfg_path.display())))?;
    let spec_cfg = SoloSpecConfig::from_json(&cfg_txt)?;

    let mut sites = Vec::with_capacity(peft.modules.len());
    for (name, (a, b)) in &peft.modules {
        let (layer, proj) = resolve_module_for_layers(name, n_layers)
            .map_err(|e| BodyError::Adapter(format!("resolve {name}: {e}")))?;
        let r = peft.config.rank_of(name);
        sites.push(OprojLora::at(
            proj,
            layer,
            r,
            peft.config.lora_alpha as f64,
            a.data.iter().map(|&x| x as f64).collect(),
            b.data.iter().map(|&x| x as f64).collect(),
        ));
    }
    Ok((
        Adapter {
            o_proj: sites,
            experts: None,
        },
        spec_cfg,
    ))
}

/// Export a SoloSpec `Adapter` to an Annul-compatible GGUF v3 LoRA sidecar matching `vellum_solospec.hpp`:
/// `blk.<l>.attn_{q,k,v,output,rel,gate,sink_proj}.lora_{a,b}` (F32, atomic write + SHA-256).
pub fn export_solospec_gguf(
    adapter: &Adapter,
    body_cfg: &Config,
    spec_cfg: &SoloSpecConfig,
    path: &Path,
    naming: GgufLoraNaming,
) -> Result<String, BodyError> {
    adapter.check(body_cfg)?;
    spec_cfg.validate()?;
    if adapter.o_proj.is_empty() {
        return Err(BodyError::Adapter("cannot export empty SoloSpec GGUF adapter".into()));
    }
    let alpha = adapter.o_proj[0].alpha as f32;
    let neg_mode_str = match spec_cfg.rel_bias_neg_mode {
        RelBiasNegMode::Zero => "zero",
        RelBiasNegMode::AbsDist => "abs_dist",
    };
    let mask_mode_str = match spec_cfg.block_mask_mode {
        BlockMaskMode::Causal => "causal",
        BlockMaskMode::BidirectionalBlock => "bidirectional_block",
    };

    let mut kv = vec![
        ("general.type".to_string(), Value::Str("adapter".into())),
        ("general.architecture".to_string(), Value::Str(spec_cfg.architecture.clone())),
        ("general.quantization_version".to_string(), Value::U32(2)),
        ("adapter.type".to_string(), Value::Str("lora".into())),
        ("adapter.lora.alpha".to_string(), Value::F32(alpha)),
        ("solospec.format_version".to_string(), Value::U32(spec_cfg.format_version)),
        ("solospec.block_size".to_string(), Value::U32(spec_cfg.block_size as u32)),
        ("solospec.mask_token_id".to_string(), Value::U32(spec_cfg.mask_token_id)),
        (
            "solospec.draft_loop_passes".to_string(),
            Value::U32(spec_cfg.draft_loop_passes as u32),
        ),
        (
            "solospec.verifier_loop_passes".to_string(),
            Value::U32(spec_cfg.verifier_loop_passes as u32),
        ),
        ("solospec.block_mask_mode".to_string(), Value::Str(mask_mode_str.into())),
        ("solospec.rel_bias_neg_mode".to_string(), Value::Str(neg_mode_str.into())),
        ("solospec.moe_early_reserve".to_string(), Value::U32(spec_cfg.moe.early_reserve as u32)),
        ("solospec.moe_depth_decay".to_string(), Value::F32(spec_cfg.moe.depth_decay as f32)),
        ("solospec.moe_renorm_eta".to_string(), Value::F32(spec_cfg.moe.renorm_eta as f32)),
        ("solospec.carry_top_k".to_string(), Value::U32(spec_cfg.carry_top_k as u32)),
    ];
    if let Some(ke) = spec_cfg.moe.top_ke {
        kv.push(("solospec.moe_top_ke".to_string(), Value::U32(ke as u32)));
    }

    let mut tensors = Vec::with_capacity(adapter.o_proj.len() * 2);
    for s in &adapter.o_proj {
        let (out_d, in_d) = Adapter::dims(body_cfg, s.proj, s.layer);
        let base = match naming {
            GgufLoraNaming::SoloSpec => gguf_name(s.layer, s.proj),
            GgufLoraNaming::WithWeightSuffix => format!("{}.weight", gguf_name(s.layer, s.proj)),
        };
        tensors.push(
            TypedTensor::from_shape(format!("{base}.lora_a"), &[s.r, in_d], TYPE_F32, f64_to_f32(&s.a))
                .map_err(|e| BodyError::Adapter(format!("gguf {base}.lora_a: {e}")))?,
        );
        tensors.push(
            TypedTensor::from_shape(format!("{base}.lora_b"), &[out_d, s.r], TYPE_F32, f64_to_f32(&s.b))
                .map_err(|e| BodyError::Adapter(format!("gguf {base}.lora_b: {e}")))?,
        );
    }

    let bytes = gguf::encode_typed(&kv, &tensors);
    gguf::write_file_atomic(path, &bytes)
        .map_err(|e| BodyError::Load(format!("write {}: {e}", path.display())))
}

/// Import a SoloSpec GGUF LoRA sidecar (`blk.<l>.attn_{q,k,v,output,rel,gate,sink_proj}[.weight].lora_{a,b}`)
/// back into an `Adapter` plus raw GGUF metadata KVs.
pub fn import_solospec_gguf(path: &Path) -> Result<(Adapter, Vec<(String, Value)>), BodyError> {
    let bytes = std::fs::read(path)
        .map_err(|e| BodyError::Load(format!("read {}: {e}", path.display())))?;
    let info = gguf::decode_any(&bytes)
        .map_err(|e| BodyError::Load(format!("decode {}: {e}", path.display())))?;
    let alpha = match info.get("adapter.lora.alpha") {
        Some(Value::F32(v)) if v.is_finite() => *v as f64,
        _ => {
            return Err(BodyError::Adapter(format!(
                "{}: missing finite f32 adapter.lora.alpha",
                path.display()
            )))
        }
    };

    let mut sites = Vec::new();
    for t in &info.tensors {
        let Some(base) = t.name.strip_suffix(".lora_a") else { continue };
        let b_name = format!("{base}.lora_b");
        let b_info = info
            .tensor(&b_name)
            .ok_or_else(|| BodyError::Adapter(format!("{}: missing {b_name}", path.display())))?;
        let parts: Vec<&str> = base.split('.').collect();
        if parts.len() < 3 || parts[0] != "blk" {
            return Err(BodyError::Adapter(format!("unrecognized GGUF LoRA name {base:?}")));
        }
        let layer: usize = parts[1]
            .parse()
            .map_err(|_| BodyError::Adapter(format!("bad layer index in {base:?}")))?;
        let proj = Proj::from_gguf_stem(parts[2])
            .ok_or_else(|| BodyError::Adapter(format!("unknown GGUF attention stem {:?}", parts[2])))?;
        if t.ne.len() != 2 || b_info.ne.len() != 2 {
            return Err(BodyError::Adapter(format!("{base}: expected 2D LoRA factors")));
        }
        let r_a = t.ne[1] as usize;
        let r_b = b_info.ne[0] as usize;
        if r_a == 0 || r_a != r_b {
            return Err(BodyError::Adapter(format!("{base}: rank mismatch A={r_a} B={r_b}")));
        }
        let a_vals: Vec<f64> = info
            .dequant_f32(&bytes, &t.name)
            .map_err(|e| BodyError::Load(format!("{}: {e}", t.name)))?
            .into_iter()
            .map(|x| x as f64)
            .collect();
        let b_vals: Vec<f64> = info
            .dequant_f32(&bytes, &b_name)
            .map_err(|e| BodyError::Load(format!("{b_name}: {e}")))?
            .into_iter()
            .map(|x| x as f64)
            .collect();
        sites.push(OprojLora::at(proj, layer, r_a, alpha, a_vals, b_vals));
    }
    Ok((
        Adapter {
            o_proj: sites,
            experts: None,
        },
        info.kv,
    ))
}

// ---- Synthetic Inkling-2 Body Builder (used by unit tests & CLI --synthetic-smoke) ---------------------------------

/// Build a deterministic synthetic Inkling-2 `Body` (looped or non-looped) for offline verification,
/// parity testing, and `--synthetic-smoke` CLI runs.
pub fn build_synthetic_body(
    n_layers: usize,
    loop_start: usize,
    loop_end: usize,
    loop_num_passes: usize,
    zero_message_gates: bool,
    seed: u64,
) -> Body {
    let cfg = Config {
        vocab_size: 32,
        unpadded_vocab_size: 32,
        hidden_size: 16,
        num_hidden_layers: n_layers,
        num_attention_heads: 4,
        num_key_value_heads: 2,
        head_dim: 4,
        swa_num_attention_heads: 4,
        swa_num_key_value_heads: 2,
        swa_head_dim: 4,
        sliding_window_size: 8,
        d_rel: 4,
        rel_extent: 8,
        log_scaling_n_floor: 16,
        log_scaling_alpha: 0.1,
        sliding: (0..n_layers).map(|i| (i + 1) % 3 != 0).collect(),
        rms_norm_eps: 1e-6,
        conv_kernel_size: 3,
        moe_intermediate_size: 8,
        n_routed_experts: 6,
        num_experts_per_tok: 2,
        route_scale: 2.0,
        qk_l2_clip_threshold: 22.627416997969522,
        rel_l2_clip_threshold: 8.0,
        n_layers_per_attn_res_block: 1,
        mlp_gate_softcap: 4.0,
        mlp_up_softcap: 25.0,
        final_logit_softcapping: 30.0,
        loop_layer_index_start: loop_start,
        loop_layer_index_end: loop_end,
        loop_num_passes,
        loop_gate_rank: 4,
        eos_token_id: Some(2),
    };

    let mut rng = InitRng::new(seed);
    let mut mk = |shape: Vec<usize>, scale: f32| -> Tensor {
        let n: usize = shape.iter().product();
        let v: Vec<f32> = (0..n).map(|_| rng.uniform(-scale, scale)).collect();
        Tensor::f32(shape, v)
    };
    let ones = |shape: Vec<usize>| -> Tensor {
        let n: usize = shape.iter().product();
        Tensor::f32(shape, vec![1.0f32; n])
    };
    let zeros = |shape: Vec<usize>| -> Tensor {
        let n: usize = shape.iter().product();
        Tensor::f32(shape, vec![0.0f32; n])
    };

    let (h, v, k, e, inter, r) = (
        cfg.hidden_size,
        cfg.unpadded_vocab_size,
        cfg.conv_kernel_size,
        cfg.n_routed_experts,
        cfg.moe_intermediate_size,
        cfg.loop_gate_rank,
    );
    let mut reg: BTreeMap<String, Tensor> = BTreeMap::new();
    reg.insert("model.embed_tokens.weight".into(), mk(vec![cfg.vocab_size, h], 0.2));
    reg.insert("model.embed_tokens.embed_norm.weight".into(), ones(vec![h]));
    reg.insert("model.norm.weight".into(), ones(vec![h]));
    reg.insert("lm_head.weight".into(), mk(vec![v, h], 0.2));
    reg.insert("model.final_input.query".into(), mk(vec![h], 0.1));
    reg.insert(
        "model.message_input.query".into(),
        mk(vec![cfg.num_loop_layers(), 4, h], 0.1),
    );

    for l in 0..cfg.num_hidden_layers {
        let p = format!("model.layers.{l}");
        let sliding = cfg.sliding[l];
        let looped = cfg.is_looped(l);
        let (nh, nkv, hd) = cfg.attn_shape(l);
        let ext = cfg.rel_extent_of(l);
        let a = format!("{p}.self_attn");

        reg.insert(format!("{a}.q_proj.linear.weight"), mk(vec![nh * hd, h], 0.15));
        reg.insert(format!("{a}.q_proj.norm.scale"), ones(vec![nh, hd]));
        reg.insert(format!("{a}.k_proj.linear.weight"), mk(vec![nkv * hd, h], 0.15));
        reg.insert(format!("{a}.v_proj.linear.weight"), mk(vec![nkv * hd, h], 0.15));
        if sliding {
            reg.insert(format!("{a}.k_proj.sconv.conv1d.weight"), mk(vec![nkv * hd, 1, k], 0.08));
            reg.insert(format!("{a}.v_proj.sconv.conv1d.weight"), mk(vec![nkv * hd, 1, k], 0.08));
            reg.insert(format!("{p}.input_layernorm.weight"), ones(vec![h]));
            if l > 0 {
                reg.insert(format!("{p}.attention_input.query"), mk(vec![h], 0.1));
            }
        } else {
            reg.insert(format!("{a}.k_proj.sconv.static_weight"), mk(vec![k, nkv * hd], 0.08));
            reg.insert(format!("{a}.k_proj.sconv.weight_proj.weight"), mk(vec![nkv * k, h], 0.08));
            reg.insert(format!("{a}.v_proj.sconv.static_weight"), mk(vec![k, nkv * hd], 0.08));
            reg.insert(format!("{a}.v_proj.sconv.weight_proj.weight"), mk(vec![nkv * k, h], 0.08));
            reg.insert(format!("{p}.q_input_layernorm.weight"), ones(vec![h]));
            reg.insert(format!("{p}.k_input_layernorm.weight"), ones(vec![h]));
            reg.insert(format!("{p}.v_input_layernorm.weight"), ones(vec![h]));
            if l > 0 {
                reg.insert(format!("{p}.attention_input.query"), mk(vec![3, h], 0.1));
            }
        }
        reg.insert(
            format!("{a}.relative_position_bias.linear.weight"),
            mk(vec![nh * cfg.d_rel, h], 0.12),
        );
        reg.insert(format!("{a}.relative_position_bias.norm.scale"), ones(vec![nh, cfg.d_rel]));
        reg.insert(format!("{a}.relative_position_bias.proj"), mk(vec![cfg.d_rel, ext], 0.1));
        reg.insert(format!("{a}.o_proj.linear.weight"), mk(vec![h, nh * hd], 0.15));
        reg.insert(format!("{a}.o_proj.gate_proj.weight"), mk(vec![nh * hd, h], 0.15));
        reg.insert(format!("{a}.sink_proj.weight"), mk(vec![nh, h], 0.12));

        reg.insert(format!("{p}.mlp_input.query"), mk(vec![h], 0.1));
        reg.insert(format!("{p}.post_attention_layernorm.weight"), ones(vec![h]));
        reg.insert(format!("{p}.post_attention_convolution.conv1d.weight"), mk(vec![h, 1, k], 0.08));
        reg.insert(format!("{p}.post_mlp_convolution.conv1d.weight"), mk(vec![h, 1, k], 0.08));
        reg.insert(format!("{p}.mlp.gate.weight"), mk(vec![e, h], 0.2));
        reg.insert(format!("{p}.mlp.gate.e_score_correction_bias"), mk(vec![e], 0.05));
        reg.insert(format!("{p}.mlp.experts.gate_up_proj"), mk(vec![e, 2 * inter, h], 0.15));
        reg.insert(format!("{p}.mlp.experts.down_proj"), mk(vec![e, h, inter], 0.15));

        if looped {
            for gate_name in ["q_message_gate", "k_message_gate", "v_message_gate", "mlp_message_gate"] {
                let gp = format!("{p}.{gate_name}");
                if zero_message_gates {
                    reg.insert(format!("{gp}.down_proj.weight"), zeros(vec![r, 2 * h]));
                    reg.insert(format!("{gp}.forget_gate_proj.weight"), zeros(vec![h, r]));
                    reg.insert(format!("{gp}.message_gate_proj.weight"), zeros(vec![h, r]));
                } else {
                    reg.insert(format!("{gp}.down_proj.weight"), mk(vec![r, 2 * h], 0.15));
                    reg.insert(format!("{gp}.forget_gate_proj.weight"), mk(vec![h, r], 0.15));
                    reg.insert(format!("{gp}.message_gate_proj.weight"), mk(vec![h, r], 0.15));
                }
            }
        }
    }

    let registry = super::load::Registry {
        tensors: reg,
        not_worn: Vec::new(),
        restored_f32: Vec::new(),
    };
    Body::from_registry(cfg, "synthetic-solospec", registry).expect("valid synthetic body")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lora::parse_targets_extended;
    use crate::loss::{active_positions_from_accepted, solospec_loss_and_hidden_grad};

    #[test]
    fn draft_schedule_halves_looped_visits_and_keeps_non_looped_single_pass() {
        // Inkling-2-Mini (Vellum): 24 physical layers, 6..18 x 3 -> 48 verifier visits -> 24 draft visits
        let mini_cfg = Config::from_json("{}").unwrap();
        let mini = DraftSchedule::for_config(&mini_cfg);
        assert!(mini.is_looped_body);
        assert_eq!(mini.verifier_visits, 48);
        assert_eq!(mini.draft_visits, 24);
        for l in 0..6 {
            assert_eq!(mini.kv_source_pass[l], 0);
        }
        for l in 6..18 {
            assert_eq!(mini.kv_source_pass[l], 3, "looped core must read verifier's LAST loop pass");
        }
        for l in 18..24 {
            assert_eq!(mini.kv_source_pass[l], 0);
        }

        // Non-looped Inkling-2-Small (Inkwell): loop_num_passes == 1 -> single pass
        let small_cfg = Config::from_json(r#"{"loop_num_passes": 1}"#).unwrap();
        let small = DraftSchedule::for_config(&small_cfg);
        assert!(!small.is_looped_body);
        assert_eq!(small.verifier_visits, 24);
        assert_eq!(small.draft_visits, 24);
    }

    #[test]
    fn one_loop_draft_parity_vs_full_loop_verify_when_lora_zero_and_causal() {
        // Case 1: Non-looped body (loop_num_passes == 1), LoRA=0, causal mask, unconstrained MoE -> exact parity!
        let non_looped = build_synthetic_body(4, 1, 3, 1, true, 42);
        let prefix = [1u32, 5, 9, 12];
        let block = [3u32, 7, 15, 20];
        let full_seq: Vec<u32> = prefix.iter().chain(block.iter()).copied().collect();

        let full_walk = non_looped.walk::<f64>(&full_seq, None).unwrap();
        let full_logits = non_looped.logits(&full_walk.hidden, full_seq.len());

        let cache = non_looped.build_verifier_prefix_cache(&prefix, None).unwrap();
        let blk_embeds = hard_token_embeddings(&non_looped, &block).unwrap();
        let targets = Targets::parse_extended("solospec", "", 4, 8).unwrap();
        let zero_lora = init_solospec_adapter(&non_looped.cfg, &targets, 7);
        let mut spec_cfg = SoloSpecConfig::for_body(&non_looped.cfg, block.len(), 0, 4, 8);
        spec_cfg.block_mask_mode = BlockMaskMode::Causal;

        let draft = non_looped
            .solospec_draft_forward(Some(&cache), &blk_embeds, block.len(), Some(&zero_lora), &spec_cfg)
            .unwrap();
        let vocab = non_looped.cfg.unpadded_vocab_size;
        let full_blk_logits = &full_logits[prefix.len() * vocab..];
        let max_diff = draft
            .logits
            .iter()
            .zip(full_blk_logits.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f64, f64::max);
        assert!(
            max_diff < 1e-10,
            "non-looped 1-pass draft parity failed: max_diff={max_diff}"
        );

        // Case 2: 3-pass looped body with zero message gates (pass 1 == pass 3) -> exact 1-loop draft == 3-loop verify!
        let looped_zero = build_synthetic_body(4, 1, 3, 3, true, 99);
        let full_loop_walk = looped_zero.walk::<f64>(&full_seq, None).unwrap();
        let full_loop_logits = looped_zero.logits(&full_loop_walk.hidden, full_seq.len());
        let cache_l = looped_zero.build_verifier_prefix_cache(&prefix, None).unwrap();
        assert_eq!(cache_l.layers[1].source_pass, 3);
        assert_eq!(cache_l.layers[2].source_pass, 3);
        let blk_embeds_l = hard_token_embeddings(&looped_zero, &block).unwrap();
        let mut spec_l = SoloSpecConfig::for_body(&looped_zero.cfg, block.len(), 0, 4, 8);
        spec_l.block_mask_mode = BlockMaskMode::Causal;
        let draft_l = looped_zero
            .solospec_draft_forward(Some(&cache_l), &blk_embeds_l, block.len(), None, &spec_l)
            .unwrap();
        assert_eq!(draft_l.schedule.verifier_visits, 8); // 1 prelude + 2*3 core + 1 coda
        assert_eq!(draft_l.schedule.draft_visits, 4); // halved core visits to 1 pass!
        let full_l_blk = &full_loop_logits[prefix.len() * vocab..];
        let max_diff_l = draft_l
            .logits
            .iter()
            .zip(full_l_blk.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f64, f64::max);
        assert!(
            max_diff_l < 1e-10,
            "looped (zero-gate) 1-loop draft vs 3-loop verify parity failed: max_diff={max_diff_l}"
        );

        // Case 3: 3-pass looped body with active message gates -> verify cache captured pass 3 (distinct from pass 1).
        let looped_active = build_synthetic_body(4, 1, 3, 3, false, 123);
        let cache_active = looped_active.build_verifier_prefix_cache(&prefix, None).unwrap();
        assert_eq!(cache_active.layers[1].source_pass, 3);
        let one_pass_body = {
            let mut b = looped_active.clone();
            b.cfg.loop_num_passes = 1;
            b
        };
        let cache_pass1 = one_pass_body.build_verifier_prefix_cache(&prefix, None).unwrap();
        let kv_diff: f64 = cache_active.layers[1]
            .k
            .iter()
            .zip(cache_pass1.layers[1].k.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f64, f64::max);
        assert!(
            kv_diff > 1e-4,
            "active message gates must make pass-3 cached KV distinct from pass-1 (diff={kv_diff})"
        );
    }

    #[test]
    fn bidirectional_mask_and_rel_bias_neg_modes_behave_distinctly() {
        let body = build_synthetic_body(3, 1, 2, 1, true, 55);
        let prefix = [2u32, 4, 6];
        let block = [8u32, 10, 12, 14];
        let cache = body.build_verifier_prefix_cache(&prefix, None).unwrap();
        let embeds = hard_token_embeddings(&body, &block).unwrap();

        let mut cfg_causal = SoloSpecConfig::for_body(&body.cfg, block.len(), 0, 4, 8);
        cfg_causal.block_mask_mode = BlockMaskMode::Causal;

        let mut cfg_bidir_zero = cfg_causal.clone();
        cfg_bidir_zero.block_mask_mode = BlockMaskMode::BidirectionalBlock;
        cfg_bidir_zero.rel_bias_neg_mode = RelBiasNegMode::Zero;

        let mut cfg_bidir_abs = cfg_bidir_zero.clone();
        cfg_bidir_abs.rel_bias_neg_mode = RelBiasNegMode::AbsDist;

        let out_c = body.solospec_draft_forward(Some(&cache), &embeds, block.len(), None, &cfg_causal).unwrap();
        let out_z = body.solospec_draft_forward(Some(&cache), &embeds, block.len(), None, &cfg_bidir_zero).unwrap();
        let out_a = body.solospec_draft_forward(Some(&cache), &embeds, block.len(), None, &cfg_bidir_abs).unwrap();

        let vocab = body.cfg.unpadded_vocab_size;
        // Position 0 in the block sees future keys under BidirectionalBlock, so logits differ from Causal.
        let diff_cz: f64 = out_c.logits[..vocab]
            .iter()
            .zip(out_z.logits[..vocab].iter())
            .map(|(x, y)| (x - y).abs())
            .fold(0.0, f64::max);
        assert!(diff_cz > 1e-4, "bidirectional block must attend to future block tokens (diff={diff_cz})");

        // Zero vs AbsDist for dist < 0 must differ on early block positions that attend forward.
        let diff_za: f64 = out_z.logits[..vocab]
            .iter()
            .zip(out_a.logits[..vocab].iter())
            .map(|(x, y)| (x - y).abs())
            .fold(0.0, f64::max);
        assert!(diff_za > 1e-5, "RelBiasNegMode::Zero vs AbsDist must differ on dist < 0 (diff={diff_za})");
    }

    #[test]
    fn block_shared_moe_routing_enforces_pool_reserve_and_eta_renorm() {
        let (b, e, k) = (6, 16, 4);
        let mut rng = InitRng::new(777);
        let scores: Vec<f64> = (0..b * e).map(|_| rng.uniform(0.05, 0.95) as f64).collect();
        let bias: Vec<f64> = (0..e).map(|_| rng.uniform(-0.1, 0.1) as f64).collect();

        // Position 0's true top-2 experts:
        let mut pos0: Vec<usize> = (0..e).collect();
        pos0.sort_by(|&x, &y| {
            (scores[y] + bias[y])
                .partial_cmp(&(scores[x] + bias[x]))
                .unwrap()
                .then_with(|| x.cmp(&y))
        });

        let cfg = BlockMoeRoutingConfig {
            top_ke: Some(6),
            early_reserve: 2,
            depth_decay: 0.3,
            renorm_eta: 0.8,
        };
        let res = route_block_shared_moe(&scores, &bias, b, e, k, 2.5, &cfg).unwrap();
        assert_eq!(res.pool.len(), 6);
        assert!(res.unique_experts_used <= 6);
        // Reserve check: pos 0's top-2 MUST be in the pool!
        assert!(res.pool.contains(&pos0[0]));
        assert!(res.pool.contains(&pos0[1]));
        // Every routed expert across all tokens must belong to the shared pool.
        for routes in &res.token_routes {
            assert_eq!(routes.len(), k);
            for &(ex, w) in routes {
                assert!(res.pool.contains(&ex));
                assert!(w > 0.0 && w.is_finite());
            }
        }

        // Check eta renormalization bounds:
        // For eta = 1.0 -> weights sum to route_scale exactly.
        // For eta = 0.0 -> weights sum to <= route_scale (retained fraction * route_scale).
        // For eta = 0.8 -> weight sum lies strictly between eta=0.0 and eta=1.0 whenever any token dropped an expert.
        let r0 = route_block_shared_moe(&scores, &bias, b, e, k, 2.5, &BlockMoeRoutingConfig { renorm_eta: 0.0, ..cfg }).unwrap();
        let r1 = route_block_shared_moe(&scores, &bias, b, e, k, 2.5, &BlockMoeRoutingConfig { renorm_eta: 1.0, ..cfg }).unwrap();
        for j in 0..b {
            let s0: f64 = r0.token_routes[j].iter().map(|&(_, w)| w).sum();
            let s8: f64 = res.token_routes[j].iter().map(|&(_, w)| w).sum();
            let s1: f64 = r1.token_routes[j].iter().map(|&(_, w)| w).sum();
            assert!((s1 - 2.5).abs() < 1e-12, "eta=1.0 must sum to route_scale");
            assert!(s0 <= s8 + 1e-12 && s8 <= s1 + 1e-12, "eta=0.8 sum {s8} must lie in [{s0}, {s1}]");
        }
    }

    #[test]
    fn verifier_top_k_prediction_carry_constructs_exact_soft_embeddings_and_mask_tail() {
        let body = build_synthetic_body(3, 1, 2, 1, true, 321);
        let h = body.cfg.hidden_size;
        let block_size = 5;
        let accepted = 1; // rejected suffix carry positions: 1 <= j < B - a = 4 -> j in {1, 2, 3}; tail mask: j = 4
        let bonus_token = 7u32;
        let mask_token = 31u32;

        let c1 = TopKCarry { entries: vec![(3, 0.7), (5, 0.3)] };
        let c2 = TopKCarry::from_probs(&{
            let mut p = vec![0.0; 32];
            p[10] = 0.5;
            p[11] = 0.3;
            p[12] = 0.2;
            p
        }, 2).unwrap();
        assert_eq!(c2.entries.len(), 2);
        assert!((c2.entries[0].1 - 0.625).abs() < 1e-12);
        assert!((c2.entries[1].1 - 0.375).abs() < 1e-12);
        let c3 = TopKCarry { entries: vec![(14, 1.0)] };

        let embeds = build_draft_block_embeddings(
            &body,
            bonus_token,
            accepted,
            block_size,
            mask_token,
            &[c1.clone(), c2.clone(), c3],
        )
        .unwrap();
        assert_eq!(embeds.len(), block_size * h);

        // Slot 0 matches hard bonus_token embedding
        let hard_bonus = hard_token_embeddings(&body, &[bonus_token]).unwrap();
        assert_eq!(&embeds[0..h], &hard_bonus[..]);

        // Slot 1 matches exact normalized soft mix 0.7 * E[3] + 0.3 * E[5]
        let raw_mix: Vec<f64> = (0..h)
            .map(|i| 0.7 * (body.embed.at(3 * h + i) as f64) + 0.3 * (body.embed.at(5 * h + i) as f64))
            .collect();
        let expected_s1 = rms_f64(&raw_mix, h, Some(&body.embed_norm), body.cfg.rms_norm_eps);
        for i in 0..h {
            assert!((embeds[h + i] - expected_s1[i]).abs() < 1e-12);
        }

        // Slot 3 (single top-1 entry) matches hard E[14]
        let hard_14 = hard_token_embeddings(&body, &[14]).unwrap();
        for i in 0..h {
            assert!((embeds[3 * h + i] - hard_14[i]).abs() < 1e-12);
        }

        // Slot 4 (j >= B - a) matches hard mask_token
        let hard_mask = hard_token_embeddings(&body, &[mask_token]).unwrap();
        for i in 0..h {
            assert!((embeds[4 * h + i] - hard_mask[i]).abs() < 1e-12);
        }
    }

    #[test]
    fn svd_rank_compression_is_lossless_on_low_rank_and_eckart_young_optimal() {
        // Build a rank-8 factor pair whose true effective rank is 3: compressing 8 -> 4 must be exact!
        let (out_d, in_d, r_train, r_deploy) = (18, 14, 8, 4);
        let mut rng = InitRng::new(888);
        let mut a = vec![0.0f64; r_train * in_d];
        let mut b = vec![0.0f64; out_d * r_train];
        for r in 0..3 {
            for i in 0..in_d {
                a[r * in_d + i] = rng.uniform(-1.0, 1.0) as f64;
            }
            for o in 0..out_d {
                b[o * r_train + r] = rng.uniform(-1.0, 1.0) as f64;
            }
        }
        // Make rows 3..8 linear combinations of rows 0..3 so true rank == 3
        for r in 3..r_train {
            for i in 0..in_d {
                a[r * in_d + i] = 0.4 * a[i] - 0.3 * a[in_d + i] + 0.2 * a[2 * in_d + i];
            }
            for o in 0..out_d {
                b[o * r_train + r] = 0.5 * b[o * r_train] + 0.1 * b[o * r_train + 2];
            }
        }

        let (alpha_tr, alpha_dep) = (32.0, 16.0);
        let (a_new, b_new, rep) =
            svd_compress_lora(&a, &b, in_d, out_d, r_train, alpha_tr, r_deploy, alpha_dep).unwrap();
        assert!((rep.retained_energy_ratio - 1.0).abs() < 1e-12);
        assert!(rep.frob_err < 1e-11);

        let sc_tr = alpha_tr / (r_train as f64);
        let sc_dep = alpha_dep / (r_deploy as f64);
        let mut max_err = 0.0f64;
        for o in 0..out_d {
            for i in 0..in_d {
                let mut d_orig = 0.0;
                for r in 0..r_train {
                    d_orig += b[o * r_train + r] * a[r * in_d + i];
                }
                let mut d_new = 0.0;
                for r in 0..r_deploy {
                    d_new += b_new[o * r_deploy + r] * a_new[r * in_d + i];
                }
                max_err = max_err.max((sc_tr * d_orig - sc_dep * d_new).abs());
            }
        }
        assert!(max_err < 1e-10, "low-rank SVD compression must be lossless (max_err={max_err})");

        // Full-rank compression 8 -> 3: Frobenius error must equal sqrt(sum_{k>=3} sigma_k^2) exactly!
        let a_full: Vec<f64> = (0..r_train * in_d).map(|_| rng.uniform(-1.0, 1.0) as f64).collect();
        let b_full: Vec<f64> = (0..out_d * r_train).map(|_| rng.uniform(-1.0, 1.0) as f64).collect();
        let (af_new, bf_new, rep_full) =
            svd_compress_lora(&a_full, &b_full, in_d, out_d, r_train, 16.0, 3, 12.0).unwrap();
        let mut sq_err = 0.0f64;
        for o in 0..out_d {
            for i in 0..in_d {
                let mut d0 = 0.0;
                for r in 0..r_train {
                    d0 += b_full[o * r_train + r] * a_full[r * in_d + i];
                }
                let mut d1 = 0.0;
                for r in 0..3 {
                    d1 += bf_new[o * 3 + r] * af_new[r * in_d + i];
                }
                let diff = (16.0 / 8.0) * d0 - (12.0 / 3.0) * d1;
                sq_err += diff * diff;
            }
        }
        assert!(
            (sq_err.sqrt() - rep_full.frob_err).abs() < 1e-10,
            "actual frob err {} != spectral tail {}",
            sq_err.sqrt(),
            rep_full.frob_err
        );
    }

    #[test]
    fn peft_solospec_config_and_gguf_export_round_trip_all_seven_projections() {
        let body = build_synthetic_body(3, 1, 2, 1, true, 404);
        let targets = Targets::parse_extended("solospec", "", 4, 8).unwrap();
        let mut ad = init_solospec_adapter(&body.cfg, &targets, 17);
        // Populate non-zero B so round-trip verifies exact non-trivial values across all 7 projections.
        let mut rng = InitRng::new(91);
        for s in &mut ad.o_proj {
            for v in s.b.iter_mut() {
                *v = rng.uniform(-0.2, 0.2) as f64;
            }
        }
        assert_eq!(ad.o_proj.len(), 3 * 7);

        let mut spec_cfg = SoloSpecConfig::for_body(&body.cfg, 8, 31, 4, 8);
        spec_cfg.moe.top_ke = Some(4);
        spec_cfg.rel_bias_neg_mode = RelBiasNegMode::AbsDist;

        let dir = tempfile::tempdir().unwrap();

        // 1. PEFT TML round-trip
        let peft_tml_dir = dir.path().join("peft_tml");
        export_solospec_peft(&ad, &body.cfg, &spec_cfg, &peft_tml_dir, PeftNaming::Tml, "inkling2-test").unwrap();
        assert!(peft_tml_dir.join(SOLOSPEC_CONFIG_FILE).exists());
        let (ad_tml, cfg_tml) = import_solospec_peft(&peft_tml_dir, body.cfg.num_hidden_layers).unwrap();
        assert_eq!(cfg_tml, spec_cfg);
        assert_eq!(ad_tml.o_proj.len(), ad.o_proj.len());

        // 2. PEFT HF round-trip (`model.layers.<l>.self_attn.*`)
        let peft_hf_dir = dir.path().join("peft_hf");
        export_solospec_peft(&ad, &body.cfg, &spec_cfg, &peft_hf_dir, PeftNaming::Hf, "inkling2-test").unwrap();
        let (ad_hf, cfg_hf) = import_solospec_peft(&peft_hf_dir, body.cfg.num_hidden_layers).unwrap();
        assert_eq!(cfg_hf, spec_cfg);
        assert_eq!(ad_hf.o_proj.len(), ad.o_proj.len());

        // 3. GGUF SoloSpec sidecar round-trip (`blk.<l>.attn_{q,k,v,output,rel,gate,sink_proj}.lora_{a,b}`)
        let gguf_path = dir.path().join("solospec.gguf");
        let sha = export_solospec_gguf(&ad, &body.cfg, &spec_cfg, &gguf_path, GgufLoraNaming::SoloSpec).unwrap();
        assert_eq!(sha.len(), 64);
        let raw_bytes = std::fs::read(&gguf_path).unwrap();
        let info = gguf::decode_any(&raw_bytes).unwrap();
        for p in Proj::ALL_SOLOSPEC {
            assert!(
                info.tensor(&format!("blk.0.{}.lora_a", p.gguf_stem())).is_some(),
                "missing blk.0.{}.lora_a",
                p.gguf_stem()
            );
            assert!(
                info.tensor(&format!("blk.0.{}.lora_b", p.gguf_stem())).is_some(),
                "missing blk.0.{}.lora_b",
                p.gguf_stem()
            );
        }
        let (ad_gguf, _kv) = import_solospec_gguf(&gguf_path).unwrap();
        assert_eq!(ad_gguf.o_proj.len(), ad.o_proj.len());
        for (orig, loaded) in ad.o_proj.iter().zip(ad_gguf.o_proj.iter()) {
            assert_eq!((orig.layer, orig.proj, orig.r), (loaded.layer, loaded.proj, loaded.r));
            for (x, y) in orig.a.iter().zip(loaded.a.iter()) {
                assert!(((*x as f32 as f64) - *y).abs() < 1e-6);
            }
            for (x, y) in orig.b.iter().zip(loaded.b.iter()) {
                assert!(((*x as f32 as f64) - *y).abs() < 1e-6);
            }
        }
    }

    #[test]
    fn all_seven_attention_lora_sites_pass_tape_autograd_gradcheck() {
        // Verify end-to-end exact tape autograd for Q, K, V, O, Rel, Gate, and Sink LoRA sites
        // seeded with SoloSpec TV+CE loss hidden gradient!
        let body = build_synthetic_body(3, 1, 2, 1, true, 612);
        let projs = parse_targets_extended("solospec").unwrap();
        let targets = Targets {
            projs,
            layers: Some(vec![1]),
            r: 2,
            alpha: 4,
        };
        let mut ad = init_solospec_adapter(&body.cfg, &targets, 33);
        let mut rng = InitRng::new(71);
        for s in &mut ad.o_proj {
            for v in s.b.iter_mut() {
                *v = rng.uniform(-0.15, 0.15) as f64;
            }
        }
        let seq = [1u32, 4, 7, 11];
        let v_walk = body.walk::<f64>(&seq, None).unwrap();
        let v_logits = body.logits(&v_walk.hidden, seq.len());
        let vocab = body.cfg.unpadded_vocab_size;
        let mut v_probs = vec![0.0f64; seq.len() * vocab];
        for j in 0..seq.len() {
            let (p, _) = softmax_and_log_softmax(&v_logits[j * vocab..(j + 1) * vocab]).unwrap();
            v_probs[j * vocab..(j + 1) * vocab].copy_from_slice(&p);
        }
        let active = active_positions_from_accepted(2, seq.len()).unwrap();
        let loss_cfg = SoloSpecLossConfig::tv_ce_decayed();
        let (_, _, lm_w, cap) = body.lm_head_parts();

        let eval_loss = |adapter: &Adapter| -> f64 {
            let w = body.walk::<f64>(&seq, Some(adapter)).unwrap();
            let (out, _) = solospec_loss_and_hidden_grad(
                &w.hidden,
                &lm_w,
                Some(cap as f64),
                &v_probs,
                seq.len(),
                body.cfg.hidden_size,
                vocab,
                &active,
                &loss_cfg,
            )
            .unwrap();
            out.loss
        };

        let w0 = body.walk::<f64>(&seq, Some(&ad)).unwrap();
        let (_out0, dh) = solospec_loss_and_hidden_grad(
            &w0.hidden,
            &lm_w,
            Some(cap as f64),
            &v_probs,
            seq.len(),
            body.cfg.hidden_size,
            vocab,
            &active,
            &loss_cfg,
        )
        .unwrap();
        let grads = body.adapter_grads_seeded::<f64>(&seq, &ad, &dh).unwrap();
        assert_eq!(grads.sites.len(), 7);

        // Finite-difference spot check across every single one of the 7 projections (both A and B!)
        let eps = 1e-6f64;
        for site_idx in 0..7 {
            let proj = ad.o_proj[site_idx].proj;
            for is_b in [false, true] {
                let mut probe = ad.clone();
                let (orig, analytical) = if is_b {
                    (probe.o_proj[site_idx].b[0], grads.sites[site_idx].1[0])
                } else {
                    (probe.o_proj[site_idx].a[0], grads.sites[site_idx].0[0])
                };
                if is_b {
                    probe.o_proj[site_idx].b[0] = orig + eps;
                } else {
                    probe.o_proj[site_idx].a[0] = orig + eps;
                }
                let lp = eval_loss(&probe);
                if is_b {
                    probe.o_proj[site_idx].b[0] = orig - eps;
                } else {
                    probe.o_proj[site_idx].a[0] = orig - eps;
                }
                let lm = eval_loss(&probe);
                let num = (lp - lm) / (2.0 * eps);
                let err = (analytical - num).abs();
                assert!(
                    err < 1e-5,
                    "7-proj gradcheck failed for {:?} ({}): analytical={analytical} numerical={num} err={err}",
                    proj,
                    if is_b { "B" } else { "A" }
                );
            }
        }
    }
}
