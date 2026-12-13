// SPDX-License-Identifier: Apache-2.0
//! Pure-Rust Inkling-2 MoE expert adaptation & head-to-head canary engine (Apache-2.0, zero PyTorch).
//!
//! Keeps all transformer layers, pre-trained loop controllers, attention-residual blocks, and
//! native Zero-RoPE + log-scaling context intact while adapting routed MoE experts via:
//! - **REAP Expert Pruning (`ReapPrune`)**: ranks experts per layer by REAP saliency
//!   `sum(gate_weight_e * ||expert_out_e||_2)` and keeps the top `E_new` experts verbatim.
//! - **Clustered Fatter-Expert Merging (`ClusterMerge`)**: clusters `E_src` experts into `E_new`
//!   semantic groups by REAP-weighted spherical k-means on router rows, folds each cluster's
//!   router vector & score-correction bias, and builds a wider `I_new` SwiGLU expert per cluster
//!   from the highest-saliency channels `sum(gate_weight_e * |SiTU(g_c, u_c)| * ||down_col_{e,c}||_2)`.
//!
//! Composes `crate::inkling2::{config, load, body, recut}` and `crate::small::mxfp4_pack` directly
//! so calibration, evaluation, and adapted checkpoint reload share one exact math path.

use std::collections::{BTreeMap, HashMap};
use std::fs::{self, File};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::rc::Rc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use anyhow::{anyhow, bail, Context, Result};
use half::bf16;
use memmap2::Mmap;
use safetensors::tensor::{Dtype, TensorView};
use safetensors::SafeTensors;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use tokenizers::Tokenizer;

use crate::core::{Device, Life, Op, Tape, Tensor};
use crate::inkling2::body::{Body, InNorm, Sconv};
use crate::inkling2::config::Config as InklingConfig;
use crate::inkling2::held::{Held, Tensor as HeldTensor};
use crate::inkling2::load::{read_registry_slid, stream_experts};
use crate::inkling2::prove::{sha256_hex, Proof, Proven};
use crate::inkling2::recut::{
    ExpertWeights, LayerInNorm, LayerSaliency, LoopCtrlWeights, RecutConfig, RecutLayer, RecutTail,
};
use crate::small::mxfp4_pack::pack_mxfp4;
use crate::small::sit::Rung0Row;

/// Adaptation arm selector for Inkling-2 expert reduction.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum AdaptArm {
    /// REAP top-K expert pruning (e.g. `128 -> 48` experts, `top_k = 6`, `I = 1152`).
    ReapPrune {
        target_experts: usize,
        target_top_k: usize,
    },
    /// Router-clustered fatter-expert merging (e.g. `128 -> 32` experts, `top_k = 4`, `I = 1728`).
    ClusterMerge {
        target_experts: usize,
        target_top_k: usize,
        target_inter: usize,
        kmeans_iters: usize,
    },
}

impl AdaptArm {
    pub fn validate(&self, src_experts: usize, src_inter: usize) -> Result<()> {
        match *self {
            AdaptArm::ReapPrune {
                target_experts,
                target_top_k,
            } => {
                if target_experts == 0 || target_experts > src_experts {
                    bail!("ReapPrune target_experts ({target_experts}) must be in 1..={src_experts}");
                }
                if target_top_k == 0 || target_top_k > target_experts {
                    bail!("ReapPrune target_top_k ({target_top_k}) must be in 1..={target_experts}");
                }
            }
            AdaptArm::ClusterMerge {
                target_experts,
                target_top_k,
                target_inter,
                kmeans_iters,
            } => {
                if target_experts == 0 || target_experts > src_experts {
                    bail!("ClusterMerge target_experts ({target_experts}) must be in 1..={src_experts}");
                }
                if target_top_k == 0 || target_top_k > target_experts {
                    bail!("ClusterMerge target_top_k ({target_top_k}) must be in 1..={target_experts}");
                }
                if target_inter == 0 {
                    bail!("ClusterMerge target_inter must be > 0");
                }
                if src_inter >= 32 && !target_inter.is_multiple_of(32) {
                    bail!("ClusterMerge target_inter ({target_inter}) must be a multiple of 32 for MXFP4 alignment");
                }
                if kmeans_iters == 0 {
                    bail!("ClusterMerge kmeans_iters must be >= 1");
                }
            }
        }
        Ok(())
    }

    pub fn target_dims(&self, src_inter: usize) -> (usize, usize, usize) {
        match *self {
            AdaptArm::ReapPrune {
                target_experts,
                target_top_k,
            } => (target_experts, target_top_k, src_inter),
            AdaptArm::ClusterMerge {
                target_experts,
                target_top_k,
                target_inter,
                ..
            } => (target_experts, target_top_k, target_inter),
        }
    }
}

/// Serializable per-layer REAP + SwiGLU channel saliency collected on a calibration corpus.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct LayerSaliencyDump {
    pub layer: usize,
    pub n_experts: usize,
    pub moe_inter: usize,
    pub expert_reap: Vec<f64>,
    pub expert_freq: Vec<u64>,
    /// Flattened `[n_experts * moe_inter]` channel saliency scores.
    pub channel_saliency: Vec<f64>,
}

/// Complete calibration saliency dump across all layers (reused across adaptation arms).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SaliencyDump {
    pub model_dir: String,
    pub rows_used: usize,
    pub tokens_seen: usize,
    pub n_layers: usize,
    pub n_experts: usize,
    pub moe_inter: usize,
    pub layers: Vec<LayerSaliencyDump>,
}

/// Per-board NLL / PPL evaluation report for an Inkling-2 model.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct InklingEvalReport {
    pub model_dir: String,
    pub rows: usize,
    pub n_layers: usize,
    pub n_experts: usize,
    pub top_k: usize,
    pub moe_inter: usize,
    pub loop_start: usize,
    pub loop_end: usize,
    pub loop_passes: usize,
    pub mean_nll: f64,
    pub ppl: f64,
    pub tokens: usize,
    pub by_category_nll: BTreeMap<String, f64>,
    pub by_category_ppl: BTreeMap<String, f64>,
    pub ms_per_row: f64,
}

/// Summary emitted after writing an adapted Inkling-2 checkpoint.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct AdaptReport {
    pub arm: AdaptArm,
    pub src_dir: String,
    pub out_dir: String,
    pub n_layers: usize,
    pub src_experts: usize,
    pub src_inter: usize,
    pub dst_experts: usize,
    pub dst_top_k: usize,
    pub dst_inter: usize,
    pub total_params_est: u64,
    pub mxfp4_experts_gib_est: f64,
    pub avg_cluster_size: f64,
    pub zero_padded_channels: usize,
    pub elapsed_s: f64,
}

// ---------- Inkling-2 Chat Prompt / Pair Encoding ----------

/// Map named reasoning effort levels to the numeric string expected by Inkling-2's chat template.
pub fn effort_to_numeric(effort: &str) -> Result<&'static str> {
    match effort.trim().to_ascii_lowercase().as_str() {
        "none" | "0" | "0.0" => Ok("0"),
        "minimal" | "0.1" => Ok("0.1"),
        "low" | "0.2" => Ok("0.2"),
        "medium" | "0.7" => Ok("0.7"),
        "high" | "0.9" => Ok("0.9"),
        "xhigh" | "max" | "0.99" => Ok("0.99"),
        other => bail!("unknown Inkling effort {other:?} (want none|minimal|low|medium|high|xhigh|max)"),
    }
}

fn encode_plain(tok: &Tokenizer, s: &str) -> Result<Vec<u32>> {
    let enc = tok
        .encode(s, false)
        .map_err(|e| anyhow!("tokenizer encode failed: {e}"))?;
    Ok(enc.get_ids().to_vec())
}

/// Encode `(prompt, answer)` using Inkling-2's exact chat special tokens when present, falling back
/// to plain `User: ... / Assistant: ...` for synthetic test tokenizers.
pub fn encode_inkling_pair(
    tok: &Tokenizer,
    prompt: &str,
    answer: &str,
    effort: &str,
    max_seq: usize,
) -> Result<(Vec<u32>, usize)> {
    encode_inkling_turn(tok, prompt, None, answer, effort, max_seq)
}

/// Encode `(prompt, optional reasoning trace, answer)` using Inkling-2's exact chat template:
/// - With non-empty `reasoning` (Its Whole True Shape, Track R): prompt ends at `<|message_model|>`,
///   target turn is `<|content_thinking|>{reasoning}<|end_message|><|message_model|><|content_text|>{answer}<|end_message|><|content_model_end_sampling|>`.
/// - Without `reasoning` (direct board/Track D): prompt ends at `<|message_model|><|content_text|>`,
///   target turn is `{answer}<|end_message|><|content_model_end_sampling|>`.
pub fn encode_inkling_turn(
    tok: &Tokenizer,
    prompt: &str,
    reasoning: Option<&str>,
    answer: &str,
    effort: &str,
    max_seq: usize,
) -> Result<(Vec<u32>, usize)> {
    let reas_trimmed = reasoning.map(str::trim).filter(|s| !s.is_empty());
    let (mut full, mut tgt) = if let (Some(sys_id), Some(usr_id), Some(mdl_id), Some(txt_id), Some(end_id)) = (
        tok.token_to_id("<|message_system|>"),
        tok.token_to_id("<|message_user|>"),
        tok.token_to_id("<|message_model|>"),
        tok.token_to_id("<|content_text|>"),
        tok.token_to_id("<|end_message|>"),
    ) {
        let eff = effort_to_numeric(effort)?;
        let stop_id = tok.token_to_id("<|content_model_end_sampling|>");
        let think_id = tok.token_to_id("<|content_thinking|>");

        let mut p = Vec::with_capacity(prompt.len() / 3 + 32);
        p.push(sys_id);
        p.push(txt_id);
        p.extend(encode_plain(tok, &format!("Thinking effort level: {eff}"))?);
        p.push(end_id);
        p.push(usr_id);
        p.push(txt_id);
        p.extend(encode_plain(tok, prompt)?);
        p.push(end_id);
        p.push(mdl_id);

        let mut t = Vec::new();
        if let (Some(reas), Some(th_id)) = (reas_trimmed, think_id) {
            t.push(th_id);
            t.extend(encode_plain(tok, reas)?);
            t.push(end_id);
            t.push(mdl_id);
            t.push(txt_id);
            t.extend(encode_plain(tok, answer)?);
            t.push(end_id);
            if let Some(sid) = stop_id {
                t.push(sid);
            }
        } else {
            p.push(txt_id);
            t.extend(encode_plain(tok, answer)?);
            t.push(end_id);
            if let Some(sid) = stop_id {
                t.push(sid);
            }
        }
        (p, t)
    } else {
        let p = encode_plain(tok, &format!("User: {prompt}\nAssistant: "))?;
        let t = match reas_trimmed {
            Some(reas) => encode_plain(tok, &format!("<think>\n{reas}\n</think>\n{answer}"))?,
            None => encode_plain(tok, answer)?,
        };
        (p, t)
    };

    let lo = full.len();
    if lo == 0 {
        bail!("encoded empty Inkling prompt (lo == 0)");
    }
    if tgt.is_empty() {
        bail!("encoded empty Inkling target answer");
    }
    if max_seq > 0 && lo + tgt.len() > max_seq {
        if lo + 1 >= max_seq {
            bail!("prompt length ({lo}) leaves no room under max_seq ({max_seq})");
        }
        tgt.truncate(max_seq - lo);
    }
    full.extend_from_slice(&tgt);
    Ok((full, lo))
}

pub(crate) fn resolve_inkling_row(
    row: &Rung0Row,
    tok: Option<&Tokenizer>,
    effort: &str,
    max_seq: usize,
) -> Result<(Vec<u32>, usize)> {
    if !row.ids.is_empty() && row.lo > 0 && row.lo < row.ids.len() {
        let mut full = row.ids.clone();
        if max_seq > 0 && full.len() > max_seq {
            if row.lo + 1 >= max_seq {
                bail!("row {}: lo={} >= max_seq={}", row.id, row.lo, max_seq);
            }
            full.truncate(max_seq);
        }
        return Ok((full, row.lo));
    }
    if !row.prompt_ids.is_empty() && !row.turn_ids.is_empty() {
        let mut full = row.prompt_ids.clone();
        let lo = full.len();
        let mut turn = row.turn_ids.clone();
        if max_seq > 0 && lo + turn.len() > max_seq {
            if lo + 1 >= max_seq {
                bail!("row {}: prompt_ids={} >= max_seq={}", row.id, lo, max_seq);
            }
            turn.truncate(max_seq - lo);
        }
        full.extend_from_slice(&turn);
        return Ok((full, lo));
    }
    let t = tok.ok_or_else(|| anyhow!("row {}: tokenizer required for text rows", row.id))?;
    let ans = row
        .answer_text()
        .ok_or_else(|| anyhow!("row {}: missing reference_solution/response", row.id))?;
    encode_inkling_turn(t, &row.prompt, row.reasoning.as_deref(), &ans, effort, max_seq)
}

// ---------- Safetensors Directory Proof & Loader into RecutTail ----------

/// Build a canonicalized `inkling2::Proof` for any Inkling-2 safetensors directory (`config.json` +
/// all model shards listed in `model.safetensors.index.json`, or single `model-00001-of-00001.safetensors`
/// / `model.safetensors`), refusing any shard path escaping `dir`.
pub fn open_inkling_dir_proof(dir: &Path) -> Result<Proof> {
    let canon_dir = dir
        .canonicalize()
        .with_context(|| format!("canonicalize {}", dir.display()))?;
    let mut names = vec!["config.json".to_string()];
    let index_path = canon_dir.join("model.safetensors.index.json");
    if index_path.is_file() {
        let raw = fs::read_to_string(&index_path)
            .with_context(|| format!("read {}", index_path.display()))?;
        let v: Value = serde_json::from_str(&raw)
            .with_context(|| format!("parse {}", index_path.display()))?;
        let wm = v
            .get("weight_map")
            .and_then(Value::as_object)
            .ok_or_else(|| anyhow!("{}: missing weight_map", index_path.display()))?;
        let mut shards: Vec<String> = wm
            .values()
            .filter_map(Value::as_str)
            .map(ToString::to_string)
            .collect();
        shards.sort();
        shards.dedup();
        if shards.is_empty() {
            bail!("{}: empty weight_map", index_path.display());
        }
        names.extend(shards);
    } else if canon_dir.join("model-00001-of-00001.safetensors").is_file() {
        names.push("model-00001-of-00001.safetensors".to_string());
    } else if canon_dir.join("model.safetensors").is_file() {
        names.push("model.safetensors".to_string());
    } else {
        bail!("no Inkling safetensors shard found in {}", dir.display());
    }

    let mut files = Vec::with_capacity(names.len());
    for name in names {
        let path = canon_dir.join(&name);
        let canon = path
            .canonicalize()
            .with_context(|| format!("canonicalize {}", path.display()))?;
        if !canon.starts_with(&canon_dir) {
            bail!("shard path escapes model directory: {name}");
        }
        let f = File::open(&canon).with_context(|| format!("open {}", canon.display()))?;
        // Safety: read-only mapping of immutable checkpoint files held open for the proof lifetime.
        let map = unsafe { Mmap::map(&f) }.with_context(|| format!("mmap {}", canon.display()))?;
        files.push(Proven {
            name,
            sha256: String::new(),
            map,
        });
    }
    Ok(Proof {
        dir: canon_dir,
        form: "inkling2".to_string(),
        files,
    })
}

/// Convert `inkling2::Config` into `RecutConfig` for GPU/CPU `Tape<D>` execution.
pub fn recut_config_from_inkling(cfg: &InklingConfig) -> RecutConfig {
    let is_looped = cfg.loop_num_passes > 1 && cfg.loop_layer_index_end > cfg.loop_layer_index_start;
    RecutConfig {
        arch: if is_looped {
            "inkling2_loop".to_string()
        } else {
            "inkling2".to_string()
        },
        n_layers: cfg.num_hidden_layers,
        hidden: cfg.hidden_size,
        n_heads: cfg.num_attention_heads,
        n_kv_heads: cfg.num_key_value_heads,
        head_dim: cfg.head_dim,
        d_rel: cfg.d_rel,
        rel_extent: cfg.rel_extent,
        swa_window: cfg.sliding_window_size,
        attn_res_block_size: cfg.n_layers_per_attn_res_block,
        conv_k: cfg.conv_kernel_size,
        vocab_padded: cfg.vocab_size,
        vocab_unpadded: cfg.unpadded_vocab_size,
        top_k: cfg.num_experts_per_tok,
        moe_inter: cfg.moe_intermediate_size,
        rms_eps: cfg.rms_norm_eps,
        qk_clip: cfg.qk_l2_clip_threshold,
        rel_clip: cfg.rel_l2_clip_threshold,
        log_scale_floor: cfg.log_scaling_n_floor,
        log_scale_alpha: cfg.log_scaling_alpha,
        expert_weights_scale: cfg.route_scale,
        situ_beta: cfg.mlp_gate_softcap,
        situ_linear_beta: cfg.mlp_up_softcap,
        final_logit_softcap: cfg.final_logit_softcapping,
        is_swa: cfg.sliding.clone(),
        n_experts: vec![cfg.n_routed_experts; cfg.num_hidden_layers],
        loop_start: cfg.loop_layer_index_start,
        loop_end: cfg.loop_layer_index_end,
        loop_count: cfg.loop_num_passes,
        loop_gate_rank: cfg.loop_gate_rank,
    }
}

/// Loaded Inkling-2 body resident on a `Tape<D>` (`VkDevice`, `CpuDevice`, or `MtlDevice`).
pub struct LoadedInkling {
    pub src_cfg: InklingConfig,
    pub embed: Tensor,
    pub embed_norm: Tensor,
    pub tail: RecutTail,
    /// Per-layer flattened `[n_experts * moe_inter]` L2 norms of `down[e, :, c]` for channel saliency.
    pub down_col_norms: Vec<Vec<f32>>,
}

fn upload_held_f32<D: Device + 'static>(
    tape: &mut Tape<D>,
    name: &str,
    shape: &[usize],
    t: &HeldTensor,
) -> Result<Tensor> {
    let vals = t.to_f32();
    let expected: usize = shape.iter().product();
    if vals.len() != expected {
        bail!("{name}: held len {} != expected shape {shape:?} ({expected})", vals.len());
    }
    tape.leaf_f32(name, shape, &vals, Life::Persistent, false)
        .map_err(|e| anyhow!("upload {name}: {e}"))
}

fn transpose_2d(src: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    let mut dst = vec![0.0f32; rows * cols];
    for r in 0..rows {
        for c in 0..cols {
            dst[c * rows + r] = src[r * cols + c];
        }
    }
    dst
}

/// Convert TML dynamic sconv static taps `[K, C]` (lag 0 = newest) into `RecutLayer`'s `[C, K]`
/// (oldest-first) layout expected by `Op::ConvShort`.
fn dynamic_sconv_static_to_ck(static_w: &HeldTensor, k: usize, c: usize) -> Vec<f32> {
    let sw = static_w.to_f32();
    let mut out = vec![0.0f32; c * k];
    for lag in 0..k {
        for ch in 0..c {
            out[ch * k + (k - 1 - lag)] = sw[lag * c + ch];
        }
    }
    out
}

/// Compute L2 norm of every column `c in 0..inter` of `down[e, :, c]` (`[E, H, inter]` row-major).
pub fn compute_down_col_norms(down: &HeldTensor, n_experts: usize, h: usize, inter: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; n_experts * inter];
    match &down.data {
        Held::F32(v) => {
            for e in 0..n_experts {
                let mut acc = vec![0.0f64; inter];
                let e_base = e * h * inter;
                for r in 0..h {
                    let row = &v[e_base + r * inter..e_base + (r + 1) * inter];
                    for c in 0..inter {
                        let x = row[c] as f64;
                        acc[c] += x * x;
                    }
                }
                for c in 0..inter {
                    out[e * inter + c] = acc[c].sqrt() as f32;
                }
            }
        }
        Held::Bf16(v) => {
            for e in 0..n_experts {
                let mut acc = vec![0.0f64; inter];
                let e_base = e * h * inter;
                for r in 0..h {
                    let row = &v[e_base + r * inter..e_base + (r + 1) * inter];
                    for c in 0..inter {
                        let x = bf16::from_bits(row[c]).to_f32() as f64;
                        acc[c] += x * x;
                    }
                }
                for c in 0..inter {
                    out[e * inter + c] = acc[c].sqrt() as f32;
                }
            }
        }
    }
    out
}

/// Pack a `[E, rows, cols]` held tensor directly into contiguous block-32 MXFP4 bytes, one expert
/// at a time to keep host staging memory bounded.
fn pack_experts_mxfp4(t: &HeldTensor, n_experts: usize, rows: usize, cols: usize) -> Result<Vec<u8>> {
    if !cols.is_multiple_of(32) {
        bail!("pack_experts_mxfp4: cols ({cols}) must be a multiple of 32");
    }
    let row_bytes = (cols / 32) * 17;
    let mut out = Vec::with_capacity(n_experts * rows * row_bytes);
    let mut buf = vec![0.0f32; rows * cols];
    for e in 0..n_experts {
        let base = e * rows * cols;
        match &t.data {
            Held::F32(v) => buf.copy_from_slice(&v[base..base + rows * cols]),
            Held::Bf16(v) => {
                for (dst, &bits) in buf.iter_mut().zip(&v[base..base + rows * cols]) {
                    *dst = bf16::from_bits(bits).to_f32();
                }
            }
        }
        let packed = pack_mxfp4(&buf)?;
        out.extend_from_slice(&packed);
    }
    Ok(out)
}

/// Load a complete Inkling-2 safetensors directory into `RecutTail` on `tape`.
///
/// When `experts_mxfp4 == true` (and `hidden % 32 == 0 && moe_inter % 32 == 0`), routed experts
/// are streamed layer-by-layer from `NVFP4`/`MXFP8`/`BF16` and packed straight into block-32 MXFP4
/// (`~13 GiB` for 25.88B; `~4.9 GiB` for 10.58B).
pub fn load_inkling_for_recut<D: Device + 'static>(
    dir: &Path,
    experts_mxfp4: bool,
    tape: &mut Tape<D>,
) -> Result<LoadedInkling> {
    let proof = open_inkling_dir_proof(dir)?;
    let cfg_file = proof
        .file("config.json")
        .ok_or_else(|| anyhow!("missing config.json in {}", dir.display()))?;
    let cfg_text = std::str::from_utf8(&cfg_file.map).context("config.json utf-8")?;
    let src_cfg = InklingConfig::from_json(cfg_text).map_err(|e| anyhow!("{e}"))?;
    let reg = read_registry_slid(&proof, &[], src_cfg.unpadded_vocab_size)
        .map_err(|e| anyhow!("read_registry_slid: {e}"))?;
    let body = Body::from_registry(src_cfg.clone(), "inkling2", reg)
        .map_err(|e| anyhow!("Body::from_registry: {e}"))?;
    let rcfg = recut_config_from_inkling(&src_cfg);

    let (h, nh, nkv, hd, d_rel, k, ne, inter) = (
        rcfg.hidden,
        rcfg.n_heads,
        rcfg.n_kv_heads,
        rcfg.head_dim,
        rcfg.d_rel,
        rcfg.conv_k,
        src_cfg.n_routed_experts,
        rcfg.moe_inter,
    );
    let use_mxfp4 = experts_mxfp4 && h.is_multiple_of(32) && inter.is_multiple_of(32);

    let embed = upload_held_f32(tape, "token_embd.weight", &[rcfg.vocab_padded, h], &body.embed)?;
    let embed_norm = upload_held_f32(tape, "token_embd_norm.weight", &[h], &body.embed_norm)?;
    let output_res_query = upload_held_f32(tape, "output_res_query.weight", &[1, h], &body.final_query)?;
    let output_norm = upload_held_f32(tape, "output_norm.weight", &[h], &body.norm)?;
    let lm_head = upload_held_f32(tape, "output.weight", &[rcfg.vocab_unpadded, h], &body.lm_head)?;

    let msg_q_all = body.message_query.to_f32();
    let mut expert_iter = stream_experts(&proof, rcfg.n_layers)
        .map_err(|e| anyhow!("stream_experts: {e}"))?;

    let mut layers = HashMap::with_capacity(rcfg.n_layers);
    let mut down_col_norms = Vec::with_capacity(rcfg.n_layers);

    for il in 0..rcfg.n_layers {
        let lay = &body.layers[il];
        let ext = rcfg.rel_extent_of(il);

        // Stream layer `il`'s experts (`gate_up_proj`, then `down_proj`)
        let (l_gu, n_gu, gu_held) = expert_iter
            .next()
            .ok_or_else(|| anyhow!("missing gate_up_proj for layer {il}"))?
            .map_err(|e| anyhow!("stream gate_up layer {il}: {e}"))?;
        let (l_dn, n_dn, dn_held) = expert_iter
            .next()
            .ok_or_else(|| anyhow!("missing down_proj for layer {il}"))?
            .map_err(|e| anyhow!("stream down layer {il}: {e}"))?;
        if l_gu != il || n_gu != "gate_up_proj" || l_dn != il || n_dn != "down_proj" {
            bail!("unexpected streamed expert order at layer {il}: ({l_gu},{n_gu}), ({l_dn},{n_dn})");
        }
        let col_norms = compute_down_col_norms(&dn_held, ne, h, inter);
        down_col_norms.push(col_norms);

        let experts = if use_mxfp4 {
            let gu_bytes = pack_experts_mxfp4(&gu_held, ne, 2 * inter, h)?;
            let dn_bytes = pack_experts_mxfp4(&dn_held, ne, h, inter)?;
            ExpertWeights::Mxfp4 {
                gate_up: tape
                    .leaf_bytes(&format!("blk.{il}.ffn_gate_up_exps.weight"), &gu_bytes, Life::Persistent)
                    .map_err(|e| anyhow!("upload blk.{il}.ffn_gate_up_exps: {e}"))?,
                down: tape
                    .leaf_bytes(&format!("blk.{il}.ffn_down_exps.weight"), &dn_bytes, Life::Persistent)
                    .map_err(|e| anyhow!("upload blk.{il}.ffn_down_exps: {e}"))?,
            }
        } else {
            ExpertWeights::F32 {
                gate_up: upload_held_f32(
                    tape,
                    &format!("blk.{il}.ffn_gate_up_exps.weight"),
                    &[ne, 2 * inter, h],
                    &gu_held,
                )?,
                down: upload_held_f32(
                    tape,
                    &format!("blk.{il}.ffn_down_exps.weight"),
                    &[ne, h, inter],
                    &dn_held,
                )?,
            }
        };
        drop(gu_held);
        drop(dn_held);

        let in_norm = match &lay.in_norm {
            InNorm::One(w) => LayerInNorm::Swa(upload_held_f32(tape, &format!("blk.{il}.attn_norm.weight"), &[h], w)?),
            InNorm::Three(wq, wk, wv) => LayerInNorm::Global {
                q: upload_held_f32(tape, &format!("blk.{il}.attn_q_inp_norm.weight"), &[h], wq)?,
                k: upload_held_f32(tape, &format!("blk.{il}.attn_k_inp_norm.weight"), &[h], wk)?,
                v: upload_held_f32(tape, &format!("blk.{il}.attn_v_inp_norm.weight"), &[h], wv)?,
            },
        };
        let attn_res_query = match &lay.attention_query {
            None => None,
            Some(q) => {
                let nq = if lay.sliding { 1 } else { 3 };
                Some(upload_held_f32(tape, &format!("blk.{il}.attn_res_query.weight"), &[nq, h], q)?)
            }
        };
        let (k_conv, k_conv_proj) = match &lay.attn.k_sconv {
            Sconv::Static(w) => (
                upload_held_f32(tape, &format!("blk.{il}.attn_k_conv.weight"), &[nkv * hd, k], w)?,
                None,
            ),
            Sconv::Dynamic { static_w, proj } => {
                let sw = dynamic_sconv_static_to_ck(static_w, k, nkv * hd);
                let kc = tape
                    .leaf_f32(&format!("blk.{il}.attn_k_conv.weight"), &[nkv * hd, k], &sw, Life::Persistent, false)
                    .map_err(|e| anyhow!("upload k_conv {il}: {e}"))?;
                let kp = upload_held_f32(tape, &format!("blk.{il}.attn_k_conv_proj.weight"), &[nkv * k, h], proj)?;
                (kc, Some(kp))
            }
        };
        let (v_conv, v_conv_proj) = match &lay.attn.v_sconv {
            Sconv::Static(w) => (
                upload_held_f32(tape, &format!("blk.{il}.attn_v_conv.weight"), &[nkv * hd, k], w)?,
                None,
            ),
            Sconv::Dynamic { static_w, proj } => {
                let sw = dynamic_sconv_static_to_ck(static_w, k, nkv * hd);
                let vc = tape
                    .leaf_f32(&format!("blk.{il}.attn_v_conv.weight"), &[nkv * hd, k], &sw, Life::Persistent, false)
                    .map_err(|e| anyhow!("upload v_conv {il}: {e}"))?;
                let vp = upload_held_f32(tape, &format!("blk.{il}.attn_v_conv_proj.weight"), &[nkv * k, h], proj)?;
                (vc, Some(vp))
            }
        };
        let rel_t = transpose_2d(&lay.attn.rel_proj.to_f32(), d_rel, ext);
        let rel_bias = tape
            .leaf_f32(&format!("blk.{il}.attn_rel_bias.weight"), &[ext, d_rel], &rel_t, Life::Persistent, false)
            .map_err(|e| anyhow!("upload rel_bias {il}: {e}"))?;

        let loop_ctrl = if let Some(gs) = &lay.gates {
            let r = rcfg.loop_gate_rank;
            let li = il - rcfg.loop_start;
            let mq_slice = &msg_q_all[li * 4 * h..(li + 1) * 4 * h];
            let msg_query = tape
                .leaf_f32(&format!("blk.{il}.loop_msg_query.weight"), &[4, h], mq_slice, Life::Persistent, false)
                .map_err(|e| anyhow!("upload msg_query {il}: {e}"))?;
            let sites = [("q", &gs.q), ("k", &gs.k), ("v", &gs.v), ("ffn", &gs.mlp)];
            let mut downs = Vec::with_capacity(4);
            let mut forgets = Vec::with_capacity(4);
            let mut gains = Vec::with_capacity(4);
            for (sname, g) in sites {
                downs.push(upload_held_f32(tape, &format!("blk.{il}.loop_{sname}_ctrl_down.weight"), &[r, 2 * h], &g.down)?);
                forgets.push(upload_held_f32(tape, &format!("blk.{il}.loop_{sname}_ctrl_forget.weight"), &[h, r], &g.forget)?);
                gains.push(upload_held_f32(tape, &format!("blk.{il}.loop_{sname}_ctrl_gain.weight"), &[h, r], &g.message)?);
            }
            Some(LoopCtrlWeights {
                msg_query,
                down: downs.try_into().ok().unwrap(),
                forget: forgets.try_into().ok().unwrap(),
                gain: gains.try_into().ok().unwrap(),
            })
        } else {
            None
        };

        let router_bias: Vec<f64> = lay.router_bias.to_f32().into_iter().map(|x| x as f64).collect();
        layers.insert(
            il,
            RecutLayer {
                il,
                is_swa: lay.sliding,
                n_experts: ne,
                in_norm,
                attn_res_query,
                wq: upload_held_f32(tape, &format!("blk.{il}.attn_q.weight"), &[nh * hd, h], &lay.attn.wq)?,
                wk: upload_held_f32(tape, &format!("blk.{il}.attn_k.weight"), &[nkv * hd, h], &lay.attn.wk)?,
                wv: upload_held_f32(tape, &format!("blk.{il}.attn_v.weight"), &[nkv * hd, h], &lay.attn.wv)?,
                wo: upload_held_f32(tape, &format!("blk.{il}.attn_output.weight"), &[h, nh * hd], &lay.attn.wo)?,
                wgate: upload_held_f32(tape, &format!("blk.{il}.attn_gate.weight"), &[nh * hd, h], &lay.attn.gate)?,
                wrel: upload_held_f32(tape, &format!("blk.{il}.attn_rel.weight"), &[nh * d_rel, h], &lay.attn.wr)?,
                wsink: upload_held_f32(tape, &format!("blk.{il}.attn_sink_proj.weight"), &[nh, h], &lay.attn.sink)?,
                q_clip: upload_held_f32(tape, &format!("blk.{il}.attn_q_clip.weight"), &[nh, hd], &lay.attn.q_scale)?,
                rel_clip: upload_held_f32(tape, &format!("blk.{il}.attn_rel_clip.weight"), &[nh, d_rel], &lay.attn.rel_scale)?,
                rel_bias,
                k_conv,
                v_conv,
                k_conv_proj,
                v_conv_proj,
                attn_post_conv: upload_held_f32(tape, &format!("blk.{il}.attn_post_conv.weight"), &[h, k], &lay.post_attn_conv)?,
                ffn_post_conv: upload_held_f32(tape, &format!("blk.{il}.ffn_post_conv.weight"), &[h, k], &lay.post_mlp_conv)?,
                ffn_res_query: upload_held_f32(tape, &format!("blk.{il}.ffn_res_query.weight"), &[1, h], &lay.mlp_query)?,
                ffn_norm: upload_held_f32(tape, &format!("blk.{il}.ffn_norm.weight"), &[h], &lay.post_attn_norm)?,
                router: upload_held_f32(tape, &format!("blk.{il}.ffn_gate_inp.weight"), &[ne, h], &lay.router)?,
                router_bias,
                experts,
                loop_ctrl,
            },
        );
    }

    let tail = RecutTail {
        cfg: rcfg,
        start: 0,
        layers,
        output_res_query,
        output_norm,
        lm_head,
    };
    Ok(LoadedInkling {
        src_cfg,
        embed,
        embed_norm,
        tail,
        down_col_norms,
    })
}

pub(crate) fn forward_embed<D: Device + 'static>(
    model: &LoadedInkling,
    ids: &[u32],
    tape: &mut Tape<D>,
) -> Result<Tensor> {
    let vocab = model.tail.cfg.vocab_padded;
    for &id in ids {
        if (id as usize) >= vocab {
            bail!("token id {id} >= vocab_padded ({vocab})");
        }
    }
    let ids_rc: Rc<[u32]> = Rc::from(ids.to_vec());
    let x = tape
        .op(Op::GetRows { ids: ids_rc }, &[&model.embed])
        .map_err(|e| anyhow!("embed GetRows: {e}"))?;
    let xn = tape
        .op(Op::RmsNorm { eps: model.tail.cfg.rms_eps }, &[&x])
        .map_err(|e| anyhow!("embed RmsNorm: {e}"))?;
    tape.op(Op::Mul, &[&xn, &model.embed_norm])
        .map_err(|e| anyhow!("embed norm scale: {e}"))
}

// ---------- Evaluation & Calibration Saliency Collection ----------

/// Evaluate teacher-forced NLL and PPL on `rows` using exact `RecutTail` forward (`6..18 x 3` loop).
pub fn eval_inkling_board<D: Device + 'static>(
    model_dir: &Path,
    model: &LoadedInkling,
    rows: &[Rung0Row],
    tok: Option<&Tokenizer>,
    effort: &str,
    max_seq: usize,
    tape: &mut Tape<D>,
) -> Result<InklingEvalReport> {
    if rows.is_empty() {
        bail!("eval_inkling_board: empty board");
    }
    let t0 = Instant::now();
    let mut sum_nll = 0.0f64;
    let mut sum_tok = 0usize;
    let mut cat_nll: BTreeMap<String, (f64, usize)> = BTreeMap::new();
    let mut evaluated = 0usize;

    for row in rows {
        let (ids, lo) = resolve_inkling_row(row, tok, effort, max_seq)?;
        if lo == 0 || lo >= ids.len() {
            continue;
        }
        let targets: Vec<u32> = ids[lo..]
            .iter()
            .copied()
            .filter(|&id| (id as usize) < model.tail.cfg.vocab_unpadded)
            .collect();
        if targets.len() != ids.len() - lo {
            bail!("row {}: target token id >= unpadded_vocab_size ({})", row.id, model.tail.cfg.vocab_unpadded);
        }
        let h0 = forward_embed(model, &ids, tape)?;
        let h_norm = model
            .tail
            .forward_from_boundary_with_saliency(tape, &h0, &[], None)
            .map_err(|e| anyhow!("row {} forward: {e}", row.id))?;
        let lps_t = model
            .tail
            .turn_logprobs(tape, &h_norm, lo, &targets, 64)
            .map_err(|e| anyhow!("row {} turn_logprobs: {e}", row.id))?;
        let lps = tape.read(&lps_t).map_err(|e| anyhow!("row {} read lps: {e}", row.id))?;
        let mut row_nll = 0.0f64;
        for &lp in &lps {
            if !lp.is_finite() {
                bail!("row {}: non-finite logprob ({lp})", row.id);
            }
            row_nll -= lp;
        }
        sum_nll += row_nll;
        sum_tok += lps.len();
        let entry = cat_nll.entry(row.category.clone()).or_insert((0.0, 0));
        entry.0 += row_nll;
        entry.1 += lps.len();
        evaluated += 1;
        tape.end_step().map_err(|e| anyhow!("end_step: {e}"))?;
    }

    if sum_tok == 0 {
        bail!("eval_inkling_board: 0 target tokens evaluated");
    }
    let mean_nll = sum_nll / (sum_tok as f64);
    let mut by_category_nll = BTreeMap::new();
    let mut by_category_ppl = BTreeMap::new();
    for (cat, (cn, ct)) in cat_nll {
        if ct > 0 {
            let m = cn / (ct as f64);
            by_category_nll.insert(cat.clone(), m);
            by_category_ppl.insert(cat, m.min(50.0).exp());
        }
    }
    let ms_per_row = t0.elapsed().as_secs_f64() * 1000.0 / (evaluated.max(1) as f64);
    Ok(InklingEvalReport {
        model_dir: model_dir.display().to_string(),
        rows: evaluated,
        n_layers: model.src_cfg.num_hidden_layers,
        n_experts: model.src_cfg.n_routed_experts,
        top_k: model.src_cfg.num_experts_per_tok,
        moe_inter: model.src_cfg.moe_intermediate_size,
        loop_start: model.src_cfg.loop_layer_index_start,
        loop_end: model.src_cfg.loop_layer_index_end,
        loop_passes: model.src_cfg.loop_num_passes,
        mean_nll,
        ppl: mean_nll.min(50.0).exp(),
        tokens: sum_tok,
        by_category_nll,
        by_category_ppl,
        ms_per_row,
    })
}

/// Collect exact per-layer REAP expert saliency & SwiGLU channel saliency across `rows`.
pub fn collect_expert_channel_saliency<D: Device + 'static>(
    model_dir: &Path,
    model: &LoadedInkling,
    rows: &[Rung0Row],
    tok: Option<&Tokenizer>,
    effort: &str,
    max_seq: usize,
    tape: &mut Tape<D>,
) -> Result<SaliencyDump> {
    if rows.is_empty() {
        bail!("collect_expert_channel_saliency: empty calibration rows");
    }
    let n_layers = model.src_cfg.num_hidden_layers;
    let n_experts = model.src_cfg.n_routed_experts;
    let moe_inter = model.src_cfg.moe_intermediate_size;

    let mut sals = Vec::with_capacity(n_layers);
    for il in 0..n_layers {
        sals.push(
            LayerSaliency::new(n_experts, moe_inter, model.down_col_norms[il].clone())
                .map_err(|e| anyhow!("init LayerSaliency {il}: {e}"))?,
        );
    }

    let mut rows_used = 0usize;
    let mut tokens_seen = 0usize;
    for row in rows {
        let (ids, _lo) = match resolve_inkling_row(row, tok, effort, max_seq) {
            Ok(v) => v,
            Err(_) => continue,
        };
        if ids.is_empty() {
            continue;
        }
        let h0 = forward_embed(model, &ids, tape)?;
        let _h_norm = model
            .tail
            .forward_from_boundary_with_saliency(tape, &h0, &[], Some(&mut sals))
            .map_err(|e| anyhow!("calibration row {} forward: {e}", row.id))?;
        rows_used += 1;
        tokens_seen += ids.len();
        tape.end_step().map_err(|e| anyhow!("end_step: {e}"))?;
    }
    if rows_used == 0 {
        bail!("collect_expert_channel_saliency: 0 valid calibration rows processed");
    }

    let layers = sals
        .into_iter()
        .enumerate()
        .map(|(layer, s)| LayerSaliencyDump {
            layer,
            n_experts,
            moe_inter,
            expert_reap: s.expert_reap,
            expert_freq: s.expert_freq,
            channel_saliency: s.channel_saliency,
        })
        .collect();

    Ok(SaliencyDump {
        model_dir: model_dir.display().to_string(),
        rows_used,
        tokens_seen,
        n_layers,
        n_experts,
        moe_inter,
        layers,
    })
}

// ---------- Pure-Math Expert Pruning & Clustered Fatter-Expert Merging ----------

/// Deterministic top-K expert selection by REAP saliency (tie-broken by frequency, then index).
pub fn select_reap_experts(reap: &[f64], freq: &[u64], target_e: usize) -> Result<Vec<usize>> {
    if reap.len() != freq.len() || target_e == 0 || target_e > reap.len() {
        bail!(
            "select_reap_experts: invalid sizes reap={}, freq={}, target_e={target_e}",
            reap.len(),
            freq.len()
        );
    }
    let mut idx: Vec<usize> = (0..reap.len()).collect();
    idx.sort_by(|&a, &b| {
        let ra = if reap[a].is_finite() { reap[a] } else { f64::NEG_INFINITY };
        let rb = if reap[b].is_finite() { reap[b] } else { f64::NEG_INFINITY };
        rb.total_cmp(&ra)
            .then_with(|| freq[b].cmp(&freq[a]))
            .then_with(|| a.cmp(&b))
    });
    idx.truncate(target_e);
    idx.sort_unstable();
    Ok(idx)
}

fn dot_f64(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(&x, &y)| x * y).sum()
}

fn normalize_vec(v: &mut [f64]) {
    let n = v.iter().map(|&x| x * x).sum::<f64>().sqrt();
    if n > 1e-12 && n.is_finite() {
        for x in v.iter_mut() {
            *x /= n;
        }
    }
}

/// Deterministic REAP-weighted spherical k-means clustering of `E` expert router vectors `[E, H]`
/// into `target_k` non-empty clusters.
pub fn cluster_experts_weighted_spherical(
    router: &[f32],
    h: usize,
    reap: &[f64],
    target_k: usize,
    iters: usize,
) -> Result<Vec<Vec<usize>>> {
    let e = reap.len();
    if e == 0 || h == 0 || router.len() != e * h {
        bail!("cluster_experts: router len {} != {e}*{h}", router.len());
    }
    if target_k == 0 || target_k > e {
        bail!("cluster_experts: target_k ({target_k}) must be in 1..={e}");
    }
    if target_k == e {
        return Ok((0..e).map(|i| vec![i]).collect());
    }

    let mut unit = vec![vec![0.0f64; h]; e];
    let mut weights = vec![0.0f64; e];
    for i in 0..e {
        for j in 0..h {
            unit[i][j] = router[i * h + j] as f64;
        }
        normalize_vec(&mut unit[i]);
        let r = reap[i];
        weights[i] = if r.is_finite() && r > 0.0 { r } else { 1e-12 };
    }

    // Deterministic saliency-weighted farthest-point centroid seeding.
    let mut chosen = Vec::with_capacity(target_k);
    let mut used = vec![false; e];
    let first = (0..e)
        .max_by(|&a, &b| weights[a].total_cmp(&weights[b]).then_with(|| b.cmp(&a)))
        .unwrap();
    chosen.push(first);
    used[first] = true;

    let mut max_sim = vec![f64::NEG_INFINITY; e];
    for i in 0..e {
        max_sim[i] = dot_f64(&unit[i], &unit[first]);
    }
    while chosen.len() < target_k {
        let mut best_i = None;
        let mut best_score = f64::NEG_INFINITY;
        for i in 0..e {
            if used[i] {
                continue;
            }
            let dist = (1.0 - max_sim[i]).max(0.0);
            let score = weights[i] * (dist + 1e-9);
            if score > best_score {
                best_score = score;
                best_i = Some(i);
            }
        }
        let next = best_i.ok_or_else(|| anyhow!("cluster seeding exhausted"))?;
        chosen.push(next);
        used[next] = true;
        for i in 0..e {
            let s = dot_f64(&unit[i], &unit[next]);
            if s > max_sim[i] {
                max_sim[i] = s;
            }
        }
    }

    let mut centroids: Vec<Vec<f64>> = chosen.iter().map(|&i| unit[i].clone()).collect();
    let mut assign = vec![0usize; e];

    for _ in 0..iters.max(1) {
        let mut changed = false;
        let mut counts = vec![0usize; target_k];
        for i in 0..e {
            let mut best_c = 0usize;
            let mut best_s = f64::NEG_INFINITY;
            for (c, mu) in centroids.iter().enumerate() {
                let s = dot_f64(&unit[i], mu);
                if s > best_s {
                    best_s = s;
                    best_c = c;
                }
            }
            if assign[i] != best_c {
                assign[i] = best_c;
                changed = true;
            }
            counts[best_c] += 1;
        }

        // Repair any empty cluster deterministically by taking the lowest-similarity member of the largest cluster.
        for c in 0..target_k {
            if counts[c] > 0 {
                continue;
            }
            let donor = (0..target_k)
                .max_by(|&a, &b| counts[a].cmp(&counts[b]).then_with(|| b.cmp(&a)))
                .unwrap();
            let member = (0..e)
                .filter(|&i| assign[i] == donor)
                .min_by(|&a, &b| {
                    let sa = dot_f64(&unit[a], &centroids[donor]);
                    let sb = dot_f64(&unit[b], &centroids[donor]);
                    sa.total_cmp(&sb).then_with(|| a.cmp(&b))
                })
                .unwrap();
            counts[donor] -= 1;
            assign[member] = c;
            counts[c] = 1;
            changed = true;
        }

        for c in 0..target_k {
            centroids[c].fill(0.0);
        }
        for i in 0..e {
            let c = assign[i];
            let w = weights[i];
            for j in 0..h {
                centroids[c][j] += w * unit[i][j];
            }
        }
        for mu in &mut centroids {
            normalize_vec(mu);
        }
        if !changed {
            break;
        }
    }

    let mut clusters = vec![Vec::new(); target_k];
    for (i, &c) in assign.iter().enumerate() {
        clusters[c].push(i);
    }
    // Sort clusters deterministically by total REAP descending so cluster 0 is highest saliency.
    clusters.sort_by(|a, b| {
        let sa: f64 = a.iter().map(|&i| weights[i]).sum();
        let sb: f64 = b.iter().map(|&i| weights[i]).sum();
        sb.total_cmp(&sa).then_with(|| a[0].cmp(&b[0]))
    });
    Ok(clusters)
}

/// Re-interleave `[gate (I, H); up (I, H)]` rows into TML's alternating `[g0, u0, g1, u1, ...]`
/// `w13_weight` BF16 byte buffer so `inkling2::load::deinterleave_rows` restores `[gate; up]` bit-exact.
fn interleave_gate_up_bf16_bytes(gate_rows: &[u16], up_rows: &[u16], inter: usize, h: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(2 * inter * h * 2);
    for c in 0..inter {
        let g = &gate_rows[c * h..(c + 1) * h];
        let u = &up_rows[c * h..(c + 1) * h];
        for &bits in g {
            out.extend_from_slice(&bits.to_le_bytes());
        }
        for &bits in u {
            out.extend_from_slice(&bits.to_le_bytes());
        }
    }
    out
}

fn held_as_bf16_bits(t: &HeldTensor) -> Vec<u16> {
    match &t.data {
        Held::Bf16(v) => v.clone(),
        Held::F32(v) => v.iter().map(|&x| bf16::from_f32(x).to_bits()).collect(),
    }
}

struct AdaptedLayerData {
    router_bf16: Vec<u8>,
    router_bias_f32: Vec<u8>,
    w13_bf16: Vec<u8>,
    w2_bf16: Vec<u8>,
    zero_padded_channels: usize,
    avg_cluster_size: f64,
}

#[allow(clippy::too_many_arguments)]
fn adapt_layer_weights(
    arm: &AdaptArm,
    h: usize,
    src_e: usize,
    src_inter: usize,
    router_f32: &[f32],
    router_bias_f32: &[f32],
    gu_held: &HeldTensor,
    dn_held: &HeldTensor,
    sal: &LayerSaliencyDump,
) -> Result<AdaptedLayerData> {
    let gu_bits = held_as_bf16_bits(gu_held);
    let dn_bits = held_as_bf16_bits(dn_held);
    if gu_bits.len() != src_e * 2 * src_inter * h || dn_bits.len() != src_e * h * src_inter {
        bail!("adapt_layer_weights: expert tensor length mismatch");
    }

    match *arm {
        AdaptArm::ReapPrune { target_experts, .. } => {
            let keep = select_reap_experts(&sal.expert_reap, &sal.expert_freq, target_experts)?;
            let mut r_out = Vec::with_capacity(target_experts * h * 2);
            let mut rb_out = Vec::with_capacity(target_experts * 4);
            let mut w13_out = Vec::with_capacity(target_experts * 2 * src_inter * h * 2);
            let mut w2_out = Vec::with_capacity(target_experts * h * src_inter * 2);

            for &ei in &keep {
                for &v in &router_f32[ei * h..(ei + 1) * h] {
                    r_out.extend_from_slice(&bf16::from_f32(v).to_bits().to_le_bytes());
                }
                rb_out.extend_from_slice(&router_bias_f32[ei].to_le_bytes());

                let g_base = ei * 2 * src_inter * h;
                let u_base = g_base + src_inter * h;
                let g_rows = &gu_bits[g_base..u_base];
                let u_rows = &gu_bits[u_base..u_base + src_inter * h];
                w13_out.extend_from_slice(&interleave_gate_up_bf16_bytes(g_rows, u_rows, src_inter, h));

                let d_base = ei * h * src_inter;
                for &bits in &dn_bits[d_base..d_base + h * src_inter] {
                    w2_out.extend_from_slice(&bits.to_le_bytes());
                }
            }
            Ok(AdaptedLayerData {
                router_bf16: r_out,
                router_bias_f32: rb_out,
                w13_bf16: w13_out,
                w2_bf16: w2_out,
                zero_padded_channels: 0,
                avg_cluster_size: 1.0,
            })
        }
        AdaptArm::ClusterMerge {
            target_experts,
            target_inter,
            kmeans_iters,
            ..
        } => {
            let clusters = cluster_experts_weighted_spherical(
                router_f32,
                h,
                &sal.expert_reap,
                target_experts,
                kmeans_iters,
            )?;
            let mut r_out = Vec::with_capacity(target_experts * h * 2);
            let mut rb_out = Vec::with_capacity(target_experts * 4);
            let mut w13_out = Vec::with_capacity(target_experts * 2 * target_inter * h * 2);
            let mut w2_out = Vec::with_capacity(target_experts * h * target_inter * 2);
            let mut zero_padded = 0usize;

            let mut g_buf = vec![0u16; target_inter * h];
            let mut u_buf = vec![0u16; target_inter * h];
            let mut d_buf = vec![0u16; h * target_inter];

            for members in &clusters {
                // Fold router vector & bias via REAP-weighted mean.
                let mut r_acc = vec![0.0f64; h];
                let mut b_acc = 0.0f64;
                let mut w_sum = 0.0f64;
                for &ei in members {
                    let w = sal.expert_reap[ei];
                    let w = if w.is_finite() && w > 0.0 { w } else { 1e-12 };
                    w_sum += w;
                    for j in 0..h {
                        r_acc[j] += w * (router_f32[ei * h + j] as f64);
                    }
                    b_acc += w * (router_bias_f32[ei] as f64);
                }
                for j in 0..h {
                    r_out.extend_from_slice(&bf16::from_f32((r_acc[j] / w_sum) as f32).to_bits().to_le_bytes());
                }
                rb_out.extend_from_slice(&((b_acc / w_sum) as f32).to_le_bytes());

                // Pool all SwiGLU channels across cluster members and select top `target_inter`.
                let mut cands: Vec<(usize, usize, f64, f64)> =
                    Vec::with_capacity(members.len() * src_inter);
                for &ei in members {
                    let er = if sal.expert_reap[ei].is_finite() {
                        sal.expert_reap[ei]
                    } else {
                        0.0
                    };
                    let base = ei * src_inter;
                    for ch in 0..src_inter {
                        let cs = sal.channel_saliency[base + ch];
                        let cs = if cs.is_finite() { cs } else { 0.0 };
                        cands.push((ei, ch, cs, er));
                    }
                }
                cands.sort_by(|a, b| {
                    b.2.total_cmp(&a.2)
                        .then_with(|| b.3.total_cmp(&a.3))
                        .then_with(|| a.0.cmp(&b.0))
                        .then_with(|| a.1.cmp(&b.1))
                });
                let take = cands.len().min(target_inter);
                zero_padded += target_inter - take;

                g_buf.fill(0);
                u_buf.fill(0);
                d_buf.fill(0);
                for (dst_c, &(ei, src_c, _, _)) in cands[..take].iter().enumerate() {
                    let g_src = ei * 2 * src_inter * h + src_c * h;
                    let u_src = ei * 2 * src_inter * h + (src_inter + src_c) * h;
                    g_buf[dst_c * h..(dst_c + 1) * h].copy_from_slice(&gu_bits[g_src..g_src + h]);
                    u_buf[dst_c * h..(dst_c + 1) * h].copy_from_slice(&gu_bits[u_src..u_src + h]);
                    let d_e_base = ei * h * src_inter;
                    for r in 0..h {
                        d_buf[r * target_inter + dst_c] = dn_bits[d_e_base + r * src_inter + src_c];
                    }
                }
                w13_out.extend_from_slice(&interleave_gate_up_bf16_bytes(&g_buf, &u_buf, target_inter, h));
                for &bits in &d_buf {
                    w2_out.extend_from_slice(&bits.to_le_bytes());
                }
            }

            Ok(AdaptedLayerData {
                router_bf16: r_out,
                router_bias_f32: rb_out,
                w13_bf16: w13_out,
                w2_bf16: w2_out,
                zero_padded_channels: zero_padded,
                avg_cluster_size: (src_e as f64) / (target_experts as f64),
            })
        }
    }
}

fn is_replaced_moe_key(name: &str) -> bool {
    let Some(rest) = name.strip_prefix("model.llm.layers.") else {
        return false;
    };
    let Some((_, field)) = rest.split_once('.') else {
        return false;
    };
    field == "mlp.gate.weight"
        || field == "mlp.gate.bias"
        || field.starts_with("mlp.experts.w13_weight")
        || field.starts_with("mlp.experts.w2_weight")
}

static ATOMIC_TMP_SEQ: AtomicU64 = AtomicU64::new(1);

pub(crate) fn atomic_tmp_path(target: &Path) -> PathBuf {
    let seq = ATOMIC_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let pid = std::process::id();
    let name = target
        .file_name()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_else(|| "tmp".to_string());
    target.with_file_name(format!(".{name}.tmp.{pid}.{seq}"))
}

pub(crate) fn write_atomic_bytes(target: &Path, bytes: &[u8]) -> Result<()> {
    let tmp = atomic_tmp_path(target);
    let write_res = (|| -> Result<()> {
        let mut f = File::create(&tmp).with_context(|| format!("create {}", tmp.display()))?;
        f.write_all(bytes)
            .with_context(|| format!("write {}", tmp.display()))?;
        f.sync_all()
            .with_context(|| format!("sync {}", tmp.display()))?;
        Ok(())
    })();
    if let Err(e) = write_res {
        let _ = fs::remove_file(&tmp);
        return Err(e);
    }
    fs::rename(&tmp, target).with_context(|| {
        let _ = fs::remove_file(&tmp);
        format!("rename {} -> {}", tmp.display(), target.display())
    })
}

/// Estimate host RAM (GiB) required by `write_adapted_checkpoint` to hold adapted BF16 expert tensors.
pub fn estimate_adapt_write_gib(dir: &Path, arm: &AdaptArm) -> Result<f64> {
    let cfg_path = dir.join("config.json");
    let cfg_text = fs::read_to_string(&cfg_path)
        .with_context(|| format!("read {}", cfg_path.display()))?;
    let src_cfg = InklingConfig::from_json(&cfg_text).map_err(|e| anyhow!("{e}"))?;
    let (dst_e, _dst_top_k, dst_inter) = arm.target_dims(src_cfg.moe_intermediate_size);
    let h = src_cfg.hidden_size as u64;
    let l = src_cfg.num_hidden_layers as u64;
    let expert_bf16 = l
        .checked_mul(dst_e as u64)
        .and_then(|v| v.checked_mul(3u64 * h * (dst_inter as u64)))
        .and_then(|v| v.checked_mul(2))
        .ok_or_else(|| anyhow!("estimate_adapt_write_gib: byte size overflow"))?;
    // Include ~2 GiB headroom for one streamed source layer + router/index buffers.
    Ok((expert_bf16 as f64) / ((1u64 << 30) as f64) + 2.0)
}

/// Adapt `src_dir` using `saliency` + `arm` and write a clean, self-contained Inkling-2 checkpoint
/// at `out_dir` (valid `config.json`, `model-00001-of-00001.safetensors`, `model.safetensors.index.json`,
/// tokenizer/chat template files, and `SHA256SUMS`).
pub fn write_adapted_checkpoint(
    src_dir: &Path,
    out_dir: &Path,
    saliency: &SaliencyDump,
    arm: &AdaptArm,
) -> Result<AdaptReport> {
    let t0 = Instant::now();
    let proof = open_inkling_dir_proof(src_dir)?;
    // Fail closed BEFORE allocating or writing if out_dir aliases src_dir (prevents SIGBUS / overwriting mmapped shards!).
    fs::create_dir_all(out_dir).with_context(|| format!("mkdir {}", out_dir.display()))?;
    let canon_out = out_dir
        .canonicalize()
        .with_context(|| format!("canonicalize {}", out_dir.display()))?;
    if canon_out == proof.dir {
        bail!(
            "refusing to write adapted checkpoint into source model directory {} (would corrupt mmapped source shards)",
            proof.dir.display()
        );
    }

    let cfg_file = proof
        .file("config.json")
        .ok_or_else(|| anyhow!("missing config.json in {}", src_dir.display()))?;
    let cfg_text = std::str::from_utf8(&cfg_file.map).context("config.json utf-8")?;
    let src_cfg = InklingConfig::from_json(cfg_text).map_err(|e| anyhow!("{e}"))?;
    arm.validate(src_cfg.n_routed_experts, src_cfg.moe_intermediate_size)?;

    let src_e = src_cfg.n_routed_experts;
    let src_inter = src_cfg.moe_intermediate_size;
    let want_ch = src_e
        .checked_mul(src_inter)
        .ok_or_else(|| anyhow!("src_e * src_inter overflow"))?;
    if saliency.layers.len() != src_cfg.num_hidden_layers {
        bail!(
            "saliency has {} layers, checkpoint has {}",
            saliency.layers.len(),
            src_cfg.num_hidden_layers
        );
    }
    for (il, l) in saliency.layers.iter().enumerate() {
        if l.layer != il || l.n_experts != src_e || l.moe_inter != src_inter {
            bail!(
                "saliency layer {il} mismatch: got (layer={}, E={}, I={}), expected ({il}, {src_e}, {src_inter})",
                l.layer,
                l.n_experts,
                l.moe_inter,
            );
        }
        if l.expert_reap.len() != src_e
            || l.expert_freq.len() != src_e
            || l.channel_saliency.len() != want_ch
        {
            bail!(
                "saliency layer {il} truncated vector lengths: reap={} (want {src_e}), freq={} (want {src_e}), channel_saliency={} (want {want_ch})",
                l.expert_reap.len(),
                l.expert_freq.len(),
                l.channel_saliency.len(),
            );
        }
    }

    let (dst_e, dst_top_k, dst_inter) = arm.target_dims(src_inter);
    let h = src_cfg.hidden_size;

    // Load router weights & biases via slid registry (no 49 GiB BF16 experts resident!).
    let reg = read_registry_slid(&proof, &[], src_cfg.unpadded_vocab_size)
        .map_err(|e| anyhow!("read_registry_slid: {e}"))?;
    let body = Body::from_registry(src_cfg.clone(), "inkling2", reg)
        .map_err(|e| anyhow!("Body::from_registry: {e}"))?;

    let mut expert_iter = stream_experts(&proof, src_cfg.num_hidden_layers)
        .map_err(|e| anyhow!("stream_experts: {e}"))?;

    let mut adapted_owned: Vec<(String, Dtype, Vec<usize>, Vec<u8>)> =
        Vec::with_capacity(src_cfg.num_hidden_layers * 4);
    let mut total_zero_padded = 0usize;
    let mut sum_cluster = 0.0f64;

    for il in 0..src_cfg.num_hidden_layers {
        let (_, _, gu_held) = expert_iter
            .next()
            .ok_or_else(|| anyhow!("missing gate_up_proj for layer {il}"))?
            .map_err(|e| anyhow!("stream gate_up {il}: {e}"))?;
        let (_, _, dn_held) = expert_iter
            .next()
            .ok_or_else(|| anyhow!("missing down_proj for layer {il}"))?
            .map_err(|e| anyhow!("stream down {il}: {e}"))?;

        let router_f32 = body.layers[il].router.to_f32();
        let router_bias_f32 = body.layers[il].router_bias.to_f32();
        let ad = adapt_layer_weights(
            arm,
            h,
            src_e,
            src_inter,
            &router_f32,
            &router_bias_f32,
            &gu_held,
            &dn_held,
            &saliency.layers[il],
        )?;
        total_zero_padded += ad.zero_padded_channels;
        sum_cluster += ad.avg_cluster_size;

        adapted_owned.push((
            format!("model.llm.layers.{il}.mlp.gate.weight"),
            Dtype::BF16,
            vec![dst_e, h],
            ad.router_bf16,
        ));
        adapted_owned.push((
            format!("model.llm.layers.{il}.mlp.gate.bias"),
            Dtype::F32,
            vec![dst_e],
            ad.router_bias_f32,
        ));
        adapted_owned.push((
            format!("model.llm.layers.{il}.mlp.experts.w13_weight"),
            Dtype::BF16,
            vec![dst_e, 2 * dst_inter, h],
            ad.w13_bf16,
        ));
        adapted_owned.push((
            format!("model.llm.layers.{il}.mlp.experts.w2_weight"),
            Dtype::BF16,
            vec![dst_e, h, dst_inter],
            ad.w2_bf16,
        ));
    }
    drop(body);

    // Borrow untouched tensors directly from mmap'd source shards (zero host-RAM duplication!).
    let mut parsed_shards = Vec::new();
    for f in &proof.files {
        if f.name.ends_with(".safetensors") {
            let st = SafeTensors::deserialize(&f.map)
                .map_err(|e| anyhow!("deserialize {}: {e}", f.name))?;
            parsed_shards.push(st);
        }
    }

    let mut all_views: BTreeMap<String, TensorView<'_>> = BTreeMap::new();
    for st in &parsed_shards {
        for (name, view) in st.tensors() {
            if is_replaced_moe_key(&name) {
                continue;
            }
            all_views.insert(name, view);
        }
    }
    for (name, dtype, shape, bytes) in &adapted_owned {
        let tv = TensorView::new(*dtype, shape.clone(), bytes)
            .map_err(|e| anyhow!("TensorView {name}: {e}"))?;
        all_views.insert(name.clone(), tv);
    }

    let shard_name = "model-00001-of-00001.safetensors";
    let shard_path = canon_out.join(shard_name);
    let shard_tmp = atomic_tmp_path(&shard_path);
    if let Err(e) = safetensors::serialize_to_file(&all_views, None, &shard_tmp) {
        let _ = fs::remove_file(&shard_tmp);
        bail!("write {}: {e}", shard_tmp.display());
    }
    fs::rename(&shard_tmp, &shard_path).with_context(|| {
        let _ = fs::remove_file(&shard_tmp);
        format!("rename {} -> {}", shard_tmp.display(), shard_path.display())
    })?;

    // Write model.safetensors.index.json atomically
    let mut weight_map = serde_json::Map::new();
    let mut total_size: u64 = 0;
    for (name, view) in &all_views {
        weight_map.insert(name.clone(), Value::String(shard_name.to_string()));
        total_size += view.data().len() as u64;
    }
    let index_json = serde_json::json!({
        "metadata": { "total_size": total_size },
        "weight_map": weight_map,
    });
    write_atomic_bytes(
        &canon_out.join("model.safetensors.index.json"),
        (serde_json::to_string_pretty(&index_json)? + "\n").as_bytes(),
    )?;

    // Patch config.json cleanly & write atomically
    let mut cfg_val: Value = serde_json::from_str(cfg_text)?;
    let target_obj = if let Some(tc) = cfg_val.get_mut("text_config").and_then(Value::as_object_mut) {
        tc
    } else {
        cfg_val
            .as_object_mut()
            .ok_or_else(|| anyhow!("config.json root is not an object"))?
    };
    target_obj.insert("n_routed_experts".to_string(), Value::from(dst_e as u64));
    target_obj.insert("num_experts_per_tok".to_string(), Value::from(dst_top_k as u64));
    target_obj.insert("intermediate_size".to_string(), Value::from(dst_inter as u64));
    if target_obj.contains_key("moe_intermediate_size") {
        target_obj.insert("moe_intermediate_size".to_string(), Value::from(dst_inter as u64));
    }
    let new_cfg_str = serde_json::to_string_pretty(&cfg_val)? + "\n";
    // Validate patched config parses cleanly through inkling2::Config::from_json!
    let _validated = InklingConfig::from_json(&new_cfg_str)
        .map_err(|e| anyhow!("adapted config.json failed InklingConfig validation: {e}"))?;
    write_atomic_bytes(&canon_out.join("config.json"), new_cfg_str.as_bytes())?;

    // Copy optional tokenizer & template assets cleanly (guarded against symlink escape!)
    for fname in [
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "chat_template.jinja",
        "generation_config.json",
        "processor_config.json",
    ] {
        let src = proof.dir.join(fname);
        if src.is_file() {
            let canon_asset = src
                .canonicalize()
                .with_context(|| format!("canonicalize asset {}", src.display()))?;
            if !canon_asset.starts_with(&proof.dir) {
                bail!("asset {fname} symlink escapes source model directory");
            }
            fs::copy(&canon_asset, canon_out.join(fname))
                .with_context(|| format!("copy {fname} to {}", canon_out.display()))?;
        }
    }

    // Write SHA256SUMS over key output files atomically
    let mut sums = String::new();
    for fname in ["config.json", "model.safetensors.index.json", shard_name] {
        let p = canon_out.join(fname);
        let f = File::open(&p)?;
        let map = unsafe { Mmap::map(&f) }?;
        sums.push_str(&format!("{}  {}\n", sha256_hex(&map), fname));
    }
    write_atomic_bytes(&canon_out.join("SHA256SUMS"), sums.as_bytes())?;

    // Compute honest parameter count & MXFP4 expert footprint estimate
    let expert_params: u64 = (src_cfg.num_hidden_layers as u64)
        * (dst_e as u64)
        * (3 * (h as u64) * (dst_inter as u64));
    let mut non_expert_params: u64 = 0;
    for (name, view) in &all_views {
        if !name.contains(".mlp.experts.") {
            let elems: u64 = view.shape().iter().map(|&d| d as u64).product();
            non_expert_params += elems;
        }
    }
    let mxfp4_experts_gib = (expert_params as f64) * (17.0 / 32.0) / ((1u64 << 30) as f64);

    Ok(AdaptReport {
        arm: arm.clone(),
        src_dir: src_dir.display().to_string(),
        out_dir: out_dir.display().to_string(),
        n_layers: src_cfg.num_hidden_layers,
        src_experts: src_e,
        src_inter,
        dst_experts: dst_e,
        dst_top_k,
        dst_inter,
        total_params_est: expert_params + non_expert_params,
        mxfp4_experts_gib_est: mxfp4_experts_gib,
        avg_cluster_size: sum_cluster / (src_cfg.num_hidden_layers as f64),
        zero_padded_channels: total_zero_padded,
        elapsed_s: t0.elapsed().as_secs_f64(),
    })
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::cpu::CpuDevice;
    use rand_chacha::rand_core::{Rng, SeedableRng};
    use rand_chacha::ChaCha20Rng;

    fn rand_bf16_bytes(n: usize, scale: f32, rng: &mut ChaCha20Rng) -> Vec<u8> {
        let mut out = Vec::with_capacity(n * 2);
        for _ in 0..n {
            let u = ((rng.next_u64() >> 11) as f64) / ((1u64 << 53) as f64);
            let v = ((u * 2.0 - 1.0) as f32) * scale;
            out.extend_from_slice(&bf16::from_f32(v).to_bits().to_le_bytes());
        }
        out
    }

    fn rand_f32_bytes(n: usize, scale: f32, rng: &mut ChaCha20Rng) -> Vec<u8> {
        let mut out = Vec::with_capacity(n * 4);
        for _ in 0..n {
            let u = ((rng.next_u64() >> 11) as f64) / ((1u64 << 53) as f64);
            let v = ((u * 2.0 - 1.0) as f32) * scale;
            out.extend_from_slice(&v.to_le_bytes());
        }
        out
    }

    fn ones_f32_bytes(n: usize) -> Vec<u8> {
        let mut out = Vec::with_capacity(n * 4);
        for _ in 0..n {
            out.extend_from_slice(&1.0f32.to_le_bytes());
        }
        out
    }

    /// Build a tiny valid 3-layer looped Inkling-2 checkpoint directory (`n_layers=3, block=1,
    /// loop=1..2 x 2, H=32, E=8, top_k=2, I=32, vocab=64`).
    pub(crate) fn build_synthetic_inkling_dir(dir: &Path) -> Result<()> {
        fs::create_dir_all(dir)?;
        let (h, nh, nkv, hd, d_rel, ext, swa, k, e, inter, vocab, r) =
            (32usize, 4usize, 2usize, 8usize, 4usize, 16usize, 8usize, 2usize, 8usize, 32usize, 64usize, 4usize);
        let cfg = serde_json::json!({
            "model_type": "inkling2_loop",
            "text_config": {
                "model_type": "inkling2_loop_text",
                "vocab_size": vocab,
                "unpadded_vocab_size": vocab,
                "hidden_size": h,
                "num_hidden_layers": 3,
                "num_attention_heads": nh,
                "num_key_value_heads": nkv,
                "head_dim": hd,
                "swa_num_attention_heads": nh,
                "swa_num_key_value_heads": nkv,
                "swa_head_dim": hd,
                "sliding_window_size": swa,
                "d_rel": d_rel,
                "rel_extent": ext,
                "log_scaling_n_floor": 8192,
                "log_scaling_alpha": 0.1,
                "rms_norm_eps": 1e-6,
                "sconv_kernel_size": k,
                "intermediate_size": inter,
                "n_routed_experts": e,
                "num_experts_per_tok": 2,
                "route_scale": 2.0,
                "qk_l2_clip_threshold": 22.627416997969522,
                "rel_l2_clip_threshold": 8.0,
                "n_layers_per_attn_res_block": 1,
                "mlp_gate_softcap": 4.0,
                "mlp_up_softcap": 25.0,
                "final_logit_softcapping": 30.0,
                "layer_types": ["hybrid_sliding", "hybrid_sliding", "hybrid"],
                "loop_config": {
                    "core_start": 1,
                    "core_end": 2,
                    "num_passes": 2,
                    "gate_rank": r
                }
            }
        });
        fs::write(dir.join("config.json"), serde_json::to_string_pretty(&cfg)?)?;

        let mut rng = ChaCha20Rng::seed_from_u64(42);
        let mut owned: Vec<(String, Dtype, Vec<usize>, Vec<u8>)> = Vec::new();
        macro_rules! push_bf16 {
            ($name:expr, $shape:expr, $scale:expr) => {{
                let sh: Vec<usize> = $shape;
                let n: usize = sh.iter().product();
                owned.push(($name, Dtype::BF16, sh, rand_bf16_bytes(n, $scale, &mut rng)));
            }};
        }
        macro_rules! push_f32 {
            ($name:expr, $shape:expr, $bytes:expr) => {{
                owned.push(($name, Dtype::F32, $shape, $bytes));
            }};
        }

        push_bf16!("model.llm.embed.weight".into(), vec![vocab, h], 0.2);
        push_f32!("model.llm.embed_norm.weight".into(), vec![h], ones_f32_bytes(h));
        push_f32!("model.llm.norm.weight".into(), vec![h], ones_f32_bytes(h));
        push_bf16!("model.llm.unembed.weight".into(), vec![vocab, h], 0.1);
        push_f32!("model.llm.attn_res.output_query".into(), vec![h], rand_f32_bytes(h, 0.1, &mut rng));
        push_f32!("model.llm.middle_cycle_cross_pass_queries".into(), vec![2, h], rand_f32_bytes(2 * h, 0.1, &mut rng));
        push_f32!("model.llm.middle_cycle_cross_pass_kv_queries".into(), vec![2, h], rand_f32_bytes(2 * h, 0.1, &mut rng));

        for il in 0..3 {
            let sliding = il < 2;
            let p = format!("model.llm.layers.{il}");
            if il > 0 {
                let qsh = if sliding { vec![h] } else { vec![3, h] };
                let qn: usize = qsh.iter().product();
                push_f32!(format!("model.llm.attn_res.attn_queries.{}", il - 1), qsh, rand_f32_bytes(qn, 0.1, &mut rng));
            }
            push_f32!(format!("model.llm.attn_res.mlp_queries.{il}"), vec![h], rand_f32_bytes(h, 0.1, &mut rng));
            if sliding {
                push_f32!(format!("{p}.attn_norm.weight"), vec![h], ones_f32_bytes(h));
            } else {
                push_f32!(format!("{p}.q_input_norm.weight"), vec![h], ones_f32_bytes(h));
                push_f32!(format!("{p}.k_input_norm.weight"), vec![h], ones_f32_bytes(h));
                push_f32!(format!("{p}.v_input_norm.weight"), vec![h], ones_f32_bytes(h));
            }
            push_f32!(format!("{p}.mlp_norm.weight"), vec![h], ones_f32_bytes(h));
            push_bf16!(format!("{p}.attn.wq_du.weight"), vec![nh * hd, h], 0.15);
            push_f32!(format!("{p}.attn.q_l2_clip.scale"), vec![nh, hd], ones_f32_bytes(nh * hd));
            push_bf16!(format!("{p}.attn.wk_dv.weight"), vec![nkv * hd, h], 0.15);
            push_bf16!(format!("{p}.attn.wv_dv.weight"), vec![nkv * hd, h], 0.15);
            if sliding {
                push_f32!(format!("{p}.attn.k_sconv.weight"), vec![nkv * hd, 1, k], rand_f32_bytes(nkv * hd * k, 0.05, &mut rng));
                push_f32!(format!("{p}.attn.v_sconv.weight"), vec![nkv * hd, 1, k], rand_f32_bytes(nkv * hd * k, 0.05, &mut rng));
            } else {
                push_f32!(format!("{p}.attn.k_sconv.static_w"), vec![k, nkv * hd], rand_f32_bytes(k * nkv * hd, 0.05, &mut rng));
                push_bf16!(format!("{p}.attn.k_sconv.weight_proj"), vec![nkv * k, h], 0.05);
                push_f32!(format!("{p}.attn.v_sconv.static_w"), vec![k, nkv * hd], rand_f32_bytes(k * nkv * hd, 0.05, &mut rng));
                push_bf16!(format!("{p}.attn.v_sconv.weight_proj"), vec![nkv * k, h], 0.05);
            }
            let e_ext = if sliding { swa } else { ext };
            push_bf16!(format!("{p}.attn.wr_du.weight"), vec![nh * d_rel, h], 0.1);
            push_f32!(format!("{p}.attn.rel_l2_clip.scale"), vec![nh, d_rel], ones_f32_bytes(nh * d_rel));
            push_f32!(format!("{p}.attn.rel_logits_proj.proj"), vec![d_rel, e_ext], rand_f32_bytes(d_rel * e_ext, 0.05, &mut rng));
            push_bf16!(format!("{p}.attn.wo_ud.weight"), vec![h, nh * hd], 0.15);
            push_bf16!(format!("{p}.attn.gate_attn.weight"), vec![nh * hd, h], 0.1);
            push_bf16!(format!("{p}.attn.attn_sink_proj.weight"), vec![nh, h], 0.1);
            push_f32!(format!("{p}.attn_sconv.weight"), vec![h, 1, k], rand_f32_bytes(h * k, 0.05, &mut rng));
            push_f32!(format!("{p}.mlp_sconv.weight"), vec![h, 1, k], rand_f32_bytes(h * k, 0.05, &mut rng));
            push_bf16!(format!("{p}.mlp.gate.weight"), vec![e, h], 0.2);
            push_f32!(format!("{p}.mlp.gate.bias"), vec![e], rand_f32_bytes(e, 0.05, &mut rng));
            push_bf16!(format!("{p}.mlp.experts.w13_weight"), vec![e, 2 * inter, h], 0.15);
            push_bf16!(format!("{p}.mlp.experts.w2_weight"), vec![e, h, inter], 0.15);
            if il == 1 {
                for who in ["attn", "k", "v", "mlp"] {
                    push_bf16!(format!("{p}.controllers.{who}.down_weight"), vec![r, 2 * h], 0.1);
                    push_f32!(format!("{p}.controllers.{who}.forget_weight"), vec![h, r], rand_f32_bytes(h * r, 0.05, &mut rng));
                    push_f32!(format!("{p}.controllers.{who}.gain_weight"), vec![h, r], rand_f32_bytes(h * r, 0.05, &mut rng));
                }
            }
        }

        let mut views = BTreeMap::new();
        for (name, dt, sh, bytes) in &owned {
            views.insert(name.clone(), TensorView::new(*dt, sh.clone(), bytes)?);
        }
        safetensors::serialize_to_file(&views, None, &dir.join("model-00001-of-00001.safetensors"))?;
        Ok(())
    }

    #[test]
    fn inkling_adapt_reap_and_cluster_merge_roundtrip_and_eval_finite() {
        let tmp = std::env::temp_dir().join(format!("incubator-inkling-adapt-test-{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        let src = tmp.join("src");
        let out_reap = tmp.join("out_reap");
        let out_merge = tmp.join("out_merge");
        build_synthetic_inkling_dir(&src).expect("build synthetic inkling dir");

        let rows = vec![
            Rung0Row {
                id: "r0".into(),
                category: "rust".into(),
                prompt: String::new(),
                reasoning: None,
                reference_solution: None,
                prompt_ids: vec![1, 5, 9, 12],
                turn_ids: vec![15, 20, 25, 30],
                ids: vec![],
                lo: 0,
                teacher_lp: None,
                weight: 1.0,
            },
            Rung0Row {
                id: "r1".into(),
                category: "cpp20".into(),
                prompt: String::new(),
                reasoning: None,
                reference_solution: None,
                prompt_ids: vec![2, 7, 11],
                turn_ids: vec![18, 22, 31, 40, 44],
                ids: vec![],
                lo: 0,
                teacher_lp: None,
                weight: 1.0,
            },
        ];

        // 1. Load source into RecutTail (F32 & MXFP4 both work on H=32, I=32!), verify parity vs Body::walk!
        let mut tape = Tape::new(CpuDevice::<f32>::new());
        let loaded = load_inkling_for_recut(&src, false, &mut tape).expect("load src f32");
        let base_eval = eval_inkling_board(&src, &loaded, &rows, None, "low", 64, &mut tape).expect("base eval");
        assert!(base_eval.mean_nll.is_finite() && base_eval.ppl.is_finite() && base_eval.ppl > 1.0);
        assert_eq!(base_eval.n_experts, 8);
        assert_eq!(base_eval.moe_inter, 32);

        // Verify RecutTail forward matches reference inkling2::Body::walk on row 0!
        let proof = open_inkling_dir_proof(&src).unwrap();
        let cfg_text = std::str::from_utf8(&proof.file("config.json").unwrap().map).unwrap();
        let ref_cfg = InklingConfig::from_json(cfg_text).unwrap();
        let ref_reg = crate::inkling2::load::read_registry(&proof, &[], ref_cfg.unpadded_vocab_size).unwrap();
        let ref_body = Body::from_registry(ref_cfg, "test", ref_reg).unwrap();
        let ids0 = [1u32, 5, 9, 12, 15, 20, 25, 30];
        let ref_walk = ref_body.walk::<f32>(&ids0, None).unwrap();
        let h0 = forward_embed(&loaded, &ids0, &mut tape).unwrap();
        let h_norm = loaded.tail.forward_from_boundary_with_saliency(&mut tape, &h0, &[], None).unwrap();
        let got_h = tape.read(&h_norm).unwrap();
        tape.end_step().unwrap();
        assert_eq!(got_h.len(), ref_walk.hidden.len());
        let max_diff = got_h
            .iter()
            .zip(&ref_walk.hidden)
            .map(|(&a, &b)| (a - (b as f64)).abs())
            .fold(0.0f64, f64::max);
        assert!(max_diff < 1e-4, "RecutTail vs Body::walk hidden max_diff={max_diff}");

        // 2. Collect exact REAP + SwiGLU channel saliency
        let sal = collect_expert_channel_saliency(&src, &loaded, &rows, None, "low", 64, &mut tape).expect("collect saliency");
        assert_eq!(sal.layers.len(), 3);
        for l in &sal.layers {
            assert_eq!(l.expert_reap.len(), 8);
            assert_eq!(l.channel_saliency.len(), 8 * 32);
            assert!(l.expert_reap.iter().sum::<f64>() > 0.0);
            assert!(l.channel_saliency.iter().sum::<f64>() > 0.0);
        }

        // 3. Arm B: REAP prune 8 -> 4 experts, top_k=2, I=32
        let arm_b = AdaptArm::ReapPrune {
            target_experts: 4,
            target_top_k: 2,
        };
        let rep_b = write_adapted_checkpoint(&src, &out_reap, &sal, &arm_b).expect("write reap");
        assert_eq!((rep_b.dst_experts, rep_b.dst_top_k, rep_b.dst_inter), (4, 2, 32));
        let cfg_b = InklingConfig::from_json(&fs::read_to_string(out_reap.join("config.json")).unwrap()).expect("reload cfg_b");
        assert_eq!((cfg_b.n_routed_experts, cfg_b.num_experts_per_tok, cfg_b.moe_intermediate_size), (4, 2, 32));
        let mut tape_b = Tape::new(CpuDevice::<f32>::new());
        let loaded_b = load_inkling_for_recut(&out_reap, true, &mut tape_b).expect("reload reap mxfp4");
        let eval_b = eval_inkling_board(&out_reap, &loaded_b, &rows, None, "low", 64, &mut tape_b).expect("eval reap");
        assert!(eval_b.mean_nll.is_finite() && eval_b.ppl.is_finite());

        // 4. Arm A: Clustered fatter-expert merge 8 -> 2 experts, top_k=1, I=64 (2x wider!)
        let arm_a = AdaptArm::ClusterMerge {
            target_experts: 2,
            target_top_k: 1,
            target_inter: 64,
            kmeans_iters: 10,
        };
        let rep_a = write_adapted_checkpoint(&src, &out_merge, &sal, &arm_a).expect("write merge");
        assert_eq!((rep_a.dst_experts, rep_a.dst_top_k, rep_a.dst_inter), (2, 1, 64));
        let cfg_a = InklingConfig::from_json(&fs::read_to_string(out_merge.join("config.json")).unwrap()).expect("reload cfg_a");
        assert_eq!((cfg_a.n_routed_experts, cfg_a.num_experts_per_tok, cfg_a.moe_intermediate_size), (2, 1, 64));
        let mut tape_a = Tape::new(CpuDevice::<f32>::new());
        let loaded_a = load_inkling_for_recut(&out_merge, true, &mut tape_a).expect("reload merge mxfp4");
        let eval_a = eval_inkling_board(&out_merge, &loaded_a, &rows, None, "low", 64, &mut tape_a).expect("eval merge");
        assert!(eval_a.mean_nll.is_finite() && eval_a.ppl.is_finite());

        // 5. Regression guards: out_dir == src_dir refused (HIGH-1) and truncated saliency refused (MEDIUM-3)
        let err_same = write_adapted_checkpoint(&src, &src, &sal, &arm_b).unwrap_err();
        assert!(
            err_same.to_string().contains("source model directory"),
            "unexpected error for same-dir write: {err_same}"
        );
        let mut bad_sal = sal.clone();
        bad_sal.layers[0].channel_saliency.pop();
        let err_trunc = write_adapted_checkpoint(&src, &tmp.join("out_trunc"), &bad_sal, &arm_a).unwrap_err();
        assert!(
            err_trunc.to_string().contains("truncated vector lengths"),
            "unexpected error for truncated saliency: {err_trunc}"
        );

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn adapt_arm_validation_refuses_bad_shapes() {
        assert!(AdaptArm::ReapPrune { target_experts: 0, target_top_k: 1 }.validate(128, 1152).is_err());
        assert!(AdaptArm::ReapPrune { target_experts: 48, target_top_k: 49 }.validate(128, 1152).is_err());
        assert!(AdaptArm::ClusterMerge { target_experts: 32, target_top_k: 4, target_inter: 1730, kmeans_iters: 10 }.validate(128, 1152).is_err());
        assert!(AdaptArm::ClusterMerge { target_experts: 32, target_top_k: 4, target_inter: 1728, kmeans_iters: 0 }.validate(128, 1152).is_err());
        assert!(AdaptArm::ClusterMerge { target_experts: 32, target_top_k: 4, target_inter: 1728, kmeans_iters: 20 }.validate(128, 1152).is_ok());
    }

    #[test]
    fn resolve_inkling_row_preserves_reasoning_whole_turn_and_direct_pair() {
        let mut vocab = serde_json::Map::new();
        for (i, w) in [
            "<unk>",
            "<|message_system|>",
            "<|message_user|>",
            "<|message_model|>",
            "<|end_message|>",
            "<|content_thinking|>",
            "<|content_text|>",
            "<|content_model_end_sampling|>",
            "Thinking",
            "effort",
            "level:",
            "0.7",
            "solve",
            "step",
            "ans",
        ]
        .iter()
        .enumerate()
        {
            vocab.insert((*w).to_string(), serde_json::json!(i));
        }
        let doc = serde_json::json!({
            "version": "1.0",
            "model": { "type": "WordLevel", "vocab": vocab, "unk_token": "<unk>" },
            "pre_tokenizer": { "type": "WhitespaceSplit" }
        });
        let tok = Tokenizer::from_bytes(doc.to_string().as_bytes()).unwrap();
        let id = |s: &str| tok.token_to_id(s).unwrap();

        let track_r: Rung0Row = serde_json::from_str(
            r#"{"id":"r1","domain":"code","prompt":"solve","reasoning":"step","response":"ans"}"#,
        )
        .unwrap();
        assert_eq!(track_r.category, "code");
        let (ids_r, lo_r) = resolve_inkling_row(&track_r, Some(&tok), "medium", 128).unwrap();
        assert_eq!(ids_r[lo_r - 1], id("<|message_model|>"));
        assert_eq!(
            &ids_r[lo_r..],
            &[
                id("<|content_thinking|>"),
                id("step"),
                id("<|end_message|>"),
                id("<|message_model|>"),
                id("<|content_text|>"),
                id("ans"),
                id("<|end_message|>"),
                id("<|content_model_end_sampling|>"),
            ]
        );

        let direct: Rung0Row = serde_json::from_str(
            r#"{"id":"d1","category":"qa","prompt":"solve","reference_solution":"ans"}"#,
        )
        .unwrap();
        let (ids_d, lo_d) = resolve_inkling_row(&direct, Some(&tok), "medium", 128).unwrap();
        assert_eq!(ids_d[lo_d - 1], id("<|content_text|>"));
        assert_eq!(
            &ids_d[lo_d..],
            &[id("ans"), id("<|end_message|>"), id("<|content_model_end_sampling|>")]
        );
    }
}
