// SPDX-License-Identifier: Apache-2.0
//! Lossless HuggingFace MXFP4 safetensors loader for GPT-OSS bodies.
//!
//! Empirically verified bit-exact (`max |diff| = 0.0`) packing differences between
//! HuggingFace safetensors MXFP4 and `incubator`'s block-32 MXFP4 format:
//! - HF stores `[E, out_dim, in_dim / 32, 16]` `U8` nibble pairs plus separate
//!   `[E, out_dim, in_dim / 32]` `U8` E8M0 scale exponents (`2^(e - 127)`).
//!   Within each 32-element block, byte `i` (`0..16`) holds contiguous pairs:
//!   element `2*i` in the low nibble and element `2*i + 1` in the high nibble.
//! - `incubator`'s `Op::GroupedMatmulMxfp4` (matching `inkling2::dequant::mxfp4`)
//!   stores 17-byte blocks `[scale_byte, 16 split-half nibble bytes]` where byte `j`
//!   (`0..16`) holds element `j` in the low nibble and element `j + 16` in the high nibble.
//! - Because `e8m0_half(e) * MXFP4_KVALUES[q] == 2^(e - 127) * E2M1[q]` identically for
//!   every 4-bit code `q` and every exponent `e`, repacking HF MXFP4 into 17-byte blocks
//!   is a 100% lossless 4-bit nibble permutation (zero dequantize/requantize error).
//! - HF `gate_up_proj` interleaves rows per expert: even rows `2*r` are `gate`,
//!   odd rows `2*r + 1` are `up` (matching `gate_up_proj_bias`).

use std::collections::{BTreeMap, HashMap};
use std::fs::{self, File};
use std::path::{Component, Path, PathBuf};

use anyhow::{anyhow, bail, Context, Result};
use half::{bf16, f16};
use memmap2::Mmap;
use safetensors::{Dtype, SafeTensors};
use serde::Deserialize;

use crate::core::{Device, Life, Tape, Tensor};
use crate::gpt_oss::body::{GptOssBody, GptOssLayer};
use crate::gpt_oss::config::GptOssConfig;
use crate::inkling2::dequant::MXFP4_BLOCK_BYTES;
use crate::small::mxfp4_pack::MXFP4_BLOCK_ELEMS;

/// Losslessly repack one 32-element HF MXFP4 block (`16` contiguous-pair nibble bytes
/// + `1` E8M0 exponent byte) into a 17-byte split-half block for `Op::GroupedMatmulMxfp4`.
#[inline]
pub fn repack_hf_mxfp4_block(hf_blk: &[u8; 16], scale: u8) -> [u8; MXFP4_BLOCK_BYTES] {
    let mut nib = [0u8; MXFP4_BLOCK_ELEMS];
    for i in 0..16 {
        let b = hf_blk[i];
        nib[2 * i] = b & 0x0f;
        nib[2 * i + 1] = b >> 4;
    }
    let mut out = [0u8; MXFP4_BLOCK_BYTES];
    out[0] = scale;
    for j in 0..16 {
        out[1 + j] = (nib[j] & 0x0f) | ((nib[j + 16] & 0x0f) << 4);
    }
    out
}

/// Losslessly repack HF MXFP4 `blocks [E, rows, cols / 32, 16]` + `scales [E, rows, cols / 32]`
/// into contiguous 17-byte block-32 MXFP4 bytes `[E, rows, cols / 32 * 17]`.
pub fn repack_hf_mxfp4_to_block32(
    blocks: &[u8],
    scales: &[u8],
    experts: usize,
    rows: usize,
    cols: usize,
) -> Result<Vec<u8>> {
    if !cols.is_multiple_of(MXFP4_BLOCK_ELEMS) {
        bail!("repack_hf_mxfp4: cols ({cols}) must be a multiple of {MXFP4_BLOCK_ELEMS}");
    }
    let bpr = cols / MXFP4_BLOCK_ELEMS;
    let total_blocks = experts
        .checked_mul(rows)
        .and_then(|v| v.checked_mul(bpr))
        .ok_or_else(|| anyhow!("repack_hf_mxfp4: block count overflow"))?;
    let want_blk_bytes = total_blocks
        .checked_mul(16)
        .ok_or_else(|| anyhow!("repack_hf_mxfp4: block byte size overflow"))?;
    if blocks.len() != want_blk_bytes {
        bail!(
            "repack_hf_mxfp4: blocks len {} != expected {} for [{experts}, {rows}, {bpr}, 16]",
            blocks.len(),
            want_blk_bytes
        );
    }
    if scales.len() != total_blocks {
        bail!(
            "repack_hf_mxfp4: scales len {} != expected {} for [{experts}, {rows}, {bpr}]",
            scales.len(),
            total_blocks
        );
    }
    let out_bytes = total_blocks
        .checked_mul(MXFP4_BLOCK_BYTES)
        .ok_or_else(|| anyhow!("repack_hf_mxfp4: output byte size overflow"))?;
    let mut out = Vec::with_capacity(out_bytes);
    for (idx, (&s, blk_chunk)) in scales.iter().zip(blocks.chunks_exact(16)).enumerate() {
        let _ = idx;
        let arr: &[u8; 16] = blk_chunk.try_into().expect("chunk len 16");
        out.extend_from_slice(&repack_hf_mxfp4_block(arr, s));
    }
    Ok(out)
}

/// Deinterleave HF `gate_up_proj` MXFP4 weights (`[E, 2 * inter, hidden / 32, 16]` +
/// `[E, 2 * inter, hidden / 32]`) into separate block-32 MXFP4 `(gate, up)` buffers,
/// where even rows `2*r` are `gate` and odd rows `2*r + 1` are `up`.
pub fn deinterleave_gate_up_mxfp4(
    blocks: &[u8],
    scales: &[u8],
    experts: usize,
    inter: usize,
    hidden: usize,
) -> Result<(Vec<u8>, Vec<u8>)> {
    if !hidden.is_multiple_of(MXFP4_BLOCK_ELEMS) {
        bail!("deinterleave_gate_up_mxfp4: hidden ({hidden}) must be a multiple of {MXFP4_BLOCK_ELEMS}");
    }
    let bpr = hidden / MXFP4_BLOCK_ELEMS;
    let rows2 = inter
        .checked_mul(2)
        .ok_or_else(|| anyhow!("deinterleave_gate_up_mxfp4: 2*inter overflow"))?;
    let total_blocks = experts
        .checked_mul(rows2)
        .and_then(|v| v.checked_mul(bpr))
        .ok_or_else(|| anyhow!("deinterleave_gate_up_mxfp4: total blocks overflow"))?;
    let want_blk = total_blocks
        .checked_mul(16)
        .ok_or_else(|| anyhow!("deinterleave_gate_up_mxfp4: block bytes overflow"))?;
    if blocks.len() != want_blk || scales.len() != total_blocks {
        bail!(
            "deinterleave_gate_up_mxfp4: shape mismatch blocks={} (want {want_blk}), scales={} (want {total_blocks})",
            blocks.len(),
            scales.len()
        );
    }

    let half_bytes = experts
        .checked_mul(inter)
        .and_then(|v| v.checked_mul(bpr))
        .and_then(|v| v.checked_mul(MXFP4_BLOCK_BYTES))
        .ok_or_else(|| anyhow!("deinterleave_gate_up_mxfp4: output bytes overflow"))?;
    let mut gate = Vec::with_capacity(half_bytes);
    let mut up = Vec::with_capacity(half_bytes);

    for e in 0..experts {
        for r in 0..inter {
            for (parity, dst) in [(0usize, &mut gate), (1usize, &mut up)] {
                let row_idx = e * rows2 + 2 * r + parity;
                let s_off = row_idx * bpr;
                for b in 0..bpr {
                    let s = scales[s_off + b];
                    let b_off = (s_off + b) * 16;
                    let arr: &[u8; 16] = blocks[b_off..b_off + 16].try_into().expect("16 bytes");
                    dst.extend_from_slice(&repack_hf_mxfp4_block(arr, s));
                }
            }
        }
    }
    Ok((gate, up))
}

/// Deinterleave HF `gate_up_proj_bias` (`[E, 2 * inter]`) into `(exp_b_gate [E, inter], exp_b_up [E, inter])`.
pub fn deinterleave_gate_up_bias(bias: &[f32], experts: usize, inter: usize) -> Result<(Vec<f32>, Vec<f32>)> {
    let want = experts
        .checked_mul(inter)
        .and_then(|v| v.checked_mul(2))
        .ok_or_else(|| anyhow!("deinterleave_gate_up_bias: size overflow"))?;
    if bias.len() != want {
        bail!("deinterleave_gate_up_bias: len {} != expected {want}", bias.len());
    }
    let mut gate = Vec::with_capacity(experts * inter);
    let mut up = Vec::with_capacity(experts * inter);
    for e in 0..experts {
        let base = e * 2 * inter;
        for r in 0..inter {
            gate.push(bias[base + 2 * r]);
            up.push(bias[base + 2 * r + 1]);
        }
    }
    Ok((gate, up))
}

#[derive(Deserialize)]
struct HfSafetensorsIndex {
    weight_map: BTreeMap<String, String>,
}

#[derive(Deserialize)]
struct HfRopeScaling {
    #[serde(default = "default_one_f64")]
    factor: f64,
    #[serde(default = "default_orig_ctx")]
    original_max_position_embeddings: usize,
    #[serde(default = "default_beta_fast")]
    beta_fast: f64,
    #[serde(default = "default_one_f64")]
    beta_slow: f64,
}

fn default_one_f64() -> f64 {
    1.0
}
fn default_orig_ctx() -> usize {
    4096
}
fn default_beta_fast() -> f64 {
    32.0
}
fn default_swiglu_limit() -> f64 {
    7.0
}
fn default_rms_eps() -> f64 {
    1e-5
}
fn default_rope_theta() -> f64 {
    150_000.0
}
fn default_swa_window() -> usize {
    128
}

#[derive(Deserialize)]
struct HfGptOssConfigJson {
    hidden_size: usize,
    #[serde(default)]
    intermediate_size: usize,
    num_hidden_layers: usize,
    num_attention_heads: usize,
    num_key_value_heads: usize,
    head_dim: usize,
    num_local_experts: usize,
    #[serde(default)]
    num_experts_per_tok: Option<usize>,
    #[serde(default)]
    experts_per_token: Option<usize>,
    vocab_size: usize,
    #[serde(default = "default_swa_window")]
    sliding_window: usize,
    #[serde(default = "default_rms_eps")]
    rms_norm_eps: f64,
    #[serde(default = "default_rope_theta")]
    rope_theta: f64,
    #[serde(default)]
    rope_scaling: Option<HfRopeScaling>,
    #[serde(default = "default_swiglu_limit")]
    swiglu_limit: f64,
    #[serde(default)]
    nope_full_layers: bool,
    #[serde(default)]
    log_scaling_n_floor: usize,
    #[serde(default)]
    log_scaling_alpha: f64,
}

/// Parse HuggingFace `config.json` from a GPT-OSS model directory into `GptOssConfig`.
pub fn config_from_hf_dir(dir: &Path) -> Result<GptOssConfig> {
    let cfg_path = dir.join("config.json");
    let raw = fs::read_to_string(&cfg_path)
        .with_context(|| format!("read {}", cfg_path.display()))?;
    let j: HfGptOssConfigJson = serde_json::from_str(&raw)
        .with_context(|| format!("parse {}", cfg_path.display()))?;
    if j.hidden_size == 0
        || j.num_hidden_layers == 0
        || j.num_attention_heads == 0
        || j.num_key_value_heads == 0
        || j.head_dim == 0
        || j.num_local_experts == 0
        || j.vocab_size == 0
    {
        bail!("invalid HF GPT-OSS config dimensions in {}", cfg_path.display());
    }
    if !j.num_attention_heads.is_multiple_of(j.num_key_value_heads) {
        bail!(
            "num_attention_heads ({}) must be divisible by num_key_value_heads ({}) in {}",
            j.num_attention_heads,
            j.num_key_value_heads,
            cfg_path.display()
        );
    }
    let top_k = match (j.num_experts_per_tok, j.experts_per_token) {
        (Some(a), Some(b)) if a != b => {
            bail!("conflicting num_experts_per_tok ({a}) vs experts_per_token ({b}) in {}", cfg_path.display())
        }
        (Some(a), _) => a,
        (None, Some(b)) => b,
        (None, None) => bail!("missing num_experts_per_tok / experts_per_token in {}", cfg_path.display()),
    };
    if top_k == 0 || top_k > j.num_local_experts {
        bail!(
            "top_k ({top_k}) must be in 1..={} in {}",
            j.num_local_experts,
            cfg_path.display()
        );
    }
    let inter = if j.intermediate_size == 0 { j.hidden_size } else { j.intermediate_size };
    let (yarn_factor, yarn_orig_ctx, yarn_beta_fast, yarn_beta_slow) = match j.rope_scaling {
        Some(rs) => (rs.factor, rs.original_max_position_embeddings, rs.beta_fast, rs.beta_slow),
        None => (1.0, 4096, 32.0, 1.0),
    };
    let cfg = GptOssConfig {
        arch: "gpt-oss".to_string(),
        hidden: j.hidden_size,
        moe_intermediate_size: inter,
        n_heads: j.num_attention_heads,
        n_kv_heads: j.num_key_value_heads,
        head_dim: j.head_dim,
        n_experts: j.num_local_experts,
        top_k,
        n_layers: j.num_hidden_layers,
        swa_window: j.sliding_window,
        vocab: j.vocab_size,
        rms_eps: j.rms_norm_eps,
        rope_base: j.rope_theta,
        yarn_factor,
        yarn_orig_ctx,
        yarn_beta_fast,
        yarn_beta_slow,
        gate_max: j.swiglu_limit,
        up_lim: j.swiglu_limit,
        swiglu_alpha: 1.702,
        nope_full_layers: j.nope_full_layers,
        log_scaling_n_floor: j.log_scaling_n_floor,
        log_scaling_alpha: j.log_scaling_alpha,
    };
    cfg.validate_long_context()
        .map_err(|e| anyhow!("invalid long-context config in {}: {e}", cfg_path.display()))?;
    Ok(cfg)
}

fn validate_relative_shard_name(name: &str) -> Result<PathBuf> {
    let p = Path::new(name);
    if p.is_absolute() || name.is_empty() {
        bail!("invalid shard path in weight_map: {name:?}");
    }
    for c in p.components() {
        if !matches!(c, Component::Normal(_)) {
            bail!("unsafe shard path component in weight_map: {name:?}");
        }
    }
    Ok(p.to_path_buf())
}

/// Read-only memory-mapped multi-shard HuggingFace safetensors archive.
pub struct HfSafetensorsPack {
    shards: Vec<Mmap>,
    /// tensor name -> shard index
    index: HashMap<String, usize>,
}

impl HfSafetensorsPack {
    /// Open either a sharded (`model.safetensors.index.json`) or single-file (`model.safetensors`) HF directory.
    pub fn open(dir: &Path) -> Result<Self> {
        let canon_dir = dir
            .canonicalize()
            .with_context(|| format!("canonicalize model dir {}", dir.display()))?;
        let index_path = canon_dir.join("model.safetensors.index.json");
        let single_path = canon_dir.join("model.safetensors");
        let mut shards: Vec<Mmap> = Vec::new();
        let mut index: HashMap<String, usize> = HashMap::new();

        if index_path.is_file() {
            let raw = fs::read_to_string(&index_path)
                .with_context(|| format!("read {}", index_path.display()))?;
            let idx: HfSafetensorsIndex = serde_json::from_str(&raw)
                .with_context(|| format!("parse {}", index_path.display()))?;
            let mut file_to_idx: HashMap<String, usize> = HashMap::new();
            for (tensor_name, shard_rel) in idx.weight_map {
                let si = if let Some(&existing) = file_to_idx.get(&shard_rel) {
                    existing
                } else {
                    let rel = validate_relative_shard_name(&shard_rel)?;
                    let full = canon_dir.join(&rel);
                    let canon_shard = full
                        .canonicalize()
                        .with_context(|| format!("canonicalize shard {}", full.display()))?;
                    if !canon_shard.starts_with(&canon_dir) {
                        bail!(
                            "shard path escapes model directory: {} -> {}",
                            shard_rel,
                            canon_shard.display()
                        );
                    }
                    let f = File::open(&canon_shard)
                        .with_context(|| format!("open shard {}", canon_shard.display()))?;
                    // Safety: read-only mapping of immutable safetensors shard.
                    let map = unsafe { Mmap::map(&f) }
                        .with_context(|| format!("mmap shard {}", canon_shard.display()))?;
                    // Validate header upfront so corrupt shards fail fast.
                    let _ = SafeTensors::deserialize(&map)
                        .map_err(|e| anyhow!("invalid safetensors header in {}: {e}", canon_shard.display()))?;
                    let si = shards.len();
                    shards.push(map);
                    file_to_idx.insert(shard_rel, si);
                    si
                };
                index.insert(tensor_name, si);
            }
        } else if single_path.is_file() {
            let canon_single = single_path
                .canonicalize()
                .with_context(|| format!("canonicalize {}", single_path.display()))?;
            if !canon_single.starts_with(&canon_dir) {
                bail!("model.safetensors escapes model directory");
            }
            let f = File::open(&canon_single)
                .with_context(|| format!("open {}", canon_single.display()))?;
            // Safety: read-only mapping of immutable safetensors file.
            let map = unsafe { Mmap::map(&f) }
                .with_context(|| format!("mmap {}", canon_single.display()))?;
            let st = SafeTensors::deserialize(&map)
                .map_err(|e| anyhow!("invalid safetensors header in {}: {e}", canon_single.display()))?;
            for name in st.names() {
                index.insert(name.to_string(), 0);
            }
            shards.push(map);
        } else {
            bail!(
                "no model.safetensors.index.json or model.safetensors found in {}",
                dir.display()
            );
        }
        Ok(Self { shards, index })
    }

    pub fn contains(&self, name: &str) -> bool {
        self.index.contains_key(name)
    }

    /// Read a tensor (`BF16`, `F16`, or `F32`) as `Vec<f32>` after validating its exact shape.
    pub fn read_f32(&self, name: &str, expected_shape: &[usize]) -> Result<Vec<f32>> {
        let &si = self
            .index
            .get(name)
            .ok_or_else(|| anyhow!("missing tensor {name:?} in safetensors pack"))?;
        let st = SafeTensors::deserialize(&self.shards[si])
            .map_err(|e| anyhow!("parse shard {si} for {name:?}: {e}"))?;
        let view = st
            .tensor(name)
            .map_err(|e| anyhow!("tensor {name:?} missing from indexed shard {si}: {e}"))?;
        if view.shape() != expected_shape {
            bail!(
                "tensor {name:?}: shape {:?} != expected {expected_shape:?}",
                view.shape()
            );
        }
        let raw = view.data();
        match view.dtype() {
            Dtype::F32 => Ok(raw
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect()),
            Dtype::BF16 => Ok(raw
                .chunks_exact(2)
                .map(|c| bf16::from_le_bytes([c[0], c[1]]).to_f32())
                .collect()),
            Dtype::F16 => Ok(raw
                .chunks_exact(2)
                .map(|c| f16::from_le_bytes([c[0], c[1]]).to_f32())
                .collect()),
            other => bail!("tensor {name:?}: unsupported float dtype {other:?}"),
        }
    }

    /// Read a `U8` tensor as an owned byte vector after validating its exact shape.
    pub fn read_u8(&self, name: &str, expected_shape: &[usize]) -> Result<Vec<u8>> {
        let &si = self
            .index
            .get(name)
            .ok_or_else(|| anyhow!("missing tensor {name:?} in safetensors pack"))?;
        let st = SafeTensors::deserialize(&self.shards[si])
            .map_err(|e| anyhow!("parse shard {si} for {name:?}: {e}"))?;
        let view = st
            .tensor(name)
            .map_err(|e| anyhow!("tensor {name:?} missing from indexed shard {si}: {e}"))?;
        if view.shape() != expected_shape {
            bail!(
                "tensor {name:?}: shape {:?} != expected {expected_shape:?}",
                view.shape()
            );
        }
        if view.dtype() != Dtype::U8 {
            bail!("tensor {name:?}: expected U8 dtype, got {:?}", view.dtype());
        }
        Ok(view.data().to_vec())
    }
}

fn upload_f32<D: Device + 'static>(
    tape: &mut Tape<D>,
    name: &str,
    shape: &[usize],
    vals: &[f32],
) -> Result<Tensor> {
    tape.leaf_f32(name, shape, vals, Life::Persistent, false)
        .map_err(|e| anyhow!("upload {name}: {e}"))
}

/// Load a HuggingFace GPT-OSS MXFP4 safetensors model into a `GptOssBody` on `tape`.
///
/// - `layer_map`: maps each destination layer index `0..layer_map.len()` to its source layer
///   index in the HF checkpoint (pass `&(0..src_cfg.n_layers).collect::<Vec<_>>()` for full
///   loading, or `&DEPTH_FOLD_12L_KEEP` for 24L -> 12L depth-fold surgery).
/// - `target_inter`: optional widened MoE intermediate width (`>= src_cfg.moe_inter()`, multiple
///   of 32). When larger than the source width, extra SwiGLU channels and biases are zero-init
///   so step-0 outputs match the unwidened layer bit-for-bit.
#[allow(clippy::too_many_arguments)]
pub fn load_hf_gpt_oss<D: Device + 'static>(
    dir: &Path,
    src_cfg: &GptOssConfig,
    layer_map: &[usize],
    target_inter: Option<usize>,
    with_embed: bool,
    with_head: bool,
    tape: &mut Tape<D>,
) -> Result<GptOssBody> {
    if layer_map.is_empty() {
        bail!("load_hf_gpt_oss: layer_map must be non-empty");
    }
    let src_inter = src_cfg.moe_inter();
    let dst_inter = target_inter.unwrap_or(src_inter);
    if dst_inter < src_inter || !dst_inter.is_multiple_of(MXFP4_BLOCK_ELEMS) || !src_inter.is_multiple_of(MXFP4_BLOCK_ELEMS) {
        bail!(
            "load_hf_gpt_oss: invalid intermediate width src={src_inter}, dst={dst_inter} (must satisfy dst >= src and % 32 == 0)"
        );
    }
    if !src_cfg.hidden.is_multiple_of(MXFP4_BLOCK_ELEMS) {
        bail!("load_hf_gpt_oss: hidden ({}) must be a multiple of 32", src_cfg.hidden);
    }
    for (dst_il, &src_il) in layer_map.iter().enumerate() {
        if src_il >= src_cfg.n_layers {
            bail!(
                "load_hf_gpt_oss: layer_map[{dst_il}] = {src_il} out of bounds for {} layers",
                src_cfg.n_layers
            );
        }
    }

    let pack = HfSafetensorsPack::open(dir)?;
    let (h, nh, nkv, hd, ne) = (
        src_cfg.hidden,
        src_cfg.n_heads,
        src_cfg.n_kv_heads,
        src_cfg.head_dim,
        src_cfg.n_experts,
    );
    let bpr_h = h / MXFP4_BLOCK_ELEMS;
    let bpr_i = src_inter / MXFP4_BLOCK_ELEMS;

    let mut dst_cfg = src_cfg.clone();
    dst_cfg.n_layers = layer_map.len();
    dst_cfg.moe_intermediate_size = dst_inter;

    let embed = if with_embed {
        let v = pack.read_f32("model.embed_tokens.weight", &[dst_cfg.vocab, h])?;
        Some(upload_f32(tape, "token_embd.weight", &[dst_cfg.vocab, h], &v)?)
    } else {
        None
    };

    let mut layers = HashMap::with_capacity(layer_map.len());
    for (dst_il, &src_il) in layer_map.iter().enumerate() {
        let hf = |suffix: &str| format!("model.layers.{src_il}.{suffix}");
        let dst = |suffix: &str| format!("blk.{dst_il}.{suffix}");

        let attn_norm_v = pack.read_f32(&hf("input_layernorm.weight"), &[h])?;
        let post_norm_v = pack.read_f32(&hf("post_attention_layernorm.weight"), &[h])?;
        let wq_v = pack.read_f32(&hf("self_attn.q_proj.weight"), &[nh * hd, h])?;
        let wk_v = pack.read_f32(&hf("self_attn.k_proj.weight"), &[nkv * hd, h])?;
        let wv_v = pack.read_f32(&hf("self_attn.v_proj.weight"), &[nkv * hd, h])?;
        let wo_v = pack.read_f32(&hf("self_attn.o_proj.weight"), &[h, nh * hd])?;
        let bq_v = pack.read_f32(&hf("self_attn.q_proj.bias"), &[nh * hd])?;
        let bk_v = pack.read_f32(&hf("self_attn.k_proj.bias"), &[nkv * hd])?;
        let bv_v = pack.read_f32(&hf("self_attn.v_proj.bias"), &[nkv * hd])?;
        let bo_v = pack.read_f32(&hf("self_attn.o_proj.bias"), &[h])?;
        let sinks_v = pack.read_f32(&hf("self_attn.sinks"), &[nh])?;
        let router_v = pack.read_f32(&hf("mlp.router.weight"), &[ne, h])?;
        let router_b_v = pack.read_f32(&hf("mlp.router.bias"), &[ne])?;

        // Experts: lossless HF MXFP4 -> block-32 MXFP4 + gate/up deinterleave
        let gu_blocks = pack.read_u8(&hf("mlp.experts.gate_up_proj_blocks"), &[ne, 2 * src_inter, bpr_h, 16])?;
        let gu_scales = pack.read_u8(&hf("mlp.experts.gate_up_proj_scales"), &[ne, 2 * src_inter, bpr_h])?;
        let (mut exp_gate_raw, mut exp_up_raw) =
            deinterleave_gate_up_mxfp4(&gu_blocks, &gu_scales, ne, src_inter, h)?;

        let gu_bias = pack.read_f32(&hf("mlp.experts.gate_up_proj_bias"), &[ne, 2 * src_inter])?;
        let (mut exp_b_gate_v, mut exp_b_up_v) = deinterleave_gate_up_bias(&gu_bias, ne, src_inter)?;

        let dn_blocks = pack.read_u8(&hf("mlp.experts.down_proj_blocks"), &[ne, h, bpr_i, 16])?;
        let dn_scales = pack.read_u8(&hf("mlp.experts.down_proj_scales"), &[ne, h, bpr_i])?;
        let mut exp_down_raw = repack_hf_mxfp4_to_block32(&dn_blocks, &dn_scales, ne, h, src_inter)?;
        let exp_b_down_v = pack.read_f32(&hf("mlp.experts.down_proj_bias"), &[ne, h])?;

        if dst_inter > src_inter {
            exp_gate_raw =
                super::depth_fold::widen_gate_or_up_mxfp4_zero(&exp_gate_raw, ne, src_inter, dst_inter, h)?;
            exp_up_raw =
                super::depth_fold::widen_gate_or_up_mxfp4_zero(&exp_up_raw, ne, src_inter, dst_inter, h)?;
            exp_down_raw =
                super::depth_fold::widen_down_mxfp4_zero(&exp_down_raw, ne, h, src_inter, dst_inter)?;
            exp_b_gate_v = super::depth_fold::widen_bias_zero(&exp_b_gate_v, ne, src_inter, dst_inter)?;
            exp_b_up_v = super::depth_fold::widen_bias_zero(&exp_b_up_v, ne, src_inter, dst_inter)?;
        }

        let layer = GptOssLayer {
            il: dst_il,
            swa: src_cfg.is_swa(src_il),
            attn_norm: upload_f32(tape, &dst("attn_norm.weight"), &[h], &attn_norm_v)?,
            post_norm: upload_f32(tape, &dst("post_attention_norm.weight"), &[h], &post_norm_v)?,
            wq: upload_f32(tape, &dst("attn_q.weight"), &[nh * hd, h], &wq_v)?,
            wk: upload_f32(tape, &dst("attn_k.weight"), &[nkv * hd, h], &wk_v)?,
            wv: upload_f32(tape, &dst("attn_v.weight"), &[nkv * hd, h], &wv_v)?,
            wo: upload_f32(tape, &dst("attn_output.weight"), &[h, nh * hd], &wo_v)?,
            bq: upload_f32(tape, &dst("attn_q.bias"), &[nh * hd], &bq_v)?,
            bk: upload_f32(tape, &dst("attn_k.bias"), &[nkv * hd], &bk_v)?,
            bv: upload_f32(tape, &dst("attn_v.bias"), &[nkv * hd], &bv_v)?,
            bo: upload_f32(tape, &dst("attn_output.bias"), &[h], &bo_v)?,
            sinks: upload_f32(tape, &dst("attn_sinks.weight"), &[nh], &sinks_v)?,
            router: upload_f32(tape, &dst("ffn_gate_inp.weight"), &[ne, h], &router_v)?,
            router_b: upload_f32(tape, &dst("ffn_gate_inp.bias"), &[ne], &router_b_v)?,
            exp_gate: tape
                .leaf_bytes(&dst("ffn_gate_exps.weight"), &exp_gate_raw, Life::Persistent)
                .map_err(|e| anyhow!("upload {} exp_gate: {e}", dst_il))?,
            exp_up: tape
                .leaf_bytes(&dst("ffn_up_exps.weight"), &exp_up_raw, Life::Persistent)
                .map_err(|e| anyhow!("upload {} exp_up: {e}", dst_il))?,
            exp_down: tape
                .leaf_bytes(&dst("ffn_down_exps.weight"), &exp_down_raw, Life::Persistent)
                .map_err(|e| anyhow!("upload {} exp_down: {e}", dst_il))?,
            exp_b_gate: upload_f32(tape, &dst("ffn_gate_exps.bias"), &[ne, dst_inter], &exp_b_gate_v)?,
            exp_b_up: upload_f32(tape, &dst("ffn_up_exps.bias"), &[ne, dst_inter], &exp_b_up_v)?,
            exp_b_down: upload_f32(tape, &dst("ffn_down_exps.bias"), &[ne, h], &exp_b_down_v)?,
        };
        layers.insert(dst_il, layer);
    }

    let (out_norm, lm_head) = if with_head {
        let on_v = pack.read_f32("model.norm.weight", &[h])?;
        let hd_v = pack.read_f32("lm_head.weight", &[dst_cfg.vocab, h])?;
        (
            Some(upload_f32(tape, "output_norm.weight", &[h], &on_v)?),
            Some(upload_f32(tape, "output.weight", &[dst_cfg.vocab, h], &hd_v)?),
        )
    } else {
        (None, None)
    };

    Ok(GptOssBody {
        cfg: dst_cfg,
        lo: 0,
        hi: layer_map.len(),
        embed,
        layers,
        out_norm,
        lm_head,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::DType;
    use crate::cpu::CpuDevice;
    use crate::inkling2::dequant::{mxfp4, E2M1};
    use safetensors::tensor::TensorView;

    /// Reference HF MXFP4 dequantizer (contiguous low=2i, high=2i+1, scale = 2^(e - 127) with subnormals).
    fn hf_mxfp4_ref(blocks: &[u8], scales: &[u8]) -> Vec<f32> {
        let mut out = Vec::with_capacity(scales.len() * 32);
        for (&s, blk) in scales.iter().zip(blocks.chunks_exact(16)) {
            // Exact IEEE-754 E8M0 scale = 2 * e8m0_half(s) = 2^(s - 127) (handles s=0 subnormal)
            let scale = if s == 0 {
                f32::from_bits(0x0040_0000u32) // 2^-127
            } else {
                f32::from_bits((s as u32) << 23)
            };
            for &b in blk {
                out.push(E2M1[(b & 0x0f) as usize] * scale);
                out.push(E2M1[(b >> 4) as usize] * scale);
            }
        }
        out
    }

    #[test]
    fn repack_hf_mxfp4_matches_hf_reference_bit_exact() {
        // Test across subnormal (0, 1) and normal (2, 121, 127, 134, 200) E8M0 exponents
        // and every 4-bit E2M1 code (0..16) in both low and high nibbles.
        let scales = vec![0u8, 1, 2, 121, 127, 134, 200, 125];
        let mut blocks = Vec::with_capacity(scales.len() * 16);
        for (bi, _) in scales.iter().enumerate() {
            for j in 0..16u8 {
                let lo = (j.wrapping_add(bi as u8)) & 0x0f;
                let hi = (15u8.wrapping_sub(j).wrapping_add((bi * 3) as u8)) & 0x0f;
                blocks.push(lo | (hi << 4));
            }
        }
        let repacked = repack_hf_mxfp4_to_block32(&blocks, &scales, 2, 2, 64).unwrap();
        assert_eq!(repacked.len(), scales.len() * MXFP4_BLOCK_BYTES);
        let got = mxfp4(&repacked, scales.len() * 32).unwrap();
        let want = hf_mxfp4_ref(&blocks, &scales);
        assert_eq!(got.len(), want.len());
        let max_diff = got
            .iter()
            .zip(&want)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert_eq!(max_diff, 0.0, "repack_hf_mxfp4 must be bit-exact (got max_diff={max_diff})");
    }

    #[test]
    fn deinterleave_gate_up_mxfp4_and_bias_exact() {
        // E=2, inter=3, hidden=32 -> 2*inter=6 rows per expert, 1 block per row
        let (experts, inter, hidden) = (2usize, 3usize, 32usize);
        let mut blocks = Vec::new();
        let mut scales = Vec::new();
        let mut bias = Vec::new();
        for e in 0..experts {
            for row in 0..(2 * inter) {
                // Distinct scale and nibble pattern per (e, row)
                let sc = 120u8 + (e * 10 + row) as u8;
                scales.push(sc);
                let mut blk = [0u8; 16];
                for i in 0..16 {
                    let lo = ((row + i) & 0x07) as u8;
                    let hi = ((e + row + 1 + i) & 0x07) as u8 | 0x08;
                    blk[i] = lo | (hi << 4);
                }
                blocks.extend_from_slice(&blk);
                bias.push((e * 100 + row) as f32 * 0.25);
            }
        }
        let (g_raw, u_raw) = deinterleave_gate_up_mxfp4(&blocks, &scales, experts, inter, hidden).unwrap();
        let (gb, ub) = deinterleave_gate_up_bias(&bias, experts, inter).unwrap();
        let g_f32 = mxfp4(&g_raw, experts * inter * hidden).unwrap();
        let u_f32 = mxfp4(&u_raw, experts * inter * hidden).unwrap();
        let full_ref = hf_mxfp4_ref(&blocks, &scales);

        for e in 0..experts {
            for r in 0..inter {
                let g_dst = (e * inter + r) * hidden;
                let g_src = (e * 2 * inter + 2 * r) * hidden;
                let u_src = (e * 2 * inter + 2 * r + 1) * hidden;
                assert_eq!(&g_f32[g_dst..g_dst + hidden], &full_ref[g_src..g_src + hidden]);
                assert_eq!(&u_f32[g_dst..g_dst + hidden], &full_ref[u_src..u_src + hidden]);
                assert_eq!(gb[e * inter + r], bias[e * 2 * inter + 2 * r]);
                assert_eq!(ub[e * inter + r], bias[e * 2 * inter + 2 * r + 1]);
            }
        }
    }

    fn f32_to_bf16_bytes(xs: &[f32]) -> Vec<u8> {
        let mut out = Vec::with_capacity(xs.len() * 2);
        for &v in xs {
            out.extend_from_slice(&bf16::from_f32(v).to_le_bytes());
        }
        out
    }

    #[test]
    fn load_hf_gpt_oss_multi_shard_and_forward_finite() {
        let dir = tempfile::tempdir().unwrap();
        let cfg = GptOssConfig {
            n_layers: 2,
            ..GptOssConfig::tiny()
        };
        let (h, inter, nh, nkv, hd, ne, vocab) = (
            cfg.hidden,
            cfg.moe_inter(),
            cfg.n_heads,
            cfg.n_kv_heads,
            cfg.head_dim,
            cfg.n_experts,
            cfg.vocab,
        );
        let bpr_h = h / 32;
        let bpr_i = inter / 32;

        // Write config.json
        let cfg_json = serde_json::json!({
            "hidden_size": h,
            "intermediate_size": inter,
            "num_hidden_layers": cfg.n_layers,
            "num_attention_heads": nh,
            "num_key_value_heads": nkv,
            "head_dim": hd,
            "num_local_experts": ne,
            "num_experts_per_tok": cfg.top_k,
            "experts_per_token": cfg.top_k,
            "vocab_size": vocab,
            "sliding_window": cfg.swa_window,
            "rms_norm_eps": cfg.rms_eps,
            "rope_theta": cfg.rope_base,
            "swiglu_limit": cfg.gate_max,
            "rope_scaling": {
                "factor": cfg.yarn_factor,
                "original_max_position_embeddings": cfg.yarn_orig_ctx,
                "beta_fast": cfg.yarn_beta_fast,
                "beta_slow": cfg.yarn_beta_slow
            }
        });
        fs::write(dir.path().join("config.json"), serde_json::to_string_pretty(&cfg_json).unwrap()).unwrap();

        // Build 2 shards: shard 0 holds layers 0..1, shard 1 holds layer 1 + embed/norm/lm_head
        let mut shard0_data: Vec<(String, Dtype, Vec<usize>, Vec<u8>)> = Vec::new();
        let mut shard1_data: Vec<(String, Dtype, Vec<usize>, Vec<u8>)> = Vec::new();
        let mut weight_map: BTreeMap<String, String> = BTreeMap::new();

        let mk_bf16 = |n: usize, seed: f32| -> Vec<u8> {
            let v: Vec<f32> = (0..n).map(|i| (((i as f32) * 0.13 + seed).sin()) * 0.1).collect();
            f32_to_bf16_bytes(&v)
        };
        let mk_ones = |n: usize| -> Vec<u8> { f32_to_bf16_bytes(&vec![1.0f32; n]) };

        for il in 0..cfg.n_layers {
            let shard_name = if il == 0 { "model-00000-of-00001.safetensors" } else { "model-00001-of-00001.safetensors" };
            let target = if il == 0 { &mut shard0_data } else { &mut shard1_data };
            let mut push = |name: String, dt: Dtype, shp: Vec<usize>, bytes: Vec<u8>| {
                weight_map.insert(name.clone(), shard_name.to_string());
                target.push((name, dt, shp, bytes));
            };
            let s = (il + 1) as f32;
            push(format!("model.layers.{il}.input_layernorm.weight"), Dtype::BF16, vec![h], mk_ones(h));
            push(format!("model.layers.{il}.post_attention_layernorm.weight"), Dtype::BF16, vec![h], mk_ones(h));
            push(format!("model.layers.{il}.self_attn.q_proj.weight"), Dtype::BF16, vec![nh * hd, h], mk_bf16(nh * hd * h, s));
            push(format!("model.layers.{il}.self_attn.k_proj.weight"), Dtype::BF16, vec![nkv * hd, h], mk_bf16(nkv * hd * h, s + 1.0));
            push(format!("model.layers.{il}.self_attn.v_proj.weight"), Dtype::BF16, vec![nkv * hd, h], mk_bf16(nkv * hd * h, s + 2.0));
            push(format!("model.layers.{il}.self_attn.o_proj.weight"), Dtype::BF16, vec![h, nh * hd], mk_bf16(h * nh * hd, s + 3.0));
            push(format!("model.layers.{il}.self_attn.q_proj.bias"), Dtype::BF16, vec![nh * hd], mk_bf16(nh * hd, s));
            push(format!("model.layers.{il}.self_attn.k_proj.bias"), Dtype::BF16, vec![nkv * hd], mk_bf16(nkv * hd, s));
            push(format!("model.layers.{il}.self_attn.v_proj.bias"), Dtype::BF16, vec![nkv * hd], mk_bf16(nkv * hd, s));
            push(format!("model.layers.{il}.self_attn.o_proj.bias"), Dtype::BF16, vec![h], mk_bf16(h, s));
            push(format!("model.layers.{il}.self_attn.sinks"), Dtype::BF16, vec![nh], mk_bf16(nh, s));
            push(format!("model.layers.{il}.mlp.router.weight"), Dtype::BF16, vec![ne, h], mk_bf16(ne * h, s));
            push(format!("model.layers.{il}.mlp.router.bias"), Dtype::BF16, vec![ne], mk_bf16(ne, s));
            push(format!("model.layers.{il}.mlp.experts.gate_up_proj_blocks"), Dtype::U8, vec![ne, 2 * inter, bpr_h, 16], vec![0x21u8; ne * 2 * inter * bpr_h * 16]);
            push(format!("model.layers.{il}.mlp.experts.gate_up_proj_scales"), Dtype::U8, vec![ne, 2 * inter, bpr_h], vec![122u8; ne * 2 * inter * bpr_h]);
            push(format!("model.layers.{il}.mlp.experts.gate_up_proj_bias"), Dtype::BF16, vec![ne, 2 * inter], mk_bf16(ne * 2 * inter, s));
            push(format!("model.layers.{il}.mlp.experts.down_proj_blocks"), Dtype::U8, vec![ne, h, bpr_i, 16], vec![0x13u8; ne * h * bpr_i * 16]);
            push(format!("model.layers.{il}.mlp.experts.down_proj_scales"), Dtype::U8, vec![ne, h, bpr_i], vec![122u8; ne * h * bpr_i]);
            push(format!("model.layers.{il}.mlp.experts.down_proj_bias"), Dtype::BF16, vec![ne, h], mk_bf16(ne * h, s));
        }
        for (name, shp, bytes) in [
            ("model.embed_tokens.weight", vec![vocab, h], mk_bf16(vocab * h, 7.0)),
            ("model.norm.weight", vec![h], mk_ones(h)),
            ("lm_head.weight", vec![vocab, h], mk_bf16(vocab * h, 9.0)),
        ] {
            weight_map.insert(name.to_string(), "model-00001-of-00001.safetensors".to_string());
            shard1_data.push((name.to_string(), Dtype::BF16, shp, bytes));
        }

        for (fname, items) in [
            ("model-00000-of-00001.safetensors", &shard0_data),
            ("model-00001-of-00001.safetensors", &shard1_data),
        ] {
            let views: Vec<(String, TensorView<'_>)> = items
                .iter()
                .map(|(n, dt, shp, b)| (n.clone(), TensorView::new(*dt, shp.clone(), b).unwrap()))
                .collect();
            let raw = safetensors::serialize(views, None).unwrap();
            fs::write(dir.path().join(fname), raw).unwrap();
        }
        fs::write(
            dir.path().join("model.safetensors.index.json"),
            serde_json::to_string_pretty(&serde_json::json!({"weight_map": weight_map})).unwrap(),
        )
        .unwrap();

        let parsed = config_from_hf_dir(dir.path()).unwrap();
        assert_eq!((parsed.n_layers, parsed.hidden, parsed.moe_inter()), (2, h, inter));

        let mut tape = Tape::new(CpuDevice::<f32>::new());
        let body = load_hf_gpt_oss(dir.path(), &parsed, &[0, 1], Some(64), true, true, &mut tape).unwrap();
        assert_eq!(body.cfg.moe_inter(), 64);
        assert!(body.layers[&0].swa);
        assert!(!body.layers[&1].swa);

        let ids = vec![1u32, 5, 9, 13];
        let pre = body.forward_prelude(&mut tape, &ids, 1).unwrap();
        let pre_f64: Vec<f64> = pre.iter().map(|&x| x as f64).collect();
        let p_t = tape.input("pre", &[ids.len(), h], DType::F32, &pre_f64).unwrap();
        let fins = body.forward_from_prelude(&mut tape, &p_t, 1, 1, 1, None, false, true).unwrap();
        let lp = body.turn_logprobs(&mut tape, &fins[0].1, 2, &ids[2..], 4).unwrap();
        let vals = tape.read(&lp).unwrap();
        assert!(vals.iter().all(|v| v.is_finite() && *v < 0.0));
    }

    #[test]
    fn config_validation_and_shard_symlink_escape_refused() {
        let dir = tempfile::tempdir().unwrap();
        let base = |hd: usize, ne: usize, topk: usize, nh: usize, nkv: usize, vocab: usize| {
            serde_json::json!({
                "hidden_size": 32, "intermediate_size": 32, "num_hidden_layers": 2,
                "num_attention_heads": nh, "num_key_value_heads": nkv, "head_dim": hd,
                "num_local_experts": ne, "num_experts_per_tok": topk, "vocab_size": vocab,
            })
        };
        for bad in [
            base(0, 4, 2, 4, 2, 64),  // head_dim == 0
            base(8, 0, 1, 4, 2, 64),  // num_local_experts == 0
            base(8, 4, 0, 4, 2, 64),  // top_k == 0
            base(8, 4, 5, 4, 2, 64),  // top_k > num_local_experts
            base(8, 4, 2, 5, 2, 64),  // nh % nkv != 0
            base(8, 4, 2, 4, 2, 0),   // vocab == 0
        ] {
            fs::write(dir.path().join("config.json"), serde_json::to_string(&bad).unwrap()).unwrap();
            assert!(config_from_hf_dir(dir.path()).is_err());
        }

        // Long-context config fields parse cleanly and invalid log_scaling fails closed
        let mut lc_ok = base(8, 4, 2, 4, 2, 64);
        lc_ok["sliding_window"] = serde_json::json!(8192);
        lc_ok["nope_full_layers"] = serde_json::json!(true);
        lc_ok["log_scaling_n_floor"] = serde_json::json!(8192);
        lc_ok["log_scaling_alpha"] = serde_json::json!(0.20);
        fs::write(dir.path().join("config.json"), serde_json::to_string(&lc_ok).unwrap()).unwrap();
        let parsed = config_from_hf_dir(dir.path()).unwrap();
        assert_eq!(parsed.swa_window, 8192);
        assert!(parsed.nope_full_layers);
        assert_eq!(parsed.log_scaling_n_floor, 8192);
        assert!((parsed.log_scaling_alpha - 0.20).abs() < 1e-12);

        for (sw, nf, alpha) in [(0usize, 8192usize, 0.0f64), (4096, 0, 0.2), (4096, 4096, -0.1)] {
            let mut lc_bad = base(8, 4, 2, 4, 2, 64);
            lc_bad["sliding_window"] = serde_json::json!(sw);
            lc_bad["log_scaling_n_floor"] = serde_json::json!(nf);
            lc_bad["log_scaling_alpha"] = serde_json::json!(alpha);
            fs::write(dir.path().join("config.json"), serde_json::to_string(&lc_bad).unwrap()).unwrap();
            assert!(config_from_hf_dir(dir.path()).is_err());
        }

        // Symlink shard escaping model dir must be refused
        #[cfg(unix)]
        {
            let outside = tempfile::tempdir().unwrap();
            let raw = safetensors::serialize(Vec::<(String, TensorView<'_>)>::new(), None).unwrap();
            let ext_file = outside.path().join("ext.safetensors");
            fs::write(&ext_file, raw).unwrap();
            let link_path = dir.path().join("escape.safetensors");
            std::os::unix::fs::symlink(&ext_file, &link_path).unwrap();
            fs::write(
                dir.path().join("model.safetensors.index.json"),
                serde_json::json!({"weight_map": {"t": "escape.safetensors"}}).to_string(),
            )
            .unwrap();
            assert!(HfSafetensorsPack::open(dir.path()).is_err());
        }
    }
}
