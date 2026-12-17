// SPDX-License-Identifier: Apache-2.0
//! Clean-room pure-Rust Gemma-4 text-tower engine (`Gemma4Infer` for zero-grad serving and
//! `Gemma4Body` + `Gemma4Lora` for `T = 1` KV-shared `choice_lm` training) over any `core::Device`
//! (CPU, Apple Metal, Vulkan).
//!
//! Key architectural properties matching the Apache-2.0 Gemma-4 specification:
//! - Hybrid sliding/full attention with per-layer head dims (`256` sliding / `512` full), MQA/GQA,
//!   attention scaling `1.0`, plain `norm(x) * weight` RMSNorm (`v_norm` unscaled), and proportional
//!   RoPE (`partial_rotary_factor = 0.25`) on full layers via `Op::RopeTable`.
//! - Per-Layer Embeddings (PLE): `embed_tokens.weight` and `embed_tokens_per_layer.weight` remain
//!   memory-mapped on host CPU (`MmapArchive`) so only the active `T` token rows are ever gathered
//!   and uploaded — keeping GPU VRAM compact (`~3.75 GB` F16 serving / `~7.5 GB` F32 training for E2B).
//! - KV-Shared `T = 1` Superpower (`num_kv_shared_layers = 20` on E2B): layers `0..first_kv_shared`
//!   compute full-sequence hidden states and cache the final sliding & full `(K, V)` tensors;
//!   for single-pass `choice_lm` (`last_only = true`), layers `first_kv_shared..L` slice to the
//!   final token (`T = 1`) and run double-wide GeGLU + PLE + `lora_choice` on a single position!

use std::collections::{BTreeMap, BTreeSet};
use std::f32::consts::PI;
use std::fs::{self, File, OpenOptions};
use std::io::{BufWriter, Write};
use std::path::{Component, Path, PathBuf};
use std::rc::Rc;
use std::sync::atomic::{AtomicU64, Ordering};

use anyhow::{bail, Context, Result};
use half::{bf16, f16};
use safetensors::Dtype as StDtype;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::core::{Device, Life, MaskKind, Op, Tape, Tensor};
use crate::lora::linear::LoraLinear;
use crate::nano::infer::bundle::{
    BundleConfig, Gemma4AudioConfig, Gemma4TextConfig, Gemma4VisionConfig, MmapArchive, NanoBundle,
};
use crate::nano::infer::{InferCtx, InferScope};
use crate::nano::lora::LoraScope;

/// Exact constants for `gelu_pytorch_tanh(x) = x * sigmoid(C1 * x + C3 * x^3)`.
/// Identity: `0.5 * (1 + tanh(u)) == sigmoid(2 * u)` where `u = sqrt(2/pi) * (x + 0.044715 * x^3)`.
const GELU_TANH_C1: f64 = 1.595_769_121_605_730_8; // 2 * sqrt(2 / pi)
const GELU_TANH_C3: f64 = 0.071_354_816_272_600_25; // 0.044715 * 2 * sqrt(2 / pi)

const GEMMA4_PREFIX: &str = "model.language_model.";
const GEMMA4_LORA_MODS: [&str; 7] = ["q", "k", "v", "o", "gate", "up", "down"];
/// Number of lower KV-producing layers directly below `first_kv_shared_layer_idx()` unfrozen
/// for `q, k, v, o` LoRA adaptation under `LoraScope::FullKv` (layers `7..15` on 35L Gemma-4-E2B).
pub const GEMMA4_FULL_KV_LOWER_LAYERS: usize = 8;

/// Build `[max_seq, head_dim]` packed RoPE table (`[cos(0..D/2), sin(0..D/2)]`) matching
/// `Op::RopeTable` and Gemma-4 `default` (`partial = 1.0`) / `proportional` (`partial = 0.25`).
pub fn build_rope_cs(
    max_seq: usize,
    head_dim: usize,
    theta: f64,
    partial_rotary_factor: f64,
) -> Vec<f32> {
    let half = head_dim / 2;
    let rope_angles = ((partial_rotary_factor * (head_dim as f64) / 2.0).floor() as usize).min(half);
    let mut inv_freq = vec![0.0f64; half];
    for j in 0..rope_angles {
        let exp = (2 * j) as f64 / (head_dim as f64);
        inv_freq[j] = 1.0 / theta.powf(exp);
    }
    let mut cs = Vec::with_capacity(max_seq * head_dim);
    for p in 0..max_seq {
        let pf = p as f64;
        for &f in &inv_freq {
            cs.push((pf * f).cos() as f32);
        }
        for &f in &inv_freq {
            cs.push((pf * f).sin() as f32);
        }
    }
    cs
}

/// Embedding scale matching HF `Gemma4TextScaledWordEmbedding`: BF16-rounded `sqrt(hidden_size)`
/// when weights are stored in `bfloat16` (`sqrt(1536) -> 39.25`), else exact F32 `sqrt(hidden_size)`.
pub fn gemma4_embed_scale(hidden_size: usize, dtype_name: &str) -> f32 {
    let exact = (hidden_size as f32).sqrt();
    if dtype_name.eq_ignore_ascii_case("bfloat16") || dtype_name.eq_ignore_ascii_case("bf16") {
        bf16::from_f32(exact).to_f32()
    } else {
        exact
    }
}

/// Starting layer index for trainable LoRA on Gemma-4 under `scope`:
/// - `UpperAttn` / `UpperMlp`: `first_kv_shared_layer_idx()` (all lower layers frozen no-grad).
/// - `FullKv`: `first_kv_shared_layer_idx().saturating_sub(GEMMA4_FULL_KV_LOWER_LAYERS)` (unfreezes
///   up to 8 lower KV-producing layers for `q, k, v, o` LoRA alongside upper KV-shared layers).
pub fn gemma4_kv_lora_start(cfg: &Gemma4TextConfig, scope: LoraScope) -> usize {
    let first_shared = cfg.first_kv_shared_layer_idx();
    match scope {
        LoraScope::FullKv => first_shared.saturating_sub(GEMMA4_FULL_KV_LOWER_LAYERS),
        _ => first_shared,
    }
}

/// Target `(layer_idx, module)` list for Gemma-4 LoRA adaptation.
pub fn gemma4_lora_targets(cfg: &Gemma4TextConfig, scope: LoraScope) -> Result<Vec<(usize, &'static str)>> {
    let start = cfg.first_kv_shared_layer_idx();
    let end = cfg.num_hidden_layers;
    if start >= end {
        bail!(
            "Gemma-4 T=1 KV-shared LoRA requires num_kv_shared_layers >= 1 (got 0 for {} layers)",
            cfg.num_hidden_layers
        );
    }
    let mut out = Vec::new();
    match scope {
        LoraScope::UpperAttn => {
            for i in start..end {
                out.push((i, "q"));
                out.push((i, "o"));
            }
        }
        LoraScope::UpperMlp => {
            for i in start..end {
                out.extend([(i, "q"), (i, "o"), (i, "gate"), (i, "up"), (i, "down")]);
            }
        }
        LoraScope::FullKv => {
            let kv_start = gemma4_kv_lora_start(cfg, scope);
            for i in kv_start..start {
                out.extend([(i, "q"), (i, "k"), (i, "v"), (i, "o")]);
            }
            for i in start..end {
                out.extend([(i, "q"), (i, "o"), (i, "gate"), (i, "up"), (i, "down")]);
            }
        }
        LoraScope::AllAttn | LoraScope::AllMlp => {
            bail!(
                "Gemma-4 LoRA supports --lora-scope upper-attn, upper-mlp, or full-kv (got {})",
                scope.as_str()
            );
        }
    }
    Ok(out)
}

/// `(in_dim, out_dim)` of Gemma-4 layer `i`'s LoRA target module `m`.
pub fn gemma4_lora_shape(cfg: &Gemma4TextConfig, layer_idx: usize, m: &str) -> Result<(usize, usize)> {
    let h = cfg.hidden_size;
    let hd = cfg.head_dim_for_layer(layer_idx);
    let q_out = cfg.num_attention_heads * hd;
    let kv_out = cfg.num_key_value_heads * hd;
    let f = cfg.mlp_dim_for_layer(layer_idx);
    Ok(match m {
        "q" => (h, q_out),
        "k" | "v" => {
            if cfg.is_kv_shared_layer(layer_idx) {
                bail!("Gemma-4 KV-shared layer {layer_idx} has no {m}_proj weight");
            }
            (h, kv_out)
        }
        "o" => (q_out, h),
        "gate" | "up" => (h, f),
        "down" => (f, h),
        other => bail!("unknown Gemma-4 LoRA module {other:?}"),
    })
}

pub fn gemma4_lora_names(cfg: &Gemma4TextConfig, scope: LoraScope) -> Result<Vec<String>> {
    let mut out = Vec::new();
    for (i, m) in gemma4_lora_targets(cfg, scope)? {
        out.push(format!("b{i}_{m}_A"));
        out.push(format!("b{i}_{m}_B"));
    }
    Ok(out)
}

/// Gather scaled token embeddings `[T, h]` and split PLE token-identity embeddings
/// (`lower [T * first_kv_shared, ple_d]` + `upper_last [n_upper, ple_d]`) directly from mmap'd
/// host safetensors — never uploading the 262K vocab or PLE tables to GPU VRAM.
fn gather_cpu_inputs(
    cfg: &Gemma4TextConfig,
    archive: &MmapArchive,
    ids: &[u32],
    dtype_name: &str,
    last_only_upper: bool,
) -> Result<(Vec<f32>, Vec<f32>, Vec<f32>)> {
    let t = ids.len();
    let h = cfg.hidden_size;
    let l = cfg.num_hidden_layers;
    let ple_d = cfg.hidden_size_per_layer_input;
    let first_shared = cfg.first_kv_shared_layer_idx();
    let n_upper = l - first_shared;

    let (cols_e, mut emb) = archive.gather_rows_f32(&format!("{GEMMA4_PREFIX}embed_tokens.weight"), ids)?;
    if cols_e != h {
        bail!("gemma4 embed_tokens cols {cols_e} != {h}");
    }
    let emb_scale = gemma4_embed_scale(h, dtype_name);
    for v in &mut emb {
        *v *= emb_scale;
    }

    if ple_d == 0 {
        return Ok((emb, Vec::new(), Vec::new()));
    }

    let ple_ids: Vec<u32> = if cfg.vocab_size_per_layer_input < cfg.vocab_size {
        ids.iter()
            .map(|&id| {
                if (id as usize) < cfg.vocab_size_per_layer_input {
                    id
                } else {
                    0
                }
            })
            .collect()
    } else {
        ids.to_vec()
    };
    let (cols_p, raw_ple) = archive.gather_rows_f32(&format!("{GEMMA4_PREFIX}embed_tokens_per_layer.weight"), &ple_ids)?;
    if cols_p != l * ple_d {
        bail!("gemma4 embed_tokens_per_layer cols {cols_p} != {}", l * ple_d);
    }
    let ple_scale = gemma4_embed_scale(ple_d, dtype_name);
    let lower_stride = first_shared * ple_d;
    let upper_stride = n_upper * ple_d;

    let mut tok_ple_lower = Vec::with_capacity(t * lower_stride);
    for row in 0..t {
        let base = row * l * ple_d;
        for &v in &raw_ple[base..base + lower_stride] {
            tok_ple_lower.push(v * ple_scale);
        }
    }

    let tok_ple_upper = if last_only_upper {
        let base = (t - 1) * l * ple_d + lower_stride;
        raw_ple[base..base + upper_stride]
            .iter()
            .map(|&v| v * ple_scale)
            .collect()
    } else {
        let mut up = Vec::with_capacity(t * upper_stride);
        for row in 0..t {
            let base = row * l * ple_d + lower_stride;
            for &v in &raw_ple[base..base + upper_stride] {
                up.push(v * ple_scale);
            }
        }
        up
    };

    Ok((emb, tok_ple_lower, tok_ple_upper))
}

fn layer_flush_every(seq: usize) -> usize {
    if seq >= 1024 {
        1
    } else if seq >= 512 {
        2
    } else {
        4
    }
}

// ===========================================================================
// Shared weight structure (used by BOTH Gemma4Infer and Gemma4Body!)
// ===========================================================================

#[derive(Clone)]
struct Gemma4LayerWeights {
    is_full: bool,
    is_kv_shared: bool,
    head_dim: usize,
    input_ln: Tensor,
    post_attn_ln: Tensor,
    pre_ffn_ln: Tensor,
    post_ffn_ln: Tensor,
    q_proj: Tensor,
    q_norm: Tensor,
    k_proj: Option<Tensor>,
    v_proj: Option<Tensor>,
    k_norm: Option<Tensor>,
    o_proj: Tensor,
    gate_proj: Tensor,
    up_proj: Tensor,
    down_proj: Tensor,
    ple_gate: Option<Tensor>,
    ple_proj: Option<Tensor>,
    post_ple_ln: Option<Tensor>,
    layer_scalar: f64,
}

fn load_layer_weights<F>(
    cfg: &Gemma4TextConfig,
    archive: &MmapArchive,
    layer_idx: usize,
    upload: &mut F,
) -> Result<Gemma4LayerWeights>
where
    F: FnMut(&str, &[usize], &[f32]) -> Result<Tensor>,
{
    let h = cfg.hidden_size;
    let is_full = cfg.is_full_layer(layer_idx);
    let is_kv_shared = cfg.is_kv_shared_layer(layer_idx);
    let hd = cfg.head_dim_for_layer(layer_idx);
    let q_out = cfg.num_attention_heads * hd;
    let kv_out = cfg.num_key_value_heads * hd;
    let ffn = cfg.mlp_dim_for_layer(layer_idx);
    let ple_d = cfg.hidden_size_per_layer_input;
    let pfx = format!("{GEMMA4_PREFIX}layers.{layer_idx}.");

    let mut load_t = |rel: &str, shape: &[usize]| -> Result<Tensor> {
        let key = format!("{pfx}{rel}");
        let (_, data) = archive.read_f32(&key, Some(shape))?;
        upload(&format!("g4.b{layer_idx}.{rel}"), shape, &data)
    };

    let input_ln = load_t("input_layernorm.weight", &[h])?;
    let post_attn_ln = load_t("post_attention_layernorm.weight", &[h])?;
    let pre_ffn_ln = load_t("pre_feedforward_layernorm.weight", &[h])?;
    let post_ffn_ln = load_t("post_feedforward_layernorm.weight", &[h])?;
    let q_proj = load_t("self_attn.q_proj.weight", &[q_out, h])?;
    let q_norm = load_t("self_attn.q_norm.weight", &[hd])?;
    let o_proj = load_t("self_attn.o_proj.weight", &[h, q_out])?;

    let (k_proj, v_proj, k_norm) = if !is_kv_shared {
        (
            Some(load_t("self_attn.k_proj.weight", &[kv_out, h])?),
            Some(load_t("self_attn.v_proj.weight", &[kv_out, h])?),
            Some(load_t("self_attn.k_norm.weight", &[hd])?),
        )
    } else {
        (None, None, None)
    };

    let gate_proj = load_t("mlp.gate_proj.weight", &[ffn, h])?;
    let up_proj = load_t("mlp.up_proj.weight", &[ffn, h])?;
    let down_proj = load_t("mlp.down_proj.weight", &[h, ffn])?;

    let (ple_gate, ple_proj, post_ple_ln) = if ple_d > 0 {
        (
            Some(load_t("per_layer_input_gate.weight", &[ple_d, h])?),
            Some(load_t("per_layer_projection.weight", &[h, ple_d])?),
            Some(load_t("post_per_layer_input_norm.weight", &[h])?),
        )
    } else {
        (None, None, None)
    };

    let (_, sc_v) = archive.read_f32(&format!("{pfx}layer_scalar"), Some(&[1]))?;
    let layer_scalar = sc_v[0] as f64;
    if !layer_scalar.is_finite() {
        bail!("gemma4 layers.{layer_idx}.layer_scalar is non-finite");
    }

    Ok(Gemma4LayerWeights {
        is_full,
        is_kv_shared,
        head_dim: hd,
        input_ln,
        post_attn_ln,
        pre_ffn_ln,
        post_ffn_ln,
        q_proj,
        q_norm,
        k_proj,
        v_proj,
        k_norm,
        o_proj,
        gate_proj,
        up_proj,
        down_proj,
        ple_gate,
        ple_proj,
        post_ple_ln,
        layer_scalar,
    })
}

fn load_split_ple_proj<F>(
    cfg: &Gemma4TextConfig,
    archive: &MmapArchive,
    upload: &mut F,
) -> Result<(Option<Tensor>, Option<Tensor>, Option<Tensor>)>
where
    F: FnMut(&str, &[usize], &[f32]) -> Result<Tensor>,
{
    let ple_d = cfg.hidden_size_per_layer_input;
    if ple_d == 0 {
        return Ok((None, None, None));
    }
    let h = cfg.hidden_size;
    let l = cfg.num_hidden_layers;
    let first_shared = cfg.first_kv_shared_layer_idx();
    let n_upper = l - first_shared;

    let (_, full_w) = archive.read_f32(
        &format!("{GEMMA4_PREFIX}per_layer_model_projection.weight"),
        Some(&[l * ple_d, h]),
    )?;
    let split_elems = first_shared * ple_d * h;
    let ple_lower = upload("g4.ple_proj_lower", &[first_shared * ple_d, h], &full_w[..split_elems])?;
    let ple_upper = if n_upper > 0 {
        Some(upload("g4.ple_proj_upper", &[n_upper * ple_d, h], &full_w[split_elems..])?)
    } else {
        None
    };
    let (_, norm_w) = archive.read_f32(
        &format!("{GEMMA4_PREFIX}per_layer_projection_norm.weight"),
        Some(&[ple_d]),
    )?;
    let ple_norm = upload("g4.ple_proj_norm", &[ple_d], &norm_w)?;
    Ok((Some(ple_lower), ple_upper, Some(ple_norm)))
}

// ===========================================================================
// Part 1: Zero-grad Gemma-4 Inference Engine (`Gemma4Infer<D>`)
// ===========================================================================

struct Gemma4InferLora {
    pairs: BTreeMap<(usize, &'static str), (Tensor, Tensor)>,
    scale: f64,
    active: bool,
}

fn load_gemma4_infer_lora<D: Device>(
    ctx: &mut InferCtx<D>,
    archive: &MmapArchive,
    cfg: &Gemma4TextConfig,
) -> Result<Option<Gemma4InferLora>> {
    let active = archive.read_flag("lora_choice_on")?;
    let mut pairs = BTreeMap::new();
    let mut detected_r: Option<usize> = None;
    for i in 0..cfg.num_hidden_layers {
        for &m in &GEMMA4_LORA_MODS {
            let ka = format!("lora_choice.b{i}_{m}_A");
            let kb = format!("lora_choice.b{i}_{m}_B");
            if !archive.contains(&ka) {
                continue;
            }
            let (fin, fout) = gemma4_lora_shape(cfg, i, m)?;
            let (sa, da) = archive.read_f32(&ka, None)?;
            if sa.len() != 2 || sa[1] != fin || sa[0] == 0 {
                bail!("{ka}: shape {sa:?} does not match [r, {fin}]");
            }
            let r = sa[0];
            if let Some(prev) = detected_r {
                if prev != r {
                    bail!("{ka}: rank {r} differs from earlier rank {prev}");
                }
            } else {
                detected_r = Some(r);
            }
            let (_, db) = archive.read_f32(&kb, Some(&[fout, r]))?;
            let ta = ctx.upload_persist(&format!("g4.{ka}"), &[r, fin], &da)?;
            let tb = ctx.upload_persist(&format!("g4.{kb}"), &[fout, r], &db)?;
            pairs.insert((i, m), (ta, tb));
        }
    }
    if pairs.is_empty() {
        return Ok(None);
    }
    let r = detected_r.expect("non-empty pairs") as f64;
    let alpha = if archive.contains("lora_choice_alpha") {
        let (sa, v) = archive.read_f32("lora_choice_alpha", None)?;
        if v.len() != 1 || !(sa.is_empty() || sa == [1]) || !v[0].is_finite() || v[0] <= 0.0 {
            bail!("lora_choice_alpha must be a finite positive scalar/[1], got shape {sa:?} val {v:?}");
        }
        v[0] as f64
    } else {
        r * 2.0
    };
    Ok(Some(Gemma4InferLora {
        pairs,
        scale: alpha / r,
        active,
    }))
}

// ===========================================================================
// Part 1b: Clean-Room Multimodal Codecs, Preprocessors & Vision/Audio Encoders
// ===========================================================================

pub const MAX_IMAGE_DIM: usize = 4096;
pub const MAX_IMAGE_PIXELS: usize = MAX_IMAGE_DIM * MAX_IMAGE_DIM;
pub const AUDIO_TARGET_SAMPLE_RATE: u32 = 16_000;

/// Inbound multimodal attachment on `/v1/decide` or `/v1/advise`.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Eq)]
pub struct MediaInput {
    #[serde(rename = "type", alias = "modality", alias = "kind")]
    pub media_type: String,
    #[serde(alias = "base64", alias = "url")]
    pub data: String,
    #[serde(default, alias = "mime", alias = "codec")]
    pub format: Option<String>,
    #[serde(default)]
    pub sha256: Option<String>,
    #[serde(default)]
    pub sample_rate: Option<u32>,
    #[serde(default)]
    pub width: Option<u32>,
    #[serde(default)]
    pub height: Option<u32>,
    #[serde(default)]
    pub num_soft_tokens: Option<usize>,
}

#[derive(Clone, Debug)]
pub struct DecodedImage {
    pub width: usize,
    pub height: usize,
    pub rgb_f32: Vec<f32>,
}

#[derive(Clone, Debug)]
pub struct DecodedAudio {
    pub samples_16k: Vec<f32>,
}

#[derive(Clone, Debug)]
pub enum DecodedMedia {
    Image(DecodedImage),
    Audio(DecodedAudio),
}

fn sha256_hex(bytes: &[u8]) -> String {
    let digest = Sha256::digest(bytes);
    let mut out = String::with_capacity(64);
    for b in digest {
        use std::fmt::Write;
        let _ = write!(out, "{b:02x}");
    }
    out
}

pub fn decode_base64(input: &str) -> Result<Vec<u8>> {
    fn val_of(b: u8) -> Option<u8> {
        match b {
            b'A'..=b'Z' => Some(b - b'A'),
            b'a'..=b'z' => Some(b - b'a' + 26),
            b'0'..=b'9' => Some(b - b'0' + 52),
            b'+' | b'-' => Some(62),
            b'/' | b'_' => Some(63),
            _ => None,
        }
    }
    let clean: Vec<u8> = input
        .bytes()
        .filter(|b| !b.is_ascii_whitespace())
        .collect();
    if clean.is_empty() {
        bail!("empty base64 media payload");
    }
    let mut out = Vec::with_capacity((clean.len() / 4 + 1) * 3);
    let mut i = 0;
    while i < clean.len() {
        let rem = clean.len() - i;
        if rem < 2 {
            bail!("invalid base64 length");
        }
        let c0 = clean[i];
        let c1 = clean[i + 1];
        let c2 = if i + 2 < clean.len() { clean[i + 2] } else { b'=' };
        let c3 = if i + 3 < clean.len() { clean[i + 3] } else { b'=' };
        if rem >= 4 && c0 == b'=' {
            bail!("invalid base64 padding position");
        }
        let v0 = val_of(c0).ok_or_else(|| anyhow::anyhow!("invalid base64 character"))?;
        let v1 = val_of(c1).ok_or_else(|| anyhow::anyhow!("invalid base64 character"))?;
        out.push((v0 << 2) | (v1 >> 4));
        if c2 != b'=' {
            let v2 = val_of(c2).ok_or_else(|| anyhow::anyhow!("invalid base64 character"))?;
            out.push((v1 << 4) | (v2 >> 2));
            if c3 != b'=' {
                let v3 = val_of(c3).ok_or_else(|| anyhow::anyhow!("invalid base64 character"))?;
                out.push((v2 << 6) | v3);
            } else if i + 4 < clean.len() {
                bail!("trailing base64 data after padding");
            }
        } else {
            if c3 != b'=' || i + 4 < clean.len() {
                bail!("malformed base64 padding");
            }
        }
        i += 4;
    }
    Ok(out)
}

fn parse_data_uri_or_b64(raw: &str) -> Result<(Option<String>, Vec<u8>)> {
    let trimmed = raw.trim();
    if let Some(rest) = trimmed.strip_prefix("data:") {
        let Some((meta, payload)) = rest.split_once(',') else {
            bail!("malformed data URI: missing comma separator");
        };
        let mut parts = meta.split(';');
        let mime = parts.next().unwrap_or("").trim().to_ascii_lowercase();
        let has_b64 = parts.any(|p| p.trim().eq_ignore_ascii_case("base64"));
        if !has_b64 {
            bail!("data URI media must use ;base64 encoding");
        }
        let bytes = decode_base64(payload)?;
        let mime_opt = if mime.is_empty() { None } else { Some(mime) };
        Ok((mime_opt, bytes))
    } else {
        Ok((None, decode_base64(trimmed)?))
    }
}

fn check_disallowed_codec(fmt_hint: Option<&str>, bytes: &[u8]) -> Result<()> {
    let hint = fmt_hint.unwrap_or("").trim().to_ascii_lowercase();
    if hint.contains("jpeg") || hint.contains("jpg") || bytes.starts_with(&[0xFF, 0xD8, 0xFF]) {
        bail!("Unsupported Media Codec: JPEG images are not supported; provide PNG, rgb24, or rgbf32");
    }
    if hint.contains("webp")
        || (bytes.len() >= 12 && &bytes[0..4] == b"RIFF" && &bytes[8..12] == b"WEBP")
    {
        bail!("Unsupported Media Codec: WebP images are not supported; provide PNG, rgb24, or rgbf32");
    }
    if hint.contains("gif") || bytes.starts_with(b"GIF8") {
        bail!("Unsupported Media Codec: GIF images are not supported; provide PNG, rgb24, or rgbf32");
    }
    if hint.contains("mp3")
        || hint.contains("mpeg")
        || bytes.starts_with(b"ID3")
        || (bytes.len() >= 2 && bytes[0] == 0xFF && matches!(bytes[1] & 0xFE, 0xFA | 0xF2 | 0xE2))
    {
        bail!("Unsupported Media Codec: MP3 audio is not supported; provide WAV, pcm_f32, or pcm16");
    }
    if hint.contains("ogg") || bytes.starts_with(b"OggS") {
        bail!("Unsupported Media Codec: OGG audio is not supported; provide WAV, pcm_f32, or pcm16");
    }
    if hint.contains("flac") || bytes.starts_with(b"fLaC") {
        bail!("Unsupported Media Codec: FLAC audio is not supported; provide WAV, pcm_f32, or pcm16");
    }
    if hint.contains("aac") || hint.contains("m4a") || hint.contains("mp4") {
        bail!("Unsupported Media Codec: AAC/MP4 audio is not supported; provide WAV, pcm_f32, or pcm16");
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Clean-room RFC 1950/1951 zlib+DEFLATE + PNG decoder
// ---------------------------------------------------------------------------

struct BitReader<'a> {
    data: &'a [u8],
    pos: usize,
    bit_buf: u64,
    bit_cnt: u8,
}

impl<'a> BitReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self {
            data,
            pos: 0,
            bit_buf: 0,
            bit_cnt: 0,
        }
    }

    fn ensure(&mut self, n: u8) -> Result<()> {
        while self.bit_cnt < n {
            if self.pos >= self.data.len() {
                bail!("unexpected EOF in DEFLATE bitstream");
            }
            self.bit_buf |= (self.data[self.pos] as u64) << self.bit_cnt;
            self.pos += 1;
            self.bit_cnt += 8;
        }
        Ok(())
    }

    fn read_bits(&mut self, n: u8) -> Result<u32> {
        if n == 0 {
            return Ok(0);
        }
        self.ensure(n)?;
        let mask = (1u64 << n) - 1;
        let val = (self.bit_buf & mask) as u32;
        self.bit_buf >>= n;
        self.bit_cnt -= n;
        Ok(val)
    }

    fn align_byte(&mut self) {
        let drop_bits = self.bit_cnt % 8;
        self.bit_buf >>= drop_bits;
        self.bit_cnt -= drop_bits;
    }

    fn read_aligned_bytes(&mut self, n: usize) -> Result<&'a [u8]> {
        self.align_byte();
        let buffered_bytes = (self.bit_cnt / 8) as usize;
        self.pos -= buffered_bytes;
        self.bit_buf = 0;
        self.bit_cnt = 0;
        if self.pos + n > self.data.len() {
            bail!("unexpected EOF in DEFLATE stored block");
        }
        let slice = &self.data[self.pos..self.pos + n];
        self.pos += n;
        Ok(slice)
    }
}

struct HuffTable {
    counts: [u16; 16],
    symbols: Vec<u16>,
}

impl HuffTable {
    fn from_lengths(lengths: &[u8]) -> Result<Self> {
        let mut counts = [0u16; 16];
        for &l in lengths {
            if l > 15 {
                bail!("DEFLATE Huffman length {l} > 15");
            }
            if l > 0 {
                counts[l as usize] += 1;
            }
        }
        let mut left = 1i32;
        for len in 1..=15 {
            left <<= 1;
            left -= counts[len] as i32;
            if left < 0 {
                bail!("over-subscribed DEFLATE Huffman tree");
            }
        }
        let mut offs = [0u16; 16];
        for len in 1..15 {
            offs[len + 1] = offs[len] + counts[len];
        }
        let total: usize = counts.iter().map(|&c| c as usize).sum();
        let mut symbols = vec![0u16; total];
        for (sym, &l) in lengths.iter().enumerate() {
            if l > 0 {
                let idx = offs[l as usize] as usize;
                offs[l as usize] += 1;
                symbols[idx] = sym as u16;
            }
        }
        Ok(Self { counts, symbols })
    }

    fn decode(&self, br: &mut BitReader<'_>) -> Result<u16> {
        let mut code = 0i32;
        let mut first = 0i32;
        let mut index = 0i32;
        for len in 1..=15 {
            code |= br.read_bits(1)? as i32;
            let count = self.counts[len] as i32;
            if code - count < first {
                return Ok(self.symbols[(index + (code - first)) as usize]);
            }
            index += count;
            first += count;
            first <<= 1;
            code <<= 1;
        }
        bail!("invalid DEFLATE Huffman symbol")
    }
}

fn fixed_huffman_tables() -> Result<(HuffTable, HuffTable)> {
    let mut lit_len = vec![0u8; 288];
    for i in 0..=143 {
        lit_len[i] = 8;
    }
    for i in 144..=255 {
        lit_len[i] = 9;
    }
    for i in 256..=279 {
        lit_len[i] = 7;
    }
    for i in 280..=287 {
        lit_len[i] = 8;
    }
    let dist_len = vec![5u8; 32];
    Ok((HuffTable::from_lengths(&lit_len)?, HuffTable::from_lengths(&dist_len)?))
}

fn dynamic_huffman_tables(br: &mut BitReader<'_>) -> Result<(HuffTable, HuffTable)> {
    const CL_ORDER: [usize; 19] = [16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15];
    let hlit = br.read_bits(5)? as usize + 257;
    let hdist = br.read_bits(5)? as usize + 1;
    let hclen = br.read_bits(4)? as usize + 4;
    if hlit > 286 || hdist > 30 {
        bail!("invalid DEFLATE dynamic table header (hlit={hlit}, hdist={hdist})");
    }
    let mut cl_lens = [0u8; 19];
    for i in 0..hclen {
        cl_lens[CL_ORDER[i]] = br.read_bits(3)? as u8;
    }
    let cl_tree = HuffTable::from_lengths(&cl_lens)?;
    let total = hlit + hdist;
    let mut lens = Vec::with_capacity(total);
    while lens.len() < total {
        let sym = cl_tree.decode(br)?;
        match sym {
            0..=15 => lens.push(sym as u8),
            16 => {
                if lens.is_empty() {
                    bail!("DEFLATE repeat code 16 with no previous length");
                }
                let prev = *lens.last().unwrap();
                let rep = br.read_bits(2)? as usize + 3;
                for _ in 0..rep {
                    lens.push(prev);
                }
            }
            17 => {
                let rep = br.read_bits(3)? as usize + 3;
                lens.resize(lens.len() + rep, 0);
            }
            18 => {
                let rep = br.read_bits(7)? as usize + 11;
                lens.resize(lens.len() + rep, 0);
            }
            _ => bail!("invalid code length symbol {sym}"),
        }
    }
    if lens.len() != total {
        bail!("DEFLATE dynamic code length overshoot");
    }
    Ok((
        HuffTable::from_lengths(&lens[..hlit])?,
        HuffTable::from_lengths(&lens[hlit..])?,
    ))
}

fn adler32(data: &[u8]) -> u32 {
    const MOD_ADLER: u32 = 65521;
    let mut a = 1u32;
    let mut b = 0u32;
    for &byte in data {
        a = (a + byte as u32) % MOD_ADLER;
        b = (b + a) % MOD_ADLER;
    }
    (b << 16) | a
}

fn zlib_inflate(compressed: &[u8], expected_len: usize) -> Result<Vec<u8>> {
    const LEN_BASE: [u16; 29] = [
        3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115,
        131, 163, 195, 227, 258,
    ];
    const LEN_EXTRA: [u8; 29] = [
        0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0,
    ];
    const DIST_BASE: [u16; 30] = [
        1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025,
        1537, 2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577,
    ];
    const DIST_EXTRA: [u8; 30] = [
        0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12,
        12, 13, 13,
    ];

    if compressed.len() < 6 {
        bail!("PNG zlib stream truncated");
    }
    let cmf = compressed[0];
    let flg = compressed[1];
    if ((cmf as u16) * 256 + (flg as u16)) % 31 != 0 {
        bail!("PNG zlib header checksum invalid");
    }
    if (cmf & 0x0F) != 8 || (cmf >> 4) > 7 {
        bail!("PNG zlib compression method unsupported");
    }
    if (flg & 0x20) != 0 {
        bail!("PNG zlib preset dictionary unsupported");
    }

    let mut br = BitReader::new(&compressed[2..compressed.len() - 4]);
    let mut out = Vec::with_capacity(expected_len.min(64 * 1024 * 1024));
    let mut fixed_cache: Option<(HuffTable, HuffTable)> = None;

    loop {
        let bfinal = br.read_bits(1)?;
        let btype = br.read_bits(2)?;
        match btype {
            0 => {
                let hdr = br.read_aligned_bytes(4)?;
                let len = u16::from_le_bytes([hdr[0], hdr[1]]) as usize;
                let nlen = u16::from_le_bytes([hdr[2], hdr[3]]);
                if (len as u16) != !nlen {
                    bail!("DEFLATE stored block length complement mismatch");
                }
                if out.len() + len > expected_len {
                    bail!("PNG inflated size exceeds expected dimensions");
                }
                let raw = br.read_aligned_bytes(len)?;
                out.extend_from_slice(raw);
            }
            1 | 2 => {
                let (lt, dt) = if btype == 1 {
                    if fixed_cache.is_none() {
                        fixed_cache = Some(fixed_huffman_tables()?);
                    }
                    fixed_cache.as_ref().unwrap()
                } else {
                    // Allocate local dynamic tables cleanly
                    let dyn_pair = dynamic_huffman_tables(&mut br)?;
                    // Run loop in closure with dyn_pair
                    loop {
                        let sym = dyn_pair.0.decode(&mut br)? as usize;
                        if sym < 256 {
                            if out.len() >= expected_len {
                                bail!("PNG inflated size exceeds expected dimensions");
                            }
                            out.push(sym as u8);
                        } else if sym == 256 {
                            break;
                        } else {
                            let lidx = sym - 257;
                            if lidx >= LEN_BASE.len() {
                                bail!("invalid DEFLATE length symbol {sym}");
                            }
                            let len = LEN_BASE[lidx] as usize + br.read_bits(LEN_EXTRA[lidx])? as usize;
                            let dsym = dyn_pair.1.decode(&mut br)? as usize;
                            if dsym >= DIST_BASE.len() {
                                bail!("invalid DEFLATE distance symbol {dsym}");
                            }
                            let dist = DIST_BASE[dsym] as usize + br.read_bits(DIST_EXTRA[dsym])? as usize;
                            if dist == 0 || dist > out.len() {
                                bail!("invalid DEFLATE back-reference distance {dist}");
                            }
                            if out.len() + len > expected_len {
                                bail!("PNG inflated size exceeds expected dimensions");
                            }
                            for _ in 0..len {
                                let b = out[out.len() - dist];
                                out.push(b);
                            }
                        }
                    }
                    if bfinal != 0 {
                        break;
                    }
                    continue;
                };
                loop {
                    let sym = lt.decode(&mut br)? as usize;
                    if sym < 256 {
                        if out.len() >= expected_len {
                            bail!("PNG inflated size exceeds expected dimensions");
                        }
                        out.push(sym as u8);
                    } else if sym == 256 {
                        break;
                    } else {
                        let lidx = sym - 257;
                        if lidx >= LEN_BASE.len() {
                            bail!("invalid DEFLATE length symbol {sym}");
                        }
                        let len = LEN_BASE[lidx] as usize + br.read_bits(LEN_EXTRA[lidx])? as usize;
                        let dsym = dt.decode(&mut br)? as usize;
                        if dsym >= DIST_BASE.len() {
                            bail!("invalid DEFLATE distance symbol {dsym}");
                        }
                        let dist = DIST_BASE[dsym] as usize + br.read_bits(DIST_EXTRA[dsym])? as usize;
                        if dist == 0 || dist > out.len() {
                            bail!("invalid DEFLATE back-reference distance {dist}");
                        }
                        if out.len() + len > expected_len {
                            bail!("PNG inflated size exceeds expected dimensions");
                        }
                        for _ in 0..len {
                            let b = out[out.len() - dist];
                            out.push(b);
                        }
                    }
                }
            }
            _ => bail!("invalid DEFLATE block type 3"),
        }
        if bfinal != 0 {
            break;
        }
    }

    let trailer = &compressed[compressed.len() - 4..];
    let want_adler = u32::from_be_bytes([trailer[0], trailer[1], trailer[2], trailer[3]]);
    let got_adler = adler32(&out);
    if got_adler != want_adler {
        bail!("PNG zlib Adler-32 checksum mismatch");
    }
    Ok(out)
}

fn paeth_predictor(a: u8, b: u8, c: u8) -> u8 {
    let a = a as i32;
    let b = b as i32;
    let c = c as i32;
    let p = a + b - c;
    let pa = (p - a).abs();
    let pb = (p - b).abs();
    let pc = (p - c).abs();
    if pa <= pb && pa <= pc {
        a as u8
    } else if pb <= pc {
        b as u8
    } else {
        c as u8
    }
}

fn crc32_ieee(data: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for &b in data {
        crc ^= b as u32;
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0xEDB8_8320u32 & mask);
        }
    }
    !crc
}

pub fn decode_png(bytes: &[u8]) -> Result<DecodedImage> {
    const SIG: [u8; 8] = [137, 80, 78, 71, 13, 10, 26, 10];
    if bytes.len() < 33 || bytes[..8] != SIG {
        bail!("invalid PNG signature");
    }
    let mut pos = 8usize;
    let mut width = 0usize;
    let mut height = 0usize;
    let mut bit_depth = 0u8;
    let mut color_type = 0u8;
    let mut saw_ihdr = false;
    let mut saw_iend = false;
    let mut plte: Option<&[u8]> = None;
    let mut idat = Vec::new();

    while pos + 12 <= bytes.len() {
        let len = u32::from_be_bytes([bytes[pos], bytes[pos + 1], bytes[pos + 2], bytes[pos + 3]]) as usize;
        let ctype = &bytes[pos + 4..pos + 8];
        let crc_start = pos + 4;
        pos += 8;
        if pos + len + 4 > bytes.len() {
            bail!("truncated PNG chunk");
        }
        let chunk = &bytes[pos..pos + len];
        let want_crc = u32::from_be_bytes([
            bytes[pos + len],
            bytes[pos + len + 1],
            bytes[pos + len + 2],
            bytes[pos + len + 3],
        ]);
        let got_crc = crc32_ieee(&bytes[crc_start..pos + len]);
        if got_crc != want_crc {
            bail!("PNG chunk CRC-32 mismatch: expected 0x{want_crc:08x}, got 0x{got_crc:08x}");
        }
        pos += len + 4;

        match ctype {
            b"IHDR" => {
                if len != 13 || saw_ihdr {
                    bail!("invalid PNG IHDR chunk");
                }
                width = u32::from_be_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]) as usize;
                height = u32::from_be_bytes([chunk[4], chunk[5], chunk[6], chunk[7]]) as usize;
                bit_depth = chunk[8];
                color_type = chunk[9];
                let comp = chunk[10];
                let filter = chunk[11];
                let interlace = chunk[12];
                if comp != 0 || filter != 0 || interlace != 0 {
                    bail!("unsupported PNG compression/filter/interlace mode ({comp}, {filter}, {interlace})");
                }
                if width == 0 || height == 0 || width > MAX_IMAGE_DIM || height > MAX_IMAGE_DIM {
                    bail!("PNG dimensions {width}x{height} exceed max {MAX_IMAGE_DIM}x{MAX_IMAGE_DIM}");
                }
                if width.saturating_mul(height) > MAX_IMAGE_PIXELS {
                    bail!("PNG pixel count exceeds {MAX_IMAGE_PIXELS}");
                }
                saw_ihdr = true;
            }
            b"PLTE" => {
                if len % 3 != 0 || len == 0 || len > 768 {
                    bail!("invalid PNG PLTE palette");
                }
                plte = Some(chunk);
            }
            b"IDAT" => {
                if !saw_ihdr {
                    bail!("PNG IDAT before IHDR");
                }
                idat.extend_from_slice(chunk);
            }
            b"IEND" => {
                saw_iend = true;
                break;
            }
            _ => {}
        }
    }
    if !saw_ihdr || !saw_iend || idat.is_empty() {
        bail!("incomplete PNG stream");
    }

    let channels = match color_type {
        0 => 1usize,
        2 => 3usize,
        3 => 1usize,
        4 => 2usize,
        6 => 4usize,
        _ => bail!("unsupported PNG color type {color_type}"),
    };
    let valid_depth = match color_type {
        0 => matches!(bit_depth, 1 | 2 | 4 | 8 | 16),
        3 => matches!(bit_depth, 1 | 2 | 4 | 8),
        2 | 4 | 6 => matches!(bit_depth, 8 | 16),
        _ => false,
    };
    if !valid_depth {
        bail!("unsupported PNG bit_depth={bit_depth} for color_type={color_type}");
    }
    if color_type == 3 && plte.is_none() {
        bail!("indexed PNG missing PLTE chunk");
    }

    let bits_per_pixel = channels * (bit_depth as usize);
    let stride = (width * bits_per_pixel).div_ceil(8);
    let filter_bpp = bits_per_pixel.div_ceil(8).max(1);
    let expected_raw = height * (1 + stride);
    let raw = zlib_inflate(&idat, expected_raw)?;
    if raw.len() != expected_raw {
        bail!("PNG decoded scanline length {} != expected {expected_raw}", raw.len());
    }

    let mut unfilt = vec![0u8; height * stride];
    for y in 0..height {
        let src_row = &raw[y * (1 + stride)..(y + 1) * (1 + stride)];
        let ftype = src_row[0];
        let src = &src_row[1..];
        let row_off = y * stride;
        for x in 0..stride {
            let a = if x >= filter_bpp { unfilt[row_off + x - filter_bpp] } else { 0 };
            let b = if y > 0 { unfilt[(y - 1) * stride + x] } else { 0 };
            let c = if y > 0 && x >= filter_bpp {
                unfilt[(y - 1) * stride + x - filter_bpp]
            } else {
                0
            };
            let v = match ftype {
                0 => src[x],
                1 => src[x].wrapping_add(a),
                2 => src[x].wrapping_add(b),
                3 => src[x].wrapping_add((((a as u16) + (b as u16)) / 2) as u8),
                4 => src[x].wrapping_add(paeth_predictor(a, b, c)),
                _ => bail!("invalid PNG scanline filter type {ftype}"),
            };
            unfilt[row_off + x] = v;
        }
    }

    let mut rgb = Vec::with_capacity(width * height * 3);
    for y in 0..height {
        let row = &unfilt[y * stride..(y + 1) * stride];
        match (color_type, bit_depth) {
            (0, 8) => {
                for &g in row.iter().take(width) {
                    let f = g as f32 / 255.0;
                    rgb.extend_from_slice(&[f, f, f]);
                }
            }
            (0, 16) => {
                for x in 0..width {
                    let g = u16::from_be_bytes([row[x * 2], row[x * 2 + 1]]) as f32 / 65535.0;
                    rgb.extend_from_slice(&[g, g, g]);
                }
            }
            (0, d) => {
                let maxv = ((1u32 << d) - 1) as f32;
                let ppb = 8 / (d as usize);
                let mask = ((1u16 << d) - 1) as u8;
                for x in 0..width {
                    let b = row[x / ppb];
                    let shift = 8 - (d as usize) * ((x % ppb) + 1);
                    let f = ((b >> shift) & mask) as f32 / maxv;
                    rgb.extend_from_slice(&[f, f, f]);
                }
            }
            (2, 8) => {
                for x in 0..width {
                    rgb.push(row[x * 3] as f32 / 255.0);
                    rgb.push(row[x * 3 + 1] as f32 / 255.0);
                    rgb.push(row[x * 3 + 2] as f32 / 255.0);
                }
            }
            (2, 16) => {
                for x in 0..width {
                    for c in 0..3 {
                        let o = x * 6 + c * 2;
                        rgb.push(u16::from_be_bytes([row[o], row[o + 1]]) as f32 / 65535.0);
                    }
                }
            }
            (3, d) => {
                let pal = plte.unwrap();
                let n_pal = pal.len() / 3;
                let ppb = 8 / (d as usize);
                let mask = ((1u16 << d) - 1) as u8;
                for x in 0..width {
                    let idx = if d == 8 {
                        row[x] as usize
                    } else {
                        let b = row[x / ppb];
                        let shift = 8 - (d as usize) * ((x % ppb) + 1);
                        ((b >> shift) & mask) as usize
                    };
                    if idx >= n_pal {
                        bail!("PNG palette index {idx} out of bounds ({n_pal})");
                    }
                    rgb.push(pal[idx * 3] as f32 / 255.0);
                    rgb.push(pal[idx * 3 + 1] as f32 / 255.0);
                    rgb.push(pal[idx * 3 + 2] as f32 / 255.0);
                }
            }
            (4, 8) => {
                for x in 0..width {
                    let f = row[x * 2] as f32 / 255.0;
                    rgb.extend_from_slice(&[f, f, f]);
                }
            }
            (4, 16) => {
                for x in 0..width {
                    let f = u16::from_be_bytes([row[x * 4], row[x * 4 + 1]]) as f32 / 65535.0;
                    rgb.extend_from_slice(&[f, f, f]);
                }
            }
            (6, 8) => {
                for x in 0..width {
                    rgb.push(row[x * 4] as f32 / 255.0);
                    rgb.push(row[x * 4 + 1] as f32 / 255.0);
                    rgb.push(row[x * 4 + 2] as f32 / 255.0);
                }
            }
            (6, 16) => {
                for x in 0..width {
                    for c in 0..3 {
                        let o = x * 8 + c * 2;
                        rgb.push(u16::from_be_bytes([row[o], row[o + 1]]) as f32 / 65535.0);
                    }
                }
            }
            _ => unreachable!(),
        }
    }

    Ok(DecodedImage {
        width,
        height,
        rgb_f32: rgb,
    })
}

// ---------------------------------------------------------------------------
// Clean-room WAV / PCM decoder + linear resampling + 128-bin log-mel FFT
// ---------------------------------------------------------------------------

const MAX_AUDIO_RESAMPLED_SAMPLES: usize = 16_000 * 120;

fn check_audio_resample_budget(n_samples: usize, sr: u32) -> Result<()> {
    if sr < 100 {
        bail!("audio sample_rate ({sr} Hz) below minimum 100 Hz");
    }
    let out_len = ((n_samples as f64) * (AUDIO_TARGET_SAMPLE_RATE as f64) / (sr as f64)).round();
    if !out_len.is_finite() || out_len > (MAX_AUDIO_RESAMPLED_SAMPLES as f64) {
        bail!(
            "resampled audio length ({out_len} samples at 16 kHz) exceeds max {MAX_AUDIO_RESAMPLED_SAMPLES}"
        );
    }
    Ok(())
}

pub fn resample_linear(samples: &[f32], src_rate: u32, dst_rate: u32) -> Vec<f32> {
    if src_rate == dst_rate || samples.is_empty() {
        return samples.to_vec();
    }
    let out_len = ((samples.len() as f64) * (dst_rate as f64) / (src_rate as f64))
        .round()
        .max(1.0) as usize;
    let ratio = (src_rate as f64) / (dst_rate as f64);
    let mut out = Vec::with_capacity(out_len);
    for i in 0..out_len {
        let pos = (i as f64) * ratio;
        let idx = pos.floor() as usize;
        let frac = (pos - (idx as f64)) as f32;
        let s0 = samples[idx.min(samples.len() - 1)];
        let s1 = samples[(idx + 1).min(samples.len() - 1)];
        out.push(s0 + (s1 - s0) * frac);
    }
    out
}

pub fn decode_wav(bytes: &[u8]) -> Result<DecodedAudio> {
    if bytes.len() < 44 || &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
        bail!("invalid WAV container header");
    }
    let mut pos = 12usize;
    let mut audio_format: Option<u16> = None;
    let mut channels: Option<u16> = None;
    let mut sample_rate: Option<u32> = None;
    let mut bits_per_sample: Option<u16> = None;
    let mut data_slice: Option<&[u8]> = None;

    while pos + 8 <= bytes.len() {
        let id = &bytes[pos..pos + 4];
        let sz = u32::from_le_bytes([bytes[pos + 4], bytes[pos + 5], bytes[pos + 6], bytes[pos + 7]]) as usize;
        pos += 8;
        if pos + sz > bytes.len() {
            bail!("truncated WAV chunk");
        }
        let body = &bytes[pos..pos + sz];
        if id == b"fmt " {
            if sz < 16 {
                bail!("invalid WAV fmt chunk size {sz}");
            }
            let mut fmt_tag = u16::from_le_bytes([body[0], body[1]]);
            let ch = u16::from_le_bytes([body[2], body[3]]);
            let sr = u32::from_le_bytes([body[4], body[5], body[6], body[7]]);
            let bps = u16::from_le_bytes([body[14], body[15]]);
            if fmt_tag == 0xFFFE && sz >= 40 {
                fmt_tag = u16::from_le_bytes([body[24], body[25]]);
            }
            audio_format = Some(fmt_tag);
            channels = Some(ch);
            sample_rate = Some(sr);
            bits_per_sample = Some(bps);
        } else if id == b"data" {
            data_slice = Some(body);
        }
        pos += sz + (sz & 1);
    }

    let fmt = audio_format.ok_or_else(|| anyhow::anyhow!("WAV missing fmt chunk"))?;
    let ch = channels.unwrap_or(0) as usize;
    let sr = sample_rate.unwrap_or(0);
    let bps = bits_per_sample.unwrap_or(0);
    let data = data_slice.ok_or_else(|| anyhow::anyhow!("WAV missing data chunk"))?;
    if ch == 0 || sr == 0 || data.is_empty() {
        bail!("invalid WAV parameters channels={ch} sample_rate={sr} bytes={}", data.len());
    }
    let bytes_per_sample = (bps / 8) as usize;
    let frame_bytes = ch * bytes_per_sample;
    if frame_bytes == 0 {
        bail!("invalid WAV bits_per_sample={bps}");
    }
    let n_frames = data.len() / frame_bytes;
    if n_frames == 0 {
        bail!("WAV data chunk has 0 audio frames");
    }
    check_audio_resample_budget(n_frames, sr)?;

    let mut mono = Vec::with_capacity(n_frames);
    let inv_ch = 1.0 / (ch as f32);
    for f in 0..n_frames {
        let mut acc = 0.0f32;
        for c in 0..ch {
            let off = f * frame_bytes + c * bytes_per_sample;
            let sample = match (fmt, bps) {
                (1, 8) => (data[off] as f32 - 128.0) / 128.0,
                (1, 16) => i16::from_le_bytes([data[off], data[off + 1]]) as f32 / 32768.0,
                (1, 24) => {
                    let sign = if data[off + 2] & 0x80 != 0 { 0xFF } else { 0x00 };
                    let v = i32::from_le_bytes([data[off], data[off + 1], data[off + 2], sign]);
                    v as f32 / 8388608.0
                }
                (1, 32) => i32::from_le_bytes([data[off], data[off + 1], data[off + 2], data[off + 3]]) as f32 / 2147483648.0,
                (3, 32) => {
                    let v = f32::from_le_bytes([data[off], data[off + 1], data[off + 2], data[off + 3]]);
                    if !v.is_finite() {
                        bail!("non-finite float sample in WAV");
                    }
                    v
                }
                _ => bail!("Unsupported Media Codec: WAV format={fmt} bits_per_sample={bps}"),
            };
            acc += sample;
        }
        mono.push(acc * inv_ch);
    }

    Ok(DecodedAudio {
        samples_16k: resample_linear(&mono, sr, AUDIO_TARGET_SAMPLE_RATE),
    })
}

pub fn decode_media_input(input: &MediaInput) -> Result<(DecodedMedia, String)> {
    let kind = input.media_type.trim().to_ascii_lowercase();
    let (uri_mime, raw_bytes) = parse_data_uri_or_b64(&input.data)?;
    let fmt_hint = input
        .format
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .or(uri_mime.as_deref());
    check_disallowed_codec(fmt_hint, &raw_bytes)?;

    let digest = sha256_hex(&raw_bytes);
    if let Some(ref want_sha) = input.sha256 {
        let want = want_sha.trim();
        if !want.is_empty() && !digest.eq_ignore_ascii_case(want) {
            bail!("media sha256 mismatch: expected {want}, got {digest}");
        }
    }

    match kind.as_str() {
        "image" => {
            let fmt = fmt_hint.unwrap_or("").to_ascii_lowercase();
            let img = if fmt == "rgb24" || fmt == "raw_rgb24" {
                let w = input.width.ok_or_else(|| anyhow::anyhow!("rgb24 image requires width"))? as usize;
                let h = input.height.ok_or_else(|| anyhow::anyhow!("rgb24 image requires height"))? as usize;
                if w == 0 || h == 0 || w > MAX_IMAGE_DIM || h > MAX_IMAGE_DIM || w * h > MAX_IMAGE_PIXELS {
                    bail!("rgb24 dimensions {w}x{h} out of bounds (max {MAX_IMAGE_DIM}x{MAX_IMAGE_DIM})");
                }
                if raw_bytes.len() != w * h * 3 {
                    bail!("rgb24 byte length {} != {} ({w}x{h}x3)", raw_bytes.len(), w * h * 3);
                }
                DecodedImage {
                    width: w,
                    height: h,
                    rgb_f32: raw_bytes.iter().map(|&b| b as f32 / 255.0).collect(),
                }
            } else if fmt == "rgbf32" || fmt == "raw_rgbf32" {
                let w = input.width.ok_or_else(|| anyhow::anyhow!("rgbf32 image requires width"))? as usize;
                let h = input.height.ok_or_else(|| anyhow::anyhow!("rgbf32 image requires height"))? as usize;
                if w == 0 || h == 0 || w > MAX_IMAGE_DIM || h > MAX_IMAGE_DIM || w * h > MAX_IMAGE_PIXELS {
                    bail!("rgbf32 dimensions {w}x{h} out of bounds (max {MAX_IMAGE_DIM}x{MAX_IMAGE_DIM})");
                }
                if raw_bytes.len() != w * h * 12 {
                    bail!("rgbf32 byte length {} != {} ({w}x{h}x12)", raw_bytes.len(), w * h * 12);
                }
                let mut px = Vec::with_capacity(w * h * 3);
                for chunk in raw_bytes.chunks_exact(4) {
                    let v = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                    if !v.is_finite() {
                        bail!("non-finite float in rgbf32 image");
                    }
                    px.push(v);
                }
                DecodedImage {
                    width: w,
                    height: h,
                    rgb_f32: px,
                }
            } else if fmt.is_empty() || fmt == "png" || fmt == "image/png" {
                decode_png(&raw_bytes)?
            } else {
                bail!("Unsupported Media Codec: unsupported image format {fmt:?}; provide png, rgb24, or rgbf32");
            };
            Ok((DecodedMedia::Image(img), digest))
        }
        "audio" => {
            let fmt = fmt_hint.unwrap_or("").to_ascii_lowercase();
            let aud = if fmt == "pcm_f32" || fmt == "raw_pcm_f32" {
                if raw_bytes.is_empty() || raw_bytes.len() % 4 != 0 {
                    bail!("invalid pcm_f32 byte length {}", raw_bytes.len());
                }
                let sr = input.sample_rate.unwrap_or(AUDIO_TARGET_SAMPLE_RATE);
                if sr == 0 {
                    bail!("audio sample_rate must be > 0");
                }
                check_audio_resample_budget(raw_bytes.len() / 4, sr)?;
                let mut samples = Vec::with_capacity(raw_bytes.len() / 4);
                for chunk in raw_bytes.chunks_exact(4) {
                    let v = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                    if !v.is_finite() {
                        bail!("non-finite float in pcm_f32 audio");
                    }
                    samples.push(v);
                }
                DecodedAudio {
                    samples_16k: resample_linear(&samples, sr, AUDIO_TARGET_SAMPLE_RATE),
                }
            } else if fmt == "pcm16" || fmt == "raw_pcm16" {
                if raw_bytes.is_empty() || raw_bytes.len() % 2 != 0 {
                    bail!("invalid pcm16 byte length {}", raw_bytes.len());
                }
                let sr = input.sample_rate.unwrap_or(AUDIO_TARGET_SAMPLE_RATE);
                if sr == 0 {
                    bail!("audio sample_rate must be > 0");
                }
                check_audio_resample_budget(raw_bytes.len() / 2, sr)?;
                let samples: Vec<f32> = raw_bytes
                    .chunks_exact(2)
                    .map(|c| i16::from_le_bytes([c[0], c[1]]) as f32 / 32768.0)
                    .collect();
                DecodedAudio {
                    samples_16k: resample_linear(&samples, sr, AUDIO_TARGET_SAMPLE_RATE),
                }
            } else if fmt.is_empty() || fmt == "wav" || fmt == "audio/wav" || fmt == "audio/x-wav" {
                decode_wav(&raw_bytes)?
            } else {
                bail!("Unsupported Media Codec: unsupported audio format {fmt:?}; provide wav, pcm_f32, or pcm16");
            };
            Ok((DecodedMedia::Audio(aud), digest))
        }
        other => bail!("unsupported media type {other:?}: expected \"image\" or \"audio\""),
    }
}

#[derive(Clone, Debug)]
pub struct PreparedImagePatches {
    pub patches: Vec<f32>,
    pub coords_xy: Vec<(i32, i32)>,
    pub padding_mask: Vec<bool>,
    pub grid_w: usize,
    pub grid_h: usize,
    pub target_soft_tokens: usize,
}

/// Resize an image preserving aspect ratio onto multiples of `patch_size * pooling_kernel_size`
/// (`48` px on E2B with `max_soft_tokens = 280`) and extract channel-last normalized patches.
pub fn preprocess_image_to_patches(
    img: &DecodedImage,
    vc: &Gemma4VisionConfig,
    soft_budget_override: Option<usize>,
) -> Result<PreparedImagePatches> {
    let max_soft = soft_budget_override
        .unwrap_or(vc.max_soft_tokens)
        .min(vc.max_soft_tokens);
    if max_soft == 0 {
        bail!("max_soft_tokens must be > 0");
    }
    let unit = vc.patch_size * vc.pooling_kernel_size;
    let max_pixels = (max_soft as f64) * (unit as f64) * (unit as f64);
    let src_pixels = (img.width as f64) * (img.height as f64);
    let factor = (max_pixels / src_pixels).sqrt();
    let mut soft_w = (((img.width as f64) * factor) / (unit as f64)).floor().max(1.0) as usize;
    let mut soft_h = (((img.height as f64) * factor) / (unit as f64)).floor().max(1.0) as usize;
    while soft_w * soft_h > max_soft {
        if soft_w >= soft_h && soft_w > 1 {
            soft_w -= 1;
        } else if soft_h > 1 {
            soft_h -= 1;
        } else {
            break;
        }
    }
    let dst_w = soft_w * unit;
    let dst_h = soft_h * unit;

    // Bilinear resize to [dst_h, dst_w, 3]
    let mut resized = vec![0.0f32; dst_h * dst_w * 3];
    let scale_x = img.width as f64 / dst_w as f64;
    let scale_y = img.height as f64 / dst_h as f64;
    for y in 0..dst_h {
        let sy = ((y as f64 + 0.5) * scale_y - 0.5).clamp(0.0, (img.height - 1) as f64);
        let y0 = sy.floor() as usize;
        let y1 = (y0 + 1).min(img.height - 1);
        let wy = (sy - y0 as f64) as f32;
        for x in 0..dst_w {
            let sx = ((x as f64 + 0.5) * scale_x - 0.5).clamp(0.0, (img.width - 1) as f64);
            let x0 = sx.floor() as usize;
            let x1 = (x0 + 1).min(img.width - 1);
            let wx = (sx - x0 as f64) as f32;
            let dst_off = (y * dst_w + x) * 3;
            let p00 = (y0 * img.width + x0) * 3;
            let p01 = (y0 * img.width + x1) * 3;
            let p10 = (y1 * img.width + x0) * 3;
            let p11 = (y1 * img.width + x1) * 3;
            for c in 0..3 {
                let top = img.rgb_f32[p00 + c] * (1.0 - wx) + img.rgb_f32[p01 + c] * wx;
                let bot = img.rgb_f32[p10 + c] * (1.0 - wx) + img.rgb_f32[p11 + c] * wx;
                resized[dst_off + c] = top * (1.0 - wy) + bot * wy;
            }
        }
    }

    let p = vc.patch_size;
    let grid_w = dst_w / p;
    let grid_h = dst_h / p;
    let n_patches = grid_w * grid_h;
    let patch_dim = p * p * 3;
    let mut patches = Vec::with_capacity(n_patches * patch_dim);
    let mut coords_xy = Vec::with_capacity(n_patches);
    for py in 0..grid_h {
        for px in 0..grid_w {
            coords_xy.push((px as i32, py as i32));
            for dy in 0..p {
                let iy = py * p + dy;
                for dx in 0..p {
                    let ix = px * p + dx;
                    let off = (iy * dst_w + ix) * 3;
                    patches.push(resized[off]);
                    patches.push(resized[off + 1]);
                    patches.push(resized[off + 2]);
                }
            }
        }
    }

    Ok(PreparedImagePatches {
        patches,
        coords_xy,
        padding_mask: vec![false; n_patches],
        grid_w,
        grid_h,
        target_soft_tokens: soft_w * soft_h,
    })
}

fn radix2_fft(re: &mut [f32], im: &mut [f32]) {
    let n = re.len();
    let mut j = 0usize;
    for i in 1..n {
        let mut bit = n >> 1;
        while j & bit != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if i < j {
            re.swap(i, j);
            im.swap(i, j);
        }
    }
    let mut len = 2usize;
    while len <= n {
        let half = len / 2;
        let angle = -2.0 * PI / (len as f32);
        let wlen_re = angle.cos();
        let wlen_im = angle.sin();
        for start in (0..n).step_by(len) {
            let mut w_re = 1.0f32;
            let mut w_im = 0.0f32;
            for k in 0..half {
                let u_re = re[start + k];
                let u_im = im[start + k];
                let t_re = re[start + k + half] * w_re - im[start + k + half] * w_im;
                let t_im = re[start + k + half] * w_im + im[start + k + half] * w_re;
                re[start + k] = u_re + t_re;
                im[start + k] = u_im + t_im;
                re[start + k + half] = u_re - t_re;
                im[start + k + half] = u_im - t_im;
                let next_re = w_re * wlen_re - w_im * wlen_im;
                w_im = w_re * wlen_im + w_im * wlen_re;
                w_re = next_re;
            }
        }
        len <<= 1;
    }
}

#[derive(Clone, Debug)]
pub struct PreparedMel {
    pub features: Vec<f32>,
    pub n_frames: usize,
    pub n_mels: usize,
    pub valid_mask: Vec<bool>,
}

/// Compute 128-bin HTK log-mel features at 16 kHz (`20 ms` frame, `10 ms` hop, 512-pt FFT).
pub fn compute_log_mel_128(samples_16k: &[f32], ac: &Gemma4AudioConfig) -> Result<PreparedMel> {
    if samples_16k.is_empty() {
        bail!("audio clip contains 0 samples");
    }
    const FRAME_LEN: usize = 320;
    const HOP_LEN: usize = 160;
    const N_FFT: usize = 512;
    const N_BINS: usize = N_FFT / 2 + 1;
    let n_mels = ac.input_feat_size;

    let mut padded = samples_16k.to_vec();
    if padded.len() < FRAME_LEN {
        padded.resize(FRAME_LEN, 0.0);
    }
    let n_frames = (padded.len() - FRAME_LEN) / HOP_LEN + 1;
    if n_frames > ac.max_mel_frames {
        bail!(
            "audio mel frames ({n_frames}) exceed max_mel_frames ({})",
            ac.max_mel_frames
        );
    }

    let hann: Vec<f32> = (0..FRAME_LEN)
        .map(|i| 0.5 * (1.0 - (2.0 * PI * (i as f32) / (FRAME_LEN as f32)).cos()))
        .collect();

    let hz_to_mel = |hz: f64| -> f64 { 2595.0 * (1.0 + hz / 700.0).log10() };
    let mel_to_hz = |mel: f64| -> f64 { 700.0 * (10.0f64.powf(mel / 2595.0) - 1.0) };
    let m_lo = hz_to_mel(125.0);
    let m_hi = hz_to_mel(7500.0);
    let mut mel_pts = Vec::with_capacity(n_mels + 2);
    for i in 0..n_mels + 2 {
        let m = m_lo + (m_hi - m_lo) * (i as f64) / ((n_mels + 1) as f64);
        mel_pts.push(mel_to_hz(m));
    }
    let bin_freqs: Vec<f64> = (0..N_BINS)
        .map(|b| (b as f64) * (AUDIO_TARGET_SAMPLE_RATE as f64) / (N_FFT as f64))
        .collect();
    let mut fb = vec![0.0f32; n_mels * N_BINS];
    for m in 0..n_mels {
        let left = mel_pts[m];
        let center = mel_pts[m + 1];
        let right = mel_pts[m + 2];
        for (b, &f) in bin_freqs.iter().enumerate() {
            let w = if f >= left && f <= center && center > left {
                (f - left) / (center - left)
            } else if f > center && f <= right && right > center {
                (right - f) / (right - center)
            } else {
                0.0
            };
            fb[m * N_BINS + b] = w as f32;
        }
    }

    let mut features = vec![0.0f32; n_frames * n_mels];
    let mut re = vec![0.0f32; N_FFT];
    let mut im = vec![0.0f32; N_FFT];
    let mut mag = vec![0.0f32; N_BINS];

    for t in 0..n_frames {
        let off = t * HOP_LEN;
        re.fill(0.0);
        im.fill(0.0);
        for i in 0..FRAME_LEN {
            re[i] = padded[off + i] * hann[i];
        }
        radix2_fft(&mut re, &mut im);
        for b in 0..N_BINS {
            mag[b] = re[b] * re[b] + im[b] * im[b];
        }
        for m in 0..n_mels {
            let row = &fb[m * N_BINS..(m + 1) * N_BINS];
            let mut acc = 0.0f32;
            for b in 0..N_BINS {
                acc += row[b] * mag[b];
            }
            features[t * n_mels + m] = acc.max(1e-3).ln();
        }
    }

    Ok(PreparedMel {
        features,
        n_frames,
        n_mels,
        valid_mask: vec![true; n_frames],
    })
}

fn read_opt_scalar_f64(archive: &MmapArchive, key: &str) -> Result<Option<f64>> {
    if !archive.contains(key) {
        return Ok(None);
    }
    let (_, vals) = archive.read_f32(key, None)?;
    if vals.len() != 1 {
        bail!("expected scalar clip tensor for {key}, got len {}", vals.len());
    }
    Ok(Some(vals[0] as f64))
}

#[derive(Clone)]
struct ClippableLinear {
    w: Tensor,
    in_min: Option<Tensor>,
    in_max: Option<Tensor>,
    out_min: Option<Tensor>,
    out_max: Option<Tensor>,
}

fn upload_weight_tensor<D: Device>(
    ctx: &mut InferCtx<D>,
    use_f16: bool,
    name: &str,
    shape: &[usize],
    data: &[f32],
) -> Result<Tensor> {
    if use_f16 && shape.len() == 2 {
        ctx.upload_persist_f16_from_f32(name, shape, data)
    } else {
        ctx.upload_persist(name, shape, data)
    }
}

fn load_clippable_linear<D: Device>(
    ctx: &mut InferCtx<D>,
    archive: &MmapArchive,
    prefix: &str,
    out_dim: usize,
    in_dim: usize,
    use_clipped: bool,
    use_f16: bool,
) -> Result<ClippableLinear> {
    let (_, w_data) = archive.read_f32(&format!("{prefix}.linear.weight"), Some(&[out_dim, in_dim]))?;
    let w = upload_weight_tensor(ctx, use_f16, &format!("{prefix}.linear.weight"), &[out_dim, in_dim], &w_data)?;
    let (in_min, in_max, out_min, out_max) = if use_clipped {
        let mk_vec = |ctx: &mut InferCtx<D>, name: &str, val: Option<f64>, dim: usize| -> Result<Option<Tensor>> {
            match val {
                Some(v) if v.is_finite() => {
                    let vec_f = vec![v as f32; dim];
                    Ok(Some(ctx.upload_persist(name, &[dim], &vec_f)?))
                }
                _ => Ok(None),
            }
        };
        (
            mk_vec(ctx, &format!("{prefix}.in_min"), read_opt_scalar_f64(archive, &format!("{prefix}.input_min"))?, in_dim)?,
            mk_vec(ctx, &format!("{prefix}.in_max"), read_opt_scalar_f64(archive, &format!("{prefix}.input_max"))?, in_dim)?,
            mk_vec(ctx, &format!("{prefix}.out_min"), read_opt_scalar_f64(archive, &format!("{prefix}.output_min"))?, out_dim)?,
            mk_vec(ctx, &format!("{prefix}.out_max"), read_opt_scalar_f64(archive, &format!("{prefix}.output_max"))?, out_dim)?,
        )
    } else {
        (None, None, None, None)
    };
    Ok(ClippableLinear {
        w,
        in_min,
        in_max,
        out_min,
        out_max,
    })
}

fn scope_clamp_vec<D: Device>(
    s: &mut InferScope<'_, D>,
    mut x: Tensor,
    lo: Option<&Tensor>,
    hi: Option<&Tensor>,
) -> Result<Tensor> {
    if let Some(min_t) = lo {
        // max(x, lo) = 0.5 * ((x + lo) + |x - lo|)
        let neg_lo = s.op(Op::Scale(-1.0), &[min_t])?;
        let diff = s.op(Op::Add, &[&x, &neg_lo])?;
        let abs_diff = s.op(Op::Abs, &[&diff])?;
        let sum_lo = s.op(Op::Add, &[&x, min_t])?;
        let twice = s.op(Op::Add, &[&sum_lo, &abs_diff])?;
        x = s.op(Op::Scale(0.5), &[&twice])?;
    }
    if let Some(max_t) = hi {
        // min(x, hi) = 0.5 * ((x + hi) - |x - hi|)
        let neg_hi = s.op(Op::Scale(-1.0), &[max_t])?;
        let diff = s.op(Op::Add, &[&x, &neg_hi])?;
        let abs_diff = s.op(Op::Abs, &[&diff])?;
        let neg_abs = s.op(Op::Scale(-1.0), &[&abs_diff])?;
        let sum_hi = s.op(Op::Add, &[&x, max_t])?;
        let twice = s.op(Op::Add, &[&sum_hi, &neg_abs])?;
        x = s.op(Op::Scale(0.5), &[&twice])?;
    }
    Ok(x)
}

fn scope_clippable_linear<D: Device>(
    s: &mut InferScope<'_, D>,
    x: &Tensor,
    lin: &ClippableLinear,
) -> Result<Tensor> {
    let x_c = scope_clamp_vec(s, x.clone(), lin.in_min.as_ref(), lin.in_max.as_ref())?;
    let y = s.op(Op::Matmul { ta: false, tb: true }, &[&x_c, &lin.w])?;
    scope_clamp_vec(s, y, lin.out_min.as_ref(), lin.out_max.as_ref())
}

// ---------------------------------------------------------------------------
// Clean-room Gemma-4 Vision Encoder + Pooler + Embedder
// ---------------------------------------------------------------------------

struct Gemma4VisionLayerWeights {
    input_ln: Tensor,
    post_attn_ln: Tensor,
    pre_ffn_ln: Tensor,
    post_ffn_ln: Tensor,
    q_proj: ClippableLinear,
    k_proj: ClippableLinear,
    v_proj: ClippableLinear,
    o_proj: ClippableLinear,
    q_norm: Tensor,
    k_norm: Tensor,
    gate_proj: ClippableLinear,
    up_proj: ClippableLinear,
    down_proj: ClippableLinear,
}

struct Gemma4VisionWeights {
    cfg: Gemma4VisionConfig,
    input_proj: Tensor,
    pos_emb_x: Tensor,
    pos_emb_y: Tensor,
    layers: Vec<Gemma4VisionLayerWeights>,
    embed_proj: Tensor,
    axial_inv_freq: Vec<f64>,
}

impl Gemma4VisionWeights {
    fn load<D: Device>(
        ctx: &mut InferCtx<D>,
        archive: &MmapArchive,
        cfg: &Gemma4VisionConfig,
        text_hidden: usize,
        use_f16: bool,
    ) -> Result<Self> {
        if cfg.standardize
            && (!archive.contains("model.vision_tower.std_bias")
                || !archive.contains("model.vision_tower.std_scale"))
        {
            bail!("vision_config.standardize=true requires std_bias and std_scale weights");
        }
        let h = cfg.hidden_size;
        let p_dim = 3 * cfg.patch_size * cfg.patch_size;
        let q_dim = cfg.num_attention_heads * cfg.head_dim;
        let kv_dim = cfg.num_key_value_heads * cfg.head_dim;
        let ffn = cfg.intermediate_size;
        let pos_n = cfg.position_embedding_size;

        let (_, ip_data) = archive.read_f32("model.vision_tower.patch_embedder.input_proj.weight", Some(&[h, p_dim]))?;
        let input_proj = upload_weight_tensor(ctx, use_f16, "g4v.input_proj", &[h, p_dim], &ip_data)?;
        let (_, pos_data) = archive.read_f32(
            "model.vision_tower.patch_embedder.position_embedding_table",
            Some(&[2, pos_n, h]),
        )?;
        let pos_emb_x = ctx.upload_persist("g4v.pos_x", &[pos_n, h], &pos_data[..pos_n * h])?;
        let pos_emb_y = ctx.upload_persist("g4v.pos_y", &[pos_n, h], &pos_data[pos_n * h..])?;

        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for i in 0..cfg.num_hidden_layers {
            let pfx = format!("model.vision_tower.encoder.layers.{i}");
            let (_, iln) = archive.read_f32(&format!("{pfx}.input_layernorm.weight"), Some(&[h]))?;
            let (_, paln) = archive.read_f32(&format!("{pfx}.post_attention_layernorm.weight"), Some(&[h]))?;
            let (_, prfln) = archive.read_f32(&format!("{pfx}.pre_feedforward_layernorm.weight"), Some(&[h]))?;
            let (_, pofln) = archive.read_f32(&format!("{pfx}.post_feedforward_layernorm.weight"), Some(&[h]))?;
            let (_, qn) = archive.read_f32(&format!("{pfx}.self_attn.q_norm.weight"), Some(&[cfg.head_dim]))?;
            let (_, kn) = archive.read_f32(&format!("{pfx}.self_attn.k_norm.weight"), Some(&[cfg.head_dim]))?;

            layers.push(Gemma4VisionLayerWeights {
                input_ln: ctx.upload_persist(&format!("g4v.l{i}.iln"), &[h], &iln)?,
                post_attn_ln: ctx.upload_persist(&format!("g4v.l{i}.paln"), &[h], &paln)?,
                pre_ffn_ln: ctx.upload_persist(&format!("g4v.l{i}.prfln"), &[h], &prfln)?,
                post_ffn_ln: ctx.upload_persist(&format!("g4v.l{i}.pofln"), &[h], &pofln)?,
                q_proj: load_clippable_linear(ctx, archive, &format!("{pfx}.self_attn.q_proj"), q_dim, h, cfg.use_clipped_linears, use_f16)?,
                k_proj: load_clippable_linear(ctx, archive, &format!("{pfx}.self_attn.k_proj"), kv_dim, h, cfg.use_clipped_linears, use_f16)?,
                v_proj: load_clippable_linear(ctx, archive, &format!("{pfx}.self_attn.v_proj"), kv_dim, h, cfg.use_clipped_linears, use_f16)?,
                o_proj: load_clippable_linear(ctx, archive, &format!("{pfx}.self_attn.o_proj"), h, q_dim, cfg.use_clipped_linears, use_f16)?,
                q_norm: ctx.upload_persist(&format!("g4v.l{i}.qn"), &[cfg.head_dim], &qn)?,
                k_norm: ctx.upload_persist(&format!("g4v.l{i}.kn"), &[cfg.head_dim], &kn)?,
                gate_proj: load_clippable_linear(ctx, archive, &format!("{pfx}.mlp.gate_proj"), ffn, h, cfg.use_clipped_linears, use_f16)?,
                up_proj: load_clippable_linear(ctx, archive, &format!("{pfx}.mlp.up_proj"), ffn, h, cfg.use_clipped_linears, use_f16)?,
                down_proj: load_clippable_linear(ctx, archive, &format!("{pfx}.mlp.down_proj"), h, ffn, cfg.use_clipped_linears, use_f16)?,
            });
        }

        let (_, ep_data) = archive.read_f32(
            "model.embed_vision.embedding_projection.weight",
            Some(&[text_hidden, h]),
        )?;
        let embed_proj = upload_weight_tensor(ctx, use_f16, "g4v.embed_proj", &[text_hidden, h], &ep_data)?;

        let spatial_dim = cfg.head_dim / 2;
        let theta = cfg.effective_rope_theta();
        let axial_inv_freq: Vec<f64> = (0..spatial_dim / 2)
            .map(|j| 1.0 / theta.powf((2 * j) as f64 / (spatial_dim as f64)))
            .collect();

        Ok(Self {
            cfg: cfg.clone(),
            input_proj,
            pos_emb_x,
            pos_emb_y,
            layers,
            embed_proj,
            axial_inv_freq,
        })
    }

    /// Encode patches (`[n_patches, 3*p^2]`, coordinates `(px, py)` with `(-1, -1)` for padding)
    /// into valid projected language-space soft tokens `[n_valid_soft, text_hidden]`.
    fn forward_patches<D: Device>(
        &self,
        ctx: &mut InferCtx<D>,
        patches: &[f32],
        coords_xy: &[(i32, i32)],
        padding_mask: &[bool],
        output_length: usize,
    ) -> Result<Vec<f32>> {
        let n_p = coords_xy.len();
        if n_p == 0 || padding_mask.len() != n_p {
            bail!("vision patches/padding_mask mismatch");
        }
        let p_dim = 3 * self.cfg.patch_size * self.cfg.patch_size;
        if patches.len() != n_p * p_dim {
            bail!("vision patches len {} != {n_p}*{p_dim}", patches.len());
        }
        let h_dim = self.cfg.hidden_size;
        let nh = self.cfg.num_attention_heads;
        let nkv = self.cfg.num_key_value_heads;
        let hd = self.cfg.head_dim;
        let spatial_dim = hd / 2;
        let eps = self.cfg.rms_norm_eps;

        let scaled_px: Vec<f32> = patches.iter().map(|&v| 2.0 * (v - 0.5)).collect();
        let clamped_x: Vec<u32> = coords_xy
            .iter()
            .map(|&(x, _)| x.max(0).min((self.cfg.position_embedding_size - 1) as i32) as u32)
            .collect();
        let clamped_y: Vec<u32> = coords_xy
            .iter()
            .map(|&(_, y)| y.max(0).min((self.cfg.position_embedding_size - 1) as i32) as u32)
            .collect();

        // Build 2D axial RoPE tables [n_p, spatial_dim] for X and Y halves
        let mut cs_x_host = Vec::with_capacity(n_p * spatial_dim);
        let mut cs_y_host = Vec::with_capacity(n_p * spatial_dim);
        for &(px, py) in coords_xy {
            let fx = px.max(0) as f64;
            let fy = py.max(0) as f64;
            for &inv in &self.axial_inv_freq {
                cs_x_host.push((fx * inv).cos() as f32);
            }
            for &inv in &self.axial_inv_freq {
                cs_x_host.push((fx * inv).sin() as f32);
            }
            for &inv in &self.axial_inv_freq {
                cs_y_host.push((fy * inv).cos() as f32);
            }
            for &inv in &self.axial_inv_freq {
                cs_y_host.push((fy * inv).sin() as f32);
            }
        }

        let any_pad = padding_mask.iter().any(|&p| p);
        let valid_float: Vec<f32> = padding_mask
            .iter()
            .flat_map(|&pad| {
                let v = if pad { 0.0f32 } else { 1.0f32 };
                std::iter::repeat(v).take(h_dim)
            })
            .collect();

        let mut s = ctx.scope();
        let px_in = s.input(&[n_p, p_dim], &scaled_px)?;
        let patch_emb = s.op(Op::Matmul { ta: false, tb: true }, &[&px_in, &self.input_proj])?;
        let ex = s.op(Op::GetRows { ids: Rc::from(clamped_x) }, &[&self.pos_emb_x])?;
        let ey = s.op(Op::GetRows { ids: Rc::from(clamped_y) }, &[&self.pos_emb_y])?;
        let pos_xy = s.op(Op::Add, &[&ex, &ey])?;
        let pos_xy = if any_pad {
            let vm = s.input(&[n_p, h_dim], &valid_float)?;
            s.op(Op::Mul, &[&pos_xy, &vm])?
        } else {
            pos_xy
        };
        let mut h = s.op(Op::Add, &[&patch_emb, &pos_xy])?;

        let cs_x = s.input(&[n_p, spatial_dim], &cs_x_host)?;
        let cs_y = s.input(&[n_p, spatial_dim], &cs_y_host)?;
        let even_q: Rc<[u32]> = Rc::from((0..n_p * nh).map(|r| (r * 2) as u32).collect::<Vec<_>>());
        let odd_q: Rc<[u32]> = Rc::from((0..n_p * nh).map(|r| (r * 2 + 1) as u32).collect::<Vec<_>>());
        let even_k: Rc<[u32]> = Rc::from((0..n_p * nkv).map(|r| (r * 2) as u32).collect::<Vec<_>>());
        let odd_k: Rc<[u32]> = Rc::from((0..n_p * nkv).map(|r| (r * 2 + 1) as u32).collect::<Vec<_>>());

        let attn_mask_kind = if any_pad {
            let mut keep_bits = Vec::with_capacity(nh * n_p * n_p);
            for _ in 0..nh {
                for &q_pad in padding_mask {
                    for &k_pad in padding_mask {
                        // Padding queries still attend to at least pos 0 if all masked to avoid NaN
                        keep_bits.push(!k_pad && (!q_pad || true));
                    }
                }
            }
            Some(MaskKind::Keep(Rc::from(keep_bits)))
        } else {
            None
        };

        let base_mark = s.checkpoint();
        for (li, lw) in self.layers.iter().enumerate() {
            let x_ln = scope_rmsnorm(&mut s, &h, Some(&lw.input_ln), eps)?;
            let q = scope_clippable_linear(&mut s, &x_ln, &lw.q_proj)?;
            let q = s.op(Op::Reshape { shape: Rc::from(vec![n_p, nh, hd]) }, &[&q])?;
            let q = scope_rmsnorm(&mut s, &q, Some(&lw.q_norm), eps)?;
            let q_split = s.op(Op::Reshape { shape: Rc::from(vec![n_p * nh * 2, spatial_dim]) }, &[&q])?;
            let q_h = s.op(Op::GetRows { ids: even_q.clone() }, &[&q_split])?;
            let q_h = s.op(Op::Reshape { shape: Rc::from(vec![n_p, nh, spatial_dim]) }, &[&q_h])?;
            let q_w = s.op(Op::GetRows { ids: odd_q.clone() }, &[&q_split])?;
            let q_w = s.op(Op::Reshape { shape: Rc::from(vec![n_p, nh, spatial_dim]) }, &[&q_w])?;
            let q_h = s.op(Op::RopeTable, &[&q_h, &cs_x])?;
            let q_w = s.op(Op::RopeTable, &[&q_w, &cs_y])?;
            let q = s.op(Op::Concat, &[&q_h, &q_w])?;

            let k = scope_clippable_linear(&mut s, &x_ln, &lw.k_proj)?;
            let k = s.op(Op::Reshape { shape: Rc::from(vec![n_p, nkv, hd]) }, &[&k])?;
            let k = scope_rmsnorm(&mut s, &k, Some(&lw.k_norm), eps)?;
            let k_split = s.op(Op::Reshape { shape: Rc::from(vec![n_p * nkv * 2, spatial_dim]) }, &[&k])?;
            let k_h = s.op(Op::GetRows { ids: even_k.clone() }, &[&k_split])?;
            let k_h = s.op(Op::Reshape { shape: Rc::from(vec![n_p, nkv, spatial_dim]) }, &[&k_h])?;
            let k_w = s.op(Op::GetRows { ids: odd_k.clone() }, &[&k_split])?;
            let k_w = s.op(Op::Reshape { shape: Rc::from(vec![n_p, nkv, spatial_dim]) }, &[&k_w])?;
            let k_h = s.op(Op::RopeTable, &[&k_h, &cs_x])?;
            let k_w = s.op(Op::RopeTable, &[&k_w, &cs_y])?;
            let k = s.op(Op::Concat, &[&k_h, &k_w])?;

            let v = scope_clippable_linear(&mut s, &x_ln, &lw.v_proj)?;
            let v = s.op(Op::Reshape { shape: Rc::from(vec![n_p, nkv, hd]) }, &[&v])?;
            let v = scope_rmsnorm(&mut s, &v, None, eps)?;

            let q3 = s.op(Op::Permute { perm: Rc::from(vec![1, 0, 2]) }, &[&q])?;
            let k3 = s.op(Op::Permute { perm: Rc::from(vec![1, 0, 2]) }, &[&k])?;
            let v3 = s.op(Op::Permute { perm: Rc::from(vec![1, 0, 2]) }, &[&v])?;
            let k_rep = scope_repeat_kv(&mut s, &k3, nkv, nh, n_p, hd)?;
            let v_rep = scope_repeat_kv(&mut s, &v3, nkv, nh, n_p, hd)?;

            let mut sc = s.op(Op::Bmm { ta: false, tb: true }, &[&q3, &k_rep])?;
            if let Some(ref mk) = attn_mask_kind {
                sc = s.op(Op::Mask { kind: mk.clone() }, &[&sc])?;
            }
            let pr = s.op(Op::SoftmaxSink, &[&sc])?;
            let out = s.op(Op::Bmm { ta: false, tb: false }, &[&pr, &v_rep])?;
            let out = s.op(Op::Permute { perm: Rc::from(vec![1, 0, 2]) }, &[&out])?;
            let out = s.op(Op::Reshape { shape: Rc::from(vec![n_p, nh * hd]) }, &[&out])?;

            let attn_out = scope_clippable_linear(&mut s, &out, &lw.o_proj)?;
            let attn_out = scope_rmsnorm(&mut s, &attn_out, Some(&lw.post_attn_ln), eps)?;
            h = s.op(Op::Add, &[&h, &attn_out])?;

            let m_in = scope_rmsnorm(&mut s, &h, Some(&lw.pre_ffn_ln), eps)?;
            let g = scope_clippable_linear(&mut s, &m_in, &lw.gate_proj)?;
            let g = scope_gelu_tanh(&mut s, &g)?;
            let u = scope_clippable_linear(&mut s, &m_in, &lw.up_proj)?;
            let gu = s.op(Op::Mul, &[&g, &u])?;
            let d = scope_clippable_linear(&mut s, &gu, &lw.down_proj)?;
            let d = scope_rmsnorm(&mut s, &d, Some(&lw.post_ffn_ln), eps)?;
            h = s.op(Op::Add, &[&h, &d])?;

            s.truncate_except(base_mark, &[h.id])?;
            if (li + 1) % 4 == 0 {
                s.flush()?;
            }
        }

        let mut h_host = s.download_f32(&h)?;
        // Zero padding patches
        for (p, &pad) in padding_mask.iter().enumerate() {
            if pad {
                h_host[p * h_dim..(p + 1) * h_dim].fill(0.0);
            }
        }
        // Spatial pooling + sqrt(h_dim) scale + strip padding soft tokens
        let valid_out = if output_length == n_p {
            let mut out = Vec::with_capacity(n_p * h_dim);
            let root = (h_dim as f32).sqrt();
            for (p, &pad) in padding_mask.iter().enumerate() {
                if !pad {
                    for j in 0..h_dim {
                        out.push(h_host[p * h_dim + j] * root);
                    }
                }
            }
            out
        } else {
            let k = ((n_p / output_length) as f64).sqrt().round() as usize;
            let k_sq = k * k;
            if k == 0 || k_sq * output_length != n_p {
                bail!("cannot pool vision patches {n_p} into output_length={output_length}");
            }
            let max_x = coords_xy.iter().map(|&(x, _)| x).max().unwrap_or(0).max(0) as usize + 1;
            let bins_x = (max_x / k).max(1);
            let mut pooled = vec![0.0f32; output_length * h_dim];
            let mut has_valid = vec![false; output_length];
            let inv_ksq = 1.0f32 / (k_sq as f32);
            let root = (h_dim as f32).sqrt();
            for (p, &(px, py)) in coords_xy.iter().enumerate() {
                if padding_mask[p] {
                    continue;
                }
                let bx = (px.max(0) as usize) / k;
                let by = (py.max(0) as usize) / k;
                let bin = (bx + bins_x * by).min(output_length - 1);
                has_valid[bin] = true;
                for j in 0..h_dim {
                    pooled[bin * h_dim + j] += h_host[p * h_dim + j] * inv_ksq;
                }
            }
            let mut stripped = Vec::with_capacity(output_length * h_dim);
            for (bin, &ok) in has_valid.iter().enumerate() {
                if ok {
                    for j in 0..h_dim {
                        stripped.push(pooled[bin * h_dim + j] * root);
                    }
                }
            }
            stripped
        };

        let n_soft = valid_out.len() / h_dim;
        if n_soft == 0 {
            bail!("vision encoder produced 0 valid soft tokens");
        }
        drop(s);
        let mut s2 = ctx.scope();
        let pooled_t = s2.input(&[n_soft, h_dim], &valid_out)?;
        let normed = scope_rmsnorm(&mut s2, &pooled_t, None, eps)?;
        let proj = s2.op(Op::Matmul { ta: false, tb: true }, &[&normed, &self.embed_proj])?;
        s2.download_f32(&proj)
    }
}

// ---------------------------------------------------------------------------
// Clean-room Gemma-4 Audio Conformer Encoder + Embedder
// ---------------------------------------------------------------------------

struct AudioFeedForwardWeights {
    pre_ln: Tensor,
    post_ln: Tensor,
    ffw1: ClippableLinear,
    ffw2: ClippableLinear,
}

struct AudioAttnWeights {
    q_proj: ClippableLinear,
    k_proj: ClippableLinear,
    v_proj: ClippableLinear,
    post: ClippableLinear,
    rel_k_proj: Tensor,
    q_scale_vec: Vec<f32>,
}

struct AudioLConvWeights {
    pre_ln: Tensor,
    conv_norm: Tensor,
    linear_start: ClippableLinear,
    linear_end: ClippableLinear,
    depthwise_conv: Tensor,
}

struct AudioConformerLayerWeights {
    ff1: AudioFeedForwardWeights,
    norm_pre_attn: Tensor,
    attn: AudioAttnWeights,
    norm_post_attn: Tensor,
    lconv: AudioLConvWeights,
    ff2: AudioFeedForwardWeights,
    norm_out: Tensor,
}

struct Gemma4AudioWeights {
    cfg: Gemma4AudioConfig,
    sub_l0_conv: Vec<f32>,
    sub_l0_norm: Vec<f32>,
    sub_l1_conv: Vec<f32>,
    sub_l1_norm: Vec<f32>,
    sub_input_proj: Tensor,
    layers: Vec<AudioConformerLayerWeights>,
    output_proj_w: Tensor,
    output_proj_b: Tensor,
    embed_proj: Tensor,
    rel_pos_table: Vec<f32>,
}

fn load_audio_ffw<D: Device>(
    ctx: &mut InferCtx<D>,
    archive: &MmapArchive,
    pfx: &str,
    h: usize,
    use_clipped: bool,
    use_f16: bool,
) -> Result<AudioFeedForwardWeights> {
    let (_, pre) = archive.read_f32(&format!("{pfx}.pre_layer_norm.weight"), Some(&[h]))?;
    let (_, post) = archive.read_f32(&format!("{pfx}.post_layer_norm.weight"), Some(&[h]))?;
    Ok(AudioFeedForwardWeights {
        pre_ln: ctx.upload_persist(&format!("{pfx}.pre_ln"), &[h], &pre)?,
        post_ln: ctx.upload_persist(&format!("{pfx}.post_ln"), &[h], &post)?,
        ffw1: load_clippable_linear(ctx, archive, &format!("{pfx}.ffw_layer_1"), h * 4, h, use_clipped, use_f16)?,
        ffw2: load_clippable_linear(ctx, archive, &format!("{pfx}.ffw_layer_2"), h, h * 4, use_clipped, use_f16)?,
    })
}

impl Gemma4AudioWeights {
    fn load<D: Device>(
        ctx: &mut InferCtx<D>,
        archive: &MmapArchive,
        cfg: &Gemma4AudioConfig,
        text_hidden: usize,
        use_f16: bool,
    ) -> Result<Self> {
        let h = cfg.hidden_size;
        let nh = cfg.num_attention_heads;
        let hd = cfg.head_dim;
        let c0 = cfg.subsampling_conv_channels[0];
        let c1 = cfg.subsampling_conv_channels[1];
        let proj_in_dim = (cfg.input_feat_size / 4) * c1;

        let (_, sub_l0_conv) = archive.read_f32(
            "model.audio_tower.subsample_conv_projection.layer0.conv.weight",
            Some(&[c0, 1, 3, 3]),
        )?;
        let (_, sub_l0_norm) = archive.read_f32(
            "model.audio_tower.subsample_conv_projection.layer0.norm.weight",
            Some(&[c0]),
        )?;
        let (_, sub_l1_conv) = archive.read_f32(
            "model.audio_tower.subsample_conv_projection.layer1.conv.weight",
            Some(&[c1, c0, 3, 3]),
        )?;
        let (_, sub_l1_norm) = archive.read_f32(
            "model.audio_tower.subsample_conv_projection.layer1.norm.weight",
            Some(&[c1]),
        )?;
        let (_, ip_w) = archive.read_f32(
            "model.audio_tower.subsample_conv_projection.input_proj_linear.weight",
            Some(&[h, proj_in_dim]),
        )?;
        let sub_input_proj = upload_weight_tensor(ctx, use_f16, "g4a.sub_proj", &[h, proj_in_dim], &ip_w)?;

        let q_base_scale = (hd as f64).powf(-0.5) / 2.0f64.ln();
        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for i in 0..cfg.num_hidden_layers {
            let pfx = format!("model.audio_tower.layers.{i}");
            let ff1 = load_audio_ffw(ctx, archive, &format!("{pfx}.feed_forward1"), h, cfg.use_clipped_linears, use_f16)?;
            let ff2 = load_audio_ffw(ctx, archive, &format!("{pfx}.feed_forward2"), h, cfg.use_clipped_linears, use_f16)?;
            let (_, npra) = archive.read_f32(&format!("{pfx}.norm_pre_attn.weight"), Some(&[h]))?;
            let (_, npoa) = archive.read_f32(&format!("{pfx}.norm_post_attn.weight"), Some(&[h]))?;
            let (_, nout) = archive.read_f32(&format!("{pfx}.norm_out.weight"), Some(&[h]))?;

            let ap = format!("{pfx}.self_attn");
            let (_, rel_k) = archive.read_f32(&format!("{ap}.relative_k_proj.weight"), Some(&[nh * hd, h]))?;
            let (_, pds) = archive.read_f32(&format!("{ap}.per_dim_scale"), Some(&[hd]))?;
            let q_scale_vec: Vec<f32> = pds
                .iter()
                .map(|&v| {
                    let sp = if v > 20.0 { v as f64 } else { (1.0 + (v as f64).exp()).ln() };
                    (q_base_scale * sp) as f32
                })
                .collect();

            let lp = format!("{pfx}.lconv1d");
            let (_, lpre) = archive.read_f32(&format!("{lp}.pre_layer_norm.weight"), Some(&[h]))?;
            let (_, lcn) = archive.read_f32(&format!("{lp}.conv_norm.weight"), Some(&[h]))?;
            let (_, dw_rev) = archive.read_f32(
                &format!("{lp}.depthwise_conv1d.weight"),
                Some(&[h, 1, cfg.conv_kernel_size]),
            )?;
            let dw_conv = ctx.upload_persist(&format!("{lp}.dw"), &[h, cfg.conv_kernel_size], &dw_rev)?;

            layers.push(AudioConformerLayerWeights {
                ff1,
                norm_pre_attn: ctx.upload_persist(&format!("{pfx}.npra"), &[h], &npra)?,
                attn: AudioAttnWeights {
                    q_proj: load_clippable_linear(ctx, archive, &format!("{ap}.q_proj"), nh * hd, h, cfg.use_clipped_linears, use_f16)?,
                    k_proj: load_clippable_linear(ctx, archive, &format!("{ap}.k_proj"), nh * hd, h, cfg.use_clipped_linears, use_f16)?,
                    v_proj: load_clippable_linear(ctx, archive, &format!("{ap}.v_proj"), nh * hd, h, cfg.use_clipped_linears, use_f16)?,
                    post: load_clippable_linear(ctx, archive, &format!("{ap}.post"), h, nh * hd, cfg.use_clipped_linears, use_f16)?,
                    rel_k_proj: upload_weight_tensor(ctx, use_f16, &format!("{ap}.rel_k"), &[nh * hd, h], &rel_k)?,
                    q_scale_vec,
                },
                norm_post_attn: ctx.upload_persist(&format!("{pfx}.npoa"), &[h], &npoa)?,
                lconv: AudioLConvWeights {
                    pre_ln: ctx.upload_persist(&format!("{lp}.pre"), &[h], &lpre)?,
                    conv_norm: ctx.upload_persist(&format!("{lp}.cn"), &[h], &lcn)?,
                    linear_start: load_clippable_linear(ctx, archive, &format!("{lp}.linear_start"), h * 2, h, cfg.use_clipped_linears, use_f16)?,
                    linear_end: load_clippable_linear(ctx, archive, &format!("{lp}.linear_end"), h, h, cfg.use_clipped_linears, use_f16)?,
                    depthwise_conv: dw_conv,
                },
                ff2,
                norm_out: ctx.upload_persist(&format!("{pfx}.nout"), &[h], &nout)?,
            });
        }

        let out_d = cfg.output_proj_dims;
        let (_, op_w) = archive.read_f32("model.audio_tower.output_proj.weight", Some(&[out_d, h]))?;
        let (_, op_b) = archive.read_f32("model.audio_tower.output_proj.bias", Some(&[out_d]))?;
        let (_, ea_w) = archive.read_f32(
            "model.embed_audio.embedding_projection.weight",
            Some(&[text_hidden, out_d]),
        )?;

        // Relative positional encoding table [context_size // 2 + 1, h]
        let ctx_size = cfg.attention_chunk_size + cfg.attention_context_left - 1 + cfg.attention_context_right;
        let rel_len = ctx_size / 2 + 1;
        let half_h = h / 2;
        let log_inc = (10000.0f64).ln() / ((half_h.saturating_sub(1)).max(1) as f64);
        let inv_times: Vec<f64> = (0..half_h).map(|j| (-log_inc * (j as f64)).exp()).collect();
        let mut rel_pos_table = Vec::with_capacity(rel_len * h);
        for p in (0..=(ctx_size / 2) as isize).rev() {
            let pf = p as f64;
            for &inv in &inv_times {
                rel_pos_table.push((pf * inv).sin() as f32);
            }
            for &inv in &inv_times {
                rel_pos_table.push((pf * inv).cos() as f32);
            }
        }

        let output_proj_w = upload_weight_tensor(ctx, use_f16, "g4a.out_w", &[out_d, h], &op_w)?;
        let output_proj_b = ctx.upload_persist("g4a.out_b", &[out_d], &op_b)?;
        let embed_proj = upload_weight_tensor(ctx, use_f16, "g4a.embed_w", &[text_hidden, out_d], &ea_w)?;

        Ok(Self {
            cfg: cfg.clone(),
            sub_l0_conv,
            sub_l0_norm,
            sub_l1_conv,
            sub_l1_norm,
            sub_input_proj,
            layers,
            output_proj_w,
            output_proj_b,
            embed_proj,
            rel_pos_table,
        })
    }

    fn subsample_conv_2d(
        input: &[f32],
        c_in: usize,
        h_in: usize,
        w_in: usize,
        conv_w: &[f32],
        c_out: usize,
        norm_w: &[f32],
        eps: f64,
    ) -> (Vec<f32>, usize, usize) {
        let h_out = (h_in + 1) / 2;
        let w_out = (w_in + 1) / 2;
        let mut conv_out = vec![0.0f32; c_out * h_out * w_out];
        for oc in 0..c_out {
            let oc_base = oc * c_in * 9;
            for oy in 0..h_out {
                let iy0 = oy * 2;
                for ox in 0..w_out {
                    let ix0 = ox * 2;
                    let mut sum = 0.0f32;
                    for ic in 0..c_in {
                        let kbase = oc_base + ic * 9;
                        let ibase = ic * h_in * w_in;
                        for ky in 0..3isize {
                            let iy = iy0 as isize + ky - 1;
                            if iy < 0 || iy >= h_in as isize {
                                continue;
                            }
                            let row = ibase + (iy as usize) * w_in;
                            for kx in 0..3isize {
                                let ix = ix0 as isize + kx - 1;
                                if ix < 0 || ix >= w_in as isize {
                                    continue;
                                }
                                sum += input[row + (ix as usize)] * conv_w[kbase + (ky as usize) * 3 + (kx as usize)];
                            }
                        }
                    }
                    conv_out[(oc * h_out + oy) * w_out + ox] = sum;
                }
            }
        }
        // Per-pixel LayerNorm over channel dim (`bias=False`) + ReLU
        let mut out = vec![0.0f32; c_out * h_out * w_out];
        for oy in 0..h_out {
            for ox in 0..w_out {
                let mut mean = 0.0f64;
                for oc in 0..c_out {
                    mean += conv_out[(oc * h_out + oy) * w_out + ox] as f64;
                }
                mean /= c_out as f64;
                let mut var = 0.0f64;
                for oc in 0..c_out {
                    let d = conv_out[(oc * h_out + oy) * w_out + ox] as f64 - mean;
                    var += d * d;
                }
                var /= c_out as f64;
                let inv_std = 1.0 / (var + eps).sqrt();
                for oc in 0..c_out {
                    let idx = (oc * h_out + oy) * w_out + ox;
                    let n = ((conv_out[idx] as f64 - mean) * inv_std) * (norm_w[oc] as f64);
                    out[idx] = (n as f32).max(0.0);
                }
            }
        }
        (out, h_out, w_out)
    }

    fn forward_mel<D: Device>(&self, ctx: &mut InferCtx<D>, mel: &PreparedMel) -> Result<Vec<f32>> {
        if mel.n_frames == 0 || mel.valid_mask.len() != mel.n_frames {
            bail!("invalid audio mel dimensions");
        }
        let h = self.cfg.hidden_size;
        let nh = self.cfg.num_attention_heads;
        let hd = self.cfg.head_dim;
        let c0 = self.cfg.subsampling_conv_channels[0];
        let c1 = self.cfg.subsampling_conv_channels[1];
        let eps = self.cfg.rms_norm_eps;
        let feat = mel.n_mels;

        // Zero masked input frames
        let mut x0 = mel.features.clone();
        for (t, &valid) in mel.valid_mask.iter().enumerate() {
            if !valid {
                x0[t * feat..(t + 1) * feat].fill(0.0);
            }
        }
        let (mut x1, t1, f1) = Self::subsample_conv_2d(
            &x0,
            1,
            mel.n_frames,
            feat,
            &self.sub_l0_conv,
            c0,
            &self.sub_l0_norm,
            eps,
        );
        let mask1: Vec<bool> = mel.valid_mask.iter().step_by(2).copied().collect();
        for c in 0..c0 {
            for (t, &valid) in mask1.iter().enumerate() {
                if !valid {
                    let off = (c * t1 + t) * f1;
                    x1[off..off + f1].fill(0.0);
                }
            }
        }
        let (x2, t2, f2) = Self::subsample_conv_2d(
            &x1,
            c0,
            t1,
            f1,
            &self.sub_l1_conv,
            c1,
            &self.sub_l1_norm,
            eps,
        );
        let mask2: Vec<bool> = mask1.iter().step_by(2).copied().collect();
        let valid_tokens = mask2.iter().filter(|&&b| b).count();
        if valid_tokens == 0 {
            bail!("audio clip produced 0 valid subsampled frames");
        }

        // Permute [c1, t2, f2] -> [t2, f2, c1] -> [t2, f2 * c1]
        let mut flat_sub = vec![0.0f32; t2 * f2 * c1];
        for t in 0..t2 {
            for f in 0..f2 {
                for c in 0..c1 {
                    flat_sub[(t * f2 + f) * c1 + c] = x2[(c * t2 + t) * f2 + f];
                }
            }
        }

        let grad_clip = self.cfg.gradient_clipping.min(f32::MAX as f64);
        let clamp_grad = |v: f32| -> f32 { v.clamp(-(grad_clip as f32), grad_clip as f32) };
        let k_scale = (1.0 + std::f64::consts::E).ln() / 2.0f64.ln();
        let chunk = self.cfg.attention_chunk_size;
        let left_h = self.cfg.attention_context_left - 1;
        let right_h = self.cfg.attention_context_right;
        let ctx_size = chunk + left_h + right_h;
        let rel_len = self.rel_pos_table.len() / h;
        let softcap = self.cfg.attention_logit_cap;
        let n_blocks = t2.div_ceil(chunk);

        let run_ffw = |s: &mut InferScope<'_, D>, x: &Tensor, ffw: &AudioFeedForwardWeights| -> Result<Tensor> {
            let xn = scope_rmsnorm(s, x, Some(&ffw.pre_ln), eps)?;
            let g = scope_clippable_linear(s, &xn, &ffw.ffw1)?;
            let g = s.op(Op::Silu, &[&g])?;
            let g = scope_clippable_linear(s, &g, &ffw.ffw2)?;
            let g = scope_rmsnorm(s, &g, Some(&ffw.post_ln), eps)?;
            let g = s.op(Op::Scale(self.cfg.residual_weight), &[&g])?;
            s.op(Op::Add, &[x, &g])
        };

        let mut h_host = {
            let mut s = ctx.scope();
            let sub_in = s.input(&[t2, f2 * c1], &flat_sub)?;
            let proj = s.op(Op::Matmul { ta: false, tb: true }, &[&sub_in, &self.sub_input_proj])?;
            s.download_f32(&proj)?
        };

        for lw in &self.layers {
            for v in &mut h_host {
                *v = clamp_grad(*v);
            }
            // FF1 + pre_attn_norm + Q/K/V + relative_k_proj on device
            let (mut x_res, q_raw, k_raw, v_raw, rel_k) = {
                let mut s = ctx.scope();
                let x = s.input(&[t2, h], &h_host)?;
                let x = run_ffw(&mut s, &x, &lw.ff1)?;
                let x_ln = scope_rmsnorm(&mut s, &x, Some(&lw.norm_pre_attn), eps)?;
                let q = scope_clippable_linear(&mut s, &x_ln, &lw.attn.q_proj)?;
                let k = scope_clippable_linear(&mut s, &x_ln, &lw.attn.k_proj)?;
                let v = scope_clippable_linear(&mut s, &x_ln, &lw.attn.v_proj)?;
                let r_tab = s.input(&[rel_len, h], &self.rel_pos_table)?;
                let rk = s.op(Op::Matmul { ta: false, tb: true }, &[&r_tab, &lw.attn.rel_k_proj])?;
                (
                    s.download_f32(&x)?,
                    s.download_f32(&q)?,
                    s.download_f32(&k)?,
                    s.download_f32(&v)?,
                    s.download_f32(&rk)?,
                )
            };
            for v in &mut x_res {
                *v = clamp_grad(*v);
            }

            // Chunked local attention + relative shift + softcap=50.0 + masking
            let mut attn_host = vec![0.0f32; t2 * nh * hd];
            let mut logits = vec![0.0f64; ctx_size];
            for b in 0..n_blocks {
                for qi in 0..chunk {
                    let q_t = b * chunk + qi;
                    if q_t >= t2 {
                        break;
                    }
                    let k_start_signed = (b * chunk) as isize - left_h as isize;
                    for head in 0..nh {
                        let q_off = (q_t * nh + head) * hd;
                        // Position scores via causal/left-window mask and _rel_shift indexing:
                        // `rel_pos_table` stores p = (rel_len-1)..=0, so `k_t == q_t` maps to `r_idx = rel_len - 1`
                        // and past key `k_t = q_t - d` maps to `r_idx = (rel_len - 1) - d`.
                        for c_idx in 0..ctx_size {
                            let k_t_signed = k_start_signed + c_idx as isize;
                            let dist = q_t as isize - k_t_signed;
                            let left_ok = dist >= 0 && dist < (left_h as isize);
                            let right_ok = dist < 0 && (-dist) < (right_h as isize);
                            if k_t_signed < 0
                                || k_t_signed >= t2 as isize
                                || !mask2[k_t_signed as usize]
                                || !(left_ok || right_ok)
                            {
                                logits[c_idx] = -1e9;
                                continue;
                            }
                            let k_t = k_t_signed as usize;
                            let k_off = (k_t * nh + head) * hd;
                            let mut ac = 0.0f64;
                            for d in 0..hd {
                                let q_scaled = (q_raw[q_off + d] as f64) * (lw.attn.q_scale_vec[d] as f64);
                                let k_scaled = (k_raw[k_off + d] as f64) * k_scale;
                                ac += q_scaled * k_scaled;
                            }
                            let pos_idx = (rel_len - 1) as isize + (k_t_signed - q_t as isize);
                            let bd = if pos_idx >= 0 && (pos_idx as usize) < rel_len {
                                let r_idx = pos_idx as usize;
                                let r_off = (r_idx * nh + head) * hd;
                                let mut s_bd = 0.0f64;
                                for d in 0..hd {
                                    let q_scaled = (q_raw[q_off + d] as f64) * (lw.attn.q_scale_vec[d] as f64);
                                    s_bd += q_scaled * (rel_k[r_off + d] as f64);
                                }
                                s_bd
                            } else {
                                0.0
                            };
                            let w = softcap * ((ac + bd) / softcap).tanh();
                            logits[c_idx] = w;
                        }
                        let max_l = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                        let mut sum_e = 0.0f64;
                        for v in &mut logits {
                            *v = (*v - max_l).exp();
                            sum_e += *v;
                        }
                        let inv_s = if sum_e > 0.0 { 1.0 / sum_e } else { 0.0 };
                        for c_idx in 0..ctx_size {
                            let k_t_signed = k_start_signed + c_idx as isize;
                            let dist = q_t as isize - k_t_signed;
                            let left_ok = dist >= 0 && dist < (left_h as isize);
                            let right_ok = dist < 0 && (-dist) < (right_h as isize);
                            if k_t_signed < 0
                                || k_t_signed >= t2 as isize
                                || !mask2[k_t_signed as usize]
                                || !(left_ok || right_ok)
                            {
                                continue;
                            }
                            let pr = logits[c_idx] * inv_s;
                            let v_off = (k_t_signed as usize * nh + head) * hd;
                            for d in 0..hd {
                                attn_host[q_off + d] += (pr * (v_raw[v_off + d] as f64)) as f32;
                            }
                        }
                    }
                }
            }

            // post_proj + norm_post_attn + residual + lconv1d + ff2 + norm_out on device
            let mut s = ctx.scope();
            let res_t = s.input(&[t2, h], &x_res)?;
            let attn_t = s.input(&[t2, h], &attn_host)?;
            let attn_p = scope_clippable_linear(&mut s, &attn_t, &lw.attn.post)?;
            let attn_p = scope_rmsnorm(&mut s, &attn_p, Some(&lw.norm_post_attn), eps)?;
            let h_mid = s.op(Op::Add, &[&res_t, &attn_p])?;

            // lconv1d: pre_ln -> linear_start -> GLU -> ConvShort -> conv_norm -> SiLU -> linear_end + res
            let lc_in = scope_rmsnorm(&mut s, &h_mid, Some(&lw.lconv.pre_ln), eps)?;
            let lc_st = scope_clippable_linear(&mut s, &lc_in, &lw.lconv.linear_start)?;
            let st_split = s.op(Op::Reshape { shape: Rc::from(vec![t2 * 2, h]) }, &[&lc_st])?;
            let even_l: Rc<[u32]> = Rc::from((0..t2).map(|r| (r * 2) as u32).collect::<Vec<_>>());
            let odd_l: Rc<[u32]> = Rc::from((0..t2).map(|r| (r * 2 + 1) as u32).collect::<Vec<_>>());
            let ga = s.op(Op::GetRows { ids: even_l }, &[&st_split])?;
            let gb = s.op(Op::GetRows { ids: odd_l }, &[&st_split])?;
            let gb_sig = s.op(Op::Sigmoid, &[&gb])?;
            let glu = s.op(Op::Mul, &[&ga, &gb_sig])?;
            let conv_y = s.op(Op::ConvShort, &[&glu, &lw.lconv.depthwise_conv])?;
            let conv_y = scope_rmsnorm(&mut s, &conv_y, Some(&lw.lconv.conv_norm), eps)?;
            let conv_y = s.op(Op::Silu, &[&conv_y])?;
            let lc_end = scope_clippable_linear(&mut s, &conv_y, &lw.lconv.linear_end)?;
            let h_lc = s.op(Op::Add, &[&h_mid, &lc_end])?;

            let h_f2 = run_ffw(&mut s, &h_lc, &lw.ff2)?;
            let h_out = scope_rmsnorm(&mut s, &h_f2, Some(&lw.norm_out), eps)?;
            h_host = s.download_f32(&h_out)?;
        }

        // output_proj + strip masked positions + embed_audio (unscaled RMSNorm + linear)
        let mut s = ctx.scope();
        let enc_t = s.input(&[t2, h], &h_host)?;
        let out_p = s.op(Op::Matmul { ta: false, tb: true }, &[&enc_t, &self.output_proj_w])?;
        let out_p = s.op(Op::Add, &[&out_p, &self.output_proj_b])?;
        let keep_idx: Rc<[u32]> = Rc::from(
            mask2
                .iter()
                .enumerate()
                .filter_map(|(idx, &ok)| if ok { Some(idx as u32) } else { None })
                .collect::<Vec<_>>(),
        );
        let valid_out = s.op(Op::GetRows { ids: keep_idx }, &[&out_p])?;
        let normed = scope_rmsnorm(&mut s, &valid_out, None, eps)?;
        let emb = s.op(Op::Matmul { ta: false, tb: true }, &[&normed, &self.embed_proj])?;
        s.download_f32(&emb)
    }
}

/// Scatter slice of encoded multimodal soft embeddings inserted into a prompt sequence.
#[derive(Clone, Debug)]
pub struct MediaEmbedSpan {
    pub start_pos: usize,
    pub count: usize,
    pub embeds: Vec<f32>,
}

/// Zero-grad Gemma-4-E2B inference trunk backed by any `core::Device`.
pub struct Gemma4Infer<D: Device> {
    pub cfg: Gemma4TextConfig,
    dtype_name: String,
    layers: Vec<Gemma4LayerWeights>,
    ple_proj_lower: Option<Tensor>,
    ple_proj_upper: Option<Tensor>,
    ple_proj_norm: Option<Tensor>,
    final_norm: Tensor,
    lora_choice: Option<Gemma4InferLora>,
    upper_tanh_g_res: Option<Tensor>,
    vision: Option<Gemma4VisionWeights>,
    audio: Option<Gemma4AudioWeights>,
    rope_slide_cs: Vec<f32>,
    rope_full_cs: Vec<f32>,
    last_slide_src: Option<usize>,
    last_full_src: Option<usize>,
    _marker: std::marker::PhantomData<D>,
}

fn scope_gelu_tanh<D: Device>(s: &mut InferScope<'_, D>, x: &Tensor) -> Result<Tensor> {
    let x2 = s.op(Op::Mul, &[x, x])?;
    let x3 = s.op(Op::Mul, &[&x2, x])?;
    let t1 = s.op(Op::Scale(GELU_TANH_C1), &[x])?;
    let t3 = s.op(Op::Scale(GELU_TANH_C3), &[&x3])?;
    let u = s.op(Op::Add, &[&t1, &t3])?;
    let sig = s.op(Op::Sigmoid, &[&u])?;
    s.op(Op::Mul, &[x, &sig])
}

fn scope_rmsnorm<D: Device>(
    s: &mut InferScope<'_, D>,
    x: &Tensor,
    w: Option<&Tensor>,
    eps: f64,
) -> Result<Tensor> {
    let n = s.op(Op::RmsNorm { eps }, &[x])?;
    match w {
        Some(wt) => s.op(Op::Mul, &[&n, wt]),
        None => Ok(n),
    }
}

fn scope_linear_lora<D: Device>(
    s: &mut InferScope<'_, D>,
    x: &Tensor,
    w: &Tensor,
    lora: Option<&Gemma4InferLora>,
    layer_idx: usize,
    mod_name: &'static str,
) -> Result<Tensor> {
    let base = s.op(Op::Matmul { ta: false, tb: true }, &[x, w])?;
    let Some(lb) = lora.filter(|b| b.active) else {
        return Ok(base);
    };
    let Some((a, b)) = lb.pairs.get(&(layer_idx, mod_name)) else {
        return Ok(base);
    };
    let xa = s.op(Op::Matmul { ta: false, tb: true }, &[x, a])?;
    let xab = s.op(Op::Matmul { ta: false, tb: true }, &[&xa, b])?;
    let scaled = s.op(Op::Scale(lb.scale), &[&xab])?;
    s.op(Op::Add, &[&base, &scaled])
}

fn scope_repeat_kv<D: Device>(
    s: &mut InferScope<'_, D>,
    kv: &Tensor,
    n_kv: usize,
    n_heads: usize,
    t: usize,
    hd: usize,
) -> Result<Tensor> {
    if n_kv == n_heads {
        return Ok(kv.clone());
    }
    let rep = n_heads / n_kv;
    let flat = s.op(Op::Reshape { shape: Rc::from(vec![n_kv, t * hd]) }, &[kv])?;
    let mut ids = Vec::with_capacity(n_heads);
    for kh in 0..n_kv {
        for _ in 0..rep {
            ids.push(kh as u32);
        }
    }
    let gathered = s.op(Op::GetRows { ids: Rc::from(ids) }, &[&flat])?;
    s.op(Op::Reshape { shape: Rc::from(vec![n_heads, t, hd]) }, &[&gathered])
}

impl<D: Device> Gemma4Infer<D> {
    pub fn load(ctx: &mut InferCtx<D>, bundle: &NanoBundle) -> Result<Self> {
        let force_f32 = std::env::var("INCUBATOR_GEMMA4_F32_WEIGHTS")
            .ok()
            .as_deref()
            == Some("1");
        Self::load_with_f16(ctx, bundle, !force_f32)
    }

    pub fn load_with_f16(ctx: &mut InferCtx<D>, bundle: &NanoBundle, use_f16: bool) -> Result<Self> {
        let cfg = bundle
            .config
            .gemma4
            .clone()
            .ok_or_else(|| anyhow::anyhow!("Gemma4Infer::load called on non-Gemma4 bundle"))?;
        cfg.validate()?;

        let mut upload = |name: &str, shape: &[usize], data: &[f32]| -> Result<Tensor> {
            if use_f16 && shape.len() == 2 {
                ctx.upload_persist_f16_from_f32(name, shape, data)
            } else {
                ctx.upload_persist(name, shape, data)
            }
        };
        let (ple_proj_lower, ple_proj_upper, ple_proj_norm) =
            load_split_ple_proj(&cfg, &bundle.model, &mut upload)?;
        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for i in 0..cfg.num_hidden_layers {
            layers.push(load_layer_weights(&cfg, &bundle.model, i, &mut upload)?);
        }
        let (_, fn_data) = bundle
            .model
            .read_f32(&format!("{GEMMA4_PREFIX}norm.weight"), Some(&[cfg.hidden_size]))?;
        let final_norm = ctx.upload_persist("g4.final_norm", &[cfg.hidden_size], &fn_data)?;

        let lora_choice = if bundle.config.has_active_head("lora_choice") {
            load_gemma4_infer_lora(ctx, &bundle.model, &cfg)?
        } else {
            None
        };

        let upper_tanh_g_res = if let Some(key) = ["upper_loop.g_res", "upper_loop.g_res.weight"]
            .into_iter()
            .find(|k| bundle.model.contains(k))
        {
            let (_, vals) = bundle.model.read_f32(key, None)?;
            let tanh_vals: Vec<f32> = if vals.len() == 1 {
                vec![vals[0].tanh(); cfg.hidden_size]
            } else if vals.len() == cfg.hidden_size {
                vals.iter().map(|v| v.tanh()).collect()
            } else {
                bail!("unexpected {key} len {} (expected 1 or {})", vals.len(), cfg.hidden_size);
            };
            Some(ctx.upload_persist("g4.upper_tanh_g_res", &[cfg.hidden_size], &tanh_vals)?)
        } else {
            None
        };

        let vision = if let Some(ref vc) = cfg.vision_config {
            if bundle.model.contains("model.vision_tower.patch_embedder.input_proj.weight") {
                Some(Gemma4VisionWeights::load(ctx, &bundle.model, vc, cfg.hidden_size, use_f16)?)
            } else {
                None
            }
        } else {
            None
        };

        let audio = if let Some(ref ac) = cfg.audio_config {
            if bundle.model.contains("model.audio_tower.output_proj.weight") {
                Some(Gemma4AudioWeights::load(ctx, &bundle.model, ac, cfg.hidden_size, use_f16)?)
            } else {
                None
            }
        } else {
            None
        };

        let rope_slide_cs = build_rope_cs(cfg.max_seq, cfg.head_dim, cfg.sliding_rope_theta, 1.0);
        let rope_full_cs = build_rope_cs(
            cfg.max_seq,
            cfg.global_head_dim,
            cfg.full_rope_theta,
            cfg.full_partial_rotary_factor,
        );
        let last_slide_src = cfg.last_kv_source_layer(false);
        let last_full_src = cfg.last_kv_source_layer(true);

        Ok(Self {
            cfg,
            dtype_name: bundle.config.trunk.dtype.clone(),
            layers,
            ple_proj_lower,
            ple_proj_upper,
            ple_proj_norm,
            final_norm,
            lora_choice,
            upper_tanh_g_res,
            vision,
            audio,
            rope_slide_cs,
            rope_full_cs,
            last_slide_src,
            last_full_src,
            _marker: std::marker::PhantomData,
        })
    }

    pub fn choice_lora_open(&self) -> bool {
        self.lora_choice.as_ref().is_some_and(|b| b.active)
    }

    pub fn has_vision(&self) -> bool {
        self.vision.is_some()
    }

    pub fn has_audio(&self) -> bool {
        self.audio.is_some()
    }

    pub fn upper_loop_max_passes(&self) -> usize {
        self.cfg.upper_loop.as_ref().map(|u| u.max_passes).unwrap_or(1)
    }

    pub fn upper_loop_default_passes(&self) -> usize {
        self.cfg.upper_loop.as_ref().map(|u| u.default_passes).unwrap_or(1)
    }

    pub fn resolve_loop_passes(&self, req: Option<usize>) -> Result<usize> {
        if let Some(ref ul) = self.cfg.upper_loop {
            ul.resolve_passes(req)
        } else {
            match req {
                None | Some(1) => Ok(1),
                Some(p) => bail!(
                    "requested loop_passes={p} outside allowed range 1..=1 (bundle has no upper_loop)"
                ),
            }
        }
    }

    /// Encode an image into projected Gemma-4 language-space soft tokens `[n_soft * hidden_size]`.
    pub fn encode_image_tokens(
        &self,
        ctx: &mut InferCtx<D>,
        img: &DecodedImage,
        soft_budget_override: Option<usize>,
    ) -> Result<(usize, Vec<f32>)> {
        let vw = self
            .vision
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("vision encoder weights not loaded in this bundle"))?;
        let prep = preprocess_image_to_patches(img, &vw.cfg, soft_budget_override)?;
        let embeds = vw.forward_patches(
            ctx,
            &prep.patches,
            &prep.coords_xy,
            &prep.padding_mask,
            prep.target_soft_tokens,
        )?;
        let n_soft = embeds.len() / self.cfg.hidden_size;
        Ok((n_soft, embeds))
    }

    /// Encode padded/custom vision patches directly (testing & zero-pad verification helper).
    pub fn encode_vision_patches(
        &self,
        ctx: &mut InferCtx<D>,
        patches: &[f32],
        coords_xy: &[(i32, i32)],
        padding_mask: &[bool],
        output_length: usize,
    ) -> Result<(usize, Vec<f32>)> {
        let vw = self
            .vision
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("vision encoder weights not loaded in this bundle"))?;
        let embeds = vw.forward_patches(ctx, patches, coords_xy, padding_mask, output_length)?;
        let n_soft = embeds.len() / self.cfg.hidden_size;
        Ok((n_soft, embeds))
    }

    /// Encode 16 kHz mono audio into projected Gemma-4 language-space soft tokens `[n_soft * hidden_size]`.
    pub fn encode_audio_tokens(
        &self,
        ctx: &mut InferCtx<D>,
        audio: &DecodedAudio,
    ) -> Result<(usize, Vec<f32>)> {
        let aw = self
            .audio
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("audio encoder weights not loaded in this bundle"))?;
        let mel = compute_log_mel_128(&audio.samples_16k, &aw.cfg)?;
        let embeds = aw.forward_mel(ctx, &mel)?;
        let n_soft = embeds.len() / self.cfg.hidden_size;
        Ok((n_soft, embeds))
    }

    /// Encode precomputed mel features with explicit validity mask.
    pub fn encode_audio_mel(
        &self,
        ctx: &mut InferCtx<D>,
        mel: &PreparedMel,
    ) -> Result<(usize, Vec<f32>)> {
        let aw = self
            .audio
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("audio encoder weights not loaded in this bundle"))?;
        let embeds = aw.forward_mel(ctx, mel)?;
        let n_soft = embeds.len() / self.cfg.hidden_size;
        Ok((n_soft, embeds))
    }

    #[allow(clippy::too_many_arguments)]
    fn run_single_layer(
        &self,
        s: &mut InferScope<'_, D>,
        i: usize,
        lw: &Gemma4LayerWeights,
        h_in: Tensor,
        t: usize,
        last_only: bool,
        lora: Option<&Gemma4InferLora>,
        ple_lower: Option<&Tensor>,
        ple_upper: Option<&Tensor>,
        cs_slide_full: &Tensor,
        cs_full_full: &Tensor,
        cs_slide_last: Option<&Tensor>,
        cs_full_last: Option<&Tensor>,
        shared_slide_kv: &mut Option<(Tensor, Tensor)>,
        shared_full_kv: &mut Option<(Tensor, Tensor)>,
    ) -> Result<Tensor> {
        let n_heads = self.cfg.num_attention_heads;
        let n_kv = self.cfg.num_key_value_heads;
        let eps = self.cfg.rms_norm_eps;
        let ple_d = self.cfg.hidden_size_per_layer_input;
        let first_shared = self.cfg.first_kv_shared_layer_idx();
        let n_upper = self.cfg.num_hidden_layers - first_shared;

        let mut h = h_in;
        let t_q = h.shape[0];
        let hd = lw.head_dim;

        // 1. Self-Attention
        let x_ln = scope_rmsnorm(s, &h, Some(&lw.input_ln), eps)?;
        let q = scope_linear_lora(s, &x_ln, &lw.q_proj, lora, i, "q")?;
        let q = s.op(Op::Reshape { shape: Rc::from(vec![t_q, n_heads, hd]) }, &[&q])?;
        let q = scope_rmsnorm(s, &q, Some(&lw.q_norm), eps)?;
        let cs_q = if lw.is_kv_shared && last_only {
            if lw.is_full {
                cs_full_last.unwrap()
            } else {
                cs_slide_last.unwrap()
            }
        } else if lw.is_full {
            cs_full_full
        } else {
            cs_slide_full
        };
        let q = s.op(Op::RopeTable, &[&q, cs_q])?;

        let (k_use, v_use) = if lw.is_kv_shared {
            if lw.is_full {
                shared_full_kv.as_ref().expect("shared_full_kv").clone()
            } else {
                shared_slide_kv.as_ref().expect("shared_slide_kv").clone()
            }
        } else {
            let kp = lw.k_proj.as_ref().expect("k_proj");
            let vp = lw.v_proj.as_ref().expect("v_proj");
            let kn = lw.k_norm.as_ref().expect("k_norm");
            let k = scope_linear_lora(s, &x_ln, kp, lora, i, "k")?;
            let k = s.op(Op::Reshape { shape: Rc::from(vec![t_q, n_kv, hd]) }, &[&k])?;
            let k = scope_rmsnorm(s, &k, Some(kn), eps)?;
            let k = s.op(Op::RopeTable, &[&k, cs_q])?;
            let v = scope_linear_lora(s, &x_ln, vp, lora, i, "v")?;
            let v = s.op(Op::Reshape { shape: Rc::from(vec![t_q, n_kv, hd]) }, &[&v])?;
            let v = scope_rmsnorm(s, &v, None, eps)?;

            let (k_store, v_store) = if n_kv == 1 {
                let k2 = s.op(Op::Reshape { shape: Rc::from(vec![t_q, hd]) }, &[&k])?;
                let v2 = s.op(Op::Reshape { shape: Rc::from(vec![t_q, hd]) }, &[&v])?;
                (k2, v2)
            } else {
                let k3 = s.op(Op::Permute { perm: Rc::from(vec![1, 0, 2]) }, &[&k])?;
                let v3 = s.op(Op::Permute { perm: Rc::from(vec![1, 0, 2]) }, &[&v])?;
                (k3, v3)
            };
            if self.last_slide_src == Some(i) {
                *shared_slide_kv = Some((k_store.clone(), v_store.clone()));
            }
            if self.last_full_src == Some(i) {
                *shared_full_kv = Some((k_store.clone(), v_store.clone()));
            }
            (k_store, v_store)
        };

        // Attention (`scaling = 1.0`, NO 1/sqrt(hd)!)
        let attn = if n_kv == 1 {
            let t_k = k_use.shape[0];
            if t_q == 1 {
                let q2 = s.op(Op::Reshape { shape: Rc::from(vec![n_heads, hd]) }, &[&q])?;
                let sc = s.op(Op::Matmul { ta: false, tb: true }, &[&q2, &k_use])?;
                let pr = s.op(Op::SoftmaxSink, &[&sc])?;
                let out = s.op(Op::Matmul { ta: false, tb: false }, &[&pr, &v_use])?;
                s.op(Op::Reshape { shape: Rc::from(vec![1, n_heads * hd]) }, &[&out])?
            } else {
                let q2 = s.op(Op::Reshape { shape: Rc::from(vec![t_q * n_heads, hd]) }, &[&q])?;
                let sc = s.op(Op::Matmul { ta: false, tb: true }, &[&q2, &k_use])?;
                let sc = s.op(Op::Reshape { shape: Rc::from(vec![t_q, n_heads, t_k]) }, &[&sc])?;
                let sc = s.op(Op::Permute { perm: Rc::from(vec![1, 0, 2]) }, &[&sc])?;
                let mask = if lw.is_full {
                    MaskKind::Causal { offset: 0 }
                } else {
                    MaskKind::Sliding { window: self.cfg.sliding_window, offset: 0 }
                };
                let sc = s.op(Op::Mask { kind: mask }, &[&sc])?;
                let pr = s.op(Op::SoftmaxSink, &[&sc])?;
                let pr = s.op(Op::Permute { perm: Rc::from(vec![1, 0, 2]) }, &[&pr])?;
                let pr2 = s.op(Op::Reshape { shape: Rc::from(vec![t_q * n_heads, t_k]) }, &[&pr])?;
                let out = s.op(Op::Matmul { ta: false, tb: false }, &[&pr2, &v_use])?;
                s.op(Op::Reshape { shape: Rc::from(vec![t_q, n_heads * hd]) }, &[&out])?
            }
        } else {
            let t_k = k_use.shape[1];
            let q3 = s.op(Op::Permute { perm: Rc::from(vec![1, 0, 2]) }, &[&q])?;
            let k_rep = scope_repeat_kv(s, &k_use, n_kv, n_heads, t_k, hd)?;
            let v_rep = scope_repeat_kv(s, &v_use, n_kv, n_heads, t_k, hd)?;
            let sc = s.op(Op::Bmm { ta: false, tb: true }, &[&q3, &k_rep])?;
            let sc = if t_q == 1 {
                sc
            } else {
                let mask = if lw.is_full {
                    MaskKind::Causal { offset: 0 }
                } else {
                    MaskKind::Sliding { window: self.cfg.sliding_window, offset: 0 }
                };
                s.op(Op::Mask { kind: mask }, &[&sc])?
            };
            let pr = s.op(Op::SoftmaxSink, &[&sc])?;
            let out = s.op(Op::Bmm { ta: false, tb: false }, &[&pr, &v_rep])?;
            let out = s.op(Op::Permute { perm: Rc::from(vec![1, 0, 2]) }, &[&out])?;
            s.op(Op::Reshape { shape: Rc::from(vec![t_q, n_heads * hd]) }, &[&out])?
        };

        let attn_out = scope_linear_lora(s, &attn, &lw.o_proj, lora, i, "o")?;
        let attn_out = scope_rmsnorm(s, &attn_out, Some(&lw.post_attn_ln), eps)?;
        h = s.op(Op::Add, &[&h, &attn_out])?;

        // 2. GeGLU MLP
        let m_in = scope_rmsnorm(s, &h, Some(&lw.pre_ffn_ln), eps)?;
        let gate = scope_linear_lora(s, &m_in, &lw.gate_proj, lora, i, "gate")?;
        let gate = scope_gelu_tanh(s, &gate)?;
        let up = scope_linear_lora(s, &m_in, &lw.up_proj, lora, i, "up")?;
        let gu = s.op(Op::Mul, &[&gate, &up])?;
        let down = scope_linear_lora(s, &gu, &lw.down_proj, lora, i, "down")?;
        let down = scope_rmsnorm(s, &down, Some(&lw.post_ffn_ln), eps)?;
        h = s.op(Op::Add, &[&h, &down])?;

        // 3. Per-Layer Embedding (PLE) residual
        if ple_d > 0 {
            let p_gate_w = lw.ple_gate.as_ref().expect("ple_gate");
            let p_proj_w = lw.ple_proj.as_ref().expect("ple_proj");
            let p_ln_w = lw.post_ple_ln.as_ref().expect("post_ple_ln");
            let ple_i = if i < first_shared {
                let pl = ple_lower.expect("ple_lower");
                let idx: Rc<[u32]> = Rc::from((0..t).map(|row| (row * first_shared + i) as u32).collect::<Vec<_>>());
                s.op(Op::GetRows { ids: idx }, &[pl])?
            } else {
                let pu = ple_upper.expect("ple_upper");
                let up_i = i - first_shared;
                let idx: Rc<[u32]> = if last_only {
                    Rc::from(vec![up_i as u32])
                } else {
                    Rc::from((0..t).map(|row| (row * n_upper + up_i) as u32).collect::<Vec<_>>())
                };
                s.op(Op::GetRows { ids: idx }, &[pu])?
            };
            let pg = s.op(Op::Matmul { ta: false, tb: true }, &[&h, p_gate_w])?;
            let pg = scope_gelu_tanh(s, &pg)?;
            let pg = s.op(Op::Mul, &[&pg, &ple_i])?;
            let pp = s.op(Op::Matmul { ta: false, tb: true }, &[&pg, p_proj_w])?;
            let pp = scope_rmsnorm(s, &pp, Some(p_ln_w), eps)?;
            h = s.op(Op::Add, &[&h, &pp])?;
        }

        // 4. Layer scalar
        if (lw.layer_scalar - 1.0).abs() > 1e-12 {
            h = s.op(Op::Scale(lw.layer_scalar), &[&h])?;
        }

        Ok(h)
    }

    /// Encode `ids` (with optional scattered multimodal embeddings & upper-layer latent loop passes)
    /// and return final-norm hidden states at `positions` (`[positions.len() * h]`).
    /// When `passes == 1` and `media_spans` is empty, executes zero extra ops vs single-pass inference.
    pub fn encode_positions_with_media_and_passes(
        &self,
        ctx: &mut InferCtx<D>,
        archive: &MmapArchive,
        ids: &[u32],
        positions: &[usize],
        use_choice_lora: bool,
        passes: usize,
        media_spans: &[MediaEmbedSpan],
    ) -> Result<Vec<f32>> {
        let t = ids.len();
        if t == 0 {
            bail!("Gemma4Infer::encode_positions: empty ids");
        }
        if t > self.cfg.max_seq {
            bail!("Gemma4Infer::encode_positions: seq {t} > max_seq {}", self.cfg.max_seq);
        }
        let eff_passes = self.resolve_loop_passes(Some(passes))?;
        if positions.is_empty() {
            return Ok(Vec::new());
        }
        for &p in positions {
            if p >= t {
                bail!("Gemma4Infer::encode_positions: position {p} out of bounds for seq {t}");
            }
        }
        let last_only = positions.len() == 1 && positions[0] == t - 1;
        let lora = if use_choice_lora { self.lora_choice.as_ref() } else { None };
        let h_dim = self.cfg.hidden_size;
        let n_kv = self.cfg.num_key_value_heads;
        let eps = self.cfg.rms_norm_eps;
        let ple_d = self.cfg.hidden_size_per_layer_input;
        let first_shared = self.cfg.first_kv_shared_layer_idx();
        let n_upper = self.cfg.num_hidden_layers - first_shared;
        let inv_sqrt_h = 1.0 / (h_dim as f64).sqrt();
        let inv_sqrt_2 = std::f64::consts::FRAC_1_SQRT_2;

        // Validate media spans and replace soft placeholder IDs with `pad_token_id` for PLE/embed lookup
        let llm_ids: Vec<u32> = if media_spans.is_empty() {
            ids.to_vec()
        } else {
            let mut out_ids = ids.to_vec();
            let mut occupied = vec![false; t];
            for span in media_spans {
                if span.start_pos.saturating_add(span.count) > t {
                    bail!(
                        "media span [{}..{}) exceeds sequence length {t}",
                        span.start_pos,
                        span.start_pos + span.count
                    );
                }
                if span.embeds.len() != span.count * h_dim {
                    bail!(
                        "media span embed len {} != {}*{}",
                        span.embeds.len(),
                        span.count,
                        h_dim
                    );
                }
                for p in span.start_pos..span.start_pos + span.count {
                    if occupied[p] {
                        bail!("overlapping media spans at token index {p}");
                    }
                    if out_ids[p] != self.cfg.image_token_id && out_ids[p] != self.cfg.audio_token_id {
                        bail!(
                            "media span expects image/audio soft token at pos {p}, got {}",
                            out_ids[p]
                        );
                    }
                    occupied[p] = true;
                    out_ids[p] = self.cfg.pad_token_id;
                }
            }
            out_ids
        };

        let (mut emb_host, tok_ple_lo_host, tok_ple_hi_host) =
            gather_cpu_inputs(&self.cfg, archive, &llm_ids, &self.dtype_name, last_only)?;

        for span in media_spans {
            let dst_off = span.start_pos * h_dim;
            emb_host[dst_off..dst_off + span.embeds.len()].copy_from_slice(&span.embeds);
        }

        let mut s = ctx.scope();
        let inputs_embeds = s.input(&[t, h_dim], &emb_host)?;

        let ple_lower = if ple_d > 0 {
            let proj_lo = self.ple_proj_lower.as_ref().expect("ple_proj_lower");
            let norm_w = self.ple_proj_norm.as_ref().expect("ple_proj_norm");
            let ctx_lo = s.op(Op::Matmul { ta: false, tb: true }, &[&inputs_embeds, proj_lo])?;
            let ctx_lo = s.op(Op::Scale(inv_sqrt_h), &[&ctx_lo])?;
            let ctx_lo = s.op(Op::Reshape { shape: Rc::from(vec![t * first_shared, ple_d]) }, &[&ctx_lo])?;
            let ctx_lo = scope_rmsnorm(&mut s, &ctx_lo, Some(norm_w), eps)?;
            let tok_lo = s.input(&[t * first_shared, ple_d], &tok_ple_lo_host)?;
            let sum_lo = s.op(Op::Add, &[&ctx_lo, &tok_lo])?;
            Some(s.op(Op::Scale(inv_sqrt_2), &[&sum_lo])?)
        } else {
            None
        };

        let ple_upper = if ple_d > 0 && n_upper > 0 {
            let proj_hi = self.ple_proj_upper.as_ref().expect("ple_proj_upper");
            let norm_w = self.ple_proj_norm.as_ref().expect("ple_proj_norm");
            let t_up = if last_only { 1 } else { t };
            let emb_up = if last_only {
                s.op(Op::GetRows { ids: Rc::from(vec![(t - 1) as u32]) }, &[&inputs_embeds])?
            } else {
                inputs_embeds.clone()
            };
            let ctx_hi = s.op(Op::Matmul { ta: false, tb: true }, &[&emb_up, proj_hi])?;
            let ctx_hi = s.op(Op::Scale(inv_sqrt_h), &[&ctx_hi])?;
            let ctx_hi = s.op(Op::Reshape { shape: Rc::from(vec![t_up * n_upper, ple_d]) }, &[&ctx_hi])?;
            let ctx_hi = scope_rmsnorm(&mut s, &ctx_hi, Some(norm_w), eps)?;
            let tok_hi = s.input(&[t_up * n_upper, ple_d], &tok_ple_hi_host)?;
            let sum_hi = s.op(Op::Add, &[&ctx_hi, &tok_hi])?;
            Some(s.op(Op::Scale(inv_sqrt_2), &[&sum_hi])?)
        } else {
            None
        };

        let cs_slide_full = s.input(&[t, self.cfg.head_dim], &self.rope_slide_cs[..t * self.cfg.head_dim])?;
        let cs_full_full = s.input(&[t, self.cfg.global_head_dim], &self.rope_full_cs[..t * self.cfg.global_head_dim])?;
        let cs_slide_last = if last_only {
            let off = (t - 1) * self.cfg.head_dim;
            Some(s.input(&[1, self.cfg.head_dim], &self.rope_slide_cs[off..off + self.cfg.head_dim])?)
        } else {
            None
        };
        let cs_full_last = if last_only {
            let off = (t - 1) * self.cfg.global_head_dim;
            Some(s.input(&[1, self.cfg.global_head_dim], &self.rope_full_cs[off..off + self.cfg.global_head_dim])?)
        } else {
            None
        };

        let base_mark = s.checkpoint();
        let mut h = inputs_embeds;
        let mut shared_slide_kv: Option<(Tensor, Tensor)> = None;
        let mut shared_full_kv: Option<(Tensor, Tensor)> = None;
        let mut sliced_boundary = false;
        let flush_every = layer_flush_every(t);

        let maybe_slice_boundary = |s: &mut InferScope<'_, D>,
                                    i: usize,
                                    h: &mut Tensor,
                                    shared_slide_kv: &mut Option<(Tensor, Tensor)>,
                                    sliced: &mut bool|
         -> Result<()> {
            if i == first_shared && last_only && !*sliced {
                *sliced = true;
                *h = s.op(Op::GetRows { ids: Rc::from(vec![(t - 1) as u32]) }, &[h])?;
                if t > self.cfg.sliding_window {
                    if let Some((ks, vs)) = shared_slide_kv.take() {
                        let w = self.cfg.sliding_window;
                        let ids_w: Rc<[u32]> = Rc::from(((t - w) as u32..(t as u32)).collect::<Vec<_>>());
                        if n_kv == 1 {
                            let ks_w = s.op(Op::GetRows { ids: ids_w.clone() }, &[&ks])?;
                            let vs_w = s.op(Op::GetRows { ids: ids_w }, &[&vs])?;
                            *shared_slide_kv = Some((ks_w, vs_w));
                        } else {
                            let s_hd = self.cfg.head_dim;
                            let k_t = s.op(Op::Permute { perm: Rc::from(vec![1, 0, 2]) }, &[&ks])?;
                            let k_f = s.op(Op::Reshape { shape: Rc::from(vec![t, n_kv * s_hd]) }, &[&k_t])?;
                            let k_w = s.op(Op::GetRows { ids: ids_w.clone() }, &[&k_f])?;
                            let k_w = s.op(Op::Reshape { shape: Rc::from(vec![w, n_kv, s_hd]) }, &[&k_w])?;
                            let k_w = s.op(Op::Permute { perm: Rc::from(vec![1, 0, 2]) }, &[&k_w])?;

                            let v_t = s.op(Op::Permute { perm: Rc::from(vec![1, 0, 2]) }, &[&vs])?;
                            let v_f = s.op(Op::Reshape { shape: Rc::from(vec![t, n_kv * s_hd]) }, &[&v_t])?;
                            let v_w = s.op(Op::GetRows { ids: ids_w }, &[&v_f])?;
                            let v_w = s.op(Op::Reshape { shape: Rc::from(vec![w, n_kv, s_hd]) }, &[&v_w])?;
                            let v_w = s.op(Op::Permute { perm: Rc::from(vec![1, 0, 2]) }, &[&v_w])?;
                            *shared_slide_kv = Some((k_w, v_w));
                        }
                    }
                }
            }
            Ok(())
        };

        let reclaim_layer = |s: &mut InferScope<'_, D>,
                             lw: &Gemma4LayerWeights,
                             i: usize,
                             extra_keep: &[u64],
                             h: &Tensor,
                             shared_slide_kv: &Option<(Tensor, Tensor)>,
                             shared_full_kv: &Option<(Tensor, Tensor)>|
         -> Result<()> {
            let mut keep = Vec::with_capacity(5 + extra_keep.len());
            keep.push(h.id);
            if let Some((ref ks, ref vs)) = shared_slide_kv {
                keep.push(ks.id);
                keep.push(vs.id);
            }
            if let Some((ref kf, ref vf)) = shared_full_kv {
                keep.push(kf.id);
                keep.push(vf.id);
            }
            keep.extend_from_slice(extra_keep);
            s.truncate_except(base_mark, &keep)?;
            if !lw.is_kv_shared && (i + 1) % flush_every == 0 {
                s.flush()?;
            }
            Ok(())
        };

        if eff_passes == 1 {
            for (i, lw) in self.layers.iter().enumerate() {
                maybe_slice_boundary(&mut s, i, &mut h, &mut shared_slide_kv, &mut sliced_boundary)?;
                h = self.run_single_layer(
                    &mut s,
                    i,
                    lw,
                    h,
                    t,
                    last_only,
                    lora,
                    ple_lower.as_ref(),
                    ple_upper.as_ref(),
                    &cs_slide_full,
                    &cs_full_full,
                    cs_slide_last.as_ref(),
                    cs_full_last.as_ref(),
                    &mut shared_slide_kv,
                    &mut shared_full_kv,
                )?;
                reclaim_layer(&mut s, lw, i, &[], &h, &shared_slide_kv, &shared_full_kv)?;
            }
        } else {
            let ul = self
                .cfg
                .upper_loop
                .as_ref()
                .expect("resolved eff_passes > 1 requires upper_loop");
            let loop_start = ul.start_layer;
            let loop_end = ul.end_layer;

            // Lower layers run once
            for i in 0..loop_start {
                let lw = &self.layers[i];
                maybe_slice_boundary(&mut s, i, &mut h, &mut shared_slide_kv, &mut sliced_boundary)?;
                h = self.run_single_layer(
                    &mut s,
                    i,
                    lw,
                    h,
                    t,
                    last_only,
                    lora,
                    ple_lower.as_ref(),
                    ple_upper.as_ref(),
                    &cs_slide_full,
                    &cs_full_full,
                    cs_slide_last.as_ref(),
                    cs_full_last.as_ref(),
                    &mut shared_slide_kv,
                    &mut shared_full_kv,
                )?;
                reclaim_layer(&mut s, lw, i, &[], &h, &shared_slide_kv, &shared_full_kv)?;
            }

            // Ensure KV-sharing T=1 boundary slice happens BEFORE anchoring h_15_in
            maybe_slice_boundary(&mut s, loop_start, &mut h, &mut shared_slide_kv, &mut sliced_boundary)?;
            let h_anchor = h.clone();

            // Precompute anchor RMS scale if using damped feedback without trained g_res
            let mut rms_scalar_only: Option<f64> = None;
            let mut rms_vec_tensor: Option<Tensor> = None;
            if self.upper_tanh_g_res.is_none() {
                let anchor_host = s.download_f32(&h_anchor)?;
                let rows = h_anchor.shape[0];
                if rows == 1 {
                    let ms = anchor_host.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>()
                        / (h_dim as f64);
                    rms_scalar_only = Some((ms + 1e-12).sqrt());
                } else {
                    let mut scale_host = vec![0.0f32; rows * h_dim];
                    for r in 0..rows {
                        let row = &anchor_host[r * h_dim..(r + 1) * h_dim];
                        let ms = row.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>()
                            / (h_dim as f64);
                        let rms = (ms + 1e-12).sqrt() as f32;
                        scale_host[r * h_dim..(r + 1) * h_dim].fill(rms);
                    }
                    rms_vec_tensor = Some(s.input(&[rows, h_dim], &scale_host)?);
                }
            }

            for pass_idx in 0..eff_passes {
                if pass_idx > 0 {
                    if let Some(ref tanh_g) = self.upper_tanh_g_res {
                        let neg_anchor = s.op(Op::Scale(-1.0), &[&h_anchor])?;
                        let diff = s.op(Op::Add, &[&h, &neg_anchor])?;
                        let gated = s.op(Op::Mul, &[&diff, tanh_g])?;
                        h = s.op(Op::Add, &[&h_anchor, &gated])?;
                    } else {
                        let alpha = ul.damping_alpha;
                        let h_unit = s.op(Op::RmsNorm { eps: 1e-12 }, &[&h])?;
                        let h_matched = if let Some(rms_0) = rms_scalar_only {
                            s.op(Op::Scale(rms_0), &[&h_unit])?
                        } else {
                            let rv = rms_vec_tensor.as_ref().expect("rms_vec_tensor");
                            s.op(Op::Mul, &[&h_unit, rv])?
                        };
                        let a_part = s.op(Op::Scale(1.0 - alpha), &[&h_anchor])?;
                        let b_part = s.op(Op::Scale(alpha), &[&h_matched])?;
                        h = s.op(Op::Add, &[&a_part, &b_part])?;
                    }
                }
                let mut extra_keep = vec![h_anchor.id];
                if let Some(ref rv) = rms_vec_tensor {
                    extra_keep.push(rv.id);
                }
                for i in loop_start..loop_end {
                    let lw = &self.layers[i];
                    maybe_slice_boundary(&mut s, i, &mut h, &mut shared_slide_kv, &mut sliced_boundary)?;
                    h = self.run_single_layer(
                        &mut s,
                        i,
                        lw,
                        h,
                        t,
                        last_only,
                        lora,
                        ple_lower.as_ref(),
                        ple_upper.as_ref(),
                        &cs_slide_full,
                        &cs_full_full,
                        cs_slide_last.as_ref(),
                        cs_full_last.as_ref(),
                        &mut shared_slide_kv,
                        &mut shared_full_kv,
                    )?;
                    reclaim_layer(&mut s, lw, i, &extra_keep, &h, &shared_slide_kv, &shared_full_kv)?;
                }
            }

            // Any layers after loop_end run once
            for i in loop_end..self.layers.len() {
                let lw = &self.layers[i];
                maybe_slice_boundary(&mut s, i, &mut h, &mut shared_slide_kv, &mut sliced_boundary)?;
                h = self.run_single_layer(
                    &mut s,
                    i,
                    lw,
                    h,
                    t,
                    last_only,
                    lora,
                    ple_lower.as_ref(),
                    ple_upper.as_ref(),
                    &cs_slide_full,
                    &cs_full_full,
                    cs_slide_last.as_ref(),
                    cs_full_last.as_ref(),
                    &mut shared_slide_kv,
                    &mut shared_full_kv,
                )?;
                reclaim_layer(&mut s, lw, i, &[], &h, &shared_slide_kv, &shared_full_kv)?;
            }
        }

        // 5. Final RMSNorm and gather requested positions
        let h_final = scope_rmsnorm(&mut s, &h, Some(&self.final_norm), eps)?;
        if last_only {
            s.download_f32(&h_final)
        } else {
            let pos_ids: Rc<[u32]> = Rc::from(positions.iter().map(|&p| p as u32).collect::<Vec<_>>());
            let picked = s.op(Op::GetRows { ids: pos_ids }, &[&h_final])?;
            s.download_f32(&picked)
        }
    }

    /// Encode `ids` with `passes = 1` and no multimodal spans.
    pub fn encode_positions(
        &self,
        ctx: &mut InferCtx<D>,
        archive: &MmapArchive,
        ids: &[u32],
        positions: &[usize],
        use_choice_lora: bool,
    ) -> Result<Vec<f32>> {
        self.encode_positions_with_media_and_passes(
            ctx,
            archive,
            ids,
            positions,
            use_choice_lora,
            1,
            &[],
        )
    }

    /// Encode `ids` with configurable upper-layer loop `passes`.
    pub fn encode_positions_with_passes(
        &self,
        ctx: &mut InferCtx<D>,
        archive: &MmapArchive,
        ids: &[u32],
        positions: &[usize],
        use_choice_lora: bool,
        passes: usize,
    ) -> Result<Vec<f32>> {
        self.encode_positions_with_media_and_passes(
            ctx,
            archive,
            ids,
            positions,
            use_choice_lora,
            passes,
            &[],
        )
    }

    /// Encode `ids` with configurable `passes` and multimodal spans and return `(mean_pool, last_pool)`.
    pub fn encode_mean_and_last_with_media_and_passes(
        &self,
        ctx: &mut InferCtx<D>,
        archive: &MmapArchive,
        ids: &[u32],
        use_choice_lora: bool,
        passes: usize,
        media_spans: &[MediaEmbedSpan],
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        let t = ids.len();
        let all_pos: Vec<usize> = (0..t).collect();
        let flat = self.encode_positions_with_media_and_passes(
            ctx,
            archive,
            ids,
            &all_pos,
            use_choice_lora,
            passes,
            media_spans,
        )?;
        let h = self.cfg.hidden_size;
        let mut mean = vec![0.0f32; h];
        let inv = 1.0 / (t as f64);
        for row in 0..t {
            let off = row * h;
            for j in 0..h {
                mean[j] += (flat[off + j] as f64 * inv) as f32;
            }
        }
        let last = flat[(t - 1) * h..t * h].to_vec();
        Ok((mean, last))
    }

    /// Encode `ids` with configurable `passes` and return `(mean_pool, last_pool)`.
    pub fn encode_mean_and_last_with_passes(
        &self,
        ctx: &mut InferCtx<D>,
        archive: &MmapArchive,
        ids: &[u32],
        use_choice_lora: bool,
        passes: usize,
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        self.encode_mean_and_last_with_media_and_passes(
            ctx,
            archive,
            ids,
            use_choice_lora,
            passes,
            &[],
        )
    }

    /// Encode `ids` and return `(mean_pool, last_pool)` (used by general `EncodeCache` callers).
    pub fn encode_mean_and_last(
        &self,
        ctx: &mut InferCtx<D>,
        archive: &MmapArchive,
        ids: &[u32],
        use_choice_lora: bool,
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        self.encode_mean_and_last_with_passes(ctx, archive, ids, use_choice_lora, 1)
    }
}

// ===========================================================================
// Part 2: Differentiable `T = 1` KV-Shared Gemma-4 Body + LoRA (`Tape<D>`)
// ===========================================================================

/// Trainable LoRA bank for Gemma-4 (`UpperAttn` / `UpperMlp` upper KV-shared layers, or
/// `FullKv` lower KV-producing `q/k/v/o` + upper KV-shared `q/o/gate/up/down` layers).
pub struct Gemma4Lora {
    pub params: BTreeMap<String, Tensor>,
    pub r: usize,
    pub alpha: f64,
    pub scope: LoraScope,
}

#[derive(Clone)]
struct LowerLayerLora {
    q: Option<(Tensor, Tensor)>,
    k: Option<(Tensor, Tensor)>,
    v: Option<(Tensor, Tensor)>,
    o: Option<(Tensor, Tensor)>,
    scale: f64,
}

impl Gemma4Lora {
    fn pair(&self, layer_idx: usize, mod_name: &str) -> Option<(Tensor, Tensor)> {
        let ka = format!("b{layer_idx}_{mod_name}_A");
        let kb = format!("b{layer_idx}_{mod_name}_B");
        Some((self.params.get(&ka)?.clone(), self.params.get(&kb)?.clone()))
    }

    fn for_lower_layer(&self, layer_idx: usize) -> LowerLayerLora {
        LowerLayerLora {
            q: self.pair(layer_idx, "q"),
            k: self.pair(layer_idx, "k"),
            v: self.pair(layer_idx, "v"),
            o: self.pair(layer_idx, "o"),
            scale: self.alpha / (self.r as f64),
        }
    }

    pub fn birth<D: Device + 'static>(
        tape: &mut Tape<D>,
        cfg: &Gemma4TextConfig,
        r: usize,
        alpha: f64,
        scope: LoraScope,
        seed: u64,
    ) -> Result<Self> {
        if r == 0 {
            bail!("Gemma4Lora: rank r must be >= 1");
        }
        if !alpha.is_finite() || alpha <= 0.0 {
            bail!("Gemma4Lora: alpha must be finite > 0, got {alpha}");
        }
        let mut params = BTreeMap::new();
        for (idx, (layer_idx, mod_name)) in gemma4_lora_targets(cfg, scope)?.into_iter().enumerate() {
            let (fin, fout) = gemma4_lora_shape(cfg, layer_idx, mod_name)?;
            let name_a = format!("b{layer_idx}_{mod_name}_A");
            let name_b = format!("b{layer_idx}_{mod_name}_B");
            let ll = LoraLinear::new(
                format!("g4_lora.b{layer_idx}.{mod_name}"),
                fin,
                fout,
                r,
                alpha as f32,
                seed.wrapping_add((idx as u64).wrapping_mul(10007)),
            )
            .map_err(|e| anyhow::anyhow!("{e:?}"))?;
            let ta = tape.leaf_f32(&name_a, &[r, fin], &ll.a().data, Life::Persistent, true)?;
            let tb = tape.leaf_f32(&name_b, &[fout, r], &vec![0.0f32; fout * r], Life::Persistent, true)?;
            params.insert(name_a, ta);
            params.insert(name_b, tb);
        }
        Ok(Self { params, r, alpha, scope })
    }
}

/// Frozen Gemma-4-E2B body loaded onto `Tape<D>` for exact `T = 1` KV-shared `choice_lm` training.
pub struct Gemma4Body {
    pub cfg: Gemma4TextConfig,
    dtype_name: String,
    layers: Vec<Gemma4LayerWeights>,
    ple_proj_lower: Option<Tensor>,
    ple_proj_upper: Option<Tensor>,
    ple_proj_norm: Option<Tensor>,
    final_norm: Tensor,
    rope_slide_cs: Vec<f32>,
    rope_full_cs: Vec<f32>,
    last_slide_src: Option<usize>,
    last_full_src: Option<usize>,
}

/// Cached boundary state after running frozen lower layers `0..stop_layer` (no-grad).
/// - When `stop_layer == first_kv_shared` (`UpperAttn` / `UpperMlp` / no LoRA): `h_last` holds `[1, h]`,
///   `slide_kv`/`full_kv` hold the frozen KV caches, and `h_mid`/`ple_mid` are empty.
/// - When `stop_layer < first_kv_shared` (`FullKv`): `h_mid` holds `[t, h]` at the entrance to
///   `stop_layer`, `ple_mid` holds layer-major `[(first_shared - stop_layer) * t, ple_d]` PLE slices,
///   and `slide_kv`/`full_kv` are only populated if a KV source layer lies below `stop_layer`.
#[derive(Clone, Debug)]
pub(crate) struct LowerBoundary {
    pub(crate) h_last: Vec<f32>,          // [1, h] when stop_layer == first_shared
    pub(crate) h_mid: Vec<f32>,           // [t, h] when stop_layer < first_shared
    pub(crate) ple_mid: Vec<f32>,         // [(first_shared - stop_layer) * t, ple_d] layer-major
    pub(crate) ple_upper: Vec<f32>,       // [n_upper, ple_d]
    pub(crate) slide_kv: Option<(Vec<usize>, Vec<f32>, Vec<f32>)>,
    pub(crate) full_kv: Option<(Vec<usize>, Vec<f32>, Vec<f32>)>,
}

/// Repack `[t * first_shared, ple_d]` token-major lower PLE values into layer-major
/// `[(first_shared - stop_layer) * t, ple_d]` for layers `stop_layer..first_shared`.
fn pack_ple_mid_layer_major(
    ple_lower_host: &[f32],
    t: usize,
    first_shared: usize,
    stop_layer: usize,
    ple_d: usize,
) -> Vec<f32> {
    if ple_d == 0 || stop_layer >= first_shared {
        return Vec::new();
    }
    let n_mid = first_shared - stop_layer;
    let mut out = Vec::with_capacity(n_mid * t * ple_d);
    for i in stop_layer..first_shared {
        for row in 0..t {
            let off = (row * first_shared + i) * ple_d;
            out.extend_from_slice(&ple_lower_host[off..off + ple_d]);
        }
    }
    out
}

/// Adaptive chunk size for Phase-1 (`0..stop_layer`) frozen lower layers:
/// - `t <= 512`: run all `stop_layer` layers + PLE in ONE GPU batch (zero intermediate stalls!).
/// - `513..=1024`: 5 layers per `end_step`/`settle` (`~1.6 GiB` peak step VRAM on E2B).
/// - `t > 1024`: 2 layers per `end_step`/`settle` (`< 2.5 GiB` peak step VRAM even at `t = 2048`).
pub(crate) fn lower_nograd_chunk_size(t: usize, stop_layer: usize) -> usize {
    if t <= 512 {
        stop_layer.max(1)
    } else if t <= 1024 {
        5
    } else if t <= 2048 {
        2
    } else {
        1
    }
}

fn tape_gelu_tanh<D: Device + 'static>(tape: &mut Tape<D>, x: &Tensor) -> crate::core::Result<Tensor> {
    let x2 = tape.op(Op::Mul, &[x, x])?;
    let x3 = tape.op(Op::Mul, &[&x2, x])?;
    let t1 = tape.op(Op::Scale(GELU_TANH_C1), &[x])?;
    let t3 = tape.op(Op::Scale(GELU_TANH_C3), &[&x3])?;
    let u = tape.op(Op::Add, &[&t1, &t3])?;
    let sig = tape.op(Op::Sigmoid, &[&u])?;
    tape.op(Op::Mul, &[x, &sig])
}

fn tape_rmsnorm<D: Device + 'static>(
    tape: &mut Tape<D>,
    x: &Tensor,
    w: Option<&Tensor>,
    eps: f64,
) -> crate::core::Result<Tensor> {
    let n = tape.op(Op::RmsNorm { eps }, &[x])?;
    match w {
        Some(wt) => tape.op(Op::Mul, &[&n, wt]),
        None => Ok(n),
    }
}

fn tape_linear_pair<D: Device + 'static>(
    tape: &mut Tape<D>,
    x: &Tensor,
    w: &Tensor,
    pair: Option<(&Tensor, &Tensor)>,
    scale: f64,
) -> crate::core::Result<Tensor> {
    let base = tape.op(Op::Matmul { ta: false, tb: true }, &[x, w])?;
    let Some((a, b)) = pair else {
        return Ok(base);
    };
    let xa = tape.op(Op::Matmul { ta: false, tb: true }, &[x, a])?;
    let xab = tape.op(Op::Matmul { ta: false, tb: true }, &[&xa, b])?;
    let scaled = tape.op(Op::Scale(scale), &[&xab])?;
    tape.op(Op::Add, &[&base, &scaled])
}

fn tape_linear_lora<D: Device + 'static>(
    tape: &mut Tape<D>,
    x: &Tensor,
    w: &Tensor,
    lora: Option<&Gemma4Lora>,
    layer_idx: usize,
    mod_name: &str,
) -> crate::core::Result<Tensor> {
    let (pair, scale) = match lora {
        Some(lb) => {
            let ka = format!("b{layer_idx}_{mod_name}_A");
            let kb = format!("b{layer_idx}_{mod_name}_B");
            let p = match (lb.params.get(&ka), lb.params.get(&kb)) {
                (Some(a), Some(b)) => Some((a, b)),
                _ => None,
            };
            (p, lb.alpha / (lb.r as f64))
        }
        None => (None, 0.0),
    };
    tape_linear_pair(tape, x, w, pair, scale)
}

fn tape_repeat_kv<D: Device + 'static>(
    tape: &mut Tape<D>,
    kv: &Tensor,
    n_kv: usize,
    n_heads: usize,
    t: usize,
    hd: usize,
) -> crate::core::Result<Tensor> {
    if n_kv == n_heads {
        return Ok(kv.clone());
    }
    let rep = n_heads / n_kv;
    let flat = tape.op(Op::Reshape { shape: Rc::from(vec![n_kv, t * hd]) }, &[kv])?;
    let mut ids = Vec::with_capacity(n_heads);
    for kh in 0..n_kv {
        for _ in 0..rep {
            ids.push(kh as u32);
        }
    }
    let gathered = tape.op(Op::GetRows { ids: Rc::from(ids) }, &[&flat])?;
    tape.op(Op::Reshape { shape: Rc::from(vec![n_heads, t, hd]) }, &[&gathered])
}

/// Shared single lower-layer (`i < first_kv_shared`) forward pass on `Tape<D>`, composed by:
/// - Phase 1 frozen no-grad (`lora = None`)
/// - Phase 2 trainable uncheckpointed (`lora = Some(&ll)`)
/// - Phase 2 trainable checkpointed (`tape.checkpoint(...)`, returning `crate::core::Result`)
#[allow(clippy::too_many_arguments)]
fn run_lower_layer_core<D: Device + 'static>(
    tape: &mut Tape<D>,
    lw: &Gemma4LayerWeights,
    n_heads: usize,
    n_kv: usize,
    eps: f64,
    sliding_window: usize,
    t: usize,
    h_in: &Tensor,
    cs: &Tensor,
    ple_i: Option<&Tensor>,
    lora: Option<&LowerLayerLora>,
) -> crate::core::Result<(Tensor, Tensor, Tensor)> {
    let hd = lw.head_dim;
    let scale = lora.map_or(0.0, |l| l.scale);
    fn pair_ref<'a>(p: Option<&'a (Tensor, Tensor)>) -> Option<(&'a Tensor, &'a Tensor)> {
        p.map(|(a, b)| (a, b))
    }

    let x_ln = tape_rmsnorm(tape, h_in, Some(&lw.input_ln), eps)?;
    let q = tape_linear_pair(tape, &x_ln, &lw.q_proj, pair_ref(lora.and_then(|l| l.q.as_ref())), scale)?;
    let q = tape.op(Op::Reshape { shape: Rc::from(vec![t, n_heads, hd]) }, &[&q])?;
    let q = tape_rmsnorm(tape, &q, Some(&lw.q_norm), eps)?;
    let q = tape.op(Op::RopeTable, &[&q, cs])?;

    let kp = lw.k_proj.as_ref().expect("k_proj");
    let vp = lw.v_proj.as_ref().expect("v_proj");
    let kn = lw.k_norm.as_ref().expect("k_norm");
    let k = tape_linear_pair(tape, &x_ln, kp, pair_ref(lora.and_then(|l| l.k.as_ref())), scale)?;
    let k = tape.op(Op::Reshape { shape: Rc::from(vec![t, n_kv, hd]) }, &[&k])?;
    let k = tape_rmsnorm(tape, &k, Some(kn), eps)?;
    let k = tape.op(Op::RopeTable, &[&k, cs])?;
    let v = tape_linear_pair(tape, &x_ln, vp, pair_ref(lora.and_then(|l| l.v.as_ref())), scale)?;
    let v = tape.op(Op::Reshape { shape: Rc::from(vec![t, n_kv, hd]) }, &[&v])?;
    let v = tape_rmsnorm(tape, &v, None, eps)?;

    let (k_use, v_use) = if n_kv == 1 {
        (
            tape.op(Op::Reshape { shape: Rc::from(vec![t, hd]) }, &[&k])?,
            tape.op(Op::Reshape { shape: Rc::from(vec![t, hd]) }, &[&v])?,
        )
    } else {
        (
            tape.op(Op::Permute { perm: Rc::from(vec![1, 0, 2]) }, &[&k])?,
            tape.op(Op::Permute { perm: Rc::from(vec![1, 0, 2]) }, &[&v])?,
        )
    };

    let mask = if lw.is_full {
        MaskKind::Causal { offset: 0 }
    } else {
        MaskKind::Sliding { window: sliding_window, offset: 0 }
    };
    let attn = if n_kv == 1 {
        let q2 = tape.op(Op::Reshape { shape: Rc::from(vec![t * n_heads, hd]) }, &[&q])?;
        let sc = tape.op(Op::Matmul { ta: false, tb: true }, &[&q2, &k_use])?;
        let sc = tape.op(Op::Reshape { shape: Rc::from(vec![t, n_heads, t]) }, &[&sc])?;
        let sc = tape.op(Op::Permute { perm: Rc::from(vec![1, 0, 2]) }, &[&sc])?;
        let sc = tape.op(Op::Mask { kind: mask }, &[&sc])?;
        let pr = tape.op(Op::SoftmaxSink, &[&sc])?;
        let pr = tape.op(Op::Permute { perm: Rc::from(vec![1, 0, 2]) }, &[&pr])?;
        let pr2 = tape.op(Op::Reshape { shape: Rc::from(vec![t * n_heads, t]) }, &[&pr])?;
        let out = tape.op(Op::Matmul { ta: false, tb: false }, &[&pr2, &v_use])?;
        tape.op(Op::Reshape { shape: Rc::from(vec![t, n_heads * hd]) }, &[&out])?
    } else {
        let q3 = tape.op(Op::Permute { perm: Rc::from(vec![1, 0, 2]) }, &[&q])?;
        let k_rep = tape_repeat_kv(tape, &k_use, n_kv, n_heads, t, hd)?;
        let v_rep = tape_repeat_kv(tape, &v_use, n_kv, n_heads, t, hd)?;
        let sc = tape.op(Op::Bmm { ta: false, tb: true }, &[&q3, &k_rep])?;
        let sc = tape.op(Op::Mask { kind: mask }, &[&sc])?;
        let pr = tape.op(Op::SoftmaxSink, &[&sc])?;
        let out = tape.op(Op::Bmm { ta: false, tb: false }, &[&pr, &v_rep])?;
        let out = tape.op(Op::Permute { perm: Rc::from(vec![1, 0, 2]) }, &[&out])?;
        tape.op(Op::Reshape { shape: Rc::from(vec![t, n_heads * hd]) }, &[&out])?
    };

    let attn_out = tape_linear_pair(tape, &attn, &lw.o_proj, pair_ref(lora.and_then(|l| l.o.as_ref())), scale)?;
    let attn_out = tape_rmsnorm(tape, &attn_out, Some(&lw.post_attn_ln), eps)?;
    let mut h = tape.op(Op::Add, &[h_in, &attn_out])?;

    let m_in = tape_rmsnorm(tape, &h, Some(&lw.pre_ffn_ln), eps)?;
    let gate = tape.op(Op::Matmul { ta: false, tb: true }, &[&m_in, &lw.gate_proj])?;
    let gate = tape_gelu_tanh(tape, &gate)?;
    let up = tape.op(Op::Matmul { ta: false, tb: true }, &[&m_in, &lw.up_proj])?;
    let gu = tape.op(Op::Mul, &[&gate, &up])?;
    let down = tape.op(Op::Matmul { ta: false, tb: true }, &[&gu, &lw.down_proj])?;
    let down = tape_rmsnorm(tape, &down, Some(&lw.post_ffn_ln), eps)?;
    h = tape.op(Op::Add, &[&h, &down])?;

    if let Some(ple_t) = ple_i {
        let pg = tape.op(Op::Matmul { ta: false, tb: true }, &[&h, lw.ple_gate.as_ref().unwrap()])?;
        let pg = tape_gelu_tanh(tape, &pg)?;
        let pg = tape.op(Op::Mul, &[&pg, ple_t])?;
        let pp = tape.op(Op::Matmul { ta: false, tb: true }, &[&pg, lw.ple_proj.as_ref().unwrap()])?;
        let pp = tape_rmsnorm(tape, &pp, lw.post_ple_ln.as_ref(), eps)?;
        h = tape.op(Op::Add, &[&h, &pp])?;
    }
    if (lw.layer_scalar - 1.0).abs() > 1e-12 {
        h = tape.op(Op::Scale(lw.layer_scalar), &[&h])?;
    }
    Ok((h, k_use, v_use))
}

impl Gemma4Body {
    pub fn load_from_bundle<D: Device + 'static>(tape: &mut Tape<D>, bundle: &NanoBundle) -> Result<Self> {
        let cfg = bundle
            .config
            .gemma4
            .clone()
            .ok_or_else(|| anyhow::anyhow!("Gemma4Body::load_from_bundle called on non-Gemma4 bundle"))?;
        cfg.validate()?;

        let mut upload = |name: &str, shape: &[usize], data: &[f32]| -> Result<Tensor> {
            Ok(tape.leaf_f32(name, shape, data, Life::Persistent, false)?)
        };
        let (ple_proj_lower, ple_proj_upper, ple_proj_norm) =
            load_split_ple_proj(&cfg, &bundle.model, &mut upload)?;
        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for i in 0..cfg.num_hidden_layers {
            layers.push(load_layer_weights(&cfg, &bundle.model, i, &mut upload)?);
        }
        let (_, fn_data) = bundle
            .model
            .read_f32(&format!("{GEMMA4_PREFIX}norm.weight"), Some(&[cfg.hidden_size]))?;
        let final_norm = tape.leaf_f32("g4.final_norm", &[cfg.hidden_size], &fn_data, Life::Persistent, false)?;

        let rope_slide_cs = build_rope_cs(cfg.max_seq, cfg.head_dim, cfg.sliding_rope_theta, 1.0);
        let rope_full_cs = build_rope_cs(
            cfg.max_seq,
            cfg.global_head_dim,
            cfg.full_rope_theta,
            cfg.full_partial_rotary_factor,
        );
        let last_slide_src = cfg.last_kv_source_layer(false);
        let last_full_src = cfg.last_kv_source_layer(true);

        Ok(Self {
            cfg,
            dtype_name: bundle.config.trunk.dtype.clone(),
            layers,
            ple_proj_lower,
            ple_proj_upper,
            ple_proj_norm,
            final_norm,
            rope_slide_cs,
            rope_full_cs,
            last_slide_src,
            last_full_src,
        })
    }

    /// Run one frozen lower layer `i < first_kv_shared` on `tape` and return `(h_next, k_use, v_use)`.
    fn run_lower_layer<D: Device + 'static>(
        &self,
        tape: &mut Tape<D>,
        i: usize,
        t: usize,
        h_in: &Tensor,
        cs: &Tensor,
        ple_i: Option<&Tensor>,
    ) -> Result<(Tensor, Tensor, Tensor)> {
        Ok(run_lower_layer_core(
            tape,
            &self.layers[i],
            self.cfg.num_attention_heads,
            self.cfg.num_key_value_heads,
            self.cfg.rms_norm_eps,
            self.cfg.sliding_window,
            t,
            h_in,
            cs,
            ple_i,
            None,
        )?)
    }

    /// Differentiably trim sliding KV to the last `sliding_window` positions when `t > sliding_window`.
    fn trim_slide_kv_on_tape<D: Device + 'static>(
        &self,
        tape: &mut Tape<D>,
        k_use: &Tensor,
        v_use: &Tensor,
        t: usize,
    ) -> Result<(Tensor, Tensor)> {
        if t <= self.cfg.sliding_window {
            return Ok((k_use.clone(), v_use.clone()));
        }
        let n_kv = self.cfg.num_key_value_heads;
        let s_hd = self.cfg.head_dim;
        let w = self.cfg.sliding_window;
        let ids_w: Rc<[u32]> = Rc::from(((t - w) as u32..(t as u32)).collect::<Vec<_>>());
        if n_kv == 1 {
            Ok((
                tape.op(Op::GetRows { ids: ids_w.clone() }, &[k_use])?,
                tape.op(Op::GetRows { ids: ids_w }, &[v_use])?,
            ))
        } else {
            let kt = tape.op(Op::Permute { perm: Rc::from(vec![1, 0, 2]) }, &[k_use])?;
            let kf = tape.op(Op::Reshape { shape: Rc::from(vec![t, n_kv * s_hd]) }, &[&kt])?;
            let kw = tape.op(Op::GetRows { ids: ids_w.clone() }, &[&kf])?;
            let kw = tape.op(Op::Reshape { shape: Rc::from(vec![w, n_kv, s_hd]) }, &[&kw])?;
            let kw = tape.op(Op::Permute { perm: Rc::from(vec![1, 0, 2]) }, &[&kw])?;
            let vt = tape.op(Op::Permute { perm: Rc::from(vec![1, 0, 2]) }, &[v_use])?;
            let vf = tape.op(Op::Reshape { shape: Rc::from(vec![t, n_kv * s_hd]) }, &[&vt])?;
            let vw = tape.op(Op::GetRows { ids: ids_w }, &[&vf])?;
            let vw = tape.op(Op::Reshape { shape: Rc::from(vec![w, n_kv, s_hd]) }, &[&vw])?;
            let vw = tape.op(Op::Permute { perm: Rc::from(vec![1, 0, 2]) }, &[&vw])?;
            Ok((kw, vw))
        }
    }

    /// Trim sliding KV (when `is_slide && t > sliding_window`) and download `(shape, k, v)` in f32.
    fn extract_kv_boundary<D: Device + 'static>(
        &self,
        tape: &mut Tape<D>,
        k_use: &Tensor,
        v_use: &Tensor,
        is_slide: bool,
        t: usize,
    ) -> Result<(Vec<usize>, Vec<f32>, Vec<f32>)> {
        let (k_f, v_f) = if is_slide {
            self.trim_slide_kv_on_tape(tape, k_use, v_use, t)?
        } else {
            (k_use.clone(), v_use.clone())
        };
        let sh = k_f.shape.clone();
        let kv_k = tape.dev.download_f32(&k_f)?;
        let kv_v = tape.dev.download_f32(&v_f)?;
        Ok((sh, kv_k, kv_v))
    }

    /// Run frozen lower layers `0..stop_layer` without gradients using adaptive chunked step
    /// reclamation (`chunk = stop_layer` for `t <= 512`, `5` for `513..=1024`, `2` for `> 1024`).
    fn forward_lower_nograd_to<D: Device + 'static>(
        &self,
        tape: &mut Tape<D>,
        archive: &MmapArchive,
        ids: &[u32],
        stop_layer: usize,
    ) -> Result<LowerBoundary> {
        let chunk = lower_nograd_chunk_size(ids.len(), stop_layer);
        self.forward_lower_nograd_with_chunk_to(tape, archive, ids, stop_layer, chunk)
    }

    /// Compute lower (`[t * first_shared, ple_d]`) and upper (`[n_upper, ple_d]`) PLE tensors on `tape`.
    fn compute_ple_tensors<D: Device + 'static>(
        &self,
        tape: &mut Tape<D>,
        inputs_embeds: &Tensor,
        tok_ple_lo_host: &[f32],
        tok_ple_hi_host: &[f32],
        t: usize,
    ) -> Result<(Option<Tensor>, Option<Tensor>)> {
        let ple_d = self.cfg.hidden_size_per_layer_input;
        if ple_d == 0 {
            return Ok((None, None));
        }
        let first_shared = self.cfg.first_kv_shared_layer_idx();
        let n_upper = self.cfg.num_hidden_layers - first_shared;
        let eps = self.cfg.rms_norm_eps;
        let inv_sqrt_h = 1.0 / (self.cfg.hidden_size as f64).sqrt();
        let inv_sqrt_2 = std::f64::consts::FRAC_1_SQRT_2;

        let proj_lo = self.ple_proj_lower.as_ref().expect("ple_proj_lower");
        let norm_w = self.ple_proj_norm.as_ref().expect("ple_proj_norm");
        let ctx_lo = tape.op(Op::Matmul { ta: false, tb: true }, &[inputs_embeds, proj_lo])?;
        let ctx_lo = tape.op(Op::Scale(inv_sqrt_h), &[&ctx_lo])?;
        let ctx_lo = tape.op(Op::Reshape { shape: Rc::from(vec![t * first_shared, ple_d]) }, &[&ctx_lo])?;
        let ctx_lo = tape_rmsnorm(tape, &ctx_lo, Some(norm_w), eps)?;
        let tok_lo = tape.leaf_f32("g4.ple_lo", &[t * first_shared, ple_d], tok_ple_lo_host, Life::Step, false)?;
        let sum_lo = tape.op(Op::Add, &[&ctx_lo, &tok_lo])?;
        let ple_lo = tape.op(Op::Scale(inv_sqrt_2), &[&sum_lo])?;

        let ple_hi = if n_upper > 0 {
            let proj_hi = self.ple_proj_upper.as_ref().expect("ple_proj_upper");
            let emb_last = tape.op(Op::GetRows { ids: Rc::from(vec![(t - 1) as u32]) }, &[inputs_embeds])?;
            let ctx_hi = tape.op(Op::Matmul { ta: false, tb: true }, &[&emb_last, proj_hi])?;
            let ctx_hi = tape.op(Op::Scale(inv_sqrt_h), &[&ctx_hi])?;
            let ctx_hi = tape.op(Op::Reshape { shape: Rc::from(vec![n_upper, ple_d]) }, &[&ctx_hi])?;
            let ctx_hi = tape_rmsnorm(tape, &ctx_hi, Some(norm_w), eps)?;
            let tok_hi = tape.leaf_f32("g4.ple_hi", &[n_upper, ple_d], tok_ple_hi_host, Life::Step, false)?;
            let sum_hi = tape.op(Op::Add, &[&ctx_hi, &tok_hi])?;
            Some(tape.op(Op::Scale(inv_sqrt_2), &[&sum_hi])?)
        } else {
            None
        };
        Ok((Some(ple_lo), ple_hi))
    }

    /// Run frozen lower layers `0..first_kv_shared` with explicit chunk size (`>= 1`).
    #[cfg(test)]
    pub(crate) fn forward_lower_nograd_with_chunk<D: Device + 'static>(
        &self,
        tape: &mut Tape<D>,
        archive: &MmapArchive,
        ids: &[u32],
        chunk_layers: usize,
    ) -> Result<LowerBoundary> {
        let first_shared = self.cfg.first_kv_shared_layer_idx();
        self.forward_lower_nograd_with_chunk_to(tape, archive, ids, first_shared, chunk_layers)
    }

    /// Run frozen lower layers `0..stop_layer` (`stop_layer <= first_kv_shared`) with explicit chunk size (`>= 1`).
    ///
    /// - When `stop_layer == first_shared`: returns `[1, h]` `h_last`, `ple_upper`, and frozen `slide_kv`/`full_kv`.
    /// - When `stop_layer < first_shared` (`FullKv`): returns `[t, h]` `h_mid` at layer `stop_layer`,
    ///   layer-major `ple_mid` for `stop_layer..first_shared`, `ple_upper`, plus any KV whose source `< stop_layer`.
    pub(crate) fn forward_lower_nograd_with_chunk_to<D: Device + 'static>(
        &self,
        tape: &mut Tape<D>,
        archive: &MmapArchive,
        ids: &[u32],
        stop_layer: usize,
        chunk_layers: usize,
    ) -> Result<LowerBoundary> {
        let t = ids.len();
        let h_dim = self.cfg.hidden_size;
        let ple_d = self.cfg.hidden_size_per_layer_input;
        let first_shared = self.cfg.first_kv_shared_layer_idx();
        let stop_layer = stop_layer.min(first_shared);
        let full_lower = stop_layer == first_shared;
        let chunk = chunk_layers.max(1);

        let settle_step = |tp: &mut Tape<D>| -> Result<()> {
            tp.end_step()?;
            if let Some(vk) = (&mut tp.dev as &mut dyn std::any::Any).downcast_mut::<crate::vk::devtape::VkDevice>() {
                vk.settle()?;
            }
            Ok(())
        };

        let (emb_host, tok_ple_lo_host, tok_ple_hi_host) =
            gather_cpu_inputs(&self.cfg, archive, ids, &self.dtype_name, true)?;

        // -------------------------------------------------------------------
        // Zero frozen layers (`stop_layer == 0`, e.g., tiny synthetic FullKv)
        // -------------------------------------------------------------------
        if stop_layer == 0 {
            let (ple_lower_host, ple_upper_host) = if ple_d > 0 {
                let inputs_embeds = tape.leaf_f32("g4.emb_ple", &[t, h_dim], &emb_host, Life::Step, false)?;
                let (ple_lo_t, ple_hi_t) =
                    self.compute_ple_tensors(tape, &inputs_embeds, &tok_ple_lo_host, &tok_ple_hi_host, t)?;
                let lo_host = match ple_lo_t {
                    Some(ref pl) => tape.dev.download_f32(pl)?,
                    None => Vec::new(),
                };
                let hi_host = match ple_hi_t {
                    Some(ref ph) => tape.dev.download_f32(ph)?,
                    None => Vec::new(),
                };
                settle_step(tape)?;
                (lo_host, hi_host)
            } else {
                (Vec::new(), Vec::new())
            };
            let (h_last, h_mid) = if full_lower {
                (emb_host[(t - 1) * h_dim..t * h_dim].to_vec(), Vec::new())
            } else {
                (Vec::new(), emb_host)
            };
            let ple_mid = pack_ple_mid_layer_major(&ple_lower_host, t, first_shared, 0, ple_d);
            return Ok(LowerBoundary {
                h_last,
                h_mid,
                ple_mid,
                ple_upper: ple_upper_host,
                slide_kv: None,
                full_kv: None,
            });
        }

        // -------------------------------------------------------------------
        // Fast path: ONE single GPU batch for PLE + all `0..stop_layer` layers
        // -------------------------------------------------------------------
        if chunk >= stop_layer {
            let inputs_embeds = tape.leaf_f32("g4.emb_in", &[t, h_dim], &emb_host, Life::Step, false)?;
            let (ple_lo_t, ple_hi_t) =
                self.compute_ple_tensors(tape, &inputs_embeds, &tok_ple_lo_host, &tok_ple_hi_host, t)?;

            let need_slide = (0..stop_layer).any(|i| !self.layers[i].is_full);
            let need_full = (0..stop_layer).any(|i| self.layers[i].is_full);
            let cs_slide = if need_slide {
                let hd = self.cfg.head_dim;
                Some(tape.leaf_f32("g4.cs_slide", &[t, hd], &self.rope_slide_cs[..t * hd], Life::Step, false)?)
            } else {
                None
            };
            let cs_full = if need_full {
                let ghd = self.cfg.global_head_dim;
                Some(tape.leaf_f32("g4.cs_full", &[t, ghd], &self.rope_full_cs[..t * ghd], Life::Step, false)?)
            } else {
                None
            };

            let mut h = inputs_embeds;
            let mut slide_kv_t: Option<(Tensor, Tensor)> = None;
            let mut full_kv_t: Option<(Tensor, Tensor)> = None;
            for i in 0..stop_layer {
                let cs = if self.layers[i].is_full {
                    cs_full.as_ref().expect("cs_full")
                } else {
                    cs_slide.as_ref().expect("cs_slide")
                };
                let ple_i = if let Some(ref pl) = ple_lo_t {
                    let idx: Rc<[u32]> = Rc::from((0..t).map(|row| (row * first_shared + i) as u32).collect::<Vec<_>>());
                    Some(tape.op(Op::GetRows { ids: idx }, &[pl])?)
                } else {
                    None
                };
                let (h_next, k_use, v_use) = self.run_lower_layer(tape, i, t, &h, cs, ple_i.as_ref())?;
                h = h_next;
                if self.last_slide_src == Some(i) {
                    slide_kv_t = Some((k_use.clone(), v_use.clone()));
                }
                if self.last_full_src == Some(i) {
                    full_kv_t = Some((k_use, v_use));
                }
            }

            let (h_last, h_mid) = if full_lower {
                let h_last_t = tape.op(Op::GetRows { ids: Rc::from(vec![(t - 1) as u32]) }, &[&h])?;
                (tape.dev.download_f32(&h_last_t)?, Vec::new())
            } else {
                (Vec::new(), tape.dev.download_f32(&h)?)
            };
            let ple_mid = if !full_lower {
                match ple_lo_t {
                    Some(ref pl) => {
                        let lo_host = tape.dev.download_f32(pl)?;
                        pack_ple_mid_layer_major(&lo_host, t, first_shared, stop_layer, ple_d)
                    }
                    None => Vec::new(),
                }
            } else {
                Vec::new()
            };
            let ple_upper = match ple_hi_t {
                Some(ref ph) => tape.dev.download_f32(ph)?,
                None => Vec::new(),
            };
            let slide_kv = match slide_kv_t {
                Some((ref ks, ref vs)) => Some(self.extract_kv_boundary(tape, ks, vs, true, t)?),
                None => None,
            };
            let full_kv = match full_kv_t {
                Some((ref kf, ref vf)) => Some(self.extract_kv_boundary(tape, kf, vf, false, t)?),
                None => None,
            };
            settle_step(tape)?;
            return Ok(LowerBoundary {
                h_last,
                h_mid,
                ple_mid,
                ple_upper,
                slide_kv,
                full_kv,
            });
        }

        // -------------------------------------------------------------------
        // Multi-chunk path (`t > 512` or explicit smaller chunk): bounded VRAM
        // -------------------------------------------------------------------
        let (ple_lower_host, ple_upper_host) = if ple_d > 0 {
            let inputs_embeds = tape.leaf_f32("g4.emb_ple", &[t, h_dim], &emb_host, Life::Step, false)?;
            let (ple_lo_t, ple_hi_t) =
                self.compute_ple_tensors(tape, &inputs_embeds, &tok_ple_lo_host, &tok_ple_hi_host, t)?;
            let lo_host = match ple_lo_t {
                Some(ref pl) => tape.dev.download_f32(pl)?,
                None => Vec::new(),
            };
            let hi_host = match ple_hi_t {
                Some(ref ph) => tape.dev.download_f32(ph)?,
                None => Vec::new(),
            };
            settle_step(tape)?;
            (lo_host, hi_host)
        } else {
            (Vec::new(), Vec::new())
        };

        let mut h_host = emb_host;
        let mut h_last = Vec::new();
        let mut slide_kv: Option<(Vec<usize>, Vec<f32>, Vec<f32>)> = None;
        let mut full_kv: Option<(Vec<usize>, Vec<f32>, Vec<f32>)> = None;

        let mut chunk_start = 0usize;
        while chunk_start < stop_layer {
            let chunk_end = (chunk_start + chunk).min(stop_layer);
            let mut h = tape.leaf_f32("g4.h_in", &[t, h_dim], &h_host, Life::Step, false)?;
            let need_slide = (chunk_start..chunk_end).any(|i| !self.layers[i].is_full);
            let need_full = (chunk_start..chunk_end).any(|i| self.layers[i].is_full);
            let cs_slide = if need_slide {
                let hd = self.cfg.head_dim;
                Some(tape.leaf_f32("g4.cs_slide", &[t, hd], &self.rope_slide_cs[..t * hd], Life::Step, false)?)
            } else {
                None
            };
            let cs_full = if need_full {
                let ghd = self.cfg.global_head_dim;
                Some(tape.leaf_f32("g4.cs_full", &[t, ghd], &self.rope_full_cs[..t * ghd], Life::Step, false)?)
            } else {
                None
            };

            let mut slide_kv_t: Option<(Tensor, Tensor)> = None;
            let mut full_kv_t: Option<(Tensor, Tensor)> = None;
            for i in chunk_start..chunk_end {
                let cs = if self.layers[i].is_full {
                    cs_full.as_ref().expect("cs_full")
                } else {
                    cs_slide.as_ref().expect("cs_slide")
                };
                let ple_i = if ple_d > 0 {
                    let mut ple_i_host = Vec::with_capacity(t * ple_d);
                    for row in 0..t {
                        let off = (row * first_shared + i) * ple_d;
                        ple_i_host.extend_from_slice(&ple_lower_host[off..off + ple_d]);
                    }
                    Some(tape.leaf_f32(&format!("g4.ple_i.{i}"), &[t, ple_d], &ple_i_host, Life::Step, false)?)
                } else {
                    None
                };
                let (h_next, k_use, v_use) = self.run_lower_layer(tape, i, t, &h, cs, ple_i.as_ref())?;
                h = h_next;
                if self.last_slide_src == Some(i) {
                    slide_kv_t = Some((k_use.clone(), v_use.clone()));
                }
                if self.last_full_src == Some(i) {
                    full_kv_t = Some((k_use, v_use));
                }
            }

            if let Some((ref ks, ref vs)) = slide_kv_t {
                slide_kv = Some(self.extract_kv_boundary(tape, ks, vs, true, t)?);
            }
            if let Some((ref kf, ref vf)) = full_kv_t {
                full_kv = Some(self.extract_kv_boundary(tape, kf, vf, false, t)?);
            }
            if chunk_end == stop_layer && full_lower {
                let h_last_t = tape.op(Op::GetRows { ids: Rc::from(vec![(t - 1) as u32]) }, &[&h])?;
                h_last = tape.dev.download_f32(&h_last_t)?;
            } else {
                h_host = tape.dev.download_f32(&h)?;
            }
            settle_step(tape)?;
            chunk_start = chunk_end;
        }

        let h_mid = if full_lower { Vec::new() } else { h_host };
        let ple_mid = pack_ple_mid_layer_major(&ple_lower_host, t, first_shared, stop_layer, ple_d);
        Ok(LowerBoundary {
            h_last,
            h_mid,
            ple_mid,
            ple_upper: ple_upper_host,
            slide_kv,
            full_kv,
        })
    }

    /// Encode `ids` to final-norm hidden state `[1, hidden_size]` on `tape` with `ckpt_t = 0`.
    pub fn encode_last_for_choice<D: Device + 'static>(
        &self,
        tape: &mut Tape<D>,
        archive: &MmapArchive,
        ids: &[u32],
        lora: Option<&Gemma4Lora>,
    ) -> Result<Tensor> {
        self.encode_last_for_choice_with_ckpt(tape, archive, ids, lora, 0)
    }

    /// Encode `ids` to final-norm hidden state `[1, hidden_size]` on `tape`:
    /// - Under `UpperAttn` / `UpperMlp` / `None`: frozen Phase 1 runs `0..first_kv_shared` (no-grad);
    ///   Phase 2 runs KV-shared layers `first_kv_shared..L` on `T = 1` with exact gradients.
    /// - Under `FullKv`: frozen Phase 1 runs `0..kv_lora_start` (no-grad); Phase 2 runs lower
    ///   KV-producing layers `kv_lora_start..first_kv_shared` on full sequence `T` with exact
    ///   gradients through `q, k, v, o` LoRA (checkpointed per layer when `ckpt_t > 0 && t > ckpt_t`),
    ///   produces live differentiable `slide_kv` / `full_kv`, slices `h` to `T = 1`, and runs upper
    ///   KV-shared layers `first_kv_shared..L` attending directly into those live KV tensors!
    ///
    /// Note: Phase 1 resets the step arena via `tape.end_step()` before Phase 2 starts, so callers
    /// must invoke this at the start of a fresh step (accumulating gradients on persistent buffers
    /// or host memory across micro-batches).
    pub fn encode_last_for_choice_with_ckpt<D: Device + 'static>(
        &self,
        tape: &mut Tape<D>,
        archive: &MmapArchive,
        ids: &[u32],
        lora: Option<&Gemma4Lora>,
        ckpt_t: usize,
    ) -> Result<Tensor> {
        let t = ids.len();
        if t == 0 || t > self.cfg.max_seq {
            bail!("Gemma4Body::encode_last_for_choice: seq {t} out of range 1..={}", self.cfg.max_seq);
        }
        let h_dim = self.cfg.hidden_size;
        let n_heads = self.cfg.num_attention_heads;
        let n_kv = self.cfg.num_key_value_heads;
        let eps = self.cfg.rms_norm_eps;
        let sliding_window = self.cfg.sliding_window;
        let ple_d = self.cfg.hidden_size_per_layer_input;
        let first_shared = self.cfg.first_kv_shared_layer_idx();
        let n_upper = self.cfg.num_hidden_layers - first_shared;
        let stop_layer = match lora {
            Some(lb) => gemma4_kv_lora_start(&self.cfg, lb.scope),
            None => first_shared,
        };

        let boundary = self.forward_lower_nograd_to(tape, archive, ids, stop_layer)?;

        let ple_upper = if ple_d > 0 && n_upper > 0 {
            Some(tape.leaf_f32(
                "g4.ple_up_in",
                &[n_upper, ple_d],
                &boundary.ple_upper,
                Life::Step,
                false,
            )?)
        } else {
            None
        };
        let mut slide_kv = match &boundary.slide_kv {
            Some((sh, k, v)) => Some((
                tape.leaf_f32("g4.ks_in", sh, k, Life::Step, false)?,
                tape.leaf_f32("g4.vs_in", sh, v, Life::Step, false)?,
            )),
            None => None,
        };
        let mut full_kv = match &boundary.full_kv {
            Some((sh, k, v)) => Some((
                tape.leaf_f32("g4.kf_in", sh, k, Life::Step, false)?,
                tape.leaf_f32("g4.vf_in", sh, v, Life::Step, false)?,
            )),
            None => None,
        };

        let mut h = if stop_layer == first_shared {
            tape.leaf_f32("g4.h_last_in", &[1, h_dim], &boundary.h_last, Life::Step, false)?
        } else {
            // Differentiable Phase-2 lower KV-producing layers `stop_layer..first_shared`
            let mut h_seq = tape.leaf_f32("g4.h_mid_in", &[t, h_dim], &boundary.h_mid, Life::Step, false)?;
            let need_slide = (stop_layer..first_shared).any(|i| !self.layers[i].is_full);
            let need_full = (stop_layer..first_shared).any(|i| self.layers[i].is_full);
            let cs_slide = if need_slide {
                let hd = self.cfg.head_dim;
                Some(tape.leaf_f32("g4.cs_slide_p2", &[t, hd], &self.rope_slide_cs[..t * hd], Life::Step, false)?)
            } else {
                None
            };
            let cs_full = if need_full {
                let ghd = self.cfg.global_head_dim;
                Some(tape.leaf_f32("g4.cs_full_p2", &[t, ghd], &self.rope_full_cs[..t * ghd], Life::Step, false)?)
            } else {
                None
            };
            let use_ckpt = ckpt_t > 0 && t > ckpt_t;

            for i in stop_layer..first_shared {
                let cs = if self.layers[i].is_full {
                    cs_full.as_ref().expect("cs_full")
                } else {
                    cs_slide.as_ref().expect("cs_slide")
                };
                let ple_i = if ple_d > 0 {
                    let mid_idx = i - stop_layer;
                    let off = mid_idx * t * ple_d;
                    Some(tape.leaf_f32(
                        &format!("g4.ple_mid.{i}"),
                        &[t, ple_d],
                        &boundary.ple_mid[off..off + t * ple_d],
                        Life::Step,
                        false,
                    )?)
                } else {
                    None
                };
                let layer_lora = lora.map(|lb| lb.for_lower_layer(i));
                let is_slide_src = self.last_slide_src == Some(i);
                let is_full_src = self.last_full_src == Some(i);
                let need_kv = is_slide_src || is_full_src;

                let (h_next, kv_opt) = if use_ckpt {
                    let mut ins: Vec<Tensor> = Vec::with_capacity(9);
                    ins.push(h_seq);
                    let mut push_pair = |p: Option<&(Tensor, Tensor)>| -> Option<(usize, usize)> {
                        p.map(|(a, b)| {
                            let ia = ins.len();
                            ins.push(a.clone());
                            let ib = ins.len();
                            ins.push(b.clone());
                            (ia, ib)
                        })
                    };
                    let (q_idx, k_idx, v_idx, o_idx, scale) = match layer_lora.as_ref() {
                        Some(ll) => (
                            push_pair(ll.q.as_ref()),
                            push_pair(ll.k.as_ref()),
                            push_pair(ll.v.as_ref()),
                            push_pair(ll.o.as_ref()),
                            ll.scale,
                        ),
                        None => (None, None, None, None, 0.0),
                    };
                    let lw_c = self.layers[i].clone();
                    let cs_c = cs.clone();
                    let ple_c = ple_i.clone();
                    let has_lora = q_idx.is_some() || k_idx.is_some() || v_idx.is_some() || o_idx.is_some();
                    let outs = tape.checkpoint(&ins, move |tp, args| {
                        let ll_in = if has_lora {
                            Some(LowerLayerLora {
                                q: q_idx.map(|(a, b)| (args[a].clone(), args[b].clone())),
                                k: k_idx.map(|(a, b)| (args[a].clone(), args[b].clone())),
                                v: v_idx.map(|(a, b)| (args[a].clone(), args[b].clone())),
                                o: o_idx.map(|(a, b)| (args[a].clone(), args[b].clone())),
                                scale,
                            })
                        } else {
                            None
                        };
                        let (hn, ku, vu) = run_lower_layer_core(
                            tp,
                            &lw_c,
                            n_heads,
                            n_kv,
                            eps,
                            sliding_window,
                            t,
                            &args[0],
                            &cs_c,
                            ple_c.as_ref(),
                            ll_in.as_ref(),
                        )?;
                        if need_kv {
                            Ok(vec![hn, ku, vu])
                        } else {
                            Ok(vec![hn])
                        }
                    })?;
                    let kv = if need_kv {
                        Some((outs[1].clone(), outs[2].clone()))
                    } else {
                        None
                    };
                    (outs[0].clone(), kv)
                } else {
                    let (hn, ku, vu) = run_lower_layer_core(
                        tape,
                        &self.layers[i],
                        n_heads,
                        n_kv,
                        eps,
                        sliding_window,
                        t,
                        &h_seq,
                        cs,
                        ple_i.as_ref(),
                        layer_lora.as_ref(),
                    )?;
                    let kv = if need_kv { Some((ku, vu)) } else { None };
                    (hn, kv)
                };

                h_seq = h_next;
                if let Some((ku, vu)) = kv_opt {
                    if is_slide_src {
                        slide_kv = Some(self.trim_slide_kv_on_tape(tape, &ku, &vu, t)?);
                    }
                    if is_full_src {
                        full_kv = Some((ku, vu));
                    }
                }
            }

            tape.op(Op::GetRows { ids: Rc::from(vec![(t - 1) as u32]) }, &[&h_seq])?
        };

        let off_s = (t - 1) * self.cfg.head_dim;
        let cs_slide_last = tape.leaf_f32(
            "g4.cs_s_last",
            &[1, self.cfg.head_dim],
            &self.rope_slide_cs[off_s..off_s + self.cfg.head_dim],
            Life::Step,
            false,
        )?;
        let off_f = (t - 1) * self.cfg.global_head_dim;
        let cs_full_last = tape.leaf_f32(
            "g4.cs_f_last",
            &[1, self.cfg.global_head_dim],
            &self.rope_full_cs[off_f..off_f + self.cfg.global_head_dim],
            Life::Step,
            false,
        )?;

        for i in first_shared..self.cfg.num_hidden_layers {
            let lw = &self.layers[i];
            let hd = lw.head_dim;
            let cs = if lw.is_full { &cs_full_last } else { &cs_slide_last };
            let (k_use, v_use) = if lw.is_full {
                full_kv.as_ref().expect("full_kv")
            } else {
                slide_kv.as_ref().expect("slide_kv")
            };

            // 1. T=1 Self-Attention (`scaling = 1.0`, zero mask!)
            let x_ln = tape_rmsnorm(tape, &h, Some(&lw.input_ln), eps)?;
            let q = tape_linear_lora(tape, &x_ln, &lw.q_proj, lora, i, "q")?;
            let q = tape.op(Op::Reshape { shape: Rc::from(vec![1, n_heads, hd]) }, &[&q])?;
            let q = tape_rmsnorm(tape, &q, Some(&lw.q_norm), eps)?;
            let q = tape.op(Op::RopeTable, &[&q, cs])?;

            let attn = if n_kv == 1 {
                let q2 = tape.op(Op::Reshape { shape: Rc::from(vec![n_heads, hd]) }, &[&q])?;
                let sc = tape.op(Op::Matmul { ta: false, tb: true }, &[&q2, k_use])?;
                let pr = tape.op(Op::SoftmaxSink, &[&sc])?;
                let out = tape.op(Op::Matmul { ta: false, tb: false }, &[&pr, v_use])?;
                tape.op(Op::Reshape { shape: Rc::from(vec![1, n_heads * hd]) }, &[&out])?
            } else {
                let t_k = k_use.shape[1];
                let q3 = tape.op(Op::Permute { perm: Rc::from(vec![1, 0, 2]) }, &[&q])?;
                let k_rep = tape_repeat_kv(tape, k_use, n_kv, n_heads, t_k, hd)?;
                let v_rep = tape_repeat_kv(tape, v_use, n_kv, n_heads, t_k, hd)?;
                let sc = tape.op(Op::Bmm { ta: false, tb: true }, &[&q3, &k_rep])?;
                let pr = tape.op(Op::SoftmaxSink, &[&sc])?;
                let out = tape.op(Op::Bmm { ta: false, tb: false }, &[&pr, &v_rep])?;
                let out = tape.op(Op::Permute { perm: Rc::from(vec![1, 0, 2]) }, &[&out])?;
                tape.op(Op::Reshape { shape: Rc::from(vec![1, n_heads * hd]) }, &[&out])?
            };

            let attn_out = tape_linear_lora(tape, &attn, &lw.o_proj, lora, i, "o")?;
            let attn_out = tape_rmsnorm(tape, &attn_out, Some(&lw.post_attn_ln), eps)?;
            h = tape.op(Op::Add, &[&h, &attn_out])?;

            // 2. T=1 Double-wide GeGLU MLP
            let m_in = tape_rmsnorm(tape, &h, Some(&lw.pre_ffn_ln), eps)?;
            let gate = tape_linear_lora(tape, &m_in, &lw.gate_proj, lora, i, "gate")?;
            let gate = tape_gelu_tanh(tape, &gate)?;
            let up = tape_linear_lora(tape, &m_in, &lw.up_proj, lora, i, "up")?;
            let gu = tape.op(Op::Mul, &[&gate, &up])?;
            let down = tape_linear_lora(tape, &gu, &lw.down_proj, lora, i, "down")?;
            let down = tape_rmsnorm(tape, &down, Some(&lw.post_ffn_ln), eps)?;
            h = tape.op(Op::Add, &[&h, &down])?;

            // 3. T=1 PLE residual
            if ple_d > 0 {
                let pu = ple_upper.as_ref().expect("ple_upper");
                let up_i = (i - first_shared) as u32;
                let ple_i = tape.op(Op::GetRows { ids: Rc::from(vec![up_i]) }, &[pu])?;
                let pg = tape.op(Op::Matmul { ta: false, tb: true }, &[&h, lw.ple_gate.as_ref().unwrap()])?;
                let pg = tape_gelu_tanh(tape, &pg)?;
                let pg = tape.op(Op::Mul, &[&pg, &ple_i])?;
                let pp = tape.op(Op::Matmul { ta: false, tb: true }, &[&pg, lw.ple_proj.as_ref().unwrap()])?;
                let pp = tape_rmsnorm(tape, &pp, lw.post_ple_ln.as_ref(), eps)?;
                h = tape.op(Op::Add, &[&h, &pp])?;
            }

            if (lw.layer_scalar - 1.0).abs() > 1e-12 {
                h = tape.op(Op::Scale(lw.layer_scalar), &[&h])?;
            }
        }

        Ok(tape_rmsnorm(tape, &h, Some(&self.final_norm), eps)?)
    }

    /// Compute `[1, K]` raw letter logits from `[1, h]` final hidden state with optional
    /// differentiable `Op::Softcap { cap }` (matching `Gemma4ForCausalLM::forward`).
    pub fn choice_lm_raw_logits<D: Device + 'static>(
        &self,
        tape: &mut Tape<D>,
        e_letters: &Tensor,
        h_last: &Tensor,
        k: usize,
    ) -> Result<Tensor> {
        let idx: Rc<[u32]> = Rc::from((0..k).map(|i| i as u32).collect::<Vec<_>>());
        let e_k = tape.op(Op::GetRows { ids: idx }, &[e_letters])?;
        let raw = tape.op(Op::Matmul { ta: false, tb: true }, &[h_last, &e_k])?;
        if let Some(cap) = self.cfg.final_logit_softcapping {
            Ok(tape.op(Op::Softcap { cap }, &[&raw])?)
        } else {
            Ok(raw)
        }
    }
}

// ===========================================================================
// Part 3: Pure-Rust Zero-Copy Streaming `lora_choice` Fold-In (`fold-nano-lora`)
// ===========================================================================

static FOLD_TMP_SEQ: AtomicU64 = AtomicU64::new(0);

fn resolve_canonical_target(path: &Path) -> Result<PathBuf> {
    if let Ok(c) = fs::canonicalize(path) {
        return Ok(c);
    }
    let abs = if path.is_absolute() {
        path.to_path_buf()
    } else {
        std::env::current_dir()?.join(path)
    };
    let mut existing = abs.as_path();
    let mut tail: Vec<std::ffi::OsString> = Vec::new();
    while !existing.exists() {
        let Some(name) = existing.file_name() else {
            bail!("cannot resolve path ancestor for {}", path.display());
        };
        tail.push(name.to_os_string());
        let Some(parent) = existing.parent() else {
            bail!("cannot resolve path parent for {}", path.display());
        };
        existing = parent;
    }
    let mut resolved = fs::canonicalize(existing)
        .with_context(|| format!("canonicalize ancestor {}", existing.display()))?;
    for part in tail.into_iter().rev() {
        let p = Path::new(&part);
        match p.components().next() {
            Some(Component::Normal(_)) => resolved.push(part),
            _ => bail!("invalid path component {:?} in {}", part, path.display()),
        }
    }
    Ok(resolved)
}

fn create_unique_secure_tmp(dir: &Path, stem: &str) -> Result<(PathBuf, File)> {
    let pid = std::process::id();
    for _ in 0..64 {
        let seq = FOLD_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let tmp = dir.join(format!(".{stem}.tmp.{pid}.{seq}"));
        let mut opts = OpenOptions::new();
        opts.write(true).create_new(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            opts.mode(0o600);
        }
        match opts.open(&tmp) {
            Ok(f) => return Ok((tmp, f)),
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(e).with_context(|| format!("create temp file {}", tmp.display())),
        }
    }
    bail!("exhausted unique temp file attempts in {}", dir.display());
}

fn write_atomic_secure(dst: &Path, bytes: &[u8]) -> Result<()> {
    let parent = dst
        .parent()
        .ok_or_else(|| anyhow::anyhow!("destination has no parent: {}", dst.display()))?;
    fs::create_dir_all(parent).with_context(|| format!("create dir {}", parent.display()))?;
    let stem = dst.file_name().and_then(|s| s.to_str()).unwrap_or("out");
    let (tmp, mut f) = create_unique_secure_tmp(parent, stem)?;
    let write_res = (|| -> Result<()> {
        f.write_all(bytes)?;
        f.sync_all()?;
        Ok(())
    })();
    drop(f);
    if let Err(e) = write_res {
        let _ = fs::remove_file(&tmp);
        return Err(e);
    }
    if let Err(e) = fs::rename(&tmp, dst) {
        let _ = fs::remove_file(&tmp);
        return Err(e).with_context(|| format!("rename {} -> {}", tmp.display(), dst.display()));
    }
    Ok(())
}

fn st_dtype_name(dt: StDtype) -> Result<&'static str> {
    match dt {
        StDtype::F32 => Ok("F32"),
        StDtype::BF16 => Ok("BF16"),
        StDtype::F16 => Ok("F16"),
        StDtype::F64 => Ok("F64"),
        StDtype::I64 => Ok("I64"),
        StDtype::I32 => Ok("I32"),
        StDtype::I16 => Ok("I16"),
        StDtype::I8 => Ok("I8"),
        StDtype::U64 => Ok("U64"),
        StDtype::U32 => Ok("U32"),
        StDtype::U16 => Ok("U16"),
        StDtype::U8 => Ok("U8"),
        StDtype::BOOL => Ok("BOOL"),
        other => bail!("unsupported safetensors dtype for folding: {other:?}"),
    }
}

fn encode_f32_to_st_dtype(vals: &[f32], dt: StDtype) -> Result<Vec<u8>> {
    match dt {
        StDtype::F32 => {
            let mut out = Vec::with_capacity(vals.len() * 4);
            for (idx, &v) in vals.iter().enumerate() {
                if !v.is_finite() {
                    bail!("non-finite f32 folded weight at index {idx}: {v}");
                }
                out.extend_from_slice(&v.to_le_bytes());
            }
            Ok(out)
        }
        StDtype::BF16 => {
            let mut out = Vec::with_capacity(vals.len() * 2);
            for (idx, &v) in vals.iter().enumerate() {
                let b = bf16::from_f32(v);
                if !b.is_finite() {
                    bail!("bf16 overflow/non-finite folded weight at index {idx}: {v}");
                }
                out.extend_from_slice(&b.to_le_bytes());
            }
            Ok(out)
        }
        StDtype::F16 => {
            let mut out = Vec::with_capacity(vals.len() * 2);
            for (idx, &v) in vals.iter().enumerate() {
                let h = f16::from_f32(v);
                if !h.is_finite() {
                    bail!("f16 overflow/non-finite folded weight at index {idx}: {v}");
                }
                out.extend_from_slice(&h.to_le_bytes());
            }
            Ok(out)
        }
        other => bail!("cannot encode folded weight into unsupported dtype {other:?}"),
    }
}

fn gemma4_lora_base_suffix(mod_name: &str) -> Result<&'static str> {
    match mod_name {
        "q" => Ok("self_attn.q_proj.weight"),
        "k" => Ok("self_attn.k_proj.weight"),
        "v" => Ok("self_attn.v_proj.weight"),
        "o" => Ok("self_attn.o_proj.weight"),
        "gate" => Ok("mlp.gate_proj.weight"),
        "up" => Ok("mlp.up_proj.weight"),
        "down" => Ok("mlp.down_proj.weight"),
        other => bail!("unknown gemma4 lora_choice module {other:?}"),
    }
}

fn validate_relative_normal_path(rel: &str, label: &str) -> Result<PathBuf> {
    if rel.is_empty() {
        bail!("{label} path must not be empty");
    }
    let p = Path::new(rel);
    let mut clean = PathBuf::new();
    let mut count = 0usize;
    for comp in p.components() {
        match comp {
            Component::Normal(seg) => {
                clean.push(seg);
                count += 1;
            }
            other => bail!("refusing unsafe {label} path {rel:?} (disallowed component {other:?})"),
        }
    }
    if count == 0 {
        bail!("{label} path {rel:?} has no normal components");
    }
    Ok(clean)
}

fn ensure_no_symlink_components(root: &Path, rel: &Path) -> Result<PathBuf> {
    let mut cur = root.to_path_buf();
    for comp in rel.components() {
        let Component::Normal(seg) = comp else {
            bail!("unsafe relative path component in {}", rel.display());
        };
        cur.push(seg);
        let md = fs::symlink_metadata(&cur)
            .with_context(|| format!("stat {}", cur.display()))?;
        if md.file_type().is_symlink() {
            bail!("refusing symlink path inside bundle: {}", cur.display());
        }
    }
    Ok(cur)
}

fn copy_regular_dir_atomic(src_dir: &Path, dst_dir: &Path) -> Result<usize> {
    let md = fs::symlink_metadata(src_dir)
        .with_context(|| format!("stat {}", src_dir.display()))?;
    if md.file_type().is_symlink() || !md.is_dir() {
        bail!("refusing non-directory or symlink source dir {}", src_dir.display());
    }
    fs::create_dir_all(dst_dir).with_context(|| format!("create dir {}", dst_dir.display()))?;
    let mut copied = 0usize;
    for entry in fs::read_dir(src_dir).with_context(|| format!("read_dir {}", src_dir.display()))? {
        let entry = entry?;
        let p = entry.path();
        let emd = fs::symlink_metadata(&p)?;
        if emd.file_type().is_symlink() {
            bail!("refusing symlink inside bundle dir: {}", p.display());
        }
        let dst = dst_dir.join(entry.file_name());
        if emd.is_dir() {
            copied += copy_regular_dir_atomic(&p, &dst)?;
        } else if emd.is_file() {
            let bytes = fs::read(&p).with_context(|| format!("read {}", p.display()))?;
            write_atomic_secure(&dst, &bytes)?;
            copied += 1;
        }
    }
    Ok(copied)
}

/// Fold all `lora_choice` adapters mathematically into a Gemma-4 bundle's base linear weights in
/// exact F32 (`W_folded = orig_dtype(f32(W_base) + (alpha / r) * (f32(B) @ f32(A)))`), streaming
/// untouched tensors (including 4.7 GB PLE tables) directly from mmap so host RAM stays low.
///
/// Supports either:
/// - `adapter_path == None`: fold `lora_choice.*` already merged into `bundle_dir/model.safetensors`, OR
/// - `adapter_path == Some(path)`: fold `lora_choice.*` + `choice_lm.log_tau` from an adapter safetensors
///   file directly onto `bundle_dir/model.safetensors`.
pub fn fold_gemma4_choice_lora(
    bundle_dir: &Path,
    adapter_path: Option<&Path>,
    out_bundle_dir: &Path,
) -> Result<serde_json::Value> {
    let in_c = fs::canonicalize(bundle_dir)
        .with_context(|| format!("canonicalize bundle_dir {}", bundle_dir.display()))?;
    let out_c = resolve_canonical_target(out_bundle_dir)?;
    if out_c == in_c || out_c.starts_with(&in_c) || in_c.starts_with(&out_c) {
        bail!(
            "fold_gemma4_choice_lora refused overlapping dirs: bundle={} out={}",
            in_c.display(),
            out_c.display()
        );
    }
    if let Some(ap) = adapter_path {
        let ap_c = fs::canonicalize(ap)
            .with_context(|| format!("canonicalize adapter {}", ap.display()))?;
        if ap_c.starts_with(&out_c) {
            bail!(
                "fold_gemma4_choice_lora refused adapter inside out_bundle: adapter={} out={}",
                ap_c.display(),
                out_c.display()
            );
        }
    }

    let cfg_path = in_c.join("config.json");
    let cfg_md = fs::symlink_metadata(&cfg_path)
        .with_context(|| format!("stat {}", cfg_path.display()))?;
    if cfg_md.file_type().is_symlink() || !cfg_md.is_file() {
        bail!("refusing symlink or non-file config.json in {}", in_c.display());
    }
    let cfg_txt = fs::read_to_string(&cfg_path)
        .with_context(|| format!("read {}", cfg_path.display()))?;
    let cfg: BundleConfig = serde_json::from_str(&cfg_txt)
        .with_context(|| format!("parse {}", cfg_path.display()))?;
    cfg.validate()?;
    let g4 = cfg
        .gemma4
        .as_ref()
        .ok_or_else(|| anyhow::anyhow!("fold_gemma4_choice_lora requires a Gemma-4 bundle"))?;

    let rel_model = validate_relative_normal_path(&cfg.weights.model, "weights.model")?;
    let base_model_path = ensure_no_symlink_components(&in_c, &rel_model)?;
    let base_model_md = fs::symlink_metadata(&base_model_path)
        .with_context(|| format!("stat {}", base_model_path.display()))?;
    if !base_model_md.is_file() {
        bail!("weights.model is not a regular file: {}", base_model_path.display());
    }
    let base_model_c = fs::canonicalize(&base_model_path)
        .with_context(|| format!("canonicalize {}", base_model_path.display()))?;
    if !base_model_c.starts_with(&in_c) {
        bail!(
            "weights.model escapes source bundle: {} not under {}",
            base_model_c.display(),
            in_c.display()
        );
    }
    let base_archive = MmapArchive::open(&base_model_c)?;
    let adapter_archive = match adapter_path {
        Some(p) => Some(MmapArchive::open(p)?),
        None => None,
    };
    let lora_src = adapter_archive.as_ref().unwrap_or(&base_archive);

    if lora_src.contains("lora_choice_on") && !lora_src.read_flag("lora_choice_on")? {
        bail!("lora_choice_on is 0 in {}; refusing to fold disabled adapter", lora_src.path().display());
    }

    // Discover & validate every lora_choice.* tensor; fail closed on unknown keys or orphan A/B.
    let mut expected_lora_keys: BTreeSet<String> = BTreeSet::new();
    let mut lora_pairs: Vec<(usize, &'static str, usize, usize, usize, Vec<f32>, Vec<f32>)> = Vec::new();
    let mut detected_r: Option<usize> = None;

    for i in 0..g4.num_hidden_layers {
        for &m in &GEMMA4_LORA_MODS {
            let ka = format!("lora_choice.b{i}_{m}_A");
            let kb = format!("lora_choice.b{i}_{m}_B");
            let has_a = lora_src.contains(&ka);
            let has_b = lora_src.contains(&kb);
            if has_a != has_b {
                bail!("incomplete LoRA pair at layer {i} module {m}: has_A={has_a} has_B={has_b}");
            }
            if !has_a {
                continue;
            }
            expected_lora_keys.insert(ka.clone());
            expected_lora_keys.insert(kb.clone());
            let (fin, fout) = gemma4_lora_shape(g4, i, m)?;
            let (sa, da) = lora_src.read_f32(&ka, None)?;
            if sa.len() != 2 || sa[1] != fin || sa[0] == 0 {
                bail!("{ka}: shape {sa:?} does not match [r, {fin}]");
            }
            let r = sa[0];
            if let Some(prev) = detected_r {
                if prev != r {
                    bail!("{ka}: rank {r} differs from earlier rank {prev}");
                }
            } else {
                detected_r = Some(r);
            }
            let (_, db) = lora_src.read_f32(&kb, Some(&[fout, r]))?;
            if da.iter().any(|v| !v.is_finite()) || db.iter().any(|v| !v.is_finite()) {
                bail!("non-finite values in LoRA pair {ka}/{kb}");
            }
            lora_pairs.push((i, m, r, fin, fout, da, db));
        }
    }
    for name in lora_src.names() {
        if name.starts_with("lora_choice.") && !expected_lora_keys.contains(&name) {
            bail!("unrecognized lora_choice tensor {name} in {} (refusing silent drop)", lora_src.path().display());
        }
    }
    if lora_pairs.is_empty() {
        bail!("no lora_choice.* pairs found in {}", lora_src.path().display());
    }
    let r = detected_r.expect("non-empty pairs");
    let alpha = if lora_src.contains("lora_choice_alpha") {
        let (sa, v) = lora_src.read_f32("lora_choice_alpha", None)?;
        if v.len() != 1 || !(sa.is_empty() || sa == [1]) || !v[0].is_finite() || v[0] <= 0.0 {
            bail!("lora_choice_alpha must be a finite positive scalar/[1], got shape {sa:?} val {v:?}");
        }
        v[0] as f64
    } else {
        (r as f64) * 2.0
    };
    let scale = alpha / (r as f64);

    // Resolve calibrated choice_lm.log_tau (adapter overrides base if present)
    let log_tau: Option<f32> = if lora_src.contains("choice_lm.log_tau") {
        let v = lora_src.read_scalar_f32("choice_lm.log_tau")?;
        if !v.is_finite() {
            bail!("choice_lm.log_tau is non-finite in {}", lora_src.path().display());
        }
        Some(v)
    } else if base_archive.contains("choice_lm.log_tau") {
        let v = base_archive.read_scalar_f32("choice_lm.log_tau")?;
        if !v.is_finite() {
            bail!("choice_lm.log_tau is non-finite in {}", base_archive.path().display());
        }
        Some(v)
    } else {
        None
    };

    if !base_archive.contains("choice_lm.e_letters") && !lora_src.contains("choice_lm.e_letters") {
        bail!("missing required choice_lm.e_letters tensor in base bundle or adapter");
    }

    // Compute exact F32 folded weights for every touched base matrix
    let n_threads = std::thread::available_parallelism()
        .map(|p| p.get())
        .unwrap_or(1)
        .clamp(1, 16);
    let mut folded_weights: BTreeMap<String, (StDtype, Vec<usize>, Vec<u8>)> = BTreeMap::new();
    let mut max_abs_delta = 0.0f64;

    for (layer_idx, mod_name, rk, fin, fout, da, db) in &lora_pairs {
        let suffix = gemma4_lora_base_suffix(mod_name)?;
        let target_name = format!("{GEMMA4_PREFIX}layers.{layer_idx}.{suffix}");
        let (orig_dt, orig_sh, _) = base_archive.raw_tensor(&target_name)?;
        if orig_sh != [*fout, *fin] {
            bail!(
                "base weight {target_name} shape {orig_sh:?} != expected [{fout}, {fin}]"
            );
        }
        let (_, mut w_f32) = base_archive.read_f32(&target_name, Some(&[*fout, *fin]))?;
        let rows_per = fout.div_ceil(n_threads).max(1);
        let pair_max = std::thread::scope(|s| {
            let mut handles = Vec::new();
            for (ci, w_chunk) in w_f32.chunks_mut(rows_per * fin).enumerate() {
                let o0 = ci * rows_per;
                let o_cnt = w_chunk.len() / fin;
                let a_ref = da.as_slice();
                let b_ref = db.as_slice();
                let rk = *rk;
                let fin = *fin;
                handles.push(s.spawn(move || -> Result<f64> {
                    let mut local_max = 0.0f64;
                    for lo in 0..o_cnt {
                        let o = o0 + lo;
                        let b_row = &b_ref[o * rk..(o + 1) * rk];
                        let w_row = &mut w_chunk[lo * fin..(lo + 1) * fin];
                        for j in 0..fin {
                            let mut dot = 0.0f64;
                            for k in 0..rk {
                                dot += (b_row[k] as f64) * (a_ref[k * fin + j] as f64);
                            }
                            let delta = scale * dot;
                            let ad = delta.abs();
                            if ad > local_max {
                                local_max = ad;
                            }
                            let next = (w_row[j] as f64) + delta;
                            let next_f32 = next as f32;
                            if !next.is_finite() || !next_f32.is_finite() {
                                bail!("non-finite folded weight at row {o} col {j}");
                            }
                            w_row[j] = next_f32;
                        }
                    }
                    Ok(local_max)
                }));
            }
            let mut mx = 0.0f64;
            for h in handles {
                let v = h.join().expect("fold worker panicked")?;
                if v > mx {
                    mx = v;
                }
            }
            Ok::<f64, anyhow::Error>(mx)
        })?;
        if pair_max > max_abs_delta {
            max_abs_delta = pair_max;
        }
        let encoded = encode_f32_to_st_dtype(&w_f32, orig_dt)?;
        folded_weights.insert(target_name, (orig_dt, vec![*fout, *fin], encoded));
    }

    // Build streaming safetensors plan: untouched base tensors stream straight from mmap!
    enum OutSrc {
        BaseMmap(String),
        AdapterMmap(String),
        Owned(Vec<u8>),
    }
    struct OutEntry {
        name: String,
        dtype: StDtype,
        shape: Vec<usize>,
        byte_len: usize,
        src: OutSrc,
    }

    let mut entries: Vec<OutEntry> = Vec::new();
    let mut emitted: BTreeSet<String> = BTreeSet::new();

    for name in base_archive.names() {
        let drop_key = name.starts_with("lora_choice.")
            || name == "lora_choice_on"
            || name == "lora_choice_alpha"
            || name == "choice_lm_on"
            || name == "choice_lm.log_tau";
        if drop_key {
            continue;
        }
        if let Some((dt, sh, bytes)) = folded_weights.remove(&name) {
            let blen = bytes.len();
            entries.push(OutEntry {
                name: name.clone(),
                dtype: dt,
                shape: sh,
                byte_len: blen,
                src: OutSrc::Owned(bytes),
            });
            emitted.insert(name);
        } else {
            let (dt, sh, raw) = base_archive.raw_tensor(&name)?;
            entries.push(OutEntry {
                name: name.clone(),
                dtype: dt,
                shape: sh.to_vec(),
                byte_len: raw.len(),
                src: OutSrc::BaseMmap(name.clone()),
            });
            emitted.insert(name);
        }
    }
    if !folded_weights.is_empty() {
        let leftover: Vec<&String> = folded_weights.keys().collect();
        bail!("folded weights did not match base archive tensors: {leftover:?}");
    }
    if !emitted.contains("choice_lm.e_letters") && lora_src.contains("choice_lm.e_letters") {
        let (dt, sh, raw) = lora_src.raw_tensor("choice_lm.e_letters")?;
        entries.push(OutEntry {
            name: "choice_lm.e_letters".to_string(),
            dtype: dt,
            shape: sh.to_vec(),
            byte_len: raw.len(),
            src: OutSrc::AdapterMmap("choice_lm.e_letters".to_string()),
        });
    }
    entries.push(OutEntry {
        name: "choice_lm_on".to_string(),
        dtype: StDtype::F32,
        shape: vec![1],
        byte_len: 4,
        src: OutSrc::Owned(1.0f32.to_le_bytes().to_vec()),
    });
    if let Some(lt) = log_tau {
        entries.push(OutEntry {
            name: "choice_lm.log_tau".to_string(),
            dtype: StDtype::F32,
            shape: vec![1],
            byte_len: 4,
            src: OutSrc::Owned(lt.to_le_bytes().to_vec()),
        });
    }
    entries.sort_by(|a, b| a.name.cmp(&b.name));

    // Preserve __metadata__ from base (plus adapter sheet if present) & stamp fold provenance
    let mut meta = base_archive.metadata()?;
    if let Some(ref aa) = adapter_archive {
        if let Ok(am) = aa.metadata() {
            if let Some(sheet) = am.get("choice_v2_sheet") {
                meta.insert("choice_v2_sheet".to_string(), sheet.clone());
            }
        }
    }
    meta.insert("folded_lora_choice".to_string(), "true".to_string());
    meta.insert("folded_lora_pairs".to_string(), lora_pairs.len().to_string());
    meta.insert("folded_lora_rank".to_string(), r.to_string());
    meta.insert("folded_lora_alpha".to_string(), format!("{alpha:.6}"));

    let mut hdr_map = serde_json::Map::new();
    let mut meta_obj = serde_json::Map::new();
    for (k, v) in &meta {
        meta_obj.insert(k.clone(), serde_json::Value::String(v.clone()));
    }
    hdr_map.insert("__metadata__".to_string(), serde_json::Value::Object(meta_obj));

    let mut cur_off: usize = 0;
    for e in &entries {
        let end_off = cur_off
            .checked_add(e.byte_len)
            .ok_or_else(|| anyhow::anyhow!("safetensors output byte offset overflow"))?;
        let mut t_obj = serde_json::Map::new();
        t_obj.insert("dtype".to_string(), serde_json::Value::String(st_dtype_name(e.dtype)?.to_string()));
        t_obj.insert("shape".to_string(), serde_json::json!(e.shape));
        t_obj.insert("data_offsets".to_string(), serde_json::json!([cur_off, end_off]));
        hdr_map.insert(e.name.clone(), serde_json::Value::Object(t_obj));
        cur_off = end_off;
    }

    let mut hdr_bytes = serde_json::to_vec(&serde_json::Value::Object(hdr_map))?;
    while hdr_bytes.len() % 8 != 0 {
        hdr_bytes.push(b' ');
    }

    fs::create_dir_all(&out_c).with_context(|| format!("create out_bundle {}", out_c.display()))?;
    let out_model_path = out_c.join(&rel_model);
    let out_model_c = resolve_canonical_target(&out_model_path)?;
    if !out_model_c.starts_with(&out_c) {
        bail!(
            "output weights.model escapes out_bundle: {} not under {}",
            out_model_c.display(),
            out_c.display()
        );
    }
    if let Some(p) = out_model_c.parent() {
        fs::create_dir_all(p)?;
    }
    let stem = out_model_c
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("model.safetensors");
    let (tmp_model, tmp_file) = create_unique_secure_tmp(
        out_model_c.parent().unwrap_or(&out_c),
        stem,
    )?;

    let stream_res = (|| -> Result<u64> {
        let mut w = BufWriter::with_capacity(4 * 1024 * 1024, tmp_file);
        w.write_all(&(hdr_bytes.len() as u64).to_le_bytes())?;
        w.write_all(&hdr_bytes)?;
        for e in &entries {
            let slice: &[u8] = match &e.src {
                OutSrc::BaseMmap(k) => base_archive.raw_tensor(k)?.2,
                OutSrc::AdapterMmap(k) => lora_src.raw_tensor(k)?.2,
                OutSrc::Owned(b) => b.as_slice(),
            };
            if slice.len() != e.byte_len {
                bail!("internal byte length mismatch for {}", e.name);
            }
            for chunk in slice.chunks(16 * 1024 * 1024) {
                w.write_all(chunk)?;
            }
        }
        w.flush()?;
        let inner = w.into_inner().map_err(|e| anyhow::anyhow!("flush writer: {}", e.error()))?;
        inner.sync_all()?;
        Ok(8 + hdr_bytes.len() as u64 + cur_off as u64)
    })();
    let model_bytes = match stream_res {
        Ok(n) => n,
        Err(e) => {
            let _ = fs::remove_file(&tmp_model);
            return Err(e);
        }
    };
    if let Err(e) = fs::rename(&tmp_model, &out_model_c) {
        let _ = fs::remove_file(&tmp_model);
        return Err(e).with_context(|| format!("rename {} -> {}", tmp_model.display(), out_model_c.display()));
    }

    // Verify the streamed safetensors file parses cleanly before finishing
    let _verify = MmapArchive::open(&out_model_c)
        .context("verify written folded model.safetensors")?;

    // Update config.json preserving untouched keys (e.g. omitted default_temps)
    let mut cfg_val: serde_json::Value = serde_json::from_str(&cfg_txt)?;
    if let Some(obj) = cfg_val.as_object_mut() {
        let mut heads: Vec<String> = obj
            .get("active_heads")
            .and_then(|v| v.as_array())
            .map(|arr| {
                arr.iter()
                    .filter_map(|v| v.as_str().map(ToString::to_string))
                    .filter(|h| h != "lora_choice")
                    .collect()
            })
            .unwrap_or_default();
        if !heads.iter().any(|h| h == "choice_lm") {
            heads.push("choice_lm".to_string());
        }
        obj.insert(
            "active_heads".to_string(),
            serde_json::Value::Array(heads.into_iter().map(serde_json::Value::String).collect()),
        );
    }
    let out_cfg_bytes = serde_json::to_vec_pretty(&cfg_val)?;
    write_atomic_secure(&out_c.join("config.json"), &out_cfg_bytes)?;

    // Copy optional directories (`tokenizers/`, `profiles/`) and `LICENSE` securely via symlink_metadata
    for dir_name in ["tokenizers", "profiles"] {
        let src_dir = in_c.join(dir_name);
        match fs::symlink_metadata(&src_dir) {
            Ok(_) => {
                copy_regular_dir_atomic(&src_dir, &out_c.join(dir_name))?;
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
            Err(e) => return Err(e).with_context(|| format!("stat {}", src_dir.display())),
        }
    }
    let src_lic = in_c.join("LICENSE");
    match fs::symlink_metadata(&src_lic) {
        Ok(lmd) => {
            if lmd.file_type().is_symlink() || !lmd.is_file() {
                bail!("refusing symlink/non-file LICENSE in {}", in_c.display());
            }
            let lic_bytes = fs::read(&src_lic)?;
            write_atomic_secure(&out_c.join("LICENSE"), &lic_bytes)?;
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
        Err(e) => return Err(e).with_context(|| format!("stat {}", src_lic.display())),
    }

    Ok(serde_json::json!({
        "out_bundle": out_c.display().to_string(),
        "tensors_written": entries.len(),
        "folded_pairs": lora_pairs.len(),
        "lora_rank": r,
        "lora_alpha": alpha,
        "max_abs_delta": max_abs_delta,
        "log_tau": log_tau,
        "model_bytes": model_bytes,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cpu::CpuDevice;
    use safetensors::{serialize, tensor::TensorView};
    use std::collections::HashMap;

    fn b64_encode(bytes: &[u8]) -> String {
        const TABLE: &[u8; 64] =
            b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        let mut out = String::with_capacity((bytes.len() + 2) / 3 * 4);
        for chunk in bytes.chunks(3) {
            let b0 = chunk[0] as u32;
            let b1 = if chunk.len() > 1 { chunk[1] as u32 } else { 0 };
            let b2 = if chunk.len() > 2 { chunk[2] as u32 } else { 0 };
            let n = (b0 << 16) | (b1 << 8) | b2;
            out.push(TABLE[((n >> 18) & 63) as usize] as char);
            out.push(TABLE[((n >> 12) & 63) as usize] as char);
            out.push(if chunk.len() > 1 { TABLE[((n >> 6) & 63) as usize] as char } else { '=' });
            out.push(if chunk.len() > 2 { TABLE[(n & 63) as usize] as char } else { '=' });
        }
        out
    }

    fn png_chunk(ctype: &[u8; 4], data: &[u8], out: &mut Vec<u8>) {
        out.extend_from_slice(&(data.len() as u32).to_be_bytes());
        out.extend_from_slice(ctype);
        out.extend_from_slice(data);
        let mut c_in = Vec::with_capacity(4 + data.len());
        c_in.extend_from_slice(ctype);
        c_in.extend_from_slice(data);
        out.extend_from_slice(&crc32_ieee(&c_in).to_be_bytes());
    }

    fn encode_test_png(width: u32, height: u32, color_type: u8, raw_rows: &[Vec<u8>]) -> Vec<u8> {
        let mut scanlines = Vec::new();
        for (y, row) in raw_rows.iter().enumerate() {
            // Alternate None (0) and Sub (1) filter to exercise unfiltering
            if y % 2 == 1 && color_type == 2 && row.len() >= 3 {
                scanlines.push(1);
                for x in 0..row.len() {
                    let left = if x >= 3 { row[x - 3] } else { 0 };
                    scanlines.push(row[x].wrapping_sub(left));
                }
            } else {
                scanlines.push(0);
                scanlines.extend_from_slice(row);
            }
        }
        let mut z = vec![0x78, 0x01];
        let mut rem = scanlines.as_slice();
        loop {
            let take = rem.len().min(65535);
            let is_last = take == rem.len();
            z.push(if is_last { 1 } else { 0 });
            let l = take as u16;
            z.extend_from_slice(&l.to_le_bytes());
            z.extend_from_slice(&(!l).to_le_bytes());
            z.extend_from_slice(&rem[..take]);
            rem = &rem[take..];
            if is_last {
                break;
            }
        }
        z.extend_from_slice(&adler32(&scanlines).to_be_bytes());

        let mut png = vec![137, 80, 78, 71, 13, 10, 26, 10];
        let mut ihdr = Vec::with_capacity(13);
        ihdr.extend_from_slice(&width.to_be_bytes());
        ihdr.extend_from_slice(&height.to_be_bytes());
        ihdr.push(8);
        ihdr.push(color_type);
        ihdr.extend_from_slice(&[0, 0, 0]);
        png_chunk(b"IHDR", &ihdr, &mut png);
        png_chunk(b"IDAT", &z, &mut png);
        png_chunk(b"IEND", &[], &mut png);
        png
    }

    fn encode_test_wav_pcm16(sample_rate: u32, channels: u16, samples: &[i16]) -> Vec<u8> {
        let data_bytes = (samples.len() * 2) as u32;
        let riff_len = 36 + data_bytes;
        let mut wav = Vec::with_capacity(44 + data_bytes as usize);
        wav.extend_from_slice(b"RIFF");
        wav.extend_from_slice(&riff_len.to_le_bytes());
        wav.extend_from_slice(b"WAVE");
        wav.extend_from_slice(b"fmt ");
        wav.extend_from_slice(&16u32.to_le_bytes());
        wav.extend_from_slice(&1u16.to_le_bytes());
        wav.extend_from_slice(&channels.to_le_bytes());
        wav.extend_from_slice(&sample_rate.to_le_bytes());
        let byte_rate = sample_rate * (channels as u32) * 2;
        wav.extend_from_slice(&byte_rate.to_le_bytes());
        wav.extend_from_slice(&(channels * 2).to_le_bytes());
        wav.extend_from_slice(&16u16.to_le_bytes());
        wav.extend_from_slice(b"data");
        wav.extend_from_slice(&data_bytes.to_le_bytes());
        for &s in samples {
            wav.extend_from_slice(&s.to_le_bytes());
        }
        wav
    }

    #[test]
    fn gemma4_full_layer_proportional_rope_split_half_basis() {
        // Check Gemma-4 full-attention proportional RoPE (head_dim=512, partial=0.25 -> 64 pairs)
        // at basis indices 0, 63, 64, 256, 319, 320 at nonzero position pos=7.
        let hd = 512usize;
        let pos = 7usize;
        let theta = 1_000_000.0f64;
        let cs = build_rope_cs(pos + 1, hd, theta, 0.25);
        let mut ctx = InferCtx::new(CpuDevice::<f32>::new());

        for idx in [0usize, 63, 64, 256, 319, 320] {
            let mut x = vec![0.0f32; (pos + 1) * hd];
            x[pos * hd + idx] = 1.0;
            let mut s = ctx.scope();
            let tx = s.input(&[pos + 1, 1, hd], &x).unwrap();
            let tcs = s.input(&[pos + 1, hd], &cs).unwrap();
            let ty = s.op(Op::RopeTable, &[&tx, &tcs]).unwrap();
            let out = s.download_f32(&ty).unwrap();
            let row = &out[pos * hd..(pos + 1) * hd];

            match idx {
                0 => {
                    let ang = (pos as f64) * 1.0;
                    assert!((row[0] - ang.cos() as f32).abs() < 1e-5);
                    assert!((row[256] - ang.sin() as f32).abs() < 1e-5);
                }
                63 => {
                    let ang = (pos as f64) / theta.powf((2 * 63) as f64 / 512.0);
                    assert!((row[63] - ang.cos() as f32).abs() < 1e-5);
                    assert!((row[256 + 63] - ang.sin() as f32).abs() < 1e-5);
                }
                256 => {
                    let ang = (pos as f64) * 1.0;
                    assert!((row[0] + ang.sin() as f32).abs() < 1e-5);
                    assert!((row[256] - ang.cos() as f32).abs() < 1e-5);
                }
                319 => {
                    let ang = (pos as f64) / theta.powf((2 * 63) as f64 / 512.0);
                    assert!((row[63] + ang.sin() as f32).abs() < 1e-5);
                    assert!((row[319] - ang.cos() as f32).abs() < 1e-5);
                }
                64 | 320 => {
                    // Unrotated half indices remain exact identity
                    assert!((row[idx] - 1.0).abs() < 1e-6, "idx {idx} was modified: {}", row[idx]);
                }
                _ => unreachable!(),
            }
        }
    }

    #[test]
    fn gemma4_clean_room_codecs_and_refusals() {
        // 1. RGB PNG with alternating Sub filter
        let png_bytes = encode_test_png(
            2,
            2,
            2,
            &[
                vec![255, 0, 0, 0, 255, 0],
                vec![0, 0, 255, 128, 128, 128],
            ],
        );
        let digest = sha256_hex(&png_bytes);
        let inp = MediaInput {
            media_type: "image".into(),
            data: format!("data:image/png;base64,{}", b64_encode(&png_bytes)),
            format: None,
            sha256: Some(digest.clone()),
            sample_rate: None,
            width: None,
            height: None,
            num_soft_tokens: None,
        };
        let (dec, got_sha) = decode_media_input(&inp).unwrap();
        assert_eq!(got_sha, digest);
        match dec {
            DecodedMedia::Image(img) => {
                assert_eq!((img.width, img.height), (2, 2));
                assert!((img.rgb_f32[0] - 1.0).abs() < 1e-5);
                assert!((img.rgb_f32[4] - 1.0).abs() < 1e-5);
                assert!((img.rgb_f32[8] - 1.0).abs() < 1e-5);
                assert!((img.rgb_f32[9] - 128.0 / 255.0).abs() < 1e-5);
            }
            _ => panic!("expected image"),
        }

        // 2. RGBA PNG drops alpha matching PIL RGB conversion
        let rgba_bytes = encode_test_png(1, 1, 6, &[vec![64, 128, 192, 50]]);
        let dec_rgba = decode_png(&rgba_bytes).unwrap();
        assert!((dec_rgba.rgb_f32[0] - 64.0 / 255.0).abs() < 1e-5);
        assert!((dec_rgba.rgb_f32[1] - 128.0 / 255.0).abs() < 1e-5);
        assert!((dec_rgba.rgb_f32[2] - 192.0 / 255.0).abs() < 1e-5);

        // 3. WAV PCM16 8 kHz mono -> linearly resampled to 16 kHz
        let wav_bytes = encode_test_wav_pcm16(8000, 1, &[0, 16384, -16384, 0]);
        let aud_inp = MediaInput {
            media_type: "audio".into(),
            data: format!("data:audio/wav;base64,{}", b64_encode(&wav_bytes)),
            format: None,
            sha256: None,
            sample_rate: None,
            width: None,
            height: None,
            num_soft_tokens: None,
        };
        match decode_media_input(&aud_inp).unwrap().0 {
            DecodedMedia::Audio(aud) => assert_eq!(aud.samples_16k.len(), 8),
            _ => panic!("expected audio"),
        }

        // 4. Explicit codec refusals (JPEG, MP3, WebP, OGG)
        for (kind, fmt, bytes) in [
            ("image", Some("image/jpeg"), vec![0xFF, 0xD8, 0xFF, 0xE0]),
            ("image", None, b"RIFF\x00\x00\x00\x00WEBP".to_vec()),
            ("audio", Some("mp3"), b"ID3\x03\x00".to_vec()),
            ("audio", None, b"OggS\x00\x02".to_vec()),
        ] {
            let bad = MediaInput {
                media_type: kind.into(),
                data: b64_encode(&bytes),
                format: fmt.map(str::to_string),
                sha256: None,
                sample_rate: None,
                width: None,
                height: None,
                num_soft_tokens: None,
            };
            let err = decode_media_input(&bad).unwrap_err().to_string();
            assert!(err.contains("Unsupported Media Codec"), "missing codec refusal: {err}");
        }
    }

    #[test]
    fn gemma4_vision_resize_budget_rectangular_and_padded_tokens() {
        let vc = Gemma4VisionConfig::default();
        // 256x256 square with budget=280, patch=16, pool=3 -> 768x768 (2304 patches -> 256 soft tokens)
        let sq = DecodedImage {
            width: 256,
            height: 256,
            rgb_f32: vec![0.25; 256 * 256 * 3],
        };
        let prep_sq = preprocess_image_to_patches(&sq, &vc, None).unwrap();
        assert_eq!((prep_sq.grid_w, prep_sq.grid_h), (48, 48));
        assert_eq!(prep_sq.coords_xy.len(), 2304);
        assert_eq!(prep_sq.target_soft_tokens, 256);

        // Rectangular 640x320 preserves ~2:1 aspect ratio within 280 soft tokens
        let rect = DecodedImage {
            width: 640,
            height: 320,
            rgb_f32: vec![0.5; 640 * 320 * 3],
        };
        let prep_rect = preprocess_image_to_patches(&rect, &vc, None).unwrap();
        assert!(prep_rect.grid_w > prep_rect.grid_h);
        assert!(prep_rect.target_soft_tokens <= 280);
        assert_eq!(prep_rect.coords_xy.len(), prep_rect.grid_w * prep_rect.grid_h);

        // Synthetic tiny vision encoder with padded patches (-1, -1) -> only unpadded soft tokens kept
        let small_vc = Gemma4VisionConfig {
            hidden_size: 8,
            num_hidden_layers: 1,
            num_attention_heads: 2,
            num_key_value_heads: 2,
            head_dim: 4,
            intermediate_size: 16,
            patch_size: 2,
            pooling_kernel_size: 3,
            position_embedding_size: 16,
            max_soft_tokens: 4,
            use_clipped_linears: false,
            ..Gemma4VisionConfig::default()
        };
        let p_dim = 3 * 2 * 2;
        let mut tensors: HashMap<String, Vec<f32>> = HashMap::new();
        let mut shapes: HashMap<String, Vec<usize>> = HashMap::new();
        let mut add = |k: &str, sh: &[usize], val: f32| {
            let n: usize = sh.iter().product();
            tensors.insert(k.to_string(), vec![val; n]);
            shapes.insert(k.to_string(), sh.to_vec());
        };
        add("model.vision_tower.patch_embedder.input_proj.weight", &[8, p_dim], 0.05);
        add("model.vision_tower.patch_embedder.position_embedding_table", &[2, 16, 8], 0.01);
        add("model.vision_tower.encoder.layers.0.input_layernorm.weight", &[8], 1.0);
        add("model.vision_tower.encoder.layers.0.post_attention_layernorm.weight", &[8], 1.0);
        add("model.vision_tower.encoder.layers.0.pre_feedforward_layernorm.weight", &[8], 1.0);
        add("model.vision_tower.encoder.layers.0.post_feedforward_layernorm.weight", &[8], 1.0);
        add("model.vision_tower.encoder.layers.0.self_attn.q_norm.weight", &[4], 1.0);
        add("model.vision_tower.encoder.layers.0.self_attn.k_norm.weight", &[4], 1.0);
        add("model.vision_tower.encoder.layers.0.self_attn.q_proj.linear.weight", &[8, 8], 0.05);
        add("model.vision_tower.encoder.layers.0.self_attn.k_proj.linear.weight", &[8, 8], 0.05);
        add("model.vision_tower.encoder.layers.0.self_attn.v_proj.linear.weight", &[8, 8], 0.05);
        add("model.vision_tower.encoder.layers.0.self_attn.o_proj.linear.weight", &[8, 8], 0.05);
        add("model.vision_tower.encoder.layers.0.mlp.gate_proj.linear.weight", &[16, 8], 0.05);
        add("model.vision_tower.encoder.layers.0.mlp.up_proj.linear.weight", &[16, 8], 0.05);
        add("model.vision_tower.encoder.layers.0.mlp.down_proj.linear.weight", &[8, 16], 0.05);
        add("model.embed_vision.embedding_projection.weight", &[16, 8], 0.05);

        let raw_bytes: HashMap<String, Vec<u8>> = tensors
            .iter()
            .map(|(k, v)| {
                let b: Vec<u8> = v.iter().flat_map(|f| f.to_le_bytes()).collect();
                (k.clone(), b)
            })
            .collect();
        let views: HashMap<String, TensorView<'_>> = raw_bytes
            .iter()
            .map(|(k, b)| {
                (
                    k.clone(),
                    TensorView::new(StDtype::F32, shapes[k].clone(), b).unwrap(),
                )
            })
            .collect();
        let st_bytes = serialize(&views, None).unwrap();
        let tmp = tempfile::tempdir().unwrap();
        let st_path = tmp.path().join("vis.safetensors");
        std::fs::write(&st_path, &st_bytes).unwrap();
        let archive = MmapArchive::open(&st_path).unwrap();

        let mut ctx = InferCtx::new(CpuDevice::<f32>::new());
        let vw = Gemma4VisionWeights::load(&mut ctx, &archive, &small_vc, 16, false).unwrap();

        // 2x1 soft grid = 18 patches; pad 2nd soft bin completely (-1, -1) -> only 1 valid soft token output!
        let mut coords = Vec::with_capacity(18);
        let mut pad_mask = Vec::with_capacity(18);
        for py in 0..3 {
            for px in 0..6 {
                if px >= 3 {
                    coords.push((-1, -1));
                    pad_mask.push(true);
                } else {
                    coords.push((px as i32, py as i32));
                    pad_mask.push(false);
                }
            }
        }
        let patches = vec![0.4f32; 18 * p_dim];
        let out = vw.forward_patches(&mut ctx, &patches, &coords, &pad_mask, 2).unwrap();
        assert_eq!(out.len(), 16, "padded soft bin must be stripped leaving 1*16 floats");
        assert!(out.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn gemma4_audio_mel_and_masked_valid_soft_tokens() {
        let ac = Gemma4AudioConfig {
            hidden_size: 8,
            num_hidden_layers: 1,
            num_attention_heads: 2,
            head_dim: 4,
            subsampling_conv_channels: vec![4, 4],
            conv_kernel_size: 3,
            attention_chunk_size: 4,
            attention_context_left: 3,
            attention_context_right: 0,
            attention_logit_cap: 50.0,
            residual_weight: 0.5,
            gradient_clipping: 1e10,
            rms_norm_eps: 1e-6,
            use_clipped_linears: false,
            output_proj_dims: 12,
            input_feat_size: 8,
            max_mel_frames: 64,
        };
        // Also test 128-mel extraction on synthetic 16 kHz sine clip
        let mel_cfg = Gemma4AudioConfig::default();
        let clip: Vec<f32> = (0..1600).map(|i| (i as f32 * 0.1).sin() * 0.5).collect();
        let mel_real = compute_log_mel_128(&clip, &mel_cfg).unwrap();
        assert_eq!(mel_real.n_mels, 128);
        assert_eq!(mel_real.n_frames, (1600 - 320) / 160 + 1);

        let mut tensors: HashMap<String, Vec<f32>> = HashMap::new();
        let mut shapes: HashMap<String, Vec<usize>> = HashMap::new();
        let mut add = |k: &str, sh: &[usize], val: f32| {
            let n: usize = sh.iter().product();
            tensors.insert(k.to_string(), vec![val; n]);
            shapes.insert(k.to_string(), sh.to_vec());
        };
        add("model.audio_tower.subsample_conv_projection.layer0.conv.weight", &[4, 1, 3, 3], 0.05);
        add("model.audio_tower.subsample_conv_projection.layer0.norm.weight", &[4], 1.0);
        add("model.audio_tower.subsample_conv_projection.layer1.conv.weight", &[4, 4, 3, 3], 0.05);
        add("model.audio_tower.subsample_conv_projection.layer1.norm.weight", &[4], 1.0);
        add("model.audio_tower.subsample_conv_projection.input_proj_linear.weight", &[8, 8], 0.05);
        add("model.audio_tower.layers.0.feed_forward1.pre_layer_norm.weight", &[8], 1.0);
        add("model.audio_tower.layers.0.feed_forward1.post_layer_norm.weight", &[8], 1.0);
        add("model.audio_tower.layers.0.feed_forward1.ffw_layer_1.linear.weight", &[32, 8], 0.05);
        add("model.audio_tower.layers.0.feed_forward1.ffw_layer_2.linear.weight", &[8, 32], 0.05);
        add("model.audio_tower.layers.0.feed_forward2.pre_layer_norm.weight", &[8], 1.0);
        add("model.audio_tower.layers.0.feed_forward2.post_layer_norm.weight", &[8], 1.0);
        add("model.audio_tower.layers.0.feed_forward2.ffw_layer_1.linear.weight", &[32, 8], 0.05);
        add("model.audio_tower.layers.0.feed_forward2.ffw_layer_2.linear.weight", &[8, 32], 0.05);
        add("model.audio_tower.layers.0.norm_pre_attn.weight", &[8], 1.0);
        add("model.audio_tower.layers.0.norm_post_attn.weight", &[8], 1.0);
        add("model.audio_tower.layers.0.norm_out.weight", &[8], 1.0);
        add("model.audio_tower.layers.0.self_attn.q_proj.linear.weight", &[8, 8], 0.05);
        add("model.audio_tower.layers.0.self_attn.k_proj.linear.weight", &[8, 8], 0.05);
        add("model.audio_tower.layers.0.self_attn.v_proj.linear.weight", &[8, 8], 0.05);
        add("model.audio_tower.layers.0.self_attn.post.linear.weight", &[8, 8], 0.05);
        add("model.audio_tower.layers.0.self_attn.relative_k_proj.weight", &[8, 8], 0.05);
        add("model.audio_tower.layers.0.self_attn.per_dim_scale", &[4], 0.0);
        add("model.audio_tower.layers.0.lconv1d.pre_layer_norm.weight", &[8], 1.0);
        add("model.audio_tower.layers.0.lconv1d.conv_norm.weight", &[8], 1.0);
        add("model.audio_tower.layers.0.lconv1d.linear_start.linear.weight", &[16, 8], 0.05);
        add("model.audio_tower.layers.0.lconv1d.linear_end.linear.weight", &[8, 8], 0.05);
        add("model.audio_tower.layers.0.lconv1d.depthwise_conv1d.weight", &[8, 1, 3], 0.05);
        add("model.audio_tower.output_proj.weight", &[12, 8], 0.05);
        add("model.audio_tower.output_proj.bias", &[12], 0.0);
        add("model.embed_audio.embedding_projection.weight", &[16, 12], 0.05);

        let raw_bytes: HashMap<String, Vec<u8>> = tensors
            .iter()
            .map(|(k, v)| (k.clone(), v.iter().flat_map(|f| f.to_le_bytes()).collect()))
            .collect();
        let views: HashMap<String, TensorView<'_>> = raw_bytes
            .iter()
            .map(|(k, b)| (k.clone(), TensorView::new(StDtype::F32, shapes[k].clone(), b).unwrap()))
            .collect();
        let st_bytes = serialize(&views, None).unwrap();
        let tmp = tempfile::tempdir().unwrap();
        let st_path = tmp.path().join("aud.safetensors");
        std::fs::write(&st_path, &st_bytes).unwrap();
        let archive = MmapArchive::open(&st_path).unwrap();

        let mut ctx = InferCtx::new(CpuDevice::<f32>::new());
        let aw = Gemma4AudioWeights::load(&mut ctx, &archive, &ac, 16, false).unwrap();

        // 16 padded mel frames with only first 9 frames valid -> mask[::2][::2] keeps indices 0,4,8 (3 valid soft tokens, NOT 4!)
        let mut valid_mask = vec![false; 16];
        valid_mask[..9].fill(true);
        let mel = PreparedMel {
            features: vec![0.1; 16 * 8],
            n_frames: 16,
            n_mels: 8,
            valid_mask,
        };
        let out = aw.forward_mel(&mut ctx, &mel).unwrap();
        assert_eq!(out.len(), 3 * 16, "audio soft token count must come from valid frames after masking");
    }

    #[test]
    fn gemma4_upper_loop_identity_damped_g_res_and_multimodal_scatter() {
        use crate::nano::infer::bundle::Gemma4UpperLoopConfig;

        let tmp = tempfile::tempdir().unwrap();
        let dir = tmp.path();
        let h = 8usize;
        let ple_d = 4usize;
        let vocab = 32usize;
        let n_layers = 4usize;
        let first_shared = 2usize;

        let mut tensors: HashMap<String, Vec<f32>> = HashMap::new();
        let mut shapes: HashMap<String, Vec<usize>> = HashMap::new();
        // Give pad_token_id=0 and image_token_id distinct weights to verify PLE masking!
        let mut ple_tok = vec![0.01f32; vocab * n_layers * ple_d];
        // Make token id 5 (if used directly instead of pad=0) wildly different
        for j in 0..(n_layers * ple_d) {
            ple_tok[5 * n_layers * ple_d + j] = 9.0;
        }
        tensors.insert("model.language_model.embed_tokens_per_layer.weight".into(), ple_tok);
        shapes.insert("model.language_model.embed_tokens_per_layer.weight".into(), vec![vocab, n_layers * ple_d]);

        let mut add_seq = |k: &str, sh: &[usize], base: f32, step: f32| {
            let n: usize = sh.iter().product();
            let v: Vec<f32> = (0..n).map(|i| base + (i as f32) * step).collect();
            tensors.insert(k.to_string(), v);
            shapes.insert(k.to_string(), sh.to_vec());
        };

        add_seq("model.language_model.embed_tokens.weight", &[vocab, h], 0.02, 0.001);
        add_seq("model.language_model.per_layer_model_projection.weight", &[n_layers * ple_d, h], 0.03, 0.001);
        add_seq("model.language_model.per_layer_projection_norm.weight", &[ple_d], 1.0, 0.0);
        add_seq("model.language_model.norm.weight", &[h], 1.0, 0.0);

        for i in 0..n_layers {
            let pfx = format!("model.language_model.layers.{i}");
            let is_full = i % 2 == 1;
            let hd = if is_full { 8 } else { 4 };
            let f = if i >= first_shared { 32 } else { 16 };
            add_seq(&format!("{pfx}.input_layernorm.weight"), &[h], 1.0, 0.0);
            add_seq(&format!("{pfx}.post_attention_layernorm.weight"), &[h], 1.0, 0.0);
            add_seq(&format!("{pfx}.pre_feedforward_layernorm.weight"), &[h], 1.0, 0.0);
            add_seq(&format!("{pfx}.post_feedforward_layernorm.weight"), &[h], 1.0, 0.0);
            add_seq(&format!("{pfx}.self_attn.q_proj.weight"), &[2 * hd, h], 0.04, 0.001);
            add_seq(&format!("{pfx}.self_attn.q_norm.weight"), &[hd], 1.0, 0.0);
            add_seq(&format!("{pfx}.self_attn.o_proj.weight"), &[h, 2 * hd], 0.03, 0.001);
            if i < first_shared {
                add_seq(&format!("{pfx}.self_attn.k_proj.weight"), &[hd, h], 0.02, 0.001);
                add_seq(&format!("{pfx}.self_attn.k_norm.weight"), &[hd], 1.0, 0.0);
                add_seq(&format!("{pfx}.self_attn.v_proj.weight"), &[hd, h], 0.02, 0.001);
            }
            add_seq(&format!("{pfx}.mlp.gate_proj.weight"), &[f, h], 0.03, 0.0005);
            add_seq(&format!("{pfx}.mlp.up_proj.weight"), &[f, h], 0.02, 0.0005);
            add_seq(&format!("{pfx}.mlp.down_proj.weight"), &[h, f], 0.02, 0.0005);
            add_seq(&format!("{pfx}.per_layer_input_gate.weight"), &[ple_d, h], 0.02, 0.001);
            add_seq(&format!("{pfx}.per_layer_projection.weight"), &[h, ple_d], 0.02, 0.001);
            add_seq(&format!("{pfx}.post_per_layer_input_norm.weight"), &[h], 1.0, 0.0);
            add_seq(&format!("{pfx}.layer_scalar"), &[1], 1.0, 0.0);
        }

        let write_bundle = |with_g_res: bool, sub: &str| -> PathBuf {
            let bdir = dir.join(sub);
            std::fs::create_dir_all(bdir.join("tokenizers/trunk")).unwrap();
            let mut ts = tensors.clone();
            let mut shs = shapes.clone();
            if with_g_res {
                ts.insert("upper_loop.g_res".into(), vec![0.4f32; h]);
                shs.insert("upper_loop.g_res".into(), vec![h]);
            }
            let raw_b: HashMap<String, Vec<u8>> = ts
                .iter()
                .map(|(k, v)| (k.clone(), v.iter().flat_map(|f| f.to_le_bytes()).collect()))
                .collect();
            let views: HashMap<String, TensorView<'_>> = raw_b
                .iter()
                .map(|(k, b)| (k.clone(), TensorView::new(StDtype::F32, shs[k].clone(), b).unwrap()))
                .collect();
            std::fs::write(bdir.join("model.safetensors"), serialize(&views, None).unwrap()).unwrap();

            let mut tok = tokenizers::Tokenizer::new(tokenizers::models::wordlevel::WordLevel::default());
            let _ = tok.add_special_tokens([tokenizers::AddedToken::from("<pad>", true)]);
            tok.save(bdir.join("tokenizers/trunk/tokenizer.json"), false).unwrap();

            let g4_cfg = Gemma4TextConfig {
                vocab_size: vocab,
                hidden_size: h,
                num_hidden_layers: n_layers,
                num_attention_heads: 2,
                num_key_value_heads: 1,
                head_dim: 4,
                global_head_dim: 8,
                intermediate_size: 16,
                hidden_size_per_layer_input: ple_d,
                vocab_size_per_layer_input: vocab,
                num_kv_shared_layers: 2,
                use_double_wide_mlp: true,
                sliding_window: 8,
                rms_norm_eps: 1e-6,
                final_logit_softcapping: Some(30.0),
                sliding_rope_theta: 10000.0,
                full_rope_theta: 1000000.0,
                full_partial_rotary_factor: 0.25,
                layer_types: vec![
                    "sliding_attention".into(),
                    "full_attention".into(),
                    "sliding_attention".into(),
                    "full_attention".into(),
                ],
                max_seq: 32,
                bos_token_id: Some(2),
                prompt_style: Some("base".into()),
                upper_loop: Some(Gemma4UpperLoopConfig {
                    start_layer: 2,
                    end_layer: 4,
                    default_passes: 1,
                    max_passes: 3,
                    damping_alpha: if with_g_res { 0.0 } else { 0.25 },
                    has_g_res: with_g_res,
                }),
                vision_config: None,
                audio_config: None,
                pad_token_id: 0,
                boi_token_id: 3,
                image_token_id: 5,
                eoi_token_id: 4,
                boa_token_id: 6,
                audio_token_id: 7,
                eoa_token_id: 8,
            };
            let cfg_json = serde_json::json!({
                "format": "nano-v3",
                "format_version": 3,
                "trunk": {
                    "vocab_size": vocab,
                    "hidden_size": h,
                    "n_layers": n_layers,
                    "n_heads": 2,
                    "n_kv_heads": 1,
                    "head_dim": 4,
                    "intermediate_size": 16,
                    "max_seq": 32,
                    "dtype": "f32"
                },
                "gemma4": g4_cfg,
                "active_heads": ["choice_lm"],
                "weights": { "model": "model.safetensors" },
                "tokenizers": { "trunk": "tokenizers/trunk" }
            });
            std::fs::write(bdir.join("config.json"), serde_json::to_vec_pretty(&cfg_json).unwrap()).unwrap();
            bdir
        };

        let b_damped = NanoBundle::open(&write_bundle(false, "damped")).unwrap();
        let mut ctx = InferCtx::new(CpuDevice::<f32>::new());
        let g4 = Gemma4Infer::load_with_f16(&mut ctx, &b_damped, false).unwrap();

        let ids = [2u32, 3, 5, 5, 4, 9];
        let p1_a = g4.encode_positions(&mut ctx, &b_damped.model, &ids, &[ids.len() - 1], false).unwrap();
        let p1_b = g4.encode_positions_with_passes(&mut ctx, &b_damped.model, &ids, &[ids.len() - 1], false, 1).unwrap();
        assert_eq!(p1_a, p1_b, "passes == 1 must be exact bitwise identity");

        let p2 = g4.encode_positions_with_passes(&mut ctx, &b_damped.model, &ids, &[ids.len() - 1], false, 2).unwrap();
        let p3 = g4.encode_positions_with_passes(&mut ctx, &b_damped.model, &ids, &[ids.len() - 1], false, 3).unwrap();
        assert_ne!(p1_a, p2);
        assert_ne!(p2, p3);
        assert!(p3.iter().all(|v| v.is_finite()));
        assert!(g4.encode_positions_with_passes(&mut ctx, &b_damped.model, &ids, &[ids.len() - 1], false, 0).is_err());
        assert!(g4.encode_positions_with_passes(&mut ctx, &b_damped.model, &ids, &[ids.len() - 1], false, 4).is_err());

        // Check multimodal scatter uses pad_token_id=0 for PLE lookup & updates sequence output
        let span = MediaEmbedSpan {
            start_pos: 2,
            count: 2,
            embeds: vec![0.75; 2 * h],
        };
        let p_mm = g4
            .encode_positions_with_media_and_passes(
                &mut ctx,
                &b_damped.model,
                &ids,
                &[ids.len() - 1],
                false,
                1,
                &[span],
            )
            .unwrap();
        assert_ne!(p_mm, p1_a);
        assert!(p_mm.iter().all(|v| v.is_finite()));

        // Check g_res upper_loop bundle with damping_alpha=0.0
        let b_gres = NanoBundle::open(&write_bundle(true, "gres")).unwrap();
        let mut ctx_gres = InferCtx::new(CpuDevice::<f32>::new());
        let g4_gres = Gemma4Infer::load_with_f16(&mut ctx_gres, &b_gres, false).unwrap();
        let pg2 = g4_gres
            .encode_positions_with_passes(&mut ctx_gres, &b_gres.model, &ids, &[ids.len() - 1], false, 2)
            .unwrap();
        assert!(pg2.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn gemma4_audio_causality_mask1_zeroing_and_rel_pos() {
        let ac = Gemma4AudioConfig {
            hidden_size: 8,
            num_hidden_layers: 1,
            num_attention_heads: 2,
            head_dim: 4,
            subsampling_conv_channels: vec![4, 4],
            conv_kernel_size: 3,
            attention_chunk_size: 4,
            attention_context_left: 5,
            attention_context_right: 0,
            attention_logit_cap: 50.0,
            residual_weight: 0.5,
            gradient_clipping: 1e10,
            rms_norm_eps: 1e-6,
            use_clipped_linears: false,
            output_proj_dims: 12,
            input_feat_size: 8,
            max_mel_frames: 64,
        };
        let mut tensors: HashMap<String, Vec<f32>> = HashMap::new();
        let mut shapes: HashMap<String, Vec<usize>> = HashMap::new();
        let mut add_seq = |k: &str, sh: &[usize], base: f32, step: f32| {
            let n: usize = sh.iter().product();
            tensors.insert(
                k.to_string(),
                (0..n)
                    .map(|i| {
                        let sgn = if i % 3 == 0 { -1.0 } else { 1.0 };
                        sgn * (base + ((i % 13) as f32) * step)
                    })
                    .collect(),
            );
            shapes.insert(k.to_string(), sh.to_vec());
        };
        add_seq("model.audio_tower.subsample_conv_projection.layer0.conv.weight", &[4, 1, 3, 3], 0.05, 0.002);
        add_seq("model.audio_tower.subsample_conv_projection.layer0.norm.weight", &[4], 1.0, 0.0);
        add_seq("model.audio_tower.subsample_conv_projection.layer1.conv.weight", &[4, 4, 3, 3], 0.05, 0.002);
        add_seq("model.audio_tower.subsample_conv_projection.layer1.norm.weight", &[4], 1.0, 0.0);
        add_seq("model.audio_tower.subsample_conv_projection.input_proj_linear.weight", &[8, 8], 0.04, 0.001);
        add_seq("model.audio_tower.layers.0.feed_forward1.pre_layer_norm.weight", &[8], 1.0, 0.0);
        add_seq("model.audio_tower.layers.0.feed_forward1.post_layer_norm.weight", &[8], 1.0, 0.0);
        add_seq("model.audio_tower.layers.0.feed_forward1.ffw_layer_1.linear.weight", &[32, 8], 0.03, 0.0005);
        add_seq("model.audio_tower.layers.0.feed_forward1.ffw_layer_2.linear.weight", &[8, 32], 0.03, 0.0005);
        add_seq("model.audio_tower.layers.0.feed_forward2.pre_layer_norm.weight", &[8], 1.0, 0.0);
        add_seq("model.audio_tower.layers.0.feed_forward2.post_layer_norm.weight", &[8], 1.0, 0.0);
        add_seq("model.audio_tower.layers.0.feed_forward2.ffw_layer_1.linear.weight", &[32, 8], 0.03, 0.0005);
        add_seq("model.audio_tower.layers.0.feed_forward2.ffw_layer_2.linear.weight", &[8, 32], 0.03, 0.0005);
        add_seq("model.audio_tower.layers.0.norm_pre_attn.weight", &[8], 1.0, 0.0);
        add_seq("model.audio_tower.layers.0.norm_post_attn.weight", &[8], 1.0, 0.0);
        add_seq("model.audio_tower.layers.0.norm_out.weight", &[8], 1.0, 0.0);
        add_seq("model.audio_tower.layers.0.self_attn.q_proj.linear.weight", &[8, 8], 0.05, 0.002);
        add_seq("model.audio_tower.layers.0.self_attn.k_proj.linear.weight", &[8, 8], 0.05, 0.002);
        add_seq("model.audio_tower.layers.0.self_attn.v_proj.linear.weight", &[8, 8], 0.05, 0.002);
        add_seq("model.audio_tower.layers.0.self_attn.post.linear.weight", &[8, 8], 0.05, 0.002);
        add_seq("model.audio_tower.layers.0.self_attn.relative_k_proj.weight", &[8, 8], 0.25, 0.01);
        add_seq("model.audio_tower.layers.0.self_attn.per_dim_scale", &[4], 0.5, 0.0);
        add_seq("model.audio_tower.layers.0.lconv1d.pre_layer_norm.weight", &[8], 1.0, 0.0);
        add_seq("model.audio_tower.layers.0.lconv1d.conv_norm.weight", &[8], 1.0, 0.0);
        add_seq("model.audio_tower.layers.0.lconv1d.linear_start.linear.weight", &[16, 8], 0.04, 0.001);
        add_seq("model.audio_tower.layers.0.lconv1d.linear_end.linear.weight", &[8, 8], 0.04, 0.001);
        add_seq("model.audio_tower.layers.0.lconv1d.depthwise_conv1d.weight", &[8, 1, 3], 0.05, 0.002);
        add_seq("model.audio_tower.output_proj.weight", &[12, 8], 0.04, 0.001);
        add_seq("model.audio_tower.output_proj.bias", &[12], 0.0, 0.0);
        add_seq("model.embed_audio.embedding_projection.weight", &[16, 12], 0.04, 0.001);

        let build_archive = |ts: &HashMap<String, Vec<f32>>| {
            let raw_b: HashMap<String, Vec<u8>> = ts
                .iter()
                .map(|(k, v)| (k.clone(), v.iter().flat_map(|f| f.to_le_bytes()).collect()))
                .collect();
            let views: HashMap<String, TensorView<'_>> = raw_b
                .iter()
                .map(|(k, b)| (k.clone(), TensorView::new(StDtype::F32, shapes[k].clone(), b).unwrap()))
                .collect();
            serialize(&views, None).unwrap()
        };

        let tmp = tempfile::tempdir().unwrap();
        let p_rel = tmp.path().join("aud_rel.safetensors");
        std::fs::write(&p_rel, build_archive(&tensors)).unwrap();
        let arch_rel = MmapArchive::open(&p_rel).unwrap();

        let mut ts_zero_rel = tensors.clone();
        ts_zero_rel.insert("model.audio_tower.layers.0.self_attn.relative_k_proj.weight".into(), vec![0.0; 64]);
        let p_zrel = tmp.path().join("aud_zrel.safetensors");
        std::fs::write(&p_zrel, build_archive(&ts_zero_rel)).unwrap();
        let arch_zrel = MmapArchive::open(&p_zrel).unwrap();

        let mut ctx1 = InferCtx::new(CpuDevice::<f32>::new());
        let aw = Gemma4AudioWeights::load(&mut ctx1, &arch_rel, &ac, 16, false).unwrap();
        let mut ctx2 = InferCtx::new(CpuDevice::<f32>::new());
        let aw_zrel = Gemma4AudioWeights::load(&mut ctx2, &arch_zrel, &ac, 16, false).unwrap();

        // 1. Causal mask: modifying future mel frames (t >= 12 -> output token 3) must NOT alter earlier valid tokens (0..3)
        let mut feats_a = vec![0.2f32; 16 * 8];
        for r in 0..16 {
            for c in 0..8 {
                feats_a[r * 8 + c] = 0.1 + (r as f32) * 0.02 + (c as f32) * 0.005;
            }
        }
        let mut feats_b = feats_a.clone();
        // Perturb future frames cleanly past token 0..2 receptive field (frames 10..16 belong to conv_sub t2 >= 3; wait: layer0+layer1 stride-4 receptive field for t2=0 is t0<=2, t2=1 is t0<=6)
        // Keeping frames 0..8 identical ensures output frame t2=0 (depends only on mel frames <= 6) MUST be strictly identical!
        for v in &mut feats_b[10 * 8..16 * 8] {
            *v = 5.0;
        }
        let mel_a = PreparedMel {
            features: feats_a.clone(),
            n_frames: 16,
            n_mels: 8,
            valid_mask: vec![true; 16],
        };
        let mel_b = PreparedMel {
            features: feats_b,
            n_frames: 16,
            n_mels: 8,
            valid_mask: vec![true; 16],
        };
        let out_a = aw.forward_mel(&mut ctx1, &mel_a).unwrap();
        let out_b = aw.forward_mel(&mut ctx1, &mel_b).unwrap();
        let diff_t0: f32 = out_a[0..16]
            .iter()
            .zip(&out_b[0..16])
            .map(|(x, y)| (x - y).abs())
            .fold(0.0, f32::max);
        assert!(
            diff_t0 < 1e-5,
            "future mel frames perturbed causal output t=0: max_diff={diff_t0}"
        );

        // 2. Nonzero relative positional bias check (`aw` vs `aw_zrel` must differ for t >= 1)
        let out_zrel = aw_zrel.forward_mel(&mut ctx2, &mel_a).unwrap();
        let rel_diff: f32 = out_a[16..32]
            .iter()
            .zip(&out_zrel[16..32])
            .map(|(x, y)| (x - y).abs())
            .fold(0.0, f32::max);
        assert!(rel_diff > 1e-5, "relative positional bias had no effect: {rel_diff}");

        // 3. mask1 zeroing check: trailing invalid frames after valid cutoff (e.g. frames 4..16 invalid)
        // must not leak through layer1 into t2=0
        let mut mask_short = vec![false; 16];
        mask_short[..4].fill(true);
        let mut feats_leak = feats_a.clone();
        for v in &mut feats_leak[4 * 8..16 * 8] {
            *v = 9.0;
        }
        let mel_clean = PreparedMel {
            features: feats_a,
            n_frames: 16,
            n_mels: 8,
            valid_mask: mask_short.clone(),
        };
        let mel_dirty = PreparedMel {
            features: feats_leak,
            n_frames: 16,
            n_mels: 8,
            valid_mask: mask_short,
        };
        let out_clean = aw.forward_mel(&mut ctx1, &mel_clean).unwrap();
        let out_dirty = aw.forward_mel(&mut ctx1, &mel_dirty).unwrap();
        assert_eq!(out_clean.len(), 16);
        let leak_diff: f32 = out_clean
            .iter()
            .zip(&out_dirty)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0, f32::max);
        assert!(leak_diff < 1e-5, "invalid masked frames leaked through mask1: {leak_diff}");
    }

    #[test]
    fn gemma4_png_deflate_fixed_dynamic_palette_and_audio_bounds() {
        // Minimal clean-room LSB bit writer for DEFLATE BTYPE=1 (fixed) and BTYPE=2 (dynamic)
        struct BitWriter {
            bytes: Vec<u8>,
            buf: u64,
            cnt: u8,
        }
        impl BitWriter {
            fn new() -> Self { Self { bytes: Vec::new(), buf: 0, cnt: 0 } }
            fn push_bits(&mut self, val: u32, n: u8) {
                self.buf |= (val as u64) << self.cnt;
                self.cnt += n;
                while self.cnt >= 8 {
                    self.bytes.push((self.buf & 0xFF) as u8);
                    self.buf >>= 8;
                    self.cnt -= 8;
                }
            }
            fn push_msb(&mut self, code: u32, n: u8) {
                for bit in (0..n).rev() {
                    self.push_bits((code >> bit) & 1, 1);
                }
            }
            fn finish(mut self) -> Vec<u8> {
                if self.cnt > 0 {
                    self.bytes.push((self.buf & 0xFF) as u8);
                }
                self.bytes
            }
        }

        // Raw scanlines for a 2x1 palette PNG (color_type=3, bit_depth=8): [filter=0, idx=0, idx=1]
        let scan = vec![0u8, 0, 1];
        let palette = vec![200u8, 10, 20, 30, 40, 220];

        // 1. Fixed Huffman (BTYPE=1)
        let mut bw = BitWriter::new();
        bw.push_bits(1, 1); // BFINAL=1
        bw.push_bits(1, 2); // BTYPE=1
        for &b in &scan {
            bw.push_msb((b as u32) + 0x30, 8); // fixed 8-bit codes 0..143 -> 00110000 + b
        }
        bw.push_msb(0, 7); // EOB 256 -> 0000000
        let mut z_fixed = vec![0x78, 0x01];
        z_fixed.extend_from_slice(&bw.finish());
        z_fixed.extend_from_slice(&adler32(&scan).to_be_bytes());

        let mut png_fixed = vec![137, 80, 78, 71, 13, 10, 26, 10];
        let mut ihdr = Vec::new();
        ihdr.extend_from_slice(&2u32.to_be_bytes());
        ihdr.extend_from_slice(&1u32.to_be_bytes());
        ihdr.extend_from_slice(&[8, 3, 0, 0, 0]);
        png_chunk(b"IHDR", &ihdr, &mut png_fixed);
        png_chunk(b"PLTE", &palette, &mut png_fixed);
        png_chunk(b"IDAT", &z_fixed, &mut png_fixed);
        png_chunk(b"IEND", &[], &mut png_fixed);

        let dec_pal = decode_png(&png_fixed).unwrap();
        assert_eq!((dec_pal.width, dec_pal.height), (2, 1));
        assert!((dec_pal.rgb_f32[0] - 200.0 / 255.0).abs() < 1e-5);
        assert!((dec_pal.rgb_f32[5] - 220.0 / 255.0).abs() < 1e-5);

        // 2. Dynamic Huffman (BTYPE=2): single-code-length alphabet (only cl_sym 1 uses len 1? Need valid tree -> 2 cl symbols: sym 0 & sym 1 of len 1; litlen uses 1-bit for 0 & 1 and 2-bit for 256 & 257 -> trivial valid tree!)
        // Symbols: lit 0 (len=2: code 00), lit 1 (len=2: code 01), EOB 256 (len=2: code 10), sym 257 (len=2: code 11); dist 0 (len=1: 0), dist 1 (len=1: 1)
        // Use code-length table with 4 non-zero CL symbols: cl=0 (len=2), cl=1 (len=2), cl=2 (len=2), cl=18 (len=2)
        // CL order: [16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15] -> HCLEN=18 (14 entries? 18 covers up to idx 17 = sym 1!)
        let mut bw2 = BitWriter::new();
        bw2.push_bits(1, 1); // BFINAL=1
        bw2.push_bits(2, 2); // BTYPE=2
        bw2.push_bits(258 - 257, 5); // HLIT -> 258 litlen entries (0..257)
        bw2.push_bits(2 - 1, 5); // HDIST -> 2 dist entries (0..1)
        bw2.push_bits(18 - 4, 4); // HCLEN -> 18 cl lengths (indices 0..18 covering 18, 0, 2, 1)
        // CL lengths in CL_ORDER: idx 2 (sym 18)=2, idx 3 (sym 0)=2, idx 15 (sym 2)=2, idx 17 (sym 1)=2 -> canonical codes: sym0->00, sym1->01, sym2->10, sym18->11
        for i in 0..18 {
            let l = if matches!(i, 2 | 3 | 15 | 17) { 2 } else { 0 };
            bw2.push_bits(l, 3);
        }
        // Litlen lengths (258 entries): sym 0 -> len 2, sym 1 -> len 2, sym 2..255 -> 254 zeros (two sym 18 runs: 138 + 116), sym 256 -> len 2, sym 257 -> len 2
        bw2.push_msb(0b10, 2); // len 2 for lit 0
        bw2.push_msb(0b10, 2); // len 2 for lit 1
        bw2.push_msb(0b11, 2); // sym 18 (repeat zero)
        bw2.push_bits(138 - 11, 7);
        bw2.push_msb(0b11, 2); // sym 18 (repeat zero)
        bw2.push_bits(116 - 11, 7);
        bw2.push_msb(0b10, 2); // len 2 for sym 256 (EOB)
        bw2.push_msb(0b10, 2); // len 2 for sym 257
        // Dist lengths (2 entries): dist 0 -> len 1, dist 1 -> len 1
        bw2.push_msb(0b01, 2);
        bw2.push_msb(0b01, 2);
        // Encoded data: lit 0 (00), lit 0 (00), lit 1 (01), EOB 256 (10)
        bw2.push_msb(0b00, 2);
        bw2.push_msb(0b00, 2);
        bw2.push_msb(0b01, 2);
        bw2.push_msb(0b10, 2);
        let mut z_dyn = vec![0x78, 0x01];
        z_dyn.extend_from_slice(&bw2.finish());
        z_dyn.extend_from_slice(&adler32(&scan).to_be_bytes());

        let mut png_dyn = vec![137, 80, 78, 71, 13, 10, 26, 10];
        png_chunk(b"IHDR", &ihdr, &mut png_dyn);
        png_chunk(b"PLTE", &palette, &mut png_dyn);
        png_chunk(b"IDAT", &z_dyn, &mut png_dyn);
        png_chunk(b"IEND", &[], &mut png_dyn);
        let dec_dyn = decode_png(&png_dyn).unwrap();
        assert!((dec_dyn.rgb_f32[0] - 200.0 / 255.0).abs() < 1e-5);
        assert!((dec_dyn.rgb_f32[5] - 220.0 / 255.0).abs() < 1e-5);

        // 3. Reject > max_mel_frames (1501 frames at 16 kHz) and low sample_rate allocation bomb
        let ac_def = Gemma4AudioConfig::default();
        let too_long = vec![0.0f32; 320 + 1500 * 160]; // 1501 frames
        assert!(compute_log_mel_128(&too_long, &ac_def).is_err());
        let bomb_wav = encode_test_wav_pcm16(1, 1, &[0; 200]); // sr=1 Hz -> 3.2M resampled samples!
        assert!(decode_wav(&bomb_wav).is_err());
    }
}
