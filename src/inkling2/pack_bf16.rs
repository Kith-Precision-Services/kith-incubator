// SPDX-License-Identifier: Apache-2.0
//! Pure-Rust multi-threaded safetensors -> BF16/F32 GGUF packer (`recut-pack-bf16`).
//!
//! Converts an Inkling-2-Loop safetensors checkpoint (including NVFP4 E2M1/F8_E4M3 block-16 and
//! OCP MXFP8 F8_E4M3/UE8M0 block-32 routed MoE experts, plus dense BF16/F32 weights) into a
//! GGUF v3 file ready for inference or quantization:
//! - Copies metadata and tokenizer KVs verbatim from a template GGUF header (stripping `kps.bake.*`
//!   and `kps.release.*`, and replacing `general.name` when `--name` is provided).
//! - Streams tensors through a bounded-RAM multi-threaded pipeline (`std::thread::scope`) directly
//!   to disk with exact GGUF alignment (32 bytes or template's `general.alignment`) and atomic
//!   temp-file + `fsync` + `rename` publication.
//! - Computes the output SHA-256 in the same single streaming pass.

use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

use half::{bf16, f16};
use memmap2::Mmap;
use safetensors::tensor::TensorView;
use safetensors::{Dtype, SafeTensors};
use serde::{Deserialize, Serialize};

use crate::inkling2::dequant;
use crate::lora::gguf::{self, HashingWriter, Value, MAGIC, TYPE_BF16, TYPE_F32, VERSION};

/// Maximum scratch buffer size for parallel expert batch dequantization (512 MiB).
const MAX_EXPERT_BATCH_BYTES: usize = 512 << 20;
/// Chunk size (in elements) when parallelizing large dense float conversions.
const DENSE_CHUNK_ELEMS: usize = 1 << 20;

/// Options for pure-Rust Inkling-2 safetensors -> BF16 GGUF packing.
#[derive(Clone, Debug)]
pub struct PackBf16Options {
    /// Explicit `.safetensors` shard path(s).
    pub safetensors: Vec<PathBuf>,
    /// Optional model directory containing `model*.safetensors` and optional `config.json`.
    pub model_dir: Option<PathBuf>,
    /// Template GGUF v3 file providing metadata and tokenizer KVs.
    pub template_gguf: PathBuf,
    /// Destination GGUF path (written atomically via temp file + fsync + rename).
    pub out: PathBuf,
    /// Optional override for `general.name`.
    pub name: Option<String>,
    /// Worker thread count (`0` or `None` uses `std::thread::available_parallelism()`).
    pub threads: Option<usize>,
}

/// Summary manifest returned by `pack_bf16_gguf`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PackBf16Manifest {
    pub out: String,
    pub out_sha256: String,
    pub out_bytes: u64,
    pub tensor_count: usize,
    pub bf16_tensors: usize,
    pub f32_tensors: usize,
    pub nvfp4_expert_tensors: usize,
    pub mxfp8_expert_tensors: usize,
    pub skipped_non_text: usize,
    pub threads: usize,
    pub elapsed_secs: f64,
    pub throughput_mb_s: f64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Transform {
    /// Direct copy/cast to target dtype (`BF16` or `F32`), keeping shape as-is.
    Direct,
    /// Squeeze middle singleton axis `[C, 1, K]` -> `[C, K]` (`F32`).
    Squeeze1,
    /// 2D transpose `[R, C]` -> `[C, R]` (`F32`).
    Transpose2D,
    /// Flip axis 0 then transpose `[K, C]` -> `[C, K]` (`out[c, k] = in[K - 1 - k, c]`, `F32`).
    Flip0Transpose2D,
}

#[derive(Clone, Debug)]
enum ExpertFormat {
    Nvfp4 {
        codes: String,
        scale: String,
        amax: String,
        denom: String,
    },
    Mxfp8 {
        values: String,
        scale: String,
    },
    Dense {
        weight: String,
    },
}

#[derive(Clone, Debug)]
enum TensorSource {
    Single {
        key: String,
        transform: Transform,
    },
    LoopMsgQuery {
        queries_key: String,
        kv_queries_key: String,
        loop_idx: usize,
        hidden: usize,
    },
    Experts {
        format: ExpertFormat,
        experts: usize,
        rows: usize,
        cols: usize,
        deinterleave: bool,
    },
}

#[derive(Clone, Debug)]
struct PlannedTensor {
    name: String,
    /// GGUF `ne` dimensions (fastest axis first, reversed from row-major shape).
    ne: Vec<u64>,
    dtype: u32,
    nbytes: usize,
    sort_key: (u8, usize, String),
    source: TensorSource,
}

/// Static table mapping per-layer TML keys (after `model.llm.layers.<N>.`) to
/// `(gguf_suffix, gguf_dtype, transform)`.
const LAYER_SPEC: [(&str, &str, u32, Transform); 25] = [
    // Dense 2D projections -> BF16
    ("attn.wq_du.weight", "attn_q.weight", TYPE_BF16, Transform::Direct),
    ("attn.wk_dv.weight", "attn_k.weight", TYPE_BF16, Transform::Direct),
    ("attn.wv_dv.weight", "attn_v.weight", TYPE_BF16, Transform::Direct),
    ("attn.wo_ud.weight", "attn_output.weight", TYPE_BF16, Transform::Direct),
    ("attn.gate_attn.weight", "attn_gate.weight", TYPE_BF16, Transform::Direct),
    ("attn.wr_du.weight", "attn_rel.weight", TYPE_BF16, Transform::Direct),
    ("attn.attn_sink_proj.weight", "attn_sink_proj.weight", TYPE_BF16, Transform::Direct),
    ("attn.k_sconv.weight_proj", "attn_k_conv_proj.weight", TYPE_BF16, Transform::Direct),
    ("attn.v_sconv.weight_proj", "attn_v_conv_proj.weight", TYPE_BF16, Transform::Direct),
    // Norms, router, clips, bias -> F32
    ("attn_norm.weight", "attn_norm.weight", TYPE_F32, Transform::Direct),
    ("q_input_norm.weight", "attn_q_inp_norm.weight", TYPE_F32, Transform::Direct),
    ("k_input_norm.weight", "attn_k_inp_norm.weight", TYPE_F32, Transform::Direct),
    ("v_input_norm.weight", "attn_v_inp_norm.weight", TYPE_F32, Transform::Direct),
    ("mlp_norm.weight", "ffn_norm.weight", TYPE_F32, Transform::Direct),
    ("mlp.gate.weight", "ffn_gate_inp.weight", TYPE_F32, Transform::Direct),
    ("mlp.gate.bias", "exp_probs_b.bias", TYPE_F32, Transform::Direct),
    ("attn.q_l2_clip.scale", "attn_q_clip.weight", TYPE_F32, Transform::Direct),
    ("attn.rel_l2_clip.scale", "attn_rel_clip.weight", TYPE_F32, Transform::Direct),
    // Convs and relative position bias -> F32
    ("attn.k_sconv.weight", "attn_k_conv.weight", TYPE_F32, Transform::Squeeze1),
    ("attn.v_sconv.weight", "attn_v_conv.weight", TYPE_F32, Transform::Squeeze1),
    ("attn.k_sconv.static_w", "attn_k_conv.weight", TYPE_F32, Transform::Flip0Transpose2D),
    ("attn.v_sconv.static_w", "attn_v_conv.weight", TYPE_F32, Transform::Flip0Transpose2D),
    ("attn_sconv.weight", "attn_post_conv.weight", TYPE_F32, Transform::Squeeze1),
    ("mlp_sconv.weight", "ffn_post_conv.weight", TYPE_F32, Transform::Squeeze1),
    ("attn.rel_logits_proj.proj", "attn_rel_bias.weight", TYPE_F32, Transform::Transpose2D),
];

fn layer_controller_suffix(field: &str) -> Option<String> {
    let rest = field.strip_prefix("controllers.")?;
    let (who, which) = rest.split_once('.')?;
    let site = match who {
        "attn" => "q",
        "k" => "k",
        "v" => "v",
        "mlp" => "ffn",
        _ => return None,
    };
    let part = match which {
        "down_weight" => "down",
        "forget_weight" => "forget",
        "gain_weight" => "gain",
        _ => return None,
    };
    Some(format!("loop_{site}_ctrl_{part}.weight"))
}

fn is_non_text_key(name: &str) -> bool {
    name.starts_with("model.visual.")
        || name.starts_with("mtp.")
        || name.starts_with("model.mtp.")
        || name.contains(".mtp.")
}

fn is_stripped_kv(key: &str, replace_name: bool) -> bool {
    key.starts_with("kps.bake.")
        || key.starts_with("kps.release.")
        || (replace_name && key == "general.name")
}

fn same_path(a: &Path, b: &Path) -> bool {
    if a == b {
        return true;
    }
    match (fs::canonicalize(a), fs::canonicalize(b)) {
        (Ok(ca), Ok(cb)) => ca == cb,
        _ => false,
    }
}

fn resolve_safetensors_paths(opts: &PackBf16Options) -> Result<(Vec<PathBuf>, Option<PathBuf>), String> {
    let mut paths = opts.safetensors.clone();
    let mut config_path = None;
    if let Some(dir) = opts.model_dir.as_ref() {
        let cfg = dir.join("config.json");
        if cfg.is_file() {
            config_path = Some(cfg);
        }
        if paths.is_empty() {
            let mut found = Vec::new();
            let rd = fs::read_dir(dir).map_err(|e| format!("read_dir {}: {e}", dir.display()))?;
            for entry in rd {
                let entry = entry.map_err(|e| format!("read_dir entry {}: {e}", dir.display()))?;
                let p = entry.path();
                let Some(fname) = p.file_name().and_then(|s| s.to_str()) else { continue };
                if fname.ends_with(".safetensors") && fname != "mtp.safetensors" && p.is_file() {
                    found.push(p);
                }
            }
            found.sort();
            paths = found;
        }
    } else if let Some(first) = paths.first() {
        if let Some(parent) = first.parent() {
            let cfg = parent.join("config.json");
            if cfg.is_file() {
                config_path = Some(cfg);
            }
        }
    }
    if paths.is_empty() {
        return Err("provide --safetensors <file> and/or --model-dir <dir> containing .safetensors shards".into());
    }
    Ok((paths, config_path))
}

fn read_loop_start(config_path: Option<&Path>, template_info: &gguf::Info) -> Option<usize> {
    if let Some(p) = config_path {
        if let Ok(txt) = fs::read_to_string(p) {
            if let Ok(v) = serde_json::from_str::<serde_json::Value>(&txt) {
                let lc = v.get("text_config").and_then(|t| t.get("loop_config")).or_else(|| v.get("loop_config"));
                if let Some(cs) = lc.and_then(|l| l.get("core_start")).and_then(|x| x.as_u64()) {
                    return Some(cs as usize);
                }
            }
        }
    }
    match template_info.get("inkling2_loop.loop.start") {
        Some(Value::U32(x)) => Some(*x as usize),
        Some(Value::U64(x)) => Some(*x as usize),
        _ => None,
    }
}

fn view_ne_and_nbytes(shape: &[usize], transform: Transform, dtype: u32, key: &str) -> Result<(Vec<u64>, usize), String> {
    let out_shape: Vec<usize> = match transform {
        Transform::Direct => shape.to_vec(),
        Transform::Squeeze1 => {
            if shape.len() != 3 || shape[1] != 1 {
                return Err(format!("{key}: expected shape [C, 1, K] for Squeeze1, got {shape:?}"));
            }
            vec![shape[0], shape[2]]
        }
        Transform::Transpose2D | Transform::Flip0Transpose2D => {
            if shape.len() != 2 {
                return Err(format!("{key}: expected 2D shape for transpose, got {shape:?}"));
            }
            vec![shape[1], shape[0]]
        }
    };
    let elem_bytes = match dtype {
        TYPE_F32 => 4usize,
        TYPE_BF16 => 2usize,
        other => return Err(format!("{key}: unsupported output dtype {other}")),
    };
    let ne: Vec<u64> = out_shape.iter().rev().map(|&d| d as u64).collect();
    let n_elems = out_shape.iter().try_fold(1usize, |acc, &d| {
        acc.checked_mul(d)
            .ok_or_else(|| format!("{key}: shape {out_shape:?} overflows usize"))
    })?;
    let nbytes = n_elems
        .checked_mul(elem_bytes)
        .ok_or_else(|| format!("{key}: byte size overflows usize for shape {out_shape:?}"))?;
    Ok((ne, nbytes))
}

fn validate_float_dtype(dtype: Dtype, key: &str) -> Result<(), String> {
    match dtype {
        Dtype::F32 | Dtype::BF16 | Dtype::F16 => Ok(()),
        other => Err(format!("{key}: expected float dtype (F32/BF16/F16), got {other:?}")),
    }
}

fn validate_expert_dtypes(index: &ShardIndex<'_>, format: &ExpertFormat) -> Result<(), String> {
    match format {
        ExpertFormat::Nvfp4 { codes, scale, amax, denom } => {
            let c_dt = index.get(codes)?.dtype();
            if c_dt != Dtype::U8 {
                return Err(format!("{codes}: NVFP4 codes must have dtype U8, got {c_dt:?}"));
            }
            let s_dt = index.get(scale)?.dtype();
            if s_dt != Dtype::F8_E4M3 {
                return Err(format!("{scale}: NVFP4 scale must have dtype F8_E4M3, got {s_dt:?}"));
            }
            validate_float_dtype(index.get(amax)?.dtype(), amax)?;
            validate_float_dtype(index.get(denom)?.dtype(), denom)?;
            Ok(())
        }
        ExpertFormat::Mxfp8 { values, scale } => {
            let v_dt = index.get(values)?.dtype();
            if v_dt != Dtype::F8_E4M3 {
                return Err(format!("{values}: MXFP8 values must have dtype F8_E4M3, got {v_dt:?}"));
            }
            let s_dt = index.get(scale)?.dtype();
            if !matches!(s_dt, Dtype::U8 | Dtype::F8_E8M0 | Dtype::F8_E4M3) {
                return Err(format!(
                    "{scale}: MXFP8 UE8M0 scale must have dtype U8, F8_E8M0, or F8_E4M3, got {s_dt:?}"
                ));
            }
            Ok(())
        }
        ExpertFormat::Dense { weight } => validate_float_dtype(index.get(weight)?.dtype(), weight),
    }
}

fn decode_f32_vec(view: &TensorView<'_>, key: &str) -> Result<Vec<f32>, String> {
    let data = view.data();
    match view.dtype() {
        Dtype::F32 => Ok(data.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()),
        Dtype::BF16 => Ok(data.chunks_exact(2).map(|c| bf16::from_le_bytes([c[0], c[1]]).to_f32()).collect()),
        Dtype::F16 => Ok(data.chunks_exact(2).map(|c| f16::from_le_bytes([c[0], c[1]]).to_f32()).collect()),
        other => Err(format!("{key}: unsupported float dtype {other:?}")),
    }
}

fn write_f32_slice<W: Write>(w: &mut W, vals: &[f32]) -> Result<(), String> {
    let mut buf = Vec::with_capacity(vals.len().min(65536) * 4);
    for chunk in vals.chunks(65536) {
        buf.clear();
        for &v in chunk {
            buf.extend_from_slice(&v.to_le_bytes());
        }
        w.write_all(&buf).map_err(|e| e.to_string())?;
    }
    Ok(())
}

fn stream_single_bf16<W: Write>(w: &mut W, view: &TensorView<'_>, key: &str, threads: usize) -> Result<(), String> {
    let data = view.data();
    match view.dtype() {
        Dtype::BF16 => w.write_all(data).map_err(|e| e.to_string()),
        Dtype::F32 | Dtype::F16 => {
            let elem_in = if view.dtype() == Dtype::F32 { 4 } else { 2 };
            let n_elems = data.len() / elem_in;
            let batch_elems = (DENSE_CHUNK_ELEMS * threads).min(n_elems).max(1);
            let mut out = vec![0u8; batch_elems * 2];
            let mut done = 0usize;
            while done < n_elems {
                let take = (n_elems - done).min(batch_elems);
                let src = &data[done * elem_in..(done + take) * elem_in];
                let dst = &mut out[..take * 2];
                let workers = threads.min(take.div_ceil(DENSE_CHUNK_ELEMS)).max(1);
                let per = take.div_ceil(workers);
                let is_f32 = view.dtype() == Dtype::F32;
                std::thread::scope(|s| {
                    for (t_idx, dst_chunk) in dst.chunks_mut(per * 2).enumerate() {
                        let start_e = t_idx * per;
                        let count = dst_chunk.len() / 2;
                        let src_chunk = &src[start_e * elem_in..(start_e + count) * elem_in];
                        s.spawn(move || {
                            if is_f32 {
                                for (sc, dc) in src_chunk.chunks_exact(4).zip(dst_chunk.chunks_exact_mut(2)) {
                                    let f = f32::from_le_bytes([sc[0], sc[1], sc[2], sc[3]]);
                                    let b = bf16::from_f32(f).to_le_bytes();
                                    dc[0] = b[0];
                                    dc[1] = b[1];
                                }
                            } else {
                                for (sc, dc) in src_chunk.chunks_exact(2).zip(dst_chunk.chunks_exact_mut(2)) {
                                    let f = f16::from_le_bytes([sc[0], sc[1]]).to_f32();
                                    let b = bf16::from_f32(f).to_le_bytes();
                                    dc[0] = b[0];
                                    dc[1] = b[1];
                                }
                            }
                        });
                    }
                });
                w.write_all(dst).map_err(|e| e.to_string())?;
                done += take;
            }
            Ok(())
        }
        other => Err(format!("{key}: unsupported dtype {other:?} for BF16 target")),
    }
}

fn stream_single_f32<W: Write>(w: &mut W, view: &TensorView<'_>, key: &str, transform: Transform) -> Result<(), String> {
    match transform {
        Transform::Direct | Transform::Squeeze1 => {
            if view.dtype() == Dtype::F32 {
                w.write_all(view.data()).map_err(|e| e.to_string())
            } else {
                let vals = decode_f32_vec(view, key)?;
                write_f32_slice(w, &vals)
            }
        }
        Transform::Transpose2D => {
            let sh = view.shape();
            let (rows, cols) = (sh[0], sh[1]);
            let n = rows
                .checked_mul(cols)
                .ok_or_else(|| format!("{key}: shape [{rows}, {cols}] overflows usize"))?;
            let src = decode_f32_vec(view, key)?;
            let mut out = vec![0.0f32; n];
            for r in 0..rows {
                for c in 0..cols {
                    out[c * rows + r] = src[r * cols + c];
                }
            }
            write_f32_slice(w, &out)
        }
        Transform::Flip0Transpose2D => {
            let sh = view.shape();
            let (rows, cols) = (sh[0], sh[1]);
            let n = rows
                .checked_mul(cols)
                .ok_or_else(|| format!("{key}: shape [{rows}, {cols}] overflows usize"))?;
            let src = decode_f32_vec(view, key)?;
            let mut out = vec![0.0f32; n];
            for r in 0..rows {
                let src_r = rows - 1 - r;
                for c in 0..cols {
                    out[c * rows + r] = src[src_r * cols + c];
                }
            }
            write_f32_slice(w, &out)
        }
    }
}

struct ShardIndex<'a> {
    shards: Vec<SafeTensors<'a>>,
    key_to_shard: BTreeMap<String, usize>,
}

impl<'a> ShardIndex<'a> {
    fn get(&self, key: &str) -> Result<TensorView<'a>, String> {
        let &idx = self.key_to_shard.get(key).ok_or_else(|| format!("missing safetensors key: {key}"))?;
        self.shards[idx].tensor(key).map_err(|e| format!("tensor {key}: {e}"))
    }
}

fn stream_experts_bf16<W: Write>(
    w: &mut W,
    index: &ShardIndex<'_>,
    format: &ExpertFormat,
    experts: usize,
    rows: usize,
    cols: usize,
    deinterleave: bool,
    f8_lut: &[f32; 256],
    ue8m0_lut: &[f32; 256],
    threads: usize,
    scratch: &mut Vec<u8>,
) -> Result<(), String> {
    validate_expert_dtypes(index, format)?;
    if experts > 0 && (rows == 0 || cols == 0) {
        return Err(format!("expert tensor has zero dimension [{experts}, {rows}, {cols}]"));
    }
    if deinterleave && (rows < 2 || !rows.is_multiple_of(2)) {
        return Err(format!("expert deinterleave requires even rows >= 2, got {rows}"));
    }
    if experts == 0 {
        return Ok(());
    }
    let expert_bytes = rows
        .checked_mul(cols)
        .and_then(|n| n.checked_mul(2))
        .ok_or_else(|| format!("expert byte size overflow for [{rows}, {cols}]"))?;
    let max_by_ram = (MAX_EXPERT_BATCH_BYTES / expert_bytes.max(1)).max(1);
    let batch_size = threads.min(max_by_ram).min(experts).max(1);
    let need = batch_size
        .checked_mul(expert_bytes)
        .ok_or_else(|| format!("expert scratch buffer size overflow ({batch_size} * {expert_bytes})"))?;

    match format {
        ExpertFormat::Nvfp4 { codes, scale, amax, denom } => {
            let c_view = index.get(codes)?;
            let s_view = index.get(scale)?;
            let a_view = index.get(amax)?;
            let d_view = index.get(denom)?;
            let c_bytes = c_view.data();
            let s_bytes = s_view.data();
            let amax_v = decode_f32_vec(&a_view, amax)?;
            let denom_v = decode_f32_vec(&d_view, denom)?;
            if !cols.is_multiple_of(16) {
                return Err(format!("{codes}: NVFP4 cols={cols} must be a multiple of 16"));
            }
            let c_stride = rows
                .checked_mul(cols / 2)
                .ok_or_else(|| format!("{codes}: NVFP4 code stride overflow"))?;
            let s_stride = rows
                .checked_mul(cols / 16)
                .ok_or_else(|| format!("{codes}: NVFP4 scale stride overflow"))?;
            let want_c = experts
                .checked_mul(c_stride)
                .ok_or_else(|| format!("{codes}: NVFP4 total code size overflow"))?;
            let want_s = experts
                .checked_mul(s_stride)
                .ok_or_else(|| format!("{codes}: NVFP4 total scale size overflow"))?;
            if c_bytes.len() != want_c
                || s_bytes.len() != want_s
                || amax_v.len() != experts
                || !(denom_v.len() == 1 || denom_v.len() == experts)
            {
                return Err(format!("{codes}: NVFP4 companion shape mismatch for [{experts}, {rows}, {cols}]"));
            }
            let mut factors = Vec::with_capacity(experts);
            for e in 0..experts {
                let d = denom_v[if denom_v.len() == 1 { 0 } else { e }];
                let f = dequant::nvfp4_factor(amax_v[e], d)
                    .map_err(|err| format!("{codes} expert {e}: {err}"))?;
                factors.push(f);
            }
            if scratch.len() < need {
                scratch.resize(need, 0);
            }
            let mut e_start = 0usize;
            while e_start < experts {
                let count = (experts - e_start).min(batch_size);
                let batch_slice = &mut scratch[..count * expert_bytes];
                let mut results: Vec<Result<(), String>> = vec![Ok(()); count];
                std::thread::scope(|scope| {
                    for ((local_i, dst), res_slot) in batch_slice
                        .chunks_exact_mut(expert_bytes)
                        .enumerate()
                        .zip(results.iter_mut())
                    {
                        let e = e_start + local_i;
                        let factor = factors[e];
                        let ec = &c_bytes[e * c_stride..(e + 1) * c_stride];
                        let es = &s_bytes[e * s_stride..(e + 1) * s_stride];
                        scope.spawn(move || {
                            *res_slot = dequant::nvfp4_expert_bf16_bytes(
                                ec,
                                es,
                                factor,
                                rows,
                                cols,
                                deinterleave,
                                f8_lut,
                                dst,
                            );
                        });
                    }
                });
                for (local_i, res) in results.into_iter().enumerate() {
                    res.map_err(|err| format!("{codes} expert {}: {err}", e_start + local_i))?;
                }
                w.write_all(batch_slice).map_err(|e| e.to_string())?;
                e_start += count;
            }
            Ok(())
        }
        ExpertFormat::Mxfp8 { values, scale } => {
            let v_view = index.get(values)?;
            let s_view = index.get(scale)?;
            let v_bytes = v_view.data();
            let s_bytes = s_view.data();
            if !cols.is_multiple_of(32) {
                return Err(format!("{values}: MXFP8 cols={cols} must be a multiple of 32"));
            }
            let v_stride = rows
                .checked_mul(cols)
                .ok_or_else(|| format!("{values}: MXFP8 value stride overflow"))?;
            let s_stride = rows
                .checked_mul(cols / 32)
                .ok_or_else(|| format!("{values}: MXFP8 scale stride overflow"))?;
            let want_v = experts
                .checked_mul(v_stride)
                .ok_or_else(|| format!("{values}: MXFP8 total value size overflow"))?;
            let want_s = experts
                .checked_mul(s_stride)
                .ok_or_else(|| format!("{values}: MXFP8 total scale size overflow"))?;
            if v_bytes.len() != want_v || s_bytes.len() != want_s {
                return Err(format!("{values}: MXFP8 companion shape mismatch for [{experts}, {rows}, {cols}]"));
            }
            if scratch.len() < need {
                scratch.resize(need, 0);
            }
            let mut e_start = 0usize;
            while e_start < experts {
                let count = (experts - e_start).min(batch_size);
                let batch_slice = &mut scratch[..count * expert_bytes];
                let mut results: Vec<Result<(), String>> = vec![Ok(()); count];
                std::thread::scope(|scope| {
                    for ((local_i, dst), res_slot) in batch_slice
                        .chunks_exact_mut(expert_bytes)
                        .enumerate()
                        .zip(results.iter_mut())
                    {
                        let e = e_start + local_i;
                        let ev = &v_bytes[e * v_stride..(e + 1) * v_stride];
                        let es = &s_bytes[e * s_stride..(e + 1) * s_stride];
                        scope.spawn(move || {
                            *res_slot = dequant::mxfp8_expert_bf16_bytes(
                                ev,
                                es,
                                rows,
                                cols,
                                deinterleave,
                                f8_lut,
                                ue8m0_lut,
                                dst,
                            );
                        });
                    }
                });
                for (local_i, res) in results.into_iter().enumerate() {
                    res.map_err(|err| format!("{values} expert {}: {err}", e_start + local_i))?;
                }
                w.write_all(batch_slice).map_err(|e| e.to_string())?;
                e_start += count;
            }
            Ok(())
        }
        ExpertFormat::Dense { weight } => {
            let w_view = index.get(weight)?;
            let dtype = w_view.dtype();
            let in_elem_bytes = match dtype {
                Dtype::BF16 | Dtype::F16 => 2usize,
                Dtype::F32 => 4usize,
                other => return Err(format!("{weight}: unsupported dense expert dtype {other:?}")),
            };
            let in_row_bytes = cols
                .checked_mul(in_elem_bytes)
                .ok_or_else(|| format!("{weight}: dense row byte size overflow"))?;
            let in_expert_bytes = rows
                .checked_mul(in_row_bytes)
                .ok_or_else(|| format!("{weight}: dense expert byte size overflow"))?;
            let want_in = experts
                .checked_mul(in_expert_bytes)
                .ok_or_else(|| format!("{weight}: dense total byte size overflow"))?;
            let src_data = w_view.data();
            if src_data.len() != want_in {
                return Err(format!(
                    "{weight}: dense expert byte len {} != expected {want_in} for [{experts}, {rows}, {cols}]",
                    src_data.len()
                ));
            }
            if dtype == Dtype::BF16 && !deinterleave {
                return w.write_all(src_data).map_err(|e| e.to_string());
            }
            if scratch.len() < need {
                scratch.resize(need, 0);
            }
            let out_row_bytes = cols * 2;
            let half = rows / 2;
            let mut e_start = 0usize;
            while e_start < experts {
                let count = (experts - e_start).min(batch_size);
                let batch_slice = &mut scratch[..count * expert_bytes];
                std::thread::scope(|scope| {
                    for (local_i, dst) in batch_slice.chunks_exact_mut(expert_bytes).enumerate() {
                        let e = e_start + local_i;
                        let src_e = &src_data[e * in_expert_bytes..(e + 1) * in_expert_bytes];
                        scope.spawn(move || {
                            for dst_r in 0..rows {
                                let src_r = if deinterleave {
                                    2 * (dst_r % half) + (dst_r / half)
                                } else {
                                    dst_r
                                };
                                let src_row = &src_e[src_r * in_row_bytes..(src_r + 1) * in_row_bytes];
                                let dst_row = &mut dst[dst_r * out_row_bytes..(dst_r + 1) * out_row_bytes];
                                match dtype {
                                    Dtype::BF16 => dst_row.copy_from_slice(src_row),
                                    Dtype::F32 => {
                                        for (sc, dc) in src_row.chunks_exact(4).zip(dst_row.chunks_exact_mut(2)) {
                                            let f = f32::from_le_bytes([sc[0], sc[1], sc[2], sc[3]]);
                                            let b = bf16::from_f32(f).to_le_bytes();
                                            dc[0] = b[0];
                                            dc[1] = b[1];
                                        }
                                    }
                                    Dtype::F16 => {
                                        for (sc, dc) in src_row.chunks_exact(2).zip(dst_row.chunks_exact_mut(2)) {
                                            let f = f16::from_le_bytes([sc[0], sc[1]]).to_f32();
                                            let b = bf16::from_f32(f).to_le_bytes();
                                            dc[0] = b[0];
                                            dc[1] = b[1];
                                        }
                                    }
                                    _ => unreachable!("dense dtype validated above"),
                                }
                            }
                        });
                    }
                });
                w.write_all(batch_slice).map_err(|e| e.to_string())?;
                e_start += count;
            }
            Ok(())
        }
    }
}

/// Pack an Inkling-2-Loop safetensors model into a BF16/F32 GGUF v3 file atomically.
pub fn pack_bf16_gguf(opts: &PackBf16Options) -> Result<PackBf16Manifest, String> {
    let t0 = Instant::now();
    let (st_paths, config_path) = resolve_safetensors_paths(opts)?;
    if same_path(&opts.template_gguf, &opts.out) {
        return Err(format!("refusing to overwrite --template-gguf in place ({})", opts.template_gguf.display()));
    }
    for p in &st_paths {
        if same_path(p, &opts.out) {
            return Err(format!("refusing to overwrite input safetensors in place ({})", p.display()));
        }
    }

    let threads = match opts.threads {
        Some(t) if t > 0 => t,
        _ => std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1),
    };

    // 1. Mmap template GGUF header (header-only parse works on complete or partially-written templates)
    let tpl_file = File::open(&opts.template_gguf)
        .map_err(|e| format!("open template {}: {e}", opts.template_gguf.display()))?;
    // Safety: read-only mapping of template GGUF header.
    let tpl_map = unsafe { Mmap::map(&tpl_file) }
        .map_err(|e| format!("mmap template {}: {e}", opts.template_gguf.display()))?;
    let tpl_raw = gguf::decode_raw_header(&tpl_map)
        .map_err(|e| format!("decode template {}: {e}", opts.template_gguf.display()))?;

    // 2. Mmap all safetensors shards and index all keys
    let mut maps: Vec<Mmap> = Vec::with_capacity(st_paths.len());
    for p in &st_paths {
        let f = File::open(p).map_err(|e| format!("open safetensors {}: {e}", p.display()))?;
        // Safety: read-only mapping of immutable safetensors shard.
        let m = unsafe { Mmap::map(&f) }.map_err(|e| format!("mmap safetensors {}: {e}", p.display()))?;
        maps.push(m);
    }
    let mut shards: Vec<SafeTensors<'_>> = Vec::with_capacity(maps.len());
    for (idx, m) in maps.iter().enumerate() {
        let st = SafeTensors::deserialize(m)
            .map_err(|e| format!("parse safetensors {}: {e}", st_paths[idx].display()))?;
        shards.push(st);
    }
    let mut key_to_shard: BTreeMap<String, usize> = BTreeMap::new();
    let mut skipped_non_text = 0usize;
    for (idx, st) in shards.iter().enumerate() {
        for name in st.names() {
            if is_non_text_key(name) {
                skipped_non_text += 1;
                continue;
            }
            if key_to_shard.insert(name.to_string(), idx).is_some() {
                return Err(format!("duplicate safetensors key across shards: {name}"));
            }
        }
    }
    let index = ShardIndex { shards, key_to_shard };

    // 3. Plan all GGUF tensors from safetensors keys (fail closed on unknown model.llm.* keys)
    let mut consumed: BTreeSet<String> = BTreeSet::new();
    let mut planned: Vec<PlannedTensor> = Vec::new();
    let mut nvfp4_expert_tensors = 0usize;
    let mut mxfp8_expert_tensors = 0usize;
    let all_keys: Vec<String> = index.key_to_shard.keys().cloned().collect();

    for key in &all_keys {
        if consumed.contains(key) {
            continue;
        }
        let Some(rest) = key.strip_prefix("model.llm.") else {
            return Err(format!("unknown non-LLM key in safetensors: {key}"));
        };
        let view = index.get(key)?;
        let shape = view.shape();

        if rest == "embed.weight" {
            let (ne, nbytes) = view_ne_and_nbytes(shape, Transform::Direct, TYPE_BF16, key)?;
            planned.push(PlannedTensor {
                name: "token_embd.weight".into(),
                ne,
                dtype: TYPE_BF16,
                nbytes,
                sort_key: (0, 0, "token_embd.weight".into()),
                source: TensorSource::Single { key: key.clone(), transform: Transform::Direct },
            });
            consumed.insert(key.clone());
        } else if rest == "embed_norm.weight" {
            let (ne, nbytes) = view_ne_and_nbytes(shape, Transform::Direct, TYPE_F32, key)?;
            planned.push(PlannedTensor {
                name: "token_embd_norm.weight".into(),
                ne,
                dtype: TYPE_F32,
                nbytes,
                sort_key: (0, 1, "token_embd_norm.weight".into()),
                source: TensorSource::Single { key: key.clone(), transform: Transform::Direct },
            });
            consumed.insert(key.clone());
        } else if rest == "attn_res.output_query" {
            let (ne, nbytes) = view_ne_and_nbytes(shape, Transform::Direct, TYPE_F32, key)?;
            planned.push(PlannedTensor {
                name: "output_res_query.weight".into(),
                ne,
                dtype: TYPE_F32,
                nbytes,
                sort_key: (0, 2, "output_res_query.weight".into()),
                source: TensorSource::Single { key: key.clone(), transform: Transform::Direct },
            });
            consumed.insert(key.clone());
        } else if rest == "norm.weight" {
            let (ne, nbytes) = view_ne_and_nbytes(shape, Transform::Direct, TYPE_F32, key)?;
            planned.push(PlannedTensor {
                name: "output_norm.weight".into(),
                ne,
                dtype: TYPE_F32,
                nbytes,
                sort_key: (0, 3, "output_norm.weight".into()),
                source: TensorSource::Single { key: key.clone(), transform: Transform::Direct },
            });
            consumed.insert(key.clone());
        } else if rest == "unembed.weight" {
            let (ne, nbytes) = view_ne_and_nbytes(shape, Transform::Direct, TYPE_BF16, key)?;
            planned.push(PlannedTensor {
                name: "output.weight".into(),
                ne,
                dtype: TYPE_BF16,
                nbytes,
                sort_key: (0, 4, "output.weight".into()),
                source: TensorSource::Single { key: key.clone(), transform: Transform::Direct },
            });
            consumed.insert(key.clone());
        } else if let Some(idx_s) = rest.strip_prefix("attn_res.attn_queries.") {
            let i: usize = idx_s.parse().map_err(|_| format!("invalid attn_queries index in {key}"))?;
            let layer = i + 1;
            let gname = format!("blk.{layer}.attn_res_query.weight");
            let (ne, nbytes) = view_ne_and_nbytes(shape, Transform::Direct, TYPE_F32, key)?;
            planned.push(PlannedTensor {
                name: gname.clone(),
                ne,
                dtype: TYPE_F32,
                nbytes,
                sort_key: (1, layer, gname),
                source: TensorSource::Single { key: key.clone(), transform: Transform::Direct },
            });
            consumed.insert(key.clone());
        } else if let Some(idx_s) = rest.strip_prefix("attn_res.mlp_queries.") {
            let layer: usize = idx_s.parse().map_err(|_| format!("invalid mlp_queries index in {key}"))?;
            let gname = format!("blk.{layer}.ffn_res_query.weight");
            let (ne, nbytes) = view_ne_and_nbytes(shape, Transform::Direct, TYPE_F32, key)?;
            planned.push(PlannedTensor {
                name: gname.clone(),
                ne,
                dtype: TYPE_F32,
                nbytes,
                sort_key: (1, layer, gname),
                source: TensorSource::Single { key: key.clone(), transform: Transform::Direct },
            });
            consumed.insert(key.clone());
        } else if rest == "middle_cycle_cross_pass_queries" || rest == "middle_cycle_cross_pass_kv_queries" {
            let q_key = "model.llm.middle_cycle_cross_pass_queries".to_string();
            let kv_key = "model.llm.middle_cycle_cross_pass_kv_queries".to_string();
            let qv = index.get(&q_key)?;
            let kvv = index.get(&kv_key)?;
            if qv.shape().len() != 2 || qv.shape() != kvv.shape() || !qv.shape()[0].is_multiple_of(2) {
                return Err(format!("middle_cycle_cross_pass query shape mismatch: {:?} vs {:?}", qv.shape(), kvv.shape()));
            }
            let loop_start = read_loop_start(config_path.as_deref(), &tpl_raw.info)
                .ok_or_else(|| "cannot determine loop_start from config.json or template GGUF".to_string())?;
            let n_loop = qv.shape()[0] / 2;
            let hidden = qv.shape()[1];
            let msg_nbytes = 4usize
                .checked_mul(hidden)
                .and_then(|n| n.checked_mul(4))
                .ok_or_else(|| format!("loop_msg_query byte size overflow for hidden={hidden}"))?;
            for l in 0..n_loop {
                let layer = loop_start + l;
                let gname = format!("blk.{layer}.loop_msg_query.weight");
                planned.push(PlannedTensor {
                    name: gname.clone(),
                    ne: vec![hidden as u64, 4],
                    dtype: TYPE_F32,
                    nbytes: msg_nbytes,
                    sort_key: (1, layer, gname),
                    source: TensorSource::LoopMsgQuery {
                        queries_key: q_key.clone(),
                        kv_queries_key: kv_key.clone(),
                        loop_idx: l,
                        hidden,
                    },
                });
            }
            consumed.insert(q_key);
            consumed.insert(kv_key);
        } else if let Some(after_layers) = rest.strip_prefix("layers.") {
            let Some((l_str, field)) = after_layers.split_once('.') else {
                return Err(format!("malformed layer key: {key}"));
            };
            let layer: usize = l_str.parse().map_err(|_| format!("invalid layer index in {key}"))?;

            if field == "mlp.experts.w13_weight" || field == "mlp.experts.w2_weight" {
                let (base_tag, g_suffix, deinterleave) = if field.ends_with("w13_weight") {
                    ("w13", "ffn_gate_up_exps.weight", true)
                } else {
                    ("w2", "ffn_down_exps.weight", false)
                };
                if shape.len() != 3 {
                    return Err(format!("{key}: expected 3D expert tensor [E, R, C], got {shape:?}"));
                }
                let base = format!("model.llm.layers.{layer}.mlp.experts.{base_tag}");
                let scale_k = format!("{base}_weight_scale");
                let amax_k = format!("{base}_weight_amax");
                let denom_k = format!("{base}_weight_outer_scale_denominator");
                let has_scale = index.key_to_shard.contains_key(&scale_k);
                let has_amax = index.key_to_shard.contains_key(&amax_k);
                let has_denom = index.key_to_shard.contains_key(&denom_k);

                let (experts, rows) = (shape[0], shape[1]);
                let (cols, format) = match (has_scale, has_amax, has_denom) {
                    (true, true, true) => {
                        nvfp4_expert_tensors += 1;
                        consumed.insert(scale_k.clone());
                        consumed.insert(amax_k.clone());
                        consumed.insert(denom_k.clone());
                        let cols = shape[2]
                            .checked_mul(2)
                            .ok_or_else(|| format!("{key}: NVFP4 cols overflow for shape[2]={}", shape[2]))?;
                        (
                            cols,
                            ExpertFormat::Nvfp4 {
                                codes: key.clone(),
                                scale: scale_k,
                                amax: amax_k,
                                denom: denom_k,
                            },
                        )
                    }
                    (true, false, false) => {
                        mxfp8_expert_tensors += 1;
                        consumed.insert(scale_k.clone());
                        (
                            shape[2],
                            ExpertFormat::Mxfp8 {
                                values: key.clone(),
                                scale: scale_k,
                            },
                        )
                    }
                    (false, false, false) => (shape[2], ExpertFormat::Dense { weight: key.clone() }),
                    _ => return Err(format!("{base}: incomplete quantization companion tensors")),
                };
                if experts > 0 && (rows == 0 || cols == 0) {
                    return Err(format!("{key}: invalid zero expert dim in [{experts}, {rows}, {cols}]"));
                }
                if deinterleave && (rows < 2 || !rows.is_multiple_of(2)) {
                    return Err(format!("{key}: deinterleave requires even rows >= 2, got {rows}"));
                }
                validate_expert_dtypes(&index, &format)?;
                let exp_nbytes = experts
                    .checked_mul(rows)
                    .and_then(|n| n.checked_mul(cols))
                    .and_then(|n| n.checked_mul(2))
                    .ok_or_else(|| format!("{key}: expert byte size overflow for [{experts}, {rows}, {cols}]"))?;
                consumed.insert(key.clone());
                let gname = format!("blk.{layer}.{g_suffix}");
                planned.push(PlannedTensor {
                    name: gname.clone(),
                    ne: vec![cols as u64, rows as u64, experts as u64],
                    dtype: TYPE_BF16,
                    nbytes: exp_nbytes,
                    sort_key: (1, layer, gname),
                    source: TensorSource::Experts { format, experts, rows, cols, deinterleave },
                });
            } else if field.starts_with("mlp.experts.w13_weight_") || field.starts_with("mlp.experts.w2_weight_") {
                // Quantization companion encountered before its main `_weight` key: skip here,
                // validated below via `consumed` completeness check.
                continue;
            } else if let Some((_, g_suffix, dtype, transform)) = LAYER_SPEC.iter().find(|(k, _, _, _)| *k == field) {
                let gname = format!("blk.{layer}.{g_suffix}");
                let (ne, nbytes) = view_ne_and_nbytes(shape, *transform, *dtype, key)?;
                planned.push(PlannedTensor {
                    name: gname.clone(),
                    ne,
                    dtype: *dtype,
                    nbytes,
                    sort_key: (1, layer, gname),
                    source: TensorSource::Single { key: key.clone(), transform: *transform },
                });
                consumed.insert(key.clone());
            } else if let Some(g_suffix) = layer_controller_suffix(field) {
                let gname = format!("blk.{layer}.{g_suffix}");
                let (ne, nbytes) = view_ne_and_nbytes(shape, Transform::Direct, TYPE_F32, key)?;
                planned.push(PlannedTensor {
                    name: gname.clone(),
                    ne,
                    dtype: TYPE_F32,
                    nbytes,
                    sort_key: (1, layer, gname),
                    source: TensorSource::Single { key: key.clone(), transform: Transform::Direct },
                });
                consumed.insert(key.clone());
            } else {
                return Err(format!("unknown layer key in safetensors: {key}"));
            }
        } else {
            return Err(format!("unknown model.llm key in safetensors: {key}"));
        }
    }

    // Fail closed if any text-model key was left unconsumed (e.g. orphan scale tensor)
    let unconsumed: Vec<&String> = all_keys.iter().filter(|k| !consumed.contains(*k)).collect();
    if !unconsumed.is_empty() {
        return Err(format!("unconsumed safetensors keys (first 10): {:?}", &unconsumed[..unconsumed.len().min(10)]));
    }

    // Sort canonically and verify unique GGUF tensor names
    planned.sort_by(|a, b| a.sort_key.cmp(&b.sort_key));
    let mut seen_names = BTreeSet::new();
    for p in &planned {
        if !seen_names.insert(&p.name) {
            return Err(format!("duplicate output GGUF tensor name: {}", p.name));
        }
    }

    // 4. Prepare KV metadata from template
    let override_name = opts.name.as_deref().filter(|s| !s.is_empty());
    let kept_kv: Vec<&gguf::RawKv> = tpl_raw
        .raw_kv
        .iter()
        .filter(|kv| !is_stripped_kv(&kv.key, override_name.is_some()))
        .collect();
    let n_kv = (kept_kv.len() + usize::from(override_name.is_some())) as u64;
    let n_tensors = planned.len() as u64;
    let align = tpl_raw.alignment;

    // 5. Stream output GGUF atomically via temp file + fsync + rename
    let parent = opts
        .out
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    fs::create_dir_all(parent).map_err(|e| format!("mkdir {}: {e}", parent.display()))?;
    let out_fname = opts
        .out
        .file_name()
        .ok_or_else(|| format!("no file name in --out {}", opts.out.display()))?;
    let tmp_path = parent.join(format!(".{}.{}.tmp", out_fname.to_string_lossy(), std::process::id()));

    let write_res: Result<(String, u64), String> = (|| {
        let f = File::create(&tmp_path).map_err(|e| format!("create {}: {e}", tmp_path.display()))?;
        let mut w = HashingWriter::new(BufWriter::with_capacity(16 << 20, f));

        // GGUF v3 header
        w.write_all(MAGIC).map_err(|e| e.to_string())?;
        w.write_all(&VERSION.to_le_bytes()).map_err(|e| e.to_string())?;
        w.write_all(&n_tensors.to_le_bytes()).map_err(|e| e.to_string())?;
        w.write_all(&n_kv.to_le_bytes()).map_err(|e| e.to_string())?;

        // Preserved template KVs verbatim
        for kv in &kept_kv {
            gguf::write_str(&mut w, &kv.key).map_err(|e| e.to_string())?;
            w.write_all(&kv.vtype.to_le_bytes()).map_err(|e| e.to_string())?;
            w.write_all(&tpl_map[kv.val_start..kv.val_end]).map_err(|e| e.to_string())?;
        }
        if let Some(name) = override_name {
            gguf::write_string_kv(&mut w, "general.name", name).map_err(|e| e.to_string())?;
        }

        // Tensor info table
        let mut offset = 0u64;
        for t in &planned {
            gguf::write_str(&mut w, &t.name).map_err(|e| e.to_string())?;
            w.write_all(&(t.ne.len() as u32).to_le_bytes()).map_err(|e| e.to_string())?;
            for &d in &t.ne {
                w.write_all(&d.to_le_bytes()).map_err(|e| e.to_string())?;
            }
            w.write_all(&t.dtype.to_le_bytes()).map_err(|e| e.to_string())?;
            w.write_all(&offset.to_le_bytes()).map_err(|e| e.to_string())?;
            let aligned = gguf::checked_aligned_len(t.nbytes, align).map_err(|e| e.to_string())? as u64;
            offset = offset
                .checked_add(aligned)
                .ok_or_else(|| format!("tensor table offset overflow after {}", t.name))?;
        }

        // Align tensor data section start
        let header_len = w.bytes_written() as usize;
        gguf::write_pad(&mut w, header_len, align).map_err(|e| e.to_string())?;

        // Stream payloads
        let f8_lut = dequant::f8_e4m3_table();
        let ue8m0_lut = dequant::ue8m0_table();
        let mut scratch: Vec<u8> = Vec::new();
        let mut cached_msg_queries: Option<(Vec<f32>, Vec<f32>)> = None;

        for t in &planned {
            let before = w.bytes_written();
            match &t.source {
                TensorSource::Single { key, transform } => {
                    let view = index.get(key)?;
                    match t.dtype {
                        TYPE_BF16 => stream_single_bf16(&mut w, &view, key, threads)?,
                        TYPE_F32 => stream_single_f32(&mut w, &view, key, *transform)?,
                        other => return Err(format!("{}: unsupported target dtype {other}", t.name)),
                    }
                }
                TensorSource::LoopMsgQuery { queries_key, kv_queries_key, loop_idx, hidden } => {
                    if cached_msg_queries.is_none() {
                        let q = decode_f32_vec(&index.get(queries_key)?, queries_key)?;
                        let kv = decode_f32_vec(&index.get(kv_queries_key)?, kv_queries_key)?;
                        cached_msg_queries = Some((q, kv));
                    }
                    let (q, kv) = cached_msg_queries.as_ref().unwrap();
                    let l = *loop_idx;
                    let h = *hidden;
                    for (src, row) in [(q, 2 * l), (kv, 2 * l), (kv, 2 * l + 1), (q, 2 * l + 1)] {
                        write_f32_slice(&mut w, &src[row * h..(row + 1) * h])?;
                    }
                }
                TensorSource::Experts { format, experts, rows, cols, deinterleave } => {
                    stream_experts_bf16(
                        &mut w,
                        &index,
                        format,
                        *experts,
                        *rows,
                        *cols,
                        *deinterleave,
                        &f8_lut,
                        &ue8m0_lut,
                        threads,
                        &mut scratch,
                    )?;
                }
            }
            let wrote = (w.bytes_written() - before) as usize;
            if wrote != t.nbytes {
                return Err(format!("internal byte count mismatch for {}: wrote {wrote}, planned {}", t.name, t.nbytes));
            }
            gguf::write_pad(&mut w, wrote, align).map_err(|e| e.to_string())?;
        }

        let (mut bw, sha, total_bytes) = w.finish().map_err(|e| e.to_string())?;
        bw.flush().map_err(|e| e.to_string())?;
        let inner = bw.into_inner().map_err(|e| e.to_string())?;
        inner.sync_all().map_err(|e| e.to_string())?;
        Ok((sha, total_bytes))
    })();

    let (out_sha256, out_bytes) = match write_res {
        Ok(v) => v,
        Err(e) => {
            let _ = fs::remove_file(&tmp_path);
            return Err(e);
        }
    };
    if let Err(e) = fs::rename(&tmp_path, &opts.out) {
        let _ = fs::remove_file(&tmp_path);
        return Err(format!("rename {} -> {}: {e}", tmp_path.display(), opts.out.display()));
    }

    let elapsed_secs = t0.elapsed().as_secs_f64();
    let throughput_mb_s = if elapsed_secs > 0.0 {
        (out_bytes as f64 / (1024.0 * 1024.0)) / elapsed_secs
    } else {
        0.0
    };
    let bf16_tensors = planned.iter().filter(|t| t.dtype == TYPE_BF16).count();
    let f32_tensors = planned.iter().filter(|t| t.dtype == TYPE_F32).count();

    Ok(PackBf16Manifest {
        out: opts.out.display().to_string(),
        out_sha256,
        out_bytes,
        tensor_count: planned.len(),
        bf16_tensors,
        f32_tensors,
        nvfp4_expert_tensors,
        mxfp8_expert_tensors,
        skipped_non_text,
        threads,
        elapsed_secs,
        throughput_mb_s,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;
    use safetensors::tensor::TensorView as StView;

    fn f32_bytes(vals: &[f32]) -> Vec<u8> {
        vals.iter().flat_map(|v| v.to_le_bytes()).collect()
    }

    fn bf16_bytes(vals: &[f32]) -> Vec<u8> {
        vals.iter().flat_map(|v| bf16::from_f32(*v).to_le_bytes()).collect()
    }

    #[test]
    fn nvfp4_and_mxfp8_expert_helpers_match_reference() {
        let f8_lut = dequant::f8_e4m3_table();
        let ue8m0_lut = dequant::ue8m0_table();

        // NVFP4: 2 experts, 4 rows, 16 cols (deinterleaved and raw)
        let codes: Vec<u8> = (0..(2 * 4 * 8)).map(|i| (((i * 3 + 1) & 0x0f) | (((i * 5 + 2) & 0x0f) << 4)) as u8).collect();
        // valid non-NaN F8_E4M3 scales including subnormal, positive, negative
        let scales: Vec<u8> = vec![0x38, 0x40, 0x30, 0x04, 0xbc, 0x44, 0x28, 0x3c];
        let amax = [0.25f32, 1.5];
        let denom = [2688.0f32];

        let ref_raw = dequant::nvfp4(&codes, &scales, &amax, &denom, 2, 4, 16).unwrap();
        let ref_deinter = dequant::deinterleave_rows(&ref_raw, 2, 4, 16);

        for (deinter, expected_u16) in [(false, &ref_raw), (true, &ref_deinter)] {
            let mut got = vec![0u8; 2 * 4 * 16 * 2];
            for e in 0..2 {
                dequant::nvfp4_expert_bf16_bytes(
                    &codes[e * 32..(e + 1) * 32],
                    &scales[e * 4..(e + 1) * 4],
                    amax[e] / denom[0],
                    4,
                    16,
                    deinter,
                    &f8_lut,
                    &mut got[e * 128..(e + 1) * 128],
                )
                .unwrap();
            }
            let got_u16: Vec<u16> = got.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect();
            assert_eq!(&got_u16, expected_u16, "NVFP4 mismatch (deinter={deinter})");
        }

        // MXFP8: 2 experts, 4 rows, 32 cols (deinterleaved and raw)
        let vals: Vec<u8> = (0..(2 * 4 * 32)).map(|i| ((i * 7) % 120) as u8).collect();
        let mscales: Vec<u8> = vec![113, 115, 118, 127, 120, 125, 114, 116];
        let mref_raw = dequant::mxfp8(&vals, &mscales, 2, 4, 32).unwrap();
        let mref_deinter = dequant::deinterleave_rows(&mref_raw, 2, 4, 32);

        for (deinter, expected_u16) in [(false, &mref_raw), (true, &mref_deinter)] {
            let mut got = vec![0u8; 2 * 4 * 32 * 2];
            for e in 0..2 {
                dequant::mxfp8_expert_bf16_bytes(
                    &vals[e * 128..(e + 1) * 128],
                    &mscales[e * 4..(e + 1) * 4],
                    4,
                    32,
                    deinter,
                    &f8_lut,
                    &ue8m0_lut,
                    &mut got[e * 256..(e + 1) * 256],
                )
                .unwrap();
            }
            let got_u16: Vec<u16> = got.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect();
            assert_eq!(&got_u16, expected_u16, "MXFP8 mismatch (deinter={deinter})");
        }
    }

    #[test]
    fn roundtrip_pack_bf16_transforms_and_metadata() {
        let dir = tempfile::tempdir().unwrap();

        // Build a minimal template GGUF with tokenizer-style metadata + bake KVs to strip
        let tpl_kv = vec![
            ("general.architecture".into(), Value::Str("inkling2_loop".into())),
            ("general.name".into(), Value::Str("Old Template Name".into())),
            ("inkling2_loop.loop.start".into(), Value::U32(1)),
            ("kps.bake.base".into(), Value::Str("should_be_stripped".into())),
            ("kps.release.name".into(), Value::Str("should_be_stripped".into())),
        ];
        let tpl_bytes = gguf::encode_raw(&tpl_kv, &[]);
        let tpl_path = dir.path().join("template.gguf");
        fs::write(&tpl_path, &tpl_bytes).unwrap();

        // Build a synthetic 2-layer safetensors (layer 0 = SWA + NVFP4 experts, layer 1 = global + looped + MXFP8 experts)
        let h = 32usize;
        let k_len = 4usize;
        let inter = 16usize;
        let experts = 2usize;

        let mut bufs: Vec<(String, Dtype, Vec<usize>, Vec<u8>)> = Vec::new();
        let embed_v: Vec<f32> = (0..4 * h).map(|i| (i as f32) * 0.25).collect();
        bufs.push(("model.llm.embed.weight".into(), Dtype::BF16, vec![4, h], bf16_bytes(&embed_v)));
        bufs.push(("model.llm.embed_norm.weight".into(), Dtype::BF16, vec![h], bf16_bytes(&vec![1.0; h])));
        bufs.push(("model.llm.attn_res.output_query".into(), Dtype::F32, vec![h], f32_bytes(&vec![0.5; h])));
        bufs.push(("model.llm.norm.weight".into(), Dtype::BF16, vec![h], bf16_bytes(&vec![1.5; h])));
        bufs.push(("model.llm.unembed.weight".into(), Dtype::F32, vec![4, h], f32_bytes(&embed_v)));
        bufs.push(("model.llm.attn_res.attn_queries.0".into(), Dtype::F32, vec![3, h], f32_bytes(&vec![0.25; 3 * h])));
        bufs.push(("model.llm.attn_res.mlp_queries.0".into(), Dtype::F32, vec![h], f32_bytes(&vec![0.125; h])));
        bufs.push(("model.llm.attn_res.mlp_queries.1".into(), Dtype::F32, vec![h], f32_bytes(&vec![0.75; h])));

        // Cross-pass message queries for 1 loop layer (layer 1): [2, h] each
        let mut q_rows = vec![0.0f32; 2 * h];
        let mut kv_rows = vec![0.0f32; 2 * h];
        for i in 0..h {
            q_rows[i] = 1.0 + i as f32;
            kv_rows[i] = 100.0 + i as f32;
            kv_rows[h + i] = 200.0 + i as f32;
            q_rows[h + i] = 300.0 + i as f32;
        }
        bufs.push(("model.llm.middle_cycle_cross_pass_queries".into(), Dtype::F32, vec![2, h], f32_bytes(&q_rows)));
        bufs.push(("model.llm.middle_cycle_cross_pass_kv_queries".into(), Dtype::F32, vec![2, h], f32_bytes(&kv_rows)));

        // Layer 0: SWA sconv [8, 1, 4], rel_logits_proj [2, 4] -> transpose to [4, 2], NVFP4 experts
        let rel_proj: Vec<f32> = (0..8).map(|i| (i + 1) as f32).collect();
        bufs.push(("model.llm.layers.0.attn.rel_logits_proj.proj".into(), Dtype::BF16, vec![2, 4], bf16_bytes(&rel_proj)));
        let k_sconv: Vec<f32> = (0..8 * k_len).map(|i| i as f32 * 0.5).collect();
        bufs.push(("model.llm.layers.0.attn.k_sconv.weight".into(), Dtype::BF16, vec![8, 1, k_len], bf16_bytes(&k_sconv)));

        // NVFP4 w13 [2, 2*inter, h/2] & w2 [2, h, inter/2]
        let w13_codes = vec![0x21u8; experts * (2 * inter) * (h / 2)];
        let w13_scale = vec![0x38u8; experts * (2 * inter) * (h / 16)]; // 1.0
        let w13_amax = [2.0f32, 4.0];
        let denom = [2.0f32];
        bufs.push(("model.llm.layers.0.mlp.experts.w13_weight".into(), Dtype::U8, vec![experts, 2 * inter, h / 2], w13_codes.clone()));
        bufs.push(("model.llm.layers.0.mlp.experts.w13_weight_scale".into(), Dtype::F8_E4M3, vec![experts, 2 * inter, h / 16], w13_scale.clone()));
        bufs.push(("model.llm.layers.0.mlp.experts.w13_weight_amax".into(), Dtype::F32, vec![experts], f32_bytes(&w13_amax)));
        bufs.push(("model.llm.layers.0.mlp.experts.w13_weight_outer_scale_denominator".into(), Dtype::F32, vec![1], f32_bytes(&denom)));

        // Layer 1: global static_w [4, 8] -> flip0 + transpose to [8, 4], controllers, MXFP8 experts
        let static_w: Vec<f32> = (0..k_len * 8).map(|i| (i + 1) as f32).collect();
        bufs.push(("model.llm.layers.1.attn.k_sconv.static_w".into(), Dtype::BF16, vec![k_len, 8], bf16_bytes(&static_w)));
        bufs.push(("model.llm.layers.1.controllers.attn.down_weight".into(), Dtype::BF16, vec![4, 2 * h], bf16_bytes(&vec![0.5; 4 * 2 * h])));

        let m_vals = vec![0x38u8; experts * (2 * inter) * h]; // F8_E4M3 1.0
        let m_scale = vec![128u8; experts * (2 * inter) * (h / 32)]; // 2^(128-127) = 2.0
        bufs.push(("model.llm.layers.1.mlp.experts.w13_weight".into(), Dtype::F8_E4M3, vec![experts, 2 * inter, h], m_vals));
        bufs.push(("model.llm.layers.1.mlp.experts.w13_weight_scale".into(), Dtype::U8, vec![experts, 2 * inter, h / 32], m_scale));

        // Ignored vision tensor (must be counted as skipped, not refused)
        bufs.push(("model.visual.proj_in.weight".into(), Dtype::BF16, vec![4, 4], bf16_bytes(&vec![1.0; 16])));

        let mut map: HashMap<String, StView<'_>> = HashMap::new();
        for (name, dt, shape, data) in &bufs {
            map.insert(name.clone(), StView::new(*dt, shape.clone(), data).unwrap());
        }
        let st_bytes = safetensors::serialize(&map, None).unwrap();
        let st_path = dir.path().join("model-00001-of-00001.safetensors");
        fs::write(&st_path, &st_bytes).unwrap();

        let out_path = dir.path().join("packed.gguf");
        let manifest = pack_bf16_gguf(&PackBf16Options {
            safetensors: vec![st_path],
            model_dir: None,
            template_gguf: tpl_path,
            out: out_path.clone(),
            name: Some("Synthetic Test Model".into()),
            threads: Some(2),
        })
        .unwrap();

        assert_eq!(manifest.skipped_non_text, 1);
        assert_eq!(manifest.nvfp4_expert_tensors, 1);
        assert_eq!(manifest.mxfp8_expert_tensors, 1);
        assert_eq!(manifest.out_sha256, gguf::sha256_file(&out_path).unwrap());

        let out_bytes = fs::read(&out_path).unwrap();
        let decoded = gguf::decode_raw(&out_bytes).unwrap();
        assert_eq!(decoded.info.get_str("general.name"), Some("Synthetic Test Model"));
        assert!(decoded.info.get("kps.bake.base").is_none());
        assert!(decoded.info.get("kps.release.name").is_none());

        // Check rel_logits_proj transpose: [2, 4] -> [4, 2] (`ne = [2, 4]`)
        let rb_t = decoded.info.tensor("blk.0.attn_rel_bias.weight").unwrap();
        assert_eq!(rb_t.ne, vec![2, 4]);
        let rb = decoded.info.f32s(&out_bytes, "blk.0.attn_rel_bias.weight").unwrap();
        assert_eq!(rb, vec![1.0, 5.0, 2.0, 6.0, 3.0, 7.0, 4.0, 8.0]);

        // Check global static_w flip(0) + transpose: [4, 8] -> [8, 4] (`ne = [4, 8]`)
        let kc_t = decoded.info.tensor("blk.1.attn_k_conv.weight").unwrap();
        assert_eq!(kc_t.ne, vec![4, 8]);
        let kc = decoded.info.f32s(&out_bytes, "blk.1.attn_k_conv.weight").unwrap();
        // channel 0 across reversed k = [3, 2, 1, 0]: indices 24, 16, 8, 0 -> values 25, 17, 9, 1
        assert_eq!(&kc[0..4], &[25.0, 17.0, 9.0, 1.0]);
        assert_eq!(&kc[4..8], &[26.0, 18.0, 10.0, 2.0]);

        // Check loop_msg_query order [q, k, v, mlp]
        let mq = decoded.info.f32s(&out_bytes, "blk.1.loop_msg_query.weight").unwrap();
        assert_eq!(mq[0], 1.0);
        assert_eq!(mq[h], 100.0);
        assert_eq!(mq[2 * h], 200.0);
        assert_eq!(mq[3 * h], 300.0);

        // Check NVFP4 expert 0 (factor = 1.0, code 0x21 -> lo=0.5, hi=1.0) & expert 1 (factor = 2.0 -> 1.0, 2.0)
        let e0 = decoded.info.dequant_f32(&out_bytes, "blk.0.ffn_gate_up_exps.weight").unwrap();
        assert_eq!(&e0[0..4], &[0.5, 1.0, 0.5, 1.0]);
        let e1_off = (2 * inter) * h;
        assert_eq!(&e0[e1_off..e1_off + 4], &[1.0, 2.0, 1.0, 2.0]);

        // Check MXFP8 expert (1.0 * 2.0 = 2.0 everywhere)
        let m0 = decoded.info.dequant_f32(&out_bytes, "blk.1.ffn_gate_up_exps.weight").unwrap();
        assert!(m0.iter().all(|&x| x == 2.0));
    }

    #[test]
    fn pack_bf16_refuses_bad_nvfp4_denom_mxfp8_nan_odd_rows_and_streams_dense_deinterleave() {
        let dir = tempfile::tempdir().unwrap();
        let tpl_path = dir.path().join("template.gguf");
        let tpl_bytes = gguf::encode_raw(&[("general.architecture".into(), Value::Str("inkling2_loop".into()))], &[]);
        fs::write(&tpl_path, &tpl_bytes).unwrap();

        let write_st = |fname: &str, bufs: &[(String, Dtype, Vec<usize>, Vec<u8>)]| -> PathBuf {
            let mut map: HashMap<String, StView<'_>> = HashMap::new();
            for (name, dt, shape, data) in bufs {
                map.insert(name.clone(), StView::new(*dt, shape.clone(), data).unwrap());
            }
            let p = dir.path().join(fname);
            fs::write(&p, safetensors::serialize(&map, None).unwrap()).unwrap();
            p
        };

        // 1. NVFP4 zero denominator refused cleanly without leaving output file
        let st_zero_denom = write_st(
            "zero_denom.safetensors",
            &[
                ("model.llm.layers.0.mlp.experts.w13_weight".into(), Dtype::U8, vec![1, 2, 8], vec![0x21u8; 16]),
                ("model.llm.layers.0.mlp.experts.w13_weight_scale".into(), Dtype::F8_E4M3, vec![1, 2, 1], vec![0x38u8; 2]),
                ("model.llm.layers.0.mlp.experts.w13_weight_amax".into(), Dtype::F32, vec![1], f32_bytes(&[1.0])),
                ("model.llm.layers.0.mlp.experts.w13_weight_outer_scale_denominator".into(), Dtype::F32, vec![1], f32_bytes(&[0.0])),
            ],
        );
        let out_bad = dir.path().join("bad_out.gguf");
        let err = pack_bf16_gguf(&PackBf16Options {
            safetensors: vec![st_zero_denom],
            model_dir: None,
            template_gguf: tpl_path.clone(),
            out: out_bad.clone(),
            name: None,
            threads: Some(2),
        })
        .unwrap_err();
        assert!(err.contains("outer_scale_denominator"), "{err}");
        assert!(!out_bad.exists());

        // 2. MXFP8 UE8M0 0xFF NaN scale byte refused cleanly
        let st_nan_ue8m0 = write_st(
            "nan_ue8m0.safetensors",
            &[
                ("model.llm.layers.0.mlp.experts.w13_weight".into(), Dtype::F8_E4M3, vec![1, 2, 32], vec![0x38u8; 64]),
                ("model.llm.layers.0.mlp.experts.w13_weight_scale".into(), Dtype::U8, vec![1, 2, 1], vec![0xFFu8, 127]),
            ],
        );
        let err = pack_bf16_gguf(&PackBf16Options {
            safetensors: vec![st_nan_ue8m0],
            model_dir: None,
            template_gguf: tpl_path.clone(),
            out: out_bad.clone(),
            name: None,
            threads: Some(2),
        })
        .unwrap_err();
        assert!(err.contains("0xFF"), "{err}");
        assert!(!out_bad.exists());

        // 3. Odd rows with w13 deinterleave=true refused cleanly
        let st_odd = write_st(
            "odd_rows.safetensors",
            &[
                ("model.llm.layers.0.mlp.experts.w13_weight".into(), Dtype::BF16, vec![1, 3, 16], bf16_bytes(&vec![1.0; 48])),
            ],
        );
        let err = pack_bf16_gguf(&PackBf16Options {
            safetensors: vec![st_odd],
            model_dir: None,
            template_gguf: tpl_path.clone(),
            out: out_bad.clone(),
            name: None,
            threads: Some(2),
        })
        .unwrap_err();
        assert!(err.contains("even rows"), "{err}");

        // 4. Wrong NVFP4 companion dtype refused
        let st_bad_dt = write_st(
            "bad_dt.safetensors",
            &[
                ("model.llm.layers.0.mlp.experts.w13_weight".into(), Dtype::I8, vec![1, 2, 8], vec![0u8; 16]),
                ("model.llm.layers.0.mlp.experts.w13_weight_scale".into(), Dtype::F8_E4M3, vec![1, 2, 1], vec![0x38u8; 2]),
                ("model.llm.layers.0.mlp.experts.w13_weight_amax".into(), Dtype::F32, vec![1], f32_bytes(&[1.0])),
                ("model.llm.layers.0.mlp.experts.w13_weight_outer_scale_denominator".into(), Dtype::F32, vec![1], f32_bytes(&[1.0])),
            ],
        );
        let err = pack_bf16_gguf(&PackBf16Options {
            safetensors: vec![st_bad_dt],
            model_dir: None,
            template_gguf: tpl_path.clone(),
            out: out_bad.clone(),
            name: None,
            threads: Some(2),
        })
        .unwrap_err();
        assert!(err.contains("dtype U8"), "{err}");

        // 5. Bounded per-expert streaming of Dense F32 w13 experts with deinterleave=true
        // 2 experts, 4 rows [g0, u0, g1, u1], 4 cols -> deinterleaved [g0, g1, u0, u1]
        let mut dense_vals = Vec::new();
        for e in 0..2 {
            for r in 0..4 {
                for c in 0..4 {
                    dense_vals.push((e * 100 + r * 10 + c) as f32);
                }
            }
        }
        let st_dense = write_st(
            "dense_f32.safetensors",
            &[("model.llm.layers.0.mlp.experts.w13_weight".into(), Dtype::F32, vec![2, 4, 4], f32_bytes(&dense_vals))],
        );
        let out_dense = dir.path().join("dense_out.gguf");
        pack_bf16_gguf(&PackBf16Options {
            safetensors: vec![st_dense],
            model_dir: None,
            template_gguf: tpl_path,
            out: out_dense.clone(),
            name: None,
            threads: Some(2),
        })
        .unwrap();
        let out_bytes = fs::read(&out_dense).unwrap();
        let dec = gguf::decode_raw(&out_bytes).unwrap();
        let got = dec.info.dequant_f32(&out_bytes, "blk.0.ffn_gate_up_exps.weight").unwrap();
        // Expert 0 rows: g0(0..4), g1(20..24), u0(10..14), u1(30..34)
        assert_eq!(&got[0..4], &[0.0, 1.0, 2.0, 3.0]);
        assert_eq!(&got[4..8], &[20.0, 21.0, 22.0, 23.0]);
        assert_eq!(&got[8..12], &[10.0, 11.0, 12.0, 13.0]);
        assert_eq!(&got[12..16], &[30.0, 31.0, 32.0, 33.0]);
        // Expert 1 row 0 = g0(100..104), row 1 = g1(120..124)
        assert_eq!(&got[16..20], &[100.0, 101.0, 102.0, 103.0]);
        assert_eq!(&got[20..24], &[120.0, 121.0, 122.0, 123.0]);
    }
}
