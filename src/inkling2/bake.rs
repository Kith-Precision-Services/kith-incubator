// SPDX-License-Identifier: Apache-2.0
//! Pure-Rust streaming lossless F32 GGUF baker (`recut-bake`).
//!
//! Composes optional LoRA adapters (`*.lora_a` / `*.lora_b` with `adapter.lora.alpha`) and/or direct
//! F32 loop-controller deltas (`*.delta`) into a base GGUF v3 file:
//! - Touched tensors are dequantized to exact F32 (`MXFP4`, `IQ2_XXS`, `IQ2_S`, `Q8_0`, `BF16`,
//!   `F16`, `F32`), incremented by `(alpha / rank) * scale * (B @ A)` and/or `loop_scale * delta`
//!   in exact F32, and stored as `F32` (zero re-quantization loss).
//! - Untouched tensors are streamed byte-for-byte verbatim in their original dtype with exact GGUF
//!   alignment (32 bytes, or the base file's `general.alignment`).
//! - All base GGUF metadata entries (including arrays, booleans, signed integers, and f64 values)
//!   are preserved byte-for-byte verbatim.
//! - Output GGUF is written atomically via temp file + `fsync` + `rename`, computing its SHA-256
//!   in a single streaming pass.

use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};

use memmap2::Mmap;
use serde::{Deserialize, Serialize};

use crate::lora::gguf::{
    self, HashingWriter, MAGIC, TYPE_BF16, TYPE_F16, TYPE_F32, TYPE_Q8_0, VERSION,
};

const OUTPUT_WEIGHT_NAME: &str = "output.weight";

const BAKE_META_KEYS: [&str; 5] = [
    "kps.release.name",
    "kps.bake.note",
    "kps.bake.base",
    "kps.bake.tensors",
    "kps.bake.special_head_rows",
];

/// Input options for pure-Rust lossless F32 GGUF baking (plus lossless row-slice special-head folding).
#[derive(Clone, Debug)]
pub struct BakeOptions {
    pub base: PathBuf,
    pub adapter: Option<PathBuf>,
    pub scale: f32,
    pub loop_deltas: Option<PathBuf>,
    pub loop_scale: f32,
    pub special_head: Option<PathBuf>,
    pub special_head_scale: f32,
    pub out: PathBuf,
    pub merge_json: Option<PathBuf>,
    pub name: Option<String>,
    pub note: Option<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct BakeFileRef {
    pub path: String,
    pub sha256: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub bytes: Option<u64>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct BakeSourceRef {
    pub kind: String,
    pub path: String,
    pub scale: f32,
    pub sha256: String,
    pub n_tensors: usize,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct BakeTouchedTensor {
    pub tensor: String,
    /// Row-major (numpy-order) tensor shape (`ne` reversed from GGUF order).
    pub shape: Vec<u64>,
    pub from: String,
    pub to: String,
    pub base_rms: f64,
    pub delta_rms: f64,
    pub delta_max: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rows_touched: Option<[usize; 2]>,
}

fn default_special_head_scale() -> f32 {
    1.0
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct BakeManifest {
    pub base: BakeFileRef,
    pub out: BakeFileRef,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub adapter: Option<BakeSourceRef>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub loop_deltas: Option<BakeSourceRef>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub special_head: Option<BakeSourceRef>,
    pub sources: Vec<BakeSourceRef>,
    pub scale: f32,
    pub loop_scale: f32,
    #[serde(default = "default_special_head_scale")]
    pub special_head_scale: f32,
    pub max_abs_delta: f64,
    pub folded_tensors: Vec<String>,
    pub touched_count: usize,
    pub touched: Vec<BakeTouchedTensor>,
}

fn row_bytes_for_special_head(dtype: u32, d_model: usize) -> Result<usize, String> {
    match dtype {
        TYPE_Q8_0 => {
            if !d_model.is_multiple_of(32) {
                return Err(format!("{OUTPUT_WEIGHT_NAME} Q8_0 d_model={d_model} must be a multiple of 32"));
            }
            (d_model / 32)
                .checked_mul(34)
                .ok_or_else(|| format!("{OUTPUT_WEIGHT_NAME} Q8_0 row_bytes overflow for d_model={d_model}"))
        }
        TYPE_BF16 | TYPE_F16 => d_model
            .checked_mul(2)
            .ok_or_else(|| format!("{OUTPUT_WEIGHT_NAME} row_bytes overflow for d_model={d_model}")),
        TYPE_F32 => d_model
            .checked_mul(4)
            .ok_or_else(|| format!("{OUTPUT_WEIGHT_NAME} row_bytes overflow for d_model={d_model}")),
        d => Err(format!(
            "{OUTPUT_WEIGHT_NAME} has dtype {} ({}) unsupported for special-head row-slice fold (supported: Q8_0, BF16, F16, F32)",
            d,
            gguf::dtype_name(d)
        )),
    }
}

fn dequant_row_f32(dtype: u32, row_raw: &[u8], d_model: usize) -> Result<Vec<f32>, String> {
    match dtype {
        TYPE_Q8_0 => gguf::dequant_q8_0(row_raw, d_model).map_err(|e| e.to_string()),
        TYPE_BF16 => Ok(row_raw
            .chunks_exact(2)
            .map(|c| half::bf16::from_le_bytes([c[0], c[1]]).to_f32())
            .collect()),
        TYPE_F16 => Ok(row_raw
            .chunks_exact(2)
            .map(|c| half::f16::from_le_bytes([c[0], c[1]]).to_f32())
            .collect()),
        TYPE_F32 => Ok(row_raw
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect()),
        d => Err(format!("unsupported dtype {d} for row dequant")),
    }
}

fn encode_row_from_f32(dtype: u32, vals: &[f32]) -> Result<Vec<u8>, String> {
    match dtype {
        TYPE_Q8_0 => gguf::quant_q8_0(vals).map_err(|e| e.to_string()),
        TYPE_BF16 => {
            let mut out = Vec::with_capacity(vals.len() * 2);
            for (i, &x) in vals.iter().enumerate() {
                let bf = half::bf16::from_f32(x);
                if !bf.is_finite() {
                    return Err(format!("non-finite BF16 value {x} at col {i}"));
                }
                out.extend_from_slice(&bf.to_le_bytes());
            }
            Ok(out)
        }
        TYPE_F16 => {
            let mut out = Vec::with_capacity(vals.len() * 2);
            for (i, &x) in vals.iter().enumerate() {
                let h = half::f16::from_f32(x);
                if !h.is_finite() {
                    return Err(format!("non-finite F16 value {x} at col {i}"));
                }
                out.extend_from_slice(&h.to_le_bytes());
            }
            Ok(out)
        }
        TYPE_F32 => {
            let mut out = Vec::with_capacity(vals.len() * 4);
            for (i, &x) in vals.iter().enumerate() {
                if !x.is_finite() {
                    return Err(format!("non-finite F32 value {x} at col {i}"));
                }
                out.extend_from_slice(&x.to_le_bytes());
            }
            Ok(out)
        }
        d => Err(format!("unsupported dtype {d} for row encode")),
    }
}

fn merge_deltas(
    dst: &mut BTreeMap<String, (Vec<u64>, Vec<f32>)>,
    incoming: BTreeMap<String, (Vec<u64>, Vec<f32>)>,
    label: &str,
) -> Result<(), String> {
    if incoming.is_empty() {
        return Err(format!("{label} yielded 0 delta tensors"));
    }
    for (k, (ne, vals)) in incoming {
        if let Some((i, v)) = vals.iter().enumerate().find(|(_, v)| !v.is_finite()) {
            return Err(format!("{label}: tensor {k} has non-finite delta {v} at index {i}"));
        }
        if let Some((prev_ne, prev_vals)) = dst.get_mut(&k) {
            if *prev_ne != ne {
                return Err(format!("shape mismatch merging {k}: {:?} vs {:?}", prev_ne, ne));
            }
            for (i, (a, &b)) in prev_vals.iter_mut().zip(&vals).enumerate() {
                *a += b;
                if !a.is_finite() {
                    return Err(format!("non-finite merged delta for {k} at index {i}"));
                }
            }
        } else {
            dst.insert(k, (ne, vals));
        }
    }
    Ok(())
}

fn same_target_path(a: &Path, b: &Path) -> bool {
    if a == b {
        return true;
    }
    match (fs::canonicalize(a), fs::canonicalize(b)) {
        (Ok(ca), Ok(cb)) => ca == cb,
        _ => false,
    }
}

/// Stream-bake `--adapter`, `--loop-deltas`, and/or `--special-head` into `--base`, writing `--out` atomically.
pub fn bake_gguf(opts: &BakeOptions) -> Result<BakeManifest, String> {
    if opts.adapter.is_none() && opts.loop_deltas.is_none() && opts.special_head.is_none() {
        return Err("provide at least one of --adapter, --loop-deltas, or --special-head".into());
    }
    if !opts.scale.is_finite() {
        return Err(format!("--scale must be finite, got {}", opts.scale));
    }
    if !opts.loop_scale.is_finite() {
        return Err(format!("--loop-scale must be finite, got {}", opts.loop_scale));
    }
    if !opts.special_head_scale.is_finite() {
        return Err(format!("--special-head-scale must be finite, got {}", opts.special_head_scale));
    }
    if same_target_path(&opts.base, &opts.out) {
        return Err(format!("refusing to overwrite --base in place ({})", opts.base.display()));
    }

    // 1. Load and compose all deltas in exact F32
    let mut deltas: BTreeMap<String, (Vec<u64>, Vec<f32>)> = BTreeMap::new();
    let mut sources: Vec<BakeSourceRef> = Vec::new();
    let mut adapter_ref: Option<BakeSourceRef> = None;
    let mut loop_ref: Option<BakeSourceRef> = None;
    let mut special_ref: Option<BakeSourceRef> = None;
    let mut special_head_data: Option<gguf::SpecialHeadDeltaData> = None;

    if let Some(p) = opts.adapter.as_ref() {
        let (inc, n) = gguf::load_lora_deltas_f32(p, opts.scale)
            .map_err(|e| format!("load adapter {}: {e}", p.display()))?;
        merge_deltas(&mut deltas, inc, &format!("adapter {}", p.display()))?;
        let sha = gguf::sha256_file(p).map_err(|e| format!("hash adapter {}: {e}", p.display()))?;
        let sref = BakeSourceRef {
            kind: "lora".into(),
            path: p.display().to_string(),
            scale: opts.scale,
            sha256: sha,
            n_tensors: n,
        };
        adapter_ref = Some(sref.clone());
        sources.push(sref);
    }

    if let Some(p) = opts.loop_deltas.as_ref() {
        let (inc, n) = gguf::load_direct_deltas_f32(p, opts.loop_scale)
            .map_err(|e| format!("load loop_deltas {}: {e}", p.display()))?;
        merge_deltas(&mut deltas, inc, &format!("loop_deltas {}", p.display()))?;
        let sha = gguf::sha256_file(p).map_err(|e| format!("hash loop_deltas {}: {e}", p.display()))?;
        let sref = BakeSourceRef {
            kind: "loop_deltas".into(),
            path: p.display().to_string(),
            scale: opts.loop_scale,
            sha256: sha,
            n_tensors: n,
        };
        loop_ref = Some(sref.clone());
        sources.push(sref);
    }

    if let Some(p) = opts.special_head.as_ref() {
        let sh = gguf::load_special_head_delta_f32(p, opts.special_head_scale)
            .map_err(|e| format!("load special_head {}: {e}", p.display()))?;
        let sha = gguf::sha256_file(p).map_err(|e| format!("hash special_head {}: {e}", p.display()))?;
        let sref = BakeSourceRef {
            kind: "special_head".into(),
            path: p.display().to_string(),
            scale: opts.special_head_scale,
            sha256: sha,
            n_tensors: 1,
        };
        special_ref = Some(sref.clone());
        sources.push(sref);
        special_head_data = Some(sh);
    }

    // 2. Mmap base GGUF and parse lossless raw header
    let base_file = File::open(&opts.base).map_err(|e| format!("open base {}: {e}", opts.base.display()))?;
    // Safety: read-only mapping of immutable base GGUF file.
    let base_map = unsafe { Mmap::map(&base_file) }.map_err(|e| format!("mmap base {}: {e}", opts.base.display()))?;
    let raw = gguf::decode_raw(&base_map).map_err(|e| format!("decode base {}: {e}", opts.base.display()))?;

    // 3. Pre-validate every delta tensor (and optional special-head row slice) against base GGUF before touching disk
    let mut remaining: BTreeSet<&str> = deltas.keys().map(String::as_str).collect();
    for t in &raw.info.tensors {
        if let Some((d_ne, _)) = deltas.get(&t.name) {
            if &t.ne != d_ne {
                return Err(format!(
                    "tensor {} base ne {:?} != delta ne {:?}",
                    t.name, t.ne, d_ne
                ));
            }
            if !gguf::can_dequant_f32(t.dtype) {
                return Err(format!(
                    "tensor {} has base dtype {} ({}) which cannot be dequantized to F32",
                    t.name,
                    t.dtype,
                    gguf::dtype_name(t.dtype)
                ));
            }
            remaining.remove(t.name.as_str());
        }
    }
    if !remaining.is_empty() {
        let sample: Vec<&str> = remaining.into_iter().take(10).collect();
        return Err(format!("delta tensors missing from base GGUF: {sample:?}"));
    }
    if let Some(sh) = special_head_data.as_ref() {
        if deltas.contains_key(OUTPUT_WEIGHT_NAME) {
            return Err(format!(
                "cannot combine --special-head with full-tensor delta on {OUTPUT_WEIGHT_NAME}"
            ));
        }
        let out_t = raw
            .info
            .tensor(OUTPUT_WEIGHT_NAME)
            .ok_or_else(|| format!("base GGUF missing {OUTPUT_WEIGHT_NAME} required by --special-head"))?;
        if out_t.ne.len() != 2 {
            return Err(format!(
                "{OUTPUT_WEIGHT_NAME}: expected 2D tensor, got ne={:?}",
                out_t.ne
            ));
        }
        let out_d = usize::try_from(out_t.ne[0])
            .map_err(|_| format!("{OUTPUT_WEIGHT_NAME}: out_d {} overflows usize", out_t.ne[0]))?;
        let vocab_rows = usize::try_from(out_t.ne[1])
            .map_err(|_| format!("{OUTPUT_WEIGHT_NAME}: vocab_rows {} overflows usize", out_t.ne[1]))?;
        if out_d != sh.d_model {
            return Err(format!(
                "{OUTPUT_WEIGHT_NAME} d_model {out_d} != special_head d_model {}",
                sh.d_model
            ));
        }
        if sh.start >= sh.end || sh.end > vocab_rows {
            return Err(format!(
                "special_head range {}..{} out of bounds for {OUTPUT_WEIGHT_NAME} vocab_rows={vocab_rows}",
                sh.start, sh.end
            ));
        }
        let row_bytes = row_bytes_for_special_head(out_t.dtype, out_d)?;
        let expected_nbytes = vocab_rows
            .checked_mul(row_bytes)
            .ok_or_else(|| format!("{OUTPUT_WEIGHT_NAME}: vocab_rows({vocab_rows}) * row_bytes({row_bytes}) overflows usize"))?;
        if expected_nbytes != out_t.nbytes {
            return Err(format!(
                "{OUTPUT_WEIGHT_NAME} nbytes {} != vocab_rows({vocab_rows}) * row_bytes({row_bytes})",
                out_t.nbytes
            ));
        }
    }

    // 4. Prepare KV metadata (preserve every base KV byte-for-byte except refreshed bake metadata)
    let kept_kv: Vec<&gguf::RawKv> = raw
        .raw_kv
        .iter()
        .filter(|kv| !BAKE_META_KEYS.contains(&kv.key.as_str()))
        .collect();
    let mut folded_set: BTreeSet<String> = deltas.keys().cloned().collect();
    if special_head_data.is_some() {
        folded_set.insert(OUTPUT_WEIGHT_NAME.to_string());
    }
    let folded_tensors: Vec<String> = folded_set.into_iter().collect();
    let base_name = opts
        .base
        .file_name()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_else(|| opts.base.display().to_string());
    let mut extra_kv: Vec<(&str, String)> = vec![
        ("kps.bake.base", base_name),
        ("kps.bake.tensors", folded_tensors.join(",")),
    ];
    if let Some(sh) = special_head_data.as_ref() {
        extra_kv.push(("kps.bake.special_head_rows", format!("{}..{}", sh.start, sh.end)));
    }
    if let Some(name) = opts.name.as_deref().filter(|s| !s.is_empty()) {
        extra_kv.push(("kps.release.name", name.to_string()));
    }
    if let Some(note) = opts.note.as_deref().filter(|s| !s.is_empty()) {
        extra_kv.push(("kps.bake.note", note.to_string()));
    }

    let align = raw.alignment;
    let n_tensors = raw.info.tensors.len() as u64;
    let n_kv = (kept_kv.len() + extra_kv.len()) as u64;

    // 5. Stream-write output GGUF atomically via temp file beside target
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

    let write_res: Result<(String, u64, Vec<BakeTouchedTensor>, f64), String> = (|| {
        let f = File::create(&tmp_path).map_err(|e| format!("create {}: {e}", tmp_path.display()))?;
        let mut w = HashingWriter::new(BufWriter::with_capacity(8 << 20, f));

        // Header
        w.write_all(MAGIC).map_err(|e| e.to_string())?;
        w.write_all(&VERSION.to_le_bytes()).map_err(|e| e.to_string())?;
        w.write_all(&n_tensors.to_le_bytes()).map_err(|e| e.to_string())?;
        w.write_all(&n_kv.to_le_bytes()).map_err(|e| e.to_string())?;

        // Preserved base KVs (verbatim value bytes for all types including arrays/bools/ints)
        for kv in &kept_kv {
            gguf::write_str(&mut w, &kv.key).map_err(|e| e.to_string())?;
            w.write_all(&kv.vtype.to_le_bytes()).map_err(|e| e.to_string())?;
            w.write_all(&base_map[kv.val_start..kv.val_end]).map_err(|e| e.to_string())?;
        }
        // Bake metadata string KVs
        for (k, v) in &extra_kv {
            gguf::write_string_kv(&mut w, k, v).map_err(|e| e.to_string())?;
        }

        // Tensor info table
        let mut offset = 0u64;
        for t in &raw.info.tensors {
            let is_touched = deltas.contains_key(&t.name);
            let out_dtype = if is_touched { TYPE_F32 } else { t.dtype };
            let out_nbytes = if is_touched {
                let n_elems = gguf::tensor_elem_count(&t.ne).map_err(|e| e.to_string())?;
                let nbytes_u64 = n_elems
                    .checked_mul(4)
                    .ok_or_else(|| format!("tensor {}: F32 byte size overflows u64 for ne={:?}", t.name, t.ne))?;
                usize::try_from(nbytes_u64)
                    .map_err(|_| format!("tensor {}: F32 byte size {nbytes_u64} overflows usize", t.name))?
            } else {
                t.nbytes
            };
            gguf::write_str(&mut w, &t.name).map_err(|e| e.to_string())?;
            w.write_all(&(t.ne.len() as u32).to_le_bytes()).map_err(|e| e.to_string())?;
            for &d in &t.ne {
                w.write_all(&d.to_le_bytes()).map_err(|e| e.to_string())?;
            }
            w.write_all(&out_dtype.to_le_bytes()).map_err(|e| e.to_string())?;
            w.write_all(&offset.to_le_bytes()).map_err(|e| e.to_string())?;
            let aligned = gguf::checked_aligned_len(out_nbytes, align).map_err(|e| e.to_string())? as u64;
            offset = offset
                .checked_add(aligned)
                .ok_or_else(|| format!("tensor table offset overflow after {}", t.name))?;
        }

        // Align tensor data start to `align` (32 bytes)
        let header_len = w.bytes_written() as usize;
        gguf::write_pad(&mut w, header_len, align).map_err(|e| e.to_string())?;

        // Stream tensor payloads
        let mut touched = Vec::with_capacity(deltas.len() + usize::from(special_head_data.is_some()));
        let mut max_abs_delta = 0.0f64;
        let mut f32_buf: Vec<u8> = Vec::with_capacity(1 << 20);

        for t in &raw.info.tensors {
            if let Some((_, delta)) = deltas.get(&t.name) {
                let base_vals = raw
                    .info
                    .dequant_f32(&base_map, &t.name)
                    .map_err(|e| format!("dequant {}: {e}", t.name))?;
                if base_vals.len() != delta.len() {
                    return Err(format!(
                        "tensor {}: base len {} != delta len {}",
                        t.name,
                        base_vals.len(),
                        delta.len()
                    ));
                }
                let mut base_ss = 0.0f64;
                let mut delta_ss = 0.0f64;
                let mut d_max = 0.0f64;
                f32_buf.clear();
                for (idx, (&bv, &dv)) in base_vals.iter().zip(delta.iter()).enumerate() {
                    if !bv.is_finite() {
                        return Err(format!("tensor {}: non-finite base weight {bv} at index {idx}", t.name));
                    }
                    if !dv.is_finite() {
                        return Err(format!("tensor {}: non-finite delta {dv} at index {idx}", t.name));
                    }
                    let merged = bv + dv;
                    if !merged.is_finite() {
                        return Err(format!("tensor {}: non-finite merged weight {merged} at index {idx}", t.name));
                    }
                    let b64 = bv as f64;
                    let d64 = dv as f64;
                    base_ss += b64 * b64;
                    delta_ss += d64 * d64;
                    let ad = d64.abs();
                    if ad > d_max {
                        d_max = ad;
                    }
                    f32_buf.extend_from_slice(&merged.to_le_bytes());
                    if f32_buf.len() >= (1 << 20) {
                        w.write_all(&f32_buf).map_err(|e| e.to_string())?;
                        f32_buf.clear();
                    }
                }
                if !f32_buf.is_empty() {
                    w.write_all(&f32_buf).map_err(|e| e.to_string())?;
                    f32_buf.clear();
                }
                let out_nbytes = base_vals
                    .len()
                    .checked_mul(4)
                    .ok_or_else(|| format!("tensor {}: F32 byte length overflow", t.name))?;
                gguf::write_pad(&mut w, out_nbytes, align).map_err(|e| e.to_string())?;
                if d_max > max_abs_delta {
                    max_abs_delta = d_max;
                }
                let denom = base_vals.len().max(1) as f64;
                touched.push(BakeTouchedTensor {
                    tensor: t.name.clone(),
                    shape: t.ne.iter().rev().copied().collect(),
                    from: gguf::dtype_name(t.dtype),
                    to: "F32".into(),
                    base_rms: (base_ss / denom).sqrt(),
                    delta_rms: (delta_ss / denom).sqrt(),
                    delta_max: d_max,
                    rows_touched: None,
                });
            } else if t.name == OUTPUT_WEIGHT_NAME && special_head_data.is_some() {
                // Lossless row-slice fold: copy rows 0..start and end..vocab BYTE-FOR-BYTE verbatim,
                // dequantize/add/re-encode ONLY rows start..end in their original dtype!
                let sh = special_head_data.as_ref().unwrap();
                let (raw_bytes, _) = raw.info.raw(&base_map, &t.name).map_err(|e| e.to_string())?;
                let row_bytes = row_bytes_for_special_head(t.dtype, sh.d_model)?;
                let vocab_rows = usize::try_from(t.ne[1])
                    .map_err(|_| format!("{OUTPUT_WEIGHT_NAME}: vocab_rows {} overflows usize", t.ne[1]))?;
                let total_bytes = vocab_rows
                    .checked_mul(row_bytes)
                    .ok_or_else(|| format!("{OUTPUT_WEIGHT_NAME}: vocab_rows * row_bytes overflow"))?;
                let prefix_end = sh
                    .start
                    .checked_mul(row_bytes)
                    .ok_or_else(|| format!("{OUTPUT_WEIGHT_NAME}: prefix_end overflow"))?;
                let suffix_start = sh
                    .end
                    .checked_mul(row_bytes)
                    .ok_or_else(|| format!("{OUTPUT_WEIGHT_NAME}: suffix_start overflow"))?;
                w.write_all(&raw_bytes[..prefix_end]).map_err(|e| e.to_string())?;

                let mut base_ss = 0.0f64;
                let mut delta_ss = 0.0f64;
                let mut d_max = 0.0f64;
                let mut merged = vec![0.0f32; sh.d_model];
                let n_special = sh.end - sh.start;
                for r_rel in 0..n_special {
                    let r_abs = sh.start + r_rel;
                    let row_start = r_abs
                        .checked_mul(row_bytes)
                        .ok_or_else(|| format!("{OUTPUT_WEIGHT_NAME}: row_start overflow"))?;
                    let row_end = row_start
                        .checked_add(row_bytes)
                        .ok_or_else(|| format!("{OUTPUT_WEIGHT_NAME}: row_end overflow"))?;
                    let row_raw = &raw_bytes[row_start..row_end];
                    let base_row = dequant_row_f32(t.dtype, row_raw, sh.d_model)?;
                    let d_off = r_rel
                        .checked_mul(sh.d_model)
                        .ok_or_else(|| format!("{OUTPUT_WEIGHT_NAME}: delta offset overflow"))?;
                    let delta_row = &sh.delta[d_off..d_off + sh.d_model];
                    for j in 0..sh.d_model {
                        let bv = base_row[j];
                        let dv = delta_row[j];
                        if !bv.is_finite() {
                            return Err(format!("{OUTPUT_WEIGHT_NAME} row {r_abs} col {j}: non-finite base weight {bv}"));
                        }
                        if !dv.is_finite() {
                            return Err(format!("{OUTPUT_WEIGHT_NAME} row {r_abs} col {j}: non-finite delta {dv}"));
                        }
                        let mv = bv + dv;
                        if !mv.is_finite() {
                            return Err(format!("{OUTPUT_WEIGHT_NAME} row {r_abs} col {j}: non-finite merged weight {mv}"));
                        }
                        let b64 = bv as f64;
                        let d64 = dv as f64;
                        base_ss += b64 * b64;
                        delta_ss += d64 * d64;
                        let ad = d64.abs();
                        if ad > d_max {
                            d_max = ad;
                        }
                        merged[j] = mv;
                    }
                    let enc = encode_row_from_f32(t.dtype, &merged)?;
                    if enc.len() != row_bytes {
                        return Err(format!(
                            "{OUTPUT_WEIGHT_NAME} row {r_abs}: encoded {} bytes != expected {row_bytes}",
                            enc.len()
                        ));
                    }
                    w.write_all(&enc).map_err(|e| e.to_string())?;
                }
                w.write_all(&raw_bytes[suffix_start..total_bytes])
                    .map_err(|e| e.to_string())?;
                gguf::write_pad(&mut w, t.nbytes, align).map_err(|e| e.to_string())?;

                if d_max > max_abs_delta {
                    max_abs_delta = d_max;
                }
                let denom = n_special.saturating_mul(sh.d_model).max(1) as f64;
                let dt_name = gguf::dtype_name(t.dtype);
                touched.push(BakeTouchedTensor {
                    tensor: t.name.clone(),
                    shape: t.ne.iter().rev().copied().collect(),
                    from: dt_name.clone(),
                    to: dt_name,
                    base_rms: (base_ss / denom).sqrt(),
                    delta_rms: (delta_ss / denom).sqrt(),
                    delta_max: d_max,
                    rows_touched: Some([sh.start, sh.end]),
                });
            } else {
                // Untouched tensor: stream byte-for-byte verbatim
                w.write_all(&base_map[t.start..t.start + t.nbytes])
                    .map_err(|e| e.to_string())?;
                gguf::write_pad(&mut w, t.nbytes, align).map_err(|e| e.to_string())?;
            }
        }

        let (buf_w, out_sha, out_bytes) = w.finish().map_err(|e| e.to_string())?;
        let file = buf_w.into_inner().map_err(|e| e.to_string())?;
        file.sync_all().map_err(|e| e.to_string())?;
        Ok((out_sha, out_bytes, touched, max_abs_delta))
    })();

    let (out_sha, out_bytes, touched, max_abs_delta) = match write_res {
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

    let base_sha = gguf::sha256_slice(&base_map);
    let manifest = BakeManifest {
        base: BakeFileRef {
            path: opts.base.display().to_string(),
            sha256: base_sha,
            bytes: None,
        },
        out: BakeFileRef {
            path: opts.out.display().to_string(),
            sha256: out_sha,
            bytes: Some(out_bytes),
        },
        adapter: adapter_ref,
        loop_deltas: loop_ref,
        special_head: special_ref,
        sources,
        scale: opts.scale,
        loop_scale: opts.loop_scale,
        special_head_scale: opts.special_head_scale,
        max_abs_delta,
        touched_count: touched.len(),
        folded_tensors,
        touched,
    };

    if let Some(mj) = opts.merge_json.as_ref() {
        let mut json = serde_json::to_string_pretty(&manifest).map_err(|e| e.to_string())?;
        json.push('\n');
        gguf::write_file_atomic(mj, json.as_bytes())
            .map_err(|e| format!("write merge-json {}: {e}", mj.display()))?;
    }

    Ok(manifest)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lora::gguf::{
        self, RawTensor, TypedTensor, Value, ALIGNMENT, TYPE_BF16, TYPE_F16, TYPE_F32,
        TYPE_MXFP4, TYPE_Q4_K, TYPE_Q8_0,
    };

    /// Build a synthetic GGUF v3 containing rich metadata types (including ARRAY of STRING, ARRAY of I32, BOOL, F64)
    /// and tensors across multiple dtypes (F32, BF16, F16, Q8_0, MXFP4, and untouched Q4_K).
    fn build_rich_base_gguf() -> (Vec<u8>, Vec<u8>, Vec<u8>, Vec<u8>) {
        let mut b = Vec::new();
        b.extend_from_slice(MAGIC);
        b.extend_from_slice(&VERSION.to_le_bytes());

        // 5 tensors:
        // 0. blk.0.attn_q.weight (BF16, [4, 6] => ne [6, 4]) — will be LoRA-folded
        // 1. blk.0.attn_k.weight (Q8_0, [2, 32] => ne [32, 2]) — will be LoRA-folded
        // 2. blk.0.loop_msg_query.weight (F32, [4, 4] => ne [4, 4]) — will be loop-delta-folded
        // 3. blk.0.ffn_gate_up_exps.weight (MXFP4, [2, 32] => ne [32, 2]) — UNTOUCHED verbatim
        // 4. blk.0.untouched_q4k.weight (Q4_K, [1, 256] => ne [256, 1]) — UNTOUCHED verbatim (non-dequant quant)
        let n_tensors: u64 = 5;
        let n_kv: u64 = 6;
        b.extend_from_slice(&n_tensors.to_le_bytes());
        b.extend_from_slice(&n_kv.to_le_bytes());

        // KV 0: general.architecture (STRING)
        gguf::write_string_kv(&mut b, "general.architecture", "inkling2_loop").unwrap();
        // KV 1: test.flag (BOOL = 7, 1 byte)
        gguf::write_str(&mut b, "test.flag").unwrap();
        b.extend_from_slice(&7u32.to_le_bytes());
        b.push(1u8);
        // KV 2: test.precision (F64 = 12, 8 bytes)
        gguf::write_str(&mut b, "test.precision").unwrap();
        b.extend_from_slice(&12u32.to_le_bytes());
        b.extend_from_slice(&1.25f64.to_le_bytes());
        // KV 3: tokenizer.tokens (ARRAY = 9 of STRING = 8, len 3)
        gguf::write_str(&mut b, "tokenizer.tokens").unwrap();
        b.extend_from_slice(&9u32.to_le_bytes());
        b.extend_from_slice(&8u32.to_le_bytes());
        b.extend_from_slice(&3u64.to_le_bytes());
        for tok in ["<bos>", "hello", "world"] {
            gguf::write_str(&mut b, tok).unwrap();
        }
        // KV 4: tokenizer.token_type (ARRAY = 9 of I32 = 5, len 3)
        gguf::write_str(&mut b, "tokenizer.token_type").unwrap();
        b.extend_from_slice(&9u32.to_le_bytes());
        b.extend_from_slice(&5u32.to_le_bytes());
        b.extend_from_slice(&3u64.to_le_bytes());
        for tt in [3i32, 1, 1] {
            b.extend_from_slice(&tt.to_le_bytes());
        }
        // KV 5: kps.release.name (old value that must be stripped/overwritten on bake)
        gguf::write_string_kv(&mut b, "kps.release.name", "old-release").unwrap();

        // Tensor payloads
        let bf16_vals: Vec<f32> = (0..24).map(|i| (i as f32) * 0.25 - 2.0).collect();
        let bf16_bytes: Vec<u8> = bf16_vals.iter().flat_map(|&x| half::bf16::from_f32(x).to_le_bytes()).collect();

        // Q8_0: 2 blocks of 32 values (scale = 0.5, quants = -16..15 and 0..31)
        let mut q8_bytes = vec![0u8; 68];
        q8_bytes[0..2].copy_from_slice(&half::f16::from_f32(0.5).to_le_bytes());
        for j in 0..32 {
            q8_bytes[2 + j] = (j as i8 - 16) as u8;
        }
        q8_bytes[34..36].copy_from_slice(&half::f16::from_f32(0.25).to_le_bytes());
        for j in 0..32 {
            q8_bytes[36 + j] = (j as i8) as u8;
        }

        let loop_vals: Vec<f32> = (0..16).map(|i| (i as f32) * 0.1 - 0.5).collect();
        let loop_bytes: Vec<u8> = loop_vals.iter().flat_map(|&x| x.to_le_bytes()).collect();

        // MXFP4 untouched: 2 blocks of 17 bytes = 34 bytes with distinctive bit pattern
        let mxfp4_bytes: Vec<u8> = (0..34u8).map(|i| i.wrapping_mul(37).wrapping_add(13)).collect();
        // Q4_K untouched: 1 block of 144 bytes with distinctive bit pattern
        let q4k_bytes: Vec<u8> = (0..144u8).map(|i| i.wrapping_mul(73).wrapping_add(5)).collect();

        let tensors: Vec<RawTensor> = vec![
            RawTensor { name: "blk.0.attn_q.weight".into(), ne: vec![6, 4], dtype: TYPE_BF16, bytes: bf16_bytes.clone() },
            RawTensor { name: "blk.0.attn_k.weight".into(), ne: vec![32, 2], dtype: TYPE_Q8_0, bytes: q8_bytes },
            RawTensor { name: "blk.0.loop_msg_query.weight".into(), ne: vec![4, 4], dtype: TYPE_F32, bytes: loop_bytes },
            RawTensor { name: "blk.0.ffn_gate_up_exps.weight".into(), ne: vec![32, 2], dtype: TYPE_MXFP4, bytes: mxfp4_bytes.clone() },
            RawTensor { name: "blk.0.untouched_q4k.weight".into(), ne: vec![256, 1], dtype: TYPE_Q4_K, bytes: q4k_bytes.clone() },
        ];

        let mut offset = 0usize;
        for t in &tensors {
            gguf::write_str(&mut b, &t.name).unwrap();
            b.extend_from_slice(&(t.ne.len() as u32).to_le_bytes());
            for &d in &t.ne {
                b.extend_from_slice(&d.to_le_bytes());
            }
            b.extend_from_slice(&t.dtype.to_le_bytes());
            b.extend_from_slice(&(offset as u64).to_le_bytes());
            offset += gguf::aligned_len(t.bytes.len(), ALIGNMENT);
        }
        let hlen = b.len();
        gguf::write_pad(&mut b, hlen, ALIGNMENT).unwrap();
        for t in &tensors {
            b.extend_from_slice(&t.bytes);
            gguf::write_pad(&mut b, t.bytes.len(), ALIGNMENT).unwrap();
        }
        (b, bf16_bytes, mxfp4_bytes, q4k_bytes)
    }

    #[test]
    fn recut_bake_exact_f32_lora_and_loop_deltas_with_verbatim_untouched_and_metadata() {
        let dir = tempfile::tempdir().unwrap();
        let base_path = dir.path().join("base.gguf");
        let adapter_path = dir.path().join("adapter.gguf");
        let loop_path = dir.path().join("loop_deltas.gguf");
        let out_path = dir.path().join("baked.gguf");
        let merge_path = dir.path().join("MERGE.json");

        let (base_bytes, _bf16_raw, mxfp4_raw, q4k_raw) = build_rich_base_gguf();
        fs::write(&base_path, &base_bytes).unwrap();
        let base_info = gguf::decode_raw(&base_bytes).unwrap();
        let base_q_f32 = base_info.info.dequant_f32(&base_bytes, "blk.0.attn_q.weight").unwrap();
        let base_k_f32 = base_info.info.dequant_f32(&base_bytes, "blk.0.attn_k.weight").unwrap();
        let base_loop_f32 = base_info.info.dequant_f32(&base_bytes, "blk.0.loop_msg_query.weight").unwrap();

        // Build LoRA adapter targeting attn_q ([4, 6], rank 2) and attn_k ([2, 32], rank 2), alpha = 8.0
        let alpha = 8.0f32;
        let lora_scale = 0.5f32;
        let qa: Vec<f32> = (0..12).map(|i| (i as f32 - 5.0) * 0.1).collect(); // [2, 6]
        let qb: Vec<f32> = (0..8).map(|i| (i as f32 + 1.0) * 0.2).collect(); // [4, 2]
        let ka: Vec<f32> = (0..64).map(|i| ((i % 7) as f32 - 3.0) * 0.05).collect(); // [2, 32]
        let kb: Vec<f32> = vec![0.3, -0.4, 0.2, 0.5]; // [2, 2]

        let adapter_kv = vec![
            ("general.type".into(), Value::Str("adapter".into())),
            ("adapter.lora.alpha".into(), Value::F32(alpha)),
        ];
        let adapter_tensors = vec![
            TypedTensor::from_shape("blk.0.attn_q.weight.lora_a", &[2, 6], TYPE_F32, qa.clone()).unwrap(),
            TypedTensor::from_shape("blk.0.attn_q.weight.lora_b", &[4, 2], TYPE_F32, qb.clone()).unwrap(),
            TypedTensor::from_shape("blk.0.attn_k.weight.lora_a", &[2, 32], TYPE_F16, ka.clone()).unwrap(),
            TypedTensor::from_shape("blk.0.attn_k.weight.lora_b", &[2, 2], TYPE_F32, kb.clone()).unwrap(),
        ];
        let adapter_bytes = gguf::encode_typed(&adapter_kv, &adapter_tensors);
        fs::write(&adapter_path, &adapter_bytes).unwrap();

        // Build direct loop_deltas targeting blk.0.loop_msg_query.weight ([4, 4])
        let loop_scale = 0.25f32;
        let ld: Vec<f32> = (0..16).map(|i| (i as f32 + 1.0) * 0.04).collect();
        let loop_kv = vec![("adapter.type".into(), Value::Str("loop_ctrl_delta".into()))];
        let loop_tensors = vec![
            TypedTensor::from_shape("blk.0.loop_msg_query.weight.delta", &[4, 4], TYPE_F32, ld.clone()).unwrap(),
        ];
        fs::write(&loop_path, gguf::encode_typed(&loop_kv, &loop_tensors)).unwrap();

        let manifest = bake_gguf(&BakeOptions {
            base: base_path.clone(),
            adapter: Some(adapter_path.clone()),
            scale: lora_scale,
            loop_deltas: Some(loop_path.clone()),
            loop_scale,
            special_head: None,
            special_head_scale: 1.0,
            out: out_path.clone(),
            merge_json: Some(merge_path.clone()),
            name: Some("test-bake-v1".into()),
            note: Some("unit-test".into()),
        })
        .unwrap();

        // Verify output GGUF alignment & decoding
        let out_bytes = fs::read(&out_path).unwrap();
        assert_eq!(out_bytes.len() % ALIGNMENT, 0, "baked GGUF must end on 32-byte boundary");
        let out_raw = gguf::decode_raw(&out_bytes).unwrap();
        assert_eq!(out_raw.info.tensors.len(), 5);
        for t in &out_raw.info.tensors {
            assert_eq!(t.start % ALIGNMENT, 0, "tensor {} must start 32-byte aligned", t.name);
        }

        // Verify untouched tensors are BYTE-FOR-BYTE identical
        let (out_mxfp4, mxfp4_ti) = out_raw.info.raw(&out_bytes, "blk.0.ffn_gate_up_exps.weight").unwrap();
        assert_eq!(mxfp4_ti.dtype, TYPE_MXFP4);
        assert_eq!(out_mxfp4, mxfp4_raw.as_slice(), "untouched MXFP4 tensor must be verbatim");

        let (out_q4k, q4k_ti) = out_raw.info.raw(&out_bytes, "blk.0.untouched_q4k.weight").unwrap();
        assert_eq!(q4k_ti.dtype, TYPE_Q4_K);
        assert_eq!(out_q4k, q4k_raw.as_slice(), "untouched Q4_K tensor must be verbatim");

        // Verify rich metadata (BOOL, F64, ARRAY<STRING>, ARRAY<I32>) preserved BYTE-FOR-BYTE
        for key in ["general.architecture", "test.flag", "test.precision", "tokenizer.tokens", "tokenizer.token_type"] {
            let orig_kv = base_info.raw_kv.iter().find(|k| k.key == key).unwrap();
            let baked_kv = out_raw.raw_kv.iter().find(|k| k.key == key).unwrap();
            assert_eq!(orig_kv.vtype, baked_kv.vtype, "kv {key} vtype changed");
            assert_eq!(
                &base_bytes[orig_kv.val_start..orig_kv.val_end],
                &out_bytes[baked_kv.val_start..baked_kv.val_end],
                "kv {key} raw payload bytes changed"
            );
        }
        assert_eq!(out_raw.info.get_str("kps.release.name"), Some("test-bake-v1"));
        assert_eq!(out_raw.info.get_str("kps.bake.note"), Some("unit-test"));
        assert_eq!(out_raw.info.get_str("kps.bake.base"), Some("base.gguf"));

        // Verify exact F32 fold for attn_q (BF16 -> F32)
        assert_eq!(out_raw.info.tensor("blk.0.attn_q.weight").unwrap().dtype, TYPE_F32);
        let baked_q = out_raw.info.f32s(&out_bytes, "blk.0.attn_q.weight").unwrap();
        let mult = lora_scale * alpha / 2.0;
        let mut expected_max = 0.0f64;
        for o in 0..4 {
            for i in 0..6 {
                let mut d = 0.0f32;
                for r in 0..2 {
                    d += (qb[o * 2 + r] * mult) * qa[r * 6 + i];
                }
                expected_max = expected_max.max((d as f64).abs());
                let want = base_q_f32[o * 6 + i] + d;
                assert!((baked_q[o * 6 + i] - want).abs() < 1e-6, "attn_q[{o},{i}]");
            }
        }

        // Verify exact F32 fold for attn_k (Q8_0 -> F32, with F16 lora_a)
        assert_eq!(out_raw.info.tensor("blk.0.attn_k.weight").unwrap().dtype, TYPE_F32);
        let baked_k = out_raw.info.f32s(&out_bytes, "blk.0.attn_k.weight").unwrap();
        let ka_f16: Vec<f32> = ka.iter().map(|&x| half::f16::from_f32(x).to_f32()).collect();
        for o in 0..2 {
            for i in 0..32 {
                let mut d = 0.0f32;
                for r in 0..2 {
                    d += (kb[o * 2 + r] * mult) * ka_f16[r * 32 + i];
                }
                expected_max = expected_max.max((d as f64).abs());
                let want = base_k_f32[o * 32 + i] + d;
                assert!((baked_k[o * 32 + i] - want).abs() < 1e-6, "attn_k[{o},{i}]");
            }
        }

        // Verify exact F32 fold for loop_msg_query
        assert_eq!(out_raw.info.tensor("blk.0.loop_msg_query.weight").unwrap().dtype, TYPE_F32);
        let baked_loop = out_raw.info.f32s(&out_bytes, "blk.0.loop_msg_query.weight").unwrap();
        for i in 0..16 {
            let d = ld[i] * loop_scale;
            expected_max = expected_max.max((d as f64).abs());
            assert!((baked_loop[i] - (base_loop_f32[i] + d)).abs() < 1e-7, "loop[{i}]");
        }

        // Verify MERGE.json proof on disk matches actual SHA-256s and stats
        let parsed: BakeManifest = serde_json::from_str(&fs::read_to_string(&merge_path).unwrap()).unwrap();
        assert_eq!(parsed.base.sha256, gguf::sha256_file(&base_path).unwrap());
        assert_eq!(parsed.out.sha256, gguf::sha256_file(&out_path).unwrap());
        assert_eq!(parsed.out.bytes, Some(out_bytes.len() as u64));
        assert_eq!(parsed.adapter.as_ref().unwrap().sha256, gguf::sha256_file(&adapter_path).unwrap());
        assert_eq!(parsed.loop_deltas.as_ref().unwrap().sha256, gguf::sha256_file(&loop_path).unwrap());
        assert_eq!(parsed.touched_count, 3);
        assert_eq!(
            parsed.folded_tensors,
            vec!["blk.0.attn_k.weight", "blk.0.attn_q.weight", "blk.0.loop_msg_query.weight"]
        );
        assert!((parsed.max_abs_delta - expected_max).abs() < 1e-6);
        assert_eq!(manifest.out.sha256, parsed.out.sha256);
    }

    #[test]
    fn recut_bake_refuses_invalid_inputs_without_creating_output() {
        let dir = tempfile::tempdir().unwrap();
        let base_path = dir.path().join("base.gguf");
        let out_path = dir.path().join("out.gguf");
        let (base_bytes, _, _, _) = build_rich_base_gguf();
        fs::write(&base_path, &base_bytes).unwrap();

        // 1. Neither adapter nor loop_deltas
        let err = bake_gguf(&BakeOptions {
            base: base_path.clone(),
            adapter: None,
            scale: 1.0,
            loop_deltas: None,
            loop_scale: 1.0,
            special_head: None,
            special_head_scale: 1.0,
            out: out_path.clone(),
            merge_json: None,
            name: None,
            note: None,
        })
        .unwrap_err();
        assert!(err.contains("--adapter"), "{err}");

        // 2. Missing target tensor in base GGUF
        let bad_delta_path = dir.path().join("bad_delta.gguf");
        let bad_ts = vec![TypedTensor::from_shape("blk.99.missing.weight.delta", &[2, 2], TYPE_F32, vec![1.0; 4]).unwrap()];
        fs::write(&bad_delta_path, gguf::encode_typed(&[], &bad_ts)).unwrap();
        let err = bake_gguf(&BakeOptions {
            base: base_path.clone(),
            adapter: None,
            scale: 1.0,
            loop_deltas: Some(bad_delta_path),
            loop_scale: 1.0,
            special_head: None,
            special_head_scale: 1.0,
            out: out_path.clone(),
            merge_json: None,
            name: None,
            note: None,
        })
        .unwrap_err();
        assert!(err.contains("missing from base"), "{err}");
        assert!(!out_path.exists(), "must not create output file on validation failure");

        // 3. Refuses overwriting --base in place
        let ok_delta_path = dir.path().join("ok_delta.gguf");
        let ok_ts = vec![TypedTensor::from_shape("blk.0.loop_msg_query.weight.delta", &[4, 4], TYPE_F32, vec![0.1; 16]).unwrap()];
        fs::write(&ok_delta_path, gguf::encode_typed(&[], &ok_ts)).unwrap();
        let err = bake_gguf(&BakeOptions {
            base: base_path.clone(),
            adapter: None,
            scale: 1.0,
            loop_deltas: Some(ok_delta_path),
            loop_scale: 1.0,
            special_head: None,
            special_head_scale: 1.0,
            out: base_path.clone(),
            merge_json: None,
            name: None,
            note: None,
        })
        .unwrap_err();
        assert!(err.contains("in place"), "{err}");
    }

    #[test]
    fn recut_bake_special_head_q8_0_and_float_dtypes_preserve_untouched_rows_verbatim() {
        let dir = tempfile::tempdir().unwrap();
        let vocab_rows = 24usize;
        let d_model = 64usize; // 2 Q8_0 blocks per row -> 68 bytes/row
        let spec_start = 18usize;
        let spec_end = 22usize; // untouched: 0..18 AND 22..24
        let n_special = spec_end - spec_start;
        let scale = 0.75f32;

        // Deterministic base rows, with row 20 (inside special slice) intentionally all-zero to test max_abs == 0.0
        let mut base_f32 = vec![0.0f32; vocab_rows * d_model];
        for r in 0..vocab_rows {
            if r == 20 {
                continue;
            }
            for c in 0..d_model {
                let v = (((r * 31 + c * 17) % 97) as f32 - 48.0) * 0.03;
                base_f32[r * d_model + c] = v;
            }
        }

        // Delta rows: non-zero on rows 18, 19, 21; exact zero on row 20 so merged row 20 stays all-zero!
        let mut delta_f32 = vec![0.0f32; n_special * d_model];
        for r_rel in 0..n_special {
            if spec_start + r_rel == 20 {
                continue;
            }
            for c in 0..d_model {
                delta_f32[r_rel * d_model + c] = (((r_rel * 13 + c * 7) % 41) as f32 - 20.0) * 0.04;
            }
        }

        // Write special_head_deltas.gguf
        let spec_path = dir.path().join("special_head_deltas.gguf");
        let spec_kv = vec![
            ("general.type".into(), Value::Str("adapter".into())),
            (gguf::SPECIAL_HEAD_KV_START.into(), Value::U32(spec_start as u32)),
            (gguf::SPECIAL_HEAD_KV_END.into(), Value::U32(spec_end as u32)),
        ];
        let spec_t = TypedTensor::from_shape(
            gguf::SPECIAL_HEAD_TENSOR_NAME,
            &[n_special, d_model],
            TYPE_F32,
            delta_f32.clone(),
        )
        .unwrap();
        fs::write(&spec_path, gguf::encode_typed(&spec_kv, &[spec_t])).unwrap();

        for (dtype, label, max_tol) in [
            (TYPE_Q8_0, "Q8_0", 0.02f32),
            (TYPE_BF16, "BF16", 0.02f32),
            (TYPE_F16, "F16", 2e-3f32),
            (TYPE_F32, "F32", 1e-6f32),
        ] {
            let mut raw_output_bytes = Vec::new();
            for r in 0..vocab_rows {
                let row = &base_f32[r * d_model..(r + 1) * d_model];
                raw_output_bytes.extend(encode_row_from_f32(dtype, row).unwrap());
            }
            let row_bytes = row_bytes_for_special_head(dtype, d_model).unwrap();
            assert_eq!(raw_output_bytes.len(), vocab_rows * row_bytes);

            let base_path = dir.path().join(format!("base_{label}.gguf"));
            let out_path = dir.path().join(format!("baked_{label}.gguf"));
            let merge_path = dir.path().join(format!("merge_{label}.json"));

            let base_kv = vec![
                ("general.architecture".into(), Value::Str("inkling2_loop".into())),
                ("kps.bake.base".into(), Value::Str("base_placeholder".into())),
                ("kps.bake.tensors".into(), Value::Str("output.weight".into())),
                ("kps.bake.special_head_rows".into(), Value::Str("18..22".into())),
            ];
            let base_raw_t = vec![RawTensor {
                name: "output.weight".into(),
                ne: vec![d_model as u64, vocab_rows as u64],
                dtype,
                bytes: raw_output_bytes.clone(),
            }];
            let base_bytes = gguf::encode_raw(&base_kv, &base_raw_t);
            fs::write(&base_path, &base_bytes).unwrap();
            let base_decoded = gguf::decode_raw(&base_bytes).unwrap();
            let base_deq = base_decoded.info.dequant_f32(&base_bytes, "output.weight").unwrap();

            let manifest = bake_gguf(&BakeOptions {
                base: base_path.clone(),
                adapter: None,
                scale: 1.0,
                loop_deltas: None,
                loop_scale: 1.0,
                special_head: Some(spec_path.clone()),
                special_head_scale: scale,
                out: out_path.clone(),
                merge_json: Some(merge_path.clone()),
                name: None,
                note: None,
            })
            .unwrap();

            let out_bytes = fs::read(&out_path).unwrap();
            let out_decoded = gguf::decode_raw(&out_bytes).unwrap();
            let (out_raw, out_ti) = out_decoded.info.raw(&out_bytes, "output.weight").unwrap();

            // 1. Original dtype and exact tensor byte length preserved!
            assert_eq!(out_ti.dtype, dtype, "{label}: dtype must be preserved");
            assert_eq!(out_ti.nbytes, raw_output_bytes.len(), "{label}: tensor byte size must be preserved");

            // 2. Untouched rows 0..start and end..vocab are 100% BYTE-FOR-BYTE IDENTICAL!
            assert_eq!(
                &out_raw[..spec_start * row_bytes],
                &raw_output_bytes[..spec_start * row_bytes],
                "{label}: rows 0..{spec_start} must be byte-for-byte identical"
            );
            assert_eq!(
                &out_raw[spec_end * row_bytes..],
                &raw_output_bytes[spec_end * row_bytes..],
                "{label}: rows {spec_end}..{vocab_rows} must be byte-for-byte identical"
            );

            // 3. Touched rows start..end accurately reflect base + scale * delta (and zero row stays zero!)
            let out_deq = out_decoded.info.dequant_f32(&out_bytes, "output.weight").unwrap();
            for r_rel in 0..n_special {
                let r_abs = spec_start + r_rel;
                if r_abs == 20 {
                    // All-zero block stays exact zero
                    assert!(out_raw[r_abs * row_bytes..(r_abs + 1) * row_bytes].iter().all(|&b| b == 0));
                    continue;
                }
                for c in 0..d_model {
                    let want = base_deq[r_abs * d_model + c] + scale * delta_f32[r_rel * d_model + c];
                    let got = out_deq[r_abs * d_model + c];
                    assert!(
                        (got - want).abs() <= max_tol,
                        "{label} row {r_abs} col {c}: got={got} want={want} diff={}",
                        (got - want).abs()
                    );
                }
            }

            // 4. Exact file size preserved when KV byte lengths match (Q8_0 tensor payload size identical)
            let base_data_len = base_bytes.len() - base_decoded.info.tensors[0].start;
            let out_data_len = out_bytes.len() - out_decoded.info.tensors[0].start;
            assert_eq!(out_data_len, base_data_len, "{label}: tensor data section size must be preserved");

            // 5. Manifest + GGUF metadata proof
            assert_eq!(out_decoded.info.get_str("kps.bake.special_head_rows"), Some("18..22"));
            assert_eq!(out_decoded.info.get_str("kps.bake.tensors"), Some("output.weight"));
            assert_eq!(manifest.touched_count, 1);
            assert_eq!(manifest.touched[0].from, label);
            assert_eq!(manifest.touched[0].to, label);
            assert_eq!(manifest.touched[0].rows_touched, Some([spec_start, spec_end]));
            assert!(manifest.touched[0].delta_rms > 0.0);
            assert!(manifest.touched[0].delta_max > 0.0);
            assert!(manifest.special_head.is_some());
            assert_eq!(manifest.special_head_scale, scale);
        }
    }

    #[test]
    fn recut_bake_refuses_nan_deltas_and_non_finite_merged_weights() {
        let dir = tempfile::tempdir().unwrap();
        let base_path = dir.path().join("base.gguf");
        let out_path = dir.path().join("out.gguf");
        let merge_path = dir.path().join("MERGE.json");
        let (base_bytes, _, _, _) = build_rich_base_gguf();
        fs::write(&base_path, &base_bytes).unwrap();

        // 1. Direct delta containing NaN -> refused before creating output or MERGE.json
        let nan_delta_path = dir.path().join("nan_delta.gguf");
        let mut nan_vals = vec![0.0f32; 16];
        nan_vals[3] = f32::NAN;
        let nan_ts = vec![TypedTensor::from_shape("blk.0.loop_msg_query.weight.delta", &[4, 4], TYPE_F32, nan_vals).unwrap()];
        fs::write(&nan_delta_path, gguf::encode_typed(&[], &nan_ts)).unwrap();
        let err = bake_gguf(&BakeOptions {
            base: base_path.clone(),
            adapter: None,
            scale: 1.0,
            loop_deltas: Some(nan_delta_path),
            loop_scale: 1.0,
            special_head: None,
            special_head_scale: 1.0,
            out: out_path.clone(),
            merge_json: Some(merge_path.clone()),
            name: None,
            note: None,
        })
        .unwrap_err();
        assert!(err.contains("non-finite"), "{err}");
        assert!(!out_path.exists());
        assert!(!merge_path.exists());

        // 2. Finite base + finite delta that overflows to +Inf on merge -> refused & temp file cleaned up
        let huge_base_path = dir.path().join("huge_base.gguf");
        let huge_base_ts = vec![TypedTensor::from_shape("blk.0.w", &[2, 2], TYPE_F32, vec![f32::MAX; 4]).unwrap()];
        fs::write(&huge_base_path, gguf::encode_typed(&[], &huge_base_ts)).unwrap();
        let huge_delta_path = dir.path().join("huge_delta.gguf");
        let huge_delta_ts = vec![TypedTensor::from_shape("blk.0.w.delta", &[2, 2], TYPE_F32, vec![f32::MAX; 4]).unwrap()];
        fs::write(&huge_delta_path, gguf::encode_typed(&[], &huge_delta_ts)).unwrap();
        let err = bake_gguf(&BakeOptions {
            base: huge_base_path,
            adapter: None,
            scale: 1.0,
            loop_deltas: Some(huge_delta_path),
            loop_scale: 1.0,
            special_head: None,
            special_head_scale: 1.0,
            out: out_path.clone(),
            merge_json: Some(merge_path.clone()),
            name: None,
            note: None,
        })
        .unwrap_err();
        assert!(err.contains("non-finite merged"), "{err}");
        assert!(!out_path.exists());
        assert!(!merge_path.exists());
        let left_tmps: Vec<_> = fs::read_dir(dir.path())
            .unwrap()
            .filter_map(|e| e.ok())
            .filter(|e| e.file_name().to_string_lossy().ends_with(".tmp"))
            .collect();
        assert!(left_tmps.is_empty(), "orphan tmp files left behind: {left_tmps:?}");
    }
}
