// SPDX-License-Identifier: Apache-2.0
//! Lazy multi-shard BF16 safetensors loader for Muse Glimmer 1.5 (`muse_glimmer`).
//!
//! Uses `memmap2` per shard so 56 GiB checkpoints are never duplicated in RAM or on disk.
//! Preserves HF `rotate_half` Q/K orientation so LoRA adapters export directly in HF/PEFT layout,
//! and stores layer weights compactly as BF16 (`u16`) with block-norm `+1.0` shifts applied when
//! materialized to `f32`.

use std::collections::HashMap;
use std::fs::File;
use std::path::{Path, PathBuf};

use anyhow::{bail, Context, Result};
use half::{bf16, f16};
use memmap2::Mmap;
use safetensors::tensor::Dtype as StDtype;
use safetensors::SafeTensors;
use serde::Deserialize;

use crate::glimmer::body::par_for;
use crate::glimmer::config::GlimmerConfig;

#[derive(Deserialize)]
struct SafetensorsIndex {
    weight_map: HashMap<String, String>,
}

struct CachedTensorMeta {
    dtype: StDtype,
    shape: Vec<usize>,
    start: usize,
    end: usize,
}

struct CachedShard {
    mmap: Mmap,
    tensors: HashMap<String, CachedTensorMeta>,
}

fn build_cached_shard(mmap: Mmap, label: &str) -> Result<CachedShard> {
    let base = mmap.as_ptr() as usize;
    let total_len = mmap.len();
    let st = SafeTensors::deserialize(&mmap).with_context(|| format!("parse {label}"))?;
    let mut tensors = HashMap::new();
    for (name, view) in st.tensors() {
        let data = view.data();
        let start = (data.as_ptr() as usize)
            .checked_sub(base)
            .with_context(|| format!("tensor {name} pointer precedes mmap base in {label}"))?;
        let end = start + data.len();
        if end > total_len {
            bail!("tensor {name} range [{start}..{end}] exceeds mmap len {total_len} in {label}");
        }
        tensors.insert(
            name,
            CachedTensorMeta {
                dtype: view.dtype(),
                shape: view.shape().to_vec(),
                start,
                end,
            },
        );
    }
    Ok(CachedShard { mmap, tensors })
}

/// Memory-mapped multi-shard (or single-file) safetensors reader with cached per-shard tensor headers.
pub struct ShardedSafetensors {
    root: PathBuf,
    weight_map: HashMap<String, String>,
    shards: HashMap<String, CachedShard>,
}

impl ShardedSafetensors {
    /// Open a Hugging Face model directory containing either `model.safetensors.index.json`
    /// or a single `model.safetensors`.
    pub fn open_dir(dir: &Path) -> Result<Self> {
        let index_path = dir.join("model.safetensors.index.json");
        let (weight_map, initial_shard) = if index_path.is_file() {
            let text = std::fs::read_to_string(&index_path)
                .with_context(|| format!("read {}", index_path.display()))?;
            let idx: SafetensorsIndex = serde_json::from_str(&text)
                .with_context(|| format!("parse {}", index_path.display()))?;
            (idx.weight_map, None)
        } else {
            let single = dir.join("model.safetensors");
            if !single.is_file() {
                bail!(
                    "expected model.safetensors.index.json or model.safetensors in {}",
                    dir.display()
                );
            }
            let mmap = mmap_file(&single)?;
            let cached = build_cached_shard(mmap, &single.display().to_string())?;
            let mut wm = HashMap::new();
            for name in cached.tensors.keys() {
                wm.insert(name.clone(), "model.safetensors".to_string());
            }
            (wm, Some(("model.safetensors".to_string(), cached)))
        };
        let mut shards = HashMap::new();
        if let Some((k, m)) = initial_shard {
            shards.insert(k, m);
        }
        Ok(Self {
            root: dir.to_path_buf(),
            weight_map,
            shards,
        })
    }

    pub fn contains(&self, name: &str) -> bool {
        self.weight_map.contains_key(name)
    }

    pub fn tensor_names(&self) -> impl Iterator<Item = &str> {
        self.weight_map.keys().map(String::as_str)
    }

    fn ensure_shard(&mut self, shard_file: &str) -> Result<&CachedShard> {
        if !self.shards.contains_key(shard_file) {
            let path = self.root.join(shard_file);
            let part_path = self.root.join(format!("{shard_file}.part"));
            let wait_staging = std::env::var("INCUBATOR_WAIT_FOR_STAGING")
                .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
                .unwrap_or(false);
            if wait_staging && (!path.is_file() || part_path.is_file()) {
                eprintln!(
                    "ShardedSafetensors: waiting for staged shard {}...",
                    path.display()
                );
                while !path.is_file() || part_path.is_file() {
                    std::thread::sleep(std::time::Duration::from_secs(2));
                }
            }
            let mmap = mmap_file(&path)?;
            let cached = build_cached_shard(mmap, shard_file)?;
            self.shards.insert(shard_file.to_string(), cached);
        }
        Ok(&self.shards[shard_file])
    }

    fn lookup_tensor(&mut self, name: &str, expected_shape: &[usize]) -> Result<(StDtype, &[u8])> {
        let shard = self
            .weight_map
            .get(name)
            .cloned()
            .with_context(|| format!("missing tensor {name}"))?;
        let cached = self.ensure_shard(&shard)?;
        let meta = cached
            .tensors
            .get(name)
            .with_context(|| format!("tensor {name} in {shard}"))?;
        if meta.shape.as_slice() != expected_shape {
            bail!(
                "tensor {name} shape mismatch: got {:?}, expected {:?}",
                meta.shape,
                expected_shape
            );
        }
        Ok((meta.dtype, &cached.mmap[meta.start..meta.end]))
    }

    /// Read a tensor verbatim as compact BF16 words (`u16`), checking exact shape.
    pub fn read_bf16(&mut self, name: &str, expected_shape: &[usize]) -> Result<Vec<u16>> {
        let (dtype, data) = self.lookup_tensor(name, expected_shape)?;
        let n: usize = expected_shape.iter().product();
        match dtype {
            StDtype::BF16 => {
                let mut out = vec![0u16; n];
                #[cfg(target_endian = "little")]
                {
                    // Safety: u16 has 2-byte elements and little-endian byte order matches safetensors BF16.
                    unsafe {
                        std::ptr::copy_nonoverlapping(data.as_ptr(), out.as_mut_ptr() as *mut u8, n * 2);
                    }
                }
                #[cfg(not(target_endian = "little"))]
                {
                    for (dst, c) in out.iter_mut().zip(data.chunks_exact(2)) {
                        *dst = u16::from_le_bytes([c[0], c[1]]);
                    }
                }
                Ok(out)
            }
            StDtype::F16 => Ok(data
                .chunks_exact(2)
                .map(|c| bf16::from_f32(f16::from_le_bytes([c[0], c[1]]).to_f32()).to_bits())
                .collect()),
            StDtype::F32 => Ok(data
                .chunks_exact(4)
                .map(|c| bf16::from_f32(f32::from_le_bytes([c[0], c[1], c[2], c[3]])).to_bits())
                .collect()),
            other => bail!("unsupported dtype {other:?} for tensor {name}"),
        }
    }

    /// Read a tensor as `f32` directly from mmap in parallel, adding `GlimmerConfig::norm_shift(name)` if requested.
    pub fn read_f32_with_shift(
        &mut self,
        name: &str,
        expected_shape: &[usize],
        apply_norm_shift: bool,
    ) -> Result<Vec<f32>> {
        let shift = if apply_norm_shift {
            GlimmerConfig::norm_shift(name) as f32
        } else {
            0.0
        };
        let (dtype, data) = self.lookup_tensor(name, expected_shape)?;
        let n: usize = expected_shape.iter().product();
        let mut out = vec![0.0f32; n];
        const CHUNK: usize = 65_536;
        let n_chunks = n.div_ceil(CHUNK);
        let src_ptr = data.as_ptr() as usize;
        let dst_ptr = out.as_mut_ptr() as usize;
        match dtype {
            StDtype::BF16 => {
                par_for(n_chunks, |ci| {
                    let i0 = ci * CHUNK;
                    let len = (n - i0).min(CHUNK);
                    let src = unsafe { std::slice::from_raw_parts((src_ptr as *const u8).add(i0 * 2), len * 2) };
                    let dst = unsafe { std::slice::from_raw_parts_mut((dst_ptr as *mut f32).add(i0), len) };
                    if shift == 0.0 {
                        for k in 0..len {
                            let bits = u16::from_le_bytes([src[2 * k], src[2 * k + 1]]);
                            dst[k] = f32::from_bits((bits as u32) << 16);
                        }
                    } else {
                        for k in 0..len {
                            let bits = u16::from_le_bytes([src[2 * k], src[2 * k + 1]]);
                            dst[k] = f32::from_bits((bits as u32) << 16) + shift;
                        }
                    }
                });
                Ok(out)
            }
            StDtype::F16 => {
                par_for(n_chunks, |ci| {
                    let i0 = ci * CHUNK;
                    let len = (n - i0).min(CHUNK);
                    let src = unsafe { std::slice::from_raw_parts((src_ptr as *const u8).add(i0 * 2), len * 2) };
                    let dst = unsafe { std::slice::from_raw_parts_mut((dst_ptr as *mut f32).add(i0), len) };
                    for k in 0..len {
                        dst[k] = f16::from_le_bytes([src[2 * k], src[2 * k + 1]]).to_f32() + shift;
                    }
                });
                Ok(out)
            }
            StDtype::F32 => {
                par_for(n_chunks, |ci| {
                    let i0 = ci * CHUNK;
                    let len = (n - i0).min(CHUNK);
                    let src = unsafe { std::slice::from_raw_parts((src_ptr as *const u8).add(i0 * 4), len * 4) };
                    let dst = unsafe { std::slice::from_raw_parts_mut((dst_ptr as *mut f32).add(i0), len) };
                    for k in 0..len {
                        let o = 4 * k;
                        dst[k] = f32::from_le_bytes([src[o], src[o + 1], src[o + 2], src[o + 3]]) + shift;
                    }
                });
                Ok(out)
            }
            other => bail!("unsupported dtype {other:?} for tensor {name}"),
        }
    }

    /// Read a 2D `[rows, cols]` tensor directly from mmap into a zero-padded `[pr, pc]` `f32` buffer in parallel
    /// (avoids allocating a temporary `Vec<u16>`).
    pub fn read_f32_padded_2d(
        &mut self,
        name: &str,
        rows: usize,
        cols: usize,
        pr: usize,
        pc: usize,
    ) -> Result<Vec<f32>> {
        if pr < rows || pc < cols {
            bail!("read_f32_padded_2d({name}): padded [{pr},{pc}] < [{rows},{cols}]");
        }
        let (dtype, data) = self.lookup_tensor(name, &[rows, cols])?;
        let mut out = vec![0.0f32; pr * pc];
        let src_ptr = data.as_ptr() as usize;
        let dst_ptr = out.as_mut_ptr() as usize;
        match dtype {
            StDtype::BF16 => {
                par_for(rows, |r| {
                    let src = unsafe {
                        std::slice::from_raw_parts((src_ptr as *const u8).add(r * cols * 2), cols * 2)
                    };
                    let dst = unsafe {
                        std::slice::from_raw_parts_mut((dst_ptr as *mut f32).add(r * pc), cols)
                    };
                    for c in 0..cols {
                        let bits = u16::from_le_bytes([src[2 * c], src[2 * c + 1]]);
                        dst[c] = f32::from_bits((bits as u32) << 16);
                    }
                });
                Ok(out)
            }
            StDtype::F16 => {
                par_for(rows, |r| {
                    let src = unsafe {
                        std::slice::from_raw_parts((src_ptr as *const u8).add(r * cols * 2), cols * 2)
                    };
                    let dst = unsafe {
                        std::slice::from_raw_parts_mut((dst_ptr as *mut f32).add(r * pc), cols)
                    };
                    for c in 0..cols {
                        dst[c] = f16::from_le_bytes([src[2 * c], src[2 * c + 1]]).to_f32();
                    }
                });
                Ok(out)
            }
            StDtype::F32 => {
                par_for(rows, |r| {
                    let src = unsafe {
                        std::slice::from_raw_parts((src_ptr as *const u8).add(r * cols * 4), cols * 4)
                    };
                    let dst = unsafe {
                        std::slice::from_raw_parts_mut((dst_ptr as *mut f32).add(r * pc), cols)
                    };
                    for c in 0..cols {
                        let o = 4 * c;
                        dst[c] = f32::from_le_bytes([src[o], src[o + 1], src[o + 2], src[o + 3]]);
                    }
                });
                Ok(out)
            }
            other => bail!("unsupported dtype {other:?} for tensor {name}"),
        }
    }
}

fn mmap_file(path: &Path) -> Result<Mmap> {
    let f = File::open(path).with_context(|| format!("open {}", path.display()))?;
    // Safety: model shards are read-only immutable checkpoint files while loaded.
    unsafe { Mmap::map(&f) }.with_context(|| format!("mmap {}", path.display()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::glimmer::body::GlimmerBody;
    use safetensors::tensor::TensorView;
    use std::collections::BTreeMap;

    #[test]
    fn loads_multi_shard_bf16_index_and_applies_norm_shifts() {
        let cfg = GlimmerConfig::tiny();
        let dir = tempfile::tempdir().unwrap();
        let h = cfg.hidden_size;
        let inter = cfg.intermediate_size;
        let qd = cfg.q_dim();
        let kvd = cfg.kv_dim();
        let v = cfg.vocab_size;

        let bf16_bytes = |n: usize, val: f32| -> Vec<u8> {
            let bits = bf16::from_f32(val).to_bits().to_le_bytes();
            let mut out = Vec::with_capacity(n * 2);
            for _ in 0..n {
                out.extend_from_slice(&bits);
            }
            out
        };

        let mut shard0: Vec<(String, Vec<usize>, Vec<u8>)> = Vec::new();
        let mut shard1: Vec<(String, Vec<usize>, Vec<u8>)> = Vec::new();
        shard0.push(("model.language_model.embed_tokens.weight".into(), vec![v, h], bf16_bytes(v * h, 0.1)));
        shard0.push(("lm_head.weight".into(), vec![v, h], bf16_bytes(v * h, 0.05)));
        shard0.push(("model.language_model.norm.weight".into(), vec![h], bf16_bytes(h, 0.75)));

        for i in 0..cfg.num_hidden_layers {
            let p = format!("model.language_model.layers.{i}");
            let dst = if i < 2 { &mut shard0 } else { &mut shard1 };
            dst.push((format!("{p}.input_layernorm.weight"), vec![h], bf16_bytes(h, 0.25)));
            dst.push((format!("{p}.post_attention_layernorm.weight"), vec![h], bf16_bytes(h, 0.5)));
            dst.push((format!("{p}.pre_feedforward_layernorm.weight"), vec![h], bf16_bytes(h, 0.125)));
            dst.push((format!("{p}.post_feedforward_layernorm.weight"), vec![h], bf16_bytes(h, -0.25)));
            dst.push((format!("{p}.self_attn.q_proj.weight"), vec![qd, h], bf16_bytes(qd * h, 0.02)));
            dst.push((format!("{p}.self_attn.k_proj.weight"), vec![kvd, h], bf16_bytes(kvd * h, 0.02)));
            dst.push((format!("{p}.self_attn.v_proj.weight"), vec![kvd, h], bf16_bytes(kvd * h, 0.02)));
            dst.push((format!("{p}.self_attn.gate_proj.weight"), vec![qd, h], bf16_bytes(qd * h, 0.02)));
            dst.push((format!("{p}.self_attn.o_proj.weight"), vec![h, qd], bf16_bytes(h * qd, 0.02)));
            dst.push((format!("{p}.mlp.gate_proj.weight"), vec![inter, h], bf16_bytes(inter * h, 0.02)));
            dst.push((format!("{p}.mlp.up_proj.weight"), vec![inter, h], bf16_bytes(inter * h, 0.02)));
            dst.push((format!("{p}.mlp.down_proj.weight"), vec![h, inter], bf16_bytes(h * inter, 0.02)));
        }

        let mut weight_map = BTreeMap::new();
        for (fname, items) in [("model-00001-of-00002.safetensors", &shard0), ("model-00002-of-00002.safetensors", &shard1)] {
            let views: Vec<(&str, TensorView<'_>)> = items
                .iter()
                .map(|(n, s, b)| {
                    weight_map.insert(n.clone(), fname.to_string());
                    (n.as_str(), TensorView::new(StDtype::BF16, s.clone(), b).unwrap())
                })
                .collect();
            safetensors::serialize_to_file(views, None, &dir.path().join(fname)).unwrap();
        }
        let idx = serde_json::json!({ "metadata": {}, "weight_map": weight_map });
        std::fs::write(dir.path().join("model.safetensors.index.json"), serde_json::to_string(&idx).unwrap()).unwrap();

        let body = GlimmerBody::load_from_dir(dir.path(), cfg).unwrap();
        assert_eq!(body.output_norm[0], 0.75, "final norm must stay unshifted");
        assert_eq!(body.layers[0].input_norm[0], 1.25, "block norm must add +1.0");
        assert_eq!(body.layers[3].post_ffn_norm[0], 0.75, "post_ffn_norm (-0.25 + 1.0) = 0.75");
        let logits = body.forward_logits(&[1, 2, 3], None).unwrap();
        assert_eq!(logits.len(), 3 * v);
        assert!(logits.iter().all(|x| x.is_finite()));
    }
}
