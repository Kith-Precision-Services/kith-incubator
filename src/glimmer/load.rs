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

use crate::glimmer::config::GlimmerConfig;

#[derive(Deserialize)]
struct SafetensorsIndex {
    weight_map: HashMap<String, String>,
}

/// Memory-mapped multi-shard (or single-file) safetensors reader.
pub struct ShardedSafetensors {
    root: PathBuf,
    weight_map: HashMap<String, String>,
    shards: HashMap<String, Mmap>,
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
            let st = SafeTensors::deserialize(&mmap)
                .with_context(|| format!("parse {}", single.display()))?;
            let mut wm = HashMap::new();
            for name in st.names() {
                wm.insert(name.to_string(), "model.safetensors".to_string());
            }
            (wm, Some(("model.safetensors".to_string(), mmap)))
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

    fn ensure_shard(&mut self, shard_file: &str) -> Result<&Mmap> {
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
            self.shards.insert(shard_file.to_string(), mmap);
        }
        Ok(&self.shards[shard_file])
    }

    /// Read a tensor verbatim as compact BF16 words (`u16`), checking exact shape.
    pub fn read_bf16(&mut self, name: &str, expected_shape: &[usize]) -> Result<Vec<u16>> {
        let shard = self
            .weight_map
            .get(name)
            .cloned()
            .with_context(|| format!("missing tensor {name}"))?;
        let mmap = self.ensure_shard(&shard)?;
        let st = SafeTensors::deserialize(mmap).with_context(|| format!("deserialize {shard}"))?;
        let view = st.tensor(name).with_context(|| format!("tensor {name} in {shard}"))?;
        if view.shape() != expected_shape {
            bail!(
                "tensor {name} shape mismatch: got {:?}, expected {:?}",
                view.shape(),
                expected_shape
            );
        }
        let data = view.data();
        match view.dtype() {
            StDtype::BF16 => Ok(data
                .chunks_exact(2)
                .map(|c| u16::from_le_bytes([c[0], c[1]]))
                .collect()),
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

    /// Read a tensor as `f32`, adding `GlimmerConfig::norm_shift(name)` for shifted block norms.
    pub fn read_f32_with_shift(
        &mut self,
        name: &str,
        expected_shape: &[usize],
        apply_norm_shift: bool,
    ) -> Result<Vec<f32>> {
        let shard = self
            .weight_map
            .get(name)
            .cloned()
            .with_context(|| format!("missing tensor {name}"))?;
        let mmap = self.ensure_shard(&shard)?;
        let st = SafeTensors::deserialize(mmap).with_context(|| format!("deserialize {shard}"))?;
        let view = st.tensor(name).with_context(|| format!("tensor {name} in {shard}"))?;
        if view.shape() != expected_shape {
            bail!(
                "tensor {name} shape mismatch: got {:?}, expected {:?}",
                view.shape(),
                expected_shape
            );
        }
        let shift = if apply_norm_shift {
            GlimmerConfig::norm_shift(name) as f32
        } else {
            0.0
        };
        let data = view.data();
        match view.dtype() {
            StDtype::BF16 => Ok(data
                .chunks_exact(2)
                .map(|c| bf16::from_bits(u16::from_le_bytes([c[0], c[1]])).to_f32() + shift)
                .collect()),
            StDtype::F16 => Ok(data
                .chunks_exact(2)
                .map(|c| f16::from_le_bytes([c[0], c[1]]).to_f32() + shift)
                .collect()),
            StDtype::F32 => Ok(data
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]) + shift)
                .collect()),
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
