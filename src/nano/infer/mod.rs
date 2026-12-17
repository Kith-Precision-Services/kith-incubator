// SPDX-License-Identifier: Apache-2.0
//! Zero-PyTorch pure-Rust Nano v2 inference engine over `core::Device` (CPU, Apple Metal, Vulkan).
//!
//! Composes:
//! - `bundle`: zero-pickle `memmap2` + `safetensors` + HuggingFace `tokenizers` bundle loader
//! - `trunk`: no-grad 16-layer Nano decoder trunk with RoPE, optional LoRA banks, `maxsim4`, and LRU encode cache
//! - `deberta`: clean-room DeBERTa-v2/v3 sequence-classification encoder (`ns_enc`) + `UrgencyNSHead` + `ReadHead`
//! - `heads`: all 7 Nano v2 decision heads (`choice`, `which_tool`, `route`, `noul`, `score`, `urgency`, `read_heads`)

pub mod bundle;
pub mod deberta;
pub mod engine;
pub mod heads;
pub mod serve;
pub mod substrates;
pub mod trunk;

use anyhow::Result;

use crate::core::{DType, Device, Life, Op, Tensor};

extern "C" {
    fn erf(x: f64) -> f64;
}

/// Zero-grad inference execution context wrapping any `core::Device` (`CpuDevice`, `MtlDevice`, `VkDevice`).
///
/// Persistent model weights live in `Life::Persistent`; each forward pass opens an RAII `InferScope`
/// whose temporary buffers (`Life::Step`) are freed automatically when the scope drops.
pub struct InferCtx<D: Device> {
    pub dev: D,
    next_tag: u64,
}

impl<D: Device> InferCtx<D> {
    pub fn new(dev: D) -> Self {
        Self { dev, next_tag: 0 }
    }

    /// Allocate and upload a persistent F32 weight tensor onto `self.dev`.
    pub fn upload_persist(&mut self, name: &str, shape: &[usize], data: &[f32]) -> Result<Tensor> {
        let t = self.dev.alloc(name, shape, DType::F32, Life::Persistent)?;
        if let Err(e) = self.dev.upload_f32(&t, data) {
            let _ = self.dev.free(t.id);
            return Err(e.into());
        }
        Ok(t)
    }

    /// Allocate and upload a persistent 2D inference weight matrix as IEEE binary16 (`DType::F16`),
    /// halving GPU VRAM and memory bandwidth while keeping activations & accumulation in F32.
    /// Transparently falls back to `DType::F32` if `shape` is not 2D, `K` (`shape[1]`) is odd,
    /// or any weight is non-finite or exceeds F16 safe dynamic range (`|v| > 60_000.0`).
    pub fn upload_persist_f16_from_f32(&mut self, name: &str, shape: &[usize], data: &[f32]) -> Result<Tensor> {
        let can_f16 = shape.len() == 2
            && shape[1] % 2 == 0
            && data.iter().all(|v| v.is_finite() && v.abs() <= 60_000.0);
        if !can_f16 {
            return self.upload_persist(name, shape, data);
        }
        let mut raw = vec![0u8; data.len() * 2];
        let n_threads = if data.len() >= 262_144 {
            std::thread::available_parallelism()
                .map(|p| p.get())
                .unwrap_or(1)
                .clamp(1, 16)
        } else {
            1
        };
        if n_threads <= 1 {
            for (dst, &v) in raw.chunks_exact_mut(2).zip(data) {
                dst.copy_from_slice(&half::f16::from_f32(v).to_le_bytes());
            }
        } else {
            let chunk_elems = data.len().div_ceil(n_threads);
            std::thread::scope(|s| {
                for (src_c, dst_c) in data.chunks(chunk_elems).zip(raw.chunks_mut(chunk_elems * 2)) {
                    s.spawn(move || {
                        for (dst, &v) in dst_c.chunks_exact_mut(2).zip(src_c) {
                            dst.copy_from_slice(&half::f16::from_f32(v).to_le_bytes());
                        }
                    });
                }
            });
        }
        let t = self.dev.alloc(name, shape, DType::F16, Life::Persistent)?;
        if let Err(e) = self.dev.upload_bytes(&t, &raw) {
            let _ = self.dev.free(t.id);
            return Err(e.into());
        }
        Ok(t)
    }

    /// Open a scoped temporary allocation region for a single forward pass.
    pub fn scope(&mut self) -> InferScope<'_, D> {
        InferScope { ctx: self, temps: Vec::new() }
    }
}

/// RAII temporary buffer scope for a single no-grad forward pass.
pub struct InferScope<'a, D: Device> {
    ctx: &'a mut InferCtx<D>,
    temps: Vec<Tensor>,
}

impl<D: Device> InferScope<'_, D> {
    fn next_name(&mut self) -> String {
        let id = self.ctx.next_tag;
        self.ctx.next_tag = self.ctx.next_tag.wrapping_add(1);
        format!("infer.tmp.{id}")
    }

    /// Record the current temporary buffer count so subsequent allocations can be released early via [`Self::truncate`].
    pub fn checkpoint(&self) -> usize {
        self.temps.len()
    }

    /// Release all temporary buffers allocated after `mark` (LIFO), keeping earlier buffers (e.g. cached KV) alive.
    pub fn truncate(&mut self, mark: usize) {
        while self.temps.len() > mark {
            if let Some(t) = self.temps.pop() {
                let _ = self.ctx.dev.free(t.id);
            }
        }
    }

    /// Release all temporary buffers allocated after `mark` except those whose `BufId` is in `keep`,
    /// preserving `keep` tensors in `self.temps` so they are still freed when the scope exits.
    /// Propagates any device free/flush error after finishing cleanup so zero buffers leak.
    pub fn truncate_except(&mut self, mark: usize, keep: &[crate::core::BufId]) -> Result<()> {
        if self.temps.len() <= mark {
            return Ok(());
        }
        let mut retained = Vec::with_capacity(keep.len());
        let mut first_err: Option<anyhow::Error> = None;
        while self.temps.len() > mark {
            if let Some(t) = self.temps.pop() {
                if keep.contains(&t.id) {
                    retained.push(t);
                } else if let Err(e) = self.ctx.dev.free(t.id) {
                    if first_err.is_none() {
                        first_err = Some(e.into());
                    }
                }
            }
        }
        for t in retained.into_iter().rev() {
            self.temps.push(t);
        }
        if let Some(e) = first_err {
            return Err(e);
        }
        Ok(())
    }

    /// Flush any lazily batched device work so freed layer scratch buffers are reclaimed immediately.
    pub fn flush(&mut self) -> Result<()> {
        self.ctx.dev.flush().map_err(Into::into)
    }

    pub fn input(&mut self, shape: &[usize], data: &[f32]) -> Result<Tensor> {
        let name = self.next_name();
        let t = self.ctx.dev.alloc(&name, shape, DType::F32, Life::Step)?;
        self.temps.push(t.clone());
        self.ctx.dev.upload_f32(&t, data)?;
        Ok(t)
    }

    pub fn op(&mut self, op: Op, ins: &[&Tensor]) -> Result<Tensor> {
        let in_shapes: Vec<&[usize]> = ins.iter().map(|t| t.shape.as_ref()).collect();
        let out_shape = op.out_shape(&in_shapes)?;
        let name = self.next_name();
        let out = self.ctx.dev.alloc(&name, &out_shape, DType::F32, Life::Step)?;
        self.temps.push(out.clone());
        self.ctx.dev.forward(&op, ins, &out)?;
        Ok(out)
    }

    pub fn linear(&mut self, x: &Tensor, w: &Tensor, b: Option<&Tensor>) -> Result<Tensor> {
        let y = self.op(Op::Matmul { ta: false, tb: true }, &[x, w])?;
        match b {
            Some(bias) => self.op(Op::Add, &[&y, bias]),
            None => Ok(y),
        }
    }

    pub fn rms_norm(&mut self, x: &Tensor, w: &Tensor, eps: f64) -> Result<Tensor> {
        let y = self.op(Op::RmsNorm { eps }, &[x])?;
        self.op(Op::Mul, &[&y, w])
    }

    pub fn layer_norm(&mut self, x: &Tensor, w: &Tensor, b: &Tensor, eps: f64) -> Result<Tensor> {
        let y = self.op(Op::LayerNorm { eps }, &[x])?;
        let y = self.op(Op::Mul, &[&y, w])?;
        self.op(Op::Add, &[&y, b])
    }

    pub fn download_f32(&self, t: &Tensor) -> Result<Vec<f32>> {
        let v = self.ctx.dev.download(t)?;
        Ok(v.into_iter().map(|x| x as f32).collect())
    }
}

impl<D: Device> Drop for InferScope<'_, D> {
    fn drop(&mut self) {
        for t in self.temps.drain(..).rev() {
            let _ = self.ctx.dev.free(t.id);
        }
    }
}

// ---------------------------------------------------------------------------
// Shared pure-f32 host primitives (defined once, composed by deberta + heads)
// ---------------------------------------------------------------------------

/// Exact Gaussian Error Linear Unit (`0.5 * x * (1 + erf(x / sqrt(2)))`), matching PyTorch `F.gelu`.
#[inline]
pub fn gelu_exact(x: f32) -> f32 {
    let xd = x as f64;
    let e = unsafe { erf(xd * std::f64::consts::FRAC_1_SQRT_2) };
    (0.5 * xd * (1.0 + e)) as f32
}

#[inline]
pub fn sigmoid_f32(x: f32) -> f32 {
    let xd = (x as f64).clamp(-60.0, 60.0);
    (1.0 / (1.0 + (-xd).exp())) as f32
}

pub fn softmax_f32(logits: &[f32]) -> Vec<f32> {
    if logits.is_empty() {
        return Vec::new();
    }
    let mx = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
    let exps: Vec<f64> = logits.iter().map(|&v| ((v as f64) - mx).exp()).collect();
    let sum: f64 = exps.iter().sum::<f64>().max(1e-30);
    exps.into_iter().map(|e| (e / sum) as f32).collect()
}

pub fn l2_normalize_f32(x: &[f32]) -> Vec<f32> {
    let norm = x.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>().sqrt().max(1e-12);
    x.iter().map(|&v| ((v as f64) / norm) as f32).collect()
}

pub fn zscore_clamp_f32(x: &[f32], mu: &[f32], sd: &[f32], sd_floor: f32) -> Vec<f32> {
    x.iter()
        .zip(mu)
        .zip(sd)
        .map(|((&v, &m), &s)| (v - m) / s.max(sd_floor))
        .collect()
}

/// Row-wise affine LayerNorm (`w * (x - mean) / sqrt(var + eps) + b`) in f64 accumulation.
pub fn layer_norm_rows_f32(
    x: &[f32],
    rows: usize,
    cols: usize,
    w: &[f32],
    b: &[f32],
    eps: f64,
) -> Vec<f32> {
    let mut out = vec![0.0f32; rows * cols];
    let inv_n = 1.0 / (cols.max(1) as f64);
    for r in 0..rows {
        let src = &x[r * cols..(r + 1) * cols];
        let dst = &mut out[r * cols..(r + 1) * cols];
        let mean: f64 = src.iter().map(|&v| v as f64).sum::<f64>() * inv_n;
        let var: f64 = src.iter().map(|&v| { let d = v as f64 - mean; d * d }).sum::<f64>() * inv_n;
        let inv_sd = 1.0 / (var + eps).sqrt();
        for c in 0..cols {
            dst[c] = (((src[c] as f64 - mean) * inv_sd) * (w[c] as f64) + (b[c] as f64)) as f32;
        }
    }
    out
}

/// Single-vector linear layer `y = x @ W^T + b`, `W` stored `[out_dim, in_dim]`.
pub fn linear_f32(x: &[f32], w: &[f32], b: Option<&[f32]>, out_dim: usize, in_dim: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; out_dim];
    for o in 0..out_dim {
        let row = &w[o * in_dim..(o + 1) * in_dim];
        let mut acc = 0.0f64;
        for i in 0..in_dim {
            acc += (x[i] as f64) * (row[i] as f64);
        }
        if let Some(bias) = b {
            acc += bias[o] as f64;
        }
        out[o] = acc as f32;
    }
    out
}

/// `Linear(in->hid) -> GELU -> Linear(hid->out)`.
#[allow(clippy::too_many_arguments)]
pub fn mlp_plain_f32(
    x: &[f32],
    w1: &[f32],
    b1: &[f32],
    w2: &[f32],
    b2: &[f32],
    in_dim: usize,
    hid_dim: usize,
    out_dim: usize,
) -> Vec<f32> {
    let mut h = linear_f32(x, w1, Some(b1), hid_dim, in_dim);
    for v in &mut h {
        *v = gelu_exact(*v);
    }
    linear_f32(&h, w2, Some(b2), out_dim, hid_dim)
}

/// `LayerNorm -> Linear(in->hid) -> GELU -> Linear(hid->out)`.
#[allow(clippy::too_many_arguments)]
pub fn mlp_ln_f32(
    x: &[f32],
    ln_w: &[f32],
    ln_b: &[f32],
    w1: &[f32],
    b1: &[f32],
    w2: &[f32],
    b2: &[f32],
    in_dim: usize,
    hid_dim: usize,
    out_dim: usize,
    eps: f64,
) -> Vec<f32> {
    let normed = layer_norm_rows_f32(x, 1, in_dim, ln_w, ln_b, eps);
    mlp_plain_f32(&normed, w1, b1, w2, b2, in_dim, hid_dim, out_dim)
}

#[cfg(test)]
mod tests {
    use super::bundle::{
        resolve_rel_path, BundleConfig, DefaultTemps, MmapArchive, NanoBundle, ProfilesConfig,
        ReadHeadMeta, RhMeta, TokenizersConfig, TrunkConfig, UnsMeta, WeightsConfig,
    };
    use super::deberta::{build_relative_position, DebertaConfig, DebertaEncoder, PosAttType, ReadHead, UrgencyNsHead};
    use super::heads::NanoHeads;
    use super::trunk::{maxsim4_from_rows, AdapterMode, EncodeCache, PooledEncode, TrunkInfer};
    use super::*;
    use crate::cpu::CpuDevice;
    use half::{bf16, f16};
    use safetensors::tensor::{Dtype as StDtype, TensorView};
    use std::collections::BTreeMap;
    use std::path::Path;

    fn f32_bytes(v: &[f32]) -> Vec<u8> {
        v.iter().flat_map(|x| x.to_le_bytes()).collect()
    }

    fn bf16_bytes(v: &[f32]) -> Vec<u8> {
        v.iter().flat_map(|&x| bf16::from_f32(x).to_le_bytes()).collect()
    }

    fn f16_bytes(v: &[f32]) -> Vec<u8> {
        v.iter().flat_map(|&x| f16::from_f32(x).to_le_bytes()).collect()
    }

    fn write_st(path: &Path, items: Vec<(String, StDtype, Vec<usize>, Vec<u8>)>) {
        let views: Vec<(String, TensorView<'_>)> = items
            .iter()
            .map(|(k, dt, sh, b)| (k.clone(), TensorView::new(*dt, sh.clone(), b).unwrap()))
            .collect();
        let bytes = safetensors::serialize(views, None).unwrap();
        std::fs::write(path, bytes).unwrap();
    }

    fn write_wordlevel_tokenizer(dir: &Path, vocab: &[&str]) {
        std::fs::create_dir_all(dir).unwrap();
        let mut vmap = serde_json::Map::new();
        for (i, s) in vocab.iter().enumerate() {
            vmap.insert((*s).to_string(), serde_json::json!(i));
        }
        let doc = serde_json::json!({
            "version": "1.0",
            "truncation": null,
            "padding": null,
            "added_tokens": [],
            "normalizer": null,
            "pre_tokenizer": { "type": "Whitespace" },
            "post_processor": null,
            "decoder": null,
            "model": {
                "type": "WordLevel",
                "vocab": vmap,
                "unk_token": "[UNK]"
            }
        });
        std::fs::write(dir.join("tokenizer.json"), serde_json::to_string_pretty(&doc).unwrap()).unwrap();
    }

    fn det_vec(n: usize, seed: u32, scale: f32) -> Vec<f32> {
        (0..n)
            .map(|i| {
                let x = ((i as u32).wrapping_mul(2654435761) ^ seed.wrapping_mul(2246822519)) as f32
                    / (u32::MAX as f32);
                (x * 2.0 - 1.0) * scale
            })
            .collect()
    }

    #[test]
    fn test_bundle_validation_and_mmap_gather() {
        let td = tempfile::tempdir().unwrap();
        let st_path = td.path().join("t.safetensors");
        write_st(
            &st_path,
            vec![
                ("emb_bf16".into(), StDtype::BF16, vec![4, 3], bf16_bytes(&[1.0, 2.0, 3.0, -1.0, 0.5, 4.0, 0.0, 1.0, 0.0, 2.0, -2.0, 1.5])),
                ("idf_f16".into(), StDtype::F16, vec![4], f16_bytes(&[0.5, 1.0, 1.5, 2.0])),
                ("flag_on".into(), StDtype::BF16, vec![1], bf16_bytes(&[1.0])),
            ],
        );
        let arch = MmapArchive::open(&st_path).unwrap();
        let (cols, rows) = arch.gather_rows_f32("emb_bf16", &[3, 1]).unwrap();
        assert_eq!(cols, 3);
        assert!((rows[0] - 2.0).abs() < 1e-2 && (rows[4] - 0.5).abs() < 1e-2);
        let idfs = arch.gather_1d_f32("idf_f16", &[2, 0]).unwrap();
        assert!((idfs[0] - 1.5).abs() < 1e-3 && (idfs[1] - 0.5).abs() < 1e-3);
        assert!(arch.read_flag("flag_on").unwrap());
        assert!(!arch.read_flag("missing_flag").unwrap());
        assert!(arch.gather_rows_f32("emb_bf16", &[4]).is_err());
        assert!(arch.read_f32("emb_bf16", Some(&[4, 4])).is_err());
        // Path traversal refusal
        assert!(resolve_rel_path(td.path(), "../escape", "test").is_err());
        assert!(resolve_rel_path(td.path(), "/abs/path", "test").is_err());
    }

    #[test]
    fn test_maxsim4_exact_and_edge_cases() {
        // Orthogonal unit vectors e0=[1,0], e1=[0,1]; A=[e0, e1], B=[e0, (e0+e1)/sqrt2]
        let emb_a = [1.0f32, 0.0, 0.0, 1.0];
        let emb_b = [1.0f32, 0.0, 1.0, 1.0];
        let s2 = std::f32::consts::FRAC_1_SQRT_2;
        // fwd: max(a0.b)=1.0, max(a1.b)=s2; bwd: max(b0.a)=1.0, max(b1.a)=s2
        let res = maxsim4_from_rows(&emb_a, 2, &emb_b, 2, 2, &[3.0, 1.0], &[1.0, 3.0]);
        let want_wf = (3.0 * 1.0 + 1.0 * s2) / 4.0;
        let want_wb = (1.0 * 1.0 + 3.0 * s2) / 4.0;
        let want_mf = 0.5 * (1.0 + s2);
        assert!((res[0] - want_wf).abs() < 1e-5);
        assert!((res[1] - want_wb).abs() < 1e-5);
        assert!((res[2] - want_mf).abs() < 1e-5);
        assert!((res[3] - want_mf).abs() < 1e-5);
        // Zero IDF weights -> wf=wb=0, unweighted means preserved
        let z = maxsim4_from_rows(&emb_a, 2, &emb_b, 2, 2, &[0.0, 0.0], &[0.0, 0.0]);
        assert_eq!(z[0], 0.0);
        assert_eq!(z[1], 0.0);
        assert!((z[2] - want_mf).abs() < 1e-5);
        // Empty input
        assert_eq!(maxsim4_from_rows(&[], 0, &emb_b, 2, 2, &[], &[1.0, 1.0]), [0.0; 4]);
    }

    #[test]
    fn test_encode_cache_lru_eviction() {
        let mut c = EncodeCache::new(2);
        let mk = |id: u32| PooledEncode { ids: vec![id], mean: vec![id as f32], last: vec![id as f32] };
        c.insert(AdapterMode::None, "a", mk(1));
        c.insert(AdapterMode::None, "b", mk(2));
        // Touch "a" so "b" becomes LRU
        assert_eq!(c.get(AdapterMode::None, "a").unwrap().ids, vec![1]);
        c.insert(AdapterMode::None, "c", mk(3));
        assert_eq!(c.len(), 2);
        assert!(c.get(AdapterMode::None, "b").is_none());
        assert!(c.get(AdapterMode::None, "a").is_some());
        assert!(c.get(AdapterMode::None, "c").is_some());
    }

    #[test]
    fn test_deberta_log_bucket_and_synthetic_forward() {
        // Check exact DeBERTa-v2 relative position bucketing properties:
        // anti-symmetric, linear for |rel| <= mid, log-compressed beyond mid.
        let rpos = build_relative_position(6, 4, 16); // mid=2
        assert_eq!(rpos[0 * 6 + 0], 0);
        assert_eq!(rpos[2 * 6 + 0], 2);
        assert_eq!(rpos[0 * 6 + 2], -2);
        assert_eq!(rpos[5 * 6 + 0], -rpos[0 * 6 + 5]);
        assert!(rpos[5 * 6 + 0] > 2);

        // Build a synthetic 2-layer DeBERTa-v2 archive (h=8, heads=2, ffn=16, bucket_size=4 -> rel_rows=8)
        let td = tempfile::tempdir().unwrap();
        let st_path = td.path().join("ns_enc.safetensors");
        let (v, h, f, rel_rows) = (16usize, 8usize, 16usize, 8usize);
        let mut tensors = vec![
            ("ns_enc.deberta.embeddings.word_embeddings.weight".into(), StDtype::F32, vec![v, h], f32_bytes(&det_vec(v * h, 1, 0.5))),
            ("ns_enc.deberta.embeddings.LayerNorm.weight".into(), StDtype::F32, vec![h], f32_bytes(&vec![1.0; h])),
            ("ns_enc.deberta.embeddings.LayerNorm.bias".into(), StDtype::F32, vec![h], f32_bytes(&vec![0.0; h])),
            ("ns_enc.deberta.encoder.rel_embeddings.weight".into(), StDtype::F32, vec![rel_rows, h], f32_bytes(&det_vec(rel_rows * h, 2, 0.3))),
            ("ns_enc.deberta.encoder.LayerNorm.weight".into(), StDtype::F32, vec![h], f32_bytes(&vec![1.0; h])),
            ("ns_enc.deberta.encoder.LayerNorm.bias".into(), StDtype::F32, vec![h], f32_bytes(&vec![0.0; h])),
            ("ns_enc.pooler.dense.weight".into(), StDtype::F32, vec![h, h], f32_bytes(&det_vec(h * h, 3, 0.2))),
            ("ns_enc.pooler.dense.bias".into(), StDtype::F32, vec![h], f32_bytes(&det_vec(h, 4, 0.05))),
            ("ns_enc.classifier.weight".into(), StDtype::F32, vec![1, h], f32_bytes(&det_vec(h, 5, 0.3))),
            ("ns_enc.classifier.bias".into(), StDtype::F32, vec![1], f32_bytes(&[0.12])),
        ];
        for i in 0..2 {
            let lp = format!("ns_enc.deberta.encoder.layer.{i}");
            let s = 10 + i as u32 * 20;
            for (nm, od, id, k) in [
                ("attention.self.query_proj", h, h, 0),
                ("attention.self.key_proj", h, h, 1),
                ("attention.self.value_proj", h, h, 2),
                ("attention.output.dense", h, h, 3),
                ("intermediate.dense", f, h, 4),
                ("output.dense", h, f, 5),
            ] {
                tensors.push((format!("{lp}.{nm}.weight"), StDtype::F32, vec![od, id], f32_bytes(&det_vec(od * id, s + k, 0.2))));
                tensors.push((format!("{lp}.{nm}.bias"), StDtype::F32, vec![od], f32_bytes(&det_vec(od, s + k + 10, 0.02))));
            }
            for nm in ["attention.output.LayerNorm", "output.LayerNorm"] {
                tensors.push((format!("{lp}.{nm}.weight"), StDtype::F32, vec![h], f32_bytes(&vec![1.0; h])));
                tensors.push((format!("{lp}.{nm}.bias"), StDtype::F32, vec![h], f32_bytes(&vec![0.0; h])));
            }
        }
        // Add UrgencyNsHead + ReadHead tensors
        let (k_reads, nf, proj, uhid) = (4usize, 8usize, 4usize, 6usize);
        tensors.extend([
            ("uns_head.use_pool".into(), StDtype::F32, vec![1], f32_bytes(&[1.0])),
            ("uns_head.mu".into(), StDtype::F32, vec![h], f32_bytes(&vec![0.0; h])),
            ("uns_head.sd".into(), StDtype::F32, vec![h], f32_bytes(&vec![1.0; h])),
            ("uns_head.proj.weight".into(), StDtype::F32, vec![proj, h], f32_bytes(&det_vec(proj * h, 70, 0.2))),
            ("uns_head.proj.bias".into(), StDtype::F32, vec![proj], f32_bytes(&vec![0.0; proj])),
            ("uns_head.mlp.0.weight".into(), StDtype::F32, vec![uhid, proj + k_reads + nf], f32_bytes(&det_vec(uhid * (proj + k_reads + nf), 71, 0.2))),
            ("uns_head.mlp.0.bias".into(), StDtype::F32, vec![uhid], f32_bytes(&vec![0.0; uhid])),
            ("uns_head.mlp.2.weight".into(), StDtype::F32, vec![5, uhid], f32_bytes(&det_vec(5 * uhid, 72, 0.2))),
            ("uns_head.mlp.2.bias".into(), StDtype::F32, vec![5], f32_bytes(&vec![0.0; 5])),
            ("rh_bar_test_head.mu".into(), StDtype::F32, vec![h], f32_bytes(&vec![0.0; h])),
            ("rh_bar_test_head.sd".into(), StDtype::F32, vec![h], f32_bytes(&vec![1.0; h])),
            ("rh_bar_test_head.fc1.weight".into(), StDtype::F32, vec![4, h], f32_bytes(&det_vec(4 * h, 80, 0.2))),
            ("rh_bar_test_head.fc1.bias".into(), StDtype::F32, vec![4], f32_bytes(&vec![0.0; 4])),
            ("rh_bar_test_head.fc2.weight".into(), StDtype::F32, vec![1, 4], f32_bytes(&det_vec(4, 81, 0.2))),
            ("rh_bar_test_head.fc2.bias".into(), StDtype::F32, vec![1], f32_bytes(&[0.05])),
        ]);
        write_st(&st_path, tensors);

        let cfg = DebertaConfig {
            hidden_size: h,
            num_hidden_layers: 2,
            num_attention_heads: 2,
            intermediate_size: f,
            vocab_size: v,
            layer_norm_eps: 1e-7,
            max_position_embeddings: 16,
            max_relative_positions: -1,
            position_buckets: 4,
            relative_attention: true,
            share_att_key: true,
            norm_rel_ebd: "layer_norm".into(),
            pos_att_type: PosAttType::Str("p2c|c2p".into()),
            num_labels: 1,
        };
        let arch = MmapArchive::open(&st_path).unwrap();
        let mut ctx = InferCtx::new(CpuDevice::<f32>::new());
        let enc = DebertaEncoder::load_from_archive(&mut ctx, &arch, "ns_enc.", cfg, 32, "{ask}".into()).unwrap();
        let out = enc.forward_ids(&mut ctx, &arch, "ns_enc.", &[1, 3, 5, 2]).unwrap();
        assert!(out.logit.is_finite());
        assert_eq!(out.mean_pool.len(), h);
        // Verify temp arena returned to 0 temp bytes after forward!
        assert_eq!(ctx.dev.arena().step_live_bytes(), 0);

        let uns = UrgencyNsHead::load(
            &arch,
            &UnsMeta { asks: vec!["a".into(); 4], d: h, nf, proj, hidden: uhid, temp: Some(0.3), pool: true },
        )
        .unwrap();
        let u_logits = uns.forward_logits(&out.mean_pool, &[1.0, -2.0, 0.5, 0.0], &[0.0; 8]).unwrap();
        assert!(u_logits.iter().all(|v| v.is_finite()));

        let rh = ReadHead::load(&arch, "bar_test", &ReadHeadMeta { d: h, hidden: 4, ask: None }).unwrap();
        assert!(rh.delta(&out.mean_pool).unwrap().is_finite());
    }

    #[test]
    fn test_all_seven_heads_and_trunk_synthetic_bundle() {
        let td = tempfile::tempdir().unwrap();
        let (v, h, nl, nh, hd, ffn) = (16usize, 8usize, 2usize, 2usize, 4usize, 16usize);
        write_wordlevel_tokenizer(&td.path().join("tokenizers/trunk"), &["[UNK]", "hello", "world", "yes", "no", "row"]);

        let mut ts: Vec<(String, StDtype, Vec<usize>, Vec<u8>)> = vec![
            ("embed.weight".into(), StDtype::BF16, vec![v, h], bf16_bytes(&det_vec(v * h, 1, 0.5))),
            ("final_norm.weight".into(), StDtype::BF16, vec![h], bf16_bytes(&vec![1.0; h])),
            ("choice_head.weight".into(), StDtype::BF16, vec![1, h], bf16_bytes(&det_vec(h, 2, 0.3))),
            ("choice_pair_mu".into(), StDtype::F32, vec![h], f32_bytes(&vec![0.0; h])),
            ("choice_pair_sd".into(), StDtype::F32, vec![h], f32_bytes(&vec![1.0; h])),
            ("choice_pair_pool".into(), StDtype::F32, vec![1], f32_bytes(&[1.0])),
            ("choice_pair_temp".into(), StDtype::F32, vec![1], f32_bytes(&[0.5])),
            ("route_attr_on".into(), StDtype::BF16, vec![1], bf16_bytes(&[1.0])),
            ("route_pair_on".into(), StDtype::BF16, vec![1], bf16_bytes(&[1.0])),
            ("route_pair_temp".into(), StDtype::F32, vec![1], f32_bytes(&[0.4])),
            ("which_tool.weight".into(), StDtype::F32, vec![1, h], f32_bytes(&det_vec(h, 3, 0.2))),
            ("which_tool.bias".into(), StDtype::F32, vec![1], f32_bytes(&[0.1])),
            ("which_tool_mu".into(), StDtype::F32, vec![h], f32_bytes(&vec![0.0; h])),
            ("which_tool_sd".into(), StDtype::F32, vec![h], f32_bytes(&vec![1.0; h])),
            ("which_tool_temp".into(), StDtype::F32, vec![1], f32_bytes(&[0.8])),
            ("which_tool_on".into(), StDtype::F32, vec![1], f32_bytes(&[1.0])),
        ];
        for i in 0..nl {
            let s = 10 + i as u32 * 10;
            for (nm, sh, k) in [
                ("attn_norm", vec![h], 0),
                ("qkv", vec![3 * h, h], 1),
                ("o", vec![h, h], 2),
                ("mlp_norm", vec![h], 3),
                ("gate", vec![ffn, h], 4),
                ("up", vec![ffn, h], 5),
                ("down", vec![h, ffn], 6),
            ] {
                let n: usize = sh.iter().product();
                let dat = if nm.ends_with("norm") { vec![1.0; n] } else { det_vec(n, s + k, 0.2) };
                ts.push((format!("blocks.{i}.{nm}.weight"), StDtype::BF16, sh, bf16_bytes(&dat)));
            }
        }
        let push_mlp_ln = |ts: &mut Vec<(String, StDtype, Vec<usize>, Vec<u8>)>, pfx: &str, id: usize, hd: usize, od: usize, seed: u32| {
            ts.push((format!("{pfx}.0.weight"), StDtype::F32, vec![id], f32_bytes(&vec![1.0; id])));
            ts.push((format!("{pfx}.0.bias"), StDtype::F32, vec![id], f32_bytes(&vec![0.0; id])));
            ts.push((format!("{pfx}.1.weight"), StDtype::F32, vec![hd, id], f32_bytes(&det_vec(hd * id, seed, 0.15))));
            ts.push((format!("{pfx}.1.bias"), StDtype::F32, vec![hd], f32_bytes(&vec![0.0; hd])));
            ts.push((format!("{pfx}.3.weight"), StDtype::F32, vec![od, hd], f32_bytes(&det_vec(od * hd, seed + 1, 0.15))));
            ts.push((format!("{pfx}.3.bias"), StDtype::F32, vec![od], f32_bytes(&vec![0.0; od])));
        };
        push_mlp_ln(&mut ts, "choice_pair", 3 * h, h, 1, 100);
        push_mlp_ln(&mut ts, "route_attr", h, h, 20, 110);
        push_mlp_ln(&mut ts, "route_pair", 3 * h, h, 1, 120);
        push_mlp_ln(&mut ts, "noul_pairm", 3 * h, 256, 1, 130);
        push_mlp_ln(&mut ts, "noul_pairm_x.j", 8 + 3 * 64 + 1, 128, 1, 140);
        push_mlp_ln(&mut ts, "noul_pairm_x.neg", 2 * h, 64, 1, 150);
        push_mlp_ln(&mut ts, "noul_well", 5 * h + 8, 256, 1, 160);
        push_mlp_ln(&mut ts, "score_pairm.ctx", 5 * h, 256, 128, 170);
        push_mlp_ln(&mut ts, "score_pairm.rung", 3 * h, 256, 128, 180);
        ts.extend([
            ("noul_pairm_mu".into(), StDtype::F32, vec![h], f32_bytes(&vec![0.0; h])),
            ("noul_pairm_sd".into(), StDtype::F32, vec![h], f32_bytes(&vec![1.0; h])),
            ("noul_pairm_mmu".into(), StDtype::F32, vec![8], f32_bytes(&vec![0.0; 8])),
            ("noul_pairm_msd".into(), StDtype::F32, vec![8], f32_bytes(&vec![1.0; 8])),
            ("noul_pairm_idf".into(), StDtype::F32, vec![v], f32_bytes(&vec![1.0; v])),
            ("noul_pairm_v2".into(), StDtype::F32, vec![1], f32_bytes(&[1.0])),
            ("noul_pairm_gate".into(), StDtype::F32, vec![1], f32_bytes(&[1.0])),
            ("noul_pairm_roomgate".into(), StDtype::F32, vec![1], f32_bytes(&[1.0])),
            ("noul_well_on".into(), StDtype::F32, vec![1], f32_bytes(&[1.0])),
            ("noul_w5l_on".into(), StDtype::F32, vec![1], f32_bytes(&[1.0])),
            ("noul_w5l_p".into(), StDtype::F32, vec![5], f32_bytes(&[0.1, 0.2, -0.1, 0.05, 0.05])),
            ("noul_pairm_x.qatt.weight".into(), StDtype::F32, vec![1, h], f32_bytes(&det_vec(h, 200, 0.2))),
            ("noul_pairm_x.qatt.bias".into(), StDtype::F32, vec![1], f32_bytes(&[0.0])),
            ("noul_pairm_x.qproj.weight".into(), StDtype::F32, vec![64, h], f32_bytes(&det_vec(64 * h, 201, 0.2))),
            ("noul_pairm_x.qproj.bias".into(), StDtype::F32, vec![64], f32_bytes(&vec![0.0; 64])),
            ("noul_pairm_x.sproj.weight".into(), StDtype::F32, vec![64, h], f32_bytes(&det_vec(64 * h, 202, 0.2))),
            ("noul_pairm_x.sproj.bias".into(), StDtype::F32, vec![64], f32_bytes(&vec![0.0; 64])),
            ("noul_pairm_x.aproj.weight".into(), StDtype::F32, vec![64, h], f32_bytes(&det_vec(64 * h, 203, 0.2))),
            ("noul_pairm_x.aproj.bias".into(), StDtype::F32, vec![64], f32_bytes(&vec![0.0; 64])),
            ("score_pairm.match.0.weight".into(), StDtype::F32, vec![64, 4], f32_bytes(&det_vec(64 * 4, 210, 0.2))),
            ("score_pairm.match.0.bias".into(), StDtype::F32, vec![64], f32_bytes(&vec![0.0; 64])),
            ("score_pairm.match.2.weight".into(), StDtype::F32, vec![128, 64], f32_bytes(&det_vec(128 * 64, 211, 0.2))),
            ("score_pairm.match.2.bias".into(), StDtype::F32, vec![128], f32_bytes(&vec![0.0; 128])),
            ("score_pairm_idf".into(), StDtype::F32, vec![v], f32_bytes(&vec![1.0; v])),
            ("score_pairm_mu".into(), StDtype::F32, vec![h], f32_bytes(&vec![0.0; h])),
            ("score_pairm_sd".into(), StDtype::F32, vec![h], f32_bytes(&vec![1.0; h])),
            ("score_pairm_mmu".into(), StDtype::F32, vec![4], f32_bytes(&vec![0.0; 4])),
            ("score_pairm_msd".into(), StDtype::F32, vec![4], f32_bytes(&vec![1.0; 4])),
            ("score_trim.skip.weight".into(), StDtype::F32, vec![4, 5], f32_bytes(&det_vec(20, 220, 0.2))),
            ("score_trim.skip.bias".into(), StDtype::F32, vec![4], f32_bytes(&vec![0.0; 4])),
            ("score_trim.mlp.0.weight".into(), StDtype::F32, vec![8, 5], f32_bytes(&det_vec(40, 221, 0.2))),
            ("score_trim.mlp.0.bias".into(), StDtype::F32, vec![8], f32_bytes(&vec![0.0; 8])),
            ("score_trim.mlp.2.weight".into(), StDtype::F32, vec![4, 8], f32_bytes(&det_vec(32, 222, 0.2))),
            ("score_trim.mlp.2.bias".into(), StDtype::F32, vec![4], f32_bytes(&vec![0.0; 4])),
            ("score_trim_on".into(), StDtype::F32, vec![1], f32_bytes(&[1.0])),
            ("score_trim_rr_mu".into(), StDtype::F32, vec![1], f32_bytes(&[0.5])),
            ("score_trim_rr_sd".into(), StDtype::F32, vec![1], f32_bytes(&[0.25])),
            ("score_trim_tilt".into(), StDtype::F32, vec![1], f32_bytes(&[0.1])),
        ]);
        write_st(&td.path().join("model.safetensors"), ts);

        let bcfg = BundleConfig {
            format: "nano-v2-safetensors".into(),
            model_name: None,
            format_version: 1,
            trunk: TrunkConfig {
                vocab_size: v,
                hidden_size: h,
                n_layers: nl,
                n_heads: nh,
                head_dim: hd,
                intermediate_size: ffn,
                rms_eps: 1e-5,
                max_seq: 64,
                rope_theta: 10000.0,
                dtype: "bfloat16".into(),
                n_kv_heads: None,
                qk_norm: false,
            },
            gemma4: None,
            loop_cfg: None,
            active_heads: vec![
                "choice_head".into(),
                "choice_pair".into(),
                "which_tool".into(),
                "route_attr".into(),
                "route_pair".into(),
                "noul_pairm".into(),
                "noul_well".into(),
                "score_pairm".into(),
                "score_trim".into(),
            ],
            default_temps: DefaultTemps::default(),
            score_trim_tilt: None,
            noul_room_neg_gate: None,
            weights: WeightsConfig { model: "model.safetensors".into(), ns_enc: None },
            ns_enc: None,
            uns: None,
            rh: Some(RhMeta { reads: BTreeMap::new() }),
            tokenizers: TokenizersConfig { trunk: Some("tokenizers/trunk".into()), ns_enc: None },
            profiles: ProfilesConfig::default(),
        };
        std::fs::write(td.path().join("config.json"), serde_json::to_string_pretty(&bcfg).unwrap()).unwrap();

        let bundle = NanoBundle::open(td.path()).unwrap();
        let mut ctx = InferCtx::new(CpuDevice::<f32>::new());
        let trunk = TrunkInfer::load(&mut ctx, &bundle).unwrap();
        let heads = NanoHeads::load(&bundle).unwrap();

        let mut cache = EncodeCache::new(16);
        let p1 = cache.get_or_encode(&mut ctx, &bundle, &trunk, "hello world", AdapterMode::None).unwrap();
        let p2 = cache.get_or_encode(&mut ctx, &bundle, &trunk, "yes row", AdapterMode::None).unwrap();
        assert_eq!(ctx.dev.arena().step_live_bytes(), 0);

        assert!(heads.choice_linear_score(&p1.mean).unwrap().is_finite());
        assert!(heads.choice_pair_score(&p1.mean, &p2.mean, true, false).unwrap().is_finite());
        assert!(heads.which_tool_logit(&p1.mean, true).unwrap().is_finite());
        assert!(heads.route_attr_logits(&p1.mean).unwrap().iter().all(|x| x.is_finite()));
        assert!(heads.route_pair_score(&p1.mean, &p2.mean, true).unwrap().is_finite());

        let m8 = heads.noul_pairm_match(&bundle.model, &p1.ids, &p2.ids, &p1.ids, &p2.ids).unwrap();
        let qp = heads.noul_pairm_qpool(&bundle.model, &p1.ids).unwrap();
        let nw = heads.noul_well_score(&p1.mean, &p2.mean, &m8, &qp).unwrap();
        let nv2 = heads.noul_pairm_v2_raw(&p1.mean, &p2.mean, &m8, &qp, &qp, Some(nw)).unwrap();
        assert!(heads.noul_w5l_apply(nv2, &m8, 1.0).is_finite());

        let m4 = heads.score_pairm_match(&bundle.model, &p1.ids, &p2.ids).unwrap();
        let sc = heads.score_pairm_raw(&p1.mean, &p2.mean, &p1.mean, &[p1.mean.clone(), p2.mean.clone(), p1.mean.clone(), p2.mean.clone()], &m4).unwrap();
        assert_eq!(sc.len(), 4);
        let trim = heads.score_trim_residual(&[sc[0], sc[1], sc[2], sc[3]], 0.75).unwrap();
        assert!(trim.iter().all(|x| x.is_finite()));

        // MEDIUM-2: wrong-length input slices fail closed with Err (never panic)
        let short = vec![0.0f32; h - 1];
        assert!(heads.score_pairm_raw(&short, &p2.mean, &p1.mean, &[p1.mean.clone()], &m4).is_err());
        assert!(heads.score_pairm_raw(&p1.mean, &p2.mean, &p1.mean, &[short.clone()], &m4).is_err());
        assert!(heads.noul_well_score(&short, &p2.mean, &m8, &qp).is_err());
        assert!(heads.noul_pairm_v2_raw(&short, &p2.mean, &m8, &qp, &qp, None).is_err());
        assert!(heads.apply_neg_gate(1.0, &short, &p2.mean).is_err());
    }

    #[test]
    fn test_infer_scope_frees_temps_on_error() {
        let mut ctx = InferCtx::new(CpuDevice::<f32>::new());
        {
            let mut scope = ctx.scope();
            let _ok = scope.input(&[2, 2], &[1.0, 2.0, 3.0, 4.0]).unwrap();
            // Wrong slice length triggers upload() error AFTER alloc()
            assert!(scope.input(&[2, 2], &[1.0]).is_err());
        }
        assert_eq!(ctx.dev.arena().step_live_bytes(), 0);
        // Persistent upload failure must also not leak persistent allocation
        assert!(ctx.upload_persist("bad", &[2, 2], &[1.0]).is_err());
    }

    #[test]
    fn test_trunk_tokenization_no_special_tokens_and_pad_fallback() {
        let td = tempfile::tempdir().unwrap();
        let tok_dir = td.path().join("tokenizers/trunk");
        std::fs::create_dir_all(&tok_dir).unwrap();
        // WordLevel tokenizer with a TemplateProcessing post_processor that adds [BOS] ONLY when add_special_tokens=true
        let tok_doc = serde_json::json!({
            "version": "1.0",
            "truncation": null,
            "padding": null,
            "added_tokens": [
                { "id": 1, "content": "[BOS]", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true },
                { "id": 2, "content": "[PAD]", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true }
            ],
            "normalizer": null,
            "pre_tokenizer": { "type": "Whitespace" },
            "post_processor": {
                "type": "TemplateProcessing",
                "single": [
                    { "SpecialToken": { "id": "[BOS]", "type_id": 0 } },
                    { "Sequence": { "id": "A", "type_id": 0 } }
                ],
                "pair": [
                    { "SpecialToken": { "id": "[BOS]", "type_id": 0 } },
                    { "Sequence": { "id": "A", "type_id": 0 } },
                    { "Sequence": { "id": "B", "type_id": 0 } }
                ],
                "special_tokens": {
                    "[BOS]": { "id": "[BOS]", "ids": [1], "tokens": ["[BOS]"] }
                }
            },
            "decoder": null,
            "model": {
                "type": "WordLevel",
                "vocab": { "[UNK]": 0, "[BOS]": 1, "[PAD]": 2, "hello": 3, "world": 4 },
                "unk_token": "[UNK]"
            }
        });
        std::fs::write(tok_dir.join("tokenizer.json"), serde_json::to_string_pretty(&tok_doc).unwrap()).unwrap();
        std::fs::write(tok_dir.join("tokenizer_config.json"), r#"{"pad_token":"[PAD]"}"#).unwrap();

        write_st(
            &td.path().join("model.safetensors"),
            vec![
                ("embed.weight".into(), StDtype::BF16, vec![8, 4], bf16_bytes(&vec![0.0; 32])),
                ("final_norm.weight".into(), StDtype::BF16, vec![4], bf16_bytes(&vec![1.0; 4])),
                ("choice_head.weight".into(), StDtype::BF16, vec![1, 4], bf16_bytes(&vec![0.0; 4])),
            ],
        );
        let bcfg = BundleConfig {
            format: "nano-v2-safetensors".into(),
            model_name: None,
            format_version: 1,
            trunk: TrunkConfig {
                vocab_size: 8,
                hidden_size: 4,
                n_layers: 1,
                n_heads: 1,
                head_dim: 4,
                intermediate_size: 8,
                rms_eps: 1e-5,
                max_seq: 16,
                rope_theta: 10000.0,
                dtype: "bfloat16".into(),
                n_kv_heads: None,
                qk_norm: false,
            },
            gemma4: None,
            loop_cfg: None,
            active_heads: vec!["choice_head".into()],
            default_temps: DefaultTemps::default(),
            score_trim_tilt: None,
            noul_room_neg_gate: None,
            weights: WeightsConfig { model: "model.safetensors".into(), ns_enc: None },
            ns_enc: None,
            uns: None,
            rh: None,
            tokenizers: TokenizersConfig { trunk: Some("tokenizers/trunk".into()), ns_enc: None },
            profiles: ProfilesConfig::default(),
        };
        std::fs::write(td.path().join("config.json"), serde_json::to_string_pretty(&bcfg).unwrap()).unwrap();

        let bundle = NanoBundle::open(td.path()).unwrap();
        // add_special_tokens=false -> NO [BOS] (id 1) prepended!
        assert_eq!(bundle.encode_trunk_ids("hello world").unwrap(), vec![3, 4]);
        // Empty input -> falls back to tokenizer_config.json pad_token ("[PAD]" -> id 2), not 0
        assert_eq!(bundle.encode_trunk_ids("").unwrap(), vec![2]);
    }

    #[test]
    fn test_active_heads_gating_and_config_overrides_and_lora_validation() {
        let td = tempfile::tempdir().unwrap();
        let (v, h, nl, nh, hd, ffn, r) = (12usize, 8usize, 1usize, 2usize, 4usize, 16usize, 2usize);
        write_wordlevel_tokenizer(&td.path().join("tokenizers/trunk"), &["[UNK]", "hi"]);

        let mut base_ts: Vec<(String, StDtype, Vec<usize>, Vec<u8>)> = vec![
            ("embed.weight".into(), StDtype::BF16, vec![v, h], bf16_bytes(&det_vec(v * h, 1, 0.2))),
            ("final_norm.weight".into(), StDtype::BF16, vec![h], bf16_bytes(&vec![1.0; h])),
            ("choice_head.weight".into(), StDtype::BF16, vec![1, h], bf16_bytes(&det_vec(h, 2, 0.2))),
            ("choice_pair_mu".into(), StDtype::F32, vec![h], f32_bytes(&vec![0.0; h])),
            ("choice_pair_sd".into(), StDtype::F32, vec![h], f32_bytes(&vec![1.0; h])),
            ("choice_pair_pool".into(), StDtype::F32, vec![1], f32_bytes(&[1.0])),
            ("choice_pair_temp".into(), StDtype::F32, vec![1], f32_bytes(&[0.5])),
            ("route_attr_on".into(), StDtype::BF16, vec![1], bf16_bytes(&[1.0])),
            ("route_pair_on".into(), StDtype::BF16, vec![1], bf16_bytes(&[1.0])),
            ("route_pair_temp".into(), StDtype::F32, vec![1], f32_bytes(&[0.4])),
            ("which_tool.weight".into(), StDtype::F32, vec![1, h], f32_bytes(&det_vec(h, 3, 0.2))),
            ("which_tool.bias".into(), StDtype::F32, vec![1], f32_bytes(&[0.1])),
            ("which_tool_mu".into(), StDtype::F32, vec![h], f32_bytes(&vec![0.0; h])),
            ("which_tool_sd".into(), StDtype::F32, vec![h], f32_bytes(&vec![1.0; h])),
            ("which_tool_temp".into(), StDtype::F32, vec![1], f32_bytes(&[0.8])),
            ("which_tool_on".into(), StDtype::F32, vec![1], f32_bytes(&[1.0])),
            ("blocks.0.attn_norm.weight".into(), StDtype::BF16, vec![h], bf16_bytes(&vec![1.0; h])),
            ("blocks.0.qkv.weight".into(), StDtype::BF16, vec![3 * h, h], bf16_bytes(&det_vec(3 * h * h, 4, 0.2))),
            ("blocks.0.o.weight".into(), StDtype::BF16, vec![h, h], bf16_bytes(&det_vec(h * h, 5, 0.2))),
            ("blocks.0.mlp_norm.weight".into(), StDtype::BF16, vec![h], bf16_bytes(&vec![1.0; h])),
            ("blocks.0.gate.weight".into(), StDtype::BF16, vec![ffn, h], bf16_bytes(&det_vec(ffn * h, 6, 0.2))),
            ("blocks.0.up.weight".into(), StDtype::BF16, vec![ffn, h], bf16_bytes(&det_vec(ffn * h, 7, 0.2))),
            ("blocks.0.down.weight".into(), StDtype::BF16, vec![h, ffn], bf16_bytes(&det_vec(h * ffn, 8, 0.2))),
            ("lora_well.b0_qkv_A".into(), StDtype::F32, vec![r, h], f32_bytes(&det_vec(r * h, 9, 0.1))),
            ("lora_well.b0_qkv_B".into(), StDtype::F32, vec![3 * h, r], f32_bytes(&det_vec(3 * h * r, 10, 0.1))),
            ("lora_well_on".into(), StDtype::F32, vec![1], f32_bytes(&[1.0])),
            ("noul_pairm_x.qatt.weight".into(), StDtype::F32, vec![1, h], f32_bytes(&det_vec(h, 11, 0.1))),
            ("noul_pairm_x.qatt.bias".into(), StDtype::F32, vec![1], f32_bytes(&[0.0])),
            ("noul_pairm_x.qproj.weight".into(), StDtype::F32, vec![64, h], f32_bytes(&det_vec(64 * h, 12, 0.1))),
            ("noul_pairm_x.qproj.bias".into(), StDtype::F32, vec![64], f32_bytes(&vec![0.0; 64])),
            ("noul_pairm_x.sproj.weight".into(), StDtype::F32, vec![64, h], f32_bytes(&det_vec(64 * h, 13, 0.1))),
            ("noul_pairm_x.sproj.bias".into(), StDtype::F32, vec![64], f32_bytes(&vec![0.0; 64])),
            ("noul_pairm_x.aproj.weight".into(), StDtype::F32, vec![64, h], f32_bytes(&det_vec(64 * h, 14, 0.1))),
            ("noul_pairm_x.aproj.bias".into(), StDtype::F32, vec![64], f32_bytes(&vec![0.0; 64])),
            ("noul_pairm_mu".into(), StDtype::F32, vec![h], f32_bytes(&vec![0.0; h])),
            ("noul_pairm_sd".into(), StDtype::F32, vec![h], f32_bytes(&vec![1.0; h])),
            ("noul_pairm_mmu".into(), StDtype::F32, vec![8], f32_bytes(&vec![0.0; 8])),
            ("noul_pairm_msd".into(), StDtype::F32, vec![8], f32_bytes(&vec![1.0; 8])),
            ("noul_pairm_idf".into(), StDtype::F32, vec![v], f32_bytes(&vec![1.0; v])),
            ("noul_pairm_temp".into(), StDtype::F32, vec![1], f32_bytes(&[0.9])),
            ("noul_pairm_temp_base".into(), StDtype::F32, vec![1], f32_bytes(&[0.5])),
            ("noul_well_on".into(), StDtype::F32, vec![1], f32_bytes(&[1.0])),
            ("score_pairm.match.0.weight".into(), StDtype::F32, vec![64, 4], f32_bytes(&det_vec(64 * 4, 21, 0.1))),
            ("score_pairm.match.0.bias".into(), StDtype::F32, vec![64], f32_bytes(&vec![0.0; 64])),
            ("score_pairm.match.2.weight".into(), StDtype::F32, vec![128, 64], f32_bytes(&det_vec(128 * 64, 22, 0.1))),
            ("score_pairm.match.2.bias".into(), StDtype::F32, vec![128], f32_bytes(&vec![0.0; 128])),
            ("score_pairm_idf".into(), StDtype::F32, vec![v], f32_bytes(&vec![1.0; v])),
            ("score_pairm_mu".into(), StDtype::F32, vec![h], f32_bytes(&vec![0.0; h])),
            ("score_pairm_sd".into(), StDtype::F32, vec![h], f32_bytes(&vec![1.0; h])),
            ("score_pairm_mmu".into(), StDtype::F32, vec![4], f32_bytes(&vec![0.0; 4])),
            ("score_pairm_msd".into(), StDtype::F32, vec![4], f32_bytes(&vec![1.0; 4])),
            ("score_pairm_temp".into(), StDtype::F32, vec![1], f32_bytes(&[0.9])),
            ("score_trim.skip.weight".into(), StDtype::F32, vec![4, 5], f32_bytes(&det_vec(20, 23, 0.1))),
            ("score_trim.skip.bias".into(), StDtype::F32, vec![4], f32_bytes(&vec![0.0; 4])),
            ("score_trim.mlp.0.weight".into(), StDtype::F32, vec![8, 5], f32_bytes(&det_vec(40, 24, 0.1))),
            ("score_trim.mlp.0.bias".into(), StDtype::F32, vec![8], f32_bytes(&vec![0.0; 8])),
            ("score_trim.mlp.2.weight".into(), StDtype::F32, vec![4, 8], f32_bytes(&det_vec(32, 25, 0.1))),
            ("score_trim.mlp.2.bias".into(), StDtype::F32, vec![4], f32_bytes(&vec![0.0; 4])),
            ("score_trim_on".into(), StDtype::F32, vec![1], f32_bytes(&[1.0])),
            ("score_trim_rr_mu".into(), StDtype::F32, vec![1], f32_bytes(&[0.5])),
            ("score_trim_rr_sd".into(), StDtype::F32, vec![1], f32_bytes(&[0.25])),
            ("score_trim_tilt".into(), StDtype::F32, vec![1], f32_bytes(&[0.1])),
        ];
        let push_mlp_ln = |ts: &mut Vec<(String, StDtype, Vec<usize>, Vec<u8>)>, pfx: &str, id: usize, hd_dim: usize, od: usize, seed: u32| {
            ts.push((format!("{pfx}.0.weight"), StDtype::F32, vec![id], f32_bytes(&vec![1.0; id])));
            ts.push((format!("{pfx}.0.bias"), StDtype::F32, vec![id], f32_bytes(&vec![0.0; id])));
            ts.push((format!("{pfx}.1.weight"), StDtype::F32, vec![hd_dim, id], f32_bytes(&det_vec(hd_dim * id, seed, 0.1))));
            ts.push((format!("{pfx}.1.bias"), StDtype::F32, vec![hd_dim], f32_bytes(&vec![0.0; hd_dim])));
            ts.push((format!("{pfx}.3.weight"), StDtype::F32, vec![od, hd_dim], f32_bytes(&det_vec(od * hd_dim, seed + 1, 0.1))));
            ts.push((format!("{pfx}.3.bias"), StDtype::F32, vec![od], f32_bytes(&vec![0.0; od])));
        };
        push_mlp_ln(&mut base_ts, "choice_pair", 3 * h, h, 1, 30);
        push_mlp_ln(&mut base_ts, "route_attr", h, h, 20, 32);
        push_mlp_ln(&mut base_ts, "route_pair", 3 * h, h, 1, 34);
        push_mlp_ln(&mut base_ts, "noul_pairm", 3 * h, 256, 1, 36);
        push_mlp_ln(&mut base_ts, "noul_pairm_x.j", 8 + 3 * 64 + 1, 128, 1, 37);
        push_mlp_ln(&mut base_ts, "noul_pairm_x.neg", 2 * h, 64, 1, 38);
        push_mlp_ln(&mut base_ts, "noul_well", 5 * h + 8, 256, 1, 39);
        push_mlp_ln(&mut base_ts, "score_pairm.ctx", 5 * h, 256, 128, 40);
        push_mlp_ln(&mut base_ts, "score_pairm.rung", 3 * h, 256, 128, 42);
        write_st(&td.path().join("model.safetensors"), base_ts.clone());

        let mk_cfg = |active_heads: Vec<String>, temps: DefaultTemps, tilt: Option<f64>| BundleConfig {
            format: "nano-v2-safetensors".into(),
            model_name: None,
            format_version: 1,
            trunk: TrunkConfig {
                vocab_size: v,
                hidden_size: h,
                n_layers: nl,
                n_heads: nh,
                head_dim: hd,
                intermediate_size: ffn,
                rms_eps: 1e-5,
                max_seq: 32,
                rope_theta: 10000.0,
                dtype: "bfloat16".into(),
                n_kv_heads: None,
                qk_norm: false,
            },
            gemma4: None,
            loop_cfg: None,
            active_heads,
            default_temps: temps,
            score_trim_tilt: tilt,
            noul_room_neg_gate: None,
            weights: WeightsConfig { model: "model.safetensors".into(), ns_enc: None },
            ns_enc: None,
            uns: None,
            rh: None,
            tokenizers: TokenizersConfig { trunk: Some("tokenizers/trunk".into()), ns_enc: None },
            profiles: ProfilesConfig::default(),
        };

        // 1) Optional heads omitted from active_heads MUST stay disabled even if tensors exist
        let cfg_off = mk_cfg(vec!["choice_head".into(), "noul_pairm".into(), "score_pairm".into()], DefaultTemps::default(), None);
        std::fs::write(td.path().join("config.json"), serde_json::to_string_pretty(&cfg_off).unwrap()).unwrap();
        let b_off = NanoBundle::open(td.path()).unwrap();
        let mut ctx = InferCtx::new(CpuDevice::<f32>::new());
        let t_off = TrunkInfer::load(&mut ctx, &b_off).unwrap();
        let h_off = NanoHeads::load(&b_off).unwrap();
        assert!(!t_off.well_lora_open());
        assert!(!t_off.route_lora_open());
        assert!(h_off.choice_pair.is_none());
        assert!(h_off.which_tool.is_none());
        assert!(h_off.route_attr.is_none() && !h_off.route_attr_on);
        assert!(h_off.route_pair.is_none() && !h_off.route_pair_on);
        assert!(h_off.noul_well.is_none() && !h_off.noul_well_on);
        assert!(h_off.score_trim.is_none());

        // 2) Full active_heads + pure-JSON default_temps & score_trim_tilt overrides
        let mut temps = DefaultTemps::default();
        temps.score = 0.41;
        temps.noul = 0.42;
        temps.choice = 0.43;
        temps.choice_pool = "last".into();
        temps.noul_pairm_temp_base = Some(0.77);
        let cfg_on = mk_cfg(
            vec![
                "choice_head".into(), "choice_pair".into(), "which_tool".into(),
                "route_attr".into(), "route_pair".into(), "noul_pairm".into(),
                "noul_well".into(), "score_pairm".into(), "score_trim".into(),
                "lora_well".into(),
            ],
            temps,
            Some(0.35),
        );
        std::fs::write(td.path().join("config.json"), serde_json::to_string_pretty(&cfg_on).unwrap()).unwrap();
        let b_on = NanoBundle::open(td.path()).unwrap();
        let mut ctx2 = InferCtx::new(CpuDevice::<f32>::new());
        let t_on = TrunkInfer::load(&mut ctx2, &b_on).unwrap();
        let h_on = NanoHeads::load(&b_on).unwrap();
        assert!(t_on.well_lora_open());
        assert!(!t_on.choice_pair_mean_pool);
        assert!((h_on.choice_pair_temp - 0.43).abs() < 1e-6);
        assert!((h_on.noul_pairm_temp - 0.42).abs() < 1e-6);
        assert!((h_on.noul_pairm_temp_base - 0.77).abs() < 1e-6);
        assert!((h_on.score_pairm.as_ref().unwrap().temp - 0.41).abs() < 1e-6);
        assert!((h_on.score_trim.as_ref().unwrap().tilt - 0.35).abs() < 1e-6);

        // 3) Invalid default_temps / score_trim_tilt fail closed
        for bad_tb in [0.0, -0.5, f64::NAN, f64::INFINITY] {
            let mut bt = DefaultTemps::default();
            bt.noul_pairm_temp_base = Some(bad_tb);
            assert!(bt.validate().is_err());
        }
        assert!(mk_cfg(vec![], DefaultTemps::default(), Some(f64::NAN)).validate().is_err());
        assert!(mk_cfg(vec![], DefaultTemps::default(), Some(f64::INFINITY)).validate().is_err());

        // 4) MEDIUM-4: half-present LoRA pair & dimension mismatch return Err
        let mut half_ts = base_ts.clone();
        half_ts.retain(|(k, _, _, _)| k != "lora_well.b0_qkv_B");
        write_st(&td.path().join("model.safetensors"), half_ts);
        let b_half = NanoBundle::open(td.path()).unwrap();
        let mut ctx3 = InferCtx::new(CpuDevice::<f32>::new());
        assert!(TrunkInfer::load(&mut ctx3, &b_half).is_err());

        let mut bad_dim_ts = base_ts;
        for (k, _, sh, bytes) in &mut bad_dim_ts {
            if k == "lora_well.b0_qkv_B" {
                *sh = vec![h, r]; // wrong fout (expected 3*h)
                *bytes = f32_bytes(&vec![0.0; h * r]);
            }
        }
        write_st(&td.path().join("model.safetensors"), bad_dim_ts);
        let b_dim = NanoBundle::open(td.path()).unwrap();
        let mut ctx4 = InferCtx::new(CpuDevice::<f32>::new());
        assert!(TrunkInfer::load(&mut ctx4, &b_dim).is_err());
    }

    #[test]
    fn test_deberta_guards_and_no_relative_attention() {
        let mut bad_share = DebertaConfig {
            hidden_size: 8,
            num_hidden_layers: 1,
            num_attention_heads: 2,
            intermediate_size: 16,
            vocab_size: 16,
            layer_norm_eps: 1e-7,
            max_position_embeddings: 16,
            max_relative_positions: -1,
            position_buckets: 4,
            relative_attention: true,
            share_att_key: false,
            norm_rel_ebd: "layer_norm".into(),
            pos_att_type: PosAttType::Str("p2c|c2p".into()),
            num_labels: 1,
        };
        assert!(bad_share.validate().is_err());
        bad_share.share_att_key = true;
        bad_share.num_labels = 0;
        assert!(bad_share.validate().is_err());

        // Degenerate max_position <= mid + 1 must not divide by zero or produce invalid shifts
        let rp = build_relative_position(4, 4, 2);
        assert_eq!(rp.len(), 16);
        assert_eq!(rp[0], 0);

        // relative_attention=false must load cleanly WITHOUT rel_embeddings.weight
        let td = tempfile::tempdir().unwrap();
        let st_path = td.path().join("ns_no_rel.safetensors");
        let (v, h, f) = (16usize, 8usize, 16usize);
        let mut tensors = vec![
            ("ns_enc.deberta.embeddings.word_embeddings.weight".into(), StDtype::F32, vec![v, h], f32_bytes(&det_vec(v * h, 1, 0.2))),
            ("ns_enc.deberta.embeddings.LayerNorm.weight".into(), StDtype::F32, vec![h], f32_bytes(&vec![1.0; h])),
            ("ns_enc.deberta.embeddings.LayerNorm.bias".into(), StDtype::F32, vec![h], f32_bytes(&vec![0.0; h])),
            ("ns_enc.pooler.dense.weight".into(), StDtype::F32, vec![h, h], f32_bytes(&det_vec(h * h, 2, 0.2))),
            ("ns_enc.pooler.dense.bias".into(), StDtype::F32, vec![h], f32_bytes(&vec![0.0; h])),
            ("ns_enc.classifier.weight".into(), StDtype::F32, vec![1, h], f32_bytes(&det_vec(h, 3, 0.2))),
            ("ns_enc.classifier.bias".into(), StDtype::F32, vec![1], f32_bytes(&[0.0])),
        ];
        let lp = "ns_enc.deberta.encoder.layer.0";
        for (nm, od, id, k) in [
            ("attention.self.query_proj", h, h, 0),
            ("attention.self.key_proj", h, h, 1),
            ("attention.self.value_proj", h, h, 2),
            ("attention.output.dense", h, h, 3),
            ("intermediate.dense", f, h, 4),
            ("output.dense", h, f, 5),
        ] {
            tensors.push((format!("{lp}.{nm}.weight"), StDtype::F32, vec![od, id], f32_bytes(&det_vec(od * id, 10 + k, 0.2))));
            tensors.push((format!("{lp}.{nm}.bias"), StDtype::F32, vec![od], f32_bytes(&vec![0.0; od])));
        }
        for nm in ["attention.output.LayerNorm", "output.LayerNorm"] {
            tensors.push((format!("{lp}.{nm}.weight"), StDtype::F32, vec![h], f32_bytes(&vec![1.0; h])));
            tensors.push((format!("{lp}.{nm}.bias"), StDtype::F32, vec![h], f32_bytes(&vec![0.0; h])));
        }
        write_st(&st_path, tensors);
        let cfg = DebertaConfig {
            hidden_size: h,
            num_hidden_layers: 1,
            num_attention_heads: 2,
            intermediate_size: f,
            vocab_size: v,
            layer_norm_eps: 1e-7,
            max_position_embeddings: 16,
            max_relative_positions: -1,
            position_buckets: -1,
            relative_attention: false,
            share_att_key: false,
            norm_rel_ebd: "none".into(),
            pos_att_type: PosAttType::List(vec![]),
            num_labels: 1,
        };
        let arch = MmapArchive::open(&st_path).unwrap();
        let mut ctx = InferCtx::new(CpuDevice::<f32>::new());
        let enc = DebertaEncoder::load_from_archive(&mut ctx, &arch, "ns_enc.", cfg, 32, "{ask}".into()).unwrap();
        let out = enc.forward_ids(&mut ctx, &arch, "ns_enc.", &[1, 2, 3]).unwrap();
        assert!(out.logit.is_finite());
    }

    #[test]
    fn test_slice_bounds_and_path_hardening() {
        // MEDIUM-2: poolers fail closed on short/misaligned buffers
        assert!(super::trunk::mean_pool(&[1.0, 2.0], 2, 4).is_err());
        assert!(super::trunk::last_pool(&[1.0, 2.0], 2, 4).is_err());

        // MEDIUM-3: resolve_rel_path rejects empty, ".", and symlink escapes outside root
        let root_td = tempfile::tempdir().unwrap();
        let outside_td = tempfile::tempdir().unwrap();
        let secret = outside_td.path().join("outside.txt");
        std::fs::write(&secret, "nope").unwrap();
        assert!(resolve_rel_path(root_td.path(), "", "test").is_err());
        assert!(resolve_rel_path(root_td.path(), ".", "test").is_err());
        #[cfg(unix)]
        {
            let link = root_td.path().join("escape_link");
            std::os::unix::fs::symlink(&secret, &link).unwrap();
            assert!(resolve_rel_path(root_td.path(), "escape_link", "test").is_err());
        }
    }

    /// Live parity test against a real Nano v2 safetensors bundle + reference JSON witness.
    /// Run with `NANO_PARITY_BUNDLE=<dir> NANO_PARITY_WITNESS=<json> cargo test --lib nano::infer::tests::live_bundle_parity_against_reference -- --ignored --nocapture`.
    #[test]
    #[ignore = "requires NANO_PARITY_BUNDLE and NANO_PARITY_WITNESS generated from a real Nano v2 safetensors bundle"]
    fn live_bundle_parity_against_reference() {
        let bdir = std::env::var("NANO_PARITY_BUNDLE").expect("set NANO_PARITY_BUNDLE");
        let wpath = std::env::var("NANO_PARITY_WITNESS").expect("set NANO_PARITY_WITNESS");
        let w: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&wpath).unwrap()).unwrap();

        let bundle = NanoBundle::open(&bdir).unwrap();
        let heads = NanoHeads::load(&bundle).unwrap();

        #[cfg(target_os = "macos")]
        let use_metal = std::env::var("NANO_PARITY_DEVICE").map(|v| v == "metal").unwrap_or(true);
        #[cfg(not(target_os = "macos"))]
        let use_metal = false;

        let is_f32_trunk = w.get("trunk_dtype").and_then(|v| v.as_str()) == Some("float32");
        let trunk_tol = if is_f32_trunk { 2e-3 } else { 5e-2 };
        let check_all = |trunk_diff: f32,
                         choice_diff: f32,
                         route_attr_diff: f32,
                         route_pair_diff: f32,
                         noul_diff: f32,
                         score_diff: f32,
                         trim_diff: f32,
                         deberta_logit_diff: f32,
                         deberta_pool_diff: f32,
                         uns_diff: f32| {
            println!(
                "LIVE_PARITY_OK trunk={trunk_diff:.6} choice={choice_diff:.6} route_attr={route_attr_diff:.6} \
                 route_pair={route_pair_diff:.6} noul={noul_diff:.6} score={score_diff:.6} trim={trim_diff:.6} \
                 deberta_logit={deberta_logit_diff:.6} deberta_pool={deberta_pool_diff:.6} uns={uns_diff:.6}"
            );
            assert!(trunk_diff < trunk_tol, "trunk max diff {trunk_diff} >= {trunk_tol}");
            assert!(choice_diff < if is_f32_trunk { 1e-4 } else { 5e-3 }, "choice diff {choice_diff}");
            assert!(route_attr_diff < 1e-4, "route_attr diff {route_attr_diff}");
            assert!(route_pair_diff < 1e-4, "route_pair diff {route_pair_diff}");
            assert!(noul_diff < 1e-4, "noul diff {noul_diff}");
            assert!(score_diff < 1e-4, "score diff {score_diff}");
            assert!(trim_diff < 1e-4, "trim diff {trim_diff}");
            assert!(deberta_logit_diff < 1e-4, "deberta logit diff {deberta_logit_diff}");
            assert!(deberta_pool_diff < 1e-4, "deberta pool diff {deberta_pool_diff}");
            assert!(uns_diff < 1e-4, "uns diff {uns_diff}");
        };

        fn run_on_dev<D: Device>(
            dev: D,
            bundle: &NanoBundle,
            heads: &NanoHeads,
            w: &serde_json::Value,
        ) -> (f32, f32, f32, f32, f32, f32, f32, f32, f32, f32) {
            let mut ctx = InferCtx::new(dev);
            let trunk = TrunkInfer::load(&mut ctx, bundle).unwrap();
            let deb = DebertaEncoder::load(&mut ctx, bundle).unwrap();

            let fvec = |k: &str| -> Vec<f32> {
                w[k].as_array().unwrap().iter().map(|v| v.as_f64().unwrap() as f32).collect()
            };
            let fval = |k: &str| -> f32 { w[k].as_f64().unwrap() as f32 };
            let max_diff = |a: &[f32], b: &[f32]| -> f32 {
                a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max)
            };

            let s_txt = w["state_text"].as_str().unwrap();
            let q_txt = w["ask_text"].as_str().unwrap();
            let o_txt = w["opt_text"].as_str().unwrap();
            let ids_s = bundle.encode_trunk_ids(s_txt).unwrap();
            let ids_q = bundle.encode_trunk_ids(q_txt).unwrap();
            let ids_o = bundle.encode_trunk_ids(o_txt).unwrap();

            let (s_mean, _) = trunk.encode_pooled(&mut ctx, &bundle.model, &ids_s, AdapterMode::None).unwrap();
            let (q_mean, _) = trunk.encode_pooled(&mut ctx, &bundle.model, &ids_q, AdapterMode::None).unwrap();
            let (o_mean, _) = trunk.encode_pooled(&mut ctx, &bundle.model, &ids_o, AdapterMode::None).unwrap();

            let trunk_diff = max_diff(&s_mean, &fvec("ref_s_mean"))
                .max(max_diff(&q_mean, &fvec("ref_q_mean")))
                .max(max_diff(&o_mean, &fvec("ref_o_mean")));

            // Also check heads directly on reference f32 pooled features (isolates head math to < 1e-5!)
            let rs = fvec("ref_s_mean");
            let rq = fvec("ref_q_mean");
            let ro = fvec("ref_o_mean");

            let ch = heads.choice_linear_score(&rs).unwrap();
            let choice_diff = (ch - fval("ref_choice_linear")).abs();

            let ra = heads.route_attr_logits(&rs).unwrap();
            let route_attr_diff = max_diff(&ra, &fvec("ref_route_attr"));

            let rp = heads.route_pair_score(&rs, &ro, true).unwrap();
            let route_pair_diff = (rp - fval("ref_route_pair")).abs();

            let m8 = heads.noul_pairm_match(&bundle.model, &ids_s, &ids_o, &ids_q, &ids_s).unwrap();
            let qp = heads.noul_pairm_qpool(&bundle.model, &ids_q).unwrap();
            let nw = heads.noul_well_score(&rs, &rq, &m8, &qp).unwrap();
            let nv2 = heads.noul_pairm_v2_raw(&rs, &rq, &m8, &qp, &qp, Some(nw)).unwrap();
            let nw5l = heads.noul_w5l_apply(nv2, &m8, 1.0);
            let noul_diff = (nw5l - fval("ref_noul_v2_well_w5l")).abs();

            let m4 = heads.score_pairm_match(&bundle.model, &ids_s, &ids_o).unwrap();
            let rung_vecs: Vec<Vec<f32>> = w["ref_rungs"]
                .as_array()
                .unwrap()
                .iter()
                .map(|arr| arr.as_array().unwrap().iter().map(|x| x.as_f64().unwrap() as f32).collect())
                .collect();
            let sc = heads.score_pairm_raw(&rs, &ro, &rq, &rung_vecs, &m4).unwrap();
            let score_diff = max_diff(&sc, &fvec("ref_score_pairm"));
            let tr = heads.score_trim_residual(&[sc[0], sc[1], sc[2], sc[3]], fval("ref_rr")).unwrap();
            let trim_diff = max_diff(&tr, &fvec("ref_score_trim"));

            // DeBERTa + UrgencyNSHead (F32 exact!)
            let deb_out = deb.encode_pair_text(&mut ctx, bundle, s_txt, q_txt).unwrap();
            let deb_logit_diff = (deb_out.logit - fval("ref_deberta_logit")).abs();
            let deb_pool_diff = max_diff(&deb_out.mean_pool, &fvec("ref_deberta_pool"));

            let uns_reads = fvec("ref_uns_reads");
            let uns_facts = fvec("ref_uns_facts");
            let uns_pool = fvec("ref_uns_pool");
            let uns_got = heads.uns_head.as_ref().unwrap().forward_logits(&uns_pool, &uns_reads, &uns_facts).unwrap();
            let uns_diff = max_diff(&uns_got, &fvec("ref_uns_logits"));

            // Also verify end-to-end (Rust trunk -> Rust route_attr) diff
            let e2e_ra = heads.route_attr_logits(&s_mean).unwrap();
            let e2e_ra_diff = max_diff(&e2e_ra, &fvec("ref_route_attr"));
            println!(
                "  (exact-input head diffs: choice(bf16)={choice_diff:.2e} ra={route_attr_diff:.2e} rp={route_pair_diff:.2e} \
                 noul={noul_diff:.2e} score={score_diff:.2e} trim={trim_diff:.2e} \
                 deb_logit={deb_logit_diff:.2e} deb_pool={deb_pool_diff:.2e} uns={uns_diff:.2e} | \
                 trunk(bf16_vs_f32)={trunk_diff:.4} e2e_trunk->ra={e2e_ra_diff:.4})"
            );
            assert!(choice_diff < 5e-3, "choice(bf16) diff {choice_diff}");
            assert!(route_attr_diff < 1e-4 && route_pair_diff < 1e-4 && noul_diff < 1e-4 && score_diff < 1e-4 && trim_diff < 1e-4);

            (trunk_diff, choice_diff, route_attr_diff, route_pair_diff, noul_diff, score_diff, trim_diff, deb_logit_diff, deb_pool_diff, uns_diff)
        }

        if use_metal {
            #[cfg(target_os = "macos")]
            {
                println!("Running live parity on Apple Metal (MetalDevice)...");
                let r = run_on_dev(crate::metal::MetalDevice::new().unwrap(), &bundle, &heads, &w);
                check_all(r.0, r.1, r.2, r.3, r.4, r.5, r.6, r.7, r.8, r.9);
            }
        } else {
            println!("Running live parity on CPU (CpuDevice<f32>)...");
            let r = run_on_dev(CpuDevice::<f32>::new(), &bundle, &heads, &w);
            check_all(r.0, r.1, r.2, r.3, r.4, r.5, r.6, r.7, r.8, r.9);
        }
    }

    #[test]
    fn test_engine_synthetic_end_to_end_all_organs_and_substrates() {
        use super::engine::{AdviseRequest, EngineOptions, NanoEngine};
        use serde_json::json;

        let td = tempfile::tempdir().unwrap();
        let (v, h, nl, nh, hd, ffn) = (16usize, 8usize, 1usize, 2usize, 4usize, 16usize);
        write_wordlevel_tokenizer(
            &td.path().join("tokenizers/trunk"),
            &["[UNK]", "hello", "world", "Query:", "Row", "0:", "not", "ready", "yes", "no", "Task", "kind:", "build"],
        );
        write_wordlevel_tokenizer(
            &td.path().join("tokenizers/ns_enc"),
            &["[UNK]", "hello", "world", "queue", "stalled", "SIGSEGV", "yes", "no"],
        );

        // Build model.safetensors
        let mut ts: Vec<(String, StDtype, Vec<usize>, Vec<u8>)> = vec![
            ("embed.weight".into(), StDtype::BF16, vec![v, h], bf16_bytes(&det_vec(v * h, 1, 0.4))),
            ("final_norm.weight".into(), StDtype::BF16, vec![h], bf16_bytes(&vec![1.0; h])),
            ("choice_head.weight".into(), StDtype::BF16, vec![1, h], bf16_bytes(&det_vec(h, 2, 0.3))),
            ("choice_pair_mu".into(), StDtype::F32, vec![h], f32_bytes(&vec![0.0; h])),
            ("choice_pair_sd".into(), StDtype::F32, vec![h], f32_bytes(&vec![1.0; h])),
            ("choice_pair_pool".into(), StDtype::F32, vec![1], f32_bytes(&[1.0])),
            ("choice_pair_temp".into(), StDtype::F32, vec![1], f32_bytes(&[0.5])),
            ("route_attr_on".into(), StDtype::BF16, vec![1], bf16_bytes(&[1.0])),
            ("route_pair_on".into(), StDtype::BF16, vec![1], bf16_bytes(&[1.0])),
            ("route_pair_temp".into(), StDtype::F32, vec![1], f32_bytes(&[0.4])),
            ("which_tool.weight".into(), StDtype::F32, vec![1, h], f32_bytes(&det_vec(h, 3, 0.2))),
            ("which_tool.bias".into(), StDtype::F32, vec![1], f32_bytes(&[0.1])),
            ("which_tool_mu".into(), StDtype::F32, vec![h], f32_bytes(&vec![0.0; h])),
            ("which_tool_sd".into(), StDtype::F32, vec![h], f32_bytes(&vec![1.0; h])),
            ("which_tool_temp".into(), StDtype::F32, vec![1], f32_bytes(&[0.8])),
            ("which_tool_on".into(), StDtype::F32, vec![1], f32_bytes(&[1.0])),
            ("blocks.0.attn_norm.weight".into(), StDtype::BF16, vec![h], bf16_bytes(&vec![1.0; h])),
            ("blocks.0.qkv.weight".into(), StDtype::BF16, vec![3 * h, h], bf16_bytes(&det_vec(3 * h * h, 4, 0.2))),
            ("blocks.0.o.weight".into(), StDtype::BF16, vec![h, h], bf16_bytes(&det_vec(h * h, 5, 0.2))),
            ("blocks.0.mlp_norm.weight".into(), StDtype::BF16, vec![h], bf16_bytes(&vec![1.0; h])),
            ("blocks.0.gate.weight".into(), StDtype::BF16, vec![ffn, h], bf16_bytes(&det_vec(ffn * h, 6, 0.2))),
            ("blocks.0.up.weight".into(), StDtype::BF16, vec![ffn, h], bf16_bytes(&det_vec(ffn * h, 7, 0.2))),
            ("blocks.0.down.weight".into(), StDtype::BF16, vec![h, ffn], bf16_bytes(&det_vec(h * ffn, 8, 0.2))),
            ("noul_pairm_mu".into(), StDtype::F32, vec![h], f32_bytes(&vec![0.0; h])),
            ("noul_pairm_sd".into(), StDtype::F32, vec![h], f32_bytes(&vec![1.0; h])),
            ("noul_pairm_mmu".into(), StDtype::F32, vec![8], f32_bytes(&vec![0.0; 8])),
            ("noul_pairm_msd".into(), StDtype::F32, vec![8], f32_bytes(&vec![1.0; 8])),
            ("noul_pairm_idf".into(), StDtype::F32, vec![v], f32_bytes(&vec![1.0; v])),
            ("noul_pairm_v2".into(), StDtype::F32, vec![1], f32_bytes(&[1.0])),
            ("noul_pairm_gate".into(), StDtype::F32, vec![1], f32_bytes(&[1.0])),
            ("noul_pairm_roomgate".into(), StDtype::F32, vec![1], f32_bytes(&[1.0])),
            ("noul_pairm_temp_base".into(), StDtype::F32, vec![1], f32_bytes(&[0.95])),
            ("noul_well_on".into(), StDtype::F32, vec![1], f32_bytes(&[1.0])),
            ("noul_pairm_x.qatt.weight".into(), StDtype::F32, vec![1, h], f32_bytes(&det_vec(h, 20, 0.2))),
            ("noul_pairm_x.qatt.bias".into(), StDtype::F32, vec![1], f32_bytes(&[0.0])),
            ("noul_pairm_x.qproj.weight".into(), StDtype::F32, vec![64, h], f32_bytes(&det_vec(64 * h, 21, 0.2))),
            ("noul_pairm_x.qproj.bias".into(), StDtype::F32, vec![64], f32_bytes(&vec![0.0; 64])),
            ("noul_pairm_x.sproj.weight".into(), StDtype::F32, vec![64, h], f32_bytes(&det_vec(64 * h, 22, 0.2))),
            ("noul_pairm_x.sproj.bias".into(), StDtype::F32, vec![64], f32_bytes(&vec![0.0; 64])),
            ("noul_pairm_x.aproj.weight".into(), StDtype::F32, vec![64, h], f32_bytes(&det_vec(64 * h, 23, 0.2))),
            ("noul_pairm_x.aproj.bias".into(), StDtype::F32, vec![64], f32_bytes(&vec![0.0; 64])),
            ("score_pairm.match.0.weight".into(), StDtype::F32, vec![64, 4], f32_bytes(&det_vec(64 * 4, 24, 0.2))),
            ("score_pairm.match.0.bias".into(), StDtype::F32, vec![64], f32_bytes(&vec![0.0; 64])),
            ("score_pairm.match.2.weight".into(), StDtype::F32, vec![128, 64], f32_bytes(&det_vec(128 * 64, 25, 0.2))),
            ("score_pairm.match.2.bias".into(), StDtype::F32, vec![128], f32_bytes(&vec![0.0; 128])),
            ("score_pairm_idf".into(), StDtype::F32, vec![v], f32_bytes(&vec![1.0; v])),
            ("score_pairm_mu".into(), StDtype::F32, vec![h], f32_bytes(&vec![0.0; h])),
            ("score_pairm_sd".into(), StDtype::F32, vec![h], f32_bytes(&vec![1.0; h])),
            ("score_pairm_mmu".into(), StDtype::F32, vec![4], f32_bytes(&vec![0.0; 4])),
            ("score_pairm_msd".into(), StDtype::F32, vec![4], f32_bytes(&vec![1.0; 4])),
            ("score_trim.skip.weight".into(), StDtype::F32, vec![4, 5], f32_bytes(&det_vec(20, 26, 0.2))),
            ("score_trim.skip.bias".into(), StDtype::F32, vec![4], f32_bytes(&vec![0.0; 4])),
            ("score_trim.mlp.0.weight".into(), StDtype::F32, vec![8, 5], f32_bytes(&det_vec(40, 27, 0.2))),
            ("score_trim.mlp.0.bias".into(), StDtype::F32, vec![8], f32_bytes(&vec![0.0; 8])),
            ("score_trim.mlp.2.weight".into(), StDtype::F32, vec![4, 8], f32_bytes(&det_vec(32, 28, 0.2))),
            ("score_trim.mlp.2.bias".into(), StDtype::F32, vec![4], f32_bytes(&vec![0.0; 4])),
            ("score_trim_on".into(), StDtype::F32, vec![1], f32_bytes(&[1.0])),
            ("score_trim_rr_mu".into(), StDtype::F32, vec![1], f32_bytes(&[0.5])),
            ("score_trim_rr_sd".into(), StDtype::F32, vec![1], f32_bytes(&[0.25])),
            ("score_trim_tilt".into(), StDtype::F32, vec![1], f32_bytes(&[0.1])),
        ];
        let push_mlp_ln = |ts: &mut Vec<(String, StDtype, Vec<usize>, Vec<u8>)>, pfx: &str, id: usize, hd_d: usize, od: usize, seed: u32| {
            ts.push((format!("{pfx}.0.weight"), StDtype::F32, vec![id], f32_bytes(&vec![1.0; id])));
            ts.push((format!("{pfx}.0.bias"), StDtype::F32, vec![id], f32_bytes(&vec![0.0; id])));
            ts.push((format!("{pfx}.1.weight"), StDtype::F32, vec![hd_d, id], f32_bytes(&det_vec(hd_d * id, seed, 0.15))));
            ts.push((format!("{pfx}.1.bias"), StDtype::F32, vec![hd_d], f32_bytes(&vec![0.0; hd_d])));
            ts.push((format!("{pfx}.3.weight"), StDtype::F32, vec![od, hd_d], f32_bytes(&det_vec(od * hd_d, seed + 1, 0.15))));
            ts.push((format!("{pfx}.3.bias"), StDtype::F32, vec![od], f32_bytes(&vec![0.0; od])));
        };
        push_mlp_ln(&mut ts, "choice_pair", 3 * h, h, 1, 100);
        push_mlp_ln(&mut ts, "route_attr", h, h, 20, 110);
        push_mlp_ln(&mut ts, "route_pair", 3 * h, h, 1, 120);
        push_mlp_ln(&mut ts, "noul_pairm", 3 * h, 256, 1, 130);
        push_mlp_ln(&mut ts, "noul_pairm_x.j", 8 + 3 * 64 + 1, 128, 1, 140);
        push_mlp_ln(&mut ts, "noul_pairm_x.neg", 2 * h, 64, 1, 150);
        push_mlp_ln(&mut ts, "noul_well", 5 * h + 8, 256, 1, 160);
        push_mlp_ln(&mut ts, "score_pairm.ctx", 5 * h, 256, 128, 170);
        push_mlp_ln(&mut ts, "score_pairm.rung", 3 * h, 256, 128, 180);
        write_st(&td.path().join("model.safetensors"), ts);

        // Build tiny 1-layer DeBERTa ns_enc.safetensors + uns_head
        let (nv, nh_d, nf_d) = (8usize, 8usize, 16usize);
        let mut ns_ts = vec![
            ("ns_enc.deberta.embeddings.word_embeddings.weight".into(), StDtype::F32, vec![nv, nh_d], f32_bytes(&det_vec(nv * nh_d, 1, 0.3))),
            ("ns_enc.deberta.embeddings.LayerNorm.weight".into(), StDtype::F32, vec![nh_d], f32_bytes(&vec![1.0; nh_d])),
            ("ns_enc.deberta.embeddings.LayerNorm.bias".into(), StDtype::F32, vec![nh_d], f32_bytes(&vec![0.0; nh_d])),
            ("ns_enc.deberta.encoder.rel_embeddings.weight".into(), StDtype::F32, vec![8, nh_d], f32_bytes(&det_vec(8 * nh_d, 2, 0.2))),
            ("ns_enc.deberta.encoder.LayerNorm.weight".into(), StDtype::F32, vec![nh_d], f32_bytes(&vec![1.0; nh_d])),
            ("ns_enc.deberta.encoder.LayerNorm.bias".into(), StDtype::F32, vec![nh_d], f32_bytes(&vec![0.0; nh_d])),
            ("ns_enc.pooler.dense.weight".into(), StDtype::F32, vec![nh_d, nh_d], f32_bytes(&det_vec(nh_d * nh_d, 3, 0.2))),
            ("ns_enc.pooler.dense.bias".into(), StDtype::F32, vec![nh_d], f32_bytes(&vec![0.0; nh_d])),
            ("ns_enc.classifier.weight".into(), StDtype::F32, vec![1, nh_d], f32_bytes(&det_vec(nh_d, 4, 0.2))),
            ("ns_enc.classifier.bias".into(), StDtype::F32, vec![1], f32_bytes(&[0.05])),
            ("uns_head.use_pool".into(), StDtype::F32, vec![1], f32_bytes(&[1.0])),
            ("uns_head.mu".into(), StDtype::F32, vec![nh_d], f32_bytes(&vec![0.0; nh_d])),
            ("uns_head.sd".into(), StDtype::F32, vec![nh_d], f32_bytes(&vec![1.0; nh_d])),
            ("uns_head.proj.weight".into(), StDtype::F32, vec![4, nh_d], f32_bytes(&det_vec(4 * nh_d, 5, 0.2))),
            ("uns_head.proj.bias".into(), StDtype::F32, vec![4], f32_bytes(&vec![0.0; 4])),
            ("uns_head.mlp.0.weight".into(), StDtype::F32, vec![6, 4 + 2 + 8], f32_bytes(&det_vec(6 * 14, 6, 0.2))),
            ("uns_head.mlp.0.bias".into(), StDtype::F32, vec![6], f32_bytes(&vec![0.0; 6])),
            ("uns_head.mlp.2.weight".into(), StDtype::F32, vec![5, 6], f32_bytes(&det_vec(30, 7, 0.2))),
            ("uns_head.mlp.2.bias".into(), StDtype::F32, vec![5], f32_bytes(&vec![0.0; 5])),
        ];
        let lp = "ns_enc.deberta.encoder.layer.0";
        for (nm, od, id, k) in [
            ("attention.self.query_proj", nh_d, nh_d, 0),
            ("attention.self.key_proj", nh_d, nh_d, 1),
            ("attention.self.value_proj", nh_d, nh_d, 2),
            ("attention.output.dense", nh_d, nh_d, 3),
            ("intermediate.dense", nf_d, nh_d, 4),
            ("output.dense", nh_d, nf_d, 5),
        ] {
            ns_ts.push((format!("{lp}.{nm}.weight"), StDtype::F32, vec![od, id], f32_bytes(&det_vec(od * id, 30 + k, 0.2))));
            ns_ts.push((format!("{lp}.{nm}.bias"), StDtype::F32, vec![od], f32_bytes(&vec![0.0; od])));
        }
        for nm in ["attention.output.LayerNorm", "output.LayerNorm"] {
            ns_ts.push((format!("{lp}.{nm}.weight"), StDtype::F32, vec![nh_d], f32_bytes(&vec![1.0; nh_d])));
            ns_ts.push((format!("{lp}.{nm}.bias"), StDtype::F32, vec![nh_d], f32_bytes(&vec![0.0; nh_d])));
        }
        write_st(&td.path().join("ns_enc.safetensors"), ns_ts);
        std::fs::create_dir_all(td.path().join("ns_enc")).unwrap();
        std::fs::write(
            td.path().join("ns_enc/config.json"),
            serde_json::to_string_pretty(&json!({
                "hidden_size": nh_d,
                "num_hidden_layers": 1,
                "num_attention_heads": 2,
                "intermediate_size": nf_d,
                "vocab_size": nv,
                "layer_norm_eps": 1e-7,
                "max_position_embeddings": 16,
                "max_relative_positions": -1,
                "position_buckets": 4,
                "relative_attention": true,
                "share_att_key": true,
                "norm_rel_ebd": "layer_norm",
                "pos_att_type": "p2c|c2p",
                "num_labels": 1
            }))
            .unwrap(),
        )
        .unwrap();

        std::fs::create_dir_all(td.path().join("profiles")).unwrap();
        std::fs::write(
            td.path().join("profiles/triggers.json"),
            serde_json::to_string_pretty(&json!({"version": "v2.0.0", "outage": ["SIGSEGV"], "calm": []})).unwrap(),
        )
        .unwrap();
        std::fs::write(
            td.path().join("profiles/route_profile.json"),
            serde_json::to_string_pretty(&json!({
                "task_attributes": {
                    "domain_to_kind": {
                        "code": ["build"], "systems_infra": ["build"], "math_science": ["plan"],
                        "writing": ["build"], "review_audit": ["plan"], "research": ["plan"], "chat_admin": ["build"]
                    }
                },
                "entries": [
                    {"id": "fast-a", "aliases": ["fast"], "weight": 1.0, "bands": ["light", "standard"], "routed_in_v2": true, "strengths": {"build": 9.0, "plan": 4.0}, "cost": {"cost_out": 1.0}, "gloss": "Fast."},
                    {"id": "deep-b", "aliases": ["deep"], "weight": 1.0, "bands": ["heavy"], "routed_in_v2": true, "strengths": {"build": 8.0, "plan": 9.5}, "cost": {"cost_out": 10.0}, "gloss": "Deep."}
                ],
                "aliases": {"map": {"fast": "fast-a", "deep": "deep-b"}}
            }))
            .unwrap(),
        )
        .unwrap();

        let mut dt_custom = DefaultTemps::default();
        dt_custom.urgency = 0.45;
        let mut bcfg = BundleConfig {
            format: "nano-v2-safetensors".into(),
            model_name: None,
            format_version: 1,
            trunk: TrunkConfig {
                vocab_size: v,
                hidden_size: h,
                n_layers: nl,
                n_heads: nh,
                head_dim: hd,
                intermediate_size: ffn,
                rms_eps: 1e-5,
                max_seq: 64,
                rope_theta: 10000.0,
                dtype: "bfloat16".into(),
                n_kv_heads: None,
                qk_norm: false,
            },
            gemma4: None,
            loop_cfg: None,
            active_heads: vec![
                "choice_head".into(), "choice_pair".into(), "which_tool".into(),
                "route_attr".into(), "route_pair".into(), "noul_pairm".into(),
                "noul_well".into(), "score_pairm".into(), "score_trim".into(),
                "ns_enc".into(), "uns_head".into(),
            ],
            default_temps: dt_custom,
            score_trim_tilt: None,
            noul_room_neg_gate: None,
            weights: WeightsConfig { model: "model.safetensors".into(), ns_enc: Some("ns_enc.safetensors".into()) },
            ns_enc: Some(super::bundle::NsEncMeta {
                config_path: "ns_enc/config.json".into(),
                num_labels: 1,
                max_len: 32,
                tpl: "{ask}".into(),
            }),
            uns: Some(UnsMeta {
                asks: vec!["q1".into(), "q2".into()],
                d: nh_d,
                nf: 8,
                proj: 4,
                hidden: 6,
                temp: None, // MEDIUM-2: None falls back to default_temps.urgency (0.45)
                pool: true,
            }),
            rh: None,
            tokenizers: TokenizersConfig {
                trunk: Some("tokenizers/trunk".into()),
                ns_enc: Some("tokenizers/ns_enc".into()),
            },
            profiles: ProfilesConfig {
                route_profile: Some("profiles/route_profile.json".into()),
                triggers: Some("profiles/triggers.json".into()),
            },
        };
        std::fs::write(td.path().join("config.json"), serde_json::to_string_pretty(&bcfg).unwrap()).unwrap();

        // MEDIUM-2: invalid uns.temp fails validation
        let mut bad_uns_cfg = bcfg.clone();
        bad_uns_cfg.uns.as_mut().unwrap().temp = Some(0.0);
        assert!(bad_uns_cfg.validate().is_err());
        bad_uns_cfg.uns.as_mut().unwrap().temp = Some(-0.5);
        assert!(bad_uns_cfg.validate().is_err());
        bad_uns_cfg.uns.as_mut().unwrap().temp = Some(f64::NAN);
        assert!(bad_uns_cfg.validate().is_err());

        // 1) Full engine (ns_organ ON, room_neg_gate auto-ON)
        let mut eng = NanoEngine::open(CpuDevice::<f32>::new(), td.path(), EngineOptions::default()).unwrap();
        assert!(eng.room_neg_gate);
        assert_eq!(eng.health("cpu", 4)["ns_organ"], "on");
        assert_eq!(eng.health("cpu", 4)["form"], "nano");
        assert_eq!(eng.health("cpu", 4)["loop_passes"], 1);
        assert_eq!(eng.health("cpu", 4)["model"], "nano-v2");

        // v2.0 bundle with no loop config must refuse loop_passes > 1
        let mut opts_bad_loop = EngineOptions::default();
        opts_bad_loop.loop_passes = Some(2);
        assert!(NanoEngine::open(CpuDevice::<f32>::new(), td.path(), opts_bad_loop).is_err());

        // MEDIUM-3: invalid req.temps fails closed even when questions is empty
        let bad_temps_req: AdviseRequest = serde_json::from_value(json!({
            "state": "hello",
            "questions": {},
            "temps": {"choice": 0.0}
        })).unwrap();
        assert!(eng.decide(&bad_temps_req).is_err());
        let bad_custom_temp: AdviseRequest = serde_json::from_value(json!({
            "state": "hello",
            "questions": {},
            "temps": {"extra_organ": -1.0}
        })).unwrap();
        assert!(eng.decide(&bad_custom_temp).is_err());

        let req: AdviseRequest = serde_json::from_value(json!({
            "state": "Task kind: build. hello world",
            "questions": {
                "c": {"type": "choice", "ask": "Pick?", "criteria": {"act": "go", "stop": "halt"}},
                "wt": {"type": "choice", "ask": "Which tool does this breath want?", "criteria": {"look": "read", "make": "write"}},
                "route_model": {"type": "choice", "ask": "Which model should take this task?", "criteria": {"fast": "Fast.", "deep": "Deep."}},
                "ns": {"type": "noul", "ask": "Is queue stalled?"},
                "u": {"type": "score", "ask": "How time-sensitive is this?", "criteria": ["Whenever", "This week", "Today", "Within the hour", "Now"], "facts": {"held_s": 120}},
                "s": {"type": "score", "ask": "How well does Row 0 answer the ask?", "criteria": ["not at all", "a thread", "it answers part", "it answers the ask"], "rerank": 0.8}
            }
        })).unwrap();
        let resp = eng.advise(&req).unwrap();
        assert_eq!(resp.answers.len(), 6);
        assert_eq!(resp.answers["c"]["temperature_by"], "seat");
        assert_eq!(resp.answers["route_model"]["temperature"], 1.0);
        assert_eq!(resp.answers["ns"]["temperature"], 1.0);
        // MEDIUM-2: uns.temp=None fell back cleanly to default_temps.urgency (0.45)!
        assert_eq!(resp.answers["u"]["temperature"], 0.45);
        assert_eq!(resp.answers["s"]["temperature"], 0.23);
        assert!(resp.answers["ns"]["why"].as_str().unwrap().contains("closed head"));

        // Outage trigger bypasses urgency head -> score_pairm temperature (0.23)
        let outage_req: AdviseRequest = serde_json::from_value(json!({
            "state": "Worker hit SIGSEGV",
            "questions": {
                "u": {"type": "score", "ask": "How time-sensitive is this?", "criteria": ["Whenever", "This week", "Today", "Within the hour", "Now"]}
            }
        })).unwrap();
        let outage_resp = eng.decide(&outage_req).unwrap();
        assert_eq!(outage_resp.answers["u"]["temperature"], 0.23);

        // 2) HIGH-1: --no-ns-organ mode works cleanly EVEN WHEN ns_enc.safetensors, ns_enc/config.json,
        //    and tokenizers/ns_enc are deleted from disk AND config.json still lists ns_enc/uns/rh!
        let mut rh_reads = BTreeMap::new();
        rh_reads.insert("bar_test".into(), ReadHeadMeta { d: nh_d, hidden: 4, ask: None });
        bcfg.rh = Some(RhMeta { reads: rh_reads });
        std::fs::write(td.path().join("config.json"), serde_json::to_string_pretty(&bcfg).unwrap()).unwrap();
        std::fs::remove_file(td.path().join("ns_enc.safetensors")).unwrap();
        std::fs::remove_dir_all(td.path().join("ns_enc")).unwrap();
        std::fs::remove_dir_all(td.path().join("tokenizers/ns_enc")).unwrap();

        // Default load_ns_organ=true MUST fail when ns_enc.safetensors is gone
        assert!(NanoEngine::open(CpuDevice::<f32>::new(), td.path(), EngineOptions::default()).is_err());

        // load_ns_organ=false MUST succeed cleanly without touching ns_enc files or loading uns/read heads!
        let mut no_ns_opts = EngineOptions::default();
        no_ns_opts.load_ns_organ = false;
        let mut eng_no_ns = NanoEngine::open(CpuDevice::<f32>::new(), td.path(), no_ns_opts).unwrap();
        assert_eq!(eng_no_ns.health("cpu", 1)["ns_organ"], "off");
        assert!(eng_no_ns.heads.uns_head.is_none());
        assert!(eng_no_ns.heads.read_heads.is_empty());
        let n_req: AdviseRequest = serde_json::from_value(json!({
            "state": "hello world",
            "questions": {"n": {"type": "noul", "ask": "ready?"}}
        })).unwrap();
        let n_resp = eng_no_ns.decide(&n_req).unwrap();
        assert_eq!(n_resp.answers["n"]["temperature"], 0.95);
    }

    /// Live 36/36 golden canary parity test against a real Nano v2 safetensors bundle.
    /// Run with `NANO_PARITY_BUNDLE=<dir> NANO_PARITY_DEVICE=metal cargo test --lib nano::infer::tests::live_golden_canary_36_parity_on_device -- --ignored --nocapture`.
    #[test]
    #[ignore = "requires NANO_PARITY_BUNDLE containing the Python reference"]
    fn live_golden_canary_36_parity_on_device() {
        use super::engine::{AdviseRequest, EngineOptions, NanoEngine};
        use std::time::Instant;

        let bdir = std::env::var("NANO_PARITY_BUNDLE").expect("set NANO_PARITY_BUNDLE");
        let golden_path = std::env::var("NANO_PARITY_GOLDEN")
            .map(std::path::PathBuf::from)
            .unwrap_or_else(|_| Path::new(&bdir).join("the Python reference"));
        let raw = std::fs::read_to_string(&golden_path).unwrap();
        let rows: Vec<serde_json::Value> = raw
            .lines()
            .filter(|l| !l.trim().is_empty())
            .skip(1) // skip header line
            .map(|l| serde_json::from_str(l).unwrap())
            .collect();
        assert_eq!(rows.len(), 36, "expected 36 golden canary bodies");

        let max_tol: f64 = std::env::var("NANO_PARITY_TOL")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(0.02);

        fn extract_probs(a: &serde_json::Value) -> Vec<f64> {
            if let Some(p) = a.get("p") {
                if let Some(obj) = p.as_object() {
                    let mut ks: Vec<&String> = obj.keys().collect();
                    ks.sort();
                    return ks.into_iter().map(|k| obj[k].as_f64().unwrap()).collect();
                }
                if let Some(arr) = p.as_array() {
                    return arr.iter().map(|v| v.as_f64().unwrap()).collect();
                }
            }
            if let Some(n) = a.get("noul").and_then(|v| v.as_f64()) {
                return vec![n];
            }
            Vec::new()
        }

        fn categorical(a: &serde_json::Value) -> String {
            let t = a.get("type").and_then(|v| v.as_str()).unwrap_or("");
            match t {
                "noul" => format!("noul:{}", a.get("noul").and_then(|v| v.as_f64()).unwrap_or(0.0) >= 0.5),
                "score" => format!("score:{}", a.get("bin").and_then(|v| v.as_u64()).unwrap_or(99)),
                "choice" => format!("choice:{}", a.get("choice").and_then(|v| v.as_str()).unwrap_or("")),
                other => format!("{other}:{a}"),
            }
        }

        fn run_canary<D: Device>(dev: D, bdir: &str, rows: &[serde_json::Value], max_tol: f64) {
            let t_load = Instant::now();
            let mut eng = NanoEngine::open(dev, bdir, EngineOptions::default()).unwrap();
            let load_ms = t_load.elapsed().as_secs_f64() * 1000.0;

            let t0 = Instant::now();
            let mut total_q = 0usize;
            let mut exact_picks = 0usize;
            let mut route_total = 0usize;
            let mut route_match = 0usize;
            let mut worst_dp = 0.0f64;
            let mut worst_tag = String::new();
            let mut temp_mismatches = 0usize;
            let mut pick_mismatches: Vec<String> = Vec::new();
            let mut drift_over_tol: Vec<String> = Vec::new();

            for row in rows {
                let tag = row["tag"].as_str().unwrap_or("");
                let path = row["path"].as_str().unwrap_or("/v1/decide");
                let req: AdviseRequest = serde_json::from_value(row["body"].clone()).unwrap();
                let resp = if path.ends_with("/advise") {
                    eng.advise(&req).unwrap()
                } else {
                    eng.decide(&req).unwrap()
                };
                let g_ans = row["answers"].as_object().unwrap();
                for (qid, g) in g_ans {
                    total_q += 1;
                    let s = resp.answers.get(qid).unwrap_or_else(|| panic!("missing answer {qid} on {tag}"));
                    assert_eq!(g["type"], s["type"], "type mismatch on {tag}.{qid}");
                    if g.get("temperature") != s.get("temperature") || g.get("temperature_by") != s.get("temperature_by") {
                        temp_mismatches += 1;
                        println!("  TEMP MISMATCH {tag}.{qid}: golden=({:?},{:?}) got=({:?},{:?})",
                            g.get("temperature"), g.get("temperature_by"), s.get("temperature"), s.get("temperature_by"));
                    }
                    let gp = extract_probs(g);
                    let sp = extract_probs(s);
                    assert_eq!(gp.len(), sp.len(), "prob len mismatch on {tag}.{qid}");
                    let dp = gp.iter().zip(sp.iter()).map(|(x, y)| (x - y).abs()).fold(0.0f64, f64::max);
                    if dp > worst_dp {
                        worst_dp = dp;
                        worst_tag = format!("{tag}.{qid}");
                    }
                    if dp > max_tol {
                        drift_over_tol.push(format!("{tag}.{qid}: dp={dp:.6}"));
                    }
                    let gc = categorical(g);
                    let sc = categorical(s);
                    if gc == sc {
                        exact_picks += 1;
                    } else {
                        pick_mismatches.push(format!("{tag}.{qid}: golden={gc} got={sc} dp={dp:.6}"));
                    }
                    if qid == "route_model" {
                        route_total += 1;
                        if gc == sc {
                            route_match += 1;
                        }
                    }
                    if path.ends_with("/advise") {
                        assert!(s.get("why").and_then(|v| v.as_str()).is_some(), "missing why on /v1/advise {tag}.{qid}");
                    }
                }
            }
            let elapsed_s = t0.elapsed().as_secs_f64();
            println!(
                "GOLDEN_CANARY_36 bodies={} questions={}/{} picks_match={}/{} route_model={}/{} temp_mismatches={} max_dp={:.6} (at {}) load_ms={:.1} run_s={:.2}",
                rows.len(),
                total_q,
                total_q,
                exact_picks,
                total_q,
                route_match,
                route_total,
                temp_mismatches,
                worst_dp,
                worst_tag,
                load_ms,
                elapsed_s,
            );
            for m in &pick_mismatches {
                println!("  PICK_MISMATCH: {m}");
            }
            for d in &drift_over_tol {
                println!("  DRIFT_OVER_TOL: {d}");
            }
            assert_eq!(temp_mismatches, 0, "temperature stamp mismatches");
            assert!(pick_mismatches.is_empty(), "pick mismatches: {pick_mismatches:?}");
            assert_eq!(route_match, route_total, "route_model mismatches");
            assert!(worst_dp < max_tol, "worst |dp| {worst_dp:.6} >= tol {max_tol} (at {worst_tag})");
        }

        #[cfg(target_os = "macos")]
        let use_metal = std::env::var("NANO_PARITY_DEVICE").map(|v| v == "metal").unwrap_or(true);
        #[cfg(not(target_os = "macos"))]
        let use_metal = false;

        if use_metal {
            #[cfg(target_os = "macos")]
            {
                println!("Running 36/36 golden canary on Apple Metal (MetalDevice)...");
                run_canary(crate::metal::MetalDevice::new().unwrap(), &bdir, &rows, max_tol);
            }
        } else {
            println!("Running 36/36 golden canary on CPU (CpuDevice<f32>)...");
            run_canary(CpuDevice::<f32>::new(), &bdir, &rows, max_tol);
        }
    }

    #[test]
    fn nano_v3_loop_trunk_and_engine_parity_and_serve_passes() {
        use safetensors::Dtype;
        use serde_json::json;
        use super::engine::{AdviseRequest, EngineOptions, NanoEngine};
        use crate::core::{DType, Tape};
        use crate::nano::attr_body::BodyExport;
        use crate::nano::body::{Body, Ckpt};
        use crate::nano::loop_block::{encode_looped, LoopConfig, LoopParams};
        use crate::nano::loop_sit::{
            merge_into_model_safetensors, sit_loop_seq, LoopHeadKind, LoopPick, LoopSeqExport,
            LoopSitCfg, SeqRow,
        };
        use crate::nano::lora::Pool;
        use crate::nano::rope::{Dtype as RopeDtype, Tables};
        use crate::nano::tensors;

        let td = tempfile::tempdir().unwrap();
        let (v, h, nl, nh, hd, ffn) = (24usize, 16usize, 4usize, 2usize, 8usize, 32usize);
        let mut raw: Vec<(String, Dtype, Vec<usize>, Vec<u8>)> = Vec::new();
        let push_bf16 = |dst: &mut Vec<(String, Dtype, Vec<usize>, Vec<u8>)>, name: &str, sh: &[usize], seed: u32| {
            let n: usize = sh.iter().product();
            let vals = det_vec(n, seed, 0.2);
            dst.push((name.to_string(), Dtype::BF16, sh.to_vec(), bf16_bytes(&vals)));
        };
        let push_f32 = |dst: &mut Vec<(String, Dtype, Vec<usize>, Vec<u8>)>, name: &str, sh: &[usize], vals: &[f32]| {
            dst.push((name.to_string(), Dtype::F32, sh.to_vec(), f32_bytes(vals)));
        };
        push_bf16(&mut raw, "embed.weight", &[v, h], 11);
        for i in 0..nl {
            let s = (i as u32 + 1) * 100;
            push_f32(&mut raw, &format!("blocks.{i}.attn_norm.weight"), &[h], &vec![1.0; h]);
            push_bf16(&mut raw, &format!("blocks.{i}.qkv.weight"), &[3 * h, h], s + 1);
            push_bf16(&mut raw, &format!("blocks.{i}.o.weight"), &[h, h], s + 2);
            push_f32(&mut raw, &format!("blocks.{i}.mlp_norm.weight"), &[h], &vec![1.0; h]);
            push_bf16(&mut raw, &format!("blocks.{i}.gate.weight"), &[ffn, h], s + 3);
            push_bf16(&mut raw, &format!("blocks.{i}.up.weight"), &[ffn, h], s + 4);
            push_bf16(&mut raw, &format!("blocks.{i}.down.weight"), &[h, ffn], s + 5);
        }
        push_f32(&mut raw, "final_norm.weight", &[h], &vec![1.0; h]);
        push_f32(&mut raw, "choice_head.weight", &[1, h], &det_vec(h, 501, 0.1));
        push_f32(&mut raw, "choice_head.bias", &[1], &[0.0]);
        // Minimal required core head tensors for NanoHeads::load
        push_f32(&mut raw, "noul_pairm_mu", &[h], &vec![0.0; h]);
        push_f32(&mut raw, "noul_pairm_sd", &[h], &vec![1.0; h]);
        push_f32(&mut raw, "noul_pairm_temp", &[1], &[1.0]);
        push_f32(&mut raw, "noul_pairm_mmu", &[8], &vec![0.0; 8]);
        push_f32(&mut raw, "noul_pairm_msd", &[8], &vec![1.0; 8]);
        push_f32(&mut raw, "noul_pairm_idf", &[v], &vec![1.0; v]);
        push_f32(&mut raw, "noul_pairm_x.qatt.weight", &[1, h], &vec![0.1; h]);
        push_f32(&mut raw, "noul_pairm_x.qatt.bias", &[1], &[0.0]);
        push_f32(&mut raw, "noul_pairm_x.qproj.weight", &[64, h], &vec![0.05; 64 * h]);
        push_f32(&mut raw, "noul_pairm_x.qproj.bias", &[64], &vec![0.0; 64]);
        push_f32(&mut raw, "noul_pairm_x.sproj.weight", &[64, h], &vec![0.05; 64 * h]);
        push_f32(&mut raw, "noul_pairm_x.sproj.bias", &[64], &vec![0.0; 64]);
        push_f32(&mut raw, "noul_pairm_x.aproj.weight", &[64, h], &vec![0.05; 64 * h]);
        push_f32(&mut raw, "noul_pairm_x.aproj.bias", &[64], &vec![0.0; 64]);
        push_f32(&mut raw, "score_pairm.match.0.weight", &[64, 4], &vec![0.05; 64 * 4]);
        push_f32(&mut raw, "score_pairm.match.0.bias", &[64], &vec![0.0; 64]);
        push_f32(&mut raw, "score_pairm.match.2.weight", &[128, 64], &vec![0.05; 128 * 64]);
        push_f32(&mut raw, "score_pairm.match.2.bias", &[128], &vec![0.0; 128]);
        push_f32(&mut raw, "score_pairm_idf", &[v], &vec![1.0; v]);
        push_f32(&mut raw, "score_pairm_mu", &[h], &vec![0.0; h]);
        push_f32(&mut raw, "score_pairm_sd", &[h], &vec![1.0; h]);
        push_f32(&mut raw, "score_pairm_mmu", &[4], &vec![0.0; 4]);
        push_f32(&mut raw, "score_pairm_msd", &[4], &vec![1.0; 4]);
        let push_mlp = |dst: &mut Vec<(String, Dtype, Vec<usize>, Vec<u8>)>, pfx: &str, id: usize, hd_d: usize, od: usize| {
            push_f32(dst, &format!("{pfx}.0.weight"), &[id], &vec![1.0; id]);
            push_f32(dst, &format!("{pfx}.0.bias"), &[id], &vec![0.0; id]);
            push_f32(dst, &format!("{pfx}.1.weight"), &[hd_d, id], &vec![0.05; hd_d * id]);
            push_f32(dst, &format!("{pfx}.1.bias"), &[hd_d], &vec![0.0; hd_d]);
            push_f32(dst, &format!("{pfx}.3.weight"), &[od, hd_d], &vec![0.05; od * hd_d]);
            push_f32(dst, &format!("{pfx}.3.bias"), &[od], &vec![0.0; od]);
        };
        push_mlp(&mut raw, "noul_pairm", 3 * h, 256, 1);
        push_mlp(&mut raw, "noul_pairm_x.j", 8 + 3 * 64 + 1, 128, 1);
        push_mlp(&mut raw, "noul_pairm_x.neg", 2 * h, 64, 1);
        push_mlp(&mut raw, "score_pairm.ctx", 5 * h, 256, 128);
        push_mlp(&mut raw, "score_pairm.rung", 3 * h, 256, 128);
        let views: Vec<(String, TensorView<'_>)> = raw
            .iter()
            .map(|(k, dt, sh, b)| (k.clone(), TensorView::new(*dt, sh.clone(), b).unwrap()))
            .collect();
        let base_model = td.path().join("base.safetensors");
        std::fs::write(&base_model, safetensors::serialize(views, None).unwrap()).unwrap();

        let base_t64 = tensors::read(&base_model).unwrap();
        let trunk_cfg = TrunkConfig {
            vocab_size: v,
            hidden_size: h,
            n_layers: nl,
            n_heads: nh,
            head_dim: hd,
            intermediate_size: ffn,
            rms_eps: 1e-5,
            max_seq: 32,
            rope_theta: 10000.0,
            dtype: "bfloat16".into(),
            n_kv_heads: None,
            qk_norm: false,
        };
        let body_cfg = trunk_cfg.to_body_cfg();
        let lc = LoopConfig {
            prelude_layers: 1,
            loop_end_layer: 3,
            max_passes: 6,
            default_passes: 2,
            rank: 4,
            alpha: 8.0,
            global_bridge: true,
            bridge_rank: 6,
            control_single_pass: false,
        };
        let ex = LoopSeqExport {
            body: BodyExport { cfg: body_cfg.clone(), weights: base_t64, pool: Pool::Mean },
            n_classes: 2,
            rows: vec![
                SeqRow { id: "a".into(), ids: vec![1, 2, 3, 4], y: 1.0, probs: None, row_w: 1.0, fit: true },
                SeqRow { id: "b".into(), ids: vec![5, 6, 7, 8], y: 0.0, probs: None, row_w: 1.0, fit: true },
                SeqRow { id: "c".into(), ids: vec![2, 4, 6, 8], y: 1.0, probs: None, row_w: 1.0, fit: false },
            ],
            mu: None,
            sd: None,
            keep_head: None,
            meta: json!({}),
        };
        let mut sit_cfg = LoopSitCfg {
            head: LoopHeadKind::Binary,
            loop_cfg: lc.clone(),
            train_passes: 3,
            kl_w: 0.05,
            head_hidden: 8,
            head_prefix: "ns_loop_head".into(),
            epochs: 4,
            accumulate: 1,
            drop: 0.0,
            seed: 5,
            pick: LoopPick::Last,
            ..LoopSitCfg::default()
        };
        sit_cfg.step.lr = 5e-2;
        let sat = sit_loop_seq(CpuDevice::<f32>::new(), &ex, &sit_cfg, None, &mut |_| {}).unwrap();
        let merged_model = td.path().join("model.safetensors");
        merge_into_model_safetensors(&base_model, &sat, &merged_model).unwrap();

        let vocab_owned: Vec<String> = (0..v).map(|i| if i == 0 { "[UNK]".to_string() } else { format!("tok{i}") }).collect();
        let vocab_refs: Vec<&str> = vocab_owned.iter().map(|s| s.as_str()).collect();
        write_wordlevel_tokenizer(&td.path().join("tokenizers/trunk"), &vocab_refs);
        let bcfg = BundleConfig {
            format: "nano-v3-safetensors".into(),
            model_name: Some("nano-v3-loop-test".into()),
            format_version: 1,
            trunk: trunk_cfg,
            gemma4: None,
            loop_cfg: Some(lc.clone()),
            active_heads: vec!["choice_head".into()],
            default_temps: DefaultTemps::default(),
            score_trim_tilt: None,
            noul_room_neg_gate: None,
            weights: WeightsConfig { model: "model.safetensors".into(), ns_enc: None },
            ns_enc: None,
            uns: None,
            rh: None,
            tokenizers: TokenizersConfig { trunk: Some("tokenizers/trunk".into()), ns_enc: None },
            profiles: ProfilesConfig::default(),
        };
        std::fs::write(td.path().join("config.json"), serde_json::to_string_pretty(&bcfg).unwrap()).unwrap();

        let bundle = NanoBundle::open_with_options(td.path(), false).unwrap();
        let mut ctx = InferCtx::new(CpuDevice::<f32>::new());
        let trunk = TrunkInfer::load(&mut ctx, &bundle).unwrap();
        assert!(trunk.has_loop());

        let merged_t64 = tensors::read(&merged_model).unwrap();
        let mut tape = Tape::new(CpuDevice::<f32>::new());
        let body = Body::load(&mut tape, body_cfg.clone(), &merged_t64, "", DType::F32, false).unwrap();
        let lp = LoopParams::load(&mut tape, &body_cfg, lc, &merged_t64, "", false).unwrap();
        let tables = Tables::new(32, hd, 10000.0, RopeDtype::F32);
        let ids = [1u32, 3, 5, 7, 9];

        // K=1 must stay bit-close to bare Nano v2.0 Body::encode even AFTER loop training
        let bare_t = body.encode(&mut tape, &ids, &tables, "bare").unwrap();
        let bare_ref = tape.read(&bare_t).unwrap();
        tape.end_step().unwrap();
        let inf_k1 = trunk.encode_ids_with_passes(&mut ctx, &bundle.model, &ids, AdapterMode::None, 1).unwrap();
        let max_k1_vs_bare = bare_ref.iter().zip(&inf_k1).map(|(&a, &b)| (a as f32 - b).abs()).fold(0.0f32, f32::max);
        assert!(max_k1_vs_bare < 1e-5, "K=1 infer vs bare body drift: {max_k1_vs_bare:e}");

        // K=2..=6 must match Tape encode_looped closely AND move away from K=1
        let mut prev_inf = inf_k1;
        for passes in [2usize, 3, 4, 5, 6] {
            let tape_out = encode_looped(&mut tape, &body, &lp, &ids, &tables, "cmp", passes, &[passes], false, Ckpt::OFF).unwrap();
            let tape_v = tape.read(&tape_out.pass_outs[0].1).unwrap();
            tape.end_step().unwrap();
            let inf_v = trunk.encode_ids_with_passes(&mut ctx, &bundle.model, &ids, AdapterMode::None, passes).unwrap();
            let max_d = tape_v.iter().zip(&inf_v).map(|(&a, &b)| (a as f32 - b).abs()).fold(0.0f32, f32::max);
            assert!(max_d < 1e-4, "TrunkInfer vs Tape loop parity failed at K={passes}: max_d={max_d:e}");
            let delta_vs_prev = prev_inf.iter().zip(&inf_v).map(|(&a, &b)| (a - b).abs()).fold(0.0f32, f32::max);
            assert!(delta_vs_prev > 1e-6, "K={passes} produced identical output to K-1 despite trained gates");
            prev_inf = inf_v;
        }

        // Verify NanoEngine respects --loop-passes 1..=6 and reports loop_passes + latency_ms
        for p in [1usize, 2, 3, 4, 5, 6] {
            let mut opts = EngineOptions::default();
            opts.load_ns_organ = false;
            opts.loop_passes = Some(p);
            let mut eng = NanoEngine::open(CpuDevice::<f32>::new(), td.path(), opts).unwrap();
            assert_eq!(eng.health("cpu", 1)["loop_passes"], p);
            assert_eq!(eng.health("cpu", 1)["loop_max_passes"], 6);
            let req: AdviseRequest = serde_json::from_value(json!({
                "state": "tok1 tok2 tok3",
                "questions": {"c": {"type": "choice", "ask": "pick?", "criteria": {"a": "opt a", "b": "opt b"}}}
            })).unwrap();
            let resp = eng.advise(&req).unwrap();
            assert!(resp.answers.contains_key("c"));
            assert_eq!(resp.usage.loop_passes, Some(p));
            assert!(resp.usage.latency_ms.unwrap() >= 0.0);
        }
        // Reject out-of-range loop_passes
        let mut opts_bad = EngineOptions::default();
        opts_bad.load_ns_organ = false;
        opts_bad.loop_passes = Some(7);
        assert!(NanoEngine::open(CpuDevice::<f32>::new(), td.path(), opts_bad).is_err());
    }

    #[test]
    fn test_shared_prefix_kv_batch_parity_cpu_and_metal() {
        use super::trunk::{longest_common_prefix_len, AdapterMode, TrunkInfer};

        assert_eq!(longest_common_prefix_len(&[]), 0);
        assert_eq!(longest_common_prefix_len(&[&[1, 2, 3]]), 3);
        assert_eq!(longest_common_prefix_len(&[&[1, 2, 3], &[1, 2, 4]]), 2);
        assert_eq!(longest_common_prefix_len(&[&[1, 2], &[3, 4]]), 0);
        assert_eq!(longest_common_prefix_len(&[&[5, 6, 7], &[5, 6, 7]]), 3);

        // Build a synthetic 2-layer trunk with both lora_well and lora_route active (dims >= 32 to hit Metal SIMD path too!)
        let td = tempfile::tempdir().unwrap();
        let (v, h, n_layers, n_heads, hd, ffn, r) = (64usize, 32usize, 2usize, 4usize, 8usize, 64usize, 4usize);
        let mut st_items: Vec<(String, StDtype, Vec<usize>, Vec<u8>)> = vec![
            ("embed.weight".into(), StDtype::F32, vec![v, h], f32_bytes(&det_vec(v * h, 10, 0.25))),
            ("final_norm.weight".into(), StDtype::F32, vec![h], f32_bytes(&vec![1.0f32; h])),
            ("choice_head.weight".into(), StDtype::F32, vec![1, h], f32_bytes(&det_vec(h, 11, 0.2))),
            ("lora_well_on".into(), StDtype::F32, vec![1], f32_bytes(&[1.0])),
            ("lora_route_on".into(), StDtype::F32, vec![1], f32_bytes(&[1.0])),
        ];
        for i in 0..n_layers {
            let s = (i as u32 + 1) * 100;
            st_items.push((format!("blocks.{i}.attn_norm.weight"), StDtype::F32, vec![h], f32_bytes(&vec![1.0f32; h])));
            st_items.push((format!("blocks.{i}.mlp_norm.weight"), StDtype::F32, vec![h], f32_bytes(&vec![1.0f32; h])));
            st_items.push((format!("blocks.{i}.qkv.weight"), StDtype::F32, vec![3 * h, h], f32_bytes(&det_vec(3 * h * h, s + 1, 0.12))));
            st_items.push((format!("blocks.{i}.o.weight"), StDtype::F32, vec![h, h], f32_bytes(&det_vec(h * h, s + 2, 0.12))));
            st_items.push((format!("blocks.{i}.gate.weight"), StDtype::F32, vec![ffn, h], f32_bytes(&det_vec(ffn * h, s + 3, 0.12))));
            st_items.push((format!("blocks.{i}.up.weight"), StDtype::F32, vec![ffn, h], f32_bytes(&det_vec(ffn * h, s + 4, 0.12))));
            st_items.push((format!("blocks.{i}.down.weight"), StDtype::F32, vec![h, ffn], f32_bytes(&det_vec(h * ffn, s + 5, 0.12))));
            for (pref, seed_off) in [("lora_well", 20u32), ("lora_route", 40u32)] {
                st_items.push((format!("{pref}.b{i}_qkv_A"), StDtype::F32, vec![r, h], f32_bytes(&det_vec(r * h, s + seed_off, 0.08))));
                st_items.push((format!("{pref}.b{i}_qkv_B"), StDtype::F32, vec![3 * h, r], f32_bytes(&det_vec(3 * h * r, s + seed_off + 1, 0.08))));
                st_items.push((format!("{pref}.b{i}_o_A"), StDtype::F32, vec![r, h], f32_bytes(&det_vec(r * h, s + seed_off + 2, 0.08))));
                st_items.push((format!("{pref}.b{i}_o_B"), StDtype::F32, vec![h, r], f32_bytes(&det_vec(h * r, s + seed_off + 3, 0.08))));
            }
        }
        write_st(&td.path().join("model.safetensors"), st_items);

        let vocab_owned: Vec<String> = (0..v).map(|i| if i == 0 { "[UNK]".to_string() } else { format!("w{i}") }).collect();
        let vocab_refs: Vec<&str> = vocab_owned.iter().map(|s| s.as_str()).collect();
        write_wordlevel_tokenizer(&td.path().join("tokenizers/trunk"), &vocab_refs);
        let bcfg = BundleConfig {
            format: "nano-v2-safetensors".into(),
            model_name: Some("nano-kv-test".into()),
            format_version: 1,
            trunk: TrunkConfig {
                vocab_size: v,
                hidden_size: h,
                n_layers,
                n_heads,
                head_dim: hd,
                intermediate_size: ffn,
                rms_eps: 1e-5,
                max_seq: 128,
                rope_theta: 10000.0,
                dtype: "float32".into(),
                n_kv_heads: None,
                qk_norm: false,
            },
            gemma4: None,
            loop_cfg: None,
            active_heads: vec!["choice_head".into()],
            default_temps: DefaultTemps::default(),
            score_trim_tilt: None,
            noul_room_neg_gate: None,
            weights: WeightsConfig { model: "model.safetensors".into(), ns_enc: None },
            ns_enc: None,
            uns: None,
            rh: None,
            tokenizers: TokenizersConfig { trunk: Some("tokenizers/trunk".into()), ns_enc: None },
            profiles: ProfilesConfig::default(),
        };
        std::fs::write(td.path().join("config.json"), serde_json::to_string_pretty(&bcfg).unwrap()).unwrap();
        let bundle = NanoBundle::open_with_options(td.path(), false).unwrap();

        // Shared 14-token prefix + variable-length suffixes (including T_s = 1, 3, 7, 12)
        let prefix: Vec<u32> = (1..=14).collect();
        let mut s0 = prefix.clone(); s0.extend_from_slice(&[20]);
        let mut s1 = prefix.clone(); s1.extend_from_slice(&[21, 22, 23]);
        let mut s2 = prefix.clone(); s2.extend_from_slice(&[24, 25, 26, 27, 28, 29, 30]);
        let mut s3 = prefix.clone(); s3.extend_from_slice(&[31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42]);
        let shared_seqs: Vec<&[u32]> = vec![&s0, &s1, &s2, &s3];

        // Edge case: exact prefix containment (s_short is exact prefix of s_long)
        let s_short: Vec<u32> = (1..=12).collect();
        let mut s_long = s_short.clone(); s_long.extend_from_slice(&[50, 51, 52]);
        let contained_seqs: Vec<&[u32]> = vec![&s_short, &s_long];

        // Edge case: T_p == 0 disjoint fallback
        let d0 = vec![2u32, 4, 6, 8, 10];
        let d1 = vec![3u32, 5, 7, 9, 11];
        let disjoint_seqs: Vec<&[u32]> = vec![&d0, &d1];

        fn verify_device<D: Device>(
            label: &str,
            dev: D,
            bundle: &NanoBundle,
            cases: &[(&str, &[&[u32]])],
        ) {
            let mut ctx = InferCtx::new(dev);
            let trunk = TrunkInfer::load(&mut ctx, bundle).unwrap();
            for mode in [AdapterMode::None, AdapterMode::Well, AdapterMode::Route] {
                for &(cname, seqs) in cases {
                    let batched = trunk
                        .encode_shared_prefix_batch(&mut ctx, &bundle.model, seqs, mode, 1)
                        .unwrap();
                    assert_eq!(batched.len(), seqs.len());
                    for (i, (&ids, (b_mean, b_last))) in seqs.iter().zip(&batched).enumerate() {
                        let (r_mean, r_last) = trunk
                            .encode_pooled_with_passes(&mut ctx, &bundle.model, ids, mode, 1)
                            .unwrap();
                        let dm = b_mean.iter().zip(&r_mean).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
                        let dl = b_last.iter().zip(&r_last).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
                        assert!(
                            dm < 1e-5 && dl < 1e-5,
                            "{label} {cname} {mode:?} seq[{i}] drift: mean={dm:e} last={dl:e}"
                        );
                    }
                }
            }
        }

        let cases: Vec<(&str, &[&[u32]])> = vec![
            ("shared14", &shared_seqs),
            ("contained12", &contained_seqs),
            ("disjoint0", &disjoint_seqs),
        ];
        verify_device("cpu", CpuDevice::<f32>::new(), &bundle, &cases);

        #[cfg(target_os = "macos")]
        {
            let mdev = crate::metal::MetalDevice::new().expect("MetalDevice::new");
            verify_device("metal", mdev, &bundle, &cases);
        }
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn test_metal_long_seq_2048_4opt_no_oom() {
        use super::trunk::{AdapterMode, TrunkInfer};

        // 4-layer, 4-head trunk at seq = 2048 with 4 options exercising per-layer truncate_except + flush
        let td = tempfile::tempdir().unwrap();
        let (v, h, n_layers, n_heads, hd, ffn) = (64usize, 32usize, 4usize, 4usize, 8usize, 64usize);
        let mut st_items: Vec<(String, StDtype, Vec<usize>, Vec<u8>)> = vec![
            ("embed.weight".into(), StDtype::F32, vec![v, h], f32_bytes(&det_vec(v * h, 10, 0.25))),
            ("final_norm.weight".into(), StDtype::F32, vec![h], f32_bytes(&vec![1.0f32; h])),
            ("choice_head.weight".into(), StDtype::F32, vec![1, h], f32_bytes(&det_vec(h, 11, 0.2))),
        ];
        for i in 0..n_layers {
            let s = (i as u32 + 1) * 100;
            st_items.push((format!("blocks.{i}.attn_norm.weight"), StDtype::F32, vec![h], f32_bytes(&vec![1.0f32; h])));
            st_items.push((format!("blocks.{i}.mlp_norm.weight"), StDtype::F32, vec![h], f32_bytes(&vec![1.0f32; h])));
            st_items.push((format!("blocks.{i}.qkv.weight"), StDtype::F32, vec![3 * h, h], f32_bytes(&det_vec(3 * h * h, s + 1, 0.1))));
            st_items.push((format!("blocks.{i}.o.weight"), StDtype::F32, vec![h, h], f32_bytes(&det_vec(h * h, s + 2, 0.1))));
            st_items.push((format!("blocks.{i}.gate.weight"), StDtype::F32, vec![ffn, h], f32_bytes(&det_vec(ffn * h, s + 3, 0.1))));
            st_items.push((format!("blocks.{i}.up.weight"), StDtype::F32, vec![ffn, h], f32_bytes(&det_vec(ffn * h, s + 4, 0.1))));
            st_items.push((format!("blocks.{i}.down.weight"), StDtype::F32, vec![h, ffn], f32_bytes(&det_vec(h * ffn, s + 5, 0.1))));
        }
        write_st(&td.path().join("model.safetensors"), st_items);

        let vocab_owned: Vec<String> = (0..v).map(|i| if i == 0 { "[UNK]".to_string() } else { format!("w{i}") }).collect();
        let vocab_refs: Vec<&str> = vocab_owned.iter().map(|s| s.as_str()).collect();
        write_wordlevel_tokenizer(&td.path().join("tokenizers/trunk"), &vocab_refs);
        let bcfg = BundleConfig {
            format: "nano-v2-safetensors".into(),
            model_name: Some("nano-metal-2048-test".into()),
            format_version: 1,
            trunk: TrunkConfig {
                vocab_size: v,
                hidden_size: h,
                n_layers,
                n_heads,
                head_dim: hd,
                intermediate_size: ffn,
                rms_eps: 1e-5,
                max_seq: 2048,
                rope_theta: 10000.0,
                dtype: "float32".into(),
                n_kv_heads: None,
                qk_norm: false,
            },
            gemma4: None,
            loop_cfg: None,
            active_heads: vec!["choice_head".into()],
            default_temps: DefaultTemps::default(),
            score_trim_tilt: None,
            noul_room_neg_gate: None,
            weights: WeightsConfig { model: "model.safetensors".into(), ns_enc: None },
            ns_enc: None,
            uns: None,
            rh: None,
            tokenizers: TokenizersConfig { trunk: Some("tokenizers/trunk".into()), ns_enc: None },
            profiles: ProfilesConfig::default(),
        };
        std::fs::write(td.path().join("config.json"), serde_json::to_string_pretty(&bcfg).unwrap()).unwrap();
        let bundle = NanoBundle::open_with_options(td.path(), false).unwrap();

        let mdev = crate::metal::MetalDevice::new().expect("MetalDevice::new");
        let mut ctx = InferCtx::new(mdev);
        let trunk = TrunkInfer::load(&mut ctx, &bundle).unwrap();

        let prefix: Vec<u32> = (0..2040).map(|i| ((i % 50) + 1) as u32).collect();
        let mut seqs: Vec<Vec<u32>> = Vec::new();
        for k in 0..4u32 {
            let mut s = prefix.clone();
            s.extend_from_slice(&[51 + k, 55, 56, 57, 58, 59, 60, 61]);
            assert_eq!(s.len(), 2048);
            seqs.push(s);
        }
        let slices: Vec<&[u32]> = seqs.iter().map(Vec::as_slice).collect();
        let res = trunk
            .encode_shared_prefix_batch(&mut ctx, &bundle.model, &slices, AdapterMode::None, 1)
            .expect("Metal seq=2048 4-option shared-prefix encode must not OOM");
        assert_eq!(res.len(), 4);
        for (i, (mean, last)) in res.iter().enumerate() {
            assert_eq!(mean.len(), h);
            assert_eq!(last.len(), h);
            assert!(mean.iter().all(|v| v.is_finite()), "opt {i} mean non-finite");
            assert!(last.iter().all(|v| v.is_finite()), "opt {i} last non-finite");
        }
    }
}
