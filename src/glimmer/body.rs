// SPDX-License-Identifier: Apache-2.0
//! Pure-Rust dense Muse Glimmer 1.5 forward pass, LoRA adapter, and exact analytical backward.
//!
//! Matches the released `MuseGlimmerForConditionalGeneration` text graph:
//! 1. `embed_tokens[tok]` -> scaleless RMSNorm (`rms_norm_eps`).
//! 2. Per layer (`0..num_hidden_layers`):
//!    - Pre-attention RMSNorm (`weight + 1.0`, `rms_norm_eps`).
//!    - `q, k, v` projections (+ optional LoRA), scaleless QK RMSNorm (`Q *= qk_scale_factor`).
//!    - HF `rotate_half` RoPE when `layer_rope_theta[l] > 0`, NoPE when `0`.
//!    - Causal GQA SDPA (`1 / sqrt(head_dim)`), sliding window when `SlidingAttention`.
//!    - `gate = sigmoid(gate_proj @ attn_inp + lora_gate(attn_inp))`.
//!    - `o_proj(attn_out * gate) + lora_o(attn_out * gate)`.
//!    - Post-attention RMSNorm (`weight + 1.0`, `post_norm_eps`) + residual.
//!    - Pre-FFN RMSNorm (`weight + 1.0`, `rms_norm_eps`).
//!    - Dense SwiGLU (`gate`, `up`, `down` + optional LoRAs).
//!    - Post-FFN RMSNorm (`weight + 1.0`, `post_norm_eps`) + residual.
//! 3. Final RMSNorm (unshifted, `rms_norm_eps`).
//! 4. Untied `lm_head` -> `* output_multiplier` -> `cap * tanh(x / cap)` (if `cap > 0`).
//!
//! Base matrices are stored compactly in BF16 (`Vec<u16>`), keeping the 30B text backbone at
//! `~51.9 GiB` in RAM; norms and LoRA parameters stay in `f32` (`f64` math inside forward/backward
//! for rock-solid numerical stability and exact finite-difference gradient parity).

use std::cell::Cell;
use std::ops::Deref;
use std::path::Path;
use std::sync::{Arc, Condvar, Mutex, OnceLock};

use anyhow::{bail, Result};
use half::bf16;
use rand_chacha::rand_core::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use serde::{Deserialize, Serialize};

use crate::glimmer::config::GlimmerConfig;
use crate::glimmer::load::ShardedSafetensors;
#[cfg(target_os = "macos")]
use crate::glimmer::metal_mm::GlimmerMetal;
use crate::glimmer::vk_mm::{GlimmerVulkan, VkAttnItem};

/// Compute backend for BF16 linear projections inside Muse Glimmer 1.5.
#[derive(Clone, Copy)]
pub enum GlimmerBackend<'a> {
    Cpu,
    #[cfg(target_os = "macos")]
    Metal(&'a GlimmerMetal),
    Vulkan(&'a GlimmerVulkan),
}

impl<'a> GlimmerBackend<'a> {
    /// Release any cached GPU weight buffers (no-op on CPU).
    pub fn clear_weight_cache(&self) {
        match self {
            GlimmerBackend::Cpu => {}
            #[cfg(target_os = "macos")]
            GlimmerBackend::Metal(m) => m.clear_weight_cache(),
            GlimmerBackend::Vulkan(v) => v.clear_weight_cache(),
        }
    }

    /// Return whether the backend can adopt `needed_bytes` into resident device-local slabs
    /// with headroom (always `false` on CPU and Metal).
    pub fn can_adopt_bytes(&self, needed_bytes: usize) -> bool {
        match self {
            GlimmerBackend::Vulkan(v) => v.can_adopt_bytes(needed_bytes),
            _ => false,
        }
    }

    /// Adopt one transformer layer's 8 BF16 projections into a single resident slab, dropping
    /// its CPU `Vec<u16>` copies immediately. Returns `Ok(None)` when unsupported or full.
    pub fn adopt_layer_slab(&self, layer: &mut GlimmerLayer) -> Result<Option<usize>> {
        match self {
            GlimmerBackend::Vulkan(v) => v.adopt_layer_slab(layer),
            _ => Ok(None),
        }
    }

    /// Adopt a single BF16 matrix (e.g. `lm_head`) into a resident slab, dropping its CPU
    /// `Vec<u16>` copy immediately. Returns `Ok(None)` when unsupported or full.
    pub fn adopt_mat_slab(&self, mat: &mut Bf16Mat) -> Result<Option<usize>> {
        match self {
            GlimmerBackend::Vulkan(v) => v.adopt_mat_slab(mat),
            _ => Ok(None),
        }
    }

    /// Migrate a draft body's BF16 linear weights into resident backend slabs
    /// (`DEVICE_LOCAL | HOST_VISIBLE` on Vulkan, one slab per layer + one for `lm_head`),
    /// dropping the CPU `Vec<u16>` copies as each layer migrates so peak RAM stays ~1x.
    /// No-op on CPU and Metal.
    pub fn adopt_draft_body(&self, draft: &mut crate::glimmer::solospec::GlimmerDraftBody) -> Result<()> {
        match self {
            GlimmerBackend::Vulkan(v) => v.adopt_draft_body(draft),
            _ => Ok(()),
        }
    }

    /// Migrate a full body's BF16 linear weights into resident backend slabs (no-op on CPU/Metal).
    pub fn adopt_body(&self, body: &mut GlimmerBody) -> Result<()> {
        match self {
            GlimmerBackend::Vulkan(v) => v.adopt_layers_and_head(&mut body.layers, &mut body.lm_head),
            _ => Ok(()),
        }
    }

    /// Migrate a tail model's BF16 linear weights into resident backend slabs (no-op on CPU/Metal).
    pub fn adopt_tail(&self, tail: &mut crate::glimmer::cache::GlimmerTail) -> Result<()> {
        match self {
            GlimmerBackend::Vulkan(v) => v.adopt_layers_and_head(&mut tail.layers, &mut tail.lm_head),
            _ => Ok(()),
        }
    }
}

/// Shared read-only BF16 weight backing (e.g. a resident `DEVICE_LOCAL | HOST_VISIBLE` Vulkan slab).
pub trait Bf16Backing: Send + Sync + std::fmt::Debug {
    fn as_slice(&self) -> &[u16];
    /// Optional mutable host pointer for in-place weight updates on HOST_VISIBLE | HOST_COHERENT slabs.
    fn as_mut_ptr_opt(&self) -> Option<*mut u16> {
        None
    }
}

/// BF16 matrix storage: owned CPU `Vec<u16>` or shared backend-resident mapped allocation.
#[derive(Clone, Debug)]
pub enum Bf16Storage {
    Owned(Vec<u16>),
    Shared(Arc<dyn Bf16Backing>),
}

impl Deref for Bf16Storage {
    type Target = [u16];
    #[inline]
    fn deref(&self) -> &[u16] {
        match self {
            Bf16Storage::Owned(v) => v.as_slice(),
            Bf16Storage::Shared(b) => b.as_slice(),
        }
    }
}

impl From<Vec<u16>> for Bf16Storage {
    #[inline]
    fn from(v: Vec<u16>) -> Self {
        Bf16Storage::Owned(v)
    }
}

/// Dense weight matrix stored compactly in BF16 (`[out_dim, in_dim]` row-major).
#[derive(Clone, Debug)]
pub struct Bf16Mat {
    pub out_dim: usize,
    pub in_dim: usize,
    pub data: Bf16Storage,
}

impl Bf16Mat {
    pub fn from_bf16(out_dim: usize, in_dim: usize, data: Vec<u16>) -> Self {
        assert_eq!(data.len(), out_dim * in_dim);
        Self {
            out_dim,
            in_dim,
            data: Bf16Storage::Owned(data),
        }
    }

    pub fn from_shared(out_dim: usize, in_dim: usize, backing: Arc<dyn Bf16Backing>) -> Self {
        assert_eq!(backing.as_slice().len(), out_dim * in_dim);
        Self {
            out_dim,
            in_dim,
            data: Bf16Storage::Shared(backing),
        }
    }

    pub fn from_f32(out_dim: usize, in_dim: usize, data: &[f32]) -> Self {
        assert_eq!(data.len(), out_dim * in_dim);
        Self {
            out_dim,
            in_dim,
            data: Bf16Storage::Owned(data.iter().map(|&v| bf16::from_f32(v).to_bits()).collect()),
        }
    }

    #[inline]
    pub fn get_f64(&self, r: usize, c: usize) -> f64 {
        bf16::from_bits(self.data[r * self.in_dim + c]).to_f32() as f64
    }

    /// Mutable BF16 slice for in-place unfrozen weight updates (works for both owned CPU Vec<u16>
    /// and resident HOST_VISIBLE | HOST_COHERENT Vulkan slabs).
    pub fn as_mut_slice(&mut self) -> Option<&mut [u16]> {
        match &mut self.data {
            Bf16Storage::Owned(v) => Some(v.as_mut_slice()),
            Bf16Storage::Shared(b) => {
                let len = b.as_slice().len();
                b.as_mut_ptr_opt().map(|p| unsafe { std::slice::from_raw_parts_mut(p, len) })
            }
        }
    }

    /// True when backed by a shared backend-resident slab (e.g. Vulkan UMA `VkResidentSlice`).
    #[inline]
    pub fn is_resident_shared(&self) -> bool {
        matches!(self.data, Bf16Storage::Shared(_))
    }

    /// `y = x @ W^T`, `x: [T, in_dim]`, returns `[T, out_dim]`.
    pub fn matmul_t(&self, x: &[f64], t: usize) -> Vec<f64> {
        let mut y = vec![0.0f64; t * self.out_dim];
        let work = t.saturating_mul(self.out_dim).saturating_mul(self.in_dim);
        let n_workers = if work >= 262_144 && self.out_dim >= 8 {
            std::thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(1)
                .min(self.out_dim)
                .max(1)
        } else {
            1
        };
        if n_workers <= 1 {
            for i in 0..t {
                let xr = &x[i * self.in_dim..(i + 1) * self.in_dim];
                let yr = &mut y[i * self.out_dim..(i + 1) * self.out_dim];
                for o in 0..self.out_dim {
                    let wr = &self.data[o * self.in_dim..(o + 1) * self.in_dim];
                    let mut acc = 0.0f64;
                    for c in 0..self.in_dim {
                        acc += xr[c] * bf16::from_bits(wr[c]).to_f32() as f64;
                    }
                    yr[o] = acc;
                }
            }
            return y;
        }
        // Transpose-free row-chunked parallel execution: every worker computes whole output rows `o`
        // for all `t` tokens in a disjoint row block, then copies into `y` so per-element order
        // is bit-for-bit identical to single-threaded execution.
        let chunk = self.out_dim.div_ceil(n_workers);
        let in_dim = self.in_dim;
        let out_dim = self.out_dim;
        let data: &[u16] = &self.data;
        let partials: Vec<(usize, Vec<f64>)> = std::thread::scope(|sc| {
            let mut handles = Vec::new();
            let mut o0 = 0usize;
            while o0 < out_dim {
                let o1 = (o0 + chunk).min(out_dim);
                let len_o = o1 - o0;
                handles.push(sc.spawn(move || {
                    let mut local = vec![0.0f64; t * len_o];
                    for i in 0..t {
                        let xr = &x[i * in_dim..(i + 1) * in_dim];
                        let lr = &mut local[i * len_o..(i + 1) * len_o];
                        for (lo, o) in (o0..o1).enumerate() {
                            let wr = &data[o * in_dim..(o + 1) * in_dim];
                            let mut acc = 0.0f64;
                            for c in 0..in_dim {
                                acc += xr[c] * bf16::from_bits(wr[c]).to_f32() as f64;
                            }
                            lr[lo] = acc;
                        }
                    }
                    (o0, local)
                }));
                o0 = o1;
            }
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });
        for (o0, local) in partials {
            let len_o = local.len() / t.max(1);
            for i in 0..t {
                y[i * out_dim + o0..i * out_dim + o0 + len_o]
                    .copy_from_slice(&local[i * len_o..(i + 1) * len_o]);
            }
        }
        y
    }

    /// Accumulate `dx += dy @ W`, `dy: [T, out_dim]`, `dx: [T, in_dim]`.
    pub fn matmul_add_dx(&self, dy: &[f64], t: usize, dx: &mut [f64]) {
        let work = t.saturating_mul(self.out_dim).saturating_mul(self.in_dim);
        let n_workers = if work >= 262_144 && self.in_dim >= 32 {
            std::thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(1)
                .min(self.in_dim / 16)
                .max(1)
        } else {
            1
        };
        if n_workers <= 1 {
            for i in 0..t {
                let dyr = &dy[i * self.out_dim..(i + 1) * self.out_dim];
                let dxr = &mut dx[i * self.in_dim..(i + 1) * self.in_dim];
                for o in 0..self.out_dim {
                    let g = dyr[o];
                    if g == 0.0 {
                        continue;
                    }
                    let wr = &self.data[o * self.in_dim..(o + 1) * self.in_dim];
                    for c in 0..self.in_dim {
                        dxr[c] += g * bf16::from_bits(wr[c]).to_f32() as f64;
                    }
                }
            }
            return;
        }
        let chunk = self.in_dim.div_ceil(n_workers);
        let in_dim = self.in_dim;
        let out_dim = self.out_dim;
        let data: &[u16] = &self.data;
        let partials: Vec<(usize, Vec<f64>)> = std::thread::scope(|sc| {
            let mut handles = Vec::new();
            let mut c0 = 0usize;
            while c0 < in_dim {
                let c1 = (c0 + chunk).min(in_dim);
                let len_c = c1 - c0;
                handles.push(sc.spawn(move || {
                    let mut local = vec![0.0f64; t * len_c];
                    for i in 0..t {
                        let dyr = &dy[i * out_dim..(i + 1) * out_dim];
                        let ldx = &mut local[i * len_c..(i + 1) * len_c];
                        for o in 0..out_dim {
                            let g = dyr[o];
                            if g == 0.0 {
                                continue;
                            }
                            let wr = &data[o * in_dim + c0..o * in_dim + c1];
                            for lc in 0..len_c {
                                ldx[lc] += g * bf16::from_bits(wr[lc]).to_f32() as f64;
                            }
                        }
                    }
                    (c0, local)
                }));
                c0 = c1;
            }
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });
        for (c0, local) in partials {
            let len_c = local.len() / t.max(1);
            for i in 0..t {
                let dst = &mut dx[i * in_dim + c0..i * in_dim + c0 + len_c];
                let src = &local[i * len_c..(i + 1) * len_c];
                for lc in 0..len_c {
                    dst[lc] += src[lc];
                }
            }
        }
    }

    pub fn matmul_t_on(&self, x: &[f64], t: usize, backend: GlimmerBackend<'_>) -> Result<Vec<f64>> {
        match backend {
            GlimmerBackend::Cpu => Ok(self.matmul_t(x, t)),
            #[cfg(target_os = "macos")]
            GlimmerBackend::Metal(m) => m.matmul_t(x, &self.data, t, self.out_dim, self.in_dim),
            GlimmerBackend::Vulkan(v) => v.matmul_t(x, &self.data, t, self.out_dim, self.in_dim),
        }
    }

    pub fn matmul_add_dx_on(
        &self,
        dy: &[f64],
        t: usize,
        dx: &mut [f64],
        backend: GlimmerBackend<'_>,
    ) -> Result<()> {
        match backend {
            GlimmerBackend::Cpu => {
                self.matmul_add_dx(dy, t, dx);
                Ok(())
            }
            #[cfg(target_os = "macos")]
            GlimmerBackend::Metal(m) => m.matmul_add_dx(dy, &self.data, t, self.out_dim, self.in_dim, dx),
            GlimmerBackend::Vulkan(v) => v.matmul_add_dx(dy, &self.data, t, self.out_dim, self.in_dim, dx),
        }
    }
}

/// One Muse Glimmer 1.5 transformer layer (`model.language_model.layers.{i}.*`).
#[derive(Clone, Debug)]
pub struct GlimmerLayer {
    pub input_norm: Vec<f32>,
    pub post_attn_norm: Vec<f32>,
    pub pre_ffn_norm: Vec<f32>,
    pub post_ffn_norm: Vec<f32>,
    pub q_proj: Bf16Mat,
    pub k_proj: Bf16Mat,
    pub v_proj: Bf16Mat,
    pub gate_proj: Bf16Mat,
    pub o_proj: Bf16Mat,
    pub ff_gate_proj: Bf16Mat,
    pub ff_up_proj: Bf16Mat,
    pub ff_down_proj: Bf16Mat,
}

impl GlimmerLayer {
    pub(crate) fn linear_mats_mut(&mut self) -> [&mut Bf16Mat; 8] {
        [
            &mut self.q_proj,
            &mut self.k_proj,
            &mut self.v_proj,
            &mut self.gate_proj,
            &mut self.o_proj,
            &mut self.ff_gate_proj,
            &mut self.ff_up_proj,
            &mut self.ff_down_proj,
        ]
    }
}

/// Complete dense Muse Glimmer 1.5 text backbone.
#[derive(Clone, Debug)]
pub struct GlimmerBody {
    pub cfg: GlimmerConfig,
    pub embed_tokens: Bf16Mat,
    pub layers: Vec<GlimmerLayer>,
    pub output_norm: Vec<f32>,
    pub lm_head: Bf16Mat,
}

impl GlimmerBody {
    /// Load text-backbone weights lazily from a Hugging Face safetensors directory.
    pub fn load_from_dir(dir: &Path, cfg: GlimmerConfig) -> Result<Self> {
        cfg.validate()?;
        let mut st = ShardedSafetensors::open_dir(dir)?;
        let h = cfg.hidden_size;
        let inter = cfg.intermediate_size;
        let qd = cfg.q_dim();
        let kvd = cfg.kv_dim();
        let v = cfg.vocab_size;

        let embed_tokens = Bf16Mat::from_bf16(
            v,
            h,
            st.read_bf16("model.language_model.embed_tokens.weight", &[v, h])?,
        );
        let lm_head = Bf16Mat::from_bf16(v, h, st.read_bf16("lm_head.weight", &[v, h])?);
        let output_norm =
            st.read_f32_with_shift("model.language_model.norm.weight", &[h], true)?;

        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for i in 0..cfg.num_hidden_layers {
            let p = format!("model.language_model.layers.{i}");
            layers.push(GlimmerLayer {
                input_norm: st.read_f32_with_shift(
                    &format!("{p}.input_layernorm.weight"),
                    &[h],
                    true,
                )?,
                post_attn_norm: st.read_f32_with_shift(
                    &format!("{p}.post_attention_layernorm.weight"),
                    &[h],
                    true,
                )?,
                pre_ffn_norm: st.read_f32_with_shift(
                    &format!("{p}.pre_feedforward_layernorm.weight"),
                    &[h],
                    true,
                )?,
                post_ffn_norm: st.read_f32_with_shift(
                    &format!("{p}.post_feedforward_layernorm.weight"),
                    &[h],
                    true,
                )?,
                q_proj: Bf16Mat::from_bf16(
                    qd,
                    h,
                    st.read_bf16(&format!("{p}.self_attn.q_proj.weight"), &[qd, h])?,
                ),
                k_proj: Bf16Mat::from_bf16(
                    kvd,
                    h,
                    st.read_bf16(&format!("{p}.self_attn.k_proj.weight"), &[kvd, h])?,
                ),
                v_proj: Bf16Mat::from_bf16(
                    kvd,
                    h,
                    st.read_bf16(&format!("{p}.self_attn.v_proj.weight"), &[kvd, h])?,
                ),
                gate_proj: Bf16Mat::from_bf16(
                    qd,
                    h,
                    st.read_bf16(&format!("{p}.self_attn.gate_proj.weight"), &[qd, h])?,
                ),
                o_proj: Bf16Mat::from_bf16(
                    h,
                    qd,
                    st.read_bf16(&format!("{p}.self_attn.o_proj.weight"), &[h, qd])?,
                ),
                ff_gate_proj: Bf16Mat::from_bf16(
                    inter,
                    h,
                    st.read_bf16(&format!("{p}.mlp.gate_proj.weight"), &[inter, h])?,
                ),
                ff_up_proj: Bf16Mat::from_bf16(
                    inter,
                    h,
                    st.read_bf16(&format!("{p}.mlp.up_proj.weight"), &[inter, h])?,
                ),
                ff_down_proj: Bf16Mat::from_bf16(
                    h,
                    inter,
                    st.read_bf16(&format!("{p}.mlp.down_proj.weight"), &[h, inter])?,
                ),
            });
        }
        Ok(Self {
            cfg,
            embed_tokens,
            layers,
            output_norm,
            lm_head,
        })
    }

    /// Deterministic synthetic body for fast CPU unit tests and gradient checks.
    pub fn random_seeded(cfg: GlimmerConfig, seed: u64) -> Self {
        let mut rng = ChaCha8Rng::seed_from_u64(seed);
        let h = cfg.hidden_size;
        let inter = cfg.intermediate_size;
        let qd = cfg.q_dim();
        let kvd = cfg.kv_dim();
        let v = cfg.vocab_size;

        let rand_mat = |rng: &mut ChaCha8Rng, out_d: usize, in_d: usize, scale: f32| -> Bf16Mat {
            let data: Vec<f32> = (0..out_d * in_d)
                .map(|_| (rng.next_u32() as f32 / u32::MAX as f32 * 2.0 - 1.0) * scale)
                .collect();
            Bf16Mat::from_f32(out_d, in_d, &data)
        };
        let rand_norm = |rng: &mut ChaCha8Rng, dim: usize| -> Vec<f32> {
            (0..dim)
                .map(|_| 0.9 + 0.2 * (rng.next_u32() as f32 / u32::MAX as f32))
                .collect()
        };

        let embed_tokens = rand_mat(&mut rng, v, h, 0.2);
        let lm_head = rand_mat(&mut rng, v, h, 0.2);
        let output_norm = rand_norm(&mut rng, h);
        let w_scale = 0.15;
        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for _ in 0..cfg.num_hidden_layers {
            layers.push(GlimmerLayer {
                input_norm: rand_norm(&mut rng, h),
                post_attn_norm: rand_norm(&mut rng, h),
                pre_ffn_norm: rand_norm(&mut rng, h),
                post_ffn_norm: rand_norm(&mut rng, h),
                q_proj: rand_mat(&mut rng, qd, h, w_scale),
                k_proj: rand_mat(&mut rng, kvd, h, w_scale),
                v_proj: rand_mat(&mut rng, kvd, h, w_scale),
                gate_proj: rand_mat(&mut rng, qd, h, w_scale),
                o_proj: rand_mat(&mut rng, h, qd, w_scale),
                ff_gate_proj: rand_mat(&mut rng, inter, h, w_scale),
                ff_up_proj: rand_mat(&mut rng, inter, h, w_scale),
                ff_down_proj: rand_mat(&mut rng, h, inter, w_scale),
            });
        }
        Self {
            cfg,
            embed_tokens,
            layers,
            output_norm,
            lm_head,
        }
    }

    /// Forward pass returning final scaled/softcapped logits `[T, vocab_size]` in `f64`.
    pub fn forward_logits(&self, tokens: &[u32], lora: Option<&GlimmerLora>) -> Result<Vec<f64>> {
        let (logits, _) = self.forward_with_cache(tokens, lora)?;
        Ok(logits)
    }

    /// Forward pass + exact supervised cross-entropy loss + analytical LoRA gradients.
    ///
    /// `loss_mask[t]` selects positions `t` whose next-token target `tokens[t + 1]` enters the loss.
    pub fn forward_loss_and_grads(
        &self,
        tokens: &[u32],
        loss_mask: &[bool],
        lora: &GlimmerLora,
    ) -> Result<(f64, usize, GlimmerLoraGrads)> {
        self.forward_loss_and_grads_with_keep(tokens, loss_mask, lora, None)
    }

    /// Forward + backward while optionally carrying a frozen parent `keep_lora` (e.g. an Extra
    /// on layers `48..=51` while training Register Kit on layers `40..=47`).
    pub fn forward_loss_and_grads_with_keep(
        &self,
        tokens: &[u32],
        loss_mask: &[bool],
        lora: &GlimmerLora,
        keep_lora: Option<&GlimmerLora>,
    ) -> Result<(f64, usize, GlimmerLoraGrads)> {
        let h0 = forward_embed_norm(&self.cfg, &self.embed_tokens, tokens)?;
        tail_loss_and_grads(
            &self.cfg,
            0,
            &self.layers,
            &self.output_norm,
            &self.lm_head,
            tokens,
            loss_mask,
            &h0,
            lora,
            keep_lora,
        )
    }

    fn forward_with_cache(
        &self,
        tokens: &[u32],
        lora: Option<&GlimmerLora>,
    ) -> Result<(Vec<f64>, ForwardCache)> {
        let h0 = forward_embed_norm(&self.cfg, &self.embed_tokens, tokens)?;
        forward_tail_with_cache(
            &self.cfg,
            0,
            &self.layers,
            &self.output_norm,
            &self.lm_head,
            tokens.len(),
            &h0,
            lora,
            None,
        )
    }
}

/// Shared embedding lookup + scaleless RMSNorm (`embd_norm`) entering layer 0.
pub(crate) fn forward_embed_norm(
    cfg: &GlimmerConfig,
    embed_tokens: &Bf16Mat,
    tokens: &[u32],
) -> Result<Vec<f64>> {
    let t = tokens.len();
    let h = cfg.hidden_size;
    let mut raw_emb = vec![0.0f64; t * h];
    for (i, &tok) in tokens.iter().enumerate() {
        let ti = tok as usize;
        if ti >= cfg.vocab_size {
            bail!("token id {ti} out of vocab {}", cfg.vocab_size);
        }
        for c in 0..h {
            raw_emb[i * h + c] = embed_tokens.get_f64(ti, c);
        }
    }
    Ok(rms_norm_forward(&raw_emb, None, cfg.rms_norm_eps, t, h))
}

/// Shared single-layer forward pass (no backward cache) for parity unit tests.
#[cfg(test)]
pub(crate) fn forward_one_layer_on(
    cfg: &GlimmerConfig,
    layer: &GlimmerLayer,
    layer_idx: usize,
    t: usize,
    x: &[f64],
    lora: Option<&LayerLora>,
    keep: Option<&LayerLora>,
    backend: GlimmerBackend<'_>,
) -> Result<Vec<f64>> {
    let (y, _) = forward_layer_inner(cfg, layer, layer_idx, t, x, lora, keep, backend)?;
    Ok(y)
}

/// Batched single-layer forward pass for streaming `glimmer-cache`: concatenates all sequences
/// in a chunk for every dense BF16 projection (`q, k, v, gate, o, ff_gate, ff_up, ff_down`) so
/// the GPU reads each weight matrix ONCE per chunk instead of once per sequence. Zero padding:
/// attention runs strictly per-sequence over its own slice.
pub(crate) fn forward_one_layer_batch_on(
    cfg: &GlimmerConfig,
    layer: &GlimmerLayer,
    l: usize,
    states: &mut [Vec<f64>],
    lens: &[usize],
    backend: GlimmerBackend<'_>,
) -> Result<()> {
    let h = cfg.hidden_size;
    let qd = cfg.q_dim();
    let kvd = cfg.kv_dim();
    let n_heads = cfg.num_attention_heads;
    let n_kv = cfg.num_key_value_heads;
    let hd = cfg.head_dim;
    let inter = cfg.intermediate_size;
    let g_size = cfg.kv_group_size();
    let attn_scale = 1.0 / (hd as f64).sqrt();

    let total_t: usize = lens.iter().sum();
    if total_t == 0 {
        return Ok(());
    }
    let mut offsets = Vec::with_capacity(lens.len() + 1);
    offsets.push(0usize);
    for &len in lens {
        offsets.push(offsets.last().unwrap() + len);
    }

    let mut inp_sa = Vec::with_capacity(total_t * h);
    for s in states.iter() {
        inp_sa.extend_from_slice(s);
    }
    let attn_inp = rms_norm_forward(&inp_sa, Some(&layer.input_norm), cfg.rms_norm_eps, total_t, h);

    let (q, k, v, gate_pre) = match backend {
        GlimmerBackend::Vulkan(vk) => {
            let mut outs = vk.matmul_t_multi(
                &attn_inp,
                &[
                    (&layer.q_proj.data, qd),
                    (&layer.k_proj.data, kvd),
                    (&layer.v_proj.data, kvd),
                    (&layer.gate_proj.data, qd),
                ],
                total_t,
                h,
            )?;
            let gate_pre = outs.pop().unwrap();
            let v = outs.pop().unwrap();
            let k = outs.pop().unwrap();
            let q = outs.pop().unwrap();
            (q, k, v, gate_pre)
        }
        _ => (
            layer.q_proj.matmul_t_on(&attn_inp, total_t, backend)?,
            layer.k_proj.matmul_t_on(&attn_inp, total_t, backend)?,
            layer.v_proj.matmul_t_on(&attn_inp, total_t, backend)?,
            layer.gate_proj.matmul_t_on(&attn_inp, total_t, backend)?,
        ),
    };

    let mut qr = rms_norm_forward(&q, None, cfg.rms_norm_eps, total_t * n_heads, hd);
    for s in &mut qr {
        *s *= cfg.qk_scale_factor;
    }
    let mut kr = rms_norm_forward(&k, None, cfg.rms_norm_eps, total_t * n_kv, hd);

    let theta = cfg.rope_theta(l);
    let window = if cfg.is_sliding(l) {
        Some(cfg.sliding_window)
    } else {
        None
    };

    let attn_out = match backend {
        GlimmerBackend::Vulkan(vk) if hd <= 512 => {
            if let Some(th) = theta {
                for (si, &t) in lens.iter().enumerate() {
                    let off = offsets[si];
                    apply_rotate_half_rope(
                        &mut qr[off * qd..(off + t) * qd],
                        t,
                        n_heads,
                        hd,
                        th,
                        false,
                    );
                    apply_rotate_half_rope(
                        &mut kr[off * kvd..(off + t) * kvd],
                        t,
                        n_kv,
                        hd,
                        th,
                        false,
                    );
                }
            }
            let items: Vec<VkAttnItem<'_>> = lens
                .iter()
                .enumerate()
                .map(|(si, &t)| {
                    let off = offsets[si];
                    VkAttnItem {
                        prefix_len: 0,
                        block_len: t,
                        k_all: &kr[off * kvd..(off + t) * kvd],
                        v_all: &v[off * kvd..(off + t) * kvd],
                    }
                })
                .collect();
            vk.attn_fwd(&qr, &items, n_heads, n_kv, hd, false, window, attn_scale)?.0
        }
        _ => {
            let mut attn_out = vec![0.0f64; total_t * qd];
            let n_workers = std::thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(1)
                .min(lens.len())
                .max(1);
            let mut seq_slices: Vec<(usize, &mut [f64], &mut [f64], &mut [f64], &[f64])> =
                Vec::with_capacity(lens.len());
            {
                let mut qr_rem = qr.as_mut_slice();
                let mut kr_rem = kr.as_mut_slice();
                let mut v_rem = v.as_slice();
                let mut out_rem = attn_out.as_mut_slice();
                for &t in lens {
                    let (q_s, q_r) = qr_rem.split_at_mut(t * qd);
                    let (k_s, k_r) = kr_rem.split_at_mut(t * kvd);
                    let (v_s, v_r) = v_rem.split_at(t * kvd);
                    let (o_s, o_r) = out_rem.split_at_mut(t * qd);
                    seq_slices.push((t, q_s, k_s, o_s, v_s));
                    qr_rem = q_r;
                    kr_rem = k_r;
                    v_rem = v_r;
                    out_rem = o_r;
                }
            }
            let work_attn = |batch: &mut [(usize, &mut [f64], &mut [f64], &mut [f64], &[f64])]| {
                let mut probs: Vec<f64> = Vec::new();
                for (t, q_slice, k_slice, out_slice, v_slice) in batch.iter_mut() {
                    let t = *t;
                    if let Some(th) = theta {
                        apply_rotate_half_rope(q_slice, t, n_heads, hd, th, false);
                        apply_rotate_half_rope(k_slice, t, n_kv, hd, th, false);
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
                            let q_row = &q_slice[q_off..q_off + hd];
                            for (idx, j) in (s_start..=i).enumerate() {
                                let k_off = j * kvd + kvh * hd;
                                let k_row = &k_slice[k_off..k_off + hd];
                                let mut dot = 0.0f64;
                                for d in 0..hd {
                                    dot += q_row[d] * k_row[d];
                                }
                                let s = dot * attn_scale;
                                probs[idx] = s;
                                if s > max_s {
                                    max_s = s;
                                }
                            }
                            let mut sum_e = 0.0f64;
                            for p in &mut probs {
                                *p = (*p - max_s).exp();
                                sum_e += *p;
                            }
                            let inv_e = 1.0 / sum_e;
                            let out_off = i * qd + qh * hd;
                            let out_row = &mut out_slice[out_off..out_off + hd];
                            for (idx, j) in (s_start..=i).enumerate() {
                                let w = probs[idx] * inv_e;
                                let v_off = j * kvd + kvh * hd;
                                let v_row = &v_slice[v_off..v_off + hd];
                                for d in 0..hd {
                                    out_row[d] += w * v_row[d];
                                }
                            }
                        }
                    }
                }
            };
            if n_workers <= 1 {
                work_attn(&mut seq_slices);
            } else {
                let per = seq_slices.len().div_ceil(n_workers);
                std::thread::scope(|sc| {
                    for chunk in seq_slices.chunks_mut(per) {
                        sc.spawn(|| work_attn(chunk));
                    }
                });
            }
            attn_out
        }
    };

    let mut gated = vec![0.0f64; total_t * qd];
    let g_ptr = gated.as_mut_ptr() as usize;
    par_index_range(total_t * qd, 32_768, |i0, i1| unsafe {
        let gp = g_ptr as *mut f64;
        for idx in i0..i1 {
            *gp.add(idx) = attn_out[idx] * sigmoid(gate_pre[idx]);
        }
    });
    let ao = layer.o_proj.matmul_t_on(&gated, total_t, backend)?;
    let ao_norm = rms_norm_forward(&ao, Some(&layer.post_attn_norm), cfg.post_norm_eps, total_t, h);
    let mut ffn_inp = vec![0.0f64; total_t * h];
    let fi_ptr = ffn_inp.as_mut_ptr() as usize;
    par_index_range(total_t * h, 32_768, |i0, i1| unsafe {
        let fp = fi_ptr as *mut f64;
        for idx in i0..i1 {
            *fp.add(idx) = inp_sa[idx] + ao_norm[idx];
        }
    });

    let fn_in = rms_norm_forward(&ffn_inp, Some(&layer.pre_ffn_norm), cfg.rms_norm_eps, total_t, h);
    let (fg, fu) = match backend {
        GlimmerBackend::Vulkan(vk) => {
            let mut outs = vk.matmul_t_multi(
                &fn_in,
                &[(&layer.ff_gate_proj.data, inter), (&layer.ff_up_proj.data, inter)],
                total_t,
                h,
            )?;
            let fu = outs.pop().unwrap();
            let fg = outs.pop().unwrap();
            (fg, fu)
        }
        _ => (
            layer.ff_gate_proj.matmul_t_on(&fn_in, total_t, backend)?,
            layer.ff_up_proj.matmul_t_on(&fn_in, total_t, backend)?,
        ),
    };
    let mut fm = vec![0.0f64; total_t * inter];
    let fm_ptr = fm.as_mut_ptr() as usize;
    par_index_range(total_t * inter, 32_768, |i0, i1| unsafe {
        let fp = fm_ptr as *mut f64;
        for idx in i0..i1 {
            *fp.add(idx) = fg[idx] * sigmoid(fg[idx]) * fu[idx];
        }
    });
    let fo = layer.ff_down_proj.matmul_t_on(&fm, total_t, backend)?;
    let fo_norm = rms_norm_forward(&fo, Some(&layer.post_ffn_norm), cfg.post_norm_eps, total_t, h);
    for (si, &t) in lens.iter().enumerate() {
        let off = offsets[si] * h;
        let out_s = &mut states[si];
        for idx in 0..t * h {
            out_s[idx] = ffn_inp[off + idx] + fo_norm[off + idx];
        }
    }
    Ok(())
}

#[cfg(test)]
pub(crate) fn forward_one_layer_f64(
    cfg: &GlimmerConfig,
    layer: &GlimmerLayer,
    layer_idx: usize,
    t: usize,
    x: &[f64],
    lora: Option<&LayerLora>,
    keep: Option<&LayerLora>,
) -> Vec<f64> {
    forward_one_layer_on(cfg, layer, layer_idx, t, x, lora, keep, GlimmerBackend::Cpu).unwrap()
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn forward_layer_inner(
    cfg: &GlimmerConfig,
    layer: &GlimmerLayer,
    l: usize,
    t: usize,
    x: &[f64],
    ll: Option<&LayerLora>,
    kl: Option<&LayerLora>,
    backend: GlimmerBackend<'_>,
) -> Result<(Vec<f64>, LayerCache)> {
    let h = cfg.hidden_size;
    let qd = cfg.q_dim();
    let kvd = cfg.kv_dim();
    let n_heads = cfg.num_attention_heads;
    let n_kv = cfg.num_key_value_heads;
    let hd = cfg.head_dim;
    let inter = cfg.intermediate_size;
    let g_size = cfg.kv_group_size();
    let attn_scale = 1.0 / (hd as f64).sqrt();

    let inp_sa = x.to_vec();
    let attn_inp = rms_norm_forward(&inp_sa, Some(&layer.input_norm), cfg.rms_norm_eps, t, h);

    let (mut q, mut k, mut v, mut gate_pre) = match backend {
        GlimmerBackend::Vulkan(vk) => {
            let mut outs = vk.matmul_t_multi(
                &attn_inp,
                &[
                    (&layer.q_proj.data, qd),
                    (&layer.k_proj.data, kvd),
                    (&layer.v_proj.data, kvd),
                    (&layer.gate_proj.data, qd),
                ],
                t,
                h,
            )?;
            let gate_pre = outs.pop().unwrap();
            let v = outs.pop().unwrap();
            let k = outs.pop().unwrap();
            let q = outs.pop().unwrap();
            (q, k, v, gate_pre)
        }
        _ => (
            layer.q_proj.matmul_t_on(&attn_inp, t, backend)?,
            layer.k_proj.matmul_t_on(&attn_inp, t, backend)?,
            layer.v_proj.matmul_t_on(&attn_inp, t, backend)?,
            layer.gate_proj.matmul_t_on(&attn_inp, t, backend)?,
        ),
    };
    for src in [ll, kl].into_iter().flatten() {
        if let Some(m) = &src.q {
            m.add_forward(&attn_inp, t, &mut q);
        }
        if let Some(m) = &src.k {
            m.add_forward(&attn_inp, t, &mut k);
        }
        if let Some(m) = &src.v {
            m.add_forward(&attn_inp, t, &mut v);
        }
        if let Some(m) = &src.gate {
            m.add_forward(&attn_inp, t, &mut gate_pre);
        }
    }

    let mut qr = rms_norm_forward(&q, None, cfg.rms_norm_eps, t * n_heads, hd);
    for s in &mut qr {
        *s *= cfg.qk_scale_factor;
    }
    let mut kr = rms_norm_forward(&k, None, cfg.rms_norm_eps, t * n_kv, hd);
    if let Some(theta) = cfg.rope_theta(l) {
        apply_rotate_half_rope(&mut qr, t, n_heads, hd, theta, false);
        apply_rotate_half_rope(&mut kr, t, n_kv, hd, theta, false);
    }

    let window = if cfg.is_sliding(l) {
        Some(cfg.sliding_window)
    } else {
        None
    };
    let (attn_out, attn_lse) = match backend {
        GlimmerBackend::Vulkan(vk) if hd <= 512 => {
            let item = VkAttnItem {
                prefix_len: 0,
                block_len: t,
                k_all: &kr,
                v_all: &v,
            };
            let (ao, lse) = vk.attn_fwd(&qr, &[item], n_heads, n_kv, hd, false, window, attn_scale)?;
            (ao, Some(lse))
        }
        _ => {
            let mut attn_out = vec![0.0f64; t * qd];
            let attn_out_ptr = attn_out.as_mut_ptr() as usize;
            par_for(n_heads, |qh| {
                let kvh = qh / g_size;
                let mut probs = vec![0.0f64; t];
                for i in 0..t {
                    let s_start = window.map(|w| i.saturating_sub(w - 1)).unwrap_or(0);
                    let len = i - s_start + 1;
                    let mut max_s = f64::NEG_INFINITY;
                    let q_off = i * qd + qh * hd;
                    for (idx, j) in (s_start..=i).enumerate() {
                        let k_off = j * kvd + kvh * hd;
                        let mut dot = 0.0f64;
                        for d in 0..hd {
                            dot += qr[q_off + d] * kr[k_off + d];
                        }
                        let s = dot * attn_scale;
                        probs[idx] = s;
                        if s > max_s {
                            max_s = s;
                        }
                    }
                    let mut sum_e = 0.0f64;
                    for p in &mut probs[..len] {
                        *p = (*p - max_s).exp();
                        sum_e += *p;
                    }
                    let inv_e = 1.0 / sum_e;
                    let out_off = i * qd + qh * hd;
                    let out_ptr = unsafe { (attn_out_ptr as *mut f64).add(out_off) };
                    for (idx, j) in (s_start..=i).enumerate() {
                        let w = probs[idx] * inv_e;
                        let v_off = j * kvd + kvh * hd;
                        for d in 0..hd {
                            unsafe {
                                *out_ptr.add(d) += w * v[v_off + d];
                            }
                        }
                    }
                }
            });
            (attn_out, None)
        }
    };

    let mut gate = vec![0.0f64; t * qd];
    let mut gated = vec![0.0f64; t * qd];
    let gate_ptr = gate.as_mut_ptr() as usize;
    let gated_ptr = gated.as_mut_ptr() as usize;
    par_index_range(t * qd, 32_768, |i0, i1| unsafe {
        let gp = gate_ptr as *mut f64;
        let gdp = gated_ptr as *mut f64;
        for idx in i0..i1 {
            let g = sigmoid(gate_pre[idx]);
            *gp.add(idx) = g;
            *gdp.add(idx) = attn_out[idx] * g;
        }
    });
    let mut ao = layer.o_proj.matmul_t_on(&gated, t, backend)?;
    for src in [ll, kl].into_iter().flatten() {
        if let Some(m) = &src.o {
            m.add_forward(&gated, t, &mut ao);
        }
    }
    let ao_norm = rms_norm_forward(&ao, Some(&layer.post_attn_norm), cfg.post_norm_eps, t, h);
    let ffn_inp: Vec<f64> = (0..t * h).map(|idx| inp_sa[idx] + ao_norm[idx]).collect();

    let fn_in = rms_norm_forward(&ffn_inp, Some(&layer.pre_ffn_norm), cfg.rms_norm_eps, t, h);
    let (mut fg, mut fu) = match backend {
        GlimmerBackend::Vulkan(vk) => {
            let mut outs = vk.matmul_t_multi(
                &fn_in,
                &[
                    (&layer.ff_gate_proj.data, inter),
                    (&layer.ff_up_proj.data, inter),
                ],
                t,
                h,
            )?;
            let fu = outs.pop().unwrap();
            let fg = outs.pop().unwrap();
            (fg, fu)
        }
        _ => (
            layer.ff_gate_proj.matmul_t_on(&fn_in, t, backend)?,
            layer.ff_up_proj.matmul_t_on(&fn_in, t, backend)?,
        ),
    };
    for src in [ll, kl].into_iter().flatten() {
        if let Some(m) = &src.ff_gate {
            m.add_forward(&fn_in, t, &mut fg);
        }
        if let Some(m) = &src.ff_up {
            m.add_forward(&fn_in, t, &mut fu);
        }
    }
    let mut fm = vec![0.0f64; t * inter];
    let fm_ptr = fm.as_mut_ptr() as usize;
    par_index_range(t * inter, 32_768, |i0, i1| unsafe {
        let fp = fm_ptr as *mut f64;
        for idx in i0..i1 {
            *fp.add(idx) = fg[idx] * sigmoid(fg[idx]) * fu[idx];
        }
    });
    let mut fo = layer.ff_down_proj.matmul_t_on(&fm, t, backend)?;
    for src in [ll, kl].into_iter().flatten() {
        if let Some(m) = &src.ff_down {
            m.add_forward(&fm, t, &mut fo);
        }
    }
    let fo_norm = rms_norm_forward(&fo, Some(&layer.post_ffn_norm), cfg.post_norm_eps, t, h);
    let out: Vec<f64> = (0..t * h).map(|idx| ffn_inp[idx] + fo_norm[idx]).collect();

    Ok((
        out,
        LayerCache {
            inp_sa,
            attn_inp,
            q,
            k,
            qr,
            kr,
            v,
            attn_out,
            attn_lse,
            gate,
            gated,
            ao,
            ffn_inp,
            fn_in,
            fg,
            fu,
            fm,
            fo,
        },
    ))
}

#[allow(clippy::too_many_arguments)]
fn forward_tail_hidden_no_cache(
    cfg: &GlimmerConfig,
    start_layer: usize,
    layers: &[GlimmerLayer],
    t: usize,
    h0: &[f64],
    lora: Option<&GlimmerLora>,
    keep_lora: Option<&GlimmerLora>,
    backend: GlimmerBackend<'_>,
) -> Result<Vec<f64>> {
    let mut x = h0.to_vec();
    for (offset, layer) in layers.iter().enumerate() {
        let l = start_layer + offset;
        let ll = lora.map(|a| &a.layers[l]);
        let kl = keep_lora.map(|a| &a.layers[l]);
        let (next_x, _lc) = forward_layer_inner(cfg, layer, l, t, &x, ll, kl, backend)?;
        x = next_x;
    }
    Ok(x)
}

#[allow(clippy::too_many_arguments)]
fn forward_tail_hidden_checkpoints(
    cfg: &GlimmerConfig,
    start_layer: usize,
    layers: &[GlimmerLayer],
    t: usize,
    h0: &[f64],
    lora: Option<&GlimmerLora>,
    keep_lora: Option<&GlimmerLora>,
    backend: GlimmerBackend<'_>,
) -> Result<(Vec<f64>, Vec<Vec<f64>>)> {
    let mut x = h0.to_vec();
    let mut layer_inputs = Vec::with_capacity(layers.len());
    for (offset, layer) in layers.iter().enumerate() {
        let l = start_layer + offset;
        let ll = lora.map(|a| &a.layers[l]);
        let kl = keep_lora.map(|a| &a.layers[l]);
        let (next_x, _lc) = forward_layer_inner(cfg, layer, l, t, &x, ll, kl, backend)?;
        layer_inputs.push(x);
        x = next_x;
    }
    Ok((x, layer_inputs))
}

#[allow(clippy::too_many_arguments)]
fn forward_tail_hidden_with_cache(
    cfg: &GlimmerConfig,
    start_layer: usize,
    layers: &[GlimmerLayer],
    t: usize,
    h0: &[f64],
    lora: Option<&GlimmerLora>,
    keep_lora: Option<&GlimmerLora>,
    backend: GlimmerBackend<'_>,
) -> Result<ForwardCache> {
    let mut x = h0.to_vec();
    let mut layer_caches = Vec::with_capacity(layers.len());
    for (offset, layer) in layers.iter().enumerate() {
        let l = start_layer + offset;
        let ll = lora.map(|a| &a.layers[l]);
        let kl = keep_lora.map(|a| &a.layers[l]);
        let (next_x, lc) = forward_layer_inner(cfg, layer, l, t, &x, ll, kl, backend)?;
        x = next_x;
        layer_caches.push(lc);
    }
    Ok(ForwardCache {
        pre_out_norm: x,
        layers: layer_caches,
    })
}

#[allow(clippy::too_many_arguments)]
fn forward_tail_with_cache(
    cfg: &GlimmerConfig,
    start_layer: usize,
    layers: &[GlimmerLayer],
    output_norm: &[f32],
    lm_head: &Bf16Mat,
    t: usize,
    h0: &[f64],
    lora: Option<&GlimmerLora>,
    keep_lora: Option<&GlimmerLora>,
) -> Result<(Vec<f64>, ForwardCache)> {
    let h = cfg.hidden_size;
    let cache = forward_tail_hidden_with_cache(
        cfg,
        start_layer,
        layers,
        t,
        h0,
        lora,
        keep_lora,
        GlimmerBackend::Cpu,
    )?;
    let out_normed = rms_norm_forward(&cache.pre_out_norm, Some(output_norm), cfg.rms_norm_eps, t, h);
    let mut logits = lm_head.matmul_t(&out_normed, t);
    let om = cfg.output_multiplier;
    let cap = cfg.final_logit_softcapping;
    for l in &mut logits {
        let mut z = *l * om;
        if cap > 0.0 {
            z = cap * (z / cap).tanh();
        }
        *l = z;
    }
    Ok((logits, cache))
}

/// Shared tail forward + exact analytical backward used by both `GlimmerBody` (`start_layer = 0`)
/// and `GlimmerTail` (`start_layer = split_layer`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn tail_loss_and_grads(
    cfg: &GlimmerConfig,
    start_layer: usize,
    layers: &[GlimmerLayer],
    output_norm: &[f32],
    lm_head: &Bf16Mat,
    tokens: &[u32],
    loss_mask: &[bool],
    h0: &[f64],
    lora: &GlimmerLora,
    keep_lora: Option<&GlimmerLora>,
) -> Result<(f64, usize, GlimmerLoraGrads)> {
    tail_loss_and_grads_on(
        cfg,
        start_layer,
        layers,
        output_norm,
        lm_head,
        tokens,
        loss_mask,
        h0,
        lora,
        keep_lora,
        GlimmerBackend::Cpu,
    )
}

pub(crate) const HEAD_CHUNK: usize = 32;

/// Compute `[n_sup, hidden_size]` normed hidden vectors at supervised positions without keeping layer caches.
#[allow(clippy::too_many_arguments)]
pub(crate) fn tail_sup_hidden_no_cache_on(
    cfg: &GlimmerConfig,
    start_layer: usize,
    layers: &[GlimmerLayer],
    output_norm: &[f32],
    t: usize,
    h0: &[f64],
    sup_positions: &[usize],
    lora: Option<&GlimmerLora>,
    keep_lora: Option<&GlimmerLora>,
    backend: GlimmerBackend<'_>,
) -> Result<Vec<f64>> {
    let pre_out_norm = forward_tail_hidden_no_cache(
        cfg,
        start_layer,
        layers,
        t,
        h0,
        lora,
        keep_lora,
        backend,
    )?;
    let h = cfg.hidden_size;
    let n_sup = sup_positions.len();
    let out_normed = rms_norm_forward(&pre_out_norm, Some(output_norm), cfg.rms_norm_eps, t, h);
    let mut sup_in = Vec::with_capacity(n_sup * h);
    for &pos in sup_positions {
        sup_in.extend_from_slice(&out_normed[pos * h..(pos + 1) * h]);
    }
    Ok(sup_in)
}

/// Compute `[n_sup, hidden_size]` normed hidden vectors and lightweight per-layer input checkpoints.
#[allow(clippy::too_many_arguments)]
pub(crate) fn tail_sup_hidden_checkpoints_on(
    cfg: &GlimmerConfig,
    start_layer: usize,
    layers: &[GlimmerLayer],
    output_norm: &[f32],
    t: usize,
    h0: &[f64],
    sup_positions: &[usize],
    lora: Option<&GlimmerLora>,
    keep_lora: Option<&GlimmerLora>,
    backend: GlimmerBackend<'_>,
) -> Result<(Vec<f64>, Vec<f64>, Vec<Vec<f64>>)> {
    let (pre_out_norm, layer_inputs) = forward_tail_hidden_checkpoints(
        cfg,
        start_layer,
        layers,
        t,
        h0,
        lora,
        keep_lora,
        backend,
    )?;
    let h = cfg.hidden_size;
    let n_sup = sup_positions.len();
    let out_normed = rms_norm_forward(&pre_out_norm, Some(output_norm), cfg.rms_norm_eps, t, h);
    let mut sup_in = Vec::with_capacity(n_sup * h);
    for &pos in sup_positions {
        sup_in.extend_from_slice(&out_normed[pos * h..(pos + 1) * h]);
    }
    Ok((sup_in, pre_out_norm, layer_inputs))
}

pub(crate) fn head_chunk_logits_on(
    cfg: &GlimmerConfig,
    lm_head: &Bf16Mat,
    sup_in_chunk: &[f64],
    chunk_len: usize,
    backend: GlimmerBackend<'_>,
) -> Result<Vec<f64>> {
    let mut logits = lm_head.matmul_t_on(sup_in_chunk, chunk_len, backend)?;
    let om = cfg.output_multiplier;
    let cap = cfg.final_logit_softcapping;
    let v = cfg.vocab_size;
    let l_ptr = logits.as_mut_ptr() as usize;
    par_for(chunk_len, |ci| unsafe {
        let row = std::slice::from_raw_parts_mut((l_ptr as *mut f64).add(ci * v), v);
        if cap > 0.0 {
            let inv_cap = 1.0 / cap;
            for l in row {
                let z = *l * om;
                *l = cap * (z * inv_cap).tanh();
            }
        } else if om != 1.0 {
            for l in row {
                *l *= om;
            }
        }
    });
    Ok(logits)
}

/// Computes `probs_out = softmax(logits)` and returns `logsumexp(logits)` so CE and KL
/// need zero per-element `ln()` calls.
pub(crate) fn softmax_logsumexp_row(logits: &[f64], probs_out: &mut [f64]) -> f64 {
    let max_l = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let mut sum_exp = 0.0f64;
    for (p, &l) in probs_out.iter_mut().zip(logits.iter()) {
        let e = (l - max_l).exp();
        *p = e;
        sum_exp += e;
    }
    let inv_s = 1.0 / sum_exp;
    for p in probs_out.iter_mut() {
        *p *= inv_s;
    }
    max_l + sum_exp.ln()
}

#[allow(dead_code)]
fn softmax_row(logits: &[f64], probs_out: &mut [f64]) {
    let _ = softmax_logsumexp_row(logits, probs_out);
}

fn lora_is_zero(lora: &GlimmerLora) -> bool {
    for ll in &lora.layers {
        for opt in [&ll.q, &ll.k, &ll.v, &ll.gate, &ll.o, &ll.ff_gate, &ll.ff_up, &ll.ff_down] {
            if let Some(m) = opt {
                if m.b.iter().any(|&v| v != 0.0) {
                    return false;
                }
            }
        }
    }
    true
}

/// Precompute frozen reference `[n_sup, hidden_size]` normed hidden vectors as `f32`
/// so repeated epochs and heldout evals skip redundant reference transformer forwards.
#[allow(clippy::too_many_arguments)]
pub(crate) fn tail_compute_ref_sup_in_on(
    cfg: &GlimmerConfig,
    start_layer: usize,
    layers: &[GlimmerLayer],
    output_norm: &[f32],
    tokens: &[u32],
    loss_mask: &[bool],
    h0: &[f64],
    keep_lora: Option<&GlimmerLora>,
    backend: GlimmerBackend<'_>,
) -> Result<Vec<f32>> {
    let t = tokens.len();
    if t < 2 {
        return Ok(Vec::new());
    }
    if loss_mask.len() != t {
        bail!("loss_mask len ({}) != tokens len ({t})", loss_mask.len());
    }
    let sup_positions: Vec<usize> = (0..t - 1).filter(|&p| loss_mask[p]).collect();
    if sup_positions.is_empty() {
        return Ok(Vec::new());
    }
    let sup_f64 = tail_sup_hidden_no_cache_on(
        cfg,
        start_layer,
        layers,
        output_norm,
        t,
        h0,
        &sup_positions,
        None,
        keep_lora,
        backend,
    )?;
    Ok(sup_f64.into_iter().map(|v| v as f32).collect())
}

/// Forward-only supervised CE + KL(`p_ref || p_cand`) evaluation for heldout scoring.
#[allow(clippy::too_many_arguments)]
#[cfg(test)]
pub(crate) fn tail_eval_ce_kl_on(
    cfg: &GlimmerConfig,
    start_layer: usize,
    layers: &[GlimmerLayer],
    output_norm: &[f32],
    lm_head: &Bf16Mat,
    tokens: &[u32],
    loss_mask: &[bool],
    h0: &[f64],
    lora: &GlimmerLora,
    keep_lora: Option<&GlimmerLora>,
    backend: GlimmerBackend<'_>,
) -> Result<(f64, f64, usize)> {
    tail_eval_ce_kl_with_ref_on(
        cfg, start_layer, layers, output_norm, lm_head, tokens, loss_mask, h0, lora, keep_lora, None, backend,
    )
}

/// Forward-only supervised CE + KL(`p_ref || p_cand`) evaluation, optionally reusing cached
/// `[n_sup, hidden_size]` frozen reference hidden states.
#[allow(clippy::too_many_arguments)]
pub(crate) fn tail_eval_ce_kl_with_ref_on(
    cfg: &GlimmerConfig,
    start_layer: usize,
    layers: &[GlimmerLayer],
    output_norm: &[f32],
    lm_head: &Bf16Mat,
    tokens: &[u32],
    loss_mask: &[bool],
    h0: &[f64],
    lora: &GlimmerLora,
    keep_lora: Option<&GlimmerLora>,
    cached_ref_sup_in: Option<&[f32]>,
    backend: GlimmerBackend<'_>,
) -> Result<(f64, f64, usize)> {
    let t = tokens.len();
    if t < 2 {
        bail!("need at least 2 tokens for causal LM eval");
    }
    if loss_mask.len() != t {
        bail!("loss_mask len ({}) != tokens len ({t})", loss_mask.len());
    }
    let sup_positions: Vec<usize> = (0..t - 1).filter(|&p| loss_mask[p]).collect();
    let n_sup = sup_positions.len();
    if n_sup == 0 {
        return Ok((0.0, 0.0, 0));
    }
    let v = cfg.vocab_size;
    for &pos in &sup_positions {
        let target = tokens[pos + 1] as usize;
        if target >= v {
            bail!("target token {target} out of vocab {v}");
        }
    }
    let is_zero = lora_is_zero(lora);
    let h = cfg.hidden_size;
    if let Some(rsi) = cached_ref_sup_in {
        if rsi.len() != n_sup * h {
            bail!("cached_ref_sup_in len ({}) != n_sup*h ({})", rsi.len(), n_sup * h);
        }
    }
    let owned_cand_sup_in = if is_zero && cached_ref_sup_in.is_some() {
        None
    } else {
        Some(tail_sup_hidden_no_cache_on(
            cfg,
            start_layer,
            layers,
            output_norm,
            t,
            h0,
            &sup_positions,
            if is_zero { None } else { Some(lora) },
            keep_lora,
            backend,
        )?)
    };
    let owned_ref_sup_in = if is_zero || cached_ref_sup_in.is_some() {
        None
    } else {
        Some(tail_sup_hidden_no_cache_on(
            cfg, start_layer, layers, output_norm, t, h0, &sup_positions, None, keep_lora, backend,
        )?)
    };
    let mut ce_slots = vec![0.0f64; n_sup];
    let mut kl_slots = vec![0.0f64; n_sup];
    let mut f64_scratch = Vec::<f64>::new();
    let chunk_cap = HEAD_CHUNK.min(n_sup);
    let mut p_cand_chunk = vec![0.0f64; chunk_cap * v];
    let mut p_ref_chunk = if is_zero { Vec::new() } else { vec![0.0f64; chunk_cap * v] };
    for c0 in (0..n_sup).step_by(HEAD_CHUNK) {
        let c1 = (c0 + HEAD_CHUNK).min(n_sup);
        let c_len = c1 - c0;
        let cand_logits = if let Some(ref csi) = owned_cand_sup_in {
            head_chunk_logits_on(cfg, lm_head, &csi[c0 * h..c1 * h], c_len, backend)?
        } else {
            let rsi = cached_ref_sup_in.expect("checked above");
            f64_scratch.clear();
            f64_scratch.extend(rsi[c0 * h..c1 * h].iter().map(|&x| x as f64));
            head_chunk_logits_on(cfg, lm_head, &f64_scratch, c_len, backend)?
        };
        let ref_logits_opt = if is_zero {
            None
        } else if let Some(rsi) = cached_ref_sup_in {
            f64_scratch.clear();
            f64_scratch.extend(rsi[c0 * h..c1 * h].iter().map(|&x| x as f64));
            Some(head_chunk_logits_on(cfg, lm_head, &f64_scratch, c_len, backend)?)
        } else if let Some(ref rsi) = owned_ref_sup_in {
            Some(head_chunk_logits_on(cfg, lm_head, &rsi[c0 * h..c1 * h], c_len, backend)?)
        } else {
            None
        };
        let ce_ptr = unsafe { ce_slots.as_mut_ptr().add(c0) } as usize;
        let kl_ptr = unsafe { kl_slots.as_mut_ptr().add(c0) } as usize;
        let pc_ptr = p_cand_chunk.as_mut_ptr() as usize;
        let pr_ptr = p_ref_chunk.as_mut_ptr() as usize;
        par_for(c_len, |ci| {
            let pos = sup_positions[c0 + ci];
            let target = tokens[pos + 1] as usize;
            let row = &cand_logits[ci * v..(ci + 1) * v];
            let p_cand = unsafe { std::slice::from_raw_parts_mut((pc_ptr as *mut f64).add(ci * v), v) };
            let lse_c = softmax_logsumexp_row(row, p_cand);
            let ce_si = (lse_c - row[target]).max(0.0);
            let kl_si = if let Some(ref rl) = ref_logits_opt {
                let r_row = &rl[ci * v..(ci + 1) * v];
                let p_ref = unsafe { std::slice::from_raw_parts_mut((pr_ptr as *mut f64).add(ci * v), v) };
                let lse_r = softmax_logsumexp_row(r_row, p_ref);
                let lse_diff = lse_c - lse_r;
                let mut k = 0.0f64;
                for j in 0..v {
                    let pr = p_ref[j];
                    if pr > 0.0 {
                        k += pr * ((r_row[j] - row[j]) + lse_diff);
                    }
                }
                k.max(0.0)
            } else {
                0.0
            };
            unsafe {
                *(ce_ptr as *mut f64).add(ci) = ce_si;
                *(kl_ptr as *mut f64).add(ci) = kl_si;
            }
        });
    }
    let total_ce: f64 = ce_slots.iter().sum();
    let total_kl: f64 = kl_slots.iter().sum();
    let inv_n = 1.0 / (n_sup as f64);
    Ok((total_ce * inv_n, total_kl * inv_n, n_sup))
}

/// Backend-parameterized tail forward + backward (`Cpu`, `Metal`, or `Vulkan`).
/// Evaluates `lm_head` strictly on supervised positions (`loss_mask[pos] == true`), skipping
/// prompt positions entirely with zero mathematical change.
#[allow(clippy::too_many_arguments)]
pub(crate) fn tail_loss_and_grads_on(
    cfg: &GlimmerConfig,
    start_layer: usize,
    layers: &[GlimmerLayer],
    output_norm: &[f32],
    lm_head: &Bf16Mat,
    tokens: &[u32],
    loss_mask: &[bool],
    h0: &[f64],
    lora: &GlimmerLora,
    keep_lora: Option<&GlimmerLora>,
    backend: GlimmerBackend<'_>,
) -> Result<(f64, usize, GlimmerLoraGrads)> {
    let (ce, _kl, n_sup, grads) = tail_ce_kl_loss_and_grads_on(
        cfg, start_layer, layers, output_norm, lm_head, tokens, loss_mask, h0, lora, keep_lora, 0.0, false, backend,
    )?;
    Ok((ce, n_sup, grads))
}

/// Backend-parameterized tail forward + analytical backward for `L_ce + kl_beta * KL(p_ref || p_cand)`.
/// Exact logit gradient: `(1 + kl_beta) * p_cand - one_hot(target) - kl_beta * p_ref`.
/// When `kl_beta == 0.0 && !need_kl_metric`, skips the reference forward pass entirely.
#[allow(clippy::too_many_arguments)]
pub(crate) fn tail_ce_kl_loss_and_grads_on(
    cfg: &GlimmerConfig,
    start_layer: usize,
    layers: &[GlimmerLayer],
    output_norm: &[f32],
    lm_head: &Bf16Mat,
    tokens: &[u32],
    loss_mask: &[bool],
    h0: &[f64],
    lora: &GlimmerLora,
    keep_lora: Option<&GlimmerLora>,
    kl_beta: f64,
    need_kl_metric: bool,
    backend: GlimmerBackend<'_>,
) -> Result<(f64, f64, usize, GlimmerLoraGrads)> {
    tail_ce_kl_loss_and_grads_with_ref_on(
        cfg,
        start_layer,
        layers,
        output_norm,
        lm_head,
        tokens,
        loss_mask,
        h0,
        lora,
        keep_lora,
        kl_beta,
        need_kl_metric,
        None,
        backend,
    )
}

/// Backend-parameterized tail forward + analytical backward for `L_ce + kl_beta * KL(p_ref || p_cand)`,
/// optionally reusing precomputed `[n_sup, hidden_size]` frozen reference hidden states.
#[allow(clippy::too_many_arguments)]
pub(crate) fn tail_ce_kl_loss_and_grads_with_ref_on(
    cfg: &GlimmerConfig,
    start_layer: usize,
    layers: &[GlimmerLayer],
    output_norm: &[f32],
    lm_head: &Bf16Mat,
    tokens: &[u32],
    loss_mask: &[bool],
    h0: &[f64],
    lora: &GlimmerLora,
    keep_lora: Option<&GlimmerLora>,
    kl_beta: f64,
    need_kl_metric: bool,
    cached_ref_sup_in: Option<&[f32]>,
    backend: GlimmerBackend<'_>,
) -> Result<(f64, f64, usize, GlimmerLoraGrads)> {
    let t = tokens.len();
    if t < 2 {
        bail!("need at least 2 tokens for causal LM loss");
    }
    if loss_mask.len() != t {
        bail!("loss_mask len ({}) != tokens len ({t})", loss_mask.len());
    }
    let sup_positions: Vec<usize> = (0..t - 1).filter(|&p| loss_mask[p]).collect();
    let n_sup = sup_positions.len();
    let mut grads = GlimmerLoraGrads::zeros_like(lora);
    if n_sup == 0 {
        return Ok((0.0, 0.0, 0, grads));
    }

    let v = cfg.vocab_size;
    let h = cfg.hidden_size;
    for &pos in &sup_positions {
        let target = tokens[pos + 1] as usize;
        if target >= v {
            bail!("target token {target} out of vocab {v}");
        }
    }

    let compute_ref = kl_beta > 0.0 || need_kl_metric;
    if let Some(rsi) = cached_ref_sup_in {
        if rsi.len() != n_sup * h {
            bail!("cached_ref_sup_in len ({}) != n_sup*h ({})", rsi.len(), n_sup * h);
        }
    }
    let ref_sup_in_opt = if compute_ref && cached_ref_sup_in.is_none() {
        let rsi = tail_sup_hidden_no_cache_on(
            cfg, start_layer, layers, output_norm, t, h0, &sup_positions, None, keep_lora, backend,
        )?;
        Some(rsi)
    } else {
        None
    };

    let (cand_sup_in, pre_out_norm, layer_inputs) = tail_sup_hidden_checkpoints_on(
        cfg, start_layer, layers, output_norm, t, h0, &sup_positions, Some(lora), keep_lora, backend,
    )?;
    let om = cfg.output_multiplier;
    let cap = cfg.final_logit_softcapping;

    let inv_n = 1.0 / (n_sup as f64);
    let mut ce_slots = vec![0.0f64; n_sup];
    let mut kl_slots = vec![0.0f64; n_sup];
    let mut d_sup_h = vec![0.0f64; n_sup * h];
    let chunk_cap = HEAD_CHUNK.min(n_sup);
    let mut d_chunk_logits = vec![0.0f64; chunk_cap * v];
    let mut p_ref_chunk = if compute_ref { vec![0.0f64; chunk_cap * v] } else { Vec::new() };
    let mut f64_scratch = Vec::<f64>::new();
    for c0 in (0..n_sup).step_by(HEAD_CHUNK) {
        let c1 = (c0 + HEAD_CHUNK).min(n_sup);
        let c_len = c1 - c0;
        let sup_logits = head_chunk_logits_on(cfg, lm_head, &cand_sup_in[c0 * h..c1 * h], c_len, backend)?;
        let ref_logits_opt = if compute_ref {
            if let Some(rsi) = cached_ref_sup_in {
                f64_scratch.clear();
                f64_scratch.extend(rsi[c0 * h..c1 * h].iter().map(|&x| x as f64));
                Some(head_chunk_logits_on(cfg, lm_head, &f64_scratch, c_len, backend)?)
            } else if let Some(ref rsi) = ref_sup_in_opt {
                Some(head_chunk_logits_on(cfg, lm_head, &rsi[c0 * h..c1 * h], c_len, backend)?)
            } else {
                None
            }
        } else {
            None
        };
        let ce_ptr = unsafe { ce_slots.as_mut_ptr().add(c0) } as usize;
        let kl_ptr = unsafe { kl_slots.as_mut_ptr().add(c0) } as usize;
        let d_ptr = d_chunk_logits.as_mut_ptr() as usize;
        let pr_ptr = p_ref_chunk.as_mut_ptr() as usize;
        par_for(c_len, |ci| {
            let pos = sup_positions[c0 + ci];
            let target = tokens[pos + 1] as usize;
            let row = &sup_logits[ci * v..(ci + 1) * v];
            let d_row = unsafe { std::slice::from_raw_parts_mut((d_ptr as *mut f64).add(ci * v), v) };
            let lse_c = softmax_logsumexp_row(row, d_row);
            let ce_si = (lse_c - row[target]).max(0.0);
            let kl_si = if let Some(ref rl) = ref_logits_opt {
                let r_row = &rl[ci * v..(ci + 1) * v];
                let p_ref = unsafe { std::slice::from_raw_parts_mut((pr_ptr as *mut f64).add(ci * v), v) };
                let lse_r = softmax_logsumexp_row(r_row, p_ref);
                let lse_diff = lse_c - lse_r;
                let mut k = 0.0f64;
                for j in 0..v {
                    let pc = d_row[j];
                    let pr = p_ref[j];
                    if pr > 0.0 {
                        k += pr * ((r_row[j] - row[j]) + lse_diff);
                    }
                    let one_hot = if j == target { 1.0 } else { 0.0 };
                    let mut g = ((1.0 + kl_beta) * pc - one_hot - kl_beta * pr) * inv_n;
                    if cap > 0.0 {
                        let s = row[j] / cap;
                        g *= 1.0 - s * s;
                    }
                    d_row[j] = g * om;
                }
                k.max(0.0)
            } else {
                d_row[target] -= 1.0;
                for j in 0..v {
                    let mut g = d_row[j] * inv_n;
                    if cap > 0.0 {
                        let s = row[j] / cap;
                        g *= 1.0 - s * s;
                    }
                    d_row[j] = g * om;
                }
                0.0
            };
            unsafe {
                *(ce_ptr as *mut f64).add(ci) = ce_si;
                *(kl_ptr as *mut f64).add(ci) = kl_si;
            }
        });
        lm_head.matmul_add_dx_on(
            &d_chunk_logits[..c_len * v],
            c_len,
            &mut d_sup_h[c0 * h..c1 * h],
            backend,
        )?;
    }
    drop(d_chunk_logits);
    let total_ce: f64 = ce_slots.iter().sum();
    let total_kl: f64 = kl_slots.iter().sum();
    let mut d_h = vec![0.0f64; t * h];
    for (si, &pos) in sup_positions.iter().enumerate() {
        d_h[pos * h..(pos + 1) * h].copy_from_slice(&d_sup_h[si * h..(si + 1) * h]);
    }

    let mut d_x = vec![0.0f64; t * h];
    rms_norm_backward(
        &pre_out_norm,
        Some(output_norm),
        cfg.rms_norm_eps,
        t,
        h,
        &d_h,
        &mut d_x,
    );

    let mut first_trainable = cfg.num_hidden_layers;
    for (l, ll) in lora.layers.iter().enumerate() {
        if l >= start_layer && ll.has_any() {
            first_trainable = l;
            break;
        }
    }
    if first_trainable == cfg.num_hidden_layers {
        return Ok((total_ce * inv_n, total_kl * inv_n, n_sup, grads));
    }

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
        m.backward(x, dy, t, dx, &mut throwaway);
    };

    for l in (first_trainable..cfg.num_hidden_layers).rev() {
        let layer = &layers[l - start_layer];
        let ll = &lora.layers[l];
        let kl = keep_lora.map(|k| &k.layers[l]);
        let (_next_x, lc) = forward_layer_inner(
            cfg,
            layer,
            l,
            t,
            &layer_inputs[l - start_layer],
            Some(ll),
            kl,
            backend,
        )?;
        let lg = &mut grads.layers[l];

        let mut d_fo = vec![0.0f64; t * h];
        rms_norm_backward(&lc.fo, Some(&layer.post_ffn_norm), cfg.post_norm_eps, t, h, &d_x, &mut d_fo);
        let mut d_ffn_inp = d_x.clone();

        let mut d_fm = vec![0.0f64; t * inter];
        layer.ff_down_proj.matmul_add_dx_on(&d_fo, t, &mut d_fm, backend)?;
        if let (Some(a), Some(g)) = (&ll.ff_down, &mut lg.ff_down) {
            a.backward(&lc.fm, &d_fo, t, &mut d_fm, g);
        }
        if let Some(a) = kl.and_then(|k| k.ff_down.as_ref()) {
            backward_dx_only(a, &lc.fm, &d_fo, &mut d_fm);
        }

        let mut d_fg = vec![0.0f64; t * inter];
        let mut d_fu = vec![0.0f64; t * inter];
        let dfg_ptr = d_fg.as_mut_ptr() as usize;
        let dfu_ptr = d_fu.as_mut_ptr() as usize;
        par_index_range(t * inter, 32_768, |i0, i1| unsafe {
            let fg_p = dfg_ptr as *mut f64;
            let fu_p = dfu_ptr as *mut f64;
            for idx in i0..i1 {
                let s = sigmoid(lc.fg[idx]);
                let silu_g = lc.fg[idx] * s;
                let d_silu = s * (1.0 + lc.fg[idx] * (1.0 - s));
                *fu_p.add(idx) = d_fm[idx] * silu_g;
                *fg_p.add(idx) = d_fm[idx] * lc.fu[idx] * d_silu;
            }
        });

        let mut d_fn_in = vec![0.0f64; t * h];
        match backend {
            GlimmerBackend::Vulkan(vk) => {
                vk.matmul_add_dx_multi(
                    &[
                        (&d_fg, &layer.ff_gate_proj.data, inter),
                        (&d_fu, &layer.ff_up_proj.data, inter),
                    ],
                    t,
                    h,
                    &mut d_fn_in,
                    false,
                )?;
            }
            _ => {
                layer.ff_gate_proj.matmul_add_dx_on(&d_fg, t, &mut d_fn_in, backend)?;
                layer.ff_up_proj.matmul_add_dx_on(&d_fu, t, &mut d_fn_in, backend)?;
            }
        }
        if let (Some(a), Some(g)) = (&ll.ff_gate, &mut lg.ff_gate) {
            a.backward(&lc.fn_in, &d_fg, t, &mut d_fn_in, g);
        }
        if let Some(a) = kl.and_then(|k| k.ff_gate.as_ref()) {
            backward_dx_only(a, &lc.fn_in, &d_fg, &mut d_fn_in);
        }
        if let (Some(a), Some(g)) = (&ll.ff_up, &mut lg.ff_up) {
            a.backward(&lc.fn_in, &d_fu, t, &mut d_fn_in, g);
        }
        if let Some(a) = kl.and_then(|k| k.ff_up.as_ref()) {
            backward_dx_only(a, &lc.fn_in, &d_fu, &mut d_fn_in);
        }

        rms_norm_backward(&lc.ffn_inp, Some(&layer.pre_ffn_norm), cfg.rms_norm_eps, t, h, &d_fn_in, &mut d_ffn_inp);

        let mut d_ao = vec![0.0f64; t * h];
        rms_norm_backward(&lc.ao, Some(&layer.post_attn_norm), cfg.post_norm_eps, t, h, &d_ffn_inp, &mut d_ao);
        let mut d_inp_sa = d_ffn_inp;

        let mut d_gated = vec![0.0f64; t * qd];
        layer.o_proj.matmul_add_dx_on(&d_ao, t, &mut d_gated, backend)?;
        if let (Some(a), Some(g)) = (&ll.o, &mut lg.o) {
            a.backward(&lc.gated, &d_ao, t, &mut d_gated, g);
        }
        if let Some(a) = kl.and_then(|k| k.o.as_ref()) {
            backward_dx_only(a, &lc.gated, &d_ao, &mut d_gated);
        }

        let mut d_attn_out = vec![0.0f64; t * qd];
        let mut d_gate_pre = vec![0.0f64; t * qd];
        let dao_ptr = d_attn_out.as_mut_ptr() as usize;
        let dgp_ptr = d_gate_pre.as_mut_ptr() as usize;
        par_index_range(t * qd, 32_768, |i0, i1| unsafe {
            let aop = dao_ptr as *mut f64;
            let gpp = dgp_ptr as *mut f64;
            for idx in i0..i1 {
                let g = lc.gate[idx];
                *aop.add(idx) = d_gated[idx] * g;
                *gpp.add(idx) = d_gated[idx] * lc.attn_out[idx] * g * (1.0 - g);
            }
        });

        let window = if cfg.is_sliding(l) {
            Some(cfg.sliding_window)
        } else {
            None
        };
        let (d_qr, d_kr, d_v) = match (backend, lc.attn_lse.as_deref()) {
            (GlimmerBackend::Vulkan(vk), Some(lse)) if hd <= 512 => {
                let item = VkAttnItem {
                    prefix_len: 0,
                    block_len: t,
                    k_all: &lc.kr,
                    v_all: &lc.v,
                };
                vk.attn_bwd(
                    &lc.qr,
                    &lc.attn_out,
                    &d_attn_out,
                    lse,
                    &[item],
                    n_heads,
                    n_kv,
                    hd,
                    false,
                    window,
                    attn_scale,
                )?
            }
            _ => {
                let mut d_qr = vec![0.0f64; t * qd];
                let mut d_kr = vec![0.0f64; t * kvd];
                let mut d_v = vec![0.0f64; t * kvd];
                let mut kr_heads = vec![vec![0.0f64; t * hd]; n_heads];
                let mut v_heads = vec![vec![0.0f64; t * hd]; n_heads];
                let d_qr_ptr = d_qr.as_mut_ptr() as usize;
                let kr_head_ptrs: Vec<usize> =
                    kr_heads.iter_mut().map(|v| v.as_mut_ptr() as usize).collect();
                let v_head_ptrs: Vec<usize> =
                    v_heads.iter_mut().map(|v| v.as_mut_ptr() as usize).collect();
                par_for(n_heads, |qh| {
                    let kvh = qh / g_size;
                    let mut probs = Vec::<f64>::new();
                    let mut d_probs = Vec::<f64>::new();
                    let d_qr_raw = d_qr_ptr as *mut f64;
                    let d_kr_h = unsafe {
                        std::slice::from_raw_parts_mut(kr_head_ptrs[qh] as *mut f64, t * hd)
                    };
                    let d_v_h = unsafe {
                        std::slice::from_raw_parts_mut(v_head_ptrs[qh] as *mut f64, t * hd)
                    };
                    for i in 0..t {
                        let s_start = window.map(|w| i.saturating_sub(w - 1)).unwrap_or(0);
                        let len = i - s_start + 1;
                        probs.clear();
                        probs.resize(len, 0.0);
                        let mut max_s = f64::NEG_INFINITY;
                        let q_off = i * qd + qh * hd;
                        for (idx, j) in (s_start..=i).enumerate() {
                            let k_off = j * kvd + kvh * hd;
                            let mut dot = 0.0f64;
                            for d in 0..hd {
                                dot += lc.qr[q_off + d] * lc.kr[k_off + d];
                            }
                            let s = dot * attn_scale;
                            probs[idx] = s;
                            if s > max_s {
                                max_s = s;
                            }
                        }
                        let mut sum_e = 0.0f64;
                        for p in &mut probs {
                            *p = (*p - max_s).exp();
                            sum_e += *p;
                        }
                        let inv_e = 1.0 / sum_e;
                        for p in &mut probs {
                            *p *= inv_e;
                        }
                        let out_off = i * qd + qh * hd;
                        d_probs.clear();
                        d_probs.resize(len, 0.0);
                        let mut dot_dp = 0.0f64;
                        for (idx, j) in (s_start..=i).enumerate() {
                            let v_off = j * kvd + kvh * hd;
                            let h_off = j * hd;
                            let p_idx = probs[idx];
                            let mut dp = 0.0f64;
                            for d in 0..hd {
                                let da = d_attn_out[out_off + d];
                                dp += da * lc.v[v_off + d];
                                d_v_h[h_off + d] += p_idx * da;
                            }
                            d_probs[idx] = dp;
                            dot_dp += p_idx * dp;
                        }
                        for (idx, j) in (s_start..=i).enumerate() {
                            let ds = probs[idx] * (d_probs[idx] - dot_dp) * attn_scale;
                            let k_off = j * kvd + kvh * hd;
                            let h_off = j * hd;
                            unsafe {
                                for d in 0..hd {
                                    *d_qr_raw.add(q_off + d) += ds * lc.kr[k_off + d];
                                    d_kr_h[h_off + d] += ds * lc.qr[q_off + d];
                                }
                            }
                        }
                    }
                });
                for qh in 0..n_heads {
                    let kvh = qh / g_size;
                    let kr_h = &kr_heads[qh];
                    let v_h = &v_heads[qh];
                    for j in 0..t {
                        let k_off = j * kvd + kvh * hd;
                        let h_off = j * hd;
                        for d in 0..hd {
                            d_kr[k_off + d] += kr_h[h_off + d];
                            d_v[k_off + d] += v_h[h_off + d];
                        }
                    }
                }
                (d_qr, d_kr, d_v)
            }
        };

        let (mut d_qn, mut d_kn) = (d_qr, d_kr);
        if let Some(theta) = cfg.rope_theta(l) {
            apply_rotate_half_rope(&mut d_qn, t, n_heads, hd, theta, true);
            apply_rotate_half_rope(&mut d_kn, t, n_kv, hd, theta, true);
        }

        for s in &mut d_qn {
            *s *= cfg.qk_scale_factor;
        }
        let mut d_q = vec![0.0f64; t * qd];
        let mut d_k = vec![0.0f64; t * kvd];
        rms_norm_backward(&lc.q, None, cfg.rms_norm_eps, t * n_heads, hd, &d_qn, &mut d_q);
        rms_norm_backward(&lc.k, None, cfg.rms_norm_eps, t * n_kv, hd, &d_kn, &mut d_k);

        let mut d_attn_inp = vec![0.0f64; t * h];
        match backend {
            GlimmerBackend::Vulkan(vk) => {
                vk.matmul_add_dx_multi(
                    &[
                        (&d_q, &layer.q_proj.data, qd),
                        (&d_k, &layer.k_proj.data, kvd),
                        (&d_v, &layer.v_proj.data, kvd),
                        (&d_gate_pre, &layer.gate_proj.data, qd),
                    ],
                    t,
                    h,
                    &mut d_attn_inp,
                    false,
                )?;
            }
            _ => {
                layer.q_proj.matmul_add_dx_on(&d_q, t, &mut d_attn_inp, backend)?;
                layer.k_proj.matmul_add_dx_on(&d_k, t, &mut d_attn_inp, backend)?;
                layer.v_proj.matmul_add_dx_on(&d_v, t, &mut d_attn_inp, backend)?;
                layer.gate_proj.matmul_add_dx_on(&d_gate_pre, t, &mut d_attn_inp, backend)?;
            }
        }
        if let (Some(a), Some(g)) = (&ll.q, &mut lg.q) {
            a.backward(&lc.attn_inp, &d_q, t, &mut d_attn_inp, g);
        }
        if let Some(a) = kl.and_then(|k| k.q.as_ref()) {
            backward_dx_only(a, &lc.attn_inp, &d_q, &mut d_attn_inp);
        }
        if let (Some(a), Some(g)) = (&ll.k, &mut lg.k) {
            a.backward(&lc.attn_inp, &d_k, t, &mut d_attn_inp, g);
        }
        if let Some(a) = kl.and_then(|k| k.k.as_ref()) {
            backward_dx_only(a, &lc.attn_inp, &d_k, &mut d_attn_inp);
        }
        if let (Some(a), Some(g)) = (&ll.v, &mut lg.v) {
            a.backward(&lc.attn_inp, &d_v, t, &mut d_attn_inp, g);
        }
        if let Some(a) = kl.and_then(|k| k.v.as_ref()) {
            backward_dx_only(a, &lc.attn_inp, &d_v, &mut d_attn_inp);
        }
        if let (Some(a), Some(g)) = (&ll.gate, &mut lg.gate) {
            a.backward(&lc.attn_inp, &d_gate_pre, t, &mut d_attn_inp, g);
        }
        if let Some(a) = kl.and_then(|k| k.gate.as_ref()) {
            backward_dx_only(a, &lc.attn_inp, &d_gate_pre, &mut d_attn_inp);
        }

        rms_norm_backward(&lc.inp_sa, Some(&layer.input_norm), cfg.rms_norm_eps, t, h, &d_attn_inp, &mut d_inp_sa);
        d_x = d_inp_sa;
    }

    Ok((total_ce * inv_n, total_kl * inv_n, n_sup, grads))
}

pub(crate) struct LayerCache {
    pub(crate) inp_sa: Vec<f64>,
    pub(crate) attn_inp: Vec<f64>,
    pub(crate) q: Vec<f64>,
    pub(crate) k: Vec<f64>,
    pub(crate) qr: Vec<f64>,
    pub(crate) kr: Vec<f64>,
    pub(crate) v: Vec<f64>,
    pub(crate) attn_out: Vec<f64>,
    pub(crate) attn_lse: Option<Vec<f32>>,
    pub(crate) gate: Vec<f64>,
    pub(crate) gated: Vec<f64>,
    pub(crate) ao: Vec<f64>,
    pub(crate) ffn_inp: Vec<f64>,
    pub(crate) fn_in: Vec<f64>,
    pub(crate) fg: Vec<f64>,
    pub(crate) fu: Vec<f64>,
    pub(crate) fm: Vec<f64>,
    pub(crate) fo: Vec<f64>,
}

struct ForwardCache {
    pre_out_norm: Vec<f64>,
    #[allow(dead_code)]
    layers: Vec<LayerCache>,
}

/// Which projections carry trainable LoRA matrices.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct GlimmerLoraTargets {
    pub q: bool,
    pub k: bool,
    pub v: bool,
    pub gate: bool,
    pub o: bool,
    pub ff_gate: bool,
    pub ff_up: bool,
    pub ff_down: bool,
}

impl GlimmerLoraTargets {
    pub fn all() -> Self {
        Self {
            q: true,
            k: true,
            v: true,
            gate: true,
            o: true,
            ff_gate: true,
            ff_up: true,
            ff_down: true,
        }
    }

    pub fn attn_only() -> Self {
        Self {
            q: true,
            k: true,
            v: true,
            gate: true,
            o: true,
            ff_gate: false,
            ff_up: false,
            ff_down: false,
        }
    }

    /// Extra & Register-Kit recipe: `self_attn.o_proj` only.
    pub fn o_proj_only() -> Self {
        Self {
            q: false,
            k: false,
            v: false,
            gate: false,
            o: true,
            ff_gate: false,
            ff_up: false,
            ff_down: false,
        }
    }
}

/// One rank-`r` LoRA factor pair: `delta = scale * (x @ A^T) @ B^T`.
/// `A`: `[r, in_dim]`, `B`: `[out_dim, r]`.
#[derive(Clone, Debug)]
pub struct GlimmerLoraMat {
    pub in_dim: usize,
    pub out_dim: usize,
    pub rank: usize,
    pub scale: f64,
    pub a: Vec<f32>,
    pub b: Vec<f32>,
}

#[derive(Clone, Debug)]
pub struct GlimmerLoraMatGrad {
    pub a: Vec<f64>,
    pub b: Vec<f64>,
}

impl GlimmerLoraMat {
    pub fn new(in_dim: usize, out_dim: usize, rank: usize, alpha: f64, rng: &mut ChaCha8Rng) -> Self {
        let bound = (1.0 / in_dim.max(1) as f64).sqrt() as f32;
        let a: Vec<f32> = (0..rank * in_dim)
            .map(|_| (rng.next_u32() as f32 / u32::MAX as f32 * 2.0 - 1.0) * bound)
            .collect();
        Self {
            in_dim,
            out_dim,
            rank,
            scale: alpha / rank.max(1) as f64,
            a,
            b: vec![0.0; out_dim * rank],
        }
    }

    pub fn add_forward(&self, x: &[f64], t: usize, y: &mut [f64]) {
        if t == 0 || self.rank == 0 || self.out_dim == 0 {
            return;
        }
        let in_dim = self.in_dim;
        let out_dim = self.out_dim;
        let rank = self.rank;
        let scale = self.scale;
        let a = self.a.as_slice();
        let b = self.b.as_slice();
        let work = t.saturating_mul(rank).saturating_mul(in_dim + out_dim);
        let n_workers = parallel_workers(work, t, 262_144);
        let run_rows = |x_ch: &[f64], y_ch: &mut [f64]| {
            let rows = x_ch.len() / in_dim;
            let mut z = vec![0.0f64; rows * rank];
            for i in 0..rows {
                let xr = &x_ch[i * in_dim..(i + 1) * in_dim];
                let zr = &mut z[i * rank..(i + 1) * rank];
                for r in 0..rank {
                    zr[r] = dot_f64_f32(xr, &a[r * in_dim..(r + 1) * in_dim]) * scale;
                }
            }
            for i in 0..rows {
                let zr = &z[i * rank..(i + 1) * rank];
                let yr = &mut y_ch[i * out_dim..(i + 1) * out_dim];
                for o in 0..out_dim {
                    yr[o] += dot_f64_f32(zr, &b[o * rank..(o + 1) * rank]);
                }
            }
        };
        if n_workers <= 1 {
            run_rows(&x[..t * in_dim], &mut y[..t * out_dim]);
        } else {
            let rows_per = t.div_ceil(n_workers);
            let y_ptr = y.as_mut_ptr() as usize;
            par_for(t.div_ceil(rows_per), |wi| {
                let r0 = wi * rows_per;
                let r1 = (r0 + rows_per).min(t);
                let x_ch = &x[r0 * in_dim..r1 * in_dim];
                let y_ch = unsafe {
                    std::slice::from_raw_parts_mut(
                        (y_ptr as *mut f64).add(r0 * out_dim),
                        (r1 - r0) * out_dim,
                    )
                };
                run_rows(x_ch, y_ch);
            });
        }
    }

    pub fn backward(
        &self,
        x: &[f64],
        dy: &[f64],
        t: usize,
        dx: &mut [f64],
        grad: &mut GlimmerLoraMatGrad,
    ) {
        if t == 0 || self.rank == 0 || self.out_dim == 0 {
            return;
        }
        let in_dim = self.in_dim;
        let out_dim = self.out_dim;
        let rank = self.rank;
        let scale = self.scale;
        let a = self.a.as_slice();
        let b = self.b.as_slice();
        let work = t.saturating_mul(rank).saturating_mul(in_dim + out_dim);
        let workers_t = parallel_workers(work, t, 262_144);
        if workers_t <= 1 && parallel_workers(work, out_dim, 262_144) <= 1 {
            let mut z = vec![0.0f64; rank];
            let mut dz = vec![0.0f64; rank];
            for i in 0..t {
                let xr = &x[i * in_dim..(i + 1) * in_dim];
                let dyr = &dy[i * out_dim..(i + 1) * out_dim];
                let dxr = &mut dx[i * in_dim..(i + 1) * in_dim];
                for r in 0..rank {
                    z[r] = dot_f64_f32(xr, &a[r * in_dim..(r + 1) * in_dim]) * scale;
                }
                dz.fill(0.0);
                for o in 0..out_dim {
                    let g = dyr[o];
                    if g == 0.0 {
                        continue;
                    }
                    let br = &b[o * rank..(o + 1) * rank];
                    let gbr = &mut grad.b[o * rank..(o + 1) * rank];
                    for r in 0..rank {
                        gbr[r] += g * z[r];
                        dz[r] += g * br[r] as f64;
                    }
                }
                for r in 0..rank {
                    let dza = dz[r] * scale;
                    let ar = &a[r * in_dim..(r + 1) * in_dim];
                    let gar = &mut grad.a[r * in_dim..(r + 1) * in_dim];
                    for c in 0..in_dim {
                        gar[c] += dza * xr[c];
                        dxr[c] += dza * ar[c] as f64;
                    }
                }
            }
            return;
        }

        // 1. Compute z[t, r] = (x @ A^T) * scale across disjoint token rows.
        let mut z = vec![0.0f64; t * rank];
        {
            let rows_per = t.div_ceil(workers_t);
            let n_ch = t.div_ceil(rows_per);
            let z_ptr = z.as_mut_ptr() as usize;
            par_for(n_ch, |wi| {
                let r0 = wi * rows_per;
                let r1 = (r0 + rows_per).min(t);
                for i in r0..r1 {
                    let xr = &x[i * in_dim..(i + 1) * in_dim];
                    let zr = unsafe {
                        std::slice::from_raw_parts_mut((z_ptr as *mut f64).add(i * rank), rank)
                    };
                    for r in 0..rank {
                        zr[r] = dot_f64_f32(xr, &a[r * in_dim..(r + 1) * in_dim]) * scale;
                    }
                }
            });
        }

        // 2. Compute grad.b[out_dim, rank] and partial dz[t, rank] across disjoint output rows.
        let workers_o = parallel_workers(t.saturating_mul(out_dim).saturating_mul(rank), out_dim, 262_144);
        let o_per = out_dim.div_ceil(workers_o);
        let n_o_ch = out_dim.div_ceil(o_per);
        let mut dz_partials: Vec<f64> = vec![0.0f64; n_o_ch * t * rank];
        let gb_ptr = grad.b.as_mut_ptr() as usize;
        let dzp_ptr = dz_partials.as_mut_ptr() as usize;
        par_for(n_o_ch, |wi| {
            let o0 = wi * o_per;
            let o1 = (o0 + o_per).min(out_dim);
            let dz_loc = unsafe {
                std::slice::from_raw_parts_mut((dzp_ptr as *mut f64).add(wi * t * rank), t * rank)
            };
            for o in o0..o1 {
                let br = &b[o * rank..(o + 1) * rank];
                let gbr = unsafe {
                    std::slice::from_raw_parts_mut((gb_ptr as *mut f64).add(o * rank), rank)
                };
                for i in 0..t {
                    let g = dy[i * out_dim + o];
                    if g == 0.0 {
                        continue;
                    }
                    let zr = &z[i * rank..(i + 1) * rank];
                    let dzr = &mut dz_loc[i * rank..(i + 1) * rank];
                    for r in 0..rank {
                        gbr[r] += g * zr[r];
                        dzr[r] += g * br[r] as f64;
                    }
                }
            }
        });
        let mut dza = vec![0.0f64; t * rank];
        for wi in 0..n_o_ch {
            let p = &dz_partials[wi * t * rank..(wi + 1) * t * rank];
            for (dst, &src) in dza.iter_mut().zip(p.iter()) {
                *dst += src;
            }
        }
        for v in &mut dza {
            *v *= scale;
        }

        // 3. Accumulate grad.a[rank, in_dim] (disjoint rank rows) and dx[t, in_dim] (disjoint token rows)
        //    in a single pool dispatch.
        let workers_r = parallel_workers(t.saturating_mul(rank).saturating_mul(in_dim), rank, 262_144);
        let r_per = rank.div_ceil(workers_r);
        let n_r_ch = rank.div_ceil(r_per);
        let d_rows_per = t.div_ceil(workers_t);
        let n_i_ch = t.div_ceil(d_rows_per);
        let ga_ptr = grad.a.as_mut_ptr() as usize;
        let dx_ptr = dx.as_mut_ptr() as usize;
        par_for(n_r_ch + n_i_ch, |task| {
            if task < n_r_ch {
                let r0 = task * r_per;
                let r1 = (r0 + r_per).min(rank);
                for r in r0..r1 {
                    let gar = unsafe {
                        std::slice::from_raw_parts_mut((ga_ptr as *mut f64).add(r * in_dim), in_dim)
                    };
                    for i in 0..t {
                        let d = dza[i * rank + r];
                        if d == 0.0 {
                            continue;
                        }
                        axpy_f64_f64(gar, &x[i * in_dim..(i + 1) * in_dim], d);
                    }
                }
            } else {
                let wi = task - n_r_ch;
                let i0 = wi * d_rows_per;
                let i1 = (i0 + d_rows_per).min(t);
                for i in i0..i1 {
                    let dxr = unsafe {
                        std::slice::from_raw_parts_mut((dx_ptr as *mut f64).add(i * in_dim), in_dim)
                    };
                    let dzar = &dza[i * rank..(i + 1) * rank];
                    for r in 0..rank {
                        let d = dzar[r];
                        if d == 0.0 {
                            continue;
                        }
                        axpy_f64_f32(dxr, &a[r * in_dim..(r + 1) * in_dim], d);
                    }
                }
            }
        });
    }

    pub fn zero_grad(&self) -> GlimmerLoraMatGrad {
        GlimmerLoraMatGrad {
            a: vec![0.0; self.a.len()],
            b: vec![0.0; self.b.len()],
        }
    }
}

#[derive(Clone, Debug)]
pub struct LayerLora {
    pub q: Option<GlimmerLoraMat>,
    pub k: Option<GlimmerLoraMat>,
    pub v: Option<GlimmerLoraMat>,
    pub gate: Option<GlimmerLoraMat>,
    pub o: Option<GlimmerLoraMat>,
    pub ff_gate: Option<GlimmerLoraMat>,
    pub ff_up: Option<GlimmerLoraMat>,
    pub ff_down: Option<GlimmerLoraMat>,
}

#[derive(Clone, Debug)]
pub struct LayerLoraGrads {
    pub q: Option<GlimmerLoraMatGrad>,
    pub k: Option<GlimmerLoraMatGrad>,
    pub v: Option<GlimmerLoraMatGrad>,
    pub gate: Option<GlimmerLoraMatGrad>,
    pub o: Option<GlimmerLoraMatGrad>,
    pub ff_gate: Option<GlimmerLoraMatGrad>,
    pub ff_up: Option<GlimmerLoraMatGrad>,
    pub ff_down: Option<GlimmerLoraMatGrad>,
}

#[derive(Clone, Debug)]
pub struct GlimmerLora {
    pub rank: usize,
    pub alpha: f64,
    pub layers: Vec<LayerLora>,
}

#[derive(Clone, Debug)]
pub struct GlimmerLoraGrads {
    pub layers: Vec<LayerLoraGrads>,
}

impl LayerLora {
    pub fn has_any(&self) -> bool {
        self.q.is_some()
            || self.k.is_some()
            || self.v.is_some()
            || self.gate.is_some()
            || self.o.is_some()
            || self.ff_gate.is_some()
            || self.ff_up.is_some()
            || self.ff_down.is_some()
    }
}

impl GlimmerLora {
    pub fn init(
        cfg: &GlimmerConfig,
        rank: usize,
        alpha: f64,
        targets: &GlimmerLoraTargets,
        seed: u64,
    ) -> Self {
        Self::init_layers(cfg, 0, cfg.num_hidden_layers.saturating_sub(1), rank, alpha, targets, seed)
    }

    /// Initialize trainable LoRA matrices strictly on inclusive layer range `start..=end`.
    /// Layers outside the range carry `None` everywhere so backward stops early at `start`.
    pub fn init_layers(
        cfg: &GlimmerConfig,
        start: usize,
        end: usize,
        rank: usize,
        alpha: f64,
        targets: &GlimmerLoraTargets,
        seed: u64,
    ) -> Self {
        let mut rng = ChaCha8Rng::seed_from_u64(seed);
        let h = cfg.hidden_size;
        let inter = cfg.intermediate_size;
        let qd = cfg.q_dim();
        let kvd = cfg.kv_dim();
        let opt = |on: bool, i: usize, o: usize, rng: &mut ChaCha8Rng| {
            on.then(|| GlimmerLoraMat::new(i, o, rank, alpha, rng))
        };
        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for l in 0..cfg.num_hidden_layers {
            let active = l >= start && l <= end;
            layers.push(LayerLora {
                q: opt(active && targets.q, h, qd, &mut rng),
                k: opt(active && targets.k, h, kvd, &mut rng),
                v: opt(active && targets.v, h, kvd, &mut rng),
                gate: opt(active && targets.gate, h, qd, &mut rng),
                o: opt(active && targets.o, qd, h, &mut rng),
                ff_gate: opt(active && targets.ff_gate, h, inter, &mut rng),
                ff_up: opt(active && targets.ff_up, h, inter, &mut rng),
                ff_down: opt(active && targets.ff_down, inter, h, &mut rng),
            });
        }
        Self {
            rank,
            alpha,
            layers,
        }
    }

    /// Initialize trainable LoRA matrices strictly on the given `draft_layer_ids` subset.
    pub fn init_draft_layers(
        cfg: &GlimmerConfig,
        draft_layer_ids: &[usize],
        rank: usize,
        alpha: f64,
        targets: &GlimmerLoraTargets,
        seed: u64,
    ) -> Self {
        let mut rng = ChaCha8Rng::seed_from_u64(seed);
        let h = cfg.hidden_size;
        let inter = cfg.intermediate_size;
        let qd = cfg.q_dim();
        let kvd = cfg.kv_dim();
        let opt = |on: bool, i: usize, o: usize, rng: &mut ChaCha8Rng| {
            on.then(|| GlimmerLoraMat::new(i, o, rank, alpha, rng))
        };
        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for l in 0..cfg.num_hidden_layers {
            let active = draft_layer_ids.contains(&l);
            layers.push(LayerLora {
                q: opt(active && targets.q, h, qd, &mut rng),
                k: opt(active && targets.k, h, kvd, &mut rng),
                v: opt(active && targets.v, h, kvd, &mut rng),
                gate: opt(active && targets.gate, h, qd, &mut rng),
                o: opt(active && targets.o, qd, h, &mut rng),
                ff_gate: opt(active && targets.ff_gate, h, inter, &mut rng),
                ff_up: opt(active && targets.ff_up, h, inter, &mut rng),
                ff_down: opt(active && targets.ff_down, inter, h, &mut rng),
            });
        }
        Self {
            rank,
            alpha,
            layers,
        }
    }

    pub fn for_each_mut(&mut self, mut f: impl FnMut(&mut GlimmerLoraMat)) {
        for l in &mut self.layers {
            for m in [
                &mut l.q,
                &mut l.k,
                &mut l.v,
                &mut l.gate,
                &mut l.o,
                &mut l.ff_gate,
                &mut l.ff_up,
                &mut l.ff_down,
            ] {
                if let Some(mat) = m {
                    f(mat);
                }
            }
        }
    }

    /// Return HF/PEFT-layout `(name, shape, data)` pairs for safetensors export.
    pub fn export_named(&self) -> Vec<(String, Vec<usize>, Vec<f32>)> {
        let mut out = Vec::new();
        for (i, l) in self.layers.iter().enumerate() {
            let entries = [
                ("self_attn.q_proj", &l.q),
                ("self_attn.k_proj", &l.k),
                ("self_attn.v_proj", &l.v),
                ("self_attn.gate_proj", &l.gate),
                ("self_attn.o_proj", &l.o),
                ("mlp.gate_proj", &l.ff_gate),
                ("mlp.up_proj", &l.ff_up),
                ("mlp.down_proj", &l.ff_down),
            ];
            for (suffix, opt) in entries {
                if let Some(m) = opt {
                    let base = format!("base_model.model.model.language_model.layers.{i}.{suffix}");
                    out.push((
                        format!("{base}.lora_A.weight"),
                        vec![m.rank, m.in_dim],
                        m.a.clone(),
                    ));
                    out.push((
                        format!("{base}.lora_B.weight"),
                        vec![m.out_dim, m.rank],
                        m.b.clone(),
                    ));
                }
            }
        }
        out
    }
}

impl GlimmerLoraGrads {
    pub fn zeros_like(lora: &GlimmerLora) -> Self {
        Self {
            layers: lora
                .layers
                .iter()
                .map(|l| LayerLoraGrads {
                    q: l.q.as_ref().map(|m| m.zero_grad()),
                    k: l.k.as_ref().map(|m| m.zero_grad()),
                    v: l.v.as_ref().map(|m| m.zero_grad()),
                    gate: l.gate.as_ref().map(|m| m.zero_grad()),
                    o: l.o.as_ref().map(|m| m.zero_grad()),
                    ff_gate: l.ff_gate.as_ref().map(|m| m.zero_grad()),
                    ff_up: l.ff_up.as_ref().map(|m| m.zero_grad()),
                    ff_down: l.ff_down.as_ref().map(|m| m.zero_grad()),
                })
                .collect(),
        }
    }

    pub fn add_scaled(&mut self, other: &GlimmerLoraGrads, scale: f64) {
        let work: usize = self
            .layers
            .iter()
            .map(|l| {
                [&l.q, &l.k, &l.v, &l.gate, &l.o, &l.ff_gate, &l.ff_up, &l.ff_down]
                    .into_iter()
                    .filter_map(|o| o.as_ref().map(|g| g.a.len() + g.b.len()))
                    .sum::<usize>()
            })
            .sum();
        let update_layer = |dst: &mut LayerLoraGrads, src: &LayerLoraGrads| {
            for (dm, sm) in [
                (&mut dst.q, &src.q),
                (&mut dst.k, &src.k),
                (&mut dst.v, &src.v),
                (&mut dst.gate, &src.gate),
                (&mut dst.o, &src.o),
                (&mut dst.ff_gate, &src.ff_gate),
                (&mut dst.ff_up, &src.ff_up),
                (&mut dst.ff_down, &src.ff_down),
            ] {
                if let (Some(dg), Some(sg)) = (dm, sm) {
                    axpy_f64_f64(&mut dg.a, &sg.a, scale);
                    axpy_f64_f64(&mut dg.b, &sg.b, scale);
                }
            }
        };
        let n_workers = parallel_workers(work, self.layers.len(), 262_144);
        if n_workers <= 1 {
            for (dst, src) in self.layers.iter_mut().zip(&other.layers) {
                update_layer(dst, src);
            }
        } else {
            let chunk = self.layers.len().div_ceil(n_workers);
            let dst_ptr = self.layers.as_mut_ptr() as usize;
            let src_ref = &other.layers;
            par_for(self.layers.len().div_ceil(chunk), |wi| {
                let l0 = wi * chunk;
                let l1 = (l0 + chunk).min(src_ref.len());
                let dc = unsafe {
                    std::slice::from_raw_parts_mut((dst_ptr as *mut LayerLoraGrads).add(l0), l1 - l0)
                };
                for (dst, src) in dc.iter_mut().zip(&src_ref[l0..l1]) {
                    update_layer(dst, src);
                }
            });
        }
    }

    /// Zero all active gradient buffers in place (parallelized across layers), avoiding
    /// per-step reallocation and page-fault churn.
    pub fn clear(&mut self) {
        let clear_layer = |l: &mut LayerLoraGrads| {
            for opt in [
                &mut l.q,
                &mut l.k,
                &mut l.v,
                &mut l.gate,
                &mut l.o,
                &mut l.ff_gate,
                &mut l.ff_up,
                &mut l.ff_down,
            ] {
                if let Some(g) = opt {
                    g.a.fill(0.0);
                    g.b.fill(0.0);
                }
            }
        };
        let work: usize = self
            .layers
            .iter()
            .map(|l| {
                [&l.q, &l.k, &l.v, &l.gate, &l.o, &l.ff_gate, &l.ff_up, &l.ff_down]
                    .into_iter()
                    .filter_map(|o| o.as_ref().map(|g| g.a.len() + g.b.len()))
                    .sum::<usize>()
            })
            .sum();
        let n_workers = parallel_workers(work, self.layers.len(), 262_144);
        if n_workers <= 1 {
            for l in &mut self.layers {
                clear_layer(l);
            }
        } else {
            let chunk = self.layers.len().div_ceil(n_workers);
            let dst_ptr = self.layers.as_mut_ptr() as usize;
            let n_layers = self.layers.len();
            par_for(n_layers.div_ceil(chunk), |wi| {
                let l0 = wi * chunk;
                let l1 = (l0 + chunk).min(n_layers);
                let dc = unsafe {
                    std::slice::from_raw_parts_mut((dst_ptr as *mut LayerLoraGrads).add(l0), l1 - l0)
                };
                for l in dc {
                    clear_layer(l);
                }
            });
        }
    }
}

thread_local! {
    static IN_GLIMMER_POOL: Cell<bool> = const { Cell::new(false) };
}

struct PoolState {
    gen: u64,
    next: usize,
    total: usize,
    remaining: usize,
    active: bool,
    func: Option<fn(*const (), usize)>,
    ctx: usize,
    panicked: bool,
}

struct GlimmerPool {
    lock: Mutex<PoolState>,
    work_cv: Condvar,
    done_cv: Condvar,
}

fn call_job<F: Fn(usize) + Sync>(ctx: *const (), idx: usize) {
    // Soundness: caller blocks until `remaining == 0`, so `ctx` outlives every invocation.
    let f = unsafe { &*(ctx as *const F) };
    f(idx);
}

fn global_pool() -> &'static Arc<GlimmerPool> {
    static POOL: OnceLock<Arc<GlimmerPool>> = OnceLock::new();
    POOL.get_or_init(|| {
        let n_threads = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
            .clamp(1, 32);
        let pool = Arc::new(GlimmerPool {
            lock: Mutex::new(PoolState {
                gen: 0,
                next: 0,
                total: 0,
                remaining: 0,
                active: false,
                func: None,
                ctx: 0,
                panicked: false,
            }),
            work_cv: Condvar::new(),
            done_cv: Condvar::new(),
        });
        for _ in 1..n_threads {
            let p = Arc::clone(&pool);
            std::thread::Builder::new()
                .name("glimmer-par".into())
                .spawn(move || {
                    IN_GLIMMER_POOL.with(|f| f.set(true));
                    let mut seen_gen = 0u64;
                    loop {
                        let (func, ctx, idx) = {
                            let mut st = p.lock.lock().unwrap();
                            loop {
                                if st.gen != seen_gen && st.next < st.total {
                                    let idx = st.next;
                                    st.next += 1;
                                    break (st.func.unwrap(), st.ctx, idx);
                                }
                                seen_gen = st.gen;
                                st = p.work_cv.wait(st).unwrap();
                            }
                        };
                        let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                            func(ctx as *const (), idx);
                        }));
                        let mut st = p.lock.lock().unwrap();
                        if res.is_err() {
                            st.panicked = true;
                        }
                        st.remaining -= 1;
                        if st.remaining == 0 {
                            p.done_cv.notify_all();
                        }
                    }
                })
                .expect("spawn glimmer-par worker");
        }
        pool
    })
}

/// Run `f(0..tasks)` across the persistent process-wide worker pool (caller participates).
/// Re-entrant calls fall back cleanly to inline serial execution without deadlocking.
pub(crate) fn par_for<F: Fn(usize) + Sync>(tasks: usize, f: F) {
    if tasks <= 1 || IN_GLIMMER_POOL.with(Cell::get) {
        for i in 0..tasks {
            f(i);
        }
        return;
    }
    let pool = global_pool();
    // Serialize concurrent external callers via `active` until teardown finishes.
    let mut st = pool.lock.lock().unwrap();
    while st.active || st.remaining > 0 {
        st = pool.done_cv.wait(st).unwrap();
    }
    IN_GLIMMER_POOL.with(|flag| flag.set(true));
    st.active = true;
    st.gen = st.gen.wrapping_add(1);
    st.next = 0;
    st.total = tasks;
    st.remaining = tasks;
    st.func = Some(call_job::<F>);
    st.ctx = (&f as *const F) as usize;
    st.panicked = false;
    pool.work_cv.notify_all();
    drop(st);

    let mut caller_panic = false;
    loop {
        let idx = {
            let mut st = pool.lock.lock().unwrap();
            if st.next < st.total {
                let i = st.next;
                st.next += 1;
                Some(i)
            } else {
                None
            }
        };
        let Some(i) = idx else { break };
        if std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| f(i))).is_err() {
            caller_panic = true;
        }
        let mut st = pool.lock.lock().unwrap();
        if caller_panic {
            st.panicked = true;
        }
        st.remaining -= 1;
        if st.remaining == 0 {
            pool.done_cv.notify_all();
        }
    }

    let mut st = pool.lock.lock().unwrap();
    while st.remaining > 0 {
        st = pool.done_cv.wait(st).unwrap();
    }
    let panicked = st.panicked;
    st.func = None;
    st.ctx = 0;
    st.active = false;
    pool.done_cv.notify_all();
    drop(st);
    IN_GLIMMER_POOL.with(|flag| flag.set(false));
    if panicked {
        panic!("glimmer parallel worker panicked");
    }
}

/// Choose worker count for `items` independent units doing `work` total scalar operations.
#[inline]
pub(crate) fn parallel_workers(work: usize, items: usize, min_work: usize) -> usize {
    if work < min_work || items <= 1 {
        return 1;
    }
    std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
        .min(items)
        .max(1)
}

#[inline]
pub(crate) fn dot_f64_f32(x: &[f64], w: &[f32]) -> f64 {
    debug_assert_eq!(x.len(), w.len());
    let n = x.len();
    let mut a0 = 0.0f64;
    let mut a1 = 0.0f64;
    let mut a2 = 0.0f64;
    let mut a3 = 0.0f64;
    let mut i = 0usize;
    while i + 4 <= n {
        a0 += x[i] * w[i] as f64;
        a1 += x[i + 1] * w[i + 1] as f64;
        a2 += x[i + 2] * w[i + 2] as f64;
        a3 += x[i + 3] * w[i + 3] as f64;
        i += 4;
    }
    let mut acc = (a0 + a1) + (a2 + a3);
    while i < n {
        acc += x[i] * w[i] as f64;
        i += 1;
    }
    acc
}

#[inline]
pub(crate) fn axpy_f64_f64(dst: &mut [f64], src: &[f64], alpha: f64) {
    for (d, &s) in dst.iter_mut().zip(src) {
        *d += alpha * s;
    }
}

#[inline]
pub(crate) fn axpy_f64_f32(dst: &mut [f64], src: &[f32], alpha: f64) {
    for (d, &s) in dst.iter_mut().zip(src) {
        *d += alpha * s as f64;
    }
}

#[inline]
pub(crate) fn sigmoid(x: f64) -> f64 {
    if x >= 0.0 {
        let e = (-x).exp();
        1.0 / (1.0 + e)
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

pub(crate) fn rms_norm_forward(x: &[f64], weight: Option<&[f32]>, eps: f64, rows: usize, dim: usize) -> Vec<f64> {
    let n = rows * dim;
    let mut y = Vec::<f64>::with_capacity(n);
    let y_ptr = y.spare_capacity_mut().as_mut_ptr() as usize;
    let inv_d = 1.0 / (dim as f64);
    let run_range = |r0: usize, r1: usize| {
        for r in r0..r1 {
            let xr = &x[r * dim..(r + 1) * dim];
            let yr = unsafe {
                std::slice::from_raw_parts_mut((y_ptr as *mut f64).add(r * dim), dim)
            };
            let ms = xr.iter().map(|&v| v * v).sum::<f64>() * inv_d;
            let inv = 1.0 / (ms + eps).sqrt();
            match weight {
                Some(w) => {
                    for d in 0..dim {
                        yr[d] = xr[d] * inv * w[d] as f64;
                    }
                }
                None => {
                    for d in 0..dim {
                        yr[d] = xr[d] * inv;
                    }
                }
            }
        }
    };
    let n_workers = parallel_workers(n, rows, 65_536);
    if n_workers <= 1 {
        run_range(0, rows);
    } else {
        let per = rows.div_ceil(n_workers);
        par_for(rows.div_ceil(per), |wi| {
            let r0 = wi * per;
            run_range(r0, (r0 + per).min(rows));
        });
    }
    unsafe { y.set_len(n) };
    y
}

pub(crate) fn rms_norm_backward(
    x: &[f64],
    weight: Option<&[f32]>,
    eps: f64,
    rows: usize,
    dim: usize,
    dy: &[f64],
    dx: &mut [f64],
) {
    let inv_d = 1.0 / (dim as f64);
    let dx_ptr = dx.as_mut_ptr() as usize;
    let run_range = |r0: usize, r1: usize| {
        for r in r0..r1 {
            let xr = &x[r * dim..(r + 1) * dim];
            let dyr = &dy[r * dim..(r + 1) * dim];
            let dxr = unsafe {
                std::slice::from_raw_parts_mut((dx_ptr as *mut f64).add(r * dim), dim)
            };
            let ms = xr.iter().map(|&v| v * v).sum::<f64>() * inv_d;
            let inv = 1.0 / (ms + eps).sqrt();
            let inv3 = inv * inv * inv;
            let mut dot = 0.0f64;
            match weight {
                Some(ws) => {
                    for d in 0..dim {
                        dot += dyr[d] * ws[d] as f64 * xr[d];
                    }
                    let coeff = inv_d * inv3 * dot;
                    for d in 0..dim {
                        dxr[d] += dyr[d] * ws[d] as f64 * inv - xr[d] * coeff;
                    }
                }
                None => {
                    for d in 0..dim {
                        dot += dyr[d] * xr[d];
                    }
                    let coeff = inv_d * inv3 * dot;
                    for d in 0..dim {
                        dxr[d] += dyr[d] * inv - xr[d] * coeff;
                    }
                }
            }
        }
    };
    let n_workers = parallel_workers(rows.saturating_mul(dim), rows, 65_536);
    if n_workers <= 1 {
        run_range(0, rows);
    } else {
        let per = rows.div_ceil(n_workers);
        par_for(rows.div_ceil(per), |wi| {
            let r0 = wi * per;
            run_range(r0, (r0 + per).min(rows));
        });
    }
}

pub(crate) fn par_index_range(n: usize, min_work_per_thread: usize, f: impl Fn(usize, usize) + Sync) {
    let n_workers = parallel_workers(n, n, min_work_per_thread);
    if n_workers <= 1 {
        f(0, n);
    } else {
        let per = n.div_ceil(n_workers);
        par_for(n.div_ceil(per), |wi| {
            let i0 = wi * per;
            f(i0, (i0 + per).min(n));
        });
    }
}

/// Apply Hugging Face `rotate_half` RoPE in place on `[T, n_heads, head_dim]` starting at `pos_offset`.
/// When `inverse` is true, applies the transpose/inverse rotation for backward.
pub(crate) fn apply_rotate_half_rope_with_offset(
    x: &mut [f64],
    t: usize,
    pos_offset: usize,
    n_heads: usize,
    head_dim: usize,
    theta: f64,
    inverse: bool,
) {
    let half = head_dim / 2;
    let stride_t = n_heads * head_dim;
    let inv_freqs: Vec<f64> = (0..half)
        .map(|j| theta.powf(-((2 * j) as f64) / (head_dim as f64)))
        .collect();
    let x_ptr = x.as_mut_ptr() as usize;
    let run_range = |p0: usize, p1: usize| {
        for pos in p0..p1 {
            let abs_pos = (pos_offset + pos) as f64;
            let row_slice = unsafe {
                std::slice::from_raw_parts_mut((x_ptr as *mut f64).add(pos * stride_t), stride_t)
            };
            for (j, &inv_freq) in inv_freqs.iter().enumerate() {
                let (s_raw, c) = (abs_pos * inv_freq).sin_cos();
                let s = if inverse { -s_raw } else { s_raw };
                for hd in 0..n_heads {
                    let base = hd * head_dim;
                    let x0 = row_slice[base + j];
                    let x1 = row_slice[base + half + j];
                    row_slice[base + j] = x0 * c - x1 * s;
                    row_slice[base + half + j] = x1 * c + x0 * s;
                }
            }
        }
    };
    let n_workers = parallel_workers(t * stride_t, t, 32_768);
    if n_workers <= 1 {
        run_range(0, t);
    } else {
        let per = t.div_ceil(n_workers);
        par_for(t.div_ceil(per), |wi| {
            let p0 = wi * per;
            run_range(p0, (p0 + per).min(t));
        });
    }
}

/// Apply Hugging Face `rotate_half` RoPE in place on `[T, n_heads, head_dim]`.
/// When `inverse` is true, applies the transpose/inverse rotation for backward.
pub(crate) fn apply_rotate_half_rope(
    x: &mut [f64],
    t: usize,
    n_heads: usize,
    head_dim: usize,
    theta: f64,
    inverse: bool,
) {
    apply_rotate_half_rope_with_offset(x, t, 0, n_heads, head_dim, theta, inverse);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn analytical_lora_grads_match_finite_differences() {
        let cfg = GlimmerConfig::tiny();
        let body = GlimmerBody::random_seeded(cfg.clone(), 42);
        let mut lora = GlimmerLora::init(&cfg, 2, 4.0, &GlimmerLoraTargets::all(), 7);
        // Seed non-zero B so every A gradient is active (not trivially zero at init).
        let mut rng = ChaCha8Rng::seed_from_u64(99);
        lora.for_each_mut(|m| {
            for b in &mut m.b {
                *b = (rng.next_u32() as f32 / u32::MAX as f32 * 2.0 - 1.0) * 0.05;
            }
        });
        let tokens = vec![1, 7, 13, 21, 33, 40, 2];
        let mask = vec![false, true, true, true, true, true, false];
        let (loss, n_sup, grads) = body.forward_loss_and_grads(&tokens, &mask, &lora).unwrap();
        assert!(loss.is_finite() && loss > 0.0);
        assert_eq!(n_sup, 5);

        let eps = 1e-4f32;
        let check_scalar = |lora: &GlimmerLora, layer: usize, proj: &str, is_b: bool, idx: usize, ag: f64| {
            let mut lp = lora.clone();
            let mut lm = lora.clone();
            fn pick<'a>(x: &'a mut GlimmerLora, layer: usize, proj: &str, is_b: bool, idx: usize) -> &'a mut f32 {
                let ll = &mut x.layers[layer];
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
            *pick(&mut lp, layer, proj, is_b, idx) += eps;
            *pick(&mut lm, layer, proj, is_b, idx) -= eps;
            let (fp, _, _) = body.forward_loss_and_grads(&tokens, &mask, &lp).unwrap();
            let (fm, _, _) = body.forward_loss_and_grads(&tokens, &mask, &lm).unwrap();
            let fd = (fp - fm) / (2.0 * eps as f64);
            let denom = ag.abs().max(fd.abs()).max(1e-4);
            let rel = (ag - fd).abs() / denom;
            assert!(
                rel < 2e-2,
                "grad mismatch layer={layer} proj={proj} is_b={is_b} idx={idx}: analytical={ag:.6e} fd={fd:.6e} rel={rel:.4}"
            );
        };

        // Check both a sliding+RoPE layer (0) and the full+NoPE layer (3) across every projection.
        for layer in [0usize, 3usize] {
            let lg = &grads.layers[layer];
            for (proj, og) in [
                ("q", &lg.q),
                ("k", &lg.k),
                ("v", &lg.v),
                ("gate", &lg.gate),
                ("o", &lg.o),
                ("ff_gate", &lg.ff_gate),
                ("ff_up", &lg.ff_up),
                ("ff_down", &lg.ff_down),
            ] {
                let g = og.as_ref().unwrap();
                check_scalar(&lora, layer, proj, false, 3, g.a[3]);
                check_scalar(&lora, layer, proj, true, 5, g.b[5]);
            }
        }
    }

    #[test]
    fn full_layer_is_nope_and_sliding_window_is_causal() {
        let mut cfg = GlimmerConfig::tiny();
        cfg.num_hidden_layers = 1;
        cfg.layer_types = vec![crate::glimmer::config::LayerKind::FullAttention];
        cfg.layer_rope_theta = vec![0.0];
        let body = GlimmerBody::random_seeded(cfg, 11);
        let l1 = body.forward_logits(&[1, 5, 9], None).unwrap();
        let l2 = body.forward_logits(&[1, 5, 19], None).unwrap();
        let v = body.cfg.vocab_size;
        // Causal property: positions 0 and 1 must be identical regardless of token 2.
        for pos in 0..2 {
            for j in 0..v {
                assert!((l1[pos * v + j] - l2[pos * v + j]).abs() < 1e-12);
            }
        }
    }

    #[test]
    fn layer_band_o_proj_only_matches_early_stop_and_export_count() {
        let cfg = GlimmerConfig::tiny();
        let body = GlimmerBody::random_seeded(cfg.clone(), 21);
        let mut lora = GlimmerLora::init_layers(&cfg, 2, 3, 8, 16.0, &GlimmerLoraTargets::o_proj_only(), 3);
        let mut rng = ChaCha8Rng::seed_from_u64(55);
        lora.for_each_mut(|m| {
            for b in &mut m.b {
                *b = (rng.next_u32() as f32 / u32::MAX as f32 * 2.0 - 1.0) * 0.02;
            }
        });
        assert!(!lora.layers[0].has_any());
        assert!(!lora.layers[1].has_any());
        assert!(lora.layers[2].o.is_some() && lora.layers[2].q.is_none());
        assert!(lora.layers[3].o.is_some() && lora.layers[3].ff_down.is_none());
        // 2 layers * 1 proj (`o_proj`) * 2 tensors (`lora_A`, `lora_B`) = 4 tensors.
        assert_eq!(lora.export_named().len(), 4);

        let tokens = vec![1, 5, 9, 13, 2];
        let mask = vec![false, true, true, true, false];
        let (_, _, grads) = body.forward_loss_and_grads(&tokens, &mask, &lora).unwrap();
        assert!(grads.layers[0].o.is_none() && grads.layers[1].o.is_none());
        let g3 = grads.layers[3].o.as_ref().unwrap();
        assert!(g3.b.iter().any(|&v| v.abs() > 0.0));
        assert!(g3.a.iter().any(|&v| v.abs() > 0.0));
    }

    #[test]
    fn tail_ce_kl_matches_finite_diff_and_zero_lora_kl() {
        let cfg = GlimmerConfig::tiny();
        let body = GlimmerBody::random_seeded(cfg.clone(), 31);
        let tokens = vec![1, 5, 9, 13, 2];
        let mask = vec![false, true, true, true, false];
        let h0 = forward_embed_norm(&cfg, &body.embed_tokens, &tokens).unwrap();

        let zero_lora = GlimmerLora::init_layers(&cfg, 2, 3, 4, 8.0, &GlimmerLoraTargets::o_proj_only(), 7);
        let (ce0, kl0, n0, _) = tail_ce_kl_loss_and_grads_on(
            &cfg, 0, &body.layers, &body.output_norm, &body.lm_head, &tokens, &mask, &h0,
            &zero_lora, None, 0.05, true, GlimmerBackend::Cpu,
        ).unwrap();
        assert_eq!(n0, 3);
        assert!(kl0.abs() < 1e-12, "zero LoRA must have zero KL, got {kl0}");
        assert!(ce0 > 0.0);

        let mut lora = zero_lora;
        let mut rng = ChaCha8Rng::seed_from_u64(99);
        lora.for_each_mut(|m| {
            for b in &mut m.b {
                *b = (rng.next_u32() as f32 / u32::MAX as f32 * 2.0 - 1.0) * 0.08;
            }
        });
        let kl_beta = 0.25;
        let (ce1, kl1, _, grads) = tail_ce_kl_loss_and_grads_on(
            &cfg, 0, &body.layers, &body.output_norm, &body.lm_head, &tokens, &mask, &h0,
            &lora, None, kl_beta, true, GlimmerBackend::Cpu,
        ).unwrap();
        assert!(kl1 > 1e-7, "perturbed LoRA must produce positive KL, got {kl1}");
        let (eval_ce, eval_kl, eval_n) = tail_eval_ce_kl_on(
            &cfg, 0, &body.layers, &body.output_norm, &body.lm_head, &tokens, &mask, &h0,
            &lora, None, GlimmerBackend::Cpu,
        ).unwrap();
        assert_eq!(eval_n, 3);
        assert!((eval_ce - ce1).abs() < 1e-12 && (eval_kl - kl1).abs() < 1e-12);

        let obj = |l_mod: &GlimmerLora| -> f64 {
            let (c, k, _) = tail_eval_ce_kl_on(
                &cfg, 0, &body.layers, &body.output_norm, &body.lm_head, &tokens, &mask, &h0,
                l_mod, None, GlimmerBackend::Cpu,
            ).unwrap();
            c + kl_beta * k
        };
        let eps = 1e-4f32;
        for idx in [0usize, 3, 7] {
            let mut lp = lora.clone();
            let mut lm = lora.clone();
            lp.layers[3].o.as_mut().unwrap().b[idx] += eps;
            lm.layers[3].o.as_mut().unwrap().b[idx] -= eps;
            let fd = (obj(&lp) - obj(&lm)) / (2.0 * eps as f64);
            let an = grads.layers[3].o.as_ref().unwrap().b[idx];
            assert!((fd - an).abs() < 2e-4, "KL grad mismatch at b[{idx}]: fd={fd:.6} an={an:.6}");
        }

        let ref_sup = tail_compute_ref_sup_in_on(
            &cfg, 0, &body.layers, &body.output_norm, &tokens, &mask, &h0, None, GlimmerBackend::Cpu,
        ).unwrap();
        let (ce_c, kl_c, n_c, grads_c) = tail_ce_kl_loss_and_grads_with_ref_on(
            &cfg, 0, &body.layers, &body.output_norm, &body.lm_head, &tokens, &mask, &h0,
            &lora, None, kl_beta, true, Some(&ref_sup), GlimmerBackend::Cpu,
        ).unwrap();
        assert_eq!(n_c, 3);
        assert!((ce_c - ce1).abs() < 1e-6 && (kl_c - kl1).abs() < 1e-6);
        for (a, b) in grads_c.layers[3].o.as_ref().unwrap().b.iter().zip(grads.layers[3].o.as_ref().unwrap().b.iter()) {
            assert!((a - b).abs() < 1e-5, "cached ref grad mismatch: {a} vs {b}");
        }
        let (eval_c_ce, eval_c_kl, eval_c_n) = tail_eval_ce_kl_with_ref_on(
            &cfg, 0, &body.layers, &body.output_norm, &body.lm_head, &tokens, &mask, &h0,
            &lora, None, Some(&ref_sup), GlimmerBackend::Cpu,
        ).unwrap();
        assert_eq!(eval_c_n, 3);
        assert!((eval_c_ce - ce1).abs() < 1e-6 && (eval_c_kl - kl1).abs() < 1e-6);
    }
}
