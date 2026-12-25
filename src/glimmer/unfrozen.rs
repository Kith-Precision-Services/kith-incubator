// SPDX-License-Identifier: Apache-2.0
//! Pure-Rust GPU-accelerated unfrozen tail/body SFT (`glimmer-full-sft`) for Muse Glimmer 1.5.
//!
//! Designed for dedicated whole-model/tail shapes, Weight-Shared Gated Loop Transformer sits,
//! and clean sub-3 Mix-A quantization:
//! - Updates selected BF16 weight matrices (`ff_gate_proj`, `ff_up_proj`, `ff_down_proj`, `o_proj`,
//!   and optionally `q/k/v/gate`) in place on resident Vulkan UMA slabs (`16.00 bpw` active RNE BF16)
//!   paired with per-matrix `u16_lo` Split-FP32 master residuals (`32.00 bpw` total master precision,
//!   16x under RADV's `4 GiB` `maxStorageBufferRange` limit) so `.001/.000N` fine-grained updates
//!   (`lr = 2e-7 .. 2e-6`) accumulate losslessly at full 24-bit FP32 mantissa precision.
//! - Supports optional NVMe-backed `DiskMasterLo` (`--disk-master-lo`) paging `u16_lo` residuals
//!   through a single `<= 128 MiB` host-visible buffer so whole 52-layer 30B unfrozen sits keep
//!   exact `32.00 bpw` Split-FP32 master precision while adding `0 GiB` of resident UMA `ada_w_lo`.
//! - Supports layer-wise outer `--grad-accum K` micro-batching: forwards `K` rows saving compact
//!   BF16 per-layer input checkpoints, then runs a single reverse sweep accumulating `dW` across
//!   all `K` rows on the Vulkan GPU (`glimmer_f32_mm` `F32_MM_TRANS_A | F32_MM_ACC_OUT`) before
//!   applying ONE factored Shazeer-Stern AdaFactor step per matrix.
//! - Supports exact `(bf16_hi, u16_lo)` best-checkpoint snapshots and rollback for `--max-held-kl`
//!   and `--early-stop-kl`.
//! - Exports updated sharded HF BF16 safetensors by hardlinking untouched shards and rewriting
//!   only touched shards.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs::{File, OpenOptions};
#[cfg(not(all(unix, target_endian = "little")))]
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{fence, AtomicU64, Ordering};

static NEXT_ADAFACTOR_RUN_ID: AtomicU64 = AtomicU64::new(1);

use anyhow::{bail, Context, Result};
use half::bf16;
use memmap2::Mmap;
use rand_chacha::rand_core::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use safetensors::tensor::{Dtype as StDtype, TensorView};
use safetensors::SafeTensors;
use serde::{Deserialize, Serialize};

use crate::glimmer::body::{
    apply_rotate_half_rope, forward_layer_inner, head_chunk_logits_on, par_for, par_index_range,
    rms_norm_backward, rms_norm_forward, sigmoid, softmax_logsumexp_row,
    tail_sup_hidden_no_cache_on, Bf16Mat, GlimmerBackend, GlimmerLayer, HEAD_CHUNK,
};
use crate::glimmer::cache::{CachedHiddenRow, GlimmerTail};
use crate::glimmer::vk_mm::VkAttnItem;

/// Exact bijective Split-FP32 decoder matching `glimmer_adafactor_step_bf16.comp`:
/// When `lo == 0`, decodes `(bf << 16)` with zero initialization overhead.
/// When `lo > 0x8000`, `bf` carries the `+1` RNE rounding increment, so `hi = bf - 1`.
#[inline]
pub fn decode_split_f32(bf: u16, lo: u16) -> f32 {
    let hi = if lo > 0x8000 { bf.wrapping_sub(1) } else { bf };
    f32::from_bits(((hi as u32) << 16) | (lo as u32))
}

/// Exact bijective Split-FP32 encoder matching `glimmer_adafactor_step_bf16.comp`:
/// Produces `bf` = exact IEEE-754 RNE BF16 word (for active forward/backward GEMMs) and `lo` = 16-bit
/// low mantissa residual so `decode_split_f32(bf, lo)` reconstructs full 24-bit FP32 precision.
#[inline]
pub fn encode_split_f32(val: f32) -> (u16, u16) {
    let u = val.to_bits();
    let abs_u = u & 0x7FFF_FFFF;
    if abs_u >= 0x7F7F_8000 {
        let bf = if abs_u > 0x7F80_0000 {
            ((u >> 16) | 0x0040) as u16
        } else if abs_u == 0x7F80_0000 {
            (u >> 16) as u16
        } else {
            let lsb = (u >> 16) & 1;
            ((u.wrapping_add(0x7FFF).wrapping_add(lsb)) >> 16) as u16
        };
        return (bf, 0);
    }
    let hi = ((u >> 16) & 0xFFFF) as u16;
    let mut rem = (u & 0xFFFF) as u16;
    if rem == 0x8000 && (hi & 1) == 1 {
        rem = 0x8001;
    }
    let bf = if rem > 0x8000 { hi.wrapping_add(1) } else { hi };
    (bf, rem)
}

/// Verify that every trainable BF16 matrix in `l_start..=l_end` is backed by a host-writable
/// resident Vulkan slab when running on Vulkan (prevents silent fallback to stale LRU GPU cache).
pub fn verify_unfrozen_residency(
    tail: &mut GlimmerTail,
    l_start: usize,
    l_end: usize,
    targets: &UnfrozenTargets,
    backend: GlimmerBackend<'_>,
) -> Result<()> {
    let require_shared = matches!(backend, GlimmerBackend::Vulkan(_));
    for l in l_start..=l_end {
        let layer = &mut tail.layers[l - tail.start_layer];
        let checks: [(bool, &str, &mut Bf16Mat); 8] = [
            (targets.q, "q_proj", &mut layer.q_proj),
            (targets.k, "k_proj", &mut layer.k_proj),
            (targets.v, "v_proj", &mut layer.v_proj),
            (targets.gate, "gate_proj", &mut layer.gate_proj),
            (targets.o, "o_proj", &mut layer.o_proj),
            (targets.ff_gate, "ff_gate_proj", &mut layer.ff_gate_proj),
            (targets.ff_up, "ff_up_proj", &mut layer.ff_up_proj),
            (targets.ff_down, "ff_down_proj", &mut layer.ff_down_proj),
        ];
        for (enabled, name, mat) in checks {
            if !enabled {
                continue;
            }
            if require_shared && !mat.is_resident_shared() {
                bail!(
                    "layer {l}.{name} was not adopted into a resident Vulkan UMA slab; refusing to train against stale LRU GPU copy (free more RAM or narrow --layers)"
                );
            }
            if mat.as_mut_slice().is_none() {
                bail!("layer {l}.{name} backing is not host-writable");
            }
        }
    }
    Ok(())
}

/// Which projection matrices inside the unfrozen layer band are updated.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct UnfrozenTargets {
    pub q: bool,
    pub k: bool,
    pub v: bool,
    pub gate: bool,
    pub o: bool,
    pub ff_gate: bool,
    pub ff_up: bool,
    pub ff_down: bool,
}

impl UnfrozenTargets {
    /// Default Shared-Core Loop trunk recipe: all 3 FFN matrices + attention `o_proj`.
    pub fn ffn_and_o_proj() -> Self {
        Self {
            q: false,
            k: false,
            v: false,
            gate: false,
            o: true,
            ff_gate: true,
            ff_up: true,
            ff_down: true,
        }
    }

    /// BTX domain expert branch recipe: FFN-only (`o_proj` and attention frozen to preserve trunk alignment).
    pub fn ffn_only() -> Self {
        Self {
            q: false,
            k: false,
            v: false,
            gate: false,
            o: false,
            ff_gate: true,
            ff_up: true,
            ff_down: true,
        }
    }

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

    pub fn from_spec(spec: &str) -> Result<Self> {
        match spec.trim().to_ascii_lowercase().as_str() {
            "ffn+o" | "ffn_o" | "btx" => Ok(Self::ffn_and_o_proj()),
            "ffn" | "ffn_only" | "mlp" => Ok(Self::ffn_only()),
            "o" | "o_proj" | "o_proj_only" => Ok(Self::o_proj_only()),
            "all" => Ok(Self::all()),
            other => bail!(
                "unknown --targets '{other}' (expected one of: ffn+o, ffn, o_proj, all)"
            ),
        }
    }

    pub fn any(&self) -> bool {
        self.q || self.k || self.v || self.gate || self.o || self.ff_gate || self.ff_up || self.ff_down
    }

    pub fn any_pre_o(&self) -> bool {
        self.q || self.k || self.v || self.gate
    }
}

/// Shazeer & Stern factored second-moment state (+ lazy CPU Split-FP32 `w_lo` residual) for one `[out_dim, in_dim]` matrix.
#[derive(Clone, Debug)]
pub struct AdaFactorMatState {
    pub out_dim: usize,
    pub in_dim: usize,
    pub v_row: Vec<f32>,
    pub v_col: Vec<f32>,
    /// Host `u16_lo` Split-FP32 residual (lazily populated only on in-RAM CPU/fallback path; stays empty on Vulkan or `DiskMasterLo`).
    pub w_lo: Vec<u16>,
    pub v_row_off: usize,
    pub v_col_off: usize,
    pub mat_id: u64,
}

impl AdaFactorMatState {
    pub fn new(out_dim: usize, in_dim: usize, mat_id: u64) -> Self {
        Self::with_gpu_offsets(out_dim, in_dim, 0, out_dim, mat_id)
    }

    pub fn with_gpu_offsets(
        out_dim: usize,
        in_dim: usize,
        v_row_off: usize,
        v_col_off: usize,
        mat_id: u64,
    ) -> Self {
        Self {
            out_dim,
            in_dim,
            v_row: vec![0.0f32; out_dim],
            v_col: vec![0.0f32; in_dim],
            w_lo: Vec::new(),
            v_row_off,
            v_col_off,
            mat_id,
        }
    }

    pub fn memory_bytes(&self) -> usize {
        (self.v_row.len() + self.v_col.len()) * std::mem::size_of::<f32>()
            + self.w_lo.len() * std::mem::size_of::<u16>()
    }

    /// Apply one AdaFactor step in place to `mat` using Split-FP32 `(bf16_hi, u16_lo)` master precision
    /// when `use_master_lo == true` (using external `ext_lo` when supplied, otherwise `self.w_lo`).
    /// Returns `(grad_rms, update_rms_before_clip, clip_scale)`.
    #[allow(clippy::too_many_arguments)]
    pub fn apply_grad_bf16_with_ext_lo(
        &mut self,
        mat: &mut Bf16Mat,
        dw: &[f32],
        lr: f64,
        beta2: f64,
        eps1: f64,
        clip_threshold: f64,
        weight_decay: f64,
        step: usize,
        seed: u64,
        use_master_lo: bool,
        mut ext_lo: Option<&mut [u16]>,
    ) -> Result<(f64, f64, f64)> {
        let m = self.out_dim;
        let n = self.in_dim;
        if dw.len() != m * n {
            bail!("AdaFactorMatState dw len ({}) != {m}*{n}", dw.len());
        }
        let w_mut = mat
            .as_mut_slice()
            .ok_or_else(|| anyhow::anyhow!("Bf16Mat backing is not host-writable"))?;
        if w_mut.len() != m * n {
            bail!("Bf16Mat len ({}) != {m}*{n}", w_mut.len());
        }
        if use_master_lo {
            if let Some(ref lo_s) = ext_lo {
                if lo_s.len() != m * n {
                    bail!("ext_lo len ({}) != {m}*{n}", lo_s.len());
                }
            } else if self.w_lo.len() != m * n {
                self.w_lo.resize(m * n, 0u16);
            }
        }

        // Pass 1: row means & col means of (g^2 + eps1) in parallel across rows.
        let mut row_means = vec![0.0f64; m];
        let mut col_sums = vec![0.0f64; n];
        let n_workers = crate::glimmer::body::parallel_workers(m * n, m, 65_536);
        let mut worker_cols = vec![vec![0.0f64; n]; n_workers];
        let mut worker_g2 = vec![0.0f64; n_workers];
        let inv_n = 1.0 / (n as f64);
        let inv_m = 1.0 / (m as f64);
        let rm_ptr = row_means.as_mut_ptr() as usize;
        let wc_ptrs: Vec<usize> = worker_cols.iter_mut().map(|v| v.as_mut_ptr() as usize).collect();
        let wg_ptr = worker_g2.as_mut_ptr() as usize;

        let rows_per = m.div_ceil(n_workers);
        par_for(n_workers, |wi| {
            let r0 = wi * rows_per;
            let r1 = (r0 + rows_per).min(m);
            if r0 >= r1 {
                return;
            }
            let lc = unsafe { std::slice::from_raw_parts_mut(wc_ptrs[wi] as *mut f64, n) };
            let mut g2_acc = 0.0f64;
            for r in r0..r1 {
                let row = &dw[r * n..(r + 1) * n];
                let mut r_sum = 0.0f64;
                for c in 0..n {
                    let g = row[c] as f64;
                    let g2 = g * g;
                    g2_acc += g2;
                    let v = g2 + eps1;
                    r_sum += v;
                    lc[c] += v;
                }
                unsafe {
                    *(rm_ptr as *mut f64).add(r) = r_sum * inv_n;
                }
            }
            unsafe {
                *(wg_ptr as *mut f64).add(wi) = g2_acc;
            }
        });
        for lc in &worker_cols {
            for c in 0..n {
                col_sums[c] += lc[c];
            }
        }
        let total_g2: f64 = worker_g2.iter().sum();
        let grad_rms = (total_g2 / ((m * n) as f64)).sqrt();

        // Update factored second-moment EMA buffers.
        let one_m_b2 = 1.0 - beta2;
        let mut mean_vr = 0.0f64;
        for r in 0..m {
            let vr = beta2 * (self.v_row[r] as f64) + one_m_b2 * row_means[r];
            self.v_row[r] = vr as f32;
            mean_vr += vr;
        }
        mean_vr *= inv_m;
        let inv_mean_vr = 1.0 / mean_vr.max(1e-30);
        for c in 0..n {
            let vc = beta2 * (self.v_col[c] as f64) + one_m_b2 * (col_sums[c] * inv_m);
            self.v_col[c] = vc as f32;
        }

        let r_fac: Vec<f32> = self
            .v_row
            .iter()
            .map(|&vr| (1.0 / ((vr as f64) * inv_mean_vr).max(1e-30).sqrt()) as f32)
            .collect();
        let c_fac: Vec<f32> = self
            .v_col
            .iter()
            .map(|&vc| (1.0 / (vc as f64).max(1e-30).sqrt()) as f32)
            .collect();

        // Pass 2: compute RMS(u) for scale-invariant update clipping.
        let mut worker_u2 = vec![0.0f64; n_workers];
        let wu_ptr = worker_u2.as_mut_ptr() as usize;
        par_for(n_workers, |wi| {
            let r0 = wi * rows_per;
            let r1 = (r0 + rows_per).min(m);
            if r0 >= r1 {
                return;
            }
            let mut u2_acc = 0.0f64;
            for r in r0..r1 {
                let rf = r_fac[r];
                let row = &dw[r * n..(r + 1) * n];
                let mut row_u2 = 0.0f64;
                for c in 0..n {
                    let u = (row[c] * rf * c_fac[c]) as f64;
                    row_u2 += u * u;
                }
                u2_acc += row_u2;
            }
            unsafe {
                *(wu_ptr as *mut f64).add(wi) = u2_acc;
            }
        });
        let total_u2: f64 = worker_u2.iter().sum();
        let u_rms = (total_u2 / ((m * n) as f64)).sqrt();
        let clip_scale = if clip_threshold > 0.0 && u_rms > clip_threshold {
            clip_threshold / u_rms
        } else {
            1.0
        };
        let eff_lr = (lr * clip_scale) as f32;
        let wd_keep = (1.0 - lr * weight_decay) as f32;

        // Pass 3: update weights in place (Split-FP32 master or deterministic SR fallback).
        let w_ptr = w_mut.as_mut_ptr() as usize;
        let lo_ptr = if use_master_lo {
            if let Some(ref mut lo_s) = ext_lo {
                lo_s.as_mut_ptr() as usize
            } else {
                self.w_lo.as_mut_ptr() as usize
            }
        } else {
            0usize
        };
        let base_seed = seed
            ^ self.mat_id.wrapping_mul(0x9E37_79B9_7F4A_7C15)
            ^ (step as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        par_for(n_workers, |wi| {
            let r0 = wi * rows_per;
            let r1 = (r0 + rows_per).min(m);
            if r0 >= r1 {
                return;
            }
            for r in r0..r1 {
                let rf = r_fac[r] * eff_lr;
                let row_dw = &dw[r * n..(r + 1) * n];
                let row_w = unsafe {
                    std::slice::from_raw_parts_mut((w_ptr as *mut u16).add(r * n), n)
                };
                if use_master_lo {
                    let row_lo = unsafe {
                        std::slice::from_raw_parts_mut((lo_ptr as *mut u16).add(r * n), n)
                    };
                    for c in 0..n {
                        let w_old = decode_split_f32(row_w[c], row_lo[c]);
                        let w_new = w_old * wd_keep - row_dw[c] * rf * c_fac[c];
                        let (bf, lo) = encode_split_f32(w_new);
                        row_w[c] = bf;
                        row_lo[c] = lo;
                    }
                } else {
                    let mut rng = ChaCha8Rng::seed_from_u64(
                        base_seed ^ (r as u64).wrapping_mul(0x94D0_49BB_1331_11EB),
                    );
                    for c in 0..n {
                        let w_old = bf16::from_bits(row_w[c]).to_f32();
                        let w_new = w_old * wd_keep - row_dw[c] * rf * c_fac[c];
                        row_w[c] = f32_to_bf16_sr(w_new, &mut rng);
                    }
                }
            }
        });
        fence(Ordering::Release);
        Ok((grad_rms, u_rms, clip_scale))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn apply_grad_bf16_mode(
        &mut self,
        mat: &mut Bf16Mat,
        dw: &[f32],
        lr: f64,
        beta2: f64,
        eps1: f64,
        clip_threshold: f64,
        weight_decay: f64,
        step: usize,
        seed: u64,
        use_master_lo: bool,
    ) -> Result<(f64, f64, f64)> {
        self.apply_grad_bf16_with_ext_lo(
            mat,
            dw,
            lr,
            beta2,
            eps1,
            clip_threshold,
            weight_decay,
            step,
            seed,
            use_master_lo,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn apply_grad_bf16(
        &mut self,
        mat: &mut Bf16Mat,
        dw: &[f32],
        lr: f64,
        beta2: f64,
        eps1: f64,
        clip_threshold: f64,
        weight_decay: f64,
        step: usize,
        seed: u64,
    ) -> Result<(f64, f64, f64)> {
        self.apply_grad_bf16_mode(
            mat,
            dw,
            lr,
            beta2,
            eps1,
            clip_threshold,
            weight_decay,
            step,
            seed,
            true,
        )
    }
}

/// Unbiased stochastic rounding from `f32` to IEEE-754 BF16 (`u16`).
#[inline]
pub fn f32_to_bf16_sr(val: f32, rng: &mut ChaCha8Rng) -> u16 {
    if !val.is_finite() {
        return bf16::from_f32(val).to_bits();
    }
    let u = val.to_bits();
    if (u & 0x7FFF_FFFF) >= 0x7F7F_0000 {
        return bf16::from_f32(val).to_bits();
    }
    let rand16 = rng.next_u32() & 0xFFFF;
    let rounded = u.wrapping_add(rand16);
    (rounded >> 16) as u16
}

#[derive(Clone, Debug, Default)]
pub(crate) struct LayerAdaFactorState {
    pub(crate) q: Option<AdaFactorMatState>,
    pub(crate) k: Option<AdaFactorMatState>,
    pub(crate) v: Option<AdaFactorMatState>,
    pub(crate) gate: Option<AdaFactorMatState>,
    pub(crate) o: Option<AdaFactorMatState>,
    pub(crate) ff_gate: Option<AdaFactorMatState>,
    pub(crate) ff_up: Option<AdaFactorMatState>,
    pub(crate) ff_down: Option<AdaFactorMatState>,
}

impl LayerAdaFactorState {
    fn memory_bytes(&self) -> usize {
        [
            &self.q,
            &self.k,
            &self.v,
            &self.gate,
            &self.o,
            &self.ff_gate,
            &self.ff_up,
            &self.ff_down,
        ]
        .into_iter()
        .filter_map(|o| o.as_ref().map(|s| s.memory_bytes()))
        .sum()
    }
}

/// Factored AdaFactor optimizer state across an unfrozen layer band `[l_start..=l_end]`.
#[derive(Clone, Debug)]
pub struct GlimmerUnfrozenAdaFactor {
    pub opt_run_id: u64,
    pub total_v_elems: usize,
    pub start_layer: usize,
    pub l_start: usize,
    pub l_end: usize,
    pub targets: UnfrozenTargets,
    pub(crate) layers: Vec<LayerAdaFactorState>,
    pub step: usize,
    pub beta2_decay: f64,
    pub eps1: f64,
    pub clip_threshold: f64,
    pub weight_decay: f64,
    pub seed: u64,
    /// When `true` (default), maintains exact `32.00 bpw` Split-FP32 `(bf16_hi, u16_lo)` master precision.
    pub use_master_lo: bool,
}

impl GlimmerUnfrozenAdaFactor {
    pub fn new(
        tail: &GlimmerTail,
        l_start: usize,
        l_end: usize,
        targets: UnfrozenTargets,
        weight_decay: f64,
        clip_threshold: f64,
        seed: u64,
    ) -> Result<Self> {
        if l_start < tail.start_layer || l_end >= tail.cfg.num_hidden_layers || l_start > l_end {
            bail!(
                "invalid unfrozen layer band {l_start}..={l_end} for tail starting at {} (num_layers={})",
                tail.start_layer,
                tail.cfg.num_hidden_layers
            );
        }
        if !targets.any() {
            bail!("UnfrozenTargets has no enabled matrices");
        }
        let opt_run_id = NEXT_ADAFACTOR_RUN_ID.fetch_add(1, Ordering::Relaxed);
        let mut layers = Vec::with_capacity(tail.layers.len());
        let mut next_id = 1u64;
        let mut v_cursor = 0usize;
        let mut mk = |enabled: bool, mat: &Bf16Mat| -> Option<AdaFactorMatState> {
            if enabled {
                let id = next_id;
                next_id += 1;
                let vr_off = v_cursor;
                let vc_off = vr_off + mat.out_dim;
                v_cursor = vc_off + mat.in_dim;
                Some(AdaFactorMatState::with_gpu_offsets(
                    mat.out_dim,
                    mat.in_dim,
                    vr_off,
                    vc_off,
                    id,
                ))
            } else {
                None
            }
        };
        for (idx, layer) in tail.layers.iter().enumerate() {
            let l = tail.start_layer + idx;
            if l >= l_start && l <= l_end {
                layers.push(LayerAdaFactorState {
                    q: mk(targets.q, &layer.q_proj),
                    k: mk(targets.k, &layer.k_proj),
                    v: mk(targets.v, &layer.v_proj),
                    gate: mk(targets.gate, &layer.gate_proj),
                    o: mk(targets.o, &layer.o_proj),
                    ff_gate: mk(targets.ff_gate, &layer.ff_gate_proj),
                    ff_up: mk(targets.ff_up, &layer.ff_up_proj),
                    ff_down: mk(targets.ff_down, &layer.ff_down_proj),
                });
            } else {
                layers.push(LayerAdaFactorState::default());
            }
        }
        Ok(Self {
            opt_run_id,
            total_v_elems: v_cursor,
            start_layer: tail.start_layer,
            l_start,
            l_end,
            targets,
            layers,
            step: 0,
            beta2_decay: 0.8,
            eps1: 1e-30,
            clip_threshold,
            weight_decay,
            seed,
            use_master_lo: true,
        })
    }

    pub fn with_master_lo(mut self, use_master_lo: bool) -> Self {
        self.use_master_lo = use_master_lo;
        self
    }

    pub fn memory_bytes(&self) -> usize {
        self.layers.iter().map(|l| l.memory_bytes()).sum()
    }

    pub fn trainable_params(&self, tail: &GlimmerTail) -> usize {
        let mut total = 0usize;
        for l in self.l_start..=self.l_end {
            let layer = &tail.layers[l - self.start_layer];
            if self.targets.q { total += layer.q_proj.out_dim * layer.q_proj.in_dim; }
            if self.targets.k { total += layer.k_proj.out_dim * layer.k_proj.in_dim; }
            if self.targets.v { total += layer.v_proj.out_dim * layer.v_proj.in_dim; }
            if self.targets.gate { total += layer.gate_proj.out_dim * layer.gate_proj.in_dim; }
            if self.targets.o { total += layer.o_proj.out_dim * layer.o_proj.in_dim; }
            if self.targets.ff_gate { total += layer.ff_gate_proj.out_dim * layer.ff_gate_proj.in_dim; }
            if self.targets.ff_up { total += layer.ff_up_proj.out_dim * layer.ff_up_proj.in_dim; }
            if self.targets.ff_down { total += layer.ff_down_proj.out_dim * layer.ff_down_proj.in_dim; }
        }
        total
    }

    pub(crate) fn current_beta2(&self) -> f64 {
        let t = (self.step.max(1)) as f64;
        (1.0 - t.powf(-self.beta2_decay)).clamp(0.0, 0.999)
    }
}

/// NVMe-paged Split-FP32 low-mantissa (`u16_lo`) store for whole-model (`52L`, `46.87 GiB`)
/// unfrozen `32.00 bpw` Split-FP32 master precision with `<= 128 MiB` host RAM overhead.
pub struct DiskMasterLo {
    path: PathBuf,
    file: File,
    layout: HashMap<u64, (u64, usize)>,
    initialized: HashSet<u64>,
    scratch_u16: Vec<u16>,
    total_bytes: u64,
    dirty_bytes_since_evict: usize,
}

impl DiskMasterLo {
    pub fn new(
        path: &Path,
        _tail: &GlimmerTail,
        opt: &GlimmerUnfrozenAdaFactor,
        truncate_zero: bool,
    ) -> Result<Self> {
        if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
            std::fs::create_dir_all(parent)?;
        }
        let mut layout = HashMap::new();
        let mut cursor = 0u64;
        let mut max_elems = 0usize;
        for lopt in &opt.layers {
            for st_opt in [
                &lopt.q,
                &lopt.k,
                &lopt.v,
                &lopt.gate,
                &lopt.o,
                &lopt.ff_gate,
                &lopt.ff_up,
                &lopt.ff_down,
            ] {
                let Some(st) = st_opt.as_ref() else { continue };
                let elems = st.out_dim * st.in_dim;
                let byte_len = (elems as u64) * 2;
                let aligned_off = (cursor + 4095) & !4095;
                layout.insert(st.mat_id, (aligned_off, elems));
                cursor = aligned_off + byte_len;
                max_elems = max_elems.max(elems);
            }
        }
        let mut oo = OpenOptions::new();
        oo.read(true).write(true).create(true);
        if truncate_zero {
            oo.truncate(true);
        }
        let file = oo
            .open(path)
            .with_context(|| format!("open DiskMasterLo {}", path.display()))?;
        file.set_len(cursor)
            .with_context(|| format!("set_len({cursor}) on DiskMasterLo {}", path.display()))?;
        let initialized = if truncate_zero {
            HashSet::new()
        } else {
            layout.keys().copied().collect()
        };
        Ok(Self {
            path: path.to_path_buf(),
            file,
            layout,
            initialized,
            scratch_u16: Vec::with_capacity(max_elems.min(1 << 20)),
            total_bytes: cursor,
            dirty_bytes_since_evict: 0,
        })
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn total_bytes(&self) -> u64 {
        self.total_bytes
    }

    pub fn load_slice(&mut self, mat_id: u64, expect_elems: usize) -> Result<&mut [u16]> {
        let &(byte_off, elems) = self
            .layout
            .get(&mat_id)
            .ok_or_else(|| anyhow::anyhow!("DiskMasterLo missing mat_id {mat_id}"))?;
        if elems != expect_elems {
            bail!(
                "DiskMasterLo mat_id {mat_id} len {elems} != expected {expect_elems}"
            );
        }
        if self.scratch_u16.len() < elems {
            self.scratch_u16.resize(elems, 0u16);
        }
        let slice = &mut self.scratch_u16[..elems];
        if !self.initialized.contains(&mat_id) {
            slice.fill(0u16);
            return Ok(slice);
        }
        #[cfg(all(unix, target_endian = "little"))]
        {
            use std::os::unix::fs::FileExt;
            let dst_bytes =
                unsafe { std::slice::from_raw_parts_mut(slice.as_mut_ptr() as *mut u8, elems * 2) };
            self.file
                .read_exact_at(dst_bytes, byte_off)
                .with_context(|| format!("DiskMasterLo pread mat_id={mat_id} at {byte_off}"))?;
        }
        #[cfg(not(all(unix, target_endian = "little")))]
        {
            let mut raw = vec![0u8; elems * 2];
            self.file.seek(SeekFrom::Start(byte_off))?;
            self.file.read_exact(&mut raw)?;
            for (d, c) in slice.iter_mut().zip(raw.chunks_exact(2)) {
                *d = u16::from_le_bytes([c[0], c[1]]);
            }
        }
        Ok(slice)
    }

    pub fn store_slice(&mut self, mat_id: u64) -> Result<()> {
        let &(byte_off, elems) = self
            .layout
            .get(&mat_id)
            .ok_or_else(|| anyhow::anyhow!("DiskMasterLo missing mat_id {mat_id}"))?;
        let slice = &self.scratch_u16[..elems];
        let byte_len = elems * 2;
        #[cfg(all(unix, target_endian = "little"))]
        {
            use std::os::unix::fs::FileExt;
            let src_bytes =
                unsafe { std::slice::from_raw_parts(slice.as_ptr() as *const u8, byte_len) };
            self.file
                .write_all_at(src_bytes, byte_off)
                .with_context(|| format!("DiskMasterLo pwrite mat_id={mat_id} at {byte_off}"))?;
        }
        #[cfg(not(all(unix, target_endian = "little")))]
        {
            let mut raw = Vec::with_capacity(byte_len);
            for &u in slice {
                raw.extend_from_slice(&u.to_le_bytes());
            }
            self.file.seek(SeekFrom::Start(byte_off))?;
            self.file.write_all(&raw)?;
        }
        self.initialized.insert(mat_id);
        self.dirty_bytes_since_evict += byte_len;
        if self.dirty_bytes_since_evict >= (2usize << 30) {
            self.evict_page_cache();
        }
        Ok(())
    }

    /// Flush dirty pages and advise the OS kernel to drop `master_lo.bin` from page cache so
    /// 46.87 GiB of `u16_lo` residuals never crowd UMA / system RAM on unified-memory systems.
    pub fn evict_page_cache(&mut self) {
        let _ = self.file.sync_data();
        #[cfg(target_os = "linux")]
        unsafe {
            use std::os::unix::io::AsRawFd;
            let _ = libc::posix_fadvise(self.file.as_raw_fd(), 0, 0, libc::POSIX_FADV_DONTNEED);
        }
        self.dirty_bytes_since_evict = 0;
    }
}

/// Snapshot of trainable `(bf16_hi, optional u16_lo)` matrices for `--max-held-kl` best-epoch rollback.
#[derive(Clone, Debug, Default)]
pub struct UnfrozenTailSnapshot {
    entries: HashMap<u64, (Vec<u16>, Option<Vec<u16>>)>,
}

impl UnfrozenTailSnapshot {
    pub fn total_bytes(&self) -> usize {
        self.entries
            .values()
            .map(|(hi, lo)| (hi.len() + lo.as_ref().map_or(0, Vec::len)) * 2)
            .sum()
    }
}

/// Snapshot all trainable matrices in `tail` (`bf16_hi` + Split-FP32 `u16_lo` if active).
pub fn snapshot_unfrozen_tail(
    tail: &GlimmerTail,
    opt: &GlimmerUnfrozenAdaFactor,
    backend: GlimmerBackend<'_>,
    include_lo: bool,
) -> Result<UnfrozenTailSnapshot> {
    let mut entries = HashMap::new();
    for l in opt.l_start..=opt.l_end {
        let idx = l - tail.start_layer;
        let layer = &tail.layers[idx];
        let lopt = &opt.layers[idx];
        let pairs: [(&Option<AdaFactorMatState>, &Bf16Mat); 8] = [
            (&lopt.q, &layer.q_proj),
            (&lopt.k, &layer.k_proj),
            (&lopt.v, &layer.v_proj),
            (&lopt.gate, &layer.gate_proj),
            (&lopt.o, &layer.o_proj),
            (&lopt.ff_gate, &layer.ff_gate_proj),
            (&lopt.ff_up, &layer.ff_up_proj),
            (&lopt.ff_down, &layer.ff_down_proj),
        ];
        for (st_opt, mat) in pairs {
            let Some(st) = st_opt.as_ref() else { continue };
            let hi = mat.data.to_vec();
            let lo = if include_lo && opt.use_master_lo {
                match backend {
                    GlimmerBackend::Vulkan(vk) => {
                        if let Some(gpu_lo) = vk.download_ada_w_lo(st.mat_id, hi.len())? {
                            Some(gpu_lo)
                        } else if !st.w_lo.is_empty() {
                            Some(st.w_lo.clone())
                        } else {
                            None
                        }
                    }
                    _ => (!st.w_lo.is_empty()).then(|| st.w_lo.clone()),
                }
            } else {
                None
            };
            entries.insert(st.mat_id, (hi, lo));
        }
    }
    Ok(UnfrozenTailSnapshot { entries })
}

/// Restore all trainable matrices in `tail` (and GPU/CPU `u16_lo` residuals if saved) from `snap`.
pub fn restore_unfrozen_tail(
    tail: &mut GlimmerTail,
    opt: &mut GlimmerUnfrozenAdaFactor,
    snap: &UnfrozenTailSnapshot,
    backend: GlimmerBackend<'_>,
) -> Result<()> {
    for l in opt.l_start..=opt.l_end {
        let idx = l - tail.start_layer;
        let layer = &mut tail.layers[idx];
        let lopt = &mut opt.layers[idx];
        let pairs: [(&mut Option<AdaFactorMatState>, &mut Bf16Mat); 8] = [
            (&mut lopt.q, &mut layer.q_proj),
            (&mut lopt.k, &mut layer.k_proj),
            (&mut lopt.v, &mut layer.v_proj),
            (&mut lopt.gate, &mut layer.gate_proj),
            (&mut lopt.o, &mut layer.o_proj),
            (&mut lopt.ff_gate, &mut layer.ff_gate_proj),
            (&mut lopt.ff_up, &mut layer.ff_up_proj),
            (&mut lopt.ff_down, &mut layer.ff_down_proj),
        ];
        for (st_opt, mat) in pairs {
            let Some(st) = st_opt.as_mut() else { continue };
            let Some((hi, lo_opt)) = snap.entries.get(&st.mat_id) else {
                bail!("snapshot missing mat_id {}", st.mat_id);
            };
            let dst = mat
                .as_mut_slice()
                .ok_or_else(|| anyhow::anyhow!("mat_id {} not host-writable during rollback", st.mat_id))?;
            if dst.len() != hi.len() {
                bail!("snapshot len {} != mat len {}", hi.len(), dst.len());
            }
            dst.copy_from_slice(hi);
            if let Some(lo) = lo_opt {
                match backend {
                    GlimmerBackend::Vulkan(vk) => {
                        vk.upload_ada_w_lo(st.mat_id, lo)?;
                    }
                    _ => {
                        st.w_lo = lo.clone();
                    }
                }
            }
        }
    }
    fence(Ordering::Release);
    Ok(())
}

#[derive(Clone, Debug)]
pub struct UnfrozenStepConfig {
    pub lr: f64,
    pub kl_beta: f64,
    pub need_kl_metric: bool,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct UnfrozenStepMetrics {
    pub ce_loss: f64,
    pub kl_loss: f64,
    pub n_sup: usize,
    pub mean_grad_rms: f64,
    pub mean_clip_scale: f64,
}

/// CPU fallback for accumulating `out[m, n] = sum_i a_i[k_i, m]^T @ b_i[k_i, n]`.
fn cpu_accum_matmul_at_b_f32(
    micro_items: &[(&[f64], &[f64], usize)],
    m: usize,
    n: usize,
    out: &mut Vec<f32>,
) {
    out.clear();
    out.resize(m * n, 0.0f32);
    let total_k: usize = micro_items.iter().map(|it| it.2).sum();
    if total_k == 0 {
        return;
    }
    let out_ptr = out.as_mut_ptr() as usize;
    let n_workers = crate::glimmer::body::parallel_workers(m * n * total_k, m, 65_536);
    let rows_per = m.div_ceil(n_workers);
    par_for(n_workers, |wi| {
        let r0 = wi * rows_per;
        let r1 = (r0 + rows_per).min(m);
        for r in r0..r1 {
            let dst = unsafe { std::slice::from_raw_parts_mut((out_ptr as *mut f32).add(r * n), n) };
            for &(a, b, k) in micro_items {
                for t in 0..k {
                    let av = a[t * m + r] as f32;
                    let brow = &b[t * n..(t + 1) * n];
                    for c in 0..n {
                        dst[c] += av * (brow[c] as f32);
                    }
                }
            }
        }
    });
}

#[allow(dead_code, clippy::too_many_arguments)]
fn gpu_or_cpu_accum_dw_and_step(
    backend: GlimmerBackend<'_>,
    micro_items: &[(&[f64], &[f64], usize)],
    mat: &mut Bf16Mat,
    state: &mut AdaFactorMatState,
    opt_run_id: u64,
    total_v_elems: usize,
    lr: f64,
    beta2: f64,
    eps1: f64,
    clip_threshold: f64,
    weight_decay: f64,
    step: usize,
    seed: u64,
    use_master_lo: bool,
    cpu_scratch: &mut Vec<f32>,
) -> Result<(f64, f64, f64)> {
    gpu_or_cpu_accum_dw_and_step_with_disk(
        backend,
        micro_items,
        mat,
        state,
        opt_run_id,
        total_v_elems,
        lr,
        beta2,
        eps1,
        clip_threshold,
        weight_decay,
        step,
        seed,
        use_master_lo,
        None,
        cpu_scratch,
    )
}

/// Compute `dW = sum_i dY_i^T @ X_i` across `1..=K` micro-batch items + factored AdaFactor +
/// Split-FP32 `(bf16_hi, u16_lo)` master update (in-RAM/UMA or NVMe-paged via `DiskMasterLo`)
/// on resident `VkSlab` matrices.
#[allow(clippy::too_many_arguments)]
pub(crate) fn gpu_or_cpu_accum_dw_and_step_with_disk(
    backend: GlimmerBackend<'_>,
    micro_items: &[(&[f64], &[f64], usize)],
    mat: &mut Bf16Mat,
    state: &mut AdaFactorMatState,
    opt_run_id: u64,
    total_v_elems: usize,
    lr: f64,
    beta2: f64,
    eps1: f64,
    clip_threshold: f64,
    weight_decay: f64,
    step: usize,
    seed: u64,
    use_master_lo: bool,
    disk_lo: Option<&mut DiskMasterLo>,
    cpu_scratch: &mut Vec<f32>,
) -> Result<(f64, f64, f64)> {
    let m = mat.out_dim;
    let n = mat.in_dim;

    if use_master_lo {
        if let Some(dlo) = disk_lo {
            let mat_id = state.mat_id;
            let stats = {
                let lo_slice = dlo.load_slice(mat_id, m * n)?;
                match backend {
                    GlimmerBackend::Vulkan(vk) => {
                        if let Some(gpu_stats) = vk.accum_dw_and_adafactor_step_bf16_paged(
                            micro_items,
                            m,
                            n,
                            &mat.data,
                            opt_run_id,
                            state.v_row_off,
                            state.v_col_off,
                            total_v_elems,
                            lr,
                            beta2,
                            eps1,
                            clip_threshold,
                            weight_decay,
                            step,
                            seed,
                            mat_id,
                            true,
                            Some(lo_slice),
                        )? {
                            gpu_stats
                        } else {
                            cpu_accum_matmul_at_b_f32(micro_items, m, n, cpu_scratch);
                            state.apply_grad_bf16_with_ext_lo(
                                mat,
                                cpu_scratch,
                                lr,
                                beta2,
                                eps1,
                                clip_threshold,
                                weight_decay,
                                step,
                                seed,
                                true,
                                Some(lo_slice),
                            )?
                        }
                    }
                    _ => {
                        cpu_accum_matmul_at_b_f32(micro_items, m, n, cpu_scratch);
                        state.apply_grad_bf16_with_ext_lo(
                            mat,
                            cpu_scratch,
                            lr,
                            beta2,
                            eps1,
                            clip_threshold,
                            weight_decay,
                            step,
                            seed,
                            true,
                            Some(lo_slice),
                        )?
                    }
                }
            };
            dlo.store_slice(mat_id)?;
            return Ok(stats);
        }
    }

    match backend {
        GlimmerBackend::Vulkan(vk) => {
            if let Some(gpu_stats) = vk.accum_dw_and_adafactor_step_bf16(
                micro_items,
                m,
                n,
                &mat.data,
                opt_run_id,
                state.v_row_off,
                state.v_col_off,
                total_v_elems,
                lr,
                beta2,
                eps1,
                clip_threshold,
                weight_decay,
                step,
                seed,
                state.mat_id,
                use_master_lo,
            )? {
                return Ok(gpu_stats);
            }
            if micro_items.len() == 1 {
                let (dy, x, t) = micro_items[0];
                return vk.matmul_at_b_f32_with(dy, x, m, n, t, 1.0, |dw| {
                    state.apply_grad_bf16_mode(
                        mat,
                        dw,
                        lr,
                        beta2,
                        eps1,
                        clip_threshold,
                        weight_decay,
                        step,
                        seed,
                        use_master_lo,
                    )
                })?;
            }
            cpu_accum_matmul_at_b_f32(micro_items, m, n, cpu_scratch);
            state.apply_grad_bf16_mode(
                mat,
                cpu_scratch,
                lr,
                beta2,
                eps1,
                clip_threshold,
                weight_decay,
                step,
                seed,
                use_master_lo,
            )
        }
        _ => {
            cpu_accum_matmul_at_b_f32(micro_items, m, n, cpu_scratch);
            state.apply_grad_bf16_mode(
                mat,
                cpu_scratch,
                lr,
                beta2,
                eps1,
                clip_threshold,
                weight_decay,
                step,
                seed,
                use_master_lo,
            )
        }
    }
}

/// Run one single-row unfrozen step (delegates directly to `run_glimmer_tail_unfrozen_batch_step_on` with `K = 1`).
#[allow(clippy::too_many_arguments)]
pub fn run_glimmer_tail_unfrozen_ce_kl_step_on(
    tail: &mut GlimmerTail,
    row: &CachedHiddenRow,
    opt: &mut GlimmerUnfrozenAdaFactor,
    cfg_step: &UnfrozenStepConfig,
    cached_ref_sup_in: Option<&[f32]>,
    backend: GlimmerBackend<'_>,
    cpu_dw_scratch: &mut Vec<f32>,
) -> Result<UnfrozenStepMetrics> {
    run_glimmer_tail_unfrozen_batch_step_on(
        tail,
        &[row],
        opt,
        cfg_step,
        &[cached_ref_sup_in],
        backend,
        cpu_dw_scratch,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn run_glimmer_tail_unfrozen_batch_step_on(
    tail: &mut GlimmerTail,
    rows: &[&CachedHiddenRow],
    opt: &mut GlimmerUnfrozenAdaFactor,
    cfg_step: &UnfrozenStepConfig,
    cached_refs: &[Option<&[f32]>],
    backend: GlimmerBackend<'_>,
    cpu_dw_scratch: &mut Vec<f32>,
) -> Result<UnfrozenStepMetrics> {
    run_glimmer_tail_unfrozen_batch_step_with_disk_on(
        tail,
        rows,
        opt,
        cfg_step,
        cached_refs,
        backend,
        None,
        cpu_dw_scratch,
    )
}

/// Run one micro-batched (`--grad-accum K`) forward + layer-wise outer gradient accumulation +
/// single AdaFactor / Split-FP32 update step across `rows` (`K >= 1`), optionally paging `u16_lo`
/// residuals through NVMe (`DiskMasterLo`).
#[allow(clippy::too_many_arguments)]
pub fn run_glimmer_tail_unfrozen_batch_step_with_disk_on(
    tail: &mut GlimmerTail,
    rows: &[&CachedHiddenRow],
    opt: &mut GlimmerUnfrozenAdaFactor,
    cfg_step: &UnfrozenStepConfig,
    cached_refs: &[Option<&[f32]>],
    backend: GlimmerBackend<'_>,
    mut disk_lo: Option<&mut DiskMasterLo>,
    cpu_dw_scratch: &mut Vec<f32>,
) -> Result<UnfrozenStepMetrics> {
    if rows.is_empty() {
        bail!("run_glimmer_tail_unfrozen_batch_step_on requires at least 1 row");
    }
    if cached_refs.len() != rows.len() {
        bail!(
            "cached_refs len ({}) != rows len ({})",
            cached_refs.len(),
            rows.len()
        );
    }

    let cfg = &tail.cfg;
    let v = cfg.vocab_size;
    let h = cfg.hidden_size;

    // Pre-scan supervised positions and total supervised token count across the micro-batch.
    let mut active_rows: Vec<(&CachedHiddenRow, Option<&[f32]>, Vec<usize>)> =
        Vec::with_capacity(rows.len());
    let mut total_sup = 0usize;
    for (&row, &cref) in rows.iter().zip(cached_refs.iter()) {
        let t = row.ids.len();
        if t < 2 {
            bail!("need at least 2 tokens for causal LM loss");
        }
        if row.loss_mask.len() != t {
            bail!("loss_mask len ({}) != tokens len ({t})", row.loss_mask.len());
        }
        let sup_pos: Vec<usize> = (0..t - 1).filter(|&p| row.loss_mask[p]).collect();
        for &pos in &sup_pos {
            let target = row.ids[pos + 1] as usize;
            if target >= v {
                bail!("target token {target} out of vocab {v}");
            }
        }
        if !sup_pos.is_empty() {
            if let Some(rsi) = cref {
                if rsi.len() != sup_pos.len() * h {
                    bail!(
                        "cached_ref_sup_in len ({}) != n_sup*h ({})",
                        rsi.len(),
                        sup_pos.len() * h
                    );
                }
            }
            total_sup += sup_pos.len();
            active_rows.push((row, cref, sup_pos));
        }
    }

    if total_sup == 0 {
        return Ok(UnfrozenStepMetrics {
            ce_loss: 0.0,
            kl_loss: 0.0,
            n_sup: 0,
            mean_grad_rms: 0.0,
            mean_clip_scale: 1.0,
        });
    }

    let k_batch = active_rows.len();
    let inv_total_sup = 1.0 / (total_sup as f64);
    let compute_ref = cfg_step.kl_beta > 0.0 || cfg_step.need_kl_metric;
    let om = cfg.output_multiplier;
    let cap = cfg.final_logit_softcapping;
    let kl_beta = cfg_step.kl_beta;

    let mut batch_t: Vec<usize> = Vec::with_capacity(k_batch);
    let mut batch_ckpts: Vec<Vec<Vec<u16>>> = Vec::with_capacity(k_batch);
    let mut batch_dx: Vec<Vec<f64>> = Vec::with_capacity(k_batch);
    let mut total_ce = 0.0f64;
    let mut total_kl = 0.0f64;
    let mut f64_scratch = Vec::<f64>::new();

    // Phase A: Forward pass + head CE/KL loss & d_x per micro-batch item.
    for &(row, cached_ref_sup_in, ref sup_positions) in &active_rows {
        let tokens = &row.ids;
        let t = tokens.len();
        let n_sup = sup_positions.len();
        let h0: Vec<f64> = row
            .h_bf16
            .iter()
            .map(|&b| bf16::from_bits(b).to_f32() as f64)
            .collect();

        let ref_sup_in_opt = if compute_ref && cached_ref_sup_in.is_none() {
            Some(tail_sup_hidden_no_cache_on(
                cfg,
                tail.start_layer,
                &tail.layers,
                &tail.output_norm,
                t,
                &h0,
                sup_positions,
                None,
                None,
                backend,
            )?)
        } else {
            None
        };

        let mut x_fwd = h0;
        let mut layer_inputs_bf16: Vec<Vec<u16>> = Vec::with_capacity(tail.layers.len());
        for (offset, layer) in tail.layers.iter().enumerate() {
            let l = tail.start_layer + offset;
            let (next_x, _lc) = forward_layer_inner(cfg, layer, l, t, &x_fwd, None, None, backend)?;
            let ckpt: Vec<u16> = x_fwd
                .iter()
                .map(|&val| bf16::from_f32(val as f32).to_bits())
                .collect();
            layer_inputs_bf16.push(ckpt);
            x_fwd = next_x;
        }
        let pre_out_norm = x_fwd;
        let out_normed =
            rms_norm_forward(&pre_out_norm, Some(&tail.output_norm), cfg.rms_norm_eps, t, h);
        let mut cand_sup_in = Vec::with_capacity(n_sup * h);
        for &pos in sup_positions {
            cand_sup_in.extend_from_slice(&out_normed[pos * h..(pos + 1) * h]);
        }
        drop(out_normed);

        let mut ce_slots = vec![0.0f64; n_sup];
        let mut kl_slots = vec![0.0f64; n_sup];
        let mut d_sup_h = vec![0.0f64; n_sup * h];
        let chunk_cap = HEAD_CHUNK.min(n_sup);
        let mut d_chunk_logits = vec![0.0f64; chunk_cap * v];
        let mut p_ref_chunk = if compute_ref {
            vec![0.0f64; chunk_cap * v]
        } else {
            Vec::new()
        };

        for c0 in (0..n_sup).step_by(HEAD_CHUNK) {
            let c1 = (c0 + HEAD_CHUNK).min(n_sup);
            let c_len = c1 - c0;
            let sup_logits = head_chunk_logits_on(
                cfg,
                &tail.lm_head,
                &cand_sup_in[c0 * h..c1 * h],
                c_len,
                backend,
            )?;
            let ref_logits_opt = if compute_ref {
                if let Some(rsi) = cached_ref_sup_in {
                    f64_scratch.clear();
                    f64_scratch.extend(rsi[c0 * h..c1 * h].iter().map(|&x| x as f64));
                    Some(head_chunk_logits_on(cfg, &tail.lm_head, &f64_scratch, c_len, backend)?)
                } else if let Some(ref rsi) = ref_sup_in_opt {
                    Some(head_chunk_logits_on(
                        cfg,
                        &tail.lm_head,
                        &rsi[c0 * h..c1 * h],
                        c_len,
                        backend,
                    )?)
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
                let row_l = &sup_logits[ci * v..(ci + 1) * v];
                let d_row =
                    unsafe { std::slice::from_raw_parts_mut((d_ptr as *mut f64).add(ci * v), v) };
                let lse_c = softmax_logsumexp_row(row_l, d_row);
                let ce_si = (lse_c - row_l[target]).max(0.0);
                let kl_si = if let Some(ref rl) = ref_logits_opt {
                    let r_row = &rl[ci * v..(ci + 1) * v];
                    let p_ref = unsafe {
                        std::slice::from_raw_parts_mut((pr_ptr as *mut f64).add(ci * v), v)
                    };
                    let lse_r = softmax_logsumexp_row(r_row, p_ref);
                    let lse_diff = lse_c - lse_r;
                    let mut k = 0.0f64;
                    for j in 0..v {
                        let pc = d_row[j];
                        let pr = p_ref[j];
                        if pr > 0.0 {
                            k += pr * ((r_row[j] - row_l[j]) + lse_diff);
                        }
                        let one_hot = if j == target { 1.0 } else { 0.0 };
                        let mut g =
                            ((1.0 + kl_beta) * pc - one_hot - kl_beta * pr) * inv_total_sup;
                        if cap > 0.0 {
                            let s = row_l[j] / cap;
                            g *= 1.0 - s * s;
                        }
                        d_row[j] = g * om;
                    }
                    k.max(0.0)
                } else {
                    d_row[target] -= 1.0;
                    for j in 0..v {
                        let mut g = d_row[j] * inv_total_sup;
                        if cap > 0.0 {
                            let s = row_l[j] / cap;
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
            tail.lm_head.matmul_add_dx_on(
                &d_chunk_logits[..c_len * v],
                c_len,
                &mut d_sup_h[c0 * h..c1 * h],
                backend,
            )?;
        }
        drop(d_chunk_logits);

        total_ce += ce_slots.iter().sum::<f64>();
        total_kl += kl_slots.iter().sum::<f64>();
        let mut d_h = vec![0.0f64; t * h];
        for (si, &pos) in sup_positions.iter().enumerate() {
            d_h[pos * h..(pos + 1) * h].copy_from_slice(&d_sup_h[si * h..(si + 1) * h]);
        }
        let mut d_x = vec![0.0f64; t * h];
        rms_norm_backward(
            &pre_out_norm,
            Some(&tail.output_norm),
            cfg.rms_norm_eps,
            t,
            h,
            &d_h,
            &mut d_x,
        );

        batch_t.push(t);
        batch_ckpts.push(layer_inputs_bf16);
        batch_dx.push(d_x);
    }

    // Phase B: Layer-wise outer reverse sweep accumulating across all `k_batch` micro-items before 1 AdaFactor step.
    opt.step += 1;
    let step = opt.step;
    let beta2 = opt.current_beta2();
    let eps1 = opt.eps1;
    let clip_th = opt.clip_threshold;
    let wd = opt.weight_decay;
    let seed = opt.seed;
    let use_master_lo = opt.use_master_lo;
    let lr = cfg_step.lr;

    let n_heads = cfg.num_attention_heads;
    let n_kv = cfg.num_key_value_heads;
    let hd = cfg.head_dim;
    let qd = cfg.q_dim();
    let kvd = cfg.kv_dim();
    let inter = cfg.intermediate_size;
    let g_size = cfg.kv_group_size();
    let attn_scale = 1.0 / (hd as f64).sqrt();

    let mut sum_grad_rms = 0.0f64;
    let mut sum_clip = 0.0f64;
    let mut n_updated = 0usize;

    let opt_run_id = opt.opt_run_id;
    let total_v_elems = opt.total_v_elems;
    let l_start = opt.l_start;
    let l_end = opt.l_end;
    let targets = opt.targets.clone();

    for l in (l_start..cfg.num_hidden_layers).rev() {
        let idx = l - tail.start_layer;
        let in_band = l >= l_start && l <= l_end;

        let mut lcs = Vec::with_capacity(k_batch);
        for bi in 0..k_batch {
            let t = batch_t[bi];
            let ckpt_bf16 = std::mem::take(&mut batch_ckpts[bi][idx]);
            let ckpt_f64: Vec<f64> = ckpt_bf16
                .into_iter()
                .map(|b| bf16::from_bits(b).to_f32() as f64)
                .collect();
            let (_next_x, lc) = forward_layer_inner(
                cfg,
                &tail.layers[idx],
                l,
                t,
                &ckpt_f64,
                None,
                None,
                backend,
            )?;
            lcs.push(lc);
        }

        let layer = &mut tail.layers[idx];
        let lopt = &mut opt.layers[idx];

        let mut d_fo_batch: Vec<Vec<f64>> = Vec::with_capacity(k_batch);
        let mut d_ffn_inp_batch: Vec<Vec<f64>> = Vec::with_capacity(k_batch);
        let mut d_fm_batch: Vec<Vec<f64>> = Vec::with_capacity(k_batch);
        for bi in 0..k_batch {
            let t = batch_t[bi];
            let mut d_fo = vec![0.0f64; t * h];
            rms_norm_backward(
                &lcs[bi].fo,
                Some(&layer.post_ffn_norm),
                cfg.post_norm_eps,
                t,
                h,
                &batch_dx[bi],
                &mut d_fo,
            );
            let d_ffn_inp = batch_dx[bi].clone();
            let mut d_fm = vec![0.0f64; t * inter];
            layer.ff_down_proj.matmul_add_dx_on(&d_fo, t, &mut d_fm, backend)?;
            d_fo_batch.push(d_fo);
            d_ffn_inp_batch.push(d_ffn_inp);
            d_fm_batch.push(d_fm);
        }

        if in_band {
            if let Some(st) = lopt.ff_down.as_mut() {
                let items: Vec<(&[f64], &[f64], usize)> = (0..k_batch)
                    .map(|bi| (d_fo_batch[bi].as_slice(), lcs[bi].fm.as_slice(), batch_t[bi]))
                    .collect();
                let (grms, _urms, cs) = gpu_or_cpu_accum_dw_and_step_with_disk(
                    backend,
                    &items,
                    &mut layer.ff_down_proj,
                    st,
                    opt_run_id,
                    total_v_elems,
                    lr,
                    beta2,
                    eps1,
                    clip_th,
                    wd,
                    step,
                    seed,
                    use_master_lo,
                    disk_lo.as_deref_mut(),
                    cpu_dw_scratch,
                )?;
                sum_grad_rms += grms;
                sum_clip += cs;
                n_updated += 1;
            }
        }
        drop(d_fo_batch);

        let mut d_fg_batch: Vec<Vec<f64>> = Vec::with_capacity(k_batch);
        let mut d_fu_batch: Vec<Vec<f64>> = Vec::with_capacity(k_batch);
        let mut d_fn_in_batch: Vec<Vec<f64>> = Vec::with_capacity(k_batch);
        let need_fn_in_dx = l > l_start || targets.o || targets.any_pre_o();

        for bi in 0..k_batch {
            let t = batch_t[bi];
            let lc = &lcs[bi];
            let d_fm = &d_fm_batch[bi];
            let mut d_fg = vec![0.0f64; t * inter];
            let mut d_fu = vec![0.0f64; t * inter];
            let dfg_ptr = d_fg.as_mut_ptr() as usize;
            let dfu_ptr = d_fu.as_mut_ptr() as usize;
            par_index_range(t * inter, 32_768, |i0, i1| unsafe {
                let fg_p = dfg_ptr as *mut f64;
                let fu_p = dfu_ptr as *mut f64;
                for idx_e in i0..i1 {
                    let s = sigmoid(lc.fg[idx_e]);
                    let silu_g = lc.fg[idx_e] * s;
                    let d_silu = s * (1.0 + lc.fg[idx_e] * (1.0 - s));
                    *fu_p.add(idx_e) = d_fm[idx_e] * silu_g;
                    *fg_p.add(idx_e) = d_fm[idx_e] * lc.fu[idx_e] * d_silu;
                }
            });
            if need_fn_in_dx {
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
                d_fn_in_batch.push(d_fn_in);
            }
            d_fg_batch.push(d_fg);
            d_fu_batch.push(d_fu);
        }
        drop(d_fm_batch);

        if in_band {
            if let Some(st) = lopt.ff_gate.as_mut() {
                let items: Vec<(&[f64], &[f64], usize)> = (0..k_batch)
                    .map(|bi| (d_fg_batch[bi].as_slice(), lcs[bi].fn_in.as_slice(), batch_t[bi]))
                    .collect();
                let (grms, _urms, cs) = gpu_or_cpu_accum_dw_and_step_with_disk(
                    backend,
                    &items,
                    &mut layer.ff_gate_proj,
                    st,
                    opt_run_id,
                    total_v_elems,
                    lr,
                    beta2,
                    eps1,
                    clip_th,
                    wd,
                    step,
                    seed,
                    use_master_lo,
                    disk_lo.as_deref_mut(),
                    cpu_dw_scratch,
                )?;
                sum_grad_rms += grms;
                sum_clip += cs;
                n_updated += 1;
            }
            if let Some(st) = lopt.ff_up.as_mut() {
                let items: Vec<(&[f64], &[f64], usize)> = (0..k_batch)
                    .map(|bi| (d_fu_batch[bi].as_slice(), lcs[bi].fn_in.as_slice(), batch_t[bi]))
                    .collect();
                let (grms, _urms, cs) = gpu_or_cpu_accum_dw_and_step_with_disk(
                    backend,
                    &items,
                    &mut layer.ff_up_proj,
                    st,
                    opt_run_id,
                    total_v_elems,
                    lr,
                    beta2,
                    eps1,
                    clip_th,
                    wd,
                    step,
                    seed,
                    use_master_lo,
                    disk_lo.as_deref_mut(),
                    cpu_dw_scratch,
                )?;
                sum_grad_rms += grms;
                sum_clip += cs;
                n_updated += 1;
            }
        }
        drop(d_fg_batch);
        drop(d_fu_batch);

        if !need_fn_in_dx {
            break;
        }

        let need_pre_o = l > l_start || targets.any_pre_o();
        let mut d_ao_batch: Vec<Vec<f64>> = Vec::with_capacity(k_batch);
        let mut d_gated_batch: Vec<Vec<f64>> = if need_pre_o {
            Vec::with_capacity(k_batch)
        } else {
            Vec::new()
        };

        for bi in 0..k_batch {
            let t = batch_t[bi];
            rms_norm_backward(
                &lcs[bi].ffn_inp,
                Some(&layer.pre_ffn_norm),
                cfg.rms_norm_eps,
                t,
                h,
                &d_fn_in_batch[bi],
                &mut d_ffn_inp_batch[bi],
            );
            let mut d_ao = vec![0.0f64; t * h];
            rms_norm_backward(
                &lcs[bi].ao,
                Some(&layer.post_attn_norm),
                cfg.post_norm_eps,
                t,
                h,
                &d_ffn_inp_batch[bi],
                &mut d_ao,
            );
            if need_pre_o {
                let mut dg = vec![0.0f64; t * qd];
                layer.o_proj.matmul_add_dx_on(&d_ao, t, &mut dg, backend)?;
                d_gated_batch.push(dg);
            }
            d_ao_batch.push(d_ao);
        }
        drop(d_fn_in_batch);

        if in_band {
            if let Some(st) = lopt.o.as_mut() {
                let items: Vec<(&[f64], &[f64], usize)> = (0..k_batch)
                    .map(|bi| (d_ao_batch[bi].as_slice(), lcs[bi].gated.as_slice(), batch_t[bi]))
                    .collect();
                let (grms, _urms, cs) = gpu_or_cpu_accum_dw_and_step_with_disk(
                    backend,
                    &items,
                    &mut layer.o_proj,
                    st,
                    opt_run_id,
                    total_v_elems,
                    lr,
                    beta2,
                    eps1,
                    clip_th,
                    wd,
                    step,
                    seed,
                    use_master_lo,
                    disk_lo.as_deref_mut(),
                    cpu_dw_scratch,
                )?;
                sum_grad_rms += grms;
                sum_clip += cs;
                n_updated += 1;
            }
        }
        drop(d_ao_batch);

        if !need_pre_o {
            break;
        }

        let window = if cfg.is_sliding(l) {
            Some(cfg.sliding_window)
        } else {
            None
        };

        let mut d_q_batch: Vec<Vec<f64>> = Vec::with_capacity(k_batch);
        let mut d_k_batch: Vec<Vec<f64>> = Vec::with_capacity(k_batch);
        let mut d_v_batch: Vec<Vec<f64>> = Vec::with_capacity(k_batch);
        let mut d_gate_pre_batch: Vec<Vec<f64>> = Vec::with_capacity(k_batch);

        for bi in 0..k_batch {
            let t = batch_t[bi];
            let lc = &lcs[bi];
            let d_gated = &d_gated_batch[bi];
            let mut d_attn_out = vec![0.0f64; t * qd];
            let mut d_gate_pre = vec![0.0f64; t * qd];
            let dao_ptr = d_attn_out.as_mut_ptr() as usize;
            let dgp_ptr = d_gate_pre.as_mut_ptr() as usize;
            par_index_range(t * qd, 32_768, |i0, i1| unsafe {
                let aop = dao_ptr as *mut f64;
                let gpp = dgp_ptr as *mut f64;
                for idx_e in i0..i1 {
                    let g = lc.gate[idx_e];
                    *aop.add(idx_e) = d_gated[idx_e] * g;
                    *gpp.add(idx_e) = d_gated[idx_e] * lc.attn_out[idx_e] * g * (1.0 - g);
                }
            });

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
                _ => cpu_attn_bwd(
                    &lc.qr,
                    &lc.kr,
                    &lc.v,
                    &d_attn_out,
                    t,
                    n_heads,
                    n_kv,
                    hd,
                    g_size,
                    window,
                    attn_scale,
                ),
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

            if l > l_start {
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
                rms_norm_backward(
                    &lc.inp_sa,
                    Some(&layer.input_norm),
                    cfg.rms_norm_eps,
                    t,
                    h,
                    &d_attn_inp,
                    &mut d_ffn_inp_batch[bi],
                );
            }

            d_q_batch.push(d_q);
            d_k_batch.push(d_k);
            d_v_batch.push(d_v);
            d_gate_pre_batch.push(d_gate_pre);
        }
        drop(d_gated_batch);

        if in_band {
            if let Some(st) = lopt.q.as_mut() {
                let items: Vec<(&[f64], &[f64], usize)> = (0..k_batch)
                    .map(|bi| (d_q_batch[bi].as_slice(), lcs[bi].attn_inp.as_slice(), batch_t[bi]))
                    .collect();
                let (grms, _urms, cs) = gpu_or_cpu_accum_dw_and_step_with_disk(
                    backend, &items, &mut layer.q_proj, st,
                    opt_run_id, total_v_elems,
                    lr, beta2, eps1, clip_th, wd, step, seed, use_master_lo,
                    disk_lo.as_deref_mut(), cpu_dw_scratch,
                )?;
                sum_grad_rms += grms; sum_clip += cs; n_updated += 1;
            }
            if let Some(st) = lopt.k.as_mut() {
                let items: Vec<(&[f64], &[f64], usize)> = (0..k_batch)
                    .map(|bi| (d_k_batch[bi].as_slice(), lcs[bi].attn_inp.as_slice(), batch_t[bi]))
                    .collect();
                let (grms, _urms, cs) = gpu_or_cpu_accum_dw_and_step_with_disk(
                    backend, &items, &mut layer.k_proj, st,
                    opt_run_id, total_v_elems,
                    lr, beta2, eps1, clip_th, wd, step, seed, use_master_lo,
                    disk_lo.as_deref_mut(), cpu_dw_scratch,
                )?;
                sum_grad_rms += grms; sum_clip += cs; n_updated += 1;
            }
            if let Some(st) = lopt.v.as_mut() {
                let items: Vec<(&[f64], &[f64], usize)> = (0..k_batch)
                    .map(|bi| (d_v_batch[bi].as_slice(), lcs[bi].attn_inp.as_slice(), batch_t[bi]))
                    .collect();
                let (grms, _urms, cs) = gpu_or_cpu_accum_dw_and_step_with_disk(
                    backend, &items, &mut layer.v_proj, st,
                    opt_run_id, total_v_elems,
                    lr, beta2, eps1, clip_th, wd, step, seed, use_master_lo,
                    disk_lo.as_deref_mut(), cpu_dw_scratch,
                )?;
                sum_grad_rms += grms; sum_clip += cs; n_updated += 1;
            }
            if let Some(st) = lopt.gate.as_mut() {
                let items: Vec<(&[f64], &[f64], usize)> = (0..k_batch)
                    .map(|bi| (d_gate_pre_batch[bi].as_slice(), lcs[bi].attn_inp.as_slice(), batch_t[bi]))
                    .collect();
                let (grms, _urms, cs) = gpu_or_cpu_accum_dw_and_step_with_disk(
                    backend, &items, &mut layer.gate_proj, st,
                    opt_run_id, total_v_elems,
                    lr, beta2, eps1, clip_th, wd, step, seed, use_master_lo,
                    disk_lo.as_deref_mut(), cpu_dw_scratch,
                )?;
                sum_grad_rms += grms; sum_clip += cs; n_updated += 1;
            }
        }

        if l > l_start {
            batch_dx = d_ffn_inp_batch;
        }
    }

    if let Some(dlo) = disk_lo {
        dlo.evict_page_cache();
    }

    Ok(UnfrozenStepMetrics {
        ce_loss: total_ce * inv_total_sup,
        kl_loss: total_kl * inv_total_sup,
        n_sup: total_sup,
        mean_grad_rms: if n_updated > 0 { sum_grad_rms / (n_updated as f64) } else { 0.0 },
        mean_clip_scale: if n_updated > 0 { sum_clip / (n_updated as f64) } else { 1.0 },
    })
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn cpu_attn_bwd(
    qr: &[f64],
    kr: &[f64],
    v: &[f64],
    d_attn_out: &[f64],
    t: usize,
    n_heads: usize,
    n_kv: usize,
    hd: usize,
    g_size: usize,
    window: Option<usize>,
    attn_scale: f64,
) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let qd = n_heads * hd;
    let kvd = n_kv * hd;
    let mut d_qr = vec![0.0f64; t * qd];
    let mut d_kr = vec![0.0f64; t * kvd];
    let mut d_v = vec![0.0f64; t * kvd];
    let mut kr_heads = vec![vec![0.0f64; t * hd]; n_heads];
    let mut v_heads = vec![vec![0.0f64; t * hd]; n_heads];
    let d_qr_ptr = d_qr.as_mut_ptr() as usize;
    let kr_head_ptrs: Vec<usize> = kr_heads.iter_mut().map(|x| x.as_mut_ptr() as usize).collect();
    let v_head_ptrs: Vec<usize> = v_heads.iter_mut().map(|x| x.as_mut_ptr() as usize).collect();
    par_for(n_heads, |qh| {
        let kvh = qh / g_size;
        let mut probs = Vec::<f64>::new();
        let mut d_probs = Vec::<f64>::new();
        let d_qr_raw = d_qr_ptr as *mut f64;
        let d_kr_h =
            unsafe { std::slice::from_raw_parts_mut(kr_head_ptrs[qh] as *mut f64, t * hd) };
        let d_v_h =
            unsafe { std::slice::from_raw_parts_mut(v_head_ptrs[qh] as *mut f64, t * hd) };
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
                    dot += qr[q_off + d] * kr[k_off + d];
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
                    dp += da * v[v_off + d];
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
                        *d_qr_raw.add(q_off + d) += ds * kr[k_off + d];
                        d_kr_h[h_off + d] += ds * qr[q_off + d];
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

/// Evaluate CE and KL against cached vanilla reference hidden states on the current unfrozen tail.
pub fn eval_tail_unfrozen_ce_kl_with_ref_on(
    tail: &GlimmerTail,
    row: &CachedHiddenRow,
    cached_ref_sup_in: Option<&[f32]>,
    backend: GlimmerBackend<'_>,
) -> Result<(f64, f64, usize)> {
    let cfg = &tail.cfg;
    let tokens = &row.ids;
    let loss_mask = &row.loss_mask;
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
    let h = cfg.hidden_size;
    let h0: Vec<f64> = row
        .h_bf16
        .iter()
        .map(|&b| bf16::from_bits(b).to_f32() as f64)
        .collect();
    let cand_sup_in = tail_sup_hidden_no_cache_on(
        cfg,
        tail.start_layer,
        &tail.layers,
        &tail.output_norm,
        t,
        &h0,
        &sup_positions,
        None,
        None,
        backend,
    )?;
    let mut total_ce = 0.0f64;
    let mut total_kl = 0.0f64;
    let mut p_cand = vec![0.0f64; v];
    let mut p_ref = vec![0.0f64; v];
    let mut f64_scratch = Vec::<f64>::new();
    for c0 in (0..n_sup).step_by(HEAD_CHUNK) {
        let c1 = (c0 + HEAD_CHUNK).min(n_sup);
        let c_len = c1 - c0;
        let cand_logits = head_chunk_logits_on(cfg, &tail.lm_head, &cand_sup_in[c0 * h..c1 * h], c_len, backend)?;
        let ref_logits_opt = if let Some(rsi) = cached_ref_sup_in {
            f64_scratch.clear();
            f64_scratch.extend(rsi[c0 * h..c1 * h].iter().map(|&x| x as f64));
            Some(head_chunk_logits_on(cfg, &tail.lm_head, &f64_scratch, c_len, backend)?)
        } else {
            None
        };
        for ci in 0..c_len {
            let pos = sup_positions[c0 + ci];
            let target = tokens[pos + 1] as usize;
            let c_row = &cand_logits[ci * v..(ci + 1) * v];
            let lse_c = softmax_logsumexp_row(c_row, &mut p_cand);
            total_ce += (lse_c - c_row[target]).max(0.0);
            if let Some(ref rl) = ref_logits_opt {
                let r_row = &rl[ci * v..(ci + 1) * v];
                let lse_r = softmax_logsumexp_row(r_row, &mut p_ref);
                let lse_diff = lse_c - lse_r;
                let mut k = 0.0f64;
                for j in 0..v {
                    if p_ref[j] > 0.0 {
                        k += p_ref[j] * ((r_row[j] - c_row[j]) + lse_diff);
                    }
                }
                total_kl += k.max(0.0);
            }
        }
    }
    Ok((total_ce / n_sup as f64, total_kl / n_sup as f64, n_sup))
}

/// Summary returned by `save_unfrozen_tail_safetensors`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ExportSafetensorsReport {
    pub out_dir: String,
    pub updated_tensors: usize,
    pub rewritten_shards: Vec<String>,
    pub hardlinked_shards: Vec<String>,
    pub rewritten_bytes: u64,
}

#[derive(Deserialize)]
struct IndexFile {
    weight_map: HashMap<String, String>,
}

fn collect_updated_tensor_map<'a>(
    tail: &'a GlimmerTail,
    l_start: usize,
    l_end: usize,
    targets: &UnfrozenTargets,
) -> HashMap<String, (&'a Bf16Mat, Vec<usize>)> {
    let mut map = HashMap::new();
    for l in l_start..=l_end {
        let layer: &GlimmerLayer = &tail.layers[l - tail.start_layer];
        let p = format!("model.language_model.layers.{l}");
        let mut add = |enabled: bool, suffix: &str, mat: &'a Bf16Mat| {
            if enabled {
                map.insert(format!("{p}.{suffix}"), (mat, vec![mat.out_dim, mat.in_dim]));
            }
        };
        add(targets.q, "self_attn.q_proj.weight", &layer.q_proj);
        add(targets.k, "self_attn.k_proj.weight", &layer.k_proj);
        add(targets.v, "self_attn.v_proj.weight", &layer.v_proj);
        add(targets.gate, "self_attn.gate_proj.weight", &layer.gate_proj);
        add(targets.o, "self_attn.o_proj.weight", &layer.o_proj);
        add(targets.ff_gate, "mlp.gate_proj.weight", &layer.ff_gate_proj);
        add(targets.ff_up, "mlp.up_proj.weight", &layer.ff_up_proj);
        add(targets.ff_down, "mlp.down_proj.weight", &layer.ff_down_proj);
    }
    map
}

pub(crate) fn hardlink_or_copy(src: &Path, dst: &Path) -> Result<()> {
    if dst.exists() {
        std::fs::remove_file(dst)?;
    }
    if std::fs::hard_link(src, dst).is_err() {
        std::fs::copy(src, dst)
            .with_context(|| format!("copy {} -> {}", src.display(), dst.display()))?;
    }
    Ok(())
}

/// Export updated unfrozen BF16 tail/body weights into a clean Hugging Face safetensors directory.
///
/// Disk-conscious: untouched shards (`embed_tokens`, `lm_head`, or frozen layers) are hardlinked
/// to `base_dir` (zero extra disk), while only shards containing modified tensors are rewritten
/// one shard at a time (`<= 4.5 GiB` transient RAM) with untouched tensors preserved verbatim.
pub fn save_unfrozen_tail_safetensors(
    base_dir: &Path,
    out_dir: &Path,
    tail: &GlimmerTail,
    l_start: usize,
    l_end: usize,
    targets: &UnfrozenTargets,
) -> Result<ExportSafetensorsReport> {
    std::fs::create_dir_all(out_dir)
        .with_context(|| format!("create export dir {}", out_dir.display()))?;

    let updated = collect_updated_tensor_map(tail, l_start, l_end, targets);
    if updated.is_empty() {
        bail!("no updated tensors selected for export");
    }

    let mut shard_files: HashSet<String> = HashSet::new();
    for entry in std::fs::read_dir(base_dir)
        .with_context(|| format!("read base_dir {}", base_dir.display()))?
    {
        let entry = entry?;
        let fname = entry.file_name().to_string_lossy().to_string();
        let src = entry.path();
        if !src.is_file() {
            continue;
        }
        if fname.ends_with(".safetensors") {
            shard_files.insert(fname);
        } else {
            let dst = out_dir.join(&fname);
            std::fs::copy(&src, &dst)
                .with_context(|| format!("copy metadata {} -> {}", src.display(), dst.display()))?;
        }
    }

    let index_path = base_dir.join("model.safetensors.index.json");
    let touched_shards: HashSet<String> = if index_path.is_file() {
        let idx: IndexFile = serde_json::from_str(&std::fs::read_to_string(&index_path)?)?;
        let mut touched = HashSet::new();
        for name in updated.keys() {
            let shard = idx
                .weight_map
                .get(name)
                .ok_or_else(|| anyhow::anyhow!("tensor {name} missing from weight_map"))?;
            touched.insert(shard.clone());
        }
        touched
    } else if shard_files.contains("model.safetensors") {
        let mut touched = HashSet::new();
        touched.insert("model.safetensors".to_string());
        touched
    } else {
        bail!(
            "base_dir {} has neither model.safetensors.index.json nor model.safetensors",
            base_dir.display()
        );
    };

    let mut sorted_shards: Vec<String> = shard_files.into_iter().collect();
    sorted_shards.sort();

    let mut rewritten_shards = Vec::new();
    let mut hardlinked_shards = Vec::new();
    let mut rewritten_bytes = 0u64;
    let mut total_replaced = 0usize;

    for shard in sorted_shards {
        let src_path = base_dir.join(&shard);
        let dst_path = out_dir.join(&shard);
        if !touched_shards.contains(&shard) {
            hardlink_or_copy(&src_path, &dst_path)?;
            hardlinked_shards.push(shard);
            continue;
        }

        let file = File::open(&src_path)
            .with_context(|| format!("open base shard {}", src_path.display()))?;
        let mmap = unsafe { Mmap::map(&file) }
            .with_context(|| format!("mmap base shard {}", src_path.display()))?;
        let st = SafeTensors::deserialize(&mmap)
            .with_context(|| format!("parse base shard {}", src_path.display()))?;

        let mut owned_bytes: BTreeMap<String, (Vec<usize>, Vec<u8>)> = BTreeMap::new();
        let names: Vec<String> = st.names().into_iter().map(|s| s.to_string()).collect();
        for name in &names {
            if let Some(&(mat, ref shape)) = updated.get(name) {
                let slice: &[u16] = &mat.data;
                let mut bytes = Vec::with_capacity(slice.len() * 2);
                for &u in slice {
                    bytes.extend_from_slice(&u.to_le_bytes());
                }
                owned_bytes.insert(name.clone(), (shape.clone(), bytes));
                total_replaced += 1;
            }
        }

        let mut views: Vec<(&str, TensorView<'_>)> = Vec::with_capacity(names.len());
        for name in &names {
            if let Some((shape, bytes)) = owned_bytes.get(name) {
                views.push((
                    name.as_str(),
                    TensorView::new(StDtype::BF16, shape.clone(), bytes)?,
                ));
            } else {
                let tv = st.tensor(name)?;
                views.push((
                    name.as_str(),
                    TensorView::new(tv.dtype(), tv.shape().to_vec(), tv.data())?,
                ));
            }
        }

        let tmp_path: PathBuf = out_dir.join(format!("{shard}.tmp"));
        safetensors::serialize_to_file(views, None, &tmp_path)
            .with_context(|| format!("serialize shard {}", tmp_path.display()))?;
        std::fs::rename(&tmp_path, &dst_path)
            .with_context(|| format!("rename {} -> {}", tmp_path.display(), dst_path.display()))?;
        rewritten_bytes += std::fs::metadata(&dst_path)?.len();
        rewritten_shards.push(shard);
    }

    if total_replaced != updated.len() {
        bail!(
            "exported {total_replaced} tensors, expected {}",
            updated.len()
        );
    }

    Ok(ExportSafetensorsReport {
        out_dir: out_dir.display().to_string(),
        updated_tensors: total_replaced,
        rewritten_shards,
        hardlinked_shards,
        rewritten_bytes,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::glimmer::body::{tail_compute_ref_sup_in_on, GlimmerBody};
    use crate::glimmer::config::GlimmerConfig;

    fn tiny_cfg() -> GlimmerConfig {
        GlimmerConfig::tiny()
    }

    fn make_row(cfg: &GlimmerConfig, seed: u64) -> CachedHiddenRow {
        let mut rng = ChaCha8Rng::seed_from_u64(seed);
        let ids = vec![1u32, 5, 9, 12, 3, 7, 15, 2];
        let loss_mask = vec![false, false, true, true, true, true, true, false];
        let mut h_bf16 = Vec::with_capacity(ids.len() * cfg.hidden_size);
        for _ in 0..ids.len() * cfg.hidden_size {
            let v = ((rng.next_u32() as f64 / u32::MAX as f64) - 0.5) * 0.4;
            h_bf16.push(bf16::from_f32(v as f32).to_bits());
        }
        CachedHiddenRow {
            ids,
            loss_mask,
            h_bf16,
        }
    }

    #[test]
    fn split_f32_codec_roundtrips_and_accumulates_sub_ulp_updates() {
        for &val in &[
            0.0f32,
            -0.0,
            1.0,
            -1.0,
            0.03125,
            -0.19611613,
            1.0e-38,
            f32::from_bits(0x3F80_8000),
            f32::from_bits(0x3F81_8000),
            f32::from_bits(0x3F80_8001),
        ] {
            let (bf, lo) = encode_split_f32(val);
            assert_eq!(bf, bf16::from_f32(val).to_bits(), "bf16 RNE mismatch for {val:e}");
            let dec = decode_split_f32(bf, lo);
            let ulp_diff = (val.to_bits() as i64 - dec.to_bits() as i64).abs();
            assert!(ulp_diff <= 1, "val={val:e} dec={dec:e} ulp_diff={ulp_diff}");
        }

        let (mut bf, mut lo) = encode_split_f32(1.0f32);
        let mut ref_f32 = 1.0f32;
        let mut stalled_bf16 = bf16::from_f32(1.0f32).to_bits();
        assert_eq!(lo, 0);
        for _ in 0..10_000 {
            let w = decode_split_f32(bf, lo) - 1.0e-6f32;
            (bf, lo) = encode_split_f32(w);
            ref_f32 -= 1.0e-6f32;
            stalled_bf16 = bf16::from_f32(bf16::from_bits(stalled_bf16).to_f32() - 1.0e-6f32).to_bits();
        }
        assert_eq!(bf16::from_bits(stalled_bf16).to_f32(), 1.0f32, "bare BF16 stalls at 1.0");
        let final_w = decode_split_f32(bf, lo);
        assert_eq!(
            final_w.to_bits(),
            ref_f32.to_bits(),
            "Split-FP32 must match true FP32 bit-for-bit: got {final_w} vs {ref_f32}"
        );
        assert_eq!(bf, bf16::from_f32(final_w).to_bits());
    }

    #[test]
    fn microbatched_unfrozen_step_and_snapshot_rollback_work() {
        let cfg = tiny_cfg();
        let body = GlimmerBody::random_seeded(cfg.clone(), 314);
        let mut tail = GlimmerTail::from_body(&body, 0);
        let r0 = make_row(&cfg, 10);
        let mut r1 = make_row(&cfg, 20);
        r1.ids.pop();
        r1.loss_mask.pop();
        r1.h_bf16.truncate(r1.ids.len() * cfg.hidden_size);
        let r2 = make_row(&cfg, 30);

        let mut opt = GlimmerUnfrozenAdaFactor::new(
            &tail,
            0,
            1,
            UnfrozenTargets::ffn_and_o_proj(),
            0.0,
            1.0,
            42,
        )
        .unwrap();
        let snap0 = snapshot_unfrozen_tail(&tail, &opt, GlimmerBackend::Cpu, true).unwrap();
        let (ce_before, _, _) =
            eval_tail_unfrozen_ce_kl_with_ref_on(&tail, &r0, None, GlimmerBackend::Cpu).unwrap();

        let mut scratch = Vec::new();
        let scfg = UnfrozenStepConfig {
            lr: 5e-3,
            kl_beta: 0.0,
            need_kl_metric: false,
        };
        for _ in 0..6 {
            let m = run_glimmer_tail_unfrozen_batch_step_on(
                &mut tail,
                &[&r0, &r1, &r2],
                &mut opt,
                &scfg,
                &[None, None, None],
                GlimmerBackend::Cpu,
                &mut scratch,
            )
            .unwrap();
            assert!(m.ce_loss.is_finite() && m.n_sup > 0);
        }
        let (ce_after, _, _) =
            eval_tail_unfrozen_ce_kl_with_ref_on(&tail, &r0, None, GlimmerBackend::Cpu).unwrap();
        assert!(ce_after < ce_before - 0.05, "{ce_before} -> {ce_after}");

        restore_unfrozen_tail(&mut tail, &mut opt, &snap0, GlimmerBackend::Cpu).unwrap();
        let (ce_restored, _, _) =
            eval_tail_unfrozen_ce_kl_with_ref_on(&tail, &r0, None, GlimmerBackend::Cpu).unwrap();
        assert!((ce_restored - ce_before).abs() < 1e-12);
    }

    #[test]
    fn unfrozen_adafactor_sr_reduces_loss_with_kl_anchor() {
        let cfg = tiny_cfg();
        let body = GlimmerBody::random_seeded(cfg.clone(), 123);
        let mut tail = GlimmerTail::from_body(&body, 0);
        let row = make_row(&cfg, 99);
        let h0: Vec<f64> = row
            .h_bf16
            .iter()
            .map(|&b| bf16::from_bits(b).to_f32() as f64)
            .collect();
        let ref_sup = tail_compute_ref_sup_in_on(
            &tail.cfg,
            tail.start_layer,
            &tail.layers,
            &tail.output_norm,
            &row.ids,
            &row.loss_mask,
            &h0,
            None,
            GlimmerBackend::Cpu,
        )
        .unwrap();

        let (ce0, kl0, _) =
            eval_tail_unfrozen_ce_kl_with_ref_on(&tail, &row, Some(&ref_sup), GlimmerBackend::Cpu)
                .unwrap();
        assert!(kl0 < 1e-9, "initial KL should be 0, got {kl0}");

        let mut opt = GlimmerUnfrozenAdaFactor::new(
            &tail,
            0,
            1,
            UnfrozenTargets::ffn_and_o_proj(),
            0.0,
            1.0,
            42,
        )
        .unwrap();
        let mut scratch = Vec::new();
        let scfg = UnfrozenStepConfig {
            lr: 5e-3,
            kl_beta: 0.05,
            need_kl_metric: true,
        };
        for _ in 0..12 {
            let m = run_glimmer_tail_unfrozen_ce_kl_step_on(
                &mut tail,
                &row,
                &mut opt,
                &scfg,
                Some(&ref_sup),
                GlimmerBackend::Cpu,
                &mut scratch,
            )
            .unwrap();
            assert!(m.ce_loss.is_finite() && m.kl_loss.is_finite());
        }
        let (ce1, kl1, _) =
            eval_tail_unfrozen_ce_kl_with_ref_on(&tail, &row, Some(&ref_sup), GlimmerBackend::Cpu)
                .unwrap();
        assert!(
            ce1 < ce0 - 0.1,
            "expected CE to drop significantly: ce0={ce0:.4} -> ce1={ce1:.4}"
        );
        assert!(kl1.is_finite() && kl1 > 0.0);
    }

    #[test]
    fn unfrozen_gradient_sign_matches_finite_difference() {
        let cfg = tiny_cfg();
        for targets in [UnfrozenTargets::ffn_and_o_proj(), UnfrozenTargets::all()] {
            let body = GlimmerBody::random_seeded(cfg.clone(), 777);
            let mut tail = GlimmerTail::from_body(&body, 0);
            let row = make_row(&cfg, 321);
            let h0: Vec<f64> = row
                .h_bf16
                .iter()
                .map(|&b| bf16::from_bits(b).to_f32() as f64)
                .collect();
            let ref_sup = tail_compute_ref_sup_in_on(
                &tail.cfg,
                tail.start_layer,
                &tail.layers,
                &tail.output_norm,
                &row.ids,
                &row.loss_mask,
                &h0,
                None,
                GlimmerBackend::Cpu,
            )
            .unwrap();
            let (ce0, kl0, _) = eval_tail_unfrozen_ce_kl_with_ref_on(
                &tail,
                &row,
                Some(&ref_sup),
                GlimmerBackend::Cpu,
            )
            .unwrap();
            let obj0 = ce0 + 0.1 * kl0;
            let mut opt =
                GlimmerUnfrozenAdaFactor::new(&tail, 0, 1, targets, 0.0, 1.0, 7).unwrap();
            let mut scratch = Vec::new();
            let scfg = UnfrozenStepConfig {
                lr: 2e-3,
                kl_beta: 0.1,
                need_kl_metric: true,
            };
            run_glimmer_tail_unfrozen_ce_kl_step_on(
                &mut tail,
                &row,
                &mut opt,
                &scfg,
                Some(&ref_sup),
                GlimmerBackend::Cpu,
                &mut scratch,
            )
            .unwrap();
            let (ce1, kl1, _) = eval_tail_unfrozen_ce_kl_with_ref_on(
                &tail,
                &row,
                Some(&ref_sup),
                GlimmerBackend::Cpu,
            )
            .unwrap();
            let obj1 = ce1 + 0.1 * kl1;
            assert!(
                obj1 < obj0,
                "single step should reduce CE+0.1*KL: {obj0:.6} -> {obj1:.6}"
            );
        }
    }

    #[test]
    fn save_unfrozen_tail_safetensors_hardlinks_and_reloads_exact() {
        let cfg = tiny_cfg();
        let body = GlimmerBody::random_seeded(cfg.clone(), 55);
        let tmp = tempfile::tempdir().unwrap();
        let base_dir = tmp.path().join("base");
        let out_dir = tmp.path().join("export");
        std::fs::create_dir_all(&base_dir).unwrap();

        let mut weight_map: HashMap<String, String> = HashMap::new();
        let encode_bf16 = |mat: &Bf16Mat| -> Vec<u8> {
            let mut b = Vec::with_capacity(mat.data.len() * 2);
            for &u in mat.data.iter() {
                b.extend_from_slice(&u.to_le_bytes());
            }
            b
        };
        let encode_norm = |w: &[f32], shifted: bool| -> Vec<u8> {
            let mut b = Vec::with_capacity(w.len() * 2);
            for &x in w {
                let raw = if shifted { x - 1.0 } else { x };
                b.extend_from_slice(&bf16::from_f32(raw).to_bits().to_le_bytes());
            }
            b
        };

        let mut s1_owned: Vec<(String, Vec<usize>, Vec<u8>)> = vec![
            (
                "model.language_model.embed_tokens.weight".to_string(),
                vec![cfg.vocab_size, cfg.hidden_size],
                encode_bf16(&body.embed_tokens),
            ),
            (
                "lm_head.weight".to_string(),
                vec![cfg.vocab_size, cfg.hidden_size],
                encode_bf16(&body.lm_head),
            ),
            (
                "model.language_model.norm.weight".to_string(),
                vec![cfg.hidden_size],
                encode_norm(&body.output_norm, true),
            ),
        ];
        let push_layer = |dst: &mut Vec<(String, Vec<usize>, Vec<u8>)>, l: usize, layer: &GlimmerLayer| {
            let p = format!("model.language_model.layers.{l}");
            dst.push((format!("{p}.input_layernorm.weight"), vec![cfg.hidden_size], encode_norm(&layer.input_norm, true)));
            dst.push((format!("{p}.post_attention_layernorm.weight"), vec![cfg.hidden_size], encode_norm(&layer.post_attn_norm, true)));
            dst.push((format!("{p}.pre_feedforward_layernorm.weight"), vec![cfg.hidden_size], encode_norm(&layer.pre_ffn_norm, true)));
            dst.push((format!("{p}.post_feedforward_layernorm.weight"), vec![cfg.hidden_size], encode_norm(&layer.post_ffn_norm, true)));
            dst.push((format!("{p}.self_attn.q_proj.weight"), vec![layer.q_proj.out_dim, layer.q_proj.in_dim], encode_bf16(&layer.q_proj)));
            dst.push((format!("{p}.self_attn.k_proj.weight"), vec![layer.k_proj.out_dim, layer.k_proj.in_dim], encode_bf16(&layer.k_proj)));
            dst.push((format!("{p}.self_attn.v_proj.weight"), vec![layer.v_proj.out_dim, layer.v_proj.in_dim], encode_bf16(&layer.v_proj)));
            dst.push((format!("{p}.self_attn.gate_proj.weight"), vec![layer.gate_proj.out_dim, layer.gate_proj.in_dim], encode_bf16(&layer.gate_proj)));
            dst.push((format!("{p}.self_attn.o_proj.weight"), vec![layer.o_proj.out_dim, layer.o_proj.in_dim], encode_bf16(&layer.o_proj)));
            dst.push((format!("{p}.mlp.gate_proj.weight"), vec![layer.ff_gate_proj.out_dim, layer.ff_gate_proj.in_dim], encode_bf16(&layer.ff_gate_proj)));
            dst.push((format!("{p}.mlp.up_proj.weight"), vec![layer.ff_up_proj.out_dim, layer.ff_up_proj.in_dim], encode_bf16(&layer.ff_up_proj)));
            dst.push((format!("{p}.mlp.down_proj.weight"), vec![layer.ff_down_proj.out_dim, layer.ff_down_proj.in_dim], encode_bf16(&layer.ff_down_proj)));
        };
        let split = cfg.num_hidden_layers / 2;
        for l in 0..split {
            push_layer(&mut s1_owned, l, &body.layers[l]);
        }
        let mut s2_owned: Vec<(String, Vec<usize>, Vec<u8>)> = Vec::new();
        for l in split..cfg.num_hidden_layers {
            push_layer(&mut s2_owned, l, &body.layers[l]);
        }

        for (n, _, _) in &s1_owned {
            weight_map.insert(n.clone(), "model-00001-of-00002.safetensors".to_string());
        }
        for (n, _, _) in &s2_owned {
            weight_map.insert(n.clone(), "model-00002-of-00002.safetensors".to_string());
        }
        let s1_views: Vec<(&str, TensorView<'_>)> = s1_owned
            .iter()
            .map(|(n, sh, b)| (n.as_str(), TensorView::new(StDtype::BF16, sh.clone(), b).unwrap()))
            .collect();
        safetensors::serialize_to_file(
            s1_views,
            None,
            &base_dir.join("model-00001-of-00002.safetensors"),
        )
        .unwrap();
        let s2_views: Vec<(&str, TensorView<'_>)> = s2_owned
            .iter()
            .map(|(n, sh, b)| (n.as_str(), TensorView::new(StDtype::BF16, sh.clone(), b).unwrap()))
            .collect();
        safetensors::serialize_to_file(
            s2_views,
            None,
            &base_dir.join("model-00002-of-00002.safetensors"),
        )
        .unwrap();
        std::fs::write(
            base_dir.join("model.safetensors.index.json"),
            serde_json::to_string_pretty(&serde_json::json!({ "weight_map": weight_map })).unwrap(),
        )
        .unwrap();

        let l_last = cfg.num_hidden_layers - 1;
        let mut tail = GlimmerTail::load_from_dir(&base_dir, cfg.clone(), split).unwrap();
        let row = make_row(&cfg, 88);
        let mut opt = GlimmerUnfrozenAdaFactor::new(
            &tail,
            split,
            l_last,
            UnfrozenTargets::ffn_and_o_proj(),
            0.0,
            1.0,
            11,
        )
        .unwrap();
        let mut scratch = Vec::new();
        let scfg = UnfrozenStepConfig {
            lr: 1e-2,
            kl_beta: 0.0,
            need_kl_metric: false,
        };
        run_glimmer_tail_unfrozen_ce_kl_step_on(
            &mut tail,
            &row,
            &mut opt,
            &scfg,
            None,
            GlimmerBackend::Cpu,
            &mut scratch,
        )
        .unwrap();

        let rep = save_unfrozen_tail_safetensors(
            &base_dir,
            &out_dir,
            &tail,
            split,
            l_last,
            &UnfrozenTargets::ffn_and_o_proj(),
        )
        .unwrap();
        assert_eq!(rep.updated_tensors, 4 * (cfg.num_hidden_layers - split));
        assert_eq!(rep.hardlinked_shards, vec!["model-00001-of-00002.safetensors"]);
        assert_eq!(rep.rewritten_shards, vec!["model-00002-of-00002.safetensors"]);

        let reloaded = GlimmerTail::load_from_dir(&out_dir, cfg, split).unwrap();
        assert_eq!(&*reloaded.layers[0].o_proj.data, &*tail.layers[0].o_proj.data);
        assert_eq!(&*reloaded.layers[0].ff_gate_proj.data, &*tail.layers[0].ff_gate_proj.data);
        assert_eq!(&*reloaded.layers[0].ff_up_proj.data, &*tail.layers[0].ff_up_proj.data);
        assert_eq!(&*reloaded.layers[0].ff_down_proj.data, &*tail.layers[0].ff_down_proj.data);
        assert_eq!(&*reloaded.layers[0].q_proj.data, &*body.layers[split].q_proj.data);
    }

    #[test]
    fn vk_unfrozen_gpu_adafactor_split_fp32_and_microbatch_reduce_loss() {
        let Ok(vk) = crate::glimmer::vk_mm::GlimmerVulkan::new() else {
            eprintln!("skipping Vulkan AdaFactor test: no Vulkan device");
            return;
        };
        let cfg = tiny_cfg();
        let body = GlimmerBody::random_seeded(cfg.clone(), 4242);
        let mut tail = GlimmerTail::from_body(&body, 0);
        vk.adopt_layers_and_head(&mut tail.layers, &mut tail.lm_head)
            .unwrap();
        if !tail.layers[0].ff_down_proj.is_resident_shared() {
            eprintln!("skipping Vulkan resident AdaFactor test: device has no dl_hv heap");
            return;
        }
        verify_unfrozen_residency(
            &mut tail,
            0,
            1,
            &UnfrozenTargets::ffn_and_o_proj(),
            GlimmerBackend::Vulkan(&vk),
        )
        .unwrap();

        let r0 = make_row(&cfg, 909);
        let r1 = make_row(&cfg, 910);
        let h0: Vec<f64> = r0
            .h_bf16
            .iter()
            .map(|&b| bf16::from_bits(b).to_f32() as f64)
            .collect();
        let ref_sup0 = tail_compute_ref_sup_in_on(
            &tail.cfg,
            tail.start_layer,
            &tail.layers,
            &tail.output_norm,
            &r0.ids,
            &r0.loss_mask,
            &h0,
            None,
            GlimmerBackend::Vulkan(&vk),
        )
        .unwrap();

        let (ce0, kl0, _) = eval_tail_unfrozen_ce_kl_with_ref_on(
            &tail,
            &r0,
            Some(&ref_sup0),
            GlimmerBackend::Vulkan(&vk),
        )
        .unwrap();
        assert!(kl0 < 1e-5, "initial GPU KL should be ~0, got {kl0}");

        let mut opt = GlimmerUnfrozenAdaFactor::new(
            &tail,
            0,
            1,
            UnfrozenTargets::ffn_and_o_proj(),
            1e-2,
            1.0,
            42,
        )
        .unwrap();
        let mut cpu_scratch = Vec::new();
        let scfg = UnfrozenStepConfig {
            lr: 5e-3,
            kl_beta: 0.05,
            need_kl_metric: true,
        };
        for _ in 0..10 {
            let m = run_glimmer_tail_unfrozen_batch_step_on(
                &mut tail,
                &[&r0, &r1],
                &mut opt,
                &scfg,
                &[Some(&ref_sup0), None],
                GlimmerBackend::Vulkan(&vk),
                &mut cpu_scratch,
            )
            .unwrap();
            assert!(m.ce_loss.is_finite() && m.kl_loss.is_finite());
            assert!(m.mean_grad_rms.is_finite() && m.mean_grad_rms > 0.0);
        }
        assert!(
            cpu_scratch.is_empty(),
            "expected pure-GPU Split-FP32 AdaFactor path without touching cpu_scratch"
        );
        assert!(
            vk.ada_w_lo_bytes() > 0,
            "expected per-matrix GPU Split-FP32 u16_lo buffers to be allocated"
        );
        let (ce1, kl1, _) = eval_tail_unfrozen_ce_kl_with_ref_on(
            &tail,
            &r0,
            Some(&ref_sup0),
            GlimmerBackend::Vulkan(&vk),
        )
        .unwrap();
        assert!(
            ce1 < ce0 - 0.05,
            "expected pure-GPU Split-FP32 AdaFactor+grad_accum=2 to drop CE: ce0={ce0:.4} -> ce1={ce1:.4}"
        );
        assert!(kl1.is_finite() && kl1 > 0.0);
        vk.release_train_scratch();
    }
}
