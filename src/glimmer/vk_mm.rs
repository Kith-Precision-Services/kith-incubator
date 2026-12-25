// SPDX-License-Identifier: Apache-2.0
//! Clean-room Vulkan 1.2+ BF16 matmul accelerator for Muse Glimmer 1.5.
//!
//! Runs on Linux (`RADV`, NVIDIA, Intel), macOS (MoltenVK), and Windows without requiring
//! `VK_KHR_16bit_storage`, `VK_KHR_shader_bfloat16`, or cooperative-matrix extensions: weights
//! are read as packed `u32` words and widened exactly to `f32` via `uintBitsToFloat`.
//!
//! Features:
//! - Specialized skinny kernels (`t <= 8` and `t <= 16`) built for bandwidth-bound block-diffusion
//!   decoding/training (`SoloSpec`), plus `64x64` tiled kernels for `t > 16` (`cache`/`sft`).
//! - Resident `DEVICE_LOCAL | HOST_VISIBLE` slab adoption (`adopt_draft_body` / `adopt_layers_and_head`,
//!   1 slab per layer + 1 for `lm_head`, zero CPU RAM duplication, `VM_ALWAYS_VALID` on amdgpu).
//! - Bounded LRU owned-buffer weight cache fallback (configure with `INCUBATOR_GLIMMER_VK_CACHE_MB`),
//!   sizing per-weight allocations individually to respect `maxMemoryAllocationSize`.
//! - Optional `VK_EXT_external_memory_host` import (opt-in via `INCUBATOR_GLIMMER_VK_HOST_IMPORT=1`).
//! - Persistent command buffer, fence, descriptor pool/set, and grow-only host-cached scratch buffers.

use std::cell::RefCell;
use std::collections::HashMap;
use std::ffi::c_void;
use std::sync::{Arc, Weak};
use std::time::Instant;

use anyhow::{bail, Result};
use ash::vk;

use crate::glimmer::body::{par_for, parallel_workers, Bf16Backing, Bf16Mat, Bf16Storage, GlimmerLayer};
use crate::glimmer::solospec::GlimmerDraftBody;
use crate::loss::solospec::{
    compute_solospec_tv_weights, normalize_sparse_verifier_row, SoloSpecCeMode, SoloSpecLossConfig,
};
use crate::vk::device::Gpu;
use crate::vk::spv;

const DEFAULT_CACHE_MIN_BYTES: usize = 256 * 1024 * 1024;
const DEFAULT_CACHE_MAX_BYTES: usize = 24 * 1024 * 1024 * 1024;
const DEFAULT_CACHE_FALLBACK_BYTES: usize = 16 * 1024 * 1024 * 1024;

#[repr(C)]
#[derive(Clone, Copy)]
struct MatmulParams {
    t: u32,
    out_dim: u32,
    in_dim: u32,
    w_elem_offset: u32,
    split_k: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct ReduceParams {
    n_elems: u32,
    split_k: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct HeadSoftcapParams {
    t: u32,
    vocab: u32,
    output_multiplier: f32,
    cap: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct HeadStatsParams {
    sum_n_act: u32,
    vocab: u32,
    ce_mode: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct HeadGradParams {
    sum_n_act: u32,
    vocab: u32,
    ce_mode: u32,
    output_multiplier: f32,
    cap: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct HeadTopkParams {
    n_rows: u32,
    vocab: u32,
    top_k: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct HeadStatsPartialParams {
    sum_n_act: u32,
    vocab: u32,
    split_v: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct HeadStatsReduceParams {
    sum_n_act: u32,
    vocab: u32,
    ce_mode: u32,
    split_v: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct HeadGradDenseParams {
    sum_n_act: u32,
    vocab: u32,
    split_v: u32,
    output_multiplier: f32,
    cap: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct AttnParams {
    n_heads: u32,
    n_kv: u32,
    head_dim: u32,
    mask_mode: u32,
    window: u32,
    attn_scale: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct F32MmParams {
    m: u32,
    n: u32,
    k: u32,
    flags: u32,
    a_off: u32,
    b_off: u32,
    c_off: u32,
    alpha: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct AdamwParams {
    n: u32,
    eff_scale: f32,
    lr: f32,
    b1: f32,
    b2: f32,
    inv_bc1: f32,
    inv_bc2: f32,
    eps: f32,
    wd_factor: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct SumSqParams {
    n: u32,
    out_offset: u32,
    stride_groups: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct AdaRowStatsParams {
    m: u32,
    n: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct AdaColStatsParams {
    m: u32,
    n: u32,
    split_m: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct AdaFactorsParams {
    m: u32,
    n: u32,
    split_m: u32,
    v_row_off: u32,
    v_col_off: u32,
    beta2: f32,
    eps1: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct AdaClipParams {
    m: u32,
    n: u32,
    lr: f32,
    clip_threshold: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct AdaStepBf16Params {
    m: u32,
    n_pairs: u32,
    w_u32_off: u32,
    wd_keep: f32,
    seed_lo: u32,
    seed_hi: u32,
    use_master_lo: u32,
}

#[inline]
fn use_f32_mm_skinny(params: &F32MmParams) -> bool {
    params.m <= 32 && params.n <= 1024 && params.k >= 512 && (params.flags & !7) == 0
}

const F32_MM_TRANS_A: u32 = 1;
const F32_MM_TRANS_B: u32 = 2;
const F32_MM_ACC_OUT: u32 = 4;
const ADA_SPLIT_M: u32 = 8;
const HEAD_SPLIT_V: usize = 16;
const MAX_F32_MM_SETS: usize = 32;
const MAX_ADAMW_SETS: usize = 128;
const SUM_SQ_GROUPS_PER_PARAM: usize = 64;
const MAX_HEAD_TOPK: usize = 32;
const HEAD_TOPK_SENTINEL: u32 = u32::MAX;
const STAGING_CHUNK_BYTES: usize = 64 * 1024 * 1024;

/// Borrowed optional reference hidden states for `GlimmerVulkan::head_ce_kl_chunk`.
pub enum VkHeadRef<'a> {
    F32(&'a [f32]),
    F64(&'a [f64]),
}

#[repr(C)]
#[derive(Clone, Copy)]
struct HeadCeKlParams {
    c_len: u32,
    vocab: u32,
    has_ref: u32,
    want_grad: u32,
    output_multiplier: f32,
    cap: f32,
    kl_beta: f32,
    eff_scale: f32,
}

/// Borrowed per-prompt attention inputs for `GlimmerVulkan::attn_fwd` / `attn_bwd`.
pub struct VkAttnItem<'a> {
    pub prefix_len: usize,
    pub block_len: usize,
    pub k_all: &'a [f64],
    pub v_all: &'a [f64],
}

/// Optional GPU-resident LoRA site descriptor for fused `proj_and_lora_{fwd,bwd}_multi`.
pub struct VkLoraSite<'a> {
    pub a: &'a [f32],
    pub b: &'a [f32],
    pub rank: usize,
    pub scale: f32,
}

struct VkPipeSpec {
    set_layout: vk::DescriptorSetLayout,
    pipe_layout: vk::PipelineLayout,
    module: vk::ShaderModule,
    pipe: vk::Pipeline,
}

impl VkPipeSpec {
    fn create(
        d: &ash::Device,
        spv_bytes: &[u8],
        n_bindings: usize,
        push_bytes: usize,
        label: &str,
    ) -> Result<Self> {
        let (set_layout, pipe_layout) =
            create_storage_set_and_pipe_layout(d, n_bindings, push_bytes, label)?;
        let module = match create_shader_module(d, spv_bytes, label) {
            Ok(m) => m,
            Err(e) => {
                unsafe {
                    d.destroy_pipeline_layout(pipe_layout, None);
                    d.destroy_descriptor_set_layout(set_layout, None);
                }
                return Err(e);
            }
        };
        let pipe = match create_compute_pipeline(d, pipe_layout, module, None, label) {
            Ok(p) => p,
            Err(e) => {
                unsafe {
                    d.destroy_shader_module(module, None);
                    d.destroy_pipeline_layout(pipe_layout, None);
                    d.destroy_descriptor_set_layout(set_layout, None);
                }
                return Err(e);
            }
        };
        Ok(Self {
            set_layout,
            pipe_layout,
            module,
            pipe,
        })
    }

    fn destroy(&self, d: &ash::Device) {
        unsafe {
            d.destroy_pipeline(self.pipe, None);
            d.destroy_shader_module(self.module, None);
            d.destroy_pipeline_layout(self.pipe_layout, None);
            d.destroy_descriptor_set_layout(self.set_layout, None);
        }
    }
}

struct VkExtra {
    desc_pool: vk::DescriptorPool,
    head_st_part: VkPipeSpec,
    head_st_red: VkPipeSpec,
    head_gr_dense: VkPipeSpec,
    head_gr_sparse: VkPipeSpec,
    head_ce_kl: VkPipeSpec,
    attn_fwd: VkPipeSpec,
    attn_dq: VkPipeSpec,
    attn_dkv: VkPipeSpec,
    f32_mm: VkPipeSpec,
    mod_f32_mm_skinny: vk::ShaderModule,
    pipe_f32_mm_skinny: vk::Pipeline,
    adamw: VkPipeSpec,
    sum_sq: VkPipeSpec,
    ada_row_stats: VkPipeSpec,
    ada_col_stats: VkPipeSpec,
    ada_factors: VkPipeSpec,
    ada_urms: VkPipeSpec,
    ada_clip: VkPipeSpec,
    ada_step_bf16: VkPipeSpec,
    ds_head_st_part: vk::DescriptorSet,
    ds_head_st_red: vk::DescriptorSet,
    ds_head_gr_dense: vk::DescriptorSet,
    ds_head_gr_sparse: vk::DescriptorSet,
    ds_head_ce_kl: vk::DescriptorSet,
    ds_attn_fwd: vk::DescriptorSet,
    ds_attn_dq: vk::DescriptorSet,
    ds_attn_dkv: vk::DescriptorSet,
    ds_ada_row_stats: vk::DescriptorSet,
    ds_ada_col_stats: vk::DescriptorSet,
    ds_ada_factors: vk::DescriptorSet,
    ds_ada_urms: vk::DescriptorSet,
    ds_ada_clip: vk::DescriptorSet,
    ds_ada_step_bf16: vk::DescriptorSet,
    ds_f32_mm: Vec<vk::DescriptorSet>,
    ds_adamw: Vec<vk::DescriptorSet>,
    ds_sum_sq: Vec<vk::DescriptorSet>,
}

impl VkExtra {
    fn create(d: &ash::Device) -> Result<Self> {
        let head_st_part = VkPipeSpec::create(
            d, spv::GLIMMER_HEAD_STATS_PARTIAL, 4,
            std::mem::size_of::<HeadStatsPartialParams>(), "head_st_part",
        )?;
        let head_st_red = VkPipeSpec::create(
            d, spv::GLIMMER_HEAD_STATS_REDUCE, 7,
            std::mem::size_of::<HeadStatsReduceParams>(), "head_st_red",
        ).inspect_err(|_| head_st_part.destroy(d))?;
        let head_gr_dense = VkPipeSpec::create(
            d, spv::GLIMMER_HEAD_GRAD_DENSE, 5,
            std::mem::size_of::<HeadGradDenseParams>(), "head_gr_dense",
        ).inspect_err(|_| {
            head_st_red.destroy(d); head_st_part.destroy(d);
        })?;
        let head_gr_sparse = VkPipeSpec::create(
            d, spv::GLIMMER_HEAD_GRAD_SPARSE, 7,
            std::mem::size_of::<HeadGradParams>(), "head_gr_sparse",
        ).inspect_err(|_| {
            head_gr_dense.destroy(d); head_st_red.destroy(d); head_st_part.destroy(d);
        })?;
        let head_ce_kl = VkPipeSpec::create(
            d, spv::GLIMMER_HEAD_CE_KL, 4,
            std::mem::size_of::<HeadCeKlParams>(), "head_ce_kl",
        ).inspect_err(|_| {
            head_gr_sparse.destroy(d); head_gr_dense.destroy(d); head_st_red.destroy(d); head_st_part.destroy(d);
        })?;
        let attn_fwd = VkPipeSpec::create(
            d, spv::GLIMMER_ATTN_FWD, 6,
            std::mem::size_of::<AttnParams>(), "attn_fwd",
        )?;
        let attn_dq = VkPipeSpec::create(
            d, spv::GLIMMER_ATTN_BWD_DQ, 9,
            std::mem::size_of::<AttnParams>(), "attn_dq",
        )?;
        let attn_dkv = VkPipeSpec::create(
            d, spv::GLIMMER_ATTN_BWD_DKV, 9,
            std::mem::size_of::<AttnParams>(), "attn_dkv",
        )?;
        let f32_mm = VkPipeSpec::create(
            d, spv::GLIMMER_F32_MM, 3,
            std::mem::size_of::<F32MmParams>(), "f32_mm",
        )?;
        let mod_f32_mm_skinny = create_shader_module(d, spv::GLIMMER_F32_MM_SKINNY, "f32_mm_skinny")?;
        let pipe_f32_mm_skinny = match create_compute_pipeline(d, f32_mm.pipe_layout, mod_f32_mm_skinny, None, "f32_mm_skinny") {
            Ok(p) => p,
            Err(e) => {
                unsafe { d.destroy_shader_module(mod_f32_mm_skinny, None) };
                return Err(e);
            }
        };
        let adamw = VkPipeSpec::create(
            d, spv::GLIMMER_ADAMW, 4,
            std::mem::size_of::<AdamwParams>(), "adamw",
        )?;
        let sum_sq = VkPipeSpec::create(
            d, spv::GLIMMER_SUM_SQ, 2,
            std::mem::size_of::<SumSqParams>(), "sum_sq",
        )?;
        let ada_row_stats = VkPipeSpec::create(
            d, spv::GLIMMER_ADAFACTOR_ROW_STATS, 2,
            std::mem::size_of::<AdaRowStatsParams>(), "ada_row_stats",
        )?;
        let ada_col_stats = VkPipeSpec::create(
            d, spv::GLIMMER_ADAFACTOR_COL_STATS, 2,
            std::mem::size_of::<AdaColStatsParams>(), "ada_col_stats",
        )?;
        let ada_factors = VkPipeSpec::create(
            d, spv::GLIMMER_ADAFACTOR_FACTORS, 6,
            std::mem::size_of::<AdaFactorsParams>(), "ada_factors",
        )?;
        let ada_urms = VkPipeSpec::create(
            d, spv::GLIMMER_ADAFACTOR_URMS, 4,
            std::mem::size_of::<AdaRowStatsParams>(), "ada_urms",
        )?;
        let ada_clip = VkPipeSpec::create(
            d, spv::GLIMMER_ADAFACTOR_CLIP, 2,
            std::mem::size_of::<AdaClipParams>(), "ada_clip",
        )?;
        let ada_step_bf16 = VkPipeSpec::create(
            d, spv::GLIMMER_ADAFACTOR_STEP_BF16, 6,
            std::mem::size_of::<AdaStepBf16Params>(), "ada_step_bf16",
        )?;

        let total_sets = 14 + MAX_F32_MM_SETS + MAX_ADAMW_SETS + MAX_ADAMW_SETS;
        let total_descs = (4 + 7 + 5 + 7 + 4 + 6 + 9 + 9 + 2 + 2 + 6 + 4 + 2 + 6)
            + MAX_F32_MM_SETS * 3
            + MAX_ADAMW_SETS * 4
            + MAX_ADAMW_SETS * 2;
        let sizes = [vk::DescriptorPoolSize {
            ty: vk::DescriptorType::STORAGE_BUFFER,
            descriptor_count: total_descs as u32,
        }];
        let desc_pool = unsafe {
            d.create_descriptor_pool(
                &vk::DescriptorPoolCreateInfo::default()
                    .max_sets(total_sets as u32)
                    .pool_sizes(&sizes),
                None,
            )
        }
        .map_err(|e| anyhow::anyhow!("create_descriptor_pool(extra): {e:?}"))?;

        let mut layouts = Vec::with_capacity(total_sets);
        layouts.extend_from_slice(&[
            head_st_part.set_layout,
            head_st_red.set_layout,
            head_gr_dense.set_layout,
            head_gr_sparse.set_layout,
            head_ce_kl.set_layout,
            attn_fwd.set_layout,
            attn_dq.set_layout,
            attn_dkv.set_layout,
            ada_row_stats.set_layout,
            ada_col_stats.set_layout,
            ada_factors.set_layout,
            ada_urms.set_layout,
            ada_clip.set_layout,
            ada_step_bf16.set_layout,
        ]);
        for _ in 0..MAX_F32_MM_SETS {
            layouts.push(f32_mm.set_layout);
        }
        for _ in 0..MAX_ADAMW_SETS {
            layouts.push(adamw.set_layout);
        }
        for _ in 0..MAX_ADAMW_SETS {
            layouts.push(sum_sq.set_layout);
        }
        let sets = unsafe {
            d.allocate_descriptor_sets(
                &vk::DescriptorSetAllocateInfo::default()
                    .descriptor_pool(desc_pool)
                    .set_layouts(&layouts),
            )
        }
        .map_err(|e| {
            unsafe { d.destroy_descriptor_pool(desc_pool, None) };
            anyhow::anyhow!("allocate_descriptor_sets(extra): {e:?}")
        })?;
        let mut idx = 14usize;
        let ds_f32_mm = sets[idx..idx + MAX_F32_MM_SETS].to_vec();
        idx += MAX_F32_MM_SETS;
        let ds_adamw = sets[idx..idx + MAX_ADAMW_SETS].to_vec();
        idx += MAX_ADAMW_SETS;
        let ds_sum_sq = sets[idx..idx + MAX_ADAMW_SETS].to_vec();

        Ok(Self {
            desc_pool,
            head_st_part,
            head_st_red,
            head_gr_dense,
            head_gr_sparse,
            head_ce_kl,
            attn_fwd,
            attn_dq,
            attn_dkv,
            f32_mm,
            mod_f32_mm_skinny,
            pipe_f32_mm_skinny,
            adamw,
            sum_sq,
            ada_row_stats,
            ada_col_stats,
            ada_factors,
            ada_urms,
            ada_clip,
            ada_step_bf16,
            ds_head_st_part: sets[0],
            ds_head_st_red: sets[1],
            ds_head_gr_dense: sets[2],
            ds_head_gr_sparse: sets[3],
            ds_head_ce_kl: sets[4],
            ds_attn_fwd: sets[5],
            ds_attn_dq: sets[6],
            ds_attn_dkv: sets[7],
            ds_ada_row_stats: sets[8],
            ds_ada_col_stats: sets[9],
            ds_ada_factors: sets[10],
            ds_ada_urms: sets[11],
            ds_ada_clip: sets[12],
            ds_ada_step_bf16: sets[13],
            ds_f32_mm,
            ds_adamw,
            ds_sum_sq,
        })
    }

    fn destroy(&self, d: &ash::Device) {
        unsafe {
            d.destroy_descriptor_pool(self.desc_pool, None);
            d.destroy_pipeline(self.pipe_f32_mm_skinny, None);
            d.destroy_shader_module(self.mod_f32_mm_skinny, None);
        }
        for s in [
            &self.head_st_part,
            &self.head_st_red,
            &self.head_gr_dense,
            &self.head_gr_sparse,
            &self.head_ce_kl,
            &self.attn_fwd,
            &self.attn_dq,
            &self.attn_dkv,
            &self.f32_mm,
            &self.adamw,
            &self.sum_sq,
            &self.ada_row_stats,
            &self.ada_col_stats,
            &self.ada_factors,
            &self.ada_urms,
            &self.ada_clip,
            &self.ada_step_bf16,
        ] {
            s.destroy(d);
        }
    }
}

#[derive(Default)]
struct AttnScratch {
    q: Option<OwnedVkBuf>,
    k: Option<OwnedVkBuf>,
    v: Option<OwnedVkBuf>,
    out: Option<OwnedVkBuf>,
    dout: Option<OwnedVkBuf>,
    lse: Option<OwnedVkBuf>,
    di: Option<OwnedVkBuf>,
    meta: Option<OwnedVkBuf>,
    dq: Option<OwnedVkBuf>,
    dk: Option<OwnedVkBuf>,
    dv: Option<OwnedVkBuf>,
}

impl AttnScratch {
    fn destroy(mut self, device: &ash::Device) {
        for slot in [
            &mut self.q, &mut self.k, &mut self.v, &mut self.out, &mut self.dout,
            &mut self.lse, &mut self.di, &mut self.meta, &mut self.dq, &mut self.dk, &mut self.dv,
        ] {
            if let Some(b) = slot.take() {
                b.destroy(device);
            }
        }
    }
}

struct VkTrainParam {
    w: OwnedVkBuf,
    g: OwnedVkBuf,
    m: OwnedVkBuf,
    v: OwnedVkBuf,
    len: usize,
}

impl VkTrainParam {
    fn destroy(self, device: &ash::Device) {
        self.w.destroy(device);
        self.g.destroy(device);
        self.m.destroy(device);
        self.v.destroy(device);
    }
}

#[derive(Default)]
struct TrainScratch {
    params: HashMap<(usize, usize), VkTrainParam>,
    param_order: Vec<(usize, usize)>,
    lora_z: [Option<OwnedVkBuf>; 4],
    lora_dz: [Option<OwnedVkBuf>; 4],
    extra_x: Option<OwnedVkBuf>,
    tf_a: Option<OwnedVkBuf>,
    tf_b: Option<OwnedVkBuf>,
    tf_c: Option<OwnedVkBuf>,
    sum_sq_out: Option<OwnedVkBuf>,
    ada_v: Option<OwnedVkBuf>,
    ada_v_id: u64,
    ada_v_elems: usize,
    ada_w_lo: HashMap<u64, OwnedVkBuf>,
    ada_w_lo_paged: Option<OwnedVkBuf>,
    ada_h_acc: Option<OwnedVkBuf>,
    ada_dw: Option<OwnedVkBuf>,
    ada_row_g2: Option<OwnedVkBuf>,
    ada_col_part: Option<OwnedVkBuf>,
    ada_rfac: Option<OwnedVkBuf>,
    ada_cfac: Option<OwnedVkBuf>,
    ada_urms_part: Option<OwnedVkBuf>,
    ada_stats: Option<OwnedVkBuf>,
}

impl TrainScratch {
    fn clear_params(&mut self, device: &ash::Device) {
        for (_, p) in self.params.drain() {
            p.destroy(device);
        }
        self.param_order.clear();
    }

    fn destroy(mut self, device: &ash::Device) {
        self.clear_params(device);
        for (_, b) in self.ada_w_lo.drain() {
            b.destroy(device);
        }
        for slot in self.lora_z.iter_mut().chain(self.lora_dz.iter_mut()) {
            if let Some(b) = slot.take() {
                b.destroy(device);
            }
        }
        for slot in [
            &mut self.extra_x,
            &mut self.tf_a,
            &mut self.tf_b,
            &mut self.tf_c,
            &mut self.sum_sq_out,
            &mut self.ada_v,
            &mut self.ada_w_lo_paged,
            &mut self.ada_h_acc,
            &mut self.ada_dw,
            &mut self.ada_row_g2,
            &mut self.ada_col_part,
            &mut self.ada_rfac,
            &mut self.ada_cfac,
            &mut self.ada_urms_part,
            &mut self.ada_stats,
        ] {
            if let Some(b) = slot.take() {
                b.destroy(device);
            }
        }
        self.ada_v_id = 0;
        self.ada_v_elems = 0;
    }
}

/// Per-step Vulkan sub-phase counters for profiling `fwd`/`bwd`/`carry` bottlenecks.
#[derive(Clone, Copy, Debug, Default)]
pub struct VkStepCounters {
    pub dispatches: u64,
    pub weight_uploads: u64,
    pub mm_fwd_ms: f64,
    pub mm_bwd_ms: f64,
    pub head_fwd_ms: f64,
    pub head_bwd_ms: f64,
    pub carry_gpu_ms: f64,
    pub cvt_ms: f64,
    pub last_t: usize,
    pub cm_active: bool,
}

/// Handle to softcapped `[total_t, vocab]` logits kept resident on GPU in `GlimmerVulkan`.
#[derive(Clone, Debug)]
pub struct GlimmerVkHeadLogits {
    pub total_t: usize,
    pub vocab: usize,
    pub gen: u64,
    pub output_multiplier: f64,
    pub cap: f64,
    pub draft_tokens: Vec<u32>,
}

/// Per-item scalar loss summary returned by `GlimmerVulkan::head_solospec_loss_and_dx`.
#[derive(Clone, Copy, Debug)]
pub struct VkHeadLossSummary {
    pub loss: f64,
    pub tv_component: f64,
    pub ce_component: f64,
    pub expected_length: f64,
}

#[derive(Default)]
struct HeadScratch {
    logits: Option<OwnedVkBuf>,
    dlogits: Option<OwnedVkBuf>,
    argmax: Option<OwnedVkBuf>,
    part_max: Option<OwnedVkBuf>,
    part_sum: Option<OwnedVkBuf>,
    meta: Option<OwnedVkBuf>,
    sp_ids: Option<OwnedVkBuf>,
    sp_probs: Option<OwnedVkBuf>,
    stats: Option<OwnedVkBuf>,
    weights: Option<OwnedVkBuf>,
    topk_rows: Option<OwnedVkBuf>,
    topk_ids: Option<OwnedVkBuf>,
    topk_probs: Option<OwnedVkBuf>,
    gen: u64,
}

impl HeadScratch {
    fn destroy(mut self, device: &ash::Device) {
        for slot in [
            &mut self.logits,
            &mut self.dlogits,
            &mut self.argmax,
            &mut self.part_max,
            &mut self.part_sum,
            &mut self.meta,
            &mut self.sp_ids,
            &mut self.sp_probs,
            &mut self.stats,
            &mut self.weights,
            &mut self.topk_rows,
            &mut self.topk_ids,
            &mut self.topk_probs,
        ] {
            if let Some(b) = slot.take() {
                b.destroy(device);
            }
        }
    }
}

struct OwnedVkBuf {
    buf: vk::Buffer,
    mem: vk::DeviceMemory,
    ptr: *mut u8,
    bytes: usize,
    elem_offset: u32,
    is_host_import: bool,
    last_used: u64,
}

impl OwnedVkBuf {
    fn destroy(self, device: &ash::Device) {
        unsafe {
            if !self.ptr.is_null() {
                device.unmap_memory(self.mem);
            }
            device.destroy_buffer(self.buf, None);
            device.free_memory(self.mem, None);
        }
    }
}

/// Shared `DEVICE_LOCAL | HOST_VISIBLE | HOST_COHERENT` Vulkan slab holding one or more packed
/// BF16 weight matrices (`VM_ALWAYS_VALID` on amdgpu -> no per-submit userptr re-validation).
/// Holds `Arc<Gpu>` so `VkDevice` stays alive until the final weight slice drops.
struct VkSlab {
    gpu: Arc<Gpu>,
    buf: vk::Buffer,
    mem: vk::DeviceMemory,
    ptr: *mut u16,
    len_u16: usize,
    bytes: usize,
}

unsafe impl Send for VkSlab {}
unsafe impl Sync for VkSlab {}

impl Drop for VkSlab {
    fn drop(&mut self) {
        let d = &self.gpu.device;
        unsafe {
            if !self.ptr.is_null() {
                d.unmap_memory(self.mem);
            }
            d.destroy_buffer(self.buf, None);
            d.free_memory(self.mem, None);
        }
    }
}

#[derive(Clone)]
struct VkResidentSlice {
    slab: Arc<VkSlab>,
    elem_offset: usize,
    len: usize,
}

impl std::fmt::Debug for VkResidentSlice {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("VkResidentSlice")
            .field("elem_offset", &self.elem_offset)
            .field("len", &self.len)
            .finish()
    }
}

impl Bf16Backing for VkResidentSlice {
    #[inline]
    fn as_slice(&self) -> &[u16] {
        debug_assert!(self.elem_offset + self.len <= self.slab.len_u16);
        unsafe { std::slice::from_raw_parts(self.slab.ptr.add(self.elem_offset), self.len) }
    }

    #[inline]
    fn as_mut_ptr_opt(&self) -> Option<*mut u16> {
        if self.slab.ptr.is_null() {
            None
        } else {
            debug_assert!(self.elem_offset + self.len <= self.slab.len_u16);
            Some(unsafe { self.slab.ptr.add(self.elem_offset) })
        }
    }
}

struct ResidentRef {
    buf: vk::Buffer,
    elem_offset: u32,
    bytes: usize,
    slab: Weak<VkSlab>,
}

struct VkState {
    weights: HashMap<(usize, usize), OwnedVkBuf>,
    resident: HashMap<(usize, usize), ResidentRef>,
    device_slabs: Vec<Arc<VkSlab>>,
    owned_weight_bytes: usize,
    imported_count: usize,
    use_tick: u64,
    scratch_in: Option<OwnedVkBuf>,
    scratch_out: Option<OwnedVkBuf>,
    scratch_multi_in: [Option<OwnedVkBuf>; 3],
    scratch_multi_out: [Option<OwnedVkBuf>; 3],
    dev_in: Option<OwnedVkBuf>,
    dev_out: Option<OwnedVkBuf>,
    dev_multi_in: [Option<OwnedVkBuf>; 3],
    dev_multi_out: [Option<OwnedVkBuf>; 3],
    host_stage: Option<OwnedVkBuf>,
    scratch_partials: Option<OwnedVkBuf>,
    staging: Option<OwnedVkBuf>,
    head: HeadScratch,
    attn: AttnScratch,
    train: TrainScratch,
    last_bound: Option<(vk::Buffer, vk::Buffer, vk::Buffer)>,
    last_bound_reduce: Option<(vk::Buffer, vk::Buffer)>,
    counters: VkStepCounters,
}

/// Persistent Vulkan BF16 matmul handle for Muse Glimmer 1.5.
pub struct GlimmerVulkan {
    gpu: Arc<Gpu>,
    ext_host: Option<ash::ext::external_memory_host::Device>,
    host_import_enabled: bool,
    host_import_align: usize,
    cache_cap_bytes: RefCell<usize>,
    set_layout: vk::DescriptorSetLayout,
    pipe_layout: vk::PipelineLayout,
    set_layout_reduce: vk::DescriptorSetLayout,
    pipe_layout_reduce: vk::PipelineLayout,
    set_layout_head_softcap: vk::DescriptorSetLayout,
    pipe_layout_head_softcap: vk::PipelineLayout,
    set_layout_head_stats: vk::DescriptorSetLayout,
    pipe_layout_head_stats: vk::PipelineLayout,
    set_layout_head_grad: vk::DescriptorSetLayout,
    pipe_layout_head_grad: vk::PipelineLayout,
    set_layout_head_topk: vk::DescriptorSetLayout,
    pipe_layout_head_topk: vk::PipelineLayout,
    mod_mm_t_skinny: vk::ShaderModule,
    mod_mm_dx_skinny: vk::ShaderModule,
    mod_mm_dx_reduce: vk::ShaderModule,
    mod_mm_t_tile: vk::ShaderModule,
    mod_mm_t_cm: vk::ShaderModule,
    mod_mm_dx_cm: vk::ShaderModule,
    mod_mm_dx_tile: vk::ShaderModule,
    mod_head_softcap: vk::ShaderModule,
    mod_head_stats: vk::ShaderModule,
    mod_head_grad: vk::ShaderModule,
    mod_head_topk: vk::ShaderModule,
    pipe_mm_t_skinny_t8: vk::Pipeline,
    pipe_mm_t_skinny_t16: vk::Pipeline,
    pipe_mm_dx_skinny_t8: vk::Pipeline,
    pipe_mm_dx_skinny_t16: vk::Pipeline,
    pipe_mm_dx_reduce: vk::Pipeline,
    pipe_mm_t_cm_m32: vk::Pipeline,
    pipe_mm_t_cm_m64: vk::Pipeline,
    pipe_mm_t_tile_m32: vk::Pipeline,
    pipe_mm_t_tile: vk::Pipeline,
    pipe_mm_dx_cm_m32: vk::Pipeline,
    pipe_mm_dx_cm_m64: vk::Pipeline,
    pipe_mm_dx_tile_m32: vk::Pipeline,
    pipe_mm_dx_tile: vk::Pipeline,
    pipe_head_softcap: vk::Pipeline,
    pipe_head_stats: vk::Pipeline,
    pipe_head_grad: vk::Pipeline,
    pipe_head_topk: vk::Pipeline,
    desc_pool: vk::DescriptorPool,
    desc_set: vk::DescriptorSet,
    desc_set_reduce: vk::DescriptorSet,
    desc_set_head_softcap: vk::DescriptorSet,
    desc_set_head_topk: vk::DescriptorSet,
    desc_sets_multi: [vk::DescriptorSet; 4],
    desc_sets_reduce_multi: [vk::DescriptorSet; 4],
    extra: VkExtra,
    cmd_pool: vk::CommandPool,
    cmd_buf: vk::CommandBuffer,
    fence: vk::Fence,
    state: RefCell<VkState>,
}

const PAR_CVT_MIN_ELEMS: usize = 131_072;

fn copy_f64_to_f32(src: &[f64], dst_ptr: *mut f32) {
    let n = src.len();
    let workers = parallel_workers(n, n, PAR_CVT_MIN_ELEMS);
    if workers <= 1 {
        for (i, &v) in src.iter().enumerate() {
            unsafe { *dst_ptr.add(i) = v as f32 };
        }
        return;
    }
    let chunk = n.div_ceil(workers);
    let dst_addr = dst_ptr as usize;
    par_for(n.div_ceil(chunk), |wi| {
        let s0 = wi * chunk;
        let s1 = (s0 + chunk).min(n);
        let d_ch = unsafe { std::slice::from_raw_parts_mut((dst_addr as *mut f32).add(s0), s1 - s0) };
        for (d, &s) in d_ch.iter_mut().zip(&src[s0..s1]) {
            *d = s as f32;
        }
    });
}

fn copy_f32_to_f64_vec(src_ptr: *const f32, n: usize) -> Vec<f64> {
    let src = unsafe { std::slice::from_raw_parts(src_ptr, n) };
    let workers = parallel_workers(n, n, PAR_CVT_MIN_ELEMS);
    if workers <= 1 {
        return src.iter().map(|&v| v as f64).collect();
    }
    let mut out = Vec::<f64>::with_capacity(n);
    let dst_addr = out.spare_capacity_mut().as_mut_ptr() as usize;
    let chunk = n.div_ceil(workers);
    par_for(n.div_ceil(chunk), |wi| {
        let s0 = wi * chunk;
        let s1 = (s0 + chunk).min(n);
        let d_ch = unsafe { std::slice::from_raw_parts_mut((dst_addr as *mut f64).add(s0), s1 - s0) };
        for (d, &s) in d_ch.iter_mut().zip(&src[s0..s1]) {
            *d = s as f64;
        }
    });
    // Every element in `0..n` was written exactly once above.
    unsafe { out.set_len(n) };
    out
}

fn copy_f32_to_f64(src_ptr: *const f32, dst: &mut [f64]) {
    let n = dst.len();
    let src = unsafe { std::slice::from_raw_parts(src_ptr, n) };
    let workers = parallel_workers(n, n, PAR_CVT_MIN_ELEMS);
    if workers <= 1 {
        for (d, &s) in dst.iter_mut().zip(src) {
            *d = s as f64;
        }
        return;
    }
    let chunk = n.div_ceil(workers);
    let dst_addr = dst.as_mut_ptr() as usize;
    par_for(n.div_ceil(chunk), |wi| {
        let s0 = wi * chunk;
        let s1 = (s0 + chunk).min(n);
        let d_ch = unsafe { std::slice::from_raw_parts_mut((dst_addr as *mut f64).add(s0), s1 - s0) };
        for (d, &s) in d_ch.iter_mut().zip(&src[s0..s1]) {
            *d = s as f64;
        }
    });
}

fn env_flag_enabled(name: &str) -> bool {
    matches!(
        std::env::var(name).ok().as_deref(),
        Some("1") | Some("true") | Some("TRUE") | Some("yes") | Some("YES")
    )
}

fn best_heap_bytes_for_flags(gpu: &Gpu, want: vk::MemoryPropertyFlags) -> u64 {
    let mut best = 0u64;
    for t in 0..gpu.memory.memory_type_count as usize {
        let mt = gpu.memory.memory_types[t];
        if mt.property_flags.contains(want) {
            let heap = gpu.memory.memory_heaps[mt.heap_index as usize];
            best = best.max(heap.size);
        }
    }
    best
}

fn default_cache_cap_bytes(gpu: &Gpu) -> usize {
    if let Ok(mb_str) = std::env::var("INCUBATOR_GLIMMER_VK_CACHE_MB") {
        if let Ok(mb) = mb_str.trim().parse::<usize>() {
            return mb.saturating_mul(1024 * 1024);
        }
    }
    if let Ok(budget) = crate::vk::gtt::budget(8.0) {
        if let Some(limit_gib) = budget.limit_gib {
            let free_bytes = (limit_gib.max(0.0) * (1024.0 * 1024.0 * 1024.0)) as usize;
            let target = free_bytes.saturating_mul(45) / 100;
            return target.clamp(DEFAULT_CACHE_MIN_BYTES, DEFAULT_CACHE_MAX_BYTES);
        }
    }
    let mut best_dl = 0u64;
    for h in 0..gpu.memory.memory_heap_count as usize {
        let heap = gpu.memory.memory_heaps[h];
        if heap.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL) {
            best_dl = best_dl.max(heap.size);
        }
    }
    if best_dl > 0 {
        let target = (best_dl as usize) / 2;
        return target.clamp(DEFAULT_CACHE_MIN_BYTES, DEFAULT_CACHE_MAX_BYTES);
    }
    DEFAULT_CACHE_FALLBACK_BYTES
}

fn os_page_size() -> usize {
    #[cfg(unix)]
    {
        let p = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
        if p > 0 && (p as usize).is_power_of_two() {
            return p as usize;
        }
    }
    4096
}

fn create_shader_module(device: &ash::Device, bytes: &[u8], label: &str) -> Result<vk::ShaderModule> {
    if bytes.is_empty() || !bytes.len().is_multiple_of(4) {
        bail!("invalid SPIR-V for {label} ({} bytes)", bytes.len());
    }
    let words: Vec<u32> = bytes
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    let ci = vk::ShaderModuleCreateInfo::default().code(&words);
    unsafe { device.create_shader_module(&ci, None) }
        .map_err(|e| anyhow::anyhow!("create_shader_module({label}): {e:?}"))
}

fn create_compute_pipeline(
    device: &ash::Device,
    layout: vk::PipelineLayout,
    module: vk::ShaderModule,
    max_t_spec: Option<u32>,
    label: &str,
) -> Result<vk::Pipeline> {
    let spec_data = max_t_spec.map(|v| v.to_le_bytes());
    let spec_entries = [vk::SpecializationMapEntry {
        constant_id: 0,
        offset: 0,
        size: 4,
    }];
    let spec_info = spec_data.as_ref().map(|d| {
        vk::SpecializationInfo::default()
            .map_entries(&spec_entries)
            .data(d)
    });
    let mut stage = vk::PipelineShaderStageCreateInfo::default()
        .stage(vk::ShaderStageFlags::COMPUTE)
        .module(module)
        .name(c"main");
    if let Some(ref si) = spec_info {
        stage = stage.specialization_info(si);
    }
    let cci = [vk::ComputePipelineCreateInfo::default()
        .stage(stage)
        .layout(layout)];
    unsafe { device.create_compute_pipelines(vk::PipelineCache::null(), &cci, None) }
        .map(|v| v[0])
        .map_err(|(_, e)| anyhow::anyhow!("create_compute_pipeline({label}): {e:?}"))
}

fn create_coopmat_pipeline(
    gpu: &Gpu,
    layout: vk::PipelineLayout,
    module: vk::ShaderModule,
    wm: u32,
    wn: u32,
    label: &str,
) -> Result<vk::Pipeline> {
    let pin_size = match gpu.subgroup_range {
        Some((lo, hi)) if (lo..=hi).contains(&gpu.subgroup_size) => Some(gpu.subgroup_size),
        _ => None,
    };
    let entries = [
        vk::SpecializationMapEntry { constant_id: 0, offset: 0, size: 4 },
        vk::SpecializationMapEntry { constant_id: 1, offset: 4, size: 4 },
        vk::SpecializationMapEntry { constant_id: 2, offset: 8, size: 4 },
    ];
    let mut data = [0u8; 12];
    data[0..4].copy_from_slice(&(4 * gpu.subgroup_size).to_le_bytes());
    data[4..8].copy_from_slice(&wm.to_le_bytes());
    data[8..12].copy_from_slice(&wn.to_le_bytes());
    let si = vk::SpecializationInfo::default()
        .map_entries(&entries)
        .data(&data);
    let mut req = vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo::default()
        .required_subgroup_size(pin_size.unwrap_or(0));
    let mut stage = vk::PipelineShaderStageCreateInfo::default()
        .stage(vk::ShaderStageFlags::COMPUTE)
        .module(module)
        .name(c"main")
        .specialization_info(&si);
    if gpu.full_subgroups {
        stage = stage.flags(vk::PipelineShaderStageCreateFlags::REQUIRE_FULL_SUBGROUPS);
    }
    if pin_size.is_some() {
        stage = stage.push_next(&mut req);
    }
    let cci = [vk::ComputePipelineCreateInfo::default()
        .stage(stage)
        .layout(layout)];
    unsafe { gpu.device.create_compute_pipelines(vk::PipelineCache::null(), &cci, None) }
        .map(|v| v[0])
        .map_err(|(_, e)| anyhow::anyhow!("create_coopmat_pipeline({label}): {e:?}"))
}

fn split_1d_grid(total_wg: u32, max_x: u32, max_y: u32) -> Result<(u32, u32)> {
    let cap_x = max_x.max(1).min(65_535);
    if total_wg <= cap_x {
        return Ok((total_wg.max(1), 1));
    }
    let gy = total_wg.div_ceil(cap_x);
    let gx = total_wg.div_ceil(gy);
    if gy > max_y {
        bail!("workgroup count {total_wg} exceeds device limits ({max_x} x {max_y})");
    }
    Ok((gx, gy))
}

fn create_storage_set_and_pipe_layout(
    d: &ash::Device,
    n_bindings: usize,
    push_bytes: usize,
    label: &str,
) -> Result<(vk::DescriptorSetLayout, vk::PipelineLayout)> {
    let binds: Vec<vk::DescriptorSetLayoutBinding<'_>> = (0..n_bindings as u32)
        .map(|b| {
            vk::DescriptorSetLayoutBinding::default()
                .binding(b)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::COMPUTE)
        })
        .collect();
    let set_layout = unsafe {
        d.create_descriptor_set_layout(
            &vk::DescriptorSetLayoutCreateInfo::default().bindings(&binds),
            None,
        )
    }
    .map_err(|e| anyhow::anyhow!("create_descriptor_set_layout({label}): {e:?}"))?;
    let set_layouts = [set_layout];
    let push_ranges = [vk::PushConstantRange {
        stage_flags: vk::ShaderStageFlags::COMPUTE,
        offset: 0,
        size: push_bytes as u32,
    }];
    let pipe_layout = unsafe {
        d.create_pipeline_layout(
            &vk::PipelineLayoutCreateInfo::default()
                .set_layouts(&set_layouts)
                .push_constant_ranges(&push_ranges),
            None,
        )
    }
    .map_err(|e| {
        unsafe { d.destroy_descriptor_set_layout(set_layout, None) };
        anyhow::anyhow!("create_pipeline_layout({label}): {e:?}")
    })?;
    Ok((set_layout, pipe_layout))
}

fn update_storage_desc_set(d: &ash::Device, set: vk::DescriptorSet, bufs: &[vk::Buffer]) {
    let infos: Vec<[vk::DescriptorBufferInfo; 1]> = bufs
        .iter()
        .map(|&b| [vk::DescriptorBufferInfo::default().buffer(b).offset(0).range(vk::WHOLE_SIZE)])
        .collect();
    let writes: Vec<vk::WriteDescriptorSet<'_>> = infos
        .iter()
        .enumerate()
        .map(|(i, info)| {
            vk::WriteDescriptorSet::default()
                .dst_set(set)
                .dst_binding(i as u32)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .buffer_info(info)
        })
        .collect();
    unsafe { d.update_descriptor_sets(&writes, &[]) };
}

fn alloc_buf_with_usage_on(
    gpu: &Gpu,
    bytes: usize,
    usage: vk::BufferUsageFlags,
    want_exact: vk::MemoryPropertyFlags,
    map_ptr: bool,
) -> Result<Option<OwnedVkBuf>> {
    let alloc_bytes = bytes.max(64).next_multiple_of(16);
    let max_range = gpu.limits().max_storage_buffer_range as u64;
    if usage.contains(vk::BufferUsageFlags::STORAGE_BUFFER) && alloc_bytes as u64 > max_range {
        return Ok(None);
    }
    if gpu.max_memory_allocation > 0 && alloc_bytes as u64 > gpu.max_memory_allocation {
        return Ok(None);
    }
    let d = &gpu.device;
    let buf = match unsafe {
        d.create_buffer(
            &vk::BufferCreateInfo::default()
                .size(alloc_bytes as u64)
                .usage(usage)
                .sharing_mode(vk::SharingMode::EXCLUSIVE),
            None,
        )
    } {
        Ok(b) => b,
        Err(_) => return Ok(None),
    };
    let req = unsafe { d.get_buffer_memory_requirements(buf) };
    let Some(ti) = gpu.memory_type(req.memory_type_bits, want_exact) else {
        unsafe { d.destroy_buffer(buf, None) };
        return Ok(None);
    };
    let mem = match unsafe {
        d.allocate_memory(
            &vk::MemoryAllocateInfo::default()
                .allocation_size(req.size)
                .memory_type_index(ti),
            None,
        )
    } {
        Ok(m) => m,
        Err(_) => {
            unsafe { d.destroy_buffer(buf, None) };
            return Ok(None);
        }
    };
    if unsafe { d.bind_buffer_memory(buf, mem, 0) }.is_err() {
        unsafe {
            d.destroy_buffer(buf, None);
            d.free_memory(mem, None);
        }
        return Ok(None);
    }
    let ptr = if map_ptr {
        match unsafe { d.map_memory(mem, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty()) } {
            Ok(p) => p as *mut u8,
            Err(_) => {
                unsafe {
                    d.destroy_buffer(buf, None);
                    d.free_memory(mem, None);
                }
                return Ok(None);
            }
        }
    } else {
        std::ptr::null_mut()
    };
    Ok(Some(OwnedVkBuf {
        buf,
        mem,
        ptr,
        bytes: alloc_bytes,
        elem_offset: 0,
        is_host_import: false,
        last_used: 0,
    }))
}

fn alloc_mapped_buf_on(
    gpu: &Gpu,
    bytes: usize,
    prefer_order: &[vk::MemoryPropertyFlags],
) -> Result<OwnedVkBuf> {
    let alloc_bytes = bytes.max(64).next_multiple_of(16);
    let max_range = gpu.limits().max_storage_buffer_range as u64;
    if alloc_bytes as u64 > max_range {
        bail!("buffer size {alloc_bytes} exceeds maxStorageBufferRange ({max_range})");
    }
    if gpu.max_memory_allocation > 0 && alloc_bytes as u64 > gpu.max_memory_allocation {
        bail!(
            "buffer size {alloc_bytes} exceeds maxMemoryAllocationSize ({})",
            gpu.max_memory_allocation
        );
    }
    let d = &gpu.device;
    let buf = unsafe {
        d.create_buffer(
            &vk::BufferCreateInfo::default()
                .size(alloc_bytes as u64)
                .usage(
                    vk::BufferUsageFlags::STORAGE_BUFFER
                        | vk::BufferUsageFlags::TRANSFER_SRC
                        | vk::BufferUsageFlags::TRANSFER_DST,
                )
                .sharing_mode(vk::SharingMode::EXCLUSIVE),
            None,
        )
    }
    .map_err(|e| anyhow::anyhow!("create_buffer({alloc_bytes}): {e:?}"))?;
    let req = unsafe { d.get_buffer_memory_requirements(buf) };

    let mut candidates: Vec<u32> = Vec::with_capacity(prefer_order.len() + 2);
    for &want in prefer_order {
        if let Some(ti) = gpu.memory_type(req.memory_type_bits, want) {
            if !candidates.contains(&ti) {
                candidates.push(ti);
            }
        }
    }
    for t in 0..gpu.memory.memory_type_count {
        if req.memory_type_bits & (1 << t) != 0
            && gpu.memory.memory_types[t as usize]
                .property_flags
                .contains(vk::MemoryPropertyFlags::HOST_VISIBLE)
            && !candidates.contains(&t)
        {
            candidates.push(t);
        }
    }
    if candidates.is_empty() {
        unsafe { d.destroy_buffer(buf, None) };
        bail!("no suitable host-visible Vulkan memory type for {alloc_bytes} bytes");
    }

    let mut last_err = None;
    for ti in candidates {
        let mem = match unsafe {
            d.allocate_memory(
                &vk::MemoryAllocateInfo::default()
                    .allocation_size(req.size)
                    .memory_type_index(ti),
                None,
            )
        } {
            Ok(m) => m,
            Err(e) => {
                last_err = Some(anyhow::anyhow!("allocate_memory({}, ti={ti}): {e:?}", req.size));
                continue;
            }
        };
        if let Err(e) = unsafe { d.bind_buffer_memory(buf, mem, 0) } {
            unsafe { d.free_memory(mem, None) };
            last_err = Some(anyhow::anyhow!("bind_buffer_memory(ti={ti}): {e:?}"));
            continue;
        }
        let ptr = match unsafe { d.map_memory(mem, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty()) } {
            Ok(p) => p as *mut u8,
            Err(e) => {
                unsafe { d.free_memory(mem, None) };
                last_err = Some(anyhow::anyhow!("map_memory(ti={ti}): {e:?}"));
                continue;
            }
        };
        return Ok(OwnedVkBuf {
            buf,
            mem,
            ptr,
            bytes: alloc_bytes,
            elem_offset: 0,
            is_host_import: false,
            last_used: 0,
        });
    }
    unsafe { d.destroy_buffer(buf, None) };
    Err(last_err.unwrap_or_else(|| anyhow::anyhow!("failed to allocate {alloc_bytes}-byte mapped buffer")))
}

fn ensure_head_buf<'a>(
    gpu: &Gpu,
    slot: &'a mut Option<OwnedVkBuf>,
    bytes: usize,
    prefer_order: &[vk::MemoryPropertyFlags],
) -> Result<&'a OwnedVkBuf> {
    if slot.as_ref().is_none_or(|b| b.bytes < bytes) {
        if let Some(old) = slot.take() {
            old.destroy(&gpu.device);
        }
        *slot = Some(alloc_mapped_buf_on(gpu, bytes, prefer_order)?);
    }
    Ok(slot.as_ref().unwrap())
}

fn pick_mem_type(
    gpu: &Gpu,
    type_bits: u32,
    prefer_order: &[vk::MemoryPropertyFlags],
) -> Option<u32> {
    for &want in prefer_order {
        if let Some(ti) = gpu.memory_type(type_bits, want) {
            return Some(ti);
        }
    }
    (0..gpu.memory.memory_type_count).find(|&t| type_bits & (1 << t) != 0)
}

impl GlimmerVulkan {
    pub fn new() -> Result<Self> {
        Self::with_device_index(None)
    }

    pub fn with_device_index(idx: Option<usize>) -> Result<Self> {
        // Opt-in only: multi-BO VK_EXT_external_memory_host imports create userptr BOs that
        // cause per-submit hmm_range_fault re-validation on amdgpu; prefer resident DEVICE_LOCAL slabs.
        let want_host_import = env_flag_enabled("INCUBATOR_GLIMMER_VK_HOST_IMPORT");
        let gpu = Arc::new(
            Gpu::open_index_with_host_import(idx, want_host_import)
                .map_err(|e| anyhow::anyhow!("GlimmerVulkan open failed: {e}"))?,
        );
        if gpu.limits().max_push_constants_size < std::mem::size_of::<MatmulParams>() as u32 {
            bail!(
                "GlimmerVulkan requires >= {} bytes of push constants (device has {})",
                std::mem::size_of::<MatmulParams>(),
                gpu.limits().max_push_constants_size
            );
        }
        let host_import_enabled = want_host_import && gpu.ext_memory_host;
        let ext_host = host_import_enabled
            .then(|| ash::ext::external_memory_host::Device::new(&gpu.inst.instance, &gpu.device));
        let host_import_align = if host_import_enabled {
            (gpu.min_imported_host_ptr_alignment as usize)
                .max(os_page_size())
                .next_power_of_two()
        } else {
            0
        };
        let cache_cap = default_cache_cap_bytes(&gpu);

        let d = &gpu.device;
        let (set_layout, pipe_layout) = create_storage_set_and_pipe_layout(
            d,
            3,
            std::mem::size_of::<MatmulParams>(),
            "matmul",
        )?;
        let (set_layout_reduce, pipe_layout_reduce) = create_storage_set_and_pipe_layout(
            d,
            2,
            std::mem::size_of::<ReduceParams>(),
            "reduce",
        )
        .inspect_err(|_| unsafe {
            d.destroy_pipeline_layout(pipe_layout, None);
            d.destroy_descriptor_set_layout(set_layout, None);
        })?;
        let (set_layout_head_softcap, pipe_layout_head_softcap) = create_storage_set_and_pipe_layout(
            d,
            2,
            std::mem::size_of::<HeadSoftcapParams>(),
            "head_softcap",
        )
        .inspect_err(|_| unsafe {
            d.destroy_pipeline_layout(pipe_layout_reduce, None);
            d.destroy_descriptor_set_layout(set_layout_reduce, None);
            d.destroy_pipeline_layout(pipe_layout, None);
            d.destroy_descriptor_set_layout(set_layout, None);
        })?;
        let (set_layout_head_stats, pipe_layout_head_stats) = create_storage_set_and_pipe_layout(
            d,
            5,
            std::mem::size_of::<HeadStatsParams>(),
            "head_stats",
        )
        .inspect_err(|_| unsafe {
            d.destroy_pipeline_layout(pipe_layout_head_softcap, None);
            d.destroy_descriptor_set_layout(set_layout_head_softcap, None);
            d.destroy_pipeline_layout(pipe_layout_reduce, None);
            d.destroy_descriptor_set_layout(set_layout_reduce, None);
            d.destroy_pipeline_layout(pipe_layout, None);
            d.destroy_descriptor_set_layout(set_layout, None);
        })?;
        let (set_layout_head_grad, pipe_layout_head_grad) = create_storage_set_and_pipe_layout(
            d,
            7,
            std::mem::size_of::<HeadGradParams>(),
            "head_grad",
        )
        .inspect_err(|_| unsafe {
            d.destroy_pipeline_layout(pipe_layout_head_stats, None);
            d.destroy_descriptor_set_layout(set_layout_head_stats, None);
            d.destroy_pipeline_layout(pipe_layout_head_softcap, None);
            d.destroy_descriptor_set_layout(set_layout_head_softcap, None);
            d.destroy_pipeline_layout(pipe_layout_reduce, None);
            d.destroy_descriptor_set_layout(set_layout_reduce, None);
            d.destroy_pipeline_layout(pipe_layout, None);
            d.destroy_descriptor_set_layout(set_layout, None);
        })?;
        let (set_layout_head_topk, pipe_layout_head_topk) = create_storage_set_and_pipe_layout(
            d,
            4,
            std::mem::size_of::<HeadTopkParams>(),
            "head_topk",
        )
        .inspect_err(|_| unsafe {
            d.destroy_pipeline_layout(pipe_layout_head_grad, None);
            d.destroy_descriptor_set_layout(set_layout_head_grad, None);
            d.destroy_pipeline_layout(pipe_layout_head_stats, None);
            d.destroy_descriptor_set_layout(set_layout_head_stats, None);
            d.destroy_pipeline_layout(pipe_layout_head_softcap, None);
            d.destroy_descriptor_set_layout(set_layout_head_softcap, None);
            d.destroy_pipeline_layout(pipe_layout_reduce, None);
            d.destroy_descriptor_set_layout(set_layout_reduce, None);
            d.destroy_pipeline_layout(pipe_layout, None);
            d.destroy_descriptor_set_layout(set_layout, None);
        })?;

        let mut mod_mm_t_skinny = vk::ShaderModule::null();
        let mut mod_mm_dx_skinny = vk::ShaderModule::null();
        let mut mod_mm_dx_reduce = vk::ShaderModule::null();
        let mut mod_mm_t_tile = vk::ShaderModule::null();
        let mut mod_mm_t_cm = vk::ShaderModule::null();
        let mut mod_mm_dx_cm = vk::ShaderModule::null();
        let mut mod_mm_dx_tile = vk::ShaderModule::null();
        let mut mod_head_softcap = vk::ShaderModule::null();
        let mut mod_head_stats = vk::ShaderModule::null();
        let mut mod_head_grad = vk::ShaderModule::null();
        let mut mod_head_topk = vk::ShaderModule::null();
        let mut pipe_mm_t_skinny_t8 = vk::Pipeline::null();
        let mut pipe_mm_t_skinny_t16 = vk::Pipeline::null();
        let mut pipe_mm_dx_skinny_t8 = vk::Pipeline::null();
        let mut pipe_mm_dx_skinny_t16 = vk::Pipeline::null();
        let mut pipe_mm_dx_reduce = vk::Pipeline::null();
        let mut pipe_mm_t_cm_m32 = vk::Pipeline::null();
        let mut pipe_mm_t_cm_m64 = vk::Pipeline::null();
        let mut pipe_mm_t_tile_m32 = vk::Pipeline::null();
        let mut pipe_mm_t_tile = vk::Pipeline::null();
        let mut pipe_mm_dx_cm_m32 = vk::Pipeline::null();
        let mut pipe_mm_dx_cm_m64 = vk::Pipeline::null();
        let mut pipe_mm_dx_tile_m32 = vk::Pipeline::null();
        let mut pipe_mm_dx_tile = vk::Pipeline::null();
        let mut pipe_head_softcap = vk::Pipeline::null();
        let mut pipe_head_stats = vk::Pipeline::null();
        let mut pipe_head_grad = vk::Pipeline::null();
        let mut pipe_head_topk = vk::Pipeline::null();
        let mut desc_pool = vk::DescriptorPool::null();
        let mut cmd_pool = vk::CommandPool::null();
        let mut fence = vk::Fence::null();

        let cm_bf16_enabled = gpu.coopmat_bf16
            && gpu.subgroup_size >= 16
            && !spv::GLIMMER_BF16_MM_T_CM.is_empty()
            && !spv::GLIMMER_BF16_MM_DX_CM.is_empty();

        let init = (|| -> Result<Vec<vk::DescriptorSet>> {
            mod_mm_t_skinny = create_shader_module(d, spv::GLIMMER_BF16_MM_T_SKINNY, "mm_t_skinny")?;
            mod_mm_dx_skinny = create_shader_module(d, spv::GLIMMER_BF16_MM_DX_SKINNY, "mm_dx_skinny")?;
            mod_mm_dx_reduce = create_shader_module(d, spv::GLIMMER_BF16_MM_DX_REDUCE, "mm_dx_reduce")?;
            mod_mm_t_tile = create_shader_module(d, spv::GLIMMER_BF16_MM_T_TILE, "mm_t_tile")?;
            mod_mm_dx_tile = create_shader_module(d, spv::GLIMMER_BF16_MM_DX_TILE, "mm_dx_tile")?;
            mod_head_softcap = create_shader_module(d, spv::GLIMMER_HEAD_SOFTCAP_ARGMAX, "head_softcap")?;
            mod_head_stats = create_shader_module(d, spv::GLIMMER_HEAD_LOSS_STATS, "head_stats")?;
            mod_head_grad = create_shader_module(d, spv::GLIMMER_HEAD_LOSS_GRAD, "head_grad")?;
            mod_head_topk = create_shader_module(d, spv::GLIMMER_HEAD_TOPK, "head_topk")?;

            pipe_mm_t_skinny_t8 = create_compute_pipeline(d, pipe_layout, mod_mm_t_skinny, Some(8), "mm_t_skinny_t8")?;
            pipe_mm_t_skinny_t16 = create_compute_pipeline(d, pipe_layout, mod_mm_t_skinny, Some(16), "mm_t_skinny_t16")?;
            pipe_mm_dx_skinny_t8 = create_compute_pipeline(d, pipe_layout, mod_mm_dx_skinny, Some(8), "mm_dx_skinny_t8")?;
            pipe_mm_dx_skinny_t16 = create_compute_pipeline(d, pipe_layout, mod_mm_dx_skinny, Some(16), "mm_dx_skinny_t16")?;
            pipe_mm_dx_reduce = create_compute_pipeline(d, pipe_layout_reduce, mod_mm_dx_reduce, None, "mm_dx_reduce")?;
            pipe_mm_t_tile_m32 = create_compute_pipeline(d, pipe_layout, mod_mm_t_tile, Some(32), "mm_t_tile_m32")?;
            pipe_mm_t_tile = create_compute_pipeline(d, pipe_layout, mod_mm_t_tile, Some(64), "mm_t_tile_m64")?;
            pipe_mm_dx_tile_m32 = create_compute_pipeline(d, pipe_layout, mod_mm_dx_tile, Some(32), "mm_dx_tile_m32")?;
            pipe_mm_dx_tile = create_compute_pipeline(d, pipe_layout, mod_mm_dx_tile, Some(64), "mm_dx_tile_m64")?;
            if cm_bf16_enabled {
                mod_mm_t_cm = create_shader_module(d, spv::GLIMMER_BF16_MM_T_CM, "mm_t_cm")?;
                mod_mm_dx_cm = create_shader_module(d, spv::GLIMMER_BF16_MM_DX_CM, "mm_dx_cm")?;
                pipe_mm_t_cm_m32 = create_coopmat_pipeline(&gpu, pipe_layout, mod_mm_t_cm, 1, 2, "mm_t_cm_m32")?;
                pipe_mm_t_cm_m64 = create_coopmat_pipeline(&gpu, pipe_layout, mod_mm_t_cm, 2, 2, "mm_t_cm_m64")?;
                pipe_mm_dx_cm_m32 = create_coopmat_pipeline(&gpu, pipe_layout, mod_mm_dx_cm, 1, 2, "mm_dx_cm_m32")?;
                pipe_mm_dx_cm_m64 = create_coopmat_pipeline(&gpu, pipe_layout, mod_mm_dx_cm, 2, 2, "mm_dx_cm_m64")?;
            }
            pipe_head_softcap = create_compute_pipeline(d, pipe_layout_head_softcap, mod_head_softcap, None, "head_softcap")?;
            pipe_head_stats = create_compute_pipeline(d, pipe_layout_head_stats, mod_head_stats, None, "head_stats")?;
            pipe_head_grad = create_compute_pipeline(d, pipe_layout_head_grad, mod_head_grad, None, "head_grad")?;
            pipe_head_topk = create_compute_pipeline(d, pipe_layout_head_topk, mod_head_topk, None, "head_topk")?;

            let sizes = [vk::DescriptorPoolSize {
                ty: vk::DescriptorType::STORAGE_BUFFER,
                descriptor_count: 3 + 2 + 2 + 4 + (4 * 3) + (4 * 2),
            }];
            desc_pool = unsafe {
                d.create_descriptor_pool(
                    &vk::DescriptorPoolCreateInfo::default()
                        .max_sets(12)
                        .pool_sizes(&sizes),
                    None,
                )
            }
            .map_err(|e| anyhow::anyhow!("create_descriptor_pool: {e:?}"))?;
            let all_layouts = [
                set_layout,
                set_layout_reduce,
                set_layout_head_softcap,
                set_layout_head_topk,
                set_layout,
                set_layout,
                set_layout,
                set_layout,
                set_layout_reduce,
                set_layout_reduce,
                set_layout_reduce,
                set_layout_reduce,
            ];
            let sets = unsafe {
                d.allocate_descriptor_sets(
                    &vk::DescriptorSetAllocateInfo::default()
                        .descriptor_pool(desc_pool)
                        .set_layouts(&all_layouts),
                )
            }
            .map_err(|e| anyhow::anyhow!("allocate_descriptor_sets: {e:?}"))?;

            cmd_pool = unsafe {
                d.create_command_pool(
                    &vk::CommandPoolCreateInfo::default()
                        .queue_family_index(gpu.queue_family)
                        .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER),
                    None,
                )
            }
            .map_err(|e| anyhow::anyhow!("create_command_pool: {e:?}"))?;
            fence = unsafe { d.create_fence(&vk::FenceCreateInfo::default(), None) }
                .map_err(|e| anyhow::anyhow!("create_fence: {e:?}"))?;
            Ok(sets)
        })();

        let cleanup = || unsafe {
            if fence != vk::Fence::null() { d.destroy_fence(fence, None); }
            if cmd_pool != vk::CommandPool::null() { d.destroy_command_pool(cmd_pool, None); }
            if desc_pool != vk::DescriptorPool::null() { d.destroy_descriptor_pool(desc_pool, None); }
            for p in [
                pipe_mm_t_skinny_t8, pipe_mm_t_skinny_t16,
                pipe_mm_dx_skinny_t8, pipe_mm_dx_skinny_t16,
                pipe_mm_dx_reduce, pipe_mm_t_cm_m32, pipe_mm_t_cm_m64, pipe_mm_t_tile_m32, pipe_mm_t_tile,
                pipe_mm_dx_cm_m32, pipe_mm_dx_cm_m64, pipe_mm_dx_tile_m32, pipe_mm_dx_tile,
                pipe_head_softcap, pipe_head_stats, pipe_head_grad, pipe_head_topk,
            ] {
                if p != vk::Pipeline::null() { d.destroy_pipeline(p, None); }
            }
            for m in [
                mod_mm_t_skinny, mod_mm_dx_skinny, mod_mm_dx_reduce,
                mod_mm_t_tile, mod_mm_t_cm, mod_mm_dx_cm, mod_mm_dx_tile,
                mod_head_softcap, mod_head_stats, mod_head_grad, mod_head_topk,
            ] {
                if m != vk::ShaderModule::null() { d.destroy_shader_module(m, None); }
            }
            for pl in [
                pipe_layout_head_topk, pipe_layout_head_grad, pipe_layout_head_stats,
                pipe_layout_head_softcap, pipe_layout_reduce, pipe_layout,
            ] {
                d.destroy_pipeline_layout(pl, None);
            }
            for sl in [
                set_layout_head_topk, set_layout_head_grad, set_layout_head_stats,
                set_layout_head_softcap, set_layout_reduce, set_layout,
            ] {
                d.destroy_descriptor_set_layout(sl, None);
            }
        };

        let sets = match init {
            Ok(ds) => ds,
            Err(e) => {
                cleanup();
                return Err(e);
            }
        };
        let desc_set = sets[0];
        let desc_set_reduce = sets[1];
        let desc_set_head_softcap = sets[2];
        let desc_set_head_topk = sets[3];
        let desc_sets_multi = [sets[4], sets[5], sets[6], sets[7]];
        let desc_sets_reduce_multi = [sets[8], sets[9], sets[10], sets[11]];

        let cmd_buf = unsafe {
            d.allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default()
                    .command_pool(cmd_pool)
                    .level(vk::CommandBufferLevel::PRIMARY)
                    .command_buffer_count(1),
            )
        }
        .map_err(|e| {
            cleanup();
            anyhow::anyhow!("allocate_command_buffers: {e:?}")
        })?[0];

        let extra = match VkExtra::create(d) {
            Ok(x) => x,
            Err(e) => {
                unsafe { d.free_command_buffers(cmd_pool, &[cmd_buf]) };
                cleanup();
                return Err(e);
            }
        };

        let dl_hv_gib = best_heap_bytes_for_flags(
            &gpu,
            vk::MemoryPropertyFlags::DEVICE_LOCAL
                | vk::MemoryPropertyFlags::HOST_VISIBLE
                | vk::MemoryPropertyFlags::HOST_COHERENT,
        ) as f64
            / (1024.0 * 1024.0 * 1024.0);
        let pure_dl_gib =
            best_heap_bytes_for_flags(&gpu, vk::MemoryPropertyFlags::DEVICE_LOCAL) as f64
                / (1024.0 * 1024.0 * 1024.0);
        eprintln!(
            "GlimmerVulkan: device=\"{}\" type={:?} dl_hv={dl_hv_gib:.2}GiB pure_dl={pure_dl_gib:.2}GiB cache_cap={:.2}GiB host_import={host_import_enabled} cm_bf16={cm_bf16_enabled} sg={}",
            gpu.name,
            gpu.props.device_type,
            cache_cap as f64 / (1024.0 * 1024.0 * 1024.0),
            gpu.subgroup_size,
        );

        Ok(Self {
            gpu,
            ext_host,
            host_import_enabled,
            host_import_align,
            cache_cap_bytes: RefCell::new(cache_cap),
            set_layout,
            pipe_layout,
            set_layout_reduce,
            pipe_layout_reduce,
            set_layout_head_softcap,
            pipe_layout_head_softcap,
            set_layout_head_stats,
            pipe_layout_head_stats,
            set_layout_head_grad,
            pipe_layout_head_grad,
            set_layout_head_topk,
            pipe_layout_head_topk,
            mod_mm_t_skinny,
            mod_mm_dx_skinny,
            mod_mm_dx_reduce,
            mod_mm_t_tile,
            mod_mm_t_cm,
            mod_mm_dx_cm,
            mod_mm_dx_tile,
            mod_head_softcap,
            mod_head_stats,
            mod_head_grad,
            mod_head_topk,
            pipe_mm_t_skinny_t8,
            pipe_mm_t_skinny_t16,
            pipe_mm_dx_skinny_t8,
            pipe_mm_dx_skinny_t16,
            pipe_mm_dx_reduce,
            pipe_mm_t_cm_m32,
            pipe_mm_t_cm_m64,
            pipe_mm_t_tile_m32,
            pipe_mm_t_tile,
            pipe_mm_dx_cm_m32,
            pipe_mm_dx_cm_m64,
            pipe_mm_dx_tile_m32,
            pipe_mm_dx_tile,
            pipe_head_softcap,
            pipe_head_stats,
            pipe_head_grad,
            pipe_head_topk,
            desc_pool,
            desc_set,
            desc_set_reduce,
            desc_set_head_softcap,
            desc_set_head_topk,
            desc_sets_multi,
            desc_sets_reduce_multi,
            extra,
            cmd_pool,
            cmd_buf,
            fence,
            state: RefCell::new(VkState {
                weights: HashMap::new(),
                resident: HashMap::new(),
                device_slabs: Vec::new(),
                owned_weight_bytes: 0,
                imported_count: 0,
                use_tick: 0,
                scratch_in: None,
                scratch_out: None,
                scratch_multi_in: [None, None, None],
                scratch_multi_out: [None, None, None],
                dev_in: None,
                dev_out: None,
                dev_multi_in: [None, None, None],
                dev_multi_out: [None, None, None],
                host_stage: None,
                scratch_partials: None,
                staging: None,
                head: HeadScratch::default(),
                attn: AttnScratch::default(),
                train: TrainScratch::default(),
                last_bound: None,
                last_bound_reduce: None,
                counters: VkStepCounters::default(),
            }),
        })
    }

    pub fn device_name(&self) -> &str {
        &self.gpu.name
    }

    pub fn using_host_import(&self) -> bool {
        self.host_import_enabled
    }

    pub fn set_cache_cap_bytes(&self, cap: usize) {
        *self.cache_cap_bytes.borrow_mut() = cap;
        let mut st = self.state.borrow_mut();
        self.evict_until_fits(&mut st, 0);
    }

    /// Reset per-step profiling counters.
    pub fn reset_step_counters(&self) {
        self.state.borrow_mut().counters = VkStepCounters::default();
    }

    /// Return and zero accumulated per-step profiling counters.
    pub fn take_step_counters(&self) -> VkStepCounters {
        let mut st = self.state.borrow_mut();
        std::mem::take(&mut st.counters)
    }

    /// Release all cached GPU weight buffers and host-pointer imports.
    /// Live adopted resident slabs remain mapped as long as their `Bf16Mat` holds an `Arc`.
    pub fn clear_weight_cache(&self) {
        let mut st = self.state.borrow_mut();
        for (_, entry) in st.weights.drain() {
            entry.destroy(&self.gpu.device);
        }
        st.device_slabs.clear();
        st.resident.retain(|_, r| r.slab.upgrade().is_some());
        if let Some(s) = st.staging.take() {
            s.destroy(&self.gpu.device);
        }
        st.owned_weight_bytes = 0;
        st.imported_count = 0;
        st.last_bound = None;
        st.last_bound_reduce = None;
    }

    /// Number of currently live adopted resident slabs.
    pub fn resident_slab_count(&self) -> usize {
        let mut st = self.state.borrow_mut();
        st.resident.retain(|_, r| r.slab.upgrade().is_some());
        let mut uniq = std::collections::HashSet::new();
        for r in st.resident.values() {
            uniq.insert(r.slab.as_ptr() as usize);
        }
        uniq.len()
    }

    /// Total bytes across currently live adopted resident slabs.
    pub fn resident_bytes(&self) -> usize {
        let mut st = self.state.borrow_mut();
        st.resident.retain(|_, r| r.slab.upgrade().is_some());
        let mut seen = std::collections::HashSet::new();
        let mut total = 0usize;
        for r in st.resident.values() {
            let id = r.slab.as_ptr() as usize;
            if seen.insert(id) {
                total += r.bytes;
            }
        }
        total
    }

    fn device_local_host_visible_heap_bytes(&self) -> u64 {
        best_heap_bytes_for_flags(
            &self.gpu,
            vk::MemoryPropertyFlags::DEVICE_LOCAL
                | vk::MemoryPropertyFlags::HOST_VISIBLE
                | vk::MemoryPropertyFlags::HOST_COHERENT,
        )
    }

    fn pure_device_local_heap_bytes(&self) -> u64 {
        best_heap_bytes_for_flags(&self.gpu, vk::MemoryPropertyFlags::DEVICE_LOCAL)
    }

    /// True on discrete PCIe GPUs (e.g. NVIDIA A100/H100/Blackwell) where `HOST_VISIBLE | HOST_CACHED`
    /// lives in CPU system RAM over PCIe, while pure `DEVICE_LOCAL` lives in full-bandwidth VRAM.
    /// False on UMA GPUs (e.g. AMD Strix Halo) where mapped host-cached buffers are already in unified RAM.
    fn is_discrete_vram(&self) -> bool {
        self.gpu.props.device_type == vk::PhysicalDeviceType::DISCRETE_GPU
            && self.pure_device_local_heap_bytes() > 0
    }

    fn ensure_dev_buf(&self, slot: &mut Option<OwnedVkBuf>, bytes: usize) -> Result<vk::Buffer> {
        let req = bytes.max(64).next_multiple_of(16);
        if slot.as_ref().is_none_or(|b| b.bytes < req) {
            if let Some(old) = slot.take() {
                old.destroy(&self.gpu.device);
            }
            *slot = Some(self.alloc_train_buf(req)?);
        }
        Ok(slot.as_ref().unwrap().buf)
    }

    fn ensure_host_stage<'a>(
        gpu: &Gpu,
        slot: &'a mut Option<OwnedVkBuf>,
        bytes: usize,
    ) -> Result<&'a OwnedVkBuf> {
        let prefer_host = [
            vk::MemoryPropertyFlags::HOST_VISIBLE
                | vk::MemoryPropertyFlags::HOST_COHERENT
                | vk::MemoryPropertyFlags::HOST_CACHED,
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
        ];
        ensure_head_buf(gpu, slot, bytes, &prefer_host)
    }

    unsafe fn cmd_copy_and_barrier_to_compute(
        &self,
        copies: &[(vk::Buffer, u64, vk::Buffer, u64, u64)],
    ) {
        if copies.is_empty() {
            return;
        }
        let d = &self.gpu.device;
        for &(src, src_off, dst, dst_off, size) in copies {
            if size == 0 {
                continue;
            }
            let region = [vk::BufferCopy {
                src_offset: src_off,
                dst_offset: dst_off,
                size,
            }];
            unsafe { d.cmd_copy_buffer(self.cmd_buf, src, dst, &region) };
        }
        let barrier = [vk::MemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
            .dst_access_mask(vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE)];
        unsafe {
            d.cmd_pipeline_barrier(
                self.cmd_buf,
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::DependencyFlags::empty(),
                &barrier,
                &[],
                &[],
            );
        }
    }

    unsafe fn cmd_barrier_and_copy_to_host(
        &self,
        copies: &[(vk::Buffer, u64, vk::Buffer, u64, u64)],
    ) {
        let d = &self.gpu.device;
        if copies.is_empty() {
            let end_b = [vk::MemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                .dst_access_mask(vk::AccessFlags::HOST_READ)];
            unsafe {
                d.cmd_pipeline_barrier(
                    self.cmd_buf,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::PipelineStageFlags::HOST,
                    vk::DependencyFlags::empty(),
                    &end_b,
                    &[],
                    &[],
                );
            }
            return;
        }
        let to_xfer = [vk::MemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::SHADER_WRITE)
            .dst_access_mask(vk::AccessFlags::TRANSFER_READ)];
        unsafe {
            d.cmd_pipeline_barrier(
                self.cmd_buf,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::PipelineStageFlags::TRANSFER,
                vk::DependencyFlags::empty(),
                &to_xfer,
                &[],
                &[],
            );
        }
        for &(src, src_off, dst, dst_off, size) in copies {
            if size == 0 {
                continue;
            }
            let region = [vk::BufferCopy {
                src_offset: src_off,
                dst_offset: dst_off,
                size,
            }];
            unsafe { d.cmd_copy_buffer(self.cmd_buf, src, dst, &region) };
        }
        let to_host = [vk::MemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
            .dst_access_mask(vk::AccessFlags::HOST_READ)];
        unsafe {
            d.cmd_pipeline_barrier(
                self.cmd_buf,
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::HOST,
                vk::DependencyFlags::empty(),
                &to_host,
                &[],
                &[],
            );
        }
    }

    fn upload_bytes_staged(
        &self,
        st: &mut VkState,
        dst_buf: vk::Buffer,
        dst_offset: u64,
        src: &[u8],
    ) -> Result<()> {
        if src.is_empty() {
            return Ok(());
        }
        let chunk_cap = src.len().min(STAGING_CHUNK_BYTES).max(64).next_multiple_of(16);
        if st.staging.as_ref().is_none_or(|b| b.bytes < chunk_cap) {
            if let Some(old) = st.staging.take() {
                old.destroy(&self.gpu.device);
            }
            let staging = alloc_buf_with_usage_on(
                &self.gpu,
                chunk_cap,
                vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST,
                vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
                true,
            )?
            .ok_or_else(|| anyhow::anyhow!("failed to allocate {chunk_cap}-byte Vulkan staging buffer"))?;
            st.staging = Some(staging);
        }
        let staging_buf = st.staging.as_ref().unwrap().buf;
        let staging_ptr = st.staging.as_ref().unwrap().ptr;
        let d = &self.gpu.device;
        let mut off = 0usize;
        while off < src.len() {
            let n = (src.len() - off).min(chunk_cap);
            unsafe {
                std::ptr::copy_nonoverlapping(src.as_ptr().add(off), staging_ptr, n);
            }
            std::sync::atomic::fence(std::sync::atomic::Ordering::Release);
            unsafe {
                d.reset_command_buffer(self.cmd_buf, vk::CommandBufferResetFlags::empty())
                    .map_err(|e| anyhow::anyhow!("reset_command_buffer(stage): {e:?}"))?;
                d.begin_command_buffer(
                    self.cmd_buf,
                    &vk::CommandBufferBeginInfo::default()
                        .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
                )
                .map_err(|e| anyhow::anyhow!("begin_command_buffer(stage): {e:?}"))?;
                let region = [vk::BufferCopy {
                    src_offset: 0,
                    dst_offset: dst_offset + off as u64,
                    size: n as u64,
                }];
                d.cmd_copy_buffer(self.cmd_buf, staging_buf, dst_buf, &region);
                let barrier = [vk::MemoryBarrier::default()
                    .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                    .dst_access_mask(vk::AccessFlags::SHADER_READ)];
                d.cmd_pipeline_barrier(
                    self.cmd_buf,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::DependencyFlags::empty(),
                    &barrier,
                    &[],
                    &[],
                );
            }
            self.submit_and_wait_cmd()?;
            off += n;
        }
        st.counters.weight_uploads += 1;
        Ok(())
    }

    /// Pack `mats` into ONE pure `DEVICE_LOCAL` VRAM slab via a bounded 64 MiB staging buffer,
    /// keeping CPU `Vec<u16>` intact for fallback/inspection (used on discrete GPUs where
    /// `DEVICE_LOCAL | HOST_VISIBLE` ReBAR is smaller than the model).
    fn stage_mats_slab_device_local(&self, mats: &[&Bf16Mat]) -> Result<Option<usize>> {
        const ALIGN_U16: usize = 8;
        let mut layout = Vec::with_capacity(mats.len());
        let mut cur_u16 = 0usize;
        for m in mats.iter() {
            let len = m.data.len();
            if len == 0 {
                layout.push((cur_u16, 0usize));
                continue;
            }
            let off = cur_u16.next_multiple_of(ALIGN_U16);
            cur_u16 = off.checked_add(len).ok_or_else(|| anyhow::anyhow!("slab size overflow"))?;
            layout.push((off, len));
        }
        if cur_u16 == 0 || cur_u16 > u32::MAX as usize {
            return Ok(Some(0));
        }
        let slab_bytes = cur_u16.saturating_mul(2).max(64).next_multiple_of(16);
        let Some(owned) = alloc_buf_with_usage_on(
            &self.gpu,
            slab_bytes,
            vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_DST,
            vk::MemoryPropertyFlags::DEVICE_LOCAL,
            false,
        )?
        else {
            return Ok(None);
        };
        let slab = Arc::new(VkSlab {
            gpu: Arc::clone(&self.gpu),
            buf: owned.buf,
            mem: owned.mem,
            ptr: std::ptr::null_mut(),
            len_u16: cur_u16,
            bytes: slab_bytes,
        });
        let mut st = self.state.borrow_mut();
        for (m, &(off, len)) in mats.iter().zip(&layout) {
            if len == 0 {
                continue;
            }
            let bytes = unsafe { std::slice::from_raw_parts(m.data.as_ptr() as *const u8, len * 2) };
            self.upload_bytes_staged(&mut st, slab.buf, (off * 2) as u64, bytes)?;
            let key = (m.data.as_ptr() as usize, len);
            if let Some(old_entry) = st.weights.remove(&key) {
                st.owned_weight_bytes = st.owned_weight_bytes.saturating_sub(old_entry.bytes);
                old_entry.destroy(&self.gpu.device);
            }
            st.resident.insert(
                key,
                ResidentRef {
                    buf: slab.buf,
                    elem_offset: off as u32,
                    bytes: slab.bytes,
                    slab: Arc::downgrade(&slab),
                },
            );
        }
        st.device_slabs.push(slab);
        st.last_bound = None;
        Ok(Some(slab_bytes))
    }

    /// Pack `mats` into ONE resident `DEVICE_LOCAL | HOST_VISIBLE | HOST_COHERENT` slab,
    /// immediately replacing each `mat.data` with a zero-copy `Bf16Storage::Shared` slice so the
    /// old CPU `Vec<u16>` is dropped right away (peak overhead <= 1 slab).
    fn adopt_mats_slab(&self, mats: &mut [&mut Bf16Mat]) -> Result<Option<usize>> {
        const ALIGN_U16: usize = 8; // 16-byte alignment guarantees even u32 pair addressing.
        let mut layout = Vec::with_capacity(mats.len());
        let mut cur_u16 = 0usize;
        for m in mats.iter() {
            let len = m.data.len();
            if len == 0 {
                layout.push((cur_u16, 0usize));
                continue;
            }
            let off = cur_u16.next_multiple_of(ALIGN_U16);
            cur_u16 = off.checked_add(len).ok_or_else(|| anyhow::anyhow!("slab size overflow"))?;
            layout.push((off, len));
        }
        if cur_u16 == 0 {
            return Ok(Some(0));
        }
        let slab_bytes = cur_u16.saturating_mul(2).max(64).next_multiple_of(16);
        let max_range = self.gpu.limits().max_storage_buffer_range as u64;
        if slab_bytes as u64 > max_range
            || (self.gpu.max_memory_allocation > 0 && slab_bytes as u64 > self.gpu.max_memory_allocation)
        {
            return Ok(None);
        }
        if cur_u16 > u32::MAX as usize {
            return Ok(None);
        }
        let d = &self.gpu.device;
        let buf = match unsafe {
            d.create_buffer(
                &vk::BufferCreateInfo::default()
                    .size(slab_bytes as u64)
                    .usage(vk::BufferUsageFlags::STORAGE_BUFFER)
                    .sharing_mode(vk::SharingMode::EXCLUSIVE),
                None,
            )
        } {
            Ok(b) => b,
            Err(_) => return Ok(None),
        };
        let req = unsafe { d.get_buffer_memory_requirements(buf) };
        let want = vk::MemoryPropertyFlags::DEVICE_LOCAL
            | vk::MemoryPropertyFlags::HOST_VISIBLE
            | vk::MemoryPropertyFlags::HOST_COHERENT;
        let Some(ti) = self.gpu.memory_type(req.memory_type_bits, want) else {
            unsafe { d.destroy_buffer(buf, None) };
            return Ok(None);
        };
        let mem = match unsafe {
            d.allocate_memory(
                &vk::MemoryAllocateInfo::default()
                    .allocation_size(req.size)
                    .memory_type_index(ti),
                None,
            )
        } {
            Ok(m) => m,
            Err(_) => {
                unsafe { d.destroy_buffer(buf, None) };
                return Ok(None);
            }
        };
        if unsafe { d.bind_buffer_memory(buf, mem, 0) }.is_err() {
            unsafe {
                d.destroy_buffer(buf, None);
                d.free_memory(mem, None);
            }
            return Ok(None);
        }
        let raw_ptr = match unsafe { d.map_memory(mem, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty()) } {
            Ok(p) => p as *mut u16,
            Err(_) => {
                unsafe {
                    d.destroy_buffer(buf, None);
                    d.free_memory(mem, None);
                }
                return Ok(None);
            }
        };
        let slab = Arc::new(VkSlab {
            gpu: Arc::clone(&self.gpu),
            buf,
            mem,
            ptr: raw_ptr,
            len_u16: cur_u16,
            bytes: slab_bytes,
        });
        let mut st = self.state.borrow_mut();
        for (m, &(off, len)) in mats.iter_mut().zip(&layout) {
            if len == 0 {
                continue;
            }
            unsafe {
                std::ptr::copy_nonoverlapping(m.data.as_ptr(), slab.ptr.add(off), len);
            }
            let view = Arc::new(VkResidentSlice {
                slab: Arc::clone(&slab),
                elem_offset: off,
                len,
            });
            let new_ptr = view.as_slice().as_ptr() as usize;
            let old_key = (m.data.as_ptr() as usize, len);
            if let Some(old_entry) = st.weights.remove(&old_key) {
                st.owned_weight_bytes = st.owned_weight_bytes.saturating_sub(old_entry.bytes);
                old_entry.destroy(&self.gpu.device);
            }
            st.resident.insert(
                (new_ptr, len),
                ResidentRef {
                    buf: slab.buf,
                    elem_offset: off as u32,
                    bytes: slab.bytes,
                    slab: Arc::downgrade(&slab),
                },
            );
            m.data = Bf16Storage::Shared(view);
        }
        std::sync::atomic::fence(std::sync::atomic::Ordering::Release);
        st.last_bound = None;
        Ok(Some(slab_bytes))
    }

    /// Check whether `needed_bytes` fits inside the device's `DEVICE_LOCAL | HOST_VISIBLE` heap
    /// with 4 GiB headroom for scratch buffers and live allocations.
    pub fn can_adopt_bytes(&self, needed_bytes: usize) -> bool {
        let heap_bytes = self.device_local_host_visible_heap_bytes();
        if heap_bytes == 0 {
            return false;
        }
        let headroom = 4u64 << 30;
        if (needed_bytes as u64).saturating_add(headroom) > heap_bytes {
            eprintln!(
                "GlimmerVulkan: skipping resident slab adoption (need {:.2} GiB + 4 GiB headroom > heap {:.2} GiB); using LRU copy cache",
                needed_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
                heap_bytes as f64 / (1024.0 * 1024.0 * 1024.0)
            );
            return false;
        }
        true
    }

    /// Adopt one transformer layer's 8 BF16 projections into a single resident slab.
    pub fn adopt_layer_slab(&self, layer: &mut GlimmerLayer) -> Result<Option<usize>> {
        let mut mats = layer.linear_mats_mut();
        self.adopt_mats_slab(&mut mats)
    }

    /// Adopt a single BF16 matrix (e.g. `lm_head`) into a resident slab.
    pub fn adopt_mat_slab(&self, mat: &mut Bf16Mat) -> Result<Option<usize>> {
        self.adopt_mats_slab(&mut [mat])
    }

    /// Migrate a draft body's transformer layers and `lm_head` into resident
    /// `DEVICE_LOCAL | HOST_VISIBLE` slabs (1 slab/layer + 1 for `lm_head`).
    /// Keeps `embed_tokens` in CPU RAM since token lookup runs on CPU.
    pub fn adopt_draft_body(&self, draft: &mut GlimmerDraftBody) -> Result<()> {
        self.adopt_layers_and_head(&mut draft.layers, &mut draft.lm_head)
    }

    /// Migrate transformer layers and `lm_head` into resident `DEVICE_LOCAL | HOST_VISIBLE` slabs
    /// when the device exposes enough heap capacity, dropping CPU `Vec<u16>` copies layer-by-layer.
    /// On discrete GPUs where `DEVICE_LOCAL | HOST_VISIBLE` (ReBAR) is smaller than the model,
    /// packs each layer + `lm_head` into pure `DEVICE_LOCAL` VRAM slabs via a 64 MiB staging buffer.
    pub fn adopt_layers_and_head(
        &self,
        layers: &mut [GlimmerLayer],
        lm_head: &mut Bf16Mat,
    ) -> Result<()> {
        let mut needed_bytes = lm_head.data.len().saturating_mul(2);
        for l in layers.iter() {
            for m in [
                &l.q_proj,
                &l.k_proj,
                &l.v_proj,
                &l.gate_proj,
                &l.o_proj,
                &l.ff_gate_proj,
                &l.ff_up_proj,
                &l.ff_down_proj,
            ] {
                needed_bytes = needed_bytes.saturating_add(m.data.len().saturating_mul(2));
            }
        }
        let mut total_adopted = 0usize;
        let mut slabs = 0usize;
        if self.can_adopt_bytes(needed_bytes) {
            for layer in layers.iter_mut() {
                match self.adopt_layer_slab(layer)? {
                    Some(b) if b > 0 => {
                        total_adopted += b;
                        slabs += 1;
                    }
                    Some(_) => {}
                    None => {
                        eprintln!(
                            "GlimmerVulkan: stopped layer slab adoption at slab {slabs} ({:.2} GiB adopted); remaining layers use LRU copy cache",
                            total_adopted as f64 / (1024.0 * 1024.0 * 1024.0)
                        );
                        return Ok(());
                    }
                }
            }
            if let Some(b) = self.adopt_mat_slab(lm_head)? {
                if b > 0 {
                    total_adopted += b;
                    slabs += 1;
                }
            }
            if slabs > 0 {
                eprintln!(
                    "GlimmerVulkan: adopted {} layers + lm_head ({:.2} GiB) into {slabs} resident DEVICE_LOCAL+HOST_VISIBLE slabs",
                    layers.len(),
                    total_adopted as f64 / (1024.0 * 1024.0 * 1024.0)
                );
            }
            return Ok(());
        }

        let pure_dl = self.pure_device_local_heap_bytes();
        let dl_headroom = 1u64 << 30;
        if (needed_bytes as u64).saturating_add(dl_headroom) <= pure_dl {
            for layer in layers.iter() {
                let mats = [
                    &layer.q_proj,
                    &layer.k_proj,
                    &layer.v_proj,
                    &layer.gate_proj,
                    &layer.o_proj,
                    &layer.ff_gate_proj,
                    &layer.ff_up_proj,
                    &layer.ff_down_proj,
                ];
                match self.stage_mats_slab_device_local(&mats)? {
                    Some(b) if b > 0 => {
                        total_adopted += b;
                        slabs += 1;
                    }
                    Some(_) => {}
                    None => {
                        eprintln!(
                            "GlimmerVulkan: stopped DEVICE_LOCAL(staged) adoption at slab {slabs} ({:.2} GiB); remaining layers use LRU copy cache",
                            total_adopted as f64 / (1024.0 * 1024.0 * 1024.0)
                        );
                        return Ok(());
                    }
                }
            }
            if let Some(b) = self.stage_mats_slab_device_local(&[&*lm_head])? {
                if b > 0 {
                    total_adopted += b;
                    slabs += 1;
                }
            }
            if slabs > 0 {
                eprintln!(
                    "GlimmerVulkan: adopted {} layers + lm_head ({:.2} GiB) into {slabs} resident DEVICE_LOCAL(staged) slabs",
                    layers.len(),
                    total_adopted as f64 / (1024.0 * 1024.0 * 1024.0)
                );
            }
        }
        Ok(())
    }

    /// Total number of BF16 weight entries currently registered (owned + host-imported).
    pub fn cached_weights(&self) -> usize {
        self.state.borrow().weights.len()
    }

    /// Bytes currently held by owned copy-cache weight buffers (0 for zero-copy host imports).
    pub fn cached_bytes(&self) -> usize {
        self.state.borrow().owned_weight_bytes
    }

    /// Number of zero-copy host-imported weight views currently registered.
    pub fn imported_weights(&self) -> usize {
        self.state.borrow().imported_count
    }

    fn alloc_mapped_buf(&self, bytes: usize, prefer_order: &[vk::MemoryPropertyFlags]) -> Result<OwnedVkBuf> {
        alloc_mapped_buf_on(&self.gpu, bytes, prefer_order)
    }

    fn try_import_host_weight(&self, w_bf16: &[u16]) -> Option<OwnedVkBuf> {
        let ext_host = self.ext_host.as_ref()?;
        let align = self.host_import_align;
        if align == 0 || !align.is_power_of_two() || w_bf16.is_empty() {
            return None;
        }
        let ptr = w_bf16.as_ptr() as usize;
        let byte_len = w_bf16.len().checked_mul(2)?;
        let aligned_start = ptr & !(align - 1);
        let lead_bytes = ptr - aligned_start;
        if !lead_bytes.is_multiple_of(2) {
            return None;
        }
        let elem_offset_usize = lead_bytes / 2;
        if elem_offset_usize.checked_add(w_bf16.len())? > u32::MAX as usize {
            return None;
        }
        let import_size = lead_bytes.checked_add(byte_len)?.next_multiple_of(align);
        let max_range = self.gpu.limits().max_storage_buffer_range as u64;
        if import_size as u64 > max_range {
            return None;
        }
        if self.gpu.max_memory_allocation > 0 && import_size as u64 > self.gpu.max_memory_allocation {
            return None;
        }

        let d = &self.gpu.device;
        let mut host_props = vk::MemoryHostPointerPropertiesEXT::default();
        if unsafe {
            (ext_host.fp().get_memory_host_pointer_properties_ext)(
                d.handle(),
                vk::ExternalMemoryHandleTypeFlags::HOST_ALLOCATION_EXT,
                aligned_start as *const c_void,
                &mut host_props,
            )
            .result()
        }
        .is_err()
        {
            return None;
        }

        let mut ext_buf_info = vk::ExternalMemoryBufferCreateInfo::default()
            .handle_types(vk::ExternalMemoryHandleTypeFlags::HOST_ALLOCATION_EXT);
        let buf = unsafe {
            d.create_buffer(
                &vk::BufferCreateInfo::default()
                    .push_next(&mut ext_buf_info)
                    .size(import_size as u64)
                    .usage(vk::BufferUsageFlags::STORAGE_BUFFER)
                    .sharing_mode(vk::SharingMode::EXCLUSIVE),
                None,
            )
        }
        .ok()?;
        let req = unsafe { d.get_buffer_memory_requirements(buf) };
        if req.size > import_size as u64 {
            unsafe { d.destroy_buffer(buf, None) };
            return None;
        }
        let common_bits = req.memory_type_bits & host_props.memory_type_bits;
        let prefer = [
            vk::MemoryPropertyFlags::DEVICE_LOCAL
                | vk::MemoryPropertyFlags::HOST_VISIBLE
                | vk::MemoryPropertyFlags::HOST_COHERENT,
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
            vk::MemoryPropertyFlags::HOST_VISIBLE
                | vk::MemoryPropertyFlags::HOST_COHERENT
                | vk::MemoryPropertyFlags::HOST_CACHED,
        ];
        let Some(ti) = pick_mem_type(&self.gpu, common_bits, &prefer) else {
            unsafe { d.destroy_buffer(buf, None) };
            return None;
        };
        let mut import_info = vk::ImportMemoryHostPointerInfoEXT::default()
            .handle_type(vk::ExternalMemoryHandleTypeFlags::HOST_ALLOCATION_EXT)
            .host_pointer(aligned_start as *mut c_void);
        let mem = match unsafe {
            d.allocate_memory(
                &vk::MemoryAllocateInfo::default()
                    .push_next(&mut import_info)
                    .allocation_size(import_size as u64)
                    .memory_type_index(ti),
                None,
            )
        } {
            Ok(m) => m,
            Err(_) => {
                unsafe { d.destroy_buffer(buf, None) };
                return None;
            }
        };
        if unsafe { d.bind_buffer_memory(buf, mem, 0) }.is_err() {
            unsafe {
                d.destroy_buffer(buf, None);
                d.free_memory(mem, None);
            }
            return None;
        }
        Some(OwnedVkBuf {
            buf,
            mem,
            ptr: std::ptr::null_mut(),
            bytes: import_size,
            elem_offset: elem_offset_usize as u32,
            is_host_import: true,
            last_used: 0,
        })
    }

    fn evict_until_fits(&self, st: &mut VkState, need_bytes: usize) {
        let cap = *self.cache_cap_bytes.borrow();
        while st.owned_weight_bytes.saturating_add(need_bytes) > cap {
            let victim = st
                .weights
                .iter()
                .filter(|(_, e)| !e.is_host_import)
                .min_by_key(|(_, e)| e.last_used)
                .map(|(k, _)| *k);
            let Some(key) = victim else { break };
            if let Some(entry) = st.weights.remove(&key) {
                st.owned_weight_bytes = st.owned_weight_bytes.saturating_sub(entry.bytes);
                entry.destroy(&self.gpu.device);
                st.last_bound = None;
            }
        }
    }

    fn resolve_weight(
        &self,
        st: &mut VkState,
        w_bf16: &[u16],
    ) -> Result<(vk::Buffer, u32, bool, (usize, usize))> {
        let key = (w_bf16.as_ptr() as usize, w_bf16.len());
        if let Some((buf, off)) = st.resident.get(&key).and_then(|r| r.slab.upgrade().map(|_| (r.buf, r.elem_offset))) {
            return Ok((buf, off, false, key));
        }
        st.use_tick = st.use_tick.wrapping_add(1);
        let tick = st.use_tick;
        let mut transient = false;
        if let Some(entry) = st.weights.get_mut(&key) {
            entry.last_used = tick;
        } else if let Some(mut imp) = self.try_import_host_weight(w_bf16) {
            imp.last_used = tick;
            st.imported_count += 1;
            st.weights.insert(key, imp);
            st.last_bound = None;
        } else {
            let w_bytes = w_bf16.len().saturating_mul(2).max(64).next_multiple_of(16);
            self.evict_until_fits(st, w_bytes);
            let dl_hv = vk::MemoryPropertyFlags::DEVICE_LOCAL
                | vk::MemoryPropertyFlags::HOST_VISIBLE
                | vk::MemoryPropertyFlags::HOST_COHERENT;
            let hv = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
            let mut bw = if let Some(mapped) = alloc_buf_with_usage_on(
                &self.gpu,
                w_bytes,
                vk::BufferUsageFlags::STORAGE_BUFFER,
                dl_hv,
                true,
            )? {
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        w_bf16.as_ptr() as *const u8,
                        mapped.ptr,
                        w_bf16.len() * 2,
                    );
                }
                st.counters.weight_uploads += 1;
                mapped
            } else if let Some(dev_only) = alloc_buf_with_usage_on(
                &self.gpu,
                w_bytes,
                vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_DST,
                vk::MemoryPropertyFlags::DEVICE_LOCAL,
                false,
            )? {
                let bytes = unsafe {
                    std::slice::from_raw_parts(w_bf16.as_ptr() as *const u8, w_bf16.len() * 2)
                };
                if let Err(e) = self.upload_bytes_staged(st, dev_only.buf, 0, bytes) {
                    dev_only.destroy(&self.gpu.device);
                    return Err(e);
                }
                dev_only
            } else {
                let mapped = alloc_buf_with_usage_on(
                    &self.gpu,
                    w_bytes,
                    vk::BufferUsageFlags::STORAGE_BUFFER,
                    hv,
                    true,
                )?
                .unwrap_or_else(|| panic!("fallback host-visible weight alloc failed for {w_bytes} bytes"));
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        w_bf16.as_ptr() as *const u8,
                        mapped.ptr,
                        w_bf16.len() * 2,
                    );
                }
                st.counters.weight_uploads += 1;
                mapped
            };
            bw.last_used = tick;
            let cap = *self.cache_cap_bytes.borrow();
            if bw.bytes > cap {
                transient = true;
            }
            st.owned_weight_bytes += bw.bytes;
            st.weights.insert(key, bw);
            st.last_bound = None;
        }
        let bw = st.weights.get(&key).unwrap();
        Ok((bw.buf, bw.elem_offset, transient, key))
    }

    fn ensure_weight_and_scratch(
        &self,
        st: &mut VkState,
        w_bf16: &[u16],
        bytes_in: usize,
        bytes_out: usize,
    ) -> Result<(vk::Buffer, vk::Buffer, u32, vk::Buffer, bool, (usize, usize))> {
        let prefer_scratch = [
            vk::MemoryPropertyFlags::HOST_VISIBLE
                | vk::MemoryPropertyFlags::HOST_COHERENT
                | vk::MemoryPropertyFlags::HOST_CACHED,
            vk::MemoryPropertyFlags::DEVICE_LOCAL
                | vk::MemoryPropertyFlags::HOST_VISIBLE
                | vk::MemoryPropertyFlags::HOST_COHERENT,
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
        ];
        let (bw_buf, bw_off, transient_owned, key) = self.resolve_weight(st, w_bf16)?;

        if st.scratch_in.as_ref().is_none_or(|b| b.bytes < bytes_in) {
            if let Some(old) = st.scratch_in.take() {
                old.destroy(&self.gpu.device);
            }
            st.scratch_in = Some(self.alloc_mapped_buf(bytes_in, &prefer_scratch)?);
            st.last_bound = None;
        }
        if bytes_out > 0 && st.scratch_out.as_ref().is_none_or(|b| b.bytes < bytes_out) {
            if let Some(old) = st.scratch_out.take() {
                old.destroy(&self.gpu.device);
            }
            st.scratch_out = Some(self.alloc_mapped_buf(bytes_out, &prefer_scratch)?);
            st.last_bound = None;
            st.last_bound_reduce = None;
        }

        let bi = st.scratch_in.as_ref().unwrap();
        let bo_buf = st.scratch_out.as_ref().map_or(vk::Buffer::null(), |b| b.buf);
        Ok((bi.buf, bw_buf, bw_off, bo_buf, transient_owned, key))
    }

    fn ensure_scratch_slot<'a>(
        gpu: &Gpu,
        slot: &'a mut Option<OwnedVkBuf>,
        bytes: usize,
    ) -> Result<&'a OwnedVkBuf> {
        let prefer_scratch = [
            vk::MemoryPropertyFlags::HOST_VISIBLE
                | vk::MemoryPropertyFlags::HOST_COHERENT
                | vk::MemoryPropertyFlags::HOST_CACHED,
            vk::MemoryPropertyFlags::DEVICE_LOCAL
                | vk::MemoryPropertyFlags::HOST_VISIBLE
                | vk::MemoryPropertyFlags::HOST_COHERENT,
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
        ];
        ensure_head_buf(gpu, slot, bytes, &prefer_scratch)
    }

    fn ensure_partials(&self, st: &mut VkState, bytes: usize) -> Result<vk::Buffer> {
        if st.scratch_partials.as_ref().is_none_or(|b| b.bytes < bytes) {
            if let Some(old) = st.scratch_partials.take() {
                old.destroy(&self.gpu.device);
            }
            let pure_dl = alloc_buf_with_usage_on(
                &self.gpu,
                bytes,
                vk::BufferUsageFlags::STORAGE_BUFFER,
                vk::MemoryPropertyFlags::DEVICE_LOCAL,
                false,
            )?;
            let buf = match pure_dl {
                Some(b) => b,
                None => {
                    let prefer = [
                        vk::MemoryPropertyFlags::DEVICE_LOCAL
                            | vk::MemoryPropertyFlags::HOST_VISIBLE
                            | vk::MemoryPropertyFlags::HOST_COHERENT,
                        vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
                    ];
                    self.alloc_mapped_buf(bytes, &prefer)?
                }
            };
            st.scratch_partials = Some(buf);
            st.last_bound = None;
            st.last_bound_reduce = None;
        }
        Ok(st.scratch_partials.as_ref().unwrap().buf)
    }

    fn choose_dx_split_k(&self, t: usize, out_dim: usize, in_dim: usize, _w_elem_offset: u32) -> u32 {
        let max_z = self.gpu.limits().max_compute_work_group_count[2].max(1);
        let base_wgs = (in_dim as u32).div_ceil(64);
        if t <= 16 {
            if out_dim < 256 || base_wgs >= 1024 {
                return 1;
            }
            let want = 1536u32.div_ceil(base_wgs.max(1));
            want.clamp(1, 16)
                .min((out_dim / 32) as u32)
                .min(max_z)
                .max(1)
        } else if t <= 64 {
            // Tiled/coopmat dx uses BM=32 for `17..=32` (gy=1 at t=32 -> 1x W read!) and BM=64 for `t > 32`.
            if out_dim < 1024 || base_wgs >= 512 {
                return 1;
            }
            let gy = (t as u32).div_ceil(if t <= 32 { 32 } else { 64 });
            let active_wgs = base_wgs.saturating_mul(gy);
            if active_wgs >= 512 {
                return 1;
            }
            let want = 1024u32.div_ceil(active_wgs.max(1));
            want.clamp(1, 8)
                .min((out_dim / 128) as u32)
                .min(max_z)
                .max(1)
        } else {
            1
        }
    }

    fn update_main_desc(&self, st: &mut VkState, b0: vk::Buffer, b1: vk::Buffer, b2: vk::Buffer) {
        let bound = (b0, b1, b2);
        if st.last_bound == Some(bound) {
            return;
        }
        update_storage_desc_set(&self.gpu.device, self.desc_set, &[b0, b1, b2]);
        st.last_bound = Some(bound);
    }

    fn update_reduce_desc(&self, st: &mut VkState, partials: vk::Buffer, dx: vk::Buffer) {
        let bound = (partials, dx);
        if st.last_bound_reduce == Some(bound) {
            return;
        }
        update_storage_desc_set(&self.gpu.device, self.desc_set_reduce, &[partials, dx]);
        st.last_bound_reduce = Some(bound);
    }

    fn select_mm_t_pipe_for(
        &self,
        t: usize,
        out_dim: usize,
        _in_dim: usize,
        _w_elem_offset: u32,
    ) -> Result<(vk::Pipeline, u32, u32)> {
        let max_wg = self.gpu.limits().max_compute_work_group_count;
        if t <= 8 {
            let (gx, gy) = split_1d_grid((out_dim as u32).div_ceil(4), max_wg[0], max_wg[1])?;
            Ok((self.pipe_mm_t_skinny_t8, gx, gy))
        } else if t <= 16 {
            let (gx, gy) = split_1d_grid((out_dim as u32).div_ceil(4), max_wg[0], max_wg[1])?;
            Ok((self.pipe_mm_t_skinny_t16, gx, gy))
        } else if t <= 32 {
            let pipe = if self.pipe_mm_t_cm_m32 != vk::Pipeline::null() {
                self.pipe_mm_t_cm_m32
            } else {
                self.pipe_mm_t_tile_m32
            };
            Ok((pipe, (out_dim as u32).div_ceil(64), 1))
        } else {
            let pipe = if self.pipe_mm_t_cm_m64 != vk::Pipeline::null() {
                self.pipe_mm_t_cm_m64
            } else {
                self.pipe_mm_t_tile
            };
            Ok((
                pipe,
                (out_dim as u32).div_ceil(64),
                (t as u32).div_ceil(64),
            ))
        }
    }

    fn select_mm_dx_pipe_for(
        &self,
        t: usize,
        in_dim: usize,
        _w_elem_offset: u32,
    ) -> Result<(vk::Pipeline, u32, u32)> {
        let max_wg = self.gpu.limits().max_compute_work_group_count;
        if t <= 8 {
            let (gx, gy) = split_1d_grid((in_dim as u32).div_ceil(64), max_wg[0], max_wg[1])?;
            Ok((self.pipe_mm_dx_skinny_t8, gx, gy))
        } else if t <= 16 {
            let (gx, gy) = split_1d_grid((in_dim as u32).div_ceil(64), max_wg[0], max_wg[1])?;
            Ok((self.pipe_mm_dx_skinny_t16, gx, gy))
        } else if t <= 32 {
            let pipe = if self.pipe_mm_dx_cm_m32 != vk::Pipeline::null() {
                self.pipe_mm_dx_cm_m32
            } else {
                self.pipe_mm_dx_tile_m32
            };
            Ok((pipe, (in_dim as u32).div_ceil(64), 1))
        } else {
            let pipe = if self.pipe_mm_dx_cm_m64 != vk::Pipeline::null() {
                self.pipe_mm_dx_cm_m64
            } else {
                self.pipe_mm_dx_tile
            };
            Ok((
                pipe,
                (in_dim as u32).div_ceil(64),
                (t as u32).div_ceil(64),
            ))
        }
    }

    fn submit_and_wait_cmd(&self) -> Result<()> {
        let d = &self.gpu.device;
        unsafe {
            d.end_command_buffer(self.cmd_buf)
                .map_err(|e| anyhow::anyhow!("end_command_buffer: {e:?}"))?;
            d.reset_fences(&[self.fence])
                .map_err(|e| anyhow::anyhow!("reset_fences: {e:?}"))?;
            let cbs = [self.cmd_buf];
            let si = [vk::SubmitInfo::default().command_buffers(&cbs)];
            d.queue_submit(self.gpu.queue, &si, self.fence)
                .map_err(|e| anyhow::anyhow!("queue_submit: {e:?}"))?;
            d.wait_for_fences(&[self.fence], true, u64::MAX)
                .map_err(|e| anyhow::anyhow!("wait_for_fences: {e:?}"))?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn dispatch_and_wait(
        &self,
        st: &mut VkState,
        pipeline: vk::Pipeline,
        b0: vk::Buffer,
        b1: vk::Buffer,
        b2: vk::Buffer,
        params: &MatmulParams,
        gx: u32,
        gy: u32,
        gz: u32,
        reduce_dx: Option<(vk::Buffer, u32)>,
    ) -> Result<()> {
        self.dispatch_and_wait_staged(
            st,
            pipeline,
            b0,
            b1,
            b2,
            params,
            gx,
            gy,
            gz,
            reduce_dx,
            &[],
            &[],
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn dispatch_and_wait_staged(
        &self,
        st: &mut VkState,
        pipeline: vk::Pipeline,
        b0: vk::Buffer,
        b1: vk::Buffer,
        b2: vk::Buffer,
        params: &MatmulParams,
        gx: u32,
        gy: u32,
        gz: u32,
        reduce_dx: Option<(vk::Buffer, u32)>,
        stage_in: &[(vk::Buffer, u64, vk::Buffer, u64, u64)],
        stage_out: &[(vk::Buffer, u64, vk::Buffer, u64, u64)],
    ) -> Result<()> {
        let d = &self.gpu.device;
        self.update_main_desc(st, b0, b1, b2);
        if let Some((dx_buf, _)) = reduce_dx {
            self.update_reduce_desc(st, b2, dx_buf);
        }

        let push_bytes = unsafe {
            std::slice::from_raw_parts(
                params as *const MatmulParams as *const u8,
                std::mem::size_of::<MatmulParams>(),
            )
        };
        unsafe {
            d.reset_command_buffer(self.cmd_buf, vk::CommandBufferResetFlags::empty())
                .map_err(|e| anyhow::anyhow!("reset_command_buffer: {e:?}"))?;
            d.begin_command_buffer(
                self.cmd_buf,
                &vk::CommandBufferBeginInfo::default()
                    .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
            )
            .map_err(|e| anyhow::anyhow!("begin_command_buffer: {e:?}"))?;
            self.cmd_copy_and_barrier_to_compute(stage_in);
            d.cmd_bind_pipeline(self.cmd_buf, vk::PipelineBindPoint::COMPUTE, pipeline);
            d.cmd_bind_descriptor_sets(
                self.cmd_buf,
                vk::PipelineBindPoint::COMPUTE,
                self.pipe_layout,
                0,
                &[self.desc_set],
                &[],
            );
            d.cmd_push_constants(
                self.cmd_buf,
                self.pipe_layout,
                vk::ShaderStageFlags::COMPUTE,
                0,
                push_bytes,
            );
            d.cmd_dispatch(self.cmd_buf, gx, gy, gz);
            if let Some((_, n_elems)) = reduce_dx {
                let mid = [vk::MemoryBarrier::default()
                    .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                    .dst_access_mask(vk::AccessFlags::SHADER_READ)];
                d.cmd_pipeline_barrier(
                    self.cmd_buf,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::DependencyFlags::empty(),
                    &mid,
                    &[],
                    &[],
                );
                let rp = ReduceParams {
                    n_elems,
                    split_k: params.split_k,
                };
                let rp_bytes = std::slice::from_raw_parts(
                    &rp as *const ReduceParams as *const u8,
                    std::mem::size_of::<ReduceParams>(),
                );
                d.cmd_bind_pipeline(
                    self.cmd_buf,
                    vk::PipelineBindPoint::COMPUTE,
                    self.pipe_mm_dx_reduce,
                );
                d.cmd_bind_descriptor_sets(
                    self.cmd_buf,
                    vk::PipelineBindPoint::COMPUTE,
                    self.pipe_layout_reduce,
                    0,
                    &[self.desc_set_reduce],
                    &[],
                );
                d.cmd_push_constants(
                    self.cmd_buf,
                    self.pipe_layout_reduce,
                    vk::ShaderStageFlags::COMPUTE,
                    0,
                    rp_bytes,
                );
                d.cmd_dispatch(self.cmd_buf, n_elems.div_ceil(256), 1, 1);
            }
            self.cmd_barrier_and_copy_to_host(stage_out);
            d.end_command_buffer(self.cmd_buf)
                .map_err(|e| anyhow::anyhow!("end_command_buffer: {e:?}"))?;
            d.reset_fences(&[self.fence])
                .map_err(|e| anyhow::anyhow!("reset_fences: {e:?}"))?;
            let cbs = [self.cmd_buf];
            let si = [vk::SubmitInfo::default().command_buffers(&cbs)];
            d.queue_submit(self.gpu.queue, &si, self.fence)
                .map_err(|e| anyhow::anyhow!("queue_submit: {e:?}"))?;
            d.wait_for_fences(&[self.fence], true, u64::MAX)
                .map_err(|e| anyhow::anyhow!("wait_for_fences: {e:?}"))?;
        }
        Ok(())
    }

    fn release_if_transient(&self, st: &mut VkState, transient: bool, key: (usize, usize)) {
        if transient {
            if let Some(entry) = st.weights.remove(&key) {
                st.owned_weight_bytes = st.owned_weight_bytes.saturating_sub(entry.bytes);
                entry.destroy(&self.gpu.device);
                st.last_bound = None;
            }
        }
    }

    /// Compute `y = x @ W^T` where `x` is `[t, in_dim]`, `w_bf16` is `[out_dim, in_dim]`.
    pub fn matmul_t(
        &self,
        x: &[f64],
        w_bf16: &[u16],
        t: usize,
        out_dim: usize,
        in_dim: usize,
    ) -> Result<Vec<f64>> {
        if t == 0 || out_dim == 0 {
            return Ok(vec![0.0; t * out_dim]);
        }
        if in_dim == 0 {
            return Ok(vec![0.0; t * out_dim]);
        }
        let n_w = out_dim.checked_mul(in_dim).ok_or_else(|| anyhow::anyhow!("weight shape overflow"))?;
        if w_bf16.len() < n_w {
            bail!("w_bf16 len ({}) < out_dim*in_dim ({n_w})", w_bf16.len());
        }
        if x.len() != t * in_dim {
            bail!("x len ({}) != t*in_dim ({})", x.len(), t * in_dim);
        }
        let t_total = Instant::now();
        let bytes_x = t * in_dim * 4;
        let bytes_y = t * out_dim * 4;
        let mut st = self.state.borrow_mut();
        let (bx, bw, w_elem_offset, by, transient, key) =
            self.ensure_weight_and_scratch(&mut st, w_bf16, bytes_x, bytes_y)?;
        if (w_elem_offset as usize).saturating_add(n_w) > u32::MAX as usize {
            self.release_if_transient(&mut st, transient, key);
            bail!("weight index range exceeds u32 addressing");
        }
        let t_cvt = Instant::now();
        copy_f64_to_f32(x, st.scratch_in.as_ref().unwrap().ptr as *mut f32);
        st.counters.cvt_ms += t_cvt.elapsed().as_secs_f64() * 1e3;
        std::sync::atomic::fence(std::sync::atomic::Ordering::Release);

        let (pipe, gx, gy) = self.select_mm_t_pipe_for(t, out_dim, in_dim, w_elem_offset)?;
        let params = MatmulParams {
            t: t as u32,
            out_dim: out_dim as u32,
            in_dim: in_dim as u32,
            w_elem_offset,
            split_k: 1,
        };
        let res = if self.is_discrete_vram() {
            let dbx = self.ensure_dev_buf(&mut st.dev_in, bytes_x)?;
            let dby = self.ensure_dev_buf(&mut st.dev_out, bytes_y)?;
            self.dispatch_and_wait_staged(
                &mut st,
                pipe,
                dbx,
                bw,
                dby,
                &params,
                gx,
                gy,
                1,
                None,
                &[(bx, 0, dbx, 0, bytes_x as u64)],
                &[(dby, 0, by, 0, bytes_y as u64)],
            )
        } else {
            self.dispatch_and_wait(&mut st, pipe, bx, bw, by, &params, gx, gy, 1, None)
        };
        st.counters.dispatches += 1;
        let out = res.map(|()| {
            let t_cvt2 = Instant::now();
            let ptr = st.scratch_out.as_ref().unwrap().ptr as *const f32;
            let v = copy_f32_to_f64_vec(ptr, t * out_dim);
            st.counters.cvt_ms += t_cvt2.elapsed().as_secs_f64() * 1e3;
            v
        });
        st.counters.mm_fwd_ms += t_total.elapsed().as_secs_f64() * 1e3;
        self.release_if_transient(&mut st, transient, key);
        out
    }

    /// Run `1..=4` forward projections sharing the exact same input `x` (`[t, in_dim]`) inside
    /// ONE command buffer submission and fence wait (e.g. `q, k, v, gate` or `ff_gate, ff_up`).
    pub fn matmul_t_multi(
        &self,
        x: &[f64],
        jobs: &[(&[u16], usize)],
        t: usize,
        in_dim: usize,
    ) -> Result<Vec<Vec<f64>>> {
        if jobs.is_empty() {
            return Ok(Vec::new());
        }
        if jobs.len() == 1 {
            let (w, out_dim) = jobs[0];
            return Ok(vec![self.matmul_t(x, w, t, out_dim, in_dim)?]);
        }
        if jobs.len() > 4 || t == 0 || in_dim == 0 || jobs.iter().any(|&(_, o)| o == 0) {
            return jobs
                .iter()
                .map(|&(w, out_dim)| self.matmul_t(x, w, t, out_dim, in_dim))
                .collect();
        }
        if x.len() != t * in_dim {
            bail!("matmul_t_multi x len ({}) != t*in_dim ({})", x.len(), t * in_dim);
        }
        let cap = *self.cache_cap_bytes.borrow();
        let non_res_bytes: usize = {
            let st_r = self.state.borrow();
            jobs.iter().fold(0usize, |acc, &(w, out_dim)| {
                let key = (w.as_ptr() as usize, w.len());
                if st_r.resident.contains_key(&key) {
                    acc
                } else {
                    acc.saturating_add(out_dim.saturating_mul(in_dim).saturating_mul(2).next_multiple_of(16))
                }
            })
        };
        if non_res_bytes > cap {
            return jobs
                .iter()
                .map(|&(w, out_dim)| self.matmul_t(x, w, t, out_dim, in_dim))
                .collect();
        }

        let t_total = Instant::now();
        let bytes_x = t * in_dim * 4;
        let mut st = self.state.borrow_mut();
        let bx = Self::ensure_scratch_slot(&self.gpu, &mut st.scratch_in, bytes_x)?.buf;
        let mut resolved: Vec<(vk::Buffer, u32, usize, vk::Buffer, vk::Pipeline, u32, u32)> =
            Vec::with_capacity(jobs.len());
        let mut transient_keys: Vec<(usize, usize)> = Vec::new();
        for (ji, &(w_bf16, out_dim)) in jobs.iter().enumerate() {
            let n_w = out_dim.checked_mul(in_dim).ok_or_else(|| anyhow::anyhow!("weight shape overflow"))?;
            if w_bf16.len() < n_w {
                for k in transient_keys {
                    self.release_if_transient(&mut st, true, k);
                }
                bail!("w_bf16 len ({}) < out_dim*in_dim ({n_w})", w_bf16.len());
            }
            let (bw, w_off, transient, key) = self.resolve_weight(&mut st, w_bf16)?;
            if transient {
                transient_keys.push(key);
            }
            if (w_off as usize).saturating_add(n_w) > u32::MAX as usize {
                for k in transient_keys {
                    self.release_if_transient(&mut st, true, k);
                }
                bail!("weight index range exceeds u32 addressing");
            }
            let bytes_y = t * out_dim * 4;
            let by = if ji == 0 {
                Self::ensure_scratch_slot(&self.gpu, &mut st.scratch_out, bytes_y)?.buf
            } else {
                Self::ensure_scratch_slot(&self.gpu, &mut st.scratch_multi_out[ji - 1], bytes_y)?.buf
            };
            let (pipe, gx, gy) = self.select_mm_t_pipe_for(t, out_dim, in_dim, w_off)?;
            resolved.push((bw, w_off, out_dim, by, pipe, gx, gy));
        }

        let t_cvt = Instant::now();
        copy_f64_to_f32(x, st.scratch_in.as_ref().unwrap().ptr as *mut f32);
        st.counters.cvt_ms += t_cvt.elapsed().as_secs_f64() * 1e3;
        std::sync::atomic::fence(std::sync::atomic::Ordering::Release);

        let discrete = self.is_discrete_vram();
        let dbx = if discrete {
            self.ensure_dev_buf(&mut st.dev_in, bytes_x)?
        } else {
            bx
        };
        let mut stage_out_copies: Vec<(vk::Buffer, u64, vk::Buffer, u64, u64)> = Vec::new();
        let d = &self.gpu.device;
        for (ji, &(bw, _, out_dim, by, _, _, _)) in resolved.iter().enumerate() {
            let comp_by = if discrete {
                let bytes_y = t * out_dim * 4;
                let dby = if ji == 0 {
                    self.ensure_dev_buf(&mut st.dev_out, bytes_y)?
                } else {
                    self.ensure_dev_buf(&mut st.dev_multi_out[ji - 1], bytes_y)?
                };
                stage_out_copies.push((dby, 0, by, 0, bytes_y as u64));
                dby
            } else {
                by
            };
            update_storage_desc_set(d, self.desc_sets_multi[ji], &[dbx, bw, comp_by]);
        }

        let res = (|| -> Result<()> {
            unsafe {
                d.reset_command_buffer(self.cmd_buf, vk::CommandBufferResetFlags::empty())
                    .map_err(|e| anyhow::anyhow!("reset_command_buffer: {e:?}"))?;
                d.begin_command_buffer(
                    self.cmd_buf,
                    &vk::CommandBufferBeginInfo::default()
                        .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
                )
                .map_err(|e| anyhow::anyhow!("begin_command_buffer: {e:?}"))?;
                if discrete {
                    self.cmd_copy_and_barrier_to_compute(&[(bx, 0, dbx, 0, bytes_x as u64)]);
                }
                for (ji, &(_, w_off, out_dim, _, pipe, gx, gy)) in resolved.iter().enumerate() {
                    let params = MatmulParams {
                        t: t as u32,
                        out_dim: out_dim as u32,
                        in_dim: in_dim as u32,
                        w_elem_offset: w_off,
                        split_k: 1,
                    };
                    let pb = std::slice::from_raw_parts(
                        &params as *const MatmulParams as *const u8,
                        std::mem::size_of::<MatmulParams>(),
                    );
                    d.cmd_bind_pipeline(self.cmd_buf, vk::PipelineBindPoint::COMPUTE, pipe);
                    d.cmd_bind_descriptor_sets(
                        self.cmd_buf,
                        vk::PipelineBindPoint::COMPUTE,
                        self.pipe_layout,
                        0,
                        &[self.desc_sets_multi[ji]],
                        &[],
                    );
                    d.cmd_push_constants(
                        self.cmd_buf,
                        self.pipe_layout,
                        vk::ShaderStageFlags::COMPUTE,
                        0,
                        pb,
                    );
                    d.cmd_dispatch(self.cmd_buf, gx, gy, 1);
                }
                self.cmd_barrier_and_copy_to_host(&stage_out_copies);
            }
            self.submit_and_wait_cmd()
        })();
        st.counters.dispatches += 1;

        let out = res.map(|()| {
            let t_cvt2 = Instant::now();
            let mut outs = Vec::with_capacity(jobs.len());
            for (ji, &(_, out_dim)) in jobs.iter().enumerate() {
                let ptr = if ji == 0 {
                    st.scratch_out.as_ref().unwrap().ptr as *const f32
                } else {
                    st.scratch_multi_out[ji - 1].as_ref().unwrap().ptr as *const f32
                };
                outs.push(copy_f32_to_f64_vec(ptr, t * out_dim));
            }
            st.counters.cvt_ms += t_cvt2.elapsed().as_secs_f64() * 1e3;
            outs
        });
        st.counters.mm_fwd_ms += t_total.elapsed().as_secs_f64() * 1e3;
        for k in transient_keys {
            self.release_if_transient(&mut st, true, k);
        }
        out
    }

    /// Accumulate `dx += dy @ W` where `dy` is `[t, out_dim]`, `w_bf16` is `[out_dim, in_dim]`.
    pub fn matmul_add_dx(
        &self,
        dy: &[f64],
        w_bf16: &[u16],
        t: usize,
        out_dim: usize,
        in_dim: usize,
        dx: &mut [f64],
    ) -> Result<()> {
        if t == 0 || in_dim == 0 || out_dim == 0 {
            return Ok(());
        }
        let n_w = out_dim.checked_mul(in_dim).ok_or_else(|| anyhow::anyhow!("weight shape overflow"))?;
        if w_bf16.len() < n_w {
            bail!("w_bf16 len ({}) < out_dim*in_dim ({n_w})", w_bf16.len());
        }
        if dy.len() != t * out_dim {
            bail!("dy len ({}) != t*out_dim ({})", dy.len(), t * out_dim);
        }
        if dx.len() != t * in_dim {
            bail!("dx len ({}) != t*in_dim ({})", dx.len(), t * in_dim);
        }
        let t_total = Instant::now();
        let bytes_dy = t * out_dim * 4;
        let bytes_dx = t * in_dim * 4;
        let mut st = self.state.borrow_mut();
        let (bdy, bw, w_elem_offset, bdx, transient, key) =
            self.ensure_weight_and_scratch(&mut st, w_bf16, bytes_dy, bytes_dx)?;
        if (w_elem_offset as usize).saturating_add(n_w) > u32::MAX as usize {
            self.release_if_transient(&mut st, transient, key);
            bail!("weight index range exceeds u32 addressing");
        }
        let t_cvt = Instant::now();
        copy_f64_to_f32(dy, st.scratch_in.as_ref().unwrap().ptr as *mut f32);
        copy_f64_to_f32(dx, st.scratch_out.as_ref().unwrap().ptr as *mut f32);
        st.counters.cvt_ms += t_cvt.elapsed().as_secs_f64() * 1e3;
        std::sync::atomic::fence(std::sync::atomic::Ordering::Release);

        let split_k = self.choose_dx_split_k(t, out_dim, in_dim, w_elem_offset);
        let (pipe, gx, gy) = self.select_mm_dx_pipe_for(t, in_dim, w_elem_offset)?;
        let params = MatmulParams {
            t: t as u32,
            out_dim: out_dim as u32,
            in_dim: in_dim as u32,
            w_elem_offset,
            split_k,
        };
        let discrete = self.is_discrete_vram();
        let (comp_bdy, comp_bdx) = if discrete {
            (
                self.ensure_dev_buf(&mut st.dev_in, bytes_dy)?,
                self.ensure_dev_buf(&mut st.dev_out, bytes_dx)?,
            )
        } else {
            (bdy, bdx)
        };
        let (out_buf, reduce_dx) = if split_k > 1 {
            let p_bytes = (split_k as usize) * bytes_dx;
            let p_buf = match self.ensure_partials(&mut st, p_bytes) {
                Ok(b) => b,
                Err(e) => {
                    self.release_if_transient(&mut st, transient, key);
                    return Err(e);
                }
            };
            (p_buf, Some((comp_bdx, (t * in_dim) as u32)))
        } else {
            (comp_bdx, None)
        };
        let res = if discrete {
            self.dispatch_and_wait_staged(
                &mut st,
                pipe,
                comp_bdy,
                bw,
                out_buf,
                &params,
                gx,
                gy,
                split_k,
                reduce_dx,
                &[
                    (bdy, 0, comp_bdy, 0, bytes_dy as u64),
                    (bdx, 0, comp_bdx, 0, bytes_dx as u64),
                ],
                &[(comp_bdx, 0, bdx, 0, bytes_dx as u64)],
            )
        } else {
            self.dispatch_and_wait(&mut st, pipe, bdy, bw, out_buf, &params, gx, gy, split_k, reduce_dx)
        };
        st.counters.dispatches += 1;
        if res.is_ok() {
            let t_cvt2 = Instant::now();
            let ptr = st.scratch_out.as_ref().unwrap().ptr as *const f32;
            copy_f32_to_f64(ptr, dx);
            st.counters.cvt_ms += t_cvt2.elapsed().as_secs_f64() * 1e3;
        }
        st.counters.mm_bwd_ms += t_total.elapsed().as_secs_f64() * 1e3;
        self.release_if_transient(&mut st, transient, key);
        res
    }

    /// Accumulate `1..=4` backward projections `dx += sum_i dy_i @ W_i` sharing the exact same `dx`
    /// (`[t, in_dim]`) inside ONE command buffer submission and fence wait. When
    /// `add_to_existing` is `false`, `dx` is overwritten with the GPU sum (avoiding an extra
    /// `f64 -> f32` upload of zeros).
    pub fn matmul_add_dx_multi(
        &self,
        jobs: &[(&[f64], &[u16], usize)],
        t: usize,
        in_dim: usize,
        dx: &mut [f64],
        add_to_existing: bool,
    ) -> Result<()> {
        if jobs.is_empty() || t == 0 || in_dim == 0 {
            return Ok(());
        }
        if jobs.len() == 1 {
            let (dy, w, out_dim) = jobs[0];
            if !add_to_existing {
                dx.fill(0.0);
            }
            return self.matmul_add_dx(dy, w, t, out_dim, in_dim, dx);
        }
        if jobs.len() > 4 || jobs.iter().any(|&(_, _, o)| o == 0) {
            if !add_to_existing {
                dx.fill(0.0);
            }
            for &(dy, w, out_dim) in jobs {
                self.matmul_add_dx(dy, w, t, out_dim, in_dim, dx)?;
            }
            return Ok(());
        }
        if dx.len() != t * in_dim {
            bail!("matmul_add_dx_multi dx len ({}) != t*in_dim ({})", dx.len(), t * in_dim);
        }
        let cap = *self.cache_cap_bytes.borrow();
        let non_res_bytes: usize = {
            let st_r = self.state.borrow();
            jobs.iter().fold(0usize, |acc, &(_, w, out_dim)| {
                let key = (w.as_ptr() as usize, w.len());
                if st_r.resident.contains_key(&key) {
                    acc
                } else {
                    acc.saturating_add(out_dim.saturating_mul(in_dim).saturating_mul(2).next_multiple_of(16))
                }
            })
        };
        if non_res_bytes > cap {
            if !add_to_existing {
                dx.fill(0.0);
            }
            for &(dy, w, out_dim) in jobs {
                self.matmul_add_dx(dy, w, t, out_dim, in_dim, dx)?;
            }
            return Ok(());
        }

        let t_total = Instant::now();
        let bytes_dx = t * in_dim * 4;
        let mut st = self.state.borrow_mut();
        let bdx = Self::ensure_scratch_slot(&self.gpu, &mut st.scratch_out, bytes_dx)?.buf;
        let mut max_p_bytes = 0usize;
        let mut resolved: Vec<(vk::Buffer, vk::Buffer, u32, usize, vk::Pipeline, u32, u32, u32)> =
            Vec::with_capacity(jobs.len());
        let mut transient_keys: Vec<(usize, usize)> = Vec::new();
        for (ji, &(dy, w_bf16, out_dim)) in jobs.iter().enumerate() {
            if dy.len() != t * out_dim {
                for k in transient_keys {
                    self.release_if_transient(&mut st, true, k);
                }
                bail!("dy len ({}) != t*out_dim ({})", dy.len(), t * out_dim);
            }
            let n_w = out_dim.checked_mul(in_dim).ok_or_else(|| anyhow::anyhow!("weight shape overflow"))?;
            if w_bf16.len() < n_w {
                for k in transient_keys {
                    self.release_if_transient(&mut st, true, k);
                }
                bail!("w_bf16 len ({}) < out_dim*in_dim ({n_w})", w_bf16.len());
            }
            let (bw, w_off, transient, key) = self.resolve_weight(&mut st, w_bf16)?;
            if transient {
                transient_keys.push(key);
            }
            if (w_off as usize).saturating_add(n_w) > u32::MAX as usize {
                for k in transient_keys {
                    self.release_if_transient(&mut st, true, k);
                }
                bail!("weight index range exceeds u32 addressing");
            }
            let bytes_dy = t * out_dim * 4;
            let bdy = if ji == 0 {
                Self::ensure_scratch_slot(&self.gpu, &mut st.scratch_in, bytes_dy)?.buf
            } else {
                Self::ensure_scratch_slot(&self.gpu, &mut st.scratch_multi_in[ji - 1], bytes_dy)?.buf
            };
            let split_k = self.choose_dx_split_k(t, out_dim, in_dim, w_off);
            if split_k > 1 {
                max_p_bytes = max_p_bytes.max((split_k as usize) * bytes_dx);
            }
            let (pipe, gx, gy) = self.select_mm_dx_pipe_for(t, in_dim, w_off)?;
            resolved.push((bdy, bw, w_off, out_dim, pipe, gx, gy, split_k));
        }
        let p_buf = if max_p_bytes > 0 {
            self.ensure_partials(&mut st, max_p_bytes)?
        } else {
            vk::Buffer::null()
        };

        let t_cvt = Instant::now();
        for (ji, &(dy, _, _)) in jobs.iter().enumerate() {
            let dst_ptr = if ji == 0 {
                st.scratch_in.as_ref().unwrap().ptr as *mut f32
            } else {
                st.scratch_multi_in[ji - 1].as_ref().unwrap().ptr as *mut f32
            };
            copy_f64_to_f32(dy, dst_ptr);
        }
        let discrete = self.is_discrete_vram();
        let dx_ptr = st.scratch_out.as_ref().unwrap().ptr;
        if add_to_existing {
            copy_f64_to_f32(dx, dx_ptr as *mut f32);
        } else if !discrete {
            unsafe { std::ptr::write_bytes(dx_ptr, 0, bytes_dx) };
        }
        st.counters.cvt_ms += t_cvt.elapsed().as_secs_f64() * 1e3;
        std::sync::atomic::fence(std::sync::atomic::Ordering::Release);

        let comp_bdx = if discrete {
            self.ensure_dev_buf(&mut st.dev_out, bytes_dx)?
        } else {
            bdx
        };
        let mut stage_in_copies: Vec<(vk::Buffer, u64, vk::Buffer, u64, u64)> = Vec::new();
        let d = &self.gpu.device;
        for (ji, &(bdy, bw, _, out_dim, _, _, _, split_k)) in resolved.iter().enumerate() {
            let comp_bdy = if discrete {
                let bytes_dy = t * out_dim * 4;
                let db = if ji == 0 {
                    self.ensure_dev_buf(&mut st.dev_in, bytes_dy)?
                } else {
                    self.ensure_dev_buf(&mut st.dev_multi_in[ji - 1], bytes_dy)?
                };
                stage_in_copies.push((bdy, 0, db, 0, bytes_dy as u64));
                db
            } else {
                bdy
            };
            let out_b = if split_k > 1 { p_buf } else { comp_bdx };
            update_storage_desc_set(d, self.desc_sets_multi[ji], &[comp_bdy, bw, out_b]);
            if split_k > 1 {
                update_storage_desc_set(d, self.desc_sets_reduce_multi[ji], &[p_buf, comp_bdx]);
            }
        }
        if discrete && add_to_existing {
            stage_in_copies.push((bdx, 0, comp_bdx, 0, bytes_dx as u64));
        }
        let stage_out_copies = if discrete {
            vec![(comp_bdx, 0, bdx, 0, bytes_dx as u64)]
        } else {
            Vec::new()
        };

        let n_elems = (t * in_dim) as u32;
        let res = (|| -> Result<()> {
            unsafe {
                d.reset_command_buffer(self.cmd_buf, vk::CommandBufferResetFlags::empty())
                    .map_err(|e| anyhow::anyhow!("reset_command_buffer: {e:?}"))?;
                d.begin_command_buffer(
                    self.cmd_buf,
                    &vk::CommandBufferBeginInfo::default()
                        .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
                )
                .map_err(|e| anyhow::anyhow!("begin_command_buffer: {e:?}"))?;
                if discrete {
                    if !add_to_existing {
                        d.cmd_fill_buffer(
                            self.cmd_buf,
                            comp_bdx,
                            0,
                            (bytes_dx.next_multiple_of(4)) as u64,
                            0,
                        );
                    }
                    self.cmd_copy_and_barrier_to_compute(&stage_in_copies);
                }
                let mid = [vk::MemoryBarrier::default()
                    .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                    .dst_access_mask(vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE)];
                for (ji, &(_, _, w_off, out_dim, pipe, gx, gy, split_k)) in
                    resolved.iter().enumerate()
                {
                    if ji > 0 {
                        d.cmd_pipeline_barrier(
                            self.cmd_buf,
                            vk::PipelineStageFlags::COMPUTE_SHADER,
                            vk::PipelineStageFlags::COMPUTE_SHADER,
                            vk::DependencyFlags::empty(),
                            &mid,
                            &[],
                            &[],
                        );
                    }
                    let params = MatmulParams {
                        t: t as u32,
                        out_dim: out_dim as u32,
                        in_dim: in_dim as u32,
                        w_elem_offset: w_off,
                        split_k,
                    };
                    let pb = std::slice::from_raw_parts(
                        &params as *const MatmulParams as *const u8,
                        std::mem::size_of::<MatmulParams>(),
                    );
                    d.cmd_bind_pipeline(self.cmd_buf, vk::PipelineBindPoint::COMPUTE, pipe);
                    d.cmd_bind_descriptor_sets(
                        self.cmd_buf,
                        vk::PipelineBindPoint::COMPUTE,
                        self.pipe_layout,
                        0,
                        &[self.desc_sets_multi[ji]],
                        &[],
                    );
                    d.cmd_push_constants(
                        self.cmd_buf,
                        self.pipe_layout,
                        vk::ShaderStageFlags::COMPUTE,
                        0,
                        pb,
                    );
                    d.cmd_dispatch(self.cmd_buf, gx, gy, split_k);
                    if split_k > 1 {
                        d.cmd_pipeline_barrier(
                            self.cmd_buf,
                            vk::PipelineStageFlags::COMPUTE_SHADER,
                            vk::PipelineStageFlags::COMPUTE_SHADER,
                            vk::DependencyFlags::empty(),
                            &mid,
                            &[],
                            &[],
                        );
                        let rp = ReduceParams { n_elems, split_k };
                        let rpb = std::slice::from_raw_parts(
                            &rp as *const ReduceParams as *const u8,
                            std::mem::size_of::<ReduceParams>(),
                        );
                        d.cmd_bind_pipeline(
                            self.cmd_buf,
                            vk::PipelineBindPoint::COMPUTE,
                            self.pipe_mm_dx_reduce,
                        );
                        d.cmd_bind_descriptor_sets(
                            self.cmd_buf,
                            vk::PipelineBindPoint::COMPUTE,
                            self.pipe_layout_reduce,
                            0,
                            &[self.desc_sets_reduce_multi[ji]],
                            &[],
                        );
                        d.cmd_push_constants(
                            self.cmd_buf,
                            self.pipe_layout_reduce,
                            vk::ShaderStageFlags::COMPUTE,
                            0,
                            rpb,
                        );
                        d.cmd_dispatch(self.cmd_buf, n_elems.div_ceil(256), 1, 1);
                    }
                }
                self.cmd_barrier_and_copy_to_host(&stage_out_copies);
            }
            self.submit_and_wait_cmd()
        })();
        st.counters.dispatches += 1;
        if res.is_ok() {
            let t_cvt2 = Instant::now();
            let ptr = st.scratch_out.as_ref().unwrap().ptr as *const f32;
            copy_f32_to_f64(ptr, dx);
            st.counters.cvt_ms += t_cvt2.elapsed().as_secs_f64() * 1e3;
        }
        st.counters.mm_bwd_ms += t_total.elapsed().as_secs_f64() * 1e3;
        for k in transient_keys {
            self.release_if_transient(&mut st, true, k);
        }
        res
    }

    /// Run `lm_head` projection + in-place scaling/softcap + per-row lowest-index argmax in ONE
    /// GPU command buffer, keeping softcapped `[t, vocab]` f32 logits resident on GPU and reading
    /// back only `t` `u32` draft token IDs.
    #[allow(clippy::too_many_arguments)]
    pub fn head_forward_softcap_argmax(
        &self,
        x: &[f64],
        w_bf16: &[u16],
        t: usize,
        vocab: usize,
        in_dim: usize,
        output_multiplier: f64,
        cap: f64,
    ) -> Result<GlimmerVkHeadLogits> {
        if t == 0 || vocab == 0 || in_dim == 0 {
            bail!("head_forward_softcap_argmax requires non-zero t={t}, vocab={vocab}, in_dim={in_dim}");
        }
        let n_w = vocab.checked_mul(in_dim).ok_or_else(|| anyhow::anyhow!("lm_head overflow"))?;
        if w_bf16.len() < n_w {
            bail!("lm_head len ({}) < vocab*in_dim ({n_w})", w_bf16.len());
        }
        if x.len() != t * in_dim {
            bail!("x len ({}) != t*in_dim ({})", x.len(), t * in_dim);
        }
        let bytes_x = t * in_dim * 4;
        let bytes_logits = t.checked_mul(vocab).and_then(|n| n.checked_mul(4))
            .ok_or_else(|| anyhow::anyhow!("head logits byte size overflow"))?;
        let prefer_dev = [
            vk::MemoryPropertyFlags::DEVICE_LOCAL
                | vk::MemoryPropertyFlags::HOST_VISIBLE
                | vk::MemoryPropertyFlags::HOST_COHERENT,
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
        ];
        let prefer_host = [
            vk::MemoryPropertyFlags::HOST_VISIBLE
                | vk::MemoryPropertyFlags::HOST_COHERENT
                | vk::MemoryPropertyFlags::HOST_CACHED,
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
        ];

        let t_total = Instant::now();
        let mut st = self.state.borrow_mut();
        let (bx, bw, w_elem_offset, _, transient, key) =
            self.ensure_weight_and_scratch(&mut st, w_bf16, bytes_x, 0)?;
        if (w_elem_offset as usize).saturating_add(n_w) > u32::MAX as usize {
            self.release_if_transient(&mut st, transient, key);
            bail!("lm_head index range exceeds u32 addressing");
        }
        let discrete = self.is_discrete_vram();
        let logits_buf = if discrete {
            self.ensure_dev_buf(&mut st.head.logits, bytes_logits)?
        } else {
            ensure_head_buf(&self.gpu, &mut st.head.logits, bytes_logits, &prefer_dev)?.buf
        };
        let argmax_buf = ensure_head_buf(&self.gpu, &mut st.head.argmax, t * 4, &prefer_host)?.buf;
        let comp_bx = if discrete {
            self.ensure_dev_buf(&mut st.dev_in, bytes_x)?
        } else {
            bx
        };

        let t_cvt = Instant::now();
        copy_f64_to_f32(x, st.scratch_in.as_ref().unwrap().ptr as *mut f32);
        st.counters.cvt_ms += t_cvt.elapsed().as_secs_f64() * 1e3;
        std::sync::atomic::fence(std::sync::atomic::Ordering::Release);

        let (pipe_mm, gx_mm, gy_mm) = self.select_mm_t_pipe_for(t, vocab, in_dim, w_elem_offset)?;
        st.counters.last_t = t;
        st.counters.cm_active = self.pipe_mm_t_cm_m32 != vk::Pipeline::null();
        let mm_params = MatmulParams {
            t: t as u32,
            out_dim: vocab as u32,
            in_dim: in_dim as u32,
            w_elem_offset,
            split_k: 1,
        };
        let sc_params = HeadSoftcapParams {
            t: t as u32,
            vocab: vocab as u32,
            output_multiplier: output_multiplier as f32,
            cap: cap as f32,
        };

        self.update_main_desc(&mut st, comp_bx, bw, logits_buf);
        let d = &self.gpu.device;
        update_storage_desc_set(d, self.desc_set_head_softcap, &[logits_buf, argmax_buf]);

        let res = (|| -> Result<()> {
            unsafe {
                let mm_bytes = std::slice::from_raw_parts(
                    &mm_params as *const MatmulParams as *const u8,
                    std::mem::size_of::<MatmulParams>(),
                );
                let sc_bytes = std::slice::from_raw_parts(
                    &sc_params as *const HeadSoftcapParams as *const u8,
                    std::mem::size_of::<HeadSoftcapParams>(),
                );
                d.reset_command_buffer(self.cmd_buf, vk::CommandBufferResetFlags::empty())
                    .map_err(|e| anyhow::anyhow!("reset_command_buffer: {e:?}"))?;
                d.begin_command_buffer(
                    self.cmd_buf,
                    &vk::CommandBufferBeginInfo::default()
                        .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
                )
                .map_err(|e| anyhow::anyhow!("begin_command_buffer: {e:?}"))?;
                if discrete {
                    self.cmd_copy_and_barrier_to_compute(&[(bx, 0, comp_bx, 0, bytes_x as u64)]);
                }
                d.cmd_bind_pipeline(self.cmd_buf, vk::PipelineBindPoint::COMPUTE, pipe_mm);
                d.cmd_bind_descriptor_sets(
                    self.cmd_buf,
                    vk::PipelineBindPoint::COMPUTE,
                    self.pipe_layout,
                    0,
                    &[self.desc_set],
                    &[],
                );
                d.cmd_push_constants(
                    self.cmd_buf,
                    self.pipe_layout,
                    vk::ShaderStageFlags::COMPUTE,
                    0,
                    mm_bytes,
                );
                d.cmd_dispatch(self.cmd_buf, gx_mm, gy_mm, 1);

                let mid = [vk::MemoryBarrier::default()
                    .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                    .dst_access_mask(vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE)];
                d.cmd_pipeline_barrier(
                    self.cmd_buf,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::DependencyFlags::empty(),
                    &mid,
                    &[],
                    &[],
                );

                d.cmd_bind_pipeline(self.cmd_buf, vk::PipelineBindPoint::COMPUTE, self.pipe_head_softcap);
                d.cmd_bind_descriptor_sets(
                    self.cmd_buf,
                    vk::PipelineBindPoint::COMPUTE,
                    self.pipe_layout_head_softcap,
                    0,
                    &[self.desc_set_head_softcap],
                    &[],
                );
                d.cmd_push_constants(
                    self.cmd_buf,
                    self.pipe_layout_head_softcap,
                    vk::ShaderStageFlags::COMPUTE,
                    0,
                    sc_bytes,
                );
                d.cmd_dispatch(self.cmd_buf, t as u32, 1, 1);

                let end_b = [vk::MemoryBarrier::default()
                    .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                    .dst_access_mask(vk::AccessFlags::HOST_READ)];
                d.cmd_pipeline_barrier(
                    self.cmd_buf,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::PipelineStageFlags::HOST,
                    vk::DependencyFlags::empty(),
                    &end_b,
                    &[],
                    &[],
                );
            }
            self.submit_and_wait_cmd()
        })();
        st.counters.dispatches += 1;

        let out = res.map(|()| {
            let ptr = st.head.argmax.as_ref().unwrap().ptr as *const u32;
            let draft_tokens = unsafe { std::slice::from_raw_parts(ptr, t) }.to_vec();
            st.head.gen = st.head.gen.wrapping_add(1);
            GlimmerVkHeadLogits {
                total_t: t,
                vocab,
                gen: st.head.gen,
                output_multiplier,
                cap,
                draft_tokens,
            }
        });
        st.counters.head_fwd_ms += t_total.elapsed().as_secs_f64() * 1e3;
        self.release_if_transient(&mut st, transient, key);
        out
    }

    /// Consume GPU-resident softcapped logits from `head_forward_softcap_argmax`, compute exact
    /// sparse-verifier SoloSpec loss (`TvCe` or `ElCe`, `HardArgmax` or `SoftDist`) on GPU, fuse
    /// softcap backward into `d_act_logits`, and run `lm_head.matmul_add_dx` on GPU — reading back
    /// only per-item scalar summaries and `d_act_h` (`[sum_n_act, in_dim]`).
    #[allow(clippy::too_many_arguments)]
    pub fn head_solospec_loss_and_dx(
        &self,
        head: &GlimmerVkHeadLogits,
        w_bf16: &[u16],
        in_dim: usize,
        item_base_rows: &[usize],
        item_active_pos: &[&[usize]],
        item_sparse_rows: &[&[&[(u32, f64)]]],
        cfg: &SoloSpecLossConfig,
    ) -> Result<(Vec<VkHeadLossSummary>, Vec<usize>, Vec<f64>)> {
        cfg.validate().map_err(|e| anyhow::anyhow!("{e}"))?;
        let n_items = item_base_rows.len();
        if item_active_pos.len() != n_items || item_sparse_rows.len() != n_items {
            bail!("head_solospec_loss_and_dx item count mismatch");
        }
        let vocab = head.vocab;
        let mut meta_u32: Vec<u32> = Vec::new();
        let mut sp_ids: Vec<u32> = Vec::new();
        let mut sp_probs: Vec<f32> = Vec::new();
        let mut act_abs_rows: Vec<usize> = Vec::new();
        let mut item_ranges: Vec<(usize, usize)> = Vec::with_capacity(n_items);
        for gi in 0..n_items {
            let act = item_active_pos[gi];
            let srows = item_sparse_rows[gi];
            if act.len() != srows.len() {
                bail!("item {gi}: active len {} != sparse_rows len {}", act.len(), srows.len());
            }
            let start = act_abs_rows.len();
            for (&pos, &entries) in act.iter().zip(srows.iter()) {
                let abs_row = item_base_rows[gi] + pos;
                if abs_row >= head.total_t {
                    bail!("active row {abs_row} >= total_t {}", head.total_t);
                }
                let (unique, argmax_p) = normalize_sparse_verifier_row(entries, vocab)
                    .map_err(|e| anyhow::anyhow!("{e}"))?;
                let sp_off = sp_ids.len() as u32;
                for (tok, prob) in &unique {
                    sp_ids.push(*tok as u32);
                    sp_probs.push(*prob as f32);
                }
                meta_u32.push(abs_row as u32);
                meta_u32.push(sp_off);
                meta_u32.push(unique.len() as u32);
                meta_u32.push(argmax_p as u32);
                act_abs_rows.push(abs_row);
            }
            item_ranges.push((start, act_abs_rows.len()));
        }

        let sum_n_act = act_abs_rows.len();
        if sum_n_act == 0 {
            let summaries = vec![
                VkHeadLossSummary {
                    loss: 0.0,
                    tv_component: 0.0,
                    ce_component: 0.0,
                    expected_length: 0.0,
                };
                n_items
            ];
            return Ok((summaries, Vec::new(), Vec::new()));
        }
        let n_w = vocab.checked_mul(in_dim).ok_or_else(|| anyhow::anyhow!("lm_head overflow"))?;
        if w_bf16.len() < n_w {
            bail!("lm_head len ({}) < vocab*in_dim ({n_w})", w_bf16.len());
        }
        let bytes_dlogits = sum_n_act
            .checked_mul(vocab)
            .and_then(|n| n.checked_mul(4))
            .ok_or_else(|| anyhow::anyhow!("head dlogits byte size overflow"))?;
        let bytes_dh = sum_n_act * in_dim * 4;
        let ce_mode_u32 = match cfg.ce_mode {
            SoloSpecCeMode::HardArgmax => 0u32,
            SoloSpecCeMode::SoftDist => 1u32,
        };
        let prefer_dev = [
            vk::MemoryPropertyFlags::DEVICE_LOCAL
                | vk::MemoryPropertyFlags::HOST_VISIBLE
                | vk::MemoryPropertyFlags::HOST_COHERENT,
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
        ];
        let prefer_host = [
            vk::MemoryPropertyFlags::HOST_VISIBLE
                | vk::MemoryPropertyFlags::HOST_COHERENT
                | vk::MemoryPropertyFlags::HOST_CACHED,
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
        ];

        let t_total = Instant::now();
        let mut st = self.state.borrow_mut();
        if head.gen != st.head.gen || st.head.logits.is_none() {
            bail!("stale or missing GPU-resident head logits handle");
        }
        let logits_buf = st.head.logits.as_ref().unwrap().buf;
        let (_, bw, w_elem_offset, bdh, transient, key) =
            self.ensure_weight_and_scratch(&mut st, w_bf16, 0, bytes_dh)?;
        if (w_elem_offset as usize).saturating_add(n_w) > u32::MAX as usize {
            self.release_if_transient(&mut st, transient, key);
            bail!("lm_head index range exceeds u32 addressing");
        }
        let discrete = self.is_discrete_vram();
        let dlogits_buf = if discrete {
            self.ensure_dev_buf(&mut st.head.dlogits, bytes_dlogits)?
        } else {
            ensure_head_buf(&self.gpu, &mut st.head.dlogits, bytes_dlogits, &prefer_dev)?.buf
        };
        let meta_buf = ensure_head_buf(&self.gpu, &mut st.head.meta, meta_u32.len() * 4, &prefer_host)?.buf;
        let sp_ids_buf = ensure_head_buf(&self.gpu, &mut st.head.sp_ids, sp_ids.len().max(1) * 4, &prefer_host)?.buf;
        let sp_probs_buf = ensure_head_buf(&self.gpu, &mut st.head.sp_probs, sp_probs.len().max(1) * 4, &prefer_host)?.buf;
        let stats_buf = ensure_head_buf(&self.gpu, &mut st.head.stats, sum_n_act * 6 * 4, &prefer_host)?.buf;
        let weights_buf = ensure_head_buf(&self.gpu, &mut st.head.weights, sum_n_act * 2 * 4, &prefer_host)?.buf;

        unsafe {
            std::ptr::copy_nonoverlapping(
                meta_u32.as_ptr(),
                st.head.meta.as_ref().unwrap().ptr as *mut u32,
                meta_u32.len(),
            );
            if !sp_ids.is_empty() {
                std::ptr::copy_nonoverlapping(
                    sp_ids.as_ptr(),
                    st.head.sp_ids.as_ref().unwrap().ptr as *mut u32,
                    sp_ids.len(),
                );
                std::ptr::copy_nonoverlapping(
                    sp_probs.as_ptr(),
                    st.head.sp_probs.as_ref().unwrap().ptr as *mut f32,
                    sp_probs.len(),
                );
            }
        }
        std::sync::atomic::fence(std::sync::atomic::Ordering::Release);

        // Pass 1: multi-WG online-softmax partial (max_v, sum_e) -> reduce + sparse TV/CE/mean_g.
        let split_v = if vocab >= 8192 { HEAD_SPLIT_V } else { 1 };
        let st_part_bytes = sum_n_act * split_v * 4;
        let part_max_buf = if discrete {
            self.ensure_dev_buf(&mut st.head.part_max, st_part_bytes)?
        } else {
            ensure_head_buf(&self.gpu, &mut st.head.part_max, st_part_bytes, &prefer_dev)?.buf
        };
        let part_sum_buf = if discrete {
            self.ensure_dev_buf(&mut st.head.part_sum, st_part_bytes)?
        } else {
            ensure_head_buf(&self.gpu, &mut st.head.part_sum, st_part_bytes, &prefer_dev)?.buf
        };

        let d = &self.gpu.device;
        update_storage_desc_set(
            d,
            self.extra.ds_head_st_part,
            &[logits_buf, meta_buf, part_max_buf, part_sum_buf],
        );
        update_storage_desc_set(
            d,
            self.extra.ds_head_st_red,
            &[logits_buf, meta_buf, sp_ids_buf, sp_probs_buf, part_max_buf, part_sum_buf, stats_buf],
        );
        let st_part_params = HeadStatsPartialParams {
            sum_n_act: sum_n_act as u32,
            vocab: vocab as u32,
            split_v: split_v as u32,
        };
        let st_red_params = HeadStatsReduceParams {
            sum_n_act: sum_n_act as u32,
            vocab: vocab as u32,
            ce_mode: ce_mode_u32,
            split_v: split_v as u32,
        };
        let stats_res = (|| -> Result<()> {
            unsafe {
                let spb = std::slice::from_raw_parts(
                    &st_part_params as *const HeadStatsPartialParams as *const u8,
                    std::mem::size_of::<HeadStatsPartialParams>(),
                );
                let srb = std::slice::from_raw_parts(
                    &st_red_params as *const HeadStatsReduceParams as *const u8,
                    std::mem::size_of::<HeadStatsReduceParams>(),
                );
                d.reset_command_buffer(self.cmd_buf, vk::CommandBufferResetFlags::empty())
                    .map_err(|e| anyhow::anyhow!("reset_command_buffer: {e:?}"))?;
                d.begin_command_buffer(
                    self.cmd_buf,
                    &vk::CommandBufferBeginInfo::default()
                        .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
                )
                .map_err(|e| anyhow::anyhow!("begin_command_buffer: {e:?}"))?;
                d.cmd_bind_pipeline(self.cmd_buf, vk::PipelineBindPoint::COMPUTE, self.extra.head_st_part.pipe);
                d.cmd_bind_descriptor_sets(
                    self.cmd_buf,
                    vk::PipelineBindPoint::COMPUTE,
                    self.extra.head_st_part.pipe_layout,
                    0,
                    &[self.extra.ds_head_st_part],
                    &[],
                );
                d.cmd_push_constants(
                    self.cmd_buf,
                    self.extra.head_st_part.pipe_layout,
                    vk::ShaderStageFlags::COMPUTE,
                    0,
                    spb,
                );
                d.cmd_dispatch(self.cmd_buf, split_v as u32, sum_n_act as u32, 1);

                let mid = [vk::MemoryBarrier::default()
                    .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                    .dst_access_mask(vk::AccessFlags::SHADER_READ)];
                d.cmd_pipeline_barrier(
                    self.cmd_buf,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::DependencyFlags::empty(),
                    &mid,
                    &[],
                    &[],
                );

                d.cmd_bind_pipeline(self.cmd_buf, vk::PipelineBindPoint::COMPUTE, self.extra.head_st_red.pipe);
                d.cmd_bind_descriptor_sets(
                    self.cmd_buf,
                    vk::PipelineBindPoint::COMPUTE,
                    self.extra.head_st_red.pipe_layout,
                    0,
                    &[self.extra.ds_head_st_red],
                    &[],
                );
                d.cmd_push_constants(
                    self.cmd_buf,
                    self.extra.head_st_red.pipe_layout,
                    vk::ShaderStageFlags::COMPUTE,
                    0,
                    srb,
                );
                d.cmd_dispatch(self.cmd_buf, sum_n_act as u32, 1, 1);

                let end_b = [vk::MemoryBarrier::default()
                    .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                    .dst_access_mask(vk::AccessFlags::HOST_READ)];
                d.cmd_pipeline_barrier(
                    self.cmd_buf,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::PipelineStageFlags::HOST,
                    vk::DependencyFlags::empty(),
                    &end_b,
                    &[],
                    &[],
                );
            }
            self.submit_and_wait_cmd()
        })();
        st.counters.dispatches += 1;
        if let Err(e) = stats_res {
            st.counters.head_bwd_ms += t_total.elapsed().as_secs_f64() * 1e3;
            self.release_if_transient(&mut st, transient, key);
            return Err(e);
        }

        let stats_slice = unsafe {
            std::slice::from_raw_parts(
                st.head.stats.as_ref().unwrap().ptr as *const f32,
                sum_n_act * 6,
            )
        };
        let mut summaries = Vec::with_capacity(n_items);
        let mut weights_f32 = vec![0.0f32; sum_n_act * 2];
        for (gi, &(s0, s1)) in item_ranges.iter().enumerate() {
            if s0 == s1 {
                summaries.push(VkHeadLossSummary {
                    loss: 0.0,
                    tv_component: 0.0,
                    ce_component: 0.0,
                    expected_length: 0.0,
                });
                continue;
            }
            let act = item_active_pos[gi];
            let mut tvs = Vec::with_capacity(s1 - s0);
            let mut ce_sum = 0.0f64;
            for (k, &pos) in act.iter().enumerate() {
                let ai = s0 + k;
                let tv = stats_slice[ai * 6] as f64;
                let ce = stats_slice[ai * 6 + 1] as f64;
                tvs.push(tv);
                ce_sum += (-cfg.gamma * pos as f64).exp() * ce;
            }
            let (expected_length, _mean_tv, tv_component, tv_weights) =
                compute_solospec_tv_weights(&tvs, act, cfg);
            let loss = cfg.lambda_tv * tv_component + cfg.lambda_ce * ce_sum;
            for (k, &pos) in act.iter().enumerate() {
                let ai = s0 + k;
                weights_f32[ai * 2] = tv_weights[k] as f32;
                weights_f32[ai * 2 + 1] = (cfg.lambda_ce * (-cfg.gamma * pos as f64).exp()) as f32;
            }
            summaries.push(VkHeadLossSummary {
                loss,
                tv_component,
                ce_component: ce_sum,
                expected_length,
            });
        }

        unsafe {
            std::ptr::copy_nonoverlapping(
                weights_f32.as_ptr(),
                st.head.weights.as_ref().unwrap().ptr as *mut f32,
                weights_f32.len(),
            );
            // Zero scratch_out when split_k == 1 since mm_dx accumulates `+=` in place.
            if !discrete {
                std::ptr::write_bytes(st.scratch_out.as_ref().unwrap().ptr, 0, bytes_dh);
            }
        }
        std::sync::atomic::fence(std::sync::atomic::Ordering::Release);

        let comp_bdh = if discrete {
            self.ensure_dev_buf(&mut st.dev_out, bytes_dh)?
        } else {
            bdh
        };
        let stage_out_dh = if discrete {
            vec![(comp_bdh, 0, bdh, 0, bytes_dh as u64)]
        } else {
            Vec::new()
        };

        // Pass 2: fused loss grad + softcap backward -> lm_head.matmul_add_dx -> read back d_act_h.
        let split_k = self.choose_dx_split_k(sum_n_act, vocab, in_dim, w_elem_offset);
        let (pipe_dx, gx_dx, gy_dx) = match self.select_mm_dx_pipe_for(sum_n_act, in_dim, w_elem_offset) {
            Ok(v) => v,
            Err(e) => {
                self.release_if_transient(&mut st, transient, key);
                return Err(e);
            }
        };
        let (dx_out_buf, reduce_dx) = if split_k > 1 {
            let p_bytes = (split_k as usize) * bytes_dh;
            let p_buf = match self.ensure_partials(&mut st, p_bytes) {
                Ok(b) => b,
                Err(e) => {
                    self.release_if_transient(&mut st, transient, key);
                    return Err(e);
                }
            };
            (p_buf, Some((comp_bdh, (sum_n_act * in_dim) as u32)))
        } else {
            (comp_bdh, None)
        };

        update_storage_desc_set(
            d,
            self.extra.ds_head_gr_dense,
            &[logits_buf, meta_buf, stats_buf, weights_buf, dlogits_buf],
        );
        update_storage_desc_set(
            d,
            self.extra.ds_head_gr_sparse,
            &[logits_buf, meta_buf, sp_ids_buf, sp_probs_buf, stats_buf, weights_buf, dlogits_buf],
        );
        self.update_main_desc(&mut st, dlogits_buf, bw, dx_out_buf);
        if let Some((final_dx, _)) = reduce_dx {
            self.update_reduce_desc(&mut st, dx_out_buf, final_dx);
        }

        let grad_dense_params = HeadGradDenseParams {
            sum_n_act: sum_n_act as u32,
            vocab: vocab as u32,
            split_v: split_v as u32,
            output_multiplier: head.output_multiplier as f32,
            cap: head.cap as f32,
        };
        let grad_params = HeadGradParams {
            sum_n_act: sum_n_act as u32,
            vocab: vocab as u32,
            ce_mode: ce_mode_u32,
            output_multiplier: head.output_multiplier as f32,
            cap: head.cap as f32,
        };
        let dx_params = MatmulParams {
            t: sum_n_act as u32,
            out_dim: vocab as u32,
            in_dim: in_dim as u32,
            w_elem_offset,
            split_k,
        };

        let pass2_res = (|| -> Result<()> {
            unsafe {
                let gdb = std::slice::from_raw_parts(
                    &grad_dense_params as *const HeadGradDenseParams as *const u8,
                    std::mem::size_of::<HeadGradDenseParams>(),
                );
                let gb = std::slice::from_raw_parts(
                    &grad_params as *const HeadGradParams as *const u8,
                    std::mem::size_of::<HeadGradParams>(),
                );
                let db = std::slice::from_raw_parts(
                    &dx_params as *const MatmulParams as *const u8,
                    std::mem::size_of::<MatmulParams>(),
                );
                d.reset_command_buffer(self.cmd_buf, vk::CommandBufferResetFlags::empty())
                    .map_err(|e| anyhow::anyhow!("reset_command_buffer: {e:?}"))?;
                d.begin_command_buffer(
                    self.cmd_buf,
                    &vk::CommandBufferBeginInfo::default()
                        .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
                )
                .map_err(|e| anyhow::anyhow!("begin_command_buffer: {e:?}"))?;
                if discrete {
                    d.cmd_fill_buffer(
                        self.cmd_buf,
                        comp_bdh,
                        0,
                        (bytes_dh.next_multiple_of(4)) as u64,
                        0,
                    );
                    let fill_b = [vk::MemoryBarrier::default()
                        .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                        .dst_access_mask(vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE)];
                    d.cmd_pipeline_barrier(
                        self.cmd_buf,
                        vk::PipelineStageFlags::TRANSFER,
                        vk::PipelineStageFlags::COMPUTE_SHADER,
                        vk::DependencyFlags::empty(),
                        &fill_b,
                        &[],
                        &[],
                    );
                }
                d.cmd_bind_pipeline(self.cmd_buf, vk::PipelineBindPoint::COMPUTE, self.extra.head_gr_dense.pipe);
                d.cmd_bind_descriptor_sets(
                    self.cmd_buf,
                    vk::PipelineBindPoint::COMPUTE,
                    self.extra.head_gr_dense.pipe_layout,
                    0,
                    &[self.extra.ds_head_gr_dense],
                    &[],
                );
                d.cmd_push_constants(
                    self.cmd_buf,
                    self.extra.head_gr_dense.pipe_layout,
                    vk::ShaderStageFlags::COMPUTE,
                    0,
                    gdb,
                );
                d.cmd_dispatch(self.cmd_buf, split_v as u32, sum_n_act as u32, 1);

                let mid = [vk::MemoryBarrier::default()
                    .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                    .dst_access_mask(vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE)];
                d.cmd_pipeline_barrier(
                    self.cmd_buf,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::DependencyFlags::empty(),
                    &mid,
                    &[],
                    &[],
                );

                d.cmd_bind_pipeline(self.cmd_buf, vk::PipelineBindPoint::COMPUTE, self.extra.head_gr_sparse.pipe);
                d.cmd_bind_descriptor_sets(
                    self.cmd_buf,
                    vk::PipelineBindPoint::COMPUTE,
                    self.extra.head_gr_sparse.pipe_layout,
                    0,
                    &[self.extra.ds_head_gr_sparse],
                    &[],
                );
                d.cmd_push_constants(
                    self.cmd_buf,
                    self.extra.head_gr_sparse.pipe_layout,
                    vk::ShaderStageFlags::COMPUTE,
                    0,
                    gb,
                );
                d.cmd_dispatch(self.cmd_buf, sum_n_act as u32, 1, 1);

                d.cmd_pipeline_barrier(
                    self.cmd_buf,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::DependencyFlags::empty(),
                    &mid,
                    &[],
                    &[],
                );

                d.cmd_bind_pipeline(self.cmd_buf, vk::PipelineBindPoint::COMPUTE, pipe_dx);
                d.cmd_bind_descriptor_sets(
                    self.cmd_buf,
                    vk::PipelineBindPoint::COMPUTE,
                    self.pipe_layout,
                    0,
                    &[self.desc_set],
                    &[],
                );
                d.cmd_push_constants(
                    self.cmd_buf,
                    self.pipe_layout,
                    vk::ShaderStageFlags::COMPUTE,
                    0,
                    db,
                );
                d.cmd_dispatch(self.cmd_buf, gx_dx, gy_dx, split_k);

                if let Some((_, n_elems)) = reduce_dx {
                    d.cmd_pipeline_barrier(
                        self.cmd_buf,
                        vk::PipelineStageFlags::COMPUTE_SHADER,
                        vk::PipelineStageFlags::COMPUTE_SHADER,
                        vk::DependencyFlags::empty(),
                        &mid,
                        &[],
                        &[],
                    );
                    let rp = ReduceParams { n_elems, split_k };
                    let rb = std::slice::from_raw_parts(
                        &rp as *const ReduceParams as *const u8,
                        std::mem::size_of::<ReduceParams>(),
                    );
                    d.cmd_bind_pipeline(self.cmd_buf, vk::PipelineBindPoint::COMPUTE, self.pipe_mm_dx_reduce);
                    d.cmd_bind_descriptor_sets(
                        self.cmd_buf,
                        vk::PipelineBindPoint::COMPUTE,
                        self.pipe_layout_reduce,
                        0,
                        &[self.desc_set_reduce],
                        &[],
                    );
                    d.cmd_push_constants(
                        self.cmd_buf,
                        self.pipe_layout_reduce,
                        vk::ShaderStageFlags::COMPUTE,
                        0,
                        rb,
                    );
                    d.cmd_dispatch(self.cmd_buf, n_elems.div_ceil(256), 1, 1);
                }

                self.cmd_barrier_and_copy_to_host(&stage_out_dh);
            }
            self.submit_and_wait_cmd()
        })();
        st.counters.dispatches += 1;

        let out = pass2_res.map(|()| {
            let t_cvt2 = Instant::now();
            let ptr = st.scratch_out.as_ref().unwrap().ptr as *const f32;
            let d_act_h = copy_f32_to_f64_vec(ptr, sum_n_act * in_dim);
            st.counters.cvt_ms += t_cvt2.elapsed().as_secs_f64() * 1e3;
            (summaries, act_abs_rows, d_act_h)
        });
        st.counters.head_bwd_ms += t_total.elapsed().as_secs_f64() * 1e3;
        self.release_if_transient(&mut st, transient, key);
        out
    }

    /// Fused 100%-GPU-resident `lm_head` forward + softcap + CE + KL(`p_ref || p_cand`) +
    /// optional softcap-backward & `lm_head.matmul_add_dx` in ONE command buffer submit.
    /// Eliminates `262,144`-vocab PCIe round-trips and CPU softmax/KL completely.
    #[allow(clippy::too_many_arguments)]
    pub fn head_ce_kl_chunk(
        &self,
        cand_sup_in: &[f64],
        ref_sup_in: Option<VkHeadRef<'_>>,
        targets: &[u32],
        w_bf16: &[u16],
        vocab: usize,
        in_dim: usize,
        output_multiplier: f64,
        cap: f64,
        kl_beta: f64,
        eff_scale: f64,
        mut d_sup_h_out: Option<&mut [f64]>,
    ) -> Result<(f64, f64)> {
        let c_len = targets.len();
        if c_len == 0 || vocab == 0 || in_dim == 0 {
            return Ok((0.0, 0.0));
        }
        let n_w = vocab.checked_mul(in_dim).ok_or_else(|| anyhow::anyhow!("lm_head overflow"))?;
        if w_bf16.len() < n_w {
            bail!("lm_head len ({}) < vocab*in_dim ({n_w})", w_bf16.len());
        }
        if cand_sup_in.len() != c_len * in_dim {
            bail!("cand_sup_in len ({}) != c_len*in_dim ({})", cand_sup_in.len(), c_len * in_dim);
        }
        if let Some(ref r) = ref_sup_in {
            let rlen = match r {
                VkHeadRef::F32(s) => s.len(),
                VkHeadRef::F64(s) => s.len(),
            };
            if rlen != c_len * in_dim {
                bail!("ref_sup_in len ({rlen}) != c_len*in_dim ({})", c_len * in_dim);
            }
        }
        if let Some(ref dout) = d_sup_h_out {
            if dout.len() != c_len * in_dim {
                bail!("d_sup_h_out len ({}) != c_len*in_dim ({})", dout.len(), c_len * in_dim);
            }
        }
        let has_ref = ref_sup_in.is_some();
        let want_grad = d_sup_h_out.is_some();
        let bytes_x = c_len * in_dim * 4;
        let bytes_logits = c_len
            .checked_mul(vocab)
            .and_then(|n| n.checked_mul(4))
            .ok_or_else(|| anyhow::anyhow!("head_ce_kl logits overflow"))?;

        let prefer_dev = [
            vk::MemoryPropertyFlags::DEVICE_LOCAL
                | vk::MemoryPropertyFlags::HOST_VISIBLE
                | vk::MemoryPropertyFlags::HOST_COHERENT,
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
        ];
        let prefer_host = [
            vk::MemoryPropertyFlags::HOST_VISIBLE
                | vk::MemoryPropertyFlags::HOST_COHERENT
                | vk::MemoryPropertyFlags::HOST_CACHED,
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
        ];

        let t_total = Instant::now();
        let discrete = self.is_discrete_vram();
        let mut st = self.state.borrow_mut();
        let (bx_cand, bw, w_elem_offset, bdh_host, transient, key) =
            self.ensure_weight_and_scratch(&mut st, w_bf16, bytes_x, if want_grad { bytes_x } else { 0 })?;
        if (w_elem_offset as usize).saturating_add(n_w) > u32::MAX as usize {
            self.release_if_transient(&mut st, transient, key);
            bail!("lm_head index range exceeds u32 addressing");
        }
        let bx_ref_host = if has_ref {
            Self::ensure_scratch_slot(&self.gpu, &mut st.scratch_multi_in[0], bytes_x)?.buf
        } else {
            vk::Buffer::null()
        };
        let (cand_logits_buf, ref_logits_buf) = if discrete {
            let cl = self.ensure_dev_buf(&mut st.head.logits, bytes_logits)?;
            let rl = if has_ref {
                self.ensure_dev_buf(&mut st.head.dlogits, bytes_logits)?
            } else {
                cl
            };
            (cl, rl)
        } else {
            let cl = ensure_head_buf(&self.gpu, &mut st.head.logits, bytes_logits, &prefer_dev)?.buf;
            let rl = if has_ref {
                ensure_head_buf(&self.gpu, &mut st.head.dlogits, bytes_logits, &prefer_dev)?.buf
            } else {
                cl
            };
            (cl, rl)
        };
        // Invalidate any prior SoloSpec logits handle since we reuse `st.head.logits`/`dlogits`.
        st.head.gen = st.head.gen.wrapping_add(1);

        let targets_buf = ensure_head_buf(&self.gpu, &mut st.head.meta, c_len * 4, &prefer_host)?.buf;
        let stats_buf = ensure_head_buf(&self.gpu, &mut st.head.stats, c_len * 2 * 4, &prefer_host)?.buf;

        let comp_cand_x = if discrete {
            self.ensure_dev_buf(&mut st.dev_in, bytes_x)?
        } else {
            bx_cand
        };
        let comp_ref_x = if has_ref {
            if discrete {
                self.ensure_dev_buf(&mut st.dev_multi_in[0], bytes_x)?
            } else {
                bx_ref_host
            }
        } else {
            vk::Buffer::null()
        };
        let comp_bdh = if want_grad {
            if discrete {
                self.ensure_dev_buf(&mut st.dev_out, bytes_x)?
            } else {
                bdh_host
            }
        } else {
            vk::Buffer::null()
        };

        let t_cvt = Instant::now();
        copy_f64_to_f32(cand_sup_in, st.scratch_in.as_ref().unwrap().ptr as *mut f32);
        if let Some(ref r) = ref_sup_in {
            let dst_r = st.scratch_multi_in[0].as_ref().unwrap().ptr as *mut f32;
            match r {
                VkHeadRef::F32(s) => unsafe {
                    std::ptr::copy_nonoverlapping(s.as_ptr(), dst_r, s.len());
                },
                VkHeadRef::F64(s) => copy_f64_to_f32(s, dst_r),
            }
        }
        unsafe {
            std::ptr::copy_nonoverlapping(
                targets.as_ptr(),
                st.head.meta.as_ref().unwrap().ptr as *mut u32,
                c_len,
            );
            if want_grad && !discrete {
                std::ptr::write_bytes(st.scratch_out.as_ref().unwrap().ptr, 0, bytes_x);
            }
        }
        st.counters.cvt_ms += t_cvt.elapsed().as_secs_f64() * 1e3;
        std::sync::atomic::fence(std::sync::atomic::Ordering::Release);

        let (pipe_mm, gx_mm, gy_mm) = self.select_mm_t_pipe_for(c_len, vocab, in_dim, w_elem_offset)?;
        let mm_params = MatmulParams {
            t: c_len as u32,
            out_dim: vocab as u32,
            in_dim: in_dim as u32,
            w_elem_offset,
            split_k: 1,
        };
        let ck_params = HeadCeKlParams {
            c_len: c_len as u32,
            vocab: vocab as u32,
            has_ref: u32::from(has_ref),
            want_grad: u32::from(want_grad),
            output_multiplier: output_multiplier as f32,
            cap: cap as f32,
            kl_beta: kl_beta as f32,
            eff_scale: eff_scale as f32,
        };

        let mut bwd_plan = None;
        if want_grad {
            let split_k = self.choose_dx_split_k(c_len, vocab, in_dim, w_elem_offset);
            let (pipe_dx, gx_dx, gy_dx) = match self.select_mm_dx_pipe_for(c_len, in_dim, w_elem_offset) {
                Ok(v) => v,
                Err(e) => {
                    self.release_if_transient(&mut st, transient, key);
                    return Err(e);
                }
            };
            let (dx_out_buf, reduce_dx) = if split_k > 1 {
                let p_bytes = (split_k as usize) * bytes_x;
                let p_buf = match self.ensure_partials(&mut st, p_bytes) {
                    Ok(b) => b,
                    Err(e) => {
                        self.release_if_transient(&mut st, transient, key);
                        return Err(e);
                    }
                };
                (p_buf, Some((comp_bdh, (c_len * in_dim) as u32)))
            } else {
                (comp_bdh, None)
            };
            bwd_plan = Some((pipe_dx, gx_dx, gy_dx, split_k, dx_out_buf, reduce_dx));
        }

        let d = &self.gpu.device;
        update_storage_desc_set(d, self.desc_sets_multi[0], &[comp_cand_x, bw, cand_logits_buf]);
        if has_ref {
            update_storage_desc_set(d, self.desc_sets_multi[1], &[comp_ref_x, bw, ref_logits_buf]);
        }
        update_storage_desc_set(
            d,
            self.extra.ds_head_ce_kl,
            &[cand_logits_buf, ref_logits_buf, targets_buf, stats_buf],
        );
        if let Some((_, _, _, _, dx_out_buf, reduce_dx)) = bwd_plan {
            update_storage_desc_set(d, self.desc_sets_multi[2], &[cand_logits_buf, bw, dx_out_buf]);
            if let Some((final_dx, _)) = reduce_dx {
                update_storage_desc_set(d, self.desc_sets_reduce_multi[2], &[dx_out_buf, final_dx]);
            }
        }

        let mut stage_in: Vec<(vk::Buffer, u64, vk::Buffer, u64, u64)> = Vec::new();
        let mut stage_out: Vec<(vk::Buffer, u64, vk::Buffer, u64, u64)> = Vec::new();
        if discrete {
            stage_in.push((bx_cand, 0, comp_cand_x, 0, bytes_x as u64));
            if has_ref {
                stage_in.push((bx_ref_host, 0, comp_ref_x, 0, bytes_x as u64));
            }
            if want_grad {
                stage_out.push((comp_bdh, 0, bdh_host, 0, bytes_x as u64));
            }
        }

        let res = (|| -> Result<()> {
            unsafe {
                let mm_bytes = std::slice::from_raw_parts(
                    &mm_params as *const MatmulParams as *const u8,
                    std::mem::size_of::<MatmulParams>(),
                );
                let ck_bytes = std::slice::from_raw_parts(
                    &ck_params as *const HeadCeKlParams as *const u8,
                    std::mem::size_of::<HeadCeKlParams>(),
                );
                d.reset_command_buffer(self.cmd_buf, vk::CommandBufferResetFlags::empty())
                    .map_err(|e| anyhow::anyhow!("reset_command_buffer(head_ce_kl): {e:?}"))?;
                d.begin_command_buffer(
                    self.cmd_buf,
                    &vk::CommandBufferBeginInfo::default()
                        .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
                )
                .map_err(|e| anyhow::anyhow!("begin_command_buffer(head_ce_kl): {e:?}"))?;
                if discrete {
                    if want_grad {
                        d.cmd_fill_buffer(
                            self.cmd_buf,
                            comp_bdh,
                            0,
                            (bytes_x.next_multiple_of(4)) as u64,
                            0,
                        );
                    }
                    self.cmd_copy_and_barrier_to_compute(&stage_in);
                }

                // 1. cand_logits = cand_sup_in @ lm_head^T
                d.cmd_bind_pipeline(self.cmd_buf, vk::PipelineBindPoint::COMPUTE, pipe_mm);
                d.cmd_bind_descriptor_sets(
                    self.cmd_buf,
                    vk::PipelineBindPoint::COMPUTE,
                    self.pipe_layout,
                    0,
                    &[self.desc_sets_multi[0]],
                    &[],
                );
                d.cmd_push_constants(
                    self.cmd_buf,
                    self.pipe_layout,
                    vk::ShaderStageFlags::COMPUTE,
                    0,
                    mm_bytes,
                );
                d.cmd_dispatch(self.cmd_buf, gx_mm, gy_mm, 1);

                // 2. Optional ref_logits = ref_sup_in @ lm_head^T (concurrent with cand_logits!)
                if has_ref {
                    d.cmd_bind_descriptor_sets(
                        self.cmd_buf,
                        vk::PipelineBindPoint::COMPUTE,
                        self.pipe_layout,
                        0,
                        &[self.desc_sets_multi[1]],
                        &[],
                    );
                    d.cmd_dispatch(self.cmd_buf, gx_mm, gy_mm, 1);
                }

                let mid = [vk::MemoryBarrier::default()
                    .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                    .dst_access_mask(vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE)];
                d.cmd_pipeline_barrier(
                    self.cmd_buf,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::DependencyFlags::empty(),
                    &mid,
                    &[],
                    &[],
                );

                // 3. Fused softcap + CE + KL (+ in-place d_logits when want_grad)
                d.cmd_bind_pipeline(self.cmd_buf, vk::PipelineBindPoint::COMPUTE, self.extra.head_ce_kl.pipe);
                d.cmd_bind_descriptor_sets(
                    self.cmd_buf,
                    vk::PipelineBindPoint::COMPUTE,
                    self.extra.head_ce_kl.pipe_layout,
                    0,
                    &[self.extra.ds_head_ce_kl],
                    &[],
                );
                d.cmd_push_constants(
                    self.cmd_buf,
                    self.extra.head_ce_kl.pipe_layout,
                    vk::ShaderStageFlags::COMPUTE,
                    0,
                    ck_bytes,
                );
                d.cmd_dispatch(self.cmd_buf, c_len as u32, 1, 1);

                // 4. Optional lm_head backward: d_sup_h = d_logits @ lm_head
                if let Some((pipe_dx, gx_dx, gy_dx, split_k, _, reduce_dx)) = bwd_plan {
                    d.cmd_pipeline_barrier(
                        self.cmd_buf,
                        vk::PipelineStageFlags::COMPUTE_SHADER,
                        vk::PipelineStageFlags::COMPUTE_SHADER,
                        vk::DependencyFlags::empty(),
                        &mid,
                        &[],
                        &[],
                    );
                    let dx_params = MatmulParams {
                        t: c_len as u32,
                        out_dim: vocab as u32,
                        in_dim: in_dim as u32,
                        w_elem_offset,
                        split_k,
                    };
                    let db = std::slice::from_raw_parts(
                        &dx_params as *const MatmulParams as *const u8,
                        std::mem::size_of::<MatmulParams>(),
                    );
                    d.cmd_bind_pipeline(self.cmd_buf, vk::PipelineBindPoint::COMPUTE, pipe_dx);
                    d.cmd_bind_descriptor_sets(
                        self.cmd_buf,
                        vk::PipelineBindPoint::COMPUTE,
                        self.pipe_layout,
                        0,
                        &[self.desc_sets_multi[2]],
                        &[],
                    );
                    d.cmd_push_constants(
                        self.cmd_buf,
                        self.pipe_layout,
                        vk::ShaderStageFlags::COMPUTE,
                        0,
                        db,
                    );
                    d.cmd_dispatch(self.cmd_buf, gx_dx, gy_dx, split_k);

                    if let Some((_, n_elems)) = reduce_dx {
                        d.cmd_pipeline_barrier(
                            self.cmd_buf,
                            vk::PipelineStageFlags::COMPUTE_SHADER,
                            vk::PipelineStageFlags::COMPUTE_SHADER,
                            vk::DependencyFlags::empty(),
                            &mid,
                            &[],
                            &[],
                        );
                        let rp = ReduceParams { n_elems, split_k };
                        let rb = std::slice::from_raw_parts(
                            &rp as *const ReduceParams as *const u8,
                            std::mem::size_of::<ReduceParams>(),
                        );
                        d.cmd_bind_pipeline(self.cmd_buf, vk::PipelineBindPoint::COMPUTE, self.pipe_mm_dx_reduce);
                        d.cmd_bind_descriptor_sets(
                            self.cmd_buf,
                            vk::PipelineBindPoint::COMPUTE,
                            self.pipe_layout_reduce,
                            0,
                            &[self.desc_sets_reduce_multi[2]],
                            &[],
                        );
                        d.cmd_push_constants(
                            self.cmd_buf,
                            self.pipe_layout_reduce,
                            vk::ShaderStageFlags::COMPUTE,
                            0,
                            rb,
                        );
                        d.cmd_dispatch(self.cmd_buf, n_elems.div_ceil(256), 1, 1);
                    }
                }

                self.cmd_barrier_and_copy_to_host(&stage_out);
            }
            self.submit_and_wait_cmd()
        })();
        st.counters.dispatches += 1;

        let out = res.map(|()| {
            let stats = unsafe {
                std::slice::from_raw_parts(st.head.stats.as_ref().unwrap().ptr as *const f32, c_len * 2)
            };
            let mut sum_ce = 0.0f64;
            let mut sum_kl = 0.0f64;
            for i in 0..c_len {
                sum_ce += stats[i * 2] as f64;
                sum_kl += stats[i * 2 + 1] as f64;
            }
            if let Some(ref mut dout) = d_sup_h_out {
                let t_cvt2 = Instant::now();
                let ptr = st.scratch_out.as_ref().unwrap().ptr as *const f32;
                copy_f32_to_f64(ptr, dout);
                st.counters.cvt_ms += t_cvt2.elapsed().as_secs_f64() * 1e3;
            }
            (sum_ce, sum_kl)
        });
        if want_grad {
            st.counters.head_bwd_ms += t_total.elapsed().as_secs_f64() * 1e3;
        } else {
            st.counters.head_fwd_ms += t_total.elapsed().as_secs_f64() * 1e3;
        }
        self.release_if_transient(&mut st, transient, key);
        out
    }

    /// Read top-`top_k` softmaxed `(token_id, prob)` pairs for the specified rows directly from
    /// the GPU-resident post-softcap logits buffer (used by leak-free on-policy draft carry).
    /// Runs `glimmer_head_topk.comp` on GPU for `top_k <= 32`, reading back only `n_rows * k * 8`
    /// bytes from `HOST_CACHED` memory instead of copying multi-megabyte logits over PCIe BAR.
    pub fn head_rows_topk(
        &self,
        head: &GlimmerVkHeadLogits,
        abs_rows: &[usize],
        top_k: usize,
    ) -> Result<Vec<Vec<(u32, f32)>>> {
        if abs_rows.is_empty() || top_k == 0 {
            return Ok(vec![Vec::new(); abs_rows.len()]);
        }
        let vocab = head.vocab;
        let k = top_k.min(vocab);
        for &r in abs_rows {
            if r >= head.total_t {
                bail!("head_rows_topk row {r} >= total_t {}", head.total_t);
            }
        }
        if k <= MAX_HEAD_TOPK {
            let t_total = Instant::now();
            let n_rows = abs_rows.len();
            let prefer_host = [
                vk::MemoryPropertyFlags::HOST_VISIBLE
                    | vk::MemoryPropertyFlags::HOST_COHERENT
                    | vk::MemoryPropertyFlags::HOST_CACHED,
                vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
            ];
            let mut st = self.state.borrow_mut();
            if head.gen != st.head.gen || st.head.logits.is_none() {
                bail!("stale or missing GPU-resident head logits handle");
            }
            let logits_buf = st.head.logits.as_ref().unwrap().buf;
            let rows_buf = ensure_head_buf(&self.gpu, &mut st.head.topk_rows, n_rows * 4, &prefer_host)?.buf;
            let out_elems = n_rows.checked_mul(k).ok_or_else(|| anyhow::anyhow!("topk output overflow"))?;
            let ids_buf = ensure_head_buf(&self.gpu, &mut st.head.topk_ids, out_elems * 4, &prefer_host)?.buf;
            let probs_buf = ensure_head_buf(&self.gpu, &mut st.head.topk_probs, out_elems * 4, &prefer_host)?.buf;

            let rows_ptr = st.head.topk_rows.as_ref().unwrap().ptr as *mut u32;
            for (i, &r) in abs_rows.iter().enumerate() {
                unsafe { *rows_ptr.add(i) = r as u32 };
            }
            std::sync::atomic::fence(std::sync::atomic::Ordering::Release);

            let d = &self.gpu.device;
            update_storage_desc_set(
                d,
                self.desc_set_head_topk,
                &[logits_buf, rows_buf, ids_buf, probs_buf],
            );
            let params = HeadTopkParams {
                n_rows: n_rows as u32,
                vocab: vocab as u32,
                top_k: k as u32,
            };
            let res = (|| -> Result<()> {
                unsafe {
                    let pb = std::slice::from_raw_parts(
                        &params as *const HeadTopkParams as *const u8,
                        std::mem::size_of::<HeadTopkParams>(),
                    );
                    d.reset_command_buffer(self.cmd_buf, vk::CommandBufferResetFlags::empty())
                        .map_err(|e| anyhow::anyhow!("reset_command_buffer(topk): {e:?}"))?;
                    d.begin_command_buffer(
                        self.cmd_buf,
                        &vk::CommandBufferBeginInfo::default()
                            .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
                    )
                    .map_err(|e| anyhow::anyhow!("begin_command_buffer(topk): {e:?}"))?;
                    d.cmd_bind_pipeline(self.cmd_buf, vk::PipelineBindPoint::COMPUTE, self.pipe_head_topk);
                    d.cmd_bind_descriptor_sets(
                        self.cmd_buf,
                        vk::PipelineBindPoint::COMPUTE,
                        self.pipe_layout_head_topk,
                        0,
                        &[self.desc_set_head_topk],
                        &[],
                    );
                    d.cmd_push_constants(
                        self.cmd_buf,
                        self.pipe_layout_head_topk,
                        vk::ShaderStageFlags::COMPUTE,
                        0,
                        pb,
                    );
                    d.cmd_dispatch(self.cmd_buf, n_rows as u32, 1, 1);
                    let end_b = [vk::MemoryBarrier::default()
                        .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                        .dst_access_mask(vk::AccessFlags::HOST_READ)];
                    d.cmd_pipeline_barrier(
                        self.cmd_buf,
                        vk::PipelineStageFlags::COMPUTE_SHADER,
                        vk::PipelineStageFlags::HOST,
                        vk::DependencyFlags::empty(),
                        &end_b,
                        &[],
                        &[],
                    );
                }
                self.submit_and_wait_cmd()
            })();
            st.counters.dispatches += 1;
            let out = res.map(|()| {
                let ids_s = unsafe {
                    std::slice::from_raw_parts(st.head.topk_ids.as_ref().unwrap().ptr as *const u32, out_elems)
                };
                let probs_s = unsafe {
                    std::slice::from_raw_parts(st.head.topk_probs.as_ref().unwrap().ptr as *const f32, out_elems)
                };
                let mut rows_out = Vec::with_capacity(n_rows);
                for wi in 0..n_rows {
                    let base = wi * k;
                    let mut pairs = Vec::with_capacity(k);
                    for j in 0..k {
                        let tid = ids_s[base + j];
                        if tid == HEAD_TOPK_SENTINEL {
                            break;
                        }
                        pairs.push((tid, probs_s[base + j]));
                    }
                    rows_out.push(pairs);
                }
                rows_out
            });
            st.counters.carry_gpu_ms += t_total.elapsed().as_secs_f64() * 1e3;
            return out;
        }

        // Fallback for `top_k > MAX_HEAD_TOPK` (exceeds shader shared-memory winner array).
        let mut st = self.state.borrow_mut();
        if head.gen != st.head.gen || st.head.logits.is_none() {
            bail!("stale or missing GPU-resident head logits handle");
        }
        let (logits_buf, base_ptr) = {
            let b = st.head.logits.as_ref().unwrap();
            (b.buf, b.ptr as *const f32)
        };
        let mut row_buf = vec![0.0f32; vocab];
        let mut out = Vec::with_capacity(abs_rows.len());
        let mut top: Vec<(u32, f32)> = Vec::with_capacity(k + 1);
        for &r in abs_rows {
            if !base_ptr.is_null() {
                unsafe {
                    std::ptr::copy_nonoverlapping(base_ptr.add(r * vocab), row_buf.as_mut_ptr(), vocab);
                }
            } else {
                let dst_bytes = unsafe {
                    std::slice::from_raw_parts_mut(row_buf.as_mut_ptr() as *mut u8, vocab * 4)
                };
                self.download_bytes_staged(&mut st, logits_buf, (r * vocab * 4) as u64, dst_bytes)?;
            }
            top.clear();
            for (tid, &lv) in row_buf.iter().enumerate() {
                if !lv.is_finite() {
                    continue;
                }
                if top.len() < k || lv > top.last().map(|x| x.1).unwrap_or(f32::NEG_INFINITY) {
                    let ins = top
                        .binary_search_by(|a| {
                            lv.partial_cmp(&a.1)
                                .unwrap_or(std::cmp::Ordering::Equal)
                                .then_with(|| a.0.cmp(&(tid as u32)))
                        })
                        .unwrap_or_else(|e| e);
                    top.insert(ins, (tid as u32, lv));
                    if top.len() > k {
                        top.pop();
                    }
                }
            }
            if top.is_empty() {
                out.push(Vec::new());
                continue;
            }
            let max_l = top[0].1 as f64;
            let mut sum_e = 0.0f64;
            let exps: Vec<f64> = top
                .iter()
                .map(|&(_, lv)| {
                    let e = ((lv as f64) - max_l).exp();
                    sum_e += e;
                    e
                })
                .collect();
            let inv = if sum_e > 0.0 { 1.0 / sum_e } else { 0.0 };
            out.push(
                top.iter()
                    .zip(exps.iter())
                    .map(|(&(tid, _), &e)| (tid, (e * inv) as f32))
                    .collect(),
            );
        }
        Ok(out)
    }

    fn download_bytes_staged(
        &self,
        st: &mut VkState,
        src_buf: vk::Buffer,
        src_offset: u64,
        dst: &mut [u8],
    ) -> Result<()> {
        if dst.is_empty() {
            return Ok(());
        }
        let chunk_cap = dst.len().min(STAGING_CHUNK_BYTES).max(64).next_multiple_of(16);
        if st.staging.as_ref().is_none_or(|b| b.bytes < chunk_cap) {
            if let Some(old) = st.staging.take() {
                old.destroy(&self.gpu.device);
            }
            let staging = alloc_buf_with_usage_on(
                &self.gpu,
                chunk_cap,
                vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST,
                vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
                true,
            )?
            .ok_or_else(|| anyhow::anyhow!("failed to allocate {chunk_cap}-byte Vulkan staging buffer"))?;
            st.staging = Some(staging);
        }
        let staging_buf = st.staging.as_ref().unwrap().buf;
        let staging_ptr = st.staging.as_ref().unwrap().ptr;
        let d = &self.gpu.device;
        let mut off = 0usize;
        while off < dst.len() {
            let n = (dst.len() - off).min(chunk_cap);
            unsafe {
                d.reset_command_buffer(self.cmd_buf, vk::CommandBufferResetFlags::empty())
                    .map_err(|e| anyhow::anyhow!("reset_command_buffer(dl): {e:?}"))?;
                d.begin_command_buffer(
                    self.cmd_buf,
                    &vk::CommandBufferBeginInfo::default()
                        .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
                )
                .map_err(|e| anyhow::anyhow!("begin_command_buffer(dl): {e:?}"))?;
                let region = [vk::BufferCopy {
                    src_offset: src_offset + off as u64,
                    dst_offset: 0,
                    size: n as u64,
                }];
                d.cmd_copy_buffer(self.cmd_buf, src_buf, staging_buf, &region);
                let barrier = [vk::MemoryBarrier::default()
                    .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                    .dst_access_mask(vk::AccessFlags::HOST_READ)];
                d.cmd_pipeline_barrier(
                    self.cmd_buf,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::PipelineStageFlags::HOST,
                    vk::DependencyFlags::empty(),
                    &barrier,
                    &[],
                    &[],
                );
            }
            self.submit_and_wait_cmd()?;
            unsafe {
                std::ptr::copy_nonoverlapping(staging_ptr, dst.as_mut_ptr().add(off), n);
            }
            off += n;
        }
        Ok(())
    }

    fn alloc_train_buf(&self, bytes: usize) -> Result<OwnedVkBuf> {
        let usage = vk::BufferUsageFlags::STORAGE_BUFFER
            | vk::BufferUsageFlags::TRANSFER_DST
            | vk::BufferUsageFlags::TRANSFER_SRC;
        let dl_hv = vk::MemoryPropertyFlags::DEVICE_LOCAL
            | vk::MemoryPropertyFlags::HOST_VISIBLE
            | vk::MemoryPropertyFlags::HOST_COHERENT;
        let hv = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
        if let Some(b) = alloc_buf_with_usage_on(&self.gpu, bytes, usage, vk::MemoryPropertyFlags::DEVICE_LOCAL, false)? {
            return Ok(b);
        }
        if let Some(b) = alloc_buf_with_usage_on(&self.gpu, bytes, usage, dl_hv, true)? {
            return Ok(b);
        }
        alloc_buf_with_usage_on(&self.gpu, bytes, usage, hv, true)?
            .ok_or_else(|| anyhow::anyhow!("failed to allocate {bytes}-byte train buffer"))
    }

    fn zero_buffers_gpu(&self, bufs: &[vk::Buffer]) -> Result<()> {
        let d = &self.gpu.device;
        unsafe {
            d.reset_command_buffer(self.cmd_buf, vk::CommandBufferResetFlags::empty())
                .map_err(|e| anyhow::anyhow!("reset_command_buffer(fill): {e:?}"))?;
            d.begin_command_buffer(
                self.cmd_buf,
                &vk::CommandBufferBeginInfo::default()
                    .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
            )
            .map_err(|e| anyhow::anyhow!("begin_command_buffer(fill): {e:?}"))?;
            for &b in bufs {
                d.cmd_fill_buffer(self.cmd_buf, b, 0, vk::WHOLE_SIZE, 0);
            }
            let barrier = [vk::MemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                .dst_access_mask(vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE)];
            d.cmd_pipeline_barrier(
                self.cmd_buf,
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::DependencyFlags::empty(),
                &barrier,
                &[],
                &[],
            );
        }
        self.submit_and_wait_cmd()
    }

    /// Register an `f32` trainable parameter slice (e.g. LoRA `a`/`b` or TailFusion `fc_down`/`fc_up`)
    /// as resident GPU buffers `{w, g, m, v}` keyed by `(slice.as_ptr(), slice.len())`.
    pub fn register_train_param(&self, data: &[f32]) -> Result<()> {
        if data.is_empty() {
            return Ok(());
        }
        let key = (data.as_ptr() as usize, data.len());
        let mut st = self.state.borrow_mut();
        if st.train.params.contains_key(&key) {
            return Ok(());
        }
        let bytes = data.len().saturating_mul(4).max(64).next_multiple_of(16);
        let w = self.alloc_train_buf(bytes)?;
        let g = self.alloc_train_buf(bytes)?;
        let m = self.alloc_train_buf(bytes)?;
        let v = self.alloc_train_buf(bytes)?;
        let src_bytes = unsafe { std::slice::from_raw_parts(data.as_ptr() as *const u8, data.len() * 4) };
        if !w.ptr.is_null() {
            unsafe { std::ptr::copy_nonoverlapping(src_bytes.as_ptr(), w.ptr, src_bytes.len()) };
            std::sync::atomic::fence(std::sync::atomic::Ordering::Release);
        } else {
            self.upload_bytes_staged(&mut st, w.buf, 0, src_bytes)?;
        }
        self.zero_buffers_gpu(&[g.buf, m.buf, v.buf])?;
        st.train.params.insert(key, VkTrainParam { w, g, m, v, len: data.len() });
        st.train.param_order.push(key);
        Ok(())
    }

    /// Check whether `data` is currently registered as a GPU-resident trainable parameter.
    pub fn has_train_param(&self, data: &[f32]) -> bool {
        let key = (data.as_ptr() as usize, data.len());
        self.state.borrow().train.params.contains_key(&key)
    }

    /// Release all GPU-resident trainable parameter buffers (call after training completes).
    pub fn train_clear(&self) {
        let mut st = self.state.borrow_mut();
        st.train.clear_params(&self.gpu.device);
    }

    /// Download GPU-resident weights back into the matching host `f32` slices (for checkpoints/export).
    pub fn train_sync_to_host(&self, targets: &mut [&mut [f32]]) -> Result<()> {
        let mut st = self.state.borrow_mut();
        for t in targets.iter_mut() {
            if t.is_empty() {
                continue;
            }
            let key = (t.as_ptr() as usize, t.len());
            let Some(p) = st.train.params.get(&key) else { continue };
            let nbytes = p.len * 4;
            if !p.w.ptr.is_null() {
                unsafe {
                    std::ptr::copy_nonoverlapping(p.w.ptr, t.as_mut_ptr() as *mut u8, nbytes);
                }
            } else {
                let wbuf = p.w.buf;
                let dst_bytes = unsafe { std::slice::from_raw_parts_mut(t.as_mut_ptr() as *mut u8, nbytes) };
                self.download_bytes_staged(&mut st, wbuf, 0, dst_bytes)?;
            }
        }
        Ok(())
    }

    /// Compute global sum-of-squares across all registered GPU-resident parameter gradients.
    pub fn train_grad_norm_sq(&self) -> Result<f64> {
        let mut st = self.state.borrow_mut();
        let keys = st.train.param_order.clone();
        if keys.is_empty() {
            return Ok(0.0);
        }
        let prefer_host = [
            vk::MemoryPropertyFlags::HOST_VISIBLE
                | vk::MemoryPropertyFlags::HOST_COHERENT
                | vk::MemoryPropertyFlags::HOST_CACHED,
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
        ];
        let mut total = 0.0f64;
        for chunk in keys.chunks(MAX_ADAMW_SETS) {
            let max_slots = chunk.len() * SUM_SQ_GROUPS_PER_PARAM;
            let out_buf = ensure_head_buf(&self.gpu, &mut st.train.sum_sq_out, max_slots * 4, &prefer_host)?.buf;
            let d = &self.gpu.device;
            let mut specs = Vec::with_capacity(chunk.len());
            for (ci, key) in chunk.iter().enumerate() {
                let p = &st.train.params[key];
                let groups = p.len.div_ceil(256).clamp(1, SUM_SQ_GROUPS_PER_PARAM);
                update_storage_desc_set(d, self.extra.ds_sum_sq[ci], &[p.g.buf, out_buf]);
                specs.push((p.len as u32, (ci * SUM_SQ_GROUPS_PER_PARAM) as u32, groups as u32));
            }
            unsafe {
                d.reset_command_buffer(self.cmd_buf, vk::CommandBufferResetFlags::empty())
                    .map_err(|e| anyhow::anyhow!("reset_command_buffer(sum_sq): {e:?}"))?;
                d.begin_command_buffer(
                    self.cmd_buf,
                    &vk::CommandBufferBeginInfo::default()
                        .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
                )
                .map_err(|e| anyhow::anyhow!("begin_command_buffer(sum_sq): {e:?}"))?;
                d.cmd_bind_pipeline(self.cmd_buf, vk::PipelineBindPoint::COMPUTE, self.extra.sum_sq.pipe);
                for (ci, &(n, out_offset, groups)) in specs.iter().enumerate() {
                    let params = SumSqParams { n, out_offset, stride_groups: groups };
                    let pb = std::slice::from_raw_parts(
                        &params as *const SumSqParams as *const u8,
                        std::mem::size_of::<SumSqParams>(),
                    );
                    d.cmd_bind_descriptor_sets(
                        self.cmd_buf,
                        vk::PipelineBindPoint::COMPUTE,
                        self.extra.sum_sq.pipe_layout,
                        0,
                        &[self.extra.ds_sum_sq[ci]],
                        &[],
                    );
                    d.cmd_push_constants(
                        self.cmd_buf,
                        self.extra.sum_sq.pipe_layout,
                        vk::ShaderStageFlags::COMPUTE,
                        0,
                        pb,
                    );
                    d.cmd_dispatch(self.cmd_buf, groups, 1, 1);
                }
                let end_b = [vk::MemoryBarrier::default()
                    .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                    .dst_access_mask(vk::AccessFlags::HOST_READ)];
                d.cmd_pipeline_barrier(
                    self.cmd_buf,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::PipelineStageFlags::HOST,
                    vk::DependencyFlags::empty(),
                    &end_b,
                    &[],
                    &[],
                );
            }
            self.submit_and_wait_cmd()?;
            st.counters.dispatches += 1;
            let ptr = st.train.sum_sq_out.as_ref().unwrap().ptr as *const f32;
            let slice = unsafe { std::slice::from_raw_parts(ptr, max_slots) };
            for (ci, &(_, _, groups)) in specs.iter().enumerate() {
                let off = ci * SUM_SQ_GROUPS_PER_PARAM;
                for &v in &slice[off..off + groups as usize] {
                    total += v as f64;
                }
            }
        }
        Ok(total)
    }

    /// Apply fused `f32` AdamW across all registered GPU-resident parameters and zero gradients.
    #[allow(clippy::too_many_arguments)]
    pub fn train_adamw_step(
        &self,
        lr: f64,
        b1: f64,
        b2: f64,
        step: u64,
        eps: f64,
        weight_decay: f64,
        eff_scale: f64,
    ) -> Result<()> {
        let mut st = self.state.borrow_mut();
        let keys = st.train.param_order.clone();
        if keys.is_empty() {
            return Ok(());
        }
        let s = step.max(1) as f64;
        let inv_bc1 = (1.0 / (1.0 - b1.powf(s))) as f32;
        let inv_bc2 = (1.0 / (1.0 - b2.powf(s))) as f32;
        let wd_factor = if weight_decay > 0.0 { (1.0 - lr * weight_decay) as f32 } else { 1.0 };
        let d = &self.gpu.device;
        for chunk in keys.chunks(MAX_ADAMW_SETS) {
            let mut lens = Vec::with_capacity(chunk.len());
            for (ci, key) in chunk.iter().enumerate() {
                let p = &st.train.params[key];
                update_storage_desc_set(d, self.extra.ds_adamw[ci], &[p.w.buf, p.g.buf, p.m.buf, p.v.buf]);
                lens.push(p.len as u32);
            }
            unsafe {
                d.reset_command_buffer(self.cmd_buf, vk::CommandBufferResetFlags::empty())
                    .map_err(|e| anyhow::anyhow!("reset_command_buffer(adamw): {e:?}"))?;
                d.begin_command_buffer(
                    self.cmd_buf,
                    &vk::CommandBufferBeginInfo::default()
                        .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
                )
                .map_err(|e| anyhow::anyhow!("begin_command_buffer(adamw): {e:?}"))?;
                d.cmd_bind_pipeline(self.cmd_buf, vk::PipelineBindPoint::COMPUTE, self.extra.adamw.pipe);
                for (ci, &n) in lens.iter().enumerate() {
                    let params = AdamwParams {
                        n,
                        eff_scale: eff_scale as f32,
                        lr: lr as f32,
                        b1: b1 as f32,
                        b2: b2 as f32,
                        inv_bc1,
                        inv_bc2,
                        eps: eps as f32,
                        wd_factor,
                    };
                    let pb = std::slice::from_raw_parts(
                        &params as *const AdamwParams as *const u8,
                        std::mem::size_of::<AdamwParams>(),
                    );
                    d.cmd_bind_descriptor_sets(
                        self.cmd_buf,
                        vk::PipelineBindPoint::COMPUTE,
                        self.extra.adamw.pipe_layout,
                        0,
                        &[self.extra.ds_adamw[ci]],
                        &[],
                    );
                    d.cmd_push_constants(
                        self.cmd_buf,
                        self.extra.adamw.pipe_layout,
                        vk::ShaderStageFlags::COMPUTE,
                        0,
                        pb,
                    );
                    d.cmd_dispatch(self.cmd_buf, n.div_ceil(256), 1, 1);
                }
                let end_b = [vk::MemoryBarrier::default()
                    .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                    .dst_access_mask(vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE)];
                d.cmd_pipeline_barrier(
                    self.cmd_buf,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::DependencyFlags::empty(),
                    &end_b,
                    &[],
                    &[],
                );
            }
            self.submit_and_wait_cmd()?;
            st.counters.dispatches += 1;
        }
        Ok(())
    }

    unsafe fn record_f32_mm(
        &self,
        ds_idx: usize,
        a: vk::Buffer,
        b: vk::Buffer,
        c: vk::Buffer,
        params: F32MmParams,
    ) {
        let d = &self.gpu.device;
        update_storage_desc_set(d, self.extra.ds_f32_mm[ds_idx], &[a, b, c]);
        let pb = std::slice::from_raw_parts(
            &params as *const F32MmParams as *const u8,
            std::mem::size_of::<F32MmParams>(),
        );
        let (pipe, gx, gy) = if use_f32_mm_skinny(&params) {
            (self.extra.pipe_f32_mm_skinny, params.n, params.m.div_ceil(4))
        } else {
            (self.extra.f32_mm.pipe, params.n.div_ceil(32), params.m.div_ceil(32))
        };
        d.cmd_bind_pipeline(self.cmd_buf, vk::PipelineBindPoint::COMPUTE, pipe);
        d.cmd_bind_descriptor_sets(
            self.cmd_buf,
            vk::PipelineBindPoint::COMPUTE,
            self.extra.f32_mm.pipe_layout,
            0,
            &[self.extra.ds_f32_mm[ds_idx]],
            &[],
        );
        d.cmd_push_constants(
            self.cmd_buf,
            self.extra.f32_mm.pipe_layout,
            vk::ShaderStageFlags::COMPUTE,
            0,
            pb,
        );
        d.cmd_dispatch(self.cmd_buf, gx, gy, 1);
    }

    /// Run online-softmax GQA attention forward across `items` in one GPU submit, returning
    /// `(attn_out [total_t * n_heads * head_dim], lse_f32 [total_t * n_heads])`.
    #[allow(clippy::too_many_arguments)]
    pub fn attn_fwd(
        &self,
        qr: &[f64],
        items: &[VkAttnItem<'_>],
        n_heads: usize,
        n_kv: usize,
        head_dim: usize,
        bidirectional_block: bool,
        window: Option<usize>,
        attn_scale: f64,
    ) -> Result<(Vec<f64>, Vec<f32>)> {
        if items.is_empty() || head_dim > 512 {
            bail!("attn_fwd requires non-empty items and head_dim <= 512 (got {head_dim})");
        }
        let qd = n_heads * head_dim;
        let kvd = n_kv * head_dim;
        let mut meta_u32 = Vec::with_capacity(items.len() * 4);
        let mut total_t = 0usize;
        let mut total_kv = 0usize;
        let mut max_b = 0usize;
        for it in items {
            meta_u32.push(it.prefix_len as u32);
            meta_u32.push(it.block_len as u32);
            meta_u32.push(total_t as u32);
            meta_u32.push(total_kv as u32);
            total_t += it.block_len;
            total_kv += it.prefix_len + it.block_len;
            max_b = max_b.max(it.block_len);
        }
        if total_t == 0 || qr.len() != total_t * qd {
            bail!("attn_fwd qr len ({}) != total_t*qd ({})", qr.len(), total_t * qd);
        }
        let discrete = self.is_discrete_vram();
        let bytes_q = total_t * qd * 4;
        let bytes_kv = total_kv * kvd * 4;
        let bytes_meta = meta_u32.len() * 4;
        let bytes_out = total_t * qd * 4;
        let bytes_lse = total_t * n_heads * 4;

        let mut st = self.state.borrow_mut();
        let (q_buf, k_buf, v_buf, meta_buf, out_buf, lse_buf) = if discrete {
            (
                self.ensure_dev_buf(&mut st.attn.q, bytes_q)?,
                self.ensure_dev_buf(&mut st.attn.k, bytes_kv)?,
                self.ensure_dev_buf(&mut st.attn.v, bytes_kv)?,
                self.ensure_dev_buf(&mut st.attn.meta, bytes_meta)?,
                self.ensure_dev_buf(&mut st.attn.out, bytes_out)?,
                self.ensure_dev_buf(&mut st.attn.lse, bytes_lse)?,
            )
        } else {
            let prefer_host = [
                vk::MemoryPropertyFlags::HOST_VISIBLE
                    | vk::MemoryPropertyFlags::HOST_COHERENT
                    | vk::MemoryPropertyFlags::HOST_CACHED,
                vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
            ];
            (
                ensure_head_buf(&self.gpu, &mut st.attn.q, bytes_q, &prefer_host)?.buf,
                ensure_head_buf(&self.gpu, &mut st.attn.k, bytes_kv, &prefer_host)?.buf,
                ensure_head_buf(&self.gpu, &mut st.attn.v, bytes_kv, &prefer_host)?.buf,
                ensure_head_buf(&self.gpu, &mut st.attn.meta, bytes_meta, &prefer_host)?.buf,
                ensure_head_buf(&self.gpu, &mut st.attn.out, bytes_out, &prefer_host)?.buf,
                ensure_head_buf(&self.gpu, &mut st.attn.lse, bytes_lse, &prefer_host)?.buf,
            )
        };

        let mut stage_in: Vec<(vk::Buffer, u64, vk::Buffer, u64, u64)> = Vec::new();
        let mut stage_out: Vec<(vk::Buffer, u64, vk::Buffer, u64, u64)> = Vec::new();
        let (off_out, off_lse) = (0usize, bytes_out.next_multiple_of(16));

        let t_cvt = Instant::now();
        if discrete {
            let off_q = 0usize;
            let off_k = (off_q + bytes_q).next_multiple_of(16);
            let off_v = (off_k + bytes_kv).next_multiple_of(16);
            let off_meta = (off_v + bytes_kv).next_multiple_of(16);
            let need_stage = (off_meta + bytes_meta).max(off_lse + bytes_lse);
            let stage = Self::ensure_host_stage(&self.gpu, &mut st.host_stage, need_stage)?;
            let s_buf = stage.buf;
            let s_ptr = stage.ptr;
            copy_f64_to_f32(qr, unsafe { s_ptr.add(off_q) as *mut f32 });
            let k_ptr = unsafe { s_ptr.add(off_k) as *mut f32 };
            let v_ptr = unsafe { s_ptr.add(off_v) as *mut f32 };
            let mut kv_off = 0usize;
            for it in items {
                let n_el = (it.prefix_len + it.block_len) * kvd;
                copy_f64_to_f32(&it.k_all[..n_el], unsafe { k_ptr.add(kv_off) });
                copy_f64_to_f32(&it.v_all[..n_el], unsafe { v_ptr.add(kv_off) });
                kv_off += n_el;
            }
            unsafe {
                std::ptr::copy_nonoverlapping(
                    meta_u32.as_ptr(),
                    s_ptr.add(off_meta) as *mut u32,
                    meta_u32.len(),
                );
            }
            stage_in.push((s_buf, off_q as u64, q_buf, 0, bytes_q as u64));
            stage_in.push((s_buf, off_k as u64, k_buf, 0, bytes_kv as u64));
            stage_in.push((s_buf, off_v as u64, v_buf, 0, bytes_kv as u64));
            stage_in.push((s_buf, off_meta as u64, meta_buf, 0, bytes_meta as u64));
            stage_out.push((out_buf, 0, s_buf, off_out as u64, bytes_out as u64));
            stage_out.push((lse_buf, 0, s_buf, off_lse as u64, bytes_lse as u64));
        } else {
            copy_f64_to_f32(qr, st.attn.q.as_ref().unwrap().ptr as *mut f32);
            let k_ptr = st.attn.k.as_ref().unwrap().ptr as *mut f32;
            let v_ptr = st.attn.v.as_ref().unwrap().ptr as *mut f32;
            let mut kv_off = 0usize;
            for it in items {
                let n_el = (it.prefix_len + it.block_len) * kvd;
                copy_f64_to_f32(&it.k_all[..n_el], unsafe { k_ptr.add(kv_off) });
                copy_f64_to_f32(&it.v_all[..n_el], unsafe { v_ptr.add(kv_off) });
                kv_off += n_el;
            }
            unsafe {
                std::ptr::copy_nonoverlapping(
                    meta_u32.as_ptr(),
                    st.attn.meta.as_ref().unwrap().ptr as *mut u32,
                    meta_u32.len(),
                );
            }
        }
        st.counters.cvt_ms += t_cvt.elapsed().as_secs_f64() * 1e3;
        std::sync::atomic::fence(std::sync::atomic::Ordering::Release);

        let d = &self.gpu.device;
        update_storage_desc_set(
            d,
            self.extra.ds_attn_fwd,
            &[q_buf, k_buf, v_buf, meta_buf, out_buf, lse_buf],
        );
        let params = AttnParams {
            n_heads: n_heads as u32,
            n_kv: n_kv as u32,
            head_dim: head_dim as u32,
            mask_mode: u32::from(bidirectional_block),
            window: window.unwrap_or(0) as u32,
            attn_scale: attn_scale as f32,
        };
        unsafe {
            let pb = std::slice::from_raw_parts(
                &params as *const AttnParams as *const u8,
                std::mem::size_of::<AttnParams>(),
            );
            d.reset_command_buffer(self.cmd_buf, vk::CommandBufferResetFlags::empty())
                .map_err(|e| anyhow::anyhow!("reset_command_buffer(attn_fwd): {e:?}"))?;
            d.begin_command_buffer(
                self.cmd_buf,
                &vk::CommandBufferBeginInfo::default()
                    .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
            )
            .map_err(|e| anyhow::anyhow!("begin_command_buffer(attn_fwd): {e:?}"))?;
            self.cmd_copy_and_barrier_to_compute(&stage_in);
            d.cmd_bind_pipeline(self.cmd_buf, vk::PipelineBindPoint::COMPUTE, self.extra.attn_fwd.pipe);
            d.cmd_bind_descriptor_sets(
                self.cmd_buf,
                vk::PipelineBindPoint::COMPUTE,
                self.extra.attn_fwd.pipe_layout,
                0,
                &[self.extra.ds_attn_fwd],
                &[],
            );
            d.cmd_push_constants(
                self.cmd_buf,
                self.extra.attn_fwd.pipe_layout,
                vk::ShaderStageFlags::COMPUTE,
                0,
                pb,
            );
            d.cmd_dispatch(self.cmd_buf, max_b as u32, n_heads as u32, items.len() as u32);
            self.cmd_barrier_and_copy_to_host(&stage_out);
        }
        self.submit_and_wait_cmd()?;
        st.counters.dispatches += 1;
        let t_cvt2 = Instant::now();
        let (attn_out, lse) = if discrete {
            let s_ptr = st.host_stage.as_ref().unwrap().ptr;
            let ao = copy_f32_to_f64_vec(unsafe { s_ptr.add(off_out) as *const f32 }, total_t * qd);
            let lse = unsafe {
                std::slice::from_raw_parts(s_ptr.add(off_lse) as *const f32, total_t * n_heads)
            }
            .to_vec();
            (ao, lse)
        } else {
            let ao = copy_f32_to_f64_vec(st.attn.out.as_ref().unwrap().ptr as *const f32, total_t * qd);
            let lse = unsafe {
                std::slice::from_raw_parts(st.attn.lse.as_ref().unwrap().ptr as *const f32, total_t * n_heads)
            }
            .to_vec();
            (ao, lse)
        };
        st.counters.cvt_ms += t_cvt2.elapsed().as_secs_f64() * 1e3;
        Ok((attn_out, lse))
    }

    /// Run zero-atomic deterministic GQA attention backward (`d_qr`, `d_kr`, `d_v_blk`) in one
    /// GPU submit using saved `attn_out` and `lse_f32`.
    #[allow(clippy::too_many_arguments)]
    pub fn attn_bwd(
        &self,
        qr: &[f64],
        attn_out: &[f64],
        d_ao: &[f64],
        lse_f32: &[f32],
        items: &[VkAttnItem<'_>],
        n_heads: usize,
        n_kv: usize,
        head_dim: usize,
        bidirectional_block: bool,
        window: Option<usize>,
        attn_scale: f64,
    ) -> Result<(Vec<f64>, Vec<f64>, Vec<f64>)> {
        if items.is_empty() || head_dim > 512 {
            bail!("attn_bwd requires non-empty items and head_dim <= 512 (got {head_dim})");
        }
        let qd = n_heads * head_dim;
        let kvd = n_kv * head_dim;
        let mut meta_u32 = Vec::with_capacity(items.len() * 4);
        let mut total_t = 0usize;
        let mut total_kv = 0usize;
        let mut max_b = 0usize;
        for it in items {
            meta_u32.push(it.prefix_len as u32);
            meta_u32.push(it.block_len as u32);
            meta_u32.push(total_t as u32);
            meta_u32.push(total_kv as u32);
            total_t += it.block_len;
            total_kv += it.prefix_len + it.block_len;
            max_b = max_b.max(it.block_len);
        }
        let discrete = self.is_discrete_vram();
        let bytes_q = total_t * qd * 4;
        let bytes_kv = total_kv * kvd * 4;
        let bytes_lse = total_t * n_heads * 4;
        let bytes_meta = meta_u32.len() * 4;
        let bytes_dkv = total_t * kvd * 4;

        let mut st = self.state.borrow_mut();
        let (q_buf, k_buf, v_buf, out_buf, dout_buf, lse_buf, di_buf, meta_buf, dq_buf, dk_buf, dv_buf) =
            if discrete {
                (
                    self.ensure_dev_buf(&mut st.attn.q, bytes_q)?,
                    self.ensure_dev_buf(&mut st.attn.k, bytes_kv)?,
                    self.ensure_dev_buf(&mut st.attn.v, bytes_kv)?,
                    self.ensure_dev_buf(&mut st.attn.out, bytes_q)?,
                    self.ensure_dev_buf(&mut st.attn.dout, bytes_q)?,
                    self.ensure_dev_buf(&mut st.attn.lse, bytes_lse)?,
                    self.ensure_dev_buf(&mut st.attn.di, bytes_lse)?,
                    self.ensure_dev_buf(&mut st.attn.meta, bytes_meta)?,
                    self.ensure_dev_buf(&mut st.attn.dq, bytes_q)?,
                    self.ensure_dev_buf(&mut st.attn.dk, bytes_dkv)?,
                    self.ensure_dev_buf(&mut st.attn.dv, bytes_dkv)?,
                )
            } else {
                let prefer_host = [
                    vk::MemoryPropertyFlags::HOST_VISIBLE
                        | vk::MemoryPropertyFlags::HOST_COHERENT
                        | vk::MemoryPropertyFlags::HOST_CACHED,
                    vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
                ];
                (
                    ensure_head_buf(&self.gpu, &mut st.attn.q, bytes_q, &prefer_host)?.buf,
                    ensure_head_buf(&self.gpu, &mut st.attn.k, bytes_kv, &prefer_host)?.buf,
                    ensure_head_buf(&self.gpu, &mut st.attn.v, bytes_kv, &prefer_host)?.buf,
                    ensure_head_buf(&self.gpu, &mut st.attn.out, bytes_q, &prefer_host)?.buf,
                    ensure_head_buf(&self.gpu, &mut st.attn.dout, bytes_q, &prefer_host)?.buf,
                    ensure_head_buf(&self.gpu, &mut st.attn.lse, bytes_lse, &prefer_host)?.buf,
                    ensure_head_buf(&self.gpu, &mut st.attn.di, bytes_lse, &prefer_host)?.buf,
                    ensure_head_buf(&self.gpu, &mut st.attn.meta, bytes_meta, &prefer_host)?.buf,
                    ensure_head_buf(&self.gpu, &mut st.attn.dq, bytes_q, &prefer_host)?.buf,
                    ensure_head_buf(&self.gpu, &mut st.attn.dk, bytes_dkv, &prefer_host)?.buf,
                    ensure_head_buf(&self.gpu, &mut st.attn.dv, bytes_dkv, &prefer_host)?.buf,
                )
            };

        let mut stage_in: Vec<(vk::Buffer, u64, vk::Buffer, u64, u64)> = Vec::new();
        let mut stage_out: Vec<(vk::Buffer, u64, vk::Buffer, u64, u64)> = Vec::new();
        let off_dq = 0usize;
        let off_dk = (off_dq + bytes_q).next_multiple_of(16);
        let off_dv = (off_dk + bytes_dkv).next_multiple_of(16);

        let t_cvt = Instant::now();
        if discrete {
            let off_q = 0usize;
            let off_k = (off_q + bytes_q).next_multiple_of(16);
            let off_v = (off_k + bytes_kv).next_multiple_of(16);
            let off_out = (off_v + bytes_kv).next_multiple_of(16);
            let off_dout = (off_out + bytes_q).next_multiple_of(16);
            let off_lse = (off_dout + bytes_q).next_multiple_of(16);
            let off_meta = (off_lse + bytes_lse).next_multiple_of(16);
            let need_stage = (off_meta + bytes_meta).max(off_dv + bytes_dkv);
            let stage = Self::ensure_host_stage(&self.gpu, &mut st.host_stage, need_stage)?;
            let s_buf = stage.buf;
            let s_ptr = stage.ptr;
            copy_f64_to_f32(qr, unsafe { s_ptr.add(off_q) as *mut f32 });
            copy_f64_to_f32(attn_out, unsafe { s_ptr.add(off_out) as *mut f32 });
            copy_f64_to_f32(d_ao, unsafe { s_ptr.add(off_dout) as *mut f32 });
            let k_ptr = unsafe { s_ptr.add(off_k) as *mut f32 };
            let v_ptr = unsafe { s_ptr.add(off_v) as *mut f32 };
            let mut kv_off = 0usize;
            for it in items {
                let n_el = (it.prefix_len + it.block_len) * kvd;
                copy_f64_to_f32(&it.k_all[..n_el], unsafe { k_ptr.add(kv_off) });
                copy_f64_to_f32(&it.v_all[..n_el], unsafe { v_ptr.add(kv_off) });
                kv_off += n_el;
            }
            unsafe {
                std::ptr::copy_nonoverlapping(
                    lse_f32.as_ptr(),
                    s_ptr.add(off_lse) as *mut f32,
                    lse_f32.len(),
                );
                std::ptr::copy_nonoverlapping(
                    meta_u32.as_ptr(),
                    s_ptr.add(off_meta) as *mut u32,
                    meta_u32.len(),
                );
            }
            stage_in.push((s_buf, off_q as u64, q_buf, 0, bytes_q as u64));
            stage_in.push((s_buf, off_k as u64, k_buf, 0, bytes_kv as u64));
            stage_in.push((s_buf, off_v as u64, v_buf, 0, bytes_kv as u64));
            stage_in.push((s_buf, off_out as u64, out_buf, 0, bytes_q as u64));
            stage_in.push((s_buf, off_dout as u64, dout_buf, 0, bytes_q as u64));
            stage_in.push((s_buf, off_lse as u64, lse_buf, 0, bytes_lse as u64));
            stage_in.push((s_buf, off_meta as u64, meta_buf, 0, bytes_meta as u64));
            stage_out.push((dq_buf, 0, s_buf, off_dq as u64, bytes_q as u64));
            stage_out.push((dk_buf, 0, s_buf, off_dk as u64, bytes_dkv as u64));
            stage_out.push((dv_buf, 0, s_buf, off_dv as u64, bytes_dkv as u64));
        } else {
            copy_f64_to_f32(qr, st.attn.q.as_ref().unwrap().ptr as *mut f32);
            copy_f64_to_f32(attn_out, st.attn.out.as_ref().unwrap().ptr as *mut f32);
            copy_f64_to_f32(d_ao, st.attn.dout.as_ref().unwrap().ptr as *mut f32);
            let k_ptr = st.attn.k.as_ref().unwrap().ptr as *mut f32;
            let v_ptr = st.attn.v.as_ref().unwrap().ptr as *mut f32;
            let mut kv_off = 0usize;
            for it in items {
                let n_el = (it.prefix_len + it.block_len) * kvd;
                copy_f64_to_f32(&it.k_all[..n_el], unsafe { k_ptr.add(kv_off) });
                copy_f64_to_f32(&it.v_all[..n_el], unsafe { v_ptr.add(kv_off) });
                kv_off += n_el;
            }
            unsafe {
                std::ptr::copy_nonoverlapping(
                    lse_f32.as_ptr(),
                    st.attn.lse.as_ref().unwrap().ptr as *mut f32,
                    lse_f32.len(),
                );
                std::ptr::copy_nonoverlapping(
                    meta_u32.as_ptr(),
                    st.attn.meta.as_ref().unwrap().ptr as *mut u32,
                    meta_u32.len(),
                );
            }
        }
        st.counters.cvt_ms += t_cvt.elapsed().as_secs_f64() * 1e3;
        std::sync::atomic::fence(std::sync::atomic::Ordering::Release);

        let d = &self.gpu.device;
        update_storage_desc_set(
            d,
            self.extra.ds_attn_dq,
            &[q_buf, k_buf, v_buf, out_buf, dout_buf, lse_buf, meta_buf, dq_buf, di_buf],
        );
        update_storage_desc_set(
            d,
            self.extra.ds_attn_dkv,
            &[q_buf, k_buf, v_buf, dout_buf, lse_buf, di_buf, meta_buf, dk_buf, dv_buf],
        );
        let params = AttnParams {
            n_heads: n_heads as u32,
            n_kv: n_kv as u32,
            head_dim: head_dim as u32,
            mask_mode: u32::from(bidirectional_block),
            window: window.unwrap_or(0) as u32,
            attn_scale: attn_scale as f32,
        };
        unsafe {
            let pb = std::slice::from_raw_parts(
                &params as *const AttnParams as *const u8,
                std::mem::size_of::<AttnParams>(),
            );
            d.reset_command_buffer(self.cmd_buf, vk::CommandBufferResetFlags::empty())
                .map_err(|e| anyhow::anyhow!("reset_command_buffer(attn_bwd): {e:?}"))?;
            d.begin_command_buffer(
                self.cmd_buf,
                &vk::CommandBufferBeginInfo::default()
                    .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
            )
            .map_err(|e| anyhow::anyhow!("begin_command_buffer(attn_bwd): {e:?}"))?;
            self.cmd_copy_and_barrier_to_compute(&stage_in);
            d.cmd_bind_pipeline(self.cmd_buf, vk::PipelineBindPoint::COMPUTE, self.extra.attn_dq.pipe);
            d.cmd_bind_descriptor_sets(
                self.cmd_buf,
                vk::PipelineBindPoint::COMPUTE,
                self.extra.attn_dq.pipe_layout,
                0,
                &[self.extra.ds_attn_dq],
                &[],
            );
            d.cmd_push_constants(
                self.cmd_buf,
                self.extra.attn_dq.pipe_layout,
                vk::ShaderStageFlags::COMPUTE,
                0,
                pb,
            );
            d.cmd_dispatch(self.cmd_buf, max_b as u32, n_heads as u32, items.len() as u32);

            let mid = [vk::MemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                .dst_access_mask(vk::AccessFlags::SHADER_READ)];
            d.cmd_pipeline_barrier(
                self.cmd_buf,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::DependencyFlags::empty(),
                &mid,
                &[],
                &[],
            );

            d.cmd_bind_pipeline(self.cmd_buf, vk::PipelineBindPoint::COMPUTE, self.extra.attn_dkv.pipe);
            d.cmd_bind_descriptor_sets(
                self.cmd_buf,
                vk::PipelineBindPoint::COMPUTE,
                self.extra.attn_dkv.pipe_layout,
                0,
                &[self.extra.ds_attn_dkv],
                &[],
            );
            d.cmd_push_constants(
                self.cmd_buf,
                self.extra.attn_dkv.pipe_layout,
                vk::ShaderStageFlags::COMPUTE,
                0,
                pb,
            );
            d.cmd_dispatch(self.cmd_buf, max_b as u32, n_kv as u32, items.len() as u32);

            self.cmd_barrier_and_copy_to_host(&stage_out);
        }
        self.submit_and_wait_cmd()?;
        st.counters.dispatches += 1;
        let t_cvt2 = Instant::now();
        let (d_qr, d_kr, d_vb) = if discrete {
            let s_ptr = st.host_stage.as_ref().unwrap().ptr;
            (
                copy_f32_to_f64_vec(unsafe { s_ptr.add(off_dq) as *const f32 }, total_t * qd),
                copy_f32_to_f64_vec(unsafe { s_ptr.add(off_dk) as *const f32 }, total_t * kvd),
                copy_f32_to_f64_vec(unsafe { s_ptr.add(off_dv) as *const f32 }, total_t * kvd),
            )
        } else {
            (
                copy_f32_to_f64_vec(st.attn.dq.as_ref().unwrap().ptr as *const f32, total_t * qd),
                copy_f32_to_f64_vec(st.attn.dk.as_ref().unwrap().ptr as *const f32, total_t * kvd),
                copy_f32_to_f64_vec(st.attn.dv.as_ref().unwrap().ptr as *const f32, total_t * kvd),
            )
        };
        st.counters.cvt_ms += t_cvt2.elapsed().as_secs_f64() * 1e3;
        Ok((d_qr, d_kr, d_vb))
    }

    /// Fused `1..=4` BF16 base projections + GPU-resident LoRA deltas sharing `x` (`[t, in_dim]`)
    /// inside ONE command buffer submission and fence wait.
    #[allow(clippy::too_many_arguments)]
    pub fn proj_and_lora_fwd_multi(
        &self,
        x: &[f64],
        jobs: &[(&[u16], usize)],
        loras: &[Option<VkLoraSite<'_>>],
        t: usize,
        in_dim: usize,
    ) -> Result<Vec<Vec<f64>>> {
        if jobs.len() != loras.len() || jobs.is_empty() || jobs.len() > 4 || t == 0 || in_dim == 0 {
            return self.matmul_t_multi(x, jobs, t, in_dim);
        }
        let any_lora = loras.iter().any(Option::is_some);
        if !any_lora {
            return self.matmul_t_multi(x, jobs, t, in_dim);
        }
        let cap = *self.cache_cap_bytes.borrow();
        {
            let st_r = self.state.borrow();
            let all_reg = loras.iter().all(|opt| match opt {
                Some(ls) => {
                    st_r.train.params.contains_key(&(ls.a.as_ptr() as usize, ls.a.len()))
                        && st_r.train.params.contains_key(&(ls.b.as_ptr() as usize, ls.b.len()))
                }
                None => true,
            });
            let non_res_bytes = jobs.iter().fold(0usize, |acc, &(w, out_dim)| {
                let key = (w.as_ptr() as usize, w.len());
                if st_r.resident.contains_key(&key) {
                    acc
                } else {
                    acc.saturating_add(out_dim.saturating_mul(in_dim).saturating_mul(2).next_multiple_of(16))
                }
            });
            if !all_reg || non_res_bytes > cap {
                bail!("proj_and_lora_fwd_multi requires registered GPU LoRA params and cache-fitting weights");
            }
        }

        let t_total = Instant::now();
        let bytes_x = t * in_dim * 4;
        let mut st = self.state.borrow_mut();
        let bx = Self::ensure_scratch_slot(&self.gpu, &mut st.scratch_in, bytes_x)?.buf;
        let mut resolved = Vec::with_capacity(jobs.len());
        for (ji, &(w_bf16, out_dim)) in jobs.iter().enumerate() {
            let (bw, w_off, _, _) = self.resolve_weight(&mut st, w_bf16)?;
            let bytes_y = t * out_dim * 4;
            let by = if ji == 0 {
                Self::ensure_scratch_slot(&self.gpu, &mut st.scratch_out, bytes_y)?.buf
            } else {
                Self::ensure_scratch_slot(&self.gpu, &mut st.scratch_multi_out[ji - 1], bytes_y)?.buf
            };
            let (pipe, gx, gy) = self.select_mm_t_pipe_for(t, out_dim, in_dim, w_off)?;
            let l_info = if let Some(ls) = &loras[ji] {
                let aw = st.train.params[&(ls.a.as_ptr() as usize, ls.a.len())].w.buf;
                let bw_p = st.train.params[&(ls.b.as_ptr() as usize, ls.b.len())].w.buf;
                let bz = Self::ensure_scratch_slot(&self.gpu, &mut st.train.lora_z[ji], t * ls.rank * 4)?.buf;
                Some((aw, bw_p, bz, ls.rank, ls.scale))
            } else {
                None
            };
            resolved.push((bw, w_off, out_dim, by, pipe, gx, gy, l_info));
        }

        let t_cvt = Instant::now();
        copy_f64_to_f32(x, st.scratch_in.as_ref().unwrap().ptr as *mut f32);
        st.counters.cvt_ms += t_cvt.elapsed().as_secs_f64() * 1e3;
        std::sync::atomic::fence(std::sync::atomic::Ordering::Release);

        let d = &self.gpu.device;
        for (ji, &(bw, _, _, by, _, _, _, _)) in resolved.iter().enumerate() {
            update_storage_desc_set(d, self.desc_sets_multi[ji], &[bx, bw, by]);
        }
        unsafe {
            d.reset_command_buffer(self.cmd_buf, vk::CommandBufferResetFlags::empty())
                .map_err(|e| anyhow::anyhow!("reset_command_buffer(pf): {e:?}"))?;
            d.begin_command_buffer(
                self.cmd_buf,
                &vk::CommandBufferBeginInfo::default()
                    .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
            )
            .map_err(|e| anyhow::anyhow!("begin_command_buffer(pf): {e:?}"))?;
            for (ji, &(_, w_off, out_dim, _, pipe, gx, gy, _)) in resolved.iter().enumerate() {
                let params = MatmulParams {
                    t: t as u32,
                    out_dim: out_dim as u32,
                    in_dim: in_dim as u32,
                    w_elem_offset: w_off,
                    split_k: 1,
                };
                let pb = std::slice::from_raw_parts(
                    &params as *const MatmulParams as *const u8,
                    std::mem::size_of::<MatmulParams>(),
                );
                d.cmd_bind_pipeline(self.cmd_buf, vk::PipelineBindPoint::COMPUTE, pipe);
                d.cmd_bind_descriptor_sets(
                    self.cmd_buf,
                    vk::PipelineBindPoint::COMPUTE,
                    self.pipe_layout,
                    0,
                    &[self.desc_sets_multi[ji]],
                    &[],
                );
                d.cmd_push_constants(
                    self.cmd_buf,
                    self.pipe_layout,
                    vk::ShaderStageFlags::COMPUTE,
                    0,
                    pb,
                );
                d.cmd_dispatch(self.cmd_buf, gx, gy, 1);
            }
            let mid = [vk::MemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                .dst_access_mask(vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE)];
            d.cmd_pipeline_barrier(
                self.cmd_buf,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::DependencyFlags::empty(),
                &mid,
                &[],
                &[],
            );
            let mut ds_idx = 0usize;
            for &(_, _, _, _, _, _, _, ref l_info) in &resolved {
                if let Some((a_buf, _, bz, rank, scale)) = *l_info {
                    self.record_f32_mm(
                        ds_idx,
                        bx,
                        a_buf,
                        bz,
                        F32MmParams {
                            m: t as u32,
                            n: rank as u32,
                            k: in_dim as u32,
                            flags: F32_MM_TRANS_B,
                            a_off: 0,
                            b_off: 0,
                            c_off: 0,
                            alpha: scale,
                        },
                    );
                    ds_idx += 1;
                }
            }
            d.cmd_pipeline_barrier(
                self.cmd_buf,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::DependencyFlags::empty(),
                &mid,
                &[],
                &[],
            );
            for &(_, _, out_dim, by, _, _, _, ref l_info) in &resolved {
                if let Some((_, b_buf, bz, rank, _)) = *l_info {
                    self.record_f32_mm(
                        ds_idx,
                        bz,
                        b_buf,
                        by,
                        F32MmParams {
                            m: t as u32,
                            n: out_dim as u32,
                            k: rank as u32,
                            flags: F32_MM_TRANS_B | F32_MM_ACC_OUT,
                            a_off: 0,
                            b_off: 0,
                            c_off: 0,
                            alpha: 1.0,
                        },
                    );
                    ds_idx += 1;
                }
            }
            let end_b = [vk::MemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                .dst_access_mask(vk::AccessFlags::HOST_READ)];
            d.cmd_pipeline_barrier(
                self.cmd_buf,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::PipelineStageFlags::HOST,
                vk::DependencyFlags::empty(),
                &end_b,
                &[],
                &[],
            );
        }
        self.submit_and_wait_cmd()?;
        st.counters.dispatches += 1;

        let t_cvt2 = Instant::now();
        let mut outs = Vec::with_capacity(jobs.len());
        for (ji, &(_, out_dim)) in jobs.iter().enumerate() {
            let ptr = if ji == 0 {
                st.scratch_out.as_ref().unwrap().ptr as *const f32
            } else {
                st.scratch_multi_out[ji - 1].as_ref().unwrap().ptr as *const f32
            };
            outs.push(copy_f32_to_f64_vec(ptr, t * out_dim));
        }
        st.counters.cvt_ms += t_cvt2.elapsed().as_secs_f64() * 1e3;
        st.counters.mm_fwd_ms += t_total.elapsed().as_secs_f64() * 1e3;
        Ok(outs)
    }

    /// Fused `1..=4` BF16 base backward projections + GPU-resident LoRA backward (`dB`, `dA`
    /// accumulated directly in VRAM; `dx` returned on host) inside ONE command buffer submit.
    #[allow(clippy::too_many_arguments)]
    pub fn proj_and_lora_bwd_multi(
        &self,
        x: &[f64],
        jobs: &[(&[f64], &[u16], usize)],
        loras: &[Option<VkLoraSite<'_>>],
        t: usize,
        in_dim: usize,
        dx: &mut [f64],
        add_to_existing: bool,
    ) -> Result<()> {
        if jobs.len() != loras.len() || jobs.is_empty() || jobs.len() > 4 || t == 0 || in_dim == 0 {
            return self.matmul_add_dx_multi(jobs, t, in_dim, dx, add_to_existing);
        }
        if !loras.iter().any(Option::is_some) {
            return self.matmul_add_dx_multi(jobs, t, in_dim, dx, add_to_existing);
        }

        let t_total = Instant::now();
        let bytes_dx = t * in_dim * 4;
        let bytes_x = t * in_dim * 4;
        let mut st = self.state.borrow_mut();
        let bdx = Self::ensure_scratch_slot(&self.gpu, &mut st.scratch_out, bytes_dx)?.buf;
        let bx = Self::ensure_scratch_slot(&self.gpu, &mut st.train.extra_x, bytes_x)?.buf;
        let mut max_p_bytes = 0usize;
        let mut resolved = Vec::with_capacity(jobs.len());
        for (ji, &(dy, w_bf16, out_dim)) in jobs.iter().enumerate() {
            if dy.len() != t * out_dim {
                bail!("proj_and_lora_bwd_multi dy len mismatch");
            }
            let (bw, w_off, _, _) = self.resolve_weight(&mut st, w_bf16)?;
            let bytes_dy = t * out_dim * 4;
            let bdy = if ji == 0 {
                Self::ensure_scratch_slot(&self.gpu, &mut st.scratch_in, bytes_dy)?.buf
            } else {
                Self::ensure_scratch_slot(&self.gpu, &mut st.scratch_multi_in[ji - 1], bytes_dy)?.buf
            };
            let split_k = self.choose_dx_split_k(t, out_dim, in_dim, w_off);
            if split_k > 1 {
                max_p_bytes = max_p_bytes.max((split_k as usize) * bytes_dx);
            }
            let (pipe, gx, gy) = self.select_mm_dx_pipe_for(t, in_dim, w_off)?;
            let l_info = if let Some(ls) = &loras[ji] {
                let pa = &st.train.params[&(ls.a.as_ptr() as usize, ls.a.len())];
                let pb = &st.train.params[&(ls.b.as_ptr() as usize, ls.b.len())];
                let (aw, ag, bw_p, bg) = (pa.w.buf, pa.g.buf, pb.w.buf, pb.g.buf);
                let bz = Self::ensure_scratch_slot(&self.gpu, &mut st.train.lora_z[ji], t * ls.rank * 4)?.buf;
                let bdz = Self::ensure_scratch_slot(&self.gpu, &mut st.train.lora_dz[ji], t * ls.rank * 4)?.buf;
                Some((aw, ag, bw_p, bg, bz, bdz, ls.rank, ls.scale))
            } else {
                None
            };
            resolved.push((bdy, bw, w_off, out_dim, pipe, gx, gy, split_k, l_info));
        }
        let p_buf = if max_p_bytes > 0 {
            self.ensure_partials(&mut st, max_p_bytes)?
        } else {
            vk::Buffer::null()
        };

        let t_cvt = Instant::now();
        copy_f64_to_f32(x, st.train.extra_x.as_ref().unwrap().ptr as *mut f32);
        for (ji, &(dy, _, _)) in jobs.iter().enumerate() {
            let dst_ptr = if ji == 0 {
                st.scratch_in.as_ref().unwrap().ptr as *mut f32
            } else {
                st.scratch_multi_in[ji - 1].as_ref().unwrap().ptr as *mut f32
            };
            copy_f64_to_f32(dy, dst_ptr);
        }
        let dx_ptr = st.scratch_out.as_ref().unwrap().ptr;
        if add_to_existing {
            copy_f64_to_f32(dx, dx_ptr as *mut f32);
        } else {
            unsafe { std::ptr::write_bytes(dx_ptr, 0, bytes_dx) };
        }
        st.counters.cvt_ms += t_cvt.elapsed().as_secs_f64() * 1e3;
        std::sync::atomic::fence(std::sync::atomic::Ordering::Release);

        let d = &self.gpu.device;
        for (ji, &(bdy, bw, _, _, _, _, _, split_k, _)) in resolved.iter().enumerate() {
            let out_b = if split_k > 1 { p_buf } else { bdx };
            update_storage_desc_set(d, self.desc_sets_multi[ji], &[bdy, bw, out_b]);
            if split_k > 1 {
                update_storage_desc_set(d, self.desc_sets_reduce_multi[ji], &[p_buf, bdx]);
            }
        }
        let n_elems = (t * in_dim) as u32;
        unsafe {
            d.reset_command_buffer(self.cmd_buf, vk::CommandBufferResetFlags::empty())
                .map_err(|e| anyhow::anyhow!("reset_command_buffer(pb): {e:?}"))?;
            d.begin_command_buffer(
                self.cmd_buf,
                &vk::CommandBufferBeginInfo::default()
                    .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
            )
            .map_err(|e| anyhow::anyhow!("begin_command_buffer(pb): {e:?}"))?;
            let mid = [vk::MemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                .dst_access_mask(vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE)];
            for (ji, &(_, _, w_off, out_dim, pipe, gx, gy, split_k, _)) in resolved.iter().enumerate() {
                if ji > 0 {
                    d.cmd_pipeline_barrier(
                        self.cmd_buf,
                        vk::PipelineStageFlags::COMPUTE_SHADER,
                        vk::PipelineStageFlags::COMPUTE_SHADER,
                        vk::DependencyFlags::empty(),
                        &mid,
                        &[],
                        &[],
                    );
                }
                let params = MatmulParams {
                    t: t as u32,
                    out_dim: out_dim as u32,
                    in_dim: in_dim as u32,
                    w_elem_offset: w_off,
                    split_k,
                };
                let pb = std::slice::from_raw_parts(
                    &params as *const MatmulParams as *const u8,
                    std::mem::size_of::<MatmulParams>(),
                );
                d.cmd_bind_pipeline(self.cmd_buf, vk::PipelineBindPoint::COMPUTE, pipe);
                d.cmd_bind_descriptor_sets(
                    self.cmd_buf,
                    vk::PipelineBindPoint::COMPUTE,
                    self.pipe_layout,
                    0,
                    &[self.desc_sets_multi[ji]],
                    &[],
                );
                d.cmd_push_constants(
                    self.cmd_buf,
                    self.pipe_layout,
                    vk::ShaderStageFlags::COMPUTE,
                    0,
                    pb,
                );
                d.cmd_dispatch(self.cmd_buf, gx, gy, split_k);
                if split_k > 1 {
                    d.cmd_pipeline_barrier(
                        self.cmd_buf,
                        vk::PipelineStageFlags::COMPUTE_SHADER,
                        vk::PipelineStageFlags::COMPUTE_SHADER,
                        vk::DependencyFlags::empty(),
                        &mid,
                        &[],
                        &[],
                    );
                    let rp = ReduceParams { n_elems, split_k };
                    let rpb = std::slice::from_raw_parts(
                        &rp as *const ReduceParams as *const u8,
                        std::mem::size_of::<ReduceParams>(),
                    );
                    d.cmd_bind_pipeline(self.cmd_buf, vk::PipelineBindPoint::COMPUTE, self.pipe_mm_dx_reduce);
                    d.cmd_bind_descriptor_sets(
                        self.cmd_buf,
                        vk::PipelineBindPoint::COMPUTE,
                        self.pipe_layout_reduce,
                        0,
                        &[self.desc_sets_reduce_multi[ji]],
                        &[],
                    );
                    d.cmd_push_constants(
                        self.cmd_buf,
                        self.pipe_layout_reduce,
                        vk::ShaderStageFlags::COMPUTE,
                        0,
                        rpb,
                    );
                    d.cmd_dispatch(self.cmd_buf, n_elems.div_ceil(256), 1, 1);
                }
            }
            d.cmd_pipeline_barrier(
                self.cmd_buf,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::DependencyFlags::empty(),
                &mid,
                &[],
                &[],
            );
            // Compute z[ji] = scale * x @ A^T and dz[ji] = scale * dy @ B in parallel across sites.
            let mut ds_idx = 0usize;
            for &(bdy, _, _, out_dim, _, _, _, _, ref l_info) in &resolved {
                if let Some((aw, _, bw_p, _, bz, bdz, rank, scale)) = *l_info {
                    self.record_f32_mm(
                        ds_idx, bx, aw, bz,
                        F32MmParams { m: t as u32, n: rank as u32, k: in_dim as u32, flags: F32_MM_TRANS_B, a_off: 0, b_off: 0, c_off: 0, alpha: scale },
                    );
                    ds_idx += 1;
                    self.record_f32_mm(
                        ds_idx, bdy, bw_p, bdz,
                        F32MmParams { m: t as u32, n: rank as u32, k: out_dim as u32, flags: 0, a_off: 0, b_off: 0, c_off: 0, alpha: scale },
                    );
                    ds_idx += 1;
                }
            }
            d.cmd_pipeline_barrier(
                self.cmd_buf,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::DependencyFlags::empty(),
                &mid,
                &[],
                &[],
            );
            // Accumulate g_b += dy^T @ z and g_a += dz^T @ x (disjoint per site).
            for &(bdy, _, _, out_dim, _, _, _, _, ref l_info) in &resolved {
                if let Some((_, ag, _, bg, bz, bdz, rank, _)) = *l_info {
                    self.record_f32_mm(
                        ds_idx, bdy, bz, bg,
                        F32MmParams { m: out_dim as u32, n: rank as u32, k: t as u32, flags: F32_MM_TRANS_A | F32_MM_ACC_OUT, a_off: 0, b_off: 0, c_off: 0, alpha: 1.0 },
                    );
                    ds_idx += 1;
                    self.record_f32_mm(
                        ds_idx, bdz, bx, ag,
                        F32MmParams { m: rank as u32, n: in_dim as u32, k: t as u32, flags: F32_MM_TRANS_A | F32_MM_ACC_OUT, a_off: 0, b_off: 0, c_off: 0, alpha: 1.0 },
                    );
                    ds_idx += 1;
                }
            }
            // Accumulate dx += dz[ji] @ A[ji] sequentially (shared `bdx` target).
            let mut first_dx = true;
            for &(_, _, _, _, _, _, _, _, ref l_info) in &resolved {
                if let Some((aw, _, _, _, _, bdz, rank, _)) = *l_info {
                    if !first_dx {
                        d.cmd_pipeline_barrier(
                            self.cmd_buf,
                            vk::PipelineStageFlags::COMPUTE_SHADER,
                            vk::PipelineStageFlags::COMPUTE_SHADER,
                            vk::DependencyFlags::empty(),
                            &mid,
                            &[],
                            &[],
                        );
                    }
                    first_dx = false;
                    self.record_f32_mm(
                        ds_idx, bdz, aw, bdx,
                        F32MmParams { m: t as u32, n: in_dim as u32, k: rank as u32, flags: F32_MM_ACC_OUT, a_off: 0, b_off: 0, c_off: 0, alpha: 1.0 },
                    );
                    ds_idx += 1;
                }
            }
            let end_b = [vk::MemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                .dst_access_mask(vk::AccessFlags::HOST_READ)];
            d.cmd_pipeline_barrier(
                self.cmd_buf,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::PipelineStageFlags::HOST,
                vk::DependencyFlags::empty(),
                &end_b,
                &[],
                &[],
            );
        }
        self.submit_and_wait_cmd()?;
        st.counters.dispatches += 1;
        let t_cvt2 = Instant::now();
        copy_f32_to_f64(st.scratch_out.as_ref().unwrap().ptr as *const f32, dx);
        st.counters.cvt_ms += t_cvt2.elapsed().as_secs_f64() * 1e3;
        st.counters.mm_bwd_ms += t_total.elapsed().as_secs_f64() * 1e3;
        Ok(())
    }

    /// Run TailFusion `fc_down` (`[n_items, in_d] @ [r, in_d]^T`), SiLU, and `fc_up`
    /// (`[n_items, r] @ [d, r]^T`) on GPU-resident `fc_down`/`fc_up` weights.
    #[allow(clippy::too_many_arguments)]
    pub fn tail_fusion_fc_fwd(
        &self,
        fc_down: &[f32],
        fc_up: &[f32],
        normed_all: &[f64],
        n_items: usize,
        in_d: usize,
        r: usize,
        d: usize,
    ) -> Result<(Vec<f64>, Vec<f64>, Vec<f64>)> {
        let discrete = self.is_discrete_vram();
        let bytes_a = n_items * in_d * 4;
        let bytes_b = n_items * r * 4;
        let bytes_c = n_items * d * 4;
        let mut st = self.state.borrow_mut();
        let down_buf = st.train.params.get(&(fc_down.as_ptr() as usize, fc_down.len()))
            .ok_or_else(|| anyhow::anyhow!("fc_down not registered on GPU"))?.w.buf;
        let up_buf = st.train.params.get(&(fc_up.as_ptr() as usize, fc_up.len()))
            .ok_or_else(|| anyhow::anyhow!("fc_up not registered on GPU"))?.w.buf;
        let (a_buf, b_buf, c_buf) = if discrete {
            (
                self.ensure_dev_buf(&mut st.train.tf_a, bytes_a)?,
                self.ensure_dev_buf(&mut st.train.tf_b, bytes_b)?,
                self.ensure_dev_buf(&mut st.train.tf_c, bytes_c)?,
            )
        } else {
            let prefer_host = [
                vk::MemoryPropertyFlags::HOST_VISIBLE
                    | vk::MemoryPropertyFlags::HOST_COHERENT
                    | vk::MemoryPropertyFlags::HOST_CACHED,
                vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
            ];
            (
                ensure_head_buf(&self.gpu, &mut st.train.tf_a, bytes_a, &prefer_host)?.buf,
                ensure_head_buf(&self.gpu, &mut st.train.tf_b, bytes_b, &prefer_host)?.buf,
                ensure_head_buf(&self.gpu, &mut st.train.tf_c, bytes_c, &prefer_host)?.buf,
            )
        };

        let s_buf = if discrete {
            let stage = Self::ensure_host_stage(
                &self.gpu,
                &mut st.host_stage,
                bytes_a.max(bytes_b).max(bytes_c),
            )?;
            copy_f64_to_f32(normed_all, stage.ptr as *mut f32);
            stage.buf
        } else {
            copy_f64_to_f32(normed_all, st.train.tf_a.as_ref().unwrap().ptr as *mut f32);
            vk::Buffer::null()
        };
        std::sync::atomic::fence(std::sync::atomic::Ordering::Release);
        let dev = &self.gpu.device;
        unsafe {
            dev.reset_command_buffer(self.cmd_buf, vk::CommandBufferResetFlags::empty())
                .map_err(|e| anyhow::anyhow!("reset_command_buffer(tff1): {e:?}"))?;
            dev.begin_command_buffer(
                self.cmd_buf,
                &vk::CommandBufferBeginInfo::default()
                    .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
            )
            .map_err(|e| anyhow::anyhow!("begin_command_buffer(tff1): {e:?}"))?;
            if discrete {
                self.cmd_copy_and_barrier_to_compute(&[(s_buf, 0, a_buf, 0, bytes_a as u64)]);
            }
            self.record_f32_mm(
                0, a_buf, down_buf, b_buf,
                F32MmParams { m: n_items as u32, n: r as u32, k: in_d as u32, flags: F32_MM_TRANS_B, a_off: 0, b_off: 0, c_off: 0, alpha: 1.0 },
            );
            if discrete {
                self.cmd_barrier_and_copy_to_host(&[(b_buf, 0, s_buf, 0, bytes_b as u64)]);
            } else {
                self.cmd_barrier_and_copy_to_host(&[]);
            }
        }
        self.submit_and_wait_cmd()?;
        st.counters.dispatches += 1;

        let h_pre = if discrete {
            copy_f32_to_f64_vec(st.host_stage.as_ref().unwrap().ptr as *const f32, n_items * r)
        } else {
            copy_f32_to_f64_vec(st.train.tf_b.as_ref().unwrap().ptr as *const f32, n_items * r)
        };
        let h_act: Vec<f64> = h_pre
            .iter()
            .map(|&v| {
                let s = if v >= 0.0 { 1.0 / (1.0 + (-v).exp()) } else { let e = v.exp(); e / (1.0 + e) };
                v * s
            })
            .collect();
        if discrete {
            copy_f64_to_f32(&h_act, st.host_stage.as_ref().unwrap().ptr as *mut f32);
        } else {
            copy_f64_to_f32(&h_act, st.train.tf_b.as_ref().unwrap().ptr as *mut f32);
        }
        std::sync::atomic::fence(std::sync::atomic::Ordering::Release);
        unsafe {
            dev.reset_command_buffer(self.cmd_buf, vk::CommandBufferResetFlags::empty())
                .map_err(|e| anyhow::anyhow!("reset_command_buffer(tff2): {e:?}"))?;
            dev.begin_command_buffer(
                self.cmd_buf,
                &vk::CommandBufferBeginInfo::default()
                    .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
            )
            .map_err(|e| anyhow::anyhow!("begin_command_buffer(tff2): {e:?}"))?;
            if discrete {
                self.cmd_copy_and_barrier_to_compute(&[(s_buf, 0, b_buf, 0, bytes_b as u64)]);
            }
            self.record_f32_mm(
                0, b_buf, up_buf, c_buf,
                F32MmParams { m: n_items as u32, n: d as u32, k: r as u32, flags: F32_MM_TRANS_B, a_off: 0, b_off: 0, c_off: 0, alpha: 1.0 },
            );
            if discrete {
                self.cmd_barrier_and_copy_to_host(&[(c_buf, 0, s_buf, 0, bytes_c as u64)]);
            } else {
                self.cmd_barrier_and_copy_to_host(&[]);
            }
        }
        self.submit_and_wait_cmd()?;
        st.counters.dispatches += 1;
        let ctx_raw = if discrete {
            copy_f32_to_f64_vec(st.host_stage.as_ref().unwrap().ptr as *const f32, n_items * d)
        } else {
            copy_f32_to_f64_vec(st.train.tf_c.as_ref().unwrap().ptr as *const f32, n_items * d)
        };
        Ok((h_pre, h_act, ctx_raw))
    }

    /// Run TailFusion `fc_up` and `fc_down` backward on GPU, accumulating `g_fc_up`/`g_fc_down`
    /// straight in VRAM and returning `d_normed_taps_all` (`[n_items, in_d]`).
    #[allow(clippy::too_many_arguments)]
    pub fn tail_fusion_fc_bwd(
        &self,
        fc_down: &[f32],
        fc_up: &[f32],
        normed_all: &[f64],
        h_pre_all: &[f64],
        h_act_all: &[f64],
        d_ctx_raw_all: &[f64],
        n_items: usize,
        in_d: usize,
        r: usize,
        d: usize,
    ) -> Result<Vec<f64>> {
        let discrete = self.is_discrete_vram();
        let bytes_a = n_items * in_d * 4;
        let bytes_b = n_items * r * 4;
        let bytes_c = n_items * d * 4;
        let mut st = self.state.borrow_mut();
        let (down_w, down_g) = {
            let p = st.train.params.get(&(fc_down.as_ptr() as usize, fc_down.len()))
                .ok_or_else(|| anyhow::anyhow!("fc_down not registered on GPU"))?;
            (p.w.buf, p.g.buf)
        };
        let (up_w, up_g) = {
            let p = st.train.params.get(&(fc_up.as_ptr() as usize, fc_up.len()))
                .ok_or_else(|| anyhow::anyhow!("fc_up not registered on GPU"))?;
            (p.w.buf, p.g.buf)
        };
        let (a_buf, b_buf, c_buf, dha_buf) = if discrete {
            (
                self.ensure_dev_buf(&mut st.train.tf_a, bytes_a)?,
                self.ensure_dev_buf(&mut st.train.tf_b, bytes_b)?,
                self.ensure_dev_buf(&mut st.train.tf_c, bytes_c)?,
                self.ensure_dev_buf(&mut st.dev_out, bytes_b.max(bytes_a))?,
            )
        } else {
            let prefer_host = [
                vk::MemoryPropertyFlags::HOST_VISIBLE
                    | vk::MemoryPropertyFlags::HOST_COHERENT
                    | vk::MemoryPropertyFlags::HOST_CACHED,
                vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
            ];
            (
                ensure_head_buf(&self.gpu, &mut st.train.tf_a, bytes_a, &prefer_host)?.buf,
                ensure_head_buf(&self.gpu, &mut st.train.tf_b, bytes_b, &prefer_host)?.buf,
                ensure_head_buf(&self.gpu, &mut st.train.tf_c, bytes_c, &prefer_host)?.buf,
                Self::ensure_scratch_slot(&self.gpu, &mut st.train.lora_z[0], bytes_b)?.buf,
            )
        };

        let off_c1 = bytes_b.next_multiple_of(16);
        let off_b2 = bytes_a.next_multiple_of(16);
        let s_buf = if discrete {
            let need_stage = (off_c1 + bytes_c).max(off_b2 + bytes_b);
            let stage = Self::ensure_host_stage(&self.gpu, &mut st.host_stage, need_stage)?;
            copy_f64_to_f32(h_act_all, stage.ptr as *mut f32);
            copy_f64_to_f32(d_ctx_raw_all, unsafe { stage.ptr.add(off_c1) as *mut f32 });
            stage.buf
        } else {
            copy_f64_to_f32(h_act_all, st.train.tf_b.as_ref().unwrap().ptr as *mut f32);
            copy_f64_to_f32(d_ctx_raw_all, st.train.tf_c.as_ref().unwrap().ptr as *mut f32);
            vk::Buffer::null()
        };
        std::sync::atomic::fence(std::sync::atomic::Ordering::Release);
        let dev = &self.gpu.device;
        unsafe {
            dev.reset_command_buffer(self.cmd_buf, vk::CommandBufferResetFlags::empty())
                .map_err(|e| anyhow::anyhow!("reset_command_buffer(tfb1): {e:?}"))?;
            dev.begin_command_buffer(
                self.cmd_buf,
                &vk::CommandBufferBeginInfo::default()
                    .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
            )
            .map_err(|e| anyhow::anyhow!("begin_command_buffer(tfb1): {e:?}"))?;
            if discrete {
                self.cmd_copy_and_barrier_to_compute(&[
                    (s_buf, 0, b_buf, 0, bytes_b as u64),
                    (s_buf, off_c1 as u64, c_buf, 0, bytes_c as u64),
                ]);
            }
            self.record_f32_mm(
                0, c_buf, b_buf, up_g,
                F32MmParams { m: d as u32, n: r as u32, k: n_items as u32, flags: F32_MM_TRANS_A | F32_MM_ACC_OUT, a_off: 0, b_off: 0, c_off: 0, alpha: 1.0 },
            );
            self.record_f32_mm(
                1, c_buf, up_w, dha_buf,
                F32MmParams { m: n_items as u32, n: r as u32, k: d as u32, flags: 0, a_off: 0, b_off: 0, c_off: 0, alpha: 1.0 },
            );
            if discrete {
                self.cmd_barrier_and_copy_to_host(&[(dha_buf, 0, s_buf, 0, bytes_b as u64)]);
            } else {
                self.cmd_barrier_and_copy_to_host(&[]);
            }
        }
        self.submit_and_wait_cmd()?;
        st.counters.dispatches += 1;

        let d_h_act = if discrete {
            copy_f32_to_f64_vec(st.host_stage.as_ref().unwrap().ptr as *const f32, n_items * r)
        } else {
            copy_f32_to_f64_vec(st.train.lora_z[0].as_ref().unwrap().ptr as *const f32, n_items * r)
        };
        let d_h_pre: Vec<f64> = h_pre_all
            .iter()
            .zip(&d_h_act)
            .map(|(&x, &dha)| {
                let s = if x >= 0.0 { 1.0 / (1.0 + (-x).exp()) } else { let e = x.exp(); e / (1.0 + e) };
                dha * s * (1.0 + x * (1.0 - s))
            })
            .collect();

        let dnt_buf = if discrete {
            let s_ptr = st.host_stage.as_ref().unwrap().ptr;
            copy_f64_to_f32(normed_all, s_ptr as *mut f32);
            copy_f64_to_f32(&d_h_pre, unsafe { s_ptr.add(off_b2) as *mut f32 });
            dha_buf
        } else {
            copy_f64_to_f32(normed_all, st.train.tf_a.as_ref().unwrap().ptr as *mut f32);
            copy_f64_to_f32(&d_h_pre, st.train.tf_b.as_ref().unwrap().ptr as *mut f32);
            Self::ensure_scratch_slot(&self.gpu, &mut st.train.lora_dz[0], bytes_a)?.buf
        };
        std::sync::atomic::fence(std::sync::atomic::Ordering::Release);
        unsafe {
            dev.reset_command_buffer(self.cmd_buf, vk::CommandBufferResetFlags::empty())
                .map_err(|e| anyhow::anyhow!("reset_command_buffer(tfb2): {e:?}"))?;
            dev.begin_command_buffer(
                self.cmd_buf,
                &vk::CommandBufferBeginInfo::default()
                    .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
            )
            .map_err(|e| anyhow::anyhow!("begin_command_buffer(tfb2): {e:?}"))?;
            if discrete {
                self.cmd_copy_and_barrier_to_compute(&[
                    (s_buf, 0, a_buf, 0, bytes_a as u64),
                    (s_buf, off_b2 as u64, b_buf, 0, bytes_b as u64),
                ]);
            }
            self.record_f32_mm(
                0, b_buf, a_buf, down_g,
                F32MmParams { m: r as u32, n: in_d as u32, k: n_items as u32, flags: F32_MM_TRANS_A | F32_MM_ACC_OUT, a_off: 0, b_off: 0, c_off: 0, alpha: 1.0 },
            );
            self.record_f32_mm(
                1, b_buf, down_w, dnt_buf,
                F32MmParams { m: n_items as u32, n: in_d as u32, k: r as u32, flags: 0, a_off: 0, b_off: 0, c_off: 0, alpha: 1.0 },
            );
            if discrete {
                self.cmd_barrier_and_copy_to_host(&[(dnt_buf, 0, s_buf, 0, bytes_a as u64)]);
            } else {
                self.cmd_barrier_and_copy_to_host(&[]);
            }
        }
        self.submit_and_wait_cmd()?;
        st.counters.dispatches += 1;
        if discrete {
            Ok(copy_f32_to_f64_vec(st.host_stage.as_ref().unwrap().ptr as *const f32, n_items * in_d))
        } else {
            Ok(copy_f32_to_f64_vec(st.train.lora_dz[0].as_ref().unwrap().ptr as *const f32, n_items * in_d))
        }
    }

    /// Compute `C[m, n] = alpha * A[k, m]^T @ B[k, n]` on the Vulkan GPU using the tiled
    /// `glimmer_f32_mm` compute shader (`F32_MM_TRANS_A`) into the reusable UMA scratch buffer
    /// `tf_c`, then pass the mapped `&[f32]` slice directly to `f` with zero extra copy.
    #[allow(clippy::too_many_arguments)]
    pub fn matmul_at_b_f32_with<F, R>(
        &self,
        a: &[f64],
        b: &[f64],
        m: usize,
        n: usize,
        k: usize,
        alpha: f32,
        f: F,
    ) -> Result<R>
    where
        F: FnOnce(&[f32]) -> R,
    {
        if m == 0 || n == 0 {
            return Ok(f(&[]));
        }
        if a.len() != k * m || b.len() != k * n {
            anyhow::bail!(
                "matmul_at_b_f32_with shape mismatch: a={} (expect {}), b={} (expect {})",
                a.len(),
                k * m,
                b.len(),
                k * n
            );
        }
        let discrete = self.is_discrete_vram();
        let bytes_a = (k * m).max(1) * 4;
        let bytes_b = (k * n).max(1) * 4;
        let bytes_c = (m * n).max(1) * 4;
        let mut st = self.state.borrow_mut();
        let (a_buf, b_buf, c_buf) = if discrete {
            (
                self.ensure_dev_buf(&mut st.train.tf_a, bytes_a)?,
                self.ensure_dev_buf(&mut st.train.tf_b, bytes_b)?,
                self.ensure_dev_buf(&mut st.train.tf_c, bytes_c)?,
            )
        } else {
            let prefer_host = [
                vk::MemoryPropertyFlags::HOST_VISIBLE
                    | vk::MemoryPropertyFlags::HOST_COHERENT
                    | vk::MemoryPropertyFlags::HOST_CACHED,
                vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
            ];
            (
                ensure_head_buf(&self.gpu, &mut st.train.tf_a, bytes_a, &prefer_host)?.buf,
                ensure_head_buf(&self.gpu, &mut st.train.tf_b, bytes_b, &prefer_host)?.buf,
                ensure_head_buf(&self.gpu, &mut st.train.tf_c, bytes_c, &prefer_host)?.buf,
            )
        };
        let off_b = bytes_a.next_multiple_of(16);
        let s_buf = if discrete {
            let stage = Self::ensure_host_stage(
                &self.gpu,
                &mut st.host_stage,
                (off_b + bytes_b).max(bytes_c),
            )?;
            copy_f64_to_f32(a, stage.ptr as *mut f32);
            copy_f64_to_f32(b, unsafe { stage.ptr.add(off_b) as *mut f32 });
            stage.buf
        } else {
            copy_f64_to_f32(a, st.train.tf_a.as_ref().unwrap().ptr as *mut f32);
            copy_f64_to_f32(b, st.train.tf_b.as_ref().unwrap().ptr as *mut f32);
            vk::Buffer::null()
        };
        std::sync::atomic::fence(std::sync::atomic::Ordering::Release);
        let dev = &self.gpu.device;
        unsafe {
            dev.reset_command_buffer(self.cmd_buf, vk::CommandBufferResetFlags::empty())
                .map_err(|e| anyhow::anyhow!("reset_command_buffer(at_b): {e:?}"))?;
            dev.begin_command_buffer(
                self.cmd_buf,
                &vk::CommandBufferBeginInfo::default()
                    .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
            )
            .map_err(|e| anyhow::anyhow!("begin_command_buffer(at_b): {e:?}"))?;
            if discrete {
                self.cmd_copy_and_barrier_to_compute(&[
                    (s_buf, 0, a_buf, 0, (k * m * 4) as u64),
                    (s_buf, off_b as u64, b_buf, 0, (k * n * 4) as u64),
                ]);
            }
            self.record_f32_mm(
                0,
                a_buf,
                b_buf,
                c_buf,
                F32MmParams {
                    m: m as u32,
                    n: n as u32,
                    k: k as u32,
                    flags: F32_MM_TRANS_A,
                    a_off: 0,
                    b_off: 0,
                    c_off: 0,
                    alpha,
                },
            );
            if discrete {
                self.cmd_barrier_and_copy_to_host(&[(c_buf, 0, s_buf, 0, (m * n * 4) as u64)]);
            } else {
                self.cmd_barrier_and_copy_to_host(&[]);
            }
        }
        self.submit_and_wait_cmd()?;
        st.counters.dispatches += 1;
        std::sync::atomic::fence(std::sync::atomic::Ordering::Acquire);
        let c_ptr = if discrete {
            st.host_stage.as_ref().unwrap().ptr as *const f32
        } else {
            st.train.tf_c.as_ref().unwrap().ptr as *const f32
        };
        let c_slice = unsafe { std::slice::from_raw_parts(c_ptr, m * n) };
        Ok(f(c_slice))
    }

    /// Fused 1-submit GPU forward matmuls for a `GlimmerLoopCtrls` site:
    ///   `z[t, r] = cat[t, 2h] @ down[r, 2h]^T`
    ///   `g_lin[t, h] = z[t, r] @ gain[h, r]^T`
    ///   `f_lin[t, h] = z[t, r] @ forget[h, r]^T`
    #[allow(clippy::too_many_arguments)]
    pub fn loop_ctrl_fwd_mm(
        &self,
        cat: &[f64],
        down: &[f32],
        gain: &[f32],
        forget: &[f32],
        t: usize,
        h: usize,
        r: usize,
    ) -> Result<(Vec<f64>, Vec<f64>, Vec<f64>)> {
        let two_h = 2 * h;
        if t == 0 || h == 0 || r == 0 {
            return Ok((vec![0.0; t * r], vec![0.0; t * h], vec![0.0; t * h]));
        }
        if cat.len() != t * two_h || down.len() != r * two_h || gain.len() != h * r || forget.len() != h * r {
            bail!(
                "loop_ctrl_fwd_mm shape mismatch: t={t} h={h} r={r} cat={} down={} gain={} forget={}",
                cat.len(), down.len(), gain.len(), forget.len()
            );
        }
        let a_elems = t * two_h;
        let b_off_gain = (r * two_h).next_multiple_of(4);
        let b_off_forget = (b_off_gain + h * r).next_multiple_of(4);
        let b_elems = b_off_forget + h * r;
        let c_off_gl = (t * r).next_multiple_of(4);
        let c_off_fl = (c_off_gl + t * h).next_multiple_of(4);
        let c_elems = c_off_fl + t * h;

        let a_bytes = a_elems * 4;
        let b_bytes = b_elems * 4;
        let c_bytes = c_elems * 4;
        let stage_off_b = a_bytes.next_multiple_of(16);

        let discrete = self.is_discrete_vram();
        let mut st = self.state.borrow_mut();
        let (a_buf, b_buf, c_buf) = if discrete {
            (
                self.ensure_dev_buf(&mut st.train.tf_a, a_bytes)?,
                self.ensure_dev_buf(&mut st.train.tf_b, b_bytes)?,
                self.ensure_dev_buf(&mut st.train.tf_c, c_bytes)?,
            )
        } else {
            let prefer_host = [
                vk::MemoryPropertyFlags::HOST_VISIBLE
                    | vk::MemoryPropertyFlags::HOST_COHERENT
                    | vk::MemoryPropertyFlags::HOST_CACHED,
                vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
            ];
            (
                ensure_head_buf(&self.gpu, &mut st.train.tf_a, a_bytes, &prefer_host)?.buf,
                ensure_head_buf(&self.gpu, &mut st.train.tf_b, b_bytes, &prefer_host)?.buf,
                ensure_head_buf(&self.gpu, &mut st.train.tf_c, c_bytes, &prefer_host)?.buf,
            )
        };
        let s_buf = if discrete {
            let stage = Self::ensure_host_stage(&self.gpu, &mut st.host_stage, (stage_off_b + b_bytes).max(c_bytes))?;
            copy_f64_to_f32(cat, stage.ptr as *mut f32);
            unsafe {
                let bp = stage.ptr.add(stage_off_b) as *mut f32;
                std::ptr::copy_nonoverlapping(down.as_ptr(), bp, down.len());
                std::ptr::copy_nonoverlapping(gain.as_ptr(), bp.add(b_off_gain), gain.len());
                std::ptr::copy_nonoverlapping(forget.as_ptr(), bp.add(b_off_forget), forget.len());
            }
            stage.buf
        } else {
            copy_f64_to_f32(cat, st.train.tf_a.as_ref().unwrap().ptr as *mut f32);
            unsafe {
                let bp = st.train.tf_b.as_ref().unwrap().ptr as *mut f32;
                std::ptr::copy_nonoverlapping(down.as_ptr(), bp, down.len());
                std::ptr::copy_nonoverlapping(gain.as_ptr(), bp.add(b_off_gain), gain.len());
                std::ptr::copy_nonoverlapping(forget.as_ptr(), bp.add(b_off_forget), forget.len());
            }
            vk::Buffer::null()
        };
        std::sync::atomic::fence(std::sync::atomic::Ordering::Release);

        let dev = &self.gpu.device;
        unsafe {
            dev.reset_command_buffer(self.cmd_buf, vk::CommandBufferResetFlags::empty())
                .map_err(|e| anyhow::anyhow!("reset_command_buffer(ctrl_fwd): {e:?}"))?;
            dev.begin_command_buffer(
                self.cmd_buf,
                &vk::CommandBufferBeginInfo::default()
                    .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
            )
            .map_err(|e| anyhow::anyhow!("begin_command_buffer(ctrl_fwd): {e:?}"))?;
            if discrete {
                self.cmd_copy_and_barrier_to_compute(&[
                    (s_buf, 0, a_buf, 0, a_bytes as u64),
                    (s_buf, stage_off_b as u64, b_buf, 0, b_bytes as u64),
                ]);
            }
            // 1. z[t, r] = cat[t, 2h] @ down[r, 2h]^T
            self.record_f32_mm(
                0,
                a_buf,
                b_buf,
                c_buf,
                F32MmParams {
                    m: t as u32,
                    n: r as u32,
                    k: two_h as u32,
                    flags: F32_MM_TRANS_B,
                    a_off: 0,
                    b_off: 0,
                    c_off: 0,
                    alpha: 1.0,
                },
            );
            let mid_b = [vk::MemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                .dst_access_mask(vk::AccessFlags::SHADER_READ)];
            dev.cmd_pipeline_barrier(
                self.cmd_buf,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::DependencyFlags::empty(),
                &mid_b,
                &[],
                &[],
            );
            // 2. g_lin[t, h] = z[t, r] @ gain[h, r]^T
            self.record_f32_mm(
                1,
                c_buf,
                b_buf,
                c_buf,
                F32MmParams {
                    m: t as u32,
                    n: h as u32,
                    k: r as u32,
                    flags: F32_MM_TRANS_B,
                    a_off: 0,
                    b_off: b_off_gain as u32,
                    c_off: c_off_gl as u32,
                    alpha: 1.0,
                },
            );
            // 3. f_lin[t, h] = z[t, r] @ forget[h, r]^T
            self.record_f32_mm(
                2,
                c_buf,
                b_buf,
                c_buf,
                F32MmParams {
                    m: t as u32,
                    n: h as u32,
                    k: r as u32,
                    flags: F32_MM_TRANS_B,
                    a_off: 0,
                    b_off: b_off_forget as u32,
                    c_off: c_off_fl as u32,
                    alpha: 1.0,
                },
            );
            if discrete {
                self.cmd_barrier_and_copy_to_host(&[(c_buf, 0, s_buf, 0, c_bytes as u64)]);
            } else {
                self.cmd_barrier_and_copy_to_host(&[]);
            }
        }
        self.submit_and_wait_cmd()?;
        st.counters.dispatches += 1;
        std::sync::atomic::fence(std::sync::atomic::Ordering::Acquire);
        let c_ptr = if discrete {
            st.host_stage.as_ref().unwrap().ptr as *const f32
        } else {
            st.train.tf_c.as_ref().unwrap().ptr as *const f32
        };
        let z = copy_f32_to_f64_vec(c_ptr, t * r);
        let g_lin = copy_f32_to_f64_vec(unsafe { c_ptr.add(c_off_gl) }, t * h);
        let f_lin = copy_f32_to_f64_vec(unsafe { c_ptr.add(c_off_fl) }, t * h);
        Ok((z, g_lin, f_lin))
    }

    /// Fused 1-submit GPU backward matmuls for a `GlimmerLoopCtrls` site:
    ///   `g_gain   += d_g_lin^T @ z`
    ///   `g_forget += d_f_lin^T @ z`
    ///   `d_z       = d_g_lin @ gain + d_f_lin @ forget`
    ///   `g_down   += d_z^T @ cat`
    ///   `d_cat     = d_z @ down`
    #[allow(clippy::too_many_arguments)]
    pub fn loop_ctrl_bwd_mm(
        &self,
        d_g_lin: &[f64],
        d_f_lin: &[f64],
        z: &[f64],
        cat: &[f64],
        down: &[f32],
        gain: &[f32],
        forget: &[f32],
        t: usize,
        h: usize,
        r: usize,
        g_down: &mut [f64],
        g_gain: &mut [f64],
        g_forget: &mut [f64],
    ) -> Result<Vec<f64>> {
        let two_h = 2 * h;
        if t == 0 || h == 0 || r == 0 {
            return Ok(vec![0.0; t * two_h]);
        }
        if d_g_lin.len() != t * h
            || d_f_lin.len() != t * h
            || z.len() != t * r
            || cat.len() != t * two_h
            || down.len() != r * two_h
            || gain.len() != h * r
            || forget.len() != h * r
            || g_down.len() != r * two_h
            || g_gain.len() != h * r
            || g_forget.len() != h * r
        {
            bail!("loop_ctrl_bwd_mm shape mismatch: t={t} h={h} r={r}");
        }
        let a_off_df = (t * h).next_multiple_of(4);
        let a_off_z = (a_off_df + t * h).next_multiple_of(4);
        let a_off_cat = (a_off_z + t * r).next_multiple_of(4);
        let a_elems = a_off_cat + t * two_h;

        let b_off_gain = (r * two_h).next_multiple_of(4);
        let b_off_forget = (b_off_gain + h * r).next_multiple_of(4);
        let b_elems = b_off_forget + h * r;

        let c_off_gf = (h * r).next_multiple_of(4);
        let c_off_gd = (c_off_gf + h * r).next_multiple_of(4);
        let c_off_dcat = (c_off_gd + r * two_h).next_multiple_of(4);
        let c_dl_elems = c_off_dcat + t * two_h;
        let c_off_dz = c_dl_elems.next_multiple_of(4);
        let c_elems = c_off_dz + t * r;

        let a_bytes = a_elems * 4;
        let b_bytes = b_elems * 4;
        let c_bytes = c_elems * 4;
        let c_dl_bytes = c_dl_elems * 4;
        let stage_off_b = a_bytes.next_multiple_of(16);

        let discrete = self.is_discrete_vram();
        let mut st = self.state.borrow_mut();
        let (a_buf, b_buf, c_buf) = if discrete {
            (
                self.ensure_dev_buf(&mut st.train.tf_a, a_bytes)?,
                self.ensure_dev_buf(&mut st.train.tf_b, b_bytes)?,
                self.ensure_dev_buf(&mut st.train.tf_c, c_bytes)?,
            )
        } else {
            let prefer_host = [
                vk::MemoryPropertyFlags::HOST_VISIBLE
                    | vk::MemoryPropertyFlags::HOST_COHERENT
                    | vk::MemoryPropertyFlags::HOST_CACHED,
                vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
            ];
            (
                ensure_head_buf(&self.gpu, &mut st.train.tf_a, a_bytes, &prefer_host)?.buf,
                ensure_head_buf(&self.gpu, &mut st.train.tf_b, b_bytes, &prefer_host)?.buf,
                ensure_head_buf(&self.gpu, &mut st.train.tf_c, c_bytes, &prefer_host)?.buf,
            )
        };
        let s_buf = if discrete {
            let stage = Self::ensure_host_stage(&self.gpu, &mut st.host_stage, (stage_off_b + b_bytes).max(c_dl_bytes))?;
            let ap = stage.ptr as *mut f32;
            copy_f64_to_f32(d_g_lin, ap);
            copy_f64_to_f32(d_f_lin, unsafe { ap.add(a_off_df) });
            copy_f64_to_f32(z, unsafe { ap.add(a_off_z) });
            copy_f64_to_f32(cat, unsafe { ap.add(a_off_cat) });
            unsafe {
                let bp = stage.ptr.add(stage_off_b) as *mut f32;
                std::ptr::copy_nonoverlapping(down.as_ptr(), bp, down.len());
                std::ptr::copy_nonoverlapping(gain.as_ptr(), bp.add(b_off_gain), gain.len());
                std::ptr::copy_nonoverlapping(forget.as_ptr(), bp.add(b_off_forget), forget.len());
            }
            stage.buf
        } else {
            let ap = st.train.tf_a.as_ref().unwrap().ptr as *mut f32;
            copy_f64_to_f32(d_g_lin, ap);
            copy_f64_to_f32(d_f_lin, unsafe { ap.add(a_off_df) });
            copy_f64_to_f32(z, unsafe { ap.add(a_off_z) });
            copy_f64_to_f32(cat, unsafe { ap.add(a_off_cat) });
            unsafe {
                let bp = st.train.tf_b.as_ref().unwrap().ptr as *mut f32;
                std::ptr::copy_nonoverlapping(down.as_ptr(), bp, down.len());
                std::ptr::copy_nonoverlapping(gain.as_ptr(), bp.add(b_off_gain), gain.len());
                std::ptr::copy_nonoverlapping(forget.as_ptr(), bp.add(b_off_forget), forget.len());
            }
            vk::Buffer::null()
        };
        std::sync::atomic::fence(std::sync::atomic::Ordering::Release);

        let dev = &self.gpu.device;
        unsafe {
            dev.reset_command_buffer(self.cmd_buf, vk::CommandBufferResetFlags::empty())
                .map_err(|e| anyhow::anyhow!("reset_command_buffer(ctrl_bwd): {e:?}"))?;
            dev.begin_command_buffer(
                self.cmd_buf,
                &vk::CommandBufferBeginInfo::default()
                    .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
            )
            .map_err(|e| anyhow::anyhow!("begin_command_buffer(ctrl_bwd): {e:?}"))?;
            if discrete {
                self.cmd_copy_and_barrier_to_compute(&[
                    (s_buf, 0, a_buf, 0, a_bytes as u64),
                    (s_buf, stage_off_b as u64, b_buf, 0, b_bytes as u64),
                ]);
            }
            // Wave 1: dg_gain, dg_forget, d_z (part 1)
            self.record_f32_mm(
                0,
                a_buf,
                a_buf,
                c_buf,
                F32MmParams {
                    m: h as u32,
                    n: r as u32,
                    k: t as u32,
                    flags: F32_MM_TRANS_A,
                    a_off: 0,
                    b_off: a_off_z as u32,
                    c_off: 0,
                    alpha: 1.0,
                },
            );
            self.record_f32_mm(
                1,
                a_buf,
                a_buf,
                c_buf,
                F32MmParams {
                    m: h as u32,
                    n: r as u32,
                    k: t as u32,
                    flags: F32_MM_TRANS_A,
                    a_off: a_off_df as u32,
                    b_off: a_off_z as u32,
                    c_off: c_off_gf as u32,
                    alpha: 1.0,
                },
            );
            self.record_f32_mm(
                2,
                a_buf,
                b_buf,
                c_buf,
                F32MmParams {
                    m: t as u32,
                    n: r as u32,
                    k: h as u32,
                    flags: 0,
                    a_off: 0,
                    b_off: b_off_gain as u32,
                    c_off: c_off_dz as u32,
                    alpha: 1.0,
                },
            );
            let rw_b = [vk::MemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                .dst_access_mask(vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE)];
            dev.cmd_pipeline_barrier(
                self.cmd_buf,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::DependencyFlags::empty(),
                &rw_b,
                &[],
                &[],
            );
            // Wave 2: d_z += d_f_lin @ forget
            self.record_f32_mm(
                3,
                a_buf,
                b_buf,
                c_buf,
                F32MmParams {
                    m: t as u32,
                    n: r as u32,
                    k: h as u32,
                    flags: F32_MM_ACC_OUT,
                    a_off: a_off_df as u32,
                    b_off: b_off_forget as u32,
                    c_off: c_off_dz as u32,
                    alpha: 1.0,
                },
            );
            let r_b = [vk::MemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                .dst_access_mask(vk::AccessFlags::SHADER_READ)];
            dev.cmd_pipeline_barrier(
                self.cmd_buf,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::DependencyFlags::empty(),
                &r_b,
                &[],
                &[],
            );
            // Wave 3: dg_down = d_z^T @ cat, d_cat = d_z @ down
            self.record_f32_mm(
                4,
                c_buf,
                a_buf,
                c_buf,
                F32MmParams {
                    m: r as u32,
                    n: two_h as u32,
                    k: t as u32,
                    flags: F32_MM_TRANS_A,
                    a_off: c_off_dz as u32,
                    b_off: a_off_cat as u32,
                    c_off: c_off_gd as u32,
                    alpha: 1.0,
                },
            );
            self.record_f32_mm(
                5,
                c_buf,
                b_buf,
                c_buf,
                F32MmParams {
                    m: t as u32,
                    n: two_h as u32,
                    k: r as u32,
                    flags: 0,
                    a_off: c_off_dz as u32,
                    b_off: 0,
                    c_off: c_off_dcat as u32,
                    alpha: 1.0,
                },
            );
            if discrete {
                self.cmd_barrier_and_copy_to_host(&[(c_buf, 0, s_buf, 0, c_dl_bytes as u64)]);
            } else {
                self.cmd_barrier_and_copy_to_host(&[]);
            }
        }
        self.submit_and_wait_cmd()?;
        st.counters.dispatches += 1;
        std::sync::atomic::fence(std::sync::atomic::Ordering::Acquire);
        let c_ptr = if discrete {
            st.host_stage.as_ref().unwrap().ptr as *const f32
        } else {
            st.train.tf_c.as_ref().unwrap().ptr as *const f32
        };
        unsafe {
            let s_gg = std::slice::from_raw_parts(c_ptr, h * r);
            for (d, &v) in g_gain.iter_mut().zip(s_gg) {
                *d += v as f64;
            }
            let s_gf = std::slice::from_raw_parts(c_ptr.add(c_off_gf), h * r);
            for (d, &v) in g_forget.iter_mut().zip(s_gf) {
                *d += v as f64;
            }
            let s_gd = std::slice::from_raw_parts(c_ptr.add(c_off_gd), r * two_h);
            for (d, &v) in g_down.iter_mut().zip(s_gd) {
                *d += v as f64;
            }
        }
        Ok(copy_f32_to_f64_vec(unsafe { c_ptr.add(c_off_dcat) }, t * two_h))
    }

    /// Total bytes allocated across per-matrix Split-FP32 low-mantissa (`u16_lo`) GPU buffers.
    pub fn ada_w_lo_bytes(&self) -> usize {
        self.state
            .borrow()
            .train
            .ada_w_lo
            .values()
            .map(|b| b.bytes)
            .sum()
    }

    /// Snapshot a per-matrix Split-FP32 `u16_lo` GPU buffer back to host RAM (for `--max-held-kl` best checkpoints).
    pub fn download_ada_w_lo(&self, mat_id: u64, len_u16: usize) -> Result<Option<Vec<u16>>> {
        let mut st = self.state.borrow_mut();
        let Some((buf, ptr, bytes)) = st
            .train
            .ada_w_lo
            .get(&mat_id)
            .map(|b| (b.buf, b.ptr, b.bytes))
        else {
            return Ok(None);
        };
        let need = len_u16.saturating_mul(2);
        if bytes < need {
            bail!("ada_w_lo[{mat_id}] bytes ({bytes}) < requested {need}");
        }
        let mut out = vec![0u16; len_u16];
        if !ptr.is_null() {
            std::sync::atomic::fence(std::sync::atomic::Ordering::Acquire);
            unsafe {
                std::ptr::copy_nonoverlapping(ptr as *const u16, out.as_mut_ptr(), len_u16);
            }
        } else {
            let dst_bytes =
                unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr() as *mut u8, need) };
            self.download_bytes_staged(&mut st, buf, 0, dst_bytes)?;
        }
        Ok(Some(out))
    }

    /// Restore a per-matrix Split-FP32 `u16_lo` GPU buffer from a host snapshot.
    pub fn upload_ada_w_lo(&self, mat_id: u64, src_u16: &[u16]) -> Result<()> {
        if src_u16.is_empty() {
            return Ok(());
        }
        let need = src_u16.len() * 2;
        let req = need.max(64).next_multiple_of(16);
        let mut st = self.state.borrow_mut();
        let need_alloc = st.train.ada_w_lo.get(&mat_id).is_none_or(|b| b.bytes < req);
        if need_alloc {
            if let Some(old) = st.train.ada_w_lo.remove(&mat_id) {
                old.destroy(&self.gpu.device);
            }
            let b = self.alloc_train_buf(req)?;
            st.train.ada_w_lo.insert(mat_id, b);
        }
        let (buf, ptr) = {
            let b = st.train.ada_w_lo.get(&mat_id).unwrap();
            (b.buf, b.ptr)
        };
        let src_bytes =
            unsafe { std::slice::from_raw_parts(src_u16.as_ptr() as *const u8, need) };
        if !ptr.is_null() {
            unsafe {
                std::ptr::copy_nonoverlapping(src_bytes.as_ptr(), ptr, need);
            }
            std::sync::atomic::fence(std::sync::atomic::Ordering::Release);
        } else {
            self.upload_bytes_staged(&mut st, buf, 0, src_bytes)?;
        }
        Ok(())
    }

    /// Accumulate `H += alpha * X^T @ X` (`X` is `[k, n]` row-major `f32`, `H` is `[n, n]` `f32`)
    /// directly inside persistent `DEVICE_LOCAL` VRAM (`ada_h_acc`, up to `19968x19968` = `1.49 GiB`),
    /// used by `glimmer-exl3-hessian` to capture exact full per-layer activation Hessians at GPU speed.
    pub fn accum_xt_x_f32(&self, x_f32: &[f32], k: usize, n: usize, alpha: f32, reset: bool) -> Result<()> {
        if n == 0 {
            return Ok(());
        }
        if x_f32.len() != k * n {
            bail!("accum_xt_x_f32 len {} != k*n ({k}*{n})", x_f32.len());
        }
        let h_bytes = n
            .checked_mul(n)
            .and_then(|e| e.checked_mul(4))
            .ok_or_else(|| anyhow::anyhow!("Hessian byte size overflow"))?
            .max(64)
            .next_multiple_of(16);
        let mut need_zero = reset;
        let h_buf = {
            let mut st = self.state.borrow_mut();
            if st.train.ada_h_acc.as_ref().is_none_or(|b| b.bytes < h_bytes) {
                if let Some(old) = st.train.ada_h_acc.take() {
                    old.destroy(&self.gpu.device);
                }
                st.train.ada_h_acc = Some(self.alloc_train_buf(h_bytes)?);
                need_zero = true;
            }
            st.train.ada_h_acc.as_ref().unwrap().buf
        };
        if need_zero {
            self.zero_buffers_gpu(&[h_buf])?;
        }
        if k == 0 {
            return Ok(());
        }
        let discrete = self.is_discrete_vram();
        let prefer_host = [
            vk::MemoryPropertyFlags::HOST_VISIBLE
                | vk::MemoryPropertyFlags::HOST_COHERENT
                | vk::MemoryPropertyFlags::HOST_CACHED,
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
        ];
        let max_chunk_k = ((128usize << 20) / (n * 4).max(1)).max(256);
        let mut k0 = 0usize;
        while k0 < k {
            let ck = (k - k0).min(max_chunk_k);
            let bytes_a = ck * n * 4;
            let mut st = self.state.borrow_mut();
            let (a_buf, s_buf) = if discrete {
                let ab = self.ensure_dev_buf(&mut st.train.tf_a, bytes_a)?;
                let stage = Self::ensure_host_stage(&self.gpu, &mut st.host_stage, bytes_a)?;
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        x_f32.as_ptr().add(k0 * n),
                        stage.ptr as *mut f32,
                        ck * n,
                    );
                }
                (ab, stage.buf)
            } else {
                let ab = ensure_head_buf(&self.gpu, &mut st.train.tf_a, bytes_a, &prefer_host)?;
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        x_f32.as_ptr().add(k0 * n),
                        ab.ptr as *mut f32,
                        ck * n,
                    );
                }
                (ab.buf, vk::Buffer::null())
            };
            std::sync::atomic::fence(std::sync::atomic::Ordering::Release);
            let d = &self.gpu.device;
            unsafe {
                d.reset_command_buffer(self.cmd_buf, vk::CommandBufferResetFlags::empty())
                    .map_err(|e| anyhow::anyhow!("reset_command_buffer(xtx): {e:?}"))?;
                d.begin_command_buffer(
                    self.cmd_buf,
                    &vk::CommandBufferBeginInfo::default()
                        .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
                )
                .map_err(|e| anyhow::anyhow!("begin_command_buffer(xtx): {e:?}"))?;
                if discrete {
                    self.cmd_copy_and_barrier_to_compute(&[(s_buf, 0, a_buf, 0, bytes_a as u64)]);
                }
                self.record_f32_mm(
                    0,
                    a_buf,
                    a_buf,
                    h_buf,
                    F32MmParams {
                        m: n as u32,
                        n: n as u32,
                        k: ck as u32,
                        flags: F32_MM_TRANS_A | F32_MM_ACC_OUT,
                        a_off: 0,
                        b_off: 0,
                        c_off: 0,
                        alpha,
                    },
                );
                let end_b = [vk::MemoryBarrier::default()
                    .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                    .dst_access_mask(vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE | vk::AccessFlags::TRANSFER_READ)];
                d.cmd_pipeline_barrier(
                    self.cmd_buf,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::PipelineStageFlags::COMPUTE_SHADER | vk::PipelineStageFlags::TRANSFER,
                    vk::DependencyFlags::empty(),
                    &end_b,
                    &[],
                    &[],
                );
            }
            self.submit_and_wait_cmd()?;
            st.counters.dispatches += 1;
            k0 += ck;
        }
        Ok(())
    }

    /// Download the accumulated `[n, n]` `f32` Hessian buffer from `ada_h_acc` to host RAM.
    pub fn read_xt_x_f32(&self, n: usize) -> Result<Vec<f32>> {
        let elems = n
            .checked_mul(n)
            .ok_or_else(|| anyhow::anyhow!("Hessian element overflow"))?;
        if elems == 0 {
            return Ok(Vec::new());
        }
        let need = elems * 4;
        let mut st = self.state.borrow_mut();
        let (buf, ptr, bytes) = st
            .train
            .ada_h_acc
            .as_ref()
            .map(|b| (b.buf, b.ptr, b.bytes))
            .ok_or_else(|| anyhow::anyhow!("ada_h_acc buffer was not initialized"))?;
        if bytes < need {
            bail!("ada_h_acc bytes ({bytes}) < requested {need}");
        }
        let mut out = vec![0.0f32; elems];
        if !ptr.is_null() {
            std::sync::atomic::fence(std::sync::atomic::Ordering::Acquire);
            unsafe {
                std::ptr::copy_nonoverlapping(ptr as *const f32, out.as_mut_ptr(), elems);
            }
        } else {
            let dst =
                unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr() as *mut u8, need) };
            self.download_bytes_staged(&mut st, buf, 0, dst)?;
        }
        Ok(out)
    }

    /// Single-item wrapper calling `accum_dw_and_adafactor_step_bf16` with Split-FP32 master residual enabled.
    #[allow(clippy::too_many_arguments)]
    pub fn dw_and_adafactor_step_bf16(
        &self,
        dy: &[f64],
        x: &[f64],
        m: usize,
        n: usize,
        k: usize,
        w_bf16: &[u16],
        opt_run_id: u64,
        v_row_off: usize,
        v_col_off: usize,
        total_v_elems: usize,
        lr: f64,
        beta2: f64,
        eps1: f64,
        clip_threshold: f64,
        weight_decay: f64,
        step: usize,
        seed: u64,
        mat_id: u64,
    ) -> Result<Option<(f64, f64, f64)>> {
        self.accum_dw_and_adafactor_step_bf16(
            &[(dy, x, k)],
            m,
            n,
            w_bf16,
            opt_run_id,
            v_row_off,
            v_col_off,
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
        )
    }

    /// Fused pure-GPU `dW = sum_i dY_i^T @ X_i` across `1..=K` micro-batch items + factored
    /// Shazeer-Stern AdaFactor + Split-FP32 `(bf16_hi, u16_lo)` master update (or deterministic
    /// BF16 stochastic rounding when `use_master_lo == false`) directly on GPU-resident `VkSlab`
    /// BF16 weights.
    ///
    /// Eliminates ~68 GB/step of CPU/USWC traffic across 20 unfrozen 30B layers while supporting
    /// arbitrary `--grad-accum K` micro-batching and 24-bit FP32 mantissa retention for `.001/.000N`
    /// learning rates (`lr = 2e-7 .. 2e-6`).
    /// Returns `Ok(None)` if `w_bf16` is not backed by an even-aligned resident `VkSlab`.
    #[allow(clippy::too_many_arguments)]
    pub fn accum_dw_and_adafactor_step_bf16(
        &self,
        micro_items: &[(&[f64], &[f64], usize)],
        m: usize,
        n: usize,
        w_bf16: &[u16],
        opt_run_id: u64,
        v_row_off: usize,
        v_col_off: usize,
        total_v_elems: usize,
        lr: f64,
        beta2: f64,
        eps1: f64,
        clip_threshold: f64,
        weight_decay: f64,
        step: usize,
        seed: u64,
        mat_id: u64,
        use_master_lo: bool,
    ) -> Result<Option<(f64, f64, f64)>> {
        self.accum_dw_and_adafactor_step_bf16_paged(
            micro_items,
            m,
            n,
            w_bf16,
            opt_run_id,
            v_row_off,
            v_col_off,
            total_v_elems,
            lr,
            beta2,
            eps1,
            clip_threshold,
            weight_decay,
            step,
            seed,
            mat_id,
            use_master_lo,
            None,
        )
    }

    /// Same as `accum_dw_and_adafactor_step_bf16`, optionally paging the `u16_lo` Split-FP32
    /// low-mantissa residual through a single reusable `266 MiB` host-visible buffer (`paged_lo`)
    /// so whole 52-layer 30B unfrozen training holds `32.00 bpw` Split-FP32 master precision
    /// on NVMe (`DiskMasterLo`) without allocating `46.87 GiB` of resident `ada_w_lo` UMA buffers.
    #[allow(clippy::too_many_arguments)]
    pub fn accum_dw_and_adafactor_step_bf16_paged(
        &self,
        micro_items: &[(&[f64], &[f64], usize)],
        m: usize,
        n: usize,
        w_bf16: &[u16],
        opt_run_id: u64,
        v_row_off: usize,
        v_col_off: usize,
        total_v_elems: usize,
        lr: f64,
        beta2: f64,
        eps1: f64,
        clip_threshold: f64,
        weight_decay: f64,
        step: usize,
        seed: u64,
        mat_id: u64,
        use_master_lo: bool,
        mut paged_lo: Option<&mut [u16]>,
    ) -> Result<Option<(f64, f64, f64)>> {
        if micro_items.is_empty() || m == 0 || n == 0 || (n & 1) != 0 {
            return Ok(None);
        }
        if w_bf16.len() != m * n {
            bail!(
                "accum_dw_and_adafactor_step_bf16 w len {} != m*n ({m}*{n})",
                w_bf16.len()
            );
        }
        if let Some(ref lo_slice) = paged_lo {
            if lo_slice.len() != m * n {
                bail!(
                    "accum_dw_and_adafactor_step_bf16_paged paged_lo len {} != m*n ({m}*{n})",
                    lo_slice.len()
                );
            }
        }
        let mut total_k = 0usize;
        for (idx, &(dy, x, k)) in micro_items.iter().enumerate() {
            if dy.len() != k * m || x.len() != k * n {
                bail!(
                    "accum_dw_and_adafactor_step_bf16 item[{idx}] shape mismatch: dy={} (expect {}), x={} (expect {})",
                    dy.len(),
                    k * m,
                    x.len(),
                    k * n
                );
            }
            total_k += k;
        }
        if total_k == 0 {
            return Ok(None);
        }

        let w_key = (w_bf16.as_ptr() as usize, w_bf16.len());
        let (w_buf, w_elem_off) = {
            let st_r = self.state.borrow();
            let Some(res) = st_r
                .resident
                .get(&w_key)
                .and_then(|r| r.slab.upgrade().map(|s| (r.buf, r.elem_offset, !s.ptr.is_null())))
            else {
                return Ok(None);
            };
            if !res.2 || (res.1 & 1) != 0 {
                return Ok(None);
            }
            (res.0, res.1)
        };

        // Ensure persistent GPU AdaFactor second-moment buffer `ada_v` and per-matrix Split-FP32
        // `ada_w_lo` buffer (when not disk-paged) are allocated and zeroed once per `opt_run_id`.
        let need_v_bytes = total_v_elems.max(16) * 4;
        let need_lo_bytes = (m * n * 2).max(64).next_multiple_of(16);
        let use_paged_lo = use_master_lo && paged_lo.is_some();
        let mut bufs_to_zero: Vec<vk::Buffer> = Vec::new();
        {
            let mut st = self.state.borrow_mut();
            let new_run = st.train.ada_v_id != opt_run_id || st.train.ada_v_elems != total_v_elems;
            if new_run {
                for (_, old_lo) in st.train.ada_w_lo.drain() {
                    old_lo.destroy(&self.gpu.device);
                }
            }
            if st.train.ada_v.as_ref().is_none_or(|b| b.bytes < need_v_bytes) {
                if let Some(old) = st.train.ada_v.take() {
                    old.destroy(&self.gpu.device);
                }
                let vb = self.alloc_train_buf(need_v_bytes)?;
                bufs_to_zero.push(vb.buf);
                st.train.ada_v = Some(vb);
            } else if new_run {
                bufs_to_zero.push(st.train.ada_v.as_ref().unwrap().buf);
            }
            st.train.ada_v_id = opt_run_id;
            st.train.ada_v_elems = total_v_elems;

            if use_master_lo && !use_paged_lo {
                let need_alloc_lo = st
                    .train
                    .ada_w_lo
                    .get(&mat_id)
                    .is_none_or(|b| b.bytes < need_lo_bytes);
                if need_alloc_lo {
                    if let Some(old) = st.train.ada_w_lo.remove(&mat_id) {
                        old.destroy(&self.gpu.device);
                    }
                    let lob = self.alloc_train_buf(need_lo_bytes)?;
                    bufs_to_zero.push(lob.buf);
                    st.train.ada_w_lo.insert(mat_id, lob);
                }
            }
        }
        if !bufs_to_zero.is_empty() {
            self.zero_buffers_gpu(&bufs_to_zero)?;
        }

        // Partition `micro_items` into token-bounded chunks (<= ~4096 tokens per chunk) so
        // `tf_a`/`tf_b` scratch stays compact regardless of `--grad-accum`.
        let max_chunk_toks = 4096usize;
        let mut chunks: Vec<(usize, usize, usize)> = Vec::new(); // (start_item, end_item, sum_k)
        let mut ci = 0usize;
        while ci < micro_items.len() {
            while ci < micro_items.len() && micro_items[ci].2 == 0 {
                ci += 1;
            }
            if ci >= micro_items.len() {
                break;
            }
            let start = ci;
            let mut ck = micro_items[ci].2;
            ci += 1;
            while ci < micro_items.len() {
                let nk = micro_items[ci].2;
                if nk > 0 && ck + nk > max_chunk_toks {
                    break;
                }
                ck += nk;
                ci += 1;
            }
            chunks.push((start, ci, ck));
        }

        let prefer_host = [
            vk::MemoryPropertyFlags::HOST_VISIBLE
                | vk::MemoryPropertyFlags::HOST_COHERENT
                | vk::MemoryPropertyFlags::HOST_CACHED,
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
        ];
        let ensure_dev = |slot: &mut Option<OwnedVkBuf>, bytes: usize| -> Result<vk::Buffer> {
            let req = bytes.max(64).next_multiple_of(16);
            if slot.as_ref().is_none_or(|b| b.bytes < req) {
                if let Some(old) = slot.take() {
                    old.destroy(&self.gpu.device);
                }
                *slot = Some(self.alloc_train_buf(req)?);
            }
            Ok(slot.as_ref().unwrap().buf)
        };

        let discrete = self.is_discrete_vram();
        let max_ck = chunks.iter().map(|c| c.2).max().unwrap_or(1);
        let max_bytes_a = (max_ck * m) * 4;
        let max_bytes_b = (max_ck * n) * 4;
        let off_stage_b = max_bytes_a.next_multiple_of(16);
        let mut st = self.state.borrow_mut();
        let (a_buf, b_buf, s_buf) = if discrete {
            let ab = self.ensure_dev_buf(&mut st.train.tf_a, max_bytes_a)?;
            let bb = self.ensure_dev_buf(&mut st.train.tf_b, max_bytes_b)?;
            let sb = Self::ensure_host_stage(&self.gpu, &mut st.host_stage, off_stage_b + max_bytes_b)?.buf;
            (ab, bb, sb)
        } else {
            (
                ensure_head_buf(&self.gpu, &mut st.train.tf_a, max_bytes_a, &prefer_host)?.buf,
                ensure_head_buf(&self.gpu, &mut st.train.tf_b, max_bytes_b, &prefer_host)?.buf,
                vk::Buffer::null(),
            )
        };
        let stats_buf = ensure_head_buf(&self.gpu, &mut st.train.ada_stats, 16, &prefer_host)?.buf;
        let ada_v_buf = st.train.ada_v.as_ref().unwrap().buf;
        let w_lo_buf = if use_paged_lo {
            let p_buf = ensure_head_buf(&self.gpu, &mut st.train.ada_w_lo_paged, need_lo_bytes, &prefer_host)?;
            let src_u16 = paged_lo.as_deref().unwrap();
            unsafe {
                std::ptr::copy_nonoverlapping(src_u16.as_ptr(), p_buf.ptr as *mut u16, m * n);
            }
            p_buf.buf
        } else if use_master_lo {
            st.train.ada_w_lo.get(&mat_id).unwrap().buf
        } else {
            stats_buf
        };
        let dw_buf = ensure_dev(&mut st.train.ada_dw, m * n * 4)?;
        let row_g2_buf = ensure_dev(&mut st.train.ada_row_g2, m * 4)?;
        let col_part_buf = ensure_dev(&mut st.train.ada_col_part, (ADA_SPLIT_M as usize) * n * 4)?;
        let rfac_buf = ensure_dev(&mut st.train.ada_rfac, m * 4)?;
        let cfac_buf = ensure_dev(&mut st.train.ada_cfac, n * 4)?;
        let urms_part_buf = ensure_dev(&mut st.train.ada_urms_part, 256 * 4)?;

        let d = &self.gpu.device;
        // Pre-accumulate leading chunks if `total_k > max_chunk_toks`.
        let n_chunks = chunks.len();
        for (chunk_idx, &(s_it, e_it, ck)) in chunks[..n_chunks - 1].iter().enumerate() {
            let t_cvt = Instant::now();
            let (a_base, b_base) = if discrete {
                let sp = st.host_stage.as_ref().unwrap().ptr;
                (sp as *mut f32, unsafe { sp.add(off_stage_b) as *mut f32 })
            } else {
                (
                    st.train.tf_a.as_ref().unwrap().ptr as *mut f32,
                    st.train.tf_b.as_ref().unwrap().ptr as *mut f32,
                )
            };
            let mut tok_off = 0usize;
            for &(dy_i, x_i, k_i) in &micro_items[s_it..e_it] {
                if k_i == 0 {
                    continue;
                }
                copy_f64_to_f32(dy_i, unsafe { a_base.add(tok_off * m) });
                copy_f64_to_f32(x_i, unsafe { b_base.add(tok_off * n) });
                tok_off += k_i;
            }
            st.counters.cvt_ms += t_cvt.elapsed().as_secs_f64() * 1e3;
            std::sync::atomic::fence(std::sync::atomic::Ordering::Release);

            let mm_flags = if chunk_idx == 0 {
                F32_MM_TRANS_A
            } else {
                F32_MM_TRANS_A | F32_MM_ACC_OUT
            };
            unsafe {
                d.reset_command_buffer(self.cmd_buf, vk::CommandBufferResetFlags::empty())
                    .map_err(|e| anyhow::anyhow!("reset_command_buffer(ada_acc): {e:?}"))?;
                d.begin_command_buffer(
                    self.cmd_buf,
                    &vk::CommandBufferBeginInfo::default()
                        .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
                )
                .map_err(|e| anyhow::anyhow!("begin_command_buffer(ada_acc): {e:?}"))?;
                if discrete {
                    self.cmd_copy_and_barrier_to_compute(&[
                        (s_buf, 0, a_buf, 0, (ck * m * 4) as u64),
                        (s_buf, off_stage_b as u64, b_buf, 0, (ck * n * 4) as u64),
                    ]);
                }
                self.record_f32_mm(
                    0,
                    a_buf,
                    b_buf,
                    dw_buf,
                    F32MmParams {
                        m: m as u32,
                        n: n as u32,
                        k: ck as u32,
                        flags: mm_flags,
                        a_off: 0,
                        b_off: 0,
                        c_off: 0,
                        alpha: 1.0,
                    },
                );
                let mid = [vk::MemoryBarrier::default()
                    .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                    .dst_access_mask(vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE)];
                d.cmd_pipeline_barrier(
                    self.cmd_buf,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::DependencyFlags::empty(),
                    &mid,
                    &[],
                    &[],
                );
            }
            self.submit_and_wait_cmd()?;
            st.counters.dispatches += 1;
        }

        // Final (or sole) chunk: pack micro-items, compute/accumulate dW, and run full AdaFactor + Split-FP32 update in ONE submit.
        let (last_s, last_e, last_ck) = chunks[n_chunks - 1];
        let t_cvt = Instant::now();
        {
            let (a_base, b_base) = if discrete {
                let sp = st.host_stage.as_ref().unwrap().ptr;
                (sp as *mut f32, unsafe { sp.add(off_stage_b) as *mut f32 })
            } else {
                (
                    st.train.tf_a.as_ref().unwrap().ptr as *mut f32,
                    st.train.tf_b.as_ref().unwrap().ptr as *mut f32,
                )
            };
            let mut tok_off = 0usize;
            for &(dy_i, x_i, k_i) in &micro_items[last_s..last_e] {
                if k_i == 0 {
                    continue;
                }
                copy_f64_to_f32(dy_i, unsafe { a_base.add(tok_off * m) });
                copy_f64_to_f32(x_i, unsafe { b_base.add(tok_off * n) });
                tok_off += k_i;
            }
        }
        st.counters.cvt_ms += t_cvt.elapsed().as_secs_f64() * 1e3;
        std::sync::atomic::fence(std::sync::atomic::Ordering::Release);

        update_storage_desc_set(d, self.extra.ds_ada_row_stats, &[dw_buf, row_g2_buf]);
        update_storage_desc_set(d, self.extra.ds_ada_col_stats, &[dw_buf, col_part_buf]);
        update_storage_desc_set(
            d,
            self.extra.ds_ada_factors,
            &[row_g2_buf, col_part_buf, ada_v_buf, rfac_buf, cfac_buf, stats_buf],
        );
        update_storage_desc_set(
            d,
            self.extra.ds_ada_urms,
            &[dw_buf, rfac_buf, cfac_buf, urms_part_buf],
        );
        update_storage_desc_set(d, self.extra.ds_ada_clip, &[urms_part_buf, stats_buf]);
        update_storage_desc_set(
            d,
            self.extra.ds_ada_step_bf16,
            &[w_buf, dw_buf, rfac_buf, cfac_buf, stats_buf, w_lo_buf],
        );

        let base_seed = seed
            ^ mat_id.wrapping_mul(0x9E37_79B9_7F4A_7C15)
            ^ (step as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        let n_pairs = (n / 2) as u32;
        let row_params = AdaRowStatsParams { m: m as u32, n: n as u32 };
        let col_params = AdaColStatsParams {
            m: m as u32,
            n: n as u32,
            split_m: ADA_SPLIT_M,
        };
        let fac_params = AdaFactorsParams {
            m: m as u32,
            n: n as u32,
            split_m: ADA_SPLIT_M,
            v_row_off: v_row_off as u32,
            v_col_off: v_col_off as u32,
            beta2: beta2 as f32,
            eps1: eps1 as f32,
        };
        let clip_params = AdaClipParams {
            m: m as u32,
            n: n as u32,
            lr: lr as f32,
            clip_threshold: clip_threshold as f32,
        };
        let step_params = AdaStepBf16Params {
            m: m as u32,
            n_pairs,
            w_u32_off: w_elem_off >> 1,
            wd_keep: (1.0 - lr * weight_decay) as f32,
            seed_lo: (base_seed & 0xFFFF_FFFF) as u32,
            seed_hi: (base_seed >> 32) as u32,
            use_master_lo: u32::from(use_master_lo),
        };
        let last_mm_flags = if n_chunks == 1 {
            F32_MM_TRANS_A
        } else {
            F32_MM_TRANS_A | F32_MM_ACC_OUT
        };

        unsafe {
            d.reset_command_buffer(self.cmd_buf, vk::CommandBufferResetFlags::empty())
                .map_err(|e| anyhow::anyhow!("reset_command_buffer(ada): {e:?}"))?;
            d.begin_command_buffer(
                self.cmd_buf,
                &vk::CommandBufferBeginInfo::default()
                    .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
            )
            .map_err(|e| anyhow::anyhow!("begin_command_buffer(ada): {e:?}"))?;

            if discrete {
                self.cmd_copy_and_barrier_to_compute(&[
                    (s_buf, 0, a_buf, 0, (last_ck * m * 4) as u64),
                    (s_buf, off_stage_b as u64, b_buf, 0, (last_ck * n * 4) as u64),
                ]);
            }

            // 1. dW[m, n] = (+=) dY[last_ck, m]^T @ X[last_ck, n]
            self.record_f32_mm(
                0,
                a_buf,
                b_buf,
                dw_buf,
                F32MmParams {
                    m: m as u32,
                    n: n as u32,
                    k: last_ck as u32,
                    flags: last_mm_flags,
                    a_off: 0,
                    b_off: 0,
                    c_off: 0,
                    alpha: 1.0,
                },
            );

            let mid = [vk::MemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                .dst_access_mask(vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE)];
            d.cmd_pipeline_barrier(
                self.cmd_buf,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::DependencyFlags::empty(),
                &mid,
                &[],
                &[],
            );

            // 2a. Per-row sum(dw^2) & 2b. Tiled per-col sum(dw^2) (concurrent on GPU, no barrier between)
            let r_pb = std::slice::from_raw_parts(
                &row_params as *const AdaRowStatsParams as *const u8,
                std::mem::size_of::<AdaRowStatsParams>(),
            );
            d.cmd_bind_pipeline(self.cmd_buf, vk::PipelineBindPoint::COMPUTE, self.extra.ada_row_stats.pipe);
            d.cmd_bind_descriptor_sets(
                self.cmd_buf,
                vk::PipelineBindPoint::COMPUTE,
                self.extra.ada_row_stats.pipe_layout,
                0,
                &[self.extra.ds_ada_row_stats],
                &[],
            );
            d.cmd_push_constants(
                self.cmd_buf,
                self.extra.ada_row_stats.pipe_layout,
                vk::ShaderStageFlags::COMPUTE,
                0,
                r_pb,
            );
            d.cmd_dispatch(
                self.cmd_buf,
                (m as u32).min(32_768).max(1),
                (m as u32).div_ceil(32_768).max(1),
                1,
            );

            let c_pb = std::slice::from_raw_parts(
                &col_params as *const AdaColStatsParams as *const u8,
                std::mem::size_of::<AdaColStatsParams>(),
            );
            d.cmd_bind_pipeline(self.cmd_buf, vk::PipelineBindPoint::COMPUTE, self.extra.ada_col_stats.pipe);
            d.cmd_bind_descriptor_sets(
                self.cmd_buf,
                vk::PipelineBindPoint::COMPUTE,
                self.extra.ada_col_stats.pipe_layout,
                0,
                &[self.extra.ds_ada_col_stats],
                &[],
            );
            d.cmd_push_constants(
                self.cmd_buf,
                self.extra.ada_col_stats.pipe_layout,
                vk::ShaderStageFlags::COMPUTE,
                0,
                c_pb,
            );
            d.cmd_dispatch(self.cmd_buf, (n as u32).div_ceil(32).max(1), ADA_SPLIT_M, 1);

            d.cmd_pipeline_barrier(
                self.cmd_buf,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::DependencyFlags::empty(),
                &mid,
                &[],
                &[],
            );

            // 3. Update persistent GPU v_row/v_col and materialize r_fac, c_fac, grad_rms
            let f_pb = std::slice::from_raw_parts(
                &fac_params as *const AdaFactorsParams as *const u8,
                std::mem::size_of::<AdaFactorsParams>(),
            );
            d.cmd_bind_pipeline(self.cmd_buf, vk::PipelineBindPoint::COMPUTE, self.extra.ada_factors.pipe);
            d.cmd_bind_descriptor_sets(
                self.cmd_buf,
                vk::PipelineBindPoint::COMPUTE,
                self.extra.ada_factors.pipe_layout,
                0,
                &[self.extra.ds_ada_factors],
                &[],
            );
            d.cmd_push_constants(
                self.cmd_buf,
                self.extra.ada_factors.pipe_layout,
                vk::ShaderStageFlags::COMPUTE,
                0,
                f_pb,
            );
            d.cmd_dispatch(self.cmd_buf, 1, 1, 1);

            d.cmd_pipeline_barrier(
                self.cmd_buf,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::DependencyFlags::empty(),
                &mid,
                &[],
                &[],
            );

            // 4. Coalesced 2D u^2 partial reduction across 256 workgroups (4 x 64)
            d.cmd_bind_pipeline(self.cmd_buf, vk::PipelineBindPoint::COMPUTE, self.extra.ada_urms.pipe);
            d.cmd_bind_descriptor_sets(
                self.cmd_buf,
                vk::PipelineBindPoint::COMPUTE,
                self.extra.ada_urms.pipe_layout,
                0,
                &[self.extra.ds_ada_urms],
                &[],
            );
            d.cmd_push_constants(
                self.cmd_buf,
                self.extra.ada_urms.pipe_layout,
                vk::ShaderStageFlags::COMPUTE,
                0,
                r_pb,
            );
            d.cmd_dispatch(self.cmd_buf, 4, 64, 1);

            d.cmd_pipeline_barrier(
                self.cmd_buf,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::DependencyFlags::empty(),
                &mid,
                &[],
                &[],
            );

            // 5. Finalize u_rms, clip_scale, eff_lr
            let cl_pb = std::slice::from_raw_parts(
                &clip_params as *const AdaClipParams as *const u8,
                std::mem::size_of::<AdaClipParams>(),
            );
            d.cmd_bind_pipeline(self.cmd_buf, vk::PipelineBindPoint::COMPUTE, self.extra.ada_clip.pipe);
            d.cmd_bind_descriptor_sets(
                self.cmd_buf,
                vk::PipelineBindPoint::COMPUTE,
                self.extra.ada_clip.pipe_layout,
                0,
                &[self.extra.ds_ada_clip],
                &[],
            );
            d.cmd_push_constants(
                self.cmd_buf,
                self.extra.ada_clip.pipe_layout,
                vk::ShaderStageFlags::COMPUTE,
                0,
                cl_pb,
            );
            d.cmd_dispatch(self.cmd_buf, 1, 1, 1);

            d.cmd_pipeline_barrier(
                self.cmd_buf,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::DependencyFlags::empty(),
                &mid,
                &[],
                &[],
            );

            // 6. In-place Split-FP32 (bf16_hi, u16_lo) or BF16-SR weight update
            let st_pb = std::slice::from_raw_parts(
                &step_params as *const AdaStepBf16Params as *const u8,
                std::mem::size_of::<AdaStepBf16Params>(),
            );
            d.cmd_bind_pipeline(self.cmd_buf, vk::PipelineBindPoint::COMPUTE, self.extra.ada_step_bf16.pipe);
            d.cmd_bind_descriptor_sets(
                self.cmd_buf,
                vk::PipelineBindPoint::COMPUTE,
                self.extra.ada_step_bf16.pipe_layout,
                0,
                &[self.extra.ds_ada_step_bf16],
                &[],
            );
            d.cmd_push_constants(
                self.cmd_buf,
                self.extra.ada_step_bf16.pipe_layout,
                vk::ShaderStageFlags::COMPUTE,
                0,
                st_pb,
            );
            d.cmd_dispatch(
                self.cmd_buf,
                n_pairs.div_ceil(256).max(1),
                (m as u32).min(32_768).max(1),
                (m as u32).div_ceil(32_768).max(1),
            );

            let end_b = [vk::MemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                .dst_access_mask(
                    vk::AccessFlags::SHADER_READ
                        | vk::AccessFlags::SHADER_WRITE
                        | vk::AccessFlags::HOST_READ,
                )];
            d.cmd_pipeline_barrier(
                self.cmd_buf,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::PipelineStageFlags::COMPUTE_SHADER | vk::PipelineStageFlags::HOST,
                vk::DependencyFlags::empty(),
                &end_b,
                &[],
                &[],
            );
        }
        self.submit_and_wait_cmd()?;
        st.counters.dispatches += 1;
        std::sync::atomic::fence(std::sync::atomic::Ordering::Acquire);
        if use_paged_lo {
            let src_ptr = st.train.ada_w_lo_paged.as_ref().unwrap().ptr as *const u16;
            let dst_u16 = paged_lo.as_deref_mut().unwrap();
            unsafe {
                std::ptr::copy_nonoverlapping(src_ptr, dst_u16.as_mut_ptr(), m * n);
            }
        }
        let stats_ptr = st.train.ada_stats.as_ref().unwrap().ptr as *const f32;
        let stats = unsafe { std::slice::from_raw_parts(stats_ptr, 4) };
        Ok(Some((stats[0] as f64, stats[1] as f64, stats[2] as f64)))
    }

    /// Explicitly release reusable GPU training scratch buffers (`tf_a`, `tf_b`, `tf_c`, etc.)
    /// once training completes (e.g. before safetensors export) to return UMA/VRAM headroom.
    pub fn release_train_scratch(&self) {
        let d = &self.gpu.device;
        unsafe {
            let _ = d.device_wait_idle();
        }
        let mut st = self.state.borrow_mut();
        let tr = &mut st.train;
        for (_, b) in tr.ada_w_lo.drain() {
            b.destroy(d);
        }
        for slot in tr.lora_z.iter_mut().chain(tr.lora_dz.iter_mut()) {
            if let Some(b) = slot.take() {
                b.destroy(d);
            }
        }
        for slot in [
            &mut tr.extra_x,
            &mut tr.tf_a,
            &mut tr.tf_b,
            &mut tr.tf_c,
            &mut tr.sum_sq_out,
            &mut tr.ada_v,
            &mut tr.ada_w_lo_paged,
            &mut tr.ada_h_acc,
            &mut tr.ada_dw,
            &mut tr.ada_row_g2,
            &mut tr.ada_col_part,
            &mut tr.ada_rfac,
            &mut tr.ada_cfac,
            &mut tr.ada_urms_part,
            &mut tr.ada_stats,
        ] {
            if let Some(b) = slot.take() {
                b.destroy(d);
            }
        }
        tr.ada_v_id = 0;
        tr.ada_v_elems = 0;
        if let Some(b) = st.host_stage.take() {
            b.destroy(d);
        }
        let st = &mut *st;
        for s in [&mut st.dev_in, &mut st.dev_out]
            .into_iter()
            .chain(st.dev_multi_in.iter_mut())
            .chain(st.dev_multi_out.iter_mut())
        {
            if let Some(b) = s.take() {
                b.destroy(d);
            }
        }
    }
}

impl Drop for GlimmerVulkan {
    fn drop(&mut self) {
        let d = &self.gpu.device;
        unsafe {
            let _ = d.device_wait_idle();
        }
        {
            let mut st = self.state.borrow_mut();
            for (_, entry) in st.weights.drain() {
                entry.destroy(d);
            }
            st.device_slabs.clear();
            st.resident.clear();
            if let Some(s) = st.scratch_in.take() {
                s.destroy(d);
            }
            if let Some(s) = st.scratch_out.take() {
                s.destroy(d);
            }
            let st = &mut *st;
            for s in st
                .scratch_multi_in
                .iter_mut()
                .chain(st.scratch_multi_out.iter_mut())
                .chain(st.dev_multi_in.iter_mut())
                .chain(st.dev_multi_out.iter_mut())
            {
                if let Some(b) = s.take() {
                    b.destroy(d);
                }
            }
            for s in [&mut st.dev_in, &mut st.dev_out, &mut st.host_stage] {
                if let Some(b) = s.take() {
                    b.destroy(d);
                }
            }
            if let Some(s) = st.scratch_partials.take() {
                s.destroy(d);
            }
            if let Some(s) = st.staging.take() {
                s.destroy(d);
            }
            let head = std::mem::take(&mut st.head);
            head.destroy(d);
            let attn = std::mem::take(&mut st.attn);
            attn.destroy(d);
            let train = std::mem::take(&mut st.train);
            train.destroy(d);
            st.owned_weight_bytes = 0;
            st.imported_count = 0;
            st.last_bound = None;
            st.last_bound_reduce = None;
        }
        unsafe {
            self.extra.destroy(d);
            d.destroy_fence(self.fence, None);
            d.destroy_command_pool(self.cmd_pool, None);
            d.destroy_descriptor_pool(self.desc_pool, None);
            for p in [
                self.pipe_mm_t_skinny_t8,
                self.pipe_mm_t_skinny_t16,
                self.pipe_mm_dx_skinny_t8,
                self.pipe_mm_dx_skinny_t16,
                self.pipe_mm_dx_reduce,
                self.pipe_mm_t_cm_m32,
                self.pipe_mm_t_cm_m64,
                self.pipe_mm_t_tile_m32,
                self.pipe_mm_t_tile,
                self.pipe_mm_dx_cm_m32,
                self.pipe_mm_dx_cm_m64,
                self.pipe_mm_dx_tile_m32,
                self.pipe_mm_dx_tile,
                self.pipe_head_softcap,
                self.pipe_head_stats,
                self.pipe_head_grad,
                self.pipe_head_topk,
            ] {
                if p != vk::Pipeline::null() {
                    d.destroy_pipeline(p, None);
                }
            }
            for m in [
                self.mod_mm_t_skinny,
                self.mod_mm_dx_skinny,
                self.mod_mm_dx_reduce,
                self.mod_mm_t_tile,
                self.mod_mm_t_cm,
                self.mod_mm_dx_cm,
                self.mod_mm_dx_tile,
                self.mod_head_softcap,
                self.mod_head_stats,
                self.mod_head_grad,
                self.mod_head_topk,
            ] {
                d.destroy_shader_module(m, None);
            }
            for pl in [
                self.pipe_layout_head_topk,
                self.pipe_layout_head_grad,
                self.pipe_layout_head_stats,
                self.pipe_layout_head_softcap,
                self.pipe_layout_reduce,
                self.pipe_layout,
            ] {
                d.destroy_pipeline_layout(pl, None);
            }
            for sl in [
                self.set_layout_head_topk,
                self.set_layout_head_grad,
                self.set_layout_head_stats,
                self.set_layout_head_softcap,
                self.set_layout_reduce,
                self.set_layout,
            ] {
                d.destroy_descriptor_set_layout(sl, None);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::glimmer::body::Bf16Mat;

    fn try_open_vk() -> Option<GlimmerVulkan> {
        match GlimmerVulkan::new() {
            Ok(vk) => {
                eprintln!(
                    "GlimmerVulkan device={} host_import={}",
                    vk.device_name(),
                    vk.using_host_import()
                );
                Some(vk)
            }
            Err(e) => {
                eprintln!("skipping Vulkan test: {e}");
                None
            }
        }
    }

    #[test]
    fn split_1d_grid_balances_large_out_dim() {
        assert_eq!(split_1d_grid(1, 65_535, 65_535).unwrap(), (1, 1));
        assert_eq!(split_1d_grid(65_535, 65_535, 65_535).unwrap(), (65_535, 1));
        let (gx, gy) = split_1d_grid(65_536, 65_535, 65_535).unwrap();
        assert_eq!((gx, gy), (32_768, 2));
        assert!(gx * gy >= 65_536);
    }

    #[test]
    fn vk_bf16_ragged_shapes_match_cpu() {
        let Some(vk) = try_open_vk() else { return };
        for (t, in_dim, out_dim) in [
            (1, 67, 41),
            (7, 67, 41),
            (8, 128, 64),
            (8, 67, 41),
            (16, 66, 42),
            (16, 67, 41),
            (17, 67, 41),
            (37, 67, 41),
            (37, 130, 68),
        ] {
            let x: Vec<f64> = (0..t * in_dim).map(|i| ((i % 13) as f64 - 6.0) * 0.1).collect();
            let w_f32: Vec<f32> = (0..out_dim * in_dim).map(|i| ((i % 11) as f32 - 5.0) * 0.05).collect();
            let w = Bf16Mat::from_f32(out_dim, in_dim, &w_f32);

            let cpu_y = w.matmul_t(&x, t);
            let vk_y = vk.matmul_t(&x, &w.data, t, out_dim, in_dim).unwrap();
            let max_err_y = cpu_y
                .iter()
                .zip(&vk_y)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f64, f64::max);
            assert!(max_err_y < 1e-4, "mm_t t={t} in={in_dim} out={out_dim} max_err={max_err_y}");

            let dy: Vec<f64> = (0..t * out_dim).map(|i| ((i % 7) as f64 - 3.0) * 0.2).collect();
            let mut cpu_dx = vec![0.25f64; t * in_dim];
            let mut vk_dx = cpu_dx.clone();
            w.matmul_add_dx(&dy, t, &mut cpu_dx);
            vk.matmul_add_dx(&dy, &w.data, t, out_dim, in_dim, &mut vk_dx).unwrap();
            let max_err_dx = cpu_dx
                .iter()
                .zip(&vk_dx)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f64, f64::max);
            assert!(max_err_dx < 1e-4, "mm_dx t={t} in={in_dim} out={out_dim} max_err={max_err_dx}");

            // Release before dropping temporary `w` (important for zero-copy host imports).
            vk.clear_weight_cache();
        }
    }

    #[test]
    fn vk_bf16_unaligned_u16_subslice_offset_matches_cpu() {
        let Some(vk) = try_open_vk() else { return };
        let t = 8;
        let in_dim = 64;
        let out_dim = 32;
        let x: Vec<f64> = (0..t * in_dim).map(|i| ((i % 17) as f64 - 8.0) * 0.05).collect();
        let dy: Vec<f64> = (0..t * out_dim).map(|i| ((i % 9) as f64 - 4.0) * 0.1).collect();
        let w_f32: Vec<f32> = (0..out_dim * in_dim).map(|i| ((i % 13) as f32 - 6.0) * 0.04).collect();
        let w = Bf16Mat::from_f32(out_dim, in_dim, &w_f32);
        // Shift by 1 u16 element (2 bytes) so w_elem_offset is odd.
        let mut padded = vec![0xFFFFu16; 1];
        padded.extend_from_slice(&w.data);
        let shifted = &padded[1..];

        let cpu_y = w.matmul_t(&x, t);
        let vk_y = vk.matmul_t(&x, shifted, t, out_dim, in_dim).unwrap();
        let max_err_y = cpu_y.iter().zip(&vk_y).map(|(a, b)| (a - b).abs()).fold(0.0f64, f64::max);
        assert!(max_err_y < 1e-4, "shifted mm_t max_err={max_err_y}");

        let mut cpu_dx = vec![0.1f64; t * in_dim];
        let mut vk_dx = cpu_dx.clone();
        w.matmul_add_dx(&dy, t, &mut cpu_dx);
        vk.matmul_add_dx(&dy, shifted, t, out_dim, in_dim, &mut vk_dx).unwrap();
        let max_err_dx = cpu_dx.iter().zip(&vk_dx).map(|(a, b)| (a - b).abs()).fold(0.0f64, f64::max);
        assert!(max_err_dx < 1e-4, "shifted mm_dx max_err={max_err_dx}");

        vk.clear_weight_cache();
        assert_eq!(vk.cached_weights(), 0);
    }

    #[test]
    fn vk_bf16_sparse_dy_dx_matches_cpu() {
        let Some(vk) = try_open_vk() else { return };
        let t = 8;
        let in_dim = 128;
        let out_dim = 96;
        let w_f32: Vec<f32> = (0..out_dim * in_dim).map(|i| ((i % 19) as f32 - 9.0) * 0.03).collect();
        let w = Bf16Mat::from_f32(out_dim, in_dim, &w_f32);
        let mut dy = vec![0.0f64; t * out_dim];
        for r in [2, 5] {
            for k in [0, 17, 63, 95] {
                dy[r * out_dim + k] = (r as f64 + 1.0) * 0.15 - (k as f64) * 0.002;
            }
        }
        let mut cpu_dx = vec![-0.5f64; t * in_dim];
        let mut vk_dx = cpu_dx.clone();
        w.matmul_add_dx(&dy, t, &mut cpu_dx);
        vk.matmul_add_dx(&dy, &w.data, t, out_dim, in_dim, &mut vk_dx).unwrap();
        let max_err = cpu_dx.iter().zip(&vk_dx).map(|(a, b)| (a - b).abs()).fold(0.0f64, f64::max);
        assert!(max_err < 1e-4, "sparse dx max_err={max_err}");
        vk.clear_weight_cache();
    }

    #[test]
    fn vk_bf16_splitk_dx_matches_cpu() {
        let Some(vk) = try_open_vk() else { return };
        for (t, out_dim, in_dim, shift) in [
            (8, 1025, 67, 0usize),
            (8, 1024, 128, 1usize),
            (16, 1537, 258, 0usize),
        ] {
            assert!(vk.choose_dx_split_k(t, out_dim, in_dim, 0) > 1);
            let w_f32: Vec<f32> = (0..out_dim * in_dim)
                .map(|i| ((i % 23) as f32 - 11.0) * 0.01)
                .collect();
            let w = Bf16Mat::from_f32(out_dim, in_dim, &w_f32);
            let mut padded = vec![0xFFFFu16; shift];
            padded.extend_from_slice(&w.data);
            let w_slice = &padded[shift..];
            let dy: Vec<f64> = (0..t * out_dim)
                .map(|i| ((i % 13) as f64 - 6.0) * 0.05)
                .collect();
            let mut cpu_dx = vec![0.3f64; t * in_dim];
            let mut vk_dx = cpu_dx.clone();
            w.matmul_add_dx(&dy, t, &mut cpu_dx);
            vk.matmul_add_dx(&dy, w_slice, t, out_dim, in_dim, &mut vk_dx)
                .unwrap();
            let max_err = cpu_dx
                .iter()
                .zip(&vk_dx)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f64, f64::max);
            assert!(
                max_err < 1e-3,
                "splitk dx t={t} out={out_dim} in={in_dim} shift={shift} max_err={max_err}"
            );
            vk.clear_weight_cache();
        }
    }

    #[test]
    fn vk_owned_cache_reuse_lru_eviction_and_clear() {
        let Some(vk) = try_open_vk() else { return };
        let t = 8;
        let in_dim = 64;
        let out_dim = 64; // 64*64*2 = 8192 bytes per matrix
        let x = vec![0.1f64; t * in_dim];
        let w1 = Bf16Mat::from_f32(out_dim, in_dim, &vec![0.05f32; out_dim * in_dim]);
        let w2 = Bf16Mat::from_f32(out_dim, in_dim, &vec![0.06f32; out_dim * in_dim]);
        let w3 = Bf16Mat::from_f32(out_dim, in_dim, &vec![0.07f32; out_dim * in_dim]);

        // Cap fits 2 matrices (16384 B). If host import is active, owned bytes stay 0.
        vk.set_cache_cap_bytes(16_384);
        let _ = vk.matmul_t(&x, &w1.data, t, out_dim, in_dim).unwrap();
        let _ = vk.matmul_t(&x, &w2.data, t, out_dim, in_dim).unwrap();
        assert_eq!(vk.cached_weights(), 2);
        // Touch w1 so w2 becomes LRU.
        let _ = vk.matmul_t(&x, &w1.data, t, out_dim, in_dim).unwrap();
        let _ = vk.matmul_t(&x, &w3.data, t, out_dim, in_dim).unwrap();
        if vk.imported_weights() == 0 {
            assert_eq!(vk.cached_weights(), 2, "LRU eviction keeps owned cache bounded");
            assert!(vk.cached_bytes() <= 16_384);
        } else {
            assert_eq!(vk.cached_bytes(), 0, "zero-copy host import uses 0 owned cache bytes");
            assert_eq!(vk.cached_weights(), 3);
        }
        vk.clear_weight_cache();
        assert_eq!(vk.cached_weights(), 0);
        assert_eq!(vk.cached_bytes(), 0);
        assert_eq!(vk.imported_weights(), 0);
    }

    #[test]
    fn vk_end_to_end_tail_loss_and_grads_match_cpu() {
        use crate::glimmer::body::{
            forward_embed_norm, tail_loss_and_grads_on, GlimmerBackend, GlimmerBody, GlimmerLora,
            GlimmerLoraTargets,
        };
        use crate::glimmer::config::GlimmerConfig;
        let Some(vk) = try_open_vk() else { return };
        let cfg = GlimmerConfig::tiny();
        let body = GlimmerBody::random_seeded(cfg.clone(), 314);
        let lora = GlimmerLora::init_layers(&cfg, 2, 3, 4, 8.0, &GlimmerLoraTargets::o_proj_only(), 271);
        let tokens = vec![1, 7, 13, 19, 25, 31, 2];
        let mask = vec![false, false, true, true, true, false, false];
        let h0 = forward_embed_norm(&cfg, &body.embed_tokens, &tokens).unwrap();

        let (lc, nc, gc) = tail_loss_and_grads_on(
            &cfg, 0, &body.layers, &body.output_norm, &body.lm_head, &tokens, &mask, &h0, &lora, None, GlimmerBackend::Cpu,
        ).unwrap();
        let (lv, nv, gv) = tail_loss_and_grads_on(
            &cfg, 0, &body.layers, &body.output_norm, &body.lm_head, &tokens, &mask, &h0, &lora, None, GlimmerBackend::Vulkan(&vk),
        ).unwrap();
        vk.clear_weight_cache();
        assert_eq!(nc, nv);
        assert!((lc - lv).abs() < 1e-4, "loss mismatch cpu={lc:.6} vk={lv:.6}");
        let gb_c = &gc.layers[3].o.as_ref().unwrap().b;
        let gb_v = &gv.layers[3].o.as_ref().unwrap().b;
        let max_g = gb_c.iter().zip(gb_v).map(|(a, b)| (a - b).abs()).fold(0.0f64, f64::max);
        assert!(max_g < 1e-4, "grad mismatch max={max_g:.3e}");
    }

    #[test]
    fn vk_adopt_draft_body_resident_slabs_match_cpu() {
        use crate::glimmer::body::{
            forward_embed_norm, tail_loss_and_grads_on, GlimmerBackend, GlimmerBody, GlimmerLora,
            GlimmerLoraTargets,
        };
        use crate::glimmer::config::GlimmerConfig;
        let Some(vk) = try_open_vk() else { return };
        let cfg = GlimmerConfig::tiny();
        let body = GlimmerBody::random_seeded(cfg.clone(), 555);
        let draft_layers: Vec<usize> = (0..cfg.num_hidden_layers).collect();
        let mut draft = GlimmerDraftBody::from_body(&body, &draft_layers).unwrap();
        vk.adopt_draft_body(&mut draft).unwrap();
        if vk.device_local_host_visible_heap_bytes() > 0 {
            assert_eq!(vk.resident_slab_count(), cfg.num_hidden_layers + 1);
            assert!(vk.resident_bytes() > 0);
        }
        let lora = GlimmerLora::init_layers(&cfg, 2, 3, 4, 8.0, &GlimmerLoraTargets::o_proj_only(), 777);
        let tokens = vec![1, 7, 13, 19, 25, 31, 2];
        let mask = vec![false, false, true, true, true, false, false];
        let h0 = forward_embed_norm(&cfg, &body.embed_tokens, &tokens).unwrap();

        let (lc, nc, gc) = tail_loss_and_grads_on(
            &cfg, 0, &body.layers, &body.output_norm, &body.lm_head, &tokens, &mask, &h0, &lora, None, GlimmerBackend::Cpu,
        ).unwrap();
        let (lv, nv, gv) = tail_loss_and_grads_on(
            &cfg, 0, &draft.layers, &draft.output_norm, &draft.lm_head, &tokens, &mask, &h0, &lora, None, GlimmerBackend::Vulkan(&vk),
        ).unwrap();
        // clear_weight_cache must NOT invalidate live resident slabs.
        vk.clear_weight_cache();
        assert_eq!(vk.cached_weights(), 0);
        assert_eq!(nc, nv);
        assert!((lc - lv).abs() < 1e-4, "loss mismatch cpu={lc:.6} vk_resident={lv:.6}");
        let gb_c = &gc.layers[3].o.as_ref().unwrap().b;
        let gb_v = &gv.layers[3].o.as_ref().unwrap().b;
        let max_g = gb_c.iter().zip(gb_v).map(|(a, b)| (a - b).abs()).fold(0.0f64, f64::max);
        assert!(max_g < 1e-4, "grad mismatch max={max_g:.3e}");
        // Verify drop ordering: dropping `vk` before `draft` keeps `VkSlab` alive safely.
        drop(vk);
        assert_eq!(draft.lm_head.data.len(), cfg.vocab_size * cfg.hidden_size);
    }

    #[test]
    fn vk_tail_ce_kl_matches_cpu() {
        let Some(vk) = try_open_vk() else { return };
        use crate::glimmer::body::{
            forward_embed_norm, tail_ce_kl_loss_and_grads_on, tail_eval_ce_kl_on, GlimmerBackend,
            GlimmerBody, GlimmerLora, GlimmerLoraTargets,
        };
        use crate::glimmer::config::GlimmerConfig;

        let cfg = GlimmerConfig::tiny();
        let body = GlimmerBody::random_seeded(cfg.clone(), 444);
        let mut lora = GlimmerLora::init_layers(&cfg, 2, 3, 4, 8.0, &GlimmerLoraTargets::o_proj_only(), 9);
        lora.for_each_mut(|m| {
            for (i, b) in m.b.iter_mut().enumerate() {
                *b = ((i % 7) as f32 - 3.0) * 0.05;
            }
        });
        let tokens = vec![1, 7, 13, 19, 2];
        let mask = vec![false, true, true, true, false];
        let h0 = forward_embed_norm(&cfg, &body.embed_tokens, &tokens).unwrap();

        let (cc, kc, nc, gc) = tail_ce_kl_loss_and_grads_on(
            &cfg, 0, &body.layers, &body.output_norm, &body.lm_head, &tokens, &mask, &h0,
            &lora, None, 0.25, true, GlimmerBackend::Cpu,
        ).unwrap();
        let (ec, ek, en) = tail_eval_ce_kl_on(
            &cfg, 0, &body.layers, &body.output_norm, &body.lm_head, &tokens, &mask, &h0,
            &lora, None, GlimmerBackend::Cpu,
        ).unwrap();
        assert_eq!(nc, en);
        assert!(
            (cc - ec).abs() < 1e-12 && (kc - ek).abs() < 1e-12 && kc > 1e-6,
            "ce=({cc},{ec}) kl=({kc},{ek})"
        );

        let (cv, kv, nv, gv) = tail_ce_kl_loss_and_grads_on(
            &cfg, 0, &body.layers, &body.output_norm, &body.lm_head, &tokens, &mask, &h0,
            &lora, None, 0.25, true, GlimmerBackend::Vulkan(&vk),
        ).unwrap();
        assert_eq!(nc, nv);
        assert!((cc - cv).abs() < 1e-4, "ce mismatch cpu={cc:.6} vk={cv:.6}");
        assert!((kc - kv).abs() < 1e-4, "kl mismatch cpu={kc:.6} vk={kv:.6}");
        let gb_c = &gc.layers[3].o.as_ref().unwrap().b;
        let gb_v = &gv.layers[3].o.as_ref().unwrap().b;
        let max_g = gb_c.iter().zip(gb_v).map(|(a, b)| (a - b).abs()).fold(0.0f64, f64::max);
        assert!(max_g < 1e-4, "kl grad mismatch max={max_g:.3e}");
    }

    #[test]
    #[ignore = "real-shape GPU microbenchmark (allocates up to ~3.5 GiB for lm_head)"]
    fn vk_solospec_real_shape_bench() {
        let Some(vk) = try_open_vk() else { return };
        let t = 8usize;
        let shapes = [
            ("attn_q/o", 6656usize, 6656usize),
            ("ff_gate/up", 19968, 6656),
            ("ff_down", 6656, 19968),
            ("lm_head", 262144, 6656),
        ];
        for (name, out_dim, in_dim) in shapes {
            let bytes_w = (out_dim * in_dim * 2) as f64;
            let x = vec![0.01f64; t * in_dim];
            let dy = vec![0.01f64; t * out_dim];
            let w = vec![half::bf16::from_f32(0.01).to_bits(); out_dim * in_dim];
            let iters = if out_dim >= 100_000 { 5 } else { 15 };

            // Warmup (registers/uploads weight)
            let y = vk.matmul_t(&x, &w, t, out_dim, in_dim).unwrap();
            let t0 = std::time::Instant::now();
            for _ in 0..iters {
                let _ = vk.matmul_t(&x, &w, t, out_dim, in_dim).unwrap();
            }
            let ms_t = t0.elapsed().as_secs_f64() * 1000.0 / iters as f64;
            let gbs_t = (bytes_w / 1e9) / (ms_t / 1000.0);

            let mut dx = vec![0.0f64; t * in_dim];
            vk.matmul_add_dx(&dy, &w, t, out_dim, in_dim, &mut dx).unwrap();
            let t1 = std::time::Instant::now();
            for _ in 0..iters {
                dx.fill(0.0);
                vk.matmul_add_dx(&dy, &w, t, out_dim, in_dim, &mut dx).unwrap();
            }
            let ms_dx = t1.elapsed().as_secs_f64() * 1000.0 / iters as f64;
            let gbs_dx = (bytes_w / 1e9) / (ms_dx / 1000.0);

            eprintln!(
                "BENCH {name:10} [t={t}, {out_dim:6}x{in_dim:5}, {:.2} GB] imported={} | mm_t: {ms_t:6.2} ms ({gbs_t:6.1} GB/s) | mm_dx: {ms_dx:6.2} ms ({gbs_dx:6.1} GB/s) | y0={:.4} dx0={:.4}",
                bytes_w / 1e9,
                vk.imported_weights(),
                y[0],
                dx[0]
            );
            assert!(y[0].is_finite() && dx[0].is_finite());
            vk.clear_weight_cache();
        }
    }

    #[test]
    #[ignore = "real-shape GPU T-sweep microbenchmark (T=8,16,32,64; allocates up to ~3.5 GiB for lm_head)"]
    fn vk_solospec_batch_t_sweep() {
        let Some(vk) = try_open_vk() else { return };
        let shapes = [
            ("attn_q/o", 6656usize, 6656usize),
            ("ff_gate/up", 19968, 6656),
            ("ff_down", 6656, 19968),
            ("lm_head", 262144, 6656),
        ];
        for (name, out_dim, in_dim) in shapes {
            let bytes_w = (out_dim * in_dim * 2) as f64;
            let w = vec![half::bf16::from_f32(0.01).to_bits(); out_dim * in_dim];
            for t in [8usize, 16, 32, 64] {
                let x = vec![0.01f64; t * in_dim];
                let dy = vec![0.01f64; t * out_dim];
                let iters = if out_dim >= 100_000 { 3 } else { 8 };

                let _ = vk.matmul_t(&x, &w, t, out_dim, in_dim).unwrap();
                let t_start = std::time::Instant::now();
                let mut total_cvt_ms = 0.0f64;
                let mut total_gpu_ms = 0.0f64;
                let mut y0 = 0.0f64;
                for _ in 0..iters {
                    let bytes_x = t * in_dim * 4;
                    let bytes_y = t * out_dim * 4;
                    let mut st = vk.state.borrow_mut();
                    let (bx, bw, w_off, by, transient, key) =
                        vk.ensure_weight_and_scratch(&mut st, &w, bytes_x, bytes_y).unwrap();
                    let tc = std::time::Instant::now();
                    copy_f64_to_f32(&x, st.scratch_in.as_ref().unwrap().ptr as *mut f32);
                    std::sync::atomic::fence(std::sync::atomic::Ordering::Release);
                    let cvt1 = tc.elapsed().as_secs_f64() * 1000.0;
                    let (pipe, gx, gy) = vk.select_mm_t_pipe_for(t, out_dim, in_dim, w_off).unwrap();
                    let params = MatmulParams { t: t as u32, out_dim: out_dim as u32, in_dim: in_dim as u32, w_elem_offset: w_off, split_k: 1 };
                    let tg = std::time::Instant::now();
                    vk.dispatch_and_wait(&mut st, pipe, bx, bw, by, &params, gx, gy, 1, None).unwrap();
                    total_gpu_ms += tg.elapsed().as_secs_f64() * 1000.0;
                    let tc2 = std::time::Instant::now();
                    let ptr = st.scratch_out.as_ref().unwrap().ptr as *const f32;
                    let yv = copy_f32_to_f64_vec(ptr, t * out_dim);
                    y0 = yv[0];
                    total_cvt_ms += cvt1 + tc2.elapsed().as_secs_f64() * 1000.0;
                    vk.release_if_transient(&mut st, transient, key);
                }
                let ms_t = t_start.elapsed().as_secs_f64() * 1000.0 / iters as f64;
                let gpu_ms_t = total_gpu_ms / iters as f64;
                let cvt_ms_t = total_cvt_ms / iters as f64;
                let gbs_t = (bytes_w / 1e9) / (gpu_ms_t / 1000.0);

                let mut dx = vec![0.0f64; t * in_dim];
                vk.matmul_add_dx(&dy, &w, t, out_dim, in_dim, &mut dx).unwrap();
                let t1 = std::time::Instant::now();
                let mut total_cvt_dx = 0.0f64;
                let mut total_gpu_dx = 0.0f64;
                for _ in 0..iters {
                    dx.fill(0.0);
                    let bytes_dy = t * out_dim * 4;
                    let bytes_dx = t * in_dim * 4;
                    let mut st = vk.state.borrow_mut();
                    let (bdy, bw, w_off, bdx, transient, key) =
                        vk.ensure_weight_and_scratch(&mut st, &w, bytes_dy, bytes_dx).unwrap();
                    let tc = std::time::Instant::now();
                    copy_f64_to_f32(&dy, st.scratch_in.as_ref().unwrap().ptr as *mut f32);
                    copy_f64_to_f32(&dx, st.scratch_out.as_ref().unwrap().ptr as *mut f32);
                    std::sync::atomic::fence(std::sync::atomic::Ordering::Release);
                    let cvt1 = tc.elapsed().as_secs_f64() * 1000.0;
                    let split_k = vk.choose_dx_split_k(t, out_dim, in_dim, w_off);
                    let (pipe, gx, gy) = vk.select_mm_dx_pipe_for(t, in_dim, w_off).unwrap();
                    let params = MatmulParams { t: t as u32, out_dim: out_dim as u32, in_dim: in_dim as u32, w_elem_offset: w_off, split_k };
                    let (out_buf, reduce_dx) = if split_k > 1 {
                        let p_buf = vk.ensure_partials(&mut st, (split_k as usize) * bytes_dx).unwrap();
                        (p_buf, Some((bdx, (t * in_dim) as u32)))
                    } else {
                        (bdx, None)
                    };
                    let tg = std::time::Instant::now();
                    vk.dispatch_and_wait(&mut st, pipe, bdy, bw, out_buf, &params, gx, gy, split_k, reduce_dx).unwrap();
                    total_gpu_dx += tg.elapsed().as_secs_f64() * 1000.0;
                    let tc2 = std::time::Instant::now();
                    let ptr = st.scratch_out.as_ref().unwrap().ptr as *const f32;
                    copy_f32_to_f64(ptr, &mut dx);
                    total_cvt_dx += cvt1 + tc2.elapsed().as_secs_f64() * 1000.0;
                    vk.release_if_transient(&mut st, transient, key);
                }
                let ms_dx = t1.elapsed().as_secs_f64() * 1000.0 / iters as f64;
                let gpu_ms_dx = total_gpu_dx / iters as f64;
                let cvt_ms_dx = total_cvt_dx / iters as f64;
                let gbs_dx = (bytes_w / 1e9) / (gpu_ms_dx / 1000.0);

                eprintln!(
                    "SWEEP {name:10} T={t:2} [{out_dim:6}x{in_dim:5}] | mm_t: tot={ms_t:6.2} gpu={gpu_ms_t:6.2} cvt={cvt_ms_t:5.2} ms ({gbs_t:6.1} GB/s) | mm_dx: tot={ms_dx:6.2} gpu={gpu_ms_dx:6.2} cvt={cvt_ms_dx:5.2} ms ({gbs_dx:6.1} GB/s) | y0={y0:.4} dx0={:.4}",
                    dx[0]
                );
                assert!(y0.is_finite() && dx[0].is_finite());
            }
            vk.clear_weight_cache();
        }
    }

    #[test]
    fn vk_head_solospec_loss_and_dx_matches_cpu() {
        let Some(vk) = try_open_vk() else { return };
        use crate::loss::solospec::{solospec_loss_and_grad_sparse, SoloSpecLossKind};
        let (t, h, v) = (6usize, 64usize, 513usize);
        let x: Vec<f64> = (0..t * h).map(|i| ((i % 29) as f64 - 14.0) * 0.04).collect();
        let w_f32: Vec<f32> = (0..v * h).map(|i| ((i % 23) as f32 - 11.0) * 0.03).collect();
        let w = Bf16Mat::from_f32(v, h, &w_f32);
        let om = 0.2f64;

        // Two items: [0..3) and [3..6), ragged active sets.
        let base_rows = [0usize, 3usize];
        let act0 = [0usize, 2usize];
        let act1 = [0usize, 1usize, 2usize];
        let active_pos: [&[usize]; 2] = [&act0, &act1];
        let r00: Vec<(u32, f64)> = vec![(11, 0.4), (500, 0.35), (11, 0.1), (3, 0.15)];
        let r01: Vec<(u32, f64)> = vec![(512, 1.0)];
        let r10: Vec<(u32, f64)> = vec![(0, 0.25), (255, 0.5), (256, 0.25)];
        let r11: Vec<(u32, f64)> = vec![(7, 0.6), (42, 0.4)];
        let r12: Vec<(u32, f64)> = vec![(199, 0.8), (200, 0.2)];
        let sp0: [&[(u32, f64)]; 2] = [&r00, &r01];
        let sp1: [&[(u32, f64)]; 3] = [&r10, &r11, &r12];
        let sp_items: [&[&[(u32, f64)]]; 2] = [&sp0, &sp1];

        for cap in [20.0f64, 0.0f64] {
            let raw_cpu = w.matmul_t(&x, t);
            let capped_cpu: Vec<f64> = raw_cpu
                .iter()
                .map(|&l| {
                    let z = l * om;
                    if cap > 0.0 { cap * (z / cap).tanh() } else { z }
                })
                .collect();
            let cpu_tokens: Vec<u32> = (0..t)
                .map(|r| {
                    let row = &capped_cpu[r * v..(r + 1) * v];
                    let (mut bi, mut bv) = (0usize, f64::NEG_INFINITY);
                    for (i, &val) in row.iter().enumerate() {
                        if val > bv {
                            bv = val;
                            bi = i;
                        }
                    }
                    bi as u32
                })
                .collect();

            let head = vk
                .head_forward_softcap_argmax(&x, &w.data, t, v, h, om, cap)
                .unwrap();
            assert_eq!(head.draft_tokens, cpu_tokens, "cap={cap} argmax mismatch");

            for kind in [SoloSpecLossKind::TvCe, SoloSpecLossKind::ElCe] {
                for ce_mode in [SoloSpecCeMode::HardArgmax, SoloSpecCeMode::SoftDist] {
                    let cfg = SoloSpecLossConfig {
                        kind,
                        lambda_tv: 2.7,
                        lambda_ce: 0.3,
                        gamma: 0.043,
                        ce_mode,
                    };
                    let (sums, abs_rows, vk_dh) = vk
                        .head_solospec_loss_and_dx(&head, &w.data, h, &base_rows, &active_pos, &sp_items, &cfg)
                        .unwrap();
                    assert_eq!(abs_rows, vec![0, 2, 3, 4, 5]);
                    let mut d_act_logits = vec![0.0f64; abs_rows.len() * v];
                    let mut ai = 0usize;
                    for gi in 0..2 {
                        let lg = &capped_cpu[base_rows[gi] * v..(base_rows[gi] + 3) * v];
                        let out = solospec_loss_and_grad_sparse(
                            lg,
                            sp_items[gi],
                            3,
                            v,
                            active_pos[gi],
                            &cfg,
                        )
                        .unwrap();
                        assert!(
                            (sums[gi].loss - out.loss).abs() < 1e-4,
                            "cap={cap} {kind:?}/{ce_mode:?} item={gi} loss vk={} cpu={}",
                            sums[gi].loss,
                            out.loss
                        );
                        assert!((sums[gi].tv_component - out.tv_component).abs() < 1e-4);
                        assert!((sums[gi].ce_component - out.ce_component).abs() < 1e-4);
                        assert!((sums[gi].expected_length - out.expected_length).abs() < 1e-4);
                        for &pos in active_pos[gi] {
                            let abs_r = base_rows[gi] + pos;
                            for c in 0..v {
                                let mut g = out.d_logits[pos * v + c];
                                if cap > 0.0 {
                                    let s = capped_cpu[abs_r * v + c] / cap;
                                    g *= 1.0 - s * s;
                                }
                                d_act_logits[ai * v + c] = g * om;
                            }
                            ai += 1;
                        }
                    }
                    let mut cpu_dh = vec![0.0f64; abs_rows.len() * h];
                    w.matmul_add_dx(&d_act_logits, abs_rows.len(), &mut cpu_dh);
                    let max_dh = cpu_dh
                        .iter()
                        .zip(&vk_dh)
                        .map(|(a, b)| (a - b).abs())
                        .fold(0.0f64, f64::max);
                    assert!(
                        max_dh < 1e-4,
                        "cap={cap} {kind:?}/{ce_mode:?} max_dh={max_dh:.3e}"
                    );
                }
            }
        }
        vk.clear_weight_cache();
    }

    #[test]
    fn vk_stream_load_from_dir_on_matches_cpu() {
        let Some(vk) = try_open_vk() else { return };
        use crate::glimmer::body::{GlimmerBackend, GlimmerBody};
        use crate::glimmer::config::GlimmerConfig;
        use crate::glimmer::solospec::{forward_solospec_draft, BlockMaskMode, GlimmerDraftBody};
        use half::bf16;
        use safetensors::tensor::{Dtype as StDtype, TensorView};
        use std::collections::BTreeMap;

        let cfg = GlimmerConfig::tiny();
        let body = GlimmerBody::random_seeded(cfg.clone(), 77);
        let dir = tempfile::tempdir().unwrap();
        let mut raw_bufs: Vec<(String, Vec<usize>, Vec<u8>)> = Vec::new();
        fn push_bf16(out: &mut Vec<(String, Vec<usize>, Vec<u8>)>, name: String, m: &Bf16Mat) {
            let mut bytes = Vec::with_capacity(m.data.len() * 2);
            for &w in m.data.iter() {
                bytes.extend_from_slice(&w.to_le_bytes());
            }
            out.push((name, vec![m.out_dim, m.in_dim], bytes));
        }
        fn push_norm(out: &mut Vec<(String, Vec<usize>, Vec<u8>)>, name: String, v: &[f32], shift: f32) {
            let mut bytes = Vec::with_capacity(v.len() * 2);
            for &x in v {
                bytes.extend_from_slice(&bf16::from_f32(x - shift).to_bits().to_le_bytes());
            }
            out.push((name, vec![v.len()], bytes));
        }
        push_bf16(&mut raw_bufs, "model.language_model.embed_tokens.weight".into(), &body.embed_tokens);
        push_bf16(&mut raw_bufs, "lm_head.weight".into(), &body.lm_head);
        push_norm(&mut raw_bufs, "model.language_model.norm.weight".into(), &body.output_norm, 0.0);
        for (i, l) in body.layers.iter().enumerate() {
            let p = format!("model.language_model.layers.{i}");
            push_norm(&mut raw_bufs, format!("{p}.input_layernorm.weight"), &l.input_norm, 1.0);
            push_norm(&mut raw_bufs, format!("{p}.post_attention_layernorm.weight"), &l.post_attn_norm, 1.0);
            push_norm(&mut raw_bufs, format!("{p}.pre_feedforward_layernorm.weight"), &l.pre_ffn_norm, 1.0);
            push_norm(&mut raw_bufs, format!("{p}.post_feedforward_layernorm.weight"), &l.post_ffn_norm, 1.0);
            push_bf16(&mut raw_bufs, format!("{p}.self_attn.q_proj.weight"), &l.q_proj);
            push_bf16(&mut raw_bufs, format!("{p}.self_attn.k_proj.weight"), &l.k_proj);
            push_bf16(&mut raw_bufs, format!("{p}.self_attn.v_proj.weight"), &l.v_proj);
            push_bf16(&mut raw_bufs, format!("{p}.self_attn.gate_proj.weight"), &l.gate_proj);
            push_bf16(&mut raw_bufs, format!("{p}.self_attn.o_proj.weight"), &l.o_proj);
            push_bf16(&mut raw_bufs, format!("{p}.mlp.gate_proj.weight"), &l.ff_gate_proj);
            push_bf16(&mut raw_bufs, format!("{p}.mlp.up_proj.weight"), &l.ff_up_proj);
            push_bf16(&mut raw_bufs, format!("{p}.mlp.down_proj.weight"), &l.ff_down_proj);
        }
        let mut map = BTreeMap::new();
        for (name, shape, bytes) in &raw_bufs {
            map.insert(name.as_str(), TensorView::new(StDtype::BF16, shape.clone(), bytes).unwrap());
        }
        let serialized = safetensors::tensor::serialize(map, None).unwrap();
        std::fs::write(dir.path().join("model.safetensors"), serialized).unwrap();

        let ids = [0usize, 1, 2, 3];
        let cpu_draft = GlimmerDraftBody::load_from_dir(dir.path(), cfg.clone(), &ids).unwrap();
        let vk_draft = GlimmerDraftBody::load_from_dir_on(
            dir.path(),
            cfg.clone(),
            &ids,
            GlimmerBackend::Vulkan(&vk),
        )
        .unwrap();
        if vk.can_adopt_bytes(1024) {
            assert_eq!(vk.resident_slab_count(), ids.len() + 1);
        }
        let embeds: Vec<f64> = (0..4 * cfg.hidden_size)
            .map(|i| ((i % 19) as f64 - 9.0) * 0.05)
            .collect();
        let c_out = forward_solospec_draft(
            &cpu_draft,
            None,
            0,
            &embeds,
            4,
            BlockMaskMode::BidirectionalBlock,
            None,
            None,
            GlimmerBackend::Cpu,
        )
        .unwrap();
        let v_out = forward_solospec_draft(
            &vk_draft,
            None,
            0,
            &embeds,
            4,
            BlockMaskMode::BidirectionalBlock,
            None,
            None,
            GlimmerBackend::Vulkan(&vk),
        )
        .unwrap();
        let max_err = c_out
            .capped_logits()
            .iter()
            .zip(v_out.capped_logits())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f64, f64::max);
        assert!(max_err < 1e-4, "stream-loaded vk draft max_err={max_err:.3e}");
    }

    fn test_bf16_mat(out_dim: usize, in_dim: usize, seed: u64) -> Bf16Mat {
        let data: Vec<f32> = (0..out_dim * in_dim)
            .map(|i| {
                let x = ((i as u64)
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(seed)
                    >> 40) as f32;
                (x / (1u64 << 23) as f32 - 1.0) * 0.2
            })
            .collect();
        Bf16Mat::from_f32(out_dim, in_dim, &data)
    }

    #[test]
    fn vk_head_rows_topk_matches_cpu() {
        let Some(vk) = try_open_vk() else { return };
        use crate::glimmer::TopKCarry;

        let t = 5usize;
        let v = 313usize;
        let h = 19usize;
        let w = test_bf16_mat(v, h, 401);
        let x: Vec<f64> = (0..t * h).map(|i| ((i * 29 + 7) % 31) as f64 * 0.03 - 0.45).collect();
        let head = vk
            .head_forward_softcap_argmax(&x, &w.data, t, v, h, 0.5, 30.0)
            .unwrap();
        // Inject deterministic ties and non-finite entries into GPU-resident logits for row 3
        // and row 4 (where only 2 values are finite) to verify exact tie-break and NaN/Inf skip.
        let mut cpu_logits: Vec<f64> = w
            .matmul_t(&x, t)
            .into_iter()
            .map(|l| 30.0 * ((l * 0.5) / 30.0).tanh())
            .collect();
        {
            let mut st = vk.state.borrow_mut();
            let (logits_buf, ptr) = {
                let b = st.head.logits.as_ref().unwrap();
                (b.buf, b.ptr as *mut f32)
            };
            let mut row3 = vec![0.0f32; v];
            let mut row4 = vec![0.0f32; v];
            if ptr.is_null() {
                let r3_b = unsafe { std::slice::from_raw_parts_mut(row3.as_mut_ptr() as *mut u8, v * 4) };
                vk.download_bytes_staged(&mut st, logits_buf, (3 * v * 4) as u64, r3_b).unwrap();
            }
            for (row, idx_vals) in [
                (3usize, vec![(17, 9.5f32), (3, 9.5f32), (250, 9.5f32), (9, f32::NAN), (12, f32::INFINITY)]),
            ] {
                for (c, val) in idx_vals {
                    if !ptr.is_null() {
                        unsafe { *ptr.add(row * v + c) = val };
                    } else {
                        row3[c] = val;
                    }
                    cpu_logits[row * v + c] = val as f64;
                }
            }
            for c in 0..v {
                let val = if c == 42 {
                    1.25f32
                } else if c == 11 {
                    1.25f32
                } else {
                    f32::NAN
                };
                if !ptr.is_null() {
                    unsafe { *ptr.add(4 * v + c) = val };
                } else {
                    row4[c] = val;
                }
                cpu_logits[4 * v + c] = val as f64;
            }
            if ptr.is_null() {
                let r3_b = unsafe { std::slice::from_raw_parts(row3.as_ptr() as *const u8, v * 4) };
                let r4_b = unsafe { std::slice::from_raw_parts(row4.as_ptr() as *const u8, v * 4) };
                vk.upload_bytes_staged(&mut st, logits_buf, (3 * v * 4) as u64, r3_b).unwrap();
                vk.upload_bytes_staged(&mut st, logits_buf, (4 * v * 4) as u64, r4_b).unwrap();
            }
        }
        std::sync::atomic::fence(std::sync::atomic::Ordering::Release);

        let req_rows = [4usize, 0, 3, 2];
        for k in [1usize, 4, 8, 16, 32, 35] {
            let got = vk.head_rows_topk(&head, &req_rows, k).unwrap();
            assert_eq!(got.len(), req_rows.len());
            for (ri, &abs_r) in req_rows.iter().enumerate() {
                let row = &cpu_logits[abs_r * v..(abs_r + 1) * v];
                let expected = TopKCarry::from_logits_f64(row, k).unwrap();
                assert_eq!(
                    got[ri].len(),
                    expected.entries.len(),
                    "k={k} row={abs_r} len mismatch: {:?} vs {:?}",
                    got[ri],
                    expected.entries
                );
                for (&(etok, eprob), &(gtok, gprob)) in expected.entries.iter().zip(&got[ri]) {
                    assert_eq!(gtok, etok, "k={k} row={abs_r} id mismatch");
                    assert!(
                        (gprob as f64 - eprob).abs() < 1e-5,
                        "k={k} row={abs_r} tok={gtok}: gpu={gprob} cpu={eprob}"
                    );
                }
                if abs_r == 4 && k >= 2 {
                    assert_eq!(got[ri][0].0, 11);
                    assert_eq!(got[ri][1].0, 42);
                }
                if abs_r == 3 && k >= 3 {
                    assert_eq!(got[ri][0].0, 3);
                    assert_eq!(got[ri][1].0, 17);
                    assert_eq!(got[ri][2].0, 250);
                }
            }
        }
        vk.clear_weight_cache();
    }

    #[test]
    fn vk_multi_dispatch_and_staged_slab_match_cpu() {
        let Some(vk) = try_open_vk() else { return };
        let in_dim = 67usize;
        let outs = [41usize, 19, 64, 128];
        let mats: Vec<Bf16Mat> = outs
            .iter()
            .enumerate()
            .map(|(i, &o)| test_bf16_mat(o, in_dim, 500 + i as u64))
            .collect();
        let mat_refs: Vec<&Bf16Mat> = mats.iter().collect();
        let _ = vk.stage_mats_slab_device_local(&mat_refs).unwrap();

        for t in [8usize, 16, 32, 37] {
            let x: Vec<f64> = (0..t * in_dim)
                .map(|i| ((i * 17 + 3) % 23) as f64 * 0.04 - 0.4)
                .collect();
            let jobs_t: Vec<(&[u16], usize)> =
                mats.iter().map(|m| (&*m.data, m.out_dim)).collect();
            let ys = vk.matmul_t_multi(&x, &jobs_t, t, in_dim).unwrap();
            assert_eq!(ys.len(), mats.len());
            for (mi, m) in mats.iter().enumerate() {
                let cpu_y = m.matmul_t(&x, t);
                let err = cpu_y
                    .iter()
                    .zip(&ys[mi])
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f64, f64::max);
                assert!(err < 1e-4, "matmul_t_multi t={t} m={mi} err={err:.3e}");
            }

            let dys: Vec<Vec<f64>> = outs
                .iter()
                .enumerate()
                .map(|(mi, &o)| {
                    (0..t * o)
                        .map(|i| ((i * 13 + mi * 7) % 19) as f64 * 0.03 - 0.25)
                        .collect()
                })
                .collect();
            let jobs_dx: Vec<(&[f64], &[u16], usize)> = mats
                .iter()
                .zip(&dys)
                .map(|(m, dy)| (dy.as_slice(), &*m.data, m.out_dim))
                .collect();
            for add_existing in [false, true] {
                let init: Vec<f64> = (0..t * in_dim)
                    .map(|i| if add_existing { ((i % 11) as f64 - 5.0) * 0.1 } else { 99.0 })
                    .collect();
                let mut cpu_dx = if add_existing { init.clone() } else { vec![0.0; t * in_dim] };
                for (m, dy) in mats.iter().zip(&dys) {
                    m.matmul_add_dx(dy, t, &mut cpu_dx);
                }
                let mut vk_dx = init;
                vk.matmul_add_dx_multi(&jobs_dx, t, in_dim, &mut vk_dx, add_existing)
                    .unwrap();
                let err = cpu_dx
                    .iter()
                    .zip(&vk_dx)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f64, f64::max);
                assert!(
                    err < 1e-4,
                    "matmul_add_dx_multi t={t} add={add_existing} err={err:.3e}"
                );
            }
        }
        vk.clear_weight_cache();
    }

    #[test]
    fn vk_head_multi_wg_matches_cpu() {
        let Some(vk) = try_open_vk() else { return };
        use crate::loss::solospec::{solospec_loss_and_grad_sparse, SoloSpecCeMode, SoloSpecLossConfig, SoloSpecLossKind};

        let t = 4usize;
        let v = 8209usize; // > 8192 triggers split_v = 16 multi-WG path
        let h = 16usize;
        let w = test_bf16_mat(v, h, 701);
        let x: Vec<f64> = (0..t * h).map(|i| ((i * 37 + 5) % 41) as f64 * 0.03 - 0.6).collect();
        let head = vk.head_forward_softcap_argmax(&x, &w.data, t, v, h, 0.7, 30.0).unwrap();
        let capped_cpu: Vec<f64> = w
            .matmul_t(&x, t)
            .into_iter()
            .map(|l| 30.0 * ((l * 0.7) / 30.0).tanh())
            .collect();
        for r in 0..t {
            let row = &capped_cpu[r * v..(r + 1) * v];
            let best_i = row
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.partial_cmp(b.1).unwrap().then_with(|| b.0.cmp(&a.0)))
                .unwrap()
                .0;
            assert_eq!(head.draft_tokens[r] as usize, best_i, "multi-wg argmax row={r}");
        }
        let s0 = [(17u32, 0.5f64), (8200u32, 0.3), (4096u32, 0.2)];
        let s1 = [(3u32, 0.7f64), (8208u32, 0.3)];
        let sp_refs: [&[&[(u32, f64)]]; 1] = [&[&s0[..], &s1[..]]];
        let act_refs: [&[usize]; 1] = [&[0usize, 2usize]];
        let cfg = SoloSpecLossConfig {
            kind: SoloSpecLossKind::TvCe,
            ce_mode: SoloSpecCeMode::SoftDist,
            lambda_tv: 1.0,
            lambda_ce: 0.5,
            gamma: 0.1,
        };
        let (sums, abs_rows, vk_dh) = vk
            .head_solospec_loss_and_dx(&head, &w.data, h, &[1], &act_refs, &sp_refs, &cfg)
            .unwrap();
        let cpu_out = solospec_loss_and_grad_sparse(
            &capped_cpu[v..4 * v],
            &[&s0[..], &s1[..]],
            3,
            v,
            &[0, 2],
            &cfg,
        )
        .unwrap();
        assert!((sums[0].loss - cpu_out.loss).abs() < 1e-4, "vk={} cpu={}", sums[0].loss, cpu_out.loss);
        assert!((sums[0].tv_component - cpu_out.tv_component).abs() < 1e-4);
        assert!((sums[0].ce_component - cpu_out.ce_component).abs() < 1e-4);
        let mut d_act_logits = vec![0.0f64; abs_rows.len() * v];
        for (ai, &pos) in [0usize, 2usize].iter().enumerate() {
            let abs_r = 1 + pos;
            for c in 0..v {
                let s = capped_cpu[abs_r * v + c] / 30.0;
                d_act_logits[ai * v + c] = cpu_out.d_logits[pos * v + c] * (1.0 - s * s) * 0.7;
            }
        }
        let mut cpu_dh = vec![0.0f64; abs_rows.len() * h];
        w.matmul_add_dx(&d_act_logits, abs_rows.len(), &mut cpu_dh);
        let max_dh = cpu_dh.iter().zip(&vk_dh).map(|(a, b)| (a - b).abs()).fold(0.0f64, f64::max);
        assert!(max_dh < 1e-4, "multi-wg head max_dh={max_dh:.3e}");
        vk.clear_weight_cache();
    }

    #[test]
    fn vk_attn_fwd_bwd_matches_cpu() {
        let Some(vk) = try_open_vk() else { return };
        let n_heads = 4usize;
        let n_kv = 2usize;
        let hd = 13usize; // ragged head_dim
        let qd = n_heads * hd;
        let kvd = n_kv * hd;
        let g_size = n_heads / n_kv;
        let scale = 1.0 / (hd as f64).sqrt();
        let p_lens = [5usize, 2];
        let b_lens = [4usize, 3];
        let total_t: usize = b_lens.iter().sum();
        let offsets = [0usize, b_lens[0]];
        let qr: Vec<f64> = (0..total_t * qd).map(|i| ((i * 19 + 3) % 29) as f64 * 0.05 - 0.7).collect();
        let k_alls: Vec<Vec<f64>> = (0..2)
            .map(|gi| {
                (0..(p_lens[gi] + b_lens[gi]) * kvd)
                    .map(|i| ((i * 11 + gi * 17 + 1) % 23) as f64 * 0.05 - 0.55)
                    .collect()
            })
            .collect();
        let v_alls: Vec<Vec<f64>> = (0..2)
            .map(|gi| {
                (0..(p_lens[gi] + b_lens[gi]) * kvd)
                    .map(|i| ((i * 7 + gi * 13 + 5) % 19) as f64 * 0.06 - 0.5)
                    .collect()
            })
            .collect();
        let d_ao: Vec<f64> = (0..total_t * qd).map(|i| ((i * 23 + 2) % 31) as f64 * 0.04 - 0.6).collect();
        let vk_items: Vec<VkAttnItem<'_>> = (0..2)
            .map(|gi| VkAttnItem {
                prefix_len: p_lens[gi],
                block_len: b_lens[gi],
                k_all: &k_alls[gi],
                v_all: &v_alls[gi],
            })
            .collect();

        for bidir in [false, true] {
            for window in [None, Some(4usize)] {
                let (vk_out, vk_lse) = vk
                    .attn_fwd(&qr, &vk_items, n_heads, n_kv, hd, bidir, window, scale)
                    .unwrap();
                let (vk_dq, vk_dk, vk_dv) = vk
                    .attn_bwd(&qr, &vk_out, &d_ao, &vk_lse, &vk_items, n_heads, n_kv, hd, bidir, window, scale)
                    .unwrap();
                let mut cpu_out = vec![0.0f64; total_t * qd];
                let mut cpu_dq = vec![0.0f64; total_t * qd];
                let mut cpu_dk = vec![0.0f64; total_t * kvd];
                let mut cpu_dv = vec![0.0f64; total_t * kvd];
                for gi in 0..2 {
                    let p_len = p_lens[gi];
                    let b_len = b_lens[gi];
                    let off = offsets[gi];
                    let total = p_len + b_len;
                    for qh in 0..n_heads {
                        let kvh = qh / g_size;
                        for bi in 0..b_len {
                            let abs_i = p_len + bi;
                            let j_hi = if bidir { total } else { abs_i + 1 };
                            let j_lo = window.map_or(0, |w| (abs_i + 1).saturating_sub(w));
                            let mut scores = vec![f64::NEG_INFINITY; total];
                            let mut max_s = f64::NEG_INFINITY;
                            let qo = (off + bi) * qd + qh * hd;
                            for j in j_lo..j_hi {
                                if window.is_some_and(|w| abs_i.abs_diff(j) >= w) {
                                    continue;
                                }
                                let ko = j * kvd + kvh * hd;
                                let dot: f64 = (0..hd).map(|d| qr[qo + d] * k_alls[gi][ko + d]).sum();
                                let sc = dot * scale;
                                scores[j] = sc;
                                max_s = max_s.max(sc);
                            }
                            let mut se = 0.0f64;
                            for j in j_lo..j_hi {
                                if scores[j].is_finite() {
                                    scores[j] = (scores[j] - max_s).exp();
                                    se += scores[j];
                                } else {
                                    scores[j] = 0.0;
                                }
                            }
                            let inv = 1.0 / se;
                            let mut dp = vec![0.0f64; total];
                            let mut dot_dp = 0.0f64;
                            for j in j_lo..j_hi {
                                let p = scores[j] * inv;
                                if p == 0.0 {
                                    continue;
                                }
                                let vo = j * kvd + kvh * hd;
                                let mut d_p = 0.0f64;
                                for d in 0..hd {
                                    cpu_out[qo + d] += p * v_alls[gi][vo + d];
                                    d_p += d_ao[qo + d] * v_alls[gi][vo + d];
                                    if j >= p_len {
                                        cpu_dv[(off + j - p_len) * kvd + kvh * hd + d] += p * d_ao[qo + d];
                                    }
                                }
                                dp[j] = d_p;
                                dot_dp += p * d_p;
                            }
                            for j in j_lo..j_hi {
                                let p = scores[j] * inv;
                                if p == 0.0 {
                                    continue;
                                }
                                let ds = p * (dp[j] - dot_dp) * scale;
                                let ko = j * kvd + kvh * hd;
                                for d in 0..hd {
                                    cpu_dq[qo + d] += ds * k_alls[gi][ko + d];
                                    if j >= p_len {
                                        cpu_dk[(off + j - p_len) * kvd + kvh * hd + d] += ds * qr[qo + d];
                                    }
                                }
                            }
                        }
                    }
                }
                let max_err = |a: &[f64], b: &[f64]| {
                    a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0f64, f64::max)
                };
                assert!(max_err(&cpu_out, &vk_out) < 1e-4, "bidir={bidir} win={window:?} out");
                assert!(max_err(&cpu_dq, &vk_dq) < 1e-4, "bidir={bidir} win={window:?} dq");
                assert!(max_err(&cpu_dk, &vk_dk) < 1e-4, "bidir={bidir} win={window:?} dk");
                assert!(max_err(&cpu_dv, &vk_dv) < 1e-4, "bidir={bidir} win={window:?} dv");
            }
        }
    }

    #[test]
    fn vk_lora_tail_fusion_adamw_and_m32_match_cpu() {
        let Some(vk) = try_open_vk() else { return };
        use crate::glimmer::body::GlimmerLoraMat;
        use crate::glimmer::sit::{update_slice, GlimmerSitConfig};
        use crate::glimmer::tail_fusion::GlimmerTailFusion;
        use rand_chacha::rand_core::SeedableRng;

        let in_dim = 66usize;
        let outs = [32usize, 64, 37, 96];
        let mats: Vec<Bf16Mat> = outs
            .iter()
            .enumerate()
            .map(|(i, &o)| test_bf16_mat(o, in_dim, 900 + i as u64))
            .collect();
        let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(42);
        let mut loras: Vec<GlimmerLoraMat> = outs
            .iter()
            .map(|&o| {
                let mut m = GlimmerLoraMat::new(in_dim, o, 8, 16.0, &mut rng);
                for (i, v) in m.b.iter_mut().enumerate() {
                    *v = ((i % 13) as f32 - 6.0) * 0.02;
                }
                m
            })
            .collect();
        for m in &loras {
            vk.register_train_param(&m.a).unwrap();
            vk.register_train_param(&m.b).unwrap();
        }
        let mut fusion = GlimmerTailFusion::init(2, 16, 12, 4, 1e-5, 99).unwrap();
        vk.register_train_param(&fusion.fc_down).unwrap();
        vk.register_train_param(&fusion.fc_up).unwrap();

        // Exercise ragged fallback (in_dim=66) for mm_t_tile_m32 / mm_dx_r32 plus fused LoRA fwd/bwd.
        let t = 32usize;
        let x: Vec<f64> = (0..t * in_dim).map(|i| ((i * 13 + 7) % 23) as f64 * 0.03 - 0.3).collect();
        let jobs_t: Vec<(&[u16], usize)> = mats.iter().map(|m| (&*m.data, m.out_dim)).collect();
        let ls: Vec<Option<VkLoraSite<'_>>> = loras
            .iter()
            .map(|m| Some(VkLoraSite { a: &m.a, b: &m.b, rank: m.rank, scale: m.scale as f32 }))
            .collect();
        let vk_ys = vk.proj_and_lora_fwd_multi(&x, &jobs_t, &ls, t, in_dim).unwrap();
        for (mi, (m, lm)) in mats.iter().zip(&loras).enumerate() {
            let mut cy = m.matmul_t(&x, t);
            lm.add_forward(&x, t, &mut cy);
            let err = cy.iter().zip(&vk_ys[mi]).map(|(a, b)| (a - b).abs()).fold(0.0f64, f64::max);
            assert!(err < 1e-4, "proj_and_lora_fwd m={mi} err={err:.3e}");
        }

        let dys: Vec<Vec<f64>> = outs
            .iter()
            .enumerate()
            .map(|(mi, &o)| (0..t * o).map(|i| ((i * 7 + mi * 11) % 19) as f64 * 0.02 - 0.18).collect())
            .collect();
        let jobs_b: Vec<(&[f64], &[u16], usize)> =
            mats.iter().zip(&dys).map(|(m, dy)| (dy.as_slice(), &*m.data, m.out_dim)).collect();
        let mut vk_dx = vec![0.0f64; t * in_dim];
        vk.proj_and_lora_bwd_multi(&x, &jobs_b, &ls, t, in_dim, &mut vk_dx, false)
            .unwrap();
        let mut cpu_dx = vec![0.0f64; t * in_dim];
        let mut cpu_lgrads: Vec<_> = loras.iter().map(|m| m.zero_grad()).collect();
        let mut cpu_norm_sq = 0.0f64;
        for ((m, lm), (dy, lg)) in mats.iter().zip(&loras).zip(dys.iter().zip(&mut cpu_lgrads)) {
            m.matmul_add_dx(dy, t, &mut cpu_dx);
            lm.backward(&x, dy, t, &mut cpu_dx, lg);
            cpu_norm_sq += lg.a.iter().map(|v| v * v).sum::<f64>();
            cpu_norm_sq += lg.b.iter().map(|v| v * v).sum::<f64>();
        }
        let err_dx = cpu_dx.iter().zip(&vk_dx).map(|(a, b)| (a - b).abs()).fold(0.0f64, f64::max);
        assert!(err_dx < 1e-4, "proj_and_lora_bwd err_dx={err_dx:.3e}");

        // TailFusion GPU fwd + bwd parity.
        let emb_list: Vec<Vec<f64>> = (0..3)
            .map(|gi| (0..4 * 16).map(|i| ((i + gi * 5) % 17) as f64 * 0.03 - 0.25).collect())
            .collect();
        let taps: Vec<Vec<f64>> = (0..3)
            .map(|gi| (0..32).map(|i| ((i * 5 + gi * 3) % 13) as f64 * 0.05 - 0.3).collect())
            .collect();
        let (cpu_f, cpu_fc) = fusion.forward_batch(&emb_list, &taps, 4).unwrap();
        let (vk_f, vk_fc) = fusion.forward_batch_vk(&emb_list, &taps, 4, &vk).unwrap();
        for gi in 0..3 {
            let err = cpu_f[gi].iter().zip(&vk_f[gi]).map(|(a, b)| (a - b).abs()).fold(0.0f64, f64::max);
            assert!(err < 1e-4, "tf_fwd gi={gi} err={err:.3e}");
        }
        let d_x0: Vec<f64> = (0..3 * 4 * 16).map(|i| ((i * 17 + 1) % 29) as f64 * 0.02 - 0.28).collect();
        let mut cpu_fg = fusion.zero_grad();
        let mut vk_fg = fusion.zero_grad();
        fusion.backward(&cpu_fc, &d_x0, &mut cpu_fg);
        fusion.backward_vk(&vk_fc, &d_x0, &mut vk_fg, &vk).unwrap();
        cpu_norm_sq += cpu_fg.fc_down.iter().map(|v| v * v).sum::<f64>();
        cpu_norm_sq += cpu_fg.fc_up.iter().map(|v| v * v).sum::<f64>();
        let vk_norm_sq = vk.train_grad_norm_sq().unwrap();
        let rel_norm = (vk_norm_sq - cpu_norm_sq).abs() / cpu_norm_sq.max(1.0);
        assert!(rel_norm < 1e-4, "norm_sq vk={vk_norm_sq} cpu={cpu_norm_sq} rel={rel_norm:.3e}");

        // GPU AdamW matches CPU `update_slice` and zeros gradients.
        let cfg = GlimmerSitConfig { lr: 1e-3, beta1: 0.9, beta2: 0.95, eps: 1e-8, weight_decay: 0.01, grad_clip: 1.0, kl_beta: 0.0 };
        let b1 = cfg.beta1;
        let b2 = cfg.beta2;
        let bc1 = 1.0 - b1;
        let bc2 = 1.0 - b2;
        let eff_scale = 0.25f64;
        vk.train_adamw_step(cfg.lr, b1, b2, 1, cfg.eps, cfg.weight_decay, eff_scale).unwrap();
        assert_eq!(vk.train_grad_norm_sq().unwrap(), 0.0, "AdamW must zero GPU grads");

        let mut cpu_a0 = loras[0].a.clone();
        let mut ma = vec![0.0f64; cpu_a0.len()];
        let mut va = vec![0.0f64; cpu_a0.len()];
        update_slice(&mut cpu_a0, &cpu_lgrads[0].a, &mut ma, &mut va, eff_scale, &cfg, b1, b2, bc1, bc2);
        let mut cpu_down = fusion.fc_down.clone();
        let mut md = vec![0.0f64; cpu_down.len()];
        let mut vd = vec![0.0f64; cpu_down.len()];
        update_slice(&mut cpu_down, &cpu_fg.fc_down, &mut md, &mut vd, eff_scale, &cfg, b1, b2, bc1, bc2);

        let mut slices: Vec<&mut [f32]> = vec![loras[0].a.as_mut_slice(), fusion.fc_down.as_mut_slice()];
        vk.train_sync_to_host(&mut slices).unwrap();
        let err_a = cpu_a0.iter().zip(&loras[0].a).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max);
        let err_d = cpu_down.iter().zip(&fusion.fc_down).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max);
        assert!(err_a < 1e-4, "adamw lora.a err={err_a:.3e}");
        assert!(err_d < 1e-4, "adamw fc_down err={err_d:.3e}");
        vk.train_clear();
        vk.clear_weight_cache();
    }

    #[test]
    fn vk_r32_and_f32_mm_skinny_match_cpu() {
        let Some(vk) = try_open_vk() else { return };
        use rand_chacha::rand_core::SeedableRng;
        use crate::glimmer::body::GlimmerLoraMat;

        // 1) Verify BM=32 tile (default) or coopmat_bf16 (INCUBATOR_LIFT_F16_COOPMAT=1) routing
        //    and numeric parity for 17<=t<=32 (incl. split_k > 1 and ragged dims).
        let cm_on = vk.pipe_mm_t_cm_m32 != vk::Pipeline::null();
        let tol = if cm_on { 5e-2 } else { 1e-4 };
        for (t, out_dim, in_dim) in [
            (17usize, 9usize, 64usize),
            (29, 64, 128),
            (32, 128, 64),
            (32, 1024, 128),
            (32, 37, 66),
            (25, 41, 67),
        ] {
            let (pt, _, _) = vk.select_mm_t_pipe_for(t, out_dim, in_dim, 0).unwrap();
            let (pd, _, _) = vk.select_mm_dx_pipe_for(t, in_dim, 0).unwrap();
            assert_eq!(pt, if cm_on { vk.pipe_mm_t_cm_m32 } else { vk.pipe_mm_t_tile_m32 });
            assert_eq!(pd, if cm_on { vk.pipe_mm_dx_cm_m32 } else { vk.pipe_mm_dx_tile_m32 });
            if (t, out_dim, in_dim) == (32, 1024, 128) {
                assert!(vk.choose_dx_split_k(t, out_dim, in_dim, 0) > 1, "expected split_k > 1");
            }
            let w = test_bf16_mat(out_dim, in_dim, (t * 31 + out_dim * 7 + in_dim) as u64);
            let x: Vec<f64> = (0..t * in_dim).map(|i| ((i * 11 + 3) % 29) as f64 * 0.02 - 0.28).collect();
            let dy: Vec<f64> = (0..t * out_dim).map(|i| ((i * 17 + 5) % 23) as f64 * 0.02 - 0.22).collect();
            let cpu_y = w.matmul_t(&x, t);
            let vk_y = vk.matmul_t(&x, &w.data, t, out_dim, in_dim).unwrap();
            let err_y = cpu_y.iter().zip(&vk_y).map(|(a, b)| (a - b).abs()).fold(0.0f64, f64::max);
            assert!(err_y < tol, "mm_t t={t} out={out_dim} in={in_dim} err={err_y:.3e}");

            let mut cpu_dx = vec![0.15f64; t * in_dim];
            let mut vk_dx = cpu_dx.clone();
            w.matmul_add_dx(&dy, t, &mut cpu_dx);
            vk.matmul_add_dx(&dy, &w.data, t, out_dim, in_dim, &mut vk_dx).unwrap();
            let err_dx = cpu_dx.iter().zip(&vk_dx).map(|(a, b)| (a - b).abs()).fold(0.0f64, f64::max);
            assert!(err_dx < tol, "mm_dx t={t} out={out_dim} in={in_dim} err={err_dx:.3e}");
            vk.clear_weight_cache();
        }
        // Confirm t=32, in_dim=6656 uses gy=1 (no double W read!) via BM=32.
        let (_, _, gy_dx32) = vk.select_mm_dx_pipe_for(32, 6656, 0).unwrap();
        assert_eq!(gy_dx32, 1, "t=32 dx must use BM=32 (gy=1) to read W once");

        // 2) Direct f32_mm_skinny parity across trans_a, trans_b, acc_out, alpha, odd k/m.
        let prefer_host = [
            vk::MemoryPropertyFlags::HOST_VISIBLE
                | vk::MemoryPropertyFlags::HOST_COHERENT
                | vk::MemoryPropertyFlags::HOST_CACHED,
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
        ];
        for (m, n, k, flags, alpha) in [
            (4usize, 1024usize, 513usize, F32_MM_TRANS_B, 1.0f32),
            (29, 64, 1024, F32_MM_TRANS_B, 0.5),
            (32, 64, 513, 0, 1.25),
            (32, 64, 1024, F32_MM_TRANS_A | F32_MM_TRANS_B | F32_MM_ACC_OUT, 0.75),
            (4, 1024, 640, F32_MM_TRANS_A | F32_MM_ACC_OUT, 0.5),
        ] {
            let params = F32MmParams {
                m: m as u32, n: n as u32, k: k as u32, flags, a_off: 0, b_off: 0, c_off: 0, alpha,
            };
            assert!(use_f32_mm_skinny(&params));
            let trans_a = (flags & F32_MM_TRANS_A) != 0;
            let trans_b = (flags & F32_MM_TRANS_B) != 0;
            let acc_out = (flags & F32_MM_ACC_OUT) != 0;
            let a: Vec<f32> = (0..m * k).map(|i| ((i * 13 + 1) % 31) as f32 * 0.01 - 0.15).collect();
            let b: Vec<f32> = (0..k * n).map(|i| ((i * 7 + 5) % 29) as f32 * 0.01 - 0.14).collect();
            let mut cpu_c: Vec<f32> = (0..m * n).map(|i| ((i * 3 + 2) % 17) as f32 * 0.05 - 0.4).collect();
            let vk_init_c = cpu_c.clone();
            for row in 0..m {
                for col in 0..n {
                    let mut sum = 0.0f64;
                    for kk in 0..k {
                        let av = if trans_a { a[kk * m + row] } else { a[row * k + kk] };
                        let bv = if trans_b { b[col * k + kk] } else { b[kk * n + col] };
                        sum += (av as f64) * (bv as f64);
                    }
                    let idx = row * n + col;
                    let val = (sum * alpha as f64) as f32;
                    cpu_c[idx] = if acc_out { cpu_c[idx] + val } else { val };
                }
            }
            let buf_a = alloc_mapped_buf_on(&vk.gpu, a.len() * 4, &prefer_host).unwrap();
            let buf_b = alloc_mapped_buf_on(&vk.gpu, b.len() * 4, &prefer_host).unwrap();
            let buf_c = alloc_mapped_buf_on(&vk.gpu, vk_init_c.len() * 4, &prefer_host).unwrap();
            unsafe {
                std::ptr::copy_nonoverlapping(a.as_ptr(), buf_a.ptr as *mut f32, a.len());
                std::ptr::copy_nonoverlapping(b.as_ptr(), buf_b.ptr as *mut f32, b.len());
                std::ptr::copy_nonoverlapping(vk_init_c.as_ptr(), buf_c.ptr as *mut f32, vk_init_c.len());
            }
            std::sync::atomic::fence(std::sync::atomic::Ordering::Release);
            let dev = &vk.gpu.device;
            unsafe {
                dev.reset_command_buffer(vk.cmd_buf, vk::CommandBufferResetFlags::empty()).unwrap();
                dev.begin_command_buffer(
                    vk.cmd_buf,
                    &vk::CommandBufferBeginInfo::default()
                        .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
                ).unwrap();
                vk.record_f32_mm(0, buf_a.buf, buf_b.buf, buf_c.buf, params);
                let end_b = [vk::MemoryBarrier::default()
                    .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                    .dst_access_mask(vk::AccessFlags::HOST_READ)];
                dev.cmd_pipeline_barrier(
                    vk.cmd_buf, vk::PipelineStageFlags::COMPUTE_SHADER, vk::PipelineStageFlags::HOST,
                    vk::DependencyFlags::empty(), &end_b, &[], &[],
                );
            }
            vk.submit_and_wait_cmd().unwrap();
            let vk_c = unsafe { std::slice::from_raw_parts(buf_c.ptr as *const f32, m * n) };
            let max_err = cpu_c.iter().zip(vk_c).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max);
            buf_a.destroy(dev);
            buf_b.destroy(dev);
            buf_c.destroy(dev);
            assert!(max_err < 1e-4, "f32_mm_skinny m={m} n={n} k={k} flags={flags} err={max_err:.3e}");
        }

        // 3) End-to-end LoRA fwd/bwd at K=512 hitting both mm_t_r32, mm_dx_r32, and f32_mm_skinny.
        let in_dim = 512usize;
        let out_dim = 640usize;
        let t = 32usize;
        let mat = test_bf16_mat(out_dim, in_dim, 777);
        let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(123);
        let mut lora = GlimmerLoraMat::new(in_dim, out_dim, 64, 64.0, &mut rng);
        for (i, v) in lora.b.iter_mut().enumerate() {
            *v = ((i % 13) as f32 - 6.0) * 0.01;
        }
        vk.register_train_param(&lora.a).unwrap();
        vk.register_train_param(&lora.b).unwrap();
        let x: Vec<f64> = (0..t * in_dim).map(|i| ((i * 5 + 1) % 23) as f64 * 0.02 - 0.22).collect();
        let dy: Vec<f64> = (0..t * out_dim).map(|i| ((i * 7 + 3) % 19) as f64 * 0.02 - 0.18).collect();
        let jobs_t = [(&*mat.data, out_dim)];
        let ls = [Some(VkLoraSite { a: &lora.a, b: &lora.b, rank: lora.rank, scale: lora.scale as f32 })];
        let vk_y = &vk.proj_and_lora_fwd_multi(&x, &jobs_t, &ls, t, in_dim).unwrap()[0];
        let mut cpu_y = mat.matmul_t(&x, t);
        lora.add_forward(&x, t, &mut cpu_y);
        let err_y = cpu_y.iter().zip(vk_y).map(|(a, b)| (a - b).abs()).fold(0.0f64, f64::max);
        assert!(err_y < 1e-4, "aligned lora fwd err={err_y:.3e}");

        let jobs_b = [(dy.as_slice(), &*mat.data, out_dim)];
        let mut vk_dx = vec![0.0f64; t * in_dim];
        vk.proj_and_lora_bwd_multi(&x, &jobs_b, &ls, t, in_dim, &mut vk_dx, false).unwrap();
        let mut cpu_dx = vec![0.0f64; t * in_dim];
        let mut lg = lora.zero_grad();
        mat.matmul_add_dx(&dy, t, &mut cpu_dx);
        lora.backward(&x, &dy, t, &mut cpu_dx, &mut lg);
        let err_dx = cpu_dx.iter().zip(&vk_dx).map(|(a, b)| (a - b).abs()).fold(0.0f64, f64::max);
        assert!(err_dx < 1e-4, "aligned lora bwd err_dx={err_dx:.3e}");

        vk.train_clear();
        vk.clear_weight_cache();
    }

    #[test]
    fn vk_head_ce_kl_chunk_matches_cpu() {
        let Some(vk) = try_open_vk() else { return };
        let c_len = 37usize;
        let vocab = 521usize;
        let in_dim = 64usize;
        let w = test_bf16_mat(vocab, in_dim, 919);
        let cand: Vec<f64> = (0..c_len * in_dim)
            .map(|i| ((i * 17 + 5) % 41) as f64 * 0.03 - 0.6)
            .collect();
        let ref_f64: Vec<f64> = (0..c_len * in_dim)
            .map(|i| ((i * 13 + 9) % 37) as f64 * 0.03 - 0.55)
            .collect();
        let ref_f32: Vec<f32> = ref_f64.iter().map(|&x| x as f32).collect();
        let targets: Vec<u32> = (0..c_len).map(|i| ((i * 73 + 11) % vocab) as u32).collect();
        let om = 0.75f64;
        let cap = 30.0f64;
        let kl_beta = 0.1f64;
        let eff_scale = 0.5 / (c_len as f64);

        let softcap = |raw: f64| -> f64 {
            let x = raw * om;
            if cap > 0.0 { cap * (x / cap).tanh() } else { x }
        };
        let cpu_cand_l: Vec<f64> = w.matmul_t(&cand, c_len).into_iter().map(softcap).collect();
        let cpu_ref_l: Vec<f64> = w.matmul_t(&ref_f64, c_len).into_iter().map(softcap).collect();

        let mut cpu_ce = 0.0f64;
        let mut cpu_kl = 0.0f64;
        let mut cpu_dlogits = vec![0.0f64; c_len * vocab];
        let mut p_c = vec![0.0f64; vocab];
        let mut p_r = vec![0.0f64; vocab];
        for i in 0..c_len {
            let tc = targets[i] as usize;
            let rc = &cpu_cand_l[i * vocab..(i + 1) * vocab];
            let rr = &cpu_ref_l[i * vocab..(i + 1) * vocab];
            let mc = rc.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let mr = rr.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let zc: f64 = rc.iter().enumerate().map(|(j, &v)| { let e = (v - mc).exp(); p_c[j] = e; e }).sum();
            let zr: f64 = rr.iter().enumerate().map(|(j, &v)| { let e = (v - mr).exp(); p_r[j] = e; e }).sum();
            let lse_c = mc + zc.ln();
            let lse_r = mr + zr.ln();
            cpu_ce += (lse_c - rc[tc]).max(0.0);
            let mut kl_i = 0.0f64;
            for j in 0..vocab {
                let pc = p_c[j] / zc;
                let pr = p_r[j] / zr;
                if pr > 0.0 {
                    kl_i += pr * ((rr[j] - rc[j]) + (lse_c - lse_r));
                }
                let oh = if j == tc { 1.0 } else { 0.0 };
                let mut g = ((1.0 + kl_beta) * pc - oh - kl_beta * pr) * eff_scale;
                let s = rc[j] / cap;
                g *= 1.0 - s * s;
                cpu_dlogits[i * vocab + j] = g * om;
            }
            cpu_kl += kl_i.max(0.0);
        }
        let mut cpu_dh = vec![0.0f64; c_len * in_dim];
        w.matmul_add_dx(&cpu_dlogits, c_len, &mut cpu_dh);

        // 1. Eval-only (no grad, with ref)
        let (vk_ce0, vk_kl0) = vk
            .head_ce_kl_chunk(&cand, Some(VkHeadRef::F32(&ref_f32)), &targets, &w.data, vocab, in_dim, om, cap, kl_beta, eff_scale, None)
            .unwrap();
        assert!((vk_ce0 - cpu_ce).abs() < 1e-3, "eval ce mismatch: vk={vk_ce0} cpu={cpu_ce}");
        assert!((vk_kl0 - cpu_kl).abs() < 1e-3, "eval kl mismatch: vk={vk_kl0} cpu={cpu_kl}");

        // 2. Train (with grad & ref)
        let mut vk_dh = vec![0.0f64; c_len * in_dim];
        let (vk_ce1, vk_kl1) = vk
            .head_ce_kl_chunk(&cand, Some(VkHeadRef::F32(&ref_f32)), &targets, &w.data, vocab, in_dim, om, cap, kl_beta, eff_scale, Some(&mut vk_dh))
            .unwrap();
        assert!((vk_ce1 - cpu_ce).abs() < 1e-3, "train ce mismatch: vk={vk_ce1} cpu={cpu_ce}");
        assert!((vk_kl1 - cpu_kl).abs() < 1e-3, "train kl mismatch: vk={vk_kl1} cpu={cpu_kl}");
        let max_dh_err = cpu_dh.iter().zip(&vk_dh).map(|(a, b)| (a - b).abs()).fold(0.0f64, f64::max);
        assert!(max_dh_err < 1e-4, "head_ce_kl d_sup_h err={max_dh_err:.3e}");

        // 3. No-ref train (kl_beta=0, ref=None)
        let mut vk_dh_nr = vec![0.0f64; c_len * in_dim];
        let (vk_ce2, vk_kl2) = vk
            .head_ce_kl_chunk(&cand, None, &targets, &w.data, vocab, in_dim, om, cap, 0.0, eff_scale, Some(&mut vk_dh_nr))
            .unwrap();
        assert!((vk_ce2 - cpu_ce).abs() < 1e-3, "no-ref ce mismatch: vk={vk_ce2} cpu={cpu_ce}");
        assert_eq!(vk_kl2, 0.0);

        vk.clear_weight_cache();
    }

    #[test]
    fn vk_loop_ctrl_fwd_bwd_mm_matches_cpu() {
        let Some(vk) = try_open_vk() else { return };
        let (t, h, r) = (37usize, 96usize, 16usize);
        let two_h = 2 * h;
        let cat: Vec<f64> = (0..t * two_h).map(|i| (((i * 19 + 3) % 101) as f64 - 50.0) * 0.015).collect();
        let down: Vec<f32> = (0..r * two_h).map(|i| (((i * 23 + 5) % 89) as f32 - 44.0) * 0.012).collect();
        let gain: Vec<f32> = (0..h * r).map(|i| (((i * 29 + 7) % 83) as f32 - 41.0) * 0.02).collect();
        let forget: Vec<f32> = (0..h * r).map(|i| (((i * 31 + 11) % 79) as f32 - 39.0) * 0.02).collect();
        let d_gl: Vec<f64> = (0..t * h).map(|i| (((i * 37 + 13) % 97) as f64 - 48.0) * 0.01).collect();
        let d_fl: Vec<f64> = (0..t * h).map(|i| (((i * 41 + 17) % 93) as f64 - 46.0) * 0.01).collect();

        // CPU reference forward
        let mut cpu_z = vec![0.0f64; t * r];
        for ti in 0..t {
            for ri in 0..r {
                let mut s = 0.0;
                for k in 0..two_h {
                    s += cat[ti * two_h + k] * down[ri * two_h + k] as f64;
                }
                cpu_z[ti * r + ri] = s;
            }
        }
        let mut cpu_gl = vec![0.0f64; t * h];
        let mut cpu_fl = vec![0.0f64; t * h];
        for ti in 0..t {
            for hi in 0..h {
                let (mut sg, mut sf) = (0.0, 0.0);
                for ri in 0..r {
                    sg += cpu_z[ti * r + ri] * gain[hi * r + ri] as f64;
                    sf += cpu_z[ti * r + ri] * forget[hi * r + ri] as f64;
                }
                cpu_gl[ti * h + hi] = sg;
                cpu_fl[ti * h + hi] = sf;
            }
        }
        let (vk_z, vk_gl, vk_fl) = vk.loop_ctrl_fwd_mm(&cat, &down, &gain, &forget, t, h, r).unwrap();
        let ez = cpu_z.iter().zip(&vk_z).map(|(a, b)| (a - b).abs()).fold(0.0f64, f64::max);
        let egl = cpu_gl.iter().zip(&vk_gl).map(|(a, b)| (a - b).abs()).fold(0.0f64, f64::max);
        let efl = cpu_fl.iter().zip(&vk_fl).map(|(a, b)| (a - b).abs()).fold(0.0f64, f64::max);
        assert!(ez < 1e-4 && egl < 1e-4 && efl < 1e-4, "ctrl_fwd err: z={ez:.3e} gl={egl:.3e} fl={efl:.3e}");

        // CPU reference backward
        let mut cpu_gg = vec![0.0f64; h * r];
        let mut cpu_gf = vec![0.0f64; h * r];
        let mut cpu_dz = vec![0.0f64; t * r];
        for ti in 0..t {
            for hi in 0..h {
                let dg = d_gl[ti * h + hi];
                let df = d_fl[ti * h + hi];
                for ri in 0..r {
                    cpu_gg[hi * r + ri] += dg * cpu_z[ti * r + ri];
                    cpu_gf[hi * r + ri] += df * cpu_z[ti * r + ri];
                    cpu_dz[ti * r + ri] += dg * gain[hi * r + ri] as f64 + df * forget[hi * r + ri] as f64;
                }
            }
        }
        let mut cpu_gd = vec![0.0f64; r * two_h];
        let mut cpu_dcat = vec![0.0f64; t * two_h];
        for ti in 0..t {
            for ri in 0..r {
                let dzv = cpu_dz[ti * r + ri];
                for k in 0..two_h {
                    cpu_gd[ri * two_h + k] += dzv * cat[ti * two_h + k];
                    cpu_dcat[ti * two_h + k] += dzv * down[ri * two_h + k] as f64;
                }
            }
        }
        let mut vk_gd = vec![0.0f64; r * two_h];
        let mut vk_gg = vec![0.0f64; h * r];
        let mut vk_gf = vec![0.0f64; h * r];
        let vk_dcat = vk
            .loop_ctrl_bwd_mm(&d_gl, &d_fl, &cpu_z, &cat, &down, &gain, &forget, t, h, r, &mut vk_gd, &mut vk_gg, &mut vk_gf)
            .unwrap();
        let egg = cpu_gg.iter().zip(&vk_gg).map(|(a, b)| (a - b).abs()).fold(0.0f64, f64::max);
        let egf = cpu_gf.iter().zip(&vk_gf).map(|(a, b)| (a - b).abs()).fold(0.0f64, f64::max);
        let egd = cpu_gd.iter().zip(&vk_gd).map(|(a, b)| (a - b).abs()).fold(0.0f64, f64::max);
        let edc = cpu_dcat.iter().zip(&vk_dcat).map(|(a, b)| (a - b).abs()).fold(0.0f64, f64::max);
        assert!(egg < 1e-4 && egf < 1e-4 && egd < 1e-4 && edc < 1e-4, "ctrl_bwd err: gg={egg:.3e} gf={egf:.3e} gd={egd:.3e} dcat={edc:.3e}");
    }
}
