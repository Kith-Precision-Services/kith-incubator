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

const MAX_HEAD_TOPK: usize = 32;
const HEAD_TOPK_SENTINEL: u32 = u32::MAX;
const STAGING_CHUNK_BYTES: usize = 64 * 1024 * 1024;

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
    scratch_partials: Option<OwnedVkBuf>,
    staging: Option<OwnedVkBuf>,
    head: HeadScratch,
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
    pipe_mm_t_tile_m32: vk::Pipeline,
    pipe_mm_t_tile: vk::Pipeline,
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
    desc_set_head_stats: vk::DescriptorSet,
    desc_set_head_grad: vk::DescriptorSet,
    desc_set_head_topk: vk::DescriptorSet,
    desc_sets_multi: [vk::DescriptorSet; 4],
    desc_sets_reduce_multi: [vk::DescriptorSet; 4],
    cmd_pool: vk::CommandPool,
    cmd_buf: vk::CommandBuffer,
    fence: vk::Fence,
    state: RefCell<VkState>,
}

const PAR_CVT_MIN_ELEMS: usize = 262_144;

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
                .usage(vk::BufferUsageFlags::STORAGE_BUFFER)
                .sharing_mode(vk::SharingMode::EXCLUSIVE),
            None,
        )
    }
    .map_err(|e| anyhow::anyhow!("create_buffer({alloc_bytes}): {e:?}"))?;
    let req = unsafe { d.get_buffer_memory_requirements(buf) };
    let Some(ti) = pick_mem_type(gpu, req.memory_type_bits, prefer_order) else {
        unsafe { d.destroy_buffer(buf, None) };
        bail!("no suitable host-visible Vulkan memory type for {alloc_bytes} bytes");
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
        Err(e) => {
            unsafe { d.destroy_buffer(buf, None) };
            bail!("allocate_memory({}): {e:?}", req.size);
        }
    };
    if let Err(e) = unsafe { d.bind_buffer_memory(buf, mem, 0) } {
        unsafe {
            d.destroy_buffer(buf, None);
            d.free_memory(mem, None);
        }
        bail!("bind_buffer_memory: {e:?}");
    }
    let ptr = match unsafe { d.map_memory(mem, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty()) } {
        Ok(p) => p as *mut u8,
        Err(e) => {
            unsafe {
                d.destroy_buffer(buf, None);
                d.free_memory(mem, None);
            }
            bail!("map_memory: {e:?}");
        }
    };
    Ok(OwnedVkBuf {
        buf,
        mem,
        ptr,
        bytes: alloc_bytes,
        elem_offset: 0,
        is_host_import: false,
        last_used: 0,
    })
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
        let mut pipe_mm_t_tile_m32 = vk::Pipeline::null();
        let mut pipe_mm_t_tile = vk::Pipeline::null();
        let mut pipe_mm_dx_tile_m32 = vk::Pipeline::null();
        let mut pipe_mm_dx_tile = vk::Pipeline::null();
        let mut pipe_head_softcap = vk::Pipeline::null();
        let mut pipe_head_stats = vk::Pipeline::null();
        let mut pipe_head_grad = vk::Pipeline::null();
        let mut pipe_head_topk = vk::Pipeline::null();
        let mut desc_pool = vk::DescriptorPool::null();
        let mut cmd_pool = vk::CommandPool::null();
        let mut fence = vk::Fence::null();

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
            pipe_head_softcap = create_compute_pipeline(d, pipe_layout_head_softcap, mod_head_softcap, None, "head_softcap")?;
            pipe_head_stats = create_compute_pipeline(d, pipe_layout_head_stats, mod_head_stats, None, "head_stats")?;
            pipe_head_grad = create_compute_pipeline(d, pipe_layout_head_grad, mod_head_grad, None, "head_grad")?;
            pipe_head_topk = create_compute_pipeline(d, pipe_layout_head_topk, mod_head_topk, None, "head_topk")?;

            let sizes = [vk::DescriptorPoolSize {
                ty: vk::DescriptorType::STORAGE_BUFFER,
                descriptor_count: 3 + 2 + 2 + 5 + 7 + 4 + (4 * 3) + (4 * 2),
            }];
            desc_pool = unsafe {
                d.create_descriptor_pool(
                    &vk::DescriptorPoolCreateInfo::default()
                        .max_sets(14)
                        .pool_sizes(&sizes),
                    None,
                )
            }
            .map_err(|e| anyhow::anyhow!("create_descriptor_pool: {e:?}"))?;
            let all_layouts = [
                set_layout,
                set_layout_reduce,
                set_layout_head_softcap,
                set_layout_head_stats,
                set_layout_head_grad,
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
                pipe_mm_dx_reduce, pipe_mm_t_tile_m32, pipe_mm_t_tile,
                pipe_mm_dx_tile_m32, pipe_mm_dx_tile,
                pipe_head_softcap, pipe_head_stats, pipe_head_grad, pipe_head_topk,
            ] {
                if p != vk::Pipeline::null() { d.destroy_pipeline(p, None); }
            }
            for m in [
                mod_mm_t_skinny, mod_mm_dx_skinny, mod_mm_dx_reduce,
                mod_mm_t_tile, mod_mm_dx_tile,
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
        let desc_set_head_stats = sets[3];
        let desc_set_head_grad = sets[4];
        let desc_set_head_topk = sets[5];
        let desc_sets_multi = [sets[6], sets[7], sets[8], sets[9]];
        let desc_sets_reduce_multi = [sets[10], sets[11], sets[12], sets[13]];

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
            "GlimmerVulkan: device=\"{}\" type={:?} dl_hv={dl_hv_gib:.2}GiB pure_dl={pure_dl_gib:.2}GiB cache_cap={:.2}GiB host_import={host_import_enabled}",
            gpu.name,
            gpu.props.device_type,
            cache_cap as f64 / (1024.0 * 1024.0 * 1024.0),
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
            pipe_mm_t_tile_m32,
            pipe_mm_t_tile,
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
            desc_set_head_stats,
            desc_set_head_grad,
            desc_set_head_topk,
            desc_sets_multi,
            desc_sets_reduce_multi,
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
                scratch_partials: None,
                staging: None,
                head: HeadScratch::default(),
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
                vk::BufferUsageFlags::TRANSFER_SRC,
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

    fn choose_dx_split_k(&self, t: usize, out_dim: usize, in_dim: usize) -> u32 {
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
            // Tiled dx (BM=32/64, BN=64): split K on narrow in_dim shapes (e.g. 6656 -> 104 WGs)
            // so all compute units stay saturated without starving memory channels.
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

    fn select_mm_t_pipe(&self, t: usize, out_dim: usize) -> Result<(vk::Pipeline, u32, u32)> {
        let max_wg = self.gpu.limits().max_compute_work_group_count;
        if t <= 8 {
            let (gx, gy) = split_1d_grid((out_dim as u32).div_ceil(4), max_wg[0], max_wg[1])?;
            Ok((self.pipe_mm_t_skinny_t8, gx, gy))
        } else if t <= 16 {
            let (gx, gy) = split_1d_grid((out_dim as u32).div_ceil(4), max_wg[0], max_wg[1])?;
            Ok((self.pipe_mm_t_skinny_t16, gx, gy))
        } else if t <= 32 {
            Ok((self.pipe_mm_t_tile_m32, (out_dim as u32).div_ceil(64), 1))
        } else {
            Ok((
                self.pipe_mm_t_tile,
                (out_dim as u32).div_ceil(64),
                (t as u32).div_ceil(64),
            ))
        }
    }

    fn select_mm_dx_pipe(&self, t: usize, in_dim: usize) -> Result<(vk::Pipeline, u32, u32)> {
        let max_wg = self.gpu.limits().max_compute_work_group_count;
        if t <= 8 {
            let (gx, gy) = split_1d_grid((in_dim as u32).div_ceil(64), max_wg[0], max_wg[1])?;
            Ok((self.pipe_mm_dx_skinny_t8, gx, gy))
        } else if t <= 16 {
            let (gx, gy) = split_1d_grid((in_dim as u32).div_ceil(64), max_wg[0], max_wg[1])?;
            Ok((self.pipe_mm_dx_skinny_t16, gx, gy))
        } else if t <= 32 {
            Ok((self.pipe_mm_dx_tile_m32, (in_dim as u32).div_ceil(64), 1))
        } else {
            Ok((
                self.pipe_mm_dx_tile,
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
            let barrier = [vk::MemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                .dst_access_mask(vk::AccessFlags::HOST_READ)];
            d.cmd_pipeline_barrier(
                self.cmd_buf,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::PipelineStageFlags::HOST,
                vk::DependencyFlags::empty(),
                &barrier,
                &[],
                &[],
            );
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

        let (pipe, gx, gy) = self.select_mm_t_pipe(t, out_dim)?;
        let params = MatmulParams {
            t: t as u32,
            out_dim: out_dim as u32,
            in_dim: in_dim as u32,
            w_elem_offset,
            split_k: 1,
        };
        let res = self.dispatch_and_wait(&mut st, pipe, bx, bw, by, &params, gx, gy, 1, None);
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
            let (pipe, gx, gy) = self.select_mm_t_pipe(t, out_dim)?;
            resolved.push((bw, w_off, out_dim, by, pipe, gx, gy));
        }

        let t_cvt = Instant::now();
        copy_f64_to_f32(x, st.scratch_in.as_ref().unwrap().ptr as *mut f32);
        st.counters.cvt_ms += t_cvt.elapsed().as_secs_f64() * 1e3;
        std::sync::atomic::fence(std::sync::atomic::Ordering::Release);

        let d = &self.gpu.device;
        for (ji, &(bw, _, _, by, _, _, _)) in resolved.iter().enumerate() {
            update_storage_desc_set(d, self.desc_sets_multi[ji], &[bx, bw, by]);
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
                let barrier = [vk::MemoryBarrier::default()
                    .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                    .dst_access_mask(vk::AccessFlags::HOST_READ)];
                d.cmd_pipeline_barrier(
                    self.cmd_buf,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::PipelineStageFlags::HOST,
                    vk::DependencyFlags::empty(),
                    &barrier,
                    &[],
                    &[],
                );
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

        let split_k = self.choose_dx_split_k(t, out_dim, in_dim);
        let (pipe, gx, gy) = self.select_mm_dx_pipe(t, in_dim)?;
        let params = MatmulParams {
            t: t as u32,
            out_dim: out_dim as u32,
            in_dim: in_dim as u32,
            w_elem_offset,
            split_k,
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
            (p_buf, Some((bdx, (t * in_dim) as u32)))
        } else {
            (bdx, None)
        };
        let res = self.dispatch_and_wait(&mut st, pipe, bdy, bw, out_buf, &params, gx, gy, split_k, reduce_dx);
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
            let split_k = self.choose_dx_split_k(t, out_dim, in_dim);
            if split_k > 1 {
                max_p_bytes = max_p_bytes.max((split_k as usize) * bytes_dx);
            }
            let (pipe, gx, gy) = self.select_mm_dx_pipe(t, in_dim)?;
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
        let dx_ptr = st.scratch_out.as_ref().unwrap().ptr;
        if add_to_existing {
            copy_f64_to_f32(dx, dx_ptr as *mut f32);
        } else {
            unsafe { std::ptr::write_bytes(dx_ptr, 0, bytes_dx) };
        }
        st.counters.cvt_ms += t_cvt.elapsed().as_secs_f64() * 1e3;
        std::sync::atomic::fence(std::sync::atomic::Ordering::Release);

        let d = &self.gpu.device;
        for (ji, &(bdy, bw, _, _, _, _, _, split_k)) in resolved.iter().enumerate() {
            let out_b = if split_k > 1 { p_buf } else { bdx };
            update_storage_desc_set(d, self.desc_sets_multi[ji], &[bdy, bw, out_b]);
            if split_k > 1 {
                update_storage_desc_set(d, self.desc_sets_reduce_multi[ji], &[p_buf, bdx]);
            }
        }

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
        let logits_buf = ensure_head_buf(&self.gpu, &mut st.head.logits, bytes_logits, &prefer_dev)?.buf;
        let argmax_buf = ensure_head_buf(&self.gpu, &mut st.head.argmax, t * 4, &prefer_host)?.buf;

        let t_cvt = Instant::now();
        copy_f64_to_f32(x, st.scratch_in.as_ref().unwrap().ptr as *mut f32);
        st.counters.cvt_ms += t_cvt.elapsed().as_secs_f64() * 1e3;
        std::sync::atomic::fence(std::sync::atomic::Ordering::Release);

        let (pipe_mm, gx_mm, gy_mm) = self.select_mm_t_pipe(t, vocab)?;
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

        self.update_main_desc(&mut st, bx, bw, logits_buf);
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
        let dlogits_buf = ensure_head_buf(&self.gpu, &mut st.head.dlogits, bytes_dlogits, &prefer_dev)?.buf;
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

        // Pass 1: sparse-verifier TV, CE, mean_g, max_v, log_z, inv_sum per active row.
        let d = &self.gpu.device;
        update_storage_desc_set(
            d,
            self.desc_set_head_stats,
            &[logits_buf, meta_buf, sp_ids_buf, sp_probs_buf, stats_buf],
        );
        let stats_params = HeadStatsParams {
            sum_n_act: sum_n_act as u32,
            vocab: vocab as u32,
            ce_mode: ce_mode_u32,
        };
        let stats_res = (|| -> Result<()> {
            unsafe {
                let pb = std::slice::from_raw_parts(
                    &stats_params as *const HeadStatsParams as *const u8,
                    std::mem::size_of::<HeadStatsParams>(),
                );
                d.reset_command_buffer(self.cmd_buf, vk::CommandBufferResetFlags::empty())
                    .map_err(|e| anyhow::anyhow!("reset_command_buffer: {e:?}"))?;
                d.begin_command_buffer(
                    self.cmd_buf,
                    &vk::CommandBufferBeginInfo::default()
                        .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
                )
                .map_err(|e| anyhow::anyhow!("begin_command_buffer: {e:?}"))?;
                d.cmd_bind_pipeline(self.cmd_buf, vk::PipelineBindPoint::COMPUTE, self.pipe_head_stats);
                d.cmd_bind_descriptor_sets(
                    self.cmd_buf,
                    vk::PipelineBindPoint::COMPUTE,
                    self.pipe_layout_head_stats,
                    0,
                    &[self.desc_set_head_stats],
                    &[],
                );
                d.cmd_push_constants(
                    self.cmd_buf,
                    self.pipe_layout_head_stats,
                    vk::ShaderStageFlags::COMPUTE,
                    0,
                    pb,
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
            std::ptr::write_bytes(st.scratch_out.as_ref().unwrap().ptr, 0, bytes_dh);
        }
        std::sync::atomic::fence(std::sync::atomic::Ordering::Release);

        // Pass 2: fused loss grad + softcap backward -> lm_head.matmul_add_dx -> read back d_act_h.
        let split_k = self.choose_dx_split_k(sum_n_act, vocab, in_dim);
        let (pipe_dx, gx_dx, gy_dx) = match self.select_mm_dx_pipe(sum_n_act, in_dim) {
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
            (p_buf, Some((bdh, (sum_n_act * in_dim) as u32)))
        } else {
            (bdh, None)
        };

        update_storage_desc_set(
            d,
            self.desc_set_head_grad,
            &[logits_buf, meta_buf, sp_ids_buf, sp_probs_buf, stats_buf, weights_buf, dlogits_buf],
        );
        self.update_main_desc(&mut st, dlogits_buf, bw, dx_out_buf);
        if let Some((final_dx, _)) = reduce_dx {
            self.update_reduce_desc(&mut st, dx_out_buf, final_dx);
        }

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
                d.cmd_bind_pipeline(self.cmd_buf, vk::PipelineBindPoint::COMPUTE, self.pipe_head_grad);
                d.cmd_bind_descriptor_sets(
                    self.cmd_buf,
                    vk::PipelineBindPoint::COMPUTE,
                    self.pipe_layout_head_grad,
                    0,
                    &[self.desc_set_head_grad],
                    &[],
                );
                d.cmd_push_constants(
                    self.cmd_buf,
                    self.pipe_layout_head_grad,
                    vk::ShaderStageFlags::COMPUTE,
                    0,
                    gb,
                );
                d.cmd_dispatch(self.cmd_buf, sum_n_act as u32, 1, 1);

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
        let st = self.state.borrow();
        if head.gen != st.head.gen || st.head.logits.is_none() {
            bail!("stale or missing GPU-resident head logits handle");
        }
        let base_ptr = st.head.logits.as_ref().unwrap().ptr as *const f32;
        let mut row_buf = vec![0.0f32; vocab];
        let mut out = Vec::with_capacity(abs_rows.len());
        let mut top: Vec<(u32, f32)> = Vec::with_capacity(k + 1);
        for &r in abs_rows {
            unsafe {
                std::ptr::copy_nonoverlapping(base_ptr.add(r * vocab), row_buf.as_mut_ptr(), vocab);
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
            for s in st.scratch_multi_in.iter_mut().chain(st.scratch_multi_out.iter_mut()) {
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
            st.owned_weight_bytes = 0;
            st.imported_count = 0;
            st.last_bound = None;
            st.last_bound_reduce = None;
        }
        unsafe {
            d.destroy_fence(self.fence, None);
            d.destroy_command_pool(self.cmd_pool, None);
            d.destroy_descriptor_pool(self.desc_pool, None);
            for p in [
                self.pipe_mm_t_skinny_t8,
                self.pipe_mm_t_skinny_t16,
                self.pipe_mm_dx_skinny_t8,
                self.pipe_mm_dx_skinny_t16,
                self.pipe_mm_dx_reduce,
                self.pipe_mm_t_tile_m32,
                self.pipe_mm_t_tile,
                self.pipe_mm_dx_tile_m32,
                self.pipe_mm_dx_tile,
                self.pipe_head_softcap,
                self.pipe_head_stats,
                self.pipe_head_grad,
                self.pipe_head_topk,
            ] {
                d.destroy_pipeline(p, None);
            }
            for m in [
                self.mod_mm_t_skinny,
                self.mod_mm_dx_skinny,
                self.mod_mm_dx_reduce,
                self.mod_mm_t_tile,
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
            assert!(vk.choose_dx_split_k(t, out_dim, in_dim) > 1);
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
                    let max_wg = vk.gpu.limits().max_compute_work_group_count;
                    let (pipe, gx, gy) = if t <= 8 {
                        let (gx, gy) = split_1d_grid((out_dim as u32).div_ceil(4), max_wg[0], max_wg[1]).unwrap();
                        (vk.pipe_mm_t_skinny_t8, gx, gy)
                    } else if t <= 16 {
                        let (gx, gy) = split_1d_grid((out_dim as u32).div_ceil(4), max_wg[0], max_wg[1]).unwrap();
                        (vk.pipe_mm_t_skinny_t16, gx, gy)
                    } else if t <= 32 {
                        (vk.pipe_mm_t_tile_m32, (out_dim as u32).div_ceil(64), 1)
                    } else {
                        (vk.pipe_mm_t_tile, (out_dim as u32).div_ceil(64), (t as u32).div_ceil(64))
                    };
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
                    let max_wg = vk.gpu.limits().max_compute_work_group_count;
                    let split_k = vk.choose_dx_split_k(t, out_dim, in_dim);
                    let (pipe, gx, gy) = if t <= 8 {
                        let (gx, gy) = split_1d_grid((in_dim as u32).div_ceil(64), max_wg[0], max_wg[1]).unwrap();
                        (vk.pipe_mm_dx_skinny_t8, gx, gy)
                    } else if t <= 16 {
                        let (gx, gy) = split_1d_grid((in_dim as u32).div_ceil(64), max_wg[0], max_wg[1]).unwrap();
                        (vk.pipe_mm_dx_skinny_t16, gx, gy)
                    } else if t <= 32 {
                        (vk.pipe_mm_dx_tile_m32, (in_dim as u32).div_ceil(64), 1)
                    } else {
                        (vk.pipe_mm_dx_tile, (in_dim as u32).div_ceil(64), (t as u32).div_ceil(64))
                    };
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
            let st = vk.state.borrow();
            let ptr = st.head.logits.as_ref().unwrap().ptr as *mut f32;
            for (row, idx_vals) in [
                (3usize, vec![(17, 9.5f32), (3, 9.5f32), (250, 9.5f32), (9, f32::NAN), (12, f32::INFINITY)]),
            ] {
                for (c, val) in idx_vals {
                    unsafe { *ptr.add(row * v + c) = val };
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
                unsafe { *ptr.add(4 * v + c) = val };
                cpu_logits[4 * v + c] = val as f64;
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
}
