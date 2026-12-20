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

use anyhow::{bail, Result};
use ash::vk;

use crate::glimmer::body::{Bf16Backing, Bf16Mat, Bf16Storage, GlimmerLayer};
use crate::glimmer::solospec::GlimmerDraftBody;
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
    owned_weight_bytes: usize,
    imported_count: usize,
    use_tick: u64,
    scratch_in: Option<OwnedVkBuf>,
    scratch_out: Option<OwnedVkBuf>,
    scratch_partials: Option<OwnedVkBuf>,
    last_bound: Option<(vk::Buffer, vk::Buffer, vk::Buffer)>,
    last_bound_reduce: Option<(vk::Buffer, vk::Buffer)>,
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
    mod_mm_t_skinny: vk::ShaderModule,
    mod_mm_dx_skinny: vk::ShaderModule,
    mod_mm_dx_reduce: vk::ShaderModule,
    mod_mm_t_tile: vk::ShaderModule,
    mod_mm_dx_tile: vk::ShaderModule,
    pipe_mm_t_skinny_t8: vk::Pipeline,
    pipe_mm_t_skinny_t16: vk::Pipeline,
    pipe_mm_dx_skinny_t8: vk::Pipeline,
    pipe_mm_dx_skinny_t16: vk::Pipeline,
    pipe_mm_dx_reduce: vk::Pipeline,
    pipe_mm_t_tile_m32: vk::Pipeline,
    pipe_mm_t_tile: vk::Pipeline,
    pipe_mm_dx_tile_m32: vk::Pipeline,
    pipe_mm_dx_tile: vk::Pipeline,
    desc_pool: vk::DescriptorPool,
    desc_set: vk::DescriptorSet,
    desc_set_reduce: vk::DescriptorSet,
    cmd_pool: vk::CommandPool,
    cmd_buf: vk::CommandBuffer,
    fence: vk::Fence,
    state: RefCell<VkState>,
}

const PAR_CVT_MIN_ELEMS: usize = 1_048_576;

fn copy_f64_to_f32(src: &[f64], dst_ptr: *mut f32) {
    let n = src.len();
    if n < PAR_CVT_MIN_ELEMS {
        for (i, &v) in src.iter().enumerate() {
            unsafe { *dst_ptr.add(i) = v as f32 };
        }
        return;
    }
    let dst = unsafe { std::slice::from_raw_parts_mut(dst_ptr, n) };
    let workers = std::thread::available_parallelism()
        .map(|x| x.get())
        .unwrap_or(1)
        .clamp(1, 8);
    let chunk = n.div_ceil(workers);
    std::thread::scope(|sc| {
        for (s_ch, d_ch) in src.chunks(chunk).zip(dst.chunks_mut(chunk)) {
            sc.spawn(move || {
                for (d, &s) in d_ch.iter_mut().zip(s_ch) {
                    *d = s as f32;
                }
            });
        }
    });
}

fn copy_f32_to_f64_vec(src_ptr: *const f32, n: usize) -> Vec<f64> {
    let src = unsafe { std::slice::from_raw_parts(src_ptr, n) };
    if n < PAR_CVT_MIN_ELEMS {
        return src.iter().map(|&v| v as f64).collect();
    }
    let mut out = Vec::<f64>::with_capacity(n);
    let spare = &mut out.spare_capacity_mut()[..n];
    let workers = std::thread::available_parallelism()
        .map(|x| x.get())
        .unwrap_or(1)
        .clamp(1, 8);
    let chunk = n.div_ceil(workers);
    std::thread::scope(|sc| {
        for (s_ch, d_ch) in src.chunks(chunk).zip(spare.chunks_mut(chunk)) {
            sc.spawn(move || {
                for (d, &s) in d_ch.iter_mut().zip(s_ch) {
                    d.write(s as f64);
                }
            });
        }
    });
    // Every element in `0..n` was written exactly once above.
    unsafe { out.set_len(n) };
    out
}

fn copy_f32_to_f64(src_ptr: *const f32, dst: &mut [f64]) {
    let n = dst.len();
    let src = unsafe { std::slice::from_raw_parts(src_ptr, n) };
    if n < PAR_CVT_MIN_ELEMS {
        for (d, &s) in dst.iter_mut().zip(src) {
            *d = s as f64;
        }
        return;
    }
    let workers = std::thread::available_parallelism()
        .map(|x| x.get())
        .unwrap_or(1)
        .clamp(1, 8);
    let chunk = n.div_ceil(workers);
    std::thread::scope(|sc| {
        for (s_ch, d_ch) in src.chunks(chunk).zip(dst.chunks_mut(chunk)) {
            sc.spawn(move || {
                for (d, &s) in d_ch.iter_mut().zip(s_ch) {
                    *d = s as f64;
                }
            });
        }
    });
}

fn env_flag_enabled(name: &str) -> bool {
    matches!(
        std::env::var(name).ok().as_deref(),
        Some("1") | Some("true") | Some("TRUE") | Some("yes") | Some("YES")
    )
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
        let binds: [vk::DescriptorSetLayoutBinding<'_>; 3] = [0u32, 1, 2].map(|b| {
            vk::DescriptorSetLayoutBinding::default()
                .binding(b)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::COMPUTE)
        });
        let set_layout = unsafe {
            d.create_descriptor_set_layout(
                &vk::DescriptorSetLayoutCreateInfo::default().bindings(&binds),
                None,
            )
        }
        .map_err(|e| anyhow::anyhow!("create_descriptor_set_layout: {e:?}"))?;

        let set_layouts = [set_layout];
        let push_ranges = [vk::PushConstantRange {
            stage_flags: vk::ShaderStageFlags::COMPUTE,
            offset: 0,
            size: std::mem::size_of::<MatmulParams>() as u32,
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
            anyhow::anyhow!("create_pipeline_layout: {e:?}")
        })?;

        let set_layout_reduce = unsafe {
            d.create_descriptor_set_layout(
                &vk::DescriptorSetLayoutCreateInfo::default().bindings(&binds[..2]),
                None,
            )
        }
        .map_err(|e| {
            unsafe {
                d.destroy_pipeline_layout(pipe_layout, None);
                d.destroy_descriptor_set_layout(set_layout, None);
            }
            anyhow::anyhow!("create_descriptor_set_layout(reduce): {e:?}")
        })?;
        let reduce_set_layouts = [set_layout_reduce];
        let reduce_push_ranges = [vk::PushConstantRange {
            stage_flags: vk::ShaderStageFlags::COMPUTE,
            offset: 0,
            size: std::mem::size_of::<ReduceParams>() as u32,
        }];
        let pipe_layout_reduce = unsafe {
            d.create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default()
                    .set_layouts(&reduce_set_layouts)
                    .push_constant_ranges(&reduce_push_ranges),
                None,
            )
        }
        .map_err(|e| {
            unsafe {
                d.destroy_descriptor_set_layout(set_layout_reduce, None);
                d.destroy_pipeline_layout(pipe_layout, None);
                d.destroy_descriptor_set_layout(set_layout, None);
            }
            anyhow::anyhow!("create_pipeline_layout(reduce): {e:?}")
        })?;

        let mut mod_mm_t_skinny = vk::ShaderModule::null();
        let mut mod_mm_dx_skinny = vk::ShaderModule::null();
        let mut mod_mm_dx_reduce = vk::ShaderModule::null();
        let mut mod_mm_t_tile = vk::ShaderModule::null();
        let mut mod_mm_dx_tile = vk::ShaderModule::null();
        let mut pipe_mm_t_skinny_t8 = vk::Pipeline::null();
        let mut pipe_mm_t_skinny_t16 = vk::Pipeline::null();
        let mut pipe_mm_dx_skinny_t8 = vk::Pipeline::null();
        let mut pipe_mm_dx_skinny_t16 = vk::Pipeline::null();
        let mut pipe_mm_dx_reduce = vk::Pipeline::null();
        let mut pipe_mm_t_tile_m32 = vk::Pipeline::null();
        let mut pipe_mm_t_tile = vk::Pipeline::null();
        let mut pipe_mm_dx_tile_m32 = vk::Pipeline::null();
        let mut pipe_mm_dx_tile = vk::Pipeline::null();
        let mut desc_pool = vk::DescriptorPool::null();
        let mut cmd_pool = vk::CommandPool::null();
        let mut fence = vk::Fence::null();

        let init = (|| -> Result<(vk::DescriptorSet, vk::DescriptorSet)> {
            mod_mm_t_skinny = create_shader_module(d, spv::GLIMMER_BF16_MM_T_SKINNY, "mm_t_skinny")?;
            mod_mm_dx_skinny = create_shader_module(d, spv::GLIMMER_BF16_MM_DX_SKINNY, "mm_dx_skinny")?;
            mod_mm_dx_reduce = create_shader_module(d, spv::GLIMMER_BF16_MM_DX_REDUCE, "mm_dx_reduce")?;
            mod_mm_t_tile = create_shader_module(d, spv::GLIMMER_BF16_MM_T_TILE, "mm_t_tile")?;
            mod_mm_dx_tile = create_shader_module(d, spv::GLIMMER_BF16_MM_DX_TILE, "mm_dx_tile")?;

            pipe_mm_t_skinny_t8 = create_compute_pipeline(d, pipe_layout, mod_mm_t_skinny, Some(8), "mm_t_skinny_t8")?;
            pipe_mm_t_skinny_t16 = create_compute_pipeline(d, pipe_layout, mod_mm_t_skinny, Some(16), "mm_t_skinny_t16")?;
            pipe_mm_dx_skinny_t8 = create_compute_pipeline(d, pipe_layout, mod_mm_dx_skinny, Some(8), "mm_dx_skinny_t8")?;
            pipe_mm_dx_skinny_t16 = create_compute_pipeline(d, pipe_layout, mod_mm_dx_skinny, Some(16), "mm_dx_skinny_t16")?;
            pipe_mm_dx_reduce = create_compute_pipeline(d, pipe_layout_reduce, mod_mm_dx_reduce, None, "mm_dx_reduce")?;
            pipe_mm_t_tile_m32 = create_compute_pipeline(d, pipe_layout, mod_mm_t_tile, Some(32), "mm_t_tile_m32")?;
            pipe_mm_t_tile = create_compute_pipeline(d, pipe_layout, mod_mm_t_tile, Some(64), "mm_t_tile_m64")?;
            pipe_mm_dx_tile_m32 = create_compute_pipeline(d, pipe_layout, mod_mm_dx_tile, Some(32), "mm_dx_tile_m32")?;
            pipe_mm_dx_tile = create_compute_pipeline(d, pipe_layout, mod_mm_dx_tile, Some(64), "mm_dx_tile_m64")?;

            let sizes = [vk::DescriptorPoolSize {
                ty: vk::DescriptorType::STORAGE_BUFFER,
                descriptor_count: 5,
            }];
            desc_pool = unsafe {
                d.create_descriptor_pool(
                    &vk::DescriptorPoolCreateInfo::default()
                        .max_sets(2)
                        .pool_sizes(&sizes),
                    None,
                )
            }
            .map_err(|e| anyhow::anyhow!("create_descriptor_pool: {e:?}"))?;
            let both_layouts = [set_layout, set_layout_reduce];
            let sets = unsafe {
                d.allocate_descriptor_sets(
                    &vk::DescriptorSetAllocateInfo::default()
                        .descriptor_pool(desc_pool)
                        .set_layouts(&both_layouts),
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
            Ok((sets[0], sets[1]))
        })();

        let (desc_set, desc_set_reduce) = match init {
            Ok(ds) => ds,
            Err(e) => {
                unsafe {
                    if fence != vk::Fence::null() { d.destroy_fence(fence, None); }
                    if cmd_pool != vk::CommandPool::null() { d.destroy_command_pool(cmd_pool, None); }
                    if desc_pool != vk::DescriptorPool::null() { d.destroy_descriptor_pool(desc_pool, None); }
                    for p in [
                        pipe_mm_t_skinny_t8, pipe_mm_t_skinny_t16,
                        pipe_mm_dx_skinny_t8, pipe_mm_dx_skinny_t16,
                        pipe_mm_dx_reduce, pipe_mm_t_tile_m32, pipe_mm_t_tile, pipe_mm_dx_tile_m32, pipe_mm_dx_tile,
                    ] {
                        if p != vk::Pipeline::null() { d.destroy_pipeline(p, None); }
                    }
                    for m in [mod_mm_t_skinny, mod_mm_dx_skinny, mod_mm_dx_reduce, mod_mm_t_tile, mod_mm_dx_tile] {
                        if m != vk::ShaderModule::null() { d.destroy_shader_module(m, None); }
                    }
                    d.destroy_pipeline_layout(pipe_layout_reduce, None);
                    d.destroy_descriptor_set_layout(set_layout_reduce, None);
                    d.destroy_pipeline_layout(pipe_layout, None);
                    d.destroy_descriptor_set_layout(set_layout, None);
                }
                return Err(e);
            }
        };

        let cmd_buf = unsafe {
            d.allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default()
                    .command_pool(cmd_pool)
                    .level(vk::CommandBufferLevel::PRIMARY)
                    .command_buffer_count(1),
            )
        }
        .map_err(|e| {
            unsafe {
                d.destroy_fence(fence, None);
                d.destroy_command_pool(cmd_pool, None);
                d.destroy_descriptor_pool(desc_pool, None);
                for p in [
                    pipe_mm_t_skinny_t8, pipe_mm_t_skinny_t16,
                    pipe_mm_dx_skinny_t8, pipe_mm_dx_skinny_t16,
                    pipe_mm_dx_reduce, pipe_mm_t_tile_m32, pipe_mm_t_tile, pipe_mm_dx_tile_m32, pipe_mm_dx_tile,
                ] {
                    d.destroy_pipeline(p, None);
                }
                for m in [mod_mm_t_skinny, mod_mm_dx_skinny, mod_mm_dx_reduce, mod_mm_t_tile, mod_mm_dx_tile] {
                    d.destroy_shader_module(m, None);
                }
                d.destroy_pipeline_layout(pipe_layout_reduce, None);
                d.destroy_descriptor_set_layout(set_layout_reduce, None);
                d.destroy_pipeline_layout(pipe_layout, None);
                d.destroy_descriptor_set_layout(set_layout, None);
            }
            anyhow::anyhow!("allocate_command_buffers: {e:?}")
        })?[0];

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
            mod_mm_t_skinny,
            mod_mm_dx_skinny,
            mod_mm_dx_reduce,
            mod_mm_t_tile,
            mod_mm_dx_tile,
            pipe_mm_t_skinny_t8,
            pipe_mm_t_skinny_t16,
            pipe_mm_dx_skinny_t8,
            pipe_mm_dx_skinny_t16,
            pipe_mm_dx_reduce,
            pipe_mm_t_tile_m32,
            pipe_mm_t_tile,
            pipe_mm_dx_tile_m32,
            pipe_mm_dx_tile,
            desc_pool,
            desc_set,
            desc_set_reduce,
            cmd_pool,
            cmd_buf,
            fence,
            state: RefCell::new(VkState {
                weights: HashMap::new(),
                resident: HashMap::new(),
                owned_weight_bytes: 0,
                imported_count: 0,
                use_tick: 0,
                scratch_in: None,
                scratch_out: None,
                scratch_partials: None,
                last_bound: None,
                last_bound_reduce: None,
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

    /// Release all cached GPU weight buffers and host-pointer imports.
    /// Live adopted resident slabs remain mapped as long as their `Bf16Mat` holds an `Arc`.
    pub fn clear_weight_cache(&self) {
        let mut st = self.state.borrow_mut();
        for (_, entry) in st.weights.drain() {
            entry.destroy(&self.gpu.device);
        }
        st.resident.retain(|_, r| r.slab.upgrade().is_some());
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
        let want = vk::MemoryPropertyFlags::DEVICE_LOCAL
            | vk::MemoryPropertyFlags::HOST_VISIBLE
            | vk::MemoryPropertyFlags::HOST_COHERENT;
        let mut best = 0u64;
        for t in 0..self.gpu.memory.memory_type_count as usize {
            let mt = self.gpu.memory.memory_types[t];
            if mt.property_flags.contains(want) {
                let heap = self.gpu.memory.memory_heaps[mt.heap_index as usize];
                best = best.max(heap.size);
            }
        }
        best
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

    /// Migrate a draft body's transformer layers and `lm_head` into resident
    /// `DEVICE_LOCAL | HOST_VISIBLE` slabs (1 slab/layer + 1 for `lm_head`).
    /// Keeps `embed_tokens` in CPU RAM since token lookup runs on CPU.
    pub fn adopt_draft_body(&self, draft: &mut GlimmerDraftBody) -> Result<()> {
        self.adopt_layers_and_head(&mut draft.layers, &mut draft.lm_head)
    }

    /// Migrate transformer layers and `lm_head` into resident `DEVICE_LOCAL | HOST_VISIBLE` slabs
    /// when the device exposes enough heap capacity, dropping CPU `Vec<u16>` copies layer-by-layer.
    pub fn adopt_layers_and_head(
        &self,
        layers: &mut [GlimmerLayer],
        lm_head: &mut Bf16Mat,
    ) -> Result<()> {
        let heap_bytes = self.device_local_host_visible_heap_bytes();
        if heap_bytes == 0 {
            return Ok(());
        }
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
        // Leave headroom on the heap for scratch/partials and live allocations.
        let headroom = 4u64 << 30;
        if (needed_bytes as u64).saturating_add(headroom) > heap_bytes {
            eprintln!(
                "GlimmerVulkan: skipping resident slab adoption (need {:.2} GiB + 4 GiB headroom > heap {:.2} GiB); using LRU copy cache",
                needed_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
                heap_bytes as f64 / (1024.0 * 1024.0 * 1024.0)
            );
            return Ok(());
        }
        let mut total_adopted = 0usize;
        let mut slabs = 0usize;
        for layer in layers.iter_mut() {
            let mut mats = layer.linear_mats_mut();
            match self.adopt_mats_slab(&mut mats)? {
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
        if let Some(b) = self.adopt_mats_slab(&mut [lm_head])? {
            if b > 0 {
                total_adopted += b;
                slabs += 1;
            }
        }
        if slabs > 0 {
            eprintln!(
                "GlimmerVulkan: adopted {} layers + lm_head ({:.2} GiB) into {slabs} resident DEVICE_LOCAL slabs",
                layers.len(),
                total_adopted as f64 / (1024.0 * 1024.0 * 1024.0)
            );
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
        let alloc_bytes = bytes.max(64).next_multiple_of(16);
        let max_range = self.gpu.limits().max_storage_buffer_range as u64;
        if alloc_bytes as u64 > max_range {
            bail!("buffer size {alloc_bytes} exceeds maxStorageBufferRange ({max_range})");
        }
        if self.gpu.max_memory_allocation > 0 && alloc_bytes as u64 > self.gpu.max_memory_allocation {
            bail!(
                "buffer size {alloc_bytes} exceeds maxMemoryAllocationSize ({})",
                self.gpu.max_memory_allocation
            );
        }
        let d = &self.gpu.device;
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
        let Some(ti) = pick_mem_type(&self.gpu, req.memory_type_bits, prefer_order) else {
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

    fn ensure_weight_and_scratch(
        &self,
        st: &mut VkState,
        w_bf16: &[u16],
        bytes_in: usize,
        bytes_out: usize,
    ) -> Result<(vk::Buffer, vk::Buffer, u32, vk::Buffer, bool, (usize, usize))> {
        let key = (w_bf16.as_ptr() as usize, w_bf16.len());
        let resident_hit = st.resident.get(&key).and_then(|r| {
            r.slab.upgrade().map(|_| (r.buf, r.elem_offset))
        });

        let prefer_scratch = [
            vk::MemoryPropertyFlags::HOST_VISIBLE
                | vk::MemoryPropertyFlags::HOST_COHERENT
                | vk::MemoryPropertyFlags::HOST_CACHED,
            vk::MemoryPropertyFlags::DEVICE_LOCAL
                | vk::MemoryPropertyFlags::HOST_VISIBLE
                | vk::MemoryPropertyFlags::HOST_COHERENT,
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
        ];

        let (bw_buf, bw_off, transient_owned) = if let Some((buf, off)) = resident_hit {
            (buf, off, false)
        } else {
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
                let prefer_w = [
                    vk::MemoryPropertyFlags::DEVICE_LOCAL
                        | vk::MemoryPropertyFlags::HOST_VISIBLE
                        | vk::MemoryPropertyFlags::HOST_COHERENT,
                    vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
                ];
                let mut bw = self.alloc_mapped_buf(w_bytes, &prefer_w)?;
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        w_bf16.as_ptr() as *const u8,
                        bw.ptr,
                        w_bf16.len() * 2,
                    );
                }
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
            (bw.buf, bw.elem_offset, transient)
        };

        if st.scratch_in.as_ref().is_none_or(|b| b.bytes < bytes_in) {
            if let Some(old) = st.scratch_in.take() {
                old.destroy(&self.gpu.device);
            }
            st.scratch_in = Some(self.alloc_mapped_buf(bytes_in, &prefer_scratch)?);
            st.last_bound = None;
        }
        if st.scratch_out.as_ref().is_none_or(|b| b.bytes < bytes_out) {
            if let Some(old) = st.scratch_out.take() {
                old.destroy(&self.gpu.device);
            }
            st.scratch_out = Some(self.alloc_mapped_buf(bytes_out, &prefer_scratch)?);
            st.last_bound = None;
            st.last_bound_reduce = None;
        }

        let bi = st.scratch_in.as_ref().unwrap();
        let bo = st.scratch_out.as_ref().unwrap();
        Ok((bi.buf, bw_buf, bw_off, bo.buf, transient_owned, key))
    }

    fn ensure_partials(&self, st: &mut VkState, bytes: usize) -> Result<vk::Buffer> {
        if st.scratch_partials.as_ref().is_none_or(|b| b.bytes < bytes) {
            if let Some(old) = st.scratch_partials.take() {
                old.destroy(&self.gpu.device);
            }
            let prefer = [
                vk::MemoryPropertyFlags::DEVICE_LOCAL
                    | vk::MemoryPropertyFlags::HOST_VISIBLE
                    | vk::MemoryPropertyFlags::HOST_COHERENT,
                vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
            ];
            st.scratch_partials = Some(self.alloc_mapped_buf(bytes, &prefer)?);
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
        let infos = [
            [vk::DescriptorBufferInfo::default().buffer(b0).offset(0).range(vk::WHOLE_SIZE)],
            [vk::DescriptorBufferInfo::default().buffer(b1).offset(0).range(vk::WHOLE_SIZE)],
            [vk::DescriptorBufferInfo::default().buffer(b2).offset(0).range(vk::WHOLE_SIZE)],
        ];
        let writes = [
            vk::WriteDescriptorSet::default()
                .dst_set(self.desc_set)
                .dst_binding(0)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .buffer_info(&infos[0]),
            vk::WriteDescriptorSet::default()
                .dst_set(self.desc_set)
                .dst_binding(1)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .buffer_info(&infos[1]),
            vk::WriteDescriptorSet::default()
                .dst_set(self.desc_set)
                .dst_binding(2)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .buffer_info(&infos[2]),
        ];
        unsafe { self.gpu.device.update_descriptor_sets(&writes, &[]) };
        st.last_bound = Some(bound);
    }

    fn update_reduce_desc(&self, st: &mut VkState, partials: vk::Buffer, dx: vk::Buffer) {
        let bound = (partials, dx);
        if st.last_bound_reduce == Some(bound) {
            return;
        }
        let infos = [
            [vk::DescriptorBufferInfo::default().buffer(partials).offset(0).range(vk::WHOLE_SIZE)],
            [vk::DescriptorBufferInfo::default().buffer(dx).offset(0).range(vk::WHOLE_SIZE)],
        ];
        let writes = [
            vk::WriteDescriptorSet::default()
                .dst_set(self.desc_set_reduce)
                .dst_binding(0)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .buffer_info(&infos[0]),
            vk::WriteDescriptorSet::default()
                .dst_set(self.desc_set_reduce)
                .dst_binding(1)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .buffer_info(&infos[1]),
        ];
        unsafe { self.gpu.device.update_descriptor_sets(&writes, &[]) };
        st.last_bound_reduce = Some(bound);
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
        let bytes_x = t * in_dim * 4;
        let bytes_y = t * out_dim * 4;
        let mut st = self.state.borrow_mut();
        let (bx, bw, w_elem_offset, by, transient, key) =
            self.ensure_weight_and_scratch(&mut st, w_bf16, bytes_x, bytes_y)?;
        if (w_elem_offset as usize).saturating_add(n_w) > u32::MAX as usize {
            self.release_if_transient(&mut st, transient, key);
            bail!("weight index range exceeds u32 addressing");
        }
        copy_f64_to_f32(x, st.scratch_in.as_ref().unwrap().ptr as *mut f32);
        std::sync::atomic::fence(std::sync::atomic::Ordering::Release);

        let max_wg = self.gpu.limits().max_compute_work_group_count;
        let (pipe, gx, gy) = if t <= 8 {
            let (gx, gy) = split_1d_grid((out_dim as u32).div_ceil(4), max_wg[0], max_wg[1])?;
            (self.pipe_mm_t_skinny_t8, gx, gy)
        } else if t <= 16 {
            let (gx, gy) = split_1d_grid((out_dim as u32).div_ceil(4), max_wg[0], max_wg[1])?;
            (self.pipe_mm_t_skinny_t16, gx, gy)
        } else if t <= 32 {
            (
                self.pipe_mm_t_tile_m32,
                (out_dim as u32).div_ceil(64),
                1,
            )
        } else {
            (
                self.pipe_mm_t_tile,
                (out_dim as u32).div_ceil(64),
                (t as u32).div_ceil(64),
            )
        };
        let params = MatmulParams {
            t: t as u32,
            out_dim: out_dim as u32,
            in_dim: in_dim as u32,
            w_elem_offset,
            split_k: 1,
        };
        let res = self.dispatch_and_wait(&mut st, pipe, bx, bw, by, &params, gx, gy, 1, None);
        let out = res.map(|()| {
            let ptr = st.scratch_out.as_ref().unwrap().ptr as *const f32;
            copy_f32_to_f64_vec(ptr, t * out_dim)
        });
        self.release_if_transient(&mut st, transient, key);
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
        let bytes_dy = t * out_dim * 4;
        let bytes_dx = t * in_dim * 4;
        let mut st = self.state.borrow_mut();
        let (bdy, bw, w_elem_offset, bdx, transient, key) =
            self.ensure_weight_and_scratch(&mut st, w_bf16, bytes_dy, bytes_dx)?;
        if (w_elem_offset as usize).saturating_add(n_w) > u32::MAX as usize {
            self.release_if_transient(&mut st, transient, key);
            bail!("weight index range exceeds u32 addressing");
        }
        copy_f64_to_f32(dy, st.scratch_in.as_ref().unwrap().ptr as *mut f32);
        copy_f64_to_f32(dx, st.scratch_out.as_ref().unwrap().ptr as *mut f32);
        std::sync::atomic::fence(std::sync::atomic::Ordering::Release);

        let max_wg = self.gpu.limits().max_compute_work_group_count;
        let split_k = self.choose_dx_split_k(t, out_dim, in_dim);
        let (pipe, gx, gy) = if t <= 8 {
            let (gx, gy) = split_1d_grid((in_dim as u32).div_ceil(64), max_wg[0], max_wg[1])?;
            (self.pipe_mm_dx_skinny_t8, gx, gy)
        } else if t <= 16 {
            let (gx, gy) = split_1d_grid((in_dim as u32).div_ceil(64), max_wg[0], max_wg[1])?;
            (self.pipe_mm_dx_skinny_t16, gx, gy)
        } else if t <= 32 {
            (
                self.pipe_mm_dx_tile_m32,
                (in_dim as u32).div_ceil(64),
                1,
            )
        } else {
            (
                self.pipe_mm_dx_tile,
                (in_dim as u32).div_ceil(64),
                (t as u32).div_ceil(64),
            )
        };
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
        if res.is_ok() {
            let ptr = st.scratch_out.as_ref().unwrap().ptr as *const f32;
            copy_f32_to_f64(ptr, dx);
        }
        self.release_if_transient(&mut st, transient, key);
        res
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
            st.resident.clear();
            if let Some(s) = st.scratch_in.take() {
                s.destroy(d);
            }
            if let Some(s) = st.scratch_out.take() {
                s.destroy(d);
            }
            if let Some(s) = st.scratch_partials.take() {
                s.destroy(d);
            }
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
            ] {
                d.destroy_pipeline(p, None);
            }
            for m in [
                self.mod_mm_t_skinny,
                self.mod_mm_dx_skinny,
                self.mod_mm_dx_reduce,
                self.mod_mm_t_tile,
                self.mod_mm_dx_tile,
            ] {
                d.destroy_shader_module(m, None);
            }
            d.destroy_pipeline_layout(self.pipe_layout_reduce, None);
            d.destroy_descriptor_set_layout(self.set_layout_reduce, None);
            d.destroy_pipeline_layout(self.pipe_layout, None);
            d.destroy_descriptor_set_layout(self.set_layout, None);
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
}
