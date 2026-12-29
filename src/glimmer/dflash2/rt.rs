// SPDX-License-Identifier: Apache-2.0
//! A small Vulkan runtime that keeps a whole DFlash-2 training step on the card.
//!
//! Tensors are views into device buffers, a step is one stream of dispatches with a barrier after each, and only
//! taps go up and scalars come down. The host never touches an activation.

use std::cell::{Cell, RefCell};
use std::collections::{BTreeMap, HashMap};
use std::rc::Rc;

use anyhow::{anyhow, bail, Result};
use ash::vk;

use crate::vk::Gpu;

macro_rules! shaders {
    ($($id:ident => $name:literal),* $(,)?) => {
        #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
        pub enum Sh { $($id),* }
        impl Sh {
            fn name(self) -> &'static str { match self { $(Sh::$id => $name),* } }
            fn spirv(self) -> &'static [u8] {
                match self { $(Sh::$id => include_bytes!(concat!(env!("OUT_DIR"), "/", $name, ".spv"))),* }
            }
        }
    };
}

shaders! {
    MmCm => "df2_mm_cm", MmCmF16 => "df2_mm_cm_f16", Mm => "df2_mm", Rms => "df2_rms", RmsDw => "df2_rms_dw",
    Conv => "df2_conv", Qk => "df2_qk", Soft => "df2_soft", DSoft => "df2_dsoft",
    Blk => "df2_blk", Swiglu => "df2_swiglu", Axpy => "df2_axpy", Loss => "df2_loss",
    TopK => "df2_topk", Sel => "df2_sel", SelCbBwd => "df2_sel_cb_bwd", AdamW => "df2_adamw", SumSq => "df2_sumsq",
}

/// Subgroup size the cooperative-matrix kernel is written for (four whole subgroups a workgroup).
const CM_SUBGROUP: u32 = 64;
const SETS_PER_POOL: u32 = 512;
const BINDS_PER_SET: u32 = 16;
/// Dispatches per submission: short enough that no submission comes near the driver's ring timeout.
const DISPATCHES_PER_SUBMIT: u32 = 48;
const MAX_QUERIES: u32 = 8192;
const STAGING_BYTES: u64 = 256 << 20;

struct BufInner {
    gpu: Rc<Gpu>,
    buf: vk::Buffer,
    mem: vk::DeviceMemory,
    map: *mut u8,
}

impl Drop for BufInner {
    fn drop(&mut self) {
        unsafe {
            self.gpu.device.destroy_buffer(self.buf, None);
            self.gpu.device.free_memory(self.mem, None);
        }
    }
}

/// A view of a device buffer. Cheap to clone; the buffer lives as long as any view of it.
#[derive(Clone)]
pub struct T {
    b: Rc<BufInner>,
    off: u64,
    pub bytes: u64,
}

impl T {
    /// A sub-view; `off` must keep the device's storage-buffer alignment (256 is enough everywhere).
    pub fn at(&self, off: u64, bytes: u64) -> T {
        assert!(off % 256 == 0 && off + bytes <= self.bytes, "view {off}+{bytes} outside {}", self.bytes);
        T { b: self.b.clone(), off: self.off + off, bytes }
    }
}

struct Pipe {
    layout: vk::PipelineLayout,
    set_layout: vk::DescriptorSetLayout,
    pipe: vk::Pipeline,
    module: vk::ShaderModule,
}

struct InFlight {
    cb: vk::CommandBuffer,
    fence: vk::Fence,
    pools: Vec<vk::DescriptorPool>,
}

#[derive(Default)]
struct Recording {
    cb: Option<vk::CommandBuffer>,
    pools: Vec<vk::DescriptorPool>,
    sets_left: u32,
    dispatches: u32,
}

pub struct Rt {
    pipes: RefCell<HashMap<(Sh, Vec<u32>, usize, usize), Pipe>>,
    rec: RefCell<Recording>,
    flight: RefCell<Vec<InFlight>>,
    free_pools: RefCell<Vec<vk::DescriptorPool>>,
    pool: vk::CommandPool,
    staging: RefCell<Option<Rc<BufInner>>>,
    queries: Option<vk::QueryPool>,
    query_labels: RefCell<Vec<String>>,
    prof: RefCell<BTreeMap<String, (u64, f64)>>,
    pub label: Cell<&'static str>,
    /// Cooperative matrices are on (BF16 or F16 with F32 accumulator): the fast multiply. Off, the portable one (numerics only).
    pub cm: bool,
    /// True when using the F16->F32 cooperative-matrix shader (`df2_mm_cm_f16`) instead of BF16 (`df2_mm_cm`).
    pub cm_f16: bool,
    allocated: Cell<u64>,
    gpu: Rc<Gpu>,
}

fn ve(what: &'static str) -> impl Fn(vk::Result) -> anyhow::Error {
    move |e| anyhow!("{what}: {e:?}")
}

impl Rt {
    pub fn open(device: Option<usize>, profile: bool) -> Result<Rt> {
        let gpu = Gpu::open_index(device).map_err(|e| anyhow!(e))?;
        if !gpu.storage_buffer16 {
            bail!("{}: no 16-bit storage buffers", gpu.name);
        }
        let sg_ok = gpu.full_subgroups
            && gpu.subgroup_range.is_some_and(|(lo, hi)| (lo..=hi).contains(&CM_SUBGROUP));
        let cm_bf16 = gpu.coopmat_bf16 && !Sh::MmCm.spirv().is_empty() && sg_ok;
        let cm_f16 = !cm_bf16
            && gpu.coopmat
            && gpu.coopmat_f16_f32
            && gpu.shader_float16
            && !Sh::MmCmF16.spirv().is_empty()
            && sg_ok;
        let cm = cm_bf16 || cm_f16;
        let d = &gpu.device;
        let ci = vk::CommandPoolCreateInfo::default()
            .queue_family_index(gpu.queue_family)
            .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER);
        let pool = unsafe { d.create_command_pool(&ci, None) }.map_err(ve("command pool"))?;
        let queries = if profile && gpu.timestamp_valid_bits > 0 {
            let qi = vk::QueryPoolCreateInfo::default().query_type(vk::QueryType::TIMESTAMP).query_count(MAX_QUERIES);
            Some(unsafe { d.create_query_pool(&qi, None) }.map_err(ve("query pool"))?)
        } else {
            None
        };
        Ok(Rt {
            pipes: RefCell::default(),
            rec: RefCell::default(),
            flight: RefCell::default(),
            free_pools: RefCell::default(),
            pool,
            staging: RefCell::new(None),
            queries,
            query_labels: RefCell::default(),
            prof: RefCell::default(),
            label: Cell::new(""),
            cm,
            cm_f16,
            allocated: Cell::new(0),
            gpu: Rc::new(gpu),
        })
    }

    pub fn device_name(&self) -> &str {
        &self.gpu.name
    }

    pub fn allocated_bytes(&self) -> u64 {
        self.allocated.get()
    }

    fn alloc_raw(&self, bytes: u64, wants: &[vk::MemoryPropertyFlags], usage: vk::BufferUsageFlags) -> Result<BufInner> {
        let d = &self.gpu.device;
        let bytes = bytes.max(256).next_multiple_of(256);
        let bi = vk::BufferCreateInfo::default().size(bytes).usage(usage).sharing_mode(vk::SharingMode::EXCLUSIVE);
        let buf = unsafe { d.create_buffer(&bi, None) }.map_err(ve("buffer"))?;
        let req = unsafe { d.get_buffer_memory_requirements(buf) };
        for w in wants {
            let Some(ty) = self.gpu.memory_type(req.memory_type_bits, *w) else { continue };
            let ai = vk::MemoryAllocateInfo::default().allocation_size(req.size).memory_type_index(ty);
            let Ok(mem) = (unsafe { d.allocate_memory(&ai, None) }) else { continue };
            if let Err(e) = unsafe { d.bind_buffer_memory(buf, mem, 0) } {
                unsafe {
                    d.free_memory(mem, None);
                    d.destroy_buffer(buf, None);
                }
                return Err(ve("bind")(e));
            }
            let host = w.contains(vk::MemoryPropertyFlags::HOST_VISIBLE);
            let map = if host {
                match unsafe { d.map_memory(mem, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty()) } {
                    Ok(p) => p as *mut u8,
                    Err(e) => {
                        unsafe {
                            d.free_memory(mem, None);
                            d.destroy_buffer(buf, None);
                        }
                        return Err(ve("map")(e));
                    }
                }
            } else {
                std::ptr::null_mut()
            };
            return Ok(BufInner { gpu: self.gpu.clone(), buf, mem, map });
        }
        unsafe { d.destroy_buffer(buf, None) };
        bail!("no memory for {} MiB on {} ({} MiB already held)", bytes >> 20, self.gpu.name, self.allocated.get() >> 20)
    }

    /// Device memory, contents undefined. Host-visible where the whole card is (resizable BAR), so taps go straight in.
    pub fn alloc(&self, bytes: u64) -> Result<T> {
        use vk::MemoryPropertyFlags as M;
        let bytes = bytes.max(4).next_multiple_of(256);
        let near = M::DEVICE_LOCAL | M::HOST_VISIBLE | M::HOST_COHERENT;
        let usage = vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST;
        let b = self.alloc_raw(bytes, &[near, M::DEVICE_LOCAL], usage)?;
        self.allocated.set(self.allocated.get() + bytes);
        Ok(T { b: Rc::new(b), off: 0, bytes })
    }

    pub fn f32s(&self, n: usize) -> Result<T> {
        self.alloc(n as u64 * 4)
    }

    pub fn zeros(&self, n: usize) -> Result<T> {
        let t = self.f32s(n)?;
        self.fill_zero(&t)?;
        Ok(t)
    }

    pub fn from_slice<P: Copy>(&self, v: &[P]) -> Result<T> {
        let t = self.alloc(std::mem::size_of_val(v) as u64)?;
        self.upload(&t, v)?;
        Ok(t)
    }

    fn staging(&self) -> Result<Rc<BufInner>> {
        use vk::MemoryPropertyFlags as M;
        if let Some(s) = self.staging.borrow().as_ref() {
            return Ok(s.clone());
        }
        let cached = M::HOST_VISIBLE | M::HOST_COHERENT | M::HOST_CACHED;
        let usage = vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST;
        let s = Rc::new(self.alloc_raw(STAGING_BYTES, &[cached, M::HOST_VISIBLE | M::HOST_COHERENT], usage)?);
        *self.staging.borrow_mut() = Some(s.clone());
        Ok(s)
    }

    pub fn upload<P: Copy>(&self, t: &T, v: &[P]) -> Result<()> {
        let bytes = std::mem::size_of_val(v);
        if bytes as u64 > t.bytes {
            bail!("upload of {bytes} bytes into {}", t.bytes);
        }
        self.wait()?;
        let src = v.as_ptr() as *const u8;
        if !t.b.map.is_null() {
            unsafe { copy_wide(src, t.b.map.add(t.off as usize), bytes) };
            return Ok(());
        }
        let s = self.staging()?;
        for off in (0..bytes).step_by(STAGING_BYTES as usize) {
            let n = (bytes - off).min(STAGING_BYTES as usize);
            unsafe { copy_wide(src.add(off), s.map, n) };
            let region = [vk::BufferCopy { src_offset: 0, dst_offset: t.off + off as u64, size: n.next_multiple_of(4) as u64 }];
            self.gpu
                .submit_once(|cb| unsafe { self.gpu.device.cmd_copy_buffer(cb, s.buf, t.b.buf, &region) })
                .map_err(|e| anyhow!(e))?;
        }
        Ok(())
    }

    pub fn download<P: Copy + Default>(&self, t: &T, n: usize) -> Result<Vec<P>> {
        let bytes = n * std::mem::size_of::<P>();
        if bytes as u64 > t.bytes {
            bail!("download of {bytes} bytes from {}", t.bytes);
        }
        self.wait()?;
        let mut out = vec![P::default(); n];
        let dst = out.as_mut_ptr() as *mut u8;
        let s = self.staging()?;
        for off in (0..bytes).step_by(STAGING_BYTES as usize) {
            let m = (bytes - off).min(STAGING_BYTES as usize);
            let region = [vk::BufferCopy { src_offset: t.off + off as u64, dst_offset: 0, size: m.next_multiple_of(4) as u64 }];
            self.gpu
                .submit_once(|cb| unsafe { self.gpu.device.cmd_copy_buffer(cb, t.b.buf, s.buf, &region) })
                .map_err(|e| anyhow!(e))?;
            unsafe { copy_wide(s.map, dst.add(off), m) };
        }
        Ok(out)
    }

    fn recording(&self) -> Result<vk::CommandBuffer> {
        if let Some(cb) = self.rec.borrow().cb {
            return Ok(cb);
        }
        let d = &self.gpu.device;
        let ai = vk::CommandBufferAllocateInfo::default()
            .command_pool(self.pool)
            .level(vk::CommandBufferLevel::PRIMARY)
            .command_buffer_count(1);
        let cb = unsafe { d.allocate_command_buffers(&ai) }.map_err(ve("command buffer"))?[0];
        let bi = vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
        unsafe { d.begin_command_buffer(cb, &bi) }.map_err(ve("begin"))?;
        if let (Some(q), true) = (self.queries, self.query_labels.borrow().is_empty()) {
            unsafe { d.cmd_reset_query_pool(cb, q, 0, MAX_QUERIES) };
        }
        self.rec.borrow_mut().cb = Some(cb);
        Ok(cb)
    }

    fn barrier(&self, cb: vk::CommandBuffer) {
        let st = vk::PipelineStageFlags::COMPUTE_SHADER | vk::PipelineStageFlags::TRANSFER;
        let mb = [vk::MemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::SHADER_WRITE | vk::AccessFlags::TRANSFER_WRITE)
            .dst_access_mask(vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE | vk::AccessFlags::TRANSFER_READ)];
        unsafe { self.gpu.device.cmd_pipeline_barrier(cb, st, st, vk::DependencyFlags::empty(), &mb, &[], &[]) };
    }

    pub fn fill_zero(&self, t: &T) -> Result<()> {
        let cb = self.recording()?;
        unsafe { self.gpu.device.cmd_fill_buffer(cb, t.b.buf, t.off, t.bytes, 0) };
        self.barrier(cb);
        Ok(())
    }

    fn set(&self, layout: vk::DescriptorSetLayout) -> Result<vk::DescriptorSet> {
        let d = &self.gpu.device;
        let mut rec = self.rec.borrow_mut();
        if rec.sets_left == 0 {
            let p = match self.free_pools.borrow_mut().pop() {
                Some(p) => p,
                None => {
                    let sz = [vk::DescriptorPoolSize {
                        ty: vk::DescriptorType::STORAGE_BUFFER,
                        descriptor_count: SETS_PER_POOL * BINDS_PER_SET,
                    }];
                    let ci = vk::DescriptorPoolCreateInfo::default().max_sets(SETS_PER_POOL).pool_sizes(&sz);
                    unsafe { d.create_descriptor_pool(&ci, None) }.map_err(ve("descriptor pool"))?
                }
            };
            rec.pools.push(p);
            rec.sets_left = SETS_PER_POOL;
        }
        rec.sets_left -= 1;
        let layouts = [layout];
        let ai = vk::DescriptorSetAllocateInfo::default().descriptor_pool(*rec.pools.last().unwrap()).set_layouts(&layouts);
        Ok(unsafe { d.allocate_descriptor_sets(&ai) }.map_err(ve("descriptor set"))?[0])
    }

    fn pipe(&self, sh: Sh, spec: &[u32], binds: usize, push: usize) -> Result<(vk::PipelineLayout, vk::DescriptorSetLayout, vk::Pipeline)> {
        let key = (sh, spec.to_vec(), binds, push);
        if let Some(p) = self.pipes.borrow().get(&key) {
            return Ok((p.layout, p.set_layout, p.pipe));
        }
        let d = &self.gpu.device;
        let raw = sh.spirv();
        if raw.is_empty() {
            bail!("{} was not compiled: glslc lacks required cooperative-matrix extensions", sh.name());
        }
        let words: Vec<u32> = raw.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        let module = unsafe { d.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&words), None) }.map_err(ve("module"))?;
        let lb: Vec<_> = (0..binds as u32)
            .map(|b| {
                vk::DescriptorSetLayoutBinding::default()
                    .binding(b)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .descriptor_count(1)
                    .stage_flags(vk::ShaderStageFlags::COMPUTE)
            })
            .collect();
        let set_layout = unsafe { d.create_descriptor_set_layout(&vk::DescriptorSetLayoutCreateInfo::default().bindings(&lb), None) }
            .map_err(ve("set layout"))?;
        let sl = [set_layout];
        let pr = [vk::PushConstantRange { stage_flags: vk::ShaderStageFlags::COMPUTE, offset: 0, size: push as u32 }];
        let layout = unsafe {
            d.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().set_layouts(&sl).push_constant_ranges(&pr), None)
        }
        .map_err(ve("pipeline layout"))?;
        let entries: Vec<_> = (0..spec.len() as u32)
            .map(|i| vk::SpecializationMapEntry { constant_id: i, offset: i * 4, size: 4 })
            .collect();
        let data: Vec<u8> = spec.iter().flat_map(|w| w.to_le_bytes()).collect();
        let si = vk::SpecializationInfo::default().map_entries(&entries).data(&data);
        let mut req = vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo::default().required_subgroup_size(CM_SUBGROUP);
        let mut stage = vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::COMPUTE)
            .module(module)
            .name(c"main")
            .specialization_info(&si);
        if sh == Sh::MmCm || sh == Sh::MmCmF16 {
            stage = stage.flags(vk::PipelineShaderStageCreateFlags::REQUIRE_FULL_SUBGROUPS).push_next(&mut req);
        }
        let ci = [vk::ComputePipelineCreateInfo::default().stage(stage).layout(layout)];
        let pipe = unsafe { d.create_compute_pipelines(vk::PipelineCache::null(), &ci, None) }
            .map_err(|(_, e)| anyhow!("{} {spec:?}: {e:?}", sh.name()))?[0];
        self.pipes.borrow_mut().insert(key, Pipe { layout, set_layout, pipe, module });
        Ok((layout, set_layout, pipe))
    }

    /// Record one dispatch with a full barrier after it.
    pub fn run(&self, sh: Sh, spec: &[u32], bufs: &[&T], push: &[u32], groups: [u32; 3]) -> Result<()> {
        if groups.iter().any(|g| *g == 0 || *g > 65535) {
            bail!("{} {}: groups {groups:?}", sh.name(), self.label.get());
        }
        let d = &self.gpu.device;
        let (layout, set_layout, pipe) = self.pipe(sh, spec, bufs.len(), push.len() * 4)?;
        let cb = self.recording()?;
        let set = self.set(set_layout)?;
        let infos: Vec<[vk::DescriptorBufferInfo; 1]> =
            bufs.iter().map(|t| [vk::DescriptorBufferInfo { buffer: t.b.buf, offset: t.off, range: t.bytes }]).collect();
        let writes: Vec<_> = infos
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
        let bytes: Vec<u8> = push.iter().flat_map(|w| w.to_le_bytes()).collect();
        let q = self.queries.filter(|_| (self.query_labels.borrow().len() as u32 + 1) * 2 <= MAX_QUERIES);
        let qi = self.query_labels.borrow().len() as u32 * 2;
        unsafe {
            d.update_descriptor_sets(&writes, &[]);
            d.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, pipe);
            d.cmd_bind_descriptor_sets(cb, vk::PipelineBindPoint::COMPUTE, layout, 0, &[set], &[]);
            d.cmd_push_constants(cb, layout, vk::ShaderStageFlags::COMPUTE, 0, &bytes);
            if let Some(q) = q {
                d.cmd_write_timestamp(cb, vk::PipelineStageFlags::COMPUTE_SHADER, q, qi);
            }
            d.cmd_dispatch(cb, groups[0], groups[1], groups[2]);
            self.barrier(cb);
            if let Some(q) = q {
                d.cmd_write_timestamp(cb, vk::PipelineStageFlags::COMPUTE_SHADER, q, qi + 1);
                self.query_labels.borrow_mut().push(format!("{} {}", sh.name(), self.label.get()));
            }
        }
        let n = {
            let mut rec = self.rec.borrow_mut();
            rec.dispatches += 1;
            rec.dispatches
        };
        if n >= DISPATCHES_PER_SUBMIT {
            self.submit()?;
        }
        Ok(())
    }

    /// Hand what is recorded to the card and go on.
    pub fn submit(&self) -> Result<()> {
        let mut rec = std::mem::take(&mut *self.rec.borrow_mut());
        let Some(cb) = rec.cb.take() else {
            *self.rec.borrow_mut() = rec;
            return Ok(());
        };
        let d = &self.gpu.device;
        let fence = unsafe { d.create_fence(&vk::FenceCreateInfo::default(), None) }.map_err(ve("fence"))?;
        let cbs = [cb];
        let si = [vk::SubmitInfo::default().command_buffers(&cbs)];
        unsafe {
            d.end_command_buffer(cb).map_err(ve("end"))?;
            d.queue_submit(self.gpu.queue, &si, fence).map_err(ve("submit"))?;
        }
        self.flight.borrow_mut().push(InFlight { cb, fence, pools: rec.pools });
        Ok(())
    }

    /// Submit and wait for everything in flight.
    pub fn wait(&self) -> Result<()> {
        self.submit()?;
        let d = &self.gpu.device;
        for f in self.flight.borrow_mut().drain(..) {
            unsafe {
                d.wait_for_fences(&[f.fence], true, u64::MAX).map_err(ve("wait"))?;
                d.destroy_fence(f.fence, None);
                d.free_command_buffers(self.pool, &[f.cb]);
                for p in f.pools {
                    d.reset_descriptor_pool(p, vk::DescriptorPoolResetFlags::empty()).map_err(ve("reset pool"))?;
                    self.free_pools.borrow_mut().push(p);
                }
            }
        }
        let labels = std::mem::take(&mut *self.query_labels.borrow_mut());
        if let (Some(q), false) = (self.queries, labels.is_empty()) {
            let mut ts = vec![0u64; labels.len() * 2];
            unsafe { d.get_query_pool_results(q, 0, &mut ts, vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT) }.map_err(ve("queries"))?;
            let ns = f64::from(self.gpu.limits().timestamp_period);
            let mut prof = self.prof.borrow_mut();
            for (l, t) in labels.into_iter().zip(ts.chunks_exact(2)) {
                let e = prof.entry(l).or_default();
                e.0 += 1;
                e.1 += t[1].saturating_sub(t[0]) as f64 * ns * 1e-6;
            }
        }
        Ok(())
    }

    /// Milliseconds on the card by kernel and label since the last call, largest first.
    pub fn take_profile(&self) -> Vec<(String, u64, f64)> {
        let mut v: Vec<_> = std::mem::take(&mut *self.prof.borrow_mut()).into_iter().map(|(k, (n, ms))| (k, n, ms)).collect();
        v.sort_by(|a, b| b.2.total_cmp(&a.2));
        v
    }
}

impl Drop for Rt {
    fn drop(&mut self) {
        let _ = self.wait();
        let d = &self.gpu.device;
        unsafe {
            let _ = d.device_wait_idle();
            for (_, p) in self.pipes.borrow_mut().drain() {
                d.destroy_pipeline(p.pipe, None);
                d.destroy_pipeline_layout(p.layout, None);
                d.destroy_descriptor_set_layout(p.set_layout, None);
                d.destroy_shader_module(p.module, None);
            }
            for p in self.free_pools.borrow_mut().drain(..) {
                d.destroy_descriptor_pool(p, None);
            }
            if let Some(q) = self.queries {
                d.destroy_query_pool(q, None);
            }
            d.destroy_command_pool(self.pool, None);
        }
    }
}

/// memcpy split across threads: a 270 MB tap window over the bus is the only large copy a step makes.
unsafe fn copy_wide(src: *const u8, dst: *mut u8, n: usize) {
    const PART: usize = 8 << 20;
    if n <= PART {
        std::ptr::copy_nonoverlapping(src, dst, n);
        return;
    }
    let (s, d) = (src as usize, dst as usize);
    let parts = n.div_ceil(PART).min(8);
    let step = n.div_ceil(parts).next_multiple_of(4096);
    std::thread::scope(|sc| {
        for i in 0..parts {
            let lo = i * step;
            if lo < n {
                let len = step.min(n - lo);
                sc.spawn(move || std::ptr::copy_nonoverlapping((s + lo) as *const u8, (d + lo) as *mut u8, len));
            }
        }
    });
}
