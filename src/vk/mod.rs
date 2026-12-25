// SPDX-License-Identifier: Apache-2.0
//! Clean-room Vulkan compute engine over ash: device, arena, pipelines, device tape, and probe.

pub mod arena;
pub mod bf16u16;
pub mod device;
pub mod devtape;
pub mod gtt;
pub mod mm;
pub mod pipeline;
pub mod probe;
pub mod profile;
pub mod timestamp;
pub mod util;

pub use device::Gpu;

use ash::vk;
use device::vkerr;
use pipeline::{Kernel, KernelSpec, SpecValue};

/// Clean-room SPIR-V modules compiled by build.rs from `src/vk/shaders/*.comp`.
pub mod spv {
    macro_rules! spv {
        ($name:literal) => {
            include_bytes!(concat!(env!("OUT_DIR"), "/", $name, ".spv"))
        };
    }
    pub const SCONV: &[u8] = spv!("sconv");
    pub const NANO_OPS: &[u8] = spv!("nano_ops");
    pub const MM: &[u8] = spv!("mm");
    pub const ELT: &[u8] = spv!("elt");
    pub const ROWS: &[u8] = spv!("rows");
    pub const ACC: &[u8] = spv!("acc");
    pub const SITSTEP: &[u8] = spv!("sitstep");
    pub const NANO_OPS_DP: &[u8] = spv!("nano_ops_dp");
    pub const MM_DP: &[u8] = spv!("mm_dp");
    pub const MM_F16: &[u8] = spv!("mm_f16");
    pub const MM_F16_DP: &[u8] = spv!("mm_f16_dp");
    pub const ELT_DP: &[u8] = spv!("elt_dp");
    pub const ROWS_DP: &[u8] = spv!("rows_dp");
    pub const ACC_DP: &[u8] = spv!("acc_dp");
    pub const SITSTEP_DP: &[u8] = spv!("sitstep_dp");
    pub const SKINNY: &[u8] = spv!("skinny");
    pub const SKINNY_DP: &[u8] = spv!("skinny_dp");
    pub const THIN: &[u8] = spv!("thin");
    pub const CVT16: &[u8] = spv!("cvt16");
    pub const THIN_DP: &[u8] = spv!("thin_dp");
    pub const ATTN_TILE: &[u8] = spv!("attn_tile");
    pub const ATTN_TILE_DP: &[u8] = spv!("attn_tile_dp");
    pub const ATTN_TILE_BWD: &[u8] = spv!("attn_tile_bwd");
    pub const ATTN_TILE_BWD_DP: &[u8] = spv!("attn_tile_bwd_dp");
    pub const ATTN_CM: &[u8] = spv!("attn_cm");
    pub const ATTN_CM_BWD: &[u8] = spv!("attn_cm_bwd");
    pub const MM_CM_BF16: &[u8] = spv!("mm_cm_bf16");
    pub const GROUPED: &[u8] = spv!("grouped");
    pub const GROUPED_DP: &[u8] = spv!("grouped_dp");
    pub const GROUPED_MM: &[u8] = spv!("grouped_mm");
    pub const GROUPED_MM_DP: &[u8] = spv!("grouped_mm_dp");
    pub const GROUPED_DW: &[u8] = spv!("grouped_dw");
    pub const GROUPED_DW_DP: &[u8] = spv!("grouped_dw_dp");
    pub const HEAD: &[u8] = spv!("head");
    pub const HEAD_DP: &[u8] = spv!("head_dp");
    pub const EXPERT_FOLD: &[u8] = spv!("expert_fold");
    pub const EXPERT_FOLD_DP: &[u8] = spv!("expert_fold_dp");
    pub const MATMUL_BF16U16_F32: &[u8] = spv!("matmul_bf16u16_f32");
    pub const GLIMMER_BF16_MM_T_SKINNY: &[u8] = spv!("glimmer_bf16_mm_t_skinny");
    pub const GLIMMER_BF16_MM_DX_SKINNY: &[u8] = spv!("glimmer_bf16_mm_dx_skinny");
    pub const GLIMMER_BF16_MM_DX_REDUCE: &[u8] = spv!("glimmer_bf16_mm_dx_reduce");
    pub const GLIMMER_BF16_MM_T_TILE: &[u8] = spv!("glimmer_bf16_mm_t_tile");
    pub const GLIMMER_BF16_MM_T_CM: &[u8] = spv!("glimmer_bf16_mm_t_cm");
    pub const GLIMMER_BF16_MM_DX_TILE: &[u8] = spv!("glimmer_bf16_mm_dx_tile");
    pub const GLIMMER_BF16_MM_DX_CM: &[u8] = spv!("glimmer_bf16_mm_dx_cm");
    pub const GLIMMER_HEAD_SOFTCAP_ARGMAX: &[u8] = spv!("glimmer_head_softcap_argmax");
    pub const GLIMMER_HEAD_SOFTCAP_PARTIAL: &[u8] = spv!("glimmer_head_softcap_partial");
    pub const GLIMMER_HEAD_SOFTCAP_REDUCE: &[u8] = spv!("glimmer_head_softcap_reduce");
    pub const GLIMMER_HEAD_LOSS_STATS: &[u8] = spv!("glimmer_head_loss_stats");
    pub const GLIMMER_HEAD_STATS_PARTIAL: &[u8] = spv!("glimmer_head_stats_partial");
    pub const GLIMMER_HEAD_STATS_REDUCE: &[u8] = spv!("glimmer_head_stats_reduce");
    pub const GLIMMER_HEAD_LOSS_GRAD: &[u8] = spv!("glimmer_head_loss_grad");
    pub const GLIMMER_HEAD_GRAD_DENSE: &[u8] = spv!("glimmer_head_grad_dense");
    pub const GLIMMER_HEAD_GRAD_SPARSE: &[u8] = spv!("glimmer_head_grad_sparse");
    pub const GLIMMER_HEAD_CE_KL: &[u8] = spv!("glimmer_head_ce_kl");
    pub const GLIMMER_HEAD_TOPK: &[u8] = spv!("glimmer_head_topk");
    pub const GLIMMER_ATTN_FWD: &[u8] = spv!("glimmer_attn_fwd");
    pub const GLIMMER_ATTN_BWD_DQ: &[u8] = spv!("glimmer_attn_bwd_dq");
    pub const GLIMMER_ATTN_BWD_DKV: &[u8] = spv!("glimmer_attn_bwd_dkv");
    pub const GLIMMER_F32_MM: &[u8] = spv!("glimmer_f32_mm");
    pub const GLIMMER_F32_MM_SKINNY: &[u8] = spv!("glimmer_f32_mm_skinny");
    pub const GLIMMER_ADAMW: &[u8] = spv!("glimmer_adamw");
    pub const GLIMMER_SUM_SQ: &[u8] = spv!("glimmer_sum_sq");
    pub const GLIMMER_ADAFACTOR_ROW_STATS: &[u8] = spv!("glimmer_adafactor_row_stats");
    pub const GLIMMER_ADAFACTOR_COL_STATS: &[u8] = spv!("glimmer_adafactor_col_stats");
    pub const GLIMMER_ADAFACTOR_FACTORS: &[u8] = spv!("glimmer_adafactor_factors");
    pub const GLIMMER_ADAFACTOR_URMS: &[u8] = spv!("glimmer_adafactor_urms");
    pub const GLIMMER_ADAFACTOR_CLIP: &[u8] = spv!("glimmer_adafactor_clip");
    pub const GLIMMER_ADAFACTOR_STEP_BF16: &[u8] = spv!("glimmer_adafactor_step_bf16");
}

/// The one device (P4's `Gpu`), opened once, with M2's buffers, pipelines and recorder on it.
pub struct Vk {
    pub gpu: Gpu,
}

impl std::ops::Deref for Vk {
    type Target = Gpu;
    fn deref(&self) -> &Gpu {
        &self.gpu
    }
}

/// A host-visible, coherent storage buffer with its own memory; freed when dropped.
pub struct Buf {
    pub buf: vk::Buffer,
    mem: vk::DeviceMemory,
    ptr: *mut u8,
    pub size: u64,
    device: ash::Device,
}

impl Drop for Buf {
    fn drop(&mut self) {
        unsafe {
            self.device.unmap_memory(self.mem);
            self.device.destroy_buffer(self.buf, None);
            self.device.free_memory(self.mem, None);
        }
    }
}

/// Attempts `land` makes before it refuses: the first write and three more.
pub const LAND_ATTEMPTS: usize = 4;

/// One home for a host write into mapped device memory that must be held (the layer_norm' tear's root:
/// host writes into fresh GTT pages vanished under memory pressure before any dispatch). `put(attempt)` writes, `back` reads what the
/// memory now holds as a reader will see it; a read-back that differs from `want` by a single byte is written again, up to
/// LAND_ATTEMPTS in all, then refused by name: "`what`: N bytes did not land in four attempts". `Buf::write` and the device tape's
/// persistent uploads (`VkDevice::upload`, `upload_words`) all compose it.
pub fn land(what: &str, want: &[u8], mut put: impl FnMut(usize), mut back: impl FnMut() -> Result<Vec<u8>, String>) -> Result<(), String> {
    for attempt in 0..LAND_ATTEMPTS {
        put(attempt);
        std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
        let got = back()?;
        if got == want {
            if attempt > 0 {
                eprintln!("{what} landed on attempt {}", attempt + 1);
            }
            return Ok(());
        }
        let off = got.iter().zip(want).filter(|(a, b)| a != b).count() + got.len().abs_diff(want.len());
        // the line names its shape, so a canary's ledger can root it (write-verify diagnostics): the first byte off and its page, whether
        // the loss starts on a page boundary, how many of the off bytes read zero, and the thread (libtest names it by its test)
        let first = got.iter().zip(want).position(|(a, b)| a != b).unwrap_or(got.len().min(want.len()));
        let zeros = got.iter().zip(want).filter(|(a, b)| a != b && **a == 0).count();
        eprintln!(
            "{what} read back {off} of {} bytes off (attempt {}; first off byte {first}, page {}, page-aligned {}; zeros {zeros}; thread {}): written again",
            want.len(),
            attempt + 1,
            first / 4096,
            if first % 4096 == 0 { "yes" } else { "no" },
            std::thread::current().name().unwrap_or("?")
        );
    }
    Err(format!("{what}: {} bytes did not land in {LAND_ATTEMPTS} attempts (the mapped pages lose what the host writes)", want.len()))
}

/// `n` bytes at `ptr` as the memory holds them now: the pointer passes through `black_box`, so the compiler cannot answer the read
/// from the bytes it just wrote there (a read-back it forwarded would pass a lost write).
///
/// # Safety
/// `ptr` is valid for reads of `n` bytes.
pub unsafe fn read_back(ptr: *const u8, n: usize) -> Vec<u8> {
    let p = std::hint::black_box(ptr);
    let mut v = vec![0u8; n];
    unsafe { std::ptr::copy_nonoverlapping(p, v.as_mut_ptr(), n) };
    v
}

/// The M2 helper's memory type, never chosen silently (red on regression): the BAR (DEVICE_LOCAL | HOST_VISIBLE | HOST_COHERENT), the
/// layer_norm' tear's root heal; GTT (HOST_VISIBLE | HOST_COHERENT) only when INCUBATOR_VK_M2_MEM=gtt names it, said on stderr; a
/// device with no BAR type is refused by name. Returns the type and the line to say, if any.
pub fn m2_residency(word: Option<&str>, bar: Option<u32>, gtt: Option<u32>) -> Result<(u32, Option<String>), String> {
    match word {
        Some("gtt") => gtt
            .map(|t| (t, Some(format!("vk::Buf: INCUBATOR_VK_M2_MEM=gtt: the M2 helper on GTT (memory type {t}) by word, not the BAR"))))
            .ok_or_else(|| "vk::Buf: INCUBATOR_VK_M2_MEM=gtt, but the device has no HOST_VISIBLE | HOST_COHERENT memory".to_string()),
        None | Some("bar") => bar.map(|t| (t, None)).ok_or_else(|| {
            "vk::Buf: the device has no DEVICE_LOCAL | HOST_VISIBLE | HOST_COHERENT memory for the M2 helper; its writes are not \
             trusted in GTT, so it is refused: INCUBATOR_VK_M2_MEM=gtt names the fallback"
                .to_string()
        }),
        Some(other) => Err(format!("vk::Buf: INCUBATOR_VK_M2_MEM={other} is not a residency (bar or gtt)")),
    }
}

impl Buf {
    /// The host's bytes into the mapped buffer, held by `land`: a write that did not land (the layer_norm' tear's root: zero pages
    /// under memory pressure) is written again, and then refused by name, never handed to a dispatch as a wrong number.
    pub fn write<T: Copy>(&self, data: &[T]) {
        let n = std::mem::size_of_val(data);
        assert!(n as u64 <= self.size, "write past the buffer");
        let src = unsafe { std::slice::from_raw_parts(data.as_ptr() as *const u8, n) };
        let put = |_: usize| unsafe { std::ptr::copy_nonoverlapping(src.as_ptr(), self.ptr, n) };
        if let Err(e) = land(&format!("vk::Buf: a host write of {n} bytes"), src, put, || Ok(unsafe { read_back(self.ptr, n) })) {
            panic!("{e}");
        }
    }
    pub fn read_f32(&self, n: usize) -> Vec<f32> {
        assert!((n * 4) as u64 <= self.size);
        let mut v = vec![0f32; n];
        unsafe { std::ptr::copy_nonoverlapping(self.ptr, v.as_mut_ptr() as *mut u8, n * 4) };
        v
    }
    pub fn read_u32(&self, n: usize) -> Vec<u32> {
        assert!((n * 4) as u64 <= self.size);
        let mut v = vec![0u32; n];
        unsafe { std::ptr::copy_nonoverlapping(self.ptr, v.as_mut_ptr() as *mut u8, n * 4) };
        v
    }
    pub fn zero(&self) {
        unsafe { std::ptr::write_bytes(self.ptr, 0, self.size as usize) };
    }
}

/// An M2 pipeline is P4's `Kernel`: one pipeline maker for the kernels and ours.
pub type Pipe<'g> = Kernel<'g>;

/// One recorded dispatch: a pipeline, its buffers in binding order, its push constants and its workgroup counts.
pub struct Dispatch<'a> {
    pub pipe: &'a Pipe<'a>,
    pub bufs: Vec<&'a Buf>,
    pub push: Vec<u8>,
    pub groups: [u32; 3],
}

/// Push constants as the shader's std430 block reads them: a list of 4-byte words.
#[derive(Default, Clone)]
pub struct Push(pub Vec<u8>);
impl Push {
    pub fn u(mut self, v: u32) -> Self {
        self.0.extend_from_slice(&v.to_le_bytes());
        self
    }
    pub fn f(mut self, v: f32) -> Self {
        self.0.extend_from_slice(&v.to_le_bytes());
        self
    }
}

/// Why a Vulkan read did not run. A test that meets it prints `SKIPPED: <why>` and runs nothing: it is never read as a
/// pass (the summary line counts it as one, the SKIPPED line says it was not).
#[derive(Debug)]
pub struct Skip(pub String);

impl Skip {
    /// prints the plain SKIPPED line for `test`
    pub fn say(&self, test: &str) {
        println!("SKIPPED: {test}: {}", self.0);
    }
}

/// The device for a test, or `None` after saying SKIPPED.
pub fn test_device(test: &str) -> Option<Vk> {
    match Vk::for_test() {
        Ok(v) => {
            println!("{test}: device {}", v.name);
            Some(v)
        }
        Err(s) => {
            s.say(test);
            None
        }
    }
}

impl Vk {
    /// The one device, opened by P4's door (INCUBATOR_VK_LOADER, INCUBATOR_VK_DEVICE).
    pub fn new() -> Result<Vk, String> {
        Gpu::open().map(|gpu| Vk { gpu })
    }

    pub fn for_test() -> Result<Vk, Skip> {
        match std::env::var("INCUBATOR_VK").ok().as_deref() {
            Some("1") => Ok(Vk::new().unwrap_or_else(|e| panic!("INCUBATOR_VK=1 asked for a device: {e}"))),
            Some("0") => Err(Skip("INCUBATOR_VK=0".into())),
            _ => Vk::new().map_err(|e| Skip(format!("no Vulkan device opened ({e}); INCUBATOR_VK=1 makes that a failure"))),
        }
    }

    /// A host-visible, coherent storage buffer of `bytes` (at least 16).
    pub fn buffer(&self, bytes: u64) -> Buf {
        let size = bytes.max(16).next_multiple_of(16);
        let d = &self.gpu.device;
        unsafe {
            let bci = vk::BufferCreateInfo::default()
                .size(size)
                .usage(vk::BufferUsageFlags::STORAGE_BUFFER)
                .sharing_mode(vk::SharingMode::EXCLUSIVE);
            let buf = d.create_buffer(&bci, None).expect("create_buffer");
            let req = d.get_buffer_memory_requirements(buf);
            // the arena's residency rule (vk::arena): DEVICE_LOCAL | HOST_VISIBLE | HOST_COHERENT first (VRAM behind the BAR), host
            // memory (GTT) only where the device has none or it refuses. The layer_norm' tear's root:
            // host writes into a fresh GTT buffer of this helper read back as zero pages under memory pressure, before
            // any dispatch (the trace's "host x before the run 2128 off (zeros 2128)"), while the arena's BAR buffers held 738 of 738
            let host = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
            let alloc = |ti: u32| d.allocate_memory(&vk::MemoryAllocateInfo::default().allocation_size(req.size).memory_type_index(ti), None);
            let word = std::env::var("INCUBATOR_VK_M2_MEM").ok();
            let (ti, said) = m2_residency(
                word.as_deref(),
                self.gpu.memory_type(req.memory_type_bits, host | vk::MemoryPropertyFlags::DEVICE_LOCAL),
                self.gpu.memory_type(req.memory_type_bits, host),
            )
            .unwrap_or_else(|e| panic!("{e}"));
            if let Some(line) = said {
                eprintln!("{line}");
            }
            let mem = alloc(ti).unwrap_or_else(|e| {
                panic!("vk::Buf: allocating {size} bytes in memory type {ti} failed ({e}); the M2 helper never falls back to GTT unasked (INCUBATOR_VK_M2_MEM=gtt names it)")
            });
            d.bind_buffer_memory(buf, mem, 0).expect("bind");
            let ptr = d.map_memory(mem, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty()).expect("map") as *mut u8;
            Buf { buf, mem, ptr, size, device: d.clone() }
        }
    }

    pub fn buffer_from(&self, data: &[f32]) -> Buf {
        let b = self.buffer((data.len() * 4) as u64);
        b.write(data);
        b
    }

    /// A pipeline over `bindings` storage buffers with `push_bytes` of push constants and u32 spec constants 0..n, built
    /// by P4's `Kernel` (entry `main`, no required subgroup).
    pub fn pipe(&self, name: &str, spv: &[u8], bindings: u32, push_bytes: u32, spec: &[u32]) -> Pipe<'_> {
        assert!(spv.len().is_multiple_of(4), "{name}: SPIR-V is whole words");
        let spirv = spv.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        let spec = spec.iter().enumerate().map(|(i, v)| (i as u32, SpecValue::U32(*v))).collect();
        let ks = KernelSpec {
            name: name.into(),
            spirv,
            entry: "main".into(),
            bindings,
            push_size: push_bytes,
            spec,
            required_subgroup: 0,
            full_subgroups: false,
        };
        Kernel::new(&self.gpu, &ks).unwrap_or_else(|e| panic!("{e}"))
    }

    /// Records every dispatch in order, a full compute barrier between each, one submit, and waits for it. The results
    /// are host-visible after.
    pub fn run(&self, list: &[Dispatch]) {
        if list.is_empty() {
            return;
        }
        let d = &self.gpu.device;
        unsafe {
            let n: u32 = list.iter().map(|x| x.pipe.bindings).sum();
            let sizes = [vk::DescriptorPoolSize { ty: vk::DescriptorType::STORAGE_BUFFER, descriptor_count: n.max(1) }];
            let dpool = d
                .create_descriptor_pool(&vk::DescriptorPoolCreateInfo::default().max_sets(list.len() as u32).pool_sizes(&sizes), None)
                .map_err(vkerr("descriptor pool"))
                .unwrap();
            let mut sets = Vec::with_capacity(list.len());
            for x in list {
                assert_eq!(x.bufs.len() as u32, x.pipe.bindings, "{}: binding count", x.pipe.name);
                assert_eq!(x.push.len() as u32, x.pipe.push_size, "{}: push block", x.pipe.name);
                let dsls = [x.pipe.set_layout()];
                let ds = d
                    .allocate_descriptor_sets(&vk::DescriptorSetAllocateInfo::default().descriptor_pool(dpool).set_layouts(&dsls))
                    .unwrap()[0];
                let infos: Vec<[vk::DescriptorBufferInfo; 1]> =
                    x.bufs.iter().map(|b| [vk::DescriptorBufferInfo::default().buffer(b.buf).offset(0).range(vk::WHOLE_SIZE)]).collect();
                let writes: Vec<_> = infos
                    .iter()
                    .enumerate()
                    .map(|(bi, inf)| {
                        vk::WriteDescriptorSet::default()
                            .dst_set(ds)
                            .dst_binding(bi as u32)
                            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                            .buffer_info(inf)
                    })
                    .collect();
                d.update_descriptor_sets(&writes, &[]);
                sets.push(ds);
            }
            let rec = self.gpu.submit_once(|cb| {
                for (i, (x, ds)) in list.iter().zip(&sets).enumerate() {
                    if i > 0 {
                        let mb = [vk::MemoryBarrier::default()
                            .src_access_mask(vk::AccessFlags::SHADER_WRITE | vk::AccessFlags::SHADER_READ)
                            .dst_access_mask(vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE)];
                        d.cmd_pipeline_barrier(
                            cb,
                            vk::PipelineStageFlags::COMPUTE_SHADER,
                            vk::PipelineStageFlags::COMPUTE_SHADER,
                            vk::DependencyFlags::empty(),
                            &mb,
                            &[],
                            &[],
                        );
                    }
                    let (pipeline, layout) = x.pipe.bind_handles();
                    d.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, pipeline);
                    d.cmd_bind_descriptor_sets(cb, vk::PipelineBindPoint::COMPUTE, layout, 0, &[*ds], &[]);
                    if !x.push.is_empty() {
                        d.cmd_push_constants(cb, layout, vk::ShaderStageFlags::COMPUTE, 0, &x.push);
                    }
                    d.cmd_dispatch(cb, x.groups[0], x.groups[1], x.groups[2]);
                }
                let host = [vk::MemoryBarrier::default().src_access_mask(vk::AccessFlags::SHADER_WRITE).dst_access_mask(vk::AccessFlags::HOST_READ)];
                d.cmd_pipeline_barrier(
                    cb,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::PipelineStageFlags::HOST,
                    vk::DependencyFlags::empty(),
                    &host,
                    &[],
                    &[],
                );
            });
            d.destroy_descriptor_pool(dpool, None);
            rec.unwrap_or_else(|e| panic!("the device did not finish: {e}"));
        }
    }
}

/// `land` on host memory with a fault injected between the write and the read-back (no Vulkan device): the layer_norm' tear's
/// shape (a page of zeros where the host wrote) and a single flipped byte are both caught, written again, and refused by name.
#[cfg(test)]
mod m2_residency_tests {
    use super::m2_residency;

    #[test]
    fn m2_residency_never_falls_back_to_gtt_unasked() {
        assert_eq!(m2_residency(None, Some(3), Some(2)).unwrap(), (3, None), "the BAR by default, nothing said");
        assert_eq!(m2_residency(Some("bar"), Some(3), Some(2)).unwrap().0, 3);
        let e = m2_residency(None, None, Some(2)).unwrap_err();
        assert!(e.contains("no DEVICE_LOCAL") && e.contains("INCUBATOR_VK_M2_MEM=gtt"), "a device with no BAR is refused by name: {e}");
        let (t, said) = m2_residency(Some("gtt"), Some(3), Some(2)).unwrap();
        assert_eq!(t, 2);
        assert!(said.unwrap().contains("INCUBATOR_VK_M2_MEM=gtt"), "the word's choice is said");
        assert!(m2_residency(Some("gtt"), Some(3), None).is_err());
        assert!(m2_residency(Some("cached"), Some(3), Some(2)).unwrap_err().contains("not a residency"));
    }
}

#[cfg(test)]
mod land_tests {
    use super::{land, read_back, LAND_ATTEMPTS};
    use std::cell::{Cell, RefCell};

    /// The memory, its pointer (as a mapping's), and how many writes lose `page` (zeroed) or flip one byte after the copy.
    fn walk(lose: usize, flip: bool) -> (Result<(), String>, usize) {
        let want: Vec<u8> = (0..3 * 4096 + 100).map(|i| (i % 251) as u8 + 1).collect();
        let mem = RefCell::new(vec![0u8; want.len()]);
        let ptr = mem.borrow_mut().as_mut_ptr();
        let puts = Cell::new(0);
        let put = |attempt: usize| {
            puts.set(puts.get() + 1);
            unsafe { std::ptr::copy_nonoverlapping(want.as_ptr(), ptr, want.len()) };
            if attempt < lose {
                // the fault: after the host's copy, before any read, through the mapping's own pointer
                unsafe {
                    if flip {
                        *ptr.add(4096 + 7) ^= 0x01;
                    } else {
                        std::ptr::write_bytes(ptr.add(4096), 0, 4096);
                    }
                }
            }
        };
        let r = land("land test: a write", &want, put, || Ok(unsafe { read_back(ptr, want.len()) }));
        (r, puts.get())
    }

    #[test]
    fn a_held_write_lands_once() {
        assert_eq!(walk(0, false), (Ok(()), 1));
    }

    #[test]
    fn a_zeroed_page_is_caught_and_written_again() {
        assert_eq!(walk(1, false), (Ok(()), 2));
        assert_eq!(walk(LAND_ATTEMPTS - 1, false), (Ok(()), LAND_ATTEMPTS));
    }

    #[test]
    fn one_flipped_byte_is_caught() {
        assert_eq!(walk(2, true), (Ok(()), 3));
    }

    #[test]
    fn a_write_that_never_lands_is_refused_by_name() {
        let (r, puts) = walk(LAND_ATTEMPTS, false);
        assert_eq!(puts, LAND_ATTEMPTS);
        let e = r.unwrap_err();
        assert!(e.starts_with("land test: a write: 12388 bytes did not land in 4 attempts"), "{e}");
    }

    #[test]
    fn a_read_back_that_fails_is_its_own_refusal() {
        let r = land("land test", &[1, 2, 3], |_| {}, || Err("the staging copy failed".to_string()));
        assert_eq!(r, Err("the staging copy failed".to_string()));
    }
}
