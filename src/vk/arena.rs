// SPDX-License-Identifier: Apache-2.0

//! Device buffers drawn from one block, every life kept by `core::Arena` (I1: "the trainer owns every buffer's life").
//!
//! The core arena is the accounting of record: a buffer is allocated and freed there by name, its bytes counted, the
//! peak tracked. This module is its Vulkan backing: one `VkDeviceMemory` block sized before the step, mapped for its
//! whole life, buffers placed in it by a bump plan. Where the block lives is the residency plan (`residency`, pure): on
//! gpu-host it is heap 1, RADV's DEVICE_LOCAL heap (89,478,488,064 B), through a DEVICE_LOCAL | HOST_VISIBLE |
//! HOST_COHERENT memory type, so it is VRAM and counted in the card's mem_info_vram_used; GTT (the host heap, not
//! device-local) is read as the overflow, never as where the arena lives. The Mac's unified memory is one device-local
//! host-visible heap. A plan is sized against that heap's size. `free`
//! destroys a buffer's handle and frees its name; the space comes back only at `reset`, which refuses while any buffer
//! is live. A plan over a limit is refused when it is made, never discovered by an OOM: past the
//! heap, past the driver's largest allocation, or a buffer past maxStorageBufferRange (RADV's per-buffer ceiling, risk 3).

use super::device::{vkerr, Gpu, VkRes};
use crate::core::{Arena, BufId, Life};
use ash::vk;

/// Where buffers sit in the block, kept apart from the device so it is proven without one.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BumpPlan {
    pub capacity: u64,
    pub top: u64,
    pub high_water: u64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PlanError {
    Full { want: u64, align: u64, top: u64, capacity: u64 },
    BadAlign(u64),
}

impl std::fmt::Display for PlanError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            PlanError::Full { want, align, top, capacity } => {
                write!(f, "block full: {want} bytes (align {align}) at top {top} of {capacity}; size the plan before the step")
            }
            PlanError::BadAlign(a) => write!(f, "alignment {a} is not a power of two"),
        }
    }
}

impl BumpPlan {
    pub fn new(capacity: u64) -> Self {
        BumpPlan { capacity, top: 0, high_water: 0 }
    }

    /// Take `size` bytes at `align`; returns the offset. A refused take leaves the plan as it was.
    pub fn take(&mut self, size: u64, align: u64) -> Result<u64, PlanError> {
        if align == 0 || !align.is_power_of_two() {
            return Err(PlanError::BadAlign(align));
        }
        let off = self.top.div_ceil(align) * align;
        let Some(end) = off.checked_add(size).filter(|e| *e <= self.capacity) else {
            return Err(PlanError::Full { want: size, align, top: self.top, capacity: self.capacity });
        };
        self.top = end;
        self.high_water = self.high_water.max(end);
        Ok(off)
    }

    pub fn reset(&mut self) {
        self.top = 0;
    }
}

/// Where an arena's block lives: the memory type it is drawn from, that type's heap, and the overflow the witness reads
/// beside it. Made by `residency`, a pure fn of the device's memory table.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Residency {
    pub memory_type: u32,
    pub heap: u32,
    pub heap_size: u64,
    /// The heap is DEVICE_LOCAL: VRAM (on gpu-host, counted in mem_info_vram_used).
    pub vram: bool,
    /// The first heap that is not device-local, as (index, size): GTT on gpu-host, read as the overflow.
    pub overflow: Option<(u32, u64)>,
}

impl Residency {
    /// The words a witness prints: "heap 1 VRAM (...); GTT read as the overflow: heap 0 (... B)".
    pub fn describe(&self) -> String {
        let place = if self.vram { "VRAM" } else { "host memory (not device-local)" };
        let over = match self.overflow {
            Some((h, size)) => format!("GTT read as the overflow: heap {h} ({size} B, not device-local)"),
            None => "no heap that is not device-local: GTT has no Vulkan heap of its own here, read from sysfs as the overflow".into(),
        };
        format!("heap {} {place} ({} B, memory type {}); {over}", self.heap, self.heap_size, self.memory_type)
    }
}

/// The residency plan: the first memory type a storage buffer may use (`type_bits`) that is DEVICE_LOCAL | HOST_VISIBLE
/// | HOST_COHERENT (VRAM the host maps: gpu-host's heap 1), else the first HOST_VISIBLE | HOST_COHERENT one; refused when
/// neither exists. Pure, so gpu-host's table is a test.
pub fn residency(types: &[vk::MemoryType], heaps: &[vk::MemoryHeap], type_bits: u32) -> Result<Residency, String> {
    let uma = vk::MemoryPropertyFlags::DEVICE_LOCAL | vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
    let host = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
    let pick = |want: vk::MemoryPropertyFlags| {
        (0..types.len() as u32).find(|&t| t < 32 && type_bits & (1 << t) != 0 && types[t as usize].property_flags.contains(want))
    };
    let memory_type = pick(uma).or_else(|| pick(host)).ok_or("no host-visible coherent memory type for storage buffers")?;
    let heap = types[memory_type as usize].heap_index;
    let h = heaps.get(heap as usize).ok_or_else(|| format!("memory type {memory_type} names heap {heap}, past the {} heaps", heaps.len()))?;
    let overflow = heaps
        .iter()
        .enumerate()
        .find(|(_, h)| !h.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL))
        .map(|(i, h)| (i as u32, h.size));
    Ok(Residency { memory_type, heap, heap_size: h.size, vram: h.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL), overflow })
}

/// A staging block's residency: the first HOST_VISIBLE | HOST_COHERENT | HOST_CACHED type a storage buffer may use. A
/// discrete card's host-mapped VRAM (the discrete GPU's type 0x7, full ReBAR) is uncached for the host: a read of it crosses the bus a
/// word at a time (28 MB of its route grads took ~1.6 s). A copy into cached host memory is one DMA, then a cached read.
pub fn residency_cached(types: &[vk::MemoryType], heaps: &[vk::MemoryHeap], type_bits: u32) -> Result<Residency, String> {
    let want = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT | vk::MemoryPropertyFlags::HOST_CACHED;
    let memory_type = (0..types.len() as u32)
        .find(|&t| t < 32 && type_bits & (1 << t) != 0 && types[t as usize].property_flags.contains(want))
        .ok_or("no host-cached coherent memory type for a staging buffer")?;
    let heap = types[memory_type as usize].heap_index;
    let h = heaps.get(heap as usize).ok_or_else(|| format!("memory type {memory_type} names heap {heap}, past the {} heaps", heaps.len()))?;
    Ok(Residency { memory_type, heap, heap_size: h.size, vram: h.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL), overflow: None })
}

thread_local! {
    static HOST_COPIES: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

/// Every host copy of a buffer's bytes this thread made through a mapped arena (`write_bytes`, `read_bytes`: the only two),
/// counted. vk::devtape reads it around its map (HostTouches): a host path in a forward or backward, by any route, moves it.
pub fn host_copies() -> u64 {
    HOST_COPIES.with(|c| c.get())
}

fn host_copied() {
    HOST_COPIES.with(|c| c.set(c.get() + 1));
}

/// A buffer placed in a block. It holds no life of its own: the arena that made it frees it, by its id. A clone is a view of the
/// same buffer (the device tape holds views while it dispatches); the arena frees an id once and refuses it after.
#[derive(Debug, Clone)]
pub struct DeviceBuffer {
    pub id: BufId,
    pub buffer: vk::Buffer,
    pub slab: usize,
    pub offset: u64,
    pub size: u64,
    arena: u64,
}

struct Slab {
    memory: vk::DeviceMemory,
    mapped: *mut u8,
    plan: BumpPlan,
    large: bool,
}

pub struct DeviceArena<'g> {
    gpu: &'g Gpu,
    pub label: String,
    slabs: Vec<Slab>,
    slab_cap: u64,
    seg_threshold: u64,
    active_slab: usize,
    committed: u64,
    /// Freed `(slab, offset, len)` spans available for reuse before bumping slabs (sorted, coalesced).
    free_spans: Vec<(usize, u64, u64)>,
    pub memory_type: u32,
    /// Where the block lives (heap 1 VRAM on gpu-host), and the overflow read beside it.
    pub residency: Residency,
    /// Aggregate capacity, current top and high-water across all slabs.
    pub plan: BumpPlan,
    /// The accounting of record: every buffer's name, bytes and life.
    pub accounts: Arena,
    handles: LiveHandleIndex,
    id: u64,
}

/// Live Vulkan buffer handles owned by one `DeviceArena`, keeping an O(1) `vk::Buffer` membership
/// index strictly synchronized with `BufId -> (vk::Buffer, slab, offset, req_size)`.
#[derive(Default)]
struct LiveHandleIndex {
    by_id: std::collections::BTreeMap<BufId, (vk::Buffer, usize, u64, u64)>,
    live_vk: std::collections::HashSet<vk::Buffer>,
}

impl LiveHandleIndex {
    fn insert(&mut self, id: BufId, buffer: vk::Buffer, slab: usize, offset: u64, req_size: u64) {
        if let Some((prev, _, _, _)) = self.by_id.insert(id, (buffer, slab, offset, req_size)) {
            self.live_vk.remove(&prev);
        }
        self.live_vk.insert(buffer);
    }

    fn remove(&mut self, id: &BufId) -> Option<(vk::Buffer, usize, u64, u64)> {
        let entry = self.by_id.remove(id)?;
        self.live_vk.remove(&entry.0);
        Some(entry)
    }

    fn contains_id(&self, id: &BufId) -> bool {
        self.by_id.contains_key(id)
    }

    fn contains_vk(&self, buf: vk::Buffer) -> bool {
        buf != vk::Buffer::null() && self.live_vk.contains(&buf)
    }

    fn is_empty(&self) -> bool {
        self.by_id.is_empty()
    }

    fn len(&self) -> usize {
        self.by_id.len()
    }

    fn drain_all(&mut self) -> std::collections::BTreeMap<BufId, (vk::Buffer, usize, u64, u64)> {
        self.live_vk.clear();
        std::mem::take(&mut self.by_id)
    }
}

static ARENA_IDS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);

impl<'g> DeviceArena<'g> {
    /// One block (or a chain of slabs, each within the driver's largest allocation) of `capacity` bytes where the
    /// residency plan puts it (heap 1 VRAM on gpu-host), sized against that heap.
    pub fn new(gpu: &'g Gpu, label: &str, capacity: u64) -> VkRes<Self> {
        Self::new_in(gpu, label, capacity, residency)
    }

    /// One block of `capacity` bytes in host-cached memory: the staging a read of host-uncached VRAM is copied through.
    pub fn new_host_cached(gpu: &'g Gpu, label: &str, capacity: u64) -> VkRes<Self> {
        Self::new_in(gpu, label, capacity, residency_cached)
    }

    /// The block's memory type is HOST_CACHED: a host read of it is a cached read.
    pub fn host_cached(&self) -> bool {
        self.gpu.memory.memory_types[self.memory_type as usize].property_flags.contains(vk::MemoryPropertyFlags::HOST_CACHED)
    }

    /// Total bytes committed across Vulkan slabs so far, and number of live slabs.
    pub fn slabs_committed(&self) -> (usize, u64) {
        (self.slabs.len(), self.committed)
    }

    fn alloc_slab(gpu: &'g Gpu, memory_type: u32, bytes: u64, large: bool) -> VkRes<Slab> {
        let ai = vk::MemoryAllocateInfo::default().allocation_size(bytes).memory_type_index(memory_type);
        let memory = unsafe { gpu.device.allocate_memory(&ai, None) }.map_err(vkerr("allocate arena"))?;
        let mapped = match unsafe { gpu.device.map_memory(memory, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty()) } {
            Ok(p) => p as *mut u8,
            Err(e) => {
                unsafe { gpu.device.free_memory(memory, None) };
                return Err(format!("map arena: {e:?}"));
            }
        };
        Ok(Slab { memory, mapped, plan: BumpPlan::new(bytes), large })
    }

    fn new_in(
        gpu: &'g Gpu,
        label: &str,
        capacity: u64,
        plan: fn(&[vk::MemoryType], &[vk::MemoryHeap], u32) -> Result<Residency, String>,
    ) -> VkRes<Self> {
        let max_slab = if gpu.max_memory_allocation > 0 {
            (gpu.max_memory_allocation & !4095).max(4096)
        } else {
            capacity
        };
        let slab_cap = capacity.min(max_slab);
        // Segregate >= 64 MiB transient buffers into dedicated slabs on multi-slab arenas so long-lived
        // small tensors (< 64 MiB, e.g. outer layer outputs/grads) never Swiss-cheese large attention slabs.
        let seg_threshold = if capacity >= slab_cap.saturating_mul(2) && slab_cap >= (128 << 20) {
            64 << 20
        } else {
            u64::MAX
        };
        Self::new_in_with_slab_cap(gpu, label, capacity, slab_cap, seg_threshold, plan)
    }

    fn new_in_with_slab_cap(
        gpu: &'g Gpu,
        label: &str,
        capacity: u64,
        slab_cap: u64,
        seg_threshold: u64,
        plan: fn(&[vk::MemoryType], &[vk::MemoryHeap], u32) -> Result<Residency, String>,
    ) -> VkRes<Self> {
        // Ask a probe buffer which types a storage buffer may live in.
        let bits = {
            let probe = Self::make_buffer(gpu, 256)?;
            let r = unsafe { gpu.device.get_buffer_memory_requirements(probe) };
            unsafe { gpu.device.destroy_buffer(probe, None) };
            r.memory_type_bits
        };
        let m = &gpu.memory;
        let residency = plan(&m.memory_types[..m.memory_type_count as usize], &m.memory_heaps[..m.memory_heap_count as usize], bits)?;
        let (memory_type, heap, heap_size) = (residency.memory_type, residency.heap, residency.heap_size);
        if capacity > heap_size {
            return Err(format!("arena {label}: {capacity} bytes is past heap {heap} ({heap_size} bytes)"));
        }
        if gpu.max_memory_allocation > 0 && slab_cap > gpu.max_memory_allocation {
            return Err(format!("arena {label}: slab {slab_cap} bytes is past the driver's largest allocation ({})", gpu.max_memory_allocation));
        }
        let first = Self::alloc_slab(gpu, memory_type, slab_cap, false)?;
        Ok(DeviceArena {
            gpu,
            label: label.into(),
            slabs: vec![first],
            slab_cap,
            seg_threshold,
            active_slab: 0,
            committed: slab_cap,
            free_spans: Vec::new(),
            memory_type,
            residency,
            plan: BumpPlan::new(capacity),
            accounts: Arena::new(),
            handles: LiveHandleIndex::default(),
            id: ARENA_IDS.fetch_add(1, std::sync::atomic::Ordering::Relaxed),
        })
    }

    fn make_buffer(gpu: &Gpu, size: u64) -> VkRes<vk::Buffer> {
        let usage = vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST;
        let ci = vk::BufferCreateInfo::default().size(size).usage(usage).sharing_mode(vk::SharingMode::EXCLUSIVE);
        unsafe { gpu.device.create_buffer(&ci, None) }.map_err(vkerr("create buffer"))
    }

    fn insert_free_span(&mut self, slab: usize, offset: u64, len: u64) {
        if len == 0 {
            return;
        }
        let pos = self.free_spans.partition_point(|&(s, o, _)| (s, o) < (slab, offset));
        self.free_spans.insert(pos, (slab, offset, len));
        // Coalesce with next span
        if pos + 1 < self.free_spans.len() {
            let (s0, o0, l0) = self.free_spans[pos];
            let (s1, o1, l1) = self.free_spans[pos + 1];
            if s0 == s1 && o0 + l0 == o1 {
                self.free_spans[pos] = (s0, o0, l0 + l1);
                self.free_spans.remove(pos + 1);
            }
        }
        // Coalesce with previous span
        if pos > 0 {
            let (s0, o0, l0) = self.free_spans[pos - 1];
            let (s1, o1, l1) = self.free_spans[pos];
            if s0 == s1 && o0 + l0 == o1 {
                self.free_spans[pos - 1] = (s0, o0, l0 + l1);
                self.free_spans.remove(pos);
            }
        }
    }

    /// Best-fit aligned sub-range from `free_spans` matching slab class `want_large`.
    fn take_free_span(&mut self, req_size: u64, align: u64, want_large: bool) -> Option<(usize, u64)> {
        let mut best: Option<(usize, u64, u64)> = None; // (vec_idx, waste, aligned_off)
        for (i, &(slab, off, len)) in self.free_spans.iter().enumerate() {
            if self.slabs[slab].large != want_large {
                continue;
            }
            let aligned = off.div_ceil(align) * align;
            let end = aligned.checked_add(req_size)?;
            if end <= off + len {
                let waste = len - req_size;
                if best.is_none_or(|(_, bw, _)| waste < bw) {
                    best = Some((i, waste, aligned));
                    if waste == 0 {
                        break;
                    }
                }
            }
        }
        let (idx, _, aligned) = best?;
        let (slab, off, len) = self.free_spans.remove(idx);
        let head = aligned - off;
        let tail_off = aligned + req_size;
        let tail = (off + len) - tail_off;
        if head > 0 {
            self.insert_free_span(slab, off, head);
        }
        if tail > 0 {
            self.insert_free_span(slab, tail_off, tail);
        }
        Some((slab, aligned))
    }

    /// A storage buffer of `size` bytes named `name` in the accounts, placed in a recycled freed span or a slab of its
    /// size class (growing by a new slab up to `plan.capacity` when needed).
    pub fn alloc(&mut self, name: &str, size: u64, life: Life) -> VkRes<DeviceBuffer> {
        let range = self.gpu.limits().max_storage_buffer_range as u64;
        if size > range {
            return Err(format!("{}: {name}: a {size}-byte buffer is past maxStorageBufferRange ({range}); split it", self.label));
        }
        if self.accounts.id_of(name).is_some() {
            return Err(format!("{}: {name} is already live (a buffer has one name for its whole life)", self.label));
        }
        let size = size.max(4);
        let buffer = Self::make_buffer(self.gpu, size)?;
        let req = unsafe { self.gpu.device.get_buffer_memory_requirements(buffer) };
        let destroy = |gpu: &Gpu| unsafe { gpu.device.destroy_buffer(buffer, None) };
        if req.size > self.slab_cap {
            destroy(self.gpu);
            return Err(format!("{}: {name}: a {}-byte buffer exceeds slab cap ({})", self.label, req.size, self.slab_cap));
        }
        if req.memory_type_bits & (1 << self.memory_type) == 0 {
            destroy(self.gpu);
            return Err(format!("{}: {name} cannot live in memory type {}", self.label, self.memory_type));
        }
        let align = req.alignment.max(self.gpu.limits().min_storage_buffer_offset_alignment).max(4);
        let want_large = req.size >= self.seg_threshold;
        let (slab_idx, prev_top, offset, from_free) = if let Some((s_idx, off)) = self.take_free_span(req.size, align, want_large) {
            (s_idx, self.slabs[s_idx].plan.top, off, true)
        } else {
            let mut placed = None;
            for idx in 0..self.slabs.len() {
                if self.slabs[idx].large != want_large {
                    continue;
                }
                let top = self.slabs[idx].plan.top;
                match self.slabs[idx].plan.take(req.size, align) {
                    Ok(off) => {
                        self.active_slab = idx;
                        placed = Some((idx, top, off, false));
                        break;
                    }
                    Err(PlanError::Full { .. }) => continue,
                    Err(e) => {
                        destroy(self.gpu);
                        return Err(format!("{}: {name}: {e}", self.label));
                    }
                }
            }
            match placed {
                Some(p) => p,
                None => {
                    let rem = self.plan.capacity.saturating_sub(self.committed);
                    if rem < req.size {
                        destroy(self.gpu);
                        let free_b: u64 = self.free_spans.iter().map(|s| s.2).sum();
                        return Err(format!(
                            "{}: {name}: block full: {} bytes (align {align}, large={want_large}) at {} of {} across {} slabs (live={}, free_spans={}); size the plan before the step",
                            self.label, req.size, self.plan.top, self.plan.capacity, self.slabs.len(), self.accounts.live_bytes(), free_b
                        ));
                    }
                    let next_bytes = rem.min(self.slab_cap);
                    let mut slab = match Self::alloc_slab(self.gpu, self.memory_type, next_bytes, want_large) {
                        Ok(s) => s,
                        Err(e) => {
                            destroy(self.gpu);
                            return Err(format!("{}: {name}: {e}", self.label));
                        }
                    };
                    let off = match slab.plan.take(req.size, align) {
                        Ok(o) => o,
                        Err(e) => {
                            unsafe {
                                self.gpu.device.unmap_memory(slab.memory);
                                self.gpu.device.free_memory(slab.memory, None);
                            }
                            destroy(self.gpu);
                            return Err(format!("{}: {name}: {e}", self.label));
                        }
                    };
                    let idx = self.slabs.len();
                    self.slabs.push(slab);
                    self.committed += next_bytes;
                    self.active_slab = idx;
                    (idx, 0, off, false)
                }
            }
        };
        let rollback = |this: &mut Self| {
            if from_free {
                this.insert_free_span(slab_idx, offset, req.size);
            } else {
                this.slabs[slab_idx].plan.top = prev_top;
            }
        };
        if let Err(e) = unsafe { self.gpu.device.bind_buffer_memory(buffer, self.slabs[slab_idx].memory, offset) } {
            rollback(self);
            destroy(self.gpu);
            return Err(format!("{}: bind {name}: {e:?}", self.label));
        }
        let id = match self.accounts.alloc(name, req.size as usize, life) {
            Ok(id) => id,
            Err(e) => {
                rollback(self);
                destroy(self.gpu);
                return Err(format!("{}: {e}", self.label));
            }
        };
        self.plan.top = self.slabs.iter().map(|s| s.plan.top).sum();
        self.plan.high_water = self.plan.high_water.max(self.plan.top);
        self.handles.insert(id, buffer, slab_idx, offset, req.size);
        Ok(DeviceBuffer { id, buffer, slab: slab_idx, offset, size, arena: self.id })
    }

    /// Return `true` iff `buf` is a live `vk::Buffer` currently owned by this arena.
    pub fn contains_vk_buffer(&self, buf: vk::Buffer) -> bool {
        self.handles.contains_vk(buf)
    }

    fn check(&self, b: &DeviceBuffer) {
        assert_eq!(b.arena, self.id, "buffer from another arena");
        assert!(self.handles.contains_id(&b.id), "buffer used after free");
    }

    pub fn write_bytes(&mut self, b: &DeviceBuffer, data: &[u8]) {
        host_copied();
        self.check(b);
        assert!(data.len() as u64 <= b.size, "write past the buffer");
        unsafe { std::ptr::copy_nonoverlapping(data.as_ptr(), self.slabs[b.slab].mapped.add(b.offset as usize), data.len()) };
    }

    pub fn read_bytes(&self, b: &DeviceBuffer, len: usize) -> Vec<u8> {
        host_copied();
        self.check(b);
        assert!(len as u64 <= b.size, "read past the buffer");
        let mut out = vec![0u8; len];
        unsafe { std::ptr::copy_nonoverlapping(self.slabs[b.slab].mapped.add(b.offset as usize), out.as_mut_ptr(), len) };
        out
    }

    pub fn read_f32(&self, b: &DeviceBuffer, n: usize) -> Vec<f32> {
        self.read_bytes(b, n * 4).chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect()
    }

    /// A step-lived buffer holding `bytes`, written.
    pub fn upload(&mut self, name: &str, bytes: &[u8]) -> VkRes<DeviceBuffer> {
        let b = self.alloc(name, bytes.len() as u64, Life::Step)?;
        self.write_bytes(&b, bytes);
        Ok(b)
    }

    /// Destroy a buffer's handle, free its name in the accounts, and return its span to the free list for immediate reuse.
    pub fn free(&mut self, b: DeviceBuffer) -> VkRes<()> {
        self.check(&b);
        if let Some((buf, slab, off, len)) = self.handles.remove(&b.id) {
            unsafe { self.gpu.device.destroy_buffer(buf, None) };
            self.insert_free_span(slab, off, len);
        }
        self.accounts.free(b.id).map(|_| ()).map_err(|e| format!("{}: {e}", self.label))
    }

    pub fn reset(&mut self) -> VkRes<()> {
        let live = self.accounts.live_count();
        if live > 0 {
            return Err(format!("{}: reset refused, {live} buffers still live ({:?}); free each first", self.label, self.accounts.live_names()));
        }
        for s in &mut self.slabs {
            s.plan.reset();
        }
        self.free_spans.clear();
        self.active_slab = 0;
        self.plan.reset();
        Ok(())
    }
}

impl Drop for DeviceArena<'_> {
    fn drop(&mut self) {
        if !self.handles.is_empty() {
            eprintln!(
                "incubator arena {}: {} buffers still live at drop ({:?}); freed here (free them where their life ends)",
                self.label,
                self.handles.len(),
                self.accounts.live_names()
            );
        }
        unsafe {
            let _ = self.gpu.device.device_wait_idle();
            for (_, (b, _, _, _)) in self.handles.drain_all() {
                self.gpu.device.destroy_buffer(b, None);
            }
            for s in std::mem::take(&mut self.slabs) {
                self.gpu.device.unmap_memory(s.memory);
                self.gpu.device.free_memory(s.memory, None);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bump_aligns_and_refuses_past_capacity() {
        let mut p = BumpPlan::new(1024);
        assert_eq!(p.take(10, 4), Ok(0));
        assert_eq!(p.take(10, 256), Ok(256));
        assert_eq!(p.top, 266);
        assert!(matches!(p.take(800, 16), Err(PlanError::Full { .. })));
        assert_eq!(p.top, 266, "a refused take leaves the plan whole");
        assert_eq!(p.take(10, 3), Err(PlanError::BadAlign(3)));
        assert_eq!(p.take(u64::MAX, 4).unwrap_err(), PlanError::Full { want: u64::MAX, align: 4, top: 266, capacity: 1024 });
        p.reset();
        assert_eq!((p.top, p.high_water), (0, 266));
    }

    fn ty(flags: vk::MemoryPropertyFlags, heap: u32) -> vk::MemoryType {
        vk::MemoryType { property_flags: flags, heap_index: heap }
    }

    /// The whole memory table of a 128 GB unified-memory APU (RADV, GFX1151), as its driver reports it: heap 0
    /// (44,739,239,936 B, not device-local: GTT), heap 1 (89,478,488,064 B, DEVICE_LOCAL), and its eleven types.
    fn uma_apu_128g_table() -> (Vec<vk::MemoryType>, Vec<vk::MemoryHeap>) {
        use vk::MemoryPropertyFlags as F;
        let (dl, hv, hc, amd) = (F::DEVICE_LOCAL, F::HOST_VISIBLE | F::HOST_COHERENT, F::HOST_CACHED, F::DEVICE_COHERENT_AMD | F::DEVICE_UNCACHED_AMD);
        (
            vec![
                ty(dl, 1),
                ty(dl, 1),
                ty(hv, 0),
                ty(dl | hv, 1),
                ty(dl | hv, 1),
                ty(hv | hc, 0),
                ty(hv | hc, 0),
                ty(dl | amd, 1),
                ty(hv | amd, 0),
                ty(dl | hv | amd, 1),
                ty(hv | hc | amd, 0),
            ],
            vec![
                vk::MemoryHeap { size: 44_739_239_936, flags: vk::MemoryHeapFlags::empty() },
                vk::MemoryHeap { size: 89_478_488_064, flags: vk::MemoryHeapFlags::DEVICE_LOCAL },
            ],
        )
    }

    #[test]
    fn residency_plan_reads_heap_1_vram_on_the_uma_apu_with_gtt_the_overflow() {
        let (types, heaps) = uma_apu_128g_table();
        // type 3, heap 1: where the arena lands on this table
        let r = residency(&types, &heaps, 0x7ff).unwrap();
        assert_eq!((r.memory_type, r.heap, r.heap_size, r.vram), (3, 1, 89_478_488_064, true));
        assert_eq!(r.overflow, Some((0, 44_739_239_936)));
        let d = r.describe();
        assert!(d.starts_with("heap 1 VRAM (89478488064 B, memory type 3)") && d.contains("GTT read as the overflow: heap 0 (44739239936 B"), "{d}");
        // a buffer that may not use a VRAM host-visible type falls to the host heap (GTT), and says so
        let r = residency(&types, &heaps, 0b0000_0110_0111).unwrap();
        assert_eq!((r.memory_type, r.heap, r.vram), (2, 0, false));
        assert!(r.describe().contains("not device-local"));
        assert!(residency(&types, &heaps, 0b0000_1000_0011).is_err(), "no host-visible type: refused");
    }

    #[test]
    fn live_handle_index_tracks_live_and_freed_vk_buffers() {
        use ash::vk::Handle;
        let mut idx = LiveHandleIndex::default();
        let b1 = vk::Buffer::from_raw(0x1000);
        let b2 = vk::Buffer::from_raw(0x2000);
        assert!(!idx.contains_vk(vk::Buffer::null()));
        assert!(!idx.contains_vk(b1));

        idx.insert(1, b1, 0, 0, 256);
        idx.insert(2, b2, 0, 256, 512);
        assert!(idx.contains_vk(b1));
        assert!(idx.contains_vk(b2));
        assert!(!idx.contains_vk(vk::Buffer::null()));
        assert_eq!(idx.len(), 2);

        let removed = idx.remove(&1).unwrap();
        assert_eq!(removed.0, b1);
        assert!(!idx.contains_vk(b1), "freed buffer must no longer report live");
        assert!(idx.contains_vk(b2), "remaining live buffer must stay live");

        let drained = idx.drain_all();
        assert_eq!(drained.len(), 1);
        assert!(idx.is_empty());
        assert!(!idx.contains_vk(b2));
    }

    #[test]
    #[ignore = "SKIPPED (not run): opens a Vulkan device; run with -- --include-ignored where one is present"]
    fn arena_accounts_every_buffer_by_name() {
        let gpu = Gpu::open().expect("asked to run, but the device did not open");
        let mut a = DeviceArena::new(&gpu, "accounts", 1 << 20).unwrap();
        let x = a.upload("x", &[1, 2, 3, 4, 5, 6, 7, 8]).unwrap();
        let w = a.alloc("w", 4096, Life::Persistent).unwrap();
        let (x_vk, w_vk) = (x.buffer, w.buffer);
        assert!(a.contains_vk_buffer(x_vk));
        assert!(a.contains_vk_buffer(w_vk));
        assert!(!a.contains_vk_buffer(vk::Buffer::null()));
        assert!(a.alloc("x", 4, Life::Step).is_err(), "a live name is refused");
        assert_eq!(a.accounts.live_count(), 2);
        assert!(a.accounts.step_live_bytes() >= 8);
        assert_eq!(a.read_bytes(&x, 8), vec![1, 2, 3, 4, 5, 6, 7, 8]);
        assert!(a.reset().is_err(), "reset refused while live");
        a.free(x).unwrap();
        assert!(!a.contains_vk_buffer(x_vk));
        assert!(a.contains_vk_buffer(w_vk));
        a.free(w).unwrap();
        assert!(!a.contains_vk_buffer(w_vk));
        assert_eq!((a.accounts.live_bytes(), a.accounts.step_live_bytes()), (0, 0));
        a.reset().unwrap();
        assert!(a.alloc("huge", 1 << 21, Life::Step).is_err(), "past the block is refused at the plan");
    }

    #[test]
    #[ignore = "SKIPPED (not run): opens a Vulkan device; run with -- --include-ignored where one is present"]
    fn arena_grows_across_slabs_and_reuses_on_reset() {
        let gpu = Gpu::open().expect("asked to run, but the device did not open");
        let mut a = DeviceArena::new_in_with_slab_cap(&gpu, "multi-slab", 256 << 10, 64 << 10, u64::MAX, residency).unwrap();
        assert_eq!(a.slabs_committed(), (1, 64 << 10));
        let b0 = a.upload("b0", &vec![0x11u8; 48 << 10]).unwrap();
        let b1 = a.upload("b1", &vec![0x22u8; 48 << 10]).unwrap();
        let b2 = a.upload("b2", &vec![0x33u8; 48 << 10]).unwrap();
        assert_eq!((b0.slab, b1.slab, b2.slab), (0, 1, 2));
        assert_eq!(a.slabs_committed(), (3, 192 << 10));
        assert_eq!(a.read_bytes(&b0, 4), vec![0x11; 4]);
        assert_eq!(a.read_bytes(&b1, 4), vec![0x22; 4]);
        assert_eq!(a.read_bytes(&b2, 4), vec![0x33; 4]);
        assert!(a.alloc("too_big_for_slab", 96 << 10, Life::Step).is_err());
        let b3 = a.upload("b3", &vec![0x44u8; 48 << 10]).unwrap();
        assert_eq!(b3.slab, 3);
        assert!(a.alloc("past_total", 48 << 10, Life::Step).is_err(), "past total capacity refused");
        for b in [b0, b1, b2, b3] {
            a.free(b).unwrap();
        }
        a.reset().unwrap();
        let r0 = a.upload("r0", &vec![0x55u8; 48 << 10]).unwrap();
        let r1 = a.upload("r1", &vec![0x66u8; 48 << 10]).unwrap();
        assert_eq!((r0.slab, r1.slab), (0, 1), "reset reuses already-allocated slabs");
        assert_eq!(a.slabs_committed().0, 4);
        assert_eq!(a.read_bytes(&r0, 4), vec![0x55; 4]);
        assert_eq!(a.read_bytes(&r1, 4), vec![0x66; 4]);
        a.free(r0).unwrap();
        a.free(r1).unwrap();
    }

    #[test]
    #[ignore = "SKIPPED (not run): opens a Vulkan device; run with -- --include-ignored where one is present"]
    fn arena_recycles_freed_step_spans_without_growing() {
        let gpu = Gpu::open().expect("asked to run, but the device did not open");
        let mut a = DeviceArena::new_in_with_slab_cap(&gpu, "recycle", 128 << 10, 64 << 10, u64::MAX, residency).unwrap();
        // Repeatedly allocate+free 48 KiB buffers across 10 iterations (480 KiB total > 128 KiB capacity)
        for i in 0..10u8 {
            let b = a.upload(&format!("iter_{i}"), &vec![i; 48 << 10]).unwrap();
            assert_eq!(a.read_bytes(&b, 4), vec![i; 4]);
            a.free(b).unwrap();
        }
        assert_eq!(a.slabs_committed(), (1, 64 << 10), "freed spans recycled in slab 0 without allocating slab 1");
    }

    #[test]
    #[ignore = "SKIPPED (not run): opens a Vulkan device; run with -- --include-ignored where one is present"]
    fn arena_segregates_large_and_small_slabs() {
        let gpu = Gpu::open().expect("asked to run, but the device did not open");
        let mut a = DeviceArena::new_in_with_slab_cap(&gpu, "seg", 128 << 10, 64 << 10, 32 << 10, residency).unwrap();
        let mut pinned_small = Vec::new();
        for i in 0..10u8 {
            let big = a.upload(&format!("big_{i}"), &vec![i; 48 << 10]).unwrap();
            assert_eq!(big.slab, 1, "large buffer lands in dedicated large slab");
            a.free(big).unwrap();
            let sm = a.upload(&format!("sm_{i}"), &vec![i; 4 << 10]).unwrap();
            assert_eq!(sm.slab, 0, "small long-lived buffer stays in small slab");
            pinned_small.push(sm);
        }
        assert_eq!(a.slabs_committed(), (2, 128 << 10), "zero Swiss-cheese fragmentation");
        for s in pinned_small {
            a.free(s).unwrap();
        }
    }
}
