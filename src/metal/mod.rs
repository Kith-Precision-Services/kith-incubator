//! Native Apple Metal compute backend for `kith-incubator` (macOS / Apple Silicon).
//!
//! Composes directly with `crate::core::Device` and `crate::slide::Device` so the autograd tape,
//! LoRA, AdamW, `LeanHead`, and layer-sliced expert streaming run natively on Apple Silicon
//! and Apple Silicon Macs with zero changes to `crate::vk` and zero extra Cargo dependencies.
//! Buffers use `MTLResourceStorageModeShared` (zero-copy unified memory).

use std::cell::RefCell;
use std::collections::{BTreeMap, HashMap};
use std::ffi::{CStr, CString};
use std::os::raw::{c_char, c_void};

use crate::core::op::mm_dims;
use crate::core::{numel, Arena, BufId, CoreError, DType, Device, Life, MaskKind, Op, Result, Tensor};
use crate::slide::{Device as SlideDevice, SlideError};

const MSL_SOURCE: &str = include_str!("shaders/incubator.metal");

#[repr(C)]
struct MtlCtx {
    _opaque: [u8; 0],
}

#[repr(C)]
struct MtlBuf {
    _opaque: [u8; 0],
}

#[repr(C)]
struct MtlBatch {
    _opaque: [u8; 0],
}

extern "C" {
    fn mtl_init(msl_source: *const c_char, err_buf: *mut c_char, err_cap: usize) -> *mut MtlCtx;
    fn mtl_destroy(ctx: *mut MtlCtx);
    fn mtl_device_name(ctx: *const MtlCtx, out: *mut c_char, cap: usize) -> usize;
    fn mtl_recommended_max_working_set(ctx: *const MtlCtx) -> u64;
    fn mtl_has_unified_memory(ctx: *const MtlCtx) -> i32;
    fn mtl_buf_alloc(ctx: *mut MtlCtx, bytes: usize) -> *mut MtlBuf;
    fn mtl_buf_ptr(buf: *mut MtlBuf) -> *mut c_void;
    fn mtl_buf_free(buf: *mut MtlBuf);
    fn mtl_batch_begin(ctx: *mut MtlCtx) -> *mut MtlBatch;
    fn mtl_batch_dispatch(
        ctx: *mut MtlCtx,
        batch: *mut MtlBatch,
        fn_name: *const c_char,
        bufs: *const *mut MtlBuf,
        nbufs: u32,
        push_data: *const c_void,
        push_bytes: u32,
        gx: u32,
        gy: u32,
        gz: u32,
        tx: u32,
        ty: u32,
        tz: u32,
        err_buf: *mut c_char,
        err_cap: usize,
    ) -> i32;
    fn mtl_batch_commit_wait(batch: *mut MtlBatch, err_buf: *mut c_char, err_cap: usize) -> i32;
    fn mtl_batch_abort(batch: *mut MtlBatch);
}

const MAX_BATCH_DISPATCHES: u32 = 1024;
const MAX_RETAINED_BYTES: usize = 256 * 1024 * 1024;
const MAX_POOL_BUF_BYTES: usize = 64 * 1024 * 1024;
const MAX_POOL_TOTAL_BYTES: usize = 512 * 1024 * 1024;

/// Round a reusable step buffer size up to a quarter-power-of-two size class so variable-length
/// sequences reuse the same pooled `MTLBuffer` allocations without OS kernel VM churn.
fn pool_size_class(bytes: usize) -> usize {
    let b = bytes.max(256);
    if b <= 4096 {
        return (b + 255) & !255;
    }
    let pow2 = 1usize << (usize::BITS - 1 - (b - 1).leading_zeros());
    let step = (pow2 >> 2).max(256);
    ((b + step - 1) / step) * step
}

fn err(m: impl Into<String>) -> CoreError {
    CoreError::Device(m.into())
}

struct OwnedBuf {
    raw: *mut MtlBuf,
    bytes: usize,
    alloc_bytes: usize,
    dtype: DType,
    reusable: bool,
}

struct BatchState {
    active: *mut MtlBatch,
    dispatches: u32,
    retained: Vec<OwnedBuf>,
    retained_bytes: usize,
}

impl BatchState {
    fn new() -> Self {
        Self { active: std::ptr::null_mut(), dispatches: 0, retained: Vec::new(), retained_bytes: 0 }
    }
}

struct StepPool {
    by_size: BTreeMap<usize, Vec<OwnedBuf>>,
    total_bytes: usize,
}

impl StepPool {
    fn new() -> Self {
        Self { by_size: BTreeMap::new(), total_bytes: 0 }
    }

    fn take(&mut self, bytes: usize, dtype: DType, zero_init: bool) -> Option<OwnedBuf> {
        let need = bytes.max(16);
        let max_fit = need.saturating_mul(2).max(4096);
        let key = *self.by_size.range(need..=max_fit).next()?.0;
        let list = self.by_size.get_mut(&key)?;
        let mut buf = list.pop()?;
        if list.is_empty() {
            self.by_size.remove(&key);
        }
        self.total_bytes = self.total_bytes.saturating_sub(buf.alloc_bytes);
        buf.bytes = bytes;
        buf.dtype = dtype;
        buf.reusable = true;
        if zero_init && bytes > 0 {
            buf.as_u8_mut().fill(0);
        }
        Some(buf)
    }

    fn put(&mut self, buf: OwnedBuf) {
        if !buf.reusable
            || buf.alloc_bytes > MAX_POOL_BUF_BYTES
            || self.total_bytes.saturating_add(buf.alloc_bytes) > MAX_POOL_TOTAL_BYTES
        {
            return;
        }
        self.total_bytes += buf.alloc_bytes;
        self.by_size.entry(buf.alloc_bytes).or_default().push(buf);
    }

    fn clear(&mut self) {
        self.by_size.clear();
        self.total_bytes = 0;
    }
}

impl OwnedBuf {
    fn as_f32_slice(&self) -> &[f32] {
        let ptr = unsafe { mtl_buf_ptr(self.raw) } as *const f32;
        unsafe { std::slice::from_raw_parts(ptr, self.bytes / 4) }
    }

    fn as_f32_mut(&mut self) -> &mut [f32] {
        let ptr = unsafe { mtl_buf_ptr(self.raw) } as *mut f32;
        unsafe { std::slice::from_raw_parts_mut(ptr, self.bytes / 4) }
    }

    fn as_u8_mut(&mut self) -> &mut [u8] {
        let ptr = unsafe { mtl_buf_ptr(self.raw) } as *mut u8;
        unsafe { std::slice::from_raw_parts_mut(ptr, self.bytes) }
    }
}

impl Drop for OwnedBuf {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            unsafe { mtl_buf_free(self.raw) };
            self.raw = std::ptr::null_mut();
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
struct MmParams {
    m: u32,
    n: u32,
    k: u32,
    b: u32,
    ta: u32,
    tb: u32,
    accum: u32,
    pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct EltParams {
    mode: u32,
    n: u32,
    a: u32,
    b: u32,
    c: u32,
    d: u32,
    s: f32,
    t: f32,
    u: f32,
    accum: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct PermuteParams {
    n: u32,
    rank: u32,
    accum: u32,
    pad: u32,
    out_shape: [u32; 6],
    in_stride_for_out_axis: [u32; 6],
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct RowParams {
    mode: u32,
    rows: u32,
    cols: u32,
    extra: u32,
    extra2: u32,
    accum: u32,
    eps: f32,
    thr: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct SoftmaxSinkBwdParams {
    rows: u32,
    cols: u32,
    rows_per_head: u32,
    has_sink: u32,
    want_dx: u32,
    want_dsink: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct ReduceHeadsParams {
    heads: u32,
    rows_per_head: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct IndexParams {
    mode: u32,
    n: u32,
    d: u32,
    d2: u32,
    accum: u32,
    pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct RopeParams {
    t: u32,
    h: u32,
    d: u32,
    neox: u32,
    backward: u32,
    use_table: u32,
    theta: f32,
    accum: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct SconvParams {
    t: u32,
    c: u32,
    k: u32,
    mode: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct GroupedParams {
    r: u32,
    e: u32,
    k: u32,
    n: u32,
    tw: u32,
    mode: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct HeadChunkParams {
    c: u32,
    v: u32,
    has_cap: u32,
    cap: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct ExpertDequantParams {
    expert: u32,
    n: u32,
    k: u32,
    mode: u32,
}

/// Native Apple Metal compute device implementing `crate::core::Device`.
pub struct MetalDevice {
    ctx: *mut MtlCtx,
    arena: Arena,
    bufs: HashMap<BufId, OwnedBuf>,
    batch: RefCell<BatchState>,
    step_pool: RefCell<StepPool>,
    dummy: *mut MtlBuf,
    iq2xxs_grid: *mut MtlBuf,
    iq2s_grid: *mut MtlBuf,
    iq2xs_signs: *mut MtlBuf,
    pub device_name: String,
    pub max_working_set_bytes: u64,
    pub unified_memory: bool,
}

impl Drop for MetalDevice {
    fn drop(&mut self) {
        self.abort_batch();
        self.step_pool.borrow_mut().clear();
        self.bufs.clear();
        for p in [&mut self.iq2xs_signs, &mut self.iq2s_grid, &mut self.iq2xxs_grid, &mut self.dummy] {
            if !p.is_null() {
                unsafe { mtl_buf_free(*p) };
                *p = std::ptr::null_mut();
            }
        }
        if !self.ctx.is_null() {
            unsafe { mtl_destroy(self.ctx) };
            self.ctx = std::ptr::null_mut();
        }
    }
}

impl MetalDevice {
    pub fn new() -> Result<Self> {
        let src = CString::new(MSL_SOURCE).map_err(|e| err(format!("msl nul byte: {e}")))?;
        let mut err_buf = vec![0u8; 4096];
        let ctx = unsafe { mtl_init(src.as_ptr(), err_buf.as_mut_ptr() as *mut c_char, err_buf.len()) };
        if ctx.is_null() {
            let msg = unsafe { CStr::from_ptr(err_buf.as_ptr() as *const c_char) }.to_string_lossy().into_owned();
            return Err(err(format!("metal init failed: {msg}")));
        }
        let mut name_buf = vec![0u8; 256];
        let nlen = unsafe { mtl_device_name(ctx, name_buf.as_mut_ptr() as *mut c_char, name_buf.len()) };
        let device_name = String::from_utf8_lossy(&name_buf[..nlen]).into_owned();
        let max_working_set_bytes = unsafe { mtl_recommended_max_working_set(ctx) };
        let unified_memory = unsafe { mtl_has_unified_memory(ctx) != 0 };
        let dummy = unsafe { mtl_buf_alloc(ctx, 64) };
        let iq2xxs_grid = unsafe { mtl_buf_alloc(ctx, crate::inkling2::iq2::IQ2_XXS_GRID.len() * 8) };
        let iq2s_grid = unsafe { mtl_buf_alloc(ctx, crate::inkling2::iq2::IQ2_S_GRID.len() * 8) };
        let iq2xs_signs = unsafe { mtl_buf_alloc(ctx, crate::inkling2::iq2::IQ2_XS_SIGNS.len()) };
        if dummy.is_null() || iq2xxs_grid.is_null() || iq2s_grid.is_null() || iq2xs_signs.is_null() {
            for p in [iq2xs_signs, iq2s_grid, iq2xxs_grid, dummy] {
                if !p.is_null() {
                    unsafe { mtl_buf_free(p) };
                }
            }
            unsafe { mtl_destroy(ctx) };
            return Err(err("metal static table buffer alloc failed"));
        }
        unsafe {
            std::ptr::write_bytes(mtl_buf_ptr(dummy) as *mut u8, 0, 64);
            let p1 = mtl_buf_ptr(iq2xxs_grid) as *mut u64;
            std::ptr::copy_nonoverlapping(crate::inkling2::iq2::IQ2_XXS_GRID.as_ptr(), p1, crate::inkling2::iq2::IQ2_XXS_GRID.len());
            let p2 = mtl_buf_ptr(iq2s_grid) as *mut u64;
            std::ptr::copy_nonoverlapping(crate::inkling2::iq2::IQ2_S_GRID.as_ptr(), p2, crate::inkling2::iq2::IQ2_S_GRID.len());
            let p3 = mtl_buf_ptr(iq2xs_signs) as *mut u8;
            std::ptr::copy_nonoverlapping(crate::inkling2::iq2::IQ2_XS_SIGNS.as_ptr(), p3, crate::inkling2::iq2::IQ2_XS_SIGNS.len());
        }
        Ok(MetalDevice {
            ctx,
            arena: Arena::new(),
            bufs: HashMap::new(),
            batch: RefCell::new(BatchState::new()),
            step_pool: RefCell::new(StepPool::new()),
            dummy,
            iq2xxs_grid,
            iq2s_grid,
            iq2xs_signs,
            device_name,
            max_working_set_bytes,
            unified_memory,
        })
    }

    fn raw(&self, t: &Tensor) -> Result<*mut MtlBuf> {
        self.bufs.get(&t.id).map(|b| b.raw).ok_or_else(|| err(format!("no metal buffer {}", t.id)))
    }

    fn alloc_owned(&self, bytes: usize, dtype: DType, reusable: bool, zero_init: bool) -> Result<OwnedBuf> {
        if reusable {
            if let Some(buf) = self.step_pool.borrow_mut().take(bytes, dtype, zero_init) {
                return Ok(buf);
            }
        }
        let alloc_bytes = if reusable {
            let bucket = pool_size_class(bytes);
            if bucket <= MAX_POOL_BUF_BYTES { bucket } else { bytes.max(16) }
        } else {
            bytes.max(16)
        };
        let raw = unsafe { mtl_buf_alloc(self.ctx, alloc_bytes) };
        if raw.is_null() {
            return Err(err(format!("metal alloc failed for {alloc_bytes} bytes")));
        }
        if zero_init && bytes > 0 {
            unsafe { std::ptr::write_bytes(mtl_buf_ptr(raw) as *mut u8, 0, bytes) };
        }
        Ok(OwnedBuf {
            raw,
            bytes,
            alloc_bytes,
            dtype,
            reusable: reusable && alloc_bytes <= MAX_POOL_BUF_BYTES,
        })
    }

    fn alloc_raw(&self, bytes: usize) -> Result<OwnedBuf> {
        self.alloc_owned(bytes, DType::U8, bytes <= MAX_POOL_BUF_BYTES, false)
    }

    fn retain_temp(&self, buf: OwnedBuf) -> *mut MtlBuf {
        let raw = buf.raw;
        let mut b = self.batch.borrow_mut();
        b.retained_bytes = b.retained_bytes.saturating_add(buf.alloc_bytes);
        b.retained.push(buf);
        raw
    }

    fn alloc_scratch(&self, bytes: usize) -> Result<*mut MtlBuf> {
        let buf = self.alloc_raw(bytes)?;
        Ok(self.retain_temp(buf))
    }

    fn upload_u32(&self, vals: &[u32]) -> Result<OwnedBuf> {
        let mut b = self.alloc_raw(vals.len() * 4)?;
        let dst = b.as_u8_mut();
        for (i, &v) in vals.iter().enumerate() {
            dst[i * 4..(i + 1) * 4].copy_from_slice(&v.to_le_bytes());
        }
        Ok(b)
    }

    fn upload_u32_retained(&self, vals: &[u32]) -> Result<*mut MtlBuf> {
        let b = self.upload_u32(vals)?;
        Ok(self.retain_temp(b))
    }

    fn upload_i64_retained(&self, vals: &[i64]) -> Result<*mut MtlBuf> {
        let mut b = self.alloc_raw(vals.len() * 8)?;
        let dst = b.as_u8_mut();
        for (i, &v) in vals.iter().enumerate() {
            dst[i * 8..(i + 1) * 8].copy_from_slice(&v.to_le_bytes());
        }
        Ok(self.retain_temp(b))
    }

    fn upload_f32_temp(&self, vals: &[f32]) -> Result<OwnedBuf> {
        let mut b = self.alloc_raw(vals.len() * 4)?;
        b.as_f32_mut().copy_from_slice(vals);
        Ok(b)
    }

    fn upload_f32_retained(&self, vals: &[f32]) -> Result<*mut MtlBuf> {
        let b = self.upload_f32_temp(vals)?;
        Ok(self.retain_temp(b))
    }

    fn recycle_retained(&self, retained: Vec<OwnedBuf>) {
        let mut pool = self.step_pool.borrow_mut();
        for buf in retained {
            pool.put(buf);
        }
    }

    fn abort_batch(&self) {
        let (active, retained) = {
            let mut b = self.batch.borrow_mut();
            let active = b.active;
            b.active = std::ptr::null_mut();
            b.dispatches = 0;
            b.retained_bytes = 0;
            let retained = std::mem::take(&mut b.retained);
            (active, retained)
        };
        if !active.is_null() {
            unsafe { mtl_batch_abort(active) };
        }
        self.recycle_retained(retained);
    }

    /// Commit and wait for any lazily batched Metal compute commands, recycling retained step buffers.
    pub fn flush_batch(&self) -> Result<()> {
        let (active, retained) = {
            let mut b = self.batch.borrow_mut();
            let active = b.active;
            b.active = std::ptr::null_mut();
            b.dispatches = 0;
            b.retained_bytes = 0;
            let retained = std::mem::take(&mut b.retained);
            (active, retained)
        };
        let mut rc = 0i32;
        let mut err_buf = [0u8; 1024];
        if !active.is_null() {
            rc = unsafe { mtl_batch_commit_wait(active, err_buf.as_mut_ptr() as *mut c_char, err_buf.len()) };
        }
        self.recycle_retained(retained);
        if rc != 0 {
            let msg = unsafe { CStr::from_ptr(err_buf.as_ptr() as *const c_char) }.to_string_lossy().into_owned();
            return Err(err(format!("Metal batch commit failed ({rc}): {msg}")));
        }
        Ok(())
    }

    fn dispatch<P: Copy>(
        &self,
        fn_name: &str,
        bufs: &[*mut MtlBuf],
        push: &P,
        grid: (u32, u32, u32),
        tg: (u32, u32, u32),
    ) -> Result<()> {
        if grid.0 == 0 || grid.1 == 0 || grid.2 == 0 {
            return Ok(());
        }
        let cname = CString::new(fn_name).map_err(|e| err(format!("fn name: {e}")))?;
        let mut err_buf = [0u8; 1024];
        let need_flush = {
            let mut b = self.batch.borrow_mut();
            if b.active.is_null() {
                let batch = unsafe { mtl_batch_begin(self.ctx) };
                if batch.is_null() {
                    drop(b);
                    self.abort_batch();
                    return Err(err(format!("metal batch begin failed for {fn_name}")));
                }
                b.active = batch;
                b.dispatches = 0;
            }
            let rc = unsafe {
                mtl_batch_dispatch(
                    self.ctx,
                    b.active,
                    cname.as_ptr(),
                    bufs.as_ptr(),
                    bufs.len() as u32,
                    push as *const P as *const c_void,
                    std::mem::size_of::<P>() as u32,
                    grid.0,
                    grid.1,
                    grid.2,
                    tg.0,
                    tg.1,
                    tg.2,
                    err_buf.as_mut_ptr() as *mut c_char,
                    err_buf.len(),
                )
            };
            if rc != 0 {
                let msg = unsafe { CStr::from_ptr(err_buf.as_ptr() as *const c_char) }.to_string_lossy().into_owned();
                drop(b);
                self.abort_batch();
                return Err(err(format!("metal dispatch {fn_name} failed ({rc}): {msg}")));
            }
            b.dispatches += 1;
            b.dispatches >= MAX_BATCH_DISPATCHES || b.retained_bytes >= MAX_RETAINED_BYTES
        };
        if need_flush {
            self.flush_batch()?;
        }
        Ok(())
    }

    fn batch_dispatch<P>(&self, batch: *mut MtlBatch, kernel: &str, bufs: &[*mut MtlBuf], push: &P, grid: (u32, u32, u32), tg: (u32, u32, u32)) -> Result<()> {
        if grid.0 == 0 || grid.1 == 0 || grid.2 == 0 {
            return Ok(());
        }
        let cname = CString::new(kernel).map_err(|_| err("kernel name contains NUL"))?;
        let mut err_buf = [0u8; 512];
        let rc = unsafe {
            mtl_batch_dispatch(
                self.ctx,
                batch,
                cname.as_ptr(),
                bufs.as_ptr(),
                bufs.len() as u32,
                (push as *const P) as *const c_void,
                std::mem::size_of::<P>() as u32,
                grid.0,
                grid.1,
                grid.2,
                tg.0,
                tg.1,
                tg.2,
                err_buf.as_mut_ptr() as *mut c_char,
                err_buf.len(),
            )
        };
        if rc != 0 {
            let msg = unsafe { CStr::from_ptr(err_buf.as_ptr() as *const c_char) }.to_string_lossy().into_owned();
            return Err(err(format!("Metal batch dispatch {kernel} failed ({rc}): {msg}")));
        }
        Ok(())
    }

    /// Expert-batched IQ2_XXS / IQ2_S forward (`is_dx=false`) or dX backward (`is_dx=true`):
    /// groups rows by expert, dequantizes each hit expert once into a single reusable `[N, K]` scratch
    /// buffer, runs hardware `simdgroup_float8x8` GEMM, and scatters back — all in ONE Metal command buffer.
    #[allow(clippy::too_many_arguments)]
    fn run_grouped_iq2(
        &self,
        is_xxs: bool,
        is_dx: bool,
        x_raw: *mut MtlBuf,
        blocks_raw: *mut MtlBuf,
        ids: &[u32],
        out_raw: *mut MtlBuf,
        e_cnt: usize,
        n: usize,
        k: usize,
    ) -> Result<()> {
        if ids.is_empty() || n == 0 || k == 0 {
            return Ok(());
        }
        let mut buckets: Vec<Vec<u32>> = vec![Vec::new(); e_cnt];
        for (row_idx, &e) in ids.iter().enumerate() {
            if (e as usize) < e_cnt {
                buckets[e as usize].push(row_idx as u32);
            }
        }
        let max_m = buckets.iter().map(|b| b.len()).max().unwrap_or(0);
        if max_m == 0 {
            return Ok(());
        }
        self.flush_batch()?;
        let (in_cols, out_cols) = if is_dx { (n, k) } else { (k, n) };
        let w_scratch = self.alloc_raw(n * k * 4)?;
        let x_scratch = self.alloc_raw(max_m * in_cols * 4)?;
        let y_scratch = self.alloc_raw(max_m * out_cols * 4)?;
        let mut keep_ids: Vec<OwnedBuf> = Vec::new();
        let batch = unsafe { mtl_batch_begin(self.ctx) };
        if batch.is_null() {
            return Err(err("Metal mtl_batch_begin returned null"));
        }
        let d = self.dummy;
        let nb = k / 256;
        let total_blks = (n * nb) as u32;
        let mut run_res: Result<()> = Ok(());
        'experts: for (ei, bkt) in buckets.iter().enumerate() {
            if bkt.is_empty() {
                continue;
            }
            let m = bkt.len();
            let id_buf = match self.upload_u32(bkt) {
                Ok(b) => b,
                Err(e) => {
                    run_res = Err(e);
                    break 'experts;
                }
            };
            let id_raw = id_buf.raw;
            keep_ids.push(id_buf);

            // 1. Coalesced dequant of expert `ei` -> w_scratch [N, K]
            let dp = ExpertDequantParams { expert: ei as u32, n: n as u32, k: k as u32, mode: 0 };
            let r1 = if is_xxs {
                self.batch_dispatch(batch, "dequant_iq2_xxs_expert_f32", &[blocks_raw, self.iq2xxs_grid, self.iq2xs_signs, w_scratch.raw], &dp, (total_blks.div_ceil(256), 1, 1), (256, 1, 1))
            } else {
                self.batch_dispatch(batch, "dequant_iq2_s_expert_f32", &[blocks_raw, self.iq2s_grid, w_scratch.raw], &dp, (total_blks.div_ceil(256), 1, 1), (256, 1, 1))
            };
            if let Err(e) = r1 {
                run_res = Err(e);
                break 'experts;
            }

            // 2. Gather `m` rows from x_raw -> x_scratch [m, in_cols]
            let ip = IndexParams { mode: 0, n: m as u32, d: in_cols as u32, ..Default::default() };
            let gx_g = ((m * in_cols) as u32).div_ceil(256);
            if let Err(e) = self.batch_dispatch(batch, "index_f32", &[x_raw, d, id_raw, x_scratch.raw], &ip, (gx_g, 1, 1), (256, 1, 1)) {
                run_res = Err(e);
                break 'experts;
            }

            // 3. Hardware simdgroup_float8x8 GEMM: fwd X_e [m,K] @ W_e [N,K]^T; dx dY_e [m,N] @ W_e [N,K]
            let mp = MmParams {
                m: m as u32,
                n: out_cols as u32,
                k: in_cols as u32,
                b: 1,
                ta: 0,
                tb: u32::from(!is_dx),
                accum: 0,
                pad: 0,
            };
            let r3 = if out_cols >= 32 && in_cols >= 32 {
                self.batch_dispatch(
                    batch,
                    "matmul_simd_f32",
                    &[x_scratch.raw, w_scratch.raw, y_scratch.raw],
                    &mp,
                    ((out_cols as u32).div_ceil(32), (m as u32).div_ceil(32), 1),
                    (128, 1, 1),
                )
            } else {
                self.batch_dispatch(
                    batch,
                    "matmul_f32",
                    &[x_scratch.raw, w_scratch.raw, y_scratch.raw],
                    &mp,
                    ((out_cols as u32).div_ceil(16), (m as u32).div_ceil(16), 1),
                    (16, 16, 1),
                )
            };
            if let Err(e) = r3 {
                run_res = Err(e);
                break 'experts;
            }

            // 4. Scatter y_scratch [m, out_cols] -> out_raw[bkt, :] (overwrite for fwd, += for dx)
            let sp = ExpertDequantParams { expert: 0, n: m as u32, k: out_cols as u32, mode: u32::from(is_dx) };
            let gx_s = ((m * out_cols) as u32).div_ceil(256);
            if let Err(e) = self.batch_dispatch(batch, "scatter_rows_f32", &[y_scratch.raw, id_raw, out_raw], &sp, (gx_s, 1, 1), (256, 1, 1)) {
                run_res = Err(e);
                break 'experts;
            }
        }

        if run_res.is_err() {
            unsafe { mtl_batch_abort(batch) };
            drop(keep_ids);
            return run_res;
        }
        let mut err_buf = [0u8; 512];
        let rc = unsafe { mtl_batch_commit_wait(batch, err_buf.as_mut_ptr() as *mut c_char, err_buf.len()) };
        drop(keep_ids);
        if rc != 0 {
            let msg = unsafe { CStr::from_ptr(err_buf.as_ptr() as *const c_char) }.to_string_lossy().into_owned();
            return Err(err(format!("Metal batch commit failed ({rc}): {msg}")));
        }
        Ok(())
    }

    fn run_mm(&self, a: *mut MtlBuf, b: *mut MtlBuf, c: *mut MtlBuf, m: usize, n: usize, k: usize, batch: usize, ta: bool, tb: bool, accum: bool) -> Result<()> {
        if m == 0 || n == 0 || k == 0 || batch == 0 {
            return Ok(());
        }
        let p = MmParams {
            m: m as u32,
            n: n as u32,
            k: k as u32,
            b: batch as u32,
            ta: u32::from(ta),
            tb: u32::from(tb),
            accum: u32::from(accum),
            pad: 0,
        };
        if m == 1 && batch == 1 && !ta && tb && k >= 64 && n >= 256 {
            let gx = (n as u32).div_ceil(4);
            self.dispatch("matvec_tb_f32", &[a, b, c], &p, (gx, 1, 1), (128, 1, 1))
        } else if m >= 1 && n >= 32 && k >= 32 {
            let gx = (n as u32).div_ceil(32);
            let gy = (m as u32).div_ceil(32);
            self.dispatch("matmul_simd_f32", &[a, b, c], &p, (gx, gy, batch as u32), (128, 1, 1))
        } else {
            let gx = (n as u32).div_ceil(16);
            let gy = (m as u32).div_ceil(16);
            self.dispatch("matmul_f32", &[a, b, c], &p, (gx, gy, batch as u32), (16, 16, 1))
        }
    }

    fn run_mm_f16_tb(&self, a: *mut MtlBuf, b: *mut MtlBuf, c: *mut MtlBuf, m: usize, n: usize, k: usize) -> Result<()> {
        if m == 0 || n == 0 || k == 0 {
            return Ok(());
        }
        let p = MmParams {
            m: m as u32,
            n: n as u32,
            k: k as u32,
            b: 1,
            ta: 0,
            tb: 1,
            accum: 0,
            pad: 0,
        };
        if m == 1 && k >= 64 && n >= 64 {
            let gx = (n as u32).div_ceil(4);
            self.dispatch("matvec_f32_f16_tb", &[a, b, c], &p, (gx, 1, 1), (128, 1, 1))
        } else if n >= 32 && k >= 32 {
            let gx = (n as u32).div_ceil(32);
            let gy = (m as u32).div_ceil(32);
            self.dispatch("matmul_simd_f32_f16_tb", &[a, b, c], &p, (gx, gy, 1), (128, 1, 1))
        } else {
            let gx = (n as u32).div_ceil(16);
            let gy = (m as u32).div_ceil(16);
            self.dispatch("matmul_f32_f16_tb", &[a, b, c], &p, (gx, gy, 1), (16, 16, 1))
        }
    }

    fn run_elt(&self, a: *mut MtlBuf, b: *mut MtlBuf, c: *mut MtlBuf, o: *mut MtlBuf, p: EltParams) -> Result<()> {
        if p.n == 0 {
            return Ok(());
        }
        let gx = p.n.div_ceil(256);
        self.dispatch("elt_f32", &[a, b, c, o], &p, (gx, 1, 1), (256, 1, 1))
    }

    fn run_rows(&self, a: *mut MtlBuf, b: *mut MtlBuf, ids: *mut MtlBuf, o: *mut MtlBuf, p: RowParams) -> Result<()> {
        if p.rows == 0 || p.cols == 0 {
            return Ok(());
        }
        let tg = if p.cols <= 64 { 64 } else if p.cols <= 128 { 128 } else { 256 };
        self.dispatch("rows_f32", &[a, b, ids, o], &p, (p.rows, 1, 1), (tg, 1, 1))
    }

    fn run_permute(&self, src: *mut MtlBuf, dst: *mut MtlBuf, in_shape: &[usize], perm: &[usize], accum: bool) -> Result<()> {
        let rank = in_shape.len();
        if rank > 6 {
            return Err(err(format!("permute: rank {rank} > 6 not supported")));
        }
        let mut in_strides = [1u32; 6];
        for d in (0..rank.saturating_sub(1)).rev() {
            in_strides[d] = in_strides[d + 1] * (in_shape[d + 1] as u32);
        }
        let mut p = PermuteParams {
            n: numel(in_shape) as u32,
            rank: rank as u32,
            accum: u32::from(accum),
            pad: 0,
            out_shape: [1; 6],
            in_stride_for_out_axis: [0; 6],
        };
        for (o, &axis) in perm.iter().enumerate() {
            p.out_shape[o] = in_shape[axis] as u32;
            p.in_stride_for_out_axis[o] = in_strides[axis];
        }
        let gx = p.n.div_ceil(256);
        self.dispatch("permute_f32", &[src, dst], &p, (gx, 1, 1), (256, 1, 1))
    }

    /// Direct f32 upload (avoids f64 intermediate conversion for large weights).
    pub fn upload_f32(&mut self, t: &Tensor, data: &[f32]) -> Result<()> {
        self.flush_batch()?;
        let buf = self.bufs.get_mut(&t.id).ok_or_else(|| err(format!("no metal buffer {}", t.id)))?;
        if buf.dtype != DType::F32 {
            return Err(err(format!("upload_f32 requires F32 buffer, got {:?}", buf.dtype)));
        }
        let dst = buf.as_f32_mut();
        if data.len() != dst.len() {
            return Err(err(format!("upload_f32 of {} into {}", data.len(), dst.len())));
        }
        dst.copy_from_slice(data);
        Ok(())
    }

    /// Direct f32 download (zero-copy read from shared unified memory).
    pub fn download_f32(&self, t: &Tensor) -> Result<Vec<f32>> {
        self.flush_batch()?;
        let buf = self.bufs.get(&t.id).ok_or_else(|| err(format!("no metal buffer {}", t.id)))?;
        if buf.dtype != DType::F32 {
            return Err(err(format!("download_f32 requires F32 buffer, got {:?}", buf.dtype)));
        }
        Ok(buf.as_f32_slice().to_vec())
    }

    /// Causal scaled attention scores and softmax probabilities shared by forward and backward of `Op::Attention`.
    fn attn_causal_probs(
        &mut self,
        q_raw: *mut MtlBuf,
        k_raw: *mut MtlBuf,
        h: usize,
        t: usize,
        dim: usize,
        scale: f64,
    ) -> Result<(*mut MtlBuf, *mut MtlBuf)> {
        let d = self.dummy;
        let n = (h * t * t) as u32;
        let raw_s = self.alloc_scratch(h * t * t * 4)?;
        self.run_mm(q_raw, k_raw, raw_s, t, t, dim, h, false, true, false)?;
        let scaled = self.alloc_scratch(h * t * t * 4)?;
        self.run_elt(raw_s, d, d, scaled, EltParams { mode: 3, n, s: scale as f32, ..Default::default() })?;
        let scores = self.alloc_scratch(h * t * t * 4)?;
        self.run_elt(scaled, d, d, scores, EltParams { mode: 14, n, a: t as u32, b: t as u32, c: 0, d: 0, u: 0.0, ..Default::default() })?;
        let probs = self.alloc_scratch(h * t * t * 4)?;
        self.run_rows(scores, d, d, probs, RowParams { mode: 2, rows: (h * t) as u32, cols: t as u32, extra: 1, extra2: 0, ..Default::default() })?;
        Ok((scores, probs))
    }

    #[allow(clippy::too_many_arguments)]
    fn run_lean_head_fwd(
        &mut self,
        h: &Tensor,
        w: &Tensor,
        special: Option<(usize, &Tensor)>,
        targets: &[u32],
        chunk: usize,
        cap: Option<f64>,
        out: &Tensor,
    ) -> Result<()> {
        let (t_len, d_dim) = (h.shape[0], h.shape[1]);
        let v = w.shape[0];
        let h_all = self.download_f32(h)?;
        let w_raw = self.raw(w)?;
        let mut lp_all = vec![0.0f32; t_len];
        let cmax = chunk.max(1).min(t_len.max(1));
        let mut z_buf = self.alloc_raw(cmax * v * 4)?;
        let lp_buf = self.alloc_raw(cmax * 4)?;
        let spec_ctx = match special {
            Some((s_start, sp_t)) => {
                let s_len = sp_t.shape[0];
                let sp_raw = self.raw(sp_t)?;
                let z_spec_buf = self.alloc_raw(cmax * s_len * 4)?;
                Some((s_start, s_len, sp_raw, z_spec_buf))
            }
            None => None,
        };
        let mut offset = 0usize;
        while offset < t_len {
            let c = (t_len - offset).min(cmax);
            let hc_buf = self.upload_f32_temp(&h_all[offset * d_dim..(offset + c) * d_dim])?;
            let tgt_buf = self.upload_u32(&targets[offset..offset + c])?;
            let chunk_res = (|| -> Result<()> {
                self.run_mm(hc_buf.raw, w_raw, z_buf.raw, c, v, d_dim, 1, false, true, false)?;
                if let Some((s_start, s_len, sp_raw, ref z_spec_buf)) = spec_ctx {
                    self.run_mm(hc_buf.raw, sp_raw, z_spec_buf.raw, c, s_len, d_dim, 1, false, true, false)?;
                    self.flush_batch()?;
                    let zs = z_spec_buf.as_f32_slice();
                    let zb = z_buf.as_f32_mut();
                    for r in 0..c {
                        let dst = &mut zb[r * v + s_start..r * v + s_start + s_len];
                        let src = &zs[r * s_len..(r + 1) * s_len];
                        for (d, &s) in dst.iter_mut().zip(src) {
                            *d += s;
                        }
                    }
                }
                let hp = HeadChunkParams {
                    c: c as u32,
                    v: v as u32,
                    has_cap: u32::from(cap.is_some()),
                    cap: cap.unwrap_or(0.0) as f32,
                };
                self.dispatch("lean_head_lp_f32", &[z_buf.raw, tgt_buf.raw, lp_buf.raw], &hp, (c as u32, 1, 1), (256, 1, 1))?;
                self.flush_batch()?;
                lp_all[offset..offset + c].copy_from_slice(&lp_buf.as_f32_slice()[..c]);
                Ok(())
            })();
            if let Err(e) = chunk_res {
                self.abort_batch();
                return Err(e);
            }
            offset += c;
        }
        self.upload_f32(out, &lp_all)
    }

    #[allow(clippy::too_many_arguments)]
    fn run_lean_head_bwd(
        &mut self,
        h: &Tensor,
        w: &Tensor,
        special: Option<(usize, &Tensor)>,
        targets: &[u32],
        chunk: usize,
        cap: Option<f64>,
        gout: &Tensor,
        gh: Option<&Tensor>,
        gw: Option<&Tensor>,
        gspec: Option<&Tensor>,
    ) -> Result<()> {
        let (t_len, d_dim) = (h.shape[0], h.shape[1]);
        let v = w.shape[0];
        let h_all = self.download_f32(h)?;
        let g_all = self.download_f32(gout)?;
        let w_raw = self.raw(w)?;
        let cmax = chunk.max(1).min(t_len.max(1));
        let mut z_buf = self.alloc_raw(cmax * v * 4)?;
        let dz_buf = self.alloc_raw(cmax * v * 4)?;
        let mut dh_all = if let Some(gh_t) = gh { Some(self.download_f32(gh_t)?) } else { None };
        let dh_chunk = self.alloc_raw(cmax * d_dim * 4)?;
        let mut spec_ctx = match special {
            Some((s_start, sp_t)) => {
                let s_len = sp_t.shape[0];
                let sp_raw = self.raw(sp_t)?;
                let z_spec_buf = self.alloc_raw(cmax * s_len * 4)?;
                let dz_spec_buf = self.alloc_raw(cmax * s_len * 4)?;
                Some((s_start, s_len, sp_raw, z_spec_buf, dz_spec_buf))
            }
            None => None,
        };
        let mut offset = 0usize;
        while offset < t_len {
            let c = (t_len - offset).min(cmax);
            let hc_buf = self.upload_f32_temp(&h_all[offset * d_dim..(offset + c) * d_dim])?;
            let tgt_buf = self.upload_u32(&targets[offset..offset + c])?;
            let gc_buf = self.upload_f32_temp(&g_all[offset..offset + c])?;
            let chunk_res = (|| -> Result<()> {
                self.run_mm(hc_buf.raw, w_raw, z_buf.raw, c, v, d_dim, 1, false, true, false)?;
                if let Some((s_start, s_len, sp_raw, ref z_spec_buf, _)) = spec_ctx {
                    self.run_mm(hc_buf.raw, sp_raw, z_spec_buf.raw, c, s_len, d_dim, 1, false, true, false)?;
                    self.flush_batch()?;
                    let zs = z_spec_buf.as_f32_slice();
                    let zb = z_buf.as_f32_mut();
                    for r in 0..c {
                        let dst = &mut zb[r * v + s_start..r * v + s_start + s_len];
                        let src = &zs[r * s_len..(r + 1) * s_len];
                        for (d, &s) in dst.iter_mut().zip(src) {
                            *d += s;
                        }
                    }
                }
                let hp = HeadChunkParams {
                    c: c as u32,
                    v: v as u32,
                    has_cap: u32::from(cap.is_some()),
                    cap: cap.unwrap_or(0.0) as f32,
                };
                self.dispatch("lean_head_dz_f32", &[z_buf.raw, tgt_buf.raw, gc_buf.raw, dz_buf.raw], &hp, (c as u32, 1, 1), (256, 1, 1))?;
                if let Some((s_start, s_len, _, _, ref mut dz_spec_buf)) = spec_ctx {
                    self.flush_batch()?;
                    let dz_src = dz_buf.as_f32_slice();
                    let dz_dst = dz_spec_buf.as_f32_mut();
                    for r in 0..c {
                        dz_dst[r * s_len..(r + 1) * s_len]
                            .copy_from_slice(&dz_src[r * v + s_start..r * v + s_start + s_len]);
                    }
                }
                if let Some(ref mut dh_vec) = dh_all {
                    self.run_mm(dz_buf.raw, w_raw, dh_chunk.raw, c, d_dim, v, 1, false, false, false)?;
                    if let Some((_, s_len, sp_raw, _, ref dz_spec_buf)) = spec_ctx {
                        self.run_mm(dz_spec_buf.raw, sp_raw, dh_chunk.raw, c, d_dim, s_len, 1, false, false, true)?;
                    }
                    self.flush_batch()?;
                    let got = &dh_chunk.as_f32_slice()[..c * d_dim];
                    for (dst, &val) in dh_vec[offset * d_dim..(offset + c) * d_dim].iter_mut().zip(got) {
                        *dst += val;
                    }
                }
                if let Some(gw_t) = gw {
                    self.run_mm(dz_buf.raw, hc_buf.raw, self.raw(gw_t)?, v, d_dim, c, 1, true, false, true)?;
                }
                if let (Some(gsp_t), Some((_, s_len, _, _, ref dz_spec_buf))) = (gspec, spec_ctx.as_ref()) {
                    self.run_mm(dz_spec_buf.raw, hc_buf.raw, self.raw(gsp_t)?, *s_len, d_dim, c, 1, true, false, true)?;
                }
                self.flush_batch()?;
                Ok(())
            })();
            if let Err(e) = chunk_res {
                self.abort_batch();
                return Err(e);
            }
            offset += c;
        }
        if let (Some(gh_t), Some(dh_vec)) = (gh, dh_all) {
            self.upload_f32(gh_t, &dh_vec)?;
        }
        Ok(())
    }

    fn forward_inner(&mut self, op: &Op, ins: &[&Tensor], out: &Tensor) -> Result<()> {
        let d = self.dummy;
        match op {
            Op::Matmul { ta, tb } => {
                let (m, k, _, n) = mm_dims(&ins[0].shape, *ta, &ins[1].shape, *tb);
                if ins[1].dtype == DType::F16 {
                    if *ta || !*tb || ins[0].dtype != DType::F32 || out.dtype != DType::F32 {
                        return Err(err(format!(
                            "metal matmul f16 requires ta=false, tb=true, F32 inputs/out; got ta={ta} tb={tb} in0={:?} out={:?}",
                            ins[0].dtype, out.dtype
                        )));
                    }
                    self.run_mm_f16_tb(self.raw(ins[0])?, self.raw(ins[1])?, self.raw(out)?, m, n, k)
                } else if ins[0].dtype != DType::F32 || ins[1].dtype != DType::F32 || out.dtype != DType::F32 {
                    Err(err(format!(
                        "metal matmul requires F32 tensors (or F16 RHS with tb=true), got {:?} x {:?} -> {:?}",
                        ins[0].dtype, ins[1].dtype, out.dtype
                    )))
                } else {
                    self.run_mm(self.raw(ins[0])?, self.raw(ins[1])?, self.raw(out)?, m, n, k, 1, *ta, *tb, false)
                }
            }
            Op::Bmm { ta, tb } => {
                let b: usize = ins[0].shape[..ins[0].shape.len() - 2].iter().product();
                let (m, k, _, n) = mm_dims(&ins[0].shape, *ta, &ins[1].shape, *tb);
                self.run_mm(self.raw(ins[0])?, self.raw(ins[1])?, self.raw(out)?, m, n, k, b, *ta, *tb, false)
            }
            Op::Add => {
                let n = numel(&out.shape) as u32;
                let blen = numel(&ins[1].shape) as u32;
                self.run_elt(self.raw(ins[0])?, self.raw(ins[1])?, d, self.raw(out)?, EltParams { mode: 1, n, a: blen, ..Default::default() })
            }
            Op::Mul => {
                let n = numel(&out.shape) as u32;
                let blen = numel(&ins[1].shape) as u32;
                self.run_elt(self.raw(ins[0])?, self.raw(ins[1])?, d, self.raw(out)?, EltParams { mode: 2, n, a: blen, ..Default::default() })
            }
            Op::Scale(s) => {
                let n = numel(&out.shape) as u32;
                self.run_elt(self.raw(ins[0])?, d, d, self.raw(out)?, EltParams { mode: 3, n, s: *s as f32, ..Default::default() })
            }
            Op::Silu => {
                let n = numel(&out.shape) as u32;
                self.run_elt(self.raw(ins[0])?, d, d, self.raw(out)?, EltParams { mode: 4, n, ..Default::default() })
            }
            Op::Sigmoid => {
                let n = numel(&out.shape) as u32;
                self.run_elt(self.raw(ins[0])?, d, d, self.raw(out)?, EltParams { mode: 6, n, ..Default::default() })
            }
            Op::Softcap { cap } => {
                let n = numel(&out.shape) as u32;
                self.run_elt(self.raw(ins[0])?, d, d, self.raw(out)?, EltParams { mode: 8, n, s: *cap as f32, ..Default::default() })
            }
            Op::Gelu => {
                let n = numel(&out.shape) as u32;
                self.run_elt(self.raw(ins[0])?, d, d, self.raw(out)?, EltParams { mode: 10, n, ..Default::default() })
            }
            Op::Abs => {
                let n = numel(&out.shape) as u32;
                self.run_elt(self.raw(ins[0])?, d, d, self.raw(out)?, EltParams { mode: 12, n, ..Default::default() })
            }
            Op::Mask { kind } => {
                let n = numel(&out.shape) as u32;
                let tq = out.shape[out.shape.len() - 2] as u32;
                let tk = out.shape[out.shape.len() - 1] as u32;
                let (c, d_win, off, kb) = match kind {
                    MaskKind::Causal { offset } => (0u32, 0u32, *offset as f32, d),
                    MaskKind::Sliding { window, offset } => (1u32, *window as u32, *offset as f32, d),
                    MaskKind::Keep(bits) => {
                        let kf: Vec<f32> = bits.iter().map(|&b| if b { 1.0 } else { 0.0 }).collect();
                        let kb = self.upload_f32_retained(&kf)?;
                        (2u32, 0u32, 0.0f32, kb)
                    }
                };
                self.run_elt(self.raw(ins[0])?, kb, d, self.raw(out)?, EltParams { mode: 14, n, a: tq, b: tk, c, d: d_win, u: off, ..Default::default() })
            }
            Op::Reshape { .. } => {
                let n = numel(&out.shape) as u32;
                self.run_elt(self.raw(ins[0])?, d, d, self.raw(out)?, EltParams { mode: 0, n, ..Default::default() })
            }
            Op::Permute { perm } => self.run_permute(self.raw(ins[0])?, self.raw(out)?, &ins[0].shape, perm, false),
            Op::ClampSwiGlu { gate_max, up_lim, alpha } => {
                let n = numel(&out.shape) as u32;
                self.run_elt(
                    self.raw(ins[0])?,
                    self.raw(ins[1])?,
                    d,
                    self.raw(out)?,
                    EltParams { mode: 17, n, s: *gate_max as f32, t: *up_lim as f32, u: *alpha as f32, ..Default::default() },
                )
            }
            Op::RmsNorm { eps } => {
                let cols = *ins[0].shape.last().unwrap();
                let rows = numel(&ins[0].shape) / cols;
                self.run_rows(self.raw(ins[0])?, d, d, self.raw(out)?, RowParams { mode: 0, rows: rows as u32, cols: cols as u32, eps: *eps as f32, ..Default::default() })
            }
            Op::Attention { scale } => {
                let (h, t, dim) = (ins[0].shape[0], ins[0].shape[1], ins[0].shape[2]);
                let (_scores, probs) = self.attn_causal_probs(self.raw(ins[0])?, self.raw(ins[1])?, h, t, dim, *scale)?;
                self.run_mm(probs, self.raw(ins[2])?, self.raw(out)?, t, dim, t, h, false, false, false)
            }
            Op::SoftmaxSink => {
                let cols = *ins[0].shape.last().unwrap();
                let rows = numel(&ins[0].shape) / cols;
                let (has_sink, sink_buf, rph) = if ins.len() == 2 {
                    let h = ins[1].shape[0];
                    (1u32, self.raw(ins[1])?, (rows / h) as u32)
                } else {
                    (0u32, d, 1u32)
                };
                self.run_rows(self.raw(ins[0])?, sink_buf, d, self.raw(out)?, RowParams { mode: 2, rows: rows as u32, cols: cols as u32, extra: rph, extra2: has_sink, ..Default::default() })
            }
            Op::LogSoftmax { .. } => {
                let cols = *ins[0].shape.last().unwrap();
                let rows = numel(&ins[0].shape) / cols;
                self.run_rows(self.raw(ins[0])?, d, d, self.raw(out)?, RowParams { mode: 4, rows: rows as u32, cols: cols as u32, ..Default::default() })
            }
            Op::L2Clip { thr, eps } => {
                let cols = *ins[0].shape.last().unwrap();
                let rows = numel(&ins[0].shape) / cols;
                self.run_rows(self.raw(ins[0])?, d, d, self.raw(out)?, RowParams { mode: 6, rows: rows as u32, cols: cols as u32, eps: *eps as f32, thr: *thr as f32, ..Default::default() })
            }
            Op::SumNorm { eps } => {
                let cols = *ins[0].shape.last().unwrap();
                let rows = numel(&ins[0].shape) / cols;
                self.run_rows(self.raw(ins[0])?, d, d, self.raw(out)?, RowParams { mode: 8, rows: rows as u32, cols: cols as u32, eps: *eps as f32, ..Default::default() })
            }
            Op::LayerNorm { eps } => {
                let cols = *ins[0].shape.last().unwrap();
                let rows = numel(&ins[0].shape) / cols;
                self.run_rows(self.raw(ins[0])?, d, d, self.raw(out)?, RowParams { mode: 10, rows: rows as u32, cols: cols as u32, eps: *eps as f32, ..Default::default() })
            }
            Op::GetRows { ids } => {
                let id_buf = self.upload_u32_retained(ids)?;
                let n = ids.len() as u32;
                let dim = ins[0].shape[1] as u32;
                let p = IndexParams { mode: 0, n, d: dim, ..Default::default() };
                self.dispatch("index_f32", &[self.raw(ins[0])?, d, id_buf, self.raw(out)?], &p, ((n * dim).div_ceil(256), 1, 1), (256, 1, 1))
            }
            Op::ScatterAdd { ids } => {
                let total = numel(&out.shape) as u32;
                self.run_elt(self.raw(ins[0])?, d, d, self.raw(out)?, EltParams { mode: 0, n: total, ..Default::default() })?;
                let id_buf = self.upload_u32_retained(ids)?;
                let n = ids.len() as u32;
                let dim = ins[0].shape[1] as u32;
                let p = IndexParams { mode: 1, n, d: dim, ..Default::default() };
                self.dispatch("index_f32", &[self.raw(ins[1])?, d, id_buf, self.raw(out)?], &p, ((n * dim).div_ceil(256), 1, 1), (256, 1, 1))
            }
            Op::GatherTarget { ids } => {
                let id_buf = self.upload_u32_retained(ids)?;
                let n = ids.len() as u32;
                let v = ins[0].shape[1] as u32;
                let p = IndexParams { mode: 2, n, d: v, ..Default::default() };
                self.dispatch("index_f32", &[self.raw(ins[0])?, d, id_buf, self.raw(out)?], &p, (n.div_ceil(256), 1, 1), (256, 1, 1))
            }
            Op::Concat => {
                let da = *ins[0].shape.last().unwrap() as u32;
                let db = *ins[1].shape.last().unwrap() as u32;
                let lead = (numel(&ins[0].shape) / da as usize) as u32;
                let p = IndexParams { mode: 5, n: lead, d: da, d2: db, ..Default::default() };
                self.dispatch("index_f32", &[self.raw(ins[0])?, self.raw(ins[1])?, d, self.raw(out)?], &p, ((lead * (da + db)).div_ceil(256), 1, 1), (256, 1, 1))
            }
            Op::MeanRows => {
                let rank = ins[0].shape.len();
                let dim = ins[0].shape[rank - 1] as u32;
                let t = ins[0].shape[rank - 2] as u32;
                let lead: usize = ins[0].shape[..rank - 2].iter().product();
                let p = IndexParams { mode: 8, n: lead as u32, d: dim, d2: t, ..Default::default() };
                self.dispatch("index_f32", &[self.raw(ins[0])?, d, d, self.raw(out)?], &p, (((lead as u32) * dim).div_ceil(256), 1, 1), (256, 1, 1))
            }
            Op::Rope { pos, theta, neox } => {
                let (t, h, dim) = (ins[0].shape[0] as u32, ins[0].shape[1] as u32, ins[0].shape[2] as u32);
                let pos_buf = self.upload_i64_retained(pos)?;
                let p = RopeParams { t, h, d: dim, neox: u32::from(*neox), backward: 0, use_table: 0, theta: *theta as f32, accum: 0 };
                let total = t * h * (dim / 2);
                self.dispatch("rope_f32", &[self.raw(ins[0])?, pos_buf, d, self.raw(out)?], &p, (total.div_ceil(256), 1, 1), (256, 1, 1))
            }
            Op::RopeTable => {
                let (t, h, dim) = (ins[0].shape[0] as u32, ins[0].shape[1] as u32, ins[0].shape[2] as u32);
                let p = RopeParams { t, h, d: dim, neox: 1, backward: 0, use_table: 1, theta: 0.0, accum: 0 };
                let total = t * h * (dim / 2);
                self.dispatch("rope_f32", &[self.raw(ins[0])?, d, self.raw(ins[1])?, self.raw(out)?], &p, (total.div_ceil(256), 1, 1), (256, 1, 1))
            }
            Op::ConvShort => {
                let (t, c, k) = (ins[0].shape[0] as u32, ins[0].shape[1] as u32, ins[1].shape[1] as u32);
                let p = SconvParams { t, c, k, mode: 0 };
                self.dispatch("sconv_f32", &[self.raw(ins[0])?, self.raw(ins[1])?, d, self.raw(out)?], &p, ((t * c).div_ceil(256), 1, 1), (256, 1, 1))
            }
            Op::GroupedMatmul { ids, tw } => {
                let r = ins[0].shape[0] as u32;
                let k = ins[0].shape[1] as u32;
                let e = ins[1].shape[0] as u32;
                let n = (if *tw { ins[1].shape[1] } else { ins[1].shape[2] }) as u32;
                let id_buf = self.upload_u32_retained(ids)?;
                let p = GroupedParams { r, e, k, n, tw: u32::from(*tw), mode: 0 };
                self.dispatch("grouped_mm_f32", &[self.raw(ins[0])?, self.raw(ins[1])?, id_buf, self.raw(out)?], &p, (n.div_ceil(16), r.div_ceil(16), 1), (16, 16, 1))
            }
            Op::GroupedMatmulMxfp4 { ids, e, n, k } => {
                let r = ins[0].shape[0] as u32;
                let id_buf = self.upload_u32_retained(ids)?;
                let p = GroupedParams { r, e: *e as u32, k: *k as u32, n: *n as u32, tw: 1, mode: 0 };
                self.dispatch("grouped_mm_mxfp4_f32", &[self.raw(ins[0])?, self.raw(ins[1])?, id_buf, self.raw(out)?], &p, ((*n as u32).div_ceil(16), r.div_ceil(16), 1), (16, 16, 1))
            }
            Op::GroupedMatmulIq2Xxs { ids, e, n, k } => {
                self.run_grouped_iq2(true, false, self.raw(ins[0])?, self.raw(ins[1])?, ids, self.raw(out)?, *e, *n, *k)
            }
            Op::GroupedMatmulIq2S { ids, e, n, k } => {
                self.run_grouped_iq2(false, false, self.raw(ins[0])?, self.raw(ins[1])?, ids, self.raw(out)?, *e, *n, *k)
            }
            Op::LeanHead { targets, chunk, cap } => {
                self.run_lean_head_fwd(ins[0], ins[1], None, targets, *chunk, *cap, out)
            }
            Op::LeanHeadSpecial { targets, chunk, cap, special_start } => {
                self.run_lean_head_fwd(ins[0], ins[1], Some((*special_start, ins[2])), targets, *chunk, *cap, out)
            }
        }
    }

    fn backward_inner(&mut self, op: &Op, ins: &[&Tensor], gout: &Tensor, gins: &[Option<&Tensor>]) -> Result<()> {
        let d = self.dummy;
        let res: Result<()> = match op {
            Op::Matmul { ta, tb } => {
                if ins[0].dtype != DType::F32 || ins[1].dtype != DType::F32 || gout.dtype != DType::F32 {
                    return Err(err(format!(
                        "metal matmul backward requires F32 tensors, got in0={:?} in1={:?} gout={:?}",
                        ins[0].dtype, ins[1].dtype, gout.dtype
                    )));
                }
                let (m, k, _, n) = mm_dims(&ins[0].shape, *ta, &ins[1].shape, *tb);
                let (a, b, g) = (self.raw(ins[0])?, self.raw(ins[1])?, self.raw(gout)?);
                if let Some(ga) = gins[0] {
                    if *ta {
                        // a is [K, M]; ga += op(b) @ g^T -> [K, M]
                        self.run_mm(b, g, self.raw(ga)?, k, m, n, 1, *tb, true, true)?;
                    } else {
                        // a is [M, K]; ga += g @ op(b)^T -> [M, K]
                        self.run_mm(g, b, self.raw(ga)?, m, k, n, 1, false, !*tb, true)?;
                    }
                }
                if let Some(gb) = gins[1] {
                    if *tb {
                        // b is [N, K]; gb += g^T @ op(a) -> [N, K]
                        self.run_mm(g, a, self.raw(gb)?, n, k, m, 1, true, *ta, true)?;
                    } else {
                        // b is [K, N]; gb += op(a)^T @ g -> [K, N]
                        self.run_mm(a, g, self.raw(gb)?, k, n, m, 1, !*ta, false, true)?;
                    }
                }
                Ok(())
            }
            Op::Bmm { ta, tb } => {
                let batch: usize = ins[0].shape[..ins[0].shape.len() - 2].iter().product();
                let (m, k, _, n) = mm_dims(&ins[0].shape, *ta, &ins[1].shape, *tb);
                let (a, b, g) = (self.raw(ins[0])?, self.raw(ins[1])?, self.raw(gout)?);
                if let Some(ga) = gins[0] {
                    if *ta {
                        self.run_mm(b, g, self.raw(ga)?, k, m, n, batch, *tb, true, true)?;
                    } else {
                        self.run_mm(g, b, self.raw(ga)?, m, k, n, batch, false, !*tb, true)?;
                    }
                }
                if let Some(gb) = gins[1] {
                    if *tb {
                        self.run_mm(g, a, self.raw(gb)?, n, k, m, batch, true, *ta, true)?;
                    } else {
                        self.run_mm(a, g, self.raw(gb)?, k, n, m, batch, !*ta, false, true)?;
                    }
                }
                Ok(())
            }
            Op::Add => {
                let n = numel(&gout.shape) as u32;
                if let Some(ga) = gins[0] {
                    self.run_elt(self.raw(gout)?, d, d, self.raw(ga)?, EltParams { mode: 0, n, accum: 1, ..Default::default() })?;
                }
                if let Some(gb) = gins[1] {
                    let blen = numel(&ins[1].shape) as u32;
                    let outer = n / blen;
                    self.run_elt(self.raw(gout)?, d, d, self.raw(gb)?, EltParams { mode: 16, n: blen, a: outer, b: 0, accum: 1, ..Default::default() })?;
                }
                Ok(())
            }
            Op::Mul => {
                let n = numel(&gout.shape) as u32;
                let blen = numel(&ins[1].shape) as u32;
                if let Some(ga) = gins[0] {
                    self.run_elt(self.raw(gout)?, self.raw(ins[1])?, d, self.raw(ga)?, EltParams { mode: 2, n, a: blen, accum: 1, ..Default::default() })?;
                }
                if let Some(gb) = gins[1] {
                    let outer = n / blen;
                    self.run_elt(self.raw(gout)?, self.raw(ins[0])?, d, self.raw(gb)?, EltParams { mode: 16, n: blen, a: outer, b: 1, accum: 1, ..Default::default() })?;
                }
                Ok(())
            }
            Op::Scale(s) => {
                if let Some(gx) = gins[0] {
                    let n = numel(&gout.shape) as u32;
                    self.run_elt(self.raw(gout)?, d, d, self.raw(gx)?, EltParams { mode: 3, n, s: *s as f32, accum: 1, ..Default::default() })?;
                }
                Ok(())
            }
            Op::Silu => {
                if let Some(gx) = gins[0] {
                    let n = numel(&gout.shape) as u32;
                    self.run_elt(self.raw(ins[0])?, self.raw(gout)?, d, self.raw(gx)?, EltParams { mode: 5, n, accum: 1, ..Default::default() })?;
                }
                Ok(())
            }
            Op::Sigmoid => {
                if let Some(gx) = gins[0] {
                    let n = numel(&gout.shape) as u32;
                    self.run_elt(self.raw(ins[0])?, self.raw(gout)?, d, self.raw(gx)?, EltParams { mode: 7, n, accum: 1, ..Default::default() })?;
                }
                Ok(())
            }
            Op::Softcap { cap } => {
                if let Some(gx) = gins[0] {
                    let n = numel(&gout.shape) as u32;
                    self.run_elt(self.raw(ins[0])?, self.raw(gout)?, d, self.raw(gx)?, EltParams { mode: 9, n, s: *cap as f32, accum: 1, ..Default::default() })?;
                }
                Ok(())
            }
            Op::Gelu => {
                if let Some(gx) = gins[0] {
                    let n = numel(&gout.shape) as u32;
                    self.run_elt(self.raw(ins[0])?, self.raw(gout)?, d, self.raw(gx)?, EltParams { mode: 11, n, accum: 1, ..Default::default() })?;
                }
                Ok(())
            }
            Op::Abs => {
                if let Some(gx) = gins[0] {
                    let n = numel(&gout.shape) as u32;
                    self.run_elt(self.raw(ins[0])?, self.raw(gout)?, d, self.raw(gx)?, EltParams { mode: 13, n, accum: 1, ..Default::default() })?;
                }
                Ok(())
            }
            Op::Mask { kind } => {
                if let Some(gx) = gins[0] {
                    let n = numel(&gout.shape) as u32;
                    let tq = gout.shape[gout.shape.len() - 2] as u32;
                    let tk = gout.shape[gout.shape.len() - 1] as u32;
                    let (c, d_win, off, kb) = match kind {
                        MaskKind::Causal { offset } => (0u32, 0u32, *offset as f32, d),
                        MaskKind::Sliding { window, offset } => (1u32, *window as u32, *offset as f32, d),
                        MaskKind::Keep(bits) => {
                            let kf: Vec<f32> = bits.iter().map(|&b| if b { 1.0 } else { 0.0 }).collect();
                            let kb = self.upload_f32_retained(&kf)?;
                            (2u32, 0u32, 0.0f32, kb)
                        }
                    };
                    self.run_elt(self.raw(gout)?, kb, d, self.raw(gx)?, EltParams { mode: 15, n, a: tq, b: tk, c, d: d_win, u: off, accum: 1, ..Default::default() })?;
                }
                Ok(())
            }
            Op::Reshape { .. } => {
                if let Some(gx) = gins[0] {
                    let n = numel(&gout.shape) as u32;
                    self.run_elt(self.raw(gout)?, d, d, self.raw(gx)?, EltParams { mode: 0, n, accum: 1, ..Default::default() })?;
                }
                Ok(())
            }
            Op::Permute { perm } => {
                if let Some(gx) = gins[0] {
                    let mut inv = vec![0usize; perm.len()];
                    for (i, &p) in perm.iter().enumerate() {
                        inv[p] = i;
                    }
                    self.run_permute(self.raw(gout)?, self.raw(gx)?, &gout.shape, &inv, true)?;
                }
                Ok(())
            }
            Op::ClampSwiGlu { gate_max, up_lim, alpha } => {
                let n = numel(&gout.shape) as u32;
                if let Some(gg) = gins[0] {
                    self.run_elt(self.raw(ins[0])?, self.raw(ins[1])?, self.raw(gout)?, self.raw(gg)?, EltParams { mode: 18, n, s: *gate_max as f32, t: *up_lim as f32, u: *alpha as f32, accum: 1, ..Default::default() })?;
                }
                if let Some(gu) = gins[1] {
                    self.run_elt(self.raw(ins[0])?, self.raw(ins[1])?, self.raw(gout)?, self.raw(gu)?, EltParams { mode: 19, n, s: *gate_max as f32, t: *up_lim as f32, u: *alpha as f32, accum: 1, ..Default::default() })?;
                }
                Ok(())
            }
            Op::RmsNorm { eps } => {
                if let Some(gx) = gins[0] {
                    let cols = *ins[0].shape.last().unwrap();
                    let rows = numel(&ins[0].shape) / cols;
                    self.run_rows(self.raw(ins[0])?, self.raw(gout)?, d, self.raw(gx)?, RowParams { mode: 1, rows: rows as u32, cols: cols as u32, eps: *eps as f32, ..Default::default() })?;
                }
                Ok(())
            }
            Op::Attention { scale } => {
                let (h, t, dim) = (ins[0].shape[0], ins[0].shape[1], ins[0].shape[2]);
                let (q_raw, k_raw, v_raw, g_raw) = (self.raw(ins[0])?, self.raw(ins[1])?, self.raw(ins[2])?, self.raw(gout)?);
                let (scores, probs) = self.attn_causal_probs(q_raw, k_raw, h, t, dim, *scale)?;
                if let Some(gv) = gins[2] {
                    self.run_mm(probs, g_raw, self.raw(gv)?, t, dim, t, h, true, false, true)?;
                }
                if gins[0].is_some() || gins[1].is_some() {
                    let n = (h * t * t) as u32;
                    let rows = (h * t) as u32;
                    let dp = self.alloc_scratch(h * t * t * 4)?;
                    self.run_mm(g_raw, v_raw, dp, t, t, dim, h, false, true, false)?;
                    let ds_sm = self.alloc_scratch(h * t * t * 4)?;
                    self.run_elt(d, d, d, ds_sm, EltParams { mode: 3, n, s: 0.0, ..Default::default() })?;
                    let per_row = self.alloc_scratch(h * t * 4)?;
                    let p = SoftmaxSinkBwdParams {
                        rows,
                        cols: t as u32,
                        rows_per_head: t as u32,
                        has_sink: 0,
                        want_dx: 1,
                        want_dsink: 0,
                    };
                    let tg = if t <= 64 { 64 } else if t <= 128 { 128 } else { 256 };
                    self.dispatch("softmax_sink_bwd_f32", &[scores, d, dp, ds_sm, per_row], &p, (rows, 1, 1), (tg, 1, 1))?;
                    let ds_masked = self.alloc_scratch(h * t * t * 4)?;
                    self.run_elt(ds_sm, d, d, ds_masked, EltParams { mode: 15, n, a: t as u32, b: t as u32, c: 0, d: 0, u: 0.0, accum: 0, ..Default::default() })?;
                    let ds = self.alloc_scratch(h * t * t * 4)?;
                    self.run_elt(ds_masked, d, d, ds, EltParams { mode: 3, n, s: *scale as f32, ..Default::default() })?;
                    if let Some(gq) = gins[0] {
                        self.run_mm(ds, k_raw, self.raw(gq)?, t, dim, t, h, false, false, true)?;
                    }
                    if let Some(gk) = gins[1] {
                        self.run_mm(ds, q_raw, self.raw(gk)?, t, dim, t, h, true, false, true)?;
                    }
                }
                Ok(())
            }
            Op::SoftmaxSink => {
                let cols = *ins[0].shape.last().unwrap();
                let rows = numel(&ins[0].shape) / cols;
                let has_sink = ins.len() == 2;
                let heads = if has_sink { ins[1].shape[0] } else { 1 };
                let rph = rows / heads;
                let want_dx = gins[0].is_some();
                let want_dsink = has_sink && gins.get(1).and_then(|x| *x).is_some();
                if want_dx || want_dsink {
                    let sink_buf = if has_sink { self.raw(ins[1])? } else { d };
                    let dx_buf = if let Some(gx) = gins[0] { self.raw(gx)? } else { d };
                    let per_row = self.alloc_scratch(rows * 4)?;
                    let p = SoftmaxSinkBwdParams {
                        rows: rows as u32,
                        cols: cols as u32,
                        rows_per_head: rph as u32,
                        has_sink: u32::from(has_sink),
                        want_dx: u32::from(want_dx),
                        want_dsink: u32::from(want_dsink),
                    };
                    let tg = if cols <= 64 { 64 } else if cols <= 128 { 128 } else { 256 };
                    self.dispatch("softmax_sink_bwd_f32", &[self.raw(ins[0])?, sink_buf, self.raw(gout)?, dx_buf, per_row], &p, (rows as u32, 1, 1), (tg, 1, 1))?;
                    if let Some(gs) = gins.get(1).and_then(|x| *x) {
                        let rp = ReduceHeadsParams { heads: heads as u32, rows_per_head: rph as u32 };
                        self.dispatch("reduce_dsink_f32", &[per_row, self.raw(gs)?], &rp, ((heads as u32).div_ceil(64), 1, 1), (64, 1, 1))?;
                    }
                }
                Ok(())
            }
            Op::LogSoftmax { .. } => {
                if let Some(gx) = gins[0] {
                    let cols = *ins[0].shape.last().unwrap();
                    let rows = numel(&ins[0].shape) / cols;
                    self.run_rows(self.raw(ins[0])?, self.raw(gout)?, d, self.raw(gx)?, RowParams { mode: 5, rows: rows as u32, cols: cols as u32, ..Default::default() })?;
                }
                Ok(())
            }
            Op::L2Clip { thr, eps } => {
                if let Some(gx) = gins[0] {
                    let cols = *ins[0].shape.last().unwrap();
                    let rows = numel(&ins[0].shape) / cols;
                    self.run_rows(self.raw(ins[0])?, self.raw(gout)?, d, self.raw(gx)?, RowParams { mode: 7, rows: rows as u32, cols: cols as u32, eps: *eps as f32, thr: *thr as f32, ..Default::default() })?;
                }
                Ok(())
            }
            Op::SumNorm { eps } => {
                if let Some(gx) = gins[0] {
                    let cols = *ins[0].shape.last().unwrap();
                    let rows = numel(&ins[0].shape) / cols;
                    self.run_rows(self.raw(ins[0])?, self.raw(gout)?, d, self.raw(gx)?, RowParams { mode: 9, rows: rows as u32, cols: cols as u32, eps: *eps as f32, ..Default::default() })?;
                }
                Ok(())
            }
            Op::LayerNorm { eps } => {
                if let Some(gx) = gins[0] {
                    let cols = *ins[0].shape.last().unwrap();
                    let rows = numel(&ins[0].shape) / cols;
                    self.run_rows(self.raw(ins[0])?, self.raw(gout)?, d, self.raw(gx)?, RowParams { mode: 11, rows: rows as u32, cols: cols as u32, eps: *eps as f32, ..Default::default() })?;
                }
                Ok(())
            }
            Op::GetRows { ids } => {
                if let Some(gt) = gins[0] {
                    let id_buf = self.upload_u32_retained(ids)?;
                    let n = ids.len() as u32;
                    let dim = ins[0].shape[1] as u32;
                    let p = IndexParams { mode: 1, n, d: dim, ..Default::default() };
                    self.dispatch("index_f32", &[self.raw(gout)?, d, id_buf, self.raw(gt)?], &p, ((n * dim).div_ceil(256), 1, 1), (256, 1, 1))?;
                }
                Ok(())
            }
            Op::ScatterAdd { ids } => {
                if let Some(gb) = gins[0] {
                    let total = numel(&gout.shape) as u32;
                    self.run_elt(self.raw(gout)?, d, d, self.raw(gb)?, EltParams { mode: 0, n: total, accum: 1, ..Default::default() })?;
                }
                if let Some(gs) = gins[1] {
                    let id_buf = self.upload_u32_retained(ids)?;
                    let n = ids.len() as u32;
                    let dim = ins[1].shape[1] as u32;
                    let tmp = self.alloc_scratch((n * dim) as usize * 4)?;
                    let p = IndexParams { mode: 0, n, d: dim, ..Default::default() };
                    self.dispatch("index_f32", &[self.raw(gout)?, d, id_buf, tmp], &p, ((n * dim).div_ceil(256), 1, 1), (256, 1, 1))?;
                    self.run_elt(tmp, d, d, self.raw(gs)?, EltParams { mode: 0, n: n * dim, accum: 1, ..Default::default() })?;
                }
                Ok(())
            }
            Op::GatherTarget { ids } => {
                if let Some(gx) = gins[0] {
                    let id_buf = self.upload_u32_retained(ids)?;
                    let n = ids.len() as u32;
                    let v = ins[0].shape[1] as u32;
                    let p = IndexParams { mode: 3, n, d: v, ..Default::default() };
                    self.dispatch("index_f32", &[self.raw(gout)?, d, id_buf, self.raw(gx)?], &p, (n.div_ceil(256), 1, 1), (256, 1, 1))?;
                }
                Ok(())
            }
            Op::Concat => {
                let da = *ins[0].shape.last().unwrap() as u32;
                let db = *ins[1].shape.last().unwrap() as u32;
                let lead = (numel(&ins[0].shape) / da as usize) as u32;
                if let Some(ga) = gins[0] {
                    let p = IndexParams { mode: 6, n: lead, d: da, d2: db, ..Default::default() };
                    self.dispatch("index_f32", &[self.raw(gout)?, d, d, self.raw(ga)?], &p, ((lead * da).div_ceil(256), 1, 1), (256, 1, 1))?;
                }
                if let Some(gb) = gins[1] {
                    let p = IndexParams { mode: 7, n: lead, d: da, d2: db, ..Default::default() };
                    self.dispatch("index_f32", &[self.raw(gout)?, d, d, self.raw(gb)?], &p, ((lead * db).div_ceil(256), 1, 1), (256, 1, 1))?;
                }
                Ok(())
            }
            Op::MeanRows => {
                if let Some(gx) = gins[0] {
                    let rank = ins[0].shape.len();
                    let dim = ins[0].shape[rank - 1] as u32;
                    let t = ins[0].shape[rank - 2] as u32;
                    let lead: usize = ins[0].shape[..rank - 2].iter().product();
                    let p = IndexParams { mode: 9, n: lead as u32, d: dim, d2: t, ..Default::default() };
                    let total = (lead as u32) * t * dim;
                    self.dispatch("index_f32", &[self.raw(gout)?, d, d, self.raw(gx)?], &p, (total.div_ceil(256), 1, 1), (256, 1, 1))?;
                }
                Ok(())
            }
            Op::Rope { pos, theta, neox } => {
                if let Some(gx) = gins[0] {
                    let (t, h, dim) = (ins[0].shape[0] as u32, ins[0].shape[1] as u32, ins[0].shape[2] as u32);
                    let pos_buf = self.upload_i64_retained(pos)?;
                    let p = RopeParams { t, h, d: dim, neox: u32::from(*neox), backward: 1, use_table: 0, theta: *theta as f32, accum: 1 };
                    let total = t * h * (dim / 2);
                    self.dispatch("rope_f32", &[self.raw(gout)?, pos_buf, d, self.raw(gx)?], &p, (total.div_ceil(256), 1, 1), (256, 1, 1))?;
                }
                Ok(())
            }
            Op::RopeTable => {
                if let Some(gx) = gins[0] {
                    let (t, h, dim) = (ins[0].shape[0] as u32, ins[0].shape[1] as u32, ins[0].shape[2] as u32);
                    let p = RopeParams { t, h, d: dim, neox: 1, backward: 1, use_table: 1, theta: 0.0, accum: 1 };
                    let total = t * h * (dim / 2);
                    self.dispatch("rope_f32", &[self.raw(gout)?, d, self.raw(ins[1])?, self.raw(gx)?], &p, (total.div_ceil(256), 1, 1), (256, 1, 1))?;
                }
                Ok(())
            }
            Op::ConvShort => {
                let (t, c, k) = (ins[0].shape[0] as u32, ins[0].shape[1] as u32, ins[1].shape[1] as u32);
                if let Some(gx) = gins[0] {
                    let p = SconvParams { t, c, k, mode: 1 };
                    self.dispatch("sconv_f32", &[self.raw(ins[0])?, self.raw(ins[1])?, self.raw(gout)?, self.raw(gx)?], &p, ((t * c).div_ceil(256), 1, 1), (256, 1, 1))?;
                }
                if let Some(gw) = gins[1] {
                    let p = SconvParams { t, c, k, mode: 2 };
                    self.dispatch("sconv_f32", &[self.raw(ins[0])?, self.raw(ins[1])?, self.raw(gout)?, self.raw(gw)?], &p, ((c * k).div_ceil(256), 1, 1), (256, 1, 1))?;
                }
                Ok(())
            }
            Op::GroupedMatmul { ids, tw } => {
                let r = ins[0].shape[0] as u32;
                let k = ins[0].shape[1] as u32;
                let e = ins[1].shape[0] as u32;
                let n = (if *tw { ins[1].shape[1] } else { ins[1].shape[2] }) as u32;
                let id_buf = self.upload_u32_retained(ids)?;
                if let Some(gx) = gins[0] {
                    let p = GroupedParams { r, e, k, n, tw: u32::from(*tw), mode: 1 };
                    self.dispatch("grouped_mm_f32", &[self.raw(gout)?, self.raw(ins[1])?, id_buf, self.raw(gx)?], &p, (k.div_ceil(16), r.div_ceil(16), 1), (16, 16, 1))?;
                }
                if let Some(gw) = gins[1] {
                    let p = GroupedParams { r, e, k, n, tw: u32::from(*tw), mode: 2 };
                    self.dispatch("grouped_mm_f32", &[self.raw(ins[0])?, self.raw(gout)?, id_buf, self.raw(gw)?], &p, ((k * n).div_ceil(16), e.div_ceil(16), 1), (16, 16, 1))?;
                }
                Ok(())
            }
            Op::GroupedMatmulMxfp4 { ids, e, n, k } => {
                if gins.get(1).and_then(|x| *x).is_some() {
                    return Err(err("grouped_matmul_mxfp4: packed MXFP4 experts are frozen (no dW)"));
                }
                if let Some(gx) = gins[0] {
                    let r = ins[0].shape[0] as u32;
                    let id_buf = self.upload_u32_retained(ids)?;
                    let p = GroupedParams { r, e: *e as u32, k: *k as u32, n: *n as u32, tw: 1, mode: 1 };
                    self.dispatch("grouped_mm_mxfp4_f32", &[self.raw(gout)?, self.raw(ins[1])?, id_buf, self.raw(gx)?], &p, ((*k as u32).div_ceil(16), r.div_ceil(16), 1), (16, 16, 1))?;
                }
                Ok(())
            }
            Op::GroupedMatmulIq2Xxs { ids, e, n, k } => {
                if gins.get(1).and_then(|x| *x).is_some() {
                    return Err(err("grouped_matmul_iq2_xxs: packed IQ2_XXS experts are frozen (no dW)"));
                }
                if let Some(gx) = gins[0] {
                    self.run_grouped_iq2(true, true, self.raw(gout)?, self.raw(ins[1])?, ids, self.raw(gx)?, *e, *n, *k)?;
                }
                Ok(())
            }
            Op::GroupedMatmulIq2S { ids, e, n, k } => {
                if gins.get(1).and_then(|x| *x).is_some() {
                    return Err(err("grouped_matmul_iq2_s: packed IQ2_S experts are frozen (no dW)"));
                }
                if let Some(gx) = gins[0] {
                    self.run_grouped_iq2(false, true, self.raw(gout)?, self.raw(ins[1])?, ids, self.raw(gx)?, *e, *n, *k)?;
                }
                Ok(())
            }
            Op::LeanHead { targets, chunk, cap } => {
                self.run_lean_head_bwd(ins[0], ins[1], None, targets, *chunk, *cap, gout, gins[0], gins[1], None)
            }
            Op::LeanHeadSpecial { targets, chunk, cap, special_start } => {
                self.run_lean_head_bwd(
                    ins[0],
                    ins[1],
                    Some((*special_start, ins[2])),
                    targets,
                    *chunk,
                    *cap,
                    gout,
                    gins[0],
                    gins[1],
                    gins[2],
                )
            }
        };
        if res.is_ok() && std::env::var_os("INCUBATOR_NAN_CHECK").is_some() {
            for (gi, gopt) in gins.iter().enumerate() {
                if let Some(gt) = gopt {
                    let vals = self.download_f32(gt)?;
                    if let Some((pos, v)) = vals.iter().enumerate().find(|(_, v)| !v.is_finite()) {
                        let shapes: Vec<_> = ins.iter().map(|t| t.shape.clone()).collect();
                        eprintln!("[NAN-CHECK] FIRST NON-FINITE in backward op={} gin[{gi}] pos={pos} val={v} in_shapes={shapes:?} gout_shape={:?}", op.name(), gout.shape);
                        return Err(err(format!("non-finite gradient in backward op={} gin[{gi}] val={v}", op.name())));
                    }
                }
            }
        }
        res
    }
}

impl Device for MetalDevice {
    fn arena(&self) -> &Arena {
        &self.arena
    }

    fn arena_mut(&mut self) -> &mut Arena {
        &mut self.arena
    }

    fn alloc(&mut self, name: &str, shape: &[usize], dtype: DType, life: Life) -> Result<Tensor> {
        if !matches!(dtype, DType::F32 | DType::F16 | DType::U8) {
            return Err(err(format!("metal alloc: unsupported dtype {dtype:?} (F32, F16, and U8 supported)")));
        }
        let n = numel(shape);
        let bytes = n * dtype.size();
        let id = self.arena.alloc(name, bytes, life)?;
        let reusable = life == Life::Step && bytes <= MAX_POOL_BUF_BYTES;
        // Forward op outputs (`op#seq`, never `grad:*`) are completely overwritten before read;
        // grad buffers (`grad:*`, including `grad:op#seq`) and leaves must be zero-initialized.
        let zero_init = name.starts_with("grad:") || !name.contains('#');
        let buf = match self.alloc_owned(bytes, dtype, reusable, zero_init) {
            Ok(b) => b,
            Err(e) => {
                let _ = self.arena.free(id);
                return Err(e);
            }
        };
        self.bufs.insert(id, buf);
        Ok(Tensor { id, shape: shape.to_vec(), dtype })
    }

    fn free(&mut self, id: BufId) -> Result<()> {
        self.arena.free(id)?;
        if let Some(buf) = self.bufs.remove(&id) {
            let need_flush = {
                let mut b = self.batch.borrow_mut();
                if !b.active.is_null() {
                    b.retained_bytes = b.retained_bytes.saturating_add(buf.alloc_bytes);
                    b.retained.push(buf);
                    b.retained_bytes >= MAX_RETAINED_BYTES
                } else {
                    drop(b);
                    self.step_pool.borrow_mut().put(buf);
                    false
                }
            };
            if need_flush {
                self.flush_batch()?;
            }
        }
        Ok(())
    }

    fn upload(&mut self, t: &Tensor, data: &[f64]) -> Result<()> {
        self.flush_batch()?;
        let buf = self.bufs.get_mut(&t.id).ok_or_else(|| err(format!("no metal buffer {}", t.id)))?;
        if buf.dtype != DType::F32 {
            return Err(err(format!("upload requires F32 buffer, got {:?}", buf.dtype)));
        }
        let dst = buf.as_f32_mut();
        if data.len() != dst.len() {
            return Err(err(format!("upload of {} values into {}", data.len(), dst.len())));
        }
        for (d, &v) in dst.iter_mut().zip(data) {
            *d = v as f32;
        }
        Ok(())
    }

    fn upload_f32(&mut self, t: &Tensor, data: &[f32]) -> Result<()> {
        self.flush_batch()?;
        let buf = self.bufs.get_mut(&t.id).ok_or_else(|| err(format!("no metal buffer {}", t.id)))?;
        if buf.dtype != DType::F32 {
            return Err(err(format!("upload_f32 requires F32 buffer, got {:?}", buf.dtype)));
        }
        let dst = buf.as_f32_mut();
        if data.len() != dst.len() {
            return Err(err(format!("upload_f32 of {} values into {}", data.len(), dst.len())));
        }
        dst.copy_from_slice(data);
        Ok(())
    }

    fn upload_bytes(&mut self, t: &Tensor, data: &[u8]) -> Result<()> {
        self.flush_batch()?;
        let buf = self.bufs.get_mut(&t.id).ok_or_else(|| err(format!("no metal buffer {}", t.id)))?;
        if !matches!(buf.dtype, DType::U8 | DType::F16) {
            return Err(err(format!("upload_bytes requires U8 or F16 buffer, got {:?}", buf.dtype)));
        }
        let dst = buf.as_u8_mut();
        if data.len() != dst.len() {
            return Err(err(format!("upload_bytes of {} into {}", data.len(), dst.len())));
        }
        dst.copy_from_slice(data);
        Ok(())
    }

    fn download(&self, t: &Tensor) -> Result<Vec<f64>> {
        self.flush_batch()?;
        let buf = self.bufs.get(&t.id).ok_or_else(|| err(format!("no metal buffer {}", t.id)))?;
        if buf.dtype != DType::F32 {
            return Err(err(format!("download requires F32 buffer, got {:?}", buf.dtype)));
        }
        Ok(buf.as_f32_slice().iter().map(|&v| v as f64).collect())
    }

    fn download_f32(&self, t: &Tensor) -> Result<Vec<f32>> {
        MetalDevice::download_f32(self, t)
    }

    fn flush(&mut self) -> Result<()> {
        self.flush_batch()
    }

    fn forward(&mut self, op: &Op, ins: &[&Tensor], out: &Tensor) -> Result<()> {
        let res = self.forward_inner(op, ins, out);
        if res.is_err() {
            self.abort_batch();
        }
        res
    }

    fn backward(&mut self, op: &Op, ins: &[&Tensor], gout: &Tensor, gins: &[Option<&Tensor>]) -> Result<()> {
        let res = self.backward_inner(op, ins, gout, gins);
        if res.is_err() {
            self.abort_batch();
        }
        res
    }
}

/// Apple Metal shared-memory buffer handle for `crate::slide::Device` (zero-copy layer sliding).
pub struct MetalSlideBuf {
    raw: *mut MtlBuf,
    bytes: usize,
}

impl MetalSlideBuf {
    pub fn as_bytes(&self) -> &[u8] {
        let ptr = unsafe { mtl_buf_ptr(self.raw) } as *const u8;
        unsafe { std::slice::from_raw_parts(ptr, self.bytes) }
    }
}

/// `crate::slide::Device` backed by Apple Metal unified memory (`MTLResourceStorageModeShared`).
pub struct MetalSlideDevice {
    ctx: *mut MtlCtx,
    live: u64,
    pub most_live: u64,
    pub uploads: u64,
}

impl MetalSlideDevice {
    pub fn new() -> Result<Self> {
        let src = CString::new(MSL_SOURCE).map_err(|e| err(format!("msl nul: {e}")))?;
        let mut err_buf = vec![0u8; 1024];
        let ctx = unsafe { mtl_init(src.as_ptr(), err_buf.as_mut_ptr() as *mut c_char, err_buf.len()) };
        if ctx.is_null() {
            let msg = unsafe { CStr::from_ptr(err_buf.as_ptr() as *const c_char) }.to_string_lossy().into_owned();
            return Err(err(format!("metal slide init failed: {msg}")));
        }
        Ok(MetalSlideDevice { ctx, live: 0, most_live: 0, uploads: 0 })
    }
}

impl Drop for MetalSlideDevice {
    fn drop(&mut self) {
        if !self.ctx.is_null() {
            unsafe { mtl_destroy(self.ctx) };
            self.ctx = std::ptr::null_mut();
        }
    }
}

impl SlideDevice for MetalSlideDevice {
    type Buf = MetalSlideBuf;

    fn upload(&mut self, bytes: &[u8]) -> std::result::Result<MetalSlideBuf, SlideError> {
        let raw = unsafe { mtl_buf_alloc(self.ctx, bytes.len()) };
        if raw.is_null() {
            return Err(SlideError::Io(std::io::Error::new(
                std::io::ErrorKind::OutOfMemory,
                format!("metal slide alloc failed ({} B)", bytes.len()),
            )));
        }
        if !bytes.is_empty() {
            let ptr = unsafe { mtl_buf_ptr(raw) } as *mut u8;
            unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), ptr, bytes.len()) };
        }
        self.live += bytes.len() as u64;
        self.most_live = self.most_live.max(self.live);
        self.uploads += 1;
        Ok(MetalSlideBuf { raw, bytes: bytes.len() })
    }

    fn release(&mut self, buf: MetalSlideBuf) {
        self.live = self.live.saturating_sub(buf.bytes as u64);
        if !buf.raw.is_null() {
            unsafe { mtl_buf_free(buf.raw) };
        }
    }

    fn live_bytes(&self) -> u64 {
        self.live
    }
}

#[cfg(test)]
mod tests {
    use std::rc::Rc;

    use crate::core::{DType, Device, Life, MaskKind, Op, Tape};
    use crate::cpu::CpuDevice;

    use super::MetalDevice;

    fn max_abs_diff(a: &[f64], b: &[f64]) -> f64 {
        assert_eq!(a.len(), b.len());
        a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0f64, f64::max)
    }

    fn vals(n: usize, seed: u64) -> Vec<f64> {
        let mut s = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        (0..n)
            .map(|_| {
                s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                let u = ((s >> 33) as f64) / ((1u64 << 31) as f64);
                (u - 0.5) * 1.4
            })
            .collect()
    }

    fn check_op(name: &str, op: Op, shapes: &[&[usize]], inputs: &[Vec<f64>], tol: f64) {
        let mut cpu = Tape::new(CpuDevice::<f64>::new());
        let mut mtl = Tape::new(MetalDevice::new().expect("MetalDevice::new"));

        let mut c_ins = Vec::new();
        let mut m_ins = Vec::new();
        for (i, (&sh, v)) in shapes.iter().zip(inputs).enumerate() {
            c_ins.push(cpu.leaf(&format!("in{i}"), sh, DType::F32, v, Life::Step, true).unwrap());
            m_ins.push(mtl.leaf(&format!("in{i}"), sh, DType::F32, v, Life::Step, true).unwrap());
        }
        let c_refs: Vec<_> = c_ins.iter().collect();
        let m_refs: Vec<_> = m_ins.iter().collect();
        let c_out = cpu.op(op.clone(), &c_refs).unwrap();
        let m_out = mtl.op(op.clone(), &m_refs).unwrap();

        let cf = cpu.dev.download(&c_out).unwrap();
        let mf = mtl.dev.download(&m_out).unwrap();
        let fwd_err = max_abs_diff(&cf, &mf);
        assert!(fwd_err <= tol, "{name} fwd diff {fwd_err:.3e} > {tol:.3e}");

        let gout = vals(cf.len(), 777);
        cpu.backward(&c_out, Some(&gout)).unwrap();
        mtl.backward(&m_out, Some(&gout)).unwrap();
        for i in 0..inputs.len() {
            let cg = cpu.grad(&c_ins[i]).map(|t| cpu.dev.download(&t).unwrap()).unwrap_or_default();
            let mg = mtl.grad(&m_ins[i]).map(|t| mtl.dev.download(&t).unwrap()).unwrap_or_default();
            if !cg.is_empty() {
                let bwd_err = max_abs_diff(&cg, &mg);
                assert!(bwd_err <= tol, "{name} bwd in{i} diff {bwd_err:.3e} > {tol:.3e}");
            }
        }
    }

    #[test]
    fn metal_device_opens_and_reports_unified_memory() {
        let dev = MetalDevice::new().expect("MetalDevice opens on Apple Silicon");
        assert!(!dev.device_name.is_empty());
        assert!(dev.max_working_set_bytes > 0);
        println!("Metal device: {} ({:.1} GiB max working set, unified={})", dev.device_name, dev.max_working_set_bytes as f64 / 1e9, dev.unified_memory);
    }

    #[test]
    fn metal_parity_matmul_small_and_simd_large() {
        // Small path (16x16), skinny-M SIMD path (m < 32 with n,k >= 32), and large SIMD path (32x32)
        for &(m, k, n) in &[(1, 64, 48), (7, 11, 5), (7, 64, 96), (19, 96, 64), (31, 67, 53), (64, 96, 48), (37, 67, 53)] {
            for &(ta, tb) in &[(false, false), (false, true), (true, false), (true, true)] {
                let sa = if ta { [k, m] } else { [m, k] };
                let sb = if tb { [n, k] } else { [k, n] };
                check_op(
                    &format!("mm_{m}x{k}x{n}_ta{ta}_tb{tb}"),
                    Op::Matmul { ta, tb },
                    &[&sa, &sb],
                    &[vals(m * k, 11), vals(k * n, 23)],
                    2e-4,
                );
            }
        }
        check_op("bmm_4x35x40x33", Op::Bmm { ta: false, tb: true }, &[&[4, 35, 40], &[4, 33, 40]], &[vals(4 * 35 * 40, 31), vals(4 * 33 * 40, 37)], 2e-4);
    }

    #[test]
    fn metal_parity_all_core_ops_fwd_and_bwd() {
        check_op("add_bcast", Op::Add, &[&[4, 16], &[16]], &[vals(64, 1), vals(16, 2)], 1e-5);
        check_op("mul_bcast", Op::Mul, &[&[4, 16], &[16]], &[vals(64, 3), vals(16, 4)], 1e-5);
        check_op("scale", Op::Scale(0.37), &[&[4, 16]], &[vals(64, 5)], 1e-5);
        check_op("silu", Op::Silu, &[&[4, 32]], &[vals(128, 6)], 1e-5);
        check_op("sigmoid", Op::Sigmoid, &[&[4, 32]], &[vals(128, 7)], 1e-5);
        check_op("softcap", Op::Softcap { cap: 30.0 }, &[&[4, 32]], &[vals(128, 8)], 1e-5);
        check_op("gelu", Op::Gelu, &[&[4, 32]], &[vals(128, 9)], 2e-5);
        check_op("abs", Op::Abs, &[&[4, 32]], &[vals(128, 10)], 1e-5);
        check_op("rms_norm", Op::RmsNorm { eps: 1e-5 }, &[&[8, 64]], &[vals(512, 11)], 2e-5);
        check_op("layer_norm", Op::LayerNorm { eps: 1e-5 }, &[&[8, 64]], &[vals(512, 12)], 2e-5);
        check_op("softmax_plain", Op::SoftmaxSink, &[&[6, 32]], &[vals(192, 13)], 2e-5);
        check_op("softmax_sink", Op::SoftmaxSink, &[&[3, 4, 16], &[3]], &[vals(192, 14), vals(3, 15)], 2e-5);
        check_op("log_softmax", Op::LogSoftmax { chunk: 4 }, &[&[6, 32]], &[vals(192, 16)], 2e-5);
        check_op("l2_clip", Op::L2Clip { thr: 1.5, eps: 1e-6 }, &[&[8, 16]], &[vals(128, 17)], 2e-5);
        let pos_vals: Vec<f64> = vals(64, 18).into_iter().map(|v| v.abs() + 0.1).collect();
        check_op("sum_norm", Op::SumNorm { eps: 1e-6 }, &[&[8, 8]], &[pos_vals], 2e-5);
        check_op("mask_sliding", Op::Mask { kind: MaskKind::Sliding { window: 4, offset: 2 } }, &[&[2, 6, 8]], &[vals(96, 19)], 1e-5);
        check_op("permute", Op::Permute { perm: Rc::from([0usize, 2, 1, 3]) }, &[&[2, 3, 4, 5]], &[vals(120, 20)], 1e-5);
        check_op("concat", Op::Concat, &[&[4, 7], &[4, 9]], &[vals(28, 21), vals(36, 22)], 1e-5);
        check_op("mean_rows", Op::MeanRows, &[&[3, 5, 8]], &[vals(120, 23)], 1e-5);
        check_op("rope_neox", Op::Rope { pos: Rc::from([0i64, 1, 2, 5]), theta: 10000.0, neox: true }, &[&[4, 3, 16]], &[vals(192, 24)], 2e-5);
        check_op("sconv", Op::ConvShort, &[&[8, 16], &[16, 4]], &[vals(128, 25), vals(64, 26)], 2e-5);
        check_op("clamp_swiglu", Op::ClampSwiGlu { gate_max: 7.0, up_lim: 7.0, alpha: 1.702 }, &[&[4, 32], &[4, 32]], &[vals(128, 27), vals(128, 28)], 2e-5);
        check_op("get_rows", Op::GetRows { ids: Rc::from([3u32, 0, 3, 1]) }, &[&[5, 16]], &[vals(80, 29)], 1e-5);
        check_op("scatter_add", Op::ScatterAdd { ids: Rc::from([2u32, 0, 2, 1]) }, &[&[4, 16], &[4, 16]], &[vals(64, 30), vals(64, 31)], 1e-5);
        check_op("gather_target", Op::GatherTarget { ids: Rc::from([3u32, 1, 5, 0]) }, &[&[4, 8]], &[vals(32, 32)], 1e-5);
        check_op("grouped_mm_tw", Op::GroupedMatmul { ids: Rc::from([2u32, 0, 2, 1, 0]), tw: true }, &[&[5, 16], &[3, 12, 16]], &[vals(80, 33), vals(3 * 12 * 16, 34)], 1e-4);
        check_op("lean_head_cap", Op::LeanHead { targets: Rc::from([5u32, 12, 0, 19, 7]), chunk: 2, cap: Some(30.0) }, &[&[5, 16], &[24, 16]], &[vals(80, 35), vals(24 * 16, 36)], 1e-4);
    }

    #[test]
    fn metal_parity_grouped_iq2_xxs_and_iq2_s_fwd_and_dx() {
        let (r, e, n, k) = (5usize, 3usize, 12usize, 256usize);
        let ids: Rc<[u32]> = Rc::from([2u32, 0, 2, 1, 0]);
        let x = vals(r * k, 91);
        let gout = vals(r * n, 97);

        // Deterministic non-zero packed IQ2_XXS blocks (d = 0.01f16)
        let mut xxs_blocks = vec![0u8; e * n * (k / 256) * crate::inkling2::iq2::IQ2_XXS_BLOCK_BYTES];
        let d_bits = half::f16::from_f32(0.01).to_le_bytes();
        for (bi, blk) in xxs_blocks.chunks_exact_mut(crate::inkling2::iq2::IQ2_XXS_BLOCK_BYTES).enumerate() {
            blk[0] = d_bits[0];
            blk[1] = d_bits[1];
            for j in 2..blk.len() {
                blk[j] = ((bi * 31 + j * 17 + 5) & 0xff) as u8;
            }
        }
        // Deterministic non-zero packed IQ2_S blocks (d = 0.01f16)
        let mut s_blocks = vec![0u8; e * n * (k / 256) * crate::inkling2::iq2::IQ2_S_BLOCK_BYTES];
        for (bi, blk) in s_blocks.chunks_exact_mut(crate::inkling2::iq2::IQ2_S_BLOCK_BYTES).enumerate() {
            blk[0] = d_bits[0];
            blk[1] = d_bits[1];
            for j in 2..blk.len() {
                blk[j] = ((bi * 29 + j * 13 + 7) & 0xff) as u8;
            }
        }

        for (label, op, blocks) in [
            ("iq2_xxs", Op::GroupedMatmulIq2Xxs { ids: ids.clone(), e, n, k }, &xxs_blocks),
            ("iq2_s", Op::GroupedMatmulIq2S { ids: ids.clone(), e, n, k }, &s_blocks),
        ] {
            let mut cpu = Tape::new(CpuDevice::<f64>::new());
            let mut mtl = Tape::new(MetalDevice::new().unwrap());
            let cx = cpu.leaf("x", &[r, k], DType::F32, &x, Life::Step, true).unwrap();
            let mx = mtl.leaf("x", &[r, k], DType::F32, &x, Life::Step, true).unwrap();
            let cb = cpu.leaf_bytes("w", blocks, Life::Persistent).unwrap();
            let mb = mtl.leaf_bytes("w", blocks, Life::Persistent).unwrap();
            let cy = cpu.op(op.clone(), &[&cx, &cb]).unwrap();
            let my = mtl.op(op.clone(), &[&mx, &mb]).unwrap();
            let fwd_err = max_abs_diff(&cpu.dev.download(&cy).unwrap(), &mtl.dev.download(&my).unwrap());
            assert!(fwd_err <= 2e-4, "{label} fwd diff {fwd_err:.3e}");

            cpu.backward(&cy, Some(&gout)).unwrap();
            mtl.backward(&my, Some(&gout)).unwrap();
            let cdx = cpu.dev.download(&cpu.grad(&cx).unwrap()).unwrap();
            let mdx = mtl.dev.download(&mtl.grad(&mx).unwrap()).unwrap();
            let dx_err = max_abs_diff(&cdx, &mdx);
            assert!(dx_err <= 2e-4, "{label} dX diff {dx_err:.3e}");
        }
    }

    #[test]
    fn metal_parity_attention_op_fwd_and_bwd() {
        let (h, t, d) = (3usize, 7usize, 5usize);
        let q = vals(h * t * d, 101);
        let k = vals(h * t * d, 103);
        let v = vals(h * t * d, 107);
        let g = vals(h * t * d, 109);
        let scale = 1.0 / (d as f64).sqrt();

        let mut cpu = Tape::new(CpuDevice::<f64>::new());
        let mut mtl = Tape::new(MetalDevice::new().unwrap());
        let cq = cpu.leaf("q", &[h, t, d], DType::F32, &q, Life::Step, true).unwrap();
        let ck = cpu.leaf("k", &[h, t, d], DType::F32, &k, Life::Step, true).unwrap();
        let cv = cpu.leaf("v", &[h, t, d], DType::F32, &v, Life::Step, true).unwrap();
        let mq = mtl.leaf("q", &[h, t, d], DType::F32, &q, Life::Step, true).unwrap();
        let mk = mtl.leaf("k", &[h, t, d], DType::F32, &k, Life::Step, true).unwrap();
        let mv = mtl.leaf("v", &[h, t, d], DType::F32, &v, Life::Step, true).unwrap();

        let cy = cpu.op(Op::Attention { scale }, &[&cq, &ck, &cv]).unwrap();
        let my = mtl.op(Op::Attention { scale }, &[&mq, &mk, &mv]).unwrap();
        let fwd_err = max_abs_diff(&cpu.dev.download(&cy).unwrap(), &mtl.dev.download(&my).unwrap());
        assert!(fwd_err <= 2e-4, "attention fwd diff {fwd_err:.3e}");

        cpu.backward(&cy, Some(&g)).unwrap();
        mtl.backward(&my, Some(&g)).unwrap();
        for (name, cg, mg) in [
            ("dq", cpu.grad(&cq).unwrap(), mtl.grad(&mq).unwrap()),
            ("dk", cpu.grad(&ck).unwrap(), mtl.grad(&mk).unwrap()),
            ("dv", cpu.grad(&cv).unwrap(), mtl.grad(&mv).unwrap()),
        ] {
            let err = max_abs_diff(&cpu.dev.download(&cg).unwrap(), &mtl.dev.download(&mg).unwrap());
            assert!(err <= 2e-4, "attention {name} diff {err:.3e}");
        }
    }

    #[test]
    fn metal_lazy_batch_retained_free_and_drop_safety() {
        let mut cpu = CpuDevice::<f64>::new();
        let mut mtl = MetalDevice::new().unwrap();
        let x_data = vals(5 * 64, 301);
        let w1_data = vals(64 * 48, 302);
        let w2_data = vals(48 * 32, 303);

        let cx = cpu.alloc("x", &[5, 64], DType::F32, Life::Step).unwrap();
        let cw1 = cpu.alloc("w1", &[48, 64], DType::F32, Life::Persistent).unwrap();
        let cw2 = cpu.alloc("w2", &[32, 48], DType::F32, Life::Persistent).unwrap();
        let ch = cpu.alloc("h", &[5, 48], DType::F32, Life::Step).unwrap();
        let cs = cpu.alloc("s", &[5, 48], DType::F32, Life::Step).unwrap();
        let cy = cpu.alloc("y", &[5, 32], DType::F32, Life::Step).unwrap();
        cpu.upload(&cx, &x_data).unwrap();
        cpu.upload(&cw1, &w1_data).unwrap();
        cpu.upload(&cw2, &w2_data).unwrap();
        cpu.forward(&Op::Matmul { ta: false, tb: true }, &[&cx, &cw1], &ch).unwrap();
        cpu.forward(&Op::Silu, &[&ch], &cs).unwrap();
        cpu.forward(&Op::Matmul { ta: false, tb: true }, &[&cs, &cw2], &cy).unwrap();
        let want = cpu.download(&cy).unwrap();

        let mx = mtl.alloc("x", &[5, 64], DType::F32, Life::Step).unwrap();
        let mw1 = mtl.alloc("w1", &[48, 64], DType::F32, Life::Persistent).unwrap();
        let mw2 = mtl.alloc("w2", &[32, 48], DType::F32, Life::Persistent).unwrap();
        let mh = mtl.alloc("h", &[5, 48], DType::F32, Life::Step).unwrap();
        let ms = mtl.alloc("s", &[5, 48], DType::F32, Life::Step).unwrap();
        let my = mtl.alloc("y", &[5, 32], DType::F32, Life::Step).unwrap();
        mtl.upload(&mx, &x_data).unwrap();
        mtl.upload(&mw1, &w1_data).unwrap();
        mtl.upload(&mw2, &w2_data).unwrap();
        mtl.forward(&Op::Matmul { ta: false, tb: true }, &[&mx, &mw1], &mh).unwrap();
        mtl.forward(&Op::Silu, &[&mh], &ms).unwrap();
        // Free intermediates while batch is still open — must retain until flush!
        mtl.free(mx.id).unwrap();
        mtl.free(mh.id).unwrap();
        mtl.forward(&Op::Matmul { ta: false, tb: true }, &[&ms, &mw2], &my).unwrap();
        mtl.free(ms.id).unwrap();
        assert!(mtl.batch.borrow().dispatches >= 3, "ops should stay batched before download");

        let got = mtl.download(&my).unwrap();
        assert_eq!(mtl.batch.borrow().dispatches, 0, "download must flush active batch");
        let err = max_abs_diff(&want, &got);
        assert!(err <= 2e-4, "batched + early-free diff {err:.3e}");

        // Second device dropped with open uncommitted batch must abort cleanly
        let mut mtl2 = MetalDevice::new().unwrap();
        let a = mtl2.alloc("a", &[3, 64], DType::F32, Life::Step).unwrap();
        let b = mtl2.alloc("b", &[3, 64], DType::F32, Life::Step).unwrap();
        mtl2.upload(&a, &vals(3 * 64, 401)).unwrap();
        mtl2.forward(&Op::Silu, &[&a], &b).unwrap();
        assert!(mtl2.batch.borrow().dispatches >= 1);
        drop(mtl2);
    }

    #[test]
    fn metal_lean_head_error_aborts_batch_cleanly_without_uaf() {
        let mut mtl = MetalDevice::new().unwrap();
        let (t_len, d_dim, vocab) = (4usize, 32usize, 64usize);
        let h = mtl.alloc("h", &[t_len, d_dim], DType::F32, Life::Step).unwrap();
        let w = mtl.alloc("w", &[vocab, d_dim], DType::F32, Life::Persistent).unwrap();
        let gout = mtl.alloc("gout", &[t_len], DType::F32, Life::Step).unwrap();
        let stale_gw = mtl.alloc("gw", &[vocab, d_dim], DType::F32, Life::Step).unwrap();
        mtl.upload(&h, &vals(t_len * d_dim, 501)).unwrap();
        mtl.upload(&w, &vals(vocab * d_dim, 502)).unwrap();
        mtl.upload(&gout, &vals(t_len, 503)).unwrap();
        // Free gw before LeanHead backward so self.raw(gw_t)? fails AFTER chunk GPU dispatches are queued
        mtl.free(stale_gw.id).unwrap();

        let op = Op::LeanHead { targets: Rc::from(vec![1u32, 2, 3, 4]), chunk: 4, cap: None };
        let res = mtl.backward(&op, &[&h, &w], &gout, &[None, Some(&stale_gw)]);
        assert!(res.is_err(), "stale gw must error");
        assert!(mtl.batch.borrow().active.is_null(), "batch must be aborted on LeanHead error");
        assert_eq!(mtl.batch.borrow().dispatches, 0);

        // Subsequent work on the same MetalDevice must succeed cleanly with exact CPU parity
        let mut cpu = CpuDevice::<f64>::new();
        let x_v = vals(3 * 32, 601);
        let w_v = vals(32 * 32, 602);
        let cx = cpu.alloc("x", &[3, 32], DType::F32, Life::Step).unwrap();
        let cw = cpu.alloc("w", &[32, 32], DType::F32, Life::Persistent).unwrap();
        let cy = cpu.alloc("y", &[3, 32], DType::F32, Life::Step).unwrap();
        cpu.upload(&cx, &x_v).unwrap();
        cpu.upload(&cw, &w_v).unwrap();
        cpu.forward(&Op::Matmul { ta: false, tb: true }, &[&cx, &cw], &cy).unwrap();
        let want = cpu.download(&cy).unwrap();

        let mx = mtl.alloc("x2", &[3, 32], DType::F32, Life::Step).unwrap();
        let mw = mtl.alloc("w2", &[32, 32], DType::F32, Life::Persistent).unwrap();
        let my = mtl.alloc("y2", &[3, 32], DType::F32, Life::Step).unwrap();
        mtl.upload(&mx, &x_v).unwrap();
        mtl.upload(&mw, &w_v).unwrap();
        mtl.forward(&Op::Matmul { ta: false, tb: true }, &[&mx, &mw], &my).unwrap();
        let got = mtl.download(&my).unwrap();
        assert!(max_abs_diff(&want, &got) <= 1e-4);
    }

    #[test]
    fn metal_parity_matvec_tb_and_size_class_step_pool() {
        // 1. M=1 tb=true GEMV (`matvec_tb_f32`) with non-multiple K=193 and N=261 (fwd + bwd accum)
        check_op(
            "matvec_tb_193x261",
            Op::Matmul { ta: false, tb: true },
            &[&[1, 193], &[261, 193]],
            &[vals(193, 701), vals(261 * 193, 702)],
            2e-4,
        );
        // 2. Coalesced `matmul_simd_f32` across all 4 (ta, tb) transpose modes on non-multiples
        for (ta, tb, sa, sb, seed) in [
            (false, false, [37usize, 67usize], [67usize, 71usize], 711u64),
            (false, true, [37, 67], [71, 67], 712),
            (true, false, [67, 37], [67, 71], 713),
            (true, true, [67, 37], [71, 67], 714),
        ] {
            check_op(
                &format!("mm_simd_ta{ta}_tb{tb}"),
                Op::Matmul { ta, tb },
                &[&sa, &sb],
                &[vals(sa[0] * sa[1], seed), vals(sb[0] * sb[1], seed + 100)],
                3e-4,
            );
        }
        // 3. Size-class StepPool best-fit reuse + grad:* zero-init guarantee
        let mut mtl = MetalDevice::new().unwrap();
        let b1 = mtl.alloc("op#1", &[2000], DType::F32, Life::Step).unwrap();
        mtl.upload_f32(&b1, &vec![42.0f32; 2000]).unwrap();
        mtl.free(b1.id).unwrap();
        assert!(mtl.step_pool.borrow().total_bytes >= 8000);
        // Slightly smaller variable-length request MUST reuse pooled buffer AND zero-init on `grad:op#1`!
        let g1 = mtl.alloc("grad:op#1", &[1700], DType::F32, Life::Step).unwrap();
        let gvals = mtl.download_f32(&g1).unwrap();
        assert!(gvals.iter().all(|&v| v == 0.0), "grad:op#1 reused from StepPool must be zero-initialized");
        assert_eq!(mtl.step_pool.borrow().total_bytes, 0, "StepPool best-fit should have reused the pooled buffer");
    }

    #[test]
    fn metal_parity_f32_x_f16_matvec_and_simd_gemm() {
        let mut mtl = MetalDevice::new().unwrap();
        let mut cpu = CpuDevice::<f32>::new();
        for (tag, m, n, k, seed) in [
            ("matvec_f16_vec4", 1usize, 128usize, 256usize, 801u64),
            ("matvec_f16_scalar_k", 1, 70, 130, 802),
            ("simd_f16_edge", 37, 96, 128, 803),
            ("fallback_f16_small", 3, 14, 12, 804),
        ] {
            let a_vals: Vec<f32> = vals(m * k, seed).into_iter().map(|v| v as f32).collect();
            let b_vals: Vec<f32> = vals(n * k, seed + 50).into_iter().map(|v| v as f32).collect();
            let mut b_f16_bytes = Vec::with_capacity(b_vals.len() * 2);
            for &v in &b_vals {
                b_f16_bytes.extend_from_slice(&half::f16::from_f32(v).to_le_bytes());
            }

            // CPU F16 reference
            let ca = cpu.alloc("ca", &[m, k], DType::F32, Life::Step).unwrap();
            let cb = cpu.alloc("cb", &[n, k], DType::F16, Life::Persistent).unwrap();
            let cy = cpu.alloc("cy", &[m, n], DType::F32, Life::Step).unwrap();
            cpu.upload_f32(&ca, &a_vals).unwrap();
            cpu.upload_bytes(&cb, &b_f16_bytes).unwrap();
            cpu.forward(&Op::Matmul { ta: false, tb: true }, &[&ca, &cb], &cy).unwrap();
            let want_cpu_f16 = cpu.download(&cy).unwrap();
            cpu.free(cy.id).unwrap();
            cpu.free(cb.id).unwrap();
            cpu.free(ca.id).unwrap();

            // Exact F64 reference against F32 weights (measures F16 quantization error too)
            let mut ref_f32 = vec![0.0f64; m * n];
            for mi in 0..m {
                for ni in 0..n {
                    let mut acc = 0.0f64;
                    for ki in 0..k {
                        acc += (a_vals[mi * k + ki] as f64) * (b_vals[ni * k + ki] as f64);
                    }
                    ref_f32[mi * n + ni] = acc;
                }
            }

            // Metal F16
            let ma = mtl.alloc("ma", &[m, k], DType::F32, Life::Step).unwrap();
            let mb = mtl.alloc("mb", &[n, k], DType::F16, Life::Persistent).unwrap();
            let my = mtl.alloc("my", &[m, n], DType::F32, Life::Step).unwrap();
            mtl.upload_f32(&ma, &a_vals).unwrap();
            mtl.upload_bytes(&mb, &b_f16_bytes).unwrap();
            mtl.forward(&Op::Matmul { ta: false, tb: true }, &[&ma, &mb], &my).unwrap();
            let got_mtl_f16 = mtl.download(&my).unwrap();
            mtl.free(my.id).unwrap();
            mtl.free(mb.id).unwrap();
            mtl.free(ma.id).unwrap();

            let d_f16 = max_abs_diff(&want_cpu_f16, &got_mtl_f16);
            let d_f32 = max_abs_diff(&ref_f32, &got_mtl_f16);
            // `matmul_simd_f32_f16_tb` narrows A to half for hardware `simdgroup_half8x8 -> float` MMA
            let tol_f16 = if m > 1 && n >= 32 && k >= 32 { 5e-3 } else { 2e-4 };
            assert!(
                d_f16 <= tol_f16,
                "{tag}: Metal F16 vs CPU F16 diff {d_f16:.3e} > {tol_f16:.1e}"
            );
            assert!(
                d_f32 <= 2e-2,
                "{tag}: Metal F16 vs F32 ref diff {d_f32:.3e} > 2e-2"
            );
        }
    }
}
