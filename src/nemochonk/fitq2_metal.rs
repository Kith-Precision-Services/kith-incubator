// SPDX-License-Identifier: Apache-2.0
//! Pure-Rust + Native Apple Silicon Metal FITQ2 (`t2p5`, `t3`, `t3p5`) tail-biting trellis encoder,
//! 1-sided `had128` rotation, Reverse-Cholesky Block-LDLQ (`16`-col), and closed-form FP32 Hessian-refit
//! per-row scales. Zero PyTorch dependencies; composes directly with `crate::glimmer::fitq2`.

#[cfg(target_os = "macos")]
use std::ffi::{CStr, CString};
#[cfg(target_os = "macos")]
use std::os::raw::{c_char, c_void};

use anyhow::{bail, Result};
use rand_chacha::rand_core::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;

use crate::nemochonk::par_for;
use crate::glimmer::exl3::fwht_in_place_f32;
use crate::glimmer::fitq2::Fitq2Code;
#[cfg(target_os = "macos")]
use crate::glimmer::fitq2::{pack_fitq2_matrix, FITQ2_K0_T3P5, FITQ2_K_T2};
#[cfg(all(test, target_os = "macos"))]
use crate::glimmer::fitq2::{
    fitq2_syav_decode_u8x4, fitq2_t1p5_decode_u8x4, fitq2_t3p5_decode_u8x4,
    pack_fine_words_f2_tile, symbols_to_msb_ring_words_tile,
};

#[cfg(target_os = "macos")]
const MSL_PMFAST32: &str = include_str!("../metal/shaders/fitq2_pmfast32.metal");
#[cfg(target_os = "macos")]
const MSL_PMSPLIT_FAST: &str = include_str!("../metal/shaders/fitq2_pmsplit_fast.metal");

pub const FITQ2_K1_T3P5: [u32; 4] = [0xCA26_0199, 0xE0A3_BAE7, 0x3054_1CA5, 0x6764_AA37];

#[cfg(target_os = "macos")]
#[repr(C)]
struct MtlCtx {
    _opaque: [u8; 0],
}

#[cfg(target_os = "macos")]
#[repr(C)]
struct MtlBuf {
    _opaque: [u8; 0],
}

#[cfg(target_os = "macos")]
#[repr(C)]
struct MtlSlot {
    index: u32,
    buf: *mut MtlBuf,
    bytes: *const c_void,
    len: u32,
}

#[cfg(target_os = "macos")]
extern "C" {
    fn mtl_init_ex(
        msl_source: *const c_char,
        precise_math: i32,
        err_buf: *mut c_char,
        err_cap: usize,
    ) -> *mut MtlCtx;
    fn mtl_destroy(ctx: *mut MtlCtx);
    fn mtl_buf_alloc(ctx: *mut MtlCtx, bytes: usize) -> *mut MtlBuf;
    fn mtl_buf_alloc_private(ctx: *mut MtlCtx, bytes: usize) -> *mut MtlBuf;
    fn mtl_buf_ptr(buf: *mut MtlBuf) -> *mut c_void;
    fn mtl_buf_free(buf: *mut MtlBuf);
    #[cfg(test)]
    fn mtl_dispatch_slots(
        ctx: *mut MtlCtx,
        fn_name: *const c_char,
        slots: *const MtlSlot,
        nslots: u32,
        gx: u32,
        gy: u32,
        gz: u32,
        tx: u32,
        ty: u32,
        tz: u32,
        err_buf: *mut c_char,
        err_cap: usize,
    ) -> i32;
    fn mtl_batch_begin(ctx: *mut MtlCtx) -> *mut MtlBatch;
    fn mtl_batch_dispatch_slots(
        ctx: *mut MtlCtx,
        batch: *mut MtlBatch,
        fn_name: *const c_char,
        slots: *const MtlSlot,
        nslots: u32,
        gx: u32,
        gy: u32,
        gz: u32,
        tx: u32,
        ty: u32,
        tz: u32,
        err_buf: *mut c_char,
        err_cap: usize,
    ) -> i32;
    fn mtl_batch_commit_async(batch: *mut MtlBatch) -> i32;
    fn mtl_batch_wait(batch: *mut MtlBatch, err_buf: *mut c_char, err_cap: usize) -> i32;
    fn mtl_batch_abort(batch: *mut MtlBatch);
    fn cblas_sgemm(
        order: i32,
        trans_a: i32,
        trans_b: i32,
        m: i32,
        n: i32,
        k: i32,
        alpha: f32,
        a: *const f32,
        lda: i32,
        b: *const f32,
        ldb: i32,
        beta: f32,
        c: *mut f32,
        ldc: i32,
    );
}

#[cfg(target_os = "macos")]
#[repr(C)]
struct MtlBatch {
    _opaque: [u8; 0],
}

#[cfg(target_os = "macos")]
#[repr(C)]
#[derive(Clone, Copy)]
struct ExtractOvParams {
    n_tiles: u32,
    n_steps: u32,
    warm_step: u32,
    k_s: u32,
    mask_g: u32,
}

#[cfg(target_os = "macos")]
#[repr(C)]
#[derive(Clone, Copy)]
struct PackFast32Params {
    n_tiles: u32,
    k_s: u32,
    w_cnt: u32,
    c0: u32,
    c1: u32,
    k2: u32,
    k3: u32,
    m1: u32,
    centre: f32,
    unit: f32,
}

#[cfg(target_os = "macos")]
#[repr(C)]
#[derive(Clone, Copy)]
struct PackSplitParams {
    n_tiles: u32,
    tw: u32,
    is_t3p5: u32,
    k0: [u32; 4],
    centre: f32,
    unit: f32,
}

#[cfg(target_os = "macos")]
#[repr(C)]
#[derive(Clone, Copy)]
struct ExpTileMeta {
    exp_id: u32,
    r_tile_in_exp: u32,
    row0_global: u32,
    blk_idx: u32,
    tw_exp_base: u32,
    m_exp_base: u32,
}

#[cfg(target_os = "macos")]
#[repr(C)]
#[derive(Clone, Copy)]
struct ExpPackParams {
    total_tiles: u32,
    cols: u32,
    step: u32,
    is_blk128: u32,
}

#[cfg(target_os = "macos")]
#[repr(C)]
#[derive(Clone, Copy)]
struct ExpObsParams {
    total_tiles: u32,
    cols: u32,
    tc: u32,
    tw: u32,
    step: u32,
    is_blk128: u32,
    m_rel_off: u32,
    m_blk_stride: u32,
    rest: u32,
}

#[cfg(target_os = "macos")]
#[repr(C)]
#[derive(Clone, Copy)]
struct Fast32Params {
    b: i32,
    n: i32,
    l: i32,
    k_s: i32,
    lg: i32,
    lb: i32,
    k: i32,
    par0: i32,
    has_cstart: i32,
    has_cend: i32,
    is_raw: i32,
    c0: u32,
    c1: u32,
    k2: u32,
    k3: u32,
    m1: u32,
    centre: f32,
    unit: f32,
    mask_l: u32,
    mask_g: u32,
    bt_stride_u32: u32,
    buf_stride_u64: u32,
    spill_stride_u64: u32,
    step_shift: i32,
}

#[cfg(target_os = "macos")]
#[repr(C)]
#[derive(Clone, Copy)]
struct SplitParams {
    k0: [u32; 4],
    k1: [u32; 4],
    mask_l: u32,
    mask_g: u32,
    mask_b: u32,
    b: i32,
    n: i32,
    k: i32,
    buf: i32,
    l: i32,
    k_s_c: i32,
    lg: i32,
    lb: i32,
    r: i32,
    f_bits: i32,
    is_q2: i32,
    sc: i32,
    delta: i32,
    par0: i32,
    centre: f32,
    unit: f32,
    has_cend: i32,
    skip_fine: i32,
    step_shift: i32,
}

#[cfg(target_os = "macos")]
struct SharedBuf {
    raw: *mut MtlBuf,
    cap: usize,
}

#[cfg(target_os = "macos")]
impl SharedBuf {
    fn new() -> Self {
        Self {
            raw: std::ptr::null_mut(),
            cap: 0,
        }
    }

    fn ensure(&mut self, ctx: *mut MtlCtx, bytes: usize, private: bool) -> Result<*mut MtlBuf> {
        let need = bytes.max(64);
        if !self.raw.is_null() && self.cap >= need {
            return Ok(self.raw);
        }
        if !self.raw.is_null() {
            unsafe { mtl_buf_free(self.raw) };
            self.raw = std::ptr::null_mut();
            self.cap = 0;
        }
        let alloc = need.next_power_of_two().max(need);
        let raw = unsafe {
            if private {
                mtl_buf_alloc_private(ctx, alloc)
            } else {
                mtl_buf_alloc(ctx, alloc)
            }
        };
        if raw.is_null() {
            bail!("Metal buffer allocation failed for {alloc} bytes (private={private})");
        }
        self.raw = raw;
        self.cap = alloc;
        Ok(raw)
    }

    fn as_slice_mut<T>(&mut self, len: usize) -> &mut [T] {
        assert!(!self.raw.is_null());
        assert!(
            len.saturating_mul(std::mem::size_of::<T>()) <= self.cap,
            "SharedBuf::as_slice_mut out of bounds: {} > {}",
            len.saturating_mul(std::mem::size_of::<T>()),
            self.cap
        );
        unsafe { std::slice::from_raw_parts_mut(mtl_buf_ptr(self.raw) as *mut T, len) }
    }

    fn as_slice<T>(&self, len: usize) -> &[T] {
        assert!(!self.raw.is_null());
        assert!(
            len.saturating_mul(std::mem::size_of::<T>()) <= self.cap,
            "SharedBuf::as_slice out of bounds: {} > {}",
            len.saturating_mul(std::mem::size_of::<T>()),
            self.cap
        );
        unsafe { std::slice::from_raw_parts(mtl_buf_ptr(self.raw) as *const T, len) }
    }
}

#[cfg(target_os = "macos")]
impl Drop for SharedBuf {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            unsafe { mtl_buf_free(self.raw) };
            self.raw = std::ptr::null_mut();
        }
    }
}

/// Native Apple Silicon Metal FITQ2 (`t2p5`, `t3`, `t3p5`) tail-biting trellis encoder.
#[cfg(target_os = "macos")]
pub struct MetalFitq2Encoder {
    ctx_fast32: *mut MtlCtx,
    ctx_split: *mut MtlCtx,
    x_buf: SharedBuf,
    cs_buf: SharedBuf,
    ce_buf: SharedBuf,
    ov_buf: SharedBuf,
    states_buf: SharedBuf,
    status_p1_buf: SharedBuf,
    status_buf: SharedBuf,
    words_buf: SharedBuf,
    dec_buf: SharedBuf,
    dummy_buf: SharedBuf,
    wq_buf: SharedBuf,
    bt_priv: SharedBuf,
    spill_priv: SharedBuf,
    buf_priv: SharedBuf,
    sc_priv: SharedBuf,
    fn_extract_ov_fast32: CString,
    fn_pack_dec_fast32: CString,
    fn_extract_ov_split: CString,
    fn_pack_dec_split: CString,
    fn_exp_pack: CString,
    fn_exp_obs: CString,
    exp_w_cur_buf: SharedBuf,
    exp_q_rot_buf: SharedBuf,
    exp_s_row_buf: SharedBuf,
    exp_inv_s_buf: SharedBuf,
    exp_m_all_buf: SharedBuf,
    exp_meta_buf: SharedBuf,
    exp_tw_all_buf: SharedBuf,
}

/// Handle for an in-flight asynchronous GPU tail-biting Viterbi batch (`T2.5`).
#[cfg(target_os = "macos")]
pub struct PendingTailbite {
    batch: *mut MtlBatch,
    n_tiles: usize,
    tw: usize,
    tag: &'static str,
}

#[cfg(target_os = "macos")]
impl Drop for PendingTailbite {
    fn drop(&mut self) {
        if !self.batch.is_null() {
            unsafe { mtl_batch_abort(self.batch) };
            self.batch = std::ptr::null_mut();
        }
    }
}

#[cfg(target_os = "macos")]
impl Drop for MetalFitq2Encoder {
    fn drop(&mut self) {
        if !self.ctx_fast32.is_null() {
            unsafe { mtl_destroy(self.ctx_fast32) };
        }
        if !self.ctx_split.is_null() {
            unsafe { mtl_destroy(self.ctx_split) };
        }
    }
}

#[cfg(target_os = "macos")]
impl MetalFitq2Encoder {
    pub fn new() -> Result<Self> {
        let init_ctx = |src: &str, tag: &str| -> Result<*mut MtlCtx> {
            let csrc = CString::new(src)?;
            let mut err_buf = [0 as c_char; 2048];
            let ctx = unsafe { mtl_init_ex(csrc.as_ptr(), 1, err_buf.as_mut_ptr(), err_buf.len()) };
            if ctx.is_null() {
                let msg = unsafe { CStr::from_ptr(err_buf.as_ptr()) }.to_string_lossy();
                bail!("Metal init failed for {tag}: {msg}");
            }
            Ok(ctx)
        };
        let ctx_fast32 = init_ctx(MSL_PMFAST32, "fitq2_pmfast32.metal")?;
        let ctx_split = init_ctx(MSL_PMSPLIT_FAST, "fitq2_pmsplit_fast.metal")?;
        Ok(Self {
            ctx_fast32,
            ctx_split,
            x_buf: SharedBuf::new(),
            cs_buf: SharedBuf::new(),
            ce_buf: SharedBuf::new(),
            ov_buf: SharedBuf::new(),
            states_buf: SharedBuf::new(),
            status_p1_buf: SharedBuf::new(),
            status_buf: SharedBuf::new(),
            words_buf: SharedBuf::new(),
            dec_buf: SharedBuf::new(),
            dummy_buf: SharedBuf::new(),
            wq_buf: SharedBuf::new(),
            bt_priv: SharedBuf::new(),
            spill_priv: SharedBuf::new(),
            buf_priv: SharedBuf::new(),
            sc_priv: SharedBuf::new(),
            fn_extract_ov_fast32: CString::new("fitq2_extract_ov_u64")?,
            fn_pack_dec_fast32: CString::new("fitq2_pack_and_decode_fast32")?,
            fn_extract_ov_split: CString::new("fitq2_extract_ov_split")?,
            fn_pack_dec_split: CString::new("fitq2_pack_and_decode_split")?,
            fn_exp_pack: CString::new("fitq2_exp_pack_16col")?,
            fn_exp_obs: CString::new("fitq2_exp_scatter_obs")?,
            exp_w_cur_buf: SharedBuf::new(),
            exp_q_rot_buf: SharedBuf::new(),
            exp_s_row_buf: SharedBuf::new(),
            exp_inv_s_buf: SharedBuf::new(),
            exp_m_all_buf: SharedBuf::new(),
            exp_meta_buf: SharedBuf::new(),
            exp_tw_all_buf: SharedBuf::new(),
        })
    }

    #[cfg(test)]
    fn run_fast32_pass(
        &mut self,
        code: Fitq2Code,
        x_in: &[f32],
        n_tiles: usize,
        n_steps: usize,
        cstart: Option<&[i32]>,
        cend: Option<&[i32]>,
        keep: usize,
    ) -> Result<Vec<i64>> {
        self.run_fast32_pass_ex(code, x_in, n_tiles, n_steps, cstart, cend, keep, None)
    }

    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    fn run_fast32_pass_ex(
        &mut self,
        code: Fitq2Code,
        x_in: &[f32],
        n_tiles: usize,
        n_steps: usize,
        cstart: Option<&[i32]>,
        cend: Option<&[i32]>,
        keep: usize,
        force_kernel: Option<&str>,
    ) -> Result<Vec<i64>> {
        let k_s = code.k_s() as i32;
        let l = 32i32;
        let lg = l - k_s;
        let lb = lg - k_s;
        let fn_name = match force_kernel {
            Some(k) => k,
            None => {
                if keep <= 128 && lb <= 16 {
                    "pm32_m6_k128"
                } else if keep <= 256 && lb <= 16 && code != Fitq2Code::T3 {
                    // On-chip SRAM pm32_m6_k256 wins 1.18-1.23x on T2/T2p5; T3 (R=4096) prefers
                    // pm32_m6_k512's 2-TG/core occupancy + 4096-entry SLC-resident buffer!
                    "pm32_m6_k256"
                } else {
                    "pm32_m6_k512"
                }
            }
        };
        let (tx, grid, buf_stride_u64, spill_stride_u64, needs_buf_priv) = match fn_name {
            "pm32_m6_k128" => (128u32, n_tiles.min(1920) as u32, 0u32, 8192u32 + 1024u32, false),
            "pm32_m6_k256" => (256u32, n_tiles.min(1280) as u32, 0u32, 16384u32 + 2048u32, false),
            "pm32_m6_k512" => (256u32, n_tiles.min(480) as u32, 4096u32, 16384u32 + 4096u32, true),
            other => bail!("unknown fast32 kernel {other:?}"),
        };
        let n = n_steps as i32;
        let bt_stride_u32 = (n as u32) * (keep as u32);

        let ctx = self.ctx_fast32;
        let xb = self.x_buf.ensure(ctx, x_in.len() * 4, false)?;
        self.x_buf.as_slice_mut::<f32>(x_in.len()).copy_from_slice(x_in);

        let cs_len = cstart.map(|s| s.len()).unwrap_or(1);
        let csb = self.cs_buf.ensure(ctx, cs_len * 4, false)?;
        if let Some(cs) = cstart {
            self.cs_buf.as_slice_mut::<i32>(cs.len()).copy_from_slice(cs);
        } else {
            self.cs_buf.as_slice_mut::<i32>(1)[0] = 0;
        }

        let ce_len = cend.map(|s| s.len()).unwrap_or(1);
        let ceb = self.ce_buf.ensure(ctx, ce_len * 4, false)?;
        if let Some(ce) = cend {
            self.ce_buf.as_slice_mut::<i32>(ce.len()).copy_from_slice(ce);
        } else {
            self.ce_buf.as_slice_mut::<i32>(1)[0] = 0;
        }

        let dummy = self.dummy_buf.ensure(ctx, 64, false)?;
        let stb = self.states_buf.ensure(ctx, n_tiles * n_steps * 8, false)?;
        let statb = self.status_buf.ensure(ctx, n_tiles * 4, false)?;
        self.status_buf.as_slice_mut::<i32>(n_tiles).fill(0);

        let wqb = self.wq_buf.ensure(ctx, 64, false)?;
        self.wq_buf.as_slice_mut::<i32>(1)[0] = 0;

        let btb = self
            .bt_priv
            .ensure(ctx, (grid as usize) * (bt_stride_u32 as usize) * 4, true)?;
        let spb = self
            .spill_priv
            .ensure(ctx, (grid as usize) * (spill_stride_u64 as usize) * 8, true)?;

        let fp = Fast32Params {
            b: n_tiles as i32,
            n,
            l,
            k_s,
            lg,
            lb,
            k: keep as i32,
            par0: 0,
            has_cstart: if cstart.is_some() { 1 } else { 0 },
            has_cend: if cend.is_some() { 1 } else { 0 },
            is_raw: 0,
            c0: FITQ2_K_T2[0],
            c1: FITQ2_K_T2[1],
            k2: FITQ2_K_T2[2],
            k3: FITQ2_K_T2[3],
            m1: 0x8787_8787,
            centre: code.centre_f32(),
            unit: code.unit_f32(),
            mask_l: 0xFFFF_FFFF,
            mask_g: if lg >= 32 {
                0xFFFF_FFFF
            } else {
                (1u32 << (lg as u32)) - 1
            },
            bt_stride_u32,
            buf_stride_u64,
            spill_stride_u64,
            step_shift: 0,
        };

        let mut slots = Vec::with_capacity(13);
        slots.push(MtlSlot { index: 0, buf: xb, bytes: std::ptr::null(), len: 0 });
        slots.push(MtlSlot { index: 1, buf: csb, bytes: std::ptr::null(), len: 0 });
        slots.push(MtlSlot { index: 2, buf: ceb, bytes: std::ptr::null(), len: 0 });
        slots.push(MtlSlot { index: 3, buf: dummy, bytes: std::ptr::null(), len: 0 });
        slots.push(MtlSlot { index: 4, buf: dummy, bytes: std::ptr::null(), len: 0 });
        slots.push(MtlSlot { index: 5, buf: stb, bytes: std::ptr::null(), len: 0 });
        slots.push(MtlSlot { index: 6, buf: statb, bytes: std::ptr::null(), len: 0 });
        slots.push(MtlSlot { index: 7, buf: dummy, bytes: std::ptr::null(), len: 0 });
        slots.push(MtlSlot { index: 8, buf: btb, bytes: std::ptr::null(), len: 0 });
        slots.push(MtlSlot {
            index: 9,
            buf: std::ptr::null_mut(),
            bytes: (&fp as *const Fast32Params) as *const c_void,
            len: std::mem::size_of::<Fast32Params>() as u32,
        });
        slots.push(MtlSlot { index: 10, buf: spb, bytes: std::ptr::null(), len: 0 });
        if needs_buf_priv {
            let bufb = self
                .buf_priv
                .ensure(ctx, (grid as usize) * (buf_stride_u64 as usize) * 8, true)?;
            slots.push(MtlSlot { index: 11, buf: bufb, bytes: std::ptr::null(), len: 0 });
            slots.push(MtlSlot { index: 12, buf: wqb, bytes: std::ptr::null(), len: 0 });
        } else {
            slots.push(MtlSlot { index: 11, buf: wqb, bytes: std::ptr::null(), len: 0 });
        }
        let cname = CString::new(fn_name)?;
        let mut err_buf = [0 as c_char; 1024];
        let rc = unsafe {
            mtl_dispatch_slots(
                ctx,
                cname.as_ptr(),
                slots.as_ptr(),
                slots.len() as u32,
                grid,
                1,
                1,
                tx,
                1,
                1,
                err_buf.as_mut_ptr(),
                err_buf.len(),
            )
        };
        if rc != 0 {
            let msg = unsafe { CStr::from_ptr(err_buf.as_ptr()) }.to_string_lossy();
            bail!("{fn_name} dispatch failed (rc={rc}): {msg}");
        }
        let stats = self.status_buf.as_slice::<i32>(n_tiles);
        for (i, &st) in stats.iter().enumerate() {
            if st != 0 {
                bail!("{fn_name}: tile {i}/{n_tiles} returned non-zero status={st}");
            }
        }
        Ok(self.states_buf.as_slice::<i64>(n_tiles * n_steps).to_vec())
    }

    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    fn run_split_q2_pass(
        &mut self,
        x_in: &[f32],
        n_tiles: usize,
        n_steps: usize,
        cstart: &[i32],
        cend: Option<&[i32]>,
        keep: usize,
        f_bits: i32,
        delta: i32,
        centre: f32,
        unit: f32,
        skip_fine: bool,
        force_kernel: Option<&str>,
    ) -> Result<Vec<i64>> {
        let ctx = self.ctx_split;
        let keep = keep.min(1024);
        let n = n_steps as i32;
        let l = 24i32;
        let k_s_c = 6i32;
        let lg = l - k_s_c; // 18
        let lb = lg - k_s_c; // 12
        let r = 1i32 << k_s_c; // 64
        let fn_name = match force_kernel {
            Some(k) => k,
            None => {
                if keep <= 128 {
                    "pmsplit_fast_q2_k6_128"
                } else if keep <= 256 {
                    "pmsplit_fast_q2_k6_256"
                } else if keep <= 512 {
                    "pmsplit_fast_q2_k6_512"
                } else {
                    "pmsplit_fast_q2_k6"
                }
            }
        };
        let (buf, tx, grid) = match fn_name {
            "pmsplit_fast_q2_k6_128" => (512i32, 128u32, n_tiles.min(1920) as u32),
            "pmsplit_fast_q2_k6_256" => (1024i32, 128u32, n_tiles.min(1280) as u32),
            "pmsplit_fast_q2_k6_512" => (2048i32, 256u32, n_tiles.min(640) as u32),
            "pmsplit_fast_q2_k6" => (4096i32, 256u32, n_tiles.min(640) as u32),
            other => bail!("unknown split kernel {other:?}"),
        };
        let stride_u64 = (2 * buf + 16) as u64;

        let xb = self.x_buf.ensure(ctx, x_in.len() * 4, false)?;
        self.x_buf.as_slice_mut::<f32>(x_in.len()).copy_from_slice(x_in);

        let csb = self.cs_buf.ensure(ctx, cstart.len() * 4, false)?;
        self.cs_buf
            .as_slice_mut::<i32>(cstart.len())
            .copy_from_slice(cstart);

        let ce_len = cend.map(|s| s.len()).unwrap_or(1);
        let ceb = self.ce_buf.ensure(ctx, ce_len * 4, false)?;
        if let Some(ce) = cend {
            self.ce_buf.as_slice_mut::<i32>(ce.len()).copy_from_slice(ce);
        } else {
            self.ce_buf.as_slice_mut::<i32>(1)[0] = 0;
        }

        let stb = self.states_buf.ensure(ctx, n_tiles * n_steps * 8, false)?;
        let statb = self.status_buf.ensure(ctx, n_tiles * 4, false)?;
        self.status_buf.as_slice_mut::<i32>(n_tiles).fill(0);

        let wqb = self.wq_buf.ensure(ctx, 64, false)?;
        self.wq_buf.as_slice_mut::<i32>(1)[0] = 0;

        let btb = self
            .bt_priv
            .ensure(ctx, (grid as usize) * n_steps * keep * 4, true)?;
        let scb = self
            .sc_priv
            .ensure(ctx, (grid as usize) * (stride_u64 as usize) * 8, true)?;

        let sp = SplitParams {
            k0: FITQ2_K0_T3P5,
            k1: FITQ2_K1_T3P5,
            mask_l: (1u32 << (l as u32)) - 1,
            mask_g: (1u32 << (lg as u32)) - 1,
            mask_b: (1u32 << (lb as u32)) - 1,
            b: n_tiles as i32,
            n,
            k: keep as i32,
            buf,
            l,
            k_s_c,
            lg,
            lb,
            r,
            f_bits,
            is_q2: 1,
            sc: 1,
            delta,
            par0: 0,
            centre,
            unit,
            has_cend: if cend.is_some() { 1 } else { 0 },
            skip_fine: if skip_fine { 1 } else { 0 },
            step_shift: 0,
        };

        let slots = [
            MtlSlot { index: 0, buf: xb, bytes: std::ptr::null(), len: 0 },
            MtlSlot { index: 1, buf: csb, bytes: std::ptr::null(), len: 0 },
            MtlSlot { index: 2, buf: ceb, bytes: std::ptr::null(), len: 0 },
            MtlSlot { index: 3, buf: btb, bytes: std::ptr::null(), len: 0 },
            MtlSlot { index: 4, buf: scb, bytes: std::ptr::null(), len: 0 },
            MtlSlot { index: 5, buf: stb, bytes: std::ptr::null(), len: 0 },
            MtlSlot { index: 6, buf: statb, bytes: std::ptr::null(), len: 0 },
            MtlSlot {
                index: 7,
                buf: std::ptr::null_mut(),
                bytes: (&sp as *const SplitParams) as *const c_void,
                len: std::mem::size_of::<SplitParams>() as u32,
            },
            MtlSlot {
                index: 8,
                buf: std::ptr::null_mut(),
                bytes: (&stride_u64 as *const u64) as *const c_void,
                len: 8,
            },
            MtlSlot { index: 9, buf: wqb, bytes: std::ptr::null(), len: 0 },
        ];
        let cname = CString::new(fn_name)?;
        let mut err_buf = [0 as c_char; 1024];
        let rc = unsafe {
            mtl_dispatch_slots(
                ctx,
                cname.as_ptr(),
                slots.as_ptr(),
                slots.len() as u32,
                grid,
                1,
                1,
                tx,
                1,
                1,
                err_buf.as_mut_ptr(),
                err_buf.len(),
            )
        };
        if rc != 0 {
            let msg = unsafe { CStr::from_ptr(err_buf.as_ptr()) }.to_string_lossy();
            bail!("{fn_name} dispatch failed (rc={rc}): {msg}");
        }
        let stats = self.status_buf.as_slice::<i32>(n_tiles);
        for (i, &st) in stats.iter().enumerate() {
            if st != 0 {
                bail!("{fn_name}: tile {i}/{n_tiles} returned non-zero status={st}");
            }
        }
        Ok(self.states_buf.as_slice::<i64>(n_tiles * n_steps).to_vec())
    }

    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    fn run_split_t3p5_pass(
        &mut self,
        x_in: &[f32],
        n_tiles: usize,
        n_steps: usize,
        cstart: &[i32],
        cend: Option<&[i32]>,
        keep: usize,
        skip_fine: bool,
        force_kernel: Option<&str>,
    ) -> Result<Vec<i64>> {
        self.run_split_q2_pass(
            x_in,
            n_tiles,
            n_steps,
            cstart,
            cend,
            keep,
            2,
            4,
            Fitq2Code::T3p5.centre_f32(),
            Fitq2Code::T3p5.unit_f32(),
            skip_fine,
            force_kernel,
        )
    }

    /// Submit a single-command-buffer 4-dispatch fused tail-biting FITQ2 Metal batch (`T2.1` + `T2.5`):
    ///   1. Pass 1 (in-place circular `step_shift`, zero `x_roll` alloc/copy),
    ///   2. GPU `extract_ov` + `wq[0]=0` reset (zero Pass-1 CPU wakeup),
    ///   3. Pass 2 (exact tail-biting seam `cstart = cend = ov_buf`),
    ///   4. GPU MSB-ring tile pack + Zero-LDS SWAR decode (zero `states2` download & CPU decode!).
    /// Call `finish_tailbite_async` to await completion and collect `(words_u32, dec_f32)`.
    pub fn submit_tiles_tailbite_async(
        &mut self,
        code: Fitq2Code,
        x_tiles: &[f32],
        n_tiles: usize,
        keep_override: Option<usize>,
    ) -> Result<PendingTailbite> {
        if x_tiles.len() != n_tiles * 256 {
            bail!(
                "encode_tiles_tailbite: x_tiles len {} != n_tiles({n_tiles})*256",
                x_tiles.len()
            );
        }
        let tw = code.tile_words() as usize;
        let mut err_buf = [0 as c_char; 1024];

        match code {
            Fitq2Code::T2 | Fitq2Code::T2p5 | Fitq2Code::T3 => {
                const N_P1: usize = 20;
                const WARM_STEPS: usize = 12;
                const STEP_SHIFT: i32 = 52;
                let ctx = self.ctx_fast32;
                let k_s = code.k_s() as i32;
                let l = 32i32;
                let lg = l - k_s;
                let lb = lg - k_s;
                let keep = keep_override.unwrap_or(match code {
                    Fitq2Code::T3 => 128,
                    Fitq2Code::T2p5 => 256,
                    Fitq2Code::T2 => 256,
                    _ => unreachable!(),
                });
                let keep_p1 = (keep / 2).clamp(16, 32).min(keep);

                let pick_fast32 = |k_val: usize| -> (&'static str, u32, u32, u32, u32, bool) {
                    if k_val <= 128 && lb <= 16 {
                        ("pm32_m6_k128", 128, n_tiles.min(1920) as u32, 0, 8192 + 1024, false)
                    } else if k_val <= 256 && lb <= 16 && code != Fitq2Code::T3 {
                        ("pm32_m6_k256", 256, n_tiles.min(1280) as u32, 0, 16384 + 2048, false)
                    } else {
                        ("pm32_m6_k512", 256, n_tiles.min(480) as u32, 4096, 16384 + 4096, true)
                    }
                };
                let (fn_p1, tx1, grid1, buf_s1, spill_s1, need_b1) = pick_fast32(keep_p1);
                let (fn_p2, tx2, grid2, buf_s2, spill_s2, need_b2) = pick_fast32(keep);

                let xb = self.x_buf.ensure(ctx, x_tiles.len() * 4, false)?;
                self.x_buf.as_slice_mut::<f32>(x_tiles.len()).copy_from_slice(x_tiles);
                let csb = self.cs_buf.ensure(ctx, n_tiles * 4, false)?;
                self.cs_buf.as_slice_mut::<i32>(n_tiles).fill(0);
                let ceb = self.ce_buf.ensure(ctx, 64, false)?;
                self.ce_buf.as_slice_mut::<i32>(1)[0] = 0;
                let ovb = self.ov_buf.ensure(ctx, n_tiles * 4, false)?;
                let dummy = self.dummy_buf.ensure(ctx, 64, false)?;
                let stb = self.states_buf.ensure(ctx, n_tiles * 64 * 8, false)?;
                let stat1b = self.status_p1_buf.ensure(ctx, n_tiles * 4, false)?;
                self.status_p1_buf.as_slice_mut::<i32>(n_tiles).fill(0);
                let stat2b = self.status_buf.ensure(ctx, n_tiles * 4, false)?;
                self.status_buf.as_slice_mut::<i32>(n_tiles).fill(0);
                let wordsb = self.words_buf.ensure(ctx, n_tiles * tw * 4, false)?;
                let decb = self.dec_buf.ensure(ctx, n_tiles * 256 * 4, false)?;
                let wqb = self.wq_buf.ensure(ctx, 64, false)?;
                self.wq_buf.as_slice_mut::<i32>(1)[0] = 0;

                let bt_s1 = (N_P1 as u32) * (keep_p1 as u32);
                let bt_s2 = 64u32 * (keep as u32);
                let bt_bytes = ((grid1 as usize) * (bt_s1 as usize))
                    .max((grid2 as usize) * (bt_s2 as usize))
                    * 4;
                let sp_bytes = ((grid1 as usize) * (spill_s1 as usize))
                    .max((grid2 as usize) * (spill_s2 as usize))
                    * 8;
                let btb = self.bt_priv.ensure(ctx, bt_bytes, true)?;
                let spb = self.spill_priv.ensure(ctx, sp_bytes, true)?;
                let bufb = if need_b1 || need_b2 {
                    let b_bytes = ((if need_b1 { grid1 as usize * buf_s1 as usize } else { 0 })
                        .max(if need_b2 { grid2 as usize * buf_s2 as usize } else { 0 }))
                        * 8;
                    Some(self.buf_priv.ensure(ctx, b_bytes, true)?)
                } else {
                    None
                };

                let mask_g = if lg >= 32 { 0xFFFF_FFFF } else { (1u32 << (lg as u32)) - 1 };
                let fp1 = Fast32Params {
                    b: n_tiles as i32,
                    n: N_P1 as i32,
                    l,
                    k_s,
                    lg,
                    lb,
                    k: keep_p1 as i32,
                    par0: 0,
                    has_cstart: 1,
                    has_cend: 0,
                    is_raw: 0,
                    c0: FITQ2_K_T2[0],
                    c1: FITQ2_K_T2[1],
                    k2: FITQ2_K_T2[2],
                    k3: FITQ2_K_T2[3],
                    m1: 0x8787_8787,
                    centre: code.centre_f32(),
                    unit: code.unit_f32(),
                    mask_l: 0xFFFF_FFFF,
                    mask_g,
                    bt_stride_u32: bt_s1,
                    buf_stride_u64: buf_s1,
                    spill_stride_u64: spill_s1,
                    step_shift: STEP_SHIFT,
                };
                let fp2 = Fast32Params {
                    n: 64,
                    k: keep as i32,
                    has_cstart: 1,
                    has_cend: 1,
                    bt_stride_u32: bt_s2,
                    buf_stride_u64: buf_s2,
                    spill_stride_u64: spill_s2,
                    step_shift: 0,
                    ..fp1
                };
                let ex_p = ExtractOvParams {
                    n_tiles: n_tiles as u32,
                    n_steps: N_P1 as u32,
                    warm_step: WARM_STEPS as u32,
                    k_s: k_s as u32,
                    mask_g,
                };
                let pk_p = PackFast32Params {
                    n_tiles: n_tiles as u32,
                    k_s: k_s as u32,
                    w_cnt: tw as u32,
                    c0: FITQ2_K_T2[0],
                    c1: FITQ2_K_T2[1],
                    k2: FITQ2_K_T2[2],
                    k3: FITQ2_K_T2[3],
                    m1: 0x8787_8787,
                    centre: code.centre_f32(),
                    unit: code.unit_f32(),
                };

                let batch = unsafe { mtl_batch_begin(ctx) };
                if batch.is_null() {
                    bail!("mtl_batch_begin(ctx_fast32) failed");
                }
                let guard = PendingTailbite { batch, n_tiles, tw, tag: fn_p2 };

                let mut s1 = Vec::with_capacity(13);
                s1.push(MtlSlot { index: 0, buf: xb, bytes: std::ptr::null(), len: 0 });
                s1.push(MtlSlot { index: 1, buf: csb, bytes: std::ptr::null(), len: 0 });
                s1.push(MtlSlot { index: 2, buf: ceb, bytes: std::ptr::null(), len: 0 });
                s1.push(MtlSlot { index: 3, buf: dummy, bytes: std::ptr::null(), len: 0 });
                s1.push(MtlSlot { index: 4, buf: dummy, bytes: std::ptr::null(), len: 0 });
                s1.push(MtlSlot { index: 5, buf: stb, bytes: std::ptr::null(), len: 0 });
                s1.push(MtlSlot { index: 6, buf: stat1b, bytes: std::ptr::null(), len: 0 });
                s1.push(MtlSlot { index: 7, buf: dummy, bytes: std::ptr::null(), len: 0 });
                s1.push(MtlSlot { index: 8, buf: btb, bytes: std::ptr::null(), len: 0 });
                s1.push(MtlSlot { index: 9, buf: std::ptr::null_mut(), bytes: (&fp1 as *const Fast32Params) as *const c_void, len: std::mem::size_of::<Fast32Params>() as u32 });
                s1.push(MtlSlot { index: 10, buf: spb, bytes: std::ptr::null(), len: 0 });
                if need_b1 {
                    s1.push(MtlSlot { index: 11, buf: bufb.unwrap(), bytes: std::ptr::null(), len: 0 });
                    s1.push(MtlSlot { index: 12, buf: wqb, bytes: std::ptr::null(), len: 0 });
                } else {
                    s1.push(MtlSlot { index: 11, buf: wqb, bytes: std::ptr::null(), len: 0 });
                }
                let cn1 = CString::new(fn_p1)?;
                let rc1 = unsafe {
                    mtl_batch_dispatch_slots(ctx, guard.batch, cn1.as_ptr(), s1.as_ptr(), s1.len() as u32, grid1, 1, 1, tx1, 1, 1, err_buf.as_mut_ptr(), err_buf.len())
                };
                if rc1 != 0 {
                    let msg = unsafe { CStr::from_ptr(err_buf.as_ptr()) }.to_string_lossy();
                    bail!("{fn_p1} batch dispatch failed (rc={rc1}): {msg}");
                }

                let ex_slots = [
                    MtlSlot { index: 0, buf: stb, bytes: std::ptr::null(), len: 0 },
                    MtlSlot { index: 1, buf: ovb, bytes: std::ptr::null(), len: 0 },
                    MtlSlot { index: 2, buf: wqb, bytes: std::ptr::null(), len: 0 },
                    MtlSlot { index: 3, buf: stat2b, bytes: std::ptr::null(), len: 0 },
                    MtlSlot { index: 4, buf: std::ptr::null_mut(), bytes: (&ex_p as *const ExtractOvParams) as *const c_void, len: std::mem::size_of::<ExtractOvParams>() as u32 },
                ];
                let rc_ex = unsafe {
                    mtl_batch_dispatch_slots(ctx, guard.batch, self.fn_extract_ov_fast32.as_ptr(), ex_slots.as_ptr(), ex_slots.len() as u32, n_tiles.div_ceil(64) as u32, 1, 1, 64, 1, 1, err_buf.as_mut_ptr(), err_buf.len())
                };
                if rc_ex != 0 {
                    let msg = unsafe { CStr::from_ptr(err_buf.as_ptr()) }.to_string_lossy();
                    bail!("fitq2_extract_ov_u64 failed (rc={rc_ex}): {msg}");
                }

                let mut s2 = Vec::with_capacity(13);
                s2.push(MtlSlot { index: 0, buf: xb, bytes: std::ptr::null(), len: 0 });
                s2.push(MtlSlot { index: 1, buf: ovb, bytes: std::ptr::null(), len: 0 });
                s2.push(MtlSlot { index: 2, buf: ovb, bytes: std::ptr::null(), len: 0 });
                s2.push(MtlSlot { index: 3, buf: dummy, bytes: std::ptr::null(), len: 0 });
                s2.push(MtlSlot { index: 4, buf: dummy, bytes: std::ptr::null(), len: 0 });
                s2.push(MtlSlot { index: 5, buf: stb, bytes: std::ptr::null(), len: 0 });
                s2.push(MtlSlot { index: 6, buf: stat2b, bytes: std::ptr::null(), len: 0 });
                s2.push(MtlSlot { index: 7, buf: dummy, bytes: std::ptr::null(), len: 0 });
                s2.push(MtlSlot { index: 8, buf: btb, bytes: std::ptr::null(), len: 0 });
                s2.push(MtlSlot { index: 9, buf: std::ptr::null_mut(), bytes: (&fp2 as *const Fast32Params) as *const c_void, len: std::mem::size_of::<Fast32Params>() as u32 });
                s2.push(MtlSlot { index: 10, buf: spb, bytes: std::ptr::null(), len: 0 });
                if need_b2 {
                    s2.push(MtlSlot { index: 11, buf: bufb.unwrap(), bytes: std::ptr::null(), len: 0 });
                    s2.push(MtlSlot { index: 12, buf: wqb, bytes: std::ptr::null(), len: 0 });
                } else {
                    s2.push(MtlSlot { index: 11, buf: wqb, bytes: std::ptr::null(), len: 0 });
                }
                let cn2 = CString::new(fn_p2)?;
                let rc2 = unsafe {
                    mtl_batch_dispatch_slots(ctx, guard.batch, cn2.as_ptr(), s2.as_ptr(), s2.len() as u32, grid2, 1, 1, tx2, 1, 1, err_buf.as_mut_ptr(), err_buf.len())
                };
                if rc2 != 0 {
                    let msg = unsafe { CStr::from_ptr(err_buf.as_ptr()) }.to_string_lossy();
                    bail!("{fn_p2} batch dispatch failed (rc={rc2}): {msg}");
                }

                let pk_slots = [
                    MtlSlot { index: 0, buf: stb, bytes: std::ptr::null(), len: 0 },
                    MtlSlot { index: 1, buf: wordsb, bytes: std::ptr::null(), len: 0 },
                    MtlSlot { index: 2, buf: decb, bytes: std::ptr::null(), len: 0 },
                    MtlSlot { index: 3, buf: std::ptr::null_mut(), bytes: (&pk_p as *const PackFast32Params) as *const c_void, len: std::mem::size_of::<PackFast32Params>() as u32 },
                ];
                let rc_pk = unsafe {
                    mtl_batch_dispatch_slots(ctx, guard.batch, self.fn_pack_dec_fast32.as_ptr(), pk_slots.as_ptr(), pk_slots.len() as u32, n_tiles.div_ceil(64) as u32, 1, 1, 64, 1, 1, err_buf.as_mut_ptr(), err_buf.len())
                };
                if rc_pk != 0 {
                    let msg = unsafe { CStr::from_ptr(err_buf.as_ptr()) }.to_string_lossy();
                    bail!("fitq2_pack_and_decode_fast32 failed (rc={rc_pk}): {msg}");
                }

                let rcc = unsafe { mtl_batch_commit_async(guard.batch) };
                if rcc != 0 {
                    bail!("mtl_batch_commit_async(fast32) failed (rc={rcc})");
                }
                Ok(guard)
            }
            Fitq2Code::T1p5 | Fitq2Code::T3p5 => {
                let ctx = self.ctx_split;
                let is_t3p5 = code == Fitq2Code::T3p5;
                let keep = keep_override
                    .unwrap_or(if is_t3p5 { 512 } else { 128 })
                    .min(1024);
                let (fn_name, buf, tx, grid) = if keep <= 128 {
                    ("pmsplit_fast_q2_k6_128", 512i32, 128u32, n_tiles.min(1920) as u32)
                } else if keep <= 256 {
                    ("pmsplit_fast_q2_k6_256", 1024i32, 128u32, n_tiles.min(1280) as u32)
                } else if keep <= 512 {
                    ("pmsplit_fast_q2_k6_512", 2048i32, 256u32, n_tiles.min(640) as u32)
                } else {
                    ("pmsplit_fast_q2_k6", 4096i32, 256u32, n_tiles.min(640) as u32)
                };
                let stride_u64 = (2 * buf + 16) as u64;
                let mask_g = (1u32 << 18) - 1;

                let xb = self.x_buf.ensure(ctx, x_tiles.len() * 4, false)?;
                self.x_buf.as_slice_mut::<f32>(x_tiles.len()).copy_from_slice(x_tiles);
                let csb = self.cs_buf.ensure(ctx, n_tiles * 4, false)?;
                self.cs_buf.as_slice_mut::<i32>(n_tiles).fill(0);
                let ceb = self.ce_buf.ensure(ctx, 64, false)?;
                self.ce_buf.as_slice_mut::<i32>(1)[0] = 0;
                let ovb = self.ov_buf.ensure(ctx, n_tiles * 4, false)?;
                let stb = self.states_buf.ensure(ctx, n_tiles * 64 * 8, false)?;
                let stat1b = self.status_p1_buf.ensure(ctx, n_tiles * 4, false)?;
                self.status_p1_buf.as_slice_mut::<i32>(n_tiles).fill(0);
                let stat2b = self.status_buf.ensure(ctx, n_tiles * 4, false)?;
                self.status_buf.as_slice_mut::<i32>(n_tiles).fill(0);
                let wordsb = self.words_buf.ensure(ctx, n_tiles * tw * 4, false)?;
                let decb = self.dec_buf.ensure(ctx, n_tiles * 256 * 4, false)?;
                let wqb = self.wq_buf.ensure(ctx, 64, false)?;
                self.wq_buf.as_slice_mut::<i32>(1)[0] = 0;
                let btb = self.bt_priv.ensure(ctx, (grid as usize) * 64 * keep * 4, true)?;
                let scb = self.sc_priv.ensure(ctx, (grid as usize) * (stride_u64 as usize) * 8, true)?;

                let sp1 = SplitParams {
                    k0: FITQ2_K0_T3P5,
                    k1: FITQ2_K1_T3P5,
                    mask_l: (1u32 << 24) - 1,
                    mask_g,
                    mask_b: (1u32 << 12) - 1,
                    b: n_tiles as i32,
                    n: 64,
                    k: keep as i32,
                    buf,
                    l: 24,
                    k_s_c: 6,
                    lg: 18,
                    lb: 12,
                    r: 64,
                    f_bits: if is_t3p5 { 2 } else { 0 },
                    is_q2: 1,
                    sc: 1,
                    delta: if is_t3p5 { 4 } else { 0 },
                    par0: 0,
                    centre: code.centre_f32(),
                    unit: code.unit_f32(),
                    has_cend: 0,
                    skip_fine: 1,
                    step_shift: 32,
                };
                let sp2 = SplitParams {
                    has_cend: 1,
                    skip_fine: if is_t3p5 { 0 } else { 1 },
                    step_shift: 0,
                    ..sp1
                };
                let ex_p = ExtractOvParams {
                    n_tiles: n_tiles as u32,
                    n_steps: 64,
                    warm_step: 32,
                    k_s: 6,
                    mask_g,
                };
                let pk_p = PackSplitParams {
                    n_tiles: n_tiles as u32,
                    tw: tw as u32,
                    is_t3p5: if is_t3p5 { 1 } else { 0 },
                    k0: FITQ2_K0_T3P5,
                    centre: code.centre_f32(),
                    unit: code.unit_f32(),
                };

                let batch = unsafe { mtl_batch_begin(ctx) };
                if batch.is_null() {
                    bail!("mtl_batch_begin(ctx_split) failed");
                }
                let guard = PendingTailbite { batch, n_tiles, tw, tag: fn_name };
                let cn = CString::new(fn_name)?;

                let s1 = [
                    MtlSlot { index: 0, buf: xb, bytes: std::ptr::null(), len: 0 },
                    MtlSlot { index: 1, buf: csb, bytes: std::ptr::null(), len: 0 },
                    MtlSlot { index: 2, buf: ceb, bytes: std::ptr::null(), len: 0 },
                    MtlSlot { index: 3, buf: btb, bytes: std::ptr::null(), len: 0 },
                    MtlSlot { index: 4, buf: scb, bytes: std::ptr::null(), len: 0 },
                    MtlSlot { index: 5, buf: stb, bytes: std::ptr::null(), len: 0 },
                    MtlSlot { index: 6, buf: stat1b, bytes: std::ptr::null(), len: 0 },
                    MtlSlot { index: 7, buf: std::ptr::null_mut(), bytes: (&sp1 as *const SplitParams) as *const c_void, len: std::mem::size_of::<SplitParams>() as u32 },
                    MtlSlot { index: 8, buf: std::ptr::null_mut(), bytes: (&stride_u64 as *const u64) as *const c_void, len: 8 },
                    MtlSlot { index: 9, buf: wqb, bytes: std::ptr::null(), len: 0 },
                ];
                let rc1 = unsafe {
                    mtl_batch_dispatch_slots(ctx, guard.batch, cn.as_ptr(), s1.as_ptr(), s1.len() as u32, grid, 1, 1, tx, 1, 1, err_buf.as_mut_ptr(), err_buf.len())
                };
                if rc1 != 0 {
                    let msg = unsafe { CStr::from_ptr(err_buf.as_ptr()) }.to_string_lossy();
                    bail!("{fn_name} P1 batch dispatch failed (rc={rc1}): {msg}");
                }

                let ex_slots = [
                    MtlSlot { index: 0, buf: stb, bytes: std::ptr::null(), len: 0 },
                    MtlSlot { index: 1, buf: ovb, bytes: std::ptr::null(), len: 0 },
                    MtlSlot { index: 2, buf: wqb, bytes: std::ptr::null(), len: 0 },
                    MtlSlot { index: 3, buf: stat2b, bytes: std::ptr::null(), len: 0 },
                    MtlSlot { index: 4, buf: std::ptr::null_mut(), bytes: (&ex_p as *const ExtractOvParams) as *const c_void, len: std::mem::size_of::<ExtractOvParams>() as u32 },
                ];
                let rc_ex = unsafe {
                    mtl_batch_dispatch_slots(ctx, guard.batch, self.fn_extract_ov_split.as_ptr(), ex_slots.as_ptr(), ex_slots.len() as u32, n_tiles.div_ceil(64) as u32, 1, 1, 64, 1, 1, err_buf.as_mut_ptr(), err_buf.len())
                };
                if rc_ex != 0 {
                    let msg = unsafe { CStr::from_ptr(err_buf.as_ptr()) }.to_string_lossy();
                    bail!("fitq2_extract_ov_split failed (rc={rc_ex}): {msg}");
                }

                let s2 = [
                    MtlSlot { index: 0, buf: xb, bytes: std::ptr::null(), len: 0 },
                    MtlSlot { index: 1, buf: ovb, bytes: std::ptr::null(), len: 0 },
                    MtlSlot { index: 2, buf: ovb, bytes: std::ptr::null(), len: 0 },
                    MtlSlot { index: 3, buf: btb, bytes: std::ptr::null(), len: 0 },
                    MtlSlot { index: 4, buf: scb, bytes: std::ptr::null(), len: 0 },
                    MtlSlot { index: 5, buf: stb, bytes: std::ptr::null(), len: 0 },
                    MtlSlot { index: 6, buf: stat2b, bytes: std::ptr::null(), len: 0 },
                    MtlSlot { index: 7, buf: std::ptr::null_mut(), bytes: (&sp2 as *const SplitParams) as *const c_void, len: std::mem::size_of::<SplitParams>() as u32 },
                    MtlSlot { index: 8, buf: std::ptr::null_mut(), bytes: (&stride_u64 as *const u64) as *const c_void, len: 8 },
                    MtlSlot { index: 9, buf: wqb, bytes: std::ptr::null(), len: 0 },
                ];
                let rc2 = unsafe {
                    mtl_batch_dispatch_slots(ctx, guard.batch, cn.as_ptr(), s2.as_ptr(), s2.len() as u32, grid, 1, 1, tx, 1, 1, err_buf.as_mut_ptr(), err_buf.len())
                };
                if rc2 != 0 {
                    let msg = unsafe { CStr::from_ptr(err_buf.as_ptr()) }.to_string_lossy();
                    bail!("{fn_name} P2 batch dispatch failed (rc={rc2}): {msg}");
                }

                let pk_slots = [
                    MtlSlot { index: 0, buf: stb, bytes: std::ptr::null(), len: 0 },
                    MtlSlot { index: 1, buf: wordsb, bytes: std::ptr::null(), len: 0 },
                    MtlSlot { index: 2, buf: decb, bytes: std::ptr::null(), len: 0 },
                    MtlSlot { index: 3, buf: std::ptr::null_mut(), bytes: (&pk_p as *const PackSplitParams) as *const c_void, len: std::mem::size_of::<PackSplitParams>() as u32 },
                ];
                let rc_pk = unsafe {
                    mtl_batch_dispatch_slots(ctx, guard.batch, self.fn_pack_dec_split.as_ptr(), pk_slots.as_ptr(), pk_slots.len() as u32, n_tiles.div_ceil(64) as u32, 1, 1, 64, 1, 1, err_buf.as_mut_ptr(), err_buf.len())
                };
                if rc_pk != 0 {
                    let msg = unsafe { CStr::from_ptr(err_buf.as_ptr()) }.to_string_lossy();
                    bail!("fitq2_pack_and_decode_split failed (rc={rc_pk}): {msg}");
                }

                let rcc = unsafe { mtl_batch_commit_async(guard.batch) };
                if rcc != 0 {
                    bail!("mtl_batch_commit_async(split) failed (rc={rcc})");
                }
                Ok(guard)
            }
        }
    }

    /// Await an in-flight `PendingTailbite` batch and return `(packed_words_u32, decoded_f32)`.
    pub fn finish_tiles_tailbite_async(&mut self, mut pending: PendingTailbite) -> Result<(Vec<u32>, Vec<f32>)> {
        let mut err_buf = [0 as c_char; 1024];
        let batch = pending.batch;
        pending.batch = std::ptr::null_mut();
        let rc = unsafe { mtl_batch_wait(batch, err_buf.as_mut_ptr(), err_buf.len()) };
        if rc != 0 {
            let msg = unsafe { CStr::from_ptr(err_buf.as_ptr()) }.to_string_lossy();
            bail!("{} fused batch failed (rc={rc}): {msg}", pending.tag);
        }
        let n_tiles = pending.n_tiles;
        for (i, &st) in self.status_p1_buf.as_slice::<i32>(n_tiles).iter().enumerate() {
            if st != 0 {
                bail!("{} P1 tile {i}/{n_tiles} returned non-zero status={st}", pending.tag);
            }
        }
        for (i, &st) in self.status_buf.as_slice::<i32>(n_tiles).iter().enumerate() {
            if st != 0 {
                bail!("{} P2 tile {i}/{n_tiles} returned non-zero status={st}", pending.tag);
            }
        }
        let words = self.words_buf.as_slice::<u32>(n_tiles * pending.tw).to_vec();
        let dec = self.dec_buf.as_slice::<f32>(n_tiles * 256).to_vec();
        Ok((words, dec))
    }

    /// T2.3: GPU-resident batched expert Block-LDLQ loop in ONE single `MtlBatch` command buffer!
    /// Encodes ALL 48 steps (`w1` full-768) or ALL 8 steps (`w2` blk128) with zero CPU<->GPU
    /// round-trips between steps, returning flat `(tile_words_all, q_rot_all)`!
    fn encode_expert_batch_gpu_resident(
        &mut self,
        code: Fitq2Code,
        prepped: &[&PreppedExpert],
        cols: usize,
        gamma: f32,
        keep_override: Option<usize>,
    ) -> Result<(Vec<u32>, Vec<f32>)> {
        let is_blk128 = prepped[0].plan.is_blk128;
        let tc = cols / 16;
        let tw = code.tile_words() as usize;
        let n_blk128 = if is_blk128 { cols / 128 } else { 1 };
        let n_steps_ldlq = if is_blk128 { 8usize } else { tc };

        let mut tot_rows = 0usize;
        let mut tot_tw = 0usize;
        let mut tot_m = 0usize;
        for p in prepped {
            tot_rows += p.rows;
            tot_tw += p.tr * tc * tw;
            for mm in &p.plan.update_mats {
                tot_m += mm.len();
            }
        }
        let total_tiles = (tot_rows / 16) * n_blk128;
        if total_tiles == 0 {
            return Ok((Vec::new(), Vec::new()));
        }
        let is_split = matches!(code, Fitq2Code::T1p5 | Fitq2Code::T3p5);
        let ctx = if is_split { self.ctx_split } else { self.ctx_fast32 };

        // Pack flat host->unified-GPU buffers ONCE before the single command buffer!
        let w_cur_b = self.exp_w_cur_buf.ensure(ctx, tot_rows * cols * 4, false)?;
        let q_rot_b = self.exp_q_rot_buf.ensure(ctx, tot_rows * cols * 4, false)?;
        let s_row_b = self.exp_s_row_buf.ensure(ctx, tot_rows * 4, false)?;
        let inv_s_b = self.exp_inv_s_buf.ensure(ctx, tot_rows * 4, false)?;
        let m_all_b = self.exp_m_all_buf.ensure(ctx, tot_m.max(16) * 4, false)?;
        let tw_all_b = self.exp_tw_all_buf.ensure(ctx, tot_tw * 4, false)?;
        let meta_b = self.exp_meta_buf.ensure(
            ctx,
            total_tiles * std::mem::size_of::<ExpTileMeta>(),
            false,
        )?;

        {
            let w_dst = self.exp_w_cur_buf.as_slice_mut::<f32>(tot_rows * cols);
            let s_dst = self.exp_s_row_buf.as_slice_mut::<f32>(tot_rows);
            let is_dst = self.exp_inv_s_buf.as_slice_mut::<f32>(tot_rows);
            let m_dst = self.exp_m_all_buf.as_slice_mut::<f32>(tot_m.max(1));
            let meta_dst = self.exp_meta_buf.as_slice_mut::<ExpTileMeta>(total_tiles);

            let mut row_off = 0usize;
            let mut tw_off = 0usize;
            let mut m_off = 0usize;
            let mut tile_idx = 0usize;
            for (ei, p) in prepped.iter().enumerate() {
                w_dst[row_off * cols..(row_off + p.rows) * cols].copy_from_slice(&p.w_rot_orig);
                for r in 0..p.rows {
                    let sr = p.rms[r] * gamma;
                    s_dst[row_off + r] = sr;
                    is_dst[row_off + r] = 1.0 / sr;
                }
                let m_exp_base = m_off;
                for mm in &p.plan.update_mats {
                    if !mm.is_empty() {
                        m_dst[m_off..m_off + mm.len()].copy_from_slice(mm);
                        m_off += mm.len();
                    }
                }
                for blk_idx in 0..n_blk128 {
                    for rt in 0..p.tr {
                        meta_dst[tile_idx] = ExpTileMeta {
                            exp_id: ei as u32,
                            r_tile_in_exp: rt as u32,
                            row0_global: (row_off + rt * 16) as u32,
                            blk_idx: blk_idx as u32,
                            tw_exp_base: tw_off as u32,
                            m_exp_base: m_exp_base as u32,
                        };
                        tile_idx += 1;
                    }
                }
                row_off += p.rows;
                tw_off += p.tr * tc * tw;
            }
            assert_eq!(tile_idx, total_tiles);
        }

        // Precompute per-step relative offset inside each expert's flattened `update_mats`
        let m_blk_stride: u32 = if is_blk128 {
            // 16 * (112 + 96 + 80 + 64 + 48 + 32 + 16) = 7168
            (0..7usize).map(|s| 16 * (128 - (s + 1) * 16)).sum::<usize>() as u32
        } else {
            0
        };
        let mut step_m_offs = Vec::with_capacity(n_steps_ldlq);
        let mut acc_m = 0u32;
        for step in 0..n_steps_ldlq {
            step_m_offs.push(acc_m);
            let rest = if is_blk128 {
                128 - (step + 1) * 16
            } else {
                cols - (step + 1) * 16
            };
            acc_m += (16 * rest) as u32;
        }

        // Allocate shared Viterbi scratch buffers ONCE across all steps!
        let xb = self.x_buf.ensure(ctx, total_tiles * 256 * 4, false)?;
        let csb = self.cs_buf.ensure(ctx, total_tiles * 4, false)?;
        self.cs_buf.as_slice_mut::<i32>(total_tiles).fill(0);
        let ceb = self.ce_buf.ensure(ctx, 64, false)?;
        self.ce_buf.as_slice_mut::<i32>(1)[0] = 0;
        let ovb = self.ov_buf.ensure(ctx, total_tiles * 4, false)?;
        let dummy = self.dummy_buf.ensure(ctx, 64, false)?;
        let stb = self.states_buf.ensure(ctx, total_tiles * 64 * 8, false)?;
        let stat1b = self.status_p1_buf.ensure(ctx, total_tiles * 4, false)?;
        self.status_p1_buf.as_slice_mut::<i32>(total_tiles).fill(0);
        let stat2b = self.status_buf.ensure(ctx, total_tiles * 4, false)?;
        self.status_buf.as_slice_mut::<i32>(total_tiles).fill(0);
        let wordsb = self.words_buf.ensure(ctx, total_tiles * tw * 4, false)?;
        let decb = self.dec_buf.ensure(ctx, total_tiles * 256 * 4, false)?;
        let wqb = self.wq_buf.ensure(ctx, 64, false)?;
        self.wq_buf.as_slice_mut::<i32>(1)[0] = 0;

        let batch = unsafe { mtl_batch_begin(ctx) };
        if batch.is_null() {
            bail!("mtl_batch_begin(gpu_resident_exp) failed");
        }
        let mut guard = PendingTailbite {
            batch,
            n_tiles: total_tiles,
            tw,
            tag: "gpu_resident_exp",
        };
        let mut err_buf = [0 as c_char; 1024];

        if !is_split {
            const N_P1: usize = 20;
            const WARM_STEPS: usize = 12;
            let k_s = code.k_s() as i32;
            let l = 32i32;
            let lg = l - k_s;
            let lb = lg - k_s;
            let keep = keep_override.unwrap_or(match code {
                Fitq2Code::T3 => 128,
                Fitq2Code::T2p5 => 256,
                Fitq2Code::T2 => 256,
                _ => unreachable!(),
            });
            let keep_p1 = (keep / 2).clamp(16, 32).min(keep);
            let pick_fast32 = |k_val: usize| -> (&'static str, u32, u32, u32, u32, bool) {
                if k_val <= 128 && lb <= 16 {
                    ("pm32_m6_k128", 128, total_tiles.min(1920) as u32, 0, 8192 + 1024, false)
                } else if k_val <= 256 && lb <= 16 && code != Fitq2Code::T3 {
                    ("pm32_m6_k256", 256, total_tiles.min(1280) as u32, 0, 16384 + 2048, false)
                } else {
                    ("pm32_m6_k512", 256, total_tiles.min(480) as u32, 4096, 16384 + 4096, true)
                }
            };
            let (fn_p1, tx1, grid1, buf_s1, spill_s1, need_b1) = pick_fast32(keep_p1);
            let (fn_p2, tx2, grid2, buf_s2, spill_s2, need_b2) = pick_fast32(keep);
            let bt_s1 = (N_P1 as u32) * (keep_p1 as u32);
            let bt_s2 = 64u32 * (keep as u32);
            let btb = self.bt_priv.ensure(
                ctx,
                ((grid1 as usize) * (bt_s1 as usize)).max((grid2 as usize) * (bt_s2 as usize)) * 4,
                true,
            )?;
            let spb = self.spill_priv.ensure(
                ctx,
                ((grid1 as usize) * (spill_s1 as usize)).max((grid2 as usize) * (spill_s2 as usize)) * 8,
                true,
            )?;
            let bufb = if need_b1 || need_b2 {
                let b_bytes = ((if need_b1 { grid1 as usize * buf_s1 as usize } else { 0 })
                    .max(if need_b2 { grid2 as usize * buf_s2 as usize } else { 0 }))
                    * 8;
                Some(self.buf_priv.ensure(ctx, b_bytes, true)?)
            } else {
                None
            };
            let mask_g = if lg >= 32 { 0xFFFF_FFFF } else { (1u32 << (lg as u32)) - 1 };
            let fp1 = Fast32Params {
                b: total_tiles as i32,
                n: N_P1 as i32,
                l,
                k_s,
                lg,
                lb,
                k: keep_p1 as i32,
                par0: 0,
                has_cstart: 1,
                has_cend: 0,
                is_raw: 0,
                c0: FITQ2_K_T2[0],
                c1: FITQ2_K_T2[1],
                k2: FITQ2_K_T2[2],
                k3: FITQ2_K_T2[3],
                m1: 0x8787_8787,
                centre: code.centre_f32(),
                unit: code.unit_f32(),
                mask_l: 0xFFFF_FFFF,
                mask_g,
                bt_stride_u32: bt_s1,
                buf_stride_u64: buf_s1,
                spill_stride_u64: spill_s1,
                step_shift: 52,
            };
            let fp2 = Fast32Params {
                n: 64,
                k: keep as i32,
                has_cstart: 1,
                has_cend: 1,
                bt_stride_u32: bt_s2,
                buf_stride_u64: buf_s2,
                spill_stride_u64: spill_s2,
                step_shift: 0,
                ..fp1
            };
            let ex_p = ExtractOvParams {
                n_tiles: total_tiles as u32,
                n_steps: N_P1 as u32,
                warm_step: WARM_STEPS as u32,
                k_s: k_s as u32,
                mask_g,
            };
            let pk_p = PackFast32Params {
                n_tiles: total_tiles as u32,
                k_s: k_s as u32,
                w_cnt: tw as u32,
                c0: FITQ2_K_T2[0],
                c1: FITQ2_K_T2[1],
                k2: FITQ2_K_T2[2],
                k3: FITQ2_K_T2[3],
                m1: 0x8787_8787,
                centre: code.centre_f32(),
                unit: code.unit_f32(),
            };
            let cn1 = CString::new(fn_p1)?;
            let cn2 = CString::new(fn_p2)?;

            let mut s1 = Vec::with_capacity(13);
            s1.push(MtlSlot { index: 0, buf: xb, bytes: std::ptr::null(), len: 0 });
            s1.push(MtlSlot { index: 1, buf: csb, bytes: std::ptr::null(), len: 0 });
            s1.push(MtlSlot { index: 2, buf: ceb, bytes: std::ptr::null(), len: 0 });
            s1.push(MtlSlot { index: 3, buf: dummy, bytes: std::ptr::null(), len: 0 });
            s1.push(MtlSlot { index: 4, buf: dummy, bytes: std::ptr::null(), len: 0 });
            s1.push(MtlSlot { index: 5, buf: stb, bytes: std::ptr::null(), len: 0 });
            s1.push(MtlSlot { index: 6, buf: stat1b, bytes: std::ptr::null(), len: 0 });
            s1.push(MtlSlot { index: 7, buf: dummy, bytes: std::ptr::null(), len: 0 });
            s1.push(MtlSlot { index: 8, buf: btb, bytes: std::ptr::null(), len: 0 });
            s1.push(MtlSlot { index: 9, buf: std::ptr::null_mut(), bytes: (&fp1 as *const Fast32Params) as *const c_void, len: std::mem::size_of::<Fast32Params>() as u32 });
            s1.push(MtlSlot { index: 10, buf: spb, bytes: std::ptr::null(), len: 0 });
            if need_b1 {
                s1.push(MtlSlot { index: 11, buf: bufb.unwrap(), bytes: std::ptr::null(), len: 0 });
                s1.push(MtlSlot { index: 12, buf: wqb, bytes: std::ptr::null(), len: 0 });
            } else {
                s1.push(MtlSlot { index: 11, buf: wqb, bytes: std::ptr::null(), len: 0 });
            }

            let ex_slots = [
                MtlSlot { index: 0, buf: stb, bytes: std::ptr::null(), len: 0 },
                MtlSlot { index: 1, buf: ovb, bytes: std::ptr::null(), len: 0 },
                MtlSlot { index: 2, buf: wqb, bytes: std::ptr::null(), len: 0 },
                MtlSlot { index: 3, buf: stat2b, bytes: std::ptr::null(), len: 0 },
                MtlSlot { index: 4, buf: std::ptr::null_mut(), bytes: (&ex_p as *const ExtractOvParams) as *const c_void, len: std::mem::size_of::<ExtractOvParams>() as u32 },
            ];

            let mut s2 = Vec::with_capacity(13);
            s2.push(MtlSlot { index: 0, buf: xb, bytes: std::ptr::null(), len: 0 });
            s2.push(MtlSlot { index: 1, buf: ovb, bytes: std::ptr::null(), len: 0 });
            s2.push(MtlSlot { index: 2, buf: ovb, bytes: std::ptr::null(), len: 0 });
            s2.push(MtlSlot { index: 3, buf: dummy, bytes: std::ptr::null(), len: 0 });
            s2.push(MtlSlot { index: 4, buf: dummy, bytes: std::ptr::null(), len: 0 });
            s2.push(MtlSlot { index: 5, buf: stb, bytes: std::ptr::null(), len: 0 });
            s2.push(MtlSlot { index: 6, buf: stat2b, bytes: std::ptr::null(), len: 0 });
            s2.push(MtlSlot { index: 7, buf: dummy, bytes: std::ptr::null(), len: 0 });
            s2.push(MtlSlot { index: 8, buf: btb, bytes: std::ptr::null(), len: 0 });
            s2.push(MtlSlot { index: 9, buf: std::ptr::null_mut(), bytes: (&fp2 as *const Fast32Params) as *const c_void, len: std::mem::size_of::<Fast32Params>() as u32 });
            s2.push(MtlSlot { index: 10, buf: spb, bytes: std::ptr::null(), len: 0 });
            if need_b2 {
                s2.push(MtlSlot { index: 11, buf: bufb.unwrap(), bytes: std::ptr::null(), len: 0 });
                s2.push(MtlSlot { index: 12, buf: wqb, bytes: std::ptr::null(), len: 0 });
            } else {
                s2.push(MtlSlot { index: 11, buf: wqb, bytes: std::ptr::null(), len: 0 });
            }

            let pk_slots = [
                MtlSlot { index: 0, buf: stb, bytes: std::ptr::null(), len: 0 },
                MtlSlot { index: 1, buf: wordsb, bytes: std::ptr::null(), len: 0 },
                MtlSlot { index: 2, buf: decb, bytes: std::ptr::null(), len: 0 },
                MtlSlot { index: 3, buf: std::ptr::null_mut(), bytes: (&pk_p as *const PackFast32Params) as *const c_void, len: std::mem::size_of::<PackFast32Params>() as u32 },
            ];

            for step in 0..n_steps_ldlq {
                let pack_p = ExpPackParams {
                    total_tiles: total_tiles as u32,
                    cols: cols as u32,
                    step: step as u32,
                    is_blk128: u32::from(is_blk128),
                };
                let pack_slots = [
                    MtlSlot { index: 0, buf: w_cur_b, bytes: std::ptr::null(), len: 0 },
                    MtlSlot { index: 1, buf: inv_s_b, bytes: std::ptr::null(), len: 0 },
                    MtlSlot { index: 2, buf: meta_b, bytes: std::ptr::null(), len: 0 },
                    MtlSlot { index: 3, buf: xb, bytes: std::ptr::null(), len: 0 },
                    MtlSlot { index: 4, buf: wqb, bytes: std::ptr::null(), len: 0 },
                    MtlSlot { index: 5, buf: stat1b, bytes: std::ptr::null(), len: 0 },
                    MtlSlot { index: 6, buf: std::ptr::null_mut(), bytes: (&pack_p as *const ExpPackParams) as *const c_void, len: std::mem::size_of::<ExpPackParams>() as u32 },
                ];
                let rest = if is_blk128 { 128 - (step + 1) * 16 } else { cols - (step + 1) * 16 };
                let obs_p = ExpObsParams {
                    total_tiles: total_tiles as u32,
                    cols: cols as u32,
                    tc: tc as u32,
                    tw: tw as u32,
                    step: step as u32,
                    is_blk128: u32::from(is_blk128),
                    m_rel_off: step_m_offs[step],
                    m_blk_stride,
                    rest: rest as u32,
                };
                let obs_slots = [
                    MtlSlot { index: 0, buf: wordsb, bytes: std::ptr::null(), len: 0 },
                    MtlSlot { index: 1, buf: decb, bytes: std::ptr::null(), len: 0 },
                    MtlSlot { index: 2, buf: s_row_b, bytes: std::ptr::null(), len: 0 },
                    MtlSlot { index: 3, buf: meta_b, bytes: std::ptr::null(), len: 0 },
                    MtlSlot { index: 4, buf: m_all_b, bytes: std::ptr::null(), len: 0 },
                    MtlSlot { index: 5, buf: tw_all_b, bytes: std::ptr::null(), len: 0 },
                    MtlSlot { index: 6, buf: q_rot_b, bytes: std::ptr::null(), len: 0 },
                    MtlSlot { index: 7, buf: w_cur_b, bytes: std::ptr::null(), len: 0 },
                    MtlSlot { index: 8, buf: std::ptr::null_mut(), bytes: (&obs_p as *const ExpObsParams) as *const c_void, len: std::mem::size_of::<ExpObsParams>() as u32 },
                ];
                for (name_ptr, slots_slice, gx, tx) in [
                    (self.fn_exp_pack.as_ptr(), &pack_slots[..], total_tiles as u32, 256u32),
                    (cn1.as_ptr(), &s1[..], grid1, tx1),
                    (self.fn_extract_ov_fast32.as_ptr(), &ex_slots[..], total_tiles.div_ceil(64) as u32, 64u32),
                    (cn2.as_ptr(), &s2[..], grid2, tx2),
                    (self.fn_pack_dec_fast32.as_ptr(), &pk_slots[..], total_tiles.div_ceil(64) as u32, 64u32),
                    (self.fn_exp_obs.as_ptr(), &obs_slots[..], total_tiles as u32, 256u32),
                ] {
                    let rc = unsafe {
                        mtl_batch_dispatch_slots(ctx, guard.batch, name_ptr, slots_slice.as_ptr(), slots_slice.len() as u32, gx, 1, 1, tx, 1, 1, err_buf.as_mut_ptr(), err_buf.len())
                    };
                    if rc != 0 {
                        let msg = unsafe { CStr::from_ptr(err_buf.as_ptr()) }.to_string_lossy();
                        bail!("gpu_resident_exp(fast32) step {step} failed (rc={rc}): {msg}");
                    }
                }
            }
        } else {
            let is_t3p5 = code == Fitq2Code::T3p5;
            let keep = keep_override
                .unwrap_or(if is_t3p5 { 512 } else { 128 })
                .min(1024);
            let (fn_name, buf, tx, grid) = if keep <= 128 {
                ("pmsplit_fast_q2_k6_128", 512i32, 128u32, total_tiles.min(1920) as u32)
            } else if keep <= 256 {
                ("pmsplit_fast_q2_k6_256", 1024i32, 128u32, total_tiles.min(1280) as u32)
            } else if keep <= 512 {
                ("pmsplit_fast_q2_k6_512", 2048i32, 256u32, total_tiles.min(640) as u32)
            } else {
                ("pmsplit_fast_q2_k6", 4096i32, 256u32, total_tiles.min(640) as u32)
            };
            let stride_u64 = (2 * buf + 16) as u64;
            let mask_g = (1u32 << 18) - 1;
            let btb = self.bt_priv.ensure(ctx, (grid as usize) * 64 * keep * 4, true)?;
            let scb = self.sc_priv.ensure(ctx, (grid as usize) * (stride_u64 as usize) * 8, true)?;
            let sp1 = SplitParams {
                k0: FITQ2_K0_T3P5,
                k1: FITQ2_K1_T3P5,
                mask_l: (1u32 << 24) - 1,
                mask_g,
                mask_b: (1u32 << 12) - 1,
                b: total_tiles as i32,
                n: 64,
                k: keep as i32,
                buf,
                l: 24,
                k_s_c: 6,
                lg: 18,
                lb: 12,
                r: 64,
                f_bits: if is_t3p5 { 2 } else { 0 },
                is_q2: 1,
                sc: 1,
                delta: if is_t3p5 { 4 } else { 0 },
                par0: 0,
                centre: code.centre_f32(),
                unit: code.unit_f32(),
                has_cend: 0,
                skip_fine: 1,
                step_shift: 32,
            };
            let sp2 = SplitParams {
                has_cend: 1,
                skip_fine: if is_t3p5 { 0 } else { 1 },
                step_shift: 0,
                ..sp1
            };
            let ex_p = ExtractOvParams {
                n_tiles: total_tiles as u32,
                n_steps: 64,
                warm_step: 32,
                k_s: 6,
                mask_g,
            };
            let pk_p = PackSplitParams {
                n_tiles: total_tiles as u32,
                tw: tw as u32,
                is_t3p5: if is_t3p5 { 1 } else { 0 },
                k0: FITQ2_K0_T3P5,
                centre: code.centre_f32(),
                unit: code.unit_f32(),
            };
            let cn = CString::new(fn_name)?;
            let s1 = [
                MtlSlot { index: 0, buf: xb, bytes: std::ptr::null(), len: 0 },
                MtlSlot { index: 1, buf: csb, bytes: std::ptr::null(), len: 0 },
                MtlSlot { index: 2, buf: ceb, bytes: std::ptr::null(), len: 0 },
                MtlSlot { index: 3, buf: btb, bytes: std::ptr::null(), len: 0 },
                MtlSlot { index: 4, buf: scb, bytes: std::ptr::null(), len: 0 },
                MtlSlot { index: 5, buf: stb, bytes: std::ptr::null(), len: 0 },
                MtlSlot { index: 6, buf: stat1b, bytes: std::ptr::null(), len: 0 },
                MtlSlot { index: 7, buf: std::ptr::null_mut(), bytes: (&sp1 as *const SplitParams) as *const c_void, len: std::mem::size_of::<SplitParams>() as u32 },
                MtlSlot { index: 8, buf: std::ptr::null_mut(), bytes: (&stride_u64 as *const u64) as *const c_void, len: 8 },
                MtlSlot { index: 9, buf: wqb, bytes: std::ptr::null(), len: 0 },
            ];
            let ex_slots = [
                MtlSlot { index: 0, buf: stb, bytes: std::ptr::null(), len: 0 },
                MtlSlot { index: 1, buf: ovb, bytes: std::ptr::null(), len: 0 },
                MtlSlot { index: 2, buf: wqb, bytes: std::ptr::null(), len: 0 },
                MtlSlot { index: 3, buf: stat2b, bytes: std::ptr::null(), len: 0 },
                MtlSlot { index: 4, buf: std::ptr::null_mut(), bytes: (&ex_p as *const ExtractOvParams) as *const c_void, len: std::mem::size_of::<ExtractOvParams>() as u32 },
            ];
            let s2 = [
                MtlSlot { index: 0, buf: xb, bytes: std::ptr::null(), len: 0 },
                MtlSlot { index: 1, buf: ovb, bytes: std::ptr::null(), len: 0 },
                MtlSlot { index: 2, buf: ovb, bytes: std::ptr::null(), len: 0 },
                MtlSlot { index: 3, buf: btb, bytes: std::ptr::null(), len: 0 },
                MtlSlot { index: 4, buf: scb, bytes: std::ptr::null(), len: 0 },
                MtlSlot { index: 5, buf: stb, bytes: std::ptr::null(), len: 0 },
                MtlSlot { index: 6, buf: stat2b, bytes: std::ptr::null(), len: 0 },
                MtlSlot { index: 7, buf: std::ptr::null_mut(), bytes: (&sp2 as *const SplitParams) as *const c_void, len: std::mem::size_of::<SplitParams>() as u32 },
                MtlSlot { index: 8, buf: std::ptr::null_mut(), bytes: (&stride_u64 as *const u64) as *const c_void, len: 8 },
                MtlSlot { index: 9, buf: wqb, bytes: std::ptr::null(), len: 0 },
            ];
            let pk_slots = [
                MtlSlot { index: 0, buf: stb, bytes: std::ptr::null(), len: 0 },
                MtlSlot { index: 1, buf: wordsb, bytes: std::ptr::null(), len: 0 },
                MtlSlot { index: 2, buf: decb, bytes: std::ptr::null(), len: 0 },
                MtlSlot { index: 3, buf: std::ptr::null_mut(), bytes: (&pk_p as *const PackSplitParams) as *const c_void, len: std::mem::size_of::<PackSplitParams>() as u32 },
            ];

            for step in 0..n_steps_ldlq {
                let pack_p = ExpPackParams {
                    total_tiles: total_tiles as u32,
                    cols: cols as u32,
                    step: step as u32,
                    is_blk128: u32::from(is_blk128),
                };
                let pack_slots = [
                    MtlSlot { index: 0, buf: w_cur_b, bytes: std::ptr::null(), len: 0 },
                    MtlSlot { index: 1, buf: inv_s_b, bytes: std::ptr::null(), len: 0 },
                    MtlSlot { index: 2, buf: meta_b, bytes: std::ptr::null(), len: 0 },
                    MtlSlot { index: 3, buf: xb, bytes: std::ptr::null(), len: 0 },
                    MtlSlot { index: 4, buf: wqb, bytes: std::ptr::null(), len: 0 },
                    MtlSlot { index: 5, buf: stat1b, bytes: std::ptr::null(), len: 0 },
                    MtlSlot { index: 6, buf: std::ptr::null_mut(), bytes: (&pack_p as *const ExpPackParams) as *const c_void, len: std::mem::size_of::<ExpPackParams>() as u32 },
                ];
                let rest = if is_blk128 { 128 - (step + 1) * 16 } else { cols - (step + 1) * 16 };
                let obs_p = ExpObsParams {
                    total_tiles: total_tiles as u32,
                    cols: cols as u32,
                    tc: tc as u32,
                    tw: tw as u32,
                    step: step as u32,
                    is_blk128: u32::from(is_blk128),
                    m_rel_off: step_m_offs[step],
                    m_blk_stride,
                    rest: rest as u32,
                };
                let obs_slots = [
                    MtlSlot { index: 0, buf: wordsb, bytes: std::ptr::null(), len: 0 },
                    MtlSlot { index: 1, buf: decb, bytes: std::ptr::null(), len: 0 },
                    MtlSlot { index: 2, buf: s_row_b, bytes: std::ptr::null(), len: 0 },
                    MtlSlot { index: 3, buf: meta_b, bytes: std::ptr::null(), len: 0 },
                    MtlSlot { index: 4, buf: m_all_b, bytes: std::ptr::null(), len: 0 },
                    MtlSlot { index: 5, buf: tw_all_b, bytes: std::ptr::null(), len: 0 },
                    MtlSlot { index: 6, buf: q_rot_b, bytes: std::ptr::null(), len: 0 },
                    MtlSlot { index: 7, buf: w_cur_b, bytes: std::ptr::null(), len: 0 },
                    MtlSlot { index: 8, buf: std::ptr::null_mut(), bytes: (&obs_p as *const ExpObsParams) as *const c_void, len: std::mem::size_of::<ExpObsParams>() as u32 },
                ];
                for (name_ptr, slots_slice, gx, tx_cur) in [
                    (self.fn_exp_pack.as_ptr(), &pack_slots[..], total_tiles as u32, 256u32),
                    (cn.as_ptr(), &s1[..], grid, tx),
                    (self.fn_extract_ov_split.as_ptr(), &ex_slots[..], total_tiles.div_ceil(64) as u32, 64u32),
                    (cn.as_ptr(), &s2[..], grid, tx),
                    (self.fn_pack_dec_split.as_ptr(), &pk_slots[..], total_tiles.div_ceil(64) as u32, 64u32),
                    (self.fn_exp_obs.as_ptr(), &obs_slots[..], total_tiles as u32, 256u32),
                ] {
                    let rc = unsafe {
                        mtl_batch_dispatch_slots(ctx, guard.batch, name_ptr, slots_slice.as_ptr(), slots_slice.len() as u32, gx, 1, 1, tx_cur, 1, 1, err_buf.as_mut_ptr(), err_buf.len())
                    };
                    if rc != 0 {
                        let msg = unsafe { CStr::from_ptr(err_buf.as_ptr()) }.to_string_lossy();
                        bail!("gpu_resident_exp(split) step {step} failed (rc={rc}): {msg}");
                    }
                }
            }
        }

        let b_ptr = guard.batch;
        guard.batch = std::ptr::null_mut();
        let rcc = unsafe { mtl_batch_commit_async(b_ptr) };
        if rcc != 0 {
            unsafe { mtl_batch_abort(b_ptr) };
            bail!("mtl_batch_commit_async(gpu_resident_exp) failed (rc={rcc})");
        }
        let rcw = unsafe { mtl_batch_wait(b_ptr, err_buf.as_mut_ptr(), err_buf.len()) };
        if rcw != 0 {
            let msg = unsafe { CStr::from_ptr(err_buf.as_ptr()) }.to_string_lossy();
            bail!("gpu_resident_exp batch failed (rc={rcw}): {msg}");
        }
        for (i, &st) in self.status_p1_buf.as_slice::<i32>(total_tiles).iter().enumerate() {
            if st != 0 {
                bail!("gpu_resident_exp P1 tile {i}/{total_tiles} status={st}");
            }
        }
        for (i, &st) in self.status_buf.as_slice::<i32>(total_tiles).iter().enumerate() {
            if st != 0 {
                bail!("gpu_resident_exp P2 tile {i}/{total_tiles} status={st}");
            }
        }
        let tw_out = self.exp_tw_all_buf.as_slice::<u32>(tot_tw).to_vec();
        let q_out = self.exp_q_rot_buf.as_slice::<f32>(tot_rows * cols).to_vec();
        Ok((tw_out, q_out))
    }

    /// Run 2-pass circular tail-biting FITQ2 Metal encoding in ONE fused command buffer (`T2.1`).
    pub fn encode_tiles_tailbite(
        &mut self,
        code: Fitq2Code,
        x_tiles: &[f32],
        n_tiles: usize,
        keep_override: Option<usize>,
    ) -> Result<(Vec<u32>, Vec<f32>)> {
        if n_tiles == 0 {
            return Ok((Vec::new(), Vec::new()));
        }
        let prof = std::env::var("FITQ2_PROFILE").is_ok();
        let tp0 = std::time::Instant::now();
        let pending = self.submit_tiles_tailbite_async(code, x_tiles, n_tiles, keep_override)?;
        let out = self.finish_tiles_tailbite_async(pending)?;
        if prof {
            eprintln!(
                "      [prof-enc-fused {}] n_tiles={n_tiles} total={:.3}s",
                code.as_str(),
                tp0.elapsed().as_secs_f64()
            );
        }
        Ok(out)
    }

    #[cfg(test)]
    fn encode_tiles_tailbite_twopass_ref(
        &mut self,
        code: Fitq2Code,
        x_tiles: &[f32],
        n_tiles: usize,
        keep_override: Option<usize>,
    ) -> Result<(Vec<u32>, Vec<f32>)> {
        if x_tiles.len() != n_tiles * 256 {
            bail!(
                "encode_tiles_tailbite_twopass_ref: x_tiles len {} != n_tiles({n_tiles})*256",
                x_tiles.len()
            );
        }
        if n_tiles == 0 {
            return Ok((Vec::new(), Vec::new()));
        }
        let tp0 = std::time::Instant::now();
        let prof = false;
        let (states2, dt_roll, dt_p1, dt_p2) = match code {
            Fitq2Code::T2 | Fitq2Code::T2p5 | Fitq2Code::T3 => {
                // Short-horizon Pass 1 (20 steps = 12 warm-up x[52..63] + 8 lookahead x[0..7],
                // shift=52 % 4 == 0 -> exact par0=0 phase alignment; 3.0x-4.5x L=32 memory!).
                const N_P1: usize = 20;
                const WARM_STEPS: usize = 12; // x[52..63] -> 48 floats
                const LOOK_STEPS: usize = 8;  // x[0..7]   -> 32 floats
                let mut x_roll = vec![0.0f32; n_tiles * N_P1 * 4];
                for b in 0..n_tiles {
                    let src = &x_tiles[b * 256..(b + 1) * 256];
                    let dst = &mut x_roll[b * (N_P1 * 4)..(b + 1) * (N_P1 * 4)];
                    dst[0..WARM_STEPS * 4].copy_from_slice(&src[(64 - WARM_STEPS) * 4..256]);
                    dst[WARM_STEPS * 4..N_P1 * 4].copy_from_slice(&src[0..LOOK_STEPS * 4]);
                }
                let dt_roll = tp0.elapsed().as_secs_f64();
                let keep = keep_override.unwrap_or(match code {
                    Fitq2Code::T3 => 128,
                    Fitq2Code::T2p5 => 256,
                    Fitq2Code::T2 => 256,
                    _ => unreachable!(),
                });
                let keep_p1 = (keep / 2).clamp(16, 32).min(keep);
                let k_s = code.k_s() as u32;
                let mask_g = (1u32 << (32 - k_s)) - 1;
                let zeros = vec![0i32; n_tiles];
                let tp1 = std::time::Instant::now();
                let st1 = self.run_fast32_pass(code, &x_roll, n_tiles, N_P1, Some(&zeros), None, keep_p1)?;
                let dt_p1 = tp1.elapsed().as_secs_f64();
                let ov: Vec<i32> = (0..n_tiles)
                    .map(|b| (((st1[b * N_P1 + WARM_STEPS] as u64 as u32) >> k_s) & mask_g) as i32)
                    .collect();
                let tp2 = std::time::Instant::now();
                let res2 = self.run_fast32_pass(code, x_tiles, n_tiles, 64, Some(&ov), Some(&ov), keep)?;
                let dt_p2 = tp2.elapsed().as_secs_f64();
                (res2, dt_roll, dt_p1, dt_p2)
            }
            Fitq2Code::T1p5 => {
                // Q2 coarse-only L=24, kS=6, f_bits=0, R=64 on fast 10.2 KiB pmsplit_fast_q2_k6_128!
                let mut x_roll = vec![0.0f32; x_tiles.len()];
                for b in 0..n_tiles {
                    let src = &x_tiles[b * 256..(b + 1) * 256];
                    let dst = &mut x_roll[b * 256..(b + 1) * 256];
                    dst[0..128].copy_from_slice(&src[128..256]);
                    dst[128..256].copy_from_slice(&src[0..128]);
                }
                let dt_roll = tp0.elapsed().as_secs_f64();
                let keep = keep_override.unwrap_or(128);
                let zeros = vec![0i32; n_tiles];
                let mask_g = (1u32 << 18) - 1;
                let tp1 = std::time::Instant::now();
                let st1 = self.run_split_q2_pass(
                    &x_roll,
                    n_tiles,
                    64,
                    &zeros,
                    None,
                    keep,
                    0,
                    0,
                    Fitq2Code::T1p5.centre_f32(),
                    Fitq2Code::T1p5.unit_f32(),
                    true,
                    None,
                )?;
                let dt_p1 = tp1.elapsed().as_secs_f64();
                let ov: Vec<i32> = (0..n_tiles)
                    .map(|b| (((st1[b * 64 + 32] as u64 as u32) >> 6) & mask_g) as i32)
                    .collect();
                let tp2 = std::time::Instant::now();
                let res2 = self.run_split_q2_pass(
                    x_tiles,
                    n_tiles,
                    64,
                    &ov,
                    Some(&ov),
                    keep,
                    0,
                    0,
                    Fitq2Code::T1p5.centre_f32(),
                    Fitq2Code::T1p5.unit_f32(),
                    true,
                    None,
                )?;
                let dt_p2 = tp2.elapsed().as_secs_f64();
                (res2, dt_roll, dt_p1, dt_p2)
            }
            Fitq2Code::T3p5 => {
                // Full-64 Pass 1 with `skip_fine = true` preserves bit-exact tail-biting seam `ov`
                // (empirical check: short-horizon N_P1=20 drops -0.063 dB at keep=128 because the
                // 262,144-state coarse beam needs full lookahead, whereas skipping Pass-1 fine-bit
                // search is 100% bit-exact!).
                let mut x_roll = vec![0.0f32; x_tiles.len()];
                for b in 0..n_tiles {
                    let src = &x_tiles[b * 256..(b + 1) * 256];
                    let dst = &mut x_roll[b * 256..(b + 1) * 256];
                    dst[0..128].copy_from_slice(&src[128..256]);
                    dst[128..256].copy_from_slice(&src[0..128]);
                }
                let dt_roll = tp0.elapsed().as_secs_f64();
                let keep = keep_override.unwrap_or(512);
                let zeros = vec![0i32; n_tiles];
                let mask_g = (1u32 << 18) - 1;
                let tp1 = std::time::Instant::now();
                let st1 = self.run_split_t3p5_pass(&x_roll, n_tiles, 64, &zeros, None, keep, true, None)?;
                let dt_p1 = tp1.elapsed().as_secs_f64();
                let ov: Vec<i32> = (0..n_tiles)
                    .map(|b| (((st1[b * 64 + 32] as u64 as u32) >> 6) & mask_g) as i32)
                    .collect();
                let tp2 = std::time::Instant::now();
                let res2 = self.run_split_t3p5_pass(x_tiles, n_tiles, 64, &ov, Some(&ov), keep, false, None)?;
                let dt_p2 = tp2.elapsed().as_secs_f64();
                (res2, dt_roll, dt_p1, dt_p2)
            }
        };

        let tp3 = std::time::Instant::now();
        let tw = code.tile_words() as usize;
        let centre = code.centre_f32();
        let unit = code.unit_f32();
        let mut out_words = vec![0u32; n_tiles * tw];
        let mut out_dec = vec![0.0f32; n_tiles * 256];
        let w_ptr = out_words.as_mut_ptr() as usize;
        let d_ptr = out_dec.as_mut_ptr() as usize;

        par_for(n_tiles, |b| {
            let st_tile = &states2[b * 64..(b + 1) * 64];
            let dst_w = unsafe {
                std::slice::from_raw_parts_mut((w_ptr as *mut u32).add(b * tw), tw)
            };
            let dst_d = unsafe {
                std::slice::from_raw_parts_mut((d_ptr as *mut f32).add(b * 256), 256)
            };
            match code {
                Fitq2Code::T2 | Fitq2Code::T2p5 | Fitq2Code::T3 => {
                    let k_s = code.k_s() as usize;
                    let mask = (1u32 << k_s) - 1;
                    let mut syms = [0u32; 64];
                    for t in 0..64usize {
                        let s = st_tile[t] as u64 as u32;
                        syms[t] = s & mask;
                        let packed = fitq2_syav_decode_u8x4(s, t);
                        for v in 0..4usize {
                            let q = ((packed >> (8 * v)) & 0xFF) as f32;
                            dst_d[t * 4 + v] = (q - centre) * unit;
                        }
                    }
                    symbols_to_msb_ring_words_tile(&syms, k_s, dst_w);
                }
                Fitq2Code::T1p5 => {
                    let mut syms_c = [0u32; 64];
                    for t in 0..64usize {
                        let x_c = (st_tile[t] as u64 & 0x00FF_FFFF) as u32;
                        syms_c[t] = x_c & 0x3F;
                        let packed = fitq2_t1p5_decode_u8x4(x_c, t);
                        for v in 0..4usize {
                            let q = ((packed >> (8 * v)) & 0xFF) as f32;
                            dst_d[t * 4 + v] = (q - centre) * unit;
                        }
                    }
                    symbols_to_msb_ring_words_tile(&syms_c, 6, &mut dst_w[0..12]);
                }
                Fitq2Code::T3p5 => {
                    let mut syms_c = [0u32; 64];
                    let mut f_pack = [0u16; 64];
                    for t in 0..64usize {
                        let raw = st_tile[t] as u64;
                        let x_c = (raw & 0x00FF_FFFF) as u32;
                        let fp = ((raw >> 32) & 0xFFFF) as u16;
                        syms_c[t] = x_c & 0x3F;
                        f_pack[t] = fp;
                    }
                    symbols_to_msb_ring_words_tile(&syms_c, 6, &mut dst_w[0..12]);
                    let mut wf = [0u32; 16];
                    pack_fine_words_f2_tile(&f_pack, &mut wf);
                    dst_w[12..28].copy_from_slice(&wf);
                    for t in 0..64usize {
                        let x_c = (st_tile[t] as u64 & 0x00FF_FFFF) as u32;
                        let packed = fitq2_t3p5_decode_u8x4(x_c, wf[t >> 2], t);
                        for v in 0..4usize {
                            let q = ((packed >> (8 * v)) & 0xFF) as f32;
                            dst_d[t * 4 + v] = (q - centre) * unit;
                        }
                    }
                }
            }
        });
        if prof {
            let dt_dec = tp3.elapsed().as_secs_f64();
            eprintln!(
                "      [prof-enc {}] n_tiles={n_tiles} roll={:.3}s p1={:.3}s p2={:.3}s cpu_dec={:.3}s",
                code.as_str(), dt_roll, dt_p1, dt_p2, dt_dec
            );
        }

        Ok((out_words, out_dec))
    }
}

/// Deterministic Rademacher `±1` signs and LSB-first bitmask (`bit c == 1 -> -1.0`).
pub fn make_suh_signs(cols: usize, seed: u64) -> (Vec<f32>, Vec<u8>) {
    assert!(cols.is_multiple_of(128));
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let mut signs = Vec::with_capacity(cols);
    let mut bits = vec![0u8; cols / 8];
    for c in 0..cols {
        let neg = (rng.next_u32() & 1) != 0;
        signs.push(if neg { -1.0f32 } else { 1.0f32 });
        if neg {
            bits[c >> 3] |= 1u8 << (c & 7);
        }
    }
    (signs, bits)
}

/// Apply 1-sided forward `had128` to `[rows, cols]` row-major matrix: `W_rot = (W * suh) @ H_128`.
pub fn had128_fwd_rows(w: &[f32], rows: usize, cols: usize, suh: &[f32]) -> Vec<f32> {
    assert!(cols.is_multiple_of(128));
    let mut out = w.to_vec();
    let ptr = out.as_mut_ptr() as usize;
    par_for(rows, |r| {
        let row = unsafe { std::slice::from_raw_parts_mut((ptr as *mut f32).add(r * cols), cols) };
        for (v, &s) in row.iter_mut().zip(suh.iter()) {
            *v *= s;
        }
        for ch in row.chunks_exact_mut(128) {
            fwht_in_place_f32(ch);
        }
    });
    out
}

/// Apply 1-sided inverse `had128` to `[rows, cols]` row-major matrix: `W = (W_rot @ H_128) * suh`.
pub fn had128_inv_rows(w_rot: &[f32], rows: usize, cols: usize, suh: &[f32]) -> Vec<f32> {
    assert!(cols.is_multiple_of(128));
    let mut out = w_rot.to_vec();
    let ptr = out.as_mut_ptr() as usize;
    par_for(rows, |r| {
        let row = unsafe { std::slice::from_raw_parts_mut((ptr as *mut f32).add(r * cols), cols) };
        for ch in row.chunks_exact_mut(128) {
            fwht_in_place_f32(ch);
        }
        for (v, &s) in row.iter_mut().zip(suh.iter()) {
            *v *= s;
        }
    });
    out
}

/// Apply 1-sided forward `had128` to symmetric `[cols, cols]` Hessian `H`:
/// `H_rot = H_128 * diag(suh) * H * diag(suh) * H_128`.
pub fn had128_fwd_hessian(h: &[f64], cols: usize, suh: &[f32]) -> Vec<f64> {
    assert!(cols.is_multiple_of(128));
    let mut tmp = vec![0.0f32; cols * cols];
    // Step 1: multiply rows & cols by suh, then FWHT along each row.
    for r in 0..cols {
        let sr = suh[r];
        let src = &h[r * cols..(r + 1) * cols];
        let dst = &mut tmp[r * cols..(r + 1) * cols];
        for c in 0..cols {
            dst[c] = (src[c] as f32) * sr * suh[c];
        }
        for ch in dst.chunks_exact_mut(128) {
            fwht_in_place_f32(ch);
        }
    }
    // Step 2: transpose, FWHT along each row (= original cols), symmetrize into f64.
    let mut tmp2 = vec![0.0f32; cols * cols];
    for r in 0..cols {
        for c in 0..cols {
            tmp2[c * cols + r] = tmp[r * cols + c];
        }
    }
    for r in 0..cols {
        let row = &mut tmp2[r * cols..(r + 1) * cols];
        for ch in row.chunks_exact_mut(128) {
            fwht_in_place_f32(ch);
        }
    }
    let mut out = vec![0.0f64; cols * cols];
    for r in 0..cols {
        for c in 0..cols {
            out[r * cols + c] = 0.5 * ((tmp2[r * cols + c] as f64) + (tmp2[c * cols + r] as f64));
        }
    }
    out
}

/// Hessian representation: either full `[cols, cols]` (exact for `w1` `768x768`) or
/// block-128 diagonal `[cols/128, 128, 128]` (exact within every `had128` block, `1024x` faster Cholesky for `w2`).
pub enum HessianKind<'a> {
    Identity,
    Full(&'a [f64]),
    Block128(&'a [f64]),
}

/// Apply 1-sided forward `had128` to block-128 diagonal Hessian `[cols/128, 128, 128]`.
pub fn had128_fwd_hessian_blk128(h_blk: &[f64], cols: usize, suh: &[f32]) -> Vec<f64> {
    assert!(cols.is_multiple_of(128));
    let nblk = cols / 128;
    assert_eq!(h_blk.len(), nblk * 128 * 128);
    let mut out = vec![0.0f64; nblk * 128 * 128];
    let out_ptr = out.as_mut_ptr() as usize;
    par_for(nblk, |b| {
        let src_b = &h_blk[b * 16384..(b + 1) * 16384];
        let s_b = &suh[b * 128..(b + 1) * 128];
        let rot_b = had128_fwd_hessian(src_b, 128, s_b);
        let dst_b = unsafe {
            std::slice::from_raw_parts_mut((out_ptr as *mut f64).add(b * 16384), 16384)
        };
        dst_b.copy_from_slice(&rot_b);
    });
    out
}

/// Precomputed 16-column Block-LDLQ operator (either full `[cols, cols]` or block-128 diagonal `[cols/128, 128, 128]`).
pub struct BlockLdlqPlan {
    pub cols: usize,
    pub is_blk128: bool,
    pub h_damped: Vec<f64>,
    /// For full plan: `update_mats[b]` is `[16, cols - (b+1)*16]`.
    /// For blk128 plan: `update_mats[b]` is `[16, 128 - ((b%8)+1)*16]` (update stays inside current 128-col block!).
    pub update_mats: Vec<Vec<f32>>,
}

/// Build a fast block-128 diagonal `BlockLdlqPlan` (32 independent `128x128` reversed Cholesky solves -> `<1 ms`!).
pub fn build_block_ldlq_plan_blk128(h_rot_blk: &[f64], cols: usize, damp: f64) -> Result<BlockLdlqPlan> {
    assert!(cols.is_multiple_of(128));
    let nblk = cols / 128;
    assert_eq!(h_rot_blk.len(), nblk * 16384);
    let mut h_damped = vec![0.0f64; nblk * 16384];
    let mut update_mats = vec![Vec::new(); cols / 16];
    for b in 0..nblk {
        let sub = build_block_ldlq_plan(&h_rot_blk[b * 16384..(b + 1) * 16384], 128, damp)?;
        h_damped[b * 16384..(b + 1) * 16384].copy_from_slice(&sub.h_damped);
        for local_c in 0..8 {
            update_mats[b * 8 + local_c] = sub.update_mats[local_c].clone();
        }
    }
    Ok(BlockLdlqPlan {
        cols,
        is_blk128: true,
        h_damped,
        update_mats,
    })
}

/// Compute `H_damped = H + damp * mean(diag(H)) * I`, factor `H_damped^{-1} = U^T U` (`U` upper-triangular)
/// via reversed Cholesky (`P H P = L L^T`, then `U = P L^{-T} P`), and precompute `M_b = U_{b,b}^{-1} U_{b, rest}`
/// for every 16-column block `b`.
pub fn build_block_ldlq_plan(h_rot: &[f64], cols: usize, damp: f64) -> Result<BlockLdlqPlan> {
    assert_eq!(h_rot.len(), cols * cols);
    assert!(cols.is_multiple_of(16));
    let mut diag_sum = 0.0f64;
    for i in 0..cols {
        diag_sum += h_rot[i * cols + i].max(0.0);
    }
    let mean_diag = (diag_sum / (cols as f64)).max(1e-12);
    let mut h_damped = h_rot.to_vec();
    let ridge = damp * mean_diag;
    for i in 0..cols {
        h_damped[i * cols + i] += ridge;
    }

    // Reversed Cholesky: factor A[i, j] = H_damped[cols-1-i, cols-1-j] = L L^T.
    let mut l_mat = vec![0.0f64; cols * cols];
    for i in 0..cols {
        let ri = cols - 1 - i;
        for j in 0..=i {
            let rj = cols - 1 - j;
            let mut sum = h_damped[ri * cols + rj];
            for k in 0..j {
                sum -= l_mat[i * cols + k] * l_mat[j * cols + k];
            }
            if i == j {
                if sum <= 0.0 || !sum.is_finite() {
                    bail!("Block-LDLQ Cholesky failed (non-SPD) at reversed pivot {i} (sum={sum})");
                }
                l_mat[i * cols + j] = sum.sqrt();
            } else {
                l_mat[i * cols + j] = sum / l_mat[j * cols + j];
            }
        }
    }

    // Invert lower-triangular L -> L_inv (lower-triangular): L * L_inv = I.
    let mut l_inv = vec![0.0f64; cols * cols];
    for j in 0..cols {
        let d = 1.0 / l_mat[j * cols + j];
        l_inv[j * cols + j] = d;
        for i in (j + 1)..cols {
            let mut sum = 0.0f64;
            for k in j..i {
                sum += l_mat[i * cols + k] * l_inv[k * cols + j];
            }
            l_inv[i * cols + j] = -sum / l_mat[i * cols + i];
        }
    }

    // U = P L_inv P is upper-triangular and satisfies U^T U = H_damped^{-1}:
    // For r <= c, cols-1-r >= cols-1-c lies in the lower triangle of L_inv.
    let mut u_mat = vec![0.0f64; cols * cols];
    for r in 0..cols {
        for c in r..cols {
            u_mat[r * cols + c] = l_inv[(cols - 1 - r) * cols + (cols - 1 - c)];
        }
    }

    // For each 16-col block b, solve U_{b,b} * M_b = U_{b, rest} by back-substitution (U_{b,b} is upper-triangular!).
    let n_blk = cols / 16;
    let mut update_mats = Vec::with_capacity(n_blk);
    for b in 0..n_blk {
        let c0 = b * 16;
        let c1 = c0 + 16;
        let rest = cols - c1;
        if rest == 0 {
            update_mats.push(Vec::new());
            continue;
        }
        let mut m_f64 = vec![0.0f64; 16 * rest];
        for r in (0..16).rev() {
            let diag = u_mat[(c0 + r) * cols + (c0 + r)];
            for j in 0..rest {
                let mut rhs = u_mat[(c0 + r) * cols + (c1 + j)];
                for k in (r + 1)..16 {
                    rhs -= u_mat[(c0 + r) * cols + (c0 + k)] * m_f64[k * rest + j];
                }
                m_f64[r * rest + j] = rhs / diag;
            }
        }
        update_mats.push(m_f64.into_iter().map(|v| v as f32).collect());
    }

    Ok(BlockLdlqPlan {
        cols,
        is_blk128: false,
        h_damped,
        update_mats,
    })
}

pub struct Fitq2QuantResult {
    pub blob: Vec<u8>,
    pub snr_fitq1_db: f64,
    pub snr_fitq2_db: f64,
    pub rel_err_fitq2: f64,
}

/// Cached `f32` Reverse-LDLQ factorization `H_rot + lambda * I = U D U^T` (`U` unit upper-triangular),
/// built ONCE per `(layer, h_key)` using L1-tiled `rotate_hessian_had_f32` + 128-blocked multi-threaded
/// `factor_reverse_ldlq_f32_in_place` (handles Muse `19968x19968` `down_proj` in ~3s instead of ~15m!)
/// and reused across projections sharing the same input Hessian (`q_proj`+`attn_gate`, `mlp_gate`+`up`)
/// AND across all 4 FITQ2 bit-rates (`t3p5`, `t3`, `t2p5`, `t2`)!
pub struct CachedLdlqPlanF32 {
    pub cols: usize,
    pub h_damped_orig_f32: Vec<f32>,
    pub u_rot_f32: Vec<f32>,
}

impl CachedLdlqPlanF32 {
    pub fn build(h_orig_f32: &[f32], cols: usize, suh_signs: &[f32], damp: f64) -> Self {
        assert_eq!(h_orig_f32.len(), cols * cols);
        assert_eq!(suh_signs.len(), cols);
        let mut diag_sum = 0.0f64;
        for i in 0..cols {
            diag_sum += (h_orig_f32[i * cols + i] as f64).max(0.0);
        }
        let ridge = (damp * (diag_sum / (cols.max(1) as f64)).max(1e-12)) as f32;
        let mut h_damped_orig_f32 = h_orig_f32.to_vec();
        for i in 0..cols {
            h_damped_orig_f32[i * cols + i] += ridge;
        }
        let mut u_rot_f32 = crate::glimmer::exl3::rotate_hessian_had_f32(h_orig_f32, cols, suh_signs);
        let _d = crate::glimmer::exl3::factor_reverse_ldlq_f32_in_place(&mut u_rot_f32, cols, damp);
        Self {
            cols,
            h_damped_orig_f32,
            u_rot_f32,
        }
    }
}

/// Rate-invariant pre-computed data for a dense projection (`w_rot_orig`, per-row `rms`,
/// and `wh_all_orig = W_orig @ H_damped`), hoisted ONCE outside `for &code in &codes`!
#[cfg(target_os = "macos")]
pub struct PreppedDenseMatrixF32 {
    pub rows: usize,
    pub cols: usize,
    pub w_rot_orig: Vec<f32>,
    pub rms: Vec<f32>,
    pub wh_all_orig: Vec<f32>,
}

#[cfg(target_os = "macos")]
impl PreppedDenseMatrixF32 {
    pub fn build(
        mut ops: Option<&mut crate::nemochonk::metal_ops::NemoMetalOps>,
        w_orig: &[f32],
        rows: usize,
        cols: usize,
        cached: &CachedLdlqPlanF32,
        suh_signs: &[f32],
        rhs_already_loaded: bool,
    ) -> Result<Self> {
        if !rows.is_multiple_of(16) || !cols.is_multiple_of(128) {
            bail!("FITQ2 requires rows % 16 == 0 and cols % 128 == 0, got [{rows}, {cols}]");
        }
        assert_eq!(cached.cols, cols);
        let w_rot_orig = had128_fwd_rows(w_orig, rows, cols, suh_signs);
        let mut rms = vec![1.0f32; rows];
        for r in 0..rows {
            let row = &w_rot_orig[r * cols..(r + 1) * cols];
            let ss: f64 = row.iter().map(|&v| (v as f64) * (v as f64)).sum();
            let v = (ss / (cols as f64)).sqrt() as f32;
            rms[r] = if v > 1e-12 && v.is_finite() { v } else { 1.0 };
        }
        let mut wh_all_orig = vec![0.0f32; rows * cols];
        let chunk_rows = 2048usize;
        if let Some(mops) = ops.as_deref_mut() {
            if !rhs_already_loaded {
                mops.load_rhs_f32(&cached.h_damped_orig_f32)?;
            }
            let mut r0 = 0usize;
            while r0 < rows {
                let r1 = (r0 + chunk_rows).min(rows);
                let rlen = r1 - r0;
                let w_chunk = &w_orig[r0 * cols..r1 * cols];
                let wh = mops.mm_f32_t_cached_rhs(w_chunk, rlen, cols, cols)?;
                wh_all_orig[r0 * cols..r1 * cols].copy_from_slice(&wh);
                r0 = r1;
            }
        } else {
            let wh_p = wh_all_orig.as_mut_ptr() as usize;
            par_for(rows, |r| {
                let wr = &w_orig[r * cols..(r + 1) * cols];
                let whr = unsafe {
                    std::slice::from_raw_parts_mut((wh_p as *mut f32).add(r * cols), cols)
                };
                for j in 0..cols {
                    let wj = wr[j];
                    let hrow = &cached.h_damped_orig_f32[j * cols..(j + 1) * cols];
                    for k in 0..cols {
                        whr[k] += wj * hrow[k];
                    }
                }
            });
        }
        Ok(Self {
            rows,
            cols,
            w_rot_orig,
            rms,
            wh_all_orig,
        })
    }
}

/// Ultra-fast Muse/Dense FITQ2 Block-LDLQ quantizer using pre-hoisted `PreppedDenseMatrixF32` +
/// persistent GPU `H_damped` RHS buffer (zero re-copy of `H_damped`, zero re-rotation, zero
/// re-computation of `W @ H_damped` across rates!).
#[cfg(target_os = "macos")]
#[allow(clippy::too_many_arguments)]
pub fn quantize_matrix_fitq2_with_prepped_ldlq(
    enc: &mut MetalFitq2Encoder,
    mut ops: Option<&mut crate::nemochonk::metal_ops::NemoMetalOps>,
    prepped: &PreppedDenseMatrixF32,
    w_orig: &[f32],
    code: Fitq2Code,
    cached: &CachedLdlqPlanF32,
    suh_signs: &[f32],
    suh_bits: &[u8],
    keep_override: Option<usize>,
    syav_prescale_override: Option<f32>,
    h_out_diag: Option<&[f64]>,
    rhs_already_loaded: bool,
) -> Result<(Fitq2QuantResult, f64, f64, f64)> {
    let rows = prepped.rows;
    let cols = prepped.cols;
    assert_eq!(cached.cols, cols);
    let w_rot_orig = &prepped.w_rot_orig;
    let gamma = syav_prescale_for_code(code, syav_prescale_override);
    let s_row_init: Vec<f32> = prepped.rms.iter().map(|&r| r * gamma).collect();

    let tr = rows / 16;
    let tc = cols / 16;
    let tw = code.tile_words() as usize;
    let mut tile_words_all = vec![0u32; tr * tc * tw];
    let mut w_acc = vec![0.0f32; rows * cols];
    let mut q_rot = vec![0.0f32; rows * cols];
    let mut x_blk = vec![0.0f32; tr * 256];

    // T2.2: Panel-blocked (B_PANEL = 256) delayed GEMM Block-LDLQ!
    // Keeps 16-col OBS updates strictly inside an L2-resident `[rows, 256]` panel (`~6.8 MiB`),
    // then flushes ONE Apple AMX `cblas_sgemm` rank-256 trailing update per panel (`16x` less DRAM traffic!).
    const B_PANEL: usize = 256;
    let mut e_panel = vec![0.0f32; rows * B_PANEL];
    let u_mat = &cached.u_rot_f32;
    for c_tile in 0..tc {
        let c0 = c_tile * 16;
        let c1 = c0 + 16;
        let panel_start = (c0 / B_PANEL) * B_PANEL;
        let panel_end = (panel_start + B_PANEL).min(cols);
        let p_off = c0 - panel_start;
        let in_panel_rest = panel_end - c1;

        let x_ptr = x_blk.as_mut_ptr() as usize;
        par_for(tr, |r_tile| {
            let r0 = r_tile * 16;
            let dst = unsafe {
                std::slice::from_raw_parts_mut((x_ptr as *mut f32).add(r_tile * 256), 256)
            };
            for lr in 0..16 {
                let row = r0 + lr;
                let inv_s = 1.0 / s_row_init[row];
                let w_row = &w_rot_orig[row * cols + c0..row * cols + c1];
                let a_row = &w_acc[row * cols + c0..row * cols + c1];
                // Exact 16x16 unit-upper-triangular forward substitution: X_b * U_{b,b} = A_b
                let mut x16 = [0.0f32; 16];
                for j in 0..16 {
                    let mut v = a_row[j];
                    for i in 0..j {
                        v -= x16[i] * u_mat[(c0 + i) * cols + (c0 + j)];
                    }
                    x16[j] = v;
                    dst[lr * 16 + j] = (w_row[j] + v) * inv_s;
                }
            }
        });

        let (words_blk, dec_blk) = enc.encode_tiles_tailbite(code, &x_blk, tr, keep_override)?;

        let tw_ptr = tile_words_all.as_mut_ptr() as usize;
        let qr_ptr = q_rot.as_mut_ptr() as usize;
        let wa_ptr = w_acc.as_mut_ptr() as usize;
        let ep_ptr = e_panel.as_mut_ptr() as usize;
        par_for(tr, |r_tile| {
            let r0 = r_tile * 16;
            unsafe {
                let dst_w = std::slice::from_raw_parts_mut(
                    (tw_ptr as *mut u32).add((r_tile * tc + c_tile) * tw),
                    tw,
                );
                dst_w.copy_from_slice(&words_blk[r_tile * tw..(r_tile + 1) * tw]);
            }
            let dec = &dec_blk[r_tile * 256..(r_tile + 1) * 256];
            for lr in 0..16 {
                let row = r0 + lr;
                let s = s_row_init[row];
                let qr = unsafe {
                    std::slice::from_raw_parts_mut((qr_ptr as *mut f32).add(row * cols + c0), 16)
                };
                let wr = &w_rot_orig[row * cols + c0..row * cols + c1];
                let ep = unsafe {
                    std::slice::from_raw_parts_mut((ep_ptr as *mut f32).add(row * B_PANEL + p_off), 16)
                };
                for lc in 0..16 {
                    let qv = dec[lr * 16 + lc] * s;
                    qr[lc] = qv;
                    ep[lc] = wr[lc] - qv;
                }
                if in_panel_rest > 0 {
                    let wa = unsafe {
                        std::slice::from_raw_parts_mut(
                            (wa_ptr as *mut f32).add(row * cols + c1),
                            in_panel_rest,
                        )
                    };
                    for k in 0..16 {
                        let ek = ep[k];
                        if ek == 0.0 {
                            continue;
                        }
                        let urow = &u_mat[(c0 + k) * cols + c1..(c0 + k) * cols + panel_end];
                        for j in 0..in_panel_rest {
                            wa[j] += ek * urow[j];
                        }
                    }
                }
            }
        });

        // Panel complete -> ONE Apple AMX `cblas_sgemm` rank-256 trailing update across `panel_end..cols`!
        if c1 == panel_end && panel_end < cols {
            let p_w = panel_end - panel_start;
            let trail = cols - panel_end;
            // CblasRowMajor=101, CblasNoTrans=111: W_acc[:, panel_end..] += E_panel[:, 0..p_w] @ U[panel_start..panel_end, panel_end..]
            unsafe {
                cblas_sgemm(
                    101,
                    111,
                    111,
                    rows as i32,
                    trail as i32,
                    p_w as i32,
                    1.0f32,
                    e_panel.as_ptr(),
                    B_PANEL as i32,
                    u_mat.as_ptr().add(panel_start * cols + panel_end),
                    cols as i32,
                    1.0f32,
                    w_acc.as_mut_ptr().add(panel_end),
                    cols as i32,
                );
            }
        }
    }

    // Closed-form FP32 Hessian-weighted per-row scale refit + zero-extra-FLOP two-sided H_in x H_out error!
    // Reuses precomputed `prepped.wh_all_orig` AND persistent GPU `H_damped` RHS!
    let q_orig = had128_inv_rows(&q_rot, rows, cols, suh_signs);
    if !rhs_already_loaded {
        if let Some(mops) = ops.as_deref_mut() {
            mops.load_rhs_f32(&cached.h_damped_orig_f32)?;
        }
    }
    let mut s_final = vec![1.0f32; rows];
    let mut whw = 0.0f64;
    let mut e1 = 0.0f64;
    let mut e2 = 0.0f64;
    let mut num_2s = 0.0f64;
    let mut den_2s = 0.0f64;

    let chunk_rows = 2048usize;
    let mut r0 = 0usize;
    while r0 < rows {
        let r1 = (r0 + chunk_rows).min(rows);
        let rlen = r1 - r0;
        let w_chunk = &w_orig[r0 * cols..r1 * cols];
        let q_chunk = &q_orig[r0 * cols..r1 * cols];
        let wh_all = &prepped.wh_all_orig[r0 * cols..r1 * cols];
        let qh_all = if let Some(mops) = ops.as_deref_mut() {
            mops.mm_f32_t_cached_rhs(q_chunk, rlen, cols, cols)?
        } else {
            let mut qh = vec![0.0f32; rlen * cols];
            let qh_p = qh.as_mut_ptr() as usize;
            par_for(rlen, |ri| {
                let qr = &q_chunk[ri * cols..(ri + 1) * cols];
                let qhr = unsafe {
                    std::slice::from_raw_parts_mut((qh_p as *mut f32).add(ri * cols), cols)
                };
                for j in 0..cols {
                    let qj = qr[j];
                    let hrow = &cached.h_damped_orig_f32[j * cols..(j + 1) * cols];
                    for k in 0..cols {
                        qhr[k] += qj * hrow[k];
                    }
                }
            });
            qh
        };

        for ri in 0..rlen {
            let r = r0 + ri;
            let wr = &w_chunk[ri * cols..(ri + 1) * cols];
            let qr = &q_chunk[ri * cols..(ri + 1) * cols];
            let wh = &wh_all[ri * cols..(ri + 1) * cols];
            let qh = &qh_all[ri * cols..(ri + 1) * cols];
            let mut num = 0.0f64;
            let mut den = 0.0f64;
            let mut r_whw = 0.0f64;
            let mut r_e1 = 0.0f64;
            for k in 0..cols {
                let wk = wr[k] as f64;
                let qk = qr[k] as f64;
                let whk = wh[k] as f64;
                let qhk = qh[k] as f64;
                num += qhk * wk;
                den += qhk * qk;
                r_whw += whk * wk;
                r_e1 += (whk - qhk) * (wk - qk);
            }
            let alpha = if den > 1e-30 && num.is_finite() {
                (num / den) as f32
            } else {
                1.0f32
            };
            let a64 = alpha as f64;
            let r_e2 = (r_whw - 2.0 * a64 * num + a64 * a64 * den).max(0.0);
            s_final[r] = s_row_init[r] * alpha;
            whw += r_whw.max(0.0);
            e1 += r_e1.max(0.0);
            e2 += r_e2;
            let ho = h_out_diag.map(|d| d[r].max(0.0)).unwrap_or(1.0);
            num_2s += ho * r_e2;
            den_2s += ho * r_whw.max(0.0);
        }
        r0 = r1;
    }

    let rel1 = (e1 / whw.max(1e-30)).max(1e-16);
    let rel2 = (e2 / whw.max(1e-30)).max(1e-16);
    let rel_2s = (num_2s / den_2s.max(1e-30)).max(1e-16);
    let snr_2s = 10.0 * (1.0 / rel_2s).log10();
    let blob = pack_fitq2_matrix(code, rows, cols, &tile_words_all, &s_final, Some(suh_bits))?;
    Ok((
        Fitq2QuantResult {
            blob,
            snr_fitq1_db: 10.0 * (1.0 / rel1).log10(),
            snr_fitq2_db: 10.0 * (1.0 / rel2).log10(),
            rel_err_fitq2: rel2,
        },
        num_2s,
        rel_2s,
        snr_2s,
    ))
}

/// T2.2: Quantize TWO paired dense matrices sharing the exact same `(cols, CachedLdlqPlanF32, suh_signs)`
/// (e.g. Muse `(q_proj, attn_gate_proj)` or `(mlp_gate_proj, up_proj)`) in a single stacked panel-256
/// Block-LDLQ + fused Viterbi pass, doubling tiles/launch (`tr: 256 -> 512` on attention) and halving
/// `U` streaming & command-buffer launches, then packing two separate bit-exact `"FTQ2"` blobs!
#[cfg(target_os = "macos")]
#[allow(clippy::too_many_arguments)]
pub fn quantize_paired_matrices_fitq2_with_prepped_ldlq(
    enc: &mut MetalFitq2Encoder,
    mut ops: Option<&mut crate::nemochonk::metal_ops::NemoMetalOps>,
    prepped_a: &PreppedDenseMatrixF32,
    w_orig_a: &[f32],
    h_out_a: Option<&[f64]>,
    prepped_b: &PreppedDenseMatrixF32,
    w_orig_b: &[f32],
    h_out_b: Option<&[f64]>,
    code: Fitq2Code,
    cached: &CachedLdlqPlanF32,
    suh_signs: &[f32],
    suh_bits: &[u8],
    keep_override: Option<usize>,
    syav_prescale_override: Option<f32>,
    rhs_already_loaded: bool,
) -> Result<(
    (Fitq2QuantResult, f64, f64, f64),
    (Fitq2QuantResult, f64, f64, f64),
)> {
    let rows_a = prepped_a.rows;
    let rows_b = prepped_b.rows;
    let cols = prepped_a.cols;
    assert_eq!(prepped_b.cols, cols);
    assert_eq!(cached.cols, cols);
    let rows_tot = rows_a + rows_b;
    let tr_a = rows_a / 16;
    let tr_tot = rows_tot / 16;
    let tc = cols / 16;
    let tw = code.tile_words() as usize;

    let gamma = syav_prescale_for_code(code, syav_prescale_override);
    let mut s_row_init = Vec::with_capacity(rows_tot);
    for &r in &prepped_a.rms {
        s_row_init.push(r * gamma);
    }
    for &r in &prepped_b.rms {
        s_row_init.push(r * gamma);
    }
    let mut w_rot_tot = Vec::with_capacity(rows_tot * cols);
    w_rot_tot.extend_from_slice(&prepped_a.w_rot_orig);
    w_rot_tot.extend_from_slice(&prepped_b.w_rot_orig);

    let mut tile_words_all = vec![0u32; tr_tot * tc * tw];
    let mut w_acc = vec![0.0f32; rows_tot * cols];
    let mut q_rot_tot = vec![0.0f32; rows_tot * cols];
    let mut x_blk = vec![0.0f32; tr_tot * 256];

    const B_PANEL: usize = 256;
    let mut e_panel = vec![0.0f32; rows_tot * B_PANEL];
    let u_mat = &cached.u_rot_f32;

    for c_tile in 0..tc {
        let c0 = c_tile * 16;
        let c1 = c0 + 16;
        let panel_start = (c0 / B_PANEL) * B_PANEL;
        let panel_end = (panel_start + B_PANEL).min(cols);
        let p_off = c0 - panel_start;
        let in_panel_rest = panel_end - c1;

        let x_ptr = x_blk.as_mut_ptr() as usize;
        par_for(tr_tot, |r_tile| {
            let r0 = r_tile * 16;
            let dst = unsafe {
                std::slice::from_raw_parts_mut((x_ptr as *mut f32).add(r_tile * 256), 256)
            };
            for lr in 0..16 {
                let row = r0 + lr;
                let inv_s = 1.0 / s_row_init[row];
                let w_row = &w_rot_tot[row * cols + c0..row * cols + c1];
                let a_row = &w_acc[row * cols + c0..row * cols + c1];
                let mut x16 = [0.0f32; 16];
                for j in 0..16 {
                    let mut v = a_row[j];
                    for i in 0..j {
                        v -= x16[i] * u_mat[(c0 + i) * cols + (c0 + j)];
                    }
                    x16[j] = v;
                    dst[lr * 16 + j] = (w_row[j] + v) * inv_s;
                }
            }
        });

        let (words_blk, dec_blk) = enc.encode_tiles_tailbite(code, &x_blk, tr_tot, keep_override)?;

        let tw_ptr = tile_words_all.as_mut_ptr() as usize;
        let qr_ptr = q_rot_tot.as_mut_ptr() as usize;
        let wa_ptr = w_acc.as_mut_ptr() as usize;
        let ep_ptr = e_panel.as_mut_ptr() as usize;
        par_for(tr_tot, |r_tile| {
            let r0 = r_tile * 16;
            unsafe {
                let dst_w = std::slice::from_raw_parts_mut(
                    (tw_ptr as *mut u32).add((r_tile * tc + c_tile) * tw),
                    tw,
                );
                dst_w.copy_from_slice(&words_blk[r_tile * tw..(r_tile + 1) * tw]);
            }
            let dec = &dec_blk[r_tile * 256..(r_tile + 1) * 256];
            for lr in 0..16 {
                let row = r0 + lr;
                let s = s_row_init[row];
                let qr = unsafe {
                    std::slice::from_raw_parts_mut((qr_ptr as *mut f32).add(row * cols + c0), 16)
                };
                let wr = &w_rot_tot[row * cols + c0..row * cols + c1];
                let ep = unsafe {
                    std::slice::from_raw_parts_mut((ep_ptr as *mut f32).add(row * B_PANEL + p_off), 16)
                };
                for lc in 0..16 {
                    let qv = dec[lr * 16 + lc] * s;
                    qr[lc] = qv;
                    ep[lc] = wr[lc] - qv;
                }
                if in_panel_rest > 0 {
                    let wa = unsafe {
                        std::slice::from_raw_parts_mut(
                            (wa_ptr as *mut f32).add(row * cols + c1),
                            in_panel_rest,
                        )
                    };
                    for k in 0..16 {
                        let ek = ep[k];
                        if ek == 0.0 {
                            continue;
                        }
                        let urow = &u_mat[(c0 + k) * cols + c1..(c0 + k) * cols + panel_end];
                        for j in 0..in_panel_rest {
                            wa[j] += ek * urow[j];
                        }
                    }
                }
            }
        });

        if c1 == panel_end && panel_end < cols {
            let p_w = panel_end - panel_start;
            let trail = cols - panel_end;
            unsafe {
                cblas_sgemm(
                    101,
                    111,
                    111,
                    rows_tot as i32,
                    trail as i32,
                    p_w as i32,
                    1.0f32,
                    e_panel.as_ptr(),
                    B_PANEL as i32,
                    u_mat.as_ptr().add(panel_start * cols + panel_end),
                    cols as i32,
                    1.0f32,
                    w_acc.as_mut_ptr().add(panel_end),
                    cols as i32,
                );
            }
        }
    }

    drop(w_acc);
    drop(e_panel);
    drop(w_rot_tot);

    if !rhs_already_loaded {
        if let Some(mops) = ops.as_deref_mut() {
            mops.load_rhs_f32(&cached.h_damped_orig_f32)?;
        }
    }

    let finish_half = |ops_opt: &mut Option<&mut crate::nemochonk::metal_ops::NemoMetalOps>,
                       q_rot_slice: &[f32],
                       tw_slice: &[u32],
                       w_orig: &[f32],
                       wh_orig: &[f32],
                       s_init: &[f32],
                       h_out: Option<&[f64]>,
                       rows: usize|
     -> Result<(Fitq2QuantResult, f64, f64, f64)> {
        let q_orig = had128_inv_rows(q_rot_slice, rows, cols, suh_signs);
        let mut s_final = vec![1.0f32; rows];
        let mut whw = 0.0f64;
        let mut e1 = 0.0f64;
        let mut e2 = 0.0f64;
        let mut num_2s = 0.0f64;
        let mut den_2s = 0.0f64;
        let chunk_rows = 2048usize;
        let mut r0 = 0usize;
        while r0 < rows {
            let r1 = (r0 + chunk_rows).min(rows);
            let rlen = r1 - r0;
            let w_chunk = &w_orig[r0 * cols..r1 * cols];
            let q_chunk = &q_orig[r0 * cols..r1 * cols];
            let wh_all = &wh_orig[r0 * cols..r1 * cols];
            let qh_all = if let Some(mops) = ops_opt.as_deref_mut() {
                mops.mm_f32_t_cached_rhs(q_chunk, rlen, cols, cols)?
            } else {
                let mut qh = vec![0.0f32; rlen * cols];
                let qh_p = qh.as_mut_ptr() as usize;
                par_for(rlen, |ri| {
                    let qr = &q_chunk[ri * cols..(ri + 1) * cols];
                    let qhr = unsafe {
                        std::slice::from_raw_parts_mut((qh_p as *mut f32).add(ri * cols), cols)
                    };
                    for j in 0..cols {
                        let qj = qr[j];
                        let hrow = &cached.h_damped_orig_f32[j * cols..(j + 1) * cols];
                        for k in 0..cols {
                            qhr[k] += qj * hrow[k];
                        }
                    }
                });
                qh
            };
            for ri in 0..rlen {
                let r = r0 + ri;
                let wr = &w_chunk[ri * cols..(ri + 1) * cols];
                let qr = &q_chunk[ri * cols..(ri + 1) * cols];
                let wh = &wh_all[ri * cols..(ri + 1) * cols];
                let qh = &qh_all[ri * cols..(ri + 1) * cols];
                let mut num = 0.0f64;
                let mut den = 0.0f64;
                let mut r_whw = 0.0f64;
                let mut r_e1 = 0.0f64;
                for k in 0..cols {
                    let wk = wr[k] as f64;
                    let qk = qr[k] as f64;
                    let whk = wh[k] as f64;
                    let qhk = qh[k] as f64;
                    num += qhk * wk;
                    den += qhk * qk;
                    r_whw += whk * wk;
                    r_e1 += (whk - qhk) * (wk - qk);
                }
                let alpha = if den > 1e-30 && num.is_finite() {
                    (num / den) as f32
                } else {
                    1.0f32
                };
                let a64 = alpha as f64;
                let r_e2 = (r_whw - 2.0 * a64 * num + a64 * a64 * den).max(0.0);
                s_final[r] = s_init[r] * alpha;
                whw += r_whw.max(0.0);
                e1 += r_e1.max(0.0);
                e2 += r_e2;
                let ho = h_out.map(|d| d[r].max(0.0)).unwrap_or(1.0);
                num_2s += ho * r_e2;
                den_2s += ho * r_whw.max(0.0);
            }
            r0 = r1;
        }
        let rel1 = (e1 / whw.max(1e-30)).max(1e-16);
        let rel2 = (e2 / whw.max(1e-30)).max(1e-16);
        let rel_2s = (num_2s / den_2s.max(1e-30)).max(1e-16);
        let snr_2s = 10.0 * (1.0 / rel_2s).log10();
        let blob = pack_fitq2_matrix(code, rows, cols, tw_slice, &s_final, Some(suh_bits))?;
        Ok((
            Fitq2QuantResult {
                blob,
                snr_fitq1_db: 10.0 * (1.0 / rel1).log10(),
                snr_fitq2_db: 10.0 * (1.0 / rel2).log10(),
                rel_err_fitq2: rel2,
            },
            num_2s,
            rel_2s,
            snr_2s,
        ))
    };

    let tw_split = tr_a * tc * tw;
    let res_a = finish_half(
        &mut ops,
        &q_rot_tot[0..rows_a * cols],
        &tile_words_all[0..tw_split],
        w_orig_a,
        &prepped_a.wh_all_orig,
        &s_row_init[0..rows_a],
        h_out_a,
        rows_a,
    )?;
    let res_b = finish_half(
        &mut ops,
        &q_rot_tot[rows_a * cols..rows_tot * cols],
        &tile_words_all[tw_split..],
        w_orig_b,
        &prepped_b.wh_all_orig,
        &s_row_init[rows_a..rows_tot],
        h_out_b,
        rows_b,
    )?;
    Ok((res_a, res_b))
}

/// Ultra-fast Muse/Dense FITQ2 Block-LDLQ quantizer using a pre-factored `CachedLdlqPlanF32` + Metal GPU
/// `mm_f32_t` closed-form Hessian row-scale refit + zero-extra-FLOP two-sided `H_in x H_out` error!
/// Returns `(Fitq2QuantResult, two_sided_abs_cost, two_sided_rel_err, two_sided_snr_db)`.
#[cfg(target_os = "macos")]
#[allow(clippy::too_many_arguments)]
pub fn quantize_matrix_fitq2_with_cached_ldlq(
    enc: &mut MetalFitq2Encoder,
    mut ops: Option<&mut crate::nemochonk::metal_ops::NemoMetalOps>,
    w_orig: &[f32],
    rows: usize,
    cols: usize,
    code: Fitq2Code,
    cached: &CachedLdlqPlanF32,
    suh_signs: &[f32],
    suh_bits: &[u8],
    keep_override: Option<usize>,
    syav_prescale_override: Option<f32>,
    h_out_diag: Option<&[f64]>,
) -> Result<(Fitq2QuantResult, f64, f64, f64)> {
    let prepped = PreppedDenseMatrixF32::build(
        ops.as_deref_mut(),
        w_orig,
        rows,
        cols,
        cached,
        suh_signs,
        false,
    )?;
    quantize_matrix_fitq2_with_prepped_ldlq(
        enc,
        ops,
        &prepped,
        w_orig,
        code,
        cached,
        suh_signs,
        suh_bits,
        keep_override,
        syav_prescale_override,
        h_out_diag,
        true,
    )
}

/// Parallelized closed-form FITQ 2.0 FP32 Hessian-weighted per-row scale refit supporting both
/// full `[cols, cols]` and block-128 `[cols/128, 128, 128]` Hessians.
#[cfg(target_os = "macos")]
fn refit_row_scales_parallel(
    w_rot_orig: &[f32],
    q_rot: &[f32],
    s_row_init: &[f32],
    plan: &BlockLdlqPlan,
    rows: usize,
    cols: usize,
) -> (Vec<f32>, f64, f64, f64) {
    let mut s_final = vec![1.0f32; rows];
    let mut whw_rows = vec![0.0f64; rows];
    let mut e1_rows = vec![0.0f64; rows];
    let mut e2_rows = vec![0.0f64; rows];
    let sf_ptr = s_final.as_mut_ptr() as usize;
    let whw_ptr = whw_rows.as_mut_ptr() as usize;
    let e1_ptr = e1_rows.as_mut_ptr() as usize;
    let e2_ptr = e2_rows.as_mut_ptr() as usize;

    par_for(rows, |r| {
        let wr = &w_rot_orig[r * cols..(r + 1) * cols];
        let qr = &q_rot[r * cols..(r + 1) * cols];
        let mut num = 0.0f64;
        let mut den = 0.0f64;
        let mut r_whw = 0.0f64;
        let mut r_e1 = 0.0f64;
        if plan.is_blk128 {
            let nblk = cols / 128;
            let mut qh = [0.0f64; 128];
            let mut wh = [0.0f64; 128];
            for b in 0..nblk {
                qh.fill(0.0);
                wh.fill(0.0);
                let hb = &plan.h_damped[b * 16384..(b + 1) * 16384];
                let wb = &wr[b * 128..(b + 1) * 128];
                let qb = &qr[b * 128..(b + 1) * 128];
                for j in 0..128 {
                    let qj = qb[j] as f64;
                    let wj = wb[j] as f64;
                    let hrow = &hb[j * 128..(j + 1) * 128];
                    for k in 0..128 {
                        qh[k] += qj * hrow[k];
                        wh[k] += wj * hrow[k];
                    }
                }
                for k in 0..128 {
                    let wk = wb[k] as f64;
                    let qk = qb[k] as f64;
                    num += qh[k] * wk;
                    den += qh[k] * qk;
                    r_whw += wh[k] * wk;
                    r_e1 += (wh[k] - qh[k]) * (wk - qk);
                }
            }
        } else {
            let mut qh = vec![0.0f64; cols];
            let mut wh = vec![0.0f64; cols];
            for j in 0..cols {
                let qj = qr[j] as f64;
                let wj = wr[j] as f64;
                let hrow = &plan.h_damped[j * cols..(j + 1) * cols];
                for k in 0..cols {
                    qh[k] += qj * hrow[k];
                    wh[k] += wj * hrow[k];
                }
            }
            for k in 0..cols {
                let wk = wr[k] as f64;
                let qk = qr[k] as f64;
                num += qh[k] * wk;
                den += qh[k] * qk;
                r_whw += wh[k] * wk;
                r_e1 += (wh[k] - qh[k]) * (wk - qk);
            }
        }
        let alpha = if den > 1e-30 && num.is_finite() {
            (num / den) as f32
        } else {
            1.0f32
        };
        let a64 = alpha as f64;
        let r_e2 = (r_whw - 2.0 * a64 * num + a64 * a64 * den).max(0.0);
        unsafe {
            *(sf_ptr as *mut f32).add(r) = s_row_init[r] * alpha;
            *(whw_ptr as *mut f64).add(r) = r_whw;
            *(e1_ptr as *mut f64).add(r) = r_e1.max(0.0);
            *(e2_ptr as *mut f64).add(r) = r_e2;
        }
    });

    let whw: f64 = whw_rows.iter().sum();
    let e1: f64 = e1_rows.iter().sum();
    let e2: f64 = e2_rows.iter().sum();
    let rel1 = (e1 / whw.max(1e-30)).max(1e-16);
    let rel2 = (e2 / whw.max(1e-30)).max(1e-16);
    (
        s_final,
        10.0 * (1.0 / rel1).log10(),
        10.0 * (1.0 / rel2).log10(),
        rel2,
    )
}

/// Metal-accelerated closed-form FITQ 2.0 FP32 Hessian-weighted per-row scale refit.
/// Uses `NemoMetalOps::mm_f32_t` for Full `[cols, cols]` Hessians (~1,600x faster than scalar CPU)
/// and falls back to parallel CPU for Block128 or when `ops` is `None`.
#[cfg(target_os = "macos")]
fn refit_row_scales_fast(
    w_rot_orig: &[f32],
    q_rot: &[f32],
    s_row_init: &[f32],
    plan: &BlockLdlqPlan,
    rows: usize,
    cols: usize,
    ops: Option<&mut crate::nemochonk::metal_ops::NemoMetalOps>,
) -> Result<(Vec<f32>, f64, f64, f64)> {
    if !plan.is_blk128 {
        if let Some(mops) = ops {
            // H is symmetric: H^T == H, so W @ H == mm_f32_t(W, H_f32) on Metal GPU!
            let h_f32: Vec<f32> = plan.h_damped.iter().map(|&v| v as f32).collect();
            let wh_all = mops.mm_f32_t(w_rot_orig, &h_f32, rows, cols, cols)?;
            let qh_all = mops.mm_f32_t(q_rot, &h_f32, rows, cols, cols)?;
            let mut s_final = vec![1.0f32; rows];
            let mut whw = 0.0f64;
            let mut e1 = 0.0f64;
            let mut e2 = 0.0f64;
            for r in 0..rows {
                let wr = &w_rot_orig[r * cols..(r + 1) * cols];
                let qr = &q_rot[r * cols..(r + 1) * cols];
                let wh = &wh_all[r * cols..(r + 1) * cols];
                let qh = &qh_all[r * cols..(r + 1) * cols];
                let mut num = 0.0f64;
                let mut den = 0.0f64;
                let mut r_whw = 0.0f64;
                let mut r_e1 = 0.0f64;
                for k in 0..cols {
                    let wk = wr[k] as f64;
                    let qk = qr[k] as f64;
                    let whk = wh[k] as f64;
                    let qhk = qh[k] as f64;
                    num += qhk * wk;
                    den += qhk * qk;
                    r_whw += whk * wk;
                    r_e1 += (whk - qhk) * (wk - qk);
                }
                let alpha = if den > 1e-30 && num.is_finite() {
                    (num / den) as f32
                } else {
                    1.0f32
                };
                let a64 = alpha as f64;
                s_final[r] = s_row_init[r] * alpha;
                whw += r_whw;
                e1 += r_e1.max(0.0);
                e2 += (r_whw - 2.0 * a64 * num + a64 * a64 * den).max(0.0);
            }
            let rel1 = (e1 / whw.max(1e-30)).max(1e-16);
            let rel2 = (e2 / whw.max(1e-30)).max(1e-16);
            return Ok((
                s_final,
                10.0 * (1.0 / rel1).log10(),
                10.0 * (1.0 / rel2).log10(),
                rel2,
            ));
        }
    }
    Ok(refit_row_scales_parallel(
        w_rot_orig,
        q_rot,
        s_row_init,
        plan,
        rows,
        cols,
    ))
}

/// Pre-LDLQ `SyAv` scale-coupling multiplier (`gamma`):
/// `SyAv` (`T2`, `T2p5`, `T3`) clips hard at `[-2.55σ, +2.69σ]`, so scaling `s_row_init` by
/// `gamma = 1.08` on bottom tiers (`T2`, `T2p5`) keeps LDLQ unclipped and pulls post-LDLQ
/// refit `alpha[r]` toward `1.000`, preserving OBS cancellation in top eigenvectors of `H`.
pub fn syav_prescale_for_code(code: Fitq2Code, override_gamma: Option<f32>) -> f32 {
    if let Some(g) = override_gamma {
        if g.is_finite() && g > 0.0 {
            return g;
        }
    }
    match code {
        Fitq2Code::T2 | Fitq2Code::T2p5 => 1.08f32,
        Fitq2Code::T1p5 | Fitq2Code::T3 | Fitq2Code::T3p5 => 1.0f32,
    }
}

/// Batched multi-expert Metal FITQ2 Block-LDLQ quantizer:
/// Quantizes `batch.len()` matrices sharing the same `(cols, code)` in lockstep per 16-column LDLQ step,
/// packing all active experts' tiles into ONE Metal trellis dispatch per step to saturate all GPU cores!
#[cfg(target_os = "macos")]
#[allow(clippy::too_many_arguments)]
pub fn quantize_experts_batch_fitq2_metal(
    enc: &mut MetalFitq2Encoder,
    mut ops: Option<&mut crate::nemochonk::metal_ops::NemoMetalOps>,
    matrices: &[(&[f32], usize, HessianKind<'_>)], // (w_orig, rows, hessian)
    cols: usize,
    code: Fitq2Code,
    suh_signs: &[f32],
    suh_bits: &[u8],
    damp: f64,
    keep_override: Option<usize>,
) -> Result<Vec<Fitq2QuantResult>> {
    quantize_experts_batch_fitq2_metal_ex(
        enc,
        ops.take(),
        matrices,
        cols,
        code,
        suh_signs,
        suh_bits,
        damp,
        keep_override,
        None,
    )
}

/// Rate-invariant precomputed Hadamard rotation, RMS scales, and Block-LDLQ Cholesky plan
/// for a single MoE expert matrix, hoisted ONCE outside `for &code in &codes`!
pub struct PreppedExpert {
    pub rows: usize,
    pub cols: usize,
    pub tr: usize,
    pub w_rot_orig: Vec<f32>,
    pub rms: Vec<f32>,
    pub plan: BlockLdlqPlan,
}

/// Prepare `matrices` (Hadamard rotation + Cholesky LDLQ plan + per-row RMS) in parallel ONCE
/// so multi-rate cuts (`t2`, `t2p5`, `t3`, `t3p5`) never repeat Cholesky or FWHT prep!
pub fn prep_experts_batch_fitq2(
    matrices: &[(&[f32], usize, HessianKind<'_>)],
    cols: usize,
    suh_signs: &[f32],
    damp: f64,
) -> Result<Vec<PreppedExpert>> {
    if matrices.is_empty() {
        return Ok(Vec::new());
    }
    if !cols.is_multiple_of(128) {
        bail!("FITQ2 requires cols % 128 == 0, got {cols}");
    }
    let n_mat = matrices.len();
    let mut out_opt: Vec<Option<Result<PreppedExpert>>> = (0..n_mat).map(|_| None).collect();
    let out_ptr = out_opt.as_mut_ptr() as usize;
    par_for(n_mat, |idx| {
        let (w_orig, rows, ref hkind) = matrices[idx];
        let res = (|| -> Result<PreppedExpert> {
            if !rows.is_multiple_of(16) {
                bail!("FITQ2 requires rows % 16 == 0, got {rows}");
            }
            let w_rot_orig = had128_fwd_rows(w_orig, rows, cols, suh_signs);
            let plan = match hkind {
                HessianKind::Identity => {
                    let nblk = cols / 128;
                    let mut id = vec![0.0f64; nblk * 16384];
                    for b in 0..nblk {
                        for i in 0..128 {
                            id[b * 16384 + i * 128 + i] = 1.0;
                        }
                    }
                    build_block_ldlq_plan_blk128(&id, cols, damp)?
                }
                HessianKind::Full(h) => {
                    let h_rot = had128_fwd_hessian(h, cols, suh_signs);
                    build_block_ldlq_plan(&h_rot, cols, damp)?
                }
                HessianKind::Block128(hb) => {
                    let h_rot = had128_fwd_hessian_blk128(hb, cols, suh_signs);
                    build_block_ldlq_plan_blk128(&h_rot, cols, damp)?
                }
            };
            let mut rms = vec![1.0f32; rows];
            for r in 0..rows {
                let row = &w_rot_orig[r * cols..(r + 1) * cols];
                let ss: f64 = row.iter().map(|&v| (v as f64) * (v as f64)).sum();
                let v = (ss / (cols as f64)).sqrt() as f32;
                rms[r] = if v > 1e-12 && v.is_finite() { v } else { 1.0 };
            }
            Ok(PreppedExpert {
                rows,
                cols,
                tr: rows / 16,
                w_rot_orig,
                rms,
                plan,
            })
        })();
        unsafe {
            *(out_ptr as *mut Option<Result<PreppedExpert>>).add(idx) = Some(res);
        }
    });
    let mut out = Vec::with_capacity(n_mat);
    for opt in out_opt {
        out.push(opt.unwrap()?);
    }
    Ok(out)
}

/// Quantize a batch of pre-hoisted `PreppedExpert`s for one `Fitq2Code`, optionally returning
/// exact unrotated FP32 dequantized weights in RAM (`return_dequant = true`) so downstream
/// `w1 -> w2` ridge compensation avoids re-reading & CPU-dequanting `.fm2e` from disk!
#[cfg(target_os = "macos")]
#[allow(clippy::too_many_arguments)]
pub fn quantize_prepped_experts_fitq2_metal(
    enc: &mut MetalFitq2Encoder,
    ops: Option<&mut crate::nemochonk::metal_ops::NemoMetalOps>,
    prepped: &[&PreppedExpert],
    cols: usize,
    code: Fitq2Code,
    suh_signs: &[f32],
    suh_bits: &[u8],
    keep_override: Option<usize>,
    syav_prescale_override: Option<f32>,
    return_dequant: bool,
) -> Result<Vec<(Fitq2QuantResult, Option<Vec<f32>>)>> {
    let allow_gpu = std::env::var("FITQ2_DISABLE_GPU_RESIDENT").is_err();
    quantize_prepped_experts_fitq2_metal_impl(
        enc,
        ops,
        prepped,
        cols,
        code,
        suh_signs,
        suh_bits,
        keep_override,
        syav_prescale_override,
        return_dequant,
        allow_gpu,
    )
}

#[cfg(target_os = "macos")]
#[allow(clippy::too_many_arguments)]
fn quantize_prepped_experts_fitq2_metal_impl(
    enc: &mut MetalFitq2Encoder,
    mut ops: Option<&mut crate::nemochonk::metal_ops::NemoMetalOps>,
    prepped: &[&PreppedExpert],
    cols: usize,
    code: Fitq2Code,
    suh_signs: &[f32],
    suh_bits: &[u8],
    keep_override: Option<usize>,
    syav_prescale_override: Option<f32>,
    return_dequant: bool,
    allow_gpu_resident: bool,
) -> Result<Vec<(Fitq2QuantResult, Option<Vec<f32>>)>> {
    if prepped.is_empty() {
        return Ok(Vec::new());
    }
    if !cols.is_multiple_of(128) {
        bail!("FITQ2 requires cols % 128 == 0, got {cols}");
    }
    let tc = cols / 16;
    let tw = code.tile_words() as usize;
    let gamma = syav_prescale_for_code(code, syav_prescale_override);

    struct RunState {
        rows: usize,
        tr: usize,
        w_cur: Vec<f32>,
        q_rot: Vec<f32>,
        s_row_init: Vec<f32>,
        tile_words: Vec<u32>,
    }

    let prof = std::env::var("FITQ2_PROFILE").is_ok();
    let t_prep0 = std::time::Instant::now();
    let mut states: Vec<RunState> = prepped
        .iter()
        .map(|p| {
            assert_eq!(p.cols, cols);
            RunState {
                rows: p.rows,
                tr: p.tr,
                w_cur: p.w_rot_orig.clone(),
                q_rot: vec![0.0f32; p.rows * cols],
                s_row_init: p.rms.iter().map(|&r| r * gamma).collect(),
                tile_words: vec![0u32; p.tr * tc * tw],
            }
        })
        .collect();
    let dt_prep = t_prep0.elapsed().as_secs_f64();
    let mut dt_pack = 0.0f64;
    let mut dt_enc = 0.0f64;
    let mut dt_obs = 0.0f64;

    let mut tile_offs = Vec::with_capacity(states.len());
    let mut total_tr = 0usize;
    for st in &states {
        tile_offs.push(total_tr);
        total_tr += st.tr;
    }

    let all_blk128 = prepped.iter().all(|p| p.plan.is_blk128);
    let all_full = prepped.iter().all(|p| !p.plan.is_blk128);
    let use_gpu_resident = allow_gpu_resident && (all_blk128 || all_full);
    if use_gpu_resident {
        let t_en = std::time::Instant::now();
        let (tw_flat, q_flat) = enc.encode_expert_batch_gpu_resident(
            code,
            prepped,
            cols,
            gamma,
            keep_override,
        )?;
        dt_enc += t_en.elapsed().as_secs_f64();
        let mut row_off = 0usize;
        let mut tw_off = 0usize;
        for st in states.iter_mut() {
            let tw_len = st.tr * tc * tw;
            st.tile_words.copy_from_slice(&tw_flat[tw_off..tw_off + tw_len]);
            st.q_rot.copy_from_slice(&q_flat[row_off * cols..(row_off + st.rows) * cols]);
            tw_off += tw_len;
            row_off += st.rows;
        }
    } else if all_blk128 && cols > 128 {
        let n_blk128 = cols / 128;
        let total_tiles = total_tr * n_blk128;
        let mut x_blk = vec![0.0f32; total_tiles * 256];
        for sub_c in 0..8usize {
            let t_pk = std::time::Instant::now();
            let x_ptr = x_blk.as_mut_ptr() as usize;
            par_for(states.len(), |si| {
                let st = &states[si];
                let base_tile = tile_offs[si] * n_blk128;
                for blk_idx in 0..n_blk128 {
                    let c0 = blk_idx * 128 + sub_c * 16;
                    let blk_tile_off = base_tile + blk_idx * st.tr;
                    for r_tile in 0..st.tr {
                        let r0 = r_tile * 16;
                        let dst = unsafe {
                            std::slice::from_raw_parts_mut(
                                (x_ptr as *mut f32).add((blk_tile_off + r_tile) * 256),
                                256,
                            )
                        };
                        for lr in 0..16 {
                            let row = r0 + lr;
                            let inv_s = 1.0 / st.s_row_init[row];
                            let src = &st.w_cur[row * cols + c0..row * cols + c0 + 16];
                            for lc in 0..16 {
                                dst[lr * 16 + lc] = src[lc] * inv_s;
                            }
                        }
                    }
                }
            });
            dt_pack += t_pk.elapsed().as_secs_f64();

            let t_en = std::time::Instant::now();
            let (words_blk, dec_blk) =
                enc.encode_tiles_tailbite(code, &x_blk, total_tiles, keep_override)?;
            dt_enc += t_en.elapsed().as_secs_f64();

            let t_ob = std::time::Instant::now();
            let st_ptr = states.as_mut_ptr() as usize;
            par_for(states.len(), |si| {
                let st = unsafe { &mut *(st_ptr as *mut RunState).add(si) };
                let plan = &prepped[si].plan;
                let base_tile = tile_offs[si] * n_blk128;
                let mut err_blk = vec![0.0f32; st.rows * 16];
                for blk_idx in 0..n_blk128 {
                    let c_tile = blk_idx * 8 + sub_c;
                    let c0 = c_tile * 16;
                    let blk_tile_off = base_tile + blk_idx * st.tr;
                    for r_tile in 0..st.tr {
                        let r0 = r_tile * 16;
                        let gt = blk_tile_off + r_tile;
                        let dst_w = &mut st.tile_words[(r_tile * tc + c_tile) * tw..(r_tile * tc + c_tile + 1) * tw];
                        dst_w.copy_from_slice(&words_blk[gt * tw..(gt + 1) * tw]);
                        let dec = &dec_blk[gt * 256..(gt + 1) * 256];
                        for lr in 0..16 {
                            let row = r0 + lr;
                            let s = st.s_row_init[row];
                            for lc in 0..16 {
                                let qv = dec[lr * 16 + lc] * s;
                                st.q_rot[row * cols + c0 + lc] = qv;
                                err_blk[row * 16 + lc] = st.w_cur[row * cols + c0 + lc] - qv;
                            }
                        }
                    }
                    let m_mat = &plan.update_mats[c_tile];
                    if !m_mat.is_empty() {
                        let c1 = c0 + 16;
                        let rest = (blk_idx + 1) * 128 - c1;
                        for r in 0..st.rows {
                            let er = &err_blk[r * 16..(r + 1) * 16];
                            let wr = &mut st.w_cur[r * cols + c1..r * cols + c1 + rest];
                            for k in 0..16 {
                                let ek = er[k];
                                let mk = &m_mat[k * rest..(k + 1) * rest];
                                for j in 0..rest {
                                    wr[j] -= ek * mk[j];
                                }
                            }
                        }
                    }
                }
            });
            dt_obs += t_ob.elapsed().as_secs_f64();
        }
    } else {
        let mut x_blk = vec![0.0f32; total_tr * 256];
        for c_tile in 0..tc {
            let t_pk = std::time::Instant::now();
            let c0 = c_tile * 16;
            let x_ptr = x_blk.as_mut_ptr() as usize;
            par_for(states.len(), |si| {
                let st = &states[si];
                let tile_off = tile_offs[si];
                for r_tile in 0..st.tr {
                    let r0 = r_tile * 16;
                    let dst = unsafe {
                        std::slice::from_raw_parts_mut(
                            (x_ptr as *mut f32).add((tile_off + r_tile) * 256),
                            256,
                        )
                    };
                    for lr in 0..16 {
                        let row = r0 + lr;
                        let inv_s = 1.0 / st.s_row_init[row];
                        let src = &st.w_cur[row * cols + c0..row * cols + c0 + 16];
                        for lc in 0..16 {
                            dst[lr * 16 + lc] = src[lc] * inv_s;
                        }
                    }
                }
            });
            dt_pack += t_pk.elapsed().as_secs_f64();

            let t_en = std::time::Instant::now();
            let (words_blk, dec_blk) =
                enc.encode_tiles_tailbite(code, &x_blk, total_tr, keep_override)?;
            dt_enc += t_en.elapsed().as_secs_f64();

            let t_ob = std::time::Instant::now();
            let st_ptr = states.as_mut_ptr() as usize;
            par_for(states.len(), |si| {
                let st = unsafe { &mut *(st_ptr as *mut RunState).add(si) };
                let plan = &prepped[si].plan;
                let t_off = tile_offs[si];
                let mut err_blk = vec![0.0f32; st.rows * 16];
                for r_tile in 0..st.tr {
                    let r0 = r_tile * 16;
                    let gt = t_off + r_tile;
                    let dst_w = &mut st.tile_words[(r_tile * tc + c_tile) * tw..(r_tile * tc + c_tile + 1) * tw];
                    dst_w.copy_from_slice(&words_blk[gt * tw..(gt + 1) * tw]);
                    let dec = &dec_blk[gt * 256..(gt + 1) * 256];
                    for lr in 0..16 {
                        let row = r0 + lr;
                        let s = st.s_row_init[row];
                        for lc in 0..16 {
                            let qv = dec[lr * 16 + lc] * s;
                            st.q_rot[row * cols + c0 + lc] = qv;
                            err_blk[row * 16 + lc] = st.w_cur[row * cols + c0 + lc] - qv;
                        }
                    }
                }
                let m_mat = &plan.update_mats[c_tile];
                if !m_mat.is_empty() {
                    let c1 = c0 + 16;
                    let rest = if plan.is_blk128 {
                        let blk_end = ((c_tile / 8) + 1) * 128;
                        blk_end - c1
                    } else {
                        cols - c1
                    };
                    for r in 0..st.rows {
                        let er = &err_blk[r * 16..(r + 1) * 16];
                        let wr = &mut st.w_cur[r * cols + c1..r * cols + c1 + rest];
                        for k in 0..16 {
                            let ek = er[k];
                            let mk = &m_mat[k * rest..(k + 1) * rest];
                            for j in 0..rest {
                                wr[j] -= ek * mk[j];
                            }
                        }
                    }
                }
            });
            dt_obs += t_ob.elapsed().as_secs_f64();
        }
    }

    let t_ref0 = std::time::Instant::now();
    let mut results = Vec::with_capacity(states.len());
    for (si, mut st) in states.into_iter().enumerate() {
        let p = prepped[si];
        let (s_final, snr1, snr2, rel2) = refit_row_scales_fast(
            &p.w_rot_orig,
            &st.q_rot,
            &st.s_row_init,
            &p.plan,
            st.rows,
            cols,
            ops.as_deref_mut(),
        )?;
        let blob = pack_fitq2_matrix(
            code,
            st.rows,
            cols,
            &st.tile_words,
            &s_final,
            Some(suh_bits),
        )?;
        let dq_opt = if return_dequant {
            for r in 0..st.rows {
                let ratio = s_final[r] / st.s_row_init[r];
                if (ratio - 1.0).abs() > 1e-7 {
                    let row = &mut st.q_rot[r * cols..(r + 1) * cols];
                    for v in row.iter_mut() {
                        *v *= ratio;
                    }
                }
            }
            Some(had128_inv_rows(&st.q_rot, st.rows, cols, suh_signs))
        } else {
            None
        };
        results.push((
            Fitq2QuantResult {
                blob,
                snr_fitq1_db: snr1,
                snr_fitq2_db: snr2,
                rel_err_fitq2: rel2,
            },
            dq_opt,
        ));
    }
    if prof {
        let dt_refit = t_ref0.elapsed().as_secs_f64();
        eprintln!(
            "    [prof-batch {}] n_mat={} cols={cols} tc={tc} total_tr={total_tr} | prep={:.2}s pack={:.2}s gpu_enc={:.2}s cpu_obs={:.2}s refit={:.2}s",
            code.as_str(), prepped.len(), dt_prep, dt_pack, dt_enc, dt_obs, dt_refit
        );
    }
    Ok(results)
}

#[cfg(target_os = "macos")]
#[allow(clippy::too_many_arguments)]
pub fn quantize_experts_batch_fitq2_metal_ex(
    enc: &mut MetalFitq2Encoder,
    ops: Option<&mut crate::nemochonk::metal_ops::NemoMetalOps>,
    matrices: &[(&[f32], usize, HessianKind<'_>)], // (w_orig, rows, hessian)
    cols: usize,
    code: Fitq2Code,
    suh_signs: &[f32],
    suh_bits: &[u8],
    damp: f64,
    keep_override: Option<usize>,
    syav_prescale_override: Option<f32>,
) -> Result<Vec<Fitq2QuantResult>> {
    let prepped = prep_experts_batch_fitq2(matrices, cols, suh_signs, damp)?;
    let refs: Vec<&PreppedExpert> = prepped.iter().collect();
    let res = quantize_prepped_experts_fitq2_metal(
        enc,
        ops,
        &refs,
        cols,
        code,
        suh_signs,
        suh_bits,
        keep_override,
        syav_prescale_override,
        false,
    )?;
    Ok(res.into_iter().map(|(r, _)| r).collect())
}

/// Quantize a single `[rows, cols]` FP32 weight matrix (`rows % 16 == 0`, `cols % 128 == 0`)
/// using 1-sided `had128` + Reverse-Cholesky Block-LDLQ + native Metal FITQ2 + closed-form FP32
/// Hessian-weighted row-scale refit, returning the canonical `"FTQ2"` GGUF payload + SNR metrics.
#[cfg(target_os = "macos")]
pub fn quantize_matrix_fitq2_block_ldlq(
    enc: &mut MetalFitq2Encoder,
    w_orig: &[f32],
    rows: usize,
    cols: usize,
    code: Fitq2Code,
    h_in_opt: Option<&[f64]>,
    suh_signs: &[f32],
    suh_bits: &[u8],
    damp: f64,
    keep_override: Option<usize>,
) -> Result<Fitq2QuantResult> {
    if !rows.is_multiple_of(16) || !cols.is_multiple_of(128) {
        bail!("FITQ2 requires rows % 16 == 0 and cols % 128 == 0, got [{rows}, {cols}]");
    }
    let w_rot_orig = had128_fwd_rows(w_orig, rows, cols, suh_signs);
    let h_rot = match h_in_opt {
        Some(h) => had128_fwd_hessian(h, cols, suh_signs),
        None => {
            let mut id = vec![0.0f64; cols * cols];
            for i in 0..cols {
                id[i * cols + i] = 1.0;
            }
            id
        }
    };
    let plan = build_block_ldlq_plan(&h_rot, cols, damp)?;

    // Initial per-row RMS scale with SyAv pre-LDLQ scale coupling (gamma=1.08 on T2/T2p5).
    let gamma = syav_prescale_for_code(code, None);
    let mut s_row_init = vec![1.0f32; rows];
    for r in 0..rows {
        let row = &w_rot_orig[r * cols..(r + 1) * cols];
        let mut ss = 0.0f64;
        for &v in row {
            ss += (v as f64) * (v as f64);
        }
        let rms = (ss / (cols as f64)).sqrt() as f32;
        s_row_init[r] = if rms > 1e-12 && rms.is_finite() {
            rms * gamma
        } else {
            1.0
        };
    }

    let tr = rows / 16;
    let tc = cols / 16;
    let tw = code.tile_words() as usize;
    let mut tile_words_all = vec![0u32; tr * tc * tw];
    let mut w_cur = w_rot_orig.clone();
    let mut q_rot = vec![0.0f32; rows * cols];

    let mut x_blk = vec![0.0f32; tr * 256];
    let mut err_blk = vec![0.0f32; rows * 16];

    for c_tile in 0..tc {
        let c0 = c_tile * 16;
        // Pack normalized 16x16 tiles for column block c_tile across all tr row-tiles.
        for r_tile in 0..tr {
            let r0 = r_tile * 16;
            let dst = &mut x_blk[r_tile * 256..(r_tile + 1) * 256];
            for lr in 0..16 {
                let row = r0 + lr;
                let inv_s = 1.0 / s_row_init[row];
                let src = &w_cur[row * cols + c0..row * cols + c0 + 16];
                for lc in 0..16 {
                    dst[lr * 16 + lc] = src[lc] * inv_s;
                }
            }
        }
        let (words_blk, dec_blk) =
            enc.encode_tiles_tailbite(code, &x_blk, tr, keep_override)?;

        // Scatter packed tile words & compute Q_b and E_b = W_cur[:, c0..c0+16] - Q_b.
        for r_tile in 0..tr {
            let r0 = r_tile * 16;
            let dst_w = &mut tile_words_all[(r_tile * tc + c_tile) * tw..(r_tile * tc + c_tile + 1) * tw];
            dst_w.copy_from_slice(&words_blk[r_tile * tw..(r_tile + 1) * tw]);
            let dec = &dec_blk[r_tile * 256..(r_tile + 1) * 256];
            for lr in 0..16 {
                let row = r0 + lr;
                let s = s_row_init[row];
                for lc in 0..16 {
                    let qv = dec[lr * 16 + lc] * s;
                    q_rot[row * cols + c0 + lc] = qv;
                    err_blk[row * 16 + lc] = w_cur[row * cols + c0 + lc] - qv;
                }
            }
        }

        // Block-LDLQ OBS update: W_cur[:, rest] -= E_b @ M_b.
        let m_mat = &plan.update_mats[c_tile];
        if !m_mat.is_empty() {
            let c1 = c0 + 16;
            let rest = cols - c1;
            let w_ptr = w_cur.as_mut_ptr() as usize;
            par_for(rows, |r| {
                let er = &err_blk[r * 16..(r + 1) * 16];
                let wr = unsafe {
                    std::slice::from_raw_parts_mut((w_ptr as *mut f32).add(r * cols + c1), rest)
                };
                for k in 0..16 {
                    let ek = er[k];
                    let mk = &m_mat[k * rest..(k + 1) * rest];
                    for j in 0..rest {
                        wr[j] -= ek * mk[j];
                    }
                }
            });
        }
    }

    let (s_row_final, snr1, snr2, rel2) = refit_row_scales_parallel(
        &w_rot_orig,
        &q_rot,
        &s_row_init,
        &plan,
        rows,
        cols,
    );

    let blob = pack_fitq2_matrix(
        code,
        rows,
        cols,
        &tile_words_all,
        &s_row_final,
        Some(suh_bits),
    )?;

    Ok(Fitq2QuantResult {
        blob,
        snr_fitq1_db: snr1,
        snr_fitq2_db: snr2,
        rel_err_fitq2: rel2,
    })
}

#[cfg(all(test, target_os = "macos"))]
mod tests {
    use super::*;
    use crate::glimmer::fitq2::dequantize_matrix_fitq2;

    #[test]
    fn metal_fitq2_t2p5_t3_t3p5_encode_and_dequant_hit_expected_snr() {
        let mut enc = MetalFitq2Encoder::new().expect("MetalFitq2Encoder::new");
        let (rows, cols) = (128usize, 256usize);
        let mut rng = ChaCha8Rng::seed_from_u64(20261223);
        // Box-Muller synthetic Gaussian matrix (realistic weight distribution)
        let mut w = vec![0.0f32; rows * cols];
        for chunk in w.chunks_exact_mut(2) {
            let u1 = ((rng.next_u32() as f64 + 1.0) / (u32::MAX as f64 + 2.0)).clamp(1e-12, 1.0);
            let u2 = (rng.next_u32() as f64) / (u32::MAX as f64 + 1.0);
            let r = (-2.0 * u1.ln()).sqrt();
            let th = std::f64::consts::TAU * u2;
            chunk[0] = (r * th.cos() * 0.03) as f32;
            chunk[1] = (r * th.sin() * 0.03) as f32;
        }
        let (suh_signs, suh_bits) = make_suh_signs(cols, 42);
        let mut prev_snr = 0.0f64;
        for (code, min_db) in [
            (Fitq2Code::T1p5, 8.0),
            (Fitq2Code::T2, 9.5),
            (Fitq2Code::T2p5, 13.0),
            (Fitq2Code::T3, 16.0),
            (Fitq2Code::T3p5, 19.0),
        ] {
            let res = quantize_matrix_fitq2_block_ldlq(
                &mut enc,
                &w,
                rows,
                cols,
                code,
                None,
                &suh_signs,
                &suh_bits,
                0.01,
                None,
            )
            .unwrap();
            let (dr, dc, w_dq) = dequantize_matrix_fitq2(&res.blob).unwrap();
            assert_eq!((dr, dc), (rows, cols));
            let mut num = 0.0f64;
            let mut den = 0.0f64;
            for (&a, &b) in w.iter().zip(w_dq.iter()) {
                let d = (a - b) as f64;
                num += d * d;
                den += (a as f64) * (a as f64);
            }
            let dq_db = 10.0 * (den / num.max(1e-30)).log10();
            eprintln!(
                "Metal FITQ2 {:?}: fitq1={:.2} dB fitq2={:.2} dB dequant_check={:.2} dB",
                code, res.snr_fitq1_db, res.snr_fitq2_db, dq_db
            );
            assert!(
                dq_db >= min_db,
                "code {:?} dequant SNR {:.2} dB < expected {:.2} dB",
                code,
                dq_db,
                min_db
            );
            assert!(
                (dq_db - res.snr_fitq2_db).abs() < 0.2,
                "dequant SNR {:.2} != reported fitq2 SNR {:.2}",
                dq_db,
                res.snr_fitq2_db
            );
            assert!(dq_db > prev_snr, "higher bpw code must improve SNR");
            prev_snr = dq_db;
        }
    }

    #[test]
    fn block_ldlq_plan_nonzero_and_beats_rtn_on_anisotropic_hessian() {
        let mut enc = MetalFitq2Encoder::new().expect("MetalFitq2Encoder::new");
        let (rows, cols) = (64usize, 128usize);
        let mut rng = ChaCha8Rng::seed_from_u64(0x1D10_2026);
        let mut randn = || {
            let u1 = ((rng.next_u32() as f64 + 1.0) / (u32::MAX as f64 + 2.0)).clamp(1e-12, 1.0);
            let u2 = (rng.next_u32() as f64) / (u32::MAX as f64 + 1.0);
            ((-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()) as f32
        };
        // Rank-8 + small ridge correlated Hessian (mirrors latent 768-dim MoE input).
        let rank = 8usize;
        let mut f_mat = vec![0.0f64; rank * cols];
        for v in f_mat.iter_mut() {
            *v = randn() as f64;
        }
        let mut h = vec![0.0f64; cols * cols];
        for r in 0..cols {
            h[r * cols + r] = 0.02;
            for c in 0..cols {
                let mut s = 0.0;
                for k in 0..rank {
                    s += f_mat[k * cols + r] * f_mat[k * cols + c];
                }
                h[r * cols + c] += s;
            }
        }
        let plan = build_block_ldlq_plan(&h, cols, 0.01).unwrap();
        let max_m0 = plan.update_mats[0]
            .iter()
            .fold(0.0f32, |a, &b| a.max(b.abs()));
        assert!(
            max_m0 > 0.05,
            "Block-LDLQ update matrix must be non-zero on correlated H, got max={max_m0}"
        );

        let mut w = vec![0.0f32; rows * cols];
        for v in w.iter_mut() {
            *v = randn() * 0.03;
        }
        let (suh_signs, suh_bits) = make_suh_signs(cols, 777);
        let res_ldlq = quantize_matrix_fitq2_block_ldlq(
            &mut enc,
            &w,
            rows,
            cols,
            Fitq2Code::T3,
            Some(&h),
            &suh_signs,
            &suh_bits,
            0.01,
            None,
        )
        .unwrap();
        let res_id = quantize_matrix_fitq2_block_ldlq(
            &mut enc,
            &w,
            rows,
            cols,
            Fitq2Code::T3,
            None,
            &suh_signs,
            &suh_bits,
            0.01,
            None,
        )
        .unwrap();
        // Evaluate BOTH dequantized matrices under the SAME correlated Hessian H!
        let (_, _, w_ldlq) = dequantize_matrix_fitq2(&res_ldlq.blob).unwrap();
        let (_, _, w_id) = dequantize_matrix_fitq2(&res_id.blob).unwrap();
        let h_snr = |wq: &[f32]| -> f64 {
            let mut whw = 0.0f64;
            let mut ehe = 0.0f64;
            for r in 0..rows {
                let wr = &w[r * cols..(r + 1) * cols];
                let qr = &wq[r * cols..(r + 1) * cols];
                for i in 0..cols {
                    let wi = wr[i] as f64;
                    let ei = wi - qr[i] as f64;
                    for j in 0..cols {
                        let hij = h[i * cols + j];
                        whw += wi * hij * (wr[j] as f64);
                        ehe += ei * hij * (wr[j] as f64 - qr[j] as f64);
                    }
                }
            }
            10.0 * (whw / ehe.max(1e-30)).log10()
        };
        let snr_ldlq = h_snr(&w_ldlq);
        let snr_id = h_snr(&w_id);
        eprintln!(
            "Anisotropic H SNR: Block-LDLQ={:.2} dB vs Identity/RTN={:.2} dB (gain=+{:.2} dB)",
            snr_ldlq,
            snr_id,
            snr_ldlq - snr_id
        );
        assert!(
            snr_ldlq > snr_id + 4.0,
            "Block-LDLQ ({snr_ldlq:.2} dB) must beat RTN ({snr_id:.2} dB) by >4 dB on rank-8 H"
        );
    }

    #[test]
    fn block128_batched_parity_and_keep_sweep() {
        let mut enc = MetalFitq2Encoder::new().expect("MetalFitq2Encoder::new");
        let (rows, cols) = (128usize, 512usize); // 4 independent 128-col blocks
        let mut rng = ChaCha8Rng::seed_from_u64(0xB10C_1280);
        let mut randn = || {
            let u1 = ((rng.next_u32() as f64 + 1.0) / (u32::MAX as f64 + 2.0)).clamp(1e-12, 1.0);
            let u2 = (rng.next_u32() as f64) / (u32::MAX as f64 + 1.0);
            ((-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()) as f32
        };
        let mut w = vec![0.0f32; rows * cols];
        for v in w.iter_mut() {
            *v = randn() * 0.03;
        }
        // Build block-128 anisotropic Hessian (4 blocks x 128x128)
        let nblk = cols / 128;
        let mut h_blk = vec![0.0f64; nblk * 16384];
        for b in 0..nblk {
            let mut f_mat = vec![0.0f64; 8 * 128];
            for v in f_mat.iter_mut() {
                *v = randn() as f64;
            }
            for r in 0..128 {
                h_blk[b * 16384 + r * 128 + r] = 0.05;
                for c in 0..128 {
                    let mut s = 0.0;
                    for k in 0..8 {
                        s += f_mat[k * 128 + r] * f_mat[k * 128 + c];
                    }
                    h_blk[b * 16384 + r * 128 + c] += s;
                }
            }
        }
        let (suh_s, suh_b) = make_suh_signs(cols, 0xFACE_0001);
        let mats = vec![(w.as_slice(), rows, HessianKind::Block128(&h_blk))];
        for code in [Fitq2Code::T2, Fitq2Code::T2p5] {
            for keep in [128usize, 64, 48, 32] {
                let t0 = std::time::Instant::now();
                let res = quantize_experts_batch_fitq2_metal_ex(
                    &mut enc,
                    None,
                    &mats,
                    cols,
                    code,
                    &suh_s,
                    &suh_b,
                    0.01,
                    Some(keep),
                    None,
                )
                .unwrap();
                let dt = t0.elapsed().as_secs_f64();
                let (dr, dc, _w_dq) = dequantize_matrix_fitq2(&res[0].blob).unwrap();
                assert_eq!((dr, dc), (rows, cols));
                assert!(res[0].snr_fitq2_db.is_finite() && res[0].snr_fitq2_db > 10.0);
                eprintln!(
                    "  [sweep] {:?} keep={:3} -> snr={:.3} dB wall={:.3}s",
                    code, keep, res[0].snr_fitq2_db, dt
                );
            }
        }
    }

    fn make_synthetic_tiles(n_tiles: usize, seed: u64) -> Vec<f32> {
        let mut rng = ChaCha8Rng::seed_from_u64(seed);
        let mut x = vec![0.0f32; n_tiles * 256];
        for ch in x.chunks_exact_mut(2) {
            let u1 = ((rng.next_u32() as f64 + 1.0) / (u32::MAX as f64 + 2.0)).clamp(1e-12, 1.0);
            let u2 = (rng.next_u32() as f64) / (u32::MAX as f64 + 1.0);
            let r = (-2.0 * u1.ln()).sqrt();
            let th = std::f64::consts::TAU * u2;
            ch[0] = (r * th.cos()) as f32;
            ch[1] = (r * th.sin()) as f32;
        }
        x
    }

    #[test]
    fn t1_1_pmsplit_k128_and_k256_match_k512_bit_exact() {
        let mut enc = MetalFitq2Encoder::new().expect("MetalFitq2Encoder::new");
        let n_tiles = 256usize;
        let x = make_synthetic_tiles(n_tiles, 0x7110_2026);
        let zeros = vec![0i32; n_tiles];
        let mask_g = (1u32 << 18) - 1;

        for (keep, fast_k) in [
            (128usize, "pmsplit_fast_q2_k6_128"),
            (256usize, "pmsplit_fast_q2_k6_256"),
        ] {
            // Pass 1 (open-end, skip_fine=false): bit-for-bit identical states!
            let ref_p1 = enc
                .run_split_t3p5_pass(&x, n_tiles, 64, &zeros, None, keep, false, Some("pmsplit_fast_q2_k6_512"))
                .unwrap();
            let fast_p1 = enc
                .run_split_t3p5_pass(&x, n_tiles, 64, &zeros, None, keep, false, Some(fast_k))
                .unwrap();
            assert_eq!(
                ref_p1, fast_p1,
                "{fast_k} Pass 1 (keep={keep}) diverged from pmsplit_fast_q2_k6_512"
            );

            // Pass 2 (closed-end circular tail-biting): bit-for-bit identical states!
            let ov: Vec<i32> = (0..n_tiles)
                .map(|b| (((ref_p1[b * 64 + 32] as u64 as u32) >> 6) & mask_g) as i32)
                .collect();
            let ref_p2 = enc
                .run_split_t3p5_pass(&x, n_tiles, 64, &ov, Some(&ov), keep, false, Some("pmsplit_fast_q2_k6_512"))
                .unwrap();
            let fast_p2 = enc
                .run_split_t3p5_pass(&x, n_tiles, 64, &ov, Some(&ov), keep, false, Some(fast_k))
                .unwrap();
            assert_eq!(
                ref_p2, fast_p2,
                "{fast_k} Pass 2 (keep={keep}) diverged from pmsplit_fast_q2_k6_512"
            );
        }
    }

    #[test]
    fn t1_2_pm32_k256_matches_k512_bit_exact() {
        let mut enc = MetalFitq2Encoder::new().expect("MetalFitq2Encoder::new");
        let n_tiles = 256usize;
        let x = make_synthetic_tiles(n_tiles, 0x7120_2026);
        let zeros = vec![0i32; n_tiles];

        for code in [Fitq2Code::T3, Fitq2Code::T2p5, Fitq2Code::T2] {
            let keep = 256usize;
            let k_s = code.k_s() as u32;
            let mask_g = (1u32 << (32 - k_s)) - 1;
            let ref_p1 = enc
                .run_fast32_pass_ex(code, &x, n_tiles, 64, Some(&zeros), None, keep, Some("pm32_m6_k512"))
                .unwrap();
            let fast_p1 = enc
                .run_fast32_pass_ex(code, &x, n_tiles, 64, Some(&zeros), None, keep, Some("pm32_m6_k256"))
                .unwrap();
            assert_eq!(
                ref_p1, fast_p1,
                "pm32_m6_k256 Pass 1 ({:?}, keep=256) diverged from pm32_m6_k512",
                code
            );

            let ov: Vec<i32> = (0..n_tiles)
                .map(|b| (((ref_p1[b * 64 + 32] as u64 as u32) >> k_s) & mask_g) as i32)
                .collect();
            let ref_p2 = enc
                .run_fast32_pass_ex(code, &x, n_tiles, 64, Some(&ov), Some(&ov), keep, Some("pm32_m6_k512"))
                .unwrap();
            let fast_p2 = enc
                .run_fast32_pass_ex(code, &x, n_tiles, 64, Some(&ov), Some(&ov), keep, Some("pm32_m6_k256"))
                .unwrap();
            assert_eq!(
                ref_p2, fast_p2,
                "pm32_m6_k256 Pass 2 ({:?}, keep=256) diverged from pm32_m6_k512",
                code
            );
        }
    }

    #[test]
    fn t1_3_t3p5_pass1_skip_fine_bit_exact_and_m5_microbench() {
        let mut enc = MetalFitq2Encoder::new().expect("MetalFitq2Encoder::new");
        let n_tiles = 1024usize;
        let x = make_synthetic_tiles(n_tiles, 0x7130_2026);
        let zeros = vec![0i32; n_tiles];
        let mask_g = (1u32 << 18) - 1;
        let mut x_roll64 = vec![0.0f32; x.len()];
        for b in 0..n_tiles {
            let src = &x[b * 256..(b + 1) * 256];
            let dst = &mut x_roll64[b * 256..(b + 1) * 256];
            dst[0..128].copy_from_slice(&src[128..256]);
            dst[128..256].copy_from_slice(&src[0..128]);
        }

        for keep in [128usize, 256usize] {
            // Warm up BOTH old & new pipelines before timing!
            let _ = enc.run_split_t3p5_pass(&x_roll64[..64 * 256], 64, 64, &zeros[..64], None, keep, false, Some("pmsplit_fast_q2_k6_512")).unwrap();
            let _ = enc.run_split_t3p5_pass(&x_roll64[..64 * 256], 64, 64, &zeros[..64], None, keep, true, None).unwrap();

            // Reference: old full-64 Pass 1 (skip_fine=false) + Pass 2 on pmsplit_fast_q2_k6_512
            let t_old = std::time::Instant::now();
            let st1_ref = enc
                .run_split_t3p5_pass(&x_roll64, n_tiles, 64, &zeros, None, keep, false, Some("pmsplit_fast_q2_k6_512"))
                .unwrap();
            let ov_ref: Vec<i32> = (0..n_tiles)
                .map(|b| (((st1_ref[b * 64 + 32] as u64 as u32) >> 6) & mask_g) as i32)
                .collect();
            let st2_ref = enc
                .run_split_t3p5_pass(&x, n_tiles, 64, &ov_ref, Some(&ov_ref), keep, false, Some("pmsplit_fast_q2_k6_512"))
                .unwrap();
            let dt_old = t_old.elapsed().as_secs_f64();

            // New lossless path: specialized _128/_256 kernel + skip_fine=true Pass 1!
            let t_new = std::time::Instant::now();
            let st1_new = enc
                .run_split_t3p5_pass(&x_roll64, n_tiles, 64, &zeros, None, keep, true, None)
                .unwrap();
            let ov_new: Vec<i32> = (0..n_tiles)
                .map(|b| (((st1_new[b * 64 + 32] as u64 as u32) >> 6) & mask_g) as i32)
                .collect();
            let st2_new = enc
                .run_split_t3p5_pass(&x, n_tiles, 64, &ov_new, Some(&ov_new), keep, false, None)
                .unwrap();
            let dt_new = t_new.elapsed().as_secs_f64();

            assert_eq!(ov_ref, ov_new, "skip_fine=true Pass 1 ov diverged at keep={keep}");
            assert_eq!(st2_ref, st2_new, "T3p5 Pass 2 states diverged at keep={keep}");
            eprintln!(
                "  [BENCH T3p5 keep={keep:3}] n_tiles={n_tiles}: old_k512={:.1}ms vs new_fast={:.1}ms -> {:.2}x speedup (100% bit-exact)",
                dt_old * 1e3,
                dt_new * 1e3,
                dt_old / dt_new.max(1e-9)
            );
        }

        // Microbenchmark T3 & T2p5 keep=256: old pm32_m6_k512 vs new on-chip SRAM pm32_m6_k256!
        for code in [Fitq2Code::T3, Fitq2Code::T2p5] {
            let _ = enc.run_fast32_pass_ex(code, &x[..64 * 256], 64, 64, Some(&zeros[..64]), None, 256, Some("pm32_m6_k512")).unwrap();
            let _ = enc.run_fast32_pass_ex(code, &x[..64 * 256], 64, 64, Some(&zeros[..64]), None, 256, Some("pm32_m6_k256")).unwrap();
            let k_s = code.k_s() as u32;
            let mask_g3 = (1u32 << (32 - k_s)) - 1;
            let t_old3 = std::time::Instant::now();
            let s1_o = enc
                .run_fast32_pass_ex(code, &x, n_tiles, 64, Some(&zeros), None, 256, Some("pm32_m6_k512"))
                .unwrap();
            let ov3_o: Vec<i32> = (0..n_tiles)
                .map(|b| (((s1_o[b * 64 + 32] as u64 as u32) >> k_s) & mask_g3) as i32)
                .collect();
            let s2_o = enc
                .run_fast32_pass_ex(code, &x, n_tiles, 64, Some(&ov3_o), Some(&ov3_o), 256, Some("pm32_m6_k512"))
                .unwrap();
            let dt_old3 = t_old3.elapsed().as_secs_f64();

            let t_new3 = std::time::Instant::now();
            let s1_n = enc
                .run_fast32_pass_ex(code, &x, n_tiles, 64, Some(&zeros), None, 256, Some("pm32_m6_k256"))
                .unwrap();
            let ov3_n: Vec<i32> = (0..n_tiles)
                .map(|b| (((s1_n[b * 64 + 32] as u64 as u32) >> k_s) & mask_g3) as i32)
                .collect();
            let s2_n = enc
                .run_fast32_pass_ex(code, &x, n_tiles, 64, Some(&ov3_n), Some(&ov3_n), 256, Some("pm32_m6_k256"))
                .unwrap();
            let dt_new3 = t_new3.elapsed().as_secs_f64();
            assert_eq!(s2_o, s2_n);
            eprintln!(
                "  [BENCH {:4} keep=256] n_tiles={n_tiles}: old_k512={:.1}ms vs new_k256={:.1}ms -> {:.2}x speedup (100% bit-exact)",
                code.as_str(),
                dt_old3 * 1e3,
                dt_new3 * 1e3,
                dt_old3 / dt_new3.max(1e-9)
            );
        }
    }

    #[test]
    fn t1p5_unit_sweep_and_exact_swar_roundtrip() {
        let mut enc = MetalFitq2Encoder::new().expect("MetalFitq2Encoder::new");
        let n_tiles = 512usize;
        let x = make_synthetic_tiles(n_tiles, 0x1500_2026);
        let zeros = vec![0i32; n_tiles];
        let mask_g = (1u32 << 18) - 1;
        let mut x_roll = vec![0.0f32; x.len()];
        for b in 0..n_tiles {
            let src = &x[b * 256..(b + 1) * 256];
            let dst = &mut x_roll[b * 256..(b + 1) * 256];
            dst[0..128].copy_from_slice(&src[128..256]);
            dst[128..256].copy_from_slice(&src[0..128]);
        }
        let centre = Fitq2Code::T1p5.centre_f32();
        for unit in [0.105f32, 0.115, 0.125, 0.130, 0.135, 0.140, 0.145, 0.150] {
            let st1 = enc
                .run_split_q2_pass(&x_roll, n_tiles, 64, &zeros, None, 128, 0, 0, centre, unit, true, None)
                .unwrap();
            let ov: Vec<i32> = (0..n_tiles)
                .map(|b| (((st1[b * 64 + 32] as u64 as u32) >> 6) & mask_g) as i32)
                .collect();
            let st2 = enc
                .run_split_q2_pass(&x, n_tiles, 64, &ov, Some(&ov), 128, 0, 0, centre, unit, true, None)
                .unwrap();
            let mut sig = 0.0f64;
            let mut err = 0.0f64;
            let mut dot = 0.0f64;
            let mut q2 = 0.0f64;
            for b in 0..n_tiles {
                for t in 0..64 {
                    let x_c = (st2[b * 64 + t] as u64 & 0x00FF_FFFF) as u32;
                    let packed = fitq2_t1p5_decode_u8x4(x_c, t);
                    for v in 0..4 {
                        let q = ((packed >> (8 * v)) & 0xFF) as f32;
                        let qv = (q - centre) * unit;
                        let xv = x[b * 256 + t * 4 + v];
                        let d = (xv - qv) as f64;
                        sig += (xv as f64) * (xv as f64);
                        err += d * d;
                        dot += (xv as f64) * (qv as f64);
                        q2 += (qv as f64) * (qv as f64);
                    }
                }
            }
            let snr_raw = 10.0 * (sig / err.max(1e-30)).log10();
            let alpha = dot / q2.max(1e-30);
            let err_refit = (sig - 2.0 * alpha * dot + alpha * alpha * q2).max(1e-30);
            let snr_refit = 10.0 * (sig / err_refit).log10();
            eprintln!("  [T1p5 unit={unit:.3}] raw_snr={snr_raw:.3} dB | refit_snr={snr_refit:.3} dB | alpha={alpha:.4}");
        }

        // Verify bit-exact pack <-> SWAR dequant round-trip (max_err == 0.0)!
        let (rows, cols) = (128usize, 256usize);
        let (words, dec_tiles) = enc.encode_tiles_tailbite(Fitq2Code::T1p5, &x[..128 * 256], 128, Some(128)).unwrap();
        let ones = vec![1.0f32; rows];
        let blob = pack_fitq2_matrix(Fitq2Code::T1p5, rows, cols, &words, &ones, None).unwrap();
        let (dr, dc, dq) = dequantize_matrix_fitq2(&blob).unwrap();
        assert_eq!((dr, dc), (rows, cols));
        let mut max_diff = 0.0f32;
        for rt in 0..(rows / 16) {
            for ct in 0..(cols / 16) {
                let ti = rt * (cols / 16) + ct;
                for lr in 0..16 {
                    for lc in 0..16 {
                        let a = dec_tiles[ti * 256 + lr * 16 + lc];
                        let b = dq[(rt * 16 + lr) * cols + ct * 16 + lc];
                        max_diff = max_diff.max((a - b).abs());
                    }
                }
            }
        }
        assert_eq!(max_diff, 0.0, "T1p5 pack<->SWAR dequant mismatch: {max_diff}");
    }

    #[test]
    fn t2_1_fused_single_cb_matches_twopass_bit_exact() {
        let mut enc = MetalFitq2Encoder::new().expect("MetalFitq2Encoder::new");
        let n_tiles = 256usize;
        let mut rng = ChaCha8Rng::seed_from_u64(0x2026_1226_7201);
        let mut x = vec![0.0f32; n_tiles * 256];
        for ch in x.chunks_exact_mut(2) {
            let u1 = ((rng.next_u32() as f64 + 1.0) / (u32::MAX as f64 + 2.0)).clamp(1e-12, 1.0);
            let u2 = (rng.next_u32() as f64) / (u32::MAX as f64 + 1.0);
            let r = (-2.0 * u1.ln()).sqrt();
            let th = std::f64::consts::TAU * u2;
            ch[0] = (r * th.cos()) as f32;
            ch[1] = (r * th.sin()) as f32;
        }
        for (code, keep) in [
            (Fitq2Code::T1p5, 128usize),
            (Fitq2Code::T2, 128usize),
            (Fitq2Code::T2p5, 128usize),
            (Fitq2Code::T3, 128usize),
            (Fitq2Code::T3p5, 128usize),
        ] {
            let t0 = std::time::Instant::now();
            let (w_ref, d_ref) = enc.encode_tiles_tailbite_twopass_ref(code, &x, n_tiles, Some(keep)).unwrap();
            let dt_ref = t0.elapsed().as_secs_f64();

            let t1 = std::time::Instant::now();
            let (w_fus, d_fus) = enc.encode_tiles_tailbite(code, &x, n_tiles, Some(keep)).unwrap();
            let dt_fus = t1.elapsed().as_secs_f64();

            assert_eq!(w_fus, w_ref, "T2.1 fused words_u32 mismatch for {code:?}");
            assert_eq!(d_fus, d_ref, "T2.1 fused dec_f32 mismatch for {code:?}");
            eprintln!(
                "  [T2.1 BIT-EXACT {:4} k={keep} n={n_tiles}] twopass={:.2}ms fused_1cb={:.2}ms speedup={:.2}x",
                code.as_str(),
                dt_ref * 1e3,
                dt_fus * 1e3,
                dt_ref / dt_fus.max(1e-9)
            );
        }
    }

    #[test]
    fn t2_2_paired_and_panel_ldlq_matches_single_bit_exact() {
        let mut enc = MetalFitq2Encoder::new().expect("MetalFitq2Encoder::new");
        let mut ops = crate::nemochonk::metal_ops::NemoMetalOps::new().expect("NemoMetalOps");
        let (rows_a, rows_b, cols) = (64usize, 48usize, 512usize); // cols=512 exercises 2 panels of B_PANEL=256!
        let mut rng = ChaCha8Rng::seed_from_u64(0x2026_1226_7202);
        let mut gen_mat = |r: usize, c: usize| -> Vec<f32> {
            (0..r * c)
                .map(|_| ((rng.next_u32() as f64 / u32::MAX as f64) - 0.5) as f32 * 0.25)
                .collect()
        };
        let wa = gen_mat(rows_a, cols);
        let wb = gen_mat(rows_b, cols);
        // Positive-definite Hessian H = X^T X + 0.1 I
        let m_cal = 192usize;
        let x_cal = gen_mat(m_cal, cols);
        let mut h = vec![0.0f64; cols * cols];
        for t in 0..m_cal {
            let xr = &x_cal[t * cols..(t + 1) * cols];
            for i in 0..cols {
                for j in 0..cols {
                    h[i * cols + j] += (xr[i] as f64) * (xr[j] as f64);
                }
            }
        }
        for i in 0..cols {
            h[i * cols + i] += 0.1;
        }
        let h_f32: Vec<f32> = h.iter().map(|&v| v as f32).collect();
        let (suh_signs, suh_bits) = make_suh_signs(cols, 0x7202);
        let cached = CachedLdlqPlanF32::build(&h_f32, cols, &suh_signs, 0.01);
        let prepped_a = PreppedDenseMatrixF32::build(Some(&mut ops), &wa, rows_a, cols, &cached, &suh_signs, false).unwrap();
        let prepped_b = PreppedDenseMatrixF32::build(Some(&mut ops), &wb, rows_b, cols, &cached, &suh_signs, true).unwrap();

        for code in [Fitq2Code::T2, Fitq2Code::T3p5] {
            let (sa, ca, _, snr_a) = quantize_matrix_fitq2_with_prepped_ldlq(
                &mut enc, Some(&mut ops), &prepped_a, &wa, code, &cached, &suh_signs, &suh_bits, Some(64), None, None, true,
            ).unwrap();
            let (sb, cb, _, snr_b) = quantize_matrix_fitq2_with_prepped_ldlq(
                &mut enc, Some(&mut ops), &prepped_b, &wb, code, &cached, &suh_signs, &suh_bits, Some(64), None, None, true,
            ).unwrap();
            let ((pa, pca, _, psnr_a), (pb, pcb, _, psnr_b)) = quantize_paired_matrices_fitq2_with_prepped_ldlq(
                &mut enc, Some(&mut ops), &prepped_a, &wa, None, &prepped_b, &wb, None, code, &cached, &suh_signs, &suh_bits, Some(64), None, true,
            ).unwrap();
            assert_eq!(pa.blob, sa.blob, "T2.2 paired A blob must match single bit-for-bit ({code:?})");
            assert_eq!(pb.blob, sb.blob, "T2.2 paired B blob must match single bit-for-bit ({code:?})");
            assert!((ca - pca).abs() < 1e-9 && (cb - pcb).abs() < 1e-9);
            assert!((snr_a - psnr_a).abs() < 1e-9 && (snr_b - psnr_b).abs() < 1e-9);
        }
    }

    #[test]
    fn t2_3_gpu_resident_expert_ldlq_matches_reference() {
        let mut enc = MetalFitq2Encoder::new().expect("MetalFitq2Encoder::new");
        let mut ops = crate::nemochonk::metal_ops::NemoMetalOps::new().expect("NemoMetalOps");
        let mut rng = ChaCha8Rng::seed_from_u64(0x2026_1226_7203);
        let mut gen_f32 = |n: usize| -> Vec<f32> {
            (0..n)
                .map(|_| ((rng.next_u32() as f64 / u32::MAX as f64) - 0.5) as f32 * 0.25)
                .collect()
        };

        // 1. `w1` full-cols (cols=128, 3 experts with varying rows [48, 32, 64]!)
        let cols_w1 = 128usize;
        let rows_w1 = [48usize, 32, 64];
        let (suh_s1, suh_b1) = make_suh_signs(cols_w1, 0x7203_1);
        let w1_mats: Vec<Vec<f32>> = rows_w1.iter().map(|&r| gen_f32(r * cols_w1)).collect();
        let h1_mats: Vec<Vec<f64>> = (0..3)
            .map(|_| {
                let x = gen_f32(96 * cols_w1);
                let mut h = vec![0.0f64; cols_w1 * cols_w1];
                for t in 0..96 {
                    for i in 0..cols_w1 {
                        for j in 0..cols_w1 {
                            h[i * cols_w1 + j] += (x[t * cols_w1 + i] as f64) * (x[t * cols_w1 + j] as f64);
                        }
                    }
                }
                for i in 0..cols_w1 {
                    h[i * cols_w1 + i] += 0.1;
                }
                h
            })
            .collect();
        let mats_w1: Vec<(&[f32], usize, HessianKind<'_>)> = (0..3)
            .map(|e| (w1_mats[e].as_slice(), rows_w1[e], HessianKind::Full(&h1_mats[e])))
            .collect();
        let prepped_w1 = prep_experts_batch_fitq2(&mats_w1, cols_w1, &suh_s1, 0.01).unwrap();
        let p_refs_w1: Vec<&PreppedExpert> = prepped_w1.iter().collect();

        for code in [Fitq2Code::T2, Fitq2Code::T3p5] {
            let gpu_res = quantize_prepped_experts_fitq2_metal_impl(
                &mut enc, Some(&mut ops), &p_refs_w1, cols_w1, code, &suh_s1, &suh_b1, Some(64), None, false, true,
            ).unwrap();
            let cpu_res = quantize_prepped_experts_fitq2_metal_impl(
                &mut enc, Some(&mut ops), &p_refs_w1, cols_w1, code, &suh_s1, &suh_b1, Some(64), None, false, false,
            ).unwrap();
            for e in 0..3 {
                let snr_diff = (gpu_res[e].0.snr_fitq2_db - cpu_res[e].0.snr_fitq2_db).abs();
                assert!(
                    snr_diff < 1e-3,
                    "T2.3 GPU-resident w1 expert {e} ({code:?}) SNR diverged: gpu={:.5} dB vs cpu={:.5} dB (diff={snr_diff:.3e})",
                    gpu_res[e].0.snr_fitq2_db,
                    cpu_res[e].0.snr_fitq2_db
                );
                let (dr, dc, _) = dequantize_matrix_fitq2(&gpu_res[e].0.blob).unwrap();
                assert_eq!((dr, dc), (rows_w1[e], cols_w1));
            }
        }

        // 2. `w2` blk128 (cols=256 = 2 blocks, 3 experts of rows=32)
        let cols_w2 = 256usize;
        let rows_w2 = 32usize;
        let (suh_s2, suh_b2) = make_suh_signs(cols_w2, 0x7203_2);
        let w2_mats: Vec<Vec<f32>> = (0..3).map(|_| gen_f32(rows_w2 * cols_w2)).collect();
        let h2_mats: Vec<Vec<f64>> = (0..3)
            .map(|_| {
                let mut h = vec![0.0f64; 2 * 16384];
                for blk in 0..2 {
                    let x = gen_f32(96 * 128);
                    let dst = &mut h[blk * 16384..(blk + 1) * 16384];
                    for t in 0..96 {
                        for i in 0..128 {
                            for j in 0..128 {
                                dst[i * 128 + j] += (x[t * 128 + i] as f64) * (x[t * 128 + j] as f64);
                            }
                        }
                    }
                    for i in 0..128 {
                        dst[i * 128 + i] += 0.1;
                    }
                }
                h
            })
            .collect();
        let mats_w2: Vec<(&[f32], usize, HessianKind<'_>)> = (0..3)
            .map(|e| (w2_mats[e].as_slice(), rows_w2, HessianKind::Block128(&h2_mats[e])))
            .collect();
        let prepped_w2 = prep_experts_batch_fitq2(&mats_w2, cols_w2, &suh_s2, 0.01).unwrap();
        let p_refs_w2: Vec<&PreppedExpert> = prepped_w2.iter().collect();

        for code in [Fitq2Code::T2, Fitq2Code::T3p5] {
            let gpu_res = quantize_prepped_experts_fitq2_metal_impl(
                &mut enc, Some(&mut ops), &p_refs_w2, cols_w2, code, &suh_s2, &suh_b2, Some(64), None, false, true,
            ).unwrap();
            let cpu_res = quantize_prepped_experts_fitq2_metal_impl(
                &mut enc, Some(&mut ops), &p_refs_w2, cols_w2, code, &suh_s2, &suh_b2, Some(64), None, false, false,
            ).unwrap();
            for e in 0..3 {
                let snr_diff = (gpu_res[e].0.snr_fitq2_db - cpu_res[e].0.snr_fitq2_db).abs();
                assert!(
                    snr_diff < 1e-3,
                    "T2.3 GPU-resident w2 blk128 expert {e} ({code:?}) SNR diverged: gpu={:.5} dB vs cpu={:.5} dB (diff={snr_diff:.3e})",
                    gpu_res[e].0.snr_fitq2_db,
                    cpu_res[e].0.snr_fitq2_db
                );
                let (dr, dc, _) = dequantize_matrix_fitq2(&gpu_res[e].0.blob).unwrap();
                assert_eq!((dr, dc), (rows_w2, cols_w2));
            }
        }
    }
}
