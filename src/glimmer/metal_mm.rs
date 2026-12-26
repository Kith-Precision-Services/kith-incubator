// SPDX-License-Identifier: Apache-2.0
//! Native Apple Metal BF16 matmul accelerator for Muse Glimmer 1.5 (`#[cfg(target_os = "macos")]`).
//!
//! Uses Apple Silicon hardware `simdgroup_float8x8` matrix multiply-accumulate (`32x32` output tile
//! per threadgroup, 4 simdgroups, `K_TILE = 32` shared-memory staging with bounds-zeroed tails for
//! arbitrary `t`, `out_dim`, `in_dim`), persistent `(ptr, len)` BF16 GPU weight cache, and
//! grow-only unified-memory scratch buffers.

use std::cell::RefCell;
use std::collections::HashMap;
use std::ffi::{CStr, CString};
use std::os::raw::{c_char, c_void};

use anyhow::{bail, Result};

const GLIMMER_MSL: &str = r#"
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

struct MatmulParams {
    uint t;
    uint out_dim;
    uint in_dim;
};

static inline float bf16_to_f32(ushort bits) {
    return as_type<float>(uint(bits) << 16);
}

// Hardware simdgroup_float8x8 BF16 GEMM: y[t, out_dim] = x[t, in_dim] @ W[out_dim, in_dim]^T.
// Threadgroup: 128 threads (4 simdgroups in 2x2), output tile 32 (rows M) x 32 (cols N).
// Each simdgroup owns a 16x16 quadrant (2x2 of 8x8 simdgroup_float8x8 accumulators).
// Arbitrary t / out_dim / in_dim handled cleanly via bounds-zeroed threadgroup staging.
kernel void glimmer_bf16_mm_t_mma(
    device const float* x [[buffer(0)]],
    device const ushort* w [[buffer(1)]],
    device float* y [[buffer(2)]],
    constant MatmulParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]]
) {
    constexpr uint BM = 32;
    constexpr uint BN = 32;
    constexpr uint BK = 32;
    constexpr uint S = BK + 4;

    uint row0 = tgid.y * BM;
    uint col0 = tgid.x * BN;
    if (row0 >= p.t || col0 >= p.out_dim) return;

    uint sg_m = (sg_id >> 1) * 16;
    uint sg_n = (sg_id & 1) * 16;

    threadgroup float As[BM][S];
    threadgroup float Bs[BN][S]; // B tile holds W[col0 + n, k0 + k], transposed on load into matrix.

    simdgroup_float8x8 acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint k0 = 0; k0 < p.in_dim; k0 += BK) {
        // Stage 32x32 = 1024 floats across 128 threads (8 elements/thread).
        for (uint idx = tid; idx < BM * BK; idx += 128) {
            uint r = idx / BK;
            uint k = idx % BK;
            uint gm = row0 + r;
            uint gk = k0 + k;
            As[r][k] = (gm < p.t && gk < p.in_dim) ? x[gm * p.in_dim + gk] : 0.0f;
        }
        for (uint idx = tid; idx < BN * BK; idx += 128) {
            uint n = idx / BK;
            uint k = idx % BK;
            uint gn = col0 + n;
            uint gk = k0 + k;
            Bs[n][k] = (gn < p.out_dim && gk < p.in_dim) ? bf16_to_f32(w[gn * p.in_dim + gk]) : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint kk = 0; kk < BK; kk += 8) {
            simdgroup_float8x8 a0, a1, b0, b1;
            simdgroup_load(a0, &As[sg_m + 0][kk], S);
            simdgroup_load(a1, &As[sg_m + 8][kk], S);
            // transpose_elements = true loads W[col, k] as [k, col] directly for X @ W^T.
            simdgroup_load(b0, &Bs[sg_n + 0][kk], S, 0, true);
            simdgroup_load(b1, &Bs[sg_n + 8][kk], S, 0, true);

            simdgroup_multiply_accumulate(acc00, a0, b0, acc00);
            simdgroup_multiply_accumulate(acc01, a0, b1, acc01);
            simdgroup_multiply_accumulate(acc10, a1, b0, acc10);
            simdgroup_multiply_accumulate(acc11, a1, b1, acc11);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Store through shared memory for clean boundary masking on tail tiles.
    threadgroup float Cs[BM][BN];
    simdgroup_store(acc00, &Cs[sg_m + 0][sg_n + 0], BN);
    simdgroup_store(acc01, &Cs[sg_m + 0][sg_n + 8], BN);
    simdgroup_store(acc10, &Cs[sg_m + 8][sg_n + 0], BN);
    simdgroup_store(acc11, &Cs[sg_m + 8][sg_n + 8], BN);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint idx = tid; idx < BM * BN; idx += 128) {
        uint r = idx / BN;
        uint n = idx % BN;
        uint gm = row0 + r;
        uint gn = col0 + n;
        if (gm < p.t && gn < p.out_dim) {
            y[gm * p.out_dim + gn] = Cs[r][n];
        }
    }
}

// Hardware simdgroup_float8x8 BF16 GEMM (64x64 BK=16 +4-padded, 8 SGs x 8 acc, 10.0 KiB SRAM).
kernel void glimmer_bf16_mm_t_mma64(
    device const float* x [[buffer(0)]],
    device const ushort* w [[buffer(1)]],
    device float* y [[buffer(2)]],
    constant MatmulParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]]
) {
    constexpr uint BM = 64, BN = 64, BK = 16, S = BK + 4;
    uint row0 = tgid.y * BM, col0 = tgid.x * BN;
    if (row0 >= p.t || col0 >= p.out_dim) return;
    // 8 simdgroups (256 threads) arranged 4x2: each SG owns 16x32 (2x4 = 8 accumulators).
    uint sg_m = (sg_id >> 1) * 16, sg_n = (sg_id & 1) * 32;

    threadgroup union {
        struct {
            float As[BM][S];
            float Bs[BN][S];
        } ab;
        float Cs[BM][32];
    } smem;

    simdgroup_float8x8 acc[2][4];
    for (uint i = 0; i < 2; ++i) {
        for (uint j = 0; j < 4; ++j) {
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }

    for (uint k0 = 0; k0 < p.in_dim; k0 += BK) {
        for (uint idx = tid; idx < BM * BK; idx += 256) {
            uint r = idx >> 4, k = idx & 15u;
            smem.ab.As[r][k] = (row0 + r < p.t && k0 + k < p.in_dim) ? x[(row0 + r) * p.in_dim + (k0 + k)] : 0.0f;
        }
        for (uint idx = tid; idx < BN * BK; idx += 256) {
            uint n = idx >> 4, k = idx & 15u;
            smem.ab.Bs[n][k] = (col0 + n < p.out_dim && k0 + k < p.in_dim) ? bf16_to_f32(w[(col0 + n) * p.in_dim + (k0 + k)]) : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint kk = 0; kk < BK; kk += 8) {
            simdgroup_float8x8 a0, a1, b0, b1, b2, b3;
            simdgroup_load(a0, &smem.ab.As[sg_m + 0][kk], S);
            simdgroup_load(a1, &smem.ab.As[sg_m + 8][kk], S);
            simdgroup_load(b0, &smem.ab.Bs[sg_n + 0][kk], S, 0, true);
            simdgroup_load(b1, &smem.ab.Bs[sg_n + 8][kk], S, 0, true);
            simdgroup_load(b2, &smem.ab.Bs[sg_n + 16][kk], S, 0, true);
            simdgroup_load(b3, &smem.ab.Bs[sg_n + 24][kk], S, 0, true);
            simdgroup_multiply_accumulate(acc[0][0], a0, b0, acc[0][0]);
            simdgroup_multiply_accumulate(acc[0][1], a0, b1, acc[0][1]);
            simdgroup_multiply_accumulate(acc[0][2], a0, b2, acc[0][2]);
            simdgroup_multiply_accumulate(acc[0][3], a0, b3, acc[0][3]);
            simdgroup_multiply_accumulate(acc[1][0], a1, b0, acc[1][0]);
            simdgroup_multiply_accumulate(acc[1][1], a1, b1, acc[1][1]);
            simdgroup_multiply_accumulate(acc[1][2], a1, b2, acc[1][2]);
            simdgroup_multiply_accumulate(acc[1][3], a1, b3, acc[1][3]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (row0 + BM <= p.t && col0 + BN <= p.out_dim) {
        for (uint i = 0; i < 2; ++i) {
            for (uint j = 0; j < 4; ++j) {
                simdgroup_store(acc[i][j], &y[(row0 + sg_m + i * 8) * p.out_dim + (col0 + sg_n + j * 8)], p.out_dim);
            }
        }
    } else {
        for (uint half_n = 0; half_n < 2; ++half_n) {
            if ((sg_id & 1) == half_n) {
                for (uint i = 0; i < 2; ++i) {
                    for (uint j = 0; j < 4; ++j) {
                        simdgroup_store(acc[i][j], &smem.Cs[sg_m + i * 8][j * 8], 32);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            uint n_off = half_n * 32;
            for (uint idx = tid; idx < BM * 32; idx += 256) {
                uint r = idx >> 5, n = idx & 31u;
                if (row0 + r < p.t && col0 + n_off + n < p.out_dim) {
                    y[(row0 + r) * p.out_dim + (col0 + n_off + n)] = smem.Cs[r][n];
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

// Hardware simdgroup_float8x8 backward dx: dx[t, in_dim] += dy[t, out_dim] @ W[out_dim, in_dim] (+4-padded).
kernel void glimmer_bf16_mm_dx_mma(
    device const float* dy [[buffer(0)]],
    device const ushort* w [[buffer(1)]],
    device float* dx [[buffer(2)]],
    constant MatmulParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]]
) {
    constexpr uint BM = 32;
    constexpr uint BN = 32;
    constexpr uint BK = 32;
    constexpr uint S = BK + 4;

    uint row0 = tgid.y * BM;
    uint col0 = tgid.x * BN;
    if (row0 >= p.t || col0 >= p.in_dim) return;

    uint sg_m = (sg_id >> 1) * 16;
    uint sg_n = (sg_id & 1) * 16;

    threadgroup float As[BM][S];
    threadgroup float Bs[BK][S]; // W[k0 + k, col0 + n]

    simdgroup_float8x8 acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint k0 = 0; k0 < p.out_dim; k0 += BK) {
        for (uint idx = tid; idx < BM * BK; idx += 128) {
            uint r = idx / BK;
            uint k = idx % BK;
            uint gm = row0 + r;
            uint gk = k0 + k;
            As[r][k] = (gm < p.t && gk < p.out_dim) ? dy[gm * p.out_dim + gk] : 0.0f;
        }
        for (uint idx = tid; idx < BK * BN; idx += 128) {
            uint k = idx / BN;
            uint n = idx % BN;
            uint gk = k0 + k;
            uint gn = col0 + n;
            Bs[k][n] = (gk < p.out_dim && gn < p.in_dim) ? bf16_to_f32(w[gk * p.in_dim + gn]) : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint kk = 0; kk < BK; kk += 8) {
            simdgroup_float8x8 a0, a1, b0, b1;
            simdgroup_load(a0, &As[sg_m + 0][kk], S);
            simdgroup_load(a1, &As[sg_m + 8][kk], S);
            simdgroup_load(b0, &Bs[kk][sg_n + 0], S);
            simdgroup_load(b1, &Bs[kk][sg_n + 8], S);

            simdgroup_multiply_accumulate(acc00, a0, b0, acc00);
            simdgroup_multiply_accumulate(acc01, a0, b1, acc01);
            simdgroup_multiply_accumulate(acc10, a1, b0, acc10);
            simdgroup_multiply_accumulate(acc11, a1, b1, acc11);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float Cs[BM][BN];
    simdgroup_store(acc00, &Cs[sg_m + 0][sg_n + 0], BN);
    simdgroup_store(acc01, &Cs[sg_m + 0][sg_n + 8], BN);
    simdgroup_store(acc10, &Cs[sg_m + 8][sg_n + 0], BN);
    simdgroup_store(acc11, &Cs[sg_m + 8][sg_n + 8], BN);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint idx = tid; idx < BM * BN; idx += 128) {
        uint r = idx / BN;
        uint n = idx % BN;
        uint gm = row0 + r;
        uint gn = col0 + n;
        if (gm < p.t && gn < p.in_dim) {
            dx[gm * p.in_dim + gn] += Cs[r][n];
        }
    }
}
"#;

#[repr(C)]
struct MtlCtx {
    _opaque: [u8; 0],
}

#[repr(C)]
struct MtlBuf {
    _opaque: [u8; 0],
}

#[repr(C)]
struct MatmulParams {
    t: u32,
    out_dim: u32,
    in_dim: u32,
}

extern "C" {
    fn mtl_init(msl_source: *const c_char, err_buf: *mut c_char, err_cap: usize) -> *mut MtlCtx;
    fn mtl_destroy(ctx: *mut MtlCtx);
    fn mtl_buf_alloc(ctx: *mut MtlCtx, bytes: usize) -> *mut MtlBuf;
    fn mtl_buf_ptr(buf: *mut MtlBuf) -> *mut c_void;
    fn mtl_buf_free(buf: *mut MtlBuf);
    fn mtl_dispatch_one(
        ctx: *mut MtlCtx,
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
}

struct OwnedBuf {
    raw: *mut MtlBuf,
    bytes: usize,
}

impl OwnedBuf {
    fn alloc(ctx: *mut MtlCtx, bytes: usize) -> Result<Self> {
        let alloc_bytes = bytes.max(64);
        let raw = unsafe { mtl_buf_alloc(ctx, alloc_bytes) };
        if raw.is_null() {
            bail!("GlimmerMetal buffer allocation failed ({alloc_bytes} bytes)");
        }
        Ok(Self {
            raw,
            bytes: alloc_bytes,
        })
    }

    fn ptr(&self) -> *mut c_void {
        unsafe { mtl_buf_ptr(self.raw) }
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

struct MetalState {
    weights: HashMap<(usize, usize), OwnedBuf>,
    scratch_a: Option<OwnedBuf>,
    scratch_b: Option<OwnedBuf>,
}

/// Persistent Apple Metal `simdgroup_float8x8` BF16 matmul handle backed by unified memory.
pub struct GlimmerMetal {
    ctx: *mut MtlCtx,
    fn_mm_t: CString,
    fn_mm_t64: CString,
    fn_mm_dx: CString,
    state: RefCell<MetalState>,
}

impl GlimmerMetal {
    pub fn new() -> Result<Self> {
        let src = CString::new(GLIMMER_MSL)?;
        let mut err_buf = vec![0u8; 1024];
        let ctx = unsafe { mtl_init(src.as_ptr(), err_buf.as_mut_ptr() as *mut c_char, err_buf.len()) };
        if ctx.is_null() {
            let msg = unsafe { CStr::from_ptr(err_buf.as_ptr() as *const c_char) }
                .to_string_lossy()
                .into_owned();
            bail!("GlimmerMetal init failed: {msg}");
        }
        Ok(Self {
            ctx,
            fn_mm_t: CString::new("glimmer_bf16_mm_t_mma")?,
            fn_mm_t64: CString::new("glimmer_bf16_mm_t_mma64")?,
            fn_mm_dx: CString::new("glimmer_bf16_mm_dx_mma")?,
            state: RefCell::new(MetalState {
                weights: HashMap::new(),
                scratch_a: None,
                scratch_b: None,
            }),
        })
    }

    /// Release all cached GPU weight buffers (call after each streamed layer in `glimmer-cache`).
    pub fn clear_weight_cache(&self) {
        self.state.borrow_mut().weights.clear();
    }

    /// Number of BF16 weight matrices currently resident on GPU.
    pub fn cached_weights(&self) -> usize {
        self.state.borrow().weights.len()
    }

    fn ensure_weight_and_scratch<'a>(
        ctx: *mut MtlCtx,
        st: &'a mut MetalState,
        w_bf16: &[u16],
        bytes_a: usize,
        bytes_b: usize,
    ) -> Result<(*mut MtlBuf, *mut MtlBuf, *mut MtlBuf)> {
        let key = (w_bf16.as_ptr() as usize, w_bf16.len());
        if !st.weights.contains_key(&key) {
            let bw = OwnedBuf::alloc(ctx, w_bf16.len() * 2)?;
            unsafe {
                std::ptr::copy_nonoverlapping(w_bf16.as_ptr(), bw.ptr() as *mut u16, w_bf16.len());
            }
            st.weights.insert(key, bw);
        }
        let need_a = st.scratch_a.as_ref().map(|b| b.bytes < bytes_a).unwrap_or(true);
        if need_a {
            st.scratch_a = Some(OwnedBuf::alloc(ctx, bytes_a)?);
        }
        let need_b = st.scratch_b.as_ref().map(|b| b.bytes < bytes_b).unwrap_or(true);
        if need_b {
            st.scratch_b = Some(OwnedBuf::alloc(ctx, bytes_b)?);
        }
        Ok((
            st.scratch_a.as_ref().unwrap().raw,
            st.weights.get(&key).unwrap().raw,
            st.scratch_b.as_ref().unwrap().raw,
        ))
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
        let bytes_x = t * in_dim * 4;
        let bytes_y = t * out_dim * 4;
        let mut st = self.state.borrow_mut();
        let (bx, bw, by) = Self::ensure_weight_and_scratch(self.ctx, &mut st, w_bf16, bytes_x, bytes_y)?;
        unsafe {
            let dst = mtl_buf_ptr(bx) as *mut f32;
            for (i, &v) in x.iter().enumerate() {
                *dst.add(i) = v as f32;
            }
        }
        let bufs = [bx, bw, by];
        let params = MatmulParams {
            t: t as u32,
            out_dim: out_dim as u32,
            in_dim: in_dim as u32,
        };
        let use64 = t >= 64 && out_dim >= 64;
        let (fn_ptr, tile, tgx) = if use64 {
            (self.fn_mm_t64.as_ptr(), 64u32, 256u32)
        } else {
            (self.fn_mm_t.as_ptr(), 32u32, 128u32)
        };
        let gx = (out_dim as u32).div_ceil(tile);
        let gy = (t as u32).div_ceil(tile);
        let mut err_buf = vec![0u8; 1024];
        let rc = unsafe {
            mtl_dispatch_one(
                self.ctx,
                fn_ptr,
                bufs.as_ptr(),
                3,
                &params as *const _ as *const c_void,
                std::mem::size_of::<MatmulParams>() as u32,
                gx,
                gy,
                1,
                tgx,
                1,
                1,
                err_buf.as_mut_ptr() as *mut c_char,
                err_buf.len(),
            )
        };
        if rc != 0 {
            let msg = unsafe { CStr::from_ptr(err_buf.as_ptr() as *const c_char) }
                .to_string_lossy()
                .into_owned();
            bail!("glimmer_bf16_mm_t_mma failed: {msg}");
        }
        let ptr = unsafe { mtl_buf_ptr(by) } as *const f32;
        let slice = unsafe { std::slice::from_raw_parts(ptr, t * out_dim) };
        Ok(slice.iter().map(|&v| v as f64).collect())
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
        if t == 0 || in_dim == 0 {
            return Ok(());
        }
        let bytes_dy = t * out_dim * 4;
        let bytes_dx = t * in_dim * 4;
        let mut st = self.state.borrow_mut();
        let (bdy, bw, bdx) = Self::ensure_weight_and_scratch(self.ctx, &mut st, w_bf16, bytes_dy, bytes_dx)?;
        unsafe {
            let dst_dy = mtl_buf_ptr(bdy) as *mut f32;
            for (i, &v) in dy.iter().enumerate() {
                *dst_dy.add(i) = v as f32;
            }
            let dst_dx = mtl_buf_ptr(bdx) as *mut f32;
            for (i, &v) in dx.iter().enumerate() {
                *dst_dx.add(i) = v as f32;
            }
        }
        let bufs = [bdy, bw, bdx];
        let params = MatmulParams {
            t: t as u32,
            out_dim: out_dim as u32,
            in_dim: in_dim as u32,
        };
        let gx = (in_dim as u32).div_ceil(32);
        let gy = (t as u32).div_ceil(32);
        let mut err_buf = vec![0u8; 1024];
        let rc = unsafe {
            mtl_dispatch_one(
                self.ctx,
                self.fn_mm_dx.as_ptr(),
                bufs.as_ptr(),
                3,
                &params as *const _ as *const c_void,
                std::mem::size_of::<MatmulParams>() as u32,
                gx,
                gy,
                1,
                128,
                1,
                1,
                err_buf.as_mut_ptr() as *mut c_char,
                err_buf.len(),
            )
        };
        if rc != 0 {
            let msg = unsafe { CStr::from_ptr(err_buf.as_ptr() as *const c_char) }
                .to_string_lossy()
                .into_owned();
            bail!("glimmer_bf16_mm_dx_mma failed: {msg}");
        }
        let ptr = unsafe { mtl_buf_ptr(bdx) } as *const f32;
        let slice = unsafe { std::slice::from_raw_parts(ptr, dx.len()) };
        for (d, &s) in dx.iter_mut().zip(slice) {
            *d = s as f64;
        }
        Ok(())
    }
}

impl Drop for GlimmerMetal {
    fn drop(&mut self) {
        self.state.borrow_mut().weights.clear();
        self.state.borrow_mut().scratch_a = None;
        self.state.borrow_mut().scratch_b = None;
        if !self.ctx.is_null() {
            unsafe { mtl_destroy(self.ctx) };
            self.ctx = std::ptr::null_mut();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::glimmer::body::Bf16Mat;

    #[test]
    fn metal_bf16_mma_matmul_matches_cpu_and_reuses_weight_cache() {
        let mtl = match GlimmerMetal::new() {
            Ok(m) => m,
            Err(e) => {
                eprintln!("skipping Metal test: {e}");
                return;
            }
        };
        let t = 37; // non-multiple of 32
        let in_dim = 67; // non-multiple of 32
        let out_dim = 41; // non-multiple of 32
        let x: Vec<f64> = (0..t * in_dim).map(|i| ((i % 13) as f64 - 6.0) * 0.1).collect();
        let w_f32: Vec<f32> = (0..out_dim * in_dim).map(|i| ((i % 11) as f32 - 5.0) * 0.05).collect();
        let w = Bf16Mat::from_f32(out_dim, in_dim, &w_f32);

        let cpu_y = w.matmul_t(&x, t);
        let mtl_y = mtl.matmul_t(&x, &w.data, t, out_dim, in_dim).unwrap();
        assert_eq!(mtl.cached_weights(), 1);
        let max_err_y = cpu_y
            .iter()
            .zip(&mtl_y)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f64, f64::max);
        assert!(max_err_y < 1e-4, "mm_t_mma max_err={max_err_y}");

        let dy: Vec<f64> = (0..t * out_dim).map(|i| ((i % 7) as f64 - 3.0) * 0.2).collect();
        let mut cpu_dx = vec![0.25f64; t * in_dim];
        let mut mtl_dx = cpu_dx.clone();
        w.matmul_add_dx(&dy, t, &mut cpu_dx);
        mtl.matmul_add_dx(&dy, &w.data, t, out_dim, in_dim, &mut mtl_dx).unwrap();
        assert_eq!(mtl.cached_weights(), 1);
        let max_err_dx = cpu_dx
            .iter()
            .zip(&mtl_dx)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f64, f64::max);
        assert!(max_err_dx < 1e-4, "mm_dx_mma max_err={max_err_dx}");

        mtl.clear_weight_cache();
        assert_eq!(mtl.cached_weights(), 0);
    }

    #[test]
    fn metal_end_to_end_tail_loss_and_grads_match_cpu() {
        use crate::glimmer::body::{
            forward_embed_norm, tail_loss_and_grads_on, GlimmerBackend, GlimmerBody, GlimmerLora,
            GlimmerLoraTargets,
        };
        use crate::glimmer::config::GlimmerConfig;
        let mtl = match GlimmerMetal::new() {
            Ok(m) => m,
            Err(e) => {
                eprintln!("skipping Metal test: {e}");
                return;
            }
        };
        let cfg = GlimmerConfig::tiny();
        let body = GlimmerBody::random_seeded(cfg.clone(), 314);
        let lora = GlimmerLora::init_layers(&cfg, 2, 3, 4, 8.0, &GlimmerLoraTargets::o_proj_only(), 271);
        let tokens = vec![1, 7, 13, 19, 25, 31, 2];
        let mask = vec![false, false, true, true, true, false, false];
        let h0 = forward_embed_norm(&cfg, &body.embed_tokens, &tokens).unwrap();

        let (lc, nc, gc) = tail_loss_and_grads_on(
            &cfg, 0, &body.layers, &body.output_norm, &body.lm_head, &tokens, &mask, &h0, &lora, None, GlimmerBackend::Cpu,
        ).unwrap();
        let (lm, nm, gm) = tail_loss_and_grads_on(
            &cfg, 0, &body.layers, &body.output_norm, &body.lm_head, &tokens, &mask, &h0, &lora, None, GlimmerBackend::Metal(&mtl),
        ).unwrap();
        assert_eq!(nc, nm);
        assert!((lc - lm).abs() < 1e-4, "loss mismatch cpu={lc:.6} metal={lm:.6}");
        let gb_c = &gc.layers[3].o.as_ref().unwrap().b;
        let gb_m = &gm.layers[3].o.as_ref().unwrap().b;
        let max_g = gb_c.iter().zip(gb_m).map(|(a, b)| (a - b).abs()).fold(0.0f64, f64::max);
        assert!(max_g < 1e-4, "grad mismatch max={max_g:.3e}");
    }

    #[test]
    fn metal_mma_real_glimmer_mlp_shape_timing() {
        let mtl = match GlimmerMetal::new() {
            Ok(m) => m,
            Err(e) => {
                eprintln!("skipping Metal test: {e}");
                return;
            }
        };
        // Real Muse Glimmer 1.5 MLP gate_proj shape [19968, 6656] with chunk T=1024.
        let t = 1024;
        let in_dim = 6656;
        let out_dim = 19968;
        let x = vec![0.01f64; t * in_dim];
        let w = vec![half::bf16::from_f32(0.01).to_bits(); out_dim * in_dim];
        // Warmup (uploads weight once)
        let _ = mtl.matmul_t(&x, &w, t, out_dim, in_dim).unwrap();
        let t0 = std::time::Instant::now();
        let y = mtl.matmul_t(&x, &w, t, out_dim, in_dim).unwrap();
        let ms = t0.elapsed().as_secs_f64() * 1000.0;
        eprintln!("BENCH glimmer_bf16_mm_t_mma [T={t}, out={out_dim}, in={in_dim}]: {ms:.1} ms (y[0]={:.4})", y[0]);
        assert!(y[0].is_finite());
    }
}
