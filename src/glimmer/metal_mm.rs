// SPDX-License-Identifier: Apache-2.0
//! Optional native Apple Metal BF16 matmul accelerator for Muse Glimmer 1.5 (`#[cfg(target_os = "macos")]`).
//!
//! Reuses the crate's existing Objective-C Metal bridge (`mtl_init`, `mtl_buf_alloc`,
//! `mtl_buf_ptr`, `mtl_dispatch_one`) with a tiny self-contained BF16 shader (`y = x @ W^T` and
//! `dx += dy @ W`, `f32` accumulation) — zero edits to existing shaders and zero extra crates.

use std::ffi::{CStr, CString};
use std::os::raw::{c_char, c_void};

use anyhow::{bail, Result};

const GLIMMER_MSL: &str = r#"
#include <metal_stdlib>
using namespace metal;

struct MatmulParams {
    uint t;
    uint out_dim;
    uint in_dim;
};

static inline float bf16_to_f32(ushort bits) {
    return as_type<float>(uint(bits) << 16);
}

// y[i, o] = sum_c x[i, c] * W[o, c], W is BF16 [out_dim, in_dim]
kernel void glimmer_bf16_mm_t(
    device const float* x [[buffer(0)]],
    device const ushort* w [[buffer(1)]],
    device float* y [[buffer(2)]],
    constant MatmulParams& p [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint o = gid.x;
    uint i = gid.y;
    if (o >= p.out_dim || i >= p.t) return;
    device const float* xr = x + i * p.in_dim;
    device const ushort* wr = w + o * p.in_dim;
    float acc = 0.0f;
    uint c = 0;
    for (; c + 3 < p.in_dim; c += 4) {
        acc += xr[c]     * bf16_to_f32(wr[c]);
        acc += xr[c + 1] * bf16_to_f32(wr[c + 1]);
        acc += xr[c + 2] * bf16_to_f32(wr[c + 2]);
        acc += xr[c + 3] * bf16_to_f32(wr[c + 3]);
    }
    for (; c < p.in_dim; ++c) {
        acc += xr[c] * bf16_to_f32(wr[c]);
    }
    y[i * p.out_dim + o] = acc;
}

// dx[i, c] += sum_o dy[i, o] * W[o, c], W is BF16 [out_dim, in_dim]
kernel void glimmer_bf16_mm_dx(
    device const float* dy [[buffer(0)]],
    device const ushort* w [[buffer(1)]],
    device float* dx [[buffer(2)]],
    constant MatmulParams& p [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint c = gid.x;
    uint i = gid.y;
    if (c >= p.in_dim || i >= p.t) return;
    device const float* dyr = dy + i * p.out_dim;
    float acc = 0.0f;
    for (uint o = 0; o < p.out_dim; ++o) {
        acc += dyr[o] * bf16_to_f32(w[o * p.in_dim + c]);
    }
    dx[i * p.in_dim + c] += acc;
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

/// Lightweight Apple Metal BF16 matmul handle backed by unified memory.
pub struct GlimmerMetal {
    ctx: *mut MtlCtx,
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
        Ok(Self { ctx })
    }

    /// Compute `y = x @ W^T` where `x` is `[t, in_dim]`, `w_bf16` is `[out_dim, in_dim]`.
    pub fn matmul_t(&self, x: &[f64], w_bf16: &[u16], t: usize, out_dim: usize, in_dim: usize) -> Result<Vec<f64>> {
        let x_f32: Vec<f32> = x.iter().map(|&v| v as f32).collect();
        let bx = unsafe { mtl_buf_alloc(self.ctx, x_f32.len() * 4) };
        let bw = unsafe { mtl_buf_alloc(self.ctx, w_bf16.len() * 2) };
        let by = unsafe { mtl_buf_alloc(self.ctx, t * out_dim * 4) };
        if bx.is_null() || bw.is_null() || by.is_null() {
            unsafe {
                if !bx.is_null() { mtl_buf_free(bx); }
                if !bw.is_null() { mtl_buf_free(bw); }
                if !by.is_null() { mtl_buf_free(by); }
            }
            bail!("GlimmerMetal buffer allocation failed");
        }
        unsafe {
            std::ptr::copy_nonoverlapping(x_f32.as_ptr(), mtl_buf_ptr(bx) as *mut f32, x_f32.len());
            std::ptr::copy_nonoverlapping(w_bf16.as_ptr(), mtl_buf_ptr(bw) as *mut u16, w_bf16.len());
        }
        let fn_name = CString::new("glimmer_bf16_mm_t")?;
        let bufs = [bx, bw, by];
        let params = MatmulParams {
            t: t as u32,
            out_dim: out_dim as u32,
            in_dim: in_dim as u32,
        };
        let tx = 16u32;
        let ty = 16u32;
        let gx = (out_dim as u32).div_ceil(tx);
        let gy = (t as u32).div_ceil(ty);
        let mut err_buf = vec![0u8; 1024];
        let rc = unsafe {
            mtl_dispatch_one(
                self.ctx,
                fn_name.as_ptr(),
                bufs.as_ptr(),
                3,
                &params as *const _ as *const c_void,
                std::mem::size_of::<MatmulParams>() as u32,
                gx,
                gy,
                1,
                tx,
                ty,
                1,
                err_buf.as_mut_ptr() as *mut c_char,
                err_buf.len(),
            )
        };
        let out = if rc == 0 {
            let ptr = unsafe { mtl_buf_ptr(by) } as *const f32;
            let slice = unsafe { std::slice::from_raw_parts(ptr, t * out_dim) };
            Ok(slice.iter().map(|&v| v as f64).collect())
        } else {
            let msg = unsafe { CStr::from_ptr(err_buf.as_ptr() as *const c_char) }
                .to_string_lossy()
                .into_owned();
            Err(anyhow::anyhow!("glimmer_bf16_mm_t failed: {msg}"))
        };
        unsafe {
            mtl_buf_free(bx);
            mtl_buf_free(bw);
            mtl_buf_free(by);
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
        let dy_f32: Vec<f32> = dy.iter().map(|&v| v as f32).collect();
        let dx_f32: Vec<f32> = dx.iter().map(|&v| v as f32).collect();
        let bdy = unsafe { mtl_buf_alloc(self.ctx, dy_f32.len() * 4) };
        let bw = unsafe { mtl_buf_alloc(self.ctx, w_bf16.len() * 2) };
        let bdx = unsafe { mtl_buf_alloc(self.ctx, dx_f32.len() * 4) };
        if bdy.is_null() || bw.is_null() || bdx.is_null() {
            unsafe {
                if !bdy.is_null() { mtl_buf_free(bdy); }
                if !bw.is_null() { mtl_buf_free(bw); }
                if !bdx.is_null() { mtl_buf_free(bdx); }
            }
            bail!("GlimmerMetal buffer allocation failed");
        }
        unsafe {
            std::ptr::copy_nonoverlapping(dy_f32.as_ptr(), mtl_buf_ptr(bdy) as *mut f32, dy_f32.len());
            std::ptr::copy_nonoverlapping(w_bf16.as_ptr(), mtl_buf_ptr(bw) as *mut u16, w_bf16.len());
            std::ptr::copy_nonoverlapping(dx_f32.as_ptr(), mtl_buf_ptr(bdx) as *mut f32, dx_f32.len());
        }
        let fn_name = CString::new("glimmer_bf16_mm_dx")?;
        let bufs = [bdy, bw, bdx];
        let params = MatmulParams {
            t: t as u32,
            out_dim: out_dim as u32,
            in_dim: in_dim as u32,
        };
        let tx = 16u32;
        let ty = 16u32;
        let gx = (in_dim as u32).div_ceil(tx);
        let gy = (t as u32).div_ceil(ty);
        let mut err_buf = vec![0u8; 1024];
        let rc = unsafe {
            mtl_dispatch_one(
                self.ctx,
                fn_name.as_ptr(),
                bufs.as_ptr(),
                3,
                &params as *const _ as *const c_void,
                std::mem::size_of::<MatmulParams>() as u32,
                gx,
                gy,
                1,
                tx,
                ty,
                1,
                err_buf.as_mut_ptr() as *mut c_char,
                err_buf.len(),
            )
        };
        let res = if rc == 0 {
            let ptr = unsafe { mtl_buf_ptr(bdx) } as *const f32;
            let slice = unsafe { std::slice::from_raw_parts(ptr, dx.len()) };
            for (d, &s) in dx.iter_mut().zip(slice) {
                *d = s as f64;
            }
            Ok(())
        } else {
            let msg = unsafe { CStr::from_ptr(err_buf.as_ptr() as *const c_char) }
                .to_string_lossy()
                .into_owned();
            Err(anyhow::anyhow!("glimmer_bf16_mm_dx failed: {msg}"))
        };
        unsafe {
            mtl_buf_free(bdy);
            mtl_buf_free(bw);
            mtl_buf_free(bdx);
        }
        res
    }
}

impl Drop for GlimmerMetal {
    fn drop(&mut self) {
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
    fn metal_bf16_matmul_matches_cpu_reference() {
        let mtl = match GlimmerMetal::new() {
            Ok(m) => m,
            Err(e) => {
                eprintln!("skipping Metal test: {e}");
                return;
            }
        };
        let t = 5;
        let in_dim = 33; // odd dim to verify tail loop
        let out_dim = 17;
        let x: Vec<f64> = (0..t * in_dim).map(|i| ((i % 13) as f64 - 6.0) * 0.1).collect();
        let w_f32: Vec<f32> = (0..out_dim * in_dim).map(|i| ((i % 11) as f32 - 5.0) * 0.05).collect();
        let w = Bf16Mat::from_f32(out_dim, in_dim, &w_f32);

        let cpu_y = w.matmul_t(&x, t);
        let mtl_y = mtl.matmul_t(&x, &w.data, t, out_dim, in_dim).unwrap();
        let max_err_y = cpu_y
            .iter()
            .zip(&mtl_y)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f64, f64::max);
        assert!(max_err_y < 1e-5, "mm_t max_err={max_err_y}");

        let dy: Vec<f64> = (0..t * out_dim).map(|i| ((i % 7) as f64 - 3.0) * 0.2).collect();
        let mut cpu_dx = vec![0.25f64; t * in_dim];
        let mut mtl_dx = cpu_dx.clone();
        w.matmul_add_dx(&dy, t, &mut cpu_dx);
        mtl.matmul_add_dx(&dy, &w.data, t, out_dim, in_dim, &mut mtl_dx).unwrap();
        let max_err_dx = cpu_dx
            .iter()
            .zip(&mtl_dx)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f64, f64::max);
        assert!(max_err_dx < 1e-5, "mm_dx max_err={max_err_dx}");
    }
}
