// SPDX-License-Identifier: Apache-2.0
//! Native Apple Metal BF16 matmul accelerator for Muse Glimmer 1.5 (`#[cfg(target_os = "macos")]`).
//!
//! Features:
//! - Reuses the crate's existing Objective-C Metal bridge (`mtl_init`, `mtl_buf_alloc`,
//!   `mtl_buf_ptr`, `mtl_dispatch_one`) with zero extra Cargo dependencies.
//! - Persistent GPU-resident BF16 weight cache keyed by `(ptr, len)` — unified memory uploads
//!   each matrix once per tail sit (or once per layer during streaming `glimmer-cache`).
//! - Reusable grow-only `x` / `y` / `dy` / `dx` scratch buffers (zero per-matmul allocation).
//! - Coalesced `simd_sum` BF16 `matmul_t` (one simdgroup per output row reading `W` once across
//!   up to 4 sequence rows simultaneously) and coalesced `matmul_add_dx` (`f32` accumulation).

use std::cell::RefCell;
use std::collections::HashMap;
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

// One simdgroup (32 threads) computes up to 4 rows of y[t_base..t_base+4, o], reading
// W[o, 0..in_dim] ONCE with fully coalesced 32-lane loads and simd_sum reductions.
kernel void glimmer_bf16_mm_t_simd(
    device const float* x [[buffer(0)]],
    device const ushort* w [[buffer(1)]],
    device float* y [[buffer(2)]],
    constant MatmulParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]]
) {
    uint o = tgid.x * 4 + sg_id;
    uint t_base = tgid.y * 4;
    if (o >= p.out_dim || t_base >= p.t) return;

    uint n_rows = min(4u, p.t - t_base);
    device const ushort* wr = w + o * p.in_dim;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    uint c = lane;
    // Unroll across coalesced 32-wide strides.
    for (; c < p.in_dim; c += 32) {
        float wv = bf16_to_f32(wr[c]);
        a0 += x[(t_base + 0) * p.in_dim + c] * wv;
        if (n_rows > 1) a1 += x[(t_base + 1) * p.in_dim + c] * wv;
        if (n_rows > 2) a2 += x[(t_base + 2) * p.in_dim + c] * wv;
        if (n_rows > 3) a3 += x[(t_base + 3) * p.in_dim + c] * wv;
    }

    a0 = simd_sum(a0);
    if (n_rows > 1) a1 = simd_sum(a1);
    if (n_rows > 2) a2 = simd_sum(a2);
    if (n_rows > 3) a3 = simd_sum(a3);

    if (lane == 0) {
        y[(t_base + 0) * p.out_dim + o] = a0;
        if (n_rows > 1) y[(t_base + 1) * p.out_dim + o] = a1;
        if (n_rows > 2) y[(t_base + 2) * p.out_dim + o] = a2;
        if (n_rows > 3) y[(t_base + 3) * p.out_dim + o] = a3;
    }
}

// Coalesced across input column `c`: adjacent threads read adjacent W[o, c] entries.
// Each thread computes up to 4 sequence rows `t_base..t_base+4`, reading W[o, c] once.
kernel void glimmer_bf16_mm_dx(
    device const float* dy [[buffer(0)]],
    device const ushort* w [[buffer(1)]],
    device float* dx [[buffer(2)]],
    constant MatmulParams& p [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint c = gid.x;
    uint t_base = gid.y * 4;
    if (c >= p.in_dim || t_base >= p.t) return;

    uint n_rows = min(4u, p.t - t_base);
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (uint o = 0; o < p.out_dim; ++o) {
        float wv = bf16_to_f32(w[o * p.in_dim + c]);
        a0 += dy[(t_base + 0) * p.out_dim + o] * wv;
        if (n_rows > 1) a1 += dy[(t_base + 1) * p.out_dim + o] * wv;
        if (n_rows > 2) a2 += dy[(t_base + 2) * p.out_dim + o] * wv;
        if (n_rows > 3) a3 += dy[(t_base + 3) * p.out_dim + o] * wv;
    }
    dx[(t_base + 0) * p.in_dim + c] += a0;
    if (n_rows > 1) dx[(t_base + 1) * p.in_dim + c] += a1;
    if (n_rows > 2) dx[(t_base + 2) * p.in_dim + c] += a2;
    if (n_rows > 3) dx[(t_base + 3) * p.in_dim + c] += a3;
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

/// Persistent Apple Metal BF16 matmul handle backed by unified memory.
pub struct GlimmerMetal {
    ctx: *mut MtlCtx,
    fn_mm_t: CString,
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
            fn_mm_t: CString::new("glimmer_bf16_mm_t_simd")?,
            fn_mm_dx: CString::new("glimmer_bf16_mm_dx")?,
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
        // 4 simdgroups (128 threads) per threadgroup; each simdgroup handles 1 output x 4 seq rows.
        let gx = (out_dim as u32).div_ceil(4);
        let gy = (t as u32).div_ceil(4);
        let mut err_buf = vec![0u8; 1024];
        let rc = unsafe {
            mtl_dispatch_one(
                self.ctx,
                self.fn_mm_t.as_ptr(),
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
            bail!("glimmer_bf16_mm_t_simd failed: {msg}");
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
        let tx = 64u32;
        let ty = 1u32;
        let gx = (in_dim as u32).div_ceil(tx);
        let gy = (t as u32).div_ceil(4);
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
                tx,
                ty,
                1,
                err_buf.as_mut_ptr() as *mut c_char,
                err_buf.len(),
            )
        };
        if rc != 0 {
            let msg = unsafe { CStr::from_ptr(err_buf.as_ptr() as *const c_char) }
                .to_string_lossy()
                .into_owned();
            bail!("glimmer_bf16_mm_dx failed: {msg}");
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
    fn metal_bf16_simd_matmul_matches_cpu_and_reuses_weight_cache() {
        let mtl = match GlimmerMetal::new() {
            Ok(m) => m,
            Err(e) => {
                eprintln!("skipping Metal test: {e}");
                return;
            }
        };
        let t = 7; // non-multiple of 4
        let in_dim = 67; // non-multiple of 32
        let out_dim = 29; // non-multiple of 4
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
        assert!(max_err_y < 1e-5, "mm_t_simd max_err={max_err_y}");

        let dy: Vec<f64> = (0..t * out_dim).map(|i| ((i % 7) as f64 - 3.0) * 0.2).collect();
        let mut cpu_dx = vec![0.25f64; t * in_dim];
        let mut mtl_dx = cpu_dx.clone();
        w.matmul_add_dx(&dy, t, &mut cpu_dx);
        mtl.matmul_add_dx(&dy, &w.data, t, out_dim, in_dim, &mut mtl_dx).unwrap();
        // Same weight matrix reused (still 1 cached buffer).
        assert_eq!(mtl.cached_weights(), 1);
        let max_err_dx = cpu_dx
            .iter()
            .zip(&mtl_dx)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f64, f64::max);
        assert!(max_err_dx < 1e-5, "mm_dx max_err={max_err_dx}");

        mtl.clear_weight_cache();
        assert_eq!(mtl.cached_weights(), 0);
    }

    #[test]
    fn metal_end_to_end_tail_loss_and_grads_match_cpu() {
        use crate::glimmer::body::{forward_embed_norm, tail_loss_and_grads_on, GlimmerBackend, GlimmerBody, GlimmerLora, GlimmerLoraTargets};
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
}
