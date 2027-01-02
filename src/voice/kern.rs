// SPDX-License-Identifier: Apache-2.0
//! The arithmetic under the voice: one matrix product (weights in BF16, Q8_0 or F32, everything that moves in F32), and the
//! few row-wise functions around it. Every linear layer, convolution and transposed convolution of the voice is this one
//! product over a gathered window, so there is one kernel to prove and one to make faster.

use std::sync::Arc;

use memmap2::Mmap;

use super::pool::{pool, Out};

/// Time steps a product takes at once.
const T_BLOCK: usize = 32;

/// A matrix `rows x cols`, row-major.
#[derive(Clone)]
pub struct Mat {
    pub rows: usize,
    pub cols: usize,
    data: Data,
}

#[derive(Clone)]
enum Data {
    F32(Arc<Vec<f32>>),
    /// BF16 read where it lies in the mapped weight file.
    Bf16 { map: Arc<Mmap>, start: usize },
    /// Q8_0 read where it lies: 32 signed bytes under one F16 scale, 34 bytes a block.
    Q8 { map: Arc<Mmap>, start: usize },
}

const Q8_VALUES: usize = 32;
const Q8_BYTES: usize = 34;

impl Mat {
    pub fn from_f32(rows: usize, cols: usize, v: Vec<f32>) -> Mat {
        assert_eq!(v.len(), rows * cols, "voice: a {rows}x{cols} matrix");
        Mat { rows, cols, data: Data::F32(Arc::new(v)) }
    }

    /// A view of BF16 values at `start` in a mapped file. `None` when they lie off a two-byte boundary or past its end.
    pub fn from_bf16(rows: usize, cols: usize, map: Arc<Mmap>, start: usize) -> Option<Mat> {
        let end = start.checked_add(rows.checked_mul(cols)?.checked_mul(2)?)?;
        let ok = end <= map.len() && (map.as_ptr() as usize + start).is_multiple_of(2) && cfg!(target_endian = "little");
        ok.then_some(Mat { rows, cols, data: Data::Bf16 { map, start } })
    }

    /// A view of Q8_0 rows at `start` in a mapped file; `None` when a row is not whole blocks or runs past its end.
    pub fn from_q8(rows: usize, cols: usize, map: Arc<Mmap>, start: usize) -> Option<Mat> {
        let bytes = rows.checked_mul(cols / Q8_VALUES)?.checked_mul(Q8_BYTES)?;
        let ok = cols.is_multiple_of(Q8_VALUES) && start.checked_add(bytes)? <= map.len();
        ok.then_some(Mat { rows, cols, data: Data::Q8 { map, start } })
    }

    fn q8_row<'a>(&self, map: &'a Mmap, start: usize, r: usize) -> &'a [u8] {
        let row = self.cols / Q8_VALUES * Q8_BYTES;
        &map[start + r * row..][..row]
    }

    fn bf16(map: &Mmap, start: usize, n: usize) -> &[u16] {
        // SAFETY: `from_bf16` checked the span and its alignment, and the map is read-only for its whole life.
        unsafe { std::slice::from_raw_parts(map.as_ptr().add(start) as *const u16, n) }
    }

    /// Row `r` in F32.
    pub fn row(&self, r: usize) -> Vec<f32> {
        let mut out = vec![0.0; self.cols];
        self.add_row(r, &mut out);
        out
    }

    /// Adds row `r` onto `out` (an embedding looked up and summed).
    pub fn add_row(&self, r: usize, out: &mut [f32]) {
        assert!(r < self.rows && out.len() == self.cols, "voice: row {r} of {}", self.rows);
        match &self.data {
            Data::F32(v) => out.iter_mut().zip(&v[r * self.cols..][..self.cols]).for_each(|(o, x)| *o += x),
            Data::Bf16 { map, start } => {
                let w = &Self::bf16(map, *start, self.rows * self.cols)[r * self.cols..][..self.cols];
                out.iter_mut().zip(w).for_each(|(o, &x)| *o += bf(x));
            }
            Data::Q8 { map, start } => {
                let blocks = self.q8_row(map, *start, r).chunks_exact(Q8_BYTES);
                for (o, b) in out.chunks_exact_mut(Q8_VALUES).zip(blocks) {
                    let d = q8_scale(b);
                    o.iter_mut().zip(&b[2..]).for_each(|(o, &q)| *o += d * (q as i8) as f32);
                }
            }
        }
    }

    /// `out[v * stride + r - r0] = row r . x[v]` for the rows `r0..r1` and the `n` vectors of `x`.
    ///
    /// # Safety
    /// `out` must hold every value written, and no other thread may touch them.
    unsafe fn rows_dot(&self, r0: usize, r1: usize, x: &[f32], n: usize, out: *mut f32, stride: usize) {
        assert!(x.len() == n * self.cols && r1 <= self.rows);
        unsafe {
            match &self.data {
                Data::F32(v) => dots(&v[r0 * self.cols..r1 * self.cols], self.cols, x, n, out, stride),
                Data::Bf16 { map, start } => {
                    let w = &Self::bf16(map, *start, self.rows * self.cols)[r0 * self.cols..r1 * self.cols];
                    dots(w, self.cols, x, n, out, stride)
                }
                Data::Q8 { map, start } => {
                    for r in r0..r1 {
                        let row = self.q8_row(map, *start, r);
                        for (v, x) in x.chunks_exact(self.cols).enumerate() {
                            *out.add(v * stride + r - r0) = dot_q8(row, x);
                        }
                    }
                }
            }
        }
    }

    /// `y[t] = W x[t]` for the `t` rows of `x`.
    pub fn mul(&self, x: &[f32], y: &mut Vec<f32>) {
        let t = x.len() / self.cols;
        assert_eq!(x.len(), t * self.cols, "voice: {} values into {} columns", x.len(), self.cols);
        if gpu::mul(self, x, t, y) {
            return;
        }
        y.clear();
        y.resize(t * self.rows, 0.0);
        self.mul_windows(t, y, |t0, n, _| Some(&x[t0 * self.cols..][..n * self.cols]));
    }

    /// The same product where the input rows of a block are made on demand: `window(t0, n, scratch)` answers the rows
    /// `t0..t0 + n` where they already lie together, or gathers them into `scratch` and answers `None`. This is every
    /// convolution.
    pub fn mul_windows<'a, F>(&self, t: usize, y: &mut [f32], window: F)
    where
        F: Fn(usize, usize, &mut Vec<f32>) -> Option<&'a [f32]> + Sync,
    {
        assert_eq!(y.len(), t * self.rows);
        if t == 0 {
            return;
        }
        let p = pool();
        let t_blocks = t.div_ceil(T_BLOCK);
        // With few time blocks the rows are split too, four to a kernel; a split too fine costs more than it saves.
        let want = if t_blocks >= 2 * p.threads() { 1 } else { (3 * p.threads()).div_ceil(t_blocks) };
        let fair = (self.rows * self.cols * t.min(T_BLOCK) / 16_384).max(1);
        let r_block = self.rows.div_ceil(want.min(fair)).next_multiple_of(4);
        let r_blocks = self.rows.div_ceil(r_block);
        let out = Out::new(y);
        p.run(t_blocks * r_blocks, &|task| {
            let (tb, rb) = (task / r_blocks, task % r_blocks);
            let (t0, r0) = (tb * T_BLOCK, rb * r_block);
            let (n, r1) = (T_BLOCK.min(t - t0), (r0 + r_block).min(self.rows));
            SCRATCH.with_borrow_mut(|s| {
                let x = window(t0, n, s).unwrap_or(s);
                // SAFETY: each task writes its own rows of its own time steps.
                unsafe { self.rows_dot(r0, r1, x, n, out.at(t0 * self.rows + r0), self.rows) };
            });
        });
    }
}

impl Mat {
    /// The product's way back: `dx[t] = sum_r dy[t][r] * row r`, what a change in each output asks of the input.
    pub fn back(&self, dy: &[f32], dx: &mut Vec<f32>) {
        let t = dy.len() / self.rows;
        assert_eq!(dy.len(), t * self.rows, "voice: {} values back through {} rows", dy.len(), self.rows);
        if gpu::back(self, dy, t, dx) {
            return;
        }
        dx.clear();
        dx.resize(t * self.cols, 0.0);
        let steps = t.div_ceil(3 * pool().threads()).max(1);
        let out = Out::new(dx);
        pool().run(t.div_ceil(steps), &|b| {
            let steps = b * steps..((b + 1) * steps).min(t);
            // SAFETY: each task holds its own steps.
            let dx = unsafe { out.span(steps.start * self.cols, steps.len() * self.cols) };
            let dy = &dy[steps.start * self.rows..steps.end * self.rows];
            match &self.data {
                Data::F32(w) => back(w, self.cols, dy, dx),
                Data::Bf16 { map, start } => back(Self::bf16(map, *start, self.rows * self.cols), self.cols, dy, dx),
                Data::Q8 { .. } => {
                    for (dy, dx) in dy.chunks_exact(self.rows).zip(dx.chunks_exact_mut(self.cols)) {
                        for (r, a) in dy.iter().enumerate() {
                            dx.iter_mut().zip(self.row(r)).for_each(|(d, w)| *d += a * w);
                        }
                    }
                }
            }
        });
    }
}

/// Four rows at a time onto every step they touch.
fn back<W: Weight>(w: &[W], cols: usize, dy: &[f32], dx: &mut [f32]) {
    let rows = w.len() / cols;
    for r in (0..rows).step_by(4) {
        let n = 4.min(rows - r);
        let w: [&[W]; 4] = std::array::from_fn(|i| &w[(r + i.min(n - 1)) * cols..][..cols]);
        for (dy, dx) in dy.chunks_exact(rows).zip(dx.chunks_exact_mut(cols)) {
            let a: [f32; 4] = std::array::from_fn(|i| if i < n { dy[r + i] } else { 0.0 });
            for (j, d) in dx.iter_mut().enumerate() {
                *d += a[0] * w[0][j].one() + a[1] * w[1][j].one() + a[2] * w[2][j].one() + a[3] * w[3][j].one();
            }
        }
    }
}

/// Training's large products on an Apple GPU, when it is asked for. Speaking stays on the CPU, where a seed means the same
/// bytes every time and a single step is not worth the journey.
pub mod gpu {
    #[cfg(target_os = "macos")]
    mod on {
        use std::sync::{Arc, Mutex, OnceLock};

        use memmap2::Mmap;

        use super::super::{Data, Mat};
        use crate::glimmer::metal_mm::GlimmerMetal;

        /// The handle knows its weights by their address alone, so every file whose weights it holds is kept mapped beside
        /// it: another file could otherwise come to stand at the same address and be answered with the old one's weights.
        struct Held {
            metal: GlimmerMetal,
            files: Vec<Arc<Mmap>>,
        }
        // SAFETY: the handle is only ever reached through the mutex, one thread at a time.
        unsafe impl Send for Held {}

        static GPU: OnceLock<Mutex<Held>> = OnceLock::new();
        /// Fewer steps than this are not worth the journey.
        const LEAST: usize = 16;

        pub fn start() -> anyhow::Result<()> {
            let g = GlimmerMetal::new()?;
            let _ = GPU.set(Mutex::new(Held { metal: g, files: Vec::new() }));
            Ok(())
        }

        fn with(m: &Mat, t: usize, f: impl FnOnce(&GlimmerMetal, &[u16]) -> anyhow::Result<()>) -> bool {
            let (Some(g), Data::Bf16 { map, start }) = (GPU.get(), &m.data) else { return false };
            if t < LEAST {
                return false;
            }
            // A call that fell may have left the handle half used; the CPU answers from then on.
            let Ok(mut g) = g.lock() else { return false };
            if !g.files.iter().any(|f| Arc::ptr_eq(f, map)) {
                g.files.push(map.clone());
            }
            f(&g.metal, Mat::bf16(map, *start, m.rows * m.cols)).is_ok()
        }

        pub fn mul(m: &Mat, x: &[f32], t: usize, y: &mut Vec<f32>) -> bool {
            with(m, t, |g, w| {
                let x: Vec<f64> = x.iter().map(|v| *v as f64).collect();
                let out = g.matmul_t(&x, w, t, m.rows, m.cols)?;
                y.clear();
                y.extend(out.iter().map(|v| *v as f32));
                Ok(())
            })
        }

        pub fn back(m: &Mat, dy: &[f32], t: usize, dx: &mut Vec<f32>) -> bool {
            with(m, t, |g, w| {
                let dy: Vec<f64> = dy.iter().map(|v| *v as f64).collect();
                let mut out = vec![0.0; t * m.cols];
                g.matmul_add_dx(&dy, w, t, m.rows, m.cols, &mut out)?;
                dx.clear();
                dx.extend(out.iter().map(|v| *v as f32));
                Ok(())
            })
        }
    }

    #[cfg(not(target_os = "macos"))]
    mod on {
        use super::super::Mat;

        pub fn start() -> anyhow::Result<()> {
            anyhow::bail!("voice: training on a GPU is for Apple machines; leave it off here")
        }

        pub fn mul(_: &Mat, _: &[f32], _: usize, _: &mut Vec<f32>) -> bool {
            false
        }

        pub fn back(_: &Mat, _: &[f32], _: usize, _: &mut Vec<f32>) -> bool {
            false
        }
    }

    pub use on::start;
    pub(super) use on::{back, mul};
}

thread_local! {
    static SCRATCH: std::cell::RefCell<Vec<f32>> = const { std::cell::RefCell::new(Vec::new()) };
}

#[inline(always)]
pub fn bf(x: u16) -> f32 {
    f32::from_bits((x as u32) << 16)
}

/// A Q8_0 block's scale: an F16 whose exponent is moved into an F32's by one product (it is never infinite).
#[inline(always)]
fn q8_scale(block: &[u8]) -> f32 {
    let h = u16::from_le_bytes([block[0], block[1]]) as u32;
    f32::from_bits((h & 0x7fff) << 13) * f32::from_bits(0x7780_0000) * if h & 0x8000 == 0 { 1.0 } else { -1.0 }
}

/// One Q8_0 row against one vector.
#[cfg(target_arch = "aarch64")]
fn dot_q8(row: &[u8], x: &[f32]) -> f32 {
    use std::arch::aarch64::*;
    // SAFETY: each block is 34 bytes and its part of `x` 32 values, by the chunks.
    unsafe {
        let mut sum = [vdupq_n_f32(0.0); 4];
        for (b, x) in row.chunks_exact(Q8_BYTES).zip(x.chunks_exact(Q8_VALUES)) {
            let mut part = [vdupq_n_f32(0.0); 4];
            for half in 0..2 {
                let q = vld1q_s8(b.as_ptr().add(2 + 16 * half) as *const i8);
                let (lo, hi) = (vmovl_s8(vget_low_s8(q)), vmovl_high_s8(q));
                let q = [vmovl_s16(vget_low_s16(lo)), vmovl_high_s16(lo), vmovl_s16(vget_low_s16(hi)), vmovl_high_s16(hi)];
                for (i, q) in q.into_iter().enumerate() {
                    part[i] = vfmaq_f32(part[i], vcvtq_f32_s32(q), vld1q_f32(x.as_ptr().add(16 * half + 4 * i)));
                }
            }
            let d = q8_scale(b);
            for (s, p) in sum.iter_mut().zip(part) {
                *s = vfmaq_n_f32(*s, p, d);
            }
        }
        vaddvq_f32(vaddq_f32(vaddq_f32(sum[0], sum[1]), vaddq_f32(sum[2], sum[3])))
    }
}

#[cfg(not(target_arch = "aarch64"))]
fn dot_q8(row: &[u8], x: &[f32]) -> f32 {
    let block = |(b, x): (&[u8], &[f32])| {
        q8_scale(b) * b[2..].iter().zip(x).map(|(&q, x)| (q as i8) as f32 * x).sum::<f32>()
    };
    row.chunks_exact(Q8_BYTES).zip(x.chunks_exact(Q8_VALUES)).map(block).sum()
}

/// A weight as it is stored, read four at a time.
trait Weight: Copy + Sync {
    fn one(self) -> f32;
    #[cfg(target_arch = "aarch64")]
    unsafe fn four(p: *const Self) -> std::arch::aarch64::float32x4_t;
}

impl Weight for f32 {
    #[inline(always)]
    fn one(self) -> f32 {
        self
    }
    #[cfg(target_arch = "aarch64")]
    #[inline(always)]
    unsafe fn four(p: *const f32) -> std::arch::aarch64::float32x4_t {
        unsafe { std::arch::aarch64::vld1q_f32(p) }
    }
}

impl Weight for u16 {
    #[inline(always)]
    fn one(self) -> f32 {
        bf(self)
    }
    #[cfg(target_arch = "aarch64")]
    #[inline(always)]
    unsafe fn four(p: *const u16) -> std::arch::aarch64::float32x4_t {
        use std::arch::aarch64::*;
        unsafe { vreinterpretq_f32_u32(vshll_n_u16::<16>(vld1_u16(p))) }
    }
}

/// Every row of `w` against every one of the `n` vectors of `x`.
///
/// Each answer is summed the same way whatever stands beside it: sixteen running sums along the row, in order. So a step
/// taken alone, in a crowd, in a chunk or on another number of threads gives the same bits, and a seed gives the same
/// speech however busy the voice is.
///
/// # Safety
/// `out[v * stride + r]` must be writable for every `v < n` and row `r`, by this thread alone.
unsafe fn dots<W: Weight>(w: &[W], cols: usize, x: &[f32], n: usize, out: *mut f32, stride: usize) {
    let rows = w.len() / cols;
    let (w, x) = (w.as_ptr(), x.as_ptr());
    // SAFETY: each tile stays inside `rows`, `n` and `cols`; the caller vouches for `out`.
    unsafe {
        let (crowd, fours) = (n / 4 * 4, rows / 4 * 4);
        for v in (0..crowd).step_by(4) {
            let (x, out) = (x.add(v * cols), out.add(v * stride));
            for r in (0..fours).step_by(4) {
                block(w.add(r * cols), cols, x, out.add(r), stride);
            }
            for r in fours..rows {
                tile::<W, 1, 4>(w.add(r * cols), cols, x, out.add(r), stride);
            }
        }
        for v in crowd..n {
            let (x, out) = (x.add(v * cols), out.add(v * stride));
            for r in (0..fours).step_by(4) {
                tile::<W, 4, 1>(w.add(r * cols), cols, x, out.add(r), stride);
            }
            for r in fours..rows {
                tile::<W, 1, 1>(w.add(r * cols), cols, x, out.add(r), stride);
            }
        }
    }
}

/// Four rows against four vectors. Their sixty-four running sums are more than the registers hold, so a quarter of them
/// is carried at a time over a stretch of columns; each still takes its own values in order.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn block<W: Weight>(w: *const W, cols: usize, x: *const f32, out: *mut f32, stride: usize) {
    use std::arch::aarch64::*;
    const STRETCH: usize = 512;
    unsafe {
        let mut a = [[[vdupq_n_f32(0.0); 4]; 4]; 4];
        let whole = cols / 16 * 16;
        for from in (0..whole).step_by(STRETCH) {
            let to = (from + STRETCH).min(whole);
            for (g, a) in a.iter_mut().enumerate() {
                let mut s = *a;
                let mut j = from + 4 * g;
                while j < to {
                    let xs: [float32x4_t; 4] = std::array::from_fn(|v| vld1q_f32(x.add(v * cols + j)));
                    for (r, s) in s.iter_mut().enumerate() {
                        let w = W::four(w.add(r * cols + j));
                        s[0] = vfmaq_f32(s[0], w, xs[0]);
                        s[1] = vfmaq_f32(s[1], w, xs[1]);
                        s[2] = vfmaq_f32(s[2], w, xs[2]);
                        s[3] = vfmaq_f32(s[3], w, xs[3]);
                    }
                    j += 16;
                }
                *a = s;
            }
        }
        for r in 0..4 {
            for v in 0..4 {
                let mut s = vaddvq_f32(vaddq_f32(vaddq_f32(a[0][r][v], a[1][r][v]), vaddq_f32(a[2][r][v], a[3][r][v])));
                for k in whole..cols {
                    s += (*w.add(r * cols + k)).one() * *x.add(v * cols + k);
                }
                *out.add(v * stride + r) = s;
            }
        }
    }
}

#[cfg(not(target_arch = "aarch64"))]
#[inline(always)]
unsafe fn block<W: Weight>(w: *const W, cols: usize, x: *const f32, out: *mut f32, stride: usize) {
    unsafe { (0..4).for_each(|r| tile::<W, 1, 4>(w.add(r * cols), cols, x, out.add(r), stride)) }
}

/// `R` rows against `V` vectors, no more than four pairs: sixteen registers of sums.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn tile<W: Weight, const R: usize, const V: usize>(w: *const W, cols: usize, x: *const f32, out: *mut f32, stride: usize) {
    use std::arch::aarch64::*;
    unsafe {
        let mut a = [[[vdupq_n_f32(0.0); 4]; V]; R];
        let mut j = 0;
        while j + 16 <= cols {
            for (r, a) in a.iter_mut().enumerate() {
                let w = w.add(r * cols + j);
                let w = [W::four(w), W::four(w.add(4)), W::four(w.add(8)), W::four(w.add(12))];
                for (v, a) in a.iter_mut().enumerate() {
                    let x = x.add(v * cols + j);
                    a[0] = vfmaq_f32(a[0], w[0], vld1q_f32(x));
                    a[1] = vfmaq_f32(a[1], w[1], vld1q_f32(x.add(4)));
                    a[2] = vfmaq_f32(a[2], w[2], vld1q_f32(x.add(8)));
                    a[3] = vfmaq_f32(a[3], w[3], vld1q_f32(x.add(12)));
                }
            }
            j += 16;
        }
        for (r, a) in a.iter().enumerate() {
            for (v, a) in a.iter().enumerate() {
                let mut s = vaddvq_f32(vaddq_f32(vaddq_f32(a[0], a[1]), vaddq_f32(a[2], a[3])));
                for k in j..cols {
                    s += (*w.add(r * cols + k)).one() * *x.add(v * cols + k);
                }
                *out.add(v * stride + r) = s;
            }
        }
    }
}

#[cfg(not(target_arch = "aarch64"))]
#[inline(always)]
unsafe fn tile<W: Weight, const R: usize, const V: usize>(w: *const W, cols: usize, x: *const f32, out: *mut f32, stride: usize) {
    unsafe {
        for r in 0..R {
            let w = std::slice::from_raw_parts(w.add(r * cols), cols);
            for v in 0..V {
                let x = std::slice::from_raw_parts(x.add(v * cols), cols);
                let mut a = [0f32; 16];
                let (wc, xc) = (w.chunks_exact(16), x.chunks_exact(16));
                let (wt, xt) = (wc.remainder(), xc.remainder());
                for (w, x) in wc.zip(xc) {
                    for i in 0..16 {
                        a[i] += w[i].one() * x[i];
                    }
                }
                *out.add(v * stride + r) = wt.iter().zip(xt).fold(a.iter().sum(), |s, (w, x)| s + w.one() * x);
            }
        }
    }
}

/// `out[i] = rows[i] . x` over the plain F32 rows of a cache.
pub fn rows_by(rows: &[f32], x: &[f32], out: &mut [f32]) {
    assert!(rows.len() >= out.len() * x.len());
    // SAFETY: `out` holds one value a row and is ours alone.
    unsafe { dots(&rows[..out.len() * x.len()], x.len(), x, 1, out.as_mut_ptr(), 0) }
}

/// `out += sum_i p[i] * rows[i]`, four rows at a time.
pub fn add_scaled_rows(rows: &[f32], p: &[f32], out: &mut [f32]) {
    let d = out.len();
    let mut i = 0;
    while i + 4 <= p.len() {
        let (r0, rest) = rows[i * d..(i + 4) * d].split_at(d);
        let (r1, rest) = rest.split_at(d);
        let (r2, r3) = rest.split_at(d);
        for (j, o) in out.iter_mut().enumerate() {
            *o += p[i] * r0[j] + p[i + 1] * r1[j] + p[i + 2] * r2[j] + p[i + 3] * r3[j];
        }
        i += 4;
    }
    for i in i..p.len() {
        out.iter_mut().zip(&rows[i * d..][..d]).for_each(|(o, r)| *o += p[i] * r);
    }
}

pub fn softmax(x: &mut [f32]) {
    let top = x.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0f32;
    for v in x.iter_mut() {
        *v = (*v - top).exp();
        sum += *v;
    }
    x.iter_mut().for_each(|v| *v /= sum);
}

/// RMSNorm over each row of `w.len()` values, in place.
pub fn rms_norm(x: &mut [f32], w: &[f32], eps: f32) {
    for row in x.chunks_exact_mut(w.len()) {
        let scale = 1.0 / (row.iter().map(|v| v * v).sum::<f32>() / w.len() as f32 + eps).sqrt();
        row.iter_mut().zip(w).for_each(|(v, w)| *v *= scale * w);
    }
}

/// LayerNorm over each row, in place.
pub fn layer_norm(x: &mut [f32], w: &[f32], b: &[f32], eps: f32) {
    let d = w.len() as f32;
    for row in x.chunks_exact_mut(w.len()) {
        let mean = row.iter().sum::<f32>() / d;
        let var = row.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / d;
        let scale = 1.0 / (var + eps).sqrt();
        for ((v, w), b) in row.iter_mut().zip(w).zip(b) {
            *v = (*v - mean) * scale * w + b;
        }
    }
}

pub fn add_bias(x: &mut [f32], b: &[f32]) {
    if !b.is_empty() {
        x.chunks_exact_mut(b.len()).for_each(|r| r.iter_mut().zip(b).for_each(|(v, b)| *v += b));
    }
}

pub fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

pub fn elu(x: f32) -> f32 {
    if x > 0.0 { x } else { x.exp_m1() }
}

/// GELU by the error function itself, as the codec was trained with.
pub fn gelu(x: f32) -> f32 {
    0.5 * x * (1.0 + crate::cpu::kernels::erf(x as f64 / std::f64::consts::SQRT_2) as f32)
}

/// Applies `f` to every row of `cols` values across the pool.
pub fn par_rows(x: &mut [f32], cols: usize, f: impl Fn(&mut [f32]) + Sync) {
    let rows = x.len() / cols;
    let block = (rows / (4 * pool().threads())).max(4_096 / cols).max(1);
    let out = Out::new(x);
    pool().run(rows.div_ceil(block), &|b| {
        for r in b * block..((b + 1) * block).min(rows) {
            // SAFETY: each task holds its own rows.
            f(unsafe { out.span(r * cols, cols) });
        }
    });
}

/// `sin(x)^2`, written so the compiler can take it many at a time: the angle is folded into half a period, where the
/// sine's series to the eleventh power is exact to the last bits of an f32.
#[inline(always)]
pub fn sin_sq(x: f32) -> f32 {
    let t = x * std::f32::consts::FRAC_1_PI;
    let r = (t - t.round_ties_even()) * std::f32::consts::PI;
    let z = r * r;
    let s = r
        * (1.0
            + z * (-1.0 / 6.0
                + z * (1.0 / 120.0 + z * (-1.0 / 5_040.0 + z * (1.0 / 362_880.0 - z * (1.0 / 39_916_800.0))))));
    s * s
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A fixed, uneven spread of values: no random source, the same on every build.
    fn vals(n: usize, k: u32) -> Vec<f32> {
        (0..n as u32).map(|i| ((i.wrapping_mul(2_654_435_761).wrapping_add(k) >> 8) as f32 / 8_388_608.0 - 1.0) * 1.5).collect()
    }

    fn plain(w: &[f32], x: &[f32], rows: usize, cols: usize) -> Vec<f64> {
        let dot = |r: &[f32], x: &[f32]| r.iter().zip(x).map(|(a, b)| *a as f64 * *b as f64).sum();
        x.chunks_exact(cols).flat_map(|x| (0..rows).map(move |r| dot(&w[r * cols..][..cols], x))).collect()
    }

    #[test]
    fn the_product_is_the_plain_sum_at_every_shape() {
        for (rows, cols, t) in [(1, 1, 1), (3, 5, 2), (7, 33, 1), (64, 48, 5), (37, 130, 70), (256, 17, 33), (4, 16, 4)] {
            let (w, x) = (vals(rows * cols, 7), vals(t * cols, 99));
            let want = plain(&w, &x, rows, cols);
            let mut y = Vec::new();
            Mat::from_f32(rows, cols, w).mul(&x, &mut y);
            for (i, (a, b)) in y.iter().zip(&want).enumerate() {
                assert!((*a as f64 - b).abs() < 1e-4, "{rows}x{cols} t{t} at {i}: {a} against {b}");
            }
        }
    }

    #[test]
    fn a_step_in_a_crowd_gives_the_bits_it_gives_alone() {
        let (rows, cols) = (53, 70);
        let m = Mat::from_f32(rows, cols, vals(rows * cols, 7));
        let x = vals(41 * cols, 99);
        let mut all = Vec::new();
        m.mul(&x, &mut all);
        for n in [1, 3, 4, 7] {
            for (i, x) in x.chunks(n * cols).enumerate() {
                let mut y = Vec::new();
                m.mul(x, &mut y);
                assert_eq!(y, all[i * n * rows..][..y.len()], "{n} at a time");
            }
        }
    }

    #[test]
    fn bf16_read_from_a_file_gives_what_its_f32_gives() {
        let (rows, cols) = (29, 83);
        let w: Vec<half::bf16> = vals(rows * cols, 3).into_iter().map(half::bf16::from_f32).collect();
        let mut f = tempfile::tempfile().unwrap();
        std::io::Write::write_all(&mut f, &w.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>()).unwrap();
        let map = Arc::new(unsafe { Mmap::map(&f) }.unwrap());
        let (a, b) = (
            Mat::from_bf16(rows, cols, map.clone(), 0).unwrap(),
            Mat::from_f32(rows, cols, w.iter().map(|v| v.to_f32()).collect()),
        );
        let x = vals(6 * cols, 5);
        let (mut ya, mut yb) = (Vec::new(), Vec::new());
        a.mul(&x, &mut ya);
        b.mul(&x, &mut yb);
        assert_eq!(ya, yb);
        assert_eq!(a.row(17), b.row(17));
        assert!(Mat::from_bf16(rows, cols + 1, map.clone(), 0).is_none(), "past the end");
        assert!(Mat::from_bf16(1, 1, map, 1).is_none(), "off its boundary");
    }

    #[test]
    fn the_way_back_is_the_same_sum_turned_over() {
        for (rows, cols, t) in [(1, 3, 1), (7, 33, 5), (64, 48, 40)] {
            let (w, x, dy) = (vals(rows * cols, 7), vals(t * cols, 99), vals(t * rows, 4));
            let m = Mat::from_f32(rows, cols, w);
            let (mut y, mut dx) = (Vec::new(), Vec::new());
            m.mul(&x, &mut y);
            m.back(&dy, &mut dx);
            let dot = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(a, b)| *a as f64 * *b as f64).sum::<f64>();
            assert!((dot(&y, &dy) - dot(&x, &dx)).abs() < 1e-3, "{rows}x{cols}");
        }
    }

    #[test]
    fn q8_read_from_a_file_gives_what_its_f32_gives() {
        use crate::lora::gguf::{dequant_q8_0, quant_q8_0};
        let (rows, cols) = (13, 96);
        let mut w = vals(rows * cols, 11);
        w[..32].fill(0.0);
        w[32..64].iter_mut().for_each(|v| *v *= 1e-6);
        let raw = quant_q8_0(&w).unwrap();
        let mut f = tempfile::tempfile().unwrap();
        std::io::Write::write_all(&mut f, &raw).unwrap();
        let map = Arc::new(unsafe { Mmap::map(&f) }.unwrap());
        let a = Mat::from_q8(rows, cols, map.clone(), 0).unwrap();
        let b = Mat::from_f32(rows, cols, dequant_q8_0(&raw, rows * cols).unwrap());
        (0..rows).for_each(|r| assert_eq!(a.row(r), b.row(r)));
        let x = vals(5 * cols, 2);
        let (mut ya, mut yb) = (Vec::new(), Vec::new());
        a.mul(&x, &mut ya);
        b.mul(&x, &mut yb);
        assert!(ya.iter().zip(&yb).all(|(a, b)| (a - b).abs() < 1e-5));
        assert!(Mat::from_q8(rows + 1, cols, map.clone(), 0).is_none(), "past the end");
        assert!(Mat::from_q8(1, 48, map, 0).is_none(), "half a block");
    }

    #[test]
    fn sin_squared_holds_across_the_range_a_snake_sees() {
        for i in -40_000..40_000 {
            let x = i as f32 * 0.01;
            let want = (x as f64).sin().powi(2);
            assert!((sin_sq(x) as f64 - want).abs() < 4e-5 * (1.0 + x.abs() as f64 / 40.0), "{x}");
        }
    }
}
