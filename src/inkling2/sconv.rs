//! Its short convolution on the CPU, f32 (Inkling2LoopShortConvolution; Annul's convolve_equal in
//! the reference C++ implementation):
//!
//! ```text
//! y[t, c] = ( x[t, c]
//!           + sum_l w[c, l] x[t - (L-1) + l, c]                      causal depthwise, as its F.conv1d
//!           + sum_lag dyn[t, c / (C/heads), lag] x[t - lag, c] )     its weight_proj taps (global layers' k, v)
//!           / sqrt((dyn ? 2 : 1) * L + 1)
//! ```
//!
//! x [T, C] · w [C, L] · dyn [T, heads, L]. A training forward starts at position 0 with zero history. `forward_chunked`
//! carries the last L-1 rows between chunks the way a kernel tile or a cached walk does: the Python's causal_conv1d
//! package agreed on tiny bodies and parted from its F.conv1d from position 15 on its real body
//! (the Python reference), so every read here goes past position 15 and across chunk seams.

#[derive(Clone, Copy, Debug)]
pub struct Shape {
    pub t: usize,
    pub c: usize,
    pub l: usize,
    pub heads: usize,
}

impl Shape {
    pub fn scale(&self, dynamic: bool) -> f32 {
        1.0 / (((if dynamic { 2 } else { 1 }) * self.l + 1) as f32).sqrt()
    }
    fn head_of(&self, ch: usize) -> usize {
        ch / (self.c / self.heads)
    }
}

pub struct Grads {
    pub dx: Vec<f32>,
    pub dw: Vec<f32>,
    pub ddyn: Option<Vec<f32>>,
}

/// x at position t (signed), zero before position 0 (or taken from `hist`, the L-1 rows before this chunk)
#[inline]
fn at(x: &[f32], hist: &[f32], s: &Shape, t: isize, ch: usize) -> f32 {
    if t >= 0 {
        x[t as usize * s.c + ch]
    } else {
        let back = (s.l - 1) as isize + t; // hist holds rows -(L-1) .. -1
        if back >= 0 && !hist.is_empty() { hist[back as usize * s.c + ch] } else { 0.0 }
    }
}

fn forward_rows(x: &[f32], hist: &[f32], w: &[f32], dyn_: Option<&[f32]>, s: &Shape, y: &mut [f32]) {
    let sc = s.scale(dyn_.is_some());
    let t_n = x.len() / s.c;
    for t in 0..t_n {
        for ch in 0..s.c {
            let mut acc = x[t * s.c + ch];
            for l in 0..s.l {
                acc += w[ch * s.l + l] * at(x, hist, s, t as isize - (s.l as isize - 1) + l as isize, ch);
            }
            if let Some(d) = dyn_ {
                let hd = s.head_of(ch);
                for lag in 0..s.l {
                    acc += d[(t * s.heads + hd) * s.l + lag] * at(x, hist, s, t as isize - lag as isize, ch);
                }
            }
            y[t * s.c + ch] = acc * sc;
        }
    }
}

/// The whole sequence from position 0.
pub fn forward(x: &[f32], w: &[f32], dyn_: Option<&[f32]>, s: &Shape) -> Vec<f32> {
    assert_eq!(x.len(), s.t * s.c);
    assert_eq!(w.len(), s.c * s.l);
    if let Some(d) = dyn_ {
        assert_eq!(d.len(), s.t * s.heads * s.l);
    }
    let mut y = vec![0.0; s.t * s.c];
    forward_rows(x, &[], w, dyn_, s, &mut y);
    y
}

/// In chunks of `chunk` positions, each chunk reading only its own rows and the L-1 rows carried before it.
pub fn forward_chunked(x: &[f32], w: &[f32], dyn_: Option<&[f32]>, s: &Shape, chunk: usize) -> Vec<f32> {
    let mut y = vec![0.0; s.t * s.c];
    let mut hist = vec![0.0f32; (s.l - 1) * s.c];
    let mut a = 0;
    while a < s.t {
        let b = (a + chunk).min(s.t);
        let d = dyn_.map(|d| &d[a * s.heads * s.l..b * s.heads * s.l]);
        forward_rows(&x[a * s.c..b * s.c], &hist, w, d, s, &mut y[a * s.c..b * s.c]);
        // carry the last L-1 rows (from this chunk, or older history when the chunk is shorter than L-1)
        let mut next = vec![0.0f32; (s.l - 1) * s.c];
        for r in 0..s.l - 1 {
            let pos = b as isize - (s.l as isize - 1) + r as isize; // absolute position of history row r
            for ch in 0..s.c {
                next[r * s.c + ch] = if pos >= a as isize {
                    x[pos as usize * s.c + ch]
                } else {
                    at(&x[a * s.c..b * s.c], &hist, s, pos - a as isize, ch)
                };
            }
        }
        hist = next;
        a = b;
    }
    y
}

/// The backward: dx, dw and (with taps) ddyn, from dy.
pub fn backward(x: &[f32], w: &[f32], dyn_: Option<&[f32]>, dy: &[f32], s: &Shape) -> Grads {
    let sc = s.scale(dyn_.is_some());
    let mut dx = vec![0.0f32; s.t * s.c];
    let mut dw = vec![0.0f32; s.c * s.l];
    let mut ddyn = dyn_.map(|_| vec![0.0f32; s.t * s.heads * s.l]);
    for t in 0..s.t {
        for ch in 0..s.c {
            let g = dy[t * s.c + ch] * sc;
            dx[t * s.c + ch] += g;
            for l in 0..s.l {
                let src = t as isize - (s.l as isize - 1) + l as isize;
                if src >= 0 {
                    dx[src as usize * s.c + ch] += g * w[ch * s.l + l];
                    dw[ch * s.l + l] += g * x[src as usize * s.c + ch];
                }
            }
            if let (Some(d), Some(dd)) = (dyn_, ddyn.as_mut()) {
                let hd = s.head_of(ch);
                for lag in 0..s.l {
                    if t >= lag {
                        let src = t - lag;
                        dx[src * s.c + ch] += g * d[(t * s.heads + hd) * s.l + lag];
                        dd[(t * s.heads + hd) * s.l + lag] += g * x[src * s.c + ch];
                    }
                }
            }
        }
    }
    Grads { dx, dw, ddyn }
}

/// per-position max |a - b| over channels (the read the causal_conv1d proof printed)
pub fn per_position_max_abs(a: &[f32], b: &[f32], c: usize) -> Vec<f32> {
    a.chunks(c).zip(b.chunks(c)).map(|(x, y)| x.iter().zip(y).fold(0.0f32, |m, (p, q)| m.max((p - q).abs()))).collect()
}
