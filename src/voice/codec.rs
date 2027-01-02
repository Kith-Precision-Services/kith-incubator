// SPDX-License-Identifier: Apache-2.0
//! The 12.5 Hz codec: sixteen codes a frame into 1,920 samples at 24 kHz, and a clip back into its codes.
//!
//! Both halves are causal. The decoder is a stream: every layer carries what it has heard so far, so a frame decoded
//! alone, in a chunk or in the whole passage gives the same samples, bit for bit, with no seam between chunks and no
//! context decoded twice. (Upstream decodes in chunks of 300 frames from a cold start 25 frames back.)

use anyhow::{ensure, Result};

use super::conv::{Conv, Edge};
use super::kern::{add_bias, elu, gelu, layer_norm, par_rows, sin_sq, Mat};
use super::lm::{Cache, Kin, Lm, Shape};
use super::store::Store;

pub const RATE: u32 = 24_000;
/// Codebooks a frame, and codes a book.
pub const BOOKS: usize = 16;
pub const CODES: usize = 2_048;
/// Samples a frame.
pub const HOP: usize = 1_920;

pub type Frame = [u16; BOOKS];

/// Width inside the quantizer, of the decoder's latent, and of its first waveform layer.
const BOOK_DIM: usize = 256;
const LATENT: usize = 1_024;
const WIDE: usize = 1_536;
const SMALL: usize = 512;
/// Steps out per step in, the two latent upsamplings then the four waveform ones: 2 * 2 * 8 * 5 * 4 * 3 = 1,920.
const LATENT_UPS: [usize; 2] = [2, 2];
const WAVE_UPS: [usize; 4] = [8, 5, 4, 3];
const USAGE_FLOOR: f32 = 1e-5;

/// A codebook's vectors: each code's summed members over how many there were.
fn book(s: &Store, at: &str, sum: &str) -> Result<Vec<f32>> {
    let mut v = s.f32s(&format!("{at}.{sum}"), &[CODES, BOOK_DIM])?;
    let n = s.f32s(&format!("{at}.cluster_usage"), &[CODES])?;
    v.chunks_exact_mut(BOOK_DIM).zip(n).for_each(|(r, n)| r.iter_mut().for_each(|x| *x /= n.max(USAGE_FLOOR)));
    Ok(v)
}

/// `x + sin^2(a x) / b`, a frequency and a depth for each channel.
struct Snake {
    a: Vec<f32>,
    depth: Vec<f32>,
}

impl Snake {
    fn load(s: &Store, at: &str, d: usize) -> Result<Snake> {
        let a = s.f32s(&format!("{at}.alpha"), &[d])?.into_iter().map(f32::exp).collect();
        let depth = s.f32s(&format!("{at}.beta"), &[d])?.into_iter().map(|b| 1.0 / (b.exp() + 1e-9)).collect();
        Ok(Snake { a, depth })
    }

    fn apply(&self, x: &mut [f32]) {
        par_rows(x, self.a.len(), |row| {
            row.iter_mut().zip(&self.a).zip(&self.depth).for_each(|((x, a), d)| *x += d * sin_sq(*x * a));
        });
    }
}

struct Residual {
    act1: Snake,
    conv1: Conv,
    act2: Snake,
    conv2: Conv,
}

/// A latent upsampling: two steps from one, then a ConvNeXt block over them.
struct Lift {
    up: Conv,
    /// The depthwise kernel, `[tap][channel]`, and its shift.
    depthwise: Vec<f32>,
    shift: Vec<f32>,
    norm: [Vec<f32>; 2],
    wide: (Mat, Vec<f32>),
    back: (Mat, Vec<f32>),
    gamma: Vec<f32>,
}

const DW_TAPS: usize = 7;

impl Lift {
    fn load(s: &Store, at: &str, up: usize) -> Result<Lift> {
        let d = LATENT;
        let w = s.f32s(&format!("{at}.1.dwconv.conv.weight"), &[d, 1, DW_TAPS])?;
        let depthwise = (0..DW_TAPS * d).map(|i| w[(i % d) * DW_TAPS + i / d]).collect();
        let v = |n: &str, d| s.f32s(&format!("{at}.1.{n}"), &[d]);
        let m = |n: &str, r, c| s.mat(&format!("{at}.1.{n}.weight"), r, c);
        Ok(Lift {
            up: Conv::load_transposed(s, &format!("{at}.0.conv"), d, d, up, up)?,
            depthwise,
            shift: v("dwconv.conv.bias", d)?,
            norm: [v("norm.weight", d)?, v("norm.bias", d)?],
            wide: (m("pwconv1", 4 * d, d)?, v("pwconv1.bias", 4 * d)?),
            back: (m("pwconv2", d, 4 * d)?, v("pwconv2.bias", d)?),
            gamma: v("gamma", d)?,
        })
    }

    fn push(&self, past: &mut Vec<f32>, seen: &mut Vec<f32>, x: &[f32]) -> Vec<f32> {
        let d = LATENT;
        let mut x = self.up.push(past, x);
        let keep = (DW_TAPS - 1) * d;
        if seen.is_empty() {
            seen.resize(keep, 0.0);
        }
        seen.extend_from_slice(&x);
        let mut y: Vec<f32> = self.shift.iter().copied().cycle().take(x.len()).collect();
        for (t, y) in y.chunks_exact_mut(d).enumerate() {
            for (k, w) in self.depthwise.chunks_exact(d).enumerate() {
                y.iter_mut().zip(w).zip(&seen[(t + k) * d..]).for_each(|((y, w), x)| *y += w * x);
            }
        }
        seen.drain(..seen.len() - keep);
        layer_norm(&mut y, &self.norm[0], &self.norm[1], 1e-6);
        let mut wide = Vec::new();
        self.wide.0.mul(&y, &mut wide);
        add_bias(&mut wide, &self.wide.1);
        par_rows(&mut wide, 4 * d, |r| r.iter_mut().for_each(|v| *v = gelu(*v)));
        self.back.0.mul(&wide, &mut y);
        add_bias(&mut y, &self.back.1);
        for (x, y) in x.chunks_exact_mut(d).zip(y.chunks_exact(d)) {
            x.iter_mut().zip(y).zip(&self.gamma).for_each(|((x, y), g)| *x += g * y);
        }
        x
    }
}

/// A waveform upsampling and its three residual units.
struct Rise {
    act: Snake,
    up: Conv,
    units: Vec<Residual>,
}

pub struct Decoder {
    /// Each book's vectors already carried out to the latent's input width, so a frame is a sum of sixteen rows.
    books: Vec<Mat>,
    pre: Conv,
    into: (Mat, Vec<f32>),
    lm: Lm,
    from: (Mat, Vec<f32>),
    lifts: Vec<Lift>,
    first: Conv,
    rises: Vec<Rise>,
    last_act: Snake,
    last: Conv,
}

/// Where a stream of speech stands: what each layer still needs of the past.
#[derive(Clone)]
pub struct Stream {
    cache: Cache,
    past: Vec<Vec<f32>>,
}

impl Decoder {
    /// `<at>` is upstream's `decoder`.
    pub fn load(s: &Store, at: &str) -> Result<Decoder> {
        let q = format!("{at}.quantizer");
        let mut books = Vec::new();
        for i in 0..BOOKS {
            let (part, n) = if i == 0 { ("rvq_first", 0) } else { ("rvq_rest", i - 1) };
            let raw = book(s, &format!("{q}.{part}.vq.layers.{n}._codebook"), "embedding_sum")?;
            let out = Conv::load(s, &format!("{q}.{part}.output_proj"), BOOK_DIM, SMALL, 1, 1, 1)?;
            books.push(Mat::from_f32(CODES, SMALL, out.valid(&raw)));
        }
        let pt = format!("{at}.pre_transformer");
        let shape = Shape {
            layers: 8,
            hidden: SMALL,
            inner: 1_024,
            heads: 16,
            kv_heads: 16,
            head_dim: 64,
            theta: 10_000.0,
            eps: 1e-5,
            window: Some(72),
            kin: Kin::CodecOut,
        };
        let proj = |n: &str, out, inp| -> Result<(Mat, Vec<f32>)> {
            Ok((s.mat(&format!("{pt}.{n}.weight"), out, inp)?, s.f32s(&format!("{pt}.{n}.bias"), &[out])?))
        };
        let wave = format!("{at}.decoder");
        let mut rises = Vec::new();
        for (i, &up) in WAVE_UPS.iter().enumerate() {
            let (d_in, d) = (WIDE >> i, WIDE >> (i + 1));
            let at = format!("{wave}.{}.block", i + 1);
            let units = [1, 3, 9]
                .iter()
                .enumerate()
                .map(|(u, &dil)| {
                    let at = format!("{at}.{}", u + 2);
                    Ok(Residual {
                        act1: Snake::load(s, &format!("{at}.act1"), d)?,
                        conv1: Conv::load(s, &format!("{at}.conv1.conv"), d, d, 7, dil, 1)?,
                        act2: Snake::load(s, &format!("{at}.act2"), d)?,
                        conv2: Conv::load(s, &format!("{at}.conv2.conv"), d, d, 1, 1, 1)?,
                    })
                })
                .collect::<Result<_>>()?;
            rises.push(Rise {
                act: Snake::load(s, &format!("{at}.0"), d_in)?,
                up: Conv::load_transposed(s, &format!("{at}.1.conv"), d_in, d, 2 * up, up)?,
                units,
            });
        }
        let narrow = WIDE >> WAVE_UPS.len();
        Ok(Decoder {
            books,
            pre: Conv::load(s, &format!("{at}.pre_conv.conv"), SMALL, LATENT, 3, 1, 1)?,
            into: proj("input_proj", SMALL, LATENT)?,
            lm: Lm::load(s, &pt, shape)?,
            from: proj("output_proj", LATENT, SMALL)?,
            lifts: LATENT_UPS
                .iter()
                .enumerate()
                .map(|(i, &up)| Lift::load(s, &format!("{at}.upsample.{i}"), up))
                .collect::<Result<_>>()?,
            first: Conv::load(s, &format!("{wave}.0.conv"), LATENT, WIDE, 7, 1, 1)?,
            rises,
            last_act: Snake::load(s, &format!("{wave}.5"), narrow)?,
            last: Conv::load(s, &format!("{wave}.6.conv"), narrow, 1, 7, 1, 1)?,
        })
    }

    pub fn stream(&self) -> Stream {
        let convs = 1 + 2 * self.lifts.len() + 1 + self.rises.iter().map(|r| 1 + 2 * r.units.len()).sum::<usize>() + 1;
        Stream { cache: self.lm.cache(), past: vec![Vec::new(); convs] }
    }

    /// The samples of the next frames.
    pub fn push(&self, st: &mut Stream, frames: &[Frame]) -> Result<Vec<f32>> {
        let mut x = vec![0.0; frames.len() * SMALL];
        for (x, f) in x.chunks_exact_mut(SMALL).zip(frames) {
            for (book, &c) in self.books.iter().zip(f) {
                ensure!((c as usize) < CODES, "voice: code {c} is no code of the codec's");
                book.add_row(c as usize, x);
            }
        }
        let mut past = st.past.iter_mut();
        let mut next = || past.next().expect("voice: a place for every convolution's past");
        let x = self.pre.push(next(), &x);
        let (mut h, mut y) = (Vec::new(), Vec::new());
        self.into.0.mul(&x, &mut h);
        add_bias(&mut h, &self.into.1);
        self.lm.forward(&mut st.cache, &mut h);
        self.from.0.mul(&h, &mut y);
        add_bias(&mut y, &self.from.1);
        for l in &self.lifts {
            y = l.push(next(), next(), &y);
        }
        y = self.first.push(next(), &y);
        for r in &self.rises {
            r.act.apply(&mut y);
            y = r.up.push(next(), &y);
            for u in &r.units {
                let mut z = y.clone();
                u.act1.apply(&mut z);
                z = u.conv1.push(next(), &z);
                u.act2.apply(&mut z);
                z = u.conv2.push(next(), &z);
                y.iter_mut().zip(&z).for_each(|(y, z)| *y += z);
            }
        }
        self.last_act.apply(&mut y);
        y = self.last.push(next(), &y);
        y.iter_mut().for_each(|v| *v = v.clamp(-1.0, 1.0));
        Ok(y)
    }

    /// A whole passage, a few seconds at a time so a long one needs no more room than a short one.
    pub fn decode(&self, frames: &[Frame]) -> Result<Vec<f32>> {
        let mut st = self.stream();
        let mut out = Vec::with_capacity(frames.len() * HOP);
        for f in frames.chunks(32) {
            out.extend(self.push(&mut st, f)?);
        }
        Ok(out)
    }
}

/// Filters of the encoder's first layer, and how far each of its four strides steps.
const FILTERS: usize = 64;
const WAVE_DOWNS: [usize; 4] = [4, 5, 6, 8];

/// A clip into codes.
pub struct Encoder {
    first: Conv,
    /// A residual unit (two convolutions) and the stride after it.
    falls: Vec<(Conv, Conv, Conv)>,
    last: Conv,
    lm: Lm,
    down: Conv,
    /// Each quantizer's way in, and its books.
    parts: Vec<(Conv, Vec<Book>)>,
}

/// A codebook as the encoder asks it: the nearest vector to `x` is the one with the greatest `x . v - |v|^2 / 2`.
struct Book {
    vectors: Mat,
    half_sq: Vec<f32>,
}

impl Encoder {
    /// `<at>` is upstream's `encoder`, a Mimi encoder; only the first sixteen of its books are the codec's.
    pub fn load(s: &Store, at: &str) -> Result<Encoder> {
        let wave = format!("{at}.encoder.layers");
        let conv = |n: String, i, o, k, stride| Conv::load(s, &format!("{wave}.{n}.conv"), i, o, k, 1, stride);
        let falls = WAVE_DOWNS
            .iter()
            .enumerate()
            .map(|(i, &down)| {
                let (d, n) = (FILTERS << i, 3 * i + 1);
                Ok((
                    conv(format!("{n}.block.1"), d, d / 2, 3, 1)?,
                    conv(format!("{n}.block.3"), d / 2, d, 1, 1)?,
                    conv(format!("{}", n + 2), d, 2 * d, 2 * down, down)?,
                ))
            })
            .collect::<Result<_>>()?;
        let shape = Shape {
            layers: 8,
            hidden: SMALL,
            inner: 2_048,
            heads: 8,
            kv_heads: 8,
            head_dim: 64,
            theta: 10_000.0,
            eps: 1e-5,
            window: None,
            kin: Kin::CodecIn,
        };
        let parts = [("semantic_residual_vector_quantizer", 1), ("acoustic_residual_vector_quantizer", BOOKS - 1)]
            .iter()
            .map(|(part, n)| {
                let at = format!("{at}.quantizer.{part}");
                let books = (0..*n)
                    .map(|i| {
                        let v = book(s, &format!("{at}.layers.{i}.codebook"), "embed_sum")?;
                        let half_sq = v.chunks_exact(BOOK_DIM).map(|r| r.iter().map(|x| x * x).sum::<f32>() / 2.0).collect();
                        Ok(Book { vectors: Mat::from_f32(CODES, BOOK_DIM, v), half_sq })
                    })
                    .collect::<Result<_>>()?;
                Ok((Conv::load(s, &format!("{at}.input_proj"), SMALL, BOOK_DIM, 1, 1, 1)?, books))
            })
            .collect::<Result<_>>()?;
        Ok(Encoder {
            first: conv("0".into(), 1, FILTERS, 7, 1)?,
            falls,
            last: conv("14".into(), FILTERS << 4, SMALL, 3, 1)?,
            lm: Lm::load(s, &format!("{at}.encoder_transformer"), shape)?,
            down: Conv::load(s, &format!("{at}.downsample.conv"), SMALL, SMALL, 4, 1, 2)?,
            parts,
        })
    }

    /// The codes of a clip at 24 kHz, its last frame filled out with silence.
    pub fn encode(&self, wav: &[f32]) -> Result<Vec<Frame>> {
        ensure!(!wav.is_empty(), "voice: an empty clip has no codes");
        let act = |x: &mut [f32], d| par_rows(x, d, |r| r.iter_mut().for_each(|v| *v = elu(*v)));
        let mut x = self.first.causal(wav, Edge::Zero);
        for (c1, c2, down) in &self.falls {
            let mut y = x.clone();
            act(&mut y, c1.inp);
            y = c1.causal(&y, Edge::Zero);
            act(&mut y, c2.inp);
            y = c2.causal(&y, Edge::Zero);
            x.iter_mut().zip(&y).for_each(|(x, y)| *x += y);
            act(&mut x, down.inp);
            x = down.causal(&x, Edge::Zero);
        }
        act(&mut x, self.last.inp);
        x = self.last.causal(&x, Edge::Zero);
        self.lm.forward(&mut self.lm.cache(), &mut x);
        x = self.down.causal(&x, Edge::Repeat);
        let mut frames = vec![[0u16; BOOKS]; x.len() / SMALL];
        let mut at = 0;
        for (into, books) in &self.parts {
            let mut rest = into.valid(&x);
            let mut near = Vec::new();
            for b in books {
                b.vectors.mul(&rest, &mut near);
                for ((f, near), rest) in frames.iter_mut().zip(near.chunks_exact(CODES)).zip(rest.chunks_exact_mut(BOOK_DIM)) {
                    let score = near.iter().zip(&b.half_sq).map(|(n, h)| n - h).enumerate();
                    let best = score.fold((0, f32::NEG_INFINITY), |a, b| if b.1 > a.1 { b } else { a }).0;
                    f[at] = best as u16;
                    rest.iter_mut().zip(b.vectors.row(best)).for_each(|(r, v)| *r -= v);
                }
                at += 1;
            }
        }
        frames.truncate(wav.len().div_ceil(HOP));
        Ok(frames)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::voice::wav::Clip;

    /// On upstream's own weights, which no tree of ours holds: `BIWEAVE_VOICE_MODEL` names the model's directory and
    /// `BIWEAVE_VOICE_CLIP` a clip of speech.
    #[test]
    #[ignore = "SKIPPED: needs upstream's weights (BIWEAVE_VOICE_MODEL, BIWEAVE_VOICE_CLIP)"]
    fn a_clip_comes_back_through_both_halves_and_a_stream_is_the_whole() {
        let dir = std::path::PathBuf::from(std::env::var("BIWEAVE_VOICE_MODEL").unwrap());
        let s = Store::open(&dir.join("speech_tokenizer/model.safetensors")).unwrap();
        for i in 0..BOOKS {
            let (e, d, n) = if i == 0 { ("semantic", "first", 0) } else { ("acoustic", "rest", i - 1) };
            let e = book(&s, &format!("encoder.quantizer.{e}_residual_vector_quantizer.layers.{n}.codebook"), "embed_sum").unwrap();
            let d = book(&s, &format!("decoder.quantizer.rvq_{d}.vq.layers.{n}._codebook"), "embedding_sum").unwrap();
            assert!(e.iter().zip(&d).all(|(a, b)| (a - b).abs() < 1e-4), "book {i} is not one book");
        }
        let clip = Clip::read(std::env::var("BIWEAVE_VOICE_CLIP").unwrap().as_ref()).unwrap().at_rate(RATE);
        let (enc, dec) = (Encoder::load(&s, "encoder").unwrap(), Decoder::load(&s, "decoder").unwrap());
        let frames = enc.encode(&clip.samples).unwrap();
        let whole = dec.push(&mut dec.stream(), &frames).unwrap();
        let n = clip.samples.len();
        let dot = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(a, b)| *a as f64 * *b as f64).sum::<f64>();
        let (a, b) = (&clip.samples[..], &whole[..n]);
        let tracks = dot(a, b) / (dot(a, a) * dot(b, b)).sqrt();
        assert!(tracks > 0.7, "the clip came back at {tracks}");
        let mut st = dec.stream();
        let mut pieces = Vec::new();
        for f in frames.chunk_by(|a, _| a[0] % 3 != 0) {
            pieces.extend(dec.push(&mut st, f).unwrap());
        }
        assert!(pieces == whole, "the stream strays from the whole");
        println!("tracks {tracks:.4}");
    }
}
