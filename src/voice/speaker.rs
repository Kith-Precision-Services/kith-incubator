// SPDX-License-Identifier: Apache-2.0
//! Who is speaking: a clip into one vector of 2,048, by an ECAPA-TDNN over its mel bands.

use anyhow::{ensure, Result};

use super::conv::Conv;
use super::kern::{par_rows, softmax};
use super::mel::Mel;
use super::store::Store;

const BANDS: usize = 128;
const N_FFT: usize = 1_024;
const HOP: usize = 256;
const WIDTH: usize = 512;
/// Groups a Res2Net layer splits its channels into; the first passes through.
const GROUPS: usize = 8;
const SQUEEZE: usize = 128;
const GATHERED: usize = 1_536;
pub const SPEAKER: usize = 2_048;

struct Layer {
    enter: Conv,
    groups: Vec<Conv>,
    leave: Conv,
    squeeze: Conv,
    excite: Conv,
}

pub struct SpeakerEncoder {
    mel: Mel,
    first: Conv,
    layers: Vec<Layer>,
    gather: Conv,
    look: Conv,
    weigh: Conv,
    last: Conv,
}

fn relu(x: &mut [f32]) {
    x.iter_mut().for_each(|v| *v = v.max(0.0));
}

/// A convolution with its ends mirrored, then a rectifier: the net's one building block.
fn tdnn(c: &Conv, x: &[f32]) -> Vec<f32> {
    let mut y = c.same_reflect(x);
    relu(&mut y);
    y
}

/// Each channel's mean and spread over time, every step weighed by `p` (or evenly).
fn stats(x: &[f32], d: usize, p: Option<&[f32]>) -> Vec<f32> {
    let t = x.len() / d;
    let weight = |i: usize| p.map_or(1.0 / t as f32, |p| p[i]);
    let mut out = vec![0.0; 2 * d];
    let (mean, spread) = out.split_at_mut(d);
    (0..x.len()).for_each(|i| mean[i % d] += weight(i) * x[i]);
    (0..x.len()).for_each(|i| spread[i % d] += weight(i) * (x[i] - mean[i % d]).powi(2));
    spread.iter_mut().for_each(|v| *v = v.max(1e-12).sqrt());
    out
}

impl SpeakerEncoder {
    pub fn load(s: &Store, at: &str) -> Result<SpeakerEncoder> {
        let c = |n: &str, i, o, k, d| Conv::load(s, &format!("{at}.{n}"), i, o, k, d, 1);
        let part = WIDTH / GROUPS;
        let layers = (1..4)
            .map(|i| {
                let b = |n: &str| format!("blocks.{i}.{n}");
                Ok(Layer {
                    enter: c(&b("tdnn1.conv"), WIDTH, WIDTH, 1, 1)?,
                    groups: (0..GROUPS - 1)
                        .map(|g| c(&b(&format!("res2net_block.blocks.{g}.conv")), part, part, 3, i + 1))
                        .collect::<Result<_>>()?,
                    leave: c(&b("tdnn2.conv"), WIDTH, WIDTH, 1, 1)?,
                    squeeze: c(&b("se_block.conv1"), WIDTH, SQUEEZE, 1, 1)?,
                    excite: c(&b("se_block.conv2"), SQUEEZE, WIDTH, 1, 1)?,
                })
            })
            .collect::<Result<_>>()?;
        Ok(SpeakerEncoder {
            mel: Mel::new(super::codec::RATE, N_FFT, HOP, BANDS, 12_000.0),
            first: c("blocks.0.conv", BANDS, WIDTH, 5, 1)?,
            layers,
            gather: c("mfa.conv", GATHERED, GATHERED, 1, 1)?,
            look: c("asp.tdnn.conv", 3 * GATHERED, SQUEEZE, 1, 1)?,
            weigh: c("asp.conv", SQUEEZE, GATHERED, 1, 1)?,
            last: c("fc", 2 * GATHERED, SPEAKER, 1, 1)?,
        })
    }

    /// The speaker of a clip at 24 kHz.
    pub fn embed(&self, wav: &[f32]) -> Result<Vec<f32>> {
        let least = 16 * HOP + N_FFT;
        ensure!(wav.len() >= least, "voice: a speaker needs {least} samples or more, given {}", wav.len());
        let mut x = self.mel.bands(wav, (N_FFT - HOP) / 2, |e| (e + 1e-9).sqrt());
        x.iter_mut().for_each(|v| *v = v.max(1e-5).ln());
        x = tdnn(&self.first, &x);
        let mut heard = Vec::new();
        for l in &self.layers {
            x = l.pass(x);
            heard.push(x.clone());
        }
        let t = x.len() / WIDTH;
        let mut all = Vec::with_capacity(t * GATHERED);
        (0..t).for_each(|t| heard.iter().for_each(|h| all.extend_from_slice(&h[t * WIDTH..][..WIDTH])));
        let x = tdnn(&self.gather, &all);

        let whole = stats(&x, GATHERED, None);
        let mut seen = Vec::with_capacity(t * 3 * GATHERED);
        for row in x.chunks_exact(GATHERED) {
            seen.extend_from_slice(row);
            seen.extend_from_slice(&whole);
        }
        let mut p = tdnn(&self.look, &seen);
        p.iter_mut().for_each(|v| *v = v.tanh());
        let mut p = self.weigh.valid(&p);
        let mut column = vec![0.0; t];
        for c in 0..GATHERED {
            (0..t).for_each(|t| column[t] = p[t * GATHERED + c]);
            softmax(&mut column);
            (0..t).for_each(|t| p[t * GATHERED + c] = column[t]);
        }
        Ok(self.last.valid(&stats(&x, GATHERED, Some(&p))))
    }
}

impl Layer {
    fn pass(&self, x: Vec<f32>) -> Vec<f32> {
        let mut y = tdnn(&self.enter, &x);
        let (t, part) = (x.len() / WIDTH, WIDTH / GROUPS);
        let take = |y: &[f32], g: usize| -> Vec<f32> {
            (0..t).flat_map(|t| y[t * WIDTH + g * part..][..part].iter().copied()).collect()
        };
        let mut before: Option<Vec<f32>> = None;
        for (g, c) in self.groups.iter().enumerate() {
            let mut z = take(&y, g + 1);
            if let Some(b) = &before {
                z.iter_mut().zip(b).for_each(|(z, b)| *z += b);
            }
            let z = tdnn(c, &z);
            z.chunks_exact(part).enumerate().for_each(|(t, z)| y[t * WIDTH + (g + 1) * part..][..part].copy_from_slice(z));
            before = Some(z);
        }
        let mut y = tdnn(&self.leave, &y);
        let mut mean = vec![0.0; WIDTH];
        y.iter().enumerate().for_each(|(i, v)| mean[i % WIDTH] += v / t as f32);
        let gate: Vec<f32> =
            self.excite.valid(&tdnn(&self.squeeze, &mean)).into_iter().map(|v| 1.0 / (1.0 + (-v).exp())).collect();
        par_rows(&mut y, WIDTH, |r| r.iter_mut().zip(&gate).for_each(|(v, g)| *v *= g));
        y.iter_mut().zip(&x).for_each(|(y, x)| *y += x);
        y
    }
}

/// How alike two speakers are, 1 for the same direction.
pub fn likeness(a: &[f32], b: &[f32]) -> f32 {
    let dot = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(a, b)| *a as f64 * *b as f64).sum::<f64>();
    (dot(a, b) / (dot(a, a) * dot(b, b)).sqrt()) as f32
}
