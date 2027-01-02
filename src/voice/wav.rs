// SPDX-License-Identifier: Apache-2.0
//! WAV files in and out, and a change of sample rate.

use std::path::Path;

use anyhow::{bail, ensure, Context, Result};

/// One channel of sound.
#[derive(Clone, Debug, PartialEq)]
pub struct Clip {
    pub rate: u32,
    pub samples: Vec<f32>,
}

/// Samples as 16-bit PCM, no head.
pub fn pcm16(samples: &[f32]) -> Vec<u8> {
    samples.iter().flat_map(|s| ((s * 32_767.0).round().clamp(-32_768.0, 32_767.0) as i16).to_le_bytes()).collect()
}

/// A WAV's 44 bytes before its sound; with no length yet, the sizes a streamed file carries.
pub fn wav_head(rate: u32, bytes: Option<u32>) -> [u8; 44] {
    let mut b = [0; 44];
    let mut put = |at: usize, v: &[u8]| b[at..at + v.len()].copy_from_slice(v);
    put(0, b"RIFF");
    put(4, &bytes.map_or(u32::MAX, |n| 36 + n).to_le_bytes());
    put(8, b"WAVEfmt ");
    put(16, &16u32.to_le_bytes());
    put(20, &1u16.to_le_bytes());
    put(22, &1u16.to_le_bytes());
    put(24, &rate.to_le_bytes());
    put(28, &(rate * 2).to_le_bytes());
    put(32, &2u16.to_le_bytes());
    put(34, &16u16.to_le_bytes());
    put(36, b"data");
    put(40, &bytes.unwrap_or(u32::MAX).to_le_bytes());
    b
}

impl Clip {
    pub fn seconds(&self) -> f64 {
        self.samples.len() as f64 / self.rate as f64
    }

    pub fn read(path: &Path) -> Result<Clip> {
        let b = std::fs::read(path).with_context(|| format!("voice: reading {}", path.display()))?;
        Clip::parse(&b).with_context(|| format!("voice: {}", path.display()))
    }

    /// PCM of 16, 24 or 32 bits or F32, its channels averaged into one.
    pub fn parse(b: &[u8]) -> Result<Clip> {
        ensure!(b.len() >= 12 && &b[..4] == b"RIFF" && &b[8..12] == b"WAVE", "not a WAV file");
        let word = |b: &[u8], i: usize| u16::from_le_bytes([b[i], b[i + 1]]);
        let (mut at, mut fmt) = (12, None);
        while at + 8 <= b.len() {
            let size = u32::from_le_bytes([b[at + 4], b[at + 5], b[at + 6], b[at + 7]]) as usize;
            let body = at + 8;
            // A streamed file leaves its data length unset, so a chunk ends with the file at the latest.
            let chunk = &b[body..body.saturating_add(size).min(b.len())];
            match &b[at..at + 4] {
                b"fmt " => {
                    ensure!(chunk.len() >= 16, "a short format chunk");
                    let tag = if word(chunk, 0) == 0xFFFE && chunk.len() >= 26 { word(chunk, 24) } else { word(chunk, 0) };
                    let rate = u32::from_le_bytes([chunk[4], chunk[5], chunk[6], chunk[7]]);
                    fmt = Some((tag, word(chunk, 2) as usize, rate, word(chunk, 14)));
                }
                b"data" => {
                    let (tag, channels, rate, bits) = fmt.context("its data comes before its format")?;
                    ensure!(channels > 0 && rate > 0, "no channels or no rate");
                    let s: Vec<f32> = match (tag, bits) {
                        (1, 16) => chunk.chunks_exact(2).map(|c| i16::from_le_bytes([c[0], c[1]]) as f32 / 32_768.0).collect(),
                        (1, 24) => {
                            let v = |c: &[u8]| i32::from_le_bytes([0, c[0], c[1], c[2]]) as f32 / 2_147_483_648.0;
                            chunk.chunks_exact(3).map(v).collect()
                        }
                        (1, 32) => {
                            let v = |c: &[u8]| i32::from_le_bytes([c[0], c[1], c[2], c[3]]) as f32 / 2_147_483_648.0;
                            chunk.chunks_exact(4).map(v).collect()
                        }
                        (3, 32) => chunk.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect(),
                        _ => bail!("format {tag} of {bits} bits"),
                    };
                    let samples = s.chunks_exact(channels).map(|c| c.iter().sum::<f32>() / channels as f32).collect();
                    return Ok(Clip { rate, samples });
                }
                _ => {}
            }
            at = body.saturating_add(size).saturating_add(size % 2);
        }
        bail!("no sound in it")
    }

    /// The file as 16-bit PCM.
    pub fn pcm16(&self) -> Vec<u8> {
        let body = pcm16(&self.samples);
        let mut b = wav_head(self.rate, Some(body.len() as u32)).to_vec();
        b.extend(body);
        b
    }

    pub fn write(&self, path: &Path) -> Result<()> {
        std::fs::write(path, self.pcm16()).with_context(|| format!("voice: writing {}", path.display()))
    }

    /// The clip at another rate, through a windowed sinc 32 zero crossings to a side.
    pub fn at_rate(&self, rate: u32) -> Clip {
        if rate == self.rate {
            return self.clone();
        }
        use std::f64::consts::PI;
        const SIDE: f64 = 32.0;
        let step = self.rate as f64 / rate as f64;
        // Going down, the band narrows with the new rate so nothing folds back; 0.95 leaves the filter room to fall.
        let band = (1.0 / step).min(1.0) * 0.95;
        let reach = SIDE / band;
        let n = (self.samples.len() as f64 / step).ceil() as usize;
        let value = |i: usize| {
            let at = i as f64 * step;
            let (first, last) = ((at - reach).ceil().max(0.0) as usize, (at + reach).floor() as usize);
            let (mut sum, mut weight) = (0.0, 0.0);
            for (k, s) in self.samples.iter().enumerate().take(last + 1).skip(first) {
                let x = at - k as f64;
                let sinc = if x == 0.0 { 1.0 } else { (PI * x * band).sin() / (PI * x * band) };
                let w = sinc * (0.5 + 0.5 * (PI * x / reach).cos());
                sum += w * *s as f64;
                weight += w;
            }
            // The weights sum to one over a whole window but for its ripple; at an edge the missing half is silence.
            let whole = 1.0 / band;
            (sum / if (weight - whole).abs() < 0.01 * whole { weight } else { whole }) as f32
        };
        Clip { rate, samples: (0..n).map(value).collect() }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tone(rate: u32, hz: f64, n: usize) -> Clip {
        let v = |i: usize| (std::f64::consts::TAU * hz * i as f64 / rate as f64).sin() as f32 * 0.5;
        Clip { rate, samples: (0..n).map(v).collect() }
    }

    #[test]
    fn a_clip_written_reads_back_the_same_to_its_sixteenth_bit() {
        let c = tone(24_000, 330.0, 5_001);
        let back = Clip::parse(&c.pcm16()).unwrap();
        assert_eq!((back.rate, back.samples.len()), (24_000, 5_001));
        assert!(c.samples.iter().zip(&back.samples).all(|(a, b)| (a - b).abs() < 4e-5));
        assert!(Clip::parse(b"RIFF....WAVE").is_err());
    }

    #[test]
    fn a_tone_keeps_its_pitch_across_rates_and_what_cannot_fit_is_gone() {
        for (from, to) in [(24_000, 16_000), (16_000, 24_000), (44_100, 24_000)] {
            let got = tone(from, 1_000.0, from as usize).at_rate(to);
            let want = tone(to, 1_000.0, to as usize);
            assert_eq!(got.samples.len(), to as usize);
            let worst = (2_000..to as usize - 2_000).map(|i| (got.samples[i] - want.samples[i]).abs()).fold(0.0, f32::max);
            assert!(worst < 2e-3, "{from} to {to}: {worst}");
        }
        let gone = tone(24_000, 10_000.0, 24_000).at_rate(16_000);
        assert!(gone.samples[2_000..14_000].iter().all(|v| v.abs() < 2e-3));
    }
}
