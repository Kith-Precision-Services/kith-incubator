// SPDX-License-Identifier: Apache-2.0
//! Sound as its energy in each mel band, a row for every hop.

use super::kern::Mat;

/// Slaney's mel scale: even below 1 kHz, logarithmic above.
fn to_mel(hz: f64) -> f64 {
    if hz < 1_000.0 { hz * 3.0 / 200.0 } else { 15.0 + (hz / 1_000.0).ln() * 27.0 / 6.4f64.ln() }
}

fn to_hz(mel: f64) -> f64 {
    if mel < 15.0 { mel * 200.0 / 3.0 } else { 1_000.0 * ((mel - 15.0) * 6.4f64.ln() / 27.0).exp() }
}

/// Where each band begins, where it is highest and where it ends: every three that stand together.
fn edges(bands: usize, top_hz: f64) -> Vec<f64> {
    (0..bands + 2).map(|i| to_hz(to_mel(top_hz) * i as f64 / (bands + 1) as f64)).collect()
}

/// The middle of each band, in Hz.
pub fn middles(bands: usize, top_hz: f64) -> Vec<f64> {
    edges(bands, top_hz)[1..=bands].to_vec()
}

pub struct Mel {
    pub n_fft: usize,
    pub hop: usize,
    pub bands: usize,
    /// The windowed transform itself, a cosine and a sine row for each frequency. At these sizes the plain product costs
    /// less than the voice's smallest layer, so there is no fast transform to carry.
    dft: Mat,
    /// `[band][frequency]`, each band's area one.
    bank: Mat,
}

impl Mel {
    pub fn new(rate: u32, n_fft: usize, hop: usize, bands: usize, top_hz: f64) -> Mel {
        use std::f64::consts::TAU;
        let bins = n_fft / 2 + 1;
        let mut dft = Vec::with_capacity(2 * bins * n_fft);
        for part in 0..2 * bins {
            for n in 0..n_fft {
                let hann = 0.5 - 0.5 * (TAU * n as f64 / n_fft as f64).cos();
                let turn = TAU * ((part / 2 * n) % n_fft) as f64 / n_fft as f64;
                dft.push((hann * if part % 2 == 0 { turn.cos() } else { turn.sin() }) as f32);
            }
        }
        let edge = edges(bands, top_hz);
        let mut bank = Vec::with_capacity(bands * bins);
        for e in edge.windows(3) {
            for bin in 0..bins {
                let hz = bin as f64 * rate as f64 / n_fft as f64;
                let slope = ((hz - e[0]) / (e[1] - e[0])).min((e[2] - hz) / (e[2] - e[1]));
                bank.push((slope.max(0.0) * 2.0 / (e[2] - e[0])) as f32);
            }
        }
        Mel { n_fft, hop, bands, dft: Mat::from_f32(2 * bins, n_fft, dft), bank: Mat::from_f32(bands, bins, bank) }
    }

    /// The energy of each frequency (`n_fft / 2 + 1` of them) in every whole window, `pad` samples mirrored onto each end.
    pub fn energies(&self, wav: &[f32], pad: usize) -> Vec<f32> {
        let n = wav.len();
        let mirrored = (0..pad).map(|i| wav[pad - i]).chain(wav.iter().copied()).chain((0..pad).map(|i| wav[n - 2 - i]));
        let x: Vec<f32> = mirrored.collect();
        let rows = if x.len() < self.n_fft { 0 } else { (x.len() - self.n_fft) / self.hop + 1 };
        let mut parts = vec![0.0; rows * self.dft.rows];
        self.dft.mul_windows(rows, &mut parts, |t0, n, s| {
            s.clear();
            (t0..t0 + n).for_each(|t| s.extend_from_slice(&x[t * self.hop..][..self.n_fft]));
            None
        });
        parts.chunks_exact(2).map(|c| c[0] * c[0] + c[1] * c[1]).collect()
    }

    /// A row of bands for every whole window: each frequency's energy goes through `weigh` before the bands gather it.
    pub fn bands(&self, wav: &[f32], pad: usize, weigh: impl Fn(f32) -> f32) -> Vec<f32> {
        let energy: Vec<f32> = self.energies(wav, pad).into_iter().map(weigh).collect();
        let mut out = Vec::new();
        self.bank.mul(&energy, &mut out);
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_pure_tone_lands_in_its_own_band() {
        let m = Mel::new(24_000, 1_024, 256, 128, 12_000.0);
        for hz in [220.0f64, 1_000.0, 4_000.0] {
            let wav: Vec<f32> = (0..24_000).map(|n| (std::f64::consts::TAU * hz * n as f64 / 24_000.0).sin() as f32).collect();
            let b = m.bands(&wav, 384, f32::sqrt);
            assert_eq!(b.len() / 128, (24_000 + 768 - 1_024) / 256 + 1);
            let row = &b[40 * 128..41 * 128];
            let top = (0..128).max_by(|&i, &j| row[i].total_cmp(&row[j])).unwrap();
            let want = to_mel(hz) / to_mel(12_000.0) * 129.0 - 1.0;
            assert!((top as f64 - want).abs() <= 1.0, "{hz} Hz in band {top}, not {want}");
        }
    }
}
