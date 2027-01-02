// SPDX-License-Identifier: Apache-2.0
//! Speech back into words: Qwen3-ASR-1.7B (Apache-2.0), the hearing side of Biweave, whole. It never sees the text it is
//! checking, so what it writes down is what was heard.

use std::path::{Path, PathBuf};

use anyhow::{ensure, Context, Result};

use super::kern::{add_bias, gelu, layer_norm, par_rows, Mat};
use super::lm::{Kin, Lm, Shape};
use super::mel::Mel;
use super::store::Store;
use super::text::{Words, ASSISTANT, IM_END, IM_START, NEWLINE, SYSTEM, USER};
use super::wav::Clip;

const RATE: u32 = 16_000;
const BANDS: usize = 128;
const WIDE: usize = 1_024;
const OUT: usize = 2_048;
const VOCAB: usize = 151_936;
/// Channels of the three halving convolutions, and the bands left after them.
const PLANES: usize = 480;
const BANDS_LEFT: usize = BANDS / 8;
/// Mel rows taken at once (one second), and how many of those seconds see one another.
const SECOND: usize = 100;
const TOGETHER: usize = 8;

const AUDIO_START: u32 = 151_669;
const AUDIO_END: u32 = 151_670;
const ASR_TEXT: u32 = 151_704;
const END_OF_TEXT: u32 = 151_643;
/// More tokens than any minute of speech holds.
const MOST: usize = 1_024;

/// A 3x3 convolution over `[band][time][channel]` that halves both, zeros about its edges.
struct Halve {
    /// `[out][3 x 3 x in]`.
    w: Mat,
    b: Vec<f32>,
    inp: usize,
}

impl Halve {
    fn load(s: &Store, name: &str, inp: usize) -> Result<Halve> {
        let w = s.f32s(&format!("{name}.weight"), &[PLANES, inp, 3, 3])?;
        let n = PLANES * inp * 9;
        let v = (0..n).map(|i| w[((i / (9 * inp)) * inp + i % inp) * 9 + i / inp % 9]).collect();
        Ok(Halve { w: Mat::from_f32(PLANES, 9 * inp, v), b: s.f32s(&format!("{name}.bias"), &[PLANES])?, inp })
    }

    fn apply(&self, x: &[f32], bands: usize) -> (Vec<f32>, usize) {
        let t = x.len() / (bands * self.inp);
        let (out_bands, out_t) = (bands.div_ceil(2), t.div_ceil(2));
        let mut y = vec![0.0; out_bands * out_t * PLANES];
        self.w.mul_windows(out_bands * out_t, &mut y, |at, n, s| {
            s.clear();
            for i in at..at + n {
                let (f, t0) = (2 * (i / out_t), 2 * (i % out_t));
                for f in f..f + 3 {
                    for at in t0..t0 + 3 {
                        if (1..=bands).contains(&f) && (1..=t).contains(&at) {
                            s.extend_from_slice(&x[((f - 1) * t + at - 1) * self.inp..][..self.inp]);
                        } else {
                            s.resize(s.len() + self.inp, 0.0);
                        }
                    }
                }
            }
            None
        });
        add_bias(&mut y, &self.b);
        par_rows(&mut y, PLANES, |r| r.iter_mut().for_each(|v| *v = gelu(*v)));
        (y, out_bands)
    }
}

pub struct Ear {
    words: Words,
    mel: Mel,
    halves: [Halve; 3],
    join: Mat,
    lm_in: Lm,
    norm: [Vec<f32>; 2],
    out: [(Mat, Vec<f32>); 2],
    embed: Mat,
    lm: Lm,
    head: Mat,
}

impl Ear {
    /// `dir` is the model as upstream lays it out.
    pub fn open(dir: &Path) -> Result<Ear> {
        let index = std::fs::read(dir.join("model.safetensors.index.json")).context("voice: the ear's index")?;
        let index: serde_json::Value = serde_json::from_slice(&index)?;
        let map = index["weight_map"].as_object().context("voice: the ear's index names no files")?;
        let mut files: Vec<PathBuf> = map.values().filter_map(|v| v.as_str()).map(|n| dir.join(n)).collect();
        files.sort();
        files.dedup();
        let s = Store::open_all(&files.iter().map(PathBuf::as_path).collect::<Vec<_>>())?;
        let at = "thinker.audio_tower";
        let inner = Shape {
            layers: 24,
            hidden: WIDE,
            inner: 4_096,
            heads: 16,
            kv_heads: 16,
            head_dim: 64,
            theta: 10_000.0,
            eps: 1e-5,
            window: None,
            kin: Kin::Ear,
        };
        let outer = Shape {
            layers: 28,
            hidden: OUT,
            inner: 6_144,
            heads: 16,
            kv_heads: 8,
            head_dim: 128,
            theta: 1_000_000.0,
            eps: 1e-6,
            window: None,
            kin: Kin::Qwen3,
        };
        let linear = |n: &str, out, inp| -> Result<(Mat, Vec<f32>)> {
            Ok((s.mat(&format!("{at}.{n}.weight"), out, inp)?, s.f32s(&format!("{at}.{n}.bias"), &[out])?))
        };
        let halve = |n: usize, inp| Halve::load(&s, &format!("{at}.conv2d{n}"), inp);
        Ok(Ear {
            words: Words::open(dir)?,
            mel: Mel::new(RATE, 400, 160, BANDS, 8_000.0),
            halves: [halve(1, 1)?, halve(2, PLANES)?, halve(3, PLANES)?],
            join: s.mat(&format!("{at}.conv_out.weight"), WIDE, PLANES * BANDS_LEFT)?,
            lm_in: Lm::load(&s, at, inner)?,
            norm: [s.f32s(&format!("{at}.ln_post.weight"), &[WIDE])?, s.f32s(&format!("{at}.ln_post.bias"), &[WIDE])?],
            out: [linear("proj1", WIDE, WIDE)?, linear("proj2", OUT, WIDE)?],
            embed: s.mat("thinker.model.embed_tokens.weight", VOCAB, OUT)?,
            lm: Lm::load(&s, "thinker.model", outer)?,
            head: s.mat("thinker.lm_head.weight", VOCAB, OUT)?,
        })
    }

    /// A clip's rows for the language model, thirteen a second.
    fn listen(&self, clip: &Clip) -> Result<Vec<f32>> {
        let wav = clip.at_rate(RATE).samples;
        ensure!(wav.len() > 800, "voice: a clip of {} samples is too short to hear", wav.len());
        let mut mel = self.mel.bands(&wav, 200, |e| e);
        mel.truncate(wav.len() / 160 * BANDS);
        mel.iter_mut().for_each(|v| *v = v.max(1e-10).log10());
        let floor = mel.iter().copied().fold(f32::NEG_INFINITY, f32::max) - 8.0;
        mel.iter_mut().for_each(|v| *v = (v.max(floor) + 4.0) / 4.0);

        let mut rows = Vec::new();
        for second in mel.chunks(SECOND * BANDS) {
            let t = second.len() / BANDS;
            let mut x: Vec<f32> = (0..BANDS * t).map(|i| second[i % t * BANDS + i / t]).collect();
            let mut bands = BANDS;
            for h in &self.halves {
                (x, bands) = h.apply(&x, bands);
            }
            let t = x.len() / (bands * PLANES);
            let flat: Vec<f32> = (0..t * PLANES * bands)
                .map(|i| x[(i % bands * t + i / (PLANES * bands)) * PLANES + i / bands % PLANES])
                .collect();
            let mut y = Vec::new();
            self.join.mul(&flat, &mut y);
            for (t, row) in y.chunks_exact_mut(WIDE).enumerate() {
                for i in 0..WIDE / 2 {
                    let turn = t as f64 * (-(10_000f64.ln()) / (WIDE / 2 - 1) as f64 * i as f64).exp();
                    row[i] += turn.sin() as f32;
                    row[WIDE / 2 + i] += turn.cos() as f32;
                }
            }
            rows.extend(y);
        }
        for block in rows.chunks_mut(TOGETHER * 13 * WIDE) {
            self.lm_in.forward(&mut self.lm_in.cache(), block);
        }
        layer_norm(&mut rows, &self.norm[0], &self.norm[1], 1e-5);
        let (mut a, mut b) = (Vec::new(), Vec::new());
        self.out[0].0.mul(&rows, &mut a);
        add_bias(&mut a, &self.out[0].1);
        par_rows(&mut a, WIDE, |r| r.iter_mut().for_each(|v| *v = gelu(*v)));
        self.out[1].0.mul(&a, &mut b);
        add_bias(&mut b, &self.out[1].1);
        Ok(b)
    }

    /// The words of a clip, its language named.
    pub fn hear(&self, clip: &Clip, language: &str) -> Result<String> {
        let sound = self.listen(clip)?;
        let mut x = Vec::new();
        let put = |x: &mut Vec<f32>, ids: &[u32]| ids.iter().for_each(|&i| x.extend(self.embed.row(i as usize)));
        put(&mut x, &[IM_START, SYSTEM, NEWLINE, IM_END, NEWLINE, IM_START, USER, NEWLINE, AUDIO_START]);
        x.extend(sound);
        put(&mut x, &[AUDIO_END, IM_END, NEWLINE, IM_START, ASSISTANT, NEWLINE]);
        put(&mut x, &self.words.encode(&format!("language {language}"))?);
        put(&mut x, &[ASR_TEXT]);
        let mut cache = self.lm.cache();
        let (mut said, mut score) = (Vec::new(), Vec::new());
        while said.len() < MOST {
            self.lm.forward(&mut cache, &mut x);
            self.head.mul(&x[x.len() - OUT..], &mut score);
            let best = (0..VOCAB).fold(0, |a, b| if score[b] > score[a] { b } else { a });
            if [IM_END, END_OF_TEXT].contains(&(best as u32)) {
                break;
            }
            said.push(best as u32);
            x = self.embed.row(best);
        }
        self.words.decode(&said)
    }
}
