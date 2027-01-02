// SPDX-License-Identifier: Apache-2.0
//! The talker: text and a voice into frames of the codec, twelve and a half a second.
//!
//! Each step reads two tracks summed into one row, the words on one and the sound so far on the other. The talker
//! chooses the frame's first code; the code predictor, a smaller stack started afresh each frame, chooses the other
//! fifteen from the talker's own state; the sixteen codes and the next word make the next row.

use std::path::Path;

use anyhow::{anyhow, ensure, Context, Result};
use rand_chacha::rand_core::{Rng, SeedableRng};
use rand_chacha::ChaCha20Rng;

use super::codec::{Frame, BOOKS, CODES};
use super::kern::{add_bias, silu, softmax, Mat};
use super::lm::{Cache, Kin, Lm, Shape};
use super::pace::Pace;
use super::speaker::SPEAKER;
use super::store::Store;
use super::text::{Words, ASSISTANT, IM_END, IM_START, NEWLINE, TTS_BOS, TTS_EOS, TTS_PAD, USER};

/// The talker by its published name: a voice made for one is not another's.
pub const TALKER: &str = "Qwen3-TTS-12Hz-1.7B-Base";

pub(super) const WIDE: usize = 2_048;
pub(super) const SMALL: usize = 1_024;
const TEXT_VOCAB: usize = 151_936;
pub(super) const SOUND_VOCAB: usize = 3_072;

const SOUND_PAD: usize = 2_148;
const SOUND_BOS: usize = 2_149;
pub(super) const SOUND_EOS: usize = 2_150;
const THINK: usize = 2_154;
const NO_THINK: usize = 2_155;
const THINK_BOS: usize = 2_156;
const THINK_EOS: usize = 2_157;

/// The languages the talker was taught, and the token that names each.
pub const LANGUAGES: [(&str, usize); 10] = [
    ("english", 2_050),
    ("german", 2_053),
    ("spanish", 2_054),
    ("chinese", 2_055),
    ("japanese", 2_058),
    ("french", 2_061),
    ("korean", 2_064),
    ("russian", 2_069),
    ("italian", 2_070),
    ("portuguese", 2_071),
];

/// How a code is drawn.
#[derive(Clone, Copy, Debug)]
pub struct Draw {
    pub temperature: f32,
    pub top_k: usize,
    pub top_p: f32,
}

/// Upstream's own settings (its `generation_config.json`), and a seed, so the same words come out the same way twice.
#[derive(Clone, Copy, Debug)]
pub struct Manner {
    pub first: Draw,
    pub rest: Draw,
    /// Pushes down a first code already used; 1 leaves it be.
    pub repeat: f32,
    pub seed: u64,
    pub max_frames: usize,
}

impl Default for Manner {
    fn default() -> Manner {
        let d = Draw { temperature: 0.9, top_k: 50, top_p: 1.0 };
        Manner { first: d, rest: d, repeat: 1.05, seed: 0, max_frames: 8_192 }
    }
}

/// What the talker needs to speak as someone.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Voice {
    /// The speaker encoder's vector; empty for a talker that is told who to be.
    pub speaker: Vec<f32>,
    /// Who to be, in words: for the talker that designs voices.
    pub described: Option<String>,
    /// A clip of them, as its words and its codes: with one, the talker goes on from it in the same voice.
    pub said: Option<(String, Vec<Frame>)>,
    /// Its own tone, in dB at each of [`super::breath::TONE_HZ`]; none when empty.
    pub tone: Vec<f32>,
    /// Its own pace; the talker's when there is none.
    pub pace: Option<Pace>,
}

/// Whether the words come a step at a time beside the sound, or all before it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Track {
    Beside,
    Before,
}

pub struct Talker {
    words: Words,
    text: Mat,
    /// The words' way into the talker's width, two layers about a SiLU.
    into: [(Mat, Vec<f32>); 2],
    pub(super) sound: Mat,
    pub(super) lm: Lm,
    pub(super) head: Mat,
    /// The code predictor: its way in, its stack, and an embedding and a head for each of the fifteen codes it chooses.
    pub(super) narrow: (Mat, Vec<f32>),
    pub(super) small: Lm,
    pub(super) rest: Vec<(Mat, Mat)>,
}

/// One utterance as it is spoken.
pub struct Speech {
    manner: Manner,
    rng: ChaCha20Rng,
    cache: Cache,
    small: Cache,
    /// What is still to be read before the first frame.
    unread: Vec<f32>,
    /// The words still to come, a row each, then `pad` for ever.
    ahead: std::vec::IntoIter<Vec<f32>>,
    pad: Vec<f32>,
    /// The talker's state at the last step.
    state: Vec<f32>,
    used: Vec<bool>,
    pub frames: usize,
    pub ended: bool,
}

/// What one turn brought a speech.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Turn {
    /// Still reading the voice and the words.
    Reading,
    Frame(Frame),
    /// The words are spoken.
    Ended,
}

/// Steps of its prompt a speech reads in a turn it shares, so one that joins never makes the others wait long.
const READ: usize = 24;

impl Talker {
    /// `dir` holds upstream's `vocab.json` and `merges.txt`.
    pub fn load(s: &Store, dir: &Path) -> Result<Talker> {
        let big = Shape {
            layers: 28,
            hidden: WIDE,
            inner: 6_144,
            heads: 16,
            kv_heads: 8,
            head_dim: 128,
            theta: 1_000_000.0,
            eps: 1e-6,
            window: None,
            kin: Kin::Qwen3,
        };
        let small = Shape { layers: 5, hidden: SMALL, inner: 3_072, ..big };
        let linear = |n: &str, out, inp| -> Result<(Mat, Vec<f32>)> {
            Ok((s.mat(&format!("talker.{n}.weight"), out, inp)?, s.f32s(&format!("talker.{n}.bias"), &[out])?))
        };
        let m = |n: String, r, c| s.mat(&format!("talker.{n}.weight"), r, c);
        Ok(Talker {
            words: Words::open(dir)?,
            text: m("model.text_embedding".into(), TEXT_VOCAB, WIDE)?,
            into: [linear("text_projection.linear_fc1", WIDE, WIDE)?, linear("text_projection.linear_fc2", WIDE, WIDE)?],
            sound: m("model.codec_embedding".into(), SOUND_VOCAB, WIDE)?,
            lm: Lm::load(s, "talker.model", big)?,
            head: m("codec_head".into(), SOUND_VOCAB, WIDE)?,
            narrow: linear("code_predictor.small_to_mtp_projection", SMALL, WIDE)?,
            small: Lm::load(s, "talker.code_predictor.model", small)?,
            rest: (0..BOOKS - 1)
                .map(|i| {
                    Ok((
                        m(format!("code_predictor.model.codec_embedding.{i}"), CODES, WIDE)?,
                        m(format!("code_predictor.lm_head.{i}"), CODES, SMALL)?,
                    ))
                })
                .collect::<Result<_>>()?,
        })
    }

    /// The rows the words make.
    fn words(&self, ids: &[u32]) -> Vec<Vec<f32>> {
        let mut x: Vec<f32> = ids.iter().flat_map(|&i| self.text.row(i as usize)).collect();
        let mut y = Vec::new();
        self.into[0].0.mul(&x, &mut y);
        add_bias(&mut y, &self.into[0].1);
        y.iter_mut().for_each(|v| *v = silu(*v));
        self.into[1].0.mul(&y, &mut x);
        add_bias(&mut x, &self.into[1].1);
        x.chunks_exact(WIDE).map(<[f32]>::to_vec).collect()
    }

    /// A frame's row: its sixteen codes' embeddings summed onto `row`.
    pub(super) fn add_frame(&self, f: &Frame, row: &mut [f32]) {
        self.sound.add_row(f[0] as usize, row);
        self.rest.iter().zip(&f[1..]).for_each(|((e, _), &c)| e.add_row(c as usize, row));
    }

    /// The row a speaker stands in when nobody is described: after the role's three and the language's tag.
    pub(super) fn who_row(&self, language: &str) -> usize {
        3 + if language.eq_ignore_ascii_case("auto") { 3 } else { 4 }
    }

    /// The row of a step with no word beside it.
    pub(super) fn pad_row(&self) -> Vec<f32> {
        self.words(&[TTS_PAD]).concat()
    }

    /// Everything before the first frame, and the words left to lay beside the frames.
    pub(super) fn prompt(&self, text: &str, voice: &Voice, language: Option<&str>, track: Track) -> Result<(Vec<f32>, Vec<Vec<f32>>)> {
        let spoken_for = [0, SPEAKER].contains(&voice.speaker.len()) && (voice.described.is_some() || !voice.speaker.is_empty());
        ensure!(spoken_for, "voice: a voice is a speaker of {SPEAKER} values, or a description; this is {} and none", voice.speaker.len());
        let mut ids = self.words.encode(text.trim())?;
        ensure!(!ids.is_empty(), "voice: nothing to say");
        let special = self.words(&[IM_START, ASSISTANT, NEWLINE, TTS_PAD, TTS_BOS, TTS_EOS]);
        let (role, marks) = special.split_at(3);
        let (pad, bos, eos) = (&marks[0], &marks[1], &marks[2]);

        // The role, then the tag: the language (or none), who speaks, and a pad, under padding closed by the words' start.
        let mut x: Vec<f32> = Vec::new();
        if let Some(d) = &voice.described {
            let mut told = vec![IM_START, USER, NEWLINE];
            told.extend(self.words.encode(d.trim())?);
            told.extend([IM_END, NEWLINE]);
            x.extend(self.words(&told).concat());
        }
        x.extend(role.concat());
        let mut tag = match language.map(str::to_lowercase).as_deref() {
            None | Some("auto") => vec![NO_THINK, THINK_BOS, THINK_EOS],
            Some(l) => {
                let id = LANGUAGES.iter().find(|(n, _)| *n == l).with_context(|| format!("voice: no language {l:?}"))?.1;
                vec![THINK, THINK_BOS, id, THINK_EOS]
            }
        };
        let who = if voice.speaker.is_empty() { usize::MAX } else { tag.len() };
        if who == tag.len() {
            tag.push(0);
        }
        tag.push(SOUND_PAD);
        for (i, &id) in tag.iter().enumerate() {
            let mut row = if i + 1 < tag.len() { pad.clone() } else { bos.clone() };
            if i == who {
                row.iter_mut().zip(&voice.speaker).for_each(|(r, s)| *r += s);
            } else {
                self.sound.add_row(id, &mut row);
            }
            x.extend_from_slice(&row);
        }

        // The sound track: its start, and the clip's frames where there is one. The words beside it: the clip's, ours, the end.
        let none = Vec::new();
        let said = match &voice.said {
            Some((w, frames)) => {
                ids.splice(0..0, self.words.encode(w.trim())?);
                frames
            }
            None => &none,
        };
        let mut words = self.words(&ids);
        words.push(eos.clone());
        let mut sound = vec![vec![0.0; WIDE]; 1 + said.len()];
        self.sound.add_row(SOUND_BOS, &mut sound[0]);
        for (row, f) in sound[1..].iter_mut().zip(said) {
            ensure!(f.iter().all(|&c| (c as usize) < CODES), "voice: the voice's clip holds a code that is none");
            self.add_frame(f, row);
        }
        if track == Track::Before {
            for mut w in words.drain(..) {
                self.sound.add_row(SOUND_PAD, &mut w);
                x.extend_from_slice(&w);
            }
        }
        let mut words = words.into_iter();
        for mut row in sound {
            let w = words.next();
            row.iter_mut().zip(w.as_ref().unwrap_or(pad)).for_each(|(r, w)| *r += w);
            x.extend_from_slice(&row);
        }
        Ok((x, words.collect()))
    }

    /// A speech ready to take its turns.
    pub fn speak(&self, text: &str, voice: &Voice, language: Option<&str>, track: Track, manner: Manner) -> Result<Speech> {
        let (unread, ahead) = self.prompt(text, voice, language, track)?;
        Ok(Speech {
            manner,
            rng: ChaCha20Rng::seed_from_u64(manner.seed),
            cache: self.lm.cache(),
            small: self.small.cache(),
            unread,
            ahead: ahead.into_iter(),
            pad: self.pad_row(),
            state: Vec::new(),
            used: vec![false; CODES],
            frames: 0,
            ended: false,
        })
    }

    /// The next frame of one speech, or `None` when its words are spoken.
    pub fn frame(&self, s: &mut Speech) -> Result<Option<Frame>> {
        loop {
            match self.turn(&mut [s]).pop().expect("voice: a turn for each speech")? {
                Turn::Reading => {}
                Turn::Frame(f) => return Ok(Some(f)),
                Turn::Ended => return Ok(None),
            }
        }
    }

    /// One turn for every speech together: those still reading read on, and those that speak each say a frame. Each says
    /// what it would have said alone.
    pub fn turn(&self, all: &mut [&mut Speech]) -> Vec<Result<Turn>> {
        let mut out: Vec<Result<Turn>> = all.iter().map(|s| Ok(if s.ended { Turn::Ended } else { Turn::Reading })).collect();
        let mut speaking: Vec<usize> = Vec::new();
        for (i, s) in all.iter_mut().enumerate() {
            if s.ended || !s.unread.is_empty() {
                continue;
            }
            if s.frames == s.manner.max_frames {
                s.ended = true;
                out[i] = Err(anyhow!("voice: {} frames and no end to the words", s.frames));
            } else {
                speaking.push(i);
            }
        }
        let mut frames = self.first_codes(all, &mut speaking, &mut out);
        self.other_codes(all, &speaking, &mut frames);

        // The next row of each that spoke, and the next stretch of each that reads, through the talker together.
        let reads = if all.len() == 1 { usize::MAX } else { READ };
        let (mut x, mut steps) = (Vec::new(), vec![0; all.len()]);
        for (&i, f) in speaking.iter().zip(&frames) {
            out[i] = Ok(Turn::Frame(*f));
        }
        for (i, s) in all.iter_mut().enumerate() {
            if let Ok(Turn::Frame(f)) = &out[i] {
                let mut row = s.ahead.next().unwrap_or_else(|| s.pad.clone());
                self.add_frame(f, &mut row);
                x.extend(row);
                (steps[i], s.frames) = (1, s.frames + 1);
            } else if !s.ended && !s.unread.is_empty() {
                steps[i] = (s.unread.len() / WIDE).min(reads);
                x.extend(s.unread.drain(..steps[i] * WIDE));
            }
        }
        let mut caches: Vec<&mut Cache> = all.iter_mut().map(|s| &mut s.cache).collect();
        self.lm.walk(&mut caches, &steps, &mut x);
        let mut at = 0;
        for (s, n) in all.iter_mut().zip(steps).filter(|(_, n)| *n > 0) {
            at += n * WIDE;
            s.state.clear();
            s.state.extend_from_slice(&x[at - WIDE..at]);
        }
        out
    }

    /// The first code of each that speaks; those whose words are spoken leave `speaking`.
    fn first_codes(&self, all: &mut [&mut Speech], speaking: &mut Vec<usize>, out: &mut [Result<Turn>]) -> Vec<Frame> {
        let states: Vec<f32> = speaking.iter().flat_map(|&i| all[i].state.iter().copied()).collect();
        let (mut scores, mut frames) = (Vec::new(), Vec::new());
        self.head.mul(&states, &mut scores);
        let mut score = scores.chunks_exact_mut(SOUND_VOCAB);
        speaking.retain(|&i| {
            let (s, score) = (&mut all[i], score.next().expect("voice: a score for each speech"));
            for (v, _) in score.iter_mut().zip(&s.used).filter(|(_, used)| **used) {
                *v = if *v < 0.0 { *v * s.manner.repeat } else { *v / s.manner.repeat };
            }
            // Only the codec's codes and the end may come, and the end not before the second frame is out.
            let end = if s.frames < 2 { f32::NEG_INFINITY } else { score[SOUND_EOS] };
            score[CODES..].fill(f32::NEG_INFINITY);
            score[SOUND_EOS] = end;
            let first = draw(score, s.manner.first, &mut s.rng);
            if first == SOUND_EOS {
                s.ended = true;
                out[i] = Ok(Turn::Ended);
                return false;
            }
            s.used[first] = true;
            frames.push([0; BOOKS]);
            frames.last_mut().expect("just pushed")[0] = first as u16;
            true
        });
        frames
    }

    /// The other fifteen codes of each frame, one after another.
    fn other_codes(&self, all: &mut [&mut Speech], speaking: &[usize], frames: &mut [Frame]) {
        if speaking.is_empty() {
            return;
        }
        let mut x = Vec::new();
        for (&i, f) in speaking.iter().zip(frames.iter()) {
            all[i].small.clear();
            x.extend_from_slice(&all[i].state);
            x.extend(self.sound.row(f[0] as usize));
        }
        let (mut h, mut scores) = (Vec::new(), Vec::new());
        for (n, (embed, head)) in self.rest.iter().enumerate() {
            self.narrow.0.mul(&x, &mut h);
            add_bias(&mut h, &self.narrow.1);
            let steps = if n == 0 { 2 } else { 1 };
            let mut small: Vec<&mut Cache> = Vec::new();
            for (i, s) in all.iter_mut().enumerate() {
                if speaking.contains(&i) {
                    small.push(&mut s.small);
                }
            }
            self.small.walk(&mut small, &vec![steps; speaking.len()], &mut h);
            let last: Vec<f32> = h.chunks_exact(steps * SMALL).flat_map(|h| h[(steps - 1) * SMALL..].iter().copied()).collect();
            head.mul(&last, &mut scores);
            x.clear();
            for ((&i, f), score) in speaking.iter().zip(frames.iter_mut()).zip(scores.chunks_exact_mut(CODES)) {
                let s = &mut all[i];
                let c = draw(score, s.manner.rest, &mut s.rng);
                f[n + 1] = c as u16;
                x.extend(embed.row(c));
            }
        }
    }
}

/// Draws an index by its score: cut to the best `top_k`, then to the fewest that hold `top_p` of the chance. A
/// temperature of zero takes the best.
fn draw(score: &mut [f32], d: Draw, rng: &mut ChaCha20Rng) -> usize {
    let best = |s: &[f32]| (0..s.len()).fold(0, |a, b| if s[b] > s[a] { b } else { a });
    if d.temperature <= 0.0 {
        return best(score);
    }
    let mut keep: Vec<usize> = (0..score.len()).filter(|&i| score[i] > f32::NEG_INFINITY).collect();
    keep.sort_unstable_by(|&a, &b| score[b].total_cmp(&score[a]).then(a.cmp(&b)));
    if d.top_k > 0 {
        keep.truncate(d.top_k);
    }
    let mut p: Vec<f32> = keep.iter().map(|&i| score[i] / d.temperature).collect();
    softmax(&mut p);
    if d.top_p < 1.0 {
        let mut sum = 0.0;
        let held = p.iter().take_while(|&&v| {
            let before = sum;
            sum += v;
            before < d.top_p
        });
        let n = held.count().max(1);
        p.truncate(n);
    }
    let total: f64 = p.iter().map(|&v| v as f64).sum();
    let mut at = (rng.next_u64() >> 11) as f64 / (1u64 << 53) as f64 * total;
    for (&i, &v) in keep.iter().zip(&p) {
        at -= v as f64;
        if at < 0.0 {
            return i;
        }
    }
    keep[p.len() - 1]
}
