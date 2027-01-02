// SPDX-License-Identifier: Apache-2.0
//! Where to breathe, and what a breath should sound like at its edges: the parts of speaking with one right answer, kept
//! outside the model.
//!
//! A talker that speaks a long passage in one breath grows duller as it goes. Spoken a sentence or two at a time, each
//! breath begins as fresh as the first. And now and then a speech loses its way and never ends; how long these words
//! can take, and how speech moves, say when that has happened.

use super::codec::{Frame, RATE};

/// The longest breath, in characters: about ten seconds, where a voice is still as bright as it began.
const LONG: usize = 160;
/// A sentence longer than this is breathed at a comma.
const TOO_LONG: usize = 260;
const BETWEEN_SENTENCES: f64 = 0.38;
const BETWEEN_PARAGRAPHS: f64 = 0.7;
const AT_A_COMMA: f64 = 0.18;

/// Words said in one breath, and the silence after them.
#[derive(Clone, Debug, PartialEq)]
pub struct Breath {
    pub text: String,
    pub rest_s: f64,
}

/// Words whose full stop ends no sentence.
const SHORT: [&str; 31] = [
    "mr", "mrs", "ms", "dr", "prof", "sr", "jr", "st", "ave", "rd", "no", "nos", "vs", "etc", "inc", "ltd", "co", "fig", "sec", "vol",
    "approx", "dept", "est", "gen", "gov", "rev", "sgt", "capt", "lt", "col", "mt",
];

/// A text cut where a reader would breathe.
pub fn breaths(text: &str) -> Vec<Breath> {
    let mut out: Vec<Breath> = Vec::new();
    for paragraph in text.split("\n\n").map(str::trim).filter(|p| !p.is_empty()) {
        let mut now = String::new();
        for s in sentences(paragraph).into_iter().flat_map(at_commas) {
            if !now.is_empty() && now.chars().count() + s.chars().count() + 1 > LONG {
                out.push(rest(std::mem::take(&mut now), BETWEEN_SENTENCES));
            }
            if !now.is_empty() {
                now.push(' ');
            }
            now.push_str(&s);
        }
        out.push(rest(now, BETWEEN_PARAGRAPHS));
    }
    if let Some(b) = out.last_mut() {
        b.rest_s = 0.0;
    }
    out
}

fn rest(text: String, rest_s: f64) -> Breath {
    let ends = text.trim_end_matches(['"', '\u{201d}', '\'', '\u{2019}', ')']).ends_with(['.', '!', '?', '\u{2026}', ':']);
    Breath { rest_s: if ends || rest_s == BETWEEN_PARAGRAPHS { rest_s } else { AT_A_COMMA }, text }
}

fn sentences(p: &str) -> Vec<String> {
    let c: Vec<char> = p.chars().collect();
    let (mut out, mut from, mut i) = (Vec::new(), 0, 0);
    while i < c.len() {
        if !matches!(c[i], '.' | '!' | '?' | '\u{2026}' | '\u{3002}' | '\u{ff01}' | '\u{ff1f}') {
            i += 1;
            continue;
        }
        let stop = i;
        while i < c.len() && !c[i].is_whitespace() && !c[i].is_alphanumeric() {
            i += 1;
        }
        let wide = matches!(c[stop], '\u{3002}' | '\u{ff01}' | '\u{ff1f}');
        let spaced = i == c.len() || c[i].is_whitespace();
        let next = c[i..].iter().find(|c| !c.is_whitespace());
        let begins = next.is_none_or(|n| !n.is_lowercase());
        if wide || (spaced && begins && !(c[stop] == '.' && i < c.len() && is_short(&c[from..stop]))) {
            out.push(c[from..i].iter().collect::<String>().trim().to_string());
            from = i;
        }
    }
    out.push(c[from..].iter().collect::<String>().trim().to_string());
    out.retain(|s| !s.is_empty());
    out
}

/// Whether what stands before a full stop is a short form or an initial, and the stop its own.
fn is_short(before: &[char]) -> bool {
    let word: String = before.iter().rev().take_while(|c| !c.is_whitespace()).collect::<Vec<_>>().into_iter().rev().collect();
    let word = word.trim_start_matches(|c: char| !c.is_alphanumeric()).to_lowercase();
    SHORT.contains(&word.as_str()) || word.chars().count() == 1 && word.chars().all(char::is_alphabetic) || word.contains('.') && word.chars().all(|c| c.is_alphabetic() || c == '.')
}

/// A sentence too long for one breath, cut at the mark nearest its middle, and again while it must be.
fn at_commas(s: String) -> Vec<String> {
    let n = s.chars().count();
    if n <= TOO_LONG {
        return vec![s];
    }
    let c: Vec<char> = s.chars().collect();
    let spaced = |i: usize| c.get(i + 1).is_some_and(|c| c.is_whitespace());
    let marks = (40..n - 40).filter(|&i| matches!(c[i], ',' | ';' | ':' | '\u{2014}') && spaced(i));
    let nearest = |at: Box<dyn Iterator<Item = usize> + '_>| at.min_by_key(|i| i.abs_diff(n / 2));
    let cut = nearest(Box::new(marks)).or_else(|| nearest(Box::new((0..n).filter(|&i| c[i].is_whitespace()))));
    match cut {
        Some(i) => {
            let half = |r: std::ops::Range<usize>| c[r].iter().collect::<String>().trim().to_string();
            [half(0..i + 1), half(i + 1..n)].into_iter().flat_map(at_commas).collect()
        }
        None => vec![s],
    }
}

/// Whether a speech has lost its way.
#[derive(Clone, Debug)]
pub struct Bounds {
    /// The fewest and the most frames these words can take.
    pub least: usize,
    pub most: usize,
}

impl Bounds {
    /// A reader says some fifteen letters a second. Digits and signs are words, each many letters long when said. The most
    /// is three times an ordinary reading, the least a third of one.
    pub fn of(text: &str) -> Bounds {
        let letters = text.chars().filter(|c| c.is_alphabetic()).count() as f64;
        let wide = text.chars().filter(|c| c.is_alphabetic() && (*c as u32) > 0x2e80).count() as f64;
        let said = text.chars().filter(|c| c.is_numeric() || "$%&@#/+=<>*".contains(*c)).count() as f64;
        let seconds = (letters + 3.0 * wide) / 15.0 + said * 0.45;
        Bounds { least: (seconds / 3.0 * 12.5) as usize, most: ((2.0 + 3.0 * seconds) * 12.5) as usize }
    }

    /// Lost: past any length these words could have, or ended before they could have been said, or going round and round.
    pub fn lost(&self, frames: &[Frame], ended: bool) -> Option<&'static str> {
        if frames.len() > self.most {
            Some("it ran on past its words")
        } else if ended && frames.len() < self.least {
            Some("it ended before its words")
        } else if circling(frames) {
            Some("it went round and round")
        } else {
            None
        }
    }
}

/// Frames over which speech is asked to keep moving, and how few sounds in them is going in circles.
pub const ROUND: usize = 50;
const FEW: usize = 16;

/// Speech is always on its way somewhere: four seconds of it hold many first codes. A loop holds a handful.
fn circling(frames: &[Frame]) -> bool {
    frames.len() >= ROUND && variety(&frames[frames.len() - ROUND..]) < FEW
}

/// How many first codes a run of frames holds.
fn variety(frames: &[Frame]) -> usize {
    let mut firsts: Vec<u16> = frames.iter().map(|f| f[0]).collect();
    firsts.sort_unstable();
    firsts.dedup();
    firsts.len()
}

/// The least variety any four seconds of these frames hold: what the line between speech and a loop is drawn from.
pub fn least_variety(frames: &[Frame]) -> Option<usize> {
    frames.windows(ROUND).map(variety).min()
}

/// One stage of a filter, a few sums a sample: its coefficients, and the last two samples in and out.
#[derive(Clone, Debug)]
struct Stage {
    b: [f64; 3],
    a: [f64; 2],
    x: [f64; 2],
    y: [f64; 2],
}

impl Stage {
    /// Everything above `hz` lifted by `db`, half of it at `hz`.
    fn shelf(hz: f64, db: f64) -> Stage {
        let amp = 10f64.powf(db / 40.0);
        let w = std::f64::consts::TAU * hz / RATE as f64;
        let (cos, alpha) = (w.cos(), w.sin() / 2.0 * std::f64::consts::SQRT_2);
        let (up, down, slope) = (amp + 1.0, amp - 1.0, 2.0 * amp.sqrt() * alpha);
        let a0 = up - down * cos + slope;
        Stage {
            b: [amp * (up + down * cos + slope) / a0, -2.0 * amp * (down + up * cos) / a0, amp * (up + down * cos - slope) / a0],
            a: [2.0 * (down - up * cos) / a0, (up - down * cos - slope) / a0],
            x: [0.0; 2],
            y: [0.0; 2],
        }
    }

    /// `db` at `hz`, falling away on either side: `narrow` is how many times its own width `hz` is.
    fn hill(hz: f64, narrow: f64, db: f64) -> Stage {
        let amp = 10f64.powf(db / 40.0);
        let w = std::f64::consts::TAU * hz / RATE as f64;
        let (cos, alpha) = (w.cos(), w.sin() / (2.0 * narrow));
        let a0 = 1.0 + alpha / amp;
        let (b, a) = ([(1.0 + alpha * amp) / a0, -2.0 * cos / a0, (1.0 - alpha * amp) / a0], [-2.0 * cos / a0, (1.0 - alpha / amp) / a0]);
        Stage { b, a, x: [0.0; 2], y: [0.0; 2] }
    }

    fn step(&mut self, x: f64) -> f64 {
        let y = self.b[0] * x + self.b[1] * self.x[0] + self.b[2] * self.x[1] - self.a[0] * self.y[0] - self.a[1] * self.y[1];
        (self.x, self.y) = ([x, self.x[0]], [y, self.y[0]]);
        y
    }

    /// What it does to a tone of `hz`, in dB.
    fn at(&self, hz: f64) -> f64 {
        let w = std::f64::consts::TAU * hz / RATE as f64;
        let size = |c: [f64; 3]| {
            let (re, im) = (c[0] + c[1] * w.cos() + c[2] * (2.0 * w).cos(), c[1] * w.sin() + c[2] * (2.0 * w).sin());
            re * re + im * im
        };
        10.0 * (size(self.b) / size([1.0, self.a[0], self.a[1]])).log10()
    }
}

/// What the codec takes from the top of every voice, given back, and then a voice's own tone.
///
/// The codec returns every sound a little duller than it was given: even at the bottom, about 1 dB down at 5 kHz and 2 to 3
/// from 8 kHz up, by the same amount in quiet hops and loud ones, in a stock voice and in designed ones (`biweave_voice
/// codec` measures it). So it is a tone control left turned down, and this is the hand that turns it back: one high shelf, a
/// few sums a sample.
#[derive(Clone, Debug)]
pub struct Bright(Vec<Stage>);

/// How much is given back at the very top, and where the shelf is half way up.
const LIFT_DB: f64 = 2.5;
const HALF_WAY_HZ: f64 = 5_000.0;

/// Where a voice's own tone is set, in Hz: a hand on each of nine parts of the sound.
pub const TONE_HZ: [f64; 9] = [150.0, 300.0, 600.0, 1_200.0, 2_300.0, 4_000.0, 6_000.0, 8_000.0, 10_500.0];
/// The furthest any of them turns.
pub const TONE_MOST_DB: f64 = 6.0;

fn tone_stage(i: usize, db: f64) -> Stage {
    // Each is as wide as the way to its neighbours.
    let edge = |j: usize| (TONE_HZ[j] * TONE_HZ[j + 1]).sqrt();
    let low = if i == 0 { TONE_HZ[0] * TONE_HZ[0] / edge(0) } else { edge(i - 1) };
    let high = if i + 1 == TONE_HZ.len() { TONE_HZ[i] * TONE_HZ[i] / edge(i - 1) } else { edge(i) };
    Stage::hill(TONE_HZ[i], TONE_HZ[i] / (high - low), db)
}

/// What one dB at each place of a tone does at `hz`.
pub fn tone_at(hz: f64) -> [f64; TONE_HZ.len()] {
    std::array::from_fn(|i| tone_stage(i, 1.0).at(hz))
}

impl Default for Bright {
    fn default() -> Bright {
        Bright::with(&[])
    }
}

impl Bright {
    /// With a voice's own tone, `db` at each of [`TONE_HZ`]; none when empty.
    pub fn with(tone: &[f32]) -> Bright {
        Bright(std::iter::once(Stage::shelf(HALF_WAY_HZ, LIFT_DB)).chain(Bright::only(tone).0).collect())
    }

    /// The voice's own tone and nothing else, for sound that has the codec's share back already.
    pub fn only(tone: &[f32]) -> Bright {
        let most = TONE_MOST_DB;
        Bright(tone.iter().take(TONE_HZ.len()).enumerate().map(|(i, db)| tone_stage(i, (*db as f64).clamp(-most, most))).collect())
    }

    pub fn push(&mut self, samples: &mut [f32]) {
        for s in samples {
            *s = (self.0.iter_mut().fold(*s as f64, |x, stage| stage.step(x)) as f32).clamp(-1.0, 1.0);
        }
    }
}

/// Every speech at one loudness.
///
/// The same voice says one line 4 dB louder than the next. This follows how loud the speech has been, hop by hop over the
/// last few seconds of it, and moves the whole slowly to one level; a silence tells it nothing, and no peak is let past the
/// top. It carries on from breath to breath.
#[derive(Clone, Debug)]
pub struct Even {
    /// The speech's mean power so far, and how many hops it is the mean of.
    power: f32,
    hops: f32,
    gain: f32,
}

/// The level speech is brought to: -21 dB, where a voice sits easily beside music and other voices.
const LEVEL: f32 = 0.0891;
/// What it believes before it has heard anything counts for this many hops, and nothing counts for longer than the most.
const AT_FIRST: f32 = 10.0;
const AT_MOST: f32 = 300.0;
const TOP: f32 = 0.95;

impl Default for Even {
    fn default() -> Even {
        Even { power: LEVEL * LEVEL, hops: AT_FIRST, gain: 1.0 }
    }
}

impl Even {
    /// `samples` begin on a hop, as [`Edges`] lets them out.
    pub fn push(&mut self, samples: &mut [f32]) {
        for hop in samples.chunks_mut(HOP) {
            let n = hop.len() as f32;
            let p = hop.iter().map(|v| v * v).sum::<f32>() / n;
            if p > self.power * 0.01 {
                self.hops = (self.hops + 1.0).min(AT_MOST);
                self.power += (p - self.power) / self.hops;
            }
            let peak = hop.iter().fold(0f32, |a, v| a.max(v.abs()));
            let to = (LEVEL / self.power.sqrt()).clamp(0.5, 2.0).min(TOP / peak.max(1e-6));
            let from = self.gain.min(TOP / peak.max(1e-6));
            hop.iter_mut().enumerate().for_each(|(i, v)| *v *= from + (to - from) * (i + 1) as f32 / n);
            self.gain = to;
        }
    }
}

const HOP: usize = RATE as usize / 100;
/// Under this (about -48 dB) a hundredth of a second is silence.
const QUIET: f32 = 0.004;

pub fn quiet(x: &[f32]) -> bool {
    (x.iter().map(|v| v * v).sum::<f32>() / x.len().max(1) as f32).sqrt() < QUIET
}

/// What is kept of the silence at each edge of a breath, in hops.
const LEAD: usize = 3;
const TAIL: usize = 8;

/// The edges of a breath made clean as it streams: the silence before the first sound is let go, and the silence after
/// the last is held until it is known to be the last, then cut short and faded.
#[derive(Clone, Debug, Default)]
pub struct Edges {
    begun: bool,
    held: Vec<f32>,
    part: Vec<f32>,
}

impl Edges {
    /// The samples that may go out, given the next ones in.
    pub fn push(&mut self, x: &[f32]) -> Vec<f32> {
        self.part.extend_from_slice(x);
        let whole = self.part.len() / HOP * HOP;
        let mut out = Vec::new();
        for hop in self.part.drain(..whole).collect::<Vec<_>>().chunks_exact(HOP) {
            self.held.extend_from_slice(hop);
            if !quiet(hop) {
                self.begun = true;
                out.append(&mut self.held);
            } else if !self.begun && self.held.len() > LEAD * HOP {
                self.held.drain(..HOP);
            }
        }
        out
    }

    /// The last of the breath, and the rest after it.
    pub fn end(&mut self, rest_s: f64) -> Vec<f32> {
        let mut out = std::mem::take(&mut self.held);
        out.append(&mut self.part);
        out.truncate(if self.begun { TAIL * HOP } else { 0 });
        let n = out.len() as f32;
        out.iter_mut().enumerate().for_each(|(i, v)| *v *= 1.0 - i as f32 / n);
        out.resize(out.len() + (rest_s * RATE as f64) as usize, 0.0);
        *self = Edges::default();
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::voice::codec::BOOKS;

    fn cut(s: &str) -> Vec<String> {
        sentences(s)
    }

    #[test]
    fn a_reader_breathes_at_a_sentence_and_not_at_a_short_form() {
        assert_eq!(cut("Dr. Alden lives at 42 St. James St., near No. 7. He is well."), ["Dr. Alden lives at 42 St. James St., near No. 7.", "He is well."]);
        assert_eq!(cut("It is 3.5 km. Go, e.g. Now! \"Yes?\" said Ann. J. R. Smith came at 9 a.m. Monday."), [
            "It is 3.5 km.", "Go, e.g. Now!", "\"Yes?\" said Ann.", "J. R. Smith came at 9 a.m. Monday."
        ]);
        assert_eq!(cut("Wait... what? Fine"), ["Wait... what?", "Fine"]);
        assert_eq!(cut("你好。你好吗？"), ["你好。", "你好吗？"]);
    }

    #[test]
    fn every_word_is_kept_and_no_breath_is_too_long() {
        let s = "One two three four five six seven eight nine ten. ".repeat(12) + "\n\n" + &"a long run of words, and then some more of them, ".repeat(14);
        let b = breaths(&s);
        let words = |s: &str| s.split_whitespace().map(str::to_string).collect::<Vec<_>>();
        assert_eq!(b.iter().flat_map(|b| words(&b.text)).collect::<Vec<_>>(), words(&s));
        assert!(b.iter().all(|b| b.text.chars().count() <= TOO_LONG), "{b:?}");
        assert!(b.len() > 6 && b.iter().filter(|b| b.rest_s == BETWEEN_PARAGRAPHS).count() == 1 && b.last().unwrap().rest_s == 0.0);
        assert_eq!(breaths("  \n\n "), []);
        assert_eq!(breaths("Yes."), [Breath { text: "Yes.".into(), rest_s: 0.0 }]);
    }

    #[test]
    fn a_lost_speech_is_known_three_ways_and_an_ordinary_one_is_let_be() {
        let b = Bounds::of("The path runs along the river for a mile or so, then climbs to the old stone bridge.");
        let moving = |n: usize| (0..n).map(|i| [(i * 37 % 1_900) as u16; BOOKS]).collect::<Vec<_>>();
        assert!(b.lost(&moving(62), false).is_none() && b.lost(&moving(62), true).is_none());
        assert!(b.lost(&moving(10), false).is_none() && b.lost(&moving(10), true).is_some());
        assert!(b.lost(&moving(400), false).is_some());
        let round: Vec<Frame> = (0..60).map(|i| [(i % 5) as u16; BOOKS]).collect();
        assert!(b.lost(&round, false).is_some());
        let number = Bounds::of("1,000,007");
        assert!(number.lost(&moving(40), true).is_none(), "a number is many words");
    }

    #[test]
    fn what_is_given_back_is_what_was_taken_and_no_more() {
        let gain = |hz: f64| {
            let x: Vec<f32> = (0..24_000).map(|i| (std::f64::consts::TAU * hz * i as f64 / RATE as f64).sin() as f32 * 0.3).collect();
            let (mut whole, mut pieces) = (x.clone(), x.clone());
            Bright::default().push(&mut whole);
            let mut b = Bright::default();
            pieces.chunks_mut(377).for_each(|c| b.push(c));
            assert_eq!(whole, pieces, "a stream is the whole");
            let power = |x: &[f32]| x[2_000..].iter().map(|v| (*v as f64).powi(2)).sum::<f64>();
            10.0 * (power(&whole) / power(&x)).log10()
        };
        for (hz, want) in [(200.0, 0.0), (5_000.0, 1.25), (11_000.0, 2.5)] {
            assert!((gain(hz) - want).abs() < 0.1, "{hz} Hz: {}", gain(hz));
        }
    }

    #[test]
    fn a_tone_turns_what_it_says_it_turns_and_none_changes_nothing() {
        for (i, hz) in TONE_HZ.iter().enumerate() {
            let at = tone_at(*hz);
            assert!((at[i] - 1.0).abs() < 1e-9, "{hz}: {at:?}");
            assert!(at.iter().enumerate().all(|(j, d)| j == i || d.abs() < 0.5), "{hz}: {at:?}");
        }
        let wave: Vec<f32> = (0..4_800).map(|i| (i as f32 * 0.31).sin() * 0.2 + (i as f32 * 1.9).sin() * 0.1).collect();
        let (mut plain, mut flat, mut turned) = (wave.clone(), wave.clone(), wave.clone());
        Bright::default().push(&mut plain);
        Bright::with(&[0.0; 9]).push(&mut flat);
        Bright::with(&[0.0, 0.0, 0.0, 6.0, 0.0, 0.0, 0.0, 0.0, 0.0]).push(&mut turned);
        assert!(plain.iter().zip(&flat).all(|(a, b)| (a - b).abs() < 1e-5), "no turn is no change");
        let size = |x: &[f32]| x.iter().map(|v| v * v).sum::<f32>();
        assert!(size(&turned[2_400..]) > 1.5 * size(&plain[2_400..]), "{} {}", size(&turned[2_400..]), size(&plain[2_400..]));
    }

    #[test]
    fn a_quiet_speech_and_a_loud_one_end_at_the_same_level_and_nothing_clips() {
        let speech = |amp: f32| -> Vec<f32> {
            (0..6 * RATE as usize).map(|i| (i as f32 * 0.05).sin() * amp * if i / 4_800 % 5 == 4 { 0.001 } else { 1.0 }).collect()
        };
        let level = |x: &[f32]| 10.0 * (x[3 * RATE as usize..][..4_800].iter().map(|v| v * v).sum::<f32>() / 4_800.0).log10();
        let even = |mut x: Vec<f32>, n: usize| {
            let mut e = Even::default();
            x.chunks_mut(n * HOP).for_each(|c| e.push(c));
            x
        };
        let (quiet, loud) = (even(speech(0.07), 7), even(speech(0.2), 7));
        assert!((level(&quiet) - level(&loud)).abs() < 0.6, "{} and {}", level(&quiet), level(&loud));
        assert!((level(&loud) + 21.0).abs() < 1.0, "{}", level(&loud));
        assert_eq!(quiet, even(speech(0.07), 31), "the same however it arrives");
        assert!(even(speech(1.0), 9).iter().all(|v| v.abs() <= 1.0));
    }

    #[test]
    fn a_breath_has_clean_edges_however_it_arrives() {
        let quiet = |s: f64| vec![0.0005f32; (s * RATE as f64) as usize];
        let loud = |s: f64| (0..(s * RATE as f64) as usize).map(|i| (i as f32 * 0.1).sin() * 0.3).collect::<Vec<_>>();
        let x = [quiet(0.5), loud(0.4), quiet(0.3), loud(0.2), quiet(0.6)].concat();
        let run = |n: usize| {
            let mut e = Edges::default();
            let mut y: Vec<f32> = x.chunks(n).flat_map(|c| e.push(c)).collect();
            y.extend(e.end(0.25));
            y
        };
        let y = run(1_920);
        assert_eq!(y, run(777));
        let seconds = y.len() as f64 / RATE as f64;
        assert!((seconds - (0.02 + 0.4 + 0.3 + 0.2 + 0.08 + 0.25)).abs() < 0.021, "{seconds}");
        assert_eq!(y.last(), Some(&0.0));
    }
}
