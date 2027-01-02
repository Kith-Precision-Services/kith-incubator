// SPDX-License-Identifier: Apache-2.0
//! Tuning a voice on its own clips.
//!
//! The speaker encoder guesses who is speaking from a clip. Training asks the talker itself: how surprised is it by this
//! voice's clips, frame by frame, and how should the voice's own vector move for it to be less so? Only those 2,048
//! values learn. The model is never touched, so every voice stays one small file and none disturbs another.
//!
//! Some clips are held out and never taught. The step kept is the one least surprised by *them*, and then the voice says
//! their words on its own and is listened to ([`apart`]): a tuning that does not sound closer is not kept. Surprise alone
//! is a poor judge. It can fall a long way while the voice, left to speak freely, sounds no different.

use anyhow::{ensure, Result};
use rand_chacha::rand_core::{Rng, SeedableRng};
use rand_chacha::ChaCha20Rng;

use super::breath::{tone_at, Bright, TONE_HZ, TONE_MOST_DB};
use super::codec::{Frame, BOOKS, CODES};
use super::engine::Engine;
use super::kern::{add_bias, softmax};
use super::speaker::SPEAKER;
use super::measure::{spans, Colour};
use super::pace::Pace;
use super::tell::Ask;
use super::talk::{Manner, Talker, Track, Voice, SMALL, SOUND_EOS, SOUND_VOCAB, WIDE};

/// A clip of the voice: its words and its codes.
pub type Said = (String, Vec<Frame>);

/// A clip laid out as the talker would have spoken it, its speaker left open.
pub struct Lesson {
    rows: Vec<f32>,
    /// The row the speaker stands in, and the one whose state chooses the first frame.
    who: usize,
    first: usize,
    frames: Vec<Frame>,
}

/// The talker's surprise, in nats a frame: at each frame's first code, and at its other fifteen together.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Surprise {
    pub first: f64,
    pub rest: f64,
}

impl Surprise {
    pub fn whole(&self) -> f64 {
        self.first + self.rest
    }
}

impl Talker {
    /// `said` as it would follow `before` (another clip of the voice), or the speaker alone.
    pub fn lesson(&self, said: &Said, before: Option<&Said>, language: &str) -> Result<Lesson> {
        ensure!(!said.1.is_empty(), "voice: a clip with no frames teaches nothing");
        let open = Voice { speaker: vec![0.0; SPEAKER], said: before.cloned(), ..Voice::default() };
        let (mut rows, ahead) = self.prompt(&said.0, &open, Some(language), Track::Beside)?;
        let (who, first) = (self.who_row(language), rows.len() / WIDE - 1);
        let (mut ahead, pad) = (ahead.into_iter(), self.pad_row());
        for f in &said.1 {
            let mut row = ahead.next().unwrap_or_else(|| pad.clone());
            self.add_frame(f, &mut row);
            rows.extend(row);
        }
        Ok(Lesson { rows, who, first, frames: said.1.clone() })
    }

    /// How surprised the talker is by a lesson spoken by `speaker`. With `slope`, also how each of the speaker's values
    /// should move to make it more so, added there, the fine codes weighing together as much as it says; `some` takes the other fifteen codes of that many frames only, drawn
    /// by `rng`, which is all a step needs of them.
    pub fn surprise(&self, l: &Lesson, speaker: &[f32], slope: Option<(&mut [f32], f32)>, some: Option<(usize, &mut ChaCha20Rng)>) -> Surprise {
        let (mut slope, fine) = slope.map_or((None, 0.0), |(s, f)| (Some(s), f / (BOOKS - 1) as f32));
        let mut y = l.rows.clone();
        y[l.who * WIDE..][..WIDE].iter_mut().zip(speaker).for_each(|(y, s)| *y += s);
        let steps = [y.len() / WIDE];
        let kept = self.lm.forward_kept(&mut y, &steps);
        let n = l.frames.len();
        let states = &y[l.first * WIDE..][..(n + 1) * WIDE];

        let mut scores = Vec::new();
        self.head.mul(states, &mut scores);
        let right = |i: usize| l.frames.get(i).map_or(SOUND_EOS, |f| f[0] as usize);
        let first = ask(&mut scores, SOUND_VOCAB, right, 1.0 / (n + 1) as f32);
        let mut out = Surprise { first: first / (n + 1) as f64, rest: 0.0 };
        let mut asked = Vec::new();
        if slope.is_some() {
            self.head.back(&scores, &mut asked);
        }

        // The other fifteen, each frame a short sequence of its own begun from the talker's state.
        let mut chosen: Vec<usize> = (0..n).collect();
        if let Some((most, rng)) = some {
            (0..n.min(most)).for_each(|i| chosen.swap(i, i + (rng.next_u64() % (n - i) as u64) as usize));
            chosen.truncate(most.max(1));
        }
        let mut x = Vec::with_capacity(chosen.len() * BOOKS * WIDE);
        for &i in &chosen {
            x.extend_from_slice(&states[i * WIDE..][..WIDE]);
            x.extend(self.sound.row(l.frames[i][0] as usize));
            (1..BOOKS - 1).for_each(|k| x.extend(self.rest[k - 1].0.row(l.frames[i][k] as usize)));
        }
        let mut h = Vec::new();
        self.narrow.0.mul(&x, &mut h);
        add_bias(&mut h, &self.narrow.1);
        let steps = vec![BOOKS; chosen.len()];
        let small = self.small.forward_kept(&mut h, &steps);
        let mut dh = vec![0.0; h.len()];
        let (mut column, mut back) = (Vec::new(), Vec::new());
        for (k, (_, head)) in self.rest.iter().enumerate() {
            let at = |i: usize| (i * BOOKS + k + 1) * SMALL;
            column.clear();
            (0..chosen.len()).for_each(|i| column.extend_from_slice(&h[at(i)..][..SMALL]));
            head.mul(&column, &mut scores);
            out.rest += ask(&mut scores, CODES, |i| l.frames[chosen[i]][k + 1] as usize, fine / chosen.len() as f32) / chosen.len() as f64;
            if slope.is_some() {
                head.back(&scores, &mut back);
                back.chunks_exact(SMALL).enumerate().for_each(|(i, b)| dh[at(i)..][..SMALL].copy_from_slice(b));
            }
        }
        if let Some(slope) = slope.as_deref_mut() {
            self.small.back(&small, &mut dh);
            let heads: Vec<f32> = dh.chunks_exact(BOOKS * SMALL).flat_map(|s| s[..SMALL].iter().copied()).collect();
            self.narrow.0.back(&heads, &mut back);
            for (&i, b) in chosen.iter().zip(back.chunks_exact(WIDE)) {
                asked[i * WIDE..][..WIDE].iter_mut().zip(b).for_each(|(a, b)| *a += b);
            }
            let mut dy = vec![0.0; y.len()];
            dy[l.first * WIDE..][..asked.len()].copy_from_slice(&asked);
            self.lm.back(&kept, &mut dy);
            slope.iter_mut().zip(&dy[l.who * WIDE..]).for_each(|(s, d)| *s += d);
        }
        out
    }
}

/// The surprise at the right answer of each row, in nats, summed; the scores become its slope, each times `scale`.
fn ask(scores: &mut [f32], wide: usize, right: impl Fn(usize) -> usize, scale: f32) -> f64 {
    let mut sum = 0.0;
    for (i, row) in scores.chunks_exact_mut(wide).enumerate() {
        softmax(row);
        sum -= (row[right(i)].max(1e-30) as f64).ln();
        row[right(i)] -= 1.0;
        row.iter_mut().for_each(|v| *v *= scale);
    }
    sum
}

#[derive(Clone, Copy, Debug)]
pub struct Course {
    pub steps: usize,
    /// How far a value moves in a step, against the speaker's own size.
    pub rate: f32,
    /// What the fifteen fine codes weigh together against the first. Left at their full fifteen they drown it, and the
    /// voice learns its clips' room and silence sooner than who is speaking.
    pub fine: f32,
    /// How often the held-out clips are asked.
    pub every: usize,
    pub seed: u64,
}

impl Default for Course {
    fn default() -> Course {
        Course { steps: 60, rate: 0.02, fine: 1.0, every: 10, seed: 0 }
    }
}

pub struct Taught {
    pub speaker: Vec<f32>,
    /// The held-out clips' surprise before, and for the speaker kept.
    pub before: Surprise,
    pub after: Surprise,
    /// The step it was found at; zero when nothing did better than the start.
    pub step: usize,
}

/// Several clips as one to go on from, in order; `None` for none.
pub fn joined(clips: &[Said]) -> Option<Said> {
    let words: Vec<&str> = clips.iter().map(|(w, _)| w.as_str()).collect();
    (!clips.is_empty()).then(|| (words.join(" "), clips.iter().flat_map(|(_, f)| f.iter().copied()).collect()))
}

/// A voice saying what its own clips say, and the clips themselves: what it is judged by, and where its tone is read.
pub struct SideBySide {
    /// Each as it is said with no tone or pace of its own; a tone is a filter laid over that, so it need not be said again to hear
    /// another.
    pub ours: Vec<Vec<f32>>,
    pub theirs: Vec<Vec<f32>>,
}

impl SideBySide {
    /// Each clip's words said `seeds` times.
    pub fn of(e: &Engine, voice: &Voice, clips: &[Said], language: &str, seeds: u64) -> Result<SideBySide> {
        ensure!(!clips.is_empty(), "voice: no clips to sound like");
        let plain = Voice { tone: Vec::new(), pace: None, ..voice.clone() };
        let (mut theirs, mut asks) = (Vec::new(), Vec::new());
        for (words, frames) in clips {
            let mut real = e.decoder.decode(frames)?;
            Bright::default().push(&mut real);
            theirs.push(real);
            asks.extend((0..seeds).map(|seed| Ask { language: language.into(), manner: Manner { seed, ..Manner::default() }, ..Ask::new(words, &plain) }));
        }
        Ok(SideBySide { ours: e.say_all(asks)?.into_iter().map(|s| s.clip.samples).collect(), theirs })
    }

    fn colours(&self, tone: &[f32]) -> [Vec<Vec<f64>>; 2] {
        let eye = Colour::default();
        let toned = |x: &Vec<f32>| {
            let mut x = x.clone();
            Bright::only(tone).push(&mut x);
            eye.of(&x)
        };
        [self.ours.iter().map(toned).collect(), self.theirs.iter().map(|x| eye.of(x)).collect()]
    }

    /// How far the voice sounds from its clips with this tone: the mean colour of all it says held against theirs, band by
    /// band, in dB. Surprise says how well the talker follows a clip it is led through; this says what it sounds like when
    /// nobody leads it, which is the only thing a listener hears. Lower is closer; a voice saying the same words twice is
    /// itself a little way from itself.
    pub fn apart(&self, tone: &[f32]) -> f64 {
        let [ours, theirs] = self.colours(tone);
        Colour::apart(&ours, &theirs)
    }

    /// The tone that brings the voice to its clips. The talker colours every voice a little in its own way (fuller low
    /// down, thinner around 1 kHz, sharper from 6 to 8), and some voices more; this is what gives it back. Judge it by clips
    /// it was not read from.
    pub fn tone(&self) -> Vec<f32> {
        let [ours, theirs] = self.colours(&[]);
        tone_between(&Colour::mean(&ours), &Colour::mean(&theirs))
    }

    /// How many times as long the clips take over their words, and over their rests.
    fn longer(&self) -> (f64, f64) {
        let all = |v: &[Vec<f32>]| v.iter().map(|x| spans(x)).fold((0.0, 0.0), |s, x| (s.0 + x.0 / v.len() as f64, s.1 + x.1 / v.len() as f64));
        let ((words, rests), (their_words, their_rests)) = (all(&self.ours), all(&self.theirs));
        let of = |a: f64, b: f64| if a > 0.1 && b > 0.1 { a / b } else { 1.0 };
        (of(their_words, words), of(their_rests, rests))
    }

    /// The pace that brings the voice to its clips; none when the talker keeps near enough to it already.
    pub fn pace(&self) -> Option<Pace> {
        let (words, rests) = self.longer();
        let p = Pace::held(words, rests);
        ((p.words - 1.0).abs() > 0.03 || (p.rests - 1.0).abs() > 0.15).then_some(p)
    }

    /// How far off the clips' pace it is at this one, as a part of the whole.
    pub fn off_pace(&self, pace: Option<Pace>) -> f64 {
        let (words, rests) = self.longer();
        let p = pace.unwrap_or(Pace { words: 1.0, rests: 1.0 });
        (words / p.words as f64).ln().abs() + 0.25 * (rests / p.rests as f64).ln().abs()
    }
}

/// What to turn each of [`TONE_HZ`] by so that `ours` comes nearest to `theirs`, both in the bands of [`Colour`]. The least
/// squares of what is left, each turn costing a little, so that none is made for nothing.
fn tone_between(ours: &[f64], theirs: &[f64]) -> Vec<f32> {
    const N: usize = TONE_HZ.len() + 1;
    const COST: f64 = 0.3;
    // The last column is the level of the whole, which a colour does not tell.
    let mut sums = [[0.0f64; N + 1]; N];
    // Where the two are this far apart one of them was cut off, as some recordings are near the top: no voice's tone.
    let whole = |(_, (o, t)): &(f64, (&f64, &f64))| (*o - *t).abs() < 10.0;
    for (hz, (o, t)) in Colour::middles().into_iter().zip(ours.iter().zip(theirs)).filter(whole) {
        let turns = tone_at(hz);
        let row: [f64; N + 1] = std::array::from_fn(|i| turns.get(i).copied().unwrap_or(if i == N { t - o } else { 1.0 }));
        (0..N).for_each(|i| (0..=N).for_each(|j| sums[i][j] += row[i] * row[j]));
    }
    (0..N - 1).for_each(|i| sums[i][i] += COST);
    // Every pivot is above zero: the sums are of squares, and each turn has its cost.
    for i in 0..N {
        let row = sums[i].map(|v| v / sums[i][i]);
        sums[i] = row;
        for (_, other) in sums.iter_mut().enumerate().filter(|(j, _)| *j != i) {
            let by = other[i];
            other.iter_mut().zip(&row).for_each(|(o, r)| *o -= by * r);
        }
    }
    let most = TONE_MOST_DB;
    (0..N - 1).map(|i| ((sums[i][N].clamp(-most, most) * 10.0).round() / 10.0) as f32).collect()
}

/// The mean surprise of clips spoken by the speaker alone, or each following `before`.
pub fn surprise_of(t: &Talker, clips: &[Said], before: Option<&Said>, speaker: &[f32], language: &str) -> Result<Surprise> {
    let mut sum = Surprise::default();
    for c in clips {
        let s = t.surprise(&t.lesson(c, before, language)?, speaker, None, None);
        (sum.first, sum.rest) = (sum.first + s.first / clips.len() as f64, sum.rest + s.rest / clips.len() as f64);
    }
    Ok(sum)
}

/// Tunes `speaker` on `clips`, each following `before` as it will when the voice speaks, judged by `held`, which it never
/// learns from. `told` hears each look at the held-out.
#[allow(clippy::too_many_arguments)]
pub fn teach(
    t: &Talker,
    speaker: &[f32],
    clips: &[Said],
    held: &[Said],
    before_each: Option<&Said>,
    language: &str,
    c: Course,
    mut told: impl FnMut(usize, Surprise),
) -> Result<Taught> {
    ensure!(!clips.is_empty() && !held.is_empty(), "voice: training needs clips to learn from and at least one held out");
    let look = |s: &[f32]| surprise_of(t, held, before_each, s, language);
    let before = look(speaker)?;
    told(0, before);
    let mut best = Taught { speaker: speaker.to_vec(), before, after: before, step: 0 };
    let size = (speaker.iter().map(|v| v * v).sum::<f32>() / speaker.len() as f32).sqrt();
    let mut rng = ChaCha20Rng::seed_from_u64(c.seed);
    let (mut now, mut m, mut v) = (speaker.to_vec(), vec![0f32; SPEAKER], vec![0f32; SPEAKER]);
    let lessons = clips.iter().map(|s| t.lesson(s, before_each, language)).collect::<Result<Vec<_>>>()?;
    for step in 1..=c.steps {
        let mut slope = vec![0.0; SPEAKER];
        let l = &lessons[(rng.next_u64() % lessons.len() as u64) as usize];
        t.surprise(l, &now, Some((&mut slope, c.fine)), Some((32, &mut rng)));
        // Adam, its rate falling to nothing by the end.
        let rate = c.rate * size * 0.5 * (1.0 + (std::f32::consts::PI * step as f32 / c.steps as f32).cos());
        let (a, b) = (1.0 - 0.9f32.powi(step as i32), 1.0 - 0.99f32.powi(step as i32));
        for i in 0..SPEAKER {
            m[i] = 0.9 * m[i] + 0.1 * slope[i];
            v[i] = 0.99 * v[i] + 0.01 * slope[i] * slope[i];
            now[i] -= rate * (m[i] / a) / ((v[i] / b).sqrt() + 1e-12);
        }
        // A speaker keeps its length. Free to grow, it leaves the place where real speakers stand and becomes a trick that
        // pleases the talker and sounds like nobody.
        let length = (now.iter().map(|v| v * v).sum::<f32>() / SPEAKER as f32).sqrt();
        now.iter_mut().for_each(|v| *v *= size / length.max(1e-12));
        if step % c.every == 0 || step == c.steps {
            let s = look(&now)?;
            told(step, s);
            let weighed = |s: Surprise| s.first + s.rest * c.fine as f64 / (BOOKS - 1) as f64;
            if weighed(s) < weighed(best.after) {
                best = Taught { speaker: now.clone(), before, after: s, step };
            }
        }
    }
    Ok(best)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_tone_taken_away_is_found_and_given_back() {
        let gone = [2.0, -1.5, 0.0, 3.0, -2.0, 1.0, -4.0, 2.5, 0.0];
        let theirs: Vec<f64> = (0..40).map(|k| -(k as f64) * 0.7).collect();
        let less = |hz: f64| tone_at(hz).iter().zip(gone).map(|(a, g)| a * g).sum::<f64>();
        // A colour tells no level, so the whole may sit higher or lower.
        let ours: Vec<f64> = Colour::middles().iter().zip(&theirs).map(|(hz, t)| t - less(*hz) + 1.7).collect();
        let found = tone_between(&ours, &theirs);
        assert!(found.iter().zip(gone).all(|(f, g)| (*f as f64 - g).abs() < 0.8), "{found:?}");
        let left = |tone: &[f32]| {
            let d: Vec<f64> = Colour::middles().iter().enumerate().map(|(k, hz)| ours[k] - theirs[k] - 1.7 + tone_at(*hz).iter().zip(tone).map(|(a, g)| a * *g as f64).sum::<f64>()).collect();
            let mean = d.iter().sum::<f64>() / 40.0;
            (d.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / 40.0).sqrt()
        };
        assert!(left(&found) < 0.2 * left(&[0.0; 9]), "{} of {}", left(&found), left(&[0.0; 9]));
        let cut: Vec<f64> = theirs.iter().enumerate().map(|(k, t)| if k == 39 { t - 20.0 } else { *t }).collect();
        assert!(tone_between(&theirs, &cut).iter().all(|d| *d == 0.0), "a recording cut off at the top is not a dull voice");
        assert!(tone_between(&theirs, &theirs).iter().all(|d| *d == 0.0), "nothing gone, nothing given");
    }
}
