// SPDX-License-Identifier: Apache-2.0
//! A voice's own pace: its words drawn out a little, or brought in, and its rests made longer, at the pitch they have.
//!
//! The talker gets through the words at a pace of its own, and a voice that is slow by nature comes out hurried. This lays
//! the sound down again in pieces, each taken from a little nearer the last than it is laid. A piece is taken where it best
//! carries on the one before, so a voice's waves meet and nothing in it is sharper or flatter; and only the first of it is
//! blended, so breath stays breath.

use anyhow::{ensure, Result};
use serde::{Deserialize, Serialize};

use super::breath::quiet;
use super::codec::RATE;

/// How many times as long a voice's words and its rests take as the talker makes them.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Pace {
    pub words: f32,
    pub rests: f32,
}

impl Pace {
    /// The most it is drawn out or brought in; past this it is heard. A rest is never cut short: nobody minds one.
    pub fn held(words: f64, rests: f64) -> Pace {
        let tidy = |v: f64, low: f64, high: f64| ((v.clamp(low, high) * 100.0).round() / 100.0) as f32;
        Pace { words: tidy(words, 0.85, 1.25), rests: tidy(rests, 1.0, 1.7) }
    }

    /// A voice's own pace, or the talker's, gone through at `speed`: 0.9 is a little slower, rests and all.
    pub fn at(own: Option<Pace>, speed: f64) -> Result<Option<Pace>> {
        ensure!((0.7..=1.4).contains(&speed), "a speed is from 0.7 to 1.4, and 1 is the voice's own");
        let p = own.unwrap_or(Pace { words: 1.0, rests: 1.0 });
        let by = |v: f32| (v as f64 / speed) as f32;
        Ok(if speed == 1.0 { own } else { Some(Pace { words: by(p.words), rests: by(p.rests) }) })
    }

    pub fn check(self) -> Result<()> {
        ensure!((0.5..=2.0).contains(&self.words) && (0.5..=3.0).contains(&self.rests), "voice: a pace of {self:?}");
        Ok(())
    }
}

/// A piece: four hundredths of a second.
const PIECE: usize = RATE as usize / 25;
/// How much of a piece must carry on the last: one wave of a deep voice and more.
const MEET: usize = RATE as usize / 50;
/// How much of it is blended with the last.
const BLEND: usize = RATE as usize / 125;
/// Quiet for this many pieces is a rest; less is a stop inside a word, and goes at the words' pace.
const RESTING: usize = 3;
/// How far either way a piece may be taken from where it is due: past one wave of the deepest voice.
const REACH: usize = RATE as usize * 3 / 200;

/// Sound as it is paced, whatever lengths it arrives in.
#[derive(Clone, Debug)]
pub struct Pacing {
    pace: Pace,
    heard: Vec<f32>,
    /// How much of what was heard has been let go; everything else counts from the start of the sound.
    gone: usize,
    /// Where the next piece is due.
    due: f64,
    /// Where the last one was taken from.
    last: Option<usize>,
    /// How many pieces have been quiet, up to now.
    still: usize,
}

impl Pacing {
    pub fn new(pace: Pace) -> Pacing {
        Pacing { pace, heard: Vec::new(), gone: 0, due: 0.0, last: None, still: 0 }
    }

    pub fn push(&mut self, x: &[f32]) -> Vec<f32> {
        self.heard.extend_from_slice(x);
        let mut out = Vec::new();
        let need = |p: &Pacing| (p.due as usize + REACH + PIECE).max(p.last.map_or(0, |l| l + PIECE + MEET));
        while need(self) <= self.gone + self.heard.len() {
            self.piece(&mut out);
        }
        out
    }

    /// What is left when there is no more to come.
    pub fn end(&mut self) -> Vec<f32> {
        let whole = self.gone + self.heard.len();
        self.heard.resize(self.heard.len() + REACH + 3 * PIECE, 0.0);
        let mut out = Vec::new();
        while (self.due as usize) < whole {
            self.piece(&mut out);
        }
        *self = Pacing::new(self.pace);
        out
    }

    fn piece(&mut self, out: &mut Vec<f32>) {
        let at = |i: usize, n: usize| &self.heard[i - self.gone..][..n];
        let due = self.due as usize;
        // What would have come next, had nothing been moved.
        let on = self.last.map(|l| at(l + PIECE, MEET));
        let from = on.map_or(due, |on| {
            // How well a piece taken here carries on the one before; the nearest to where it is due, of any as good.
            let fits = |i: usize| {
                let (mut both, mut own) = (0.0f32, 1e-9f32);
                on.iter().zip(at(i, MEET)).for_each(|(a, b)| (both, own) = (both + a * b, own + b * b));
                both / own.sqrt()
            };
            let near = (1..=REACH).flat_map(|d| [due.checked_sub(d), Some(due + d)]).flatten().filter(|i| *i >= self.gone);
            let mut best = (fits(due), due);
            for i in near {
                let f = fits(i);
                if f > best.0 {
                    best = (f, i);
                }
            }
            best.1
        });
        let new = at(from, PIECE);
        let first = out.len();
        out.extend_from_slice(new);
        for (i, (v, old)) in out[first..].iter_mut().zip(on.unwrap_or(&[])).take(BLEND).enumerate() {
            let up = 0.5 - 0.5 * (std::f32::consts::PI * (i as f32 + 0.5) / BLEND as f32).cos();
            *v = old + (*v - old) * up;
        }
        self.still = if quiet(new) { self.still + 1 } else { 0 };
        let times = if self.still >= RESTING { self.pace.rests } else { self.pace.words };
        (self.last, self.due) = (Some(from), self.due + PIECE as f64 / times as f64);
        // Nothing before the next piece's reach, or before what carries this one on, is asked for again.
        let keep = (self.due as usize).saturating_sub(REACH).min(from + PIECE);
        self.heard.drain(..keep.saturating_sub(self.gone));
        self.gone = self.gone.max(keep);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn words(hz: f32, n: usize) -> Vec<f32> {
        (0..n).map(|i| (i as f32 * std::f32::consts::TAU * hz / RATE as f32).sin() * 0.2).collect()
    }

    fn paced(x: &[f32], pace: Pace, some: usize) -> Vec<f32> {
        let mut p = Pacing::new(pace);
        let mut y: Vec<f32> = x.chunks(some).flat_map(|c| p.push(c)).collect();
        y.extend(p.end());
        y
    }

    #[test]
    fn words_and_rests_take_as_long_as_they_are_told_at_the_same_pitch() {
        let second = RATE as usize;
        let x = [words(190.0, second), vec![0.0; second / 2], words(190.0, second)].concat();
        let y = paced(&x, Pace { words: 1.2, rests: 1.6 }, 1_920);
        let silent = y.iter().filter(|v| **v == 0.0).count() as f64 / second as f64;
        assert!((silent - 0.76).abs() < 0.08, "{silent}");
        assert!((y.len() as f64 / second as f64 - 3.16).abs() < 0.08, "{}", y.len());
        let crossings = |x: &[f32]| x.windows(2).filter(|w| w[0] <= 0.0 && w[1] > 0.0).count() as f64 / x.len() as f64;
        let (a, b) = (crossings(&x[1_000..20_000]), crossings(&y[1_000..20_000]));
        assert!((b / a - 1.0).abs() < 0.01, "{}", b / a);
        // Where the pieces meet the waves do too: no dip and no swell.
        let size = |x: &[f32]| (x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32).sqrt();
        assert!(y[2_400..24_000].chunks_exact(480).all(|c| (size(c) / size(&x[2_400..20_000]) - 1.0).abs() < 0.05));
    }

    #[test]
    fn a_speed_is_laid_over_a_voices_own_pace() {
        let own = Some(Pace { words: 1.25, rests: 1.5 });
        assert_eq!((Pace::at(own, 1.0).unwrap(), Pace::at(None, 1.0).unwrap()), (own, None));
        assert_eq!(Pace::at(own, 1.25).unwrap(), Some(Pace { words: 1.0, rests: 1.2 }));
        assert!(Pace::at(own, 0.2).is_err() && Pace::at(None, f64::NAN).is_err());
    }

    #[test]
    fn it_is_the_same_however_it_arrives_and_a_pace_of_one_changes_nothing() {
        let x: Vec<f32> = words(130.0, 20_000).iter().zip(words(415.0, 20_000)).map(|(a, b)| a + 0.3 * b).collect();
        let p = Pace { words: 1.17, rests: 1.3 };
        assert_eq!(paced(&x, p, 77), paced(&x, p, 9_999));
        let same = paced(&x, Pace { words: 1.0, rests: 1.0 }, 1_920);
        assert!(same.iter().zip(&x).all(|(a, b)| (a - b).abs() < 1e-5), "one is one");
        assert!(same.len() >= x.len() && same.len() < x.len() + PIECE);
    }
}
