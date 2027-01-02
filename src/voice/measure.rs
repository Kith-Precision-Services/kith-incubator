// SPDX-License-Identifier: Apache-2.0
//! What can be said of a clip without ears: its level, its treble, clicks, clipping, silence, pitch, and over a long
//! passage whether it drifts. None of it says a voice is beautiful; it says where to listen.

use anyhow::{ensure, Result};
use serde_json::{json, Value};

use super::codec::RATE;
use super::mel::Mel;
use super::speaker::{likeness, SpeakerEncoder};
use super::wav::Clip;

const HOP: usize = 480;
const N_FFT: usize = 1_024;
/// A hop this far under the clip's loud hops (its 95th percentile) is a pause, not speech.
const QUIET_DB: f32 = 35.0;
/// Bands the colour of a voice is told in.
const BANDS: usize = 40;
const TOP_HZ: f64 = 12_000.0;
/// Seconds of a long passage read as one stretch.
const STRETCH: usize = 10;
/// Parts of the spectrum whose level is told, in Hz.
const PARTS: [(f64, f64); 5] = [(0.0, 1_000.0), (1_000.0, 4_000.0), (4_000.0, 8_000.0), (8_000.0, 10_000.0), (10_000.0, 12_000.0)];

fn db(power: f64) -> f64 {
    10.0 * power.max(1e-12).log10()
}

fn power(x: &[f32]) -> f64 {
    x.iter().map(|v| (*v as f64).powi(2)).sum::<f64>() / x.len().max(1) as f64
}

fn tenth(x: f64) -> f64 {
    (x * 10.0).round() / 10.0
}

fn median(mut v: Vec<f64>) -> Option<f64> {
    v.sort_by(f64::total_cmp);
    v.get(v.len() / 2).copied()
}

/// Which hops hold speech.
fn speaking(x: &[f32]) -> Vec<bool> {
    let level: Vec<f64> = x.chunks_exact(HOP).map(|h| db(power(h))).collect();
    let mut sorted = level.clone();
    sorted.sort_by(f64::total_cmp);
    let loud = sorted.get(sorted.len() * 95 / 100).copied().unwrap_or(0.0);
    level.iter().map(|l| *l > loud - QUIET_DB as f64).collect()
}

/// Seconds of words in a clip and seconds of rests, its silent ends left out. A rest is 0.14 s or more; less is a stop inside
/// a word.
pub fn spans(x: &[f32]) -> (f64, f64) {
    let on = speaking(x);
    let (Some(a), Some(b)) = (on.iter().position(|o| *o), on.iter().rposition(|o| *o)) else { return (0.0, 0.0) };
    let rest: usize = on[a..=b].split(|o| *o).map(<[bool]>::len).filter(|n| *n >= 7).sum();
    let s = HOP as f64 / RATE as f64;
    ((b + 1 - a - rest) as f64 * s, rest as f64 * s)
}

/// Samples that jump out of their own neighbourhood: a second difference far above both what its next 10 ms and what
/// speech itself holds.
fn clicks(x: &[f32]) -> Vec<f64> {
    let bend: Vec<f32> = x.windows(3).map(|w| (w[0] - 2.0 * w[1] + w[2]).abs()).collect();
    let (far, near) = (240, 24);
    let mut found: Vec<f64> = Vec::new();
    for i in 0..bend.len() {
        if bend[i] < 0.05 {
            continue;
        }
        let around = (i.saturating_sub(far)..(i + far).min(bend.len())).filter(|j| j.abs_diff(i) > near);
        let (sum, n) = around.fold((0.0f64, 0), |(s, n), j| (s + (bend[j] as f64).powi(2), n + 1));
        let at = i as f64 / RATE as f64;
        if bend[i] as f64 > 12.0 * (sum / n.max(1) as f64).sqrt() && found.last().is_none_or(|l| at - l > 0.005) {
            found.push(at);
        }
    }
    found
}

/// How clear a voice is of breath, from 0 (a whisper) to 1: how well its overtones from 1.5 to 4.5 kHz, heard alone, repeat
/// themselves at the voice's own pitch. Breath is noise lying among the overtones, and noise never repeats. The voice
/// taken whole does not show it: a soft, close murmur is nearly one pure tone.
fn clear(x: &[f32]) -> Option<f64> {
    const SIDE: isize = 48;
    let sinc = |f: f64, n: isize| if n == 0 { 2.0 * f } else { (std::f64::consts::TAU * f * n as f64).sin() / (std::f64::consts::PI * n as f64) };
    let tap = |n: isize| {
        let rate = RATE as f64;
        (sinc(4_500.0 / rate, n) - sinc(1_500.0 / rate, n)) * (0.5 + 0.5 * (std::f64::consts::PI * n as f64 / (SIDE + 1) as f64).cos())
    };
    let taps: Vec<f32> = (-SIDE..=SIDE).map(|n| tap(n) as f32).collect();
    let mut band = vec![0.0; x.len()];
    for (i, b) in band.iter_mut().enumerate().take(x.len().saturating_sub(SIDE as usize)).skip(SIDE as usize) {
        *b = taps.iter().zip(&x[i - SIDE as usize..]).map(|(t, x)| t * x).sum();
    }
    let mut all = Vec::new();
    each_repeat(x, |at, _, hz| {
        let Some(hz) = hz else { return };
        let lag = (RATE as f64 / hz).round() as usize;
        let best = (lag.saturating_sub(1)..=lag + 1).map(|l| alike(&band[at..], l)).fold(0.0, f64::max);
        all.push(best);
    });
    median(all).map(|r| (r * 1_000.0).round() / 1_000.0)
}

/// How smoothly a voice moves, over its held sounds, 20 ms to the next: how far the pitch and the loudness step off the line
/// between their neighbours (a wobble, in cents and in dB; an intonation rising evenly has none), how loud its hisses
/// strike against its loud hops, and how far its pitch falls, in semitones, into each pause.
fn smooth(mel: &Mel, x: &[f32]) -> Value {
    let hops = x.len() / HOP;
    let (mut pitch, mut loud) = (vec![None; hops], vec![0.0; hops]);
    (0..hops).for_each(|i| loud[i] = db(power(&x[i * HOP..][..HOP])));
    each_repeat(x, |at, _, hz| {
        // Between two lags the pitch lies where the repeat is best: a parabola through the three finds it.
        pitch[at / HOP] = hz.map(|hz| {
            let lag = (RATE as f64 / hz).round() as usize;
            let [a, b, c] = [lag - 1, lag, lag + 1].map(|l| alike(&x[at..], l));
            let bend = a - 2.0 * b + c;
            let off = if bend < -1e-9 { ((a - c) / (2.0 * bend)).clamp(-0.5, 0.5) } else { 0.0 };
            12.0 * (RATE as f64 / (lag as f64 + off) / 440.0).log2()
        });
    });
    let (mut cents, mut levels) = (Vec::new(), Vec::new());
    for i in 1..hops.saturating_sub(1) {
        if let (Some(a), Some(b), Some(c)) = (pitch[i - 1], pitch[i], pitch[i + 1]) {
            // A leap of a third or more in 20 ms is a new sound, not a wobble.
            if f64::max((a - b).abs(), (b - c).abs()) < 3.0 {
                cents.push(50.0 * (a - 2.0 * b + c).abs());
                levels.push((loud[i - 1] - 2.0 * loud[i] + loud[i + 1]).abs() / 2.0);
            }
        }
    }
    let on = speaking(x);
    let middle = median(pitch.iter().flatten().copied().collect()).unwrap_or(0.0);
    let falls: Vec<f64> = (5..hops)
        .filter(|&i| on[i - 1] && !on[i] && (i..(i + 8).min(on.len())).all(|j| !on[j]))
        .filter_map(|i| median(pitch[i.saturating_sub(15)..i].iter().flatten().copied().collect()).map(|p| p - middle))
        .collect();
    let mut strikes: Vec<f64> = Vec::new();
    let (bins, mut all) = (N_FFT / 2 + 1, loud.clone());
    for row in mel.energies(x, 0).chunks_exact(bins) {
        strikes.push(db(row[5_000 * N_FFT / RATE as usize..].iter().map(|v| *v as f64).sum::<f64>() / (N_FFT as f64 * N_FFT as f64 / 8.0)));
    }
    strikes.sort_by(f64::total_cmp);
    all.sort_by(f64::total_cmp);
    let high = |v: &[f64], part: usize| v.get(v.len() * part / 100).copied().unwrap_or(0.0);
    json!({
        "pitch_wobble_cents": median(cents).map(tenth), "loudness_wobble_db": median(levels).map(|v| (v * 100.0).round() / 100.0),
        "hiss_strikes_db": tenth(high(&strikes, 98) - high(&all, 95)), "falls_semitones": median(falls).map(tenth),
    })
}

/// How well 40 ms of sound repeat `lag` samples on.
fn alike(w: &[f32], lag: usize) -> f64 {
    let (Some(a), Some(b)) = (w.get(..LOOK), w.get(lag..lag + LOOK)) else { return 0.0 };
    let dot: f64 = a.iter().zip(b).map(|(a, b)| *a as f64 * *b as f64).sum();
    dot / (power(a) * power(b)).sqrt().max(1e-12) / LOOK as f64
}

/// Samples looked at for a pitch: 40 ms.
const LOOK: usize = 960;

/// The pitch of each voiced 40 ms, by the lag at which the sound best repeats itself.
fn pitches(x: &[f32]) -> Vec<f64> {
    let mut out = Vec::new();
    each_repeat(x, |_, _, hz| out.extend(hz));
    out
}

/// Each 40 ms of speech: where it starts, how well it repeats at its best lag, and the pitch that makes, when it makes one.
fn each_repeat(x: &[f32], mut told: impl FnMut(usize, f64, Option<f64>)) {
    let (low, high) = (RATE as usize / 400, RATE as usize / 60);
    for (i, _) in speaking(x).iter().enumerate().filter(|(_, on)| **on) {
        let Some(w) = x.get(i * HOP..i * HOP + LOOK + high) else { break };
        let score: Vec<f64> = (low..=high).map(|lag| alike(w, lag)).collect();
        let best = score.iter().copied().fold(0.0, f64::max);
        // The first lag nearly as good as the best is the pitch; the best itself may be two or three periods.
        let first = (1..score.len() - 1).find(|&i| score[i] > 0.9 * best && score[i] >= score[i - 1] && score[i] >= score[i + 1]);
        told(i * HOP, best, first.filter(|_| best > 0.6).map(|i| RATE as f64 / (low + i) as f64));
    }
}

/// A part of the spectrum against the whole of it, over the hops that hold speech.
fn spectrum(mel: &Mel, x: &[f32]) -> Vec<f64> {
    let (on, bins) = (speaking(x), N_FFT / 2 + 1);
    let mut sum = vec![0.0f64; bins];
    for (row, _) in mel.energies(x, 0).chunks_exact(bins).zip(&on).filter(|(_, on)| **on) {
        sum.iter_mut().zip(row).for_each(|(s, v)| *s += *v as f64);
    }
    let total: f64 = sum.iter().sum();
    let hz = |i: usize| i as f64 * RATE as f64 / N_FFT as f64;
    let part = |(a, b): &(f64, f64)| (0..bins).filter(|&i| hz(i) >= *a && hz(i) < *b).map(|i| sum[i]).sum::<f64>();
    PARTS.iter().map(|p| tenth(db(part(p) / total.max(1e-30)))).collect()
}

/// The colour of a voice: how loud each band is on the whole while it speaks, in dB, its level taken out. Two voices saying
/// the same words can be held against each other band by band, with no one's model between them.
fn colour(mel: &Mel, x: &[f32]) -> Vec<f64> {
    let on = speaking(x);
    let (mut sum, mut n) = (vec![0.0f64; BANDS], 0.0);
    for (row, _) in mel.bands(x, 0, |e| e).chunks_exact(BANDS).zip(&on).filter(|(_, on)| **on) {
        sum.iter_mut().zip(row).for_each(|(s, v)| *s += db(*v as f64));
        n += 1.0;
    }
    sum.iter_mut().for_each(|s| *s /= f64::max(n, 1.0));
    let level = sum.iter().sum::<f64>() / BANDS as f64;
    sum.iter().map(|s| tenth(s - level)).collect()
}

/// The colour of clips, and how far two sets of them are apart.
pub struct Colour(Mel);

impl Default for Colour {
    fn default() -> Colour {
        Colour(Mel::new(RATE, N_FFT, HOP, BANDS, TOP_HZ))
    }
}

impl Colour {
    pub fn of(&self, x: &[f32]) -> Vec<f64> {
        colour(&self.0, x)
    }

    /// The middle of each band, in Hz.
    pub fn middles() -> Vec<f64> {
        super::mel::middles(BANDS, TOP_HZ)
    }

    pub fn mean(of: &[Vec<f64>]) -> Vec<f64> {
        (0..BANDS).map(|k| of.iter().map(|c| c[k]).sum::<f64>() / of.len().max(1) as f64).collect()
    }

    /// The root mean square of the bands' differences, each set's mean against the other's, in dB.
    pub fn apart(a: &[Vec<f64>], b: &[Vec<f64>]) -> f64 {
        (Colour::mean(a).iter().zip(Colour::mean(b)).map(|(a, b)| (a - b).powi(2)).sum::<f64>() / BANDS as f64).sqrt()
    }
}

/// What a road does to each half-kilohertz of the sound sent down it: how much louder or softer it comes back, in dB, over
/// the hops that hold speech. `pairs` are each a clip and what came back of it, step for step.
pub fn tilt(pairs: &[(Vec<f32>, Vec<f32>)]) -> Vec<f64> {
    let mel = Mel::new(RATE, N_FFT, HOP, 1, 12_000.0);
    let bins = N_FFT / 2 + 1;
    let band = |i: usize| (i * 24_000 / N_FFT / 500).min(23);
    let (mut went, mut came) = ([0.0f64; 24], [0.0f64; 24]);
    for (a, b) in pairs {
        let n = a.len().min(b.len());
        let on = speaking(&a[..n]);
        let (ea, eb) = (mel.energies(&a[..n], 0), mel.energies(&b[..n], 0));
        for ((ra, rb), _) in ea.chunks_exact(bins).zip(eb.chunks_exact(bins)).zip(&on).filter(|(_, on)| **on) {
            (0..bins).for_each(|i| {
                went[band(i)] += ra[i] as f64;
                came[band(i)] += rb[i] as f64;
            });
        }
    }
    went.iter().zip(&came).map(|(w, c)| (db(c / w.max(1e-30)) * 100.0).round() / 100.0).collect()
}

/// The air in a voice: how loud each high part is in the middling hop, under the clip's own loud hops, told apart for hops a
/// voice rings in and hops a hiss rules (s, sh, f, t). A clip's whole spectrum cannot say this: a few strong s's fill it.
fn air(mel: &Mel, x: &[f32]) -> Value {
    let (on, bins) = (speaking(x), N_FFT / 2 + 1);
    let part = |row: &[f32], (a, b): (f64, f64)| {
        let at = |hz: f64| (hz * N_FFT as f64 / RATE as f64) as usize;
        db(row[at(a)..at(b).min(bins)].iter().map(|v| *v as f64).sum())
    };
    let hops: Vec<[f64; 5]> = mel
        .energies(x, 0)
        .chunks_exact(bins)
        .zip(&on)
        .filter(|(_, on)| **on)
        .map(|(r, _)| [(50.0, 4_000.0), (4_000.0, 8_000.0), (8_000.0, 10_000.0), (10_000.0, 12_000.0), (50.0, 12_000.0)].map(|p| part(r, p)))
        .collect();
    let mut all: Vec<f64> = hops.iter().map(|h| h[4]).collect();
    all.sort_by(f64::total_cmp);
    let Some(&loud) = all.get(all.len() * 9 / 10) else { return Value::Null };
    let middling = |hiss: bool, k: usize| median(hops.iter().filter(|h| (h[1] > h[0] - 3.0) == hiss).map(|h| h[k] - loud).collect()).map(tenth);
    json!({
        "voiced_4_8_10_12k": [middling(false, 1), middling(false, 2), middling(false, 3)],
        "hiss_4_8_10_12k": [middling(true, 1), middling(true, 2), middling(true, 3)],
        "hiss_hops": hops.iter().filter(|h| h[1] > h[0] - 3.0).count() as f64 / hops.len().max(1) as f64,
    })
}

pub struct Measure<'a> {
    speaker: &'a SpeakerEncoder,
    mel: Mel,
}

impl<'a> Measure<'a> {
    pub fn new(speaker: &'a SpeakerEncoder) -> Measure<'a> {
        Measure { speaker, mel: Mel::new(RATE, N_FFT, HOP, BANDS, TOP_HZ) }
    }

    /// Everything above, for one clip, and how like `who` it sounds to the speaker encoder. That encoder is the one the
    /// voice was made with, so its likeness can show a drift but not vouch for a voice.
    pub fn of(&self, clip: &Clip, who: &[f32]) -> Result<Value> {
        let x = clip.at_rate(RATE).samples;
        ensure!(x.len() >= RATE as usize / 2, "voice: half a second is the least that can be measured");
        let on = speaking(&x);
        let first = on.iter().position(|v| *v).unwrap_or(0);
        let last = on.iter().rposition(|v| *v).unwrap_or(0);
        let mut pause = (0, 0);
        let mut run = 0;
        for (i, v) in on.iter().enumerate().take(last + 1).skip(first) {
            run = if *v { 0 } else { run + 1 };
            if run > pause.0 {
                pause = (run, i);
            }
        }
        let secs = |hops: usize| (hops * HOP) as f64 / RATE as f64;
        let peak = x.iter().fold(0f32, |a, v| a.max(v.abs()));
        let voiced = pitches(&x);
        let mut out = json!({
            "seconds": clip.seconds(),
            "peak": peak,
            "level_db": tenth(db(power(&x))),
            "clipped": x.iter().filter(|v| v.abs() >= 0.999).count(),
            "clicks_at_s": clicks(&x),
            "silent_before_s": secs(first),
            "silent_after_s": secs(on.len() - 1 - last),
            "longest_pause_s": secs(pause.0),
            "longest_pause_ends_at_s": secs(pause.1 + 1),
            "parts_of_spectrum_db": spectrum(&self.mel, &x),
            "pitch_hz": median(voiced).map(tenth),
            "clear_of_breath": clear(&x),
            "colour_db": colour(&self.mel, &x),
            "air_db": air(&self.mel, &x),
            "smooth": smooth(&self.mel, &x),
            "likeness": likeness(&self.speaker.embed(&x)?, who),
        });
        let long = STRETCH * RATE as usize;
        if x.len() >= 2 * long {
            let stretches = x.chunks(long).filter(|s| s.len() >= long / 2).map(|s| {
                let spoken = speaking(s).iter().filter(|v| **v).count();
                Ok(json!({
                    "likeness": likeness(&self.speaker.embed(s)?, who),
                    "pitch_hz": median(pitches(s)).map(tenth),
                    "level_db": tenth(db(power(s))),
                    "treble_db": spectrum(&self.mel, s)[3..].iter().map(|d| 10f64.powf(d / 10.0)).sum::<f64>().log10() * 10.0,
                    "speaking": spoken as f64 / (s.len() / HOP) as f64,
                }))
            });
            out["stretches"] = stretches.collect::<Result<Vec<_>>>()?.into();
        }
        Ok(out)
    }
}

/// How many words must change to make `heard` of `text`, and how many `text` has. Case and marks are nothing; a number is
/// its digits.
pub fn words_apart(text: &str, heard: &str) -> (usize, usize) {
    let words = |s: &str| -> Vec<String> {
        let s = s.to_lowercase().replace('\u{2019}', "'").replace('$', " $ ");
        let mut out: Vec<String> = Vec::new();
        for w in s.split(|c: char| c.is_whitespace() || c == '-' || c == '\u{2014}') {
            let w = w.trim_matches(|c: char| !c.is_alphanumeric() && c != '$');
            let number = w.starts_with(|c: char| c.is_ascii_digit());
            let w: String = w.chars().filter(|c| c.is_alphanumeric() || "'$.:%".contains(*c)).collect();
            let ordinal = ["th", "st", "nd", "rd"].iter().find_map(|e| w.strip_suffix(e)).filter(|_| number);
            let w = ordinal.unwrap_or(&w);
            if !w.is_empty() {
                out.push(w.to_string());
            }
        }
        // "$ 399" is said "399 dollars".
        while let Some(i) = out.iter().position(|w| w == "$") {
            out.remove(i);
            out.insert((i + 1).min(out.len()), "dollars".into());
        }
        out
    };
    let (a, b) = (words(text), words(heard));
    let mut row: Vec<usize> = (0..=b.len()).collect();
    for (i, x) in a.iter().enumerate() {
        let mut before = std::mem::replace(&mut row[0], i + 1);
        for (j, y) in b.iter().enumerate() {
            let here = (before + usize::from(x != y)).min(row[j] + 1).min(row[j + 1] + 1);
            before = std::mem::replace(&mut row[j + 1], here);
        }
    }
    (row[b.len()], a.len())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn hum(seconds: f64, hz: f64) -> Vec<f32> {
        let n = (seconds * RATE as f64) as usize;
        let at = |i: usize| std::f64::consts::TAU * hz * i as f64 / RATE as f64;
        (0..n).map(|i| (1..24).map(|k| (at(i) * k as f64).sin() / k as f64).sum::<f64>() as f32 * 0.2).collect()
    }

    #[test]
    fn a_hum_has_its_pitch_and_no_click_until_one_is_put_in() {
        let mut x = hum(1.0, 180.0);
        assert!(clicks(&x).is_empty(), "{:?}", clicks(&x));
        let p = median(pitches(&x)).unwrap();
        assert!((p - 180.0).abs() < 3.0, "{p}");
        x[12_000] += 0.3;
        let c = clicks(&x);
        assert!(c.len() == 1 && (c[0] - 0.5).abs() < 0.001, "{c:?}");
    }

    #[test]
    fn breath_is_heard_among_the_overtones() {
        let full = hum(1.0, 180.0);
        let noise = |i: usize| ((i as u32).wrapping_mul(2_654_435_761).rotate_left(13).wrapping_mul(1_597_334_677) >> 8) as f32 / 8_388_608.0 - 1.0;
        let breathy: Vec<f32> = full.iter().enumerate().map(|(i, v)| v + 0.08 * noise(i)).collect();
        let (full, breathy) = (clear(&full).unwrap(), clear(&breathy).unwrap());
        assert!(full > 0.95 && breathy < full - 0.3, "{full} and {breathy}");
    }

    #[test]
    fn treble_is_where_it_is_put() {
        let mel = Mel::new(RATE, N_FFT, HOP, 1, 12_000.0);
        let low = spectrum(&mel, &hum(1.0, 180.0));
        let high: Vec<f32> = (0..24_000).map(|i| (std::f64::consts::TAU * 9_000.0 * i as f64 / RATE as f64).sin() as f32 * 0.3).collect();
        let high = spectrum(&mel, &high);
        assert!(low[0] > -1.0 && low[3] < -60.0, "{low:?}");
        assert!(high[3] > -1.0 && high[0] < -60.0, "{high:?}");
    }

    #[test]
    fn words_are_counted_as_a_listener_would() {
        assert_eq!(words_apart("Hello, Ann. It costs $399!", "hello ann it costs 399 dollars"), (0, 6));
        assert_eq!(words_apart("On March 14, 1,248 boxes.", "on march 14th 1248 boxes"), (0, 5));
        assert_eq!(words_apart("The kettle is on.", "the cattle is"), (2, 4));
        assert_eq!(words_apart("one two", ""), (2, 2));
    }
}
