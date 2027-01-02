// SPDX-License-Identifier: Apache-2.0
//! The voices we keep: one small file each, and the shelf they stand on.
//!
//! A `.voice` is a safetensors file. Its tensors are what the talker needs (the speaker's vector, and the codes of each
//! clip it goes on from); its metadata is the voice's own record: its name, how it was made and from how many clips,
//! whose it is and that they agreed, its license, and a sha over all of it. A file whose sha does not hold is refused,
//! and so is a person's voice without their yes.

use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};

use anyhow::{bail, ensure, Context, Result};
use safetensors::tensor::{Dtype, TensorView};
use safetensors::SafeTensors;
use serde::{Deserialize, Serialize};

use crate::lora::gguf::{sha256_slice, write_file_atomic};

use super::breath::TONE_HZ;
use super::codec::{Frame, BOOKS, CODES};
use super::pace::Pace;
use super::speaker::SPEAKER;
use super::talk::Voice;

/// The calendar's own time, UTC, to the second (civil-from-days over the proleptic Gregorian calendar).
pub fn now_utc() -> String {
    let secs = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_secs());
    utc(secs)
}

fn utc(secs: u64) -> String {
    let (days, s) = (secs / 86_400 + 719_468, secs % 86_400);
    let (era, doe) = (days / 146_097, days % 146_097);
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let (d, m) = (doy - (153 * mp + 2) / 5 + 1, if mp < 10 { mp + 3 } else { mp - 9 });
    let y = yoe + era * 400 + u64::from(m <= 2);
    format!("{y:04}-{m:02}-{d:02}T{:02}:{:02}:{:02}Z", s / 3_600, s / 60 % 60, s % 60)
}

const FORM: &str = "biweave.voice.v1";
const RECORD: &str = "record";
const SHA: &str = "sha256";
const END: &str = "voice";

/// Whose voice it is.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Whose {
    /// No person's: made by us, or by another engine from no person's recording.
    NoOnes,
    /// A person's, kept only with their own yes: who they are, and what they agreed to, when.
    Person { name: String, agreed: String },
}

/// A clip the voice goes on from.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Said {
    pub words: String,
    pub frames: usize,
}

/// A voice's record.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Card {
    pub form: String,
    pub name: String,
    /// How it was made, in a sentence a person can read.
    pub made: String,
    pub whose: Whose,
    pub license: String,
    /// The talker whose vector this is; another talker's voices are not its own.
    pub talker: String,
    pub made_at: String,
    /// Clips heard to make it, and how long they ran together.
    pub clips_heard: usize,
    pub seconds_heard: f64,
    /// Its clips, in order, and how many of the first of them it goes on from when it speaks. The rest are what it can be
    /// tuned on.
    pub said: Vec<Said>,
    pub goes_on_from: usize,
    /// Its own tone, in dB at each of [`super::breath::TONE_HZ`]: what the talker leaves out of this voice or puts in, given
    /// back. Found by listening, when it is trained.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tone_db: Vec<f32>,
    /// Its own pace, found the same way.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pace: Option<Pace>,
    /// Its tuning, when it has been tuned.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub taught: Option<TaughtBy>,
}

/// A training, as its record keeps it: the clips learned from and held out, the step kept (0 when no tuning sounded closer
/// than going on from the right number of clips), and how far the voice sounds from the held-out clips, in dB, before and
/// after.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TaughtBy {
    pub clips: usize,
    pub held_out: usize,
    pub step: usize,
    pub apart_before_db: f64,
    pub apart_after_db: f64,
}

pub struct Kept {
    pub card: Card,
    pub voice: Voice,
    /// Every clip it keeps, those it goes on from first.
    pub clips: Vec<(String, Vec<Frame>)>,
    pub sha256: String,
}

impl Card {
    pub fn new(name: &str, made: &str, whose: Whose, license: &str) -> Card {
        Card {
            form: FORM.into(),
            name: name.into(),
            made: made.into(),
            whose,
            license: license.into(),
            talker: super::talk::TALKER.into(),
            made_at: now_utc(),
            clips_heard: 0,
            seconds_heard: 0.0,
            said: Vec::new(),
            goes_on_from: 1,
            tone_db: Vec::new(),
            pace: None,
            taught: None,
        }
    }

    fn check(&self) -> Result<()> {
        ensure!(self.form == FORM, "voice: {:?} is a {}, and this reads {FORM}", self.name, self.form);
        named(&self.name)?;
        ensure!(self.talker == super::talk::TALKER, "voice: {} was made for {}", self.name, self.talker);
        self.pace.map_or(Ok(()), Pace::check)?;
        let tone = &self.tone_db;
        ensure!(tone.is_empty() || tone.len() == TONE_HZ.len() && tone.iter().all(|d| d.is_finite()), "voice: {} has a tone of {tone:?}", self.name);
        ensure!(!self.made.trim().is_empty() && !self.license.trim().is_empty(), "voice: {} does not say how it was made, or under what license", self.name);
        if let Whose::Person { name, agreed } = &self.whose {
            let told = !name.trim().is_empty() && !agreed.trim().is_empty();
            ensure!(told, "voice: {} is a person's voice, and its record does not say who and that they agreed", self.name);
        }
        Ok(())
    }
}

/// A name is a file's name and a caller's word: lower case letters, digits, `_` and `-`.
fn named(name: &str) -> Result<()> {
    let plain = name.chars().all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '_' || c == '-');
    let starts = name.starts_with(|c: char| c.is_ascii_alphanumeric());
    ensure!(plain && starts && name.len() <= 64, "voice: {name:?} is no name: a-z, 0-9, _ and -, 64 at most");
    Ok(())
}

fn raw(speaker: &[f32], codes: &[u16]) -> (Vec<u8>, Vec<u8>) {
    (speaker.iter().flat_map(|v| v.to_le_bytes()).collect(), codes.iter().flat_map(|v| v.to_le_bytes()).collect())
}

/// The sha a voice carries: its record, its speaker and its codes, in that order.
fn seal(record: &str, speaker: &[u8], codes: &[u8]) -> String {
    sha256_slice(&[record.as_bytes(), speaker, codes].concat())
}

/// A voice as its file's bytes, and its sha.
pub fn write(card: &Card, speaker: &[f32], said: &[(String, Vec<Frame>)]) -> Result<(Vec<u8>, String)> {
    let mut card = card.clone();
    card.said = said.iter().map(|(words, f)| Said { words: words.clone(), frames: f.len() }).collect();
    card.goes_on_from = card.goes_on_from.min(said.len());
    card.check()?;
    ensure!(speaker.len() == SPEAKER && speaker.iter().all(|v| v.is_finite()), "voice: {} has no whole speaker", card.name);
    let codes: Vec<u16> = said.iter().flat_map(|(_, f)| f.iter().flatten().copied()).collect();
    ensure!(codes.iter().all(|&c| (c as usize) < CODES), "voice: {} holds a code that is none", card.name);
    let record = serde_json::to_string(&card)?;
    let (s, c) = raw(speaker, &codes);
    let sha = seal(&record, &s, &c);
    let tensors = [
        ("speaker", TensorView::new(Dtype::F32, vec![SPEAKER], &s)?),
        ("codes", TensorView::new(Dtype::U16, vec![codes.len() / BOOKS, BOOKS], &c)?),
    ];
    let meta = HashMap::from([(RECORD.to_string(), record), (SHA.to_string(), sha.clone())]);
    Ok((safetensors::serialize(tensors, Some(meta))?, sha))
}

/// A voice from its file's bytes, held to its own sha.
pub fn read(bytes: &[u8]) -> Result<Kept> {
    let (_, head) = SafeTensors::read_metadata(bytes)?;
    let meta = head.metadata().as_ref().context("voice: no record in it")?;
    let record = meta.get(RECORD).context("voice: no record in it")?;
    let sha256 = meta.get(SHA).context("voice: no sha in it")?.clone();
    let t = SafeTensors::deserialize(bytes)?;
    let (s, c) = (t.tensor("speaker")?, t.tensor("codes")?);
    ensure!(s.dtype() == Dtype::F32 && s.shape() == [SPEAKER], "voice: its speaker is {:?}", s.shape());
    ensure!(c.dtype() == Dtype::U16 && c.shape().len() == 2 && c.shape()[1] == BOOKS, "voice: its codes are {:?}", c.shape());
    ensure!(seal(record, s.data(), c.data()) == sha256, "voice: its sha does not hold; the file was changed");
    let card: Card = serde_json::from_str(record).context("voice: its record")?;
    card.check()?;
    let speaker = s.data().chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect();
    let mut codes = c.data().chunks_exact(2).map(|b| u16::from_le_bytes([b[0], b[1]]));
    let frames: Vec<Frame> = (0..c.shape()[0]).map(|_| std::array::from_fn(|_| codes.next().unwrap_or(0))).collect();
    ensure!(frames.iter().flatten().all(|&c| (c as usize) < CODES), "voice: a code in it is none");
    ensure!(card.said.iter().map(|s| s.frames).sum::<usize>() == frames.len(), "voice: its clips and its codes disagree");
    let mut rest = frames.as_slice();
    let clips: Vec<(String, Vec<Frame>)> = card
        .said
        .iter()
        .map(|s| {
            let (mine, after) = rest.split_at(s.frames);
            rest = after;
            (s.words.clone(), mine.to_vec())
        })
        .collect();
    let first = &clips[..card.goes_on_from.min(clips.len())];
    let words: Vec<&str> = first.iter().map(|(w, _)| w.as_str()).collect();
    let said = (!first.is_empty()).then(|| (words.join(" "), first.iter().flat_map(|(_, f)| f.iter().copied()).collect()));
    Ok(Kept { voice: Voice { speaker, said, described: None, tone: card.tone_db.clone(), pace: card.pace }, clips, card, sha256 })
}

/// The voices that come with this crate, designed from words and nobody's: always there to speak in, on no shelf.
const OURS: [(&str, &[u8]); 6] = [
    ("anna", include_bytes!("ours/anna.voice")),
    ("grace", include_bytes!("ours/grace.voice")),
    ("henry", include_bytes!("ours/henry.voice")),
    ("leo", include_bytes!("ours/leo.voice")),
    ("lucy", include_bytes!("ours/lucy.voice")),
    ("sam", include_bytes!("ours/sam.voice")),
];

/// The names of the voices that come with this crate.
pub fn ours() -> Vec<String> {
    OURS.iter().map(|(n, _)| n.to_string()).collect()
}

/// One of the voices that come with this crate, by its plain name and nothing else.
pub fn our(name: &str) -> Result<Kept> {
    let (_, b) = OURS.iter().find(|(n, _)| *n == name).with_context(|| format!("voice: no voice named {name:?}"))?;
    read(b)
}

/// The shelf: a directory of `.voice` files. Nothing on it is ever written over or deleted; what is retired, or made
/// again under the same name, moves to `retired/` with the time it left.
pub struct Shelf {
    dir: PathBuf,
}

impl Shelf {
    pub fn open(dir: &Path) -> Result<Shelf> {
        fs::create_dir_all(dir).with_context(|| format!("voice: the shelf {}", dir.display()))?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            fs::set_permissions(dir, fs::Permissions::from_mode(0o700))?;
        }
        Ok(Shelf { dir: dir.to_path_buf() })
    }

    pub fn path(&self, name: &str) -> Result<PathBuf> {
        named(name)?;
        Ok(self.dir.join(format!("{name}.{END}")))
    }

    /// A voice by its name: the shelf's own, or one that comes with this crate.
    pub fn get(&self, name: &str) -> Result<Kept> {
        let p = self.path(name)?;
        if !p.exists() {
            return our(name);
        }
        let b = fs::read(&p).with_context(|| format!("voice: no voice named {name:?}"))?;
        let k = read(&b).with_context(|| format!("voice: {}", p.display()))?;
        ensure!(k.card.name == name, "voice: {} holds {:?}", p.display(), k.card.name);
        Ok(k)
    }

    pub fn names(&self) -> Result<Vec<String>> {
        let mut out = Vec::new();
        for e in fs::read_dir(&self.dir)? {
            let p = e?.path();
            if p.extension().is_some_and(|x| x == END) {
                out.extend(p.file_stem().and_then(|s| s.to_str()).map(str::to_string));
            }
        }
        out.sort();
        Ok(out)
    }

    /// Every name that can be asked for: the shelf's and those that come with this crate.
    pub fn all_names(&self) -> Result<Vec<String>> {
        let mut all = self.names()?;
        all.extend(ours());
        all.sort();
        all.dedup();
        Ok(all)
    }

    /// One sha for the whole shelf, over every voice's name and its own sha, each read and held to it. Two shelves with
    /// the same sum hold the same voices, so a copy is checked by asking both for one line.
    pub fn sum(&self) -> Result<String> {
        let lines = self.names()?.iter().map(|n| Ok(format!("{}  {n}\n", self.get(n)?.sha256))).collect::<Result<Vec<_>>>()?;
        Ok(sha256_slice(lines.concat().as_bytes()))
    }

    /// Keeps a voice and answers its sha. One that stands under the name already moves to `retired/` first.
    pub fn keep(&self, card: &Card, speaker: &[f32], said: &[(String, Vec<Frame>)]) -> Result<String> {
        let (bytes, sha) = write(card, speaker, said)?;
        read(&bytes)?;
        let p = self.path(&card.name)?;
        if p.exists() {
            self.retire(&card.name)?;
        }
        write_file_atomic(&p, &bytes)?;
        Ok(sha)
    }

    /// Takes a voice off the shelf, kept in `retired/`.
    pub fn retire(&self, name: &str) -> Result<PathBuf> {
        let p = self.path(name)?;
        ensure!(p.exists(), "voice: no voice named {name:?}");
        let away = self.dir.join("retired");
        fs::create_dir_all(&away)?;
        let at = now_utc().replace(':', "");
        for n in 0..1_000 {
            let to = away.join(format!("{name}.{at}{}.{END}", if n == 0 { String::new() } else { format!("-{n}") }));
            if !to.exists() {
                fs::rename(&p, &to)?;
                return Ok(to);
            }
        }
        bail!("voice: no room for {name} among the retired")
    }
}

/// Who would speak if these were one: the weighted mean of their vectors (even, when no weight is given). A person in the
/// blend is a person in what comes of it, so a blend with one is refused: their yes was for their own voice.
pub fn blend(parts: &[Kept], weights: &[f32]) -> Result<(Vec<f32>, Whose)> {
    ensure!(parts.len() > 1, "voice: a blend is of two voices or more");
    ensure!(weights.is_empty() || weights.len() == parts.len(), "voice: {} voices and {} weights", parts.len(), weights.len());
    ensure!(weights.iter().all(|w| w.is_finite() && *w > 0.0), "voice: a weight is above zero");
    if let Some(p) = parts.iter().find(|p| p.card.whose != Whose::NoOnes) {
        bail!("voice: {} is a person's voice, and is not blended", p.card.name);
    }
    let weight = |i: usize| weights.get(i).copied().unwrap_or(1.0);
    let whole: f32 = (0..parts.len()).map(weight).sum();
    let mut speaker = vec![0.0; SPEAKER];
    for (i, p) in parts.iter().enumerate() {
        speaker.iter_mut().zip(&p.voice.speaker).for_each(|(s, v)| *s += v * weight(i) / whole);
    }
    Ok((speaker, Whose::NoOnes))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_calendar_is_read_right() {
        assert_eq!(utc(0), "1970-01-01T00:00:00Z");
        assert_eq!(utc(951_827_696), "2000-02-29T12:34:56Z");
        assert_eq!(utc(4_102_444_799), "2099-12-31T23:59:59Z");
    }

    fn card(name: &str, whose: Whose) -> Card {
        Card::new(name, "made for a test", whose, "apache-2.0")
    }

    fn some() -> (Vec<f32>, Vec<(String, Vec<Frame>)>) {
        let speaker = (0..SPEAKER).map(|i| (i as f32).sin()).collect();
        (speaker, vec![("one two".into(), vec![[3; BOOKS], [9; BOOKS]]), ("three".into(), vec![[2_047; BOOKS]])])
    }

    #[test]
    fn a_voice_kept_comes_back_whole_and_a_changed_one_is_refused() {
        let d = tempfile::tempdir().unwrap();
        let s = Shelf::open(d.path()).unwrap();
        let (speaker, said) = some();
        let sha = s.keep(&Card { goes_on_from: 2, ..card("ada_1", Whose::NoOnes) }, &speaker, &said).unwrap();
        let k = s.get("ada_1").unwrap();
        assert_eq!((&k.sha256, &k.voice.speaker, &k.clips), (&sha, &speaker, &said));
        assert_eq!(k.voice.said, Some(("one two three".into(), vec![[3; BOOKS], [9; BOOKS], [2_047; BOOKS]])));
        let (one, _) = write(&card("ada_2", Whose::NoOnes), &speaker, &said).unwrap();
        assert_eq!(read(&one).unwrap().voice.said, Some(said[0].clone()), "it goes on from the first unless told");
        assert_eq!(k.card.said, [Said { words: "one two".into(), frames: 2 }, Said { words: "three".into(), frames: 1 }]);
        let p = s.path("ada_1").unwrap();
        let mut b = fs::read(&p).unwrap();
        *b.last_mut().unwrap() ^= 1;
        fs::write(&p, b).unwrap();
        assert!(format!("{:#}", s.get("ada_1").err().unwrap()).contains("sha does not hold"));
    }

    #[test]
    fn a_shelf_copied_whole_has_the_same_sum_and_no_other_shelf_has_it() {
        let (a, b) = (tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap());
        let (one, two) = (Shelf::open(a.path()).unwrap(), Shelf::open(b.path()).unwrap());
        let (speaker, said) = some();
        for n in ["x", "y"] {
            one.keep(&card(n, Whose::NoOnes), &speaker, &said).unwrap();
            fs::copy(one.path(n).unwrap(), two.path(n).unwrap()).unwrap();
        }
        assert_eq!(one.sum().unwrap(), two.sum().unwrap());
        two.keep(&card("y", Whose::NoOnes), &speaker, &said[..1]).unwrap();
        assert_ne!(one.sum().unwrap(), two.sum().unwrap());
        fs::write(one.path("x").unwrap(), b"not a voice").unwrap();
        assert!(one.sum().is_err(), "a shelf with a broken voice has no sum");
    }

    #[test]
    fn our_own_voices_are_whole_nobodys_and_always_there() {
        let d = tempfile::tempdir().unwrap();
        let s = Shelf::open(d.path()).unwrap();
        assert_eq!(s.all_names().unwrap(), ours());
        for n in ours() {
            let k = s.get(&n).unwrap();
            assert!(k.card.name == n && k.card.whose == Whose::NoOnes && k.voice.said.is_some(), "{n}");
        }
        for bad in ["nobody", "../grace", "grace.voice", "/etc/passwd", "Grace", ""] {
            assert!(s.get(bad).is_err() && our(bad).is_err(), "{bad:?}");
        }
        let (speaker, said) = some();
        s.keep(&card("grace", Whose::NoOnes), &speaker, &said).unwrap();
        assert_eq!(s.get("grace").unwrap().card.made, "made for a test", "the shelf's own comes first");
    }

    #[test]
    fn nothing_is_written_over_or_lost() {
        let d = tempfile::tempdir().unwrap();
        let s = Shelf::open(d.path()).unwrap();
        let (speaker, said) = some();
        for _ in 0..3 {
            s.keep(&card("b", Whose::NoOnes), &speaker, &said).unwrap();
        }
        s.retire("b").unwrap();
        assert!(s.names().unwrap().is_empty() && s.get("b").is_err() && s.retire("b").is_err());
        assert_eq!(fs::read_dir(d.path().join("retired")).unwrap().count(), 3);
    }

    #[test]
    fn a_blend_is_the_mean_and_never_of_a_person() {
        let of = |v: f32, whose| {
            let (b, _) = write(&card("x", whose), &vec![v; SPEAKER], &[]).unwrap();
            read(&b).unwrap()
        };
        let (a, b) = (of(1.0, Whose::NoOnes), of(4.0, Whose::NoOnes));
        assert!(a.voice.said.is_none());
        let parts = [a, b];
        assert_eq!(blend(&parts, &[]).unwrap().0[7], 2.5);
        assert_eq!(blend(&parts, &[2.0, 1.0]).unwrap().0[7], 2.0);
        assert!(blend(&parts, &[1.0]).is_err() && blend(&parts, &[1.0, 0.0]).is_err() && blend(&parts[..1], &[]).is_err());
        let [a, _] = parts;
        let p = of(2.0, Whose::Person { name: "A Person".into(), agreed: "yes, on a day".into() });
        assert!(blend(&[a, p], &[]).is_err());
    }

    #[test]
    fn a_persons_voice_needs_their_yes_and_a_name_cannot_leave_the_shelf() {
        let (speaker, said) = some();
        let person = |agreed: &str| card("c", Whose::Person { name: "A Person".into(), agreed: agreed.into() });
        assert!(write(&person(" "), &speaker, &said).is_err());
        assert!(write(&person("their own words, and the day"), &speaker, &said).is_ok());
        for bad in ["", "../x", "A", "a b", "a/b", ".a", "-a"] {
            assert!(write(&card(bad, Whose::NoOnes), &speaker, &said).is_err(), "{bad:?}");
        }
    }
}
