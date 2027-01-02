// SPDX-License-Identifier: Apache-2.0
//! The whole voice, held open: a clip into a voice, and words in that voice into sound.

use std::path::Path;
use std::time::{Duration, Instant};

use anyhow::{ensure, Context, Result};

use super::codec::{Decoder, Encoder, Frame, Stream, RATE};
use super::speaker::{SpeakerEncoder, SPEAKER};
use super::store::Store;
use super::talk::{Talker, Voice};
use super::tell::{Ask, Telling};
use super::wav::Clip;

/// The most frames decoded together.
pub const CHUNK: usize = 8;

/// Frames in a speech's next run of sound, when `sent` are out already. The first is short so it comes soon, and each
/// after it is no more than half as long again as the last, so a listener who plays from the first sound is not left
/// waiting while the next is made.
pub fn run_after(sent: usize) -> usize {
    match sent {
        0 => 2,
        1..=2 => 3,
        3..=5 => 4,
        6..=9 => 6,
        _ => CHUNK,
    }
}

pub struct Engine {
    /// Absent from a talker that designs voices, which is told who to be and never hears a clip.
    pub speaker: Option<SpeakerEncoder>,
    pub talker: Talker,
    pub encoder: Encoder,
    pub decoder: Decoder,
}

/// What was said, and how long it took.
pub struct Said {
    pub clip: Clip,
    pub frames: Vec<Frame>,
    /// Why each breath that was said again had to be.
    pub lost: Vec<&'static str>,
    pub least_variety: Option<usize>,
    /// From the call to the first whole breath, and to the last.
    pub first: Duration,
    pub whole: Duration,
    /// Of the time they all took, the decoder's share.
    pub decoding: Duration,
}

impl Engine {
    /// `dir` is the model as upstream lays it out: `model.safetensors`, the tokenizer's files, and `speech_tokenizer/`.
    pub fn open(dir: &Path) -> Result<Engine> {
        Engine::from_files(&dir.join("model.safetensors"), &dir.join("speech_tokenizer/model.safetensors"), dir)
    }

    pub fn from_files(talker: &Path, codec: &Path, words: &Path) -> Result<Engine> {
        let (t, c) = (Store::open(talker)?, Store::open(codec)?);
        Ok(Engine {
            speaker: if t.has("speaker_encoder.fc.weight") { Some(SpeakerEncoder::load(&t, "speaker_encoder")?) } else { None },
            talker: Talker::load(&t, words)?,
            encoder: Encoder::load(&c, "encoder")?,
            decoder: Decoder::load(&c, "decoder")?,
        })
    }

    /// A voice from a clip of it: who speaks alone, or with the clip's own words the clip itself to go on from.
    pub fn voice(&self, clip: &Clip, words: Option<&str>) -> Result<Voice> {
        let (speaker, said) = self.learn(&[(clip.clone(), words.map(str::to_string))])?;
        Ok(Voice { speaker, said: said.into_iter().next(), ..Voice::default() })
    }

    /// A voice from several clips of it: who speaks is the mean of what each clip says of them, and every clip whose
    /// words are given is one to go on from.
    pub fn learn(&self, clips: &[(Clip, Option<String>)]) -> Result<(Vec<f32>, Vec<(String, Vec<Frame>)>)> {
        ensure!(!clips.is_empty(), "voice: a voice needs a clip");
        let hears = self.speaker.as_ref().context("voice: this model designs voices and cannot learn one from a clip")?;
        let (mut speaker, mut said) = (vec![0.0; SPEAKER], Vec::new());
        for (clip, words) in clips {
            let clip = clip.at_rate(RATE);
            let one = hears.embed(&clip.samples)?;
            speaker.iter_mut().zip(one).for_each(|(s, v)| *s += v / clips.len() as f32);
            if let Some(w) = words {
                ensure!(!w.trim().is_empty(), "voice: a clip's words are empty");
                said.push((w.trim().to_string(), self.encoder.encode(&clip.samples)?));
            }
        }
        Ok((speaker, said))
    }

    /// Tells the whole of a text, with the engine to itself.
    pub fn say(&self, ask: Ask) -> Result<Said> {
        self.say_all(vec![ask])?.pop().context("voice: nothing was said")
    }

    /// The decoder as a voice's clip leaves it.
    fn after_clip(&self, voice: &Voice) -> Result<Stream> {
        let mut s = self.decoder.stream();
        if let Some((_, frames)) = &voice.said {
            for some in frames.chunks(CHUNK) {
                self.decoder.push(&mut s, some)?;
            }
        }
        Ok(s)
    }

    /// Tells several at once, each as it would be alone, and sooner together than one after another.
    pub fn say_all(&self, asks: Vec<Ask>) -> Result<Vec<Said>> {
        struct One {
            telling: Telling,
            samples: Vec<f32>,
            first: Option<Duration>,
            whole: Option<Duration>,
        }
        let (start, mut decoding) = (Instant::now(), Duration::ZERO);
        // A voice's clip is heard once, however many speak in it.
        let crowd = asks.len() > 1;
        let mut warm: Option<(Voice, Stream)> = None;
        let mut begin = |ask: Ask| {
            if crowd && warm.as_ref().is_none_or(|(v, _)| *v != ask.voice) {
                warm = Some((ask.voice.clone(), self.after_clip(&ask.voice)?));
            }
            let telling = Telling::new(self, ask, warm.as_ref().map(|(_, s)| s.clone()))?;
            Ok(One { telling, samples: Vec::new(), first: None, whole: None })
        };
        let mut all = asks.into_iter().map(&mut begin).collect::<Result<Vec<_>>>()?;
        while all.iter().any(|o| o.whole.is_none()) {
            let mut now: Vec<&mut One> = all.iter_mut().filter(|o| o.whole.is_none()).collect();
            let turns = self.talker.turn(&mut now.iter_mut().map(|o| o.telling.speech()).collect::<Vec<_>>());
            let t = Instant::now();
            for (o, turn) in now.into_iter().zip(turns) {
                let step = o.telling.heed(self, turn)?;
                if !step.sound.is_empty() {
                    o.first.get_or_insert_with(|| start.elapsed());
                    o.samples.extend(step.sound);
                }
                if step.done {
                    o.whole = Some(start.elapsed());
                }
            }
            decoding += t.elapsed();
        }
        let said = |o: One| Said {
            clip: Clip { rate: RATE, samples: o.samples },
            frames: o.telling.said,
            lost: o.telling.lost,
            least_variety: o.telling.least_variety,
            first: o.first.unwrap_or_default(),
            whole: o.whole.unwrap_or_default(),
            decoding,
        };
        Ok(all.into_iter().map(said).collect())
    }
}
