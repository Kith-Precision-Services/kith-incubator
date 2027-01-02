// SPDX-License-Identifier: Apache-2.0
//! A text told from beginning to end, a breath at a time: each breath spoken from the voice afresh, its edges made clean,
//! and said again with another seed if it loses its way. One telling is the same whether it has the engine to itself or
//! takes turns in a crowd.

use std::collections::VecDeque;

use anyhow::{bail, ensure, Result};

use super::breath::{breaths, least_variety, Bounds, Breath, Bright, Edges, Even, ROUND};
use super::codec::{Frame, Stream};
use super::engine::{run_after, Engine, CHUNK};
use super::pace::Pacing;
use super::read::Reading;
use super::talk::{Manner, Speech, Track, Turn, Voice};

/// Times a breath is tried before the telling gives up on it.
const TRIES: u64 = 4;

#[derive(Clone)]
pub struct Ask {
    pub text: String,
    pub voice: Voice,
    pub language: String,
    pub track: Track,
    pub manner: Manner,
    pub reading: Reading,
    /// Sound is wanted as it is made. Once a breath has been heard it cannot be said again, so one that loses its way is
    /// cut there; a telling that is not live is heard only when each breath is whole.
    pub live: bool,
}

impl Ask {
    /// This text in this voice, every other choice as it usually is.
    pub fn new(text: &str, voice: &Voice) -> Ask {
        Ask {
            text: text.to_string(),
            voice: voice.clone(),
            language: "english".into(),
            track: Track::Beside,
            manner: Manner::default(),
            reading: Reading::default(),
            live: false,
        }
    }
}

pub struct Telling {
    ask: Ask,
    ahead: VecDeque<Breath>,
    now: Breath,
    bounds: Bounds,
    /// Which breath this is, and which try at it.
    nth: u64,
    tries: u64,
    speech: Speech,
    /// The voice's clip still to be heard by the decoder; once it is, `warm` is the decoder as every breath begins.
    clip: VecDeque<Frame>,
    warm: Stream,
    stream: Option<Stream>,
    bright: Bright,
    edges: Edges,
    /// The voice's own pace, when it has one.
    pacing: Option<Pacing>,
    /// The loudness as it stands, and as it stood when this breath began, for a breath that must be said again.
    even: [Even; 2],
    frames: Vec<Frame>,
    sent: usize,
    /// Sound of this breath not yet let out.
    held: Vec<f32>,
    /// Breaths that lost their way and were said again, or cut.
    pub lost: Vec<&'static str>,
    /// The least variety any breath came down to, lost ones too.
    pub least_variety: Option<usize>,
    /// Every frame that was sounded, breath after breath.
    pub said: Vec<Frame>,
}

/// What a turn brought a telling.
pub struct Step {
    pub sound: Vec<f32>,
    pub done: bool,
}

impl Telling {
    /// `warm` is the decoder after the voice's clip, when someone has it already.
    pub fn new(engine: &Engine, ask: Ask, warm: Option<Stream>) -> Result<Telling> {
        let mut ahead: VecDeque<Breath> = breaths(&ask.reading.read(&ask.text, &ask.language)).into();
        let Some(now) = ahead.pop_front() else { bail!("voice: nothing to say") };
        let speech = begin(engine, &ask, &now, 0, 0)?;
        let clip = if warm.is_some() { VecDeque::new() } else { ask.voice.said.iter().flat_map(|(_, f)| f.iter().copied()).collect() };
        Ok(Telling {
            bounds: Bounds::of(&now.text),
            bright: Bright::with(&ask.voice.tone),
            pacing: ask.voice.pace.map(Pacing::new),
            ask,
            ahead,
            now,
            nth: 0,
            tries: 0,
            speech,
            clip,
            warm: warm.unwrap_or_else(|| engine.decoder.stream()),
            stream: None,
            edges: Edges::default(),
            even: Default::default(),
            frames: Vec::new(),
            sent: 0,
            held: Vec::new(),
            lost: Vec::new(),
            least_variety: None,
            said: Vec::new(),
        })
    }

    pub fn speech(&mut self) -> &mut Speech {
        &mut self.speech
    }

    /// The decoder as the voice's clip leaves it, once it has been heard.
    pub fn warmed(&self) -> Option<&Stream> {
        self.clip.is_empty().then_some(&self.warm)
    }

    /// Takes in what the last turn brought its speech.
    pub fn heed(&mut self, engine: &Engine, turn: Result<Turn>) -> Result<Step> {
        // A stretch of the clip a turn, so a new voice never stops a crowd.
        self.hear_clip(engine, CHUNK)?;
        let ended = match turn? {
            Turn::Reading => return Ok(Step { sound: Vec::new(), done: false }),
            Turn::Frame(f) => {
                self.frames.push(f);
                false
            }
            Turn::Ended => true,
        };
        if let Some(v) = least_variety(&self.frames[self.frames.len().saturating_sub(ROUND)..]) {
            self.least_variety = Some(self.least_variety.map_or(v, |l| l.min(v)));
        }
        if let Some(why) = self.bounds.lost(&self.frames, ended) {
            self.lost.push(why);
            if !self.ask.live {
                self.tries += 1;
                ensure!(self.tries < TRIES, "voice: {TRIES} tries and the words were not said: {why}");
                return self.again(engine);
            }
            return self.next(engine);
        }
        if ended || self.frames.len() - self.sent == run_after(self.sent) {
            self.sound(engine)?;
        }
        if ended {
            return self.next(engine);
        }
        let sound = if self.ask.live { std::mem::take(&mut self.held) } else { Vec::new() };
        Ok(Step { sound, done: false })
    }

    fn hear_clip(&mut self, engine: &Engine, most: usize) -> Result<()> {
        let mut heard = 0;
        while !self.clip.is_empty() && heard < most {
            let n = CHUNK.min(self.clip.len());
            let f: Vec<Frame> = self.clip.drain(..n).collect();
            engine.decoder.push(&mut self.warm, &f)?;
            heard += n;
        }
        Ok(())
    }

    /// Makes sound of the frames that wait.
    fn sound(&mut self, engine: &Engine) -> Result<()> {
        if self.sent < self.frames.len() {
            self.hear_clip(engine, usize::MAX)?;
            let warm = &self.warm;
            let stream = self.stream.get_or_insert_with(|| warm.clone());
            let mut x = engine.decoder.push(stream, &self.frames[self.sent..])?;
            self.bright.push(&mut x);
            self.sent = self.frames.len();
            let x = self.edges.push(&x);
            self.hold(x);
        }
        Ok(())
    }

    fn hold(&mut self, mut x: Vec<f32>) {
        if let Some(p) = &mut self.pacing {
            x = p.push(&x);
        }
        self.level(x);
    }

    fn level(&mut self, mut x: Vec<f32>) {
        if self.ask.reading.loudness {
            self.even[0].push(&mut x);
        }
        self.held.extend(x);
    }

    /// Ends this breath and begins the next, or ends the telling.
    fn next(&mut self, engine: &Engine) -> Result<Step> {
        let last = self.edges.end(self.now.rest_s);
        self.hold(last);
        if let Some(last) = self.pacing.as_mut().map(Pacing::end) {
            self.level(last);
        }
        self.said.extend_from_slice(&self.frames[..self.sent]);
        let sound = std::mem::take(&mut self.held);
        let Some(next) = self.ahead.pop_front() else { return Ok(Step { sound, done: true }) };
        (self.bounds, self.now) = (Bounds::of(&next.text), next);
        (self.nth, self.tries) = (self.nth + 1, 0);
        self.even[1] = self.even[0].clone();
        self.again(engine)?;
        Ok(Step { sound, done: false })
    }

    fn again(&mut self, engine: &Engine) -> Result<Step> {
        self.speech = begin(engine, &self.ask, &self.now, self.nth, self.tries)?;
        self.even[0] = self.even[1].clone();
        (self.stream, self.bright, self.edges, self.sent) = (None, Bright::with(&self.ask.voice.tone), Edges::default(), 0);
        self.pacing = self.ask.voice.pace.map(Pacing::new);
        self.frames.clear();
        self.held.clear();
        Ok(Step { sound: Vec::new(), done: false })
    }
}

fn begin(engine: &Engine, a: &Ask, b: &Breath, nth: u64, tries: u64) -> Result<Speech> {
    // Each breath and each try has a seed of its own, all of them the asker's.
    let seed = a.manner.seed.wrapping_add(nth.wrapping_mul(1_000_003)).wrapping_add(tries.wrapping_mul(0x9e37_79b9_7f4a_7c15));
    engine.talker.speak(&b.text, &a.voice, Some(&a.language), a.track, Manner { seed, ..a.manner })
}
