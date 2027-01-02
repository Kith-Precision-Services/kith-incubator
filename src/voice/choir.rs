// SPDX-License-Identifier: Apache-2.0
//! Many speaking at once. One thread holds the engine and gives every speech its turn in the same walk, so the weights are
//! read once for all of them; sound goes to each caller through a queue of its own, so nobody waits on a slow listener.
//! A caller who leaves gives up their seat at the next sound.
//!
//! A seat is one voice the machine carries well, so their number is measured (`biweave_voice crowd`), never hoped for:
//! past it a caller is refused at once and can ask elsewhere.

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::mpsc::{channel, Receiver, Sender, TryRecvError};
use std::sync::Arc;
use std::time::{Duration, Instant};

use super::codec::Stream;
use super::engine::Engine;
use super::tell::{Ask, Telling};

/// One thing to be said.
pub struct Part {
    pub ask: Ask,
    /// The voice's sha, when it is one that is kept: its clip is then heard once and remembered.
    pub kept: Option<String>,
}

/// What comes back, in order, closed by `Done` or `Failed`.
pub enum Heard {
    Sound(Vec<f32>),
    Done,
    Failed(String),
}

/// Where the time went, for whoever asks what limits it.
#[derive(Clone, Copy, Debug, Default)]
pub struct Share {
    pub talking: Duration,
    pub decoding: Duration,
}

pub struct Choir {
    door: Sender<Asked>,
    pub seats: usize,
    /// How many may wait beyond the seats.
    line: usize,
    counts: Arc<Counts>,
}

#[derive(Default)]
struct Counts {
    /// Speeches taken on and not yet over, speaking or waiting.
    taken: AtomicUsize,
    gone: AtomicBool,
    talking_us: AtomicUsize,
    decoding_us: AtomicUsize,
}

/// A speech's claim on the choir, given back however it ends.
struct Place(Arc<Counts>);

impl Drop for Place {
    fn drop(&mut self) {
        self.0.taken.fetch_sub(1, Ordering::AcqRel);
    }
}

struct Asked {
    part: Part,
    to: Sender<Heard>,
    place: Place,
}

/// Every seat is taken, and the line behind them.
#[derive(Debug)]
pub struct Full;

impl Choir {
    /// `seats` speak together; `line` more may wait.
    pub fn new(engine: Arc<Engine>, seats: usize, line: usize) -> Choir {
        let (door, parts) = channel();
        let (seats, counts) = (seats.max(1), Arc::new(Counts::default()));
        let c = counts.clone();
        std::thread::Builder::new()
            .name("voice-choir".into())
            .spawn(move || Stand { engine, seats, parts, counts: c, warm: HashMap::new() }.sing())
            .expect("voice: the choir's thread");
        Choir { door, seats, line, counts }
    }

    pub fn ask(&self, part: Part) -> Result<Receiver<Heard>, Full> {
        let room = |n: usize| (n < self.seats + self.line).then_some(n + 1);
        self.counts.taken.fetch_update(Ordering::AcqRel, Ordering::Acquire, room).map_err(|_| Full)?;
        let place = Place(self.counts.clone());
        let (to, from) = channel();
        self.door.send(Asked { part, to, place }).map_err(|_| Full)?;
        Ok(from)
    }

    /// Speeches taken on and not yet over.
    pub fn taken(&self) -> usize {
        self.counts.taken.load(Ordering::Acquire)
    }

    /// Whether its thread still stands. One that fell takes the engine with it, and only a new start brings it back.
    pub fn stands(&self) -> bool {
        !self.counts.gone.load(Ordering::Acquire)
    }

    pub fn share(&self) -> Share {
        let us = |a: &AtomicUsize| Duration::from_micros(a.load(Ordering::Relaxed) as u64);
        Share { talking: us(&self.counts.talking_us), decoding: us(&self.counts.decoding_us) }
    }
}

struct Seat {
    telling: Telling,
    /// The voice's sha while its clip is still being heard for the first time.
    learning: Option<String>,
    to: Sender<Heard>,
    _place: Place,
}

struct Stand {
    engine: Arc<Engine>,
    seats: usize,
    parts: Receiver<Asked>,
    counts: Arc<Counts>,
    /// The decoder as each kept voice's clip leaves it.
    warm: HashMap<String, Stream>,
}

impl Drop for Stand {
    fn drop(&mut self) {
        self.counts.gone.store(true, Ordering::Release);
    }
}

impl Stand {
    fn sing(mut self) {
        let mut seats: Vec<Seat> = Vec::new();
        loop {
            while seats.len() < self.seats {
                let next = if seats.is_empty() {
                    match self.parts.recv() {
                        Ok(p) => p,
                        Err(_) => return,
                    }
                } else {
                    match self.parts.try_recv() {
                        Ok(p) => p,
                        Err(TryRecvError::Empty | TryRecvError::Disconnected) => break,
                    }
                };
                seats.extend(self.seat(next));
            }
            let t = Instant::now();
            let turns = self.engine.talker.turn(&mut seats.iter_mut().map(|s| s.telling.speech()).collect::<Vec<_>>());
            self.counts.talking_us.fetch_add(t.elapsed().as_micros() as usize, Ordering::Relaxed);
            let t = Instant::now();
            let mut turns = turns.into_iter();
            seats.retain_mut(|s| {
                let turn = turns.next().expect("voice: a turn for each seat");
                match s.telling.heed(&self.engine, turn) {
                    Ok(step) => {
                        if let Some(warm) = s.telling.warmed() {
                            if let Some(k) = s.learning.take() {
                                self.warm.insert(k, warm.clone());
                            }
                        }
                        let stays = step.sound.is_empty() || s.to.send(Heard::Sound(step.sound)).is_ok();
                        if step.done {
                            let _ = s.to.send(Heard::Done);
                        }
                        stays && !step.done
                    }
                    Err(e) => {
                        let _ = s.to.send(Heard::Failed(format!("{e:#}")));
                        false
                    }
                }
            });
            self.counts.decoding_us.fetch_add(t.elapsed().as_micros() as usize, Ordering::Relaxed);
        }
    }

    fn seat(&mut self, Asked { part: p, to, place }: Asked) -> Option<Seat> {
        let warm = p.kept.as_ref().and_then(|k| self.warm.get(k)).cloned();
        let learning = if warm.is_none() { p.kept } else { None };
        match Telling::new(&self.engine, p.ask, warm) {
            Ok(telling) => Some(Seat { telling, learning, to, _place: place }),
            Err(e) => {
                let _ = to.send(Heard::Failed(format!("{e:#}")));
                None
            }
        }
    }
}
