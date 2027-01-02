// SPDX-License-Identifier: Apache-2.0
//! The voice as a service of its own, behind the doors speech is already asked at, so a caller moves by changing one
//! address:
//!
//! ```text
//!   GET  /health                   200 when well, and what it speaks with; 500 when it has lost what it speaks with
//!   GET  /slots  ·  GET /props     how many it can carry at once and which are taken, in the shape a gateway reads
//!   GET  /v1/models                the one model
//!   GET  /v1/audio/voices          {"voices": [names]}
//!   POST /v1/audio/speech          {"input", "voice", "response_format"?, "stream"?, "language"?, "seed"?, "speed"?, "without"?} into sound
//!   POST /v1/audio/voices/combine  "a+b", ["a", "b"] or "a(2)+b(1)" into a voice file
//!   POST /save-voice               {"name", "voices"}: the same blend, kept on the shelf and ready at once
//! ```
//!
//! It knows nothing of who wrote the words: plain text comes in, and sound goes out. Many speak at once (`choir`), and when
//! every seat is taken a caller is refused at once, 503, to ask elsewhere or come back.
//!
//! A [`Front`] is one address with any number of senses behind it. Speaking is the first; hearing and seeing stand beside
//! it by being a [`Sense`] too, each with its own doors and its own pace, and no door waits on another's.

use std::io::{ErrorKind, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::{ensure, Context, Result};
use serde::Deserialize;
use serde_json::{json, Map, Value};

use crate::nano::infer::serve::{read_http_request, send_json, HttpParseError, ParsedHttp, ServeConfig};

use super::choir::{Choir, Heard, Part};
use super::codec::RATE;
use super::engine::Engine;
use super::pace::Pace;
use super::shelf::{blend, our, ours, write, Card, Kept, Shelf};
use super::read::Reading;
use super::talk::{Manner, Voice, TALKER};
use super::tell;
use super::wav::{pcm16, wav_head, Clip};

/// The longest text taken at once.
const MOST_CHARS: usize = 20_000;
/// Positions the talker was taught to hold: the voice, the words and the frames of one speech together.
const POSITIONS: usize = 32_768;
const LICENSE_OF_A_BLEND: &str = "as the voices it was blended from";

/// One of Biweave's senses, as the front asks it.
pub trait Sense: Send + Sync {
    /// Its name in the front's health.
    fn name(&self) -> &'static str;
    /// The model behind it.
    fn model(&self) -> &'static str;
    /// Its doors, each a method and a path.
    fn doors(&self) -> &'static [(&'static str, &'static str)];
    fn health(&self) -> Value;
    /// Why it cannot answer at all, when it cannot. Busy is well.
    fn lost(&self) -> Option<String>;
    /// The seats it carries well, each taken or free.
    fn seats(&self) -> Vec<bool>;
    /// Answers one request at one of its doors, by its path and body, on the caller's own thread.
    fn answer(&self, to: &mut TcpStream, path: &str, body: &[u8]) -> Answer;
}

/// One address, and the senses behind it.
pub struct Front {
    senses: Vec<Box<dyn Sense>>,
    cfg: ServeConfig,
    /// This start's own word, so a gateway can tell a service that came back from one that never left.
    generation: String,
}

/// Speaking.
pub struct Speaking {
    choir: Choir,
    /// The shelf it speaks from, or `None` for a service open to strangers: then only the voices that come with this crate
    /// can be named, nothing can be blended or kept, and no name ever reaches a file.
    shelf: Option<Shelf>,
    reading: Reading,
}

#[derive(Deserialize)]
struct Ask {
    input: String,
    voice: String,
    #[serde(default)]
    response_format: Option<String>,
    #[serde(default)]
    stream: bool,
    #[serde(default)]
    speed: Option<f64>,
    #[serde(default)]
    language: Option<String>,
    #[serde(default)]
    seed: Option<u64>,
    /// Reading rules to leave off (`read::RULES`).
    #[serde(default)]
    without: Vec<String>,
}

#[derive(Deserialize)]
struct Save {
    name: String,
    voices: Vec<String>,
}

/// A refusal with its status.
pub struct No(pub u16, pub String);

fn no<T>(code: u16, why: impl Into<String>) -> std::result::Result<T, No> {
    Err(No(code, why.into()))
}

pub type Answer = std::result::Result<(), No>;

impl Front {
    pub fn new(senses: Vec<Box<dyn Sense>>, cfg: ServeConfig) -> Result<Front> {
        cfg.validate()?;
        let doors: Vec<_> = senses.iter().flat_map(|s| s.doors()).collect();
        ensure!((1..doors.len()).all(|i| !doors[..i].contains(&doors[i])), "voice: two senses at one door");
        let now = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_micros());
        Ok(Front { senses, cfg, generation: format!("{now:x}") })
    }

    /// Serves until `stop` is set. `ready` hears the address once it is listening.
    pub fn run(self, stop: Arc<AtomicBool>, ready: impl FnOnce(std::net::SocketAddr)) -> Result<()> {
        let at = format!("{}:{}", self.cfg.host, self.cfg.port);
        let door = TcpListener::bind(&at).with_context(|| format!("voice: listening at {at}"))?;
        door.set_nonblocking(true)?;
        ready(door.local_addr()?);
        let me = Arc::new(self);
        let callers = Arc::new(AtomicUsize::new(0));
        while !stop.load(Ordering::Acquire) {
            match door.accept() {
                Ok((mut s, _)) => {
                    s.set_nonblocking(false)?;
                    let _ = s.set_nodelay(true);
                    if callers.fetch_add(1, Ordering::AcqRel) >= me.cfg.max_threads() {
                        let _ = send_json(&mut s, 503, &json!({ "error": "busy" }), &[("Retry-After", "1")]);
                        callers.fetch_sub(1, Ordering::AcqRel);
                        continue;
                    }
                    let (me, callers) = (me.clone(), callers.clone());
                    std::thread::spawn(move || {
                        let done = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| me.meet(s)));
                        callers.fetch_sub(1, Ordering::AcqRel);
                        if done.is_err() {
                            eprintln!("biweave_voice: a caller's thread fell");
                        }
                    });
                }
                Err(e) if e.kind() == ErrorKind::WouldBlock => std::thread::sleep(Duration::from_millis(5)),
                Err(_) => std::thread::sleep(Duration::from_millis(5)),
            }
        }
        Ok(())
    }

    fn meet(&self, mut s: TcpStream) {
        let deadline = Instant::now() + Duration::from_millis(self.cfg.timeout_ms);
        let r = match read_http_request(&mut s, &self.cfg, deadline) {
            Ok(r) => r,
            Err(HttpParseError::IoClosed) => return,
            Err(HttpParseError::Status(code, why, heads)) => {
                let _ = send_json(&mut s, code, &json!({ "error": why }), &heads);
                return;
            }
        };
        if let Err(No(code, why)) = self.answer(&mut s, &r) {
            if code == 500 {
                eprintln!("biweave_voice: {why}");
            }
            let heads: &[(&str, &str)] = if code == 503 { &[("Retry-After", "2")] } else { &[] };
            let _ = send_json(&mut s, code, &json!({ "error": why }), heads);
        }
    }

    fn answer(&self, s: &mut TcpStream, r: &ParsedHttp) -> Answer {
        match (r.method.as_str(), r.path.as_str()) {
            ("GET", "/health") => {
                let lost: Vec<String> = self.senses.iter().filter_map(|s| s.lost()).collect();
                let status = if lost.is_empty() { "healthy".to_string() } else { format!("lost: {}", lost.join("; ")) };
                let mut v = Map::from_iter([("status".to_string(), json!(status))]);
                v.insert("serve".into(), json!(format!("serve_generation={}", self.generation)));
                v.extend(self.senses.iter().map(|s| (s.name().to_string(), s.health())));
                let code = if lost.is_empty() { 200 } else { 500 };
                return send_json(s, code, &v.into(), &[]).map_err(|_| gone());
            }
            ("GET", "/slots") => {
                let all = self.senses.iter().flat_map(|s| s.seats().into_iter().map(|t| (s.name(), t)));
                let slot = |(i, (sense, taken))| json!({ "id": i, "is_processing": taken, "n_ctx": POSITIONS, "sense": sense });
                return told(s, &all.enumerate().map(slot).collect::<Vec<_>>().into());
            }
            ("GET", "/props") => {
                let models: Vec<&str> = self.senses.iter().map(|s| s.model()).collect();
                return told(
                    s,
                    &json!({
                        "model_path": models.join("+"), "build_info": crate::VERSION_LINE,
                        "total_slots": self.senses.iter().map(|s| s.seats().len()).sum::<usize>(),
                        "default_generation_settings": { "n_ctx": POSITIONS },
                    }),
                );
            }
            ("GET", "/v1/models") => {
                let all: Vec<Value> = self.senses.iter().map(|s| json!({ "id": s.model(), "object": "model" })).collect();
                return told(s, &json!({ "object": "list", "data": all }));
            }
            (m, p) => {
                if let Some(sense) = self.senses.iter().find(|s| s.doors().contains(&(m, p))) {
                    return sense.answer(s, p, &r.body);
                }
            }
        }
        let known = |p| ["/health", "/slots", "/props", "/v1/models"].contains(&p) || self.senses.iter().flat_map(|s| s.doors()).any(|d| d.1 == p);
        if known(r.path.as_str()) { no(405, "not by that method") } else { no(404, "no such door") }
    }
}

fn told(s: &mut TcpStream, v: &Value) -> Answer {
    send_json(s, 200, v, &[]).map_err(|_| gone())
}

fn gone() -> No {
    No(499, "the caller left".into())
}

impl Sense for Speaking {
    fn name(&self) -> &'static str {
        "speaking"
    }

    fn model(&self) -> &'static str {
        TALKER
    }

    fn doors(&self) -> &'static [(&'static str, &'static str)] {
        &[
            ("GET", "/v1/audio/voices"),
            ("POST", "/v1/audio/speech"),
            ("POST", "/v1/audio/voices/combine"),
            ("POST", "/save-voice"),
        ]
    }

    fn health(&self) -> Value {
        let (names, sum) = (self.names().unwrap_or_default(), self.shelf.as_ref().and_then(|s| s.sum().ok()));
        json!({
            "model": TALKER, "voices": names.len(), "shelf_sha256": sum,
            "seats": self.choir.seats, "taken": self.choir.taken(),
        })
    }

    fn lost(&self) -> Option<String> {
        (!self.choir.stands()).then(|| "the voice's engine fell and is not coming back by itself".to_string())
    }

    fn seats(&self) -> Vec<bool> {
        (0..self.choir.seats).map(|i| i < self.choir.taken()).collect()
    }

    fn answer(&self, s: &mut TcpStream, path: &str, body: &[u8]) -> Answer {
        match path {
            "/v1/audio/voices/combine" | "/save-voice" if self.shelf.is_none() => no(404, "no such door"),
            "/v1/audio/voices" => told(s, &json!({ "voices": self.names().map_err(|e| No(500, format!("{e:#}")))? })),
            "/v1/audio/speech" => self.speech(s, parsed(body)?),
            "/v1/audio/voices/combine" => {
                let of = match parsed::<Value>(body)? {
                    Value::String(s) => recipe(&s)?,
                    Value::Array(a) => a
                        .iter()
                        .map(|v| v.as_str().map(|n| (n.to_string(), 1.0)).ok_or_else(|| No(400, "each voice is a name".into())))
                        .collect::<std::result::Result<_, _>>()?,
                    _ => return no(400, "a recipe is \"a+b\" or a list of names"),
                };
                let (card, speaker) = self.blended("blend", &of)?;
                let (bytes, _) = write(&card, &speaker, &[]).map_err(|e| No(400, format!("{e:#}")))?;
                send(s, "application/octet-stream", &bytes)
            }
            "/save-voice" => {
                let a: Save = parsed(body)?;
                let (card, speaker) = self.blended(&a.name, &a.voices.into_iter().map(|v| (v, 1.0)).collect::<Vec<_>>())?;
                let shelf = self.shelf.as_ref().ok_or_else(|| No(404, "no such door".into()))?;
                shelf.keep(&card, &speaker, &[]).map_err(|e| No(400, format!("{e:#}")))?;
                told(s, &json!({ "name": a.name, "requested": a.name, "ready": true }))
            }
            _ => no(404, "no such door"),
        }
    }
}

impl Speaking {
    /// `seats` speak together and `line` more may wait for one.
    pub fn new(engine: Arc<Engine>, shelf: Option<Shelf>, reading: Reading, seats: usize, line: usize) -> Speaking {
        Speaking { choir: Choir::new(engine, seats, line), shelf, reading }
    }

    fn names(&self) -> Result<Vec<String>> {
        self.shelf.as_ref().map_or_else(|| Ok(ours()), Shelf::all_names)
    }

    fn kept(&self, name: &str) -> std::result::Result<Kept, No> {
        self.shelf.as_ref().map_or_else(|| our(name), |s| s.get(name)).map_err(|_| No(400, format!("no voice named {name:?}")))
    }

    fn blended(&self, name: &str, of: &[(String, f32)]) -> std::result::Result<(Card, Vec<f32>), No> {
        let parts = of.iter().map(|(n, _)| self.kept(n)).collect::<std::result::Result<Vec<_>, _>>()?;
        let weights: Vec<f32> = of.iter().map(|(_, w)| *w).collect();
        let (speaker, whose) = blend(&parts, &weights).map_err(|e| No(400, format!("{e:#}")))?;
        let made = of.iter().map(|(n, w)| if *w == 1.0 { n.clone() } else { format!("{n}({w})") }).collect::<Vec<_>>();
        Ok((Card::new(name, &format!("blended of {}", made.join("+")), whose, LICENSE_OF_A_BLEND), speaker))
    }

    fn speech(&self, s: &mut TcpStream, a: Ask) -> Answer {
        let text = a.input.trim();
        if text.is_empty() || text.chars().count() > MOST_CHARS {
            return no(400, format!("the input is 1 to {MOST_CHARS} characters"));
        }
        // WAV when nobody asks: both of today's callers read the content type and take what comes.
        let wav = match a.response_format.as_deref() {
            None | Some("wav") => true,
            Some("pcm") => false,
            Some(f) => return no(400, format!("response_format {f:?}: this speaks \"wav\" or \"pcm\"")),
        };
        let of = if self.shelf.is_some() { recipe(&a.voice)? } else { vec![(a.voice.clone(), 1.0)] };
        let (mut voice, key) = match &of[..] {
            [(name, _)] => {
                let k = self.kept(name)?;
                (k.voice, Some(k.sha256))
            }
            _ => (Voice { speaker: self.blended("blend", &of)?.1, ..Voice::default() }, None),
        };
        voice.pace = Pace::at(voice.pace, a.speed.unwrap_or(1.0)).map_err(|e| No(400, format!("{e:#}")))?;
        let manner = Manner { seed: a.seed.unwrap_or(0), ..Manner::default() };
        let language = a.language.unwrap_or_else(|| "english".into());
        let reading = self.reading.clone().without(&a.without).map_err(|e| No(400, format!("{e:#}")))?;
        let ask = tell::Ask { language, manner, reading, live: a.stream, ..tell::Ask::new(text, &voice) };
        let part = Part { ask, kept: key };
        let heard = self.choir.ask(part).map_err(|_| No(503, "busy: every voice here is speaking".into()))?;
        let kind = if wav { "audio/wav" } else { "audio/pcm" };
        let fell = || No(500, "the choir fell silent".into());
        if !a.stream {
            let mut clip = Clip { rate: RATE, samples: Vec::new() };
            loop {
                match heard.recv().map_err(|_| fell())? {
                    Heard::Sound(x) => clip.samples.extend(x),
                    Heard::Done => return send(s, kind, &if wav { clip.pcm16() } else { pcm16(&clip.samples) }),
                    Heard::Failed(why) => return Err(asked(why)),
                }
            }
        }
        // The head goes out with the first sound, so a text that cannot be spoken is still a plain refusal. Once sound has
        // gone out, the only honest sign of a failure is a stream that never closes its last chunk.
        let mut begun = false;
        loop {
            match heard.recv().map_err(|_| fell()) {
                Ok(Heard::Sound(x)) => {
                    if !begun {
                        let head = format!("HTTP/1.1 200 OK\r\nContent-Type: {kind}\r\nTransfer-Encoding: chunked\r\nX-Sample-Rate: {RATE}\r\nConnection: close\r\n\r\n");
                        s.write_all(head.as_bytes()).map_err(|_| gone())?;
                        if wav {
                            chunk(s, &wav_head(RATE, None)).map_err(|_| gone())?;
                        }
                        begun = true;
                    }
                    chunk(s, &pcm16(&x)).map_err(|_| gone())?;
                }
                Ok(Heard::Done) => return s.write_all(b"0\r\n\r\n").map_err(|_| gone()),
                Ok(Heard::Failed(why)) if !begun => return Err(asked(why)),
                Err(no) if !begun => return Err(no),
                Ok(Heard::Failed(why)) => {
                    eprintln!("biweave_voice: a stream ended early: {why}");
                    return Ok(());
                }
                Err(_) => return Ok(()),
            }
        }
    }
}

/// What the caller asked for that cannot be is theirs (400); the rest is ours.
fn asked(why: String) -> No {
    let theirs = ["nothing to say", "no language"].iter().any(|w| why.contains(w));
    No(if theirs { 400 } else { 500 }, why)
}

fn parsed<T: serde::de::DeserializeOwned>(body: &[u8]) -> std::result::Result<T, No> {
    serde_json::from_slice(body).map_err(|e| No(400, format!("the body: {e}")))
}

/// `a`, `a+b` or `a(2)+b(0.5)`.
fn recipe(s: &str) -> std::result::Result<Vec<(String, f32)>, No> {
    s.split('+')
        .map(|part| {
            let part = part.trim();
            match part.strip_suffix(')').and_then(|p| p.split_once('(')) {
                Some((name, w)) => match w.trim().parse::<f32>() {
                    Ok(w) if w.is_finite() && w > 0.0 => Ok((name.trim().to_string(), w)),
                    _ => no(400, format!("a weight is a number above zero, not {w:?}")),
                },
                None if part.is_empty() => no(400, "a voice without a name"),
                None => Ok((part.to_string(), 1.0)),
            }
        })
        .collect()
}

fn chunk(s: &mut TcpStream, b: &[u8]) -> Result<()> {
    ensure!(!b.is_empty(), "voice: an empty chunk would end the stream");
    s.write_all(format!("{:x}\r\n", b.len()).as_bytes())?;
    s.write_all(b)?;
    s.write_all(b"\r\n")?;
    Ok(s.flush()?)
}

fn send(s: &mut TcpStream, kind: &str, body: &[u8]) -> Answer {
    let head = format!("HTTP/1.1 200 OK\r\nContent-Type: {kind}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n", body.len());
    s.write_all(head.as_bytes()).and_then(|_| s.write_all(body)).and_then(|_| s.flush()).map_err(|_| gone())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_recipe_reads_as_it_is_written() {
        let r = |s| recipe(s).map_err(|n| n.1);
        assert_eq!(r("a").unwrap(), [("a".into(), 1.0)]);
        assert_eq!(r("a(2)+b(0.5) + c").unwrap(), [("a".into(), 2.0), ("b".into(), 0.5), ("c".into(), 1.0)]);
        for bad in ["", "a+", "a(0)", "a(-1)", "a(x)", "a(inf)"] {
            assert!(r(bad).is_err(), "{bad:?}");
        }
    }
}
