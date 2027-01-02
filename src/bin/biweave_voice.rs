// SPDX-License-Identifier: Apache-2.0
//! `biweave_voice`: Biweave's voice, standing on its own.
//!
//!   biweave_voice speak --model DIR --voice NAME --text "..." --out said.wav
//!   biweave_voice speak --model DIR --from clip.wav [--words "what the clip says"] --text "..." --out said.wav
//!   biweave_voice voices list | show NAME | retire NAME
//!   biweave_voice voices make NAME --model DIR --clip a.wav --words "..." [--clip b.wav --words "..."] --made "..."
//!                             --license L --whose mine --person "Your Name"
//!
//! Use your own voice, or one whose owner has said yes. `voices make` asks whose voice it is and whether they agreed,
//! and keeps the answer in the voice's record.
//!
//!   biweave_voice voices study --model DIR --clips clips.json [--of 1,2,4,8] [--hold 4] [--steps 60]
//!                             how much each added clip helps, and where more stop helping
//!   biweave_voice voices train NAME --model DIR [--steps 60]
//!                             tune the voice's own file on the clips it keeps; the model is not touched
//!   biweave_voice voices design --model DESIGN_DIR --who "a woman of forty, warm and low..." --text "..." --out clip.wav
//!                             a clip in a voice nobody has, from its description, to make a voice from
//!   biweave_voice voices blend NAME --of a,b [--weights 2,1] --made "..." --license L
//!   biweave_voice voices audition NAME --model DIR --out said.wav
//!   biweave_voice serve --model DIR [--host 127.0.0.1] [--port 8790] [--seats 4]     the doors of serve.rs
//!   biweave_voice crowd --model DIR --voice NAME [--of 1,2,4,8]         how many can speak at once here
//!   biweave_voice codec --model DIR --from clip.wav --out back.wav      a clip into its codes and back
//!   biweave_voice pack --codec model.safetensors --clip clip.wav --out codec.gguf [--half]     the codec as one GGUF
//!   biweave_voice proof --model DIR --from clip.wav [--words ...] --set sentences.json --seeds 1,2,3 --out DIR
//!                                                                       a set of sentences spoken, each timed
//!   biweave_voice measure --model DIR --against clip.wav clip.wav...    level, treble, clicks, silence, pitch, drift
//!   biweave_voice hear --ear DIR clip.wav...                            what each clip says, by Biweave's own hearing

use std::io::IsTerminal;
use std::path::PathBuf;
use std::process::ExitCode;
use std::sync::atomic::AtomicBool;
use std::sync::Arc;
use std::time::Instant;

use anyhow::{anyhow, bail, ensure, Context, Result};
use clap::{Args, Parser, Subcommand, ValueEnum};
use incubator::voice::breath::least_variety;
use incubator::voice::choir::{Choir, Heard, Part};
use incubator::voice::codec::{Decoder, Encoder, HOP, RATE};
use incubator::voice::ear::Ear;
use incubator::voice::engine::Engine;
use incubator::voice::kern;
use incubator::voice::measure::{tilt, Measure};
use incubator::voice::pack::{self, Keep};
use incubator::voice::pool;
use incubator::voice::read::Reading;
use incubator::nano::infer::serve::ServeConfig;
use incubator::voice::serve::{Front, Speaking};
use incubator::voice::shelf::{self, Card, Kept, Shelf, TaughtBy, Whose};
use incubator::voice::speaker::SpeakerEncoder;
use incubator::voice::store::Store;
use incubator::voice::talk::{Manner, Track, Voice};
use incubator::voice::tell::Ask;
use incubator::voice::pace::Pace;
use incubator::voice::train::{joined, surprise_of, teach, Course, Said, SideBySide, Surprise};
use incubator::voice::wav::Clip;

#[derive(Parser)]
#[command(name = "biweave_voice", version = incubator::VERSION_LINE, about = "Biweave's voice: text in, speech out")]
struct Cli {
    /// Threads to speak with
    #[arg(long, global = true, default_value_t = pool::default_threads())]
    threads: usize,
    /// Where the voices are kept (else $BIWEAVE_VOICES, else .biweave/voices at home)
    #[arg(long, global = true)]
    shelf: Option<PathBuf>,
    #[command(subcommand)]
    verb: Verb,
}

/// The voices we keep
#[derive(Subcommand)]
enum Voices {
    /// Every voice on the shelf, its record a line each
    List,
    Show {
        name: String,
    },
    Make(Make),
    /// How surprised the talker is by clips held out, as a voice is made from more and more of the others: from the mean of
    /// who they say is speaking, from going on from them, and from tuning
    Study {
        #[arg(long)]
        model: PathBuf,
        /// A json list of {"clip", "words"}
        #[arg(long)]
        clips: PathBuf,
        #[arg(long, value_delimiter = ',', default_value = "1,2,4,8")]
        of: Vec<usize>,
        #[arg(long, default_value_t = 4)]
        hold: usize,
        #[arg(long, default_value_t = Course::default().steps)]
        steps: usize,
        #[arg(long, default_value_t = Course::default().rate)]
        rate: f32,
        #[arg(long, default_value = "english")]
        language: String,
        /// Train on the GPU (Apple)
        #[arg(long)]
        gpu: bool,
    },
    /// Tune a voice on the clips it keeps, some of them held out to judge by. Only the voice's own file changes, and the one
    /// before it is kept in `retired/`
    Train {
        name: String,
        #[arg(long)]
        model: PathBuf,
        #[arg(long, default_value_t = Course::default().steps)]
        steps: usize,
        /// Clips held out, the last ones; a quarter of them when not given
        #[arg(long)]
        hold: Option<usize>,
        /// Go on from this many clips, instead of trying several ways and keeping the closest
        #[arg(long)]
        goes_on_from: Option<usize>,
        #[arg(long, default_value_t = Course::default().rate)]
        rate: f32,
        /// What the fifteen fine codes weigh together against the first
        #[arg(long, default_value_t = Course::default().fine)]
        fine: f32,
        #[arg(long, default_value = "english")]
        language: String,
        /// Train on the GPU (Apple)
        #[arg(long)]
        gpu: bool,
    },
    /// Give a voice its own tone and pace, from recordings of it and the same words as the voice says them with neither, two
    /// or more of each
    Match {
        name: String,
        #[arg(long)]
        recorded: Vec<PathBuf>,
        #[arg(long)]
        said: Vec<PathBuf>,
    },
    /// A clip in a voice that is nobody's, from a description of it (Qwen3-TTS-12Hz-1.7B-VoiceDesign). Make the voice
    /// from the clip you like best
    Design {
        #[arg(long)]
        model: PathBuf,
        /// Who is speaking: age, pitch, pace, accent, manner
        #[arg(long)]
        who: String,
        #[arg(long, default_value = AUDITION)]
        text: String,
        #[arg(long, default_value_t = 1)]
        seed: u64,
        #[arg(long)]
        out: PathBuf,
        /// Keep this take as a voice of this name. It is kept from the very codes it was designed in, which is truer than
        /// making a voice from the clip: a clip would go through the codec a second time
        #[arg(long, requires_all = ["base", "license"])]
        keep: Option<String>,
        /// The talker that will speak in it (Qwen3-TTS-12Hz-1.7B-Base)
        #[arg(long)]
        base: Option<PathBuf>,
        #[arg(long)]
        license: Option<String>,
    },
    /// One voice out of several: who speaks is their weighted mean
    Blend {
        name: String,
        #[arg(long, value_delimiter = ',', required = true)]
        of: Vec<String>,
        #[arg(long, value_delimiter = ',')]
        weights: Vec<f32>,
        #[arg(long)]
        made: String,
        #[arg(long)]
        license: String,
    },
    /// Hear a voice say a neutral line
    Audition {
        name: String,
        #[arg(long)]
        model: PathBuf,
        #[arg(long, default_value = AUDITION)]
        text: String,
        #[arg(long, default_value_t = 1)]
        seed: u64,
        #[arg(long)]
        out: PathBuf,
    },
    /// Take a voice off the shelf; it is kept in `retired/`
    Retire {
        name: String,
    },
}

const AUDITION: &str = "The path runs along the river for a mile or so, then climbs to the old stone bridge. Shall we go?";

/// A voice made from clips of it. Use your own voice, or one whose owner has said yes
#[derive(Args)]
struct Make {
    name: String,
    #[arg(long)]
    model: PathBuf,
    #[arg(long = "clip", required = true)]
    clips: Vec<PathBuf>,
    /// What each clip says, one for each clip; with none the voice is who speaks alone
    #[arg(long)]
    words: Vec<String>,
    /// How many of the clips, from the first, it goes on from when it speaks
    #[arg(long, default_value_t = 1)]
    goes_on_from: usize,
    /// How it was made, in a sentence
    #[arg(long)]
    made: String,
    #[arg(long)]
    license: String,
    /// Whose voice is in the clips; asked for when it is not given
    #[arg(long, value_enum)]
    whose: Option<Owner>,
    /// Their name
    #[arg(long)]
    person: Option<String>,
    /// For someone else's voice: what they agreed to, and when, in your words
    #[arg(long)]
    agreed: Option<String>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
enum Owner {
    /// Your own
    Mine,
    /// Someone else's, who has said yes
    Theirs,
    /// No person's: a voice that was itself made
    Nobodys,
}

#[derive(Subcommand)]
enum Verb {
    Speak(Speak),
    #[command(subcommand)]
    Voices(Voices),
    Serve(Serve),
    Crowd(Crowd),
    Codec(Codec),
    Pack(Pack),
    Proof(Proof),
    Measure(Measured),
    Hear(Hear),
}

/// Speak for whoever asks, until told to stop
#[derive(Args)]
struct Serve {
    #[arg(long)]
    model: PathBuf,
    /// This machine alone, unless another address is named
    #[arg(long, default_value = "127.0.0.1")]
    host: String,
    #[arg(long, default_value_t = 8_790)]
    port: u16,
    /// How many speak at once: what `crowd` shows this machine carries well
    #[arg(long, default_value_t = 1)]
    seats: usize,
    /// How many more may wait for a seat instead of being refused
    #[arg(long, default_value_t = 0)]
    line: usize,
    /// For strangers: only the voices that come with this crate can be named, and nothing can be blended or kept
    #[arg(long)]
    only_ours: bool,
    #[command(flatten)]
    read: Read,
}

/// How many can speak at once here: the same text asked for by a growing crowd, each timed
#[derive(Args)]
struct Crowd {
    #[arg(long)]
    model: PathBuf,
    #[arg(long)]
    voice: String,
    #[arg(long, value_delimiter = ',', default_value = "1,2,3,4,6,8")]
    of: Vec<usize>,
    #[arg(long, default_value = AUDITION)]
    text: String,
}

/// How the codes are drawn; upstream's own settings when not given
#[derive(Args, Clone, Copy)]
struct Drawn {
    /// Of a frame's first code, which carries the words
    #[arg(long)]
    temperature: Option<f32>,
    /// Of its other fifteen, which carry the sound
    #[arg(long)]
    rest_temperature: Option<f32>,
    /// How many of the likeliest the other fifteen are drawn from; 0 is all of them
    #[arg(long)]
    rest_top_k: Option<usize>,
}

impl Drawn {
    fn manner(self, seed: u64) -> Manner {
        let mut m = Manner { seed, ..Manner::default() };
        m.first.temperature = self.temperature.unwrap_or(m.first.temperature);
        m.rest.temperature = self.rest_temperature.unwrap_or(m.rest.temperature);
        m.rest.top_k = self.rest_top_k.unwrap_or(m.rest.top_k);
        m
    }
}

/// How writing is read aloud
#[derive(Args, Clone)]
struct Read {
    /// Reading rules to leave off: names, money, fractions, numbers, dates, roman, short, loudness
    #[arg(long, value_delimiter = ',')]
    without: Vec<String>,
    /// Names and how to spell them so they are said right: a json object, {"Written": "said"}
    #[arg(long)]
    say_right: Option<PathBuf>,
}

impl Read {
    fn reading(&self) -> Result<Reading> {
        let r = Reading::default().without(&self.without)?;
        self.say_right.as_ref().map_or(Ok(r.clone()), |f| r.say_right(f))
    }
}

/// Say a text in the voice of a clip
#[derive(Args)]
struct Speak {
    /// The model as upstream lays it out
    #[arg(long)]
    model: PathBuf,
    /// Another file for the talker, or for the codec (our own packs)
    #[arg(long)]
    talker: Option<PathBuf>,
    #[arg(long)]
    codec: Option<PathBuf>,
    /// A voice on the shelf
    #[arg(long, required_unless_present = "from")]
    voice: Option<String>,
    /// Or a clip of one
    #[arg(long, conflicts_with = "voice")]
    from: Option<PathBuf>,
    /// What the clip says; with it the talker goes on from the clip itself, without it from who speaks alone
    #[arg(long, requires = "from")]
    words: Option<String>,
    #[arg(long)]
    text: String,
    #[arg(long, default_value = "english")]
    language: String,
    /// Slower under 1, quicker over it, at the same pitch: 0.9 is an easy reader
    #[arg(long, default_value_t = 1.0)]
    speed: f64,
    #[arg(long, default_value_t = 0)]
    seed: u64,
    /// Lay the whole text before the sound instead of a word beside each frame
    #[arg(long)]
    before: bool,
    #[command(flatten)]
    drawn: Drawn,
    #[command(flatten)]
    read: Read,
    #[arg(long)]
    out: PathBuf,
}

/// A clip into its codes and back
#[derive(Args)]
struct Codec {
    #[arg(long)]
    model: PathBuf,
    /// One clip, or several to read the codec's own tilt from
    #[arg(long, required = true, num_args = 1..)]
    from: Vec<PathBuf>,
    /// Where the last one's way back is written
    #[arg(long)]
    out: PathBuf,
}

/// The codec, both halves, as one GGUF, read back and held to upstream's
#[derive(Args)]
struct Pack {
    /// Upstream's `speech_tokenizer/model.safetensors`
    #[arg(long)]
    codec: PathBuf,
    /// A clip to take through both
    #[arg(long)]
    clip: PathBuf,
    /// Layer weights in F16
    #[arg(long)]
    half: bool,
    #[arg(long)]
    out: PathBuf,
}

/// A set of sentences said in the voice of a clip, once for each seed, each timed
#[derive(Args)]
struct Proof {
    #[arg(long)]
    model: PathBuf,
    /// A voice on the shelf
    #[arg(long, required_unless_present = "from")]
    voice: Option<String>,
    /// Or a clip of one
    #[arg(long, conflicts_with = "voice")]
    from: Option<PathBuf>,
    #[command(flatten)]
    drawn: Drawn,
    #[command(flatten)]
    read: Read,
    #[arg(long)]
    words: Option<String>,
    /// A json list of {"id", "text"}
    #[arg(long)]
    set: PathBuf,
    #[arg(long, value_delimiter = ',', default_value = "1")]
    seeds: Vec<u64>,
    /// Where <id>_<seed>.wav goes
    #[arg(long)]
    out: PathBuf,
}

/// What can be said of each clip without ears
#[derive(Args)]
struct Measured {
    #[arg(long)]
    model: PathBuf,

    /// The clip of the voice they should sound like
    #[arg(long)]
    against: PathBuf,
    #[arg(required = true)]
    clips: Vec<PathBuf>,
}

/// What each clip says, heard without being told
#[derive(Args)]
struct Hear {
    /// Qwen3-ASR-1.7B as upstream lays it out
    #[arg(long)]
    ear: PathBuf,
    #[arg(long, default_value = "English")]
    language: String,
    #[arg(required = true)]
    clips: Vec<PathBuf>,
}

fn main() -> ExitCode {
    let cli = Cli::parse();
    pool::init(cli.threads);
    let shelf = cli.shelf;
    let done = match cli.verb {
        Verb::Speak(a) => speak(a, shelf),
        Verb::Voices(a) => voices(a, shelf),
        Verb::Serve(a) => serve(a, shelf),
        Verb::Crowd(a) => crowd(a, shelf),
        Verb::Codec(a) => codec(a),
        Verb::Pack(a) => packed(a),
        Verb::Proof(a) => proof(a, shelf),
        Verb::Measure(a) => measured(a),
        Verb::Hear(a) => hear(a),
    };
    match done {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("biweave_voice: {e:#}");
            ExitCode::FAILURE
        }
    }
}

/// The shelf named, or this user's own.
fn open_shelf(at: Option<PathBuf>) -> Result<Shelf> {
    let named = || std::env::var_os("BIWEAVE_VOICES").map(PathBuf::from);
    let home = || std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".biweave/voices"));
    Shelf::open(&at.or_else(named).or_else(home).context("voice: no shelf named, and no home to keep one in")?)
}

/// Whose voice it is, from what was given and, at a terminal, from what is asked. There is no answer by default.
fn whose(owner: Option<Owner>, person: Option<String>, agreed: Option<String>) -> Result<Whose> {
    let can_ask = std::io::stdin().is_terminal() && std::io::stderr().is_terminal();
    let ask = |what: &str, flag: &str| -> Result<String> {
        ensure!(can_ask, "voice: {what} Say so with {flag}.");
        eprint!("{what} ");
        let mut line = String::new();
        std::io::stdin().read_line(&mut line)?;
        Ok(line.trim().to_string())
    };
    let owner = match owner {
        Some(o) => o,
        None => match ask(
            "Whose voice is in these clips: mine, theirs (someone who has said yes), or nobodys (a voice that was itself made)?",
            "--whose mine, theirs or nobodys",
        )?
        .to_lowercase()
        .as_str()
        {
            "mine" => Owner::Mine,
            "theirs" => Owner::Theirs,
            "nobodys" | "nobody's" => Owner::Nobodys,
            other => bail!("voice: {other:?} is not an answer; nothing was made"),
        },
    };
    if owner == Owner::Nobodys {
        ensure!(person.is_none() && agreed.is_none(), "voice: a voice that is nobody's has no person to name");
        return Ok(Whose::NoOnes);
    }
    let name = person.map_or_else(|| ask("What is the name of the person whose voice it is?", "--person"), Ok)?;
    let agreed = match (owner, agreed) {
        (_, Some(a)) => a,
        (Owner::Mine, None) => format!("their own voice, made by themselves, {}", shelf::now_utc()),
        _ => {
            let yes = ask(&format!("Has {name} said yes to this voice being made and used? (yes or no)"), "--agreed")?;
            ensure!(yes.eq_ignore_ascii_case("yes"), "voice: without their yes nothing is made");
            let what = ask("What did they agree to, and when?", "--agreed")?;
            ensure!(!what.trim().is_empty(), "voice: a person's voice needs what they agreed to");
            format!("{} (told {})", what.trim(), shelf::now_utc())
        }
    };
    ensure!(!name.trim().is_empty() && !agreed.trim().is_empty(), "voice: a person's voice needs their name and their yes");
    Ok(Whose::Person { name, agreed })
}

fn voices(a: Voices, at: Option<PathBuf>) -> Result<()> {
    let shelf = open_shelf(at)?;
    let told = |k: &Kept| {
        let mut v = serde_json::to_value(&k.card)?;
        v["sha256"] = serde_json::json!(k.sha256);
        anyhow::Ok(v)
    };
    match a {
        Voices::List => {
            for n in shelf.all_names()? {
                match shelf.get(&n) {
                    Ok(k) => println!("{}", told(&k)?),
                    Err(e) => println!("{}", serde_json::json!({ "name": n, "refused": format!("{e:#}") })),
                }
            }
        }
        Voices::Show { name } => println!("{:#}", told(&shelf.get(&name)?)?),
        Voices::Make(m) => {
            ensure!(m.words.is_empty() || m.words.len() == m.clips.len(), "voice: {} clips and the words of {}", m.clips.len(), m.words.len());
            let clips = m
                .clips
                .iter()
                .enumerate()
                .map(|(i, p)| Ok((Clip::read(p)?, m.words.get(i).cloned())))
                .collect::<Result<Vec<_>>>()?;
            let whose = whose(m.whose, m.person, m.agreed)?;
            let mut card = Card::new(&m.name, &m.made, whose, &m.license);
            card.goes_on_from = m.goes_on_from;
            (card.clips_heard, card.seconds_heard) = (clips.len(), clips.iter().map(|(c, _)| c.seconds()).sum());
            let (speaker, said) = Engine::open(&m.model)?.learn(&clips)?;
            shelf.keep(&card, &speaker, &said)?;
            println!("{}", told(&shelf.get(&m.name)?)?);
        }
        Voices::Study { model, clips, of, hold, steps, rate, language, gpu } => {
            if gpu {
                kern::gpu::start()?;
            }
            let list: Vec<serde_json::Value> = serde_json::from_slice(&std::fs::read(&clips)?)?;
            ensure!(list.len() > hold && hold > 0, "voice: {} clips, {hold} of them held out", list.len());
            let engine = Engine::open(&model)?;
            let learned = list
                .iter()
                .map(|c| {
                    let (clip, words) = (c["clip"].as_str().context("a clip's file")?, c["words"].as_str().context("its words")?);
                    engine.learn(&[(Clip::read(clip.as_ref())?, Some(words.to_string()))])
                })
                .collect::<Result<Vec<_>>>()?;
            let said: Vec<Said> = learned.iter().map(|(_, s)| s[0].clone()).collect();
            let (learn, held) = said.split_at(said.len() - hold);
            let t = &engine.talker;
            for k in of.into_iter().filter(|k| (1..=learn.len()).contains(k)) {
                let mut mean = vec![0.0; learned[0].0.len()];
                learned[..k].iter().for_each(|(s, _)| mean.iter_mut().zip(s).for_each(|(m, v)| *m += v / k as f32));
                let alone = surprise_of(t, held, None, &mean, &language)?;
                let all = (learn[..k].iter().map(|s| s.0.as_str()).collect::<Vec<_>>().join(" "), learn[..k].iter().flat_map(|s| s.1.iter().copied()).collect());
                let after = surprise_of(t, held, Some(&all), &mean, &language)?;
                let tuned = if steps > 0 { Some(teach(t, &mean, &learn[..k], held, None, &language, Course { steps, rate, ..Course::default() }, |i, s| eprintln!("  {k} clips, step {i}: {:.3}", s.whole()))?) } else { None };
                let tuned_after = tuned.as_ref().map(|d| surprise_of(t, held, Some(&all), &d.speaker, &language)).transpose()?;
                let whole = |s: Surprise| (s.whole() * 1_000.0).round() / 1_000.0;
                println!(
                    "{}",
                    serde_json::json!({
                        "clips": k, "mean": whole(alone), "mean_going_on_from_them": whole(after), "tuned": tuned.as_ref().map(|d| whole(d.after)),
                        "tuned_going_on_from_them": tuned_after.map(whole), "best_step": tuned.map(|d| d.step),
                    })
                );
            }
        }
        Voices::Train { name, model, steps, hold, goes_on_from, rate, fine, language, gpu } => {
            if gpu {
                kern::gpu::start()?;
            }
            let k = shelf.get(&name)?;
            let hold = hold.unwrap_or_else(|| k.clips.len().div_ceil(4));
            ensure!(hold > 0 && k.clips.len() > hold, "voice: {name} keeps {} clips; training needs some to learn from and some to judge by", k.clips.len());
            let (learn, held) = k.clips.split_at(k.clips.len() - hold);
            let engine = Engine::open(&model)?;
            let as_voice = |speaker: &[f32], n: usize| Voice { speaker: speaker.to_vec(), said: joined(&learn[..n]), ..Voice::default() };
            let listen = |speaker: &[f32], n: usize, to: &[Said]| SideBySide::of(&engine, &as_voice(speaker, n), to, &language, 2);
            let (mut speaker, mut tone) = (k.voice.speaker.clone(), k.card.tone_db.clone());
            let mut n = k.card.goes_on_from.min(learn.len());
            let mut heard = listen(&speaker, n, held)?;
            let before = heard.apart(&tone);
            let mut best = before;
            // First, how many clips to go on from: each way is spoken and listened to.
            for way in goes_on_from.map_or(vec![0, 1, 2, 4, 6], |n| vec![n]).into_iter().filter(|w| *w < learn.len()) {
                if way != n {
                    let other = listen(&speaker, way, held)?;
                    let far = other.apart(&[]);
                    println!("{}", serde_json::json!({ "goes_on_from": way, "apart_db": far }));
                    if far < best || goes_on_from.is_some() {
                        (best, n, tone, heard) = (far, way, Vec::new(), other);
                    }
                }
            }
            let (first, rest) = (joined(&learn[..n]), &learn[n..]);
            // Then the voice's own vector, taught as it will be used, and kept only if it sounds closer.
            let mut step = 0;
            if steps > 0 {
                let course = Course { steps, rate, fine, ..Course::default() };
                let t = teach(&engine.talker, &speaker, rest, held, first.as_ref(), &language, course, |step, s| {
                    println!("{}", serde_json::json!({ "step": step, "surprise": s.whole() }));
                })?;
                if t.step > 0 {
                    let other = listen(&t.speaker, n, held)?;
                    let far = other.apart(&tone);
                    println!("{}", serde_json::json!({ "untuned_apart_db": best, "tuned_apart_db": far }));
                    if far < best {
                        (best, speaker, step, heard) = (far, t.speaker, t.step, other);
                    }
                }
            }
            // Last its tone and its pace, read from the clips it does not go on from, and kept only if the held-out agree.
            let mut pace = None;
            if !rest.is_empty() {
                let others = listen(&speaker, n, rest)?;
                pace = others.pace().filter(|p| heard.off_pace(Some(*p)) < heard.off_pace(None));
                println!("{}", serde_json::json!({ "pace": others.pace(), "without_off": heard.off_pace(None), "with_off": heard.off_pace(others.pace()) }));
                let own = others.tone();
                let far = heard.apart(&own);
                println!("{}", serde_json::json!({ "tone_db": own, "without_apart_db": best, "with_apart_db": far }));
                if far < best {
                    (best, tone) = (far, own);
                }
            }
            let taught = TaughtBy { clips: learn.len(), held_out: hold, step, apart_before_db: before, apart_after_db: best };
            shelf.keep(&Card { taught: Some(taught), goes_on_from: n, tone_db: tone, pace, made_at: shelf::now_utc(), ..k.card }, &speaker, &k.clips)?;
            println!("{}", told(&shelf.get(&name)?)?);
        }
        Voices::Match { name, recorded, said } => {
            let k = shelf.get(&name)?;
            ensure!(recorded.len() == said.len() && said.len() > 1, "voice: {} recordings and {} sayings", recorded.len(), said.len());
            let read = |p: &[PathBuf]| p.iter().map(|p| Ok(Clip::read(p)?.at_rate(RATE).samples)).collect::<Result<Vec<_>>>();
            let whole = SideBySide { ours: read(&said)?, theirs: read(&recorded)? };
            // Each half is asked about a tone read from the other, so what is told is what a new sentence would find.
            let half = |odd: usize| {
                let of = |v: &[Vec<f32>]| v.iter().skip(odd).step_by(2).cloned().collect();
                SideBySide { ours: of(&whole.ours), theirs: of(&whole.theirs) }
            };
            let halves = [half(0), half(1)];
            let mean = |a: f64, b: f64| (a + b) / 2.0;
            let without = mean(halves[0].apart(&[]), halves[1].apart(&[]));
            let with = mean(halves[0].apart(&halves[1].tone()), halves[1].apart(&halves[0].tone()));
            let own = whole.tone();
            println!("{}", serde_json::json!({ "tone_db": own, "without_apart_db": without, "with_apart_db": with }));
            let off = |p: [Option<Pace>; 2]| mean(halves[0].off_pace(p[1]), halves[1].off_pace(p[0]));
            let (hurried, paced) = (off([None, None]), off([halves[0].pace(), halves[1].pace()]));
            println!("{}", serde_json::json!({ "pace": whole.pace(), "without_off": hurried, "with_off": paced }));
            let tone_db = if with < without { own } else { Vec::new() };
            let pace = whole.pace().filter(|_| paced < hurried);
            shelf.keep(&Card { tone_db, pace, made_at: shelf::now_utc(), ..k.card }, &k.voice.speaker, &k.clips)?;
        }
        Voices::Design { model, who, text, seed, out, keep, base, license } => {
            let voice = Voice { described: Some(who.clone()), ..Voice::default() };
            let said = Engine::open(&model)?.say(Ask { track: Track::Before, manner: Manner { seed, ..Manner::default() }, reading: Reading::plain(), ..Ask::new(&text, &voice) })?;
            said.clip.write(&out)?;
            println!("{}", serde_json::json!({ "out": out, "seconds": said.clip.seconds(), "who": who, "text": text, "seed": seed, "said_again": said.lost }));
            if let (Some(name), Some(base), Some(license)) = (keep, base, license) {
                let s = Store::open(&base.join("model.safetensors"))?;
                let speaker = SpeakerEncoder::load(&s, "speaker_encoder")?.embed(&said.clip.samples)?;
                let made = format!("designed from words, take {seed}; no person's voice. The words: {who}");
                let mut card = Card::new(&name, &made, Whose::NoOnes, &license);
                (card.clips_heard, card.seconds_heard) = (1, said.clip.seconds());
                shelf.keep(&card, &speaker, &[(text, said.frames)])?;
                println!("{}", told(&shelf.get(&name)?)?);
            }
        }
        Voices::Blend { name, of, weights, made, license } => {
            let parts = of.iter().map(|n| shelf.get(n)).collect::<Result<Vec<_>>>()?;
            let (speaker, whose) = shelf::blend(&parts, &weights)?;
            shelf.keep(&Card::new(&name, &made, whose, &license), &speaker, &[])?;
            println!("{}", told(&shelf.get(&name)?)?);
        }
        Voices::Audition { name, model, text, seed, out } => {
            let k = shelf.get(&name)?;
            let said = Engine::open(&model)?.say(Ask { manner: Manner { seed, ..Manner::default() }, ..Ask::new(&text, &k.voice) })?;
            said.clip.write(&out)?;
            println!("{}", serde_json::json!({ "voice": name, "out": out, "seconds": said.clip.seconds(), "text": text }));
        }
        Voices::Retire { name } => println!("{}", serde_json::json!({ "retired": name, "kept_at": shelf.retire(&name)? })),
    }
    Ok(())
}

fn serve(a: Serve, at: Option<PathBuf>) -> Result<()> {
    let cfg = ServeConfig { host: a.host, port: a.port, max_body_bytes: 1 << 20, max_queue: (a.line + a.seats).max(16), ..ServeConfig::default() };
    let speaking = Speaking::new(Arc::new(Engine::open(&a.model)?), if a.only_ours { None } else { Some(open_shelf(at)?) }, a.read.reading()?, a.seats, a.line);
    let front = Front::new(vec![Box::new(speaking)], cfg)?;
    let stop = Arc::new(AtomicBool::new(false));
    for sig in [signal_hook::consts::SIGINT, signal_hook::consts::SIGTERM] {
        signal_hook::flag::register(sig, stop.clone())?;
    }
    front.run(stop, |at| println!("{}", serde_json::json!({ "listening": at.to_string() })))
}

fn crowd(a: Crowd, at: Option<PathBuf>) -> Result<()> {
    let k = open_shelf(at)?.get(&a.voice)?;
    let engine = Arc::new(Engine::open(&a.model)?);
    for n in a.of {
        let choir = Choir::new(engine.clone(), n, n);
        let ask = |seed| {
            let manner = Manner { seed, ..Manner::default() };
            let part = Part { ask: Ask { manner, live: true, ..Ask::new(&a.text, &k.voice) }, kept: Some(k.sha256.clone()) };
            choir.ask(part).map_err(|_| anyhow!("voice: the line is full"))
        };
        // One alone first, so the voice's own clip is already heard when the crowd comes.
        ask(0)?.iter().for_each(drop);
        let (before, start) = (choir.share(), Instant::now());
        let all = (1..=n as u64).map(ask).collect::<Result<Vec<_>>>()?;
        let listeners: Vec<_> = all
            .into_iter()
            .map(|heard| {
                std::thread::spawn(move || {
                    // A listener who starts to play at the first sound: how long would they have waited in silence after?
                    let (mut first, mut long, mut late) = (0.0, 0.0, 0.0f64);
                    for h in heard {
                        if let Heard::Sound(x) = h {
                            let now = start.elapsed().as_secs_f64();
                            if first == 0.0 {
                                first = now;
                            }
                            late = late.max(now - first - long);
                            long += x.len() as f64 / RATE as f64;
                        }
                    }
                    (first, long, late)
                })
            })
            .collect();
        let heard: Vec<(f64, f64, f64)> = listeners.into_iter().map(|l| l.join().expect("a listener")).collect();
        let (took, after) = (start.elapsed().as_secs_f64(), choir.share());
        let sound: f64 = heard.iter().map(|h| h.1).sum();
        let most = |f: fn(&(f64, f64, f64)) -> f64| heard.iter().map(f).fold(0.0, f64::max);
        println!(
            "{}",
            serde_json::json!({
                "speaking_at_once": n, "threads": pool::pool().threads(), "seconds_of_sound": sound, "took_s": took,
                "sound_per_second": sound / took, "each_real_time_factor": took / (sound / n as f64),
                "first_sound_s": most(|h| h.0), "longest_wait_after_it_s": most(|h| h.2),
                "talking_s": (after.talking - before.talking).as_secs_f64(),
                "decoding_s": (after.decoding - before.decoding).as_secs_f64(),
            })
        );
    }
    Ok(())
}

fn speak(a: Speak, shelf: Option<PathBuf>) -> Result<()> {
    let t = Instant::now();
    let talker = a.talker.unwrap_or_else(|| a.model.join("model.safetensors"));
    let codec = a.codec.unwrap_or_else(|| a.model.join("speech_tokenizer/model.safetensors"));
    let e = Engine::from_files(&talker, &codec, &a.model)?;
    let opened = t.elapsed().as_secs_f64();
    let t = Instant::now();
    let mut voice = match (&a.voice, &a.from) {
        (Some(name), _) => open_shelf(shelf)?.get(name)?.voice,
        (None, Some(clip)) => e.voice(&Clip::read(clip)?, a.words.as_deref())?,
        (None, None) => bail!("voice: no voice named and no clip given"),
    };
    voice.pace = Pace::at(voice.pace, a.speed)?;
    let heard = t.elapsed().as_secs_f64();
    let manner = a.drawn.manner(a.seed);
    let track = if a.before { Track::Before } else { Track::Beside };
    let said = e.say(Ask { language: a.language.clone(), track, manner, reading: a.read.reading()?, ..Ask::new(&a.text, &voice) })?;
    said.clip.write(&a.out)?;
    let (long, took) = (said.clip.seconds(), said.whole.as_secs_f64());
    println!(
        "{}",
        serde_json::json!({
            "out": a.out, "seconds": long, "frames": said.frames.len(), "said_again": said.lost, "least_variety": said.least_variety, "took_s": took, "real_time_factor": took / long,
            "first_breath_s": said.first.as_secs_f64(), "decoder_s": said.decoding.as_secs_f64(), "open_s": opened,
            "voice_s": heard, "threads": pool::pool().threads(), "seed": a.seed,
        })
    );
    Ok(())
}

fn codec(a: Codec) -> Result<()> {
    let s = Store::open(&a.model.join("speech_tokenizer/model.safetensors"))?;
    let (enc, dec) = (Encoder::load(&s, "encoder")?, Decoder::load(&s, "decoder")?);
    let mut pairs = Vec::new();
    for from in &a.from {
        let clip = Clip::read(from)?.at_rate(RATE);
        let t = Instant::now();
        let frames = enc.encode(&clip.samples)?;
        let encoded = t.elapsed().as_secs_f64();
        let t = Instant::now();
        let samples = dec.decode(&frames)?;
        let decoded = t.elapsed().as_secs_f64();
        assert_eq!(samples.len(), frames.len() * HOP);
        println!(
            "{}",
            serde_json::json!({
                "from": from, "seconds": clip.seconds(), "frames": frames.len(), "encode_s": encoded, "decode_s": decoded,
                "first": &frames[..frames.len().min(3)], "least_variety": least_variety(&frames),
            })
        );
        pairs.push((clip.samples, samples));
    }
    println!("{}", serde_json::json!({ "tilt_db_each_500_hz": tilt(&pairs) }));
    let (_, samples) = pairs.pop().context("voice: no clip")?;
    Clip { rate: RATE, samples }.write(&a.out)
}

fn packed(a: Pack) -> Result<()> {
    let keep = if a.half { Keep::Half } else { Keep::Whole };
    println!("{}", pack::codec(&a.codec, &a.out, keep, &Clip::read(&a.clip)?)?);
    Ok(())
}

fn proof(a: Proof, at: Option<PathBuf>) -> Result<()> {
    let set: Vec<serde_json::Value> = serde_json::from_slice(&std::fs::read(&a.set)?)?;
    let e = Engine::open(&a.model)?;
    let voice = match (&a.voice, &a.from) {
        (Some(name), _) => open_shelf(at)?.get(name)?.voice,
        (None, Some(clip)) => e.voice(&Clip::read(clip)?, a.words.as_deref())?,
        (None, None) => bail!("voice: no voice named and no clip given"),
    };
    std::fs::create_dir_all(&a.out)?;
    for s in &set {
        let (id, text) = (s["id"].as_str().context("a sentence's id")?, s["text"].as_str().context("its text")?);
        for &seed in &a.seeds {
            let said = e.say(Ask { manner: a.drawn.manner(seed), reading: a.read.reading()?, ..Ask::new(text, &voice) })?;
            let out = a.out.join(format!("{id}_{seed}.wav"));
            said.clip.write(&out)?;
            let (long, took) = (said.clip.seconds(), said.whole.as_secs_f64());
            println!(
                "{}",
                serde_json::json!({
                    "clip": out, "id": id, "seed": seed, "text": text, "seconds": long, "real_time_factor": took / long,
                    "first_breath_s": said.first.as_secs_f64(), "said_again": said.lost, "least_variety": said.least_variety,
                })
            );
        }
    }
    Ok(())
}

fn measured(a: Measured) -> Result<()> {
    let s = Store::open(&a.model.join("model.safetensors"))?;
    let speaker = SpeakerEncoder::load(&s, "speaker_encoder")?;
    let who = speaker.embed(&Clip::read(&a.against)?.at_rate(RATE).samples)?;
    let m = Measure::new(&speaker);
    for path in a.clips {
        let mut v = m.of(&Clip::read(&path)?, &who).with_context(|| format!("{}", path.display()))?;
        v["clip"] = serde_json::json!(path);
        println!("{v}");
    }
    Ok(())
}

fn hear(a: Hear) -> Result<()> {
    let ear = Ear::open(&a.ear)?;
    for path in a.clips {
        let clip = Clip::read(&path)?;
        let t = Instant::now();
        let words = ear.hear(&clip, &a.language)?;
        println!(
            "{}",
            serde_json::json!({ "clip": path, "seconds": clip.seconds(), "heard": words, "took_s": t.elapsed().as_secs_f64() })
        );
    }
    Ok(())
}
