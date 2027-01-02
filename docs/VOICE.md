# Biweave's voice

Text in, speech out, in Rust alone: `biweave_voice` makes a voice from a few clips, keeps it as one small file, and speaks
in it, from the command line or as a service. It runs Qwen3-TTS-12Hz-1.7B (Apache-2.0) from its own published weights, on
the CPU.

> **Use your own voice, or one whose owner has said yes.** A voice is a person's own. Making one asks whose it is and
> whether they agreed, and keeps the answer in the voice's record. Nothing from a recording you found, and nobody who
> has not been asked.

## Get ready

```bash
cargo install --locked --path . --bin biweave_voice                           # the command used below
hf download Qwen/Qwen3-TTS-12Hz-1.7B-Base --local-dir qwen3-tts      # 4.5 GB, Apache-2.0
```

`--model` below is that folder. Hear it:

```bash
biweave_voice speak --model qwen3-tts --voice grace --out grace.wav \
  --text "My grandmother used to say you can't rush bread, and you can't rush people. I think about that most mornings."
```

Six voices come with it, ready to use: **anna**, **grace**, **henry**, **leo**, **lucy** and **sam**. Each was designed from a
written description and is nobody's. Your own voices are kept in `.biweave/voices` in your home folder, or wherever `--shelf` or
`BIWEAVE_VOICES` says.

## Make a voice

Record a few clips of about ten seconds: one speaker, a quiet room, an ordinary speaking voice, as WAV. Write down exactly
what each one says.

```bash
biweave_voice voices make mine_1 --model qwen3-tts \
  --clip a.wav --words "What the first clip says, word for word." \
  --clip b.wav --words "What the second one says." \
  --made "two clips, my desk, a quiet evening" --license "mine; not for others" \
  --whose mine --person "Your Name"
```

Words and clips must match: what you wrote is what the voice learns your sounds from. The voice speaks on from its first
clip, so put the one you like best first (`--goes-on-from 2` for two). Leave out `--whose` and it asks. For someone else's voice it asks whether they said yes, and to what.

```text
  voices list ............ every voice, its record a line each
  voices show NAME ....... one record: how it was made, whose it is, its license, its sha256
  voices audition NAME ... hear it say a neutral line
  voices blend NEW --of a,b --weights 2,1 ...  a new voice between made voices (never of a person's)
  voices match NAME ...... its tone and pace set, from --recorded a.wav --said a_said.wav, two pairs or more
  voices retire NAME ..... off the shelf, kept in retired/
```

### Make it closer: train it

Ten-second clips are the recipe: take a few, train, listen, and add more until it is close enough. Six or more give
training something to work with.

```bash
biweave_voice voices train mine_1 --model qwen3-tts          # add --gpu on a Mac
```

A quarter of the clips are held out. Training speaks their words in your voice and listens: how far is this from the real
clips, band by band? It tries going on from none, one, two, four and six of your clips, then tunes the voice's own 2,048
numbers. Then it sets the voice's tone, nine small turns from deep to bright that give back what the model leaves out of this
voice or puts in, and its pace, so a voice that is slow by nature is not hurried. Each is kept only if the held-out clips say
it is closer. The model itself is never touched: the voice stays one
small file, and no voice disturbs another. The record keeps how far it was, in dB, before and after.

Tone and pace are most of what there is to gain and cost almost nothing, so `--steps 0` skips the tuning. If you already have
the voice saying the same words as some recordings, `voices match` sets them from those alone.

### Or design one that is nobody's

```bash
hf download Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign --local-dir qwen3-tts-design     # Apache-2.0
biweave_voice voices design --model qwen3-tts-design --seed 1 --out take_1.wav \
  --who "A woman of about forty-five with a low, warm voice, slow and close, like a storyteller by a fire."
```

Try a few seeds. When you like one, run it again with `--keep NAME --base qwen3-tts --license ...`: the same seed gives the
same take, and the voice is kept from the very codes it was designed in, which is brighter than making one from the clip.

Nothing on the shelf is ever written over. To carry voices to another machine, copy the folder; both machines' `/health`
then show the same `shelf_sha256`.

## Speak

```bash
biweave_voice speak --model qwen3-tts --voice mine_1 --text "Good morning. The kettle is on." --out said.wav
```

The same text, voice and `--seed` give the same bytes every time. `--speed 0.9` is an easy reader, slower at the same pitch,
rests and all; a blank line in the text is a longer rest.

It speaks a breath at a time, a sentence or two each, so a long passage ends as bright as it began. If a breath loses its
way (it runs on past its words, stops short, or goes round and round) it is said again with another seed; the reply says
when that happened. A caller who streams hears sound as it is made, so there a lost breath is cut instead.

Writing is read the way a person would say it: "$1.2M", "3/4 tsp", "04/05/2030", "Chapter IV", "Mon-Fri". Loudness is kept
even. Each rule can be left off: `--without money,dates,fractions,numbers,roman,short,names,loudness`. If a name comes out
wrong, spell it as it sounds in a small json file and pass `--say-right names.json`:

```json
{ "Siobhan": "shiv-awn" }
```

## Serve

```bash
biweave_voice crowd --model qwen3-tts --voice mine_1      # how many voices this machine carries at once
biweave_voice serve --model qwen3-tts --seats 2           # http://127.0.0.1:8790, this machine only
```

A seat is carried well while `each_real_time_factor` stays under 1. Give `--seats` that number, not a hopeful one.

```text
  POST /v1/audio/speech ......... {"input", "voice", "response_format": "wav"|"pcm", "stream", "language", "seed", "speed"}
  GET  /v1/audio/voices ......... the shelf's names
  POST /v1/audio/voices/combine . "a+b" or "a(2)+b(1)" into a voice file
  POST /save-voice .............. {"name", "voices"}: that blend, kept
  GET  /health · /slots · /props  well or lost, which seats are taken, how many there are
```

When every seat is taken it answers 503 at once. No text and no sound is written anywhere. For strangers, add `--only-ours`:
then only the six voices above can be named, and nothing can be blended or saved.

## How good is it?

`config/voice_proof.json` holds a dozen sentences and a passage of over a minute. `proof` speaks them, `hear` writes down
what was said with Qwen3-ASR-1.7B (it is never shown the text), and `measure` reports level, treble, clicks, silence, pitch
and drift. None of that says a voice is beautiful. Listen.
