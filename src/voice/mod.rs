// SPDX-License-Identifier: Apache-2.0
//! Biweave's voice: text in, speech out, in Rust alone.
//!
//! The speaking half of Biweave Full is Qwen3-TTS-12Hz-1.7B-Base (Apache-2.0), read from its own weights. This is our
//! own engine for it, written from Qwen's published Apache-2.0 code (QwenLM/Qwen3-TTS, and QwenLM/Qwen3-ASR for the
//! ear) and, for the codec's encoder, the Apache-2.0 Mimi in Hugging Face's transformers; nothing under another licence
//! was read for it:
//!
//! ```text
//!   a clip ... speaker  who is speaking, one vector
//!          ... codec    the clip's own codes (the encoder)
//!          ... shelf    the two kept as one small file, with its record
//!   text ..... text     the words' tokens
//!          ... talk     the talker and its code predictor: sixteen codes a frame, 12.5 frames a second
//!          ... codec    the codes into 24 kHz sound (the decoder), a stream
//!   train .... a voice's own vector tuned on its clips, the model untouched
//!   tell ..... breath   a text a breath at a time, each with clean edges, and said again if it loses its way
//!   serve ... choir    many callers at once, each with sound of their own
//!   ear ...... speech back into words, Biweave's own hearing, to check what was said
//!   under it:  lm (one transformer for all six stacks) · conv · mel · kern (one matrix product) · pool · store · wav
//! ```
//!
//! It stands apart from the trainers beside it: its weights, its voices and its threads are its own.

pub mod breath;
pub mod choir;
pub mod codec;
pub mod conv;
pub mod ear;
pub mod engine;
pub mod kern;
pub mod lm;
pub mod measure;
pub mod mel;
pub mod pace;
pub mod pack;
pub mod pool;
pub mod read;
pub mod serve;
pub mod shelf;
pub mod speaker;
pub mod store;
pub mod talk;
pub mod tell;
pub mod text;
pub mod train;
pub mod wav;
