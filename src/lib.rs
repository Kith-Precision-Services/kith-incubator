// SPDX-License-Identifier: Apache-2.0
#![recursion_limit = "512"]
//! Incubator: standalone Rust Vulkan (ash) + Apple Metal + CPU autograd, LoRA, and training engine.
//!
//! Throughout these docs and messages, "it" is the model being trained: its body, heads, tokens and experts.
//! Vellum is Kith Precision Services' own fine-tune of Inkling-2-Mini (`thinkingmachines/Inkling-2-Mini`); its
//! files and ids are `vellum-v1*`. Hearth is our fine-tune of gpt-oss-120b, Inkwell our fine-tuned and trimmed
//! Inkling-2-Small.

pub mod biweave;
pub mod contract;
pub mod core;
pub mod cpu;
pub mod glimmer;
pub mod gpt_oss;
pub mod keep;
pub mod lift;
pub mod loop_ctrl;
pub mod inkling2;
pub mod lora;
pub mod loss;
#[cfg(target_os = "macos")]
pub mod metal;
pub mod nano;
pub mod nemochonk;
pub mod nemochonk_mtp;
pub mod round;
pub mod rows;
pub mod slide;
pub mod small;
pub mod vk;
pub mod voice;

pub use cpu::{logit_split_kd, matryoshka_embed_kd};

/// Git commit embedded at build time (or "unknown" outside a git checkout).
pub const GIT_SHA: &str = env!("INCUBATOR_GIT_SHA");

/// Version string printed by `incubator --version`.
pub const VERSION_LINE: &str = concat!(env!("CARGO_PKG_VERSION"), " (git ", env!("INCUBATOR_GIT_SHA"), ")");
