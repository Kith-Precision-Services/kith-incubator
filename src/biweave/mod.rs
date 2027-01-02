// SPDX-License-Identifier: Apache-2.0
//! Biweave v0.2.0 connector (projector) training, serialization, and verification in pure Rust.
//!
//! Trains modality connectors (`vision_proj` for `Qwen4-35B-A3B` ViT `4608 -> H`, and
//! `audio_proj` for `Qwen3-ASR-1.7B` AuT `1024 -> H`) with exact-erf GELU, per-token RMSNorm
//! (weightless or learned-gamma), decoupled AdamW, and byte-compatible safetensors export for
//! Annul (`biweave_vision_adapter.hpp` and `biweave_audio_adapter.hpp`).
//!
//! Code license: Apache-2.0. Exported model connector weights default to OpenMDW-1.1.

pub mod config;
pub mod e2e;
pub mod pairs;
pub mod projector;

pub use config::{BiweaveModality, LossKind, NormMode, TargetSpec, TrainConfig};
pub use e2e::{
    inspect_projector, train_connector, FeaturePairDataset, ProjectorInspection, TrainReceipt,
};
pub use projector::{AdamWState, BiweaveProjector, ForwardCache, ProjectorGrads};
