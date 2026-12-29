// SPDX-License-Identifier: Apache-2.0
//! Clean-room pure-Rust/Vulkan on-policy alignment trainer for Mistral 5 NemoChonk-Nano's
//! native 1-layer MTP block (`blk.40`, `nextn.*`) against served `FITQ2` logits.
//!
//! Composes directly with existing Incubator primitives:
//! - `glimmer::fitq2`: packed `FTQ2` / `FM2E` routed expert decode, Sylvester-Hadamard `H_128`,
//!   exact forward/backward matmul, and `Q8_0` row dequantization.
//! - `glimmer::litetree`: `SoloSpecLiteTreeHead` 2-gram candidate rescorer.
//! - `glimmer::vk_mm`: optional Vulkan GPU offload for `[B, D] @ [D, V]` LM head forward/backward.
//! - `nemochonk::D2tMap`: optional compact hot-vocabulary `d2t` LM head slicing & target remapping.
//! - `loss::solospec`: `L_EL_CE` / `L_TV_CE` config types and acceptance-prefix semantics.
//! - `round::adamw`: cosine LR schedule (`lr_at`).
//!
//! Exports zero-overhead `blk40_mtp_override.safetensors` (merged dense `blk.40` weights + 1D norms
//! + optional router weights) and LoRA sidecars (`blk40_mtp_lora.safetensors`).

pub mod cache;
pub mod cli;
pub mod gguf;
pub mod litetree;
pub mod model;

#[cfg(test)]
mod tests;

pub use cache::{load_mtp_teacher_cache, MtpTeacherCache, MtpTeacherRow};
pub use cli::{
    run_litetree_cli, run_sit_cli, run_smoke_cli, NemochonkMtpLitetreeCli, NemochonkMtpSitCli,
    NemochonkMtpSmokeCli,
};
pub use gguf::{
    load_mtp_weights_from_gguf, load_override_safetensors, parse_fm2e_entries,
    save_override_safetensors, Fm2eEntry, NemoChonkMtpConfig, NemoChonkMtpWeights,
    OVERRIDE_TENSOR_NAMES,
};
pub use model::{
    apply_min_p_filter, backward_mtp_unrolled, compute_mtp_step_loss, forward_mtp_unrolled,
    forward_mtp_unrolled_with_noise, MtpAdamW, MtpDenseGrads, MtpDenseParams, MtpEvalMetrics,
    MtpLora, MtpLoraGrads, MtpSite, MtpStepResult, MtpTrainOpts, MtpUnrolledCache, MtpUnrolledOut,
};
