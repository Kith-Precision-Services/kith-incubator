// SPDX-License-Identifier: Apache-2.0
//! Muse Glimmer 1.5 (`muse_glimmer`) model family for `kith-incubator`.
//!
//! Architecture-clean, zero hardcoded host paths:
//! - Loads multi-shard BF16 safetensors (`model.safetensors.index.json` + lazy `memmap2`).
//! - Exact dense 52-layer hybrid attention math: `3:1` sliding-window (`2048`) / full NoPE
//!   (`rope_theta == 0.0`), scaleless embedding RMSNorm, scaleless QK RMSNorm scaled by
//!   `qk_scale_factor`, sigmoid attention output gate before `o_proj`, shifted `+1.0` block
//!   norms (`post_norm_eps = 1e-8`), unshifted final norm, `output_multiplier`, and
//!   `final_logit_softcapping`.
//! - Deterministic chat-template translation for known SFT datasets (no teacher scoring required).
//! - Clean LoRA forward, exact analytical backward, AdamW SFT sit, and safetensors adapter export.

pub mod body;
pub mod cache;
pub mod cli;
pub mod config;
pub mod litetree;
pub mod load;
#[cfg(target_os = "macos")]
pub mod metal_mm;
pub mod orth;
pub mod sit;
pub mod solospec;
pub mod tail_fusion;
pub mod template;
pub mod vk_mm;

pub use body::{
    GlimmerBackend, GlimmerBody, GlimmerLayer, GlimmerLora, GlimmerLoraGrads, GlimmerLoraTargets,
    LayerLora, LayerLoraGrads,
};
pub use cache::{build_hidden_cache, load_hidden_cache, CachedHiddenRow, GlimmerTail};
pub use cli::{
    run_cache_cli, run_litetree_train_cli, run_sft_cli, run_solospec_cache_cli,
    run_solospec_compress_cli, run_solospec_probe_cli, run_solospec_sit_cli, run_translate_cli,
    GlimmerCacheCli, GlimmerSftCli, GlimmerTranslateCli,
};
pub use config::{GlimmerConfig, LayerKind};
pub use litetree::{
    collect_litetree_samples_from_cache, eval_litetree_metrics, load_samples_jsonl,
    train_litetree_samples, F32EmbedTable, GlimmerLitetreeTrainCli, LiteTreeAdamW,
    LiteTreeGrads, LiteTreeMetrics, LiteTreeReport, LiteTreeSample, LiteTreeTrainOpts,
    SoloSpecLiteTreeHead, TokenEmbedReader, LITETREE_MAX_BLOCK_SIZE,
};
pub use load::ShardedSafetensors;
#[cfg(target_os = "macos")]
pub use metal_mm::GlimmerMetal;
pub use orth::{load_lora_safetensors, OrthSubspace};
pub use sit::{run_glimmer_sft_step, run_glimmer_tail_sft_step, GlimmerAdamW, GlimmerSitConfig, GlimmerSitRow};
pub use solospec::{
    backward_solospec_draft, backward_solospec_draft_batch, build_glimmer_draft_canvas,
    build_solospec_teacher_cache, build_solospec_teacher_cache_with_taps,
    compress_glimmer_lora_svd, export_glimmer_solospec_gguf,
    export_glimmer_solospec_gguf_with_fusion, export_glimmer_solospec_peft,
    export_glimmer_solospec_peft_with_fusion, forward_solospec_draft,
    forward_solospec_draft_batch, import_glimmer_solospec_peft,
    import_glimmer_solospec_peft_with_fusion, parse_draft_layer_spec,
    probe_solospec_teacher_cache, probe_solospec_teacher_cache_with_fusion,
    run_cached_solospec_sit, run_cached_solospec_sit_with_fusion, run_live_solospec_sit,
    BlockMaskMode, DraftBatchItem, GlimmerDraftBody, GlimmerSoloSpecConfig,
    GlimmerSoloSpecReport, GlimmerSoloSpecSitOpts, GlimmerSolospecCacheCli,
    GlimmerSolospecCompressCli, GlimmerSolospecProbeCli, GlimmerSolospecSitCli,
    GlimmerTeacherCache, SoloSpecActiveMode, SoloSpecCarryMode, TopKCarry,
    DEFAULT_MUSE_MASK_TOKEN_ID,
};
pub use tail_fusion::{
    sibling_fusion_path, GlimmerTailFusion, TailFusionAdamW, TailFusionCache, TailFusionGrads,
    TAIL_FUSION_FILE,
};
pub use template::{
    escape_attr, escape_header, escape_text, render_atem_call, render_conversation, ChatMessage,
    RenderedTurn, ToolCall,
};
pub use vk_mm::GlimmerVulkan;
