// SPDX-License-Identifier: Apache-2.0
//! Muse Glimmer 1.5 (`muse_glimmer`) model family for `kith-incubator`.
//!
//! Architecture-clean, zero hardcoded host paths:
//! - Loads multi-shard BF16 safetensors (`model.safetensors.index.json` + lazy `memmap2`).
//! - Exact dense 52-layer hybrid attention math: `3:1` sliding-window (`2048`) / full NoPE
//!   (`rope_theta == 0.0`), scaleless embedding RMSNorm, scaleless QK RMSNorm scaled by
//!   `qk_scale_factor`, sigmoid attention output gate before `o_proj`, shifted `+1.0` block
//!   norms (`post_norm_eps = 1e-8`), shifted final norm, `output_multiplier`, and
//!   `final_logit_softcapping`.
//! - Deterministic chat-template translation for known SFT datasets (no teacher scoring required).
//! - Clean LoRA forward, exact analytical backward, AdamW SFT sit, and safetensors adapter export.
//! - Pure-Rust GPU Split-FP32 (`16.00 bpw` active RNE BF16 + `16.00 bpw` `u16_lo` = `32.00 bpw` master)
//!   unfrozen body/tail trainer, joint Weight-Shared Gated Loop Transformer (`GlimmerLoopCtrls`),
//!   pre-sit `care_gate` (`CARE_STOP` exit 5), BTX MoE upcycler, and
//!   Blended + EXL3/QTIP `2.780 bpw` dense / `2.610 bpw` BTX MoE quantization engine.

pub mod body;
pub mod btx;
pub mod cache;
pub mod care_gate;
pub mod cli;
pub mod config;
pub mod dflash2;
pub mod exl3;
pub mod fitq2;
pub mod fitq2_bank;
pub mod litetree;
pub mod load;
pub mod loop_unfrozen;
#[cfg(target_os = "macos")]
pub mod metal_mm;
pub mod orth;
pub mod sit;
pub mod solospec;
pub mod tail_fusion;
pub mod template;
pub mod unfrozen;
pub mod vk_mm;

pub use body::{
    GlimmerBackend, GlimmerBody, GlimmerLayer, GlimmerLora, GlimmerLoraGrads, GlimmerLoraTargets,
    LayerLora, LayerLoraGrads,
};
pub use btx::{
    compute_btx_budget_summary, export_btx_moe_safetensors, load_and_verify_btx_experts,
    run_btx_upcycle_cli, train_btx_routers, BtxBudgetSummary, BtxExpertFfn, BtxMoeLayer,
    GlimmerBtxUpcycleCli,
};
pub use cache::{build_hidden_cache, load_hidden_cache, CachedHiddenRow, GlimmerTail};
pub use care_gate::{
    load_row_families, verify_presit_care_gate, CareGateOptions, CareGateReport, CareRowViolation,
    CareStopError, CareWordBank,
};
pub use cli::{
    run_cache_cli, run_full_sft_cli, run_litetree_train_cli, run_sft_cli,
    run_solospec_cache_cli, run_solospec_compress_cli, run_solospec_probe_cli,
    run_solospec_sit_cli, run_translate_cli, GlimmerCacheCli, GlimmerFullSftCli, GlimmerSftCli,
    GlimmerTranslateCli,
};
pub use config::{GlimmerConfig, LayerKind};
pub use dflash2::{
    run_dflash2_eval_cli, run_dflash2_merge_cli, run_dflash2_sit_cli, Dflash2EvalCli,
    Dflash2MergeCli, Dflash2SitCli,
};
pub use exl3::{
    dequant_q6_k, dequantize_matrix_exl3, dequantize_matrix_exl3_i8, evaluate_mixa_kld_witness,
    exl3_i8_pair_decode, exl3_i8_suh_tag, plan_muse_glimmer_mixa, plan_muse_glimmer_mixa_with,
    quant_q6_k, quantize_matrix_exl3, quantize_matrix_exl3_i8_opts, rotate_hessian_had,
    rotate_weight_had, run_exl3_hessian_cli, run_exl3_quant_cli, unrotate_weight_had,
    GlimmerExl3HessianCli, GlimmerExl3QuantCli, KlSensitivityTable, MixABitPlan, MixABitPlanMode,
    MixAKind, MixAPlanOptions, DEFAULT_BTX3_MIXA_TARGET_BPW, DEFAULT_DENSE_MIXA_TARGET_BPW,
    EXL3_I8_L_BITS, EXL3_I8_MAGIC, HARD_SUB3_BPW_CEILING,
};
pub use fitq2::{
    dequant_q8_0_to_bf16_rows, dequantize_matrix_fitq2, extract_msb_ring_state,
    fitq2_syav_decode_u8x4, fitq2_t3p5_decode_u8x4, fitq2_t3p5_u8x4_to_i8x4,
    pack_fine_words_f2_tile, pack_fitq2_matrix, pack_q8_0_with_alpha,
    repack_lsb_syms_to_msb_ring_words, run_fitq2_pack_cli, symbols_to_msb_ring_words_tile,
    Fitq2Code, Fitq2Header, Fitq2Matrix, GlimmerFitq2PackCli, FITQ2_MAGIC,
};
#[cfg(target_os = "macos")]
pub use fitq2_bank::run_glimmer_fitq2_bank_cli;
pub use fitq2_bank::{
    compute_head_hessian_from_bin, compute_two_sided_cost_and_err, compute_two_sided_rel_err,
    lpt_stratify_muse_ffn, parse_layer_spec, run_glimmer_fitq2_pack_plan_cli,
    run_glimmer_fitq2_plan_cli, run_glimmer_fitq2_witness_cli, scan_dead_ffn_neurons,
    verify_tp_safe_h128, GlimmerFitq2BankCli, GlimmerFitq2PackPlanCli, GlimmerFitq2PlanCli,
    GlimmerFitq2WitnessCli, MuseFitq2Plan, MuseMatFormat, QjlResidual1Bit, MUSE_TRUNK_PROJS,
};
pub use litetree::{
    collect_litetree_samples_from_cache, eval_litetree_metrics, load_samples_jsonl,
    train_litetree_samples, F32EmbedTable, GlimmerLitetreeTrainCli, LiteTreeAdamW,
    LiteTreeGrads, LiteTreeMetrics, LiteTreeReport, LiteTreeSample, LiteTreeTrainOpts,
    SoloSpecLiteTreeHead, TokenEmbedReader, LITETREE_MAX_BLOCK_SIZE,
};
pub use load::ShardedSafetensors;
pub use loop_unfrozen::{
    eval_loop_unfrozen_passes_on, parse_loop_range, run_glimmer_loop_unfrozen_batch_step_on,
    GlimmerLayerCtrl, GlimmerLoopCtrls, GlimmerLoopGrads, GlimmerLoopOpt, LoopEvalMetrics,
    LoopUnfrozenStepConfig, LoopUnfrozenStepMetrics,
};
#[cfg(target_os = "macos")]
pub use metal_mm::GlimmerMetal;
pub use orth::{load_lora_safetensors, OrthSubspace};
pub use sit::{
    export_glimmer_lora_gguf, run_glimmer_sft_step, run_glimmer_tail_ce_kl_step_on,
    run_glimmer_tail_ce_kl_step_with_refs_on, run_glimmer_tail_sft_step, save_lora_peft_dir,
    shift_target_sup_masks, GlimmerAdamW, GlimmerSitConfig, GlimmerSitRow,
};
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
pub use unfrozen::{
    decode_split_f32, encode_split_f32, eval_tail_unfrozen_ce_kl_with_ref_on,
    restore_unfrozen_tail, run_glimmer_tail_unfrozen_batch_step_on,
    run_glimmer_tail_unfrozen_batch_step_with_disk_on, run_glimmer_tail_unfrozen_ce_kl_step_on,
    save_unfrozen_tail_safetensors, snapshot_unfrozen_tail, DiskMasterLo, ExportSafetensorsReport,
    GlimmerUnfrozenAdaFactor, UnfrozenStepConfig, UnfrozenStepMetrics, UnfrozenTailSnapshot,
    UnfrozenTargets,
};
pub use vk_mm::GlimmerVulkan;
