// SPDX-License-Identifier: Apache-2.0
//! Pure-Rust + Native Apple Metal pipeline for Mistral 5 NemoChonk-Nano-95B-A7B-Preview:
//! - Streaming sharded safetensors loader & MXFP4/BF16 dequantizer (`load`)
//! - Lossless `w2 == 0` dead-neuron scanner, verifier & 128-aligned pruner (`prune`)
//! - Native Apple Silicon Metal FITQ2 (`t2p5`/`t3`/`t3p5`) Block-LDLQ encoder & FP32 row-scale refit (`fitq2_metal`)
//! - Canonical `"FM2E"` (512-expert `"FTQ2"` MoE container) GGUF packer & verifier

pub mod config;
pub mod factory;
pub mod fitq2_metal;
pub mod forward;
pub mod gguf_pack;
pub mod load;
pub mod metal_ops;
pub mod prune;

pub use config::{BlockMap, NemoChonkParams};
pub use factory::{
    build_d2t_table, compute_aggregate_prefill_metrics, encode_d2t_safetensors,
    evaluate_writer_floor, generate_stratified_prompts, render_mistral5_completion_text,
    render_mistral5_prompt_text, run_nemochonk_collect_rollouts_cli, run_nemochonk_d2t_export_cli,
    run_nemochonk_prefill_probe_cli, AggregatePrefillMetrics, D2tBuildOutput, D2tMap, D2tTokenRow,
    NemoChonkCollectRolloutsCli, NemoChonkD2tExportCli, NemoChonkPrefillProbeCli, D2T_OOV,
};
#[cfg(target_os = "macos")]
pub use fitq2_metal::{
    quantize_experts_batch_fitq2_metal, quantize_matrix_fitq2_block_ldlq, Fitq2QuantResult,
    HessianKind, MetalFitq2Encoder,
};
#[cfg(target_os = "macos")]
pub use forward::{
    run_nemochonk_hessian_cut_cli, run_nemochonk_witness_cli, NemoChonkHessianCutCli,
    NemoChonkPlan, NemoChonkWitnessCli,
};
pub use gguf_pack::{quant_q8_0_ulp5, run_nemochonk_pack_gguf_cli, NemoChonkPackGgufCli};
pub use load::{Mxfp4Order, NemoChonkSafetensors};
pub use prune::{
    lpt_stratify_live_indices, pack_fm2e_layer_blob, parse_fm2e_layer_blob, prune_expert_w2_zero,
    prune_expert_w2_zero_with_lpt, run_nemochonk_prune_probe_cli, Fm2eExpertEntry,
    NemoChonkPruneProbeCli, PruneMask,
};

/// Coarse-chunked drop-in wrapper over `crate::glimmer::body::par_for` that caps pool dispatches
/// to <= 64 coarse chunks so hot loops over thousands of rows/tokens incur ~64 mutex ops instead
/// of millions of contended per-element locks.
pub(crate) fn par_for<F: Fn(usize) + Sync>(tasks: usize, f: F) {
    const MAX_CHUNKS: usize = 64;
    if tasks <= MAX_CHUNKS {
        crate::glimmer::body::par_for(tasks, f);
        return;
    }
    let chunk = tasks.div_ceil(MAX_CHUNKS);
    let n_chunks = tasks.div_ceil(chunk);
    crate::glimmer::body::par_for(n_chunks, |c| {
        let i0 = c * chunk;
        let i1 = (i0 + chunk).min(tasks);
        for i in i0..i1 {
            f(i);
        }
    });
}
