// SPDX-License-Identifier: Apache-2.0
//! Pure-Rust Small engine (Apache-2.0, zero PyTorch/Python/pickle).
//!
//! Composes:
//! - `config`: unified backbone (`Inkling2Mini` | `GptOss12lWide`), dual-final exit,
//!   loop-halt, embedded Nano, and declarative graph-pack configurations
//! - `mxfp4_pack`: clean-room block-32 MXFP4 quantizer/packer matching `inkling2::dequant::mxfp4`
//! - `dual_final`: shared prefix trunk `0..L-k-1` + separate `Reasoning` / `Deterministic` exit layers
//!   (`blk.{il}.{reasoning,deterministic}.*`, disjoint F32 parameters)
//! - `graph`: loads and validates (fail-closed) a declarative JSON graph & decision-tree pack, then runs the two fixed
//!   flows it charts (`run_decide`, `run_loop_dance`)
//! - `chord`: probability-space fusion gate, unrolled preset-tree inner lens, `SmallDecideHead`s + safetensors I/O, and auto-mode router
//! - `chord_sit`: Stage-3 frozen-Nano `SmallChord` fitter (`small-chord-sit`) and Dual-Depth decision board evaluator (`small-decide-eval`)
//! - `serve`: standalone pure-Rust HTTP/1.1 server (`serve-small`) with pluggable `SmallBackend`
//! - `hf_mxfp4`: lossless HuggingFace MXFP4 safetensors loader for GPT-OSS bodies
//! - `inkling_adapt`: pure-Rust Inkling-2 MoE REAP pruning & clustered fatter-expert merging + canary eval
//! - `inkling_heal`: Stage-1 same-vocab teacher OPD cache + router calibration + attention LoRA heal & merge
//! - `depth_fold`: `24L -> 12L` depth-fold surgery + zero-init widening + healing adapters
//! - `sit`: Rung-0 board evaluation (NLL/PPL + per-pass KV decode) and bounded healing sit
//! - `dual_sit`: Stage 2 dual-final divergence trainer (`k in {1, 2}`) + shared-prefix KV `DualFinalSmallGenerator`
//! - `inkling_dual`: Dual-Final + shared-prefix KV/`sconv`/`attn_res` trainer, eval, and `InklingDualGenerator` over `inkling2`
//! - `inkling_eval`: live autoregressive Dual-Final board evaluator (`small-inkling-eval-gen`), zero-re-prefill switch benchmark (`small-inkling-bench-switch`), and `StandaloneInklingBackend` for `serve-small`
//! - `nano_bridge`: live Embedded Nano v2.0/v3 `SmallBackend` (`NanoEngine` + optional `SmallGenerator`)

pub mod chord;
pub mod chord_sit;
pub mod config;
pub mod depth_fold;
pub mod dual_final;
pub mod dual_sit;
pub mod graph;
pub mod hf_mxfp4;
pub mod inkling_adapt;
pub mod inkling_dual;
pub mod inkling_eval;
pub mod inkling_heal;
pub mod mxfp4_pack;
pub mod nano_bridge;
pub mod serve;
pub mod sit;
