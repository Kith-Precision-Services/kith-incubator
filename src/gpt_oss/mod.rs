//! GPT-OSS (`gpt-oss-120b`) model family for `kith-incubator`.
//!
//! Architecture-clean, zero hardcoded host paths: loads GGUF shards (`Q8_0` / `F32` / packed `MXFP4`),
//! supports alternating SWA/full causal attention with per-head sinks, YaRN RoPE, clamped SwiGLU MoE,
//! reusable weight-shared loop controllers (`crate::loop_ctrl`), and healed clamped-at-zero OPD sits.

pub mod body;
pub mod config;
pub mod load;
pub mod sit;
