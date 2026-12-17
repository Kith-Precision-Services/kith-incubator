//! Nano, the crate's second student beside Vellum.
//!
//! Its torch door is the truth this module ports, read line by line and never re-invented:
//! the Python reference (the body and its heads), the Python reference (route's head sit over its
//! frozen pooled features) and the Python reference (`build_sit_masks` / `apply_sit_mask`: a head's first sit free,
//! every later sit masked, plain or keep_unless_new). Torch stays the parity reference until Rust matches it on a fixed sit
//! (`tests/fixtures/nano/`, drawn by the Python reference from the door's own functions).
//!
//! ```text
//!   tensors ... a safetensors file read whole into f64 by name (F64, F32, BF16, F16, U8)
//!   rope ...... its RoPE tables as NanoModel.rope() makes them: inv_freq in f32 then cast with the model, positions
//!               an arange in the model's dtype (bf16 rounds them past 256), cos and sin in that dtype
//!   body ...... embed -> N x [RMSNorm(w), fused qkv, RoPE (rotate_half), causal softmax, o; RMSNorm(w), SwiGLU] ->
//!               final RMSNorm, on the tape over any Device; its pools (last token, mean)
//!   lora ...... lora_well (arm B) beside the frozen body: encode_well, its pools on the tape, every adapter's grad (the body sit's API)
//!   pair ...... a request x option pair head (route_pair's shape: z-score on the keep's pair stats, [b, a*b, |a-b|],
//!               LayerNorm, Linear, GELU, Linear) and its sit walk: label-smoothed CE over 8, a step every 8 rows and at
//!               the epoch's end, AdamW with decoupled weight decay, input dropout replayed from a mask
//!   sit_mask .. the trainer's sit mask (magnitude-mask), its environment read as the door reads it
//!   tape ...... a real sit's tape (the Python reference) replayed through the walk, every row and step held to torch
//! ```

pub mod attr;
pub mod attr_body;
pub mod blocks;
pub mod body;
pub mod choice_body;
pub mod gemma4;
pub mod infer;
pub mod legs;
pub mod loop_block;
pub mod loop_sit;
pub mod lora;
pub mod losses;
pub mod pair;
pub mod rope;
pub mod runner;
pub mod sit_mask;
pub mod stepper;
pub mod tape;
pub mod tensors;




#[cfg(test)]
mod composable_tests;
