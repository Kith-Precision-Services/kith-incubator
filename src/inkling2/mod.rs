//! Its model: config from config.json, the loop, sliding/full attention with sink and relative bias, sconv, attn_res blocks, message gates, router, fused experts, lm_head + softcap; loading its safetensors by TML names, sha-proven.
//!
//!
//! Inkling-2-Mini as Vellum v1 BF16, our fine-tune of it, wears it: its safetensors proven before load (opt-in), held as its door
//! holds them (BF16, with the F32 islands and the base-claim fold at `model.llm.layers.20-23.attn.wo_ud` F32 end to
//! end), and its walk on the CPU: the loop on layers 6-17 x3 over shared weights, static and dynamic sconv, the sigmoid
//! router. The door it is read against: transformers 5.24.1 `inkling2_loop` as the Python reference and
//! the Python reference hold it (the Python reference).
//!
//! What this module is and is not:
//! * the CPU reference walk (f32, or f64 for the reads against the door); the Vulkan walk is the vk module's
//! * composed from the packages beside it: in f32 its attention core and short convolutions are P5b's references
//!   (`attn`, `sconv`), its experts can be slid by P13's slide (`slid`, `Body::walk_slid`), its head is P8's lean head
//!   (`Body::lean_head`)
//! * attention LoRA at C1's sites (q, k, v and o; o_proj was worn first), from P7's LoRALinear by name or in its
//!   TIE/mask masked-delta form over base-claim, failing closed on a name the one HF/TML table does not resolve; P5a's
//!   shared-A expert LoRA built but off, on only by a witness read of it
//! * I3 ("one base pass", the policy and its bare self sharing a walk) is not built: a bare
//!   read is its own `Body::walk`
//! * its backward on P3's tape (`grad`, `Body::adapter_grads`): from the first adapter visit to the loss as the fixed op
//!   set, every attention site's LoRA gradients the tape's reverse (a looped site's summed over its passes; the masked
//!   form's only through its free coordinates), read against torch autograd and the forward itself (tests); the
//!   trainer's step over it is round::sit over round::body::HerBody (M3); the device kernels' backward is owed

pub mod adapter;
pub mod attn;
pub mod bake;
pub mod body;
pub mod config;
pub mod dequant;
pub mod f32_map;
pub mod forward;
pub mod grad;
pub mod held;
pub mod iq2;
pub mod load;
pub mod pack_bf16;
pub mod prove;
pub mod real;
pub mod recut;
pub mod sconv;
pub mod slid;
pub mod solospec;


pub use adapter::{Adapter, OprojLora};
pub use body::{f32_fold_names, load_body, open_body, open_body_slid, open_body_slid_gguf, Body, F32_FOLD_WO_UD};
pub use config::Config;
pub use forward::{Probe, ProbeRoute, ProbeVisit, RouteMargin, Visit, Walk};
pub use grad::Grads;
pub use prove::{prove_body, Proof};
pub use real::Real;
pub use slid::SlidExperts;
pub use solospec::{
    build_draft_block_embeddings, compress_adapter_svd, export_solospec_gguf, export_solospec_peft,
    import_solospec_gguf, import_solospec_peft, init_solospec_adapter, route_block_shared_moe,
    svd_compress_lora, BlockMaskMode, BlockMoeRouting, BlockMoeRoutingConfig, DraftSchedule,
    GgufLoraNaming, LayerPrefixCache, PeftNaming, RelBiasNegMode, SoloSpecConfig, SoloSpecDraftOut,
    SvdCompressionReport, TopKCarry, VerifierPrefixCache, SOLOSPEC_CONFIG_FILE,
};

#[derive(Debug, thiserror::Error)]
pub enum BodyError {
    #[error("sha: {0}")]
    Sha(String),
    #[error("config: {0}")]
    Config(String),
    #[error("load: {0}")]
    Load(String),
    #[error("adapter: {0}")]
    Adapter(String),
    #[error("walk: {0}")]
    Walk(String),
}
