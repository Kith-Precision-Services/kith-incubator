// SPDX-License-Identifier: Apache-2.0
//! Configuration parser and 72-slot <-> 41-block (40 trunk + 1 MTP) topology map for NemoChonk-Nano.

use std::path::Path;

use anyhow::{bail, Context, Result};
use serde::Deserialize;

#[derive(Clone, Debug, Deserialize)]
pub struct NemoChonkDsaParams {
    pub topk: usize,
    pub n_heads: usize,
    pub head_dim: usize,
    #[serde(default = "default_dsa_eps")]
    pub norm_eps: f32,
}

fn default_dsa_eps() -> f32 {
    1e-6
}

#[derive(Clone, Debug, Deserialize)]
pub struct NemoChonkMoeParams {
    pub num_experts: usize,
    pub num_experts_per_tok: usize,
    pub routed_scale: f32,
    pub expert_hidden_dim: usize,
    pub num_shared_experts: usize,
    pub expert_latent_dim: usize,
    #[serde(default)]
    pub expert_latent_rms_norm: bool,
    #[serde(default)]
    pub shortcut_moe_pos1: bool,
    #[serde(default)]
    pub use_load_balancing_bias: bool,
    #[serde(default = "default_router_bias_space")]
    pub router_bias_space: String,
}

fn default_router_bias_space() -> String {
    "score".to_string()
}

#[derive(Clone, Debug, Deserialize)]
pub struct NemoChonkGdpParams {
    pub n_qk_heads: usize,
    pub n_v_heads: usize,
    pub qk_head_dim: usize,
    pub v_head_dim: usize,
    pub conv_kernel_size: usize,
    pub num_householder: usize,
}

#[derive(Clone, Debug, Deserialize)]
pub struct NemoChonkMtpParams {
    pub n_layers: usize,
    pub depth: usize,
    #[serde(default)]
    pub is_moe: bool,
    #[serde(default)]
    pub shortcut_moe: bool,
}

#[derive(Clone, Debug, Deserialize)]
pub struct NemoChonkWideResidual {
    pub num_residuals: usize,
}

#[derive(Clone, Debug, Deserialize)]
pub struct NemoChonkResidualParams {
    pub wide_residual: Option<NemoChonkWideResidual>,
}

#[derive(Clone, Debug, Deserialize)]
pub struct NemoChonkParams {
    pub dim: usize,
    pub n_layers: usize,
    pub head_dim: usize,
    pub hidden_dim: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub rope_theta: f32,
    pub norm_eps: f32,
    pub vocab_size: usize,
    #[serde(default)]
    pub tied_embeddings: bool,
    pub max_position_embeddings: usize,
    pub hybrid_layer_pattern: String,
    #[serde(default = "default_clamp")]
    pub squared_relu_tanh_clamp_scale: f32,
    pub dsa: NemoChonkDsaParams,
    pub moe: NemoChonkMoeParams,
    pub gdp: NemoChonkGdpParams,
    pub mtp: Option<NemoChonkMtpParams>,
    pub residual: Option<NemoChonkResidualParams>,
}

fn default_clamp() -> f32 {
    16.0
}

#[derive(Clone, Debug)]
pub struct BlockMap {
    /// GGUF `blk.<gguf_block>` index (`0..39` trunk, `40` MTP).
    pub gguf_block: usize,
    /// True for the built-in MTP block (`mtp_layers.0`).
    pub is_mtp: bool,
    /// Mistral safetensors prefix for attention + MoE (`"layers.<N>"` or `"mtp_layers.0"`).
    pub attn_prefix: String,
    /// Optional separate safetensors prefix for dense FFN (`"layers.<N+1>"` for `M-` pairs).
    pub dense_ffn_prefix: Option<String>,
    /// True if GDP linear attention (`M`), false if DSA sparse attention (`*` or MTP).
    pub is_gdp: bool,
    /// True if this block carries a dense FFN (`-`).
    pub has_dense_ffn: bool,
    /// True if this block carries a 512-expert latent MoE (`E` or MTP MoE).
    pub has_moe: bool,
    /// 0-based MoE index (`0..28`, `None` if no MoE).
    pub moe_idx: Option<usize>,
    /// True if this MoE block immediately follows a DSA attention (`*E`).
    pub is_dsa_moe: bool,
}

impl NemoChonkParams {
    pub fn from_json_file(path: &Path) -> Result<Self> {
        let s = std::fs::read_to_string(path)
            .with_context(|| format!("read NemoChonk params.json at {}", path.display()))?;
        serde_json::from_str(&s)
            .with_context(|| format!("parse NemoChonk params.json at {}", path.display()))
    }

    pub fn num_residuals(&self) -> usize {
        self.residual
            .as_ref()
            .and_then(|r| r.wide_residual.as_ref())
            .map(|w| w.num_residuals)
            .unwrap_or(3)
    }

    /// Build the exact mapping from Mistral's 72-slot `hybrid_layer_pattern` (44 safetensors layers + 1 MTP)
    /// to GGUF's 41 blocks (`blk.0..39` trunk + `blk.40` MTP), matching `NemoChonkGgufLoader`.
    pub fn block_map(&self) -> Result<Vec<BlockMap>> {
        let chars: Vec<char> = self.hybrid_layer_pattern.chars().collect();
        if chars.len() != self.n_layers {
            bail!(
                "hybrid_layer_pattern len {} != n_layers {}",
                chars.len(),
                self.n_layers
            );
        }
        let mut out = Vec::new();
        let mut i = 0usize;
        let mut gguf_block = 0usize;
        let mut moe_idx = 0usize;
        while i < chars.len() {
            let c = chars[i];
            match c {
                'M' | '*' => {
                    let is_gdp = c == 'M';
                    let attn_prefix = format!("layers.{i}");
                    let mut has_dense_ffn = false;
                    let mut dense_ffn_prefix = None;
                    let mut has_moe = false;
                    let mut this_moe_idx = None;
                    let mut step = 1usize;
                    if i + 1 < chars.len() {
                        match chars[i + 1] {
                            '-' => {
                                has_dense_ffn = true;
                                dense_ffn_prefix = Some(format!("layers.{}", i + 1));
                                step = 2;
                            }
                            'E' => {
                                has_moe = true;
                                this_moe_idx = Some(moe_idx);
                                moe_idx += 1;
                                step = 2;
                            }
                            _ => {}
                        }
                    }
                    out.push(BlockMap {
                        gguf_block,
                        is_mtp: false,
                        attn_prefix,
                        dense_ffn_prefix,
                        is_gdp,
                        has_dense_ffn,
                        has_moe,
                        moe_idx: this_moe_idx,
                        is_dsa_moe: !is_gdp && has_moe,
                    });
                    gguf_block += 1;
                    i += step;
                }
                other => bail!("unexpected hybrid_layer_pattern token '{other}' at slot {i}"),
            }
        }
        if let Some(mtp) = &self.mtp {
            for m in 0..mtp.n_layers {
                let this_moe = if mtp.is_moe {
                    let id = moe_idx;
                    moe_idx += 1;
                    Some(id)
                } else {
                    None
                };
                out.push(BlockMap {
                    gguf_block,
                    is_mtp: true,
                    attn_prefix: format!("mtp_layers.{m}"),
                    dense_ffn_prefix: None,
                    is_gdp: false,
                    has_dense_ffn: false,
                    has_moe: mtp.is_moe,
                    moe_idx: this_moe,
                    is_dsa_moe: mtp.is_moe,
                });
                gguf_block += 1;
            }
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn maps_72_slot_nano_pattern_to_41_gguf_blocks_and_29_moe_layers() {
        let p = NemoChonkParams {
            dim: 3072,
            n_layers: 72,
            head_dim: 256,
            hidden_dim: 12288,
            n_heads: 16,
            n_kv_heads: 1,
            rope_theta: 10000.0,
            norm_eps: 1e-5,
            vocab_size: 262144,
            tied_embeddings: false,
            max_position_embeddings: 1048576,
            hybrid_layer_pattern:
                "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-"
                    .to_string(),
            squared_relu_tanh_clamp_scale: 16.0,
            dsa: NemoChonkDsaParams {
                topk: 2048,
                n_heads: 4,
                head_dim: 128,
                norm_eps: 1e-6,
            },
            moe: NemoChonkMoeParams {
                num_experts: 512,
                num_experts_per_tok: 10,
                routed_scale: 3.16,
                expert_hidden_dim: 4096,
                num_shared_experts: 1,
                expert_latent_dim: 768,
                expert_latent_rms_norm: true,
                shortcut_moe_pos1: true,
                use_load_balancing_bias: true,
                router_bias_space: "score".to_string(),
            },
            gdp: NemoChonkGdpParams {
                n_qk_heads: 24,
                n_v_heads: 24,
                qk_head_dim: 128,
                v_head_dim: 64,
                conv_kernel_size: 4,
                num_householder: 3,
            },
            mtp: Some(NemoChonkMtpParams {
                n_layers: 1,
                depth: 3,
                is_moe: true,
                shortcut_moe: true,
            }),
            residual: Some(NemoChonkResidualParams {
                wide_residual: Some(NemoChonkWideResidual { num_residuals: 3 }),
            }),
        };
        let map = p.block_map().unwrap();
        assert_eq!(map.len(), 41);
        assert_eq!(map.iter().filter(|b| !b.is_mtp && b.is_gdp).count(), 32);
        assert_eq!(map.iter().filter(|b| !b.is_mtp && !b.is_gdp).count(), 8);
        assert_eq!(map.iter().filter(|b| b.has_dense_ffn).count(), 4);
        assert_eq!(map.iter().filter(|b| b.has_moe).count(), 29);
        assert_eq!(map[3].attn_prefix, "layers.5");
        assert!(map[3].has_moe && map[3].is_dsa_moe);
        assert_eq!(map[3].moe_idx, Some(0));
        assert_eq!(map[40].attn_prefix, "mtp_layers.0");
        assert!(map[40].is_mtp && map[40].has_moe);
    }
}
