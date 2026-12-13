// SPDX-License-Identifier: Apache-2.0
//! Pure-Rust Depth-Fold Surgery (`24L -> 12L` + wide MXFP4 experts + middle loop `3..9 x 3`)
//! and trainable step-0-identity healing adapters (`AttnOutputLora`, `WideExpertBranch`).
//!
//! Design invariants:
//! - Layer selection `[0, 1, 2, 3, 6, 7, 10, 11, 14, 15, 22, 23]` preserves the exact
//!   alternating SWA-128 (even) / Full-attention (odd) cadence (`src_il % 2 == dst_il % 2`).
//! - Zero-init widening `I: 2880 -> 3328` (`+448` channels, block-32 aligned) appends
//!   all-zero MXFP4 blocks and zero biases so step-0 logits equal the unwidened 12L body
//!   bit-for-bit (`max |diff| == 0.0`).
//! - Middle loop `[3, 9)` (`6` layers × `3` passes = `18` looped + `3` prelude + `3` coda
//!   = `24` virtual layers) attaches closed-init `LoopCtrls` (`pass 1 == pass 2 == pass 3`
//!   at step 0) trained with a `10x` learning-rate multiplier relative to base adapters.

use std::collections::{BTreeMap, HashMap};
use std::fs;
use std::path::Path;
use std::rc::Rc;

use anyhow::{anyhow, bail, Context, Result};
use rand_chacha::rand_core::{Rng, SeedableRng};
use rand_chacha::ChaCha20Rng;
use safetensors::tensor::TensorView;
use safetensors::{Dtype, SafeTensors};

use crate::core::{DType, Device, Life, MaskKind, Op, Tape, Tensor};
use crate::gpt_oss::body::{prepare_qk_htd, GptOssBody, GptOssLayer};
use crate::gpt_oss::config::GptOssConfig;
use crate::inkling2::dequant::MXFP4_BLOCK_BYTES;
use crate::loop_ctrl::{LayerCtrl, LoopCtrls};
use crate::small::mxfp4_pack::{pack_mxfp4, MXFP4_BLOCK_ELEMS};

use super::hf_mxfp4::{config_from_hf_dir, load_hf_gpt_oss};

/// 12 kept layers from a 24-layer GPT-OSS model preserving alternating SWA (even) / Full (odd) cadence.
pub const DEPTH_FOLD_12L_KEEP: [usize; 12] = [0, 1, 2, 3, 6, 7, 10, 11, 14, 15, 22, 23];

/// Default middle loop span `[3, 9)` on the 12-layer folded body (`6` layers × `3` passes = `24` virtual layers).
pub const DEPTH_FOLD_LOOP_START: usize = 3;
pub const DEPTH_FOLD_LOOP_END: usize = 9;

/// Default widened expert intermediate width (`2880 + 448 = 3328`, block-32 aligned).
pub const DEPTH_FOLD_WIDE_INTER: usize = 3328;

/// Default learning-rate multiplier for `LoopCtrls` relative to base adapter weights.
pub const DEPTH_FOLD_LOOP_LR_MULT: f64 = 10.0;

/// Validate that `layer_map` is strictly increasing, within `src_layers`, and preserves SWA/Full parity.
pub fn validate_layer_map(layer_map: &[usize], src_layers: usize) -> Result<()> {
    if layer_map.is_empty() {
        bail!("layer_map must be non-empty");
    }
    for (dst_il, &src_il) in layer_map.iter().enumerate() {
        if src_il >= src_layers {
            bail!("layer_map[{dst_il}] = {src_il} >= src_layers ({src_layers})");
        }
        if dst_il > 0 && src_il <= layer_map[dst_il - 1] {
            bail!(
                "layer_map must be strictly increasing (index {dst_il}: {src_il} <= {})",
                layer_map[dst_il - 1]
            );
        }
        if (src_il % 2) != (dst_il % 2) {
            bail!(
                "layer_map[{dst_il}] = {src_il} breaks alternating SWA/Full parity (dst%2={}, src%2={})",
                dst_il % 2,
                src_il % 2
            );
        }
    }
    Ok(())
}

/// Zero-init widen packed block-32 MXFP4 `exp_gate` or `exp_up` from `[E, old_inter, H]` to `[E, new_inter, H]`.
pub fn widen_gate_or_up_mxfp4_zero(
    packed: &[u8],
    experts: usize,
    old_inter: usize,
    new_inter: usize,
    hidden: usize,
) -> Result<Vec<u8>> {
    if new_inter < old_inter || !hidden.is_multiple_of(MXFP4_BLOCK_ELEMS) {
        bail!("widen_gate_or_up_mxfp4_zero: invalid dims old={old_inter}, new={new_inter}, H={hidden}");
    }
    let row_bytes = (hidden / MXFP4_BLOCK_ELEMS) * MXFP4_BLOCK_BYTES;
    let old_exp_bytes = old_inter
        .checked_mul(row_bytes)
        .ok_or_else(|| anyhow!("widen_gate_or_up_mxfp4_zero: old expert bytes overflow"))?;
    let want_len = experts
        .checked_mul(old_exp_bytes)
        .ok_or_else(|| anyhow!("widen_gate_or_up_mxfp4_zero: total len overflow"))?;
    if packed.len() != want_len {
        bail!(
            "widen_gate_or_up_mxfp4_zero: input len {} != expected {want_len}",
            packed.len()
        );
    }
    if new_inter == old_inter {
        return Ok(packed.to_vec());
    }
    let pad_bytes = (new_inter - old_inter) * row_bytes;
    let new_exp_bytes = new_inter * row_bytes;
    let mut out = vec![0u8; experts * new_exp_bytes];
    for e in 0..experts {
        let src = &packed[e * old_exp_bytes..(e + 1) * old_exp_bytes];
        let dst = &mut out[e * new_exp_bytes..e * new_exp_bytes + old_exp_bytes];
        dst.copy_from_slice(src);
        let _ = pad_bytes; // trailing slice already zeroed (all-zero MXFP4 blocks decode to exact 0.0)
    }
    Ok(out)
}

/// Zero-init widen packed block-32 MXFP4 `exp_down` from `[E, H, old_inter]` to `[E, H, new_inter]`.
pub fn widen_down_mxfp4_zero(
    packed: &[u8],
    experts: usize,
    hidden: usize,
    old_inter: usize,
    new_inter: usize,
) -> Result<Vec<u8>> {
    if new_inter < old_inter
        || !old_inter.is_multiple_of(MXFP4_BLOCK_ELEMS)
        || !new_inter.is_multiple_of(MXFP4_BLOCK_ELEMS)
    {
        bail!(
            "widen_down_mxfp4_zero: invalid dims old={old_inter}, new={new_inter} (must satisfy new >= old and % 32 == 0)"
        );
    }
    let old_row_bytes = (old_inter / MXFP4_BLOCK_ELEMS) * MXFP4_BLOCK_BYTES;
    let new_row_bytes = (new_inter / MXFP4_BLOCK_ELEMS) * MXFP4_BLOCK_BYTES;
    let total_rows = experts
        .checked_mul(hidden)
        .ok_or_else(|| anyhow!("widen_down_mxfp4_zero: rows overflow"))?;
    let want_len = total_rows
        .checked_mul(old_row_bytes)
        .ok_or_else(|| anyhow!("widen_down_mxfp4_zero: input len overflow"))?;
    if packed.len() != want_len {
        bail!(
            "widen_down_mxfp4_zero: input len {} != expected {want_len}",
            packed.len()
        );
    }
    if new_inter == old_inter {
        return Ok(packed.to_vec());
    }
    let mut out = vec![0u8; total_rows * new_row_bytes];
    for r in 0..total_rows {
        let src = &packed[r * old_row_bytes..(r + 1) * old_row_bytes];
        let dst = &mut out[r * new_row_bytes..r * new_row_bytes + old_row_bytes];
        dst.copy_from_slice(src);
    }
    Ok(out)
}

/// Zero-init widen per-expert bias `[E, old_inter]` to `[E, new_inter]`.
pub fn widen_bias_zero(bias: &[f32], experts: usize, old_inter: usize, new_inter: usize) -> Result<Vec<f32>> {
    if new_inter < old_inter {
        bail!("widen_bias_zero: new_inter ({new_inter}) < old_inter ({old_inter})");
    }
    if bias.len() != experts * old_inter {
        bail!(
            "widen_bias_zero: len {} != expected {}",
            bias.len(),
            experts * old_inter
        );
    }
    if new_inter == old_inter {
        return Ok(bias.to_vec());
    }
    let mut out = vec![0.0f32; experts * new_inter];
    for e in 0..experts {
        out[e * new_inter..e * new_inter + old_inter]
            .copy_from_slice(&bias[e * old_inter..(e + 1) * old_inter]);
    }
    Ok(out)
}

/// Zero-init widen an already-loaded `GptOssBody` from `cfg.moe_inter()` to `new_inter` on `tape`.
/// Requires the caller to supply each layer's raw packed MXFP4 bytes `(gate, up, down)` because
/// `Device::download` operates on F32 tensors while MXFP4 weights live as `DType::U8` leaves.
pub fn widen_body_zero<D: Device + 'static>(
    body: &GptOssBody,
    raw_experts: &HashMap<usize, (Vec<u8>, Vec<u8>, Vec<u8>)>,
    tape: &mut Tape<D>,
    new_inter: usize,
) -> Result<GptOssBody> {
    let old_inter = body.cfg.moe_inter();
    let (h, ne) = (body.cfg.hidden, body.cfg.n_experts);
    if new_inter < old_inter || !new_inter.is_multiple_of(MXFP4_BLOCK_ELEMS) {
        bail!("widen_body_zero: new_inter ({new_inter}) must be >= {old_inter} and a multiple of 32");
    }
    let mut dst_cfg = body.cfg.clone();
    dst_cfg.moe_intermediate_size = new_inter;

    let mut layers = HashMap::with_capacity(body.layers.len());
    for (&il, src) in &body.layers {
        let (rg, ru, rd) = raw_experts
            .get(&il)
            .ok_or_else(|| anyhow!("widen_body_zero: missing raw expert bytes for layer {il}"))?;
        let wg = widen_gate_or_up_mxfp4_zero(rg, ne, old_inter, new_inter, h)?;
        let wu = widen_gate_or_up_mxfp4_zero(ru, ne, old_inter, new_inter, h)?;
        let wd = widen_down_mxfp4_zero(rd, ne, h, old_inter, new_inter)?;

        let bg_old: Vec<f32> = tape
            .read(&src.exp_b_gate)
            .map_err(|e| anyhow!("read exp_b_gate {il}: {e}"))?
            .into_iter()
            .map(|v| v as f32)
            .collect();
        let bu_old: Vec<f32> = tape
            .read(&src.exp_b_up)
            .map_err(|e| anyhow!("read exp_b_up {il}: {e}"))?
            .into_iter()
            .map(|v| v as f32)
            .collect();
        let bg_new: Vec<f64> = widen_bias_zero(&bg_old, ne, old_inter, new_inter)?
            .into_iter()
            .map(|v| v as f64)
            .collect();
        let bu_new: Vec<f64> = widen_bias_zero(&bu_old, ne, old_inter, new_inter)?
            .into_iter()
            .map(|v| v as f64)
            .collect();

        let mut lay = src.clone();
        lay.exp_gate = tape
            .leaf_bytes(&format!("blk.{il}.wide_gate_exps.weight"), &wg, Life::Persistent)
            .map_err(|e| anyhow!("upload wide gate {il}: {e}"))?;
        lay.exp_up = tape
            .leaf_bytes(&format!("blk.{il}.wide_up_exps.weight"), &wu, Life::Persistent)
            .map_err(|e| anyhow!("upload wide up {il}: {e}"))?;
        lay.exp_down = tape
            .leaf_bytes(&format!("blk.{il}.wide_down_exps.weight"), &wd, Life::Persistent)
            .map_err(|e| anyhow!("upload wide down {il}: {e}"))?;
        lay.exp_b_gate = tape
            .leaf(&format!("blk.{il}.wide_gate_exps.bias"), &[ne, new_inter], DType::F32, &bg_new, Life::Persistent, false)
            .map_err(|e| anyhow!("upload wide bg {il}: {e}"))?;
        lay.exp_b_up = tape
            .leaf(&format!("blk.{il}.wide_up_exps.bias"), &[ne, new_inter], DType::F32, &bu_new, Life::Persistent, false)
            .map_err(|e| anyhow!("upload wide bu {il}: {e}"))?;
        layers.insert(il, lay);
    }

    Ok(GptOssBody {
        cfg: dst_cfg,
        lo: body.lo,
        hi: body.hi,
        embed: body.embed.clone(),
        layers,
        out_norm: body.out_norm.clone(),
        lm_head: body.lm_head.clone(),
    })
}

/// Execute full `24L -> 12L` depth-fold surgery directly from a HuggingFace MXFP4 safetensors directory:
/// - Keeps `[0, 1, 2, 3, 6, 7, 10, 11, 14, 15, 22, 23]` (alternating SWA/Full preserved)
/// - Zero-init widens expert intermediate width (`2880 -> target_inter`, default `3328`)
/// - Attaches closed-init `LoopCtrls` on `[loop_start, loop_end)` (default `3..9`)
#[allow(clippy::too_many_arguments)]
pub fn depth_fold_24l_to_12l<D: Device + 'static>(
    hf_dir: &Path,
    target_inter: usize,
    loop_start: usize,
    loop_end: usize,
    gate_rank: usize,
    seed: u64,
    tape: &mut Tape<D>,
) -> Result<(GptOssBody, LoopCtrls)> {
    let src_cfg = config_from_hf_dir(hf_dir)?;
    if src_cfg.n_layers != 24 {
        bail!(
            "depth_fold_24l_to_12l expects a 24-layer source model, got {}",
            src_cfg.n_layers
        );
    }
    validate_layer_map(&DEPTH_FOLD_12L_KEEP, src_cfg.n_layers)?;
    if loop_start >= loop_end || loop_end > DEPTH_FOLD_12L_KEEP.len() {
        bail!(
            "invalid loop span [{loop_start}, {loop_end}) for {} folded layers",
            DEPTH_FOLD_12L_KEEP.len()
        );
    }
    let body = load_hf_gpt_oss(
        hf_dir,
        &src_cfg,
        &DEPTH_FOLD_12L_KEEP,
        Some(target_inter),
        true,
        true,
        tape,
    )?;
    let ctrls = LoopCtrls::init_closed(tape, loop_start, loop_end, gate_rank, body.cfg.hidden, seed)
        .map_err(|e| anyhow!("init LoopCtrls: {e}"))?;
    Ok((body, ctrls))
}

fn rand_kaiming(n: usize, fan_in: usize, rng: &mut ChaCha20Rng) -> Vec<f64> {
    let bound = (1.0 / (fan_in.max(1) as f64)).sqrt() * 0.5;
    (0..n)
        .map(|_| {
            let u = ((rng.next_u64() >> 11) as f64) / ((1u64 << 53) as f64);
            (u * 2.0 - 1.0) * bound
        })
        .collect()
}

/// Trainable zero-init LoRA overlay on `attn_output` (`wo`) for selected layers.
/// Forward delta: `scale * ((ctx @ a^T) @ b^T)`, where `b = 0` at step 0 (`scale = alpha / rank`).
#[derive(Clone)]
pub struct AttnOutputLoraLayer {
    pub layer: usize,
    /// `[rank, n_heads * head_dim]`
    pub a: Tensor,
    /// `[hidden, rank]` (zero-init)
    pub b: Tensor,
}

#[derive(Clone)]
pub struct AttnOutputLora {
    pub rank: usize,
    pub alpha: f64,
    pub layers: BTreeMap<usize, AttnOutputLoraLayer>,
}

impl AttnOutputLora {
    pub fn init_zero<D: Device + 'static>(
        tape: &mut Tape<D>,
        layer_ids: &[usize],
        hidden: usize,
        in_dim: usize,
        rank: usize,
        alpha: f64,
        seed: u64,
    ) -> Result<Self> {
        if rank == 0 {
            bail!("AttnOutputLora rank must be >= 1");
        }
        if !alpha.is_finite() || alpha <= 0.0 {
            bail!("AttnOutputLora alpha must be finite > 0, got {alpha}");
        }
        let mut rng = ChaCha20Rng::seed_from_u64(seed);
        let zeros_b = vec![0.0f64; hidden * rank];
        let mut layers = BTreeMap::new();
        for &il in layer_ids {
            let a_vals = rand_kaiming(rank * in_dim, in_dim, &mut rng);
            let a = tape
                .param(&format!("blk.{il}.attn_output.lora_a"), &[rank, in_dim], DType::F32, &a_vals)
                .map_err(|e| anyhow!("alloc lora_a {il}: {e}"))?;
            let b = tape
                .param(&format!("blk.{il}.attn_output.lora_b"), &[hidden, rank], DType::F32, &zeros_b)
                .map_err(|e| anyhow!("alloc lora_b {il}: {e}"))?;
            layers.insert(il, AttnOutputLoraLayer { layer: il, a, b });
        }
        Ok(Self { rank, alpha, layers })
    }

    pub fn scale(&self) -> f64 {
        self.alpha / (self.rank as f64)
    }

    pub fn params(&self) -> Vec<Tensor> {
        let mut out = Vec::with_capacity(self.layers.len() * 2);
        for l in self.layers.values() {
            out.push(l.a.clone());
            out.push(l.b.clone());
        }
        out
    }

    pub fn apply<D: Device + 'static>(&self, tape: &mut Tape<D>, il: usize, ctx: &Tensor) -> Result<Option<Tensor>> {
        let Some(l) = self.layers.get(&il) else {
            return Ok(None);
        };
        let z = tape
            .op(Op::Matmul { ta: false, tb: true }, &[ctx, &l.a])
            .map_err(|e| anyhow!("lora_a mm {il}: {e}"))?;
        let d = tape
            .op(Op::Matmul { ta: false, tb: true }, &[&z, &l.b])
            .map_err(|e| anyhow!("lora_b mm {il}: {e}"))?;
        let scaled = tape
            .op(Op::Scale(self.scale()), &[&d])
            .map_err(|e| anyhow!("lora scale {il}: {e}"))?;
        Ok(Some(scaled))
    }
}

/// Trainable F32 wide SwiGLU expert channels (`delta_inter = new_inter - base_inter`) for selected layers.
///
/// Mathematically additive with the frozen MXFP4 base channels `[0..base_inter)`:
/// `y_e = y_base_e + W_down_extra[e] @ ClampSwiGlu(W_gate_extra[e] x + b_g[e], W_up_extra[e] x + b_u[e])`.
/// `W_down_extra` is zero-init so step-0 output is exact `0.0` while gradients flow immediately on step 1.
/// After healing, `pack_layer_into_mxfp4` packs these `delta_inter` channels directly into block-32 MXFP4
/// and concatenates them onto the frozen base to form a single standard wide `GptOssLayer`.
#[derive(Clone)]
pub struct WideExpertLayer {
    pub layer: usize,
    pub n_experts: usize,
    pub delta_inter: usize,
    /// Per-expert `[delta_inter, hidden]`
    pub w_gate: Vec<Tensor>,
    /// Per-expert `[delta_inter, hidden]`
    pub w_up: Vec<Tensor>,
    /// Per-expert `[hidden, delta_inter]` (zero-init)
    pub w_down: Vec<Tensor>,
    /// Per-expert `[delta_inter]` (zero-init)
    pub b_gate: Vec<Tensor>,
    /// Per-expert `[delta_inter]` (zero-init)
    pub b_up: Vec<Tensor>,
}

#[derive(Clone)]
pub struct WideExpertBranch {
    pub delta_inter: usize,
    pub layers: BTreeMap<usize, WideExpertLayer>,
}

impl WideExpertBranch {
    pub fn init_zero<D: Device + 'static>(
        tape: &mut Tape<D>,
        layer_ids: &[usize],
        n_experts: usize,
        hidden: usize,
        delta_inter: usize,
        seed: u64,
    ) -> Result<Self> {
        if delta_inter == 0 || !delta_inter.is_multiple_of(MXFP4_BLOCK_ELEMS) {
            bail!("WideExpertBranch delta_inter ({delta_inter}) must be > 0 and a multiple of 32");
        }
        let mut rng = ChaCha20Rng::seed_from_u64(seed);
        let zeros_down = vec![0.0f64; hidden * delta_inter];
        let zeros_b = vec![0.0f64; delta_inter];
        let mut layers = BTreeMap::new();
        for &il in layer_ids {
            let mut w_gate = Vec::with_capacity(n_experts);
            let mut w_up = Vec::with_capacity(n_experts);
            let mut w_down = Vec::with_capacity(n_experts);
            let mut b_gate = Vec::with_capacity(n_experts);
            let mut b_up = Vec::with_capacity(n_experts);
            for e in 0..n_experts {
                let g_init = rand_kaiming(delta_inter * hidden, hidden, &mut rng);
                let u_init = rand_kaiming(delta_inter * hidden, hidden, &mut rng);
                w_gate.push(
                    tape.param(&format!("blk.{il}.wide_e{e}.w_gate"), &[delta_inter, hidden], DType::F32, &g_init)
                        .map_err(|err| anyhow!("alloc wide w_gate {il}/{e}: {err}"))?,
                );
                w_up.push(
                    tape.param(&format!("blk.{il}.wide_e{e}.w_up"), &[delta_inter, hidden], DType::F32, &u_init)
                        .map_err(|err| anyhow!("alloc wide w_up {il}/{e}: {err}"))?,
                );
                w_down.push(
                    tape.param(&format!("blk.{il}.wide_e{e}.w_down"), &[hidden, delta_inter], DType::F32, &zeros_down)
                        .map_err(|err| anyhow!("alloc wide w_down {il}/{e}: {err}"))?,
                );
                b_gate.push(
                    tape.param(&format!("blk.{il}.wide_e{e}.b_gate"), &[delta_inter], DType::F32, &zeros_b)
                        .map_err(|err| anyhow!("alloc wide b_gate {il}/{e}: {err}"))?,
                );
                b_up.push(
                    tape.param(&format!("blk.{il}.wide_e{e}.b_up"), &[delta_inter], DType::F32, &zeros_b)
                        .map_err(|err| anyhow!("alloc wide b_up {il}/{e}: {err}"))?,
                );
            }
            layers.insert(
                il,
                WideExpertLayer {
                    layer: il,
                    n_experts,
                    delta_inter,
                    w_gate,
                    w_up,
                    w_down,
                    b_gate,
                    b_up,
                },
            );
        }
        Ok(Self { delta_inter, layers })
    }

    pub fn params(&self) -> Vec<Tensor> {
        let mut out = Vec::new();
        for l in self.layers.values() {
            out.extend(l.w_gate.iter().cloned());
            out.extend(l.w_up.iter().cloned());
            out.extend(l.w_down.iter().cloned());
            out.extend(l.b_gate.iter().cloned());
            out.extend(l.b_up.iter().cloned());
        }
        out
    }

    /// Pack one trained `WideExpertLayer` into block-32 MXFP4 bytes and biases ready to
    /// concatenate onto a frozen `base_inter` `GptOssLayer` (`gate [E, delta, H]`,
    /// `up [E, delta, H]`, `down [E, H, delta]`, `b_gate [E, delta]`, `b_up [E, delta]`).
    pub fn pack_layer_mxfp4<D: Device + 'static>(
        &self,
        tape: &Tape<D>,
        il: usize,
    ) -> Result<(Vec<u8>, Vec<u8>, Vec<u8>, Vec<f32>, Vec<f32>)> {
        let l = self
            .layers
            .get(&il)
            .ok_or_else(|| anyhow!("WideExpertBranch: layer {il} not present"))?;
        let mut g_bytes = Vec::new();
        let mut u_bytes = Vec::new();
        let mut d_bytes = Vec::new();
        let mut bg = Vec::new();
        let mut bu = Vec::new();
        for e in 0..l.n_experts {
            let gv: Vec<f32> = tape.read(&l.w_gate[e]).map_err(|err| anyhow!("{err}"))?.into_iter().map(|v| v as f32).collect();
            let uv: Vec<f32> = tape.read(&l.w_up[e]).map_err(|err| anyhow!("{err}"))?.into_iter().map(|v| v as f32).collect();
            let dv: Vec<f32> = tape.read(&l.w_down[e]).map_err(|err| anyhow!("{err}"))?.into_iter().map(|v| v as f32).collect();
            let bgv: Vec<f32> = tape.read(&l.b_gate[e]).map_err(|err| anyhow!("{err}"))?.into_iter().map(|v| v as f32).collect();
            let buv: Vec<f32> = tape.read(&l.b_up[e]).map_err(|err| anyhow!("{err}"))?.into_iter().map(|v| v as f32).collect();
            g_bytes.extend_from_slice(&pack_mxfp4(&gv)?);
            u_bytes.extend_from_slice(&pack_mxfp4(&uv)?);
            d_bytes.extend_from_slice(&pack_mxfp4(&dv)?);
            bg.extend_from_slice(&bgv);
            bu.extend_from_slice(&buv);
        }
        Ok((g_bytes, u_bytes, d_bytes, bg, bu))
    }
}

/// Save `AttnOutputLora` and/or `WideExpertBranch` tensors into one safetensors checkpoint file.
pub fn save_adapters_safetensors<D: Device + 'static>(
    tape: &Tape<D>,
    lora: Option<&AttnOutputLora>,
    wide: Option<&WideExpertBranch>,
    path: &Path,
) -> Result<()> {
    let mut owned: Vec<(String, Vec<usize>, Vec<u8>)> = Vec::new();
    let mut push_t = |name: String, t: &Tensor| -> Result<()> {
        let vals = tape.read(t).map_err(|e| anyhow!("read {name}: {e}"))?;
        let mut bytes = Vec::with_capacity(vals.len() * 4);
        for v in vals {
            bytes.extend_from_slice(&(v as f32).to_le_bytes());
        }
        owned.push((name, t.shape.clone(), bytes));
        Ok(())
    };
    if let Some(la) = lora {
        for (&il, l) in &la.layers {
            push_t(format!("blk.{il}.attn_output.lora_a"), &l.a)?;
            push_t(format!("blk.{il}.attn_output.lora_b"), &l.b)?;
        }
    }
    if let Some(wb) = wide {
        for (&il, l) in &wb.layers {
            for e in 0..l.n_experts {
                push_t(format!("blk.{il}.wide_e{e}.w_gate"), &l.w_gate[e])?;
                push_t(format!("blk.{il}.wide_e{e}.w_up"), &l.w_up[e])?;
                push_t(format!("blk.{il}.wide_e{e}.w_down"), &l.w_down[e])?;
                push_t(format!("blk.{il}.wide_e{e}.b_gate"), &l.b_gate[e])?;
                push_t(format!("blk.{il}.wide_e{e}.b_up"), &l.b_up[e])?;
            }
        }
    }
    let views: Vec<(String, TensorView<'_>)> = owned
        .iter()
        .map(|(n, shp, b)| (n.clone(), TensorView::new(Dtype::F32, shp.clone(), b).unwrap()))
        .collect();
    let mut meta = HashMap::new();
    if let Some(la) = lora {
        meta.insert("lora_rank".to_string(), la.rank.to_string());
        meta.insert("lora_alpha".to_string(), format!("{}", la.alpha));
    }
    if let Some(wb) = wide {
        meta.insert("wide_delta_inter".to_string(), wb.delta_inter.to_string());
    }
    let raw = safetensors::serialize(views, Some(meta))
        .map_err(|e| anyhow!("serialize adapters: {e}"))?;
    if let Some(p) = path.parent() {
        fs::create_dir_all(p).with_context(|| format!("mkdir {}", p.display()))?;
    }
    let tmp = path.with_extension("safetensors.tmp");
    fs::write(&tmp, raw).with_context(|| format!("write {}", tmp.display()))?;
    fs::rename(&tmp, path).with_context(|| format!("rename {}", path.display()))?;
    Ok(())
}

/// Load `AttnOutputLora` and/or `WideExpertBranch` tensors back onto `tape` from a saved safetensors file.
pub fn load_adapters_safetensors<D: Device + 'static>(
    tape: &mut Tape<D>,
    lora: Option<&AttnOutputLora>,
    wide: Option<&WideExpertBranch>,
    path: &Path,
) -> Result<()> {
    let raw = fs::read(path).with_context(|| format!("read {}", path.display()))?;
    let st = SafeTensors::deserialize(&raw).map_err(|e| anyhow!("parse {}: {e}", path.display()))?;
    let mut load_one = |name: &str, t: &Tensor| -> Result<()> {
        let view = st.tensor(name).map_err(|e| anyhow!("missing {name} in {}: {e}", path.display()))?;
        if view.shape() != t.shape.as_slice() {
            bail!("adapter {name}: shape {:?} != expected {:?}", view.shape(), t.shape);
        }
        if view.dtype() != Dtype::F32 {
            bail!("adapter {name}: expected F32, got {:?}", view.dtype());
        }
        let vals: Vec<f64> = view
            .data()
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]) as f64)
            .collect();
        tape.dev.upload(t, &vals).map_err(|e| anyhow!("upload {name}: {e}"))?;
        Ok(())
    };
    if let Some(la) = lora {
        for (&il, l) in &la.layers {
            load_one(&format!("blk.{il}.attn_output.lora_a"), &l.a)?;
            load_one(&format!("blk.{il}.attn_output.lora_b"), &l.b)?;
        }
    }
    if let Some(wb) = wide {
        for (&il, l) in &wb.layers {
            for e in 0..l.n_experts {
                load_one(&format!("blk.{il}.wide_e{e}.w_gate"), &l.w_gate[e])?;
                load_one(&format!("blk.{il}.wide_e{e}.w_up"), &l.w_up[e])?;
                load_one(&format!("blk.{il}.wide_e{e}.w_down"), &l.w_down[e])?;
                load_one(&format!("blk.{il}.wide_e{e}.b_gate"), &l.b_gate[e])?;
                load_one(&format!("blk.{il}.wide_e{e}.b_up"), &l.b_up[e])?;
            }
        }
    }
    Ok(())
}

/// Top-K expert routing per token row (descending by logit, deterministic tie-break by smaller expert id).
pub(crate) fn select_topk(logits: &[f64], t_len: usize, ne: usize, top_k: usize) -> (Vec<u32>, Vec<u32>, Vec<u32>) {
    let mut exp_ids = Vec::with_capacity(t_len * top_k);
    let mut flat_ids = Vec::with_capacity(t_len * top_k);
    let mut tok_ids = Vec::with_capacity(t_len * top_k);
    let mut idx: Vec<usize> = (0..ne).collect();
    for t in 0..t_len {
        let row = &logits[t * ne..(t + 1) * ne];
        idx.sort_by(|&a, &b| row[b].total_cmp(&row[a]).then_with(|| a.cmp(&b)));
        for &e in &idx[..top_k] {
            exp_ids.push(e as u32);
            flat_ids.push((t * ne + e) as u32);
            tok_ids.push(t as u32);
        }
    }
    (exp_ids, flat_ids, tok_ids)
}

/// Core adapted layer forward returning `crate::core::Result<Tensor>` so it composes
/// directly inside `Tape::checkpoint` closures (HIGH-1: O(1 layer) step VRAM with LoRA & WideExpertBranch).
#[allow(clippy::too_many_arguments)]
pub fn forward_layer_adapted_core<D: Device + 'static>(
    layer: &GptOssLayer,
    tape: &mut Tape<D>,
    x: &Tensor,
    cos_sin: &Tensor,
    cfg: &GptOssConfig,
    ctrl: Option<&LayerCtrl>,
    states: Option<&Tensor>,
    lora_layer: Option<(&Tensor, &Tensor, f64)>,
    wide: Option<&WideExpertLayer>,
) -> crate::core::Result<Tensor> {
    if lora_layer.is_none() && wide.is_none() {
        return layer.forward(tape, x, cos_sin, cfg, ctrl, states);
    }

    let t_len = x.shape[0];
    let (h, inter, nh, nkv, hd, ne, topk) = (
        cfg.hidden,
        cfg.moe_inter(),
        cfg.n_heads,
        cfg.n_kv_heads,
        cfg.head_dim,
        cfg.n_experts,
        cfg.top_k,
    );
    let rep = nh / nkv;

    let rms_c = |tp: &mut Tape<D>, inp: &Tensor, w: &Tensor| -> crate::core::Result<Tensor> {
        let xn = tp.op(Op::RmsNorm { eps: cfg.rms_eps }, &[inp])?;
        tp.op(Op::Mul, &[&xn, w])
    };
    let lin_c = |tp: &mut Tape<D>, inp: &Tensor, w: &Tensor, b: &Tensor| -> crate::core::Result<Tensor> {
        let mm = tp.op(Op::Matmul { ta: false, tb: true }, &[inp, w])?;
        tp.op(Op::Add, &[&mm, b])
    };

    // 1. Optional loop controllers for Q, K, V inputs
    let (xq, xk, xv, msg_ffn) = if let (Some(lc), Some(st)) = (ctrl, states) {
        let msgs = LoopCtrls::messages_layer(tape, lc, st)?;
        let q_in = LoopCtrls::control_layer(tape, lc, x, &msgs[0], 0)?;
        let k_in = LoopCtrls::control_layer(tape, lc, x, &msgs[1], 1)?;
        let v_in = LoopCtrls::control_layer(tape, lc, x, &msgs[2], 2)?;
        (q_in, k_in, v_in, Some(msgs[3].clone()))
    } else {
        (x.clone(), x.clone(), x.clone(), None)
    };

    // 2. Attention
    let nq = rms_c(tape, &xq, &layer.attn_norm)?;
    let nk = if ctrl.is_some() { rms_c(tape, &xk, &layer.attn_norm)? } else { nq.clone() };
    let nv = if ctrl.is_some() { rms_c(tape, &xv, &layer.attn_norm)? } else { nq.clone() };
    let q_lin = lin_c(tape, &nq, &layer.wq, &layer.bq)?;
    let k_lin = lin_c(tape, &nk, &layer.wk, &layer.bk)?;
    let v_lin = lin_c(tape, &nv, &layer.wv, &layer.bv)?;
    let q3 = tape.op(Op::Reshape { shape: Rc::from(vec![t_len, nh, hd]) }, &[&q_lin])?;
    let k3 = tape.op(Op::Reshape { shape: Rc::from(vec![t_len, nkv, hd]) }, &[&k_lin])?;
    let v3 = tape.op(Op::Reshape { shape: Rc::from(vec![t_len, nkv, hd]) }, &[&v_lin])?;

    let (q_htd, k_khtd) = prepare_qk_htd(tape, &q3, &k3, cos_sin, cfg, layer.swa, 0)?;
    let v_khtd = tape.op(Op::Permute { perm: Rc::from(vec![1, 0, 2]) }, &[&v3])?;
    let q_flat = tape.op(Op::Reshape { shape: Rc::from(vec![nh, t_len * hd]) }, &[&q_htd])?;
    let k_flat = tape.op(Op::Reshape { shape: Rc::from(vec![nkv, t_len * hd]) }, &[&k_khtd])?;
    let v_flat = tape.op(Op::Reshape { shape: Rc::from(vec![nkv, t_len * hd]) }, &[&v_khtd])?;
    let sinks_col = tape.op(Op::Reshape { shape: Rc::from(vec![nh, 1]) }, &[&layer.sinks])?;
    let scale = 1.0 / (hd as f64).sqrt();
    let kind = if layer.swa {
        MaskKind::Sliding { window: cfg.swa_window, offset: 0 }
    } else {
        MaskKind::Causal { offset: 0 }
    };
    let mut ctx_acc: Option<Tensor> = None;
    for g in 0..nkv {
        let q_ids: Rc<[u32]> = Rc::from(((g * rep) as u32..((g + 1) * rep) as u32).collect::<Vec<_>>());
        let kv_ids: Rc<[u32]> = Rc::from(vec![g as u32; rep]);
        let q_rows = tape.op(Op::GetRows { ids: q_ids.clone() }, &[&q_flat])?;
        let k_rows = tape.op(Op::GetRows { ids: kv_ids.clone() }, &[&k_flat])?;
        let v_rows = tape.op(Op::GetRows { ids: kv_ids }, &[&v_flat])?;
        let s_rows = tape.op(Op::GetRows { ids: q_ids }, &[&sinks_col])?;
        let q_g = tape.op(Op::Reshape { shape: Rc::from(vec![rep, t_len, hd]) }, &[&q_rows])?;
        let k_g = tape.op(Op::Reshape { shape: Rc::from(vec![rep, t_len, hd]) }, &[&k_rows])?;
        let v_g = tape.op(Op::Reshape { shape: Rc::from(vec![rep, t_len, hd]) }, &[&v_rows])?;
        let s_g = tape.op(Op::Reshape { shape: Rc::from(vec![rep]) }, &[&s_rows])?;
        let k_mask = kind.clone();
        let chunk = tape.checkpoint(&[q_g, k_g, v_g, s_g], move |tp, i| {
            let raw_s = tp.op(Op::Bmm { ta: false, tb: true }, &[&i[0], &i[1]])?;
            let scaled_s = tp.op(Op::Scale(scale), &[&raw_s])?;
            let masked_s = tp.op(Op::Mask { kind: k_mask.clone() }, &[&scaled_s])?;
            let probs = tp.op(Op::SoftmaxSink, &[&masked_s, &i[3]])?;
            let ctx_htd = tp.op(Op::Bmm { ta: false, tb: false }, &[&probs, &i[2]])?;
            let ctx_thd = tp.op(Op::Permute { perm: Rc::from(vec![1, 0, 2]) }, &[&ctx_htd])?;
            Ok(vec![tp.op(Op::Reshape { shape: Rc::from(vec![t_len, rep * hd]) }, &[&ctx_thd])?])
        })?;
        ctx_acc = Some(match ctx_acc {
            None => chunk[0].clone(),
            Some(prev) => tape.op(Op::Concat, &[&prev, &chunk[0]])?,
        });
    }
    let ctx = ctx_acc.expect("nkv >= 1");
    let mut attn_out = lin_c(tape, &ctx, &layer.wo, &layer.bo)?;
    if let Some((la, lb, lscale)) = lora_layer {
        let z = tape.op(Op::Matmul { ta: false, tb: true }, &[&ctx, la])?;
        let d = tape.op(Op::Matmul { ta: false, tb: true }, &[&z, lb])?;
        let scaled = tape.op(Op::Scale(lscale), &[&d])?;
        attn_out = tape.op(Op::Add, &[&attn_out, &scaled])?;
    }
    let h_mid = tape.op(Op::Add, &[x, &attn_out])?;

    // 3. FFN loop controller
    let f_in = if let (Some(lc), Some(mf)) = (ctrl, msg_ffn.as_ref()) {
        LoopCtrls::control_layer(tape, lc, &h_mid, mf, 3)?
    } else {
        h_mid.clone()
    };
    let nf = rms_c(tape, &f_in, &layer.post_norm)?;

    // 4. Routed MoE: frozen MXFP4 base + optional trainable wide SwiGLU channels
    let r_logits = lin_c(tape, &nf, &layer.router, &layer.router_b)?;
    let r_vals = tape.read(&r_logits)?;
    let (exp_ids, flat_ids, tok_ids) = select_topk(&r_vals, t_len, ne, topk);
    let exp_rc: Rc<[u32]> = Rc::from(exp_ids.clone());
    let tok_rc: Rc<[u32]> = Rc::from(tok_ids.clone());

    let r_flat = tape.op(Op::Reshape { shape: Rc::from(vec![t_len * ne, 1]) }, &[&r_logits])?;
    let r_top = tape.op(Op::GetRows { ids: Rc::from(flat_ids) }, &[&r_flat])?;
    let r_tk = tape.op(Op::Reshape { shape: Rc::from(vec![t_len, topk]) }, &[&r_top])?;
    let w_tk = tape.op(Op::SoftmaxSink, &[&r_tk])?;
    let w_flat = tape.op(Op::Reshape { shape: Rc::from(vec![t_len * topk, 1]) }, &[&w_tk])?;
    let w_scale = tape.op(Op::Reshape { shape: Rc::from(vec![t_len * topk, 1, 1]) }, &[&w_tk])?;

    let x_exp = tape.op(Op::GetRows { ids: tok_rc.clone() }, &[&nf])?;
    let g_mm = tape.op(Op::GroupedMatmulMxfp4 { ids: exp_rc.clone(), e: ne, n: inter, k: h }, &[&x_exp, &layer.exp_gate])?;
    let gb = tape.op(Op::GetRows { ids: exp_rc.clone() }, &[&layer.exp_b_gate])?;
    let g_pre = tape.op(Op::Add, &[&g_mm, &gb])?;

    let u_mm = tape.op(Op::GroupedMatmulMxfp4 { ids: exp_rc.clone(), e: ne, n: inter, k: h }, &[&x_exp, &layer.exp_up])?;
    let ub = tape.op(Op::GetRows { ids: exp_rc.clone() }, &[&layer.exp_b_up])?;
    let u_pre = tape.op(Op::Add, &[&u_mm, &ub])?;

    let act = tape.op(
        Op::ClampSwiGlu { gate_max: cfg.gate_max, up_lim: cfg.up_lim, alpha: cfg.swiglu_alpha },
        &[&g_pre, &u_pre],
    )?;
    let d_mm = tape.op(Op::GroupedMatmulMxfp4 { ids: exp_rc.clone(), e: ne, n: h, k: inter }, &[&act, &layer.exp_down])?;
    let db = tape.op(Op::GetRows { ids: exp_rc }, &[&layer.exp_b_down])?;
    let d_out = tape.op(Op::Add, &[&d_mm, &db])?;

    let d_3 = tape.op(Op::Reshape { shape: Rc::from(vec![t_len * topk, 1, h]) }, &[&d_out])?;
    let w_d3 = tape.op(Op::Bmm { ta: false, tb: false }, &[&w_scale, &d_3])?;
    let w_d = tape.op(Op::Reshape { shape: Rc::from(vec![t_len * topk, h]) }, &[&w_d3])?;

    let mut out = tape.op(Op::ScatterAdd { ids: tok_rc }, &[&h_mid, &w_d])?;

    if let Some(wb) = wide {
        let mut by_exp: Vec<Vec<(u32, u32)>> = vec![Vec::new(); ne];
        for (slot, (&e, &t)) in exp_ids.iter().zip(&tok_ids).enumerate() {
            by_exp[e as usize].push((t, slot as u32));
        }
        for (e, pairs) in by_exp.iter().enumerate() {
            if pairs.is_empty() {
                continue;
            }
            let n_e = pairs.len();
            let e_toks: Rc<[u32]> = Rc::from(pairs.iter().map(|&(t, _)| t).collect::<Vec<_>>());
            let e_slots: Rc<[u32]> = Rc::from(pairs.iter().map(|&(_, s)| s).collect::<Vec<_>>());
            let xe = tape.op(Op::GetRows { ids: e_toks.clone() }, &[&nf])?;
            let ge = lin_c(tape, &xe, &wb.w_gate[e], &wb.b_gate[e])?;
            let ue = lin_c(tape, &xe, &wb.w_up[e], &wb.b_up[e])?;
            let ae = tape.op(
                Op::ClampSwiGlu { gate_max: cfg.gate_max, up_lim: cfg.up_lim, alpha: cfg.swiglu_alpha },
                &[&ge, &ue],
            )?;
            let de = tape.op(Op::Matmul { ta: false, tb: true }, &[&ae, &wb.w_down[e]])?;
            let we_col = tape.op(Op::GetRows { ids: e_slots }, &[&w_flat])?;
            let we_3 = tape.op(Op::Reshape { shape: Rc::from(vec![n_e, 1, 1]) }, &[&we_col])?;
            let de_3 = tape.op(Op::Reshape { shape: Rc::from(vec![n_e, 1, h]) }, &[&de])?;
            let wde_3 = tape.op(Op::Bmm { ta: false, tb: false }, &[&we_3, &de_3])?;
            let wde = tape.op(Op::Reshape { shape: Rc::from(vec![n_e, h]) }, &[&wde_3])?;
            out = tape.op(Op::ScatterAdd { ids: e_toks }, &[&out, &wde])?;
        }
    }

    Ok(out)
}

/// Forward one `GptOssLayer` with optional `LoopCtrls`, `AttnOutputLora`, and `WideExpertBranch`.
#[allow(clippy::too_many_arguments)]
pub fn forward_layer_adapted<D: Device + 'static>(
    layer: &GptOssLayer,
    tape: &mut Tape<D>,
    x: &Tensor,
    cos_sin: &Tensor,
    cfg: &GptOssConfig,
    ctrl: Option<&LayerCtrl>,
    states: Option<&Tensor>,
    lora: Option<&AttnOutputLora>,
    wide: Option<&WideExpertLayer>,
) -> Result<Tensor> {
    let lora_layer = lora.and_then(|la| la.layers.get(&layer.il).map(|l| (&l.a, &l.b, la.scale())));
    forward_layer_adapted_core(layer, tape, x, cos_sin, cfg, ctrl, states, lora_layer, wide)
        .map_err(|e| anyhow!("layer {} adapted forward: {e}", layer.il))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cpu::CpuDevice;
    use crate::gpt_oss::config::yarn_cos_sin;

    fn make_raw_experts(cfg: &GptOssConfig, seed: u64) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
        let mut rng = ChaCha20Rng::seed_from_u64(seed);
        let (h, inter, ne) = (cfg.hidden, cfg.moe_inter(), cfg.n_experts);
        let mut mk = |e: usize, rows: usize, cols: usize| -> Vec<u8> {
            let nb = e * rows * (cols / 32);
            let mut out = vec![0u8; nb * MXFP4_BLOCK_BYTES];
            for b in 0..nb {
                let base = b * MXFP4_BLOCK_BYTES;
                out[base] = 123;
                for j in 0..16 {
                    out[base + 1 + j] = (rng.next_u32() & 0xff) as u8;
                }
            }
            out
        };
        (mk(ne, inter, h), mk(ne, inter, h), mk(ne, h, inter))
    }

    fn build_tiny_with_raw<D: Device + 'static>(
        cfg: &GptOssConfig,
        tape: &mut Tape<D>,
        seed: u64,
    ) -> (GptOssBody, HashMap<usize, (Vec<u8>, Vec<u8>, Vec<u8>)>) {
        let mut rng = ChaCha20Rng::seed_from_u64(seed);
        let (h, inter, nh, nkv, hd, ne) = (
            cfg.hidden,
            cfg.moe_inter(),
            cfg.n_heads,
            cfg.n_kv_heads,
            cfg.head_dim,
            cfg.n_experts,
        );
        let mut rf = |n: usize, scale: f64| -> Vec<f64> {
            (0..n)
                .map(|_| {
                    let u = ((rng.next_u64() >> 11) as f64) / ((1u64 << 53) as f64);
                    (u * 2.0 - 1.0) * scale
                })
                .collect()
        };
        let ones = vec![1.0f64; h];
        let emb_v = rf(cfg.vocab * h, 0.2);
        let embed = Some(tape.leaf("emb", &[cfg.vocab, h], DType::F32, &emb_v, Life::Persistent, false).unwrap());
        let mut layers = HashMap::new();
        let mut raw_map = HashMap::new();
        for il in 0..cfg.n_layers {
            let sc = 0.2 / (h as f64).sqrt();
            let (eg, eu, ed) = make_raw_experts(cfg, seed + 100 + il as u64);
            let wq = rf(nh * hd * h, sc);
            let wk = rf(nkv * hd * h, sc);
            let wv = rf(nkv * hd * h, sc);
            let wo = rf(h * nh * hd, sc);
            let bq = rf(nh * hd, 0.02);
            let bk = rf(nkv * hd, 0.02);
            let bv = rf(nkv * hd, 0.02);
            let bo = rf(h, 0.02);
            let sk = rf(nh, 0.5);
            let rt = rf(ne * h, sc);
            let rb = rf(ne, 0.05);
            let ebg = rf(ne * inter, 0.02);
            let ebu = rf(ne * inter, 0.02);
            let ebd = rf(ne * h, 0.02);
            layers.insert(
                il,
                GptOssLayer {
                    il,
                    swa: cfg.is_swa(il),
                    attn_norm: tape.leaf(&format!("l{il}.an"), &[h], DType::F32, &ones, Life::Persistent, false).unwrap(),
                    post_norm: tape.leaf(&format!("l{il}.pn"), &[h], DType::F32, &ones, Life::Persistent, false).unwrap(),
                    wq: tape.leaf(&format!("l{il}.wq"), &[nh * hd, h], DType::F32, &wq, Life::Persistent, false).unwrap(),
                    wk: tape.leaf(&format!("l{il}.wk"), &[nkv * hd, h], DType::F32, &wk, Life::Persistent, false).unwrap(),
                    wv: tape.leaf(&format!("l{il}.wv"), &[nkv * hd, h], DType::F32, &wv, Life::Persistent, false).unwrap(),
                    wo: tape.leaf(&format!("l{il}.wo"), &[h, nh * hd], DType::F32, &wo, Life::Persistent, false).unwrap(),
                    bq: tape.leaf(&format!("l{il}.bq"), &[nh * hd], DType::F32, &bq, Life::Persistent, false).unwrap(),
                    bk: tape.leaf(&format!("l{il}.bk"), &[nkv * hd], DType::F32, &bk, Life::Persistent, false).unwrap(),
                    bv: tape.leaf(&format!("l{il}.bv"), &[nkv * hd], DType::F32, &bv, Life::Persistent, false).unwrap(),
                    bo: tape.leaf(&format!("l{il}.bo"), &[h], DType::F32, &bo, Life::Persistent, false).unwrap(),
                    sinks: tape.leaf(&format!("l{il}.sk"), &[nh], DType::F32, &sk, Life::Persistent, false).unwrap(),
                    router: tape.leaf(&format!("l{il}.rt"), &[ne, h], DType::F32, &rt, Life::Persistent, false).unwrap(),
                    router_b: tape.leaf(&format!("l{il}.rb"), &[ne], DType::F32, &rb, Life::Persistent, false).unwrap(),
                    exp_gate: tape.leaf_bytes(&format!("l{il}.eg"), &eg, Life::Persistent).unwrap(),
                    exp_up: tape.leaf_bytes(&format!("l{il}.eu"), &eu, Life::Persistent).unwrap(),
                    exp_down: tape.leaf_bytes(&format!("l{il}.ed"), &ed, Life::Persistent).unwrap(),
                    exp_b_gate: tape.leaf(&format!("l{il}.ebg"), &[ne, inter], DType::F32, &ebg, Life::Persistent, false).unwrap(),
                    exp_b_up: tape.leaf(&format!("l{il}.ebu"), &[ne, inter], DType::F32, &ebu, Life::Persistent, false).unwrap(),
                    exp_b_down: tape.leaf(&format!("l{il}.ebd"), &[ne, h], DType::F32, &ebd, Life::Persistent, false).unwrap(),
                },
            );
            raw_map.insert(il, (eg, eu, ed));
        }
        let out_norm = Some(tape.leaf("on", &[h], DType::F32, &ones, Life::Persistent, false).unwrap());
        let hd_v = rf(cfg.vocab * h, 0.2 / (h as f64).sqrt());
        let lm_head = Some(tape.leaf("hd", &[cfg.vocab, h], DType::F32, &hd_v, Life::Persistent, false).unwrap());
        (
            GptOssBody {
                cfg: cfg.clone(),
                lo: 0,
                hi: cfg.n_layers,
                embed,
                layers,
                out_norm,
                lm_head,
            },
            raw_map,
        )
    }

    #[test]
    fn depth_fold_keep_preserves_swa_cadence() {
        assert_eq!(DEPTH_FOLD_12L_KEEP.len(), 12);
        validate_layer_map(&DEPTH_FOLD_12L_KEEP, 24).unwrap();
        assert_eq!(DEPTH_FOLD_WIDE_INTER % 32, 0);
        // Breaking SWA parity must fail closed
        assert!(validate_layer_map(&[0, 2], 24).is_err());
        assert!(validate_layer_map(&[0, 1, 24], 24).is_err());
    }

    #[test]
    fn zero_init_widening_i32_to_i64_is_bit_exact_at_step_zero() {
        let cfg = GptOssConfig {
            n_layers: 4,
            ..GptOssConfig::tiny()
        };
        let mut tape = Tape::new(CpuDevice::<f32>::new());
        let (body32, raw_map) = build_tiny_with_raw(&cfg, &mut tape, 42);
        let body64 = widen_body_zero(&body32, &raw_map, &mut tape, 64).unwrap();
        assert_eq!(body32.cfg.moe_inter(), 32);
        assert_eq!(body64.cfg.moe_inter(), 64);

        let ids = vec![3u32, 11, 7, 19, 25, 2];
        let run_logits = |b: &GptOssBody, tp: &mut Tape<CpuDevice<f32>>| -> Vec<f64> {
            let pre = b.forward_prelude(tp, &ids, 0).unwrap();
            let pre_f64: Vec<f64> = pre.iter().map(|&v| v as f64).collect();
            let p_t = tp.input("p", &[ids.len(), b.cfg.hidden], DType::F32, &pre_f64).unwrap();
            let fins = b.forward_from_prelude(tp, &p_t, 0, 0, 1, None, false, true).unwrap();
            let head = b.lm_head.as_ref().unwrap();
            let logits = tp.op(Op::Matmul { ta: false, tb: true }, &[&fins[0].1, head]).unwrap();
            let vals = tp.read(&logits).unwrap();
            tp.end_step().unwrap();
            vals
        };

        let l32 = run_logits(&body32, &mut tape);
        let l64 = run_logits(&body64, &mut tape);
        assert_eq!(l32.len(), l64.len());
        let max_diff = l32.iter().zip(&l64).map(|(a, b)| (a - b).abs()).fold(0.0f64, f64::max);
        assert_eq!(
            max_diff, 0.0,
            "zero-init widening I: 32 -> 64 must produce bit-exact step-0 logits (got max_diff={max_diff})"
        );
    }

    #[test]
    fn adapted_layer_step_zero_identity_grads_and_safetensors_roundtrip() {
        let cfg = GptOssConfig {
            n_layers: 2,
            ..GptOssConfig::tiny()
        };
        let mut tape = Tape::new(CpuDevice::<f32>::new());
        let (body, _) = build_tiny_with_raw(&cfg, &mut tape, 99);
        let lora = AttnOutputLora::init_zero(&mut tape, &[0, 1], cfg.hidden, cfg.n_heads * cfg.head_dim, 4, 8.0, 11).unwrap();
        let wide = WideExpertBranch::init_zero(&mut tape, &[0, 1], cfg.n_experts, cfg.hidden, 32, 22).unwrap();

        let ids = vec![2u32, 8, 15, 4];
        let cs_vals = yarn_cos_sin(ids.len(), &cfg);
        let emb = body.embed.as_ref().unwrap();

        // Step-0 identity: adapted layer with zero-init LoRA + WideExpertBranch == bare layer
        let x0 = tape.op(Op::GetRows { ids: Rc::from(ids.clone()) }, &[emb]).unwrap();
        let cs = tape.input("cs", &[ids.len(), cfg.head_dim], DType::F32, &cs_vals).unwrap();
        let bare = body.layers[&0].forward(&mut tape, &x0, &cs, &cfg, None, None).unwrap();
        let adapted = forward_layer_adapted(
            &body.layers[&0],
            &mut tape,
            &x0,
            &cs,
            &cfg,
            None,
            None,
            Some(&lora),
            Some(&wide.layers[&0]),
        )
        .unwrap();
        let vb = tape.read(&bare).unwrap();
        let va = tape.read(&adapted).unwrap();
        let max_d = vb.iter().zip(&va).map(|(a, b)| (a - b).abs()).fold(0.0f64, f64::max);
        assert!(max_d < 1e-6, "zero-init adapted layer must match bare layer (max_d={max_d})");

        // Backward reaches both AttnOutputLora::b and WideExpertBranch::w_down on step 1
        let seed = vec![1.0 / (va.len() as f64); va.len()];
        tape.backward(&adapted, Some(&seed)).unwrap();
        let db_lora = tape.read(&tape.grad(&lora.layers[&0].b).unwrap()).unwrap();
        assert!(db_lora.iter().map(|v| v.abs()).sum::<f64>() > 1e-6, "lora_b grad must be non-zero");
        let dw_down_sum: f64 = wide.layers[&0]
            .w_down
            .iter()
            .filter_map(|t| tape.grad(t))
            .map(|g| tape.read(&g).unwrap().iter().map(|v| v.abs()).sum::<f64>())
            .sum();
        assert!(dw_down_sum > 1e-6, "wide w_down grad must be non-zero");
        tape.end_step().unwrap();

        // Safetensors save & reload roundtrip
        let tmp = tempfile::tempdir().unwrap();
        let p = tmp.path().join("adapters.safetensors");
        save_adapters_safetensors(&tape, Some(&lora), Some(&wide), &p).unwrap();
        load_adapters_safetensors(&mut tape, Some(&lora), Some(&wide), &p).unwrap();

        // Pack WideExpertLayer into MXFP4 bytes cleanly
        let (gb, ub, db, bg, bu) = wide.pack_layer_mxfp4(&tape, 0).unwrap();
        assert_eq!(gb.len(), cfg.n_experts * 32 * (cfg.hidden / 32) * MXFP4_BLOCK_BYTES);
        assert_eq!(ub.len(), gb.len());
        assert_eq!(db.len(), cfg.n_experts * cfg.hidden * (32 / 32) * MXFP4_BLOCK_BYTES);
        assert_eq!(bg.len(), cfg.n_experts * 32);
        assert_eq!(bu.len(), cfg.n_experts * 32);
    }
}
