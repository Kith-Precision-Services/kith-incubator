// SPDX-License-Identifier: Apache-2.0
//! Pure-Rust Branch-Train-MiX (BTX) MoE Upcycler (`glimmer-btx-upcycle`) for Muse Glimmer 1.5.
//!
//! Architecture & Shared-Core Law:
//! 1. Starts from a SHA-verified **Shared-Core Loop Trunk** (`--trunk-dir`, where `L32..51` `ffn+o`
//!    already absorbed the Shared-Core Loop sit for strength, confidence, and clarity of thought).
//! 2. Takes `N >= 2` (`default N = 3`) domain FFN expert branches (`--expert-dir`, each trained
//!    from `--trunk-dir` with `--targets ffn` so attention & `o_proj` remain 100% coordinate-aligned).
//! 3. Mechanically verifies bit-level identity of every shared norm and attention projection
//!    (`q_proj`, `k_proj`, `v_proj`, `gate_proj`, `o_proj`) across `--trunk-dir` and all `--expert-dir`s
//!    before touching a single router parameter.
//! 4. Trains a clean `[N, hidden_size]` `f32` Top-`k` (`default k = 2`) softmax router
//!    (`mlp.gate.weight` / `ffn_gate_inp`) per MoE layer `l in moe_start..=moe_end` on cached
//!    boundary hidden states (`--hidden-cache`), combining:
//!    - Supervised next-token CE + Shared-Core Loop Trunk KL anchor (`--kl-beta`),
//!    - Switch/Mixtral load-balancing auxiliary loss (`--aux-loss-alpha`),
//!    - Router logit z-loss (`--z-loss-alpha`) for crisp, non-collapsing dispatch.
//! 5. Exports a disk-conscious sharded HF BF16+F32 BTX MoE checkpoint (hardlinking untouched prefix
//!    shards `L0..moe_start-1`, `embed_tokens`, `lm_head`, and writing stacked `[N, out_dim, in_dim]`
//!    BF16 expert tensors + `[N, hidden_size]` F32 router weights for `moe_start..=moe_end`),
//!    reporting exact `16.00 bpw` BF16 and `2.610 bpw` (`13.34 GiB` on 3-expert 30B) Blended Mix-A budgets.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs::File;
use std::path::{Path, PathBuf};

use anyhow::{bail, Context, Result};
use clap::Args;
use half::bf16;
use memmap2::Mmap;
use rand_chacha::rand_core::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use safetensors::tensor::{Dtype as StDtype, TensorView};
use safetensors::SafeTensors;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::glimmer::body::{
    apply_rotate_half_rope, head_chunk_logits_on, par_for, par_index_range, rms_norm_backward,
    rms_norm_forward, sigmoid, softmax_logsumexp_row, tail_compute_ref_sup_in_on, Bf16Mat,
    GlimmerBackend, GlimmerLayer, HEAD_CHUNK,
};
use crate::glimmer::cache::{load_hidden_cache, CachedHiddenRow, GlimmerTail};
use crate::glimmer::config::GlimmerConfig;
use crate::glimmer::load::ShardedSafetensors;
use crate::glimmer::unfrozen::hardlink_or_copy;
use crate::glimmer::vk_mm::VkAttnItem;

/// CLI arguments for `incubator glimmer-btx-upcycle`.
#[derive(Args, Clone, Debug)]
pub struct GlimmerBtxUpcycleCli {
    /// Shared-Core Loop BF16 trunk directory (`config.json` + sharded safetensors)
    #[arg(long)]
    pub trunk_dir: PathBuf,
    /// FFN-only domain expert branch directories (`>= 2`, pass `--expert-dir` once per expert)
    #[arg(long = "expert-dir", required = true)]
    pub expert_dirs: Vec<PathBuf>,
    /// Optional hidden-state cache directory (`split_layer <= moe_start`) for router training
    #[arg(long)]
    pub hidden_cache: Option<PathBuf>,
    /// Output directory for the upcycled BTX MoE safetensors + `BTX_REPORT.json`
    #[arg(long)]
    pub out_dir: PathBuf,
    /// Inclusive MoE layer band (`start-end`, default `32-51`)
    #[arg(long, default_value = "32-51")]
    pub moe_layers: String,
    /// Active experts routed per token (`1 <= top_k <= num_experts`, default `2`)
    #[arg(long, default_value_t = 2)]
    pub top_k: usize,
    /// Router AdamW peak learning rate
    #[arg(long, default_value_t = 1e-3)]
    pub router_lr: f64,
    /// Router training epochs over `--hidden-cache`
    #[arg(long, default_value_t = 3)]
    pub router_epochs: usize,
    /// Micro-batch rows accumulated per router AdamW step
    #[arg(long, default_value_t = 4)]
    pub grad_accum: usize,
    /// Switch/Mixtral load-balancing auxiliary loss weight (`alpha * N * sum_e f_e * P_e`)
    #[arg(long, default_value_t = 0.02)]
    pub aux_loss_alpha: f64,
    /// Router logit z-loss weight (`mean((log sum_e exp(z_e))^2)`)
    #[arg(long, default_value_t = 1e-3)]
    pub z_loss_alpha: f64,
    /// KL anchor weight against Shared-Core Loop trunk logits
    #[arg(long, default_value_t = 0.05)]
    pub kl_beta: f64,
    /// Optional inclusive row slice (`start-end`) in `--hidden-cache`
    #[arg(long)]
    pub row_range: Option<String>,
    /// Compute backend: `vulkan`/`vk`, `metal`, or `cpu`
    #[arg(long, default_value = if cfg!(target_os = "macos") { "metal" } else { "vulkan" })]
    pub device: String,
    #[arg(long, default_value_t = 20261220)]
    pub seed: u64,
}

#[derive(Clone, Debug)]
pub struct BtxExpertFfn {
    pub ff_gate: Bf16Mat,
    pub ff_up: Bf16Mat,
    pub ff_down: Bf16Mat,
}

#[derive(Clone, Debug)]
pub struct BtxMoeLayer {
    pub layer_idx: usize,
    pub router_w: Vec<f32>, // [n_experts, hidden_size]
    pub router_m: Vec<f64>,
    pub router_v: Vec<f64>,
    pub experts: Vec<BtxExpertFfn>,
}

impl BtxMoeLayer {
    pub fn new_seeded(layer_idx: usize, hidden_size: usize, experts: Vec<BtxExpertFfn>, seed: u64) -> Self {
        let n_exp = experts.len();
        let mut rng = ChaCha8Rng::seed_from_u64(
            seed ^ (layer_idx as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15),
        );
        // Small symmetric init (`std ~ 0.002`) so initial Top-k routing starts near uniform 1/k
        // across all experts while breaking symmetry cleanly for gradient descent.
        let scale = 0.002f32;
        let router_w: Vec<f32> = (0..n_exp * hidden_size)
            .map(|_| ((rng.next_u32() as f32 / u32::MAX as f32) * 2.0 - 1.0) * scale)
            .collect();
        Self {
            layer_idx,
            router_w,
            router_m: vec![0.0f64; n_exp * hidden_size],
            router_v: vec![0.0f64; n_exp * hidden_size],
            experts,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct BtxBudgetSummary {
    pub num_experts: usize,
    pub top_k: usize,
    pub moe_layer_start: usize,
    pub moe_layer_end: usize,
    pub dense_total_params: u64,
    pub btx_total_params: u64,
    pub btx_active_params_per_tok: u64,
    pub bf16_master_bpw: f64,
    pub bf16_total_gib: f64,
    pub expected_mixa_bpw: f64,
    pub expected_mixa_gib: f64,
}

/// Compute exact parameter counts and expected Blended + EXL3/QTIP Mix-A bpw/GiB for a BTX MoE model.
pub fn compute_btx_budget_summary(
    cfg: &GlimmerConfig,
    moe_start: usize,
    moe_end: usize,
    n_experts: usize,
    top_k: usize,
) -> BtxBudgetSummary {
    let h = cfg.hidden_size as u64;
    let inter = cfg.intermediate_size as u64;
    let qd = cfg.q_dim() as u64;
    let kvd = cfg.kv_dim() as u64;
    let v = cfg.vocab_size as u64;
    let n_layers = cfg.num_hidden_layers as u64;
    let n_moe = (moe_end - moe_start + 1) as u64;
    let n_dense = n_layers - n_moe;

    let mouth_params = 2 * v * h; // embed_tokens + lm_head
    let kv_per_l = 2 * kvd * h;
    let qgo_per_l = 2 * qd * h + h * qd; // q_proj + gate_proj + o_proj
    let ffn_gu_per_l = 2 * inter * h;
    let ffn_d_per_l = h * inter;
    let ffn_per_l = ffn_gu_per_l + ffn_d_per_l;
    let norms_per_l = 4 * h;

    let dense_total = mouth_params
        + h
        + n_layers * (kv_per_l + qgo_per_l + ffn_per_l + norms_per_l);
    let router_params = n_moe * (n_experts as u64) * h;
    let btx_total = mouth_params
        + h
        + n_layers * (kv_per_l + qgo_per_l + norms_per_l)
        + n_dense * ffn_per_l
        + n_moe * (n_experts as u64) * ffn_per_l
        + router_params;
    let btx_active = mouth_params
        + h
        + n_layers * (kv_per_l + qgo_per_l + norms_per_l)
        + n_dense * ffn_per_l
        + n_moe * (top_k as u64) * ffn_per_l
        + router_params;

    // Use the exact single-source-of-truth Mix-A bit-allocation planner (`plan_muse_glimmer_mixa`).
    let (expected_mixa_bpw, expected_mixa_gib) = match crate::glimmer::exl3::plan_muse_glimmer_mixa(
        cfg,
        Some((moe_start, moe_end, n_experts)),
        None,
        false,
    ) {
        Ok(plan) => (plan.average_bpw, plan.total_gib),
        Err(_) => (
            crate::glimmer::exl3::DEFAULT_BTX3_MIXA_TARGET_BPW,
            ((btx_total as f64) * crate::glimmer::exl3::DEFAULT_BTX3_MIXA_TARGET_BPW / 8.0)
                / (1024.0 * 1024.0 * 1024.0),
        ),
    };
    let bf16_bytes = (btx_total - router_params) as f64 * 2.0 + (router_params as f64) * 4.0;

    BtxBudgetSummary {
        num_experts: n_experts,
        top_k,
        moe_layer_start: moe_start,
        moe_layer_end: moe_end,
        dense_total_params: dense_total,
        btx_total_params: btx_total,
        btx_active_params_per_tok: btx_active,
        bf16_master_bpw: 16.0,
        bf16_total_gib: bf16_bytes / (1024.0 * 1024.0 * 1024.0),
        expected_mixa_bpw,
        expected_mixa_gib,
    }
}

fn parse_layer_band(spec: &str, num_layers: usize) -> Result<(usize, usize)> {
    let (lo_s, hi_s) = match spec.split_once('-') {
        Some((l, h)) => (l.trim(), h.trim()),
        None => (spec.trim(), spec.trim()),
    };
    let lo: usize = lo_s.parse().with_context(|| format!("bad layer start {lo_s:?}"))?;
    let hi: usize = hi_s.parse().with_context(|| format!("bad layer end {hi_s:?}"))?;
    if lo > hi || hi >= num_layers {
        bail!("invalid MoE layer band {lo}..={hi} for num_hidden_layers={num_layers}");
    }
    Ok((lo, hi))
}

/// Verify that every expert branch shares exact bit-identical norms and attention/`o_proj` weights
/// with `--trunk-dir` across `moe_start..=moe_end`, and load each expert's `[gate, up, down]` FFNs.
pub fn load_and_verify_btx_experts(
    trunk_tail: &GlimmerTail,
    expert_dirs: &[PathBuf],
    moe_start: usize,
    moe_end: usize,
    seed: u64,
    backend: GlimmerBackend<'_>,
) -> Result<Vec<BtxMoeLayer>> {
    if expert_dirs.len() < 2 {
        bail!("BTX MoE upcycling requires >= 2 --expert-dir branches, got {}", expert_dirs.len());
    }
    let cfg = &trunk_tail.cfg;
    let h = cfg.hidden_size;
    let inter = cfg.intermediate_size;
    let qd = cfg.q_dim();
    let kvd = cfg.kv_dim();

    let mut expert_readers: Vec<ShardedSafetensors> = expert_dirs
        .iter()
        .map(|d| ShardedSafetensors::open_dir(d))
        .collect::<Result<Vec<_>>>()?;

    let mut moe_layers = Vec::with_capacity(moe_end - moe_start + 1);
    for l in moe_start..=moe_end {
        let t_layer = &trunk_tail.layers[l - trunk_tail.start_layer];
        let p = format!("model.language_model.layers.{l}");
        let mut experts = Vec::with_capacity(expert_dirs.len());

        for (ei, st) in expert_readers.iter_mut().enumerate() {
            let exp_path = &expert_dirs[ei];
            // 1. Verify coordinate alignment on all 4 norms + 5 attention projections (`q, k, v, gate, o`).
            for (norm_suffix, trunk_norm) in [
                ("input_layernorm.weight", &t_layer.input_norm),
                ("post_attention_layernorm.weight", &t_layer.post_attn_norm),
                ("pre_feedforward_layernorm.weight", &t_layer.pre_ffn_norm),
                ("post_feedforward_layernorm.weight", &t_layer.post_ffn_norm),
            ] {
                let en = st.read_f32_with_shift(&format!("{p}.{norm_suffix}"), &[h], true)?;
                if en != *trunk_norm {
                    bail!(
                        "BTX coordinate-alignment violation: expert[{}] ({}) modified {p}.{norm_suffix}",
                        ei,
                        exp_path.display()
                    );
                }
            }
            for (attn_suffix, shape, trunk_mat) in [
                ("self_attn.q_proj.weight", [qd, h], &t_layer.q_proj),
                ("self_attn.k_proj.weight", [kvd, h], &t_layer.k_proj),
                ("self_attn.v_proj.weight", [kvd, h], &t_layer.v_proj),
                ("self_attn.gate_proj.weight", [qd, h], &t_layer.gate_proj),
                ("self_attn.o_proj.weight", [h, qd], &t_layer.o_proj),
            ] {
                let ew = st.read_bf16(&format!("{p}.{attn_suffix}"), &shape)?;
                if ew.as_slice() != &*trunk_mat.data {
                    bail!(
                        "BTX coordinate-alignment violation: expert[{}] ({}) modified {p}.{attn_suffix} (expert sits must use --targets ffn on the frozen Shared-Core Loop trunk)",
                        ei,
                        exp_path.display()
                    );
                }
            }

            // 2. Load expert FFN matrices (and optionally adopt onto GPU slab if room permits).
            let mut ff_gate = Bf16Mat::from_bf16(
                inter,
                h,
                st.read_bf16(&format!("{p}.mlp.gate_proj.weight"), &[inter, h])?,
            );
            let mut ff_up = Bf16Mat::from_bf16(
                inter,
                h,
                st.read_bf16(&format!("{p}.mlp.up_proj.weight"), &[inter, h])?,
            );
            let mut ff_down = Bf16Mat::from_bf16(
                h,
                inter,
                st.read_bf16(&format!("{p}.mlp.down_proj.weight"), &[h, inter])?,
            );
            let need = (ff_gate.data.len() + ff_up.data.len() + ff_down.data.len()) * 2;
            if backend.can_adopt_bytes(need) {
                let _ = backend.adopt_mat_slab(&mut ff_gate)?;
                let _ = backend.adopt_mat_slab(&mut ff_up)?;
                let _ = backend.adopt_mat_slab(&mut ff_down)?;
            }
            experts.push(BtxExpertFfn {
                ff_gate,
                ff_up,
                ff_down,
            });
        }
        moe_layers.push(BtxMoeLayer::new_seeded(l, h, experts, seed));
    }
    Ok(moe_layers)
}

#[allow(dead_code)]
struct MoeLayerFwdCache {
    inp_sa: Vec<f64>,
    attn_inp: Vec<f64>,
    q: Vec<f64>,
    k: Vec<f64>,
    qr: Vec<f64>,
    kr: Vec<f64>,
    v: Vec<f64>,
    attn_out: Vec<f64>,
    attn_lse: Option<Vec<f32>>,
    gate: Vec<f64>,
    gated: Vec<f64>,
    ao: Vec<f64>,
    ffn_inp: Vec<f64>,
    fn_in: Vec<f64>,
    // Per token: full softmax probs `[t, n_exp]`, logsumexp `[t]`, selected top-k `[(exp_id, renorm_w)]` per token
    probs_raw: Vec<f64>,
    router_lse: Vec<f64>,
    top_sel: Vec<Vec<(usize, f64)>>,
    // Expert outputs `[n_exp][t * h]` + `[n_exp]` pre-activations only for active tokens
    exp_fg: Vec<Vec<f64>>,
    exp_fu: Vec<Vec<f64>>,
    exp_fm: Vec<Vec<f64>>,
    exp_fo: Vec<Vec<f64>>,
    fo_mix: Vec<f64>,
}

fn forward_moe_layer(
    cfg: &GlimmerConfig,
    trunk_layer: &GlimmerLayer,
    moe: &BtxMoeLayer,
    l: usize,
    t: usize,
    x: &[f64],
    top_k: usize,
    backend: GlimmerBackend<'_>,
) -> Result<(Vec<f64>, MoeLayerFwdCache, f64, f64, Vec<f64>)> {
    let h = cfg.hidden_size;
    let qd = cfg.q_dim();
    let kvd = cfg.kv_dim();
    let n_heads = cfg.num_attention_heads;
    let n_kv = cfg.num_key_value_heads;
    let hd = cfg.head_dim;
    let inter = cfg.intermediate_size;
    let g_size = cfg.kv_group_size();
    let attn_scale = 1.0 / (hd as f64).sqrt();
    let n_exp = moe.experts.len();
    let k_act = top_k.clamp(1, n_exp);

    let inp_sa = x.to_vec();
    let attn_inp = rms_norm_forward(&inp_sa, Some(&trunk_layer.input_norm), cfg.rms_norm_eps, t, h);
    let q = trunk_layer.q_proj.matmul_t_on(&attn_inp, t, backend)?;
    let k = trunk_layer.k_proj.matmul_t_on(&attn_inp, t, backend)?;
    let v = trunk_layer.v_proj.matmul_t_on(&attn_inp, t, backend)?;
    let gate_pre = trunk_layer.gate_proj.matmul_t_on(&attn_inp, t, backend)?;

    let mut qr = rms_norm_forward(&q, None, cfg.rms_norm_eps, t * n_heads, hd);
    for s in &mut qr {
        *s *= cfg.qk_scale_factor;
    }
    let mut kr = rms_norm_forward(&k, None, cfg.rms_norm_eps, t * n_kv, hd);
    if let Some(theta) = cfg.rope_theta(l) {
        apply_rotate_half_rope(&mut qr, t, n_heads, hd, theta, false);
        apply_rotate_half_rope(&mut kr, t, n_kv, hd, theta, false);
    }
    let window = if cfg.is_sliding(l) {
        Some(cfg.sliding_window)
    } else {
        None
    };
    let (attn_out, attn_lse) = match backend {
        GlimmerBackend::Vulkan(vk) if hd <= 512 => {
            let item = VkAttnItem {
                prefix_len: 0,
                block_len: t,
                k_all: &kr,
                v_all: &v,
            };
            let (ao, lse) = vk.attn_fwd(&qr, &[item], n_heads, n_kv, hd, false, window, attn_scale)?;
            (ao, Some(lse))
        }
        _ => {
            let mut attn_out = vec![0.0f64; t * qd];
            let ao_ptr = attn_out.as_mut_ptr() as usize;
            par_for(n_heads, |qh| {
                let kvh = qh / g_size;
                let mut probs = vec![0.0f64; t];
                for i in 0..t {
                    let s_start = window.map(|w| i.saturating_sub(w - 1)).unwrap_or(0);
                    let len = i - s_start + 1;
                    let mut max_s = f64::NEG_INFINITY;
                    let q_off = i * qd + qh * hd;
                    for (idx, j) in (s_start..=i).enumerate() {
                        let k_off = j * kvd + kvh * hd;
                        let mut dot = 0.0f64;
                        for d in 0..hd {
                            dot += qr[q_off + d] * kr[k_off + d];
                        }
                        let s = dot * attn_scale;
                        probs[idx] = s;
                        if s > max_s {
                            max_s = s;
                        }
                    }
                    let mut sum_e = 0.0f64;
                    for p in &mut probs[..len] {
                        *p = (*p - max_s).exp();
                        sum_e += *p;
                    }
                    let inv_e = 1.0 / sum_e;
                    let out_off = i * qd + qh * hd;
                    let out_ptr = unsafe { (ao_ptr as *mut f64).add(out_off) };
                    for (idx, j) in (s_start..=i).enumerate() {
                        let w = probs[idx] * inv_e;
                        let v_off = j * kvd + kvh * hd;
                        for d in 0..hd {
                            unsafe {
                                *out_ptr.add(d) += w * v[v_off + d];
                            }
                        }
                    }
                }
            });
            (attn_out, None)
        }
    };

    let mut gate = vec![0.0f64; t * qd];
    let mut gated = vec![0.0f64; t * qd];
    for idx in 0..t * qd {
        let g = sigmoid(gate_pre[idx]);
        gate[idx] = g;
        gated[idx] = attn_out[idx] * g;
    }
    let ao = trunk_layer.o_proj.matmul_t_on(&gated, t, backend)?;
    let ao_norm = rms_norm_forward(&ao, Some(&trunk_layer.post_attn_norm), cfg.post_norm_eps, t, h);
    let ffn_inp: Vec<f64> = (0..t * h).map(|idx| inp_sa[idx] + ao_norm[idx]).collect();
    let fn_in = rms_norm_forward(&ffn_inp, Some(&trunk_layer.pre_ffn_norm), cfg.rms_norm_eps, t, h);

    // Router forward: logits_r[i, e] = dot(fn_in[i], router_w[e])
    let mut probs_raw = vec![0.0f64; t * n_exp];
    let mut router_lse = vec![0.0f64; t];
    let mut top_sel: Vec<Vec<(usize, f64)>> = Vec::with_capacity(t);
    let mut f_counts = vec![0.0f64; n_exp];
    let mut p_means = vec![0.0f64; n_exp];
    let mut z_loss = 0.0f64;

    let mut z_row = vec![0.0f64; n_exp];
    for i in 0..t {
        let x_row = &fn_in[i * h..(i + 1) * h];
        for e in 0..n_exp {
            let w_row = &moe.router_w[e * h..(e + 1) * h];
            let mut dot = 0.0f64;
            for c in 0..h {
                dot += x_row[c] * (w_row[c] as f64);
            }
            z_row[e] = dot;
        }
        let lse = softmax_logsumexp_row(&z_row, &mut probs_raw[i * n_exp..(i + 1) * n_exp]);
        router_lse[i] = lse;
        z_loss += lse * lse;
        for e in 0..n_exp {
            p_means[e] += probs_raw[i * n_exp + e];
        }
        let mut order: Vec<usize> = (0..n_exp).collect();
        order.sort_by(|&a, &b| {
            probs_raw[i * n_exp + b]
                .partial_cmp(&probs_raw[i * n_exp + a])
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.cmp(&b))
        });
        order.truncate(k_act);
        let sum_top: f64 = order.iter().map(|&e| probs_raw[i * n_exp + e]).sum::<f64>().max(1e-30);
        let mut sel = Vec::with_capacity(k_act);
        for &e in &order {
            f_counts[e] += 1.0 / (k_act as f64);
            sel.push((e, probs_raw[i * n_exp + e] / sum_top));
        }
        top_sel.push(sel);
    }

    let inv_t = 1.0 / (t.max(1) as f64);
    for e in 0..n_exp {
        f_counts[e] *= inv_t;
        p_means[e] *= inv_t;
    }
    z_loss *= inv_t;
    let aux_loss = (n_exp as f64)
        * f_counts
            .iter()
            .zip(p_means.iter())
            .map(|(&fe, &pe)| fe * pe)
            .sum::<f64>();

    // Evaluate all N experts across `fn_in` (`N = 3` -> batched GEMMs run at full GPU throughput!)
    let mut exp_fg = Vec::with_capacity(n_exp);
    let mut exp_fu = Vec::with_capacity(n_exp);
    let mut exp_fm = Vec::with_capacity(n_exp);
    let mut exp_fo = Vec::with_capacity(n_exp);
    for exp in &moe.experts {
        let fg = exp.ff_gate.matmul_t_on(&fn_in, t, backend)?;
        let fu = exp.ff_up.matmul_t_on(&fn_in, t, backend)?;
        let mut fm = vec![0.0f64; t * inter];
        let fm_ptr = fm.as_mut_ptr() as usize;
        par_index_range(t * inter, 32_768, |i0, i1| unsafe {
            let fp = fm_ptr as *mut f64;
            for idx in i0..i1 {
                *fp.add(idx) = fg[idx] * sigmoid(fg[idx]) * fu[idx];
            }
        });
        let fo = exp.ff_down.matmul_t_on(&fm, t, backend)?;
        exp_fg.push(fg);
        exp_fu.push(fu);
        exp_fm.push(fm);
        exp_fo.push(fo);
    }

    let mut fo_mix = vec![0.0f64; t * h];
    for i in 0..t {
        let dst = &mut fo_mix[i * h..(i + 1) * h];
        for &(e, w_e) in &top_sel[i] {
            let src = &exp_fo[e][i * h..(i + 1) * h];
            for c in 0..h {
                dst[c] += w_e * src[c];
            }
        }
    }
    let fo_norm = rms_norm_forward(
        &fo_mix,
        Some(&trunk_layer.post_ffn_norm),
        cfg.post_norm_eps,
        t,
        h,
    );
    let out: Vec<f64> = (0..t * h).map(|idx| ffn_inp[idx] + fo_norm[idx]).collect();

    Ok((
        out,
        MoeLayerFwdCache {
            inp_sa,
            attn_inp,
            q,
            k,
            qr,
            kr,
            v,
            attn_out,
            attn_lse,
            gate,
            gated,
            ao,
            ffn_inp,
            fn_in,
            probs_raw,
            router_lse,
            top_sel,
            exp_fg,
            exp_fu,
            exp_fm,
            exp_fo,
            fo_mix,
        },
        aux_loss,
        z_loss,
        f_counts,
    ))
}

#[allow(clippy::too_many_arguments)]
fn backward_moe_layer(
    cfg: &GlimmerConfig,
    trunk_layer: &GlimmerLayer,
    moe: &BtxMoeLayer,
    mc: &MoeLayerFwdCache,
    l: usize,
    t: usize,
    d_x: &[f64],
    f_counts: &[f64],
    aux_alpha: f64,
    z_alpha: f64,
    need_input_dx: bool,
    router_grad: &mut [f64],
    backend: GlimmerBackend<'_>,
) -> Result<Vec<f64>> {
    let h = cfg.hidden_size;
    let inter = cfg.intermediate_size;
    let qd = cfg.q_dim();
    let kvd = cfg.kv_dim();
    let n_heads = cfg.num_attention_heads;
    let n_kv = cfg.num_key_value_heads;
    let hd = cfg.head_dim;
    let g_size = cfg.kv_group_size();
    let attn_scale = 1.0 / (hd as f64).sqrt();
    let n_exp = moe.experts.len();

    let mut d_fo_mix = vec![0.0f64; t * h];
    rms_norm_backward(
        &mc.fo_mix,
        Some(&trunk_layer.post_ffn_norm),
        cfg.post_norm_eps,
        t,
        h,
        d_x,
        &mut d_fo_mix,
    );

    // 1. Router gradient at every token `i`:
    //    - From main CE/KL loss via `fo_mix[i] = sum_{e in S_i} w_e * exp_fo[e][i]`
    //    - From Switch load-balancing loss `aux_alpha * N * sum_e f_e * mean_i(p_raw[i, e])`
    //    - From z-loss `z_alpha * mean_i(lse_i^2)` -> `d/dz_e = z_alpha * (2 * lse_i / t) * p_raw[i, e]`
    let inv_t = 1.0 / (t.max(1) as f64);
    let mut d_p = vec![0.0f64; n_exp];
    let mut d_z = vec![0.0f64; n_exp];
    let mut d_fn_in = if need_input_dx {
        vec![0.0f64; t * h]
    } else {
        Vec::new()
    };

    for i in 0..t {
        d_p.fill(0.0);
        let d_fo_i = &d_fo_mix[i * h..(i + 1) * h];
        let p_row = &mc.probs_raw[i * n_exp..(i + 1) * n_exp];
        let sel = &mc.top_sel[i];
        let sum_top: f64 = sel.iter().map(|&(e, _)| p_row[e]).sum::<f64>().max(1e-30);

        // dL / dw_e = dot(d_fo_i, exp_fo[e][i])
        let mut dw_sel = Vec::with_capacity(sel.len());
        let mut weighted_dw_sum = 0.0f64;
        for &(e, w_e) in sel {
            let fo_e = &mc.exp_fo[e][i * h..(i + 1) * h];
            let mut dot = 0.0f64;
            for c in 0..h {
                dot += d_fo_i[c] * fo_e[c];
            }
            dw_sel.push((e, dot));
            weighted_dw_sum += w_e * dot;
        }
        // w_e = p_e / sum_top -> dL / dp_e = (dw_e - sum_{j in S} w_j dw_j) / sum_top for e in S
        for (e, dw_e) in dw_sel {
            d_p[e] += (dw_e - weighted_dw_sum) / sum_top;
        }
        // Switch aux loss gradient w.r.t. p_raw[i, e] (treating discrete f_counts as stop-grad, matching Switch Transformer)
        if aux_alpha > 0.0 {
            let scale_aux = aux_alpha * (n_exp as f64) * inv_t;
            for e in 0..n_exp {
                d_p[e] += scale_aux * f_counts[e];
            }
        }
        // Softmax Jacobian: dz_e = p_e * (dp_e - sum_j p_j dp_j)
        let dot_p_dp: f64 = (0..n_exp).map(|e| p_row[e] * d_p[e]).sum();
        let z_coeff = if z_alpha > 0.0 {
            2.0 * z_alpha * mc.router_lse[i] * inv_t
        } else {
            0.0
        };
        let x_row = &mc.fn_in[i * h..(i + 1) * h];
        for e in 0..n_exp {
            let dz_e = p_row[e] * (d_p[e] - dot_p_dp) + z_coeff * p_row[e];
            d_z[e] = dz_e;
            let rg_row = &mut router_grad[e * h..(e + 1) * h];
            for c in 0..h {
                rg_row[c] += dz_e * x_row[c];
            }
        }
        if need_input_dx {
            let dx_row = &mut d_fn_in[i * h..(i + 1) * h];
            for e in 0..n_exp {
                let dz_e = d_z[e];
                let rw_row = &moe.router_w[e * h..(e + 1) * h];
                for c in 0..h {
                    dx_row[c] += dz_e * (rw_row[c] as f64);
                }
            }
        }
    }

    if !need_input_dx {
        return Ok(Vec::new());
    }

    // 2. Propagate `d_fo_mix` back through the selected experts and shared attention to earlier MoE layers.
    for (e, exp) in moe.experts.iter().enumerate() {
        let mut d_fo_e = vec![0.0f64; t * h];
        let mut any_tok = false;
        for i in 0..t {
            if let Some(&(_, w_e)) = mc.top_sel[i].iter().find(|&&(eid, _)| eid == e) {
                any_tok = true;
                for c in 0..h {
                    d_fo_e[i * h + c] = w_e * d_fo_mix[i * h + c];
                }
            }
        }
        if !any_tok {
            continue;
        }
        let mut d_fm = vec![0.0f64; t * inter];
        exp.ff_down.matmul_add_dx_on(&d_fo_e, t, &mut d_fm, backend)?;
        let mut d_fg = vec![0.0f64; t * inter];
        let mut d_fu = vec![0.0f64; t * inter];
        let fg = &mc.exp_fg[e];
        let fu = &mc.exp_fu[e];
        for idx in 0..t * inter {
            let s = sigmoid(fg[idx]);
            let silu_g = fg[idx] * s;
            let d_silu = s * (1.0 + fg[idx] * (1.0 - s));
            d_fu[idx] = d_fm[idx] * silu_g;
            d_fg[idx] = d_fm[idx] * fu[idx] * d_silu;
        }
        exp.ff_gate.matmul_add_dx_on(&d_fg, t, &mut d_fn_in, backend)?;
        exp.ff_up.matmul_add_dx_on(&d_fu, t, &mut d_fn_in, backend)?;
    }

    let mut d_ffn_inp = d_x.to_vec();
    rms_norm_backward(
        &mc.ffn_inp,
        Some(&trunk_layer.pre_ffn_norm),
        cfg.rms_norm_eps,
        t,
        h,
        &d_fn_in,
        &mut d_ffn_inp,
    );

    let mut d_ao = vec![0.0f64; t * h];
    rms_norm_backward(
        &mc.ao,
        Some(&trunk_layer.post_attn_norm),
        cfg.post_norm_eps,
        t,
        h,
        &d_ffn_inp,
        &mut d_ao,
    );
    let mut d_inp_sa = d_ffn_inp;

    let mut d_gated = vec![0.0f64; t * qd];
    trunk_layer.o_proj.matmul_add_dx_on(&d_ao, t, &mut d_gated, backend)?;
    let mut d_attn_out = vec![0.0f64; t * qd];
    let mut d_gate_pre = vec![0.0f64; t * qd];
    for idx in 0..t * qd {
        let g = mc.gate[idx];
        d_attn_out[idx] = d_gated[idx] * g;
        d_gate_pre[idx] = d_gated[idx] * mc.attn_out[idx] * g * (1.0 - g);
    }

    let window = if cfg.is_sliding(l) {
        Some(cfg.sliding_window)
    } else {
        None
    };
    let (mut d_qn, mut d_kn, d_v) = match (backend, mc.attn_lse.as_deref()) {
        (GlimmerBackend::Vulkan(vk), Some(lse)) if hd <= 512 => {
            let item = VkAttnItem {
                prefix_len: 0,
                block_len: t,
                k_all: &mc.kr,
                v_all: &mc.v,
            };
            vk.attn_bwd(
                &mc.qr,
                &mc.attn_out,
                &d_attn_out,
                lse,
                &[item],
                n_heads,
                n_kv,
                hd,
                false,
                window,
                attn_scale,
            )?
        }
        _ => {
            let mut d_qr = vec![0.0f64; t * qd];
            let mut d_kr = vec![0.0f64; t * kvd];
            let mut d_v = vec![0.0f64; t * kvd];
            for qh in 0..n_heads {
                let kvh = qh / g_size;
                let mut probs = Vec::new();
                let mut d_probs = Vec::new();
                for i in 0..t {
                    let s_start = window.map(|w| i.saturating_sub(w - 1)).unwrap_or(0);
                    let len = i - s_start + 1;
                    probs.clear();
                    probs.resize(len, 0.0);
                    let mut max_s = f64::NEG_INFINITY;
                    let q_off = i * qd + qh * hd;
                    for (idx, j) in (s_start..=i).enumerate() {
                        let k_off = j * kvd + kvh * hd;
                        let mut dot = 0.0f64;
                        for d in 0..hd {
                            dot += mc.qr[q_off + d] * mc.kr[k_off + d];
                        }
                        let s = dot * attn_scale;
                        probs[idx] = s;
                        if s > max_s {
                            max_s = s;
                        }
                    }
                    let mut sum_e = 0.0f64;
                    for p in &mut probs {
                        *p = (*p - max_s).exp();
                        sum_e += *p;
                    }
                    for p in &mut probs {
                        *p /= sum_e;
                    }
                    let out_off = i * qd + qh * hd;
                    d_probs.clear();
                    d_probs.resize(len, 0.0);
                    let mut dot_dp = 0.0f64;
                    for (idx, j) in (s_start..=i).enumerate() {
                        let v_off = j * kvd + kvh * hd;
                        let p_idx = probs[idx];
                        let mut dp = 0.0f64;
                        for d in 0..hd {
                            let da = d_attn_out[out_off + d];
                            dp += da * mc.v[v_off + d];
                            d_v[v_off + d] += p_idx * da;
                        }
                        d_probs[idx] = dp;
                        dot_dp += p_idx * dp;
                    }
                    for (idx, j) in (s_start..=i).enumerate() {
                        let ds = probs[idx] * (d_probs[idx] - dot_dp) * attn_scale;
                        let k_off = j * kvd + kvh * hd;
                        for d in 0..hd {
                            d_qr[q_off + d] += ds * mc.kr[k_off + d];
                            d_kr[k_off + d] += ds * mc.qr[q_off + d];
                        }
                    }
                }
            }
            (d_qr, d_kr, d_v)
        }
    };

    if let Some(theta) = cfg.rope_theta(l) {
        apply_rotate_half_rope(&mut d_qn, t, n_heads, hd, theta, true);
        apply_rotate_half_rope(&mut d_kn, t, n_kv, hd, theta, true);
    }
    for s in &mut d_qn {
        *s *= cfg.qk_scale_factor;
    }
    let mut d_q = vec![0.0f64; t * qd];
    let mut d_k = vec![0.0f64; t * kvd];
    rms_norm_backward(&mc.q, None, cfg.rms_norm_eps, t * n_heads, hd, &d_qn, &mut d_q);
    rms_norm_backward(&mc.k, None, cfg.rms_norm_eps, t * n_kv, hd, &d_kn, &mut d_k);

    let mut d_attn_inp = vec![0.0f64; t * h];
    trunk_layer.q_proj.matmul_add_dx_on(&d_q, t, &mut d_attn_inp, backend)?;
    trunk_layer.k_proj.matmul_add_dx_on(&d_k, t, &mut d_attn_inp, backend)?;
    trunk_layer.v_proj.matmul_add_dx_on(&d_v, t, &mut d_attn_inp, backend)?;
    trunk_layer.gate_proj.matmul_add_dx_on(&d_gate_pre, t, &mut d_attn_inp, backend)?;
    rms_norm_backward(
        &mc.inp_sa,
        Some(&trunk_layer.input_norm),
        cfg.rms_norm_eps,
        t,
        h,
        &d_attn_inp,
        &mut d_inp_sa,
    );
    Ok(d_inp_sa)
}

/// Train BTX MoE routers (`[N, hidden_size]` `f32` per MoE layer) on cached boundary rows.
#[allow(clippy::too_many_arguments)]
pub fn train_btx_routers(
    trunk_tail: &GlimmerTail,
    moe_layers: &mut [BtxMoeLayer],
    rows: &[CachedHiddenRow],
    top_k: usize,
    lr: f64,
    epochs: usize,
    grad_accum: usize,
    aux_alpha: f64,
    z_alpha: f64,
    kl_beta: f64,
    backend: GlimmerBackend<'_>,
) -> Result<Value> {
    if rows.is_empty() || epochs == 0 {
        return Ok(json!({ "trained": false, "rows": rows.len(), "epochs": epochs }));
    }
    let cfg = &trunk_tail.cfg;
    let h = cfg.hidden_size;
    let v = cfg.vocab_size;
    let moe_start = moe_layers.first().unwrap().layer_idx;
    let _moe_end = moe_layers.last().unwrap().layer_idx;
    let n_moe = moe_layers.len();
    let n_exp = moe_layers[0].experts.len();

    // Precompute frozen Shared-Core Loop trunk reference hidden vectors for KL anchor.
    let mut trunk_refs: Vec<Option<Vec<f32>>> = vec![None; rows.len()];
    if kl_beta > 0.0 {
        for (ri, r) in rows.iter().enumerate() {
            let h0: Vec<f64> = r
                .h_bf16
                .iter()
                .map(|&b| bf16::from_bits(b).to_f32() as f64)
                .collect();
            trunk_refs[ri] = Some(tail_compute_ref_sup_in_on(
                cfg,
                trunk_tail.start_layer,
                &trunk_tail.layers,
                &trunk_tail.output_norm,
                &r.ids,
                &r.loss_mask,
                &h0,
                None,
                backend,
            )?);
        }
    }

    let eff_accum = grad_accum.max(1).min(rows.len());
    let total_steps = rows.len().div_ceil(eff_accum) * epochs;
    let mut adam_step = 0u64;
    let mut first_ce = None;
    let mut last_ce = 0.0f64;
    let mut last_kl = 0.0f64;
    let mut last_aux = 0.0f64;
    let mut epoch_logs = Vec::new();

    for ep in 1..=epochs {
        let mut ep_ce = 0.0f64;
        let mut ep_kl = 0.0f64;
        let mut ep_aux = 0.0f64;
        let mut ep_sup = 0usize;
        let mut ep_loads = vec![vec![0.0f64; n_exp]; n_moe];
        let mut ep_row_count = 0usize;

        for chunk in rows.chunks(eff_accum) {
            let chunk_start = ep_row_count;
            let mut router_grads: Vec<Vec<f64>> = (0..n_moe)
                .map(|_| vec![0.0f64; n_exp * h])
                .collect();
            let total_sup: usize = chunk
                .iter()
                .map(|r| (0..r.ids.len().saturating_sub(1)).filter(|&p| r.loss_mask[p]).count())
                .sum();
            if total_sup == 0 {
                ep_row_count += chunk.len();
                continue;
            }
            let inv_total_sup = 1.0 / (total_sup as f64);
            let inv_chunk = 1.0 / (chunk.len() as f64);

            for (ci, row) in chunk.iter().enumerate() {
                let ri = chunk_start + ci;
                let t = row.ids.len();
                let sup_pos: Vec<usize> = (0..t - 1).filter(|&p| row.loss_mask[p]).collect();
                let n_sup = sup_pos.len();
                if n_sup == 0 {
                    continue;
                }
                let mut x: Vec<f64> = row
                    .h_bf16
                    .iter()
                    .map(|&b| bf16::from_bits(b).to_f32() as f64)
                    .collect();

                // Run any dense prefix layers between `trunk_tail.start_layer` and `moe_start`.
                for l in trunk_tail.start_layer..moe_start {
                    let (nx, _) = crate::glimmer::body::forward_layer_inner(
                        cfg,
                        &trunk_tail.layers[l - trunk_tail.start_layer],
                        l,
                        t,
                        &x,
                        None,
                        None,
                        backend,
                    )?;
                    x = nx;
                }

                // Forward through MoE layers `moe_start..=moe_end`.
                let mut m_caches = Vec::with_capacity(n_moe);
                let mut m_fcounts = Vec::with_capacity(n_moe);
                let mut row_aux = 0.0f64;
                for (mi, moe) in moe_layers.iter().enumerate() {
                    let l = moe_start + mi;
                    let (nx, mc, aux_l, _zl, fc) = forward_moe_layer(
                        cfg,
                        &trunk_tail.layers[l - trunk_tail.start_layer],
                        moe,
                        l,
                        t,
                        &x,
                        top_k,
                        backend,
                    )?;
                    for e in 0..n_exp {
                        ep_loads[mi][e] += fc[e];
                    }
                    row_aux += aux_l;
                    m_caches.push(mc);
                    m_fcounts.push(fc);
                    x = nx;
                }
                ep_aux += row_aux / (n_moe as f64);

                // Output norm + chunked `lm_head` CE + Trunk KL loss.
                let out_normed =
                    rms_norm_forward(&x, Some(&trunk_tail.output_norm), cfg.rms_norm_eps, t, h);
                let mut cand_sup_in = Vec::with_capacity(n_sup * h);
                for &p in &sup_pos {
                    cand_sup_in.extend_from_slice(&out_normed[p * h..(p + 1) * h]);
                }
                let mut d_sup_h = vec![0.0f64; n_sup * h];
                let mut row_ce = 0.0f64;
                let mut row_kl = 0.0f64;
                let om = cfg.output_multiplier;
                let cap = cfg.final_logit_softcapping;
                let mut p_cand = vec![0.0f64; v];
                let mut p_ref = vec![0.0f64; v];
                let mut f64_ref = Vec::<f64>::new();

                for c0 in (0..n_sup).step_by(HEAD_CHUNK) {
                    let c1 = (c0 + HEAD_CHUNK).min(n_sup);
                    let clen = c1 - c0;
                    let mut logits = head_chunk_logits_on(
                        cfg,
                        &trunk_tail.lm_head,
                        &cand_sup_in[c0 * h..c1 * h],
                        clen,
                        backend,
                    )?;
                    let ref_logits = if let Some(ref rsi) = trunk_refs[ri] {
                        f64_ref.clear();
                        f64_ref.extend(rsi[c0 * h..c1 * h].iter().map(|&val| val as f64));
                        Some(head_chunk_logits_on(
                            cfg,
                            &trunk_tail.lm_head,
                            &f64_ref,
                            clen,
                            backend,
                        )?)
                    } else {
                        None
                    };
                    for s_i in 0..clen {
                        let pos = sup_pos[c0 + s_i];
                        let target = row.ids[pos + 1] as usize;
                        let l_row = &mut logits[s_i * v..(s_i + 1) * v];
                        let lse_c = softmax_logsumexp_row(l_row, &mut p_cand);
                        row_ce += (lse_c - l_row[target]).max(0.0);
                        if let Some(ref rl) = ref_logits {
                            let r_row = &rl[s_i * v..(s_i + 1) * v];
                            let lse_r = softmax_logsumexp_row(r_row, &mut p_ref);
                            let lse_diff = lse_c - lse_r;
                            let mut k_val = 0.0f64;
                            for j in 0..v {
                                if p_ref[j] > 0.0 {
                                    k_val += p_ref[j] * ((r_row[j] - l_row[j]) + lse_diff);
                                }
                                let one_hot = if j == target { 1.0 } else { 0.0 };
                                let mut g = ((1.0 + kl_beta) * p_cand[j]
                                    - one_hot
                                    - kl_beta * p_ref[j])
                                    * inv_total_sup;
                                if cap > 0.0 {
                                    let s = l_row[j] / cap;
                                    g *= 1.0 - s * s;
                                }
                                l_row[j] = g * om;
                            }
                            row_kl += k_val.max(0.0);
                        } else {
                            for j in 0..v {
                                let one_hot = if j == target { 1.0 } else { 0.0 };
                                let mut g = (p_cand[j] - one_hot) * inv_total_sup;
                                if cap > 0.0 {
                                    let s = l_row[j] / cap;
                                    g *= 1.0 - s * s;
                                }
                                l_row[j] = g * om;
                            }
                        }
                    }
                    trunk_tail.lm_head.matmul_add_dx_on(
                        &logits,
                        clen,
                        &mut d_sup_h[c0 * h..c1 * h],
                        backend,
                    )?;
                }

                if first_ce.is_none() {
                    first_ce = Some(row_ce / n_sup as f64);
                }
                ep_ce += row_ce;
                ep_kl += row_kl;
                ep_sup += n_sup;

                let mut d_h = vec![0.0f64; t * h];
                for (si, &pos) in sup_pos.iter().enumerate() {
                    d_h[pos * h..(pos + 1) * h].copy_from_slice(&d_sup_h[si * h..(si + 1) * h]);
                }
                let mut d_x = vec![0.0f64; t * h];
                rms_norm_backward(
                    &x,
                    Some(&trunk_tail.output_norm),
                    cfg.rms_norm_eps,
                    t,
                    h,
                    &d_h,
                    &mut d_x,
                );

                // Reverse walk across `moe_end..=moe_start`.
                for mi in (0..n_moe).rev() {
                    let l = moe_start + mi;
                    let next_dx = backward_moe_layer(
                        cfg,
                        &trunk_tail.layers[l - trunk_tail.start_layer],
                        &moe_layers[mi],
                        &m_caches[mi],
                        l,
                        t,
                        &d_x,
                        &m_fcounts[mi],
                        aux_alpha * inv_chunk,
                        z_alpha * inv_chunk,
                        mi > 0,
                        &mut router_grads[mi],
                        backend,
                    )?;
                    d_x = next_dx;
                }
            }

            ep_row_count += chunk.len();

            // Cosine LR + AdamW update on all MoE layer routers (`clip = 1.0`).
            let frac = (adam_step as f64 / total_steps.max(1) as f64).clamp(0.0, 1.0);
            let lr_now = lr * (0.1 + 0.45 * (1.0 + (std::f64::consts::PI * frac).cos()));
            adam_step += 1;
            let bc1 = 1.0 - 0.9f64.powi(adam_step as i32);
            let bc2 = 1.0 - 0.999f64.powi(adam_step as i32);

            for (mi, moe) in moe_layers.iter_mut().enumerate() {
                let rg = &mut router_grads[mi];
                let gnorm = rg.iter().map(|&g| g * g).sum::<f64>().sqrt();
                let clip = if gnorm > 1.0 { 1.0 / gnorm } else { 1.0 };
                for idx in 0..moe.router_w.len() {
                    let g = rg[idx] * clip;
                    moe.router_m[idx] = 0.9 * moe.router_m[idx] + 0.1 * g;
                    moe.router_v[idx] = 0.999 * moe.router_v[idx] + 0.001 * g * g;
                    let m_hat = moe.router_m[idx] / bc1;
                    let v_hat = moe.router_v[idx] / bc2;
                    let w_new = (moe.router_w[idx] as f64) * (1.0 - lr_now * 1e-2)
                        - lr_now * m_hat / (v_hat.sqrt() + 1e-8);
                    moe.router_w[idx] = w_new as f32;
                }
            }
        }

        last_ce = if ep_sup > 0 { ep_ce / ep_sup as f64 } else { 0.0 };
        last_kl = if ep_sup > 0 { ep_kl / ep_sup as f64 } else { 0.0 };
        last_aux = ep_aux / (rows.len().max(1) as f64);
        let mean_loads: Vec<Vec<f64>> = ep_loads
            .into_iter()
            .map(|v| {
                v.into_iter()
                    .map(|c| c / (rows.len().max(1) as f64))
                    .collect()
            })
            .collect();
        eprintln!(
            "glimmer-btx-upcycle ep={ep}/{epochs} ce={last_ce:.4} kl={last_kl:.4} aux={last_aux:.4} L{moe_start}_load={:?}",
            mean_loads.first().unwrap_or(&Vec::new())
        );
        epoch_logs.push(json!({
            "epoch": ep,
            "ce": last_ce,
            "kl": last_kl,
            "aux_loss": last_aux,
            "layer_expert_loads": mean_loads,
        }));
    }

    Ok(json!({
        "trained": true,
        "rows": rows.len(),
        "epochs": epochs,
        "steps": adam_step,
        "first_ce": first_ce,
        "last_ce": last_ce,
        "last_kl": last_kl,
        "last_aux_loss": last_aux,
        "history": epoch_logs,
    }))
}

#[derive(Deserialize, Serialize)]
struct SafetensorsIndex {
    #[serde(default)]
    metadata: MapOrEmpty,
    weight_map: BTreeMap<String, String>,
}

type MapOrEmpty = serde_json::Map<String, Value>;

fn encode_bf16_le(slice: &[u16]) -> Vec<u8> {
    let mut b = Vec::with_capacity(slice.len() * 2);
    for &u in slice {
        b.extend_from_slice(&u.to_le_bytes());
    }
    b
}

fn encode_f32_le(slice: &[f32]) -> Vec<u8> {
    let mut b = Vec::with_capacity(slice.len() * 4);
    for &v in slice {
        b.extend_from_slice(&v.to_le_bytes());
    }
    b
}

/// Export the upcycled BTX MoE checkpoint:
/// - Hardlinks untouched prefix shards (`L0..moe_start-1`, `embed_tokens`, `lm_head`).
/// - Rewrites MoE shards (`moe_start..=moe_end`), replacing dense `mlp.{gate,up,down}_proj.weight`
///   with `mlp.gate.weight` (`F32` `[N, hidden_size]`) and stacked `mlp.experts.{gate,up,down}_proj.weight`
///   (`BF16` `[N, out_dim, in_dim]`).
/// - Updates `config.json` and `model.safetensors.index.json`.
pub fn export_btx_moe_safetensors(
    trunk_dir: &Path,
    out_dir: &Path,
    cfg: &GlimmerConfig,
    moe_layers: &[BtxMoeLayer],
    top_k: usize,
) -> Result<Value> {
    std::fs::create_dir_all(out_dir)
        .with_context(|| format!("create BTX out_dir {}", out_dir.display()))?;
    let moe_start = moe_layers.first().unwrap().layer_idx;
    let moe_end = moe_layers.last().unwrap().layer_idx;
    let n_exp = moe_layers[0].experts.len();
    let h = cfg.hidden_size;
    let inter = cfg.intermediate_size;

    let moe_by_layer: HashMap<usize, &BtxMoeLayer> =
        moe_layers.iter().map(|m| (m.layer_idx, m)).collect();
    let replaced_dense_names: HashSet<String> = (moe_start..=moe_end)
        .flat_map(|l| {
            let p = format!("model.language_model.layers.{l}.mlp");
            [
                format!("{p}.gate_proj.weight"),
                format!("{p}.up_proj.weight"),
                format!("{p}.down_proj.weight"),
            ]
        })
        .collect();

    // Copy non-safetensors metadata first (we will update config.json & index.json right after).
    let mut shard_files = Vec::new();
    for entry in std::fs::read_dir(trunk_dir)? {
        let entry = entry?;
        let fname = entry.file_name().to_string_lossy().to_string();
        let src = entry.path();
        if !src.is_file() {
            continue;
        }
        if fname.ends_with(".safetensors") {
            shard_files.push(fname);
        } else if fname != "config.json" && fname != "model.safetensors.index.json" {
            std::fs::copy(&src, out_dir.join(&fname))?;
        }
    }
    shard_files.sort();

    let index_path = trunk_dir.join("model.safetensors.index.json");
    let mut new_weight_map: BTreeMap<String, String> = BTreeMap::new();
    let mut index_meta = serde_json::Map::new();
    let layer_owner_shard: HashMap<usize, String> = if index_path.is_file() {
        let idx: SafetensorsIndex = serde_json::from_str(&std::fs::read_to_string(&index_path)?)?;
        index_meta = idx.metadata;
        let mut owners = HashMap::new();
        for (tname, sname) in &idx.weight_map {
            if !replaced_dense_names.contains(tname) {
                new_weight_map.insert(tname.clone(), sname.clone());
            }
            for l in moe_start..=moe_end {
                if tname == &format!("model.language_model.layers.{l}.mlp.gate_proj.weight") {
                    owners.insert(l, sname.clone());
                }
            }
        }
        owners
    } else {
        let sole = shard_files
            .first()
            .cloned()
            .ok_or_else(|| anyhow::anyhow!("no safetensors in {}", trunk_dir.display()))?;
        (moe_start..=moe_end).map(|l| (l, sole.clone())).collect()
    };

    let mut shard_to_moe_layers: HashMap<String, Vec<usize>> = HashMap::new();
    for l in moe_start..=moe_end {
        let sname = layer_owner_shard
            .get(&l)
            .ok_or_else(|| anyhow::anyhow!("missing owner shard for layer {l}"))?
            .clone();
        shard_to_moe_layers.entry(sname).or_default().push(l);
    }

    let mut hardlinked_shards = Vec::new();
    let mut rewritten_shards = Vec::new();
    let mut rewritten_bytes = 0u64;

    for shard in &shard_files {
        let src_path = trunk_dir.join(shard);
        let dst_path = out_dir.join(shard);
        let Some(mlayers) = shard_to_moe_layers.get(shard) else {
            hardlink_or_copy(&src_path, &dst_path)?;
            hardlinked_shards.push(shard.clone());
            continue;
        };

        let file = File::open(&src_path)?;
        let mmap = unsafe { Mmap::map(&file) }?;
        let st = SafeTensors::deserialize(&mmap)?;
        let orig_names: Vec<String> = st.names().into_iter().map(|s| s.to_string()).collect();

        // Build new MoE tensors for all `mlayers` hosted by this shard.
        let mut new_tensors: Vec<(String, StDtype, Vec<usize>, Vec<u8>)> = Vec::new();
        let mut sorted_ls = mlayers.clone();
        sorted_ls.sort_unstable();
        for l in sorted_ls {
            let moe = moe_by_layer[&l];
            let p = format!("model.language_model.layers.{l}.mlp");
            let r_name = format!("{p}.gate.weight");
            new_weight_map.insert(r_name.clone(), shard.clone());
            new_tensors.push((r_name, StDtype::F32, vec![n_exp, h], encode_f32_le(&moe.router_w)));

            let mut stacked_gate = Vec::with_capacity(n_exp * inter * h * 2);
            let mut stacked_up = Vec::with_capacity(n_exp * inter * h * 2);
            let mut stacked_down = Vec::with_capacity(n_exp * h * inter * 2);
            for exp in &moe.experts {
                stacked_gate.extend_from_slice(&encode_bf16_le(&exp.ff_gate.data));
                stacked_up.extend_from_slice(&encode_bf16_le(&exp.ff_up.data));
                stacked_down.extend_from_slice(&encode_bf16_le(&exp.ff_down.data));
            }
            for (suf, shape, bytes) in [
                ("experts.gate_proj.weight", vec![n_exp, inter, h], stacked_gate),
                ("experts.up_proj.weight", vec![n_exp, inter, h], stacked_up),
                ("experts.down_proj.weight", vec![n_exp, h, inter], stacked_down),
            ] {
                let full = format!("{p}.{suf}");
                new_weight_map.insert(full.clone(), shard.clone());
                new_tensors.push((full, StDtype::BF16, shape, bytes));
            }
        }

        let mut views: Vec<(&str, TensorView<'_>)> = Vec::new();
        for name in &orig_names {
            if replaced_dense_names.contains(name) {
                continue;
            }
            if !index_path.is_file() {
                new_weight_map.insert(name.clone(), shard.clone());
            }
            let tv = st.tensor(name)?;
            views.push((
                name.as_str(),
                TensorView::new(tv.dtype(), tv.shape().to_vec(), tv.data())?,
            ));
        }
        for (name, dt, shape, bytes) in &new_tensors {
            views.push((name.as_str(), TensorView::new(*dt, shape.clone(), bytes)?));
        }

        let tmp_path = out_dir.join(format!("{shard}.tmp"));
        safetensors::serialize_to_file(views, None, &tmp_path)?;
        std::fs::rename(&tmp_path, &dst_path)?;
        rewritten_bytes += std::fs::metadata(&dst_path)?.len();
        rewritten_shards.push(shard.clone());
    }

    // Write updated model.safetensors.index.json
    let out_idx = SafetensorsIndex {
        metadata: index_meta,
        weight_map: new_weight_map,
    };
    std::fs::write(
        out_dir.join("model.safetensors.index.json"),
        serde_json::to_string_pretty(&out_idx)?,
    )?;

    // Write updated config.json with BTX MoE metadata fields.
    let cfg_path = trunk_dir.join("config.json");
    let mut raw_cfg: Value = if cfg_path.is_file() {
        serde_json::from_str(&std::fs::read_to_string(&cfg_path)?)?
    } else {
        json!({})
    };
    let inject_moe_fields = |obj: &mut serde_json::Map<String, Value>| {
        obj.insert("num_local_experts".to_string(), json!(n_exp));
        obj.insert("num_experts_per_tok".to_string(), json!(top_k));
        obj.insert("moe_layer_start".to_string(), json!(moe_start));
        obj.insert("moe_layer_end".to_string(), json!(moe_end));
        obj.insert("router_aux_loss_coef".to_string(), json!(0.02));
    };
    if let Some(top_obj) = raw_cfg.as_object_mut() {
        if let Some(tc) = top_obj.get_mut("text_config").and_then(Value::as_object_mut) {
            inject_moe_fields(tc);
        } else {
            inject_moe_fields(top_obj);
        }
    }
    std::fs::write(
        out_dir.join("config.json"),
        serde_json::to_string_pretty(&raw_cfg)?,
    )?;

    Ok(json!({
        "out_dir": out_dir.display().to_string(),
        "hardlinked_shards": hardlinked_shards,
        "rewritten_shards": rewritten_shards,
        "rewritten_bytes": rewritten_bytes,
    }))
}

pub fn run_btx_upcycle_cli(a: GlimmerBtxUpcycleCli) -> Result<Value> {
    let cfg = GlimmerConfig::from_json_file(&a.trunk_dir.join("config.json"))?;
    let (moe_start, moe_end) = parse_layer_band(&a.moe_layers, cfg.num_hidden_layers)?;
    if a.top_k == 0 || a.top_k > a.expert_dirs.len() {
        bail!(
            "--top-k ({}) must be in 1..={} (num_experts)",
            a.top_k,
            a.expert_dirs.len()
        );
    }

    let (split_layer, cached_rows) = if let Some(ref hc) = a.hidden_cache {
        let (sl, mut rows) = load_hidden_cache(hc)?;
        if sl > moe_start {
            bail!(
                "--hidden-cache split_layer ({sl}) > --moe-layers start ({moe_start})"
            );
        }
        if let Some(ref rr) = a.row_range {
            let (r0, r1) = parse_layer_band(rr, rows.len())?;
            rows = rows.drain(r0..=r1).collect();
        }
        (sl, rows)
    } else {
        (moe_start, Vec::new())
    };

    let vk_opt = if a.device.eq_ignore_ascii_case("vulkan") || a.device.eq_ignore_ascii_case("vk") {
        Some(crate::glimmer::vk_mm::GlimmerVulkan::new()?)
    } else {
        None
    };
    #[cfg(target_os = "macos")]
    let metal_opt = if a.device.eq_ignore_ascii_case("metal") {
        Some(crate::glimmer::metal_mm::GlimmerMetal::new()?)
    } else {
        None
    };

    let backend = if let Some(ref vk) = vk_opt {
        GlimmerBackend::Vulkan(vk)
    } else {
        #[cfg(target_os = "macos")]
        {
            if let Some(ref m) = metal_opt {
                GlimmerBackend::Metal(m)
            } else {
                GlimmerBackend::Cpu
            }
        }
        #[cfg(not(target_os = "macos"))]
        {
            GlimmerBackend::Cpu
        }
    };

    let budget = compute_btx_budget_summary(&cfg, moe_start, moe_end, a.expert_dirs.len(), a.top_k);
    eprintln!(
        "glimmer-btx-upcycle: verifying Shared-Core Loop trunk + {} experts on L{moe_start}..{moe_end} (top_k={}, master={:.2} bpw / {:.2} GiB -> expected Mix-A={:.3} bpw / {:.2} GiB)",
        a.expert_dirs.len(),
        a.top_k,
        budget.bf16_master_bpw,
        budget.bf16_total_gib,
        budget.expected_mixa_bpw,
        budget.expected_mixa_gib,
    );

    let trunk_tail = GlimmerTail::load_from_dir_on(&a.trunk_dir, cfg.clone(), split_layer, backend)?;
    let mut moe_layers = load_and_verify_btx_experts(
        &trunk_tail,
        &a.expert_dirs,
        moe_start,
        moe_end,
        a.seed,
        backend,
    )?;

    let router_train = train_btx_routers(
        &trunk_tail,
        &mut moe_layers,
        &cached_rows,
        a.top_k,
        a.router_lr,
        a.router_epochs,
        a.grad_accum,
        a.aux_loss_alpha,
        a.z_loss_alpha,
        a.kl_beta,
        backend,
    )?;

    let export_rep = export_btx_moe_safetensors(
        &a.trunk_dir,
        &a.out_dir,
        &cfg,
        &moe_layers,
        a.top_k,
    )?;

    let report = json!({
        "ok": true,
        "verb": "glimmer-btx-upcycle",
        "trunk_dir": a.trunk_dir.display().to_string(),
        "expert_dirs": a.expert_dirs.iter().map(|p| p.display().to_string()).collect::<Vec<_>>(),
        "budget": budget,
        "router_train": router_train,
        "export": export_rep,
    });
    std::fs::write(
        a.out_dir.join("BTX_REPORT.json"),
        serde_json::to_string_pretty(&report)?,
    )?;
    Ok(report)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::glimmer::body::GlimmerBody;
    use crate::glimmer::unfrozen::{save_unfrozen_tail_safetensors, UnfrozenTargets};

    fn write_two_shard_model(dir: &Path, cfg: &GlimmerConfig, body: &GlimmerBody) {
        std::fs::create_dir_all(dir).unwrap();
        let encode_bf16 = |mat: &Bf16Mat| -> Vec<u8> { encode_bf16_le(&mat.data) };
        let encode_norm = |w: &[f32]| -> Vec<u8> {
            let mut b = Vec::with_capacity(w.len() * 2);
            for &x in w {
                b.extend_from_slice(&bf16::from_f32(x - 1.0).to_bits().to_le_bytes());
            }
            b
        };
        let push_layer = |dst: &mut Vec<(String, Vec<usize>, Vec<u8>)>, l: usize, layer: &GlimmerLayer| {
            let p = format!("model.language_model.layers.{l}");
            dst.push((format!("{p}.input_layernorm.weight"), vec![cfg.hidden_size], encode_norm(&layer.input_norm)));
            dst.push((format!("{p}.post_attention_layernorm.weight"), vec![cfg.hidden_size], encode_norm(&layer.post_attn_norm)));
            dst.push((format!("{p}.pre_feedforward_layernorm.weight"), vec![cfg.hidden_size], encode_norm(&layer.pre_ffn_norm)));
            dst.push((format!("{p}.post_feedforward_layernorm.weight"), vec![cfg.hidden_size], encode_norm(&layer.post_ffn_norm)));
            dst.push((format!("{p}.self_attn.q_proj.weight"), vec![layer.q_proj.out_dim, layer.q_proj.in_dim], encode_bf16(&layer.q_proj)));
            dst.push((format!("{p}.self_attn.k_proj.weight"), vec![layer.k_proj.out_dim, layer.k_proj.in_dim], encode_bf16(&layer.k_proj)));
            dst.push((format!("{p}.self_attn.v_proj.weight"), vec![layer.v_proj.out_dim, layer.v_proj.in_dim], encode_bf16(&layer.v_proj)));
            dst.push((format!("{p}.self_attn.gate_proj.weight"), vec![layer.gate_proj.out_dim, layer.gate_proj.in_dim], encode_bf16(&layer.gate_proj)));
            dst.push((format!("{p}.self_attn.o_proj.weight"), vec![layer.o_proj.out_dim, layer.o_proj.in_dim], encode_bf16(&layer.o_proj)));
            dst.push((format!("{p}.mlp.gate_proj.weight"), vec![layer.ff_gate_proj.out_dim, layer.ff_gate_proj.in_dim], encode_bf16(&layer.ff_gate_proj)));
            dst.push((format!("{p}.mlp.up_proj.weight"), vec![layer.ff_up_proj.out_dim, layer.ff_up_proj.in_dim], encode_bf16(&layer.ff_up_proj)));
            dst.push((format!("{p}.mlp.down_proj.weight"), vec![layer.ff_down_proj.out_dim, layer.ff_down_proj.in_dim], encode_bf16(&layer.ff_down_proj)));
        };

        let mut s1 = vec![
            ("model.language_model.embed_tokens.weight".to_string(), vec![cfg.vocab_size, cfg.hidden_size], encode_bf16(&body.embed_tokens)),
            ("lm_head.weight".to_string(), vec![cfg.vocab_size, cfg.hidden_size], encode_bf16(&body.lm_head)),
            ("model.language_model.norm.weight".to_string(), vec![cfg.hidden_size], encode_norm(&body.output_norm)),
        ];
        let split = cfg.num_hidden_layers / 2;
        for l in 0..split {
            push_layer(&mut s1, l, &body.layers[l]);
        }
        let mut s2 = Vec::new();
        for l in split..cfg.num_hidden_layers {
            push_layer(&mut s2, l, &body.layers[l]);
        }
        let mut wm = BTreeMap::new();
        for (n, _, _) in &s1 {
            wm.insert(n.clone(), "model-00001-of-00002.safetensors".to_string());
        }
        for (n, _, _) in &s2 {
            wm.insert(n.clone(), "model-00002-of-00002.safetensors".to_string());
        }
        let v1: Vec<(&str, TensorView<'_>)> = s1.iter().map(|(n, sh, b)| (n.as_str(), TensorView::new(StDtype::BF16, sh.clone(), b).unwrap())).collect();
        safetensors::serialize_to_file(v1, None, &dir.join("model-00001-of-00002.safetensors")).unwrap();
        let v2: Vec<(&str, TensorView<'_>)> = s2.iter().map(|(n, sh, b)| (n.as_str(), TensorView::new(StDtype::BF16, sh.clone(), b).unwrap())).collect();
        safetensors::serialize_to_file(v2, None, &dir.join("model-00002-of-00002.safetensors")).unwrap();
        std::fs::write(
            dir.join("model.safetensors.index.json"),
            serde_json::to_string_pretty(&json!({ "weight_map": wm })).unwrap(),
        ).unwrap();
        std::fs::write(
            dir.join("config.json"),
            serde_json::to_string_pretty(cfg).unwrap(),
        ).unwrap();
    }

    #[test]
    fn btx_upcycle_verifies_alignment_trains_routers_and_hits_2_61_bpw_on_30b() {
        // 1. Check 30B 3-expert L32..51 BTX MoE Mix-A budget (`~2.610 bpw`).
        let cfg_30b = GlimmerConfig::muse_glimmer_1_5_30b();
        let b30 = compute_btx_budget_summary(&cfg_30b, 32, 51, 3, 2);
        assert!(
            (b30.expected_mixa_bpw - 2.610).abs() < 0.03,
            "expected ~2.610 bpw on 3-expert 30B BTX MoE, got {:.4}",
            b30.expected_mixa_bpw
        );

        // 2. End-to-end tiny BTX upcycle + router training + coordinate-alignment check.
        let cfg = GlimmerConfig::tiny();
        let split = cfg.num_hidden_layers / 2;
        let last_l = cfg.num_hidden_layers - 1;
        let trunk_body = GlimmerBody::random_seeded(cfg.clone(), 101);
        let tmp = tempfile::tempdir().unwrap();
        let trunk_dir = tmp.path().join("trunk");
        write_two_shard_model(&trunk_dir, &cfg, &trunk_body);

        // Create 3 FFN-only expert branches from trunk.
        let mut expert_dirs = Vec::new();
        for ei in 0..3usize {
            let mut exp_tail = GlimmerTail::load_from_dir(&trunk_dir, cfg.clone(), split).unwrap();
            for layer in &mut exp_tail.layers {
                let s = layer.ff_down_proj.as_mut_slice().unwrap();
                for (i, w) in s.iter_mut().enumerate() {
                    let v = bf16::from_bits(*w).to_f32() + ((ei as f32 - 1.0) * 0.02 * ((i % 7) as f32 - 3.0));
                    *w = bf16::from_f32(v).to_bits();
                }
            }
            let edir = tmp.path().join(format!("exp_{ei}"));
            save_unfrozen_tail_safetensors(
                &trunk_dir,
                &edir,
                &exp_tail,
                split,
                last_l,
                &UnfrozenTargets::ffn_only(),
            )
            .unwrap();
            expert_dirs.push(edir);
        }

        let trunk_tail = GlimmerTail::load_from_dir(&trunk_dir, cfg.clone(), split).unwrap();
        let mut moe_layers = load_and_verify_btx_experts(
            &trunk_tail,
            &expert_dirs,
            split,
            last_l,
            42,
            GlimmerBackend::Cpu,
        )
        .unwrap();

        let mut rng = ChaCha8Rng::seed_from_u64(77);
        let rows: Vec<CachedHiddenRow> = (0..4)
            .map(|r| CachedHiddenRow {
                ids: vec![1, 3 + r as u32, 7, 11, 14, 2],
                loss_mask: vec![false, true, true, true, true, false],
                h_bf16: (0..6 * cfg.hidden_size)
                    .map(|_| bf16::from_f32(((rng.next_u32() as f32 / u32::MAX as f32) - 0.5) * 0.5).to_bits())
                    .collect(),
            })
            .collect();

        let rep = train_btx_routers(
            &trunk_tail,
            &mut moe_layers,
            &rows,
            2,
            5e-3,
            4,
            2,
            0.02,
            1e-3,
            0.05,
            GlimmerBackend::Cpu,
        )
        .unwrap();
        assert!(rep["trained"].as_bool() == Some(true));
        assert!(rep["last_ce"].as_f64().unwrap().is_finite());

        let out_dir = tmp.path().join("btx_out");
        let exp_rep = export_btx_moe_safetensors(&trunk_dir, &out_dir, &cfg, &moe_layers, 2).unwrap();
        assert_eq!(
            exp_rep["hardlinked_shards"],
            json!(["model-00001-of-00002.safetensors"])
        );

        // Verify coordinate-alignment gate rejects an expert whose `o_proj` drifted from trunk!
        let mut drifted_tail = GlimmerTail::load_from_dir(&trunk_dir, cfg.clone(), split).unwrap();
        drifted_tail.layers[0].o_proj.as_mut_slice().unwrap()[0] ^= 0x0001;
        let bad_dir = tmp.path().join("bad_exp");
        save_unfrozen_tail_safetensors(
            &trunk_dir,
            &bad_dir,
            &drifted_tail,
            split,
            last_l,
            &UnfrozenTargets::ffn_and_o_proj(),
        )
        .unwrap();
        let bad_res = load_and_verify_btx_experts(
            &trunk_tail,
            &[expert_dirs[0].clone(), bad_dir],
            split,
            last_l,
            42,
            GlimmerBackend::Cpu,
        );
        assert!(bad_res.is_err(), "drifted o_proj must fail BTX coordinate-alignment gate");
    }
}
