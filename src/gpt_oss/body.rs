//! GPT-OSS forward + checkpointed reverse-mode backward on `Tape<D>` (CPU & Vulkan).
//!
//! Matches the `gpt-oss-120b` body as Annul serves it (`openai-moe.cpp`):
//!   - Pre-norm RMSNorm (`eps = 1e-5`), Q/K/V with biases, YaRN RoPE (`Op::RopeTable`), GQA (`64/8`)
//!   - Alternating SWA-128 (even layers) and full causal (odd layers) with per-head attention sinks
//!   - Top-K MoE over packed `DType::U8` MXFP4 expert weights (`Op::GroupedMatmulMxfp4`) + clamped SwiGLU (`Op::ClampSwiGlu`)
//!   - Weight-shared middle loop `[start, end)` with `LoopCtrls` on passes `>= 2` (pass 1 bare = `v8` bit for bit)
//!   - Checkpointed per-layer recompute (`Tape::region`) so peak activation memory stays bounded

use std::collections::HashMap;
use std::rc::Rc;
use std::sync::atomic::{AtomicU64, Ordering};

use rand_chacha::rand_core::{Rng, SeedableRng};
use rand_chacha::ChaCha20Rng;

use crate::core::{CoreError, DType, Device, Life, MaskKind, Op, Result, Tape, Tensor};
use crate::loop_ctrl::{LayerCtrl, LoopCtrls};

use super::config::{yarn_cos_sin, GptOssConfig};

static LOG_SCALE_SEQ: AtomicU64 = AtomicU64::new(0);

/// Prepare `[nh, q_len, hd]` query and `[nkv, q_len, hd]` key tensors from `[q_len, nh/nkv, hd]`:
/// - Applies YaRN RoPE when `cfg.uses_rope(is_swa)` is true (skipped on Full global layers when
///   `cfg.nope_full_layers` is enabled for `DroPE` NoPE).
/// - Applies per-position `log_scaling` (`1 + alpha * ln(max(pos + 1, n_floor) / n_floor)`) on
///   Full global layers when active and `pos_offset + q_len > log_scaling_n_floor`.
/// Defined once here and composed by `GptOssLayer::forward`, `depth_fold::forward_layer_adapted_core`,
/// and `sit::forward_layer_kv` so full forward, checkpointed backward, and KV-cached decode stay bit-aligned.
pub(crate) fn prepare_qk_htd<D: Device + 'static>(
    tape: &mut Tape<D>,
    q3: &Tensor,
    k3: &Tensor,
    cos_sin: &Tensor,
    cfg: &GptOssConfig,
    is_swa: bool,
    pos_offset: usize,
) -> Result<(Tensor, Tensor)> {
    cfg.validate_long_context().map_err(CoreError::Device)?;
    let (q_pos, k_pos) = if cfg.uses_rope(is_swa) {
        (
            tape.op(Op::RopeTable, &[q3, cos_sin])?,
            tape.op(Op::RopeTable, &[k3, cos_sin])?,
        )
    } else {
        (q3.clone(), k3.clone())
    };
    let q_len = q_pos.shape[0];
    let q_htd = if cfg.log_scaling_active_for(is_swa) && pos_offset.saturating_add(q_len) > cfg.log_scaling_n_floor {
        if q_len == 1 {
            let s0 = cfg.log_scale_at(pos_offset);
            let q_s = tape.op(Op::Scale(s0), &[&q_pos])?;
            tape.op(Op::Permute { perm: Rc::from(vec![1, 0, 2]) }, &[&q_s])?
        } else {
            let scales = cfg.log_scaling_factors(pos_offset, q_len);
            let seq = LOG_SCALE_SEQ.fetch_add(1, Ordering::Relaxed);
            let s_t = tape.input(&format!("attn_log_scale_{seq}"), &[q_len], DType::F32, &scales)?;
            let q_hdt = tape.op(Op::Permute { perm: Rc::from(vec![1, 2, 0]) }, &[&q_pos])?;
            let q_s = tape.op(Op::Mul, &[&q_hdt, &s_t])?;
            tape.op(Op::Permute { perm: Rc::from(vec![0, 2, 1]) }, &[&q_s])?
        }
    } else {
        tape.op(Op::Permute { perm: Rc::from(vec![1, 0, 2]) }, &[&q_pos])?
    };
    let k_khtd = tape.op(Op::Permute { perm: Rc::from(vec![1, 0, 2]) }, &[&k_pos])?;
    Ok((q_htd, k_khtd))
}

#[derive(Clone)]
pub struct GptOssLayer {
    pub il: usize,
    pub swa: bool,
    pub attn_norm: Tensor,
    pub post_norm: Tensor,
    pub wq: Tensor,
    pub wk: Tensor,
    pub wv: Tensor,
    pub wo: Tensor,
    pub bq: Tensor,
    pub bk: Tensor,
    pub bv: Tensor,
    pub bo: Tensor,
    pub sinks: Tensor,
    pub router: Tensor,
    pub router_b: Tensor,
    /// Packed block-32 MXFP4 bytes (`DType::U8`) for `[E, I, H]` gate/up and `[E, H, I]` down experts (`I = cfg.moe_inter()`)
    pub exp_gate: Tensor,
    pub exp_up: Tensor,
    pub exp_down: Tensor,
    pub exp_b_gate: Tensor,
    pub exp_b_up: Tensor,
    pub exp_b_down: Tensor,
}

#[derive(Clone)]
pub struct GptOssBody {
    pub cfg: GptOssConfig,
    pub lo: usize,
    pub hi: usize,
    pub embed: Option<Tensor>,
    pub layers: HashMap<usize, GptOssLayer>,
    pub out_norm: Option<Tensor>,
    pub lm_head: Option<Tensor>,
}

fn rand_f64_rng(rng: &mut ChaCha20Rng, n: usize, scale: f64) -> Vec<f64> {
    (0..n)
        .map(|_| {
            let u = ((rng.next_u64() >> 11) as f64) / ((1u64 << 53) as f64);
            (u * 2.0 - 1.0) * scale
        })
        .collect()
}

fn rand_mxfp4_rng(rng: &mut ChaCha20Rng, e: usize, rows: usize, cols: usize) -> Vec<u8> {
    let nb = e * rows * (cols / 32);
    let mut out = vec![0u8; nb * crate::inkling2::dequant::MXFP4_BLOCK_BYTES];
    for b in 0..nb {
        let base = b * 17;
        out[base] = 123; // scale ~ 2^-5 so activations stay moderate
        for j in 0..16 {
            out[base + 1 + j] = (rng.next_u32() & 0xff) as u8;
        }
    }
    out
}

/// Build a tiny synthetic `GptOssBody` with real packed MXFP4 blocks for deterministic CPU/Vulkan tests.
pub fn synthetic_tiny<D: Device + 'static>(cfg: &GptOssConfig, lo: usize, hi: usize, tape: &mut Tape<D>, seed: u64) -> Result<GptOssBody> {
    let mut rng = ChaCha20Rng::seed_from_u64(seed);
    let (h, inter, nh, nkv, hd, ne) = (cfg.hidden, cfg.moe_inter(), cfg.n_heads, cfg.n_kv_heads, cfg.head_dim, cfg.n_experts);
    let ones = vec![1.0f64; h];
    let emb_v = rand_f64_rng(&mut rng, cfg.vocab * h, 0.2);
    let embed = Some(tape.leaf("token_embd.weight", &[cfg.vocab, h], DType::F32, &emb_v, Life::Persistent, false)?);
    let mut layers = HashMap::new();
    for il in lo..hi {
        let p = |suffix: &str| format!("blk.{il}.{suffix}");
        let sc = 0.2 / (h as f64).sqrt();
        let wq = rand_f64_rng(&mut rng, nh * hd * h, sc);
        let wk = rand_f64_rng(&mut rng, nkv * hd * h, sc);
        let wv = rand_f64_rng(&mut rng, nkv * hd * h, sc);
        let wo = rand_f64_rng(&mut rng, h * nh * hd, sc);
        let bq = rand_f64_rng(&mut rng, nh * hd, 0.02);
        let bk = rand_f64_rng(&mut rng, nkv * hd, 0.02);
        let bv = rand_f64_rng(&mut rng, nkv * hd, 0.02);
        let bo = rand_f64_rng(&mut rng, h, 0.02);
        let sk = rand_f64_rng(&mut rng, nh, 0.5);
        let rt = rand_f64_rng(&mut rng, ne * h, sc);
        let rb = rand_f64_rng(&mut rng, ne, 0.05);
        let eg = rand_mxfp4_rng(&mut rng, ne, inter, h);
        let eu = rand_mxfp4_rng(&mut rng, ne, inter, h);
        let ed = rand_mxfp4_rng(&mut rng, ne, h, inter);
        let ebg = rand_f64_rng(&mut rng, ne * inter, 0.02);
        let ebu = rand_f64_rng(&mut rng, ne * inter, 0.02);
        let ebd = rand_f64_rng(&mut rng, ne * h, 0.02);
        layers.insert(
            il,
            GptOssLayer {
                il,
                swa: cfg.is_swa(il),
                attn_norm: tape.leaf(&p("attn_norm.weight"), &[h], DType::F32, &ones, Life::Persistent, false)?,
                post_norm: tape.leaf(&p("post_attention_norm.weight"), &[h], DType::F32, &ones, Life::Persistent, false)?,
                wq: tape.leaf(&p("attn_q.weight"), &[nh * hd, h], DType::F32, &wq, Life::Persistent, false)?,
                wk: tape.leaf(&p("attn_k.weight"), &[nkv * hd, h], DType::F32, &wk, Life::Persistent, false)?,
                wv: tape.leaf(&p("attn_v.weight"), &[nkv * hd, h], DType::F32, &wv, Life::Persistent, false)?,
                wo: tape.leaf(&p("attn_output.weight"), &[h, nh * hd], DType::F32, &wo, Life::Persistent, false)?,
                bq: tape.leaf(&p("attn_q.bias"), &[nh * hd], DType::F32, &bq, Life::Persistent, false)?,
                bk: tape.leaf(&p("attn_k.bias"), &[nkv * hd], DType::F32, &bk, Life::Persistent, false)?,
                bv: tape.leaf(&p("attn_v.bias"), &[nkv * hd], DType::F32, &bv, Life::Persistent, false)?,
                bo: tape.leaf(&p("attn_output.bias"), &[h], DType::F32, &bo, Life::Persistent, false)?,
                sinks: tape.leaf(&p("attn_sinks.weight"), &[nh], DType::F32, &sk, Life::Persistent, false)?,
                router: tape.leaf(&p("ffn_gate_inp.weight"), &[ne, h], DType::F32, &rt, Life::Persistent, false)?,
                router_b: tape.leaf(&p("ffn_gate_inp.bias"), &[ne], DType::F32, &rb, Life::Persistent, false)?,
                exp_gate: tape.leaf_bytes(&p("ffn_gate_exps.weight"), &eg, Life::Persistent)?,
                exp_up: tape.leaf_bytes(&p("ffn_up_exps.weight"), &eu, Life::Persistent)?,
                exp_down: tape.leaf_bytes(&p("ffn_down_exps.weight"), &ed, Life::Persistent)?,
                exp_b_gate: tape.leaf(&p("ffn_gate_exps.bias"), &[ne, inter], DType::F32, &ebg, Life::Persistent, false)?,
                exp_b_up: tape.leaf(&p("ffn_up_exps.bias"), &[ne, inter], DType::F32, &ebu, Life::Persistent, false)?,
                exp_b_down: tape.leaf(&p("ffn_down_exps.bias"), &[ne, h], DType::F32, &ebd, Life::Persistent, false)?,
            },
        );
    }
    let out_norm = Some(tape.leaf("output_norm.weight", &[h], DType::F32, &ones, Life::Persistent, false)?);
    let head_v = rand_f64_rng(&mut rng, cfg.vocab * h, 0.2 / (h as f64).sqrt());
    let lm_head = Some(tape.leaf("output.weight", &[cfg.vocab, h], DType::F32, &head_v, Life::Persistent, false)?);
    Ok(GptOssBody { cfg: cfg.clone(), lo, hi, embed, layers, out_norm, lm_head })
}

fn rms_weighted<D: Device + 'static>(tape: &mut Tape<D>, x: &Tensor, w: &Tensor, eps: f64) -> Result<Tensor> {
    let xn = tape.op(Op::RmsNorm { eps }, &[x])?;
    tape.op(Op::Mul, &[&xn, w])
}

fn linear_bias<D: Device + 'static>(tape: &mut Tape<D>, x: &Tensor, w: &Tensor, b: &Tensor) -> Result<Tensor> {
    let mm = tape.op(Op::Matmul { ta: false, tb: true }, &[x, w])?;
    tape.op(Op::Add, &[&mm, b])
}

/// Stack `outs` (each `[T, H]`) in reverse order (`[outs.last(), ..., outs.first()]`) into `[S, T, H]` and RMS-norm.
fn stack_norm_states<D: Device + 'static>(tape: &mut Tape<D>, outs: &[Tensor]) -> Result<Tensor> {
    let (t_len, h) = (outs[0].shape[0], outs[0].shape[1]);
    let flat_n = t_len * h;
    let mut rev: Vec<Tensor> = outs
        .iter()
        .rev()
        .map(|o| tape.op(Op::Reshape { shape: Rc::from(vec![1usize, flat_n]) }, &[o]))
        .collect::<Result<Vec<_>>>()?;
    let mut cat = rev.remove(0);
    for nxt in rev {
        cat = tape.op(Op::Concat, &[&cat, &nxt])?;
    }
    let stacked = tape.op(Op::Reshape { shape: Rc::from(vec![outs.len(), t_len, h]) }, &[&cat])?;
    tape.op(Op::RmsNorm { eps: 1e-6 }, &[&stacked])
}

/// Top-K selection per token row (descending by logit, deterministic tie-break by smaller expert id).
fn select_topk(logits: &[f64], t_len: usize, ne: usize, top_k: usize) -> (Vec<u32>, Vec<u32>, Vec<u32>) {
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

impl GptOssLayer {
    /// Forward of one GPT-OSS layer on `tape`, optionally reading `states` through one `LayerCtrl` (passes >= 2).
    pub fn forward<D: Device + 'static>(
        &self,
        tape: &mut Tape<D>,
        x: &Tensor,
        cos_sin: &Tensor,
        cfg: &GptOssConfig,
        ctrl: Option<&LayerCtrl>,
        states: Option<&Tensor>,
    ) -> Result<Tensor> {
        let t_len = x.shape[0];
        let (h, inter, nh, nkv, hd, ne, topk) =
            (cfg.hidden, cfg.moe_inter(), cfg.n_heads, cfg.n_kv_heads, cfg.head_dim, cfg.n_experts, cfg.top_k);
        let rep = nh / nkv;

        // 1. Optional loop controllers for Q, K, V inputs (and message mix computed inside this visit)
        let (xq, xk, xv, msg_ffn) = if let (Some(lc), Some(st)) = (ctrl, states) {
            let msgs = LoopCtrls::messages_layer(tape, lc, st)?;
            let q_in = LoopCtrls::control_layer(tape, lc, x, &msgs[0], 0)?;
            let k_in = LoopCtrls::control_layer(tape, lc, x, &msgs[1], 1)?;
            let v_in = LoopCtrls::control_layer(tape, lc, x, &msgs[2], 2)?;
            (q_in, k_in, v_in, Some(msgs[3].clone()))
        } else {
            (x.clone(), x.clone(), x.clone(), None)
        };

        // 2. Attention: Q, K, V projections + YaRN RoPE
        let nq = rms_weighted(tape, &xq, &self.attn_norm, cfg.rms_eps)?;
        let nk = if ctrl.is_some() { rms_weighted(tape, &xk, &self.attn_norm, cfg.rms_eps)? } else { nq.clone() };
        let nv = if ctrl.is_some() { rms_weighted(tape, &xv, &self.attn_norm, cfg.rms_eps)? } else { nq.clone() };
        let q_lin = linear_bias(tape, &nq, &self.wq, &self.bq)?;
        let k_lin = linear_bias(tape, &nk, &self.wk, &self.bk)?;
        let v_lin = linear_bias(tape, &nv, &self.wv, &self.bv)?;
        let q3 = tape.op(Op::Reshape { shape: Rc::from(vec![t_len, nh, hd]) }, &[&q_lin])?;
        let k3 = tape.op(Op::Reshape { shape: Rc::from(vec![t_len, nkv, hd]) }, &[&k_lin])?;
        let v3 = tape.op(Op::Reshape { shape: Rc::from(vec![t_len, nkv, hd]) }, &[&v_lin])?;

        // Conditional RoPE / DroPE NoPE + global log_scaling -> [H, T, D], then evaluate attention one KV group
        // (`rep` query heads) at a time inside nested `Tape::checkpoint` so peak attention VRAM is `O(rep * T^2)`.
        let (q_htd, k_khtd) = prepare_qk_htd(tape, &q3, &k3, cos_sin, cfg, self.swa, 0)?;
        let v_khtd = tape.op(Op::Permute { perm: Rc::from(vec![1, 0, 2]) }, &[&v3])?;
        let q_flat = tape.op(Op::Reshape { shape: Rc::from(vec![nh, t_len * hd]) }, &[&q_htd])?;
        let k_flat = tape.op(Op::Reshape { shape: Rc::from(vec![nkv, t_len * hd]) }, &[&k_khtd])?;
        let v_flat = tape.op(Op::Reshape { shape: Rc::from(vec![nkv, t_len * hd]) }, &[&v_khtd])?;
        let sinks_col = tape.op(Op::Reshape { shape: Rc::from(vec![nh, 1]) }, &[&self.sinks])?;
        let scale = 1.0 / (hd as f64).sqrt();
        let kind = if self.swa {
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
        let attn_out = linear_bias(tape, &ctx, &self.wo, &self.bo)?;
        let h_mid = tape.op(Op::Add, &[x, &attn_out])?;

        // 3. Optional loop controller for FFN input
        let f_in = if let (Some(lc), Some(mf)) = (ctrl, msg_ffn.as_ref()) {
            LoopCtrls::control_layer(tape, lc, &h_mid, mf, 3)?
        } else {
            h_mid.clone()
        };
        let nf = rms_weighted(tape, &f_in, &self.post_norm, cfg.rms_eps)?;

        // 4. Routed MXFP4 MoE (exact router + top-k softmax on tape)
        let r_logits = linear_bias(tape, &nf, &self.router, &self.router_b)?; // [T, E]
        let r_vals = tape.read(&r_logits)?;
        let (exp_ids, flat_ids, tok_ids) = select_topk(&r_vals, t_len, ne, topk);
        let exp_rc: Rc<[u32]> = Rc::from(exp_ids);
        let tok_rc: Rc<[u32]> = Rc::from(tok_ids);

        // Top-k routing weights kept on tape so grad flows cleanly through router softmax
        let r_flat = tape.op(Op::Reshape { shape: Rc::from(vec![t_len * ne, 1]) }, &[&r_logits])?;
        let r_top = tape.op(Op::GetRows { ids: Rc::from(flat_ids) }, &[&r_flat])?;
        let r_tk = tape.op(Op::Reshape { shape: Rc::from(vec![t_len, topk]) }, &[&r_top])?;
        let w_tk = tape.op(Op::SoftmaxSink, &[&r_tk])?; // [T, topk]
        let w_scale = tape.op(Op::Reshape { shape: Rc::from(vec![t_len * topk, 1, 1]) }, &[&w_tk])?;

        // Gather routed token activations [T*K, H] -> packed MXFP4 gate & up [E, I, H] -> ClampSwiGlu -> packed MXFP4 down [E, H, I]
        let x_exp = tape.op(Op::GetRows { ids: tok_rc.clone() }, &[&nf])?;
        let g_mm = tape.op(Op::GroupedMatmulMxfp4 { ids: exp_rc.clone(), e: ne, n: inter, k: h }, &[&x_exp, &self.exp_gate])?;
        let gb = tape.op(Op::GetRows { ids: exp_rc.clone() }, &[&self.exp_b_gate])?;
        let g_pre = tape.op(Op::Add, &[&g_mm, &gb])?;

        let u_mm = tape.op(Op::GroupedMatmulMxfp4 { ids: exp_rc.clone(), e: ne, n: inter, k: h }, &[&x_exp, &self.exp_up])?;
        let ub = tape.op(Op::GetRows { ids: exp_rc.clone() }, &[&self.exp_b_up])?;
        let u_pre = tape.op(Op::Add, &[&u_mm, &ub])?;

        let act = tape.op(
            Op::ClampSwiGlu { gate_max: cfg.gate_max, up_lim: cfg.up_lim, alpha: cfg.swiglu_alpha },
            &[&g_pre, &u_pre],
        )?;
        let d_mm = tape.op(Op::GroupedMatmulMxfp4 { ids: exp_rc.clone(), e: ne, n: h, k: inter }, &[&act, &self.exp_down])?;
        let db = tape.op(Op::GetRows { ids: exp_rc }, &[&self.exp_b_down])?;
        let d_out = tape.op(Op::Add, &[&d_mm, &db])?; // [T*K, H]

        // Multiply each routed row by its scalar routing weight via [T*K, 1, 1] @ [T*K, 1, H]
        let d_3 = tape.op(Op::Reshape { shape: Rc::from(vec![t_len * topk, 1, h]) }, &[&d_out])?;
        let w_d3 = tape.op(Op::Bmm { ta: false, tb: false }, &[&w_scale, &d_3])?;
        let w_d = tape.op(Op::Reshape { shape: Rc::from(vec![t_len * topk, h]) }, &[&w_d3])?;

        // ScatterAdd weighted expert outputs straight onto residual `h_mid`
        tape.op(Op::ScatterAdd { ids: tok_rc }, &[&h_mid, &w_d])
    }
}

impl GptOssBody {
    /// Compute the frozen prelude (`embed` + layers `0..end_layer`, no grad) for front-cache generation.
    /// Ends the tape step after each layer so step VRAM stays bounded by a single layer regardless of sequence length.
    pub fn forward_prelude<D: Device + 'static>(&self, tape: &mut Tape<D>, token_ids: &[u32], end_layer: usize) -> Result<Vec<f32>> {
        let emb = self.embed.as_ref().expect("embed loaded for prelude");
        let t_len = token_ids.len();
        let h = self.cfg.hidden;
        let cs_vals = yarn_cos_sin(t_len, &self.cfg);
        let x0 = tape.op(Op::GetRows { ids: Rc::from(token_ids.to_vec()) }, &[emb])?;
        let mut h_vals = tape.read(&x0)?;
        tape.end_step()?;
        for il in 0..end_layer {
            let cs = tape.input("prelude_cos_sin", &[t_len, self.cfg.head_dim], DType::F32, &cs_vals)?;
            let x = tape.input("prelude_h", &[t_len, h], DType::F32, &h_vals)?;
            let out = self.layers[&il].forward(tape, &x, &cs, &self.cfg, None, None)?;
            h_vals = tape.read(&out)?;
            tape.end_step()?;
        }
        Ok(h_vals.into_iter().map(|v| v as f32).collect())
    }

    /// Run `[start, end)` for `passes` passes from cached `prelude [T, H]`, then tail `[end, n_layers)` + `output_norm`.
    /// When `checkpoint` is true, each layer visit runs inside `Tape::checkpoint` so activations are recomputed in backward.
    /// Returns `(pass_index, normed_hidden [T, H])` for each pass in `1..=passes` if `keep_passes`, else only `passes`.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_from_prelude<D: Device + 'static>(
        &self,
        tape: &mut Tape<D>,
        prelude: &Tensor,
        start: usize,
        end: usize,
        passes: usize,
        ctrls: Option<&LoopCtrls>,
        checkpoint: bool,
        keep_passes: bool,
    ) -> Result<Vec<(usize, Tensor)>> {
        let t_len = prelude.shape[0];
        let cs_vals = yarn_cos_sin(t_len, &self.cfg);
        let cs = tape.input("rope_cos_sin", &[t_len, self.cfg.head_dim], DType::F32, &cs_vals)?;
        let mut prev_outs: Vec<Tensor> = Vec::new();
        let mut finals: Vec<(usize, Tensor)> = Vec::new();

        for p in 1..=passes {
            let states = if p > 1 { Some(stack_norm_states(tape, &prev_outs)?) } else { None };
            let mut x = prelude.clone();
            let mut new_outs = Vec::with_capacity(end - start);
            for il in start..end {
                let lay = self.layers[&il].clone();
                let cfg = self.cfg.clone();
                let use_ckpt = checkpoint;
                x = if use_ckpt {
                    if let (Some(c), Some(st)) = (ctrls.filter(|_| p > 1), states.as_ref()) {
                        let mut ins = vec![x.clone(), cs.clone(), st.clone()];
                        ins.extend(c.layer_inputs(il));
                        let out = tape.checkpoint(&ins, move |tp, i| {
                            let lc = LoopCtrls::layer_from_inputs(il, &i[3..]);
                            Ok(vec![lay.forward(tp, &i[0], &i[1], &cfg, Some(&lc), Some(&i[2]))?])
                        })?;
                        out[0].clone()
                    } else {
                        let ins = vec![x.clone(), cs.clone()];
                        let out = tape.checkpoint(&ins, move |tp, i| Ok(vec![lay.forward(tp, &i[0], &i[1], &cfg, None, None)?]))?;
                        out[0].clone()
                    }
                } else {
                    let lc = ctrls.filter(|_| p > 1).map(|c| &c.layers[&il]);
                    lay.forward(tape, &x, &cs, &cfg, lc, states.as_ref())?
                };
                new_outs.push(x.clone());
            }
            prev_outs = new_outs;

            if keep_passes || p == passes {
                let mut y = x;
                for il in end..self.cfg.n_layers {
                    let lay = self.layers[&il].clone();
                    let cfg = self.cfg.clone();
                    y = if checkpoint {
                        let ins = vec![y.clone(), cs.clone()];
                        let out = tape.checkpoint(&ins, move |tp, i| Ok(vec![lay.forward(tp, &i[0], &i[1], &cfg, None, None)?]))?;
                        out[0].clone()
                    } else {
                        lay.forward(tape, &y, &cs, &cfg, None, None)?
                    };
                }
                let on = self.out_norm.as_ref().expect("out_norm loaded");
                let h_norm = rms_weighted(tape, &y, on, self.cfg.rms_eps)?;
                finals.push((p, h_norm));
            }
        }
        Ok(finals)
    }

    /// Log-prob of `targets` at positions `lo - 1 .. T - 1` via `Op::LeanHead` (chunked, never `[T, V]`).
    pub fn turn_logprobs<D: Device + 'static>(&self, tape: &mut Tape<D>, h_norm: &Tensor, lo: usize, targets: &[u32], chunk: usize) -> Result<Tensor> {
        let head = self.lm_head.as_ref().expect("lm_head loaded");
        let n_tgt = targets.len();
        let row_ids: Rc<[u32]> = Rc::from(((lo - 1) as u32..(lo - 1 + n_tgt) as u32).collect::<Vec<_>>());
        let h_slice = tape.op(Op::GetRows { ids: row_ids }, &[h_norm])?;
        tape.op(Op::LeanHead { targets: Rc::from(targets.to_vec()), chunk, cap: None }, &[&h_slice, head])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cpu::CpuDevice;
    use crate::vk::devtape::VkDevice;

    fn run_tiny_e2e<D: Device + 'static>(mut tape: Tape<D>) -> (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>) {
        let cfg = GptOssConfig::tiny();
        let body = synthetic_tiny(&cfg, 0, cfg.n_layers, &mut tape, 2026).unwrap();
        let ctrls = LoopCtrls::init_closed(&mut tape, 2, 4, 8, cfg.hidden, 77).unwrap();
        let ids: Vec<u32> = vec![3, 17, 5, 29, 11, 42, 7, 19];
        let prelude_v = body.forward_prelude(&mut tape, &ids, 2).unwrap();
        tape.end_step().unwrap();

        let prelude_f64: Vec<f64> = prelude_v.iter().map(|&v| v as f64).collect();
        // 1. Closed init identity: pass 1 == pass 2 == pass 3
        let p_in = tape.input("prelude", &[ids.len(), cfg.hidden], DType::F32, &prelude_f64).unwrap();
        let fins = body.forward_from_prelude(&mut tape, &p_in, 2, 4, 3, Some(&ctrls), false, true).unwrap();
        let h1 = tape.read(&fins[0].1).unwrap();
        let h2 = tape.read(&fins[1].1).unwrap();
        let h3 = tape.read(&fins[2].1).unwrap();
        for i in 0..h1.len() {
            assert!((h1[i] - h2[i]).abs() < 1e-5, "closed pass 2 != pass 1 at {i}: {} vs {}", h1[i], h2[i]);
            assert!((h1[i] - h3[i]).abs() < 1e-5, "closed pass 3 != pass 1 at {i}: {} vs {}", h1[i], h3[i]);
        }
        tape.end_step().unwrap();

        // 2. Checkpointed forward + LeanHead backward on pass 2 & 3 -> grads reach gain and forget!
        let p_in = tape.input("prelude", &[ids.len(), cfg.hidden], DType::F32, &prelude_f64).unwrap();
        let fins = body.forward_from_prelude(&mut tape, &p_in, 2, 4, 3, Some(&ctrls), true, true).unwrap();
        let tgt = &ids[4..];
        let lp2 = body.turn_logprobs(&mut tape, &fins[1].1, 4, tgt, 4).unwrap();
        let lp3 = body.turn_logprobs(&mut tape, &fins[2].1, 4, tgt, 4).unwrap();
        let sum_lp = tape.op(Op::Add, &[&lp2, &lp3]).unwrap();
        let seed = vec![-0.5 / tgt.len() as f64; tgt.len()];
        let lp2_v = tape.read(&lp2).unwrap();
        tape.backward(&sum_lp, Some(&seed)).unwrap();
        let dg = tape.read(&tape.grad(&ctrls.layers[&2].gain[0]).unwrap()).unwrap();
        let df = tape.read(&tape.grad(&ctrls.layers[&2].forget[0]).unwrap()).unwrap();
        assert!(dg.iter().map(|v| v.abs()).sum::<f64>() > 1e-4, "gain grad must be non-zero");
        assert!(df.iter().map(|v| v.abs()).sum::<f64>() > 1e-4, "forget grad must be non-zero");
        tape.end_step().unwrap();
        (h1, lp2_v, dg, df)
    }

    #[test]
    fn gpt_oss_tiny_cpu_closed_identity_and_checkpointed_grads() {
        let _ = run_tiny_e2e(Tape::new(CpuDevice::<f32>::new()));
    }

    #[test]
    fn gpt_oss_wide_intermediate_i_ne_h_forward_and_checkpointed_backward() {
        // Verify preset dimensions for 20B and 12L wide-expert configs
        let c20 = GptOssConfig::gpt_oss_20b();
        assert_eq!((c20.n_layers, c20.hidden, c20.n_experts, c20.moe_inter()), (24, 2880, 32, 2880));
        let c12 = GptOssConfig::gpt_oss_12l_wide();
        assert_eq!((c12.n_layers, c12.hidden, c12.n_experts, c12.moe_inter()), (12, 2880, 32, 3328));

        // H=32, I=64 (I != H, block-32 aligned MXFP4) full forward + checkpointed backward on CpuDevice
        let mut cfg = GptOssConfig::tiny();
        cfg.moe_intermediate_size = 64;
        assert_eq!(cfg.moe_inter(), 64);

        let mut tape = Tape::new(CpuDevice::<f32>::new());
        let body = synthetic_tiny(&cfg, 0, cfg.n_layers, &mut tape, 2027).unwrap();
        assert_eq!(body.layers[&0].exp_b_gate.shape, vec![cfg.n_experts, 64]);
        assert_eq!(body.layers[&0].exp_b_up.shape, vec![cfg.n_experts, 64]);
        assert_eq!(body.layers[&0].exp_b_down.shape, vec![cfg.n_experts, 32]);

        let ctrls = LoopCtrls::init_closed(&mut tape, 2, 4, 8, cfg.hidden, 99).unwrap();
        let ids: Vec<u32> = vec![1, 9, 3, 14, 22, 6, 18, 2];
        let prelude_v = body.forward_prelude(&mut tape, &ids, 2).unwrap();
        tape.end_step().unwrap();

        let prelude_f64: Vec<f64> = prelude_v.iter().map(|&v| v as f64).collect();
        let p_in = tape.input("prelude_wide", &[ids.len(), cfg.hidden], DType::F32, &prelude_f64).unwrap();
        let fins = body.forward_from_prelude(&mut tape, &p_in, 2, 4, 2, Some(&ctrls), true, true).unwrap();
        assert_eq!(fins[1].1.shape, vec![ids.len(), cfg.hidden]);

        let tgt = &ids[4..];
        let lp = body.turn_logprobs(&mut tape, &fins[1].1, 4, tgt, 4).unwrap();
        let lp_vals = tape.read(&lp).unwrap();
        assert!(lp_vals.iter().all(|v| v.is_finite()), "wide-expert logprobs must be finite");

        let seed = vec![-1.0 / tgt.len() as f64; tgt.len()];
        tape.backward(&lp, Some(&seed)).unwrap();
        let dg = tape.read(&tape.grad(&ctrls.layers[&2].gain[0]).unwrap()).unwrap();
        let df = tape.read(&tape.grad(&ctrls.layers[&2].forget[0]).unwrap()).unwrap();
        assert!(dg.iter().all(|v| v.is_finite()) && dg.iter().map(|v| v.abs()).sum::<f64>() > 1e-5);
        assert!(df.iter().all(|v| v.is_finite()) && df.iter().map(|v| v.abs()).sum::<f64>() > 1e-5);
        tape.end_step().unwrap();
    }

    #[test]
    fn drope_full_layer_is_position_invariant_and_log_scaling_matches_checkpointed_backward() {
        let cfg_drope = GptOssConfig::tiny().with_long_context(4, true, 0, 0.0);
        let cfg_rope = GptOssConfig::tiny().with_long_context(4, false, 0, 0.0);
        let mut tape = Tape::new(CpuDevice::<f32>::new());
        let body = synthetic_tiny(&cfg_drope, 0, cfg_drope.n_layers, &mut tape, 2028).unwrap();
        let emb = body.embed.as_ref().unwrap();

        // 1. DroPE NoPE on Full layer (il=1, swa=false) ignores cos_sin bit-for-bit;
        //    SWA layer (il=0, swa=true) still uses local RoPE (changing rope_base changes relative angles)!
        let ids = vec![3u32, 11, 7, 19, 25, 2];
        let cs_a = yarn_cos_sin(ids.len(), &cfg_drope);
        let mut cfg_alt_rope = cfg_drope.clone();
        cfg_alt_rope.rope_base = 10.0;
        let cs_b = yarn_cos_sin(ids.len(), &cfg_alt_rope);

        let x = tape.op(Op::GetRows { ids: Rc::from(ids.clone()) }, &[emb]).unwrap();
        let ta = tape.input("cs_a", &[ids.len(), cfg_drope.head_dim], DType::F32, &cs_a).unwrap();
        let tb = tape.input("cs_b", &[ids.len(), cfg_drope.head_dim], DType::F32, &cs_b).unwrap();

        let fwd_read = |tape: &mut Tape<CpuDevice<f32>>,
                        lay: &GptOssLayer,
                        inp: &Tensor,
                        cs: &Tensor,
                        c: &GptOssConfig|
         -> Vec<f64> {
            let out = lay.forward(tape, inp, cs, c, None, None).unwrap();
            tape.read(&out).unwrap()
        };

        let full_a = fwd_read(&mut tape, &body.layers[&1], &x, &ta, &cfg_drope);
        let full_b = fwd_read(&mut tape, &body.layers[&1], &x, &tb, &cfg_drope);
        for (i, (a, b)) in full_a.iter().zip(&full_b).enumerate() {
            assert_eq!(a.to_bits(), b.to_bits(), "DroPE Full layer must ignore RoPE table at {i}");
        }

        let swa_a = fwd_read(&mut tape, &body.layers[&0], &x, &ta, &cfg_drope);
        let swa_b = fwd_read(&mut tape, &body.layers[&0], &x, &tb, &cfg_drope);
        let swa_diff = swa_a.iter().zip(&swa_b).map(|(a, b)| (a - b).abs()).fold(0.0f64, f64::max);
        assert!(swa_diff > 1e-3, "SWA layer must keep local RoPE under DroPE (got diff={swa_diff})");
        tape.end_step().unwrap();

        // 2. Causal prefix key-permutation invariance proof on Full NoPE layer:
        //    [A, B, C, Q] vs [B, A, C, Q] yields identical last-token output on Full NoPE, but differs with RoPE!
        let ids_p1 = vec![5u32, 17, 9, 23];
        let ids_p2 = vec![17u32, 5, 9, 23];
        let cs4 = yarn_cos_sin(4, &cfg_drope);
        let tcs4 = tape.input("cs4", &[4, cfg_drope.head_dim], DType::F32, &cs4).unwrap();
        let xp1 = tape.op(Op::GetRows { ids: Rc::from(ids_p1) }, &[emb]).unwrap();
        let xp2 = tape.op(Op::GetRows { ids: Rc::from(ids_p2) }, &[emb]).unwrap();

        let n1 = fwd_read(&mut tape, &body.layers[&1], &xp1, &tcs4, &cfg_drope);
        let n2 = fwd_read(&mut tape, &body.layers[&1], &xp2, &tcs4, &cfg_drope);
        let last_off = 3 * cfg_drope.hidden;
        let nope_perm_diff = n1[last_off..]
            .iter()
            .zip(&n2[last_off..])
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f64, f64::max);
        assert!(
            nope_perm_diff < 1e-6,
            "Full NoPE layer must be invariant to causal prefix permutation (diff={nope_perm_diff})"
        );

        let r1 = fwd_read(&mut tape, &body.layers[&1], &xp1, &tcs4, &cfg_rope);
        let r2 = fwd_read(&mut tape, &body.layers[&1], &xp2, &tcs4, &cfg_rope);
        let rope_perm_diff = r1[last_off..]
            .iter()
            .zip(&r2[last_off..])
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f64, f64::max);
        assert!(rope_perm_diff > 1e-4, "RoPE control must distinguish prefix permutation (diff={rope_perm_diff})");
        tape.end_step().unwrap();

        // 3. Global log_scaling (n_floor=4, alpha=0.25) on T=10:
        //    - Positions 0..4 (n <= n_floor) match alpha=0.0 bit-for-bit
        //    - Positions 4..10 (n > n_floor) change cleanly
        //    - Checkpointed forward + backward matches uncheckpointed forward + backward!
        let cfg_ls = GptOssConfig::tiny().with_long_context(4, true, 4, 0.25);
        let mut body_ls = body.clone();
        body_ls.cfg = cfg_ls.clone();
        let ids10 = vec![1u32, 4, 9, 16, 25, 36, 49, 2, 7, 13];
        let cs10 = yarn_cos_sin(ids10.len(), &cfg_ls);
        let tcs10 = tape.input("cs10", &[ids10.len(), cfg_ls.head_dim], DType::F32, &cs10).unwrap();
        let x10 = tape.op(Op::GetRows { ids: Rc::from(ids10.clone()) }, &[emb]).unwrap();
        let out_noscale = fwd_read(&mut tape, &body.layers[&1], &x10, &tcs10, &cfg_drope);
        let out_scaled = fwd_read(&mut tape, &body.layers[&1], &x10, &tcs10, &cfg_ls);
        let h = cfg_ls.hidden;
        for i in 0..(4 * h) {
            assert_eq!(out_noscale[i].to_bits(), out_scaled[i].to_bits(), "positions <= n_floor must be bit-identical at {i}");
        }
        let tail_diff = out_noscale[4 * h..]
            .iter()
            .zip(&out_scaled[4 * h..])
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f64, f64::max);
        assert!(tail_diff > 1e-4, "positions > n_floor must reflect log_scaling (diff={tail_diff})");
        tape.end_step().unwrap();

        // Checkpointed vs uncheckpointed forward + backward parity with DroPE + log_scaling
        let ctrls = LoopCtrls::init_closed(&mut tape, 2, 4, 8, cfg_ls.hidden, 77).unwrap();
        let pre = body_ls.forward_prelude(&mut tape, &ids10, 2).unwrap();
        let pre_f64: Vec<f64> = pre.iter().map(|&v| v as f64).collect();
        let tgt = &ids10[5..];
        let seed = vec![-1.0 / tgt.len() as f64; tgt.len()];

        let p_no = tape.input("pre_no", &[ids10.len(), h], DType::F32, &pre_f64).unwrap();
        let fins_no = body_ls.forward_from_prelude(&mut tape, &p_no, 2, 4, 2, Some(&ctrls), false, false).unwrap();
        let lp_no = body_ls.turn_logprobs(&mut tape, &fins_no[0].1, 5, tgt, 4).unwrap();
        let lp_no_v = tape.read(&lp_no).unwrap();
        tape.backward(&lp_no, Some(&seed)).unwrap();
        let dg_no = tape.read(&tape.grad(&ctrls.layers[&2].gain[0]).unwrap()).unwrap();
        tape.end_step().unwrap();

        let p_ck = tape.input("pre_ck", &[ids10.len(), h], DType::F32, &pre_f64).unwrap();
        let fins_ck = body_ls.forward_from_prelude(&mut tape, &p_ck, 2, 4, 2, Some(&ctrls), true, false).unwrap();
        let lp_ck = body_ls.turn_logprobs(&mut tape, &fins_ck[0].1, 5, tgt, 4).unwrap();
        let lp_ck_v = tape.read(&lp_ck).unwrap();
        tape.backward(&lp_ck, Some(&seed)).unwrap();
        let dg_ck = tape.read(&tape.grad(&ctrls.layers[&2].gain[0]).unwrap()).unwrap();
        tape.end_step().unwrap();

        let lp_diff = lp_no_v.iter().zip(&lp_ck_v).map(|(a, b)| (a - b).abs()).fold(0.0f64, f64::max);
        let dg_diff = dg_no.iter().zip(&dg_ck).map(|(a, b)| (a - b).abs()).fold(0.0f64, f64::max);
        assert!(lp_diff < 1e-6, "log_scaling ckpt vs non-ckpt lp_diff={lp_diff}");
        assert!(dg_diff < 1e-5, "log_scaling ckpt vs non-ckpt dg_diff={dg_diff}");
    }

    #[test]
    #[ignore = "SKIPPED (not run): opens a Vulkan device; run with -- --include-ignored where one is present"]
    fn gpt_oss_tiny_vulkan_matches_cpu_end_to_end() {
        let Some(dev) = VkDevice::for_test("gpt_oss_tiny_vulkan_matches_cpu_end_to_end", 1 << 26, 1 << 26) else { return };
        let (ch, clp, cdg, cdf) = run_tiny_e2e(Tape::new(CpuDevice::<f32>::new()));
        let (vh, vlp, vdg, vdf) = run_tiny_e2e(Tape::new(dev));
        for (tag, a, b, tol) in [
            ("hidden", ch, vh, 1e-4),
            ("turn_lp", clp, vlp, 1e-4),
            ("d_gain", cdg, vdg, 1e-4),
            ("d_forget", cdf, vdf, 1e-4),
        ] {
            let max_d = a.iter().zip(&b).map(|(x, y)| (x - y).abs()).fold(0.0f64, f64::max);
            assert!(max_d < tol, "gpt_oss tiny Vulkan vs CPU {tag}: max |d| = {max_d}");
        }
    }
}
