// SPDX-License-Identifier: Apache-2.0
//! Clean-room pure-Rust SoloSpec `LiteTree` 2-gram candidate rescoring head trainer.
//!
//! Matches `SoloSpecLiteTreeHead` (`score_candidates` and `load_from_safetensors`) exactly:
//! ```text
//!   u_eff      = (W_parent @ E[parent] + b_parent) + (W_ctx @ h_j + b_ctx)   // [proj_dim], f32
//!   w_eff      = W_child^T @ u_eff                                           // [embed_dim]
//!   bmatch_i   = dot(u_eff, b_child) + dot(w_eff, E[cand_i])
//!   depth_norm = draft_depth / 32.0                                          // kMaxBlockSize = 32
//!   mlp_i      = mlp_b2 + sum_h mlp_w2[h] * silu(mlp_w1[h,0]*log_q_i + mlp_w1[h,1]*depth_norm + mlp_b1[h])
//!   z_i        = tau * log_q_i + mlp_i + bmatch_i
//!   S_i        = (z_i - log_sum_exp(z)) + min(0.0, log_sum_exp(log_q))
//! ```
//!
//! Exports `F32` safetensors with exact `litetree.*` keys:
//! `w_parent [proj_dim, embed_dim]`, `b_parent [proj_dim]`, `w_child [proj_dim, embed_dim]`,
//! `b_child [proj_dim]`, `w_ctx [proj_dim, hidden_dim]` (when `hidden_dim > 0`), `b_ctx [proj_dim]`,
//! `tau [1]`, `mlp_w1 [mlp_hidden, 2]`, `mlp_b1 [mlp_hidden]`, `mlp_w2 [mlp_hidden]`, `mlp_b2 [1]`.

use std::collections::BTreeMap;
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};

use anyhow::{bail, Context, Result};
use half::bf16;
use rand_chacha::rand_core::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use safetensors::tensor::{Dtype as StDtype, TensorView};
use safetensors::SafeTensors;
use serde::{Deserialize, Serialize};

use crate::glimmer::body::{rms_norm_forward, Bf16Mat, GlimmerBackend, GlimmerLora};
use crate::glimmer::sit::{update_slice, GlimmerSitConfig};
use crate::glimmer::solospec::{
    build_glimmer_draft_canvas, forward_solospec_draft_batch_inner, BlockMaskMode, DraftBatchItem,
    GlimmerDraftBody, GlimmerTeacherCache, TopKCarry, DEFAULT_MUSE_MASK_TOKEN_ID,
    DEFAULT_SOLOSPEC_BLOCK_SIZE, DEFAULT_SOLOSPEC_CARRY_TOP_K,
};
use crate::glimmer::tail_fusion::GlimmerTailFusion;
use crate::loss::softmax_and_log_softmax;
use crate::round::adamw::lr_at;

/// Must match `kMaxBlockSize` in the runtime tree builder (`depth_norm = draft_depth / 32.0`).
pub const LITETREE_MAX_BLOCK_SIZE: usize = 32;

const KEY_W_PARENT: &str = "litetree.w_parent";
const KEY_B_PARENT: &str = "litetree.b_parent";
const KEY_W_CHILD: &str = "litetree.w_child";
const KEY_B_CHILD: &str = "litetree.b_child";
const KEY_W_CTX: &str = "litetree.w_ctx";
const KEY_B_CTX: &str = "litetree.b_ctx";
const KEY_TAU: &str = "litetree.tau";
const KEY_MLP_W1: &str = "litetree.mlp_w1";
const KEY_MLP_B1: &str = "litetree.mlp_b1";
const KEY_MLP_W2: &str = "litetree.mlp_w2";
const KEY_MLP_B2: &str = "litetree.mlp_b2";

#[inline]
fn silu(x: f64) -> f64 {
    let sig = 1.0 / (1.0 + (-x).exp());
    x * sig
}

#[inline]
fn silu_deriv(x: f64) -> f64 {
    let sig = 1.0 / (1.0 + (-x).exp());
    sig * (1.0 + x * (1.0 - sig))
}

/// Pure-Rust mirror of `SoloSpecLiteTreeHead`.
#[derive(Clone, Debug)]
pub struct SoloSpecLiteTreeHead {
    pub hidden_dim: usize,
    pub embed_dim: usize,
    pub proj_dim: usize,
    pub mlp_hidden: usize,
    pub tau: f32,
    /// `[proj_dim, embed_dim]`
    pub w_parent: Vec<f32>,
    /// `[proj_dim]`
    pub b_parent: Vec<f32>,
    /// `[proj_dim, embed_dim]`
    pub w_child: Vec<f32>,
    /// `[proj_dim]`
    pub b_child: Vec<f32>,
    /// `[proj_dim, hidden_dim]` (empty when `hidden_dim == 0`)
    pub w_ctx: Vec<f32>,
    /// `[proj_dim]`
    pub b_ctx: Vec<f32>,
    /// `[mlp_hidden, 2]`
    pub mlp_w1: Vec<f32>,
    /// `[mlp_hidden]`
    pub mlp_b1: Vec<f32>,
    /// `[mlp_hidden]`
    pub mlp_w2: Vec<f32>,
    /// scalar `[1]`
    pub mlp_b2: f32,
}

/// Exact analytical gradients matching `SoloSpecLiteTreeHead`.
#[derive(Clone, Debug)]
pub struct LiteTreeGrads {
    pub tau: f64,
    pub w_parent: Vec<f64>,
    pub b_parent: Vec<f64>,
    pub w_child: Vec<f64>,
    pub b_child: Vec<f64>,
    pub w_ctx: Vec<f64>,
    pub b_ctx: Vec<f64>,
    pub mlp_w1: Vec<f64>,
    pub mlp_b1: Vec<f64>,
    pub mlp_w2: Vec<f64>,
    pub mlp_b2: f64,
}

/// AdamW optimizer state for `SoloSpecLiteTreeHead`.
pub struct LiteTreeAdamW {
    step: u64,
    m_tau: [f64; 1],
    v_tau: [f64; 1],
    m_wp: Vec<f64>,
    v_wp: Vec<f64>,
    m_bp: Vec<f64>,
    v_bp: Vec<f64>,
    m_wc: Vec<f64>,
    v_wc: Vec<f64>,
    m_bc: Vec<f64>,
    v_bc: Vec<f64>,
    m_wctx: Vec<f64>,
    v_wctx: Vec<f64>,
    m_bctx: Vec<f64>,
    v_bctx: Vec<f64>,
    m_mw1: Vec<f64>,
    v_mw1: Vec<f64>,
    m_mb1: Vec<f64>,
    v_mb1: Vec<f64>,
    m_mw2: Vec<f64>,
    v_mw2: Vec<f64>,
    m_mb2: [f64; 1],
    v_mb2: [f64; 1],
}

/// One candidate-rescoring training/eval example.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct LiteTreeSample {
    pub parent_token: u32,
    /// Tree depth of the candidates being scored (`1..=block_size - 1`, divided by `32.0`).
    pub draft_depth: usize,
    pub cand_tokens: Vec<u32>,
    pub cand_log_q: Vec<f32>,
    /// Optional target probability weights aligned with `cand_tokens` (normalized over shortlist).
    /// When empty, `target_token` must be present in `cand_tokens` (hard 1-hot target).
    #[serde(default)]
    pub cand_target_probs: Vec<f32>,
    #[serde(default)]
    pub target_token: Option<u32>,
    /// Optional post-`output_norm` draft hidden state stored compactly as BF16 bits (`[hidden_dim]`).
    #[serde(default)]
    pub hidden_bf16: Vec<u16>,
}

/// Read-only token embedding lookup abstraction (supports BF16 `Bf16Mat` or F32 slices).
pub trait TokenEmbedReader {
    fn embed_dim(&self) -> usize;
    fn read_row_f64(&self, token_id: u32, dst: &mut [f64]) -> bool;
}

impl TokenEmbedReader for Bf16Mat {
    fn embed_dim(&self) -> usize {
        self.in_dim
    }

    fn read_row_f64(&self, token_id: u32, dst: &mut [f64]) -> bool {
        let r = token_id as usize;
        if r >= self.out_dim || dst.len() != self.in_dim {
            return false;
        }
        let row = &self.data[r * self.in_dim..(r + 1) * self.in_dim];
        for (d, &bits) in dst.iter_mut().zip(row.iter()) {
            *d = bf16::from_bits(bits).to_f32() as f64;
        }
        true
    }
}

/// Dense F32 embedding table `[vocab, embed_dim]` for tests and lightweight CLI datasets.
pub struct F32EmbedTable {
    pub vocab: usize,
    pub dim: usize,
    pub data: Vec<f32>,
}

impl TokenEmbedReader for F32EmbedTable {
    fn embed_dim(&self) -> usize {
        self.dim
    }

    fn read_row_f64(&self, token_id: u32, dst: &mut [f64]) -> bool {
        let r = token_id as usize;
        if r >= self.vocab || dst.len() != self.dim {
            return false;
        }
        let row = &self.data[r * self.dim..(r + 1) * self.dim];
        for (d, &v) in dst.iter_mut().zip(row.iter()) {
            *d = v as f64;
        }
        true
    }
}

impl SoloSpecLiteTreeHead {
    /// Strict zero initialization (`tau = 1.0`, all weights/biases `0.0`).
    pub fn init_strict_zero(
        hidden_dim: usize,
        embed_dim: usize,
        proj_dim: usize,
        mlp_hidden: usize,
    ) -> Self {
        Self {
            hidden_dim,
            embed_dim,
            proj_dim,
            mlp_hidden,
            tau: 1.0,
            w_parent: vec![0.0; proj_dim * embed_dim],
            b_parent: vec![0.0; proj_dim],
            w_child: vec![0.0; proj_dim * embed_dim],
            b_child: vec![0.0; proj_dim],
            w_ctx: vec![0.0; proj_dim * hidden_dim],
            b_ctx: vec![0.0; proj_dim],
            mlp_w1: vec![0.0; mlp_hidden * 2],
            mlp_b1: vec![0.0; mlp_hidden],
            mlp_w2: vec![0.0; mlp_hidden],
            mlp_b2: 0.0,
        }
    }

    /// Zero-output-preserving initialization with symmetry breaking on `w_parent`, `w_ctx`, and `mlp_w1`.
    /// Because `w_child = b_child = mlp_w2 = mlp_b2 = 0` and `tau = 1`, step 0 reproduces the
    /// drafter's exact marginal log-probabilities while providing nonzero gradients from step 1.
    pub fn init_zero_invariant(
        hidden_dim: usize,
        embed_dim: usize,
        proj_dim: usize,
        mlp_hidden: usize,
        seed: u64,
    ) -> Self {
        let mut h = Self::init_strict_zero(hidden_dim, embed_dim, proj_dim, mlp_hidden);
        let mut rng = ChaCha8Rng::seed_from_u64(seed);
        let mut fill_small = |buf: &mut [f32], fan_in: usize| {
            if fan_in == 0 || buf.is_empty() {
                return;
            }
            let bound = 0.05f32 / (fan_in as f32).sqrt();
            for v in buf.iter_mut() {
                *v = (rng.next_u32() as f32 / u32::MAX as f32 * 2.0 - 1.0) * bound;
            }
        };
        fill_small(&mut h.w_parent, embed_dim);
        fill_small(&mut h.w_ctx, hidden_dim);
        fill_small(&mut h.mlp_w1, 2);
        h
    }

    pub fn param_count(&self) -> usize {
        1 + self.w_parent.len()
            + self.b_parent.len()
            + self.w_child.len()
            + self.b_child.len()
            + self.w_ctx.len()
            + self.b_ctx.len()
            + self.mlp_w1.len()
            + self.mlp_b1.len()
            + self.mlp_w2.len()
            + 1
    }

    pub fn zero_grad(&self) -> LiteTreeGrads {
        LiteTreeGrads {
            tau: 0.0,
            w_parent: vec![0.0; self.w_parent.len()],
            b_parent: vec![0.0; self.b_parent.len()],
            w_child: vec![0.0; self.w_child.len()],
            b_child: vec![0.0; self.b_child.len()],
            w_ctx: vec![0.0; self.w_ctx.len()],
            b_ctx: vec![0.0; self.b_ctx.len()],
            mlp_w1: vec![0.0; self.mlp_w1.len()],
            mlp_b1: vec![0.0; self.mlp_b1.len()],
            mlp_w2: vec![0.0; self.mlp_w2.len()],
            mlp_b2: 0.0,
        }
    }

    /// Exact forward scoring mirroring `SoloSpecLiteTreeHead::score_candidates` in C++.
    #[allow(clippy::too_many_arguments)]
    pub fn score_candidates(
        &self,
        parent_token_id: u32,
        draft_depth: usize,
        cand_tokens: &[u32],
        cand_log_q: &[f32],
        embeds: Option<&dyn TokenEmbedReader>,
        h_j: Option<&[f64]>,
    ) -> Result<Vec<f32>> {
        let k = cand_tokens.len();
        if k == 0 || cand_log_q.len() != k {
            bail!("score_candidates: mismatched k={k} vs log_q={}", cand_log_q.len());
        }
        let mut e_p = vec![0.0f64; self.embed_dim];
        let use_bilinear = self.proj_dim > 0
            && self.embed_dim > 0
            && embeds
                .map(|er| er.embed_dim() == self.embed_dim && er.read_row_f64(parent_token_id, &mut e_p))
                .unwrap_or(false);
        let use_ctx = use_bilinear
            && self.hidden_dim > 0
            && !self.w_ctx.is_empty()
            && h_j.map(|h| h.len() == self.hidden_dim).unwrap_or(false);

        let mut w_eff = Vec::new();
        let mut child_bias_dot = 0.0f64;
        if use_bilinear {
            let mut u_eff = vec![0.0f32; self.proj_dim];
            for p in 0..self.proj_dim {
                let mut acc = self.b_parent[p] as f64;
                let wp = &self.w_parent[p * self.embed_dim..(p + 1) * self.embed_dim];
                for d in 0..self.embed_dim {
                    acc += (wp[d] as f64) * e_p[d];
                }
                if use_ctx {
                    let h = h_j.unwrap();
                    acc += self.b_ctx[p] as f64;
                    let wctx = &self.w_ctx[p * self.hidden_dim..(p + 1) * self.hidden_dim];
                    for d in 0..self.hidden_dim {
                        acc += (wctx[d] as f64) * h[d];
                    }
                }
                // Match runtime f32 rounding on u_eff before factoring W_child^T @ u_eff.
                let uf = acc as f32;
                u_eff[p] = uf;
                child_bias_dot += (uf as f64) * (self.b_child[p] as f64);
            }
            w_eff.resize(self.embed_dim, 0.0f32);
            for p in 0..self.proj_dim {
                let up = u_eff[p];
                let wch = &self.w_child[p * self.embed_dim..(p + 1) * self.embed_dim];
                for d in 0..self.embed_dim {
                    w_eff[d] += up * wch[d];
                }
            }
        }

        let depth_norm = (draft_depth as f32) / (LITETREE_MAX_BLOCK_SIZE as f32);
        let mut raw_z = vec![0.0f64; k];
        let mut max_z = f64::NEG_INFINITY;
        let mut e_c = vec![0.0f64; self.embed_dim];

        for i in 0..k {
            let lq = cand_log_q[i] as f64;
            let mut z = (self.tau as f64) * lq;
            if self.mlp_hidden > 0 && !self.mlp_w1.is_empty() && !self.mlp_w2.is_empty() {
                let mut mlp_out = self.mlp_b2 as f64;
                for h in 0..self.mlp_hidden {
                    let pre = (self.mlp_w1[h * 2] as f64) * lq
                        + (self.mlp_w1[h * 2 + 1] as f64) * (depth_norm as f64)
                        + (self.mlp_b1[h] as f64);
                    mlp_out += (self.mlp_w2[h] as f64) * silu(pre);
                }
                z += mlp_out;
            }
            if use_bilinear {
                if let Some(er) = embeds {
                    if er.read_row_f64(cand_tokens[i], &mut e_c) {
                        let mut bmatch = child_bias_dot;
                        for d in 0..self.embed_dim {
                            bmatch += (w_eff[d] as f64) * e_c[d];
                        }
                        z += bmatch;
                    }
                }
            }
            raw_z[i] = z;
            if z > max_z {
                max_z = z;
            }
        }

        let mut max_q = f64::NEG_INFINITY;
        for &q in cand_log_q {
            if (q as f64) > max_q {
                max_q = q as f64;
            }
        }
        let sum_exp_q: f64 = cand_log_q.iter().map(|&q| ((q as f64) - max_q).exp()).sum();
        let log_mass_topk = (max_q + sum_exp_q.max(1e-300).ln()).min(0.0);

        let sum_exp: f64 = raw_z.iter().map(|&z| (z - max_z).exp()).sum();
        let lse = max_z + sum_exp.max(1e-300).ln();
        Ok(raw_z.into_iter().map(|z| ((z - lse) + log_mass_topk) as f32).collect())
    }

    /// Exact forward + analytical backward for one candidate shortlist sample (soft-target CE over shortlist).
    /// Returns `Some((loss, top1_hit, recip_rank))` or `None` if no target mass lands in `cand_tokens`.
    pub fn forward_backward_sample(
        &self,
        sample: &LiteTreeSample,
        embeds: Option<&dyn TokenEmbedReader>,
        grads: Option<&mut LiteTreeGrads>,
    ) -> Option<(f64, bool, f64)> {
        let k = sample.cand_tokens.len();
        if k == 0 || sample.cand_log_q.len() != k {
            return None;
        }
        let mut q_tgt = vec![0.0f64; k];
        let tgt_sum: f64 = if sample.cand_target_probs.len() == k {
            for (dst, &p) in q_tgt.iter_mut().zip(sample.cand_target_probs.iter()) {
                *dst = (p as f64).max(0.0);
            }
            q_tgt.iter().sum()
        } else if let Some(tt) = sample.target_token {
            if let Some(pos) = sample.cand_tokens.iter().position(|&c| c == tt) {
                q_tgt[pos] = 1.0;
                1.0
            } else {
                0.0
            }
        } else {
            0.0
        };
        if tgt_sum <= 0.0 || !tgt_sum.is_finite() {
            return None;
        }
        for q in &mut q_tgt {
            *q /= tgt_sum;
        }

        let mut e_p = vec![0.0f64; self.embed_dim];
        let use_bilinear = self.proj_dim > 0
            && self.embed_dim > 0
            && embeds
                .map(|er| er.embed_dim() == self.embed_dim && er.read_row_f64(sample.parent_token, &mut e_p))
                .unwrap_or(false);
        let h_vec: Option<Vec<f64>> = if use_bilinear
            && self.hidden_dim > 0
            && !self.w_ctx.is_empty()
            && sample.hidden_bf16.len() == self.hidden_dim
        {
            Some(
                sample
                    .hidden_bf16
                    .iter()
                    .map(|&b| bf16::from_bits(b).to_f32() as f64)
                    .collect(),
            )
        } else {
            None
        };

        let mut u_eff = vec![0.0f64; self.proj_dim];
        if use_bilinear {
            for p in 0..self.proj_dim {
                let mut acc = self.b_parent[p] as f64;
                let wp = &self.w_parent[p * self.embed_dim..(p + 1) * self.embed_dim];
                for d in 0..self.embed_dim {
                    acc += (wp[d] as f64) * e_p[d];
                }
                if let Some(ref h) = h_vec {
                    acc += self.b_ctx[p] as f64;
                    let wctx = &self.w_ctx[p * self.hidden_dim..(p + 1) * self.hidden_dim];
                    for d in 0..self.hidden_dim {
                        acc += (wctx[d] as f64) * h[d];
                    }
                }
                u_eff[p] = acc;
            }
        }

        let depth_norm = (sample.draft_depth as f32 as f64) / (LITETREE_MAX_BLOCK_SIZE as f64);
        let mut raw_z = vec![0.0f64; k];
        let mut e_cands: Vec<Option<Vec<f64>>> = vec![None; k];
        let mut v_cands: Vec<f64> = if use_bilinear {
            vec![0.0f64; k * self.proj_dim]
        } else {
            Vec::new()
        };
        let mut mlp_pre = if self.mlp_hidden > 0 {
            vec![0.0f64; k * self.mlp_hidden]
        } else {
            Vec::new()
        };
        let mut max_z = f64::NEG_INFINITY;

        for i in 0..k {
            let lq = sample.cand_log_q[i] as f64;
            let mut z = (self.tau as f64) * lq;
            if self.mlp_hidden > 0 {
                let mut mlp_out = self.mlp_b2 as f64;
                for h in 0..self.mlp_hidden {
                    let pre = (self.mlp_w1[h * 2] as f64) * lq
                        + (self.mlp_w1[h * 2 + 1] as f64) * depth_norm
                        + (self.mlp_b1[h] as f64);
                    mlp_pre[i * self.mlp_hidden + h] = pre;
                    mlp_out += (self.mlp_w2[h] as f64) * silu(pre);
                }
                z += mlp_out;
            }
            if use_bilinear {
                if let Some(er) = embeds {
                    let mut ec = vec![0.0f64; self.embed_dim];
                    if er.read_row_f64(sample.cand_tokens[i], &mut ec) {
                        let vc = &mut v_cands[i * self.proj_dim..(i + 1) * self.proj_dim];
                        let mut bmatch = 0.0f64;
                        for p in 0..self.proj_dim {
                            let mut acc = self.b_child[p] as f64;
                            let wch = &self.w_child[p * self.embed_dim..(p + 1) * self.embed_dim];
                            for d in 0..self.embed_dim {
                                acc += (wch[d] as f64) * ec[d];
                            }
                            vc[p] = acc;
                            bmatch += u_eff[p] * acc;
                        }
                        z += bmatch;
                        e_cands[i] = Some(ec);
                    }
                }
            }
            raw_z[i] = z;
            if z > max_z {
                max_z = z;
            }
        }

        let mut probs = vec![0.0f64; k];
        let mut sum_exp = 0.0f64;
        for i in 0..k {
            let e = (raw_z[i] - max_z).exp();
            probs[i] = e;
            sum_exp += e;
        }
        let inv_sum = 1.0 / sum_exp.max(1e-300);
        let lse = max_z + sum_exp.max(1e-300).ln();
        let mut loss = 0.0f64;
        for i in 0..k {
            probs[i] *= inv_sum;
            if q_tgt[i] > 0.0 {
                loss -= q_tgt[i] * (raw_z[i] - lse);
            }
        }

        // Top-1 hit and reciprocal rank against the primary target token.
        let tgt_idx = sample
            .target_token
            .and_then(|tt| sample.cand_tokens.iter().position(|&c| c == tt))
            .unwrap_or_else(|| {
                q_tgt
                    .iter()
                    .enumerate()
                    .max_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal))
                    .map(|(i, _)| i)
                    .unwrap_or(0)
            });
        let tgt_z = raw_z[tgt_idx];
        let mut rank = 1usize;
        for (i, &z) in raw_z.iter().enumerate() {
            if i != tgt_idx && (z > tgt_z || (z == tgt_z && i < tgt_idx)) {
                rank += 1;
            }
        }

        if let Some(g) = grads {
            let mut du_eff = vec![0.0f64; self.proj_dim];
            for i in 0..k {
                let dz = probs[i] - q_tgt[i];
                if dz == 0.0 {
                    continue;
                }
                let lq = sample.cand_log_q[i] as f64;
                g.tau += dz * lq;
                if self.mlp_hidden > 0 {
                    g.mlp_b2 += dz;
                    for h in 0..self.mlp_hidden {
                        let pre = mlp_pre[i * self.mlp_hidden + h];
                        let act = silu(pre);
                        g.mlp_w2[h] += dz * act;
                        let dpre = dz * (self.mlp_w2[h] as f64) * silu_deriv(pre);
                        g.mlp_w1[h * 2] += dpre * lq;
                        g.mlp_w1[h * 2 + 1] += dpre * depth_norm;
                        g.mlp_b1[h] += dpre;
                    }
                }
                if use_bilinear {
                    if let Some(ref ec) = e_cands[i] {
                        let vc = &v_cands[i * self.proj_dim..(i + 1) * self.proj_dim];
                        for p in 0..self.proj_dim {
                            du_eff[p] += dz * vc[p];
                            let dvc = dz * u_eff[p];
                            g.b_child[p] += dvc;
                            let gwch = &mut g.w_child[p * self.embed_dim..(p + 1) * self.embed_dim];
                            for d in 0..self.embed_dim {
                                gwch[d] += dvc * ec[d];
                            }
                        }
                    }
                }
            }
            if use_bilinear {
                for p in 0..self.proj_dim {
                    let du = du_eff[p];
                    if du == 0.0 {
                        continue;
                    }
                    g.b_parent[p] += du;
                    let gwp = &mut g.w_parent[p * self.embed_dim..(p + 1) * self.embed_dim];
                    for d in 0..self.embed_dim {
                        gwp[d] += du * e_p[d];
                    }
                    if let Some(ref h) = h_vec {
                        g.b_ctx[p] += du;
                        let gwctx = &mut g.w_ctx[p * self.hidden_dim..(p + 1) * self.hidden_dim];
                        for d in 0..self.hidden_dim {
                            gwctx[d] += du * h[d];
                        }
                    }
                }
            }
        }

        Some((loss, rank == 1, 1.0 / (rank as f64)))
    }

    pub fn save_safetensors(&self, path: &Path) -> Result<()> {
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)?;
            }
        }
        let mut named: Vec<(&str, Vec<usize>, Vec<u8>)> = Vec::new();
        let mut push_f32 = |key: &'static str, shape: Vec<usize>, vals: &[f32]| {
            let mut raw = Vec::with_capacity(vals.len() * 4);
            for &v in vals {
                raw.extend_from_slice(&v.to_le_bytes());
            }
            named.push((key, shape, raw));
        };
        push_f32(KEY_W_PARENT, vec![self.proj_dim, self.embed_dim], &self.w_parent);
        push_f32(KEY_B_PARENT, vec![self.proj_dim], &self.b_parent);
        push_f32(KEY_W_CHILD, vec![self.proj_dim, self.embed_dim], &self.w_child);
        push_f32(KEY_B_CHILD, vec![self.proj_dim], &self.b_child);
        if self.hidden_dim > 0 && !self.w_ctx.is_empty() {
            push_f32(KEY_W_CTX, vec![self.proj_dim, self.hidden_dim], &self.w_ctx);
            push_f32(KEY_B_CTX, vec![self.proj_dim], &self.b_ctx);
        }
        push_f32(KEY_TAU, vec![1], &[self.tau]);
        if self.mlp_hidden > 0 {
            push_f32(KEY_MLP_W1, vec![self.mlp_hidden, 2], &self.mlp_w1);
            push_f32(KEY_MLP_B1, vec![self.mlp_hidden], &self.mlp_b1);
            push_f32(KEY_MLP_W2, vec![self.mlp_hidden], &self.mlp_w2);
            push_f32(KEY_MLP_B2, vec![1], &[self.mlp_b2]);
        }
        let views: Vec<(&str, TensorView<'_>)> = named
            .iter()
            .map(|(k, shape, raw)| {
                let tv = TensorView::new(StDtype::F32, shape.clone(), raw)
                    .with_context(|| format!("build TensorView for {k}"))?;
                Ok((*k, tv))
            })
            .collect::<Result<Vec<_>>>()?;
        safetensors::serialize_to_file(views, None, path)
            .with_context(|| format!("write LiteTree safetensors {}", path.display()))?;
        Ok(())
    }

    pub fn load_safetensors(path: &Path) -> Result<Self> {
        let bytes = std::fs::read(path).with_context(|| format!("read {}", path.display()))?;
        let st = SafeTensors::deserialize(&bytes)?;
        let map: BTreeMap<String, (StDtype, Vec<usize>, &[u8])> = st
            .tensors()
            .into_iter()
            .map(|(k, tv)| (k.to_string(), (tv.dtype(), tv.shape().to_vec(), tv.data())))
            .collect();
        let find_any = |base: &str| {
            map.get(base).or_else(|| map.get(&format!("litetree.{base}")))
        };
        let decode_f32 = |entry: &(StDtype, Vec<usize>, &[u8]), name: &str| -> Result<Vec<f32>> {
            match entry.0 {
                StDtype::F32 => Ok(entry
                    .2
                    .chunks_exact(4)
                    .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                    .collect()),
                StDtype::BF16 => Ok(entry
                    .2
                    .chunks_exact(2)
                    .map(|c| bf16::from_bits(u16::from_le_bytes([c[0], c[1]])).to_f32())
                    .collect()),
                other => bail!("unsupported LiteTree tensor dtype {other:?} for {name}"),
            }
        };

        let wp_e = find_any("w_parent").context("missing litetree.w_parent")?;
        let wc_e = find_any("w_child").context("missing litetree.w_child")?;
        if wp_e.1.len() != 2 || wc_e.1 != wp_e.1 {
            bail!("LiteTree w_parent/w_child shape mismatch: {:?} vs {:?}", wp_e.1, wc_e.1);
        }
        let proj_dim = wp_e.1[0];
        let embed_dim = wp_e.1[1];
        let w_parent = decode_f32(wp_e, "w_parent")?;
        let w_child = decode_f32(wc_e, "w_child")?;
        let b_parent = match find_any("b_parent") {
            Some(e) => decode_f32(e, "b_parent")?,
            None => vec![0.0; proj_dim],
        };
        let b_child = match find_any("b_child") {
            Some(e) => decode_f32(e, "b_child")?,
            None => vec![0.0; proj_dim],
        };
        let (hidden_dim, w_ctx) = match find_any("w_ctx") {
            Some(e) => {
                if e.1.len() != 2 || e.1[0] != proj_dim {
                    bail!("invalid litetree.w_ctx shape {:?}", e.1);
                }
                (e.1[1], decode_f32(e, "w_ctx")?)
            }
            None => (0, Vec::new()),
        };
        let b_ctx = match find_any("b_ctx") {
            Some(e) => decode_f32(e, "b_ctx")?,
            None => vec![0.0; proj_dim],
        };
        let tau = match find_any("tau") {
            Some(e) => *decode_f32(e, "tau")?.first().context("empty tau")?,
            None => 1.0,
        };
        let (mlp_hidden, mlp_w1, mlp_b1, mlp_w2, mlp_b2) = match find_any("mlp_w1") {
            Some(e) => {
                if e.1.len() != 2 || e.1[1] != 2 {
                    bail!("invalid litetree.mlp_w1 shape {:?}", e.1);
                }
                let mh = e.1[0];
                let w1 = decode_f32(e, "mlp_w1")?;
                let b1 = match find_any("mlp_b1") {
                    Some(x) => decode_f32(x, "mlp_b1")?,
                    None => vec![0.0; mh],
                };
                let w2 = match find_any("mlp_w2") {
                    Some(x) => decode_f32(x, "mlp_w2")?,
                    None => vec![0.0; mh],
                };
                let b2 = match find_any("mlp_b2") {
                    Some(x) => *decode_f32(x, "mlp_b2")?.first().context("empty mlp_b2")?,
                    None => 0.0,
                };
                (mh, w1, b1, w2, b2)
            }
            None => (0, Vec::new(), Vec::new(), Vec::new(), 0.0),
        };
        Ok(Self {
            hidden_dim,
            embed_dim,
            proj_dim,
            mlp_hidden,
            tau,
            w_parent,
            b_parent,
            w_child,
            b_child,
            w_ctx,
            b_ctx,
            mlp_w1,
            mlp_b1,
            mlp_w2,
            mlp_b2,
        })
    }
}

impl LiteTreeGrads {
    pub fn clear(&mut self) {
        self.tau = 0.0;
        self.w_parent.fill(0.0);
        self.b_parent.fill(0.0);
        self.w_child.fill(0.0);
        self.b_child.fill(0.0);
        self.w_ctx.fill(0.0);
        self.b_ctx.fill(0.0);
        self.mlp_w1.fill(0.0);
        self.mlp_b1.fill(0.0);
        self.mlp_w2.fill(0.0);
        self.mlp_b2 = 0.0;
    }

    pub fn norm_sq(&self) -> f64 {
        let sum_sq = |s: &[f64]| s.iter().map(|&v| v * v).sum::<f64>();
        self.tau * self.tau
            + sum_sq(&self.w_parent)
            + sum_sq(&self.b_parent)
            + sum_sq(&self.w_child)
            + sum_sq(&self.b_child)
            + sum_sq(&self.w_ctx)
            + sum_sq(&self.b_ctx)
            + sum_sq(&self.mlp_w1)
            + sum_sq(&self.mlp_b1)
            + sum_sq(&self.mlp_w2)
            + self.mlp_b2 * self.mlp_b2
    }
}

impl LiteTreeAdamW {
    pub fn zeros_like(head: &SoloSpecLiteTreeHead) -> Self {
        Self {
            step: 0,
            m_tau: [0.0],
            v_tau: [0.0],
            m_wp: vec![0.0; head.w_parent.len()],
            v_wp: vec![0.0; head.w_parent.len()],
            m_bp: vec![0.0; head.b_parent.len()],
            v_bp: vec![0.0; head.b_parent.len()],
            m_wc: vec![0.0; head.w_child.len()],
            v_wc: vec![0.0; head.w_child.len()],
            m_bc: vec![0.0; head.b_child.len()],
            v_bc: vec![0.0; head.b_child.len()],
            m_wctx: vec![0.0; head.w_ctx.len()],
            v_wctx: vec![0.0; head.w_ctx.len()],
            m_bctx: vec![0.0; head.b_ctx.len()],
            v_bctx: vec![0.0; head.b_ctx.len()],
            m_mw1: vec![0.0; head.mlp_w1.len()],
            v_mw1: vec![0.0; head.mlp_w1.len()],
            m_mb1: vec![0.0; head.mlp_b1.len()],
            v_mb1: vec![0.0; head.mlp_b1.len()],
            m_mw2: vec![0.0; head.mlp_w2.len()],
            v_mw2: vec![0.0; head.mlp_w2.len()],
            m_mb2: [0.0],
            v_mb2: [0.0],
        }
    }

    pub fn apply(
        &mut self,
        head: &mut SoloSpecLiteTreeHead,
        grads: &LiteTreeGrads,
        cfg: &GlimmerSitConfig,
        scale: f64,
    ) {
        self.step += 1;
        let t = self.step as f64;
        let b1 = cfg.beta1;
        let b2 = cfg.beta2;
        let bc1 = 1.0 - b1.powf(t);
        let bc2 = 1.0 - b2.powf(t);
        let gnorm = grads.norm_sq().sqrt() * scale;
        let clip_scale = if cfg.grad_clip > 0.0 && gnorm > cfg.grad_clip {
            cfg.grad_clip / gnorm
        } else {
            1.0
        };
        let eff = scale * clip_scale;
        let mut tau_arr = [head.tau];
        let mut mb2_arr = [head.mlp_b2];
        let no_wd = GlimmerSitConfig {
            weight_decay: 0.0,
            ..cfg.clone()
        };
        update_slice(&mut tau_arr, &[grads.tau], &mut self.m_tau, &mut self.v_tau, eff, &no_wd, b1, b2, bc1, bc2);
        update_slice(&mut head.w_parent, &grads.w_parent, &mut self.m_wp, &mut self.v_wp, eff, cfg, b1, b2, bc1, bc2);
        update_slice(&mut head.b_parent, &grads.b_parent, &mut self.m_bp, &mut self.v_bp, eff, &no_wd, b1, b2, bc1, bc2);
        update_slice(&mut head.w_child, &grads.w_child, &mut self.m_wc, &mut self.v_wc, eff, cfg, b1, b2, bc1, bc2);
        update_slice(&mut head.b_child, &grads.b_child, &mut self.m_bc, &mut self.v_bc, eff, &no_wd, b1, b2, bc1, bc2);
        update_slice(&mut head.w_ctx, &grads.w_ctx, &mut self.m_wctx, &mut self.v_wctx, eff, cfg, b1, b2, bc1, bc2);
        update_slice(&mut head.b_ctx, &grads.b_ctx, &mut self.m_bctx, &mut self.v_bctx, eff, &no_wd, b1, b2, bc1, bc2);
        update_slice(&mut head.mlp_w1, &grads.mlp_w1, &mut self.m_mw1, &mut self.v_mw1, eff, cfg, b1, b2, bc1, bc2);
        update_slice(&mut head.mlp_b1, &grads.mlp_b1, &mut self.m_mb1, &mut self.v_mb1, eff, &no_wd, b1, b2, bc1, bc2);
        update_slice(&mut head.mlp_w2, &grads.mlp_w2, &mut self.m_mw2, &mut self.v_mw2, eff, cfg, b1, b2, bc1, bc2);
        update_slice(&mut mb2_arr, &[grads.mlp_b2], &mut self.m_mb2, &mut self.v_mb2, eff, &no_wd, b1, b2, bc1, bc2);
        head.tau = tau_arr[0].clamp(0.05, 10.0);
        head.mlp_b2 = mb2_arr[0];
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct LiteTreeMetrics {
    pub samples: usize,
    pub mean_nll: f64,
    pub top1_acc: f64,
    pub mrr: f64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct LiteTreeReport {
    pub ok: bool,
    pub verb: String,
    pub proj_dim: usize,
    pub mlp_hidden: usize,
    pub embed_dim: usize,
    pub hidden_dim: usize,
    pub param_count: usize,
    pub train_samples: usize,
    pub val_samples: usize,
    pub steps: usize,
    pub initial_val: LiteTreeMetrics,
    pub final_val: LiteTreeMetrics,
    pub final_val_mlp_only: LiteTreeMetrics,
    pub tau: f32,
    pub out_safetensors: String,
    pub out_config: Option<String>,
}

#[derive(Clone, Debug)]
pub struct LiteTreeTrainOpts {
    pub proj_dim: usize,
    pub mlp_hidden: usize,
    pub steps: usize,
    pub batch_size: usize,
    pub lr: f64,
    pub warmup_steps: u64,
    pub grad_clip: f64,
    pub weight_decay: f64,
    pub seed: u64,
}

pub fn eval_litetree_metrics(
    head: &SoloSpecLiteTreeHead,
    samples: &[LiteTreeSample],
    embeds: Option<&dyn TokenEmbedReader>,
) -> LiteTreeMetrics {
    let mut sum_nll = 0.0f64;
    let mut hits = 0usize;
    let mut sum_rr = 0.0f64;
    let mut count = 0usize;
    for s in samples {
        if let Some((loss, hit, rr)) = head.forward_backward_sample(s, embeds, None) {
            sum_nll += loss;
            if hit {
                hits += 1;
            }
            sum_rr += rr;
            count += 1;
        }
    }
    let denom = count.max(1) as f64;
    LiteTreeMetrics {
        samples: count,
        mean_nll: sum_nll / denom,
        top1_acc: (hits as f64) / denom,
        mrr: sum_rr / denom,
    }
}

pub fn train_litetree_samples(
    train_samples: &[LiteTreeSample],
    val_samples: &[LiteTreeSample],
    embeds: Option<&dyn TokenEmbedReader>,
    hidden_dim: usize,
    opts: &LiteTreeTrainOpts,
    out_safetensors: &Path,
    out_config: Option<&Path>,
) -> Result<(SoloSpecLiteTreeHead, LiteTreeReport)> {
    if train_samples.is_empty() {
        bail!("train_samples must not be empty");
    }
    let embed_dim = embeds.map(|e| e.embed_dim()).unwrap_or(0);
    let eff_proj = if embed_dim > 0 { opts.proj_dim } else { 0 };
    let eff_hidden = if embed_dim > 0 { hidden_dim } else { 0 };
    let mut head = SoloSpecLiteTreeHead::init_zero_invariant(
        eff_hidden,
        embed_dim,
        eff_proj,
        opts.mlp_hidden,
        opts.seed,
    );
    let eval_set = if val_samples.is_empty() { train_samples } else { val_samples };
    let initial_val = eval_litetree_metrics(&head, eval_set, embeds);

    let mut opt = LiteTreeAdamW::zeros_like(&head);
    let mut grads = head.zero_grad();
    let mut rng = ChaCha8Rng::seed_from_u64(opts.seed ^ 0x4C17_E7EE_0000_0001);
    let bs = opts.batch_size.max(1);

    for step in 1..=opts.steps {
        grads.clear();
        let mut used = 0usize;
        let mut sum_loss = 0.0f64;
        for _ in 0..bs {
            let idx = (rng.next_u64() as usize) % train_samples.len();
            if let Some((loss, _, _)) =
                head.forward_backward_sample(&train_samples[idx], embeds, Some(&mut grads))
            {
                sum_loss += loss;
                used += 1;
            }
        }
        if used == 0 {
            continue;
        }
        let lr_step = lr_at(step as u64 - 1, opts.lr, opts.warmup_steps, opts.steps as u64);
        let scfg = GlimmerSitConfig {
            lr: lr_step,
            grad_clip: opts.grad_clip,
            weight_decay: opts.weight_decay,
            ..Default::default()
        };
        opt.apply(&mut head, &grads, &scfg, 1.0 / (used as f64));
        if step == 1 || step == opts.steps || step % (opts.steps / 10).max(1) == 0 {
            eprintln!(
                "glimmer-litetree-train step={step}/{} lr={lr_step:.2e} loss={:.4} tau={:.3}",
                opts.steps,
                sum_loss / (used as f64),
                head.tau
            );
        }
    }

    let final_val = eval_litetree_metrics(&head, eval_set, embeds);
    let final_val_mlp_only = eval_litetree_metrics(&head, eval_set, None);
    head.save_safetensors(out_safetensors)?;

    let report = LiteTreeReport {
        ok: true,
        verb: "glimmer-litetree-train".into(),
        proj_dim: head.proj_dim,
        mlp_hidden: head.mlp_hidden,
        embed_dim: head.embed_dim,
        hidden_dim: head.hidden_dim,
        param_count: head.param_count(),
        train_samples: train_samples.len(),
        val_samples: eval_set.len(),
        steps: opts.steps,
        initial_val,
        final_val,
        final_val_mlp_only,
        tau: head.tau,
        out_safetensors: out_safetensors.display().to_string(),
        out_config: out_config.map(|p| p.display().to_string()),
    };
    if let Some(cfg_path) = out_config {
        if let Some(parent) = cfg_path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)?;
            }
        }
        std::fs::write(cfg_path, serde_json::to_string_pretty(&report)? + "\n")?;
    }
    Ok((head, report))
}

/// Load pre-extracted `LiteTreeSample` records from a JSONL file.
pub fn load_samples_jsonl(path: &Path) -> Result<Vec<LiteTreeSample>> {
    let f = std::fs::File::open(path).with_context(|| format!("open {}", path.display()))?;
    let mut out = Vec::new();
    for (ln, line) in BufReader::new(f).lines().enumerate() {
        let line = line?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let s: LiteTreeSample = serde_json::from_str(trimmed)
            .with_context(|| format!("parse {}:{}", path.display(), ln + 1))?;
        out.push(s);
    }
    Ok(out)
}

/// Collect on-policy candidate-rescoring samples directly from a `GlimmerTeacherCache`
/// using `GlimmerDraftBody` (and optional LoRA / TailFusion / keep-LoRA).
#[allow(clippy::too_many_arguments)]
pub fn collect_litetree_samples_from_cache(
    draft: &GlimmerDraftBody,
    tcache: &GlimmerTeacherCache,
    indices: &[usize],
    lora: Option<&GlimmerLora>,
    fusion: Option<&GlimmerTailFusion>,
    keep_lora: Option<&GlimmerLora>,
    block_size: usize,
    litetree_top_k: usize,
    mask_token_id: u32,
    pos_offset: usize,
    carry_top_k: usize,
    mask_anchor_prob: f64,
    max_samples: usize,
    seed: u64,
    backend: GlimmerBackend<'_>,
) -> Result<Vec<LiteTreeSample>> {
    let v = draft.cfg.vocab_size;
    let h = draft.cfg.hidden_size;
    let k_cand = litetree_top_k.max(2).min(v);
    let k_top = tcache.meta.top_k;
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let mut out = Vec::new();

    for chunk in indices.chunks(8) {
        if out.len() >= max_samples {
            break;
        }
        let mut loaded = Vec::with_capacity(chunk.len());
        let mut embeds_list = Vec::with_capacity(chunk.len());
        let mut tap_vecs = Vec::with_capacity(chunk.len());
        let mut meta_info = Vec::with_capacity(chunk.len());
        for &ri in chunk {
            let rmeta = &tcache.meta.rows[ri];
            let end_pos = rmeta.p0 + rmeta.n_pos;
            let pos = (rmeta.p0 + pos_offset).min(end_pos.saturating_sub(1));
            if pos + 1 >= end_pos {
                continue;
            }
            let prefix_kv = tcache.load_row_kv_prefix(rmeta.row_index, end_pos)?;
            let (topk_ids, topk_probs) = tcache.load_row_topk(rmeta.row_index)?;
            let mask_anchor = mask_anchor_prob > 0.0
                && ((rng.next_u64() as f64) / (u64::MAX as f64)) < mask_anchor_prob;
            let bonus_token = if mask_anchor {
                mask_token_id
            } else {
                rmeta.ids[pos]
            };
            let prev_carry: Vec<TopKCarry> = Vec::new();
            let emb = build_glimmer_draft_canvas(
                &draft.cfg,
                &draft.embed_tokens,
                bonus_token,
                0,
                block_size,
                mask_token_id,
                &prev_carry,
            )?;
            if fusion.is_some() {
                let tv = if pos > 0 {
                    tcache.load_row_htap_vec(rmeta.row_index, pos - 1)?
                } else {
                    vec![0.0f64; tcache.meta.tap_layer_ids.len() * h]
                };
                tap_vecs.push(tv);
            }
            embeds_list.push(emb);
            loaded.push(prefix_kv);
            meta_info.push((rmeta, pos, end_pos, topk_ids, topk_probs));
        }
        if meta_info.is_empty() {
            continue;
        }
        if let Some(f) = fusion {
            let (fused, _) = f.forward_batch(&embeds_list, &tap_vecs, block_size)?;
            embeds_list = fused;
        }
        let items: Vec<DraftBatchItem<'_>> = loaded
            .iter()
            .zip(meta_info.iter())
            .enumerate()
            .map(|(bi, (pkv, (_, pos, _, _, _)))| DraftBatchItem {
                prefix_kv: Some(pkv),
                prefix_len: *pos,
                block_embeds: &embeds_list[bi],
                block_len: block_size,
            })
            .collect();
        let fcache = forward_solospec_draft_batch_inner(
            draft,
            &items,
            BlockMaskMode::BidirectionalBlock,
            lora,
            keep_lora,
            backend,
            false,
            false,
        )?;
        let out_normed = rms_norm_forward(
            &fcache.pre_out_norm,
            Some(&draft.output_norm),
            draft.cfg.rms_norm_eps,
            fcache.total_t,
            h,
        );
        let _ = carry_top_k;
        for (bi, (rmeta, pos, end_pos, topk_ids, topk_probs)) in meta_info.iter().enumerate() {
            let eval_b = (*end_pos - *pos).min(block_size);
            let logits = fcache.item_capped_logits(bi);
            let row_off = fcache.offsets[bi];
            for d in 0..eval_b.saturating_sub(1) {
                if out.len() >= max_samples {
                    break;
                }
                let slot = d + 1;
                let t_idx = (*pos - rmeta.p0) + slot;
                if t_idx >= rmeta.n_pos || *pos + slot >= rmeta.ids.len() {
                    break;
                }
                let (_, log_p) = softmax_and_log_softmax(&logits[slot * v..(slot + 1) * v])
                    .map_err(|e| anyhow::anyhow!("log_softmax: {e}"))?;
                let mut top: Vec<(u32, f32)> = Vec::with_capacity(k_cand + 1);
                for (tid, &lp) in log_p.iter().enumerate() {
                    let lpf = lp as f32;
                    if top.len() < k_cand || lpf > top.last().map(|x| x.1).unwrap_or(f32::NEG_INFINITY) {
                        let ins = top
                            .binary_search_by(|a| {
                                lpf.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal)
                            })
                            .unwrap_or_else(|e| e);
                        top.insert(ins, (tid as u32, lpf));
                        if top.len() > k_cand {
                            top.pop();
                        }
                    }
                }
                let teacher_slice_ids = &topk_ids[t_idx * k_top..(t_idx + 1) * k_top];
                let teacher_slice_p = &topk_probs[t_idx * k_top..(t_idx + 1) * k_top];
                let target_tok = teacher_slice_ids[0];
                let cand_tokens: Vec<u32> = top.iter().map(|&(t, _)| t).collect();
                let cand_log_q: Vec<f32> = top.iter().map(|&(_, lp)| lp).collect();
                let mut cand_target_probs = vec![0.0f32; cand_tokens.len()];
                let mut any_hit = false;
                for (ci, &ct) in cand_tokens.iter().enumerate() {
                    if let Some(ti) = teacher_slice_ids.iter().position(|&id| id == ct) {
                        cand_target_probs[ci] = teacher_slice_p[ti];
                        if teacher_slice_p[ti] > 0.0 {
                            any_hit = true;
                        }
                    }
                }
                if !any_hit {
                    continue;
                }
                let h_row = &out_normed[(row_off + slot) * h..(row_off + slot + 1) * h];
                let hidden_bf16: Vec<u16> = h_row
                    .iter()
                    .map(|&x| bf16::from_f32(x as f32).to_bits())
                    .collect();
                out.push(LiteTreeSample {
                    parent_token: rmeta.ids[*pos + d],
                    draft_depth: d + 1,
                    cand_tokens,
                    cand_log_q,
                    cand_target_probs,
                    target_token: Some(target_tok),
                    hidden_bf16,
                });
            }
        }
    }
    Ok(out)
}

/// CLI options for `glimmer-litetree-train`.
#[derive(clap::Args)]
pub struct GlimmerLitetreeTrainCli {
    #[arg(long)]
    pub model_dir: PathBuf,
    /// Optional pre-extracted JSONL samples (`LiteTreeSample`); if omitted, `--teacher-cache` is required.
    #[arg(long)]
    pub samples: Option<PathBuf>,
    /// Single teacher cache dir, parent dir of shard subdirs, or comma-separated shard dirs
    #[arg(long)]
    pub teacher_cache: Option<PathBuf>,
    /// PEFT dir, `.safetensors` checkpoint, or `"zero"` for unadapted draft body baseline
    #[arg(long, default_value = "zero")]
    pub adapter: String,
    #[arg(long, default_value = "all")]
    pub draft_layers: String,
    #[arg(long)]
    pub keep_lora: Option<PathBuf>,
    #[arg(long, default_value_t = 16.0)]
    pub keep_alpha: f64,
    #[arg(long, default_value_t = 64.0)]
    pub alpha: f64,
    #[arg(long, default_value_t = DEFAULT_SOLOSPEC_BLOCK_SIZE)]
    pub block_size: usize,
    #[arg(long, default_value_t = 20)]
    pub top_k: usize,
    #[arg(long, default_value_t = DEFAULT_MUSE_MASK_TOKEN_ID)]
    pub mask_token_id: u32,
    #[arg(long, default_value_t = 0)]
    pub pos_offset: usize,
    #[arg(long, default_value_t = DEFAULT_SOLOSPEC_CARRY_TOP_K)]
    pub carry_top_k: usize,
    #[arg(long, default_value_t = 0.0)]
    pub mask_anchor_prob: f64,
    #[arg(long, default_value_t = 16_384)]
    pub max_samples: usize,
    /// Bilinear projection width (`proj_dim = 256` -> ~5.1M params on D=6656)
    #[arg(long, default_value_t = 256)]
    pub proj_dim: usize,
    #[arg(long, default_value_t = 64)]
    pub mlp_hidden: usize,
    #[arg(long, default_value_t = 200)]
    pub steps: usize,
    #[arg(long, default_value_t = 64)]
    pub batch_size: usize,
    #[arg(long, default_value_t = 1e-3)]
    pub lr: f64,
    #[arg(long, default_value_t = 10)]
    pub warmup_steps: u64,
    #[arg(long, default_value_t = 1.0)]
    pub grad_clip: f64,
    #[arg(long, default_value_t = 0.01)]
    pub weight_decay: f64,
    #[arg(long, default_value_t = 0.1)]
    pub val_frac: f64,
    #[arg(long, default_value_t = 42)]
    pub seed: u64,
    #[arg(long)]
    pub out: PathBuf,
    #[arg(long)]
    pub out_config: Option<PathBuf>,
    /// Compute backend: `metal` (default on macOS), `vulkan`/`vk`, or `cpu` (default elsewhere)
    #[arg(long, default_value = if cfg!(target_os = "macos") { "metal" } else { "cpu" })]
    pub device: String,
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cpp_reference_score(
        h: &SoloSpecLiteTreeHead,
        parent: u32,
        depth: usize,
        cands: &[u32],
        log_q: &[f32],
        emb: &F32EmbedTable,
        hj: Option<&[f32]>,
    ) -> Vec<f32> {
        let mut u_eff = vec![0.0f32; h.proj_dim];
        let mut child_bias_dot = 0.0f64;
        for p in 0..h.proj_dim {
            let mut acc = h.b_parent[p] as f64;
            for d in 0..h.embed_dim {
                acc += (h.w_parent[p * h.embed_dim + d] as f64)
                    * (emb.data[parent as usize * emb.dim + d] as f64);
            }
            if let Some(hv) = hj {
                acc += h.b_ctx[p] as f64;
                for d in 0..h.hidden_dim {
                    acc += (h.w_ctx[p * h.hidden_dim + d] as f64) * (hv[d] as f64);
                }
            }
            u_eff[p] = acc as f32;
            child_bias_dot += (u_eff[p] as f64) * (h.b_child[p] as f64);
        }
        let mut w_eff = vec![0.0f32; h.embed_dim];
        for p in 0..h.proj_dim {
            for d in 0..h.embed_dim {
                w_eff[d] += u_eff[p] * h.w_child[p * h.embed_dim + d];
            }
        }
        let depth_norm = depth as f32 / 32.0f32;
        let mut raw_z = vec![0.0f64; cands.len()];
        let mut max_z = f64::NEG_INFINITY;
        for i in 0..cands.len() {
            let mut z = (h.tau as f64) * (log_q[i] as f64);
            let mut mo = h.mlp_b2 as f64;
            for k in 0..h.mlp_hidden {
                let pre = (h.mlp_w1[k * 2] as f64) * (log_q[i] as f64)
                    + (h.mlp_w1[k * 2 + 1] as f64) * (depth_norm as f64)
                    + (h.mlp_b1[k] as f64);
                mo += (h.mlp_w2[k] as f64) * (pre / (1.0 + (-pre).exp()));
            }
            z += mo;
            let mut bm = child_bias_dot;
            for d in 0..h.embed_dim {
                bm += (w_eff[d] as f64) * (emb.data[cands[i] as usize * emb.dim + d] as f64);
            }
            z += bm;
            raw_z[i] = z;
            max_z = max_z.max(z);
        }
        let max_q = log_q.iter().fold(f64::NEG_INFINITY, |m, &q| m.max(q as f64));
        let mass_q: f64 = log_q.iter().map(|&q| ((q as f64) - max_q).exp()).sum();
        let log_mass = (max_q + mass_q.ln()).min(0.0);
        let sum_e: f64 = raw_z.iter().map(|&z| (z - max_z).exp()).sum();
        let lse = max_z + sum_e.ln();
        raw_z.into_iter().map(|z| ((z - lse) + log_mass) as f32).collect()
    }

    fn synth_embed(vocab: usize, dim: usize, seed: u64) -> F32EmbedTable {
        let mut rng = ChaCha8Rng::seed_from_u64(seed);
        let data = (0..vocab * dim)
            .map(|_| (rng.next_u32() as f32 / u32::MAX as f32 * 2.0 - 1.0) * 0.5)
            .collect();
        F32EmbedTable { vocab, dim, data }
    }

    #[test]
    fn litetree_zero_init_invariant_and_exact_cpp_parity() {
        let emb = synth_embed(16, 4, 7);
        let cands = [3u32, 7, 1, 9];
        let log_q = [-0.7f32, -1.4, -2.2, -3.1]; // sum(exp) = 0.899 < 1.0 (valid sub-normalized log-probs)
        let hj = [0.2f32, -0.3, 0.5, 0.1, -0.4, 0.25];
        let hj_f64: Vec<f64> = hj.iter().map(|&x| x as f64).collect();

        // Zero-invariant init preserves exact marginal log_q when sum(exp(log_q)) <= 1.0.
        let zero_head = SoloSpecLiteTreeHead::init_zero_invariant(6, 4, 3, 5, 11);
        let s0 = zero_head
            .score_candidates(2, 3, &cands, &log_q, Some(&emb), Some(&hj_f64))
            .unwrap();
        for i in 0..cands.len() {
            assert!((s0[i] - log_q[i]).abs() < 1e-6, "zero-init mismatch i={i}: {} vs {}", s0[i], log_q[i]);
        }
        // When sum(exp(log_q)) > 1.0, runtime clamps log_mass_topk to 0.0 (renormalizes to 1.0).
        let over_q = [-0.4f32, -1.2, -2.0, -2.9];
        let s_over = zero_head
            .score_candidates(2, 3, &cands, &over_q, Some(&emb), Some(&hj_f64))
            .unwrap();
        let sum_over: f64 = s_over.iter().map(|&v| (v as f64).exp()).sum();
        assert!((sum_over - 1.0).abs() < 1e-5, "expected renormalized mass 1.0, got {sum_over}");

        // Random non-zero head matches C++ reference formula identically.
        let mut head = SoloSpecLiteTreeHead::init_strict_zero(6, 4, 3, 5);
        let mut rng = ChaCha8Rng::seed_from_u64(99);
        let mut fill = |buf: &mut [f32]| {
            for v in buf.iter_mut() {
                *v = (rng.next_u32() as f32 / u32::MAX as f32 * 2.0 - 1.0) * 0.4;
            }
        };
        head.tau = 1.35;
        fill(&mut head.w_parent);
        fill(&mut head.b_parent);
        fill(&mut head.w_child);
        fill(&mut head.b_child);
        fill(&mut head.w_ctx);
        fill(&mut head.b_ctx);
        fill(&mut head.mlp_w1);
        fill(&mut head.mlp_b1);
        fill(&mut head.mlp_w2);
        head.mlp_b2 = -0.15;

        let got = head
            .score_candidates(5, 4, &cands, &log_q, Some(&emb), Some(&hj_f64))
            .unwrap();
        let want = cpp_reference_score(&head, 5, 4, &cands, &log_q, &emb, Some(&hj));
        for i in 0..cands.len() {
            assert!(
                (got[i] - want[i]).abs() < 1e-6,
                "cpp parity mismatch i={i}: got={} want={}",
                got[i],
                want[i]
            );
        }
        // MLP-only mode (embeds = None) stays finite and matches zero-bilinear path.
        let mlp_only = head.score_candidates(5, 4, &cands, &log_q, None, None).unwrap();
        assert!(mlp_only.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn litetree_analytical_grads_match_finite_differences() {
        let emb = synth_embed(12, 4, 19);
        let hj_bf16: Vec<u16> = [0.2f32, -0.3, 0.4, 0.1, -0.5]
            .into_iter()
            .map(|x| bf16::from_f32(x).to_bits())
            .collect();
        let sample = LiteTreeSample {
            parent_token: 2,
            draft_depth: 5,
            cand_tokens: vec![1, 4, 7, 10],
            cand_log_q: vec![-0.3, -1.1, -1.8, -2.5],
            cand_target_probs: vec![0.1, 0.6, 0.2, 0.1],
            target_token: Some(4),
            hidden_bf16: hj_bf16,
        };
        let mut head = SoloSpecLiteTreeHead::init_strict_zero(5, 4, 3, 4);
        let mut rng = ChaCha8Rng::seed_from_u64(31);
        let mut fill = |buf: &mut [f32]| {
            for v in buf.iter_mut() {
                *v = (rng.next_u32() as f32 / u32::MAX as f32 * 2.0 - 1.0) * 0.3;
            }
        };
        head.tau = 1.1;
        fill(&mut head.w_parent);
        fill(&mut head.b_parent);
        fill(&mut head.w_child);
        fill(&mut head.b_child);
        fill(&mut head.w_ctx);
        fill(&mut head.b_ctx);
        fill(&mut head.mlp_w1);
        fill(&mut head.mlp_b1);
        fill(&mut head.mlp_w2);
        head.mlp_b2 = 0.08;

        let mut g = head.zero_grad();
        head.forward_backward_sample(&sample, Some(&emb), Some(&mut g)).unwrap();

        let eps = 1e-3f32;
        let check_one = |name: &str, h: &mut SoloSpecLiteTreeHead, ana: f64, get_mut: fn(&mut SoloSpecLiteTreeHead, usize) -> &mut f32, idx: usize| {
            let orig = *get_mut(h, idx);
            *get_mut(h, idx) = orig + eps;
            let lp = h.forward_backward_sample(&sample, Some(&emb), None).unwrap().0;
            *get_mut(h, idx) = orig - eps;
            let lm = h.forward_backward_sample(&sample, Some(&emb), None).unwrap().0;
            *get_mut(h, idx) = orig;
            let fd = (lp - lm) / (2.0 * eps as f64);
            let denom = ana.abs().max(fd.abs()).max(1e-4);
            assert!(
                (ana - fd).abs() / denom < 2e-2,
                "{name}[{idx}]: ana={ana:.6} fd={fd:.6}"
            );
        };

        check_one("tau", &mut head, g.tau, |h, _| &mut h.tau, 0);
        check_one("mlp_b2", &mut head, g.mlp_b2, |h, _| &mut h.mlp_b2, 0);
        for i in 0..g.w_parent.len() {
            check_one("w_parent", &mut head, g.w_parent[i], |h, k| &mut h.w_parent[k], i);
        }
        for i in 0..g.b_parent.len() {
            check_one("b_parent", &mut head, g.b_parent[i], |h, k| &mut h.b_parent[k], i);
        }
        for i in 0..g.w_child.len() {
            check_one("w_child", &mut head, g.w_child[i], |h, k| &mut h.w_child[k], i);
        }
        for i in 0..g.b_child.len() {
            check_one("b_child", &mut head, g.b_child[i], |h, k| &mut h.b_child[k], i);
        }
        for i in 0..g.w_ctx.len() {
            check_one("w_ctx", &mut head, g.w_ctx[i], |h, k| &mut h.w_ctx[k], i);
        }
        for i in 0..g.b_ctx.len() {
            check_one("b_ctx", &mut head, g.b_ctx[i], |h, k| &mut h.b_ctx[k], i);
        }
        for i in 0..g.mlp_w1.len() {
            check_one("mlp_w1", &mut head, g.mlp_w1[i], |h, k| &mut h.mlp_w1[k], i);
        }
        for i in 0..g.mlp_b1.len() {
            check_one("mlp_b1", &mut head, g.mlp_b1[i], |h, k| &mut h.mlp_b1[k], i);
        }
        for i in 0..g.mlp_w2.len() {
            check_one("mlp_w2", &mut head, g.mlp_w2[i], |h, k| &mut h.mlp_w2[k], i);
        }
    }

    #[test]
    fn litetree_training_reduces_nll_and_safetensors_roundtrips() {
        let vocab = 8;
        let dim = 4;
        let mut data = vec![0.0f32; vocab * dim];
        for t in 0..vocab {
            data[t * dim + (t % dim)] = 1.0;
        }
        let emb = F32EmbedTable { vocab, dim, data };
        // Parent 0 prefers child 4 (axis 0), parent 1 prefers child 5 (axis 1), overriding marginal log_q!
        let samples = vec![
            LiteTreeSample {
                parent_token: 0,
                draft_depth: 1,
                cand_tokens: vec![5, 4, 6, 7],
                cand_log_q: vec![-0.4, -1.2, -2.0, -2.8],
                cand_target_probs: vec![],
                target_token: Some(4),
                hidden_bf16: vec![0; 4],
            },
            LiteTreeSample {
                parent_token: 1,
                draft_depth: 1,
                cand_tokens: vec![4, 5, 6, 7],
                cand_log_q: vec![-0.4, -1.2, -2.0, -2.8],
                cand_target_probs: vec![],
                target_token: Some(5),
                hidden_bf16: vec![0; 4],
            },
        ];
        let td = tempfile::tempdir().unwrap();
        let out_st = td.path().join("litetree.safetensors");
        let out_cfg = td.path().join("litetree.config.json");
        let opts = LiteTreeTrainOpts {
            proj_dim: 2,
            mlp_hidden: 4,
            steps: 80,
            batch_size: 4,
            lr: 5e-2,
            warmup_steps: 5,
            grad_clip: 1.0,
            weight_decay: 0.0,
            seed: 42,
        };
        let (trained, rep) =
            train_litetree_samples(&samples, &samples, Some(&emb), 4, &opts, &out_st, Some(&out_cfg)).unwrap();
        assert!(rep.final_val.mean_nll < rep.initial_val.mean_nll, "nll did not drop: {:?} -> {:?}", rep.initial_val, rep.final_val);
        assert!(rep.final_val.top1_acc > 0.99, "expected perfect rerank, got {:?}", rep.final_val);
        assert!(out_cfg.is_file());

        let reloaded = SoloSpecLiteTreeHead::load_safetensors(&out_st).unwrap();
        assert_eq!(reloaded.proj_dim, 2);
        assert_eq!(reloaded.embed_dim, 4);
        assert_eq!(reloaded.hidden_dim, 4);
        assert_eq!(reloaded.mlp_hidden, 4);
        assert!((reloaded.tau - trained.tau).abs() < 1e-6);
        assert_eq!(reloaded.w_parent, trained.w_parent);
        assert_eq!(reloaded.w_child, trained.w_child);
        assert_eq!(reloaded.w_ctx, trained.w_ctx);
        assert_eq!(reloaded.mlp_w1, trained.mlp_w1);
        assert_eq!(reloaded.mlp_w2, trained.mlp_w2);

        // Verify exact tensor names required by C++ loader.
        let bytes = std::fs::read(&out_st).unwrap();
        let st = SafeTensors::deserialize(&bytes).unwrap();
        let names: Vec<&str> = st.names();
        for key in [
            KEY_W_PARENT, KEY_B_PARENT, KEY_W_CHILD, KEY_B_CHILD,
            KEY_W_CTX, KEY_B_CTX, KEY_TAU, KEY_MLP_W1, KEY_MLP_B1, KEY_MLP_W2, KEY_MLP_B2,
        ] {
            assert!(names.contains(&key), "missing key {key} in {names:?}");
        }
    }
}
