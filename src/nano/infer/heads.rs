// SPDX-License-Identifier: Apache-2.0
//! Pure-Rust inference implementations for all 7 Nano v2 decision heads loaded directly
//! from zero-pickle `safetensors` archives:
//!   1. `choice_head` (+ optional `choice_pair`, `choice_pair_tie`, `which_tool`)
//!   2. `route_attr` + `route_pair` (+ optional `route_pair_tie`)
//!   3. `noul_pairm` + `noul_pairm_x` (`qatt`, `qproj`, `sproj`, `aproj`, `j`, `neg` / `room_neg_gate`)
//!      + `noul_well` + `noul_w5p` + `noul_w5l`
//!   4. `score_pairm` (`ctx`, `match`, `rung`) + `score_trim`
//!   5. `uns_head` (`UrgencyNsHead`) + `rh_*` (`ReadHead` bank) from `ns_enc.safetensors`

use std::collections::BTreeMap;

use anyhow::{bail, Result};

use super::bundle::{MmapArchive, NanoBundle};
use super::deberta::{load_read_heads, ReadHead, UrgencyNsHead};
use super::trunk::maxsim4;
use super::{
    gelu_exact, l2_normalize_f32, layer_norm_rows_f32, linear_f32, mlp_ln_f32, mlp_plain_f32,
    sigmoid_f32, softmax_f32, zscore_clamp_f32,
};

const LN_EPS: f64 = 1e-5;
const SD_CLAMP: f32 = 1e-4;
const TEMP_CLAMP: f32 = 1e-3;

/// `LayerNorm(eps=1e-5) -> Linear(in->hid) -> GELU -> Linear(hid->out)` head parameters.
#[derive(Clone, Debug)]
pub struct MlpLnHead {
    pub in_dim: usize,
    pub hid_dim: usize,
    pub out_dim: usize,
    pub ln_w: Vec<f32>,
    pub ln_b: Vec<f32>,
    pub fc1_w: Vec<f32>,
    pub fc1_b: Vec<f32>,
    pub fc2_w: Vec<f32>,
    pub fc2_b: Vec<f32>,
}

impl MlpLnHead {
    pub fn load(archive: &MmapArchive, prefix: &str, in_dim: usize, hid_dim: usize, out_dim: usize) -> Result<Self> {
        let (_, ln_w) = archive.read_f32(&format!("{prefix}.0.weight"), Some(&[in_dim]))?;
        let (_, ln_b) = archive.read_f32(&format!("{prefix}.0.bias"), Some(&[in_dim]))?;
        let (_, fc1_w) = archive.read_f32(&format!("{prefix}.1.weight"), Some(&[hid_dim, in_dim]))?;
        let (_, fc1_b) = archive.read_f32(&format!("{prefix}.1.bias"), Some(&[hid_dim]))?;
        let (_, fc2_w) = archive.read_f32(&format!("{prefix}.3.weight"), Some(&[out_dim, hid_dim]))?;
        let (_, fc2_b) = archive.read_f32(&format!("{prefix}.3.bias"), Some(&[out_dim]))?;
        Ok(Self { in_dim, hid_dim, out_dim, ln_w, ln_b, fc1_w, fc1_b, fc2_w, fc2_b })
    }

    pub fn load_optional(
        archive: &MmapArchive,
        prefix: &str,
        in_dim: usize,
        hid_dim: usize,
        out_dim: usize,
    ) -> Result<Option<Self>> {
        if !archive.contains(&format!("{prefix}.0.weight")) {
            return Ok(None);
        }
        Ok(Some(Self::load(archive, prefix, in_dim, hid_dim, out_dim)?))
    }

    pub fn forward(&self, x: &[f32]) -> Result<Vec<f32>> {
        if x.len() != self.in_dim {
            bail!("MlpLnHead input len {} != {}", x.len(), self.in_dim);
        }
        Ok(mlp_ln_f32(
            x,
            &self.ln_w,
            &self.ln_b,
            &self.fc1_w,
            &self.fc1_b,
            &self.fc2_w,
            &self.fc2_b,
            self.in_dim,
            self.hid_dim,
            self.out_dim,
            LN_EPS,
        ))
    }

    pub fn forward_scalar(&self, x: &[f32]) -> Result<f32> {
        let v = self.forward(x)?;
        if v.len() != 1 {
            bail!("MlpLnHead expected 1 scalar output, got {}", v.len());
        }
        Ok(v[0])
    }
}

/// Optional `which_tool` linear head (`which_tool.{weight,bias}` + stats).
#[derive(Clone, Debug)]
pub struct WhichToolHead {
    pub w: Vec<f32>,
    pub b: Vec<f32>,
    pub mu: Vec<f32>,
    pub sd: Vec<f32>,
    pub temp: f32,
    pub active: bool,
}

/// `noul_pairm_x` sub-modules (`qatt`, `qproj`, `sproj`, `aproj`, `j`, `neg`).
#[derive(Clone, Debug)]
pub struct NoulPairmX {
    pub qatt_w: Vec<f32>,  // [1, h]
    pub qatt_b: Vec<f32>,  // [1]
    pub qproj_w: Vec<f32>, // [64, h]
    pub qproj_b: Vec<f32>, // [64]
    pub sproj_w: Vec<f32>, // [64, h]
    pub sproj_b: Vec<f32>, // [64]
    pub aproj_w: Vec<f32>, // [64, h]
    pub aproj_b: Vec<f32>, // [64]
    pub j: MlpLnHead,      // 201 -> 128 -> 1
    pub neg: MlpLnHead,    // 2h -> 64 -> 1
}

/// `score_pairm` multi-branch ladder scorer (`ctx`, `match`, `rung`).
#[derive(Clone, Debug)]
pub struct ScorePairmHead {
    pub ctx: MlpLnHead,     // 5h -> 256 -> 128
    pub rung: MlpLnHead,    // 3h -> 256 -> 128
    pub match0_w: Vec<f32>, // [64, 4]
    pub match0_b: Vec<f32>, // [64]
    pub match2_w: Vec<f32>, // [128, 64]
    pub match2_b: Vec<f32>, // [128]
    pub mu: Vec<f32>,       // [h]
    pub sd: Vec<f32>,       // [h]
    pub mmu: Vec<f32>,      // [4]
    pub msd: Vec<f32>,      // [4]
    pub temp: f32,
}

/// `score_trim` 4-rung rerank residual head (`skip(5->4) + mlp(5->8->4) + tilt * rr_z * [0,1,2,3]`).
#[derive(Clone, Debug)]
pub struct ScoreTrimHead {
    pub skip_w: Vec<f32>, // [4, 5]
    pub skip_b: Vec<f32>, // [4]
    pub mlp0_w: Vec<f32>, // [hid, 5]
    pub mlp0_b: Vec<f32>, // [hid]
    pub mlp2_w: Vec<f32>, // [4, hid]
    pub mlp2_b: Vec<f32>, // [4]
    pub hid: usize,
    pub rr_mu: f32,
    pub rr_sd: f32,
    pub tilt: f32,
    pub active: bool,
}

/// Set-centered calibrated `choice_v2` MLP head:
/// `u_k = LayerNorm(h_k) * ln_w + ln_b`, `mu = mean_j(u_j)`,
/// `feat_k = [u_k ; u_k - mu]` (`[2h]`), `raw_z_k = W2 · GELU(W1 · feat_k + b1) + b2`,
/// `z_k = raw_z_k / exp(clamp(log_tau, -4, 4))`.
pub struct ChoiceV2Head {
    pub hidden: usize,
    pub hid: usize,
    pub ln_w: Vec<f32>,
    pub ln_b: Vec<f32>,
    pub w1: Vec<f32>,
    pub b1: Vec<f32>,
    pub w2: Vec<f32>,
    pub b2: Vec<f32>,
    pub log_tau: f32,
    pub active: bool,
    pub joint: bool,
    /// When `true`, `w1` expects single-pass span-pointer features (`3 * h` additive or `4 * h`
    /// Hadamard + bilinear); when `false`, `w1` expects legacy `2 * h` option features.
    pub span: bool,
    /// When `true` (implies `span == true`), `w1` has input width `4 * h`
    /// (`[u_k, u_k - mean(u), u_dec, u_k * u_dec]`) and `wq`/`wk` (`[qk_dim, h]`) add the
    /// scaled bilinear query-key pointer logit `dot(wq * u_dec, wk * u_k) / sqrt(qk_dim)`.
    pub bilinear: bool,
    pub qk_dim: usize,
    pub wq: Vec<f32>,
    pub wk: Vec<f32>,
}

impl ChoiceV2Head {
    pub const LOG_TAU_MIN: f64 = -4.0;
    pub const LOG_TAU_MAX: f64 = 4.0;

    /// Clamped positive seat temperature `exp(clamp(log_tau, -4, 4))`.
    pub fn tau(&self) -> f64 {
        (self.log_tau as f64).clamp(Self::LOG_TAU_MIN, Self::LOG_TAU_MAX).exp()
    }

    /// Load optional `choice_v2.*` tensors from `m` (refuses half-present or non-finite weights).
    /// Supports legacy `2 * h` (`span=false, bilinear=false`), additive span `3 * h`
    /// (`span=true, bilinear=false`), and multiplicative bilinear span `4 * h` + `wq`/`wk`
    /// (`span=true, bilinear=true`).
    pub fn load_optional(m: &MmapArchive, h: usize) -> Result<Option<Self>> {
        let required = [
            "choice_v2.ln_w",
            "choice_v2.ln_b",
            "choice_v2.w1",
            "choice_v2.b1",
            "choice_v2.w2",
            "choice_v2.b2",
            "choice_v2.log_tau",
        ];
        let present = required.iter().filter(|k| m.contains(k)).count();
        if present == 0 {
            if m.contains("choice_v2.wq") || m.contains("choice_v2.wk") {
                bail!("orphan choice_v2.wq/choice_v2.wk present without core choice_v2 tensors");
            }
            return Ok(None);
        }
        if present != required.len() {
            let missing: Vec<&str> = required.iter().copied().filter(|k| !m.contains(k)).collect();
            bail!("half-present choice_v2 head: missing {missing:?}");
        }
        let (_, ln_w) = m.read_f32("choice_v2.ln_w", Some(&[h]))?;
        let (_, ln_b) = m.read_f32("choice_v2.ln_b", Some(&[h]))?;
        let (s_w1, w1) = m.read_f32("choice_v2.w1", None)?;
        let (span, bilinear) = if s_w1.len() == 2 && s_w1[0] > 0 && s_w1[1] == 2 * h {
            (false, false)
        } else if s_w1.len() == 2 && s_w1[0] > 0 && s_w1[1] == 3 * h {
            (true, false)
        } else if s_w1.len() == 2 && s_w1[0] > 0 && s_w1[1] == 4 * h {
            (true, true)
        } else {
            bail!(
                "choice_v2.w1 shape {:?}, expected [hid, {}], [hid, {}], or [hid, {}]",
                s_w1,
                2 * h,
                3 * h,
                4 * h
            );
        };
        let hid = s_w1[0];
        let (_, b1) = m.read_f32("choice_v2.b1", Some(&[hid]))?;
        let (_, w2) = m.read_f32("choice_v2.w2", Some(&[1, hid]))?;
        let (_, b2) = m.read_f32("choice_v2.b2", Some(&[1]))?;
        let (s_lt, lt) = m.read_f32("choice_v2.log_tau", None)?;
        if lt.len() != 1 || !(s_lt.is_empty() || s_lt == [1]) {
            bail!("choice_v2.log_tau shape {:?}, expected scalar/[1]", s_lt);
        }

        let has_wq = m.contains("choice_v2.wq");
        let has_wk = m.contains("choice_v2.wk");
        if has_wq != has_wk {
            bail!("half-present choice_v2 bilinear weights: wq={has_wq}, wk={has_wk}");
        }
        let (qk_dim, wq, wk) = if bilinear {
            if !has_wq {
                bail!(
                    "choice_v2.w1 has 4*h width ({}) but choice_v2.wq/choice_v2.wk are missing",
                    4 * h
                );
            }
            let (s_wq, wq_v) = m.read_f32("choice_v2.wq", None)?;
            let (s_wk, wk_v) = m.read_f32("choice_v2.wk", None)?;
            if s_wq.len() != 2 || s_wq[0] == 0 || s_wq[1] != h {
                bail!("choice_v2.wq shape {:?}, expected [qk_dim, {h}]", s_wq);
            }
            if s_wk != s_wq {
                bail!("choice_v2.wk shape {:?} != choice_v2.wq shape {:?}", s_wk, s_wq);
            }
            (s_wq[0], wq_v, wk_v)
        } else {
            if has_wq {
                bail!(
                    "choice_v2.wq/choice_v2.wk present with non-4*h choice_v2.w1 shape {:?}",
                    s_w1
                );
            }
            (0, Vec::new(), Vec::new())
        };

        for (name, buf) in [
            ("choice_v2.ln_w", &ln_w),
            ("choice_v2.ln_b", &ln_b),
            ("choice_v2.w1", &w1),
            ("choice_v2.b1", &b1),
            ("choice_v2.w2", &w2),
            ("choice_v2.b2", &b2),
            ("choice_v2.log_tau", &lt),
            ("choice_v2.wq", &wq),
            ("choice_v2.wk", &wk),
        ] {
            if buf.iter().any(|v| !v.is_finite()) {
                bail!("{name} contains non-finite value");
            }
        }
        let active = if m.contains("choice_v2_on") {
            m.read_flag("choice_v2_on")?
        } else {
            true
        };
        let joint = if m.contains("choice_v2_joint_on") {
            m.read_flag("choice_v2_joint_on")?
        } else {
            false
        };
        if m.contains("choice_v2_span_on") {
            let span_flag = m.read_flag("choice_v2_span_on")?;
            if span_flag != span {
                bail!(
                    "choice_v2_span_on={} contradicts choice_v2.w1 shape {:?} (expected {})",
                    span_flag,
                    s_w1,
                    if span_flag { format!("{} or {}", 3 * h, 4 * h) } else { format!("{}", 2 * h) }
                );
            }
        }
        Ok(Some(Self {
            hidden: h,
            hid,
            ln_w,
            ln_b,
            w1,
            b1,
            w2,
            b2,
            log_tau: lt[0],
            active,
            joint,
            span,
            bilinear,
            qk_dim,
            wq,
            wk,
        }))
    }

    /// Shared set-centered MLP (+ optional bilinear query-key pointer) scorer over already-LayerNorm'd
    /// `u [K, h]` and optional global decision query `u_dec [h]`.
    fn score_normed(&self, u: &[f32], k: usize, u_dec: Option<&[f32]>) -> Vec<f64> {
        let h = self.hidden;
        let mut mu = vec![0.0f64; h];
        let inv_k = 1.0 / (k as f64);
        for r in 0..k {
            let ur = &u[r * h..(r + 1) * h];
            for j in 0..h {
                mu[j] += ur[j] as f64;
            }
        }
        for v in &mut mu {
            *v *= inv_k;
        }
        let in_dim = match (u_dec.is_some(), self.bilinear) {
            (false, _) => 2 * h,
            (true, false) => 3 * h,
            (true, true) => 4 * h,
        };
        let q_proj: Option<Vec<f32>> = if self.bilinear {
            u_dec.map(|ud| linear_f32(ud, &self.wq, None, self.qk_dim, h))
        } else {
            None
        };
        let inv_sqrt_qk = if self.qk_dim > 0 {
            1.0 / (self.qk_dim as f64).sqrt()
        } else {
            0.0
        };
        let mut feat = vec![0.0f32; in_dim];
        let mut out = Vec::with_capacity(k);
        for r in 0..k {
            let ur = &u[r * h..(r + 1) * h];
            for j in 0..h {
                feat[j] = ur[j];
                feat[h + j] = (ur[j] as f64 - mu[j]) as f32;
            }
            if let Some(ud) = u_dec {
                feat[2 * h..3 * h].copy_from_slice(ud);
                if self.bilinear {
                    for j in 0..h {
                        feat[3 * h + j] = ur[j] * ud[j];
                    }
                }
            }
            let mut h1 = linear_f32(&feat, &self.w1, Some(&self.b1), self.hid, in_dim);
            for v in &mut h1 {
                *v = gelu_exact(*v);
            }
            let mut z = linear_f32(&h1, &self.w2, Some(&self.b2), 1, self.hid)[0] as f64;
            if let Some(ref q) = q_proj {
                let key_r = linear_f32(ur, &self.wk, None, self.qk_dim, h);
                let dot: f64 = q
                    .iter()
                    .zip(&key_r)
                    .map(|(&qv, &kv)| (qv as f64) * (kv as f64))
                    .sum();
                z += dot * inv_sqrt_qk;
            }
            out.push(z);
        }
        out
    }

    /// Compute permutation-equivariant raw logits (before temperature scaling) over `K` option vectors
    /// for `2 * h` (`span == false`) heads.
    pub fn raw_logits(&self, hs: &[&[f32]]) -> Result<Vec<f64>> {
        if self.span {
            bail!("choice_v2.raw_logits called on span-mode head; use raw_logits_span");
        }
        let k = hs.len();
        if k == 0 {
            return Ok(Vec::new());
        }
        let h = self.hidden;
        let mut flat = Vec::with_capacity(k * h);
        for (i, row) in hs.iter().enumerate() {
            if row.len() != h {
                bail!("choice_v2.raw_logits: option {i} dim {} != expected {h}", row.len());
            }
            flat.extend_from_slice(row);
        }
        let u = layer_norm_rows_f32(&flat, k, h, &self.ln_w, &self.ln_b, LN_EPS);
        Ok(self.score_normed(&u, k, None))
    }

    /// Compute global-query set-centered (+ optional bilinear QK) raw logits over `K` option span
    /// vectors `h_opts` and the final `DECISION:` vector `h_dec` for span-mode (`3*h` / `4*h`) heads.
    pub fn raw_logits_span(&self, h_opts: &[&[f32]], h_dec: &[f32]) -> Result<Vec<f64>> {
        if !self.span {
            bail!("choice_v2.raw_logits_span called on non-span (2*h) head; use raw_logits");
        }
        if self.bilinear && (self.qk_dim == 0 || self.wq.len() != self.qk_dim * self.hidden || self.wk.len() != self.qk_dim * self.hidden) {
            bail!("choice_v2.raw_logits_span: bilinear head missing valid wq/wk matrices");
        }
        let k = h_opts.len();
        if k == 0 {
            return Ok(Vec::new());
        }
        let h = self.hidden;
        if h_dec.len() != h {
            bail!("choice_v2.raw_logits_span: h_dec dim {} != expected {h}", h_dec.len());
        }
        let mut flat = Vec::with_capacity(k * h);
        for (i, row) in h_opts.iter().enumerate() {
            if row.len() != h {
                bail!("choice_v2.raw_logits_span: option {i} dim {} != expected {h}", row.len());
            }
            flat.extend_from_slice(row);
        }
        let u = layer_norm_rows_f32(&flat, k, h, &self.ln_w, &self.ln_b, LN_EPS);
        let u_dec = layer_norm_rows_f32(h_dec, 1, h, &self.ln_w, &self.ln_b, LN_EPS);
        Ok(self.score_normed(&u, k, Some(&u_dec)))
    }
}

/// Single-pass pretrained tied-`lm_head` letter-logit decision organ (`A`..`Z`).
///
/// Resolves single-token IDs for `'A'..='Z'` once from `bundle.trunk_tok` and caches their
/// frozen `embed.weight` rows (`[26, hidden]`) so each `K`-option decision scores in ONE trunk
/// forward + `K` host dot products (`~5 us`).
pub struct ChoiceLmHead {
    pub hidden: usize,
    pub log_tau: f32,
    pub active: bool,
    pub letter_tok_ids: [u32; 26],
    pub letter_embeds: Vec<f32>,
    /// Optional final logit softcapping (`cap * tanh(z / cap)`, e.g. `30.0` for Gemma-4).
    pub softcap: Option<f64>,
}

impl ChoiceLmHead {
    pub const LOG_TAU_MIN: f64 = -4.0;
    pub const LOG_TAU_MAX: f64 = 4.0;
    pub const MAX_OPTIONS: usize = 26;

    /// Clamped positive seat temperature `exp(clamp(log_tau, -4, 4))`.
    pub fn tau(&self) -> f64 {
        (self.log_tau as f64).clamp(Self::LOG_TAU_MIN, Self::LOG_TAU_MAX).exp()
    }

    /// Resolve single-token IDs for `'A'..='Z'` using `bundle.trunk_tok`, failing closed if any
    /// letter does not encode to exactly 1 distinct token ID (e.g. `[UNK]` collapse).
    pub fn resolve_letter_tok_ids(bundle: &NanoBundle) -> Result<[u32; 26]> {
        let mut out = [0u32; 26];
        for i in 0..26usize {
            let ch = (b'A' + i as u8) as char;
            let s = ch.to_string();
            let ids = bundle.encode_trunk_ids_untruncated(&s)?;
            if ids.len() != 1 {
                bail!(
                    "choice_lm: letter {ch:?} encoded to {} tokens ({ids:?}), expected exactly 1",
                    ids.len()
                );
            }
            if let Some(prev_idx) = out[..i].iter().position(|&id| id == ids[0]) {
                let prev_ch = (b'A' + prev_idx as u8) as char;
                bail!(
                    "choice_lm: letter {ch:?} collapsed to duplicate token id {} (same as {prev_ch:?})",
                    ids[0]
                );
            }
            out[i] = ids[0];
        }
        Ok(out)
    }

    /// Load optional `choice_lm` metadata & pre-gathered frozen `A`..`Z` embedding rows from `bundle`.
    pub fn load_optional(bundle: &NanoBundle) -> Result<Option<Self>> {
        let m = &bundle.model;
        let has_on = m.contains("choice_lm_on");
        let has_tau = m.contains("choice_lm.log_tau");
        if !has_on && !has_tau {
            return Ok(None);
        }
        let active = if has_on { m.read_flag("choice_lm_on")? } else { true };
        let log_tau = if has_tau {
            let (s_lt, lt) = m.read_f32("choice_lm.log_tau", None)?;
            if lt.len() != 1 || !(s_lt.is_empty() || s_lt == [1]) {
                bail!("choice_lm.log_tau shape {:?}, expected scalar/[1]", s_lt);
            }
            if !lt[0].is_finite() {
                bail!("choice_lm.log_tau contains non-finite value");
            }
            lt[0]
        } else {
            0.0f32
        };
        let h = bundle.config.trunk.hidden_size;
        let letter_tok_ids = Self::resolve_letter_tok_ids(bundle)?;
        let letter_embeds = if m.contains("choice_lm.e_letters") {
            let (_, v) = m.read_f32("choice_lm.e_letters", Some(&[26, h]))?;
            v
        } else {
            let embed_key = if m.contains("model.language_model.embed_tokens.weight") {
                "model.language_model.embed_tokens.weight"
            } else {
                "embed.weight"
            };
            let (cols, v) = m.gather_rows_f32(embed_key, &letter_tok_ids)?;
            if cols != h {
                bail!("choice_lm: {embed_key} hidden dim {cols} != expected {h}");
            }
            v
        };
        if letter_embeds.iter().any(|v| !v.is_finite()) {
            bail!("choice_lm: embed letter rows contain non-finite values");
        }
        let softcap = bundle
            .config
            .gemma4
            .as_ref()
            .and_then(|g| g.final_logit_softcapping);
        Ok(Some(Self {
            hidden: h,
            log_tau,
            active,
            letter_tok_ids,
            letter_embeds,
            softcap,
        }))
    }

    /// Compute raw letter logits `[K]` (`z_raw[i] = softcap(dot(h_last, embed[letter_tok_ids[i]]))`)
    /// before temperature scaling.
    pub fn raw_logits(&self, h_last: &[f32], k: usize) -> Result<Vec<f64>> {
        if h_last.len() != self.hidden {
            bail!(
                "choice_lm.raw_logits: h_last dim {} != expected {}",
                h_last.len(),
                self.hidden
            );
        }
        if k == 0 {
            return Ok(Vec::new());
        }
        if k > Self::MAX_OPTIONS {
            bail!("choice_lm.raw_logits: option count {k} exceeds max {}", Self::MAX_OPTIONS);
        }
        let h = self.hidden;
        let mut out = Vec::with_capacity(k);
        for i in 0..k {
            let row = &self.letter_embeds[i * h..(i + 1) * h];
            let mut dot: f64 = h_last
                .iter()
                .zip(row)
                .map(|(&a, &b)| (a as f64) * (b as f64))
                .sum();
            if let Some(cap) = self.softcap {
                dot = cap * (dot / cap).tanh();
            }
            out.push(dot);
        }
        Ok(out)
    }
}

/// Complete Nano decision head bank loaded from `model.safetensors` (+ `ns_enc.safetensors`).
pub struct NanoHeads {
    pub hidden: usize,
    // 1. Choice & Which-Tool
    pub choice_head_w: Option<Vec<f32>>, // [1, h]
    pub choice_lm: Option<ChoiceLmHead>,
    pub choice_v2: Option<ChoiceV2Head>,
    pub choice_pair_mu: Vec<f32>,
    pub choice_pair_sd: Vec<f32>,
    pub choice_pair_temp: f32,
    pub choice_pair: Option<MlpLnHead>,
    pub choice_pair_tie: Option<MlpLnHead>,
    pub choice_pair_tie_on: bool,
    pub which_tool: Option<WhichToolHead>,

    // 2. Route (profile attributes + pair)
    pub route_attr: Option<MlpLnHead>, // h -> h -> 20
    pub route_attr_on: bool,
    /// Optional 20-element `route_attr.3.bias` vector for operator attribute-prior tweaks
    /// (loaded even when full `route_attr` MLP is absent on Nano v3 `choice_lm` bundles).
    pub route_attr_bias: Option<[f32; 20]>,
    pub route_pair: Option<MlpLnHead>, // 3h -> h -> 1
    pub route_pair_on: bool,
    pub route_pair_temp: f32,
    pub route_pair_tie: Option<MlpLnHead>,
    pub route_pair_tie_on: bool,

    // 3. Noul (pairm + v2 + neg gate + well + w5p + w5l)
    pub noul_pairm: Option<MlpLnHead>, // 3h -> 256 -> 1
    pub noul_pairm_mu: Vec<f32>,
    pub noul_pairm_sd: Vec<f32>,
    pub noul_pairm_mmu: Vec<f32>, // [8]
    pub noul_pairm_msd: Vec<f32>, // [8]
    pub noul_pairm_temp: f32,
    pub noul_pairm_temp_base: f32,
    pub noul_pairm_v2: bool,
    pub noul_pairm_gate: bool,
    pub noul_pairm_roomgate: bool,
    pub noul_pairm_x: Option<NoulPairmX>,
    pub noul_well: Option<MlpLnHead>, // 5h + 8 -> 256 -> 1
    pub noul_well_on: bool,
    pub noul_w5p: Option<MlpLnHead>, // 5h + 8 -> 256 -> 1
    pub noul_w5p_on: bool,
    pub noul_w5l_p: [f32; 5],
    pub noul_w5l_on: bool,

    // 4. Score (score_pairm + score_trim)
    pub score_pairm: Option<ScorePairmHead>,
    pub score_trim: Option<ScoreTrimHead>,

    // 5. Urgency & ReadHead bank (from ns_enc.safetensors)
    pub uns_head: Option<UrgencyNsHead>,
    pub read_heads: BTreeMap<String, ReadHead>,
}

impl NanoHeads {
    /// Load active heads from `bundle.model` (and `uns_head` / `read_heads` from `bundle.ns_enc`),
    /// respecting `config.json["active_heads"]`, `default_temps`, and `score_trim_tilt` overrides.
    pub fn load(bundle: &NanoBundle) -> Result<Self> {
        let m = &bundle.model;
        let cfg = &bundle.config;
        cfg.validate()?;
        let h = cfg.trunk.hidden_size;
        let dt = &cfg.default_temps;

        let choice_head_w = if m.contains("choice_head.weight") {
            Some(m.read_f32("choice_head.weight", Some(&[1, h]))?.1)
        } else {
            None
        };
        let choice_lm = if cfg.has_active_head("choice_lm") {
            ChoiceLmHead::load_optional(bundle)?
        } else {
            None
        };
        let choice_v2 = if cfg.has_active_head("choice_v2") {
            ChoiceV2Head::load_optional(m, h)?
        } else {
            None
        };
        let (_, choice_pair_mu) = read_or_default(m, "choice_pair_mu", h, 0.0)?;
        let (_, choice_pair_sd) = read_or_default(m, "choice_pair_sd", h, 1.0)?;
        // Apply pinned v2 seat temperature override from config.json -> default_temps.choice
        let choice_pair_temp = (dt.choice as f32).max(TEMP_CLAMP);

        let choice_pair = if cfg.has_active_head("choice_pair") {
            MlpLnHead::load_optional(m, "choice_pair", 3 * h, h, 1)?
        } else {
            None
        };
        let (choice_pair_tie, choice_pair_tie_on) = if cfg.has_active_head("choice_pair_tie") {
            let hd = MlpLnHead::load_optional(m, "choice_pair_tie", 3 * h, h, 1)?;
            let on = hd.is_some() && m.read_flag("choice_pair_tie_on")?;
            (hd, on)
        } else {
            (None, false)
        };

        let which_tool = if cfg.has_active_head("which_tool") && m.contains("which_tool.weight") {
            let (_, w) = m.read_f32("which_tool.weight", Some(&[1, h]))?;
            let (_, b) = m.read_f32("which_tool.bias", Some(&[1]))?;
            let (_, mu) = read_or_default(m, "which_tool_mu", h, 0.0)?;
            let (_, sd) = read_or_default(m, "which_tool_sd", h, 1.0)?;
            let temp = read_scalar_or(m, "which_tool_temp", 1.0)?;
            let active = m.read_flag("which_tool_on")?;
            Some(WhichToolHead { w, b, mu, sd, temp, active })
        } else {
            None
        };

        let (route_attr, route_attr_on) = if cfg.has_active_head("route_attr") {
            let hd = MlpLnHead::load_optional(m, "route_attr", h, h, 20)?;
            let on = hd.is_some() && m.read_flag("route_attr_on")?;
            (hd, on)
        } else {
            (None, false)
        };
        let route_attr_bias = if (cfg.has_active_head("route_attr") || cfg.has_active_head("choice_lm"))
            && m.contains("route_attr.3.bias")
        {
            let (_, b) = m.read_f32("route_attr.3.bias", Some(&[20]))?;
            if b.iter().any(|v| !v.is_finite()) {
                bail!("route_attr.3.bias contains non-finite values");
            }
            let mut arr = [0.0f32; 20];
            arr.copy_from_slice(&b);
            Some(arr)
        } else {
            None
        };
        let (route_pair, route_pair_on) = if cfg.has_active_head("route_pair") {
            let hd = MlpLnHead::load_optional(m, "route_pair", 3 * h, h, 1)?;
            let on = hd.is_some() && m.read_flag("route_pair_on")?;
            (hd, on)
        } else {
            (None, false)
        };
        let route_pair_temp = read_scalar_or(m, "route_pair_temp", 1.0)?;
        let (route_pair_tie, route_pair_tie_on) = if cfg.has_active_head("route_pair_tie") {
            let hd = MlpLnHead::load_optional(m, "route_pair_tie", 3 * h, h, 1)?;
            let on = hd.is_some() && m.read_flag("route_pair_tie_on")?;
            (hd, on)
        } else {
            (None, false)
        };

        let noul_present = m.contains("noul_pairm.0.weight");
        let (
            noul_pairm,
            noul_pairm_mu,
            noul_pairm_sd,
            noul_pairm_mmu,
            noul_pairm_msd,
            noul_pairm_temp,
            noul_pairm_temp_base,
            noul_pairm_v2,
            noul_pairm_gate,
            noul_pairm_roomgate,
            noul_pairm_x,
        ) = if noul_present {
            let noul_pairm = MlpLnHead::load(m, "noul_pairm", 3 * h, 256, 1)?;
            let (_, noul_pairm_mu) = m.read_f32("noul_pairm_mu", Some(&[h]))?;
            let (_, noul_pairm_sd) = m.read_f32("noul_pairm_sd", Some(&[h]))?;
            let (_, noul_pairm_mmu) = m.read_f32("noul_pairm_mmu", Some(&[8]))?;
            let (_, noul_pairm_msd) = m.read_f32("noul_pairm_msd", Some(&[8]))?;
            let noul_pairm_temp = (dt.noul as f32).max(TEMP_CLAMP);
            let noul_pairm_temp_base = if let Some(tb) = dt.noul_pairm_temp_base {
                (tb as f32).max(TEMP_CLAMP)
            } else {
                read_scalar_or(m, "noul_pairm_temp_base", 1.0)?
            };
            let noul_pairm_v2 = m.read_flag("noul_pairm_v2")?;
            let noul_pairm_gate = m.read_flag("noul_pairm_gate")?;
            let noul_pairm_roomgate = m.read_flag("noul_pairm_roomgate")?;

            let (_, qatt_w) = m.read_f32("noul_pairm_x.qatt.weight", Some(&[1, h]))?;
            let (_, qatt_b) = m.read_f32("noul_pairm_x.qatt.bias", Some(&[1]))?;
            let (_, qproj_w) = m.read_f32("noul_pairm_x.qproj.weight", Some(&[64, h]))?;
            let (_, qproj_b) = m.read_f32("noul_pairm_x.qproj.bias", Some(&[64]))?;
            let (_, sproj_w) = m.read_f32("noul_pairm_x.sproj.weight", Some(&[64, h]))?;
            let (_, sproj_b) = m.read_f32("noul_pairm_x.sproj.bias", Some(&[64]))?;
            let (_, aproj_w) = m.read_f32("noul_pairm_x.aproj.weight", Some(&[64, h]))?;
            let (_, aproj_b) = m.read_f32("noul_pairm_x.aproj.bias", Some(&[64]))?;
            let j_head = MlpLnHead::load(m, "noul_pairm_x.j", 8 + 3 * 64 + 1, 128, 1)?;
            let neg_head = MlpLnHead::load(m, "noul_pairm_x.neg", 2 * h, 64, 1)?;
            let noul_pairm_x = NoulPairmX {
                qatt_w,
                qatt_b,
                qproj_w,
                qproj_b,
                sproj_w,
                sproj_b,
                aproj_w,
                aproj_b,
                j: j_head,
                neg: neg_head,
            };
            (
                Some(noul_pairm),
                noul_pairm_mu,
                noul_pairm_sd,
                noul_pairm_mmu,
                noul_pairm_msd,
                noul_pairm_temp,
                noul_pairm_temp_base,
                noul_pairm_v2,
                noul_pairm_gate,
                noul_pairm_roomgate,
                Some(noul_pairm_x),
            )
        } else {
            (
                None,
                vec![0.0; h],
                vec![1.0; h],
                vec![0.0; 8],
                vec![1.0; 8],
                (dt.noul as f32).max(TEMP_CLAMP),
                1.0,
                false,
                false,
                false,
                None,
            )
        };

        let (noul_well, noul_well_on) = if cfg.has_active_head("noul_well") {
            let hd = MlpLnHead::load_optional(m, "noul_well", 5 * h + 8, 256, 1)?;
            let on = hd.is_some() && m.read_flag("noul_well_on")?;
            (hd, on)
        } else {
            (None, false)
        };
        let (noul_w5p, noul_w5p_on) = if cfg.has_active_head("noul_w5p") {
            let hd = MlpLnHead::load_optional(m, "noul_w5p", 5 * h + 8, 256, 1)?;
            let on = hd.is_some() && m.read_flag("noul_w5p_on")?;
            (hd, on)
        } else {
            (None, false)
        };
        let noul_w5l_on = m.read_flag("noul_w5l_on")?;
        let noul_w5l_p = if m.contains("noul_w5l_p") {
            let (_, v) = m.read_f32("noul_w5l_p", Some(&[5]))?;
            [v[0], v[1], v[2], v[3], v[4]]
        } else {
            [0.0; 5]
        };

        let score_pairm = if m.contains("score_pairm.ctx.0.weight") {
            let score_ctx = MlpLnHead::load(m, "score_pairm.ctx", 5 * h, 256, 128)?;
            let score_rung = MlpLnHead::load(m, "score_pairm.rung", 3 * h, 256, 128)?;
            let (_, match0_w) = m.read_f32("score_pairm.match.0.weight", Some(&[64, 4]))?;
            let (_, match0_b) = m.read_f32("score_pairm.match.0.bias", Some(&[64]))?;
            let (_, match2_w) = m.read_f32("score_pairm.match.2.weight", Some(&[128, 64]))?;
            let (_, match2_b) = m.read_f32("score_pairm.match.2.bias", Some(&[128]))?;
            let (_, sp_mu) = m.read_f32("score_pairm_mu", Some(&[h]))?;
            let (_, sp_sd) = m.read_f32("score_pairm_sd", Some(&[h]))?;
            let (_, sp_mmu) = m.read_f32("score_pairm_mmu", Some(&[4]))?;
            let (_, sp_msd) = m.read_f32("score_pairm_msd", Some(&[4]))?;
            let sp_temp = (dt.score as f32).max(TEMP_CLAMP);
            Some(ScorePairmHead {
                ctx: score_ctx,
                rung: score_rung,
                match0_w,
                match0_b,
                match2_w,
                match2_b,
                mu: sp_mu,
                sd: sp_sd,
                mmu: sp_mmu,
                msd: sp_msd,
                temp: sp_temp,
            })
        } else {
            None
        };

        let score_trim = if cfg.has_active_head("score_trim") && m.contains("score_trim.skip.weight") {
            let (_, skip_w) = m.read_f32("score_trim.skip.weight", Some(&[4, 5]))?;
            let (_, skip_b) = m.read_f32("score_trim.skip.bias", Some(&[4]))?;
            let (s0, mlp0_w) = m.read_f32("score_trim.mlp.0.weight", None)?;
            if s0.len() != 2 || s0[1] != 5 {
                bail!("score_trim.mlp.0.weight expected [hid, 5], got {s0:?}");
            }
            let hid = s0[0];
            let (_, mlp0_b) = m.read_f32("score_trim.mlp.0.bias", Some(&[hid]))?;
            let (_, mlp2_w) = m.read_f32("score_trim.mlp.2.weight", Some(&[4, hid]))?;
            let (_, mlp2_b) = m.read_f32("score_trim.mlp.2.bias", Some(&[4]))?;
            let rr_mu = read_scalar_or(m, "score_trim_rr_mu", 0.0)?;
            let rr_sd = read_scalar_or(m, "score_trim_rr_sd", 1.0)?;
            // Apply pure-JSON config.score_trim_tilt override when set
            let tilt = if let Some(t) = cfg.score_trim_tilt {
                t as f32
            } else {
                read_scalar_or(m, "score_trim_tilt", 0.0)?
            };
            let active = m.read_flag("score_trim_on")?;
            Some(ScoreTrimHead { skip_w, skip_b, mlp0_w, mlp0_b, mlp2_w, mlp2_b, hid, rr_mu, rr_sd, tilt, active })
        } else {
            None
        };

        let (uns_head, read_heads) = if bundle.ns_organ_loaded {
            let uns_head = match (&bundle.ns_enc, &cfg.uns) {
                (Some(ns_arch), Some(uns_meta)) if ns_arch.contains("uns_head.mlp.0.weight") => {
                    Some(UrgencyNsHead::load_with_default_temp(
                        ns_arch,
                        uns_meta,
                        cfg.default_temps.urgency,
                    )?)
                }
                _ => None,
            };
            let read_heads = load_read_heads(bundle)?;
            (uns_head, read_heads)
        } else {
            (None, BTreeMap::new())
        };

        Ok(Self {
            hidden: h,
            choice_head_w,
            choice_lm,
            choice_v2,
            choice_pair_mu,
            choice_pair_sd,
            choice_pair_temp,
            choice_pair,
            choice_pair_tie,
            choice_pair_tie_on,
            which_tool,
            route_attr,
            route_attr_on,
            route_attr_bias,
            route_pair,
            route_pair_on,
            route_pair_temp,
            route_pair_tie,
            route_pair_tie_on,
            noul_pairm,
            noul_pairm_mu,
            noul_pairm_sd,
            noul_pairm_mmu,
            noul_pairm_msd,
            noul_pairm_temp,
            noul_pairm_temp_base,
            noul_pairm_v2,
            noul_pairm_gate,
            noul_pairm_roomgate,
            noul_pairm_x,
            noul_well,
            noul_well_on,
            noul_w5p,
            noul_w5p_on,
            noul_w5l_p,
            noul_w5l_on,
            score_pairm,
            score_trim,
            uns_head,
            read_heads,
        })
    }

    fn check_h(&self, v: &[f32], who: &str) -> Result<()> {
        if v.len() != self.hidden {
            bail!("{who}: expected dim {}, got {}", self.hidden, v.len());
        }
        Ok(())
    }

    // -----------------------------------------------------------------------
    // 1. Choice & Which-Tool
    // -----------------------------------------------------------------------

    /// Linear `choice_head` scalar score (`dot(choice_head.weight, pooled)`).
    pub fn choice_linear_score(&self, pooled: &[f32]) -> Result<f32> {
        let w = self
            .choice_head_w
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("choice_head is not loaded in this bundle"))?;
        self.check_h(pooled, "choice_linear_score")?;
        Ok(linear_f32(pooled, w, None, 1, self.hidden)[0])
    }

    fn zscore_pair_choice(&self, h_req: &[f32], h_opt: &[f32]) -> Result<Vec<f32>> {
        self.check_h(h_req, "zscore_pair_choice.h_req")?;
        self.check_h(h_opt, "zscore_pair_choice.h_opt")?;
        let a = zscore_clamp_f32(h_req, &self.choice_pair_mu, &self.choice_pair_sd, SD_CLAMP);
        let b = zscore_clamp_f32(h_opt, &self.choice_pair_mu, &self.choice_pair_sd, SD_CLAMP);
        Ok(pair_cat(&a, &b))
    }

    pub fn choice_pair_score(&self, h_req: &[f32], h_opt: &[f32], calibrated: bool, which_tool: bool) -> Result<f32> {
        let head = self.choice_pair.as_ref().ok_or_else(|| anyhow::anyhow!("choice_pair head not present"))?;
        let x = self.zscore_pair_choice(h_req, h_opt)?;
        let mut z = head.forward_scalar(&x)?;
        if which_tool && self.choice_pair_tie_on {
            if let Some(tie) = &self.choice_pair_tie {
                z += tie.forward_scalar(&x)?;
            }
        }
        Ok(if calibrated { z / self.choice_pair_temp.max(TEMP_CLAMP) } else { z })
    }

    pub fn which_tool_logit(&self, pooled: &[f32], calibrated: bool) -> Result<f32> {
        let wt = self.which_tool.as_ref().ok_or_else(|| anyhow::anyhow!("which_tool head not present"))?;
        self.check_h(pooled, "which_tool_logit")?;
        let x = zscore_clamp_f32(pooled, &wt.mu, &wt.sd, SD_CLAMP);
        let z = linear_f32(&x, &wt.w, Some(&wt.b), 1, self.hidden)[0];
        Ok(if calibrated { z / wt.temp.max(TEMP_CLAMP) } else { z })
    }

    // -----------------------------------------------------------------------
    // 2. Route (attributes + pair)
    // -----------------------------------------------------------------------

    /// 20-logit attribute vector (`depth[4] | stakes[4] | horizon[3] | domain[7] | bulk[2]`).
    pub fn route_attr_logits(&self, h_req: &[f32]) -> Result<[f32; 20]> {
        let head = self.route_attr.as_ref().ok_or_else(|| anyhow::anyhow!("route_attr head not present"))?;
        self.check_h(h_req, "route_attr_logits")?;
        let a = zscore_clamp_f32(h_req, &self.choice_pair_mu, &self.choice_pair_sd, SD_CLAMP);
        let v = head.forward(&a)?;
        let mut out = [0.0f32; 20];
        out.copy_from_slice(&v);
        Ok(out)
    }

    pub fn route_pair_score(&self, h_req: &[f32], h_opt: &[f32], calibrated: bool) -> Result<f32> {
        let head = self.route_pair.as_ref().ok_or_else(|| anyhow::anyhow!("route_pair head not present"))?;
        let x = self.zscore_pair_choice(h_req, h_opt)?;
        let mut z = head.forward_scalar(&x)?;
        if self.route_pair_tie_on {
            if let Some(tie) = &self.route_pair_tie {
                z += tie.forward_scalar(&x)?;
            }
        }
        Ok(if calibrated { z / self.route_pair_temp.max(TEMP_CLAMP) } else { z })
    }

    // -----------------------------------------------------------------------
    // 3. Noul (pairm + v2 + neg gate + well + w5p + w5l)
    // -----------------------------------------------------------------------

    pub fn noul_pair_features(&self, s_mean: &[f32], a_mean: &[f32]) -> Result<Vec<f32>> {
        self.check_h(s_mean, "noul_pair_features.s_mean")?;
        self.check_h(a_mean, "noul_pair_features.a_mean")?;
        let s = zscore_clamp_f32(s_mean, &self.noul_pairm_mu, &self.noul_pairm_sd, SD_CLAMP);
        let a = zscore_clamp_f32(a_mean, &self.noul_pairm_mu, &self.noul_pairm_sd, SD_CLAMP);
        Ok(pair_cat(&s, &a))
    }

    pub fn noul_pairm_score(&self, s_mean: &[f32], a_mean: &[f32]) -> Result<f32> {
        let head = self
            .noul_pairm
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("noul_pairm head is not loaded in this bundle"))?;
        let x = self.noul_pair_features(s_mean, a_mean)?;
        head.forward_scalar(&x)
    }

    /// 8-feature match vector `[maxsim4(hd, tg), maxsim4(q, st)]` over `embed.weight` & `noul_pairm_idf`.
    pub fn noul_pairm_match(
        &self,
        archive: &MmapArchive,
        ids_hd: &[u32],
        ids_tg: &[u32],
        ids_q: &[u32],
        ids_st: &[u32],
    ) -> Result<[f32; 8]> {
        let m1 = maxsim4(archive, ids_hd, ids_tg, "noul_pairm_idf")?;
        let m2 = maxsim4(archive, ids_q, ids_st, "noul_pairm_idf")?;
        Ok([m1[0], m1[1], m1[2], m1[3], m2[0], m2[1], m2[2], m2[3]])
    }

    /// Learned attention pool over L2-normalized token embeddings (`noul_pairm_qpool`).
    pub fn noul_pairm_qpool(&self, archive: &MmapArchive, ids_q: &[u32]) -> Result<Vec<f32>> {
        if ids_q.is_empty() {
            return Ok(vec![0.0; self.hidden]);
        }
        let (h, raw) = archive.gather_rows_f32("embed.weight", ids_q)?;
        if h != self.hidden {
            bail!("noul_pairm_qpool: embed dim {h} != {}", self.hidden);
        }
        let x_head = self
            .noul_pairm_x
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("noul_pairm_x head is not loaded in this bundle"))?;
        let t = ids_q.len();
        let mut e_unit = vec![0.0f32; t * h];
        let mut logits = Vec::with_capacity(t);
        for i in 0..t {
            let u = l2_normalize_f32(&raw[i * h..(i + 1) * h]);
            let w = linear_f32(&u, &x_head.qatt_w, Some(&x_head.qatt_b), 1, h)[0];
            logits.push(w);
            e_unit[i * h..(i + 1) * h].copy_from_slice(&u);
        }
        let att = softmax_f32(&logits);
        let mut out = vec![0.0f32; h];
        for i in 0..t {
            let wi = att[i];
            let row = &e_unit[i * h..(i + 1) * h];
            for j in 0..h {
                out[j] += wi * row[j];
            }
        }
        Ok(out)
    }

    /// Question-only negation gate: `z * (1 - 2 * sigmoid(neg([qn, az])))`.
    pub fn apply_neg_gate(&self, z: f32, a_mean: &[f32], qn: &[f32]) -> Result<f32> {
        self.check_h(a_mean, "apply_neg_gate.a_mean")?;
        self.check_h(qn, "apply_neg_gate.qn")?;
        if !self.noul_pairm_gate {
            return Ok(z);
        }
        let az = zscore_clamp_f32(a_mean, &self.noul_pairm_mu, &self.noul_pairm_sd, SD_CLAMP);
        let mut cat = Vec::with_capacity(2 * self.hidden);
        cat.extend_from_slice(qn);
        cat.extend_from_slice(&az);
        let x_head = self
            .noul_pairm_x
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("noul_pairm_x head is not loaded in this bundle"))?;
        let n = x_head.neg.forward_scalar(&cat)?;
        Ok(z * (1.0 - 2.0 * sigmoid_f32(n)))
    }

    /// Full `noul_pairm_v2_raw` score (with optional `extra_resid` summed inside the negation gate).
    pub fn noul_pairm_v2_raw(
        &self,
        s_mean: &[f32],
        a_mean: &[f32],
        m8: &[f32; 8],
        qp: &[f32],
        qn: &[f32],
        extra_resid: Option<f32>,
    ) -> Result<f32> {
        self.check_h(s_mean, "noul_pairm_v2_raw.s_mean")?;
        self.check_h(a_mean, "noul_pairm_v2_raw.a_mean")?;
        self.check_h(qp, "noul_pairm_v2_raw.qp")?;
        self.check_h(qn, "noul_pairm_v2_raw.qn")?;
        let mut z0 = self.noul_pairm_score(s_mean, a_mean)?;
        if self.noul_pairm_v2 {
            let sz = zscore_clamp_f32(s_mean, &self.noul_pairm_mu, &self.noul_pairm_sd, SD_CLAMP);
            let az = zscore_clamp_f32(a_mean, &self.noul_pairm_mu, &self.noul_pairm_sd, SD_CLAMP);
            let mz = zscore_clamp_f32(m8, &self.noul_pairm_mmu, &self.noul_pairm_msd, SD_CLAMP);
            let x = self
                .noul_pairm_x
                .as_ref()
                .ok_or_else(|| anyhow::anyhow!("noul_pairm_x head is not loaded in this bundle"))?;
            let qpr = linear_f32(qp, &x.qproj_w, Some(&x.qproj_b), 64, self.hidden);
            let spr = linear_f32(&sz, &x.sproj_w, Some(&x.sproj_b), 64, self.hidden);
            let apr = linear_f32(&az, &x.aproj_w, Some(&x.aproj_b), 64, self.hidden);
            let mut j_in = Vec::with_capacity(8 + 3 * 64 + 1);
            j_in.extend_from_slice(&mz);
            j_in.extend_from_slice(&qpr);
            j_in.extend_from_slice(&spr);
            j_in.extend_from_slice(&apr);
            j_in.push(z0);
            z0 += x.j.forward_scalar(&j_in)?;
            if let Some(er) = extra_resid {
                z0 += er;
            }
            z0 = self.apply_neg_gate(z0, a_mean, qn)?;
        }
        Ok(z0)
    }

    fn well_x(&self, s_mean: &[f32], a_mean: &[f32], m8: &[f32; 8], qp: &[f32]) -> Result<Vec<f32>> {
        self.check_h(qp, "well_x.qp")?;
        let pair = self.noul_pair_features(s_mean, a_mean)?;
        let mz = zscore_clamp_f32(m8, &self.noul_pairm_mmu, &self.noul_pairm_msd, SD_CLAMP);
        let su = l2_normalize_f32(s_mean);
        let mut out = Vec::with_capacity(5 * self.hidden + 8);
        out.extend_from_slice(&pair);
        out.extend_from_slice(&mz);
        out.extend_from_slice(qp);
        for (&q, &s) in qp.iter().zip(&su) {
            out.push(q * s);
        }
        Ok(out)
    }

    pub fn noul_well_score(&self, s_mean: &[f32], a_mean: &[f32], m8: &[f32; 8], qp: &[f32]) -> Result<f32> {
        let head = self.noul_well.as_ref().ok_or_else(|| anyhow::anyhow!("noul_well head not present"))?;
        head.forward_scalar(&self.well_x(s_mean, a_mean, m8, qp)?)
    }

    pub fn noul_w5p_score(&self, s_mean: &[f32], a_mean: &[f32], m8: &[f32; 8], qp: &[f32]) -> Result<f32> {
        let head = self.noul_w5p.as_ref().ok_or_else(|| anyhow::anyhow!("noul_w5p head not present"))?;
        head.forward_scalar(&self.well_x(s_mean, a_mean, m8, qp)?)
    }

    pub fn noul_w5l_apply(&self, z: f32, m8: &[f32; 8], sign: f32) -> f32 {
        if sign == 0.0 || !self.noul_w5l_on {
            return z;
        }
        let mz = zscore_clamp_f32(m8, &self.noul_pairm_mmu, &self.noul_pairm_msd, SD_CLAMP);
        let p = &self.noul_w5l_p;
        let dot = mz[0] * p[1] + mz[1] * p[2] + mz[2] * p[3] + mz[3] * p[4];
        z * p[0].exp() + sign * dot
    }

    // -----------------------------------------------------------------------
    // 4. Score (score_pairm + score_trim)
    // -----------------------------------------------------------------------

    pub fn score_pairm_match(&self, archive: &MmapArchive, ids_hd: &[u32], ids_tl: &[u32]) -> Result<[f32; 4]> {
        maxsim4(archive, ids_hd, ids_tl, "score_pairm_idf")
    }

    /// Raw ladder logits `[R]` for rungs `g_list` (`R` vectors of length `h`).
    pub fn score_pairm_raw(
        &self,
        hd: &[f32],
        tl: &[f32],
        a: &[f32],
        g_list: &[Vec<f32>],
        mt: &[f32; 4],
    ) -> Result<Vec<f32>> {
        if g_list.is_empty() {
            bail!("score_pairm_raw: empty rung list");
        }
        self.check_h(hd, "score_pairm_raw.hd")?;
        self.check_h(tl, "score_pairm_raw.tl")?;
        self.check_h(a, "score_pairm_raw.a")?;
        for (ri, g) in g_list.iter().enumerate() {
            if g.len() != self.hidden {
                bail!("score_pairm_raw: rung {ri} dim {} != {}", g.len(), self.hidden);
            }
        }
        let sp = self
            .score_pairm
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("score_pairm head is not loaded in this bundle"))?;
        let h = self.hidden;
        let z = |v: &[f32]| zscore_clamp_f32(v, &sp.mu, &sp.sd, SD_CLAMP);
        let hdz = z(hd);
        let tlz = z(tl);
        let az = z(a);

        // ctx input: [hd, tl, a, hd * tl, |hd - tl|]
        let mut ctx_in = Vec::with_capacity(5 * h);
        ctx_in.extend_from_slice(&hdz);
        ctx_in.extend_from_slice(&tlz);
        ctx_in.extend_from_slice(&az);
        for i in 0..h {
            ctx_in.push(hdz[i] * tlz[i]);
        }
        for i in 0..h {
            ctx_in.push((hdz[i] - tlz[i]).abs());
        }
        let mut c = sp.ctx.forward(&ctx_in)?;

        let mz = zscore_clamp_f32(mt, &sp.mmu, &sp.msd, SD_CLAMP);
        let m_out = mlp_plain_f32(&mz, &sp.match0_w, &sp.match0_b, &sp.match2_w, &sp.match2_b, 4, 64, 128);
        for i in 0..128 {
            c[i] += m_out[i];
        }

        // Mean of raw rungs `gbar` (then z-scored, matching the Python reference: gbar = g.mean(0), then z(gbar))
        let r_cnt = g_list.len();
        let mut gbar = vec![0.0f32; h];
        for g in g_list {
            for i in 0..h {
                gbar[i] += g[i];
            }
        }
        for v in &mut gbar {
            *v /= r_cnt as f32;
        }
        let gbarz = z(&gbar);

        let inv_sqrt = 1.0 / (128.0f32).sqrt();
        let mut out = Vec::with_capacity(r_cnt);
        let mut r_in = Vec::with_capacity(3 * h);
        for g in g_list {
            let gz = z(g);
            r_in.clear();
            r_in.extend_from_slice(&gz);
            for i in 0..h {
                r_in.push(gz[i] - gbarz[i]);
            }
            for i in 0..h {
                r_in.push(az[i] * gz[i]);
            }
            let r_emb = sp.rung.forward(&r_in)?;
            let dot: f32 = c.iter().zip(&r_emb).map(|(&x, &y)| x * y).sum();
            out.push(dot * inv_sqrt);
        }
        Ok(out)
    }

    /// 4-rung `score_trim` residual logits given `base [4]` and rerank scalar `rr`.
    pub fn score_trim_residual(&self, base: &[f32; 4], rr: f32) -> Result<[f32; 4]> {
        let st = self.score_trim.as_ref().ok_or_else(|| anyhow::anyhow!("score_trim head not present"))?;
        let rz = (rr - st.rr_mu) / st.rr_sd.max(SD_CLAMP);
        let g = [base[0], base[1], base[2], base[3], rz];
        let skip = linear_f32(&g, &st.skip_w, Some(&st.skip_b), 4, 5);
        let mlp = mlp_plain_f32(&g, &st.mlp0_w, &st.mlp0_b, &st.mlp2_w, &st.mlp2_b, 5, st.hid, 4);
        let mut out = [0.0f32; 4];
        for i in 0..4 {
            out[i] = skip[i] + mlp[i] + st.tilt * rz * (i as f32);
        }
        Ok(out)
    }
}

/// `[b, a * b, |a - b|]` concatenation shared by `choice_pair`, `route_pair`, and `noul_pairm`.
fn pair_cat(a: &[f32], b: &[f32]) -> Vec<f32> {
    let n = a.len();
    let mut out = Vec::with_capacity(3 * n);
    out.extend_from_slice(b);
    for i in 0..n {
        out.push(a[i] * b[i]);
    }
    for i in 0..n {
        out.push((a[i] - b[i]).abs());
    }
    out
}

fn read_or_default(m: &MmapArchive, name: &str, len: usize, fill: f32) -> Result<(Vec<usize>, Vec<f32>)> {
    if m.contains(name) {
        m.read_f32(name, Some(&[len]))
    } else {
        Ok((vec![len], vec![fill; len]))
    }
}

fn read_scalar_or(m: &MmapArchive, name: &str, default: f32) -> Result<f32> {
    if m.contains(name) {
        m.read_scalar_f32(name)
    } else {
        Ok(default)
    }
}
