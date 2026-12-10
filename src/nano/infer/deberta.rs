// SPDX-License-Identifier: Apache-2.0
//! Clean-room Apache-2.0 DeBERTa-v2/v3 sequence-classification encoder (`ns_enc`),
//! plus `UrgencyNSHead` (`uns_head.*`) and per-read residual `ReadHead` (`rh_*_head.*`).
//!
//! Runs all heavy projections and attention matmuls on `core::Device` (CPU, Apple Metal, Vulkan)
//! via `InferCtx<D>` while keeping `word_embeddings.weight` memory-mapped in `NanoBundle`.

use std::collections::BTreeMap;
use std::rc::Rc;

use anyhow::{bail, Context, Result};
use serde::{Deserialize, Serialize};

use super::bundle::{MmapArchive, NanoBundle, ReadHeadMeta, UnsMeta};
use super::{gelu_exact, linear_f32, mlp_plain_f32, zscore_clamp_f32, InferCtx, InferScope};
use crate::core::{Device, Op, Tensor};

/// DeBERTa-v2/v3 architecture parameters (`ns_enc/config.json`).
#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct DebertaConfig {
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub intermediate_size: usize,
    pub vocab_size: usize,
    #[serde(default = "default_ln_eps")]
    pub layer_norm_eps: f64,
    #[serde(default = "default_max_pos")]
    pub max_position_embeddings: usize,
    #[serde(default = "default_max_rel")]
    pub max_relative_positions: i64,
    #[serde(default = "default_pos_buckets")]
    pub position_buckets: i64,
    #[serde(default = "default_true")]
    pub relative_attention: bool,
    #[serde(default = "default_true")]
    pub share_att_key: bool,
    #[serde(default)]
    pub norm_rel_ebd: String,
    #[serde(default = "default_pos_att_type")]
    pub pos_att_type: PosAttType,
    #[serde(default = "default_num_labels")]
    pub num_labels: usize,
}

/// Accepts either `"p2c|c2p"` string or `["p2c", "c2p"]` JSON array.
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(untagged)]
pub enum PosAttType {
    Str(String),
    List(Vec<String>),
}

impl PosAttType {
    pub fn has(&self, key: &str) -> bool {
        match self {
            PosAttType::Str(s) => s.split('|').any(|p| p.trim().eq_ignore_ascii_case(key)),
            PosAttType::List(v) => v.iter().any(|p| p.trim().eq_ignore_ascii_case(key)),
        }
    }
}

fn default_ln_eps() -> f64 { 1e-7 }
fn default_max_pos() -> usize { 512 }
fn default_max_rel() -> i64 { -1 }
fn default_pos_buckets() -> i64 { -1 }
fn default_true() -> bool { true }
fn default_pos_att_type() -> PosAttType { PosAttType::Str("p2c|c2p".to_string()) }
fn default_num_labels() -> usize { 1 }

impl DebertaConfig {
    pub fn effective_max_rel(&self) -> usize {
        if self.max_relative_positions <= 0 {
            self.max_position_embeddings
        } else {
            self.max_relative_positions as usize
        }
    }

    pub fn effective_pos_buckets(&self) -> usize {
        if self.position_buckets <= 0 {
            0
        } else {
            self.position_buckets as usize
        }
    }

    /// `pos_ebd_size` matching DeBERTa-v2 (`position_buckets` when > 0, else `max_relative_positions`).
    pub fn pos_ebd_size(&self) -> usize {
        let b = self.effective_pos_buckets();
        if b > 0 { b } else { self.effective_max_rel() }
    }

    pub fn validate(&self) -> Result<()> {
        if self.hidden_size == 0 || self.num_hidden_layers == 0 || self.num_attention_heads == 0
            || self.intermediate_size == 0 || self.vocab_size == 0
        {
            bail!("DeBERTa config dimensions must all be > 0: {self:?}");
        }
        if self.num_labels == 0 {
            bail!("DeBERTa config num_labels must be > 0");
        }
        if self.hidden_size % self.num_attention_heads != 0 {
            bail!(
                "DeBERTa hidden_size ({}) not divisible by num_attention_heads ({})",
                self.hidden_size,
                self.num_attention_heads
            );
        }
        if !self.layer_norm_eps.is_finite() || self.layer_norm_eps <= 0.0 {
            bail!("DeBERTa layer_norm_eps must be finite > 0");
        }
        if self.relative_attention {
            if !self.share_att_key {
                bail!("DeBERTa share_att_key=false (separate pos_query_proj/pos_key_proj) is not supported");
            }
            if self.pos_ebd_size() == 0 {
                bail!("DeBERTa relative_attention=true requires pos_ebd_size > 0");
            }
        }
        Ok(())
    }
}

struct LinearW {
    w: Tensor,
    b: Tensor,
}

struct LnW {
    w: Tensor,
    b: Tensor,
}

struct DebertaLayer {
    q: LinearW,
    k: LinearW,
    v: LinearW,
    att_out: LinearW,
    att_ln: LnW,
    ffn_in: LinearW,
    ffn_out: LinearW,
    out_ln: LnW,
}

/// Output of a DeBERTa encoder pass: scalar entailment logit and `[hidden_size]` mean-pooled state.
#[derive(Clone, Debug)]
pub struct DebertaOutput {
    pub logit: f32,
    pub mean_pool: Vec<f32>,
    pub cls_hidden: Vec<f32>,
}

/// Pure-Rust DeBERTa-v2/v3 sequence-classification encoder on `core::Device`.
pub struct DebertaEncoder<D: Device> {
    cfg: DebertaConfig,
    emb_ln: LnW,
    rel_emb: Option<Tensor>, // pre-normalized [2 * att_span, hidden] when relative_attention=true
    layers: Vec<DebertaLayer>,
    pooler_w: Vec<f32>, // [h, h]
    pooler_b: Vec<f32>, // [h]
    cls_w: Vec<f32>,    // [num_labels, h]
    cls_b: Vec<f32>,    // [num_labels]
    pub max_len: usize,
    pub tpl: String,
    _marker: std::marker::PhantomData<D>,
}

impl<D: Device> DebertaEncoder<D> {
    /// Load DeBERTa-v2/v3 weights from `bundle.ns_enc` (`ns_enc.*` prefix) onto `ctx.dev`.
    /// `word_embeddings.weight` stays memory-mapped on host.
    pub fn load(ctx: &mut InferCtx<D>, bundle: &NanoBundle) -> Result<Self> {
        let ns_meta = bundle.config.ns_enc.as_ref().context("bundle has no ns_enc metadata")?;
        let ns_cfg = bundle.ns_config.as_ref().context("bundle has no ns_enc config")?.clone();
        let archive = bundle.ns_enc.as_ref().context("bundle has no ns_enc safetensors")?;
        Self::load_from_archive(ctx, archive, "ns_enc.", ns_cfg, ns_meta.max_len, ns_meta.tpl.clone())
    }

    /// Load from any archive and prefix (also used by synthetic unit tests).
    pub fn load_from_archive(
        ctx: &mut InferCtx<D>,
        archive: &MmapArchive,
        prefix: &str,
        cfg: DebertaConfig,
        max_len: usize,
        tpl: String,
    ) -> Result<Self> {
        cfg.validate()?;
        if max_len == 0 {
            bail!("DeBERTa max_len must be > 0");
        }
        let (h, f) = (cfg.hidden_size, cfg.intermediate_size);

        let load_ln = |ctx: &mut InferCtx<D>, pfx: &str| -> Result<LnW> {
            let (_, w) = archive.read_f32(&format!("{prefix}{pfx}.weight"), Some(&[h]))?;
            let (_, b) = archive.read_f32(&format!("{prefix}{pfx}.bias"), Some(&[h]))?;
            Ok(LnW {
                w: ctx.upload_persist(&format!("deberta.{pfx}.w"), &[h], &w)?,
                b: ctx.upload_persist(&format!("deberta.{pfx}.b"), &[h], &b)?,
            })
        };
        let load_lin = |ctx: &mut InferCtx<D>, pfx: &str, out_d: usize, in_d: usize| -> Result<LinearW> {
            let (_, w) = archive.read_f32(&format!("{prefix}{pfx}.weight"), Some(&[out_d, in_d]))?;
            let (_, b) = archive.read_f32(&format!("{prefix}{pfx}.bias"), Some(&[out_d]))?;
            Ok(LinearW {
                w: ctx.upload_persist(&format!("deberta.{pfx}.w"), &[out_d, in_d], &w)?,
                b: ctx.upload_persist(&format!("deberta.{pfx}.b"), &[out_d], &b)?,
            })
        };

        let emb_ln = load_ln(ctx, "deberta.embeddings.LayerNorm")?;

        // Load and pre-normalize rel_embeddings only when relative_attention is enabled.
        let rel_emb = if cfg.relative_attention {
            let att_span = cfg.pos_ebd_size();
            let rel_rows = 2 * att_span;
            let (_, mut rel_raw) = archive.read_f32(
                &format!("{prefix}deberta.encoder.rel_embeddings.weight"),
                Some(&[rel_rows, h]),
            )?;
            if cfg.norm_rel_ebd.to_ascii_lowercase().contains("layer_norm") {
                let (_, rw) = archive.read_f32(&format!("{prefix}deberta.encoder.LayerNorm.weight"), Some(&[h]))?;
                let (_, rb) = archive.read_f32(&format!("{prefix}deberta.encoder.LayerNorm.bias"), Some(&[h]))?;
                rel_raw = super::layer_norm_rows_f32(&rel_raw, rel_rows, h, &rw, &rb, cfg.layer_norm_eps);
            }
            Some(ctx.upload_persist("deberta.rel_emb", &[rel_rows, h], &rel_raw)?)
        } else {
            None
        };

        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for i in 0..cfg.num_hidden_layers {
            let lp = format!("deberta.encoder.layer.{i}");
            layers.push(DebertaLayer {
                q: load_lin(ctx, &format!("{lp}.attention.self.query_proj"), h, h)?,
                k: load_lin(ctx, &format!("{lp}.attention.self.key_proj"), h, h)?,
                v: load_lin(ctx, &format!("{lp}.attention.self.value_proj"), h, h)?,
                att_out: load_lin(ctx, &format!("{lp}.attention.output.dense"), h, h)?,
                att_ln: load_ln(ctx, &format!("{lp}.attention.output.LayerNorm"))?,
                ffn_in: load_lin(ctx, &format!("{lp}.intermediate.dense"), f, h)?,
                ffn_out: load_lin(ctx, &format!("{lp}.output.dense"), h, f)?,
                out_ln: load_ln(ctx, &format!("{lp}.output.LayerNorm"))?,
            });
        }

        let (_, pooler_w) = archive.read_f32(&format!("{prefix}pooler.dense.weight"), Some(&[h, h]))?;
        let (_, pooler_b) = archive.read_f32(&format!("{prefix}pooler.dense.bias"), Some(&[h]))?;
        let (_, cls_w) = archive.read_f32(&format!("{prefix}classifier.weight"), Some(&[cfg.num_labels, h]))?;
        let (_, cls_b) = archive.read_f32(&format!("{prefix}classifier.bias"), Some(&[cfg.num_labels]))?;

        Ok(Self {
            cfg,
            emb_ln,
            rel_emb,
            layers,
            pooler_w,
            pooler_b,
            cls_w,
            cls_b,
            max_len,
            tpl,
            _marker: std::marker::PhantomData,
        })
    }

    pub fn cfg(&self) -> &DebertaConfig {
        &self.cfg
    }

    /// Encode a single sequence (e.g. premise-only pooling for `UrgencyNSHead`).
    pub fn encode_single_text(&self, ctx: &mut InferCtx<D>, bundle: &NanoBundle, text: &str) -> Result<DebertaOutput> {
        let tok = bundle.ns_tok.as_ref().context("bundle has no ns_enc tokenizer")?;
        let archive = bundle.ns_enc.as_ref().context("bundle has no ns_enc archive")?;
        let ids = tokenize_deberta(tok, text, None, self.max_len)?;
        self.forward_ids(ctx, archive, "ns_enc.", &ids)
    }

    /// Encode a `(premise, ask)` pair using the configured hypothesis template `self.tpl`.
    pub fn encode_pair_text(
        &self,
        ctx: &mut InferCtx<D>,
        bundle: &NanoBundle,
        premise: &str,
        ask: &str,
    ) -> Result<DebertaOutput> {
        let tok = bundle.ns_tok.as_ref().context("bundle has no ns_enc tokenizer")?;
        let archive = bundle.ns_enc.as_ref().context("bundle has no ns_enc archive")?;
        let hyp = self.tpl.replace("{ask}", ask);
        let ids = tokenize_deberta(tok, premise, Some(&hyp), self.max_len)?;
        self.forward_ids(ctx, archive, "ns_enc.", &ids)
    }

    /// Forward pass over an unpadded token sequence `[T]` (every token active, attention_mask = 1).
    pub fn forward_ids(
        &self,
        ctx: &mut InferCtx<D>,
        archive: &MmapArchive,
        prefix: &str,
        ids: &[u32],
    ) -> Result<DebertaOutput> {
        let t = ids.len();
        if t == 0 {
            bail!("DeBERTa forward_ids: empty token sequence");
        }
        let (h, n, d) = (
            self.cfg.hidden_size,
            self.cfg.num_attention_heads,
            self.cfg.hidden_size / self.cfg.num_attention_heads,
        );
        let emb_name = format!("{prefix}deberta.embeddings.word_embeddings.weight");
        let (cols, emb_rows) = archive.gather_rows_f32(&emb_name, ids)?;
        if cols != h {
            bail!("{emb_name} hidden dim {cols} != {}", h);
        }

        let use_c2p = self.cfg.relative_attention && self.cfg.pos_att_type.has("c2p");
        let use_p2c = self.cfg.relative_attention && self.cfg.pos_att_type.has("p2c");
        let scale_factor = 1 + usize::from(use_c2p) + usize::from(use_p2c);
        let scale = 1.0 / ((d * scale_factor) as f64).sqrt();
        let att_span = self.cfg.pos_ebd_size();
        let rel_rows = 2 * att_span;
        let rel_pos = if use_c2p || use_p2c {
            Some(build_relative_position(
                t,
                self.cfg.effective_pos_buckets(),
                self.cfg.effective_max_rel(),
            ))
        } else {
            None
        };

        let mut scope = ctx.scope();
        let x0 = scope.input(&[t, h], &emb_rows)?;
        let mut hidden = scope.layer_norm(&x0, &self.emb_ln.w, &self.emb_ln.b, self.cfg.layer_norm_eps)?;

        for layer in &self.layers {
            let q = scope.linear(&hidden, &layer.q.w, Some(&layer.q.b))?;
            let k = scope.linear(&hidden, &layer.k.w, Some(&layer.k.b))?;
            let v = scope.linear(&hidden, &layer.v.w, Some(&layer.v.b))?;

            let qh = reshape_heads(&mut scope, &q, t, n, d)?;
            let kh = reshape_heads(&mut scope, &k, t, n, d)?;
            let vh = reshape_heads(&mut scope, &v, t, n, d)?;

            // Content-to-content scores: [n, t, t]
            let q_scaled = scope.op(Op::Scale(scale), &[&qh])?;
            let c2c = scope.op(Op::Bmm { ta: false, tb: true }, &[&q_scaled, &kh])?;

            let scores_t = if let (Some(ref rpos), Some(ref rel_emb)) = (&rel_pos, &self.rel_emb) {
                let mut scores_host = scope.download_f32(&c2c)?;
                let scale_f32 = scale as f32;

                if use_c2p {
                    let pk = scope.linear(rel_emb, &layer.k.w, Some(&layer.k.b))?;
                    let pkh = reshape_heads(&mut scope, &pk, rel_rows, n, d)?;
                    let c2p_raw = scope.op(Op::Bmm { ta: false, tb: true }, &[&qh, &pkh])?;
                    let c2p_host = scope.download_f32(&c2p_raw)?;
                    let span_i = att_span as i64;
                    let max_idx = (rel_rows - 1) as i64;
                    for head in 0..n {
                        let base_s = head * t * t;
                        let base_c = head * t * rel_rows;
                        for qi in 0..t {
                            let row_s = base_s + qi * t;
                            let row_c = base_c + qi * rel_rows;
                            for ki in 0..t {
                                let idx = (rpos[qi * t + ki] + span_i).clamp(0, max_idx) as usize;
                                scores_host[row_s + ki] += c2p_host[row_c + idx] * scale_f32;
                            }
                        }
                    }
                }

                if use_p2c {
                    let pq = scope.linear(rel_emb, &layer.q.w, Some(&layer.q.b))?;
                    let pqh = reshape_heads(&mut scope, &pq, rel_rows, n, d)?;
                    let p2c_raw = scope.op(Op::Bmm { ta: false, tb: true }, &[&kh, &pqh])?;
                    let p2c_host = scope.download_f32(&p2c_raw)?;
                    let span_i = att_span as i64;
                    let max_idx = (rel_rows - 1) as i64;
                    for head in 0..n {
                        let base_s = head * t * t;
                        let base_p = head * t * rel_rows;
                        for qi in 0..t {
                            let row_s = base_s + qi * t;
                            for ki in 0..t {
                                let idx = (-rpos[ki * t + qi] + span_i).clamp(0, max_idx) as usize;
                                scores_host[row_s + ki] += p2c_host[base_p + ki * rel_rows + idx] * scale_f32;
                            }
                        }
                    }
                }

                scope.input(&[n, t, t], &scores_host)?
            } else {
                c2c
            };

            let att = scope.op(Op::SoftmaxSink, &[&scores_t])?;
            let ctx_h = scope.op(Op::Bmm { ta: false, tb: false }, &[&att, &vh])?;
            let ctx_p = scope.op(Op::Permute { perm: Rc::from(vec![1usize, 0, 2]) }, &[&ctx_h])?;
            let ctx_flat = scope.op(Op::Reshape { shape: Rc::from(vec![t, h]) }, &[&ctx_p])?;

            let att_proj = scope.linear(&ctx_flat, &layer.att_out.w, Some(&layer.att_out.b))?;
            let att_res = scope.op(Op::Add, &[&att_proj, &hidden])?;
            let att_out = scope.layer_norm(&att_res, &layer.att_ln.w, &layer.att_ln.b, self.cfg.layer_norm_eps)?;

            let ffn_h = scope.linear(&att_out, &layer.ffn_in.w, Some(&layer.ffn_in.b))?;
            let ffn_g = scope.op(Op::Gelu, &[&ffn_h])?;
            let ffn_o = scope.linear(&ffn_g, &layer.ffn_out.w, Some(&layer.ffn_out.b))?;
            let ffn_res = scope.op(Op::Add, &[&ffn_o, &att_out])?;
            hidden = scope.layer_norm(&ffn_res, &layer.out_ln.w, &layer.out_ln.b, self.cfg.layer_norm_eps)?;
        }

        let last_hidden = scope.download_f32(&hidden)?;
        let mean_pool = super::trunk::mean_pool(&last_hidden, t, h)?;
        let cls_hidden = last_hidden[..h].to_vec();

        // DeBERTa-v2 ContextPooler: dense(hidden[0]) -> GELU -> classifier
        let mut pooled = linear_f32(&cls_hidden, &self.pooler_w, Some(&self.pooler_b), h, h);
        for v in &mut pooled {
            *v = gelu_exact(*v);
        }
        let logits = linear_f32(&pooled, &self.cls_w, Some(&self.cls_b), self.cfg.num_labels, h);
        let logit = logits.first().copied().unwrap_or(0.0);

        Ok(DebertaOutput { logit, mean_pool, cls_hidden })
    }
}

fn reshape_heads<D: Device>(scope: &mut InferScope<'_, D>, x: &Tensor, t: usize, n: usize, d: usize) -> Result<Tensor> {
    let r = scope.op(Op::Reshape { shape: Rc::from(vec![t, n, d]) }, &[x])?;
    scope.op(Op::Permute { perm: Rc::from(vec![1usize, 0, 2]) }, &[&r])
}

/// Exact DeBERTa-v2 log-bucketed relative position matrix `[t, t]` (`R[q, k] = bucket(q - k)`).
pub fn build_relative_position(t: usize, bucket_size: usize, max_position: usize) -> Vec<i64> {
    let mut out = vec![0i64; t * t];
    let mid = (bucket_size / 2) as i64;
    let use_bucket = bucket_size > 0 && mid > 0 && max_position.saturating_sub(1) > mid as usize;
    let denom = if use_bucket {
        ((max_position - 1) as f64 / mid as f64).ln()
    } else {
        1.0
    };
    for q in 0..t {
        for k in 0..t {
            let rel = q as i64 - k as i64;
            let v = if !use_bucket {
                rel
            } else {
                let abs_r = rel.abs();
                if abs_r <= mid {
                    rel
                } else {
                    let sign = if rel < 0 { -1 } else { 1 };
                    let lp = ((abs_r as f64 / mid as f64).ln() / denom * (mid - 1) as f64).ceil() as i64 + mid;
                    lp * sign
                }
            };
            out[q * t + k] = v;
        }
    }
    out
}

/// Tokenize single text or `(premise, hypothesis)` pair using the pre-configured tokenizer
/// (zero per-call 128K-vocab cloning; enforces `max_len` bound cleanly).
pub fn tokenize_deberta(
    tok: &tokenizers::Tokenizer,
    first: &str,
    second: Option<&str>,
    max_len: usize,
) -> Result<Vec<u32>> {
    if max_len == 0 {
        bail!("tokenize_deberta: max_len must be > 0");
    }
    let enc = match second {
        Some(s2) => tok.encode((first, s2), true),
        None => tok.encode(first, true),
    }
    .map_err(|e| anyhow::anyhow!("deberta tokenizer encode failed: {e}"))?;
    let mut ids = enc.get_ids().to_vec();
    if ids.len() > max_len {
        ids.truncate(max_len);
    }
    if ids.is_empty() {
        bail!("deberta tokenizer produced empty token sequence");
    }
    Ok(ids)
}

/// 5-bin urgency head over DeBERTa pooled features + K entailment read logits + 8 structured facts.
#[derive(Clone, Debug)]
pub struct UrgencyNsHead {
    pub d: usize,
    pub k: usize,
    pub nf: usize,
    pub proj_dim: usize,
    pub hidden: usize,
    pub use_pool: f32,
    pub mu: Vec<f32>,
    pub sd: Vec<f32>,
    pub proj_w: Vec<f32>,
    pub proj_b: Vec<f32>,
    pub mlp0_w: Vec<f32>,
    pub mlp0_b: Vec<f32>,
    pub mlp2_w: Vec<f32>,
    pub mlp2_b: Vec<f32>,
    pub temp: f32,
    pub asks: Vec<String>,
}

impl UrgencyNsHead {
    pub fn load(archive: &MmapArchive, meta: &UnsMeta) -> Result<Self> {
        Self::load_with_default_temp(archive, meta, 0.30)
    }

    pub fn load_with_default_temp(archive: &MmapArchive, meta: &UnsMeta, default_temp: f64) -> Result<Self> {
        let (d, k, nf, proj, hidden) = (meta.d, meta.asks.len(), meta.nf, meta.proj, meta.hidden);
        let in_mlp = proj + k + nf;
        let use_pool = if archive.contains("uns_head.use_pool") {
            archive.read_scalar_f32("uns_head.use_pool")?
        } else if meta.pool {
            1.0
        } else {
            0.0
        };
        let (_, mu) = archive.read_f32("uns_head.mu", Some(&[d]))?;
        let (_, sd) = archive.read_f32("uns_head.sd", Some(&[d]))?;
        let (_, proj_w) = archive.read_f32("uns_head.proj.weight", Some(&[proj, d]))?;
        let (_, proj_b) = archive.read_f32("uns_head.proj.bias", Some(&[proj]))?;
        let (_, mlp0_w) = archive.read_f32("uns_head.mlp.0.weight", Some(&[hidden, in_mlp]))?;
        let (_, mlp0_b) = archive.read_f32("uns_head.mlp.0.bias", Some(&[hidden]))?;
        let (_, mlp2_w) = archive.read_f32("uns_head.mlp.2.weight", Some(&[5, hidden]))?;
        let (_, mlp2_b) = archive.read_f32("uns_head.mlp.2.bias", Some(&[5]))?;
        let temp = meta.temp.unwrap_or(default_temp);
        if !temp.is_finite() || temp <= 0.0 {
            bail!("UrgencyNsHead temp must be finite > 0, got {temp}");
        }
        Ok(Self {
            d,
            k,
            nf,
            proj_dim: proj,
            hidden,
            use_pool,
            mu,
            sd,
            proj_w,
            proj_b,
            mlp0_w,
            mlp0_b,
            mlp2_w,
            mlp2_b,
            temp: (temp as f32).max(1e-3),
            asks: meta.asks.clone(),
        })
    }

    /// Raw 5-bin urgency logits given `pool [d]`, `read_logits [k]`, and `facts [nf]`.
    pub fn forward_logits(&self, pool: &[f32], read_logits: &[f32], facts: &[f32]) -> Result<[f32; 5]> {
        if pool.len() != self.d || read_logits.len() != self.k || facts.len() != self.nf {
            bail!(
                "UrgencyNsHead input mismatch: got pool={} reads={} facts={}, expected {}, {}, {}",
                pool.len(),
                read_logits.len(),
                facts.len(),
                self.d,
                self.k,
                self.nf
            );
        }
        let z_in = zscore_clamp_f32(pool, &self.mu, &self.sd, 1e-4);
        let proj_lin = linear_f32(&z_in, &self.proj_w, Some(&self.proj_b), self.proj_dim, self.d);
        let mut feat = Vec::with_capacity(self.proj_dim + self.k + self.nf);
        for v in proj_lin {
            feat.push(v.tanh() * self.use_pool);
        }
        for &r in read_logits {
            feat.push(r.clamp(-12.0, 12.0) / 4.0);
        }
        feat.extend_from_slice(facts);
        let out = mlp_plain_f32(
            &feat,
            &self.mlp0_w,
            &self.mlp0_b,
            &self.mlp2_w,
            &self.mlp2_b,
            feat.len(),
            self.hidden,
            5,
        );
        Ok([out[0], out[1], out[2], out[3], out[4]])
    }
}

/// Per-read residual head over pooled DeBERTa hidden states (`rh_<id>_head.*`):
/// `logit = z0 + fc2(gelu(fc1((h - mu) / max(sd, 1e-4))))`.
#[derive(Clone, Debug)]
pub struct ReadHead {
    pub d: usize,
    pub hidden: usize,
    pub mu: Vec<f32>,
    pub sd: Vec<f32>,
    pub fc1_w: Vec<f32>,
    pub fc1_b: Vec<f32>,
    pub fc2_w: Vec<f32>,
    pub fc2_b: Vec<f32>,
}

impl ReadHead {
    pub fn load(archive: &MmapArchive, read_id: &str, meta: &ReadHeadMeta) -> Result<Self> {
        let p = format!("rh_{read_id}_head.");
        let (d, hidden) = (meta.d, meta.hidden);
        let (_, mu) = archive.read_f32(&format!("{p}mu"), Some(&[d]))?;
        let (_, sd) = archive.read_f32(&format!("{p}sd"), Some(&[d]))?;
        let (_, fc1_w) = archive.read_f32(&format!("{p}fc1.weight"), Some(&[hidden, d]))?;
        let (_, fc1_b) = archive.read_f32(&format!("{p}fc1.bias"), Some(&[hidden]))?;
        let (_, fc2_w) = archive.read_f32(&format!("{p}fc2.weight"), Some(&[1, hidden]))?;
        let (_, fc2_b) = archive.read_f32(&format!("{p}fc2.bias"), Some(&[1]))?;
        Ok(Self { d, hidden, mu, sd, fc1_w, fc1_b, fc2_w, fc2_b })
    }

    pub fn delta(&self, h: &[f32]) -> Result<f32> {
        if h.len() != self.d {
            bail!("ReadHead input dim {} != {}", h.len(), self.d);
        }
        let z = zscore_clamp_f32(h, &self.mu, &self.sd, 1e-4);
        let out = mlp_plain_f32(&z, &self.fc1_w, &self.fc1_b, &self.fc2_w, &self.fc2_b, self.d, self.hidden, 1);
        Ok(out[0])
    }
}

/// Load all optional `rh_<id>_head.*` read heads configured in `bundle.config.rh`.
pub fn load_read_heads(bundle: &NanoBundle) -> Result<BTreeMap<String, ReadHead>> {
    let mut out = BTreeMap::new();
    let Some(rh) = &bundle.config.rh else {
        return Ok(out);
    };
    if rh.reads.is_empty() {
        return Ok(out);
    }
    let archive = bundle.ns_enc.as_ref().context("bundle config carries rh reads but ns_enc archive is missing")?;
    for (rid, meta) in &rh.reads {
        out.insert(rid.clone(), ReadHead::load(archive, rid, meta)?);
    }
    Ok(out)
}
