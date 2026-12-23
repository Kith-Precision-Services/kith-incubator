// SPDX-License-Identifier: Apache-2.0
//! Pure-Rust Dual-Final + Shared-Prefix KV/`sconv`/`attn_res` Engine, Stage-2 Disjoint Trainer
//! (`small-inkling-dual-sit`), Evaluator (`small-inkling-eval`), and live `InklingDualGenerator`
//! over the native `crate::inkling2` looped Zero-RoPE MoE architecture.
//!
//! Architecture invariants:
//! - Shared trunk layers `0 .. (num_hidden_layers - k_layers)` (`k_layers in {1, 2}`, strictly
//!   with `start_layer >= loop_layer_index_end`), keeping the native middle loop (`s..e x K`),
//!   static/dynamic causal `sconv`, `attn_res` block states, Zero-RoPE `d_rel` relative bias,
//!   and global `log_scaling` (`1 + alpha * ln(max(n, n_floor) / n_floor)`) 100% intact.
//! - Physically disjoint tail exit branches (`FinalBranch::Reasoning` vs `FinalBranch::Deterministic`)
//!   cloned bit-identically from trunk tail layers `L-k..L` + `final_query` + `output_norm` at step 0,
//!   sharing frozen BF16 routed experts (`Arc`) and shared `lm_head` + softcap.
//! - Zero auxiliary `<think>` suppression penalty: Final 2 learns no-think purely from plain
//!   no-trace Track D cross-entropy supervision.
//! - `InklingSharedPrefixCache` caches trunk prefix KV + causal `sconv` ring buffers + `attn_res`
//!   block summaries keyed by `(prompt_ids, loop_passes)`, so switching `explicit_mode` or
//!   escalating via `partner_critic` reuses the shared prefix with ZERO re-prefill.

use std::collections::{HashMap, HashSet};
use std::fs::{self, File, OpenOptions};
use std::io::{BufRead, BufReader, BufWriter, Read, Write};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::path::{Path, PathBuf};
use std::rc::Rc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{mpsc, Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::Instant;

use anyhow::{anyhow, bail, Context, Result};
use safetensors::tensor::{Dtype as StDtype, SafeTensors, TensorView};
use serde::{Deserialize, Serialize};
use tokenizers::Tokenizer;

use crate::core::{DType, Device, Life, MaskKind, Op, Tape, Tensor};
use crate::cpu::CpuDevice;
use crate::inkling2::body::{Attn, Body, Gate, InNorm, Layer, Sconv, W};
use crate::inkling2::config::Config as InklingConfig;
use crate::inkling2::held::Tensor as HeldTensor;
use crate::inkling2::sconv as p5b_sconv;
use crate::inkling2::load::{read_registry_slid, stream_experts};
use crate::inkling2::{load_body, prove};
use crate::round::adamw::{clip_grad_norm, lr_at, AdamW};

use super::config::FinalBranch;
use super::dual_sit::{DualTrackRow, TokenizedRow};
use super::graph::ChartPack;
use super::nano_bridge::{GeneratedTurn, SmallGenerator};
use super::serve::{ChatTurnPlan, SmallChatRequest, SmallDecideRequest};

static INKLING_DUAL_SEQ: AtomicU64 = AtomicU64::new(0);

fn uniq_name(prefix: &str) -> String {
    let n = INKLING_DUAL_SEQ.fetch_add(1, Ordering::Relaxed);
    format!("{prefix}_{n}")
}

fn ids_rc(v: impl IntoIterator<Item = usize>) -> Rc<[u32]> {
    v.into_iter().map(|i| i as u32).collect::<Vec<_>>().into()
}

fn shape_rc(s: &[usize]) -> Rc<[usize]> {
    Rc::from(s.to_vec())
}

// ---------------------------------------------------------------------------
// Inkling Chat Prompt Format & 1:1 Train / Serve Tokenizer
// ---------------------------------------------------------------------------

/// Special token IDs for the Inkling-2 chat & thinking/text channels (exact `inkling2-mini-chat_template.jinja`).
#[derive(Clone, Debug)]
pub struct InklingSpecialTokens {
    pub msg_system: u32,
    pub msg_user: u32,
    pub msg_model: u32,
    pub end_message: u32,
    pub content_thinking: u32,
    pub content_text: u32,
    pub model_end_sampling: u32,
}

impl InklingSpecialTokens {
    pub fn from_tokenizer(tok: &Tokenizer) -> Option<Self> {
        Some(Self {
            msg_system: tok.token_to_id("<|message_system|>")?,
            msg_user: tok.token_to_id("<|message_user|>")?,
            msg_model: tok.token_to_id("<|message_model|>")?,
            end_message: tok.token_to_id("<|end_message|>")?,
            content_thinking: tok.token_to_id("<|content_thinking|>")?,
            content_text: tok.token_to_id("<|content_text|>")?,
            model_end_sampling: tok.token_to_id("<|content_model_end_sampling|>")?,
        })
    }

    pub fn is_stop(&self, id: u32, eos: Option<u64>) -> bool {
        id == self.model_end_sampling || eos.is_some_and(|e| e == id as u64)
    }
}

/// Default Inkling-2 system effort prelude matching `inkling2-mini-chat_template.jinja`.
pub const INKLING_DEFAULT_EFFORT_PRELUDE: &str = "Thinking effort level: 0.7";

fn encode_plain(tok: &Tokenizer, s: &str) -> Result<Vec<u32>> {
    let enc = tok
        .encode(s, false)
        .map_err(|e| anyhow!("tokenizer encode failed: {e}"))?;
    Ok(enc.get_ids().to_vec())
}

/// Shared prompt prefix ending right at `<|message_model|>` (exact `inkling2-mini-chat_template.jinja`):
/// `<|message_system|><|content_text|>Thinking effort level: 0.7<|end_message|><|message_user|><|content_text|>{prompt}<|end_message|><|message_model|>`
/// so Track R (`FinalBranch::Reasoning`), Track D (`FinalBranch::Deterministic`), and
/// `InklingDualGenerator` produce BIT-IDENTICAL prompt prefix token IDs for 100% shared prefix KV.
pub fn encode_inkling_shared_prompt(tok: &Tokenizer, prompt: &str) -> Result<Vec<u32>> {
    if let Some(st) = InklingSpecialTokens::from_tokenizer(tok) {
        let mut ids = Vec::with_capacity(prompt.len() / 3 + 24);
        ids.push(st.msg_system);
        ids.push(st.content_text);
        ids.extend(encode_plain(tok, INKLING_DEFAULT_EFFORT_PRELUDE)?);
        ids.push(st.end_message);
        ids.push(st.msg_user);
        ids.push(st.content_text);
        ids.extend(encode_plain(tok, prompt)?);
        ids.push(st.end_message);
        ids.push(st.msg_model);
        Ok(ids)
    } else {
        encode_plain(tok, &format!("User: {prompt}\nAssistant: "))
    }
}

/// Encode a `SmallChatRequest` into the exact shared prompt prefix token IDs for `InklingDualGenerator`.
pub fn encode_inkling_prompt_for_generator(
    tok: Option<&Tokenizer>,
    vocab: usize,
    req: &SmallChatRequest,
) -> Result<Vec<u32>> {
    if let Some(t) = tok {
        let ids = if req.messages.len() == 1 && req.messages[0].role.eq_ignore_ascii_case("user") {
            encode_inkling_shared_prompt(t, &req.messages[0].content)?
        } else if let Some(st) = InklingSpecialTokens::from_tokenizer(t) {
            let mut ids = Vec::new();
            let has_leading_system = req
                .messages
                .first()
                .is_some_and(|m| m.role.eq_ignore_ascii_case("system"));
            if !has_leading_system {
                ids.push(st.msg_system);
                ids.push(st.content_text);
                ids.extend(encode_plain(t, INKLING_DEFAULT_EFFORT_PRELUDE)?);
                ids.push(st.end_message);
            }
            for m in &req.messages {
                if m.role.eq_ignore_ascii_case("system") {
                    ids.push(st.msg_system);
                } else if m.role.eq_ignore_ascii_case("assistant") {
                    ids.push(st.msg_model);
                } else {
                    ids.push(st.msg_user);
                }
                ids.push(st.content_text);
                ids.extend(encode_plain(t, &m.content)?);
                ids.push(st.end_message);
            }
            ids.push(st.msg_model);
            ids
        } else {
            encode_inkling_shared_prompt(t, &req.joined_text())?
        };
        if ids.is_empty() {
            bail!("encoded empty Inkling prompt");
        }
        if ids.iter().any(|&id| (id as usize) >= vocab) {
            bail!("encoded Inkling prompt token id >= vocab ({vocab})");
        }
        return Ok(ids);
    }

    // Deterministic byte-folded fallback for synthetic tokenizer-free unit tests
    let text = req.joined_text();
    let v = vocab.max(4) as u32;
    let mut ids: Vec<u32> = text
        .bytes()
        .take(64)
        .map(|b| 1 + (b as u32) % (v - 1))
        .collect();
    if ids.len() < 2 {
        ids.push(1);
        ids.push(2 % v);
    }
    Ok(ids)
}

/// Encode a `DualTrackRow` into a `TokenizedRow` with exact 1:1 `inkling2-mini-chat_template.jinja` framing:
/// - Shared prompt prefix: `<|message_system|><|content_text|>Thinking effort level: 0.7<|end_message|><|message_user|><|content_text|>{prompt}<|end_message|><|message_model|>`
/// - Track R (`FinalBranch::Reasoning`): `<|content_thinking|>{reasoning}<|end_message|><|message_model|><|content_text|>{response}<|end_message|><|content_model_end_sampling|>`
///   (fails closed if `reasoning` is missing or empty!)
/// - Track D (`FinalBranch::Deterministic`): `<|content_text|>{response}<|end_message|><|content_model_end_sampling|>`
///   (zero thinking tokens!)
pub fn encode_inkling_dual_row(
    row: &DualTrackRow,
    branch: FinalBranch,
    tok: Option<&Tokenizer>,
    max_seq: usize,
    vocab: usize,
) -> Result<TokenizedRow> {
    if !row.ids.is_empty() && row.lo > 0 && row.lo < row.ids.len() {
        let mut full = row.ids.clone();
        if max_seq > 0 && full.len() > max_seq {
            if row.lo + 1 >= max_seq {
                bail!("row {}: lo={} leaves no room under max_seq ({})", row.id, row.lo, max_seq);
            }
            full.truncate(max_seq);
        }
        let out = TokenizedRow {
            ids: full,
            lo: row.lo,
            weight: row.weight as f64,
        };
        out.validate(vocab, &row.id)?;
        return Ok(out);
    }
    if !row.prompt_ids.is_empty() && !row.turn_ids.is_empty() {
        let mut full = row.prompt_ids.clone();
        let lo = full.len();
        let mut turn = row.turn_ids.clone();
        if max_seq > 0 && lo + turn.len() > max_seq {
            if lo + 1 >= max_seq {
                bail!("row {}: prompt_ids={} leaves no room under max_seq ({})", row.id, lo, max_seq);
            }
            turn.truncate(max_seq - lo);
        }
        full.extend_from_slice(&turn);
        let out = TokenizedRow {
            ids: full,
            lo,
            weight: row.weight as f64,
        };
        out.validate(vocab, &row.id)?;
        return Ok(out);
    }

    let t = tok.ok_or_else(|| anyhow!("row {}: tokenizer required for text rows", row.id))?;
    let ans = row
        .response_text()
        .filter(|s| !s.is_empty())
        .ok_or_else(|| anyhow!("row {}: missing non-empty response/reference_solution", row.id))?;
    let mut full = encode_inkling_shared_prompt(t, &row.prompt)?;
    let lo = full.len();
    if lo == 0 {
        bail!("row {}: encoded empty Inkling prompt", row.id);
    }
    let mut turn = Vec::new();
    if let Some(st) = InklingSpecialTokens::from_tokenizer(t) {
        match branch {
            FinalBranch::Reasoning => {
                let reas = row
                    .reasoning
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .ok_or_else(|| {
                        anyhow!(
                            "Track R row {} missing non-empty 'reasoning' trace (refusing silent strip)",
                            row.id
                        )
                    })?;
                turn.push(st.content_thinking);
                turn.extend(encode_plain(t, reas)?);
                turn.push(st.end_message);
                turn.push(st.msg_model);
                turn.push(st.content_text);
                turn.extend(encode_plain(t, &ans)?);
                turn.push(st.end_message);
                turn.push(st.model_end_sampling);
            }
            FinalBranch::Deterministic => {
                turn.push(st.content_text);
                turn.extend(encode_plain(t, &ans)?);
                turn.push(st.end_message);
                turn.push(st.model_end_sampling);
            }
        }
    } else {
        match branch {
            FinalBranch::Reasoning => {
                let reas = row
                    .reasoning
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .ok_or_else(|| {
                        anyhow!(
                            "Track R row {} missing non-empty 'reasoning' trace (refusing silent strip)",
                            row.id
                        )
                    })?;
                turn.extend(encode_plain(t, &format!("<think>\n{reas}\n</think>\n{ans}"))?);
            }
            FinalBranch::Deterministic => {
                turn.extend(encode_plain(t, &ans)?);
            }
        }
    }
    if turn.is_empty() {
        bail!("row {}: encoded empty target turn", row.id);
    }
    if max_seq > 0 && lo + turn.len() > max_seq {
        if lo + 1 >= max_seq {
            bail!("row {}: prompt length ({lo}) leaves no room under max_seq ({max_seq})", row.id);
        }
        turn.truncate(max_seq - lo);
    }
    full.extend_from_slice(&turn);
    let out = TokenizedRow {
        ids: full,
        lo,
        weight: row.weight as f64,
    };
    out.validate(vocab, &row.id)?;
    Ok(out)
}

/// Load a Dual-Final JSONL track (`track_r` or `track_d`) using Inkling 1:1 framing.
/// Rows whose prompt length leaves no room under `max_seq` are skipped with a logged count;
/// fails closed if zero valid rows remain or if any row is malformed.
pub fn load_inkling_dual_rows(
    path: &Path,
    branch: FinalBranch,
    tok: Option<&Tokenizer>,
    max_seq: usize,
    vocab: usize,
) -> Result<Vec<TokenizedRow>> {
    let f = File::open(path).with_context(|| format!("open {}", path.display()))?;
    let mut out = Vec::new();
    let mut skipped_over_max_seq = 0usize;
    for (idx, line) in BufReader::new(f).lines().enumerate() {
        let l = line.with_context(|| format!("read {}:{}", path.display(), idx + 1))?;
        if l.trim().is_empty() {
            continue;
        }
        let mut r: DualTrackRow = serde_json::from_str(&l)
            .with_context(|| format!("parse {}:{}", path.display(), idx + 1))?;
        if r.id.is_empty() {
            r.id = format!("row_{idx:05}");
        }
        match encode_inkling_dual_row(&r, branch, tok, max_seq, vocab) {
            Ok(row) => out.push(row),
            Err(e) if e.to_string().contains("leaves no room under max_seq") => {
                skipped_over_max_seq += 1;
            }
            Err(e) => return Err(e),
        }
    }
    if skipped_over_max_seq > 0 {
        eprintln!(
            "load_inkling_dual_rows: skipped {skipped_over_max_seq} row(s) exceeding max_seq={max_seq} from {}",
            path.display()
        );
    }
    if out.is_empty() {
        bail!(
            "loaded 0 valid rows from {} (skipped_over_max_seq={skipped_over_max_seq})",
            path.display()
        );
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// Disjoint Tail Exit Branches on Tape<D> (InklingDualFinalBody)
// ---------------------------------------------------------------------------

#[derive(Clone)]
pub enum DualInNorm {
    One(Tensor),
    Three(Tensor, Tensor, Tensor),
}

#[derive(Clone)]
pub enum DualSconv {
    /// Sliding layers: `[C, K]` oldest-first ready for `Op::ConvShort`.
    Static(Tensor),
    /// Full layers: `static_w` laid `[C, K]` oldest-first for `Op::ConvShort`, `proj` `[kv_heads * K, H]`.
    Dynamic { static_w: Tensor, proj: Tensor },
}

/// One physically isolated tail exit layer (`il in start_layer .. L`) owned by a single `FinalBranch`.
/// All dense attention, `sconv`, `attn_res` queries, norms, and router tensors are trainable F32
/// leaves on `Tape<D>`; routed experts (`gate_up`, `down`) stay shared frozen BF16 `Arc`s.
#[derive(Clone)]
pub struct InklingDualTailLayer {
    pub idx: usize,
    pub sliding: bool,
    pub boundary: bool,
    pub attention_query: Tensor,
    pub mlp_query: Tensor,
    pub in_norm: DualInNorm,
    pub post_attn_norm: Tensor,
    pub wq: Tensor,
    pub q_scale: Tensor,
    pub wk: Tensor,
    pub wv: Tensor,
    pub k_sconv: DualSconv,
    pub v_sconv: DualSconv,
    pub wr: Tensor,
    pub rel_scale: Tensor,
    pub rel_proj: Tensor,
    pub wo: Tensor,
    pub gate: Tensor,
    pub sink: Tensor,
    pub post_attn_conv: Tensor,
    pub post_mlp_conv: Tensor,
    pub router: Tensor,
    pub router_bias: Tensor,
    pub gate_up: W,
    pub down: W,
}

impl InklingDualTailLayer {
    /// Deterministic ordered list of `(canonical_name, &Tensor)` for all trainable leaves of this tail layer.
    pub fn named_params(&self, branch: FinalBranch) -> Vec<(String, &Tensor)> {
        let pref = branch.block_prefix(self.idx);
        let n = |s: &str| format!("{pref}.{s}");
        let mut out = Vec::with_capacity(24);
        out.push((n("attention_input.query"), &self.attention_query));
        out.push((n("mlp_input.query"), &self.mlp_query));
        match &self.in_norm {
            DualInNorm::One(w) => out.push((n("input_layernorm.weight"), w)),
            DualInNorm::Three(wq, wk, wv) => {
                out.push((n("q_input_layernorm.weight"), wq));
                out.push((n("k_input_layernorm.weight"), wk));
                out.push((n("v_input_layernorm.weight"), wv));
            }
        }
        out.push((n("post_attention_layernorm.weight"), &self.post_attn_norm));
        out.push((n("attn_q.weight"), &self.wq));
        out.push((n("attn_q.scale"), &self.q_scale));
        out.push((n("attn_k.weight"), &self.wk));
        out.push((n("attn_v.weight"), &self.wv));
        match &self.k_sconv {
            DualSconv::Static(w) => out.push((n("attn_k.sconv.weight"), w)),
            DualSconv::Dynamic { static_w, proj } => {
                out.push((n("attn_k.sconv.static_weight"), static_w));
                out.push((n("attn_k.sconv.proj"), proj));
            }
        }
        match &self.v_sconv {
            DualSconv::Static(w) => out.push((n("attn_v.sconv.weight"), w)),
            DualSconv::Dynamic { static_w, proj } => {
                out.push((n("attn_v.sconv.static_weight"), static_w));
                out.push((n("attn_v.sconv.proj"), proj));
            }
        }
        out.push((n("attn_rel.weight"), &self.wr));
        out.push((n("attn_rel.scale"), &self.rel_scale));
        out.push((n("attn_rel.proj"), &self.rel_proj));
        out.push((n("attn_output.weight"), &self.wo));
        out.push((n("attn_gate.weight"), &self.gate));
        out.push((n("attn_sink.weight"), &self.sink));
        out.push((n("post_attn_conv.weight"), &self.post_attn_conv));
        out.push((n("post_mlp_conv.weight"), &self.post_mlp_conv));
        out.push((n("ffn_gate_inp.weight"), &self.router));
        out.push((n("ffn_gate_inp.bias"), &self.router_bias));
        out
    }

    /// All leaf `Tensor`s of this layer in deterministic order (used for `Tape::checkpoint` inputs).
    fn leaf_tensors(&self) -> Vec<Tensor> {
        self.named_params(FinalBranch::Reasoning)
            .into_iter()
            .map(|(_, t)| t.clone())
            .collect()
    }

    /// Reconstruct a `DualTailLayer` from checkpoint input tensors matching `leaf_tensors()`.
    fn from_leaf_tensors(&self, ins: &[Tensor]) -> Self {
        let mut k = 0usize;
        let mut next = || {
            let t = ins[k].clone();
            k += 1;
            t
        };
        let attention_query = next();
        let mlp_query = next();
        let in_norm = match &self.in_norm {
            DualInNorm::One(_) => DualInNorm::One(next()),
            DualInNorm::Three(_, _, _) => DualInNorm::Three(next(), next(), next()),
        };
        let post_attn_norm = next();
        let wq = next();
        let q_scale = next();
        let wk = next();
        let wv = next();
        let k_sconv = match &self.k_sconv {
            DualSconv::Static(_) => DualSconv::Static(next()),
            DualSconv::Dynamic { .. } => DualSconv::Dynamic {
                static_w: next(),
                proj: next(),
            },
        };
        let v_sconv = match &self.v_sconv {
            DualSconv::Static(_) => DualSconv::Static(next()),
            DualSconv::Dynamic { .. } => DualSconv::Dynamic {
                static_w: next(),
                proj: next(),
            },
        };
        let wr = next();
        let rel_scale = next();
        let rel_proj = next();
        let wo = next();
        let gate = next();
        let sink = next();
        let post_attn_conv = next();
        let post_mlp_conv = next();
        let router = next();
        let router_bias = next();
        debug_assert_eq!(k, ins.len());
        Self {
            idx: self.idx,
            sliding: self.sliding,
            boundary: self.boundary,
            attention_query,
            mlp_query,
            in_norm,
            post_attn_norm,
            wq,
            q_scale,
            wk,
            wv,
            k_sconv,
            v_sconv,
            wr,
            rel_scale,
            rel_proj,
            wo,
            gate,
            sink,
            post_attn_conv,
            post_mlp_conv,
            router,
            router_bias,
            gate_up: self.gate_up.clone(),
            down: self.down.clone(),
        }
    }
}

/// Physically isolated `k_layers` exit branches (`Reasoning` vs `Deterministic`) + shared `lm_head`.
#[derive(Clone)]
pub struct InklingDualExit {
    pub k_layers: usize,
    pub start_layer: usize,
    pub reasoning_layers: Vec<InklingDualTailLayer>,
    pub deterministic_layers: Vec<InklingDualTailLayer>,
    pub reasoning_final_query: Tensor,
    pub deterministic_final_query: Tensor,
    pub reasoning_out_norm: Tensor,
    pub deterministic_out_norm: Tensor,
    pub lm_head: Tensor,
}

impl InklingDualExit {
    pub fn layers_for(&self, branch: FinalBranch) -> &[InklingDualTailLayer] {
        match branch {
            FinalBranch::Reasoning => &self.reasoning_layers,
            FinalBranch::Deterministic => &self.deterministic_layers,
        }
    }

    pub fn final_query_for(&self, branch: FinalBranch) -> &Tensor {
        match branch {
            FinalBranch::Reasoning => &self.reasoning_final_query,
            FinalBranch::Deterministic => &self.deterministic_final_query,
        }
    }

    pub fn out_norm_for(&self, branch: FinalBranch) -> &Tensor {
        match branch {
            FinalBranch::Reasoning => &self.reasoning_out_norm,
            FinalBranch::Deterministic => &self.deterministic_out_norm,
        }
    }

    /// Canonical `(name, &Tensor)` list for every trainable parameter owned exclusively by `branch`.
    pub fn named_branch_params(&self, branch: FinalBranch) -> Vec<(String, &Tensor)> {
        let mut out = Vec::new();
        for l in self.layers_for(branch) {
            out.extend(l.named_params(branch));
        }
        out.push((
            format!("output_final_query.{}.weight", branch.as_str()),
            self.final_query_for(branch),
        ));
        out.push((branch.output_norm_name(), self.out_norm_for(branch)));
        out
    }

    pub fn branch_params(&self, branch: FinalBranch) -> Vec<&Tensor> {
        self.named_branch_params(branch)
            .into_iter()
            .map(|(_, t)| t)
            .collect()
    }
}

/// Shared frozen Inkling trunk (`0 .. L - k`) paired with physically disjoint Dual-Final exit branches.
#[derive(Clone)]
pub struct InklingDualFinalBody {
    pub trunk: Body,
    pub exit: InklingDualExit,
}

fn held_to_f32(t: &HeldTensor) -> Vec<f32> {
    (0..t.len()).map(|i| t.at(i)).collect()
}

fn dynamic_static_w_oldest_first(sw: &HeldTensor, c: usize, k: usize) -> Vec<f32> {
    // Inkling stores dynamic static_weight as [K, C] with lag 0 first; Op::ConvShort expects [C, K] oldest first.
    let mut out = vec![0.0f32; c * k];
    for lag in 0..k {
        for ch in 0..c {
            out[ch * k + (k - 1 - lag)] = sw.at(lag * c + ch);
        }
    }
    out
}

fn oldest_first_to_dynamic_static_w(w: &[f32], c: usize, k: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; k * c];
    for lag in 0..k {
        for ch in 0..c {
            out[lag * c + ch] = w[ch * k + (k - 1 - lag)];
        }
    }
    out
}

fn clone_tail_layer<D: Device + 'static>(
    tape: &mut Tape<D>,
    src: &Layer,
    cfg: &InklingConfig,
    branch: FinalBranch,
    trainable: bool,
) -> Result<InklingDualTailLayer> {
    let pref = branch.block_prefix(src.idx);
    let n = |s: &str| format!("{pref}.{s}");
    let leaf_h = |tp: &mut Tape<D>, name: &str, shape: &[usize], w: &HeldTensor| -> Result<Tensor> {
        tp.leaf_f32(name, shape, &held_to_f32(w), Life::Persistent, trainable)
            .map_err(|e| anyhow!("leaf {name}: {e}"))
    };
    let h = cfg.hidden_size;
    let k = cfg.conv_kernel_size;
    let (_, nkv, hd) = cfg.attn_shape(src.idx);
    let kvw = nkv * hd;

    let aq_src = src
        .attention_query
        .as_ref()
        .ok_or_else(|| anyhow!("tail layer {} missing attention_query", src.idx))?;
    let aq_shape: Vec<usize> = if src.sliding { vec![1, h] } else { vec![3, h] };
    let attention_query = leaf_h(tape, &n("attention_input.query"), &aq_shape, aq_src)?;
    let mlp_query = leaf_h(tape, &n("mlp_input.query"), &[1, h], &src.mlp_query)?;
    let in_norm = match &src.in_norm {
        InNorm::One(w) => DualInNorm::One(leaf_h(tape, &n("input_layernorm.weight"), &[h], w)?),
        InNorm::Three(wq, wk, wv) => DualInNorm::Three(
            leaf_h(tape, &n("q_input_layernorm.weight"), &[h], wq)?,
            leaf_h(tape, &n("k_input_layernorm.weight"), &[h], wk)?,
            leaf_h(tape, &n("v_input_layernorm.weight"), &[h], wv)?,
        ),
    };
    let post_attn_norm = leaf_h(tape, &n("post_attention_layernorm.weight"), &[h], &src.post_attn_norm)?;
    let wq = leaf_h(tape, &n("attn_q.weight"), &src.attn.wq.shape, &src.attn.wq)?;
    let q_scale = leaf_h(tape, &n("attn_q.scale"), &src.attn.q_scale.shape, &src.attn.q_scale)?;
    let wk = leaf_h(tape, &n("attn_k.weight"), &src.attn.wk.shape, &src.attn.wk)?;
    let wv = leaf_h(tape, &n("attn_v.weight"), &src.attn.wv.shape, &src.attn.wv)?;

    let mut make_sconv = |tag: &str, sc: &Sconv| -> Result<DualSconv> {
        match sc {
            Sconv::Static(w) => Ok(DualSconv::Static(leaf_h(
                tape,
                &n(&format!("{tag}.sconv.weight")),
                &[kvw, k],
                w,
            )?)),
            Sconv::Dynamic { static_w, proj } => {
                let sw_v = dynamic_static_w_oldest_first(static_w, kvw, k);
                let sw = tape
                    .leaf_f32(
                        &n(&format!("{tag}.sconv.static_weight")),
                        &[kvw, k],
                        &sw_v,
                        Life::Persistent,
                        trainable,
                    )
                    .map_err(|e| anyhow!("leaf {tag}.sconv.static_weight: {e}"))?;
                let pr = leaf_h(tape, &n(&format!("{tag}.sconv.proj")), &proj.shape, proj)?;
                Ok(DualSconv::Dynamic { static_w: sw, proj: pr })
            }
        }
    };
    let k_sconv = make_sconv("attn_k", &src.attn.k_sconv)?;
    let v_sconv = make_sconv("attn_v", &src.attn.v_sconv)?;

    let wr = leaf_h(tape, &n("attn_rel.weight"), &src.attn.wr.shape, &src.attn.wr)?;
    let rel_scale = leaf_h(tape, &n("attn_rel.scale"), &src.attn.rel_scale.shape, &src.attn.rel_scale)?;
    let rel_proj = leaf_h(tape, &n("attn_rel.proj"), &src.attn.rel_proj.shape, &src.attn.rel_proj)?;
    let wo = leaf_h(tape, &n("attn_output.weight"), &src.attn.wo.shape, &src.attn.wo)?;
    let gate = leaf_h(tape, &n("attn_gate.weight"), &src.attn.gate.shape, &src.attn.gate)?;
    let sink = leaf_h(tape, &n("attn_sink.weight"), &src.attn.sink.shape, &src.attn.sink)?;
    let post_attn_conv = leaf_h(tape, &n("post_attn_conv.weight"), &[h, k], &src.post_attn_conv)?;
    let post_mlp_conv = leaf_h(tape, &n("post_mlp_conv.weight"), &[h, k], &src.post_mlp_conv)?;
    let router = leaf_h(tape, &n("ffn_gate_inp.weight"), &src.router.shape, &src.router)?;
    let router_bias = leaf_h(tape, &n("ffn_gate_inp.bias"), &src.router_bias.shape, &src.router_bias)?;

    Ok(InklingDualTailLayer {
        idx: src.idx,
        sliding: src.sliding,
        boundary: src.boundary,
        attention_query,
        mlp_query,
        in_norm,
        post_attn_norm,
        wq,
        q_scale,
        wk,
        wv,
        k_sconv,
        v_sconv,
        wr,
        rel_scale,
        rel_proj,
        wo,
        gate,
        sink,
        post_attn_conv,
        post_mlp_conv,
        router,
        router_bias,
        gate_up: src.gate_up.clone(),
        down: src.down.clone(),
    })
}

impl InklingDualFinalBody {
    /// Clone `k_layers in {1, 2}` tail layers + `final_query` + `output_norm` of `trunk` into
    /// physically disjoint `FinalBranch::Reasoning` and `FinalBranch::Deterministic` leaves on `tape`.
    pub fn from_body<D: Device + 'static>(
        tape: &mut Tape<D>,
        trunk: Body,
        k_layers: usize,
        trainable: bool,
    ) -> Result<Self> {
        let n_layers = trunk.cfg.num_hidden_layers;
        if !(1..=2).contains(&k_layers) || k_layers >= n_layers {
            bail!("inkling dual-final k_layers ({k_layers}) must be 1 or 2 and < n_layers ({n_layers})");
        }
        let start_layer = n_layers - k_layers;
        if start_layer < trunk.cfg.loop_layer_index_end {
            bail!(
                "inkling dual-final start_layer ({start_layer}) must be >= loop_layer_index_end ({}) so the native loop stays in the shared trunk",
                trunk.cfg.loop_layer_index_end
            );
        }
        if !trunk.layers[start_layer..]
            .iter()
            .all(|l| !l.gate_up.is_empty() && !l.down.is_empty())
        {
            bail!("inkling dual-final requires held experts on tail layers {start_layer}..{n_layers}");
        }

        let mut reasoning_layers = Vec::with_capacity(k_layers);
        let mut deterministic_layers = Vec::with_capacity(k_layers);
        for il in start_layer..n_layers {
            let src = &trunk.layers[il];
            reasoning_layers.push(clone_tail_layer(
                tape,
                src,
                &trunk.cfg,
                FinalBranch::Reasoning,
                trainable,
            )?);
            deterministic_layers.push(clone_tail_layer(
                tape,
                src,
                &trunk.cfg,
                FinalBranch::Deterministic,
                trainable,
            )?);
        }

        let h = trunk.cfg.hidden_size;
        let fq_vals = held_to_f32(&trunk.final_query);
        let reasoning_final_query = tape
            .leaf_f32(
                "output_final_query.reasoning.weight",
                &[1, h],
                &fq_vals,
                Life::Persistent,
                trainable,
            )
            .map_err(|e| anyhow!("{e}"))?;
        let deterministic_final_query = tape
            .leaf_f32(
                "output_final_query.deterministic.weight",
                &[1, h],
                &fq_vals,
                Life::Persistent,
                trainable,
            )
            .map_err(|e| anyhow!("{e}"))?;

        let on_vals = held_to_f32(&trunk.norm);
        let reasoning_out_norm = tape
            .leaf_f32(
                &FinalBranch::Reasoning.output_norm_name(),
                &[h],
                &on_vals,
                Life::Persistent,
                trainable,
            )
            .map_err(|e| anyhow!("{e}"))?;
        let deterministic_out_norm = tape
            .leaf_f32(
                &FinalBranch::Deterministic.output_norm_name(),
                &[h],
                &on_vals,
                Life::Persistent,
                trainable,
            )
            .map_err(|e| anyhow!("{e}"))?;

        let lm_vals = held_to_f32(&trunk.lm_head);
        let lm_head = tape
            .leaf_f32(
                &uniq_name("inkling_lm_head"),
                &trunk.lm_head.shape,
                &lm_vals,
                Life::Persistent,
                false,
            )
            .map_err(|e| anyhow!("{e}"))?;

        Ok(Self {
            trunk,
            exit: InklingDualExit {
                k_layers,
                start_layer,
                reasoning_layers,
                deterministic_layers,
                reasoning_final_query,
                deterministic_final_query,
                reasoning_out_norm,
                deterministic_out_norm,
                lm_head,
            },
        })
    }

    /// Run frozen shared prefix `0 .. start_layer` (including the native middle loop), returning
    /// `(h [T, H], blocks: Vec<[T, H]>)` right at the entrance of `start_layer`.
    pub fn forward_shared_prefix(
        &self,
        token_ids: &[u32],
        loop_passes: usize,
    ) -> Result<(Vec<f32>, Vec<Vec<f32>>)> {
        self.trunk
            .walk_prefix_to::<f32>(token_ids, self.exit.start_layer, loop_passes)
            .map_err(|e| anyhow!("shared prefix walk: {e}"))
    }

    /// Run active tail exit `branch` (`start_layer .. L` + `final_query` + `output_norm`) on `tape`,
    /// returning normalized hidden states `[T, H]`.
    pub fn forward_branch<D: Device + 'static>(
        &self,
        tape: &mut Tape<D>,
        prefix_h: &Tensor,
        prefix_blocks: &[Tensor],
        branch: FinalBranch,
        checkpoint: bool,
    ) -> Result<Tensor> {
        let h_dim = self.trunk.cfg.hidden_size;
        if prefix_h.shape.len() != 2 || prefix_h.shape[1] != h_dim {
            bail!(
                "forward_branch: prefix_h must be [T, {h_dim}], got {:?}",
                prefix_h.shape
            );
        }
        let t_len = prefix_h.shape[0];
        for (i, b) in prefix_blocks.iter().enumerate() {
            if b.shape.as_slice() != [t_len, h_dim] {
                bail!(
                    "forward_branch: prefix_blocks[{i}] shape {:?} != [{t_len}, {h_dim}]",
                    b.shape
                );
            }
        }

        let mut h = prefix_h.clone();
        let mut blocks: Vec<Tensor> = prefix_blocks.to_vec();
        for lay in self.exit.layers_for(branch) {
            let next = if checkpoint {
                let lay_c = lay.clone();
                let cfg_c = self.trunk.cfg.clone();
                let n_blocks = blocks.len();
                let mut ins = Vec::with_capacity(1 + n_blocks + 24);
                ins.push(h.clone());
                ins.extend(blocks.iter().cloned());
                ins.extend(lay.leaf_tensors());
                let out = tape
                    .checkpoint(&ins, move |tp, iv| {
                        let h_in = &iv[0];
                        let b_in = &iv[1..1 + n_blocks];
                        let l_re = lay_c.from_leaf_tensors(&iv[1 + n_blocks..]);
                        let y = forward_tail_layer_tape(tp, &l_re, &cfg_c, h_in, b_in)
                            .map_err(|e| crate::core::CoreError::Device(format!("{e}")))?;
                        Ok(vec![y])
                    })
                    .map_err(|e| anyhow!("checkpoint tail layer {}: {e}", lay.idx))?;
                out[0].clone()
            } else {
                forward_tail_layer_tape(tape, lay, &self.trunk.cfg, &h, &blocks)?
            };
            if lay.boundary {
                let prev = std::mem::replace(&mut h, next);
                blocks.push(prev);
            } else {
                h = next;
            }
        }

        let x = tape_attn_res(
            tape,
            &blocks,
            &h,
            self.exit.final_query_for(branch),
            t_len,
            h_dim,
            1,
        )?
        .swap_remove(0);
        tape_rms(tape, &x, Some(self.exit.out_norm_for(branch)), self.trunk.cfg.rms_norm_eps)
    }

    /// Project normalized branch hidden states `[T, H]` through shared `lm_head` + `final_logit_softcapping`.
    pub fn forward_branch_logits<D: Device + 'static>(
        &self,
        tape: &mut Tape<D>,
        prefix_h: &Tensor,
        prefix_blocks: &[Tensor],
        branch: FinalBranch,
        checkpoint: bool,
    ) -> Result<Tensor> {
        let h_norm = self.forward_branch(tape, prefix_h, prefix_blocks, branch, checkpoint)?;
        let raw = tape
            .op(Op::Matmul { ta: false, tb: true }, &[&h_norm, &self.exit.lm_head])
            .map_err(|e| anyhow!("lm_head matmul: {e}"))?;
        tape.op(
            Op::Softcap {
                cap: self.trunk.cfg.final_logit_softcapping,
            },
            &[&raw],
        )
        .map_err(|e| anyhow!("logit softcap: {e}"))
    }

    /// Snapshot both trained exit branches into `InklingDualTailSnapshot` for `InklingDualGenerator`.
    pub fn snapshot_tails<D: Device + 'static>(&self, tape: &Tape<D>) -> Result<InklingDualTailSnapshot> {
        Ok(InklingDualTailSnapshot {
            k_layers: self.exit.k_layers,
            start_layer: self.exit.start_layer,
            reasoning: snapshot_branch_tail(tape, &self.trunk.cfg, &self.exit, FinalBranch::Reasoning)?,
            deterministic: snapshot_branch_tail(tape, &self.trunk.cfg, &self.exit, FinalBranch::Deterministic)?,
        })
    }
}

// ---------------------------------------------------------------------------
// Tape<D> Tail Layer Ops (exact match to crate::inkling2::grad)
// ---------------------------------------------------------------------------

fn tape_rms<D: Device + 'static>(
    tape: &mut Tape<D>,
    x: &Tensor,
    w: Option<&Tensor>,
    eps: f64,
) -> Result<Tensor> {
    let y = tape.op(Op::RmsNorm { eps }, &[x]).map_err(|e| anyhow!("{e}"))?;
    match w {
        Some(wt) => tape.op(Op::Mul, &[&y, wt]).map_err(|e| anyhow!("{e}")),
        None => Ok(y),
    }
}

fn tape_zeros<D: Device + 'static>(tape: &mut Tape<D>, shape: &[usize]) -> Result<Tensor> {
    let n: usize = shape.iter().product();
    tape.leaf_f32(&uniq_name("z"), shape, &vec![0.0f32; n], Life::Step, false)
        .map_err(|e| anyhow!("{e}"))
}

fn tape_stack<D: Device + 'static>(tape: &mut Tape<D>, parts: &[Tensor]) -> Result<Tensor> {
    let (t, d) = (parts[0].shape[0], parts[0].shape[1]);
    let mut acc = tape_zeros(tape, &[parts.len() * t, d])?;
    for (s, p) in parts.iter().enumerate() {
        acc = tape
            .op(Op::ScatterAdd { ids: ids_rc(s * t..(s + 1) * t) }, &[&acc, p])
            .map_err(|e| anyhow!("{e}"))?;
    }
    Ok(acc)
}

fn tape_attn_res<D: Device + 'static>(
    tape: &mut Tape<D>,
    blocks: &[Tensor],
    partial: &Tensor,
    queries: &Tensor,
    t: usize,
    h: usize,
    nq: usize,
) -> Result<Vec<Tensor>> {
    let mut srcs = Vec::with_capacity(blocks.len() + 1);
    for b in blocks.iter().chain(std::iter::once(partial)) {
        srcs.push(tape_rms(tape, b, None, 1e-6)?);
    }
    let ns = srcs.len();
    let st = tape_stack(tape, &srcs)?;
    let st = tape.op(Op::Reshape { shape: shape_rc(&[ns, t, h]) }, &[&st]).map_err(|e| anyhow!("{e}"))?;
    let st = tape.op(Op::Permute { perm: shape_rc(&[1, 0, 2]) }, &[&st]).map_err(|e| anyhow!("{e}"))?;
    let flat = tape.op(Op::Reshape { shape: shape_rc(&[t * ns, h]) }, &[&st]).map_err(|e| anyhow!("{e}"))?;
    let lg = tape.op(Op::Matmul { ta: false, tb: true }, &[&flat, queries]).map_err(|e| anyhow!("{e}"))?;
    let lg = tape.op(Op::Reshape { shape: shape_rc(&[t, ns, nq]) }, &[&lg]).map_err(|e| anyhow!("{e}"))?;
    let lg = tape.op(Op::Permute { perm: shape_rc(&[0, 2, 1]) }, &[&lg]).map_err(|e| anyhow!("{e}"))?;
    let lg = tape.op(Op::Scale((h as f64).powf(-0.5)), &[&lg]).map_err(|e| anyhow!("{e}"))?;
    let lg = tape.op(Op::Reshape { shape: shape_rc(&[t * nq, ns]) }, &[&lg]).map_err(|e| anyhow!("{e}"))?;
    let p = tape.op(Op::SoftmaxSink, &[&lg]).map_err(|e| anyhow!("{e}"))?;
    let p = tape.op(Op::Reshape { shape: shape_rc(&[t, nq, ns]) }, &[&p]).map_err(|e| anyhow!("{e}"))?;
    let o = tape.op(Op::Bmm { ta: false, tb: false }, &[&p, &st]).map_err(|e| anyhow!("{e}"))?;
    let o = tape.op(Op::Permute { perm: shape_rc(&[1, 0, 2]) }, &[&o]).map_err(|e| anyhow!("{e}"))?;
    let o = tape.op(Op::Reshape { shape: shape_rc(&[nq, t * h]) }, &[&o]).map_err(|e| anyhow!("{e}"))?;
    let mut out = Vec::with_capacity(nq);
    for qi in 0..nq {
        let r = tape.op(Op::GetRows { ids: ids_rc([qi]) }, &[&o]).map_err(|e| anyhow!("{e}"))?;
        out.push(tape.op(Op::Reshape { shape: shape_rc(&[t, h]) }, &[&r]).map_err(|e| anyhow!("{e}"))?);
    }
    Ok(out)
}

#[allow(clippy::too_many_arguments)]
fn tape_head_norm<D: Device + 'static>(
    tape: &mut Tape<D>,
    x: &Tensor,
    t: usize,
    heads: usize,
    d: usize,
    scale: Option<&Tensor>,
    thr: f64,
    log: Option<(f64, usize)>,
) -> Result<Tensor> {
    let mut y = tape.op(Op::Reshape { shape: shape_rc(&[t, heads, d]) }, &[x]).map_err(|e| anyhow!("{e}"))?;
    if let Some(s) = scale {
        y = tape.op(Op::Mul, &[&y, s]).map_err(|e| anyhow!("{e}"))?;
    }
    y = tape.op(Op::L2Clip { thr, eps: 1e-6 }, &[&y]).map_err(|e| anyhow!("{e}"))?;
    if let Some((alpha, floor)) = log {
        if alpha > 0.0 && floor > 0 && t > floor {
            let tau: Vec<f64> = (0..t)
                .map(|ti| {
                    let ratio = ((ti + 1) as f64 / floor as f64).max(1.0);
                    1.0 + alpha * ratio.ln()
                })
                .collect();
            let tt = tape.input(&uniq_name("tau"), &[t], DType::F32, &tau).map_err(|e| anyhow!("{e}"))?;
            let yhdt = tape.op(Op::Permute { perm: shape_rc(&[1, 2, 0]) }, &[&y]).map_err(|e| anyhow!("{e}"))?;
            let ys = tape.op(Op::Mul, &[&yhdt, &tt]).map_err(|e| anyhow!("{e}"))?;
            y = tape.op(Op::Permute { perm: shape_rc(&[2, 0, 1]) }, &[&ys]).map_err(|e| anyhow!("{e}"))?;
        }
    }
    tape.op(Op::Reshape { shape: shape_rc(&[t, heads * d]) }, &[&y]).map_err(|e| anyhow!("{e}"))
}

fn tape_static_conv<D: Device + 'static>(
    tape: &mut Tape<D>,
    x: &Tensor,
    w: &Tensor,
    k: usize,
) -> Result<Tensor> {
    let c = tape.op(Op::ConvShort, &[x, w]).map_err(|e| anyhow!("{e}"))?;
    let y = tape.op(Op::Add, &[&c, x]).map_err(|e| anyhow!("{e}"))?;
    tape.op(Op::Scale(1.0 / ((k + 1) as f64).sqrt()), &[&y]).map_err(|e| anyhow!("{e}"))
}

fn tape_shifted<D: Device + 'static>(tape: &mut Tape<D>, x: &Tensor, lag: usize) -> Result<Tensor> {
    let (t, c) = (x.shape[0], x.shape[1]);
    if lag == 0 {
        return Ok(x.clone());
    }
    let z = tape_zeros(tape, &[t, c])?;
    let src = tape.op(Op::GetRows { ids: ids_rc(0..t - lag) }, &[x]).map_err(|e| anyhow!("{e}"))?;
    tape.op(Op::ScatterAdd { ids: ids_rc(lag..t) }, &[&z, &src]).map_err(|e| anyhow!("{e}"))
}

fn tape_sconv<D: Device + 'static>(
    tape: &mut Tape<D>,
    x: &Tensor,
    dyn_in: &Tensor,
    sc: &DualSconv,
    kv_heads: usize,
    k: usize,
) -> Result<Tensor> {
    match sc {
        DualSconv::Static(w) => tape_static_conv(tape, x, w, k),
        DualSconv::Dynamic { static_w, proj } => {
            let (t, c) = (x.shape[0], x.shape[1]);
            let per = c / kv_heads;
            let dw = tape.op(Op::Matmul { ta: false, tb: true }, &[dyn_in, proj]).map_err(|e| anyhow!("{e}"))?;
            let mut y = tape.op(Op::ConvShort, &[x, static_w]).map_err(|e| anyhow!("{e}"))?;
            let dwt = tape.op(Op::Permute { perm: shape_rc(&[1, 0]) }, &[&dw]).map_err(|e| anyhow!("{e}"))?;
            for lag in 0..k.min(t) {
                let sh = tape_shifted(tape, x, lag)?;
                let taps = tape
                    .op(Op::GetRows { ids: ids_rc((0..c).map(|ch| (ch / per) * k + lag)) }, &[&dwt])
                    .map_err(|e| anyhow!("{e}"))?;
                let taps = tape.op(Op::Permute { perm: shape_rc(&[1, 0]) }, &[&taps]).map_err(|e| anyhow!("{e}"))?;
                let term = tape.op(Op::Mul, &[&sh, &taps]).map_err(|e| anyhow!("{e}"))?;
                y = tape.op(Op::Add, &[&y, &term]).map_err(|e| anyhow!("{e}"))?;
            }
            let y = tape.op(Op::Add, &[&y, x]).map_err(|e| anyhow!("{e}"))?;
            tape.op(Op::Scale(1.0 / ((2 * k + 1) as f64).sqrt()), &[&y]).map_err(|e| anyhow!("{e}"))
        }
    }
}

fn tape_heads<D: Device + 'static>(
    tape: &mut Tape<D>,
    x: &Tensor,
    t: usize,
    heads: usize,
    d: usize,
    group: usize,
) -> Result<Tensor> {
    let y = tape.op(Op::Reshape { shape: shape_rc(&[t, heads, d]) }, &[x]).map_err(|e| anyhow!("{e}"))?;
    let y = tape.op(Op::Permute { perm: shape_rc(&[1, 0, 2]) }, &[&y]).map_err(|e| anyhow!("{e}"))?;
    if group == 1 {
        return Ok(y);
    }
    let y = tape.op(Op::Reshape { shape: shape_rc(&[heads, t * d]) }, &[&y]).map_err(|e| anyhow!("{e}"))?;
    let y = tape
        .op(Op::GetRows { ids: ids_rc((0..heads * group).map(|hq| hq / group)) }, &[&y])
        .map_err(|e| anyhow!("{e}"))?;
    tape.op(Op::Reshape { shape: shape_rc(&[heads * group, t, d]) }, &[&y]).map_err(|e| anyhow!("{e}"))
}

fn forward_tail_layer_tape<D: Device + 'static>(
    tape: &mut Tape<D>,
    l: &InklingDualTailLayer,
    cfg: &InklingConfig,
    hs: &Tensor,
    blocks: &[Tensor],
) -> Result<Tensor> {
    let t = hs.shape[0];
    let (h, eps, k) = (cfg.hidden_size, cfg.rms_norm_eps, cfg.conv_kernel_size);
    let (nh, nkv, hd) = cfg.attn_shape(l.idx);
    let (d_rel, ext) = (cfg.d_rel, cfg.rel_extent_of(l.idx));
    let log = (!l.sliding).then_some((cfg.log_scaling_alpha, cfg.log_scaling_n_floor));

    // 1. Attention input (attn_res + input layernorm)
    let (q_in, k_in, v_in) = match &l.in_norm {
        DualInNorm::One(w) => {
            let x = tape_attn_res(tape, blocks, hs, &l.attention_query, t, h, 1)?.swap_remove(0);
            let y = tape_rms(tape, &x, Some(w), eps)?;
            (y.clone(), y.clone(), y)
        }
        DualInNorm::Three(wq, wk, wv) => {
            let mut o = tape_attn_res(tape, blocks, hs, &l.attention_query, t, h, 3)?;
            let vh = o.pop().expect("3");
            let kh = o.pop().expect("3");
            let qh = o.pop().expect("3");
            (
                tape_rms(tape, &qh, Some(wq), eps)?,
                tape_rms(tape, &kh, Some(wk), eps)?,
                tape_rms(tape, &vh, Some(wv), eps)?,
            )
        }
    };

    // 2. Attention Q/K/V + sconv + Zero-RoPE relative bias + sink + output gate
    let q = tape.op(Op::Matmul { ta: false, tb: true }, &[&q_in, &l.wq]).map_err(|e| anyhow!("{e}"))?;
    let q = tape_head_norm(tape, &q, t, nh, hd, Some(&l.q_scale), cfg.qk_l2_clip_threshold, log)?;
    let k_lin = tape.op(Op::Matmul { ta: false, tb: true }, &[&k_in, &l.wk]).map_err(|e| anyhow!("{e}"))?;
    let k_c = tape_sconv(tape, &k_lin, &k_in, &l.k_sconv, nkv, k)?;
    let k_t = tape_head_norm(tape, &k_c, t, nkv, hd, None, cfg.qk_l2_clip_threshold, None)?;
    let v_lin = tape.op(Op::Matmul { ta: false, tb: true }, &[&v_in, &l.wv]).map_err(|e| anyhow!("{e}"))?;
    let v_c = tape_sconv(tape, &v_lin, &v_in, &l.v_sconv, nkv, k)?;
    let v_r = tape.op(Op::Reshape { shape: shape_rc(&[t * nkv, hd]) }, &[&v_c]).map_err(|e| anyhow!("{e}"))?;
    let v_n = tape_rms(tape, &v_r, None, eps)?;
    let v_t = tape.op(Op::Reshape { shape: shape_rc(&[t, nkv * hd]) }, &[&v_n]).map_err(|e| anyhow!("{e}"))?;

    let rel = tape.op(Op::Matmul { ta: false, tb: true }, &[&q_in, &l.wr]).map_err(|e| anyhow!("{e}"))?;
    let rel = tape_head_norm(tape, &rel, t, nh, d_rel, Some(&l.rel_scale), cfg.rel_l2_clip_threshold, log)?;
    let sinks = tape.op(Op::Matmul { ta: false, tb: true }, &[&q_in, &l.sink]).map_err(|e| anyhow!("{e}"))?;

    let group = nh / nkv;
    let qh = tape_heads(tape, &q, t, nh, hd, 1)?;
    let kh = tape_heads(tape, &k_t, t, nkv, hd, group)?;
    let vh = tape_heads(tape, &v_t, t, nkv, hd, group)?;
    let s = tape.op(Op::Bmm { ta: false, tb: true }, &[&qh, &kh]).map_err(|e| anyhow!("{e}"))?;
    let s = tape.op(Op::Scale((hd as f64).powf(-0.5)), &[&s]).map_err(|e| anyhow!("{e}"))?;

    let relh = tape_heads(tape, &rel, t, nh, d_rel, 1)?;
    let relh = tape.op(Op::Reshape { shape: shape_rc(&[nh * t, d_rel]) }, &[&relh]).map_err(|e| anyhow!("{e}"))?;
    let bias = crate::inkling2::recut::causal_rel_bias_on_tape(tape, &relh, &l.rel_proj, nh, t, ext, false)
        .map_err(|e| anyhow!("{e}"))?;
    let s = tape.op(Op::Add, &[&s, &bias]).map_err(|e| anyhow!("{e}"))?;
    let kind = if l.sliding {
        MaskKind::Sliding { window: cfg.sliding_window_size, offset: 0 }
    } else {
        MaskKind::Causal { offset: 0 }
    };
    let s = tape.op(Op::Mask { kind }, &[&s]).map_err(|e| anyhow!("{e}"))?;
    let s = tape.op(Op::Reshape { shape: shape_rc(&[nh * t, t]) }, &[&s]).map_err(|e| anyhow!("{e}"))?;
    let sk = tape.op(Op::Permute { perm: shape_rc(&[1, 0]) }, &[&sinks]).map_err(|e| anyhow!("{e}"))?;
    let sk = tape.op(Op::Reshape { shape: shape_rc(&[nh * t]) }, &[&sk]).map_err(|e| anyhow!("{e}"))?;
    let p = tape.op(Op::SoftmaxSink, &[&s, &sk]).map_err(|e| anyhow!("{e}"))?;
    let p = tape.op(Op::Reshape { shape: shape_rc(&[nh, t, t]) }, &[&p]).map_err(|e| anyhow!("{e}"))?;
    let o = tape.op(Op::Bmm { ta: false, tb: false }, &[&p, &vh]).map_err(|e| anyhow!("{e}"))?;
    let o = tape.op(Op::Permute { perm: shape_rc(&[1, 0, 2]) }, &[&o]).map_err(|e| anyhow!("{e}"))?;
    let o = tape.op(Op::Reshape { shape: shape_rc(&[t, nh * hd]) }, &[&o]).map_err(|e| anyhow!("{e}"))?;

    let gate = tape.op(Op::Matmul { ta: false, tb: true }, &[&q_in, &l.gate]).map_err(|e| anyhow!("{e}"))?;
    let gate = tape.op(Op::Sigmoid, &[&gate]).map_err(|e| anyhow!("{e}"))?;
    let o = tape.op(Op::Mul, &[&o, &gate]).map_err(|e| anyhow!("{e}"))?;
    let attn_out = tape.op(Op::Matmul { ta: false, tb: true }, &[&o, &l.wo]).map_err(|e| anyhow!("{e}"))?;
    let a = tape_static_conv(tape, &attn_out, &l.post_attn_conv, k)?;

    // 3. Residual + attn_res for MLP
    let mut own;
    let (mlp_blocks, residual): (&[Tensor], Tensor) = if l.boundary {
        own = blocks.to_vec();
        own.push(hs.clone());
        (&own, a)
    } else {
        let res = tape.op(Op::Add, &[&a, hs]).map_err(|e| anyhow!("{e}"))?;
        (blocks, res)
    };
    let x = tape_attn_res(tape, mlp_blocks, &residual, &l.mlp_query, t, h, 1)?.swap_remove(0);
    let xn = tape_rms(tape, &x, Some(&l.post_attn_norm), eps)?;

    // 4. Sigmoid MoE router + softcapped SwiGLU over frozen shared experts
    let (ne, topk, inter) = (cfg.n_routed_experts, cfg.num_experts_per_tok, cfg.moe_intermediate_size);
    let r_logits = tape.op(Op::Matmul { ta: false, tb: true }, &[&xn, &l.router]).map_err(|e| anyhow!("{e}"))?;
    let r_scores = tape.op(Op::Sigmoid, &[&r_logits]).map_err(|e| anyhow!("{e}"))?;
    let sv = tape.read(&r_scores).map_err(|e| anyhow!("{e}"))?;
    let rb = tape.read(&l.router_bias).map_err(|e| anyhow!("{e}"))?;
    let mut chosen = Vec::with_capacity(t * topk);
    for ti in 0..t {
        let mut order: Vec<usize> = (0..ne).collect();
        order.sort_by(|&a, &b| {
            let ka = sv[ti * ne + a] + rb[a];
            let kb = sv[ti * ne + b] + rb[b];
            kb.total_cmp(&ka).then_with(|| a.cmp(&b))
        });
        chosen.extend(order[..topk].iter().map(|&ei| (ti, ei)));
    }
    let flat = tape.op(Op::Reshape { shape: shape_rc(&[t * ne, 1]) }, &[&r_scores]).map_err(|e| anyhow!("{e}"))?;
    let picked = tape
        .op(Op::GetRows { ids: ids_rc(chosen.iter().map(|&(ti, ei)| ti * ne + ei)) }, &[&flat])
        .map_err(|e| anyhow!("{e}"))?;
    let picked = tape.op(Op::Reshape { shape: shape_rc(&[t, topk]) }, &[&picked]).map_err(|e| anyhow!("{e}"))?;
    let wts = tape.op(Op::SumNorm { eps: 1e-20 }, &[&picked]).map_err(|e| anyhow!("{e}"))?;
    let wts = tape.op(Op::Scale(cfg.route_scale), &[&wts]).map_err(|e| anyhow!("{e}"))?;
    let wts = tape.op(Op::Reshape { shape: shape_rc(&[t * topk, 1]) }, &[&wts]).map_err(|e| anyhow!("{e}"))?;

    let mut hit: Vec<usize> = chosen.iter().map(|&(_, ei)| ei).collect();
    hit.sort_unstable();
    hit.dedup();
    let slot: HashMap<usize, usize> = hit.iter().enumerate().map(|(s, &ei)| (ei, s)).collect();
    let route: Rc<[u32]> = chosen.iter().map(|&(_, ei)| slot[&ei] as u32).collect::<Vec<_>>().into();

    let slice_exp = |tp: &mut Tape<D>, w: &HeldTensor, rows_n: usize, cols_n: usize| -> Result<Tensor> {
        let per = rows_n * cols_n;
        let data: Vec<f32> = hit
            .iter()
            .flat_map(|&ei| (0..per).map(move |i| w.at(ei * per + i)))
            .collect();
        tp.leaf_f32(&uniq_name("exp"), &[hit.len(), rows_n, cols_n], &data, Life::Step, false)
            .map_err(|e| anyhow!("{e}"))
    };
    let gu_w = slice_exp(tape, &l.gate_up, 2 * inter, h)?;
    let dn_w = slice_exp(tape, &l.down, h, inter)?;
    let rows = t * topk;
    let xs = tape.op(Op::GetRows { ids: ids_rc(chosen.iter().map(|&(ti, _)| ti)) }, &[&xn]).map_err(|e| anyhow!("{e}"))?;
    let gu = tape.op(Op::GroupedMatmul { ids: route.clone(), tw: true }, &[&xs, &gu_w]).map_err(|e| anyhow!("{e}"))?;
    let gu = tape.op(Op::Reshape { shape: shape_rc(&[rows, 2, inter]) }, &[&gu]).map_err(|e| anyhow!("{e}"))?;
    let gu = tape.op(Op::Permute { perm: shape_rc(&[1, 0, 2]) }, &[&gu]).map_err(|e| anyhow!("{e}"))?;
    let gu = tape.op(Op::Reshape { shape: shape_rc(&[2, rows * inter]) }, &[&gu]).map_err(|e| anyhow!("{e}"))?;
    let g = tape.op(Op::GetRows { ids: ids_rc([0]) }, &[&gu]).map_err(|e| anyhow!("{e}"))?;
    let g = tape.op(Op::Reshape { shape: shape_rc(&[rows, inter]) }, &[&g]).map_err(|e| anyhow!("{e}"))?;
    let u = tape.op(Op::GetRows { ids: ids_rc([1]) }, &[&gu]).map_err(|e| anyhow!("{e}"))?;
    let u = tape.op(Op::Reshape { shape: shape_rc(&[rows, inter]) }, &[&u]).map_err(|e| anyhow!("{e}"))?;
    let gc = tape.op(Op::Softcap { cap: cfg.mlp_gate_softcap }, &[&g]).map_err(|e| anyhow!("{e}"))?;
    let gs = tape.op(Op::Sigmoid, &[&g]).map_err(|e| anyhow!("{e}"))?;
    let uc = tape.op(Op::Softcap { cap: cfg.mlp_up_softcap }, &[&u]).map_err(|e| anyhow!("{e}"))?;
    let act = tape.op(Op::Mul, &[&gc, &gs]).map_err(|e| anyhow!("{e}"))?;
    let act = tape.op(Op::Mul, &[&act, &uc]).map_err(|e| anyhow!("{e}"))?;
    let out = tape.op(Op::GroupedMatmul { ids: route, tw: true }, &[&act, &dn_w]).map_err(|e| anyhow!("{e}"))?;
    let ones = tape.input(&uniq_name("ones"), &[1, h], DType::F32, &vec![1.0; h]).map_err(|e| anyhow!("{e}"))?;
    let wx = tape.op(Op::Matmul { ta: false, tb: false }, &[&wts, &ones]).map_err(|e| anyhow!("{e}"))?;
    let out = tape.op(Op::Mul, &[&out, &wx]).map_err(|e| anyhow!("{e}"))?;
    let z = tape_zeros(tape, &[t, h])?;
    let m = tape
        .op(Op::ScatterAdd { ids: ids_rc(chosen.iter().map(|&(ti, _)| ti)) }, &[&z, &out])
        .map_err(|e| anyhow!("{e}"))?;
    let mc = tape_static_conv(tape, &m, &l.post_mlp_conv, k)?;
    tape.op(Op::Add, &[&mc, &residual]).map_err(|e| anyhow!("{e}"))
}

// ---------------------------------------------------------------------------
// Atomic Canonical Safetensors Save / Load & Tail Snapshots
// ---------------------------------------------------------------------------

/// Owned `inkling2::Layer` tail + `final_query` + `norm` snapshot for one `FinalBranch` (used by `InklingDualGenerator`).
#[derive(Clone)]
pub struct InklingBranchTail {
    pub layers: Vec<Layer>,
    pub final_query: W,
    pub norm: W,
}

/// Both trained tail branches (`Reasoning` and `Deterministic`) ready for fast KV-cached generation.
#[derive(Clone)]
pub struct InklingDualTailSnapshot {
    pub k_layers: usize,
    pub start_layer: usize,
    pub reasoning: InklingBranchTail,
    pub deterministic: InklingBranchTail,
}

impl InklingDualTailSnapshot {
    /// Clone step-0 bit-identical exit branches directly from a base `inkling2::Body`.
    pub fn from_body(body: &Body, k_layers: usize) -> Result<Self> {
        let n_layers = body.cfg.num_hidden_layers;
        if !(1..=2).contains(&k_layers) || k_layers >= n_layers {
            bail!("inkling dual-final k_layers ({k_layers}) must be 1 or 2 and < n_layers ({n_layers})");
        }
        let start_layer = n_layers - k_layers;
        if start_layer < body.cfg.loop_layer_index_end {
            bail!(
                "start_layer ({start_layer}) must be >= loop_layer_index_end ({})",
                body.cfg.loop_layer_index_end
            );
        }
        let tail = InklingBranchTail {
            layers: body.layers[start_layer..].to_vec(),
            final_query: body.final_query.clone(),
            norm: body.norm.clone(),
        };
        Ok(Self {
            k_layers,
            start_layer,
            reasoning: tail.clone(),
            deterministic: tail,
        })
    }

    pub fn tail_for(&self, branch: FinalBranch) -> &InklingBranchTail {
        match branch {
            FinalBranch::Reasoning => &self.reasoning,
            FinalBranch::Deterministic => &self.deterministic,
        }
    }
}

fn read_f32<D: Device + 'static>(tape: &Tape<D>, t: &Tensor) -> Result<Vec<f32>> {
    let v = tape.read(t).map_err(|e| anyhow!("read {}: {e}", t.id))?;
    Ok(v.into_iter().map(|x| x as f32).collect())
}

fn snapshot_branch_tail<D: Device + 'static>(
    tape: &Tape<D>,
    cfg: &InklingConfig,
    exit: &InklingDualExit,
    branch: FinalBranch,
) -> Result<InklingBranchTail> {
    let h = cfg.hidden_size;
    let k = cfg.conv_kernel_size;
    let mut layers = Vec::with_capacity(exit.k_layers);
    for l in exit.layers_for(branch) {
        let (_, nkv, hd) = cfg.attn_shape(l.idx);
        let kvw = nkv * hd;
        let aq_shape = if l.sliding { vec![h] } else { vec![3, h] };
        let attention_query = Some(Arc::new(HeldTensor::f32(aq_shape, read_f32(tape, &l.attention_query)?)));
        let mlp_query = Arc::new(HeldTensor::f32(vec![h], read_f32(tape, &l.mlp_query)?));
        let in_norm = match &l.in_norm {
            DualInNorm::One(w) => InNorm::One(Arc::new(HeldTensor::f32(vec![h], read_f32(tape, w)?))),
            DualInNorm::Three(wq, wk, wv) => InNorm::Three(
                Arc::new(HeldTensor::f32(vec![h], read_f32(tape, wq)?)),
                Arc::new(HeldTensor::f32(vec![h], read_f32(tape, wk)?)),
                Arc::new(HeldTensor::f32(vec![h], read_f32(tape, wv)?)),
            ),
        };
        let post_attn_norm = Arc::new(HeldTensor::f32(vec![h], read_f32(tape, &l.post_attn_norm)?));
        let snap_sconv = |sc: &DualSconv| -> Result<Sconv> {
            match sc {
                DualSconv::Static(w) => Ok(Sconv::Static(Arc::new(HeldTensor::f32(
                    vec![kvw, 1, k],
                    read_f32(tape, w)?,
                )))),
                DualSconv::Dynamic { static_w, proj } => {
                    let old_first = read_f32(tape, static_w)?;
                    let k_c = oldest_first_to_dynamic_static_w(&old_first, kvw, k);
                    Ok(Sconv::Dynamic {
                        static_w: Arc::new(HeldTensor::f32(vec![k, kvw], k_c)),
                        proj: Arc::new(HeldTensor::f32(proj.shape.to_vec(), read_f32(tape, proj)?)),
                    })
                }
            }
        };
        let attn = Attn {
            wq: Arc::new(HeldTensor::f32(l.wq.shape.to_vec(), read_f32(tape, &l.wq)?)),
            q_scale: Arc::new(HeldTensor::f32(l.q_scale.shape.to_vec(), read_f32(tape, &l.q_scale)?)),
            wk: Arc::new(HeldTensor::f32(l.wk.shape.to_vec(), read_f32(tape, &l.wk)?)),
            wv: Arc::new(HeldTensor::f32(l.wv.shape.to_vec(), read_f32(tape, &l.wv)?)),
            k_sconv: snap_sconv(&l.k_sconv)?,
            v_sconv: snap_sconv(&l.v_sconv)?,
            wr: Arc::new(HeldTensor::f32(l.wr.shape.to_vec(), read_f32(tape, &l.wr)?)),
            rel_scale: Arc::new(HeldTensor::f32(l.rel_scale.shape.to_vec(), read_f32(tape, &l.rel_scale)?)),
            rel_proj: Arc::new(HeldTensor::f32(l.rel_proj.shape.to_vec(), read_f32(tape, &l.rel_proj)?)),
            wo: Arc::new(HeldTensor::f32(l.wo.shape.to_vec(), read_f32(tape, &l.wo)?)),
            gate: Arc::new(HeldTensor::f32(l.gate.shape.to_vec(), read_f32(tape, &l.gate)?)),
            sink: Arc::new(HeldTensor::f32(l.sink.shape.to_vec(), read_f32(tape, &l.sink)?)),
        };
        layers.push(Layer {
            idx: l.idx,
            sliding: l.sliding,
            looped: false,
            boundary: l.boundary,
            attention_query,
            mlp_query,
            in_norm,
            post_attn_norm,
            attn,
            post_attn_conv: Arc::new(HeldTensor::f32(vec![h, 1, k], read_f32(tape, &l.post_attn_conv)?)),
            post_mlp_conv: Arc::new(HeldTensor::f32(vec![h, 1, k], read_f32(tape, &l.post_mlp_conv)?)),
            router: Arc::new(HeldTensor::f32(l.router.shape.to_vec(), read_f32(tape, &l.router)?)),
            router_bias: Arc::new(HeldTensor::f32(l.router_bias.shape.to_vec(), read_f32(tape, &l.router_bias)?)),
            gate_up: l.gate_up.clone(),
            down: l.down.clone(),
            gates: None,
        });
    }
    let final_query = Arc::new(HeldTensor::f32(
        vec![h],
        read_f32(tape, exit.final_query_for(branch))?,
    ));
    let norm = Arc::new(HeldTensor::f32(
        vec![h],
        read_f32(tape, exit.out_norm_for(branch))?,
    ));
    Ok(InklingBranchTail {
        layers,
        final_query,
        norm,
    })
}

/// Atomically save both `FinalBranch::Reasoning` and `FinalBranch::Deterministic` exit parameters
/// to a single canonical safetensors file (`blk.{il}.{reasoning,deterministic}.*`,
/// `output_final_query.{reasoning,deterministic}.weight`, `output_norm.{reasoning,deterministic}.weight`).
pub fn save_inkling_dual_safetensors<D: Device + 'static>(
    tape: &Tape<D>,
    exit: &InklingDualExit,
    path: &Path,
) -> Result<()> {
    let mut owned: Vec<(String, Vec<usize>, Vec<u8>)> = Vec::new();
    for branch in [FinalBranch::Reasoning, FinalBranch::Deterministic] {
        for (name, t) in exit.named_branch_params(branch) {
            let vals = tape.read(t).map_err(|e| anyhow!("read {name}: {e}"))?;
            let mut bytes = Vec::with_capacity(vals.len() * 4);
            for v in vals {
                bytes.extend_from_slice(&(v as f32).to_le_bytes());
            }
            owned.push((name, t.shape.to_vec(), bytes));
        }
    }
    let mut meta = HashMap::new();
    meta.insert("format".to_string(), "inkling-dual-final-v1".to_string());
    meta.insert("k_layers".to_string(), exit.k_layers.to_string());
    meta.insert("start_layer".to_string(), exit.start_layer.to_string());
    let views: Vec<(String, TensorView<'_>)> = owned
        .iter()
        .map(|(n, sh, b)| Ok((n.clone(), TensorView::new(StDtype::F32, sh.clone(), b)?)))
        .collect::<Result<Vec<_>>>()?;
    let raw = safetensors::serialize(views, Some(meta))?;
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).with_context(|| format!("create {}", parent.display()))?;
    }
    let seq = INKLING_DUAL_SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp = path.with_extension(format!("safetensors.tmp.{}.{seq}", std::process::id()));
    fs::write(&tmp, &raw).with_context(|| format!("write {}", tmp.display()))?;
    fs::rename(&tmp, path).with_context(|| format!("rename {} -> {}", tmp.display(), path.display()))?;
    Ok(())
}

fn read_st_f32(st: &SafeTensors<'_>, name: &str, expected_shape: &[usize]) -> Result<Vec<f32>> {
    let view = st
        .tensor(name)
        .map_err(|e| anyhow!("missing tensor {name:?} in dual_final_inkling.safetensors: {e}"))?;
    if view.shape() != expected_shape {
        bail!(
            "tensor {name:?} shape {:?} != expected {expected_shape:?}",
            view.shape()
        );
    }
    let data = view.data();
    let vals: Vec<f32> = match view.dtype() {
        StDtype::F32 => data
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect(),
        StDtype::BF16 => data
            .chunks_exact(2)
            .map(|c| half::bf16::from_le_bytes([c[0], c[1]]).to_f32())
            .collect(),
        other => bail!("tensor {name:?} unsupported dtype {other:?}; expected F32 or BF16"),
    };
    if vals.iter().any(|v| !v.is_finite()) {
        bail!("tensor {name:?} contains non-finite value");
    }
    Ok(vals)
}

/// Load a saved `dual_final_inkling.safetensors` back into an `InklingDualExit` on `tape` (bit-exact).
pub fn load_inkling_dual_safetensors<D: Device + 'static>(
    tape: &mut Tape<D>,
    exit: &InklingDualExit,
    path: &Path,
) -> Result<()> {
    let bytes = fs::read(path).with_context(|| format!("read {}", path.display()))?;
    let st = SafeTensors::deserialize(&bytes).with_context(|| format!("parse {}", path.display()))?;
    for branch in [FinalBranch::Reasoning, FinalBranch::Deterministic] {
        for (name, t) in exit.named_branch_params(branch) {
            let vals = read_st_f32(&st, &name, t.shape.as_slice())?;
            tape.dev
                .upload_f32(t, &vals)
                .map_err(|e| anyhow!("upload {name}: {e}"))?;
        }
    }
    Ok(())
}

/// Load a saved `dual_final_inkling.safetensors` directly into an `InklingDualTailSnapshot`
/// paired with `body`'s frozen experts (zero GPU/Tape allocation needed for CPU serving).
pub fn load_inkling_dual_snapshot(
    body: &Body,
    k_layers: usize,
    path: &Path,
) -> Result<InklingDualTailSnapshot> {
    let mut tape = Tape::new(CpuDevice::<f32>::new());
    let dual = InklingDualFinalBody::from_body(&mut tape, body.clone(), k_layers, false)?;
    load_inkling_dual_safetensors(&mut tape, &dual.exit, path)?;
    dual.snapshot_tails(&tape)
}

// ---------------------------------------------------------------------------
// Stage-2 Disjoint Dual-Final Trainer (Zero <think> Penalty)
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct InklingDualSitConfig {
    pub k_layers: usize,
    pub loop_passes: usize,
    pub lr_reasoning: f64,
    pub lr_deterministic: f64,
    pub wd: f64,
    pub grad_accum: usize,
    pub max_grad_norm: f64,
    pub warmup_steps: u64,
    pub total_steps: u64,
    pub max_seq: usize,
    pub checkpoint: bool,
}

impl Default for InklingDualSitConfig {
    fn default() -> Self {
        Self {
            k_layers: 1,
            loop_passes: 3,
            lr_reasoning: 5e-5,
            lr_deterministic: 5e-5,
            wd: 0.01,
            grad_accum: 4,
            max_grad_norm: 1.0,
            warmup_steps: 4,
            total_steps: 0,
            max_seq: 1024,
            checkpoint: true,
        }
    }
}

impl InklingDualSitConfig {
    /// Returns `true` when Final 1 (`Reasoning`) is frozen (`lr_reasoning == 0.0`), skipping
    /// Track-R loading, Phase-1 prefix precompute, and Phase-2 Reasoning optimizer work while
    /// keeping Final 1 weights bit-identical to the base checkpoint.
    pub fn reasoning_frozen(&self) -> bool {
        self.lr_reasoning == 0.0
    }

    /// Returns `true` when Final 2 (`Deterministic`) is frozen (`lr_deterministic == 0.0`).
    pub fn deterministic_frozen(&self) -> bool {
        self.lr_deterministic == 0.0
    }

    pub fn validate(&self, cfg: &InklingConfig) -> Result<()> {
        if !(1..=2).contains(&self.k_layers) || self.k_layers >= cfg.num_hidden_layers {
            bail!(
                "inkling_dual_sit.k_layers ({}) must be 1 or 2 and < n_layers ({})",
                self.k_layers,
                cfg.num_hidden_layers
            );
        }
        let start_layer = cfg.num_hidden_layers - self.k_layers;
        if start_layer < cfg.loop_layer_index_end {
            bail!(
                "inkling_dual_sit start_layer ({start_layer}) < loop_layer_index_end ({})",
                cfg.loop_layer_index_end
            );
        }
        if self.loop_passes == 0 {
            bail!("inkling_dual_sit.loop_passes must be >= 1");
        }
        if !self.lr_reasoning.is_finite() || self.lr_reasoning < 0.0 {
            bail!("inkling_dual_sit.lr_reasoning must be finite >= 0, got {}", self.lr_reasoning);
        }
        if !self.lr_deterministic.is_finite() || self.lr_deterministic < 0.0 {
            bail!(
                "inkling_dual_sit.lr_deterministic must be finite >= 0, got {}",
                self.lr_deterministic
            );
        }
        if self.lr_reasoning == 0.0 && self.lr_deterministic == 0.0 {
            bail!("inkling_dual_sit: at least one of lr_reasoning or lr_deterministic must be > 0");
        }
        if !self.wd.is_finite() || self.wd < 0.0 {
            bail!("inkling_dual_sit.wd must be finite >= 0, got {}", self.wd);
        }
        if self.grad_accum == 0 {
            bail!("inkling_dual_sit.grad_accum must be >= 1");
        }
        if !self.max_grad_norm.is_finite() || self.max_grad_norm <= 0.0 {
            bail!("inkling_dual_sit.max_grad_norm must be finite > 0, got {}", self.max_grad_norm);
        }
        Ok(())
    }
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct InklingDualSitSummary {
    pub k_layers: usize,
    pub start_layer: usize,
    pub loop_passes: usize,
    #[serde(default)]
    pub reasoning_frozen: bool,
    pub reasoning_steps: u64,
    pub deterministic_steps: u64,
    pub reasoning_rows: usize,
    pub deterministic_rows: usize,
    pub skipped_non_finite_reasoning: u64,
    pub skipped_non_finite_deterministic: u64,
    pub mean_ce_reasoning: f64,
    pub mean_ce_deterministic: f64,
}

struct BranchOpt {
    branch: FinalBranch,
    opt: AdamW,
    acc: Vec<Vec<f32>>,
    accum_count: usize,
    steps_done: u64,
    skipped_non_finite: u64,
}

impl BranchOpt {
    fn new(exit: &InklingDualExit, branch: FinalBranch, wd: f64) -> Self {
        let sizes: Vec<usize> = exit.branch_params(branch).iter().map(|t| t.numel()).collect();
        let acc = sizes.iter().map(|&n| vec![0.0f32; n]).collect();
        Self {
            branch,
            opt: AdamW::with_weight_decay(&sizes, wd),
            acc,
            accum_count: 0,
            steps_done: 0,
            skipped_non_finite: 0,
        }
    }

    fn zero_acc(&mut self) {
        for g in &mut self.acc {
            g.fill(0.0);
        }
        self.accum_count = 0;
    }

    fn accumulate<D: Device + 'static>(&mut self, tape: &Tape<D>, exit: &InklingDualExit) -> Result<()> {
        let inactive = match self.branch {
            FinalBranch::Reasoning => FinalBranch::Deterministic,
            FinalBranch::Deterministic => FinalBranch::Reasoning,
        };
        for t in exit.branch_params(inactive) {
            if tape.grad(t).is_some() {
                bail!("branch isolation violation: inactive branch {:?} received gradient", inactive);
            }
        }
        let params = exit.branch_params(self.branch);
        for (dst, p) in self.acc.iter_mut().zip(params.iter()) {
            if let Some(gt) = tape.grad(p) {
                let gv = tape.read(&gt).map_err(|e| anyhow!("read grad: {e}"))?;
                for (a, g) in dst.iter_mut().zip(gv.iter()) {
                    *a += *g as f32;
                }
            }
        }
        self.accum_count += 1;
        Ok(())
    }

    fn apply_step<D: Device + 'static>(
        &mut self,
        tape: &mut Tape<D>,
        exit: &InklingDualExit,
        lr_peak: f64,
        warmup: u64,
        total_steps: u64,
        max_grad_norm: f64,
    ) -> Result<bool> {
        if self.accum_count == 0 {
            return Ok(false);
        }
        let inv = 1.0 / (self.accum_count as f32);
        let mut all_finite = true;
        for g in &mut self.acc {
            for v in g.iter_mut() {
                *v *= inv;
                if !v.is_finite() {
                    all_finite = false;
                }
            }
        }
        if !all_finite {
            self.skipped_non_finite += 1;
            self.zero_acc();
            return Ok(false);
        }
        {
            let mut slices: Vec<&mut [f32]> = self.acc.iter_mut().map(|v| v.as_mut_slice()).collect();
            let gnorm = clip_grad_norm(&mut slices, max_grad_norm);
            if !gnorm.is_finite() {
                self.skipped_non_finite += 1;
                self.zero_acc();
                return Ok(false);
            }
        }
        let lr = lr_at(self.steps_done, lr_peak, warmup, total_steps.max(1));
        let params = exit.branch_params(self.branch);
        let mut weights: Vec<Vec<f32>> = Vec::with_capacity(params.len());
        for p in &params {
            let v = tape.read(p).map_err(|e| anyhow!("read param: {e}"))?;
            weights.push(v.into_iter().map(|x| x as f32).collect());
        }
        {
            let mut ps: Vec<&mut [f32]> = weights.iter_mut().map(|v| v.as_mut_slice()).collect();
            let gs: Vec<&[f32]> = self.acc.iter().map(|v| v.as_slice()).collect();
            self.opt.step(&mut ps, &gs, lr);
        }
        for (p, w) in params.iter().zip(weights.iter()) {
            tape.dev.upload_f32(p, w).map_err(|e| anyhow!("upload param: {e}"))?;
        }
        self.steps_done += 1;
        self.zero_acc();
        Ok(true)
    }
}

/// Precomputed frozen shared-trunk prefix state `(h [T, H], blocks: Vec<[T, H]>)` right at the
/// entrance of `start_layer = L - k`, produced once per unique row (e.g. on Vulkan via `RecutTail`).
#[derive(Clone, Debug)]
pub struct PrecomputedPrefix {
    pub h: Vec<f32>,
    pub blocks: Vec<Vec<f32>>,
}

const PREFIX_SPILL_MAGIC: [u8; 8] = *b"INKPFX01";
const PREFIX_SPILL_VERSION: u32 = 1;
const PREFIX_SPILL_HEADER_BYTES: u64 = 24;
/// Minimum free disk headroom reserved above spilled prefix bytes (GiB).
pub const PREFLIGHT_SPILL_DISK_MARGIN_GIB: f64 = 2.0;

/// Either an in-RAM shared `PrecomputedPrefix` or a bit-exact NVMe-spilled binary file.
#[derive(Clone, Debug)]
pub enum PrefixEntry {
    Ram(Arc<PrecomputedPrefix>),
    Spilled(PathBuf),
}

enum ResolvedPrefix<'a> {
    Borrowed(&'a PrecomputedPrefix),
    Owned(PrecomputedPrefix),
}

impl<'a> ResolvedPrefix<'a> {
    fn as_ref(&self) -> &PrecomputedPrefix {
        match self {
            ResolvedPrefix::Borrowed(p) => p,
            ResolvedPrefix::Owned(p) => p,
        }
    }
}

impl PrefixEntry {
    fn resolve(&self) -> Result<ResolvedPrefix<'_>> {
        match self {
            PrefixEntry::Ram(p) => Ok(ResolvedPrefix::Borrowed(p.as_ref())),
            PrefixEntry::Spilled(path) => Ok(ResolvedPrefix::Owned(read_prefix_spill_file(path)?)),
        }
    }
}

/// Atomically write a `PrecomputedPrefix` to `path` as bit-exact little-endian `f32` (`0o600` on Unix).
pub fn write_prefix_spill_file(path: &Path, pref: &PrecomputedPrefix) -> Result<()> {
    let h_len = pref.h.len();
    if pref.h.iter().any(|v| !v.is_finite()) {
        bail!("write_prefix_spill_file: non-finite value in h");
    }
    for (bi, b) in pref.blocks.iter().enumerate() {
        if b.len() != h_len {
            bail!(
                "write_prefix_spill_file: block[{bi}] len ({}) != h len ({h_len})",
                b.len()
            );
        }
        if b.iter().any(|v| !v.is_finite()) {
            bail!("write_prefix_spill_file: non-finite value in block[{bi}]");
        }
    }
    let n_blocks = u32::try_from(pref.blocks.len())
        .map_err(|_| anyhow!("write_prefix_spill_file: too many blocks ({})", pref.blocks.len()))?;
    let h_len_u64 = h_len as u64;
    let seq = INKLING_DUAL_SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp = path.with_extension(format!("pfx.tmp.{}.{seq}", std::process::id()));
    let write_res: Result<()> = (|| {
        let mut opts = OpenOptions::new();
        opts.create_new(true).write(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            opts.mode(0o600);
        }
        let f = opts.open(&tmp).with_context(|| format!("create {}", tmp.display()))?;
        let mut w = BufWriter::with_capacity(256 * 1024, f);
        w.write_all(&PREFIX_SPILL_MAGIC)?;
        w.write_all(&PREFIX_SPILL_VERSION.to_le_bytes())?;
        w.write_all(&n_blocks.to_le_bytes())?;
        w.write_all(&h_len_u64.to_le_bytes())?;
        for &v in &pref.h {
            w.write_all(&v.to_le_bytes())?;
        }
        for b in &pref.blocks {
            for &v in b {
                w.write_all(&v.to_le_bytes())?;
            }
        }
        w.flush()?;
        Ok(())
    })();
    if let Err(e) = write_res {
        let _ = fs::remove_file(&tmp);
        return Err(e);
    }
    if let Err(e) = fs::rename(&tmp, path) {
        let _ = fs::remove_file(&tmp);
        return Err(e).with_context(|| format!("rename {} -> {}", tmp.display(), path.display()));
    }
    Ok(())
}

/// Read and strictly validate a bit-exact `PrecomputedPrefix` spill file (fail-closed on truncation,
/// trailing bytes, bad magic/version, or length overflow).
pub fn read_prefix_spill_file(path: &Path) -> Result<PrecomputedPrefix> {
    let f = File::open(path).with_context(|| format!("open {}", path.display()))?;
    let file_len = f.metadata().with_context(|| format!("stat {}", path.display()))?.len();
    if file_len < PREFIX_SPILL_HEADER_BYTES {
        bail!(
            "read_prefix_spill_file {}: truncated header ({file_len} < {PREFIX_SPILL_HEADER_BYTES} bytes)",
            path.display()
        );
    }
    let mut r = BufReader::with_capacity(256 * 1024, f);
    let mut hdr = [0u8; 24];
    r.read_exact(&mut hdr)
        .with_context(|| format!("read header {}", path.display()))?;
    if hdr[0..8] != PREFIX_SPILL_MAGIC {
        bail!("read_prefix_spill_file {}: invalid magic", path.display());
    }
    let version = u32::from_le_bytes([hdr[8], hdr[9], hdr[10], hdr[11]]);
    if version != PREFIX_SPILL_VERSION {
        bail!(
            "read_prefix_spill_file {}: unsupported version {version} (expected {PREFIX_SPILL_VERSION})",
            path.display()
        );
    }
    let n_blocks = u32::from_le_bytes([hdr[12], hdr[13], hdr[14], hdr[15]]) as u64;
    let h_len_u64 = u64::from_le_bytes([
        hdr[16], hdr[17], hdr[18], hdr[19], hdr[20], hdr[21], hdr[22], hdr[23],
    ]);
    let tensor_bytes = h_len_u64
        .checked_mul(4)
        .ok_or_else(|| anyhow!("read_prefix_spill_file {}: h_len byte overflow", path.display()))?;
    let body_bytes = n_blocks
        .checked_add(1)
        .and_then(|c| c.checked_mul(tensor_bytes))
        .ok_or_else(|| anyhow!("read_prefix_spill_file {}: payload size overflow", path.display()))?;
    let expected_bytes = PREFIX_SPILL_HEADER_BYTES
        .checked_add(body_bytes)
        .ok_or_else(|| anyhow!("read_prefix_spill_file {}: total size overflow", path.display()))?;
    if file_len != expected_bytes {
        bail!(
            "read_prefix_spill_file {}: size mismatch (got {file_len} bytes, expected {expected_bytes} bytes for n_blocks={n_blocks}, h_len={h_len_u64})",
            path.display()
        );
    }
    let h_len = usize::try_from(h_len_u64)
        .map_err(|_| anyhow!("read_prefix_spill_file {}: h_len exceeds usize", path.display()))?;
    let n_blocks_usize = usize::try_from(n_blocks)
        .map_err(|_| anyhow!("read_prefix_spill_file {}: n_blocks exceeds usize", path.display()))?;

    let mut read_vec = |buf_bytes: &mut [u8]| -> Result<Vec<f32>> {
        r.read_exact(buf_bytes)
            .with_context(|| format!("read payload {}", path.display()))?;
        let mut out = Vec::with_capacity(h_len);
        for c in buf_bytes.chunks_exact(4) {
            let v = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
            if !v.is_finite() {
                bail!(
                    "read_prefix_spill_file {}: non-finite float payload value ({v})",
                    path.display()
                );
            }
            out.push(v);
        }
        Ok(out)
    };
    let raw_len = usize::try_from(tensor_bytes)
        .map_err(|_| anyhow!("read_prefix_spill_file {}: tensor_bytes exceeds usize", path.display()))?;
    let mut scratch = vec![0u8; raw_len];
    let h = read_vec(&mut scratch)?;
    let mut blocks = Vec::with_capacity(n_blocks_usize);
    for _ in 0..n_blocks_usize {
        blocks.push(read_vec(&mut scratch)?);
    }
    Ok(PrecomputedPrefix { h, blocks })
}

/// Available unprivileged disk bytes on the filesystem containing `dir` (via `statvfs` on Unix).
pub fn available_disk_bytes(dir: &Path) -> Option<u64> {
    #[cfg(unix)]
    {
        use std::ffi::CString;
        use std::os::unix::ffi::OsStrExt;
        let c_path = CString::new(dir.as_os_str().as_bytes()).ok()?;
        let mut st: libc::statvfs = unsafe { std::mem::zeroed() };
        let rc = unsafe { libc::statvfs(c_path.as_ptr(), &mut st) };
        if rc != 0 {
            return None;
        }
        let unit = if st.f_frsize > 0 {
            st.f_frsize as u128
        } else {
            st.f_bsize as u128
        };
        Some(((st.f_bavail as u128).saturating_mul(unit)).min(u64::MAX as u128) as u64)
    }
    #[cfg(not(unix))]
    {
        let _ = dir;
        None
    }
}

/// Resolve `path` without creating any directories on disk by canonicalizing its nearest existing
/// ancestor and lexically normalizing the remaining suffix (`.`, `..`).
fn resolve_against_existing_ancestor(path: &Path) -> Result<PathBuf> {
    use std::path::Component;
    let abs = if path.is_absolute() {
        path.to_path_buf()
    } else {
        std::env::current_dir()
            .context("resolve current_dir")?
            .join(path)
    };
    let mut normalized = PathBuf::new();
    for comp in abs.components() {
        match comp {
            Component::CurDir => {}
            Component::ParentDir => {
                normalized.pop();
            }
            other => normalized.push(other.as_os_str()),
        }
    }
    let mut tail: Vec<std::ffi::OsString> = Vec::new();
    let mut cur = normalized.as_path();
    while !cur.exists() {
        let Some(name) = cur.file_name() else {
            break;
        };
        tail.push(name.to_os_string());
        let Some(parent) = cur.parent() else {
            break;
        };
        cur = parent;
    }
    let mut out = if cur.exists() {
        fs::canonicalize(cur).with_context(|| format!("canonicalize {}", cur.display()))?
    } else {
        cur.to_path_buf()
    };
    for name in tail.into_iter().rev() {
        out.push(name);
    }
    Ok(out)
}

fn paths_overlap(a: &Path, b: &Path) -> bool {
    a == b || a.starts_with(b) || b.starts_with(a)
}

/// RAII handle for a per-run prefix spill subdirectory; removes spilled files on drop unless `keep`.
pub struct SpillRunGuard {
    dir: PathBuf,
    keep: bool,
}

impl SpillRunGuard {
    pub fn create(
        spill_root: &Path,
        model_dir: &Path,
        out_dir: Option<&Path>,
        keep: bool,
    ) -> Result<Self> {
        if spill_root.exists() && !spill_root.is_dir() {
            bail!(
                "--prefix-spill-dir {} exists and is not a directory",
                spill_root.display()
            );
        }
        // Validate non-overlap with model_dir and out_dir BEFORE creating any directory on disk.
        let res_spill = resolve_against_existing_ancestor(spill_root)?;
        let res_model = resolve_against_existing_ancestor(model_dir)?;
        if paths_overlap(&res_spill, &res_model) {
            bail!(
                "--prefix-spill-dir ({}) must not overlap --model-dir ({})",
                res_spill.display(),
                res_model.display()
            );
        }
        if let Some(od) = out_dir {
            let res_out = resolve_against_existing_ancestor(od)?;
            if paths_overlap(&res_spill, &res_out) {
                bail!(
                    "--prefix-spill-dir ({}) must not overlap --out ({})",
                    res_spill.display(),
                    res_out.display()
                );
            }
        }
        if !spill_root.exists() {
            fs::create_dir_all(spill_root)
                .with_context(|| format!("create --prefix-spill-dir {}", spill_root.display()))?;
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                let _ = fs::set_permissions(spill_root, fs::Permissions::from_mode(0o700));
            }
        }
        let canon_spill = fs::canonicalize(spill_root)
            .with_context(|| format!("canonicalize {}", spill_root.display()))?;
        let seq = INKLING_DUAL_SEQ.fetch_add(1, Ordering::Relaxed);
        let run_dir = canon_spill.join(format!("pfx-run-{}-{seq}", std::process::id()));
        #[cfg(unix)]
        {
            use std::os::unix::fs::DirBuilderExt;
            fs::DirBuilder::new()
                .mode(0o700)
                .create(&run_dir)
                .with_context(|| format!("create {}", run_dir.display()))?;
        }
        #[cfg(not(unix))]
        {
            fs::create_dir(&run_dir).with_context(|| format!("create {}", run_dir.display()))?;
        }
        Ok(Self { dir: run_dir, keep })
    }

    pub fn path(&self) -> &Path {
        &self.dir
    }
}

impl Drop for SpillRunGuard {
    fn drop(&mut self) {
        if !self.keep {
            let _ = fs::remove_dir_all(&self.dir);
        }
    }
}

fn microbatch_inkling_row<D: Device + 'static>(
    tape: &mut Tape<D>,
    dual: &InklingDualFinalBody,
    branch: FinalBranch,
    row: &TokenizedRow,
    prefix: Option<&PrefixEntry>,
    cfg: &InklingDualSitConfig,
    opt: &mut BranchOpt,
) -> Result<f64> {
    let t_in = row.ids.len() - 1;
    let in_ids = &row.ids[..t_in];
    let shift_targets = &row.ids[1..];
    let h_dim = dual.trunk.cfg.hidden_size;

    let res: Result<f64> = (|| {
        // 1. Reuse precomputed GPU prefix (in-RAM or NVMe-spilled) if provided, else run frozen prefix
        let (p_h, p_blocks) = {
            let resolved;
            let owned_pref;
            let (ph_f32, pblocks_f32): (&[f32], &[Vec<f32>]) = match prefix {
                Some(entry) => {
                    resolved = entry.resolve()?;
                    let p = resolved.as_ref();
                    (&p.h, &p.blocks)
                }
                None => {
                    owned_pref = dual.forward_shared_prefix(in_ids, cfg.loop_passes)?;
                    (&owned_pref.0, &owned_pref.1)
                }
            };
            let want_len = t_in * h_dim;
            if ph_f32.len() != want_len {
                bail!(
                    "prefix h len ({}) != t_in * hidden_size ({want_len})",
                    ph_f32.len()
                );
            }
            let p_h = tape
                .leaf_f32(&uniq_name("ink_pref_h"), &[t_in, h_dim], ph_f32, Life::Step, false)
                .map_err(|e| anyhow!("upload prefix h: {e}"))?;
            let mut p_blocks = Vec::with_capacity(pblocks_f32.len());
            for (bi, b) in pblocks_f32.iter().enumerate() {
                if b.len() != want_len {
                    bail!("prefix block[{bi}] len ({}) != {want_len}", b.len());
                }
                p_blocks.push(
                    tape.leaf_f32(&uniq_name("ink_pref_b"), &[t_in, h_dim], b, Life::Step, false)
                        .map_err(|e| anyhow!("upload prefix block: {e}"))?,
                );
            }
            (p_h, p_blocks)
        };

        // 2. Active branch exit layers (`start_layer .. L` + `final_query` + `out_norm`)
        let h_norm = dual.forward_branch(tape, &p_h, &p_blocks, branch, cfg.checkpoint)?;

        // 3. Pure target-only CE on turn positions `(lo - 1) .. t_in` (zero `<think>` penalty!)
        let turn_start_pos = row.lo - 1;
        let turn_positions: Vec<u32> = (turn_start_pos..t_in).map(|p| p as u32).collect();
        let turn_targets: Vec<u32> = shift_targets[turn_start_pos..t_in].to_vec();
        let n_turn = turn_targets.len();

        let h_turn = tape
            .op(Op::GetRows { ids: Rc::from(turn_positions) }, &[&h_norm])
            .map_err(|e| anyhow!("gather turn hidden: {e}"))?;
        let chunk = n_turn.clamp(1, 32);
        let cap = (dual.trunk.cfg.final_logit_softcapping > 0.0)
            .then_some(dual.trunk.cfg.final_logit_softcapping);
        let lp = tape
            .op(
                Op::LeanHead {
                    targets: Rc::from(turn_targets),
                    chunk,
                    cap,
                },
                &[&h_turn, &dual.exit.lm_head],
            )
            .map_err(|e| anyhow!("lean head CE: {e}"))?;
        let neg_lp = tape.op(Op::Scale(-row.weight), &[&lp]).map_err(|e| anyhow!("{e}"))?;
        let ce_3 = tape
            .op(Op::Reshape { shape: shape_rc(&[1, n_turn, 1]) }, &[&neg_lp])
            .map_err(|e| anyhow!("{e}"))?;
        let ce_m = tape.op(Op::MeanRows, &[&ce_3]).map_err(|e| anyhow!("{e}"))?;
        let ce_1 = tape.op(Op::Reshape { shape: shape_rc(&[1]) }, &[&ce_m]).map_err(|e| anyhow!("{e}"))?;
        let ce_val = tape.read(&ce_1).map_err(|e| anyhow!("{e}"))?[0];

        // 4. Backward + branch-isolated accumulation
        tape.backward(&ce_1, Some(&[1.0]))
            .map_err(|e| anyhow!("backward {:?}: {e}", branch))?;
        opt.accumulate(tape, &dual.exit)?;
        Ok(ce_val)
    })();
    if res.is_err() {
        let _ = tape.end_step();
        return res;
    }
    tape.end_step().map_err(|e| anyhow!("end_step: {e}"))?;
    res
}

/// Run Stage-2 Disjoint Dual-Final Divergence training over pre-tokenized `reasoning_rows` (Track R)
/// and `deterministic_rows` (Track D). Pure target-only CE (zero `<think>` suppression penalty).
pub fn run_inkling_dual_sit<D: Device + 'static>(
    tape: &mut Tape<D>,
    dual: &InklingDualFinalBody,
    reasoning_rows: &[TokenizedRow],
    deterministic_rows: &[TokenizedRow],
    cfg: &InklingDualSitConfig,
    out_dir: Option<&Path>,
) -> Result<InklingDualSitSummary> {
    run_inkling_dual_sit_with_prefixes(
        tape,
        dual,
        reasoning_rows,
        deterministic_rows,
        None,
        None,
        cfg,
        out_dir,
    )
}

/// Run Stage-2 Disjoint Dual-Final Divergence training using optional precomputed frozen-trunk
/// prefixes `(h, blocks)` for Track R and Track D rows (140x faster when precomputed on Vulkan!).
#[allow(clippy::too_many_arguments)]
pub fn run_inkling_dual_sit_with_prefixes<D: Device + 'static>(
    tape: &mut Tape<D>,
    dual: &InklingDualFinalBody,
    reasoning_rows: &[TokenizedRow],
    deterministic_rows: &[TokenizedRow],
    reasoning_prefixes: Option<&[Arc<PrecomputedPrefix>]>,
    deterministic_prefixes: Option<&[Arc<PrecomputedPrefix>]>,
    cfg: &InklingDualSitConfig,
    out_dir: Option<&Path>,
) -> Result<InklingDualSitSummary> {
    let r_ent: Option<Vec<PrefixEntry>> = reasoning_prefixes
        .map(|ps| ps.iter().map(|p| PrefixEntry::Ram(Arc::clone(p))).collect());
    let d_ent: Option<Vec<PrefixEntry>> = deterministic_prefixes
        .map(|ps| ps.iter().map(|p| PrefixEntry::Ram(Arc::clone(p))).collect());
    run_inkling_dual_sit_with_entries(
        tape,
        dual,
        reasoning_rows,
        deterministic_rows,
        r_ent.as_deref(),
        d_ent.as_deref(),
        cfg,
        out_dir,
    )
}

/// Run Stage-2 Disjoint Dual-Final Divergence training using optional in-RAM or NVMe-spilled
/// `PrefixEntry` handles for Track R and Track D rows.
#[allow(clippy::too_many_arguments)]
pub fn run_inkling_dual_sit_with_entries<D: Device + 'static>(
    tape: &mut Tape<D>,
    dual: &InklingDualFinalBody,
    reasoning_rows: &[TokenizedRow],
    deterministic_rows: &[TokenizedRow],
    reasoning_prefixes: Option<&[PrefixEntry]>,
    deterministic_prefixes: Option<&[PrefixEntry]>,
    cfg: &InklingDualSitConfig,
    out_dir: Option<&Path>,
) -> Result<InklingDualSitSummary> {
    cfg.validate(&dual.trunk.cfg)?;
    if dual.exit.k_layers != cfg.k_layers {
        bail!("dual.exit.k_layers ({}) != cfg.k_layers ({})", dual.exit.k_layers, cfg.k_layers);
    }
    let freeze_r = cfg.reasoning_frozen();
    let freeze_d = cfg.deterministic_frozen();
    let eff_r_rows: &[TokenizedRow] = if freeze_r { &[] } else { reasoning_rows };
    let eff_d_rows: &[TokenizedRow] = if freeze_d { &[] } else { deterministic_rows };
    let eff_r_prefs = if freeze_r { None } else { reasoning_prefixes };
    let eff_d_prefs = if freeze_d { None } else { deterministic_prefixes };
    if eff_r_rows.is_empty() && eff_d_rows.is_empty() {
        bail!("at least one active (non-frozen) branch must have non-empty training rows");
    }
    if let Some(rp) = eff_r_prefs {
        if rp.len() != eff_r_rows.len() {
            bail!(
                "reasoning_prefixes len ({}) != reasoning_rows len ({})",
                rp.len(),
                eff_r_rows.len()
            );
        }
    }
    if let Some(dp) = eff_d_prefs {
        if dp.len() != eff_d_rows.len() {
            bail!(
                "deterministic_prefixes len ({}) != deterministic_rows len ({})",
                dp.len(),
                eff_d_rows.len()
            );
        }
    }
    let vocab = dual.trunk.cfg.unpadded_vocab_size;
    for (i, r) in eff_r_rows.iter().enumerate() {
        let lbl = format!("reasoning_rows[{i}]");
        r.validate(vocab, &lbl)?;
    }
    for (i, r) in eff_d_rows.iter().enumerate() {
        let lbl = format!("deterministic_rows[{i}]");
        r.validate(vocab, &lbl)?;
    }

    let mut opt_r = (!eff_r_rows.is_empty())
        .then(|| BranchOpt::new(&dual.exit, FinalBranch::Reasoning, cfg.wd));
    let mut opt_d = (!eff_d_rows.is_empty())
        .then(|| BranchOpt::new(&dual.exit, FinalBranch::Deterministic, cfg.wd));

    let r_target = if eff_r_rows.is_empty() {
        0
    } else if cfg.total_steps > 0 {
        cfg.total_steps
    } else {
        eff_r_rows.len().div_ceil(cfg.grad_accum) as u64
    };
    let d_target = if eff_d_rows.is_empty() {
        0
    } else if cfg.total_steps > 0 {
        cfg.total_steps
    } else {
        eff_d_rows.len().div_ceil(cfg.grad_accum) as u64
    };

    let (mut r_ce_sum, mut r_cnt) = (0.0f64, 0usize);
    let (mut d_ce_sum, mut d_cnt) = (0.0f64, 0usize);
    let (mut r_idx, mut d_idx) = (0usize, 0usize);
    let max_rounds = r_target.max(d_target);
    let t_sit = Instant::now();

    for round in 0..max_rounds {
        if round < r_target {
            let opt = opt_r.as_mut().expect("active reasoning optimizer");
            for _ in 0..cfg.grad_accum {
                let slot = r_idx % eff_r_rows.len();
                let row = &eff_r_rows[slot];
                let pref = eff_r_prefs.and_then(|ps| ps.get(slot));
                r_idx += 1;
                r_ce_sum += microbatch_inkling_row(tape, dual, FinalBranch::Reasoning, row, pref, cfg, opt)?;
                r_cnt += 1;
            }
            opt.apply_step(tape, &dual.exit, cfg.lr_reasoning, cfg.warmup_steps, r_target, cfg.max_grad_norm)?;
        }
        if round < d_target {
            let opt = opt_d.as_mut().expect("active deterministic optimizer");
            for _ in 0..cfg.grad_accum {
                let slot = d_idx % eff_d_rows.len();
                let row = &eff_d_rows[slot];
                let pref = eff_d_prefs.and_then(|ps| ps.get(slot));
                d_idx += 1;
                d_ce_sum += microbatch_inkling_row(tape, dual, FinalBranch::Deterministic, row, pref, cfg, opt)?;
                d_cnt += 1;
            }
            opt.apply_step(tape, &dual.exit, cfg.lr_deterministic, cfg.warmup_steps, d_target, cfg.max_grad_norm)?;
        }
        let step_num = round + 1;
        if step_num == 1 || step_num % 5 == 0 || step_num == max_rounds {
            let el = t_sit.elapsed().as_secs_f64();
            eprintln!(
                "inkling_dual_sit: step {step_num}/{max_rounds} k={} ce_r={:.4} ce_d={:.4} ({:.2}s, {:.2}s/step)",
                dual.exit.k_layers,
                if r_cnt > 0 { r_ce_sum / r_cnt as f64 } else { 0.0 },
                if d_cnt > 0 { d_ce_sum / d_cnt as f64 } else { 0.0 },
                el,
                el / step_num as f64,
            );
        }
    }

    let summary = InklingDualSitSummary {
        k_layers: dual.exit.k_layers,
        start_layer: dual.exit.start_layer,
        loop_passes: cfg.loop_passes,
        reasoning_frozen: freeze_r,
        reasoning_steps: opt_r.as_ref().map_or(0, |o| o.steps_done),
        deterministic_steps: opt_d.as_ref().map_or(0, |o| o.steps_done),
        reasoning_rows: r_cnt,
        deterministic_rows: d_cnt,
        skipped_non_finite_reasoning: opt_r.as_ref().map_or(0, |o| o.skipped_non_finite),
        skipped_non_finite_deterministic: opt_d.as_ref().map_or(0, |o| o.skipped_non_finite),
        mean_ce_reasoning: if r_cnt > 0 { r_ce_sum / r_cnt as f64 } else { 0.0 },
        mean_ce_deterministic: if d_cnt > 0 { d_ce_sum / d_cnt as f64 } else { 0.0 },
    };

    if let Some(dir) = out_dir {
        fs::create_dir_all(dir).with_context(|| format!("create {}", dir.display()))?;
        save_inkling_dual_safetensors(tape, &dual.exit, &dir.join("dual_final_inkling.safetensors"))?;
        let summary_path = dir.join("dual-sit-summary.json");
        let seq = INKLING_DUAL_SEQ.fetch_add(1, Ordering::Relaxed);
        let summary_tmp = summary_path.with_extension(format!("json.tmp.{}.{seq}", std::process::id()));
        fs::write(&summary_tmp, serde_json::to_string_pretty(&summary)?)
            .with_context(|| format!("write {}", summary_tmp.display()))?;
        fs::rename(&summary_tmp, &summary_path)
            .with_context(|| format!("rename {} -> {}", summary_tmp.display(), summary_path.display()))?;
    }

    Ok(summary)
}

// ---------------------------------------------------------------------------
// Incremental Shared-Prefix KV + sconv Ring Buffer + attn_res Inference Engine
// ---------------------------------------------------------------------------

/// KV cache quantization precision for incremental `InklingVisitKv` inference (applied to
/// append-only Global layers; bounded `O(W)` SWA ring buffers stay exact `F32` to avoid
/// compounding quantization noise across 40/48 visits and 3x recurrent loop passes):
/// - `F32`: exact float32 (bit-exact parity with `Body::walk::<f32>`).
/// - `Q8_0`: block-32 symmetric `i8` + per-block `f32` scale (~3.56x smaller at `hd=128`).
/// - `Tq4`: block-32 symmetric packed 4-bit nibbles (`[-7..=7]` biased `+8`) + `f32` scale (~6.4x smaller at `hd=128`).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum KvQuantMode {
    #[default]
    F32,
    Q8_0,
    Tq4,
}

impl KvQuantMode {
    pub fn parse(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "f32" | "fp32" => Ok(Self::F32),
            "q8_0" | "q8" => Ok(Self::Q8_0),
            "tq4" | "q4" | "q4_0" => Ok(Self::Tq4),
            other => bail!("invalid --kv-quant {other:?}; expected f32, q8_0, or tq4"),
        }
    }

    pub fn as_str(&self) -> &'static str {
        match self {
            Self::F32 => "f32",
            Self::Q8_0 => "q8_0",
            Self::Tq4 => "tq4",
        }
    }

    /// Bytes required per single `(token, kv_head)` vector of width `hd`.
    pub fn bytes_per_head_vec(self, hd: usize) -> usize {
        let bph = hd.div_ceil(32).max(1);
        match self {
            Self::F32 => hd * 4,
            Self::Q8_0 => hd + bph * 4,
            Self::Tq4 => bph * (16 + 4),
        }
    }
}

#[derive(Clone)]
enum KvPlane {
    F32(Vec<f32>),
    Q8_0 {
        quants: Vec<i8>,
        scales: Vec<f32>,
        blocks_per_head: usize,
    },
    Tq4 {
        packed: Vec<u8>,
        scales: Vec<f32>,
        blocks_per_head: usize,
    },
}

impl KvPlane {
    fn new(mode: KvQuantMode, hd: usize, ring_cap: Option<usize>, nkv: usize) -> Self {
        let cap_toks = ring_cap.unwrap_or(0);
        match mode {
            KvQuantMode::F32 => Self::F32(vec![0.0f32; cap_toks * nkv * hd]),
            KvQuantMode::Q8_0 => {
                let bph = hd.div_ceil(32).max(1);
                Self::Q8_0 {
                    quants: vec![0i8; cap_toks * nkv * hd],
                    scales: vec![0.0f32; cap_toks * nkv * bph],
                    blocks_per_head: bph,
                }
            }
            KvQuantMode::Tq4 => {
                let bph = hd.div_ceil(32).max(1);
                Self::Tq4 {
                    packed: vec![0x88u8; cap_toks * nkv * bph * 16],
                    scales: vec![0.0f32; cap_toks * nkv * bph],
                    blocks_per_head: bph,
                }
            }
        }
    }

    fn ensure_slot(&mut self, slot: usize, nkv: usize, hd: usize) {
        let need_toks = slot + 1;
        match self {
            Self::F32(buf) => {
                let need = need_toks * nkv * hd;
                if buf.len() < need {
                    buf.resize(need, 0.0);
                }
            }
            Self::Q8_0 {
                quants,
                scales,
                blocks_per_head,
            } => {
                let bph = *blocks_per_head;
                let need_q = need_toks * nkv * hd;
                let need_s = need_toks * nkv * bph;
                if quants.len() < need_q {
                    quants.resize(need_q, 0);
                }
                if scales.len() < need_s {
                    scales.resize(need_s, 0.0);
                }
            }
            Self::Tq4 {
                packed,
                scales,
                blocks_per_head,
            } => {
                let bph = *blocks_per_head;
                let need_p = need_toks * nkv * bph * 16;
                let need_s = need_toks * nkv * bph;
                if packed.len() < need_p {
                    packed.resize(need_p, 0x88);
                }
                if scales.len() < need_s {
                    scales.resize(need_s, 0.0);
                }
            }
        }
    }

    fn safe_quant_scale(slice: &[f32], denom: f32) -> Option<(f32, f32)> {
        let mut max_abs = 0.0f32;
        for &x in slice {
            if !x.is_finite() {
                return None;
            }
            max_abs = max_abs.max(x.abs());
        }
        if !max_abs.is_finite() || max_abs <= 0.0 {
            return None;
        }
        let scale = max_abs / denom;
        if !scale.is_finite() || scale <= 0.0 {
            return None;
        }
        let inv = 1.0 / scale;
        if !inv.is_finite() {
            return None;
        }
        Some((scale, inv))
    }

    fn write_token(&mut self, slot: usize, nkv: usize, hd: usize, src: &[f32]) {
        assert_eq!(src.len(), nkv * hd, "KvPlane::write_token: src len mismatch");
        self.ensure_slot(slot, nkv, hd);
        match self {
            Self::F32(buf) => {
                let off = slot * nkv * hd;
                buf[off..off + nkv * hd].copy_from_slice(src);
            }
            Self::Q8_0 {
                quants,
                scales,
                blocks_per_head,
            } => {
                let bph = *blocks_per_head;
                for kh in 0..nkv {
                    let s_vec = &src[kh * hd..(kh + 1) * hd];
                    let h_idx = slot * nkv + kh;
                    let q_head = &mut quants[h_idx * hd..(h_idx + 1) * hd];
                    for b in 0..bph {
                        let d0 = b * 32;
                        let d1 = (d0 + 32).min(hd);
                        let blk = &s_vec[d0..d1];
                        let q_blk = &mut q_head[d0..d1];
                        let blk_idx = h_idx * bph + b;
                        match Self::safe_quant_scale(blk, 127.0) {
                            Some((scale, inv)) => {
                                scales[blk_idx] = scale;
                                for (dst, &v) in q_blk.iter_mut().zip(blk.iter()) {
                                    *dst = (v * inv).round().clamp(-127.0, 127.0) as i8;
                                }
                            }
                            None => {
                                scales[blk_idx] = 0.0;
                                q_blk.fill(0);
                            }
                        }
                    }
                }
            }
            Self::Tq4 {
                packed,
                scales,
                blocks_per_head,
            } => {
                let bph = *blocks_per_head;
                for kh in 0..nkv {
                    let s_vec = &src[kh * hd..(kh + 1) * hd];
                    let h_idx = slot * nkv + kh;
                    for b in 0..bph {
                        let d0 = b * 32;
                        let d1 = (d0 + 32).min(hd);
                        let blk = &s_vec[d0..d1];
                        let blk_idx = h_idx * bph + b;
                        let p_dst = &mut packed[blk_idx * 16..(blk_idx + 1) * 16];
                        match Self::safe_quant_scale(blk, 7.0) {
                            Some((scale, inv)) => {
                                scales[blk_idx] = scale;
                                for p in 0..16 {
                                    let i0 = 2 * p;
                                    let i1 = i0 + 1;
                                    let lo = if d0 + i0 < d1 {
                                        ((s_vec[d0 + i0] * inv).round().clamp(-7.0, 7.0) as i8 + 8)
                                            as u8
                                    } else {
                                        8u8
                                    };
                                    let hi = if d0 + i1 < d1 {
                                        ((s_vec[d0 + i1] * inv).round().clamp(-7.0, 7.0) as i8 + 8)
                                            as u8
                                    } else {
                                        8u8
                                    };
                                    p_dst[p] = (lo & 0x0f) | ((hi & 0x0f) << 4);
                                }
                            }
                            None => {
                                scales[blk_idx] = 0.0;
                                p_dst.fill(0x88);
                            }
                        }
                    }
                }
            }
        }
    }

    #[inline]
    fn dot(&self, slot: usize, kh: usize, nkv: usize, hd: usize, qv: &[f32]) -> f32 {
        let h_idx = slot * nkv + kh;
        match self {
            Self::F32(buf) => {
                let kv = &buf[h_idx * hd..(h_idx + 1) * hd];
                let mut s = 0.0f32;
                for d in 0..hd {
                    s += qv[d] * kv[d];
                }
                s
            }
            Self::Q8_0 {
                quants,
                scales,
                blocks_per_head,
            } => {
                let bph = *blocks_per_head;
                let q = &quants[h_idx * hd..(h_idx + 1) * hd];
                let mut total = 0.0f32;
                for b in 0..bph {
                    let blk_idx = h_idx * bph + b;
                    let sc = scales[blk_idx];
                    if sc == 0.0 {
                        continue;
                    }
                    let d0 = b * 32;
                    let d1 = (d0 + 32).min(hd);
                    let mut acc = 0.0f32;
                    for d in d0..d1 {
                        acc += qv[d] * (q[d] as f32);
                    }
                    total += acc * sc;
                }
                total
            }
            Self::Tq4 {
                packed,
                scales,
                blocks_per_head,
            } => {
                let bph = *blocks_per_head;
                let mut total = 0.0f32;
                for b in 0..bph {
                    let blk_idx = h_idx * bph + b;
                    let sc = scales[blk_idx];
                    if sc == 0.0 {
                        continue;
                    }
                    let d0 = b * 32;
                    let d1 = (d0 + 32).min(hd);
                    let p_src = &packed[blk_idx * 16..(blk_idx + 1) * 16];
                    let mut acc = 0.0f32;
                    for p in 0..16 {
                        let byte = p_src[p];
                        let i0 = d0 + 2 * p;
                        if i0 < d1 {
                            acc += qv[i0] * ((byte & 0x0f) as i32 - 8) as f32;
                        }
                        let i1 = i0 + 1;
                        if i1 < d1 {
                            acc += qv[i1] * (((byte >> 4) & 0x0f) as i32 - 8) as f32;
                        }
                    }
                    total += acc * sc;
                }
                total
            }
        }
    }

    #[inline]
    fn axpy(&self, slot: usize, kh: usize, nkv: usize, hd: usize, p: f32, out_row: &mut [f32]) {
        let h_idx = slot * nkv + kh;
        match self {
            Self::F32(buf) => {
                let vv = &buf[h_idx * hd..(h_idx + 1) * hd];
                for d in 0..hd {
                    out_row[d] += p * vv[d];
                }
            }
            Self::Q8_0 {
                quants,
                scales,
                blocks_per_head,
            } => {
                let bph = *blocks_per_head;
                let q = &quants[h_idx * hd..(h_idx + 1) * hd];
                for b in 0..bph {
                    let blk_idx = h_idx * bph + b;
                    let ps = p * scales[blk_idx];
                    if ps == 0.0 {
                        continue;
                    }
                    let d0 = b * 32;
                    let d1 = (d0 + 32).min(hd);
                    for d in d0..d1 {
                        out_row[d] += ps * (q[d] as f32);
                    }
                }
            }
            Self::Tq4 {
                packed,
                scales,
                blocks_per_head,
            } => {
                let bph = *blocks_per_head;
                for b in 0..bph {
                    let blk_idx = h_idx * bph + b;
                    let ps = p * scales[blk_idx];
                    if ps == 0.0 {
                        continue;
                    }
                    let d0 = b * 32;
                    let d1 = (d0 + 32).min(hd);
                    let p_src = &packed[blk_idx * 16..(blk_idx + 1) * 16];
                    for byte_i in 0..16 {
                        let byte = p_src[byte_i];
                        let i0 = d0 + 2 * byte_i;
                        if i0 < d1 {
                            out_row[i0] += ps * ((byte & 0x0f) as i32 - 8) as f32;
                        }
                        let i1 = i0 + 1;
                        if i1 < d1 {
                            out_row[i1] += ps * (((byte >> 4) & 0x0f) as i32 - 8) as f32;
                        }
                    }
                }
            }
        }
    }

    fn truncate_tokens(&mut self, n_toks: usize, nkv: usize, hd: usize) {
        match self {
            Self::F32(buf) => buf.truncate(n_toks * nkv * hd),
            Self::Q8_0 {
                quants,
                scales,
                blocks_per_head,
            } => {
                let bph = *blocks_per_head;
                quants.truncate(n_toks * nkv * hd);
                scales.truncate(n_toks * nkv * bph);
            }
            Self::Tq4 {
                packed,
                scales,
                blocks_per_head,
            } => {
                let bph = *blocks_per_head;
                packed.truncate(n_toks * nkv * bph * 16);
                scales.truncate(n_toks * nkv * bph);
            }
        }
    }

    fn byte_len(&self) -> usize {
        match self {
            Self::F32(buf) => buf.len() * 4,
            Self::Q8_0 { quants, scales, .. } => quants.len() + scales.len() * 4,
            Self::Tq4 { packed, scales, .. } => packed.len() + scales.len() * 4,
        }
    }
}

/// Lightweight prefix rollback snapshot for one `InklingVisitKv`.
/// Global layers store ZERO KV bytes here (rollback truncates in `O(1)` time without copying);
/// SWA layers store only their bounded circular ring buffer (`<= sliding_window_size` tokens).
#[derive(Clone)]
pub struct VisitRestorePoint {
    pub len: usize,
    k_sconv_hist: Vec<f32>,
    v_sconv_hist: Vec<f32>,
    post_attn_hist: Vec<f32>,
    post_mlp_hist: Vec<f32>,
    swa_kv: Option<(KvPlane, KvPlane)>,
}

/// Per-visit incremental state for an `inkling2::Layer`: bounded SWA ring buffer or quantized
/// global KV cache (`F32` / `Q8_0` / `Tq4`) plus all four causal `sconv` ring buffers.
#[derive(Clone)]
pub struct InklingVisitKv {
    pub layer_idx: usize,
    pub len: usize,
    pub nkv: usize,
    pub hd: usize,
    pub swa_window: Option<usize>,
    pub kv_quant: KvQuantMode,
    k_store: KvPlane,
    v_store: KvPlane,
    pub k_sconv_hist: Vec<f32>,
    pub v_sconv_hist: Vec<f32>,
    pub post_attn_hist: Vec<f32>,
    pub post_mlp_hist: Vec<f32>,
}

impl InklingVisitKv {
    pub fn new(cfg: &InklingConfig, layer_idx: usize) -> Self {
        Self::new_with_quant(cfg, layer_idx, KvQuantMode::F32)
    }

    pub fn new_with_quant(cfg: &InklingConfig, layer_idx: usize, kv_quant: KvQuantMode) -> Self {
        let (_, nkv, hd) = cfg.attn_shape(layer_idx);
        let h = cfg.hidden_size;
        let h_rows = cfg.conv_kernel_size.saturating_sub(1);
        let swa_window = cfg
            .sliding
            .get(layer_idx)
            .copied()
            .unwrap_or(false)
            .then_some(cfg.sliding_window_size.max(1));
        // Bounded SWA layers stay exact `F32` (O(W) constant RAM even at 1M context, preventing
        // compounding quantization noise across 40/48 visits & 3x recurrent loop passes).
        // Append-only Global layers store KV in `kv_quant` precision (`F32` / block-32 `Q8_0` / `Tq4`).
        let effective_quant = if swa_window.is_some() {
            KvQuantMode::F32
        } else {
            kv_quant
        };
        let k_store = KvPlane::new(effective_quant, hd, swa_window, nkv);
        let v_store = KvPlane::new(effective_quant, hd, swa_window, nkv);
        Self {
            layer_idx,
            len: 0,
            nkv,
            hd,
            swa_window,
            kv_quant,
            k_store,
            v_store,
            k_sconv_hist: vec![0.0f32; h_rows * nkv * hd],
            v_sconv_hist: vec![0.0f32; h_rows * nkv * hd],
            post_attn_hist: vec![0.0f32; h_rows * h],
            post_mlp_hist: vec![0.0f32; h_rows * h],
        }
    }

    /// Push one token's `(K, V)` vectors (`[nkv * hd]` each) at logical position `self.len`.
    pub fn push_token(&mut self, k_tok: &[f32], v_tok: &[f32]) {
        let abs_pos = self.len;
        let slot = match self.swa_window {
            Some(w) => abs_pos % w,
            None => abs_pos,
        };
        self.k_store.write_token(slot, self.nkv, self.hd, k_tok);
        self.v_store.write_token(slot, self.nkv, self.hd, v_tok);
        self.len += 1;
    }

    #[inline]
    fn slot_of(&self, abs_j: usize) -> usize {
        match self.swa_window {
            Some(w) => abs_j % w,
            None => abs_j,
        }
    }

    #[inline]
    pub fn dot_k(&self, abs_j: usize, kh: usize, qv: &[f32]) -> f32 {
        self.k_store.dot(self.slot_of(abs_j), kh, self.nkv, self.hd, qv)
    }

    #[inline]
    pub fn axpy_v(&self, abs_j: usize, kh: usize, p: f32, out_row: &mut [f32]) {
        self.v_store
            .axpy(self.slot_of(abs_j), kh, self.nkv, self.hd, p, out_row);
    }

    /// Exact KV storage bytes currently held by this visit (K + V planes).
    pub fn kv_bytes(&self) -> usize {
        self.k_store.byte_len() + self.v_store.byte_len()
    }

    /// Exact `sconv` ring buffer bytes held by this visit.
    pub fn sconv_bytes(&self) -> usize {
        (self.k_sconv_hist.len()
            + self.v_sconv_hist.len()
            + self.post_attn_hist.len()
            + self.post_mlp_hist.len())
            * 4
    }

    pub fn snapshot_restore(&self) -> VisitRestorePoint {
        VisitRestorePoint {
            len: self.len,
            k_sconv_hist: self.k_sconv_hist.clone(),
            v_sconv_hist: self.v_sconv_hist.clone(),
            post_attn_hist: self.post_attn_hist.clone(),
            post_mlp_hist: self.post_mlp_hist.clone(),
            swa_kv: self
                .swa_window
                .map(|_| (self.k_store.clone(), self.v_store.clone())),
        }
    }

    pub fn restore(&mut self, rp: &VisitRestorePoint) {
        self.len = rp.len;
        self.k_sconv_hist.copy_from_slice(&rp.k_sconv_hist);
        self.v_sconv_hist.copy_from_slice(&rp.v_sconv_hist);
        self.post_attn_hist.copy_from_slice(&rp.post_attn_hist);
        self.post_mlp_hist.copy_from_slice(&rp.post_mlp_hist);
        if let Some((ref ks, ref vs)) = rp.swa_kv {
            self.k_store = ks.clone();
            self.v_store = vs.clone();
        } else {
            self.k_store.truncate_tokens(rp.len, self.nkv, self.hd);
            self.v_store.truncate_tokens(rp.len, self.nkv, self.hd);
        }
    }
}

/// Exact projected `(global_kv_bytes, swa_ring_kv_bytes)` across all shared prefix visits
/// (`0 .. start_layer`, including `loop_passes` middle-loop visits) + `k` tail visits at `seq_len`.
pub fn projected_kv_bytes_for_len(
    cfg: &InklingConfig,
    start_layer: usize,
    loop_passes: usize,
    seq_len: usize,
    kv_quant: KvQuantMode,
) -> (usize, usize) {
    let mut global_bytes = 0usize;
    let mut swa_bytes = 0usize;
    let mut add_layer = |il: usize| {
        let (_, nkv, hd) = cfg.attn_shape(il);
        if cfg.sliding.get(il).copied().unwrap_or(false) {
            let b_tok_f32 = 2 * nkv * KvQuantMode::F32.bytes_per_head_vec(hd);
            swa_bytes = swa_bytes.saturating_add(cfg.sliding_window_size.max(1).saturating_mul(b_tok_f32));
        } else {
            let b_tok = 2 * nkv * kv_quant.bytes_per_head_vec(hd);
            global_bytes = global_bytes.saturating_add(seq_len.saturating_mul(b_tok));
        }
    };
    let s = cfg.loop_layer_index_start;
    let e = cfg.loop_layer_index_end;
    for il in 0..s.min(start_layer) {
        add_layer(il);
    }
    for _ in 0..loop_passes.max(1) {
        for il in s..e.min(start_layer) {
            add_layer(il);
        }
    }
    for il in e..start_layer {
        add_layer(il);
    }
    for il in start_layer..cfg.num_hidden_layers {
        add_layer(il);
    }
    (global_bytes, swa_bytes)
}

/// Bounded CPU worker thread count for parallel `InklingDualGenerator` matmuls.
/// Honors `INCUBATOR_CPU_THREADS` (`1..=64`) when set, else `available_parallelism()` (`1..=32`).
pub fn inkling_cpu_threads() -> usize {
    if let Ok(v) = std::env::var("INCUBATOR_CPU_THREADS") {
        if let Ok(n) = v.trim().parse::<usize>() {
            if n >= 1 {
                return n.clamp(1, 64);
            }
        }
    }
    thread::available_parallelism()
        .map(usize::from)
        .unwrap_or(1)
        .clamp(1, 32)
}

/// Deterministic row-striped parallel `y[t, out] = x[t, inn] * w[out, inn]^T`.
/// Every output element runs the exact sequential inner dot-product over `0..inn`,
/// guaranteeing bit-identical results across `threads = 1..=N` (zero `unsafe`).
pub(crate) fn cpu_linear_with_threads(
    x: &[f32],
    t: usize,
    w: &HeldTensor,
    threads: usize,
) -> Vec<f32> {
    let (out, inn) = (w.rows(), w.cols());
    let mut y = vec![0.0f32; t * out];
    let n_threads = threads.clamp(1, 64);
    // Avoid thread-spawn overhead on tiny matrices (unit tests / small projections).
    let work = t.saturating_mul(out).saturating_mul(inn);
    if n_threads <= 1 || out < 4 || work < 65_536 {
        for ti in 0..t {
            let xrow = &x[ti * inn..(ti + 1) * inn];
            let yrow = &mut y[ti * out..(ti + 1) * out];
            for o in 0..out {
                let mut acc = 0.0f32;
                let base = o * inn;
                for i in 0..inn {
                    acc += xrow[i] * w.at(base + i);
                }
                yrow[o] = acc;
            }
        }
        return y;
    }

    if t == 1 {
        // Decode fast-path (`t == 1`): stripe output rows directly across threads (0 copies).
        let xrow = &x[..inn];
        let chunk_rows = out.div_ceil(n_threads).max(1);
        thread::scope(|s| {
            for (ci, y_chunk) in y.chunks_mut(chunk_rows).enumerate() {
                let o_start = ci * chunk_rows;
                s.spawn(move || {
                    for (local_o, dst) in y_chunk.iter_mut().enumerate() {
                        let base = (o_start + local_o) * inn;
                        let mut acc = 0.0f32;
                        for i in 0..inn {
                            acc += xrow[i] * w.at(base + i);
                        }
                        *dst = acc;
                    }
                });
            }
        });
    } else if t >= n_threads {
        // Multi-token prefill: stripe tokens across threads.
        let chunk_toks = t.div_ceil(n_threads).max(1);
        thread::scope(|s| {
            for (ci, y_chunk) in y.chunks_mut(chunk_toks * out).enumerate() {
                let t_start = ci * chunk_toks;
                let local_t = y_chunk.len() / out;
                let x_slice = &x[t_start * inn..(t_start + local_t) * inn];
                s.spawn(move || {
                    for lt in 0..local_t {
                        let xrow = &x_slice[lt * inn..(lt + 1) * inn];
                        let yrow = &mut y_chunk[lt * out..(lt + 1) * out];
                        for o in 0..out {
                            let base = o * inn;
                            let mut acc = 0.0f32;
                            for i in 0..inn {
                                acc += xrow[i] * w.at(base + i);
                            }
                            yrow[o] = acc;
                        }
                    }
                });
            }
        });
    } else {
        // Small batch `1 < t < n_threads`: stripe output rows for each token.
        let chunk_rows = out.div_ceil(n_threads).max(1);
        for ti in 0..t {
            let xrow = &x[ti * inn..(ti + 1) * inn];
            let yrow = &mut y[ti * out..(ti + 1) * out];
            thread::scope(|s| {
                for (ci, y_chunk) in yrow.chunks_mut(chunk_rows).enumerate() {
                    let o_start = ci * chunk_rows;
                    s.spawn(move || {
                        for (local_o, dst) in y_chunk.iter_mut().enumerate() {
                            let base = (o_start + local_o) * inn;
                            let mut acc = 0.0f32;
                            for i in 0..inn {
                                acc += xrow[i] * w.at(base + i);
                            }
                            *dst = acc;
                        }
                    });
                }
            });
        }
    }
    y
}

fn cpu_linear(x: &[f32], t: usize, w: &HeldTensor) -> Vec<f32> {
    cpu_linear_with_threads(x, t, w, inkling_cpu_threads())
}

/// Deterministic parallel evaluation of one routed MoE expert (`gate_up` SwiGLU + `down`) for a
/// single token vector `xrow [H]`, bit-identical across `threads = 1..=N`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn cpu_moe_expert_with_threads(
    xrow: &[f32],
    gate_up: &HeldTensor,
    down: &HeldTensor,
    ei: usize,
    h: usize,
    inter: usize,
    gate_softcap: f64,
    up_softcap: f64,
    threads: usize,
) -> Vec<f32> {
    let gu_base = ei * 2 * inter * h;
    let dn_base = ei * h * inter;
    let n_threads = threads.clamp(1, 64);
    let mut act = vec![0.0f32; inter];
    let mut out = vec![0.0f32; h];
    if n_threads <= 1 || inter.saturating_mul(h) < 32_768 {
        for j in 0..inter {
            let mut g_acc = 0.0f32;
            let mut u_acc = 0.0f32;
            let gr = gu_base + j * h;
            let ur = gu_base + (inter + j) * h;
            for i in 0..h {
                let xv = xrow[i];
                g_acc += xv * gate_up.at(gr + i);
                u_acc += xv * gate_up.at(ur + i);
            }
            act[j] = cpu_softcap(g_acc, gate_softcap)
                * cpu_sigmoid(g_acc)
                * cpu_softcap(u_acc, up_softcap);
        }
        for o_i in 0..h {
            let mut acc = 0.0f32;
            let dr = dn_base + o_i * inter;
            for j in 0..inter {
                acc += act[j] * down.at(dr + j);
            }
            out[o_i] = acc;
        }
        return out;
    }

    let j_chunk = inter.div_ceil(n_threads).max(1);
    thread::scope(|s| {
        for (ci, a_chunk) in act.chunks_mut(j_chunk).enumerate() {
            let j_start = ci * j_chunk;
            s.spawn(move || {
                for (lj, dst) in a_chunk.iter_mut().enumerate() {
                    let j = j_start + lj;
                    let mut g_acc = 0.0f32;
                    let mut u_acc = 0.0f32;
                    let gr = gu_base + j * h;
                    let ur = gu_base + (inter + j) * h;
                    for i in 0..h {
                        let xv = xrow[i];
                        g_acc += xv * gate_up.at(gr + i);
                        u_acc += xv * gate_up.at(ur + i);
                    }
                    *dst = cpu_softcap(g_acc, gate_softcap)
                        * cpu_sigmoid(g_acc)
                        * cpu_softcap(u_acc, up_softcap);
                }
            });
        }
    });
    let o_chunk = h.div_ceil(n_threads).max(1);
    let act_ref = &act;
    thread::scope(|s| {
        for (ci, o_chunk_slice) in out.chunks_mut(o_chunk).enumerate() {
            let o_start = ci * o_chunk;
            s.spawn(move || {
                for (lo, dst) in o_chunk_slice.iter_mut().enumerate() {
                    let dr = dn_base + (o_start + lo) * inter;
                    let mut acc = 0.0f32;
                    for j in 0..inter {
                        acc += act_ref[j] * down.at(dr + j);
                    }
                    *dst = acc;
                }
            });
        }
    });
    out
}

fn cpu_rms(x: &[f32], d: usize, w: Option<&HeldTensor>, eps: f64) -> Vec<f32> {
    let eps = eps as f32;
    let mut y = vec![0.0f32; x.len()];
    for (row, out) in x.chunks_exact(d).zip(y.chunks_exact_mut(d)) {
        let ss: f32 = row.iter().map(|&v| v * v).sum();
        let inv = 1.0f32 / (ss / d as f32 + eps).sqrt();
        for (i, (&v, o)) in row.iter().zip(out.iter_mut()).enumerate() {
            *o = match w {
                Some(wt) => wt.at(i) * (v * inv),
                None => v * inv,
            };
        }
    }
    y
}

fn cpu_head_norm_at(
    x: &mut [f32],
    q_len: usize,
    pos_offset: usize,
    heads: usize,
    d: usize,
    scale: Option<&HeldTensor>,
    thr: f64,
    log: Option<(f64, usize)>,
) {
    let thr = thr as f32;
    let eps = 1e-6f32;
    let log = log.filter(|&(alpha, floor)| alpha > 0.0 && floor > 0);
    for ti in 0..q_len {
        let abs_pos = pos_offset + ti;
        let tau = log.map(|(alpha, floor)| {
            let ratio = ((abs_pos + 1) as f64 / floor as f64).max(1.0);
            (1.0 + alpha * ratio.ln()) as f32
        });
        for h in 0..heads {
            let v = &mut x[(ti * heads + h) * d..(ti * heads + h + 1) * d];
            if let Some(s) = scale {
                for (i, e) in v.iter_mut().enumerate() {
                    *e *= s.at(h * d + i);
                }
            }
            let ss: f32 = v.iter().map(|&e| e * e).sum();
            let f = (thr / (ss.sqrt() + eps)).min(1.0);
            for e in v.iter_mut() {
                *e *= f;
            }
            if let Some(t_sc) = tau {
                for e in v.iter_mut() {
                    *e *= t_sc;
                }
            }
        }
    }
}

fn cpu_attn_res(
    blocks: &[Vec<f32>],
    partial: &[f32],
    t: usize,
    h: usize,
    queries: &HeldTensor,
    q_off: usize,
    nq: usize,
) -> Vec<Vec<f32>> {
    let ns = blocks.len() + 1;
    let srcs: Vec<Vec<f32>> = blocks
        .iter()
        .map(|b| cpu_rms(b, h, None, 1e-6))
        .chain(std::iter::once(cpu_rms(partial, h, None, 1e-6)))
        .collect();
    let scale = (h as f32).powf(-0.5);
    let mut out = vec![vec![0.0f32; t * h]; nq];
    let mut logits = vec![0.0f32; ns];
    for ti in 0..t {
        for (qi, o) in out.iter_mut().enumerate() {
            let qb = q_off + qi * h;
            let mut m = f32::NEG_INFINITY;
            for (s, l) in srcs.iter().zip(logits.iter_mut()) {
                let mut acc = 0.0f32;
                for i in 0..h {
                    acc += queries.at(qb + i) * s[ti * h + i];
                }
                *l = acc * scale;
                m = m.max(*l);
            }
            let mut z = 0.0f32;
            for l in logits.iter_mut() {
                *l = (*l - m).exp();
                z += *l;
            }
            for (s, &p) in srcs.iter().zip(logits.iter()) {
                let p = p / z;
                for i in 0..h {
                    o[ti * h + i] += p * s[ti * h + i];
                }
            }
        }
    }
    out
}

fn cpu_message_gate(x: &[f32], msg: &[f32], t: usize, h: usize, eps: f64, g: &Gate) -> Vec<f32> {
    let nx = cpu_rms(x, h, None, eps);
    let nm = cpu_rms(msg, h, None, eps);
    let mut cat = Vec::with_capacity(t * 2 * h);
    for ti in 0..t {
        cat.extend_from_slice(&nx[ti * h..(ti + 1) * h]);
        cat.extend_from_slice(&nm[ti * h..(ti + 1) * h]);
    }
    let low = cpu_linear(&cat, t, &g.down);
    let forget = cpu_linear(&low, t, &g.forget);
    let gain = cpu_linear(&low, t, &g.message);
    (0..t * h)
        .map(|i| (1.0 - forget[i].tanh()) * x[i] + gain[i].tanh() * msg[i])
        .collect()
}

fn cpu_sconv_step(
    x: &[f32],
    dyn_in: &[f32],
    q_len: usize,
    c: usize,
    heads: usize,
    k: usize,
    sc: &Sconv,
    hist: &mut [f32],
) -> Vec<f32> {
    match sc {
        Sconv::Static(w) => {
            let sh = p5b_sconv::Shape { t: q_len, c, l: k, heads: 1 };
            p5b_sconv::forward_step(x, hist, &w.to_f32(), None, &sh)
        }
        Sconv::Dynamic { static_w, proj } => {
            let dw = cpu_linear(dyn_in, q_len, proj);
            let mut w = vec![0.0f32; c * k];
            for lag in 0..k {
                for ch in 0..c {
                    w[ch * k + (k - 1 - lag)] = static_w.at(lag * c + ch);
                }
            }
            let sh = p5b_sconv::Shape { t: q_len, c, l: k, heads };
            p5b_sconv::forward_step(x, hist, &w, Some(&dw), &sh)
        }
    }
}

fn cpu_static_conv_step(x: &[f32], q_len: usize, c: usize, k: usize, w: &HeldTensor, hist: &mut [f32]) -> Vec<f32> {
    let sh = p5b_sconv::Shape { t: q_len, c, l: k, heads: 1 };
    p5b_sconv::forward_step(x, hist, &w.to_f32(), None, &sh)
}

fn cpu_sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

fn cpu_softcap(x: f32, cap: f64) -> f32 {
    let c = cap as f32;
    (x / c).tanh() * c
}

/// Incremental forward of ONE `inkling2::Layer` across `q_len` tokens starting at `pos_offset`,
/// advancing `kv` (KV cache + all 4 causal `sconv` ring buffers) in place.
/// Exact match to `inkling2::Body::walk::<f32>`.
#[allow(clippy::too_many_arguments)]
pub fn forward_inkling_layer_kv(
    cfg: &InklingConfig,
    l: &Layer,
    hs: &[f32],
    blocks: &[Vec<f32>],
    msgs: Option<&[Vec<f32>]>,
    q_len: usize,
    pos_offset: usize,
    kv: &mut InklingVisitKv,
) -> Vec<f32> {
    let (h, eps, k) = (cfg.hidden_size, cfg.rms_norm_eps, cfg.conv_kernel_size);
    let gates = l.gates.as_ref().filter(|_| msgs.is_some());
    let msg = |i: usize| &msgs.expect("messages with gates")[i][..];

    // 1. Attention inputs (attn_res + optional loop message gate + input layernorm)
    let (q_in, k_in, v_in) = match &l.in_norm {
        InNorm::One(w) => {
            let x = match &l.attention_query {
                Some(q) => cpu_attn_res(blocks, hs, q_len, h, q, 0, 1).swap_remove(0),
                None => hs.to_vec(),
            };
            match gates {
                Some(g) => (
                    cpu_rms(&cpu_message_gate(&x, msg(0), q_len, h, eps, &g.q), h, Some(w), eps),
                    cpu_rms(&cpu_message_gate(&x, msg(1), q_len, h, eps, &g.k), h, Some(w), eps),
                    cpu_rms(&cpu_message_gate(&x, msg(2), q_len, h, eps, &g.v), h, Some(w), eps),
                ),
                None => {
                    let y = cpu_rms(&x, h, Some(w), eps);
                    (y.clone(), y.clone(), y)
                }
            }
        }
        InNorm::Three(wq, wk, wv) => {
            let (mut qh, mut kh, mut vh) = match &l.attention_query {
                Some(q) => {
                    let mut o = cpu_attn_res(blocks, hs, q_len, h, q, 0, 3);
                    let vh = o.pop().expect("3");
                    let kh = o.pop().expect("3");
                    (o.pop().expect("3"), kh, vh)
                }
                None => (hs.to_vec(), hs.to_vec(), hs.to_vec()),
            };
            if let Some(g) = gates {
                qh = cpu_message_gate(&qh, msg(0), q_len, h, eps, &g.q);
                kh = cpu_message_gate(&kh, msg(1), q_len, h, eps, &g.k);
                vh = cpu_message_gate(&vh, msg(2), q_len, h, eps, &g.v);
            }
            (
                cpu_rms(&qh, h, Some(wq), eps),
                cpu_rms(&kh, h, Some(wk), eps),
                cpu_rms(&vh, h, Some(wv), eps),
            )
        }
    };

    // 2. Attention Q/K/V + causal sconv ring buffer + KV cache append
    let a = &l.attn;
    let (nh, nkv, hd) = cfg.attn_shape(l.idx);
    let kvw = nkv * hd;
    let log = (!l.sliding).then_some((cfg.log_scaling_alpha, cfg.log_scaling_n_floor));

    let mut q = cpu_linear(&q_in, q_len, &a.wq);
    cpu_head_norm_at(&mut q, q_len, pos_offset, nh, hd, Some(&a.q_scale), cfg.qk_l2_clip_threshold, log);

    let k_lin = cpu_linear(&k_in, q_len, &a.wk);
    let mut k_new = cpu_sconv_step(&k_lin, &k_in, q_len, kvw, nkv, k, &a.k_sconv, &mut kv.k_sconv_hist);
    cpu_head_norm_at(&mut k_new, q_len, pos_offset, nkv, hd, None, cfg.qk_l2_clip_threshold, None);

    let v_lin = cpu_linear(&v_in, q_len, &a.wv);
    let v_conv = cpu_sconv_step(&v_lin, &v_in, q_len, kvw, nkv, k, &a.v_sconv, &mut kv.v_sconv_hist);
    let v_new = cpu_rms(&v_conv, hd, None, eps);

    assert_eq!(
        kv.len, pos_offset,
        "forward_inkling_layer_kv: kv.len ({}) != pos_offset ({pos_offset}) for layer {}",
        kv.len, l.idx
    );

    let mut rel = cpu_linear(&q_in, q_len, &a.wr);
    cpu_head_norm_at(&mut rel, q_len, pos_offset, nh, cfg.d_rel, Some(&a.rel_scale), cfg.rel_l2_clip_threshold, log);
    let sinks = cpu_linear(&q_in, q_len, &a.sink);

    // 3. Attention core over cached KV with Zero-RoPE relative bias & sink.
    // Push token `qi` into `kv` right before computing attention for `qi` so bounded SWA
    // circular ring buffers NEVER overwrite a still-visible key when `q_len` spans the window.
    let ext = cfg.rel_extent_of(l.idx);
    let window = l.sliding.then_some(cfg.sliding_window_size);
    let scaling = (hd as f32).powf(-0.5);
    let group = nh / nkv;
    let mut o = vec![0.0f32; q_len * nh * hd];
    let mut scores = Vec::new();
    for qi in 0..q_len {
        let abs_i = pos_offset + qi;
        kv.push_token(
            &k_new[qi * kvw..(qi + 1) * kvw],
            &v_new[qi * kvw..(qi + 1) * kvw],
        );
        let lo = window.map_or(0, |w| (abs_i + 1).saturating_sub(w));
        for head in 0..nh {
            let kh = head / group;
            let qv = &q[(qi * nh + head) * hd..(qi * nh + head + 1) * hd];
            let rs = &rel[(qi * nh + head) * cfg.d_rel..(qi * nh + head + 1) * cfg.d_rel];
            let sink = sinks[qi * nh + head];
            scores.clear();
            let mut m = sink;
            for j in lo..=abs_i {
                let mut s = kv.dot_k(j, kh, qv) * scaling;
                let dist = abs_i - j;
                if dist < ext {
                    let mut b = 0.0f32;
                    for (dr, &rv) in rs.iter().enumerate() {
                        b += rv * a.rel_proj.at(dr * ext + dist);
                    }
                    s += b;
                }
                scores.push(s);
                m = m.max(s);
            }
            let mut z = (sink - m).exp();
            for sc in &mut scores {
                *sc = (*sc - m).exp();
                z += *sc;
            }
            let out_row = &mut o[(qi * nh + head) * hd..(qi * nh + head + 1) * hd];
            for (off, &w_exp) in scores.iter().enumerate() {
                let j = lo + off;
                let p = w_exp / z;
                kv.axpy_v(j, kh, p, out_row);
            }
        }
    }

    let gate = cpu_linear(&q_in, q_len, &a.gate);
    for (ov, gv) in o.iter_mut().zip(gate) {
        *ov *= cpu_sigmoid(gv);
    }
    let attn_out = cpu_linear(&o, q_len, &a.wo);
    let a_conv = cpu_static_conv_step(&attn_out, q_len, h, k, &l.post_attn_conv, &mut kv.post_attn_hist);

    // 4. Residual + attn_res for MLP + optional loop message gate
    let mut own;
    let (mlp_blocks, residual): (&[Vec<f32>], Vec<f32>) = if l.boundary {
        own = blocks.to_vec();
        own.push(hs.to_vec());
        (&own, a_conv)
    } else {
        let mut res = a_conv;
        for (r, &hv) in res.iter_mut().zip(hs.iter()) {
            *r += hv;
        }
        (blocks, res)
    };
    let mut x = cpu_attn_res(mlp_blocks, &residual, q_len, h, &l.mlp_query, 0, 1).swap_remove(0);
    if let Some(g) = gates {
        x = cpu_message_gate(&x, msg(3), q_len, h, eps, &g.mlp);
    }
    let xn = cpu_rms(&x, h, Some(&l.post_attn_norm), eps);

    // 5. Routed MoE (sigmoid router + softcapped SwiGLU) + post_mlp_conv
    let (ne, topk, inter) = (cfg.n_routed_experts, cfg.num_experts_per_tok, cfg.moe_intermediate_size);
    let r_logits = cpu_linear(&xn, q_len, &l.router);
    let mut moe_out = vec![0.0f32; q_len * h];
    let mut order: Vec<usize> = (0..ne).collect();
    for ti in 0..q_len {
        let scores_t: Vec<f32> = r_logits[ti * ne..(ti + 1) * ne]
            .iter()
            .map(|&v| cpu_sigmoid(v))
            .collect();
        order.sort_by(|&a_i, &b_i| {
            let ka = scores_t[a_i] + l.router_bias.at(a_i);
            let kb = scores_t[b_i] + l.router_bias.at(b_i);
            kb.total_cmp(&ka).then_with(|| a_i.cmp(&b_i))
        });
        let z: f32 = order[..topk].iter().map(|&ei| scores_t[ei]).sum::<f32>() + 1e-20;
        let chosen: Vec<(usize, f32)> = order[..topk]
            .iter()
            .map(|&ei| (ei, (scores_t[ei] / z) * (cfg.route_scale as f32)))
            .collect();
        let xrow = &xn[ti * h..(ti + 1) * h];
        let n_threads = inkling_cpu_threads();
        let per_expert: Vec<Vec<f32>> = if n_threads > 1
            && topk > 1
            && topk.saturating_mul(inter).saturating_mul(h) >= 65_536
        {
            // Run selected top-k experts concurrently, subdividing remaining cores per expert,
            // then sum in deterministic `chosen` order for bit-exact single-thread parity.
            let inner_t = (n_threads / topk).max(1);
            thread::scope(|s| {
                let handles: Vec<_> = chosen
                    .iter()
                    .map(|&(ei, _)| {
                        s.spawn(move || {
                            cpu_moe_expert_with_threads(
                                xrow,
                                &l.gate_up,
                                &l.down,
                                ei,
                                h,
                                inter,
                                cfg.mlp_gate_softcap,
                                cfg.mlp_up_softcap,
                                inner_t,
                            )
                        })
                    })
                    .collect();
                handles
                    .into_iter()
                    .map(|jh| jh.join().expect("moe expert worker"))
                    .collect()
            })
        } else {
            chosen
                .iter()
                .map(|&(ei, _)| {
                    cpu_moe_expert_with_threads(
                        xrow,
                        &l.gate_up,
                        &l.down,
                        ei,
                        h,
                        inter,
                        cfg.mlp_gate_softcap,
                        cfg.mlp_up_softcap,
                        n_threads,
                    )
                })
                .collect()
        };
        let dst = &mut moe_out[ti * h..(ti + 1) * h];
        for ((_, w_r), exp_out) in chosen.iter().zip(per_expert.iter()) {
            for (d, &ev) in dst.iter_mut().zip(exp_out.iter()) {
                *d += ev * *w_r;
            }
        }
    }
    let mut out = cpu_static_conv_step(&moe_out, q_len, h, k, &l.post_mlp_conv, &mut kv.post_mlp_hist);
    for (ov, &rv) in out.iter_mut().zip(residual.iter()) {
        *ov += rv;
    }
    out
}

#[derive(Clone)]
struct CachedTailState {
    visits: Vec<InklingVisitKv>,
    restore: Vec<VisitRestorePoint>,
    last_hidden: Vec<f32>,
    last_logits: Vec<f32>,
}

/// Cached shared prefix state (`0 .. start_layer`) keyed by `(prompt_ids, loop_passes)`.
/// Uses zero-copy global KV truncation (`VisitRestorePoint`) on decode completion and supports
/// chunked streaming prefill for long contexts (`>= 256K` / `512K`) with `O(chunk_size)` peak
/// activation memory.
#[derive(Clone)]
pub struct InklingSharedPrefixCache {
    pub prompt_ids: Vec<u32>,
    pub loop_passes: usize,
    pub kv_quant: KvQuantMode,
    pub prefix_visits: Vec<InklingVisitKv>,
    prefix_restore: Vec<VisitRestorePoint>,
    pub prefix_h: Vec<f32>,
    pub prefix_blocks: Vec<Vec<f32>>,
    reasoning_tail: Option<CachedTailState>,
    deterministic_tail: Option<CachedTailState>,
}

impl InklingSharedPrefixCache {
    /// Total KV cache bytes held across all shared prefix visits (`0 .. start_layer`).
    pub fn prefix_kv_bytes(&self) -> usize {
        self.prefix_visits.iter().map(InklingVisitKv::kv_bytes).sum()
    }

    /// Total KV cache bytes held across populated branch tail visits (`start_layer .. L`).
    pub fn tail_kv_bytes(&self) -> usize {
        let mut total = 0usize;
        if let Some(t) = &self.reasoning_tail {
            total += t.visits.iter().map(InklingVisitKv::kv_bytes).sum::<usize>();
        }
        if let Some(t) = &self.deterministic_tail {
            total += t.visits.iter().map(InklingVisitKv::kv_bytes).sum::<usize>();
        }
        total
    }

    fn tail_mut(&mut self, branch: FinalBranch) -> &mut Option<CachedTailState> {
        match branch {
            FinalBranch::Reasoning => &mut self.reasoning_tail,
            FinalBranch::Deterministic => &mut self.deterministic_tail,
        }
    }
}

/// Advance shared trunk prefix visits (`0 .. start_layer`) for `chunk_ids` at `pos_offset`.
pub fn forward_inkling_prefix_kv(
    body: &Body,
    start_layer: usize,
    loop_passes: usize,
    chunk_ids: &[u32],
    pos_offset: usize,
    prefix_visits: &mut [InklingVisitKv],
) -> Result<(Vec<f32>, Vec<Vec<f32>>)> {
    let cfg = &body.cfg;
    let h_dim = cfg.hidden_size;
    let q_len = chunk_ids.len();
    if q_len == 0 {
        bail!("forward_inkling_prefix_kv: empty chunk_ids");
    }
    let mut emb = Vec::with_capacity(q_len * h_dim);
    for &id in chunk_ids {
        if (id as usize) >= cfg.unpadded_vocab_size {
            bail!("token id {id} >= unpadded_vocab_size ({})", cfg.unpadded_vocab_size);
        }
        for i in 0..h_dim {
            emb.push(body.embed.at(id as usize * h_dim + i));
        }
    }
    let mut h = cpu_rms(&emb, h_dim, Some(&body.embed_norm), cfg.rms_norm_eps);
    let mut blocks: Vec<Vec<f32>> = Vec::new();
    let mut pre_loop: Option<(Vec<f32>, Vec<Vec<f32>>)> = None;
    let mut prev: Option<(Vec<f32>, Vec<Vec<f32>>)> = None;

    if loop_passes == 0 {
        bail!("forward_inkling_prefix_kv: loop_passes must be >= 1");
    }
    let all_visits = body.visits_for_passes(loop_passes);
    let expected_visits = all_visits.iter().take_while(|v| v.layer < start_layer).count();
    if prefix_visits.len() != expected_visits {
        bail!(
            "forward_inkling_prefix_kv: prefix_visits.len() ({}) != expected ({expected_visits}) for start_layer={start_layer}, loop_passes={loop_passes}",
            prefix_visits.len()
        );
    }
    let mut v_idx = 0usize;
    for v in all_visits {
        if v.layer >= start_layer {
            break;
        }
        if v.pass >= 1 && v.layer == cfg.loop_layer_index_start {
            if v.pass == 1 {
                pre_loop = Some((h.clone(), blocks.clone()));
            } else {
                let (ph, pb) = pre_loop.clone().expect("pass 1 saves pre_loop");
                let prev_blocks = blocks[pb.len() + 1..].to_vec();
                prev = Some((std::mem::replace(&mut h, ph), prev_blocks));
                blocks = pb;
            }
        }
        let msgs = (v.pass >= 2).then(|| {
            let (ph, pb) = prev.as_ref().expect("pass >= 2 reads prev");
            cpu_attn_res(
                pb,
                ph,
                q_len,
                h_dim,
                &body.message_query,
                (v.layer - cfg.loop_layer_index_start) * 4 * h_dim,
                4,
            )
        });
        let lay = &body.layers[v.layer];
        let next = forward_inkling_layer_kv(
            cfg,
            lay,
            &h,
            &blocks,
            msgs.as_deref(),
            q_len,
            pos_offset,
            &mut prefix_visits[v_idx],
        );
        if lay.boundary {
            let cur = std::mem::replace(&mut h, next);
            blocks.push(cur);
        } else {
            h = next;
        }
        v_idx += 1;
    }
    Ok((h, blocks))
}

/// Advance the active tail exit branch (`start_layer .. L` + `final_query` + `output_norm`),
/// returning the last-token normalized hidden state `[hidden_size]` (skips `lm_head` matmul).
#[allow(clippy::too_many_arguments)]
pub fn forward_inkling_tail_hidden_kv(
    body: &Body,
    tail: &InklingBranchTail,
    prefix_h: &[f32],
    prefix_blocks: &[Vec<f32>],
    q_len: usize,
    pos_offset: usize,
    tail_visits: &mut [InklingVisitKv],
) -> Result<Vec<f32>> {
    let cfg = &body.cfg;
    let h_dim = cfg.hidden_size;
    if q_len == 0 {
        bail!("forward_inkling_tail_hidden_kv: q_len must be >= 1");
    }
    if tail_visits.len() != tail.layers.len() {
        bail!(
            "forward_inkling_tail_hidden_kv: tail_visits.len() ({}) != tail.layers.len() ({})",
            tail_visits.len(),
            tail.layers.len()
        );
    }
    if prefix_h.len() != q_len * h_dim {
        bail!(
            "forward_inkling_tail_hidden_kv: prefix_h.len() ({}) != q_len * hidden_size ({})",
            prefix_h.len(),
            q_len * h_dim
        );
    }
    for (bi, b) in prefix_blocks.iter().enumerate() {
        if b.len() != q_len * h_dim {
            bail!(
                "forward_inkling_tail_hidden_kv: prefix_blocks[{bi}].len() ({}) != q_len * hidden_size ({})",
                b.len(),
                q_len * h_dim
            );
        }
    }
    let mut h = prefix_h.to_vec();
    let mut blocks = prefix_blocks.to_vec();
    for (ti, lay) in tail.layers.iter().enumerate() {
        let next = forward_inkling_layer_kv(
            cfg,
            lay,
            &h,
            &blocks,
            None,
            q_len,
            pos_offset,
            &mut tail_visits[ti],
        );
        if lay.boundary {
            let cur = std::mem::replace(&mut h, next);
            blocks.push(cur);
        } else {
            h = next;
        }
    }
    let last_off = (q_len - 1) * h_dim;
    let last_blocks: Vec<Vec<f32>> = blocks
        .iter()
        .map(|b| b[last_off..last_off + h_dim].to_vec())
        .collect();
    let last_h = &h[last_off..last_off + h_dim];
    let x = cpu_attn_res(&last_blocks, last_h, 1, h_dim, &tail.final_query, 0, 1).swap_remove(0);
    Ok(cpu_rms(&x, h_dim, Some(&tail.norm), cfg.rms_norm_eps))
}

fn project_tail_logits(body: &Body, h_norm: &[f32]) -> Vec<f32> {
    let raw = cpu_linear(h_norm, 1, &body.lm_head);
    raw.into_iter()
        .map(|z| cpu_softcap(z, body.cfg.final_logit_softcapping))
        .collect()
}

/// Advance the active tail exit branch (`start_layer .. L` + `final_query` + `output_norm` + `lm_head`),
/// returning the last-token softcapped logits `[unpadded_vocab_size]`.
#[allow(clippy::too_many_arguments)]
pub fn forward_inkling_tail_kv(
    body: &Body,
    tail: &InklingBranchTail,
    prefix_h: &[f32],
    prefix_blocks: &[Vec<f32>],
    q_len: usize,
    pos_offset: usize,
    tail_visits: &mut [InklingVisitKv],
) -> Result<Vec<f32>> {
    let h_norm = forward_inkling_tail_hidden_kv(
        body,
        tail,
        prefix_h,
        prefix_blocks,
        q_len,
        pos_offset,
        tail_visits,
    )?;
    Ok(project_tail_logits(body, &h_norm))
}

fn greedy_argmax(logits: &[f32]) -> Result<u32> {
    let mut best: Option<(usize, f32)> = None;
    for (i, &v) in logits.iter().enumerate() {
        if v.is_finite() && best.is_none_or(|(_, bv)| v > bv) {
            best = Some((i, v));
        }
    }
    best.map(|(i, _)| i as u32)
        .ok_or_else(|| anyhow!("greedy_argmax: no finite logit in slice of len {}", logits.len()))
}

#[cfg(test)]
fn prefix_visits_template(body: &Body, start_layer: usize, loop_passes: usize) -> Vec<InklingVisitKv> {
    prefix_visits_template_with_quant(body, start_layer, loop_passes, KvQuantMode::F32)
}

#[cfg(test)]
fn tail_visits_template(body: &Body, start_layer: usize) -> Vec<InklingVisitKv> {
    tail_visits_template_with_quant(body, start_layer, KvQuantMode::F32)
}

pub(crate) fn prefix_visits_template_with_quant(
    body: &Body,
    start_layer: usize,
    loop_passes: usize,
    kv_quant: KvQuantMode,
) -> Vec<InklingVisitKv> {
    body.visits_for_passes(loop_passes)
        .into_iter()
        .take_while(|v| v.layer < start_layer)
        .map(|v| InklingVisitKv::new_with_quant(&body.cfg, v.layer, kv_quant))
        .collect()
}

pub(crate) fn tail_visits_template_with_quant(
    body: &Body,
    start_layer: usize,
    kv_quant: KvQuantMode,
) -> Vec<InklingVisitKv> {
    (start_layer..body.cfg.num_hidden_layers)
        .map(|il| InklingVisitKv::new_with_quant(&body.cfg, il, kv_quant))
        .collect()
}

/// Default chunk length for streaming long-context prefill (keeps peak activation RAM `O(chunk_size)`).
pub const DEFAULT_PREFILL_CHUNK_SIZE: usize = 512;

/// Parsed breakdown of an Inkling-2 generated turn for both `serve-small` and the Python reference.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ParsedInklingOutput {
    pub raw_output: String,
    pub thinking: String,
    pub answer: String,
    /// Grader-ready response:
    /// - When `has_think_tag == true`: normalized `<think>\n{thinking}\n</think>\n{answer}` (or preserves
    ///   raw leak text if an explicit `<think>`/`<|channel|>analysis` tag appeared without Inkling tags).
    /// - When `has_think_tag == false`: clean `answer` with Inkling channel framing stripped.
    pub response: String,
    pub has_think_tag: bool,
}

fn strip_inkling_framing(s: &str) -> String {
    let mut out = s
        .replace("<|content_model_end_sampling|>", "")
        .replace("<|end_message|>", "")
        .replace("<|message_model|>", "")
        .replace("<|content_thinking|>", "")
        .replace("<|content_text|>", "");
    out = out.trim().to_string();
    out
}

fn contains_any_think_marker(s: &str) -> bool {
    let low = s.to_ascii_lowercase();
    low.contains("<|content_thinking|>")
        || low.contains("<think>")
        || low.contains("<think ")
        || low.contains("</think>")
        || low.contains("<thinking>")
        || low.contains("<scratchpad>")
        || low.contains("<|channel|>analysis")
}

/// Parse raw decoded Inkling-2 turn output (including special tokens) into `(thinking, answer, response, has_think_tag)`
/// matching the Python reference's `THINK_LEAK_PATTERNS` and `REASONING_END_PATTERNS` without ever masking a Final-2 leak
/// or synthesizing a fake closing `</think>` on truncated thinking.
pub fn parse_inkling_raw_output(
    raw_output: &str,
    generated_ids: &[u32],
    special: Option<&InklingSpecialTokens>,
) -> ParsedInklingOutput {
    let has_think_id = special.is_some_and(|st| generated_ids.contains(&st.content_thinking));
    let has_think_str = contains_any_think_marker(raw_output);
    let has_think_tag = has_think_id || has_think_str;

    // 1. Native Inkling channel format:
    //    Closed ONLY when `<|content_text|>` follows `<|content_thinking|>`:
    //    `<|content_thinking|>{thinking}<|end_message|><|message_model|><|content_text|>{answer}<|end_message|>`
    if let Some((_, after_think)) = raw_output.split_once("<|content_thinking|>") {
        let (closed, think_raw, ans_raw) = match after_think.split_once("<|content_text|>") {
            Some((t, a)) => (true, t, a),
            None => (false, after_think, ""),
        };
        let thinking = strip_inkling_framing(think_raw);
        let answer = if closed {
            strip_inkling_framing(ans_raw)
        } else {
            String::new()
        };
        let response = if closed {
            format!("<think>\n{thinking}\n</think>\n{answer}")
        } else {
            format!("<think>\n{thinking}")
        };
        return ParsedInklingOutput {
            raw_output: raw_output.to_string(),
            thinking,
            answer,
            response,
            has_think_tag: true,
        };
    }

    // 2. Fallback XML `<think>...</think>` format (closed ONLY when `</think>` is present)
    if let Some((_, after_open)) = raw_output.split_once("<think>") {
        let (closed, think_raw, ans_raw) = match after_open.split_once("</think>") {
            Some((t, a)) => (true, t, a),
            None => (false, after_open, ""),
        };
        let thinking = strip_inkling_framing(think_raw);
        let answer = if closed {
            strip_inkling_framing(ans_raw)
        } else {
            String::new()
        };
        let response = if closed {
            format!("<think>\n{thinking}\n</think>\n{answer}")
        } else {
            format!("<think>\n{thinking}")
        };
        return ParsedInklingOutput {
            raw_output: raw_output.to_string(),
            thinking,
            answer,
            response,
            has_think_tag: true,
        };
    }

    // 3. Plain / Final-2 output (or other think marker leak preserved honestly without synthesizing `</think>`)
    let clean = strip_inkling_framing(raw_output);
    if has_think_tag {
        let response = if contains_any_think_marker(&clean) {
            clean.clone()
        } else {
            format!("<think>\n{clean}")
        };
        ParsedInklingOutput {
            raw_output: raw_output.to_string(),
            thinking: String::new(),
            answer: String::new(),
            response,
            has_think_tag: true,
        }
    } else {
        ParsedInklingOutput {
            raw_output: raw_output.to_string(),
            thinking: String::new(),
            answer: clean.clone(),
            response: clean,
            has_think_tag: false,
        }
    }
}

/// Detailed telemetry and parsed output returned by `InklingDualGenerator::generate_detailed`.
#[derive(Clone, Debug)]
pub struct DetailedInklingTurn {
    pub turn: GeneratedTurn,
    pub parsed: ParsedInklingOutput,
    pub generated_ids: Vec<u32>,
    pub loop_passes: usize,
    pub prefix_cache_hit: bool,
    pub prefill_tokens_recomputed: usize,
    pub prefix_kv_bytes: usize,
    pub tail_kv_bytes: usize,
    pub prefill_or_switch_ms: f64,
    pub decode_ms: f64,
    pub total_ms: f64,
    pub first_token_logits: Option<Vec<f32>>,
}

/// Options controlling `InklingDualGenerator` KV precision, chunked prefill, and loop passes.
#[derive(Clone, Debug)]
pub struct InklingGeneratorOptions {
    pub default_max_tokens: usize,
    pub kv_quant: KvQuantMode,
    pub prefill_chunk_size: usize,
    /// Optional explicit pre-serve override for middle loop passes (`>= 1`).
    /// When `None` (default), execution pins to the model's native `cfg.loop_num_passes`
    /// (`K = 3` on `6..18 × 3` looped bodies) across both Final 1 (`reasoning`) and
    /// Final 2 (`deterministic`) so dynamic routing never silently amputates loop passes.
    pub override_loop_passes: Option<usize>,
}

impl Default for InklingGeneratorOptions {
    fn default() -> Self {
        Self {
            default_max_tokens: 256,
            kv_quant: KvQuantMode::F32,
            prefill_chunk_size: DEFAULT_PREFILL_CHUNK_SIZE,
            override_loop_passes: None,
        }
    }
}

/// Result of extracting Small's final normalized hidden state for a decision prompt,
/// optionally appended onto a cached shared long-context prefix with zero prefix re-eval.
#[derive(Clone, Debug)]
pub struct HiddenExtractResult {
    pub hidden: Vec<f32>,
    pub prefix_cache_hit: bool,
    pub prefill_tokens_recomputed: usize,
    pub prefix_tokens: usize,
    pub suffix_tokens: usize,
    pub elapsed_ms: f64,
}

// ---------------------------------------------------------------------------
// Live InklingDualGenerator (implements SmallGenerator for serve-small)
// ---------------------------------------------------------------------------

enum InkGenCmd {
    Generate {
        req: SmallChatRequest,
        plan: ChatTurnPlan,
        loop_passes_override: Option<usize>,
        return_first_logits: bool,
        reply: mpsc::Sender<Result<DetailedInklingTurn>>,
    },
    GenerateIds {
        prompt_ids: Vec<u32>,
        branch: FinalBranch,
        loop_passes: usize,
        max_new: usize,
        return_first_logits: bool,
        reply: mpsc::Sender<Result<DetailedInklingTurn>>,
    },
    ExtractHidden {
        prefix_text: Option<String>,
        ask_text: String,
        branch: FinalBranch,
        loop_passes: usize,
        reply: mpsc::Sender<Result<HiddenExtractResult>>,
    },
    ExtractHiddenIds {
        prefix_ids: Option<Vec<u32>>,
        suffix_ids: Vec<u32>,
        branch: FinalBranch,
        loop_passes: usize,
        reply: mpsc::Sender<Result<HiddenExtractResult>>,
    },
    ExtractHiddenWithPrefixIds {
        prefix_ids: Vec<u32>,
        ask_text: String,
        branch: FinalBranch,
        loop_passes: usize,
        reply: mpsc::Sender<Result<HiddenExtractResult>>,
    },
    Shutdown,
}

/// Live Dual-Final Inkling generator for `serve-small`, `small-inkling-eval-gen`, and
/// `small-inkling-bench-switch`, caching shared prefix KV + `sconv` ring buffers + branch tails
/// on a dedicated single-owner worker thread (zero `unsafe`).
pub struct InklingDualGenerator {
    tx: Mutex<Option<mpsc::Sender<InkGenCmd>>>,
    worker: Mutex<Option<JoinHandle<()>>>,
    cfg: InklingConfig,
    k_layers: usize,
    start_layer: usize,
    kv_quant: KvQuantMode,
    effective_loop_passes: usize,
    cache_hits: Arc<AtomicU64>,
    cache_misses: Arc<AtomicU64>,
    last_prefix_kv_bytes: Arc<AtomicU64>,
}

impl InklingDualGenerator {
    pub fn spawn(
        body: Body,
        tails: InklingDualTailSnapshot,
        tokenizer: Option<Tokenizer>,
        default_max_tokens: usize,
    ) -> Result<Self> {
        Self::spawn_with_options(
            body,
            tails,
            tokenizer,
            InklingGeneratorOptions {
                default_max_tokens,
                ..InklingGeneratorOptions::default()
            },
        )
    }

    pub fn spawn_with_options(
        body: Body,
        tails: InklingDualTailSnapshot,
        tokenizer: Option<Tokenizer>,
        opts: InklingGeneratorOptions,
    ) -> Result<Self> {
        if opts.override_loop_passes == Some(0) {
            bail!("InklingDualGenerator: override_loop_passes must be >= 1 when set");
        }
        let cfg = body.cfg.clone();
        let k_layers = tails.k_layers;
        let start_layer = tails.start_layer;
        let kv_quant = opts.kv_quant;
        let chunk_size = opts.prefill_chunk_size.max(1);
        let default_max = opts.default_max_tokens.clamp(1, 4096);
        let effective_loop_passes = opts
            .override_loop_passes
            .unwrap_or_else(|| cfg.loop_num_passes.max(1));

        let cache_hits = Arc::new(AtomicU64::new(0));
        let cache_misses = Arc::new(AtomicU64::new(0));
        let last_prefix_kv_bytes = Arc::new(AtomicU64::new(0));
        let hits_c = Arc::clone(&cache_hits);
        let misses_c = Arc::clone(&cache_misses);
        let kv_bytes_c = Arc::clone(&last_prefix_kv_bytes);

        let (tx, rx) = mpsc::channel::<InkGenCmd>();
        let worker = thread::Builder::new()
            .name("inkling-dual-gen".into())
            .spawn(move || {
                let mut cache: Option<InklingSharedPrefixCache> = None;
                while let Ok(cmd) = rx.recv() {
                    match cmd {
                        InkGenCmd::Generate {
                            req,
                            plan,
                            loop_passes_override,
                            return_first_logits,
                            reply,
                        } => {
                            let res = match catch_unwind(AssertUnwindSafe(|| {
                                let vocab = body.cfg.unpadded_vocab_size;
                                let prompt_ids = encode_inkling_prompt_for_generator(
                                    tokenizer.as_ref(),
                                    vocab,
                                    &req,
                                )?;
                                if loop_passes_override == Some(0) {
                                    bail!("loop_passes_override must be >= 1 when set");
                                }
                                let loop_passes =
                                    loop_passes_override.unwrap_or(effective_loop_passes).max(1);
                                let max_new = req.max_tokens.unwrap_or(default_max).clamp(1, 4096);
                                generate_inkling_from_ids(
                                    &body,
                                    &tails,
                                    tokenizer.as_ref(),
                                    &mut cache,
                                    &hits_c,
                                    &misses_c,
                                    &kv_bytes_c,
                                    &prompt_ids,
                                    plan.branch,
                                    loop_passes,
                                    max_new,
                                    kv_quant,
                                    chunk_size,
                                    return_first_logits,
                                )
                            })) {
                                Ok(r) => r,
                                Err(_) => {
                                    cache = None;
                                    eprintln!("inkling-dual-gen: generator panicked (recovered)");
                                    Err(anyhow!("inkling dual generator panicked"))
                                }
                            };
                            let _ = reply.send(res);
                        }
                        InkGenCmd::GenerateIds {
                            prompt_ids,
                            branch,
                            loop_passes,
                            max_new,
                            return_first_logits,
                            reply,
                        } => {
                            let res = match catch_unwind(AssertUnwindSafe(|| {
                                generate_inkling_from_ids(
                                    &body,
                                    &tails,
                                    tokenizer.as_ref(),
                                    &mut cache,
                                    &hits_c,
                                    &misses_c,
                                    &kv_bytes_c,
                                    &prompt_ids,
                                    branch,
                                    loop_passes.max(1),
                                    max_new.clamp(1, 4096),
                                    kv_quant,
                                    chunk_size,
                                    return_first_logits,
                                )
                            })) {
                                Ok(r) => r,
                                Err(_) => {
                                    cache = None;
                                    eprintln!("inkling-dual-gen: generator panicked (recovered)");
                                    Err(anyhow!("inkling dual generator panicked"))
                                }
                            };
                            let _ = reply.send(res);
                        }
                        InkGenCmd::ExtractHidden {
                            prefix_text,
                            ask_text,
                            branch,
                            loop_passes,
                            reply,
                        } => {
                            let res = match catch_unwind(AssertUnwindSafe(|| {
                                let vocab = body.cfg.unpadded_vocab_size;
                                let pref_ids = match prefix_text.as_deref() {
                                    Some(pt) if !pt.is_empty() => Some(encode_text_for_hidden(
                                        tokenizer.as_ref(),
                                        vocab,
                                        pt,
                                    )?),
                                    _ => None,
                                };
                                let suf_ids =
                                    encode_text_for_hidden(tokenizer.as_ref(), vocab, &ask_text)?;
                                extract_inkling_hidden_from_ids(
                                    &body,
                                    &tails,
                                    &mut cache,
                                    &hits_c,
                                    &misses_c,
                                    &kv_bytes_c,
                                    pref_ids.as_deref(),
                                    &suf_ids,
                                    branch,
                                    loop_passes.max(1),
                                    kv_quant,
                                    chunk_size,
                                )
                            })) {
                                Ok(r) => r,
                                Err(_) => {
                                    cache = None;
                                    eprintln!("inkling-dual-gen: extract_hidden panicked (recovered)");
                                    Err(anyhow!("inkling dual generator panicked"))
                                }
                            };
                            let _ = reply.send(res);
                        }
                        InkGenCmd::ExtractHiddenIds {
                            prefix_ids,
                            suffix_ids,
                            branch,
                            loop_passes,
                            reply,
                        } => {
                            let res = match catch_unwind(AssertUnwindSafe(|| {
                                extract_inkling_hidden_from_ids(
                                    &body,
                                    &tails,
                                    &mut cache,
                                    &hits_c,
                                    &misses_c,
                                    &kv_bytes_c,
                                    prefix_ids.as_deref(),
                                    &suffix_ids,
                                    branch,
                                    loop_passes.max(1),
                                    kv_quant,
                                    chunk_size,
                                )
                            })) {
                                Ok(r) => r,
                                Err(_) => {
                                    cache = None;
                                    eprintln!("inkling-dual-gen: extract_hidden_ids panicked (recovered)");
                                    Err(anyhow!("inkling dual generator panicked"))
                                }
                            };
                            let _ = reply.send(res);
                        }
                        InkGenCmd::ExtractHiddenWithPrefixIds {
                            prefix_ids,
                            ask_text,
                            branch,
                            loop_passes,
                            reply,
                        } => {
                            let res = match catch_unwind(AssertUnwindSafe(|| {
                                let vocab = body.cfg.unpadded_vocab_size;
                                let suf_ids =
                                    encode_text_for_hidden(tokenizer.as_ref(), vocab, &ask_text)?;
                                extract_inkling_hidden_from_ids(
                                    &body,
                                    &tails,
                                    &mut cache,
                                    &hits_c,
                                    &misses_c,
                                    &kv_bytes_c,
                                    (!prefix_ids.is_empty()).then_some(prefix_ids.as_slice()),
                                    &suf_ids,
                                    branch,
                                    loop_passes.max(1),
                                    kv_quant,
                                    chunk_size,
                                )
                            })) {
                                Ok(r) => r,
                                Err(_) => {
                                    cache = None;
                                    eprintln!(
                                        "inkling-dual-gen: extract_hidden_with_prefix_ids panicked (recovered)"
                                    );
                                    Err(anyhow!("inkling dual generator panicked"))
                                }
                            };
                            let _ = reply.send(res);
                        }
                        InkGenCmd::Shutdown => break,
                    }
                }
            })
            .context("spawn inkling-dual-gen thread")?;

        Ok(Self {
            tx: Mutex::new(Some(tx)),
            worker: Mutex::new(Some(worker)),
            cfg,
            k_layers,
            start_layer,
            kv_quant,
            effective_loop_passes,
            cache_hits,
            cache_misses,
            last_prefix_kv_bytes,
        })
    }

    /// Open a model directory + optional saved `dual_final_inkling.safetensors` and spawn a live generator.
    pub fn open_from_dir(
        model_dir: &Path,
        forms_json: Option<&Path>,
        form: Option<&str>,
        dual_ckpt: Option<&Path>,
        k_layers: usize,
        opts: InklingGeneratorOptions,
    ) -> Result<Self> {
        let (body, tails, tok) =
            load_inkling_dual_snapshot_from_dir(model_dir, forms_json, form, dual_ckpt, k_layers)?;
        Self::spawn_with_options(body, tails, tok, opts)
    }

    pub fn cfg(&self) -> &InklingConfig {
        &self.cfg
    }

    pub fn k_layers(&self) -> usize {
        self.k_layers
    }

    pub fn start_layer(&self) -> usize {
        self.start_layer
    }

    pub fn kv_quant(&self) -> KvQuantMode {
        self.kv_quant
    }

    /// Effective pinned middle loop pass count executed by default across both branches
    /// (`override_loop_passes` if explicitly set, else native `cfg.loop_num_passes.max(1)`).
    pub fn effective_loop_passes(&self) -> usize {
        self.effective_loop_passes
    }

    pub fn prefix_cache_hits(&self) -> u64 {
        self.cache_hits.load(Ordering::Relaxed)
    }

    pub fn prefix_cache_misses(&self) -> u64 {
        self.cache_misses.load(Ordering::Relaxed)
    }

    pub fn last_prefix_kv_bytes(&self) -> u64 {
        self.last_prefix_kv_bytes.load(Ordering::Relaxed)
    }

    pub fn generate_detailed(
        &self,
        req: &SmallChatRequest,
        plan: &ChatTurnPlan,
        return_first_logits: bool,
    ) -> Result<DetailedInklingTurn> {
        self.generate_detailed_with_loop_passes(req, plan, None, return_first_logits)
    }

    pub fn generate_detailed_with_loop_passes(
        &self,
        req: &SmallChatRequest,
        plan: &ChatTurnPlan,
        loop_passes_override: Option<usize>,
        return_first_logits: bool,
    ) -> Result<DetailedInklingTurn> {
        if loop_passes_override == Some(0) {
            bail!("generate_detailed_with_loop_passes: loop_passes_override must be >= 1");
        }
        let (reply_tx, reply_rx) = mpsc::channel();
        {
            let guard = self.tx.lock().map_err(|_| anyhow!("generator lock poisoned"))?;
            let tx = guard.as_ref().ok_or_else(|| anyhow!("generator stopped"))?;
            tx.send(InkGenCmd::Generate {
                req: req.clone(),
                plan: plan.clone(),
                loop_passes_override,
                return_first_logits,
                reply: reply_tx,
            })
            .map_err(|_| anyhow!("generator thread disconnected"))?;
        }
        reply_rx
            .recv()
            .map_err(|_| anyhow!("generator thread closed reply channel"))?
    }

    pub fn generate_from_ids(
        &self,
        prompt_ids: Vec<u32>,
        branch: FinalBranch,
        loop_passes: usize,
        max_new: usize,
        return_first_logits: bool,
    ) -> Result<DetailedInklingTurn> {
        let (reply_tx, reply_rx) = mpsc::channel();
        {
            let guard = self.tx.lock().map_err(|_| anyhow!("generator lock poisoned"))?;
            let tx = guard.as_ref().ok_or_else(|| anyhow!("generator stopped"))?;
            tx.send(InkGenCmd::GenerateIds {
                prompt_ids,
                branch,
                loop_passes,
                max_new,
                return_first_logits,
                reply: reply_tx,
            })
            .map_err(|_| anyhow!("generator thread disconnected"))?;
        }
        reply_rx
            .recv()
            .map_err(|_| anyhow!("generator thread closed reply channel"))?
    }

    /// Extract Small's final normalized hidden state `[hidden_size]` for a decision prompt,
    /// reusing `InklingSharedPrefixCache` when `prefix_text` is shared across rows (so
    /// evaluating after 64K+ of history pays zero prefix re-eval).
    pub fn score_decide_hidden(
        &self,
        prefix_text: Option<&str>,
        ask_text: &str,
        branch: FinalBranch,
        loop_passes: usize,
    ) -> Result<HiddenExtractResult> {
        let (reply_tx, reply_rx) = mpsc::channel();
        {
            let guard = self.tx.lock().map_err(|_| anyhow!("generator lock poisoned"))?;
            let tx = guard.as_ref().ok_or_else(|| anyhow!("generator stopped"))?;
            tx.send(InkGenCmd::ExtractHidden {
                prefix_text: prefix_text.map(str::to_string),
                ask_text: ask_text.to_string(),
                branch,
                loop_passes,
                reply: reply_tx,
            })
            .map_err(|_| anyhow!("generator thread disconnected"))?;
        }
        reply_rx
            .recv()
            .map_err(|_| anyhow!("generator thread closed reply channel"))?
    }

    /// Token-ID variant of `score_decide_hidden` for exact long-prefix (`64K+`) benchmarks/evals.
    pub fn score_decide_hidden_ids(
        &self,
        prefix_ids: Option<Vec<u32>>,
        suffix_ids: Vec<u32>,
        branch: FinalBranch,
        loop_passes: usize,
    ) -> Result<HiddenExtractResult> {
        let (reply_tx, reply_rx) = mpsc::channel();
        {
            let guard = self.tx.lock().map_err(|_| anyhow!("generator lock poisoned"))?;
            let tx = guard.as_ref().ok_or_else(|| anyhow!("generator stopped"))?;
            tx.send(InkGenCmd::ExtractHiddenIds {
                prefix_ids,
                suffix_ids,
                branch,
                loop_passes,
                reply: reply_tx,
            })
            .map_err(|_| anyhow!("generator thread disconnected"))?;
        }
        reply_rx
            .recv()
            .map_err(|_| anyhow!("generator thread closed reply channel"))?
    }

    /// Token-ID prefix + text-suffix variant of `score_decide_hidden`: guarantees `ask_text`
    /// uses the exact same `tokenizer.json` encoding as standalone `score_decide_hidden` while
    /// reusing exact `prefix_ids` (`64K+` history) in `InklingSharedPrefixCache`.
    pub fn score_decide_hidden_with_prefix_ids(
        &self,
        prefix_ids: Vec<u32>,
        ask_text: &str,
        branch: FinalBranch,
        loop_passes: usize,
    ) -> Result<HiddenExtractResult> {
        let (reply_tx, reply_rx) = mpsc::channel();
        {
            let guard = self.tx.lock().map_err(|_| anyhow!("generator lock poisoned"))?;
            let tx = guard.as_ref().ok_or_else(|| anyhow!("generator stopped"))?;
            tx.send(InkGenCmd::ExtractHiddenWithPrefixIds {
                prefix_ids,
                ask_text: ask_text.to_string(),
                branch,
                loop_passes,
                reply: reply_tx,
            })
            .map_err(|_| anyhow!("generator thread disconnected"))?;
        }
        reply_rx
            .recv()
            .map_err(|_| anyhow!("generator thread closed reply channel"))?
    }
}

impl Drop for InklingDualGenerator {
    fn drop(&mut self) {
        if let Ok(mut guard) = self.tx.lock() {
            if let Some(tx) = guard.take() {
                let _ = tx.send(InkGenCmd::Shutdown);
            }
        }
        if let Ok(mut guard) = self.worker.lock() {
            if let Some(h) = guard.take() {
                let _ = h.join();
            }
        }
    }
}

impl SmallGenerator for InklingDualGenerator {
    fn generate(
        &self,
        req: &SmallChatRequest,
        plan: &ChatTurnPlan,
        _pack: &ChartPack,
    ) -> Result<GeneratedTurn> {
        Ok(self.generate_detailed(req, plan, false)?.turn)
    }

    fn extract_decide_hidden(&self, req: &SmallDecideRequest) -> Result<Option<Vec<f32>>> {
        let text = match req.ask.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
            Some(ask) => format!("State:\n{}\nAsk:\n{ask}", req.state),
            None => req.state.clone(),
        };
        let res = self.score_decide_hidden(
            None,
            &text,
            FinalBranch::Deterministic,
            self.effective_loop_passes,
        )?;
        Ok(Some(res.hidden))
    }

    fn fixed_loop_passes(&self) -> Option<usize> {
        Some(self.effective_loop_passes)
    }
}

fn encode_text_for_hidden(tok: Option<&Tokenizer>, vocab: usize, text: &str) -> Result<Vec<u32>> {
    if let Some(t) = tok {
        let ids = encode_plain(t, text)?;
        if !ids.is_empty() {
            if ids.iter().any(|&id| (id as usize) >= vocab) {
                bail!("encoded hidden prompt token id >= vocab ({vocab})");
            }
            return Ok(ids);
        }
    }
    let v = vocab.max(4) as u32;
    let mut ids: Vec<u32> = text
        .bytes()
        .take(512)
        .map(|b| 1 + (b as u32) % (v - 1))
        .collect();
    if ids.is_empty() {
        ids.push(1);
    }
    Ok(ids)
}

fn snapshot_visits(visits: &[InklingVisitKv]) -> Vec<VisitRestorePoint> {
    visits.iter().map(InklingVisitKv::snapshot_restore).collect()
}

fn restore_visits(visits: &mut [InklingVisitKv], rps: &[VisitRestorePoint]) {
    for (v, rp) in visits.iter_mut().zip(rps.iter()) {
        v.restore(rp);
    }
}

/// Shared prefix-cache ensure helper composed by both `generate_inkling_from_ids` and
/// `extract_inkling_hidden_from_ids`. Returns `(is_hit, prefill_tokens_recomputed)`.
#[allow(clippy::too_many_arguments)]
fn ensure_prefix_and_tail_cached(
    body: &Body,
    tails: &InklingDualTailSnapshot,
    cache: &mut Option<InklingSharedPrefixCache>,
    hits: &AtomicU64,
    misses: &AtomicU64,
    last_kv_bytes: &AtomicU64,
    prompt_ids: &[u32],
    branch: FinalBranch,
    loop_passes: usize,
    kv_quant: KvQuantMode,
    chunk_size: usize,
    need_logits: bool,
) -> Result<(bool, usize)> {
    let chunk_size = chunk_size.max(1);
    let is_hit = cache.as_ref().is_some_and(|c| {
        c.prompt_ids.as_slice() == prompt_ids
            && c.loop_passes == loop_passes
            && c.kv_quant == kv_quant
    });

    let prefill_tokens_recomputed = if is_hit {
        hits.fetch_add(1, Ordering::Relaxed);
        0usize
    } else {
        misses.fetch_add(1, Ordering::Relaxed);
        let mut pv =
            prefix_visits_template_with_quant(body, tails.start_layer, loop_passes, kv_quant);
        let built = if prompt_ids.len() <= chunk_size {
            let (ph, pb) = forward_inkling_prefix_kv(
                body,
                tails.start_layer,
                loop_passes,
                prompt_ids,
                0,
                &mut pv,
            )?;
            let prefix_restore = snapshot_visits(&pv);
            InklingSharedPrefixCache {
                prompt_ids: prompt_ids.to_vec(),
                loop_passes,
                kv_quant,
                prefix_visits: pv,
                prefix_restore,
                prefix_h: ph,
                prefix_blocks: pb,
                reasoning_tail: None,
                deterministic_tail: None,
            }
        } else {
            // Chunked long-context streaming prefill: shared prefix `0..start_layer` runs ONCE per
            // chunk and streams directly into both branch tails (`k` layers), running `lm_head`
            // ONLY ONCE after the final chunk so peak RAM stays `O(chunk_size)` even at 512K.
            let mut r_tv = tail_visits_template_with_quant(body, tails.start_layer, kv_quant);
            let mut d_tv = tail_visits_template_with_quant(body, tails.start_layer, kv_quant);
            let mut r_hidden = Vec::new();
            let mut d_hidden = Vec::new();
            let mut off = 0usize;
            while off < prompt_ids.len() {
                let end = (off + chunk_size).min(prompt_ids.len());
                let chunk = &prompt_ids[off..end];
                let (ch, cb) = forward_inkling_prefix_kv(
                    body,
                    tails.start_layer,
                    loop_passes,
                    chunk,
                    off,
                    &mut pv,
                )?;
                r_hidden = forward_inkling_tail_hidden_kv(
                    body,
                    &tails.reasoning,
                    &ch,
                    &cb,
                    chunk.len(),
                    off,
                    &mut r_tv,
                )?;
                d_hidden = forward_inkling_tail_hidden_kv(
                    body,
                    &tails.deterministic,
                    &ch,
                    &cb,
                    chunk.len(),
                    off,
                    &mut d_tv,
                )?;
                off = end;
            }
            let r_logits = if need_logits {
                project_tail_logits(body, &r_hidden)
            } else {
                Vec::new()
            };
            let d_logits = if need_logits {
                project_tail_logits(body, &d_hidden)
            } else {
                Vec::new()
            };
            let prefix_restore = snapshot_visits(&pv);
            let r_restore = snapshot_visits(&r_tv);
            let d_restore = snapshot_visits(&d_tv);
            InklingSharedPrefixCache {
                prompt_ids: prompt_ids.to_vec(),
                loop_passes,
                kv_quant,
                prefix_visits: pv,
                prefix_restore,
                prefix_h: Vec::new(),
                prefix_blocks: Vec::new(),
                reasoning_tail: Some(CachedTailState {
                    visits: r_tv,
                    restore: r_restore,
                    last_hidden: r_hidden,
                    last_logits: r_logits,
                }),
                deterministic_tail: Some(CachedTailState {
                    visits: d_tv,
                    restore: d_restore,
                    last_hidden: d_hidden,
                    last_logits: d_logits,
                }),
            }
        };
        *cache = Some(built);
        prompt_ids.len()
    };

    let c = cache.as_mut().expect("prefix cache populated");
    let tail = tails.tail_for(branch);
    if c.tail_mut(branch).is_none() {
        let mut tv = tail_visits_template_with_quant(body, tails.start_layer, kv_quant);
        let h_norm = forward_inkling_tail_hidden_kv(
            body,
            tail,
            &c.prefix_h,
            &c.prefix_blocks,
            prompt_ids.len(),
            0,
            &mut tv,
        )?;
        let init_logits = if need_logits {
            project_tail_logits(body, &h_norm)
        } else {
            Vec::new()
        };
        let restore = snapshot_visits(&tv);
        *c.tail_mut(branch) = Some(CachedTailState {
            visits: tv,
            restore,
            last_hidden: h_norm,
            last_logits: init_logits,
        });
    } else if need_logits {
        let active = c.tail_mut(branch).as_mut().expect("tail present");
        if active.last_logits.is_empty() {
            active.last_logits = project_tail_logits(body, &active.last_hidden);
        }
    }

    last_kv_bytes.store(c.prefix_kv_bytes() as u64, Ordering::Relaxed);
    Ok((is_hit, prefill_tokens_recomputed))
}

#[allow(clippy::too_many_arguments)]
fn extract_inkling_hidden_from_ids(
    body: &Body,
    tails: &InklingDualTailSnapshot,
    cache: &mut Option<InklingSharedPrefixCache>,
    hits: &AtomicU64,
    misses: &AtomicU64,
    last_kv_bytes: &AtomicU64,
    prefix_ids: Option<&[u32]>,
    suffix_ids: &[u32],
    branch: FinalBranch,
    loop_passes: usize,
    kv_quant: KvQuantMode,
    chunk_size: usize,
) -> Result<HiddenExtractResult> {
    if suffix_ids.is_empty() {
        bail!("extract_inkling_hidden_from_ids: suffix_ids must be non-empty");
    }
    let t_start = Instant::now();
    let chunk_size = chunk_size.max(1);

    let Some(pref) = prefix_ids.filter(|p| !p.is_empty()) else {
        // Standalone mode: cache & extract directly from `suffix_ids` without `lm_head`.
        let (is_hit, recomputed) = ensure_prefix_and_tail_cached(
            body,
            tails,
            cache,
            hits,
            misses,
            last_kv_bytes,
            suffix_ids,
            branch,
            loop_passes,
            kv_quant,
            chunk_size,
            false,
        )?;
        let c = cache.as_mut().expect("prefix cache populated");
        let active = c.tail_mut(branch).as_ref().expect("tail populated");
        return Ok(HiddenExtractResult {
            hidden: active.last_hidden.clone(),
            prefix_cache_hit: is_hit,
            prefill_tokens_recomputed: recomputed,
            prefix_tokens: 0,
            suffix_tokens: suffix_ids.len(),
            elapsed_ms: t_start.elapsed().as_secs_f64() * 1000.0,
        });
    };

    // Deep-history mode: ensure shared `pref` is cached once, then stream `suffix_ids` on top
    // and unconditionally restore prefix + tail in O(1) so next row hits with 0 prefix re-eval.
    let (is_hit, recomputed) = ensure_prefix_and_tail_cached(
        body,
        tails,
        cache,
        hits,
        misses,
        last_kv_bytes,
        pref,
        branch,
        loop_passes,
        kv_quant,
        chunk_size,
        false,
    )?;

    let c = cache.as_mut().expect("prefix cache populated");
    let tail = tails.tail_for(branch);
    let (prefix_visits, prefix_restore, active_tail_opt) = match branch {
        FinalBranch::Reasoning => (
            &mut c.prefix_visits,
            &c.prefix_restore,
            &mut c.reasoning_tail,
        ),
        FinalBranch::Deterministic => (
            &mut c.prefix_visits,
            &c.prefix_restore,
            &mut c.deterministic_tail,
        ),
    };
    let active_tail = active_tail_opt.as_mut().expect("active branch tail populated");

    let run_res: Result<Vec<f32>> = (|| {
        let mut h_last = Vec::new();
        let mut off = 0usize;
        while off < suffix_ids.len() {
            let end = (off + chunk_size).min(suffix_ids.len());
            let chunk = &suffix_ids[off..end];
            let pos_offset = pref.len() + off;
            let (ch, cb) = forward_inkling_prefix_kv(
                body,
                tails.start_layer,
                loop_passes,
                chunk,
                pos_offset,
                prefix_visits,
            )?;
            h_last = forward_inkling_tail_hidden_kv(
                body,
                tail,
                &ch,
                &cb,
                chunk.len(),
                pos_offset,
                &mut active_tail.visits,
            )?;
            off = end;
        }
        Ok(h_last)
    })();

    restore_visits(prefix_visits, prefix_restore);
    restore_visits(&mut active_tail.visits, &active_tail.restore);
    let hidden = run_res?;

    Ok(HiddenExtractResult {
        hidden,
        prefix_cache_hit: is_hit,
        prefill_tokens_recomputed: recomputed,
        prefix_tokens: pref.len(),
        suffix_tokens: suffix_ids.len(),
        elapsed_ms: t_start.elapsed().as_secs_f64() * 1000.0,
    })
}

#[allow(clippy::too_many_arguments)]
fn generate_inkling_from_ids(
    body: &Body,
    tails: &InklingDualTailSnapshot,
    tok: Option<&Tokenizer>,
    cache: &mut Option<InklingSharedPrefixCache>,
    hits: &AtomicU64,
    misses: &AtomicU64,
    last_kv_bytes: &AtomicU64,
    prompt_ids: &[u32],
    branch: FinalBranch,
    loop_passes: usize,
    max_new: usize,
    kv_quant: KvQuantMode,
    chunk_size: usize,
    return_first_logits: bool,
) -> Result<DetailedInklingTurn> {
    if prompt_ids.is_empty() {
        bail!("generate_inkling_from_ids: prompt_ids must be non-empty");
    }
    let t_start = Instant::now();
    let (is_hit, prefill_tokens_recomputed) = ensure_prefix_and_tail_cached(
        body,
        tails,
        cache,
        hits,
        misses,
        last_kv_bytes,
        prompt_ids,
        branch,
        loop_passes,
        kv_quant,
        chunk_size,
        true,
    )?;

    let c = cache.as_mut().expect("prefix cache populated");
    let tail = tails.tail_for(branch);
    let prefix_kv_bytes = c.prefix_kv_bytes();
    let tail_kv_bytes = c.tail_kv_bytes();
    let prefill_or_switch_ms = t_start.elapsed().as_secs_f64() * 1000.0;

    // 3. Autoregressive greedy decode using cached prefix + active tail in-place, followed by
    //    unconditional O(1) rollback (`restore_visits`) so global KV is never copied or leaked.
    let t_dec = Instant::now();
    let special = tok.and_then(InklingSpecialTokens::from_tokenizer);
    let mut generated: Vec<u32> = Vec::with_capacity(max_new);
    let mut cur_pos = prompt_ids.len();

    let (prefix_visits, prefix_restore, active_tail_opt) = match branch {
        FinalBranch::Reasoning => (
            &mut c.prefix_visits,
            &c.prefix_restore,
            &mut c.reasoning_tail,
        ),
        FinalBranch::Deterministic => (
            &mut c.prefix_visits,
            &c.prefix_restore,
            &mut c.deterministic_tail,
        ),
    };
    let active_tail = active_tail_opt.as_mut().expect("active branch tail populated");
    let first_token_logits = return_first_logits.then(|| active_tail.last_logits.clone());
    let mut logits = active_tail.last_logits.clone();

    let decode_res: Result<()> = (|| {
        for step in 0..max_new {
            let next_id = greedy_argmax(&logits)?;
            if let Some(st) = special.as_ref() {
                if st.is_stop(next_id, body.cfg.eos_token_id) {
                    break;
                }
            } else if body.cfg.eos_token_id.is_some_and(|e| e == next_id as u64) {
                break;
            }
            generated.push(next_id);
            if step + 1 >= max_new {
                break;
            }
            let (dh, db) = forward_inkling_prefix_kv(
                body,
                tails.start_layer,
                loop_passes,
                &[next_id],
                cur_pos,
                prefix_visits,
            )?;
            logits = forward_inkling_tail_kv(
                body,
                tail,
                &dh,
                &db,
                1,
                cur_pos,
                &mut active_tail.visits,
            )?;
            cur_pos += 1;
        }
        Ok(())
    })();

    // Always restore prefix + active tail back to exact prompt_ids.len() state (O(1) for global KV).
    restore_visits(prefix_visits, prefix_restore);
    restore_visits(&mut active_tail.visits, &active_tail.restore);
    decode_res?;

    let decode_ms = t_dec.elapsed().as_secs_f64() * 1000.0;
    let total_ms = t_start.elapsed().as_secs_f64() * 1000.0;

    let (content, parsed) = if let Some(t) = tok {
        let raw_output = t
            .decode(&generated, false)
            .map_err(|e| anyhow!("tokenizer decode failed: {e}"))?;
        let parsed = parse_inkling_raw_output(&raw_output, &generated, special.as_ref());
        (parsed.response.clone(), parsed)
    } else {
        let raw = format!(
            "[inkling:{}:k={}] {}",
            branch.as_str(),
            loop_passes,
            generated
                .iter()
                .map(|id| id.to_string())
                .collect::<Vec<_>>()
                .join(",")
        );
        let parsed = ParsedInklingOutput {
            raw_output: raw.clone(),
            thinking: String::new(),
            answer: raw.clone(),
            response: raw.clone(),
            has_think_tag: false,
        };
        (raw, parsed)
    };

    Ok(DetailedInklingTurn {
        turn: GeneratedTurn {
            content,
            pass_deltas: Vec::new(),
            chord_g: 0.0,
            prompt_tokens: prompt_ids.len(),
            completion_tokens: generated.len(),
        },
        parsed,
        generated_ids: generated,
        loop_passes,
        prefix_cache_hit: is_hit,
        prefill_tokens_recomputed,
        prefix_kv_bytes,
        tail_kv_bytes,
        prefill_or_switch_ms,
        decode_ms,
        total_ms,
        first_token_logits,
    })
}

/// Shared loader for `InklingDualGenerator`, `small-inkling-eval-gen`, `small-inkling-bench-switch`,
/// and `serve-small --small-model`: opens `Body`, loads optional `dual_final_inkling.safetensors`,
/// and loads optional `tokenizer.json` from `model_dir`.
pub fn load_inkling_dual_snapshot_from_dir(
    model_dir: &Path,
    forms_json: Option<&Path>,
    form: Option<&str>,
    dual_ckpt: Option<&Path>,
    k_layers: usize,
) -> Result<(Body, InklingDualTailSnapshot, Option<Tokenizer>)> {
    let body = open_inkling_body(model_dir, forms_json, form)?;
    let tails = match dual_ckpt {
        Some(p) => load_inkling_dual_snapshot(&body, k_layers, p)?,
        None => InklingDualTailSnapshot::from_body(&body, k_layers)?,
    };
    let tok_path = model_dir.join("tokenizer.json");
    let tok = if tok_path.is_file() {
        Some(
            Tokenizer::from_file(&tok_path)
                .map_err(|e| anyhow!("load tokenizer {}: {e}", tok_path.display()))?,
        )
    } else {
        None
    };
    Ok((body, tails, tok))
}

// ---------------------------------------------------------------------------
// Directory Loader & CLI Entrypoints (`small-inkling-eval`, `small-inkling-dual-sit`)
// ---------------------------------------------------------------------------

/// Open an Inkling-2 body from a standalone model directory (`config.json` + `*.safetensors`)
/// OR via a verified form manifest when `forms_json` + `form` are provided.
pub fn open_inkling_body(
    model_dir: &Path,
    forms_json: Option<&Path>,
    form: Option<&str>,
) -> Result<Body> {
    let proof = prove_inkling_dir(model_dir, forms_json, form)?;
    load_body(&proof, &[]).map_err(|e| anyhow!("load inkling body: {e}"))
}

fn prove_inkling_dir(
    model_dir: &Path,
    forms_json: Option<&Path>,
    form: Option<&str>,
) -> Result<prove::Proof> {
    match (forms_json, form) {
        (Some(fj), Some(fm)) => prove::prove_body(model_dir, fj, fm)
            .map_err(|e| anyhow!("prove {}: {e}", model_dir.display())),
        (None, None) => prove::map_standalone_dir(model_dir)
            .map_err(|e| anyhow!("map {}: {e}", model_dir.display())),
        _ => bail!("both --forms-json and --form must be specified together (or neither)"),
    }
}

/// Open an Inkling-2 body holding ONLY tail layers' routed experts (`il >= start_layer`) in RAM.
/// Non-tail layers (`0 .. start_layer`) keep zero-byte placeholder tensors (`~3.5 GiB` instead of
/// `~44.6 GiB`), pairing with precomputed Vulkan prefixes for Phase-2 tail-only training/eval.
pub fn open_inkling_tail_only_body(
    model_dir: &Path,
    forms_json: Option<&Path>,
    form: Option<&str>,
    start_layer: usize,
) -> Result<Body> {
    let proof = prove_inkling_dir(model_dir, forms_json, form)?;
    let cfg_file = proof
        .file("config.json")
        .ok_or_else(|| anyhow!("config.json: not present in {}", model_dir.display()))?;
    let text = std::str::from_utf8(&cfg_file.map).context("config.json utf-8")?;
    let cfg = InklingConfig::from_json(text).map_err(|e| anyhow!("parse config.json: {e}"))?;
    let n_layers = cfg.num_hidden_layers;
    if start_layer >= n_layers {
        bail!("open_inkling_tail_only_body: start_layer ({start_layer}) >= num_hidden_layers ({n_layers})");
    }
    let reg = read_registry_slid(&proof, &[], cfg.unpadded_vocab_size)
        .map_err(|e| anyhow!("read_registry_slid: {e}"))?;
    let mut body = Body::from_registry(cfg, &proof.form, reg)
        .map_err(|e| anyhow!("Body::from_registry: {e}"))?;
    let mut loaded_gu = vec![false; n_layers];
    let mut loaded_dn = vec![false; n_layers];
    for item in stream_experts(&proof, n_layers).map_err(|e| anyhow!("stream_experts: {e}"))? {
        let (il, name, tensor) = item.map_err(|e| anyhow!("stream_experts item: {e}"))?;
        if il < start_layer {
            continue;
        }
        match name {
            "gate_up_proj" => {
                body.layers[il].gate_up = Arc::new(tensor);
                loaded_gu[il] = true;
            }
            "down_proj" => {
                body.layers[il].down = Arc::new(tensor);
                loaded_dn[il] = true;
            }
            other => bail!("unexpected streamed expert tensor {other:?} at layer {il}"),
        }
    }
    for il in start_layer..n_layers {
        if !loaded_gu[il] || !loaded_dn[il] {
            bail!("tail layer {il} missing experts after streaming (gate_up={}, down={})", loaded_gu[il], loaded_dn[il]);
        }
    }
    Ok(body)
}

/// Phase-1 Vulkan prefix precomputation: loads the frozen trunk once with MXFP4 experts on a
/// temporary `VkDevice`, computes `(h, blocks)` at `start_layer` for every unique input prefix
/// across `row_groups` (`O(1)`-layer step VRAM), and drops the trunk + `VkDevice` before returning.
/// Uses `Arc<PrecomputedPrefix>` so unique rows are stored once with zero host-RAM duplication.
#[allow(clippy::too_many_arguments)]
fn precompute_vk_prefixes(
    model_dir: &Path,
    forms_json: Option<&Path>,
    form: Option<&str>,
    row_groups: &[&[TokenizedRow]],
    start_layer: usize,
    loop_passes: usize,
    persist_gib: u64,
    step_gib: u64,
    spill_run_dir: Option<&Path>,
) -> Result<Vec<Vec<PrefixEntry>>> {
    // Enforce form proof before touching weights when forms_json + form are provided.
    let _ = prove_inkling_dir(model_dir, forms_json, form)?;
    let total_rows: usize = row_groups.iter().map(|g| g.len()).sum();
    if total_rows == 0 {
        return Ok(row_groups.iter().map(|_| Vec::new()).collect());
    }
    let pb = persist_gib
        .checked_shl(30)
        .ok_or_else(|| anyhow!("phase1 persist_gib overflow"))?;
    let sb = step_gib
        .checked_shl(30)
        .ok_or_else(|| anyhow!("phase1 step_gib overflow"))?;
    let t0 = Instant::now();
    let mut dev = crate::vk::devtape::VkDevice::open_with(
        pb,
        sb,
        crate::vk::devtape::DeviceLifts::ALL_ON,
    )
    .map_err(|e| anyhow!("vk phase1 prefix device: {e}"))?;
    dev.record = true;
    let mut tape = Tape::new(dev);
    let loaded = super::inkling_adapt::load_inkling_for_recut(model_dir, true, &mut tape)?;
    eprintln!(
        "inkling_dual: phase1 MXFP4 trunk loaded on vk in {:.2}s; precomputing prefixes for {total_rows} rows (start_layer={start_layer}, K={loop_passes}, spill={})",
        t0.elapsed().as_secs_f64(),
        spill_run_dir.is_some(),
    );

    let t_pre = Instant::now();
    let mut cache: HashMap<Vec<u32>, PrefixEntry> = HashMap::new();
    let mut out_groups: Vec<Vec<PrefixEntry>> = Vec::with_capacity(row_groups.len());
    for group in row_groups {
        let mut g_out = Vec::with_capacity(group.len());
        for row in *group {
            let in_ids = &row.ids[..row.ids.len() - 1];
            if let Some(hit) = cache.get(in_ids) {
                g_out.push(hit.clone());
                continue;
            }
            let h_in = super::inkling_adapt::forward_embed(&loaded, in_ids, &mut tape)?;
            let (h, blocks) = loaded
                .tail
                .forward_prefix_to_boundary(&mut tape, &h_in, start_layer, loop_passes)
                .map_err(|e| anyhow!("vk prefix forward: {e}"))?;
            let pref = PrecomputedPrefix { h, blocks };
            let entry = match spill_run_dir {
                Some(dir) => {
                    let p = dir.join(format!("p_{:06}.pfx", cache.len()));
                    write_prefix_spill_file(&p, &pref)?;
                    drop(pref);
                    PrefixEntry::Spilled(p)
                }
                None => PrefixEntry::Ram(Arc::new(pref)),
            };
            cache.insert(in_ids.to_vec(), entry.clone());
            g_out.push(entry);
            let done = cache.len();
            if done % 20 == 0 || done == total_rows {
                eprintln!(
                    "inkling_dual: phase1 precomputed {done} unique prefixes ({:.2}s, {:.2}s/row)",
                    t_pre.elapsed().as_secs_f64(),
                    t_pre.elapsed().as_secs_f64() / done as f64
                );
            }
        }
        out_groups.push(g_out);
    }
    eprintln!(
        "inkling_dual: phase1 done ({} unique prefixes in {:.2}s); releasing MXFP4 trunk",
        cache.len(),
        t_pre.elapsed().as_secs_f64()
    );
    Ok(out_groups)
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct InklingDualEvalReport {
    pub branch: String,
    pub k_layers: usize,
    pub loop_passes: usize,
    pub rows_evaluated: usize,
    pub total_target_tokens: usize,
    pub mean_nll: f64,
    pub ppl: f64,
    /// Mean `P(<|content_thinking|> | prompt)` at the first assistant turn position (`pos = row.lo - 1`),
    /// populated when `<|content_thinking|>` is present in the tokenizer.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub mean_think_prob: Option<f64>,
}

/// Evaluate held-out Track R or Track D rows on a specific `FinalBranch` of an `InklingDualFinalBody`.
pub fn eval_inkling_dual_rows<D: Device + 'static>(
    tape: &mut Tape<D>,
    dual: &InklingDualFinalBody,
    rows: &[TokenizedRow],
    branch: FinalBranch,
    loop_passes: usize,
) -> Result<InklingDualEvalReport> {
    eval_inkling_dual_rows_with_prefixes(tape, dual, rows, None, branch, loop_passes, None)
}

/// Evaluate held-out rows on a specific `FinalBranch`, optionally reusing precomputed shared-trunk
/// prefixes and measuring first-token `P(<|content_thinking|> | prompt)` at `pos = row.lo - 1`.
#[allow(clippy::too_many_arguments)]
pub fn eval_inkling_dual_rows_with_prefixes<D: Device + 'static>(
    tape: &mut Tape<D>,
    dual: &InklingDualFinalBody,
    rows: &[TokenizedRow],
    prefixes: Option<&[Arc<PrecomputedPrefix>]>,
    branch: FinalBranch,
    loop_passes: usize,
    think_token_id: Option<u32>,
) -> Result<InklingDualEvalReport> {
    let entries: Option<Vec<PrefixEntry>> =
        prefixes.map(|ps| ps.iter().map(|p| PrefixEntry::Ram(Arc::clone(p))).collect());
    eval_inkling_dual_rows_with_entries(
        tape,
        dual,
        rows,
        entries.as_deref(),
        branch,
        loop_passes,
        think_token_id,
    )
}

/// Evaluate held-out rows on a specific `FinalBranch`, optionally reusing in-RAM or NVMe-spilled
/// `PrefixEntry` handles.
#[allow(clippy::too_many_arguments)]
pub fn eval_inkling_dual_rows_with_entries<D: Device + 'static>(
    tape: &mut Tape<D>,
    dual: &InklingDualFinalBody,
    rows: &[TokenizedRow],
    prefixes: Option<&[PrefixEntry]>,
    branch: FinalBranch,
    loop_passes: usize,
    think_token_id: Option<u32>,
) -> Result<InklingDualEvalReport> {
    if rows.is_empty() {
        bail!("eval_inkling_dual_rows: rows must be non-empty");
    }
    if loop_passes == 0 {
        bail!("eval_inkling_dual_rows: loop_passes must be >= 1");
    }
    if let Some(ps) = prefixes {
        if ps.len() != rows.len() {
            bail!(
                "eval_inkling_dual_rows: prefixes len ({}) != rows len ({})",
                ps.len(),
                rows.len()
            );
        }
    }
    let h_dim = dual.trunk.cfg.hidden_size;
    let vocab = dual.trunk.cfg.unpadded_vocab_size;
    let watch_think = think_token_id.filter(|&tid| (tid as usize) < vocab);
    let mut total_nll = 0.0f64;
    let mut total_toks = 0usize;
    let mut think_prob_sum = 0.0f64;

    for (i, row) in rows.iter().enumerate() {
        let lbl = format!("eval_rows[{i}]");
        row.validate(vocab, &lbl)?;
        let t_in = row.ids.len() - 1;
        let in_ids = &row.ids[..t_in];
        let shift_targets = &row.ids[1..];
        let step_res: Result<(f64, usize, f64)> = (|| {
            let (p_h, p_blocks) = {
                let resolved;
                let owned_pref;
                let (ph_f32, pblocks_f32): (&[f32], &[Vec<f32>]) = match prefixes {
                    Some(ps) => {
                        resolved = ps[i].resolve()?;
                        let p = resolved.as_ref();
                        (&p.h, &p.blocks)
                    }
                    None => {
                        owned_pref = dual.forward_shared_prefix(in_ids, loop_passes)?;
                        (&owned_pref.0, &owned_pref.1)
                    }
                };
                let want_len = t_in * h_dim;
                if ph_f32.len() != want_len {
                    bail!("eval prefix h len ({}) != {want_len}", ph_f32.len());
                }
                let p_h = tape
                    .leaf_f32(&uniq_name("eval_ph"), &[t_in, h_dim], ph_f32, Life::Step, false)
                    .map_err(|e| anyhow!("{e}"))?;
                let mut p_blocks = Vec::with_capacity(pblocks_f32.len());
                for (bi, b) in pblocks_f32.iter().enumerate() {
                    if b.len() != want_len {
                        bail!("eval prefix block[{bi}] len ({}) != {want_len}", b.len());
                    }
                    p_blocks.push(
                        tape.leaf_f32(&uniq_name("eval_pb"), &[t_in, h_dim], b, Life::Step, false)
                            .map_err(|e| anyhow!("{e}"))?,
                    );
                }
                (p_h, p_blocks)
            };
            let h_norm = dual.forward_branch(tape, &p_h, &p_blocks, branch, false)?;
            let turn_start = row.lo - 1;
            let turn_pos: Vec<u32> = (turn_start..t_in).map(|p| p as u32).collect();
            let turn_tgt: Vec<u32> = shift_targets[turn_start..t_in].to_vec();
            let n_turn = turn_tgt.len();
            let h_turn = tape
                .op(Op::GetRows { ids: Rc::from(turn_pos) }, &[&h_norm])
                .map_err(|e| anyhow!("{e}"))?;
            let cap = (dual.trunk.cfg.final_logit_softcapping > 0.0)
                .then_some(dual.trunk.cfg.final_logit_softcapping);
            let lp = tape
                .op(
                    Op::LeanHead {
                        targets: Rc::from(turn_tgt),
                        chunk: n_turn.clamp(1, 32),
                        cap,
                    },
                    &[&h_turn, &dual.exit.lm_head],
                )
                .map_err(|e| anyhow!("{e}"))?;
            let lpv = tape.read(&lp).map_err(|e| anyhow!("{e}"))?;
            let mut row_nll = 0.0f64;
            for &v in &lpv {
                row_nll -= v;
            }
            let think_p = if let Some(tid) = watch_think {
                let h_first = tape
                    .op(Op::GetRows { ids: Rc::from([turn_start as u32]) }, &[&h_norm])
                    .map_err(|e| anyhow!("{e}"))?;
                let lp_t = tape
                    .op(
                        Op::LeanHead {
                            targets: Rc::from([tid]),
                            chunk: 1,
                            cap,
                        },
                        &[&h_first, &dual.exit.lm_head],
                    )
                    .map_err(|e| anyhow!("{e}"))?;
                let lpt = tape.read(&lp_t).map_err(|e| anyhow!("{e}"))?;
                lpt[0].exp()
            } else {
                0.0
            };
            Ok((row_nll, n_turn, think_p))
        })();
        match step_res {
            Ok((row_nll, n_turn, think_p)) => {
                total_nll += row_nll;
                total_toks += n_turn;
                think_prob_sum += think_p;
                tape.end_step().map_err(|e| anyhow!("{e}"))?;
            }
            Err(e) => {
                let _ = tape.end_step();
                return Err(e);
            }
        }
    }

    let mean_nll = total_nll / total_toks.max(1) as f64;
    Ok(InklingDualEvalReport {
        branch: branch.as_str().to_string(),
        k_layers: dual.exit.k_layers,
        loop_passes,
        rows_evaluated: rows.len(),
        total_target_tokens: total_toks,
        mean_nll,
        ppl: mean_nll.exp(),
        mean_think_prob: watch_think.map(|_| think_prob_sum / rows.len() as f64),
    })
}

/// Estimate host RAM footprint (GiB) for an Inkling-2 body + dual-final tail branches from `config.json`.
pub fn estimate_inkling_cpu_gib(cfg: &InklingConfig, k_layers: usize, trainable: bool) -> f64 {
    const GIB: f64 = (1024u64 * 1024 * 1024) as f64;
    let h = cfg.hidden_size as f64;
    let vocab = cfg.unpadded_vocab_size as f64;
    let ne = cfg.n_routed_experts as f64;
    let inter = cfg.moe_intermediate_size as f64;
    // Trunk embed + lm_head (BF16 in Body) + F32 lm_head copy on Tape
    let shared_bytes = 2.0 * vocab * h * 2.0 + vocab * h * 4.0;
    let mut layer_bytes = 0.0f64;
    for il in 0..cfg.num_hidden_layers {
        let (nq, nkv, hd) = cfg.attn_shape(il);
        let qkvo = ((nq + 2 * nkv + nq) * hd) as f64 * h * 2.0; // BF16 attn projections
        let experts = ne * (3.0 * inter * h) * 2.0; // BF16 gate_up + down
        layer_bytes += qkvo + experts;
    }
    // 2 disjoint F32 tail branches (attn + router + norms) plus AdamW m+v+acc when trainable
    let tail_mult = if trainable { 4.0 } else { 1.0 };
    let tail_attn_approx = (2 * k_layers) as f64 * (4.0 * h * h * 4.0) * tail_mult;
    (shared_bytes + layer_bytes + tail_attn_approx) / GIB
}

/// Count `(unique_rows, total_unique_tokens)` over deduplicated `in_ids = &row.ids[..len - 1]`
/// across all `row_groups`.
pub fn dedup_prefix_tokens(row_groups: &[&[TokenizedRow]]) -> (usize, usize) {
    let mut seen: HashSet<&[u32]> = HashSet::new();
    let mut toks = 0usize;
    for group in row_groups {
        for row in *group {
            let in_ids = &row.ids[..row.ids.len().saturating_sub(1)];
            if seen.insert(in_ids) {
                toks = toks.saturating_add(in_ids.len());
            }
        }
    }
    (seen.len(), toks)
}

/// Exact host RAM (GiB) required to hold deduplicated F32 `PrecomputedPrefix` states `(h, blocks)`
/// across `row_groups`.
pub fn estimate_prefix_cache_gib(
    cfg: &InklingConfig,
    k_layers: usize,
    row_groups: &[&[TokenizedRow]],
) -> f64 {
    const GIB: f64 = (1024u64 * 1024 * 1024) as f64;
    let (_, unique_toks) = dedup_prefix_tokens(row_groups);
    let h = cfg.hidden_size as f64;
    let start_layer = cfg.num_hidden_layers.saturating_sub(k_layers);
    let n_blocks = start_layer.div_ceil(cfg.n_layers_per_attn_res_block.max(1)) + 1;
    (unique_toks as f64) * (n_blocks as f64) * h * 4.0 / GIB
}

/// Host RAM (GiB) for the tail-only `Body` (`k` layers' experts + dense non-experts + branch opts),
/// excluding cached prefix tensors.
pub fn estimate_inkling_tail_only_cpu_gib(
    cfg: &InklingConfig,
    k_layers: usize,
    trainable: bool,
) -> f64 {
    const GIB: f64 = (1024u64 * 1024 * 1024) as f64;
    let h = cfg.hidden_size as f64;
    let vocab = cfg.unpadded_vocab_size as f64;
    let ne = cfg.n_routed_experts as f64;
    let inter = cfg.moe_intermediate_size as f64;
    let shared_bytes = 2.0 * vocab * h * 2.0;
    let mut dense_bytes = 0.0f64;
    for il in 0..cfg.num_hidden_layers {
        let (nq, nkv, hd) = cfg.attn_shape(il);
        dense_bytes += ((nq + 2 * nkv + nq) * hd) as f64 * h * 2.0;
    }
    let tail_experts = (k_layers as f64) * ne * (3.0 * inter * h) * 2.0;
    let tail_mult = if trainable { 3.0 } else { 0.5 };
    let opt_bytes = (2 * k_layers) as f64 * (4.0 * h * h * 4.0) * tail_mult;
    (shared_bytes + dense_bytes + tail_experts + opt_bytes) / GIB
}

/// Estimate bounded host RAM footprint (GiB) for the 2-phase Vulkan path:
/// tail-only `Body` (`k` layers' experts + dense non-experts) + cached F32 prefix states.
pub fn estimate_inkling_tail_cpu_gib(
    cfg: &InklingConfig,
    k_layers: usize,
    trainable: bool,
    n_prefix_rows: usize,
    max_seq: usize,
) -> f64 {
    const GIB: f64 = (1024u64 * 1024 * 1024) as f64;
    let base = estimate_inkling_tail_only_cpu_gib(cfg, k_layers, trainable);
    let h = cfg.hidden_size as f64;
    let start_layer = cfg.num_hidden_layers.saturating_sub(k_layers);
    let n_blocks = start_layer.div_ceil(cfg.n_layers_per_attn_res_block.max(1)) + 1;
    let prefix_gib = (n_prefix_rows as f64) * (n_blocks as f64) * (max_seq as f64) * h * 4.0 / GIB;
    base + prefix_gib
}

/// Compute combined host-RAM need (GiB) for Phase 1 (`persist + phase1_step + prefix_cache`) and
/// Phase 2 (`persist + phase2_step + tail_body + prefix_cache`). On UMA (`is_uma == true`), Vulkan
/// GTT arenas share system RAM directly so both GPU arenas and host allocations are summed.
pub fn two_phase_host_ram_need_gib(
    is_uma: bool,
    persist_gib: u64,
    phase1_step_gib: u64,
    phase2_step_gib: u64,
    tail_cpu_gib: f64,
    prefix_gib: f64,
) -> (f64, f64) {
    if is_uma {
        let p1 = (persist_gib + phase1_step_gib) as f64 + prefix_gib + 2.0;
        let p2 = (persist_gib + phase2_step_gib) as f64 + tail_cpu_gib + prefix_gib;
        (p1, p2)
    } else {
        let p1 = prefix_gib + 4.0;
        let p2 = tail_cpu_gib + prefix_gib;
        (p1, p2)
    }
}

/// Exact host RAM (GiB) required for a single longest-row `PrecomputedPrefix` in flight
/// when prefixes are spilled to NVMe (`--prefix-spill-dir`).
pub fn estimate_single_prefix_gib(
    cfg: &InklingConfig,
    k_layers: usize,
    row_groups: &[&[TokenizedRow]],
) -> f64 {
    const GIB: f64 = (1024u64 * 1024 * 1024) as f64;
    let max_toks = row_groups
        .iter()
        .flat_map(|g| g.iter())
        .map(|r| r.ids.len().saturating_sub(1))
        .max()
        .unwrap_or(0);
    let h = cfg.hidden_size as f64;
    let start_layer = cfg.num_hidden_layers.saturating_sub(k_layers);
    let n_blocks = start_layer.div_ceil(cfg.n_layers_per_attn_res_block.max(1)) + 1;
    (max_toks as f64) * (n_blocks as f64) * h * 4.0 / GIB
}

/// Fail-closed pre-flight check covering BOTH Vulkan GTT/VRAM headroom AND combined host RAM
/// (including deduplicated `PrecomputedPrefix` cache + tail-only `Body` + UMA GTT arenas).
/// When `spill_dir` is `Some`, prefixes live on disk (`< 0.1 GiB` host RAM in flight) and
/// free disk space on `spill_dir` is strictly verified against `prefix_gib + 2 GiB`.
#[allow(clippy::too_many_arguments)]
fn preflight_vk_two_phase(
    tag: &str,
    cfg: &InklingConfig,
    k_layers: usize,
    trainable: bool,
    row_groups: &[&[TokenizedRow]],
    persist_gib: u64,
    phase1_step_gib: u64,
    phase2_step_gib: u64,
    spill_dir: Option<&Path>,
) -> Result<()> {
    let rep1 = super::sit::preflight_memory_guard(
        &format!("{tag}:phase1-vk"),
        persist_gib,
        phase1_step_gib,
        true,
        0.0,
    )?;
    let _rep2 = super::sit::preflight_memory_guard(
        &format!("{tag}:phase2-vk"),
        persist_gib,
        phase2_step_gib,
        true,
        0.0,
    )?;
    let prefix_gib = estimate_prefix_cache_gib(cfg, k_layers, row_groups);
    let ram_prefix_gib = if let Some(sdir) = spill_dir {
        if let Some(avail_bytes) = available_disk_bytes(sdir) {
            const GIB: f64 = (1024u64 * 1024 * 1024) as f64;
            let avail_gib = avail_bytes as f64 / GIB;
            let floor = prefix_gib + PREFLIGHT_SPILL_DISK_MARGIN_GIB;
            if avail_gib < floor {
                bail!(
                    "{tag}: REFUSED by pre-flight spill disk guard: {} has {avail_gib:.2} GiB free < required {prefix_gib:.2} GiB + {PREFLIGHT_SPILL_DISK_MARGIN_GIB:.1} GiB margin = {floor:.2} GiB",
                    sdir.display()
                );
            }
        }
        estimate_single_prefix_gib(cfg, k_layers, row_groups)
    } else {
        prefix_gib
    };
    let tail_cpu_gib = estimate_inkling_tail_only_cpu_gib(cfg, k_layers, trainable);
    let (p1_host, p2_host) = two_phase_host_ram_need_gib(
        rep1.is_uma,
        persist_gib,
        phase1_step_gib,
        phase2_step_gib,
        tail_cpu_gib,
        ram_prefix_gib,
    );
    super::sit::preflight_memory_guard(
        &format!("{tag}:phase1-host"),
        0,
        0,
        false,
        p1_host,
    )?;
    super::sit::preflight_memory_guard(
        &format!("{tag}:phase2-host"),
        0,
        0,
        false,
        p2_host,
    )?;
    Ok(())
}

fn read_inkling_config_preflight(model_dir: &Path) -> Result<InklingConfig> {
    let cfg_path = model_dir.join("config.json");
    let raw = fs::read_to_string(&cfg_path)
        .with_context(|| format!("read {}", cfg_path.display()))?;
    InklingConfig::from_json(&raw).map_err(|e| anyhow!("parse {}: {e}", cfg_path.display()))
}

fn load_optional_tokenizer(model_dir: &Path) -> Result<Option<Tokenizer>> {
    let tok_path = model_dir.join("tokenizer.json");
    if tok_path.is_file() {
        Ok(Some(
            Tokenizer::from_file(&tok_path)
                .map_err(|e| anyhow!("load {}: {e}", tok_path.display()))?,
        ))
    } else {
        Ok(None)
    }
}

/// CLI entrypoint for `incubator small-inkling-dual-sit`.
#[allow(clippy::too_many_arguments)]
pub fn run_small_inkling_dual_sit_cli(
    model_dir: &Path,
    forms_json: Option<&Path>,
    form: Option<&str>,
    track_r: Option<&Path>,
    track_d: Option<&Path>,
    out_dir: &Path,
    cfg: &InklingDualSitConfig,
    device: &str,
    persist_gib: u64,
    step_gib: u64,
    prefix_spill_dir: Option<&Path>,
    keep_prefix_spill: bool,
) -> Result<InklingDualSitSummary> {
    if track_r.is_none() && track_d.is_none() {
        bail!("at least one of --track-r or --track-d is required");
    }
    if keep_prefix_spill && prefix_spill_dir.is_none() {
        bail!("--keep-prefix-spill requires --prefix-spill-dir");
    }
    let is_vk = match device {
        "cpu" => false,
        "vk" => {
            if persist_gib == 0 || step_gib == 0 {
                bail!("--persist-gib ({persist_gib}) and --step-gib ({step_gib}) must be >= 1");
            }
            true
        }
        other => bail!("unsupported device {other:?}; expected cpu or vk"),
    };
    if prefix_spill_dir.is_some() && !is_vk {
        bail!("--prefix-spill-dir requires --device vk");
    }
    let pre_cfg = read_inkling_config_preflight(model_dir)?;
    cfg.validate(&pre_cfg)?;
    let freeze_r = cfg.reasoning_frozen();
    let freeze_d = cfg.deterministic_frozen();
    if freeze_r && track_d.is_none() {
        bail!("--freeze-reasoning / --lr-reasoning 0 requires --track-d");
    }
    if freeze_d && track_r.is_none() {
        bail!("--lr-deterministic 0 requires --track-r");
    }
    let tok = load_optional_tokenizer(model_dir)?;
    let vocab = pre_cfg.unpadded_vocab_size;
    let r_rows = if freeze_r {
        if track_r.is_some() {
            eprintln!("small-inkling-dual-sit: Final 1 (reasoning) frozen (lr_reasoning=0); skipping Track R load, Phase 1 prefix precompute, and Phase 2 optimizer");
        }
        Vec::new()
    } else {
        match track_r {
            Some(p) => load_inkling_dual_rows(p, FinalBranch::Reasoning, tok.as_ref(), cfg.max_seq, vocab)?,
            None => Vec::new(),
        }
    };
    let d_rows = if freeze_d {
        if track_d.is_some() {
            eprintln!("small-inkling-dual-sit: Final 2 (deterministic) frozen (lr_deterministic=0); skipping Track D load, Phase 1 prefix precompute, and Phase 2 optimizer");
        }
        Vec::new()
    } else {
        match track_d {
            Some(p) => load_inkling_dual_rows(p, FinalBranch::Deterministic, tok.as_ref(), cfg.max_seq, vocab)?,
            None => Vec::new(),
        }
    };

    if is_vk {
        let start_layer = pre_cfg.num_hidden_layers - cfg.k_layers;
        let r_target = if r_rows.is_empty() {
            0
        } else if cfg.total_steps > 0 {
            cfg.total_steps
        } else {
            r_rows.len().div_ceil(cfg.grad_accum) as u64
        };
        let d_target = if d_rows.is_empty() {
            0
        } else if cfg.total_steps > 0 {
            cfg.total_steps
        } else {
            d_rows.len().div_ceil(cfg.grad_accum) as u64
        };
        let r_unique = (r_target.saturating_mul(cfg.grad_accum as u64) as usize).min(r_rows.len());
        let d_unique = (d_target.saturating_mul(cfg.grad_accum as u64) as usize).min(d_rows.len());
        let r_active = &r_rows[..r_unique];
        let d_active = &d_rows[..d_unique];

        let phase1_step_gib = step_gib.min(6).max(2);
        let spill_guard = match prefix_spill_dir {
            Some(dir) => Some(SpillRunGuard::create(dir, model_dir, Some(out_dir), keep_prefix_spill)?),
            None => None,
        };
        preflight_vk_two_phase(
            "small-inkling-dual-sit",
            &pre_cfg,
            cfg.k_layers,
            true,
            &[r_active, d_active],
            persist_gib,
            phase1_step_gib,
            step_gib,
            spill_guard.as_ref().map(SpillRunGuard::path),
        )?;

        let mut pref_groups = precompute_vk_prefixes(
            model_dir,
            forms_json,
            form,
            &[r_active, d_active],
            start_layer,
            cfg.loop_passes,
            persist_gib,
            phase1_step_gib,
            spill_guard.as_ref().map(SpillRunGuard::path),
        )?;
        let d_prefs = pref_groups.pop().unwrap_or_default();
        let r_prefs = pref_groups.pop().unwrap_or_default();

        let body = open_inkling_tail_only_body(model_dir, forms_json, form, start_layer)?;
        cfg.validate(&body.cfg)?;
        let pb = persist_gib
            .checked_shl(30)
            .ok_or_else(|| anyhow!("persist_gib overflow"))?;
        let sb = step_gib
            .checked_shl(30)
            .ok_or_else(|| anyhow!("step_gib overflow"))?;
        let mut dev = crate::vk::devtape::VkDevice::open_with(
            pb,
            sb,
            crate::vk::devtape::DeviceLifts::ALL_ON,
        )
        .map_err(|e| anyhow!("vk phase2 tail device: {e}"))?;
        dev.record = true;
        let mut tape = Tape::new(dev);
        let dual = InklingDualFinalBody::from_body(&mut tape, body, cfg.k_layers, true)?;
        let summary = run_inkling_dual_sit_with_entries(
            &mut tape,
            &dual,
            r_active,
            d_active,
            Some(&r_prefs),
            Some(&d_prefs),
            cfg,
            Some(out_dir),
        )?;
        drop(spill_guard);
        Ok(summary)
    } else {
        let cpu_est = estimate_inkling_cpu_gib(&pre_cfg, cfg.k_layers, true);
        super::sit::preflight_memory_guard("small-inkling-dual-sit", persist_gib, step_gib, false, cpu_est)?;
        let body = open_inkling_body(model_dir, forms_json, form)?;
        cfg.validate(&body.cfg)?;
        let mut tape = Tape::new(CpuDevice::<f32>::new());
        let dual = InklingDualFinalBody::from_body(&mut tape, body, cfg.k_layers, true)?;
        run_inkling_dual_sit(&mut tape, &dual, &r_rows, &d_rows, cfg, Some(out_dir))
    }
}

/// CLI entrypoint for `incubator small-inkling-eval`.
#[allow(clippy::too_many_arguments)]
pub fn run_small_inkling_eval_cli(
    model_dir: &Path,
    forms_json: Option<&Path>,
    form: Option<&str>,
    dual_ckpt: Option<&Path>,
    board: &Path,
    branch: FinalBranch,
    k_layers: usize,
    loop_passes: usize,
    max_seq: usize,
    device: &str,
    persist_gib: u64,
    step_gib: u64,
    prefix_spill_dir: Option<&Path>,
    keep_prefix_spill: bool,
) -> Result<InklingDualEvalReport> {
    if loop_passes == 0 {
        bail!("small-inkling-eval: --loop-passes must be >= 1, got 0");
    }
    if keep_prefix_spill && prefix_spill_dir.is_none() {
        bail!("--keep-prefix-spill requires --prefix-spill-dir");
    }
    let is_vk = match device {
        "cpu" => false,
        "vk" => {
            if persist_gib == 0 || step_gib == 0 {
                bail!("--persist-gib ({persist_gib}) and --step-gib ({step_gib}) must be >= 1");
            }
            true
        }
        other => bail!("unsupported device {other:?}; expected cpu or vk"),
    };
    if prefix_spill_dir.is_some() && !is_vk {
        bail!("--prefix-spill-dir requires --device vk");
    }
    let pre_cfg = read_inkling_config_preflight(model_dir)?;
    if !(1..=2).contains(&k_layers) || k_layers >= pre_cfg.num_hidden_layers {
        bail!(
            "small-inkling-eval: k_layers ({k_layers}) must be 1 or 2 and < num_hidden_layers ({})",
            pre_cfg.num_hidden_layers
        );
    }
    let start_layer = pre_cfg.num_hidden_layers - k_layers;
    if start_layer < pre_cfg.loop_layer_index_end {
        bail!(
            "small-inkling-eval: start_layer ({start_layer}) must be >= loop_layer_index_end ({})",
            pre_cfg.loop_layer_index_end
        );
    }
    let tok = load_optional_tokenizer(model_dir)?;
    let think_id = tok.as_ref().and_then(|t| t.token_to_id("<|content_thinking|>"));
    let rows = load_inkling_dual_rows(
        board,
        branch,
        tok.as_ref(),
        max_seq,
        pre_cfg.unpadded_vocab_size,
    )?;

    if is_vk {
        let phase1_step_gib = step_gib.min(6).max(2);
        let spill_guard = match prefix_spill_dir {
            Some(dir) => Some(SpillRunGuard::create(dir, model_dir, None, keep_prefix_spill)?),
            None => None,
        };
        preflight_vk_two_phase(
            "small-inkling-eval",
            &pre_cfg,
            k_layers,
            false,
            &[&rows],
            persist_gib,
            phase1_step_gib,
            step_gib,
            spill_guard.as_ref().map(SpillRunGuard::path),
        )?;

        let mut pref_groups = precompute_vk_prefixes(
            model_dir,
            forms_json,
            form,
            &[&rows],
            start_layer,
            loop_passes,
            persist_gib,
            phase1_step_gib,
            spill_guard.as_ref().map(SpillRunGuard::path),
        )?;
        let prefs = pref_groups.pop().unwrap_or_default();

        let body = open_inkling_tail_only_body(model_dir, forms_json, form, start_layer)?;
        let pb = persist_gib
            .checked_shl(30)
            .ok_or_else(|| anyhow!("persist_gib overflow"))?;
        let sb = step_gib
            .checked_shl(30)
            .ok_or_else(|| anyhow!("step_gib overflow"))?;
        let mut dev = crate::vk::devtape::VkDevice::open_with(
            pb,
            sb,
            crate::vk::devtape::DeviceLifts::ALL_ON,
        )
        .map_err(|e| anyhow!("vk phase2 eval device: {e}"))?;
        dev.record = true;
        let mut tape = Tape::new(dev);
        let dual = InklingDualFinalBody::from_body(&mut tape, body, k_layers, false)?;
        if let Some(p) = dual_ckpt {
            load_inkling_dual_safetensors(&mut tape, &dual.exit, p)?;
        }
        let rep = eval_inkling_dual_rows_with_entries(
            &mut tape,
            &dual,
            &rows,
            Some(&prefs),
            branch,
            loop_passes,
            think_id,
        )?;
        drop(spill_guard);
        Ok(rep)
    } else {
        let cpu_est = estimate_inkling_cpu_gib(&pre_cfg, k_layers, false);
        super::sit::preflight_memory_guard("small-inkling-eval", persist_gib, step_gib, false, cpu_est)?;
        let body = open_inkling_body(model_dir, forms_json, form)?;
        let mut tape = Tape::new(CpuDevice::<f32>::new());
        let dual = InklingDualFinalBody::from_body(&mut tape, body, k_layers, false)?;
        if let Some(p) = dual_ckpt {
            load_inkling_dual_safetensors(&mut tape, &dual.exit, p)?;
        }
        eval_inkling_dual_rows_with_prefixes(
            &mut tape,
            &dual,
            &rows,
            None,
            branch,
            loop_passes,
            think_id,
        )
    }
}

// ---------------------------------------------------------------------------
// Synthetic Tiny Inkling Body Builder & End-to-End Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
pub(crate) mod tests {
    use std::collections::{BTreeMap, HashSet};
    use std::io::{Read, Write};
    use std::net::{SocketAddr, TcpStream};
    use std::time::Duration;

    use rand_chacha::rand_core::{Rng, SeedableRng};
    use rand_chacha::ChaCha20Rng;
    use serde_json::{json, Value};

    use super::*;
    use crate::inkling2::body::Gates;
    use crate::nano::infer::serve::ServeConfig;
    use crate::small::chord::{ChordGateConfig, NanoModeSignals, SmallChord};
    use crate::small::config::FinalMode;
    use crate::small::graph::CriticSignals;
    use crate::small::serve::{
        spawn_small_server, ChatMessage, SmallBackend, SmallChatTurnOutput, SmallDecideEval,
        SmallDecideRequest, SmallHealthInfo, SmallModeProbe,
    };

    /// Tiny synthetic Inkling-2 config: L=6, loop 2..4 x 3, attn_res block=2, H=32, E=4, top_k=2,
    /// alternating sliding (0,1,2,3,4) + full (5) so k=1 has 1 full layer and k=2 has 1 sliding + 1 full layer!
    fn tiny_inkling_cfg() -> InklingConfig {
        InklingConfig {
            vocab_size: 48,
            unpadded_vocab_size: 48,
            hidden_size: 32,
            num_hidden_layers: 6,
            num_attention_heads: 4,
            num_key_value_heads: 2,
            head_dim: 8,
            swa_num_attention_heads: 4,
            swa_num_key_value_heads: 2,
            swa_head_dim: 8,
            sliding_window_size: 4,
            d_rel: 4,
            rel_extent: 8,
            log_scaling_n_floor: 4,
            log_scaling_alpha: 0.15,
            sliding: vec![true, false, true, false, true, false],
            rms_norm_eps: 1e-6,
            conv_kernel_size: 3,
            moe_intermediate_size: 16,
            n_routed_experts: 4,
            num_experts_per_tok: 2,
            route_scale: 2.0,
            qk_l2_clip_threshold: 8.0,
            rel_l2_clip_threshold: 4.0,
            n_layers_per_attn_res_block: 2,
            mlp_gate_softcap: 4.0,
            mlp_up_softcap: 25.0,
            final_logit_softcapping: 30.0,
            loop_layer_index_start: 2,
            loop_layer_index_end: 4,
            loop_num_passes: 3,
            loop_gate_rank: 8,
            eos_token_id: None,
        }
    }

    fn rf32(rng: &mut ChaCha20Rng, shape: Vec<usize>, scale: f32) -> W {
        let n: usize = shape.iter().product();
        let v: Vec<f32> = (0..n)
            .map(|_| {
                let u = ((rng.next_u64() >> 11) as f64) / ((1u64 << 53) as f64);
                ((u * 2.0 - 1.0) as f32) * scale
            })
            .collect();
        Arc::new(HeldTensor::f32(shape, v))
    }

    fn ones_f32(shape: Vec<usize>) -> W {
        let n: usize = shape.iter().product();
        Arc::new(HeldTensor::f32(shape, vec![1.0f32; n]))
    }

    pub(crate) fn synthetic_tiny_inkling(cfg: &InklingConfig, seed: u64) -> Body {
        let mut rng = ChaCha20Rng::seed_from_u64(seed);
        let (h, v, k, e, inter, r) = (
            cfg.hidden_size,
            cfg.unpadded_vocab_size,
            cfg.conv_kernel_size,
            cfg.n_routed_experts,
            cfg.moe_intermediate_size,
            cfg.loop_gate_rank,
        );
        let sc = 0.25 / (h as f32).sqrt();
        let embed = rf32(&mut rng, vec![cfg.vocab_size, h], 0.3);
        let embed_norm = ones_f32(vec![h]);
        let norm = ones_f32(vec![h]);
        let lm_head = rf32(&mut rng, vec![v, h], sc);
        let final_query = rf32(&mut rng, vec![h], 0.1);
        let message_query = rf32(&mut rng, vec![cfg.num_loop_layers(), 4, h], 0.1);

        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for l in 0..cfg.num_hidden_layers {
            let sliding = cfg.sliding[l];
            let looped = cfg.is_looped(l);
            let (nh, nkv, hd) = cfg.attn_shape(l);
            let ext = cfg.rel_extent_of(l);
            let kvw = nkv * hd;
            let mk_sconv = |rng: &mut ChaCha20Rng| {
                if sliding {
                    Sconv::Static(rf32(rng, vec![kvw, 1, k], 0.15))
                } else {
                    Sconv::Dynamic {
                        static_w: rf32(rng, vec![k, kvw], 0.15),
                        proj: rf32(rng, vec![nkv * k, h], 0.1),
                    }
                }
            };
            let k_sconv = mk_sconv(&mut rng);
            let v_sconv = mk_sconv(&mut rng);
            let attn = Attn {
                wq: rf32(&mut rng, vec![nh * hd, h], sc),
                q_scale: ones_f32(vec![nh, hd]),
                wk: rf32(&mut rng, vec![kvw, h], sc),
                wv: rf32(&mut rng, vec![kvw, h], sc),
                k_sconv,
                v_sconv,
                wr: rf32(&mut rng, vec![nh * cfg.d_rel, h], sc),
                rel_scale: ones_f32(vec![nh, cfg.d_rel]),
                rel_proj: rf32(&mut rng, vec![cfg.d_rel, ext], 0.15),
                wo: rf32(&mut rng, vec![h, nh * hd], sc),
                gate: rf32(&mut rng, vec![nh * hd, h], sc),
                sink: rf32(&mut rng, vec![nh, h], 0.1),
            };
            let attention_query = if l == 0 {
                None
            } else if sliding {
                Some(rf32(&mut rng, vec![h], 0.1))
            } else {
                Some(rf32(&mut rng, vec![3, h], 0.1))
            };
            let in_norm = if sliding {
                InNorm::One(ones_f32(vec![h]))
            } else {
                InNorm::Three(ones_f32(vec![h]), ones_f32(vec![h]), ones_f32(vec![h]))
            };
            let gates = if looped {
                let mk_gate = |rng: &mut ChaCha20Rng| Gate {
                    down: rf32(rng, vec![r, 2 * h], 0.1),
                    forget: rf32(rng, vec![h, r], 0.1),
                    message: rf32(rng, vec![h, r], 0.1),
                };
                Some(Gates {
                    q: mk_gate(&mut rng),
                    k: mk_gate(&mut rng),
                    v: mk_gate(&mut rng),
                    mlp: mk_gate(&mut rng),
                })
            } else {
                None
            };
            layers.push(Layer {
                idx: l,
                sliding,
                looped,
                boundary: cfg.is_boundary(l),
                attention_query,
                mlp_query: rf32(&mut rng, vec![h], 0.1),
                in_norm,
                post_attn_norm: ones_f32(vec![h]),
                attn,
                post_attn_conv: rf32(&mut rng, vec![h, 1, k], 0.15),
                post_mlp_conv: rf32(&mut rng, vec![h, 1, k], 0.15),
                router: rf32(&mut rng, vec![e, h], sc),
                router_bias: rf32(&mut rng, vec![e], 0.05),
                gate_up: rf32(&mut rng, vec![e, 2 * inter, h], sc),
                down: rf32(&mut rng, vec![e, h, inter], sc),
                gates,
            });
        }

        Body {
            cfg: cfg.clone(),
            form: "tiny-inkling-synthetic".to_string(),
            registry: BTreeMap::new(),
            not_worn: Vec::new(),
            restored_f32: Vec::new(),
            embed,
            embed_norm,
            norm,
            lm_head,
            final_query,
            message_query,
            layers,
        }
    }

    fn snapshot_branch_bits<D: Device + 'static>(
        tape: &Tape<D>,
        exit: &InklingDualExit,
        branch: FinalBranch,
    ) -> Vec<Vec<u64>> {
        exit.branch_params(branch)
            .into_iter()
            .map(|t| tape.read(t).unwrap().into_iter().map(f64::to_bits).collect())
            .collect()
    }

    fn token_prob_at<D: Device + 'static>(
        tape: &mut Tape<D>,
        dual: &InklingDualFinalBody,
        branch: FinalBranch,
        in_ids: &[u32],
        pos: usize,
        watch_ids: &[u32],
        loop_passes: usize,
    ) -> f64 {
        let h_dim = dual.trunk.cfg.hidden_size;
        let vocab = dual.trunk.cfg.unpadded_vocab_size;
        let (ph, pb) = dual.forward_shared_prefix(in_ids, loop_passes).unwrap();
        let ph_f64: Vec<f64> = ph.into_iter().map(|v| v as f64).collect();
        let p_h = tape.input(&uniq_name("tp_h"), &[in_ids.len(), h_dim], DType::F32, &ph_f64).unwrap();
        let mut p_b = Vec::with_capacity(pb.len());
        for b in pb {
            let bf64: Vec<f64> = b.into_iter().map(|v| v as f64).collect();
            p_b.push(tape.input(&uniq_name("tp_b"), &[in_ids.len(), h_dim], DType::F32, &bf64).unwrap());
        }
        let zt = dual.forward_branch_logits(tape, &p_h, &p_b, branch, false).unwrap();
        let z = tape.read(&zt).unwrap();
        tape.end_step().unwrap();
        let row = &z[pos * vocab..(pos + 1) * vocab];
        let mx = row.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let exps: Vec<f64> = row.iter().map(|&v| (v - mx).exp()).collect();
        let denom: f64 = exps.iter().sum();
        watch_ids.iter().map(|&vid| exps[vid as usize] / denom).sum()
    }

    fn prime_think_lm_head<D: Device + 'static>(
        tape: &mut Tape<D>,
        dual: &InklingDualFinalBody,
        in_ids: &[u32],
        pos: usize,
        think_id: u32,
        loop_passes: usize,
    ) {
        let h_dim = dual.trunk.cfg.hidden_size;
        let (ph, pb) = dual.forward_shared_prefix(in_ids, loop_passes).unwrap();
        let ph_f64: Vec<f64> = ph.into_iter().map(|v| v as f64).collect();
        let p_h = tape.input(&uniq_name("pr_h"), &[in_ids.len(), h_dim], DType::F32, &ph_f64).unwrap();
        let mut p_b = Vec::with_capacity(pb.len());
        for b in pb {
            let bf64: Vec<f64> = b.into_iter().map(|v| v as f64).collect();
            p_b.push(tape.input(&uniq_name("pr_b"), &[in_ids.len(), h_dim], DType::F32, &bf64).unwrap());
        }
        let hn = dual.forward_branch(tape, &p_h, &p_b, FinalBranch::Deterministic, false).unwrap();
        let hv = tape.read(&hn).unwrap();
        let mut lm = tape.read(&dual.exit.lm_head).unwrap();
        let row = &mut lm[think_id as usize * h_dim..(think_id as usize + 1) * h_dim];
        for d in 0..h_dim {
            row[d] += 0.85 * hv[pos * h_dim + d];
        }
        tape.dev.upload(&dual.exit.lm_head, &lm).unwrap();
        tape.end_step().unwrap();
    }

    #[test]
    fn inkling_dual_step0_bit_identical_kv_parity_and_inactive_branch_zero_grad() {
        let cfg = tiny_inkling_cfg();
        let body = synthetic_tiny_inkling(&cfg, 2026);
        let ids: Vec<u32> = vec![3, 11, 7, 19, 25, 2, 14, 9, 21, 5];

        // 1. Verify incremental KV + sconv + attn_res + loop engine matches Body::walk::<f32> bit-tightly
        //    across BOTH K=1 and K=3 and BOTH k_layers=1 and k_layers=2!
        for k_layers in [1usize, 2usize] {
            let tails = InklingDualTailSnapshot::from_body(&body, k_layers).unwrap();
            for loop_passes in [1usize, 3usize] {
                let mut ref_body = body.clone();
                ref_body.cfg.loop_num_passes = loop_passes;
                let walk = ref_body.walk::<f32>(&ids, None).unwrap();
                let ref_logits = ref_body.logits(&walk.hidden, walk.t);
                let ref_last = &ref_logits[(ids.len() - 1) * cfg.unpadded_vocab_size..];

                // Prefill 4 + decode 6 incrementally
                let mut pv = prefix_visits_template(&body, tails.start_layer, loop_passes);
                let mut tv = tail_visits_template(&body, tails.start_layer);
                let (ph, pb) = forward_inkling_prefix_kv(&body, tails.start_layer, loop_passes, &ids[..4], 0, &mut pv).unwrap();
                let mut kv_last = forward_inkling_tail_kv(&body, tails.tail_for(FinalBranch::Reasoning), &ph, &pb, 4, 0, &mut tv).unwrap();
                for (step, &tok) in ids[4..].iter().enumerate() {
                    let pos = 4 + step;
                    let (dh, db) = forward_inkling_prefix_kv(&body, tails.start_layer, loop_passes, &[tok], pos, &mut pv).unwrap();
                    kv_last = forward_inkling_tail_kv(&body, tails.tail_for(FinalBranch::Reasoning), &dh, &db, 1, pos, &mut tv).unwrap();
                }
                let max_d = ref_last.iter().zip(&kv_last).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
                assert!(
                    max_d < 1e-4,
                    "Inkling KV+sconv+loop parity failed (k={k_layers}, passes={loop_passes}): max_d={max_d}"
                );
            }
        }

        // 2. Step-0 bit-equality + physically disjoint BufIds + Tape matches Body::walk + inactive zero grad
        for k_layers in [1usize, 2usize] {
            let mut tape = Tape::new(CpuDevice::<f32>::new());
            let dual = InklingDualFinalBody::from_body(&mut tape, body.clone(), k_layers, true).unwrap();

            let r_ids: HashSet<_> = dual.exit.branch_params(FinalBranch::Reasoning).iter().map(|t| t.id).collect();
            let d_ids: HashSet<_> = dual.exit.branch_params(FinalBranch::Deterministic).iter().map(|t| t.id).collect();
            assert!(r_ids.is_disjoint(&d_ids), "k={k_layers}: branches must have physically disjoint BufIds");

            let (ph, pb) = dual.forward_shared_prefix(&ids, 3).unwrap();
            let h_dim = cfg.hidden_size;
            let ph_f64: Vec<f64> = ph.into_iter().map(|v| v as f64).collect();
            let p_h = tape.input("ph0", &[ids.len(), h_dim], DType::F32, &ph_f64).unwrap();
            let p_b: Vec<Tensor> = pb
                .into_iter()
                .enumerate()
                .map(|(i, b)| {
                    let bf64: Vec<f64> = b.into_iter().map(|v| v as f64).collect();
                    tape.input(&format!("pb0_{i}"), &[ids.len(), h_dim], DType::F32, &bf64).unwrap()
                })
                .collect();

            let zrt = dual.forward_branch_logits(&mut tape, &p_h, &p_b, FinalBranch::Reasoning, false).unwrap();
            let zr = tape.read(&zrt).unwrap();
            let zdt = dual.forward_branch_logits(&mut tape, &p_h, &p_b, FinalBranch::Deterministic, false).unwrap();
            let zd = tape.read(&zdt).unwrap();
            for (i, (a, b)) in zr.iter().zip(&zd).enumerate() {
                assert_eq!(a.to_bits(), b.to_bits(), "k={k_layers}: step-0 branch mismatch at {i}");
            }

            // Also verify Tape exit logits match reference Body::walk::<f32> closely!
            let walk = body.walk::<f32>(&ids, None).unwrap();
            let ref_z = body.logits(&walk.hidden, walk.t);
            let tape_vs_ref = zr
                .iter()
                .zip(&ref_z)
                .map(|(&a, &b)| (a - b as f64).abs())
                .fold(0.0f64, f64::max);
            assert!(tape_vs_ref < 1e-4, "k={k_layers}: Tape exit diverged from Body::walk: {tape_vs_ref}");
            tape.end_step().unwrap();

            // Inactive branch receives EXACT zero grad (`None`) during checkpointed backward!
            let targets = vec![11u32, 7, 19, 25, 2, 14, 9, 21, 5, 1];
            let p_h = tape.input("ph_g", &[ids.len(), h_dim], DType::F32, &ph_f64).unwrap();
            let (ph2, pb2) = dual.forward_shared_prefix(&ids, 3).unwrap();
            let _ = ph2;
            let p_b: Vec<Tensor> = pb2
                .into_iter()
                .enumerate()
                .map(|(i, b)| {
                    let bf64: Vec<f64> = b.into_iter().map(|v| v as f64).collect();
                    tape.input(&format!("pbg_{i}"), &[ids.len(), h_dim], DType::F32, &bf64).unwrap()
                })
                .collect();
            let hd = dual.forward_branch(&mut tape, &p_h, &p_b, FinalBranch::Deterministic, true).unwrap();
            let lp = tape
                .op(
                    Op::LeanHead {
                        targets: Rc::from(targets),
                        chunk: 4,
                        cap: Some(cfg.final_logit_softcapping),
                    },
                    &[&hd, &dual.exit.lm_head],
                )
                .unwrap();
            let seed = vec![-1.0 / ids.len() as f64; ids.len()];
            tape.backward(&lp, Some(&seed)).unwrap();
            let det_g: f64 = dual
                .exit
                .branch_params(FinalBranch::Deterministic)
                .iter()
                .filter_map(|t| tape.grad(t))
                .map(|g| tape.read(&g).unwrap().iter().map(|v| v.abs()).sum::<f64>())
                .sum();
            assert!(det_g > 1e-4, "k={k_layers}: active deterministic branch must receive non-zero grads");
            for t in dual.exit.branch_params(FinalBranch::Reasoning) {
                assert!(tape.grad(t).is_none(), "k={k_layers}: inactive reasoning tensor {} got grad!", t.id);
            }
            tape.end_step().unwrap();
        }
    }

    #[test]
    fn inkling_dual_sit_diverges_plain_track_d_suppressing_think_without_penalty() {
        let cfg = tiny_inkling_cfg();
        let think_id = 2u32;

        for k_layers in [1usize, 2usize] {
            let body = synthetic_tiny_inkling(&cfg, 300 + k_layers as u64);
            let mut tape = Tape::new(CpuDevice::<f32>::new());
            let dual = InklingDualFinalBody::from_body(&mut tape, body.clone(), k_layers, true).unwrap();

            // Shared prompt `[1, 4]` -> Track R opens with `think_id=2`; Track D opens directly with `9` (no think!)
            let row_r = TokenizedRow { ids: vec![1, 4, think_id, 7, 11], lo: 2, weight: 1.0 };
            let row_d = TokenizedRow { ids: vec![1, 4, 9, 13, 17], lo: 2, weight: 1.0 };

            prime_think_lm_head(&mut tape, &dual, &row_d.ids[..4], row_d.lo - 1, think_id, 3);

            let r_step0 = snapshot_branch_bits(&tape, &dual.exit, FinalBranch::Reasoning);
            let d_step0 = snapshot_branch_bits(&tape, &dual.exit, FinalBranch::Deterministic);
            assert_eq!(r_step0, d_step0);

            let p_r_before = token_prob_at(&mut tape, &dual, FinalBranch::Reasoning, &row_d.ids[..4], row_d.lo - 1, &[think_id], 3);
            let p_d_before = token_prob_at(&mut tape, &dual, FinalBranch::Deterministic, &row_d.ids[..4], row_d.lo - 1, &[think_id], 3);
            assert_eq!(p_r_before.to_bits(), p_d_before.to_bits());
            assert!(p_d_before > 0.30, "k={k_layers}: expected high initial <|content_thinking|> prob, got {p_d_before:.4}");

            // Train ONLY Final 2 (Deterministic) purely on plain Track D CE (ZERO <think> penalty!)
            let sit_cfg = InklingDualSitConfig {
                k_layers,
                loop_passes: 3,
                lr_reasoning: 0.03,
                lr_deterministic: 0.03,
                wd: 0.0,
                grad_accum: 1,
                max_grad_norm: 2.0,
                warmup_steps: 2,
                total_steps: 25,
                max_seq: 64,
                checkpoint: true,
            };
            let sum_d = run_inkling_dual_sit(&mut tape, &dual, &[], &[row_d.clone()], &sit_cfg, None).unwrap();
            assert_eq!(sum_d.deterministic_steps, 25);
            assert_eq!(sum_d.reasoning_steps, 0);
            assert_eq!(sum_d.skipped_non_finite_deterministic, 0);

            let r_after_d = snapshot_branch_bits(&tape, &dual.exit, FinalBranch::Reasoning);
            let d_after_d = snapshot_branch_bits(&tape, &dual.exit, FinalBranch::Deterministic);
            assert_eq!(r_step0, r_after_d, "k={k_layers}: Reasoning branch moved during Track D sit!");
            assert_ne!(d_step0, d_after_d);

            let p_d_after = token_prob_at(&mut tape, &dual, FinalBranch::Deterministic, &row_d.ids[..4], row_d.lo - 1, &[think_id], 3);
            let p_r_after_d = token_prob_at(&mut tape, &dual, FinalBranch::Reasoning, &row_d.ids[..4], row_d.lo - 1, &[think_id], 3);
            assert_eq!(p_r_before.to_bits(), p_r_after_d.to_bits());
            assert!(
                p_d_after < p_d_before * 0.20 && p_d_after < 0.05,
                "k={k_layers}: plain Track D CE alone must suppress <|content_thinking|>: before={p_d_before:.4} after={p_d_after:.4}"
            );

            // Now train ONLY Final 1 (Reasoning) on Track R -> Final 2 stays 100% untouched!
            let td = tempfile::tempdir().unwrap();
            let sit_r = InklingDualSitConfig { total_steps: 10, ..sit_cfg.clone() };
            let sum_r = run_inkling_dual_sit(&mut tape, &dual, &[row_r.clone()], &[], &sit_r, Some(td.path())).unwrap();
            assert_eq!(sum_r.reasoning_steps, 10);
            assert_eq!(sum_r.deterministic_steps, 0);

            let d_after_r = snapshot_branch_bits(&tape, &dual.exit, FinalBranch::Deterministic);
            let r_after_r = snapshot_branch_bits(&tape, &dual.exit, FinalBranch::Reasoning);
            assert_eq!(d_after_d, d_after_r, "k={k_layers}: Deterministic branch moved during Track R sit!");
            assert_ne!(r_step0, r_after_r);

            // Bit-exact atomic safetensors round-trip!
            let ckpt = td.path().join("dual_final_inkling.safetensors");
            assert!(ckpt.is_file());
            let mut tape2 = Tape::new(CpuDevice::<f32>::new());
            let dual2 = InklingDualFinalBody::from_body(&mut tape2, body.clone(), k_layers, false).unwrap();
            load_inkling_dual_safetensors(&mut tape2, &dual2.exit, &ckpt).unwrap();
            assert_eq!(r_after_r, snapshot_branch_bits(&tape2, &dual2.exit, FinalBranch::Reasoning));
            assert_eq!(d_after_r, snapshot_branch_bits(&tape2, &dual2.exit, FinalBranch::Deterministic));

            // Eval readout on both branches works cleanly
            let ev_d = eval_inkling_dual_rows(&mut tape2, &dual2, &[row_d], FinalBranch::Deterministic, 3).unwrap();
            assert!(ev_d.mean_nll.is_finite() && ev_d.ppl.is_finite() && ev_d.total_target_tokens == 3);
        }
    }

    fn build_inkling_word_tokenizer(words: &[&str]) -> Tokenizer {
        let mut vocab = serde_json::Map::new();
        vocab.insert("<unk>".to_string(), json!(0));
        for (i, w) in words.iter().enumerate() {
            vocab.insert((*w).to_string(), json!(i + 1));
        }
        let doc = json!({
            "version": "1.0",
            "model": { "type": "WordLevel", "vocab": vocab, "unk_token": "<unk>" },
            "pre_tokenizer": { "type": "WhitespaceSplit" }
        });
        Tokenizer::from_bytes(doc.to_string().as_bytes()).unwrap()
    }

    #[test]
    fn inkling_dual_track_encoding_shares_exact_prompt_prefix_with_generator() {
        let tok = build_inkling_word_tokenizer(&[
            "<|message_system|>",
            "<|message_user|>",
            "<|message_model|>",
            "<|end_message|>",
            "<|content_thinking|>",
            "<|content_text|>",
            "<|content_model_end_sampling|>",
            "Thinking",
            "effort",
            "level:",
            "0.7",
            "fix",
            "bug",
            "check",
            "bounds",
            "done",
            "ok",
        ]);
        let vocab_n = tok.get_vocab_size(true);
        let id = |s: &str| tok.token_to_id(s).unwrap();
        let row_r = DualTrackRow {
            id: "r1".into(),
            prompt: "fix bug".into(),
            reasoning: Some("check bounds".into()),
            response: Some(json!("done")),
            prompt_ids: vec![],
            turn_ids: vec![],
            ids: vec![],
            lo: 0,
            weight: 1.0,
        };
        let row_d = DualTrackRow {
            id: "d1".into(),
            prompt: "fix bug".into(),
            reasoning: None,
            response: Some(json!("done")),
            prompt_ids: vec![],
            turn_ids: vec![],
            ids: vec![],
            lo: 0,
            weight: 1.0,
        };
        let tr = encode_inkling_dual_row(&row_r, FinalBranch::Reasoning, Some(&tok), 128, vocab_n).unwrap();
        let td = encode_inkling_dual_row(&row_d, FinalBranch::Deterministic, Some(&tok), 128, vocab_n).unwrap();
        let req = SmallChatRequest {
            model: None,
            messages: vec![ChatMessage { role: "user".into(), content: "fix bug".into() }],
            explicit_mode: FinalMode::Auto,
            reasoning_effort: None,
            tool_required: false,
            has_tool_context: false,
            max_tokens: None,
            temperature: None,
        };
        let gen_pref = encode_inkling_prompt_for_generator(Some(&tok), vocab_n, &req).unwrap();

        // Exact `inkling2-mini-chat_template.jinja` token sequence assertions!
        let expected_prefix = vec![
            id("<|message_system|>"),
            id("<|content_text|>"),
            id("Thinking"),
            id("effort"),
            id("level:"),
            id("0.7"),
            id("<|end_message|>"),
            id("<|message_user|>"),
            id("<|content_text|>"),
            id("fix"),
            id("bug"),
            id("<|end_message|>"),
            id("<|message_model|>"),
        ];
        let expected_r_turn = vec![
            id("<|content_thinking|>"),
            id("check"),
            id("bounds"),
            id("<|end_message|>"),
            id("<|message_model|>"),
            id("<|content_text|>"),
            id("done"),
            id("<|end_message|>"),
            id("<|content_model_end_sampling|>"),
        ];
        let expected_d_turn = vec![
            id("<|content_text|>"),
            id("done"),
            id("<|end_message|>"),
            id("<|content_model_end_sampling|>"),
        ];

        assert_eq!(&tr.ids[..tr.lo], expected_prefix.as_slice());
        assert_eq!(&td.ids[..td.lo], expected_prefix.as_slice());
        assert_eq!(gen_pref.as_slice(), expected_prefix.as_slice());
        assert_eq!(&tr.ids[tr.lo..], expected_r_turn.as_slice());
        assert_eq!(&td.ids[td.lo..], expected_d_turn.as_slice());
        assert!(!td.ids[td.lo..].contains(&id("<|content_thinking|>")));

        // Multi-turn generator framing preserves `<|content_text|>` + `<|end_message|>` on every message
        let multi_req = SmallChatRequest {
            model: None,
            messages: vec![
                ChatMessage { role: "user".into(), content: "fix".into() },
                ChatMessage { role: "assistant".into(), content: "ok".into() },
                ChatMessage { role: "user".into(), content: "bug".into() },
            ],
            explicit_mode: FinalMode::Auto,
            reasoning_effort: None,
            tool_required: false,
            has_tool_context: false,
            max_tokens: None,
            temperature: None,
        };
        let multi_ids = encode_inkling_prompt_for_generator(Some(&tok), vocab_n, &multi_req).unwrap();
        let expected_multi = vec![
            id("<|message_system|>"),
            id("<|content_text|>"),
            id("Thinking"),
            id("effort"),
            id("level:"),
            id("0.7"),
            id("<|end_message|>"),
            id("<|message_user|>"),
            id("<|content_text|>"),
            id("fix"),
            id("<|end_message|>"),
            id("<|message_model|>"),
            id("<|content_text|>"),
            id("ok"),
            id("<|end_message|>"),
            id("<|message_user|>"),
            id("<|content_text|>"),
            id("bug"),
            id("<|end_message|>"),
            id("<|message_model|>"),
        ];
        assert_eq!(multi_ids, expected_multi);

        // Track R with empty reasoning fails closed!
        assert!(encode_inkling_dual_row(&row_d, FinalBranch::Reasoning, Some(&tok), 128, vocab_n).is_err());
    }

    pub(crate) fn minimal_pack() -> ChartPack {
        let mut m = BTreeMap::new();
        m.insert(
            "decide-switch.json".into(),
            json!({
                "id": "sw",
                "version": "v1.0.0-inkling-gen-test",
                "rows": [
                    { "use": "want_look", "kind": "choice", "subtree": "which_tool.tree", "head": "which_tool" }
                ]
            }),
        );
        m.insert("triggers.json".into(), json!({ "outage": [], "calm": [] }));
        m.insert(
            "waking.graph.json".into(),
            json!({
                "id": "small-gen-waking",
                "version": "v1.0.0-inkling-gen-test",
                "initial": "classify",
                "states": {
                    "classify": { "always": [{ "guard": "isChatCompletion", "target": "loop_dance" }, { "target": "dispatch_subtree" }] },
                    "loop_dance": { "invoke": { "src": "loop_dance.graph", "onDone": { "target": "answered" }, "onError": { "target": "torn" } } },
                    "dispatch_subtree": { "always": [{ "guard": { "type": "subtreeIs", "params": { "subtree": "which_tool.tree" } }, "target": "which_tool" }, { "target": "torn" }] },
                    "which_tool": { "invoke": { "src": "which_tool.tree", "onDone": { "target": "answered" }, "onError": { "target": "torn" } } },
                    "answered": { "type": "final" },
                    "torn": { "type": "final" }
                }
            }),
        );
        m.insert(
            "loop_dance.graph.json".into(),
            json!({
                "id": "small-gen-loop-dance",
                "version": "v1.0.0-inkling-gen-test",
                "initial": "pre_wake",
                "meta": { "max_escalations": 1 },
                "states": {
                    "pre_wake": { "invoke": { "src": "mode_select.tree", "onDone": { "target": "tool_guard_check" }, "onError": { "target": "torn" } } },
                    "tool_guard_check": { "always": [{ "guard": "treeFailed", "target": "torn" }, { "guard": "hasToolContext", "target": "tool_guard" }, { "target": "trunk_pass" }] },
                    "tool_guard": { "invoke": { "src": "which_tool.tree", "onDone": { "target": "tool_guard_read" }, "onError": { "target": "torn" } } },
                    "tool_guard_read": { "always": [{ "guard": "treeFailed", "target": "torn" }, { "target": "trunk_pass" }] },
                    "trunk_pass": { "always": [{ "target": "post_turn" }] },
                    "post_turn": { "invoke": { "src": "partner_critic.tree", "onDone": { "target": "critic_read" }, "onError": { "target": "torn" } } },
                    "critic_read": { "always": [{ "guard": "treeFailed", "target": "torn" }, { "guard": "criticPassed", "target": "done" }, { "guard": "canEscalateToReasoning", "target": "escalate_to_reasoning" }, { "target": "done" }] },
                    "escalate_to_reasoning": { "always": [{ "target": "trunk_pass" }] },
                    "done": { "type": "final" },
                    "torn": { "type": "final" }
                }
            }),
        );
        for (fname, id) in [
            ("mode_select.tree.json", "mode-select"),
            ("partner_critic.tree.json", "partner-critic"),
        ] {
            m.insert(
                fname.into(),
                json!({
                    "id": id,
                    "version": "v1.0.0-inkling-gen-test",
                    "initial": "ask",
                    "states": { "ask": { "always": [{ "target": "done" }] }, "done": { "type": "final" } }
                }),
            );
        }
        m.insert(
            "which_tool.tree.json".into(),
            json!({
                "id": "which-tool",
                "version": "v1.0.0-inkling-gen-test",
                "initial": "ask",
                "states": {
                    "ask": { "invoke": { "src": "head", "onDone": { "target": "read" }, "onError": { "target": "failed" } } },
                    "read": { "always": [{ "guard": "toolRequired", "target": "required" }, { "target": "look" }] },
                    "required": { "always": [{ "guard": "lookHeavier", "target": "look" }, { "target": "make" }] },
                    "look": { "type": "final" },
                    "make": { "type": "final" },
                    "failed": { "type": "final" }
                }
            }),
        );
        ChartPack::from_json_map(m).unwrap()
    }

    struct InklingGenBackend {
        gen: Arc<InklingDualGenerator>,
    }

    impl SmallBackend for InklingGenBackend {
        fn health_info(&self, pack: &ChartPack, device_label: &str) -> SmallHealthInfo {
            SmallHealthInfo {
                model: "inkling-dual-test".into(),
                form: "small".into(),
                dual_final: vec!["reasoning".into(), "deterministic".into()],
                graph_pack_version: pack.switch.version.clone(),
                nano_embedded: false,
                active_heads: vec![],
                active_substrates: vec![],
                device: device_label.into(),
            }
        }
        fn eval_decide(&self, _: &SmallDecideRequest, _: &ChartPack) -> Result<SmallDecideEval> {
            Ok(SmallDecideEval::default())
        }
        fn fixed_loop_passes(&self) -> Option<usize> {
            self.gen.fixed_loop_passes()
        }
        fn probe_mode(&self, req: &SmallChatRequest, _: &ChartPack) -> Result<SmallModeProbe> {
            Ok(SmallModeProbe {
                signals: NanoModeSignals {
                    direct_json_requested: req.joined_text().contains("SIMPLE_K1"),
                    ..Default::default()
                },
                nano_sure: 4.0,
                mode_tree_failed: false,
                tool_tree_failed: false,
            })
        }
        fn eval_chat_turn(
            &self,
            req: &SmallChatRequest,
            plan: &ChatTurnPlan,
            pack: &ChartPack,
        ) -> Result<SmallChatTurnOutput> {
            let out = self.gen.generate(req, plan, pack)?;
            let esc = req.joined_text().contains("ESCALATE_TEST") && plan.attempt == 0;
            Ok(SmallChatTurnOutput {
                content: out.content,
                pass_deltas: out.pass_deltas,
                critic_signals: CriticSignals {
                    tool_contract_tear: esc,
                    ..Default::default()
                },
                critic_tree_failed: false,
                chord_g: out.chord_g,
                prompt_tokens: out.prompt_tokens,
                completion_tokens: out.completion_tokens,
            })
        }
    }

    fn http_post_json(addr: SocketAddr, path: &str, body: &str) -> (u16, Value) {
        let raw = format!(
            "POST {path} HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
            body.len()
        );
        let mut s = TcpStream::connect(addr).unwrap();
        s.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
        s.write_all(raw.as_bytes()).unwrap();
        let mut resp = Vec::new();
        let _ = s.read_to_end(&mut resp);
        let text = String::from_utf8_lossy(&resp).into_owned();
        let code = text
            .lines()
            .next()
            .and_then(|l| l.split_whitespace().nth(1))
            .and_then(|c| c.parse::<u16>().ok())
            .unwrap_or(0);
        let b = text.split_once("\r\n\r\n").map(|(_, x)| x).unwrap_or("");
        (code, serde_json::from_str(b).unwrap_or_else(|_| json!({"raw": b})))
    }

    #[test]
    fn inkling_dual_generator_shared_prefix_zero_reprefill_and_escalation_over_http() {
        let cfg = tiny_inkling_cfg();
        let body = synthetic_tiny_inkling(&cfg, 777);
        let mut tails = InklingDualTailSnapshot::from_body(&body, 2).unwrap();
        // Diverge Deterministic output_norm so Reasoning and Deterministic emit distinct tokens
        let det_n: Vec<f32> = (0..cfg.hidden_size)
            .map(|i| if i % 2 == 0 { -2.5 } else { 2.5 })
            .collect();
        tails.deterministic.norm = Arc::new(HeldTensor::f32(vec![cfg.hidden_size], det_n));

        let gen = Arc::new(InklingDualGenerator::spawn(body, tails, None, 4).unwrap());
        let pack = minimal_pack();
        let chord = SmallChord::zero_init(ChordGateConfig::default(), 8, &[]).unwrap();
        let backend = Arc::new(InklingGenBackend { gen: Arc::clone(&gen) });
        let srv = spawn_small_server(
            pack,
            chord,
            backend,
            ServeConfig {
                host: "127.0.0.1".into(),
                port: 0,
                device_label: "cpu".into(),
                max_body_bytes: 65536,
                max_queue: 8,
                timeout_ms: 5000,
            },
        )
        .unwrap();
        let addr = srv.addr();

        let native_k = cfg.loop_num_passes;

        // 1. Auto balanced Deterministic at native K -> populates shared prefix cache (miss #1)
        let (c1, r_det) = http_post_json(
            addr,
            "/v1/chat/completions",
            r#"{"messages":[{"role":"user","content":"same inkling prompt"}],"explicit_mode":"auto","max_tokens":4}"#,
        );
        assert_eq!(c1, 200);
        assert_eq!(r_det["final_branch"], "deterministic");
        assert_eq!(r_det["loop_passes_used"], native_k);
        assert_eq!(gen.prefix_cache_misses(), 1);
        assert_eq!(gen.prefix_cache_hits(), 0);

        // 2. Exact same prompt switched to Reasoning (reasoning_effort="low") ->
        //    pinned to same native K, ZERO re-prefill (cache hit #1!) and distinct emitted tokens!
        let (c2, r_reas) = http_post_json(
            addr,
            "/v1/chat/completions",
            r#"{"messages":[{"role":"user","content":"same inkling prompt"}],"reasoning_effort":"low","max_tokens":4}"#,
        );
        assert_eq!(c2, 200);
        assert_eq!(r_reas["final_branch"], "reasoning");
        assert_eq!(r_reas["loop_passes_used"], native_k);
        assert_eq!(gen.prefix_cache_misses(), 1);
        assert_eq!(gen.prefix_cache_hits(), 1);
        let det_txt = r_det["choices"][0]["message"]["content"].as_str().unwrap();
        let reas_txt = r_reas["choices"][0]["message"]["content"].as_str().unwrap();
        assert_ne!(det_txt, reas_txt);

        // 3. explicit_mode="reasoning" on same prompt ALSO pins native K -> ZERO re-prefill (hit #2)!
        let (c3a, r_k3) = http_post_json(
            addr,
            "/v1/chat/completions",
            r#"{"messages":[{"role":"user","content":"same inkling prompt"}],"explicit_mode":"reasoning","max_tokens":4}"#,
        );
        assert_eq!(c3a, 200);
        assert_eq!(r_k3["final_branch"], "reasoning");
        assert_eq!(r_k3["loop_passes_used"], native_k);
        assert_eq!(gen.prefix_cache_misses(), 1);
        assert_eq!(gen.prefix_cache_hits(), 2);

        // 4. partner_critic escalation on SIMPLE_K1: BOTH attempt 0 (Deterministic) and escalated
        //    attempt 1 (Reasoning) run at native K, so escalation reuses prefix cache (ZERO re-prefill!).
        let (c4, r_esc) = http_post_json(
            addr,
            "/v1/chat/completions",
            r#"{"messages":[{"role":"user","content":"ESCALATE_TEST SIMPLE_K1"}],"explicit_mode":"auto","max_tokens":4}"#,
        );
        assert_eq!(c4, 200);
        assert_eq!(r_esc["final_branch"], "reasoning");
        assert_eq!(r_esc["escalations"], 1);
        assert_eq!(r_esc["loop_passes_used"], native_k * 2);
        assert_eq!(gen.prefix_cache_misses(), 2);
        assert_eq!(gen.prefix_cache_hits(), 3);

        // 5. Low-level distinct loop_passes STILL never aliases in InklingSharedPrefixCache
        let t_k2 = gen
            .generate_from_ids(vec![1, 2, 3], FinalBranch::Reasoning, 2, 2, false)
            .unwrap();
        assert!(!t_k2.prefix_cache_hit);
        assert_eq!(t_k2.loop_passes, 2);
        let t_k3 = gen
            .generate_from_ids(vec![1, 2, 3], FinalBranch::Reasoning, 3, 2, false)
            .unwrap();
        assert!(!t_k3.prefix_cache_hit);
        assert_eq!(t_k3.loop_passes, 3);
        let t_k3_hit = gen
            .generate_from_ids(vec![1, 2, 3], FinalBranch::Deterministic, 3, 2, false)
            .unwrap();
        assert!(t_k3_hit.prefix_cache_hit);
        assert_eq!(t_k3_hit.loop_passes, 3);

        srv.shutdown();
    }

    #[test]
    fn inkling_dual_generator_pins_native_k3_across_both_branches_and_honours_override() {
        let mut cfg = tiny_inkling_cfg();
        cfg.loop_num_passes = 3;
        let body = synthetic_tiny_inkling(&cfg, 888);
        let tails = InklingDualTailSnapshot::from_body(&body, 2).unwrap();

        // Fail-closed on override_loop_passes == Some(0)
        assert!(InklingDualGenerator::spawn_with_options(
            body.clone(),
            tails.clone(),
            None,
            InklingGeneratorOptions {
                override_loop_passes: Some(0),
                ..InklingGeneratorOptions::default()
            },
        )
        .is_err());

        // Default generator pins K = cfg.loop_num_passes == 3 even when caller supplies loop_budget=1 or 2
        let gen = InklingDualGenerator::spawn(body.clone(), tails.clone(), None, 2).unwrap();
        assert_eq!(gen.effective_loop_passes(), 3);
        assert_eq!(gen.fixed_loop_passes(), Some(3));

        let req = SmallChatRequest {
            model: None,
            messages: vec![ChatMessage {
                role: "user".into(),
                content: "Reply with valid JSON only.".into(),
            }],
            explicit_mode: FinalMode::Deterministic,
            reasoning_effort: None,
            tool_required: false,
            has_tool_context: false,
            max_tokens: Some(2),
            temperature: Some(0.0),
        };
        let plan_k1 = ChatTurnPlan {
            branch: FinalBranch::Deterministic,
            loop_budget: 1,
            attempt: 0,
            auto_routed: true,
            tool_required: false,
        };
        let det = gen.generate_detailed(&req, &plan_k1, false).unwrap();
        assert_eq!(det.loop_passes, 3);
        assert!(det.turn.content.contains(":k=3]"));

        // Explicit per-call override works and fails closed on 0
        let det_ov = gen
            .generate_detailed_with_loop_passes(&req, &plan_k1, Some(1), false)
            .unwrap();
        assert_eq!(det_ov.loop_passes, 1);
        assert!(det_ov.turn.content.contains(":k=1]"));
        assert!(gen
            .generate_detailed_with_loop_passes(&req, &plan_k1, Some(0), false)
            .is_err());

        // Explicit constructor override_loop_passes: Some(2) pins execution to K = 2
        let gen_k2 = InklingDualGenerator::spawn_with_options(
            body,
            tails,
            None,
            InklingGeneratorOptions {
                default_max_tokens: 2,
                override_loop_passes: Some(2),
                ..InklingGeneratorOptions::default()
            },
        )
        .unwrap();
        assert_eq!(gen_k2.effective_loop_passes(), 2);
        assert_eq!(gen_k2.fixed_loop_passes(), Some(2));
        let det2 = gen_k2.generate_detailed(&req, &plan_k1, false).unwrap();
        assert_eq!(det2.loop_passes, 2);
        assert!(det2.turn.content.contains(":k=2]"));
    }

    #[test]
    fn inkling_dual_arbitrary_10b_a_and_10b_b_expert_shapes_and_mxfp4_alignment() {
        // Prove zero hardcoded expert/intermediate constants (`128`/`8`/`1152`) across both
        // ~10.5B adaptation ratios (`E=32 top-4` with wide `I % 32 == 0` and `E=48 top-6` with `I % 32 == 0`).
        for (label, n_experts, top_k, inter) in [
            ("10B-A_E32_K4_I96", 32usize, 4usize, 96usize),
            ("10B-B_E48_K6_I64", 48usize, 6usize, 64usize),
        ] {
            assert_eq!(inter % 32, 0, "{label}: intermediate must be block-32 MXFP4 aligned");
            let mut cfg = tiny_inkling_cfg();
            cfg.n_routed_experts = n_experts;
            cfg.num_experts_per_tok = top_k;
            cfg.moe_intermediate_size = inter;

            let body = synthetic_tiny_inkling(&cfg, 900 + n_experts as u64);
            let ids: Vec<u32> = vec![1, 5, 9, 13, 17, 21];

            // 1. Reference walk vs incremental KV+sconv+loop parity
            let walk = body.walk::<f32>(&ids, None).unwrap();
            let ref_logits = body.logits(&walk.hidden, walk.t);
            let ref_last = &ref_logits[(ids.len() - 1) * cfg.unpadded_vocab_size..];

            let tails = InklingDualTailSnapshot::from_body(&body, 2).unwrap();
            let mut pv = prefix_visits_template(&body, tails.start_layer, 3);
            let mut tv = tail_visits_template(&body, tails.start_layer);
            let (ph, pb) = forward_inkling_prefix_kv(&body, tails.start_layer, 3, &ids[..3], 0, &mut pv).unwrap();
            let mut kv_last = forward_inkling_tail_kv(&body, tails.tail_for(FinalBranch::Reasoning), &ph, &pb, 3, 0, &mut tv).unwrap();
            for (step, &tok) in ids[3..].iter().enumerate() {
                let pos = 3 + step;
                let (dh, db) = forward_inkling_prefix_kv(&body, tails.start_layer, 3, &[tok], pos, &mut pv).unwrap();
                kv_last = forward_inkling_tail_kv(&body, tails.tail_for(FinalBranch::Reasoning), &dh, &db, 1, pos, &mut tv).unwrap();
            }
            let max_kv = ref_last.iter().zip(&kv_last).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            assert!(max_kv < 1e-4, "{label}: KV parity drift {max_kv}");

            // 2. Tape dual-final parity + 1-step isolated Track D sit
            let mut tape = Tape::new(CpuDevice::<f32>::new());
            let dual = InklingDualFinalBody::from_body(&mut tape, body.clone(), 2, true).unwrap();
            let (p_h_v, p_b_v) = dual.forward_shared_prefix(&ids, 3).unwrap();
            let p_h_f64: Vec<f64> = p_h_v.into_iter().map(|v| v as f64).collect();
            let p_h = tape.input(&uniq_name("sh_ph"), &[ids.len(), cfg.hidden_size], DType::F32, &p_h_f64).unwrap();
            let p_b: Vec<Tensor> = p_b_v
                .into_iter()
                .map(|b| {
                    let bf64: Vec<f64> = b.into_iter().map(|v| v as f64).collect();
                    tape.input(&uniq_name("sh_pb"), &[ids.len(), cfg.hidden_size], DType::F32, &bf64).unwrap()
                })
                .collect();
            let zt = dual.forward_branch_logits(&mut tape, &p_h, &p_b, FinalBranch::Reasoning, false).unwrap();
            let zv = tape.read(&zt).unwrap();
            let max_tape = zv.iter().zip(&ref_logits).map(|(&a, &b)| (a - b as f64).abs()).fold(0.0f64, f64::max);
            assert!(max_tape < 1e-4, "{label}: Tape parity drift {max_tape}");
            tape.end_step().unwrap();

            let r_before = snapshot_branch_bits(&tape, &dual.exit, FinalBranch::Reasoning);
            let d_before = snapshot_branch_bits(&tape, &dual.exit, FinalBranch::Deterministic);
            let row = TokenizedRow { ids: vec![1, 5, 9, 13, 17], lo: 2, weight: 1.0 };
            let sit_cfg = InklingDualSitConfig {
                k_layers: 2,
                loop_passes: 3,
                lr_reasoning: 1e-2,
                lr_deterministic: 1e-2,
                wd: 0.0,
                grad_accum: 1,
                max_grad_norm: 1.0,
                warmup_steps: 1,
                total_steps: 2,
                max_seq: 64,
                checkpoint: true,
            };
            let sum = run_inkling_dual_sit(&mut tape, &dual, &[], &[row], &sit_cfg, None).unwrap();
            assert_eq!(sum.deterministic_steps, 2, "{label}: expected 2 det steps");
            assert_eq!(sum.skipped_non_finite_deterministic, 0, "{label}: unexpected non-finite grad");
            assert_eq!(r_before, snapshot_branch_bits(&tape, &dual.exit, FinalBranch::Reasoning));
            assert_ne!(d_before, snapshot_branch_bits(&tape, &dual.exit, FinalBranch::Deterministic));
        }
    }

    #[test]
    fn inkling_dual_guards_zero_log_scaling_nan_argmax_kv_bounds_and_eval_loop0() {
        // 1. MEDIUM-3: alpha=0.0, floor=0 must NOT produce 0.0 * ln(+inf) = NaN
        let mut cfg = tiny_inkling_cfg();
        cfg.log_scaling_alpha = 0.0;
        cfg.log_scaling_n_floor = 0;
        let body = synthetic_tiny_inkling(&cfg, 4242);
        let ids: Vec<u32> = vec![1, 7, 13, 19, 25];
        let walk = body.walk::<f32>(&ids, None).unwrap();
        let ref_logits = body.logits(&walk.hidden, walk.t);
        let ref_last = &ref_logits[(ids.len() - 1) * cfg.unpadded_vocab_size..];

        let tails = InklingDualTailSnapshot::from_body(&body, 1).unwrap();
        let mut pv = prefix_visits_template(&body, tails.start_layer, 3);
        let mut tv = tail_visits_template(&body, tails.start_layer);
        let (ph, pb) = forward_inkling_prefix_kv(&body, tails.start_layer, 3, &ids, 0, &mut pv).unwrap();
        let kv_last = forward_inkling_tail_kv(&body, tails.tail_for(FinalBranch::Reasoning), &ph, &pb, ids.len(), 0, &mut tv).unwrap();
        assert!(kv_last.iter().all(|v| v.is_finite()), "alpha=0 floor=0 produced non-finite logit!");
        let max_d = ref_last.iter().zip(&kv_last).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(max_d < 1e-4, "alpha=0 floor=0 KV parity drift {max_d}");

        // 2. MEDIUM-5: greedy_argmax fails closed on empty / all-NaN / all-NegInf
        assert!(greedy_argmax(&[]).is_err());
        assert!(greedy_argmax(&[f32::NAN, f32::NEG_INFINITY, f32::INFINITY]).is_err());
        assert_eq!(greedy_argmax(&[f32::NAN, -3.5, -1.2]).unwrap(), 2);

        // 3. MEDIUM-5: forward_inkling_{prefix,tail}_kv bounds guards fail closed
        assert!(forward_inkling_prefix_kv(&body, tails.start_layer, 0, &ids, 0, &mut pv).is_err());
        let mut short_pv = prefix_visits_template(&body, tails.start_layer, 1);
        assert!(forward_inkling_prefix_kv(&body, tails.start_layer, 3, &ids, 0, &mut short_pv).is_err());
        assert!(forward_inkling_tail_kv(&body, tails.tail_for(FinalBranch::Reasoning), &ph, &pb, 0, 0, &mut tv).is_err());
        let mut empty_tv: Vec<InklingVisitKv> = Vec::new();
        assert!(forward_inkling_tail_kv(&body, tails.tail_for(FinalBranch::Reasoning), &ph, &pb, ids.len(), 0, &mut empty_tv).is_err());

        // 4. HIGH-2: run_small_inkling_eval_cli rejects loop_passes == 0 upfront
        let err = run_small_inkling_eval_cli(
            Path::new("/nonexistent"),
            None,
            None,
            None,
            Path::new("/nonexistent.jsonl"),
            FinalBranch::Deterministic,
            2,
            0,
            64,
            "cpu",
            1,
            1,
            None,
            false,
        )
        .unwrap_err();
        assert!(err.to_string().contains("loop-passes"), "unexpected err: {err}");
    }

    #[test]
    fn recut_prefix_parity_tail_only_sit_and_think_prob_eval() {
        let td = tempfile::tempdir().unwrap();
        let src = td.path().join("src");
        super::super::inkling_adapt::tests::build_synthetic_inkling_dir(&src).unwrap();

        let full_body = open_inkling_body(&src, None, None).unwrap();
        let start_layer = full_body.cfg.num_hidden_layers - 1; // layer 2 (k_layers = 1, loop = 1..2)
        let row_r = TokenizedRow { ids: vec![1, 4, 2, 7, 11, 15], lo: 2, weight: 1.0 };
        let row_d = TokenizedRow { ids: vec![1, 4, 9, 13, 17, 21], lo: 2, weight: 1.0 };

        // 1. Verify RecutTail::forward_prefix_to_boundary matches Body::walk_prefix_to (< 1e-4)
        //    across both K=1 and K=2 loop passes!
        let mut rec_tape = Tape::new(CpuDevice::<f32>::new());
        let loaded = super::super::inkling_adapt::load_inkling_for_recut(&src, false, &mut rec_tape).unwrap();
        for loop_passes in [1usize, 2usize] {
            let (ref_h, ref_b) = full_body.walk_prefix_to::<f32>(&row_d.ids[..5], start_layer, loop_passes).unwrap();
            let h_in = super::super::inkling_adapt::forward_embed(&loaded, &row_d.ids[..5], &mut rec_tape).unwrap();
            let (rec_h, rec_b) = loaded
                .tail
                .forward_prefix_to_boundary(&mut rec_tape, &h_in, start_layer, loop_passes)
                .unwrap();
            let max_h = ref_h.iter().zip(&rec_h).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            assert!(max_h < 1e-4, "K={loop_passes}: prefix h drift {max_h}");
            assert_eq!(ref_b.len(), rec_b.len());
            for (bi, (rb, gb)) in ref_b.iter().zip(&rec_b).enumerate() {
                let max_b = rb.iter().zip(gb).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
                assert!(max_b < 1e-4, "K={loop_passes} block {bi}: drift {max_b}");
            }
        }

        // Precompute K=2 prefixes via RecutTail
        let mk_pref = |row: &TokenizedRow, tp: &mut Tape<CpuDevice<f32>>| -> Arc<PrecomputedPrefix> {
            let h_in = super::super::inkling_adapt::forward_embed(&loaded, &row.ids[..row.ids.len() - 1], tp).unwrap();
            let (h, blocks) = loaded.tail.forward_prefix_to_boundary(tp, &h_in, start_layer, 2).unwrap();
            Arc::new(PrecomputedPrefix { h, blocks })
        };
        let pref_r = mk_pref(&row_r, &mut rec_tape);
        let pref_d = mk_pref(&row_d, &mut rec_tape);

        // 2. Verify open_inkling_tail_only_body leaves non-tail experts empty (0 bytes) while populating tail
        let tail_body = open_inkling_tail_only_body(&src, None, None, start_layer).unwrap();
        for il in 0..start_layer {
            assert_eq!(tail_body.layers[il].gate_up.len(), 0, "non-tail layer {il} gate_up must be empty");
            assert_eq!(tail_body.layers[il].down.len(), 0, "non-tail layer {il} down must be empty");
        }
        assert!(tail_body.layers[start_layer].gate_up.len() > 0);
        assert!(tail_body.layers[start_layer].down.len() > 0);

        // 3. Run tail-only precomputed sit vs full-body sit -> exact loss & think_prob parity!
        let sit_cfg = InklingDualSitConfig {
            k_layers: 1,
            loop_passes: 2,
            lr_reasoning: 1e-3,
            lr_deterministic: 1e-3,
            wd: 0.0,
            grad_accum: 1,
            max_grad_norm: 1.0,
            warmup_steps: 1,
            total_steps: 3,
            max_seq: 64,
            checkpoint: true,
        };
        let mut t_full = Tape::new(CpuDevice::<f32>::new());
        let d_full = InklingDualFinalBody::from_body(&mut t_full, full_body, 1, true).unwrap();
        let sum_full = run_inkling_dual_sit(
            &mut t_full,
            &d_full,
            &[row_r.clone()],
            &[row_d.clone()],
            &sit_cfg,
            None,
        )
        .unwrap();

        let mut t_tail = Tape::new(CpuDevice::<f32>::new());
        let d_tail = InklingDualFinalBody::from_body(&mut t_tail, tail_body, 1, true).unwrap();
        let sum_tail = run_inkling_dual_sit_with_prefixes(
            &mut t_tail,
            &d_tail,
            &[row_r.clone()],
            &[row_d.clone()],
            Some(&[Arc::clone(&pref_r)]),
            Some(&[Arc::clone(&pref_d)]),
            &sit_cfg,
            None,
        )
        .unwrap();
        assert!(
            (sum_full.mean_ce_reasoning - sum_tail.mean_ce_reasoning).abs() < 1e-4,
            "ce_r mismatch: full={} tail={}",
            sum_full.mean_ce_reasoning,
            sum_tail.mean_ce_reasoning
        );
        assert!(
            (sum_full.mean_ce_deterministic - sum_tail.mean_ce_deterministic).abs() < 1e-4,
            "ce_d mismatch: full={} tail={}",
            sum_full.mean_ce_deterministic,
            sum_tail.mean_ce_deterministic
        );

        // 4. Verify eval_inkling_dual_rows_with_prefixes reports exact mean_think_prob
        let ev = eval_inkling_dual_rows_with_prefixes(
            &mut t_tail,
            &d_tail,
            &[row_d.clone()],
            Some(&[Arc::clone(&pref_d)]),
            FinalBranch::Deterministic,
            2,
            Some(2),
        )
        .unwrap();
        let want_p = token_prob_at(&mut t_full, &d_full, FinalBranch::Deterministic, &row_d.ids[..5], row_d.lo - 1, &[2], 2);
        let got_p = ev.mean_think_prob.expect("mean_think_prob must be Some");
        assert!(
            (got_p - want_p).abs() < 1e-4,
            "mean_think_prob mismatch: got={got_p} want={want_p}"
        );

        // 5. LOW-2: final_logit_softcapping == 0.0 must not divide by zero in eval
        let mut uncapped_body = open_inkling_tail_only_body(&src, None, None, start_layer).unwrap();
        uncapped_body.cfg.final_logit_softcapping = 0.0;
        let mut t_uncap = Tape::new(CpuDevice::<f32>::new());
        let d_uncap = InklingDualFinalBody::from_body(&mut t_uncap, uncapped_body, 1, false).unwrap();
        let ev_uncap = eval_inkling_dual_rows_with_prefixes(
            &mut t_uncap,
            &d_uncap,
            &[row_d],
            Some(&[pref_d]),
            FinalBranch::Deterministic,
            2,
            Some(2),
        )
        .unwrap();
        assert!(ev_uncap.mean_nll.is_finite() && ev_uncap.mean_think_prob.unwrap().is_finite());
    }

    #[test]
    fn load_inkling_dual_rows_skips_over_length_and_fails_closed_when_empty() {
        let td = tempfile::tempdir().unwrap();
        let mixed = td.path().join("mixed.jsonl");
        fs::write(
            &mixed,
            concat!(
                "{\"id\":\"too_long\",\"prompt_ids\":[1,2,3,4,5,6,7,8,9,10],\"turn_ids\":[11,12]}\n",
                "{\"id\":\"ok_row\",\"prompt_ids\":[1,2,3],\"turn_ids\":[4,5,6]}\n"
            ),
        )
        .unwrap();
        let rows = load_inkling_dual_rows(&mixed, FinalBranch::Deterministic, None, 8, 64).unwrap();
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0].ids, vec![1, 2, 3, 4, 5, 6]);
        assert_eq!(rows[0].lo, 3);

        let all_long = td.path().join("all_long.jsonl");
        fs::write(
            &all_long,
            "{\"id\":\"too_long\",\"prompt_ids\":[1,2,3,4,5,6,7,8,9,10],\"turn_ids\":[11,12]}\n",
        )
        .unwrap();
        assert!(load_inkling_dual_rows(&all_long, FinalBranch::Deterministic, None, 8, 64).is_err());

        // HIGH-1: dedup_prefix_tokens counts exact unique tokens and UMA host RAM sums GPU + host
        let r1 = TokenizedRow { ids: vec![1, 2, 3, 4, 5], lo: 2, weight: 1.0 }; // in_ids len = 4
        let r2 = TokenizedRow { ids: vec![1, 2, 3, 4, 9], lo: 2, weight: 1.0 }; // duplicate in_ids!
        let r3 = TokenizedRow { ids: vec![5, 6, 7, 8], lo: 2, weight: 1.0 }; // in_ids len = 3
        assert_eq!(dedup_prefix_tokens(&[&[r1.clone(), r2], &[r3]]), (2, 7));

        let mut cfg = tiny_inkling_cfg();
        cfg.num_hidden_layers = 24;
        cfg.hidden_size = 2048;
        cfg.n_routed_experts = 48;
        cfg.moe_intermediate_size = 1152;
        cfg.unpadded_vocab_size = 131072;
        cfg.sliding = vec![true; 24];
        let full_gib = estimate_inkling_cpu_gib(&cfg, 2, true);
        let tail_gib = estimate_inkling_tail_cpu_gib(&cfg, 2, true, 160, 768);
        assert!(tail_gib < full_gib, "expected tail_gib ({tail_gib:.2}) < full_gib ({full_gib:.2})");
        let (uma_p1, uma_p2) = two_phase_host_ram_need_gib(true, 14, 6, 14, 4.0, 9.0);
        assert!((uma_p1 - 31.0).abs() < 1e-6);
        assert!((uma_p2 - 41.0).abs() < 1e-6);
        let (disc_p1, disc_p2) = two_phase_host_ram_need_gib(false, 14, 6, 14, 4.0, 9.0);
        assert!((disc_p1 - 13.0).abs() < 1e-6);
        assert!((disc_p2 - 13.0).abs() < 1e-6);
    }

    #[test]
    fn prefix_spill_roundtrip_is_bit_exact_and_fails_closed_on_corruption() {
        let td = tempfile::tempdir().unwrap();
        let pref = PrecomputedPrefix {
            h: vec![0.0, -0.0, 1.5, -3.25, f32::MIN_POSITIVE, 1e-30],
            blocks: vec![
                vec![-1.0, 2.0, 3.0, -4.0, 5.5, -6.25],
                vec![0.125, -0.25, 0.5, -0.75, 1.0, 2.5],
            ],
        };
        let p = td.path().join("p_000000.pfx");
        write_prefix_spill_file(&p, &pref).unwrap();

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = fs::metadata(&p).unwrap().permissions().mode() & 0o777;
            assert_eq!(mode, 0o600, "spill file must be 0o600, got {:o}", mode);
        }

        let back = read_prefix_spill_file(&p).unwrap();
        assert_eq!(back.h.len(), pref.h.len());
        assert_eq!(back.blocks.len(), pref.blocks.len());
        for (a, b) in back.h.iter().zip(&pref.h) {
            assert_eq!(a.to_bits(), b.to_bits(), "h bit mismatch");
        }
        for (ba, bb) in back.blocks.iter().zip(&pref.blocks) {
            for (a, b) in ba.iter().zip(bb) {
                assert_eq!(a.to_bits(), b.to_bits(), "block bit mismatch");
            }
        }

        // Fail closed on mismatched block len at write time
        let bad_pref = PrecomputedPrefix {
            h: vec![1.0, 2.0],
            blocks: vec![vec![1.0]],
        };
        assert!(write_prefix_spill_file(&td.path().join("bad.pfx"), &bad_pref).is_err());

        // Fail closed on truncated file
        let raw = fs::read(&p).unwrap();
        let trunc = td.path().join("trunc.pfx");
        fs::write(&trunc, &raw[..raw.len() - 4]).unwrap();
        assert!(read_prefix_spill_file(&trunc).is_err());

        // Fail closed on trailing garbage
        let mut extra = raw.clone();
        extra.push(0xAA);
        let trailing = td.path().join("trailing.pfx");
        fs::write(&trailing, &extra).unwrap();
        assert!(read_prefix_spill_file(&trailing).is_err());

        // Fail closed on bad magic
        let mut bad_magic = raw.clone();
        bad_magic[0] = b'X';
        let p_magic = td.path().join("bad_magic.pfx");
        fs::write(&p_magic, &bad_magic).unwrap();
        assert!(read_prefix_spill_file(&p_magic).is_err());

        // Fail closed on unsupported version
        let mut bad_ver = raw.clone();
        bad_ver[8..12].copy_from_slice(&99u32.to_le_bytes());
        let p_ver = td.path().join("bad_ver.pfx");
        fs::write(&p_ver, &bad_ver).unwrap();
        assert!(read_prefix_spill_file(&p_ver).is_err());

        // MEDIUM-1: Fail closed on NaN / Inf in both write and read
        let nan_pref = PrecomputedPrefix {
            h: vec![1.0, f32::NAN],
            blocks: vec![vec![0.0, 1.0]],
        };
        assert!(write_prefix_spill_file(&td.path().join("nan.pfx"), &nan_pref).is_err());
        let inf_pref = PrecomputedPrefix {
            h: vec![1.0, 2.0],
            blocks: vec![vec![0.0, f32::INFINITY]],
        };
        assert!(write_prefix_spill_file(&td.path().join("inf.pfx"), &inf_pref).is_err());

        let mut corrupt_nan = raw.clone();
        corrupt_nan[24..28].copy_from_slice(&f32::NAN.to_le_bytes());
        let p_nan = td.path().join("corrupt_nan.pfx");
        fs::write(&p_nan, &corrupt_nan).unwrap();
        assert!(read_prefix_spill_file(&p_nan).is_err());

        let mut corrupt_inf = raw;
        corrupt_inf[24..28].copy_from_slice(&f32::NEG_INFINITY.to_le_bytes());
        let p_inf = td.path().join("corrupt_inf.pfx");
        fs::write(&p_inf, &corrupt_inf).unwrap();
        assert!(read_prefix_spill_file(&p_inf).is_err());
    }

    #[test]
    fn prefix_spill_dual_sit_matches_ram_bit_for_bit_and_cleans_up_guard() {
        let td = tempfile::tempdir().unwrap();
        let src = td.path().join("src");
        super::super::inkling_adapt::tests::build_synthetic_inkling_dir(&src).unwrap();
        let body = open_inkling_body(&src, None, None).unwrap();
        let row_r = TokenizedRow { ids: vec![1, 2, 3, 4, 5, 6], lo: 3, weight: 1.0 };
        let row_d = TokenizedRow { ids: vec![1, 2, 3, 7, 8, 9], lo: 3, weight: 1.0 };

        let mut tp_ref = Tape::new(CpuDevice::<f32>::new());
        let dual_ref = InklingDualFinalBody::from_body(&mut tp_ref, body.clone(), 1, true).unwrap();
        let (hr, br) = dual_ref.forward_shared_prefix(&row_r.ids[..row_r.ids.len() - 1], 2).unwrap();
        let (hd, bd) = dual_ref.forward_shared_prefix(&row_d.ids[..row_d.ids.len() - 1], 2).unwrap();
        let pref_r = PrecomputedPrefix { h: hr, blocks: br };
        let pref_d = PrecomputedPrefix { h: hd, blocks: bd };

        // HIGH-1: Guard refuses spill dir overlapping model_dir or out_dir BEFORE creating any dir
        let out_overlap = td.path().join("out_overlap");
        assert!(SpillRunGuard::create(&src, &src, Some(&out_overlap), false).is_err());
        assert!(SpillRunGuard::create(&src.join("sub"), &src, Some(&out_overlap), false).is_err());
        assert!(!src.join("sub").exists(), "refused spill dir must NOT be created inside model_dir");
        assert!(SpillRunGuard::create(&out_overlap, &src, Some(&out_overlap), false).is_err());
        assert!(SpillRunGuard::create(&out_overlap.join("nested"), &src, Some(&out_overlap), false).is_err());
        assert!(!out_overlap.exists(), "refused spill dir must NOT be created inside out_dir");

        // MEDIUM-2: Fail closed when --prefix-spill-dir is passed with --device cpu
        let spill_root = td.path().join("spill");
        let cpu_eval_err = run_small_inkling_eval_cli(
            &src,
            None,
            None,
            None,
            Path::new("/nonexistent.jsonl"),
            FinalBranch::Deterministic,
            1,
            2,
            32,
            "cpu",
            1,
            1,
            Some(&spill_root),
            false,
        )
        .unwrap_err();
        assert!(
            cpu_eval_err.to_string().contains("--prefix-spill-dir requires --device vk"),
            "unexpected err: {cpu_eval_err}"
        );
        let cpu_sit_err = run_small_inkling_dual_sit_cli(
            &src,
            None,
            None,
            Some(Path::new("/nonexistent_r.jsonl")),
            None,
            &td.path().join("cpu_sit_out"),
            &InklingDualSitConfig::default(),
            "cpu",
            1,
            1,
            Some(&spill_root),
            false,
        )
        .unwrap_err();
        assert!(
            cpu_sit_err.to_string().contains("--prefix-spill-dir requires --device vk"),
            "unexpected err: {cpu_sit_err}"
        );

        // Spill to RAII guard dir
        let guard = SpillRunGuard::create(&spill_root, &src, Some(&td.path().join("out_ok")), false).unwrap();
        let run_dir = guard.path().to_path_buf();
        let p_r = run_dir.join("p_r.pfx");
        let p_d = run_dir.join("p_d.pfx");
        write_prefix_spill_file(&p_r, &pref_r).unwrap();
        write_prefix_spill_file(&p_d, &pref_d).unwrap();

        let cfg = InklingDualSitConfig {
            k_layers: 1,
            loop_passes: 2,
            lr_reasoning: 1e-3,
            lr_deterministic: 1e-3,
            wd: 0.0,
            grad_accum: 1,
            max_grad_norm: 1.0,
            warmup_steps: 1,
            total_steps: 2,
            max_seq: 32,
            checkpoint: false,
        };

        let out_ram = td.path().join("out_ram");
        let sum_ram = run_inkling_dual_sit_with_entries(
            &mut tp_ref,
            &dual_ref,
            std::slice::from_ref(&row_r),
            std::slice::from_ref(&row_d),
            Some(&[PrefixEntry::Ram(Arc::new(pref_r.clone()))]),
            Some(&[PrefixEntry::Ram(Arc::new(pref_d.clone()))]),
            &cfg,
            Some(&out_ram),
        )
        .unwrap();

        let mut tp_spill = Tape::new(CpuDevice::<f32>::new());
        let dual_spill = InklingDualFinalBody::from_body(&mut tp_spill, body, 1, true).unwrap();
        let out_spill = td.path().join("out_spill");
        let sum_spill = run_inkling_dual_sit_with_entries(
            &mut tp_spill,
            &dual_spill,
            std::slice::from_ref(&row_r),
            std::slice::from_ref(&row_d),
            Some(&[PrefixEntry::Spilled(p_r.clone())]),
            Some(&[PrefixEntry::Spilled(p_d.clone())]),
            &cfg,
            Some(&out_spill),
        )
        .unwrap();

        assert_eq!(sum_ram.mean_ce_reasoning.to_bits(), sum_spill.mean_ce_reasoning.to_bits());
        assert_eq!(
            sum_ram.mean_ce_deterministic.to_bits(),
            sum_spill.mean_ce_deterministic.to_bits()
        );
        // Saved safetensors weights match bit-for-bit for every tensor (independent of header map key order)
        let b_ram = fs::read(out_ram.join("dual_final_inkling.safetensors")).unwrap();
        let b_spill = fs::read(out_spill.join("dual_final_inkling.safetensors")).unwrap();
        let st_ram = SafeTensors::deserialize(&b_ram).unwrap();
        let st_spill = SafeTensors::deserialize(&b_spill).unwrap();
        assert_eq!(st_ram.len(), st_spill.len());
        for (name, t_ram) in st_ram.tensors() {
            let t_spill = st_spill.tensor(&name).unwrap();
            assert_eq!(t_ram.shape(), t_spill.shape(), "shape mismatch on {name}");
            assert_eq!(t_ram.dtype(), t_spill.dtype(), "dtype mismatch on {name}");
            assert_eq!(t_ram.data(), t_spill.data(), "bit mismatch on {name}");
        }

        // Eval parity (RAM vs Spilled)
        let ev_ram = eval_inkling_dual_rows_with_entries(
            &mut tp_ref,
            &dual_ref,
            std::slice::from_ref(&row_d),
            Some(&[PrefixEntry::Ram(Arc::new(pref_d))]),
            FinalBranch::Deterministic,
            2,
            None,
        )
        .unwrap();
        let ev_spill = eval_inkling_dual_rows_with_entries(
            &mut tp_spill,
            &dual_spill,
            std::slice::from_ref(&row_d),
            Some(&[PrefixEntry::Spilled(p_d)]),
            FinalBranch::Deterministic,
            2,
            None,
        )
        .unwrap();
        assert_eq!(ev_ram.mean_nll.to_bits(), ev_spill.mean_nll.to_bits());

        // Drop cleans up run_dir automatically
        assert!(run_dir.is_dir());
        drop(guard);
        assert!(!run_dir.exists(), "SpillRunGuard must remove run dir on drop");

        // keep=true preserves run_dir on drop
        let guard_keep = SpillRunGuard::create(&spill_root, &src, None, true).unwrap();
        let kept_dir = guard_keep.path().to_path_buf();
        drop(guard_keep);
        assert!(kept_dir.is_dir(), "keep=true must preserve spill run dir");

        // Verify spilled host-RAM math fits 16 GiB discrete workstation
        let (p1_spill, p2_spill) = two_phase_host_ram_need_gib(false, 12, 6, 12, 5.5, 0.05);
        assert!(p1_spill + 8.0 < 16.0 && p2_spill + 8.0 < 16.0);
    }

    #[test]
    fn inkling_dual_sit_freeze_reasoning_keeps_final1_bit_identical_and_trains_final2() {
        let cfg = tiny_inkling_cfg();
        let body = synthetic_tiny_inkling(&cfg, 4242);
        let r_row = TokenizedRow { ids: vec![1, 2, 3, 4, 5, 6], lo: 3, weight: 1.0 };
        let d_row = TokenizedRow { ids: vec![1, 2, 3, 7, 8, 9], lo: 3, weight: 1.0 };

        let mut tape = Tape::new(CpuDevice::<f32>::new());
        let dual = InklingDualFinalBody::from_body(&mut tape, body.clone(), 2, true).unwrap();

        // Snapshot EVERY Final 1 (Reasoning) parameter bit-for-bit before training
        let r_before: Vec<Vec<u64>> = dual
            .exit
            .branch_params(FinalBranch::Reasoning)
            .iter()
            .map(|p| tape.read(p).unwrap().into_iter().map(f64::to_bits).collect())
            .collect();
        let d_before: Vec<Vec<u64>> = dual
            .exit
            .branch_params(FinalBranch::Deterministic)
            .iter()
            .map(|p| tape.read(p).unwrap().into_iter().map(f64::to_bits).collect())
            .collect();

        // Both lr == 0 fails closed
        let bad_both = InklingDualSitConfig {
            k_layers: 2,
            loop_passes: 2,
            lr_reasoning: 0.0,
            lr_deterministic: 0.0,
            ..InklingDualSitConfig::default()
        };
        assert!(bad_both.validate(&cfg).is_err());

        // Frozen Reasoning with empty Track D fails closed
        let freeze_cfg = InklingDualSitConfig {
            k_layers: 2,
            loop_passes: 2,
            lr_reasoning: 0.0,
            lr_deterministic: 5e-2,
            grad_accum: 1,
            warmup_steps: 1,
            total_steps: 4,
            checkpoint: false,
            ..InklingDualSitConfig::default()
        };
        assert!(freeze_cfg.reasoning_frozen());
        assert!(!freeze_cfg.deterministic_frozen());
        assert!(run_inkling_dual_sit(&mut tape, &dual, &[r_row.clone()], &[], &freeze_cfg, None).is_err());

        let out_dir = std::env::temp_dir().join(format!(
            "inkling-freeze-r-{}-{}",
            std::process::id(),
            INKLING_DUAL_SEQ.fetch_add(1, Ordering::Relaxed)
        ));
        // Even with non-empty r_rows supplied, lr_reasoning=0 skips Track R completely and saves bit-identical Final 1
        let sum = run_inkling_dual_sit(
            &mut tape,
            &dual,
            &[r_row],
            &[d_row],
            &freeze_cfg,
            Some(&out_dir),
        )
        .unwrap();
        assert!(sum.reasoning_frozen);
        assert_eq!(sum.reasoning_steps, 0);
        assert_eq!(sum.reasoning_rows, 0);
        assert_eq!(sum.mean_ce_reasoning, 0.0);
        assert_eq!(sum.deterministic_steps, 4);
        assert_eq!(sum.deterministic_rows, 4);
        assert!(sum.mean_ce_deterministic.is_finite());

        // Verify Final 1 is BIT-IDENTICAL in tape and Final 2 moved cleanly
        let r_after: Vec<Vec<u64>> = dual
            .exit
            .branch_params(FinalBranch::Reasoning)
            .iter()
            .map(|p| tape.read(p).unwrap().into_iter().map(f64::to_bits).collect())
            .collect();
        assert_eq!(r_before, r_after, "Frozen Final 1 parameters must remain bit-identical");

        let d_after: Vec<Vec<u64>> = dual
            .exit
            .branch_params(FinalBranch::Deterministic)
            .iter()
            .map(|p| tape.read(p).unwrap().into_iter().map(f64::to_bits).collect())
            .collect();
        assert_ne!(d_before, d_after, "Active Final 2 parameters must train when Final 1 is frozen");

        // Verify saved safetensors checkpoint round-trips Final 1 bit-identical to base body
        let ckpt_path = out_dir.join("dual_final_inkling.safetensors");
        let base_snap = InklingDualTailSnapshot::from_body(&body, 2).unwrap();
        let saved_snap = load_inkling_dual_snapshot(&body, 2, &ckpt_path).unwrap();
        assert_eq!(
            base_snap.reasoning.norm.to_f32(),
            saved_snap.reasoning.norm.to_f32(),
            "Saved Final 1 norm must match base model bit-for-bit"
        );
        assert_eq!(
            base_snap.reasoning.final_query.to_f32(),
            saved_snap.reasoning.final_query.to_f32(),
            "Saved Final 1 final_query must match base model bit-for-bit"
        );
        assert_ne!(
            base_snap.deterministic.norm.to_f32(),
            saved_snap.deterministic.norm.to_f32(),
            "Saved Final 2 norm must reflect trained divergence"
        );
        let _ = fs::remove_dir_all(&out_dir);
    }
}
