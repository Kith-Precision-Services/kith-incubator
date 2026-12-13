// SPDX-License-Identifier: Apache-2.0
//! Pure-Rust Stage 2 Dual-Final Divergence Trainer (`small-dual-sit`) and
//! shared-prefix KV-cached `DualFinalSmallGenerator` for `serve-small`.
//!
//! Architecture:
//! - Frozen shared prefix trunk `0 .. L - k - 1` (`k in {1, 2}`)
//! - Physically isolated `FinalBranch::Reasoning` (trained on `with_traces` rows) and
//!   `FinalBranch::Deterministic` (trained purely on plain no-trace `no_traces` rows)
//! - Disjoint `AdamW` optimizer state per branch + finite-gradient guard before every step
//! - `Tape::checkpoint` on exit blocks + canonical safetensors save/load
//!   (`blk.{il}.{reasoning,deterministic}.*`, `output_norm.{reasoning,deterministic}.weight`)
//! - `DualFinalSmallGenerator` implements `SmallGenerator` on a dedicated single-owner engine
//!   thread (zero `unsafe`), caching the shared prefix KV (`0 .. L - k - 1`) in `LoopKvCache`
//!   so switching or escalating between branches reuses prefix KV without re-running trunk prefix.

use std::collections::{BTreeMap, HashMap};
use std::fs::{self, File};
use std::io::{BufRead, BufReader};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::path::Path;
use std::rc::Rc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{mpsc, Arc, Mutex};
use std::thread::{self, JoinHandle};

use anyhow::{anyhow, bail, Context, Result};
use safetensors::tensor::{Dtype as StDtype, SafeTensors, TensorView};
use serde::{Deserialize, Serialize};
use tokenizers::Tokenizer;

use crate::core::{DType, Device, Op, Tape, Tensor};
use crate::cpu::CpuDevice;
use crate::gpt_oss::body::GptOssLayer;
use crate::round::adamw::{clip_grad_norm, lr_at, AdamW};

use super::config::FinalBranch;
use super::dual_final::{DualFinalBody, DualFinalExit};
use super::graph::ChartPack;
use super::nano_bridge::{GeneratedTurn, SmallGenerator};
use super::serve::{ChatTurnPlan, SmallChatRequest};
use super::sit::{
    encode_harmony_prompt, forward_layer_kv, rms_weighted, yarn_cos_sin_slice, HarmonyTokens,
    LayerKv, LoopKvCache, Rung0Row,
};

const MAX_GEN_TOKENS: usize = 4096;

static DUAL_SIT_SEQ: AtomicU64 = AtomicU64::new(0);

fn uniq_name(prefix: &str) -> String {
    let n = DUAL_SIT_SEQ.fetch_add(1, Ordering::Relaxed);
    format!("{prefix}_{n}")
}

// ---------------------------------------------------------------------------
// Configuration & Summary
// ---------------------------------------------------------------------------

/// Configuration for Stage 2 Dual-Final Divergence training (`k_layers in {1, 2}`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DualFinalSitConfig {
    /// Number of final exit layers cloned into physically disjoint branches (`1` or `2`).
    pub k_layers: usize,
    /// Peak learning rate for `FinalBranch::Reasoning` (`with_traces`).
    pub lr_reasoning: f64,
    /// Peak learning rate for `FinalBranch::Deterministic` (`no_traces`).
    pub lr_deterministic: f64,
    /// Decoupled AdamW weight decay (`>= 0`).
    pub wd: f64,
    /// Microbatches accumulated per optimizer step per branch (`>= 1`).
    pub grad_accum: usize,
    /// Global L2 gradient clipping threshold (`> 0`).
    pub max_grad_norm: f64,
    /// Linear warmup optimizer steps per branch.
    pub warmup_steps: u64,
    /// Optimizer steps per branch (`0` = one pass over each track's rows / `grad_accum`).
    pub total_steps: u64,
    /// Maximum sequence length (`0` = unbounded).
    pub max_seq: usize,
    /// Enable `Tape::checkpoint` across exit blocks during backward.
    pub checkpoint: bool,
}

impl Default for DualFinalSitConfig {
    fn default() -> Self {
        Self {
            k_layers: 1,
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

impl DualFinalSitConfig {
    pub fn validate(&self, n_layers: usize) -> Result<()> {
        if !(1..=2).contains(&self.k_layers) || self.k_layers >= n_layers {
            bail!(
                "dual_sit.k_layers ({}) must be 1 or 2 and < n_layers ({n_layers})",
                self.k_layers
            );
        }
        if !self.lr_reasoning.is_finite() || self.lr_reasoning <= 0.0 {
            bail!(
                "dual_sit.lr_reasoning must be finite > 0, got {}",
                self.lr_reasoning
            );
        }
        if !self.lr_deterministic.is_finite() || self.lr_deterministic <= 0.0 {
            bail!(
                "dual_sit.lr_deterministic must be finite > 0, got {}",
                self.lr_deterministic
            );
        }
        if !self.wd.is_finite() || self.wd < 0.0 {
            bail!("dual_sit.wd must be finite >= 0, got {}", self.wd);
        }
        if self.grad_accum == 0 {
            bail!("dual_sit.grad_accum must be >= 1");
        }
        if !self.max_grad_norm.is_finite() || self.max_grad_norm <= 0.0 {
            bail!(
                "dual_sit.max_grad_norm must be finite > 0, got {}",
                self.max_grad_norm
            );
        }
        Ok(())
    }
}

/// Metrics returned by `run_dual_final_sit`.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct DualSitSummary {
    pub k_layers: usize,
    pub start_layer: usize,
    pub reasoning_steps: u64,
    pub deterministic_steps: u64,
    pub reasoning_rows: usize,
    pub deterministic_rows: usize,
    pub skipped_non_finite_reasoning: u64,
    pub skipped_non_finite_deterministic: u64,
    pub mean_ce_reasoning: f64,
    pub mean_ce_deterministic: f64,
}

// ---------------------------------------------------------------------------
// Canonical Safetensors Save / Load for DualFinalExit
// ---------------------------------------------------------------------------

const LAYER_PARAM_SUFFIXES: [&str; 16] = [
    "attn_norm.weight",
    "post_attention_norm.weight",
    "attn_q.weight",
    "attn_k.weight",
    "attn_v.weight",
    "attn_output.weight",
    "attn_q.bias",
    "attn_k.bias",
    "attn_v.bias",
    "attn_output.bias",
    "attn_sinks.weight",
    "ffn_gate_inp.weight",
    "ffn_gate_inp.bias",
    "ffn_gate_exps.bias",
    "ffn_up_exps.bias",
    "ffn_down_exps.bias",
];

fn layer_named_params<'a>(l: &'a GptOssLayer, branch: FinalBranch) -> Vec<(String, &'a Tensor)> {
    let pref = branch.block_prefix(l.il);
    let tensors = [
        &l.attn_norm,
        &l.post_norm,
        &l.wq,
        &l.wk,
        &l.wv,
        &l.wo,
        &l.bq,
        &l.bk,
        &l.bv,
        &l.bo,
        &l.sinks,
        &l.router,
        &l.router_b,
        &l.exp_b_gate,
        &l.exp_b_up,
        &l.exp_b_down,
    ];
    LAYER_PARAM_SUFFIXES
        .iter()
        .zip(tensors)
        .map(|(suf, t)| (format!("{pref}.{suf}"), t))
        .collect()
}

/// Ordered canonical `(tensor_name, &Tensor)` list for one exit branch (`16 * k_layers + 1`).
pub fn named_branch_params(exit: &DualFinalExit, branch: FinalBranch) -> Vec<(String, &Tensor)> {
    let mut out = Vec::with_capacity(exit.k_layers * 16 + 1);
    for l in exit.layers_for(branch) {
        out.extend(layer_named_params(l, branch));
    }
    out.push((branch.output_norm_name(), exit.out_norm_for(branch)));
    out
}

/// Save both `FinalBranch::Reasoning` and `FinalBranch::Deterministic` trainable F32 parameters
/// to a canonical `safetensors` checkpoint (`blk.{il}.{reasoning,deterministic}.*`,
/// `output_norm.{reasoning,deterministic}.weight`) via atomic write-and-rename.
pub fn save_dual_final_safetensors<D: Device + 'static>(
    tape: &Tape<D>,
    exit: &DualFinalExit,
    path: &Path,
) -> Result<()> {
    let mut owned: BTreeMap<String, (Vec<usize>, Vec<u8>)> = BTreeMap::new();
    for branch in [FinalBranch::Reasoning, FinalBranch::Deterministic] {
        for (name, t) in named_branch_params(exit, branch) {
            let vals = tape.read(t).map_err(|e| anyhow!("read {name}: {e}"))?;
            let mut bytes = Vec::with_capacity(vals.len() * 4);
            for v in vals {
                let f = v as f32;
                if !f.is_finite() {
                    bail!("save_dual_final_safetensors: non-finite weight in {name}");
                }
                bytes.extend_from_slice(&f.to_le_bytes());
            }
            owned.insert(name, (t.shape.to_vec(), bytes));
        }
    }

    let views: Vec<(String, TensorView<'_>)> = owned
        .iter()
        .map(|(name, (sh, bytes))| {
            TensorView::new(StDtype::F32, sh.clone(), bytes)
                .map(|tv| (name.clone(), tv))
                .map_err(|e| anyhow!("tensor view {name}: {e}"))
        })
        .collect::<Result<Vec<_>>>()?;

    let mut meta = HashMap::new();
    meta.insert("format".to_string(), "dual-final-exit-v1".to_string());
    meta.insert("k_layers".to_string(), exit.k_layers.to_string());
    meta.insert("start_layer".to_string(), exit.start_layer.to_string());

    let serialized = safetensors::tensor::serialize(views, Some(meta))
        .map_err(|e| anyhow!("serialize dual-final safetensors: {e}"))?;

    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)
                .with_context(|| format!("create dir {}", parent.display()))?;
        }
    }
    let tmp = path.with_extension("safetensors.tmp");
    fs::write(&tmp, &serialized).with_context(|| format!("write {}", tmp.display()))?;
    fs::rename(&tmp, path)
        .with_context(|| format!("rename {} -> {}", tmp.display(), path.display()))?;
    Ok(())
}

/// Load canonical `DualFinalExit` parameters from a `safetensors` checkpoint onto `tape.dev`.
/// Fails closed on missing tensor, wrong dtype, wrong shape, or non-finite weight.
pub fn load_dual_final_safetensors<D: Device + 'static>(
    tape: &mut Tape<D>,
    exit: &DualFinalExit,
    path: &Path,
) -> Result<()> {
    let raw = fs::read(path).with_context(|| format!("read {}", path.display()))?;
    let st = SafeTensors::deserialize(&raw)
        .map_err(|e| anyhow!("parse safetensors {}: {e}", path.display()))?;

    // Validate ALL tensors before uploading any so failed load leaves device weights untouched
    let mut staged: Vec<(&Tensor, Vec<f64>)> = Vec::with_capacity(2 * (exit.k_layers * 16 + 1));
    for branch in [FinalBranch::Reasoning, FinalBranch::Deterministic] {
        for (name, t) in named_branch_params(exit, branch) {
            let view = st
                .tensor(&name)
                .map_err(|_| anyhow!("dual-final checkpoint missing tensor {name:?}"))?;
            if view.dtype() != StDtype::F32 {
                bail!(
                    "dual-final tensor {name:?} expected F32, got {:?}",
                    view.dtype()
                );
            }
            if view.shape() != t.shape.as_slice() {
                bail!(
                    "dual-final tensor {name:?} shape {:?} != expected {:?}",
                    view.shape(),
                    t.shape
                );
            }
            let bytes = view.data();
            let mut vals = Vec::with_capacity(bytes.len() / 4);
            for ch in bytes.chunks_exact(4) {
                let f = f32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]);
                if !f.is_finite() {
                    bail!("dual-final tensor {name:?} contains non-finite value {f}");
                }
                vals.push(f as f64);
            }
            staged.push((t, vals));
        }
    }

    for (t, vals) in staged {
        tape.dev
            .upload(t, &vals)
            .map_err(|e| anyhow!("upload dual-final tensor: {e}"))?;
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Disjoint Dual-Final Trainer
// ---------------------------------------------------------------------------

/// Shared prompt prefix encoder used identically by Track R, Track D, and `DualFinalSmallGenerator`
/// (`effort = "auto"`, `open_final_channel = false`, ending right at `<|start|>assistant` so both
/// branches share the exact prefix KV cache and `turn_start_pos` sits right where `<think>`/`analysis` opens).
pub fn encode_dual_shared_prompt(tok: &Tokenizer, prompt: &str) -> Result<Vec<u32>> {
    let ids = encode_harmony_prompt(tok, prompt, "auto", false)?;
    if ids.is_empty() {
        bail!("encoded empty shared prompt");
    }
    Ok(ids)
}

fn encode_plain_tokens(tok: &Tokenizer, s: &str) -> Result<Vec<u32>> {
    let enc = tok
        .encode(s, false)
        .map_err(|e| anyhow!("tokenizer encode failed: {e}"))?;
    Ok(enc.get_ids().to_vec())
}

/// One row from `track_r_with_traces.jsonl` or `track_d_no_traces.jsonl` for Stage 2 Dual-Final training.
#[derive(Clone, Debug, Deserialize)]
pub struct DualTrackRow {
    #[serde(default)]
    pub id: String,
    #[serde(default)]
    pub prompt: String,
    /// Required on Track R (`FinalBranch::Reasoning`) text rows; omitted/ignored on Track D.
    #[serde(default)]
    pub reasoning: Option<String>,
    /// Target final answer (`String` or compact JSON value).
    #[serde(default, alias = "reference_solution", alias = "completion", alias = "answer")]
    pub response: Option<serde_json::Value>,
    /// Optional pre-tokenized prompt IDs (overrides text prompt when non-empty).
    #[serde(default)]
    pub prompt_ids: Vec<u32>,
    /// Optional pre-tokenized turn IDs (overrides text target when non-empty).
    #[serde(default)]
    pub turn_ids: Vec<u32>,
    /// Optional pre-tokenized combined IDs with split offset `lo`.
    #[serde(default)]
    pub ids: Vec<u32>,
    #[serde(default)]
    pub lo: usize,
    #[serde(default = "default_one_f64")]
    pub weight: f64,
}

fn default_one_f64() -> f64 {
    1.0
}

impl DualTrackRow {
    pub fn response_text(&self) -> Option<String> {
        match self.response.as_ref()? {
            serde_json::Value::String(s) => Some(s.clone()),
            serde_json::Value::Null => None,
            other => serde_json::to_string(other).ok(),
        }
    }

    /// Encode this row for `branch` using the EXACT shared prompt prefix (`encode_dual_shared_prompt`):
    /// - `FinalBranch::Reasoning` (Track R): requires non-empty `reasoning` and emits
    ///   `<|channel|>analysis<|message|>{reasoning}<|end|><|start|>assistant<|channel|>final<|message|>{response}<|return|>`
    ///   (or `<think>\n{reasoning}\n</think>\n{response}` for non-Harmony tokenizers).
    /// - `FinalBranch::Deterministic` (Track D): emits `<|channel|>final<|message|>{response}<|return|>`
    ///   (or `{response}` for non-Harmony tokenizers) with ZERO thinking tokens.
    pub fn to_tokenized(
        &self,
        branch: FinalBranch,
        tok: Option<&Tokenizer>,
        max_seq: usize,
        vocab: usize,
    ) -> Result<TokenizedRow> {
        let (full, lo) = if !self.ids.is_empty() && self.lo > 0 && self.lo < self.ids.len() {
            let mut v = self.ids.clone();
            if max_seq > 0 && v.len() > max_seq {
                if self.lo + 1 >= max_seq {
                    bail!("row {}: lo={} >= max_seq={}", self.id, self.lo, max_seq);
                }
                v.truncate(max_seq);
            }
            (v, self.lo)
        } else if !self.prompt_ids.is_empty() && !self.turn_ids.is_empty() {
            let mut v = self.prompt_ids.clone();
            let lo = v.len();
            let mut turn = self.turn_ids.clone();
            if max_seq > 0 && lo + turn.len() > max_seq {
                if lo + 1 >= max_seq {
                    bail!("row {}: prompt_ids={} >= max_seq={}", self.id, lo, max_seq);
                }
                turn.truncate(max_seq - lo);
            }
            v.extend_from_slice(&turn);
            (v, lo)
        } else {
            let t = tok.ok_or_else(|| anyhow!("row {}: tokenizer required for text rows", self.id))?;
            let ans = self
                .response_text()
                .filter(|s| !s.is_empty())
                .ok_or_else(|| anyhow!("row {}: missing non-empty response/reference_solution", self.id))?;
            let mut full = encode_dual_shared_prompt(t, &self.prompt)?;
            let lo = full.len();

            let mut tgt: Vec<u32> = Vec::new();
            match branch {
                FinalBranch::Reasoning => {
                    let reas = self
                        .reasoning
                        .as_deref()
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                        .ok_or_else(|| {
                            anyhow!(
                                "Track R row {} missing non-empty 'reasoning' trace (refusing silent drop)",
                                self.id
                            )
                        })?;
                    if let Some(ht) = HarmonyTokens::from_tokenizer(t) {
                        tgt.push(ht.channel);
                        tgt.extend(encode_plain_tokens(t, "analysis")?);
                        tgt.push(ht.message);
                        tgt.extend(encode_plain_tokens(t, reas)?);
                        tgt.push(ht.end);
                        tgt.push(ht.start);
                        tgt.extend(encode_plain_tokens(t, "assistant")?);
                        tgt.push(ht.channel);
                        tgt.extend(encode_plain_tokens(t, "final")?);
                        tgt.push(ht.message);
                        tgt.extend(encode_plain_tokens(t, &ans)?);
                        tgt.push(ht.ret);
                    } else {
                        let combined = format!("<think>\n{reas}\n</think>\n{ans}");
                        tgt.extend(encode_plain_tokens(t, &combined)?);
                    }
                }
                FinalBranch::Deterministic => {
                    if let Some(ht) = HarmonyTokens::from_tokenizer(t) {
                        tgt.push(ht.channel);
                        tgt.extend(encode_plain_tokens(t, "final")?);
                        tgt.push(ht.message);
                        tgt.extend(encode_plain_tokens(t, &ans)?);
                        tgt.push(ht.ret);
                    } else {
                        tgt.extend(encode_plain_tokens(t, &ans)?);
                    }
                }
            }
            if tgt.is_empty() {
                bail!("row {}: encoded empty target sequence", self.id);
            }
            if max_seq > 0 && lo + tgt.len() > max_seq {
                if lo + 1 >= max_seq {
                    bail!("row {}: prompt len {lo} leaves no room under max_seq {max_seq}", self.id);
                }
                tgt.truncate(max_seq - lo);
            }
            full.extend_from_slice(&tgt);
            (full, lo)
        };

        let out = TokenizedRow {
            ids: full,
            lo,
            weight: self.weight,
        };
        out.validate(vocab, &self.id)?;
        Ok(out)
    }
}

pub fn load_dual_track_rows(path: &Path) -> Result<Vec<DualTrackRow>> {
    let f = File::open(path).with_context(|| format!("open {}", path.display()))?;
    let mut rows = Vec::new();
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
        rows.push(r);
    }
    if rows.is_empty() {
        bail!("loaded 0 rows from {}", path.display());
    }
    Ok(rows)
}

/// Pre-tokenized `(full_ids, lo)` row where `full_ids[lo..]` are the supervised turn tokens.
#[derive(Clone, Debug)]
pub struct TokenizedRow {
    pub ids: Vec<u32>,
    pub lo: usize,
    pub weight: f64,
}

impl TokenizedRow {
    pub fn validate(&self, vocab: usize, label: &str) -> Result<()> {
        if self.ids.len() < 2 || self.lo == 0 || self.lo >= self.ids.len() {
            bail!(
                "{label}: invalid token split (len={}, lo={})",
                self.ids.len(),
                self.lo
            );
        }
        for &id in &self.ids {
            if (id as usize) >= vocab {
                bail!("{label}: token id {id} >= vocab {vocab}");
            }
        }
        if !self.weight.is_finite() || self.weight <= 0.0 {
            bail!("{label}: weight must be finite > 0, got {}", self.weight);
        }
        Ok(())
    }

    pub fn from_rung0(
        row: &Rung0Row,
        tok: Option<&Tokenizer>,
        effort: &str,
        max_seq: usize,
        vocab: usize,
    ) -> Result<Self> {
        let (ids, lo) = row.resolve_ids(tok, effort, max_seq)?;
        let out = Self {
            ids,
            lo,
            weight: row.weight as f64,
        };
        out.validate(vocab, &format!("row {}", row.id))?;
        Ok(out)
    }
}

/// Stateful per-branch AdamW + gradient accumulator (strictly disjoint per `FinalBranch`).
struct BranchOpt {
    branch: FinalBranch,
    params: Vec<Tensor>,
    adam: AdamW,
    acc: Vec<Vec<f32>>,
    accum_count: usize,
    steps_done: u64,
    skipped_non_finite: u64,
}

impl BranchOpt {
    fn new(exit: &DualFinalExit, branch: FinalBranch, wd: f64) -> Self {
        let params: Vec<Tensor> = exit
            .branch_params(branch)
            .into_iter()
            .cloned()
            .collect();
        let sizes: Vec<usize> = params.iter().map(|t| t.numel()).collect();
        let acc = sizes.iter().map(|&n| vec![0.0f32; n]).collect();
        Self {
            branch,
            params,
            adam: AdamW::with_weight_decay(&sizes, wd),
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

    /// Accumulate gradients from `tape` for ONLY this branch, verifying the inactive branch
    /// received exact `None` gradient on `tape`.
    fn accumulate<D: Device + 'static>(
        &mut self,
        tape: &Tape<D>,
        exit: &DualFinalExit,
    ) -> Result<()> {
        let other = match self.branch {
            FinalBranch::Reasoning => FinalBranch::Deterministic,
            FinalBranch::Deterministic => FinalBranch::Reasoning,
        };
        for p in exit.branch_params(other) {
            if tape.grad(p).is_some() {
                bail!(
                    "dual_sit invariant violated: inactive branch {:?} received non-empty grad during {:?} step",
                    other,
                    self.branch
                );
            }
        }
        for (i, p) in self.params.iter().enumerate() {
            if let Some(g_t) = tape.grad(p) {
                let gv = tape.read(&g_t).map_err(|e| anyhow!("read grad: {e}"))?;
                for (a, &v) in self.acc[i].iter_mut().zip(&gv) {
                    *a += v as f32;
                }
            }
        }
        self.accum_count += 1;
        Ok(())
    }

    /// Apply finite-grad guard, mean-scale over `accum_count`, global L2 grad clip, and
    /// AdamW step ONLY to this branch's tensors.
    fn apply_step<D: Device + 'static>(
        &mut self,
        tape: &mut Tape<D>,
        peak_lr: f64,
        warmup: u64,
        total_steps: u64,
        max_grad_norm: f64,
    ) -> Result<bool> {
        if self.accum_count == 0 {
            return Ok(false);
        }
        let inv = 1.0 / (self.accum_count as f32);
        for g in &mut self.acc {
            for x in g.iter_mut() {
                *x *= inv;
            }
        }
        let all_finite = self
            .acc
            .iter()
            .flat_map(|g| g.iter())
            .all(|x| x.is_finite());
        if !all_finite {
            eprintln!(
                "small-dual-sit: WARNING non-finite gradient on {:?} at step={}; skipping step to protect AdamW moments",
                self.branch,
                self.steps_done + 1
            );
            self.skipped_non_finite += 1;
            self.zero_acc();
            return Ok(false);
        }

        {
            let mut slices: Vec<&mut [f32]> =
                self.acc.iter_mut().map(|v| v.as_mut_slice()).collect();
            let _norm = clip_grad_norm(&mut slices, max_grad_norm);
        }

        let next_step = self.steps_done + 1;
        let lr = lr_at(next_step, peak_lr, warmup, total_steps.max(1));
        let mut weights: Vec<Vec<f32>> = Vec::with_capacity(self.params.len());
        for p in &self.params {
            let w64 = tape.read(p).map_err(|e| anyhow!("read param: {e}"))?;
            weights.push(w64.into_iter().map(|x| x as f32).collect());
        }
        {
            let mut p_slices: Vec<&mut [f32]> =
                weights.iter_mut().map(|v| v.as_mut_slice()).collect();
            let g_slices: Vec<&[f32]> = self.acc.iter().map(|v| v.as_slice()).collect();
            self.adam.step(&mut p_slices, &g_slices, lr);
        }
        for (p, w32) in self.params.iter().zip(&weights) {
            let w64: Vec<f64> = w32.iter().map(|&x| x as f64).collect();
            tape.dev
                .upload(p, &w64)
                .map_err(|e| anyhow!("upload updated param: {e}"))?;
        }
        self.steps_done += 1;
        self.zero_acc();
        Ok(true)
    }
}

/// Forward + backward ONE row on `branch` (frozen shared prefix `0 .. L-k-1`, `Tape::checkpoint`
/// on exit blocks, target-only CE on `lo..len`). Returns `ce_loss`.
fn microbatch_row<D: Device + 'static>(
    tape: &mut Tape<D>,
    dual: &DualFinalBody,
    branch: FinalBranch,
    row: &TokenizedRow,
    cfg: &DualFinalSitConfig,
    opt: &mut BranchOpt,
) -> Result<f64> {
    let t_in = row.ids.len() - 1;
    let in_ids = &row.ids[..t_in];
    let shift_targets = &row.ids[1..]; // shift_targets[pos] = next token at pos

    // 1. Frozen shared prefix `0 .. L-k-1` (zero grad)
    let prefix_vals = dual
        .forward_shared_prefix(tape, in_ids)
        .map_err(|e| anyhow!("shared prefix forward: {e}"))?;
    let p_f64: Vec<f64> = prefix_vals.iter().map(|&x| x as f64).collect();
    let p_in = tape
        .input(
            &uniq_name("dual_sit_pref"),
            &[t_in, dual.trunk.cfg.hidden],
            DType::F32,
            &p_f64,
        )
        .map_err(|e| anyhow!("upload prefix hidden: {e}"))?;

    // 2. Active branch exit layers (`L-k .. L-1` + `output_norm.{branch}.weight`)
    let h_norm = dual
        .forward_branch(tape, &p_in, branch, cfg.checkpoint)
        .map_err(|e| anyhow!("forward branch {:?}: {e}", branch))?;

    // 3. Target-only CE on turn positions `(lo - 1) .. t_in`
    let turn_start_pos = row.lo - 1;
    let turn_positions: Vec<u32> = (turn_start_pos..t_in).map(|p| p as u32).collect();
    let turn_targets: Vec<u32> = shift_targets[turn_start_pos..t_in].to_vec();
    let n_turn = turn_targets.len();

    let h_turn = tape
        .op(
            Op::GetRows {
                ids: Rc::from(turn_positions),
            },
            &[&h_norm],
        )
        .map_err(|e| anyhow!("gather turn hidden: {e}"))?;
    let chunk = n_turn.clamp(1, 32);
    let lp = tape
        .op(
            Op::LeanHead {
                targets: Rc::from(turn_targets),
                chunk,
                cap: None,
            },
            &[&h_turn, &dual.exit.lm_head],
        )
        .map_err(|e| anyhow!("lean head CE: {e}"))?;
    let neg_lp = tape
        .op(Op::Scale(-row.weight), &[&lp])
        .map_err(|e| anyhow!("scale CE: {e}"))?;
    let ce_3 = tape
        .op(
            Op::Reshape {
                shape: Rc::from(vec![1usize, n_turn, 1]),
            },
            &[&neg_lp],
        )
        .map_err(|e| anyhow!("reshape CE: {e}"))?;
    let ce_m = tape
        .op(Op::MeanRows, &[&ce_3])
        .map_err(|e| anyhow!("mean CE: {e}"))?;
    let ce_1 = tape
        .op(Op::Reshape { shape: Rc::from(vec![1usize]) }, &[&ce_m])
        .map_err(|e| anyhow!("scalar CE: {e}"))?;
    let ce_val = tape.read(&ce_1).map_err(|e| anyhow!("read CE: {e}"))?[0];

    // 4. Backward + branch-isolated gradient accumulation (pure target CE on both tracks)
    tape.backward(&ce_1, Some(&[1.0]))
        .map_err(|e| anyhow!("backward {:?}: {e}", branch))?;
    opt.accumulate(tape, &dual.exit)?;
    tape.end_step().map_err(|e| anyhow!("end_step: {e}"))?;
    Ok(ce_val)
}

/// Run Stage 2 Dual-Final Divergence training over pre-tokenized `reasoning_rows` (`with_traces`)
/// and `deterministic_rows` (`no_traces`). Either track may be empty to train only one branch.
pub fn run_dual_final_sit<D: Device + 'static>(
    tape: &mut Tape<D>,
    dual: &DualFinalBody,
    reasoning_rows: &[TokenizedRow],
    deterministic_rows: &[TokenizedRow],
    cfg: &DualFinalSitConfig,
    out_dir: Option<&Path>,
) -> Result<DualSitSummary> {
    cfg.validate(dual.trunk.cfg.n_layers)?;
    if dual.exit.k_layers != cfg.k_layers {
        bail!(
            "dual.exit.k_layers ({}) != cfg.k_layers ({})",
            dual.exit.k_layers,
            cfg.k_layers
        );
    }
    if reasoning_rows.is_empty() && deterministic_rows.is_empty() {
        bail!("dual_sit requires at least one non-empty training track");
    }
    let vocab = dual.trunk.cfg.vocab;
    for (i, r) in reasoning_rows.iter().enumerate() {
        r.validate(vocab, &format!("reasoning_rows[{i}]"))?;
    }
    for (i, r) in deterministic_rows.iter().enumerate() {
        r.validate(vocab, &format!("deterministic_rows[{i}]"))?;
    }

    let mut opt_r = BranchOpt::new(&dual.exit, FinalBranch::Reasoning, cfg.wd);
    let mut opt_d = BranchOpt::new(&dual.exit, FinalBranch::Deterministic, cfg.wd);

    let r_target_steps = if reasoning_rows.is_empty() {
        0
    } else if cfg.total_steps > 0 {
        cfg.total_steps
    } else {
        (reasoning_rows.len().div_ceil(cfg.grad_accum)) as u64
    };
    let d_target_steps = if deterministic_rows.is_empty() {
        0
    } else if cfg.total_steps > 0 {
        cfg.total_steps
    } else {
        (deterministic_rows.len().div_ceil(cfg.grad_accum)) as u64
    };

    let mut r_ce_sum = 0.0f64;
    let mut r_row_cnt = 0usize;
    let mut d_ce_sum = 0.0f64;
    let mut d_row_cnt = 0usize;

    let mut r_idx = 0usize;
    let mut d_idx = 0usize;
    let max_rounds = r_target_steps.max(d_target_steps);

    for round in 0..max_rounds {
        if round < r_target_steps {
            for _ in 0..cfg.grad_accum {
                let row = &reasoning_rows[r_idx % reasoning_rows.len()];
                r_idx += 1;
                let ce =
                    microbatch_row(tape, dual, FinalBranch::Reasoning, row, cfg, &mut opt_r)?;
                r_ce_sum += ce;
                r_row_cnt += 1;
            }
            opt_r.apply_step(
                tape,
                cfg.lr_reasoning,
                cfg.warmup_steps,
                r_target_steps,
                cfg.max_grad_norm,
            )?;
        }

        if round < d_target_steps {
            for _ in 0..cfg.grad_accum {
                let row = &deterministic_rows[d_idx % deterministic_rows.len()];
                d_idx += 1;
                let ce = microbatch_row(
                    tape,
                    dual,
                    FinalBranch::Deterministic,
                    row,
                    cfg,
                    &mut opt_d,
                )?;
                d_ce_sum += ce;
                d_row_cnt += 1;
            }
            opt_d.apply_step(
                tape,
                cfg.lr_deterministic,
                cfg.warmup_steps,
                d_target_steps,
                cfg.max_grad_norm,
            )?;
        }
    }

    let summary = DualSitSummary {
        k_layers: dual.exit.k_layers,
        start_layer: dual.exit.start_layer,
        reasoning_steps: opt_r.steps_done,
        deterministic_steps: opt_d.steps_done,
        reasoning_rows: r_row_cnt,
        deterministic_rows: d_row_cnt,
        skipped_non_finite_reasoning: opt_r.skipped_non_finite,
        skipped_non_finite_deterministic: opt_d.skipped_non_finite,
        mean_ce_reasoning: if r_row_cnt > 0 {
            r_ce_sum / r_row_cnt as f64
        } else {
            0.0
        },
        mean_ce_deterministic: if d_row_cnt > 0 {
            d_ce_sum / d_row_cnt as f64
        } else {
            0.0
        },
    };

    if let Some(dir) = out_dir {
        fs::create_dir_all(dir).with_context(|| format!("create {}", dir.display()))?;
        save_dual_final_safetensors(tape, &dual.exit, &dir.join("dual-final.safetensors"))?;
        fs::write(
            dir.join("dual-sit-summary.json"),
            serde_json::to_string_pretty(&summary)?,
        )?;
    }

    Ok(summary)
}

// ---------------------------------------------------------------------------
// Shared-Prefix KV-Cached DualFinalSmallGenerator (implements SmallGenerator)
// ---------------------------------------------------------------------------

/// Cached shared prefix KV state (`0 .. start_layer - 1`) keyed by `(prompt_ids, loop_passes)`
/// so same-pass branches reuse prefix KV identically while different loop pass counts never alias.
struct SharedPrefixCache {
    prompt_ids: Vec<u32>,
    loop_passes: usize,
    kv: LoopKvCache,
    /// Hidden state entering `start_layer` for every prompt token (`[prompt_len, H]`).
    hidden_out: Vec<f64>,
}

/// Forward prefix layers `0 .. start_layer` using `kv` (updating `kv.prelude[0..start_layer]` and `kv.seq_len`),
/// returning the hidden state entering `start_layer` (`[q_len, H]`).
fn step_shared_prefix_kv<D: Device + 'static>(
    dual: &DualFinalBody,
    tape: &mut Tape<D>,
    token_ids: &[u32],
    kv: &mut LoopKvCache,
) -> Result<Vec<f64>> {
    let emb = dual
        .trunk
        .embed
        .as_ref()
        .ok_or_else(|| anyhow!("dual_final generator: embed not loaded"))?;
    let q_len = token_ids.len();
    let pos_offset = kv.seq_len;
    let cs_vals = yarn_cos_sin_slice(pos_offset, q_len, &dual.trunk.cfg);
    let cs = tape
        .input(
            &uniq_name("df_pref_cs"),
            &[q_len, dual.trunk.cfg.head_dim],
            DType::F32,
            &cs_vals,
        )
        .map_err(|e| anyhow!("{e}"))?;

    let mut x = tape
        .op(
            Op::GetRows {
                ids: Rc::from(token_ids.to_vec()),
            },
            &[emb],
        )
        .map_err(|e| anyhow!("{e}"))?;
    for il in 0..dual.exit.start_layer {
        x = forward_layer_kv(
            &dual.trunk.layers[&il],
            tape,
            &x,
            &cs,
            &dual.trunk.cfg,
            pos_offset,
            &mut kv.prelude[il],
            None,
            None,
            None,
            None,
        )?;
    }
    let h_vals = tape.read(&x).map_err(|e| anyhow!("{e}"))?;
    tape.end_step().map_err(|e| anyhow!("{e}"))?;
    kv.seq_len += q_len;
    Ok(h_vals)
}

/// Advance ONE branch's `k_layers` exit layers + `output_norm.{branch}.weight` + `lm_head` over
/// `prefix_hidden [q_len, H]` using branch-local `branch_kv` (`k_layers` slots), returning the
/// argmax next token ID for the last position.
fn step_branch_kv_argmax<D: Device + 'static>(
    dual: &DualFinalBody,
    tape: &mut Tape<D>,
    prefix_hidden: &[f64],
    q_len: usize,
    pos_offset: usize,
    branch: FinalBranch,
    branch_kv: &mut [LayerKv],
) -> Result<u32> {
    let h = dual.trunk.cfg.hidden;
    let cs_vals = yarn_cos_sin_slice(pos_offset, q_len, &dual.trunk.cfg);
    let cs = tape
        .input(
            &uniq_name("df_br_cs"),
            &[q_len, dual.trunk.cfg.head_dim],
            DType::F32,
            &cs_vals,
        )
        .map_err(|e| anyhow!("{e}"))?;
    let mut y = tape
        .input(&uniq_name("df_br_in"), &[q_len, h], DType::F32, prefix_hidden)
        .map_err(|e| anyhow!("{e}"))?;

    for (idx, lay) in dual.exit.layers_for(branch).iter().enumerate() {
        y = forward_layer_kv(
            lay,
            tape,
            &y,
            &cs,
            &dual.trunk.cfg,
            pos_offset,
            &mut branch_kv[idx],
            None,
            None,
            None,
            None,
        )?;
    }

    let last_row = tape
        .op(
            Op::GetRows {
                ids: Rc::from(vec![(q_len - 1) as u32]),
            },
            &[&y],
        )
        .map_err(|e| anyhow!("{e}"))?;
    let h_norm = rms_weighted(
        tape,
        &last_row,
        dual.exit.out_norm_for(branch),
        dual.trunk.cfg.rms_eps,
    )?;
    let logits = tape
        .op(
            Op::Matmul { ta: false, tb: true },
            &[&h_norm, &dual.exit.lm_head],
        )
        .map_err(|e| anyhow!("{e}"))?;
    let z = tape.read(&logits).map_err(|e| anyhow!("{e}"))?;
    tape.end_step().map_err(|e| anyhow!("{e}"))?;

    let mut best_id = 0u32;
    let mut best_v = f64::NEG_INFINITY;
    for (i, &v) in z.iter().enumerate() {
        if v.is_finite() && v > best_v {
            best_v = v;
            best_id = i as u32;
        }
    }
    Ok(best_id)
}

fn encode_prompt_for_generator(
    tok: Option<&Tokenizer>,
    vocab: usize,
    req: &SmallChatRequest,
) -> Result<Vec<u32>> {
    let prompt_text = req.joined_text();
    if let Some(t) = tok {
        return encode_dual_shared_prompt(t, &prompt_text);
    }
    // Deterministic byte-hash fallback when running synthetic vocab without a tokenizer
    let mut ids: Vec<u32> = prompt_text
        .bytes()
        .take(32)
        .map(|b| (b as usize % vocab.max(1)) as u32)
        .collect();
    if ids.is_empty() {
        ids.push(0);
    }
    Ok(ids)
}

fn decode_tokens_for_generator(tok: Option<&Tokenizer>, ids: &[u32]) -> String {
    if let Some(t) = tok {
        if let Ok(s) = t.decode(ids, true) {
            return s;
        }
    }
    ids.iter()
        .map(|id| id.to_string())
        .collect::<Vec<_>>()
        .join(" ")
}

enum GenCmd {
    Generate {
        req: SmallChatRequest,
        plan: ChatTurnPlan,
        reply: mpsc::SyncSender<Result<GeneratedTurn>>,
    },
}

/// Live `SmallGenerator` backed by a `DualFinalBody` on a dedicated single-owner thread (zero
/// `unsafe`, works identically on CPU, Vulkan, and Metal).
///
/// Caches the shared prefix KV (`0 .. L - k - 1`) in `LoopKvCache` so switching or escalating
/// between `FinalBranch::Deterministic` and `FinalBranch::Reasoning` on the same prompt reuses
/// the exact shared prefix KV without re-evaluating prefix layers.
pub struct DualFinalSmallGenerator {
    cmd_tx: Mutex<Option<mpsc::SyncSender<GenCmd>>>,
    gen_thread: Mutex<Option<JoinHandle<()>>>,
    prefix_cache_hits: Arc<AtomicU64>,
    prefix_cache_misses: Arc<AtomicU64>,
}

impl Drop for DualFinalSmallGenerator {
    fn drop(&mut self) {
        if let Ok(mut g) = self.cmd_tx.lock() {
            g.take();
        }
        if let Ok(mut g) = self.gen_thread.lock() {
            if let Some(h) = g.take() {
                let _ = h.join();
            }
        }
    }
}

impl DualFinalSmallGenerator {
    /// Spawn a `DualFinalSmallGenerator` from a closure that constructs `(Tape<D>, DualFinalBody)`
    /// directly inside the dedicated engine thread (zero cross-thread GPU handle migration).
    pub fn spawn_with<D, F>(
        init: F,
        tokenizer: Option<Tokenizer>,
        default_max_tokens: usize,
    ) -> Result<Self>
    where
        D: Device + 'static,
        F: FnOnce() -> Result<(Tape<D>, DualFinalBody)> + Send + 'static,
    {
        let (cmd_tx, cmd_rx) = mpsc::sync_channel::<GenCmd>(32);
        let (ready_tx, ready_rx) = mpsc::sync_channel::<Result<()>>(1);
        let hits = Arc::new(AtomicU64::new(0));
        let misses = Arc::new(AtomicU64::new(0));
        let t_hits = Arc::clone(&hits);
        let t_misses = Arc::clone(&misses);
        let max_tok_default = default_max_tokens.clamp(1, MAX_GEN_TOKENS);

        let handle = thread::Builder::new()
            .name("small-dual-final-gen".to_string())
            .spawn(move || {
                let (mut tape, dual) = match init() {
                    Ok(pair) => pair,
                    Err(e) => {
                        let _ = ready_tx.send(Err(e));
                        return;
                    }
                };
                if ready_tx.send(Ok(())).is_err() {
                    return;
                }

                let harmony_stop = tokenizer.as_ref().and_then(HarmonyTokens::from_tokenizer);
                let mut prefix_cache: Option<SharedPrefixCache> = None;

                for cmd in cmd_rx {
                    match cmd {
                        GenCmd::Generate { req, plan, reply } => {
                            let res = match catch_unwind(AssertUnwindSafe(|| {
                                generate_one_turn(
                                    &mut tape,
                                    &dual,
                                    tokenizer.as_ref(),
                                    harmony_stop.as_ref(),
                                    &req,
                                    &plan,
                                    max_tok_default,
                                    &mut prefix_cache,
                                    &t_hits,
                                    &t_misses,
                                )
                            })) {
                                Ok(r) => r,
                                Err(payload) => {
                                    let detail = payload
                                        .downcast_ref::<&str>()
                                        .copied()
                                        .or_else(|| {
                                            payload.downcast_ref::<String>().map(|s| s.as_str())
                                        })
                                        .unwrap_or("non-string panic");
                                    eprintln!("serve-small: dual-final generator panicked: {detail}");
                                    Err(anyhow!("dual-final generator panicked"))
                                }
                            };
                            if res.is_err() {
                                // Always release step arena buffers on error or caught panic
                                let _ = tape.end_step();
                            }
                            let _ = reply.send(res);
                        }
                    }
                }
            })
            .context("spawn small-dual-final-gen thread")?;

        match ready_rx.recv() {
            Ok(Ok(())) => {}
            Ok(Err(e)) => {
                drop(cmd_tx);
                let _ = handle.join();
                return Err(e);
            }
            Err(_) => {
                drop(cmd_tx);
                let _ = handle.join();
                bail!("small-dual-final-gen thread exited before reporting readiness");
            }
        }

        Ok(Self {
            cmd_tx: Mutex::new(Some(cmd_tx)),
            gen_thread: Mutex::new(Some(handle)),
            prefix_cache_hits: hits,
            prefix_cache_misses: misses,
        })
    }

    pub fn prefix_cache_hits(&self) -> u64 {
        self.prefix_cache_hits.load(Ordering::Relaxed)
    }

    pub fn prefix_cache_misses(&self) -> u64 {
        self.prefix_cache_misses.load(Ordering::Relaxed)
    }
}

#[allow(clippy::too_many_arguments)]
fn generate_one_turn<D: Device + 'static>(
    tape: &mut Tape<D>,
    dual: &DualFinalBody,
    tokenizer: Option<&Tokenizer>,
    harmony_stop: Option<&HarmonyTokens>,
    req: &SmallChatRequest,
    plan: &ChatTurnPlan,
    default_max_tokens: usize,
    prefix_cache: &mut Option<SharedPrefixCache>,
    hits: &AtomicU64,
    misses: &AtomicU64,
) -> Result<GeneratedTurn> {
    let prompt_ids = encode_prompt_for_generator(tokenizer, dual.trunk.cfg.vocab, req)?;
    let prompt_len = prompt_ids.len();
    let loop_passes = plan.loop_budget.max(1);

    // 1. Shared Prefix KV (`0 .. start_layer - 1`): reuse exact cached KV iff `(prompt_ids, loop_passes)` matches!
    let cache_hit = prefix_cache
        .as_ref()
        .is_some_and(|c| c.prompt_ids == prompt_ids && c.loop_passes == loop_passes);
    if cache_hit {
        hits.fetch_add(1, Ordering::Relaxed);
    } else {
        misses.fetch_add(1, Ordering::Relaxed);
        let mut pkv = LoopKvCache::new(&dual.trunk.cfg, dual.exit.start_layer, dual.exit.start_layer, 1);
        let h_pref = step_shared_prefix_kv(dual, tape, &prompt_ids, &mut pkv)?;
        *prefix_cache = Some(SharedPrefixCache {
            prompt_ids: prompt_ids.clone(),
            loop_passes,
            kv: pkv,
            hidden_out: h_pref,
        });
    }

    let cached = prefix_cache.as_ref().expect("populated above");
    let mut prefix_kv = LoopKvCache {
        prelude: cached.kv.prelude.clone(),
        loop_passes: cached.kv.loop_passes.clone(),
        coda: cached.kv.coda.clone(),
        loop_start: cached.kv.loop_start,
        loop_end: cached.kv.loop_end,
        passes: cached.kv.passes,
        seq_len: cached.kv.seq_len,
    };
    let mut branch_kv: Vec<LayerKv> = (0..dual.exit.k_layers)
        .map(|_| LayerKv::new(dual.trunk.cfg.n_kv_heads, dual.trunk.cfg.head_dim))
        .collect();

    // 2. Prefill branch-specific exit layers (`L - k .. L - 1`) on shared prefix hidden state
    let max_new = req
        .max_tokens
        .unwrap_or(default_max_tokens)
        .clamp(1, MAX_GEN_TOKENS);
    let mut generated = Vec::with_capacity(max_new);
    let mut next_tok = step_branch_kv_argmax(
        dual,
        tape,
        &cached.hidden_out,
        prompt_len,
        0,
        plan.branch,
        &mut branch_kv,
    )?;

    // 3. Incremental KV-cached greedy decode step-by-step
    for _ in 0..max_new {
        if harmony_stop.is_some_and(|hs| hs.is_stop(next_tok)) {
            break;
        }
        generated.push(next_tok);
        if generated.len() >= max_new {
            break;
        }
        let pos = prefix_kv.seq_len;
        let h_step = step_shared_prefix_kv(dual, tape, &[next_tok], &mut prefix_kv)?;
        next_tok = step_branch_kv_argmax(
            dual,
            tape,
            &h_step,
            1,
            pos,
            plan.branch,
            &mut branch_kv,
        )?;
    }

    let content = decode_tokens_for_generator(tokenizer, &generated);
    Ok(GeneratedTurn {
        content,
        pass_deltas: Vec::new(),
        chord_g: 0.0,
        prompt_tokens: prompt_len,
        completion_tokens: generated.len(),
    })
}

impl SmallGenerator for DualFinalSmallGenerator {
    fn generate(
        &self,
        req: &SmallChatRequest,
        plan: &ChatTurnPlan,
        _pack: &ChartPack,
    ) -> Result<GeneratedTurn> {
        let (reply_tx, reply_rx) = mpsc::sync_channel::<Result<GeneratedTurn>>(1);
        let tx = {
            let guard = self
                .cmd_tx
                .lock()
                .map_err(|_| anyhow!("dual-final generator channel lock poisoned"))?;
            guard
                .as_ref()
                .ok_or_else(|| anyhow!("dual-final generator is shut down"))?
                .clone()
        };
        tx.send(GenCmd::Generate {
            req: req.clone(),
            plan: plan.clone(),
            reply: reply_tx,
        })
        .map_err(|_| anyhow!("dual-final generator thread unavailable"))?;
        reply_rx
            .recv()
            .map_err(|_| anyhow!("dual-final generator dropped reply channel"))?
    }
}

/// Convenience CLI helper for `incubator small-dual-sit` on CPU or Vulkan.
#[allow(clippy::too_many_arguments)]
pub fn run_small_dual_sit_cli(
    model_dir: &Path,
    track_r_path: Option<&Path>,
    track_d_path: Option<&Path>,
    out_dir: &Path,
    cfg: &DualFinalSitConfig,
    device: &str,
    persist_gib: u64,
    step_gib: u64,
) -> Result<DualSitSummary> {
    if device == "vk" && (persist_gib == 0 || step_gib == 0) {
        bail!(
            "small-dual-sit: --persist-gib ({persist_gib}) and --step-gib ({step_gib}) must be >= 1"
        );
    }
    let tok_path = model_dir.join("tokenizer.json");
    let tok = if tok_path.is_file() {
        Some(
            Tokenizer::from_file(&tok_path)
                .map_err(|e| anyhow!("load {}: {e}", tok_path.display()))?,
        )
    } else {
        None
    };

    let load_track =
        |p_opt: Option<&Path>, branch: FinalBranch, vocab: usize| -> Result<Vec<TokenizedRow>> {
            let Some(p) = p_opt else {
                return Ok(Vec::new());
            };
            let raw = load_dual_track_rows(p)?;
            raw.iter()
                .map(|r| r.to_tokenized(branch, tok.as_ref(), cfg.max_seq, vocab))
                .collect()
        };

    let src_cfg = super::hf_mxfp4::config_from_hf_dir(model_dir)?;
    let layer_map: Vec<usize> = (0..src_cfg.n_layers).collect();
    match device {
        "cpu" => {
            let mut tape = Tape::new(CpuDevice::<f32>::new());
            let body = super::hf_mxfp4::load_hf_gpt_oss(
                model_dir,
                &src_cfg,
                &layer_map,
                None,
                true,
                true,
                &mut tape,
            )?;
            let vocab = body.cfg.vocab;
            let r_rows = load_track(track_r_path, FinalBranch::Reasoning, vocab)?;
            let d_rows = load_track(track_d_path, FinalBranch::Deterministic, vocab)?;
            let dual = DualFinalBody::from_trunk(&mut tape, body, cfg.k_layers, None, true)
                .map_err(|e| anyhow!("{e}"))?;
            run_dual_final_sit(&mut tape, &dual, &r_rows, &d_rows, cfg, Some(out_dir))
        }
        "vk" => {
            let persist = persist_gib
                .checked_shl(30)
                .ok_or_else(|| anyhow!("persist_gib overflow"))?;
            let step = step_gib
                .checked_shl(30)
                .ok_or_else(|| anyhow!("step_gib overflow"))?;
            let dev = crate::vk::devtape::VkDevice::open_on(None, persist, step)
                .map_err(|e| anyhow!("open VkDevice: {e}"))?;
            let mut tape = Tape::new(dev);
            let body = super::hf_mxfp4::load_hf_gpt_oss(
                model_dir,
                &src_cfg,
                &layer_map,
                None,
                true,
                true,
                &mut tape,
            )?;
            let vocab = body.cfg.vocab;
            let r_rows = load_track(track_r_path, FinalBranch::Reasoning, vocab)?;
            let d_rows = load_track(track_d_path, FinalBranch::Deterministic, vocab)?;
            let dual = DualFinalBody::from_trunk(&mut tape, body, cfg.k_layers, None, true)
                .map_err(|e| anyhow!("{e}"))?;
            run_dual_final_sit(&mut tape, &dual, &r_rows, &d_rows, cfg, Some(out_dir))
        }
        other => bail!("small-dual-sit: unsupported --device {other:?}; expected cpu or vk"),
    }
}

#[cfg(test)]
mod tests {
    use std::io::{Read, Write};
    use std::net::{SocketAddr, TcpStream};
    use std::time::Duration;

    use serde_json::{json, Value};

    use super::*;
    use crate::gpt_oss::body::synthetic_tiny;
    use crate::gpt_oss::config::GptOssConfig;
    use crate::nano::infer::serve::ServeConfig;
    use crate::small::chord::{ChordGateConfig, NanoModeSignals, SmallChord};
    use crate::small::graph::CriticSignals;
    use crate::small::serve::{
        spawn_small_server, SmallBackend, SmallChatTurnOutput, SmallDecideEval, SmallDecideRequest,
        SmallHealthInfo, SmallModeProbe,
    };

    fn tiny_dual_sit_cfg() -> GptOssConfig {
        let mut cfg = GptOssConfig::tiny();
        cfg.n_layers = 4;
        cfg.moe_intermediate_size = 64;
        cfg
    }

    fn snapshot_branch_bits<D: Device + 'static>(
        tape: &Tape<D>,
        exit: &DualFinalExit,
        branch: FinalBranch,
    ) -> Vec<Vec<u64>> {
        exit.branch_params(branch)
            .into_iter()
            .map(|t| {
                tape.read(t)
                    .unwrap()
                    .into_iter()
                    .map(|x| x.to_bits())
                    .collect()
            })
            .collect()
    }

    fn think_start_mass<D: Device + 'static>(
        tape: &mut Tape<D>,
        dual: &DualFinalBody,
        branch: FinalBranch,
        in_ids: &[u32],
        start_pos: usize,
        think_ids: &[u32],
    ) -> f64 {
        let pref = dual.forward_shared_prefix(tape, in_ids).unwrap();
        let pf64: Vec<f64> = pref.iter().map(|&x| x as f64).collect();
        let p_in = tape
            .input(
                &uniq_name("eval_pref"),
                &[in_ids.len(), dual.trunk.cfg.hidden],
                DType::F32,
                &pf64,
            )
            .unwrap();
        let z_t = dual.forward_branch_logits(tape, &p_in, branch, false).unwrap();
        let z = tape.read(&z_t).unwrap();
        tape.end_step().unwrap();

        let vocab = dual.trunk.cfg.vocab;
        let row = &z[start_pos * vocab..(start_pos + 1) * vocab];
        let mx = row.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let exps: Vec<f64> = row.iter().map(|&v| (v - mx).exp()).collect();
        let denom: f64 = exps.iter().sum();
        think_ids.iter().map(|&vid| exps[vid as usize] / denom).sum()
    }

    /// Boost `think_ids` rows in `lm_head` along step-0 hidden state so initial `<think>` mass is high (> 0.30).
    fn prime_think_lm_head<D: Device + 'static>(
        tape: &mut Tape<D>,
        dual: &DualFinalBody,
        in_ids: &[u32],
        start_pos: usize,
        think_ids: &[u32],
    ) {
        let pref = dual.forward_shared_prefix(tape, in_ids).unwrap();
        let pf64: Vec<f64> = pref.iter().map(|&x| x as f64).collect();
        let p_in = tape
            .input(
                &uniq_name("prime_pref"),
                &[in_ids.len(), dual.trunk.cfg.hidden],
                DType::F32,
                &pf64,
            )
            .unwrap();
        let h_t = dual
            .forward_branch(tape, &p_in, FinalBranch::Deterministic, false)
            .unwrap();
        let h_vals = tape.read(&h_t).unwrap();
        tape.end_step().unwrap();

        let h = dual.trunk.cfg.hidden;
        let h_row = &h_vals[start_pos * h..(start_pos + 1) * h];
        let norm_sq: f64 = h_row.iter().map(|x| x * x).sum::<f64>().max(1e-6);
        let mut lm_w = tape.read(&dual.exit.lm_head).unwrap();
        for &vid in think_ids {
            let off = (vid as usize) * h;
            for j in 0..h {
                lm_w[off + j] += 4.5 * h_row[j] / norm_sq;
            }
        }
        tape.dev.upload(&dual.exit.lm_head, &lm_w).unwrap();
    }

    #[test]
    fn dual_sit_diverges_deterministic_branch_suppressing_think_without_moving_reasoning_branch() {
        for k_layers in [1usize, 2usize] {
            let cfg = tiny_dual_sit_cfg();
            let mut tape = Tape::new(CpuDevice::<f32>::new());
            let base = synthetic_tiny(&cfg, 0, cfg.n_layers, &mut tape, 100 + k_layers as u64).unwrap();
            let dual = DualFinalBody::from_trunk(&mut tape, base, k_layers, None, true).unwrap();

            let think_ids = vec![2u32, 3u32];
            // Track R (`with_traces`): opens with think token `2` at `lo = 2`
            let row_r = TokenizedRow {
                ids: vec![1, 4, 2, 11, 15],
                lo: 2,
                weight: 1.0,
            };
            // Track D (`no_traces`): direct answer token `9` at `lo = 2` (same prompt `[1, 4]`!)
            let row_d = TokenizedRow {
                ids: vec![1, 4, 9, 13, 17],
                lo: 2,
                weight: 1.0,
            };

            prime_think_lm_head(&mut tape, &dual, &row_d.ids[..4], row_d.lo - 1, &think_ids);

            // (a) Step-0 branches are bit-identical
            let r_step0 = snapshot_branch_bits(&tape, &dual.exit, FinalBranch::Reasoning);
            let d_step0 = snapshot_branch_bits(&tape, &dual.exit, FinalBranch::Deterministic);
            assert_eq!(r_step0, d_step0, "k={k_layers}: step-0 branches must be bit-identical");

            let mass_r_before = think_start_mass(&mut tape, &dual, FinalBranch::Reasoning, &row_d.ids[..4], row_d.lo - 1, &think_ids);
            let mass_d_before = think_start_mass(&mut tape, &dual, FinalBranch::Deterministic, &row_d.ids[..4], row_d.lo - 1, &think_ids);
            assert_eq!(mass_r_before.to_bits(), mass_d_before.to_bits());
            assert!(mass_d_before > 0.30, "k={k_layers}: expected high initial think mass, got {mass_d_before:.4}");

            // (b) Train ONLY Final 2 (Deterministic) purely on plain no-trace Track D CE ->
            //     Final 2 stops emitting `<think>` naturally with zero penalty, and Final 1 stays 100% untouched!
            let sit_d_cfg = DualFinalSitConfig {
                k_layers,
                lr_reasoning: 0.05,
                lr_deterministic: 0.05,
                wd: 0.0,
                grad_accum: 1,
                max_grad_norm: 2.0,
                warmup_steps: 2,
                total_steps: 25,
                max_seq: 64,
                checkpoint: true,
            };
            let sum_d = run_dual_final_sit(&mut tape, &dual, &[], &[row_d.clone()], &sit_d_cfg, None).unwrap();
            assert_eq!(sum_d.deterministic_steps, 25);
            assert_eq!(sum_d.reasoning_steps, 0);
            assert_eq!(sum_d.skipped_non_finite_deterministic, 0);

            let r_after_d = snapshot_branch_bits(&tape, &dual.exit, FinalBranch::Reasoning);
            let d_after_d = snapshot_branch_bits(&tape, &dual.exit, FinalBranch::Deterministic);
            assert_eq!(r_step0, r_after_d, "k={k_layers}: Reasoning branch moved during Deterministic sit!");
            assert_ne!(d_step0, d_after_d, "k={k_layers}: Deterministic branch did not update");

            let mass_d_after = think_start_mass(&mut tape, &dual, FinalBranch::Deterministic, &row_d.ids[..4], row_d.lo - 1, &think_ids);
            let mass_r_after_d = think_start_mass(&mut tape, &dual, FinalBranch::Reasoning, &row_d.ids[..4], row_d.lo - 1, &think_ids);
            assert_eq!(mass_r_before.to_bits(), mass_r_after_d.to_bits());
            assert!(
                mass_d_after < mass_d_before * 0.25 && mass_d_after < 0.08,
                "k={k_layers}: expected Final 2 think mass to drop sharply: before={mass_d_before:.5} after={mass_d_after:.5}"
            );

            // (c) Train ONLY Final 1 (Reasoning) on Track R -> Final 2 stays 100% untouched!
            let sit_r_cfg = DualFinalSitConfig {
                total_steps: 10,
                ..sit_d_cfg.clone()
            };
            let td = tempfile::tempdir().unwrap();
            let sum_r = run_dual_final_sit(&mut tape, &dual, &[row_r.clone()], &[], &sit_r_cfg, Some(td.path())).unwrap();
            assert_eq!(sum_r.reasoning_steps, 10);
            assert_eq!(sum_r.deterministic_steps, 0);

            let d_after_r = snapshot_branch_bits(&tape, &dual.exit, FinalBranch::Deterministic);
            let r_after_r = snapshot_branch_bits(&tape, &dual.exit, FinalBranch::Reasoning);
            assert_eq!(d_after_d, d_after_r, "k={k_layers}: Deterministic branch moved during Reasoning sit!");
            assert_ne!(r_step0, r_after_r, "k={k_layers}: Reasoning branch did not update");

            // (d) Bit-exact safetensors checkpoint save/load round-trip!
            let ckpt_path = td.path().join("dual-final.safetensors");
            assert!(ckpt_path.is_file());
            let mut tape2 = Tape::new(CpuDevice::<f32>::new());
            let base2 = synthetic_tiny(&cfg, 0, cfg.n_layers, &mut tape2, 100 + k_layers as u64).unwrap();
            let dual2 = DualFinalBody::from_trunk(&mut tape2, base2, k_layers, None, false).unwrap();
            load_dual_final_safetensors(&mut tape2, &dual2.exit, &ckpt_path).unwrap();
            assert_eq!(r_after_r, snapshot_branch_bits(&tape2, &dual2.exit, FinalBranch::Reasoning));
            assert_eq!(d_after_r, snapshot_branch_bits(&tape2, &dual2.exit, FinalBranch::Deterministic));
        }
    }

    fn minimal_gen_pack() -> ChartPack {
        let mut m = BTreeMap::new();
        m.insert(
            "decide-switch.json".into(),
            json!({
                "id": "small-gen-switch",
                "version": "v1.0.0-gen-test",
                "form": "chord",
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
                "version": "v1.0.0-gen-test",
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
                "version": "v1.0.0-gen-test",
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
                    "version": "v1.0.0-gen-test",
                    "initial": "ask",
                    "states": { "ask": { "always": [{ "target": "done" }] }, "done": { "type": "final" } }
                }),
            );
        }
        m.insert(
            "which_tool.tree.json".into(),
            json!({
                "id": "which-tool",
                "version": "v1.0.0-gen-test",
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

    struct DualGenBackend {
        gen: Arc<DualFinalSmallGenerator>,
    }

    impl SmallBackend for DualGenBackend {
        fn health_info(&self, pack: &ChartPack, device_label: &str) -> SmallHealthInfo {
            SmallHealthInfo {
                model: "small-dual-final-test".into(),
                form: "chord".into(),
                dual_final: vec!["reasoning".into(), "deterministic".into()],
                graph_pack_version: pack.switch.version.clone(),
                nano_embedded: false,
                active_heads: vec![],
                active_substrates: vec!["loop_dance.graph".into()],
                device: device_label.to_string(),
            }
        }

        fn eval_decide(&self, _req: &SmallDecideRequest, _pack: &ChartPack) -> Result<SmallDecideEval> {
            Ok(SmallDecideEval::default())
        }

        fn probe_mode(&self, req: &SmallChatRequest, _pack: &ChartPack) -> Result<SmallModeProbe> {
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
            let escalate = req.joined_text().contains("ESCALATE_TEST") && plan.attempt == 0;
            Ok(SmallChatTurnOutput {
                content: out.content,
                pass_deltas: out.pass_deltas,
                critic_signals: CriticSignals {
                    tool_contract_tear: escalate,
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
    fn dual_final_generator_serves_both_branches_with_shared_prefix_kv_over_http() {
        // Spawn DualFinalSmallGenerator whose Reasoning vs Deterministic exits have diverged
        let gen = Arc::new(
            DualFinalSmallGenerator::spawn_with(
                || {
                    let cfg = tiny_dual_sit_cfg();
                    let mut tape = Tape::new(CpuDevice::<f32>::new());
                    let base = synthetic_tiny(&cfg, 0, cfg.n_layers, &mut tape, 2026).unwrap();
                    let dual = DualFinalBody::from_trunk(&mut tape, base, 1, None, false)
                        .map_err(|e| anyhow!("{e}"))?;
                    // Diverge Final 2 output_norm sign/scale so Reasoning and Deterministic emit distinct tokens
                    let mut det_on = tape.read(&dual.exit.deterministic_out_norm).unwrap();
                    for (i, v) in det_on.iter_mut().enumerate() {
                        *v = if i % 2 == 0 { -2.5 } else { 2.5 };
                    }
                    tape.dev
                        .upload(&dual.exit.deterministic_out_norm, &det_on)
                        .unwrap();
                    Ok((tape, dual))
                },
                None,
                4,
            )
            .unwrap(),
        );

        let pack = minimal_gen_pack();
        let chord = SmallChord::zero_init(ChordGateConfig::default(), 8, &[]).unwrap();
        let backend = Arc::new(DualGenBackend {
            gen: Arc::clone(&gen),
        });
        let cfg = ServeConfig {
            host: "127.0.0.1".into(),
            port: 0,
            device_label: "cpu".into(),
            max_body_bytes: 65536,
            max_queue: 8,
            timeout_ms: 5000,
        };
        let srv = spawn_small_server(pack, chord, backend, cfg).unwrap();
        let addr = srv.addr();

        // 1. Same prompt served in "auto" balanced Deterministic K=2 -> populates shared prefix KV cache (miss #1)
        let (c1, r_det) = http_post_json(
            addr,
            "/v1/chat/completions",
            r#"{"messages":[{"role":"user","content":"same prompt text"}],"explicit_mode":"auto","max_tokens":4}"#,
        );
        assert_eq!(c1, 200);
        assert_eq!(r_det["final_branch"], "deterministic");
        assert_eq!(gen.prefix_cache_misses(), 1);
        assert_eq!(gen.prefix_cache_hits(), 0);

        // 2. Exact same prompt & same loop_budget=2 in "reasoning" mode (reasoning_effort="low") ->
        //    HITS shared prefix KV cache & emits distinct branch output!
        let (c2, r_reas) = http_post_json(
            addr,
            "/v1/chat/completions",
            r#"{"messages":[{"role":"user","content":"same prompt text"}],"reasoning_effort":"low","max_tokens":4}"#,
        );
        assert_eq!(c2, 200);
        assert_eq!(r_reas["final_branch"], "reasoning");
        assert_eq!(gen.prefix_cache_misses(), 1);
        assert_eq!(gen.prefix_cache_hits(), 1);
        let det_txt = r_det["choices"][0]["message"]["content"].as_str().unwrap();
        let reas_txt = r_reas["choices"][0]["message"]["content"].as_str().unwrap();
        assert!(!det_txt.is_empty() && !reas_txt.is_empty());
        assert_ne!(
            det_txt, reas_txt,
            "diverged Reasoning and Deterministic branches must emit distinct outputs"
        );

        // 3. Same prompt at DIFFERENT loop_budget (K=3 vs cached K=2) MUST NOT alias K=2 prefix (miss #2),
        //    and a repeat K=3 call hits (hit #2)!
        let (c3a, r_k3a) = http_post_json(
            addr,
            "/v1/chat/completions",
            r#"{"messages":[{"role":"user","content":"same prompt text"}],"explicit_mode":"reasoning","max_tokens":4}"#,
        );
        assert_eq!(c3a, 200);
        assert_eq!(r_k3a["final_branch"], "reasoning");
        assert_eq!(gen.prefix_cache_misses(), 2);
        assert_eq!(gen.prefix_cache_hits(), 1);
        let (c3b, _) = http_post_json(
            addr,
            "/v1/chat/completions",
            r#"{"messages":[{"role":"user","content":"same prompt text"}],"explicit_mode":"reasoning","max_tokens":4}"#,
        );
        assert_eq!(c3b, 200);
        assert_eq!(gen.prefix_cache_misses(), 2);
        assert_eq!(gen.prefix_cache_hits(), 2);

        // 4. partner_critic escalation on SIMPLE_K1 prompt: Deterministic K=1 (miss #3) ->
        //    escalated Reasoning K=3 (miss #4, never aliasing K=1 as K=3!), escalations == 1
        let (c4, r_esc) = http_post_json(
            addr,
            "/v1/chat/completions",
            r#"{"messages":[{"role":"user","content":"ESCALATE_TEST SIMPLE_K1"}],"explicit_mode":"auto","max_tokens":4}"#,
        );
        assert_eq!(c4, 200);
        assert_eq!(r_esc["final_branch"], "reasoning");
        assert_eq!(r_esc["escalations"], 1);
        assert_eq!(gen.prefix_cache_misses(), 4);
        assert_eq!(gen.prefix_cache_hits(), 2);

        srv.shutdown();
    }

    fn build_word_tokenizer(vocab_words: &[&str]) -> Tokenizer {
        let mut vocab = serde_json::Map::new();
        vocab.insert("<unk>".to_string(), json!(0));
        for (i, w) in vocab_words.iter().enumerate() {
            vocab.insert((*w).to_string(), json!(i + 1));
        }
        let doc = json!({
            "version": "1.0",
            "model": {
                "type": "WordLevel",
                "vocab": vocab,
                "unk_token": "<unk>"
            },
            "pre_tokenizer": { "type": "WhitespaceSplit" }
        });
        Tokenizer::from_bytes(doc.to_string().as_bytes()).unwrap()
    }

    #[test]
    fn dual_track_encoding_preserves_reasoning_and_shares_exact_prompt_prefix_with_generator() {
        use crate::small::config::FinalMode;
        use crate::small::serve::ChatMessage;

        // 1. Harmony tokenizer: Track R retains analysis+reasoning, Track D has zero analysis tokens,
        //    and Track R / Track D / encode_prompt_for_generator share BIT-IDENTICAL prompt prefix IDs!
        let h_tok = build_word_tokenizer(&[
            "<|start|>",
            "<|message|>",
            "<|end|>",
            "<|channel|>",
            "<|return|>",
            "<|endoftext|>",
            "system",
            "user",
            "assistant",
            "analysis",
            "final",
            "fix",
            "bug",
            "check",
            "bounds",
            "done",
        ]);
        let vocab_n = h_tok.get_vocab_size(true);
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
        let tok_r = row_r
            .to_tokenized(FinalBranch::Reasoning, Some(&h_tok), 256, vocab_n)
            .unwrap();
        let tok_d = row_d
            .to_tokenized(FinalBranch::Deterministic, Some(&h_tok), 256, vocab_n)
            .unwrap();

        let chat_req = SmallChatRequest {
            model: None,
            messages: vec![ChatMessage {
                role: "user".into(),
                content: "fix bug".into(),
            }],
            explicit_mode: FinalMode::Auto,
            reasoning_effort: None,
            tool_required: false,
            has_tool_context: false,
            max_tokens: None,
            temperature: None,
        };
        let gen_prefix = encode_prompt_for_generator(Some(&h_tok), vocab_n, &chat_req).unwrap();

        assert_eq!(&tok_r.ids[..tok_r.lo], &tok_d.ids[..tok_d.lo]);
        assert_eq!(&tok_r.ids[..tok_r.lo], gen_prefix.as_slice());

        let id_analysis = h_tok.token_to_id("analysis").unwrap();
        let id_check = h_tok.token_to_id("check").unwrap();
        let id_bounds = h_tok.token_to_id("bounds").unwrap();
        let id_final = h_tok.token_to_id("final").unwrap();
        let id_done = h_tok.token_to_id("done").unwrap();
        let r_tgt = &tok_r.ids[tok_r.lo..];
        let d_tgt = &tok_d.ids[tok_d.lo..];
        assert!(r_tgt.contains(&id_analysis) && r_tgt.contains(&id_check) && r_tgt.contains(&id_bounds));
        assert!(r_tgt.contains(&id_final) && r_tgt.contains(&id_done));
        assert!(!d_tgt.contains(&id_analysis) && !d_tgt.contains(&id_check) && !d_tgt.contains(&id_bounds));
        assert!(d_tgt.contains(&id_final) && d_tgt.contains(&id_done));

        // Track R MUST fail closed if reasoning trace is missing or whitespace-only
        let mut missing_r = row_r.clone();
        missing_r.reasoning = None;
        assert!(missing_r
            .to_tokenized(FinalBranch::Reasoning, Some(&h_tok), 256, vocab_n)
            .is_err());
        missing_r.reasoning = Some("   ".into());
        assert!(missing_r
            .to_tokenized(FinalBranch::Reasoning, Some(&h_tok), 256, vocab_n)
            .is_err());

        // 2. Non-Harmony tokenizer: Track R wraps in `<think> ... </think>`, Track D has zero `<think>`
        let p_tok = build_word_tokenizer(&[
            "User:",
            "Assistant:",
            "<think>",
            "</think>",
            "fix",
            "bug",
            "check",
            "bounds",
            "done",
        ]);
        let p_vocab = p_tok.get_vocab_size(true);
        let p_r = row_r
            .to_tokenized(FinalBranch::Reasoning, Some(&p_tok), 256, p_vocab)
            .unwrap();
        let p_d = row_d
            .to_tokenized(FinalBranch::Deterministic, Some(&p_tok), 256, p_vocab)
            .unwrap();
        let p_gen = encode_prompt_for_generator(Some(&p_tok), p_vocab, &chat_req).unwrap();
        assert_eq!(&p_r.ids[..p_r.lo], &p_d.ids[..p_d.lo]);
        assert_eq!(&p_r.ids[..p_r.lo], p_gen.as_slice());
        let id_think = p_tok.token_to_id("<think>").unwrap();
        assert!(p_r.ids[p_r.lo..].contains(&id_think));
        assert!(!p_d.ids[p_d.lo..].contains(&id_think));
    }

    #[test]
    fn run_dual_final_sit_and_cli_validate_rows_and_gib_fail_closed() {
        let cfg = tiny_dual_sit_cfg();
        let mut tape = Tape::new(CpuDevice::<f32>::new());
        let base = synthetic_tiny(&cfg, 0, cfg.n_layers, &mut tape, 999).unwrap();
        let dual = DualFinalBody::from_trunk(&mut tape, base, 1, None, true).unwrap();
        let sit_cfg = DualFinalSitConfig::default();

        // Invalid TokenizedRow cases fail closed upfront in run_dual_final_sit
        for bad in [
            TokenizedRow { ids: vec![1], lo: 1, weight: 1.0 },
            TokenizedRow { ids: vec![1, 2, 3], lo: 0, weight: 1.0 },
            TokenizedRow { ids: vec![1, 2, 3], lo: 3, weight: 1.0 },
            TokenizedRow { ids: vec![1, 9999, 3], lo: 1, weight: 1.0 },
            TokenizedRow { ids: vec![1, 2, 3], lo: 1, weight: 0.0 },
            TokenizedRow { ids: vec![1, 2, 3], lo: 1, weight: f64::NAN },
        ] {
            assert!(run_dual_final_sit(&mut tape, &dual, &[bad.clone()], &[], &sit_cfg, None).is_err());
            assert!(run_dual_final_sit(&mut tape, &dual, &[], &[bad], &sit_cfg, None).is_err());
        }

        // persist_gib == 0 or step_gib == 0 on vk fails closed in run_small_dual_sit_cli
        let td = tempfile::tempdir().unwrap();
        assert!(run_small_dual_sit_cli(td.path(), None, None, td.path(), &sit_cfg, "vk", 0, 16).is_err());
        assert!(run_small_dual_sit_cli(td.path(), None, None, td.path(), &sit_cfg, "vk", 28, 0).is_err());
    }
}
