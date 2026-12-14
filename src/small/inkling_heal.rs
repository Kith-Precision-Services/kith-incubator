// SPDX-License-Identifier: Apache-2.0
//! Pure-Rust Stage 1 Same-Vocab Teacher OPD + Router Calibration + Attention LoRA Healing Engine
//! for adapted Inkling-2 MoE checkpoints (Apache-2.0, zero PyTorch, zero `unsafe`).
//!
//! Composes directly over `crate::inkling2::recut` and `crate::small::inkling_adapt`:
//! 1. **`small-inkling-teacher-cache` (`cache_teacher_logprobs`)**: Walks an audited JSONL corpus
//!    through the exact same-vocab teacher using `RecutTail`'s O(1) per-visit step VRAM, writing
//!    exact per-token teacher target log-probs (plus optional sparse top-K teacher log-probs for
//!    exact full-vocab forward-KL) atomically to JSONL.
//! 2. **`small-inkling-heal-sit` (`run_inkling_stage1_heal`)**: Adapts a pruned MoE student (keeping
//!    all transformer layers, native loop controllers, and Zero-RoPE context intact) by training:
//!    - **Router calibration**: trainable `d_router` (`[E, H]`, exact autograd through `Tape::checkpoint`)
//!      plus aux-loss-free load-balancing `score_correction_bias` calibration across every layer.
//!    - **Attention LoRA (`q, k, v, o`, `B=0` init)** across every layer (`RecutLora`) without
//!      touching frozen MXFP4 routed expert weights.
//!    Supervises with a configurable blend of exact next-token CE, clamped-at-zero same-vocab
//!    teacher OPD advantage, and optional sparse top-K forward-KL, guarded by `preflight_memory_guard`,
//!    finite-grad checks, periodic held-out board PPL evaluation, and atomic checkpoint saves.
//! 3. **`small-inkling-merge-heal` (`merge_heal_into_checkpoint`)**: Folds trained `d_router`,
//!    calibrated `router_bias`, and `(alpha / r) * B @ A` attention LoRA deltas directly into an
//!    adapted Inkling-2 safetensors checkpoint (borrowing all untouched expert shards zero-copy).

use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs::{self, File};
use std::io::{BufRead, BufReader, Read};
use std::path::Path;
use std::rc::Rc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use anyhow::{anyhow, bail, Context, Result};
use half::bf16;
use safetensors::tensor::{Dtype, TensorView};
use safetensors::SafeTensors;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use sha2::{Digest, Sha256};
use tokenizers::Tokenizer;

use crate::core::{Device, Life, Op, Tape, Tensor};
use crate::cpu::CpuDevice;
use crate::inkling2::config::Config as InklingConfig;
use crate::inkling2::recut::{
    ExpertLora, LoopCtrlDeltas, LoraProj, RecutLora, RouterCalib, RouterLoadStats, LOOP_CTRL_SITES,
};
use crate::loss::opd::clamped_advantage;
use crate::round::adamw::{clip_grad_norm, lr_at, AdamW};
use crate::small::inkling_adapt::{
    atomic_tmp_path, forward_embed, load_inkling_for_recut, open_inkling_dir_proof,
    resolve_inkling_row, write_atomic_bytes, InklingEvalReport, LoadedInkling,
};
use crate::small::sit::{load_rung0_rows, preflight_memory_guard, Rung0Row};

// ---------------------------------------------------------------------------
// Pre-flight Memory Estimation
// ---------------------------------------------------------------------------

/// Estimate host RAM (GiB) needed for `load_inkling_for_recut` (MXFP4 or F32 experts) plus
/// optional Stage-1 / Stage-1b LoRA + router + loop-controller + expert LoRA + AdamW states.
pub fn estimate_inkling_heal_cpu_gib(
    cfg: &InklingConfig,
    experts_mxfp4: bool,
    rank: usize,
    n_projs: usize,
    trainable: bool,
) -> f64 {
    estimate_inkling_heal_cpu_gib_full(cfg, experts_mxfp4, rank, n_projs, false, 0, trainable)
}

/// Full Stage-1 / Stage-1b host RAM estimate (GiB), including optional `LoopCtrlDeltas` and
/// grouped `ExpertLora` weights, grad accumulators, and AdamW states.
pub fn estimate_inkling_heal_cpu_gib_full(
    cfg: &InklingConfig,
    experts_mxfp4: bool,
    rank: usize,
    n_projs: usize,
    train_loop_ctrl: bool,
    expert_rank: usize,
    trainable: bool,
) -> f64 {
    const GIB: f64 = (1024u64 * 1024 * 1024) as f64;
    let h = cfg.hidden_size as f64;
    let vocab = cfg.unpadded_vocab_size as f64;
    let ne = cfg.n_routed_experts as f64;
    let inter = cfg.moe_intermediate_size as f64;
    let l = cfg.num_hidden_layers as f64;

    // F32 embed + lm_head on Tape
    let shared_bytes = 2.0 * vocab * h * 4.0;
    let (nh, nkv, hd) = (
        cfg.num_attention_heads as f64,
        cfg.num_key_value_heads as f64,
        cfg.head_dim as f64,
    );
    let attn_f32 = ((nh + 2.0 * nkv + nh) * hd) * h * 4.0;
    let exp_bytes_per_val = if experts_mxfp4 && cfg.hidden_size.is_multiple_of(32) && cfg.moe_intermediate_size.is_multiple_of(32) {
        17.0 / 32.0
    } else {
        4.0
    };
    let exps = ne * (3.0 * inter * h) * exp_bytes_per_val;
    let mut total = shared_bytes + l * (attn_f32 + exps);
    if trainable {
        // Trainable F32 weights + grad accum + AdamW (m, v) (~4x trainable F32 bytes)
        let router_elems = l * ne * h;
        let lora_elems = l * (n_projs as f64) * ((rank as f64) * (h + nh * hd));
        let loop_elems = if train_loop_ctrl && cfg.loop_num_passes > 1 {
            let nl = cfg.num_loop_layers() as f64;
            let lr = cfg.loop_gate_rank as f64;
            nl * (4.0 * h + 8.0 * h * lr)
        } else {
            0.0
        };
        let expert_lora_elems = if expert_rank > 0 {
            l * ne * (expert_rank as f64) * (2.0 * h + 3.0 * inter)
        } else {
            0.0
        };
        total += (router_elems + lora_elems + loop_elems + expert_lora_elems) * 4.0 * 4.0;
    }
    total / GIB
}

static HEAL_TAPE_SEQ: AtomicU64 = AtomicU64::new(1);

fn heal_uniq(tag: &str) -> String {
    let n = HEAL_TAPE_SEQ.fetch_add(1, Ordering::Relaxed);
    format!("{tag}_{n}")
}

fn read_config_json(model_dir: &Path) -> Result<InklingConfig> {
    let p = model_dir.join("config.json");
    let raw = fs::read_to_string(&p).with_context(|| format!("read {}", p.display()))?;
    InklingConfig::from_json(&raw).map_err(|e| anyhow!("parse {}: {e}", p.display()))
}

fn sha256_file_streaming(path: &Path) -> Result<String> {
    let f = File::open(path).with_context(|| format!("open {} for sha256", path.display()))?;
    let mut reader = BufReader::with_capacity(1 << 20, f);
    let mut hasher = Sha256::new();
    let mut buf = [0u8; 65536];
    loop {
        let n = reader.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    let digest = hasher.finalize();
    let mut hex = String::with_capacity(64);
    for b in digest {
        use std::fmt::Write as _;
        let _ = write!(&mut hex, "{b:02x}");
    }
    Ok(hex)
}

// ---------------------------------------------------------------------------
// 1. Same-Vocab Teacher Log-Prob Cache (`small-inkling-teacher-cache`)
// ---------------------------------------------------------------------------

/// One cached teacher row carrying exact `(ids, lo)` plus per-target-token teacher log-probs
/// (`teacher_lps.len() == ids.len() - lo`) and optional sparse top-K distribution for forward-KL.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TeacherCachedRow {
    pub id: String,
    #[serde(default)]
    pub category: String,
    pub ids: Vec<u32>,
    pub lo: usize,
    pub teacher_lps: Vec<f32>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub topk_ids: Vec<Vec<u32>>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub topk_lps: Vec<Vec<f32>>,
}

impl TeacherCachedRow {
    pub fn validate(&self, vocab_padded: usize, vocab_unpadded: usize) -> Result<()> {
        if self.ids.len() < 2 {
            bail!("teacher row {}: ids len ({}) must be >= 2", self.id, self.ids.len());
        }
        if self.lo == 0 || self.lo >= self.ids.len() {
            bail!("teacher row {}: invalid lo={} for ids.len()={}", self.id, self.lo, self.ids.len());
        }
        let n_tgt = self.ids.len() - self.lo;
        if self.teacher_lps.len() != n_tgt {
            bail!(
                "teacher row {}: teacher_lps.len() ({}) != targets ({n_tgt})",
                self.id,
                self.teacher_lps.len()
            );
        }
        for (i, &id) in self.ids.iter().enumerate() {
            let lim = if i >= self.lo { vocab_unpadded } else { vocab_padded };
            if (id as usize) >= lim {
                bail!("teacher row {}: ids[{i}]={id} >= vocab ({lim})", self.id);
            }
        }
        for (i, &lp) in self.teacher_lps.iter().enumerate() {
            if !lp.is_finite() || lp > 1e-3 {
                bail!("teacher row {}: invalid teacher_lps[{i}]={lp}", self.id);
            }
        }
        if !self.topk_ids.is_empty() || !self.topk_lps.is_empty() {
            if self.topk_ids.len() != n_tgt || self.topk_lps.len() != n_tgt {
                bail!(
                    "teacher row {}: topk length mismatch (ids={}, lps={}, want {n_tgt})",
                    self.id,
                    self.topk_ids.len(),
                    self.topk_lps.len()
                );
            }
            let k0 = self.topk_ids[0].len();
            if k0 == 0 {
                bail!("teacher row {}: empty topk slot", self.id);
            }
            for (pos, (tids, tlps)) in self.topk_ids.iter().zip(&self.topk_lps).enumerate() {
                if tids.len() != k0 || tlps.len() != k0 {
                    bail!("teacher row {}: inconsistent topk width at pos {pos}", self.id);
                }
                for (&vid, &vlp) in tids.iter().zip(tlps) {
                    if (vid as usize) >= vocab_unpadded {
                        bail!("teacher row {}: topk token id {vid} >= vocab_unpadded ({vocab_unpadded})", self.id);
                    }
                    if !vlp.is_finite() || vlp > 1e-3 {
                        bail!("teacher row {}: invalid topk logprob {vlp} at pos {pos}", self.id);
                    }
                }
            }
        }
        Ok(())
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TeacherCacheSummary {
    pub teacher_dir: String,
    pub corpus_path: String,
    pub out_path: String,
    pub rows_cached: usize,
    pub rows_skipped_max_seq: usize,
    pub total_target_tokens: usize,
    pub top_k: usize,
    pub mean_teacher_nll: f64,
    pub teacher_ppl: f64,
    pub ms_per_row: f64,
}

/// Walk `rows` through `teacher` using O(1) per-visit step VRAM (`forward_from_boundary_eval_o1`),
/// producing exact per-token teacher log-probs (plus optional sparse top-K distribution) and
/// writing the JSONL cache atomically when `out_path` is provided.
#[allow(clippy::too_many_arguments)]
pub fn cache_teacher_logprobs<D: Device + 'static>(
    teacher_dir: &Path,
    corpus_path: &Path,
    teacher: &LoadedInkling,
    rows: &[Rung0Row],
    tok: Option<&Tokenizer>,
    effort: &str,
    max_seq: usize,
    top_k: usize,
    out_path: Option<&Path>,
    tape: &mut Tape<D>,
) -> Result<(Vec<TeacherCachedRow>, TeacherCacheSummary)> {
    if rows.is_empty() {
        bail!("cache_teacher_logprobs: empty corpus");
    }
    let t0 = Instant::now();
    let mut cached = Vec::with_capacity(rows.len());
    let mut rows_skipped_max_seq = 0usize;
    let mut sum_nll = 0.0f64;
    let mut sum_tok = 0usize;

    for row in rows {
        let (ids, lo) = match resolve_inkling_row(row, tok, effort, max_seq) {
            Ok(v) => v,
            Err(e) if max_seq > 0 && e.to_string().contains("max_seq") => {
                rows_skipped_max_seq += 1;
                continue;
            }
            Err(e) => return Err(e),
        };
        if lo == 0 || lo >= ids.len() {
            continue;
        }
        let targets: Vec<u32> = ids[lo..].to_vec();
        for &tid in &targets {
            if (tid as usize) >= teacher.tail.cfg.vocab_unpadded {
                bail!(
                    "teacher row {}: target token {tid} >= vocab_unpadded ({})",
                    row.id,
                    teacher.tail.cfg.vocab_unpadded
                );
            }
        }

        let step_res: Result<(Vec<f32>, Vec<Vec<u32>>, Vec<Vec<f32>>)> = (|| {
            let h0 = forward_embed(teacher, &ids, tape)?;
            let h_norm = teacher
                .tail
                .forward_from_boundary_eval_o1(tape, &h0, &[], None, None, None, None, None)
                .map_err(|e| anyhow!("teacher row {} forward: {e}", row.id))?;
            let (lps, tids, tlps) = teacher
                .tail
                .turn_topk_logprobs(tape, &h_norm, lo, &targets, top_k, 16)
                .map_err(|e| anyhow!("teacher row {} logprobs: {e}", row.id))?;
            Ok((lps, tids, tlps))
        })();
        let (teacher_lps, topk_ids, topk_lps) = match step_res {
            Ok(v) => {
                tape.end_step().map_err(|e| anyhow!("end_step: {e}"))?;
                v
            }
            Err(e) => {
                let _ = tape.end_step();
                return Err(e);
            }
        };

        for &lp in &teacher_lps {
            if !lp.is_finite() {
                bail!("teacher row {}: non-finite logprob ({lp})", row.id);
            }
            sum_nll -= lp as f64;
        }
        sum_tok += teacher_lps.len();
        cached.push(TeacherCachedRow {
            id: row.id.clone(),
            category: row.category.clone(),
            ids,
            lo,
            teacher_lps,
            topk_ids,
            topk_lps,
        });
        let done = cached.len();
        if done == 1 || done % 25 == 0 || done == rows.len() {
            let el = t0.elapsed().as_secs_f64();
            let cur_nll = sum_nll / sum_tok.max(1) as f64;
            eprintln!(
                "small-inkling-teacher-cache: {done}/{} rows (skipped={rows_skipped_max_seq}, toks={sum_tok}, ppl={:.4}, {:.2}s, {:.2}s/row)",
                rows.len(),
                cur_nll.min(50.0).exp(),
                el,
                el / done as f64,
            );
        }
    }

    if rows_skipped_max_seq > 0 {
        eprintln!(
            "small-inkling-teacher-cache: skipped {rows_skipped_max_seq} row(s) exceeding --max-seq {max_seq}"
        );
    }
    if cached.is_empty() || sum_tok == 0 {
        bail!("cache_teacher_logprobs: 0 valid rows cached (skipped_max_seq={rows_skipped_max_seq})");
    }

    if let Some(out) = out_path {
        if let Some(parent) = out.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent).with_context(|| format!("mkdir {}", parent.display()))?;
            }
        }
        let mut buf = Vec::with_capacity(cached.len() * 1024);
        for rec in &cached {
            serde_json::to_writer(&mut buf, rec)?;
            buf.push(b'\n');
        }
        write_atomic_bytes(out, &buf)?;
    }

    let mean_nll = sum_nll / (sum_tok as f64);
    let summary = TeacherCacheSummary {
        teacher_dir: teacher_dir.display().to_string(),
        corpus_path: corpus_path.display().to_string(),
        out_path: out_path.map(|p| p.display().to_string()).unwrap_or_default(),
        rows_cached: cached.len(),
        rows_skipped_max_seq,
        total_target_tokens: sum_tok,
        top_k,
        mean_teacher_nll: mean_nll,
        teacher_ppl: mean_nll.min(50.0).exp(),
        ms_per_row: t0.elapsed().as_secs_f64() * 1000.0 / (cached.len().max(1) as f64),
    };
    Ok((cached, summary))
}

pub fn load_teacher_cache(path: &Path) -> Result<Vec<TeacherCachedRow>> {
    let f = File::open(path).with_context(|| format!("open {}", path.display()))?;
    let mut rows = Vec::new();
    for (idx, line) in BufReader::new(f).lines().enumerate() {
        let l = line.with_context(|| format!("read {}:{}", path.display(), idx + 1))?;
        if l.trim().is_empty() {
            continue;
        }
        let rec: TeacherCachedRow = serde_json::from_str(&l)
            .with_context(|| format!("parse {}:{}", path.display(), idx + 1))?;
        rows.push(rec);
    }
    if rows.is_empty() {
        bail!("loaded 0 teacher-cached rows from {}", path.display());
    }
    Ok(rows)
}

// ---------------------------------------------------------------------------
// 2. Stage 1 Same-Vocab OPD + Router Calibration + Attention LoRA Heal
// ---------------------------------------------------------------------------

fn default_lr_loop_ctrl() -> f64 {
    2e-4
}

fn default_expert_alpha() -> f64 {
    16.0
}

fn default_lr_expert_lora() -> f64 {
    1e-4
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct InklingHealConfig {
    pub rank: usize,
    pub alpha: f64,
    pub projs: Vec<String>,
    pub train_router: bool,
    pub train_router_bias: bool,
    #[serde(default)]
    pub train_loop_ctrl: bool,
    #[serde(default = "default_lr_loop_ctrl")]
    pub lr_loop_ctrl: f64,
    #[serde(default)]
    pub expert_rank: usize,
    #[serde(default = "default_expert_alpha")]
    pub expert_alpha: f64,
    #[serde(default = "default_lr_expert_lora")]
    pub lr_expert_lora: f64,
    pub lr_lora: f64,
    pub lr_router: f64,
    pub bias_lr: f64,
    pub wd: f64,
    pub ce_weight: f64,
    pub opd_weight: f64,
    pub kl_weight: f64,
    pub opd_adv_clip: f64,
    pub grad_accum: usize,
    pub max_grad_norm: f64,
    pub warmup_steps: u64,
    pub total_steps: u64,
    pub max_seq: usize,
    pub checkpoint: bool,
    pub eval_every: u64,
    pub seed: u64,
}

impl Default for InklingHealConfig {
    fn default() -> Self {
        Self {
            rank: 16,
            alpha: 32.0,
            projs: vec!["q".into(), "k".into(), "v".into(), "o".into()],
            train_router: true,
            train_router_bias: true,
            train_loop_ctrl: false,
            lr_loop_ctrl: default_lr_loop_ctrl(),
            expert_rank: 0,
            expert_alpha: default_expert_alpha(),
            lr_expert_lora: default_lr_expert_lora(),
            lr_lora: 1e-4,
            lr_router: 5e-4,
            bias_lr: 1e-3,
            wd: 0.01,
            ce_weight: 0.5,
            opd_weight: 0.5,
            kl_weight: 0.0,
            opd_adv_clip: 4.0,
            grad_accum: 4,
            max_grad_norm: 1.0,
            warmup_steps: 20,
            total_steps: 0,
            max_seq: 2048,
            checkpoint: true,
            eval_every: 0,
            seed: 42,
        }
    }
}

impl InklingHealConfig {
    pub fn parsed_projs(&self) -> Result<Vec<LoraProj>> {
        if self.projs.is_empty() {
            return Ok(Vec::new());
        }
        LoraProj::parse_list(&self.projs.join(",")).map_err(|e| anyhow!("{e}"))
    }

    pub fn validate(&self) -> Result<()> {
        let projs = self.parsed_projs()?;
        if !projs.is_empty() {
            if self.rank == 0 {
                bail!("heal rank must be >= 1 when attention LoRA projections are enabled");
            }
            if !self.alpha.is_finite() || self.alpha <= 0.0 {
                bail!("heal alpha ({}) must be finite and > 0", self.alpha);
            }
            if !self.lr_lora.is_finite() || self.lr_lora < 0.0 {
                bail!("lr_lora ({}) must be finite and >= 0", self.lr_lora);
            }
        }
        if self.expert_rank > 0 {
            if !self.expert_alpha.is_finite() || self.expert_alpha <= 0.0 {
                bail!("expert_alpha ({}) must be finite and > 0", self.expert_alpha);
            }
            if !self.lr_expert_lora.is_finite() || self.lr_expert_lora < 0.0 {
                bail!("lr_expert_lora ({}) must be finite and >= 0", self.lr_expert_lora);
            }
        }
        if projs.is_empty()
            && !self.train_router
            && !self.train_router_bias
            && !self.train_loop_ctrl
            && self.expert_rank == 0
        {
            bail!(
                "at least one trainable target (attention LoRA, router weights, router bias, loop controllers, or expert LoRA) must be enabled"
            );
        }
        for (name, val) in [
            ("lr_router", self.lr_router),
            ("lr_loop_ctrl", self.lr_loop_ctrl),
            ("lr_expert_lora", self.lr_expert_lora),
            ("bias_lr", self.bias_lr),
            ("wd", self.wd),
            ("ce_weight", self.ce_weight),
            ("opd_weight", self.opd_weight),
            ("kl_weight", self.kl_weight),
        ] {
            if !val.is_finite() || val < 0.0 {
                bail!("{name} ({val}) must be finite and >= 0");
            }
        }
        if self.ce_weight + self.opd_weight + self.kl_weight <= 0.0 {
            bail!("ce_weight + opd_weight + kl_weight must be > 0");
        }
        if !self.opd_adv_clip.is_finite() || self.opd_adv_clip <= 0.0 {
            bail!("opd_adv_clip ({}) must be finite and > 0", self.opd_adv_clip);
        }
        if self.grad_accum == 0 {
            bail!("grad_accum must be >= 1");
        }
        if !self.max_grad_norm.is_finite() || self.max_grad_norm <= 0.0 {
            bail!("max_grad_norm ({}) must be finite and > 0", self.max_grad_norm);
        }
        Ok(())
    }
}

/// Live Stage-1 / Stage-1b adapters held on `Tape<D>` during training and evaluation.
#[derive(Clone, Default)]
pub struct HealAdapters {
    pub lora: Option<RecutLora>,
    pub router_calib: Option<RouterCalib>,
    pub loop_deltas: Option<LoopCtrlDeltas>,
    pub expert_lora: Option<ExpertLora>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct HealStepEval {
    pub step: u64,
    pub mean_nll: f64,
    pub ppl: f64,
    pub tokens: usize,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct InklingHealSummary {
    pub n_layers: usize,
    pub n_experts: usize,
    pub top_k: usize,
    pub moe_inter: usize,
    pub rank: usize,
    pub alpha: f64,
    pub projs: Vec<String>,
    pub train_router: bool,
    pub train_router_bias: bool,
    pub train_loop_ctrl: bool,
    pub expert_rank: usize,
    pub expert_alpha: f64,
    pub steps_done: u64,
    pub rows_skipped_max_seq: usize,
    pub microbatches_seen: usize,
    pub skipped_non_finite: u64,
    pub first_step_ce: f64,
    pub last_step_ce: f64,
    pub mean_ce: f64,
    pub mean_opd_adv: f64,
    pub mean_kl: f64,
    pub max_router_delta_abs: f64,
    pub max_router_bias_shift: f64,
    pub max_loop_delta_abs: f64,
    pub max_expert_b_abs: f64,
    pub eval_history: Vec<HealStepEval>,
}

/// Evaluate held-out `Rung0Row` board WITH live `HealAdapters` active in O(1) per-visit VRAM.
#[allow(clippy::too_many_arguments)]
pub fn eval_inkling_board_with_heal<D: Device + 'static>(
    model_dir: &Path,
    model: &LoadedInkling,
    adapters: &HealAdapters,
    rows: &[Rung0Row],
    tok: Option<&Tokenizer>,
    effort: &str,
    max_seq: usize,
    tape: &mut Tape<D>,
) -> Result<InklingEvalReport> {
    if rows.is_empty() {
        bail!("eval_inkling_board_with_heal: empty board");
    }
    let t0 = Instant::now();
    let mut sum_nll = 0.0f64;
    let mut sum_tok = 0usize;
    let mut cat_nll: BTreeMap<String, (f64, usize)> = BTreeMap::new();
    let mut evaluated = 0usize;

    for row in rows {
        let (ids, lo) = match resolve_inkling_row(row, tok, effort, max_seq) {
            Ok(v) => v,
            Err(e) if max_seq > 0 && e.to_string().contains("max_seq") => continue,
            Err(e) => return Err(e),
        };
        if lo == 0 || lo >= ids.len() {
            continue;
        }
        let targets: Vec<u32> = ids[lo..].to_vec();
        for &tid in &targets {
            if (tid as usize) >= model.tail.cfg.vocab_unpadded {
                bail!(
                    "eval row {}: target token {tid} >= vocab_unpadded ({})",
                    row.id,
                    model.tail.cfg.vocab_unpadded
                );
            }
        }
        let res: Result<Vec<f64>> = (|| {
            let h0 = forward_embed(model, &ids, tape)?;
            let h_norm = model
                .tail
                .forward_from_boundary_eval_o1(
                    tape,
                    &h0,
                    &[],
                    adapters.lora.as_ref(),
                    adapters.loop_deltas.as_ref(),
                    adapters.router_calib.as_ref(),
                    adapters.expert_lora.as_ref(),
                    None,
                )
                .map_err(|e| anyhow!("eval row {} forward: {e}", row.id))?;
            let lps_t = model
                .tail
                .turn_logprobs(tape, &h_norm, lo, &targets, 64)
                .map_err(|e| anyhow!("eval row {} turn_logprobs: {e}", row.id))?;
            tape.read(&lps_t).map_err(|e| anyhow!("eval row {} read: {e}", row.id))
        })();
        let lps = match res {
            Ok(v) => {
                tape.end_step().map_err(|e| anyhow!("end_step: {e}"))?;
                v
            }
            Err(e) => {
                let _ = tape.end_step();
                return Err(e);
            }
        };
        let mut row_nll = 0.0f64;
        for &lp in &lps {
            if !lp.is_finite() {
                bail!("eval row {}: non-finite logprob ({lp})", row.id);
            }
            row_nll -= lp;
        }
        sum_nll += row_nll;
        sum_tok += lps.len();
        let entry = cat_nll.entry(row.category.clone()).or_insert((0.0, 0));
        entry.0 += row_nll;
        entry.1 += lps.len();
        evaluated += 1;
    }

    if sum_tok == 0 {
        bail!("eval_inkling_board_with_heal: 0 target tokens evaluated");
    }
    let mean_nll = sum_nll / (sum_tok as f64);
    let mut by_category_nll = BTreeMap::new();
    let mut by_category_ppl = BTreeMap::new();
    for (cat, (cn, ct)) in cat_nll {
        if ct > 0 {
            let m = cn / (ct as f64);
            by_category_nll.insert(cat.clone(), m);
            by_category_ppl.insert(cat, m.min(50.0).exp());
        }
    }
    Ok(InklingEvalReport {
        model_dir: model_dir.display().to_string(),
        rows: evaluated,
        n_layers: model.src_cfg.num_hidden_layers,
        n_experts: model.src_cfg.n_routed_experts,
        top_k: model.src_cfg.num_experts_per_tok,
        moe_inter: model.src_cfg.moe_intermediate_size,
        loop_start: model.src_cfg.loop_layer_index_start,
        loop_end: model.src_cfg.loop_layer_index_end,
        loop_passes: model.src_cfg.loop_num_passes,
        mean_nll,
        ppl: mean_nll.min(50.0).exp(),
        tokens: sum_tok,
        by_category_nll,
        by_category_ppl,
        ms_per_row: t0.elapsed().as_secs_f64() * 1000.0 / (evaluated.max(1) as f64),
    })
}

/// Atomically save Stage-1 / Stage-1b heal adapter (`d_router`, calibrated `router_bias`,
/// attention LoRA A/B, native `LoopCtrlDeltas`, and grouped `ExpertLora` A/B) to a single
/// canonical safetensors file (`format = "inkling-stage1-heal-v1"`).
pub fn save_heal_adapter_safetensors<D: Device + 'static>(
    tape: &Tape<D>,
    cfg: &InklingConfig,
    adapters: &HealAdapters,
    path: &Path,
) -> Result<()> {
    let mut owned: Vec<(String, Vec<usize>, Vec<u8>)> = Vec::new();
    let mut push_tensor = |name: String, shape: Vec<usize>, vals: &[f32]| {
        let mut bytes = Vec::with_capacity(vals.len() * 4);
        for &v in vals {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        owned.push((name, shape, bytes));
    };

    if let Some(rc) = adapters.router_calib.as_ref() {
        for (&il, lay) in &rc.layers {
            let dr: Vec<f32> = tape
                .read(&lay.d_router)
                .map_err(|e| anyhow!("read router.delta layer {il}: {e}"))?
                .into_iter()
                .map(|v| v as f32)
                .collect();
            push_tensor(format!("blk.{il}.router.delta"), lay.d_router.shape.to_vec(), &dr);
            let rb: Vec<f32> = lay.router_bias.iter().map(|&v| v as f32).collect();
            push_tensor(format!("blk.{il}.router.bias"), vec![rb.len()], &rb);
        }
    }

    let mut proj_names: Vec<String> = Vec::new();
    let (rank, alpha) = if let Some(l) = adapters.lora.as_ref() {
        for s in &l.sites {
            let p_str = match s.proj {
                LoraProj::Q => "q",
                LoraProj::K => "k",
                LoraProj::V => "v",
                LoraProj::O => "o",
                LoraProj::Rel => "r",
                LoraProj::Gate => "gate",
                LoraProj::Sink => "sink",
            };
            if !proj_names.iter().any(|x| x == p_str) {
                proj_names.push(p_str.to_string());
            }
            let av: Vec<f32> = tape
                .read(&s.a)
                .map_err(|e| anyhow!("read lora_a L{} {p_str}: {e}", s.layer))?
                .into_iter()
                .map(|v| v as f32)
                .collect();
            let bv: Vec<f32> = tape
                .read(&s.b)
                .map_err(|e| anyhow!("read lora_b L{} {p_str}: {e}", s.layer))?
                .into_iter()
                .map(|v| v as f32)
                .collect();
            push_tensor(format!("blk.{}.{}.lora_a", s.layer, s.proj.stem()), s.a.shape.to_vec(), &av);
            push_tensor(format!("blk.{}.{}.lora_b", s.layer, s.proj.stem()), s.b.shape.to_vec(), &bv);
        }
        (l.rank, l.alpha)
    } else {
        (0usize, 0.0f64)
    };

    let has_loop = if let Some(ld) = adapters.loop_deltas.as_ref() {
        for (&il, lay) in &ld.layers {
            let mq: Vec<f32> = tape
                .read(&lay.d_msg_query)
                .map_err(|e| anyhow!("read loop_msg_query L{il}: {e}"))?
                .into_iter()
                .map(|v| v as f32)
                .collect();
            push_tensor(
                format!("blk.{il}.loop_msg_query.weight.delta"),
                lay.d_msg_query.shape.to_vec(),
                &mq,
            );
            for (c, &site) in LOOP_CTRL_SITES.iter().enumerate() {
                let fv: Vec<f32> = tape
                    .read(&lay.d_forget[c])
                    .map_err(|e| anyhow!("read loop_{site}_ctrl_forget L{il}: {e}"))?
                    .into_iter()
                    .map(|v| v as f32)
                    .collect();
                let gv: Vec<f32> = tape
                    .read(&lay.d_gain[c])
                    .map_err(|e| anyhow!("read loop_{site}_ctrl_gain L{il}: {e}"))?
                    .into_iter()
                    .map(|v| v as f32)
                    .collect();
                push_tensor(
                    format!("blk.{il}.loop_{site}_ctrl_forget.weight.delta"),
                    lay.d_forget[c].shape.to_vec(),
                    &fv,
                );
                push_tensor(
                    format!("blk.{il}.loop_{site}_ctrl_gain.weight.delta"),
                    lay.d_gain[c].shape.to_vec(),
                    &gv,
                );
            }
        }
        !ld.is_empty()
    } else {
        false
    };

    let (expert_rank, expert_alpha) = if let Some(el) = adapters.expert_lora.as_ref() {
        for (&il, lay) in &el.layers {
            for (suffix, t) in [
                ("expert_gate_up.lora_a", &lay.gu_a),
                ("expert_gate_up.lora_b", &lay.gu_b),
                ("expert_down.lora_a", &lay.dn_a),
                ("expert_down.lora_b", &lay.dn_b),
            ] {
                let v: Vec<f32> = tape
                    .read(t)
                    .map_err(|e| anyhow!("read {suffix} L{il}: {e}"))?
                    .into_iter()
                    .map(|x| x as f32)
                    .collect();
                push_tensor(format!("blk.{il}.{suffix}"), t.shape.to_vec(), &v);
            }
        }
        (el.rank, el.alpha)
    } else {
        (0usize, 0.0f64)
    };

    let mut meta = HashMap::new();
    meta.insert("format".to_string(), "inkling-stage1-heal-v1".to_string());
    meta.insert("n_layers".to_string(), cfg.num_hidden_layers.to_string());
    meta.insert("n_experts".to_string(), cfg.n_routed_experts.to_string());
    meta.insert("hidden_size".to_string(), cfg.hidden_size.to_string());
    meta.insert("rank".to_string(), rank.to_string());
    meta.insert("alpha".to_string(), format!("{alpha}"));
    meta.insert("projs".to_string(), proj_names.join(","));
    meta.insert("train_loop_ctrl".to_string(), has_loop.to_string());
    meta.insert("expert_rank".to_string(), expert_rank.to_string());
    meta.insert("expert_alpha".to_string(), format!("{expert_alpha}"));

    let views: Vec<(String, TensorView<'_>)> = owned
        .iter()
        .map(|(n, sh, b)| Ok((n.clone(), TensorView::new(Dtype::F32, sh.clone(), b)?)))
        .collect::<Result<Vec<_>>>()?;
    let raw = safetensors::serialize(views, Some(meta))?;
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).with_context(|| format!("mkdir {}", parent.display()))?;
        }
    }
    write_atomic_bytes(path, &raw)
}

struct ParamGroupOpt {
    params: Vec<Tensor>,
    opt: AdamW,
    acc: Vec<Vec<f32>>,
    lr_peak: f64,
}

impl ParamGroupOpt {
    fn new(params: Vec<Tensor>, lr_peak: f64, wd: f64) -> Self {
        let sizes: Vec<usize> = params.iter().map(|t| t.numel()).collect();
        let acc = sizes.iter().map(|&n| vec![0.0f32; n]).collect();
        Self {
            params,
            opt: AdamW::with_weight_decay(&sizes, wd),
            acc,
            lr_peak,
        }
    }

    fn is_empty(&self) -> bool {
        self.params.is_empty()
    }

    fn zero_acc(&mut self) {
        for g in &mut self.acc {
            g.fill(0.0);
        }
    }

    fn accumulate<D: Device + 'static>(&mut self, tape: &Tape<D>) -> Result<()> {
        for (dst, p) in self.acc.iter_mut().zip(self.params.iter()) {
            if let Some(gt) = tape.grad(p) {
                let gv = tape.read(&gt).map_err(|e| anyhow!("read grad: {e}"))?;
                for (a, &g) in dst.iter_mut().zip(gv.iter()) {
                    *a += g as f32;
                }
            }
        }
        Ok(())
    }

    fn scale_and_check_finite(&mut self, accum_count: usize) -> bool {
        let inv = 1.0 / (accum_count.max(1) as f32);
        let mut ok = true;
        for g in &mut self.acc {
            for v in g.iter_mut() {
                *v *= inv;
                if !v.is_finite() {
                    ok = false;
                }
            }
        }
        ok
    }

    fn clip_and_check(&mut self, max_grad_norm: f64) -> bool {
        if self.params.is_empty() || self.lr_peak <= 0.0 {
            return true;
        }
        let mut slices: Vec<&mut [f32]> = self.acc.iter_mut().map(|v| v.as_mut_slice()).collect();
        clip_grad_norm(&mut slices, max_grad_norm).is_finite()
    }

    fn commit_step<D: Device + 'static>(
        &mut self,
        tape: &mut Tape<D>,
        step_1based: u64,
        warmup: u64,
        total_steps: u64,
    ) -> Result<()> {
        if self.params.is_empty() || self.lr_peak <= 0.0 {
            self.zero_acc();
            return Ok(());
        }
        let lr = lr_at(step_1based, self.lr_peak, warmup, total_steps.max(1));
        let mut weights: Vec<Vec<f32>> = Vec::with_capacity(self.params.len());
        for p in &self.params {
            let v = tape.read(p).map_err(|e| anyhow!("read param: {e}"))?;
            weights.push(v.into_iter().map(|x| x as f32).collect());
        }
        {
            let mut ps: Vec<&mut [f32]> = weights.iter_mut().map(|v| v.as_mut_slice()).collect();
            let gs: Vec<&[f32]> = self.acc.iter().map(|v| v.as_slice()).collect();
            self.opt.step(&mut ps, &gs, lr);
        }
        for (p, w) in self.params.iter().zip(weights.iter()) {
            tape.dev
                .upload_f32(p, w)
                .map_err(|e| anyhow!("upload param: {e}"))?;
        }
        self.zero_acc();
        Ok(())
    }
}

struct MicroMetrics {
    mean_ce: f64,
    mean_opd_adv: f64,
    mean_kl: f64,
}

#[allow(clippy::too_many_arguments)]
fn microbatch_heal_row<D: Device + 'static>(
    tape: &mut Tape<D>,
    model: &LoadedInkling,
    adapters: &HealAdapters,
    load_stats: Option<&mut RouterLoadStats>,
    row: &TeacherCachedRow,
    cfg: &InklingHealConfig,
    opt_lora: &mut ParamGroupOpt,
    opt_router: &mut ParamGroupOpt,
    opt_loop: &mut ParamGroupOpt,
    opt_expert: &mut ParamGroupOpt,
) -> Result<MicroMetrics> {
    let ids = if cfg.max_seq > 0 && row.ids.len() > cfg.max_seq {
        if row.lo + 1 >= cfg.max_seq {
            bail!("row {}: lo={} leaves no room under max_seq={}", row.id, row.lo, cfg.max_seq);
        }
        &row.ids[..cfg.max_seq]
    } else {
        row.ids.as_slice()
    };
    let targets = &ids[row.lo..];
    let n_tgt = targets.len();
    let teacher_lps = &row.teacher_lps[..n_tgt];

    let res: Result<MicroMetrics> = (|| {
        let h0 = forward_embed(model, ids, tape)?;
        let h_norm = model
            .tail
            .forward_from_boundary_with_all(
                tape,
                &h0,
                &[],
                adapters.lora.as_ref(),
                adapters.loop_deltas.as_ref(),
                adapters.router_calib.as_ref(),
                adapters.expert_lora.as_ref(),
                load_stats,
                cfg.checkpoint,
            )
            .map_err(|e| anyhow!("row {} forward: {e}", row.id))?;
        let chunk = n_tgt.clamp(1, 32);
        let lp_t = model
            .tail
            .turn_logprobs(tape, &h_norm, row.lo, targets, chunk)
            .map_err(|e| anyhow!("row {} turn_logprobs: {e}", row.id))?;
        let student_lps = tape.read(&lp_t).map_err(|e| anyhow!("read student lps: {e}"))?;

        let inv_n = 1.0 / (n_tgt as f64);
        let mut seed = vec![0.0f64; n_tgt];
        let mut ce_sum = 0.0f64;
        let mut adv_sum = 0.0f64;
        for i in 0..n_tgt {
            let ps = student_lps[i];
            let pt = teacher_lps[i] as f64;
            ce_sum += -ps;
            let adv = if cfg.opd_weight > 0.0 {
                (clamped_advantage(pt as f32, ps as f32) as f64).min(cfg.opd_adv_clip)
            } else {
                0.0
            };
            adv_sum += adv;
            seed[i] = -(cfg.ce_weight + cfg.opd_weight * adv) * inv_n;
        }

        // Optional sparse top-K forward-KL term over teacher's top-K mass (exact full-vocab log-softmax via Op::LeanHead)
        let mut kl_sum = 0.0f64;
        let use_kl = cfg.kl_weight > 0.0 && !row.topk_ids.is_empty() && row.topk_ids.len() >= n_tgt;
        let mut kl_terms: Vec<(Tensor, Vec<f64>)> = Vec::new();
        if use_kl {
            let k_width = row.topk_ids[0].len();
            // Compute renormalized teacher top-K distribution (q_{i,k}, log q_{i,k}) so KL >= 0 by Gibbs' inequality
            let mut q_dist: Vec<Vec<(f64, f64)>> = Vec::with_capacity(n_tgt);
            for i in 0..n_tgt {
                let tlps = &row.topk_lps[i];
                let mx = tlps.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
                let exps: Vec<f64> = tlps.iter().map(|&v| (v as f64 - mx).exp()).collect();
                let z: f64 = exps.iter().sum::<f64>().max(1e-30);
                let ln_z = z.ln();
                q_dist.push(
                    tlps.iter()
                        .zip(exps.iter())
                        .map(|(&v, &e)| (e / z, (v as f64 - mx) - ln_z))
                        .collect(),
                );
            }
            for slot in 0..k_width {
                let slot_targets: Vec<u32> = (0..n_tgt).map(|i| row.topk_ids[i][slot]).collect();
                let slot_lp = model
                    .tail
                    .turn_logprobs(tape, &h_norm, row.lo, &slot_targets, chunk)
                    .map_err(|e| anyhow!("row {} kl slot {slot}: {e}", row.id))?;
                let slot_vals = tape.read(&slot_lp).map_err(|e| anyhow!("read kl slot {slot}: {e}"))?;
                let mut slot_seed = vec![0.0f64; n_tgt];
                for i in 0..n_tgt {
                    let (q, log_q) = q_dist[i][slot];
                    kl_sum += q * (log_q - slot_vals[i]);
                    slot_seed[i] = -cfg.kl_weight * q * inv_n;
                }
                kl_terms.push((slot_lp, slot_seed));
            }
        }

        // Skip backward completely in router-bias-only mode when no gradient-carrying leaves exist
        if !opt_lora.is_empty()
            || !opt_router.is_empty()
            || !opt_loop.is_empty()
            || !opt_expert.is_empty()
        {
            // Sum CE+OPD weighted scalar + optional sparse KL terms into one scalar loss for a single backward pass!
            let seed_t = tape
                .leaf_f32(
                    &heal_uniq("heal_seed"),
                    &[n_tgt],
                    &seed.iter().map(|&v| v as f32).collect::<Vec<_>>(),
                    Life::Step,
                    false,
                )
                .map_err(|e| anyhow!("upload seed: {e}"))?;
            let mut weighted = tape.op(Op::Mul, &[&lp_t, &seed_t]).map_err(|e| anyhow!("{e}"))?;
            for (kl_lp, kl_seed) in kl_terms {
                let ks_t = tape
                    .leaf_f32(
                        &heal_uniq("heal_kl_seed"),
                        &[n_tgt],
                        &kl_seed.iter().map(|&v| v as f32).collect::<Vec<_>>(),
                        Life::Step,
                        false,
                    )
                    .map_err(|e| anyhow!("upload kl seed: {e}"))?;
                let kw = tape.op(Op::Mul, &[&kl_lp, &ks_t]).map_err(|e| anyhow!("{e}"))?;
                weighted = tape.op(Op::Add, &[&weighted, &kw]).map_err(|e| anyhow!("{e}"))?;
            }
            let w3 = tape
                .op(Op::Reshape { shape: Rc::from(vec![1, n_tgt, 1]) }, &[&weighted])
                .map_err(|e| anyhow!("{e}"))?;
            let wm = tape.op(Op::MeanRows, &[&w3]).map_err(|e| anyhow!("{e}"))?;
            // MeanRows divides by n_tgt, while seed already divided by n_tgt -> scale back by n_tgt for exact grad!
            let loss_scalar = tape
                .op(Op::Scale(n_tgt as f64), &[&wm])
                .map_err(|e| anyhow!("{e}"))?;
            let loss_1 = tape
                .op(Op::Reshape { shape: Rc::from(vec![1]) }, &[&loss_scalar])
                .map_err(|e| anyhow!("{e}"))?;

            tape.backward(&loss_1, Some(&[1.0]))
                .map_err(|e| anyhow!("row {} backward: {e}", row.id))?;
            opt_lora.accumulate(tape)?;
            opt_router.accumulate(tape)?;
            opt_loop.accumulate(tape)?;
            opt_expert.accumulate(tape)?;
        }

        Ok(MicroMetrics {
            mean_ce: ce_sum * inv_n,
            mean_opd_adv: adv_sum * inv_n,
            mean_kl: if use_kl { kl_sum * inv_n } else { 0.0 },
        })
    })();

    if res.is_err() {
        let _ = tape.end_step();
        return res;
    }
    tape.end_step().map_err(|e| anyhow!("end_step: {e}"))?;
    res
}

/// Run Stage-1 / Stage-1b Same-Vocab OPD + Router + Attention LoRA + Loop-Controller + Expert LoRA
/// Healing on `model`.
#[allow(clippy::too_many_arguments)]
pub fn run_inkling_stage1_heal<D: Device + 'static>(
    tape: &mut Tape<D>,
    model_dir: &Path,
    model: &LoadedInkling,
    train_rows: &[TeacherCachedRow],
    eval_board: Option<&[Rung0Row]>,
    tok: Option<&Tokenizer>,
    effort: &str,
    cfg: &InklingHealConfig,
    out_dir: Option<&Path>,
) -> Result<(HealAdapters, InklingHealSummary)> {
    cfg.validate()?;
    if train_rows.is_empty() {
        bail!("run_inkling_stage1_heal: train_rows must be non-empty");
    }
    if cfg.train_loop_ctrl && (!model.tail.cfg.is_looped() || model.tail.cfg.loop_gate_rank == 0) {
        bail!(
            "run_inkling_stage1_heal: --train-loop-ctrl requires a looped Inkling-2 model with loop_gate_rank > 0 (got loop_count={}, loop_gate_rank={})",
            model.tail.cfg.loop_count,
            model.tail.cfg.loop_gate_rank
        );
    }
    let mut usable_rows: Vec<&TeacherCachedRow> = Vec::with_capacity(train_rows.len());
    let mut rows_skipped_max_seq = 0usize;
    for r in train_rows {
        r.validate(model.tail.cfg.vocab_padded, model.tail.cfg.vocab_unpadded)?;
        if cfg.max_seq > 0 && r.lo + 1 >= cfg.max_seq {
            rows_skipped_max_seq += 1;
            continue;
        }
        usable_rows.push(r);
    }
    if rows_skipped_max_seq > 0 {
        eprintln!(
            "small-inkling-heal-sit: skipped {rows_skipped_max_seq} row(s) with lo+1 >= --max-seq {}",
            cfg.max_seq
        );
    }
    if usable_rows.is_empty() {
        bail!(
            "run_inkling_stage1_heal: 0 usable training rows remain after --max-seq {} filter (skipped={rows_skipped_max_seq})",
            cfg.max_seq
        );
    }
    if cfg.kl_weight > 0.0 && usable_rows.iter().any(|r| r.topk_ids.is_empty()) {
        bail!(
            "run_inkling_stage1_heal: kl_weight ({}) > 0 requires every teacher cache row to carry sparse top-K log-probs (--top-k > 0)",
            cfg.kl_weight
        );
    }

    let n_layers = model.src_cfg.num_hidden_layers;
    let projs = cfg.parsed_projs()?;
    let lora = if !projs.is_empty() {
        Some(
            RecutLora::init_zero(tape, &model.tail.cfg, 0, n_layers, &projs, cfg.rank, cfg.alpha, cfg.seed)
                .map_err(|e| anyhow!("init RecutLora: {e}"))?,
        )
    } else {
        None
    };
    let router_calib = if cfg.train_router || cfg.train_router_bias {
        Some(
            RouterCalib::init_zero(tape, &model.tail, 0, n_layers, cfg.train_router)
                .map_err(|e| anyhow!("init RouterCalib: {e}"))?,
        )
    } else {
        None
    };
    let loop_deltas = if cfg.train_loop_ctrl {
        let ld = LoopCtrlDeltas::init_zero(tape, &model.tail.cfg, 0, n_layers)
            .map_err(|e| anyhow!("init LoopCtrlDeltas: {e}"))?;
        if ld.is_empty() {
            bail!("init LoopCtrlDeltas produced 0 loop layers");
        }
        Some(ld)
    } else {
        None
    };
    let expert_lora = if cfg.expert_rank > 0 {
        let el = ExpertLora::init_zero(
            tape,
            &model.tail,
            0,
            n_layers,
            cfg.expert_rank,
            cfg.expert_alpha,
            cfg.seed,
        )
        .map_err(|e| anyhow!("init ExpertLora: {e}"))?;
        if el.is_empty() {
            bail!("init ExpertLora produced 0 layers");
        }
        Some(el)
    } else {
        None
    };
    let mut adapters = HealAdapters {
        lora,
        router_calib,
        loop_deltas,
        expert_lora,
    };

    let init_biases: BTreeMap<usize, Vec<f64>> = adapters
        .router_calib
        .as_ref()
        .map(|rc| rc.layers.iter().map(|(&il, l)| (il, l.router_bias.clone())).collect())
        .unwrap_or_default();

    let lora_params = adapters.lora.as_ref().map(|l| l.param_tensors()).unwrap_or_default();
    let router_params = if cfg.train_router {
        adapters
            .router_calib
            .as_ref()
            .map(|r| r.param_tensors())
            .unwrap_or_default()
    } else {
        Vec::new()
    };
    let loop_params = adapters
        .loop_deltas
        .as_ref()
        .map(|d| d.param_tensors())
        .unwrap_or_default();
    let expert_params = adapters
        .expert_lora
        .as_ref()
        .map(|e| e.param_tensors())
        .unwrap_or_default();

    let mut opt_lora = ParamGroupOpt::new(lora_params, cfg.lr_lora, cfg.wd);
    let mut opt_router = ParamGroupOpt::new(router_params, cfg.lr_router, cfg.wd);
    let mut opt_loop = ParamGroupOpt::new(loop_params, cfg.lr_loop_ctrl, cfg.wd);
    let mut opt_expert = ParamGroupOpt::new(expert_params, cfg.lr_expert_lora, cfg.wd);
    let mut load_stats = RouterLoadStats::default();

    let target_steps = if cfg.total_steps > 0 {
        cfg.total_steps
    } else {
        usable_rows.len().div_ceil(cfg.grad_accum) as u64
    };

    let mut eval_history = Vec::new();
    let mut best_eval_nll = f64::INFINITY;
    let t_sit = Instant::now();
    if let Some(eb) = eval_board {
        if !eb.is_empty() {
            let rep = eval_inkling_board_with_heal(
                model_dir,
                model,
                &adapters,
                eb,
                tok,
                effort,
                cfg.max_seq,
                tape,
            )?;
            best_eval_nll = rep.mean_nll;
            eprintln!(
                "small-inkling-heal-sit: eval step 0 nll={:.4} ppl={:.4} (toks={})",
                rep.mean_nll, rep.ppl, rep.tokens
            );
            eval_history.push(HealStepEval {
                step: 0,
                mean_nll: rep.mean_nll,
                ppl: rep.ppl,
                tokens: rep.tokens,
            });
        }
    }

    let mut row_idx = 0usize;
    let mut steps_done = 0u64;
    let mut skipped_non_finite = 0u64;
    let mut microbatches_seen = 0usize;
    let mut ce_sum = 0.0f64;
    let mut adv_sum = 0.0f64;
    let mut kl_sum = 0.0f64;
    let mut first_step_ce = 0.0f64;
    let mut last_step_ce = 0.0f64;

    for step in 0..target_steps {
        load_stats.clear();
        let mut step_ce = 0.0f64;
        for _ in 0..cfg.grad_accum {
            let row = usable_rows[row_idx % usable_rows.len()];
            row_idx += 1;
            let m = microbatch_heal_row(
                tape,
                model,
                &adapters,
                cfg.train_router_bias.then_some(&mut load_stats),
                row,
                cfg,
                &mut opt_lora,
                &mut opt_router,
                &mut opt_loop,
                &mut opt_expert,
            )?;
            step_ce += m.mean_ce;
            ce_sum += m.mean_ce;
            adv_sum += m.mean_opd_adv;
            kl_sum += m.mean_kl;
            microbatches_seen += 1;
        }
        let step_ce_avg = step_ce / (cfg.grad_accum as f64);
        if step == 0 {
            first_step_ce = step_ce_avg;
        }
        last_step_ce = step_ce_avg;

        // Two-phase atomic finite + clip validation across ALL FOUR groups before mutating any!
        let check_grp = |g: &mut ParamGroupOpt| -> bool {
            (g.is_empty() || g.scale_and_check_finite(cfg.grad_accum))
                && g.clip_and_check(cfg.max_grad_norm)
        };
        let all_ok = check_grp(&mut opt_lora)
            & check_grp(&mut opt_router)
            & check_grp(&mut opt_loop)
            & check_grp(&mut opt_expert);
        if !all_ok {
            opt_lora.zero_acc();
            opt_router.zero_acc();
            opt_loop.zero_acc();
            opt_expert.zero_acc();
            skipped_non_finite += 1;
            continue;
        }

        // `lr_at` uses 1-based step indexing (`step_1based = 1..=target_steps`)!
        let step_1based = steps_done + 1;
        opt_lora.commit_step(tape, step_1based, cfg.warmup_steps, target_steps)?;
        opt_router.commit_step(tape, step_1based, cfg.warmup_steps, target_steps)?;
        opt_loop.commit_step(tape, step_1based, cfg.warmup_steps, target_steps)?;
        opt_expert.commit_step(tape, step_1based, cfg.warmup_steps, target_steps)?;

        if cfg.train_router_bias {
            if let Some(rc) = adapters.router_calib.as_mut() {
                rc.step_biases(&load_stats, model.tail.cfg.top_k, cfg.bias_lr);
            }
        }
        steps_done += 1;
        if steps_done == 1 || steps_done % 5 == 0 || steps_done == target_steps {
            let el = t_sit.elapsed().as_secs_f64();
            let d = microbatches_seen.max(1) as f64;
            eprintln!(
                "small-inkling-heal-sit: step {steps_done}/{target_steps} step_ce={step_ce_avg:.4} mean_ce={:.4} opd_adv={:.4} kl={:.4} ({:.1}s, {:.2}s/step)",
                ce_sum / d,
                adv_sum / d,
                kl_sum / d,
                el,
                el / steps_done as f64,
            );
        }

        if cfg.eval_every > 0 && steps_done.is_multiple_of(cfg.eval_every) && steps_done < target_steps {
            if let Some(eb) = eval_board {
                if !eb.is_empty() {
                    let rep = eval_inkling_board_with_heal(
                        model_dir,
                        model,
                        &adapters,
                        eb,
                        tok,
                        effort,
                        cfg.max_seq,
                        tape,
                    )?;
                    eprintln!(
                        "small-inkling-heal-sit: eval step {steps_done} nll={:.4} ppl={:.4} (best_nll={:.4}, toks={})",
                        rep.mean_nll, rep.ppl, best_eval_nll.min(rep.mean_nll), rep.tokens
                    );
                    if rep.mean_nll < best_eval_nll {
                        best_eval_nll = rep.mean_nll;
                        if let Some(dir) = out_dir {
                            fs::create_dir_all(dir).with_context(|| format!("mkdir {}", dir.display()))?;
                            save_heal_adapter_safetensors(
                                tape,
                                &model.src_cfg,
                                &adapters,
                                &dir.join("heal_adapter.best.safetensors"),
                            )?;
                        }
                    }
                    eval_history.push(HealStepEval {
                        step: steps_done,
                        mean_nll: rep.mean_nll,
                        ppl: rep.ppl,
                        tokens: rep.tokens,
                    });
                }
            }
        }
    }

    if let Some(eb) = eval_board {
        if !eb.is_empty() {
            let rep = eval_inkling_board_with_heal(
                model_dir,
                model,
                &adapters,
                eb,
                tok,
                effort,
                cfg.max_seq,
                tape,
            )?;
            eprintln!(
                "small-inkling-heal-sit: eval final step {steps_done} nll={:.4} ppl={:.4} (best_nll={:.4}, toks={})",
                rep.mean_nll, rep.ppl, best_eval_nll.min(rep.mean_nll), rep.tokens
            );
            if rep.mean_nll < best_eval_nll {
                if let Some(dir) = out_dir {
                    fs::create_dir_all(dir).with_context(|| format!("mkdir {}", dir.display()))?;
                    save_heal_adapter_safetensors(
                        tape,
                        &model.src_cfg,
                        &adapters,
                        &dir.join("heal_adapter.best.safetensors"),
                    )?;
                }
            }
            eval_history.push(HealStepEval {
                step: steps_done,
                mean_nll: rep.mean_nll,
                ppl: rep.ppl,
                tokens: rep.tokens,
            });
        }
    }

    let mut max_router_delta_abs = 0.0f64;
    let mut max_router_bias_shift = 0.0f64;
    if let Some(rc) = adapters.router_calib.as_ref() {
        for (&il, lay) in &rc.layers {
            let dr = tape.read(&lay.d_router).map_err(|e| anyhow!("{e}"))?;
            for &v in &dr {
                max_router_delta_abs = max_router_delta_abs.max(v.abs());
            }
            if let Some(init_b) = init_biases.get(&il) {
                for (&a, &b) in lay.router_bias.iter().zip(init_b.iter()) {
                    max_router_bias_shift = max_router_bias_shift.max((a - b).abs());
                }
            }
        }
    }
    let mut max_loop_delta_abs = 0.0f64;
    if let Some(ld) = adapters.loop_deltas.as_ref() {
        for t in ld.param_tensors() {
            let vs = tape.read(&t).map_err(|e| anyhow!("{e}"))?;
            for &v in &vs {
                max_loop_delta_abs = max_loop_delta_abs.max(v.abs());
            }
        }
    }
    let mut max_expert_b_abs = 0.0f64;
    if let Some(el) = adapters.expert_lora.as_ref() {
        for lay in el.layers.values() {
            for t in [&lay.gu_b, &lay.dn_b] {
                let vs = tape.read(t).map_err(|e| anyhow!("{e}"))?;
                for &v in &vs {
                    max_expert_b_abs = max_expert_b_abs.max(v.abs());
                }
            }
        }
    }

    let denom = microbatches_seen.max(1) as f64;
    let summary = InklingHealSummary {
        n_layers,
        n_experts: model.src_cfg.n_routed_experts,
        top_k: model.src_cfg.num_experts_per_tok,
        moe_inter: model.src_cfg.moe_intermediate_size,
        rank: cfg.rank,
        alpha: cfg.alpha,
        projs: cfg.projs.clone(),
        train_router: cfg.train_router,
        train_router_bias: cfg.train_router_bias,
        train_loop_ctrl: cfg.train_loop_ctrl,
        expert_rank: cfg.expert_rank,
        expert_alpha: cfg.expert_alpha,
        steps_done,
        rows_skipped_max_seq,
        microbatches_seen,
        skipped_non_finite,
        first_step_ce,
        last_step_ce,
        mean_ce: ce_sum / denom,
        mean_opd_adv: adv_sum / denom,
        mean_kl: kl_sum / denom,
        max_router_delta_abs,
        max_router_bias_shift,
        max_loop_delta_abs,
        max_expert_b_abs,
        eval_history,
    };

    if let Some(dir) = out_dir {
        fs::create_dir_all(dir).with_context(|| format!("mkdir {}", dir.display()))?;
        save_heal_adapter_safetensors(
            tape,
            &model.src_cfg,
            &adapters,
            &dir.join("heal_adapter.safetensors"),
        )?;
        write_atomic_bytes(
            &dir.join("heal-summary.json"),
            (serde_json::to_string_pretty(&summary)? + "\n").as_bytes(),
        )?;
    }

    Ok((adapters, summary))
}

// ---------------------------------------------------------------------------
// 3. Merge Healed Router + Attention LoRA into Adapted Checkpoint (`small-inkling-merge-heal`)
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum AttnMergeDtype {
    F32,
    Bf16,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MergeHealReport {
    pub src_dir: String,
    pub adapter_path: String,
    pub out_dir: String,
    pub attn_dtype: String,
    pub router_layers_merged: usize,
    pub router_bias_layers_merged: usize,
    pub attn_lora_sites_merged: usize,
    pub loop_ctrl_tensors_merged: usize,
    pub expert_lora_sites_merged: usize,
    pub max_attn_delta_abs: f64,
    pub max_router_delta_abs: f64,
    pub max_loop_delta_abs: f64,
    pub max_expert_delta_abs: f64,
    pub elapsed_s: f64,
}

fn view_to_f32(view: &TensorView<'_>, name: &str) -> Result<Vec<f32>> {
    let d = view.data();
    let vals: Vec<f32> = match view.dtype() {
        Dtype::F32 => d
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect(),
        Dtype::BF16 => d
            .chunks_exact(2)
            .map(|c| bf16::from_le_bytes([c[0], c[1]]).to_f32())
            .collect(),
        Dtype::F16 => d
            .chunks_exact(2)
            .map(|c| half::f16::from_le_bytes([c[0], c[1]]).to_f32())
            .collect(),
        other => bail!("tensor {name:?} has unsupported dtype {other:?}"),
    };
    if vals.iter().any(|v| !v.is_finite()) {
        bail!("tensor {name:?} contains non-finite values");
    }
    Ok(vals)
}

fn f32_to_le_bytes(v: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(v.len() * 4);
    for &x in v {
        out.extend_from_slice(&x.to_le_bytes());
    }
    out
}

fn f32_to_bf16_le_bytes(v: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(v.len() * 2);
    for &x in v {
        out.extend_from_slice(&bf16::from_f32(x).to_bits().to_le_bytes());
    }
    out
}

fn tml_attn_key_for_proj(il: usize, proj: LoraProj) -> String {
    let suffix = match proj {
        LoraProj::Q => "wq_du.weight",
        LoraProj::K => "wk_dv.weight",
        LoraProj::V => "wv_dv.weight",
        LoraProj::O => "wo_ud.weight",
        LoraProj::Rel => "wr_du.weight",
        LoraProj::Gate => "gate_attn.weight",
        LoraProj::Sink => "attn_sink_proj.weight",
    };
    format!("model.llm.layers.{il}.attn.{suffix}")
}

fn tml_loop_ctrl_who(site: &str) -> Result<&'static str> {
    match site {
        "q" => Ok("attn"),
        "k" => Ok("k"),
        "v" => Ok("v"),
        "ffn" => Ok("mlp"),
        other => bail!("unknown loop controller site {other:?}"),
    }
}

/// Fold grouped expert LoRA `scale * (B [E, rows, r] @ A [E, r, cols])` directly into an
/// unquantized BF16/F32 expert weight tensor `[E, rows, cols]` in parallel across experts.
///
/// When `interleave == true` (`w13_weight`), `B @ A` is computed in logical deinterleaved order
/// (`[0..rows/2] = gate`, `[rows/2..rows] = up`) and written back to TML's alternating on-disk
/// rows (`disk_row = 2 * (r_i % half) + (r_i / half)`), preserving the source dtype with zero
/// temporary full-tensor F32 copy.
#[allow(clippy::too_many_arguments)]
fn fold_grouped_lora_into_bytes(
    src_key: &str,
    base_view: &TensorView<'_>,
    a_vals: &[f32],
    b_vals: &[f32],
    ne: usize,
    rows: usize,
    cols: usize,
    rank: usize,
    scale: f64,
    interleave: bool,
) -> Result<(Dtype, Vec<u8>, f64)> {
    if interleave && (rows == 0 || !rows.is_multiple_of(2)) {
        bail!("{src_key}: interleaved expert rows ({rows}) must be positive and even");
    }
    let out_dt = match base_view.dtype() {
        Dtype::BF16 => Dtype::BF16,
        Dtype::F32 => Dtype::F32,
        other => bail!("{src_key}: expert LoRA merge requires unquantized BF16 or F32 weights, got {other:?}"),
    };
    let elem_bytes = if out_dt == Dtype::BF16 { 2usize } else { 4usize };
    let exp_elems = rows
        .checked_mul(cols)
        .ok_or_else(|| anyhow!("{src_key}: rows*cols overflow"))?;
    let exp_bytes = exp_elems
        .checked_mul(elem_bytes)
        .ok_or_else(|| anyhow!("{src_key}: expert byte size overflow"))?;
    let total_bytes = ne
        .checked_mul(exp_bytes)
        .ok_or_else(|| anyhow!("{src_key}: total byte size overflow"))?;
    let base_data = base_view.data();
    if base_data.len() != total_bytes {
        bail!(
            "{src_key}: byte length {} != expected {total_bytes}",
            base_data.len()
        );
    }

    let mut out_bytes = vec![0u8; total_bytes];
    let n_threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4)
        .min(ne)
        .max(1);
    let exps_per_worker = ne.div_ceil(n_threads);
    let half = rows / 2;

    let mut max_delta_abs = 0.0f64;
    let worker_results: Vec<Result<f64>> = std::thread::scope(|s| {
        let mut handles = Vec::new();
        for (wi, out_chunk) in out_bytes
            .chunks_mut(exps_per_worker * exp_bytes)
            .enumerate()
        {
            let e_start = wi * exps_per_worker;
            let e_count = out_chunk.len() / exp_bytes;
            let base_slice = &base_data[e_start * exp_bytes..(e_start + e_count) * exp_bytes];
            let a_slice = &a_vals[e_start * rank * cols..(e_start + e_count) * rank * cols];
            let b_slice = &b_vals[e_start * rows * rank..(e_start + e_count) * rows * rank];
            handles.push(s.spawn(move || -> Result<f64> {
                let mut local_max = 0.0f64;
                let mut delta_row = vec![0.0f64; cols];
                for local_e in 0..e_count {
                    let a_e = &a_slice[local_e * rank * cols..(local_e + 1) * rank * cols];
                    let b_e = &b_slice[local_e * rows * rank..(local_e + 1) * rows * rank];
                    let base_e = &base_slice[local_e * exp_bytes..(local_e + 1) * exp_bytes];
                    let out_e = &mut out_chunk[local_e * exp_bytes..(local_e + 1) * exp_bytes];
                    for r_i in 0..rows {
                        delta_row.fill(0.0);
                        let b_row = &b_e[r_i * rank..(r_i + 1) * rank];
                        for k_i in 0..rank {
                            let bk = scale * (b_row[k_i] as f64);
                            if bk == 0.0 {
                                continue;
                            }
                            let a_row = &a_e[k_i * cols..(k_i + 1) * cols];
                            for c_i in 0..cols {
                                delta_row[c_i] += bk * (a_row[c_i] as f64);
                            }
                        }
                        let disk_row = if interleave {
                            2 * (r_i % half) + (r_i / half)
                        } else {
                            r_i
                        };
                        let row_off = disk_row * cols * elem_bytes;
                        let src_row_bytes = &base_e[row_off..row_off + cols * elem_bytes];
                        let dst_row_bytes = &mut out_e[row_off..row_off + cols * elem_bytes];
                        if out_dt == Dtype::BF16 {
                            for c_i in 0..cols {
                                let d = delta_row[c_i];
                                local_max = local_max.max(d.abs());
                                let b0 = bf16::from_le_bytes([
                                    src_row_bytes[2 * c_i],
                                    src_row_bytes[2 * c_i + 1],
                                ])
                                .to_f32();
                                let next = (b0 as f64 + d) as f32;
                                if !next.is_finite() {
                                    bail!(
                                        "{src_key} produced non-finite merged expert weight at e={} row={disk_row} col={c_i}",
                                        e_start + local_e
                                    );
                                }
                                let bits = bf16::from_f32(next).to_bits().to_le_bytes();
                                dst_row_bytes[2 * c_i] = bits[0];
                                dst_row_bytes[2 * c_i + 1] = bits[1];
                            }
                        } else {
                            for c_i in 0..cols {
                                let d = delta_row[c_i];
                                local_max = local_max.max(d.abs());
                                let b0 = f32::from_le_bytes([
                                    src_row_bytes[4 * c_i],
                                    src_row_bytes[4 * c_i + 1],
                                    src_row_bytes[4 * c_i + 2],
                                    src_row_bytes[4 * c_i + 3],
                                ]);
                                let next = (b0 as f64 + d) as f32;
                                if !next.is_finite() {
                                    bail!(
                                        "{src_key} produced non-finite merged expert weight at e={} row={disk_row} col={c_i}",
                                        e_start + local_e
                                    );
                                }
                                let bytes = next.to_le_bytes();
                                dst_row_bytes[4 * c_i..4 * c_i + 4].copy_from_slice(&bytes);
                            }
                        }
                    }
                }
                Ok(local_max)
            }));
        }
        handles
            .into_iter()
            .map(|h| h.join().map_err(|_| anyhow!("{src_key}: worker thread panicked"))?)
            .collect()
    });
    for r in worker_results {
        max_delta_abs = max_delta_abs.max(r?);
    }
    Ok((out_dt, out_bytes, max_delta_abs))
}

/// Merge `heal_adapter.safetensors` (healed `d_router`, `router_bias`, `{q,k,v,o}` LoRA,
/// native `LoopCtrlDeltas`, and grouped `ExpertLora`) cleanly into an adapted Inkling-2
/// checkpoint directory `out_dir`, borrowing all untouched tensors zero-copy from mmap'd shards.
pub fn merge_heal_into_checkpoint(
    src_dir: &Path,
    adapter_path: &Path,
    out_dir: &Path,
    attn_dtype: AttnMergeDtype,
) -> Result<MergeHealReport> {
    let t0 = Instant::now();
    let proof = open_inkling_dir_proof(src_dir)?;
    fs::create_dir_all(out_dir).with_context(|| format!("mkdir {}", out_dir.display()))?;
    let canon_out = out_dir
        .canonicalize()
        .with_context(|| format!("canonicalize {}", out_dir.display()))?;
    if canon_out == proof.dir {
        bail!(
            "refusing to merge healed checkpoint into source directory {} (would corrupt mmapped source shards)",
            proof.dir.display()
        );
    }

    let cfg_file = proof
        .file("config.json")
        .ok_or_else(|| anyhow!("missing config.json in {}", src_dir.display()))?;
    let cfg_text = std::str::from_utf8(&cfg_file.map).context("config.json utf-8")?;
    let src_cfg = InklingConfig::from_json(cfg_text).map_err(|e| anyhow!("{e}"))?;

    let adapter_bytes =
        fs::read(adapter_path).with_context(|| format!("read {}", adapter_path.display()))?;
    let (_, meta_header) = SafeTensors::read_metadata(&adapter_bytes)
        .with_context(|| format!("read metadata {}", adapter_path.display()))?;
    let meta = meta_header
        .metadata()
        .as_ref()
        .ok_or_else(|| anyhow!("{} missing safetensors metadata", adapter_path.display()))?;
    let fmt = meta.get("format").map(String::as_str).unwrap_or("");
    if fmt != "inkling-stage1-heal-v1" {
        bail!("unsupported heal adapter format {fmt:?}; expected \"inkling-stage1-heal-v1\"");
    }
    let meta_usize = |key: &str| -> Result<usize> {
        meta.get(key)
            .ok_or_else(|| anyhow!("heal adapter missing metadata.{key}"))?
            .parse::<usize>()
            .with_context(|| format!("parse metadata.{key}"))
    };
    let ad_layers = meta_usize("n_layers")?;
    let ad_experts = meta_usize("n_experts")?;
    let ad_hidden = meta_usize("hidden_size")?;
    if ad_layers != src_cfg.num_hidden_layers
        || ad_experts != src_cfg.n_routed_experts
        || ad_hidden != src_cfg.hidden_size
    {
        bail!(
            "heal adapter metadata mismatch: adapter=(L={ad_layers}, E={ad_experts}, H={ad_hidden}) != checkpoint=(L={}, E={}, H={})",
            src_cfg.num_hidden_layers,
            src_cfg.n_routed_experts,
            src_cfg.hidden_size,
        );
    }
    let rank = meta_usize("rank")?;
    let alpha: f64 = meta
        .get("alpha")
        .ok_or_else(|| anyhow!("heal adapter missing metadata.alpha"))?
        .parse()
        .context("parse metadata.alpha")?;
    if rank > 0 && (!alpha.is_finite() || alpha <= 0.0) {
        bail!("heal adapter rank={rank} requires finite alpha > 0, got {alpha}");
    }
    let scale = if rank > 0 { alpha / (rank as f64) } else { 0.0 };
    if !scale.is_finite() {
        bail!("heal adapter non-finite LoRA scale ({alpha}/{rank})");
    }
    let expert_rank: usize = match meta.get("expert_rank") {
        Some(v) => v.parse::<usize>().context("parse metadata.expert_rank")?,
        None => 0,
    };
    let expert_alpha: f64 = match meta.get("expert_alpha") {
        Some(v) => v.parse::<f64>().context("parse metadata.expert_alpha")?,
        None => 0.0,
    };
    if expert_rank > 0 && (!expert_alpha.is_finite() || expert_alpha <= 0.0) {
        bail!(
            "heal adapter expert_rank={expert_rank} requires finite expert_alpha > 0, got {expert_alpha}"
        );
    }
    let expert_scale = if expert_rank > 0 {
        expert_alpha / (expert_rank as f64)
    } else {
        0.0
    };
    if !expert_scale.is_finite() {
        bail!("heal adapter non-finite expert LoRA scale ({expert_alpha}/{expert_rank})");
    }

    let st_ad = SafeTensors::deserialize(&adapter_bytes)
        .with_context(|| format!("parse {}", adapter_path.display()))?;
    let mut consumed_adapter_keys: HashSet<String> = HashSet::new();

    // Deserialize all source shards zero-copy from mmap
    let mut parsed_shards = Vec::new();
    for f in &proof.files {
        if f.name.ends_with(".safetensors") {
            let st = SafeTensors::deserialize(&f.map)
                .map_err(|e| anyhow!("deserialize {}: {e}", f.name))?;
            parsed_shards.push(st);
        }
    }
    let mut src_views: BTreeMap<String, TensorView<'_>> = BTreeMap::new();
    for st in &parsed_shards {
        for (name, view) in st.tensors() {
            src_views.insert(name, view);
        }
    }

    let mut merged_owned: Vec<(String, Dtype, Vec<usize>, Vec<u8>)> = Vec::new();
    let mut replaced_keys: HashMap<String, usize> = HashMap::new();
    let mut router_layers_merged = 0usize;
    let mut router_bias_layers_merged = 0usize;
    let mut attn_lora_sites_merged = 0usize;
    let mut loop_ctrl_tensors_merged = 0usize;
    let mut expert_lora_sites_merged = 0usize;
    let mut max_router_delta_abs = 0.0f64;
    let mut max_attn_delta_abs = 0.0f64;
    let mut max_loop_delta_abs = 0.0f64;
    let mut max_expert_delta_abs = 0.0f64;

    let n_layers = src_cfg.num_hidden_layers;
    let h = src_cfg.hidden_size;
    let ne = src_cfg.n_routed_experts;
    let inter = src_cfg.moe_intermediate_size;
    let loop_start = src_cfg.loop_layer_index_start;
    let loop_end = src_cfg.loop_layer_index_end;
    let loop_len = src_cfg.num_loop_layers();
    let gate_rank = src_cfg.loop_gate_rank;

    // Shared cross-pass message query tensors (loaded lazily if any layer carries `loop_msg_query.weight.delta`)
    let mut merged_msg_queries: Option<Vec<f32>> = None;
    let mut merged_msg_kv_queries: Option<Vec<f32>> = None;

    for il in 0..n_layers {
        // 1. Router weight delta -> `model.llm.layers.{il}.mlp.gate.weight` (F32, kept F32 by f32_map)
        let dr_name = format!("blk.{il}.router.delta");
        if let Ok(dr_view) = st_ad.tensor(&dr_name) {
            consumed_adapter_keys.insert(dr_name.clone());
            if dr_view.shape() != [ne, h] {
                bail!("{dr_name} shape {:?} != [{ne}, {h}]", dr_view.shape());
            }
            let dr = view_to_f32(&dr_view, &dr_name)?;
            let src_key = format!("model.llm.layers.{il}.mlp.gate.weight");
            let base_view = src_views
                .get(&src_key)
                .ok_or_else(|| anyhow!("missing source router tensor {src_key}"))?;
            if base_view.shape() != [ne, h] {
                bail!("{src_key} shape {:?} != [{ne}, {h}]", base_view.shape());
            }
            let mut merged = view_to_f32(base_view, &src_key)?;
            for (dst, &d) in merged.iter_mut().zip(dr.iter()) {
                max_router_delta_abs = max_router_delta_abs.max((d as f64).abs());
                *dst += d;
                if !dst.is_finite() {
                    bail!("{src_key} produced non-finite merged router weight");
                }
            }
            replaced_keys.insert(src_key.clone(), merged_owned.len());
            merged_owned.push((src_key, Dtype::F32, vec![ne, h], f32_to_le_bytes(&merged)));
            router_layers_merged += 1;
        }

        // 2. Calibrated router bias -> `model.llm.layers.{il}.mlp.gate.bias` (F32)
        let rb_name = format!("blk.{il}.router.bias");
        if let Ok(rb_view) = st_ad.tensor(&rb_name) {
            consumed_adapter_keys.insert(rb_name.clone());
            if rb_view.shape() != [ne] {
                bail!("{rb_name} shape {:?} != [{ne}]", rb_view.shape());
            }
            let rb = view_to_f32(&rb_view, &rb_name)?;
            let src_key = format!("model.llm.layers.{il}.mlp.gate.bias");
            replaced_keys.insert(src_key.clone(), merged_owned.len());
            merged_owned.push((src_key, Dtype::F32, vec![ne], f32_to_le_bytes(&rb)));
            router_bias_layers_merged += 1;
        }

        // 3. Attention LoRA `{q,k,v,o}` -> `W_new = W_base + (alpha / r) * B @ A`
        for proj in [LoraProj::Q, LoraProj::K, LoraProj::V, LoraProj::O] {
            let a_name = format!("blk.{il}.{}.lora_a", proj.stem());
            let b_name = format!("blk.{il}.{}.lora_b", proj.stem());
            let has_a = st_ad.tensor(&a_name).is_ok();
            let has_b = st_ad.tensor(&b_name).is_ok();
            if has_a != has_b {
                bail!("incomplete LoRA pair for layer {il} {:?}", proj);
            }
            if !has_a {
                continue;
            }
            if rank == 0 {
                bail!("attention LoRA tensor {a_name} present while metadata.rank == 0");
            }
            consumed_adapter_keys.insert(a_name.clone());
            consumed_adapter_keys.insert(b_name.clone());
            let av_view = st_ad.tensor(&a_name).map_err(|e| anyhow!("{e}"))?;
            let bv_view = st_ad.tensor(&b_name).map_err(|e| anyhow!("{e}"))?;
            let a_sh = av_view.shape();
            let b_sh = bv_view.shape();
            if a_sh.len() != 2 || b_sh.len() != 2 || a_sh[0] != rank || b_sh[1] != rank {
                bail!(
                    "LoRA shape mismatch at layer {il} {:?}: A={a_sh:?}, B={b_sh:?}, rank={rank}",
                    proj
                );
            }
            let (out_d, in_d) = (b_sh[0], a_sh[1]);
            let a_vals = view_to_f32(&av_view, &a_name)?;
            let b_vals = view_to_f32(&bv_view, &b_name)?;

            let src_key = tml_attn_key_for_proj(il, proj);
            let base_view = src_views
                .get(&src_key)
                .ok_or_else(|| anyhow!("missing source attention tensor {src_key}"))?;
            if base_view.shape() != [out_d, in_d] {
                bail!("{src_key} shape {:?} != [{out_d}, {in_d}]", base_view.shape());
            }
            let mut merged = view_to_f32(base_view, &src_key)?;
            // Fold `scale * (B [out_d, r] @ A [r, in_d])` into `merged [out_d, in_d]` in f64
            for r_i in 0..out_d {
                let b_row = &b_vals[r_i * rank..(r_i + 1) * rank];
                let dst_row = &mut merged[r_i * in_d..(r_i + 1) * in_d];
                for c_i in 0..in_d {
                    let mut dot = 0.0f64;
                    for k_i in 0..rank {
                        dot += (b_row[k_i] as f64) * (a_vals[k_i * in_d + c_i] as f64);
                    }
                    let delta = scale * dot;
                    max_attn_delta_abs = max_attn_delta_abs.max(delta.abs());
                    let next = (dst_row[c_i] as f64 + delta) as f32;
                    if !next.is_finite() {
                        bail!("{src_key} produced non-finite merged attention weight");
                    }
                    dst_row[c_i] = next;
                }
            }
            let (out_dt, out_bytes) = match attn_dtype {
                AttnMergeDtype::F32 => (Dtype::F32, f32_to_le_bytes(&merged)),
                AttnMergeDtype::Bf16 => (Dtype::BF16, f32_to_bf16_le_bytes(&merged)),
            };
            replaced_keys.insert(src_key.clone(), merged_owned.len());
            merged_owned.push((src_key, out_dt, vec![out_d, in_d], out_bytes));
            attn_lora_sites_merged += 1;
        }

        // 4. Native loop-controller deltas (F32, kept F32 by `f32_map`: `message_input`, `forget_gate_proj`, `message_gate_proj`)
        let mq_name = format!("blk.{il}.loop_msg_query.weight.delta");
        if let Ok(mq_view) = st_ad.tensor(&mq_name) {
            if src_cfg.loop_num_passes <= 1 || !src_cfg.is_looped(il) {
                bail!(
                    "{mq_name} targets layer {il}, outside checkpoint loop range {}..{} (passes={})",
                    loop_start,
                    loop_end,
                    src_cfg.loop_num_passes
                );
            }
            consumed_adapter_keys.insert(mq_name.clone());
            if mq_view.shape() != [4, h] {
                bail!("{mq_name} shape {:?} != [4, {h}]", mq_view.shape());
            }
            let dmq = view_to_f32(&mq_view, &mq_name)?;
            if merged_msg_queries.is_none() {
                let q_key = "model.llm.middle_cycle_cross_pass_queries";
                let kv_key = "model.llm.middle_cycle_cross_pass_kv_queries";
                let q_v = src_views
                    .get(q_key)
                    .ok_or_else(|| anyhow!("missing source tensor {q_key}"))?;
                let kv_v = src_views
                    .get(kv_key)
                    .ok_or_else(|| anyhow!("missing source tensor {kv_key}"))?;
                if q_v.shape() != [2 * loop_len, h] || kv_v.shape() != [2 * loop_len, h] {
                    bail!(
                        "middle_cycle_cross_pass query shapes {:?} / {:?} != [{}, {h}]",
                        q_v.shape(),
                        kv_v.shape(),
                        2 * loop_len
                    );
                }
                merged_msg_queries = Some(view_to_f32(q_v, q_key)?);
                merged_msg_kv_queries = Some(view_to_f32(kv_v, kv_key)?);
            }
            let li = il - loop_start;
            let q_buf = merged_msg_queries.as_mut().unwrap();
            let kv_buf = merged_msg_kv_queries.as_mut().unwrap();
            // Load order in `inkling2/load.rs`: [q -> queries[2*li], k -> kv[2*li], v -> kv[2*li+1], ffn -> queries[2*li+1]]
            let targets_map = [
                (0usize, true, 2 * li),
                (1usize, false, 2 * li),
                (2usize, false, 2 * li + 1),
                (3usize, true, 2 * li + 1),
            ];
            for (src_row, is_q, dst_row) in targets_map {
                let src = &dmq[src_row * h..(src_row + 1) * h];
                let dst = if is_q {
                    &mut q_buf[dst_row * h..(dst_row + 1) * h]
                } else {
                    &mut kv_buf[dst_row * h..(dst_row + 1) * h]
                };
                for (y, &d) in dst.iter_mut().zip(src.iter()) {
                    max_loop_delta_abs = max_loop_delta_abs.max((d as f64).abs());
                    *y += d;
                    if !y.is_finite() {
                        bail!("middle_cycle_cross_pass queries produced non-finite value at layer {il}");
                    }
                }
            }
            loop_ctrl_tensors_merged += 1;
        }

        for &site in &LOOP_CTRL_SITES {
            let who = tml_loop_ctrl_who(site)?;
            for kind in ["forget", "gain"] {
                let d_name = format!("blk.{il}.loop_{site}_ctrl_{kind}.weight.delta");
                if let Ok(d_view) = st_ad.tensor(&d_name) {
                    if src_cfg.loop_num_passes <= 1 || !src_cfg.is_looped(il) {
                        bail!(
                            "{d_name} targets layer {il}, outside checkpoint loop range {}..{}",
                            loop_start,
                            loop_end
                        );
                    }
                    consumed_adapter_keys.insert(d_name.clone());
                    if d_view.shape() != [h, gate_rank] {
                        bail!("{d_name} shape {:?} != [{h}, {gate_rank}]", d_view.shape());
                    }
                    let dv = view_to_f32(&d_view, &d_name)?;
                    let src_key = format!("model.llm.layers.{il}.controllers.{who}.{kind}_weight");
                    let base_view = src_views
                        .get(&src_key)
                        .ok_or_else(|| anyhow!("missing source loop controller tensor {src_key}"))?;
                    if base_view.shape() != [h, gate_rank] {
                        bail!("{src_key} shape {:?} != [{h}, {gate_rank}]", base_view.shape());
                    }
                    let mut merged = view_to_f32(base_view, &src_key)?;
                    for (dst, &d) in merged.iter_mut().zip(dv.iter()) {
                        max_loop_delta_abs = max_loop_delta_abs.max((d as f64).abs());
                        *dst += d;
                        if !dst.is_finite() {
                            bail!("{src_key} produced non-finite merged loop controller weight");
                        }
                    }
                    replaced_keys.insert(src_key.clone(), merged_owned.len());
                    merged_owned.push((src_key, Dtype::F32, vec![h, gate_rank], f32_to_le_bytes(&merged)));
                    loop_ctrl_tensors_merged += 1;
                }
            }
        }

        // 5. Grouped Expert FFN LoRA (`gate_up` -> interleaved `w13_weight`, `down` -> `w2_weight`)
        for (ad_stem, tml_base, rows, cols, interleave) in [
            ("expert_gate_up", "w13", 2 * inter, h, true),
            ("expert_down", "w2", h, inter, false),
        ] {
            let a_name = format!("blk.{il}.{ad_stem}.lora_a");
            let b_name = format!("blk.{il}.{ad_stem}.lora_b");
            let has_a = st_ad.tensor(&a_name).is_ok();
            let has_b = st_ad.tensor(&b_name).is_ok();
            if has_a != has_b {
                bail!("incomplete expert LoRA pair for layer {il} {ad_stem}");
            }
            if !has_a {
                continue;
            }
            if expert_rank == 0 {
                bail!("expert LoRA tensor {a_name} present while metadata.expert_rank == 0");
            }
            consumed_adapter_keys.insert(a_name.clone());
            consumed_adapter_keys.insert(b_name.clone());
            let av_view = st_ad.tensor(&a_name).map_err(|e| anyhow!("{e}"))?;
            let bv_view = st_ad.tensor(&b_name).map_err(|e| anyhow!("{e}"))?;
            if av_view.shape() != [ne, expert_rank, cols] {
                bail!(
                    "{a_name} shape {:?} != [{ne}, {expert_rank}, {cols}]",
                    av_view.shape()
                );
            }
            if bv_view.shape() != [ne, rows, expert_rank] {
                bail!(
                    "{b_name} shape {:?} != [{ne}, {rows}, {expert_rank}]",
                    bv_view.shape()
                );
            }
            // Fail closed if source experts carry NVFP4/MXFP8 quantization companions
            for comp in ["_weight_scale", "_weight_amax", "_weight_outer_scale_denominator"] {
                let comp_key = format!("model.llm.layers.{il}.mlp.experts.{tml_base}{comp}");
                if src_views.contains_key(&comp_key) {
                    bail!(
                        "cannot fold expert LoRA into quantized checkpoint carrying {comp_key}; unquantized BF16/F32 experts required"
                    );
                }
            }
            let src_key = format!("model.llm.layers.{il}.mlp.experts.{tml_base}_weight");
            let base_view = src_views
                .get(&src_key)
                .ok_or_else(|| anyhow!("missing source expert tensor {src_key}"))?;
            if base_view.shape() != [ne, rows, cols] {
                bail!("{src_key} shape {:?} != [{ne}, {rows}, {cols}]", base_view.shape());
            }
            let a_vals = view_to_f32(&av_view, &a_name)?;
            let b_vals = view_to_f32(&bv_view, &b_name)?;
            let (out_dt, out_bytes, site_max) = fold_grouped_lora_into_bytes(
                &src_key,
                base_view,
                &a_vals,
                &b_vals,
                ne,
                rows,
                cols,
                expert_rank,
                expert_scale,
                interleave,
            )?;
            max_expert_delta_abs = max_expert_delta_abs.max(site_max);
            replaced_keys.insert(src_key.clone(), merged_owned.len());
            merged_owned.push((src_key, out_dt, vec![ne, rows, cols], out_bytes));
            expert_lora_sites_merged += 1;
        }
    }

    if let (Some(q_buf), Some(kv_buf)) = (merged_msg_queries, merged_msg_kv_queries) {
        let q_key = "model.llm.middle_cycle_cross_pass_queries".to_string();
        let kv_key = "model.llm.middle_cycle_cross_pass_kv_queries".to_string();
        replaced_keys.insert(q_key.clone(), merged_owned.len());
        merged_owned.push((q_key, Dtype::F32, vec![2 * loop_len, h], f32_to_le_bytes(&q_buf)));
        replaced_keys.insert(kv_key.clone(), merged_owned.len());
        merged_owned.push((kv_key, Dtype::F32, vec![2 * loop_len, h], f32_to_le_bytes(&kv_buf)));
    }

    if router_layers_merged
        + router_bias_layers_merged
        + attn_lora_sites_merged
        + loop_ctrl_tensors_merged
        + expert_lora_sites_merged
        == 0
    {
        bail!(
            "heal adapter {} merged 0 router, attention, loop-controller, or expert sites (empty or incompatible adapter)",
            adapter_path.display()
        );
    }
    let mut unconsumed: Vec<String> = st_ad
        .names()
        .into_iter()
        .filter(|n| !consumed_adapter_keys.contains(*n))
        .map(str::to_string)
        .collect();
    if !unconsumed.is_empty() {
        unconsumed.sort();
        bail!(
            "heal adapter {} has {} unconsumed tensor(s), first={:?}",
            adapter_path.display(),
            unconsumed.len(),
            unconsumed[0]
        );
    }

    // Combine untouched borrowed views + merged views
    let mut all_views: BTreeMap<String, TensorView<'_>> = BTreeMap::new();
    for (name, view) in src_views {
        if replaced_keys.contains_key(&name) {
            continue;
        }
        all_views.insert(name, view);
    }
    for (name, dt, shape, bytes) in &merged_owned {
        let tv = TensorView::new(*dt, shape.clone(), bytes)
            .map_err(|e| anyhow!("TensorView {name}: {e}"))?;
        all_views.insert(name.clone(), tv);
    }

    let shard_name = "model-00001-of-00001.safetensors";
    let shard_path = canon_out.join(shard_name);
    let shard_tmp = atomic_tmp_path(&shard_path);
    if let Err(e) = safetensors::serialize_to_file(&all_views, None, &shard_tmp) {
        let _ = fs::remove_file(&shard_tmp);
        bail!("write {}: {e}", shard_tmp.display());
    }
    fs::rename(&shard_tmp, &shard_path).with_context(|| {
        let _ = fs::remove_file(&shard_tmp);
        format!("rename {} -> {}", shard_tmp.display(), shard_path.display())
    })?;

    // Write model.safetensors.index.json atomically
    let mut weight_map = serde_json::Map::new();
    let mut total_size: u64 = 0;
    for (name, view) in &all_views {
        weight_map.insert(name.clone(), Value::String(shard_name.to_string()));
        total_size += view.data().len() as u64;
    }
    let index_json = serde_json::json!({
        "metadata": { "total_size": total_size },
        "weight_map": weight_map,
    });
    write_atomic_bytes(
        &canon_out.join("model.safetensors.index.json"),
        (serde_json::to_string_pretty(&index_json)? + "\n").as_bytes(),
    )?;

    // Write config.json verbatim atomically (same architecture/dims as adapted 10B-B)
    write_atomic_bytes(&canon_out.join("config.json"), cfg_text.as_bytes())?;

    // Copy optional tokenizer & template assets cleanly (guarded against symlink escape!)
    for fname in [
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "chat_template.jinja",
        "generation_config.json",
        "processor_config.json",
    ] {
        let src = proof.dir.join(fname);
        if src.is_file() {
            let canon_asset = src
                .canonicalize()
                .with_context(|| format!("canonicalize asset {}", src.display()))?;
            if !canon_asset.starts_with(&proof.dir) {
                bail!("asset {fname} symlink escapes source model directory");
            }
            fs::copy(&canon_asset, canon_out.join(fname))
                .with_context(|| format!("copy {fname} to {}", canon_out.display()))?;
        }
    }

    // Streaming SHA256SUMS (zero `unsafe`!)
    let mut sums = String::new();
    for fname in ["config.json", "model.safetensors.index.json", shard_name] {
        let h_hex = sha256_file_streaming(&canon_out.join(fname))?;
        sums.push_str(&format!("{h_hex}  {fname}\n"));
    }
    write_atomic_bytes(&canon_out.join("SHA256SUMS"), sums.as_bytes())?;

    Ok(MergeHealReport {
        src_dir: proof.dir.display().to_string(),
        adapter_path: adapter_path.display().to_string(),
        out_dir: canon_out.display().to_string(),
        attn_dtype: match attn_dtype {
            AttnMergeDtype::F32 => "f32".into(),
            AttnMergeDtype::Bf16 => "bf16".into(),
        },
        router_layers_merged,
        router_bias_layers_merged,
        attn_lora_sites_merged,
        loop_ctrl_tensors_merged,
        expert_lora_sites_merged,
        max_attn_delta_abs,
        max_router_delta_abs,
        max_loop_delta_abs,
        max_expert_delta_abs,
        elapsed_s: t0.elapsed().as_secs_f64(),
    })
}

// ---------------------------------------------------------------------------
// 4. CLI Entrypoints (`small-inkling-teacher-cache`, `small-inkling-heal-sit`, `small-inkling-merge-heal`)
// ---------------------------------------------------------------------------

fn open_optional_tokenizer(model_dir: &Path) -> Result<Option<Tokenizer>> {
    let p = model_dir.join("tokenizer.json");
    if p.is_file() {
        Ok(Some(
            Tokenizer::from_file(&p).map_err(|e| anyhow!("load {}: {e}", p.display()))?,
        ))
    } else {
        Ok(None)
    }
}

#[allow(clippy::too_many_arguments)]
pub fn run_small_inkling_teacher_cache_cli(
    teacher_dir: &Path,
    corpus_path: &Path,
    out_path: &Path,
    effort: &str,
    max_seq: usize,
    top_k: usize,
    experts_mxfp4: bool,
    device: &str,
    persist_gib: u64,
    step_gib: u64,
) -> Result<TeacherCacheSummary> {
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
    let pre_cfg = read_config_json(teacher_dir)?;
    let cpu_est = estimate_inkling_heal_cpu_gib(&pre_cfg, experts_mxfp4, 0, 0, false);
    preflight_memory_guard("small-inkling-teacher-cache", persist_gib, step_gib, is_vk, cpu_est)?;

    let rows = load_rung0_rows(corpus_path)?;
    let tok = open_optional_tokenizer(teacher_dir)?;

    macro_rules! go {
        ($tape:expr) => {{
            let teacher = load_inkling_for_recut(teacher_dir, experts_mxfp4, &mut $tape)?;
            let (_, summary) = cache_teacher_logprobs(
                teacher_dir,
                corpus_path,
                &teacher,
                &rows,
                tok.as_ref(),
                effort,
                max_seq,
                top_k,
                Some(out_path),
                &mut $tape,
            )?;
            Ok(summary)
        }};
    }

    if is_vk {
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
        .map_err(|e| anyhow!("vk: {e}"))?;
        dev.record = true;
        let mut tape = Tape::new(dev);
        go!(tape)
    } else {
        let mut tape = Tape::new(CpuDevice::<f32>::new());
        go!(tape)
    }
}

#[allow(clippy::too_many_arguments)]
pub fn run_small_inkling_heal_sit_cli(
    model_dir: &Path,
    teacher_cache_path: &Path,
    eval_board_path: Option<&Path>,
    out_dir: &Path,
    effort: &str,
    experts_mxfp4: bool,
    cfg: &InklingHealConfig,
    device: &str,
    persist_gib: u64,
    step_gib: u64,
) -> Result<InklingHealSummary> {
    cfg.validate()?;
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
    let pre_cfg = read_config_json(model_dir)?;
    let n_projs = cfg.parsed_projs()?.len();
    let cpu_est = estimate_inkling_heal_cpu_gib_full(
        &pre_cfg,
        experts_mxfp4,
        cfg.rank,
        n_projs,
        cfg.train_loop_ctrl,
        cfg.expert_rank,
        true,
    );
    preflight_memory_guard("small-inkling-heal-sit", persist_gib, step_gib, is_vk, cpu_est)?;

    let train_rows = load_teacher_cache(teacher_cache_path)?;
    let eval_rows = match eval_board_path {
        Some(p) => Some(load_rung0_rows(p)?),
        None => None,
    };
    let tok = open_optional_tokenizer(model_dir)?;

    macro_rules! go {
        ($tape:expr) => {{
            let model = load_inkling_for_recut(model_dir, experts_mxfp4, &mut $tape)?;
            let (_, summary) = run_inkling_stage1_heal(
                &mut $tape,
                model_dir,
                &model,
                &train_rows,
                eval_rows.as_deref(),
                tok.as_ref(),
                effort,
                cfg,
                Some(out_dir),
            )?;
            Ok(summary)
        }};
    }

    if is_vk {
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
        .map_err(|e| anyhow!("vk: {e}"))?;
        dev.record = true;
        let mut tape = Tape::new(dev);
        go!(tape)
    } else {
        let mut tape = Tape::new(CpuDevice::<f32>::new());
        go!(tape)
    }
}

pub fn run_small_inkling_merge_heal_cli(
    src_dir: &Path,
    adapter_path: &Path,
    out_dir: &Path,
    attn_dtype: &str,
) -> Result<MergeHealReport> {
    let dt = match attn_dtype.trim().to_ascii_lowercase().as_str() {
        "f32" | "fp32" => AttnMergeDtype::F32,
        "bf16" => AttnMergeDtype::Bf16,
        other => bail!("--attn-dtype must be f32 or bf16, got {other:?}"),
    };
    // Preflight host RAM for merged buffers (include BF16 expert buffers when adapter carries expert LoRA!)
    let pre_cfg = read_config_json(src_dir)?;
    let h = pre_cfg.hidden_size as f64;
    let l = pre_cfg.num_hidden_layers as f64;
    let ne = pre_cfg.n_routed_experts as f64;
    let inter = pre_cfg.moe_intermediate_size as f64;
    let nh = pre_cfg.num_attention_heads as f64;
    let nkv = pre_cfg.num_key_value_heads as f64;
    let hd = pre_cfg.head_dim as f64;
    let bytes_per_attn = if dt == AttnMergeDtype::F32 { 4.0 } else { 2.0 };
    let mut merge_bytes = l * (((nh + 2.0 * nkv + nh) * hd) * h * bytes_per_attn + ne * h * 4.0);
    if let Ok(ad_file) = File::open(adapter_path) {
        let mut hdr = vec![0u8; 8];
        if (&ad_file).read_exact(&mut hdr).is_ok() {
            let hdr_len = u64::from_le_bytes(hdr.try_into().unwrap()) as usize;
            if hdr_len <= 64 * 1024 * 1024 {
                let mut raw = vec![0u8; 8 + hdr_len];
                raw[..8].copy_from_slice(&(hdr_len as u64).to_le_bytes());
                if (&ad_file).read_exact(&mut raw[8..]).is_ok() {
                    if let Ok((_, mh)) = SafeTensors::read_metadata(&raw) {
                        let has_exp = mh
                            .metadata()
                            .as_ref()
                            .and_then(|m| m.get("expert_rank"))
                            .and_then(|v| v.parse::<usize>().ok())
                            .is_some_and(|r| r > 0)
                            || mh.tensors().keys().any(|k| k.contains(".expert_"));
                        if has_exp {
                            merge_bytes += l * ne * (3.0 * inter * h) * 2.0;
                        }
                    }
                }
            }
        }
    }
    let est_gib = merge_bytes / ((1u64 << 30) as f64) + 1.0;
    preflight_memory_guard("small-inkling-merge-heal", 0, 0, false, est_gib)?;
    merge_heal_into_checkpoint(src_dir, adapter_path, out_dir, dt)
}

// ---------------------------------------------------------------------------
// Unit Tests (Tiny Synthetic Looped E=8, I=32 Inkling-2 Checkpoint)
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::small::inkling_adapt::tests::build_synthetic_inkling_dir;

    fn sample_rows() -> Vec<Rung0Row> {
        vec![
            Rung0Row {
                id: "r0".into(),
                category: "code".into(),
                prompt: String::new(),
                reasoning: None,
                reference_solution: None,
                prompt_ids: vec![],
                turn_ids: vec![],
                ids: vec![1, 5, 9, 13, 17, 21, 25, 29],
                lo: 3,
                weight: 1.0,
                teacher_lp: None,
            },
            Rung0Row {
                id: "r1".into(),
                category: "plan".into(),
                prompt: String::new(),
                reasoning: None,
                reference_solution: None,
                prompt_ids: vec![],
                turn_ids: vec![],
                ids: vec![2, 6, 10, 14, 18, 22, 26, 30],
                lo: 3,
                weight: 1.0,
                teacher_lp: None,
            },
        ]
    }

    #[test]
    fn inkling_heal_step0_lora_and_router_bit_identical_and_grads_finite() {
        let td = tempfile::tempdir().unwrap();
        let src_dir = td.path().join("src");
        build_synthetic_inkling_dir(&src_dir).unwrap();

        let mut tape = Tape::new(CpuDevice::<f32>::new());
        let model = load_inkling_for_recut(&src_dir, true, &mut tape).unwrap();
        let n_layers = model.src_cfg.num_hidden_layers;
        let ids: Vec<u32> = vec![1, 5, 9, 13, 17, 21];
        let targets: Vec<u32> = ids[2..].to_vec();

        // 1. Base logprobs (no adapter)
        let h0_base = forward_embed(&model, &ids, &mut tape).unwrap();
        let hn_base = model
            .tail
            .forward_from_boundary_with_all(&mut tape, &h0_base, &[], None, None, None, None, None, false)
            .unwrap();
        let lp_base_t = model.tail.turn_logprobs(&mut tape, &hn_base, 2, &targets, 8).unwrap();
        let lp_base = tape.read(&lp_base_t).unwrap();
        tape.end_step().unwrap();

        // 2. Step-0 B=0 LoRA + d_router=0 RouterCalib -> BIT-IDENTICAL logprobs!
        let projs = vec![LoraProj::Q, LoraProj::K, LoraProj::V, LoraProj::O];
        let lora = RecutLora::init_zero(&mut tape, &model.tail.cfg, 0, n_layers, &projs, 4, 8.0, 42).unwrap();
        let rc = RouterCalib::init_zero(&mut tape, &model.tail, 0, n_layers, true).unwrap();

        let h0_s0 = forward_embed(&model, &ids, &mut tape).unwrap();
        let hn_s0 = model
            .tail
            .forward_from_boundary_with_all(&mut tape, &h0_s0, &[], Some(&lora), None, Some(&rc), None, None, true)
            .unwrap();
        let lp_s0_t = model.tail.turn_logprobs(&mut tape, &hn_s0, 2, &targets, 8).unwrap();
        let lp_s0 = tape.read(&lp_s0_t).unwrap();
        for (i, (a, b)) in lp_base.iter().zip(&lp_s0).enumerate() {
            assert_eq!(a.to_bits(), b.to_bits(), "step-0 mismatch at pos {i}: {a} vs {b}");
        }

        // 3. Single checkpointed backward pass yields finite non-zero gradients on BOTH d_router AND LoRA B!
        let seed = vec![-1.0 / (targets.len() as f64); targets.len()];
        tape.backward(&lp_s0_t, Some(&seed)).unwrap();

        let mut router_grad_l1 = 0.0f64;
        for t in rc.param_tensors() {
            let g = tape.grad(&t).expect("d_router must receive gradient");
            let gv = tape.read(&g).unwrap();
            assert!(gv.iter().all(|v| v.is_finite()), "non-finite router grad");
            router_grad_l1 += gv.iter().map(|v| v.abs()).sum::<f64>();
        }
        assert!(router_grad_l1 > 1e-6, "expected non-zero router grad, got {router_grad_l1}");

        let mut lora_b_grad_l1 = 0.0f64;
        for s in &lora.sites {
            let gb = tape.grad(&s.b).expect("LoRA B must receive gradient");
            let gbv = tape.read(&gb).unwrap();
            assert!(gbv.iter().all(|v| v.is_finite()), "non-finite LoRA B grad");
            lora_b_grad_l1 += gbv.iter().map(|v| v.abs()).sum::<f64>();
        }
        assert!(lora_b_grad_l1 > 1e-6, "expected non-zero LoRA B grad, got {lora_b_grad_l1}");
        tape.end_step().unwrap();
    }

    #[test]
    fn inkling_heal_teacher_cache_stage1_opd_sit_and_merge_parity() {
        let td = tempfile::tempdir().unwrap();
        let src_dir = td.path().join("src_10b_b");
        let cache_path = td.path().join("teacher_cache.jsonl");
        let heal_dir = td.path().join("heal_out");
        let merged_dir = td.path().join("merged_healed");
        build_synthetic_inkling_dir(&src_dir).unwrap();

        let rows = sample_rows();

        // 1. Build real teacher cache with sparse top-K=4 log-probs (tests both exact LP & top-K KL!)
        let mut tape_t = Tape::new(CpuDevice::<f32>::new());
        let teacher = load_inkling_for_recut(&src_dir, true, &mut tape_t).unwrap();
        let (cached_rows, cache_sum) = cache_teacher_logprobs(
            &src_dir,
            Path::new("corpus.jsonl"),
            &teacher,
            &rows,
            None,
            "medium",
            64,
            4,
            Some(&cache_path),
            &mut tape_t,
        )
        .unwrap();
        assert_eq!(cache_sum.rows_cached, 2);
        assert_eq!(cache_sum.total_target_tokens, 10);
        assert!(cache_path.is_file());
        let reloaded_cache = load_teacher_cache(&cache_path).unwrap();
        assert_eq!(reloaded_cache.len(), cached_rows.len());
        assert_eq!(reloaded_cache[0].topk_ids[0].len(), 4);

        // 2. Run 6-step Stage-1 OPD + CE + sparse top-K KL + Router + Attn LoRA sit
        let mut tape_s = Tape::new(CpuDevice::<f32>::new());
        let student = load_inkling_for_recut(&src_dir, true, &mut tape_s).unwrap();
        let cfg = InklingHealConfig {
            rank: 4,
            alpha: 8.0,
            projs: vec!["q".into(), "k".into(), "v".into(), "o".into()],
            train_router: true,
            train_router_bias: true,
            lr_lora: 0.02,
            lr_router: 0.02,
            bias_lr: 0.05,
            wd: 0.0,
            ce_weight: 0.6,
            opd_weight: 0.4,
            kl_weight: 0.2,
            opd_adv_clip: 4.0,
            grad_accum: 2,
            max_grad_norm: 2.0,
            warmup_steps: 1,
            total_steps: 6,
            max_seq: 64,
            checkpoint: true,
            eval_every: 3,
            seed: 7,
            ..InklingHealConfig::default()
        };
        let (adapters, summary) = run_inkling_stage1_heal(
            &mut tape_s,
            &src_dir,
            &student,
            &reloaded_cache,
            Some(&rows),
            None,
            "medium",
            &cfg,
            Some(&heal_dir),
        )
        .unwrap();
        assert_eq!(summary.steps_done, 6);
        assert_eq!(summary.skipped_non_finite, 0);
        assert!(
            summary.last_step_ce < summary.first_step_ce,
            "expected CE drop: first={:.4} last={:.4}",
            summary.first_step_ce,
            summary.last_step_ce
        );
        assert!(summary.max_router_delta_abs > 1e-4, "router weights did not move");
        assert!(summary.max_router_bias_shift > 1e-4, "router bias did not calibrate");
        assert_eq!(summary.eval_history.len(), 3, "expected eval at steps 0, 3, 6");
        assert!(
            summary.eval_history.last().unwrap().mean_nll < summary.eval_history[0].mean_nll,
            "held-out eval NLL did not improve: {:?}",
            summary.eval_history
        );

        // Record live healed logprobs before merging
        let test_ids = &rows[0].ids;
        let test_lo = rows[0].lo;
        let test_tgts = &test_ids[test_lo..];
        let h0_live = forward_embed(&student, test_ids, &mut tape_s).unwrap();
        let hn_live = student
            .tail
            .forward_from_boundary_eval_o1(
                &mut tape_s,
                &h0_live,
                &[],
                adapters.lora.as_ref(),
                adapters.loop_deltas.as_ref(),
                adapters.router_calib.as_ref(),
                adapters.expert_lora.as_ref(),
                None,
            )
            .unwrap();
        let lp_live_t = student
            .tail
            .turn_logprobs(&mut tape_s, &hn_live, test_lo, test_tgts, 8)
            .unwrap();
        let lp_live = tape_s.read(&lp_live_t).unwrap();
        tape_s.end_step().unwrap();

        // 3. Refuse merging into source dir (prevents mmapped shard corruption!)
        let adapter_path = heal_dir.join("heal_adapter.safetensors");
        assert!(adapter_path.is_file());
        assert!(heal_dir.join("heal-summary.json").is_file());
        assert!(merge_heal_into_checkpoint(&src_dir, &adapter_path, &src_dir, AttnMergeDtype::F32).is_err());

        // 4. Merge into fresh output dir and prove bit-tight parity (< 1e-4) on fresh reload!
        let mrep = merge_heal_into_checkpoint(&src_dir, &adapter_path, &merged_dir, AttnMergeDtype::F32).unwrap();
        assert_eq!(mrep.router_layers_merged, 3);
        assert_eq!(mrep.router_bias_layers_merged, 3);
        assert_eq!(mrep.attn_lora_sites_merged, 12);
        assert_eq!(mrep.loop_ctrl_tensors_merged, 0);
        assert_eq!(mrep.expert_lora_sites_merged, 0);
        assert!(merged_dir.join("SHA256SUMS").is_file());

        let mut tape_m = Tape::new(CpuDevice::<f32>::new());
        let merged_model = load_inkling_for_recut(&merged_dir, true, &mut tape_m).unwrap();
        let h0_m = forward_embed(&merged_model, test_ids, &mut tape_m).unwrap();
        let hn_m = merged_model
            .tail
            .forward_from_boundary_eval_o1(&mut tape_m, &h0_m, &[], None, None, None, None, None)
            .unwrap();
        let lp_m_t = merged_model
            .tail
            .turn_logprobs(&mut tape_m, &hn_m, test_lo, test_tgts, 8)
            .unwrap();
        let lp_merged = tape_m.read(&lp_m_t).unwrap();
        tape_m.end_step().unwrap();

        let max_diff = lp_live
            .iter()
            .zip(&lp_merged)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f64, f64::max);
        assert!(
            max_diff < 1e-4,
            "merged checkpoint logprobs diverged from live healed adapter: max_diff={max_diff:.6e}"
        );
    }

    #[test]
    fn inkling_heal_skips_overlong_rows_and_validates_config_fail_closed() {
        let mut bad = InklingHealConfig::default();
        bad.ce_weight = 0.0;
        bad.opd_weight = 0.0;
        bad.kl_weight = 0.0;
        assert!(bad.validate().is_err());

        let mut bad2 = InklingHealConfig::default();
        bad2.projs.clear();
        bad2.train_router = false;
        bad2.train_router_bias = false;
        assert!(bad2.validate().is_err());

        let td = tempfile::tempdir().unwrap();
        let src_dir = td.path().join("src");
        build_synthetic_inkling_dir(&src_dir).unwrap();

        let mut rows = sample_rows();
        // Add an overlong row with lo=10 when max_seq=6 -> skipped cleanly!
        rows.push(Rung0Row {
            id: "too_long".into(),
            category: "code".into(),
            prompt: String::new(),
            reasoning: None,
            reference_solution: None,
            prompt_ids: vec![],
            turn_ids: vec![],
            ids: vec![1; 14],
            lo: 10,
            weight: 1.0,
            teacher_lp: None,
        });

        let mut tape = Tape::new(CpuDevice::<f32>::new());
        let teacher = load_inkling_for_recut(&src_dir, true, &mut tape).unwrap();
        let (cached, sum) = cache_teacher_logprobs(
            &src_dir,
            Path::new("corpus.jsonl"),
            &teacher,
            &rows,
            None,
            "medium",
            6,
            0,
            None,
            &mut tape,
        )
        .unwrap();
        assert_eq!(sum.rows_cached, 2);
        assert_eq!(sum.rows_skipped_max_seq, 1);
        assert_eq!(cached.len(), 2);

        // If ALL rows exceed max_seq -> fails closed cleanly!
        let only_long = vec![rows.pop().unwrap()];
        assert!(cache_teacher_logprobs(
            &src_dir,
            Path::new("corpus.jsonl"),
            &teacher,
            &only_long,
            None,
            "medium",
            6,
            0,
            None,
            &mut tape,
        )
        .is_err());
    }

    #[test]
    fn inkling_heal_red_review_guards_step1_lr_kl_gibbs_merge_meta_and_bias_only() {
        let td = tempfile::tempdir().unwrap();
        let src_dir = td.path().join("src");
        build_synthetic_inkling_dir(&src_dir).unwrap();
        let rows = sample_rows();

        // 1. LOW-1: turn_topk_logprobs fails closed on lo==0, empty targets, OOB slice, and OOB target id
        let mut tape = Tape::new(CpuDevice::<f32>::new());
        let model = load_inkling_for_recut(&src_dir, true, &mut tape).unwrap();
        let h0 = forward_embed(&model, &rows[0].ids, &mut tape).unwrap();
        let hn = model
            .tail
            .forward_from_boundary_eval_o1(&mut tape, &h0, &[], None, None, None, None, None)
            .unwrap();
        assert!(model.tail.turn_topk_logprobs(&mut tape, &hn, 0, &[1], 2, 4).is_err());
        assert!(model.tail.turn_topk_logprobs(&mut tape, &hn, 2, &[], 2, 4).is_err());
        assert!(model.tail.turn_topk_logprobs(&mut tape, &hn, 6, &[1, 2, 3, 4], 2, 4).is_err());
        assert!(model.tail.turn_topk_logprobs(&mut tape, &hn, 2, &[999], 2, 4).is_err());
        tape.end_step().unwrap();

        // Cache with top_k=4
        let (cached, _) = cache_teacher_logprobs(
            &src_dir,
            Path::new("corpus.jsonl"),
            &model,
            &rows,
            None,
            "medium",
            64,
            4,
            None,
            &mut tape,
        )
        .unwrap();

        // 2. HIGH-1 & MEDIUM-2: --total-steps 1 --warmup-steps 0 MUST move weights on step 1, AND mean_kl >= 0 (Gibbs!)
        let mut tape1 = Tape::new(CpuDevice::<f32>::new());
        let m1 = load_inkling_for_recut(&src_dir, true, &mut tape1).unwrap();
        let cfg_1step = InklingHealConfig {
            rank: 4,
            alpha: 8.0,
            projs: vec!["q".into()],
            train_router: true,
            train_router_bias: true,
            lr_lora: 0.02,
            lr_router: 0.02,
            bias_lr: 0.05,
            wd: 0.0,
            ce_weight: 0.5,
            opd_weight: 0.5,
            kl_weight: 0.2,
            opd_adv_clip: 4.0,
            grad_accum: 1,
            max_grad_norm: 2.0,
            warmup_steps: 0,
            total_steps: 1,
            max_seq: 64,
            checkpoint: true,
            eval_every: 0,
            seed: 11,
            ..InklingHealConfig::default()
        };
        let (ad1, sum1) = run_inkling_stage1_heal(
            &mut tape1,
            &src_dir,
            &m1,
            &cached,
            None,
            None,
            "medium",
            &cfg_1step,
            None,
        )
        .unwrap();
        assert_eq!(sum1.steps_done, 1);
        assert!(
            sum1.max_router_delta_abs > 1e-5,
            "HIGH-1: step 1 with warmup=0 did not move router weights ({})",
            sum1.max_router_delta_abs
        );
        let max_b: f64 = ad1
            .lora
            .as_ref()
            .unwrap()
            .sites
            .iter()
            .flat_map(|s| tape1.read(&s.b).unwrap())
            .map(f64::abs)
            .fold(0.0, f64::max);
        assert!(max_b > 1e-5, "HIGH-1: step 1 with warmup=0 did not move LoRA B ({max_b})");
        assert!(
            sum1.mean_kl >= -1e-9,
            "MEDIUM-2: Gibbs' inequality violated (mean_kl = {})",
            sum1.mean_kl
        );

        // 3. LOW-2: router-bias-only mode runs cleanly without backward and calibrates bias
        let mut tape2 = Tape::new(CpuDevice::<f32>::new());
        let m2 = load_inkling_for_recut(&src_dir, true, &mut tape2).unwrap();
        let cfg_bias_only = InklingHealConfig {
            rank: 0,
            alpha: 0.0,
            projs: vec![],
            train_router: false,
            train_router_bias: true,
            lr_lora: 0.0,
            lr_router: 0.0,
            bias_lr: 0.05,
            wd: 0.0,
            ce_weight: 1.0,
            opd_weight: 0.0,
            kl_weight: 0.0,
            opd_adv_clip: 4.0,
            grad_accum: 1,
            max_grad_norm: 1.0,
            warmup_steps: 0,
            total_steps: 2,
            max_seq: 64,
            checkpoint: false,
            eval_every: 0,
            seed: 1,
            ..InklingHealConfig::default()
        };
        let (_, sum_b) = run_inkling_stage1_heal(
            &mut tape2,
            &src_dir,
            &m2,
            &cached,
            None,
            None,
            "medium",
            &cfg_bias_only,
            None,
        )
        .unwrap();
        assert_eq!(sum_b.steps_done, 2);
        assert!(sum_b.max_router_bias_shift > 1e-4);

        // 4. MEDIUM-3: merge_heal_into_checkpoint fails closed on mismatched metadata, alpha<=0, 0 sites, or extra tensors
        let write_raw_ad = |p: &Path, meta: HashMap<String, String>, tensors: Vec<(String, Vec<usize>, Vec<u8>)>| {
            let views: Vec<(String, TensorView<'_>)> = tensors
                .iter()
                .map(|(n, sh, b)| (n.clone(), TensorView::new(Dtype::F32, sh.clone(), b).unwrap()))
                .collect();
            let raw = safetensors::serialize(views, Some(meta)).unwrap();
            fs::write(p, raw).unwrap();
        };
        let base_meta = |n_experts: &str, rank: &str, alpha: &str| {
            HashMap::from([
                ("format".to_string(), "inkling-stage1-heal-v1".to_string()),
                ("n_layers".to_string(), "3".to_string()),
                ("n_experts".to_string(), n_experts.to_string()),
                ("hidden_size".to_string(), "32".to_string()),
                ("rank".to_string(), rank.to_string()),
                ("alpha".to_string(), alpha.to_string()),
            ])
        };

        // 4a: mismatched n_experts
        let p_bad_meta = td.path().join("bad_meta.safetensors");
        write_raw_ad(&p_bad_meta, base_meta("48", "0", "0"), vec![]);
        assert!(merge_heal_into_checkpoint(&src_dir, &p_bad_meta, &td.path().join("out_a"), AttnMergeDtype::F32).is_err());

        // 4b: rank > 0 with alpha == 0
        let p_bad_alpha = td.path().join("bad_alpha.safetensors");
        write_raw_ad(&p_bad_alpha, base_meta("8", "4", "0"), vec![]);
        assert!(merge_heal_into_checkpoint(&src_dir, &p_bad_alpha, &td.path().join("out_b"), AttnMergeDtype::F32).is_err());

        // 4c: 0 merged sites (empty adapter)
        let p_empty = td.path().join("empty.safetensors");
        write_raw_ad(&p_empty, base_meta("8", "0", "0"), vec![]);
        assert!(merge_heal_into_checkpoint(&src_dir, &p_empty, &td.path().join("out_c"), AttnMergeDtype::F32).is_err());

        // 4d: unconsumed extra tensor
        let p_extra = td.path().join("extra.safetensors");
        let rb = vec![0u8; 8 * 4];
        write_raw_ad(
            &p_extra,
            base_meta("8", "0", "0"),
            vec![
                ("blk.0.router.bias".into(), vec![8], rb.clone()),
                ("blk.0.stray.tensor".into(), vec![8], rb),
            ],
        );
        assert!(merge_heal_into_checkpoint(&src_dir, &p_extra, &td.path().join("out_d"), AttnMergeDtype::F32).is_err());
    }

    #[test]
    fn inkling_heal_stage1b_loop_ctrl_and_expert_lora_identity_grads_and_merge_parity() {
        let td = tempfile::tempdir().unwrap();
        let src_dir = td.path().join("src_s1b");
        let heal_loop_dir = td.path().join("heal_loop");
        let merged_loop_dir = td.path().join("merged_loop");
        let heal_full_dir = td.path().join("heal_full");
        let merged_full_dir = td.path().join("merged_full");
        build_synthetic_inkling_dir(&src_dir).unwrap();
        let rows = sample_rows();

        // 1. Step-0 bit-identical identity + finite non-zero checkpointed gradients on LoopCtrlDeltas & ExpertLora
        let mut tape = Tape::new(CpuDevice::<f32>::new());
        let model = load_inkling_for_recut(&src_dir, false, &mut tape).unwrap();
        let n_layers = model.src_cfg.num_hidden_layers;
        let ids: Vec<u32> = rows[0].ids.clone();
        let lo = rows[0].lo;
        let targets: Vec<u32> = ids[lo..].to_vec();

        let h0_base = forward_embed(&model, &ids, &mut tape).unwrap();
        let hn_base = model
            .tail
            .forward_from_boundary_with_all(&mut tape, &h0_base, &[], None, None, None, None, None, false)
            .unwrap();
        let lp_base_t = model.tail.turn_logprobs(&mut tape, &hn_base, lo, &targets, 8).unwrap();
        let lp_base = tape.read(&lp_base_t).unwrap();
        tape.end_step().unwrap();

        let ld = LoopCtrlDeltas::init_zero(&mut tape, &model.tail.cfg, 0, n_layers).unwrap();
        let el = ExpertLora::init_zero(&mut tape, &model.tail, 0, n_layers, 4, 8.0, 99).unwrap();
        assert!(!ld.is_empty());
        assert_eq!(el.layers.len(), n_layers);

        let h0_s0 = forward_embed(&model, &ids, &mut tape).unwrap();
        let hn_s0 = model
            .tail
            .forward_from_boundary_with_all(&mut tape, &h0_s0, &[], None, Some(&ld), None, Some(&el), None, true)
            .unwrap();
        let lp_s0_t = model.tail.turn_logprobs(&mut tape, &hn_s0, lo, &targets, 8).unwrap();
        let lp_s0 = tape.read(&lp_s0_t).unwrap();
        for (i, (a, b)) in lp_base.iter().zip(&lp_s0).enumerate() {
            assert_eq!(a.to_bits(), b.to_bits(), "stage1b step-0 mismatch at pos {i}: {a} vs {b}");
        }

        let seed = vec![-1.0 / (targets.len() as f64); targets.len()];
        tape.backward(&lp_s0_t, Some(&seed)).unwrap();

        let mut loop_grad_l1 = 0.0f64;
        for t in ld.param_tensors() {
            let g = tape.grad(&t).expect("LoopCtrlDeltas leaf must receive gradient");
            let gv = tape.read(&g).unwrap();
            assert!(gv.iter().all(|v| v.is_finite()), "non-finite loop ctrl grad");
            loop_grad_l1 += gv.iter().map(|v| v.abs()).sum::<f64>();
        }
        assert!(loop_grad_l1 > 1e-6, "expected non-zero loop ctrl grad, got {loop_grad_l1}");

        let mut exp_b_grad_l1 = 0.0f64;
        for lay in el.layers.values() {
            for t in [&lay.gu_b, &lay.dn_b] {
                let g = tape.grad(t).expect("ExpertLora B leaf must receive gradient");
                let gv = tape.read(&g).unwrap();
                assert!(gv.iter().all(|v| v.is_finite()), "non-finite expert lora B grad");
                exp_b_grad_l1 += gv.iter().map(|v| v.abs()).sum::<f64>();
            }
        }
        assert!(exp_b_grad_l1 > 1e-6, "expected non-zero expert lora B grad, got {exp_b_grad_l1}");
        tape.end_step().unwrap();

        // Build teacher cache once
        let (cached, _) = cache_teacher_logprobs(
            &src_dir,
            Path::new("corpus.jsonl"),
            &model,
            &rows,
            None,
            "medium",
            64,
            4,
            None,
            &mut tape,
        )
        .unwrap();

        // 2. Loop-controller-only sit -> F32 merge must match live eval bit-tight (< 1e-5)!
        let mut tape_l = Tape::new(CpuDevice::<f32>::new());
        let student_l = load_inkling_for_recut(&src_dir, false, &mut tape_l).unwrap();
        let cfg_loop = InklingHealConfig {
            rank: 0,
            alpha: 0.0,
            projs: vec![],
            train_router: false,
            train_router_bias: false,
            train_loop_ctrl: true,
            lr_loop_ctrl: 0.03,
            expert_rank: 0,
            expert_alpha: 16.0,
            lr_expert_lora: 0.0,
            lr_lora: 0.0,
            lr_router: 0.0,
            bias_lr: 0.0,
            wd: 0.0,
            ce_weight: 0.7,
            opd_weight: 0.3,
            kl_weight: 0.0,
            opd_adv_clip: 4.0,
            grad_accum: 2,
            max_grad_norm: 2.0,
            warmup_steps: 1,
            total_steps: 5,
            max_seq: 64,
            checkpoint: true,
            eval_every: 0,
            seed: 13,
        };
        let (ad_l, sum_l) = run_inkling_stage1_heal(
            &mut tape_l,
            &src_dir,
            &student_l,
            &cached,
            Some(&rows),
            None,
            "medium",
            &cfg_loop,
            Some(&heal_loop_dir),
        )
        .unwrap();
        assert_eq!(sum_l.steps_done, 5);
        assert!(sum_l.max_loop_delta_abs > 1e-4, "loop controllers did not move");
        assert!(sum_l.last_step_ce < sum_l.first_step_ce, "loop-only CE did not drop");

        let h0_ll = forward_embed(&student_l, &ids, &mut tape_l).unwrap();
        let hn_ll = student_l
            .tail
            .forward_from_boundary_eval_o1(
                &mut tape_l,
                &h0_ll,
                &[],
                None,
                ad_l.loop_deltas.as_ref(),
                None,
                None,
                None,
            )
            .unwrap();
        let lp_ll_t = student_l.tail.turn_logprobs(&mut tape_l, &hn_ll, lo, &targets, 8).unwrap();
        let lp_ll = tape_l.read(&lp_ll_t).unwrap();
        tape_l.end_step().unwrap();

        let mrep_l = merge_heal_into_checkpoint(
            &src_dir,
            &heal_loop_dir.join("heal_adapter.safetensors"),
            &merged_loop_dir,
            AttnMergeDtype::F32,
        )
        .unwrap();
        assert_eq!(mrep_l.loop_ctrl_tensors_merged, 9, "expected 1 msg_query + 8 ctrl gates on layer 1");
        assert_eq!(mrep_l.expert_lora_sites_merged, 0);
        assert!(mrep_l.max_loop_delta_abs > 1e-4);

        let mut tape_lm = Tape::new(CpuDevice::<f32>::new());
        let merged_l = load_inkling_for_recut(&merged_loop_dir, false, &mut tape_lm).unwrap();
        let h0_lm = forward_embed(&merged_l, &ids, &mut tape_lm).unwrap();
        let hn_lm = merged_l
            .tail
            .forward_from_boundary_eval_o1(&mut tape_lm, &h0_lm, &[], None, None, None, None, None)
            .unwrap();
        let lp_lm_t = merged_l.tail.turn_logprobs(&mut tape_lm, &hn_lm, lo, &targets, 8).unwrap();
        let lp_lm = tape_lm.read(&lp_lm_t).unwrap();
        tape_lm.end_step().unwrap();
        let loop_max_diff = lp_ll.iter().zip(&lp_lm).map(|(a, b)| (a - b).abs()).fold(0.0f64, f64::max);
        assert!(
            loop_max_diff < 1e-5,
            "loop-ctrl F32 merge diverged from live: max_diff={loop_max_diff:.6e}"
        );

        // 3. Full Stage-1b (Router + Attn LoRA + LoopCtrlDeltas + ExpertLora) sit & BF16 w13/w2 interleave merge parity!
        let mut tape_f = Tape::new(CpuDevice::<f32>::new());
        let student_f = load_inkling_for_recut(&src_dir, false, &mut tape_f).unwrap();
        let cfg_full = InklingHealConfig {
            rank: 4,
            alpha: 8.0,
            projs: vec!["q".into(), "k".into(), "v".into(), "o".into()],
            train_router: true,
            train_router_bias: true,
            train_loop_ctrl: true,
            lr_loop_ctrl: 0.02,
            expert_rank: 4,
            expert_alpha: 8.0,
            lr_expert_lora: 0.02,
            lr_lora: 0.015,
            lr_router: 0.015,
            bias_lr: 0.05,
            wd: 0.0,
            ce_weight: 0.6,
            opd_weight: 0.4,
            kl_weight: 0.2,
            opd_adv_clip: 4.0,
            grad_accum: 2,
            max_grad_norm: 2.0,
            warmup_steps: 1,
            total_steps: 6,
            max_seq: 64,
            checkpoint: true,
            eval_every: 3,
            seed: 21,
        };
        let (ad_f, sum_f) = run_inkling_stage1_heal(
            &mut tape_f,
            &src_dir,
            &student_f,
            &cached,
            Some(&rows),
            None,
            "medium",
            &cfg_full,
            Some(&heal_full_dir),
        )
        .unwrap();
        assert_eq!(sum_f.steps_done, 6);
        assert_eq!(sum_f.skipped_non_finite, 0);
        assert!(sum_f.train_loop_ctrl);
        assert_eq!(sum_f.expert_rank, 4);
        assert!(sum_f.max_loop_delta_abs > 1e-4, "full s1b loop deltas did not move");
        assert!(sum_f.max_expert_b_abs > 1e-4, "full s1b expert LoRA B did not move");
        assert!(sum_f.last_step_ce < sum_f.first_step_ce, "full s1b CE did not drop");
        assert!(
            sum_f.eval_history.last().unwrap().mean_nll < sum_f.eval_history[0].mean_nll,
            "full s1b eval NLL did not improve"
        );

        let h0_fl = forward_embed(&student_f, &ids, &mut tape_f).unwrap();
        let hn_fl = student_f
            .tail
            .forward_from_boundary_eval_o1(
                &mut tape_f,
                &h0_fl,
                &[],
                ad_f.lora.as_ref(),
                ad_f.loop_deltas.as_ref(),
                ad_f.router_calib.as_ref(),
                ad_f.expert_lora.as_ref(),
                None,
            )
            .unwrap();
        let lp_fl_t = student_f.tail.turn_logprobs(&mut tape_f, &hn_fl, lo, &targets, 8).unwrap();
        let lp_fl = tape_f.read(&lp_fl_t).unwrap();
        tape_f.end_step().unwrap();

        let mrep_f = merge_heal_into_checkpoint(
            &src_dir,
            &heal_full_dir.join("heal_adapter.safetensors"),
            &merged_full_dir,
            AttnMergeDtype::F32,
        )
        .unwrap();
        assert_eq!(mrep_f.router_layers_merged, 3);
        assert_eq!(mrep_f.router_bias_layers_merged, 3);
        assert_eq!(mrep_f.attn_lora_sites_merged, 12);
        assert_eq!(mrep_f.loop_ctrl_tensors_merged, 9);
        assert_eq!(mrep_f.expert_lora_sites_merged, 6);
        assert!(mrep_f.max_expert_delta_abs > 1e-4);

        let mut tape_fm = Tape::new(CpuDevice::<f32>::new());
        let merged_f = load_inkling_for_recut(&merged_full_dir, false, &mut tape_fm).unwrap();
        let h0_fm = forward_embed(&merged_f, &ids, &mut tape_fm).unwrap();
        let hn_fm = merged_f
            .tail
            .forward_from_boundary_eval_o1(&mut tape_fm, &h0_fm, &[], None, None, None, None, None)
            .unwrap();
        let lp_fm_t = merged_f.tail.turn_logprobs(&mut tape_fm, &hn_fm, lo, &targets, 8).unwrap();
        let lp_fm = tape_fm.read(&lp_fm_t).unwrap();
        tape_fm.end_step().unwrap();
        let full_max_diff = lp_fl.iter().zip(&lp_fm).map(|(a, b)| (a - b).abs()).fold(0.0f64, f64::max);
        // Merged w13/w2 are stored in BF16 (matching real 10B-B on disk) -> tight < 5e-3 tolerance proves exact interleave!
        assert!(
            full_max_diff < 5e-3,
            "full Stage-1b BF16-expert merge diverged from live: max_diff={full_max_diff:.6e}"
        );
    }

    #[test]
    fn inkling_heal_stage1b_fail_closed_guards() {
        let mut bad_alpha = InklingHealConfig::default();
        bad_alpha.expert_rank = 8;
        bad_alpha.expert_alpha = 0.0;
        assert!(bad_alpha.validate().is_err());

        let mut bad_lr = InklingHealConfig::default();
        bad_lr.lr_loop_ctrl = -1e-4;
        assert!(bad_lr.validate().is_err());

        let mut bad_elr = InklingHealConfig::default();
        bad_elr.expert_rank = 8;
        bad_elr.lr_expert_lora = f64::NAN;
        assert!(bad_elr.validate().is_err());

        let td = tempfile::tempdir().unwrap();
        let src_dir = td.path().join("src");
        build_synthetic_inkling_dir(&src_dir).unwrap();

        let write_raw_ad = |p: &Path, meta: HashMap<String, String>, tensors: Vec<(String, Vec<usize>, Vec<u8>)>| {
            let views: Vec<(String, TensorView<'_>)> = tensors
                .iter()
                .map(|(n, sh, b)| (n.clone(), TensorView::new(Dtype::F32, sh.clone(), b).unwrap()))
                .collect();
            let raw = safetensors::serialize(views, Some(meta)).unwrap();
            fs::write(p, raw).unwrap();
        };
        let meta_s1b = |er: &str, ea: &str| {
            HashMap::from([
                ("format".to_string(), "inkling-stage1-heal-v1".to_string()),
                ("n_layers".to_string(), "3".to_string()),
                ("n_experts".to_string(), "8".to_string()),
                ("hidden_size".to_string(), "32".to_string()),
                ("rank".to_string(), "0".to_string()),
                ("alpha".to_string(), "0".to_string()),
                ("expert_rank".to_string(), er.to_string()),
                ("expert_alpha".to_string(), ea.to_string()),
            ])
        };

        // 1. expert_rank > 0 with expert_alpha == 0
        let p1 = td.path().join("bad_ealpha.safetensors");
        write_raw_ad(&p1, meta_s1b("4", "0"), vec![]);
        assert!(merge_heal_into_checkpoint(&src_dir, &p1, &td.path().join("o1"), AttnMergeDtype::F32).is_err());

        // 2. Incomplete expert LoRA pair (lora_a without lora_b)
        let p2 = td.path().join("half_exp.safetensors");
        write_raw_ad(
            &p2,
            meta_s1b("4", "8"),
            vec![("blk.0.expert_gate_up.lora_a".into(), vec![8, 4, 32], vec![0u8; 8 * 4 * 32 * 4])],
        );
        assert!(merge_heal_into_checkpoint(&src_dir, &p2, &td.path().join("o2"), AttnMergeDtype::F32).is_err());

        // 3. Loop delta targeting non-loop layer 0 (loop is 1..2)
        let p3 = td.path().join("bad_loop_layer.safetensors");
        write_raw_ad(
            &p3,
            meta_s1b("0", "0"),
            vec![("blk.0.loop_msg_query.weight.delta".into(), vec![4, 32], vec![0u8; 4 * 32 * 4])],
        );
        assert!(merge_heal_into_checkpoint(&src_dir, &p3, &td.path().join("o3"), AttnMergeDtype::F32).is_err());

        // 4. Quantized source checkpoint (carrying w13_weight_scale) must fail closed on expert LoRA merge!
        let q_dir = td.path().join("quant_src");
        fs::create_dir_all(&q_dir).unwrap();
        fs::copy(src_dir.join("config.json"), q_dir.join("config.json")).unwrap();
        if src_dir.join("model.safetensors.index.json").is_file() {
            fs::copy(
                src_dir.join("model.safetensors.index.json"),
                q_dir.join("model.safetensors.index.json"),
            )
            .unwrap();
        }
        let orig_bytes = fs::read(src_dir.join("model-00001-of-00001.safetensors")).unwrap();
        let orig_st = SafeTensors::deserialize(&orig_bytes).unwrap();
        let dummy_scale = vec![0u8; 8 * 64];
        let mut q_views: Vec<(String, TensorView<'_>)> = orig_st.tensors().into_iter().collect();
        q_views.push((
            "model.llm.layers.0.mlp.experts.w13_weight_scale".into(),
            TensorView::new(Dtype::U8, vec![8, 64], &dummy_scale).unwrap(),
        ));
        let q_raw = safetensors::serialize(q_views, None).unwrap();
        fs::write(q_dir.join("model-00001-of-00001.safetensors"), q_raw).unwrap();

        let p4 = td.path().join("exp_for_quant.safetensors");
        write_raw_ad(
            &p4,
            meta_s1b("4", "8"),
            vec![
                ("blk.0.expert_gate_up.lora_a".into(), vec![8, 4, 32], vec![0u8; 8 * 4 * 32 * 4]),
                ("blk.0.expert_gate_up.lora_b".into(), vec![8, 64, 4], vec![0u8; 8 * 64 * 4 * 4]),
            ],
        );
        assert!(merge_heal_into_checkpoint(&q_dir, &p4, &td.path().join("o4"), AttnMergeDtype::F32).is_err());
    }
}
