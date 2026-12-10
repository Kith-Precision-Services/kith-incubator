//! Healed GPT-OSS loop-transformer sit driver (controllers-first, grad accumulation, warmup+cosine, clamped-at-zero OPD).
//!
//! Designed cleanly for `kith-incubator`: zero hardcoded host paths, resumable checkpoints, Annul GGUF sidecar export,
//! exact `crate::loss::opd::clamped_advantage` and `crate::round::adamw::{AdamW, clip_grad_norm, lr_at}`.

use std::fs::{self, File};
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::core::{DType, Device, Op, Result as CoreResult, Tape, Tensor};
use crate::loop_ctrl::{LayerGateStats, LoopCtrls};
use crate::loss::opd::clamped_advantage;
use crate::round::adamw::{clip_grad_norm, lr_at, AdamW};

use super::body::GptOssBody;

/// One training or validation row on disk (JSONL).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SitRow {
    #[serde(default)]
    pub row: usize,
    #[serde(default)]
    pub id: String,
    #[serde(default)]
    pub prompt_ids: Vec<u32>,
    #[serde(default)]
    pub turn_ids: Vec<u32>,
    #[serde(default)]
    pub ids: Vec<u32>,
    #[serde(default)]
    pub lo: usize,
    /// Optional exact per-token teacher log-probs (`len == turn_ids.len()`) for clamped-at-zero OPD (e.g. gpt-oss-120b high-effort).
    #[serde(default)]
    pub teacher_lp: Option<Vec<f32>>,
    /// Per-row loss weight (default 1.0; anchor/replay rows can carry a lower weight like 0.25).
    #[serde(default = "default_weight")]
    pub weight: f32,
}

fn default_weight() -> f32 {
    1.0
}

impl SitRow {
    /// Resolve `(full_ids, lo)` from either `{ids, lo}` or `{prompt_ids, turn_ids}`.
    pub fn resolved(&self) -> Result<(Vec<u32>, usize), String> {
        if !self.ids.is_empty() && self.lo > 0 && self.lo < self.ids.len() {
            return Ok((self.ids.clone(), self.lo));
        }
        if !self.prompt_ids.is_empty() && !self.turn_ids.is_empty() {
            let mut full = self.prompt_ids.clone();
            let lo = full.len();
            full.extend_from_slice(&self.turn_ids);
            return Ok((full, lo));
        }
        Err(format!("row {} ({}): missing valid ids/lo or prompt_ids/turn_ids", self.row, self.id))
    }

    pub fn turn_len(&self) -> Result<usize, String> {
        let (full, lo) = self.resolved()?;
        Ok(full.len() - lo)
    }
}

/// Configuration for a healed controllers-first loop sit.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SitConfig {
    pub start: usize,
    pub end: usize,
    pub gate_rank: usize,
    pub passes_max: usize,
    /// Effective batch size in rows before one AdamW step (default 8; never batch-size-1 shock).
    pub grad_accum: usize,
    pub lr_ctrl: f64,
    pub lr_query: f64,
    pub warmup_steps: u64,
    pub total_steps: u64,
    pub max_grad_norm: f64,
    /// Pass weights when running 3 passes (default 0.35 for pass 2, 0.65 for pass 3 to reward multi-pass refinement).
    pub p2_weight: f64,
    pub p3_weight: f64,
    pub lean_head_chunk: usize,
    pub checkpoint_every: usize,
    pub halt_every: usize,
    pub seed: u64,
    pub checkpoint_layers: bool,
}

impl Default for SitConfig {
    fn default() -> Self {
        SitConfig {
            start: 20,
            end: 24,
            gate_rank: 64,
            passes_max: 3,
            grad_accum: 8,
            lr_ctrl: 3e-4,
            lr_query: 3e-4,
            warmup_steps: 5,
            total_steps: 50,
            max_grad_norm: 1.0,
            p2_weight: 0.35,
            p3_weight: 0.65,
            lean_head_chunk: 64,
            checkpoint_every: 25,
            halt_every: 100,
            seed: 20261208,
            checkpoint_layers: true,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ValReads {
    pub ce_p1: f64,
    pub ce_p2: f64,
    pub ce_p3: f64,
    /// `ce_p3 - ce_p2` (negative means Pass 3 genuinely refines Pass 2).
    pub ce_delta_3_minus_2: f64,
    pub gate_stats: Vec<LayerGateStats>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CheckpointRecord {
    pub rows_done: usize,
    pub opt_step: u64,
    pub reads: ValReads,
    pub sidecar_path: String,
    pub sidecar_sha256: String,
}

pub fn load_rows_jsonl(path: &Path) -> Result<Vec<SitRow>, String> {
    let f = File::open(path).map_err(|e| format!("open {}: {e}", path.display()))?;
    let mut rows = Vec::new();
    for (idx, line) in BufReader::new(f).lines().enumerate() {
        let l = line.map_err(|e| format!("read {}:{}: {e}", path.display(), idx + 1))?;
        if l.trim().is_empty() {
            continue;
        }
        let mut r: SitRow = serde_json::from_str(&l).map_err(|e| format!("parse {}:{}: {e}", path.display(), idx + 1))?;
        if r.row == 0 && idx > 0 {
            r.row = idx;
        }
        rows.push(r);
    }
    Ok(rows)
}

pub fn cache_file(cache_dir: &Path, row_id: usize) -> PathBuf {
    cache_dir.join(format!("row-{row_id:06}.f32"))
}

pub fn save_prelude_f32(path: &Path, vals: &[f32]) -> Result<(), String> {
    if let Some(p) = path.parent() {
        fs::create_dir_all(p).map_err(|e| e.to_string())?;
    }
    let tmp = path.with_extension("f32.tmp");
    let bytes: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
    fs::write(&tmp, &bytes).map_err(|e| e.to_string())?;
    fs::rename(&tmp, path).map_err(|e| e.to_string())
}

pub fn load_prelude_f32(path: &Path, expected_len: usize) -> Result<Vec<f64>, String> {
    let bytes = fs::read(path).map_err(|e| format!("read cache {}: {e}", path.display()))?;
    if bytes.len() != expected_len * 4 {
        return Err(format!("cache {}: {} bytes, want {}", path.display(), bytes.len(), expected_len * 4));
    }
    Ok(bytes.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]) as f64).collect())
}

/// gpt-oss-120b Harmony token IDs for `Reasoning: <effort>` right after `[30377 ("Reason"), 289 ("ing"), 25 (":")]`.
pub const HARMONY_REASONING_PREFIX: [u32; 3] = [30377, 289, 25];
pub const HARMONY_EFFORT_LOW: u32 = 4465;
pub const HARMONY_EFFORT_MEDIUM: u32 = 14093;
pub const HARMONY_EFFORT_HIGH: u32 = 1932;

pub fn parse_harmony_effort(name: &str) -> Result<u32, String> {
    match name {
        "low" => Ok(HARMONY_EFFORT_LOW),
        "medium" => Ok(HARMONY_EFFORT_MEDIUM),
        "high" => Ok(HARMONY_EFFORT_HIGH),
        other => Err(format!("unknown Harmony effort {other:?}; expected low, medium, or high")),
    }
}

/// Swap the single effort token following `Reasoning:` (`[30377, 289, 25]`) inside `ids[..lo]` to `target_id`.
/// Length is unchanged so every turn token aligns 1-to-1 for exact same-tokenizer OPD.
pub fn swap_harmony_effort(ids: &[u32], lo: usize, target_id: u32) -> (Vec<u32>, bool) {
    let mut out = ids.to_vec();
    let lim = lo.min(out.len());
    for i in 0..lim.saturating_sub(3) {
        if out[i..i + 3] == HARMONY_REASONING_PREFIX
            && matches!(out[i + 3], HARMONY_EFFORT_LOW | HARMONY_EFFORT_MEDIUM | HARMONY_EFFORT_HIGH)
        {
            out[i + 3] = target_id;
            return (out, true);
        }
    }
    (out, false)
}

/// Build the front cache (`0..start`) for every row in `rows` (resumable: skips existing valid cache files).
pub fn build_front_cache<D: Device + 'static>(
    body: &GptOssBody,
    tape: &mut Tape<D>,
    rows: &[SitRow],
    start: usize,
    cache_dir: &Path,
) -> Result<usize, String> {
    build_front_cache_with_effort(body, tape, rows, start, cache_dir, None)
}

/// Build the front cache (`0..start`), optionally forcing the Harmony `Reasoning:` effort token in each prompt.
pub fn build_front_cache_with_effort<D: Device + 'static>(
    body: &GptOssBody,
    tape: &mut Tape<D>,
    rows: &[SitRow],
    start: usize,
    cache_dir: &Path,
    force_effort: Option<u32>,
) -> Result<usize, String> {
    fs::create_dir_all(cache_dir).map_err(|e| e.to_string())?;
    let mut built = 0usize;
    for r in rows {
        let (mut full, lo) = r.resolved()?;
        if let Some(tid) = force_effort {
            let (swapped, _) = swap_harmony_effort(&full, lo, tid);
            full = swapped;
        }
        let p = cache_file(cache_dir, r.row);
        if p.is_file() && fs::metadata(&p).map(|m| m.len() as usize).unwrap_or(0) == full.len() * body.cfg.hidden * 4 {
            continue;
        }
        let vals = body.forward_prelude(tape, &full, start).map_err(|e| e.to_string())?;
        tape.end_step().map_err(|e| e.to_string())?;
        save_prelude_f32(&p, &vals)?;
        built += 1;
    }
    Ok(built)
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TeacherScoreSummary {
    pub rows: usize,
    pub tokens: usize,
    pub mean_lp_teacher: f64,
    pub mean_lp_student: Option<f64>,
    pub mean_clamped_adv: Option<f64>,
    pub frac_lifted: Option<f64>,
}

/// Score every row's turn tokens with frozen pass-1 `body` (`start..n_layers` + `lm_head`) from `teacher_cache`
/// and write `out_jsonl` with `teacher_lp` populated. If `student_cache` is also given, measures exact OPD
/// `clamped_advantage(lp_T, lp_S)` across every turn token.
#[allow(clippy::too_many_arguments)]
pub fn score_teacher_logprobs<D: Device + 'static>(
    body: &GptOssBody,
    tape: &mut Tape<D>,
    rows: &[SitRow],
    start: usize,
    teacher_cache: &Path,
    student_cache: Option<&Path>,
    out_jsonl: &Path,
    lean_head_chunk: usize,
) -> Result<TeacherScoreSummary, String> {
    if let Some(parent) = out_jsonl.parent() {
        fs::create_dir_all(parent).map_err(|e| e.to_string())?;
    }
    let tmp = out_jsonl.with_extension("jsonl.tmp");
    let mut out_f = File::create(&tmp).map_err(|e| e.to_string())?;
    let mut total_tok = 0usize;
    let mut sum_lpt = 0.0f64;
    let mut sum_lps = 0.0f64;
    let mut sum_adv = 0.0f64;
    let mut lifted = 0usize;

    let score_one = |tape: &mut Tape<D>, cache_dir: &Path, r: &SitRow, full: &[u32], lo: usize| -> Result<Vec<f32>, String> {
        let tgt = &full[lo..];
        let pre = load_prelude_f32(&cache_file(cache_dir, r.row), full.len() * body.cfg.hidden)?;
        let p_t = tape.input("score_prelude", &[full.len(), body.cfg.hidden], DType::F32, &pre).map_err(|e| e.to_string())?;
        let fins = body
            .forward_from_prelude(tape, &p_t, start, start, 1, None, true, true)
            .map_err(|e| e.to_string())?;
        let lp = body.turn_logprobs(tape, &fins[0].1, lo, tgt, lean_head_chunk).map_err(|e| e.to_string())?;
        let v = tape.read(&lp).map_err(|e| e.to_string())?;
        tape.end_step().map_err(|e| e.to_string())?;
        Ok(v.into_iter().map(|x| x as f32).collect())
    };

    for r in rows {
        let (full, lo) = r.resolved()?;
        let lpt = score_one(tape, teacher_cache, r, &full, lo)?;
        for &x in &lpt {
            sum_lpt += x as f64;
        }
        total_tok += lpt.len();
        if let Some(sc) = student_cache {
            let lps = score_one(tape, sc, r, &full, lo)?;
            for (&lt, &ls) in lpt.iter().zip(&lps) {
                sum_lps += ls as f64;
                let adv = clamped_advantage(lt, ls) as f64;
                if adv > 0.0 {
                    lifted += 1;
                }
                sum_adv += adv;
            }
        }
        let mut r_out = r.clone();
        r_out.teacher_lp = Some(lpt);
        writeln!(out_f, "{}", serde_json::to_string(&r_out).unwrap()).map_err(|e| e.to_string())?;
    }
    drop(out_f);
    fs::rename(&tmp, out_jsonl).map_err(|e| e.to_string())?;
    let n = total_tok.max(1) as f64;
    Ok(TeacherScoreSummary {
        rows: rows.len(),
        tokens: total_tok,
        mean_lp_teacher: sum_lpt / n,
        mean_lp_student: student_cache.map(|_| sum_lps / n),
        mean_clamped_adv: student_cache.map(|_| sum_adv / n),
        frac_lifted: student_cache.map(|_| lifted as f64 / n),
    })
}

/// Evaluate validation rows at passes 1, 2, 3 (no grad) and read true gate diagnostics.
pub fn evaluate_val<D: Device + 'static>(
    body: &GptOssBody,
    ctrls: &LoopCtrls,
    tape: &mut Tape<D>,
    val_rows: &[SitRow],
    cache_dir: &Path,
    cfg: &SitConfig,
) -> Result<ValReads, String> {
    let mut ce1 = 0.0f64;
    let mut ce2 = 0.0f64;
    let mut ce3 = 0.0f64;
    for r in val_rows {
        let (full, lo) = r.resolved()?;
        let tgt = &full[lo..];
        let pre = load_prelude_f32(&cache_file(cache_dir, r.row), full.len() * body.cfg.hidden)?;
        let p_t = tape.input("val_prelude", &[full.len(), body.cfg.hidden], DType::F32, &pre).map_err(|e| e.to_string())?;
        let fins = body
            .forward_from_prelude(tape, &p_t, cfg.start, cfg.end, 3, Some(ctrls), cfg.checkpoint_layers, true)
            .map_err(|e| e.to_string())?;
        let lp1 = body.turn_logprobs(tape, &fins[0].1, lo, tgt, cfg.lean_head_chunk).map_err(|e| e.to_string())?;
        let lp2 = body.turn_logprobs(tape, &fins[1].1, lo, tgt, cfg.lean_head_chunk).map_err(|e| e.to_string())?;
        let lp3 = body.turn_logprobs(tape, &fins[2].1, lo, tgt, cfg.lean_head_chunk).map_err(|e| e.to_string())?;
        let v1 = tape.read(&lp1).map_err(|e| e.to_string())?;
        let v2 = tape.read(&lp2).map_err(|e| e.to_string())?;
        let v3 = tape.read(&lp3).map_err(|e| e.to_string())?;
        let n = tgt.len() as f64;
        ce1 += -v1.iter().sum::<f64>() / n;
        ce2 += -v2.iter().sum::<f64>() / n;
        ce3 += -v3.iter().sum::<f64>() / n;
        tape.end_step().map_err(|e| e.to_string())?;
    }
    let m = val_rows.len().max(1) as f64;
    let (ce_p1, ce_p2, ce_p3) = (ce1 / m, ce2 / m, ce3 / m);
    let gate_stats = ctrls.stats(tape).map_err(|e| e.to_string())?;
    Ok(ValReads { ce_p1, ce_p2, ce_p3, ce_delta_3_minus_2: ce_p3 - ce_p2, gate_stats })
}

/// Compute per-token backward seed for `lp_student`:
/// - With `teacher_lp`: clamped-at-zero OPD (`adv_t = max(lp_T - lp_S, 0)`, `seed[t] = -scale * adv_t / N`).
/// - Without `teacher_lp`: standard CE (`seed[t] = -scale / N`).
fn loss_seed(lp_student: &[f64], teacher_lp: Option<&[f32]>, scale: f64) -> (Vec<f64>, f64, usize) {
    let n = lp_student.len().max(1) as f64;
    if let Some(tlp) = teacher_lp {
        let mut seed = Vec::with_capacity(lp_student.len());
        let mut loss = 0.0f64;
        let mut lifted = 0usize;
        for (&ls, &lt) in lp_student.iter().zip(tlp) {
            let adv = clamped_advantage(lt, ls as f32) as f64;
            if adv > 0.0 {
                lifted += 1;
            }
            loss += -adv * ls / n;
            seed.push(-scale * adv / n);
        }
        (seed, loss, lifted)
    } else {
        let loss = -lp_student.iter().sum::<f64>() / n;
        (vec![-scale / n; lp_student.len()], loss, lp_student.len())
    }
}

fn read_param_f32<D: Device + 'static>(tape: &Tape<D>, ts: &[Tensor]) -> CoreResult<Vec<Vec<f32>>> {
    ts.iter().map(|t| Ok(tape.read(t)?.into_iter().map(|v| v as f32).collect())).collect()
}

fn write_param_f32<D: Device + 'static>(tape: &mut Tape<D>, ts: &[Tensor], vals: &[Vec<f32>]) -> CoreResult<()> {
    for (t, v) in ts.iter().zip(vals) {
        let f64s: Vec<f64> = v.iter().map(|&x| x as f64).collect();
        tape.dev.upload(t, &f64s)?;
    }
    Ok(())
}

/// Run a healed controllers-first loop sit over `train_rows` (with `val_rows` held out) and return all checkpoints.
pub fn run_sit<D: Device + 'static>(
    body: &GptOssBody,
    ctrls: &LoopCtrls,
    tape: &mut Tape<D>,
    train_rows: &[SitRow],
    val_rows: &[SitRow],
    cache_dir: &Path,
    out_dir: &Path,
    cfg: &SitConfig,
) -> Result<Vec<CheckpointRecord>, String> {
    fs::create_dir_all(out_dir).map_err(|e| e.to_string())?;
    let (ctrl_ts, query_ts) = ctrls.param_groups();
    let ctrl_sizes: Vec<usize> = ctrl_ts.iter().map(|t| t.numel()).collect();
    let query_sizes: Vec<usize> = query_ts.iter().map(|t| t.numel()).collect();
    let mut opt_ctrl = AdamW::new(&ctrl_sizes);
    let mut opt_query = AdamW::new(&query_sizes);

    let save_ckpt = |rows_done: usize, opt_step: u64, tape: &mut Tape<D>| -> Result<CheckpointRecord, String> {
        let ck_dir = out_dir.join(format!("ckpt-{rows_done:05}"));
        fs::create_dir_all(&ck_dir).map_err(|e| e.to_string())?;
        let sidecar_path = ck_dir.join(format!("loop-gated-{}-{}.gguf", cfg.start, cfg.end));
        let sha = ctrls.export_sidecar(tape, &sidecar_path, &body.cfg.arch, cfg.passes_max as u32, None, None)?;
        let reads = evaluate_val(body, ctrls, tape, val_rows, cache_dir, cfg)?;
        let rec = CheckpointRecord {
            rows_done,
            opt_step,
            reads,
            sidecar_path: sidecar_path.display().to_string(),
            sidecar_sha256: sha,
        };
        fs::write(ck_dir.join("checkpoint.json"), serde_json::to_string_pretty(&rec).unwrap()).map_err(|e| e.to_string())?;
        Ok(rec)
    };

    // 1. Save(0) identity gate: closed init MUST equal pass 1 bit-for-bit on validation rows.
    let ck0 = save_ckpt(0, 0, tape)?;
    let base_ce = ck0.reads.ce_p1;
    if (ck0.reads.ce_p2 - base_ce).abs() > 1e-4 || (ck0.reads.ce_p3 - base_ce).abs() > 1e-4 {
        return Err(format!(
            "REFUSED save(0): closed init != pass 1 (ce1={base_ce:.6}, ce2={:.6}, ce3={:.6})",
            ck0.reads.ce_p2, ck0.reads.ce_p3
        ));
    }
    let mut checkpoints = vec![ck0];

    let mut log_file = File::options()
        .create(true)
        .append(true)
        .open(out_dir.join("train.jsonl"))
        .map_err(|e| e.to_string())?;

    // 2. Accumulated-gradient training loop (real batching + warmup + cosine decay)
    let accum = cfg.grad_accum.max(1);
    let mut acc_ctrl: Vec<Vec<f32>> = ctrl_sizes.iter().map(|&n| vec![0.0f32; n]).collect();
    let mut acc_query: Vec<Vec<f32>> = query_sizes.iter().map(|&n| vec![0.0f32; n]).collect();
    let mut in_accum = 0usize;
    let mut opt_step = 0u64;

    for (i, r) in train_rows.iter().enumerate() {
        let (full, lo) = r.resolved()?;
        let tgt = &full[lo..];
        if let Some(tlp) = r.teacher_lp.as_ref() {
            if tlp.len() != tgt.len() {
                return Err(format!("row {}: teacher_lp len {} != turn len {}", r.row, tlp.len(), tgt.len()));
            }
        }
        let pre = load_prelude_f32(&cache_file(cache_dir, r.row), full.len() * body.cfg.hidden)?;
        let p_t = tape.input("train_prelude", &[full.len(), body.cfg.hidden], DType::F32, &pre).map_err(|e| e.to_string())?;
        let fins = body
            .forward_from_prelude(tape, &p_t, cfg.start, cfg.end, cfg.passes_max, Some(ctrls), cfg.checkpoint_layers, true)
            .map_err(|e| e.to_string())?;

        // Build per-pass weighted objective over passes >= 2 (default 0.35 * p2 + 0.65 * p3)
        let row_scale = (r.weight as f64) / (accum as f64);
        let (lp2_t, lp2_v) = {
            let t = body.turn_logprobs(tape, &fins[1].1, lo, tgt, cfg.lean_head_chunk).map_err(|e| e.to_string())?;
            let v = tape.read(&t).map_err(|e| e.to_string())?;
            (t, v)
        };
        let (s2, l2, lift2) = loss_seed(&lp2_v, r.teacher_lp.as_deref(), row_scale * cfg.p2_weight);

        let (loss_out, seed_out, l3, lift3) = if cfg.passes_max >= 3 {
            let lp3_t = body.turn_logprobs(tape, &fins[2].1, lo, tgt, cfg.lean_head_chunk).map_err(|e| e.to_string())?;
            let lp3_v = tape.read(&lp3_t).map_err(|e| e.to_string())?;
            let (s3, l3, lift3) = loss_seed(&lp3_v, r.teacher_lp.as_deref(), row_scale * cfg.p3_weight);
            // Weighted sum via per-token dot with constant seed tensors so one tape.backward() flows both passes!
            let w2_t = tape.input("seed_p2", &[tgt.len()], DType::F32, &s2).map_err(|e| e.to_string())?;
            let w3_t = tape.input("seed_p3", &[tgt.len()], DType::F32, &s3).map_err(|e| e.to_string())?;
            let p2_mul = tape.op(Op::Mul, &[&lp2_t, &w2_t]).map_err(|e| e.to_string())?;
            let p3_mul = tape.op(Op::Mul, &[&lp3_t, &w3_t]).map_err(|e| e.to_string())?;
            let both = tape.op(Op::Add, &[&p2_mul, &p3_mul]).map_err(|e| e.to_string())?;
            (both, vec![1.0f64; tgt.len()], l3, lift3)
        } else {
            (lp2_t, s2, 0.0, 0)
        };

        tape.backward(&loss_out, Some(&seed_out)).map_err(|e| e.to_string())?;
        for (dst, pt) in acc_ctrl.iter_mut().zip(&ctrl_ts) {
            if let Some(gt) = tape.grad(pt) {
                let gv = tape.read(&gt).map_err(|e| e.to_string())?;
                for (a, &b) in dst.iter_mut().zip(&gv) {
                    *a += b as f32;
                }
            }
        }
        for (dst, pt) in acc_query.iter_mut().zip(&query_ts) {
            if let Some(gt) = tape.grad(pt) {
                let gv = tape.read(&gt).map_err(|e| e.to_string())?;
                for (a, &b) in dst.iter_mut().zip(&gv) {
                    *a += b as f32;
                }
            }
        }
        tape.end_step().map_err(|e| e.to_string())?;
        in_accum += 1;

        let rows_done = i + 1;
        let mut stepped_gn: Option<f64> = None;
        if in_accum == accum || rows_done == train_rows.len() {
            // Rescale partial final accumulation batch cleanly
            if in_accum < accum {
                let fix = (accum as f32) / (in_accum as f32);
                for g in acc_ctrl.iter_mut().chain(acc_query.iter_mut()) {
                    for x in g.iter_mut() {
                        *x *= fix;
                    }
                }
            }
            let mut all_g: Vec<&mut [f32]> = acc_ctrl.iter_mut().chain(acc_query.iter_mut()).map(|v| v.as_mut_slice()).collect();
            let gn = clip_grad_norm(&mut all_g, cfg.max_grad_norm);
            stepped_gn = Some(gn);

            opt_step += 1;
            let lr_c = lr_at(opt_step, cfg.lr_ctrl, cfg.warmup_steps, cfg.total_steps);
            let lr_q = lr_at(opt_step, cfg.lr_query, cfg.warmup_steps, cfg.total_steps);

            let mut p_ctrl = read_param_f32(tape, &ctrl_ts).map_err(|e| e.to_string())?;
            let mut p_ctrl_refs: Vec<&mut [f32]> = p_ctrl.iter_mut().map(|v| v.as_mut_slice()).collect();
            let g_ctrl_refs: Vec<&[f32]> = acc_ctrl.iter().map(|v| v.as_slice()).collect();
            opt_ctrl.step(&mut p_ctrl_refs, &g_ctrl_refs, lr_c);
            write_param_f32(tape, &ctrl_ts, &p_ctrl).map_err(|e| e.to_string())?;

            let mut p_query = read_param_f32(tape, &query_ts).map_err(|e| e.to_string())?;
            let mut p_query_refs: Vec<&mut [f32]> = p_query.iter_mut().map(|v| v.as_mut_slice()).collect();
            let g_query_refs: Vec<&[f32]> = acc_query.iter().map(|v| v.as_slice()).collect();
            opt_query.step(&mut p_query_refs, &g_query_refs, lr_q);
            write_param_f32(tape, &query_ts, &p_query).map_err(|e| e.to_string())?;

            for g in acc_ctrl.iter_mut().chain(acc_query.iter_mut()) {
                g.fill(0.0);
            }
            in_accum = 0;
        }

        let log_line = serde_json::json!({
            "rows_done": rows_done,
            "row": r.row,
            "opt_step": opt_step,
            "opd": r.teacher_lp.is_some(),
            "loss_p2": l2,
            "loss_p3": l3,
            "lifted_p2": lift2,
            "lifted_p3": lift3,
            "grad_norm": stepped_gn,
        });
        writeln!(log_file, "{log_line}").map_err(|e| e.to_string())?;

        let at_ckpt = (cfg.checkpoint_every > 0 && rows_done.is_multiple_of(cfg.checkpoint_every)) || rows_done == train_rows.len();
        if at_ckpt {
            let rec = save_ckpt(rows_done, opt_step, tape)?;
            let at_halt = cfg.halt_every > 0 && rows_done.is_multiple_of(cfg.halt_every);
            let worse = rec.reads.ce_p2 > base_ce && rec.reads.ce_p3 > base_ce;
            checkpoints.push(rec.clone());
            if at_halt && worse {
                let msg = format!(
                    "HALT at row {rows_done}: val CE worse than save(0) (p2={:.4}, p3={:.4} > base={base_ce:.4})",
                    rec.reads.ce_p2, rec.reads.ce_p3
                );
                fs::write(out_dir.join("HALT"), &msg).map_err(|e| e.to_string())?;
                return Err(msg);
            }
        }
    }

    Ok(checkpoints)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cpu::CpuDevice;
    use crate::gpt_oss::body::synthetic_tiny;
    use crate::gpt_oss::config::GptOssConfig;

    #[test]
    fn gpt_oss_sit_controllers_only_opd_runs_accumulated_and_opens_gates() {
        let cfg_m = GptOssConfig::tiny();
        let mut tape = Tape::new(CpuDevice::<f32>::new());
        let body = synthetic_tiny(&cfg_m, 0, cfg_m.n_layers, &mut tape, 2026).unwrap();
        let ctrls = LoopCtrls::init_closed(&mut tape, 2, 4, 8, cfg_m.hidden, 77).unwrap();

        // 8 train rows (with teacher_lp > student_lp so OPD has clean positive advantage) + 2 val rows
        let mut all_rows = Vec::new();
        for r in 0..10usize {
            let ids: Vec<u32> = (0..8).map(|j| ((r * 7 + j * 5 + 3) % cfg_m.vocab) as u32).collect();
            all_rows.push(SitRow {
                row: r,
                id: format!("syn-{r}"),
                prompt_ids: Vec::new(),
                turn_ids: Vec::new(),
                ids,
                lo: 4,
                teacher_lp: Some(vec![-0.05; 4]), // confident teacher target for OPD
                weight: 1.0,
            });
        }
        let tmp = std::env::temp_dir().join(format!("incubator-gpt-oss-sit-{}", std::process::id()));
        let cache = tmp.join("cache");
        let out = tmp.join("run");
        let built = build_front_cache(&body, &mut tape, &all_rows, 2, &cache).unwrap();
        assert_eq!(built, 10);

        let scfg = SitConfig {
            start: 2,
            end: 4,
            gate_rank: 8,
            passes_max: 3,
            grad_accum: 4,
            lr_ctrl: 2e-2,
            lr_query: 2e-2,
            warmup_steps: 1,
            total_steps: 4,
            max_grad_norm: 1.0,
            p2_weight: 0.35,
            p3_weight: 0.65,
            lean_head_chunk: 4,
            checkpoint_every: 4,
            halt_every: 100,
            seed: 42,
            checkpoint_layers: true,
        };
        let cks = run_sit(&body, &ctrls, &mut tape, &all_rows[..8], &all_rows[8..], &cache, &out, &scfg).unwrap();
        assert_eq!(cks.len(), 3, "save(0), ckpt-4, ckpt-8");
        assert!((cks[0].reads.ce_p2 - cks[0].reads.ce_p1).abs() < 1e-5, "save(0) closed identity");
        let last = cks.last().unwrap();
        assert_eq!(last.opt_step, 2, "8 rows / grad_accum 4 = 2 AdamW steps");
        assert!(last.reads.gate_stats.iter().all(|g| g.gain_rms > 0.0 && g.forget_rms > 0.0), "gates opened off zero");
        assert!(Path::new(&last.sidecar_path).is_file());
        fs::remove_dir_all(&tmp).ok();
    }

    #[test]
    fn swap_harmony_effort_and_score_teacher_roundtrip() {
        let ids = vec![10, 30377, 289, 25, HARMONY_EFFORT_LOW, 279, 99, 100];
        let (swapped, hit) = swap_harmony_effort(&ids, 6, HARMONY_EFFORT_HIGH);
        assert!(hit);
        assert_eq!(swapped[4], HARMONY_EFFORT_HIGH);
        assert_eq!(swapped.len(), ids.len());
        // Never swaps inside the turn slice (>= lo)
        let (_, hit_turn) = swap_harmony_effort(&[1, 2, 30377, 289, 25, HARMONY_EFFORT_LOW], 2, HARMONY_EFFORT_HIGH);
        assert!(!hit_turn);

        // Score teacher logprobs on synthetic GPT-OSS and verify roundtrip into JSONL
        let cfg_m = GptOssConfig::tiny();
        let mut tape = Tape::new(CpuDevice::<f32>::new());
        let body = synthetic_tiny(&cfg_m, 0, cfg_m.n_layers, &mut tape, 99).unwrap();
        let rows = vec![SitRow {
            row: 0,
            id: "t0".into(),
            prompt_ids: vec![1, 2, 3, 4],
            turn_ids: vec![5, 6, 7],
            ids: Vec::new(),
            lo: 0,
            teacher_lp: None,
            weight: 1.0,
        }];
        let tmp = std::env::temp_dir().join(format!("incubator-gpt-oss-score-{}", std::process::id()));
        let cache = tmp.join("cache");
        let out_jsonl = tmp.join("scored.jsonl");
        build_front_cache(&body, &mut tape, &rows, 2, &cache).unwrap();
        let sum = score_teacher_logprobs(&body, &mut tape, &rows, 2, &cache, Some(&cache), &out_jsonl, 4).unwrap();
        assert_eq!((sum.rows, sum.tokens), (1, 3));
        assert!(sum.mean_lp_teacher < 0.0 && sum.mean_lp_teacher.is_finite());
        assert!((sum.mean_clamped_adv.unwrap()).abs() < 1e-6, "identical cache -> zero advantage");
        let reloaded = load_rows_jsonl(&out_jsonl).unwrap();
        assert_eq!(reloaded[0].teacher_lp.as_ref().unwrap().len(), 3);
        fs::remove_dir_all(&tmp).ok();
    }
}
