// SPDX-License-Identifier: Apache-2.0
//! Pure-Rust live generative Dual-Final board evaluator (`small-inkling-eval-gen`),
//! zero-re-prefill long-context shared-prefix switch benchmark (`small-inkling-bench-switch`),
//! and `serve-small` Inkling-2 backend wiring (`StandaloneInklingBackend`).
//!
//! Zero `unsafe`, zero PyTorch/Python, 100% Apache-2.0 clean-room composition over
//! `crate::small::inkling_dual` and `crate::small::serve`.

use std::collections::{BTreeMap, HashSet};
use std::fs::{self, File};
use std::io::{BufRead, BufReader};
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Instant;

use anyhow::{anyhow, bail, Context, Result};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::inkling2::body::Body;
use crate::inkling2::config::Config as InklingConfig;

use super::chord::{
    prompt_is_coding_or_tool, prompt_requests_thinking, AutoModeRouter, NanoModeSignals,
    SmallDecideHead,
};
use super::config::{FinalBranch, FinalMode};
use super::graph::{ChartPack, CriticSignals};
use super::inkling_dual::{
    estimate_inkling_cpu_gib, forward_inkling_prefix_kv, forward_inkling_tail_kv,
    load_inkling_dual_snapshot_from_dir, prefix_visits_template_with_quant,
    projected_kv_bytes_for_len, tail_visits_template_with_quant, InklingDualGenerator,
    InklingDualTailSnapshot, InklingGeneratorOptions, KvQuantMode, DEFAULT_PREFILL_CHUNK_SIZE,
};
use super::nano_bridge::SmallGenerator;
use super::serve::{
    ChatMessage, ChatTurnPlan, SmallBackend, SmallChatRequest, SmallChatTurnOutput,
    SmallDecideEval, SmallDecideRequest, SmallHealthInfo, SmallModeProbe,
};

static EVAL_ATOMIC_SEQ: AtomicU64 = AtomicU64::new(0);

fn atomic_write_text(path: &Path, content: &str) -> Result<()> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)
                .with_context(|| format!("create parent dir {}", parent.display()))?;
        }
    }
    let seq = EVAL_ATOMIC_SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp = path.with_extension(format!("tmp.{}.{seq}", std::process::id()));
    fs::write(&tmp, content.as_bytes()).with_context(|| format!("write {}", tmp.display()))?;
    fs::rename(&tmp, path)
        .with_context(|| format!("rename {} -> {}", tmp.display(), path.display()))?;
    Ok(())
}

/// Shared heuristic identifying strict JSON / schema-only asks so standalone and eval-gen
/// routing match `EmbeddedNanoBackend` without duplicating logic.
pub fn looks_like_direct_json_prompt(text: &str) -> bool {
    let low = text.to_ascii_lowercase();
    low.contains("strict json")
        || low.contains("raw json only")
        || low.contains("json only")
        || low.contains("valid json")
        || low.contains("emit strictly")
}

/// Auto-detect model architecture from `model_dir/config.json`.
pub fn detect_small_model_arch(model_dir: &Path) -> Result<String> {
    let cfg_path = model_dir.join("config.json");
    let raw = fs::read_to_string(&cfg_path)
        .with_context(|| format!("read {}", cfg_path.display()))?;
    let val: Value = serde_json::from_str(&raw)
        .with_context(|| format!("parse {}", cfg_path.display()))?;
    let text_cfg = val.get("text_config").unwrap_or(&val);

    let model_type = text_cfg
        .get("model_type")
        .or_else(|| val.get("model_type"))
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_ascii_lowercase();
    let arch_str = val
        .get("architectures")
        .and_then(Value::as_array)
        .and_then(|a| a.first())
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_ascii_lowercase();

    if model_type.contains("inkling")
        || arch_str.contains("inkling")
        || text_cfg.get("loop_layer_index_start").is_some()
        || text_cfg.get("n_layers_per_attn_res_block").is_some()
    {
        return Ok("inkling2".to_string());
    }
    if model_type.contains("gpt_oss") || arch_str.contains("gptoss") {
        return Ok("gpt_oss".to_string());
    }
    bail!(
        "detect_small_model_arch: unrecognized architecture in {} (model_type={model_type:?}, arch={arch_str:?})",
        cfg_path.display()
    )
}

/// Resolve requested `--arch` (`auto` | `inkling2`), validating `config.json` upfront.
pub fn resolve_small_arch(model_dir: &Path, requested: &str) -> Result<String> {
    let arch = match requested.trim().to_ascii_lowercase().as_str() {
        "" | "auto" => detect_small_model_arch(model_dir)?,
        "inkling2" | "inkling" | "inkling-2" => "inkling2".to_string(),
        other => bail!("unsupported --arch {other:?}; expected 'auto' or 'inkling2'"),
    };
    if arch != "inkling2" {
        bail!(
            "serve-small --small-model currently supports 'inkling2' architecture, detected {arch:?}"
        );
    }
    Ok(arch)
}

pub fn ensure_kv_decode_device(cmd: &str, device: &str) -> Result<&'static str> {
    match device.trim().to_ascii_lowercase().as_str() {
        "" | "auto" | "cpu" => Ok("cpu"),
        "vk" | "vulkan" | "metal" => bail!(
            "{cmd}: incremental autoregressive KV decode currently runs on --device cpu|auto (requested {device:?}; GPU decode kernels are not yet attached)"
        ),
        other => bail!("{cmd}: invalid --device {other:?}; expected auto, cpu, vk, or metal"),
    }
}

pub(crate) fn load_and_validate_inkling_cfg(
    tag: &str,
    model_dir: &Path,
    k_layers: usize,
) -> Result<InklingConfig> {
    let cfg_path = model_dir.join("config.json");
    let raw = fs::read_to_string(&cfg_path)
        .with_context(|| format!("read {}", cfg_path.display()))?;
    let cfg = InklingConfig::from_json(&raw)
        .map_err(|e| anyhow!("parse {}: {e}", cfg_path.display()))?;
    if !(1..=2).contains(&k_layers) || k_layers >= cfg.num_hidden_layers {
        bail!(
            "{tag}: --k-layers ({k_layers}) must be 1 or 2 and < num_hidden_layers ({})",
            cfg.num_hidden_layers
        );
    }
    let start_layer = cfg.num_hidden_layers - k_layers;
    if start_layer < cfg.loop_layer_index_end {
        bail!(
            "{tag}: start_layer ({start_layer}) < loop_layer_index_end ({})",
            cfg.loop_layer_index_end
        );
    }
    Ok(cfg)
}

pub(crate) fn preflight_inkling_eval_ram_with_extra(
    tag: &str,
    model_dir: &Path,
    k_layers: usize,
    extra_kv_gib: f64,
) -> Result<InklingConfig> {
    let cfg = load_and_validate_inkling_cfg(tag, model_dir, k_layers)?;
    let est_gib = estimate_inkling_cpu_gib(&cfg, k_layers, false) + extra_kv_gib.max(0.0);
    super::sit::preflight_memory_guard(tag, 0, 0, false, est_gib)?;
    Ok(cfg)
}

pub(crate) fn preflight_inkling_eval_ram(
    tag: &str,
    model_dir: &Path,
    k_layers: usize,
) -> Result<InklingConfig> {
    preflight_inkling_eval_ram_with_extra(tag, model_dir, k_layers, 0.0)
}

// ---------------------------------------------------------------------------
// A. Live Autoregressive Dual-Final Board Evaluator (`small-inkling-eval-gen`)
// ---------------------------------------------------------------------------

/// Mode routing policy for `small-inkling-eval-gen`.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EvalGenModePolicy {
    /// Route each row via `AutoModeRouter` (honouring per-row `explicit_mode` if present).
    #[default]
    Auto,
    /// Force Final 1 (`FinalBranch::Reasoning`) on every row.
    Reasoning,
    /// Force Final 2 (`FinalBranch::Deterministic`) on every row.
    Deterministic,
    /// Route each row to its board `expected_mode` (falling back to `AutoModeRouter` if absent).
    Expected,
}

impl EvalGenModePolicy {
    pub fn parse(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "" | "auto" => Ok(Self::Auto),
            "reasoning" | "r" | "1" | "final1" => Ok(Self::Reasoning),
            "deterministic" | "d" | "2" | "final2" => Ok(Self::Deterministic),
            "expected" | "oracle" => Ok(Self::Expected),
            other => bail!(
                "invalid --mode {other:?}; expected auto, reasoning, deterministic, or expected"
            ),
        }
    }

    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Reasoning => "reasoning",
            Self::Deterministic => "deterministic",
            Self::Expected => "expected",
        }
    }
}

/// Single prompt row loaded from a frozen eval board JSONL (e.g. `eval_dual_mode_200.jsonl`,
/// `eval_code_plan_120.jsonl`, or custom prompt JSONL).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct EvalGenBoardRow {
    pub id: String,
    #[serde(default)]
    pub category: Option<String>,
    pub prompt: String,
    #[serde(default)]
    pub system: Option<String>,
    #[serde(default)]
    pub explicit_mode: Option<String>,
    #[serde(default)]
    pub expected_mode: Option<String>,
    #[serde(default)]
    pub tool_required: Option<bool>,
}

/// Single output row emitted to JSONL — directly consumable by `the Python reference --responses`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct EvalGenOutputRow {
    pub id: String,
    pub category: String,
    pub mode_used: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub expected_mode: Option<String>,
    pub auto_routed: bool,
    pub route_reason: String,
    pub loop_passes: usize,
    pub thinking: String,
    pub response: String,
    pub raw_output: String,
    pub has_think_tag: bool,
    pub prompt_tokens: usize,
    pub gen_tokens: usize,
    pub elapsed_ms: f64,
}

/// Aggregate summary metrics for a `small-inkling-eval-gen` run.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct InklingEvalGenSummary {
    pub model_dir: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub dual_ckpt: Option<String>,
    pub device_used: String,
    pub kv_quant: String,
    pub mode_policy: String,
    pub k_layers: usize,
    pub loop_passes: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_tokens_reasoning: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_tokens_deterministic: Option<usize>,
    pub rows_evaluated: usize,
    pub reasoning_rows: usize,
    pub deterministic_rows: usize,
    pub expected_mode_total: usize,
    pub expected_mode_matched: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub expected_mode_accuracy: Option<f64>,
    pub final1_think_present: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub final1_think_rate: Option<f64>,
    pub final2_think_leaks: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub final2_think_leak_rate: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub branch_separation_ratio: Option<f64>,
    pub total_prompt_tokens: usize,
    pub total_gen_tokens: usize,
    pub total_elapsed_ms: f64,
    pub gen_tok_per_s: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub out_jsonl: Option<String>,
}

/// Load a board JSONL file into `Vec<EvalGenBoardRow>` (with optional `--limit`).
pub fn load_eval_gen_board(path: &Path, limit: Option<usize>) -> Result<Vec<EvalGenBoardRow>> {
    if limit == Some(0) {
        bail!("load_eval_gen_board: --limit must be >= 1 when specified");
    }
    let f = File::open(path).with_context(|| format!("open board {}", path.display()))?;
    let mut rows = Vec::new();
    let mut seen_ids: HashSet<String> = HashSet::new();
    for (idx, line) in BufReader::new(f).lines().enumerate() {
        let s = line.with_context(|| format!("read {}:{}", path.display(), idx + 1))?;
        let t = s.trim();
        if t.is_empty() {
            continue;
        }
        let row: EvalGenBoardRow = serde_json::from_str(t)
            .with_context(|| format!("parse {}:{}: invalid JSON row", path.display(), idx + 1))?;
        if row.id.trim().is_empty() {
            bail!("{}:{}: row has empty id", path.display(), idx + 1);
        }
        if !seen_ids.insert(row.id.clone()) {
            bail!("{}:{}: duplicate row id {:?}", path.display(), idx + 1, row.id);
        }
        if row.prompt.trim().is_empty() {
            bail!("{}:{}: row {:?} has empty prompt", path.display(), idx + 1, row.id);
        }
        rows.push(row);
        if let Some(lim) = limit {
            if rows.len() >= lim {
                break;
            }
        }
    }
    if rows.is_empty() {
        bail!("board {} contained 0 rows", path.display());
    }
    Ok(rows)
}

fn parse_final_mode_str(s: &str) -> Result<FinalMode> {
    match s.trim().to_ascii_lowercase().as_str() {
        "auto" => Ok(FinalMode::Auto),
        "reasoning" | "r" | "1" | "final1" => Ok(FinalMode::Reasoning),
        "deterministic" | "d" | "2" | "final2" => Ok(FinalMode::Deterministic),
        other => bail!("invalid explicit_mode/expected_mode {other:?}"),
    }
}

/// Run live autoregressive Dual-Final evaluation over `rows` through `InklingDualGenerator` + `AutoModeRouter`.
#[allow(clippy::too_many_arguments)]
pub fn run_inkling_eval_gen(
    gen: &InklingDualGenerator,
    router: &AutoModeRouter,
    rows: &[EvalGenBoardRow],
    mode_policy: EvalGenModePolicy,
    loop_passes_override: Option<usize>,
    max_tokens: usize,
    max_tokens_reasoning: Option<usize>,
    max_tokens_deterministic: Option<usize>,
    model_dir_label: &str,
    dual_ckpt_label: Option<&str>,
    device_used: &str,
    out_jsonl: Option<&Path>,
) -> Result<(Vec<EvalGenOutputRow>, InklingEvalGenSummary)> {
    if rows.is_empty() {
        bail!("run_inkling_eval_gen: rows must be non-empty");
    }
    if max_tokens == 0 || max_tokens > 4096 {
        bail!("run_inkling_eval_gen: max_tokens ({max_tokens}) must be in 1..=4096");
    }
    if let Some(mr) = max_tokens_reasoning {
        if mr == 0 || mr > 4096 {
            bail!("run_inkling_eval_gen: max_tokens_reasoning ({mr}) must be in 1..=4096");
        }
    }
    if let Some(md) = max_tokens_deterministic {
        if md == 0 || md > 4096 {
            bail!("run_inkling_eval_gen: max_tokens_deterministic ({md}) must be in 1..=4096");
        }
    }
    if let Some(lp) = loop_passes_override {
        if lp == 0 {
            bail!("run_inkling_eval_gen: override_loop_passes must be >= 1");
        }
    }
    router.validate()?;
    let effective_k = loop_passes_override
        .unwrap_or_else(|| gen.effective_loop_passes())
        .max(1);

    let t_all = Instant::now();
    let mut outputs = Vec::with_capacity(rows.len());
    let mut reasoning_rows = 0usize;
    let mut deterministic_rows = 0usize;
    let mut expected_total = 0usize;
    let mut expected_matched = 0usize;
    let mut final1_think_present = 0usize;
    let mut final2_think_leaks = 0usize;
    let mut total_prompt_tokens = 0usize;
    let mut total_gen_tokens = 0usize;

    for row in rows {
        let mut messages = Vec::new();
        if let Some(sys) = row.system.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
            messages.push(ChatMessage {
                role: "system".to_string(),
                content: sys.to_string(),
            });
        }
        messages.push(ChatMessage {
            role: "user".to_string(),
            content: row.prompt.clone(),
        });

        let explicit_mode = match mode_policy {
            EvalGenModePolicy::Reasoning => FinalMode::Reasoning,
            EvalGenModePolicy::Deterministic => FinalMode::Deterministic,
            EvalGenModePolicy::Expected => match row.expected_mode.as_deref() {
                Some(em) => parse_final_mode_str(em)
                    .with_context(|| format!("row {}: invalid expected_mode", row.id))?,
                None => FinalMode::Auto,
            },
            EvalGenModePolicy::Auto => match row.explicit_mode.as_deref() {
                Some(em) => parse_final_mode_str(em)
                    .with_context(|| format!("row {}: invalid explicit_mode", row.id))?,
                None => FinalMode::Auto,
            },
        };

        let tool_req = row.tool_required.unwrap_or(false);
        let mut req = SmallChatRequest {
            model: None,
            messages,
            explicit_mode,
            reasoning_effort: None,
            tool_required: tool_req,
            has_tool_context: tool_req,
            max_tokens: Some(max_tokens),
            temperature: Some(0.0),
        };
        let joined = req.joined_text();
        let signals = NanoModeSignals {
            direct_json_requested: looks_like_direct_json_prompt(&joined),
            explicit_think_requested: prompt_requests_thinking(&joined),
            coding_or_tool_intent: prompt_is_coding_or_tool(
                &joined,
                req.tool_required,
                req.has_tool_context,
            ),
            ..Default::default()
        };
        let dec = router.route_with_fixed_loop_passes(
            req.explicit_mode,
            req.reasoning_effort.as_deref(),
            &signals,
            Some(effective_k),
        )?;
        let row_max_tokens = match dec.branch {
            FinalBranch::Reasoning => max_tokens_reasoning.unwrap_or(max_tokens),
            FinalBranch::Deterministic => max_tokens_deterministic.unwrap_or(max_tokens),
        };
        req.max_tokens = Some(row_max_tokens);
        let plan = ChatTurnPlan {
            branch: dec.branch,
            loop_budget: effective_k,
            attempt: 0,
            auto_routed: dec.auto_routed,
            tool_required: req.tool_required,
        };

        let det = gen.generate_detailed_with_loop_passes(
            &req,
            &plan,
            loop_passes_override,
            false,
        )?;
        let loop_passes = det.loop_passes;
        let mode_used = dec.branch.as_str().to_string();
        match dec.branch {
            FinalBranch::Reasoning => {
                reasoning_rows += 1;
                if det.parsed.has_think_tag {
                    final1_think_present += 1;
                }
            }
            FinalBranch::Deterministic => {
                deterministic_rows += 1;
                if det.parsed.has_think_tag {
                    final2_think_leaks += 1;
                }
            }
        }
        if let Some(em) = row.expected_mode.as_deref() {
            expected_total += 1;
            if em.eq_ignore_ascii_case(&mode_used) {
                expected_matched += 1;
            }
        }
        total_prompt_tokens += det.turn.prompt_tokens;
        total_gen_tokens += det.turn.completion_tokens;

        outputs.push(EvalGenOutputRow {
            id: row.id.clone(),
            category: row.category.clone().unwrap_or_else(|| "general".to_string()),
            mode_used,
            expected_mode: row.expected_mode.clone(),
            auto_routed: dec.auto_routed,
            route_reason: dec.reason,
            loop_passes,
            thinking: det.parsed.thinking,
            response: det.parsed.response,
            raw_output: det.parsed.raw_output,
            has_think_tag: det.parsed.has_think_tag,
            prompt_tokens: det.turn.prompt_tokens,
            gen_tokens: det.turn.completion_tokens,
            elapsed_ms: det.total_ms,
        });
    }

    if let Some(out_path) = out_jsonl {
        let mut buf = String::new();
        for o in &outputs {
            buf.push_str(&serde_json::to_string(o)?);
            buf.push('\n');
        }
        atomic_write_text(out_path, &buf)?;
    }

    let total_elapsed_ms = t_all.elapsed().as_secs_f64() * 1000.0;
    let gen_tok_per_s = if total_elapsed_ms > 0.0 {
        (total_gen_tokens as f64) / (total_elapsed_ms / 1000.0)
    } else {
        0.0
    };
    let final1_think_rate = (reasoning_rows > 0).then(|| final1_think_present as f64 / reasoning_rows as f64);
    let final2_think_leak_rate =
        (deterministic_rows > 0).then(|| final2_think_leaks as f64 / deterministic_rows as f64);
    let branch_separation_ratio = match (final1_think_rate, final2_think_leak_rate) {
        (Some(r1), Some(r2)) => Some(r1 / r2.max(1e-9)),
        _ => None,
    };

    let summary = InklingEvalGenSummary {
        model_dir: model_dir_label.to_string(),
        dual_ckpt: dual_ckpt_label.map(str::to_string),
        device_used: device_used.to_string(),
        kv_quant: gen.kv_quant().as_str().to_string(),
        mode_policy: mode_policy.as_str().to_string(),
        k_layers: gen.k_layers(),
        loop_passes: effective_k,
        max_tokens_reasoning,
        max_tokens_deterministic,
        rows_evaluated: outputs.len(),
        reasoning_rows,
        deterministic_rows,
        expected_mode_total: expected_total,
        expected_mode_matched: expected_matched,
        expected_mode_accuracy: (expected_total > 0)
            .then(|| expected_matched as f64 / expected_total as f64),
        final1_think_present,
        final1_think_rate,
        final2_think_leaks,
        final2_think_leak_rate,
        branch_separation_ratio,
        total_prompt_tokens,
        total_gen_tokens,
        total_elapsed_ms,
        gen_tok_per_s,
        out_jsonl: out_jsonl.map(|p| p.display().to_string()),
    };

    Ok((outputs, summary))
}

/// CLI driver for `incubator small-inkling-eval-gen`.
#[allow(clippy::too_many_arguments)]
pub fn run_small_inkling_eval_gen_cli(
    model_dir: &Path,
    forms_json: Option<&Path>,
    form: Option<&str>,
    dual_ckpt: Option<&Path>,
    board: &Path,
    out_jsonl: &Path,
    mode_policy: EvalGenModePolicy,
    k_layers: usize,
    override_loop_passes: Option<usize>,
    max_tokens: usize,
    max_tokens_reasoning: Option<usize>,
    max_tokens_deterministic: Option<usize>,
    kv_quant: KvQuantMode,
    prefill_chunk_size: usize,
    device: &str,
    limit: Option<usize>,
) -> Result<InklingEvalGenSummary> {
    if prefill_chunk_size == 0 {
        bail!("small-inkling-eval-gen: --chunk-size must be >= 1");
    }
    if max_tokens == 0 || max_tokens > 4096 {
        bail!("small-inkling-eval-gen: --max-tokens ({max_tokens}) must be in 1..=4096");
    }
    if let Some(mr) = max_tokens_reasoning {
        if mr == 0 || mr > 4096 {
            bail!(
                "small-inkling-eval-gen: --max-tokens-reasoning ({mr}) must be in 1..=4096"
            );
        }
    }
    if let Some(md) = max_tokens_deterministic {
        if md == 0 || md > 4096 {
            bail!(
                "small-inkling-eval-gen: --max-tokens-deterministic ({md}) must be in 1..=4096"
            );
        }
    }
    if override_loop_passes == Some(0) {
        bail!("small-inkling-eval-gen: --override-loop-passes must be >= 1");
    }
    let device_used = ensure_kv_decode_device("small-inkling-eval-gen", device)?;
    let _cfg = preflight_inkling_eval_ram("small-inkling-eval-gen", model_dir, k_layers)?;
    let rows = load_eval_gen_board(board, limit)?;
    let gen = InklingDualGenerator::open_from_dir(
        model_dir,
        forms_json,
        form,
        dual_ckpt,
        k_layers,
        InklingGeneratorOptions {
            default_max_tokens: max_tokens,
            kv_quant,
            prefill_chunk_size,
            override_loop_passes,
        },
    )?;
    let router = AutoModeRouter::default().with_fixed_loop_passes(gen.effective_loop_passes());
    let dual_str = dual_ckpt.map(|p| p.display().to_string());
    let (_outs, summary) = run_inkling_eval_gen(
        &gen,
        &router,
        &rows,
        mode_policy,
        override_loop_passes,
        max_tokens,
        max_tokens_reasoning,
        max_tokens_deterministic,
        &model_dir.display().to_string(),
        dual_str.as_deref(),
        device_used,
        Some(out_jsonl),
    )?;
    Ok(summary)
}

// ---------------------------------------------------------------------------
// B. Zero-Re-Prefill Shared-Prefix Switch Benchmark (`small-inkling-bench-switch`)
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
pub struct SwitchBenchConfig {
    pub prefix_tokens: usize,
    pub gen_tokens: usize,
    pub loop_passes: usize,
    pub kv_quant: KvQuantMode,
    pub chunk_size: usize,
    pub verify_cold_parity: bool,
}

impl Default for SwitchBenchConfig {
    fn default() -> Self {
        Self {
            prefix_tokens: 1024,
            gen_tokens: 4,
            loop_passes: 3,
            kv_quant: KvQuantMode::Q8_0,
            chunk_size: DEFAULT_PREFILL_CHUNK_SIZE,
            verify_cold_parity: false,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SwitchBenchReport {
    pub device_used: String,
    pub kv_quant: String,
    pub k_layers: usize,
    pub start_layer: usize,
    pub loop_passes: usize,
    pub prefix_tokens: usize,
    pub chunk_size: usize,
    pub gen_tokens: usize,
    pub prefill_cold_ms: f64,
    pub switch_r_to_d_ms: f64,
    pub switch_d_to_r_ms: f64,
    pub prefill_tokens_recomputed_on_switch: usize,
    pub prefix_cache_misses: u64,
    pub prefix_cache_hits: u64,
    pub prefix_kv_bytes: usize,
    pub tail_kv_bytes: usize,
    pub projected_256k_global_kv_gb: f64,
    pub projected_256k_swa_kv_gb: f64,
    pub projected_512k_global_kv_gb: f64,
    pub projected_512k_swa_kv_gb: f64,
    pub reasoning_gen_ids: Vec<u32>,
    pub deterministic_gen_ids: Vec<u32>,
    pub branches_distinct: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cold_parity_max_diff: Option<f64>,
}

fn deterministic_prefix_ids(cfg: &InklingConfig, len: usize) -> Vec<u32> {
    let vocab = cfg.unpadded_vocab_size.max(4) as u32;
    let eos = cfg.eos_token_id.map(|e| e as u32);
    let mut ids = Vec::with_capacity(len);
    for i in 0..len {
        let mut tok = 1 + ((i as u32).wrapping_mul(17).wrapping_add(5)) % (vocab - 1);
        if eos == Some(tok) {
            tok = 1 + (tok % (vocab - 1));
        }
        ids.push(tok);
    }
    ids
}

fn cold_tail_logits(
    body: &Body,
    tails: &InklingDualTailSnapshot,
    prompt_ids: &[u32],
    branch: FinalBranch,
    loop_passes: usize,
    kv_quant: KvQuantMode,
    chunk_size: usize,
) -> Result<Vec<f32>> {
    let mut pv = prefix_visits_template_with_quant(body, tails.start_layer, loop_passes, kv_quant);
    let mut tv = tail_visits_template_with_quant(body, tails.start_layer, kv_quant);
    let tail = tails.tail_for(branch);
    let mut last_logits = Vec::new();
    let cs = chunk_size.max(1);
    let mut off = 0usize;
    while off < prompt_ids.len() {
        let end = (off + cs).min(prompt_ids.len());
        let chunk = &prompt_ids[off..end];
        let (ch, cb) =
            forward_inkling_prefix_kv(body, tails.start_layer, loop_passes, chunk, off, &mut pv)?;
        last_logits =
            forward_inkling_tail_kv(body, tail, &ch, &cb, chunk.len(), off, &mut tv)?;
        off = end;
    }
    Ok(last_logits)
}

/// Run the zero-re-prefill shared-prefix Final 1 <-> Final 2 switch benchmark on an owned
/// `(Body, InklingDualTailSnapshot)`, proving `prefill_tokens_recomputed_on_switch == 0`.
pub fn run_inkling_bench_switch(
    body: Body,
    tails: InklingDualTailSnapshot,
    cfg: &SwitchBenchConfig,
    device_used: &str,
) -> Result<SwitchBenchReport> {
    if cfg.prefix_tokens == 0 {
        bail!("run_inkling_bench_switch: prefix_tokens must be >= 1");
    }
    if cfg.gen_tokens == 0 {
        bail!("run_inkling_bench_switch: gen_tokens must be >= 1");
    }
    if cfg.loop_passes == 0 {
        bail!("run_inkling_bench_switch: loop_passes must be >= 1");
    }
    if cfg.chunk_size == 0 {
        bail!("run_inkling_bench_switch: chunk_size must be >= 1");
    }
    let chunk_size = cfg.chunk_size;
    let prompt_ids = deterministic_prefix_ids(&body.cfg, cfg.prefix_tokens);
    let model_cfg = body.cfg.clone();
    let k_layers = tails.k_layers;
    let start_layer = tails.start_layer;

    // Optional cold reference for Final 2 before moving `body`/`tails` into generator
    let cold_det_logits = if cfg.verify_cold_parity {
        Some(cold_tail_logits(
            &body,
            &tails,
            &prompt_ids,
            FinalBranch::Deterministic,
            cfg.loop_passes,
            cfg.kv_quant,
            chunk_size,
        )?)
    } else {
        None
    };

    let gen = InklingDualGenerator::spawn_with_options(
        body,
        tails,
        None,
        InklingGeneratorOptions {
            default_max_tokens: cfg.gen_tokens,
            kv_quant: cfg.kv_quant,
            prefill_chunk_size: chunk_size,
            ..InklingGeneratorOptions::default()
        },
    )?;

    // 1. Cold prefill on Final 1 (Reasoning) — populates shared prefix cache (miss #1)
    let turn_r1 = gen.generate_from_ids(
        prompt_ids.clone(),
        FinalBranch::Reasoning,
        cfg.loop_passes,
        cfg.gen_tokens,
        false,
    )?;
    if turn_r1.prefix_cache_hit || turn_r1.prefill_tokens_recomputed != cfg.prefix_tokens {
        bail!(
            "switch bench invariant violated on cold prefill: hit={} recomputed={} expected={}",
            turn_r1.prefix_cache_hit,
            turn_r1.prefill_tokens_recomputed,
            cfg.prefix_tokens
        );
    }

    // 2. Warm switch Final 1 -> Final 2 (Deterministic) — MUST reuse prefix with ZERO re-prefill
    let turn_d = gen.generate_from_ids(
        prompt_ids.clone(),
        FinalBranch::Deterministic,
        cfg.loop_passes,
        cfg.gen_tokens,
        cfg.verify_cold_parity,
    )?;
    if !turn_d.prefix_cache_hit || turn_d.prefill_tokens_recomputed != 0 {
        bail!(
            "switch bench invariant violated on Final 1 -> Final 2 switch: hit={} recomputed={}",
            turn_d.prefix_cache_hit,
            turn_d.prefill_tokens_recomputed
        );
    }

    // 3. Warm switch Final 2 -> Final 1 (Reasoning) — MUST reuse prefix with ZERO re-prefill
    let turn_r2 = gen.generate_from_ids(
        prompt_ids,
        FinalBranch::Reasoning,
        cfg.loop_passes,
        cfg.gen_tokens,
        false,
    )?;
    if !turn_r2.prefix_cache_hit || turn_r2.prefill_tokens_recomputed != 0 {
        bail!(
            "switch bench invariant violated on Final 2 -> Final 1 switch: hit={} recomputed={}",
            turn_r2.prefix_cache_hit,
            turn_r2.prefill_tokens_recomputed
        );
    }
    if turn_r1.generated_ids != turn_r2.generated_ids {
        bail!(
            "switch bench rollback invariant violated: Final 1 repeat emitted {:?} != initial {:?}",
            turn_r2.generated_ids,
            turn_r1.generated_ids
        );
    }

    let cold_parity_max_diff = match (cold_det_logits, turn_d.first_token_logits.as_ref()) {
        (Some(cold), Some(warm)) => {
            if cold.len() != warm.len() {
                bail!("cold parity len mismatch: {} != {}", cold.len(), warm.len());
            }
            let max_d = cold
                .iter()
                .zip(warm.iter())
                .fold(0.0f64, |m, (&a, &b)| m.max((a as f64 - b as f64).abs()));
            Some(max_d)
        }
        _ => None,
    };

    const GB: f64 = 1_000_000_000.0;
    let (g256, s256) =
        projected_kv_bytes_for_len(&model_cfg, start_layer, cfg.loop_passes, 262_144, cfg.kv_quant);
    let (g512, s512) =
        projected_kv_bytes_for_len(&model_cfg, start_layer, cfg.loop_passes, 524_288, cfg.kv_quant);

    let recomputed_on_switch =
        turn_d.prefill_tokens_recomputed + turn_r2.prefill_tokens_recomputed;
    let misses = gen.prefix_cache_misses();
    let hits = gen.prefix_cache_hits();
    if misses != 1 || hits != 2 || recomputed_on_switch != 0 {
        bail!(
            "switch bench cache counts wrong: misses={misses} hits={hits} recomputed={recomputed_on_switch}"
        );
    }

    Ok(SwitchBenchReport {
        device_used: device_used.to_string(),
        kv_quant: cfg.kv_quant.as_str().to_string(),
        k_layers,
        start_layer,
        loop_passes: cfg.loop_passes,
        prefix_tokens: cfg.prefix_tokens,
        chunk_size,
        gen_tokens: cfg.gen_tokens,
        prefill_cold_ms: turn_r1.prefill_or_switch_ms,
        switch_r_to_d_ms: turn_d.prefill_or_switch_ms,
        switch_d_to_r_ms: turn_r2.prefill_or_switch_ms,
        prefill_tokens_recomputed_on_switch: recomputed_on_switch,
        prefix_cache_misses: misses,
        prefix_cache_hits: hits,
        prefix_kv_bytes: turn_d.prefix_kv_bytes,
        tail_kv_bytes: turn_d.tail_kv_bytes,
        projected_256k_global_kv_gb: g256 as f64 / GB,
        projected_256k_swa_kv_gb: s256 as f64 / GB,
        projected_512k_global_kv_gb: g512 as f64 / GB,
        projected_512k_swa_kv_gb: s512 as f64 / GB,
        branches_distinct: turn_r1.generated_ids != turn_d.generated_ids,
        reasoning_gen_ids: turn_r1.generated_ids,
        deterministic_gen_ids: turn_d.generated_ids,
        cold_parity_max_diff,
    })
}

/// CLI driver for `incubator small-inkling-bench-switch`.
#[allow(clippy::too_many_arguments)]
pub fn run_small_inkling_bench_switch_cli(
    model_dir: &Path,
    forms_json: Option<&Path>,
    form: Option<&str>,
    dual_ckpt: Option<&Path>,
    k_layers: usize,
    bench_cfg: &SwitchBenchConfig,
    device: &str,
) -> Result<SwitchBenchReport> {
    if bench_cfg.chunk_size == 0 {
        bail!("small-inkling-bench-switch: --chunk-size must be >= 1");
    }
    if bench_cfg.prefix_tokens == 0 {
        bail!("small-inkling-bench-switch: --prefix-tokens must be >= 1");
    }
    if bench_cfg.gen_tokens == 0 || bench_cfg.gen_tokens > 4096 {
        bail!(
            "small-inkling-bench-switch: --gen-tokens ({}) must be in 1..=4096",
            bench_cfg.gen_tokens
        );
    }
    if bench_cfg.loop_passes == 0 {
        bail!("small-inkling-bench-switch: --loop-passes must be >= 1");
    }
    let device_used = ensure_kv_decode_device("small-inkling-bench-switch", device)?;
    let cfg = load_and_validate_inkling_cfg("small-inkling-bench-switch", model_dir, k_layers)?;
    let start_layer = cfg.num_hidden_layers - k_layers;
    let (g_bytes, s_bytes) = projected_kv_bytes_for_len(
        &cfg,
        start_layer,
        bench_cfg.loop_passes,
        bench_cfg.prefix_tokens,
        bench_cfg.kv_quant,
    );
    // Include projected KV footprint (global + bounded SWA ring + dual tail) in host RAM preflight.
    let kv_gib = (g_bytes.saturating_add(s_bytes)) as f64 / (1024.0 * 1024.0 * 1024.0);
    let _cfg = preflight_inkling_eval_ram_with_extra(
        "small-inkling-bench-switch",
        model_dir,
        k_layers,
        kv_gib,
    )?;
    let (body, tails, _tok) =
        load_inkling_dual_snapshot_from_dir(model_dir, forms_json, form, dual_ckpt, k_layers)?;
    run_inkling_bench_switch(body, tails, bench_cfg, device_used)
}

// ---------------------------------------------------------------------------
// C. `serve-small` Standalone Inkling-2 Backend & Generator Builder
// ---------------------------------------------------------------------------

/// Build a live `Arc<InklingDualGenerator>` for `serve-small --small-model <dir>`.
pub fn build_inkling_generator_for_serve(
    model_dir: &Path,
    arch: &str,
    dual_ckpt: Option<&Path>,
    k_layers: usize,
    kv_quant: KvQuantMode,
    default_max_tokens: usize,
    override_loop_passes: Option<usize>,
) -> Result<Arc<InklingDualGenerator>> {
    if default_max_tokens == 0 || default_max_tokens > 4096 {
        bail!(
            "serve-small: --default-max-tokens ({default_max_tokens}) must be in 1..=4096"
        );
    }
    if override_loop_passes == Some(0) {
        bail!("serve-small: --override-loop-passes must be >= 1");
    }
    let _resolved = resolve_small_arch(model_dir, arch)?;
    let _cfg = preflight_inkling_eval_ram("serve-small", model_dir, k_layers)?;
    let gen = InklingDualGenerator::open_from_dir(
        model_dir,
        None,
        None,
        dual_ckpt,
        k_layers,
        InklingGeneratorOptions {
            default_max_tokens,
            kv_quant,
            prefill_chunk_size: DEFAULT_PREFILL_CHUNK_SIZE,
            override_loop_passes,
        },
    )?;
    Ok(Arc::new(gen))
}

fn response_has_tool_shape(text: &str) -> bool {
    let trimmed = text.trim();
    trimmed.contains("\"tool\"")
        || trimmed.contains("tool_call")
        || trimmed.contains("\"name\"")
        || trimmed.starts_with('{')
}

/// Standalone `SmallBackend` for `serve-small --small-model <dir>` (without `--nano-bundle`),
/// routing `POST /v1/chat/completions` through `small-harmony-v1` graphs into `InklingDualGenerator`.
pub struct StandaloneInklingBackend {
    pub model: String,
    pub form: String,
    pub device_label: String,
    pub gen: Arc<InklingDualGenerator>,
    pub decide_heads: BTreeMap<String, SmallDecideHead>,
}

impl StandaloneInklingBackend {
    pub fn new(
        model: impl Into<String>,
        form: impl Into<String>,
        device_label: impl Into<String>,
        gen: Arc<InklingDualGenerator>,
    ) -> Self {
        Self {
            model: model.into(),
            form: form.into(),
            device_label: device_label.into(),
            gen,
            decide_heads: BTreeMap::new(),
        }
    }

    pub fn with_decide_heads(mut self, decide_heads: BTreeMap<String, SmallDecideHead>) -> Self {
        self.decide_heads = decide_heads;
        self
    }
}

impl SmallBackend for StandaloneInklingBackend {
    fn health_info(&self, pack: &ChartPack, _device_label: &str) -> SmallHealthInfo {
        let mut heads: Vec<String> = pack.switch.rows.iter().map(|r| r.head.clone()).collect();
        heads.sort();
        heads.dedup();
        SmallHealthInfo {
            model: self.model.clone(),
            form: self.form.clone(),
            dual_final: vec!["reasoning".into(), "deterministic".into()],
            graph_pack_version: pack.switch.version.clone(),
            nano_embedded: false,
            active_heads: heads,
            active_substrates: vec![
                "decide-switch".into(),
                "triggers".into(),
                "journal_facts".into(),
                "waking.graph".into(),
                "loop_dance.graph".into(),
                format!("inkling2_dual_kv:{}", self.gen.kv_quant().as_str()),
                format!("loop_passes:{}", self.gen.effective_loop_passes()),
            ],
            device: self.device_label.clone(),
        }
    }

    fn supports_chat_generation(&self) -> bool {
        true
    }

    fn fixed_loop_passes(&self) -> Option<usize> {
        Some(self.gen.effective_loop_passes())
    }

    fn eval_decide(&self, req: &SmallDecideRequest, pack: &ChartPack) -> Result<SmallDecideEval> {
        let Some(row) = pack.lookup_row(&req.use_name, &req.kind) else {
            return Ok(SmallDecideEval::default());
        };
        if row.is_held() {
            return Ok(SmallDecideEval::default());
        }
        let head = self
            .decide_heads
            .get(&req.use_name)
            .or_else(|| self.decide_heads.get(&row.head))
            .or_else(|| self.decide_heads.get("default"));
        let Some(head) = head else {
            return Ok(SmallDecideEval::default());
        };
        let Some(h) = self.gen.extract_decide_hidden(req)? else {
            return Ok(SmallDecideEval::default());
        };
        let (probs, _proj) = head.predict(&h)?;
        let verdict = probs
            .iter()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map(|(k, _)| k.clone());
        Ok(SmallDecideEval {
            head_probs: Some(probs),
            head_verdict: verdict,
            head_failed: false,
            chord_inputs: None,
        })
    }

    fn probe_mode(&self, req: &SmallChatRequest, pack: &ChartPack) -> Result<SmallModeProbe> {
        let text = req.joined_text();
        let jf = pack.triggers.extract_journal_facts(&text);
        Ok(SmallModeProbe {
            signals: NanoModeSignals {
                journal_facts: jf,
                direct_json_requested: looks_like_direct_json_prompt(&text),
                explicit_think_requested: prompt_requests_thinking(&text),
                coding_or_tool_intent: prompt_is_coding_or_tool(
                    &text,
                    req.tool_required,
                    req.has_tool_context,
                ),
                ..Default::default()
            },
            nano_sure: 0.0,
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
        let gen_out = self.gen.generate(req, plan, pack)?;
        let mut critic = CriticSignals::default();
        if gen_out.content.trim().is_empty() {
            critic.silent_stall = true;
        }
        if plan.tool_required && !response_has_tool_shape(&gen_out.content) {
            critic.tool_contract_tear = true;
        }
        Ok(SmallChatTurnOutput {
            content: gen_out.content,
            pass_deltas: gen_out.pass_deltas,
            critic_signals: critic,
            critic_tree_failed: false,
            chord_g: gen_out.chord_g,
            prompt_tokens: gen_out.prompt_tokens,
            completion_tokens: gen_out.completion_tokens,
        })
    }
}

// ---------------------------------------------------------------------------
// Unit & Loopback HTTP Integration Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use std::io::{Read, Write};
    use std::net::{SocketAddr, TcpStream};
    use std::time::Duration;

    use serde_json::json;
    use tokenizers::Tokenizer;

    use super::*;
    use crate::inkling2::held::Tensor as HeldTensor;
    use crate::nano::infer::engine::EngineOptions;
    use crate::nano::infer::serve::{DeviceChoice, ServeConfig};
    use crate::small::chord::{ChordGateConfig, SmallChord};
    use crate::small::inkling_dual::tests::{minimal_pack, synthetic_tiny_inkling};
    use crate::small::inkling_dual::{
        parse_inkling_raw_output, InklingSpecialTokens, InklingVisitKv,
    };
    use crate::small::nano_bridge::tests::write_tiny_nano_bundle;
    use crate::small::nano_bridge::EmbeddedNanoBackend;
    use crate::small::serve::spawn_small_server;

    fn tiny_cfg() -> InklingConfig {
        InklingConfig {
            vocab_size: 48,
            unpadded_vocab_size: 40,
            hidden_size: 16,
            num_hidden_layers: 6,
            num_attention_heads: 4,
            num_key_value_heads: 2,
            head_dim: 4,
            swa_num_attention_heads: 4,
            swa_num_key_value_heads: 2,
            swa_head_dim: 4,
            sliding_window_size: 8,
            d_rel: 4,
            rel_extent: 8,
            log_scaling_n_floor: 4,
            log_scaling_alpha: 0.1,
            sliding: vec![true, true, true, false, true, false],
            rms_norm_eps: 1e-6,
            conv_kernel_size: 2,
            moe_intermediate_size: 16,
            n_routed_experts: 4,
            num_experts_per_tok: 2,
            route_scale: 1.0,
            qk_l2_clip_threshold: 10.0,
            rel_l2_clip_threshold: 10.0,
            n_layers_per_attn_res_block: 2,
            mlp_gate_softcap: 15.0,
            mlp_up_softcap: 15.0,
            final_logit_softcapping: 30.0,
            loop_layer_index_start: 1,
            loop_layer_index_end: 4,
            loop_num_passes: 2,
            loop_gate_rank: 4,
            eos_token_id: Some(7),
        }
    }

    fn tiny_inkling_tokenizer() -> Tokenizer {
        let j = json!({
            "version": "1.0",
            "model": {
                "type": "WordLevel",
                "vocab": {
                    "<unk>": 0,
                    "<|message_system|>": 1,
                    "<|message_user|>": 2,
                    "<|message_model|>": 3,
                    "<|end_message|>": 4,
                    "<|content_thinking|>": 5,
                    "<|content_text|>": 6,
                    "<|content_model_end_sampling|>": 7,
                    "Thinking": 8,
                    "effort": 9,
                    "level:": 10,
                    "0.7": 11,
                    "What": 12,
                    "is": 13,
                    "2+2?": 14,
                    "Think": 15,
                    "step": 16,
                    "by": 17,
                    "step:": 18,
                    "4": 19,
                    "201": 20,
                    "ok": 21,
                    "Tools:": 22,
                    "read_file": 23
                },
                "unk_token": "<unk>"
            },
            "pre_tokenizer": { "type": "Whitespace" }
        });
        Tokenizer::from_bytes(j.to_string().as_bytes()).unwrap()
    }

    fn http_req(addr: SocketAddr, req_raw: &str) -> (u16, Value) {
        let mut s = TcpStream::connect_timeout(&addr, Duration::from_secs(2)).unwrap();
        s.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
        s.write_all(req_raw.as_bytes()).unwrap();
        let mut buf = Vec::new();
        s.read_to_end(&mut buf).unwrap();
        let txt = String::from_utf8(buf).unwrap();
        let (head, body) = txt.split_once("\r\n\r\n").unwrap();
        let status: u16 = head
            .lines()
            .next()
            .unwrap()
            .split_whitespace()
            .nth(1)
            .unwrap()
            .parse()
            .unwrap();
        (status, serde_json::from_str(body).unwrap())
    }

    fn http_post_json(addr: SocketAddr, path: &str, body: &str) -> (u16, Value) {
        let raw = format!(
            "POST {path} HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
            body.len()
        );
        http_req(addr, &raw)
    }

    fn http_get(addr: SocketAddr, path: &str) -> (u16, Value) {
        let raw = format!("GET {path} HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n");
        http_req(addr, &raw)
    }

    #[test]
    fn kv_quant_f32_q8_tq4_and_swa_ring_buffer_parity_and_bounded_bytes() {
        let cfg = tiny_cfg();
        let body = synthetic_tiny_inkling(&cfg, 901);
        let tails = InklingDualTailSnapshot::from_body(&body, 2).unwrap();
        // Exceed sliding_window_size (8) cleanly: 20 tokens across 2 chunks (12 + 8)
        let ids: Vec<u32> = (0..20).map(|i| 1 + ((i * 5 + 3) % 35) as u32).collect();

        // 1. Reference full walk::<f32>
        let mut ref_body = body.clone();
        ref_body.cfg.loop_num_passes = 2;
        let walk = ref_body.walk::<f32>(&ids, None).unwrap();
        let full_logits = ref_body.logits(&walk.hidden, walk.t);
        let v = cfg.unpadded_vocab_size;
        let ref_last = &full_logits[(ids.len() - 1) * v..ids.len() * v];

        // 2. Chunked F32 incremental KV with bounded SWA ring (12 > W=8!) MUST match bit-exact
        let f32_last = cold_tail_logits(
            &body,
            &tails,
            &ids,
            FinalBranch::Reasoning,
            2,
            KvQuantMode::F32,
            12,
        )
        .unwrap();
        let max_f32 = ref_last
            .iter()
            .zip(f32_last.iter())
            .fold(0.0f32, |m, (&a, &b)| m.max((a - b).abs()));
        assert!(
            max_f32 < 1e-4,
            "F32 bounded SWA ring + chunked KV diverged from Body::walk: max_diff={max_f32}"
        );

        // 3. Q8_0 and Tq4 produce tight finite approximations
        let q8_last = cold_tail_logits(
            &body,
            &tails,
            &ids,
            FinalBranch::Reasoning,
            2,
            KvQuantMode::Q8_0,
            12,
        )
        .unwrap();
        let tq4_last = cold_tail_logits(
            &body,
            &tails,
            &ids,
            FinalBranch::Reasoning,
            2,
            KvQuantMode::Tq4,
            12,
        )
        .unwrap();
        assert!(q8_last.iter().all(|x| x.is_finite()));
        assert!(tq4_last.iter().all(|x| x.is_finite()));
        let max_q8 = ref_last
            .iter()
            .zip(q8_last.iter())
            .fold(0.0f32, |m, (&a, &b)| m.max((a - b).abs()));
        assert!(max_q8 < 0.05, "Q8_0 logit error too large: {max_q8}");

        // 4. Direct SWA ring & 512K global KV footprint verification (constant F32 SWA, compressed block-32 Q8_0/Tq4 global)
        let mut swa_v = InklingVisitKv::new_with_quant(&cfg, 0, KvQuantMode::Q8_0);
        let kvw = swa_v.nkv * swa_v.hd;
        let sample = vec![0.25f32; kvw];
        let init_swa_bytes = swa_v.kv_bytes();
        // SWA ring stays exact F32 regardless of global kv_quant
        assert_eq!(
            init_swa_bytes,
            2 * cfg.sliding_window_size * cfg.swa_num_key_value_heads * cfg.swa_head_dim * 4
        );
        for _ in 0..64 {
            swa_v.push_token(&sample, &sample);
        }
        assert_eq!(swa_v.len, 64);
        assert_eq!(
            swa_v.kv_bytes(),
            init_swa_bytes,
            "SWA ring buffer must stay O(W) constant bytes regardless of sequence length"
        );

        // Verify projected 512K global KV for 24L (4 global layers, nkv=8, hd=128) compresses cleanly
        let mut cfg_24l = tiny_cfg();
        cfg_24l.num_hidden_layers = 24;
        cfg_24l.num_key_value_heads = 8;
        cfg_24l.head_dim = 128;
        cfg_24l.swa_num_key_value_heads = 8;
        cfg_24l.swa_head_dim = 128;
        cfg_24l.sliding_window_size = 1024;
        cfg_24l.loop_layer_index_start = 6;
        cfg_24l.loop_layer_index_end = 18;
        cfg_24l.sliding = (0..24).map(|i| (i + 1) % 6 != 0).collect(); // 4 global layers: 5, 11, 17, 23
        let (g_q8, s_q8) = projected_kv_bytes_for_len(&cfg_24l, 22, 3, 524_288, KvQuantMode::Q8_0);
        let (g_tq4, s_tq4) = projected_kv_bytes_for_len(&cfg_24l, 22, 3, 524_288, KvQuantMode::Tq4);
        let (g_f32, s_f32) = projected_kv_bytes_for_len(&cfg_24l, 22, 3, 524_288, KvQuantMode::F32);
        assert!(g_q8 < g_f32 / 3, "block-32 Q8_0 must compress global KV > 3x");
        assert!(g_tq4 < g_q8, "Tq4 must compress global KV below Q8_0");
        assert_eq!(s_q8, s_f32, "SWA ring stays exact F32 under Q8_0");
        assert_eq!(s_tq4, s_f32, "SWA ring stays exact F32 under Tq4");
    }

    #[test]
    fn kv_quant_q8_and_tq4_match_f32_multihead_hd128_outliers_and_multistep_decode() {
        // 1. Direct block-32 Q8_0 outlier isolation at hd=128 (Global layer, nkv=4):
        //    An extreme 20.0 Zero-RoPE key outlier in block 0 (d=0) MUST NOT crush precision
        //    on blocks 1..3 (d=32..128) — impossible under coarse per-head (128-dim) scaling!
        let mut cfg = InklingConfig {
            vocab_size: 48,
            unpadded_vocab_size: 40,
            hidden_size: 32,
            num_hidden_layers: 6,
            num_attention_heads: 8,
            num_key_value_heads: 4,
            head_dim: 128,
            swa_num_attention_heads: 8,
            swa_num_key_value_heads: 4,
            swa_head_dim: 128,
            sliding_window_size: 10,
            d_rel: 8,
            rel_extent: 10,
            log_scaling_n_floor: 8,
            log_scaling_alpha: 0.1,
            sliding: vec![true, true, true, false, true, false],
            rms_norm_eps: 1e-6,
            conv_kernel_size: 2,
            moe_intermediate_size: 32,
            n_routed_experts: 4,
            num_experts_per_tok: 2,
            route_scale: 1.0,
            qk_l2_clip_threshold: 22.627416997969522,
            rel_l2_clip_threshold: 8.0,
            n_layers_per_attn_res_block: 2,
            mlp_gate_softcap: 4.0,
            mlp_up_softcap: 25.0,
            final_logit_softcapping: 30.0,
            loop_layer_index_start: 1,
            loop_layer_index_end: 4,
            loop_num_passes: 3,
            loop_gate_rank: 4,
            eos_token_id: None,
        };
        let mut kv_f32 = InklingVisitKv::new_with_quant(&cfg, 3, KvQuantMode::F32);
        let mut kv_q8 = InklingVisitKv::new_with_quant(&cfg, 3, KvQuantMode::Q8_0);
        let kvw = cfg.num_key_value_heads * cfg.head_dim;
        let mut k_vec = vec![0.0f32; kvw];
        for kh in 0..cfg.num_key_value_heads {
            k_vec[kh * 128] = 20.0 * if kh % 2 == 0 { 1.0 } else { -1.0 }; // extreme block-0 outlier
            for d in 1..128 {
                k_vec[kh * 128 + d] = 0.05 * ((d as f32 * 0.37 + kh as f32).sin());
            }
        }
        kv_f32.push_token(&k_vec, &k_vec);
        kv_q8.push_token(&k_vec, &k_vec);

        // Query active ONLY on blocks 1..3 (d=32..128): under old per-head Q8_0 (scale=20/127=0.157),
        // every channel |v| <= 0.05 quantized to 0i8 (100% signal loss!). Under block-32 Q8_0, error < 2e-3!
        for kh in 0..cfg.num_key_value_heads {
            let mut q_hi = vec![0.0f32; 128];
            for d in 32..128 {
                q_hi[d] = if k_vec[kh * 128 + d] >= 0.0 { 1.0 } else { -1.0 };
            }
            let ref_dot = kv_f32.dot_k(0, kh, &q_hi);
            let q8_dot = kv_q8.dot_k(0, kh, &q_hi);
            assert!(
                ref_dot > 1.0,
                "test query should have strong signal on blocks 1..3, got {ref_dot}"
            );
            let err = (ref_dot - q8_dot).abs();
            assert!(
                err < 2e-3,
                "block-32 Q8_0 failed outlier isolation on head {kh}: ref={ref_dot} q8={q8_dot} err={err}"
            );
        }

        // 2. Full multi-head (nh=8, nkv=4, hd=128), multi-layer (6L, K=3 = 12 visits, SWA + Global)
        //    prefill + 6-step autoregressive decode parity: F32 vs Q8_0 vs Tq4 with injected key outliers!
        let mut body = synthetic_tiny_inkling(&cfg, 1280);
        // Inject realistic strong key outlier row on global layers so K approaches qk_l2_clip_threshold
        for il in [3usize, 5] {
            let wk = body.layers[il].attn.wk.to_f32();
            let mut wk_out = wk;
            let h = cfg.hidden_size;
            for kh in 0..cfg.num_key_value_heads {
                let row = kh * cfg.head_dim;
                for c in 0..h {
                    wk_out[row * h + c] *= 30.0;
                }
            }
            let shape = body.layers[il].attn.wk.shape.clone();
            body.layers[il].attn.wk = Arc::new(HeldTensor::f32(shape, wk_out));
        }
        let tails = InklingDualTailSnapshot::from_body(&body, 2).unwrap();
        let prompt_ids: Vec<u32> = (0..16).map(|i| 1 + ((i * 7 + 5) % 35) as u32).collect();

        // Reference F32 walk parity on prefill
        cfg.loop_num_passes = 3;
        let walk = body.walk::<f32>(&prompt_ids, None).unwrap();
        let walk_logits = body.logits(&walk.hidden, walk.t);
        let v = cfg.unpadded_vocab_size;
        let walk_last = &walk_logits[(prompt_ids.len() - 1) * v..prompt_ids.len() * v];

        let run_mode = |mode: KvQuantMode| {
            let gen = InklingDualGenerator::spawn_with_options(
                body.clone(),
                tails.clone(),
                None,
                InklingGeneratorOptions {
                    default_max_tokens: 6,
                    kv_quant: mode,
                    prefill_chunk_size: 8, // 16 tokens = 2 chunks > SWA window 10
                    override_loop_passes: None,
                },
            )
            .unwrap();
            gen.generate_from_ids(prompt_ids.clone(), FinalBranch::Reasoning, 3, 6, true)
                .unwrap()
        };

        let t_f32 = run_mode(KvQuantMode::F32);
        let t_q8 = run_mode(KvQuantMode::Q8_0);
        let t_tq4 = run_mode(KvQuantMode::Tq4);

        let f32_l = t_f32.first_token_logits.as_ref().unwrap();
        let q8_l = t_q8.first_token_logits.as_ref().unwrap();
        let tq4_l = t_tq4.first_token_logits.as_ref().unwrap();

        let max_walk_f32 = walk_last
            .iter()
            .zip(f32_l.iter())
            .fold(0.0f32, |m, (&a, &b)| m.max((a - b).abs()));
        assert!(max_walk_f32 < 1e-4, "F32 prefill vs Body::walk diverged: {max_walk_f32}");

        let max_q8_f32 = f32_l
            .iter()
            .zip(q8_l.iter())
            .fold(0.0f32, |m, (&a, &b)| m.max((a - b).abs()));
        let max_tq4_f32 = f32_l
            .iter()
            .zip(tq4_l.iter())
            .fold(0.0f32, |m, (&a, &b)| m.max((a - b).abs()));
        assert!(
            max_q8_f32 < 0.02,
            "block-32 Q8_0 + F32 SWA diverged too far from F32 at hd=128 with key outliers: max_diff={max_q8_f32}"
        );
        assert!(
            tq4_l.iter().all(|x| x.is_finite()) && max_tq4_f32 < 0.35,
            "Tq4 + F32 SWA diverged too far from F32 at hd=128: max_diff={max_tq4_f32}"
        );
        assert_eq!(
            t_q8.generated_ids, t_f32.generated_ids,
            "6-step autoregressive decode under Q8_0 must match F32 top-1 token sequence: q8={:?} f32={:?}",
            t_q8.generated_ids, t_f32.generated_ids
        );
    }

    #[test]
    fn inkling_eval_gen_routes_auto_emits_grader_jsonl_and_tracks_think_leaks() {
        let tok = tiny_inkling_tokenizer();
        let st = InklingSpecialTokens::from_tokenizer(&tok).unwrap();

        // 1. Verify exact `parse_inkling_raw_output` normalization for Final 1 and clean Final 2
        let p_r = parse_inkling_raw_output(
            "<|content_thinking|>step 1 check<|end_message|><|message_model|><|content_text|>4<|end_message|><|content_model_end_sampling|>",
            &[st.content_thinking, 19, st.model_end_sampling],
            Some(&st),
        );
        assert!(p_r.has_think_tag);
        assert_eq!(p_r.thinking, "step 1 check");
        assert_eq!(p_r.answer, "4");
        assert_eq!(p_r.response, "<think>\nstep 1 check\n</think>\n4");

        let p_d = parse_inkling_raw_output(
            "<|content_text|>201<|end_message|><|content_model_end_sampling|>",
            &[st.content_text, 20, st.model_end_sampling],
            Some(&st),
        );
        assert!(!p_d.has_think_tag);
        assert_eq!(p_d.thinking, "");
        assert_eq!(p_d.response, "201");

        // 2. End-to-end `run_inkling_eval_gen` with diverged Dual-Final tails
        let cfg = tiny_cfg();
        let mut body = synthetic_tiny_inkling(&cfg, 303);
        let h = cfg.hidden_size;
        let v = cfg.unpadded_vocab_size;
        let mut lm = vec![0.0f32; v * h];
        for i in 0..h {
            lm[st.content_thinking as usize * h + i] = 4.0;
            lm[20 * h + i] = -4.0;
        }
        body.lm_head = Arc::new(HeldTensor::f32(vec![v, h], lm));

        let mut tails = InklingDualTailSnapshot::from_body(&body, 2).unwrap();
        tails.reasoning.norm = Arc::new(HeldTensor::f32(vec![h], vec![3.0; h]));
        tails.deterministic.norm = Arc::new(HeldTensor::f32(vec![h], vec![-3.0; h]));

        let gen = InklingDualGenerator::spawn_with_options(
            body,
            tails,
            Some(tok),
            InklingGeneratorOptions {
                default_max_tokens: 2,
                kv_quant: KvQuantMode::F32,
                prefill_chunk_size: 16,
                ..InklingGeneratorOptions::default()
            },
        )
        .unwrap();

        let rows = vec![
            EvalGenBoardRow {
                id: "dm_qa_01".into(),
                category: Some("direct_qa".into()),
                prompt: "What is 2+2?".into(),
                system: None,
                explicit_mode: None,
                expected_mode: Some("deterministic".into()),
                tool_required: None,
            },
            EvalGenBoardRow {
                id: "dm_adv_01".into(),
                category: Some("explicit_reasoning_ask".into()),
                prompt: "Think step by step: What is 2+2?".into(),
                system: None,
                explicit_mode: None,
                expected_mode: Some("reasoning".into()),
                tool_required: None,
            },
            EvalGenBoardRow {
                id: "dm_tool_01".into(),
                category: Some("direct_tool".into()),
                prompt: "Tools: read_file".into(),
                system: None,
                explicit_mode: None,
                expected_mode: Some("reasoning".into()),
                tool_required: None,
            },
        ];

        let out_path = std::env::temp_dir().join(format!(
            "inkling-eval-gen-{}-{}.jsonl",
            std::process::id(),
            EVAL_ATOMIC_SEQ.fetch_add(1, Ordering::Relaxed)
        ));
        let router = AutoModeRouter::default();
        let (outs, summary) = run_inkling_eval_gen(
            &gen,
            &router,
            &rows,
            EvalGenModePolicy::Auto,
            Some(2),
            2,
            None,
            None,
            "synthetic",
            None,
            "cpu",
            Some(&out_path),
        )
        .unwrap();

        assert_eq!(outs.len(), 3);
        assert_eq!(outs[0].mode_used, "deterministic");
        assert_eq!(outs[1].mode_used, "reasoning");
        assert_eq!(outs[2].mode_used, "reasoning");
        assert_eq!(summary.expected_mode_matched, 3);
        assert_eq!(summary.expected_mode_total, 3);
        assert_eq!(summary.expected_mode_accuracy, Some(1.0));
        assert_eq!(summary.rows_evaluated, 3);

        // Verify JSONL file written atomically and carries all board-grader keys
        let txt = fs::read_to_string(&out_path).unwrap();
        let _ = fs::remove_file(&out_path);
        let parsed_lines: Vec<Value> = txt
            .lines()
            .map(|l| serde_json::from_str(l).unwrap())
            .collect();
        assert_eq!(parsed_lines.len(), 3);
        for pl in &parsed_lines {
            assert!(pl.get("id").and_then(Value::as_str).is_some());
            assert!(pl.get("response").and_then(Value::as_str).is_some());
            assert!(pl.get("mode_used").and_then(Value::as_str).is_some());
            assert!(pl.get("has_think_tag").and_then(Value::as_bool).is_some());
            assert!(pl.get("gen_tokens").and_then(Value::as_u64).is_some());
        }
    }

    #[test]
    fn inkling_bench_switch_proves_zero_reprefill_and_cold_parity() {
        let cfg = tiny_cfg();
        let body = synthetic_tiny_inkling(&cfg, 404);
        let mut tails = InklingDualTailSnapshot::from_body(&body, 2).unwrap();
        let det_n: Vec<f32> = (0..cfg.hidden_size)
            .map(|i| if i % 2 == 0 { -2.5 } else { 2.5 })
            .collect();
        tails.deterministic.norm = Arc::new(HeldTensor::f32(vec![cfg.hidden_size], det_n));

        // Chunked prefill across multiple chunks (prefix_tokens=20 > chunk_size=8 AND > SWA window=8!)
        for kvq in [KvQuantMode::F32, KvQuantMode::Q8_0, KvQuantMode::Tq4] {
            let bench_cfg = SwitchBenchConfig {
                prefix_tokens: 20,
                gen_tokens: 3,
                loop_passes: 2,
                kv_quant: kvq,
                chunk_size: 8,
                verify_cold_parity: true,
            };
            let rep =
                run_inkling_bench_switch(body.clone(), tails.clone(), &bench_cfg, "cpu").unwrap();
            assert_eq!(rep.prefill_tokens_recomputed_on_switch, 0);
            assert_eq!(rep.prefix_cache_misses, 1);
            assert_eq!(rep.prefix_cache_hits, 2);
            assert!(rep.branches_distinct);
            assert!(rep.prefix_kv_bytes > 0);
            let diff = rep.cold_parity_max_diff.unwrap();
            assert!(
                diff < 1e-4,
                "warm switch vs cold prefill parity failed for {:?}: diff={diff}",
                kvq
            );
        }
    }

    #[test]
    fn serve_small_inkling2_standalone_and_chord_http_loopback() {
        let cfg = tiny_cfg();
        let body = synthetic_tiny_inkling(&cfg, 505);
        let mut tails = InklingDualTailSnapshot::from_body(&body, 2).unwrap();
        let det_n: Vec<f32> = (0..cfg.hidden_size)
            .map(|i| if i % 2 == 0 { -2.5 } else { 2.5 })
            .collect();
        tails.deterministic.norm = Arc::new(HeldTensor::f32(vec![cfg.hidden_size], det_n));

        // 1. Standalone form=small (`StandaloneInklingBackend` without Nano bundle)
        let gen = Arc::new(
            InklingDualGenerator::spawn_with_options(
                body.clone(),
                tails.clone(),
                None,
                InklingGeneratorOptions {
                    default_max_tokens: 3,
                    kv_quant: KvQuantMode::Q8_0,
                    prefill_chunk_size: 16,
                    ..InklingGeneratorOptions::default()
                },
            )
            .unwrap(),
        );
        let pack = minimal_pack();
        // Set a deliberately stale fixed_loop_passes=Some(1) on chord.mode_router to prove
        // `serve.rs` prioritizes the mounted backend's actual executed K (`backend.fixed_loop_passes()`).
        let mut chord = SmallChord::zero_init(ChordGateConfig::default(), 8, &[]).unwrap();
        chord.mode_router.fixed_loop_passes = Some(1);
        let backend = Arc::new(StandaloneInklingBackend::new(
            "small-inkling2-test",
            "small",
            "cpu",
            Arc::clone(&gen),
        ));
        let srv = spawn_small_server(
            pack.clone(),
            chord.clone(),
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

        let (ch, hbody) = http_get(addr, "/health");
        assert_eq!(ch, 200);
        assert_eq!(hbody["form"], "small");
        assert_eq!(hbody["nano_embedded"], false);
        let expected_lp_tag = format!("loop_passes:{}", cfg.loop_num_passes);
        assert!(
            hbody["active_substrates"]
                .as_array()
                .unwrap()
                .iter()
                .any(|s| s.as_str() == Some(expected_lp_tag.as_str())),
            "standalone /health missing {expected_lp_tag}: {:?}",
            hbody["active_substrates"]
        );

        let (c1, r1) = http_post_json(
            addr,
            "/v1/chat/completions",
            r#"{"messages":[{"role":"user","content":"same prompt"}],"explicit_mode":"auto","max_tokens":3}"#,
        );
        assert_eq!(c1, 200);
        assert_eq!(r1["final_branch"], "deterministic");
        assert_eq!(r1["loop_passes_used"], cfg.loop_num_passes);
        assert_eq!(gen.prefix_cache_misses(), 1);
        assert_eq!(gen.prefix_cache_hits(), 0);

        // Switch same prompt to reasoning (explicit_mode="reasoning") -> pinned same native K -> cache hit, 0 re-prefill!
        let (c2, r2) = http_post_json(
            addr,
            "/v1/chat/completions",
            r#"{"messages":[{"role":"user","content":"same prompt"}],"explicit_mode":"reasoning","max_tokens":3}"#,
        );
        assert_eq!(c2, 200);
        assert_eq!(r2["final_branch"], "reasoning");
        assert_eq!(r2["loop_passes_used"], cfg.loop_num_passes);
        assert_eq!(gen.prefix_cache_misses(), 1);
        assert_eq!(gen.prefix_cache_hits(), 1);
        assert_ne!(
            r1["choices"][0]["message"]["content"],
            r2["choices"][0]["message"]["content"]
        );
        drop(srv);

        // 2. Chord form=chord (`EmbeddedNanoBackend` + `InklingDualGenerator` live on HTTP!)
        let bdir = std::env::temp_dir().join(format!(
            "inkling-chord-nano-{}-{}",
            std::process::id(),
            EVAL_ATOMIC_SEQ.fetch_add(1, Ordering::Relaxed)
        ));
        write_tiny_nano_bundle(&bdir);
        let gen2 = Arc::new(InklingDualGenerator::spawn(body, tails, None, 3).unwrap());
        let chord_backend = Arc::new(
            EmbeddedNanoBackend::open_device(
                &bdir,
                DeviceChoice::Cpu,
                None,
                EngineOptions::default(),
                Some("small-chord-test".into()),
                "chord",
                Some(Arc::clone(&gen2) as Arc<dyn SmallGenerator>),
            )
            .unwrap(),
        );
        let srv2 = spawn_small_server(
            pack,
            chord,
            chord_backend,
            ServeConfig {
                host: "127.0.0.1".into(),
                port: 0,
                device_label: "nano:cpu+small:cpu".into(),
                max_body_bytes: 65536,
                max_queue: 8,
                timeout_ms: 5000,
            },
        )
        .unwrap();
        let addr2 = srv2.addr();
        let (ch2, h2) = http_get(addr2, "/health");
        assert_eq!(ch2, 200);
        assert_eq!(h2["form"], "chord");
        assert_eq!(h2["nano_embedded"], true);
        assert!(
            h2["active_substrates"]
                .as_array()
                .unwrap()
                .iter()
                .any(|s| s.as_str() == Some(expected_lp_tag.as_str())),
            "embedded nano /health missing {expected_lp_tag}: {:?}",
            h2["active_substrates"]
        );

        let (cd, rd) = http_post_json(
            addr2,
            "/v1/decide",
            r#"{"use":"noul","kind":"yesno","state":"hello world","ask":"is this ok?"}"#,
        );
        assert_eq!(cd, 200);
        assert!(rd.get("verdict").is_some());

        let (cc, rc) = http_post_json(
            addr2,
            "/v1/chat/completions",
            r#"{"messages":[{"role":"user","content":"Think step by step: check status"}],"explicit_mode":"auto","max_tokens":3}"#,
        );
        assert_eq!(cc, 200);
        assert_eq!(rc["final_branch"], "reasoning");
        assert_eq!(gen2.prefix_cache_misses(), 1);
        drop(srv2);
        let _ = fs::remove_dir_all(&bdir);
    }

    #[test]
    fn red_review_guards_unclosed_think_kv_nan_subnormal_and_cli_validation() {
        let tok = tiny_inkling_tokenizer();
        let st = InklingSpecialTokens::from_tokenizer(&tok).unwrap();

        // HIGH-1: Unclosed `<|content_thinking|>` (truncated mid-thought or missing `<|content_text|>`)
        //         MUST NOT synthesize a fake `</think>` closing delimiter.
        let p_trunc = parse_inkling_raw_output(
            "<|content_thinking|>still thinking about<|content_thinking|> the answer",
            &[st.content_thinking, 15],
            Some(&st),
        );
        assert!(p_trunc.has_think_tag);
        assert_eq!(p_trunc.answer, "");
        assert!(!p_trunc.response.contains("</think>"));
        assert!(!p_trunc.thinking.contains("<|content_thinking|>"));
        assert_eq!(p_trunc.response, "<think>\nstill thinking about the answer");

        let p_no_text = parse_inkling_raw_output(
            "<|content_thinking|>foo<|end_message|><|message_model|>",
            &[st.content_thinking, st.end_message, st.msg_model],
            Some(&st),
        );
        assert!(p_no_text.has_think_tag);
        assert_eq!(p_no_text.answer, "");
        assert!(!p_no_text.response.contains("</think>"));
        assert_eq!(p_no_text.response, "<think>\nfoo");

        let p_xml_unclosed = parse_inkling_raw_output("<think>partial reasoning", &[], None);
        assert!(p_xml_unclosed.has_think_tag);
        assert_eq!(p_xml_unclosed.answer, "");
        assert!(!p_xml_unclosed.response.contains("</think>"));
        assert_eq!(p_xml_unclosed.response, "<think>\npartial reasoning");

        // MEDIUM-1: Q8_0 and Tq4 handle 0.0, tiny subnormals (1e-40), INFINITY, and NAN cleanly
        let cfg = tiny_cfg();
        for kvq in [KvQuantMode::Q8_0, KvQuantMode::Tq4] {
            let mut kv = InklingVisitKv::new_with_quant(&cfg, 3, kvq);
            let kvw = kv.nkv * kv.hd;
            let qv = vec![1.0f32; kv.hd];
            for (slot, val) in [0.0f32, 1e-40f32, f32::INFINITY, f32::NAN]
                .into_iter()
                .enumerate()
            {
                let v = vec![val; kvw];
                kv.push_token(&v, &v);
                for kh in 0..kv.nkv {
                    let d = kv.dot_k(slot, kh, &qv);
                    assert!(
                        d.is_finite() && d == 0.0,
                        "kvq={kvq:?} val={val:?} slot={slot} produced non-zero/non-finite dot {d}"
                    );
                    let mut out = vec![0.0f32; kv.hd];
                    kv.axpy_v(slot, kh, 1.0, &mut out);
                    assert!(
                        out.iter().all(|x| x.is_finite() && *x == 0.0),
                        "kvq={kvq:?} val={val:?} slot={slot} produced non-zero/non-finite axpy {out:?}"
                    );
                }
            }
        }

        // MEDIUM-2: Standalone serve-small device gate refuses vk/metal/unknown, accepts auto/cpu
        assert_eq!(ensure_kv_decode_device("serve-small", "auto").unwrap(), "cpu");
        assert_eq!(ensure_kv_decode_device("serve-small", "cpu").unwrap(), "cpu");
        assert!(ensure_kv_decode_device("serve-small", "vk").is_err());
        assert!(ensure_kv_decode_device("serve-small", "metal").is_err());
        assert!(ensure_kv_decode_device("serve-small", "bogus").is_err());

        // MEDIUM-3: Board limit==Some(0), duplicate IDs, chunk_size==0, default_max_tokens==0|>4096 fail closed
        let bpath = std::env::temp_dir().join(format!(
            "inkling-eval-dup-{}-{}.jsonl",
            std::process::id(),
            EVAL_ATOMIC_SEQ.fetch_add(1, Ordering::Relaxed)
        ));
        fs::write(
            &bpath,
            "{\"id\":\"r1\",\"prompt\":\"hello\"}\n{\"id\":\"r1\",\"prompt\":\"world\"}\n",
        )
        .unwrap();
        assert!(load_eval_gen_board(&bpath, Some(0)).is_err());
        assert!(load_eval_gen_board(&bpath, None).is_err());
        let _ = fs::remove_file(&bpath);

        let body = synthetic_tiny_inkling(&cfg, 606);
        let tails = InklingDualTailSnapshot::from_body(&body, 2).unwrap();
        let bad_chunk = SwitchBenchConfig {
            chunk_size: 0,
            ..SwitchBenchConfig::default()
        };
        assert!(run_inkling_bench_switch(body, tails, &bad_chunk, "cpu").is_err());
        assert!(build_inkling_generator_for_serve(
            Path::new("/nonexistent"),
            "inkling2",
            None,
            2,
            KvQuantMode::Q8_0,
            0,
            None,
        )
        .is_err());
        assert!(build_inkling_generator_for_serve(
            Path::new("/nonexistent"),
            "inkling2",
            None,
            2,
            KvQuantMode::Q8_0,
            4097,
            None,
        )
        .is_err());
        assert!(build_inkling_generator_for_serve(
            Path::new("/nonexistent"),
            "inkling2",
            None,
            2,
            KvQuantMode::Q8_0,
            128,
            Some(0),
        )
        .is_err());
    }

    #[test]
    fn inkling_eval_gen_pins_native_k3_across_all_categories_and_enforces_mode_aware_max_tokens() {
        let mut cfg = tiny_cfg();
        cfg.loop_num_passes = 3;
        cfg.eos_token_id = None; // ensure every row decodes up to its exact mode-aware max_tokens budget
        let mut body = synthetic_tiny_inkling(&cfg, 707);
        let h = cfg.hidden_size;
        let v = cfg.unpadded_vocab_size;
        let mut lm = vec![0.0f32; v * h];
        for i in 0..h {
            lm[19 * h + i] = 3.0;
            lm[20 * h + i] = -3.0;
        }
        body.lm_head = Arc::new(HeldTensor::f32(vec![v, h], lm));
        let mut tails = InklingDualTailSnapshot::from_body(&body, 2).unwrap();
        tails.reasoning.norm = Arc::new(HeldTensor::f32(vec![h], vec![2.5; h]));
        tails.deterministic.norm = Arc::new(HeldTensor::f32(vec![h], vec![-2.5; h]));

        let gen = InklingDualGenerator::spawn_with_options(
            body,
            tails,
            None,
            InklingGeneratorOptions {
                default_max_tokens: 4,
                kv_quant: KvQuantMode::F32,
                prefill_chunk_size: 16,
                override_loop_passes: None,
            },
        )
        .unwrap();
        assert_eq!(gen.effective_loop_passes(), 3);

        let rows = vec![
            EvalGenBoardRow {
                id: "json_01".into(),
                category: Some("strict_json".into()),
                prompt: "Return valid JSON only with key status.".into(),
                system: None,
                explicit_mode: None,
                expected_mode: Some("deterministic".into()),
                tool_required: None,
            },
            EvalGenBoardRow {
                id: "qa_01".into(),
                category: Some("direct_qa".into()),
                prompt: "What is the capital of France?".into(),
                system: None,
                explicit_mode: None,
                expected_mode: Some("deterministic".into()),
                tool_required: None,
            },
            EvalGenBoardRow {
                id: "tool_01".into(),
                category: Some("direct_tool".into()),
                prompt: "Fix the panic in src/lib.rs".into(),
                system: None,
                explicit_mode: None,
                expected_mode: Some("reasoning".into()),
                tool_required: Some(true),
            },
            EvalGenBoardRow {
                id: "reas_01".into(),
                category: Some("explicit_reasoning_ask".into()),
                prompt: "Think step by step: explain why.".into(),
                system: None,
                explicit_mode: None,
                expected_mode: Some("reasoning".into()),
                tool_required: None,
            },
        ];

        // 1. Default run (override_loop_passes = None) MUST run K = 3 on ALL 4 categories
        //    (including strict_json & direct_qa) and enforce mode-aware max_tokens budgets (5 vs 2)!
        let router = AutoModeRouter::default();
        let (outs, summary) = run_inkling_eval_gen(
            &gen,
            &router,
            &rows,
            EvalGenModePolicy::Auto,
            None,
            4,
            Some(5),
            Some(2),
            "synthetic-k3",
            None,
            "cpu",
            None,
        )
        .unwrap();

        assert_eq!(summary.loop_passes, 3);
        assert_eq!(summary.max_tokens_reasoning, Some(5));
        assert_eq!(summary.max_tokens_deterministic, Some(2));
        assert_eq!(summary.expected_mode_matched, 4);
        assert_eq!(summary.expected_mode_total, 4);

        for o in &outs {
            assert_eq!(
                o.loop_passes, 3,
                "row {} ({}) silently downgraded loop_passes to {}",
                o.id, o.category, o.loop_passes
            );
            assert!(
                o.raw_output.contains(":k=3]"),
                "row {} raw_output did not execute at K=3: {}",
                o.id, o.raw_output
            );
            assert!(
                o.route_reason.contains("K=3"),
                "row {} route_reason did not reflect K=3: {}",
                o.id, o.route_reason
            );
        }
        assert_eq!(outs[0].mode_used, "deterministic");
        assert_eq!(outs[0].gen_tokens, 2);
        assert_eq!(outs[1].mode_used, "deterministic");
        assert_eq!(outs[1].gen_tokens, 2);
        assert_eq!(outs[2].mode_used, "reasoning");
        assert_eq!(outs[2].gen_tokens, 5);
        assert_eq!(outs[3].mode_used, "reasoning");
        assert_eq!(outs[3].gen_tokens, 5);

        // 2. Explicit override_loop_passes = Some(1) executes all rows at K = 1
        let (outs_k1, sum_k1) = run_inkling_eval_gen(
            &gen,
            &router,
            &rows,
            EvalGenModePolicy::Auto,
            Some(1),
            3,
            None,
            None,
            "synthetic-k1",
            None,
            "cpu",
            None,
        )
        .unwrap();
        assert_eq!(sum_k1.loop_passes, 1);
        for o in &outs_k1 {
            assert_eq!(o.loop_passes, 1);
            assert!(o.raw_output.contains(":k=1]"));
            assert_eq!(o.gen_tokens, 3);
        }

        // 3. Invalid mode-aware max_tokens and override_loop_passes == Some(0) fail closed
        for (lp, mt, mtr, mtd) in [
            (Some(0), 4, None, None),
            (None, 0, None, None),
            (None, 4097, None, None),
            (None, 4, Some(0), None),
            (None, 4, Some(4097), None),
            (None, 4, None, Some(0)),
            (None, 4, None, Some(4097)),
        ] {
            assert!(
                run_inkling_eval_gen(
                    &gen,
                    &router,
                    &rows,
                    EvalGenModePolicy::Auto,
                    lp,
                    mt,
                    mtr,
                    mtd,
                    "synthetic",
                    None,
                    "cpu",
                    None,
                )
                .is_err(),
                "expected fail-closed for lp={lp:?} mt={mt} mtr={mtr:?} mtd={mtd:?}"
            );
        }
    }
}
