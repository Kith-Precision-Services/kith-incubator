// SPDX-License-Identifier: Apache-2.0
//! CLI helpers for `glimmer-translate` (deterministic chat-template translation, zero scoring)
//! and `glimmer-sft` (LoRA SFT sit on BF16 safetensors).

use std::collections::HashMap;
use std::fs::File;
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::PathBuf;

use anyhow::{bail, Context, Result};
use clap::Args;
use serde_json::{json, Map, Value};
use tokenizers::Tokenizer;

use crate::glimmer::body::{Bf16Mat, GlimmerBackend, GlimmerBody, GlimmerLora, GlimmerLoraTargets};
use crate::glimmer::cache::{build_hidden_cache, load_hidden_cache, load_sit_rows_file, GlimmerTail};
use crate::glimmer::config::GlimmerConfig;
use crate::glimmer::litetree::{
    collect_litetree_samples_from_cache, train_litetree_samples, GlimmerLitetreeTrainCli,
    LiteTreeTrainOpts,
};
use crate::glimmer::load::ShardedSafetensors;
use crate::glimmer::orth::{load_lora_safetensors, OrthSubspace};
use crate::glimmer::sit::{
    export_glimmer_lora_gguf, run_glimmer_sft_step, run_glimmer_tail_ce_kl_step_on,
    run_glimmer_tail_ce_kl_step_with_refs_on, save_lora_peft_dir, save_lora_safetensors,
    shift_target_sup_masks, GlimmerAdamW, GlimmerSitConfig,
};
use crate::glimmer::solospec::{
    build_solospec_teacher_cache_with_taps, compress_glimmer_lora_svd,
    export_glimmer_solospec_gguf_with_fusion, export_glimmer_solospec_peft_with_fusion,
    import_glimmer_solospec_peft_with_fusion, parse_draft_layer_spec,
    probe_solospec_teacher_cache_with_fusion, run_cached_solospec_sit_with_fusion,
    run_live_solospec_sit, GlimmerDraftBody, GlimmerSoloSpecSitOpts, GlimmerSolospecCacheCli,
    GlimmerSolospecCompressCli, GlimmerSolospecProbeCli, GlimmerSolospecSitCli,
    GlimmerTeacherCache, SoloSpecActiveMode, SoloSpecCarryMode,
};
use crate::glimmer::tail_fusion::{sibling_fusion_path, GlimmerTailFusion};
use crate::glimmer::template::{render_conversation, ChatMessage, RenderedTurn, ToolCall};
use crate::loss::{SoloSpecCeMode, SoloSpecLossConfig, SoloSpecLossKind};

#[derive(Args)]
pub struct GlimmerCacheCli {
    /// Hugging Face Muse Glimmer 1.5 model directory (`config.json` + safetensors)
    #[arg(long)]
    pub model_dir: PathBuf,
    /// Pre-tokenized JSONL from `glimmer-translate`
    #[arg(long)]
    pub rows: PathBuf,
    /// Layer boundary (`0..split_layer` runs once and is cached; e.g. `48` for Extra, `40` for Register Kit)
    #[arg(long)]
    pub split_layer: usize,
    /// Output directory receiving `hid.safetensors` and `meta.json`
    #[arg(long)]
    pub out_dir: PathBuf,
    /// Compute backend: `metal` (default on macOS), `vulkan`/`vk`, or `cpu` (default elsewhere)
    #[arg(long, default_value = if cfg!(target_os = "macos") { "metal" } else { "cpu" })]
    pub device: String,
    /// Shift canonical token-aligned `[0..0, 1..1]` target masks to next-token predictor masks
    #[arg(long)]
    pub shift_target_mask: bool,
}

#[derive(Args)]
pub struct GlimmerTranslateCli {
    /// Input JSONL where each row holds a `messages` array
    #[arg(long)]
    pub input: PathBuf,
    /// Hugging Face `tokenizer.json` from the Muse Glimmer 1.5 release directory
    #[arg(long)]
    pub tokenizer: PathBuf,
    /// Output JSONL of pre-tokenized `{ids, loss_mask, n_supervised, text}` rows
    #[arg(long)]
    pub output: PathBuf,
    /// Default system instructions prepended unless a leading system message exists
    #[arg(long)]
    pub system: Option<String>,
    /// Reasoning effort (`low`, `medium`, `high`, `xhigh`)
    #[arg(long, default_value = "high")]
    pub reasoning_effort: String,
    /// Prepend `<|begin_of_text|>` (token id 200000 by default)
    #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
    pub add_bos: bool,
    /// BOS token id when `--add-bos` is enabled
    #[arg(long, default_value_t = 200_000)]
    pub bos_token_id: u32,
    /// Optional maximum sequence length; rows exceeding this are skipped and counted
    #[arg(long)]
    pub max_seq_len: Option<usize>,
}

#[derive(Args)]
pub struct GlimmerSftCli {
    /// Hugging Face Muse Glimmer 1.5 model directory (`config.json` + safetensors)
    #[arg(long)]
    pub model_dir: PathBuf,
    /// Pre-tokenized JSONL from `glimmer-translate` (not needed when `--hidden-cache` is supplied)
    #[arg(long)]
    pub rows: Option<PathBuf>,
    /// Optional hidden-state cache directory from `glimmer-cache` (loads only tail layers)
    #[arg(long)]
    pub hidden_cache: Option<PathBuf>,
    /// Optional frozen parent LoRA carried forward during forward/backward (e.g. House Extra `48-51`)
    #[arg(long)]
    pub keep_lora: Option<PathBuf>,
    /// Alpha used when loading `--keep-lora`
    #[arg(long, default_value_t = 16.0)]
    pub keep_alpha: f64,
    /// Optional parent LoRA whose read/write unions are projected out of grads and weights (loomv6 orth)
    #[arg(long)]
    pub orth_extra: Option<PathBuf>,
    /// Alpha used when loading `--orth-extra`
    #[arg(long, default_value_t = 16.0)]
    pub orth_alpha: f64,
    /// Singular/residual tolerance for twice-iterated modified Gram-Schmidt in `--orth-extra`
    #[arg(long, default_value_t = 1e-10)]
    pub orth_tol: f64,
    /// Output path for HF/PEFT-compatible `adapter_model.safetensors` or PEFT directory
    #[arg(long)]
    pub out: PathBuf,
    /// Optional Annul/llama.cpp GGUF v3 LoRA sidecar output path
    #[arg(long)]
    pub out_gguf: Option<PathBuf>,
    #[arg(long, default_value = "muse-glimmer")]
    pub gguf_arch: String,
    #[arg(long, default_value = "Calm Loop Joint Lora")]
    pub gguf_name: String,
    #[arg(long, default_value_t = 16)]
    pub rank: usize,
    #[arg(long, default_value_t = 32.0)]
    pub alpha: f64,
    #[arg(long, default_value_t = 1e-4)]
    pub lr: f64,
    /// Learning rate schedule (`constant` or `cosine`)
    #[arg(long, default_value = "constant")]
    pub lr_schedule: String,
    /// Minimum LR ratio at the end of cosine decay (fraction of `--lr`)
    #[arg(long, default_value_t = 0.1)]
    pub min_lr_ratio: f64,
    #[arg(long, default_value_t = 0.0)]
    pub kl_beta: f64,
    /// Optional maximum allowed held-out `KL(p_ref || p_cand)` for best-epoch selection
    #[arg(long)]
    pub max_held_kl: Option<f64>,
    /// Save every epoch's adapter to `<out>/ep<N>/` (and optional `.gguf` if `--out-gguf` is set)
    #[arg(long)]
    pub save_all_epochs: bool,
    #[arg(long, default_value_t = 1)]
    pub epochs: usize,
    #[arg(long, default_value_t = 1)]
    pub grad_accum: usize,
    #[arg(long, default_value_t = 1.0)]
    pub grad_clip: f64,
    #[arg(long, default_value_t = 0.0)]
    pub weight_decay: f64,
    /// Shift canonical token-aligned `[0..0, 1..1]` target masks when loading `--rows` directly
    #[arg(long)]
    pub shift_target_mask: bool,
    /// Inclusive layer band (`start-end`, e.g. `48-51` for House Extra or `40-47` for Register Kit).
    /// Defaults to all layers when omitted.
    #[arg(long)]
    pub layers: Option<String>,
    /// Optional inclusive row slice (`start-end`, e.g. `0-157` to take pure share rows from a combined cache)
    #[arg(long)]
    pub row_range: Option<String>,
    /// Deterministically shuffle training rows each epoch using `--seed`
    #[arg(long)]
    pub shuffle: bool,
    /// Optional held-out fraction (`0.0..0.5`) evaluated before training and after each epoch
    #[arg(long, default_value_t = 0.0)]
    pub held_frac: f64,
    /// Adapt `self_attn.o_proj` only (House Extra / Register Kit recipe)
    #[arg(long)]
    pub o_proj_only: bool,
    #[arg(long)]
    pub attn_only: bool,
    /// Compute backend: `metal` (default on macOS), `vulkan`/`vk`, or `cpu` (default elsewhere)
    #[arg(long, default_value = if cfg!(target_os = "macos") { "metal" } else { "cpu" })]
    pub device: String,
    #[arg(long, default_value_t = 42)]
    pub seed: u64,
}

/// Pure-Rust GPU-accelerated unfrozen Split-FP32 (`32.00 bpw` master / `16.00 bpw` active BF16)
/// body/tail + optional Weight-Shared Gated Loop Transformer SFT (`glimmer-full-sft`).
#[derive(Args)]
pub struct GlimmerFullSftCli {
    /// Hugging Face Muse Glimmer 1.5 base BF16 model directory (`config.json` + safetensors)
    #[arg(long)]
    pub model_dir: PathBuf,
    /// Optional hidden-state cache directory from `glimmer-cache` (loads only `split_layer..51`)
    #[arg(long)]
    pub hidden_cache: Option<PathBuf>,
    /// Pre-tokenized JSONL from `glimmer-translate` for whole-model (`split_layer = 0`, `L0..51`) sits
    #[arg(long)]
    pub rows: Option<PathBuf>,
    /// Shift canonical token-aligned `[0..0, 1..1]` target masks when loading `--rows` directly
    #[arg(long)]
    pub shift_target_mask: bool,
    /// Output directory for `REPORT.json` (and `loop_ctrls.safetensors` / `master_lo.bin`)
    #[arg(long)]
    pub out: PathBuf,
    /// Optional destination directory for hardlinked + updated HF BF16 safetensors export.
    /// Omit during throwaway dial-in runs to avoid writing multi-GB shards to disk.
    #[arg(long)]
    pub export_dir: Option<PathBuf>,
    /// Inclusive layer band (`start-end`, e.g. `0-51` or `32-51`). Defaults to `split_layer..51`.
    #[arg(long)]
    pub layers: Option<String>,
    /// Unfrozen target matrices: `ffn+o` (default), `ffn`, `o_proj`, or `all`
    #[arg(long, default_value = "ffn+o")]
    pub targets: String,
    /// Optional half-open middle loop block (`start-end` or `start..end`, e.g. `20-32` for `[20..32)`)
    /// enabling joint Weight-Shared Gated Loop Transformer (`GlimmerLoopCtrls`) training
    #[arg(long)]
    pub loop_layers: Option<String>,
    /// Total loop passes through `--loop-layers` (`2..=4`, default `3`)
    #[arg(long, default_value_t = 3)]
    pub loop_passes: usize,
    /// Bottleneck rank `R` for the 4-site (`q, k, v, ffn`) gated loop controller (default `64`)
    #[arg(long, default_value_t = 64)]
    pub loop_rank: usize,
    /// Peak AdamW learning rate for `GlimmerLoopCtrls` (`query, down, gain, forget`, default `2e-4`)
    #[arg(long, default_value_t = 2e-4)]
    pub lr_loop: f64,
    /// Auxiliary pass-2 loss weight (`0.0..=1.0`, pass-3 receives `1.0 - loop_w2`, default `0.35`)
    #[arg(long, default_value_t = 0.35)]
    pub loop_w2: f64,
    /// Optional Annul GGUF v3 loop sidecar export path (`general.type = "loop"`)
    #[arg(long)]
    pub out_loop_gguf: Option<PathBuf>,
    /// Architecture prefix written into `--out-loop-gguf` (default `muse_glimmer`)
    #[arg(long, default_value = "muse_glimmer")]
    pub gguf_arch: String,
    /// Optional inclusive row slice (`start-end`, e.g. `0-15` for a fast throwaway dial-in)
    #[arg(long)]
    pub row_range: Option<String>,
    #[arg(long, default_value_t = 8e-7)]
    pub lr: f64,
    /// Learning rate schedule (`constant` or `cosine`)
    #[arg(long, default_value = "cosine")]
    pub lr_schedule: String,
    /// Linear warmup fraction of total steps (`0.0..0.8`, default `0.10`)
    #[arg(long, default_value_t = 0.10)]
    pub warmup_frac: f64,
    /// Minimum LR ratio at the end of cosine decay (fraction of `--lr`)
    #[arg(long, default_value_t = 0.1)]
    pub min_lr_ratio: f64,
    #[arg(long, default_value_t = 0.10)]
    pub kl_beta: f64,
    /// Layer-wise outer micro-batch size (`--grad-accum K`, default `4`)
    #[arg(long, default_value_t = 4)]
    pub grad_accum: usize,
    /// Disable per-matrix `u16_lo` Split-FP32 master residuals (falls back to `16.00 bpw` BF16 stochastic rounding)
    #[arg(long)]
    pub no_master_lo: bool,
    /// Page Split-FP32 `u16_lo` master residuals through `<out>/master_lo.bin` on NVMe (`<= 128 MiB` RAM,
    /// `0 GiB` resident UMA `ada_w_lo` — recommended for whole 52-layer `L0..51` unfrozen sits)
    #[arg(long)]
    pub disk_master_lo: bool,
    /// Optional maximum allowed held-out `KL(p_ref || p_cand)` for best-checkpoint selection & rollback
    #[arg(long)]
    pub max_held_kl: Option<f64>,
    /// Optional hard held-out KL ceiling that halts training immediately and restores best in-budget weights
    #[arg(long)]
    pub early_stop_kl: Option<f64>,
    /// Optional source JSONL rows checked by pre-sit `care_gate` (`adv > 0`, Atlassian/poison bans, family labels)
    #[arg(long)]
    pub source_rows: Option<PathBuf>,
    /// Optional `care_words.json` word/prefix/phrase bank for pre-sit `care_gate`
    #[arg(long)]
    pub care_words: Option<PathBuf>,
    /// Optional witness board JSONL(s) checked for `< 0.50` 6-gram shingle contamination before training
    #[arg(long = "witness")]
    pub witness_jsonl: Vec<PathBuf>,
    /// Automatically drop any input rows whose prompt 6-grams overlap `--witness` (`>= 0.50`) before running `care_gate`
    #[arg(long)]
    pub drop_witness_overlaps: bool,
    /// Optional per-step family share cap (`0.0..=1.0`, e.g. `0.34` -> `ceil(grad_accum * 0.34)` via `keep::order::FamilyCap`)
    #[arg(long, default_value_t = 0.0)]
    pub family_cap_share: f64,
    /// Skip pre-sit `care_gate` token/BOS/close assertions (only for synthetic non-200K test fixtures)
    #[arg(long)]
    pub skip_care_gate: bool,
    #[arg(long, default_value_t = 1)]
    pub epochs: usize,
    #[arg(long, default_value_t = 0.0)]
    pub weight_decay: f64,
    #[arg(long, default_value_t = 1.0)]
    pub clip_threshold: f64,
    /// Deterministically shuffle training rows each epoch using `keep::order::picked_for` and `--seed`
    #[arg(long)]
    pub shuffle: bool,
    /// Optional held-out fraction (`0.0..0.5`) evaluated before training and after each epoch
    #[arg(long, default_value_t = 0.0)]
    pub held_frac: f64,
    /// Compute backend: `vulkan`/`vk`, `metal`, or `cpu`
    #[arg(long, default_value = if cfg!(target_os = "macos") { "metal" } else { "vulkan" })]
    pub device: String,
    #[arg(long, default_value_t = 42)]
    pub seed: u64,
}

/// Convert rendered supervised/unsupervised spans into `(ids, loss_mask)` where `loss_mask[pos]`
/// selects positions predicting supervised next token `ids[pos + 1]`.
pub fn tokenize_rendered_turns(
    tokenizer: &Tokenizer,
    turns: &[RenderedTurn],
    bos_token_id: Option<u32>,
) -> Result<(Vec<u32>, Vec<bool>, usize)> {
    let mut ids: Vec<u32> = Vec::new();
    let mut target_sup: Vec<bool> = Vec::new();
    if let Some(bos) = bos_token_id {
        ids.push(bos);
        target_sup.push(false);
    }
    for turn in turns {
        if turn.text.is_empty() {
            continue;
        }
        let enc = tokenizer
            .encode(turn.text.as_str(), false)
            .map_err(|e| anyhow::anyhow!("tokenize span failed: {e}"))?;
        let tids = enc.get_ids();
        ids.extend_from_slice(tids);
        target_sup.resize(target_sup.len() + tids.len(), turn.supervise);
    }
    let mut loss_mask = vec![false; ids.len()];
    let mut n_sup = 0usize;
    for pos in 0..ids.len().saturating_sub(1) {
        if target_sup[pos + 1] {
            loss_mask[pos] = true;
            n_sup += 1;
        }
    }
    Ok((ids, loss_mask, n_sup))
}

/// Parse an OpenAI-style `messages` array into `(system_override, Vec<ChatMessage>, tool_names)`.
pub fn parse_openai_messages(raw_msgs: &[Value]) -> Result<(Option<String>, Vec<ChatMessage>, Vec<String>)> {
    let mut sys_parts: Vec<String> = Vec::new();
    let mut msgs: Vec<ChatMessage> = Vec::new();
    let mut call_id_to_name: HashMap<String, String> = HashMap::new();
    let mut tool_names: Vec<String> = Vec::new();

    for (idx, item) in raw_msgs.iter().enumerate() {
        let obj = item
            .as_object()
            .with_context(|| format!("message[{idx}] must be an object"))?;
        let role = obj
            .get("role")
            .and_then(Value::as_str)
            .with_context(|| format!("message[{idx}] missing role"))?
            .to_string();
        let content = content_to_string(obj.get("content"));

        if role == "system" && msgs.is_empty() {
            if !content.trim().is_empty() {
                sys_parts.push(content);
            }
            continue;
        }

        let reasoning = obj
            .get("reasoning_content")
            .or_else(|| obj.get("reasoning"))
            .and_then(Value::as_str)
            .map(str::to_string);

        let mut tool_calls = Vec::new();
        if let Some(arr) = obj.get("tool_calls").and_then(Value::as_array) {
            for tc_val in arr {
                let tc_obj = tc_val
                    .as_object()
                    .with_context(|| format!("message[{idx}] tool_call must be an object"))?;
                let fn_obj = tc_obj
                    .get("function")
                    .and_then(Value::as_object)
                    .unwrap_or(tc_obj);
                let name = fn_obj
                    .get("name")
                    .and_then(Value::as_str)
                    .with_context(|| format!("message[{idx}] tool_call missing name"))?
                    .to_string();
                let args_val = fn_obj.get("arguments");
                let arguments: Map<String, Value> = match args_val {
                    None | Some(Value::Null) => Map::new(),
                    Some(Value::Object(m)) => m.clone(),
                    Some(Value::String(s)) if s.trim().is_empty() => Map::new(),
                    Some(Value::String(s)) => serde_json::from_str(s)
                        .with_context(|| format!("message[{idx}] tool_call arguments JSON"))?,
                    Some(other) => bail!("message[{idx}] unexpected tool_call arguments: {other}"),
                };
                if let Some(cid) = tc_obj.get("id").and_then(Value::as_str) {
                    call_id_to_name.insert(cid.to_string(), name.clone());
                }
                if !tool_names.contains(&name) {
                    tool_names.push(name.clone());
                }
                tool_calls.push(ToolCall { name, arguments });
            }
        }

        let tool_name = if role == "tool" {
            let direct = obj
                .get("name")
                .or_else(|| obj.get("tool_name"))
                .and_then(Value::as_str)
                .map(str::to_string);
            direct.or_else(|| {
                obj.get("tool_call_id")
                    .and_then(Value::as_str)
                    .and_then(|cid| call_id_to_name.get(cid).cloned())
            })
        } else {
            None
        };

        let recipient = obj.get("recipient").and_then(Value::as_str).map(str::to_string);
        let end_turn = obj.get("end_turn").and_then(Value::as_bool);

        msgs.push(ChatMessage {
            role,
            content,
            reasoning,
            tool_calls,
            tool_name,
            recipient,
            end_turn,
        });
    }

    let system = if sys_parts.is_empty() {
        None
    } else {
        Some(sys_parts.join("\n\n"))
    };
    Ok((system, msgs, tool_names))
}

fn content_to_string(v: Option<&Value>) -> String {
    match v {
        None | Some(Value::Null) => String::new(),
        Some(Value::String(s)) => s.clone(),
        Some(Value::Array(parts)) => {
            let mut out = String::new();
            for p in parts {
                if let Some(txt) = p.get("text").and_then(Value::as_str) {
                    out.push_str(txt);
                }
            }
            out
        }
        Some(other) => other.to_string(),
    }
}

pub fn run_translate_cli(a: GlimmerTranslateCli) -> Result<Value> {
    let tokenizer = Tokenizer::from_file(&a.tokenizer)
        .map_err(|e| anyhow::anyhow!("load tokenizer {}: {e}", a.tokenizer.display()))?;
    let fin = File::open(&a.input).with_context(|| format!("open {}", a.input.display()))?;
    if let Some(parent) = a.output.parent().filter(|p| !p.as_os_str().is_empty()) {
        std::fs::create_dir_all(parent)?;
    }
    let fout = File::create(&a.output).with_context(|| format!("create {}", a.output.display()))?;
    let mut writer = BufWriter::new(fout);

    let bos = a.add_bos.then_some(a.bos_token_id);
    let mut total_rows = 0usize;
    let mut written_rows = 0usize;
    let mut skipped_len = 0usize;
    let mut total_tokens = 0usize;
    let mut total_supervised = 0usize;
    let mut max_tokens = 0usize;

    for (line_idx, line_res) in BufReader::new(fin).lines().enumerate() {
        let line = line_res?;
        if line.trim().is_empty() {
            continue;
        }
        total_rows += 1;
        let row: Value = serde_json::from_str(&line)
            .with_context(|| format!("parse line {} of {}", line_idx + 1, a.input.display()))?;
        let raw_msgs = row
            .get("messages")
            .and_then(Value::as_array)
            .with_context(|| format!("row {} missing `messages` array", line_idx + 1))?;
        let (row_sys, msgs, tool_names) = parse_openai_messages(raw_msgs)?;
        let sys = row_sys.as_deref().or(a.system.as_deref());
        let tool_refs: Vec<&str> = tool_names.iter().map(String::as_str).collect();
        let turns = render_conversation(sys, &msgs, &a.reasoning_effort, &tool_refs)?;
        let (ids, loss_mask, n_sup) = tokenize_rendered_turns(&tokenizer, &turns, bos)?;
        if n_sup == 0 {
            bail!("row {} produced zero supervised assistant tokens", line_idx + 1);
        }
        if let Some(limit) = a.max_seq_len {
            if ids.len() > limit {
                skipped_len += 1;
                continue;
            }
        }
        let text: String = turns.iter().map(|t| t.text.as_str()).collect();
        let out_row = json!({
            "row_index": line_idx,
            "ids": ids,
            "loss_mask": loss_mask,
            "n_tokens": ids.len(),
            "n_supervised": n_sup,
            "text": text,
        });
        writeln!(writer, "{}", serde_json::to_string(&out_row)?)?;
        written_rows += 1;
        total_tokens += ids.len();
        total_supervised += n_sup;
        if ids.len() > max_tokens {
            max_tokens = ids.len();
        }
    }
    writer.flush()?;

    Ok(json!({
        "ok": true,
        "verb": "glimmer-translate",
        "input": a.input.display().to_string(),
        "output": a.output.display().to_string(),
        "total_rows": total_rows,
        "written_rows": written_rows,
        "skipped_max_len": skipped_len,
        "total_tokens": total_tokens,
        "total_supervised_tokens": total_supervised,
        "max_tokens": max_tokens,
    }))
}

enum OwnedBackend {
    Cpu,
    #[cfg(target_os = "macos")]
    Metal(crate::glimmer::metal_mm::GlimmerMetal),
    Vulkan(crate::glimmer::vk_mm::GlimmerVulkan),
}

impl OwnedBackend {
    fn open(device: &str) -> Result<Self> {
        match device.to_ascii_lowercase().as_str() {
            "cpu" => Ok(OwnedBackend::Cpu),
            "metal" => {
                #[cfg(target_os = "macos")]
                {
                    Ok(OwnedBackend::Metal(crate::glimmer::metal_mm::GlimmerMetal::new()?))
                }
                #[cfg(not(target_os = "macos"))]
                {
                    bail!("--device metal is only available on macOS")
                }
            }
            "vulkan" | "vk" => Ok(OwnedBackend::Vulkan(crate::glimmer::vk_mm::GlimmerVulkan::new()?)),
            other => bail!("unsupported --device {other:?}; expected `metal`, `vulkan`/`vk`, or `cpu`"),
        }
    }

    fn as_ref(&self) -> GlimmerBackend<'_> {
        match self {
            OwnedBackend::Cpu => GlimmerBackend::Cpu,
            #[cfg(target_os = "macos")]
            OwnedBackend::Metal(m) => GlimmerBackend::Metal(m),
            OwnedBackend::Vulkan(v) => GlimmerBackend::Vulkan(v),
        }
    }

    fn name(&self) -> &'static str {
        match self {
            OwnedBackend::Cpu => "cpu",
            #[cfg(target_os = "macos")]
            OwnedBackend::Metal(_) => "metal",
            OwnedBackend::Vulkan(_) => "vulkan",
        }
    }
}

pub fn run_cache_cli(a: GlimmerCacheCli) -> Result<Value> {
    let cfg = GlimmerConfig::from_json_file(&a.model_dir.join("config.json"))?;
    let mut rows = load_sit_rows_file(&a.rows)?;
    let shifted = if a.shift_target_mask {
        shift_target_sup_masks(&mut rows)?
    } else {
        0
    };
    let backend = OwnedBackend::open(&a.device)?;
    build_hidden_cache(&a.model_dir, &cfg, &rows, a.split_layer, &a.out_dir, backend.as_ref())?;
    Ok(json!({
        "ok": true,
        "verb": "glimmer-cache",
        "device": backend.name(),
        "model_dir": a.model_dir.display().to_string(),
        "split_layer": a.split_layer,
        "shift_target_mask": a.shift_target_mask,
        "shifted_rows": shifted,
        "rows": rows.len(),
        "out_dir": a.out_dir.display().to_string(),
    }))
}

pub fn run_sft_cli(a: GlimmerSftCli) -> Result<Value> {
    if a.epochs == 0 || a.grad_accum == 0 {
        bail!("epochs and grad_accum must be >= 1");
    }
    let cfg = GlimmerConfig::from_json_file(&a.model_dir.join("config.json"))?;
    let targets = if a.o_proj_only {
        GlimmerLoraTargets::o_proj_only()
    } else if a.attn_only {
        GlimmerLoraTargets::attn_only()
    } else {
        GlimmerLoraTargets::all()
    };
    let (l_start, l_end) = match a.layers.as_deref() {
        Some(spec) => parse_layer_range(spec, cfg.num_hidden_layers)?,
        None => (0, cfg.num_hidden_layers - 1),
    };
    let keep_lora = match a.keep_lora.as_deref() {
        Some(p) => Some(load_lora_safetensors(p, &cfg, a.keep_alpha)?),
        None => None,
    };
    let orth_sub = match a.orth_extra.as_deref() {
        Some(p) => {
            let parent = load_lora_safetensors(p, &cfg, a.orth_alpha)?;
            Some(OrthSubspace::from_parent_lora(&parent, a.orth_tol))
        }
        None => None,
    };

    let lr_schedule = a.lr_schedule.to_ascii_lowercase();
    if lr_schedule != "constant" && lr_schedule != "cosine" {
        bail!(
            "unsupported --lr-schedule {:?}; expected `constant` or `cosine`",
            a.lr_schedule
        );
    }
    if !(0.0..=1.0).contains(&a.min_lr_ratio) {
        bail!("--min-lr-ratio must be in [0.0, 1.0], got {}", a.min_lr_ratio);
    }

    let mut lora = GlimmerLora::init_layers(&cfg, l_start, l_end, a.rank, a.alpha, &targets, a.seed);
    if let Some(sub) = &orth_sub {
        sub.project_lora(&mut lora);
    }
    let mut opt = GlimmerAdamW::zeros_like(&lora);
    let mut scfg = GlimmerSitConfig {
        lr: a.lr,
        grad_clip: a.grad_clip,
        weight_decay: a.weight_decay,
        kl_beta: a.kl_beta,
        ..Default::default()
    };

    let mut eval_history: Vec<Value> = Vec::new();
    let mut saved_epoch_paths: Vec<String> = Vec::new();
    let backend = OwnedBackend::open(&a.device)?;
    let mut steps = 0usize;
    let mut first_loss = None;
    let mut last_loss = 0.0f64;
    let mut selected_epoch: Option<usize> = None;
    let mut selected_held_ce: Option<f64> = None;
    let mut selected_held_kl: Option<f64> = None;
    let mut best_in_budget: Option<(f64, f64, usize, GlimmerLora)> = None;
    let mut min_kl_fallback: Option<(f64, f64, usize, GlimmerLora)> = None;
    let n_rows: usize;

    if let Some(cache_dir) = a.hidden_cache.as_deref() {
        let (split_layer, mut cached_rows) = load_hidden_cache(cache_dir)?;
        if l_start < split_layer {
            bail!(
                "trainable layer start ({l_start}) is below hidden cache split_layer ({split_layer})"
            );
        }
        if let Some(rr) = a.row_range.as_deref() {
            let (r0, r1) = parse_layer_range(rr, cached_rows.len())?;
            cached_rows = cached_rows[r0..=r1].to_vec();
        }
        if cached_rows.is_empty() {
            bail!("no rows in hidden cache {}", cache_dir.display());
        }
        if !(0.0..0.5).contains(&a.held_frac) {
            bail!("--held-frac must be in [0.0, 0.5), got {}", a.held_frac);
        }
        n_rows = cached_rows.len();
        let mut indices: Vec<usize> = (0..n_rows).collect();
        if a.shuffle || a.held_frac > 0.0 {
            deterministic_shuffle(&mut indices, a.seed);
        }
        let n_held = if a.held_frac > 0.0 {
            ((n_rows as f64) * a.held_frac).round().max(1.0) as usize
        } else {
            0
        };
        let (held_idx, mut train_idx) = indices.split_at(n_held);
        let mut train_idx_vec = train_idx.to_vec();
        let _ = &mut train_idx;
        let steps_per_epoch = train_idx_vec.len().div_ceil(a.grad_accum);
        let total_steps = steps_per_epoch * a.epochs;
        let held_slice: Vec<_> = held_idx.iter().map(|&i| cached_rows[i].clone()).collect();
        let mut held_ref_caches: Vec<Option<Vec<f32>>> = vec![None; held_slice.len()];
        let mut train_ref_caches: Vec<Option<Vec<f32>>> = vec![None; cached_rows.len()];
        let tail = GlimmerTail::load_from_dir_on(&a.model_dir, cfg.clone(), split_layer, backend.as_ref())?;

        if !held_slice.is_empty() {
            let (h_ce0, h_kl0) = eval_tail_ce_kl(
                &tail,
                &held_slice,
                &mut held_ref_caches,
                &lora,
                keep_lora.as_ref(),
                backend.as_ref(),
            )?;
            eprintln!(
                "glimmer-sft(eval@step=0) held_rows={} held_ce={h_ce0:.5} held_kl={h_kl0:.6}",
                held_slice.len()
            );
            eval_history.push(json!({"epoch": 0, "step": 0, "held_loss": h_ce0, "held_ce": h_ce0, "held_kl": h_kl0}));
        }
        for epoch in 0..a.epochs {
            if a.shuffle && epoch > 0 {
                deterministic_shuffle(&mut train_idx_vec, a.seed.wrapping_add(epoch as u64 * 1009));
            }
            for chunk_idx in train_idx_vec.chunks(a.grad_accum) {
                let t0 = std::time::Instant::now();
                scfg.lr = scheduled_lr(a.lr, steps, total_steps, &lr_schedule, a.min_lr_ratio);
                if scfg.kl_beta > 0.0 {
                    for &ri in chunk_idx {
                        if train_ref_caches[ri].is_none() {
                            train_ref_caches[ri] = Some(tail.compute_ref_sup_in_on(
                                &cached_rows[ri],
                                keep_lora.as_ref(),
                                backend.as_ref(),
                            )?);
                        }
                    }
                }
                let chunk: Vec<_> = chunk_idx.iter().map(|&i| cached_rows[i].clone()).collect();
                let chunk_refs: Vec<Option<&[f32]>> =
                    chunk_idx.iter().map(|&i| train_ref_caches[i].as_deref()).collect();
                let (ce_loss, kl_loss) = run_glimmer_tail_ce_kl_step_with_refs_on(
                    &tail,
                    &mut lora,
                    &mut opt,
                    &chunk,
                    &chunk_refs,
                    &scfg,
                    keep_lora.as_ref(),
                    orth_sub.as_ref(),
                    false,
                    backend.as_ref(),
                )?;
                steps += 1;
                if first_loss.is_none() {
                    first_loss = Some(ce_loss);
                }
                last_loss = ce_loss;
                eprintln!(
                    "glimmer-sft(tail@{split_layer}, {}) epoch={} step={} lr={:.2e} ce={ce_loss:.5} kl={kl_loss:.6} ({:.2}s)",
                    backend.name(),
                    epoch + 1,
                    steps,
                    scfg.lr,
                    t0.elapsed().as_secs_f64()
                );
            }
            if a.save_all_epochs {
                let ep_path = save_epoch_checkpoint(&lora, &a, epoch + 1)?;
                saved_epoch_paths.push(ep_path.display().to_string());
            }
            if !held_slice.is_empty() {
                let (h_ce, h_kl) = eval_tail_ce_kl(
                    &tail,
                    &held_slice,
                    &mut held_ref_caches,
                    &lora,
                    keep_lora.as_ref(),
                    backend.as_ref(),
                )?;
                let (b_min, b_max) = lora_b_l2_range(&lora);
                eprintln!(
                    "glimmer-sft(eval@epoch={}) held_rows={} held_ce={h_ce:.5} held_kl={h_kl:.6} B_l2=[{b_min:.4}, {b_max:.4}]",
                    epoch + 1,
                    held_slice.len()
                );
                eval_history.push(json!({
                    "epoch": epoch + 1,
                    "step": steps,
                    "lr": scfg.lr,
                    "held_loss": h_ce,
                    "held_ce": h_ce,
                    "held_kl": h_kl,
                    "b_l2_min": b_min,
                    "b_l2_max": b_max,
                }));
                let in_budget = a.max_held_kl.map(|cap| h_kl <= cap).unwrap_or(true);
                if in_budget {
                    let take = best_in_budget.as_ref().map(|b| h_ce < b.0).unwrap_or(true);
                    if take {
                        best_in_budget = Some((h_ce, h_kl, epoch + 1, lora.clone()));
                        if a.out.extension().is_some_and(|e| e == "safetensors") {
                            if let Some(parent) = a.out.parent().filter(|p| !p.as_os_str().is_empty()) {
                                std::fs::create_dir_all(parent)?;
                            }
                            save_lora_safetensors(&lora, &a.out)?;
                        } else {
                            save_lora_peft_dir(&lora, &a.out, Some(&a.model_dir.display().to_string()))?;
                        }
                    }
                }
                let take_fb = min_kl_fallback.as_ref().map(|b| h_kl < b.1).unwrap_or(true);
                if take_fb {
                    min_kl_fallback = Some((h_ce, h_kl, epoch + 1, lora.clone()));
                }
            }
        }
        if let Some((ce, kl, ep, chosen)) = best_in_budget.or(min_kl_fallback) {
            lora = chosen;
            selected_epoch = Some(ep);
            selected_held_ce = Some(ce);
            selected_held_kl = Some(kl);
        }
    } else {
        let rows_path = a
            .rows
            .as_deref()
            .context("either --rows or --hidden-cache is required")?;
        let mut rows = load_sit_rows_file(rows_path)?;
        if rows.is_empty() {
            bail!("no rows in {}", rows_path.display());
        }
        if a.shift_target_mask {
            shift_target_sup_masks(&mut rows)?;
        }
        n_rows = rows.len();
        let total_steps = rows.len().div_ceil(a.grad_accum) * a.epochs;
        let mut body = GlimmerBody::load_from_dir(&a.model_dir, cfg.clone())?;
        backend.as_ref().adopt_body(&mut body)?;
        for epoch in 0..a.epochs {
            for chunk in rows.chunks(a.grad_accum) {
                scfg.lr = scheduled_lr(a.lr, steps, total_steps, &lr_schedule, a.min_lr_ratio);
                let loss = if keep_lora.is_some() || orth_sub.is_some() || scfg.kl_beta > 0.0 || backend.name() != "cpu" {
                    let tail = GlimmerTail::from_body(&body, 0);
                    let cached: Vec<_> = chunk
                        .iter()
                        .map(|r| {
                            let h0 = crate::glimmer::body::forward_embed_norm(&cfg, &body.embed_tokens, &r.ids)?;
                            Ok(crate::glimmer::cache::CachedHiddenRow {
                                ids: r.ids.clone(),
                                loss_mask: r.loss_mask.clone(),
                                h_bf16: h0.into_iter().map(|v| half::bf16::from_f32(v as f32).to_bits()).collect(),
                            })
                        })
                        .collect::<Result<Vec<_>>>()?;
                    let (ce, _kl) = run_glimmer_tail_ce_kl_step_on(
                        &tail,
                        &mut lora,
                        &mut opt,
                        &cached,
                        &scfg,
                        keep_lora.as_ref(),
                        orth_sub.as_ref(),
                        false,
                        backend.as_ref(),
                    )?;
                    ce
                } else {
                    run_glimmer_sft_step(&body, &mut lora, &mut opt, chunk, &scfg)?
                };
                steps += 1;
                if first_loss.is_none() {
                    first_loss = Some(loss);
                }
                last_loss = loss;
                eprintln!(
                    "glimmer-sft({}) epoch={} step={} lr={:.2e} loss={loss:.5}",
                    backend.name(),
                    epoch + 1,
                    steps,
                    scfg.lr
                );
            }
            if a.save_all_epochs {
                let ep_path = save_epoch_checkpoint(&lora, &a, epoch + 1)?;
                saved_epoch_paths.push(ep_path.display().to_string());
            }
        }
    }

    let is_file_out = a.out.extension().is_some_and(|e| e == "safetensors");
    if is_file_out {
        if let Some(parent) = a.out.parent().filter(|p| !p.as_os_str().is_empty()) {
            std::fs::create_dir_all(parent)?;
        }
        save_lora_safetensors(&lora, &a.out)?;
    } else {
        save_lora_peft_dir(&lora, &a.out, Some(&a.model_dir.display().to_string()))?;
    }
    let out_gguf_sha = match a.out_gguf.as_deref() {
        Some(p) => Some(export_glimmer_lora_gguf(&lora, &a.gguf_arch, &a.gguf_name, p)?),
        None => None,
    };
    let (orth_read_overlap, orth_write_overlap) = orth_sub
        .as_ref()
        .map(|s| s.max_overlap(&lora))
        .unwrap_or((0.0, 0.0));
    let (b_l2_min, b_l2_max) = lora_b_l2_range(&lora);

    let report = json!({
        "ok": true,
        "verb": "glimmer-sft",
        "device": backend.name(),
        "model_dir": a.model_dir.display().to_string(),
        "rows": n_rows,
        "epochs": a.epochs,
        "steps": steps,
        "rank": a.rank,
        "alpha": a.alpha,
        "lr": a.lr,
        "lr_schedule": lr_schedule,
        "min_lr_ratio": a.min_lr_ratio,
        "kl_beta": a.kl_beta,
        "max_held_kl": a.max_held_kl,
        "save_all_epochs": a.save_all_epochs,
        "saved_epoch_paths": saved_epoch_paths,
        "selected_epoch": selected_epoch,
        "held_ce": selected_held_ce,
        "held_kl": selected_held_kl,
        "b_l2_min": b_l2_min,
        "b_l2_max": b_l2_max,
        "first_loss": first_loss.unwrap_or(0.0),
        "last_loss": last_loss,
        "shuffle": a.shuffle,
        "held_frac": a.held_frac,
        "row_range": a.row_range,
        "eval_history": eval_history,
        "layers": format!("{l_start}-{l_end}"),
        "o_proj_only": a.o_proj_only,
        "hidden_cache": a.hidden_cache.map(|p| p.display().to_string()),
        "keep_lora": a.keep_lora.map(|p| p.display().to_string()),
        "orth_extra": a.orth_extra.map(|p| p.display().to_string()),
        "orth_read_overlap": orth_read_overlap,
        "orth_write_overlap": orth_write_overlap,
        "out": a.out.display().to_string(),
        "out_gguf": a.out_gguf.map(|p| p.display().to_string()),
        "out_gguf_sha256": out_gguf_sha,
    });
    if !is_file_out {
        std::fs::write(a.out.join("REPORT.json"), serde_json::to_string_pretty(&report)?)?;
    }
    Ok(report)
}

fn read_proc_mem_mib() -> Option<(f64, f64)> {
    let text = std::fs::read_to_string("/proc/self/status").ok()?;
    let mut rss_kb = None;
    let mut hwm_kb = None;
    for line in text.lines() {
        if let Some(rest) = line.strip_prefix("VmRSS:") {
            rss_kb = rest.split_whitespace().next().and_then(|s| s.parse::<f64>().ok());
        } else if let Some(rest) = line.strip_prefix("VmHWM:") {
            hwm_kb = rest.split_whitespace().next().and_then(|s| s.parse::<f64>().ok());
        }
    }
    Some((rss_kb? / 1024.0, hwm_kb.unwrap_or(rss_kb?) / 1024.0))
}

pub fn run_full_sft_cli(a: GlimmerFullSftCli) -> Result<Value> {
    use crate::glimmer::body::{forward_embed_norm, tail_compute_ref_sup_in_on};
    use crate::glimmer::cache::CachedHiddenRow;
    use crate::glimmer::care_gate::{
        find_witness_overlapping_rows, load_row_families_masked, verify_presit_care_gate_masked,
        CareGateOptions,
    };
    use crate::glimmer::exl3::{
        DEFAULT_BTX3_MIXA_TARGET_BPW, DEFAULT_DENSE_MIXA_TARGET_BPW,
    };
    use crate::glimmer::loop_unfrozen::{
        eval_loop_unfrozen_passes_on, parse_loop_range, run_glimmer_loop_unfrozen_batch_step_on,
        GlimmerLoopCtrls, GlimmerLoopOpt, LoopUnfrozenStepConfig,
    };
    use crate::glimmer::unfrozen::{
        eval_tail_unfrozen_ce_kl_with_ref_on, restore_unfrozen_tail,
        run_glimmer_tail_unfrozen_batch_step_with_disk_on, save_unfrozen_tail_safetensors,
        snapshot_unfrozen_tail, verify_unfrozen_residency, DiskMasterLo, ExportSafetensorsReport,
        GlimmerUnfrozenAdaFactor, UnfrozenStepConfig, UnfrozenTailSnapshot, UnfrozenTargets,
    };
    use crate::keep::order::{cap_of, picked_for, FamilyCap};

    if a.epochs == 0 || a.grad_accum == 0 {
        bail!("--epochs and --grad-accum must both be >= 1");
    }
    if !(0.0..0.8).contains(&a.warmup_frac) {
        bail!("--warmup-frac must be in [0.0, 0.8), got {}", a.warmup_frac);
    }
    if !(0.0..=1.0).contains(&a.family_cap_share) {
        bail!("--family-cap-share must be in [0.0, 1.0], got {}", a.family_cap_share);
    }
    let lr_schedule = a.lr_schedule.trim().to_ascii_lowercase();
    if lr_schedule != "constant" && lr_schedule != "cosine" {
        bail!("--lr-schedule must be 'constant' or 'cosine', got '{}'", a.lr_schedule);
    }
    let cfg = GlimmerConfig::from_json_file(&a.model_dir.join("config.json"))?;
    let targets = UnfrozenTargets::from_spec(&a.targets)?;
    let loop_range_opt = match a.loop_layers.as_deref() {
        Some(lspec) => {
            if !(2..=4).contains(&a.loop_passes) {
                bail!("--loop-passes must be in 2..=4, got {}", a.loop_passes);
            }
            if a.loop_rank == 0 {
                bail!("--loop-rank must be >= 1");
            }
            Some(parse_loop_range(lspec, cfg.num_hidden_layers)?)
        }
        None => None,
    };

    // Load either pre-built hidden cache (`split_layer >= 1`) or pre-tokenized `--rows` (`split_layer = 0`),
    // streaming `embed_tokens` once and dropping its `2.51 GiB` BEFORE opening Vulkan / loading `GlimmerTail`.
    let (split_layer, mut cached_rows, row_slice) = if let Some(ref hc_dir) = a.hidden_cache {
        let (sl, mut crows) = load_hidden_cache(hc_dir)?;
        let rs = match a.row_range.as_deref() {
            Some(rr) => {
                let (r0, r1) = parse_layer_range(rr, crows.len())?;
                crows = crows.drain(r0..=r1).collect();
                Some((r0, r1))
            }
            None => None,
        };
        (sl, crows, rs)
    } else if let Some(ref rows_path) = a.rows {
        let mut sit_rows = load_sit_rows_file(rows_path)?;
        if a.shift_target_mask {
            shift_target_sup_masks(&mut sit_rows)?;
        }
        let rs = match a.row_range.as_deref() {
            Some(rr) => {
                let (r0, r1) = parse_layer_range(rr, sit_rows.len())?;
                sit_rows = sit_rows.drain(r0..=r1).collect();
                Some((r0, r1))
            }
            None => None,
        };
        if sit_rows.is_empty() {
            bail!("no rows in {}", rows_path.display());
        }
        let t_emb = std::time::Instant::now();
        let crows: Vec<CachedHiddenRow> = {
            let mut st = ShardedSafetensors::open_dir(&a.model_dir)?;
            let v = cfg.vocab_size;
            let h = cfg.hidden_size;
            let embed = Bf16Mat::from_bf16(
                v,
                h,
                st.read_bf16("model.language_model.embed_tokens.weight", &[v, h])?,
            );
            sit_rows
                .into_iter()
                .map(|r| {
                    let h0 = forward_embed_norm(&cfg, &embed, &r.ids)?;
                    let h_bf16: Vec<u16> =
                        h0.into_iter().map(|val| half::bf16::from_f32(val as f32).to_bits()).collect();
                    Ok(CachedHiddenRow {
                        ids: r.ids,
                        loss_mask: r.loss_mask,
                        h_bf16,
                    })
                })
                .collect::<Result<Vec<_>>>()?
        };
        eprintln!(
            "glimmer-full-sft: streamed embed_tokens (split_layer=0) for {} rows in {:.2}s and dropped 2.51GiB embed table",
            crows.len(),
            t_emb.elapsed().as_secs_f64()
        );
        (0usize, crows, rs)
    } else {
        bail!("either --hidden-cache or --rows must be supplied to glimmer-full-sft");
    };

    let (l_start, l_end) = match a.layers.as_deref() {
        Some(spec) => parse_layer_range(spec, cfg.num_hidden_layers)?,
        None => (split_layer, cfg.num_hidden_layers - 1),
    };
    if l_start < split_layer {
        bail!(
            "--layers starts at {l_start} but input starts at split_layer {split_layer}"
        );
    }
    if let Some((ls, le)) = loop_range_opt {
        if ls < split_layer || le > cfg.num_hidden_layers {
            bail!(
                "--loop-layers [{ls}..{le}) outside loaded model layers [{split_layer}..{})",
                cfg.num_hidden_layers
            );
        }
    }
    if cached_rows.is_empty() {
        bail!("no cached rows selected");
    }

    let mut keep_mask_opt: Option<Vec<bool>> = None;
    if a.drop_witness_overlaps {
        if let Some(ref src_p) = a.source_rows {
            if !a.witness_jsonl.is_empty() {
                let hits = find_witness_overlapping_rows(src_p, row_slice, &a.witness_jsonl, 0.50)?;
                if !hits.is_empty() {
                    let mut mask = vec![true; cached_rows.len()];
                    let mut dropped_ids = Vec::with_capacity(hits.len());
                    for (idx, id, ov) in hits {
                        if idx < mask.len() {
                            mask[idx] = false;
                            dropped_ids.push(format!("{id}({ov:.3})"));
                        }
                    }
                    cached_rows = cached_rows
                        .into_iter()
                        .enumerate()
                        .filter_map(|(i, r)| if mask[i] { Some(r) } else { None })
                        .collect();
                    eprintln!(
                        "glimmer-full-sft: decontaminated {} witness-overlapping row(s) before sit ({} clean rows remain): {}",
                        dropped_ids.len(),
                        cached_rows.len(),
                        dropped_ids.join(", ")
                    );
                    keep_mask_opt = Some(mask);
                }
            }
        }
    }
    if cached_rows.is_empty() {
        bail!("no cached rows remaining after witness-overlap decontamination");
    }

    // Pre-sit Care, BOS=200_000, supervised-close, adv > 0, poison, and witness 6-gram gate.
    // Runs BEFORE opening Vulkan or touching GPU memory; maps CareStopError -> exit code 5 in main.rs.
    let care_report = if !a.skip_care_gate {
        let care_opts = CareGateOptions {
            expected_bos_id: cfg.bos_token_id,
            care_words_path: a.care_words.clone(),
            witness_jsonl_paths: a.witness_jsonl.clone(),
            ..CareGateOptions::default()
        };
        match verify_presit_care_gate_masked(
            &cached_rows,
            a.source_rows.as_deref(),
            row_slice,
            keep_mask_opt.as_deref(),
            &care_opts,
        ) {
            Ok(rep) => {
                eprintln!(
                    "glimmer-full-sft: care_gate PASS (cached_rows={}, source_rows={}, violations=0)",
                    rep.checked_cached_rows,
                    rep.checked_source_rows
                );
                Some(rep)
            }
            Err(stop_err) => {
                let _ = std::fs::create_dir_all(&a.out);
                let _ = std::fs::write(
                    a.out.join("CARE_STOP.json"),
                    serde_json::to_string_pretty(&stop_err.report).unwrap_or_default(),
                );
                return Err(anyhow::Error::new(stop_err));
            }
        }
    } else {
        None
    };

    let all_families = if let Some(ref src_p) = a.source_rows {
        if a.family_cap_share > 0.0 {
            let fams = load_row_families_masked(src_p, row_slice, keep_mask_opt.as_deref())?;
            if fams.len() == cached_rows.len() {
                Some(fams)
            } else {
                bail!(
                    "--source-rows family count ({}) != selected cached_rows count ({})",
                    fams.len(),
                    cached_rows.len()
                );
            }
        } else {
            None
        }
    } else {
        None
    };

    let use_master_lo = !a.no_master_lo;
    let master_train_bpw = if use_master_lo { 32.0 } else { 16.0 };
    let active_gemm_bpw = 16.0;

    std::fs::create_dir_all(&a.out)?;
    let backend = OwnedBackend::open(&a.device)?;
    let t_load = std::time::Instant::now();
    let mut tail = GlimmerTail::load_from_dir_on(&a.model_dir, cfg.clone(), split_layer, backend.as_ref())?;
    verify_unfrozen_residency(&mut tail, l_start, l_end, &targets, backend.as_ref())?;
    let load_secs = t_load.elapsed().as_secs_f64();
    let vk_res_bytes = match &backend {
        OwnedBackend::Vulkan(vk) => vk.resident_bytes(),
        _ => 0,
    };
    let gpu_vram_gib = vk_res_bytes as f64 / (1024.0 * 1024.0 * 1024.0);
    if let Some((rss, hwm)) = read_proc_mem_mib() {
        eprintln!(
            "glimmer-full-sft: loaded tail@{split_layer} ({load_secs:.2}s) active_gemm={active_gemm_bpw:.2}bpw master_train={master_train_bpw:.2}bpw -> expected_deploy={:.3}bpw(dense)/{:.3}bpw(BTX-3E) gpu_vram={gpu_vram_gib:.2}GiB cpu_rss={:.2}GiB cpu_hwm={:.2}GiB",
            DEFAULT_DENSE_MIXA_TARGET_BPW,
            DEFAULT_BTX3_MIXA_TARGET_BPW,
            rss / 1024.0,
            hwm / 1024.0,
        );
    }

    let mut opt = GlimmerUnfrozenAdaFactor::new(
        &tail,
        l_start,
        l_end,
        targets.clone(),
        a.weight_decay,
        a.clip_threshold,
        a.seed,
    )?
    .with_master_lo(use_master_lo);
    let trainable_params = opt.trainable_params(&tail);
    let opt_state_bytes = opt.memory_bytes();

    let master_lo_path = a.out.join("master_lo.bin");
    let mut disk_lo: Option<DiskMasterLo> = if a.disk_master_lo && use_master_lo {
        let dlo = DiskMasterLo::new(&master_lo_path, &tail, &opt, true)?;
        eprintln!(
            "glimmer-full-sft: initialized NVMe DiskMasterLo ({:.2} GiB sparse file at {})",
            dlo.total_bytes() as f64 / (1024.0 * 1024.0 * 1024.0),
            master_lo_path.display()
        );
        Some(dlo)
    } else {
        None
    };

    let mut loop_state: Option<(GlimmerLoopCtrls, GlimmerLoopOpt)> = match loop_range_opt {
        Some((ls, le)) => {
            let ctrls = GlimmerLoopCtrls::init_closed(
                ls,
                le,
                a.loop_rank,
                cfg.hidden_size,
                a.seed.wrapping_add(0x4C4F_4F50),
            )?;
            let lopt = GlimmerLoopOpt::new(&ctrls, a.weight_decay, 1.0);
            eprintln!(
                "glimmer-full-sft: initialized closed GlimmerLoopCtrls block=[{ls}..{le}) passes={} rank={} params={} ({:.2} MiB) lr_loop={:.2e} w2={:.2}",
                a.loop_passes,
                a.loop_rank,
                ctrls.total_params(),
                (ctrls.total_params() * 4) as f64 / (1024.0 * 1024.0),
                a.lr_loop,
                a.loop_w2
            );
            Some((ctrls, lopt))
        }
        None => None,
    };

    let mut indices: Vec<usize> = (0..cached_rows.len()).collect();
    if a.shuffle || a.held_frac > 0.0 {
        deterministic_shuffle(&mut indices, a.seed);
    }
    let n_held = if a.held_frac > 0.0 && cached_rows.len() >= 4 {
        ((cached_rows.len() as f64 * a.held_frac).round() as usize).clamp(1, cached_rows.len() / 2)
    } else {
        0
    };
    let held_indices = indices[..n_held].to_vec();
    let train_indices = indices[n_held..].to_vec();
    if train_indices.is_empty() {
        bail!("zero training rows remaining after held_frac={}", a.held_frac);
    }
    let train_families: Vec<String> = match all_families {
        Some(ref fams) => train_indices.iter().map(|&i| fams[i].clone()).collect(),
        None => Vec::new(),
    };

    let need_ref = a.kl_beta > 0.0 || !held_indices.is_empty() || loop_state.is_some();
    // Store precomputed vanilla reference hidden states in BF16 (50% less RAM than f32),
    // persisted to `<out>/ref_cache_bf16.bin` so restarts skip the 27-min 52L reference sweep.
    let mut ref_cache_bf16: Vec<Option<Vec<u16>>> = vec![None; cached_rows.len()];
    if need_ref {
        let ref_bin_path = a.out.join("ref_cache_bf16.bin");
        let h_dim = tail.cfg.hidden_size;
        let expected_lens: Vec<usize> = cached_rows
            .iter()
            .map(|r| {
                let n_sup = (0..r.ids.len().saturating_sub(1))
                    .filter(|&p| r.loss_mask[p])
                    .count();
                n_sup * h_dim
            })
            .collect();
        let mut loaded_from_disk = false;
        if ref_bin_path.is_file() {
            let t_rd = std::time::Instant::now();
            if let Ok(bytes) = std::fs::read(&ref_bin_path) {
                if bytes.len() >= 16 && &bytes[0..8] == b"GREFBF16" {
                    let n_saved = u64::from_le_bytes(bytes[8..16].try_into().unwrap()) as usize;
                    if n_saved == cached_rows.len() {
                        let mut cur = 16usize;
                        let mut ok_all = true;
                        let mut tmp_slots = Vec::with_capacity(n_saved);
                        for &exp_len in &expected_lens {
                            if cur + 8 > bytes.len() {
                                ok_all = false;
                                break;
                            }
                            let len_u16 =
                                u64::from_le_bytes(bytes[cur..cur + 8].try_into().unwrap()) as usize;
                            cur += 8;
                            if len_u16 != exp_len || cur + len_u16 * 2 > bytes.len() {
                                ok_all = false;
                                break;
                            }
                            let vec_u16: Vec<u16> = bytes[cur..cur + len_u16 * 2]
                                .chunks_exact(2)
                                .map(|c| u16::from_le_bytes([c[0], c[1]]))
                                .collect();
                            cur += len_u16 * 2;
                            tmp_slots.push(Some(vec_u16));
                        }
                        if ok_all && cur == bytes.len() {
                            ref_cache_bf16 = tmp_slots;
                            loaded_from_disk = true;
                            eprintln!(
                                "glimmer-full-sft: reloaded {} cached BF16 vanilla ref rows from {} in {:.2}s",
                                cached_rows.len(),
                                ref_bin_path.display(),
                                t_rd.elapsed().as_secs_f64()
                            );
                        }
                    }
                }
            }
        }
        if !loaded_from_disk {
            let t_ref = std::time::Instant::now();
            for (ri, r) in cached_rows.iter().enumerate() {
                let h0: Vec<f64> = r
                    .h_bf16
                    .iter()
                    .map(|&b| half::bf16::from_bits(b).to_f32() as f64)
                    .collect();
                let rsi = tail_compute_ref_sup_in_on(
                    &tail.cfg,
                    tail.start_layer,
                    &tail.layers,
                    &tail.output_norm,
                    &r.ids,
                    &r.loss_mask,
                    &h0,
                    None,
                    backend.as_ref(),
                )?;
                let bf16_vec: Vec<u16> =
                    rsi.into_iter().map(|v| half::bf16::from_f32(v).to_bits()).collect();
                ref_cache_bf16[ri] = Some(bf16_vec);
            }
            eprintln!(
                "glimmer-full-sft: precomputed {} BF16 vanilla ref rows in {:.2}s",
                cached_rows.len(),
                t_ref.elapsed().as_secs_f64()
            );
            let total_u16: usize = expected_lens.iter().sum();
            let mut out_bytes = Vec::with_capacity(16 + cached_rows.len() * 8 + total_u16 * 2);
            out_bytes.extend_from_slice(b"GREFBF16");
            out_bytes.extend_from_slice(&(cached_rows.len() as u64).to_le_bytes());
            for slot in &ref_cache_bf16 {
                let v = slot.as_deref().unwrap_or(&[]);
                out_bytes.extend_from_slice(&(v.len() as u64).to_le_bytes());
                for &u in v {
                    out_bytes.extend_from_slice(&u.to_le_bytes());
                }
            }
            let tmp_p = a.out.join("ref_cache_bf16.bin.tmp");
            if std::fs::write(&tmp_p, &out_bytes).is_ok() {
                let _ = std::fs::rename(&tmp_p, &ref_bin_path);
            }
        }
    }

    let decode_ref = |slot: &Option<Vec<u16>>| -> Option<Vec<f32>> {
        slot.as_ref().map(|v| v.iter().map(|&b| half::bf16::from_bits(b).to_f32()).collect())
    };

    // Mandatory closed-init identity check when `GlimmerLoopCtrls` is enabled.
    if let Some((ref ctrls, _)) = loop_state {
        let probe_ri = held_indices.first().copied().unwrap_or(train_indices[0]);
        let probe_ref = decode_ref(&ref_cache_bf16[probe_ri]);
        let init_ev = eval_loop_unfrozen_passes_on(
            &tail,
            ctrls,
            &cached_rows[probe_ri],
            a.loop_passes,
            probe_ref.as_deref(),
            backend.as_ref(),
        )?;
        let d12 = (init_ev.ce_p2 - init_ev.ce_p1).abs();
        let d13 = (init_ev.ce_p3 - init_ev.ce_p1).abs();
        if d12 > 1e-4 || d13 > 1e-4 || init_ev.kl_p3 > 1e-3 {
            bail!(
                "CLOSED_INIT_FAILED on row {probe_ri}: ce_p1={:.6} ce_p2={:.6} ce_p3={:.6} kl_p3={:.6e}",
                init_ev.ce_p1,
                init_ev.ce_p2,
                init_ev.ce_p3,
                init_ev.kl_p3
            );
        }
        eprintln!(
            "glimmer-full-sft: CLOSED_INIT_OK row={probe_ri} ce_p1={:.6} ce_p2={:.6} ce_p3={:.6} kl_p3={:.6e}",
            init_ev.ce_p1,
            init_ev.ce_p2,
            init_ev.ce_p3,
            init_ev.kl_p3
        );
    }

    let eval_held = |tail: &GlimmerTail,
                     ctrls_opt: Option<&GlimmerLoopCtrls>,
                     ref_cache: &[Option<Vec<u16>>]|
     -> Result<(f64, f64, usize, Option<Value>)> {
        if let Some(ctrls) = ctrls_opt {
            let mut ce1_sum = 0.0f64;
            let mut ce2_sum = 0.0f64;
            let mut ce3_sum = 0.0f64;
            let mut kl1_sum = 0.0f64;
            let mut kl2_sum = 0.0f64;
            let mut kl3_sum = 0.0f64;
            let mut tok_sum = 0usize;
            for &ri in &held_indices {
                let ref_f32 = decode_ref(&ref_cache[ri]);
                let ev = eval_loop_unfrozen_passes_on(
                    tail,
                    ctrls,
                    &cached_rows[ri],
                    a.loop_passes,
                    ref_f32.as_deref(),
                    backend.as_ref(),
                )?;
                let w = ev.n_sup as f64;
                ce1_sum += ev.ce_p1 * w;
                ce2_sum += ev.ce_p2 * w;
                ce3_sum += ev.ce_p3 * w;
                kl1_sum += ev.kl_p1 * w;
                kl2_sum += ev.kl_p2 * w;
                kl3_sum += ev.kl_p3 * w;
                tok_sum += ev.n_sup;
            }
            if tok_sum == 0 {
                return Ok((0.0, 0.0, 0, None));
            }
            let inv = 1.0 / (tok_sum as f64);
            let ce1 = ce1_sum * inv;
            let ce2 = ce2_sum * inv;
            let ce3 = ce3_sum * inv;
            let kl1 = kl1_sum * inv;
            let kl2 = kl2_sum * inv;
            let kl3 = kl3_sum * inv;
            let gstats = ctrls.stats();
            let mean_gain_rms = gstats.iter().map(|s| s.gain_rms).sum::<f64>() / gstats.len().max(1) as f64;
            let mean_forget_rms = gstats.iter().map(|s| s.forget_rms).sum::<f64>() / gstats.len().max(1) as f64;
            let mean_query_frob = gstats.iter().map(|s| s.query_frob).sum::<f64>() / gstats.len().max(1) as f64;
            let extra = json!({
                "ce_p1": ce1,
                "ce_p2": ce2,
                "ce_p3": ce3,
                "ce_delta_3_minus_2": ce3 - ce2,
                "kl_p1": kl1,
                "kl_p2": kl2,
                "kl_p3": kl3,
                "mean_gain_rms": mean_gain_rms,
                "mean_forget_rms": mean_forget_rms,
                "mean_query_frob": mean_query_frob,
            });
            Ok((ce3, kl3, tok_sum, Some(extra)))
        } else {
            let mut ce_sum = 0.0f64;
            let mut kl_sum = 0.0f64;
            let mut tok_sum = 0usize;
            for &ri in &held_indices {
                let ref_f32 = decode_ref(&ref_cache[ri]);
                let (ce, kl, n_sup) = eval_tail_unfrozen_ce_kl_with_ref_on(
                    tail,
                    &cached_rows[ri],
                    ref_f32.as_deref(),
                    backend.as_ref(),
                )?;
                ce_sum += ce * (n_sup as f64);
                kl_sum += kl * (n_sup as f64);
                tok_sum += n_sup;
            }
            if tok_sum == 0 {
                Ok((0.0, 0.0, 0, None))
            } else {
                Ok((ce_sum / tok_sum as f64, kl_sum / tok_sum as f64, tok_sum, None))
            }
        }
    };

    let save_loop_artifacts = |ctrls: &GlimmerLoopCtrls| -> Result<Option<String>> {
        ctrls.save_safetensors(&a.out.join("loop_ctrls.safetensors"))?;
        if let Some(ref exp_dir) = a.export_dir {
            std::fs::create_dir_all(exp_dir)?;
            ctrls.save_safetensors(&exp_dir.join("loop_ctrls.safetensors"))?;
        }
        if let Some(ref gguf_p) = a.out_loop_gguf {
            let sha = ctrls.export_sidecar_gguf(gguf_p, &a.gguf_arch, a.loop_passes as u32)?;
            Ok(Some(sha))
        } else {
            Ok(None)
        }
    };

    let track_ckpt = !held_indices.is_empty()
        && (a.max_held_kl.is_some() || a.early_stop_kl.is_some() || a.epochs > 1);
    // For whole-52L sits (`> 16 GiB` BF16 trainable weights or `--disk-master-lo`), export best-in-budget
    // checkpoints directly to disk shard-by-shard (`0 GiB` RAM snapshot overhead) instead of holding a
    // `46.87 GiB` `UnfrozenTailSnapshot` in host RAM!
    let direct_disk_ckpt = a.disk_master_lo || (trainable_params.saturating_mul(2) > (16usize << 30));
    let mut best_ram_ckpt: Option<(
        bool,
        f64,
        f64,
        usize,
        UnfrozenTailSnapshot,
        Option<GlimmerLoopCtrls>,
    )> = None;
    let mut best_disk_meta: Option<(bool, f64, f64, usize)> = None;
    let mut disk_exported_report: Option<ExportSafetensorsReport> = None;
    let mut loop_gguf_sha256: Option<String> = None;

    let mut eval_history: Vec<Value> = Vec::new();
    if !held_indices.is_empty() {
        let (hce, hkl, htok, loop_ev) = eval_held(
            &tail,
            loop_state.as_ref().map(|(c, _)| c),
            &ref_cache_bf16,
        )?;
        if let Some(ref lev) = loop_ev {
            eprintln!(
                "glimmer-full-sft ep=0 held_ce_p1={:.6} held_ce_p2={:.6} held_ce_p3={hce:.6} held_kl_p3={hkl:.6} held_toks={htok}",
                lev["ce_p1"].as_f64().unwrap_or(hce),
                lev["ce_p2"].as_f64().unwrap_or(hce),
            );
        } else {
            eprintln!("glimmer-full-sft ep=0 held_ce={hce:.6} held_kl={hkl:.6} held_toks={htok}");
        }
        eval_history.push(json!({
            "epoch": 0,
            "held_ce": hce,
            "held_kl": hkl,
            "held_toks": htok,
            "loop_eval": loop_ev,
        }));
        if track_ckpt && !direct_disk_ckpt && (a.max_held_kl.is_some() || a.early_stop_kl.is_some()) {
            let snap0 = snapshot_unfrozen_tail(&tail, &opt, backend.as_ref(), false)?;
            let c0 = loop_state.as_ref().map(|(c, _)| c.clone());
            best_ram_ckpt = Some((false, hce, hkl, 0, snap0, c0));
        }
    }

    let eff_batch = a.grad_accum.min(train_indices.len()).max(1);
    let steps_per_epoch = train_indices.len().div_ceil(eff_batch);
    let total_steps = steps_per_epoch * a.epochs;
    let fam_cap_n = cap_of(eff_batch, a.family_cap_share);
    let use_picked_order = a.shuffle || (fam_cap_n > 0 && !train_families.is_empty());

    let mut step_idx = 0usize;
    let mut last_completed_epoch = 0usize;
    let mut early_stopped = false;
    let mut cpu_dw_scratch = Vec::<f32>::new();
    let mut total_sup_toks = 0usize;
    let mut total_seq_toks = 0usize;
    let mut first_loss = None;
    let mut last_loss = 0.0f64;
    let mut peak_rss_mib = 0.0f64;
    let t_train = std::time::Instant::now();

    for epoch in 1..=a.epochs {
        let mut ep_ce = 0.0f64;
        let mut ep_kl = 0.0f64;
        let mut ep_sup = 0usize;
        for step_in_ep in 0..steps_per_epoch {
            let batch_indices: Vec<usize> = if use_picked_order {
                let fcap = if fam_cap_n > 0 && !train_families.is_empty() {
                    FamilyCap {
                        family: &train_families,
                        cap: fam_cap_n,
                    }
                } else {
                    FamilyCap::NONE
                };
                let local_picks = picked_for(
                    train_indices.len(),
                    (step_idx + 1) as u64,
                    eff_batch,
                    a.seed as i64,
                    None,
                    &fcap,
                );
                local_picks.into_iter().map(|li| train_indices[li]).collect()
            } else {
                let c0 = step_in_ep * eff_batch;
                let c1 = (c0 + eff_batch).min(train_indices.len());
                train_indices[c0..c1].to_vec()
            };

            let lr_now = scheduled_lr_with_warmup(
                a.lr,
                step_idx,
                total_steps,
                &lr_schedule,
                a.warmup_frac,
                a.min_lr_ratio,
            );
            let lr_loop_now = scheduled_lr_with_warmup(
                a.lr_loop,
                step_idx,
                total_steps,
                &lr_schedule,
                a.warmup_frac,
                a.min_lr_ratio,
            );
            let decoded_refs: Vec<Option<Vec<f32>>> = batch_indices
                .iter()
                .map(|&ri| decode_ref(&ref_cache_bf16[ri]))
                .collect();
            let batch_rows: Vec<&CachedHiddenRow> = batch_indices
                .iter()
                .map(|&ri| &cached_rows[ri])
                .collect();
            let batch_ref_slices: Vec<Option<&[f32]>> =
                decoded_refs.iter().map(|r| r.as_deref()).collect();
            let batch_seq_toks: usize = batch_indices.iter().map(|&ri| cached_rows[ri].ids.len()).sum();

            let t_step = std::time::Instant::now();
            if let Some((ref mut ctrls, ref mut lopt)) = loop_state {
                let lcfg = LoopUnfrozenStepConfig {
                    lr_body: lr_now,
                    lr_loop: lr_loop_now,
                    kl_beta: a.kl_beta,
                    passes: a.loop_passes,
                    w2: a.loop_w2,
                    need_kl_metric: need_ref,
                };
                let lm = run_glimmer_loop_unfrozen_batch_step_on(
                    &mut tail,
                    ctrls,
                    &batch_rows,
                    &mut opt,
                    lopt,
                    &lcfg,
                    &batch_ref_slices,
                    backend.as_ref(),
                    disk_lo.as_mut(),
                    &mut cpu_dw_scratch,
                )?;
                drop(batch_ref_slices);
                drop(decoded_refs);
                let dt = t_step.elapsed().as_secs_f64();
                if first_loss.is_none() {
                    first_loss = Some(lm.ce_p3);
                }
                last_loss = lm.ce_p3;
                ep_ce += lm.ce_p3 * (lm.n_sup as f64);
                ep_kl += lm.kl_p3 * (lm.n_sup as f64);
                ep_sup += lm.n_sup;
                total_sup_toks += lm.n_sup;
                total_seq_toks += batch_seq_toks;
                step_idx += 1;

                let lo_gib = match &backend {
                    OwnedBackend::Vulkan(vk) => vk.ada_w_lo_bytes() as f64 / (1024.0 * 1024.0 * 1024.0),
                    _ => 0.0,
                };
                let mem_str = if let Some((rss, hwm)) = read_proc_mem_mib() {
                    if hwm > peak_rss_mib {
                        peak_rss_mib = hwm;
                    }
                    format!(
                        " gpu_vram={:.2}G(lo={:.2}G) cpu_rss={:.2}G cpu_hwm={:.2}G",
                        gpu_vram_gib + lo_gib,
                        lo_gib,
                        rss / 1024.0,
                        hwm / 1024.0
                    )
                } else {
                    String::new()
                };
                eprintln!(
                    "glimmer-full-sft(loop) ep={epoch}/{} step={step_idx}/{total_steps} rows={:?} toks={batch_seq_toks} sup={} lr={lr_now:.3e} lrl={lr_loop_now:.3e} ce2={:.6} ce3={:.6} kl3={:.6} grms={:.3e} clip={:.3} lgn={:.3e} dt={dt:.2}s{mem_str}",
                    a.epochs,
                    batch_indices,
                    lm.n_sup,
                    lm.ce_p2,
                    lm.ce_p3,
                    lm.kl_p3,
                    lm.mean_body_grad_rms,
                    lm.mean_body_clip_scale,
                    lm.loop_grad_norm,
                );
            } else {
                let scfg = UnfrozenStepConfig {
                    lr: lr_now,
                    kl_beta: a.kl_beta,
                    need_kl_metric: need_ref,
                };
                let m = run_glimmer_tail_unfrozen_batch_step_with_disk_on(
                    &mut tail,
                    &batch_rows,
                    &mut opt,
                    &scfg,
                    &batch_ref_slices,
                    backend.as_ref(),
                    disk_lo.as_mut(),
                    &mut cpu_dw_scratch,
                )?;
                drop(batch_ref_slices);
                drop(decoded_refs);
                let dt = t_step.elapsed().as_secs_f64();
                if first_loss.is_none() {
                    first_loss = Some(m.ce_loss);
                }
                last_loss = m.ce_loss;
                ep_ce += m.ce_loss * (m.n_sup as f64);
                ep_kl += m.kl_loss * (m.n_sup as f64);
                ep_sup += m.n_sup;
                total_sup_toks += m.n_sup;
                total_seq_toks += batch_seq_toks;
                step_idx += 1;

                let lo_gib = match &backend {
                    OwnedBackend::Vulkan(vk) => vk.ada_w_lo_bytes() as f64 / (1024.0 * 1024.0 * 1024.0),
                    _ => 0.0,
                };
                let mem_str = if let Some((rss, hwm)) = read_proc_mem_mib() {
                    if hwm > peak_rss_mib {
                        peak_rss_mib = hwm;
                    }
                    format!(
                        " gpu_vram={:.2}G(lo={:.2}G) cpu_rss={:.2}G cpu_hwm={:.2}G",
                        gpu_vram_gib + lo_gib,
                        lo_gib,
                        rss / 1024.0,
                        hwm / 1024.0
                    )
                } else {
                    String::new()
                };
                eprintln!(
                    "glimmer-full-sft ep={epoch}/{} step={step_idx}/{total_steps} rows={:?} toks={batch_seq_toks} sup={} lr={lr_now:.3e} ce={:.6} kl={:.6} grms={:.3e} clip={:.3} dt={dt:.2}s{mem_str}",
                    a.epochs,
                    batch_indices,
                    m.n_sup,
                    m.ce_loss,
                    m.kl_loss,
                    m.mean_grad_rms,
                    m.mean_clip_scale,
                );
            }
        }
        last_completed_epoch = epoch;
        let mean_ce = if ep_sup > 0 { ep_ce / ep_sup as f64 } else { 0.0 };
        let mean_kl = if ep_sup > 0 { ep_kl / ep_sup as f64 } else { 0.0 };
        if !held_indices.is_empty() {
            let (hce, hkl, htok, loop_ev) = eval_held(
                &tail,
                loop_state.as_ref().map(|(c, _)| c),
                &ref_cache_bf16,
            )?;
            if let Some(ref lev) = loop_ev {
                eprintln!(
                    "glimmer-full-sft ep={epoch} train_ce3={mean_ce:.6} train_kl3={mean_kl:.6} held_ce1={:.6} held_ce2={:.6} held_ce3={hce:.6} held_3m2={:+.6} held_kl3={hkl:.6} gain_rms={:.4e} forget_rms={:.4e} held_toks={htok}",
                    lev["ce_p1"].as_f64().unwrap_or(hce),
                    lev["ce_p2"].as_f64().unwrap_or(hce),
                    lev["ce_delta_3_minus_2"].as_f64().unwrap_or(0.0),
                    lev["mean_gain_rms"].as_f64().unwrap_or(0.0),
                    lev["mean_forget_rms"].as_f64().unwrap_or(0.0),
                );
            } else {
                eprintln!(
                    "glimmer-full-sft ep={epoch} train_ce={mean_ce:.6} train_kl={mean_kl:.6} held_ce={hce:.6} held_kl={hkl:.6} held_toks={htok}"
                );
            }
            eval_history.push(json!({
                "epoch": epoch,
                "train_ce": mean_ce,
                "train_kl": mean_kl,
                "held_ce": hce,
                "held_kl": hkl,
                "held_toks": htok,
                "loop_eval": loop_ev,
            }));
            let over_early_stop = a.early_stop_kl.is_some_and(|es_cap| hkl > es_cap);
            if track_ckpt {
                let in_budget = a.max_held_kl.map(|cap| hkl <= cap).unwrap_or(true);
                if direct_disk_ckpt {
                    let should_take = !over_early_stop
                        && match best_disk_meta {
                            None => true,
                            Some((prev_in_b, prev_ce, prev_kl, _)) => {
                                if in_budget {
                                    !prev_in_b || hce < prev_ce
                                } else if !prev_in_b {
                                    hkl < prev_kl
                                } else {
                                    false
                                }
                            }
                        };
                    if should_take {
                        best_disk_meta = Some((in_budget, hce, hkl, epoch));
                        if let Some(ref exp_dir) = a.export_dir {
                            let t_exp = std::time::Instant::now();
                            let rep = save_unfrozen_tail_safetensors(
                                &a.model_dir,
                                exp_dir,
                                &tail,
                                l_start,
                                l_end,
                                &targets,
                            )?;
                            eprintln!(
                                "glimmer-full-sft: saved best disk checkpoint ep={epoch} ({} tensors) in {:.2}s",
                                rep.updated_tensors,
                                t_exp.elapsed().as_secs_f64()
                            );
                            disk_exported_report = Some(rep);
                        }
                        if let Some((ref ctrls, _)) = loop_state {
                            loop_gguf_sha256 = save_loop_artifacts(ctrls)?;
                        }
                    }
                } else {
                    let should_take = match &best_ram_ckpt {
                        None => true,
                        Some((prev_trained_in_budget, prev_ce, prev_kl, _prev_ep, _, _)) => {
                            if in_budget {
                                !*prev_trained_in_budget || hce < *prev_ce
                            } else if !*prev_trained_in_budget {
                                hkl < *prev_kl
                            } else {
                                false
                            }
                        }
                    };
                    if should_take {
                        drop(best_ram_ckpt.take());
                        let snap = snapshot_unfrozen_tail(&tail, &opt, backend.as_ref(), false)?;
                        let c_snap = loop_state.as_ref().map(|(c, _)| c.clone());
                        best_ram_ckpt = Some((in_budget, hce, hkl, epoch, snap, c_snap));
                    }
                }
            }
            if let Some(es_cap) = a.early_stop_kl {
                if hkl > es_cap {
                    eprintln!(
                        "glimmer-full-sft: early-stopping at ep={epoch} (held_kl={hkl:.6} > --early-stop-kl {es_cap:.6})"
                    );
                    early_stopped = true;
                    break;
                }
            }
        } else {
            eval_history.push(json!({
                "epoch": epoch,
                "train_ce": mean_ce,
                "train_kl": mean_kl,
            }));
        }
    }
    let train_secs = t_train.elapsed().as_secs_f64();

    let vk_lo_bytes = match &backend {
        OwnedBackend::Vulkan(vk) => vk.ada_w_lo_bytes(),
        _ => 0,
    };
    let disk_lo_bytes = disk_lo.as_ref().map_or(0u64, |d| d.total_bytes());
    drop(disk_lo);
    if master_lo_path.is_file() {
        let _ = std::fs::remove_file(&master_lo_path);
    }

    let mut selected_epoch = Some(last_completed_epoch);
    let mut selected_held_ce = None;
    let mut selected_held_kl = None;
    let mut rolled_back = false;
    if direct_disk_ckpt {
        if let Some((_in_b, b_ce, b_kl, b_ep)) = best_disk_meta {
            selected_epoch = Some(b_ep);
            selected_held_ce = Some(b_ce);
            selected_held_kl = Some(b_kl);
            if b_ep != last_completed_epoch {
                rolled_back = true;
                eprintln!(
                    "glimmer-full-sft: retained on-disk best checkpoint ep={b_ep} (held_ce={b_ce:.6}, held_kl={b_kl:.6})"
                );
            }
        }
    } else if let Some((_in_b, b_ce, b_kl, b_ep, ref snap, ref c_snap)) = best_ram_ckpt {
        selected_epoch = Some(b_ep);
        selected_held_ce = Some(b_ce);
        selected_held_kl = Some(b_kl);
        if b_ep != last_completed_epoch {
            restore_unfrozen_tail(&mut tail, &mut opt, snap, backend.as_ref())?;
            if let (Some((ref mut ctrls, _)), Some(ref saved_c)) = (loop_state.as_mut(), c_snap) {
                *ctrls = saved_c.clone();
            }
            rolled_back = true;
            eprintln!(
                "glimmer-full-sft: rolled back weights to best checkpoint ep={b_ep} (held_ce={b_ce:.6}, held_kl={b_kl:.6})"
            );
        }
    }
    drop(best_ram_ckpt);

    // Release reusable GPU training scratch + ref cache before shard export.
    drop(ref_cache_bf16);
    drop(cpu_dw_scratch);
    if let OwnedBackend::Vulkan(ref vk) = backend {
        vk.release_train_scratch();
    }

    let export_report = if let Some(rep) = disk_exported_report {
        Some(rep)
    } else if let Some(ref exp_dir) = a.export_dir {
        let t_exp = std::time::Instant::now();
        let rep = save_unfrozen_tail_safetensors(&a.model_dir, exp_dir, &tail, l_start, l_end, &targets)?;
        eprintln!(
            "glimmer-full-sft: exported {} tensors ({} rewritten shards, {} hardlinked) in {:.2}s",
            rep.updated_tensors,
            rep.rewritten_shards.len(),
            rep.hardlinked_shards.len(),
            t_exp.elapsed().as_secs_f64()
        );
        Some(rep)
    } else {
        None
    };

    if loop_gguf_sha256.is_none() {
        if let Some((ref ctrls, _)) = loop_state {
            if !(direct_disk_ckpt && rolled_back) {
                loop_gguf_sha256 = save_loop_artifacts(ctrls)?;
            }
        }
    }

    let loop_summary = loop_state.as_ref().map(|(ctrls, _)| {
        json!({
            "start": ctrls.start,
            "end": ctrls.end,
            "passes": a.loop_passes,
            "rank": ctrls.rank,
            "w2": a.loop_w2,
            "lr_loop": a.lr_loop,
            "total_params": ctrls.total_params(),
            "safetensors": a.out.join("loop_ctrls.safetensors").display().to_string(),
            "out_loop_gguf": a.out_loop_gguf.as_ref().map(|p| p.display().to_string()),
            "out_loop_gguf_sha256": loop_gguf_sha256,
            "gguf_arch": a.gguf_arch,
        })
    });

    let report = json!({
        "backend": backend.name(),
        "model_dir": a.model_dir.display().to_string(),
        "hidden_cache": a.hidden_cache.as_ref().map(|p| p.display().to_string()),
        "rows": a.rows.as_ref().map(|p| p.display().to_string()),
        "split_layer": split_layer,
        "layers": format!("{l_start}-{l_end}"),
        "targets": a.targets,
        "loop": loop_summary,
        "active_gemm_bpw": active_gemm_bpw,
        "master_train_bpw": master_train_bpw,
        "train_bpw": master_train_bpw,
        "use_master_lo": use_master_lo,
        "disk_master_lo": a.disk_master_lo,
        "disk_master_lo_bytes": disk_lo_bytes,
        "expected_deploy_dense_mixa_bpw": DEFAULT_DENSE_MIXA_TARGET_BPW,
        "expected_deploy_btx3_mixa_bpw": DEFAULT_BTX3_MIXA_TARGET_BPW,
        "grad_accum": eff_batch,
        "family_cap_share": a.family_cap_share,
        "max_held_kl": a.max_held_kl,
        "early_stop_kl": a.early_stop_kl,
        "early_stopped": early_stopped,
        "rolled_back": rolled_back,
        "selected_epoch": selected_epoch,
        "selected_held_ce": selected_held_ce,
        "selected_held_kl": selected_held_kl,
        "care_gate": care_report,
        "trainable_params": trainable_params,
        "opt_state_bytes": opt_state_bytes,
        "gpu_vram_bytes": vk_res_bytes + vk_lo_bytes,
        "vk_resident_bytes": vk_res_bytes,
        "vk_master_lo_bytes": vk_lo_bytes,
        "peak_cpu_rss_mib": peak_rss_mib,
        "peak_rss_mib": peak_rss_mib,
        "train_rows": train_indices.len(),
        "held_rows": held_indices.len(),
        "epochs": a.epochs,
        "steps": step_idx,
        "total_seq_toks": total_seq_toks,
        "total_sup_toks": total_sup_toks,
        "load_secs": load_secs,
        "train_secs": train_secs,
        "seq_toks_per_sec": if train_secs > 0.0 { total_seq_toks as f64 / train_secs } else { 0.0 },
        "first_loss": first_loss,
        "last_loss": last_loss,
        "kl_beta": a.kl_beta,
        "lr": a.lr,
        "lr_loop": a.lr_loop,
        "lr_schedule": lr_schedule,
        "warmup_frac": a.warmup_frac,
        "min_lr_ratio": a.min_lr_ratio,
        "eval_history": eval_history,
        "export": export_report,
    });
    std::fs::write(a.out.join("REPORT.json"), serde_json::to_string_pretty(&report)?)?;
    Ok(report)
}

fn scheduled_lr(
    base_lr: f64,
    step_idx: usize,
    total_steps: usize,
    schedule: &str,
    min_lr_ratio: f64,
) -> f64 {
    scheduled_lr_with_warmup(base_lr, step_idx, total_steps, schedule, 0.0, min_lr_ratio)
}

fn scheduled_lr_with_warmup(
    base_lr: f64,
    step_idx: usize,
    total_steps: usize,
    schedule: &str,
    warmup_frac: f64,
    min_lr_ratio: f64,
) -> f64 {
    if total_steps <= 1 {
        return base_lr;
    }
    let warmup_steps = if warmup_frac > 0.0 {
        ((total_steps as f64) * warmup_frac).round() as usize
    } else {
        0
    };
    if warmup_steps >= 1 && step_idx < warmup_steps {
        return base_lr * ((step_idx + 1) as f64 / ((warmup_steps + 1) as f64));
    }
    if schedule != "cosine" {
        return base_lr;
    }
    let post_steps = total_steps.saturating_sub(warmup_steps);
    if post_steps <= 1 {
        return base_lr;
    }
    let post_idx = step_idx.saturating_sub(warmup_steps);
    let frac = (post_idx as f64 / (post_steps - 1) as f64).clamp(0.0, 1.0);
    let mult = min_lr_ratio + 0.5 * (1.0 - min_lr_ratio) * (1.0 + (std::f64::consts::PI * frac).cos());
    base_lr * mult
}

fn save_epoch_checkpoint(lora: &GlimmerLora, a: &GlimmerSftCli, epoch: usize) -> Result<PathBuf> {
    let ep_out = if a.out.extension().is_some_and(|e| e == "safetensors") {
        let stem = a.out.file_stem().and_then(|s| s.to_str()).unwrap_or("adapter");
        let name = format!("{stem}.ep{epoch}.safetensors");
        match a.out.parent().filter(|p| !p.as_os_str().is_empty()) {
            Some(p) => {
                std::fs::create_dir_all(p)?;
                p.join(name)
            }
            None => PathBuf::from(name),
        }
    } else {
        a.out.join(format!("ep{epoch}"))
    };
    if ep_out.extension().is_some_and(|e| e == "safetensors") {
        save_lora_safetensors(lora, &ep_out)?;
    } else {
        save_lora_peft_dir(lora, &ep_out, Some(&a.model_dir.display().to_string()))?;
    }
    if let Some(gguf_path) = a.out_gguf.as_deref() {
        let stem = gguf_path.file_stem().and_then(|s| s.to_str()).unwrap_or("adapter");
        let ep_gguf = match gguf_path.parent().filter(|p| !p.as_os_str().is_empty()) {
            Some(p) => p.join(format!("{stem}.ep{epoch}.gguf")),
            None => PathBuf::from(format!("{stem}.ep{epoch}.gguf")),
        };
        export_glimmer_lora_gguf(lora, &a.gguf_arch, &format!("{} ep{epoch}", a.gguf_name), &ep_gguf)?;
    }
    Ok(ep_out)
}

fn lora_b_l2_range(lora: &GlimmerLora) -> (f64, f64) {
    let mut min_n = f64::INFINITY;
    let mut max_n = 0.0f64;
    for ll in &lora.layers {
        for opt in [&ll.q, &ll.k, &ll.v, &ll.gate, &ll.o, &ll.ff_gate, &ll.ff_up, &ll.ff_down] {
            if let Some(m) = opt {
                let n = m.b.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>().sqrt();
                if n < min_n {
                    min_n = n;
                }
                if n > max_n {
                    max_n = n;
                }
            }
        }
    }
    (if min_n.is_finite() { min_n } else { 0.0 }, max_n)
}

fn deterministic_shuffle(xs: &mut [usize], seed: u64) {
    use rand_chacha::rand_core::{Rng, SeedableRng};
    let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(seed);
    for i in (1..xs.len()).rev() {
        let j = (rng.next_u64() as usize) % (i + 1);
        xs.swap(i, j);
    }
}

fn eval_tail_ce_kl(
    tail: &GlimmerTail,
    rows: &[crate::glimmer::cache::CachedHiddenRow],
    ref_caches: &mut [Option<Vec<f32>>],
    lora: &GlimmerLora,
    keep_lora: Option<&GlimmerLora>,
    backend: GlimmerBackend<'_>,
) -> Result<(f64, f64)> {
    let mut tot_ce = 0.0f64;
    let mut tot_kl = 0.0f64;
    let mut tot_sup = 0usize;
    for (idx, row) in rows.iter().enumerate() {
        let rt0 = std::time::Instant::now();
        if ref_caches[idx].is_none() {
            ref_caches[idx] = Some(tail.compute_ref_sup_in_on(row, keep_lora, backend)?);
        }
        let (ce, kl, n_sup) = tail.eval_ce_kl_with_ref_on(
            row,
            ref_caches[idx].as_deref(),
            lora,
            keep_lora,
            backend,
        )?;
        eprintln!(
            "  eval row {}/{} tokens={} sup={} ce={ce:.5} kl={kl:.6} ({:.2}s)",
            idx + 1,
            rows.len(),
            row.ids.len(),
            n_sup,
            rt0.elapsed().as_secs_f64()
        );
        if n_sup > 0 {
            tot_ce += ce * n_sup as f64;
            tot_kl += kl * n_sup as f64;
            tot_sup += n_sup;
        }
    }
    if tot_sup > 0 {
        Ok((tot_ce / tot_sup as f64, tot_kl / tot_sup as f64))
    } else {
        Ok((0.0, 0.0))
    }
}

#[allow(dead_code)]
fn eval_tail_loss(
    tail: &GlimmerTail,
    rows: &[crate::glimmer::cache::CachedHiddenRow],
    lora: &GlimmerLora,
    keep_lora: Option<&GlimmerLora>,
    backend: GlimmerBackend<'_>,
) -> Result<f64> {
    let mut ref_caches = vec![None; rows.len()];
    let (ce, _kl) = eval_tail_ce_kl(tail, rows, &mut ref_caches, lora, keep_lora, backend)?;
    Ok(ce)
}

fn parse_layer_range(spec: &str, num_layers: usize) -> Result<(usize, usize)> {
    let (lo_s, hi_s) = match spec.split_once('-') {
        Some((l, h)) => (l.trim(), h.trim()),
        None => (spec.trim(), spec.trim()),
    };
    let lo: usize = lo_s.parse().with_context(|| format!("bad layer start {lo_s:?} in {spec:?}"))?;
    let hi: usize = hi_s.parse().with_context(|| format!("bad layer end {hi_s:?} in {spec:?}"))?;
    if lo > hi || hi >= num_layers {
        bail!("invalid layer range {lo}..={hi} for num_hidden_layers={num_layers}");
    }
    Ok((lo, hi))
}

pub fn run_solospec_cache_cli(a: GlimmerSolospecCacheCli) -> Result<Value> {
    let cfg = GlimmerConfig::from_json_file(&a.model_dir.join("config.json"))?;
    let mut rows = load_sit_rows_file(&a.rows)?;
    if let Some(lim) = a.max_rows {
        rows.truncate(lim);
    }
    let draft_layers = parse_draft_layer_spec(&a.draft_layers, cfg.num_hidden_layers)?;
    let tap_layers = match a.tap_layers.as_deref() {
        Some(spec) => parse_draft_layer_spec(spec, cfg.num_hidden_layers)?,
        None => Vec::new(),
    };
    let keep_lora = match a.keep_lora.as_deref() {
        Some(p) => Some(load_lora_safetensors(p, &cfg, a.keep_alpha)?),
        None => None,
    };
    let backend = OwnedBackend::open(&a.device)?;
    let meta = build_solospec_teacher_cache_with_taps(
        &a.model_dir,
        &cfg,
        &rows,
        &draft_layers,
        &tap_layers,
        a.top_k,
        a.max_turn_tokens,
        keep_lora.as_ref(),
        &a.out_dir,
        backend.as_ref(),
    )?;
    Ok(json!({
        "ok": true,
        "verb": "glimmer-solospec-cache",
        "device": backend.name(),
        "model_dir": a.model_dir.display().to_string(),
        "draft_layers": meta.draft_layer_ids,
        "tap_layers": meta.tap_layer_ids,
        "top_k": meta.top_k,
        "rows": meta.rows.len(),
        "out_dir": a.out_dir.display().to_string(),
    }))
}

pub fn run_solospec_sit_cli(a: GlimmerSolospecSitCli) -> Result<Value> {
    if a.steps == 0 || a.grad_accum == 0 || a.blocks_per_prompt == 0 {
        bail!("steps, grad_accum, and blocks_per_prompt must be >= 1");
    }
    if !(0.0..0.5).contains(&a.val_frac) {
        bail!("--val-frac must be in [0.0, 0.5), got {}", a.val_frac);
    }
    let cfg = GlimmerConfig::from_json_file(&a.model_dir.join("config.json"))?;
    let draft_layers = parse_draft_layer_spec(&a.draft_layers, cfg.num_hidden_layers)?;
    let loss_kind = match a.loss_kind.to_ascii_lowercase().as_str() {
        "tv_ce" | "tvce" => SoloSpecLossKind::TvCe,
        "el_ce" | "elce" => SoloSpecLossKind::ElCe,
        other => bail!("unsupported --loss-kind {other:?}; expected tv_ce or el_ce"),
    };
    let ce_mode = match a.ce_mode.to_ascii_lowercase().as_str() {
        "hard" | "hard_argmax" | "argmax" => SoloSpecCeMode::HardArgmax,
        "soft" | "soft_dist" | "kl" => SoloSpecCeMode::SoftDist,
        other => bail!("unsupported --ce-mode {other:?}; expected hard or soft"),
    };
    let loss_cfg = SoloSpecLossConfig {
        kind: loss_kind,
        lambda_tv: a.lambda_tv,
        lambda_ce: a.lambda_ce,
        gamma: a.gamma,
        ce_mode,
    };
    loss_cfg.validate().map_err(|e| anyhow::anyhow!("{e}"))?;
    let active_mode = match a.active_mode.to_ascii_lowercase().as_str() {
        "prefix" => SoloSpecActiveMode::Prefix,
        "all" => SoloSpecActiveMode::All,
        other => bail!("unsupported --active-mode {other:?}; expected prefix or all"),
    };
    let carry_mode = match a.carry_mode.to_ascii_lowercase().as_str() {
        "on-policy" | "on_policy" | "onpolicy" => SoloSpecCarryMode::OnPolicy,
        "oracle" => SoloSpecCarryMode::Oracle,
        other => bail!("unsupported --carry-mode {other:?}; expected on-policy or oracle"),
    };
    let (resume_lora, resume_fusion) = match a.resume.as_deref() {
        Some(p) if p.is_dir() => {
            let (l, f, _) = import_glimmer_solospec_peft_with_fusion(p, &cfg)?;
            (Some(l), f)
        }
        Some(p) => {
            let l = load_lora_safetensors(p, &cfg, a.alpha as f64)?;
            let f_path = sibling_fusion_path(p);
            let f = if f_path.is_file() {
                Some(GlimmerTailFusion::load_safetensors(&f_path, cfg.rms_norm_eps)?)
            } else {
                None
            };
            (Some(l), f)
        }
        None => (None, None),
    };
    let tap_layers = match a.tap_layers.as_deref() {
        Some(spec) => parse_draft_layer_spec(spec, cfg.num_hidden_layers)?,
        None => Vec::new(),
    };
    let targets = if a.all_targets || a.tail_fusion {
        GlimmerLoraTargets::all()
    } else {
        GlimmerLoraTargets::attn_only()
    };
    let deploy_rank = a.deploy_rank.unwrap_or(a.rank);
    let deploy_alpha = a.deploy_alpha.unwrap_or(a.alpha);
    let opts = GlimmerSoloSpecSitOpts {
        block_size: a.block_size,
        verify_nodes: a.verify_nodes,
        mask_token_id: a.mask_token_id,
        carry_top_k: a.carry_top_k,
        carry_mode,
        loss_cfg,
        active_mode,
        pos_offset: a.pos_offset,
        random_pos_offset: a.random_pos_offset,
        mask_anchor_prob: a.mask_anchor_prob.clamp(0.0, 1.0),
        rank: a.rank,
        deploy_rank,
        alpha: a.alpha,
        deploy_alpha,
        draft_layer_ids: draft_layers.clone(),
        tap_layers,
        fusion_dim: a.fusion_dim,
        tail_fusion: a.tail_fusion,
        targets,
        steps: a.steps,
        lr: a.lr,
        warmup_steps: a.warmup_steps,
        grad_accum: a.grad_accum,
        blocks_per_prompt: a.blocks_per_prompt,
        grad_clip: a.grad_clip,
        weight_decay: a.weight_decay,
        val_frac: a.val_frac,
        save_every: a.save_every,
        profile_steps: a.profile_steps,
        seed: a.seed,
    };
    let keep_lora = match a.keep_lora.as_deref() {
        Some(p) => Some(load_lora_safetensors(p, &cfg, a.keep_alpha)?),
        None => None,
    };
    let backend = OwnedBackend::open(&a.device)?;
    let base_label = a
        .model_dir
        .file_name()
        .map(|s| s.to_string_lossy().to_string())
        .unwrap_or_else(|| "muse_glimmer".into());

    let report = if let Some(cache_dir) = a.teacher_cache.as_deref() {
        let tcache = GlimmerTeacherCache::open(cache_dir)?;
        if tcache.shard_count() > 1 {
            eprintln!(
                "glimmer-solospec-sit: opened {} teacher cache shards ({} rows total)",
                tcache.shard_count(),
                tcache.meta.rows.len()
            );
        }
        let active_layers = if tcache.meta.draft_layer_ids.is_empty() {
            draft_layers
        } else {
            for &l in &draft_layers {
                if !tcache.meta.draft_layer_ids.contains(&l) {
                    bail!("requested draft layer {l} not cached in {}", cache_dir.display());
                }
            }
            draft_layers
        };
        let draft = GlimmerDraftBody::load_from_dir_on(
            &a.model_dir,
            cfg.clone(),
            &active_layers,
            backend.as_ref(),
        )?;
        let n_rows = tcache.meta.rows.len();
        let mut indices: Vec<usize> = (0..n_rows).collect();
        deterministic_shuffle(&mut indices, a.seed);
        let n_val = if a.val_frac > 0.0 && n_rows > 1 {
            ((n_rows as f64) * a.val_frac).round().max(1.0) as usize
        } else {
            0
        }
        .min(n_rows.saturating_sub(1));
        let (val_idx, train_idx) = indices.split_at(n_val);
        let (_, _, _, rep) = run_cached_solospec_sit_with_fusion(
            &draft,
            &tcache,
            train_idx,
            val_idx,
            &opts,
            resume_lora,
            resume_fusion,
            keep_lora.as_ref(),
            a.out_peft.as_deref(),
            a.out_gguf.as_deref(),
            &base_label,
            backend.as_ref(),
        )?;
        rep
    } else {
        let rows_path = a
            .rows
            .as_deref()
            .context("either --teacher-cache or --rows is required")?;
        let rows = load_sit_rows_file(rows_path)?;
        let n_rows = rows.len();
        let mut indices: Vec<usize> = (0..n_rows).collect();
        deterministic_shuffle(&mut indices, a.seed);
        let n_val = if a.val_frac > 0.0 && n_rows > 1 {
            ((n_rows as f64) * a.val_frac).round().max(1.0) as usize
        } else {
            0
        }
        .min(n_rows.saturating_sub(1));
        let (val_idx, train_idx) = indices.split_at(n_val);
        let val_rows: Vec<_> = val_idx.iter().map(|&i| rows[i].clone()).collect();
        let train_rows: Vec<_> = train_idx.iter().map(|&i| rows[i].clone()).collect();
        let mut body = GlimmerBody::load_from_dir(&a.model_dir, cfg.clone())?;
        backend.as_ref().adopt_body(&mut body)?;
        let (_, _, rep) = run_live_solospec_sit(
            &body,
            &train_rows,
            &val_rows,
            &opts,
            keep_lora.as_ref(),
            a.out_peft.as_deref(),
            a.out_gguf.as_deref(),
            &base_label,
            backend.as_ref(),
        )?;
        rep
    };

    Ok(serde_json::to_value(&report)?)
}

fn load_optional_draft_adapter(
    adapter: &str,
    alpha: f64,
    cfg: &GlimmerConfig,
) -> Result<(Option<GlimmerLora>, Option<GlimmerTailFusion>, Option<crate::glimmer::solospec::GlimmerSoloSpecConfig>)> {
    if adapter.eq_ignore_ascii_case("zero") || adapter.eq_ignore_ascii_case("none") {
        return Ok((None, None, None));
    }
    let p = PathBuf::from(adapter);
    if p.is_dir() {
        let (l, f, sc) = import_glimmer_solospec_peft_with_fusion(&p, cfg)?;
        Ok((Some(l), f, Some(sc)))
    } else {
        let l = load_lora_safetensors(&p, cfg, alpha)?;
        let f_path = sibling_fusion_path(&p);
        let f = if f_path.is_file() {
            Some(GlimmerTailFusion::load_safetensors(&f_path, cfg.rms_norm_eps)?)
        } else {
            None
        };
        Ok((Some(l), f, None))
    }
}

pub fn run_solospec_probe_cli(a: GlimmerSolospecProbeCli) -> Result<Value> {
    let cfg = GlimmerConfig::from_json_file(&a.model_dir.join("config.json"))?;
    let tcache = GlimmerTeacherCache::open(&a.teacher_cache)?;
    let (lora, fusion, spec_opt) = load_optional_draft_adapter(&a.adapter, a.alpha, &cfg)?;
    let draft_layers = if let Some(ref sc) = spec_opt {
        if !sc.draft_layer_ids.is_empty() {
            sc.draft_layer_ids.clone()
        } else {
            parse_draft_layer_spec(&a.draft_layers, cfg.num_hidden_layers)?
        }
    } else {
        parse_draft_layer_spec(&a.draft_layers, cfg.num_hidden_layers)?
    };
    for &l in &draft_layers {
        if !tcache.meta.draft_layer_ids.contains(&l) {
            bail!(
                "requested draft layer {l} not cached in {}",
                a.teacher_cache.display()
            );
        }
    }
    let backend = OwnedBackend::open(&a.device)?;
    let draft = GlimmerDraftBody::load_from_dir_on(
        &a.model_dir,
        cfg.clone(),
        &draft_layers,
        backend.as_ref(),
    )?;
    let keep_lora = match a.keep_lora.as_deref() {
        Some(p) => Some(load_lora_safetensors(p, &cfg, a.keep_alpha)?),
        None => None,
    };
    let n_rows = tcache.meta.rows.len();
    let mut indices: Vec<usize> = (0..n_rows).collect();
    deterministic_shuffle(&mut indices, a.seed);
    let n_val = if a.val_frac > 0.0 && n_rows > 1 {
        ((n_rows as f64) * a.val_frac).round().max(1.0) as usize
    } else {
        0
    }
    .min(n_rows.saturating_sub(1));
    let (val_idx, train_idx) = indices.split_at(n_val);
    let eval_idx: Vec<usize> = if let Some(dr) = a.dump_row {
        vec![tcache
            .meta
            .rows
            .iter()
            .position(|r| r.row_index == dr)
            .with_context(|| format!("dump_row {dr} not in cache"))?]
    } else {
        match a.split.to_ascii_lowercase().as_str() {
            "val" => val_idx.to_vec(),
            "train" => train_idx.to_vec(),
            "all" => (0..n_rows).collect(),
            other => bail!("unsupported --split {other:?}; expected val, train, or all"),
        }
    };
    let block_size = spec_opt.as_ref().map_or(a.block_size, |sc| sc.block_size);
    let mask_token_id = spec_opt.as_ref().map_or(a.mask_token_id, |sc| sc.mask_token_id);
    probe_solospec_teacher_cache_with_fusion(
        &draft,
        &tcache,
        &eval_idx,
        lora.as_ref(),
        fusion.as_ref(),
        keep_lora.as_ref(),
        block_size,
        mask_token_id,
        a.pos_offset,
        a.mask_anchor,
        a.dump_row,
        backend.as_ref(),
    )
}

pub fn run_litetree_train_cli(a: GlimmerLitetreeTrainCli) -> Result<Value> {
    if a.steps == 0 || a.batch_size == 0 {
        bail!("steps and batch_size must be >= 1");
    }
    if !(0.0..0.5).contains(&a.val_frac) {
        bail!("--val-frac must be in [0.0, 0.5), got {}", a.val_frac);
    }
    let cfg = GlimmerConfig::from_json_file(&a.model_dir.join("config.json"))?;
    let out_cfg = a.out_config.clone().unwrap_or_else(|| {
        let stem = a.out.file_stem().and_then(|s| s.to_str()).unwrap_or("litetree");
        match a.out.parent() {
            Some(p) if !p.as_os_str().is_empty() => p.join(format!("{stem}.config.json")),
            _ => PathBuf::from(format!("{stem}.config.json")),
        }
    });
    let opts = LiteTreeTrainOpts {
        proj_dim: a.proj_dim,
        mlp_hidden: a.mlp_hidden,
        steps: a.steps,
        batch_size: a.batch_size,
        lr: a.lr,
        bilinear_lr_scale: a.bilinear_lr_scale,
        eval_every: a.eval_every,
        warmup_steps: a.warmup_steps,
        grad_clip: a.grad_clip,
        weight_decay: a.weight_decay,
        seed: a.seed,
    };

    let (all_samples, embeds): (Vec<_>, Bf16Mat) = if let Some(sp) = a.samples.as_deref() {
        let samples = crate::glimmer::litetree::load_samples_jsonl(sp)?;
        let mut st = ShardedSafetensors::open_dir(&a.model_dir)?;
        let emb = Bf16Mat::from_bf16(
            cfg.vocab_size,
            cfg.hidden_size,
            st.read_bf16("model.language_model.embed_tokens.weight", &[cfg.vocab_size, cfg.hidden_size])?,
        );
        (samples, emb)
    } else {
        let cache_dir = a
            .teacher_cache
            .as_deref()
            .context("either --samples or --teacher-cache is required")?;
        let tcache = GlimmerTeacherCache::open(cache_dir)?;
        if tcache.shard_count() > 1 {
            eprintln!(
                "glimmer-litetree-train: opened {} teacher cache shards ({} rows total)",
                tcache.shard_count(),
                tcache.meta.rows.len()
            );
        }
        let (lora, fusion, spec_opt) = load_optional_draft_adapter(&a.adapter, a.alpha, &cfg)?;
        let draft_layers = if let Some(ref sc) = spec_opt {
            if !sc.draft_layer_ids.is_empty() {
                sc.draft_layer_ids.clone()
            } else {
                parse_draft_layer_spec(&a.draft_layers, cfg.num_hidden_layers)?
            }
        } else {
            parse_draft_layer_spec(&a.draft_layers, cfg.num_hidden_layers)?
        };
        for &l in &draft_layers {
            if !tcache.meta.draft_layer_ids.contains(&l) {
                bail!("requested draft layer {l} not cached in {}", cache_dir.display());
            }
        }
        let backend = OwnedBackend::open(&a.device)?;
        let draft = GlimmerDraftBody::load_from_dir_on(
            &a.model_dir,
            cfg.clone(),
            &draft_layers,
            backend.as_ref(),
        )?;
        let keep_lora = match a.keep_lora.as_deref() {
            Some(p) => Some(load_lora_safetensors(p, &cfg, a.keep_alpha)?),
            None => None,
        };
        let block_size = spec_opt.as_ref().map_or(a.block_size, |sc| sc.block_size);
        let mask_token_id = spec_opt.as_ref().map_or(a.mask_token_id, |sc| sc.mask_token_id);
        let indices: Vec<usize> = (0..tcache.meta.rows.len()).collect();
        let samples = collect_litetree_samples_from_cache(
            &draft,
            &tcache,
            &indices,
            lora.as_ref(),
            fusion.as_ref(),
            keep_lora.as_ref(),
            block_size,
            a.top_k,
            mask_token_id,
            a.pos_offset,
            a.blocks_per_prompt,
            a.carry_top_k,
            a.mask_anchor_prob.clamp(0.0, 1.0),
            a.max_samples,
            a.seed,
            backend.as_ref(),
        )?;
        (samples, draft.embed_tokens)
    };

    if all_samples.is_empty() {
        bail!("no LiteTree samples collected");
    }
    let mut order: Vec<usize> = (0..all_samples.len()).collect();
    deterministic_shuffle(&mut order, a.seed);
    let n_val = if a.val_frac > 0.0 && all_samples.len() > 1 {
        ((all_samples.len() as f64) * a.val_frac).round().max(1.0) as usize
    } else {
        0
    }
    .min(all_samples.len().saturating_sub(1));
    let val_samples: Vec<_> = order[..n_val].iter().map(|&i| all_samples[i].clone()).collect();
    let train_samples: Vec<_> = order[n_val..].iter().map(|&i| all_samples[i].clone()).collect();
    let (_, rep) = train_litetree_samples(
        &train_samples,
        &val_samples,
        Some(&embeds),
        cfg.hidden_size,
        &opts,
        &a.out,
        Some(&out_cfg),
    )?;
    Ok(serde_json::to_value(&rep)?)
}

pub fn run_solospec_compress_cli(a: GlimmerSolospecCompressCli) -> Result<Value> {
    let cfg = GlimmerConfig::from_json_file(&a.model_config)?;
    let (lora, fusion, mut spec_cfg) = import_glimmer_solospec_peft_with_fusion(&a.in_peft, &cfg)?;
    let deploy_alpha = a.deploy_alpha.unwrap_or(spec_cfg.lora_alpha);
    let (compressed, reps) = compress_glimmer_lora_svd(&lora, a.deploy_rank, deploy_alpha as f64)?;
    spec_cfg.lora_rank = a.deploy_rank;
    spec_cfg.lora_rank_deploy = a.deploy_rank;
    spec_cfg.lora_alpha = deploy_alpha;
    if let Some(dir) = a.out_peft.as_deref() {
        export_glimmer_solospec_peft_with_fusion(
            &compressed,
            fusion.as_ref(),
            &spec_cfg,
            dir,
            &spec_cfg.architecture,
        )?;
    }
    let gguf_sha = match a.out_gguf.as_deref() {
        Some(path) => Some(export_glimmer_solospec_gguf_with_fusion(
            &compressed,
            fusion.as_ref(),
            &spec_cfg,
            path,
        )?),
        None => None,
    };
    let mean_energy = reps.iter().map(|r| r.retained_energy_ratio).sum::<f64>()
        / (reps.len().max(1) as f64);
    let min_energy = reps
        .iter()
        .map(|r| r.retained_energy_ratio)
        .fold(1.0f64, f64::min);
    Ok(json!({
        "ok": true,
        "verb": "glimmer-solospec-compress",
        "sites": reps.len(),
        "rank_train": spec_cfg.lora_rank_train,
        "rank_deploy": a.deploy_rank,
        "deploy_alpha": deploy_alpha,
        "mean_retained_energy": mean_energy,
        "min_retained_energy": min_energy,
        "out_peft": a.out_peft.map(|p| p.display().to_string()),
        "out_gguf": a.out_gguf.map(|p| p.display().to_string()),
        "out_gguf_sha256": gguf_sha,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_tool_calls_with_string_args_and_resolves_tool_call_id() {
        let raw = vec![
            json!({"role": "system", "content": "Be brief."}),
            json!({"role": "user", "content": "Read file"}),
            json!({
                "role": "assistant",
                "reasoning_content": "Need to read.",
                "content": "",
                "tool_calls": [{
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "read_file", "arguments": "{\"path\":\"a.rs\"}"}
                }]
            }),
            json!({"role": "tool", "tool_call_id": "call_1", "content": "fn main() {}"}),
            json!({"role": "assistant", "content": "Done."}),
        ];
        let (sys, msgs, tools) = parse_openai_messages(&raw).unwrap();
        assert_eq!(sys.as_deref(), Some("Be brief."));
        assert_eq!(tools, vec!["read_file"]);
        assert_eq!(msgs[2].tool_name.as_deref(), Some("read_file"));
        assert_eq!(msgs[1].reasoning.as_deref(), Some("Need to read."));
        assert_eq!(msgs[1].tool_calls[0].arguments["path"], "a.rs");
    }

    #[test]
    fn loss_mask_shifts_onto_predicting_supervised_tokens_only() {
        // Minimal BPE/WordLevel-free check using a tiny ByteLevel or WordLevel tokenizer JSON.
        let tok_json = serde_json::json!({
            "version": "1.0",
            "model": {
                "type": "WordLevel",
                "vocab": {"<unk>": 0, "a": 1, "b": 2, "c": 3, "d": 4, "e": 5},
                "unk_token": "<unk>"
            },
            "pre_tokenizer": {"type": "Whitespace"}
        });
        let tok = Tokenizer::from_bytes(tok_json.to_string().as_bytes()).unwrap();
        let turns = vec![
            RenderedTurn { text: "a b".into(), supervise: false },
            RenderedTurn { text: "c d e".into(), supervise: true },
        ];
        let (ids, mask, n_sup) = tokenize_rendered_turns(&tok, &turns, Some(0)).unwrap();
        assert_eq!(ids, vec![0, 1, 2, 3, 4, 5]);
        // Supervised targets are indices 3, 4, 5 -> predicting positions are 2, 3, 4.
        assert_eq!(mask, vec![false, false, true, true, true, false]);
        assert_eq!(n_sup, 3);
    }

    #[test]
    fn scheduled_lr_constant_and_cosine_endpoints() {
        assert!((scheduled_lr(1e-4, 0, 10, "constant", 0.1) - 1e-4).abs() < 1e-12);
        assert!((scheduled_lr(1e-4, 9, 10, "constant", 0.1) - 1e-4).abs() < 1e-12);
        assert!((scheduled_lr(1e-4, 0, 11, "cosine", 0.1) - 1e-4).abs() < 1e-12);
        assert!((scheduled_lr(1e-4, 5, 11, "cosine", 0.1) - 5.5e-5).abs() < 1e-12);
        assert!((scheduled_lr(1e-4, 10, 11, "cosine", 0.1) - 1e-5).abs() < 1e-12);
    }
}
