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
    run_glimmer_sft_step, run_glimmer_tail_sft_step_on, save_lora_safetensors, GlimmerAdamW,
    GlimmerSitConfig,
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
    /// Output path for HF/PEFT-compatible `adapter_model.safetensors`
    #[arg(long)]
    pub out: PathBuf,
    #[arg(long, default_value_t = 16)]
    pub rank: usize,
    #[arg(long, default_value_t = 32.0)]
    pub alpha: f64,
    #[arg(long, default_value_t = 1e-4)]
    pub lr: f64,
    #[arg(long, default_value_t = 1)]
    pub epochs: usize,
    #[arg(long, default_value_t = 1)]
    pub grad_accum: usize,
    #[arg(long, default_value_t = 1.0)]
    pub grad_clip: f64,
    #[arg(long, default_value_t = 0.0)]
    pub weight_decay: f64,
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
    let rows = load_sit_rows_file(&a.rows)?;
    let backend = OwnedBackend::open(&a.device)?;
    build_hidden_cache(&a.model_dir, &cfg, &rows, a.split_layer, &a.out_dir, backend.as_ref())?;
    Ok(json!({
        "ok": true,
        "verb": "glimmer-cache",
        "device": backend.name(),
        "model_dir": a.model_dir.display().to_string(),
        "split_layer": a.split_layer,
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

    let mut lora = GlimmerLora::init_layers(&cfg, l_start, l_end, a.rank, a.alpha, &targets, a.seed);
    if let Some(sub) = &orth_sub {
        sub.project_lora(&mut lora);
    }
    let mut opt = GlimmerAdamW::zeros_like(&lora);
    let scfg = GlimmerSitConfig {
        lr: a.lr,
        grad_clip: a.grad_clip,
        weight_decay: a.weight_decay,
        ..Default::default()
    };

    let mut eval_history: Vec<Value> = Vec::new();
    let backend = OwnedBackend::open(&a.device)?;
    let mut steps = 0usize;
    let mut first_loss = None;
    let mut last_loss = 0.0f64;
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
        let held_slice: Vec<_> = held_idx.iter().map(|&i| cached_rows[i].clone()).collect();
        let mut tail = GlimmerTail::load_from_dir(&a.model_dir, cfg.clone(), split_layer)?;
        backend.as_ref().adopt_tail(&mut tail)?;

        if !held_slice.is_empty() {
            let h0 = eval_tail_loss(&tail, &held_slice, &lora, keep_lora.as_ref(), backend.as_ref())?;
            eprintln!("glimmer-sft(eval@step=0) held_rows={} held_loss={h0:.5}", held_slice.len());
            eval_history.push(json!({"epoch": 0, "step": 0, "held_loss": h0}));
        }
        for epoch in 0..a.epochs {
            if a.shuffle && epoch > 0 {
                deterministic_shuffle(&mut train_idx_vec, a.seed.wrapping_add(epoch as u64 * 1009));
            }
            for chunk_idx in train_idx_vec.chunks(a.grad_accum) {
                let chunk: Vec<_> = chunk_idx.iter().map(|&i| cached_rows[i].clone()).collect();
                let t0 = std::time::Instant::now();
                let loss = run_glimmer_tail_sft_step_on(
                    &tail,
                    &mut lora,
                    &mut opt,
                    &chunk,
                    &scfg,
                    keep_lora.as_ref(),
                    orth_sub.as_ref(),
                    backend.as_ref(),
                )?;
                steps += 1;
                if first_loss.is_none() {
                    first_loss = Some(loss);
                }
                last_loss = loss;
                eprintln!(
                    "glimmer-sft(tail@{split_layer}, {}) epoch={} step={} loss={loss:.5} ({:.2}s)",
                    backend.name(),
                    epoch + 1,
                    steps,
                    t0.elapsed().as_secs_f64()
                );
            }
            if !held_slice.is_empty() {
                let hv = eval_tail_loss(&tail, &held_slice, &lora, keep_lora.as_ref(), backend.as_ref())?;
                eprintln!("glimmer-sft(eval@epoch={}) held_rows={} held_loss={hv:.5}", epoch + 1, held_slice.len());
                eval_history.push(json!({"epoch": epoch + 1, "step": steps, "held_loss": hv}));
            }
        }
    } else {
        let rows_path = a
            .rows
            .as_deref()
            .context("either --rows or --hidden-cache is required")?;
        let rows = load_sit_rows_file(rows_path)?;
        if rows.is_empty() {
            bail!("no rows in {}", rows_path.display());
        }
        n_rows = rows.len();
        let mut body = GlimmerBody::load_from_dir(&a.model_dir, cfg.clone())?;
        backend.as_ref().adopt_body(&mut body)?;
        for epoch in 0..a.epochs {
            for chunk in rows.chunks(a.grad_accum) {
                let loss = if keep_lora.is_some() || orth_sub.is_some() || backend.name() != "cpu" {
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
                    run_glimmer_tail_sft_step_on(
                        &tail,
                        &mut lora,
                        &mut opt,
                        &cached,
                        &scfg,
                        keep_lora.as_ref(),
                        orth_sub.as_ref(),
                        backend.as_ref(),
                    )?
                } else {
                    run_glimmer_sft_step(&body, &mut lora, &mut opt, chunk, &scfg)?
                };
                steps += 1;
                if first_loss.is_none() {
                    first_loss = Some(loss);
                }
                last_loss = loss;
                eprintln!("glimmer-sft({}) epoch={} step={} loss={loss:.5}", backend.name(), epoch + 1, steps);
            }
        }
    }

    if let Some(parent) = a.out.parent().filter(|p| !p.as_os_str().is_empty()) {
        std::fs::create_dir_all(parent)?;
    }
    save_lora_safetensors(&lora, &a.out)?;
    let (orth_read_overlap, orth_write_overlap) = orth_sub
        .as_ref()
        .map(|s| s.max_overlap(&lora))
        .unwrap_or((0.0, 0.0));

    Ok(json!({
        "ok": true,
        "verb": "glimmer-sft",
        "device": backend.name(),
        "model_dir": a.model_dir.display().to_string(),
        "rows": n_rows,
        "epochs": a.epochs,
        "steps": steps,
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
    }))
}

fn deterministic_shuffle(xs: &mut [usize], seed: u64) {
    use rand_chacha::rand_core::{Rng, SeedableRng};
    let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(seed);
    for i in (1..xs.len()).rev() {
        let j = (rng.next_u64() as usize) % (i + 1);
        xs.swap(i, j);
    }
}

fn eval_tail_loss(
    tail: &GlimmerTail,
    rows: &[crate::glimmer::cache::CachedHiddenRow],
    lora: &GlimmerLora,
    keep_lora: Option<&GlimmerLora>,
    backend: GlimmerBackend<'_>,
) -> Result<f64> {
    let mut tot = 0.0f64;
    let mut tot_sup = 0usize;
    for row in rows {
        let (loss, n_sup, _) = tail.forward_loss_and_grads_on(row, lora, keep_lora, backend)?;
        if n_sup > 0 {
            tot += loss * n_sup as f64;
            tot_sup += n_sup;
        }
    }
    Ok(if tot_sup > 0 { tot / tot_sup as f64 } else { 0.0 })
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
    let loss_cfg = SoloSpecLossConfig {
        kind: loss_kind,
        lambda_tv: a.lambda_tv,
        lambda_ce: a.lambda_ce,
        gamma: a.gamma,
        ce_mode: SoloSpecCeMode::HardArgmax,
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
}
