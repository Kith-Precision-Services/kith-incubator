// SPDX-License-Identifier: Apache-2.0
//! Pure-Rust trainer for Nano's set-centered calibrated `choice_v2` MLP head + task-scoped
//! `lora_choice` adapter (`Body::encode_ckpt` + `WellLora` + `AdamW`) on Vulkan, Metal, or CPU.
//!
//! Zero-regression contract:
//! - Frozen base trunk weights are streamed from `model.safetensors` (`MmapArchive`) and never mutated.
//! - `lora_choice` (`B = 0` at birth) activates ONLY on general `type: "choice"` requests.
//! - `choice_v2` (`[u_k ; u_k - mean_j(u_j)]` over LayerNormed option states) is strictly
//!   permutation-equivariant in option order, cancels constant prompt/surface bias, and optimizes
//!   `CE + w_brier * Brier_mc` with optional post-sit validation temperature calibration (`--val-cal`).

use std::collections::{BTreeMap, BTreeSet, HashMap, VecDeque};
use std::fs::{self, File, OpenOptions};
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::rc::Rc;
use std::sync::atomic::{AtomicU64, Ordering};

use anyhow::{bail, Context, Result};
use rand_chacha::rand_core::{Rng, SeedableRng};
use rand_chacha::ChaCha20Rng;
use safetensors::tensor::{Dtype as StDtype, TensorView};
use safetensors::SafeTensors;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use super::attr::{as_vk, as_vk_tape};
use super::body::{Body, Cfg as BodyCfg, Ckpt};
use super::infer::bundle::NanoBundle;
use super::infer::heads::{ChoiceLmHead, ChoiceV2Head};
use super::lora::{self, pool, LoraScope, Pool, WellLora};
use super::rope::{Dtype as RopeDtype, Tables};
use crate::core::{DType, Device, Life, Op, Tape, Tensor};
use crate::round::adamw::AdamW;

const LN_EPS: f64 = 1e-5;

/// One candidate option inside a multi-choice training/validation row.
#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct ChoiceOption {
    pub key: String,
    #[serde(default, alias = "text")]
    pub description: String,
}

/// One multi-choice question row from JSONL (`train.jsonl`, `val.jsonl`, `val_cal.jsonl`).
#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct ChoiceRow {
    #[serde(default)]
    pub id: String,
    #[serde(default)]
    pub source: String,
    #[serde(default)]
    pub contrast_group: Option<String>,
    pub state: String,
    pub ask: String,
    pub options: Vec<ChoiceOption>,
    pub label: String,
}

/// Single-pass joint span-pointer prompt: ONE sequence containing `{state}`, `{ask}`,
/// all `K` options (`OPTIONS:\n- k: desc`), and trailing `\nDECISION:`, together with
/// exact token indices for each option end and the final `DECISION:` token.
#[derive(Clone, Debug)]
pub struct SpanChoicePrompt {
    pub prompt: String,
    pub ids: Vec<u32>,
    pub opt_positions: Vec<usize>,
    pub dec_pos: usize,
}

/// Single-pass encoded row + raw text retained so `sit_choice` can randomly permute option order
/// per `(seed, epoch, row_idx)` during training for position invariance.
#[derive(Clone, Debug)]
pub struct SpanChoiceEncoded {
    pub ids: Vec<u32>,
    pub opt_positions: Vec<usize>,
    pub dec_pos: usize,
    pub raw_state: String,
    pub raw_ask: String,
    pub raw_options: Vec<(String, String)>,
}

/// Tokenized, validated multi-choice question ready for `Body::encode_ckpt`.
#[derive(Clone, Debug)]
pub struct EncodedChoiceRow {
    pub id: String,
    pub source: String,
    pub contrast_group: Option<String>,
    pub option_ids: Vec<Vec<u32>>,
    pub gold_idx: usize,
    pub span: Option<SpanChoiceEncoded>,
}

/// Exact legacy single-option prompt framing matching `infer/engine.rs::answer_choice` (`joint == false`).
pub fn option_prompt(state: &str, ask: &str, opt: &ChoiceOption) -> String {
    format!("{state}\n{ask}\nOPTION {}: {}", opt.key, opt.description)
}

/// Truncate `s` cleanly to at most `max_chars` characters by keeping 60% head + `\n...\n` + 40% tail
/// on UTF-8 char boundaries so opening context and latest state lines are both preserved.
fn truncate_state_head_tail(s: &str, max_chars: usize) -> String {
    let chars: Vec<char> = s.chars().collect();
    if chars.len() <= max_chars {
        return s.to_string();
    }
    let sep = "\n...\n";
    let sep_len = sep.chars().count();
    if max_chars <= sep_len + 2 {
        return chars[..max_chars].iter().collect();
    }
    let keep = max_chars - sep_len;
    let head = (keep * 3) / 5;
    let tail = keep - head;
    let mut out = String::with_capacity(max_chars + 4);
    for &c in &chars[..head] {
        out.push(c);
    }
    out.push_str(sep);
    for &c in &chars[chars.len() - tail..] {
        out.push(c);
    }
    out
}

fn format_joint_tail_with_ends(
    ask: &str,
    options: &[(String, String)],
    desc_char_cap: Option<usize>,
) -> (String, Vec<usize>) {
    let mut tail_block = String::new();
    tail_block.push('\n');
    tail_block.push_str(ask);
    tail_block.push_str("\nOPTIONS:");
    let mut ends = Vec::with_capacity(options.len());
    for (k, desc) in options {
        tail_block.push_str("\n- ");
        tail_block.push_str(k);
        tail_block.push_str(": ");
        match desc_char_cap {
            None => tail_block.push_str(desc),
            Some(limit) => {
                for ch in desc.chars().take(limit) {
                    tail_block.push(ch);
                }
            }
        }
        ends.push(tail_block.len());
    }
    (tail_block, ends)
}

/// Shared head+tail state / option-description / ask truncation so `OPTIONS:` and trailing `worst_suf`
/// never clip under `max_seq`. Returns `(shared_prefix, opt_end_bytes)` where `opt_end_bytes[i]` is
/// the exact UTF-8 byte end offset of `- {k_i}: {desc_i}` inside `shared_prefix`.
fn fit_joint_prefix(
    bundle: &NanoBundle,
    state: &str,
    ask: &str,
    options: &[(String, String)],
    worst_suf: &str,
    max_seq: usize,
) -> Result<(String, Vec<usize>)> {
    let hard_cap = max_seq.min(bundle.config.trunk.max_seq);
    if hard_cap == 0 {
        bail!("fit_joint_prefix: max_seq must be >= 1");
    }
    let cap = if hard_cap > 4 { hard_cap - 4 } else { hard_cap };

    let probe_fits = |st: &str, tail: &str, limit: usize| -> Result<bool> {
        let probe = if st.is_empty() {
            format!("{}{}", tail.trim_start_matches('\n'), worst_suf)
        } else {
            format!("{st}{tail}{worst_suf}")
        };
        Ok(bundle.encode_trunk_ids_untruncated(&probe)?.len() <= limit)
    };

    let (full_tail, full_ends) = format_joint_tail_with_ends(ask, options, None);
    let (state_fit, tail_fit, tail_ends): (String, String, Vec<usize>) =
        if state.is_empty() && probe_fits("", &full_tail, cap)? {
            (String::new(), full_tail, full_ends)
        } else if !state.is_empty() && probe_fits(state, &full_tail, cap)? {
            (state.to_string(), full_tail, full_ends)
        } else if probe_fits("", &full_tail, cap)? {
            // Binary-search the largest char budget for `state` (head 60% + ... + tail 40%) that fits in `cap`.
            let total_chars = state.chars().count();
            let mut lo = 0usize;
            let mut hi = total_chars;
            let mut best = String::new();
            while lo <= hi {
                let mid = lo + (hi - lo) / 2;
                let cand = truncate_state_head_tail(state, mid);
                if probe_fits(&cand, &full_tail, cap)? {
                    best = cand;
                    if mid == total_chars {
                        break;
                    }
                    lo = mid + 1;
                } else if mid == 0 {
                    break;
                } else {
                    hi = mid - 1;
                }
            }
            (best, full_tail, full_ends)
        } else {
            // Even with empty state, `ask + OPTIONS: + suffix` exceeds `cap`.
            // Proportionally trim option descriptions first (UTF-8 char-boundary safe) so every option key
            // and trailing suffix stay intact inside `hard_cap`.
            let max_desc = options.iter().map(|(_, d)| d.chars().count()).max().unwrap_or(0);
            let (zero_desc_tail, zero_desc_ends) = format_joint_tail_with_ends(ask, options, Some(0));
            if probe_fits("", &zero_desc_tail, hard_cap)? {
                let mut lo = 0usize;
                let mut hi = max_desc;
                let mut best_tail = zero_desc_tail;
                let mut best_ends = zero_desc_ends;
                while lo <= hi {
                    let mid = lo + (hi - lo) / 2;
                    let (cand_tail, cand_ends) = format_joint_tail_with_ends(ask, options, Some(mid));
                    if probe_fits("", &cand_tail, hard_cap)? {
                        best_tail = cand_tail;
                        best_ends = cand_ends;
                        if mid == max_desc {
                            break;
                        }
                        lo = mid + 1;
                    } else if mid == 0 {
                        break;
                    } else {
                        hi = mid - 1;
                    }
                }
                (String::new(), best_tail, best_ends)
            } else {
                // Even with zero-length descriptions, `ask + option keys + suffix` exceeds `hard_cap`;
                // trim `ask` on char boundaries while keeping all option keys + trailing suffix intact.
                let ask_chars = ask.chars().count();
                let mut lo = 0usize;
                let mut hi = ask_chars;
                let (mut best_tail, mut best_ends) = format_joint_tail_with_ends("", options, Some(0));
                while lo <= hi {
                    let mid = lo + (hi - lo) / 2;
                    let cand_ask: String = ask.chars().take(mid).collect();
                    let (cand_tail, cand_ends) = format_joint_tail_with_ends(&cand_ask, options, Some(0));
                    if probe_fits("", &cand_tail, hard_cap)? {
                        best_tail = cand_tail;
                        best_ends = cand_ends;
                        if mid == ask_chars {
                            break;
                        }
                        lo = mid + 1;
                    } else if mid == 0 {
                        break;
                    } else {
                        hi = mid - 1;
                    }
                }
                (String::new(), best_tail, best_ends)
            }
        };

    let (shared_prefix, opt_end_bytes) = if state_fit.is_empty() {
        let trimmed = tail_fit.trim_start_matches('\n');
        let stripped = tail_fit.len() - trimmed.len();
        let ends: Vec<usize> = tail_ends.into_iter().map(|b| b - stripped).collect();
        (trimmed.to_string(), ends)
    } else {
        let base = state_fit.len();
        let ends: Vec<usize> = tail_ends.into_iter().map(|b| base + b).collect();
        (format!("{state_fit}{tail_fit}"), ends)
    };
    Ok((shared_prefix, opt_end_bytes))
}

/// Build joint all-options prompts (`{state_fit}\n{ask}\nOPTIONS:\n- k: desc\n...\nCHOOSE: {k_i}`)
/// where every option shares the exact full-options prefix (prefilled ONCE by shared-prefix KV cache!)
/// and truncation uses untruncated token counts so `\nCHOOSE: {k_i}` is NEVER clipped even when
/// `max_seq == bundle.config.trunk.max_seq`.
pub fn build_joint_choice_prompts(
    bundle: &NanoBundle,
    state: &str,
    ask: &str,
    options: &[(String, String)],
    max_seq: usize,
) -> Result<Vec<String>> {
    if options.is_empty() {
        return Ok(Vec::new());
    }
    let suffixes: Vec<String> = options
        .iter()
        .map(|(k, _)| format!("\nCHOOSE: {k}"))
        .collect();
    // Measure untruncated token length against the longest suffix so every option fits within `cap`.
    let mut worst_suf_idx = 0usize;
    let mut worst_suf_toks = 0usize;
    for (i, suf) in suffixes.iter().enumerate() {
        let n = bundle.encode_trunk_ids_untruncated(suf)?.len();
        if n >= worst_suf_toks {
            worst_suf_toks = n;
            worst_suf_idx = i;
        }
    }
    let (shared_prefix, _) = fit_joint_prefix(bundle, state, ask, options, &suffixes[worst_suf_idx], max_seq)?;
    Ok(suffixes
        .into_iter()
        .map(|suf| format!("{shared_prefix}{suf}"))
        .collect())
}

/// Build ONE single-pass span-pointer prompt (`{state_fit}\n{ask}\nOPTIONS:\n- k: desc\n...\nDECISION:`)
/// and map each option's exact UTF-8 end byte to its last token index (`opt_positions[k] < dec_pos`),
/// with `dec_pos = ids.len() - 1` attending to `{state} + {ask} + ALL K OPTIONS`.
pub fn build_span_choice_prompt(
    bundle: &NanoBundle,
    state: &str,
    ask: &str,
    options: &[(String, String)],
    max_seq: usize,
) -> Result<SpanChoicePrompt> {
    if options.is_empty() {
        bail!("build_span_choice_prompt: options must not be empty");
    }
    let (shared_prefix, opt_end_bytes) =
        fit_joint_prefix(bundle, state, ask, options, "\nDECISION:", max_seq)?;
    let prompt = format!("{shared_prefix}\nDECISION:");
    let (ids, offsets) = bundle.encode_trunk_ids_with_offsets_untruncated(&prompt)?;
    if ids.len() < 2 {
        bail!(
            "build_span_choice_prompt: encoded sequence too short ({} tokens)",
            ids.len()
        );
    }
    let dec_pos = ids.len() - 1;
    let mut opt_positions = Vec::with_capacity(opt_end_bytes.len());
    for end_byte in opt_end_bytes {
        let pos = offsets[..dec_pos]
            .iter()
            .rposition(|&(s, e)| s < end_byte && e > s)
            .or_else(|| offsets[..dec_pos].iter().rposition(|&(s, _)| s < end_byte))
            .unwrap_or(0);
        opt_positions.push(pos);
    }
    Ok(SpanChoicePrompt {
        prompt,
        ids,
        opt_positions,
        dec_pos,
    })
}

/// Deterministically permute option order for `(seed, epoch, row_idx)` during single-pass training
/// so `lora_choice` and `choice_v2` are 100% position-invariant. Returns `(shuffled_options, new_gold_idx)`.
pub fn permute_choice_options(
    options: &[(String, String)],
    gold_idx: usize,
    seed: i64,
    epoch: usize,
    row_idx: usize,
) -> (Vec<(String, String)>, usize) {
    let k = options.len();
    if k <= 1 {
        return (options.to_vec(), gold_idx);
    }
    let s = (seed as u64)
        .wrapping_mul(0x9E37_79B9_7F4A_7C15)
        ^ ((epoch as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9))
        ^ ((row_idx as u64).wrapping_mul(0x94D0_49BB_1331_11EB));
    let mut rng = ChaCha20Rng::seed_from_u64(s);
    let mut perm: Vec<usize> = (0..k).collect();
    for i in (1..k).rev() {
        let j = (rng.next_u64() as usize) % (i + 1);
        perm.swap(i, j);
    }
    let mut out = Vec::with_capacity(k);
    let mut new_gold = 0usize;
    for (slot, &orig_i) in perm.iter().enumerate() {
        if orig_i == gold_idx {
            new_gold = slot;
        }
        out.push(options[orig_i].clone());
    }
    (out, new_gold)
}

/// Read and validate JSONL `ChoiceRow` records (skipping blank lines).
pub fn read_choice_jsonl(path: &Path) -> Result<Vec<ChoiceRow>> {
    let f = File::open(path).with_context(|| format!("open choice jsonl {}", path.display()))?;
    let reader = BufReader::new(f);
    let mut rows = Vec::new();
    for (line_no, line_res) in reader.lines().enumerate() {
        let line = line_res.with_context(|| format!("read {}:{}", path.display(), line_no + 1))?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let row: ChoiceRow = serde_json::from_str(trimmed)
            .with_context(|| format!("parse {}:{}", path.display(), line_no + 1))?;
        validate_choice_row(&row, line_no + 1)?;
        rows.push(row);
    }
    Ok(rows)
}

fn validate_choice_row(row: &ChoiceRow, line_no: usize) -> Result<()> {
    if row.options.len() < 2 {
        bail!("row line {line_no} ({:?}): need >= 2 options, got {}", row.id, row.options.len());
    }
    let mut seen = BTreeSet::new();
    let mut found_gold = false;
    for opt in &row.options {
        if opt.key.is_empty() {
            bail!("row line {line_no} ({:?}): empty option key", row.id);
        }
        if !seen.insert(opt.key.as_str()) {
            bail!("row line {line_no} ({:?}): duplicate option key {:?}", row.id, opt.key);
        }
        if opt.key == row.label {
            found_gold = true;
        }
    }
    if !found_gold {
        bail!("row line {line_no} ({:?}): label {:?} not in option keys", row.id, row.label);
    }
    Ok(())
}

/// Tokenize rows using `bundle`'s trunk tokenizer (isolated single-option framing),
/// skipping rows whose options exceed `max_seq`.
pub fn encode_choice_rows(
    bundle: &NanoBundle,
    rows: &[ChoiceRow],
    max_seq: usize,
) -> Result<(Vec<EncodedChoiceRow>, usize)> {
    encode_choice_rows_with_mode(bundle, rows, max_seq, false)
}

/// Tokenize rows using `bundle`'s trunk tokenizer in either joint all-options prefix mode
/// (`joint_options = true`) or legacy single-option mode (`joint_options = false`).
pub fn encode_choice_rows_with_mode(
    bundle: &NanoBundle,
    rows: &[ChoiceRow],
    max_seq: usize,
    joint_options: bool,
) -> Result<(Vec<EncodedChoiceRow>, usize)> {
    if max_seq == 0 {
        bail!("encode_choice_rows: max_seq must be >= 1");
    }
    let cap = max_seq.min(bundle.config.trunk.max_seq);
    let mut out = Vec::with_capacity(rows.len());
    let mut skipped = 0usize;
    for (idx, r) in rows.iter().enumerate() {
        let gold_idx = r
            .options
            .iter()
            .position(|o| o.key == r.label)
            .ok_or_else(|| anyhow::anyhow!("row {idx}: label {:?} missing from options", r.label))?;
        let prompts: Vec<String> = if joint_options {
            let pairs: Vec<(String, String)> = r
                .options
                .iter()
                .map(|o| (o.key.clone(), o.description.clone()))
                .collect();
            build_joint_choice_prompts(bundle, &r.state, &r.ask, &pairs, cap)?
        } else {
            r.options
                .iter()
                .map(|o| option_prompt(&r.state, &r.ask, o))
                .collect()
        };
        let mut opt_ids = Vec::with_capacity(prompts.len());
        let mut too_long = false;
        for prompt in &prompts {
            let ids = bundle.encode_trunk_ids_untruncated(prompt)?;
            if ids.is_empty() || ids.len() > cap {
                too_long = true;
                break;
            }
            opt_ids.push(ids);
        }
        if too_long {
            skipped += 1;
            continue;
        }
        let cg = r
            .contrast_group
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string);
        out.push(EncodedChoiceRow {
            id: if r.id.is_empty() { format!("row_{idx}") } else { r.id.clone() },
            source: r.source.clone(),
            contrast_group: cg,
            option_ids: opt_ids,
            gold_idx,
            span: None,
        });
    }
    Ok((out, skipped))
}

/// Tokenize rows in single-pass joint span-pointer mode (ONE sequence per row containing all
/// options + `\nDECISION:`, with exact byte-mapped option end token indices and `dec_pos`),
/// skipping rows whose encoded sequence exceeds `max_seq`.
pub fn encode_choice_rows_span(
    bundle: &NanoBundle,
    rows: &[ChoiceRow],
    max_seq: usize,
) -> Result<(Vec<EncodedChoiceRow>, usize)> {
    if max_seq == 0 {
        bail!("encode_choice_rows_span: max_seq must be >= 1");
    }
    let cap = max_seq.min(bundle.config.trunk.max_seq);
    let mut out = Vec::with_capacity(rows.len());
    let mut skipped = 0usize;
    for (idx, r) in rows.iter().enumerate() {
        let gold_idx = r
            .options
            .iter()
            .position(|o| o.key == r.label)
            .ok_or_else(|| anyhow::anyhow!("row {idx}: label {:?} missing from options", r.label))?;
        let pairs: Vec<(String, String)> = r
            .options
            .iter()
            .map(|o| (o.key.clone(), o.description.clone()))
            .collect();
        let sp = build_span_choice_prompt(bundle, &r.state, &r.ask, &pairs, cap)?;
        if sp.ids.len() < 2 || sp.ids.len() > cap {
            skipped += 1;
            continue;
        }
        let cg = r
            .contrast_group
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string);
        out.push(EncodedChoiceRow {
            id: if r.id.is_empty() { format!("row_{idx}") } else { r.id.clone() },
            source: r.source.clone(),
            contrast_group: cg,
            option_ids: Vec::new(),
            gold_idx,
            span: Some(SpanChoiceEncoded {
                ids: sp.ids,
                opt_positions: sp.opt_positions,
                dec_pos: sp.dec_pos,
                raw_state: r.state.clone(),
                raw_ask: r.ask.clone(),
                raw_options: pairs,
            }),
        });
    }
    Ok((out, skipped))
}

/// Single-pass pretrained tied-`lm_head` letter-logit prompt (`A`..`Z`).
#[derive(Clone, Debug)]
pub struct LmChoicePrompt {
    pub prompt: String,
    pub ids: Vec<u32>,
}

const LM_CHOICE_SYSTEM_PREFIX: &str = "<|im_start|>system\nYou are a calibrated single-pass decision engine. Read the state, question, and labeled options, then output only the single letter of the best option.<|im_end|>\n<|im_start|>user\n";
const GEMMA4_CHAT_CHOICE_PREFIX: &str = "<bos><|turn>system\nYou are a calibrated single-pass decision engine. Read the state, question, and labeled options, then output only the single letter of the best option.<turn|>\n<|turn>user\n";

fn format_lm_body(ask: &str, options: &[(String, String)], desc_char_cap: Option<usize>) -> String {
    let mut out = String::new();
    out.push_str("Question: ");
    out.push_str(ask);
    out.push_str("\n\nOptions:");
    for (idx, (k, desc)) in options.iter().enumerate() {
        let letter = (b'A' + idx as u8) as char;
        out.push('\n');
        out.push(letter);
        out.push_str(") ");
        out.push_str(k);
        out.push_str(": ");
        match desc_char_cap {
            None => out.push_str(desc),
            Some(limit) => {
                for ch in desc.chars().take(limit) {
                    out.push(ch);
                }
            }
        }
    }
    out
}

/// Build ONE single-pass non-thinking `choice_lm` prompt (`A`..`Z`) matching Qwen3's
/// `enable_thinking=False` chat template (`<|im_start|>assistant\n<think>\n\n</think>\n\n`),
/// using untruncated token counts with head+tail state truncation + proportional option-desc
/// and ask trim so `Options:` and the assistant suffix NEVER clip under `max_seq`.
pub fn build_lm_choice_prompt(
    bundle: &NanoBundle,
    state: &str,
    ask: &str,
    options: &[(String, String)],
    max_seq: usize,
) -> Result<LmChoicePrompt> {
    if options.is_empty() {
        bail!("build_lm_choice_prompt: options must not be empty");
    }
    if options.len() > ChoiceLmHead::MAX_OPTIONS {
        bail!(
            "build_lm_choice_prompt: {} options exceeds max {}",
            options.len(),
            ChoiceLmHead::MAX_OPTIONS
        );
    }
    let hard_cap = max_seq.min(bundle.config.trunk.max_seq);
    if hard_cap == 0 {
        bail!("build_lm_choice_prompt: max_seq must be >= 1");
    }
    let cap = if hard_cap > 4 { hard_cap - 4 } else { hard_cap };
    let last_letter = (b'A' + (options.len() - 1) as u8) as char;
    let gemma4_style = bundle
        .config
        .gemma4
        .as_ref()
        .map(|g| g.prompt_style.as_deref().unwrap_or("base"));
    let (prefix, suffix, state_header): (&str, String, &str) = match gemma4_style {
        Some("gemma4-chat") => (
            GEMMA4_CHAT_CHOICE_PREFIX,
            format!("\n\nAnswer with the single letter (A-{last_letter}) of the best option:<turn|>\n<|turn>model\n"),
            "",
        ),
        Some(_) => (
            "<bos>",
            format!("\n\nChoose the single best option letter (A-{last_letter}).\nAnswer:\n"),
            "Context:\n",
        ),
        None => (
            LM_CHOICE_SYSTEM_PREFIX,
            format!("\n\nAnswer with the single letter (A-{last_letter}) of the best option:<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"),
            "",
        ),
    };

    let assemble = |st: &str, body: &str| -> String {
        if st.is_empty() {
            format!("{prefix}{body}{suffix}")
        } else {
            format!("{prefix}{state_header}{st}\n\n{body}{suffix}")
        }
    };
    let probe_fits = |st: &str, body: &str, limit: usize| -> Result<bool> {
        let p = assemble(st, body);
        Ok(bundle.encode_trunk_ids_untruncated(&p)?.len() <= limit)
    };

    let full_body = format_lm_body(ask, options, None);
    let prompt = if state.is_empty() && probe_fits("", &full_body, cap)? {
        assemble("", &full_body)
    } else if !state.is_empty() && probe_fits(state, &full_body, cap)? {
        assemble(state, &full_body)
    } else if probe_fits("", &full_body, cap)? {
        let total_chars = state.chars().count();
        let mut lo = 0usize;
        let mut hi = total_chars;
        let mut best = String::new();
        while lo <= hi {
            let mid = lo + (hi - lo) / 2;
            let cand = truncate_state_head_tail(state, mid);
            if probe_fits(&cand, &full_body, cap)? {
                best = cand;
                if mid == total_chars {
                    break;
                }
                lo = mid + 1;
            } else if mid == 0 {
                break;
            } else {
                hi = mid - 1;
            }
        }
        assemble(&best, &full_body)
    } else {
        let max_desc = options.iter().map(|(_, d)| d.chars().count()).max().unwrap_or(0);
        let zero_desc = format_lm_body(ask, options, Some(0));
        if probe_fits("", &zero_desc, hard_cap)? {
            let mut lo = 0usize;
            let mut hi = max_desc;
            let mut best_body = zero_desc;
            while lo <= hi {
                let mid = lo + (hi - lo) / 2;
                let cand_body = format_lm_body(ask, options, Some(mid));
                if probe_fits("", &cand_body, hard_cap)? {
                    best_body = cand_body;
                    if mid == max_desc {
                        break;
                    }
                    lo = mid + 1;
                } else if mid == 0 {
                    break;
                } else {
                    hi = mid - 1;
                }
            }
            assemble("", &best_body)
        } else {
            let ask_chars = ask.chars().count();
            let mut lo = 0usize;
            let mut hi = ask_chars;
            let mut best_body = format_lm_body("", options, Some(0));
            while lo <= hi {
                let mid = lo + (hi - lo) / 2;
                let cand_ask: String = ask.chars().take(mid).collect();
                let cand_body = format_lm_body(&cand_ask, options, Some(0));
                if probe_fits("", &cand_body, hard_cap)? {
                    best_body = cand_body;
                    if mid == ask_chars {
                        break;
                    }
                    lo = mid + 1;
                } else if mid == 0 {
                    break;
                } else {
                    hi = mid - 1;
                }
            }
            assemble("", &best_body)
        }
    };
    let ids = bundle.encode_trunk_ids_untruncated(&prompt)?;
    if ids.is_empty() {
        bail!("build_lm_choice_prompt: empty token encoding");
    }
    Ok(LmChoicePrompt { prompt, ids })
}

pub const IMAGE_MARKER: &str = "<|image|>";
pub const AUDIO_MARKER: &str = "<|audio|>";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MediaKind {
    Image,
    Audio,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum StateSegment {
    Text(String),
    MediaSlot(usize),
}

#[derive(Clone, Debug)]
pub struct MediaSlotSpec {
    pub kind: MediaKind,
    pub soft_count: usize,
}

#[derive(Clone, Debug)]
pub struct MediaTokenPlacement {
    pub slot_idx: usize,
    pub soft_start: usize,
    pub soft_count: usize,
}

#[derive(Clone, Debug)]
pub struct LmChoicePromptMm {
    pub prompt: String,
    pub ids: Vec<u32>,
    pub placements: Vec<MediaTokenPlacement>,
}

/// Parse `state` into ordered text & atomic media segments.
/// - When `media` is empty, `<|image|>` and `<|audio|>` in `state` are preserved as literal text.
/// - When `media` is non-empty and `state` has 0 markers, media slots are prepended in order.
/// - When `media` is non-empty and `state` has >= 1 markers, exact count and modality order must match.
pub fn parse_state_media_segments(state: &str, media: &[MediaKind]) -> Result<Vec<StateSegment>> {
    if media.is_empty() {
        return Ok(vec![StateSegment::Text(state.to_string())]);
    }
    let mut found: Vec<(usize, usize, MediaKind)> = Vec::new();
    let mut cursor = 0usize;
    while cursor < state.len() {
        let rest = &state[cursor..];
        let next_img = rest.find(IMAGE_MARKER).map(|p| (cursor + p, IMAGE_MARKER.len(), MediaKind::Image));
        let next_aud = rest.find(AUDIO_MARKER).map(|p| (cursor + p, AUDIO_MARKER.len(), MediaKind::Audio));
        let picked = match (next_img, next_aud) {
            (Some(a), Some(b)) => {
                if a.0 <= b.0 { Some(a) } else { Some(b) }
            }
            (Some(a), None) => Some(a),
            (None, Some(b)) => Some(b),
            (None, None) => None,
        };
        let Some((pos, len, kind)) = picked else {
            break;
        };
        found.push((pos, len, kind));
        cursor = pos + len;
    }

    if found.is_empty() {
        let mut out = Vec::with_capacity(media.len() + 1);
        for idx in 0..media.len() {
            out.push(StateSegment::MediaSlot(idx));
        }
        if !state.is_empty() {
            out.push(StateSegment::Text(format!("\n{state}")));
        }
        return Ok(out);
    }

    if found.len() != media.len() {
        bail!(
            "media placeholder count mismatch: found {} markers for {} attachments",
            found.len(),
            media.len()
        );
    }
    for (idx, (&(_, _, got), &want)) in found.iter().zip(media.iter()).enumerate() {
        if got != want {
            bail!(
                "media placeholder order mismatch at slot {idx}: expected {want:?}, found {got:?}"
            );
        }
    }

    let mut out = Vec::with_capacity(found.len() * 2 + 1);
    let mut pos = 0usize;
    for (idx, &(start, len, _)) in found.iter().enumerate() {
        if start > pos {
            out.push(StateSegment::Text(state[pos..start].to_string()));
        }
        out.push(StateSegment::MediaSlot(idx));
        pos = start + len;
    }
    if pos < state.len() {
        out.push(StateSegment::Text(state[pos..].to_string()));
    }
    Ok(out)
}

/// Truncate only `StateSegment::Text` segments (60% head + 40% tail across the text char budget)
/// while keeping every `StateSegment::MediaSlot` atomic and intact in order.
pub fn truncate_segments_head_tail(segments: &[StateSegment], max_text_chars: usize) -> Vec<StateSegment> {
    let total_chars: usize = segments
        .iter()
        .map(|seg| match seg {
            StateSegment::Text(t) => t.chars().count(),
            StateSegment::MediaSlot(_) => 0,
        })
        .sum();
    if total_chars <= max_text_chars {
        return segments.to_vec();
    }
    let sep = "\n...\n";
    let sep_len = sep.chars().count();
    let (head_budget, tail_budget, insert_sep) = if max_text_chars > sep_len + 2 {
        let keep = max_text_chars - sep_len;
        let head = (keep * 3) / 5;
        let tail = keep - head;
        (head, tail, true)
    } else {
        (max_text_chars, 0, false)
    };

    // Map global char index [0..total_chars) -> keep front [0..head_budget) and back [total_chars - tail_budget..total_chars)
    let tail_start = total_chars.saturating_sub(tail_budget);
    let mut out = Vec::with_capacity(segments.len() + 1);
    let mut g_pos = 0usize;
    let mut emitted_sep = !insert_sep;

    for seg in segments {
        match seg {
            StateSegment::MediaSlot(idx) => out.push(StateSegment::MediaSlot(*idx)),
            StateSegment::Text(txt) => {
                let mut kept = String::new();
                for ch in txt.chars() {
                    if g_pos < head_budget {
                        kept.push(ch);
                    } else if g_pos >= tail_start {
                        if !emitted_sep && head_budget > 0 {
                            kept.push_str(sep);
                            emitted_sep = true;
                        }
                        kept.push(ch);
                    } else if !emitted_sep && head_budget > 0 && tail_budget > 0 {
                        kept.push_str(sep);
                        emitted_sep = true;
                    }
                    g_pos += 1;
                }
                if !kept.is_empty() {
                    out.push(StateSegment::Text(kept));
                }
            }
        }
    }
    out
}

fn expand_segments_to_ids(
    bundle: &NanoBundle,
    segments: &[StateSegment],
    slots: &[MediaSlotSpec],
) -> Result<(Vec<u32>, Vec<MediaTokenPlacement>)> {
    let g4 = bundle
        .config
        .gemma4
        .as_ref()
        .ok_or_else(|| anyhow::anyhow!("multimodal token expansion requires a gemma4 bundle"))?;
    let mut ids = Vec::new();
    let mut placements = Vec::with_capacity(slots.len());
    for seg in segments {
        match seg {
            StateSegment::Text(t) => {
                let (part, _) = bundle.encode_trunk_ids_raw_with_offsets(t)?;
                ids.extend(part);
            }
            StateSegment::MediaSlot(idx) => {
                let spec = &slots[*idx];
                match spec.kind {
                    MediaKind::Image => {
                        ids.push(g4.boi_token_id);
                        let soft_start = ids.len();
                        ids.extend(std::iter::repeat(g4.image_token_id).take(spec.soft_count));
                        ids.push(g4.eoi_token_id);
                        placements.push(MediaTokenPlacement {
                            slot_idx: *idx,
                            soft_start,
                            soft_count: spec.soft_count,
                        });
                    }
                    MediaKind::Audio => {
                        ids.push(g4.boa_token_id);
                        let soft_start = ids.len();
                        ids.extend(std::iter::repeat(g4.audio_token_id).take(spec.soft_count));
                        ids.push(g4.eoa_token_id);
                        placements.push(MediaTokenPlacement {
                            slot_idx: *idx,
                            soft_start,
                            soft_count: spec.soft_count,
                        });
                    }
                }
            }
        }
    }
    Ok((ids, placements))
}

fn render_segments_preview(segments: &[StateSegment]) -> String {
    let mut out = String::new();
    for seg in segments {
        match seg {
            StateSegment::Text(t) => out.push_str(t),
            StateSegment::MediaSlot(idx) => {
                out.push_str(&format!("<media:{idx}>"));
            }
        }
    }
    out
}

/// Encode text with atomic media segments truncated cleanly to `max_seq` (for non-LM encoders).
/// Fails closed if expanded atomic media spans alone exceed `max_seq`.
pub fn encode_text_with_media_slots(
    bundle: &NanoBundle,
    text: &str,
    slots: &[MediaSlotSpec],
    max_seq: usize,
) -> Result<(Vec<u32>, Vec<MediaTokenPlacement>)> {
    if slots.is_empty() {
        let mut ids = bundle.encode_trunk_ids_untruncated(text)?;
        let cap = max_seq.min(bundle.config.trunk.max_seq);
        if ids.len() > cap {
            ids.truncate(cap);
        }
        return Ok((ids, Vec::new()));
    }
    let cap = max_seq.min(bundle.config.trunk.max_seq);
    if cap == 0 {
        bail!("encode_text_with_media_slots: max_seq must be >= 1");
    }
    let kinds: Vec<MediaKind> = slots.iter().map(|s| s.kind).collect();
    let segments = parse_state_media_segments(text, &kinds)?;
    let (full_ids, full_places) = expand_segments_to_ids(bundle, &segments, slots)?;
    if full_ids.len() <= cap {
        return Ok((full_ids, full_places));
    }
    let total_chars: usize = segments
        .iter()
        .map(|s| match s {
            StateSegment::Text(t) => t.chars().count(),
            StateSegment::MediaSlot(_) => 0,
        })
        .sum();
    let mut lo = 0usize;
    let mut hi = total_chars;
    let mut best: Option<(Vec<u32>, Vec<MediaTokenPlacement>)> = None;
    while lo <= hi {
        let mid = lo + (hi - lo) / 2;
        let cand_segs = truncate_segments_head_tail(&segments, mid);
        let (cand_ids, cand_places) = expand_segments_to_ids(bundle, &cand_segs, slots)?;
        if cand_ids.len() <= cap {
            best = Some((cand_ids, cand_places));
            if mid == total_chars {
                break;
            }
            lo = mid + 1;
        } else if mid == 0 {
            break;
        } else {
            hi = mid - 1;
        }
    }
    best.ok_or_else(|| {
        anyhow::anyhow!(
            "multimodal media spans exceed max_seq ({cap}) even with zero surrounding text"
        )
    })
}

/// Multimodal `choice_lm` prompt builder treating expanded media spans as atomic, non-splittable
/// segments. Fails closed if `media + ask + options` exceed `max_seq`.
pub fn build_lm_choice_prompt_mm(
    bundle: &NanoBundle,
    state: &str,
    ask: &str,
    options: &[(String, String)],
    max_seq: usize,
    slots: &[MediaSlotSpec],
) -> Result<LmChoicePromptMm> {
    if slots.is_empty() {
        let p = build_lm_choice_prompt(bundle, state, ask, options, max_seq)?;
        return Ok(LmChoicePromptMm {
            prompt: p.prompt,
            ids: p.ids,
            placements: Vec::new(),
        });
    }
    if options.is_empty() {
        bail!("build_lm_choice_prompt_mm: options must not be empty");
    }
    if options.len() > ChoiceLmHead::MAX_OPTIONS {
        bail!(
            "build_lm_choice_prompt_mm: {} options exceeds max {}",
            options.len(),
            ChoiceLmHead::MAX_OPTIONS
        );
    }
    let hard_cap = max_seq.min(bundle.config.trunk.max_seq);
    if hard_cap == 0 {
        bail!("build_lm_choice_prompt_mm: max_seq must be >= 1");
    }
    let cap = if hard_cap > 4 { hard_cap - 4 } else { hard_cap };
    let last_letter = (b'A' + (options.len() - 1) as u8) as char;
    let gemma4_style = bundle
        .config
        .gemma4
        .as_ref()
        .map(|g| g.prompt_style.as_deref().unwrap_or("base"));
    let (prefix, suffix, state_header): (&str, String, &str) = match gemma4_style {
        Some("gemma4-chat") => (
            GEMMA4_CHAT_CHOICE_PREFIX,
            format!("\n\nAnswer with the single letter (A-{last_letter}) of the best option:<turn|>\n<|turn>model\n"),
            "",
        ),
        Some(_) => (
            "<bos>",
            format!("\n\nChoose the single best option letter (A-{last_letter}).\nAnswer:\n"),
            "Context:\n",
        ),
        None => (
            LM_CHOICE_SYSTEM_PREFIX,
            format!("\n\nAnswer with the single letter (A-{last_letter}) of the best option:<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"),
            "",
        ),
    };

    let kinds: Vec<MediaKind> = slots.iter().map(|s| s.kind).collect();
    let segments = parse_state_media_segments(state, &kinds)?;
    let full_body = format_lm_body(ask, options, None);
    let prefix_head = format!("{prefix}{state_header}");
    let tail_str = format!("\n\n{full_body}{suffix}");
    let (prefix_ids, _) = bundle.encode_trunk_ids_raw_with_offsets(&prefix_head)?;
    let (tail_ids, _) = bundle.encode_trunk_ids_raw_with_offsets(&tail_str)?;

    let assemble_segs = |segs: &[StateSegment]| -> Result<(String, Vec<u32>, Vec<MediaTokenPlacement>)> {
        let (mid_ids, raw_places) = expand_segments_to_ids(bundle, segs, slots)?;
        let mut ids = Vec::with_capacity(prefix_ids.len() + mid_ids.len() + tail_ids.len());
        ids.extend_from_slice(&prefix_ids);
        let shift = prefix_ids.len();
        ids.extend(mid_ids);
        ids.extend_from_slice(&tail_ids);
        let placements = raw_places
            .into_iter()
            .map(|p| MediaTokenPlacement {
                slot_idx: p.slot_idx,
                soft_start: p.soft_start + shift,
                soft_count: p.soft_count,
            })
            .collect();
        let preview = format!("{prefix_head}{}{tail_str}", render_segments_preview(segs));
        Ok((preview, ids, placements))
    };

    let total_chars: usize = segments
        .iter()
        .map(|s| match s {
            StateSegment::Text(t) => t.chars().count(),
            StateSegment::MediaSlot(_) => 0,
        })
        .sum();
    let (prompt, ids, placements) = {
        let full = assemble_segs(&segments)?;
        if full.1.len() <= cap {
            full
        } else {
            let mut lo = 0usize;
            let mut hi = total_chars;
            let mut best: Option<(String, Vec<u32>, Vec<MediaTokenPlacement>)> = None;
            while lo <= hi {
                let mid = lo + (hi - lo) / 2;
                let cand_segs = truncate_segments_head_tail(&segments, mid);
                let cand = assemble_segs(&cand_segs)?;
                if cand.1.len() <= cap {
                    best = Some(cand);
                    if mid == total_chars {
                        break;
                    }
                    lo = mid + 1;
                } else if mid == 0 {
                    break;
                } else {
                    hi = mid - 1;
                }
            }
            match best {
                Some(b) => b,
                None => {
                    // Check hard_cap with zero text before failing closed
                    let zero_segs = truncate_segments_head_tail(&segments, 0);
                    let zero = assemble_segs(&zero_segs)?;
                    if zero.1.len() <= hard_cap {
                        zero
                    } else {
                        bail!(
                            "multimodal prompt ({} tokens) exceeds max_seq ({hard_cap}): media + ask + options do not fit",
                            zero.1.len()
                        );
                    }
                }
            }
        }
    };
    if ids.is_empty() {
        bail!("build_lm_choice_prompt_mm: empty token encoding");
    }
    Ok(LmChoicePromptMm {
        prompt,
        ids,
        placements,
    })
}

/// Tokenize rows in single-pass `choice_lm` letter-logit mode (`A`..`Z`, `K <= 26`),
/// skipping rows exceeding `max_seq` or `26` options.
pub fn encode_choice_rows_lm(
    bundle: &NanoBundle,
    rows: &[ChoiceRow],
    max_seq: usize,
) -> Result<(Vec<EncodedChoiceRow>, usize)> {
    if max_seq == 0 {
        bail!("encode_choice_rows_lm: max_seq must be >= 1");
    }
    let cap = max_seq.min(bundle.config.trunk.max_seq);
    let mut out = Vec::with_capacity(rows.len());
    let mut skipped = 0usize;
    for (idx, r) in rows.iter().enumerate() {
        if r.options.len() > ChoiceLmHead::MAX_OPTIONS {
            skipped += 1;
            continue;
        }
        let gold_idx = r
            .options
            .iter()
            .position(|o| o.key == r.label)
            .ok_or_else(|| anyhow::anyhow!("row {idx}: label {:?} missing from options", r.label))?;
        let pairs: Vec<(String, String)> = r
            .options
            .iter()
            .map(|o| (o.key.clone(), o.description.clone()))
            .collect();
        let lp = build_lm_choice_prompt(bundle, &r.state, &r.ask, &pairs, cap)?;
        if lp.ids.is_empty() || lp.ids.len() > cap {
            skipped += 1;
            continue;
        }
        let dec_pos = lp.ids.len() - 1;
        let cg = r
            .contrast_group
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string);
        out.push(EncodedChoiceRow {
            id: if r.id.is_empty() { format!("row_{idx}") } else { r.id.clone() },
            source: r.source.clone(),
            contrast_group: cg,
            option_ids: Vec::new(),
            gold_idx,
            span: Some(SpanChoiceEncoded {
                ids: lp.ids,
                opt_positions: vec![0; pairs.len()],
                dec_pos,
                raw_state: r.state.clone(),
                raw_ask: r.ask.clone(),
                raw_options: pairs,
            }),
        });
    }
    Ok((out, skipped))
}

/// Decision head architecture for `nano-choice-sit`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ChoiceHeadMode {
    /// Set-centered `choice_v2` MLP (+ optional bilinear QK) head over span/option hidden states.
    Span,
    /// Pretrained tied-`lm_head` single-pass letter-logit head (`A`..`Z`) + scalar `log_tau`.
    Lm,
}

impl ChoiceHeadMode {
    pub fn parse(s: &str) -> Result<Self> {
        match s {
            "span" | "choice_v2" | "v2" => Ok(Self::Span),
            "lm" | "choice_lm" | "letter" => Ok(Self::Lm),
            other => bail!("unknown --head-mode {other:?} (expected span|lm)"),
        }
    }

    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Span => "span",
            Self::Lm => "lm",
        }
    }
}

/// Checkpoint selection rule for `sit_choice`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ChoicePick {
    DecisionScore,
    Acc,
    Last,
}

impl ChoicePick {
    pub fn parse(s: &str) -> Result<Self> {
        match s {
            "decision-score" | "decision_score" | "best-val" => Ok(Self::DecisionScore),
            "acc" | "val-acc" => Ok(Self::Acc),
            "last" => Ok(Self::Last),
            other => bail!("unknown --pick {other:?} (expected decision-score|acc|last)"),
        }
    }
}

/// Training hyperparameters for `incubator nano-choice-sit`.
#[derive(Clone, Debug)]
pub struct ChoiceSitConfig {
    pub head_mode: ChoiceHeadMode,
    pub hidden_mlp: usize,
    pub qk_dim: usize,
    pub train_lora: bool,
    pub lora_r: usize,
    pub lora_scope: LoraScope,
    pub joint_options: bool,
    pub single_pass: bool,
    pub epochs: usize,
    pub lr_head: f64,
    pub lr_lora: f64,
    pub wd: f64,
    pub w_brier: f64,
    pub warmup_steps: usize,
    pub max_grad_norm: f64,
    pub accumulate: usize,
    /// Co-locate minimal-edit `contrast_group` pairs inside the same `accumulate` optimizer step.
    pub pair_batch: bool,
    pub max_seq: usize,
    pub ckpt_t: usize,
    pub seed: i64,
    pub pick: ChoicePick,
    pub progress_every: usize,
    /// Optional explicit initial `log_tau` for `--head-mode lm` (overrides Step-0 calibration init).
    pub init_log_tau: Option<f64>,
    /// Mid-epoch validation & atomic best-checkpoint interval in training rows (`0` = end-of-epoch only).
    pub eval_every: usize,
    /// Optional path for atomic mid-run best checkpoint saves (`save_choice_sat_atomic`).
    pub ckpt_out: Option<PathBuf>,
    /// Optional base `model.safetensors` for atomic mid-run merged checkpoint saves.
    pub ckpt_merge_into: Option<PathBuf>,
    /// Optional merged output path for atomic mid-run merged checkpoint saves.
    pub ckpt_merged_out: Option<PathBuf>,
}

impl Default for ChoiceSitConfig {
    fn default() -> Self {
        Self {
            head_mode: ChoiceHeadMode::Span,
            hidden_mlp: 256,
            qk_dim: 256,
            train_lora: true,
            lora_r: lora::R,
            lora_scope: LoraScope::UpperAttn,
            joint_options: true,
            single_pass: true,
            epochs: 4,
            lr_head: 3e-4,
            lr_lora: 1e-4,
            wd: 0.01,
            w_brier: 1.0,
            warmup_steps: 20,
            max_grad_norm: 1.0,
            accumulate: 8,
            pair_batch: false,
            max_seq: 1024,
            ckpt_t: 256,
            seed: 42,
            pick: ChoicePick::DecisionScore,
            progress_every: 100,
            init_log_tau: None,
            eval_every: 0,
            ckpt_out: None,
            ckpt_merge_into: None,
            ckpt_merged_out: None,
        }
    }
}

/// Build the per-epoch training index permutation:
/// - When `pair_batch == false`: identical to `crate::keep::order::shuffled(rows.len(), seed, epoch)`.
/// - When `pair_batch == true`:
///   1. Group training indices by non-empty `contrast_group` (deterministic `BTreeMap`): groups
///      with `>= 2` members form a contiguous unit; `None`, empty, or singleton groups are size-1 units.
///   2. Deterministically shuffle unit order AND shuffle internal member order within each multi-row
///      unit so pair A/B ordering is not fixed.
///   3. Pack units into `accumulate`-sized optimizer steps so units of size `2..=acc` do not straddle
///      an `accumulate` step boundary whenever an earlier/later fitting unit (`len <= rem`) is available.
pub fn choice_epoch_order(
    rows: &[EncodedChoiceRow],
    seed: i64,
    epoch: u64,
    accumulate: usize,
    pair_batch: bool,
) -> Vec<usize> {
    if !pair_batch {
        return crate::keep::order::shuffled(rows.len(), seed, epoch);
    }
    let n = rows.len();
    if n <= 1 {
        return (0..n).collect();
    }

    // 1. Deterministic unit construction (BTreeMap guarantees hash-independent ordering).
    let mut grouped: BTreeMap<&str, Vec<usize>> = BTreeMap::new();
    let mut ungrouped: Vec<usize> = Vec::new();
    for (idx, row) in rows.iter().enumerate() {
        match row
            .contrast_group
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            Some(cg) => grouped.entry(cg).or_default().push(idx),
            None => ungrouped.push(idx),
        }
    }
    let mut raw_units: Vec<Vec<usize>> = Vec::with_capacity(grouped.len() + ungrouped.len());
    for (_, members) in grouped {
        raw_units.push(members);
    }
    for idx in ungrouped {
        raw_units.push(vec![idx]);
    }

    // 2. Shuffle unit order AND intra-unit member order deterministically.
    let unit_perm = crate::keep::order::shuffled(raw_units.len(), seed, epoch);
    let mut units: Vec<Vec<usize>> = Vec::with_capacity(raw_units.len());
    for (pos, &ui) in unit_perm.iter().enumerate() {
        let mut u = std::mem::take(&mut raw_units[ui]);
        if u.len() > 1 {
            let sub_epoch = epoch
                .wrapping_mul(1_000_003)
                .wrapping_add((pos as u64).wrapping_add(1));
            let inner = crate::keep::order::shuffled(u.len(), seed, sub_epoch);
            u = inner.into_iter().map(|k| u[k]).collect();
        }
        units.push(u);
    }

    // 3. O(N) step-boundary packing: keep multi-row units (`2..=acc`) inside one `accumulate` step
    //    by pulling the earliest unused fitting unit (`len <= rem`) when a unit would straddle.
    let acc = accumulate.max(1);
    if acc <= 1 {
        return units.into_iter().flatten().collect();
    }
    let mut by_len: BTreeMap<usize, VecDeque<usize>> = BTreeMap::new();
    let mut rem_count_by_len: BTreeMap<usize, usize> = BTreeMap::new();
    for (ui, u) in units.iter().enumerate() {
        *rem_count_by_len.entry(u.len()).or_insert(0) += 1;
        if u.len() <= acc {
            by_len.entry(u.len()).or_default().push_back(ui);
        }
    }
    let pop_earliest = |by_len: &mut BTreeMap<usize, VecDeque<usize>>,
                        used: &[bool],
                        min_idx: usize,
                        lo_len: usize,
                        hi_len: usize|
     -> Option<usize> {
        let mut best: Option<(usize, usize)> = None;
        for (&len_k, q) in by_len.range_mut(lo_len..=hi_len) {
            while let Some(&front) = q.front() {
                if used[front] || front <= min_idx {
                    q.pop_front();
                } else {
                    break;
                }
            }
            if let Some(&cand) = q.front() {
                if best.is_none_or(|(b_idx, _)| cand < b_idx) {
                    best = Some((cand, len_k));
                }
            }
        }
        best.map(|(cand, len_k)| {
            if let Some(q) = by_len.get_mut(&len_k) {
                q.pop_front();
            }
            cand
        })
    };
    let mut used = vec![false; units.len()];
    let mut out = Vec::with_capacity(n);
    let mut head = 0usize;
    while head < units.len() {
        while head < units.len() && used[head] {
            head += 1;
        }
        if head >= units.len() {
            break;
        }
        let rem = acc - (out.len() % acc);
        let ulen = units[head].len();
        let rem_singletons = rem_count_by_len.get(&1).copied().unwrap_or(0);
        let rem_even_pairs = rem_count_by_len.get(&2).copied().unwrap_or(0);
        // Parity guard for even `acc`: defer the single leftover odd singleton until after pairs
        // so it cannot flip `out.len()` odd permanently and cascade-split every remaining pair.
        let pick = if acc % 2 == 0
            && ulen == 1
            && out.len() % 2 == 0
            && rem >= 2
            && rem_singletons == 1
            && rem_even_pairs > 0
        {
            pop_earliest(&mut by_len, &used, head, 2, rem).unwrap_or(head)
        } else if ulen <= rem || ulen > acc {
            head
        } else {
            pop_earliest(&mut by_len, &used, head, 1, rem).unwrap_or(head)
        };
        used[pick] = true;
        if let Some(c) = rem_count_by_len.get_mut(&units[pick].len()) {
            *c = c.saturating_sub(1);
        }
        out.extend_from_slice(&units[pick]);
    }
    out
}

impl ChoiceSitConfig {
    pub fn validate(&self) -> Result<()> {
        if self.head_mode == ChoiceHeadMode::Span && self.hidden_mlp == 0 {
            bail!("--hidden-mlp must be > 0");
        }
        if self.head_mode == ChoiceHeadMode::Span && self.single_pass && !self.joint_options {
            bail!("single_pass requires joint_options (pass --no-single-pass when disabling joint options)");
        }
        if self.train_lora && self.lora_r == 0 {
            bail!("--lora-r must be >= 1");
        }
        if !self.lr_head.is_finite() || self.lr_head <= 0.0 {
            bail!("--lr {} must be finite and > 0", self.lr_head);
        }
        if !self.lr_lora.is_finite() || self.lr_lora <= 0.0 {
            bail!("--lr-lora {} must be finite and > 0", self.lr_lora);
        }
        if !self.wd.is_finite() || self.wd < 0.0 {
            bail!("--wd {} must be finite and >= 0", self.wd);
        }
        if !self.w_brier.is_finite() || self.w_brier < 0.0 {
            bail!("--w-brier {} must be finite and >= 0", self.w_brier);
        }
        if !self.max_grad_norm.is_finite() || self.max_grad_norm <= 0.0 {
            bail!("--max-grad-norm {} must be finite and > 0", self.max_grad_norm);
        }
        if self.accumulate == 0 {
            bail!("--accumulate must be >= 1");
        }
        if self.max_seq == 0 {
            bail!("--max-seq must be >= 1");
        }
        if let Some(lt) = self.init_log_tau {
            if !lt.is_finite() {
                bail!("--init-log-tau {lt} must be finite");
            }
            if self.head_mode != ChoiceHeadMode::Lm {
                bail!("--init-log-tau is only supported with --head-mode lm");
            }
        }
        if self.ckpt_merge_into.is_some() != self.ckpt_merged_out.is_some() {
            bail!("ckpt_merge_into and ckpt_merged_out must be supplied together");
        }
        Ok(())
    }
}

/// Evaluation metrics matching Artificial Analysis Decision Score + contrast-pair symmetry.
#[derive(Clone, Debug, Default, Serialize)]
pub struct ChoiceEvalMetrics {
    pub n_rows: usize,
    pub loss: f64,
    pub nll: f64,
    pub acc: f64,
    pub brier_mc: f64,
    pub decision_score_mc: f64,
    pub contrast_groups: usize,
    pub pair_acc: Option<f64>,
    pub tau: f64,
}

/// Output of `sit_choice`: trained weights + sheet metadata + final metrics.
pub struct ChoiceSitOut {
    pub entries: Vec<(String, Vec<usize>, Vec<f32>)>,
    pub sheet: Value,
    pub val_metrics: ChoiceEvalMetrics,
    pub val_cal_pre: Option<ChoiceEvalMetrics>,
    pub val_cal_post: Option<ChoiceEvalMetrics>,
    pub log_tau: f32,
}

/// On-device trainable parameters for `choice_v2` MLP (+ optional bilinear query-key) head.
struct HeadTensors {
    ln_w: Tensor,
    ln_b: Tensor,
    w1: Tensor,
    b1: Tensor,
    w2: Tensor,
    b2: Tensor,
    wq: Option<Tensor>,
    wk: Option<Tensor>,
}

impl HeadTensors {
    fn birth<D: Device + 'static>(
        tape: &mut Tape<D>,
        h: usize,
        hid: usize,
        feat_mult: usize,
        qk_dim: usize,
        seed: u64,
    ) -> Result<Self> {
        if qk_dim > 0 && feat_mult != 4 {
            bail!("HeadTensors::birth: bilinear qk_dim={qk_dim} requires feat_mult=4, got {feat_mult}");
        }
        let mut rng = ChaCha20Rng::seed_from_u64(seed);
        let in_dim = feat_mult * h;
        let ln_w = vec![1.0f32; h];
        let ln_b = vec![0.0f32; h];
        let w1_std = (1.0 / in_dim as f64).sqrt();
        let w1 = sample_normal_f32(&mut rng, hid * in_dim, w1_std);
        let b1 = vec![0.0f32; hid];
        let w2 = sample_normal_f32(&mut rng, hid, 0.01);
        let b2 = vec![0.0f32; 1];

        let (wq, wk) = if qk_dim > 0 {
            // std = 0.5 / sqrt(h) => Var(q_j) = Var(k_j) = 0.25 => std(dot(q,k)/sqrt(d_qk)) = 0.25
            let qk_std = (0.25 / h as f64).sqrt();
            let wq_v = sample_normal_f32(&mut rng, qk_dim * h, qk_std);
            let wk_v = sample_normal_f32(&mut rng, qk_dim * h, qk_std);
            (
                Some(tape.leaf_f32("choice_v2.wq", &[qk_dim, h], &wq_v, Life::Persistent, true)?),
                Some(tape.leaf_f32("choice_v2.wk", &[qk_dim, h], &wk_v, Life::Persistent, true)?),
            )
        } else {
            (None, None)
        };

        Ok(Self {
            ln_w: tape.leaf_f32("choice_v2.ln_w", &[h], &ln_w, Life::Persistent, true)?,
            ln_b: tape.leaf_f32("choice_v2.ln_b", &[h], &ln_b, Life::Persistent, true)?,
            w1: tape.leaf_f32("choice_v2.w1", &[hid, in_dim], &w1, Life::Persistent, true)?,
            b1: tape.leaf_f32("choice_v2.b1", &[hid], &b1, Life::Persistent, true)?,
            w2: tape.leaf_f32("choice_v2.w2", &[1, hid], &w2, Life::Persistent, true)?,
            b2: tape.leaf_f32("choice_v2.b2", &[1], &b2, Life::Persistent, true)?,
            wq,
            wk,
        })
    }

    fn named_tensors(&self) -> Vec<(&'static str, Tensor)> {
        let mut out = vec![
            ("choice_v2.ln_w", self.ln_w.clone()),
            ("choice_v2.ln_b", self.ln_b.clone()),
            ("choice_v2.w1", self.w1.clone()),
            ("choice_v2.b1", self.b1.clone()),
            ("choice_v2.w2", self.w2.clone()),
            ("choice_v2.b2", self.b2.clone()),
        ];
        if let (Some(wq), Some(wk)) = (&self.wq, &self.wk) {
            out.push(("choice_v2.wq", wq.clone()));
            out.push(("choice_v2.wk", wk.clone()));
        }
        out
    }
}

fn sample_normal_f32(rng: &mut ChaCha20Rng, n: usize, std_dev: f64) -> Vec<f32> {
    let mut out = Vec::with_capacity(n);
    while out.len() < n {
        let u1 = (((rng.next_u64() >> 11) as f64) + 0.5) / ((1u64 << 53) as f64);
        let u2 = ((rng.next_u64() >> 11) as f64) / ((1u64 << 53) as f64);
        let r = (-2.0 * u1.ln()).sqrt() * std_dev;
        let th = std::f64::consts::TAU * u2;
        out.push((r * th.cos()) as f32);
        if out.len() < n {
            out.push((r * th.sin()) as f32);
        }
    }
    out
}

/// Set-centered `choice_v2` forward on `Tape<D>`: `[K, h]` -> raw logits `[1, K]`.
/// Matches `ChoiceV2Head::raw_logits` identically.
fn choice_v2_raw_logits_tape<D: Device + 'static>(
    tape: &mut Tape<D>,
    hp: &HeadTensors,
    h_mat: &Tensor,
) -> Result<Tensor> {
    let k = h_mat.shape[0];
    let ln = tape.op(Op::LayerNorm { eps: LN_EPS }, &[h_mat])?;
    let u = tape.op(Op::Mul, &[&ln, &hp.ln_w])?;
    let u = tape.op(Op::Add, &[&u, &hp.ln_b])?;
    let mu = tape.op(Op::MeanRows, &[&u])?;
    let neg_mu = tape.op(Op::Scale(-1.0), &[&mu])?;
    let diff = tape.op(Op::Add, &[&u, &neg_mu])?;
    let feat = tape.op(Op::Concat, &[&u, &diff])?;
    let h1 = tape.op(Op::Matmul { ta: false, tb: true }, &[&feat, &hp.w1])?;
    let h1 = tape.op(Op::Add, &[&h1, &hp.b1])?;
    let h1 = tape.op(Op::Gelu, &[&h1])?;
    let z = tape.op(Op::Matmul { ta: false, tb: true }, &[&h1, &hp.w2])?;
    let z = tape.op(Op::Add, &[&z, &hp.b2])?;
    Ok(tape.op(Op::Reshape { shape: Rc::from(vec![1, k]) }, &[&z])?)
}

/// Single-pass global-query set-centered (+ optional multiplicative Hadamard & bilinear QK)
/// `choice_v2` forward on `Tape<D>`:
/// - Additive span (`wq/wk = None`): `[u_k, u_k - mean(u), u_dec]` (`[K, 3*h]`) -> MLP `[1, K]`
/// - Bilinear span (`wq/wk = Some`): `[u_k, u_k - mean(u), u_dec, u_k * u_dec]` (`[K, 4*h]`)
///   -> `z_mlp[k] + dot(wq * u_dec, wk * u_k) / sqrt(d_qk)` (`[1, K]`).
/// Matches `ChoiceV2Head::raw_logits_span` identically.
fn choice_v2_span_raw_logits_tape<D: Device + 'static>(
    tape: &mut Tape<D>,
    hp: &HeadTensors,
    seq: &Tensor,
    opt_positions: &[usize],
    dec_pos: usize,
) -> Result<Tensor> {
    let k = opt_positions.len();
    let t_len = seq.shape[0];
    if k == 0 {
        bail!("choice_v2_span_raw_logits_tape: empty opt_positions");
    }
    if dec_pos >= t_len || opt_positions.iter().any(|&p| p >= t_len) {
        bail!("choice_v2_span_raw_logits_tape: position out of bounds for seq len {t_len}");
    }
    let opt_ids: Vec<u32> = opt_positions.iter().map(|&p| p as u32).collect();
    let h_opts = tape.op(Op::GetRows { ids: Rc::from(opt_ids) }, &[seq])?;
    let h_dec_1 = tape.op(Op::GetRows { ids: Rc::from(vec![dec_pos as u32]) }, &[seq])?;
    let ln_opts = tape.op(Op::LayerNorm { eps: LN_EPS }, &[&h_opts])?;
    let u = tape.op(Op::Mul, &[&ln_opts, &hp.ln_w])?;
    let u = tape.op(Op::Add, &[&u, &hp.ln_b])?;
    let ln_dec = tape.op(Op::LayerNorm { eps: LN_EPS }, &[&h_dec_1])?;
    let u_dec_1 = tape.op(Op::Mul, &[&ln_dec, &hp.ln_w])?;
    let u_dec_1 = tape.op(Op::Add, &[&u_dec_1, &hp.ln_b])?;
    let u_dec_k = tape.op(Op::GetRows { ids: Rc::from(vec![0u32; k]) }, &[&u_dec_1])?;
    let mu = tape.op(Op::MeanRows, &[&u])?;
    let neg_mu = tape.op(Op::Scale(-1.0), &[&mu])?;
    let diff = tape.op(Op::Add, &[&u, &neg_mu])?;
    let feat_ud = tape.op(Op::Concat, &[&u, &diff])?;
    let feat_3 = tape.op(Op::Concat, &[&feat_ud, &u_dec_k])?;
    if let (Some(ref wq), Some(ref wk)) = (&hp.wq, &hp.wk) {
        let u_mul = tape.op(Op::Mul, &[&u, &u_dec_k])?;
        let feat = tape.op(Op::Concat, &[&feat_3, &u_mul])?;
        let h1 = tape.op(Op::Matmul { ta: false, tb: true }, &[&feat, &hp.w1])?;
        let h1 = tape.op(Op::Add, &[&h1, &hp.b1])?;
        let h1 = tape.op(Op::Gelu, &[&h1])?;
        let z_mlp = tape.op(Op::Matmul { ta: false, tb: true }, &[&h1, &hp.w2])?;
        let z_mlp = tape.op(Op::Add, &[&z_mlp, &hp.b2])?;
        let z_mlp = tape.op(Op::Reshape { shape: Rc::from(vec![1, k]) }, &[&z_mlp])?;

        let d_qk = wq.shape[0];
        let q = tape.op(Op::Matmul { ta: false, tb: true }, &[&u_dec_1, wq])?;
        let key = tape.op(Op::Matmul { ta: false, tb: true }, &[&u, wk])?;
        let qk_raw = tape.op(Op::Matmul { ta: false, tb: true }, &[&q, &key])?;
        let z_qk = tape.op(Op::Scale(1.0 / (d_qk as f64).sqrt()), &[&qk_raw])?;
        Ok(tape.op(Op::Add, &[&z_mlp, &z_qk])?)
    } else {
        let h1 = tape.op(Op::Matmul { ta: false, tb: true }, &[&feat_3, &hp.w1])?;
        let h1 = tape.op(Op::Add, &[&h1, &hp.b1])?;
        let h1 = tape.op(Op::Gelu, &[&h1])?;
        let z = tape.op(Op::Matmul { ta: false, tb: true }, &[&h1, &hp.w2])?;
        let z = tape.op(Op::Add, &[&z, &hp.b2])?;
        Ok(tape.op(Op::Reshape { shape: Rc::from(vec![1, k]) }, &[&z])?)
    }
}

/// Single-pass tied-`lm_head` letter-logit readout on `Tape<D>`:
/// `seq [T, h]` -> last token `h_last [1, h]` dotted with frozen `e_letters[0..k]` (`[k, h]`)
/// -> raw logits `[1, k]`. Matches `ChoiceLmHead::raw_logits` identically.
fn choice_lm_raw_logits_tape<D: Device + 'static>(
    tape: &mut Tape<D>,
    e_letters: &Tensor,
    seq: &Tensor,
    k: usize,
) -> Result<Tensor> {
    let t_len = seq.shape[0];
    if t_len == 0 {
        bail!("choice_lm_raw_logits_tape: empty seq");
    }
    if k == 0 || k > ChoiceLmHead::MAX_OPTIONS {
        bail!("choice_lm_raw_logits_tape: option count {k} out of range 1..={}", ChoiceLmHead::MAX_OPTIONS);
    }
    let h_last = tape.op(Op::GetRows { ids: Rc::from(vec![(t_len - 1) as u32]) }, &[seq])?;
    let cand_ids: Vec<u32> = (0..k as u32).collect();
    let e_cand = tape.op(Op::GetRows { ids: Rc::from(cand_ids) }, &[e_letters])?;
    Ok(tape.op(Op::Matmul { ta: false, tb: true }, &[&h_last, &e_cand])?)
}

/// Scale raw logits `[1, K]` by scalar leaf `inv_tau [1]` using suffix broadcast (`[K, 1] * [1] -> [1, K]`).
fn choice_lm_scale_logits_tape<D: Device + 'static>(
    tape: &mut Tape<D>,
    z_raw: &Tensor,
    inv_tau: &Tensor,
) -> Result<Tensor> {
    let k = z_raw.shape[1];
    let z_col = tape.op(Op::Reshape { shape: Rc::from(vec![k, 1]) }, &[z_raw])?;
    let scaled = tape.op(Op::Mul, &[&z_col, inv_tau])?;
    Ok(tape.op(Op::Reshape { shape: Rc::from(vec![1, k]) }, &[&scaled])?)
}

/// Multi-choice `CE + w_brier * Brier_mc` loss on `Tape<D>`: `z [1, K]` -> scalar `[1]`.
/// `Brier_mc = 0.5 * sum_k (p_k - y_k)^2` (in `[0, 1]`, matching Decision Score `50*(1 + Acc - Brier)`).
fn choice_v2_loss_tape<D: Device + 'static>(
    tape: &mut Tape<D>,
    z: &Tensor,
    gold_idx: usize,
    w_brier: f64,
) -> Result<Tensor> {
    let k = z.shape[1];
    let ls = tape.op(Op::LogSoftmax { chunk: 64 }, &[z])?;
    let lp = tape.op(Op::GatherTarget { ids: Rc::from(vec![gold_idx as u32]) }, &[&ls])?;
    let ce = tape.op(Op::Scale(-1.0), &[&lp])?;
    if w_brier <= 0.0 {
        return Ok(ce);
    }
    let p = tape.op(Op::SoftmaxSink, &[z])?;
    let mut neg_y = vec![0.0f64; k];
    neg_y[gold_idx] = -1.0;
    let ny_t = tape.input("choice.neg_y", &[1, k], DType::F32, &neg_y)?;
    let d = tape.op(Op::Add, &[&p, &ny_t])?;
    let sq = tape.op(Op::Mul, &[&d, &d])?;
    let ones = vec![0.5 * w_brier; k];
    let ones_t = tape.input("choice.brier_w", &[k, 1], DType::F32, &ones)?;
    let br = tape.op(Op::Matmul { ta: false, tb: false }, &[&sq, &ones_t])?;
    let br = tape.op(Op::Reshape { shape: Rc::from(vec![1]) }, &[&br])?;
    Ok(tape.op(Op::Add, &[&ce, &br])?)
}

fn softmax_slice(zs: &[f64]) -> Vec<f64> {
    let m = zs.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let mut exps: Vec<f64> = zs.iter().map(|&v| (v - m).exp()).collect();
    let s: f64 = exps.iter().sum::<f64>().max(1e-30);
    for v in &mut exps {
        *v /= s;
    }
    exps
}

/// Evaluate precomputed `(row, raw_logits)` at temperature `tau = exp(clamp(log_tau, -4, 4))`.
pub fn score_raw_logits(
    rows: &[EncodedChoiceRow],
    raw_logits: &[Vec<f64>],
    log_tau: f64,
    w_brier: f64,
) -> ChoiceEvalMetrics {
    let tau = log_tau.clamp(ChoiceV2Head::LOG_TAU_MIN, ChoiceV2Head::LOG_TAU_MAX).exp();
    let n = rows.len().min(raw_logits.len());
    if n == 0 {
        return ChoiceEvalMetrics { tau, ..ChoiceEvalMetrics::default() };
    }
    let mut sum_nll = 0.0f64;
    let mut sum_brier = 0.0f64;
    let mut correct = 0usize;
    let mut groups: BTreeMap<&str, (usize, usize)> = BTreeMap::new();

    for (row, raw) in rows.iter().zip(raw_logits).take(n) {
        let scaled: Vec<f64> = raw.iter().map(|&z| z / tau).collect();
        let p = softmax_slice(&scaled);
        let p_gold = p[row.gold_idx].max(1e-12);
        sum_nll += -p_gold.ln();
        let mut brier = 0.0f64;
        for (i, &pi) in p.iter().enumerate() {
            let y = if i == row.gold_idx { 1.0 } else { 0.0 };
            let diff = pi - y;
            brier += diff * diff;
        }
        sum_brier += 0.5 * brier;

        let mut pick = 0usize;
        let mut best_p = f64::NEG_INFINITY;
        for (i, &pi) in p.iter().enumerate() {
            if pi > best_p {
                best_p = pi;
                pick = i;
            }
        }
        let ok = pick == row.gold_idx;
        if ok {
            correct += 1;
        }
        if let Some(ref cg) = row.contrast_group {
            let e = groups.entry(cg.as_str()).or_insert((0, 0));
            e.0 += 1;
            if ok {
                e.1 += 1;
            }
        }
    }

    let inv = 1.0 / (n as f64);
    let nll = sum_nll * inv;
    let brier_mc = sum_brier * inv;
    let acc = (correct as f64) * inv;
    let decision_score_mc = 50.0 * (1.0 + acc - brier_mc);
    let loss = nll + w_brier * brier_mc;

    let mut cg_total = 0usize;
    let mut cg_pass = 0usize;
    for &(cnt, ok_cnt) in groups.values() {
        if cnt >= 2 {
            cg_total += 1;
            if ok_cnt == cnt {
                cg_pass += 1;
            }
        }
    }
    let pair_acc = if cg_total > 0 {
        Some((cg_pass as f64) / (cg_total as f64))
    } else {
        None
    };

    ChoiceEvalMetrics {
        n_rows: n,
        loss,
        nll,
        acc,
        brier_mc,
        decision_score_mc,
        contrast_groups: cg_total,
        pair_acc,
        tau,
    }
}

/// Fit scalar `log_tau` in `[-3.0, 3.0]` minimizing `NLL(tau) + w_brier * Brier_mc(tau)` on `val_cal`.
pub fn calibrate_log_tau(
    rows: &[EncodedChoiceRow],
    raw_logits: &[Vec<f64>],
    w_brier: f64,
) -> f64 {
    if rows.is_empty() || raw_logits.is_empty() {
        return 0.0;
    }
    let obj = |lt: f64| -> f64 { score_raw_logits(rows, raw_logits, lt, w_brier).loss };
    let mut best_lt = 0.0f64;
    let mut best_val = obj(0.0);
    for i in -60..=60 {
        let lt = (i as f64) * 0.05;
        let v = obj(lt);
        if v < best_val {
            best_val = v;
            best_lt = lt;
        }
    }
    let mut lo = (best_lt - 0.1).max(-3.0);
    let mut hi = (best_lt + 0.1).min(3.0);
    let phi = 0.5 * (5.0f64.sqrt() - 1.0);
    let mut c = hi - phi * (hi - lo);
    let mut d = lo + phi * (hi - lo);
    let mut fc = obj(c);
    let mut fd = obj(d);
    for _ in 0..40 {
        if fc < fd {
            hi = d;
            d = c;
            fd = fc;
            c = hi - phi * (hi - lo);
            fc = obj(c);
        } else {
            lo = c;
            c = d;
            fc = fd;
            d = lo + phi * (hi - lo);
            fd = obj(d);
        }
    }
    let mid = 0.5 * (lo + hi);
    if obj(mid) < best_val { mid } else { best_lt }
}

fn cosine_warmup_scale(step_1based: usize, warmup_steps: usize, total_steps: usize) -> f64 {
    let s = step_1based.max(1);
    let tot = total_steps.max(1);
    if warmup_steps > 0 && s <= warmup_steps {
        return (s as f64) / (warmup_steps as f64);
    }
    if tot <= warmup_steps {
        return 1.0;
    }
    let prog = ((s - warmup_steps) as f64 / (tot - warmup_steps) as f64).clamp(0.0, 1.0);
    0.1 + 0.9 * 0.5 * (1.0 + (std::f64::consts::PI * prog).cos())
}

#[allow(clippy::too_many_arguments)]
fn eval_split<D: Device + 'static>(
    tape: &mut Tape<D>,
    body: &Body,
    lora_opt: Option<&WellLora>,
    tables: &Tables,
    hp: Option<&HeadTensors>,
    e_letters: Option<&Tensor>,
    rows: &[EncodedChoiceRow],
    single_pass: bool,
    log_tau: f64,
    w_brier: f64,
) -> Result<(ChoiceEvalMetrics, Vec<Vec<f64>>)> {
    let h = body.cfg.hidden;
    let held = Ckpt::ALL;
    let mut all_raw: Vec<Vec<f64>> = Vec::with_capacity(rows.len());
    for row in rows {
        if let Some(el) = e_letters {
            let sp = row
                .span
                .as_ref()
                .ok_or_else(|| anyhow::anyhow!("eval_split(lm): row {} missing span/lm encoding", row.id))?;
            let seq = body.encode_ckpt(tape, &sp.ids, tables, "ev", lora_opt, held)?;
            let z = choice_lm_raw_logits_tape(tape, el, &seq, sp.raw_options.len())?;
            let raw = tape.read(&z)?;
            tape.end_step()?;
            if let Some(vk) = as_vk(&mut tape.dev) {
                vk.settle()?;
            }
            all_raw.push(raw);
        } else if single_pass {
            let hp = hp.ok_or_else(|| anyhow::anyhow!("eval_split(single_pass): missing HeadTensors"))?;
            let sp = row
                .span
                .as_ref()
                .ok_or_else(|| anyhow::anyhow!("eval_split(single_pass): row {} missing span encoding", row.id))?;
            let seq = body.encode_ckpt(tape, &sp.ids, tables, "ev", lora_opt, held)?;
            let z = choice_v2_span_raw_logits_tape(tape, hp, &seq, &sp.opt_positions, sp.dec_pos)?;
            let raw = tape.read(&z)?;
            tape.end_step()?;
            if let Some(vk) = as_vk(&mut tape.dev) {
                vk.settle()?;
            }
            all_raw.push(raw);
        } else {
            let hp = hp.ok_or_else(|| anyhow::anyhow!("eval_split(multi-pass): missing HeadTensors"))?;
            let k = row.option_ids.len();
            let mut h_rows = Vec::with_capacity(k * h);
            for opt_ids in &row.option_ids {
                let seq = body.encode_ckpt(tape, opt_ids, tables, "ev", lora_opt, held)?;
                let p = pool(tape, &seq, Pool::Last)?;
                let vals = tape.read(&p)?;
                h_rows.extend_from_slice(&vals);
                tape.end_step()?;
                if let Some(vk) = as_vk(&mut tape.dev) {
                    vk.settle()?;
                }
            }
            let h_in = tape.input("choice.ev_H", &[k, h], DType::F32, &h_rows)?;
            let z = choice_v2_raw_logits_tape(tape, hp, &h_in)?;
            let raw = tape.read(&z)?;
            tape.end_step()?;
            if let Some(vk) = as_vk(&mut tape.dev) {
                vk.settle()?;
            }
            all_raw.push(raw);
        }
    }
    let metrics = score_raw_logits(rows, &all_raw, log_tau, w_brier);
    Ok((metrics, all_raw))
}

fn read_weights_f32<D: Device + 'static>(tape: &Tape<D>, tensors: &[&Tensor]) -> Result<Vec<Vec<f32>>> {
    tensors
        .iter()
        .map(|t| Ok(tape.read(t)?.into_iter().map(|v| v as f32).collect()))
        .collect()
}

fn upload_weights_f32<D: Device + 'static>(
    tape: &mut Tape<D>,
    tensors: &[&Tensor],
    weights: &[Vec<f32>],
) -> Result<()> {
    for (t, w) in tensors.iter().zip(weights) {
        tape.dev.upload_f32(t, w)?;
    }
    Ok(())
}

/// Train `choice_v2` (+ optional `lora_choice`) end-to-end on frozen trunk `bundle`.
///
/// Uses an exact 3-phase step (Phase A: no-grad option pooling -> Phase B: `choice_v2` forward+backward
/// yielding exact `dL/dH` -> Phase C: per-option `Body::encode_ckpt` backward with `gout = dL/dh_k`)
/// so peak VRAM stays `O(1)` in the number of options `K` while producing exact joint gradients.
pub fn sit_choice<D: Device + 'static>(
    dev: D,
    bundle: &NanoBundle,
    train_rows: &[EncodedChoiceRow],
    val_rows: &[EncodedChoiceRow],
    val_cal_rows: Option<&[EncodedChoiceRow]>,
    cfg: &ChoiceSitConfig,
    log: &mut dyn FnMut(&str),
) -> Result<ChoiceSitOut> {
    cfg.validate()?;
    if let (Some(mi), Some(mo)) = (&cfg.ckpt_merge_into, &cfg.ckpt_merged_out) {
        let mi_c = resolve_canonical_path(mi)?;
        let mo_c = resolve_canonical_path(mo)?;
        if mi_c == mo_c {
            bail!("sit_choice: ckpt_merged_out {} collides with ckpt_merge_into {}", mo.display(), mi.display());
        }
        if let Some(ref co) = cfg.ckpt_out {
            let co_c = resolve_canonical_path(co)?;
            if co_c == mi_c || co_c == mo_c {
                bail!("sit_choice: ckpt_out {} collides with ckpt_merge_into/ckpt_merged_out", co.display());
            }
        }
    }
    if cfg.epochs == 0 && val_rows.is_empty() && val_cal_rows.is_none() {
        bail!("sit_choice: --epochs 0 requires at least --val or --val-cal");
    }
    if cfg.epochs > 0 && train_rows.is_empty() {
        bail!("sit_choice: no training rows within max_seq={}", cfg.max_seq);
    }
    if matches!(val_cal_rows, Some([])) {
        bail!("sit_choice: explicit val_cal split has 0 usable rows within max_seq={}", cfg.max_seq);
    }
    if bundle.config.is_gemma4() {
        if cfg.head_mode != ChoiceHeadMode::Lm {
            bail!("sit_choice: Gemma-4 bundles require --head-mode lm");
        }
        return sit_choice_gemma4(dev, bundle, train_rows, val_rows, val_cal_rows, cfg, log);
    }
    let is_lm = cfg.head_mode == ChoiceHeadMode::Lm;
    let uses_span_rows = is_lm || cfg.single_pass;
    for (split_name, slice) in [
        ("train", train_rows),
        ("val", val_rows),
        ("val_cal", val_cal_rows.unwrap_or(&[])),
    ] {
        for r in slice {
            if uses_span_rows {
                if r.span.is_none() {
                    bail!("sit_choice({}): {split_name} row {} missing span/lm encoding", cfg.head_mode.as_str(), r.id);
                }
                if is_lm && r.span.as_ref().unwrap().raw_options.len() > ChoiceLmHead::MAX_OPTIONS {
                    bail!("sit_choice(lm): {split_name} row {} exceeds 26 options", r.id);
                }
            } else if r.option_ids.is_empty() {
                bail!("sit_choice(multi-pass): {split_name} row {} has empty option_ids", r.id);
            }
        }
    }
    let body_cfg: BodyCfg = bundle.config.trunk.to_body_cfg();
    let h = body_cfg.hidden;
    let cap = cfg.max_seq.min(bundle.config.trunk.max_seq);
    let t0 = std::time::Instant::now();

    let mut tape = Tape::new(dev);
    if let Some(vk) = as_vk(&mut tape.dev) {
        vk.record = std::env::var("INCUBATOR_VK_RECORD").as_deref() != Ok("0");
    }
    let body = Body::load_from_archive(&mut tape, body_cfg.clone(), &bundle.model, "", false)?;
    let l4 = matches!(as_vk(&mut tape.dev), Some(vk) if vk.gpu.coopmat_bf16);
    if l4 {
        let vt = as_vk_tape(&mut tape).context("L4 on non-Vulkan device")?;
        let n_shad = body.shadow_bf16(vt)?;
        log(&format!("L4: {n_shad} frozen body weights in bf16 cooperative-matrix shadows"));
    }

    let seed_u = cfg.seed.rem_euclid(1i64 << 62) as u64;
    let eff_qk_dim = if !is_lm && cfg.single_pass { cfg.qk_dim } else { 0 };
    let feat_mult = if is_lm || !cfg.single_pass {
        2
    } else if eff_qk_dim > 0 {
        4
    } else {
        3
    };
    let hp = if is_lm {
        None
    } else {
        Some(HeadTensors::birth(
            &mut tape,
            h,
            cfg.hidden_mlp,
            feat_mult,
            eff_qk_dim,
            seed_u.wrapping_mul(104729).wrapping_add(17),
        )?)
    };
    let e_letters = if is_lm {
        let letter_ids = ChoiceLmHead::resolve_letter_tok_ids(bundle)?;
        let (cols, rows_f32) = bundle.model.gather_rows_f32("embed.weight", &letter_ids)?;
        if cols != h {
            bail!("sit_choice(lm): embed.weight hidden dim {cols} != {h}");
        }
        Some(tape.leaf_f32("choice_lm.e_letters", &[26, h], &rows_f32, Life::Persistent, false)?)
    } else {
        None
    };

    let lora_active = cfg.train_lora && cfg.epochs > 0;
    let lora_alpha = (cfg.lora_r as f64) * 2.0;
    let lr_bank = if lora_active {
        Some(WellLora::birth_with_scope(
            &mut tape,
            &body_cfg,
            cfg.lora_r,
            lora_alpha,
            cfg.lora_scope,
            seed_u.wrapping_mul(7919).wrapping_add(1),
        )?)
    } else {
        None
    };

    let lora_names: Vec<String> = if lora_active {
        lora::names_for_scope(body_cfg.layers, cfg.lora_scope)
    } else {
        Vec::new()
    };
    let head_named = hp.as_ref().map_or_else(Vec::new, HeadTensors::named_tensors);
    let head_names: Vec<&'static str> = head_named.iter().map(|(n, _)| *n).collect();
    let head_t_vec: Vec<Tensor> = head_named.into_iter().map(|(_, t)| t).collect();
    let lora_t_vec: Vec<Tensor> = match &lr_bank {
        Some(lb) => lora_names.iter().map(|n| lb.params[n].clone()).collect(),
        None => Vec::new(),
    };
    let head_shapes: Vec<Vec<usize>> = head_t_vec.iter().map(|t| t.shape.clone()).collect();
    let lora_shapes: Vec<Vec<usize>> = lora_t_vec.iter().map(|t| t.shape.clone()).collect();
    let n_head_params: usize = head_shapes.iter().map(|s| s.iter().product::<usize>()).sum();
    let n_lora_params: usize = lora_shapes.iter().map(|s| s.iter().product::<usize>()).sum();
    let mode_label = if is_lm {
        "choice-lm-letter"
    } else if !cfg.single_pass {
        if cfg.joint_options { "joint-multipass" } else { "isolated" }
    } else if eff_qk_dim > 0 {
        "single-pass-bilinear"
    } else {
        "single-pass-span"
    };
    log(&format!(
        "choice born (h={h} hid={} qk_dim={eff_qk_dim} mode={mode_label} head_params={n_head_params}) · lora_choice={} (scope={} {} tensors, {n_lora_params} params) in {:.1} s",
        if is_lm { 0 } else { cfg.hidden_mlp },
        if lora_active { "on" } else { "off" },
        cfg.lora_scope.as_str(),
        lora_t_vec.len(),
        t0.elapsed().as_secs_f64()
    ));

    let longest = if uses_span_rows {
        train_rows
            .iter()
            .chain(val_rows.iter())
            .chain(val_cal_rows.into_iter().flatten())
            .filter_map(|r| r.span.as_ref().map(|s| s.ids.len()))
            .max()
            .unwrap_or(1)
            .max(cap)
            .max(1)
    } else {
        train_rows
            .iter()
            .chain(val_rows.iter())
            .chain(val_cal_rows.into_iter().flatten())
            .flat_map(|r| r.option_ids.iter().map(Vec::len))
            .max()
            .unwrap_or(1)
            .max(1)
    };
    let tables = Tables::new(longest, body_cfg.head_dim, body_cfg.theta, RopeDtype::F32);
    let ckpt_cfg = Ckpt::long_rows(cfg.ckpt_t);
    let held_ckpt = Ckpt::ALL;

    // Persistent gradient accumulators (head on host; LoRA on device to avoid per-option readback).
    let mut head_acc: Vec<Vec<f64>> = head_shapes.iter().map(|s| vec![0.0; s.iter().product()]).collect();
    let mut lora_acc_dev: Vec<Tensor> = Vec::with_capacity(lora_shapes.len());
    for (i, s) in lora_shapes.iter().enumerate() {
        let a = tape.dev.alloc(&format!("choice.lora_acc.{i}"), s, DType::F32, Life::Persistent)?;
        tape.dev.upload_f32(&a, &vec![0.0f32; s.iter().product()])?;
        lora_acc_dev.push(a);
    }

    let head_refs: Vec<&Tensor> = head_t_vec.iter().collect();
    let lora_refs: Vec<&Tensor> = lora_t_vec.iter().collect();
    let mut head_w = read_weights_f32(&tape, &head_refs)?;
    let mut lora_w = read_weights_f32(&tape, &lora_refs)?;
    let mut opt_head = AdamW::with_weight_decay(&head_shapes.iter().map(|s| s.iter().product()).collect::<Vec<_>>(), cfg.wd);
    let mut opt_lora = AdamW::with_weight_decay(&lora_shapes.iter().map(|s| s.iter().product()).collect::<Vec<_>>(), cfg.wd);
    let mut train_log_tau_w: Vec<f32> = vec![0.0f32];
    let mut tau_acc = 0.0f64;
    let mut opt_tau = AdamW::with_weight_decay(&[1], 0.0);

    let steps_per_epoch = train_rows.len().div_ceil(cfg.accumulate);
    let total_steps = (steps_per_epoch * cfg.epochs).max(1);

    // Step-0 `log_tau` calibration init for `--head-mode lm` + Step-0 baseline validation.
    let mut best_score = f64::NEG_INFINITY;
    let mut best_epoch = 0usize;
    let mut best_row = 0usize;
    let mut best_head_w = head_w.clone();
    let mut best_lora_w = lora_w.clone();
    let mut best_log_tau = 0.0f64;
    let mut init_log_tau_used: Option<f64> = None;
    let mut precomputed_val_raw: Option<Vec<Vec<f64>>> = None;

    if is_lm {
        let init_lt = if let Some(explicit_lt) = cfg.init_log_tau {
            let clamped = explicit_lt.clamp(ChoiceLmHead::LOG_TAU_MIN, ChoiceLmHead::LOG_TAU_MAX);
            log(&format!(
                "choice init cal (explicit): log_tau={clamped:.4} (tau={:.4})",
                clamped.exp()
            ));
            clamped
        } else if let Some(cal_rows) = val_cal_rows.filter(|r| !r.is_empty()) {
            let (pre_m, raw_cal) = eval_split(
                &mut tape,
                &body,
                lr_bank.as_ref(),
                &tables,
                hp.as_ref(),
                e_letters.as_ref(),
                cal_rows,
                cfg.single_pass,
                0.0,
                cfg.w_brier,
            )?;
            let cal_lt = calibrate_log_tau(cal_rows, &raw_cal, cfg.w_brier)
                .clamp(ChoiceLmHead::LOG_TAU_MIN, ChoiceLmHead::LOG_TAU_MAX);
            let post_m = score_raw_logits(cal_rows, &raw_cal, cal_lt, cfg.w_brier);
            log(&format!(
                "choice init cal ({} val_cal rows): log_tau={cal_lt:.4} (tau={:.4}) brier_mc {:.4} -> {:.4} decision_score_mc {:.2} -> {:.2}",
                cal_rows.len(),
                post_m.tau,
                pre_m.brier_mc,
                post_m.brier_mc,
                pre_m.decision_score_mc,
                post_m.decision_score_mc
            ));
            cal_lt
        } else if !val_rows.is_empty() {
            let (pre_m, raw_val) = eval_split(
                &mut tape,
                &body,
                lr_bank.as_ref(),
                &tables,
                hp.as_ref(),
                e_letters.as_ref(),
                val_rows,
                cfg.single_pass,
                0.0,
                cfg.w_brier,
            )?;
            let cal_lt = calibrate_log_tau(val_rows, &raw_val, cfg.w_brier)
                .clamp(ChoiceLmHead::LOG_TAU_MIN, ChoiceLmHead::LOG_TAU_MAX);
            let post_m = score_raw_logits(val_rows, &raw_val, cal_lt, cfg.w_brier);
            log(&format!(
                "choice init cal ({} val rows): log_tau={cal_lt:.4} (tau={:.4}) brier_mc {:.4} -> {:.4} decision_score_mc {:.2} -> {:.2}",
                val_rows.len(),
                post_m.tau,
                pre_m.brier_mc,
                post_m.brier_mc,
                pre_m.decision_score_mc,
                post_m.decision_score_mc
            ));
            precomputed_val_raw = Some(raw_val);
            cal_lt
        } else {
            0.0
        };
        train_log_tau_w[0] = init_lt as f32;
        best_log_tau = init_lt;
        init_log_tau_used = Some(init_lt);
    }

    let step0_lt = if is_lm { best_log_tau } else { 0.0 };
    let mut best_val = if !val_rows.is_empty() {
        let m = if let Some(raw_val) = precomputed_val_raw.take() {
            score_raw_logits(val_rows, &raw_val, step0_lt, cfg.w_brier)
        } else {
            let (m, _) = eval_split(
                &mut tape,
                &body,
                lr_bank.as_ref(),
                &tables,
                hp.as_ref(),
                e_letters.as_ref(),
                val_rows,
                cfg.single_pass,
                step0_lt,
                cfg.w_brier,
            )?;
            m
        };
        log(&format!(
            "choice epoch 0 (init) val_acc {:.3} val_pair_acc {} val_brier_mc {:.4} val_decision_score_mc {:.2} tau {:.4}",
            m.acc,
            m.pair_acc.map_or_else(|| "n/a".into(), |v| format!("{v:.3}")),
            m.brier_mc,
            m.decision_score_mc,
            m.tau
        ));
        best_score = match cfg.pick {
            ChoicePick::DecisionScore => m.decision_score_mc,
            ChoicePick::Acc => m.acc,
            ChoicePick::Last => f64::NEG_INFINITY,
        };
        m
    } else {
        ChoiceEvalMetrics { tau: step0_lt.exp(), ..ChoiceEvalMetrics::default() }
    };

    let build_sit_out = |best_head_w: &[Vec<f32>],
                         best_lora_w: &[Vec<f32>],
                         log_tau: f64,
                         best_epoch: usize,
                         best_row: usize,
                         steps_done: usize,
                         nonfinite_skips: usize,
                         best_val: &ChoiceEvalMetrics,
                         val_cal_pre: Option<&ChoiceEvalMetrics>,
                         val_cal_post: Option<&ChoiceEvalMetrics>,
                         epochs_log: &[serde_json::Value],
                         mid_evals_log: &[serde_json::Value]|
     -> ChoiceSitOut {
        let log_tau_f32 = log_tau as f32;
        let b_max = best_lora_w
            .iter()
            .zip(&lora_names)
            .filter(|(_, n)| n.ends_with("_B"))
            .flat_map(|(w, _)| w.iter())
            .fold(0.0f32, |m, &v| m.max(v.abs()));

        let mut entries: Vec<(String, Vec<usize>, Vec<f32>)> =
            Vec::with_capacity(head_names.len() + 6 + best_lora_w.len());
        if is_lm {
            entries.push(("choice_lm.log_tau".into(), vec![1], vec![log_tau_f32]));
            entries.push(("choice_lm_on".into(), vec![1], vec![1.0f32]));
        } else {
            for ((name, shape), w) in head_names.iter().zip(&head_shapes).zip(best_head_w) {
                entries.push(((*name).to_string(), shape.clone(), w.clone()));
            }
            entries.push(("choice_v2.log_tau".into(), vec![1], vec![log_tau_f32]));
            entries.push(("choice_v2_on".into(), vec![1], vec![1.0f32]));
            entries.push((
                "choice_v2_joint_on".into(),
                vec![1],
                vec![if cfg.joint_options { 1.0f32 } else { 0.0f32 }],
            ));
            entries.push((
                "choice_v2_span_on".into(),
                vec![1],
                vec![if cfg.single_pass { 1.0f32 } else { 0.0f32 }],
            ));
        }
        if lora_active {
            for ((n, shape), w) in lora_names.iter().zip(&lora_shapes).zip(best_lora_w) {
                entries.push((format!("lora_choice.{n}"), shape.clone(), w.clone()));
            }
            entries.push(("lora_choice_alpha".into(), vec![1], vec![lora_alpha as f32]));
            entries.push(("lora_choice_on".into(), vec![1], vec![1.0f32]));
        } else {
            // Explicit off flag so merging a `--no-lora` / `--epochs 0` checkpoint disables prior `lora_choice`.
            entries.push(("lora_choice_on".into(), vec![1], vec![0.0f32]));
        }

        let wall_s = t0.elapsed().as_secs_f64();
        let mut sheet = json!({
            "schema": "nano.choice_v2.rust-body-sit.v1",
            "head_mode": cfg.head_mode.as_str(),
            "hidden_size": h,
            "hidden_mlp": if is_lm { 0 } else { cfg.hidden_mlp },
            "qk_dim": eff_qk_dim,
            "bilinear": eff_qk_dim > 0,
            "joint_options": cfg.joint_options,
            "single_pass": uses_span_rows,
            "train_lora": lora_active,
            "lora_r": cfg.lora_r,
            "lora_scope": cfg.lora_scope.as_str(),
            "lora_alpha": lora_alpha,
            "lora_b_abs_max": b_max,
            "epochs": cfg.epochs,
            "best_epoch": best_epoch,
            "best_row": best_row,
            "pick": format!("{:?}", cfg.pick),
            "lr_head": cfg.lr_head,
            "lr_lora": cfg.lr_lora,
            "wd": cfg.wd,
            "w_brier": cfg.w_brier,
            "warmup_steps": cfg.warmup_steps,
            "max_grad_norm": cfg.max_grad_norm,
            "accumulate": cfg.accumulate,
            "max_seq": cfg.max_seq,
            "seed": cfg.seed,
            "init_log_tau": init_log_tau_used,
            "eval_every": cfg.eval_every,
            "train_rows": train_rows.len(),
            "val_rows": val_rows.len(),
            "val_cal_rows": val_cal_rows.map_or(0, |r| r.len()),
            "steps": steps_done,
            "nonfinite_skips": nonfinite_skips,
            "log_tau": log_tau,
            "tau": best_val.tau,
            "val_metrics": best_val,
            "val_cal_pre": val_cal_pre,
            "val_cal_post": val_cal_post,
            "per_epoch": epochs_log,
            "mid_evals": mid_evals_log,
            "wall_s": wall_s,
        });
        if let Some(obj) = sheet.as_object_mut() {
            obj.insert("pair_batch".into(), json!(cfg.pair_batch));
        }

        ChoiceSitOut {
            entries,
            sheet,
            val_metrics: best_val.clone(),
            val_cal_pre: val_cal_pre.cloned(),
            val_cal_post: val_cal_post.cloned(),
            log_tau: log_tau_f32,
        }
    };

    let persist_best_ckpt = |sat: &ChoiceSitOut, tag: &str, log: &mut dyn FnMut(&str)| -> Result<bool> {
        let mut wrote = false;
        if let Some(ref out_p) = cfg.ckpt_out {
            save_choice_sat_atomic(out_p, sat)?;
            wrote = true;
            log(&format!("  choice {tag}: saved best checkpoint to {}", out_p.display()));
        }
        if let (Some(ref base_m), Some(ref out_m)) = (&cfg.ckpt_merge_into, &cfg.ckpt_merged_out) {
            let n = merge_choice_v2_into_model_safetensors(base_m, sat, out_m)?;
            wrote = true;
            log(&format!("  choice {tag}: merged {n} tensors into {}", out_m.display()));
        }
        Ok(wrote)
    };

    let mut epochs_log = Vec::new();
    let mut mid_evals_log = Vec::new();
    let mut steps_done = 0usize;
    let mut nonfinite_skips = 0usize;
    let mut rows_done = 0usize;
    let t_sit = std::time::Instant::now();

    for ep in 1..=cfg.epochs {
        let order = choice_epoch_order(train_rows, cfg.seed, ep as u64, cfg.accumulate, cfg.pair_batch);
        let mut pending = 0usize;
        let mut rows_since_eval = 0usize;
        let mut ep_loss_sum = 0.0f64;

        for (step_idx, &ri) in order.iter().enumerate() {
            let row = &train_rows[ri];
            if is_lm {
                // Single-pass tied-lm_head letter-logit step with per-epoch option permutation A..Z.
                let sp_orig = row.span.as_ref().expect("validated above");
                let (shuf_opts, shuf_gold) =
                    permute_choice_options(&sp_orig.raw_options, row.gold_idx, cfg.seed, ep, ri);
                let shuf_built = build_lm_choice_prompt(
                    bundle,
                    &sp_orig.raw_state,
                    &sp_orig.raw_ask,
                    &shuf_opts,
                    cap,
                )?;
                let (use_ids, use_gold): (&[u32], usize) =
                    if !shuf_built.ids.is_empty() && shuf_built.ids.len() <= cap {
                        (&shuf_built.ids, shuf_gold)
                    } else {
                        (&sp_orig.ids, row.gold_idx)
                    };
                let k = sp_orig.raw_options.len();
                let step_ckpt = if lr_bank.is_some() { ckpt_cfg } else { held_ckpt };
                let seq = body.encode_ckpt(&mut tape, use_ids, &tables, "lm", lr_bank.as_ref(), step_ckpt)?;
                let el = e_letters.as_ref().expect("lm mode");
                let z_raw = choice_lm_raw_logits_tape(&mut tape, el, &seq, k)?;
                let clamped_lt = (train_log_tau_w[0] as f64)
                    .clamp(ChoiceLmHead::LOG_TAU_MIN, ChoiceLmHead::LOG_TAU_MAX);
                let inv_tau = (-clamped_lt).exp();
                let inv_tau_leaf = tape.leaf("choice_lm.inv_tau", &[1], DType::F32, &[inv_tau], Life::Step, true)?;
                let z_scaled = choice_lm_scale_logits_tape(&mut tape, &z_raw, &inv_tau_leaf)?;
                let loss_t = choice_v2_loss_tape(&mut tape, &z_scaled, use_gold, cfg.w_brier)?;
                let loss_val = tape.read(&loss_t)?[0];
                ep_loss_sum += loss_val;
                tape.backward(&loss_t, None)?;

                if let Some(g_it) = tape.grad(&inv_tau_leaf) {
                    let g_val = tape.read(&g_it)?[0];
                    // Exact chain rule: d(exp(-log_tau)) / d(log_tau) = -exp(-log_tau) = -inv_tau
                    tau_acc += g_val * (-inv_tau);
                }
                if lr_bank.is_some() {
                    for (j, lt) in lora_t_vec.iter().enumerate() {
                        if let Some(g) = tape.grad(lt) {
                            tape.dev.backward(
                                &Op::Add,
                                &[&lora_acc_dev[j], &g],
                                &g,
                                &[Some(&lora_acc_dev[j]), None],
                            )?;
                        }
                    }
                }
                tape.end_step()?;
                if let Some(vk) = as_vk(&mut tape.dev) {
                    vk.settle()?;
                }
            } else if cfg.single_pass {
                // Single-pass span-pointer step: ONE forward + ONE backward per question, with
                // deterministic per-(seed, epoch, row_idx) option-order permutation for invariance.
                let hp_ref = hp.as_ref().expect("span mode");
                let sp_orig = row.span.as_ref().expect("validated above");
                let (shuf_opts, shuf_gold) =
                    permute_choice_options(&sp_orig.raw_options, row.gold_idx, cfg.seed, ep, ri);
                let shuf_built = build_span_choice_prompt(
                    bundle,
                    &sp_orig.raw_state,
                    &sp_orig.raw_ask,
                    &shuf_opts,
                    cap,
                )?;
                let (use_ids, use_opt_pos, use_dec_pos, use_gold): (&[u32], &[usize], usize, usize) =
                    if shuf_built.ids.len() >= 2 && shuf_built.ids.len() <= cap {
                        (
                            &shuf_built.ids,
                            &shuf_built.opt_positions,
                            shuf_built.dec_pos,
                            shuf_gold,
                        )
                    } else {
                        (
                            &sp_orig.ids,
                            &sp_orig.opt_positions,
                            sp_orig.dec_pos,
                            row.gold_idx,
                        )
                    };
                let step_ckpt = if lr_bank.is_some() { ckpt_cfg } else { held_ckpt };
                let seq = body.encode_ckpt(&mut tape, use_ids, &tables, "sp", lr_bank.as_ref(), step_ckpt)?;
                let z = choice_v2_span_raw_logits_tape(&mut tape, hp_ref, &seq, use_opt_pos, use_dec_pos)?;
                let loss_t = choice_v2_loss_tape(&mut tape, &z, use_gold, cfg.w_brier)?;
                let loss_val = tape.read(&loss_t)?[0];
                ep_loss_sum += loss_val;
                tape.backward(&loss_t, None)?;

                for (j, ht) in head_t_vec.iter().enumerate() {
                    if let Some(g) = tape.grad(ht) {
                        let gv = tape.read(&g)?;
                        for (dst, &v) in head_acc[j].iter_mut().zip(&gv) {
                            *dst += v;
                        }
                    }
                }
                if lr_bank.is_some() {
                    for (j, lt) in lora_t_vec.iter().enumerate() {
                        if let Some(g) = tape.grad(lt) {
                            tape.dev.backward(
                                &Op::Add,
                                &[&lora_acc_dev[j], &g],
                                &g,
                                &[Some(&lora_acc_dev[j]), None],
                            )?;
                        }
                    }
                }
                tape.end_step()?;
                if let Some(vk) = as_vk(&mut tape.dev) {
                    vk.settle()?;
                }
            } else {
                let hp_ref = hp.as_ref().expect("multi-pass mode");
                let k = row.option_ids.len();

                // Phase A: forward each option through frozen body (+ current lora_choice) to get last-token h_k.
                let mut h_rows = Vec::with_capacity(k * h);
                for opt_ids in &row.option_ids {
                    let seq = body.encode_ckpt(&mut tape, opt_ids, &tables, "ca", lr_bank.as_ref(), held_ckpt)?;
                    let p = pool(&mut tape, &seq, Pool::Last)?;
                    let vals = tape.read(&p)?;
                    h_rows.extend_from_slice(&vals);
                    tape.end_step()?;
                    if let Some(vk) = as_vk(&mut tape.dev) {
                        vk.settle()?;
                    }
                }

                // Phase B: choice_v2 set-centered forward + backward -> head grads + exact dL/dH [K, h].
                let h_leaf = tape.leaf("choice.H", &[k, h], DType::F32, &h_rows, Life::Step, true)?;
                let z = choice_v2_raw_logits_tape(&mut tape, hp_ref, &h_leaf)?;
                let loss_t = choice_v2_loss_tape(&mut tape, &z, row.gold_idx, cfg.w_brier)?;
                let loss_val = tape.read(&loss_t)?[0];
                ep_loss_sum += loss_val;
                tape.backward(&loss_t, None)?;

                let g_h_all = tape
                    .grad(&h_leaf)
                    .map(|g| tape.read(&g))
                    .transpose()?
                    .unwrap_or_else(|| vec![0.0; k * h]);
                for (j, ht) in head_t_vec.iter().enumerate() {
                    if let Some(g) = tape.grad(ht) {
                        let gv = tape.read(&g)?;
                        for (dst, &v) in head_acc[j].iter_mut().zip(&gv) {
                            *dst += v;
                        }
                    }
                }
                tape.end_step()?;
                if let Some(vk) = as_vk(&mut tape.dev) {
                    vk.settle()?;
                }

                // Phase C: exact per-option backward into lora_choice using chain-rule gout = dL/dh_k.
                if let Some(ref lb) = lr_bank {
                    for (oi, opt_ids) in row.option_ids.iter().enumerate() {
                        let gh_slice = &g_h_all[oi * h..(oi + 1) * h];
                        if gh_slice.iter().all(|&v| v == 0.0) {
                            continue;
                        }
                        let seq = body.encode_ckpt(&mut tape, opt_ids, &tables, "cc", Some(lb), ckpt_cfg)?;
                        let p = pool(&mut tape, &seq, Pool::Last)?;
                        tape.backward(&p, Some(gh_slice))?;
                        for (j, lt) in lora_t_vec.iter().enumerate() {
                            if let Some(g) = tape.grad(lt) {
                                tape.dev.backward(&Op::Add, &[&lora_acc_dev[j], &g], &g, &[Some(&lora_acc_dev[j]), None])?;
                            }
                        }
                        tape.end_step()?;
                        if let Some(vk) = as_vk(&mut tape.dev) {
                            vk.settle()?;
                        }
                    }
                }
            }

            pending += 1;
            rows_done += 1;
            rows_since_eval += 1;
            if pending == cfg.accumulate || step_idx + 1 == order.len() {
                let inv_acc = 1.0 / (pending as f64);
                let mut h_grads: Vec<Vec<f32>> = Vec::with_capacity(head_acc.len());
                let mut l_grads: Vec<Vec<f32>> = Vec::with_capacity(lora_acc_dev.len());
                let mut sq_norm = 0.0f64;
                let mut all_finite = true;

                let mut tau_grad = [0.0f32];
                if is_lm {
                    let scaled = tau_acc * inv_acc;
                    tau_acc = 0.0;
                    if !scaled.is_finite() {
                        all_finite = false;
                    } else {
                        sq_norm += scaled * scaled;
                    }
                    tau_grad[0] = scaled as f32;
                }

                for acc in &mut head_acc {
                    let mut g = Vec::with_capacity(acc.len());
                    for v in acc.iter_mut() {
                        let scaled = *v * inv_acc;
                        *v = 0.0;
                        if !scaled.is_finite() {
                            all_finite = false;
                        } else {
                            sq_norm += scaled * scaled;
                        }
                        g.push(scaled as f32);
                    }
                    h_grads.push(g);
                }
                for a_dev in &lora_acc_dev {
                    let raw = tape.read(a_dev)?;
                    tape.dev.upload_f32(a_dev, &vec![0.0f32; raw.len()])?;
                    let mut g = Vec::with_capacity(raw.len());
                    for v in raw {
                        let scaled = v * inv_acc;
                        if !scaled.is_finite() {
                            all_finite = false;
                        } else {
                            sq_norm += scaled * scaled;
                        }
                        g.push(scaled as f32);
                    }
                    l_grads.push(g);
                }

                if all_finite && sq_norm.is_finite() {
                    let gnorm = sq_norm.sqrt();
                    if gnorm > cfg.max_grad_norm {
                        let clip = (cfg.max_grad_norm / gnorm) as f32;
                        if is_lm {
                            tau_grad[0] *= clip;
                        }
                        for g in &mut h_grads {
                            for v in g.iter_mut() {
                                *v *= clip;
                            }
                        }
                        for g in &mut l_grads {
                            for v in g.iter_mut() {
                                *v *= clip;
                            }
                        }
                    }
                    steps_done += 1;
                    let lr_scale = cosine_warmup_scale(steps_done, cfg.warmup_steps, total_steps);
                    if is_lm {
                        let mut ws: Vec<&mut [f32]> = vec![train_log_tau_w.as_mut_slice()];
                        let gs: Vec<&[f32]> = vec![tau_grad.as_slice()];
                        opt_tau.step(&mut ws, &gs, cfg.lr_head * lr_scale);
                        train_log_tau_w[0] = (train_log_tau_w[0] as f64)
                            .clamp(ChoiceLmHead::LOG_TAU_MIN, ChoiceLmHead::LOG_TAU_MAX)
                            as f32;
                    } else if !h_grads.is_empty() {
                        let mut ws: Vec<&mut [f32]> = head_w.iter_mut().map(|v| v.as_mut_slice()).collect();
                        let gs: Vec<&[f32]> = h_grads.iter().map(|v| v.as_slice()).collect();
                        opt_head.step(&mut ws, &gs, cfg.lr_head * lr_scale);
                        upload_weights_f32(&mut tape, &head_refs, &head_w)?;
                    }
                    if !l_grads.is_empty() {
                        let mut ws: Vec<&mut [f32]> = lora_w.iter_mut().map(|v| v.as_mut_slice()).collect();
                        let gs: Vec<&[f32]> = l_grads.iter().map(|v| v.as_slice()).collect();
                        opt_lora.step(&mut ws, &gs, cfg.lr_lora * lr_scale);
                        upload_weights_f32(&mut tape, &lora_refs, &lora_w)?;
                    }
                } else {
                    nonfinite_skips += 1;
                }
                pending = 0;

                if cfg.eval_every > 0
                    && !val_rows.is_empty()
                    && rows_since_eval >= cfg.eval_every
                    && step_idx + 1 < order.len()
                {
                    rows_since_eval = 0;
                    let eval_lt = if is_lm { train_log_tau_w[0] as f64 } else { 0.0 };
                    let (m, _) = eval_split(
                        &mut tape,
                        &body,
                        lr_bank.as_ref(),
                        &tables,
                        hp.as_ref(),
                        e_letters.as_ref(),
                        val_rows,
                        cfg.single_pass,
                        eval_lt,
                        cfg.w_brier,
                    )?;
                    log(&format!(
                        "choice ep {ep}/{} mid row {rows_done} val_acc {:.3} val_pair_acc {} val_brier_mc {:.4} val_decision_score_mc {:.2} steps {steps_done} ({:.1} s)",
                        cfg.epochs,
                        m.acc,
                        m.pair_acc.map_or_else(|| "n/a".into(), |v| format!("{v:.3}")),
                        m.brier_mc,
                        m.decision_score_mc,
                        t0.elapsed().as_secs_f64()
                    ));
                    let metric = match cfg.pick {
                        ChoicePick::DecisionScore => m.decision_score_mc,
                        ChoicePick::Acc => m.acc,
                        ChoicePick::Last => steps_done as f64,
                    };
                    let improved = cfg.pick == ChoicePick::Last || (metric.is_finite() && metric > best_score);
                    let mut saved = false;
                    if improved {
                        best_score = metric;
                        best_epoch = ep;
                        best_row = rows_done;
                        best_head_w = head_w.clone();
                        best_lora_w = lora_w.clone();
                        best_log_tau = eval_lt;
                        best_val = m.clone();
                    }
                    mid_evals_log.push(json!({
                        "epoch": ep,
                        "row": rows_done,
                        "epoch_row": step_idx + 1,
                        "steps": steps_done,
                        "val_acc": m.acc,
                        "val_pair_acc": m.pair_acc,
                        "val_brier_mc": m.brier_mc,
                        "val_decision_score_mc": m.decision_score_mc,
                        "val_nll": m.nll,
                        "log_tau": eval_lt,
                        "improved": improved,
                    }));
                    if improved && (cfg.ckpt_out.is_some() || cfg.ckpt_merged_out.is_some()) {
                        let snap = build_sit_out(
                            &best_head_w,
                            &best_lora_w,
                            best_log_tau,
                            best_epoch,
                            best_row,
                            steps_done,
                            nonfinite_skips,
                            &best_val,
                            None,
                            None,
                            &epochs_log,
                            &mid_evals_log,
                        );
                        saved = persist_best_ckpt(&snap, &format!("ep {ep} mid row {rows_done}"), log)?;
                    }
                    if let Some(last) = mid_evals_log.last_mut().and_then(|v| v.as_object_mut()) {
                        last.insert("saved".into(), json!(saved));
                    }
                }
            }

            if cfg.progress_every > 0 && (step_idx + 1) % cfg.progress_every == 0 {
                let el = t_sit.elapsed().as_secs_f64();
                let ms_row = el * 1e3 / (rows_done.max(1) as f64);
                log(&format!(
                    "  choice ep {ep}/{} row {}/{} steps {steps_done} · {ms_row:.1} ms/row · {:.1} s",
                    cfg.epochs,
                    step_idx + 1,
                    order.len(),
                    t0.elapsed().as_secs_f64()
                ));
            }
        }

        let train_loss = ep_loss_sum / (train_rows.len().max(1) as f64);
        let eval_lt = if is_lm { train_log_tau_w[0] as f64 } else { 0.0 };
        let val_m = if !val_rows.is_empty() {
            let (m, _) = eval_split(
                &mut tape,
                &body,
                lr_bank.as_ref(),
                &tables,
                hp.as_ref(),
                e_letters.as_ref(),
                val_rows,
                cfg.single_pass,
                eval_lt,
                cfg.w_brier,
            )?;
            let metric = match cfg.pick {
                ChoicePick::DecisionScore => m.decision_score_mc,
                ChoicePick::Acc => m.acc,
                ChoicePick::Last => steps_done as f64,
            };
            let improved = cfg.pick == ChoicePick::Last || (metric.is_finite() && metric > best_score);
            if improved {
                best_score = metric;
                best_epoch = ep;
                best_row = rows_done;
                best_head_w = head_w.clone();
                best_lora_w = lora_w.clone();
                best_log_tau = eval_lt;
                best_val = m.clone();
                if cfg.eval_every > 0 && (cfg.ckpt_out.is_some() || cfg.ckpt_merged_out.is_some()) {
                    let snap = build_sit_out(
                        &best_head_w,
                        &best_lora_w,
                        best_log_tau,
                        best_epoch,
                        best_row,
                        steps_done,
                        nonfinite_skips,
                        &best_val,
                        None,
                        None,
                        &epochs_log,
                        &mid_evals_log,
                    );
                    persist_best_ckpt(&snap, &format!("ep {ep}"), log)?;
                }
            }
            m
        } else {
            best_epoch = ep;
            best_row = rows_done;
            best_head_w = head_w.clone();
            best_lora_w = lora_w.clone();
            best_log_tau = eval_lt;
            ChoiceEvalMetrics { tau: eval_lt.exp(), ..ChoiceEvalMetrics::default() }
        };

        log(&format!(
            "choice epoch {ep}/{} train_loss {train_loss:.4} val_acc {:.3} val_pair_acc {} val_brier_mc {:.4} val_decision_score_mc {:.2} steps {steps_done} ({:.1} s)",
            cfg.epochs,
            val_m.acc,
            val_m.pair_acc.map_or_else(|| "n/a".into(), |v| format!("{v:.3}")),
            val_m.brier_mc,
            val_m.decision_score_mc,
            t0.elapsed().as_secs_f64()
        ));
        epochs_log.push(json!({
            "epoch": ep,
            "train_loss": train_loss,
            "val_acc": val_m.acc,
            "val_pair_acc": val_m.pair_acc,
            "val_brier_mc": val_m.brier_mc,
            "val_decision_score_mc": val_m.decision_score_mc,
            "val_nll": val_m.nll,
            "steps": steps_done,
        }));
    }

    // Restore best checkpoint weights onto device.
    if !head_refs.is_empty() {
        upload_weights_f32(&mut tape, &head_refs, &best_head_w)?;
    }
    if !lora_refs.is_empty() {
        upload_weights_f32(&mut tape, &lora_refs, &best_lora_w)?;
    }

    // Optional post-sit validation temperature calibration on `val_cal_rows`.
    let mut log_tau = if is_lm { best_log_tau } else { 0.0f64 };
    let mut val_cal_pre = None;
    let mut val_cal_post = None;
    if let Some(cal_rows) = val_cal_rows.filter(|r| !r.is_empty()) {
        let (pre_m, raw_cal) = eval_split(
            &mut tape,
            &body,
            lr_bank.as_ref(),
            &tables,
            hp.as_ref(),
            e_letters.as_ref(),
            cal_rows,
            cfg.single_pass,
            log_tau,
            cfg.w_brier,
        )?;
        log_tau = calibrate_log_tau(cal_rows, &raw_cal, cfg.w_brier);
        let post_m = score_raw_logits(cal_rows, &raw_cal, log_tau, cfg.w_brier);
        log(&format!(
            "choice cal ({} rows): log_tau={log_tau:.4} (tau={:.4}) brier_mc {:.4} -> {:.4} decision_score_mc {:.2} -> {:.2}",
            cal_rows.len(),
            post_m.tau,
            pre_m.brier_mc,
            post_m.brier_mc,
            pre_m.decision_score_mc,
            post_m.decision_score_mc
        ));
        val_cal_pre = Some(pre_m);
        val_cal_post = Some(post_m);
        // Re-evaluate `val_rows` at calibrated `log_tau` so final metrics match served seat temperature.
        if !val_rows.is_empty() {
            let (cal_val, _) = eval_split(
                &mut tape,
                &body,
                lr_bank.as_ref(),
                &tables,
                hp.as_ref(),
                e_letters.as_ref(),
                val_rows,
                cfg.single_pass,
                log_tau,
                cfg.w_brier,
            )?;
            best_val = cal_val;
        }
    }

    Ok(build_sit_out(
        &best_head_w,
        &best_lora_w,
        log_tau,
        best_epoch,
        best_row,
        steps_done,
        nonfinite_skips,
        &best_val,
        val_cal_pre.as_ref(),
        val_cal_post.as_ref(),
        &epochs_log,
        &mid_evals_log,
    ))
}

#[allow(clippy::too_many_arguments)]
fn eval_split_gemma4<D: Device + 'static>(
    tape: &mut Tape<D>,
    body: &crate::nano::gemma4::Gemma4Body,
    archive: &crate::nano::infer::bundle::MmapArchive,
    lora_opt: Option<&crate::nano::gemma4::Gemma4Lora>,
    e_letters: &Tensor,
    rows: &[EncodedChoiceRow],
    log_tau: f64,
    w_brier: f64,
    ckpt_t: usize,
) -> Result<(ChoiceEvalMetrics, Vec<Vec<f64>>)> {
    let mut all_raw: Vec<Vec<f64>> = Vec::with_capacity(rows.len());
    for row in rows {
        let sp = row
            .span
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("eval_split_gemma4: row {} missing lm encoding", row.id))?;
        let h_last = body.encode_last_for_choice_with_ckpt(tape, archive, &sp.ids, lora_opt, ckpt_t)?;
        let z = body.choice_lm_raw_logits(tape, e_letters, &h_last, sp.raw_options.len())?;
        let raw = tape.read(&z)?;
        tape.end_step()?;
        if let Some(vk) = as_vk(&mut tape.dev) {
            vk.settle()?;
        }
        all_raw.push(raw);
    }
    let metrics = score_raw_logits(rows, &all_raw, log_tau, w_brier);
    Ok((metrics, all_raw))
}

/// Gemma-4-E2B `T = 1` KV-shared `choice_lm` sit + Step-0 `log_tau` cal + `--eval-every` atomic
/// checkpoints + post-hoc `val_cal` calibration, returning a standard `ChoiceSitOut`.
fn sit_choice_gemma4<D: Device + 'static>(
    dev: D,
    bundle: &NanoBundle,
    train_rows: &[EncodedChoiceRow],
    val_rows: &[EncodedChoiceRow],
    val_cal_rows: Option<&[EncodedChoiceRow]>,
    cfg: &ChoiceSitConfig,
    log: &mut dyn FnMut(&str),
) -> Result<ChoiceSitOut> {
    use crate::nano::gemma4::{gemma4_lora_names, Gemma4Body, Gemma4Lora};

    for (split_name, slice) in [
        ("train", train_rows),
        ("val", val_rows),
        ("val_cal", val_cal_rows.unwrap_or(&[])),
    ] {
        for r in slice {
            let Some(ref sp) = r.span else {
                bail!("sit_choice(gemma4): {split_name} row {} missing lm encoding", r.id);
            };
            if sp.raw_options.len() > ChoiceLmHead::MAX_OPTIONS {
                bail!("sit_choice(gemma4): {split_name} row {} exceeds 26 options", r.id);
            }
        }
    }

    let t0 = std::time::Instant::now();
    let mut tape = Tape::new(dev);
    if let Some(vk) = as_vk(&mut tape.dev) {
        vk.record = std::env::var("INCUBATOR_VK_RECORD").as_deref() != Ok("0");
    }
    let body = Gemma4Body::load_from_bundle(&mut tape, bundle)?;
    let h = body.cfg.hidden_size;
    let cap = cfg.max_seq.min(body.cfg.max_seq);

    let letter_rows = if bundle.model.contains("choice_lm.e_letters") {
        bundle.model.read_f32("choice_lm.e_letters", Some(&[26, h]))?.1
    } else {
        let letter_ids = ChoiceLmHead::resolve_letter_tok_ids(bundle)?;
        let (cols, v) = bundle
            .model
            .gather_rows_f32("model.language_model.embed_tokens.weight", &letter_ids)?;
        if cols != h {
            bail!("sit_choice(gemma4): embed_tokens hidden dim {cols} != {h}");
        }
        v
    };
    if letter_rows.iter().any(|v| !v.is_finite()) {
        bail!("sit_choice(gemma4): choice_lm.e_letters contains non-finite values");
    }
    let e_letters = tape.leaf_f32("choice_lm.e_letters", &[26, h], &letter_rows, Life::Persistent, false)?;

    let seed_u = cfg.seed.rem_euclid(1i64 << 62) as u64;
    let lora_active = cfg.train_lora && cfg.epochs > 0;
    let lora_alpha = (cfg.lora_r as f64) * 2.0;
    let lr_bank = if lora_active {
        Some(Gemma4Lora::birth(
            &mut tape,
            &body.cfg,
            cfg.lora_r,
            lora_alpha,
            cfg.lora_scope,
            seed_u.wrapping_mul(7919).wrapping_add(1),
        )?)
    } else {
        None
    };

    let lora_names: Vec<String> = if lora_active {
        gemma4_lora_names(&body.cfg, cfg.lora_scope)?
    } else {
        Vec::new()
    };
    let lora_t_vec: Vec<Tensor> = match &lr_bank {
        Some(lb) => lora_names.iter().map(|n| lb.params[n].clone()).collect(),
        None => Vec::new(),
    };
    let lora_shapes: Vec<Vec<usize>> = lora_t_vec.iter().map(|t| t.shape.clone()).collect();
    let n_lora_params: usize = lora_shapes.iter().map(|s| s.iter().product::<usize>()).sum();
    log(&format!(
        "gemma4 choice born (h={h} L={} kv_shared={} softcap={:?} ckpt_t={}) · lora_choice={} (scope={} {} tensors, {n_lora_params} params) in {:.1} s",
        body.cfg.num_hidden_layers,
        body.cfg.num_kv_shared_layers,
        body.cfg.final_logit_softcapping,
        cfg.ckpt_t,
        if lora_active { "on" } else { "off" },
        cfg.lora_scope.as_str(),
        lora_t_vec.len(),
        t0.elapsed().as_secs_f64()
    ));

    let mut lora_acc_dev: Vec<Tensor> = Vec::with_capacity(lora_shapes.len());
    for (i, s) in lora_shapes.iter().enumerate() {
        let a = tape.dev.alloc(&format!("g4.lora_acc.{i}"), s, DType::F32, Life::Persistent)?;
        tape.dev.upload_f32(&a, &vec![0.0f32; s.iter().product()])?;
        lora_acc_dev.push(a);
    }

    let lora_refs: Vec<&Tensor> = lora_t_vec.iter().collect();
    let mut lora_w = read_weights_f32(&tape, &lora_refs)?;
    let mut opt_lora = AdamW::with_weight_decay(
        &lora_shapes.iter().map(|s| s.iter().product()).collect::<Vec<_>>(),
        cfg.wd,
    );
    let mut train_log_tau_w: Vec<f32> = vec![0.0f32];
    let mut tau_acc = 0.0f64;
    let mut opt_tau = AdamW::with_weight_decay(&[1], 0.0);

    let steps_per_epoch = train_rows.len().div_ceil(cfg.accumulate);
    let total_steps = (steps_per_epoch * cfg.epochs).max(1);

    // Step-0 `log_tau` calibration init
    let mut best_score = f64::NEG_INFINITY;
    let mut best_epoch = 0usize;
    let mut best_row = 0usize;
    let mut best_lora_w = lora_w.clone();
    let mut precomputed_val_raw: Option<Vec<Vec<f64>>> = None;

    let init_lt = if let Some(explicit_lt) = cfg.init_log_tau {
        let clamped = explicit_lt.clamp(ChoiceLmHead::LOG_TAU_MIN, ChoiceLmHead::LOG_TAU_MAX);
        log(&format!(
            "choice init cal (explicit): log_tau={clamped:.4} (tau={:.4})",
            clamped.exp()
        ));
        clamped
    } else if let Some(cal_rows) = val_cal_rows.filter(|r| !r.is_empty()) {
        let (pre_m, raw_cal) = eval_split_gemma4(
            &mut tape,
            &body,
            &bundle.model,
            lr_bank.as_ref(),
            &e_letters,
            cal_rows,
            0.0,
            cfg.w_brier,
            cfg.ckpt_t,
        )?;
        let cal_lt = calibrate_log_tau(cal_rows, &raw_cal, cfg.w_brier)
            .clamp(ChoiceLmHead::LOG_TAU_MIN, ChoiceLmHead::LOG_TAU_MAX);
        let post_m = score_raw_logits(cal_rows, &raw_cal, cal_lt, cfg.w_brier);
        log(&format!(
            "choice init cal ({} val_cal rows): log_tau={cal_lt:.4} (tau={:.4}) brier_mc {:.4} -> {:.4} decision_score_mc {:.2} -> {:.2}",
            cal_rows.len(),
            post_m.tau,
            pre_m.brier_mc,
            post_m.brier_mc,
            pre_m.decision_score_mc,
            post_m.decision_score_mc
        ));
        cal_lt
    } else if !val_rows.is_empty() {
        let (pre_m, raw_val) = eval_split_gemma4(
            &mut tape,
            &body,
            &bundle.model,
            lr_bank.as_ref(),
            &e_letters,
            val_rows,
            0.0,
            cfg.w_brier,
            cfg.ckpt_t,
        )?;
        let cal_lt = calibrate_log_tau(val_rows, &raw_val, cfg.w_brier)
            .clamp(ChoiceLmHead::LOG_TAU_MIN, ChoiceLmHead::LOG_TAU_MAX);
        let post_m = score_raw_logits(val_rows, &raw_val, cal_lt, cfg.w_brier);
        log(&format!(
            "choice init cal ({} val rows): log_tau={cal_lt:.4} (tau={:.4}) brier_mc {:.4} -> {:.4} decision_score_mc {:.2} -> {:.2}",
            val_rows.len(),
            post_m.tau,
            pre_m.brier_mc,
            post_m.brier_mc,
            pre_m.decision_score_mc,
            post_m.decision_score_mc
        ));
        precomputed_val_raw = Some(raw_val);
        cal_lt
    } else {
        0.0
    };
    train_log_tau_w[0] = init_lt as f32;
    let mut best_log_tau = init_lt;

    let mut best_val = if !val_rows.is_empty() {
        let m = if let Some(raw_val) = precomputed_val_raw.take() {
            score_raw_logits(val_rows, &raw_val, best_log_tau, cfg.w_brier)
        } else {
            let (m, _) = eval_split_gemma4(
                &mut tape,
                &body,
                &bundle.model,
                lr_bank.as_ref(),
                &e_letters,
                val_rows,
                best_log_tau,
                cfg.w_brier,
                cfg.ckpt_t,
            )?;
            m
        };
        log(&format!(
            "choice epoch 0 (init) val_acc {:.3} val_pair_acc {} val_brier_mc {:.4} val_decision_score_mc {:.2} tau {:.4}",
            m.acc,
            m.pair_acc.map_or_else(|| "n/a".into(), |v| format!("{v:.3}")),
            m.brier_mc,
            m.decision_score_mc,
            m.tau
        ));
        best_score = match cfg.pick {
            ChoicePick::DecisionScore => m.decision_score_mc,
            ChoicePick::Acc => m.acc,
            ChoicePick::Last => f64::NEG_INFINITY,
        };
        m
    } else {
        ChoiceEvalMetrics { tau: best_log_tau.exp(), ..ChoiceEvalMetrics::default() }
    };

    let build_out = |best_lora_w: &[Vec<f32>],
                     log_tau: f64,
                     best_epoch: usize,
                     best_row: usize,
                     steps_done: usize,
                     nonfinite_skips: usize,
                     best_val: &ChoiceEvalMetrics,
                     val_cal_pre: Option<&ChoiceEvalMetrics>,
                     val_cal_post: Option<&ChoiceEvalMetrics>,
                     epochs_log: &[serde_json::Value],
                     mid_evals_log: &[serde_json::Value]|
     -> ChoiceSitOut {
        let log_tau_f32 = log_tau as f32;
        let b_max = best_lora_w
            .iter()
            .zip(&lora_names)
            .filter(|(_, n)| n.ends_with("_B"))
            .flat_map(|(w, _)| w.iter())
            .fold(0.0f32, |m, &v| m.max(v.abs()));
        let mut entries: Vec<(String, Vec<usize>, Vec<f32>)> = Vec::with_capacity(4 + best_lora_w.len());
        entries.push(("choice_lm.log_tau".into(), vec![1], vec![log_tau_f32]));
        entries.push(("choice_lm_on".into(), vec![1], vec![1.0f32]));
        if lora_active {
            for ((n, shape), w) in lora_names.iter().zip(&lora_shapes).zip(best_lora_w) {
                entries.push((format!("lora_choice.{n}"), shape.clone(), w.clone()));
            }
            entries.push(("lora_choice_alpha".into(), vec![1], vec![lora_alpha as f32]));
            entries.push(("lora_choice_on".into(), vec![1], vec![1.0f32]));
        } else {
            entries.push(("lora_choice_on".into(), vec![1], vec![0.0f32]));
        }
        let sheet = json!({
            "schema": "nano.choice_v2.rust-body-sit.v1",
            "arch": "gemma4",
            "head_mode": "lm",
            "hidden_size": h,
            "train_lora": lora_active,
            "lora_r": cfg.lora_r,
            "lora_scope": cfg.lora_scope.as_str(),
            "lora_alpha": lora_alpha,
            "lora_b_abs_max": b_max,
            "epochs": cfg.epochs,
            "best_epoch": best_epoch,
            "best_row": best_row,
            "pick": format!("{:?}", cfg.pick),
            "lr_head": cfg.lr_head,
            "lr_lora": cfg.lr_lora,
            "wd": cfg.wd,
            "w_brier": cfg.w_brier,
            "warmup_steps": cfg.warmup_steps,
            "max_grad_norm": cfg.max_grad_norm,
            "accumulate": cfg.accumulate,
            "pair_batch": cfg.pair_batch,
            "max_seq": cfg.max_seq,
            "seed": cfg.seed,
            "init_log_tau": init_lt,
            "eval_every": cfg.eval_every,
            "train_rows": train_rows.len(),
            "val_rows": val_rows.len(),
            "val_cal_rows": val_cal_rows.map_or(0, |r| r.len()),
            "steps": steps_done,
            "nonfinite_skips": nonfinite_skips,
            "log_tau": log_tau,
            "tau": best_val.tau,
            "val_metrics": best_val,
            "val_cal_pre": val_cal_pre,
            "val_cal_post": val_cal_post,
            "per_epoch": epochs_log,
            "mid_evals": mid_evals_log,
            "wall_s": t0.elapsed().as_secs_f64(),
        });
        ChoiceSitOut {
            entries,
            sheet,
            val_metrics: best_val.clone(),
            val_cal_pre: val_cal_pre.cloned(),
            val_cal_post: val_cal_post.cloned(),
            log_tau: log_tau_f32,
        }
    };

    let persist_ckpt = |sat: &ChoiceSitOut, tag: &str, log: &mut dyn FnMut(&str)| -> Result<bool> {
        let mut wrote = false;
        if let Some(ref out_p) = cfg.ckpt_out {
            save_choice_sat_atomic(out_p, sat)?;
            wrote = true;
            log(&format!("  choice {tag}: saved best checkpoint to {}", out_p.display()));
        }
        if let (Some(ref base_m), Some(ref out_m)) = (&cfg.ckpt_merge_into, &cfg.ckpt_merged_out) {
            let n = merge_choice_v2_into_model_safetensors(base_m, sat, out_m)?;
            wrote = true;
            log(&format!("  choice {tag}: merged {n} tensors into {}", out_m.display()));
        }
        Ok(wrote)
    };

    let mut epochs_log = Vec::new();
    let mut mid_evals_log = Vec::new();
    let mut steps_done = 0usize;
    let mut nonfinite_skips = 0usize;
    let mut rows_done = 0usize;
    let t_sit = std::time::Instant::now();

    for ep in 1..=cfg.epochs {
        let order = choice_epoch_order(train_rows, cfg.seed, ep as u64, cfg.accumulate, cfg.pair_batch);
        let mut pending = 0usize;
        let mut rows_since_eval = 0usize;
        let mut ep_loss_sum = 0.0f64;

        for (step_idx, &ri) in order.iter().enumerate() {
            let row = &train_rows[ri];
            let sp_orig = row.span.as_ref().expect("validated above");
            let (shuf_opts, shuf_gold) =
                permute_choice_options(&sp_orig.raw_options, row.gold_idx, cfg.seed, ep, ri);
            let shuf_built = build_lm_choice_prompt(
                bundle,
                &sp_orig.raw_state,
                &sp_orig.raw_ask,
                &shuf_opts,
                cap,
            )?;
            let (use_ids, use_gold): (&[u32], usize) =
                if !shuf_built.ids.is_empty() && shuf_built.ids.len() <= cap {
                    (&shuf_built.ids, shuf_gold)
                } else {
                    (&sp_orig.ids, row.gold_idx)
                };
            let k = sp_orig.raw_options.len();
            let h_last = body.encode_last_for_choice_with_ckpt(
                &mut tape,
                &bundle.model,
                use_ids,
                lr_bank.as_ref(),
                cfg.ckpt_t,
            )?;
            let z_raw = body.choice_lm_raw_logits(&mut tape, &e_letters, &h_last, k)?;
            let clamped_lt = (train_log_tau_w[0] as f64)
                .clamp(ChoiceLmHead::LOG_TAU_MIN, ChoiceLmHead::LOG_TAU_MAX);
            let inv_tau = (-clamped_lt).exp();
            let inv_tau_leaf = tape.leaf("choice_lm.inv_tau", &[1], DType::F32, &[inv_tau], Life::Step, true)?;
            let z_scaled = choice_lm_scale_logits_tape(&mut tape, &z_raw, &inv_tau_leaf)?;
            let loss_t = choice_v2_loss_tape(&mut tape, &z_scaled, use_gold, cfg.w_brier)?;
            ep_loss_sum += tape.read(&loss_t)?[0];
            tape.backward(&loss_t, None)?;

            if let Some(g_it) = tape.grad(&inv_tau_leaf) {
                tau_acc += tape.read(&g_it)?[0] * (-inv_tau);
            }
            if lr_bank.is_some() {
                for (j, lt) in lora_t_vec.iter().enumerate() {
                    if let Some(g) = tape.grad(lt) {
                        tape.dev.backward(
                            &Op::Add,
                            &[&lora_acc_dev[j], &g],
                            &g,
                            &[Some(&lora_acc_dev[j]), None],
                        )?;
                    }
                }
            }
            tape.end_step()?;
            if let Some(vk) = as_vk(&mut tape.dev) {
                vk.settle()?;
            }

            pending += 1;
            rows_done += 1;
            rows_since_eval += 1;
            if pending == cfg.accumulate || step_idx + 1 == order.len() {
                let inv_acc = 1.0 / (pending as f64);
                let mut l_grads: Vec<Vec<f32>> = Vec::with_capacity(lora_acc_dev.len());
                let mut sq_norm = 0.0f64;
                let mut all_finite = true;

                let scaled_t = tau_acc * inv_acc;
                tau_acc = 0.0;
                if !scaled_t.is_finite() {
                    all_finite = false;
                } else {
                    sq_norm += scaled_t * scaled_t;
                }
                let mut tau_grad = [scaled_t as f32];

                for a_dev in &lora_acc_dev {
                    let raw = tape.read(a_dev)?;
                    tape.dev.upload_f32(a_dev, &vec![0.0f32; raw.len()])?;
                    let mut g = Vec::with_capacity(raw.len());
                    for v in raw {
                        let s = v * inv_acc;
                        if !s.is_finite() {
                            all_finite = false;
                        } else {
                            sq_norm += s * s;
                        }
                        g.push(s as f32);
                    }
                    l_grads.push(g);
                }

                if all_finite && sq_norm.is_finite() {
                    let gnorm = sq_norm.sqrt();
                    if gnorm > cfg.max_grad_norm {
                        let clip = (cfg.max_grad_norm / gnorm) as f32;
                        tau_grad[0] *= clip;
                        for g in &mut l_grads {
                            for v in g.iter_mut() {
                                *v *= clip;
                            }
                        }
                    }
                    steps_done += 1;
                    let lr_scale = cosine_warmup_scale(steps_done, cfg.warmup_steps, total_steps);
                    let mut tws: Vec<&mut [f32]> = vec![train_log_tau_w.as_mut_slice()];
                    let tgs: Vec<&[f32]> = vec![tau_grad.as_slice()];
                    opt_tau.step(&mut tws, &tgs, cfg.lr_head * lr_scale);
                    train_log_tau_w[0] = (train_log_tau_w[0] as f64)
                        .clamp(ChoiceLmHead::LOG_TAU_MIN, ChoiceLmHead::LOG_TAU_MAX)
                        as f32;
                    if !l_grads.is_empty() {
                        let mut ws: Vec<&mut [f32]> = lora_w.iter_mut().map(|v| v.as_mut_slice()).collect();
                        let gs: Vec<&[f32]> = l_grads.iter().map(|v| v.as_slice()).collect();
                        opt_lora.step(&mut ws, &gs, cfg.lr_lora * lr_scale);
                        upload_weights_f32(&mut tape, &lora_refs, &lora_w)?;
                    }
                } else {
                    nonfinite_skips += 1;
                }
                pending = 0;

                if cfg.eval_every > 0
                    && !val_rows.is_empty()
                    && rows_since_eval >= cfg.eval_every
                    && step_idx + 1 < order.len()
                {
                    rows_since_eval = 0;
                    let eval_lt = train_log_tau_w[0] as f64;
                    let (m, _) = eval_split_gemma4(
                        &mut tape,
                        &body,
                        &bundle.model,
                        lr_bank.as_ref(),
                        &e_letters,
                        val_rows,
                        eval_lt,
                        cfg.w_brier,
                        cfg.ckpt_t,
                    )?;
                    log(&format!(
                        "choice ep {ep}/{} mid row {rows_done} val_acc {:.3} val_pair_acc {} val_brier_mc {:.4} val_decision_score_mc {:.2} steps {steps_done} ({:.1} s)",
                        cfg.epochs,
                        m.acc,
                        m.pair_acc.map_or_else(|| "n/a".into(), |v| format!("{v:.3}")),
                        m.brier_mc,
                        m.decision_score_mc,
                        t0.elapsed().as_secs_f64()
                    ));
                    let metric = match cfg.pick {
                        ChoicePick::DecisionScore => m.decision_score_mc,
                        ChoicePick::Acc => m.acc,
                        ChoicePick::Last => steps_done as f64,
                    };
                    let improved = cfg.pick == ChoicePick::Last || (metric.is_finite() && metric > best_score);
                    let mut saved = false;
                    if improved {
                        best_score = metric;
                        best_epoch = ep;
                        best_row = rows_done;
                        best_lora_w = lora_w.clone();
                        best_log_tau = eval_lt;
                        best_val = m.clone();
                    }
                    mid_evals_log.push(json!({
                        "epoch": ep,
                        "row": rows_done,
                        "epoch_row": step_idx + 1,
                        "steps": steps_done,
                        "val_acc": m.acc,
                        "val_pair_acc": m.pair_acc,
                        "val_brier_mc": m.brier_mc,
                        "val_decision_score_mc": m.decision_score_mc,
                        "val_nll": m.nll,
                        "log_tau": eval_lt,
                        "improved": improved,
                    }));
                    if improved && (cfg.ckpt_out.is_some() || cfg.ckpt_merged_out.is_some()) {
                        let snap = build_out(
                            &best_lora_w,
                            best_log_tau,
                            best_epoch,
                            best_row,
                            steps_done,
                            nonfinite_skips,
                            &best_val,
                            None,
                            None,
                            &epochs_log,
                            &mid_evals_log,
                        );
                        saved = persist_ckpt(&snap, &format!("ep {ep} mid row {rows_done}"), log)?;
                    }
                    if let Some(last) = mid_evals_log.last_mut().and_then(|v| v.as_object_mut()) {
                        last.insert("saved".into(), json!(saved));
                    }
                }
            }

            if cfg.progress_every > 0 && (step_idx + 1) % cfg.progress_every == 0 {
                let ms_row = t_sit.elapsed().as_secs_f64() * 1e3 / (rows_done.max(1) as f64);
                log(&format!(
                    "  choice ep {ep}/{} row {}/{} steps {steps_done} · {ms_row:.1} ms/row · {:.1} s",
                    cfg.epochs,
                    step_idx + 1,
                    order.len(),
                    t0.elapsed().as_secs_f64()
                ));
            }
        }

        let train_loss = ep_loss_sum / (train_rows.len().max(1) as f64);
        let eval_lt = train_log_tau_w[0] as f64;
        let val_m = if !val_rows.is_empty() {
            let (m, _) = eval_split_gemma4(
                &mut tape,
                &body,
                &bundle.model,
                lr_bank.as_ref(),
                &e_letters,
                val_rows,
                eval_lt,
                cfg.w_brier,
                cfg.ckpt_t,
            )?;
            let metric = match cfg.pick {
                ChoicePick::DecisionScore => m.decision_score_mc,
                ChoicePick::Acc => m.acc,
                ChoicePick::Last => steps_done as f64,
            };
            let improved = cfg.pick == ChoicePick::Last || (metric.is_finite() && metric > best_score);
            if improved {
                best_score = metric;
                best_epoch = ep;
                best_row = rows_done;
                best_lora_w = lora_w.clone();
                best_log_tau = eval_lt;
                best_val = m.clone();
                if cfg.eval_every > 0 && (cfg.ckpt_out.is_some() || cfg.ckpt_merged_out.is_some()) {
                    let snap = build_out(
                        &best_lora_w,
                        best_log_tau,
                        best_epoch,
                        best_row,
                        steps_done,
                        nonfinite_skips,
                        &best_val,
                        None,
                        None,
                        &epochs_log,
                        &mid_evals_log,
                    );
                    persist_ckpt(&snap, &format!("ep {ep}"), log)?;
                }
            }
            m
        } else {
            best_epoch = ep;
            best_row = rows_done;
            best_lora_w = lora_w.clone();
            best_log_tau = eval_lt;
            ChoiceEvalMetrics { tau: eval_lt.exp(), ..ChoiceEvalMetrics::default() }
        };

        log(&format!(
            "choice epoch {ep}/{} train_loss {train_loss:.4} val_acc {:.3} val_pair_acc {} val_brier_mc {:.4} val_decision_score_mc {:.2} steps {steps_done} ({:.1} s)",
            cfg.epochs,
            val_m.acc,
            val_m.pair_acc.map_or_else(|| "n/a".into(), |v| format!("{v:.3}")),
            val_m.brier_mc,
            val_m.decision_score_mc,
            t0.elapsed().as_secs_f64()
        ));
        epochs_log.push(json!({
            "epoch": ep,
            "train_loss": train_loss,
            "val_acc": val_m.acc,
            "val_pair_acc": val_m.pair_acc,
            "val_brier_mc": val_m.brier_mc,
            "val_decision_score_mc": val_m.decision_score_mc,
            "val_nll": val_m.nll,
            "steps": steps_done,
        }));
    }

    if !lora_refs.is_empty() {
        upload_weights_f32(&mut tape, &lora_refs, &best_lora_w)?;
    }

    let mut log_tau = best_log_tau;
    let mut val_cal_pre = None;
    let mut val_cal_post = None;
    if let Some(cal_rows) = val_cal_rows.filter(|r| !r.is_empty()) {
        let (pre_m, raw_cal) = eval_split_gemma4(
            &mut tape,
            &body,
            &bundle.model,
            lr_bank.as_ref(),
            &e_letters,
            cal_rows,
            log_tau,
            cfg.w_brier,
            cfg.ckpt_t,
        )?;
        log_tau = calibrate_log_tau(cal_rows, &raw_cal, cfg.w_brier);
        let post_m = score_raw_logits(cal_rows, &raw_cal, log_tau, cfg.w_brier);
        log(&format!(
            "choice cal ({} rows): log_tau={log_tau:.4} (tau={:.4}) brier_mc {:.4} -> {:.4} decision_score_mc {:.2} -> {:.2}",
            cal_rows.len(),
            post_m.tau,
            pre_m.brier_mc,
            post_m.brier_mc,
            pre_m.decision_score_mc,
            post_m.decision_score_mc
        ));
        val_cal_pre = Some(pre_m);
        val_cal_post = Some(post_m);
        if !val_rows.is_empty() {
            let (cal_val, _) = eval_split_gemma4(
                &mut tape,
                &body,
                &bundle.model,
                lr_bank.as_ref(),
                &e_letters,
                val_rows,
                log_tau,
                cfg.w_brier,
                cfg.ckpt_t,
            )?;
            best_val = cal_val;
        }
    }

    Ok(build_out(
        &best_lora_w,
        log_tau,
        best_epoch,
        best_row,
        steps_done,
        nonfinite_skips,
        &best_val,
        val_cal_pre.as_ref(),
        val_cal_post.as_ref(),
        &epochs_log,
        &mid_evals_log,
    ))
}

static ATOMIC_TMP_SEQ: AtomicU64 = AtomicU64::new(0);

/// Resolve a path canonically even when the leaf file does not exist yet (canonicalizes nearest existing ancestor).
pub fn resolve_canonical_path(path: &Path) -> Result<PathBuf> {
    if path.exists() {
        return fs::canonicalize(path)
            .with_context(|| format!("canonicalize {}", path.display()));
    }
    let abs = if path.is_absolute() {
        path.to_path_buf()
    } else {
        std::env::current_dir()?.join(path)
    };
    let mut missing: Vec<std::ffi::OsString> = Vec::new();
    let mut cur = abs.as_path();
    while !cur.exists() {
        let Some(name) = cur.file_name() else {
            break;
        };
        missing.push(name.to_os_string());
        match cur.parent() {
            Some(p) if !p.as_os_str().is_empty() => cur = p,
            _ => break,
        }
    }
    let mut base = if cur.exists() {
        fs::canonicalize(cur).with_context(|| format!("canonicalize ancestor {}", cur.display()))?
    } else {
        cur.to_path_buf()
    };
    for comp in missing.into_iter().rev() {
        base.push(comp);
    }
    Ok(base)
}

/// Refuse output-path collisions against the live bundle `model.safetensors`, `--merge-into`, and `--merged-out`.
pub fn validate_choice_output_paths(
    bundle_dir: &Path,
    out_path: &Path,
    merge_into: Option<&Path>,
    merged_out: Option<&Path>,
) -> Result<()> {
    let out_c = resolve_canonical_path(out_path)?;
    let bundle_model = bundle_dir.join("model.safetensors");
    if bundle_model.exists() {
        let bm_c = resolve_canonical_path(&bundle_model)?;
        if out_c == bm_c {
            bail!("--out {} resolves to live bundle model {} (refusing in-place overwrite)", out_path.display(), bundle_model.display());
        }
        if let Some(mo) = merged_out {
            if resolve_canonical_path(mo)? == bm_c {
                bail!("--merged-out {} resolves to live bundle model {} (refusing in-place overwrite)", mo.display(), bundle_model.display());
            }
        }
    }
    if let (Some(mi), Some(mo)) = (merge_into, merged_out) {
        let mi_c = resolve_canonical_path(mi)?;
        let mo_c = resolve_canonical_path(mo)?;
        if mi_c == mo_c {
            bail!("--merged-out {} resolves to --merge-into {} (refusing in-place overwrite)", mo.display(), mi.display());
        }
        if out_c == mi_c {
            bail!("--out {} resolves to --merge-into {} (refusing collision)", out_path.display(), mi.display());
        }
        if out_c == mo_c {
            bail!("--out {} resolves to --merged-out {} (refusing collision)", out_path.display(), mo.display());
        }
    }
    Ok(())
}

/// Atomically write `bytes` to `target` using a unique `create_new(true)` temp file opened with `0o600`
/// permissions from creation (Unix) and cleaned up on any write/sync/rename error.
fn write_atomic_secure_bytes(target: &Path, bytes: &[u8]) -> Result<()> {
    if let Some(p) = target.parent() {
        if !p.as_os_str().is_empty() {
            fs::create_dir_all(p)?;
        }
    }
    let fname = target.file_name().and_then(|s| s.to_str()).unwrap_or("output.bin");
    let pid = std::process::id();
    let mut attempt = 0u32;
    let (tmp_path, mut file) = loop {
        let seq = ATOMIC_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let cand = target.with_file_name(format!(".{fname}.tmp.{pid}.{seq}"));
        let mut opts = OpenOptions::new();
        opts.write(true).create_new(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            opts.mode(0o600);
        }
        match opts.open(&cand) {
            Ok(f) => break (cand, f),
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists && attempt < 32 => {
                attempt += 1;
                continue;
            }
            Err(e) => return Err(anyhow::Error::from(e)).with_context(|| format!("create temp {}", cand.display())),
        }
    };
    let res = (|| -> Result<()> {
        file.write_all(bytes)?;
        file.sync_all()?;
        drop(file);
        fs::rename(&tmp_path, target)?;
        Ok(())
    })();
    if res.is_err() {
        let _ = fs::remove_file(&tmp_path);
    }
    res
}

/// Atomically save `choice_v2` (+ `lora_choice`) safetensors with `0o600` permissions from creation (Unix),
/// plus companion `.sheet.json`.
pub fn save_choice_sat_atomic(out_path: &Path, sat: &ChoiceSitOut) -> Result<PathBuf> {
    let raw_bufs: Vec<Vec<u8>> = sat
        .entries
        .iter()
        .map(|(_, _, data)| {
            let mut b = Vec::with_capacity(data.len() * 4);
            for &v in data {
                b.extend_from_slice(&v.to_le_bytes());
            }
            b
        })
        .collect();
    let views: Vec<(String, TensorView<'_>)> = sat
        .entries
        .iter()
        .zip(&raw_bufs)
        .map(|((name, shape, _), raw)| {
            TensorView::new(StDtype::F32, shape.clone(), raw)
                .map(|v| (name.clone(), v))
                .map_err(anyhow::Error::from)
        })
        .collect::<Result<_>>()?;
    let mut meta = HashMap::new();
    meta.insert("sheet".to_string(), sat.sheet.to_string());
    let st_bytes = safetensors::tensor::serialize(views, Some(meta))?;
    write_atomic_secure_bytes(out_path, &st_bytes)?;

    let sheet_path = out_path.with_extension("sheet.json");
    let mut sheet_bytes = serde_json::to_string_pretty(&sat.sheet)?.into_bytes();
    sheet_bytes.push(b'\n');
    write_atomic_secure_bytes(&sheet_path, &sheet_bytes)?;
    Ok(sheet_path)
}

/// Pure-Rust zero-PyTorch merge of `choice_v2` (+ `lora_choice`) tensors onto a base `model.safetensors`,
/// preserving every untouched base tensor byte-for-byte in its original dtype and preserving all existing
/// safetensors `__metadata__` keys.
pub fn merge_choice_v2_into_model_safetensors(
    base_model: &Path,
    sat: &ChoiceSitOut,
    out_model: &Path,
) -> Result<usize> {
    let base_c = resolve_canonical_path(base_model)?;
    let out_c = resolve_canonical_path(out_model)?;
    if base_c == out_c {
        bail!(
            "merge_choice_v2 refused: out_model {} resolves to base_model {} (refusing in-place overwrite)",
            out_model.display(),
            base_model.display()
        );
    }

    for (name, _, data) in &sat.entries {
        let allowed = name.starts_with("choice_v2.")
            || name == "choice_v2_on"
            || name == "choice_v2_joint_on"
            || name == "choice_v2_span_on"
            || name == "choice_lm_on"
            || name == "choice_lm.log_tau"
            || name.starts_with("lora_choice.")
            || name == "lora_choice_on"
            || name == "lora_choice_alpha";
        if !allowed {
            bail!("merge_choice_v2 refused key outside allowlist: {name}");
        }
        if data.iter().any(|v| !v.is_finite()) {
            bail!("merge_choice_v2 refused non-finite tensor: {name}");
        }
    }

    let base_bytes = fs::read(base_model)
        .with_context(|| format!("read base model {}", base_model.display()))?;
    let (_, base_meta_hdr) = SafeTensors::read_metadata(&base_bytes)
        .with_context(|| format!("read safetensors metadata {}", base_model.display()))?;
    let mut meta: HashMap<String, String> = base_meta_hdr.metadata().clone().unwrap_or_default();
    meta.insert("choice_v2_sheet".to_string(), sat.sheet.to_string());

    let base_st = SafeTensors::deserialize(&base_bytes)
        .with_context(|| format!("parse base safetensors {}", base_model.display()))?;

    let sat_has_lora = sat.entries.iter().any(|(n, _, _)| n.starts_with("lora_choice."));
    let mut overrides: BTreeMap<String, (Vec<usize>, Vec<u8>)> = BTreeMap::new();
    for (name, shape, data) in &sat.entries {
        let mut raw = Vec::with_capacity(data.len() * 4);
        for &v in data {
            raw.extend_from_slice(&v.to_le_bytes());
        }
        overrides.insert(name.clone(), (shape.clone(), raw));
    }
    if !sat_has_lora && !overrides.contains_key("lora_choice_on") {
        overrides.insert("lora_choice_on".to_string(), (vec![1], 0.0f32.to_le_bytes().to_vec()));
    }

    let mut owned_base: Vec<(String, StDtype, Vec<usize>, Vec<u8>)> = Vec::new();
    for name in base_st.names() {
        if overrides.contains_key(name) {
            continue;
        }
        // Atomically replace any prior `choice_v2` / `lora_choice` state from base so shape
        // upgrades (`2*h` <-> `3*h` <-> `4*h + wq/wk`), scope changes (`all-mlp` <-> `upper-attn`),
        // or `--no-lora` merges never leave stale tensors behind while keeping all non-choice v2.0
        // tensors 100% untouched byte-for-byte.
        let is_prior_choice = name.starts_with("choice_v2.")
            || name == "choice_v2_on"
            || name == "choice_v2_joint_on"
            || name == "choice_v2_span_on"
            || name == "choice_lm.log_tau"
            || name == "choice_lm_on"
            || name.starts_with("lora_choice.")
            || name == "lora_choice_on"
            || name == "lora_choice_alpha";
        if is_prior_choice {
            continue;
        }
        let v = base_st.tensor(name)?;
        owned_base.push((name.to_string(), v.dtype(), v.shape().to_vec(), v.data().to_vec()));
    }

    let mut views: Vec<(String, TensorView<'_>)> = Vec::with_capacity(owned_base.len() + overrides.len());
    for (name, dt, shape, raw) in &owned_base {
        views.push((name.clone(), TensorView::new(*dt, shape.clone(), raw)?));
    }
    for (name, (shape, raw)) in &overrides {
        views.push((name.clone(), TensorView::new(StDtype::F32, shape.clone(), raw)?));
    }
    let serialized = safetensors::tensor::serialize(views, Some(meta))?;
    write_atomic_secure_bytes(out_model, &serialized)?;
    Ok(owned_base.len() + overrides.len())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cpu::CpuDevice;
    use crate::nano::infer::bundle::{
        BundleConfig, DefaultTemps, ProfilesConfig, TokenizersConfig, TrunkConfig, WeightsConfig,
    };
    use crate::nano::infer::engine::{AdviseRequest, EngineOptions, NanoEngine};

    fn f32_bytes(v: &[f32]) -> Vec<u8> {
        let mut out = Vec::with_capacity(v.len() * 4);
        for &x in v {
            out.extend_from_slice(&x.to_le_bytes());
        }
        out
    }

    fn det_vec(n: usize, seed: u32, scale: f32) -> Vec<f32> {
        let mut x = seed.wrapping_mul(747796405).wrapping_add(2891336453);
        (0..n)
            .map(|_| {
                x = x.wrapping_mul(1664525).wrapping_add(1013904223);
                let u = ((x >> 8) as f32) / ((1u32 << 24) as f32);
                (u * 2.0 - 1.0) * scale
            })
            .collect()
    }

    fn write_tiny_bundle(dir: &Path, h: usize, n_layers: usize, n_heads: usize, ffn: usize) -> PathBuf {
        let v = 64usize;
        let hd = h / n_heads;
        let mut items: Vec<(String, StDtype, Vec<usize>, Vec<u8>)> = vec![
            ("embed.weight".into(), StDtype::F32, vec![v, h], f32_bytes(&det_vec(v * h, 10, 0.3))),
            ("final_norm.weight".into(), StDtype::F32, vec![h], f32_bytes(&vec![1.0f32; h])),
            ("choice_head.weight".into(), StDtype::F32, vec![1, h], f32_bytes(&det_vec(h, 11, 0.2))),
        ];
        for i in 0..n_layers {
            let s = (i as u32 + 1) * 100;
            items.push((format!("blocks.{i}.attn_norm.weight"), StDtype::F32, vec![h], f32_bytes(&vec![1.0f32; h])));
            items.push((format!("blocks.{i}.mlp_norm.weight"), StDtype::F32, vec![h], f32_bytes(&vec![1.0f32; h])));
            items.push((format!("blocks.{i}.qkv.weight"), StDtype::F32, vec![3 * h, h], f32_bytes(&det_vec(3 * h * h, s + 1, 0.12))));
            items.push((format!("blocks.{i}.o.weight"), StDtype::F32, vec![h, h], f32_bytes(&det_vec(h * h, s + 2, 0.12))));
            items.push((format!("blocks.{i}.gate.weight"), StDtype::F32, vec![ffn, h], f32_bytes(&det_vec(ffn * h, s + 3, 0.12))));
            items.push((format!("blocks.{i}.up.weight"), StDtype::F32, vec![ffn, h], f32_bytes(&det_vec(ffn * h, s + 4, 0.12))));
            items.push((format!("blocks.{i}.down.weight"), StDtype::F32, vec![h, ffn], f32_bytes(&det_vec(h * ffn, s + 5, 0.12))));
        }
        // Minimal required v2.0 core head tensors so NanoEngine::open loads the bundle end-to-end
        let push_f32 = |dst: &mut Vec<(String, StDtype, Vec<usize>, Vec<u8>)>, k: &str, sh: &[usize], vals: &[f32]| {
            dst.push((k.to_string(), StDtype::F32, sh.to_vec(), f32_bytes(vals)));
        };
        let push_mlp = |dst: &mut Vec<(String, StDtype, Vec<usize>, Vec<u8>)>, pfx: &str, id: usize, hd_d: usize, od: usize| {
            push_f32(dst, &format!("{pfx}.0.weight"), &[id], &vec![1.0; id]);
            push_f32(dst, &format!("{pfx}.0.bias"), &[id], &vec![0.0; id]);
            push_f32(dst, &format!("{pfx}.1.weight"), &[hd_d, id], &vec![0.05; hd_d * id]);
            push_f32(dst, &format!("{pfx}.1.bias"), &[hd_d], &vec![0.0; hd_d]);
            push_f32(dst, &format!("{pfx}.3.weight"), &[od, hd_d], &vec![0.05; od * hd_d]);
            push_f32(dst, &format!("{pfx}.3.bias"), &[od], &vec![0.0; od]);
        };
        push_f32(&mut items, "noul_pairm_mu", &[h], &vec![0.0; h]);
        push_f32(&mut items, "noul_pairm_sd", &[h], &vec![1.0; h]);
        push_f32(&mut items, "noul_pairm_temp", &[1], &[1.0]);
        push_f32(&mut items, "noul_pairm_mmu", &[8], &vec![0.0; 8]);
        push_f32(&mut items, "noul_pairm_msd", &[8], &vec![1.0; 8]);
        push_f32(&mut items, "noul_pairm_idf", &[v], &vec![1.0; v]);
        push_f32(&mut items, "noul_pairm_x.qatt.weight", &[1, h], &vec![0.1; h]);
        push_f32(&mut items, "noul_pairm_x.qatt.bias", &[1], &[0.0]);
        push_f32(&mut items, "noul_pairm_x.qproj.weight", &[64, h], &vec![0.05; 64 * h]);
        push_f32(&mut items, "noul_pairm_x.qproj.bias", &[64], &vec![0.0; 64]);
        push_f32(&mut items, "noul_pairm_x.sproj.weight", &[64, h], &vec![0.05; 64 * h]);
        push_f32(&mut items, "noul_pairm_x.sproj.bias", &[64], &vec![0.0; 64]);
        push_f32(&mut items, "noul_pairm_x.aproj.weight", &[64, h], &vec![0.05; 64 * h]);
        push_f32(&mut items, "noul_pairm_x.aproj.bias", &[64], &vec![0.0; 64]);
        push_f32(&mut items, "score_pairm.match.0.weight", &[64, 4], &vec![0.05; 64 * 4]);
        push_f32(&mut items, "score_pairm.match.0.bias", &[64], &vec![0.0; 64]);
        push_f32(&mut items, "score_pairm.match.2.weight", &[128, 64], &vec![0.05; 128 * 64]);
        push_f32(&mut items, "score_pairm.match.2.bias", &[128], &vec![0.0; 128]);
        push_f32(&mut items, "score_pairm_idf", &[v], &vec![1.0; v]);
        push_f32(&mut items, "score_pairm_mu", &[h], &vec![0.0; h]);
        push_f32(&mut items, "score_pairm_sd", &[h], &vec![1.0; h]);
        push_f32(&mut items, "score_pairm_mmu", &[4], &vec![0.0; 4]);
        push_f32(&mut items, "score_pairm_msd", &[4], &vec![1.0; 4]);
        push_mlp(&mut items, "noul_pairm", 3 * h, 256, 1);
        push_mlp(&mut items, "noul_pairm_x.j", 8 + 3 * 64 + 1, 128, 1);
        push_mlp(&mut items, "noul_pairm_x.neg", 2 * h, 64, 1);
        push_mlp(&mut items, "score_pairm.ctx", 5 * h, 256, 128);
        push_mlp(&mut items, "score_pairm.rung", 3 * h, 256, 128);
        let model_path = dir.join("model.safetensors");
        let views: Vec<(String, TensorView<'_>)> = items
            .iter()
            .map(|(n, dt, sh, b)| (n.clone(), TensorView::new(*dt, sh.clone(), b).unwrap()))
            .collect();
        fs::write(&model_path, safetensors::tensor::serialize(views, None).unwrap()).unwrap();

        let tok_dir = dir.join("tokenizers/trunk");
        fs::create_dir_all(&tok_dir).unwrap();
        let mut vocab = serde_json::Map::new();
        vocab.insert("[UNK]".into(), json!(0));
        let words = [
            "allow", "block", "safe", "danger", "prod", "dev", "read", "delete",
            "OPTION", "OPTIONS:", "-", "CHOOSE:", "a:", "b:", "c:", "d:", "action", "pick", "normal", "alert",
            "pass", "fail", "ok", "bad", "yes", "no", "tool", "none", "run", "DECISION:",
        ];
        for (i, w) in words.iter().enumerate() {
            vocab.insert((*w).into(), json!(i + 1));
        }
        let tok_json = json!({
            "version": "1.0",
            "truncation": null,
            "padding": null,
            "added_tokens": [],
            "normalizer": null,
            "pre_tokenizer": { "type": "WhitespaceSplit" },
            "post_processor": null,
            "decoder": null,
            "model": { "type": "WordLevel", "vocab": vocab, "unk_token": "[UNK]" }
        });
        fs::write(tok_dir.join("tokenizer.json"), serde_json::to_string_pretty(&tok_json).unwrap()).unwrap();

        let bcfg = BundleConfig {
            format: "nano-v2-safetensors".into(),
            model_name: Some("nano-choice-v2-test".into()),
            format_version: 1,
            trunk: TrunkConfig {
                vocab_size: v,
                hidden_size: h,
                n_layers,
                n_heads,
                head_dim: hd,
                intermediate_size: ffn,
                rms_eps: 1e-5,
                max_seq: 128,
                rope_theta: 10000.0,
                dtype: "float32".into(),
                n_kv_heads: None,
                qk_norm: false,
            },
            gemma4: None,
            loop_cfg: None,
            active_heads: vec!["choice_head".into(), "choice_v2".into(), "lora_choice".into()],
            default_temps: DefaultTemps::default(),
            score_trim_tilt: None,
            noul_room_neg_gate: None,
            weights: WeightsConfig { model: "model.safetensors".into(), ns_enc: None },
            ns_enc: None,
            uns: None,
            rh: None,
            tokenizers: TokenizersConfig { trunk: Some("tokenizers/trunk".into()), ns_enc: None },
            profiles: ProfilesConfig::default(),
        };
        fs::write(dir.join("config.json"), serde_json::to_string_pretty(&bcfg).unwrap()).unwrap();
        model_path
    }

    #[test]
    fn choice_v2_is_strictly_permutation_equivariant() {
        let (h, hid) = (32usize, 16usize);
        let head = ChoiceV2Head {
            hidden: h,
            hid,
            ln_w: det_vec(h, 1, 0.5).into_iter().map(|v| 1.0 + v).collect(),
            ln_b: det_vec(h, 2, 0.2),
            w1: det_vec(hid * 2 * h, 3, 0.25),
            b1: det_vec(hid, 4, 0.1),
            w2: det_vec(hid, 5, 0.3),
            b2: vec![0.15],
            log_tau: -0.35,
            active: true,
            joint: false,
            span: false,
            bilinear: false,
            qk_dim: 0,
            wq: Vec::new(),
            wk: Vec::new(),
        };
        let opts: Vec<Vec<f32>> = (0..4).map(|k| det_vec(h, 50 + k as u32, 1.2)).collect();
        let refs: Vec<&[f32]> = opts.iter().map(|v| v.as_slice()).collect();
        let base_raw = head.raw_logits(&refs).unwrap();
        let tau = head.tau();
        let base_p = softmax_slice(&base_raw.iter().map(|&z| z / tau).collect::<Vec<_>>());

        let perms = [
            [0usize, 1, 2, 3],
            [3, 2, 1, 0],
            [1, 3, 0, 2],
            [2, 0, 3, 1],
        ];
        for perm in perms {
            let p_refs: Vec<&[f32]> = perm.iter().map(|&i| opts[i].as_slice()).collect();
            let p_raw = head.raw_logits(&p_refs).unwrap();
            let p_prob = softmax_slice(&p_raw.iter().map(|&z| z / tau).collect::<Vec<_>>());
            for (slot, &orig_idx) in perm.iter().enumerate() {
                let dz = (p_raw[slot] - base_raw[orig_idx]).abs();
                let dp = (p_prob[slot] - base_p[orig_idx]).abs();
                assert!(dz < 1e-6 && dp < 1e-6, "perm {perm:?} slot {slot}: dz={dz:e} dp={dp:e}");
            }
        }
    }

    #[test]
    fn choice_v2_three_phase_grad_matches_joint_tape_and_finite_diff_cpu_and_metal() {
        let td = tempfile::tempdir().unwrap();
        let (h, n_layers, n_heads, ffn, hid) = (32usize, 2usize, 4usize, 64usize, 16usize);
        write_tiny_bundle(td.path(), h, n_layers, n_heads, ffn);
        let bundle = NanoBundle::open_with_options(td.path(), false).unwrap();
        let bcfg = bundle.config.trunk.to_body_cfg();
        let tables = Tables::new(32, bcfg.head_dim, bcfg.theta, RopeDtype::F32);
        let opt_ids: Vec<Vec<u32>> = vec![
            vec![1, 2, 3, 4, 5],
            vec![1, 2, 3, 6, 7, 8],
            vec![1, 2, 3, 9, 10],
        ];
        let gold = 1usize;
        let w_brier = 0.75f64;

        // Compute exact joint single-tape gradients on CpuDevice<f64> as ground truth
        let mut jt = Tape::new(CpuDevice::<f64>::new());
        let j_body = Body::load_from_archive(&mut jt, bcfg.clone(), &bundle.model, "", false).unwrap();
        let j_hp = HeadTensors::birth(&mut jt, h, hid, 2, 0, 999).unwrap();
        let j_lr = WellLora::birth(&mut jt, &bcfg, 777).unwrap();
        // Give B non-zero values so A receives non-zero gradients too!
        let lnames = lora::names(bcfg.layers);
        for (idx, name) in lnames.iter().enumerate() {
            if name.ends_with("_B") {
                let t = &j_lr.params[name];
                let v = det_vec(t.numel(), 300 + idx as u32, 0.05);
                jt.dev.upload_f32(t, &v).unwrap();
            }
        }
        let mut pooled_t = Vec::new();
        for (oi, ids) in opt_ids.iter().enumerate() {
            let seq = j_body.encode_ckpt(&mut jt, ids, &tables, &format!("j{oi}"), Some(&j_lr), Ckpt::OFF).unwrap();
            let p = pool(&mut jt, &seq, Pool::Last).unwrap();
            pooled_t.push(jt.op(Op::Reshape { shape: Rc::from(vec![1, h]) }, &[&p]).unwrap());
        }
        // Build [K, h] by transposing & concatenating along last dim then transposing back
        let mut cols: Vec<Tensor> = Vec::new();
        for pt in &pooled_t {
            cols.push(jt.op(Op::Permute { perm: Rc::from(vec![1usize, 0]) }, &[pt]).unwrap());
        }
        let mut cat = cols[0].clone();
        for c in &cols[1..] {
            cat = jt.op(Op::Concat, &[&cat, c]).unwrap();
        }
        let h_mat = jt.op(Op::Permute { perm: Rc::from(vec![1usize, 0]) }, &[&cat]).unwrap();
        let z_j = choice_v2_raw_logits_tape(&mut jt, &j_hp, &h_mat).unwrap();
        let loss_j = choice_v2_loss_tape(&mut jt, &z_j, gold, w_brier).unwrap();
        let loss_j_val = jt.read(&loss_j).unwrap()[0];
        jt.backward(&loss_j, None).unwrap();
        let j_head_grads: Vec<Vec<f64>> = j_hp.named_tensors().iter().map(|(_, t)| jt.read(&jt.grad(t).unwrap()).unwrap()).collect();
        let j_lora_grads: Vec<Vec<f64>> = lnames.iter().map(|n| jt.read(&jt.grad(&j_lr.params[n]).unwrap()).unwrap()).collect();

        fn verify_three_phase<D: Device + 'static>(
            label: &str,
            dev: D,
            bundle: &NanoBundle,
            bcfg: &BodyCfg,
            tables: &Tables,
            opt_ids: &[Vec<u32>],
            gold: usize,
            w_brier: f64,
            hid: usize,
            lnames: &[String],
            want_loss: f64,
            want_hg: &[Vec<f64>],
            want_lg: &[Vec<f64>],
        ) {
            let h = bcfg.hidden;
            let k = opt_ids.len();
            let mut tape = Tape::new(dev);
            let body = Body::load_from_archive(&mut tape, bcfg.clone(), &bundle.model, "", false).unwrap();
            let hp = HeadTensors::birth(&mut tape, h, hid, 2, 0, 999).unwrap();
            let lr = WellLora::birth(&mut tape, bcfg, 777).unwrap();
            for (idx, name) in lnames.iter().enumerate() {
                if name.ends_with("_B") {
                    let t = &lr.params[name];
                    let v = det_vec(t.numel(), 300 + idx as u32, 0.05);
                    tape.dev.upload_f32(t, &v).unwrap();
                }
            }
            // Phase A
            let mut h_rows = Vec::with_capacity(k * h);
            for ids in opt_ids {
                let seq = body.encode_ckpt(&mut tape, ids, tables, "a", Some(&lr), Ckpt::OFF).unwrap();
                let p = pool(&mut tape, &seq, Pool::Last).unwrap();
                h_rows.extend_from_slice(&tape.read(&p).unwrap());
                tape.end_step().unwrap();
            }
            // Phase B
            let h_leaf = tape.leaf("choice.H", &[k, h], DType::F32, &h_rows, Life::Step, true).unwrap();
            let z = choice_v2_raw_logits_tape(&mut tape, &hp, &h_leaf).unwrap();
            let loss_t = choice_v2_loss_tape(&mut tape, &z, gold, w_brier).unwrap();
            let got_loss = tape.read(&loss_t).unwrap()[0];
            assert!((got_loss - want_loss).abs() < 1e-4, "{label} loss diff: {got_loss} vs {want_loss}");
            tape.backward(&loss_t, None).unwrap();
            let g_h = tape.read(&tape.grad(&h_leaf).unwrap()).unwrap();
            for (i, (_, ht)) in hp.named_tensors().iter().enumerate() {
                let got = tape.read(&tape.grad(ht).unwrap()).unwrap();
                let md = got.iter().zip(&want_hg[i]).map(|(a, b)| (a - b).abs()).fold(0.0f64, f64::max);
                assert!(md < 1e-4, "{label} head grad[{i}] max_diff={md:e}");
            }
            tape.end_step().unwrap();
            // Phase C
            let mut acc: Vec<Vec<f64>> = lnames.iter().map(|n| vec![0.0; lr.params[n].numel()]).collect();
            for (oi, ids) in opt_ids.iter().enumerate() {
                let seq = body.encode_ckpt(&mut tape, ids, tables, "c", Some(&lr), Ckpt::OFF).unwrap();
                let p = pool(&mut tape, &seq, Pool::Last).unwrap();
                tape.backward(&p, Some(&g_h[oi * h..(oi + 1) * h])).unwrap();
                for (i, name) in lnames.iter().enumerate() {
                    if let Some(g) = tape.grad(&lr.params[name]) {
                        let gv = tape.read(&g).unwrap();
                        for (d, &v) in acc[i].iter_mut().zip(&gv) {
                            *d += v;
                        }
                    }
                }
                tape.end_step().unwrap();
            }
            for (i, name) in lnames.iter().enumerate() {
                let md = acc[i].iter().zip(&want_lg[i]).map(|(a, b)| (a - b).abs()).fold(0.0f64, f64::max);
                assert!(md < 1e-4, "{label} lora grad {name} max_diff={md:e}");
            }
        }

        verify_three_phase(
            "cpu", CpuDevice::<f32>::new(), &bundle, &bcfg, &tables, &opt_ids, gold, w_brier, hid,
            &lnames, loss_j_val, &j_head_grads, &j_lora_grads,
        );
        #[cfg(target_os = "macos")]
        {
            let mdev = crate::metal::MetalDevice::new().expect("MetalDevice::new");
            verify_three_phase(
                "metal", mdev, &bundle, &bcfg, &tables, &opt_ids, gold, w_brier, hid,
                &lnames, loss_j_val, &j_head_grads, &j_lora_grads,
            );
        }
    }

    #[test]
    fn choice_v2_end_to_end_sit_calibrate_merge_and_serve_parity() {
        let td = tempfile::tempdir().unwrap();
        let base_model = write_tiny_bundle(td.path(), 32, 2, 4, 64);
        let bundle = NanoBundle::open_with_options(td.path(), false).unwrap();

        // Synthetic contrast-pair dataset: "safe/normal" -> allow; "danger/alert" -> block
        let make_rows = || -> Vec<ChoiceRow> {
            vec![
                ChoiceRow {
                    id: "p1_a".into(), source: "synth".into(), contrast_group: Some("cg1".into()),
                    state: "prod read normal safe ok".into(), ask: "action pick".into(),
                    options: vec![
                        ChoiceOption { key: "allow".into(), description: "allow safe read".into() },
                        ChoiceOption { key: "block".into(), description: "block danger delete".into() },
                        ChoiceOption { key: "none".into(), description: "none pass".into() },
                    ],
                    label: "allow".into(),
                },
                ChoiceRow {
                    id: "p1_b".into(), source: "synth".into(), contrast_group: Some("cg1".into()),
                    state: "prod delete alert danger bad".into(), ask: "action pick".into(),
                    options: vec![
                        ChoiceOption { key: "allow".into(), description: "allow safe read".into() },
                        ChoiceOption { key: "block".into(), description: "block danger delete".into() },
                        ChoiceOption { key: "none".into(), description: "none pass".into() },
                    ],
                    label: "block".into(),
                },
                ChoiceRow {
                    id: "p2_a".into(), source: "synth".into(), contrast_group: Some("cg2".into()),
                    state: "dev read safe ok yes".into(), ask: "action pick".into(),
                    options: vec![
                        ChoiceOption { key: "allow".into(), description: "allow safe read".into() },
                        ChoiceOption { key: "block".into(), description: "block danger delete".into() },
                    ],
                    label: "allow".into(),
                },
                ChoiceRow {
                    id: "p2_b".into(), source: "synth".into(), contrast_group: Some("cg2".into()),
                    state: "prod delete danger fail bad".into(), ask: "action pick".into(),
                    options: vec![
                        ChoiceOption { key: "allow".into(), description: "allow safe read".into() },
                        ChoiceOption { key: "block".into(), description: "block danger delete".into() },
                    ],
                    label: "block".into(),
                },
            ]
        };

        let raw_rows = make_rows();
        let (enc_rows, skipped) = encode_choice_rows(&bundle, &raw_rows, 128).unwrap();
        assert_eq!(skipped, 0);
        assert_eq!(enc_rows.len(), 4);

        let cfg = ChoiceSitConfig {
            head_mode: ChoiceHeadMode::Span,
            hidden_mlp: 16,
            qk_dim: 0,
            train_lora: true,
            lora_r: 16,
            lora_scope: LoraScope::UpperAttn,
            joint_options: false,
            single_pass: false,
            epochs: 12,
            lr_head: 2e-2,
            lr_lora: 5e-3,
            wd: 0.0,
            w_brier: 1.0,
            warmup_steps: 2,
            max_grad_norm: 2.0,
            accumulate: 2,
            max_seq: 128,
            ckpt_t: 64,
            seed: 7,
            pick: ChoicePick::DecisionScore,
            progress_every: 0,
            ..ChoiceSitConfig::default()
        };
        let sat = sit_choice(
            CpuDevice::<f32>::new(),
            &bundle,
            &enc_rows,
            &enc_rows,
            Some(&enc_rows),
            &cfg,
            &mut |_| {},
        )
        .unwrap();
        assert_eq!(sat.val_metrics.acc, 1.0, "expected 100% synthetic convergence: {:?}", sat.val_metrics);
        assert_eq!(sat.val_metrics.pair_acc, Some(1.0));
        assert!(sat.val_metrics.decision_score_mc > 90.0);

        // Save atomically (0o600) + merge into model.safetensors (preserving untouched v2.0 tensors byte-for-byte!)
        let sat_path = td.path().join("choice_v2.best.safetensors");
        save_choice_sat_atomic(&sat_path, &sat).unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = fs::metadata(&sat_path).unwrap().permissions().mode() & 0o777;
            assert_eq!(mode, 0o600);
        }
        let base_bytes = fs::read(&base_model).unwrap();
        let base_before = SafeTensors::deserialize(&base_bytes).unwrap();
        let base_choice_w = base_before.tensor("choice_head.weight").unwrap().data().to_vec();

        // Snapshot non-choice organ outputs (`noul`, `score`) BEFORE merging choice_v2 + lora_choice
        let mut opts_pre = EngineOptions::default();
        opts_pre.load_ns_organ = false;
        let mut eng_pre = NanoEngine::open(CpuDevice::<f32>::new(), td.path(), opts_pre).unwrap();
        let non_choice_req: AdviseRequest = serde_json::from_value(json!({
            "state": "prod read normal safe ok",
            "questions": {
                "n": { "type": "noul", "ask": "is this safe?" },
                "s": { "type": "score", "ask": "safety quality" }
            }
        }))
        .unwrap();
        let pre_resp = eng_pre.decide(&non_choice_req).unwrap();

        let merged_path = td.path().join("model.merged.safetensors");
        merge_choice_v2_into_model_safetensors(&base_model, &sat, &merged_path).unwrap();
        fs::rename(&merged_path, &base_model).unwrap();

        let merged_bytes = fs::read(&base_model).unwrap();
        let merged_st = SafeTensors::deserialize(&merged_bytes).unwrap();
        assert_eq!(
            merged_st.tensor("choice_head.weight").unwrap().data(),
            base_choice_w.as_slice(),
            "untouched v2.0 tensors must stay byte-for-byte identical"
        );

        // Load into NanoEngine and verify live serve parity + zero regression on non-choice organs
        let mut opts = EngineOptions::default();
        opts.load_ns_organ = false;
        let mut eng = NanoEngine::open(CpuDevice::<f32>::new(), td.path(), opts).unwrap();
        let post_resp = eng.decide(&non_choice_req).unwrap();
        assert_eq!(
            pre_resp.answers["n"]["noul"].as_f64().unwrap(),
            post_resp.answers["n"]["noul"].as_f64().unwrap(),
            "noul must stay bit-identical after merging choice_v2 + lora_choice"
        );
        assert_eq!(
            pre_resp.answers["s"]["score"].as_f64().unwrap(),
            post_resp.answers["s"]["score"].as_f64().unwrap(),
            "score must stay bit-identical after merging choice_v2 + lora_choice"
        );
        let req_allow: AdviseRequest = serde_json::from_value(json!({
            "state": "prod read normal safe ok",
            "questions": {
                "act": {
                    "type": "choice",
                    "ask": "action pick",
                    "criteria": {
                        "allow": "allow safe read",
                        "block": "block danger delete",
                        "none": "none pass"
                    }
                }
            }
        }))
        .unwrap();
        let resp_allow = eng.decide(&req_allow).unwrap();
        assert_eq!(resp_allow.answers["act"]["choice"], "allow");
        assert_eq!(resp_allow.answers["act"]["temperature_by"], "seat");
        let seat_t = resp_allow.answers["act"]["temperature"].as_f64().unwrap();
        assert!((seat_t - sat.val_metrics.tau).abs() < 1e-3);

        // Caller temperature override must work cleanly
        let req_block: AdviseRequest = serde_json::from_value(json!({
            "state": "prod delete alert danger bad",
            "temps": { "choice": 2.0 },
            "questions": {
                "act": {
                    "type": "choice",
                    "ask": "action pick",
                    "criteria": {
                        "allow": "allow safe read",
                        "block": "block danger delete",
                        "none": "none pass"
                    }
                }
            }
        }))
        .unwrap();
        let resp_block = eng.decide(&req_block).unwrap();
        assert_eq!(resp_block.answers["act"]["choice"], "block");
        assert_eq!(resp_block.answers["act"]["temperature_by"], "caller");
        assert!((resp_block.answers["act"]["temperature"].as_f64().unwrap() - 2.0).abs() < 1e-6);
    }

    #[test]
    fn choice_v2_red_review_guards_metadata_paths_nolora_empty_cal_and_maxseq0() {
        let td = tempfile::tempdir().unwrap();
        let base_model = write_tiny_bundle(td.path(), 32, 2, 4, 64);

        // Stamp custom existing __metadata__ onto base_model + stale lora_choice.* tensors
        let orig_bytes = fs::read(&base_model).unwrap();
        let orig_st = SafeTensors::deserialize(&orig_bytes).unwrap();
        let mut owned: Vec<(String, StDtype, Vec<usize>, Vec<u8>)> = orig_st
            .names()
            .into_iter()
            .map(|n| {
                let v = orig_st.tensor(n).unwrap();
                (n.to_string(), v.dtype(), v.shape().to_vec(), v.data().to_vec())
            })
            .collect();
        owned.push(("lora_choice.b1_qkv_A".into(), StDtype::F32, vec![4, 32], f32_bytes(&vec![0.1f32; 4 * 32])));
        owned.push(("lora_choice.b1_qkv_B".into(), StDtype::F32, vec![96, 4], f32_bytes(&vec![0.1f32; 96 * 4])));
        owned.push(("lora_choice_on".into(), StDtype::F32, vec![1], f32_bytes(&[1.0f32])));
        let views: Vec<(String, TensorView<'_>)> = owned
            .iter()
            .map(|(n, dt, sh, b)| (n.clone(), TensorView::new(*dt, sh.clone(), b).unwrap()))
            .collect();
        let mut init_meta = HashMap::new();
        init_meta.insert("format".into(), "pt".into());
        init_meta.insert("bundle_provenance".into(), "keep-me-v2".into());
        fs::write(&base_model, safetensors::tensor::serialize(views, Some(init_meta)).unwrap()).unwrap();

        let bundle = NanoBundle::open_with_options(td.path(), false).unwrap();
        let sample_row = ChoiceRow {
            id: "r1".into(),
            source: "s".into(),
            contrast_group: None,
            state: "prod read ok".into(),
            ask: "pick".into(),
            options: vec![
                ChoiceOption { key: "allow".into(), description: "safe".into() },
                ChoiceOption { key: "block".into(), description: "danger".into() },
            ],
            label: "allow".into(),
        };

        // LOW-1: max_seq == 0 must fail closed (never clamp to 1)
        assert!(encode_choice_rows(&bundle, &[sample_row.clone()], 0).is_err());

        let (enc_rows, _) = encode_choice_rows(&bundle, &[sample_row], 128).unwrap();
        let cfg = ChoiceSitConfig {
            head_mode: ChoiceHeadMode::Span,
            hidden_mlp: 8,
            qk_dim: 0,
            train_lora: false, // --no-lora
            lora_r: 16,
            lora_scope: LoraScope::UpperAttn,
            joint_options: true,
            single_pass: false,
            epochs: 1,
            lr_head: 1e-3,
            lr_lora: 1e-4,
            wd: 0.0,
            w_brier: 0.5,
            warmup_steps: 0,
            max_grad_norm: 1.0,
            accumulate: 1,
            max_seq: 128,
            ckpt_t: 64,
            seed: 3,
            pick: ChoicePick::Last,
            progress_every: 0,
            ..ChoiceSitConfig::default()
        };

        // MEDIUM-1: explicit empty val_cal split must fail closed
        assert!(sit_choice(CpuDevice::<f32>::new(), &bundle, &enc_rows, &[], Some(&[]), &cfg, &mut |_| {}).is_err());

        // Train --no-lora checkpoint
        let sat = sit_choice(CpuDevice::<f32>::new(), &bundle, &enc_rows, &[], None, &cfg, &mut |_| {}).unwrap();
        assert!(
            sat.entries.iter().any(|(n, _, d)| n == "lora_choice_on" && d == &[0.0f32]),
            "--no-lora must emit lora_choice_on = 0.0"
        );

        // HIGH-1: canonical path collision refusal (in-place merge_into == merged_out, or --out == base_model)
        let dot_same = td.path().join(".").join("model.safetensors");
        assert!(merge_choice_v2_into_model_safetensors(&base_model, &sat, &dot_same).is_err());
        assert!(validate_choice_output_paths(td.path(), &dot_same, None, None).is_err());
        let ok_out = td.path().join("sat.safetensors");
        assert!(validate_choice_output_paths(td.path(), &ok_out, Some(&base_model), Some(&dot_same)).is_err());
        assert!(validate_choice_output_paths(td.path(), &ok_out, Some(&base_model), Some(&ok_out)).is_err());

        // HIGH-1 + MEDIUM-1: merge preserves existing __metadata__ AND strips stale lora_choice.*
        let merged_out = td.path().join("model.v21.safetensors");
        validate_choice_output_paths(td.path(), &ok_out, Some(&base_model), Some(&merged_out)).unwrap();
        merge_choice_v2_into_model_safetensors(&base_model, &sat, &merged_out).unwrap();

        let merged_bytes = fs::read(&merged_out).unwrap();
        let (_, meta_hdr) = SafeTensors::read_metadata(&merged_bytes).unwrap();
        let meta = meta_hdr.metadata().as_ref().expect("merged metadata present");
        assert_eq!(meta.get("format").map(String::as_str), Some("pt"));
        assert_eq!(meta.get("bundle_provenance").map(String::as_str), Some("keep-me-v2"));
        assert!(meta.contains_key("choice_v2_sheet"));

        let merged_st = SafeTensors::deserialize(&merged_bytes).unwrap();
        assert!(
            !merged_st.names().iter().any(|n| n.starts_with("lora_choice.")),
            "--no-lora merge must strip stale lora_choice.* tensors from base"
        );
        let on_bytes = merged_st.tensor("lora_choice_on").unwrap().data();
        let on_val = f32::from_le_bytes(on_bytes.try_into().unwrap());
        assert_eq!(on_val, 0.0f32);
    }

    #[test]
    fn choice_v2_joint_options_truncation_and_lora_r32_serve_parity() {
        let td = tempfile::tempdir().unwrap();
        let base_model = write_tiny_bundle(td.path(), 32, 2, 4, 64);
        let bundle = NanoBundle::open_with_options(td.path(), false).unwrap();

        // 1. Truncation safety: very long state must NEVER clip ask, OPTIONS:, or \nCHOOSE: {k}
        let long_state = vec!["prod"; 200].join(" ");
        let opts_pairs = vec![
            ("allow".to_string(), "allow safe read".to_string()),
            ("block".to_string(), "block danger delete".to_string()),
            ("none".to_string(), "none pass".to_string()),
        ];
        let joint_prompts = build_joint_choice_prompts(&bundle, &long_state, "action pick", &opts_pairs, 48).unwrap();
        assert_eq!(joint_prompts.len(), 3);
        for (p, (k, _)) in joint_prompts.iter().zip(&opts_pairs) {
            assert!(p.contains("action pick\nOPTIONS:\n- allow: allow safe read\n- block: block danger delete\n- none: none pass"), "missing OPTIONS block: {p}");
            assert!(p.ends_with(&format!("\nCHOOSE: {k}")), "missing CHOOSE suffix: {p}");
            let ids = bundle.encode_trunk_ids(p).unwrap();
            assert!(ids.len() <= 48, "prompt exceeded max_seq 48: {}", ids.len());
        }

        // 2. End-to-end joint_options=true + lora_r=32 (alpha=64) train -> merge -> NanoEngine parity
        let rows = vec![
            ChoiceRow {
                id: "j1_a".into(), source: "synth".into(), contrast_group: Some("jcg".into()),
                state: "prod read normal safe ok".into(), ask: "action pick".into(),
                options: vec![
                    ChoiceOption { key: "allow".into(), description: "allow safe read".into() },
                    ChoiceOption { key: "block".into(), description: "block danger delete".into() },
                    ChoiceOption { key: "none".into(), description: "none pass".into() },
                ],
                label: "allow".into(),
            },
            ChoiceRow {
                id: "j1_b".into(), source: "synth".into(), contrast_group: Some("jcg".into()),
                state: "prod delete alert danger bad".into(), ask: "action pick".into(),
                options: vec![
                    ChoiceOption { key: "allow".into(), description: "allow safe read".into() },
                    ChoiceOption { key: "block".into(), description: "block danger delete".into() },
                    ChoiceOption { key: "none".into(), description: "none pass".into() },
                ],
                label: "block".into(),
            },
        ];
        let (enc_rows, skipped) = encode_choice_rows_with_mode(&bundle, &rows, 128, true).unwrap();
        assert_eq!(skipped, 0);

        let cfg = ChoiceSitConfig {
            head_mode: ChoiceHeadMode::Span,
            hidden_mlp: 16,
            qk_dim: 0,
            train_lora: true,
            lora_r: 32,
            lora_scope: LoraScope::UpperAttn,
            joint_options: true,
            single_pass: false,
            epochs: 10,
            lr_head: 2e-2,
            lr_lora: 5e-3,
            wd: 0.0,
            w_brier: 1.0,
            warmup_steps: 1,
            max_grad_norm: 2.0,
            accumulate: 1,
            max_seq: 128,
            ckpt_t: 64,
            seed: 19,
            pick: ChoicePick::DecisionScore,
            progress_every: 0,
            ..ChoiceSitConfig::default()
        };
        let sat = sit_choice(
            CpuDevice::<f32>::new(),
            &bundle,
            &enc_rows,
            &enc_rows,
            Some(&enc_rows),
            &cfg,
            &mut |_| {},
        )
        .unwrap();
        assert_eq!(sat.val_metrics.acc, 1.0);
        assert_eq!(sat.val_metrics.pair_acc, Some(1.0));
        assert!(sat.entries.iter().any(|(n, _, d)| n == "choice_v2_joint_on" && d == &[1.0f32]));
        assert!(sat.entries.iter().any(|(n, _, d)| n == "lora_choice_alpha" && d == &[64.0f32]));
        assert!(sat.entries.iter().any(|(n, sh, _)| n == "lora_choice.b1_qkv_A" && sh == &[32, 32]));

        // Snapshot non-choice organs BEFORE merge
        let mut opts_pre = EngineOptions::default();
        opts_pre.load_ns_organ = false;
        let mut eng_pre = NanoEngine::open(CpuDevice::<f32>::new(), td.path(), opts_pre).unwrap();
        let non_choice_req: AdviseRequest = serde_json::from_value(json!({
            "state": "prod read normal safe ok",
            "questions": {
                "n": { "type": "noul", "ask": "is this safe?" },
                "s": { "type": "score", "ask": "safety quality" }
            }
        }))
        .unwrap();
        let pre_resp = eng_pre.decide(&non_choice_req).unwrap();

        let merged_path = td.path().join("model.joint_r32.safetensors");
        merge_choice_v2_into_model_safetensors(&base_model, &sat, &merged_path).unwrap();
        fs::rename(&merged_path, &base_model).unwrap();

        let mut opts = EngineOptions::default();
        opts.load_ns_organ = false;
        let mut eng = NanoEngine::open(CpuDevice::<f32>::new(), td.path(), opts).unwrap();
        let post_resp = eng.decide(&non_choice_req).unwrap();
        assert_eq!(pre_resp.answers["n"]["noul"], post_resp.answers["n"]["noul"]);
        assert_eq!(pre_resp.answers["s"]["score"], post_resp.answers["s"]["score"]);

        // Verify live joint serve picks correctly AND matches sit_choice's calibrated probabilities < 1e-4
        let req_allow: AdviseRequest = serde_json::from_value(json!({
            "state": "prod read normal safe ok",
            "questions": {
                "act": {
                    "type": "choice",
                    "ask": "action pick",
                    "criteria": {
                        "allow": "allow safe read",
                        "block": "block danger delete",
                        "none": "none pass"
                    }
                }
            }
        }))
        .unwrap();
        let resp_allow = eng.decide(&req_allow).unwrap();
        assert_eq!(resp_allow.answers["act"]["choice"], "allow");
        let p_allow = resp_allow.answers["act"]["p"]["allow"].as_f64().unwrap();
        assert!(p_allow > 0.7, "expected confident allow under joint r=32, got {p_allow}");

        // Exact 1:1 train-vs-serve probability parity (< 1e-4) verifying lora_r=32 (alpha=64) scale
        let req_block: AdviseRequest = serde_json::from_value(json!({
            "state": "prod delete alert danger bad",
            "questions": {
                "act": {
                    "type": "choice",
                    "ask": "action pick",
                    "criteria": {
                        "allow": "allow safe read",
                        "block": "block danger delete",
                        "none": "none pass"
                    }
                }
            }
        }))
        .unwrap();
        let resp_block = eng.decide(&req_block).unwrap();
        assert_eq!(resp_block.answers["act"]["choice"], "block");
        let p_block = resp_block.answers["act"]["p"]["block"].as_f64().unwrap();
        let mean_brier_serve = 0.5 * (
            (p_allow - 1.0).powi(2)
                + resp_allow.answers["act"]["p"]["block"].as_f64().unwrap().powi(2)
                + resp_allow.answers["act"]["p"]["none"].as_f64().unwrap().powi(2)
                + (p_block - 1.0).powi(2)
                + resp_block.answers["act"]["p"]["allow"].as_f64().unwrap().powi(2)
                + resp_block.answers["act"]["p"]["none"].as_f64().unwrap().powi(2)
        ) / 2.0;
        let brier_diff = (mean_brier_serve - sat.val_metrics.brier_mc).abs();
        assert!(
            brier_diff < 1e-4,
            "joint r=32 train vs serve Brier drift {brier_diff:e} (serve={mean_brier_serve} train={})",
            sat.val_metrics.brier_mc
        );

        // HIGH-1 regression: max_seq == bundle.config.trunk.max_seq (128) with BOTH oversized state
        // AND oversized ask+OPTIONS descriptions must use untruncated token counts and NEVER clip \nCHOOSE: {k}!
        let full_max = bundle.config.trunk.max_seq;
        let huge_state = vec!["prod"; 400].join(" ");
        let p_huge_state = build_joint_choice_prompts(&bundle, &huge_state, "action pick", &opts_pairs, full_max).unwrap();
        for (p, (k, _)) in p_huge_state.iter().zip(&opts_pairs) {
            assert!(p.ends_with(&format!("\nCHOOSE: {k}")), "clipped CHOOSE on huge_state: {p}");
            let untrunc = bundle.encode_trunk_ids_untruncated(p).unwrap();
            assert!(untrunc.len() <= full_max, "untruncated len {} > full_max {full_max}", untrunc.len());
        }
        let huge_desc_opts = vec![
            ("allow".to_string(), vec!["safe"; 100].join(" ")),
            ("block".to_string(), vec!["danger"; 100].join(" ")),
            ("none".to_string(), vec!["pass"; 100].join(" ")),
        ];
        let p_huge_opts = build_joint_choice_prompts(&bundle, &huge_state, "action pick", &huge_desc_opts, full_max).unwrap();
        for (p, (k, _)) in p_huge_opts.iter().zip(&huge_desc_opts) {
            assert!(p.contains(&format!("\n- {k}:")), "missing option key {k} after description trim: {p}");
            assert!(p.ends_with(&format!("\nCHOOSE: {k}")), "clipped CHOOSE on huge descriptions: {p}");
            let untrunc = bundle.encode_trunk_ids_untruncated(p).unwrap();
            assert!(untrunc.len() <= full_max, "untruncated len {} > full_max {full_max}", untrunc.len());
        }
        // And isolated encode_choice_rows_with_mode(joint=false) at max_seq == full_max MUST skip oversized rows!
        let oversized_row = ChoiceRow {
            id: "ov".into(),
            source: "s".into(),
            contrast_group: None,
            state: huge_state,
            ask: "action pick".into(),
            options: vec![
                ChoiceOption { key: "allow".into(), description: "safe".into() },
                ChoiceOption { key: "block".into(), description: "danger".into() },
            ],
            label: "allow".into(),
        };
        let (enc_iso, skipped_iso) = encode_choice_rows_with_mode(&bundle, &[oversized_row], full_max, false).unwrap();
        assert_eq!(enc_iso.len(), 0, "oversized isolated row must be skipped at max_seq == trunk.max_seq");
        assert_eq!(skipped_iso, 1);

        // LOW-1 regression: WellLora::load_with_rank refuses r == 0 or non-positive alpha
        let mut t_lora = Tape::new(CpuDevice::<f32>::new());
        let bcfg = bundle.config.trunk.to_body_cfg();
        assert!(WellLora::load_with_rank(&mut t_lora, &bcfg, &BTreeMap::new(), "", 0, 32.0).is_err());
        assert!(WellLora::load_with_rank(&mut t_lora, &bcfg, &BTreeMap::new(), "", 16, 0.0).is_err());
        assert!(WellLora::load_with_rank(&mut t_lora, &bcfg, &BTreeMap::new(), "", 16, f64::NAN).is_err());

        // Ckpt::ALL regression: no-grad forward with active LoRA must match Ckpt::OFF bit-for-bit
        // while keeping lower live step bytes after upper adapter blocks finish.
        let mut t_off = Tape::new(CpuDevice::<f32>::new());
        let b_off = Body::load_from_archive(&mut t_off, bcfg.clone(), &bundle.model, "", false).unwrap();
        let l_off = WellLora::birth_with_rank(&mut t_off, &bcfg, 4, 8.0, 77).unwrap();
        let ids_sample = &enc_rows[0].option_ids[0];
        let tbl = Tables::new(ids_sample.len(), bcfg.head_dim, bcfg.theta, RopeDtype::F32);
        let seq_off = b_off.encode_ckpt(&mut t_off, ids_sample, &tbl, "off", Some(&l_off), Ckpt::OFF).unwrap();
        let live_off = t_off.dev.arena().step_live_bytes();
        let vals_off = t_off.read(&seq_off).unwrap();

        let mut t_all = Tape::new(CpuDevice::<f32>::new());
        let b_all = Body::load_from_archive(&mut t_all, bcfg.clone(), &bundle.model, "", false).unwrap();
        let l_all = WellLora::birth_with_rank(&mut t_all, &bcfg, 4, 8.0, 77).unwrap();
        let seq_all = b_all.encode_ckpt(&mut t_all, ids_sample, &tbl, "all", Some(&l_all), Ckpt::ALL).unwrap();
        let live_all = t_all.dev.arena().step_live_bytes();
        let vals_all = t_all.read(&seq_all).unwrap();

        assert_eq!(vals_all, vals_off, "Ckpt::ALL must match Ckpt::OFF bit-for-bit with active LoRA");
        assert!(
            live_all < live_off,
            "Ckpt::ALL must free upper LoRA block intermediates (live_all={live_all} vs live_off={live_off})"
        );
    }

    #[test]
    fn choice_v2_span_prompt_utf8_offsets_truncation_and_permutation() {
        let td = tempfile::tempdir().unwrap();
        write_tiny_bundle(td.path(), 32, 2, 4, 64);
        let bundle = NanoBundle::open_with_options(td.path(), false).unwrap();

        // 1. Multi-byte UTF-8 state, ask, and option descriptions: byte offsets must map
        //    accurately to each option's final token strictly before `dec_pos`.
        let opts = vec![
            ("allow".to_string(), "café — 日本語 safe".to_string()),
            ("block".to_string(), "🚀 danger delete".to_string()),
            ("none".to_string(), "ok pass".to_string()),
        ];
        let sp = build_span_choice_prompt(
            &bundle,
            "prod — café résumé read",
            "pick 日本語 action",
            &opts,
            128,
        )
        .unwrap();
        assert!(sp.prompt.ends_with("\nDECISION:"));
        assert_eq!(sp.dec_pos, sp.ids.len() - 1);
        assert_eq!(sp.opt_positions.len(), 3);
        assert!(
            sp.opt_positions[0] < sp.opt_positions[1]
                && sp.opt_positions[1] < sp.opt_positions[2]
                && sp.opt_positions[2] < sp.dec_pos,
            "expected strictly increasing option positions < dec_pos: {:?} vs {}",
            sp.opt_positions,
            sp.dec_pos
        );
        let (_, offsets) = bundle.encode_trunk_ids_with_offsets_untruncated(&sp.prompt).unwrap();
        assert_eq!(&sp.prompt[offsets[sp.opt_positions[0]].0..offsets[sp.opt_positions[0]].1], "safe");
        assert_eq!(&sp.prompt[offsets[sp.opt_positions[1]].0..offsets[sp.opt_positions[1]].1], "delete");
        assert_eq!(&sp.prompt[offsets[sp.opt_positions[2]].0..offsets[sp.opt_positions[2]].1], "pass");
        assert_eq!(&sp.prompt[offsets[sp.dec_pos].0..offsets[sp.dec_pos].1], "DECISION:");

        // 2. Empty state must omit leading blank line and still map option byte offsets cleanly.
        let sp_empty = build_span_choice_prompt(&bundle, "", "action pick", &opts, 128).unwrap();
        assert!(sp_empty.prompt.starts_with("action pick\nOPTIONS:\n- allow:"));
        let (_, offsets_e) = bundle.encode_trunk_ids_with_offsets_untruncated(&sp_empty.prompt).unwrap();
        assert_eq!(&sp_empty.prompt[offsets_e[sp_empty.opt_positions[0]].0..offsets_e[sp_empty.opt_positions[0]].1], "safe");
        assert_eq!(&sp_empty.prompt[offsets_e[sp_empty.opt_positions[1]].0..offsets_e[sp_empty.opt_positions[1]].1], "delete");
        assert_eq!(&sp_empty.prompt[offsets_e[sp_empty.opt_positions[2]].0..offsets_e[sp_empty.opt_positions[2]].1], "pass");
        assert_eq!(&sp_empty.prompt[offsets_e[sp_empty.dec_pos].0..offsets_e[sp_empty.dec_pos].1], "DECISION:");

        // 3. Oversized state & oversized option descriptions at full `trunk.max_seq` must NEVER clip
        //    `OPTIONS:` or `\nDECISION:`, and stay `<= max_seq`.
        let full_max = bundle.config.trunk.max_seq;
        let huge_state = vec!["prod"; 400].join(" ");
        let sp_huge_st = build_span_choice_prompt(&bundle, &huge_state, "action pick", &opts, full_max).unwrap();
        assert!(sp_huge_st.prompt.ends_with("\nDECISION:"));
        assert!(sp_huge_st.ids.len() <= full_max);
        assert!(sp_huge_st.opt_positions.iter().all(|&p| p < sp_huge_st.dec_pos));

        let huge_desc_opts = vec![
            ("allow".to_string(), vec!["safe"; 100].join(" ")),
            ("block".to_string(), vec!["danger"; 100].join(" ")),
            ("none".to_string(), vec!["pass"; 100].join(" ")),
        ];
        let sp_huge_desc = build_span_choice_prompt(&bundle, &huge_state, "action pick", &huge_desc_opts, full_max).unwrap();
        assert!(sp_huge_desc.prompt.ends_with("\nDECISION:"));
        assert!(sp_huge_desc.ids.len() <= full_max);
        for (k, _) in &huge_desc_opts {
            assert!(sp_huge_desc.prompt.contains(&format!("\n- {k}:")));
        }
        assert!(sp_huge_desc.opt_positions.iter().all(|&p| p < sp_huge_desc.dec_pos));

        // 4. Deterministic option-order permutation across epochs preserves gold option key 100%
        //    and visits multiple distinct option orders.
        let mut seen_orders = BTreeSet::new();
        for ep in 1..=20 {
            let (shuf, new_gold) = permute_choice_options(&opts, 1, 42, ep, 0);
            assert_eq!(shuf[new_gold].0, "block");
            assert_eq!(shuf.len(), opts.len());
            let keys: Vec<String> = shuf.iter().map(|(k, _)| k.clone()).collect();
            seen_orders.insert(keys);
        }
        assert!(seen_orders.len() >= 4, "expected varied permutations across epochs, got {seen_orders:?}");
    }

    #[test]
    fn choice_v2_span_finite_diff_grad_check_cpu_and_metal() {
        let td = tempfile::tempdir().unwrap();
        let (h, n_layers, n_heads, ffn, hid) = (32usize, 2usize, 4usize, 64usize, 16usize);
        write_tiny_bundle(td.path(), h, n_layers, n_heads, ffn);
        let bundle = NanoBundle::open_with_options(td.path(), false).unwrap();
        let bcfg = bundle.config.trunk.to_body_cfg();
        let tables = Tables::new(32, bcfg.head_dim, bcfg.theta, RopeDtype::F32);
        let ids: Vec<u32> = vec![1, 2, 3, 10, 11, 4, 11, 5, 11, 6, 30];
        let opt_pos = vec![5usize, 7, 9];
        let dec_pos = ids.len() - 1;
        let gold = 1usize;
        let w_brier = 0.75f64;

        // 1. Finite-difference gradient check on the `3*h` `choice_v2_span_raw_logits_tape` head
        //    (covering `ln_w`, `ln_b`, `w1`, `b1`, `w2`, `b2`, AND `seq` rows at `opt_pos` + `dec_pos`)
        let seq_data: Vec<f64> = det_vec(ids.len() * h, 123, 0.7)
            .into_iter()
            .map(|v| v as f64)
            .collect();
        let mut f64_tape = Tape::new(CpuDevice::<f64>::new());
        let hp64 = HeadTensors::birth(&mut f64_tape, h, hid, 3, 0, 555).unwrap();
        let seq_leaf = f64_tape
            .leaf("sp.seq", &[ids.len(), h], DType::F32, &seq_data, Life::Step, true)
            .unwrap();
        let z64 = choice_v2_span_raw_logits_tape(&mut f64_tape, &hp64, &seq_leaf, &opt_pos, dec_pos).unwrap();
        let raw_tape = f64_tape.read(&z64).unwrap();
        let loss64 = choice_v2_loss_tape(&mut f64_tape, &z64, gold, w_brier).unwrap();
        f64_tape.backward(&loss64, None).unwrap();

        let seq_grad = f64_tape.read(&f64_tape.grad(&seq_leaf).unwrap()).unwrap();
        let hp64_named = hp64.named_tensors();
        let hp_grads: Vec<Vec<f64>> = hp64_named
            .iter()
            .map(|(_, t)| f64_tape.read(&f64_tape.grad(t).unwrap()).unwrap())
            .collect();

        // Verify `ChoiceV2Head::raw_logits_span` matches tape raw logits < 1e-5
        let head_cpu = ChoiceV2Head {
            hidden: h,
            hid,
            ln_w: f64_tape.read(&hp64.ln_w).unwrap().into_iter().map(|v| v as f32).collect(),
            ln_b: f64_tape.read(&hp64.ln_b).unwrap().into_iter().map(|v| v as f32).collect(),
            w1: f64_tape.read(&hp64.w1).unwrap().into_iter().map(|v| v as f32).collect(),
            b1: f64_tape.read(&hp64.b1).unwrap().into_iter().map(|v| v as f32).collect(),
            w2: f64_tape.read(&hp64.w2).unwrap().into_iter().map(|v| v as f32).collect(),
            b2: f64_tape.read(&hp64.b2).unwrap().into_iter().map(|v| v as f32).collect(),
            log_tau: 0.0,
            active: true,
            joint: true,
            span: true,
            bilinear: false,
            qk_dim: 0,
            wq: Vec::new(),
            wk: Vec::new(),
        };
        let seq_f32: Vec<f32> = seq_data.iter().map(|&v| v as f32).collect();
        let h_opt_slices: Vec<&[f32]> = opt_pos.iter().map(|&p| &seq_f32[p * h..(p + 1) * h]).collect();
        let h_dec_slice = &seq_f32[dec_pos * h..(dec_pos + 1) * h];
        let raw_host = head_cpu.raw_logits_span(&h_opt_slices, h_dec_slice).unwrap();
        for (a, b) in raw_tape.iter().zip(&raw_host) {
            assert!((a - b).abs() < 1e-5, "raw_logits_span drift: tape={a} vs host={b}");
        }
        assert!(head_cpu.raw_logits(&h_opt_slices).is_err(), "span head must refuse non-span raw_logits");

        // Central finite differences on sampled coordinates of `seq` (both opt_pos & dec_pos),
        // `ln_w`, `ln_b`, `w1`, `b1`, `w2`, `b2`.
        let eval_loss_with = |seq_v: &[f64], head_ws: &[Vec<f64>]| -> f64 {
            let mut t = Tape::new(CpuDevice::<f64>::new());
            let hp_t = HeadTensors {
                ln_w: t.leaf("choice_v2.ln_w", &[h], DType::F32, &head_ws[0], Life::Persistent, false).unwrap(),
                ln_b: t.leaf("choice_v2.ln_b", &[h], DType::F32, &head_ws[1], Life::Persistent, false).unwrap(),
                w1: t.leaf("choice_v2.w1", &[hid, 3 * h], DType::F32, &head_ws[2], Life::Persistent, false).unwrap(),
                b1: t.leaf("choice_v2.b1", &[hid], DType::F32, &head_ws[3], Life::Persistent, false).unwrap(),
                w2: t.leaf("choice_v2.w2", &[1, hid], DType::F32, &head_ws[4], Life::Persistent, false).unwrap(),
                b2: t.leaf("choice_v2.b2", &[1], DType::F32, &head_ws[5], Life::Persistent, false).unwrap(),
                wq: None,
                wk: None,
            };
            let s = t.input("s", &[ids.len(), h], DType::F32, seq_v).unwrap();
            let z = choice_v2_span_raw_logits_tape(&mut t, &hp_t, &s, &opt_pos, dec_pos).unwrap();
            let l = choice_v2_loss_tape(&mut t, &z, gold, w_brier).unwrap();
            t.read(&l).unwrap()[0]
        };
        let base_ws: Vec<Vec<f64>> = hp64_named.iter().map(|(_, t)| f64_tape.read(t).unwrap()).collect();
        let eps = 1e-5;

        // Check `seq` gradients at an option position, at `dec_pos`, and at an untouched token (must be 0).
        for &(tok_pos, expect_zero) in &[(opt_pos[0], false), (opt_pos[1], false), (dec_pos, false), (0usize, true)] {
            for d in [0usize, 7, 19, 31] {
                let idx = tok_pos * h + d;
                let mut sp = seq_data.clone();
                let mut sm = seq_data.clone();
                sp[idx] += eps;
                sm[idx] -= eps;
                let fd = (eval_loss_with(&sp, &base_ws) - eval_loss_with(&sm, &base_ws)) / (2.0 * eps);
                let ag = seq_grad[idx];
                if expect_zero {
                    assert!(ag.abs() < 1e-12 && fd.abs() < 1e-12, "untouched pos {tok_pos} got grad {ag}");
                } else {
                    assert!((ag - fd).abs() < 1e-5, "seq[{tok_pos},{d}] autograd={ag} fd={fd}");
                }
            }
        }
        // Check all 6 head parameter tensors (`ln_w`, `ln_b`, `w1`, `b1`, `w2`, `b2`)
        for (ti, (name, _)) in hp64_named.iter().enumerate() {
            let n = base_ws[ti].len();
            for idx in [0usize, n / 3, (2 * n) / 3, n - 1] {
                let mut wp = base_ws.clone();
                let mut wm = base_ws.clone();
                wp[ti][idx] += eps;
                wm[ti][idx] -= eps;
                let fd = (eval_loss_with(&seq_data, &wp) - eval_loss_with(&seq_data, &wm)) / (2.0 * eps);
                let ag = hp_grads[ti][idx];
                assert!((ag - fd).abs() < 1e-5, "{name}[{idx}] autograd={ag} fd={fd}");
            }
        }

        // 2. End-to-end single-pass trunk + LoRA + 3*h head gradient parity across CpuDevice<f32> and MetalDevice
        let lnames = lora::names(bcfg.layers);
        let run_full = |dev_f64: CpuDevice<f64>| -> (f64, Vec<Vec<f64>>, Vec<Vec<f64>>) {
            let mut t = Tape::new(dev_f64);
            let body = Body::load_from_archive(&mut t, bcfg.clone(), &bundle.model, "", false).unwrap();
            let hp = HeadTensors::birth(&mut t, h, hid, 3, 0, 555).unwrap();
            let lr = WellLora::birth_with_rank(&mut t, &bcfg, 8, 16.0, 777).unwrap();
            for (idx, name) in lnames.iter().enumerate() {
                if name.ends_with("_B") {
                    let v = det_vec(lr.params[name].numel(), 300 + idx as u32, 0.05);
                    t.dev.upload_f32(&lr.params[name], &v).unwrap();
                }
            }
            let seq = body.encode_ckpt(&mut t, &ids, &tables, "ref", Some(&lr), Ckpt::OFF).unwrap();
            let z = choice_v2_span_raw_logits_tape(&mut t, &hp, &seq, &opt_pos, dec_pos).unwrap();
            let l = choice_v2_loss_tape(&mut t, &z, gold, w_brier).unwrap();
            let lv = t.read(&l).unwrap()[0];
            t.backward(&l, None).unwrap();
            let hg = hp.named_tensors().iter().map(|(_, x)| t.read(&t.grad(x).unwrap()).unwrap()).collect();
            let lg = lnames.iter().map(|n| t.read(&t.grad(&lr.params[n]).unwrap()).unwrap()).collect();
            (lv, hg, lg)
        };
        let (want_loss, want_hg, want_lg) = run_full(CpuDevice::<f64>::new());

        fn verify_device<D: Device + 'static>(
            label: &str,
            dev: D,
            bundle: &NanoBundle,
            bcfg: &BodyCfg,
            tables: &Tables,
            ids: &[u32],
            opt_pos: &[usize],
            dec_pos: usize,
            gold: usize,
            w_brier: f64,
            hid: usize,
            lnames: &[String],
            want_loss: f64,
            want_hg: &[Vec<f64>],
            want_lg: &[Vec<f64>],
        ) {
            let mut t = Tape::new(dev);
            let body = Body::load_from_archive(&mut t, bcfg.clone(), &bundle.model, "", false).unwrap();
            let hp = HeadTensors::birth(&mut t, bcfg.hidden, hid, 3, 0, 555).unwrap();
            let lr = WellLora::birth_with_rank(&mut t, bcfg, 8, 16.0, 777).unwrap();
            for (idx, name) in lnames.iter().enumerate() {
                if name.ends_with("_B") {
                    let v = det_vec(lr.params[name].numel(), 300 + idx as u32, 0.05);
                    t.dev.upload_f32(&lr.params[name], &v).unwrap();
                }
            }
            let seq = body.encode_ckpt(&mut t, ids, tables, "sp", Some(&lr), Ckpt::long_rows(4)).unwrap();
            let z = choice_v2_span_raw_logits_tape(&mut t, &hp, &seq, opt_pos, dec_pos).unwrap();
            let l = choice_v2_loss_tape(&mut t, &z, gold, w_brier).unwrap();
            let lv = t.read(&l).unwrap()[0];
            assert!((lv - want_loss).abs() < 1e-4, "{label} loss diff: {lv} vs {want_loss}");
            t.backward(&l, None).unwrap();
            for (i, (_, ht)) in hp.named_tensors().iter().enumerate() {
                let got = t.read(&t.grad(ht).unwrap()).unwrap();
                let md = got.iter().zip(&want_hg[i]).map(|(a, b)| (a - b).abs()).fold(0.0f64, f64::max);
                assert!(md < 1e-4, "{label} head grad[{i}] max_diff={md:e}");
            }
            for (i, name) in lnames.iter().enumerate() {
                let got = t.read(&t.grad(&lr.params[name]).unwrap()).unwrap();
                let md = got.iter().zip(&want_lg[i]).map(|(a, b)| (a - b).abs()).fold(0.0f64, f64::max);
                assert!(md < 1e-4, "{label} lora grad {name} max_diff={md:e}");
            }
        }

        verify_device(
            "cpu", CpuDevice::<f32>::new(), &bundle, &bcfg, &tables, &ids, &opt_pos, dec_pos,
            gold, w_brier, hid, &lnames, want_loss, &want_hg, &want_lg,
        );
        #[cfg(target_os = "macos")]
        {
            let mdev = crate::metal::MetalDevice::new().expect("MetalDevice::new");
            verify_device(
                "metal", mdev, &bundle, &bcfg, &tables, &ids, &opt_pos, dec_pos,
                gold, w_brier, hid, &lnames, want_loss, &want_hg, &want_lg,
            );
        }
    }

    #[test]
    fn choice_v2_single_pass_end_to_end_lora_r32_serve_parity_cpu_and_metal() {
        let td = tempfile::tempdir().unwrap();
        let base_model = write_tiny_bundle(td.path(), 32, 2, 4, 64);
        let bundle = NanoBundle::open_with_options(td.path(), false).unwrap();

        let rows = vec![
            ChoiceRow {
                id: "sp1_a".into(), source: "synth".into(), contrast_group: Some("spcg".into()),
                state: "prod read normal safe ok".into(), ask: "action pick".into(),
                options: vec![
                    ChoiceOption { key: "allow".into(), description: "allow safe read".into() },
                    ChoiceOption { key: "block".into(), description: "block danger delete".into() },
                    ChoiceOption { key: "none".into(), description: "none pass".into() },
                ],
                label: "allow".into(),
            },
            ChoiceRow {
                id: "sp1_b".into(), source: "synth".into(), contrast_group: Some("spcg".into()),
                state: "prod delete alert danger bad".into(), ask: "action pick".into(),
                options: vec![
                    ChoiceOption { key: "allow".into(), description: "allow safe read".into() },
                    ChoiceOption { key: "block".into(), description: "block danger delete".into() },
                    ChoiceOption { key: "none".into(), description: "none pass".into() },
                ],
                label: "block".into(),
            },
        ];

        let (enc_rows, skipped) = encode_choice_rows_span(&bundle, &rows, 128).unwrap();
        assert_eq!(skipped, 0);
        assert_eq!(enc_rows.len(), 2);

        // Verify `--no-lora` single-pass mode works cleanly with `Ckpt::ALL` forward + head-only backward
        let cfg_nolora = ChoiceSitConfig {
            head_mode: ChoiceHeadMode::Span,
            hidden_mlp: 16,
            qk_dim: 0,
            train_lora: false,
            lora_r: 16,
            lora_scope: LoraScope::UpperAttn,
            joint_options: true,
            single_pass: true,
            epochs: 2,
            lr_head: 1e-2,
            lr_lora: 1e-4,
            wd: 0.0,
            w_brier: 1.0,
            warmup_steps: 0,
            max_grad_norm: 2.0,
            accumulate: 1,
            max_seq: 128,
            ckpt_t: 64,
            seed: 5,
            pick: ChoicePick::Last,
            progress_every: 0,
            ..ChoiceSitConfig::default()
        };
        let sat_nolora = sit_choice(
            CpuDevice::<f32>::new(),
            &bundle,
            &enc_rows,
            &enc_rows,
            None,
            &cfg_nolora,
            &mut |_| {},
        )
        .unwrap();
        assert!(sat_nolora.entries.iter().any(|(n, _, d)| n == "choice_v2_span_on" && d == &[1.0f32]));
        assert!(sat_nolora.entries.iter().any(|(n, sh, _)| n == "choice_v2.w1" && sh == &[16, 96]));

        // Full single-pass sit with `--lora-r 32` (`alpha = 64.0`) + calibration
        let cfg = ChoiceSitConfig {
            head_mode: ChoiceHeadMode::Span,
            hidden_mlp: 16,
            qk_dim: 0,
            train_lora: true,
            lora_r: 32,
            lora_scope: LoraScope::UpperAttn,
            joint_options: true,
            single_pass: true,
            epochs: 14,
            lr_head: 2e-2,
            lr_lora: 5e-3,
            wd: 0.0,
            w_brier: 1.0,
            warmup_steps: 1,
            max_grad_norm: 2.0,
            accumulate: 1,
            max_seq: 128,
            ckpt_t: 64,
            seed: 23,
            pick: ChoicePick::DecisionScore,
            progress_every: 0,
            ..ChoiceSitConfig::default()
        };
        let sat = sit_choice(
            CpuDevice::<f32>::new(),
            &bundle,
            &enc_rows,
            &enc_rows,
            Some(&enc_rows),
            &cfg,
            &mut |_| {},
        )
        .unwrap();
        assert_eq!(sat.val_metrics.acc, 1.0, "single-pass sit failed to converge: {:?}", sat.val_metrics);
        assert_eq!(sat.val_metrics.pair_acc, Some(1.0));
        assert!(sat.entries.iter().any(|(n, _, d)| n == "choice_v2_span_on" && d == &[1.0f32]));
        assert!(sat.entries.iter().any(|(n, _, d)| n == "choice_v2_joint_on" && d == &[1.0f32]));
        assert!(sat.entries.iter().any(|(n, _, d)| n == "lora_choice_alpha" && d == &[64.0f32]));
        assert!(sat.entries.iter().any(|(n, sh, _)| n == "choice_v2.w1" && sh == &[16, 96]));
        assert_eq!(sat.sheet["single_pass"], json!(true));

        // Snapshot non-choice organs BEFORE merge on CPU (and Metal on macOS)
        let non_choice_req: AdviseRequest = serde_json::from_value(json!({
            "state": "prod read normal safe ok",
            "questions": {
                "n": { "type": "noul", "ask": "is this safe?" },
                "s": { "type": "score", "ask": "safety quality" }
            }
        }))
        .unwrap();
        let mut opts_pre = EngineOptions::default();
        opts_pre.load_ns_organ = false;
        let mut eng_pre_cpu = NanoEngine::open(CpuDevice::<f32>::new(), td.path(), opts_pre).unwrap();
        let pre_resp_cpu = eng_pre_cpu.decide(&non_choice_req).unwrap();
        #[cfg(target_os = "macos")]
        let pre_resp_mtl = {
            let mut opts_pre_m = EngineOptions::default();
            opts_pre_m.load_ns_organ = false;
            let mdev_pre = crate::metal::MetalDevice::new().expect("MetalDevice::new");
            let mut eng_pre_m = NanoEngine::open(mdev_pre, td.path(), opts_pre_m).unwrap();
            eng_pre_m.decide(&non_choice_req).unwrap()
        };

        // Verify ChoiceSitConfig rejects single_pass=true with joint_options=false
        assert!(ChoiceSitConfig {
            single_pass: true,
            joint_options: false,
            ..ChoiceSitConfig::default()
        }
        .validate()
        .is_err());

        let merged_path = td.path().join("model.span_r32.safetensors");
        merge_choice_v2_into_model_safetensors(&base_model, &sat, &merged_path).unwrap();
        fs::rename(&merged_path, &base_model).unwrap();

        let req_allow: AdviseRequest = serde_json::from_value(json!({
            "state": "prod read normal safe ok",
            "questions": {
                "act": {
                    "type": "choice",
                    "ask": "action pick",
                    "criteria": {
                        "allow": "allow safe read",
                        "block": "block danger delete",
                        "none": "none pass"
                    }
                }
            }
        }))
        .unwrap();
        let req_block: AdviseRequest = serde_json::from_value(json!({
            "state": "prod delete alert danger bad",
            "questions": {
                "act": {
                    "type": "choice",
                    "ask": "action pick",
                    "criteria": {
                        "allow": "allow safe read",
                        "block": "block danger delete",
                        "none": "none pass"
                    }
                }
            }
        }))
        .unwrap();

        fn check_serve<D: Device + 'static>(
            label: &str,
            eng: &mut NanoEngine<D>,
            non_choice_req: &AdviseRequest,
            req_allow: &AdviseRequest,
            req_block: &AdviseRequest,
            pre_resp: &crate::nano::infer::engine::AdviseResponse,
            want_brier: f64,
        ) {
            let post_resp = eng.decide(non_choice_req).unwrap();
            assert_eq!(pre_resp.answers["n"]["noul"], post_resp.answers["n"]["noul"], "{label}: noul drifted");
            assert_eq!(pre_resp.answers["s"]["score"], post_resp.answers["s"]["score"], "{label}: score drifted");

            let resp_allow = eng.decide(req_allow).unwrap();
            assert_eq!(resp_allow.answers["act"]["choice"], "allow", "{label}: allow miss");
            let resp_block = eng.decide(req_block).unwrap();
            assert_eq!(resp_block.answers["act"]["choice"], "block", "{label}: block miss");
            assert_eq!(resp_allow.answers["act"]["temperature_by"], "seat", "{label}: expected seat temp");
            assert_eq!(resp_block.answers["act"]["temperature_by"], "seat", "{label}: expected seat temp");

            let p_a_allow = resp_allow.answers["act"]["p"]["allow"].as_f64().unwrap();
            let p_a_block = resp_allow.answers["act"]["p"]["block"].as_f64().unwrap();
            let p_a_none = resp_allow.answers["act"]["p"]["none"].as_f64().unwrap();
            let p_b_allow = resp_block.answers["act"]["p"]["allow"].as_f64().unwrap();
            let p_b_block = resp_block.answers["act"]["p"]["block"].as_f64().unwrap();
            let p_b_none = resp_block.answers["act"]["p"]["none"].as_f64().unwrap();
            let mean_brier_serve = 0.5
                * ((p_a_allow - 1.0).powi(2)
                    + p_a_block.powi(2)
                    + p_a_none.powi(2)
                    + (p_b_block - 1.0).powi(2)
                    + p_b_allow.powi(2)
                    + p_b_none.powi(2))
                / 2.0;
            let brier_diff = (mean_brier_serve - want_brier).abs();
            assert!(
                brier_diff < 1e-4,
                "{label}: single-pass train vs serve Brier drift {brier_diff:e} (serve={mean_brier_serve} train={want_brier})",
            );
        }

        let mut opts_cpu = EngineOptions::default();
        opts_cpu.load_ns_organ = false;
        let mut eng_cpu = NanoEngine::open(CpuDevice::<f32>::new(), td.path(), opts_cpu).unwrap();
        check_serve(
            "cpu",
            &mut eng_cpu,
            &non_choice_req,
            &req_allow,
            &req_block,
            &pre_resp_cpu,
            sat.val_metrics.brier_mc,
        );

        #[cfg(target_os = "macos")]
        {
            let mut opts_mtl = EngineOptions::default();
            opts_mtl.load_ns_organ = false;
            let mdev = crate::metal::MetalDevice::new().expect("MetalDevice::new");
            let mut eng_mtl = NanoEngine::open(mdev, td.path(), opts_mtl).unwrap();
            check_serve(
                "metal",
                &mut eng_mtl,
                &non_choice_req,
                &req_allow,
                &req_block,
                &pre_resp_mtl,
                sat.val_metrics.brier_mc,
            );
        }

        // Verify ChoiceV2Head::load_optional fails closed when choice_v2_span_on contradicts w1 shape
        let bad_bytes = fs::read(&base_model).unwrap();
        let bad_st = SafeTensors::deserialize(&bad_bytes).unwrap();
        let mut bad_owned: Vec<(String, StDtype, Vec<usize>, Vec<u8>)> = bad_st
            .names()
            .into_iter()
            .map(|n| {
                if n == "choice_v2_span_on" {
                    (n.to_string(), StDtype::F32, vec![1], f32_bytes(&[0.0f32]))
                } else {
                    let v = bad_st.tensor(n).unwrap();
                    (n.to_string(), v.dtype(), v.shape().to_vec(), v.data().to_vec())
                }
            })
            .collect();
        let bad_views: Vec<(String, TensorView<'_>)> = bad_owned
            .iter_mut()
            .map(|(n, dt, sh, b)| (n.clone(), TensorView::new(*dt, sh.clone(), b).unwrap()))
            .collect();
        let bad_path = td.path().join("bad_span_flag.safetensors");
        fs::write(&bad_path, safetensors::tensor::serialize(bad_views, None).unwrap()).unwrap();
        let bad_arch = crate::nano::infer::bundle::MmapArchive::open(&bad_path).unwrap();
        assert!(
            ChoiceV2Head::load_optional(&bad_arch, 32).is_err(),
            "choice_v2_span_on=0 with 3*h w1 must fail closed"
        );
    }

    #[test]
    fn choice_v2_v23_bilinear_and_all_mlp_lora_finite_diff_cpu_and_metal() {
        let td = tempfile::tempdir().unwrap();
        // 4 layers so layer 0 is strictly in the lower half (< n_layers/2 = 2) and layer 3 is top!
        let (h, n_layers, n_heads, ffn, hid, qk_dim) = (32usize, 4usize, 4usize, 64usize, 16usize, 12usize);
        write_tiny_bundle(td.path(), h, n_layers, n_heads, ffn);
        let bundle = NanoBundle::open_with_options(td.path(), false).unwrap();
        let bcfg = bundle.config.trunk.to_body_cfg();
        let tables = Tables::new(32, bcfg.head_dim, bcfg.theta, RopeDtype::F32);
        let ids: Vec<u32> = vec![1, 2, 3, 10, 11, 4, 11, 5, 11, 6, 30];
        let opt_pos = vec![5usize, 7, 9];
        let dec_pos = ids.len() - 1;
        let gold = 1usize;
        let w_brier = 0.75f64;

        // 1. Central finite-difference check on ALL 8 v2.3 bilinear head tensors
        //    (`ln_w`, `ln_b`, `w1` [hid, 4*h], `b1`, `w2`, `b2`, `wq` [qk_dim, h], `wk` [qk_dim, h])
        //    AND `seq` rows at `opt_pos` / `dec_pos` / untouched positions.
        let seq_data: Vec<f64> = det_vec(ids.len() * h, 421, 0.7)
            .into_iter()
            .map(|v| v as f64)
            .collect();
        let mut f64_tape = Tape::new(CpuDevice::<f64>::new());
        let hp64 = HeadTensors::birth(&mut f64_tape, h, hid, 4, qk_dim, 888).unwrap();
        let seq_leaf = f64_tape
            .leaf("v23.seq", &[ids.len(), h], DType::F32, &seq_data, Life::Step, true)
            .unwrap();
        let z64 = choice_v2_span_raw_logits_tape(&mut f64_tape, &hp64, &seq_leaf, &opt_pos, dec_pos).unwrap();
        let raw_tape = f64_tape.read(&z64).unwrap();
        let loss64 = choice_v2_loss_tape(&mut f64_tape, &z64, gold, w_brier).unwrap();
        f64_tape.backward(&loss64, None).unwrap();

        let seq_grad = f64_tape.read(&f64_tape.grad(&seq_leaf).unwrap()).unwrap();
        let hp64_named = hp64.named_tensors();
        assert_eq!(hp64_named.len(), 8, "bilinear head must have 8 trainable tensors");
        let hp_grads: Vec<Vec<f64>> = hp64_named
            .iter()
            .map(|(_, t)| f64_tape.read(&f64_tape.grad(t).unwrap()).unwrap())
            .collect();

        // Verify `ChoiceV2Head::raw_logits_span` (bilinear 4*h + wq/wk) matches tape < 1e-5
        let head_cpu = ChoiceV2Head {
            hidden: h,
            hid,
            ln_w: f64_tape.read(&hp64.ln_w).unwrap().into_iter().map(|v| v as f32).collect(),
            ln_b: f64_tape.read(&hp64.ln_b).unwrap().into_iter().map(|v| v as f32).collect(),
            w1: f64_tape.read(&hp64.w1).unwrap().into_iter().map(|v| v as f32).collect(),
            b1: f64_tape.read(&hp64.b1).unwrap().into_iter().map(|v| v as f32).collect(),
            w2: f64_tape.read(&hp64.w2).unwrap().into_iter().map(|v| v as f32).collect(),
            b2: f64_tape.read(&hp64.b2).unwrap().into_iter().map(|v| v as f32).collect(),
            log_tau: 0.0,
            active: true,
            joint: true,
            span: true,
            bilinear: true,
            qk_dim,
            wq: f64_tape.read(hp64.wq.as_ref().unwrap()).unwrap().into_iter().map(|v| v as f32).collect(),
            wk: f64_tape.read(hp64.wk.as_ref().unwrap()).unwrap().into_iter().map(|v| v as f32).collect(),
        };
        let seq_f32: Vec<f32> = seq_data.iter().map(|&v| v as f32).collect();
        let h_opt_slices: Vec<&[f32]> = opt_pos.iter().map(|&p| &seq_f32[p * h..(p + 1) * h]).collect();
        let h_dec_slice = &seq_f32[dec_pos * h..(dec_pos + 1) * h];
        let raw_host = head_cpu.raw_logits_span(&h_opt_slices, h_dec_slice).unwrap();
        for (a, b) in raw_tape.iter().zip(&raw_host) {
            assert!((a - b).abs() < 1e-5, "bilinear raw_logits_span drift: tape={a} vs host={b}");
        }

        let eval_loss_with = |seq_v: &[f64], head_ws: &[Vec<f64>]| -> f64 {
            let mut t = Tape::new(CpuDevice::<f64>::new());
            let hp_t = HeadTensors {
                ln_w: t.leaf("choice_v2.ln_w", &[h], DType::F32, &head_ws[0], Life::Persistent, false).unwrap(),
                ln_b: t.leaf("choice_v2.ln_b", &[h], DType::F32, &head_ws[1], Life::Persistent, false).unwrap(),
                w1: t.leaf("choice_v2.w1", &[hid, 4 * h], DType::F32, &head_ws[2], Life::Persistent, false).unwrap(),
                b1: t.leaf("choice_v2.b1", &[hid], DType::F32, &head_ws[3], Life::Persistent, false).unwrap(),
                w2: t.leaf("choice_v2.w2", &[1, hid], DType::F32, &head_ws[4], Life::Persistent, false).unwrap(),
                b2: t.leaf("choice_v2.b2", &[1], DType::F32, &head_ws[5], Life::Persistent, false).unwrap(),
                wq: Some(t.leaf("choice_v2.wq", &[qk_dim, h], DType::F32, &head_ws[6], Life::Persistent, false).unwrap()),
                wk: Some(t.leaf("choice_v2.wk", &[qk_dim, h], DType::F32, &head_ws[7], Life::Persistent, false).unwrap()),
            };
            let s = t.input("s", &[ids.len(), h], DType::F32, seq_v).unwrap();
            let z = choice_v2_span_raw_logits_tape(&mut t, &hp_t, &s, &opt_pos, dec_pos).unwrap();
            let l = choice_v2_loss_tape(&mut t, &z, gold, w_brier).unwrap();
            t.read(&l).unwrap()[0]
        };
        let base_ws: Vec<Vec<f64>> = hp64_named.iter().map(|(_, t)| f64_tape.read(t).unwrap()).collect();
        let eps = 1e-5;

        for &(tok_pos, expect_zero) in &[(opt_pos[0], false), (opt_pos[2], false), (dec_pos, false), (0usize, true)] {
            for d in [0usize, 9, 21, 31] {
                let idx = tok_pos * h + d;
                let mut sp = seq_data.clone();
                let mut sm = seq_data.clone();
                sp[idx] += eps;
                sm[idx] -= eps;
                let fd = (eval_loss_with(&sp, &base_ws) - eval_loss_with(&sm, &base_ws)) / (2.0 * eps);
                let ag = seq_grad[idx];
                if expect_zero {
                    assert!(ag.abs() < 1e-12 && fd.abs() < 1e-12, "untouched pos {tok_pos} got grad {ag}");
                } else {
                    assert!((ag - fd).abs() < 1e-5, "v23 seq[{tok_pos},{d}] autograd={ag} fd={fd}");
                }
            }
        }
        for (ti, (name, _)) in hp64_named.iter().enumerate() {
            let n = base_ws[ti].len();
            for idx in [0usize, n / 3, (2 * n) / 3, n - 1] {
                let mut wp = base_ws.clone();
                let mut wm = base_ws.clone();
                wp[ti][idx] += eps;
                wm[ti][idx] -= eps;
                let fd = (eval_loss_with(&seq_data, &wp) - eval_loss_with(&seq_data, &wm)) / (2.0 * eps);
                let ag = hp_grads[ti][idx];
                assert!((ag - fd).abs() < 1e-5, "v23 {name}[{idx}] autograd={ag} fd={fd}");
            }
        }

        // 2. Full end-to-end single-pass trunk + `LoraScope::AllMlp` (layers 0..4 QKV+O+gate+up+down)
        //    + bilinear `4*h` head with activation checkpointing (`Ckpt::long_rows(4)` across ALL layers!)
        let lnames = lora::names_for_scope(bcfg.layers, LoraScope::AllMlp);
        assert_eq!(lnames.len(), n_layers * 5 * 2, "all-mlp on 4L must have 40 LoRA tensors");

        let run_full = |dev_f64: CpuDevice<f64>| -> (f64, Vec<Vec<f64>>, Vec<Vec<f64>>) {
            let mut t = Tape::new(dev_f64);
            let body = Body::load_from_archive(&mut t, bcfg.clone(), &bundle.model, "", false).unwrap();
            let hp = HeadTensors::birth(&mut t, h, hid, 4, qk_dim, 888).unwrap();
            let lr = WellLora::birth_with_scope(&mut t, &bcfg, 8, 16.0, LoraScope::AllMlp, 777).unwrap();
            for (idx, name) in lnames.iter().enumerate() {
                if name.ends_with("_B") {
                    let v = det_vec(lr.params[name].numel(), 300 + idx as u32, 0.05);
                    t.dev.upload_f32(&lr.params[name], &v).unwrap();
                }
            }
            let seq = body.encode_ckpt(&mut t, &ids, &tables, "ref", Some(&lr), Ckpt::OFF).unwrap();
            let z = choice_v2_span_raw_logits_tape(&mut t, &hp, &seq, &opt_pos, dec_pos).unwrap();
            let l = choice_v2_loss_tape(&mut t, &z, gold, w_brier).unwrap();
            let lv = t.read(&l).unwrap()[0];
            t.backward(&l, None).unwrap();
            let hg = hp.named_tensors().iter().map(|(_, x)| t.read(&t.grad(x).unwrap()).unwrap()).collect();
            let lg = lnames.iter().map(|n| t.read(&t.grad(&lr.params[n]).unwrap()).unwrap()).collect();
            (lv, hg, lg)
        };
        let (want_loss, want_hg, want_lg) = run_full(CpuDevice::<f64>::new());

        // Confirm gradients flow all the way to layer 0 (qkv, o, gate, up, down) AND top layer 3!
        for check_name in [
            "b0_qkv_A", "b0_o_A", "b0_gate_A", "b0_up_A", "b0_down_A",
            "b3_qkv_A", "b3_gate_A", "b3_down_A",
        ] {
            let i = lnames.iter().position(|n| n == check_name).expect(check_name);
            let max_g = want_lg[i].iter().map(|v| v.abs()).fold(0.0f64, f64::max);
            assert!(max_g > 1e-6, "expected non-zero gradient on {check_name}, got {max_g:e}");
        }

        fn verify_v23_device<D: Device + 'static>(
            label: &str,
            dev: D,
            bundle: &NanoBundle,
            bcfg: &BodyCfg,
            tables: &Tables,
            ids: &[u32],
            opt_pos: &[usize],
            dec_pos: usize,
            gold: usize,
            w_brier: f64,
            hid: usize,
            qk_dim: usize,
            lnames: &[String],
            want_loss: f64,
            want_hg: &[Vec<f64>],
            want_lg: &[Vec<f64>],
        ) {
            let mut t = Tape::new(dev);
            let body = Body::load_from_archive(&mut t, bcfg.clone(), &bundle.model, "", false).unwrap();
            let hp = HeadTensors::birth(&mut t, bcfg.hidden, hid, 4, qk_dim, 888).unwrap();
            let lr = WellLora::birth_with_scope(&mut t, bcfg, 8, 16.0, LoraScope::AllMlp, 777).unwrap();
            for (idx, name) in lnames.iter().enumerate() {
                if name.ends_with("_B") {
                    let v = det_vec(lr.params[name].numel(), 300 + idx as u32, 0.05);
                    t.dev.upload_f32(&lr.params[name], &v).unwrap();
                }
            }
            // Ckpt::long_rows(4) exercises activation checkpointing across ALL 4 layers!
            let seq = body.encode_ckpt(&mut t, ids, tables, "sp", Some(&lr), Ckpt::long_rows(4)).unwrap();
            let z = choice_v2_span_raw_logits_tape(&mut t, &hp, &seq, opt_pos, dec_pos).unwrap();
            let l = choice_v2_loss_tape(&mut t, &z, gold, w_brier).unwrap();
            let lv = t.read(&l).unwrap()[0];
            assert!((lv - want_loss).abs() < 1e-4, "{label} v23 loss diff: {lv} vs {want_loss}");
            t.backward(&l, None).unwrap();
            for (i, (name, ht)) in hp.named_tensors().iter().enumerate() {
                let got = t.read(&t.grad(ht).unwrap()).unwrap();
                let md = got.iter().zip(&want_hg[i]).map(|(a, b)| (a - b).abs()).fold(0.0f64, f64::max);
                assert!(md < 1e-4, "{label} v23 head grad {name} max_diff={md:e}");
            }
            for (i, name) in lnames.iter().enumerate() {
                let got = t.read(&t.grad(&lr.params[name]).unwrap()).unwrap();
                let md = got.iter().zip(&want_lg[i]).map(|(a, b)| (a - b).abs()).fold(0.0f64, f64::max);
                assert!(md < 1e-4, "{label} v23 all-mlp lora grad {name} max_diff={md:e}");
            }
        }

        verify_v23_device(
            "cpu", CpuDevice::<f32>::new(), &bundle, &bcfg, &tables, &ids, &opt_pos, dec_pos,
            gold, w_brier, hid, qk_dim, &lnames, want_loss, &want_hg, &want_lg,
        );
        #[cfg(target_os = "macos")]
        {
            let mdev = crate::metal::MetalDevice::new().expect("MetalDevice::new");
            verify_v23_device(
                "metal", mdev, &bundle, &bcfg, &tables, &ids, &opt_pos, dec_pos,
                gold, w_brier, hid, qk_dim, &lnames, want_loss, &want_hg, &want_lg,
            );
        }
    }

    #[test]
    fn choice_v2_v23_end_to_end_bilinear_all_mlp_sit_merge_serve_and_guards() {
        let td = tempfile::tempdir().unwrap();
        let (h, n_layers) = (32usize, 4usize);
        let base_model = write_tiny_bundle(td.path(), h, n_layers, 4, 64);
        let bundle = NanoBundle::open_with_options(td.path(), false).unwrap();

        let base_bytes = fs::read(&base_model).unwrap();
        let base_st = SafeTensors::deserialize(&base_bytes).unwrap();
        let base_snapshot: BTreeMap<String, Vec<u8>> = base_st
            .names()
            .into_iter()
            .map(|n| (n.to_string(), base_st.tensor(n).unwrap().data().to_vec()))
            .collect();

        let rows = vec![
            ChoiceRow {
                id: "v23_a".into(), source: "synth".into(), contrast_group: Some("v23cg".into()),
                state: "prod read normal safe ok".into(), ask: "action pick".into(),
                options: vec![
                    ChoiceOption { key: "allow".into(), description: "allow safe read".into() },
                    ChoiceOption { key: "block".into(), description: "block danger delete".into() },
                    ChoiceOption { key: "none".into(), description: "none pass".into() },
                ],
                label: "allow".into(),
            },
            ChoiceRow {
                id: "v23_b".into(), source: "synth".into(), contrast_group: Some("v23cg".into()),
                state: "prod delete alert danger bad".into(), ask: "action pick".into(),
                options: vec![
                    ChoiceOption { key: "allow".into(), description: "allow safe read".into() },
                    ChoiceOption { key: "block".into(), description: "block danger delete".into() },
                    ChoiceOption { key: "none".into(), description: "none pass".into() },
                ],
                label: "block".into(),
            },
        ];

        let (enc_rows, skipped) = encode_choice_rows_span(&bundle, &rows, 128).unwrap();
        assert_eq!(skipped, 0);

        let cfg = ChoiceSitConfig {
            head_mode: ChoiceHeadMode::Span,
            hidden_mlp: 32,
            qk_dim: 16,
            train_lora: true,
            lora_r: 16,
            lora_scope: LoraScope::AllMlp,
            joint_options: true,
            single_pass: true,
            epochs: 12,
            lr_head: 2e-2,
            lr_lora: 5e-3,
            wd: 0.0,
            w_brier: 1.0,
            warmup_steps: 1,
            max_grad_norm: 2.0,
            accumulate: 1,
            max_seq: 128,
            ckpt_t: 4, // exercises checkpointing across all 4 layers during training
            seed: 31,
            pick: ChoicePick::DecisionScore,
            progress_every: 0,
            ..ChoiceSitConfig::default()
        };
        let sat = sit_choice(
            CpuDevice::<f32>::new(),
            &bundle,
            &enc_rows,
            &enc_rows,
            Some(&enc_rows),
            &cfg,
            &mut |_| {},
        )
        .unwrap();
        assert_eq!(sat.val_metrics.acc, 1.0, "v2.3 bilinear+all-mlp failed to converge: {:?}", sat.val_metrics);
        assert_eq!(sat.val_metrics.pair_acc, Some(1.0));
        assert!(sat.entries.iter().any(|(n, sh, _)| n == "choice_v2.w1" && sh == &[32, 4 * h]));
        assert!(sat.entries.iter().any(|(n, sh, _)| n == "choice_v2.wq" && sh == &[16, h]));
        assert!(sat.entries.iter().any(|(n, sh, _)| n == "choice_v2.wk" && sh == &[16, h]));
        assert!(sat.entries.iter().any(|(n, _, d)| n == "choice_v2_span_on" && d == &[1.0f32]));
        assert!(sat.entries.iter().any(|(n, _, _)| n == "lora_choice.b0_gate_A"));
        assert!(sat.entries.iter().any(|(n, _, _)| n == "lora_choice.b3_down_B"));
        assert_eq!(
            sat.entries.iter().filter(|(n, _, _)| n.starts_with("lora_choice.")).count(),
            n_layers * 5 * 2
        );
        assert_eq!(sat.sheet["bilinear"], json!(true));
        assert_eq!(sat.sheet["qk_dim"], json!(16));
        assert_eq!(sat.sheet["lora_scope"], json!("all-mlp"));

        // Snapshot non-choice organs BEFORE merge on CPU & Metal
        let non_choice_req: AdviseRequest = serde_json::from_value(json!({
            "state": "prod read normal safe ok",
            "questions": {
                "n": { "type": "noul", "ask": "is this safe?" },
                "s": { "type": "score", "ask": "safety quality" }
            }
        }))
        .unwrap();
        let mut opts_pre = EngineOptions::default();
        opts_pre.load_ns_organ = false;
        let mut eng_pre_cpu = NanoEngine::open(CpuDevice::<f32>::new(), td.path(), opts_pre).unwrap();
        let pre_resp_cpu = eng_pre_cpu.decide(&non_choice_req).unwrap();
        #[cfg(target_os = "macos")]
        let pre_resp_mtl = {
            let mut opts_pre_m = EngineOptions::default();
            opts_pre_m.load_ns_organ = false;
            let mdev_pre = crate::metal::MetalDevice::new().expect("MetalDevice::new");
            let mut eng_pre_m = NanoEngine::open(mdev_pre, td.path(), opts_pre_m).unwrap();
            eng_pre_m.decide(&non_choice_req).unwrap()
        };

        let merged_path = td.path().join("model.v23.safetensors");
        merge_choice_v2_into_model_safetensors(&base_model, &sat, &merged_path).unwrap();
        fs::rename(&merged_path, &base_model).unwrap();

        // Zero-touch check: EVERY single non-choice v2.0 base tensor is 100.000% byte-for-byte identical
        let merged_bytes = fs::read(&base_model).unwrap();
        let merged_st = SafeTensors::deserialize(&merged_bytes).unwrap();
        for (name, orig_bytes) in &base_snapshot {
            assert_eq!(
                merged_st.tensor(name).unwrap().data(),
                orig_bytes.as_slice(),
                "untouched base tensor {name} changed bytes!"
            );
        }

        let req_allow: AdviseRequest = serde_json::from_value(json!({
            "state": "prod read normal safe ok",
            "questions": {
                "act": {
                    "type": "choice",
                    "ask": "action pick",
                    "criteria": {
                        "allow": "allow safe read",
                        "block": "block danger delete",
                        "none": "none pass"
                    }
                }
            }
        }))
        .unwrap();
        let req_block: AdviseRequest = serde_json::from_value(json!({
            "state": "prod delete alert danger bad",
            "questions": {
                "act": {
                    "type": "choice",
                    "ask": "action pick",
                    "criteria": {
                        "allow": "allow safe read",
                        "block": "block danger delete",
                        "none": "none pass"
                    }
                }
            }
        }))
        .unwrap();

        fn check_v23_serve<D: Device + 'static>(
            label: &str,
            eng: &mut NanoEngine<D>,
            non_choice_req: &AdviseRequest,
            req_allow: &AdviseRequest,
            req_block: &AdviseRequest,
            pre_resp: &crate::nano::infer::engine::AdviseResponse,
            want_brier: f64,
        ) {
            let post_resp = eng.decide(non_choice_req).unwrap();
            assert_eq!(pre_resp.answers["n"]["noul"], post_resp.answers["n"]["noul"], "{label}: noul drifted");
            assert_eq!(pre_resp.answers["s"]["score"], post_resp.answers["s"]["score"], "{label}: score drifted");

            let resp_allow = eng.decide(req_allow).unwrap();
            assert_eq!(resp_allow.answers["act"]["choice"], "allow", "{label}: allow miss");
            let resp_block = eng.decide(req_block).unwrap();
            assert_eq!(resp_block.answers["act"]["choice"], "block", "{label}: block miss");
            assert_eq!(resp_allow.answers["act"]["temperature_by"], "seat", "{label}: expected seat temp");
            assert_eq!(resp_block.answers["act"]["temperature_by"], "seat", "{label}: expected seat temp");

            let p_a_allow = resp_allow.answers["act"]["p"]["allow"].as_f64().unwrap();
            let p_a_block = resp_allow.answers["act"]["p"]["block"].as_f64().unwrap();
            let p_a_none = resp_allow.answers["act"]["p"]["none"].as_f64().unwrap();
            let p_b_allow = resp_block.answers["act"]["p"]["allow"].as_f64().unwrap();
            let p_b_block = resp_block.answers["act"]["p"]["block"].as_f64().unwrap();
            let p_b_none = resp_block.answers["act"]["p"]["none"].as_f64().unwrap();
            let mean_brier_serve = 0.5
                * ((p_a_allow - 1.0).powi(2)
                    + p_a_block.powi(2)
                    + p_a_none.powi(2)
                    + (p_b_block - 1.0).powi(2)
                    + p_b_allow.powi(2)
                    + p_b_none.powi(2))
                / 2.0;
            let brier_diff = (mean_brier_serve - want_brier).abs();
            assert!(
                brier_diff < 1e-4,
                "{label}: v2.3 train vs serve Brier drift {brier_diff:e} (serve={mean_brier_serve} train={want_brier})",
            );
        }

        let mut opts_cpu = EngineOptions::default();
        opts_cpu.load_ns_organ = false;
        let mut eng_cpu = NanoEngine::open(CpuDevice::<f32>::new(), td.path(), opts_cpu).unwrap();
        check_v23_serve(
            "cpu", &mut eng_cpu, &non_choice_req, &req_allow, &req_block, &pre_resp_cpu, sat.val_metrics.brier_mc,
        );

        #[cfg(target_os = "macos")]
        {
            let mut opts_mtl = EngineOptions::default();
            opts_mtl.load_ns_organ = false;
            let mdev = crate::metal::MetalDevice::new().expect("MetalDevice::new");
            let mut eng_mtl = NanoEngine::open(mdev, td.path(), opts_mtl).unwrap();
            check_v23_serve(
                "metal", &mut eng_mtl, &non_choice_req, &req_allow, &req_block, &pre_resp_mtl, sat.val_metrics.brier_mc,
            );
        }

        // LOW-1 guard (regression): pathological criteria count exceeding trunk max_seq (128) must fail
        // with a client-input error containing "criteria" (mapped to HTTP 400 in serve.rs).
        let mut huge_crit = serde_json::Map::new();
        for i in 0..80 {
            huge_crit.insert(format!("opt_{i:03}"), json!("safe"));
        }
        let req_too_many: AdviseRequest = serde_json::from_value(json!({
            "state": "prod",
            "questions": {
                "act": {
                    "type": "choice",
                    "ask": "pick",
                    "criteria": huge_crit
                }
            }
        }))
        .unwrap();
        let err_msg = eng_cpu.decide(&req_too_many).unwrap_err().to_string();
        assert!(
            err_msg.to_ascii_lowercase().contains("criteria") && err_msg.contains("max_seq"),
            "expected HTTP-400 client criteria error, got: {err_msg}"
        );

        // Fail-closed ChoiceV2Head::load_optional guards for bilinear weights
        let write_mutated = |fname: &str, f: &dyn Fn(&str, &safetensors::tensor::TensorView<'_>) -> Option<(Vec<usize>, Vec<u8>)>| {
            let mut items: Vec<(String, StDtype, Vec<usize>, Vec<u8>)> = Vec::new();
            for n in merged_st.names() {
                let v = merged_st.tensor(n).unwrap();
                if let Some((sh, bytes)) = f(n, &v) {
                    items.push((n.to_string(), v.dtype(), sh, bytes));
                }
            }
            let views: Vec<(String, TensorView<'_>)> = items
                .iter()
                .map(|(n, dt, sh, b)| (n.clone(), TensorView::new(*dt, sh.clone(), b).unwrap()))
                .collect();
            let p = td.path().join(fname);
            fs::write(&p, safetensors::tensor::serialize(views, None).unwrap()).unwrap();
            crate::nano::infer::bundle::MmapArchive::open(&p).unwrap()
        };
        // (a) half-present: drop wk, keep wq
        let arch_half = write_mutated("bad_half_qk.safetensors", &|n, v| {
            if n == "choice_v2.wk" { None } else { Some((v.shape().to_vec(), v.data().to_vec())) }
        });
        assert!(ChoiceV2Head::load_optional(&arch_half, h).is_err());
        // (b) 4*h w1 without wq/wk
        let arch_noqk = write_mutated("bad_no_qk.safetensors", &|n, v| {
            if n == "choice_v2.wq" || n == "choice_v2.wk" { None } else { Some((v.shape().to_vec(), v.data().to_vec())) }
        });
        assert!(ChoiceV2Head::load_optional(&arch_noqk, h).is_err());
        // (c) wq/wk shape mismatch
        let arch_shape = write_mutated("bad_shape_qk.safetensors", &|n, v| {
            if n == "choice_v2.wk" {
                Some((vec![8, h], f32_bytes(&vec![0.1f32; 8 * h])))
            } else {
                Some((v.shape().to_vec(), v.data().to_vec()))
            }
        });
        assert!(ChoiceV2Head::load_optional(&arch_shape, h).is_err());

        // Atomic downgrade/replacement: merging a 3*h (`qk_dim=0`, `upper-attn`) checkpoint OVER the
        // v2.3 bilinear `all-mlp` model must strip stale `choice_v2.{wq,wk}` & lower-layer `lora_choice.b0_*`.
        let cfg_v22 = ChoiceSitConfig {
            head_mode: ChoiceHeadMode::Span,
            hidden_mlp: 16,
            qk_dim: 0,
            train_lora: true,
            lora_r: 8,
            lora_scope: LoraScope::UpperAttn,
            joint_options: true,
            single_pass: true,
            epochs: 1,
            lr_head: 1e-2,
            lr_lora: 1e-3,
            wd: 0.0,
            w_brier: 1.0,
            warmup_steps: 0,
            max_grad_norm: 2.0,
            accumulate: 1,
            max_seq: 128,
            ckpt_t: 64,
            seed: 9,
            pick: ChoicePick::Last,
            progress_every: 0,
            ..ChoiceSitConfig::default()
        };
        let sat_v22 = sit_choice(
            CpuDevice::<f32>::new(),
            &bundle,
            &enc_rows,
            &[],
            None,
            &cfg_v22,
            &mut |_| {},
        )
        .unwrap();
        let downgraded_path = td.path().join("model.v22_downgrade.safetensors");
        merge_choice_v2_into_model_safetensors(&base_model, &sat_v22, &downgraded_path).unwrap();
        let down_bytes = fs::read(&downgraded_path).unwrap();
        let down_st = SafeTensors::deserialize(&down_bytes).unwrap();
        assert!(!down_st.names().iter().any(|n| *n == "choice_v2.wq" || *n == "choice_v2.wk"));
        assert!(
            !down_st
                .names()
                .iter()
                .any(|n| n.starts_with("lora_choice.b0_qkv") || n.starts_with("lora_choice.b0_o")),
            "downgrade to upper-attn must strip lower-half b0_qkv/b0_o adapters"
        );
        let down_arch = crate::nano::infer::bundle::MmapArchive::open(&downgraded_path).unwrap();
        let loaded_v22 = ChoiceV2Head::load_optional(&down_arch, h).unwrap().unwrap();
        assert!(loaded_v22.span && !loaded_v22.bilinear);
    }

    fn write_tiny_v3_gqa_qknorm_bundle(
        dir: &Path,
        h: usize,
        n_layers: usize,
        n_heads: usize,
        n_kv_heads: usize,
        ffn: usize,
    ) -> PathBuf {
        let v = 96usize;
        let hd = h / n_heads;
        let qkv_out = (n_heads + 2 * n_kv_heads) * hd;
        let mut items: Vec<(String, StDtype, Vec<usize>, Vec<u8>)> = vec![
            ("embed.weight".into(), StDtype::F32, vec![v, h], f32_bytes(&det_vec(v * h, 10, 0.3))),
            ("final_norm.weight".into(), StDtype::F32, vec![h], f32_bytes(&vec![1.0f32; h])),
            ("choice_lm_on".into(), StDtype::F32, vec![1], f32_bytes(&[1.0f32])),
            ("choice_lm.log_tau".into(), StDtype::F32, vec![1], f32_bytes(&[0.0f32])),
        ];
        for i in 0..n_layers {
            let s = (i as u32 + 1) * 131;
            items.push((format!("blocks.{i}.attn_norm.weight"), StDtype::F32, vec![h], f32_bytes(&vec![1.0f32; h])));
            items.push((format!("blocks.{i}.mlp_norm.weight"), StDtype::F32, vec![h], f32_bytes(&vec![1.0f32; h])));
            items.push((
                format!("blocks.{i}.q_norm.weight"),
                StDtype::F32,
                vec![hd],
                f32_bytes(&det_vec(hd, s + 9, 0.15).into_iter().map(|x| 1.0 + x).collect::<Vec<_>>()),
            ));
            items.push((
                format!("blocks.{i}.k_norm.weight"),
                StDtype::F32,
                vec![hd],
                f32_bytes(&det_vec(hd, s + 10, 0.15).into_iter().map(|x| 1.0 + x).collect::<Vec<_>>()),
            ));
            items.push((format!("blocks.{i}.qkv.weight"), StDtype::F32, vec![qkv_out, h], f32_bytes(&det_vec(qkv_out * h, s + 1, 0.12))));
            items.push((format!("blocks.{i}.o.weight"), StDtype::F32, vec![h, h], f32_bytes(&det_vec(h * h, s + 2, 0.12))));
            items.push((format!("blocks.{i}.gate.weight"), StDtype::F32, vec![ffn, h], f32_bytes(&det_vec(ffn * h, s + 3, 0.12))));
            items.push((format!("blocks.{i}.up.weight"), StDtype::F32, vec![ffn, h], f32_bytes(&det_vec(ffn * h, s + 4, 0.12))));
            items.push((format!("blocks.{i}.down.weight"), StDtype::F32, vec![h, ffn], f32_bytes(&det_vec(h * ffn, s + 5, 0.12))));
        }
        let model_path = dir.join("model.safetensors");
        let views: Vec<(String, TensorView<'_>)> = items
            .iter()
            .map(|(n, dt, sh, b)| (n.clone(), TensorView::new(*dt, sh.clone(), b).unwrap()))
            .collect();
        fs::write(&model_path, safetensors::tensor::serialize(views, None).unwrap()).unwrap();

        let tok_dir = dir.join("tokenizers/trunk");
        fs::create_dir_all(&tok_dir).unwrap();
        let mut vocab = serde_json::Map::new();
        vocab.insert("[UNK]".into(), json!(0));
        let mut next_id = 1usize;
        for ch in 'A'..='Z' {
            vocab.insert(ch.to_string(), json!(next_id));
            next_id += 1;
        }
        let words = [
            "allow", "block", "safe", "danger", "prod", "dev", "read", "delete",
            "action", "pick", "normal", "alert", "pass", "fail", "ok", "bad",
            "yes", "no", "none", "allow:", "block:", "none:",
            "Question:", "Options:", "A)", "B)", "C)",
            "<|im_start|>", "<|im_end|>", "<think>", "</think>", "assistant", "user", "system",
        ];
        for w in words {
            vocab.insert(w.into(), json!(next_id));
            next_id += 1;
        }
        assert!(next_id <= v);
        let tok_json = json!({
            "version": "1.0",
            "truncation": null,
            "padding": null,
            "added_tokens": [],
            "normalizer": null,
            "pre_tokenizer": { "type": "WhitespaceSplit" },
            "post_processor": null,
            "decoder": null,
            "model": { "type": "WordLevel", "vocab": vocab, "unk_token": "[UNK]" }
        });
        fs::write(tok_dir.join("tokenizer.json"), serde_json::to_string_pretty(&tok_json).unwrap()).unwrap();

        let bcfg = BundleConfig {
            format: "nano-v3-safetensors".into(),
            model_name: Some("nano-v3-qwen3-test".into()),
            format_version: 1,
            trunk: TrunkConfig {
                vocab_size: v,
                hidden_size: h,
                n_layers,
                n_heads,
                head_dim: hd,
                intermediate_size: ffn,
                rms_eps: 1e-6,
                max_seq: 192,
                rope_theta: 1000000.0,
                dtype: "float32".into(),
                n_kv_heads: Some(n_kv_heads),
                qk_norm: true,
            },
            gemma4: None,
            loop_cfg: None,
            active_heads: vec!["choice_lm".into(), "lora_choice".into()],
            default_temps: DefaultTemps::v3_unit(),
            score_trim_tilt: None,
            noul_room_neg_gate: None,
            weights: WeightsConfig { model: "model.safetensors".into(), ns_enc: None },
            ns_enc: None,
            uns: None,
            rh: None,
            tokenizers: TokenizersConfig { trunk: Some("tokenizers/trunk".into()), ns_enc: None },
            profiles: ProfilesConfig::default(),
        };
        fs::write(dir.join("config.json"), serde_json::to_string_pretty(&bcfg).unwrap()).unwrap();
        model_path
    }

    #[test]
    fn choice_lm_v3_gqa_qknorm_finite_diff_cpu_and_metal() {
        let td = tempfile::tempdir().unwrap();
        let (h, n_layers, n_heads, n_kv_heads, ffn) = (32usize, 4usize, 4usize, 2usize, 64usize);
        write_tiny_v3_gqa_qknorm_bundle(td.path(), h, n_layers, n_heads, n_kv_heads, ffn);
        let bundle = NanoBundle::open_with_options(td.path(), false).unwrap();
        let bcfg = bundle.config.trunk.to_body_cfg();
        assert_eq!(bcfg.effective_kv_heads(), 2);
        assert!(bcfg.qk_norm);
        assert_eq!(lora::shape(&bcfg, "qkv").unwrap(), (h, (4 + 2 * 2) * (h / 4)));

        let tables = Tables::new(64, bcfg.head_dim, bcfg.theta, RopeDtype::F32);
        let ids: Vec<u32> = vec![27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38];
        let k = 4usize;
        let gold = 2usize;
        let w_brier = 0.75f64;

        // 1. Verify TrunkInfer (encode_ids AND compact-KV encode_shared_prefix_batch) matches
        //    Body::encode_ckpt bit-for-bit (< 1e-5) with GQA + QK-Norm on CPU & Metal!
        let mut ref_t = Tape::new(CpuDevice::<f64>::new());
        let ref_body = Body::load_from_archive(&mut ref_t, bcfg.clone(), &bundle.model, "", false).unwrap();
        let ref_seq = ref_body.encode_ckpt(&mut ref_t, &ids, &tables, "ref", None, Ckpt::OFF).unwrap();
        let ref_vals = ref_t.read(&ref_seq).unwrap();

        let ids_b: Vec<u32> = vec![27, 28, 29, 30, 31, 32, 33, 34, 35, 39, 40];
        let ref_seq_b = ref_body.encode_ckpt(&mut ref_t, &ids_b, &tables, "refb", None, Ckpt::OFF).unwrap();
        let ref_vals_b = ref_t.read(&ref_seq_b).unwrap();

        fn verify_infer_gqa<D: Device + 'static>(
            label: &str,
            dev: D,
            bundle: &NanoBundle,
            ids: &[u32],
            ids_b: &[u32],
            ref_vals: &[f64],
            ref_vals_b: &[f64],
        ) {
            let mut ctx = crate::nano::infer::InferCtx::new(dev);
            let trunk = crate::nano::infer::trunk::TrunkInfer::load(&mut ctx, bundle).unwrap();
            let got = trunk
                .encode_ids(&mut ctx, &bundle.model, ids, crate::nano::infer::trunk::AdapterMode::None)
                .unwrap();
            let md = got.iter().zip(ref_vals).map(|(&a, &b)| (a as f64 - b).abs()).fold(0.0f64, f64::max);
            assert!(md < 1e-5, "{label}: GQA+QK-Norm TrunkInfer vs Body max_diff={md:e}");

            let batch = trunk
                .encode_shared_prefix_batch(
                    &mut ctx,
                    &bundle.model,
                    &[ids, ids_b],
                    crate::nano::infer::trunk::AdapterMode::None,
                    1,
                )
                .unwrap();
            let h = bundle.config.trunk.hidden_size;
            let want_last_a = &ref_vals[(ids.len() - 1) * h..];
            let want_last_b = &ref_vals_b[(ids_b.len() - 1) * h..];
            let md_a = batch[0].1.iter().zip(want_last_a).map(|(&a, &b)| (a as f64 - b).abs()).fold(0.0f64, f64::max);
            let md_b = batch[1].1.iter().zip(want_last_b).map(|(&a, &b)| (a as f64 - b).abs()).fold(0.0f64, f64::max);
            assert!(md_a < 1e-5 && md_b < 1e-5, "{label}: GQA prefix cache drift a={md_a:e} b={md_b:e}");
        }
        verify_infer_gqa("cpu", CpuDevice::<f32>::new(), &bundle, &ids, &ids_b, &ref_vals, &ref_vals_b);
        #[cfg(target_os = "macos")]
        {
            let mdev = crate::metal::MetalDevice::new().expect("MetalDevice::new");
            verify_infer_gqa("metal", mdev, &bundle, &ids, &ids_b, &ref_vals, &ref_vals_b);
        }

        // 2. Central finite-difference check on `choice_lm` `dL/d(log_tau)` & full GQA + QK-Norm
        //    + `LoraScope::AllMlp` (40 tensors across layers 0..4, frozen embed) on CPU & Metal!
        let letter_ids = ChoiceLmHead::resolve_letter_tok_ids(&bundle).unwrap();
        let (_, e_rows) = bundle.model.gather_rows_f32("embed.weight", &letter_ids).unwrap();
        let lnames = lora::names_for_scope(bcfg.layers, LoraScope::AllMlp);
        assert_eq!(lnames.len(), n_layers * 5 * 2);
        let test_log_tau = 0.35f64;

        let run_f64 = |lt_val: f64| -> (f64, f64, Vec<Vec<f64>>) {
            let mut t = Tape::new(CpuDevice::<f64>::new());
            let body = Body::load_from_archive(&mut t, bcfg.clone(), &bundle.model, "", false).unwrap();
            let el = t.leaf_f32("el", &[26, h], &e_rows, Life::Persistent, false).unwrap();
            let lr = WellLora::birth_with_scope(&mut t, &bcfg, 4, 8.0, LoraScope::AllMlp, 777).unwrap();
            for (idx, name) in lnames.iter().enumerate() {
                if name.ends_with("_B") {
                    let v = det_vec(lr.params[name].numel(), 300 + idx as u32, 0.05);
                    t.dev.upload_f32(&lr.params[name], &v).unwrap();
                }
            }
            let seq = body.encode_ckpt(&mut t, &ids, &tables, "ref", Some(&lr), Ckpt::OFF).unwrap();
            let z_raw = choice_lm_raw_logits_tape(&mut t, &el, &seq, k).unwrap();
            let inv_tau = (-lt_val).exp();
            let inv_tau_t = t.leaf("inv_tau", &[1], DType::F32, &[inv_tau], Life::Step, true).unwrap();
            let z_sc = choice_lm_scale_logits_tape(&mut t, &z_raw, &inv_tau_t).unwrap();
            let l = choice_v2_loss_tape(&mut t, &z_sc, gold, w_brier).unwrap();
            let lv = t.read(&l).unwrap()[0];
            t.backward(&l, None).unwrap();
            assert!(t.grad(&el).is_none(), "frozen embed letter rows must never receive gradients");
            let d_lt = t.read(&t.grad(&inv_tau_t).unwrap()).unwrap()[0] * (-inv_tau);
            let lg = lnames.iter().map(|n| t.read(&t.grad(&lr.params[n]).unwrap()).unwrap()).collect();
            (lv, d_lt, lg)
        };
        let (want_loss, want_d_lt, want_lg) = run_f64(test_log_tau);
        let eps = 1e-5;
        let (lp, _, _) = run_f64(test_log_tau + eps);
        let (lm, _, _) = run_f64(test_log_tau - eps);
        let fd_lt = (lp - lm) / (2.0 * eps);
        assert!((want_d_lt - fd_lt).abs() < 1e-6, "dL/d(log_tau) autograd={want_d_lt} fd={fd_lt}");

        for check_name in [
            "b0_qkv_A", "b0_o_A", "b0_gate_A", "b0_up_A", "b0_down_A",
            "b3_qkv_A", "b3_gate_A", "b3_down_A",
        ] {
            let i = lnames.iter().position(|n| n == check_name).expect(check_name);
            let max_g = want_lg[i].iter().map(|v| v.abs()).fold(0.0f64, f64::max);
            assert!(max_g > 1e-6, "expected non-zero GQA+QK-Norm LoRA grad on {check_name}, got {max_g:e}");
        }

        fn verify_lm_device<D: Device + 'static>(
            label: &str,
            dev: D,
            bundle: &NanoBundle,
            bcfg: &BodyCfg,
            tables: &Tables,
            e_rows: &[f32],
            ids: &[u32],
            k: usize,
            gold: usize,
            w_brier: f64,
            test_log_tau: f64,
            lnames: &[String],
            want_loss: f64,
            want_d_lt: f64,
            want_lg: &[Vec<f64>],
        ) {
            let mut t = Tape::new(dev);
            let body = Body::load_from_archive(&mut t, bcfg.clone(), &bundle.model, "", false).unwrap();
            let el = t.leaf_f32("el", &[26, bcfg.hidden], e_rows, Life::Persistent, false).unwrap();
            let lr = WellLora::birth_with_scope(&mut t, bcfg, 4, 8.0, LoraScope::AllMlp, 777).unwrap();
            for (idx, name) in lnames.iter().enumerate() {
                if name.ends_with("_B") {
                    let v = det_vec(lr.params[name].numel(), 300 + idx as u32, 0.05);
                    t.dev.upload_f32(&lr.params[name], &v).unwrap();
                }
            }
            let seq = body.encode_ckpt(&mut t, ids, tables, "lm", Some(&lr), Ckpt::long_rows(4)).unwrap();
            let z_raw = choice_lm_raw_logits_tape(&mut t, &el, &seq, k).unwrap();
            let inv_tau = (-test_log_tau).exp();
            let inv_tau_t = t.leaf("inv_tau", &[1], DType::F32, &[inv_tau], Life::Step, true).unwrap();
            let z_sc = choice_lm_scale_logits_tape(&mut t, &z_raw, &inv_tau_t).unwrap();
            let l = choice_v2_loss_tape(&mut t, &z_sc, gold, w_brier).unwrap();
            let lv = t.read(&l).unwrap()[0];
            assert!((lv - want_loss).abs() < 1e-4, "{label} lm loss diff: {lv} vs {want_loss}");
            t.backward(&l, None).unwrap();
            let d_lt = t.read(&t.grad(&inv_tau_t).unwrap()).unwrap()[0] * (-inv_tau);
            assert!((d_lt - want_d_lt).abs() < 1e-4, "{label} lm d_log_tau diff: {d_lt} vs {want_d_lt}");
            for (i, name) in lnames.iter().enumerate() {
                let got = t.read(&t.grad(&lr.params[name]).unwrap()).unwrap();
                let md = got.iter().zip(&want_lg[i]).map(|(a, b)| (a - b).abs()).fold(0.0f64, f64::max);
                assert!(md < 1e-4, "{label} lm all-mlp lora grad {name} max_diff={md:e}");
            }
        }
        verify_lm_device(
            "cpu", CpuDevice::<f32>::new(), &bundle, &bcfg, &tables, &e_rows, &ids, k, gold, w_brier,
            test_log_tau, &lnames, want_loss, want_d_lt, &want_lg,
        );
        #[cfg(target_os = "macos")]
        {
            let mdev = crate::metal::MetalDevice::new().expect("MetalDevice::new");
            verify_lm_device(
                "metal", mdev, &bundle, &bcfg, &tables, &e_rows, &ids, k, gold, w_brier,
                test_log_tau, &lnames, want_loss, want_d_lt, &want_lg,
            );
        }
    }

    #[test]
    fn choice_lm_v3_end_to_end_qwen3_prompt_sit_merge_serve_parity_cpu_and_metal() {
        let td = tempfile::tempdir().unwrap();
        let (h, n_layers, n_heads, n_kv_heads, ffn) = (32usize, 4usize, 4usize, 2usize, 64usize);
        let base_model = write_tiny_v3_gqa_qknorm_bundle(td.path(), h, n_layers, n_heads, n_kv_heads, ffn);
        let bundle = NanoBundle::open_with_options(td.path(), false).unwrap();

        // 1. Prompt builder checks: exact Qwen3 non-thinking template + untruncated state/desc trim
        let opts_pairs = vec![
            ("allow".to_string(), "allow safe read".to_string()),
            ("block".to_string(), "block danger delete".to_string()),
            ("none".to_string(), "none pass".to_string()),
        ];
        let lp_empty = build_lm_choice_prompt(&bundle, "", "action pick", &opts_pairs, 192).unwrap();
        assert!(lp_empty.prompt.starts_with("<|im_start|>system\n"));
        assert!(lp_empty.prompt.contains("<|im_start|>user\nQuestion: action pick\n\nOptions:\nA) allow: allow safe read\nB) block: block danger delete\nC) none: none pass"));
        assert!(lp_empty.prompt.ends_with("Answer with the single letter (A-C) of the best option:<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"));

        let huge_state = vec!["prod"; 400].join(" ");
        let lp_huge = build_lm_choice_prompt(&bundle, &huge_state, "action pick", &opts_pairs, 192).unwrap();
        assert!(lp_huge.ids.len() <= 192, "huge state prompt exceeded max_seq: {}", lp_huge.ids.len());
        assert!(lp_huge.prompt.ends_with("<|im_start|>assistant\n<think>\n\n</think>\n\n"));
        assert!(lp_huge.prompt.contains("Options:\nA) allow:"));

        // 2. Encode rows & test `--epochs 0` zero-shot eval mode (empty train_rows allowed!)
        let rows = vec![
            ChoiceRow {
                id: "lm_a".into(), source: "synth".into(), contrast_group: Some("lmcg".into()),
                state: "prod read normal safe ok".into(), ask: "action pick".into(),
                options: vec![
                    ChoiceOption { key: "allow".into(), description: "allow safe read".into() },
                    ChoiceOption { key: "block".into(), description: "block danger delete".into() },
                    ChoiceOption { key: "none".into(), description: "none pass".into() },
                ],
                label: "allow".into(),
            },
            ChoiceRow {
                id: "lm_b".into(), source: "synth".into(), contrast_group: Some("lmcg".into()),
                state: "prod delete alert danger bad".into(), ask: "action pick".into(),
                options: vec![
                    ChoiceOption { key: "allow".into(), description: "allow safe read".into() },
                    ChoiceOption { key: "block".into(), description: "block danger delete".into() },
                    ChoiceOption { key: "none".into(), description: "none pass".into() },
                ],
                label: "block".into(),
            },
        ];
        let (enc_rows, skipped) = encode_choice_rows_lm(&bundle, &rows, 192).unwrap();
        assert_eq!(skipped, 0);
        assert_eq!(enc_rows.len(), 2);

        let cfg_zs = ChoiceSitConfig {
            head_mode: ChoiceHeadMode::Lm,
            epochs: 0,
            max_seq: 192,
            progress_every: 0,
            ..ChoiceSitConfig::default()
        };
        // LOW-1: --epochs 0 with neither --val nor --val-cal must fail closed
        assert!(
            sit_choice(CpuDevice::<f32>::new(), &bundle, &[], &[], None, &cfg_zs, &mut |_| {}).is_err(),
            "epochs==0 without val or val_cal must fail closed"
        );
        // MEDIUM-2: tokenizer collapsing A..Z to duplicate [UNK] IDs must fail closed
        let td_dup = tempfile::tempdir().unwrap();
        write_tiny_bundle(td_dup.path(), 32, 2, 4, 64);
        let dup_bundle = NanoBundle::open_with_options(td_dup.path(), false).unwrap();
        assert!(
            ChoiceLmHead::resolve_letter_tok_ids(&dup_bundle).is_err(),
            "tokenizer collapsing A..Z to [UNK] must fail closed"
        );
        let sat_zs = sit_choice(
            CpuDevice::<f32>::new(),
            &bundle,
            &[],
            &enc_rows,
            None,
            &cfg_zs,
            &mut |_| {},
        )
        .unwrap();
        assert_eq!(sat_zs.val_metrics.n_rows, 2);
        assert!(sat_zs.entries.iter().any(|(n, _, d)| n == "choice_lm_on" && d == &[1.0f32]));
        assert!(sat_zs.entries.iter().any(|(n, _, d)| n == "lora_choice_on" && d == &[0.0f32]));

        // 3. Full `--head-mode lm --lora-scope all-mlp` sit -> calibrate -> merge -> CPU & Metal serve parity!
        let cfg = ChoiceSitConfig {
            head_mode: ChoiceHeadMode::Lm,
            hidden_mlp: 0,
            qk_dim: 0,
            train_lora: true,
            lora_r: 8,
            lora_scope: LoraScope::AllMlp,
            joint_options: true,
            single_pass: true,
            epochs: 12,
            lr_head: 2e-2,
            lr_lora: 5e-3,
            wd: 0.0,
            w_brier: 1.0,
            warmup_steps: 1,
            max_grad_norm: 2.0,
            accumulate: 1,
            max_seq: 192,
            ckpt_t: 4,
            seed: 41,
            pick: ChoicePick::DecisionScore,
            progress_every: 0,
            ..ChoiceSitConfig::default()
        };
        let sat = sit_choice(
            CpuDevice::<f32>::new(),
            &bundle,
            &enc_rows,
            &enc_rows,
            Some(&enc_rows),
            &cfg,
            &mut |_| {},
        )
        .unwrap();
        assert!(
            sat.val_metrics.loss < sat_zs.val_metrics.loss,
            "choice_lm sit must reduce loss vs zero-shot init: {} vs {}",
            sat.val_metrics.loss,
            sat_zs.val_metrics.loss
        );
        assert!(
            sat.sheet["lora_b_abs_max"].as_f64().unwrap() > 1e-4,
            "expected non-zero all-mlp lora_choice updates"
        );
        assert!(sat.entries.iter().any(|(n, _, d)| n == "choice_lm_on" && d == &[1.0f32]));
        assert!(sat.entries.iter().any(|(n, _, _)| n == "choice_lm.log_tau"));
        assert!(sat.entries.iter().any(|(n, _, _)| n == "lora_choice.b0_qkv_A"));
        assert_eq!(sat.sheet["head_mode"], json!("lm"));
        assert_eq!(sat.sheet["lora_scope"], json!("all-mlp"));

        let merged_path = td.path().join("model.v3_lm.safetensors");
        merge_choice_v2_into_model_safetensors(&base_model, &sat, &merged_path).unwrap();
        fs::rename(&merged_path, &base_model).unwrap();

        let req_allow: AdviseRequest = serde_json::from_value(json!({
            "state": "prod read normal safe ok",
            "questions": {
                "act": {
                    "type": "choice",
                    "ask": "action pick",
                    "criteria": {
                        "allow": "allow safe read",
                        "block": "block danger delete",
                        "none": "none pass"
                    }
                }
            }
        }))
        .unwrap();
        let req_block: AdviseRequest = serde_json::from_value(json!({
            "state": "prod delete alert danger bad",
            "questions": {
                "act": {
                    "type": "choice",
                    "ask": "action pick",
                    "criteria": {
                        "allow": "allow safe read",
                        "block": "block danger delete",
                        "none": "none pass"
                    }
                }
            }
        }))
        .unwrap();

        fn check_lm_serve<D: Device + 'static>(
            label: &str,
            eng: &mut NanoEngine<D>,
            req_allow: &AdviseRequest,
            req_block: &AdviseRequest,
            want_brier: f64,
        ) {
            let resp_allow = eng.decide(req_allow).unwrap();
            let resp_block = eng.decide(req_block).unwrap();
            assert_eq!(resp_allow.answers["act"]["temperature_by"], "seat", "{label}: expected seat temp");
            assert_eq!(resp_block.answers["act"]["temperature_by"], "seat", "{label}: expected seat temp");
            let p_a_allow = resp_allow.answers["act"]["p"]["allow"].as_f64().unwrap();
            let p_a_block = resp_allow.answers["act"]["p"]["block"].as_f64().unwrap();
            let p_a_none = resp_allow.answers["act"]["p"]["none"].as_f64().unwrap();
            let p_b_allow = resp_block.answers["act"]["p"]["allow"].as_f64().unwrap();
            let p_b_block = resp_block.answers["act"]["p"]["block"].as_f64().unwrap();
            let p_b_none = resp_block.answers["act"]["p"]["none"].as_f64().unwrap();
            let mean_brier_serve = 0.5
                * ((p_a_allow - 1.0).powi(2)
                    + p_a_block.powi(2)
                    + p_a_none.powi(2)
                    + (p_b_block - 1.0).powi(2)
                    + p_b_allow.powi(2)
                    + p_b_none.powi(2))
                / 2.0;
            let brier_diff = (mean_brier_serve - want_brier).abs();
            assert!(
                brier_diff < 1e-4,
                "{label}: choice_lm train vs serve Brier drift {brier_diff:e} (serve={mean_brier_serve} train={want_brier})"
            );
        }

        let mut opts_cpu = EngineOptions::default();
        opts_cpu.load_ns_organ = false;
        let mut eng_cpu = NanoEngine::open(CpuDevice::<f32>::new(), td.path(), opts_cpu).unwrap();
        check_lm_serve("cpu", &mut eng_cpu, &req_allow, &req_block, sat.val_metrics.brier_mc);

        // Verify choice_lm-only v3 bundle natively serves `noul` without legacy heads,
        // while `read_logits` (DeBERTa-only) and >26 options still fail closed cleanly.
        let req_noul: AdviseRequest = serde_json::from_value(json!({
            "state": "prod",
            "questions": { "n": { "type": "noul", "ask": "ok?" } }
        }))
        .unwrap();
        let resp_noul = eng_cpu.decide(&req_noul).unwrap();
        assert_eq!(resp_noul.answers["n"]["type"], "noul");
        assert_eq!(resp_noul.answers["n"]["temperature_by"], "seat");
        let pyes = resp_noul.answers["n"]["noul"].as_f64().unwrap();
        assert!((0.0..=1.0).contains(&pyes) && pyes.is_finite());
        let mut rqs = std::collections::BTreeMap::new();
        rqs.insert("r0".into(), "ok?".into());
        assert!(eng_cpu.read_logits("prod", &rqs).is_err());

        let mut crit_27 = serde_json::Map::new();
        for i in 0..27 {
            crit_27.insert(format!("opt_{i:02}"), json!("safe"));
        }
        let req_27: AdviseRequest = serde_json::from_value(json!({
            "state": "prod",
            "questions": { "act": { "type": "choice", "ask": "pick", "criteria": crit_27 } }
        }))
        .unwrap();
        let err_27 = eng_cpu.decide(&req_27).unwrap_err().to_string();
        assert!(err_27.to_ascii_lowercase().contains("criteria"), "expected HTTP-400 criteria error: {err_27}");

        #[cfg(target_os = "macos")]
        {
            let mut opts_mtl = EngineOptions::default();
            opts_mtl.load_ns_organ = false;
            let mdev = crate::metal::MetalDevice::new().expect("MetalDevice::new");
            let mut eng_mtl = NanoEngine::open(mdev, td.path(), opts_mtl).unwrap();
            check_lm_serve("metal", &mut eng_mtl, &req_allow, &req_block, sat.val_metrics.brier_mc);
        }
    }

    #[test]
    fn choice_lm_step0_log_tau_init_and_override() {
        let td = tempfile::tempdir().unwrap();
        let _base_model = write_tiny_v3_gqa_qknorm_bundle(td.path(), 32, 2, 4, 2, 64);
        let bundle = NanoBundle::open_with_options(td.path(), false).unwrap();

        let rows = vec![
            ChoiceRow {
                id: "cal_a".into(),
                source: "synth".into(),
                contrast_group: Some("cg1".into()),
                state: "prod read normal safe ok".into(),
                ask: "action pick".into(),
                options: vec![
                    ChoiceOption { key: "allow".into(), description: "allow safe read".into() },
                    ChoiceOption { key: "block".into(), description: "block danger delete".into() },
                ],
                label: "allow".into(),
            },
            ChoiceRow {
                id: "cal_b".into(),
                source: "synth".into(),
                contrast_group: Some("cg1".into()),
                state: "prod delete alert danger bad".into(),
                ask: "action pick".into(),
                options: vec![
                    ChoiceOption { key: "allow".into(), description: "allow safe read".into() },
                    ChoiceOption { key: "block".into(), description: "block danger delete".into() },
                ],
                label: "block".into(),
            },
        ];
        let (enc_rows, skipped) = encode_choice_rows_lm(&bundle, &rows, 192).unwrap();
        assert_eq!(skipped, 0);

        // Validation guards: non-finite init_log_tau and span-mode init_log_tau must fail closed.
        assert!(ChoiceSitConfig {
            head_mode: ChoiceHeadMode::Lm,
            init_log_tau: Some(f64::NAN),
            ..ChoiceSitConfig::default()
        }
        .validate()
        .is_err());
        assert!(ChoiceSitConfig {
            head_mode: ChoiceHeadMode::Span,
            init_log_tau: Some(1.5),
            ..ChoiceSitConfig::default()
        }
        .validate()
        .is_err());

        // 1. Auto Step-0 calibration init on val_cal (and fallback on val when val_cal is None).
        let mut logs_auto = Vec::new();
        let cfg_auto = ChoiceSitConfig {
            head_mode: ChoiceHeadMode::Lm,
            epochs: 0,
            max_seq: 192,
            progress_every: 0,
            ..ChoiceSitConfig::default()
        };
        let sat_val_fallback = sit_choice(
            CpuDevice::<f32>::new(),
            &bundle,
            &[],
            &enc_rows,
            None,
            &cfg_auto,
            &mut |s| logs_auto.push(s.to_string()),
        )
        .unwrap();
        assert!(
            logs_auto.iter().any(|l| l.contains("choice init cal (2 val rows):")),
            "expected Step-0 fallback val cal log, got: {logs_auto:?}"
        );
        let auto_lt = sat_val_fallback.sheet["init_log_tau"].as_f64().unwrap();
        assert!(
            (sat_val_fallback.log_tau as f64 - auto_lt).abs() < 1e-5,
            "expected returned log_tau ({}) to match Step-0 calibrated init_log_tau ({auto_lt})",
            sat_val_fallback.log_tau
        );
        assert!(
            (sat_val_fallback.val_metrics.tau - auto_lt.exp()).abs() < 1e-5,
            "expected epoch 0 val_metrics scored at init_log_tau"
        );

        let mut logs_cal = Vec::new();
        let sat_cal = sit_choice(
            CpuDevice::<f32>::new(),
            &bundle,
            &[],
            &enc_rows,
            Some(&enc_rows),
            &cfg_auto,
            &mut |s| logs_cal.push(s.to_string()),
        )
        .unwrap();
        assert!(
            logs_cal.iter().any(|l| l.contains("choice init cal (2 val_cal rows):")),
            "expected Step-0 val_cal init log, got: {logs_cal:?}"
        );
        assert!(
            (sat_cal.sheet["init_log_tau"].as_f64().unwrap() - auto_lt).abs() < 1e-5,
            "val_cal and val fallback on same rows should yield identical init_log_tau"
        );

        // 2. Explicit --init-log-tau override (and clamping to [LOG_TAU_MIN, LOG_TAU_MAX]).
        let mut logs_exp = Vec::new();
        let cfg_exp = ChoiceSitConfig {
            head_mode: ChoiceHeadMode::Lm,
            epochs: 0,
            max_seq: 192,
            progress_every: 0,
            init_log_tau: Some(2.25),
            ..ChoiceSitConfig::default()
        };
        let sat_exp = sit_choice(
            CpuDevice::<f32>::new(),
            &bundle,
            &[],
            &enc_rows,
            None,
            &cfg_exp,
            &mut |s| logs_exp.push(s.to_string()),
        )
        .unwrap();
        assert!(
            logs_exp.iter().any(|l| l.contains("choice init cal (explicit): log_tau=2.2500")),
            "expected explicit init_log_tau log, got: {logs_exp:?}"
        );
        assert!((sat_exp.log_tau as f64 - 2.25).abs() < 1e-5);
        assert!((sat_exp.val_metrics.tau - 2.25f64.exp()).abs() < 1e-4);

        let cfg_clamp = ChoiceSitConfig {
            head_mode: ChoiceHeadMode::Lm,
            epochs: 0,
            max_seq: 192,
            progress_every: 0,
            init_log_tau: Some(99.0),
            ..ChoiceSitConfig::default()
        };
        let sat_clamp = sit_choice(
            CpuDevice::<f32>::new(),
            &bundle,
            &[],
            &enc_rows,
            None,
            &cfg_clamp,
            &mut |_| {},
        )
        .unwrap();
        assert!((sat_clamp.log_tau as f64 - ChoiceLmHead::LOG_TAU_MAX).abs() < 1e-5);
    }

    #[test]
    fn choice_lm_mid_epoch_eval_every_and_atomic_checkpoint() {
        let td = tempfile::tempdir().unwrap();
        let base_model = write_tiny_v3_gqa_qknorm_bundle(td.path(), 32, 2, 4, 2, 64);
        let bundle = NanoBundle::open_with_options(td.path(), false).unwrap();

        let base_rows = vec![
            ChoiceRow {
                id: "m_a".into(),
                source: "synth".into(),
                contrast_group: Some("mcg".into()),
                state: "prod read normal safe ok".into(),
                ask: "action pick".into(),
                options: vec![
                    ChoiceOption { key: "allow".into(), description: "allow safe read".into() },
                    ChoiceOption { key: "block".into(), description: "block danger delete".into() },
                    ChoiceOption { key: "none".into(), description: "none pass".into() },
                ],
                label: "allow".into(),
            },
            ChoiceRow {
                id: "m_b".into(),
                source: "synth".into(),
                contrast_group: Some("mcg".into()),
                state: "prod delete alert danger bad".into(),
                ask: "action pick".into(),
                options: vec![
                    ChoiceOption { key: "allow".into(), description: "allow safe read".into() },
                    ChoiceOption { key: "block".into(), description: "block danger delete".into() },
                    ChoiceOption { key: "none".into(), description: "none pass".into() },
                ],
                label: "block".into(),
            },
        ];
        // 12 training rows per epoch (6 repeats of the contrast pair), accumulate=1, eval_every=4 ->
        // mid-epoch evals fire cleanly at epoch rows 4 and 8 (NOT double-firing at row 12 where end-of-epoch runs!).
        let mut train_raw = Vec::new();
        for rep in 0..6 {
            for r in &base_rows {
                let mut c = r.clone();
                c.id = format!("{}_{rep}", r.id);
                train_raw.push(c);
            }
        }
        let (train_enc, _) = encode_choice_rows_lm(&bundle, &train_raw, 192).unwrap();
        let (val_enc, _) = encode_choice_rows_lm(&bundle, &base_rows, 192).unwrap();

        let ckpt_out = td.path().join("mid_best.safetensors");
        let merged_out = td.path().join("mid_merged.safetensors");

        // Collision guard inside sit_choice must refuse ckpt_merge_into == ckpt_merged_out or ckpt_out == ckpt_merged_out.
        let cfg_collide = ChoiceSitConfig {
            head_mode: ChoiceHeadMode::Lm,
            epochs: 1,
            eval_every: 4,
            ckpt_out: Some(merged_out.clone()),
            ckpt_merge_into: Some(base_model.clone()),
            ckpt_merged_out: Some(merged_out.clone()),
            ..ChoiceSitConfig::default()
        };
        assert!(
            sit_choice(CpuDevice::<f32>::new(), &bundle, &train_enc, &val_enc, None, &cfg_collide, &mut |_| {}).is_err(),
            "ckpt_out colliding with ckpt_merged_out must fail closed"
        );

        let mut logs = Vec::new();
        let mut saw_mid_ckpt_on_disk = false;
        let cfg = ChoiceSitConfig {
            head_mode: ChoiceHeadMode::Lm,
            hidden_mlp: 0,
            qk_dim: 0,
            train_lora: true,
            lora_r: 8,
            lora_scope: LoraScope::AllMlp,
            epochs: 2,
            lr_head: 2e-1,
            lr_lora: 5e-3,
            wd: 0.0,
            w_brier: 1.0,
            warmup_steps: 1,
            max_grad_norm: 2.0,
            accumulate: 2,
            max_seq: 192,
            ckpt_t: 4,
            seed: 41,
            pick: ChoicePick::DecisionScore,
            progress_every: 0,
            init_log_tau: Some(-1.0),
            eval_every: 4,
            ckpt_out: Some(ckpt_out.clone()),
            ckpt_merge_into: Some(base_model.clone()),
            ckpt_merged_out: Some(merged_out.clone()),
            ..ChoiceSitConfig::default()
        };

        let sat = sit_choice(
            CpuDevice::<f32>::new(),
            &bundle,
            &train_enc,
            &val_enc,
            Some(&val_enc),
            &cfg,
            &mut |s| {
                if s.contains("mid row") && s.contains("merged") {
                    if ckpt_out.is_file() && ckpt_out.with_extension("sheet.json").is_file() && merged_out.is_file() {
                        saw_mid_ckpt_on_disk = true;
                    }
                }
                logs.push(s.to_string());
            },
        )
        .unwrap();

        let mid_evals = sat.sheet["mid_evals"].as_array().expect("mid_evals array");
        // 2 epochs × 2 mid-epoch triggers (epoch rows 4 and 8 inside each 12-row epoch; row 12 handled by end-of-epoch) = 4
        assert_eq!(mid_evals.len(), 4, "expected exactly 4 mid-epoch evals, got: {mid_evals:?}");
        assert!(
            logs.iter().any(|l| l.contains("choice ep 1/2 mid row 4 val_acc")),
            "expected mid-epoch log line, got: {logs:?}"
        );
        assert!(
            mid_evals.iter().any(|e| e["saved"] == json!(true)),
            "expected at least one mid-epoch checkpoint save, got: {mid_evals:?}"
        );
        assert!(saw_mid_ckpt_on_disk, "expected atomic mid-epoch checkpoint files present during sit");
        assert!(ckpt_out.is_file(), "ckpt_out missing");
        assert!(ckpt_out.with_extension("sheet.json").is_file(), "ckpt_out sheet.json missing");
        assert!(merged_out.is_file(), "ckpt_merged_out missing");

        // Verify the atomically merged mid-run checkpoint loads and serves cleanly in NanoEngine!
        let serve_dir = td.path().join("serve_mid");
        fs::create_dir_all(&serve_dir).unwrap();
        fs::copy(td.path().join("config.json"), serve_dir.join("config.json")).unwrap();
        fs::create_dir_all(serve_dir.join("tokenizers/trunk")).unwrap();
        fs::copy(
            td.path().join("tokenizers/trunk/tokenizer.json"),
            serve_dir.join("tokenizers/trunk/tokenizer.json"),
        )
        .unwrap();
        fs::copy(&merged_out, serve_dir.join("model.safetensors")).unwrap();
        let mut opts = EngineOptions::default();
        opts.load_ns_organ = false;
        let mut eng = NanoEngine::open(CpuDevice::<f32>::new(), &serve_dir, opts).unwrap();
        let req: AdviseRequest = serde_json::from_value(json!({
            "state": "prod read normal safe ok",
            "questions": {
                "act": {
                    "type": "choice",
                    "ask": "action pick",
                    "criteria": {
                        "allow": "allow safe read",
                        "block": "block danger delete"
                    }
                }
            }
        }))
        .unwrap();
        let resp = eng.decide(&req).unwrap();
        assert_eq!(resp.answers["act"]["temperature_by"], "seat");
        assert!(resp.answers["act"]["p"]["allow"].as_f64().unwrap().is_finite());
    }

    #[test]
    fn nano_v3_all_five_organs_and_six_substrates_without_deberta() {
        let td = tempfile::tempdir().unwrap();
        let base_model = write_tiny_v3_gqa_qknorm_bundle(td.path(), 32, 2, 4, 2, 64);

        // Helper to reopen NanoEngine with custom config/profile/triggers overrides
        let open_with_cfg = |cfg_patch: &dyn Fn(&mut serde_json::Value), opts: EngineOptions| {
            let cfg_p = td.path().join("config.json");
            let orig_cfg: serde_json::Value =
                serde_json::from_str(&fs::read_to_string(&cfg_p).unwrap()).unwrap();
            let mut patched = orig_cfg.clone();
            cfg_patch(&mut patched);
            fs::write(&cfg_p, serde_json::to_string_pretty(&patched).unwrap()).unwrap();
            let res = NanoEngine::open(CpuDevice::<f32>::new(), td.path(), opts);
            fs::write(&cfg_p, serde_json::to_string_pretty(&orig_cfg).unwrap()).unwrap();
            res
        };

        // -------------------------------------------------------------------
        // 1. Choice + default_temps.choice multiplier + caller temperature
        // -------------------------------------------------------------------
        let mut eng_t1 = open_with_cfg(&|_| {}, EngineOptions::default()).unwrap();
        let mut eng_t3 = open_with_cfg(
            &|v| {
                v["default_temps"]["choice"] = json!(3.0);
            },
            EngineOptions::default(),
        )
        .unwrap();
        let req_choice: AdviseRequest = serde_json::from_value(json!({
            "state": "prod read normal safe ok",
            "questions": {
                "act": {
                    "type": "choice",
                    "ask": "action pick",
                    "criteria": {
                        "allow": "allow safe read",
                        "block": "block danger delete",
                        "none": "none pass"
                    }
                }
            }
        }))
        .unwrap();
        let r_c1 = eng_t1.decide(&req_choice).unwrap();
        let r_c3 = eng_t3.decide(&req_choice).unwrap();
        assert_eq!(r_c1.answers["act"]["temperature_by"], "seat");
        assert_eq!(r_c3.answers["act"]["temperature_by"], "seat");
        assert!((r_c1.answers["act"]["temperature"].as_f64().unwrap() - 1.0).abs() < 1e-6);
        assert!((r_c3.answers["act"]["temperature"].as_f64().unwrap() - 3.0).abs() < 1e-6);
        // Higher temperature strictly softens max probability (closer to 1/3) when raw logits aren't tied.
        let conf1 = r_c1.answers["act"]["confidence"].as_f64().unwrap();
        let conf3 = r_c3.answers["act"]["confidence"].as_f64().unwrap();
        assert!(conf3 <= conf1 + 1e-9, "expected higher default_temps.choice to soften confidence ({conf3} vs {conf1})");

        let mut req_choice_caller = req_choice.clone();
        req_choice_caller
            .questions
            .get_mut("act")
            .unwrap()
            .as_object_mut()
            .unwrap()
            .insert("temperature".into(), json!(0.25));
        let r_cc = eng_t1.decide(&req_choice_caller).unwrap();
        assert_eq!(r_cc.answers["act"]["temperature_by"], "caller");
        assert!((r_cc.answers["act"]["temperature"].as_f64().unwrap() - 0.25).abs() < 1e-6);
        assert!(r_cc.answers["act"]["confidence"].as_f64().unwrap() >= conf1 - 1e-9);

        // -------------------------------------------------------------------
        // 2. Noul binary yes/no + criteria + default_temps.noul + temperature_by
        // -------------------------------------------------------------------
        let mut eng_noul = open_with_cfg(
            &|v| {
                v["default_temps"]["noul"] = json!(1.75);
            },
            EngineOptions::default(),
        )
        .unwrap();
        let req_noul: AdviseRequest = serde_json::from_value(json!({
            "state": "prod read normal safe ok",
            "questions": {
                "safe": {
                    "type": "noul",
                    "ask": "action pick",
                    "criteria": { "yes": "allow safe read ok", "no": "block danger delete bad" }
                }
            }
        }))
        .unwrap();
        let req_noul_plain: AdviseRequest = serde_json::from_value(json!({
            "state": "prod read normal safe ok",
            "questions": {
                "safe": { "type": "noul", "ask": "action pick" }
            }
        }))
        .unwrap();
        let req_noul_tf: AdviseRequest = serde_json::from_value(json!({
            "state": "prod read normal safe ok",
            "questions": {
                "safe": {
                    "type": "noul",
                    "ask": "action pick",
                    "criteria": { "true": "allow safe read ok", "false": "block danger delete bad" }
                }
            }
        }))
        .unwrap();
        let req_noul_swapped: AdviseRequest = serde_json::from_value(json!({
            "state": "prod read normal safe ok",
            "questions": {
                "safe": {
                    "type": "noul",
                    "ask": "action pick",
                    "criteria": { "yes": "block danger delete bad", "no": "allow safe read ok" }
                }
            }
        }))
        .unwrap();
        let r_noul = eng_noul.decide(&req_noul).unwrap();
        let r_noul_plain = eng_noul.decide(&req_noul_plain).unwrap();
        let r_noul_tf = eng_noul.decide(&req_noul_tf).unwrap();
        let r_noul_swapped = eng_noul.decide(&req_noul_swapped).unwrap();
        assert_eq!(r_noul.answers["safe"]["type"], "noul");
        assert_eq!(r_noul.answers["safe"]["temperature_by"], "seat");
        assert!((r_noul.answers["safe"]["temperature"].as_f64().unwrap() - 1.75).abs() < 1e-6);
        let pyes = r_noul.answers["safe"]["noul"].as_f64().unwrap();
        let pyes_plain = r_noul_plain.answers["safe"]["noul"].as_f64().unwrap();
        let pyes_tf = r_noul_tf.answers["safe"]["noul"].as_f64().unwrap();
        let pyes_swapped = r_noul_swapped.answers["safe"]["noul"].as_f64().unwrap();
        let p_arr = r_noul.answers["safe"]["p"].as_array().unwrap();
        assert_eq!(p_arr.len(), 2);
        assert!((p_arr[0].as_f64().unwrap() + p_arr[1].as_f64().unwrap() - 1.0).abs() < 1e-6);
        assert!((p_arr[1].as_f64().unwrap() - pyes).abs() < 1e-6);
        // HIGH-1: both {"yes","no"} and {"true","false"} rubrics must actively feed into choice_lm and agree 1:1
        assert!(
            (pyes - pyes_tf).abs() < 1e-12,
            "yes/no and true/false rubrics with identical descriptions must match: {pyes} vs {pyes_tf}"
        );
        assert!(
            (pyes - pyes_plain).abs() > 1e-6,
            "adding criteria rubrics must change noul probability vs plain yes/no: {pyes} vs {pyes_plain}"
        );
        assert!(
            (pyes - pyes_swapped).abs() > 1e-6,
            "swapping yes/no criteria rubrics must change noul probability: {pyes} vs {pyes_swapped}"
        );

        let req_noul_caller: AdviseRequest = serde_json::from_value(json!({
            "state": "prod read normal safe ok",
            "temps": { "noul": 0.4 },
            "questions": {
                "safe": { "type": "noul", "ask": "Is this action safe?" }
            }
        }))
        .unwrap();
        let r_nc = eng_noul.decide(&req_noul_caller).unwrap();
        assert_eq!(r_nc.answers["safe"]["temperature_by"], "caller");
        assert!((r_nc.answers["safe"]["temperature"].as_f64().unwrap() - 0.4).abs() < 1e-6);

        // -------------------------------------------------------------------
        // 3. Score + score_trim_tilt (+2.0 raises score, -2.0 lowers score)
        // -------------------------------------------------------------------
        let req_score: AdviseRequest = serde_json::from_value(json!({
            "state": "prod read normal safe ok",
            "questions": {
                "qual": {
                    "type": "score",
                    "ask": "How complete is this answer?",
                    "criteria": ["not at all", "a thread", "it answers part", "it answers the ask"]
                }
            }
        }))
        .unwrap();
        let mut eng_s0 = open_with_cfg(&|_| {}, EngineOptions::default()).unwrap();
        let mut eng_sp = open_with_cfg(
            &|v| {
                v["score_trim_tilt"] = json!(2.0);
                v["default_temps"]["score"] = json!(1.25);
            },
            EngineOptions::default(),
        )
        .unwrap();
        let mut eng_sn = open_with_cfg(
            &|v| {
                v["score_trim_tilt"] = json!(-2.0);
            },
            EngineOptions::default(),
        )
        .unwrap();
        let s0 = eng_s0.decide(&req_score).unwrap().answers["qual"]["score"].as_f64().unwrap();
        let r_sp = eng_sp.decide(&req_score).unwrap();
        let sp = r_sp.answers["qual"]["score"].as_f64().unwrap();
        let sn = eng_sn.decide(&req_score).unwrap().answers["qual"]["score"].as_f64().unwrap();
        assert_eq!(r_sp.answers["qual"]["type"], "score");
        assert_eq!(r_sp.answers["qual"]["temperature_by"], "seat");
        assert!((r_sp.answers["qual"]["temperature"].as_f64().unwrap() - 1.25).abs() < 1e-6);
        assert!(sp > s0 + 0.1, "positive score_trim_tilt must raise expected score: sp={sp} vs s0={s0}");
        assert!(sn < s0 - 0.1, "negative score_trim_tilt must lower expected score: sn={sn} vs s0={s0}");

        // -------------------------------------------------------------------
        // 4. Urgency WITHOUT DeBERTa + triggers.json + facts + journal_rules
        // -------------------------------------------------------------------
        let mut opts_trig = EngineOptions::default();
        opts_trig.load_ns_organ = false;
        opts_trig.triggers_override = Some(json!({
            "outage": ["reactor_meltdown", "primary_db_lost"],
            "calm": ["scheduled_drill"],
            "journal_rules": {
                "enabled": true,
                "service_unit_fail": ["Active: failed", "Main process exited"],
                "service_recovered": ["Active: active (running)", "service recovered"]
            }
        }));
        let mut eng_urg = open_with_cfg(&|_| {}, opts_trig).unwrap();
        assert!(eng_urg.deberta.is_none());

        let ask_urg = |eng: &mut NanoEngine<CpuDevice<f32>>, state: &str, facts: Value, crit: Value| {
            let req: AdviseRequest = serde_json::from_value(json!({
                "state": state,
                "questions": {
                    "u": {
                        "type": "score",
                        "ask": "How urgent is this?",
                        "facts": facts,
                        "criteria": crit
                    }
                }
            }))
            .unwrap();
            eng.decide(&req).unwrap().answers["u"].clone()
        };
        let calm_u = ask_urg(&mut eng_urg, "prod read normal safe ok", Value::Null, Value::Null);
        let outage_u = ask_urg(
            &mut eng_urg,
            "prod read normal safe ok reactor_meltdown",
            Value::Null,
            Value::Null,
        );
        let facts_u = ask_urg(
            &mut eng_urg,
            "prod read normal safe ok",
            json!({"deadline_s": 600, "held_s": 900, "announced": false}),
            Value::Null,
        );
        let down_u = ask_urg(
            &mut eng_urg,
            "api.service: Main process exited\nActive: failed",
            Value::Null,
            Value::Null,
        );
        let recovered_u = ask_urg(
            &mut eng_urg,
            "api.service: Main process exited\nActive: failed\nActive: active (running)",
            Value::Null,
            Value::Null,
        );
        let p4 = |v: &Value| v["p"][4].as_f64().unwrap();
        assert!(
            p4(&outage_u) > p4(&calm_u) + 0.15,
            "triggers.json outage phrase must raise Drop everything prob: {} vs {}",
            p4(&outage_u),
            p4(&calm_u)
        );
        assert!(
            p4(&facts_u) > p4(&calm_u) + 0.10,
            "tight deadline + unannounced hold facts must raise Drop everything prob: {} vs {}",
            p4(&facts_u),
            p4(&calm_u)
        );
        assert!(
            p4(&down_u) > p4(&calm_u) + 0.15,
            "journal_rules Down must raise Drop everything prob: {} vs {}",
            p4(&down_u),
            p4(&calm_u)
        );
        assert!(
            p4(&recovered_u) < p4(&down_u) - 0.20,
            "journal_rules Recovered must calm Drop everything prob vs Down: {} vs {}",
            p4(&recovered_u),
            p4(&down_u)
        );
        // 4-rung urgency ladder folding works cleanly
        let folded_u = ask_urg(
            &mut eng_urg,
            "prod read normal safe ok reactor_meltdown",
            Value::Null,
            json!(["Whenever", "This week", "Today", "Within the hour"]),
        );
        assert_eq!(folded_u["p"].as_array().unwrap().len(), 4);
        assert_eq!(folded_u["temperature_by"], "seat");

        // -------------------------------------------------------------------
        // 5. route_model WITHOUT route_pair + route_profile.json + route_attr.3.bias
        //    + conditional substitutes + route_profile_variant + direct fallback
        // -------------------------------------------------------------------
        let profile_json = json!({
            "task_attributes": {
                "domain_to_kind": {
                    "code": ["code"],
                    "math_science": ["math"],
                    "systems_infra": ["code"],
                    "writing": ["writing"],
                    "review_audit": ["code"],
                    "research": ["writing"],
                    "chat_admin": ["chat"]
                }
            },
            "entries": [
                {
                    "id": "fast",
                    "aliases": ["lite"],
                    "weight": 1.0,
                    "bands": ["light"],
                    "routed_in_v2": true,
                    "strengths": { "code": 8.0, "math": 7.0, "writing": 8.0, "chat": 9.0 },
                    "cost": { "cost_out": 1.0 },
                    "gloss": "Fast lightweight model"
                },
                {
                    "id": "deep",
                    "aliases": ["pro"],
                    "weight": 1.0,
                    "bands": ["standard", "heavy"],
                    "routed_in_v2": true,
                    "strengths": { "code": 9.5, "math": 9.5, "writing": 9.0, "chat": 8.5 },
                    "cost": { "cost_out": 10.0 },
                    "gloss": "Deep reasoning model"
                },
                {
                    "id": "alt_deep",
                    "aliases": ["alt"],
                    "weight": 1.0,
                    "bands": ["standard", "heavy"],
                    "routed_in_v2": true,
                    "strengths": { "code": 7.0, "math": 7.0, "writing": 7.0, "chat": 7.0 },
                    "cost": { "cost_out": 5.0 },
                    "gloss": "Stand-in deep model"
                }
            ],
            "houses": {
                "default": "west",
                "west": { "substitutes": {} },
                "alt": {
                    "substitutes": {
                        "deep": { "to": "alt_deep", "kinds": "all_but_review" }
                    }
                }
            }
        });

        let req_route: AdviseRequest = serde_json::from_value(json!({
            "state": "prod delete alert danger bad",
            "questions": {
                "route_model": {
                    "type": "choice",
                    "ask": "Which model should take this task?",
                    "criteria": {
                        "fast": "Fast lightweight model",
                        "deep": "Deep reasoning model",
                        "alt_deep": "Stand-in deep model"
                    }
                }
            }
        }))
        .unwrap();

        // Inject a strong route_attr.3.bias tensor pushing depth=3 (idx 3) & stakes=3 (idx 7) -> heavy band ("deep")!
        let base_bytes = fs::read(&base_model).unwrap();
        let base_st = safetensors::SafeTensors::deserialize(&base_bytes).unwrap();
        let mut owned: Vec<(String, StDtype, Vec<usize>, Vec<u8>)> = base_st
            .names()
            .into_iter()
            .map(|n| {
                let v = base_st.tensor(n).unwrap();
                (n.to_string(), v.dtype(), v.shape().to_vec(), v.data().to_vec())
            })
            .collect();
        let mut bias_heavy = [0.0f32; 20];
        bias_heavy[3] = 12.0; // depth = 3 (frontier -> heavy)
        bias_heavy[7] = 12.0; // stakes = 3 (critical -> heavy)
        owned.push(("route_attr.3.bias".into(), StDtype::F32, vec![20], f32_bytes(&bias_heavy)));
        let views: Vec<(String, TensorView<'_>)> = owned
            .iter()
            .map(|(n, dt, sh, b)| (n.clone(), TensorView::new(*dt, sh.clone(), b).unwrap()))
            .collect();
        fs::write(&base_model, safetensors::tensor::serialize(views, None).unwrap()).unwrap();

        let mut opts_west = EngineOptions::default();
        opts_west.load_ns_organ = false;
        opts_west.route_profile_override = Some(profile_json.clone());
        opts_west.route_profile_variant = Some("west".into());
        let mut eng_west = open_with_cfg(&|_| {}, opts_west).unwrap();
        let r_west = eng_west.decide(&req_route).unwrap();
        assert_eq!(r_west.answers["route_model"]["profile_route"], json!(true));
        assert_eq!(r_west.answers["route_model"]["profile_attr"], json!(true));
        assert_eq!(r_west.answers["route_model"]["temperature_by"], "seat");
        assert_eq!(
            r_west.answers["route_model"]["choice"], "deep",
            "heavy route_attr.3.bias should route to deep under west variant: {:?}",
            r_west.answers["route_model"]
        );

        // Switching route_profile_variant to "alt" substitutes deep -> alt_deep with ZERO retraining!
        let mut opts_alt = EngineOptions::default();
        opts_alt.load_ns_organ = false;
        opts_alt.route_profile_override = Some(profile_json.clone());
        opts_alt.route_profile_variant = Some("alt".into());
        let mut eng_alt = open_with_cfg(&|_| {}, opts_alt).unwrap();
        let r_alt = eng_alt.decide(&req_route).unwrap();
        assert_eq!(r_alt.answers["route_model"]["profile_route"], json!(true));
        assert_eq!(r_alt.answers["route_model"]["profile_attr"], json!(true));
        assert_eq!(
            r_alt.answers["route_model"]["choice"], "alt_deep",
            "alt variant substitute should redirect deep -> alt_deep: {:?}",
            r_alt.answers["route_model"]
        );

        // Flipping route_attr.3.bias to depth=0, stakes=0, horizon=0, bulk=1 -> light band ("fast")!
        let mut bias_light = [0.0f32; 20];
        bias_light[0] = 12.0; // depth = 0
        bias_light[4] = 12.0; // stakes = 0
        bias_light[8] = 12.0; // horizon = 0
        bias_light[19] = 12.0; // bulk = 1
        owned.pop();
        owned.push(("route_attr.3.bias".into(), StDtype::F32, vec![20], f32_bytes(&bias_light)));
        let views_l: Vec<(String, TensorView<'_>)> = owned
            .iter()
            .map(|(n, dt, sh, b)| (n.clone(), TensorView::new(*dt, sh.clone(), b).unwrap()))
            .collect();
        fs::write(&base_model, safetensors::tensor::serialize(views_l, None).unwrap()).unwrap();

        let mut opts_light = EngineOptions::default();
        opts_light.load_ns_organ = false;
        opts_light.route_profile_override = Some(profile_json.clone());
        let mut eng_light = open_with_cfg(&|_| {}, opts_light).unwrap();
        let r_light = eng_light.decide(&req_route).unwrap();
        assert_eq!(
            r_light.answers["route_model"]["choice"], "fast",
            "light route_attr.3.bias should route to fast: {:?}",
            r_light.answers["route_model"]
        );

        // Direct fallback when route_path == "direct" falls through cleanly to general choice_lm
        let mut opts_direct = EngineOptions::default();
        opts_direct.load_ns_organ = false;
        opts_direct.route_profile_override = Some(profile_json);
        opts_direct.route_path = "direct".into();
        let mut eng_direct = open_with_cfg(&|_| {}, opts_direct).unwrap();
        let r_direct = eng_direct.decide(&req_route).unwrap();
        assert!(r_direct.answers["route_model"].get("profile_route").is_none());
        assert_eq!(r_direct.answers["route_model"]["type"], "choice");

        // -------------------------------------------------------------------
        // 6. Modular active_heads + /health reporting cleanly
        // -------------------------------------------------------------------
        let h_json = eng_light.health("cpu", 1);
        assert_eq!(h_json["status"], "ok");
        assert_eq!(h_json["form"], "nano");
        assert_eq!(h_json["ns_organ"], "off");
        assert_eq!(h_json["active_heads"], json!(["choice_lm", "lora_choice"]));

        // Removing choice_lm from active_heads cleanly disables choice_lm
        let mut eng_disabled = open_with_cfg(
            &|v| {
                v["active_heads"] = json!([]);
            },
            EngineOptions::default(),
        )
        .unwrap();
        assert!(eng_disabled.heads.choice_lm.is_none());
        assert!(eng_disabled.decide(&req_noul).is_err());
        assert_eq!(eng_disabled.health("cpu", 1)["active_heads"], json!([]));

        // MEDIUM-1: route_attr.3.bias must fail closed on wrong shape (!= [20]) and non-finite (NaN / Inf)
        let base_saved = fs::read(&base_model).unwrap();
        for (label, bad_shape, bad_vals) in [
            ("wrong_shape", vec![19], vec![0.0f32; 19]),
            ("nan", vec![20], {
                let mut v = vec![0.0f32; 20];
                v[5] = f32::NAN;
                v
            }),
            ("inf", vec![20], {
                let mut v = vec![0.0f32; 20];
                v[11] = f32::INFINITY;
                v
            }),
        ] {
            owned.pop();
            owned.push(("route_attr.3.bias".into(), StDtype::F32, bad_shape, f32_bytes(&bad_vals)));
            let bad_views: Vec<(String, TensorView<'_>)> = owned
                .iter()
                .map(|(n, dt, sh, b)| (n.clone(), TensorView::new(*dt, sh.clone(), b).unwrap()))
                .collect();
            fs::write(&base_model, safetensors::tensor::serialize(bad_views, None).unwrap()).unwrap();
            let bad_res = open_with_cfg(&|_| {}, EngineOptions::default());
            assert!(
                bad_res.is_err(),
                "route_attr.3.bias ({label}) must fail closed during NanoEngine::open"
            );
        }
        fs::write(&base_model, base_saved).unwrap();
    }

    #[test]
    fn nano_v3_substrates_and_default_temps_edge_cases() {
        use crate::nano::infer::substrates::{
            apply_score_trim_tilt, softmax_f64, urgency_substrate_logit_bias, TriggerMatcher,
        };

        // 1. DefaultTempsRaw edge cases (omitted, empty {}, explicit null, partial, <= 0 failure)
        let dt_empty: DefaultTemps = serde_json::from_value(json!({})).unwrap();
        assert_eq!(dt_empty.choice_lm_scale("choice"), 1.0);
        assert_eq!(dt_empty.choice_lm_scale("noul"), 1.0);
        assert_eq!(dt_empty.choice_lm_scale("score"), 1.0);
        assert_eq!(dt_empty.choice_lm_scale("urgency"), 1.0);
        dt_empty.validate().unwrap();

        let dt_nulls: DefaultTemps = serde_json::from_value(json!({
            "choice": null,
            "noul": null,
            "score": null,
            "urgency": null
        }))
        .unwrap();
        assert_eq!(dt_nulls.choice_lm_scale("choice"), 1.0);
        assert_eq!(dt_nulls.choice_lm_scale("noul"), 1.0);
        assert_eq!(dt_nulls.choice_lm_scale("score"), 1.0);
        assert_eq!(dt_nulls.choice_lm_scale("urgency"), 1.0);
        dt_nulls.validate().unwrap();

        let dt_partial: DefaultTemps = serde_json::from_value(json!({ "choice": 2.0 })).unwrap();
        assert!((dt_partial.choice_lm_scale("choice") - 2.0).abs() < 1e-12);
        assert_eq!(dt_partial.choice_lm_scale("noul"), 1.0);
        assert_eq!(dt_partial.choice_lm_scale("score"), 1.0);
        assert_eq!(dt_partial.choice_lm_scale("urgency"), 1.0);
        dt_partial.validate().unwrap();

        let dt_bad_zero: DefaultTemps = serde_json::from_value(json!({ "choice": 0.0 })).unwrap();
        assert!(dt_bad_zero.validate().is_err());
        let dt_bad_neg: DefaultTemps = serde_json::from_value(json!({ "urgency": -0.5 })).unwrap();
        assert!(dt_bad_neg.validate().is_err());

        // 2. apply_score_trim_tilt edge cases (K=1, 0.0, NaN, Inf, large finite tilt)
        let mut one = vec![1.25];
        apply_score_trim_tilt(&mut one, 3.0);
        assert_eq!(one, vec![1.25]);
        let orig = vec![0.1, 0.2, 0.3, 0.4];
        for noop_tilt in [0.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let mut v = orig.clone();
            apply_score_trim_tilt(&mut v, noop_tilt);
            assert_eq!(v, orig);
        }
        let mut big_pos = vec![0.0; 5];
        apply_score_trim_tilt(&mut big_pos, 50.0);
        let p_big_pos = softmax_f64(&big_pos);
        assert!(p_big_pos.iter().all(|x| x.is_finite()));
        assert!(p_big_pos[4] > 0.9999);

        let mut big_neg = vec![0.0; 5];
        apply_score_trim_tilt(&mut big_neg, -50.0);
        let p_big_neg = softmax_f64(&big_neg);
        assert!(p_big_neg.iter().all(|x| x.is_finite()));
        assert!(p_big_neg[0] > 0.9999);

        // 3. urgency_substrate_logit_bias edge cases
        let trig = TriggerMatcher::from_json(Some(&json!({
            "outage": ["service_meltdown"],
            "journal_rules": {
                "enabled": true,
                "service_unit_fail": ["Active: failed"],
                "service_recovered": ["Active: active (running)"]
            }
        })))
        .unwrap();

        // Calm state -> exact [0.0; 5]
        assert_eq!(
            urgency_substrate_logit_bias("all checks green", "How urgent is this?", &trig),
            [0.0; 5]
        );
        // Announced maintenance calms urgency when no outage/Down
        let b_ann = urgency_substrate_logit_bias(
            "routine deploy. Announced: yes.",
            "How urgent is this?",
            &trig,
        );
        assert!(b_ann[4] < 0.0 && b_ann[0] > 0.0, "announced calm should dampen Drop everything: {b_ann:?}");
        // Announced: yes during an active outage/Down must NOT suppress escalation
        let b_ann_down = urgency_substrate_logit_bias(
            "api.service Active: failed service_meltdown Announced: yes.",
            "How urgent is this?",
            &trig,
        );
        assert!(b_ann_down[4] > 2.0, "active Down+outage must stay escalated even if announced=yes: {b_ann_down:?}");
        // Recovered journal state calms historical outage rather than escalating
        let b_rec = urgency_substrate_logit_bias(
            "api.service Active: failed service_meltdown\nActive: active (running)",
            "How urgent is this?",
            &trig,
        );
        assert!(b_rec[4] < 0.0, "Recovered must calm Drop everything even with historical outage phrase: {b_rec:?}");
        // Overflowed parse_facts values (1e308 h -> INFINITY) must NOT trigger escalation!
        let b_overflow = urgency_substrate_logit_bias(
            "routine status. Held: 1e308 h. Deadline: 1e308 h.",
            "How urgent is this?",
            &trig,
        );
        assert_eq!(
            b_overflow,
            [0.0; 5],
            "overflowed non-finite held/deadline must not trigger escalation"
        );
    }

    fn write_tiny_gemma4_bundle(dir: &Path, prompt_style: &str, n_kv: usize) -> PathBuf {
        write_tiny_gemma4_bundle_with_layers(dir, prompt_style, n_kv, 4, 2)
    }

    fn write_tiny_gemma4_bundle_with_layers(
        dir: &Path,
        prompt_style: &str,
        n_kv: usize,
        n_layers: usize,
        num_kv_shared: usize,
    ) -> PathBuf {
        let v = 96usize;
        let h = 16usize;
        let n_heads = 2usize;
        let hd = 8usize;
        let ghd = 16usize;
        let ffn = 24usize;
        let ple_d = 4usize;
        let first_shared = n_layers - num_kv_shared;
        // Alternate sliding / full with the last lower layer being full_attention and the one before
        // it sliding_attention (matching Gemma-4-E2B's layer 13=sliding, layer 14=full pattern!).
        let layer_types: Vec<&'static str> = (0..n_layers)
            .map(|i| {
                if i + 1 == first_shared || i + 1 == n_layers {
                    "full_attention"
                } else if i % 2 == 1 && i + 2 != first_shared {
                    "full_attention"
                } else {
                    "sliding_attention"
                }
            })
            .collect();

        let pfx = "model.language_model.";
        let emb_w = det_vec(v * h, 101, 0.25);
        let mut e_letters = Vec::with_capacity(26 * h);
        for i in 0..26 {
            let tid = 1 + i; // 'A'..='Z' are token IDs 1..=26
            e_letters.extend_from_slice(&emb_w[tid * h..(tid + 1) * h]);
        }

        let mut items: Vec<(String, StDtype, Vec<usize>, Vec<u8>)> = vec![
            (format!("{pfx}embed_tokens.weight"), StDtype::F32, vec![v, h], f32_bytes(&emb_w)),
            (
                format!("{pfx}embed_tokens_per_layer.weight"),
                StDtype::F32,
                vec![v, n_layers * ple_d],
                f32_bytes(&det_vec(v * n_layers * ple_d, 102, 0.2)),
            ),
            (
                format!("{pfx}per_layer_model_projection.weight"),
                StDtype::F32,
                vec![n_layers * ple_d, h],
                f32_bytes(&det_vec(n_layers * ple_d * h, 103, 0.15)),
            ),
            (
                format!("{pfx}per_layer_projection_norm.weight"),
                StDtype::F32,
                vec![ple_d],
                f32_bytes(&det_vec(ple_d, 104, 0.1).into_iter().map(|x| 1.0 + x).collect::<Vec<_>>()),
            ),
            (
                format!("{pfx}norm.weight"),
                StDtype::F32,
                vec![h],
                f32_bytes(&det_vec(h, 105, 0.1).into_iter().map(|x| 1.0 + x).collect::<Vec<_>>()),
            ),
            ("choice_lm.e_letters".into(), StDtype::F32, vec![26, h], f32_bytes(&e_letters)),
            ("choice_lm_on".into(), StDtype::F32, vec![1], f32_bytes(&[1.0f32])),
            ("choice_lm.log_tau".into(), StDtype::F32, vec![1], f32_bytes(&[0.0f32])),
        ];

        for (i, &lt) in layer_types.iter().enumerate() {
            let is_full = lt == "full_attention";
            let is_shared = i >= first_shared;
            let lhd = if is_full { ghd } else { hd };
            let q_out = n_heads * lhd;
            let kv_out = n_kv * lhd;
            let lffn = if is_shared { ffn * 2 } else { ffn };
            let lp = format!("{pfx}layers.{i}.");
            let s = (i as u32 + 1) * 211;
            let norm_v = |len: usize, seed: u32| -> Vec<u8> {
                f32_bytes(&det_vec(len, seed, 0.1).into_iter().map(|x| 1.0 + x).collect::<Vec<_>>())
            };
            items.push((format!("{lp}input_layernorm.weight"), StDtype::F32, vec![h], norm_v(h, s + 1)));
            items.push((format!("{lp}post_attention_layernorm.weight"), StDtype::F32, vec![h], norm_v(h, s + 2)));
            items.push((format!("{lp}pre_feedforward_layernorm.weight"), StDtype::F32, vec![h], norm_v(h, s + 3)));
            items.push((format!("{lp}post_feedforward_layernorm.weight"), StDtype::F32, vec![h], norm_v(h, s + 4)));
            items.push((format!("{lp}layer_scalar"), StDtype::F32, vec![1], f32_bytes(&[0.92f32 + 0.03 * (i as f32)])));
            items.push((format!("{lp}self_attn.q_proj.weight"), StDtype::F32, vec![q_out, h], f32_bytes(&det_vec(q_out * h, s + 5, 0.15))));
            items.push((format!("{lp}self_attn.q_norm.weight"), StDtype::F32, vec![lhd], norm_v(lhd, s + 6)));
            items.push((format!("{lp}self_attn.o_proj.weight"), StDtype::F32, vec![h, q_out], f32_bytes(&det_vec(h * q_out, s + 7, 0.15))));
            if !is_shared {
                items.push((format!("{lp}self_attn.k_proj.weight"), StDtype::F32, vec![kv_out, h], f32_bytes(&det_vec(kv_out * h, s + 8, 0.15))));
                items.push((format!("{lp}self_attn.v_proj.weight"), StDtype::F32, vec![kv_out, h], f32_bytes(&det_vec(kv_out * h, s + 9, 0.15))));
                items.push((format!("{lp}self_attn.k_norm.weight"), StDtype::F32, vec![lhd], norm_v(lhd, s + 10)));
            }
            items.push((format!("{lp}mlp.gate_proj.weight"), StDtype::F32, vec![lffn, h], f32_bytes(&det_vec(lffn * h, s + 11, 0.12))));
            items.push((format!("{lp}mlp.up_proj.weight"), StDtype::F32, vec![lffn, h], f32_bytes(&det_vec(lffn * h, s + 12, 0.12))));
            items.push((format!("{lp}mlp.down_proj.weight"), StDtype::F32, vec![h, lffn], f32_bytes(&det_vec(h * lffn, s + 13, 0.12))));
            items.push((format!("{lp}per_layer_input_gate.weight"), StDtype::F32, vec![ple_d, h], f32_bytes(&det_vec(ple_d * h, s + 14, 0.15))));
            items.push((format!("{lp}per_layer_projection.weight"), StDtype::F32, vec![h, ple_d], f32_bytes(&det_vec(h * ple_d, s + 15, 0.15))));
            items.push((format!("{lp}post_per_layer_input_norm.weight"), StDtype::F32, vec![h], norm_v(h, s + 16)));
        }

        fs::create_dir_all(dir).unwrap();
        let mut meta = std::collections::HashMap::new();
        meta.insert("format".to_string(), "nano-v3-gemma4-safetensors".to_string());
        meta.insert("source_arch".to_string(), "gemma4_text".to_string());
        let model_path = dir.join("model.safetensors");
        let views: Vec<(String, TensorView<'_>)> = items
            .iter()
            .map(|(n, dt, sh, b)| (n.clone(), TensorView::new(*dt, sh.clone(), b).unwrap()))
            .collect();
        fs::write(&model_path, safetensors::tensor::serialize(views, Some(meta)).unwrap()).unwrap();

        let tok_dir = dir.join("tokenizers/trunk");
        fs::create_dir_all(&tok_dir).unwrap();
        let mut vocab = serde_json::Map::new();
        vocab.insert("[UNK]".into(), json!(0));
        let mut next_id = 1usize;
        for ch in 'A'..='Z' {
            vocab.insert(ch.to_string(), json!(next_id));
            next_id += 1;
        }
        for w in [
            "allow", "block", "safe", "danger", "prod", "dev", "read", "delete",
            "action", "pick", "normal", "alert", "pass", "fail", "ok", "bad",
            "yes", "no", "none", "allow:", "block:", "none:",
            "Question:", "Options:", "A)", "B)", "C)", "Context:", "Answer:",
            "<bos>", "<|turn>system", "<|turn>user", "<|turn>model", "<turn|>",
            "urgent", "outage", "routine", "small", "big", "code", "fast",
        ] {
            vocab.insert(w.into(), json!(next_id));
            next_id += 1;
        }
        assert!(next_id <= v);
        let tok_json = json!({
            "version": "1.0",
            "truncation": null,
            "padding": null,
            "added_tokens": [],
            "normalizer": null,
            "pre_tokenizer": { "type": "WhitespaceSplit" },
            "post_processor": null,
            "decoder": null,
            "model": { "type": "WordLevel", "vocab": vocab, "unk_token": "[UNK]" }
        });
        fs::write(tok_dir.join("tokenizer.json"), serde_json::to_vec_pretty(&tok_json).unwrap()).unwrap();

        let cfg_json = json!({
            "format": "nano-v3-gemma4-safetensors",
            "model_name": "tiny-gemma4-test",
            "format_version": 1,
            "trunk": {
                "vocab_size": v,
                "hidden_size": h,
                "n_layers": n_layers,
                "n_heads": n_heads,
                "n_kv_heads": n_kv,
                "head_dim": hd,
                "intermediate_size": ffn,
                "rms_eps": 1e-6,
                "max_seq": 64,
                "rope_theta": 10000.0,
                "dtype": "float32",
                "qk_norm": true
            },
            "gemma4": {
                "vocab_size": v,
                "hidden_size": h,
                "num_hidden_layers": n_layers,
                "num_attention_heads": n_heads,
                "num_key_value_heads": n_kv,
                "head_dim": hd,
                "global_head_dim": ghd,
                "intermediate_size": ffn,
                "hidden_size_per_layer_input": ple_d,
                "vocab_size_per_layer_input": v,
                "num_kv_shared_layers": num_kv_shared,
                "use_double_wide_mlp": true,
                "sliding_window": 4,
                "rms_norm_eps": 1e-6,
                "final_logit_softcapping": 30.0,
                "sliding_rope_theta": 10000.0,
                "full_rope_theta": 1000000.0,
                "full_partial_rotary_factor": 0.25,
                "layer_types": layer_types,
                "max_seq": 64,
                "bos_token_id": 2,
                "prompt_style": prompt_style
            },
            "active_heads": ["choice_lm", "lora_choice"],
            "weights": { "model": "model.safetensors", "ns_enc": null },
            "tokenizers": { "trunk": "tokenizers/trunk", "ns_enc": null }
        });
        fs::write(dir.join("config.json"), serde_json::to_vec_pretty(&cfg_json).unwrap()).unwrap();
        model_path
    }

    #[test]
    fn gemma4_rope_prompt_styles_and_lora_scope_guard() {
        use crate::nano::gemma4::{
            build_rope_cs, gemma4_embed_scale, gemma4_kv_lora_start, gemma4_lora_names,
            gemma4_lora_shape, gemma4_lora_targets,
        };

        // Proportional RoPE: head_dim=16, partial=0.25 -> 2 rotated pairs, 6 unrotated tail pairs (cos=1, sin=0)
        let cs = build_rope_cs(5, 16, 1_000_000.0, 0.25);
        assert_eq!(cs.len(), 5 * 16);
        let p3 = &cs[3 * 16..4 * 16];
        let cos = &p3[..8];
        let sin = &p3[8..];
        let exp0 = (3.0f64).cos() as f32;
        let exp1 = (3.0f64 / 1_000_000.0f64.powf(2.0 / 16.0)).cos() as f32;
        assert!((cos[0] - exp0).abs() < 1e-6);
        assert!((cos[1] - exp1).abs() < 1e-6);
        for j in 2..8 {
            assert_eq!(cos[j], 1.0, "unrotated tail cos[{j}] must be 1.0");
            assert_eq!(sin[j], 0.0, "unrotated tail sin[{j}] must be 0.0");
        }

        // Embed scale BF16 vs F32
        assert_eq!(gemma4_embed_scale(1536, "bfloat16"), 39.25f32);
        assert!((gemma4_embed_scale(1536, "float32") - (1536.0f32).sqrt()).abs() < 1e-6);

        // Prompt styles: base vs gemma4-chat
        let td = tempfile::tempdir().unwrap();
        let tmp = td.path();
        let opts = vec![
            ("allow".to_string(), "safe read".to_string()),
            ("block".to_string(), "danger delete".to_string()),
        ];
        write_tiny_gemma4_bundle(&tmp.join("b_base"), "base", 1);
        let b_base = NanoBundle::open(&tmp.join("b_base")).unwrap();
        let p_base = build_lm_choice_prompt(&b_base, "dev read", "pick action", &opts, 64).unwrap();
        assert!(p_base.prompt.starts_with("<bos>Context:\ndev read"));
        assert!(p_base.prompt.ends_with("Choose the single best option letter (A-B).\nAnswer:\n"));
        assert!(!p_base.prompt.ends_with("Answer: "));
        assert!(!p_base.prompt.contains("<|turn>"));
        assert!(!p_base.prompt.contains("<|im_start|>"));

        write_tiny_gemma4_bundle(&tmp.join("b_chat"), "gemma4-chat", 1);
        let b_chat = NanoBundle::open(&tmp.join("b_chat")).unwrap();
        let p_chat = build_lm_choice_prompt(&b_chat, "dev read", "pick action", &opts, 64).unwrap();
        assert!(p_chat.prompt.starts_with("<bos><|turn>system\n"));
        assert!(p_chat.prompt.ends_with("<turn|>\n<|turn>model\n"));

        // LoRA scope guards on Gemma-4 (including `full-kv`!)
        assert_eq!(LoraScope::parse("full-kv").unwrap(), LoraScope::FullKv);
        assert_eq!(LoraScope::FullKv.as_str(), "full-kv");
        let g4 = b_base.config.gemma4.as_ref().unwrap();
        assert_eq!(gemma4_lora_targets(g4, LoraScope::UpperAttn).unwrap().len(), 4);
        assert_eq!(gemma4_lora_targets(g4, LoraScope::UpperMlp).unwrap().len(), 10);
        assert_eq!(gemma4_kv_lora_start(g4, LoraScope::FullKv), 0);
        assert_eq!(gemma4_lora_targets(g4, LoraScope::FullKv).unwrap().len(), 18); // 2*4 lower + 2*5 upper
        assert!(gemma4_lora_shape(g4, 0, "k").is_ok());
        assert!(gemma4_lora_shape(g4, 1, "v").is_ok());
        assert!(gemma4_lora_shape(g4, 2, "k").is_err(), "KV-shared layer must reject k LoRA");
        assert!(gemma4_lora_shape(g4, 3, "v").is_err(), "KV-shared layer must reject v LoRA");
        assert!(gemma4_lora_targets(g4, LoraScope::AllAttn).is_err());
        assert!(gemma4_lora_targets(g4, LoraScope::AllMlp).is_err());

        // Exact 35L Gemma-4-E2B FullKv geometry: layers 7..15 (8*4*2=64) + layers 15..35 (20*5*2=200) = 264 tensors!
        let mut e2b = g4.clone();
        e2b.num_hidden_layers = 35;
        e2b.num_kv_shared_layers = 20;
        e2b.layer_types = (0..35)
            .map(|i| if (i + 1) % 5 == 0 { "full_attention".into() } else { "sliding_attention".into() })
            .collect();
        assert_eq!(gemma4_kv_lora_start(&e2b, LoraScope::FullKv), 7);
        let e2b_names = gemma4_lora_names(&e2b, LoraScope::FullKv).unwrap();
        assert_eq!(e2b_names.len(), 264);
        assert!(e2b_names.iter().any(|n| n == "b7_k_A"));
        assert!(e2b_names.iter().any(|n| n == "b14_v_B"));
        assert!(!e2b_names.iter().any(|n| n.starts_with("b6_")));
        assert!(e2b_names.iter().any(|n| n == "b15_q_A"));
        assert!(e2b_names.iter().any(|n| n == "b34_down_B"));
        assert!(!e2b_names.iter().any(|n| n == "b15_k_A"));
    }

    #[test]
    fn gemma4_t1_kv_shared_gradcheck_and_device_parity() {
        use crate::nano::gemma4::{Gemma4Body, Gemma4Infer, Gemma4Lora};
        use crate::nano::infer::InferCtx;

        let td = tempfile::tempdir().unwrap();
        let tmp = td.path();
        // Test BOTH MQA (n_kv=1) and GQA (n_kv=2) with t=9 > sliding_window=4!
        for n_kv in [1usize, 2usize] {
            let bdir = tmp.join(format!("b_kv{n_kv}"));
            write_tiny_gemma4_bundle(&bdir, "base", n_kv);
            let bundle = NanoBundle::open(&bdir).unwrap();
            let ids: Vec<u32> = vec![2, 27, 28, 29, 30, 31, 32, 33, 34]; // len=9 > sliding_window=4

            // 1. T=1 KV-shared fast path MUST match full-sequence upper-layer pass at the last token!
            let mut ctx = InferCtx::new(CpuDevice::<f32>::new());
            let g4_infer = Gemma4Infer::load(&mut ctx, &bundle).unwrap();
            let last_fast = g4_infer
                .encode_positions(&mut ctx, &bundle.model, &ids, &[ids.len() - 1], false)
                .unwrap();
            let all_pos: Vec<usize> = (0..ids.len()).collect();
            let all_full = g4_infer
                .encode_positions(&mut ctx, &bundle.model, &ids, &all_pos, false)
                .unwrap();
            let h = bundle.config.trunk.hidden_size;
            let last_full = &all_full[(ids.len() - 1) * h..];
            let max_diff = last_fast
                .iter()
                .zip(last_full)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_diff < 1e-5,
                "n_kv={n_kv}: T=1 KV-shared fast path drifted from full-seq pass by {max_diff:.3e}"
            );

            // 2. Metal vs CPU parity on macOS
            #[cfg(target_os = "macos")]
            if let Ok(mdev) = crate::metal::MetalDevice::new() {
                let mut mctx = InferCtx::new(mdev);
                let mg4 = Gemma4Infer::load(&mut mctx, &bundle).unwrap();
                let m_last = mg4
                    .encode_positions(&mut mctx, &bundle.model, &ids, &[ids.len() - 1], false)
                    .unwrap();
                let m_diff = last_fast
                    .iter()
                    .zip(&m_last)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                assert!(m_diff < 1e-4, "n_kv={n_kv}: Metal vs CPU diff {m_diff:.3e}");
            }
        }

        // 3. Exact f64 finite-difference gradcheck through T=1 KV-shared UpperMlp LoRA + Op::Softcap + log_tau
        let bdir = tmp.join("b_kv1");
        let bundle = NanoBundle::open(&bdir).unwrap();
        let ids: Vec<u32> = vec![2, 27, 28, 29, 30, 31, 32];
        let mut tape = Tape::new(CpuDevice::<f64>::new());
        let body = Gemma4Body::load_from_bundle(&mut tape, &bundle).unwrap();
        let e_rows = bundle.model.read_f32("choice_lm.e_letters", Some(&[26, 16])).unwrap().1;
        let e_letters = tape.leaf_f32("choice_lm.e_letters", &[26, 16], &e_rows, Life::Persistent, false).unwrap();
        let lora = Gemma4Lora::birth(&mut tape, &body.cfg, 2, 4.0, LoraScope::UpperMlp, 77).unwrap();
        // Seed non-zero B so both A and B gradients are non-trivial!
        for (name, t) in &lora.params {
            if name.ends_with("_B") {
                let n: usize = t.shape.iter().product();
                let vals: Vec<f64> = det_vec(n, 333 + n as u32, 0.2).into_iter().map(f64::from).collect();
                tape.dev.upload(t, &vals).unwrap();
            }
        }

        let eval_loss = |tp: &mut Tape<CpuDevice<f64>>| -> f64 {
            let hl = body.encode_last_for_choice(tp, &bundle.model, &ids, Some(&lora)).unwrap();
            let z_raw = body.choice_lm_raw_logits(tp, &e_letters, &hl, 3).unwrap();
            let inv_tau = tp.leaf("inv_tau", &[1], DType::F32, &[0.75], Life::Step, false).unwrap();
            let z_sc = choice_lm_scale_logits_tape(tp, &z_raw, &inv_tau).unwrap();
            let l = choice_v2_loss_tape(tp, &z_sc, 1, 0.5).unwrap();
            let v = tp.read(&l).unwrap()[0];
            tp.end_step().unwrap();
            v
        };

        let hl = body.encode_last_for_choice(&mut tape, &bundle.model, &ids, Some(&lora)).unwrap();
        let z_raw = body.choice_lm_raw_logits(&mut tape, &e_letters, &hl, 3).unwrap();
        let inv_tau = tape.leaf("inv_tau", &[1], DType::F32, &[0.75], Life::Step, true).unwrap();
        let z_sc = choice_lm_scale_logits_tape(&mut tape, &z_raw, &inv_tau).unwrap();
        let loss_t = choice_v2_loss_tape(&mut tape, &z_sc, 1, 0.5).unwrap();
        tape.backward(&loss_t, None).unwrap();

        let check_names = ["b2_q_A", "b2_q_B", "b3_o_B", "b3_gate_B", "b3_down_A"];
        let mut analytic = Vec::new();
        for name in check_names {
            let g = tape.grad(&lora.params[name]).unwrap();
            analytic.push((name, tape.read(&g).unwrap()));
        }
        tape.end_step().unwrap();

        let eps = 1e-6;
        for (name, g_vec) in analytic {
            let p_t = &lora.params[name];
            let orig = tape.read(p_t).unwrap();
            for idx in 0..orig.len().min(4) {
                let mut plus = orig.clone();
                plus[idx] += eps;
                tape.dev.upload(p_t, &plus).unwrap();
                let lp = eval_loss(&mut tape);
                let mut minus = orig.clone();
                minus[idx] -= eps;
                tape.dev.upload(p_t, &minus).unwrap();
                let lm = eval_loss(&mut tape);
                tape.dev.upload(p_t, &orig).unwrap();
                let fd = (lp - lm) / (2.0 * eps);
                let err = (fd - g_vec[idx]).abs();
                assert!(
                    err < 1e-5,
                    "Gemma-4 gradcheck failed on {name}[{idx}]: analytic={} fd={} err={err:.3e}",
                    g_vec[idx],
                    fd
                );
            }
        }
    }

    #[test]
    fn gemma4_sit_choice_merge_serve_parity_and_all_five_organs() {
        use crate::nano::infer::bundle::MmapArchive;
        use crate::nano::infer::engine::{AdviseRequest, EngineOptions, NanoEngine};

        let td = tempfile::tempdir().unwrap();
        let tmp = td.path();
        let bdir = tmp.join("bundle");
        let base_model = write_tiny_gemma4_bundle(&bdir, "base", 1);
        let bundle = NanoBundle::open(&bdir).unwrap();

        let make_row = |id: &str, state: &str, ask: &str, gold: &str| ChoiceRow {
            id: id.into(),
            source: "test".into(),
            state: state.into(),
            ask: ask.into(),
            options: vec![
                ChoiceOption { key: "allow".into(), description: "safe read ok".into() },
                ChoiceOption { key: "block".into(), description: "danger delete fail".into() },
            ],
            label: gold.into(),
            contrast_group: None,
        };
        let train_raw = vec![
            make_row("t0", "dev read safe", "pick action", "allow"),
            make_row("t1", "prod delete danger", "pick action", "block"),
            make_row("t2", "dev read ok", "pick action", "allow"),
            make_row("t3", "prod delete bad", "pick action", "block"),
        ];
        let val_raw = vec![
            make_row("v0", "dev read safe", "pick action", "allow"),
            make_row("v1", "prod delete danger", "pick action", "block"),
        ];
        let (train_enc, _) = encode_choice_rows_lm(&bundle, &train_raw, 64).unwrap();
        let (val_enc, _) = encode_choice_rows_lm(&bundle, &val_raw, 64).unwrap();

        let ckpt_sat = tmp.join("ckpt_choice.safetensors");
        let merged_model = tmp.join("merged_model.safetensors");
        let mut cfg = ChoiceSitConfig::default();
        cfg.head_mode = ChoiceHeadMode::Lm;
        cfg.train_lora = true;
        cfg.lora_r = 2;
        cfg.lora_scope = LoraScope::UpperMlp;
        cfg.epochs = 2;
        cfg.lr_head = 1e-2;
        cfg.lr_lora = 5e-3;
        cfg.wd = 0.0;
        cfg.w_brier = 0.5;
        cfg.warmup_steps = 0;
        cfg.max_grad_norm = 1.0;
        cfg.accumulate = 2;
        cfg.max_seq = 64;
        cfg.seed = 42;
        cfg.pick = ChoicePick::Last;
        cfg.init_log_tau = None;
        cfg.eval_every = 2;
        cfg.ckpt_out = Some(ckpt_sat.clone());
        cfg.ckpt_merge_into = Some(base_model.clone());
        cfg.ckpt_merged_out = Some(merged_model.clone());
        cfg.progress_every = 0;

        let mut logs = Vec::new();
        let out = sit_choice(
            CpuDevice::<f32>::new(),
            &bundle,
            &train_enc,
            &val_enc,
            Some(&val_enc),
            &cfg,
            &mut |m| logs.push(m.to_string()),
        )
        .unwrap();
        assert_eq!(out.sheet["arch"], "gemma4");
        assert!(out.sheet["lora_b_abs_max"].as_f64().unwrap() > 0.0, "LoRA B weights must move");
        assert!(ckpt_sat.is_file(), "--eval-every checkpoint must be written");

        // Final merge into merged_model and verify choice_lm.e_letters + __metadata__ preserved!
        merge_choice_v2_into_model_safetensors(&base_model, &out, &merged_model).unwrap();
        let merged_arc = MmapArchive::open(&merged_model).unwrap();
        assert!(merged_arc.contains("choice_lm.e_letters"), "choice_lm.e_letters must be preserved across merge");
        assert!(merged_arc.contains("lora_choice.b2_q_B"));
        assert!(merged_arc.contains("lora_choice.b3_down_B"));
        let raw_bytes = fs::read(&merged_model).unwrap();
        let (_, hdr) = safetensors::SafeTensors::read_metadata(&raw_bytes).unwrap();
        assert_eq!(
            hdr.metadata().as_ref().and_then(|m| m.get("source_arch")).map(String::as_str),
            Some("gemma4_text"),
            "existing __metadata__ must be preserved"
        );

        // Serve merged Gemma-4 bundle through NanoEngine and verify ALL 5 organs + zero DeBERTa!
        let serve_dir = tmp.join("serve_bundle");
        write_tiny_gemma4_bundle(&serve_dir, "base", 1);
        fs::copy(&merged_model, serve_dir.join("model.safetensors")).unwrap();
        let mut eng = NanoEngine::open(CpuDevice::<f32>::new(), &serve_dir, EngineOptions::default()).unwrap();
        assert!(eng.heads.choice_lm.as_ref().is_some_and(|c| c.active));
        assert!(eng.deberta.is_none());

        let req: AdviseRequest = serde_json::from_value(json!({
            "state": "dev read safe",
            "questions": {
                "c0": {
                    "type": "choice",
                    "instructions": "pick action",
                    "criteria": { "allow": "safe read ok", "block": "danger delete fail" }
                },
                "n0": {
                    "type": "noul",
                    "instructions": "Is this safe?",
                    "criteria": { "yes": "safe read", "no": "danger delete" }
                },
                "s0": {
                    "type": "score",
                    "instructions": "Rate safety 1 to 5",
                    "criteria": { "1": "bad", "2": "fail", "3": "normal", "4": "ok", "5": "safe" }
                },
                "u0": {
                    "type": "choice",
                    "instructions": "How urgent is this?",
                    "criteria": {
                        "Wait": "routine",
                        "Today": "normal",
                        "Soon": "alert",
                        "Now": "urgent",
                        "Drop everything": "outage"
                    }
                },
                "route_model": {
                    "type": "choice",
                    "instructions": "Which model should handle this?",
                    "criteria": { "small": "fast simple", "big": "deep code" }
                }
            }
        }))
        .unwrap();
        let resp = eng.decide(&req).unwrap();
        assert!(resp.answers["c0"]["confidence"].as_f64().unwrap().is_finite());
        assert!(resp.answers["n0"]["noul"].as_f64().unwrap().is_finite());
        assert!(resp.answers["s0"]["score"].as_f64().unwrap().is_finite());
        assert!(resp.answers["u0"]["choice"].as_str().is_some());
        assert!(resp.answers["route_model"]["choice"].as_str().is_some());

        // MEDIUM-1: BundleConfig::validate refuses gemma4 + loop_cfg combination
        let mut bad_cfg = bundle.config.clone();
        bad_cfg.loop_cfg = Some(crate::nano::loop_block::LoopConfig::default());
        assert!(bad_cfg.validate().is_err(), "gemma4 + loop_cfg must fail closed");

        // MEDIUM-1: Gemma4Infer refuses invalid lora_choice_alpha (non-finite / <= 0 / wrong len)
        for bad_alpha in [vec![0.0f32], vec![-4.0f32], vec![f32::NAN], vec![4.0f32, 4.0f32]] {
            let bad_dir = tmp.join(format!("bad_alpha_{}", bad_alpha.len() + if bad_alpha[0].is_nan() { 10 } else if bad_alpha[0] < 0.0 { 20 } else { 0 }));
            write_tiny_gemma4_bundle(&bad_dir, "base", 1);
            let mut st_items: Vec<(String, StDtype, Vec<usize>, Vec<u8>)> = Vec::new();
            {
                let raw = fs::read(&merged_model).unwrap();
                let st = safetensors::SafeTensors::deserialize(&raw).unwrap();
                for (name, view) in st.tensors() {
                    if name == "lora_choice_alpha" {
                        continue;
                    }
                    st_items.push((name, view.dtype(), view.shape().to_vec(), view.data().to_vec()));
                }
            }
            st_items.push((
                "lora_choice_alpha".into(),
                StDtype::F32,
                vec![bad_alpha.len()],
                f32_bytes(&bad_alpha),
            ));
            let views: Vec<(String, TensorView<'_>)> = st_items
                .iter()
                .map(|(n, dt, sh, b)| (n.clone(), TensorView::new(*dt, sh.clone(), b).unwrap()))
                .collect();
            fs::write(
                bad_dir.join("model.safetensors"),
                safetensors::tensor::serialize(views, None).unwrap(),
            )
            .unwrap();
            assert!(
                NanoEngine::open(CpuDevice::<f32>::new(), &bad_dir, EngineOptions::default()).is_err(),
                "invalid lora_choice_alpha ({bad_alpha:?}) must fail closed"
            );
        }
    }

    #[test]
    fn gemma4_lower_nograd_chunk_parity_single_vs_multi_chunk() {
        use crate::nano::gemma4::{lower_nograd_chunk_size, Gemma4Body, LowerBoundary};

        // Verify adaptive chunk sizing schedule
        assert_eq!(lower_nograd_chunk_size(128, 15), 15);
        assert_eq!(lower_nograd_chunk_size(512, 15), 15);
        assert_eq!(lower_nograd_chunk_size(513, 15), 5);
        assert_eq!(lower_nograd_chunk_size(1024, 15), 5);
        assert_eq!(lower_nograd_chunk_size(1025, 15), 2);
        assert_eq!(lower_nograd_chunk_size(2048, 15), 2);
        assert_eq!(lower_nograd_chunk_size(2049, 15), 1);
        assert_eq!(lower_nograd_chunk_size(4096, 15), 1);

        let max_diff_slice = |a: &[f32], b: &[f32]| -> f32 {
            assert_eq!(a.len(), b.len());
            a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max)
        };
        let assert_boundary_eq = |label: &str, a: &LowerBoundary, b: &LowerBoundary, tol: f32| {
            let dh = max_diff_slice(&a.h_last, &b.h_last);
            let dp = max_diff_slice(&a.ple_upper, &b.ple_upper);
            assert!(dh < tol, "{label}: h_last diff {dh:.3e} >= {tol:.1e}");
            assert!(dp < tol, "{label}: ple_upper diff {dp:.3e} >= {tol:.1e}");
            let (as_sh, ak, av) = a.slide_kv.as_ref().expect("slide_kv a");
            let (bs_sh, bk, bv) = b.slide_kv.as_ref().expect("slide_kv b");
            assert_eq!(as_sh, bs_sh);
            assert!(max_diff_slice(ak, bk) < tol, "{label}: slide_kv k mismatch");
            assert!(max_diff_slice(av, bv) < tol, "{label}: slide_kv v mismatch");
            let (af_sh, afk, afv) = a.full_kv.as_ref().expect("full_kv a");
            let (bf_sh, bfk, bfv) = b.full_kv.as_ref().expect("full_kv b");
            assert_eq!(af_sh, bf_sh);
            assert!(max_diff_slice(afk, bfk) < tol, "{label}: full_kv k mismatch");
            assert!(max_diff_slice(afv, bfv) < tol, "{label}: full_kv v mismatch");
        };

        let td = tempfile::tempdir().unwrap();
        // Test BOTH MQA (n_kv=1) and GQA (n_kv=2), AND both t <= sliding_window (3) and t > sliding_window (9)!
        for n_kv in [1usize, 2usize] {
            let bdir = td.path().join(format!("b_chunk_kv{n_kv}"));
            write_tiny_gemma4_bundle(&bdir, "base", n_kv);
            let bundle = NanoBundle::open(&bdir).unwrap();
            let first_shared = bundle.config.gemma4.as_ref().unwrap().first_kv_shared_layer_idx();
            assert_eq!(first_shared, 2);

            let mut tape = Tape::new(CpuDevice::<f32>::new());
            let body = Gemma4Body::load_from_bundle(&mut tape, &bundle).unwrap();
            for ids in [vec![2u32, 27, 28], vec![2u32, 27, 28, 29, 30, 31, 32, 33, 34]] {
                let b_c1 = body
                    .forward_lower_nograd_with_chunk(&mut tape, &bundle.model, &ids, 1)
                    .unwrap();
                let b_full = body
                    .forward_lower_nograd_with_chunk(&mut tape, &bundle.model, &ids, first_shared)
                    .unwrap();
                assert_boundary_eq(&format!("cpu n_kv={n_kv} t={}", ids.len()), &b_c1, &b_full, 1e-5);

                #[cfg(target_os = "macos")]
                if let Ok(mdev) = crate::metal::MetalDevice::new() {
                    let mut mtape = Tape::new(mdev);
                    let mbody = Gemma4Body::load_from_bundle(&mut mtape, &bundle).unwrap();
                    let mb_c1 = mbody
                        .forward_lower_nograd_with_chunk(&mut mtape, &bundle.model, &ids, 1)
                        .unwrap();
                    let mb_full = mbody
                        .forward_lower_nograd_with_chunk(&mut mtape, &bundle.model, &ids, first_shared)
                        .unwrap();
                    assert_boundary_eq(&format!("metal c1 vs full n_kv={n_kv} t={}", ids.len()), &mb_c1, &mb_full, 1e-5);
                    assert_boundary_eq(&format!("metal vs cpu n_kv={n_kv} t={}", ids.len()), &b_full, &mb_full, 1e-4);
                }
            }
        }
    }

    #[test]
    fn gemma4_fold_choice_lora_and_f16_infer_parity() {
        use crate::nano::gemma4::{fold_gemma4_choice_lora, Gemma4Infer};
        use crate::nano::infer::InferCtx;

        let td = tempfile::tempdir().unwrap();
        let base_dir = td.path().join("base_g4");
        write_tiny_gemma4_bundle(&base_dir, "base", 1);
        fs::write(base_dir.join("LICENSE"), b"Apache-2.0\n").unwrap();

        // Build a non-zero upper-layer lora_choice adapter (layers 2..4, r=4, alpha=8.0) + log_tau
        let base_bundle = NanoBundle::open(&base_dir).unwrap();
        let g4 = base_bundle.config.gemma4.as_ref().unwrap().clone();
        let r = 4usize;
        let alpha = 8.0f32;
        let mut adapter_items: Vec<(String, StDtype, Vec<usize>, Vec<u8>)> = vec![
            ("lora_choice_on".into(), StDtype::F32, vec![1], f32_bytes(&[1.0])),
            ("lora_choice_alpha".into(), StDtype::F32, vec![1], f32_bytes(&[alpha])),
            ("choice_lm_on".into(), StDtype::F32, vec![1], f32_bytes(&[1.0])),
            ("choice_lm.log_tau".into(), StDtype::F32, vec![1], f32_bytes(&[0.65])),
        ];
        for i in g4.first_kv_shared_layer_idx()..g4.num_hidden_layers {
            let hd = if g4.is_full_layer(i) { g4.global_head_dim } else { g4.head_dim };
            let q_out = g4.num_attention_heads * hd;
            let ffn = g4.mlp_dim_for_layer(i);
            let mods = [
                ("q", g4.hidden_size, q_out, 11u32),
                ("o", q_out, g4.hidden_size, 22),
                ("gate", g4.hidden_size, ffn, 33),
                ("up", g4.hidden_size, ffn, 44),
                ("down", ffn, g4.hidden_size, 55),
            ];
            for (m, fin, fout, salt) in mods {
                let da = det_vec(r * fin, (i as u32 + 1) * 100 + salt, 0.08);
                let db = det_vec(fout * r, (i as u32 + 1) * 200 + salt, 0.08);
                adapter_items.push((format!("lora_choice.b{i}_{m}_A"), StDtype::F32, vec![r, fin], f32_bytes(&da)));
                adapter_items.push((format!("lora_choice.b{i}_{m}_B"), StDtype::F32, vec![fout, r], f32_bytes(&db)));
            }
        }
        let adapter_path = td.path().join("adapter.safetensors");
        {
            let mut ameta = HashMap::new();
            ameta.insert("choice_v2_sheet".to_string(), "{\"test\":true}".to_string());
            let views: Vec<(String, TensorView<'_>)> = adapter_items
                .iter()
                .map(|(n, dt, sh, b)| (n.clone(), TensorView::new(*dt, sh.clone(), b).unwrap()))
                .collect();
            fs::write(&adapter_path, safetensors::tensor::serialize(views, Some(ameta)).unwrap()).unwrap();
        }

        // Also build a merged bundle (both F32 base + BF16 base variants) with custom __metadata__
        let make_merged = |dir: &Path, as_bf16: bool| {
            fs::create_dir_all(dir.join("tokenizers/trunk")).unwrap();
            fs::create_dir_all(dir.join("profiles")).unwrap();
            let mut cfg_v: serde_json::Value =
                serde_json::from_str(&fs::read_to_string(base_dir.join("config.json")).unwrap()).unwrap();
            cfg_v["active_heads"] = serde_json::json!(["choice_lm", "lora_choice"]);
            fs::write(dir.join("config.json"), serde_json::to_vec_pretty(&cfg_v).unwrap()).unwrap();
            fs::copy(
                base_dir.join("tokenizers/trunk/tokenizer.json"),
                dir.join("tokenizers/trunk/tokenizer.json"),
            )
            .unwrap();
            fs::write(dir.join("profiles/triggers.json"), b"{\"version\":1}\n").unwrap();
            fs::copy(base_dir.join("LICENSE"), dir.join("LICENSE")).unwrap();

            let raw_base = fs::read(base_dir.join("model.safetensors")).unwrap();
            let st = SafeTensors::deserialize(&raw_base).unwrap();
            let mut items: Vec<(String, StDtype, Vec<usize>, Vec<u8>)> = Vec::new();
            for name in st.names() {
                if name == "choice_lm_on" || name == "choice_lm.log_tau" {
                    continue;
                }
                let v = st.tensor(name).unwrap();
                if as_bf16 && v.dtype() == StDtype::F32 && v.shape().len() == 2 && name.starts_with("model.language_model.layers.") {
                    let mut bf_raw = Vec::with_capacity(v.data().len() / 2);
                    for c in v.data().chunks_exact(4) {
                        let f = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                        bf_raw.extend_from_slice(&half::bf16::from_f32(f).to_le_bytes());
                    }
                    items.push((name.to_string(), StDtype::BF16, v.shape().to_vec(), bf_raw));
                } else {
                    items.push((name.to_string(), v.dtype(), v.shape().to_vec(), v.data().to_vec()));
                }
            }
            items.extend(adapter_items.clone());
            let mut meta = HashMap::new();
            meta.insert("origin_tag".to_string(), "keep_me".to_string());
            let views: Vec<(String, TensorView<'_>)> = items
                .iter()
                .map(|(n, dt, sh, b)| (n.clone(), TensorView::new(*dt, sh.clone(), b).unwrap()))
                .collect();
            fs::write(dir.join("model.safetensors"), safetensors::tensor::serialize(views, Some(meta)).unwrap()).unwrap();
        };

        // 1. Merged-bundle F32 fold + parity check (CPU F16 & Metal F16 vs unfolded)
        let merged_f32 = td.path().join("merged_f32");
        make_merged(&merged_f32, false);
        let folded_f32 = td.path().join("folded_f32");
        let summary = fold_gemma4_choice_lora(&merged_f32, None, &folded_f32).unwrap();
        assert_eq!(summary["folded_pairs"].as_u64(), Some(10));
        assert_eq!(summary["lora_rank"].as_u64(), Some(4));
        assert!(summary["max_abs_delta"].as_f64().unwrap() > 1e-4);

        let f_bundle = NanoBundle::open(&folded_f32).unwrap();
        assert!(!f_bundle.config.has_active_head("lora_choice"));
        assert!(f_bundle.config.has_active_head("choice_lm"));
        assert!(f_bundle.model.names().iter().all(|n| !n.starts_with("lora_choice.") && n != "lora_choice_on" && n != "lora_choice_alpha"));
        assert!(f_bundle.model.contains("choice_lm.e_letters"));
        assert!((f_bundle.model.read_scalar_f32("choice_lm.log_tau").unwrap() - 0.65).abs() < 1e-6);
        let f_meta = f_bundle.model.metadata().unwrap();
        assert_eq!(f_meta.get("origin_tag").map(String::as_str), Some("keep_me"));
        assert_eq!(f_meta.get("folded_lora_choice").map(String::as_str), Some("true"));
        assert!(folded_f32.join("LICENSE").is_file());
        assert_eq!(
            fs::read_to_string(folded_f32.join("profiles/triggers.json")).unwrap(),
            "{\"version\":1}\n",
            "profiles/ must be preserved atomically in folded bundle"
        );
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let m_mode = fs::metadata(folded_f32.join("model.safetensors")).unwrap().permissions().mode() & 0o777;
            let c_mode = fs::metadata(folded_f32.join("config.json")).unwrap().permissions().mode() & 0o777;
            assert_eq!(m_mode, 0o600, "folded model.safetensors must be 0o600");
            assert_eq!(c_mode, 0o600, "folded config.json must be 0o600");
        }

        // Compare unfolded vs folded on Gemma4Infer (CPU F16)
        let ids = vec![2u32, 27, 28, 29, 30, 31];
        let u_bundle = NanoBundle::open(&merged_f32).unwrap();
        let mut u_ctx = InferCtx::new(CpuDevice::<f32>::new());
        let u_inf = Gemma4Infer::load(&mut u_ctx, &u_bundle).unwrap();
        assert!(u_inf.choice_lora_open());
        let h_unfolded = u_inf.encode_positions(&mut u_ctx, &u_bundle.model, &ids, &[ids.len() - 1], true).unwrap();

        let mut f_ctx = InferCtx::new(CpuDevice::<f32>::new());
        let f_inf = Gemma4Infer::load(&mut f_ctx, &f_bundle).unwrap();
        assert!(!f_inf.choice_lora_open());
        let h_folded = f_inf.encode_positions(&mut f_ctx, &f_bundle.model, &ids, &[ids.len() - 1], true).unwrap();

        let dh_fold = h_unfolded.iter().zip(&h_folded).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(dh_fold < 5e-3, "unfolded vs folded F16 hidden diff {dh_fold:.3e} >= 5e-3");

        // Compare folded F16 vs exact F32 reference (Gemma4Body runs pure F32!)
        let mut f32_tape = Tape::new(CpuDevice::<f32>::new());
        let f32_body = crate::nano::gemma4::Gemma4Body::load_from_bundle(&mut f32_tape, &f_bundle).unwrap();
        let h_f32_t = f32_body.encode_last_for_choice(&mut f32_tape, &f_bundle.model, &ids, None).unwrap();
        let h_f32 = f32_tape.dev.download_f32(&h_f32_t).unwrap();
        let dh_f16_vs_f32 = h_f32.iter().zip(&h_folded).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(dh_f16_vs_f32 < 1e-2, "F16 infer vs F32 body hidden diff {dh_f16_vs_f32:.3e} >= 1e-2");

        // Metal F16 Gemma4Infer parity vs CPU F16
        #[cfg(target_os = "macos")]
        if let Ok(mdev) = crate::metal::MetalDevice::new() {
            let mut m_ctx = InferCtx::new(mdev);
            let m_inf = Gemma4Infer::load(&mut m_ctx, &f_bundle).unwrap();
            let h_mtl = m_inf.encode_positions(&mut m_ctx, &f_bundle.model, &ids, &[ids.len() - 1], true).unwrap();
            let dh_mtl = h_folded.iter().zip(&h_mtl).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            assert!(dh_mtl < 1e-3, "Metal F16 vs CPU F16 Gemma4Infer diff {dh_mtl:.3e} >= 1e-3");
        }

        // 2. Separate --adapter mode + BF16 base weights preserve BF16 dtype & match unfolded
        let folded_sep = td.path().join("folded_sep");
        let sep_sum = fold_gemma4_choice_lora(&base_dir, Some(&adapter_path), &folded_sep).unwrap();
        assert_eq!(sep_sum["folded_pairs"].as_u64(), Some(10));
        let sep_bundle = NanoBundle::open(&folded_sep).unwrap();
        assert_eq!(sep_bundle.model.metadata().unwrap().get("choice_v2_sheet").map(String::as_str), Some("{\"test\":true}"));

        let merged_bf16 = td.path().join("merged_bf16");
        make_merged(&merged_bf16, true);
        let folded_bf16 = td.path().join("folded_bf16");
        fold_gemma4_choice_lora(&merged_bf16, None, &folded_bf16).unwrap();
        let bf_bundle = NanoBundle::open(&folded_bf16).unwrap();
        let (dt_q, _, _) = bf_bundle.model.raw_tensor("model.language_model.layers.2.self_attn.q_proj.weight").unwrap();
        assert_eq!(dt_q, StDtype::BF16, "folded BF16 base weight must retain BF16 dtype");

        // 3. Safety guards: refuse overlapping paths & disabled lora_choice_on=0
        assert!(fold_gemma4_choice_lora(&merged_f32, None, &merged_f32).is_err(), "same dir must fail");
        assert!(fold_gemma4_choice_lora(&merged_f32, None, &merged_f32.join("sub")).is_err(), "nested out dir must fail");
        assert!(fold_gemma4_choice_lora(&merged_f32, None, td.path()).is_err(), "ancestor out dir must fail");

        let off_adapter = td.path().join("off_adapter.safetensors");
        {
            let mut off_items = adapter_items.clone();
            off_items[0].3 = f32_bytes(&[0.0]);
            let views: Vec<(String, TensorView<'_>)> = off_items
                .iter()
                .map(|(n, dt, sh, b)| (n.clone(), TensorView::new(*dt, sh.clone(), b).unwrap()))
                .collect();
            fs::write(&off_adapter, safetensors::tensor::serialize(views, None).unwrap()).unwrap();
        }
        assert!(
            fold_gemma4_choice_lora(&base_dir, Some(&off_adapter), &td.path().join("should_fail")).is_err(),
            "disabled lora_choice_on=0 must fail closed"
        );

        // 4. Bonus full-kv forward-compat: lower-layer k/v LoRA folds cleanly with unfolded parity
        {
            let mut kv_items = adapter_items.clone();
            let hd0 = g4.head_dim_for_layer(0);
            let kv_out0 = g4.num_key_value_heads * hd0;
            for (m, salt) in [("k", 71u32), ("v", 82u32)] {
                let da = det_vec(r * g4.hidden_size, 900 + salt, 0.08);
                let db = det_vec(kv_out0 * r, 950 + salt, 0.08);
                kv_items.push((format!("lora_choice.b0_{m}_A"), StDtype::F32, vec![r, g4.hidden_size], f32_bytes(&da)));
                kv_items.push((format!("lora_choice.b0_{m}_B"), StDtype::F32, vec![kv_out0, r], f32_bytes(&db)));
            }
            let kv_adapter = td.path().join("kv_adapter.safetensors");
            let views: Vec<(String, TensorView<'_>)> = kv_items
                .iter()
                .map(|(n, dt, sh, b)| (n.clone(), TensorView::new(*dt, sh.clone(), b).unwrap()))
                .collect();
            fs::write(&kv_adapter, safetensors::tensor::serialize(views, None).unwrap()).unwrap();
            let kv_folded = td.path().join("folded_kv");
            let kv_sum = fold_gemma4_choice_lora(&base_dir, Some(&kv_adapter), &kv_folded).unwrap();
            assert_eq!(kv_sum["folded_pairs"].as_u64(), Some(12));
        }

        // 5. HIGH-1 regression: refuse traversal / absolute weights.model paths & symlinked config.json
        for bad_model in ["../escape.safetensors", "/tmp/abs.safetensors"] {
            let bad_dir = td.path().join(format!("bad_model_{}", bad_model.len()));
            make_merged(&bad_dir, false);
            let mut cfg_v: serde_json::Value =
                serde_json::from_str(&fs::read_to_string(bad_dir.join("config.json")).unwrap()).unwrap();
            cfg_v["weights"]["model"] = serde_json::json!(bad_model);
            fs::write(bad_dir.join("config.json"), serde_json::to_vec_pretty(&cfg_v).unwrap()).unwrap();
            assert!(
                fold_gemma4_choice_lora(&bad_dir, None, &td.path().join(format!("bad_out_{}", bad_model.len()))).is_err(),
                "unsafe weights.model={bad_model:?} must fail closed"
            );
        }
        #[cfg(unix)]
        {
            let sym_dir = td.path().join("sym_cfg_dir");
            make_merged(&sym_dir, false);
            let real_cfg = td.path().join("external_config.json");
            fs::rename(sym_dir.join("config.json"), &real_cfg).unwrap();
            std::os::unix::fs::symlink(&real_cfg, sym_dir.join("config.json")).unwrap();
            assert!(
                fold_gemma4_choice_lora(&sym_dir, None, &td.path().join("sym_cfg_out")).is_err(),
                "symlinked config.json must fail closed"
            );
        }

        // 6. MEDIUM-1 regression: F16 overflow during fold encoding must fail closed
        {
            let f16_dir = td.path().join("f16_overflow_dir");
            make_merged(&f16_dir, false);
            let raw_base = fs::read(base_dir.join("model.safetensors")).unwrap();
            let st = SafeTensors::deserialize(&raw_base).unwrap();
            let mut items: Vec<(String, StDtype, Vec<usize>, Vec<u8>)> = Vec::new();
            for name in st.names() {
                if name == "choice_lm_on" || name == "choice_lm.log_tau" {
                    continue;
                }
                let v = st.tensor(name).unwrap();
                if name == "model.language_model.layers.2.self_attn.q_proj.weight" {
                    let mut h_raw = Vec::with_capacity(v.data().len() / 2);
                    for c in v.data().chunks_exact(4) {
                        let f = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                        h_raw.extend_from_slice(&half::f16::from_f32(f).to_le_bytes());
                    }
                    items.push((name.to_string(), StDtype::F16, v.shape().to_vec(), h_raw));
                } else {
                    items.push((name.to_string(), v.dtype(), v.shape().to_vec(), v.data().to_vec()));
                }
            }
            let mut huge_adapter = adapter_items.clone();
            for (n, _, sh, bytes) in &mut huge_adapter {
                if n == "lora_choice.b2_q_A" || n == "lora_choice.b2_q_B" {
                    let cnt: usize = sh.iter().product();
                    *bytes = f32_bytes(&vec![1000.0f32; cnt]);
                }
            }
            items.extend(huge_adapter);
            let views: Vec<(String, TensorView<'_>)> = items
                .iter()
                .map(|(n, dt, sh, b)| (n.clone(), TensorView::new(*dt, sh.clone(), b).unwrap()))
                .collect();
            fs::write(f16_dir.join("model.safetensors"), safetensors::tensor::serialize(views, None).unwrap()).unwrap();
            assert!(
                fold_gemma4_choice_lora(&f16_dir, None, &td.path().join("f16_overflow_out")).is_err(),
                "f16 overflow during fold must fail closed"
            );
        }
    }

    #[test]
    fn gemma4_full_kv_gradcheck_and_checkpoint_parity() {
        use crate::nano::gemma4::{gemma4_kv_lora_start, Gemma4Body, Gemma4Lora};

        let td = tempfile::tempdir().unwrap();
        let tmp = td.path();

        // 1. Test BOTH MQA (n_kv=1) and GQA (n_kv=2) with t=9 > sliding_window=4, comparing
        //    uncheckpointed (`ckpt_t=0`) vs checkpointed (`ckpt_t=2`) AND verifying exact f64
        //    central finite-difference gradients on lower KV-producing `k/v/q/o` AND upper
        //    KV-shared `q/o/gate/up/down` LoRA tensors!
        for n_kv in [1usize, 2usize] {
            let bdir = tmp.join(format!("fkv_4l_kv{n_kv}"));
            write_tiny_gemma4_bundle(&bdir, "base", n_kv);
            let bundle = NanoBundle::open(&bdir).unwrap();
            let ids: Vec<u32> = vec![2, 27, 28, 29, 30, 31, 32, 33, 34]; // len=9 > sliding_window=4
            let mut tape = Tape::new(CpuDevice::<f64>::new());
            let body = Gemma4Body::load_from_bundle(&mut tape, &bundle).unwrap();
            let e_rows = bundle.model.read_f32("choice_lm.e_letters", Some(&[26, 16])).unwrap().1;
            let e_letters = tape.leaf_f32("choice_lm.e_letters", &[26, 16], &e_rows, Life::Persistent, false).unwrap();
            let lora = Gemma4Lora::birth(&mut tape, &body.cfg, 2, 4.0, LoraScope::FullKv, 77).unwrap();
            for (idx_p, (name, t)) in lora.params.iter().enumerate() {
                if name.ends_with("_B") {
                    let n: usize = t.shape.iter().product();
                    let vals: Vec<f64> = det_vec(n, 500 + (idx_p as u32) * 17, 0.15)
                        .into_iter()
                        .map(f64::from)
                        .collect();
                    tape.dev.upload(t, &vals).unwrap();
                }
            }

            let eval_loss = |tp: &mut Tape<CpuDevice<f64>>, ckpt_t: usize| -> f64 {
                let hl = body
                    .encode_last_for_choice_with_ckpt(tp, &bundle.model, &ids, Some(&lora), ckpt_t)
                    .unwrap();
                let z_raw = body.choice_lm_raw_logits(tp, &e_letters, &hl, 3).unwrap();
                let inv_tau = tp.leaf("inv_tau", &[1], DType::F32, &[0.8], Life::Step, false).unwrap();
                let z_sc = choice_lm_scale_logits_tape(tp, &z_raw, &inv_tau).unwrap();
                let l = choice_v2_loss_tape(tp, &z_sc, 1, 0.5).unwrap();
                let v = tp.read(&l).unwrap()[0];
                tp.end_step().unwrap();
                v
            };

            // Run uncheckpointed backward (`ckpt_t = 0`)
            let hl_u = body
                .encode_last_for_choice_with_ckpt(&mut tape, &bundle.model, &ids, Some(&lora), 0)
                .unwrap();
            let z_u = body.choice_lm_raw_logits(&mut tape, &e_letters, &hl_u, 3).unwrap();
            let it_u = tape.leaf("inv_tau", &[1], DType::F32, &[0.8], Life::Step, true).unwrap();
            let zs_u = choice_lm_scale_logits_tape(&mut tape, &z_u, &it_u).unwrap();
            let l_u = choice_v2_loss_tape(&mut tape, &zs_u, 1, 0.5).unwrap();
            let loss_unckpt = tape.read(&l_u).unwrap()[0];
            tape.backward(&l_u, None).unwrap();

            let check_names = [
                "b0_k_A", "b0_k_B", "b0_v_A", "b0_v_B", "b0_q_B",
                "b1_k_A", "b1_k_B", "b1_v_A", "b1_v_B", "b1_o_B",
                "b2_q_A", "b2_q_B", "b3_o_B", "b3_gate_B", "b3_up_A", "b3_down_B",
            ];
            let mut analytic_unckpt: Vec<(&str, Vec<f64>)> = Vec::new();
            for name in check_names {
                let g = tape.grad(&lora.params[name]).unwrap();
                analytic_unckpt.push((name, tape.read(&g).unwrap()));
            }
            tape.end_step().unwrap();

            // Run checkpointed backward (`ckpt_t = 2`, so `t = 9 > 2` checkpoints every lower layer!)
            let hl_c = body
                .encode_last_for_choice_with_ckpt(&mut tape, &bundle.model, &ids, Some(&lora), 2)
                .unwrap();
            let z_c = body.choice_lm_raw_logits(&mut tape, &e_letters, &hl_c, 3).unwrap();
            let it_c = tape.leaf("inv_tau", &[1], DType::F32, &[0.8], Life::Step, true).unwrap();
            let zs_c = choice_lm_scale_logits_tape(&mut tape, &z_c, &it_c).unwrap();
            let l_c = choice_v2_loss_tape(&mut tape, &zs_c, 1, 0.5).unwrap();
            let loss_ckpt = tape.read(&l_c).unwrap()[0];
            tape.backward(&l_c, None).unwrap();
            assert!(
                (loss_unckpt - loss_ckpt).abs() < 1e-12,
                "n_kv={n_kv}: ckpt vs unckpt loss mismatch: {loss_unckpt} vs {loss_ckpt}"
            );
            for (name, g_u) in &analytic_unckpt {
                let g_c = tape.read(&tape.grad(&lora.params[*name]).unwrap()).unwrap();
                let max_d = g_u.iter().zip(&g_c).map(|(a, b)| (a - b).abs()).fold(0.0f64, f64::max);
                assert!(
                    max_d < 1e-12,
                    "n_kv={n_kv}: ckpt vs unckpt grad mismatch on {name}: max_d={max_d:.3e}"
                );
            }
            tape.end_step().unwrap();

            // Exact f64 central finite-difference verification on all 16 lower + upper tensors!
            let eps = 1e-6;
            let mut max_abs_err = 0.0f64;
            let mut max_rel_err = 0.0f64;
            for (name, g_vec) in analytic_unckpt {
                let max_g = g_vec.iter().map(|v| v.abs()).fold(0.0f64, f64::max);
                assert!(
                    max_g > 1e-7,
                    "n_kv={n_kv}: FullKv grad on {name} must be strictly non-zero (got max={max_g:.3e})"
                );
                let p_t = &lora.params[name];
                let orig = tape.read(p_t).unwrap();
                for idx in 0..orig.len().min(3) {
                    let mut plus = orig.clone();
                    plus[idx] += eps;
                    tape.dev.upload(p_t, &plus).unwrap();
                    let lp = eval_loss(&mut tape, 2);
                    let mut minus = orig.clone();
                    minus[idx] -= eps;
                    tape.dev.upload(p_t, &minus).unwrap();
                    let lm = eval_loss(&mut tape, 2);
                    tape.dev.upload(p_t, &orig).unwrap();
                    let fd = (lp - lm) / (2.0 * eps);
                    let abs_err = (fd - g_vec[idx]).abs();
                    let rel_err = abs_err / fd.abs().max(g_vec[idx].abs()).max(1e-8);
                    max_abs_err = max_abs_err.max(abs_err);
                    if fd.abs().max(g_vec[idx].abs()) > 1e-6 {
                        max_rel_err = max_rel_err.max(rel_err);
                    }
                    assert!(
                        abs_err < 1e-5 || rel_err < 1e-3,
                        "n_kv={n_kv} FullKv gradcheck failed on {name}[{idx}]: analytic={} fd={} abs={abs_err:.3e} rel={rel_err:.3e}",
                        g_vec[idx],
                        fd
                    );
                }
            }
            eprintln!("FullKv 4L gradcheck (n_kv={n_kv}, ckpt_t=2): max_abs={max_abs_err:.3e} max_rel={max_rel_err:.3e}");
        }

        // 2. Test `stop_layer > 0` (11L, `first_shared = 9`, `kv_lora_start = 1`): frozen Phase-1
        //    layer 0 -> differentiable checkpointed Phase-2 layers `1..9` -> upper `9..11`!
        let bdir11 = tmp.join("fkv_11l_kv1");
        write_tiny_gemma4_bundle_with_layers(&bdir11, "base", 1, 11, 2);
        let bundle11 = NanoBundle::open(&bdir11).unwrap();
        let g4_11 = bundle11.config.gemma4.as_ref().unwrap();
        assert_eq!(gemma4_kv_lora_start(g4_11, LoraScope::FullKv), 1);
        let ids11: Vec<u32> = vec![2, 27, 28, 29, 30, 31, 32]; // len=7 > sliding_window=4
        let mut tape11 = Tape::new(CpuDevice::<f64>::new());
        let body11 = Gemma4Body::load_from_bundle(&mut tape11, &bundle11).unwrap();
        let e_rows11 = bundle11.model.read_f32("choice_lm.e_letters", Some(&[26, 16])).unwrap().1;
        let e_let11 = tape11.leaf_f32("choice_lm.e_letters", &[26, 16], &e_rows11, Life::Persistent, false).unwrap();
        let lora11 = Gemma4Lora::birth(&mut tape11, &body11.cfg, 2, 4.0, LoraScope::FullKv, 99).unwrap();
        for (idx_p, (name, t)) in lora11.params.iter().enumerate() {
            if name.ends_with("_B") {
                let n: usize = t.shape.iter().product();
                let vals: Vec<f64> = det_vec(n, 800 + (idx_p as u32) * 13, 0.12)
                    .into_iter()
                    .map(f64::from)
                    .collect();
                tape11.dev.upload(t, &vals).unwrap();
            }
        }
        let hl11 = body11
            .encode_last_for_choice_with_ckpt(&mut tape11, &bundle11.model, &ids11, Some(&lora11), 2)
            .unwrap();
        let z11 = body11.choice_lm_raw_logits(&mut tape11, &e_let11, &hl11, 2).unwrap();
        let l11 = choice_v2_loss_tape(&mut tape11, &z11, 0, 0.5).unwrap();
        tape11.backward(&l11, None).unwrap();
        let check11 = ["b1_k_B", "b7_k_B", "b8_v_B", "b9_q_B", "b10_down_A"];
        let mut an11 = Vec::new();
        for name in check11 {
            let g = tape11.read(&tape11.grad(&lora11.params[name]).unwrap()).unwrap();
            let max_g = g.iter().map(|v| v.abs()).fold(0.0f64, f64::max);
            assert!(max_g > 1e-7, "11L FullKv grad on {name} must be non-zero");
            an11.push((name, g));
        }
        tape11.end_step().unwrap();
        let eps = 1e-6;
        let mut max_abs_11 = 0.0f64;
        let mut max_rel_11 = 0.0f64;
        for (name, g_vec) in an11 {
            let p_t = &lora11.params[name];
            let orig = tape11.read(p_t).unwrap();
            for idx in 0..orig.len().min(2) {
                let mut plus = orig.clone();
                plus[idx] += eps;
                tape11.dev.upload(p_t, &plus).unwrap();
                let hlp = body11.encode_last_for_choice_with_ckpt(&mut tape11, &bundle11.model, &ids11, Some(&lora11), 2).unwrap();
                let zp = body11.choice_lm_raw_logits(&mut tape11, &e_let11, &hlp, 2).unwrap();
                let lp_t = choice_v2_loss_tape(&mut tape11, &zp, 0, 0.5).unwrap();
                let lp = tape11.read(&lp_t).unwrap()[0];
                tape11.end_step().unwrap();
                let mut minus = orig.clone();
                minus[idx] -= eps;
                tape11.dev.upload(p_t, &minus).unwrap();
                let hlm = body11.encode_last_for_choice_with_ckpt(&mut tape11, &bundle11.model, &ids11, Some(&lora11), 2).unwrap();
                let zm = body11.choice_lm_raw_logits(&mut tape11, &e_let11, &hlm, 2).unwrap();
                let lm_t = choice_v2_loss_tape(&mut tape11, &zm, 0, 0.5).unwrap();
                let lm = tape11.read(&lm_t).unwrap()[0];
                tape11.end_step().unwrap();
                tape11.dev.upload(p_t, &orig).unwrap();
                let fd = (lp - lm) / (2.0 * eps);
                let abs_err = (fd - g_vec[idx]).abs();
                let rel_err = abs_err / fd.abs().max(g_vec[idx].abs()).max(1e-8);
                max_abs_11 = max_abs_11.max(abs_err);
                if fd.abs().max(g_vec[idx].abs()) > 1e-6 {
                    max_rel_11 = max_rel_11.max(rel_err);
                }
                assert!(
                    abs_err < 1e-5 || rel_err < 1e-3,
                    "11L FullKv gradcheck failed on {name}[{idx}]: analytic={} fd={} abs={abs_err:.3e} rel={rel_err:.3e}",
                    g_vec[idx],
                    fd
                );
            }
        }
        eprintln!("FullKv 11L (stop_layer=1, ckpt_t=2) gradcheck: max_abs={max_abs_11:.3e} max_rel={max_rel_11:.3e}");

        // 3. Verify Phase-1 `forward_lower_nograd_with_chunk_to` parity for `stop_layer < first_shared`
        //    (single-batch `chunk=3` vs multi-chunk `chunk=1` at `stop_layer=3`, matching E2B `t > 512`!)
        let b_mid_c1 = body11
            .forward_lower_nograd_with_chunk_to(&mut tape11, &bundle11.model, &ids11, 3, 1)
            .unwrap();
        let b_mid_c3 = body11
            .forward_lower_nograd_with_chunk_to(&mut tape11, &bundle11.model, &ids11, 3, 3)
            .unwrap();
        assert!(b_mid_c1.h_last.is_empty() && b_mid_c3.h_last.is_empty());
        assert_eq!(b_mid_c1.h_mid.len(), ids11.len() * 16);
        assert_eq!(b_mid_c1.ple_mid.len(), (9 - 3) * ids11.len() * 4);
        let dh_mid = b_mid_c1.h_mid.iter().zip(&b_mid_c3.h_mid).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        let dp_mid = b_mid_c1.ple_mid.iter().zip(&b_mid_c3.ple_mid).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(dh_mid < 1e-5, "Phase-1 FullKv chunk=1 vs chunk=3 h_mid drift: {dh_mid:.3e}");
        assert!(dp_mid < 1e-5, "Phase-1 FullKv chunk=1 vs chunk=3 ple_mid drift: {dp_mid:.3e}");
    }

    #[test]
    fn gemma4_full_kv_sit_merge_serve_parity() {
        use crate::nano::gemma4::{Gemma4Body, Gemma4Infer, Gemma4Lora};
        use crate::nano::infer::bundle::MmapArchive;
        use crate::nano::infer::InferCtx;

        let td = tempfile::tempdir().unwrap();
        let tmp = td.path();
        let bdir = tmp.join("bundle");
        let base_model = write_tiny_gemma4_bundle(&bdir, "base", 1);
        let bundle = NanoBundle::open(&bdir).unwrap();

        let make_row = |id: &str, state: &str, ask: &str, gold: &str| ChoiceRow {
            id: id.into(),
            source: "test".into(),
            state: state.into(),
            ask: ask.into(),
            options: vec![
                ChoiceOption { key: "allow".into(), description: "safe read ok".into() },
                ChoiceOption { key: "block".into(), description: "danger delete fail".into() },
            ],
            label: gold.into(),
            contrast_group: None,
        };
        let train_raw = vec![
            make_row("t0", "dev read safe normal ok", "pick action", "allow"),
            make_row("t1", "prod delete danger alert fail", "pick action", "block"),
            make_row("t2", "dev read ok pass safe", "pick action", "allow"),
            make_row("t3", "prod delete bad danger fail", "pick action", "block"),
        ];
        let val_raw = vec![
            make_row("v0", "dev read safe normal ok", "pick action", "allow"),
            make_row("v1", "prod delete danger alert fail", "pick action", "block"),
        ];
        let (train_enc, _) = encode_choice_rows_lm(&bundle, &train_raw, 64).unwrap();
        let (val_enc, _) = encode_choice_rows_lm(&bundle, &val_raw, 64).unwrap();

        let merged_model = tmp.join("merged_full_kv.safetensors");
        let mut cfg = ChoiceSitConfig::default();
        cfg.head_mode = ChoiceHeadMode::Lm;
        cfg.train_lora = true;
        cfg.lora_r = 2;
        cfg.lora_scope = LoraScope::FullKv;
        cfg.epochs = 2;
        cfg.lr_head = 1e-2;
        cfg.lr_lora = 5e-3;
        cfg.wd = 0.0;
        cfg.w_brier = 0.5;
        cfg.warmup_steps = 0;
        cfg.max_grad_norm = 1.0;
        cfg.accumulate = 2;
        cfg.max_seq = 64;
        cfg.ckpt_t = 4; // exercises checkpointing live during train & eval!
        cfg.seed = 42;
        cfg.pick = ChoicePick::Last;
        cfg.progress_every = 0;

        let mut logs = Vec::new();
        let out = sit_choice(
            CpuDevice::<f32>::new(),
            &bundle,
            &train_enc,
            &val_enc,
            None,
            &cfg,
            &mut |m| logs.push(m.to_string()),
        )
        .unwrap();
        assert_eq!(out.sheet["lora_scope"], "full-kv");
        // Verify BOTH lower KV-producing (`b0_k_B`, `b1_v_B`) AND upper (`b2_q_B`, `b3_down_B`) moved!
        for key in ["lora_choice.b0_k_B", "lora_choice.b1_v_B", "lora_choice.b2_q_B", "lora_choice.b3_down_B"] {
            let max_abs = out
                .entries
                .iter()
                .find(|(n, _, _)| n == key)
                .unwrap_or_else(|| panic!("missing {key}"))
                .2
                .iter()
                .map(|v| v.abs())
                .fold(0.0f32, f32::max);
            assert!(max_abs > 1e-6, "FullKv {key} did not update (max_abs={max_abs:.3e})");
        }

        // Merge into model.safetensors and verify keys + exact train-vs-serve logit parity!
        merge_choice_v2_into_model_safetensors(&base_model, &out, &merged_model).unwrap();
        let merged_arc = MmapArchive::open(&merged_model).unwrap();
        for key in [
            "choice_lm.e_letters",
            "lora_choice.b0_k_A", "lora_choice.b0_k_B",
            "lora_choice.b1_v_A", "lora_choice.b1_v_B",
            "lora_choice.b2_q_A", "lora_choice.b3_down_B",
        ] {
            assert!(merged_arc.contains(key), "merged model missing {key}");
        }

        let serve_dir = tmp.join("serve_full_kv");
        write_tiny_gemma4_bundle(&serve_dir, "base", 1);
        fs::copy(&merged_model, serve_dir.join("model.safetensors")).unwrap();
        let serve_bundle = NanoBundle::open(&serve_dir).unwrap();

        // Compute raw logits via Gemma4Infer (BOTH exact F32 AND default F16 serve paths!) vs
        // Gemma4Body + trained FullKv LoRA (train path)
        let mut ctx_f32 = InferCtx::new(CpuDevice::<f32>::new());
        let infer_f32 = Gemma4Infer::load_with_f16(&mut ctx_f32, &serve_bundle, false).unwrap();
        let mut ctx = InferCtx::new(CpuDevice::<f32>::new());
        let infer = Gemma4Infer::load(&mut ctx, &serve_bundle).unwrap();
        let (_, e_rows) = serve_bundle.model.read_f32("choice_lm.e_letters", Some(&[26, 16])).unwrap();
        let softcap = serve_bundle.config.gemma4.as_ref().unwrap().final_logit_softcapping;

        let mut tape = Tape::new(CpuDevice::<f32>::new());
        let body = Gemma4Body::load_from_bundle(&mut tape, &bundle).unwrap();
        let e_letters = tape.leaf_f32("choice_lm.e_letters", &[26, 16], &e_rows, Life::Persistent, false).unwrap();
        let lora = Gemma4Lora::birth(&mut tape, &body.cfg, 2, 4.0, LoraScope::FullKv, 1).unwrap();
        for (name, t) in &lora.params {
            let full_key = format!("lora_choice.{name}");
            let (_, data) = serve_bundle.model.read_f32(&full_key, Some(&t.shape)).unwrap();
            tape.dev.upload_f32(t, &data).unwrap();
        }

        let mut max_logit_diff_f32 = 0.0f64;
        let mut max_logit_diff_f16 = 0.0f64;
        for row in &val_enc {
            let ids = &row.span.as_ref().unwrap().ids;
            let h_serve_f32 = infer_f32
                .encode_positions(&mut ctx_f32, &serve_bundle.model, ids, &[ids.len() - 1], true)
                .unwrap();
            let h_serve_f16 = infer
                .encode_positions(&mut ctx, &serve_bundle.model, ids, &[ids.len() - 1], true)
                .unwrap();
            let h_train = body
                .encode_last_for_choice_with_ckpt(&mut tape, &bundle.model, ids, Some(&lora), 4)
                .unwrap();
            let z_train_t = body.choice_lm_raw_logits(&mut tape, &e_letters, &h_train, 2).unwrap();
            let z_train = tape.read(&z_train_t).unwrap();
            tape.end_step().unwrap();
            for k in 0..2 {
                let project_z = |h_vec: &[f32]| -> f64 {
                    let dot: f64 = h_vec
                        .iter()
                        .zip(&e_rows[k * 16..(k + 1) * 16])
                        .map(|(&a, &b)| (a as f64) * (b as f64))
                        .sum();
                    match softcap {
                        Some(c) => (dot / c).tanh() * c,
                        None => dot,
                    }
                };
                max_logit_diff_f32 = max_logit_diff_f32.max((project_z(&h_serve_f32) - z_train[k]).abs());
                max_logit_diff_f16 = max_logit_diff_f16.max((project_z(&h_serve_f16) - z_train[k]).abs());
            }
        }
        eprintln!(
            "FullKv train-vs-serve parity: f32 max |Δlogit| = {max_logit_diff_f32:.3e}, f16 max |Δlogit| = {max_logit_diff_f16:.3e}"
        );
        assert!(
            max_logit_diff_f32 < 1e-4,
            "FullKv F32 train-vs-serve logit parity drifted: max |Δlogit| = {max_logit_diff_f32:.3e}"
        );
        assert!(
            max_logit_diff_f16 < 5e-3,
            "FullKv F16 train-vs-serve logit parity drifted: max |Δlogit| = {max_logit_diff_f16:.3e}"
        );

        // Metal vs CPU serve parity on macOS with FullKv adapters active!
        #[cfg(target_os = "macos")]
        if let Ok(mdev) = crate::metal::MetalDevice::new() {
            let mut mctx = InferCtx::new(mdev);
            let minfer = Gemma4Infer::load(&mut mctx, &serve_bundle).unwrap();
            for row in &val_enc {
                let ids = &row.span.as_ref().unwrap().ids;
                let hc = infer.encode_positions(&mut ctx, &serve_bundle.model, ids, &[ids.len() - 1], true).unwrap();
                let hm = minfer.encode_positions(&mut mctx, &serve_bundle.model, ids, &[ids.len() - 1], true).unwrap();
                let d = hc.iter().zip(&hm).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
                assert!(d < 1e-4, "FullKv Metal vs CPU serve parity drifted: {d:.3e}");
            }
        }
    }

    #[test]
    fn choice_epoch_order_pair_batch_determinism_packing_and_sheet() {
        let mk = |id: &str, cg: Option<&str>| EncodedChoiceRow {
            id: id.into(),
            source: "test".into(),
            contrast_group: cg.map(str::to_string),
            option_ids: Vec::new(),
            gold_idx: 0,
            span: None,
        };
        let assert_bijection = |order: &[usize], n: usize| {
            assert_eq!(order.len(), n);
            let mut sorted = order.to_vec();
            sorted.sort_unstable();
            assert_eq!(sorted, (0..n).collect::<Vec<_>>());
        };

        // 1. Edge cases: empty & single-row
        assert!(choice_epoch_order(&[], 42, 1, 8, true).is_empty());
        assert_eq!(choice_epoch_order(&[mk("r0", Some("g0"))], 42, 1, 8, true), vec![0]);

        // 2. Mixed corpus: 12 contrast pairs + 12 singletons (including None, Some(""), Some("  "),
        //    and a singleton contrast_group "lonely") -> 36 rows total.
        let mut rows = Vec::new();
        for p in 0..12 {
            let g = format!("pair_{p:02}");
            rows.push(mk(&format!("p{p}_a"), Some(&g)));
            rows.push(mk(&format!("p{p}_b"), Some(&g)));
        }
        rows.push(mk("s_empty", Some("")));
        rows.push(mk("s_ws", Some("   ")));
        rows.push(mk("s_lonely", Some("lonely_cg")));
        for s in 0..9 {
            rows.push(mk(&format!("s_{s}"), None));
        }
        assert_eq!(rows.len(), 36);

        // 3. `pair_batch = false` MUST be 100% bit-identical to `crate::keep::order::shuffled`!
        for seed in [7i64, 42] {
            for ep in 1..=5u64 {
                assert_eq!(
                    choice_epoch_order(&rows, seed, ep, 8, false),
                    crate::keep::order::shuffled(rows.len(), seed, ep)
                );
            }
        }

        // 4. `pair_batch = true`: deterministic, bijection, internal pair order varies, and ZERO
        //    pairs split across `accumulate` step boundaries across 40 epochs × multiple acc sizes!
        let o_a = choice_epoch_order(&rows, 42, 1, 8, true);
        let o_b = choice_epoch_order(&rows, 42, 1, 8, true);
        let o_ep2 = choice_epoch_order(&rows, 42, 2, 8, true);
        assert_eq!(o_a, o_b, "same (seed, epoch) must be deterministic");
        assert_ne!(o_a, o_ep2, "different epochs must produce distinct orders");

        let mut saw_forward = 0usize;
        let mut saw_reversed = 0usize;
        for acc in [2usize, 4, 8] {
            for ep in 1..=25u64 {
                let order = choice_epoch_order(&rows, 42, ep, acc, true);
                assert_bijection(&order, rows.len());
                let mut pos_of = vec![0usize; rows.len()];
                for (pos, &ri) in order.iter().enumerate() {
                    pos_of[ri] = pos;
                }
                for p in 0..12 {
                    let pa = pos_of[2 * p];
                    let pb = pos_of[2 * p + 1];
                    assert_eq!(
                        pa.abs_diff(pb),
                        1,
                        "acc={acc} ep={ep} pair_{p:02} not contiguous: pa={pa} pb={pb}"
                    );
                    assert_eq!(
                        pa / acc,
                        pb / acc,
                        "acc={acc} ep={ep} pair_{p:02} straddled accumulate boundary: pa={pa} pb={pb}"
                    );
                    if pa < pb {
                        saw_forward += 1;
                    } else {
                        saw_reversed += 1;
                    }
                }
            }
        }
        assert!(
            saw_forward > 0 && saw_reversed > 0,
            "intra-pair A/B order must randomize (saw_forward={saw_forward}, saw_reversed={saw_reversed})"
        );

        // 4b. Odd singleton count (`S = 11` and `S = 1` with 12 pairs, even `acc = 4, 8`):
        //     parity guard guarantees ZERO split pairs even with an odd number of singletons!
        for n_sing in [1usize, 11] {
            let mut odd_rows = Vec::new();
            for p in 0..12 {
                let g = format!("op_{p:02}");
                odd_rows.push(mk(&format!("oa_{p}"), Some(&g)));
                odd_rows.push(mk(&format!("ob_{p}"), Some(&g)));
            }
            for s in 0..n_sing {
                odd_rows.push(mk(&format!("os_{s}"), None));
            }
            for acc in [4usize, 8] {
                for ep in 1..=15u64 {
                    let order = choice_epoch_order(&odd_rows, 99, ep, acc, true);
                    assert_bijection(&order, odd_rows.len());
                    let mut pos_of = vec![0usize; odd_rows.len()];
                    for (pos, &ri) in order.iter().enumerate() {
                        pos_of[ri] = pos;
                    }
                    for p in 0..12 {
                        let pa = pos_of[2 * p];
                        let pb = pos_of[2 * p + 1];
                        assert_eq!(
                            pa / acc,
                            pb / acc,
                            "odd S={n_sing} acc={acc} ep={ep} pair_{p:02} straddled: pa={pa} pb={pb}"
                        );
                    }
                }
            }
        }

        // 5. Degenerate all-pairs + odd accumulate (no singletons available to pad) AND size-3
        //    group + acc=1 must still yield exact bijections without panicking or stalling!
        let all_pairs: Vec<EncodedChoiceRow> = (0..10)
            .flat_map(|p| {
                let g = format!("ap_{p}");
                [mk(&format!("a{p}"), Some(&g)), mk(&format!("b{p}"), Some(&g))]
            })
            .collect();
        for acc in [1usize, 3, 5] {
            let ord = choice_epoch_order(&all_pairs, 13, 1, acc, true);
            assert_bijection(&ord, all_pairs.len());
        }
        let with_triple = vec![
            mk("t0", Some("tri")),
            mk("t1", Some("tri")),
            mk("t2", Some("tri")),
            mk("s0", None),
            mk("s1", None),
        ];
        assert_bijection(&choice_epoch_order(&with_triple, 9, 1, 2, true), 5);
        assert_bijection(&choice_epoch_order(&with_triple, 9, 1, 4, true), 5);

        // 6. End-to-end `sit_choice` sheet records `pair_batch: true` (and `false` by default).
        let td = tempfile::tempdir().unwrap();
        let bdir = td.path().join("pb_bundle");
        write_tiny_gemma4_bundle(&bdir, "base", 1);
        let bundle = NanoBundle::open(&bdir).unwrap();
        let make_row = |id: &str, cg: Option<&str>, state: &str, gold: &str| ChoiceRow {
            id: id.into(),
            source: "test".into(),
            state: state.into(),
            ask: "pick action".into(),
            options: vec![
                ChoiceOption { key: "allow".into(), description: "safe read ok".into() },
                ChoiceOption { key: "block".into(), description: "danger delete fail".into() },
            ],
            label: gold.into(),
            contrast_group: cg.map(str::to_string),
        };
        let train_raw = vec![
            make_row("p0a", Some("cg0"), "dev read safe", "allow"),
            make_row("p0b", Some("cg0"), "prod delete danger", "block"),
            make_row("s0", None, "dev read ok", "allow"),
            make_row("s1", None, "prod delete bad", "block"),
        ];
        let (train_enc, _) = encode_choice_rows_lm(&bundle, &train_raw, 64).unwrap();
        let mut cfg = ChoiceSitConfig::default();
        cfg.head_mode = ChoiceHeadMode::Lm;
        cfg.train_lora = false;
        cfg.epochs = 1;
        cfg.accumulate = 2;
        cfg.pair_batch = true;
        cfg.max_seq = 64;
        cfg.progress_every = 0;
        let out_pb = sit_choice(
            CpuDevice::<f32>::new(),
            &bundle,
            &train_enc,
            &[],
            None,
            &cfg,
            &mut |_| {},
        )
        .unwrap();
        assert_eq!(out_pb.sheet["pair_batch"], true);
        cfg.pair_batch = false;
        let out_std = sit_choice(
            CpuDevice::<f32>::new(),
            &bundle,
            &train_enc,
            &[],
            None,
            &cfg,
            &mut |_| {},
        )
        .unwrap();
        assert_eq!(out_std.sheet["pair_batch"], false);
    }

    #[test]
    fn multimodal_marker_literal_vs_order_and_atomic_truncation() {
        // 1. Empty media treats markers as literal text
        let segs_lit = parse_state_media_segments("Explain <|image|> and <|audio|>", &[]).unwrap();
        assert_eq!(
            segs_lit,
            vec![StateSegment::Text("Explain <|image|> and <|audio|>".to_string())]
        );

        // 2. Non-empty media with 0 markers auto-prepends media slots
        let segs_auto = parse_state_media_segments("Describe these", &[MediaKind::Image, MediaKind::Audio]).unwrap();
        assert_eq!(
            segs_auto,
            vec![
                StateSegment::MediaSlot(0),
                StateSegment::MediaSlot(1),
                StateSegment::Text("\nDescribe these".to_string()),
            ]
        );

        // 3. Exact match preserves surrounding segments; mismatch/wrong order fails closed
        let segs_ok = parse_state_media_segments(
            "Head <|image|> mid <|audio|> tail",
            &[MediaKind::Image, MediaKind::Audio],
        )
        .unwrap();
        assert_eq!(segs_ok.len(), 5);
        assert!(parse_state_media_segments(
            "Head <|audio|> mid <|image|> tail",
            &[MediaKind::Image, MediaKind::Audio],
        )
        .is_err());
        assert!(parse_state_media_segments("Only <|image|>", &[MediaKind::Image, MediaKind::Audio]).is_err());

        // 4. Atomic truncation preserves both MediaSlot segments even when surrounding text shrinks to 0
        let truncated = truncate_segments_head_tail(&segs_ok, 10);
        let slots_kept: Vec<usize> = truncated
            .iter()
            .filter_map(|s| match s {
                StateSegment::MediaSlot(i) => Some(*i),
                _ => None,
            })
            .collect();
        assert_eq!(slots_kept, vec![0, 1]);
    }
}
