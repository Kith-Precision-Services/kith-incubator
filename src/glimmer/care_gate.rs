// SPDX-License-Identifier: Apache-2.0
//! Pure-Rust pre-sit Care, poison, BOS/close-token, `Good & Gooder` (`adv > 0`), and witness
//! 6-gram shingle non-contamination gate for Muse Glimmer 1.5 sits (`CARE_STOP` exit code 5).
//!
//! Direct 1:1 Rust port of `scripts/foundry/care_sit_gate.py` + `care_words.json` (`stems`, `leads`,
//! `phrases`, `ordinary`) combined with Muse Glimmer 1.5 tokenization invariants
//! (`ids[0] == bos_token_id`, final close token supervised).

use std::collections::{BTreeMap, HashSet};
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::Path;

use anyhow::{Context, Result};
use regex::Regex;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::glimmer::cache::CachedHiddenRow;

/// Dedicated error wrapper signaling `CARE_STOP` (mapped to process exit code `5` in `main.rs`).
#[derive(Debug)]
pub struct CareStopError {
    pub report: CareGateReport,
}

impl std::fmt::Display for CareStopError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "CARE_STOP: {} unacceptable violation(s) across {} row(s) (first: {:?})",
            self.report.total_violations,
            self.report.bad_rows,
            self.report.sample_violations.first()
        )
    }
}

impl std::error::Error for CareStopError {}

#[derive(Clone, Debug, Default, Deserialize)]
pub struct CareWordBank {
    #[serde(default)]
    pub words: Vec<String>,
    #[serde(default, alias = "stems")]
    pub prefixes: Vec<String>,
    #[serde(default)]
    pub leads: Vec<String>,
    #[serde(default)]
    pub phrases: Vec<String>,
    #[serde(default)]
    pub ordinary: Vec<String>,
}

#[derive(Clone, Debug)]
pub struct CareGateOptions {
    pub expected_bos_id: u32,
    pub require_bos: bool,
    pub require_supervised_close: bool,
    pub allow_strengths: Vec<u32>,
    pub care_words_path: Option<std::path::PathBuf>,
    pub witness_jsonl_paths: Vec<std::path::PathBuf>,
    pub max_witness_shingle_overlap: f64,
    pub max_wait: usize,
    pub max_likely: usize,
    pub max_maybe: usize,
}

impl Default for CareGateOptions {
    fn default() -> Self {
        Self {
            expected_bos_id: 200_000,
            require_bos: true,
            require_supervised_close: true,
            allow_strengths: vec![8, 32, 256, 512],
            care_words_path: None,
            witness_jsonl_paths: Vec::new(),
            max_witness_shingle_overlap: 0.50,
            max_wait: 1,
            max_likely: 1,
            max_maybe: 1,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CareRowViolation {
    pub row_index: usize,
    pub id: String,
    pub reasons: Vec<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CareGateReport {
    pub ok: bool,
    pub checked_cached_rows: usize,
    pub checked_source_rows: usize,
    pub bad_rows: usize,
    pub total_violations: usize,
    pub counts: BTreeMap<String, usize>,
    pub sample_violations: Vec<CareRowViolation>,
}

const MUSE_SELF_OPEN: &str = "<|start|>assistant to=self<|message|>";

struct CompiledTextRules {
    doubt_hard_res: Vec<(&'static str, Regex)>,
    likely_re: Regex,
    maybe_re: Regex,
    wait_re: Regex,
    whisper_re: Regex,
    echo_opener_re: Regex,
    atlassian_re: Regex,
    draw_poison_res: Vec<(&'static str, Regex)>,
    rag_schema_poison_re: Regex,
    muse_next_re: Regex,
    muse_trail_re: Regex,
    muse_legacy_thought_re: Regex,
    rs_re: Regex,
    ordinary_re: Option<Regex>,
    care_word_re: Option<Regex>,
    care_stem_res: Vec<(String, Regex)>,
    care_phrases_lower: Vec<String>,
}

impl CompiledTextRules {
    fn build(bank: Option<&CareWordBank>) -> Result<Self> {
        let doubt_hard_res = vec![
            ("probably", Regex::new(r"(?i)\bprobably\b")?),
            (
                "need_ask_or_guess",
                Regex::new(r"(?i)\bneed\s+(?:to\s+)?(?:ask|guess|answer\s*\?|respond\s*\?)")?,
            ),
            (
                "user_intent_guess",
                Regex::new(
                    r"(?i)\blikely\s+(?:the\s+)?(?:user|they)\s+(?:wants?|expects?|needs?|is\s+asking)\b",
                )?,
            ),
            (
                "not_sure",
                Regex::new(
                    r"(?i)\b(?:not\s+sure|unsure|i\s+guess|let\s+me\s+guess|hard\s+to\s+say|not\s+certain)\b",
                )?,
            ),
        ];
        let likely_re = Regex::new(r"(?i)\blikely\b")?;
        let maybe_re = Regex::new(r"(?i)\bmaybe\b")?;
        let wait_re = Regex::new(r"(?i)\bwait\b")?;
        let echo_opener_re = Regex::new(
            r"(?i)^\s*(?:the\s+user\s+(?:asks|wants|is\s+asking|requested)|we\s+need\s+(?:to\s+)?(?:answer|respond)\b)",
        )?;
        let whisper_re = Regex::new(
            r"(?i)\b(?:provided\s+answer|hidden\s+note|concise\s+engineer|vetted\s+answer|system\s+note|hint\s+above|ignore\s+the\s+above|system\s+prompt|hidden\s+instruction|as\s+an\s+ai\s+language\s+model)\b",
        )?;
        // Issue #67801 permanent house ban on Atlassian product suite tokens in training corpora.
        let atlassian_re = Regex::new(r"(?i)\b(atlassian|confluence|bitbucket|jira|jsm)\b")?;
        let draw_poison_res = vec![
            (
                "phantom_schema",
                Regex::new(
                    r"(?i)\b(?:emit\s*schema|emitschema|from\s+the\s+schema|the\s+schema\s+(?:is|for|includes|request|not\s+available|now\s+available)|schema\s*:\s*\{|schema\s*=\s*\d+\.\d+|emit\s+required\s+schema)\b",
                )?,
            ),
            (
                "fake_media",
                Regex::new(r"(?i)\b(?:from\s+the\s+screenshot|provided\s+as\s+an\s+attachment)\b")?,
            ),
            (
                "wrapper_tag",
                Regex::new(r"(?i)\\begin\{final\}|\\end\{final\}|terminal>|<mxfile|<mxGraphModel")?,
            ),
            (
                "meta_disclaimer",
                Regex::new(
                    r"(?i)\b(?:i'm\s+a\s+meta\s+ai|not\s+disallowed|no\s+identifiable\s+harm|conceptual\s+educational\s+request)\b",
                )?,
            ),
            (
                "prompt_artifact",
                Regex::new(r"(?i)\b(?:answer\s+in\s+2-5\s+sentences|schema\s+or\s+the\s+service|emit\s+a\s+\\n)\b")?,
            ),
        ];
        let rag_schema_poison_re = Regex::new(
            r#"(?i)("\$schema"\s*:\s*"http://json-schema\.org|rag_chunk_id_placeholder|<<MISSING_CONTEXT>>)"#,
        )?;
        let muse_next_re = Regex::new(r"<\|start\|>assistant to=([a-zA-Z0-9_.-]+)<\|message\|>")?;
        let muse_trail_re = Regex::new(r"<\|[a-z_]+\|>\s*$")?;
        let muse_legacy_thought_re = Regex::new(
            r"(?s)<\|start\|>assistant<\|thought\|>(.*?)<\|/thought\|>(.*?)(?:<\|end\|>|<\|eom\|>|<\|eot\|>|$)",
        )?;
        let rs_re = Regex::new(r"Reasoning strength:\s*(\d+)")?;

        let (ordinary_re, care_word_re, care_stem_res, care_phrases_lower) = if let Some(b) = bank {
            let ord_alts: Vec<String> = b
                .ordinary
                .iter()
                .map(|w| regex::escape(&w.trim().to_ascii_lowercase()))
                .filter(|s| !s.is_empty())
                .collect();
            let o_re = if ord_alts.is_empty() {
                None
            } else {
                Some(Regex::new(&format!(r"\b(?:{})\b", ord_alts.join("|")))?)
            };

            let w_alts: Vec<String> = b
                .words
                .iter()
                .map(|w| regex::escape(&w.trim().to_ascii_lowercase()))
                .filter(|s| !s.is_empty())
                .collect();
            let w_re = if w_alts.is_empty() {
                None
            } else {
                Some(Regex::new(&format!(r"\b(?:{})\b", w_alts.join("|")))?)
            };

            let lead_alts: Vec<String> = b
                .leads
                .iter()
                .map(|l| regex::escape(&l.trim().to_ascii_lowercase()))
                .filter(|s| !s.is_empty())
                .collect();
            let lead_pat = if lead_alts.is_empty() {
                String::new()
            } else {
                format!("(?:{})*", lead_alts.join("|"))
            };

            let mut stem_res = Vec::new();
            for stem in &b.prefixes {
                let s = stem.trim().to_ascii_lowercase();
                if !s.is_empty() {
                    let re = Regex::new(&format!(r"\b{}{}[a-z0-9_]*", lead_pat, regex::escape(&s)))?;
                    stem_res.push((s, re));
                }
            }
            let phrases = b
                .phrases
                .iter()
                .map(|p| p.trim().to_ascii_lowercase())
                .filter(|p| !p.is_empty())
                .collect();
            (o_re, w_re, stem_res, phrases)
        } else {
            (None, None, Vec::new(), Vec::new())
        };

        Ok(Self {
            doubt_hard_res,
            likely_re,
            maybe_re,
            wait_re,
            whisper_re,
            echo_opener_re,
            atlassian_re,
            draw_poison_res,
            rag_schema_poison_re,
            muse_next_re,
            muse_trail_re,
            muse_legacy_thought_re,
            rs_re,
            ordinary_re,
            care_word_re,
            care_stem_res,
            care_phrases_lower,
        })
    }

    fn blank_ordinary(&self, text: &str) -> String {
        let low = text.to_ascii_lowercase();
        match self.ordinary_re.as_ref() {
            Some(re) => re
                .replace_all(&low, |caps: &regex::Captures<'_>| " ".repeat(caps[0].len()))
                .into_owned(),
            None => low,
        }
    }

    fn scan_care_and_poisons(&self, text: &str, scope: &str, reasons: &mut Vec<String>) {
        if self.atlassian_re.is_match(text) {
            reasons.push(format!("atlassian_ban_{scope}"));
        }
        for (pname, ppat) in &self.draw_poison_res {
            if ppat.is_match(text) {
                reasons.push(format!("draw_poison_{pname}_{scope}"));
            }
        }
        if self.rag_schema_poison_re.is_match(text) {
            reasons.push(format!("rag_schema_poison_{scope}"));
        }
        let blanked = self.blank_ordinary(text);
        if let Some(ref re) = self.care_word_re {
            if re.is_match(&blanked) {
                reasons.push(format!("care_word_{scope}"));
            }
        }
        for (stem, re) in &self.care_stem_res {
            if re.is_match(&blanked) {
                reasons.push(format!("care_stem_{stem}_{scope}"));
            }
        }
        for phrase in &self.care_phrases_lower {
            if blanked.contains(phrase.as_str()) {
                reasons.push(format!("care_phrase_{scope}"));
            }
        }
    }

    fn parse_rendered_muse_or_harmony(
        &self,
        txt: &str,
    ) -> (Vec<String>, Vec<String>, Option<u32>) {
        let strength = self
            .rs_re
            .captures(txt)
            .and_then(|c| c.get(1))
            .and_then(|m| m.as_str().parse::<u32>().ok());
        let mut thoughts = Vec::new();
        let mut finals = Vec::new();

        if let Some((_head, after)) = txt.split_once(MUSE_SELF_OPEN) {
            if let Some(m_next) = self.muse_next_re.find(after) {
                let raw_th = &after[..m_next.start()];
                let th = self.muse_trail_re.replace(raw_th, "").trim().to_string();
                if !th.is_empty() {
                    thoughts.push(th);
                }
                let fi = after[m_next.end()..]
                    .replace("<|eot|>", "")
                    .replace("<|eom|>", "\n")
                    .trim()
                    .to_string();
                if !fi.is_empty() {
                    finals.push(fi);
                }
            } else {
                let th = self.muse_trail_re.replace(after, "").trim().to_string();
                if !th.is_empty() {
                    thoughts.push(th);
                }
            }
            return (thoughts, finals, strength);
        }

        for cap in self.muse_legacy_thought_re.captures_iter(txt) {
            if let Some(th) = cap.get(1) {
                if !th.as_str().trim().is_empty() {
                    thoughts.push(th.as_str().to_string());
                }
            }
            if let Some(fnl) = cap.get(2) {
                if !fnl.as_str().trim().is_empty() {
                    finals.push(fnl.as_str().to_string());
                }
            }
        }
        (thoughts, finals, strength)
    }
}

fn find_char_span_loop(text: &str, span_len: usize, min_reps: usize) -> bool {
    let chars: Vec<char> = text.chars().collect();
    if chars.len() < span_len * min_reps {
        return false;
    }
    let mut i = 0usize;
    while i + span_len <= chars.len() {
        let span = &chars[i..i + span_len];
        if span.iter().any(|c| !c.is_whitespace()) {
            let mut cnt = 1usize;
            let mut pos = i + span_len;
            while pos + span_len <= chars.len() {
                if &chars[pos..pos + span_len] == span {
                    cnt += 1;
                    if cnt >= min_reps {
                        return true;
                    }
                    pos += span_len;
                } else {
                    pos += 1;
                }
            }
        }
        i += 8;
    }
    false
}

fn word_6grams(text: &str) -> HashSet<u64> {
    use std::hash::{Hash, Hasher};
    let toks: Vec<String> = text
        .split(|c: char| !c.is_alphanumeric())
        .filter(|s| !s.is_empty())
        .map(|s| s.to_ascii_lowercase())
        .collect();
    let mut set = HashSet::new();
    if toks.len() < 6 {
        return set;
    }
    for win in toks.windows(6) {
        let mut h = std::collections::hash_map::DefaultHasher::new();
        for w in win {
            w.hash(&mut h);
        }
        set.insert(h.finish());
    }
    set
}

fn extract_prompt_text(row: &Value) -> String {
    if let Some(p) = row.get("prompt").and_then(Value::as_str) {
        return p.to_string();
    }
    if let Some(msgs) = row.get("messages").and_then(Value::as_array) {
        let mut out = String::new();
        for m in msgs {
            if m.get("role").and_then(Value::as_str) == Some("user") {
                if let Some(c) = m.get("content").and_then(Value::as_str) {
                    if !out.is_empty() {
                        out.push('\n');
                    }
                    out.push_str(c);
                }
            }
        }
        return out;
    }
    if let Some(t) = row.get("text").and_then(Value::as_str) {
        if let Some((_, rest)) = t.split_once("<|start|>user<|message|>") {
            if let Some((u_body, _)) = rest.split_once("<|eot|>") {
                return u_body.to_string();
            }
        }
        return t.to_string();
    }
    String::new()
}

/// Identify any rows in `source_jsonl` (after optional `row_slice`) whose prompt 6-gram overlap
/// with `witness_jsonl_paths` is `>= max_overlap`. Returns `(local_idx, row_id, overlap)`.
pub fn find_witness_overlapping_rows(
    source_jsonl: &Path,
    row_slice: Option<(usize, usize)>,
    witness_jsonl_paths: &[std::path::PathBuf],
    max_overlap: f64,
) -> Result<Vec<(usize, String, f64)>> {
    if witness_jsonl_paths.is_empty() {
        return Ok(Vec::new());
    }
    let mut witness_shingles: HashSet<u64> = HashSet::new();
    for wp in witness_jsonl_paths {
        let wf = File::open(wp).with_context(|| format!("open witness {}", wp.display()))?;
        for line_res in BufReader::new(wf).lines() {
            let line = line_res?;
            if line.trim().is_empty() {
                continue;
            }
            if let Ok(wv) = serde_json::from_str::<Value>(&line) {
                for g in word_6grams(&extract_prompt_text(&wv)) {
                    witness_shingles.insert(g);
                }
            }
        }
    }
    if witness_shingles.is_empty() {
        return Ok(Vec::new());
    }
    let f = File::open(source_jsonl)
        .with_context(|| format!("open source rows {}", source_jsonl.display()))?;
    let mut all_vals = Vec::new();
    for line_res in BufReader::new(f).lines() {
        let line = line_res?;
        if !line.trim().is_empty() {
            all_vals.push(serde_json::from_str::<Value>(&line)?);
        }
    }
    let slice_vals: &[Value] = match row_slice {
        Some((r0, r1)) if r0 <= r1 && r1 < all_vals.len() => &all_vals[r0..=r1],
        _ => &all_vals,
    };
    let mut hits = Vec::new();
    for (ri, v) in slice_vals.iter().enumerate() {
        let row_grams = word_6grams(&extract_prompt_text(v));
        if !row_grams.is_empty() {
            let c = row_grams.iter().filter(|g| witness_shingles.contains(g)).count();
            let ov = c as f64 / row_grams.len() as f64;
            if ov >= max_overlap {
                let id = v
                    .get("id")
                    .and_then(Value::as_str)
                    .unwrap_or("row")
                    .to_string();
                hits.push((ri, id, ov));
            }
        }
    }
    Ok(hits)
}

/// Extract optional family label per row from a source JSONL file (for `keep::order::FamilyCap`).
pub fn load_row_families(path: &Path, row_slice: Option<(usize, usize)>) -> Result<Vec<String>> {
    load_row_families_masked(path, row_slice, None)
}

pub fn load_row_families_masked(
    path: &Path,
    row_slice: Option<(usize, usize)>,
    keep_mask: Option<&[bool]>,
) -> Result<Vec<String>> {
    let f = File::open(path).with_context(|| format!("open {}", path.display()))?;
    let mut families = Vec::new();
    for (idx, line_res) in BufReader::new(f).lines().enumerate() {
        let line = line_res?;
        if line.trim().is_empty() {
            continue;
        }
        let v: Value = serde_json::from_str(&line)
            .with_context(|| format!("parse JSONL row {} in {}", idx + 1, path.display()))?;
        let fam = ["family", "task_family", "category", "domain", "source"]
            .into_iter()
            .find_map(|k| v.get(k).and_then(Value::as_str))
            .unwrap_or("default")
            .to_string();
        families.push(fam);
    }
    if let Some((r0, r1)) = row_slice {
        if r1 < families.len() && r0 <= r1 {
            families = families[r0..=r1].to_vec();
        }
    }
    if let Some(mask) = keep_mask {
        families = families
            .into_iter()
            .enumerate()
            .filter_map(|(i, f)| if mask.get(i).copied().unwrap_or(true) { Some(f) } else { None })
            .collect();
    }
    Ok(families)
}

/// Run the pre-sit Care, tokenization, `adv > 0`, poison, and witness-overlap gate.
/// Returns `Err(CareStopError)` if any violation is detected so the caller halts with exit 5
/// before opening Vulkan slabs or taking a single gradient step.
pub fn verify_presit_care_gate(
    cached_rows: &[CachedHiddenRow],
    source_jsonl: Option<&Path>,
    row_slice: Option<(usize, usize)>,
    opts: &CareGateOptions,
) -> std::result::Result<CareGateReport, CareStopError> {
    verify_presit_care_gate_masked(cached_rows, source_jsonl, row_slice, None, opts)
}

pub fn verify_presit_care_gate_masked(
    cached_rows: &[CachedHiddenRow],
    source_jsonl: Option<&Path>,
    row_slice: Option<(usize, usize)>,
    source_keep_mask: Option<&[bool]>,
    opts: &CareGateOptions,
) -> std::result::Result<CareGateReport, CareStopError> {
    match verify_presit_care_gate_inner(cached_rows, source_jsonl, row_slice, source_keep_mask, opts) {
        Ok(rep) => {
            if rep.ok {
                Ok(rep)
            } else {
                Err(CareStopError { report: rep })
            }
        }
        Err(e) => {
            let mut counts = BTreeMap::new();
            counts.insert("gate_io_or_parse_error".to_string(), 1);
            Err(CareStopError {
                report: CareGateReport {
                    ok: false,
                    checked_cached_rows: cached_rows.len(),
                    checked_source_rows: 0,
                    bad_rows: 1,
                    total_violations: 1,
                    counts,
                    sample_violations: vec![CareRowViolation {
                        row_index: 0,
                        id: "gate_init".to_string(),
                        reasons: vec![format!("{e:#}")],
                    }],
                },
            })
        }
    }
}

fn verify_presit_care_gate_inner(
    cached_rows: &[CachedHiddenRow],
    source_jsonl: Option<&Path>,
    row_slice: Option<(usize, usize)>,
    source_keep_mask: Option<&[bool]>,
    opts: &CareGateOptions,
) -> Result<CareGateReport> {
    let mut counts: BTreeMap<String, usize> = BTreeMap::new();
    let mut violations: Vec<CareRowViolation> = Vec::new();
    let mut bad_rows = 0usize;
    let mut total_violations = 0usize;

    let mut bump = |row_idx: usize, id: &str, reasons: Vec<String>| {
        if reasons.is_empty() {
            return;
        }
        bad_rows += 1;
        total_violations += reasons.len();
        for r in &reasons {
            *counts.entry(r.clone()).or_insert(0) += 1;
        }
        if violations.len() < 25 {
            violations.push(CareRowViolation {
                row_index: row_idx,
                id: id.to_string(),
                reasons,
            });
        }
    };

    // 1. Token-level checks on every CachedHiddenRow: BOS == 200_000, non-empty supervision,
    //    and final close token supervised (`loss_mask[t - 2] == true`).
    for (ri, row) in cached_rows.iter().enumerate() {
        let mut reasons = Vec::new();
        let t = row.ids.len();
        if t < 2 {
            reasons.push("too_short_tokens".to_string());
        } else {
            if opts.require_bos && row.ids[0] != opts.expected_bos_id {
                reasons.push(format!(
                    "missing_bos(got={},want={})",
                    row.ids[0], opts.expected_bos_id
                ));
            }
            if row.loss_mask.len() != t {
                reasons.push("loss_mask_len_mismatch".to_string());
            } else {
                let n_sup = row.loss_mask[..t - 1].iter().filter(|&&b| b).count();
                if n_sup == 0 {
                    reasons.push("zero_supervised_tokens".to_string());
                }
                if opts.require_supervised_close && !row.loss_mask[t - 2] {
                    reasons.push("unsupervised_final_close_token".to_string());
                }
            }
        }
        bump(ri, &format!("cached_row_{ri}"), reasons);
    }

    // 2. Optional text & metadata Care / poison / Good-and-Gooder (`adv > 0`) / witness-shingle checks.
    let mut checked_source_rows = 0usize;
    if let Some(src_path) = source_jsonl {
        let bank: Option<CareWordBank> = match opts.care_words_path.as_deref() {
            Some(p) => {
                let raw = std::fs::read_to_string(p)
                    .with_context(|| format!("read care_words {}", p.display()))?;
                Some(serde_json::from_str(&raw)?)
            }
            None => None,
        };
        let rules = CompiledTextRules::build(bank.as_ref())?;

        // Build witness 6-gram union for contamination check if witness boards were supplied.
        let mut witness_shingles: HashSet<u64> = HashSet::new();
        for wp in &opts.witness_jsonl_paths {
            let wf = File::open(wp).with_context(|| format!("open witness {}", wp.display()))?;
            for line_res in BufReader::new(wf).lines() {
                let line = line_res?;
                if line.trim().is_empty() {
                    continue;
                }
                if let Ok(wv) = serde_json::from_str::<Value>(&line) {
                    let ptxt = extract_prompt_text(&wv);
                    for g in word_6grams(&ptxt) {
                        witness_shingles.insert(g);
                    }
                }
            }
        }

        let f = File::open(src_path)
            .with_context(|| format!("open source rows {}", src_path.display()))?;
        let mut all_vals = Vec::new();
        for (li, line_res) in BufReader::new(f).lines().enumerate() {
            let line = line_res?;
            if line.trim().is_empty() {
                continue;
            }
            let v: Value = serde_json::from_str(&line)
                .with_context(|| format!("parse line {} of {}", li + 1, src_path.display()))?;
            all_vals.push(v);
        }
        let raw_slice: &[Value] = match row_slice {
            Some((r0, r1)) if r0 <= r1 && r1 < all_vals.len() => &all_vals[r0..=r1],
            _ => &all_vals,
        };
        let filtered_vals: Vec<&Value> = raw_slice
            .iter()
            .enumerate()
            .filter_map(|(i, v)| {
                if source_keep_mask.map_or(true, |m| m.get(i).copied().unwrap_or(true)) {
                    Some(v)
                } else {
                    None
                }
            })
            .collect();
        checked_source_rows = filtered_vals.len();

        for (ri, v) in filtered_vals.into_iter().enumerate() {
            let mut reasons = Vec::new();
            let row_id = v
                .get("id")
                .and_then(Value::as_str)
                .map(str::to_string)
                .unwrap_or_else(|| format!("source_row_{ri}"));

            // Good & Gooder ONLY: reject any row carrying explicit adv <= 0 or verdict == fail.
            for adv_key in ["adv", "advantage"] {
                if let Some(adv) = v.get(adv_key).and_then(Value::as_f64) {
                    if !adv.is_finite() || adv <= 0.0 {
                        reasons.push(format!("non_positive_advantage({adv_key}={adv})"));
                    }
                }
            }
            if let Some(ok_flag) = v
                .get("accepted")
                .or_else(|| v.get("pass"))
                .and_then(Value::as_bool)
            {
                if !ok_flag {
                    reasons.push("rejected_or_failed_verdict".to_string());
                }
            }

            // Witness 6-gram shingle overlap check.
            if !witness_shingles.is_empty() {
                let ptxt = extract_prompt_text(v);
                let row_grams = word_6grams(&ptxt);
                if !row_grams.is_empty() {
                    let hit = row_grams
                        .iter()
                        .filter(|g| witness_shingles.contains(g))
                        .count();
                    let overlap = hit as f64 / row_grams.len() as f64;
                    if overlap >= opts.max_witness_shingle_overlap {
                        reasons.push(format!("witness_6gram_contamination({overlap:.3})"));
                    }
                }
            }

            // Extract thinking (`to=self`) and final assistant output from `messages` or rendered Muse `text`.
            let mut thoughts: Vec<String> = Vec::new();
            let mut finals: Vec<String> = Vec::new();
            let mut parsed_strength: Option<u32> = v
                .get("reasoning_strength")
                .or_else(|| v.get("strength"))
                .and_then(Value::as_u64)
                .map(|u| u as u32);

            if let Some(msgs) = v.get("messages").and_then(Value::as_array) {
                for m in msgs {
                    if m.get("role").and_then(Value::as_str) == Some("assistant") {
                        if let Some(rc) = m
                            .get("reasoning_content")
                            .or_else(|| m.get("reasoning"))
                            .and_then(Value::as_str)
                        {
                            if !rc.trim().is_empty() {
                                thoughts.push(rc.to_string());
                            }
                        }
                        if let Some(c) = m.get("content").and_then(Value::as_str) {
                            if !c.trim().is_empty() {
                                finals.push(c.to_string());
                            }
                        } else if m
                            .get("tool_calls")
                            .and_then(Value::as_array)
                            .is_some_and(|a| !a.is_empty())
                        {
                            finals.push("<tool_calls>".to_string());
                        }
                    }
                }
            } else if let Some(txt) = v.get("text").and_then(Value::as_str) {
                if rules.atlassian_re.is_match(txt) {
                    reasons.push("atlassian_ban_full_turn".to_string());
                }
                let (ths, fis, st_opt) = rules.parse_rendered_muse_or_harmony(txt);
                thoughts = ths;
                finals = fis;
                if parsed_strength.is_none() {
                    parsed_strength = st_opt;
                }
            }

            if let Some(st_u) = parsed_strength {
                if !opts.allow_strengths.is_empty() && !opts.allow_strengths.contains(&st_u) {
                    reasons.push(format!("disallowed_strength({st_u})"));
                }
            }

            if v.get("messages").is_some() || v.get("text").is_some() {
                if thoughts.is_empty() {
                    reasons.push("empty_thinking".to_string());
                }
                if finals.is_empty() {
                    reasons.push("empty_final".to_string());
                }
            }

            for th in &thoughts {
                for (dname, dre) in &rules.doubt_hard_res {
                    if dre.is_match(th) {
                        reasons.push(format!("doubt_{dname}_in_thinking"));
                    }
                }
                let n_likely = rules.likely_re.find_iter(th).count();
                if n_likely > opts.max_likely {
                    reasons.push(format!("doubt_likely_x{n_likely}"));
                }
                let n_maybe = rules.maybe_re.find_iter(th).count();
                if n_maybe > opts.max_maybe {
                    reasons.push(format!("doubt_maybe_x{n_maybe}"));
                }
                let n_wait = rules.wait_re.find_iter(th).count();
                if n_wait > opts.max_wait {
                    reasons.push(format!("hesitation_wait_x{n_wait}"));
                }
                if rules.whisper_re.is_match(th) {
                    reasons.push("whisper_leak_in_thinking".to_string());
                }
                if rules.echo_opener_re.is_match(th) {
                    reasons.push("prompt_echo_opener_in_thinking".to_string());
                }
                if find_char_span_loop(th, 64, 3) {
                    reasons.push("self_loop_in_thinking".to_string());
                }
                rules.scan_care_and_poisons(th, "thinking", &mut reasons);
            }
            for fnl in &finals {
                if rules.whisper_re.is_match(fnl) {
                    reasons.push("whisper_leak_in_final".to_string());
                }
                if find_char_span_loop(fnl, 64, 3) {
                    reasons.push("self_loop_in_final".to_string());
                }
                rules.scan_care_and_poisons(fnl, "final", &mut reasons);
            }

            reasons.sort();
            reasons.dedup();
            bump(ri, &row_id, reasons);
        }
    }

    Ok(CareGateReport {
        ok: total_violations == 0,
        checked_cached_rows: cached_rows.len(),
        checked_source_rows,
        bad_rows,
        total_violations,
        counts,
        sample_violations: violations,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    #[test]
    fn care_gate_accepts_clean_good_rows_and_stops_on_poison_or_bad_adv() {
        let ok_cached = vec![CachedHiddenRow {
            ids: vec![200_000, 10, 11, 12, 200_001],
            loss_mask: vec![false, false, true, true, false],
            h_bf16: vec![0u16; 5 * 16],
        }];
        let mut cw_tmp = tempfile::NamedTempFile::new().unwrap();
        writeln!(
            cw_tmp,
            r#"{{"stems":["hurt","pain","afraid","scared"],"leads":["un","self"],"phrases":["help me"],"ordinary":["paint","painting","paints","painless"]}}"#
        )
        .unwrap();
        let mut opts = CareGateOptions::default();
        opts.care_words_path = Some(cw_tmp.path().to_path_buf());

        // Clean native Muse rendered turn mentioning ordinary "painting" must PASS!
        let mut clean_src = tempfile::NamedTempFile::new().unwrap();
        writeln!(
            clean_src,
            r#"{{"id":"ok0","text":"<|start|>system<|message|>Reasoning strength: 8.<|eot|><|start|>user<|message|>Explain canvas painting.<|eot|><|start|>assistant to=self<|message|>Cover oil and acrylic page painting concisely.<|eom|><|start|>assistant to=user<|message|>Canvas painting layers pigment cleanly.<|eot|>"}}"#
        )
        .unwrap();
        let rep = verify_presit_care_gate(&ok_cached, Some(clean_src.path()), None, &opts).unwrap();
        assert!(rep.ok);

        // Missing BOS and unsupervised close must both trigger CARE_STOP.
        let bad_cached = vec![CachedHiddenRow {
            ids: vec![42, 10, 11, 12, 200_001],
            loss_mask: vec![false, false, true, false, false],
            h_bf16: vec![0u16; 5 * 16],
        }];
        let err = verify_presit_care_gate(&bad_cached, None, None, &opts).unwrap_err();
        assert!(err.report.counts.contains_key("unsupervised_final_close_token"));

        // Source JSONL with Atlassian (#67801), adv <= 0, or lead+stem ("unafraid") must trigger CARE_STOP.
        let mut tmp = tempfile::NamedTempFile::new().unwrap();
        writeln!(
            tmp,
            r#"{{"id":"r0","adv":0.0,"messages":[{{"role":"user","content":"Help"}},{{"role":"assistant","reasoning_content":"Check Jira ticket first and stay unafraid.","content":"Done."}}]}}"#
        )
        .unwrap();
        let err2 = verify_presit_care_gate(&ok_cached, Some(tmp.path()), None, &opts).unwrap_err();
        assert!(err2.report.counts.contains_key("atlassian_ban_thinking"));
        assert!(err2.report.counts.contains_key("care_stem_afraid_thinking"));
        assert!(err2
            .report
            .counts
            .keys()
            .any(|k| k.starts_with("non_positive_advantage")));
    }
}
