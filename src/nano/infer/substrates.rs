// SPDX-License-Identifier: Apache-2.0
//! Declarative pre-serve inference substrates for Nano v2.
//!
//! Pure, device-independent helpers shared by the inference engine and HTTP server:
//! - Temperature resolution, rounding, softmax, competing log-odds, and ladder folding
//! - Retrieval / one-line entailment / multi-line segment routing and text shape parsers
//! - Configurable urgency outage triggers (`triggers.json`) and structured fact extraction
//! - Configurable model-routing profiles (`route_profile.json`) with exact 672-combo
//!   attribute marginalization, band/lever/cost tie-breaking, and conditional stand-ins

use std::collections::{BTreeMap, BTreeSet};
use std::sync::OnceLock;

use anyhow::{bail, Context, Result};
use regex::Regex;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

// ---------------------------------------------------------------------------
// Constants (defined once, composed everywhere)
// ---------------------------------------------------------------------------

pub const ORGANS: [&str; 5] = ["score", "ns", "noul", "choice", "urgency"];
pub const ROUTE_ASK: &str = "Which model should take this task?";
pub const WELL_Q: &str = "Does Row 0 answer the ask?";
pub const WELL_Q_NEG: &str = "Does Row 0 fail to answer the ask?";
pub const WT_ASK: &str = "Which tool does this breath want?";
pub const WT_KEYS: [&str; 2] = ["look", "make"];
pub const W5L_MIN_BODY: usize = 120;

pub const LEVELS_5: [&str; 5] = ["none", "low", "medium", "high", "now"];
pub const URGENCY_DEFAULT: [&str; 5] = [
    "Whenever",
    "This week",
    "Today",
    "Within the hour",
    "Drop everything",
];
pub const CONTRACT_5: [&str; 5] = ["Whenever", "This week", "Today", "Within the hour", "Now"];
pub const TRIM_RUNGS: [&str; 4] = [
    "not at all",
    "a thread",
    "it answers part",
    "it answers the ask",
];

pub const DOMAINS: [&str; 7] = [
    "code",
    "math_science",
    "systems_infra",
    "writing",
    "review_audit",
    "research",
    "chat_admin",
];
pub const ATTR_GROUPS: [(&str, usize, usize); 5] = [
    ("depth", 0, 4),
    ("stakes", 4, 8),
    ("horizon", 8, 11),
    ("domain", 11, 18),
    ("bulk", 18, 20),
];
pub const PROFILE_TIE: f64 = 0.10;

/// Structured 5-attribute prompts (`depth[4] | stakes[4] | horizon[3] | domain[7] | bulk[2]`)
/// matching `ATTR_GROUPS` and `DOMAINS` in exact index order for `choice_lm` route profiling.
pub const ROUTE_ATTR_PROMPTS: [(&str, &[(&str, &str)]); 5] = [
    (
        "What reasoning depth does this task require?",
        &[
            ("0", "trivial — simple lookup, one-liner, or straightforward reply"),
            ("1", "light — brief analysis or small self-contained change"),
            ("2", "deep — multi-step reasoning, design, or non-trivial code"),
            ("3", "frontier — hardest research, architecture, or complex debugging"),
        ],
    ),
    (
        "What are the stakes if this task goes wrong?",
        &[
            ("0", "low — casual or easily reversible, minimal impact"),
            ("1", "moderate — normal day-to-day engineering or writing"),
            ("2", "high — production, security, financial, or user-facing impact"),
            ("3", "critical — irreversible, safety-critical, or mission-critical"),
        ],
    ),
    (
        "What is the time horizon and multi-step scope of this task?",
        &[
            ("0", "short — single turn or immediate quick answer"),
            ("1", "medium — multi-step task within one session"),
            ("2", "long — extended multi-file, multi-stage, or ongoing project"),
        ],
    ),
    (
        "Which primary domain best describes this task?",
        &[
            ("code", "code — software engineering, coding, debugging, refactoring"),
            ("math_science", "math_science — mathematics, physics, statistics, scientific proof"),
            ("systems_infra", "systems_infra — systems, DevOps, Linux, networking, databases, GPU/infra"),
            ("writing", "writing — prose, documentation, copywriting, editing"),
            ("review_audit", "review_audit — code review, security audit, verification, QA"),
            ("research", "research — literature synthesis, investigation, technical research"),
            ("chat_admin", "chat_admin — general chat, scheduling, admin, light coordination"),
        ],
    ),
    (
        "Is this a single focused request or high-volume bulk work?",
        &[
            ("0", "single — one focused task or item"),
            ("1", "bulk — high-volume repetitive batch or mass classification"),
        ],
    ),
];

/// Centered linear logit tilt for `score_trim_tilt`: positive tilt shifts mass toward higher rungs,
/// negative tilt shifts mass toward lower rungs, and `0.0` (or `K < 2`) is an exact no-op.
pub fn apply_score_trim_tilt(logits: &mut [f64], tilt: f64) {
    let k = logits.len();
    if k < 2 || !tilt.is_finite() || tilt == 0.0 {
        return;
    }
    let center = (k as f64 - 1.0) / 2.0;
    let half_span = center.max(1.0);
    for (i, z) in logits.iter_mut().enumerate() {
        *z += tilt * ((i as f64) - center) / half_span;
    }
}

// ---------------------------------------------------------------------------
// Compiled regexes (initialized once per process)
// ---------------------------------------------------------------------------

fn re_urgency_ask() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"(?i)\burgen|time[- ]?sensitiv").unwrap())
}

fn re_trim_q() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"\A\s*How well does Row \d+ answer the ask\?\s*\z").unwrap())
}

fn re_row_line() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"(?i)\ARow\s+(\d+)\b").unwrap())
}

fn re_ask_row() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"(?i)\bRow\s+(\d+)\b").unwrap())
}

fn re_row_i() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"\bRow (\d+)\b").unwrap())
}

fn re_row0_search() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"(?m)^Row 0(?: \([^)]*\))?: ").unwrap())
}

fn re_row0_start() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"\ARow 0(?: \([^)]*\))?: ").unwrap())
}

fn re_banner() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"(?s)>\s*\*\*Mirrored from `?[\w.-]+:[^*`]+?`?\*\*(?:.*?Browse here; change there\.)?\s*")
            .unwrap()
    })
}

fn re_heading() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"\A#+ [^\n*]*").unwrap())
}

fn re_task_kind() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"\A\s*Task kind:\s*([A-Za-z-]+)").unwrap())
}

fn re_sentence_split() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"[.!?]\s+").unwrap())
}

fn re_generic_retrieval() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(
            r#"(?s)(?:^|\n)(?:Query|Ask|Asked):\s*"[^\n]*"\s*\nRow\s+\d+\b|(?:^|\n)Row\s+\d+\b[^\n]*\n(?:Query|Ask|Asked):\s*""#,
        )
        .unwrap()
    })
}

fn re_compat_retrieval() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r#"(?s)(?:^|\n)[\w-]+ asked (?:it|the) well: "|\A[\w-]+ asked about .+?\. The row says: "#)
            .unwrap()
    })
}

fn re_one_row_retrieval() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(
            r#"(?s)\A(?:(?:Query|Ask|Asked):\s*"[^\n]*"|[\w-]+ asked (?:it|the) well: "[^\n]*")\nRow 0\b[^\n]*\z"#,
        )
        .unwrap()
    })
}

fn re_held() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"(?i)\bheld(?:\s+for)?\s*[:=]?\s*(\d+(?:\.\d+)?)\s*(s|sec|secs|seconds?|m|min|mins|minutes?|h|hr|hrs|hours?)\b")
            .unwrap()
    })
}

fn re_ann() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"(?i)\bannounced\s*[:=]?\s*(yes|no|true|false)\b").unwrap())
}

fn re_wait() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"(?i)\bwaiting on\s*[:=]\s*([^.;\n]+)").unwrap())
}

fn re_window() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"(?i)\bwindow\s*[:=]\s*(\d+(?:\.\d+)?)\s*(s|sec|secs|seconds?|m|min|mins|minutes?|h|hr|hrs|hours?)\b")
            .unwrap()
    })
}

fn re_deadline() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"(?i)\bdeadline\s*[:=]\s*(\d+(?:\.\d+)?)\s*(s|sec|secs|seconds?|m|min|mins|minutes?|h|hr|hrs|hours?)\b")
            .unwrap()
    })
}

fn unit_seconds(unit: &str) -> f64 {
    match unit.as_bytes().first().map(|b| b.to_ascii_lowercase()) {
        Some(b'm') => 60.0,
        Some(b'h') => 3600.0,
        _ => 1.0,
    }
}

// ---------------------------------------------------------------------------
// Validation, temperature, log-odds, softmax, ladder folding
// ---------------------------------------------------------------------------

/// Parse a finite numeric float from JSON (number or numeric string), rejecting booleans, NaN, and Inf.
pub fn parse_finite_f64(val: &Value, name: &str) -> Result<f64> {
    let x = match val {
        Value::Number(n) => n
            .as_f64()
            .ok_or_else(|| anyhow::anyhow!("{name} is not representable as f64"))?,
        Value::String(s) => s
            .trim()
            .parse::<f64>()
            .with_context(|| format!("{name} must be a finite number, got {s:?}"))?,
        other => bail!("{name} must be a finite number, got {}", json_type_name(other)),
    };
    if !x.is_finite() {
        bail!("{name} must be finite, got {val}");
    }
    Ok(x)
}

fn json_type_name(v: &Value) -> &'static str {
    match v {
        Value::Null => "null",
        Value::Bool(_) => "bool",
        Value::Number(_) => "number",
        Value::String(_) => "string",
        Value::Array(_) => "array",
        Value::Object(_) => "object",
    }
}

pub fn validate_criteria(crit: Option<&Value>) -> Result<()> {
    match crit {
        None | Some(Value::Null) | Some(Value::Array(_)) | Some(Value::Object(_)) => Ok(()),
        Some(other) => bail!("criteria must be a list, dict, or null, got {}", json_type_name(other)),
    }
}

/// Resolve caller temperature override (`question.temperature` > `request.temps[organ]`).
pub fn caller_temp(
    temps: Option<&Map<String, Value>>,
    q: &Map<String, Value>,
    organ: &str,
) -> Result<Option<f64>> {
    let q_val = q.get("temperature").filter(|v| !v.is_null());
    let val = match q_val {
        Some(v) => Some(v),
        None => temps.and_then(|m| m.get(organ)).filter(|v| !v.is_null()),
    };
    let Some(v) = val else {
        return Ok(None);
    };
    let t = parse_finite_f64(v, &format!("temperature for {organ}"))?;
    if t <= 0.0 {
        bail!("temperature for {organ} must be > 0, got {v}");
    }
    Ok(Some(t.max(1e-3)))
}

/// Round to 6 decimal places using ties-to-even (matching Python `round(x, 6)`).
#[inline]
pub fn round6(x: f64) -> f64 {
    (x * 1_000_000.0).round_ties_even() / 1_000_000.0
}

pub fn stamp_temp(rec: &mut Map<String, Value>, t: f64, by: &str) {
    rec.insert("temperature".into(), Value::from(round6(t)));
    rec.insert("temperature_by".into(), Value::String(by.to_string()));
}

/// Exact `f64` softmax over logits.
pub fn softmax_f64(logits: &[f64]) -> Vec<f64> {
    if logits.is_empty() {
        return Vec::new();
    }
    let mx = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let exps: Vec<f64> = logits.iter().map(|&v| (v - mx).exp()).collect();
    let sum: f64 = exps.iter().sum::<f64>().max(1e-30);
    exps.into_iter().map(|e| e / sum).collect()
}

/// `ln(O1 / O2)` of the two largest probability masses in `f64`.
pub fn competing_log_odds(p: &[f64]) -> f64 {
    if p.is_empty() {
        return 0.0;
    }
    let clamped: Vec<f64> = p.iter().map(|&x| x.clamp(1e-8, 1.0 - 1e-8)).collect();
    if clamped.len() == 1 {
        let p0 = clamped[0];
        return (p0 / (1.0 - p0)).ln();
    }
    let mut top1 = f64::NEG_INFINITY;
    let mut top2 = f64::NEG_INFINITY;
    for v in clamped {
        if v >= top1 {
            top2 = top1;
            top1 = v;
        } else if v > top2 {
            top2 = v;
        }
    }
    let o1 = top1 / (1.0 - top1);
    let o2 = top2 / (1.0 - top2);
    (o1 / o2).ln()
}

/// Fold a probability distribution of length `src` onto `n` ladder rungs.
pub fn fold_to_ladder(p: &[f64], n: usize) -> Vec<f64> {
    let src = p.len();
    if n == 0 || n == src {
        return p.to_vec();
    }
    let mut out = vec![0.0f64; n];
    if src == 5 && n == 4 {
        for (i, &j) in [0usize, 1, 2, 3, 3].iter().enumerate() {
            out[j] += p[i];
        }
        return out;
    }
    let denom = src.saturating_sub(1).max(1) as f64;
    for (i, &prob) in p.iter().enumerate() {
        let idx = ((i * (n - 1)) as f64 / denom).round_ties_even() as usize;
        out[idx.min(n - 1)] += prob;
    }
    out
}

// ---------------------------------------------------------------------------
// Text shape & routing helpers
// ---------------------------------------------------------------------------

fn q_mode_is_retrieval(q: Option<&Map<String, Value>>) -> bool {
    let Some(m) = q else { return false };
    m.get("mode").and_then(|v| v.as_str()) == Some("retrieval")
        || m.get("shape").and_then(|v| v.as_str()) == Some("retrieval")
}

pub fn is_retrieval_shape(state: &str, q: Option<&Map<String, Value>>) -> bool {
    if q_mode_is_retrieval(q) {
        return true;
    }
    re_generic_retrieval().is_match(state) || re_compat_retrieval().is_match(state)
}

pub fn is_one_row_retrieval(state: &str, q: Option<&Map<String, Value>>) -> bool {
    let st = state.trim();
    if re_one_row_retrieval().is_match(st) {
        return true;
    }
    if q_mode_is_retrieval(q) {
        let lines: Vec<&str> = st.lines().filter(|ln| !ln.trim().is_empty()).collect();
        return lines.len() == 2 && re_row0_start().is_match(lines[1]);
    }
    false
}

pub fn row_body_chars(state: &str) -> usize {
    let Some(m) = re_row0_search().find(state) else {
        return 0;
    };
    let tail = state[m.end()..].split('\n').next().unwrap_or("");
    let no_banner = re_banner().replace(tail, "");
    let trimmed = no_banner.trim();
    let no_heading = re_heading().replace(trimmed, "");
    no_heading
        .trim_matches(|c| c == ' ' || c == '*' || c == '…')
        .chars()
        .count()
}

pub fn well_q_sign(ask: &str) -> f64 {
    match ask.trim() {
        WELL_Q => 1.0,
        WELL_Q_NEG => -1.0,
        _ => 0.0,
    }
}

pub fn retrieval_route_sign(state: &str, ask: &str, q: Option<&Map<String, Value>>) -> f64 {
    if !is_one_row_retrieval(state, q) || row_body_chars(state) < W5L_MIN_BODY {
        return 0.0;
    }
    well_q_sign(ask)
}

/// One-line state yes/no entailment route (excludes multi-line states and retrieval/presence shapes).
pub fn ns_route(state: &str, ask: &str, q: Option<&Map<String, Value>>) -> bool {
    let st = state.trim();
    let ins = ask.trim();
    if st.is_empty() || st.contains('\n') {
        return false;
    }
    if st.starts_with("[presence:") {
        return false;
    }
    if is_retrieval_shape(st, q) {
        return false;
    }
    !ins.is_empty()
}

fn value_to_py_str(v: &Value) -> String {
    match v {
        Value::String(s) => s.clone(),
        Value::Null => String::new(),
        other => other.to_string(),
    }
}

pub fn norm_noul_criteria(c: Option<&Value>) -> Option<(String, String)> {
    let val = c?;
    let parsed: Option<Value> = match val {
        Value::String(s) => serde_json::from_str(s).ok(),
        _ => None,
    };
    let target = parsed.as_ref().unwrap_or(val);
    let obj = target.as_object()?;
    if obj.contains_key("true") || obj.contains_key("false") {
        let t = obj.get("true").map(value_to_py_str).unwrap_or_default();
        let f = obj.get("false").map(value_to_py_str).unwrap_or_default();
        return Some((t, f));
    }
    None
}

pub fn noul_text(ins: &str, criteria: Option<&Value>) -> String {
    let mut q = if ins.trim().is_empty() {
        "(empty)".to_string()
    } else {
        ins.trim().to_string()
    };
    if let Some((t, f)) = norm_noul_criteria(criteria) {
        if !t.is_empty() || !f.is_empty() {
            q.push_str(&format!("\nyes: {t}\nno: {f}"));
        }
    }
    q
}

pub fn noul_segments(state: &str, ins: &str) -> (String, String) {
    let lines: Vec<&str> = state.lines().filter(|ln| !ln.trim().is_empty()).collect();
    if lines.is_empty() {
        return ("(empty)".into(), "(none)".into());
    }
    if lines.len() > 1 {
        if let Some(cap) = re_row_i().captures(ins) {
            let prefix = format!("Row {}", &cap[1]);
            for &ln in &lines[1..] {
                if ln.trim_start().starts_with(&prefix) {
                    return (lines[0].to_string(), ln.to_string());
                }
            }
        }
        return (lines[0].to_string(), lines[1..].join("\n"));
    }
    let one = lines[0];
    if let Some(m) = re_sentence_split().find(one) {
        if m.end() < one.len() {
            return (one[..m.end()].trim().to_string(), one[m.end()..].trim().to_string());
        }
    }
    (one.to_string(), "(none)".into())
}

pub fn split_score_state(state: &str, ask: &str) -> (String, String) {
    let lines: Vec<&str> = state.lines().filter(|ln| !ln.trim().is_empty()).collect();
    if lines.is_empty() {
        return ("(empty)".into(), "(none)".into());
    }
    if let Some(cap) = re_ask_row().captures(ask) {
        let want = &cap[1];
        let mut named = Vec::new();
        let mut rest = Vec::new();
        for &ln in &lines {
            if let Some(rc) = re_row_line().captures(ln) {
                if &rc[1] == want {
                    named.push(ln);
                    continue;
                }
            }
            rest.push(ln);
        }
        if !named.is_empty() {
            let tail = if rest.is_empty() { "(none)".to_string() } else { rest.join("\n") };
            return (named.join("\n"), tail);
        }
    }
    let tail = if lines.len() > 1 {
        lines[1..].join("\n")
    } else {
        "(none)".to_string()
    };
    (lines[0].to_string(), tail)
}

pub fn ladder_of(q: &Map<String, Value>) -> Result<Vec<String>> {
    let crit = q.get("criteria");
    validate_criteria(crit)?;
    let rungs: Vec<String> = match crit {
        Some(Value::Array(arr)) => arr.iter().map(value_to_py_str).collect(),
        Some(Value::Object(obj)) => obj.values().map(value_to_py_str).collect(),
        _ => Vec::new(),
    };
    if rungs.is_empty() {
        Ok(URGENCY_DEFAULT.iter().map(|s| (*s).to_string()).collect())
    } else {
        Ok(rungs)
    }
}

/// If `ask` and `rungs` match the 4-rung `score_trim` contract, returns the index permutation
/// mapping canonical `TRIM_RUNGS` order to indices inside `rungs`.
pub fn trim_order(ask: &str, rungs: &[String]) -> Option<[usize; 4]> {
    if !re_trim_q().is_match(ask) || rungs.len() != 4 {
        return None;
    }
    let norm: Vec<String> = rungs.iter().map(|g| g.trim().to_ascii_lowercase()).collect();
    let mut sorted_norm = norm.clone();
    sorted_norm.sort();
    let mut sorted_want: Vec<String> = TRIM_RUNGS.iter().map(|s| (*s).to_string()).collect();
    sorted_want.sort();
    if sorted_norm != sorted_want {
        return None;
    }
    let mut order = [0usize; 4];
    for (j, want) in TRIM_RUNGS.iter().enumerate() {
        order[j] = norm.iter().position(|g| g == want)?;
    }
    Some(order)
}

pub fn parse_task_kind(state: &str) -> Option<String> {
    re_task_kind()
        .captures(state)
        .map(|c| c[1].to_ascii_lowercase())
}

pub fn is_tool_picker(keys: &[String]) -> bool {
    let names: BTreeSet<&str> = keys.iter().map(|s| s.as_str()).collect();
    let action_set: BTreeSet<&str> = ["act", "stop", "wait"].into_iter().collect();
    if !names.is_disjoint(&action_set) && names.is_subset(&action_set) {
        return false;
    }
    let lm_set: BTreeSet<&str> = ["look", "make", "none"].into_iter().collect();
    if names.contains("look") && names.contains("make") && names.is_subset(&lm_set) {
        return true;
    }
    let yn_set: BTreeSet<&str> = ["yes", "no"].into_iter().collect();
    if !names.is_empty() && names.is_subset(&yn_set) {
        return true;
    }
    let families: BTreeSet<&str> = ["look", "make", "none", "yes", "no"].into_iter().collect();
    names.len() >= 2
        && names.is_disjoint(&action_set)
        && names.iter().all(|n| n.contains('_') || families.contains(n))
}

// ---------------------------------------------------------------------------
// Urgency triggers (`triggers.json`) & structured facts
// ---------------------------------------------------------------------------

/// Compile a list of literal phrases into a case-insensitive regex with smart ASCII word
/// boundaries (only adding `\b` on sides that begin/end with an ASCII alphanumeric so phrases
/// starting with `.` or ending with `_` / `-` / `)` / `:` match prefixes and punctuation cleanly).
fn compile_phrase_set(phrases: &[String], label: &str) -> Result<Option<Regex>> {
    let mut parts = Vec::with_capacity(phrases.len());
    for raw in phrases {
        let p = raw.trim();
        if p.is_empty() {
            continue;
        }
        let esc = regex::escape(p);
        let pre = if p.chars().next().is_some_and(|c| c.is_ascii_alphanumeric()) {
            r"\b"
        } else {
            ""
        };
        let post = if p.chars().last().is_some_and(|c| c.is_ascii_alphanumeric()) {
            r"\b"
        } else {
            ""
        };
        parts.push(format!("{pre}{esc}{post}"));
    }
    if parts.is_empty() {
        return Ok(None);
    }
    let pat = format!(r"(?i)(?:{})", parts.join("|"));
    Ok(Some(Regex::new(&pat).with_context(|| format!("compile {label} regex"))?))
}

fn parse_str_array_field(obj: &Map<String, Value>, ctx: &str, field: &str) -> Result<Vec<String>> {
    match obj.get(field) {
        None | Some(Value::Null) => Ok(Vec::new()),
        Some(Value::Array(arr)) => {
            let mut items = Vec::with_capacity(arr.len());
            for (idx, item) in arr.iter().enumerate() {
                let s = item.as_str().ok_or_else(|| {
                    anyhow::anyhow!(
                        "{ctx} {field}[{idx}] must be a string, got {}",
                        json_type_name(item)
                    )
                })?;
                let tr = s.trim();
                if !tr.is_empty() {
                    items.push(tr.to_string());
                }
            }
            Ok(items)
        }
        Some(other) => bail!(
            "{ctx} {field} must be an array of strings or null, got {}",
            json_type_name(other)
        ),
    }
}

fn parse_optional_str_array_field(
    obj: &Map<String, Value>,
    ctx: &str,
    field: &str,
) -> Result<Option<Vec<String>>> {
    match obj.get(field) {
        None | Some(Value::Null) => Ok(None),
        Some(_) => Ok(Some(parse_str_array_field(obj, ctx, field)?)),
    }
}

// ---------------------------------------------------------------------------
// Deterministic journal lifecycle substrate (`triggers.json -> journal_rules`)
// ---------------------------------------------------------------------------

/// High-level net lifecycle state derived deterministically from systemd/kernel journal lines.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum JournalState {
    #[default]
    None,
    Recovered,
    Warn,
    Down,
}

/// Compact structured summary of explicit systemd/kernel/service lifecycle signals in input text.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct JournalFacts {
    pub journal_state: JournalState,
    pub service_exited_fail: bool,
    pub service_recovered: bool,
    pub gpu_fatal: bool,
    pub oom_service: bool,
    pub oom_worker: bool,
    pub watchdog_kill: bool,
    pub hung_task_warn: bool,
    pub worker_crash: bool,
    pub fail_count: usize,
    pub recovery_count: usize,
    pub warn_count: usize,
}

impl JournalFacts {
    /// True when any explicit journal failure, warning, or post-fault recovery signal was detected.
    pub fn has_signals(&self) -> bool {
        self.journal_state != JournalState::None
    }

    /// Deterministic 8-element feature slice for downstream urgency heads:
    /// - `[0]` `service_exited_fail` (1.0 if a service exit/failure occurred)
    /// - `[1]` `service_recovered`   (1.0 if a fault was followed by confirmed recovery)
    /// - `[2]` `gpu_fatal`           (1.0 if an unrecovered GPU fatal fault is active)
    /// - `[3]` `oom_service`         (1.0 if a service-level OOM kill occurred)
    /// - `[4]` `oom_worker`          (1.0 if a transient worker/test OOM kill occurred)
    /// - `[5]` `watchdog_kill`       (1.0 if a watchdog timeout/kill occurred)
    /// - `[6]` `hung_task_warn`      (1.0 if a non-fatal hung-task / soft-lockup warning occurred)
    /// - `[7]` `net_severity`        (1.0 = down, 0.5 = warn, 0.25 = recovered, 0.0 = none)
    pub fn fact_vec(&self) -> [f32; 8] {
        let severity = match self.journal_state {
            JournalState::Down => 1.0,
            JournalState::Warn => 0.5,
            JournalState::Recovered => 0.25,
            JournalState::None => 0.0,
        };
        [
            if self.service_exited_fail { 1.0 } else { 0.0 },
            if self.service_recovered { 1.0 } else { 0.0 },
            if self.gpu_fatal { 1.0 } else { 0.0 },
            if self.oom_service { 1.0 } else { 0.0 },
            if self.oom_worker { 1.0 } else { 0.0 },
            if self.watchdog_kill { 1.0 } else { 0.0 },
            if self.hung_task_warn { 1.0 } else { 0.0 },
            severity,
        ]
    }
}

/// Inspectable, operator-editable rule lists for `JournalExtractor` (`triggers.json -> journal_rules`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct JournalRules {
    pub enabled: bool,
    pub service_unit_fail: Vec<String>,
    pub crash_signals: Vec<String>,
    pub service_recovered: Vec<String>,
    pub gpu_fatal: Vec<String>,
    pub gpu_recovered: Vec<String>,
    pub oom_kill: Vec<String>,
    pub worker_context: Vec<String>,
    pub watchdog_kill: Vec<String>,
    pub hung_task_warn: Vec<String>,
}

fn svec(items: &[&str]) -> Vec<String> {
    items.iter().map(|s| (*s).to_string()).collect()
}

impl Default for JournalRules {
    fn default() -> Self {
        Self {
            enabled: true,
            service_unit_fail: svec(&[
                "Main process exited, code=exited",
                "Main process exited, code=killed",
                "Main process exited, code=dumped",
                "Main process exited",
                "Failed with result",
                "entered failed state",
                "Active: failed",
                "Active: inactive (dead)",
            ]),
            crash_signals: svec(&[
                "SIGSEGV",
                "SIGABRT",
                "SIGKILL",
                "SIGBUS",
                "status=11/SEGV",
                "status=6/ABRT",
                "status=9/KILL",
                "segfault at",
                "segmentation fault",
                "dumped core",
                "core dumped",
                "terminated by signal",
            ]),
            service_recovered: svec(&[
                "Active: active (running)",
                "service recovered",
                "unit recovered",
                "process recovered",
                "restarted successfully",
                "healthy start",
                "service restored",
                "restarted and active",
            ]),
            gpu_fatal: svec(&[
                "GPU reset failed",
                "ErrorDeviceLost",
                "VK_ERROR_DEVICE_LOST",
                "ring gfx timeout",
                "ring sdma timeout",
                "ring comp timeout",
                "amdgpu: GPU fault",
                "GPU fault detected",
                "unrecoverable gpu",
                "fatal gpu",
                "Xid (",
                "DRM_ERROR",
                "GPU hang",
                "device lost",
            ]),
            gpu_recovered: svec(&[
                "GPU reset succeeded",
                "gpu recovered",
                "device recovered",
                "gpu reset complete",
            ]),
            oom_kill: svec(&[
                "Out of memory: Killed process",
                "Memory cgroup out of memory: Killed process",
                "oom-kill",
                "oom-killed",
                "oom_reaper: reaped process",
                "killed by the OOM killer",
                "invoked oom-killer",
                "Failed with result 'oom-kill'",
            ]),
            worker_context: svec(&[
                "pytest",
                "cargo test",
                "cargo-test",
                "unittest",
                "vitest",
                "jest",
                "test_runner",
                "test-worker",
                "test binary",
                "unit test",
                "integration test",
                "test coredump",
                "worker-",
                "worker_",
                "child process",
                "transient worker",
                "ephemeral worker",
                "ephemeral job",
                "batch worker",
                "job-worker",
                "ci-worker",
                "build-worker",
                "subproc",
                "rustc",
                "cc1plus",
                "clang",
                "ld.lld",
                "oneshot",
                "one-shot",
                "benchmark",
                "fuzz",
            ]),
            watchdog_kill: svec(&[
                "Watchdog timeout",
                "watchdog killed",
                "Failed with result 'watchdog'",
                "watchdog expired",
                "hard LOCKUP",
                "killed by watchdog",
            ]),
            hung_task_warn: svec(&[
                "blocked for more than",
                "hung_task_timeout_secs",
                "soft lockup",
                "task_hung",
                "blocked in uninterruptible sleep",
            ]),
        }
    }
}

fn re_systemd_started() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(
            r"(?:systemd\[\d+\]:\s+Started\s+([A-Za-z0-9_.-]+)|(?:^|;\s+)Started\s+([A-Za-z0-9_.-]+\.(?:service|socket|target))\b)",
        )
        .unwrap()
    })
}

fn re_clean_zero_exit() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"(?i)(?:\bstatus=0/success\b|\bcode=exited,\s*status=0(?:/success)?\b)").unwrap()
    })
}

fn re_explicit_unit_failure() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"(?i)(?:\bFailed with result\b|\bentered failed state\b|\bActive:\s*failed\b|\bActive:\s*inactive\s*\(dead\))")
            .unwrap()
    })
}

const KNOWN_JOURNAL_RULE_KEYS: [&str; 11] = [
    "enabled",
    "service_exited_fail",
    "service_unit_fail",
    "crash_signals",
    "service_recovered",
    "gpu_fatal",
    "gpu_recovered",
    "oom_kill",
    "worker_context",
    "watchdog_kill",
    "hung_task_warn",
];

fn re_gpu_reset_numbered_ok() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"(?i)\bgpu\s+reset\(\d+\)\s+succeeded\b").unwrap())
}

fn is_non_recovery_start_word(word: &str) -> bool {
    matches!(
        word.to_ascii_lowercase().as_str(),
        "failing"
            | "failed"
            | "crashing"
            | "crashed"
            | "dying"
            | "hanging"
            | "throwing"
            | "returning"
            | "dropping"
            | "timing"
            | "looping"
            | "spiking"
            | "to"
    )
}

/// Compiled deterministic systemd/kernel journal lifecycle extractor.
#[derive(Clone, Debug)]
pub struct JournalExtractor {
    pub rules: JournalRules,
    service_unit_fail_re: Option<Regex>,
    crash_signals_re: Option<Regex>,
    service_recovered_re: Option<Regex>,
    gpu_fatal_re: Option<Regex>,
    gpu_recovered_re: Option<Regex>,
    oom_kill_re: Option<Regex>,
    worker_context_re: Option<Regex>,
    watchdog_kill_re: Option<Regex>,
    hung_task_warn_re: Option<Regex>,
    use_default_systemd_start: bool,
    use_default_gpu_numbered_reset: bool,
}

impl Default for JournalExtractor {
    fn default() -> Self {
        Self::compile(JournalRules::default(), true, true)
            .expect("built-in JournalRules must compile cleanly")
    }
}

impl JournalExtractor {
    fn compile(
        rules: JournalRules,
        use_default_systemd_start: bool,
        use_default_gpu_numbered_reset: bool,
    ) -> Result<Self> {
        Ok(Self {
            service_unit_fail_re: compile_phrase_set(&rules.service_unit_fail, "journal_rules.service_unit_fail")?,
            crash_signals_re: compile_phrase_set(&rules.crash_signals, "journal_rules.crash_signals")?,
            service_recovered_re: compile_phrase_set(&rules.service_recovered, "journal_rules.service_recovered")?,
            gpu_fatal_re: compile_phrase_set(&rules.gpu_fatal, "journal_rules.gpu_fatal")?,
            gpu_recovered_re: compile_phrase_set(&rules.gpu_recovered, "journal_rules.gpu_recovered")?,
            oom_kill_re: compile_phrase_set(&rules.oom_kill, "journal_rules.oom_kill")?,
            worker_context_re: compile_phrase_set(&rules.worker_context, "journal_rules.worker_context")?,
            watchdog_kill_re: compile_phrase_set(&rules.watchdog_kill, "journal_rules.watchdog_kill")?,
            hung_task_warn_re: compile_phrase_set(&rules.hung_task_warn, "journal_rules.hung_task_warn")?,
            rules,
            use_default_systemd_start,
            use_default_gpu_numbered_reset,
        })
    }

    /// Parse optional `triggers.json -> journal_rules`. Omitted or `null` yields built-in defaults.
    pub fn from_json(val: Option<&Value>) -> Result<Self> {
        let Some(v) = val else {
            return Ok(Self::default());
        };
        if v.is_null() {
            return Ok(Self::default());
        }
        let obj = v.as_object().ok_or_else(|| {
            anyhow::anyhow!(
                "triggers.json journal_rules must be a JSON object or null, got {}",
                json_type_name(v)
            )
        })?;
        for k in obj.keys() {
            if !KNOWN_JOURNAL_RULE_KEYS.contains(&k.as_str()) {
                bail!("triggers.json journal_rules contains unknown key {k:?}");
            }
        }
        let has_alias = obj.get("service_exited_fail").is_some_and(|v| !v.is_null());
        let has_canon = obj.get("service_unit_fail").is_some_and(|v| !v.is_null());
        if has_alias && has_canon {
            bail!(
                "triggers.json journal_rules cannot set both 'service_exited_fail' and 'service_unit_fail'"
            );
        }
        let mut rules = JournalRules::default();
        if let Some(en) = obj.get("enabled") {
            match en {
                Value::Bool(b) => rules.enabled = *b,
                Value::Null => {}
                other => bail!(
                    "triggers.json journal_rules.enabled must be a bool or null, got {}",
                    json_type_name(other)
                ),
            }
        }
        let ctx = "triggers.json journal_rules";
        // Support alias "service_exited_fail" -> service_unit_fail for ergonomic operator overrides.
        if let Some(xs) = parse_optional_str_array_field(obj, ctx, "service_exited_fail")? {
            rules.service_unit_fail = xs;
        }
        if let Some(xs) = parse_optional_str_array_field(obj, ctx, "service_unit_fail")? {
            rules.service_unit_fail = xs;
        }
        if let Some(xs) = parse_optional_str_array_field(obj, ctx, "crash_signals")? {
            rules.crash_signals = xs;
        }
        let mut use_default_systemd_start = true;
        if let Some(xs) = parse_optional_str_array_field(obj, ctx, "service_recovered")? {
            use_default_systemd_start = false;
            rules.service_recovered = xs;
        }
        if let Some(xs) = parse_optional_str_array_field(obj, ctx, "gpu_fatal")? {
            rules.gpu_fatal = xs;
        }
        let mut use_default_gpu_numbered_reset = true;
        if let Some(xs) = parse_optional_str_array_field(obj, ctx, "gpu_recovered")? {
            use_default_gpu_numbered_reset = false;
            rules.gpu_recovered = xs;
        }
        if let Some(xs) = parse_optional_str_array_field(obj, ctx, "oom_kill")? {
            rules.oom_kill = xs;
        }
        if let Some(xs) = parse_optional_str_array_field(obj, ctx, "worker_context")? {
            rules.worker_context = xs;
        }
        if let Some(xs) = parse_optional_str_array_field(obj, ctx, "watchdog_kill")? {
            rules.watchdog_kill = xs;
        }
        if let Some(xs) = parse_optional_str_array_field(obj, ctx, "hung_task_warn")? {
            rules.hung_task_warn = xs;
        }
        Self::compile(rules, use_default_systemd_start, use_default_gpu_numbered_reset)
    }

    fn last_match_pos(re: &Option<Regex>, line: &str, base: usize) -> Option<usize> {
        re.as_ref()
            .and_then(|r| r.find_iter(line).last())
            .map(|m| base + m.start())
    }

    fn last_service_recovery_pos(&self, line: &str, base: usize) -> Option<usize> {
        let mut best = Self::last_match_pos(&self.service_recovered_re, line, base);
        if self.use_default_systemd_start {
            for cap in re_systemd_started().captures_iter(line) {
                let word = cap
                    .get(1)
                    .or_else(|| cap.get(2))
                    .map(|m| m.as_str())
                    .unwrap_or("");
                if !is_non_recovery_start_word(word) {
                    let pos = base + cap.get(0).map(|m| m.start()).unwrap_or(0);
                    best = Some(best.map_or(pos, |b| b.max(pos)));
                }
            }
        }
        best
    }

    fn last_gpu_recovery_pos(&self, line: &str, base: usize) -> Option<usize> {
        let mut best = Self::last_match_pos(&self.gpu_recovered_re, line, base);
        if self.use_default_gpu_numbered_reset {
            if let Some(m) = re_gpu_reset_numbered_ok().find_iter(line).last() {
                let pos = base + m.start();
                best = Some(best.map_or(pos, |b| b.max(pos)));
            }
        }
        best
    }

    /// Deterministically extract structured journal lifecycle facts from `text`.
    pub fn extract(&self, text: &str) -> JournalFacts {
        if !self.rules.enabled || text.trim().is_empty() {
            return JournalFacts::default();
        }
        let mut out = JournalFacts::default();

        let mut last_svc_fail: Option<usize> = None;
        let mut last_svc_rec: Option<usize> = None;
        let mut last_gpu_fail: Option<usize> = None;
        let mut last_gpu_rec: Option<usize> = None;
        let mut last_oom_svc: Option<usize> = None;
        let mut last_wd_kill: Option<usize> = None;

        let mut offset = 0usize;
        for line in text.split('\n') {
            let trimmed = line.trim();
            if !trimmed.is_empty() {
                let is_worker_ctx = self
                    .worker_context_re
                    .as_ref()
                    .is_some_and(|r| r.is_match(line));
                let wd_pos = Self::last_match_pos(&self.watchdog_kill_re, line, offset);
                let oom_pos = Self::last_match_pos(&self.oom_kill_re, line, offset);
                let crash_pos = Self::last_match_pos(&self.crash_signals_re, line, offset);
                let raw_unit_fail_pos = Self::last_match_pos(&self.service_unit_fail_re, line, offset);
                // Clean zero exits (`status=0/SUCCESS` / `code=exited, status=0`) are healthy
                // completions unless the line also carries an explicit unit failure or crash signal.
                let unit_fail_pos = if raw_unit_fail_pos.is_some()
                    && re_clean_zero_exit().is_match(line)
                    && !re_explicit_unit_failure().is_match(line)
                    && crash_pos.is_none()
                {
                    None
                } else {
                    raw_unit_fail_pos
                };
                let gpu_fail_pos = Self::last_match_pos(&self.gpu_fatal_re, line, offset);
                let gpu_rec_pos = self.last_gpu_recovery_pos(line, offset);
                let svc_rec_pos = self.last_service_recovery_pos(line, offset);
                let hung_hit = self
                    .hung_task_warn_re
                    .as_ref()
                    .is_some_and(|r| r.is_match(line));

                let mut line_had_fail = false;

                if let Some(p) = wd_pos {
                    out.watchdog_kill = true;
                    last_wd_kill = Some(last_wd_kill.map_or(p, |cur| cur.max(p)));
                    line_had_fail = true;
                }

                if let Some(p) = oom_pos {
                    // Explicit unit failure (`Failed with result 'oom-kill'` / `Main process exited`)
                    // is always a service OOM; generic kernel OOM lines with worker/test context
                    // classify as transient `oom_worker`.
                    let explicit_unit_oom = unit_fail_pos.is_some()
                        || line.to_ascii_lowercase().contains("this unit has been killed");
                    if is_worker_ctx && !explicit_unit_oom {
                        out.oom_worker = true;
                        out.warn_count += 1;
                    } else {
                        out.oom_service = true;
                        last_oom_svc = Some(last_oom_svc.map_or(p, |cur| cur.max(p)));
                        line_had_fail = true;
                    }
                }

                if let Some(p) = gpu_fail_pos {
                    last_gpu_fail = Some(last_gpu_fail.map_or(p, |cur| cur.max(p)));
                    line_had_fail = true;
                }

                // Service unit exit/fail or crash signal (avoiding double-counting lines whose
                // sole systemd result is watchdog or oom-kill).
                if let Some(p) = unit_fail_pos {
                    if wd_pos.is_none() && oom_pos.is_none() {
                        out.service_exited_fail = true;
                        last_svc_fail = Some(last_svc_fail.map_or(p, |cur| cur.max(p)));
                        line_had_fail = true;
                    }
                } else if let Some(p) = crash_pos {
                    if wd_pos.is_none() && oom_pos.is_none() {
                        if is_worker_ctx {
                            out.worker_crash = true;
                            out.warn_count += 1;
                        } else {
                            out.service_exited_fail = true;
                            last_svc_fail = Some(last_svc_fail.map_or(p, |cur| cur.max(p)));
                            line_had_fail = true;
                        }
                    }
                }

                if line_had_fail {
                    out.fail_count += 1;
                }

                if hung_hit && wd_pos.is_none() {
                    out.hung_task_warn = true;
                    out.warn_count += 1;
                }

                if let Some(p) = gpu_rec_pos {
                    let gpu_was_down =
                        last_gpu_fail.is_some_and(|f| p >= f && last_gpu_rec.is_none_or(|r| r < f));
                    if gpu_was_down {
                        out.recovery_count += 1;
                    }
                    last_gpu_rec = Some(last_gpu_rec.map_or(p, |cur| cur.max(p)));
                }

                if let Some(p) = svc_rec_pos {
                    let svc_was_down = last_svc_fail
                        .is_some_and(|f| p >= f && last_svc_rec.is_none_or(|r| r < f))
                        || last_oom_svc
                            .is_some_and(|f| p >= f && last_svc_rec.is_none_or(|r| r < f))
                        || last_wd_kill
                            .is_some_and(|f| p >= f && last_svc_rec.is_none_or(|r| r < f));
                    if svc_was_down {
                        out.recovery_count += 1;
                    }
                    last_svc_rec = Some(last_svc_rec.map_or(p, |cur| cur.max(p)));
                }
            }
            offset += line.len() + 1;
        }

        let svc_still_down = last_svc_fail.is_some_and(|f| last_svc_rec.is_none_or(|r| r < f));
        let oom_still_down = last_oom_svc.is_some_and(|f| last_svc_rec.is_none_or(|r| r < f));
        let wd_still_down = last_wd_kill.is_some_and(|f| last_svc_rec.is_none_or(|r| r < f));
        let gpu_still_down = last_gpu_fail.is_some_and(|f| last_gpu_rec.is_none_or(|r| r < f));

        let any_still_down = svc_still_down || oom_still_down || wd_still_down || gpu_still_down;
        let any_track_recovered = (last_svc_fail.is_some() && !svc_still_down)
            || (last_oom_svc.is_some() && !oom_still_down)
            || (last_wd_kill.is_some() && !wd_still_down)
            || (last_gpu_fail.is_some() && !gpu_still_down);

        out.gpu_fatal = gpu_still_down;
        out.service_recovered = !any_still_down && any_track_recovered;
        let any_warn = out.oom_worker || out.hung_task_warn || out.worker_crash;

        out.journal_state = if any_still_down {
            JournalState::Down
        } else if any_warn {
            JournalState::Warn
        } else if out.service_recovered {
            JournalState::Recovered
        } else {
            JournalState::None
        };

        out
    }
}

fn default_journal_extractor() -> &'static JournalExtractor {
    static EXT: OnceLock<JournalExtractor> = OnceLock::new();
    EXT.get_or_init(JournalExtractor::default)
}

/// Extract deterministic journal lifecycle facts using the built-in default `JournalRules`.
pub fn extract_journal_facts(state: &str) -> JournalFacts {
    default_journal_extractor().extract(state)
}

/// Fixed 8-element deterministic journal feature vector using the built-in default `JournalRules`.
pub fn journal_fact_vec(state: &str) -> [f32; 8] {
    extract_journal_facts(state).fact_vec()
}

/// Compiled outage trigger matcher loaded from `triggers.json`.
#[derive(Clone, Debug, Default)]
pub struct TriggerMatcher {
    outage_re: Option<Regex>,
    /// Reserved for future calm-override rules; parsed and preserved from `triggers.json`.
    pub calm: Vec<String>,
    /// Deterministic systemd/kernel journal lifecycle extractor (`triggers.json -> journal_rules`).
    pub journal: JournalExtractor,
}

impl TriggerMatcher {
    pub fn from_json(triggers_obj: Option<&Value>) -> Result<Self> {
        let Some(val) = triggers_obj else {
            return Ok(Self::default());
        };
        if val.is_null() {
            return Ok(Self::default());
        }
        let obj = val
            .as_object()
            .ok_or_else(|| anyhow::anyhow!("triggers.json must be a JSON object"))?;
        let outage_phrases = parse_str_array_field(obj, "triggers.json", "outage")?;
        let calm = parse_str_array_field(obj, "triggers.json", "calm")?;
        let outage_re = compile_phrase_set(&outage_phrases, "triggers.json outage")?;
        let journal = JournalExtractor::from_json(obj.get("journal_rules"))?;
        Ok(Self {
            outage_re,
            calm,
            journal,
        })
    }

    pub fn matches_outage(&self, text: &str) -> bool {
        self.outage_re.as_ref().is_some_and(|re| re.is_match(text))
    }

    pub fn extract_journal_facts(&self, text: &str) -> JournalFacts {
        self.journal.extract(text)
    }
}

fn is_known_urgency_ladder(rungs: &[String]) -> bool {
    let norm: Vec<String> = rungs.iter().map(|r| r.trim().to_ascii_lowercase()).collect();
    let ladders: [&[&str]; 4] = [
        &LEVELS_5,
        &URGENCY_DEFAULT,
        &URGENCY_DEFAULT[..4],
        &CONTRACT_5,
    ];
    ladders.iter().any(|lad| {
        lad.len() == norm.len()
            && lad
                .iter()
                .zip(norm.iter())
                .all(|(a, b)| a.to_ascii_lowercase() == *b)
    })
}

/// True when the question structurally asks for urgency (independent of `triggers.matches_outage`).
pub fn is_urgency_question(ins: &str, q: &Map<String, Value>) -> Result<bool> {
    if q.get("path").and_then(|v| v.as_str()) == Some("wordless")
        || q.get("facet").and_then(|v| v.as_str()) == Some("wordless")
    {
        return Ok(true);
    }
    if !ins.trim().is_empty() && !re_urgency_ask().is_match(ins) {
        return Ok(false);
    }
    let crit = q.get("criteria");
    validate_criteria(crit)?;
    let rungs: Vec<String> = match crit {
        None | Some(Value::Null) => return Ok(true),
        Some(Value::Array(arr)) if arr.is_empty() => return Ok(true),
        Some(Value::Object(obj)) if obj.is_empty() => return Ok(true),
        Some(Value::Array(arr)) => arr.iter().map(value_to_py_str).collect(),
        Some(Value::Object(obj)) => obj.values().map(value_to_py_str).collect(),
        _ => unreachable!(),
    };
    Ok(is_known_urgency_ladder(&rungs))
}

pub fn routes_to_urgency(
    state: &str,
    ins: &str,
    q: &Map<String, Value>,
    triggers: &TriggerMatcher,
) -> Result<bool> {
    let joined = format!("{state} {ins}");
    if triggers.matches_outage(&joined) {
        return Ok(false);
    }
    is_urgency_question(ins, q)
}

/// Deterministic urgency logit adjustments over the 5 `URGENCY_DEFAULT` rungs
/// (`[Whenever, This week, Today, Within the hour, Drop everything]`) driven by
/// `triggers.json` outage phrases, `journal_rules` lifecycle state, and structured `facts`.
/// Calm text with no triggers, journal signals, or facts produces `[0.0; 5]` (pure model logits).
pub fn urgency_substrate_logit_bias(
    premise: &str,
    ins: &str,
    triggers: &TriggerMatcher,
) -> [f64; 5] {
    let mut bias = [0.0f64; 5];
    let joined = format!("{premise} {ins}");
    let outage_hit = triggers.matches_outage(&joined);
    let jf = triggers.extract_journal_facts(premise);
    let pf = parse_facts(premise);

    let add = |dst: &mut [f64; 5], delta: [f64; 5]| {
        for i in 0..5 {
            dst[i] += delta[i];
        }
    };

    match jf.journal_state {
        JournalState::Down => {
            add(&mut bias, [-1.5, -1.0, -0.3, 1.2, 2.5]);
            if outage_hit {
                add(&mut bias, [-0.2, -0.2, -0.1, 0.2, 0.5]);
            }
        }
        JournalState::Warn => {
            add(&mut bias, [-0.5, -0.2, 0.5, 0.6, -0.2]);
            if outage_hit {
                add(&mut bias, [-1.0, -0.8, -0.3, 0.9, 2.0]);
            }
        }
        JournalState::Recovered => {
            // Confirmed recovery calms urgency away from "Drop everything" even if historical fault lines remain.
            add(&mut bias, [0.3, 0.6, 0.4, -0.5, -1.5]);
        }
        JournalState::None => {
            if outage_hit {
                add(&mut bias, [-1.5, -1.0, -0.3, 1.2, 2.5]);
            }
        }
    }

    if let Some(dl) = pf.deadline_s {
        if dl.is_finite() && dl >= 0.0 {
            if dl <= 3600.0 {
                add(&mut bias, [-0.8, -0.6, -0.2, 0.9, 1.2]);
            } else if dl <= 86400.0 {
                add(&mut bias, [-0.3, -0.1, 0.5, 0.2, 0.0]);
            }
        }
    }
    if let Some(held) = pf.held_s {
        if held.is_finite() && held >= 300.0 && pf.announced != Some(true) {
            add(&mut bias, [-0.6, -0.4, 0.0, 0.7, 1.0]);
        }
    }
    if pf.announced == Some(true) && jf.journal_state != JournalState::Down && !outage_hit {
        add(&mut bias, [0.4, 0.4, 0.2, -0.4, -0.8]);
    }
    if pf.waiting_on.is_some() {
        add(&mut bias, [-0.3, -0.2, 0.3, 0.4, 0.0]);
    }
    bias
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct ParsedFacts {
    pub held_s: Option<f64>,
    pub announced: Option<bool>,
    pub waiting_on: Option<String>,
    pub window_s: Option<f64>,
    pub deadline_s: Option<f64>,
}

pub fn parse_facts(state: &str) -> ParsedFacts {
    let mut out = ParsedFacts::default();
    if let Some(c) = re_held().captures(state) {
        if let Ok(v) = c[1].parse::<f64>() {
            out.held_s = Some(v * unit_seconds(&c[2]));
        }
    }
    if let Some(c) = re_ann().captures(state) {
        let lw = c[1].to_ascii_lowercase();
        out.announced = Some(lw == "yes" || lw == "true");
    }
    if let Some(c) = re_wait().captures(state) {
        let tr = c[1].trim();
        if !tr.is_empty() {
            out.waiting_on = Some(tr.to_string());
        }
    }
    if let Some(c) = re_window().captures(state) {
        if let Ok(v) = c[1].parse::<f64>() {
            out.window_s = Some(v * unit_seconds(&c[2]));
        }
    }
    if let Some(c) = re_deadline().captures(state) {
        if let Ok(v) = c[1].parse::<f64>() {
            out.deadline_s = Some(v * unit_seconds(&c[2]));
        }
    }
    out
}

fn json_truthy(v: &Value) -> bool {
    match v {
        Value::Null => false,
        Value::Bool(b) => *b,
        Value::Number(n) => n.as_f64().is_some_and(|x| x != 0.0),
        Value::String(s) => !s.is_empty(),
        Value::Array(a) => !a.is_empty(),
        Value::Object(o) => !o.is_empty(),
    }
}

pub fn render_facts(facts: Option<&Map<String, Value>>) -> Result<String> {
    let Some(f) = facts else {
        return Ok(String::new());
    };
    let mut parts = Vec::new();
    let mut held: Option<f64> = None;
    for (k, mult) in [("held_s", 1.0), ("elapsed_s", 1.0), ("held_min", 60.0)] {
        if let Some(v) = f.get(k).filter(|v| !v.is_null()) {
            let scaled = parse_finite_f64(v, &format!("facts.{k}"))? * mult;
            if !scaled.is_finite() {
                bail!("facts.{k} overflowed finite f64 after unit scaling");
            }
            held = Some(scaled);
            break;
        }
    }
    if let Some(h) = held {
        parts.push(format!("Held {} s.", h.round_ties_even() as i64));
    }
    if let Some(v) = f.get("announced").filter(|v| !v.is_null()) {
        parts.push(format!("Announced: {}.", if json_truthy(v) { "yes" } else { "no" }));
    }
    if let Some(v) = f.get("waiting_on").filter(|v| json_truthy(v)) {
        let s = value_to_py_str(v);
        let tr = s.trim().trim_end_matches('.');
        parts.push(format!("Waiting on: {tr}."));
    }
    let mut win: Option<f64> = None;
    for k in ["window_s", "drain_s"] {
        if let Some(v) = f.get(k).filter(|v| !v.is_null()) {
            win = Some(parse_finite_f64(v, &format!("facts.{k}"))?);
            break;
        }
    }
    if let Some(w) = win {
        parts.push(format!("Window: {} s.", w.round_ties_even() as i64));
    }
    if let Some(v) = f.get("deadline_s").filter(|v| !v.is_null()) {
        let dl = parse_finite_f64(v, "facts.deadline_s")?;
        parts.push(format!("Deadline: {} s.", dl.round_ties_even() as i64));
    }
    Ok(parts.join(" "))
}

pub fn with_facts(state: &str, facts: Option<&Value>) -> Result<String> {
    let f_map = match facts {
        None | Some(Value::Null) => None,
        Some(Value::Object(m)) => Some(m),
        Some(other) => bail!("facts must be a dict or null, got {}", json_type_name(other)),
    };
    let s = state.trim_end();
    let have = parse_facts(s);
    let mut extra = Map::new();
    if let Some(m) = f_map {
        for (k, v) in m {
            if v.is_null() {
                continue;
            }
            let canon = match k.as_str() {
                "elapsed_s" | "held_min" => "held_s",
                "drain_s" => "window_s",
                other => other,
            };
            let already = match canon {
                "held_s" => have.held_s.is_some(),
                "announced" => have.announced.is_some(),
                "waiting_on" => have.waiting_on.is_some(),
                "window_s" => have.window_s.is_some(),
                "deadline_s" => have.deadline_s.is_some(),
                _ => false,
            };
            if !already {
                extra.insert(k.clone(), v.clone());
            }
        }
    }
    let line = render_facts(if extra.is_empty() { None } else { Some(&extra) })?;
    if line.is_empty() {
        Ok(s.to_string())
    } else {
        Ok(format!("{s} {line}").trim().to_string())
    }
}

pub fn fact_vec(state: &str) -> [f32; 8] {
    let f = parse_facts(state);
    let denom = 86400.0f64.ln_1p();
    let lh = f
        .held_s
        .map(|h| h.max(0.0).ln_1p() / denom)
        .unwrap_or(0.0);
    let lw = f
        .window_s
        .map(|w| w.max(0.0).ln_1p() / denom)
        .unwrap_or(0.0);
    [
        if f.held_s.is_some() { 1.0 } else { 0.0 },
        lh.min(1.5) as f32,
        if f.announced == Some(true) { 1.0 } else { 0.0 },
        if f.announced == Some(false) { 1.0 } else { 0.0 },
        if f.waiting_on.is_some() { 1.0 } else { 0.0 },
        if f.held_s.is_some_and(|h| h < 60.0) { 1.0 } else { 0.0 },
        if f.window_s.is_some() { 1.0 } else { 0.0 },
        lw.min(1.5) as f32,
    ]
}

// ---------------------------------------------------------------------------
// Declarative route profile (`route_profile.json`, exact 672-combo marginalization)
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
pub struct RouteEntry {
    pub id: String,
    pub aliases: Vec<String>,
    pub weight: f64,
    pub bands: Vec<String>,
    pub routed_in_v2: bool,
    pub strengths: BTreeMap<String, f64>,
    pub cost_out: f64,
    pub gloss: String,
    pub never: Vec<String>,
    pub levers: Option<Vec<String>>,
}

#[derive(Clone, Debug, PartialEq)]
pub enum SubKinds {
    AllButReview,
    List(Vec<String>),
}

#[derive(Clone, Debug, PartialEq)]
pub struct LongSpec {
    pub to: String,
    pub cond: BTreeMap<String, Vec<String>>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct SubSpec {
    pub to: String,
    pub kinds: SubKinds,
    pub unless: Option<BTreeMap<String, Vec<String>>>,
    pub hold: Option<BTreeMap<String, Vec<String>>>,
    pub long: Option<LongSpec>,
}

impl SubSpec {
    fn is_conditional(&self) -> bool {
        self.unless.is_some() || self.hold.is_some() || self.long.is_some()
    }
}

#[derive(Clone, Debug)]
pub struct RouteProfile {
    pub domain_to_kind: BTreeMap<String, Vec<String>>,
    pub entries: Vec<RouteEntry>,
    pub alias_map: BTreeMap<String, String>,
    pub substitutes: BTreeMap<String, SubSpec>,
    pub houses_default: Option<String>,
    pub houses_substitutes: BTreeMap<String, BTreeMap<String, SubSpec>>,
}

fn parse_cond_map(obj: &Map<String, Value>) -> BTreeMap<String, Vec<String>> {
    let mut out = BTreeMap::new();
    for (k, v) in obj {
        if k == "to" {
            continue;
        }
        if let Some(arr) = v.as_array() {
            out.insert(k.clone(), arr.iter().map(value_to_py_str).collect());
        }
    }
    out
}

fn parse_sub_spec(v: &Value) -> Result<SubSpec> {
    if let Some(s) = v.as_str() {
        return Ok(SubSpec {
            to: s.to_string(),
            kinds: SubKinds::AllButReview,
            unless: None,
            hold: None,
            long: None,
        });
    }
    let obj = v
        .as_object()
        .ok_or_else(|| anyhow::anyhow!("route substitute entry must be string or object"))?;
    let to = obj
        .get("to")
        .and_then(|x| x.as_str())
        .ok_or_else(|| anyhow::anyhow!("route substitute object missing string 'to'"))?
        .to_string();
    let kinds = match obj.get("kinds") {
        None | Some(Value::Null) => SubKinds::AllButReview,
        Some(Value::String(s)) if s == "all_but_review" => SubKinds::AllButReview,
        Some(Value::Array(arr)) => SubKinds::List(arr.iter().map(value_to_py_str).collect()),
        Some(Value::String(s)) => SubKinds::List(vec![s.clone()]),
        Some(other) => bail!("invalid substitute kinds: {other}"),
    };
    let unless = obj
        .get("unless")
        .and_then(|x| x.as_object())
        .map(parse_cond_map)
        .filter(|m| !m.is_empty());
    let hold = obj
        .get("hold")
        .and_then(|x| x.as_object())
        .map(parse_cond_map)
        .filter(|m| !m.is_empty());
    let long = match obj.get("long").and_then(|x| x.as_object()) {
        Some(lo) if !lo.is_empty() => {
            let lto = lo
                .get("to")
                .and_then(|x| x.as_str())
                .ok_or_else(|| anyhow::anyhow!("substitute 'long' missing 'to'"))?
                .to_string();
            Some(LongSpec {
                to: lto,
                cond: parse_cond_map(lo),
            })
        }
        _ => None,
    };
    Ok(SubSpec { to, kinds, unless, hold, long })
}

impl RouteProfile {
    pub fn from_json(val: &Value) -> Result<Self> {
        let obj = val
            .as_object()
            .ok_or_else(|| anyhow::anyhow!("route_profile.json must be a JSON object"))?;

        let mut domain_to_kind = BTreeMap::new();
        let d2k = obj
            .get("task_attributes")
            .and_then(|v| v.get("domain_to_kind"))
            .and_then(|v| v.as_object())
            .ok_or_else(|| anyhow::anyhow!("route_profile.json missing task_attributes.domain_to_kind"))?;
        for (dom, ks_val) in d2k {
            let arr = ks_val
                .as_array()
                .ok_or_else(|| anyhow::anyhow!("domain_to_kind.{dom} must be an array"))?;
            let ks: Vec<String> = arr.iter().map(value_to_py_str).collect();
            if ks.is_empty() {
                bail!("domain_to_kind.{dom} must not be empty");
            }
            domain_to_kind.insert(dom.clone(), ks);
        }

        let entries_arr = obj
            .get("entries")
            .and_then(|v| v.as_array())
            .ok_or_else(|| anyhow::anyhow!("route_profile.json missing entries array"))?;
        let mut entries = Vec::with_capacity(entries_arr.len());
        for ev in entries_arr {
            let eo = ev
                .as_object()
                .ok_or_else(|| anyhow::anyhow!("route_profile entry must be object"))?;
            let id = eo
                .get("id")
                .and_then(|v| v.as_str())
                .ok_or_else(|| anyhow::anyhow!("route_profile entry missing id"))?
                .to_string();
            let aliases = eo
                .get("aliases")
                .and_then(|v| v.as_array())
                .map(|a| a.iter().map(value_to_py_str).collect())
                .unwrap_or_default();
            let weight = match eo.get("weight") {
                Some(v) => parse_finite_f64(v, &format!("entry.{id}.weight"))?,
                None => 1.0,
            };
            let bands = eo
                .get("bands")
                .and_then(|v| v.as_array())
                .map(|a| a.iter().map(value_to_py_str).collect())
                .unwrap_or_default();
            let routed_in_v2 = eo
                .get("routed_in_v2")
                .and_then(|v| v.as_bool())
                .unwrap_or(true);
            let mut strengths = BTreeMap::new();
            if let Some(so) = eo.get("strengths").and_then(|v| v.as_object()) {
                for (sk, sv) in so {
                    strengths.insert(sk.clone(), parse_finite_f64(sv, &format!("entry.{id}.strengths.{sk}"))?);
                }
            }
            let cost_out = match eo.get("cost").and_then(|c| c.get("cost_out")) {
                Some(v) => parse_finite_f64(v, &format!("entry.{id}.cost.cost_out"))?,
                None => 0.0,
            };
            let gloss = eo
                .get("gloss")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .to_string();
            let never = eo
                .get("never")
                .and_then(|v| v.as_array())
                .map(|a| a.iter().map(value_to_py_str).collect())
                .unwrap_or_default();
            let levers = eo
                .get("levers")
                .and_then(|v| v.as_array())
                .map(|a| a.iter().map(value_to_py_str).collect());
            entries.push(RouteEntry {
                id,
                aliases,
                weight,
                bands,
                routed_in_v2,
                strengths,
                cost_out,
                gloss,
                never,
                levers,
            });
        }

        let mut alias_map = BTreeMap::new();
        if let Some(am) = obj
            .get("aliases")
            .and_then(|v| v.get("map"))
            .and_then(|v| v.as_object())
        {
            for (k, v) in am {
                if let Some(s) = v.as_str() {
                    alias_map.insert(k.to_ascii_lowercase(), s.to_string());
                }
            }
        }

        let mut substitutes = BTreeMap::new();
        if let Some(sm) = obj.get("substitutes").and_then(|v| v.as_object()) {
            for (k, v) in sm {
                substitutes.insert(k.clone(), parse_sub_spec(v)?);
            }
        }

        let mut houses_default = None;
        let mut houses_substitutes = BTreeMap::new();
        if let Some(ho) = obj.get("houses").and_then(|v| v.as_object()) {
            if let Some(d) = ho.get("default").and_then(|v| v.as_str()) {
                houses_default = Some(d.to_string());
            }
            for (hk, hv) in ho {
                if hk == "default" {
                    continue;
                }
                if let Some(sub_obj) = hv.get("substitutes").and_then(|v| v.as_object()) {
                    let mut hsubs = BTreeMap::new();
                    for (sk, sv) in sub_obj {
                        hsubs.insert(sk.clone(), parse_sub_spec(sv)?);
                    }
                    houses_substitutes.insert(hk.to_ascii_lowercase(), hsubs);
                }
            }
        }

        Ok(Self {
            domain_to_kind,
            entries,
            alias_map,
            substitutes,
            houses_default,
            houses_substitutes,
        })
    }
}

pub fn lever_open(entry: &RouteEntry, kind: Option<&str>) -> bool {
    if let Some(k) = kind {
        if entry.never.iter().any(|n| n == k) {
            return false;
        }
    }
    if let Some(levers) = &entry.levers {
        return kind.is_some_and(|k| levers.iter().any(|l| l == k));
    }
    true
}

pub fn resolve_route_options(
    keys: &[String],
    profile: &RouteProfile,
    kind: Option<&str>,
) -> BTreeMap<String, String> {
    let routed: BTreeMap<&str, &RouteEntry> = profile
        .entries
        .iter()
        .filter(|e| e.routed_in_v2 && lever_open(e, kind))
        .map(|e| (e.id.as_str(), e))
        .collect();
    let mut out = BTreeMap::new();
    for k in keys {
        let norm = k.trim().to_ascii_lowercase().replace(' ', "-");
        let eid = profile.alias_map.get(&norm).map(|s| s.as_str()).or_else(|| {
            routed.values().find_map(|e| {
                if norm == e.id || e.aliases.iter().any(|a| a.to_ascii_lowercase() == norm) {
                    Some(e.id.as_str())
                } else {
                    None
                }
            })
        });
        if let Some(id) = eid {
            if routed.contains_key(id) {
                out.insert(k.clone(), id.to_string());
            }
        }
    }
    out
}

pub fn canonical_entry<'a>(entry_id: &str, profile: &'a RouteProfile) -> Option<(&'a str, &'a str)> {
    profile
        .entries
        .iter()
        .find(|e| e.id == entry_id)
        .map(|e| (e.id.as_str(), e.gloss.as_str()))
}

pub fn route_substitutes(
    profile: &RouteProfile,
    override_str: Option<&str>,
    variant: Option<&str>,
) -> BTreeMap<String, SubSpec> {
    if let Some(ov) = override_str {
        let o = ov.trim();
        let low = o.to_ascii_lowercase();
        if low.is_empty() || low == "off" || low == "none" {
            return BTreeMap::new();
        }
        let mut out = BTreeMap::new();
        for pair in o.split(',') {
            if let Some((a, b)) = pair.split_once('=') {
                out.insert(
                    a.trim().to_string(),
                    SubSpec {
                        to: b.trim().to_string(),
                        kinds: SubKinds::AllButReview,
                        unless: None,
                        hold: None,
                        long: None,
                    },
                );
            }
        }
        return out;
    }
    let mut out = profile.substitutes.clone();
    let h = variant
        .or(profile.houses_default.as_deref())
        .unwrap_or("west")
        .trim()
        .to_ascii_lowercase();
    if let Some(hsubs) = profile.houses_substitutes.get(&h) {
        for (k, v) in hsubs {
            out.insert(k.clone(), v.clone());
        }
    }
    out
}

pub fn route_for_attrs<'a>(
    depth: usize,
    stakes: usize,
    horizon: usize,
    domain: &str,
    bulk: usize,
    profile: &'a RouteProfile,
    only: Option<&BTreeSet<String>>,
    kind: Option<&str>,
) -> Option<&'a str> {
    let load = depth + stakes + horizon;
    let band = if load <= 1 || (bulk != 0 && load <= 3) {
        "light"
    } else if load >= 5 || depth == 3 || stakes == 3 {
        "heavy"
    } else {
        "standard"
    };
    let ks = profile.domain_to_kind.get(domain)?;
    let inv_k = 1.0 / (ks.len().max(1) as f64);

    let cands: Vec<&RouteEntry> = profile
        .entries
        .iter()
        .filter(|e| {
            e.routed_in_v2
                && lever_open(e, kind)
                && only.is_none_or(|o| o.contains(&e.id))
                && !e.strengths.is_empty()
        })
        .collect();
    let band_pool: Vec<&RouteEntry> = cands
        .iter()
        .copied()
        .filter(|e| e.bands.iter().any(|b| b == band))
        .collect();
    let pool = if band_pool.is_empty() { cands } else { band_pool };
    if pool.is_empty() {
        return None;
    }
    let scored: Vec<(f64, &RouteEntry)> = pool
        .into_iter()
        .map(|e| {
            let avg_s: f64 = ks
                .iter()
                .map(|k| inv_k * e.strengths.get(k).copied().unwrap_or(0.0))
                .sum();
            (e.weight * avg_s / 10.0, e)
        })
        .collect();
    let best = scored
        .iter()
        .map(|(s, _)| *s)
        .fold(f64::NEG_INFINITY, f64::max);
    let near = scored
        .into_iter()
        .filter(|(s, _)| best - *s <= PROFILE_TIE)
        .map(|(_, e)| e);
    near.min_by(|a, b| {
        a.cost_out
            .total_cmp(&b.cost_out)
            .then_with(|| a.id.cmp(&b.id))
    })
    .map(|e| e.id.as_str())
}

fn cond_hits(
    cond: &BTreeMap<String, Vec<String>>,
    depth: usize,
    stakes: usize,
    horizon: usize,
    domain: &str,
    bulk: usize,
) -> bool {
    let d_s = depth.to_string();
    let s_s = stakes.to_string();
    let h_s = horizon.to_string();
    let b_s = bulk.to_string();
    for (k, vs) in cond {
        let cur = match k.as_str() {
            "depth" => d_s.as_str(),
            "stakes" => s_s.as_str(),
            "horizon" => h_s.as_str(),
            "domain" => domain,
            "bulk" => b_s.as_str(),
            _ => continue,
        };
        if vs.iter().any(|v| v == cur) {
            return true;
        }
    }
    false
}

#[allow(clippy::too_many_arguments)]
fn stand_in<'a>(
    m: Option<&'a str>,
    depth: usize,
    stakes: usize,
    horizon: usize,
    domain: &str,
    bulk: usize,
    profile: &'a RouteProfile,
    subs: Option<&'a BTreeMap<String, SubSpec>>,
    only: Option<&BTreeSet<String>>,
    kind: Option<&str>,
) -> Option<&'a str> {
    let cur = m?;
    let Some(spec) = subs.and_then(|s| s.get(cur)) else {
        return Some(cur);
    };
    if !spec.is_conditional() || kind == Some("review") {
        return Some(cur);
    }
    if let (Some(k), SubKinds::List(ks)) = (kind, &spec.kinds) {
        if !ks.iter().any(|x| x == k) {
            return Some(cur);
        }
    }
    if let Some(hold) = &spec.hold {
        if cond_hits(hold, depth, stakes, horizon, domain, bulk) {
            return Some(cur);
        }
    }
    let resolve_target = |raw: &'a str| -> &'a str {
        let low = raw.to_ascii_lowercase();
        let mapped = profile.alias_map.get(&low).map(|s| s.as_str()).unwrap_or(raw);
        if only.is_none_or(|o| o.contains(mapped)) {
            mapped
        } else {
            cur
        }
    };
    if let Some(lg) = &spec.long {
        if cond_hits(&lg.cond, depth, stakes, horizon, domain, bulk) {
            return Some(resolve_target(&lg.to));
        }
    }
    if let Some(unless) = &spec.unless {
        if cond_hits(unless, depth, stakes, horizon, domain, bulk) {
            return Some(cur);
        }
    }
    Some(resolve_target(&spec.to))
}

/// Exact 672-combination (`4 * 4 * 3 * 7 * 2`) attribute-profile marginalization.
pub fn route_profile_model_probs(
    group_probs: &[Vec<f64>; 5],
    profile: &RouteProfile,
    only: Option<&BTreeSet<String>>,
    kind: Option<&str>,
    subs: Option<&BTreeMap<String, SubSpec>>,
) -> BTreeMap<String, f64> {
    let mut out: BTreeMap<String, f64> = BTreeMap::new();
    let (pd, ps, ph, pdom, pb) = (
        &group_probs[0],
        &group_probs[1],
        &group_probs[2],
        &group_probs[3],
        &group_probs[4],
    );
    for (d, &wd) in pd.iter().enumerate().take(4) {
        if wd <= 0.0 { continue; }
        for (s, &ws) in ps.iter().enumerate().take(4) {
            if ws <= 0.0 { continue; }
            for (h, &wh) in ph.iter().enumerate().take(3) {
                if wh <= 0.0 { continue; }
                let p3 = wd * ws * wh;
                for (dom_i, &wdom) in pdom.iter().enumerate().take(DOMAINS.len()) {
                    if wdom <= 0.0 { continue; }
                    let domain = DOMAINS[dom_i];
                    let p4 = p3 * wdom;
                    for (b, &wb) in pb.iter().enumerate().take(2) {
                        let p = p4 * wb;
                        if p <= 0.0 { continue; }
                        let raw = route_for_attrs(d, s, h, domain, b, profile, only, kind);
                        let chosen = stand_in(raw, d, s, h, domain, b, profile, subs, only, kind);
                        if let Some(id) = chosen {
                            *out.entry(id.to_string()).or_insert(0.0) += p;
                        }
                    }
                }
            }
        }
    }
    let z: f64 = out.values().sum();
    let denom = if z > 0.0 { z } else { 1.0 };
    for v in out.values_mut() {
        *v /= denom;
    }
    out
}

pub fn apply_pick_substitutes(
    probs: &[f64],
    keys: &[String],
    mapped: &BTreeMap<String, String>,
    profile: &RouteProfile,
    subs: &BTreeMap<String, SubSpec>,
    kind: Option<&str>,
) -> Result<Vec<f64>> {
    if probs.len() != keys.len() {
        bail!(
            "apply_pick_substitutes: probs length {} != keys length {}",
            probs.len(),
            keys.len()
        );
    }
    if subs.is_empty() || probs.is_empty() {
        return Ok(probs.to_vec());
    }
    let mut best_i = 0usize;
    for (j, &p) in probs.iter().enumerate().skip(1) {
        if p > probs[best_i] {
            best_i = j;
        }
    }
    let src = mapped.get(&keys[best_i]).map(|s| s.as_str());
    let mut out = probs.to_vec();
    if kind == Some("review") {
        if src == Some("oss-120-b") {
            if let Some(opus_j) = keys.iter().position(|k| mapped.get(k).map(|s| s.as_str()) == Some("opus-5.5")) {
                out[opus_j] += out[best_i];
                out[best_i] = 0.0;
            }
        }
        return Ok(out);
    }
    let Some(spec) = src.and_then(|s| subs.get(s)) else {
        return Ok(out);
    };
    if spec.is_conditional() {
        return Ok(out);
    }
    if let SubKinds::List(ks) = &spec.kinds {
        if !kind.is_some_and(|k| ks.iter().any(|x| x == k)) {
            return Ok(out);
        }
    }
    let target_low = spec.to.to_ascii_lowercase();
    let t_entry = profile.alias_map.get(&target_low).map(|s| s.as_str());
    let cands: Vec<usize> = keys
        .iter()
        .enumerate()
        .filter(|&(j, k)| {
            j != best_i
                && (k.to_ascii_lowercase() == target_low
                    || t_entry.is_some_and(|te| mapped.get(k).map(|s| s.as_str()) == Some(te)))
        })
        .map(|(j, _)| j)
        .collect();
    if cands.is_empty() {
        return Ok(out);
    }
    let t = cands
        .iter()
        .copied()
        .find(|&j| keys[j].to_ascii_lowercase() == target_low)
        .unwrap_or(cands[0]);
    out[t] += out[best_i];
    out[best_i] = 0.0;
    Ok(out)
}

/// Preprocessing schema version folded into multimodal prefix and encode cache keys.
pub const PREPROC_VERSION: &str = "gemma4-mm-v1";

/// Ordered media digest descriptor included in encode/prefix cache keys.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct MediaDigestKey {
    pub modality: String,
    pub sha256: String,
    pub preproc_version: String,
    pub soft_count: usize,
    pub preproc_params_hash: String,
}

impl MediaDigestKey {
    pub fn new(modality: impl Into<String>, sha256: impl Into<String>) -> Self {
        Self {
            modality: modality.into(),
            sha256: sha256.into(),
            preproc_version: PREPROC_VERSION.to_string(),
            soft_count: 0,
            preproc_params_hash: String::new(),
        }
    }

    pub fn with_preproc(
        modality: impl Into<String>,
        sha256: impl Into<String>,
        soft_count: usize,
        preproc_params_hash: impl Into<String>,
    ) -> Self {
        Self {
            modality: modality.into(),
            sha256: sha256.into(),
            preproc_version: PREPROC_VERSION.to_string(),
            soft_count,
            preproc_params_hash: preproc_params_hash.into(),
        }
    }
}

fn push_len_framed(out: &mut String, label: &str, val: &str) {
    use std::fmt::Write;
    let _ = write!(out, "|{label}:{}:{val}", val.len());
}

/// Build an injection-safe, length-framed cache key covering `loop_passes`, `adapter_revision`,
/// `kv_profile`, `text`, and ordered `(modality, sha256, preproc_version, soft_count, preproc_params_hash)` tuples.
pub fn encode_cache_key(
    loop_passes: usize,
    adapter_revision: &str,
    kv_profile: &str,
    text: &str,
    media: &[MediaDigestKey],
) -> String {
    use std::fmt::Write;
    let extra: usize = media
        .iter()
        .map(|m| {
            m.modality.len()
                + m.sha256.len()
                + m.preproc_version.len()
                + m.preproc_params_hash.len()
                + 40
        })
        .sum();
    let mut out = String::with_capacity(64 + adapter_revision.len() + kv_profile.len() + text.len() + extra);
    let _ = write!(out, "p={loop_passes}");
    push_len_framed(&mut out, "ar", adapter_revision);
    push_len_framed(&mut out, "kv", kv_profile);
    let _ = write!(out, "|mc={}", media.len());
    for (idx, m) in media.iter().enumerate() {
        let _ = write!(out, "|m{idx}");
        push_len_framed(&mut out, "k", &m.modality);
        push_len_framed(&mut out, "h", &m.sha256);
        push_len_framed(&mut out, "v", &m.preproc_version);
        let _ = write!(out, "|sc={}", m.soft_count);
        push_len_framed(&mut out, "pp", &m.preproc_params_hash);
    }
    push_len_framed(&mut out, "t", text);
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn test_caller_temp_validation_and_priority() {
        let mut temps = Map::new();
        temps.insert("choice".into(), json!(0.5));
        let mut q = Map::new();
        // Request temps applies when question temperature absent
        assert_eq!(caller_temp(Some(&temps), &q, "choice").unwrap(), Some(0.5));
        // Question temperature beats request temps
        q.insert("temperature".into(), json!(0.25));
        assert_eq!(caller_temp(Some(&temps), &q, "choice").unwrap(), Some(0.25));
        // Clamped at 1e-3 floor
        q.insert("temperature".into(), json!(0.0001));
        assert_eq!(caller_temp(Some(&temps), &q, "choice").unwrap(), Some(1e-3));
        // Rejects <= 0, bool, non-numeric
        for bad in [json!(0.0), json!(-0.2), json!(true), json!("abc")] {
            q.insert("temperature".into(), bad);
            assert!(caller_temp(Some(&temps), &q, "choice").is_err());
        }
    }

    #[test]
    fn test_competing_log_odds_and_ladder_folding() {
        let lo = competing_log_odds(&[0.2, 0.8]);
        assert!((lo - (4.0f64 / 0.25).ln()).abs() < 1e-12);
        let f4 = fold_to_ladder(&[0.1, 0.2, 0.3, 0.25, 0.15], 4);
        assert_eq!(f4.len(), 4);
        assert!((f4[3] - 0.40).abs() < 1e-12);
        let f3 = fold_to_ladder(&[0.1, 0.2, 0.4, 0.2, 0.1], 3);
        assert_eq!(f3.len(), 3);
        assert!((f3.iter().sum::<f64>() - 1.0).abs() < 1e-12);
    }

    #[test]
    fn test_retrieval_and_ns_route_shapes() {
        // 1-line Query: prefix must stay on NSOrgan, never hijacked by retrieval!
        let oneline = r#"Query: "select 1" timed out after 30s on db-prod-1."#;
        assert!(!is_retrieval_shape(oneline, None));
        assert!(ns_route(oneline, "Did the query time out?", None));

        // 2-line Query + Row 0 is retrieval and NOT ns_route
        let retr = "Query: \"How does Raft work?\"\nRow 0: ".to_string() + &"a".repeat(140);
        assert!(is_retrieval_shape(&retr, None));
        assert!(is_one_row_retrieval(&retr, None));
        assert!(!ns_route(&retr, WELL_Q, None));
        assert_eq!(retrieval_route_sign(&retr, WELL_Q, None), 1.0);
        assert_eq!(retrieval_route_sign(&retr, WELL_Q_NEG, None), -1.0);

        // Presence prefix excluded from ns_route
        assert!(!ns_route("[presence: active] ready", "Is user present?", None));

        // Multi-row noul_segments & split_score_state pick named Row N
        let multi = "Query: \"timeout?\"\nRow 0: alpha\nRow 1: beta";
        assert_eq!(noul_segments(multi, "Does Row 1 answer the ask?"), ("Query: \"timeout?\"".into(), "Row 1: beta".into()));
        let (hd, tl) = split_score_state(multi, "How well does Row 1 answer the ask?");
        assert_eq!(hd, "Row 1: beta");
        assert_eq!(tl, "Query: \"timeout?\"\nRow 0: alpha");
    }

    #[test]
    fn test_triggers_and_urgency_facts() {
        let trig = TriggerMatcher::from_json(Some(&json!({
            "version": "v2.0.0",
            "outage": ["oom-killed", "SIGSEGV", "not answering"],
            "calm": []
        })))
        .unwrap();
        let mut q = Map::new();
        q.insert("criteria".into(), json!(["Whenever", "This week", "Today", "Within the hour", "Now"]));
        // Outage keyword bypasses urgency head
        assert!(!routes_to_urgency("Worker hit SIGSEGV on node-1", "How time-sensitive is this?", &q, &trig).unwrap());
        // Normal incident routes to urgency head
        assert!(routes_to_urgency("Queue stalled for 10m", "How time-sensitive is this?", &q, &trig).unwrap());
        // Empty triggers never match
        let empty = TriggerMatcher::from_json(Some(&json!({"outage": []}))).unwrap();
        assert!(routes_to_urgency("Worker hit SIGSEGV", "How time-sensitive is this?", &q, &empty).unwrap());

        // Fact rendering + parsing + dedup in with_facts
        let facts = json!({"held_s": 600, "announced": false, "waiting_on": "Alice"});
        let rendered = with_facts("Queue stalled.", Some(&facts)).unwrap();
        assert_eq!(rendered, "Queue stalled. Held 600 s. Announced: no. Waiting on: Alice.");
        let fv = fact_vec(&rendered);
        assert_eq!(fv[0], 1.0); // has held_s
        assert!(fv[1] > 0.5 && fv[1] <= 1.5);
        assert_eq!(fv[2], 0.0); // announced true
        assert_eq!(fv[3], 1.0); // announced false
        assert_eq!(fv[4], 1.0); // waiting_on
        assert_eq!(fv[5], 0.0); // held < 60s false
        // Existing fact in state is not duplicated
        let dedup = with_facts("Held 30 s.", Some(&json!({"elapsed_s": 999}))).unwrap();
        assert_eq!(dedup, "Held 30 s.");
        assert_eq!(fact_vec(&dedup)[5], 1.0);
    }

    #[test]
    fn test_custom_route_profile_marginalization_and_substitutes() {
        let prof_json = json!({
            "task_attributes": {
                "domain_to_kind": {
                    "code": ["build", "execute"],
                    "systems_infra": ["build", "plan"],
                    "math_science": ["plan", "design", "adversary"],
                    "writing": ["design", "build"],
                    "review_audit": ["adversary"],
                    "research": ["plan", "design"],
                    "chat_admin": ["execute"]
                }
            },
            "entries": [
                {
                    "id": "local-a", "aliases": ["local"], "weight": 1.0,
                    "bands": ["light"], "routed_in_v2": true,
                    "strengths": {"plan": 3.0, "design": 3.0, "adversary": 2.0, "build": 9.0, "execute": 9.0},
                    "cost": {"cost_out": 0.2}, "gloss": "Local."
                },
                {
                    "id": "mid-b", "aliases": ["mid"], "weight": 1.0,
                    "bands": ["light", "standard"], "routed_in_v2": true,
                    "strengths": {"plan": 6.0, "design": 6.0, "adversary": 5.0, "build": 9.0, "execute": 8.5},
                    "cost": {"cost_out": 10.0}, "gloss": "Mid."
                },
                {
                    "id": "top-c", "aliases": ["top"], "weight": 1.0,
                    "bands": ["heavy"], "routed_in_v2": true,
                    "strengths": {"plan": 9.5, "design": 9.5, "adversary": 9.5, "build": 8.0, "execute": 7.0},
                    "cost": {"cost_out": 20.0}, "gloss": "Top."
                }
            ],
            "aliases": {"map": {
                "local": "local-a", "local-a": "local-a",
                "mid": "mid-b", "mid-b": "mid-b",
                "top": "top-c", "top-c": "top-c"
            }},
            "houses": {
                "default": "west",
                "east": {
                    "substitutes": {
                        "mid-b": {"to": "top-c", "unless": {"domain": ["chat_admin"]}, "hold": {"depth": [0]}}
                    }
                }
            }
        });
        let prof = RouteProfile::from_json(&prof_json).unwrap();
        // Light load -> tie between local-a (0.9) and mid-b (0.875) within PROFILE_TIE=0.10 -> cheaper cost_out wins (local-a)!
        assert_eq!(route_for_attrs(0, 0, 0, "code", 0, &prof, None, Some("build")), Some("local-a"));
        // Heavy load -> top-c wins
        assert_eq!(route_for_attrs(3, 2, 2, "math_science", 0, &prof, None, Some("research")), Some("top-c"));
        // Standard load (d=1, s=1, h=1, load=3) with east conditional substitute -> mid-b stood in by top-c
        let gp = [
            vec![0.0, 1.0, 0.0, 0.0], // depth=1
            vec![0.0, 1.0, 0.0, 0.0], // stakes=1
            vec![0.0, 1.0, 0.0],      // horizon=1
            vec![1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], // code
            vec![1.0, 0.0],           // bulk=0
        ];
        let subs_west = route_substitutes(&prof, None, Some("west"));
        let pm_west = route_profile_model_probs(&gp, &prof, None, Some("build"), Some(&subs_west));
        assert!((pm_west.get("mid-b").copied().unwrap_or(0.0) - 1.0).abs() < 1e-12);

        let subs_east = route_substitutes(&prof, None, Some("east"));
        let pm_east = route_profile_model_probs(&gp, &prof, None, Some("build"), Some(&subs_east));
        assert!((pm_east.get("top-c").copied().unwrap_or(0.0) - 1.0).abs() < 1e-12);

        // Unconditional override string moves pick mass cleanly
        let ov = route_substitutes(&prof, Some("mid-b=top-c"), None);
        let keys = vec!["mid".into(), "top".into()];
        let mapped = resolve_route_options(&keys, &prof, Some("build"));
        let swapped = apply_pick_substitutes(&[0.8, 0.2], &keys, &mapped, &prof, &ov, Some("build")).unwrap();
        assert!((swapped[0] - 0.0).abs() < 1e-12 && (swapped[1] - 1.0).abs() < 1e-12);
        // MEDIUM-3: length mismatch returns Err cleanly
        assert!(apply_pick_substitutes(&[0.8], &keys, &mapped, &prof, &ov, Some("build")).is_err());
    }

    #[test]
    fn test_trigger_strict_schema_facts_overflow_and_ties_even() {
        // MEDIUM-1: non-array or non-string outage/calm must fail closed
        assert!(TriggerMatcher::from_json(Some(&json!({"outage": "SIGSEGV"}))).is_err());
        assert!(TriggerMatcher::from_json(Some(&json!({"outage": [123]}))).is_err());
        assert!(TriggerMatcher::from_json(Some(&json!({"calm": 42}))).is_err());
        assert!(TriggerMatcher::from_json(Some(&json!({"calm": [true]}))).is_err());
        assert!(TriggerMatcher::from_json(Some(&json!({"outage": null, "calm": null}))).is_ok());

        // MEDIUM-3: held_min * 60 overflow fails closed
        let mut big = Map::new();
        big.insert("held_min".into(), json!(1e308));
        assert!(render_facts(Some(&big)).is_err());

        // LOW-1: ties-to-even matches Python round() on .5 ties
        assert_eq!(round6(0.0000005), 0.0);
        assert_eq!(round6(0.0000015), 0.000002);
        let mut half = Map::new();
        half.insert("held_s".into(), json!(2.5));
        assert_eq!(render_facts(Some(&half)).unwrap(), "Held 2 s.");
        // fold_to_ladder 5->3: i=1 -> 1*2/4 = 0.5 -> rounds to even (0), i=3 -> 1.5 -> rounds to even (2)
        let f = fold_to_ladder(&[0.1, 0.2, 0.4, 0.2, 0.1], 3);
        assert!((f[0] - 0.3).abs() < 1e-12 && (f[1] - 0.4).abs() < 1e-12 && (f[2] - 0.3).abs() < 1e-12);
    }

    #[test]
    fn test_journal_facts_oom_service_vs_worker() {
        let svc_oom = concat!(
            "Dec 10 04:12:01 host kernel: Out of memory: Killed process 2104 (api-server) total-vm:16384000kB\n",
            "Dec 10 04:12:01 host systemd[1]: api.service: Failed with result 'oom-kill'."
        );
        let f_svc = extract_journal_facts(svc_oom);
        assert_eq!(f_svc.journal_state, JournalState::Down);
        assert!(f_svc.oom_service);
        assert!(!f_svc.oom_worker);
        assert!(f_svc.fail_count >= 2);
        let v_svc = f_svc.fact_vec();
        assert_eq!(v_svc[3], 1.0); // oom_service
        assert_eq!(v_svc[4], 0.0); // oom_worker
        assert_eq!(v_svc[7], 1.0); // down severity

        let worker_oom = "Dec 10 04:15:09 host kernel: Out of memory: Killed process 48210 (pytest) total-vm:8192000kB";
        let f_wk = extract_journal_facts(worker_oom);
        assert_eq!(f_wk.journal_state, JournalState::Warn);
        assert!(!f_wk.oom_service);
        assert!(f_wk.oom_worker);
        assert_eq!(f_wk.fail_count, 0);
        assert_eq!(f_wk.warn_count, 1);
        let v_wk = journal_fact_vec(worker_oom);
        assert_eq!(v_wk[3], 0.0);
        assert_eq!(v_wk[4], 1.0);
        assert_eq!(v_wk[7], 0.5); // warn severity
    }

    #[test]
    fn test_journal_facts_daemon_segfault_vs_test_coredump() {
        let daemon_segv = concat!(
            "Dec 10 05:01:10 host systemd[1]: gateway.service: Main process exited, code=dumped, status=11/SEGV\n",
            "Dec 10 05:01:10 host systemd[1]: gateway.service: Failed with result 'core-dump'."
        );
        let f_d = extract_journal_facts(daemon_segv);
        assert_eq!(f_d.journal_state, JournalState::Down);
        assert!(f_d.service_exited_fail);
        assert!(!f_d.worker_crash);
        assert_eq!(f_d.fact_vec()[0], 1.0);
        assert_eq!(f_d.fact_vec()[7], 1.0);

        let test_core = "Dec 10 05:02:14 host systemd-coredump[9001]: Process 8421 (pytest) of user 1000 dumped core.";
        let f_t = extract_journal_facts(test_core);
        assert_eq!(f_t.journal_state, JournalState::Warn);
        assert!(!f_t.service_exited_fail);
        assert!(f_t.worker_crash);
        assert_eq!(f_t.fail_count, 0);
        assert_eq!(f_t.warn_count, 1);
        assert_eq!(f_t.fact_vec()[0], 0.0);
        assert_eq!(f_t.fact_vec()[7], 0.5);
    }

    #[test]
    fn test_journal_facts_gpu_fatal_vs_reset_succeeded() {
        let gpu_dead = concat!(
            "Dec 10 06:00:01 host kernel: amdgpu 0000:03:00.0: amdgpu: ring gfx timeout\n",
            "Dec 10 06:00:03 host kernel: amdgpu 0000:03:00.0: amdgpu: GPU reset failed"
        );
        let f_dead = extract_journal_facts(gpu_dead);
        assert_eq!(f_dead.journal_state, JournalState::Down);
        assert!(f_dead.gpu_fatal);
        assert!(!f_dead.service_recovered);
        assert_eq!(f_dead.fact_vec()[2], 1.0);
        assert_eq!(f_dead.fact_vec()[7], 1.0);

        let gpu_lost = "inference engine aborted: ErrorDeviceLost (VK_ERROR_DEVICE_LOST) on device 0";
        let f_lost = extract_journal_facts(gpu_lost);
        assert_eq!(f_lost.journal_state, JournalState::Down);
        assert!(f_lost.gpu_fatal);

        let gpu_ok = concat!(
            "Dec 10 06:10:01 host kernel: amdgpu 0000:03:00.0: amdgpu: ring gfx timeout\n",
            "Dec 10 06:10:03 host kernel: amdgpu 0000:03:00.0: amdgpu: GPU reset(2) succeeded!"
        );
        let f_ok = extract_journal_facts(gpu_ok);
        assert_eq!(f_ok.journal_state, JournalState::Recovered);
        assert!(!f_ok.gpu_fatal);
        assert!(f_ok.service_recovered);
        assert_eq!(f_ok.fail_count, 1);
        assert_eq!(f_ok.recovery_count, 1);
        assert_eq!(f_ok.fact_vec()[1], 1.0);
        assert_eq!(f_ok.fact_vec()[2], 0.0);
        assert_eq!(f_ok.fact_vec()[7], 0.25);

        // GPU reset succeeded followed later by GPU reset failed -> still Down
        let gpu_relapse = concat!(
            "amdgpu: ring gfx timeout\n",
            "amdgpu: GPU reset succeeded\n",
            "amdgpu: GPU reset failed"
        );
        let f_rel = extract_journal_facts(gpu_relapse);
        assert_eq!(f_rel.journal_state, JournalState::Down);
        assert!(f_rel.gpu_fatal);
    }

    #[test]
    fn test_journal_facts_service_exit_dead_vs_supervisor_restarted() {
        let dead = concat!(
            "Dec 10 07:00:01 host systemd[1]: worker.service: Main process exited, code=exited, status=1/FAILURE\n",
            "Dec 10 07:00:01 host systemd[1]: worker.service: Failed with result 'exit-code'.\n",
            "Dec 10 07:00:02 host systemd[1]: worker.service: Scheduled restart job, restart counter is at 1."
        );
        // Scheduled restart without confirmed Started/Active stays Down!
        let f_dead = extract_journal_facts(dead);
        assert_eq!(f_dead.journal_state, JournalState::Down);
        assert!(f_dead.service_exited_fail);
        assert!(!f_dead.service_recovered);

        let restarted = concat!(
            "Dec 10 07:00:01 host systemd[1]: api.service: Main process exited, code=exited, status=1/FAILURE\n",
            "Dec 10 07:00:02 host systemd[1]: api.service: Scheduled restart job, restart counter is at 1.\n",
            "Dec 10 07:00:04 host systemd[1]: Started API Service."
        );
        let f_rec = extract_journal_facts(restarted);
        assert_eq!(f_rec.journal_state, JournalState::Recovered);
        assert!(f_rec.service_exited_fail);
        assert!(f_rec.service_recovered);
        assert_eq!(f_rec.recovery_count, 1);
        assert_eq!(f_rec.fact_vec()[0], 1.0);
        assert_eq!(f_rec.fact_vec()[1], 1.0);
        assert_eq!(f_rec.fact_vec()[7], 0.25);

        // Start followed by later crash -> Down (not Recovered)
        let started_then_died = concat!(
            "Dec 10 07:00:01 host systemd[1]: Started API Service.\n",
            "Dec 10 07:05:00 host systemd[1]: api.service: Main process exited, code=killed, status=11/SEGV"
        );
        let f_flip = extract_journal_facts(started_then_died);
        assert_eq!(f_flip.journal_state, JournalState::Down);
        assert!(!f_flip.service_recovered);
    }

    #[test]
    fn test_journal_facts_watchdog_kill_vs_hung_task_warn() {
        let wd = concat!(
            "Dec 10 08:00:01 host systemd[1]: inference.service: Watchdog timeout (limit 30s)!\n",
            "Dec 10 08:00:01 host systemd[1]: inference.service: Failed with result 'watchdog'."
        );
        let f_wd = extract_journal_facts(wd);
        assert_eq!(f_wd.journal_state, JournalState::Down);
        assert!(f_wd.watchdog_kill);
        assert!(!f_wd.hung_task_warn);
        assert_eq!(f_wd.fact_vec()[5], 1.0);
        assert_eq!(f_wd.fact_vec()[6], 0.0);
        assert_eq!(f_wd.fact_vec()[7], 1.0);

        let hung = "Dec 10 08:05:11 host kernel: INFO: task kworker/u32:4:1821 blocked for more than 120 seconds.";
        let f_hung = extract_journal_facts(hung);
        assert_eq!(f_hung.journal_state, JournalState::Warn);
        assert!(!f_hung.watchdog_kill);
        assert!(f_hung.hung_task_warn);
        assert_eq!(f_hung.fail_count, 0);
        assert_eq!(f_hung.warn_count, 1);
        assert_eq!(f_hung.fact_vec()[5], 0.0);
        assert_eq!(f_hung.fact_vec()[6], 1.0);
        assert_eq!(f_hung.fact_vec()[7], 0.5);

        let soft_lockup = "kernel: watchdog: BUG: soft lockup - CPU#3 stuck for 22s!";
        let f_soft = extract_journal_facts(soft_lockup);
        assert_eq!(f_soft.journal_state, JournalState::Warn);
        assert!(!f_soft.watchdog_kill);
        assert!(f_soft.hung_task_warn);
    }

    #[test]
    fn test_journal_facts_empty_non_journal_and_custom_rules() {
        // Empty, normal prose, and bare healthy startup logs produce clean None
        for clean in [
            "",
            "Queue stalled for 10m. Held 600 s. Announced: no.",
            "Dec 10 09:00:00 host systemd[1]: Started API Service.",
            "Active: active (running) since Thu 09:00:00 UTC",
            "The job started failing on malformed CSV input.",
        ] {
            let jf = extract_journal_facts(clean);
            assert_eq!(jf.journal_state, JournalState::None, "unexpected signal on {clean:?}");
            assert!(!jf.has_signals());
            assert_eq!(jf.fact_vec(), [0.0; 8]);
        }

        // Custom triggers.json journal_rules overrides (operator-editable)
        let trig_custom = TriggerMatcher::from_json(Some(&json!({
            "outage": [],
            "journal_rules": {
                "service_exited_fail": ["custom-daemon-halt"],
                "service_recovered": ["custom-daemon-live"]
            }
        })))
        .unwrap();
        let down = trig_custom.extract_journal_facts("custom-daemon-halt on node-2");
        assert_eq!(down.journal_state, JournalState::Down);
        assert!(down.service_exited_fail);
        let rec = trig_custom.extract_journal_facts("custom-daemon-halt\ncustom-daemon-live");
        assert_eq!(rec.journal_state, JournalState::Recovered);
        assert!(rec.service_recovered);
        // Default systemd failure phrase was replaced by operator override
        let ignored = trig_custom.extract_journal_facts("api.service: Main process exited, code=exited");
        assert_eq!(ignored.journal_state, JournalState::None);

        // Disabling journal_rules completely
        let trig_off = TriggerMatcher::from_json(Some(&json!({
            "journal_rules": {"enabled": false}
        })))
        .unwrap();
        assert_eq!(
            trig_off.extract_journal_facts("api.service: Main process exited, code=killed").journal_state,
            JournalState::None
        );

        // Strict schema validation fails closed on bad types, unknown keys, and alias conflicts
        assert!(TriggerMatcher::from_json(Some(&json!({"journal_rules": "bad"}))).is_err());
        assert!(TriggerMatcher::from_json(Some(&json!({"journal_rules": {"enabled": "yes"}}))).is_err());
        assert!(TriggerMatcher::from_json(Some(&json!({"journal_rules": {"gpu_fatal": [123]}}))).is_err());
        assert!(TriggerMatcher::from_json(Some(&json!({"journal_rules": {"gpu_fatals": ["x"]}}))).is_err());
        assert!(TriggerMatcher::from_json(Some(&json!({
            "journal_rules": {
                "service_exited_fail": ["a"],
                "service_unit_fail": ["b"]
            }
        })))
        .is_err());
    }

    #[test]
    fn test_journal_facts_red_team_edge_cases() {
        // HIGH-1: Clean zero exits (timers / oneshots) must classify as JournalState::None
        for healthy_exit in [
            "Dec 10 09:00:01 host systemd[1]: backup.service: Main process exited, code=exited, status=0/SUCCESS",
            "Dec 10 09:00:01 host systemd[1]: cert-renew.service: Main process exited, code=exited, status=0",
        ] {
            let jf = extract_journal_facts(healthy_exit);
            assert_eq!(jf.journal_state, JournalState::None, "false Down on clean exit: {healthy_exit}");
            assert!(!jf.service_exited_fail);
            assert_eq!(jf.fail_count, 0);
            assert_eq!(jf.fact_vec(), [0.0; 8]);
        }
        // Zero exit paired with explicit failure phrase still flags Down
        let weird_fail = "api.service: Main process exited, code=exited, status=0/SUCCESS; Failed with result 'protocol'";
        assert_eq!(extract_journal_facts(weird_fail).journal_state, JournalState::Down);

        // HIGH-2: Underscore prefix `worker_` matches worker_1 / worker_pool on OOM & coredump
        let wk_oom = "kernel: Out of memory: Killed process 5512 (worker_1) total-vm:4GB";
        let f_wko = extract_journal_facts(wk_oom);
        assert_eq!(f_wko.journal_state, JournalState::Warn);
        assert!(f_wko.oom_worker);
        assert!(!f_wko.oom_service);

        let wk_core = "systemd-coredump[77]: Process 5513 (worker_pool) of user 1000 dumped core.";
        let f_wkc = extract_journal_facts(wk_core);
        assert_eq!(f_wkc.journal_state, JournalState::Warn);
        assert!(f_wkc.worker_crash);
        assert!(!f_wkc.service_exited_fail);

        // HIGH-3: Earlier recovery on one track (GPU) must NOT set service_recovered when
        // another track (service OOM/segfault) is actively Down
        let cross_track = concat!(
            "amdgpu: ring gfx timeout\n",
            "amdgpu: GPU reset succeeded\n",
            "kernel: Out of memory: Killed process 2104 (api-server) total-vm:16GB"
        );
        let f_ct = extract_journal_facts(cross_track);
        assert_eq!(f_ct.journal_state, JournalState::Down);
        assert!(f_ct.oom_service);
        assert!(!f_ct.service_recovered);
        assert_eq!(f_ct.fact_vec()[1], 0.0);
        assert_eq!(f_ct.fact_vec()[7], 1.0);

        // MEDIUM-1: Narrative prose beginning with `Started ...` must NEVER clear a Down state
        for prose_after_crash in [
            "api.service: Main process exited, code=killed, status=11/SEGV\nStarted 15 minutes ago and still down.",
            "api.service: Main process exited, code=exited, status=1/FAILURE\nStarted PagerDuty incident INC-42.",
        ] {
            let jf = extract_journal_facts(prose_after_crash);
            assert_eq!(jf.journal_state, JournalState::Down, "false recovery on prose: {prose_after_crash}");
            assert!(!jf.service_recovered);
        }
        // Explicit unit syntax (`Started api.service`) still counts as recovery
        let unit_start = "api.service: Main process exited, code=exited, status=1/FAILURE\nStarted api.service.";
        let f_us = extract_journal_facts(unit_start);
        assert_eq!(f_us.journal_state, JournalState::Recovered);
        assert!(f_us.service_recovered);

        // LOW-1: Repeated healthy lines after one recovery (`Started ...` + `Active: active (running)`)
        // count as a single down->recovered transition (recovery_count == 1)
        let multi_ok = concat!(
            "api.service: Main process exited, code=exited, status=1/FAILURE\n",
            "systemd[1]: Started API Service.\n",
            "Active: active (running) since Thu 10:00:00 UTC"
        );
        let f_mo = extract_journal_facts(multi_ok);
        assert_eq!(f_mo.journal_state, JournalState::Recovered);
        assert_eq!(f_mo.recovery_count, 1);
    }
}
