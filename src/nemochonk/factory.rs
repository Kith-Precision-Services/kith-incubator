// SPDX-License-Identifier: Apache-2.0
//! Pure-Rust factory & benchmark tooling for Mistral 5 NemoChonk-Nano-95B-A7B-Preview:
//! - `nemochonk-d2t-export`: 3x completion-weighted `262,144 -> 32,768` (`vocab_k % 128 == 0`)
//!   MTP hot-vocabulary `d2t` table builder (`nemochonk_d2t_v1` `.safetensors` + `.bin`).
//! - `nemochonk-collect-rollouts`: Deterministic 2,600-prompt stratified rollout suite (`2,500`
//!   train + `100` val disjoint by `prompt_id`), Mistral 5 Tekken prompt/completion renderer, and
//!   polite `/health` + `/slots`-gated HTTP/1.1 rollout collector.
//! - `nemochonk-prefill-probe`: True wall-clock aggregate prefill benchmark
//!   (`sum(prompt_tokens - cached_tokens) / (max(t_first) - min(t_submit))`) and mixed cold-reader
//!   + concurrent-writers `ReadShareLedger` writer-floor verifier.

use std::collections::{BTreeMap, HashSet};
use std::fs::{self, File, OpenOptions};
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpStream, ToSocketAddrs};
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Barrier, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use anyhow::{anyhow, bail, Context, Result};
use clap::Args;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};

// ============================================================================
// Deterministic SplitMix64 + Xoshiro256** PRNG (zero external trait-version coupling)
// ============================================================================

#[derive(Clone, Debug)]
struct DetRng {
    s: [u64; 4],
}

impl DetRng {
    fn from_seed(seed: u64) -> Self {
        let mut sm = seed;
        let mut next_sm = || {
            sm = sm.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = sm;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        };
        Self {
            s: [next_sm(), next_sm(), next_sm(), next_sm()],
        }
    }

    #[inline]
    fn next_u64(&mut self) -> u64 {
        let result = (self.s[1].wrapping_mul(5)).rotate_left(7).wrapping_mul(9);
        let t = self.s[1] << 17;
        self.s[2] ^= self.s[0];
        self.s[3] ^= self.s[1];
        self.s[1] ^= self.s[2];
        self.s[0] ^= self.s[3];
        self.s[2] ^= t;
        self.s[3] = self.s[3].rotate_left(45);
        result
    }

    #[inline]
    fn gen_usize(&mut self, upper_exclusive: usize) -> usize {
        assert!(upper_exclusive > 0);
        (self.next_u64() % (upper_exclusive as u64)) as usize
    }

    fn shuffle<T>(&mut self, slice: &mut [T]) {
        for i in (1..slice.len()).rev() {
            let j = self.gen_usize(i + 1);
            slice.swap(i, j);
        }
    }
}

fn sha256_hex(bytes: &[u8]) -> String {
    let mut h = Sha256::new();
    h.update(bytes);
    h.finalize().iter().map(|b| format!("{b:02x}")).collect()
}

// ============================================================================
// 1. `nemochonk-d2t-export` — 3x Completion-Weighted 32K MTP Draft Vocab Builder
// ============================================================================

/// Export a 128-aligned hot-vocabulary `d2t` (`draft -> target`) token ID table for
/// NemoChonk-Nano MTP-3 drafting in both `.bin` (`i32` LE) and `nemochonk_d2t_v1` `.safetensors`.
#[derive(Args, Debug, Clone)]
pub struct NemoChonkD2tExportCli {
    /// Optional tokenized `meta.json` (`{"rows": [{"ids": [...], "p0": <usize>}, ...]}`).
    #[arg(long)]
    pub meta: Option<PathBuf>,

    /// Optional `rollouts.jsonl` (`prompt_ids`+`completion_ids`, or `prompt_text`+`completion_text`
    /// tokenized via `--tokenizer`).
    #[arg(long)]
    pub rollouts: Option<PathBuf>,

    /// Optional `tokenizer.json` used when `--rollouts` rows carry raw text without pre-tokenized IDs.
    #[arg(long)]
    pub tokenizer: Option<PathBuf>,

    /// Output directory for `<stem>.bin` and `<stem>.safetensors`.
    #[arg(long)]
    pub out_dir: PathBuf,

    /// Artifact filename stem (writes `<stem>.bin` and `<stem>.safetensors`).
    #[arg(long, default_value = "nemochonk_d2t_32k")]
    pub stem: String,

    /// Draft vocabulary size `K` (must be `>= 1`, `<= full_vocab`, and a multiple of `128`).
    #[arg(long, default_value_t = 32_768)]
    pub vocab_k: usize,

    /// Full target Tekken vocabulary size.
    #[arg(long, default_value_t = 262_144)]
    pub full_vocab: usize,

    /// Unconditionally reserved leading Tekken control token prefix `[0 .. reserve_special)`.
    #[arg(long, default_value_t = 256)]
    pub reserve_special: usize,

    /// Integer frequency multiplier applied to completion tokens (`ids[p0..]`) vs prompt tokens (`+1`).
    #[arg(long, default_value_t = 3)]
    pub completion_weight: u64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct D2tTokenRow {
    pub ids: Vec<u32>,
    pub p0: usize,
}

#[derive(Deserialize)]
struct MetaJsonFile {
    rows: Vec<D2tTokenRow>,
}

#[derive(Deserialize)]
struct RolloutJsonLine {
    #[serde(default)]
    ids: Option<Vec<u32>>,
    #[serde(default)]
    p0: Option<usize>,
    #[serde(default)]
    prompt_ids: Option<Vec<u32>>,
    #[serde(default)]
    completion_ids: Option<Vec<u32>>,
    #[serde(default)]
    prompt_text: Option<String>,
    #[serde(default)]
    completion_text: Option<String>,
}

#[derive(Clone, Debug)]
pub struct D2tBuildOutput {
    pub table: Vec<i32>,
    pub train_rows: usize,
    pub prompt_tokens: u64,
    pub completion_tokens: u64,
    pub covered_completion_tokens: u64,
    pub completion_coverage_pct: f64,
    pub nonzero_vocab_seen: usize,
}

/// Pure deterministic `d2t` table builder matching the locked `nemochonk_d2t_v1` contract.
pub fn build_d2t_table(
    rows: &[D2tTokenRow],
    vocab_k: usize,
    full_vocab: usize,
    reserve_special: usize,
    completion_weight: u64,
) -> Result<D2tBuildOutput> {
    if full_vocab == 0 || full_vocab > (i32::MAX as usize) {
        bail!("invalid full_vocab={full_vocab}");
    }
    if vocab_k == 0 || vocab_k > full_vocab {
        bail!("vocab_k={vocab_k} must lie in 1..={full_vocab}");
    }
    if vocab_k % 128 != 0 {
        bail!("vocab_k={vocab_k} must be a multiple of 128 for Wave32 / Block-128 GEMV alignment");
    }
    if completion_weight == 0 {
        bail!("completion_weight must be >= 1");
    }

    let mut counts = vec![0u64; full_vocab];
    let mut prompt_tokens = 0u64;
    let mut completion_tokens = 0u64;

    for (ri, row) in rows.iter().enumerate() {
        let split = row.p0.min(row.ids.len());
        for &tid in &row.ids[..split] {
            let idx = tid as usize;
            if idx >= full_vocab {
                bail!("row {ri} prompt token id {tid} exceeds full_vocab={full_vocab}");
            }
            counts[idx] = counts[idx].saturating_add(1);
            prompt_tokens += 1;
        }
        for &tid in &row.ids[split..] {
            let idx = tid as usize;
            if idx >= full_vocab {
                bail!("row {ri} completion token id {tid} exceeds full_vocab={full_vocab}");
            }
            counts[idx] = counts[idx].saturating_add(completion_weight);
            completion_tokens += 1;
        }
    }

    let mut seen = vec![false; full_vocab];
    let mut chosen = Vec::with_capacity(vocab_k);

    // Step 1: Unconditionally reserve Mistral 5 Tekken special/control IDs `[0 .. reserve_n)`.
    let reserve_n = reserve_special.min(vocab_k).min(full_vocab);
    for tid in 0..reserve_n {
        seen[tid] = true;
        chosen.push(tid as i32);
    }

    // Step 2: Rank observed tokens by descending weighted count, tie-breaking by ascending ID.
    let mut nonzero: Vec<(usize, u64)> = counts
        .iter()
        .copied()
        .enumerate()
        .filter(|&(_, c)| c > 0)
        .collect();
    let nonzero_vocab_seen = nonzero.len();
    nonzero.sort_unstable_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

    for (tid, _) in nonzero {
        if chosen.len() >= vocab_k {
            break;
        }
        if !seen[tid] {
            seen[tid] = true;
            chosen.push(tid as i32);
        }
    }

    // Step 3: Deterministic low-ID pad if empirical vocabulary has fewer than `vocab_k` distinct IDs.
    if chosen.len() < vocab_k {
        for (tid, flag) in seen.iter_mut().enumerate() {
            if chosen.len() >= vocab_k {
                break;
            }
            if !*flag {
                *flag = true;
                chosen.push(tid as i32);
            }
        }
    }
    if chosen.len() != vocab_k {
        bail!("internal error: chosen len {} != vocab_k {}", chosen.len(), vocab_k);
    }

    // Step 4: Sort ascending (`i32` LE) and verify strict monotonicity.
    chosen.sort_unstable();
    for w in chosen.windows(2) {
        if w[0] >= w[1] {
            bail!("duplicate or non-monotonic d2t entry detected: {} >= {}", w[0], w[1]);
        }
    }

    let mut covered_completion_tokens = 0u64;
    for row in rows {
        let split = row.p0.min(row.ids.len());
        for &tid in &row.ids[split..] {
            if seen[tid as usize] {
                covered_completion_tokens += 1;
            }
        }
    }
    let completion_coverage_pct = if completion_tokens > 0 {
        100.0 * (covered_completion_tokens as f64) / (completion_tokens as f64)
    } else {
        100.0
    };

    Ok(D2tBuildOutput {
        table: chosen,
        train_rows: rows.len(),
        prompt_tokens,
        completion_tokens,
        covered_completion_tokens,
        completion_coverage_pct,
        nonzero_vocab_seen,
    })
}

/// Encode `nemochonk_d2t_v1` `.safetensors` with 8-byte ASCII space (`0x20`) header alignment.
pub fn encode_d2t_safetensors(out: &D2tBuildOutput, full_vocab: usize) -> Result<Vec<u8>> {
    let vocab_k = out.table.len();
    let payload_bytes = vocab_k
        .checked_mul(4)
        .ok_or_else(|| anyhow!("vocab_k byte size overflow"))?;

    let mut root = serde_json::Map::new();
    let mut meta = serde_json::Map::new();
    meta.insert(
        "completion_coverage_pct".to_string(),
        Value::String(format!("{:.3}", out.completion_coverage_pct)),
    );
    meta.insert(
        "format".to_string(),
        Value::String("nemochonk_d2t_v1".to_string()),
    );
    meta.insert(
        "full_vocab".to_string(),
        Value::String(full_vocab.to_string()),
    );
    meta.insert(
        "train_rows".to_string(),
        Value::String(out.train_rows.to_string()),
    );
    meta.insert("vocab_k".to_string(), Value::String(vocab_k.to_string()));
    root.insert("__metadata__".to_string(), Value::Object(meta));
    root.insert(
        "d2t".to_string(),
        json!({
            "dtype": "I32",
            "shape": [vocab_k],
            "data_offsets": [0, payload_bytes],
        }),
    );

    let mut header = serde_json::to_vec(&Value::Object(root))?;
    let pad = (8 - (header.len() % 8)) % 8;
    header.resize(header.len() + pad, b' ');

    let total_cap = 8usize
        .checked_add(header.len())
        .and_then(|v| v.checked_add(payload_bytes))
        .ok_or_else(|| anyhow!("safetensors buffer size overflow"))?;
    let mut buf = Vec::with_capacity(total_cap);
    buf.extend_from_slice(&(header.len() as u64).to_le_bytes());
    buf.extend_from_slice(&header);
    for &v in &out.table {
        buf.extend_from_slice(&v.to_le_bytes());
    }
    Ok(buf)
}

/// Sentinel stored in `D2tMap::t2d` for target token IDs outside the hot draft vocabulary.
pub const D2T_OOV: u32 = u32::MAX;

/// Bidirectional mapping between a compact hot draft vocabulary `[0..K)` and the full target
/// vocabulary `[0..full_vocab)`. Shared by both `nemochonk_mtp` and `glimmer::dflash2`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct D2tMap {
    /// Draft ID (`0..K`) -> target token ID (`0..full_vocab`), strictly ascending.
    pub d2t: Vec<u32>,
    /// Target token ID (`0..full_vocab`) -> draft ID (`0..K`) or `D2T_OOV`.
    pub t2d: Vec<u32>,
    pub full_vocab: usize,
}

impl D2tMap {
    /// Validate a strictly ascending `d2t` table and construct the reverse `t2d` lookup table.
    pub fn from_table(d2t: Vec<u32>, full_vocab: usize) -> Result<Self> {
        if full_vocab == 0 || full_vocab >= D2T_OOV as usize {
            bail!("d2t full_vocab {full_vocab} must be in 1..{}", D2T_OOV);
        }
        if d2t.is_empty() || d2t.len() > full_vocab {
            bail!(
                "d2t length {} must be in 1..={full_vocab}",
                d2t.len()
            );
        }
        let mut t2d = vec![D2T_OOV; full_vocab];
        for (draft_id, &target_id) in d2t.iter().enumerate() {
            let tid = target_id as usize;
            if tid >= full_vocab {
                bail!("d2t[{draft_id}] = {target_id} exceeds full_vocab={full_vocab}");
            }
            if draft_id > 0 && d2t[draft_id - 1] >= target_id {
                bail!(
                    "d2t table must be strictly ascending: d2t[{}]={} >= d2t[{draft_id}]={target_id}",
                    draft_id - 1,
                    d2t[draft_id - 1]
                );
            }
            t2d[tid] = draft_id as u32;
        }
        Ok(Self {
            d2t,
            t2d,
            full_vocab,
        })
    }

    /// Load a `d2t` table from either a `.safetensors` file (tensor `"d2t"`, `I32`/`U32`)
    /// or a raw little-endian `i32` `.bin` file.
    pub fn load(path: &Path, full_vocab: usize) -> Result<Self> {
        let raw = fs::read(path).with_context(|| format!("read d2t {}", path.display()))?;
        let is_st = path
            .extension()
            .and_then(|s| s.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("safetensors"));
        let table: Vec<u32> = if is_st {
            let st = safetensors::SafeTensors::deserialize(&raw)
                .with_context(|| format!("parse d2t safetensors {}", path.display()))?;
            let tv = st
                .tensor("d2t")
                .with_context(|| format!("missing tensor 'd2t' in {}", path.display()))?;
            if tv.shape().len() != 1 {
                bail!("d2t tensor in {} must be 1D, got shape {:?}", path.display(), tv.shape());
            }
            match tv.dtype() {
                safetensors::Dtype::I32 => tv
                    .data()
                    .chunks_exact(4)
                    .enumerate()
                    .map(|(i, c)| {
                        let v = i32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                        if v < 0 {
                            bail!("negative d2t[{i}] = {v} in {}", path.display());
                        }
                        Ok(v as u32)
                    })
                    .collect::<Result<Vec<_>>>()?,
                safetensors::Dtype::U32 => tv
                    .data()
                    .chunks_exact(4)
                    .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                    .collect(),
                other => bail!("unsupported d2t dtype {other:?} in {}", path.display()),
            }
        } else {
            if raw.len() % 4 != 0 {
                bail!(
                    "raw d2t file {} length {} is not a multiple of 4 bytes",
                    path.display(),
                    raw.len()
                );
            }
            raw.chunks_exact(4)
                .enumerate()
                .map(|(i, c)| {
                    let v = i32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                    if v < 0 {
                        bail!("negative d2t[{i}] = {v} in {}", path.display());
                    }
                    Ok(v as u32)
                })
                .collect::<Result<Vec<_>>>()?
        };
        Self::from_table(table, full_vocab)
    }

    #[inline]
    pub fn draft_vocab(&self) -> usize {
        self.d2t.len()
    }

    #[inline]
    pub fn target_to_draft(&self, target_id: u32) -> Option<u32> {
        let v = *self.t2d.get(target_id as usize)?;
        (v != D2T_OOV).then_some(v)
    }

    #[inline]
    pub fn draft_to_target(&self, draft_id: u32) -> Option<u32> {
        self.d2t.get(draft_id as usize).copied()
    }

    /// Filter a full-vocab sparse probability row using full-vocab `min_p` threshold, drop OOV
    /// tokens, remap surviving IDs into `[0..K)`, renormalize surviving in-vocab probabilities to
    /// sum to `1.0`, and return `(renormalized_in_vocab, surviving_in_vocab_mass)` where
    /// `surviving_in_vocab_mass` lies in `[0.0, 1.0]` relative to the `min_p`-filtered full-vocab
    /// target distribution.
    pub fn remap_sparse_f64_with_mass(&self, raw: &[(u32, f64)], min_p: f64) -> (Vec<(u32, f64)>, f64) {
        let max_p = raw
            .iter()
            .filter_map(|&(_, p)| (p.is_finite() && p > 0.0).then_some(p))
            .fold(0.0f64, f64::max);
        if max_p <= 0.0 {
            return (Vec::new(), 0.0);
        }
        let thresh = if min_p > 0.0 { max_p * min_p } else { 0.0 };
        let mut full_kept_sum = 0.0f64;
        let mut kept: Vec<(u32, f64)> = Vec::new();
        let mut in_vocab_sum = 0.0f64;
        for &(tid, p) in raw {
            if !p.is_finite() || p <= 0.0 || p < thresh {
                continue;
            }
            full_kept_sum += p;
            if let Some(did) = self.target_to_draft(tid) {
                kept.push((did, p));
                in_vocab_sum += p;
            }
        }
        if kept.is_empty() || in_vocab_sum <= 0.0 || full_kept_sum <= 0.0 {
            return (Vec::new(), 0.0);
        }
        let inv = 1.0 / in_vocab_sum;
        for (_, p) in &mut kept {
            *p *= inv;
        }
        let surviving_mass = (in_vocab_sum / full_kept_sum).clamp(0.0, 1.0);
        (kept, surviving_mass)
    }

    /// Filter a full-vocab sparse probability row using full-vocab `min_p` threshold, drop OOV
    /// tokens, remap surviving IDs into `[0..K)`, and renormalize to sum to `1.0`.
    /// Returns an empty vector if no in-vocab mass survives (cleanly masking OOV rows).
    pub fn remap_sparse_f64(&self, raw: &[(u32, f64)], min_p: f64) -> Vec<(u32, f64)> {
        self.remap_sparse_f64_with_mass(raw, min_p).0
    }

    /// Gather the `K` hot rows of a `[full_vocab, dim]` `Bf16Mat` into a `[K, dim]` `Bf16Mat`.
    pub fn slice_bf16_mat(&self, mat: &crate::glimmer::body::Bf16Mat) -> Result<crate::glimmer::body::Bf16Mat> {
        if mat.out_dim < self.full_vocab {
            bail!(
                "Bf16Mat rows {} < d2t full_vocab {}",
                mat.out_dim,
                self.full_vocab
            );
        }
        let dim = mat.in_dim;
        let k = self.d2t.len();
        let total_elems = k.checked_mul(dim).ok_or_else(|| anyhow!("d2t slice_bf16_mat size overflow"))?;
        let mut out = Vec::with_capacity(total_elems);
        for &tid in &self.d2t {
            let r = tid as usize;
            let start = r.checked_mul(dim).ok_or_else(|| anyhow!("d2t row offset overflow"))?;
            let end = start.checked_add(dim).ok_or_else(|| anyhow!("d2t row end overflow"))?;
            let slice = mat.data.get(start..end).ok_or_else(|| anyhow!("d2t row {r} out of bounds"))?;
            out.extend_from_slice(slice);
        }
        Ok(crate::glimmer::body::Bf16Mat::from_bf16(k, dim, out))
    }
}

fn load_rows_for_d2t(cli: &NemoChonkD2tExportCli) -> Result<Vec<D2tTokenRow>> {
    if cli.meta.is_none() && cli.rollouts.is_none() {
        bail!("provide at least one of --meta <meta.json> or --rollouts <rollouts.jsonl>");
    }
    let mut rows = Vec::new();
    if let Some(meta_path) = &cli.meta {
        let raw = fs::read_to_string(meta_path)
            .with_context(|| format!("failed reading --meta {}", meta_path.display()))?;
        let parsed: MetaJsonFile = serde_json::from_str(&raw)
            .with_context(|| format!("failed parsing --meta {}", meta_path.display()))?;
        rows.extend(parsed.rows);
    }
    if let Some(rollouts_path) = &cli.rollouts {
        let tok = match &cli.tokenizer {
            Some(p) => Some(
                tokenizers::Tokenizer::from_file(p)
                    .map_err(|e| anyhow!("failed loading tokenizer {}: {e}", p.display()))?,
            ),
            None => None,
        };
        let f = File::open(rollouts_path)
            .with_context(|| format!("failed opening --rollouts {}", rollouts_path.display()))?;
        let reader = BufReader::new(f);
        for (line_no, line_res) in reader.lines().enumerate() {
            let line = line_res?;
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            let rec: RolloutJsonLine = serde_json::from_str(trimmed).with_context(|| {
                format!(
                    "failed parsing JSONL line {} in {}",
                    line_no + 1,
                    rollouts_path.display()
                )
            })?;
            if let (Some(ids), Some(p0)) = (rec.ids, rec.p0) {
                rows.push(D2tTokenRow { ids, p0 });
            } else if let (Some(mut p_ids), Some(c_ids)) = (rec.prompt_ids, rec.completion_ids) {
                let p0 = p_ids.len();
                p_ids.extend(c_ids);
                rows.push(D2tTokenRow { ids: p_ids, p0 });
            } else if let (Some(p_txt), Some(c_txt)) = (rec.prompt_text, rec.completion_text) {
                let t = tok.as_ref().ok_or_else(|| {
                    anyhow!(
                        "line {} in {} has text fields without token IDs; pass --tokenizer <tokenizer.json>",
                        line_no + 1,
                        rollouts_path.display()
                    )
                })?;
                let p_enc = t
                    .encode(p_txt.as_str(), false)
                    .map_err(|e| anyhow!("prompt tokenize error on line {}: {e}", line_no + 1))?;
                let c_enc = t.encode(c_txt.as_str(), false).map_err(|e| {
                    anyhow!("completion tokenize error on line {}: {e}", line_no + 1)
                })?;
                let mut ids = p_enc.get_ids().to_vec();
                let p0 = ids.len();
                ids.extend_from_slice(c_enc.get_ids());
                rows.push(D2tTokenRow { ids, p0 });
            } else {
                bail!(
                    "line {} in {} missing (ids,p0), (prompt_ids,completion_ids), or (prompt_text,completion_text)",
                    line_no + 1,
                    rollouts_path.display()
                );
            }
        }
    }
    if rows.is_empty() {
        bail!("zero token rows loaded from input file(s)");
    }
    Ok(rows)
}

fn validate_output_stem(stem: &str) -> Result<()> {
    if stem.is_empty()
        || stem.contains('/')
        || stem.contains('\\')
        || stem.contains('\0')
    {
        bail!("invalid --stem {stem:?}: must be a non-empty plain filename stem without path separators");
    }
    let comps: Vec<Component<'_>> = Path::new(stem).components().collect();
    if comps.len() != 1 || !matches!(comps[0], Component::Normal(_)) {
        bail!("invalid --stem {stem:?}: path traversal or non-normal components are forbidden");
    }
    Ok(())
}

pub fn run_nemochonk_d2t_export_cli(cli: NemoChonkD2tExportCli) -> Result<Value> {
    validate_output_stem(&cli.stem)?;
    let rows = load_rows_for_d2t(&cli)?;
    let out = build_d2t_table(
        &rows,
        cli.vocab_k,
        cli.full_vocab,
        cli.reserve_special,
        cli.completion_weight,
    )?;

    fs::create_dir_all(&cli.out_dir)
        .with_context(|| format!("failed creating {}", cli.out_dir.display()))?;

    let bin_cap = out
        .table
        .len()
        .checked_mul(4)
        .ok_or_else(|| anyhow!("d2t binary buffer size overflow"))?;
    let mut bin_bytes = Vec::with_capacity(bin_cap);
    for &v in &out.table {
        bin_bytes.extend_from_slice(&v.to_le_bytes());
    }
    let st_bytes = encode_d2t_safetensors(&out, cli.full_vocab)?;

    let bin_path = cli.out_dir.join(format!("{}.bin", cli.stem));
    let st_path = cli.out_dir.join(format!("{}.safetensors", cli.stem));
    fs::write(&bin_path, &bin_bytes)
        .with_context(|| format!("failed writing {}", bin_path.display()))?;
    fs::write(&st_path, &st_bytes)
        .with_context(|| format!("failed writing {}", st_path.display()))?;

    Ok(json!({
        "status": "ok",
        "format": "nemochonk_d2t_v1",
        "vocab_k": cli.vocab_k,
        "full_vocab": cli.full_vocab,
        "reserve_special": cli.reserve_special.min(cli.vocab_k).min(cli.full_vocab),
        "completion_weight": cli.completion_weight,
        "train_rows": out.train_rows,
        "prompt_tokens": out.prompt_tokens,
        "completion_tokens": out.completion_tokens,
        "covered_completion_tokens": out.covered_completion_tokens,
        "completion_coverage_pct": (out.completion_coverage_pct * 1000.0).round() / 1000.0,
        "nonzero_vocab_seen": out.nonzero_vocab_seen,
        "bin_path": bin_path,
        "bin_bytes": bin_bytes.len(),
        "bin_sha256": sha256_hex(&bin_bytes),
        "safetensors_path": st_path,
        "safetensors_bytes": st_bytes.len(),
        "safetensors_sha256": sha256_hex(&st_bytes),
    }))
}

// ============================================================================
// Minimal Pure-Rust HTTP/1.1 Client (JSON GET/POST + Streaming SSE)
// ============================================================================

const MAX_HTTP_HEADER_LINE_BYTES: usize = 16 * 1024;
const MAX_HTTP_HEADERS: usize = 128;
const MAX_HTTP_BODY_BYTES: usize = 64 * 1024 * 1024;
const MAX_SSE_LINE_BYTES: usize = 16 * 1024 * 1024;

fn has_forbidden_http_token_chars(s: &str) -> bool {
    s.bytes()
        .any(|b| b.is_ascii_control() || b.is_ascii_whitespace())
}

#[derive(Clone, Debug)]
struct ParsedHttpUrl {
    host_header: String,
    connect_addr: String,
    path_and_query: String,
}

impl ParsedHttpUrl {
    fn parse(raw: &str) -> Result<Self> {
        let rest = raw
            .strip_prefix("http://")
            .ok_or_else(|| anyhow!("only http:// URLs are supported (got {raw:?})"))?;
        let (authority, tail) = match rest.find('/') {
            Some(idx) => (&rest[..idx], &rest[idx..]),
            None => (rest, "/"),
        };
        if authority.is_empty() {
            bail!("empty authority in URL {raw:?}");
        }
        if has_forbidden_http_token_chars(authority) || has_forbidden_http_token_chars(tail) {
            bail!("URL contains forbidden control or whitespace characters: {raw:?}");
        }
        let connect_addr = if authority.starts_with('[') {
            let Some(close_idx) = authority.find(']') else {
                bail!("malformed IPv6 authority in URL {raw:?}");
            };
            let after = &authority[close_idx + 1..];
            if after.is_empty() {
                format!("{authority}:80")
            } else if after.starts_with(':') {
                authority.to_string()
            } else {
                bail!("malformed IPv6 port suffix in URL {raw:?}");
            }
        } else if authority.contains(':') {
            authority.to_string()
        } else {
            format!("{authority}:80")
        };
        Ok(Self {
            host_header: authority.to_string(),
            connect_addr,
            path_and_query: tail.to_string(),
        })
    }

    fn with_path(&self, new_path: &str) -> Self {
        assert!(
            new_path.starts_with('/') && !has_forbidden_http_token_chars(new_path),
            "invalid internal HTTP request path: {new_path:?}"
        );
        Self {
            host_header: self.host_header.clone(),
            connect_addr: self.connect_addr.clone(),
            path_and_query: new_path.to_string(),
        }
    }
}

fn connect_tcp(addr: &str, timeout: Duration) -> Result<TcpStream> {
    let sock_addr = addr
        .to_socket_addrs()
        .with_context(|| format!("failed resolving {addr}"))?
        .next()
        .ok_or_else(|| anyhow!("no socket address resolved for {addr}"))?;
    let stream = TcpStream::connect_timeout(&sock_addr, timeout)
        .with_context(|| format!("failed connecting to {sock_addr}"))?;
    let _ = stream.set_nodelay(true);
    let _ = stream.set_read_timeout(Some(timeout));
    let _ = stream.set_write_timeout(Some(timeout));
    Ok(stream)
}

fn read_bounded_line<R: BufRead>(reader: &mut R, max_bytes: usize) -> Result<Option<String>> {
    let mut buf = Vec::new();
    let limit = (max_bytes as u64)
        .checked_add(1)
        .ok_or_else(|| anyhow!("line limit overflow"))?;
    let n = reader.by_ref().take(limit).read_until(b'\n', &mut buf)?;
    if n == 0 {
        return Ok(None);
    }
    if buf.len() > max_bytes || (buf.len() == max_bytes && !buf.ends_with(b"\n")) {
        bail!("HTTP line exceeded maximum length of {max_bytes} bytes");
    }
    Ok(Some(String::from_utf8_lossy(&buf).into_owned()))
}

fn read_http_headers<R: BufRead>(reader: &mut R) -> Result<(u16, BTreeMap<String, String>)> {
    let Some(status_line) = read_bounded_line(reader, MAX_HTTP_HEADER_LINE_BYTES)? else {
        bail!("unexpected EOF reading HTTP status line");
    };
    let parts: Vec<&str> = status_line.split_whitespace().collect();
    if parts.len() < 2 {
        bail!("malformed HTTP status line: {status_line:?}");
    }
    let code: u16 = parts[1]
        .parse()
        .with_context(|| format!("invalid HTTP status code in {status_line:?}"))?;

    let mut headers = BTreeMap::new();
    let mut header_count = 0usize;
    loop {
        let Some(line) = read_bounded_line(reader, MAX_HTTP_HEADER_LINE_BYTES)? else {
            break;
        };
        if line == "\r\n" || line == "\n" {
            break;
        }
        header_count += 1;
        if header_count > MAX_HTTP_HEADERS {
            bail!("HTTP response exceeded maximum header count ({MAX_HTTP_HEADERS})");
        }
        if let Some((k, v)) = line.split_once(':') {
            headers.insert(k.trim().to_ascii_lowercase(), v.trim().to_string());
        }
    }
    Ok((code, headers))
}

fn read_exact_capped<R: Read>(reader: &mut R, out: &mut Vec<u8>, want: usize) -> Result<()> {
    let mut remaining = want;
    let mut scratch = [0u8; 8192];
    while remaining > 0 {
        let step = remaining.min(scratch.len());
        let n = reader.read(&mut scratch[..step])?;
        if n == 0 {
            bail!("unexpected EOF reading HTTP body ({remaining} bytes remaining)");
        }
        out.extend_from_slice(&scratch[..n]);
        remaining -= n;
    }
    Ok(())
}

fn read_http_body<R: BufRead>(
    reader: &mut R,
    headers: &BTreeMap<String, String>,
) -> Result<Vec<u8>> {
    if headers
        .get("transfer-encoding")
        .map(|v| v.to_ascii_lowercase().contains("chunked"))
        .unwrap_or(false)
    {
        let mut out = Vec::new();
        loop {
            let Some(size_line) = read_bounded_line(reader, MAX_HTTP_HEADER_LINE_BYTES)? else {
                bail!("unexpected EOF reading HTTP chunk size line");
            };
            let hex_part = size_line
                .trim()
                .split(';')
                .next()
                .unwrap_or("")
                .trim();
            if hex_part.is_empty() {
                bail!("malformed empty HTTP chunk size line");
            }
            let chunk_len = usize::from_str_radix(hex_part, 16)
                .with_context(|| format!("invalid chunk size {size_line:?}"))?;
            if chunk_len == 0 {
                for _ in 0..=MAX_HTTP_HEADERS {
                    match read_bounded_line(reader, MAX_HTTP_HEADER_LINE_BYTES)? {
                        None => break,
                        Some(t) if t == "\r\n" || t == "\n" => break,
                        Some(_) => {}
                    }
                }
                break;
            }
            let new_total = out
                .len()
                .checked_add(chunk_len)
                .ok_or_else(|| anyhow!("HTTP chunked body size overflow"))?;
            if new_total > MAX_HTTP_BODY_BYTES {
                bail!("HTTP chunked body exceeded max cap ({MAX_HTTP_BODY_BYTES} bytes)");
            }
            read_exact_capped(reader, &mut out, chunk_len)?;
            let mut crlf = [0u8; 2];
            reader
                .read_exact(&mut crlf)
                .context("unexpected EOF reading chunk terminator CRLF")?;
            if crlf != *b"\r\n" {
                bail!("malformed HTTP chunk terminator (expected CRLF)");
            }
        }
        return Ok(out);
    }

    if let Some(cl_str) = headers.get("content-length") {
        let cl: usize = cl_str
            .parse()
            .with_context(|| format!("invalid Content-Length {cl_str:?}"))?;
        if cl > MAX_HTTP_BODY_BYTES {
            bail!("HTTP Content-Length {cl} exceeds max cap ({MAX_HTTP_BODY_BYTES} bytes)");
        }
        let mut out = Vec::new();
        read_exact_capped(reader, &mut out, cl)?;
        return Ok(out);
    }

    let mut out = Vec::new();
    let limit = (MAX_HTTP_BODY_BYTES as u64) + 1;
    reader.by_ref().take(limit).read_to_end(&mut out)?;
    if out.len() > MAX_HTTP_BODY_BYTES {
        bail!("HTTP response body exceeded max cap ({MAX_HTTP_BODY_BYTES} bytes)");
    }
    Ok(out)
}

fn http_get_json(url: &ParsedHttpUrl, timeout: Duration) -> Result<Value> {
    let mut stream = connect_tcp(&url.connect_addr, timeout)?;
    let req = format!(
        "GET {} HTTP/1.1\r\nHost: {}\r\nAccept: application/json\r\nConnection: close\r\n\r\n",
        url.path_and_query, url.host_header
    );
    stream.write_all(req.as_bytes())?;
    stream.flush()?;

    let mut reader = BufReader::new(stream);
    let (code, headers) = read_http_headers(&mut reader)?;
    let body = read_http_body(&mut reader, &headers)?;
    if !(200..300).contains(&code) {
        bail!(
            "GET {} returned HTTP {}: {}",
            url.path_and_query,
            code,
            String::from_utf8_lossy(&body)
        );
    }
    serde_json::from_slice(&body).context("failed parsing JSON response")
}

fn http_post_json(url: &ParsedHttpUrl, payload: &Value, timeout: Duration) -> Result<Value> {
    let body_bytes = serde_json::to_vec(payload)?;
    let mut stream = connect_tcp(&url.connect_addr, timeout)?;
    let req = format!(
        "POST {} HTTP/1.1\r\nHost: {}\r\nContent-Type: application/json\r\nAccept: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        url.path_and_query,
        url.host_header,
        body_bytes.len()
    );
    stream.write_all(req.as_bytes())?;
    stream.write_all(&body_bytes)?;
    stream.flush()?;

    let mut reader = BufReader::new(stream);
    let (code, headers) = read_http_headers(&mut reader)?;
    let resp_bytes = read_http_body(&mut reader, &headers)?;
    if !(200..300).contains(&code) {
        bail!(
            "POST {} returned HTTP {}: {}",
            url.path_and_query,
            code,
            String::from_utf8_lossy(&resp_bytes)
        );
    }
    serde_json::from_slice(&resp_bytes).context("failed parsing POST JSON response")
}

/// Read next logical line from either a chunked or unchunked HTTP response stream.
struct HttpLineStream<R: BufRead> {
    reader: R,
    chunked: bool,
    chunk_rem: usize,
    eof: bool,
}

impl<R: BufRead> HttpLineStream<R> {
    fn new(reader: R, chunked: bool) -> Self {
        Self {
            reader,
            chunked,
            chunk_rem: 0,
            eof: false,
        }
    }

    fn read_byte(&mut self) -> Result<Option<u8>> {
        if self.eof {
            return Ok(None);
        }
        if !self.chunked {
            let mut b = [0u8; 1];
            match self.reader.read(&mut b)? {
                0 => {
                    self.eof = true;
                    Ok(None)
                }
                _ => Ok(Some(b[0])),
            }
        } else {
            if self.chunk_rem == 0 {
                let Some(size_line) =
                    read_bounded_line(&mut self.reader, MAX_HTTP_HEADER_LINE_BYTES)?
                else {
                    self.eof = true;
                    return Ok(None);
                };
                let hex_part = size_line
                    .trim()
                    .split(';')
                    .next()
                    .unwrap_or("")
                    .trim();
                if hex_part.is_empty() {
                    bail!("malformed empty SSE chunk size line");
                }
                let len = usize::from_str_radix(hex_part, 16)
                    .with_context(|| format!("invalid SSE chunk header {size_line:?}"))?;
                if len == 0 {
                    self.eof = true;
                    return Ok(None);
                }
                if len > MAX_HTTP_BODY_BYTES {
                    bail!("SSE chunk size {len} exceeds max cap ({MAX_HTTP_BODY_BYTES} bytes)");
                }
                self.chunk_rem = len;
            }
            let mut b = [0u8; 1];
            self.reader
                .read_exact(&mut b)
                .context("unexpected EOF inside SSE HTTP chunk")?;
            self.chunk_rem -= 1;
            if self.chunk_rem == 0 {
                let mut crlf = [0u8; 2];
                self.reader
                    .read_exact(&mut crlf)
                    .context("unexpected EOF reading SSE chunk terminator CRLF")?;
                if crlf != *b"\r\n" {
                    bail!("malformed SSE HTTP chunk terminator (expected CRLF)");
                }
            }
            Ok(Some(b[0]))
        }
    }

    fn next_line(&mut self) -> Result<Option<String>> {
        if self.eof {
            return Ok(None);
        }
        let mut buf = Vec::new();
        while let Some(b) = self.read_byte()? {
            if b == b'\n' {
                if buf.last() == Some(&b'\r') {
                    buf.pop();
                }
                return Ok(Some(String::from_utf8_lossy(&buf).into_owned()));
            }
            if buf.len() >= MAX_SSE_LINE_BYTES {
                bail!("SSE line exceeded max cap ({MAX_SSE_LINE_BYTES} bytes)");
            }
            buf.push(b);
        }
        if buf.is_empty() {
            Ok(None)
        } else {
            if buf.last() == Some(&b'\r') {
                buf.pop();
            }
            Ok(Some(String::from_utf8_lossy(&buf).into_owned()))
        }
    }
}

// ============================================================================
// 2. `nemochonk-collect-rollouts` — Stratified 2,600-Prompt Rollout Suite
// ============================================================================

/// Collect or export stratified Mistral 5 NemoChonk-Nano rollouts (`2,500` train + `100` val)
/// with model-card sampling (`temp=1.0, top_p=1.0, min_p=0.005`) and polite host idle gating.
#[derive(Args, Debug, Clone)]
pub struct NemoChonkCollectRolloutsCli {
    /// Output directory for `val_prompts_v1.jsonl`, `train_prompts_v1.jsonl`, and `rollouts_v1.jsonl`.
    #[arg(long)]
    pub out_dir: PathBuf,

    /// Repeatable target seat descriptor: `<label>=<http://host:port>[,<http://companion:port>]`.
    #[arg(long = "host")]
    pub hosts: Vec<String>,

    /// Maximum concurrent rollout requests per target host.
    #[arg(long, default_value_t = 2)]
    pub concurrency_per_host: usize,

    /// Stratified training prompt count.
    #[arg(long, default_value_t = 2_500)]
    pub train_count: usize,

    /// Stratified held-out validation prompt count (strictly disjoint `prompt_id`s from train).
    #[arg(long, default_value_t = 100)]
    pub val_count: usize,

    /// Deterministic PRNG seed for prompt synthesis and train/val split.
    #[arg(long, default_value_t = 20_261_228)]
    pub seed: u64,

    /// Model-card sampling temperature.
    #[arg(long, default_value_t = 1.0)]
    pub temperature: f64,

    /// Model-card nucleus top-p.
    #[arg(long, default_value_t = 1.0)]
    pub top_p: f64,

    /// Model-card min-p floor.
    #[arg(long, default_value_t = 0.005)]
    pub min_p: f64,

    /// Optional server `thinking_answer_room` reserve tokens so `[THINK]` never truncates answers.
    #[arg(long)]
    pub thinking_answer_room: Option<usize>,

    /// Optional `tokenizer.json` to attach `prompt_ids`, `completion_ids`, `ids`, and `p0` inline.
    #[arg(long)]
    pub tokenizer: Option<PathBuf>,

    /// Per-request HTTP read timeout in seconds.
    #[arg(long, default_value_t = 300)]
    pub timeout_s: u64,

    /// Emit deterministic `train_prompts_v1.jsonl` and `val_prompts_v1.jsonl` without HTTP calls.
    #[arg(long, default_value_t = false)]
    pub dry_run: bool,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RolloutChatMessage {
    pub role: String,
    pub content: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_call_id: Option<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct StratifiedPromptSpec {
    pub prompt_id: String,
    pub category: String,
    pub effort: String,
    pub max_tokens: usize,
    pub system_prompt: String,
    pub messages: Vec<RolloutChatMessage>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tools: Option<Value>,
    pub prompt_text: String,
}

/// Render exact Mistral 5 Tekken wire-format prompt text (`<s>[SYSTEM_PROMPT]...[/INST]`).
pub fn render_mistral5_prompt_text(
    system_prompt: &str,
    messages: &[RolloutChatMessage],
    tools: Option<&Value>,
) -> String {
    let mut out = String::from("<s>");
    if !system_prompt.is_empty() {
        out.push_str("[SYSTEM_PROMPT]");
        out.push_str(system_prompt);
        out.push_str("[/SYSTEM_PROMPT]");
    }
    if let Some(t) = tools {
        out.push_str("[AVAILABLE_TOOLS]");
        out.push_str(&serde_json::to_string(t).unwrap_or_else(|_| "[]".to_string()));
        out.push_str("[/AVAILABLE_TOOLS]");
    }
    for m in messages {
        match m.role.as_str() {
            "user" => {
                out.push_str("[INST]");
                out.push_str(&m.content);
                out.push_str("[/INST]");
            }
            "assistant" => {
                out.push_str(&m.content);
                out.push_str("</s>");
            }
            "tool" => {
                out.push_str("[TOOL_RESULTS]");
                out.push_str(&m.content);
                out.push_str("[/TOOL_RESULTS]");
            }
            _ => {
                out.push_str("[INST]");
                out.push_str(&m.content);
                out.push_str("[/INST]");
            }
        }
    }
    out
}

/// Render exact Mistral 5 Tekken completion wire text (`[THINK]...[/THINK]...</s>`).
pub fn render_mistral5_completion_text(
    reasoning_content: Option<&str>,
    content: &str,
    tool_calls: Option<&Value>,
) -> String {
    let mut out = String::new();
    if let Some(r) = reasoning_content {
        if !r.is_empty() {
            out.push_str("[THINK]");
            out.push_str(r);
            out.push_str("[/THINK]");
        }
    }
    if let Some(tc_arr) = tool_calls.and_then(|v| v.as_array()) {
        for tc in tc_arr {
            let fn_obj = tc.get("function").unwrap_or(tc);
            let name = fn_obj
                .get("name")
                .and_then(|v| v.as_str())
                .unwrap_or("tool");
            let args = match fn_obj.get("arguments") {
                Some(Value::String(s)) => s.clone(),
                Some(other) => serde_json::to_string(other).unwrap_or_else(|_| "{}".to_string()),
                None => "{}".to_string(),
            };
            out.push_str("[TOOL_CALLS]");
            out.push_str(name);
            out.push_str("[ARGS]");
            out.push_str(&args);
        }
    }
    out.push_str(content);
    out.push_str("</s>");
    out
}

/// Build the deterministic 9-category stratified prompt corpus and split strictly by `prompt_id`.
pub fn generate_stratified_prompts(
    train_count: usize,
    val_count: usize,
    seed: u64,
) -> (Vec<StratifiedPromptSpec>, Vec<StratifiedPromptSpec>) {
    let total = train_count + val_count;
    // Canonical 2,600-prompt weights: 900 code, 350 code_edit, 300 systems, 250 math,
    // 250 tool_call, 150 json, 150 multiturn, 100 prose, 150 long_ctx.
    let weights: [(&str, usize); 9] = [
        ("code", 900),
        ("code_edit", 350),
        ("systems", 300),
        ("math", 250),
        ("tool_call", 250),
        ("json", 150),
        ("multiturn", 150),
        ("prose", 100),
        ("long_ctx", 150),
    ];
    let weight_sum: usize = weights.iter().map(|(_, w)| *w).sum();

    let mut counts = Vec::with_capacity(weights.len());
    let mut assigned = 0usize;
    for (i, (cat, w)) in weights.iter().enumerate() {
        let c = if i + 1 == weights.len() {
            total.saturating_sub(assigned)
        } else {
            ((total * (*w)) / weight_sum).min(total.saturating_sub(assigned))
        };
        assigned += c;
        counts.push((*cat, c));
    }

    let langs = ["rust", "cpp", "python", "typescript", "go", "sql"];
    let ds_topics = [
        "lock-free ring buffer with power-of-two masking",
        "B-tree page split with prefix key compression",
        "radix-256 LSD stable integer sort",
        "arena-backed generational slot map",
        "streaming CRC32C and SHA-256 chunk verifier",
        "bounded work-stealing deque with ticket fairness",
        "SIMD-friendly CSR sparse matrix-vector multiply",
        "LRU+LFU segmented page cache with O(1) promotion",
    ];
    let sys_topics = [
        "PCIe peer-to-peer DMA doorbell ordering under relaxed memory models",
        "Wave32 register pressure vs LDS bank conflicts in fused RoPE+KV kernels",
        "Linux io_uring submission batching with fixed buffers and zero-copy send",
        "NUMA-aware slab allocator fragmentation bounds under zipfian object lifetimes",
        "QUIC congestion window recovery after burst packet reordering",
        "MVCC snapshot isolation garbage collection watermarks under long readers",
    ];
    let math_topics = [
        "closed-form spectral radius of a symmetric tridiagonal Toeplitz matrix",
        "KL divergence bound under rank-k orthogonal projection of logits",
        "optimal block size minimizing memory traffic for tiled Cholesky factorization",
        "Chernoff concentration bound for importance-sampled token acceptance rates",
        "stationary distribution of a birth-death Markov chain with bounded queue",
        "Lagrange multiplier solution for mixed bit-width variance allocation",
    ];

    let mut rng = DetRng::from_seed(seed);
    let mut all = Vec::with_capacity(total);
    let mut global_idx = 0usize;

    for (base_cat, cat_n) in counts {
        for local_i in 0..cat_n {
            let roll = rng.gen_usize(100);
            let (effort, mut max_tokens) = if roll < 40 {
                ("low", 384usize)
            } else if roll < 80 {
                ("high", 512usize)
            } else {
                ("max", 768usize)
            };
            if base_cat == "long_ctx" && max_tokens > 512 {
                max_tokens = 512;
            }

            let system_prompt = format!(
                "You are a precise technical assistant. Reasoning effort: {effort}."
            );
            let mut tools: Option<Value> = None;
            let mut messages = Vec::new();
            let category: String;

            match base_cat {
                "code" => {
                    let lang = langs[(local_i + rng.gen_usize(langs.len())) % langs.len()];
                    category = format!("code_{lang}");
                    let topic = ds_topics[(local_i + global_idx) % ds_topics.len()];
                    let cap = 64 * (1 + (local_i % 16));
                    messages.push(RolloutChatMessage {
                        role: "user".to_string(),
                        content: format!(
                            "Implement a self-contained `{lang}` module (#{global_idx}) for a {topic} \
                             supporting capacity {cap}, deterministic error handling, and an inline unit test."
                        ),
                        name: None,
                        tool_call_id: None,
                    });
                }
                "code_edit" => {
                    category = "code_edit".to_string();
                    let bug_shift = 3 + (local_i % 13);
                    messages.push(RolloutChatMessage {
                        role: "user".to_string(),
                        content: format!(
                            "Review and patch bug #{global_idx} in this Rust slice chunker where \
                             tail elements are dropped when `len % {bug_shift} != 0`:\n\
                             ```rust\npub fn chunk_sum(xs: &[i64]) -> Vec<i64> {{\n    \
                             let mut out = Vec::new();\n    let n = xs.len() / {bug_shift};\n    \
                             for c in 0..n {{\n        out.push(xs[c*{bug_shift}..(c+1)*{bug_shift}].iter().sum());\n    }}\n    out\n}}\n```\n\
                             Provide the fixed function and explain the boundary invariant."
                        ),
                        name: None,
                        tool_call_id: None,
                    });
                }
                "systems" => {
                    category = "systems".to_string();
                    let topic = sys_topics[local_i % sys_topics.len()];
                    let budget_us = 50 + (local_i % 20) * 25;
                    messages.push(RolloutChatMessage {
                        role: "user".to_string(),
                        content: format!(
                            "Case #{global_idx}: Analyze {topic} under a strict p99 latency budget \
                             of {budget_us} us. Give concrete hardware/kernel trade-offs and failure modes."
                        ),
                        name: None,
                        tool_call_id: None,
                    });
                }
                "math" => {
                    category = "math".to_string();
                    let topic = math_topics[local_i % math_topics.len()];
                    let dim = 8 + (local_i % 24);
                    messages.push(RolloutChatMessage {
                        role: "user".to_string(),
                        content: format!(
                            "Problem #{global_idx}: Derive the {topic} for dimension n={dim}, \
                             verify the boundary case n=2, and state the final expression cleanly."
                        ),
                        name: None,
                        tool_call_id: None,
                    });
                }
                "tool_call" => {
                    category = "tool_call".to_string();
                    tools = Some(json!([
                        {
                            "type": "function",
                            "function": {
                                "name": "query_metrics",
                                "description": "Fetch latency and throughput telemetry for a service shard.",
                                "parameters": {
                                    "type": "object",
                                    "properties": {
                                        "shard": {"type": "string"},
                                        "window_s": {"type": "integer"}
                                    },
                                    "required": ["shard", "window_s"]
                                }
                            }
                        }
                    ]));
                    let shard = format!("shard-{:02}", local_i % 32);
                    let win = 60 * (1 + (local_i % 10));
                    messages.push(RolloutChatMessage {
                        role: "user".to_string(),
                        content: format!(
                            "Check telemetry on `{shard}` over the last {win} seconds (incident #{global_idx}) and summarize whether p99 exceeds 120 ms."
                        ),
                        name: None,
                        tool_call_id: None,
                    });
                    if local_i % 2 == 1 {
                        messages.push(RolloutChatMessage {
                            role: "assistant".to_string(),
                            content: format!(
                                "[TOOL_CALLS]query_metrics[ARGS]{{\"shard\":\"{shard}\",\"window_s\":{win}}}"
                            ),
                            name: None,
                            tool_call_id: None,
                        });
                        messages.push(RolloutChatMessage {
                            role: "tool".to_string(),
                            content: format!(
                                "{{\"shard\":\"{shard}\",\"p50_ms\":18.4,\"p99_ms\":{},\"rps\":412.0}}",
                                95 + (local_i % 60)
                            ),
                            name: Some("query_metrics".to_string()),
                            tool_call_id: Some(format!("call_{global_idx}")),
                        });
                    }
                }
                "json" => {
                    category = "json".to_string();
                    let services = 2 + (local_i % 4);
                    messages.push(RolloutChatMessage {
                        role: "user".to_string(),
                        content: format!(
                            "Emit strictly valid JSON (schema #{global_idx}, no markdown fences) with keys \
                             `plan_id` (string), `quorum` (integer), and `nodes` (array of {services} objects \
                             each containing `id`, `role`, and `weight_mib`)."
                        ),
                        name: None,
                        tool_call_id: None,
                    });
                }
                "multiturn" => {
                    category = "multiturn".to_string();
                    let batch = 16 * (1 + (local_i % 8));
                    messages.push(RolloutChatMessage {
                        role: "user".to_string(),
                        content: format!(
                            "Session #{global_idx}: Propose a compact binary frame header for batch size {batch} with magic, version, byte length, and CRC32."
                        ),
                        name: None,
                        tool_call_id: None,
                    });
                    messages.push(RolloutChatMessage {
                        role: "assistant".to_string(),
                        content: "Use a 16-byte little-endian header: `magic: u32`, `version: u16`, `flags: u16`, `payload_len: u32`, `crc32c: u32`.".to_string(),
                        name: None,
                        tool_call_id: None,
                    });
                    messages.push(RolloutChatMessage {
                        role: "user".to_string(),
                        content: "Now write the zero-copy Rust parser and encoder for that exact 16-byte header, rejecting unknown versions.".to_string(),
                        name: None,
                        tool_call_id: None,
                    });
                }
                "prose" => {
                    category = "prose".to_string();
                    messages.push(RolloutChatMessage {
                        role: "user".to_string(),
                        content: format!(
                            "Write a clear, concrete 2-paragraph architecture note (#{global_idx}) explaining \
                             why resumable prefill chunking keeps interactive token generation smooth while reading large documents."
                        ),
                        name: None,
                        tool_call_id: None,
                    });
                }
                _ => {
                    category = "long_ctx".to_string();
                    let mut ctx_doc = String::with_capacity(6_000);
                    let target_key = format!("ANCHOR_KEY_{global_idx:04}");
                    let target_val = 10_000 + (global_idx * 37) % 89_999;
                    for sec in 0..24 {
                        if sec == (local_i % 24) {
                            ctx_doc.push_str(&format!(
                                "## Ledger Section {sec}\n- `{target_key}` = `{target_val}` (authoritative active threshold)\n"
                            ));
                        } else {
                            ctx_doc.push_str(&format!(
                                "## Ledger Section {sec}\n- ` background_metric_{global_idx}_{sec} ` = `{}`\n- status: nominalchecksum={}\n",
                                (sec + 1) * 131 + local_i,
                                (sec * 977 + global_idx) % 65536
                            ));
                        }
                    }
                    messages.push(RolloutChatMessage {
                        role: "user".to_string(),
                        content: format!(
                            "{ctx_doc}\nRetrieve the exact integer assigned to `{target_key}`, cite its section number, and compute `{target_key} * 3`."
                        ),
                        name: None,
                        tool_call_id: None,
                    });
                }
            }

            let prompt_text =
                render_mistral5_prompt_text(&system_prompt, &messages, tools.as_ref());
            all.push(StratifiedPromptSpec {
                prompt_id: format!("nc_v1_{global_idx:05}"),
                category,
                effort: effort.to_string(),
                max_tokens,
                system_prompt,
                messages,
                tools,
                prompt_text,
            });
            global_idx += 1;
        }
    }

    rng.shuffle(&mut all);
    let val_specs: Vec<StratifiedPromptSpec> = all.drain(..val_count.min(all.len())).collect();
    let train_specs = all;
    (train_specs, val_specs)
}

#[derive(Clone, Debug)]
struct HostEndpoint {
    label: String,
    nano_base: ParsedHttpUrl,
    companion_base: Option<ParsedHttpUrl>,
}

impl HostEndpoint {
    fn parse(spec: &str) -> Result<Self> {
        let (label, urls) = match spec.split_once('=') {
            Some((l, u)) => (l.trim().to_string(), u.trim()),
            None => ("seat0".to_string(), spec.trim()),
        };
        let mut parts = urls.splitn(2, ',');
        let nano_raw = parts
            .next()
            .ok_or_else(|| anyhow!("missing Nano URL in --host {spec:?}"))?
            .trim();
        let companion_base = match parts.next() {
            Some(c) if !c.trim().is_empty() => Some(ParsedHttpUrl::parse(c.trim())?),
            _ => None,
        };
        Ok(Self {
            label,
            nano_base: ParsedHttpUrl::parse(nano_raw)?,
            companion_base,
        })
    }

    /// Polite idle gate: ensures optional companion service is completely idle and Nano has no
    /// external busy slots outside our own live `active_inflight` requests. Fails closed on
    /// probe errors/timeouts so overloaded hosts are never intruded upon.
    fn wait_until_polite(&self, active_inflight: &AtomicUsize) -> Result<()> {
        let poll_timeout = Duration::from_secs(5);
        for attempt in 0..120 {
            let companion_idle = match &self.companion_base {
                None => true,
                Some(comp) => match http_get_json(&comp.with_path("/health"), poll_timeout) {
                    Ok(h) => {
                        let sp = h
                            .get("slots_processing")
                            .and_then(|v| v.as_u64())
                            .unwrap_or(0);
                        let qd = h.get("queue_depth").and_then(|v| v.as_u64()).unwrap_or(0);
                        sp == 0 && qd == 0
                    }
                    Err(_) => false,
                },
            };

            let nano_clear = match http_get_json(&self.nano_base.with_path("/slots"), poll_timeout)
            {
                Ok(slots_val) => match slots_val.as_array() {
                    Some(arr) => {
                        let busy = arr
                            .iter()
                            .filter(|s| {
                                s.get("is_processing")
                                    .and_then(|v| v.as_bool())
                                    .unwrap_or(false)
                                    || s.get("state").and_then(|v| v.as_u64()).unwrap_or(0) != 0
                            })
                            .count();
                        busy <= active_inflight.load(Ordering::SeqCst)
                    }
                    None => false,
                },
                Err(_) => false,
            };

            if companion_idle && nano_clear {
                return Ok(());
            }
            if attempt == 119 {
                bail!(
                    "host {} remained busy or unreachable for >120s; backing off politely",
                    self.label
                );
            }
            thread::sleep(Duration::from_secs(1));
        }
        Ok(())
    }
}

fn write_jsonl_specs(path: &Path, specs: &[StratifiedPromptSpec]) -> Result<()> {
    let mut f = File::create(path)
        .with_context(|| format!("failed creating {}", path.display()))?;
    for s in specs {
        serde_json::to_writer(&mut f, s)?;
        f.write_all(b"\n")?;
    }
    f.flush()?;
    Ok(())
}

pub fn run_nemochonk_collect_rollouts_cli(cli: NemoChonkCollectRolloutsCli) -> Result<Value> {
    if cli.concurrency_per_host == 0 {
        bail!("--concurrency-per-host must be >= 1");
    }
    fs::create_dir_all(&cli.out_dir)
        .with_context(|| format!("failed creating {}", cli.out_dir.display()))?;

    let (train_specs, val_specs) =
        generate_stratified_prompts(cli.train_count, cli.val_count, cli.seed);

    // Hard guarantee: zero `prompt_id` overlap between train and held-out validation!
    let val_ids: HashSet<&str> = val_specs.iter().map(|s| s.prompt_id.as_str()).collect();
    for tr in &train_specs {
        if val_ids.contains(tr.prompt_id.as_str()) {
            bail!("train/val leakage detected for prompt_id={}", tr.prompt_id);
        }
    }

    let val_path = cli.out_dir.join("val_prompts_v1.jsonl");
    let train_manifest_path = cli.out_dir.join("train_prompts_v1.jsonl");
    write_jsonl_specs(&val_path, &val_specs)?;
    write_jsonl_specs(&train_manifest_path, &train_specs)?;

    let mut cat_hist: BTreeMap<String, usize> = BTreeMap::new();
    for s in &train_specs {
        *cat_hist.entry(s.category.clone()).or_insert(0) += 1;
    }

    if cli.dry_run {
        return Ok(json!({
            "status": "dry_run_ok",
            "train_prompts": train_specs.len(),
            "val_prompts": val_specs.len(),
            "disjoint_prompt_ids": true,
            "train_category_counts": cat_hist,
            "val_prompts_path": val_path,
            "train_prompts_path": train_manifest_path,
        }));
    }

    if cli.hosts.is_empty() {
        bail!("pass at least one --host <label=http://host:port> (or use --dry-run)");
    }
    let endpoints: Vec<HostEndpoint> = cli
        .hosts
        .iter()
        .map(|h| HostEndpoint::parse(h))
        .collect::<Result<Vec<_>>>()?;

    let tok = match &cli.tokenizer {
        Some(p) => Some(Arc::new(
            tokenizers::Tokenizer::from_file(p)
                .map_err(|e| anyhow!("failed loading tokenizer {}: {e}", p.display()))?,
        )),
        None => None,
    };

    let rollouts_path = cli.out_dir.join("rollouts_v1.jsonl");
    let mut completed_ids = HashSet::new();
    if rollouts_path.exists() {
        let f = File::open(&rollouts_path)?;
        for line in BufReader::new(f).lines().map_while(Result::ok) {
            if let Ok(v) = serde_json::from_str::<Value>(&line) {
                if let Some(pid) = v.get("prompt_id").and_then(|x| x.as_str()) {
                    completed_ids.insert(pid.to_string());
                }
            }
        }
    }

    let pending: Vec<StratifiedPromptSpec> = train_specs
        .into_iter()
        .filter(|s| !completed_ids.contains(&s.prompt_id))
        .collect();
    let resumed_existing = completed_ids.len();
    let total_pending = pending.len();

    let writer = Arc::new(Mutex::new(
        OpenOptions::new()
            .create(true)
            .append(true)
            .open(&rollouts_path)?,
    ));
    let queue_idx = Arc::new(AtomicUsize::new(0));
    let ok_count = Arc::new(AtomicUsize::new(0));
    let err_count = Arc::new(AtomicUsize::new(0));
    let pending_arc = Arc::new(pending);

    let mut handles = Vec::new();
    for ep in endpoints {
        let host_inflight = Arc::new(AtomicUsize::new(0));
        for worker_id in 0..cli.concurrency_per_host {
            let ep_cl = ep.clone();
            let inflight_cl = Arc::clone(&host_inflight);
            let q_cl = Arc::clone(&queue_idx);
            let ok_cl = Arc::clone(&ok_count);
            let err_cl = Arc::clone(&err_count);
            let pend_cl = Arc::clone(&pending_arc);
            let writer_cl = Arc::clone(&writer);
            let tok_cl = tok.clone();
            let cli_cl = cli.clone();

            handles.push(thread::spawn(move || {
                let req_timeout = Duration::from_secs(cli_cl.timeout_s);
                loop {
                    let idx = q_cl.fetch_add(1, Ordering::Relaxed);
                    if idx >= pend_cl.len() {
                        break;
                    }
                    let spec = &pend_cl[idx];
                    if ep_cl.wait_until_polite(&inflight_cl).is_err() {
                        err_cl.fetch_add(1, Ordering::Relaxed);
                        continue;
                    }
                    inflight_cl.fetch_add(1, Ordering::SeqCst);

                    let mut chat_msgs = Vec::with_capacity(spec.messages.len() + 1);
                    chat_msgs.push(json!({
                        "role": "system",
                        "content": spec.system_prompt,
                    }));
                    for m in &spec.messages {
                        chat_msgs.push(serde_json::to_value(m).unwrap_or_else(|_| json!({})));
                    }

                    let mut body = json!({
                        "model": "mistral5-nano",
                        "messages": chat_msgs,
                        "max_tokens": spec.max_tokens,
                        "temperature": cli_cl.temperature,
                        "top_p": cli_cl.top_p,
                        "min_p": cli_cl.min_p,
                        "stream": false,
                        "cache_prompt": false,
                        "scope_key": format!("rollout_{}_{}", ep_cl.label, spec.prompt_id),
                    });
                    if let Some(t) = &spec.tools {
                        body["tools"] = t.clone();
                    }
                    if let Some(room) = cli_cl.thinking_answer_room {
                        body["thinking_answer_room"] = json!(room);
                    }

                    let t0 = Instant::now();
                    let post_res = http_post_json(
                        &ep_cl.nano_base.with_path("/v1/chat/completions"),
                        &body,
                        req_timeout,
                    );
                    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
                    inflight_cl.fetch_sub(1, Ordering::SeqCst);

                    match post_res {
                        Ok(resp) => {
                            let Some(choice0) = resp.get("choices").and_then(|c| c.get(0)) else {
                                err_cl.fetch_add(1, Ordering::Relaxed);
                                continue;
                            };
                            let Some(msg) =
                                choice0.get("message").filter(|m| m.is_object())
                            else {
                                err_cl.fetch_add(1, Ordering::Relaxed);
                                continue;
                            };
                            let content = msg
                                .get("content")
                                .and_then(|v| v.as_str())
                                .unwrap_or("");
                            let reasoning = msg
                                .get("reasoning_content")
                                .and_then(|v| v.as_str());
                            let tool_calls = msg.get("tool_calls");
                            let finish_reason = choice0
                                .get("finish_reason")
                                .and_then(|v| v.as_str())
                                .unwrap_or("unknown");

                            let completion_text = render_mistral5_completion_text(
                                reasoning,
                                content,
                                tool_calls,
                            );

                            let mut rec = json!({
                                "prompt_id": spec.prompt_id,
                                "category": spec.category,
                                "effort": spec.effort,
                                "host": ep_cl.label,
                                "worker": worker_id,
                                "finish_reason": finish_reason,
                                "elapsed_ms": (elapsed_ms * 10.0).round() / 10.0,
                                "prompt_text": spec.prompt_text,
                                "completion_text": completion_text,
                                "usage": resp.get("usage").cloned().unwrap_or(Value::Null),
                            });

                            if let Some(t) = &tok_cl {
                                if let (Ok(pe), Ok(ce)) = (
                                    t.encode(spec.prompt_text.as_str(), false),
                                    t.encode(completion_text.as_str(), false),
                                ) {
                                    let p_ids = pe.get_ids().to_vec();
                                    let c_ids = ce.get_ids().to_vec();
                                    let p0 = p_ids.len();
                                    let mut all_ids = p_ids.clone();
                                    all_ids.extend_from_slice(&c_ids);
                                    rec["prompt_ids"] = json!(p_ids);
                                    rec["completion_ids"] = json!(c_ids);
                                    rec["ids"] = json!(all_ids);
                                    rec["p0"] = json!(p0);
                                }
                            }

                            let write_ok = match writer_cl.lock() {
                                Ok(mut f) => {
                                    serde_json::to_writer(&mut *f, &rec).is_ok()
                                        && f.write_all(b"\n").is_ok()
                                        && f.flush().is_ok()
                                }
                                Err(_) => false,
                            };
                            if write_ok {
                                ok_cl.fetch_add(1, Ordering::Relaxed);
                            } else {
                                err_cl.fetch_add(1, Ordering::Relaxed);
                            }
                        }
                        Err(_) => {
                            err_cl.fetch_add(1, Ordering::Relaxed);
                        }
                    }
                }
            }));
        }
    }

    for h in handles {
        let _ = h.join();
    }

    Ok(json!({
        "status": "ok",
        "resumed_existing": resumed_existing,
        "attempted_new": total_pending,
        "completed_new": ok_count.load(Ordering::Relaxed),
        "failed_new": err_count.load(Ordering::Relaxed),
        "rollouts_path": rollouts_path,
        "val_prompts_path": val_path,
        "train_prompts_path": train_manifest_path,
    }))
}

// ============================================================================
// 3. `nemochonk-prefill-probe` — True Wall-Clock Aggregate Prefill & Writer-Floor Bench
// ============================================================================

/// Pure-Rust streaming SSE benchmark measuring true wall-clock aggregate prefill throughput
/// and mixed cold-reader + concurrent-writer `ReadShareLedger` decode floor preservation.
#[derive(Args, Debug, Clone)]
pub struct NemoChonkPrefillProbeCli {
    /// Base HTTP URL of `annul_nemochonk_serve` (e.g. `http://127.0.0.1:28100`).
    #[arg(long)]
    pub url: String,

    /// Comma-separated approximate prompt token targets for the prefill sweep (empty to skip sweep).
    #[arg(long, default_value = "2048,8192,32768")]
    pub targets: String,

    /// Comma-separated caller concurrencies for the prefill sweep.
    #[arg(long, default_value = "1,4")]
    pub concurrency: String,

    /// Max completion tokens generated per prefill-sweep caller (`1` isolates TTFT / prefill).
    #[arg(long, default_value_t = 1)]
    pub max_tokens: usize,

    /// Number of concurrent writers in the mixed cold-reader + writers floor test (`0` skips mixed test).
    #[arg(long, default_value_t = 0)]
    pub mixed_writers: usize,

    /// Approximate prompt token length for the cold giant reader in the mixed test.
    #[arg(long, default_value_t = 30_000)]
    pub reader_tokens: usize,

    /// Completion tokens generated by each concurrent writer in the mixed test.
    #[arg(long, default_value_t = 128)]
    pub writer_tokens: usize,

    /// Delay in milliseconds after launching the cold 30K reader before firing the writers.
    #[arg(long, default_value_t = 1_500)]
    pub writer_delay_ms: u64,

    /// Required per-writer throughput floor (tok/s) for `promise_kept: true`.
    #[arg(long, default_value_t = 10.0)]
    pub floor_tps: f64,

    /// Per-request socket read timeout in seconds.
    #[arg(long, default_value_t = 600)]
    pub timeout_s: u64,
}

#[derive(Clone, Debug)]
pub struct SseCallSample {
    pub t_submit_s: f64,
    pub t_first_s: f64,
    pub t_done_s: f64,
    pub prompt_tokens: usize,
    pub cached_tokens: usize,
    pub completion_tokens: usize,
    pub sse_chunks: usize,
    pub max_itl_ms: f64,
}

#[derive(Clone, Debug, Serialize)]
pub struct AggregatePrefillMetrics {
    pub callers: usize,
    pub total_uncached_prompt_tokens: usize,
    pub wall_prefill_window_s: f64,
    pub true_wall_aggregate_prefill_tps: f64,
    pub ttft_min_ms: f64,
    pub ttft_p50_ms: f64,
    pub ttft_max_ms: f64,
}

/// Compute true wall-clock aggregate prefill throughput:
/// `sum(prompt_tokens - cached_tokens) / (max(t_first) - min(t_submit))`.
/// Never sums per-caller rates across non-overlapping windows.
pub fn compute_aggregate_prefill_metrics(samples: &[SseCallSample]) -> Result<AggregatePrefillMetrics> {
    if samples.is_empty() {
        bail!("cannot compute aggregate prefill metrics on empty sample slice");
    }
    let min_submit = samples
        .iter()
        .map(|s| s.t_submit_s)
        .fold(f64::INFINITY, f64::min);
    let max_first = samples
        .iter()
        .map(|s| s.t_first_s)
        .fold(f64::NEG_INFINITY, f64::max);
    let wall_window = (max_first - min_submit).max(1e-6);

    let total_uncached: usize = samples
        .iter()
        .map(|s| s.prompt_tokens.saturating_sub(s.cached_tokens))
        .sum();
    let agg_tps = (total_uncached as f64) / wall_window;

    let mut ttfts_ms: Vec<f64> = samples
        .iter()
        .map(|s| ((s.t_first_s - s.t_submit_s).max(0.0)) * 1000.0)
        .collect();
    ttfts_ms.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let n = ttfts_ms.len();
    let p50 = if n % 2 == 1 {
        ttfts_ms[n / 2]
    } else {
        0.5 * (ttfts_ms[n / 2 - 1] + ttfts_ms[n / 2])
    };

    Ok(AggregatePrefillMetrics {
        callers: n,
        total_uncached_prompt_tokens: total_uncached,
        wall_prefill_window_s: (wall_window * 1000.0).round() / 1000.0,
        true_wall_aggregate_prefill_tps: (agg_tps * 100.0).round() / 100.0,
        ttft_min_ms: (ttfts_ms[0] * 10.0).round() / 10.0,
        ttft_p50_ms: (p50 * 10.0).round() / 10.0,
        ttft_max_ms: (ttfts_ms[n - 1] * 10.0).round() / 10.0,
    })
}

/// Evaluate concurrent writer decode throughput against `floor_tps`.
pub fn evaluate_writer_floor(writers: &[SseCallSample], floor_tps: f64) -> Value {
    if writers.is_empty() {
        return json!({
            "writers": 0,
            "floor_tps": floor_tps,
            "promise_kept": true,
        });
    }
    let mut per_writer = Vec::with_capacity(writers.len());
    let mut slowest = f64::INFINITY;
    let mut worst_itl = 0.0f64;

    for (i, w) in writers.iter().enumerate() {
        let e2e_s = (w.t_done_s - w.t_submit_s).max(1e-6);
        let e2e_tps = (w.completion_tokens.max(1) as f64) / e2e_s;
        let decode_tps = if w.completion_tokens <= 1 {
            e2e_tps
        } else {
            let decode_s = (w.t_done_s - w.t_first_s).max(1e-6);
            ((w.completion_tokens - 1) as f64) / decode_s
        };
        slowest = slowest.min(decode_tps);
        worst_itl = worst_itl.max(w.max_itl_ms);
        per_writer.push(json!({
            "writer_id": i,
            "completion_tokens": w.completion_tokens,
            "ttft_ms": (((w.t_first_s - w.t_submit_s).max(0.0)) * 10000.0).round() / 10.0,
            "decode_tps": (decode_tps * 100.0).round() / 100.0,
            "e2e_tps": (e2e_tps * 100.0).round() / 100.0,
            "max_itl_ms": (w.max_itl_ms * 10.0).round() / 10.0,
        }));
    }

    json!({
        "writers": writers.len(),
        "floor_tps": floor_tps,
        "slowest_writer_tps": (slowest * 100.0).round() / 100.0,
        "max_inter_token_gap_ms": (worst_itl * 10.0).round() / 10.0,
        "promise_kept": slowest >= floor_tps,
        "per_writer": per_writer,
    })
}

/// Synthesize a non-repeating, prefix-unique prompt whose Tekken token count lands closely
/// around `target_tokens` without reusing cached prefixes across concurrent callers.
fn synthesize_uncached_prompt(target_tokens: usize, nonce_tag: &str, seed: u64) -> String {
    // Each statement below tokenizes to ~16 Tekken tokens on Mistral 5.
    let mut rng = DetRng::from_seed(seed);
    let lines = (target_tokens.saturating_sub(24) / 16).max(1);
    let mut s = format!("Session nonce `{nonce_tag}` telemetry audit log:\n");
    for i in 0..lines {
        let a = rng.next_u64() & 0xFFFF_FFFF;
        let b = rng.next_u64() & 0xFFFF;
        let c = rng.next_u64() % 9973;
        s.push_str(&format!(
            "rec[{i:05}] addr=0x{a:08x} lat={b:05}us crc={c:04};\n"
        ));
    }
    s.push_str("Reply with the single token OK.");
    s
}

fn run_streaming_chat_request(
    base: &ParsedHttpUrl,
    epoch: Instant,
    prompt: &str,
    max_tokens: usize,
    scope_key: &str,
    timeout: Duration,
) -> Result<SseCallSample> {
    let url = base.with_path("/v1/chat/completions");
    let payload = json!({
        "model": "mistral5-nano",
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": true,
        "stream_options": {"include_usage": true},
        "cache_prompt": false,
        "scope_key": scope_key,
    });
    let body_bytes = serde_json::to_vec(&payload)?;

    let mut stream = connect_tcp(&url.connect_addr, timeout)?;
    let req = format!(
        "POST {} HTTP/1.1\r\nHost: {}\r\nContent-Type: application/json\r\nAccept: text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        url.path_and_query,
        url.host_header,
        body_bytes.len()
    );

    let t_submit_s = epoch.elapsed().as_secs_f64();
    stream.write_all(req.as_bytes())?;
    stream.write_all(&body_bytes)?;
    stream.flush()?;

    let mut reader = BufReader::new(stream);
    let (code, headers) = read_http_headers(&mut reader)?;
    if !(200..300).contains(&code) {
        let err_body = read_http_body(&mut reader, &headers).unwrap_or_default();
        bail!(
            "streaming POST returned HTTP {}: {}",
            code,
            String::from_utf8_lossy(&err_body)
        );
    }
    let chunked = headers
        .get("transfer-encoding")
        .map(|v| v.to_ascii_lowercase().contains("chunked"))
        .unwrap_or(false);
    let mut lines = HttpLineStream::new(reader, chunked);

    let mut first_s: Option<f64> = None;
    let mut prev_tok_s: Option<f64> = None;
    let mut max_itl_ms = 0.0f64;
    let mut sse_chunks = 0usize;
    let mut prompt_tokens = 0usize;
    let mut cached_tokens = 0usize;
    let mut completion_tokens = 0usize;

    while let Some(line) = lines.next_line()? {
        let trimmed = line.trim();
        if !trimmed.starts_with("data:") {
            continue;
        }
        let data = trimmed.trim_start_matches("data:").trim();
        if data == "[DONE]" {
            break;
        }
        let Ok(ev) = serde_json::from_str::<Value>(data) else {
            continue;
        };
        let now_s = epoch.elapsed().as_secs_f64();

        let has_delta = ev
            .get("choices")
            .and_then(|c| c.get(0))
            .and_then(|c0| c0.get("delta"))
            .map(|d| {
                let c_nonempty = d
                    .get("content")
                    .and_then(|x| x.as_str())
                    .map(|s| !s.is_empty())
                    .unwrap_or(false);
                let r_nonempty = d
                    .get("reasoning_content")
                    .and_then(|x| x.as_str())
                    .map(|s| !s.is_empty())
                    .unwrap_or(false);
                c_nonempty || r_nonempty
            })
            .unwrap_or(false);

        if has_delta {
            if first_s.is_none() {
                first_s = Some(now_s);
            } else if let Some(prev) = prev_tok_s {
                max_itl_ms = max_itl_ms.max((now_s - prev) * 1000.0);
            }
            prev_tok_s = Some(now_s);
            sse_chunks += 1;
        }

        if let Some(u) = ev.get("usage") {
            if let Some(pt) = u.get("prompt_tokens").and_then(|v| v.as_u64()) {
                prompt_tokens = pt as usize;
            }
            if let Some(ct) = u.get("completion_tokens").and_then(|v| v.as_u64()) {
                completion_tokens = ct as usize;
            }
            if let Some(cached) = u
                .get("prompt_tokens_details")
                .and_then(|d| d.get("cached_tokens"))
                .and_then(|v| v.as_u64())
            {
                cached_tokens = cached as usize;
            }
        }
        if let Some(tim) = ev.get("timings") {
            if prompt_tokens == 0 {
                if let Some(pn) = tim.get("prompt_n").and_then(|v| v.as_u64()) {
                    let cn = tim.get("cache_n").and_then(|v| v.as_u64()).unwrap_or(0);
                    prompt_tokens = (pn + cn) as usize;
                    cached_tokens = cn as usize;
                }
            }
            if completion_tokens == 0 {
                if let Some(gn) = tim.get("predicted_n").and_then(|v| v.as_u64()) {
                    completion_tokens = gn as usize;
                }
            }
        }
    }

    let t_done_s = epoch.elapsed().as_secs_f64();
    let t_first_s = first_s.unwrap_or(t_done_s);
    if completion_tokens == 0 {
        completion_tokens = sse_chunks.max(1);
    }

    Ok(SseCallSample {
        t_submit_s,
        t_first_s,
        t_done_s,
        prompt_tokens,
        cached_tokens,
        completion_tokens,
        sse_chunks,
        max_itl_ms,
    })
}

fn parse_csv_usize(raw: &str) -> Result<Vec<usize>> {
    let mut out = Vec::new();
    for part in raw.split(',') {
        let t = part.trim();
        if t.is_empty() {
            continue;
        }
        out.push(
            t.parse::<usize>()
                .with_context(|| format!("invalid integer {t:?} in {raw:?}"))?,
        );
    }
    Ok(out)
}

pub fn run_nemochonk_prefill_probe_cli(cli: NemoChonkPrefillProbeCli) -> Result<Value> {
    let base = ParsedHttpUrl::parse(&cli.url)?;
    let timeout = Duration::from_secs(cli.timeout_s);
    let health = http_get_json(&base.with_path("/health"), Duration::from_secs(15))
        .context("failed querying server /health before probe")?;

    let targets = parse_csv_usize(&cli.targets)?;
    let concurrencies = parse_csv_usize(&cli.concurrency)?;
    let epoch = Instant::now();

    let mut sweep_results = Vec::new();
    for &target_tok in &targets {
        for &conc in &concurrencies {
            if conc == 0 {
                continue;
            }
            let barrier = Arc::new(Barrier::new(conc));
            let mut handles = Vec::with_capacity(conc);
            for caller_i in 0..conc {
                let b_cl = Arc::clone(&barrier);
                let base_cl = base.clone();
                let nonce = format!(
                    "sweep_t{target_tok}_c{conc}_i{caller_i}_{}",
                    epoch.elapsed().as_nanos()
                );
                let seed =
                    0x517C_C1B7_2722_0A95u64 ^ ((target_tok as u64) << 16) ^ (caller_i as u64);
                let prompt = synthesize_uncached_prompt(target_tok, &nonce, seed);
                let max_tok = cli.max_tokens;
                handles.push(thread::spawn(move || {
                    b_cl.wait();
                    run_streaming_chat_request(&base_cl, epoch, &prompt, max_tok, &nonce, timeout)
                }));
            }
            let mut samples = Vec::with_capacity(conc);
            for h in handles {
                let s = h
                    .join()
                    .map_err(|_| anyhow!("prefill probe worker panicked"))??;
                samples.push(s);
            }
            let agg = compute_aggregate_prefill_metrics(&samples)?;
            sweep_results.push(json!({
                "target_tokens": target_tok,
                "concurrency": conc,
                "metrics": agg,
            }));
        }
    }

    let mixed_report = if cli.mixed_writers > 0 {
        let reader_nonce = format!("cold_reader_{}", epoch.elapsed().as_nanos());
        let reader_prompt =
            synthesize_uncached_prompt(cli.reader_tokens, &reader_nonce, 0xA5A5_5A5A_F00D_CAFE);
        let base_reader = base.clone();
        let reader_handle = thread::spawn(move || {
            run_streaming_chat_request(
                &base_reader,
                epoch,
                &reader_prompt,
                1,
                &reader_nonce,
                timeout,
            )
        });

        thread::sleep(Duration::from_millis(cli.writer_delay_ms));

        let k = cli.mixed_writers;
        let barrier = Arc::new(Barrier::new(k));
        let mut writer_handles = Vec::with_capacity(k);
        for wi in 0..k {
            let b_cl = Arc::clone(&barrier);
            let base_w = base.clone();
            let w_tok = cli.writer_tokens;
            let scope = format!("writer_{wi}_{}", epoch.elapsed().as_nanos());
            let w_prompt = format!(
                "Writer #{wi} (`{scope}`): Write a concise technical list of 12 numbered invariants for lock-free ring buffers."
            );
            writer_handles.push(thread::spawn(move || {
                b_cl.wait();
                run_streaming_chat_request(&base_w, epoch, &w_prompt, w_tok, &scope, timeout)
            }));
        }

        let mut writer_samples = Vec::with_capacity(k);
        for wh in writer_handles {
            writer_samples.push(
                wh.join()
                    .map_err(|_| anyhow!("mixed writer worker panicked"))??,
            );
        }
        let reader_sample = reader_handle
            .join()
            .map_err(|_| anyhow!("mixed reader worker panicked"))??;

        let floor_eval = evaluate_writer_floor(&writer_samples, cli.floor_tps);
        json!({
            "reader": {
                "prompt_tokens": reader_sample.prompt_tokens,
                "cached_tokens": reader_sample.cached_tokens,
                "ttft_ms": (((reader_sample.t_first_s - reader_sample.t_submit_s).max(0.0)) * 10000.0).round() / 10.0,
            },
            "writers_eval": floor_eval,
        })
    } else {
        Value::Null
    };

    Ok(json!({
        "status": "ok",
        "url": cli.url,
        "server_health": health,
        "prefill_sweep": sweep_results,
        "mixed_reader_writers": mixed_report,
    }))
}

// ============================================================================
// Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn d2t_reserves_control_prefix_weights_completions_3x_and_pads_safetensors_8b() {
        // Vocab K = 384 (multiple of 128), full_vocab = 1024, reserve_special = 256.
        // Need 128 extra slots beyond [0..256).
        // Token 900 appears once in completion (weight +3); tokens 300..428 appear twice in prompt (+2 each).
        // Token 900 MUST beat token 427 because 3 > 2!
        let mut prompt_part = Vec::new();
        for tid in 300u32..428u32 {
            prompt_part.push(tid);
            prompt_part.push(tid);
        }
        let p0 = prompt_part.len();
        let mut ids = prompt_part;
        ids.push(900); // 1 completion occurrence -> weighted count 3

        let rows = vec![D2tTokenRow { ids, p0 }];
        let out = build_d2t_table(&rows, 384, 1024, 256, 3).expect("d2t build");
        assert_eq!(out.table.len(), 384);
        // [0..256) unconditionally reserved
        for i in 0..256 {
            assert_eq!(out.table[i], i as i32);
        }
        // Strictly ascending
        for w in out.table.windows(2) {
            assert!(w[0] < w[1]);
        }
        // Token 900 (weight 3) selected ahead of highest tie-broken prompt-only ID 427 (weight 2)
        assert!(out.table.binary_search(&900).is_ok());
        assert!(out.table.binary_search(&427).is_err());
        assert_eq!(out.covered_completion_tokens, 1);
        assert!((out.completion_coverage_pct - 100.0).abs() < 1e-9);

        // Verify safetensors 8-byte space-padded header & roundtrip via `safetensors` crate
        let st_bytes = encode_d2t_safetensors(&out, 1024).expect("encode safetensors");
        let hdr_len = u64::from_le_bytes(st_bytes[0..8].try_into().unwrap()) as usize;
        assert_eq!(hdr_len % 8, 0);
        assert_eq!(st_bytes.len(), 8 + hdr_len + 384 * 4);

        let st = safetensors::SafeTensors::deserialize(&st_bytes).expect("valid safetensors");
        let view = st.tensor("d2t").expect("d2t tensor");
        assert_eq!(view.shape(), &[384]);
        assert_eq!(view.dtype(), safetensors::Dtype::I32);

        // Verify D2tMap::load roundtrips both .safetensors and .bin files and remaps targets cleanly.
        let dir = tempfile::tempdir().expect("tempdir");
        let st_path = dir.path().join("d2t.safetensors");
        let bin_path = dir.path().join("d2t.bin");
        fs::write(&st_path, &st_bytes).expect("write st");
        let bin_bytes: Vec<u8> = out.table.iter().flat_map(|v| v.to_le_bytes()).collect();
        fs::write(&bin_path, &bin_bytes).expect("write bin");
        let m_st = D2tMap::load(&st_path, 1024).expect("load st");
        let m_bin = D2tMap::load(&bin_path, 1024).expect("load bin");
        assert_eq!(m_st, m_bin);
        assert_eq!(m_st.draft_vocab(), 384);
        assert_eq!(m_st.target_to_draft(427), None);
        let d900 = m_st.target_to_draft(900).expect("900 in d2t");
        assert_eq!(m_st.draft_to_target(d900), Some(900));
    }

    #[test]
    fn d2t_low_id_pad_and_128_alignment_guard() {
        let rows = vec![D2tTokenRow {
            ids: vec![1, 3, 20, 500],
            p0: 2,
        }];
        assert!(build_d2t_table(&rows, 300, 1024, 256, 3).is_err());
        let out = build_d2t_table(&rows, 384, 1024, 256, 3).expect("aligned 384");
        assert_eq!(out.table.len(), 384);
        assert!(out.table.binary_search(&500).is_ok());
        // Remaining 127 slots padded deterministically from 256..383
        for tid in 256..383 {
            assert!(out.table.binary_search(&tid).is_ok());
        }
    }

    #[test]
    fn stratified_2600_prompts_have_zero_train_val_overlap_and_exact_wire_tags() {
        let (train, val) = generate_stratified_prompts(2500, 100, 20_261_228);
        assert_eq!(train.len(), 2500);
        assert_eq!(val.len(), 100);
        let tr_ids: HashSet<&str> = train.iter().map(|s| s.prompt_id.as_str()).collect();
        let va_ids: HashSet<&str> = val.iter().map(|s| s.prompt_id.as_str()).collect();
        assert_eq!(tr_ids.len(), 2500);
        assert_eq!(va_ids.len(), 100);
        assert!(tr_ids.is_disjoint(&va_ids));

        for s in train.iter().take(25) {
            assert!(s.prompt_text.starts_with("<s>[SYSTEM_PROMPT]"));
            assert!(s.prompt_text.contains("[INST]"));
        }
        let comp = render_mistral5_completion_text(Some("step 1"), "final answer", None);
        assert_eq!(comp, "[THINK]step 1[/THINK]final answer</s>");
    }

    #[test]
    fn aggregate_prefill_metrics_uses_true_wall_window_not_summed_rates() {
        // Two staggered 2000-token callers over a 4.0s total wall window:
        // Caller 0: [0.0s .. 2.0s] (1000 tok/s individually)
        // Caller 1: [2.0s .. 4.0s] (1000 tok/s individually)
        // Sum of individual rates would falsely report 2000 tok/s; true wall throughput is 4000 / 4.0 = 1000 tok/s!
        let samples = vec![
            SseCallSample {
                t_submit_s: 0.0,
                t_first_s: 2.0,
                t_done_s: 2.05,
                prompt_tokens: 2100,
                cached_tokens: 100,
                completion_tokens: 1,
                sse_chunks: 1,
                max_itl_ms: 0.0,
            },
            SseCallSample {
                t_submit_s: 2.0,
                t_first_s: 4.0,
                t_done_s: 4.05,
                prompt_tokens: 2000,
                cached_tokens: 0,
                completion_tokens: 1,
                sse_chunks: 1,
                max_itl_ms: 0.0,
            },
        ];
        let m = compute_aggregate_prefill_metrics(&samples).unwrap();
        assert_eq!(m.total_uncached_prompt_tokens, 4000);
        assert!((m.wall_prefill_window_s - 4.0).abs() < 1e-6);
        assert!((m.true_wall_aggregate_prefill_tps - 1000.0).abs() < 1e-6);

        let writers = vec![
            SseCallSample {
                t_submit_s: 1.0,
                t_first_s: 1.2,
                t_done_s: 11.2,
                prompt_tokens: 64,
                cached_tokens: 0,
                completion_tokens: 121, // 120 decode tokens / 10.0s = 12.0 tok/s
                sse_chunks: 121,
                max_itl_ms: 145.0,
            },
            SseCallSample {
                t_submit_s: 1.0,
                t_first_s: 1.3,
                t_done_s: 11.3,
                prompt_tokens: 64,
                cached_tokens: 0,
                completion_tokens: 111, // 110 decode tokens / 10.0s = 11.0 tok/s
                sse_chunks: 111,
                max_itl_ms: 160.0,
            },
        ];
        let ev = evaluate_writer_floor(&writers, 10.0);
        assert_eq!(ev["promise_kept"], Value::Bool(true));
        assert_eq!(ev["slowest_writer_tps"], json!(11.0));

        // Single-token writer must fall back to e2e_tps instead of dividing by 1e-6.
        let one_tok = vec![SseCallSample {
            t_submit_s: 0.0,
            t_first_s: 0.5,
            t_done_s: 0.5,
            prompt_tokens: 32,
            cached_tokens: 0,
            completion_tokens: 1,
            sse_chunks: 1,
            max_itl_ms: 0.0,
        }];
        let ev1 = evaluate_writer_floor(&one_tok, 10.0);
        assert_eq!(ev1["slowest_writer_tps"], json!(2.0));
        assert_eq!(ev1["promise_kept"], Value::Bool(false));
    }

    #[test]
    fn http_and_stem_security_guards_reject_malformed_inputs() {
        use std::io::Cursor;

        // Stem traversal / absolute path guards.
        assert!(validate_output_stem("nemochonk_d2t_32k_v1").is_ok());
        assert!(validate_output_stem("").is_err());
        assert!(validate_output_stem("/tmp/escape").is_err());
        assert!(validate_output_stem("../escape").is_err());
        assert!(validate_output_stem("a/b").is_err());
        assert!(validate_output_stem("a\\b").is_err());

        // URL CRLF/whitespace rejection + IPv6 default port handling.
        assert!(ParsedHttpUrl::parse("http://127.0.0.1:8080/health").is_ok());
        assert!(ParsedHttpUrl::parse("http://[::1]/health").unwrap().connect_addr == "[::1]:80");
        assert!(ParsedHttpUrl::parse("http://[::1]:28100/health").unwrap().connect_addr == "[::1]:28100");
        assert!(ParsedHttpUrl::parse("http://127.0.0.1:8080/a\r\nEvil: 1").is_err());
        assert!(ParsedHttpUrl::parse("http://127.0.0.1\n:8080/").is_err());

        // Oversized Content-Length rejected before allocation.
        let mut h = BTreeMap::new();
        h.insert("content-length".to_string(), "999999999999".to_string());
        let mut cur = Cursor::new(Vec::<u8>::new());
        assert!(read_http_body(&mut cur, &h).is_err());

        // Chunked body rejects blank size line (no infinite spin) and malformed CRLF.
        let mut h_chunk = BTreeMap::new();
        h_chunk.insert("transfer-encoding".to_string(), "chunked".to_string());
        let mut blank_chunk = Cursor::new(b"\r\n5\r\nhello\r\n0\r\n\r\n".to_vec());
        assert!(read_http_body(&mut blank_chunk, &h_chunk).is_err());
        let mut bad_crlf = Cursor::new(b"5\r\nhelloXX0\r\n\r\n".to_vec());
        assert!(read_http_body(&mut bad_crlf, &h_chunk).is_err());
        let mut good_chunk = Cursor::new(b"5\r\nhello\r\n0\r\n\r\n".to_vec());
        assert_eq!(read_http_body(&mut good_chunk, &h_chunk).unwrap(), b"hello");

        // Chunked SSE stream validates CRLF and rejects blank size lines.
        let mut sse_bad = HttpLineStream::new(Cursor::new(b"4\r\nab\ncXX0\r\n\r\n".to_vec()), true);
        assert_eq!(sse_bad.next_line().unwrap().as_deref(), Some("ab"));
        assert!(sse_bad.next_line().is_err());
        let mut sse_blank = HttpLineStream::new(Cursor::new(b"\r\n0\r\n\r\n".to_vec()), true);
        assert!(sse_blank.next_line().is_err());
    }
}
