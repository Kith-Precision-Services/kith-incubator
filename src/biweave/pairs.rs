// SPDX-License-Identifier: Apache-2.0
//! Feature-pair extraction for Biweave v0.2.0 connector training.
//!
//! Builds paired `(trunk_feats, target_hidden)` safetensors datasets from three clean,
//! pure-Rust sources, then splits them deterministically into `train_pairs.safetensors`
//! and `val_pairs.safetensors` via [`FeaturePairDataset::save_safetensors`]:
//!
//! * **Offline**: tokenize manifest texts with the `tokenizers` crate and mean-pool rows
//!   from a `token_embd.weight` / `model.embed_tokens.weight` safetensors matrix
//!   (F32 or BF16), paired with frozen trunk features.
//! * **HTTP server**: POST `/v1/embeddings` over a raw `std::net::TcpStream` (no new
//!   crates) to fetch target hidden vectors from a live Annul server.
//! * **Demo**: generate small deterministic synthetic pairs so any stranger can run
//!   `biweave_train pairs --demo ... && biweave_train train ... && biweave_train inspect ...`
//!   end to end in seconds.
//!
//! Code license: Apache-2.0. Exported model connector weights default to OpenMDW-1.1.

use std::fs;
use std::io::{Read, Write};
use std::net::TcpStream;
use std::path::{Path, PathBuf};
use std::time::Duration;

use anyhow::{anyhow, bail, ensure, Context, Result};
use rand_chacha::rand_core::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use safetensors::tensor::SafeTensors;
use serde::{Deserialize, Serialize};
use tokenizers::Tokenizer;

use super::config::{BiweaveModality, NormMode, TargetSpec};
use super::e2e::FeaturePairDataset;
use super::projector::decode_f32_tensor;

/// One manifest row: `{"index": i, "text": "..."}`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ManifestRow {
    pub index: usize,
    pub text: String,
}

/// Options for `biweave_train pairs`.
#[derive(Clone, Debug)]
pub struct PairsOptions {
    pub demo: bool,
    pub modality: String,
    pub target: String,
    pub in_dim: Option<usize>,
    pub out_dim: Option<usize>,
    pub samples: usize,
    pub val_ratio: f64,
    pub seed: u64,
    pub out_dir: PathBuf,
    pub manifest: Option<PathBuf>,
    pub trunk_feats: Option<PathBuf>,
    pub target_embd: Option<PathBuf>,
    pub tokenizer: Option<PathBuf>,
    pub annul_url: Option<String>,
}

/// Receipt printed by `biweave_train pairs`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PairsResult {
    pub mode: String,
    pub modality: String,
    pub target: String,
    pub in_dim: usize,
    pub out_dim: usize,
    pub train_samples: usize,
    pub val_samples: usize,
    pub train_path: PathBuf,
    pub val_path: PathBuf,
    pub manifest_path: Option<PathBuf>,
}

/// Read a JSONL manifest of `{"index": i, "text": "..."}` rows, preserving file order.
pub fn read_manifest(path: &Path) -> Result<Vec<ManifestRow>> {
    let raw = fs::read_to_string(path).with_context(|| format!("biweave: reading manifest {}", path.display()))?;
    let mut rows = Vec::new();
    for (lineno, line) in raw.lines().enumerate() {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        let row: ManifestRow = serde_json::from_str(line)
            .with_context(|| format!("biweave: manifest {} line {} is not a valid row", path.display(), lineno + 1))?;
        rows.push(row);
    }
    ensure!(!rows.is_empty(), "biweave: manifest {} has no rows", path.display());
    Ok(rows)
}

/// Load a 2D tensor by preferred name, falling back to the first 2D tensor in the file.
fn load_preferred_2d(st: &SafeTensors<'_>, preferred: &[&str], what: &str) -> Result<(Vec<usize>, Vec<f32>)> {
    for name in preferred {
        if let Ok(v) = decode_f32_tensor(st, name) {
            if v.0.len() == 2 {
                return Ok(v);
            }
        }
    }
    for (name, _view) in st.tensors() {
        if let Ok(v) = decode_f32_tensor(st, name.as_str()) {
            if v.0.len() == 2 {
                return Ok(v);
            }
        }
    }
    bail!("biweave: no 2D {what} tensor found (looked for {preferred:?})")
}

fn load_2d_from_file(
    path: &Path,
    preferred: &[&str],
    what: &str,
) -> Result<(usize, usize, Vec<f32>)> {
    let raw = fs::read(path).with_context(|| format!("biweave: reading {}", path.display()))?;
    let st = SafeTensors::deserialize(&raw)
        .with_context(|| format!("biweave: deserializing {}", path.display()))?;
    let (shape, vals) = load_preferred_2d(&st, preferred, what)?;
    Ok((shape[0], shape[1], vals))
}

/// Load frozen trunk features `[N, in_dim]` from a safetensors file (`trunk_feats` key).
pub fn load_trunk_feats(path: &Path) -> Result<(usize, usize, Vec<f32>)> {
    load_2d_from_file(path, &["trunk_feats"], "trunk_feats")
}

/// Load a token embedding matrix `[vocab, dim]` (F32 or BF16) from a safetensors file.
pub fn load_embedding_matrix(path: &Path) -> Result<(usize, usize, Vec<f32>)> {
    load_2d_from_file(
        path,
        &["token_embd.weight", "model.embed_tokens.weight"],
        "token embedding",
    )
}

/// Mean-pool embedding rows for `text`'s token ids. Empty tokenizations yield a zero vector.
pub fn mean_pool_embedding(
    tokenizer: &Tokenizer,
    embd: &[f32],
    vocab: usize,
    dim: usize,
    text: &str,
) -> Result<Vec<f32>> {
    let encoding = tokenizer
        .encode(text, false)
        .map_err(|e| anyhow!("biweave: tokenizing `{text}` failed: {e}"))?;
    let ids = encoding.get_ids();
    let mut out = vec![0.0_f32; dim];
    if ids.is_empty() {
        return Ok(out);
    }
    let mut count = 0usize;
    for &id in ids {
        if (id as usize) < vocab {
            let row = &embd[(id as usize) * dim..(id as usize + 1) * dim];
            for (o, v) in out.iter_mut().zip(row.iter()) {
                *o += v;
            }
            count += 1;
        }
    }
    if count > 0 {
        let inv = 1.0 / count as f32;
        for v in out.iter_mut() {
            *v *= inv;
        }
    }
    Ok(out)
}

/// Deterministically split a dataset into `(train, val)` with zero overlap.
///
/// Indices are shuffled with `ChaCha8Rng` seeded by `seed`; the first
/// `round(n * val_ratio)` shuffled indices become validation, the rest train.
pub fn split_dataset(data: &FeaturePairDataset, val_ratio: f64, seed: u64) -> Result<(FeaturePairDataset, FeaturePairDataset)> {
    ensure!(
        val_ratio.is_finite() && (0.0..1.0).contains(&val_ratio),
        "biweave: val_ratio must be in [0, 1), got {val_ratio}"
    );
    let n = data.n_samples;
    let mut val_count = (n as f64 * val_ratio).round() as usize;
    if val_ratio > 0.0 && n > 1 {
        val_count = val_count.clamp(1, n - 1);
    } else {
        val_count = 0;
    }
    let mut indices: Vec<usize> = (0..n).collect();
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    for i in (1..indices.len()).rev() {
        let j = rng.next_u32() as usize % (i + 1);
        indices.swap(i, j);
    }
    let (val_idx, train_idx) = indices.split_at(val_count);
    let gather = |idx: &[usize]| -> Result<FeaturePairDataset> {
        let mut trunk = Vec::with_capacity(idx.len() * data.in_dim);
        let mut target = Vec::with_capacity(idx.len() * data.out_dim);
        for &i in idx {
            trunk.extend_from_slice(&data.trunk_feats[i * data.in_dim..(i + 1) * data.in_dim]);
            target.extend_from_slice(&data.target_hidden[i * data.out_dim..(i + 1) * data.out_dim]);
        }
        FeaturePairDataset::new(idx.len(), data.in_dim, data.out_dim, trunk, target)
    };
    if val_count == 0 {
        let train = gather(&indices)?;
        let val = FeaturePairDataset {
            n_samples: 0,
            in_dim: data.in_dim,
            out_dim: data.out_dim,
            trunk_feats: Vec::new(),
            target_hidden: Vec::new(),
        };
        return Ok((train, val));
    }
    Ok((gather(train_idx)?, gather(val_idx)?))
}

fn save_split(
    data: &FeaturePairDataset,
    val_ratio: f64,
    seed: u64,
    out_dir: &Path,
) -> Result<(FeaturePairDataset, FeaturePairDataset, PathBuf, PathBuf)> {
    let (train, val) = split_dataset(data, val_ratio, seed)?;
    fs::create_dir_all(out_dir).with_context(|| format!("biweave: creating {}", out_dir.display()))?;
    let train_path = out_dir.join("train_pairs.safetensors");
    let val_path = out_dir.join("val_pairs.safetensors");
    train.save_safetensors(&train_path)?;
    if val.n_samples > 0 {
        val.save_safetensors(&val_path)?;
    } else {
        // Keep a loadable val file for ratio-0 runs: copy the first row. Callers that
        // pass val_ratio 0 are expected to supply their own val data.
        let first = FeaturePairDataset::new(
            1,
            data.in_dim,
            data.out_dim,
            data.trunk_feats[..data.in_dim].to_vec(),
            data.target_hidden[..data.out_dim].to_vec(),
        )?;
        first.save_safetensors(&val_path)?;
    }
    Ok((train, val, train_path, val_path))
}

/// Offline build: manifest texts -> tokenized mean-pooled target hidden states.
pub fn build_pairs_offline(
    manifest_path: &Path,
    trunk_feats_path: &Path,
    target_embd_path: &Path,
    tokenizer_path: &Path,
    val_ratio: f64,
    seed: u64,
    out_dir: &Path,
) -> Result<PairsResult> {
    let rows = read_manifest(manifest_path)?;
    let (n_trunk, in_dim, trunk_feats) = load_trunk_feats(trunk_feats_path)?;
    ensure!(
        rows.len() == n_trunk,
        "biweave: manifest has {} rows but trunk_feats has {n_trunk} rows",
        rows.len()
    );
    let (vocab, out_dim, embd) = load_embedding_matrix(target_embd_path)?;
    let tokenizer = Tokenizer::from_file(tokenizer_path)
        .map_err(|e| anyhow!("biweave: loading tokenizer {}: {e}", tokenizer_path.display()))?;
    let mut target_hidden = Vec::with_capacity(rows.len() * out_dim);
    for row in &rows {
        target_hidden.extend_from_slice(&mean_pool_embedding(&tokenizer, &embd, vocab, out_dim, &row.text)?);
    }
    let data = FeaturePairDataset::new(rows.len(), in_dim, out_dim, trunk_feats, target_hidden)?;
    let (train, val, train_path, val_path) = save_split(&data, val_ratio, seed, out_dir)?;
    Ok(PairsResult {
        mode: "offline".to_string(),
        modality: String::new(),
        target: String::new(),
        in_dim,
        out_dim,
        train_samples: train.n_samples,
        val_samples: val.n_samples,
        train_path,
        val_path,
        manifest_path: None,
    })
}

/// Parse `http://host[:port][/path]` into `(host, port, path-prefix)`.
pub fn parse_http_url(url: &str) -> Result<(String, u16, String)> {
    ensure!(
        !url.contains('\r') && !url.contains('\n'),
        "biweave: URL must not contain CR/LF"
    );
    let rest = url.strip_prefix("http://").ok_or_else(|| {
        anyhow!("biweave: only http:// Annul URLs are supported (got `{url}`)")
    })?;
    let (authority, path) = match rest.split_once('/') {
        Some((a, p)) => {
            let trimmed = p.trim_end_matches('/');
            (a, if trimmed.is_empty() { String::new() } else { format!("/{trimmed}") })
        }
        None => (rest, String::new()),
    };
    let (host, port) = match authority.rsplit_once(':') {
        Some((h, p)) => (h.to_string(), p.parse::<u16>().with_context(|| format!("biweave: bad port in `{url}`"))?),
        None => (authority.to_string(), 80),
    };
    ensure!(!host.is_empty(), "biweave: empty host in `{url}`");
    Ok((host, port, path))
}

/// Decode an HTTP/1.1 body that may be chunked.
fn decode_body(headers: &str, raw: &[u8]) -> Vec<u8> {
    if headers.to_ascii_lowercase().contains("transfer-encoding: chunked") {
        let mut out = Vec::new();
        let mut rest = raw;
        loop {
            let Some(pos) = rest.iter().position(|&b| b == b'\n') else { break };
            let line = std::str::from_utf8(&rest[..pos]).unwrap_or("").trim();
            let Ok(size) = usize::from_str_radix(line, 16) else { break };
            if size == 0 {
                break;
            }
            let start = pos + 1;
            let end = start.saturating_add(size).min(rest.len());
            out.extend_from_slice(&rest[start..end]);
            rest = &rest[end.min(rest.len())..];
            if rest.starts_with(b"\r\n") {
                rest = &rest[2..];
            } else if rest.starts_with(b"\n") {
                rest = &rest[1..];
            }
        }
        out
    } else {
        raw.to_vec()
    }
}

/// POST `/v1/embeddings` for one text over a raw `TcpStream` and return its vector.
pub fn fetch_embedding(base_url: &str, text: &str) -> Result<Vec<f32>> {
    let (host, port, prefix) = parse_http_url(base_url)?;
    let path = format!("{prefix}/v1/embeddings");
    let payload = serde_json::json!({ "input": text, "model": "embedding" });
    let body = serde_json::to_string(&payload)?;
    let mut stream = TcpStream::connect((host.as_str(), port))
        .with_context(|| format!("biweave: connecting to Annul at {host}:{port}"))?;
    stream.set_read_timeout(Some(Duration::from_secs(30)))?;
    stream.set_write_timeout(Some(Duration::from_secs(30)))?;
    let request = format!(
        "POST {path} HTTP/1.1\r\nHost: {host}:{port}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
        body.len(),
        body
    );
    stream.write_all(request.as_bytes())?;
    const MAX_RESP_BYTES: u64 = 64 * 1024 * 1024;
    let mut raw = Vec::new();
    stream.take(MAX_RESP_BYTES + 1).read_to_end(&mut raw)?;
    ensure!(
        (raw.len() as u64) <= MAX_RESP_BYTES,
        "biweave: Annul response exceeded {} MiB limit",
        MAX_RESP_BYTES / (1024 * 1024)
    );
    let Some(header_end) = raw.windows(4).position(|w| w == b"\r\n\r\n") else {
        bail!("biweave: Annul response had no header terminator");
    };
    let header_text = std::str::from_utf8(&raw[..header_end]).unwrap_or("");
    let status = header_text.lines().next().unwrap_or("");
    ensure!(status.contains(" 200"), "biweave: Annul embeddings returned `{status}`");
    let body_bytes = decode_body(header_text, &raw[header_end + 4..]);
    let value: serde_json::Value = serde_json::from_slice(&body_bytes)
        .with_context(|| "biweave: Annul embeddings response was not JSON")?;
    let embedding = value
        .get("data")
        .and_then(|d| d.as_array())
        .and_then(|a| a.first())
        .and_then(|d| d.get("embedding"))
        .and_then(|e| e.as_array())
        .ok_or_else(|| anyhow!("biweave: Annul embeddings response had no data[0].embedding"))?;
    let mut out = Vec::with_capacity(embedding.len());
    for v in embedding {
        out.push(v.as_f64().ok_or_else(|| anyhow!("biweave: non-numeric embedding value"))? as f32);
    }
    ensure!(!out.is_empty(), "biweave: Annul returned an empty embedding");
    Ok(out)
}

/// HTTP build: manifest texts -> Annul `/v1/embeddings` hidden states.
pub fn build_pairs_http(
    manifest_path: &Path,
    trunk_feats_path: &Path,
    annul_url: &str,
    val_ratio: f64,
    seed: u64,
    out_dir: &Path,
) -> Result<PairsResult> {
    let rows = read_manifest(manifest_path)?;
    let (n_trunk, in_dim, trunk_feats) = load_trunk_feats(trunk_feats_path)?;
    ensure!(
        rows.len() == n_trunk,
        "biweave: manifest has {} rows but trunk_feats has {n_trunk} rows",
        rows.len()
    );
    let mut target_hidden = Vec::new();
    let mut out_dim = 0usize;
    for row in &rows {
        let vec = fetch_embedding(annul_url, &row.text)?;
        if out_dim == 0 {
            out_dim = vec.len();
        } else {
            ensure!(vec.len() == out_dim, "biweave: Annul embedding dim changed from {out_dim} to {}", vec.len());
        }
        target_hidden.extend_from_slice(&vec);
    }
    let data = FeaturePairDataset::new(rows.len(), in_dim, out_dim, trunk_feats, target_hidden)?;
    let (train, val, train_path, val_path) = save_split(&data, val_ratio, seed, out_dir)?;
    Ok(PairsResult {
        mode: "http".to_string(),
        modality: String::new(),
        target: String::new(),
        in_dim,
        out_dim,
        train_samples: train.n_samples,
        val_samples: val.n_samples,
        train_path,
        val_path,
        manifest_path: None,
    })
}

/// Resolve a demo target preset, overriding geometry with explicit dims when given.
pub fn resolve_target(name: &str, modality: BiweaveModality, in_dim: Option<usize>, out_dim: Option<usize>) -> Result<TargetSpec> {
    let mut spec = if name.eq_ignore_ascii_case("custom") {
        TargetSpec {
            name: "custom".to_string(),
            modality,
            in_dim: in_dim.unwrap_or_else(|| modality.default_in_dim()),
            out_dim: out_dim.unwrap_or(3072),
            norm_mode: NormMode::LearnedGammaRmsNorm,
            norm_eps: 1e-5,
            gamma_init: 0.05,
            backbone: None,
        }
    } else {
        TargetSpec::from_preset(name, modality)?
    };
    if let Some(v) = in_dim {
        spec.in_dim = v;
    }
    if let Some(v) = out_dim {
        spec.out_dim = v;
    }
    spec.validate()?;
    Ok(spec)
}

/// Demo build: deterministic synthetic pairs with a learnable linear-ish signal.
pub fn build_pairs_demo(
    modality_name: &str,
    target_name: &str,
    in_dim: Option<usize>,
    out_dim: Option<usize>,
    samples: usize,
    val_ratio: f64,
    seed: u64,
    out_dir: &Path,
) -> Result<PairsResult> {
    ensure!(samples >= 2, "biweave: --samples must be >= 2 for a train/val split");
    let modality = BiweaveModality::parse(modality_name)?;
    let spec = resolve_target(target_name, modality, in_dim, out_dim)?;
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let mut trunk_feats = Vec::with_capacity(samples * spec.in_dim);
    let mut target_hidden = Vec::with_capacity(samples * spec.out_dim);
    for _ in 0..samples {
        let row_start = trunk_feats.len();
        for _ in 0..spec.in_dim {
            let u = (rng.next_u32() as f32 / u32::MAX as f32) * 2.0 - 1.0;
            trunk_feats.push(u * 0.5);
        }
        for j in 0..spec.out_dim {
            let signal = trunk_feats[row_start + (j % spec.in_dim)] * 0.2;
            let noise = ((rng.next_u32() as f32 / u32::MAX as f32) * 2.0 - 1.0) * 0.01;
            target_hidden.push(signal + noise);
        }
    }
    let data = FeaturePairDataset::new(samples, spec.in_dim, spec.out_dim, trunk_feats, target_hidden)?;
    let (train, val, train_path, val_path) = save_split(&data, val_ratio, seed, out_dir)?;
    let manifest_path = out_dir.join("manifest.json");
    let manifest = serde_json::json!({
        "format": "biweave_feature_pairs_v1",
        "mode": "demo",
        "modality": modality_name,
        "target": target_name,
        "in_dim": spec.in_dim,
        "out_dim": spec.out_dim,
        "samples": samples,
        "val_ratio": val_ratio,
        "seed": seed,
        "train_samples": train.n_samples,
        "val_samples": val.n_samples,
        "train_pairs": train_path.display().to_string(),
        "val_pairs": val_path.display().to_string(),
    });
    fs::write(&manifest_path, serde_json::to_string_pretty(&manifest)?)
        .with_context(|| format!("biweave: writing {}", manifest_path.display()))?;
    Ok(PairsResult {
        mode: "demo".to_string(),
        modality: modality_name.to_string(),
        target: target_name.to_string(),
        in_dim: spec.in_dim,
        out_dim: spec.out_dim,
        train_samples: train.n_samples,
        val_samples: val.n_samples,
        train_path,
        val_path,
        manifest_path: Some(manifest_path),
    })
}

/// Dispatch `biweave_train pairs` across demo / HTTP / offline modes.
pub fn run_pairs(opts: &PairsOptions) -> Result<PairsResult> {
    if opts.demo {
        return build_pairs_demo(
            &opts.modality,
            &opts.target,
            opts.in_dim,
            opts.out_dim,
            opts.samples,
            opts.val_ratio,
            opts.seed,
            &opts.out_dir,
        );
    }
    if let Some(url) = &opts.annul_url {
        let manifest = opts.manifest.as_ref().ok_or_else(|| anyhow!("biweave: --annul-url requires --manifest"))?;
        let trunk = opts.trunk_feats.as_ref().ok_or_else(|| anyhow!("biweave: --annul-url requires --trunk-feats"))?;
        return build_pairs_http(manifest, trunk, url, opts.val_ratio, opts.seed, &opts.out_dir);
    }
    let manifest = opts.manifest.as_ref().ok_or_else(|| anyhow!("biweave: pairs needs --demo, --annul-url, or --manifest/--trunk-feats/--target-embd/--tokenizer"))?;
    let trunk = opts.trunk_feats.as_ref().ok_or_else(|| anyhow!("biweave: offline pairs requires --trunk-feats"))?;
    let embd = opts.target_embd.as_ref().ok_or_else(|| anyhow!("biweave: offline pairs requires --target-embd"))?;
    let tokenizer = opts.tokenizer.as_ref().ok_or_else(|| anyhow!("biweave: offline pairs requires --tokenizer"))?;
    build_pairs_offline(manifest, trunk, embd, tokenizer, opts.val_ratio, opts.seed, &opts.out_dir)
}

#[cfg(test)]
mod tests {
    use super::*;
    use half::bf16;
    use safetensors::tensor::{Dtype, TensorView};
    use crate::biweave::config::{BiweaveModality, NormMode, TargetSpec, TrainConfig};
    use crate::biweave::e2e::{inspect_projector, train_connector};
    use std::net::TcpListener;
    use std::thread;

    const TOKENIZER_JSON: &str = r#"{
        "model": {"type": "WordLevel", "vocab": {"hello": 0, "world": 1, "<unk>": 2}, "unk_token": "<unk>"},
        "normalizer": null,
        "pre_tokenizer": {"type": "Whitespace"},
        "decoder": null,
        "post_processor": null
    }"#;

    fn write_tokenizer(dir: &Path) -> PathBuf {
        let p = dir.join("tokenizer.json");
        fs::write(&p, TOKENIZER_JSON).expect("tokenizer");
        p
    }

    fn write_embd(path: &Path, key: &str, dtype: Dtype, rows: &[Vec<f32>]) -> PathBuf {
        let dim = rows[0].len();
        let mut bytes = Vec::new();
        for row in rows {
            for &v in row {
                match dtype {
                    Dtype::F32 => bytes.extend_from_slice(&v.to_le_bytes()),
                    Dtype::BF16 => bytes.extend_from_slice(&bf16::from_f32(v).to_le_bytes()),
                    _ => unreachable!(),
                }
            }
        }
        let tensors = vec![(key.to_string(), TensorView::new(dtype, vec![rows.len(), dim], &bytes).expect("tensor view"))];
        let bytes = safetensors::serialize(tensors, None).expect("serialize embd");
        fs::write(path, bytes).expect("write embd");
        path.to_path_buf()
    }

    fn write_trunk(path: &Path, rows: &[Vec<f32>]) -> PathBuf {
        let dim = rows[0].len();
        let mut bytes = Vec::new();
        for row in rows {
            for &v in row {
                bytes.extend_from_slice(&v.to_le_bytes());
            }
        }
        let tensors = vec![("trunk_feats".to_string(), TensorView::new(Dtype::F32, vec![rows.len(), dim], &bytes).expect("trunk view"))];
        let bytes = safetensors::serialize(tensors, None).expect("serialize trunk");
        fs::write(path, bytes).expect("write trunk");
        path.to_path_buf()
    }

    fn write_manifest(path: &Path, rows: &[(usize, &str)]) -> PathBuf {
        let text: String = rows.iter().map(|(i, t)| format!("{{\"index\": {i}, \"text\": \"{t}\"}}\n")).collect();
        fs::write(path, text).expect("manifest");
        path.to_path_buf()
    }

    fn offline_setup(dir: &Path, dtype: Dtype, key: &str) -> (PathBuf, PathBuf, PathBuf, PathBuf) {
        let tokenizer = write_tokenizer(dir);
        let embd = write_embd(&dir.join("target_embd.safetensors"), key, dtype, &[vec![1.0, 2.0], vec![3.0, 4.0], vec![5.0, 6.0]]);
        let trunk = write_trunk(&dir.join("trunk.safetensors"), &[vec![0.1, 0.2, 0.3], vec![0.4, 0.5, 0.6]]);
        let manifest = write_manifest(&dir.join("pairs.jsonl"), &[(0, "hello world"), (1, "hello")]);
        (manifest, trunk, embd, tokenizer)
    }

    #[test]
    fn offline_f32_mean_pooling() {
        let dir = tempfile::tempdir().expect("tempdir");
        let (manifest, trunk, embd, tokenizer) = offline_setup(dir.path(), Dtype::F32, "token_embd.weight");
        let out = dir.path().join("out");
        let result = build_pairs_offline(&manifest, &trunk, &embd, &tokenizer, 0.5, 7, &out).expect("offline build");
        assert_eq!((result.in_dim, result.out_dim), (3, 2));
        assert_eq!((result.train_samples, result.val_samples), (1, 1));
        let train = FeaturePairDataset::load_safetensors(&result.train_path).expect("load train");
        let val = FeaturePairDataset::load_safetensors(&result.val_path).expect("load val");
        let mut seen = vec![train.target_hidden.clone(), val.target_hidden.clone()].concat();
        seen.sort_by(|a, b| a.partial_cmp(b).unwrap());
        // "hello world" -> mean([1,2],[3,4]) = [2,3]; "hello" -> [1,2].
        assert!(seen.contains(&2.0) && seen.contains(&3.0) && seen.contains(&1.0));
        assert_eq!(train.trunk_feats.len() + val.trunk_feats.len(), 6);
    }

    #[test]
    fn offline_bf16_and_embed_tokens_key() {
        let dir = tempfile::tempdir().expect("tempdir");
        let (manifest, trunk, embd, tokenizer) = offline_setup(dir.path(), Dtype::BF16, "model.embed_tokens.weight");
        let out = dir.path().join("out");
        let result = build_pairs_offline(&manifest, &trunk, &embd, &tokenizer, 0.5, 7, &out).expect("bf16 offline build");
        assert_eq!((result.in_dim, result.out_dim), (3, 2));
        let train = FeaturePairDataset::load_safetensors(&result.train_path).expect("load train");
        let val = FeaturePairDataset::load_safetensors(&result.val_path).expect("load val");
        let all = [train.target_hidden.clone(), val.target_hidden.clone()].concat();
        assert!(all.contains(&2.0) && all.contains(&3.0), "BF16 mean pool expected [2,3] somewhere: {all:?}");
    }

    #[test]
    fn split_is_deterministic_and_disjoint() {
        let make = || {
            let trunk: Vec<f32> = (0..10 * 4).map(|i| i as f32).collect();
            let target: Vec<f32> = (0..10 * 3).map(|i| 100.0 + i as f32).collect();
            FeaturePairDataset::new(10, 4, 3, trunk, target).expect("dataset")
        };
        let (t1, v1) = split_dataset(&make(), 0.3, 42).expect("split 1");
        let (t2, v2) = split_dataset(&make(), 0.3, 42).expect("split 2");
        assert_eq!((t1.n_samples, v1.n_samples), (7, 3));
        assert_eq!(t1.trunk_feats, t2.trunk_feats);
        assert_eq!(v1.trunk_feats, v2.trunk_feats);
        // First trunk value identifies the source row (row i starts at 4*i).
        let row_of = |ds: &FeaturePairDataset| -> Vec<usize> { ds.trunk_feats.iter().step_by(4).map(|&v| (v as usize) / 4).collect() };
        let mut all = row_of(&t1);
        all.extend(row_of(&v1));
        all.sort_unstable();
        assert_eq!(all, (0..10).collect::<Vec<_>>());
        let mut overlap = row_of(&t1);
        overlap.retain(|r| row_of(&v1).contains(r));
        assert!(overlap.is_empty(), "train/val overlap: {overlap:?}");
    }

    #[test]
    fn demo_round_trip_trains_and_inspects() {
        let dir = tempfile::tempdir().expect("tempdir");
        let out = dir.path().join("demo");
        let result = build_pairs_demo("vision", "custom", Some(16), Some(12), 64, 0.25, 11, &out).expect("demo build");
        assert_eq!((result.train_samples, result.val_samples), (48, 16));
        assert!(result.manifest_path.as_ref().map(|p| p.exists()).unwrap_or(false));
        let manifest: serde_json::Value = serde_json::from_slice(&fs::read(result.manifest_path.as_ref().unwrap()).expect("manifest bytes")).expect("manifest json");
        assert_eq!(manifest["samples"], 64);
        assert_eq!(manifest["in_dim"], 16);
        let train = FeaturePairDataset::load_safetensors(&result.train_path).expect("load demo train");
        let val = FeaturePairDataset::load_safetensors(&result.val_path).expect("load demo val");
        let spec = TargetSpec {
            name: "custom".to_string(),
            modality: BiweaveModality::Vision,
            in_dim: 16,
            out_dim: 12,
            norm_mode: NormMode::LearnedGammaRmsNorm,
            norm_eps: 1e-5,
            gamma_init: 0.05,
            backbone: None,
        };
        let mut cfg = TrainConfig::default_for(spec);
        cfg.steps = 20;
        cfg.batch_size = 8;
        cfg.eval_every = 10;
        let out_path = dir.path().join("connector.safetensors");
        let (_, receipt) = train_connector(&cfg, &train, &val, None, &out_path).expect("train demo pairs");
        assert!(receipt.best_val.loss.is_finite());
        assert!(receipt.best_val.mse.is_finite());
        let insp = inspect_projector(&out_path).expect("inspect demo connector");
        assert!(insp.all_finite);
    }

    #[test]
    fn parse_http_url_variants() {
        assert_eq!(parse_http_url("http://127.0.0.1:8190").expect("parse"), ("127.0.0.1".to_string(), 8190, String::new()));
        assert_eq!(parse_http_url("http://example.test").expect("parse"), ("example.test".to_string(), 80, String::new()));
        assert_eq!(parse_http_url("http://127.0.0.1:8190/api").expect("parse").2, "/api");
        assert!(parse_http_url("https://127.0.0.1:8190").is_err());
    }

    #[test]
    fn http_fetch_against_local_server() {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind");
        let port = listener.local_addr().expect("addr").port();
        let server = thread::spawn(move || {
            let (mut stream, _) = listener.accept().expect("accept");
            let mut buf = Vec::new();
            let mut tmp = [0u8; 4096];
            loop {
                let n = stream.read(&mut tmp).expect("read");
                if n == 0 { break; }
                buf.extend_from_slice(&tmp[..n]);
                if buf.windows(4).any(|w| w == b"\r\n\r\n") {
                    break;
                }
            }
            let body = r#"{"data":[{"embedding":[0.5,-1.25,2.0]}]}"#;
            let resp = format!("HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}", body.len(), body);
            stream.write_all(resp.as_bytes()).expect("write resp");
        });
        let vec = fetch_embedding(&format!("http://127.0.0.1:{port}"), "hello world").expect("fetch");
        assert_eq!(vec, vec![0.5, -1.25, 2.0]);
        server.join().expect("server thread");
    }

    #[test]
    fn mean_pool_ignores_out_of_vocab_ids() {
        let dir = tempfile::tempdir().expect("tempdir");
        let tokenizer = Tokenizer::from_file(write_tokenizer(dir.path())).expect("tokenizer");
        let embd = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]; // vocab 3, dim 2
        let pooled = mean_pool_embedding(&tokenizer, &embd, 3, 2, "hello zzz").expect("pool");
        // zzz -> unk id 2 -> row [5,6]; mean([1,2],[5,6]) = [3,4].
        assert_eq!(pooled, vec![3.0, 4.0]);
    }

    #[test]
    fn run_pairs_dispatch_rejects_partial_offline() {
        let opts = PairsOptions {
            demo: false,
            modality: "vision".to_string(),
            target: "dory2".to_string(),
            in_dim: None,
            out_dim: None,
            samples: 256,
            val_ratio: 0.15,
            seed: 1,
            out_dir: PathBuf::from("nope"),
            manifest: None,
            trunk_feats: None,
            target_embd: None,
            tokenizer: None,
            annul_url: None,
        };
        assert!(run_pairs(&opts).is_err());
    }

    #[test]
    fn resolve_target_presets_and_custom() {
        let dory = resolve_target("dory2", BiweaveModality::Vision, None, None).expect("dory");
        assert_eq!((dory.in_dim, dory.out_dim), (4608, 3072));
        let muse = resolve_target("muse", BiweaveModality::Audio, Some(16), Some(12)).expect("muse");
        assert_eq!((muse.in_dim, muse.out_dim), (16, 12));
        let custom = resolve_target("custom", BiweaveModality::Vision, Some(8), Some(4)).expect("custom");
        assert_eq!((custom.in_dim, custom.out_dim), (8, 4));
        assert!(resolve_target("nope", BiweaveModality::Vision, None, None).is_err());
    }
}
