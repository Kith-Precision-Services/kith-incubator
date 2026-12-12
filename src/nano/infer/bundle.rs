// SPDX-License-Identifier: Apache-2.0
//! Zero-pickle safetensors bundle loader for Nano v2 inference.
//!
//! Loads `config.json`, memory-mapped `model.safetensors` and optional `ns_enc.safetensors`
//! (with O(1) cached byte-offset index), declarative JSON profiles (`route_profile.json`,
//! `triggers.json`), DeBERTa encoder config, and both HuggingFace `tokenizer.json` files
//! without Python or pickle.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fs::File;
use std::path::{Component, Path, PathBuf};

use anyhow::{bail, Context, Result};
use half::{bf16, f16};
use memmap2::Mmap;
use safetensors::{Dtype as StDtype, SafeTensors};
use serde::{Deserialize, Serialize};
use tokenizers::{Tokenizer, TruncationDirection, TruncationParams, TruncationStrategy};

use super::super::loop_block::LoopConfig;

/// Trunk transformer hyperparameters (`config.json -> trunk`).
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub struct TrunkConfig {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub n_layers: usize,
    pub n_heads: usize,
    pub head_dim: usize,
    pub intermediate_size: usize,
    #[serde(default = "default_rms_eps")]
    pub rms_eps: f64,
    #[serde(default = "default_max_seq")]
    pub max_seq: usize,
    #[serde(default = "default_rope_theta")]
    pub rope_theta: f64,
    #[serde(default = "default_dtype")]
    pub dtype: String,
}

fn default_rms_eps() -> f64 { 1e-5 }
fn default_max_seq() -> usize { 2048 }
fn default_rope_theta() -> f64 { 10000.0 }
fn default_dtype() -> String { "bfloat16".to_string() }

impl TrunkConfig {
    /// Convert to `body::Cfg` for interoperability with training/shared code.
    pub fn to_body_cfg(&self) -> super::super::body::Cfg {
        super::super::body::Cfg {
            vocab: self.vocab_size,
            hidden: self.hidden_size,
            layers: self.n_layers,
            heads: self.n_heads,
            head_dim: self.head_dim,
            ffn: self.intermediate_size,
            eps: self.rms_eps,
            theta: self.rope_theta,
        }
    }

    pub fn validate(&self) -> Result<()> {
        if self.vocab_size == 0 || self.hidden_size == 0 || self.n_layers == 0
            || self.n_heads == 0 || self.head_dim == 0 || self.intermediate_size == 0
        {
            bail!("trunk config dimensions must all be > 0: {self:?}");
        }
        if self.n_heads * self.head_dim != self.hidden_size {
            bail!(
                "trunk config n_heads * head_dim ({}) != hidden_size ({})",
                self.n_heads * self.head_dim,
                self.hidden_size
            );
        }
        if self.head_dim % 2 != 0 {
            bail!("trunk config head_dim ({}) must be even for RoPE", self.head_dim);
        }
        if !self.rms_eps.is_finite() || self.rms_eps <= 0.0 {
            bail!("trunk config rms_eps must be finite > 0, got {}", self.rms_eps);
        }
        if !self.rope_theta.is_finite() || self.rope_theta <= 0.0 {
            bail!("trunk config rope_theta must be finite > 0, got {}", self.rope_theta);
        }
        if self.max_seq == 0 {
            bail!("trunk config max_seq must be > 0");
        }
        Ok(())
    }
}

/// Default per-organ temperatures and pool settings (`config.json -> default_temps`).
#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct DefaultTemps {
    #[serde(default = "default_score_temp")]
    pub score: f64,
    #[serde(default = "default_noul_temp")]
    pub noul: f64,
    #[serde(default = "default_choice_temp")]
    pub choice: f64,
    #[serde(default = "default_choice_pool")]
    pub choice_pool: String,
    #[serde(default = "default_true")]
    pub choice_temp_linear: bool,
    #[serde(default = "default_urgency_temp")]
    pub urgency: f64,
    #[serde(default = "default_ns_temp")]
    pub ns: f64,
    #[serde(default)]
    pub noul_pairm_temp_base: Option<f64>,
}

fn default_score_temp() -> f64 { 0.23 }
fn default_noul_temp() -> f64 { 0.23 }
fn default_choice_temp() -> f64 { 0.30 }
fn default_choice_pool() -> String { "mean".to_string() }
fn default_true() -> bool { true }
fn default_urgency_temp() -> f64 { 0.30 }
fn default_ns_temp() -> f64 { 1.00 }

impl Default for DefaultTemps {
    fn default() -> Self {
        Self {
            score: default_score_temp(),
            noul: default_noul_temp(),
            choice: default_choice_temp(),
            choice_pool: default_choice_pool(),
            choice_temp_linear: true,
            urgency: default_urgency_temp(),
            ns: default_ns_temp(),
            noul_pairm_temp_base: None,
        }
    }
}

impl DefaultTemps {
    pub fn validate(&self) -> Result<()> {
        for (name, v) in [
            ("default_temps.score", self.score),
            ("default_temps.noul", self.noul),
            ("default_temps.choice", self.choice),
            ("default_temps.urgency", self.urgency),
            ("default_temps.ns", self.ns),
        ] {
            if !v.is_finite() || v <= 0.0 {
                bail!("{name} must be finite > 0, got {v}");
            }
        }
        if let Some(tb) = self.noul_pairm_temp_base {
            if !tb.is_finite() || tb <= 0.0 {
                bail!("default_temps.noul_pairm_temp_base must be finite > 0, got {tb}");
            }
        }
        Ok(())
    }

    pub fn choice_pair_mean_pool(&self) -> bool {
        matches!(
            self.choice_pool.trim().to_ascii_lowercase().as_str(),
            "mean" | "1" | "true" | "yes"
        )
    }
}

/// Relative paths to weight files (`config.json -> weights`).
#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct WeightsConfig {
    pub model: String,
    #[serde(default)]
    pub ns_enc: Option<String>,
}

/// NLI encoder metadata (`config.json -> ns_enc`).
#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct NsEncMeta {
    pub tpl: String,
    #[serde(default = "default_num_labels")]
    pub num_labels: usize,
    #[serde(default = "default_ns_max_len")]
    pub max_len: usize,
    pub config_path: String,
}

fn default_num_labels() -> usize { 1 }
fn default_ns_max_len() -> usize { 192 }

/// Urgency head metadata (`config.json -> uns`).
#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct UnsMeta {
    pub asks: Vec<String>,
    pub d: usize,
    #[serde(default = "default_nf")]
    pub nf: usize,
    #[serde(default = "default_proj")]
    pub proj: usize,
    #[serde(default = "default_uns_hidden")]
    pub hidden: usize,
    #[serde(default)]
    pub temp: Option<f64>,
    #[serde(default)]
    pub pool: bool,
}

fn default_nf() -> usize { 8 }
fn default_proj() -> usize { 32 }
fn default_uns_hidden() -> usize { 64 }

/// Per-read residual head metadata (`config.json -> rh.reads.<id>`).
#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct ReadHeadMeta {
    pub d: usize,
    #[serde(default = "default_rh_hidden")]
    pub hidden: usize,
    #[serde(default)]
    pub ask: Option<String>,
}

fn default_rh_hidden() -> usize { 32 }

#[derive(Clone, Debug, Default, Deserialize, Serialize)]
pub struct RhMeta {
    #[serde(default)]
    pub reads: BTreeMap<String, ReadHeadMeta>,
}

#[derive(Clone, Debug, Default, Deserialize, Serialize)]
pub struct TokenizersConfig {
    #[serde(default)]
    pub trunk: Option<String>,
    #[serde(default)]
    pub ns_enc: Option<String>,
}

#[derive(Clone, Debug, Default, Deserialize, Serialize)]
pub struct ProfilesConfig {
    #[serde(default)]
    pub route_profile: Option<String>,
    #[serde(default)]
    pub triggers: Option<String>,
}

/// Top-level bundle `config.json`.
#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct BundleConfig {
    pub format: String,
    #[serde(default, alias = "model")]
    pub model_name: Option<String>,
    #[serde(default = "default_fmt_ver")]
    pub format_version: u32,
    pub trunk: TrunkConfig,
    #[serde(rename = "loop", default)]
    pub loop_cfg: Option<LoopConfig>,
    #[serde(default)]
    pub active_heads: Vec<String>,
    #[serde(default)]
    pub default_temps: DefaultTemps,
    #[serde(default)]
    pub score_trim_tilt: Option<f64>,
    #[serde(default)]
    pub noul_room_neg_gate: Option<bool>,
    pub weights: WeightsConfig,
    #[serde(default)]
    pub ns_enc: Option<NsEncMeta>,
    #[serde(default)]
    pub uns: Option<UnsMeta>,
    #[serde(default)]
    pub rh: Option<RhMeta>,
    #[serde(default)]
    pub tokenizers: TokenizersConfig,
    #[serde(default)]
    pub profiles: ProfilesConfig,
}

fn default_fmt_ver() -> u32 { 1 }

impl BundleConfig {
    pub fn has_active_head(&self, name: &str) -> bool {
        self.active_heads.iter().any(|h| h == name)
    }

    pub fn validate(&self) -> Result<()> {
        self.trunk.validate()?;
        if let Some(ref lc) = self.loop_cfg {
            lc.validate(self.trunk.n_layers)?;
        }
        self.default_temps.validate()?;
        if let Some(tilt) = self.score_trim_tilt {
            if !tilt.is_finite() {
                bail!("config.score_trim_tilt must be finite, got {tilt}");
            }
        }
        if let Some(ns) = &self.ns_enc {
            if ns.max_len == 0 {
                bail!("ns_enc.max_len must be > 0");
            }
            if ns.num_labels == 0 {
                bail!("ns_enc.num_labels must be > 0");
            }
        }
        if let Some(uns) = &self.uns {
            if let Some(t) = uns.temp {
                if !t.is_finite() || t <= 0.0 {
                    bail!("uns.temp must be finite > 0, got {t}");
                }
            }
        }
        Ok(())
    }
}

#[derive(Clone, Debug)]
struct TensorMeta {
    dtype: StDtype,
    shape: Vec<usize>,
    start: usize,
    end: usize,
}

/// Memory-mapped safetensors archive with an O(1) pre-indexed tensor offset map
/// and checked BF16/F16/F32/F64 decoding.
pub struct MmapArchive {
    path: PathBuf,
    mmap: Mmap,
    index: HashMap<String, TensorMeta>,
}

impl MmapArchive {
    pub fn open(path: &Path) -> Result<Self> {
        let f = File::open(path).with_context(|| format!("open safetensors {}", path.display()))?;
        // Safety: archive files in a bundle are immutable during inference.
        let mmap = unsafe { Mmap::map(&f) }
            .with_context(|| format!("mmap safetensors {}", path.display()))?;
        let st = SafeTensors::deserialize(&mmap)
            .with_context(|| format!("parse safetensors header {}", path.display()))?;
        let base_ptr = mmap.as_ptr() as usize;
        let mmap_len = mmap.len();
        let mut index = HashMap::with_capacity(st.len());
        for (name, view) in st.tensors() {
            let data = view.data();
            let ptr = data.as_ptr() as usize;
            let start = ptr
                .checked_sub(base_ptr)
                .ok_or_else(|| anyhow::anyhow!("tensor {name} pointer precedes mmap base"))?;
            let end = start
                .checked_add(data.len())
                .ok_or_else(|| anyhow::anyhow!("tensor {name} byte range overflows"))?;
            if end > mmap_len {
                bail!("tensor {name} byte range [{start}..{end}] exceeds mmap len {mmap_len}");
            }
            index.insert(
                name,
                TensorMeta { dtype: view.dtype(), shape: view.shape().to_vec(), start, end },
            );
        }
        Ok(Self { path: path.to_path_buf(), mmap, index })
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn names(&self) -> BTreeSet<String> {
        self.index.keys().cloned().collect()
    }

    pub fn contains(&self, name: &str) -> bool {
        self.index.contains_key(name)
    }

    fn meta(&self, name: &str) -> Result<&TensorMeta> {
        self.index
            .get(name)
            .with_context(|| format!("missing tensor {name} in {}", self.path.display()))
    }

    pub fn shape(&self, name: &str) -> Result<Vec<usize>> {
        Ok(self.meta(name)?.shape.clone())
    }

    /// Read a tensor whole as `f32` (supports `F32`, `BF16`, `F16`, `F64`), validating expected shape if given.
    pub fn read_f32(&self, name: &str, expect_shape: Option<&[usize]>) -> Result<(Vec<usize>, Vec<f32>)> {
        let m = self.meta(name)?;
        if let Some(want) = expect_shape {
            if m.shape.as_slice() != want {
                bail!(
                    "tensor {name} in {} has shape {:?}, expected {want:?}",
                    self.path.display(),
                    m.shape
                );
            }
        }
        let raw = self
            .mmap
            .get(m.start..m.end)
            .with_context(|| format!("tensor {name} slice out of bounds"))?;
        let data = decode_slice_f32(m.dtype, raw, name)?;
        Ok((m.shape.clone(), data))
    }

    /// Read a 1-element scalar tensor as `f32`.
    pub fn read_scalar_f32(&self, name: &str) -> Result<f32> {
        let (shape, data) = self.read_f32(name, None)?;
        if data.len() != 1 {
            bail!("tensor {name} expected 1 scalar element, got shape {shape:?}");
        }
        Ok(data[0])
    }

    /// Read a boolean switch tensor (`>= 0.5`), returning `false` when absent.
    pub fn read_flag(&self, name: &str) -> Result<bool> {
        if !self.contains(name) {
            return Ok(false);
        }
        Ok(self.read_scalar_f32(name)? >= 0.5)
    }

    /// Gather specific rows from a 2D `[V, D]` embedding matrix directly from the memory map
    /// in O(T * D) with checked arithmetic and zero header reparsing.
    pub fn gather_rows_f32(&self, name: &str, ids: &[u32]) -> Result<(usize, Vec<f32>)> {
        let m = self.meta(name)?;
        let (rows, cols) = match m.shape.as_slice() {
            [r, c] => (*r, *c),
            other => bail!("gather_rows_f32: {name} must be 2D, got {other:?}"),
        };
        let elem_bytes = dtype_bytes(m.dtype, name)?;
        let row_bytes = cols
            .checked_mul(elem_bytes)
            .ok_or_else(|| anyhow::anyhow!("gather_rows_f32: row byte size overflow for {name}"))?;
        let raw = self
            .mmap
            .get(m.start..m.end)
            .with_context(|| format!("gather_rows_f32: tensor {name} slice out of bounds"))?;
        let cap = ids
            .len()
            .checked_mul(cols)
            .ok_or_else(|| anyhow::anyhow!("gather_rows_f32: output capacity overflow for {name}"))?;
        let mut out = Vec::with_capacity(cap);
        for &id in ids {
            let r = id as usize;
            if r >= rows {
                bail!("gather_rows_f32: id {r} out of range for {name} [{rows}, {cols}]");
            }
            let start = r
                .checked_mul(row_bytes)
                .ok_or_else(|| anyhow::anyhow!("gather_rows_f32: row offset overflow for {name}"))?;
            let end = start
                .checked_add(row_bytes)
                .ok_or_else(|| anyhow::anyhow!("gather_rows_f32: row end overflow for {name}"))?;
            let slice = raw
                .get(start..end)
                .ok_or_else(|| anyhow::anyhow!("gather_rows_f32: row {r} out of bounds in {name}"))?;
            decode_into_f32(m.dtype, slice, name, &mut out)?;
        }
        Ok((cols, out))
    }

    /// Gather specific scalar elements from a 1D `[V]` vector (e.g. IDF tables) directly from mmap.
    pub fn gather_1d_f32(&self, name: &str, ids: &[u32]) -> Result<Vec<f32>> {
        let m = self.meta(name)?;
        let n = match m.shape.as_slice() {
            [n] => *n,
            other => bail!("gather_1d_f32: {name} must be 1D, got {other:?}"),
        };
        let elem_bytes = dtype_bytes(m.dtype, name)?;
        let raw = self
            .mmap
            .get(m.start..m.end)
            .with_context(|| format!("gather_1d_f32: tensor {name} slice out of bounds"))?;
        let mut out = Vec::with_capacity(ids.len());
        for &id in ids {
            let idx = id as usize;
            if idx >= n {
                bail!("gather_1d_f32: id {idx} out of range for {name} [{n}]");
            }
            let start = idx
                .checked_mul(elem_bytes)
                .ok_or_else(|| anyhow::anyhow!("gather_1d_f32: offset overflow for {name}"))?;
            let end = start
                .checked_add(elem_bytes)
                .ok_or_else(|| anyhow::anyhow!("gather_1d_f32: end overflow for {name}"))?;
            let slice = raw
                .get(start..end)
                .ok_or_else(|| anyhow::anyhow!("gather_1d_f32: index {idx} out of bounds in {name}"))?;
            decode_into_f32(m.dtype, slice, name, &mut out)?;
        }
        Ok(out)
    }
}

fn dtype_bytes(dt: StDtype, name: &str) -> Result<usize> {
    match dt {
        StDtype::F32 => Ok(4),
        StDtype::BF16 | StDtype::F16 => Ok(2),
        StDtype::F64 => Ok(8),
        other => bail!("unsupported safetensors dtype {other:?} for {name}"),
    }
}

fn decode_slice_f32(dt: StDtype, bytes: &[u8], name: &str) -> Result<Vec<f32>> {
    let eb = dtype_bytes(dt, name)?;
    if bytes.len() % eb != 0 {
        bail!("corrupt byte length {} for {name} ({dt:?})", bytes.len());
    }
    let mut out = Vec::with_capacity(bytes.len() / eb);
    decode_into_f32(dt, bytes, name, &mut out)?;
    Ok(out)
}

fn decode_into_f32(dt: StDtype, bytes: &[u8], name: &str, out: &mut Vec<f32>) -> Result<()> {
    match dt {
        StDtype::F32 => {
            for ch in bytes.chunks_exact(4) {
                out.push(f32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]));
            }
        }
        StDtype::BF16 => {
            for ch in bytes.chunks_exact(2) {
                out.push(bf16::from_le_bytes([ch[0], ch[1]]).to_f32());
            }
        }
        StDtype::F16 => {
            for ch in bytes.chunks_exact(2) {
                out.push(f16::from_le_bytes([ch[0], ch[1]]).to_f32());
            }
        }
        StDtype::F64 => {
            for ch in bytes.chunks_exact(8) {
                out.push(f64::from_le_bytes([
                    ch[0], ch[1], ch[2], ch[3], ch[4], ch[5], ch[6], ch[7],
                ]) as f32);
            }
        }
        other => bail!("unsupported safetensors dtype {other:?} for {name}"),
    }
    Ok(())
}

/// Resolve a relative path from `config.json`, refusing empty strings, absolute paths,
/// `..` segments, and symlink escapes outside `root`.
pub fn resolve_rel_path(root: &Path, rel: &str, label: &str) -> Result<PathBuf> {
    if rel.trim().is_empty() {
        bail!("{label}: path must not be empty");
    }
    let p = Path::new(rel);
    if p.is_absolute() {
        bail!("{label}: path {rel:?} must be relative to bundle root");
    }
    let mut saw_normal = false;
    for comp in p.components() {
        match comp {
            Component::ParentDir | Component::RootDir | Component::Prefix(_) => {
                bail!("{label}: path {rel:?} escapes bundle root");
            }
            Component::Normal(_) => saw_normal = true,
            Component::CurDir => {}
        }
    }
    if !saw_normal {
        bail!("{label}: path {rel:?} must name a file or subdirectory inside bundle root");
    }
    let joined = root.join(p);
    let canon_root = std::fs::canonicalize(root)
        .with_context(|| format!("{label}: canonicalize bundle root {}", root.display()))?;
    if joined.exists() {
        let canon_target = std::fs::canonicalize(&joined)
            .with_context(|| format!("{label}: canonicalize {}", joined.display()))?;
        if !canon_target.starts_with(&canon_root) {
            bail!("{label}: resolved path {} escapes bundle root {}", canon_target.display(), canon_root.display());
        }
        return Ok(canon_target);
    }
    Ok(joined)
}

fn load_tokenizer_from_dir(dir: &Path, label: &str) -> Result<Tokenizer> {
    let tok_json = dir.join("tokenizer.json");
    if !tok_json.is_file() {
        bail!("{label}: missing {}", tok_json.display());
    }
    Tokenizer::from_file(&tok_json)
        .map_err(|e| anyhow::anyhow!("{label}: failed to load {}: {e}", tok_json.display()))
}

fn resolve_pad_token_id(tok: &Tokenizer, dir: &Path) -> u32 {
    if let Some(p) = tok.get_padding() {
        return p.pad_id;
    }
    let tc_path = dir.join("tokenizer_config.json");
    if let Ok(txt) = std::fs::read_to_string(&tc_path) {
        if let Ok(v) = serde_json::from_str::<serde_json::Value>(&txt) {
            if let Some(pad_tok) = v.get("pad_token").and_then(|x| x.as_str()) {
                if let Some(id) = tok.token_to_id(pad_tok) {
                    return id;
                }
            }
        }
    }
    0
}

/// Complete zero-pickle Nano v2 safetensors bundle.
pub struct NanoBundle {
    pub root: PathBuf,
    pub config: BundleConfig,
    pub model: MmapArchive,
    pub ns_enc: Option<MmapArchive>,
    pub ns_config: Option<super::deberta::DebertaConfig>,
    pub trunk_tok: Tokenizer,
    pub trunk_pad_id: u32,
    pub ns_tok: Option<Tokenizer>,
    pub ns_organ_loaded: bool,
    pub route_profile: Option<serde_json::Value>,
    pub triggers: Option<serde_json::Value>,
}

impl NanoBundle {
    /// Open and strictly validate a Nano v2 safetensors bundle directory (loading `ns_enc` when configured).
    pub fn open(root: impl AsRef<Path>) -> Result<Self> {
        Self::open_with_options(root, true)
    }

    /// Open a Nano v2 safetensors bundle directory; when `load_ns_organ` is `false`,
    /// skips mmapping `ns_enc.safetensors`, parsing `ns_enc` config, and loading `ns_tok`.
    pub fn open_with_options(root: impl AsRef<Path>, load_ns_organ: bool) -> Result<Self> {
        let root = root.as_ref().to_path_buf();
        let cfg_path = root.join("config.json");
        if !cfg_path.is_file() {
            bail!("missing bundle config: {}", cfg_path.display());
        }
        let cfg_text = std::fs::read_to_string(&cfg_path)
            .with_context(|| format!("read {}", cfg_path.display()))?;
        let config: BundleConfig = serde_json::from_str(&cfg_text)
            .with_context(|| format!("parse {}", cfg_path.display()))?;
        config.validate()?;

        let model_path = resolve_rel_path(&root, &config.weights.model, "weights.model")?;
        let model = MmapArchive::open(&model_path)?;
        // Validate core trunk embedding & final norm shapes immediately
        let emb_shape = model.shape("embed.weight")?;
        let want_emb = [config.trunk.vocab_size, config.trunk.hidden_size];
        if emb_shape.as_slice() != want_emb {
            bail!("embed.weight shape {emb_shape:?} != expected {want_emb:?}");
        }
        let fn_shape = model.shape("final_norm.weight")?;
        if fn_shape.as_slice() != [config.trunk.hidden_size] {
            bail!("final_norm.weight shape {fn_shape:?} != [{}]", config.trunk.hidden_size);
        }

        // Load trunk tokenizer (config path or fallback directories)
        let trunk_tok_dir = if let Some(rel) = &config.tokenizers.trunk {
            resolve_rel_path(&root, rel, "tokenizers.trunk")?
        } else if root.join("tokenizers/trunk/tokenizer.json").is_file() {
            root.join("tokenizers/trunk")
        } else {
            root.join("gemma-4-tok")
        };
        let trunk_tok = load_tokenizer_from_dir(&trunk_tok_dir, "trunk tokenizer")?;
        let trunk_pad_id = resolve_pad_token_id(&trunk_tok, &trunk_tok_dir);

        // Optional DeBERTa NLI encoder archive, config, and pre-configured tokenizer
        let (ns_enc, ns_config, ns_tok) = if load_ns_organ {
            if let Some(ns_meta) = &config.ns_enc {
                let ns_w_rel = config
                    .weights
                    .ns_enc
                    .as_deref()
                    .context("config.json carries ns_enc but weights.ns_enc is missing")?;
                let ns_w_path = resolve_rel_path(&root, ns_w_rel, "weights.ns_enc")?;
                let ns_archive = MmapArchive::open(&ns_w_path)?;

                let ns_cfg_path = resolve_rel_path(&root, &ns_meta.config_path, "ns_enc.config_path")?;
                let ns_cfg_text = std::fs::read_to_string(&ns_cfg_path)
                    .with_context(|| format!("read {}", ns_cfg_path.display()))?;
                let mut ns_cfg: super::deberta::DebertaConfig = serde_json::from_str(&ns_cfg_text)
                    .with_context(|| format!("parse {}", ns_cfg_path.display()))?;
                ns_cfg.num_labels = ns_meta.num_labels;
                ns_cfg.validate()?;

                let ns_tok_dir = if let Some(rel) = &config.tokenizers.ns_enc {
                    resolve_rel_path(&root, rel, "tokenizers.ns_enc")?
                } else if root.join("tokenizers/ns_enc/tokenizer.json").is_file() {
                    root.join("tokenizers/ns_enc")
                } else {
                    root.join("ns-enc-tok")
                };
                let mut ns_t = load_tokenizer_from_dir(&ns_tok_dir, "ns_enc tokenizer")?;
                // Configure longest-first truncation ONCE at bundle open (never clone 128K vocab per call)
                ns_t.with_truncation(Some(TruncationParams {
                    max_length: ns_meta.max_len,
                    strategy: TruncationStrategy::LongestFirst,
                    stride: 0,
                    direction: TruncationDirection::Right,
                }))
                .map_err(|e| anyhow::anyhow!("ns_enc tokenizer truncation config failed: {e}"))?;
                (Some(ns_archive), Some(ns_cfg), Some(ns_t))
            } else {
                (None, None, None)
            }
        } else {
            (None, None, None)
        };

        // Optional declarative profiles
        let route_profile = if let Some(rel) = &config.profiles.route_profile {
            let p = resolve_rel_path(&root, rel, "profiles.route_profile")?;
            let txt = std::fs::read_to_string(&p).with_context(|| format!("read {}", p.display()))?;
            Some(serde_json::from_str(&txt).with_context(|| format!("parse {}", p.display()))?)
        } else if root.join("route_profile.json").is_file() {
            let txt = std::fs::read_to_string(root.join("route_profile.json"))?;
            Some(serde_json::from_str(&txt)?)
        } else {
            None
        };

        let triggers = if let Some(rel) = &config.profiles.triggers {
            let p = resolve_rel_path(&root, rel, "profiles.triggers")?;
            let txt = std::fs::read_to_string(&p).with_context(|| format!("read {}", p.display()))?;
            Some(serde_json::from_str(&txt).with_context(|| format!("parse {}", p.display()))?)
        } else if root.join("triggers.json").is_file() {
            let txt = std::fs::read_to_string(root.join("triggers.json"))?;
            Some(serde_json::from_str(&txt)?)
        } else {
            None
        };

        let ns_organ_loaded = ns_enc.is_some();
        Ok(Self {
            root,
            config,
            model,
            ns_enc,
            ns_config,
            trunk_tok,
            trunk_pad_id,
            ns_tok,
            ns_organ_loaded,
            route_profile,
            triggers,
        })
    }

    /// Encode text with the trunk tokenizer without special tokens (`add_special_tokens=False`),
    /// truncated to `max_seq`, falling back to `[trunk_pad_id]` when empty.
    pub fn encode_trunk_ids(&self, text: &str) -> Result<Vec<u32>> {
        let enc = self
            .trunk_tok
            .encode(text, false)
            .map_err(|e| anyhow::anyhow!("trunk tokenizer encode failed: {e}"))?;
        let mut ids = enc.get_ids().to_vec();
        if ids.len() > self.config.trunk.max_seq {
            ids.truncate(self.config.trunk.max_seq);
        }
        if ids.is_empty() {
            ids.push(self.trunk_pad_id);
        }
        Ok(ids)
    }
}
