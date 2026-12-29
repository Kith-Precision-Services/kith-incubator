// SPDX-License-Identifier: Apache-2.0
//! The DFlash-2 drafter on Vulkan: forward, exact backward, LoRA OR full-weight (`--train-full`)
//! training on every matrix + RMSNorm, optional compact `d2t` LM head projection, and AdamW.
//!
//! The mathematics is Annul's serving graph (`dflash2_draft_block_aql`, `commit_dflash2_taps_aql`):
//!   context  n = rms(fc(taps)); per layer K = rope(k_norm(k_proj n)), V = v_proj n
//!   block    x0 = raw embeddings of [anchor, mask x (B - 1)]; per layer
//!            n = rms x; dyn = conv_proj n; c = conv0(n); a = attend(c -> context window | own block); x += conv1(o_proj a)
//!            the same around SwiGLU
//!   head     h = rms x; u = lm_head h (no output multiplier, no softcap); top-k, then optional path selector
//! A step holds many blocks over one crop of context, each block seeing only what lies before its anchor.

use std::collections::BTreeMap;
use std::io::Write;
use std::path::Path;

use anyhow::{anyhow, bail, Context, Result};
use half::bf16;
use rand_chacha::rand_core::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use serde_json::{json, Value};

use super::data::remap_window_d2t;
use super::rt::{Rt, Sh, T};
use crate::glimmer::load::ShardedSafetensors;
use crate::nemochonk::D2tMap;

#[derive(Clone, Debug, PartialEq)]
pub struct Shape {
    pub d: usize,
    pub h: usize,
    pub nq: usize,
    pub nkv: usize,
    pub hd: usize,
    pub layers: usize,
    pub taps: Vec<usize>,
    pub b: usize,
    pub group: usize,
    pub sel_rank: usize,
    pub sel_k: usize,
    pub v: usize,
    pub window: usize,
    pub mask_id: u32,
    pub eps: f32,
    pub theta: f64,
    pub is_causal: bool,
}

fn json_usize(v: &Value, keys: &[&str]) -> Option<usize> {
    for k in keys {
        if let Some(n) = v.get(*k).and_then(Value::as_u64) {
            return Some(n as usize);
        }
    }
    None
}

fn json_f64(v: &Value, keys: &[&str]) -> Option<f64> {
    for k in keys {
        if let Some(n) = v.get(*k).and_then(Value::as_f64) {
            return Some(n);
        }
    }
    None
}

fn json_usize_vec(v: &Value, keys: &[&str]) -> Option<Vec<usize>> {
    for k in keys {
        if let Some(arr) = v.get(*k).and_then(Value::as_array) {
            let mut out = Vec::with_capacity(arr.len());
            for item in arr {
                out.push(item.as_u64()? as usize);
            }
            return Some(out);
        }
    }
    None
}

impl Shape {
    /// Default 5-layer SWA DFlash-2 architecture for Mistral 5 NemoChonk-Nano.
    pub fn nano_5l_default() -> Shape {
        Shape {
            d: 3072,
            h: 8192,
            nq: 24,
            nkv: 4,
            hd: 128,
            layers: 5,
            taps: vec![3, 12, 22, 32, 39],
            b: 12,
            group: 64,
            sel_rank: 0,
            sel_k: 16,
            v: 262_144,
            window: 2048,
            mask_id: 0,
            eps: 1e-5,
            theta: 1_000_000.0,
            is_causal: false,
        }
    }

    /// Read a HuggingFace `config.json` from an existing assistant directory.
    pub fn read(dir: &Path) -> Result<Shape> {
        Self::from_json_file(&dir.join("config.json"))
    }

    /// Parse either a HuggingFace `config.json` (with nested `dflash_config` & `rope_parameters`)
    /// or a compact flat `--init-config <json>` (e.g. `n_layers`, `dim`, `intermediate_size`,
    /// `n_heads`, `n_kv_heads`, `head_dim`, `sliding_window`, `block_size`, `target_layer_ids`).
    pub fn from_json_file(path: &Path) -> Result<Shape> {
        let raw = std::fs::read_to_string(path).with_context(|| format!("read {}", path.display()))?;
        Self::from_json_str(&raw).with_context(|| format!("parse {}", path.display()))
    }

    pub fn from_json_str(raw: &str) -> Result<Shape> {
        let root: Value = serde_json::from_str(raw)?;
        let df = root.get("dflash_config").unwrap_or(&Value::Null);
        let rp = root.get("rope_parameters").unwrap_or(&Value::Null);

        let d = json_usize(&root, &["hidden_size", "dim"])
            .ok_or_else(|| anyhow!("missing hidden_size / dim"))?;
        let h = json_usize(&root, &["intermediate_size", "ffn_dim"])
            .ok_or_else(|| anyhow!("missing intermediate_size"))?;
        let layers = json_usize(&root, &["num_hidden_layers", "n_layers"])
            .ok_or_else(|| anyhow!("missing num_hidden_layers / n_layers"))?;
        let nq = json_usize(&root, &["num_attention_heads", "n_heads"])
            .ok_or_else(|| anyhow!("missing num_attention_heads / n_heads"))?;
        let nkv = json_usize(&root, &["num_key_value_heads", "n_kv_heads"])
            .ok_or_else(|| anyhow!("missing num_key_value_heads / n_kv_heads"))?;
        let hd = json_usize(&root, &["head_dim"]).unwrap_or_else(|| d / nq.max(1));
        let window = json_usize(&root, &["sliding_window"]).unwrap_or(2048);
        let v = json_usize(&root, &["vocab_size"]).unwrap_or(262_144);
        let eps = json_f64(&root, &["rms_norm_eps"]).unwrap_or(1e-5) as f32;
        let theta = json_f64(rp, &["rope_theta"])
            .or_else(|| json_f64(&root, &["rope_theta"]))
            .unwrap_or(1_000_000.0);

        let b = json_usize(df, &["block_size"])
            .or_else(|| json_usize(&root, &["block_size"]))
            .unwrap_or(12);
        let mask_id = json_usize(df, &["mask_token_id"])
            .or_else(|| json_usize(&root, &["mask_token_id"]))
            .unwrap_or(0) as u32;
        let mut taps = json_usize_vec(df, &["target_layer_ids"])
            .or_else(|| json_usize_vec(&root, &["target_layer_ids"]))
            .ok_or_else(|| anyhow!("missing target_layer_ids"))?;
        let is_causal = df
            .get("is_causal")
            .and_then(Value::as_bool)
            .or_else(|| root.get("is_causal").and_then(Value::as_bool))
            .unwrap_or(false);
        let num_target_layers = json_usize(&root, &["num_target_layers"]).unwrap_or(0);
        let tap_mode = df.get("tap_mode").and_then(Value::as_str).unwrap_or("");
        if num_target_layers == 72 && tap_mode == "readout" && taps == [5, 21, 39, 57, 72] {
            // Map Megatron 72-sublayer mixer-readout indices to Annul's 40-block cache indices.
            taps = vec![2, 11, 21, 31, 39];
        }
        let default_group = if d % 64 == 0 {
            64
        } else if d % 32 == 0 {
            32
        } else if d % 16 == 0 {
            16
        } else {
            1
        };
        let group = json_usize(df, &["conv_group_size"])
            .or_else(|| json_usize(&root, &["conv_group_size"]))
            .unwrap_or(default_group);
        let sel_rank = json_usize(df, &["selector_rank"])
            .or_else(|| json_usize(&root, &["selector_rank"]))
            .unwrap_or(0);
        let sel_k = json_usize(df, &["selector_top_k"])
            .or_else(|| json_usize(&root, &["selector_top_k"]))
            .unwrap_or(16);

        let shape = Shape {
            d,
            h,
            nq,
            nkv,
            hd,
            layers,
            taps,
            b,
            group,
            sel_rank,
            sel_k,
            v,
            window,
            mask_id,
            eps,
            theta,
            is_causal,
        };
        shape.validate()?;
        Ok(shape)
    }

    pub fn validate(&self) -> Result<()> {
        if self.d == 0 || self.h == 0 || self.layers == 0 || self.v == 0 {
            bail!("d/h/layers/v must all be non-zero");
        }
        if self.nq == 0 || self.nkv == 0 || !self.nq.is_multiple_of(self.nkv) {
            bail!("n_heads={} must be a positive multiple of n_kv_heads={}", self.nq, self.nkv);
        }
        if self.hd == 0 || !self.hd.is_multiple_of(2) || self.hd > 128 {
            bail!("head_dim={} must be even and in 2..=128", self.hd);
        }
        if self.taps.is_empty() {
            bail!("target_layer_ids must not be empty");
        }
        if self.b < 2 {
            bail!("block_size={} must be >= 2", self.b);
        }
        if self.group == 0 || !self.d.is_multiple_of(self.group) {
            bail!("conv_group_size={} must divide dim={}", self.group, self.d);
        }
        if self.sel_k == 0 || self.sel_k > 32 {
            bail!("selector_top_k={} must be in 1..=32", self.sel_k);
        }
        if self.sel_rank > 256 {
            bail!("selector_rank={} must be <= 256 (df2_sel shared memory bound)", self.sel_rank);
        }
        Ok(())
    }

    /// Serialize in HuggingFace DFlash-2 `config.json` format for Annul and `glimmer-dflash2-eval`.
    pub fn to_hf_config_json(&self) -> Value {
        json!({
            "hidden_size": self.d,
            "intermediate_size": self.h,
            "num_hidden_layers": self.layers,
            "num_attention_heads": self.nq,
            "num_key_value_heads": self.nkv,
            "head_dim": self.hd,
            "rms_norm_eps": self.eps,
            "vocab_size": self.v,
            "sliding_window": self.window,
            "is_causal": self.is_causal,
            "rope_parameters": {
                "rope_theta": self.theta,
            },
            "dflash_config": {
                "block_size": self.b,
                "mask_token_id": self.mask_id,
                "target_layer_ids": self.taps,
                "conv_group_size": self.group,
                "selector_rank": self.sel_rank,
                "selector_top_k": self.sel_k,
                "is_causal": self.is_causal,
            }
        })
    }

    pub fn hpg(&self) -> usize {
        self.nq / self.nkv
    }
    pub fn qdim(&self) -> usize {
        self.nq * self.hd
    }
    pub fn kvdim(&self) -> usize {
        self.nkv * self.hd
    }
    pub fn dyn_dim(&self) -> usize {
        4 * self.d / self.group
    }

    /// Every matrix in the drafter: `(name, out, in)`. `mlp.gate_up_proj` is gate over up, as Annul packs it.
    pub fn matrices(&self) -> Vec<(String, usize, usize)> {
        let mut v = vec![("fc".to_string(), self.d, self.taps.len() * self.d)];
        for l in 0..self.layers {
            for (n, o, i) in [
                ("attention_conv.kernel_projection", self.dyn_dim(), self.d),
                ("mlp_conv.kernel_projection", self.dyn_dim(), self.d),
                ("self_attn.q_proj", self.qdim(), self.d),
                ("self_attn.k_proj", self.kvdim(), self.d),
                ("self_attn.v_proj", self.kvdim(), self.d),
                ("self_attn.o_proj", self.d, self.qdim()),
                ("mlp.gate_up_proj", 2 * self.h, self.d),
                ("mlp.down_proj", self.d, self.h),
            ] {
                v.push((format!("layers.{l}.{n}"), o, i));
            }
        }
        v
    }
}

/// Where the weights come from: safetensors on disk, from-scratch Xavier/normal init, or a test source.
pub trait Source {
    fn bf16(&mut self, name: &str, shape: &[usize]) -> Result<Vec<u16>>;
    fn f32(&mut self, name: &str, shape: &[usize]) -> Result<Vec<f32>>;
    /// Rows `lo..hi` of the target's lm_head.
    fn head(&mut self, lo: usize, hi: usize) -> Result<Vec<u16>>;
    /// Gather specific target rows `ids` of the target's lm_head (`[ids.len(), d]`).
    fn head_indexed(&mut self, ids: &[u32]) -> Result<Vec<u16>> {
        if ids.is_empty() {
            return Ok(Vec::new());
        }
        let max_id = ids.iter().copied().max().unwrap_or(0) as usize;
        let all = self.head(0, max_id + 1)?;
        let d = all.len() / (max_id + 1);
        let mut out = Vec::with_capacity(ids.len() * d);
        for &id in ids {
            let r = id as usize;
            out.extend_from_slice(&all[r * d..(r + 1) * d]);
        }
        Ok(out)
    }
}

pub struct DirSource<'a> {
    pub st: ShardedSafetensors,
    pub mouth: &'a super::data::Mouth,
}

impl Source for DirSource<'_> {
    fn bf16(&mut self, name: &str, shape: &[usize]) -> Result<Vec<u16>> {
        self.st.read_bf16(name, shape)
    }
    fn f32(&mut self, name: &str, shape: &[usize]) -> Result<Vec<f32>> {
        self.st.read_f32_with_shift(name, shape, false)
    }
    fn head(&mut self, lo: usize, hi: usize) -> Result<Vec<u16>> {
        self.mouth.head_bf16(lo, hi)
    }
    fn head_indexed(&mut self, ids: &[u32]) -> Result<Vec<u16>> {
        self.mouth.head_bf16_indexed(ids)
    }
}

/// Deterministic Xavier/normal from-scratch initializer for `--train-full --init-config <json>`.
pub struct InitSource<'a> {
    pub shape: Shape,
    pub mouth: &'a super::data::Mouth,
    rng: ChaCha8Rng,
}

impl<'a> InitSource<'a> {
    pub fn new(shape: Shape, mouth: &'a super::data::Mouth, seed: u64) -> Self {
        Self {
            shape,
            mouth,
            rng: ChaCha8Rng::seed_from_u64(seed ^ 0xDF20_1A17),
        }
    }

    fn next_normal(&mut self) -> f32 {
        let u1 = ((self.rng.next_u32() as f64) + 1.0) / ((u32::MAX as f64) + 2.0);
        let u2 = (self.rng.next_u32() as f64) / ((u32::MAX as f64) + 1.0);
        ((-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()) as f32
    }

    fn init_tensor(&mut self, name: &str, shape: &[usize]) -> Vec<f32> {
        let n: usize = shape.iter().product();
        if name.contains("norm") {
            return vec![1.0f32; n];
        }
        if name.contains("base_kernel") {
            // [2, 2, d]: tap 0 = 1.0, tap 1 = 0.0 for both sides -> identity conv at step 0.
            let d = *shape.last().unwrap_or(&1);
            let mut out = vec![0.0f32; n];
            for side in 0..2 {
                let off = (side * 2) * d;
                if off + d <= n {
                    out[off..off + d].fill(1.0);
                }
            }
            return out;
        }
        let fan_out = shape.first().copied().unwrap_or(1).max(1) as f64;
        let fan_in = shape.last().copied().unwrap_or(1).max(1) as f64;
        let std = if name.contains("kernel_projection") {
            (0.01 / fan_in.sqrt()) as f32
        } else if name.contains("codebook") {
            0.02f32
        } else {
            let xavier = (2.0 / (fan_in + fan_out)).sqrt();
            let scaled = if name.ends_with("o_proj.weight") || name.ends_with("down_proj.weight") {
                xavier / (2.0 * self.shape.layers.max(1) as f64).sqrt()
            } else {
                xavier
            };
            scaled as f32
        };
        (0..n).map(|_| self.next_normal() * std).collect()
    }
}

impl Source for InitSource<'_> {
    fn bf16(&mut self, name: &str, shape: &[usize]) -> Result<Vec<u16>> {
        Ok(self
            .init_tensor(name, shape)
            .into_iter()
            .map(|x| bf16::from_f32(x).to_bits())
            .collect())
    }
    fn f32(&mut self, name: &str, shape: &[usize]) -> Result<Vec<f32>> {
        Ok(self.init_tensor(name, shape))
    }
    fn head(&mut self, lo: usize, hi: usize) -> Result<Vec<u16>> {
        self.mouth.head_bf16(lo, hi)
    }
    fn head_indexed(&mut self, ids: &[u32]) -> Result<Vec<u16>> {
        self.mouth.head_bf16_indexed(ids)
    }
}

/// Construction options for `Drafter::new_with_opts`.
#[derive(Clone, Debug)]
pub struct DrafterOpts {
    pub rank: usize,
    pub train_full: bool,
    pub train_selector_only: bool,
    pub freeze_codebooks: bool,
    pub orig_config_json: Option<String>,
    pub max_l: usize,
    pub max_m: usize,
    pub max_k: usize,
    pub projected: bool,
    pub d2t: Option<D2tMap>,
}

/// One trainable tensor's place in the flat parameter buffer.
#[derive(Clone, Debug)]
pub struct Param {
    pub name: String,
    pub rows: usize,
    pub cols: usize,
    pub off: usize,
}

struct Lin {
    w: T,
    o: usize,
    i: usize,
    /// Full-weight trainable views `(W [o, i], dW [o, i])` in F32 when `--train-full` is enabled.
    full: Option<(T, T)>,
    /// LoRA views `(A [r, i], B [o, r], dA, dB)` in F32 when LoRA mode is enabled.
    lora: Option<(T, T, T, T)>,
}

struct NormParam {
    w: T,
    dw: Option<T>,
}

struct Layer {
    ln1: NormParam,
    ln2: NormParam,
    qn: T,
    kn: T,
    base1: T,
    base2: T,
    conv1: Lin,
    conv2: Lin,
    q: Lin,
    k: Lin,
    v: Lin,
    o: Lin,
    gu: Lin,
    dn: Lin,
}

/// What a layer's backward needs back from its forward.
struct Tape {
    x: T,
    n1: T,
    dyn1: T,
    c1: T,
    q: T,
    k: T,
    qg: T,
    kg: T,
    vg: T,
    kc: T,
    kcg: T,
    vcg: T,
    og: T,
    a: T,
    o: T,
    x2: T,
    n2: T,
    dyn2: T,
    c2: T,
    gu: T,
    h: T,
    dn: T,
}

/// Step-wide scratch, sized for the largest window.
struct Scratch {
    taps: T,
    cs_ctx: T,
    cs_blk: T,
    anc: T,
    fc: T,
    ctx: T,
    vraw: T,
    s: T,
    g: T,
    xf: T,
    hf: T,
    z: T,
    hp: T,
    ci: T,
    cv: T,
    par: T,
    ti: T,
    tp: T,
    wt: T,
    st: T,
    st2: T,
    dhp: T,
    sd_out: T,
    dpred_row: T,
    gate_row: T,
    rinv: T,
    // gradients
    gx: T,
    dhf: T,
    dd: T,
    ddyn: T,
    dh: T,
    dgu: T,
    dc: T,
    dn: T,
    da: T,
    dag: T,
    dqg: T,
    dkg: T,
    dvg: T,
    dkcg: T,
    dvcg: T,
    dq: T,
    dkv: T,
    dctx: T,
    dfc: T,
    u: T,
    norm: T,
}

/// One crop of a walk with its blocks. `l` context rows, `m` anchors, `t = m * b` block rows.
#[derive(Clone, Default)]
pub struct Window {
    pub l: usize,
    pub m: usize,
    /// Rows of a block, the anchor's among them: the drafter's own block, or a shorter one as a crowded serve drafts it.
    pub b: usize,
    /// Absolute position of the crop's first row.
    pub pos0: usize,
    /// [l, taps * d] BF16, or empty when `ctx` is given.
    pub taps: Vec<u16>,
    /// [l, d]: the context as the served drafter's first projection made it.
    pub ctx: Vec<f32>,
    /// Anchor positions inside the crop; a block sees context rows below its anchor.
    pub anchors: Vec<u32>,
    /// [t, d] raw embeddings of [anchor token, mask, ...].
    pub x0: Vec<f32>,
    /// [t, 2]: the true token before a slot, and the slot's own.
    pub pairs: Vec<u32>,
    /// [t, k] target distribution for a slot, zero probability where unused.
    pub ti: Vec<u32>,
    pub tp: Vec<f32>,
    /// [t] loss weight, 0 for anchors and for slots outside the supervised turn.
    pub wt: Vec<f32>,
}

#[derive(Clone, Copy, Debug)]
pub struct LossMix {
    pub ce: f32,
    pub tv: f32,
    pub sel_ce: f32,
    pub sel_tv: f32,
    /// The draft tree's own edge score on a token drawn with the noise shared with the target, at this `sigma`.
    pub edge: f32,
    pub sigma: f32,
    /// 0: slots keep the window's weights. Above 0: a slot weighs what its acceptance adds to the block's landed length,
    /// were every slot's acceptance `a` worth `a^reach`.
    pub reach: f32,
}

/// The slope of a block's landed length `sum_j prod_{i <= j} a_i^reach` in each slot's acceptance, scaled to sum to 1 over the
/// window. `accept` and `live` run over `[blocks, b]`; slot 0 is the anchor.
pub fn reach_weights(accept: &[f32], live: &[f32], b: usize, reach: f32) -> Vec<f32> {
    let mut w = vec![0.0f32; accept.len()];
    for (w, (a, l)) in w.chunks_exact_mut(b).zip(accept.chunks_exact(b).zip(live.chunks_exact(b))) {
        let a: Vec<f32> = a.iter().zip(l).map(|(a, l)| if *l > 0.0 { a.clamp(0.02, 1.0).powf(reach) } else { 0.0 }).collect();
        let mut before = 1.0;
        let mut after = vec![1.0f32; b + 1];
        for k in (1..b).rev() {
            after[k] = 1.0 + a[k] * after[k + 1];
        }
        for k in 1..b {
            if l[k] <= 0.0 {
                break;
            }
            w[k] = before * after[k + 1];
            before *= a[k];
        }
    }
    let z: f32 = w.iter().sum();
    if z > 0.0 {
        w.iter_mut().for_each(|x| *x /= z);
    }
    w
}

/// Draws of the shared noise a row learns from at once.
pub const EDGE_DRAWS: u32 = 8;

/// Static power-of-2 loss scale used when `Rt::cm_f16` (FP16 cooperative matrix) is active.
/// Keeps negative-class softmax gradients (~1.7e-7 at 32K vocab) >11x above FP16 min normal
/// (`6.1e-5`) while keeping positive-class gradients (~5.7e-3 * 4096 = 23.3) well below FP16 max (`65504`).
pub const LOSS_SCALE_F16: f32 = 4096.0;

/// Per block row: `[ce, tv, accept, lse]` of the head and `[ce, accept, mass, edge odds]` of the selector.
pub struct Stats {
    pub head: Vec<[f32; 4]>,
    pub sel: Vec<[f32; 4]>,
}

/// What the tree builder reads: per block row the top candidates and their selector-free logits, and selector gates.
pub struct Draft {
    pub ids: Vec<u32>,
    pub vals: Vec<f32>,
    pub gates: Vec<f32>,
}

pub struct Drafter {
    pub shape: Shape,
    pub rank: usize,
    pub train_full: bool,
    pub train_selector_only: bool,
    pub freeze_codebooks: bool,
    pub d2t: Option<D2tMap>,
    pub head_vocab: usize,
    pub params: Vec<Param>,
    pub n_params: usize,
    pub n_wd_params: usize,
    pub n_anchor_params: usize,
    pub p: T,
    p0: T,
    g: T,
    am: T,
    av: T,
    avg: T,
    fc: Option<Lin>,
    hnorm: NormParam,
    fnorm: NormParam,
    layers: Vec<Layer>,
    head: T,
    hproj: Option<(T, T)>,
    pred: T,
    succ: T,
    d_pred: Option<T>,
    d_succ: Option<T>,
    succ_base_bf16: Option<Vec<u16>>,
    orig_config_json: Option<String>,
    tapes: Vec<Tape>,
    s: Scratch,
    max_l: usize,
    max_t: usize,
    max_k: usize,
    projected: bool,
    b: std::cell::Cell<usize>,
    /// Retained frozen non-trainable tensors for clean BF16 export (`--train-full` / `--train-selector-only`).
    export_extras: Vec<(String, Vec<usize>, Vec<u16>)>,
}

fn f(x: f32) -> u32 {
    x.to_bits()
}

/// One product of `df2_mm`: `C[i, j] (+)= alpha sum_k A(i, k) B(j, k)`, an operand given with whether it is BF16.
pub(super) struct Mm<'a> {
    pub a: (&'a T, bool),
    pub b: (&'a T, bool),
    pub c: &'a T,
    pub ta: bool,
    pub tb: bool,
    pub acc: bool,
    pub m: usize,
    pub n: usize,
    pub k: usize,
    pub lda: usize,
    pub ldb: usize,
    pub ldc: usize,
    pub alpha: f32,
    /// (count, stride of A, of B, of C)
    pub batch: (usize, usize, usize, usize),
}

/// The cooperative product's workgroup: subgroups down and across, 16 x 16 tiles each holds down and across.
#[derive(Clone, Copy, Debug)]
pub(super) struct Tile(pub u32, pub u32, pub u32, pub u32);

/// Cooperative matrix workgroup shape: 4x4 subgroups, 2x2 16x16 tiles per subgroup.
pub(super) const TILE: Tile = Tile(4, 4, 2, 2);

pub(super) fn product(rt: &Rt, x: Mm) -> Result<()> {
    product_in(rt, x, TILE)
}

pub(super) fn product_in(rt: &Rt, x: Mm, t: Tile) -> Result<()> {
    let form = [x.a.1 as u32, x.b.1 as u32, x.ta as u32, x.tb as u32, x.acc as u32];
    let (nb, sa, sb, sc) = x.batch;
    let push = [x.m, x.n, x.k, x.lda, sa, x.ldb, sb, x.ldc, sc].map(|v| v as u32);
    let push: Vec<u32> = push.into_iter().chain([f(x.alpha)]).collect();
    let bufs = [x.a.0, x.b.0, x.c];
    let groups = |bm: u32, bn: u32| [(x.n as u32).div_ceil(bn), (x.m as u32).div_ceil(bm), nb as u32];
    if !rt.cm {
        return rt.run(Sh::Mm, &form, &bufs, &push, groups(8, 8));
    }
    let Tile(gm, gn, wm, wn) = t;
    let spec: Vec<u32> = form.into_iter().chain([gm * gn * 64, gm, gn, wm, wn]).collect();
    let sh = if rt.cm_f16 { Sh::MmCmF16 } else { Sh::MmCm };
    rt.run(sh, &spec, &bufs, &push, groups(16 * gm * wm, 16 * gn * wn))
}

impl Drafter {
    /// Existing LoRA constructor preserved verbatim for callers and tests.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        rt: &Rt,
        shape: Shape,
        src: &mut dyn Source,
        rank: usize,
        max_l: usize,
        max_m: usize,
        max_k: usize,
        projected: bool,
    ) -> Result<Drafter> {
        Self::new_with_opts(
            rt,
            shape,
            src,
            DrafterOpts {
                rank,
                train_full: false,
                train_selector_only: false,
                freeze_codebooks: false,
                orig_config_json: None,
                max_l,
                max_m,
                max_k,
                projected,
                d2t: None,
            },
        )
    }

    /// Construct a DFlash-2 drafter in LoRA mode, full-weight direct AdamW mode (`train_full = true`),
    /// or frozen-trunk trainable-selector mode (`train_selector_only = true`), with optional compact `d2t` LM head projection.
    pub fn new_with_opts(rt: &Rt, shape: Shape, src: &mut dyn Source, opts: DrafterOpts) -> Result<Drafter> {
        shape.validate()?;
        if opts.train_full && opts.train_selector_only {
            bail!("train_full and train_selector_only are mutually exclusive");
        }
        if (opts.train_full || opts.train_selector_only) && opts.rank > 0 {
            bail!("train_full / train_selector_only and LoRA rank > 0 are mutually exclusive (set rank=0)");
        }
        if opts.train_selector_only && shape.sel_rank == 0 {
            bail!("train_selector_only requires selector_rank > 0 in model config");
        }
        if opts.freeze_codebooks && !opts.train_selector_only {
            bail!("freeze_codebooks requires --train-selector-only");
        }
        let train_full = opts.train_full;
        let train_selector_only = opts.train_selector_only;
        let freeze_codebooks = opts.freeze_codebooks;
        let train_codebooks = train_selector_only && !freeze_codebooks;
        let rank = if train_full || train_selector_only { 0 } else { opts.rank };
        let (max_l, max_m, max_k, projected) = (opts.max_l, opts.max_m, opts.max_k, opts.projected);
        if max_k == 0 || max_k > 256 {
            bail!("max_k={max_k} must be in 1..=256 (df2_loss.comp shared float s_q[256] cap)");
        }
        let d2t = opts.d2t;
        if let Some(ref map) = d2t {
            if map.full_vocab != shape.v {
                bail!("d2t full_vocab {} != drafter vocab_size {}", map.full_vocab, shape.v);
            }
        }
        let head_vocab = d2t.as_ref().map_or(shape.v, D2tMap::draft_vocab);
        if shape.sel_k > head_vocab {
            bail!("selector_top_k {} exceeds head_vocab {}", shape.sel_k, head_vocab);
        }
        let (d, t, l) = (shape.d, max_m * shape.b, max_l);
        let has_sel = shape.sel_rank > 0;

        // Build the flat F32 parameter buffer layout (each tensor 64-float = 256-byte aligned).
        // Place all dense 2D matrix / LoRA weights first `[0 .. n_wd_params)` and 1D RMSNorm gains
        // or sparse token codebooks in `[n_wd_params .. n_params)` so decoupled weight decay never
        // shrinks RMSNorm gains or unseen vocabulary codebook rows toward 0.
        let mut params = Vec::new();
        let mut off = 0usize;
        fn push_param(params: &mut Vec<Param>, off: &mut usize, name: String, rows: usize, cols: usize) {
            params.push(Param { name, rows, cols, off: *off });
            *off += (rows * cols).next_multiple_of(64);
        }
        if train_full {
            for (n, o, i) in shape.matrices().into_iter().skip(projected as usize) {
                push_param(&mut params, &mut off, format!("{n}.weight"), o, i);
            }
        } else if !train_selector_only && rank > 0 {
            for (n, o, i) in shape.matrices().into_iter().skip(projected as usize) {
                push_param(&mut params, &mut off, format!("{n}.lora_A"), rank, i);
                push_param(&mut params, &mut off, format!("{n}.lora_B"), o, rank);
            }
        }
        if has_sel {
            push_param(&mut params, &mut off, "candidate_selector.hidden_projection.weight".into(), shape.sel_rank, d);
        }
        let n_wd_params = off;
        if train_codebooks {
            push_param(&mut params, &mut off, "candidate_selector.predecessor_codebook".into(), shape.v, shape.sel_rank);
            push_param(&mut params, &mut off, "candidate_selector.successor_codebook".into(), head_vocab, shape.sel_rank);
        }
        let n_anchor_params = off;
        if train_full {
            if !projected {
                push_param(&mut params, &mut off, "hidden_norm.weight".into(), 1, d);
            }
            for li in 0..shape.layers {
                push_param(&mut params, &mut off, format!("layers.{li}.input_layernorm.weight"), 1, d);
                push_param(&mut params, &mut off, format!("layers.{li}.post_attention_layernorm.weight"), 1, d);
            }
            push_param(&mut params, &mut off, "norm.weight".into(), 1, d);
        }
        let n_params = off.max(64);
        let p = rt.zeros(n_params)?;
        let p0 = rt.zeros(n_params)?;
        let g = rt.zeros(n_params)?;
        let am = rt.zeros(n_params)?;
        let av = rt.zeros(n_params)?;
        let avg = rt.zeros(n_params)?;
        let view = |b: &T, q: &Param| b.at(q.off as u64 * 4, (q.rows * q.cols * 4) as u64);
        let find = |n: &str| params.iter().find(|q| q.name == n).unwrap();

        let dummy = rt.zeros(1)?;
        let mut export_extras: Vec<(String, Vec<usize>, Vec<u16>)> = Vec::new();

        let lin = |src: &mut dyn Source, extras: &mut Vec<(String, Vec<usize>, Vec<u16>)>, name: &str, o: usize, i: usize| -> Result<Lin> {
            if train_full {
                let vals = if let Some(stem) = name.strip_suffix("mlp.gate_up_proj") {
                    let mut v = src.f32(&format!("{stem}mlp.gate_proj.weight"), &[o / 2, i])?;
                    v.extend(src.f32(&format!("{stem}mlp.up_proj.weight"), &[o / 2, i])?);
                    v
                } else {
                    src.f32(&format!("{name}.weight"), &[o, i])?
                };
                let q = find(&format!("{name}.weight"));
                let (wf, dwf) = (view(&p, q), view(&g, q));
                rt.upload(&wf, &vals)?;
                Ok(Lin { w: dummy.clone(), o, i, full: Some((wf, dwf)), lora: None })
            } else {
                let w = if let Some(stem) = name.strip_suffix("mlp.gate_up_proj") {
                    let g_name = format!("{stem}mlp.gate_proj.weight");
                    let u_name = format!("{stem}mlp.up_proj.weight");
                    let mut w = src.bf16(&g_name, &[o / 2, i])?;
                    let u = src.bf16(&u_name, &[o / 2, i])?;
                    if train_selector_only {
                        extras.push((g_name, vec![o / 2, i], w.clone()));
                        extras.push((u_name, vec![o / 2, i], u.clone()));
                    }
                    w.extend(u);
                    w
                } else {
                    let w_name = format!("{name}.weight");
                    let w = src.bf16(&w_name, &[o, i])?;
                    if train_selector_only {
                        extras.push((w_name, vec![o, i], w.clone()));
                    }
                    w
                };
                let lora = (rank > 0).then(|| {
                    let (a, b) = (find(&format!("{name}.lora_A")), find(&format!("{name}.lora_B")));
                    (view(&p, a), view(&p, b), view(&g, a), view(&g, b))
                });
                Ok(Lin { w: rt.from_slice(&w)?, o, i, full: None, lora })
            }
        };

        let norm_param = |src: &mut dyn Source, extras: &mut Vec<(String, Vec<usize>, Vec<u16>)>, name: &str, trainable: bool| -> Result<NormParam> {
            let vals = src.f32(name, &[d])?;
            if trainable {
                let q = find(name);
                let (wf, dwf) = (view(&p, q), view(&g, q));
                rt.upload(&wf, &vals)?;
                Ok(NormParam { w: wf, dw: Some(dwf) })
            } else {
                if train_selector_only {
                    extras.push((name.to_string(), vec![d], src.bf16(name, &[d])?));
                }
                Ok(NormParam { w: rt.from_slice(&vals)?, dw: None })
            }
        };

        let vecf_extra = |src: &mut dyn Source, extras: &mut Vec<(String, Vec<usize>, Vec<u16>)>, name: &str, dims: &[usize]| -> Result<T> {
            let vals = src.f32(name, dims)?;
            if train_full || train_selector_only {
                let bf = if train_selector_only {
                    src.bf16(name, dims)?
                } else {
                    vals.iter().map(|&x| bf16::from_f32(x).to_bits()).collect()
                };
                extras.push((name.to_string(), dims.to_vec(), bf));
            }
            rt.from_slice(&vals)
        };

        let mats = shape.matrices();
        let fc = if projected {
            None
        } else {
            Some(lin(src, &mut export_extras, "fc", mats[0].1, mats[0].2)?)
        };
        let mut layers = Vec::new();
        for i in 0..shape.layers {
            let m = &mats[1 + i * 8..1 + (i + 1) * 8];
            let pre = format!("layers.{i}.");
            let mut next = m.iter();
            let mut take = |src: &mut dyn Source, extras: &mut Vec<(String, Vec<usize>, Vec<u16>)>| -> Result<Lin> {
                let (n, o, i) = next.next().unwrap();
                lin(src, extras, n, *o, *i)
            };
            let (conv1, conv2) = (take(src, &mut export_extras)?, take(src, &mut export_extras)?);
            let (q, k, v, o) = (
                take(src, &mut export_extras)?,
                take(src, &mut export_extras)?,
                take(src, &mut export_extras)?,
                take(src, &mut export_extras)?,
            );
            let (gu, dn) = (take(src, &mut export_extras)?, take(src, &mut export_extras)?);
            layers.push(Layer {
                ln1: norm_param(src, &mut export_extras, &format!("{pre}input_layernorm.weight"), train_full)?,
                ln2: norm_param(src, &mut export_extras, &format!("{pre}post_attention_layernorm.weight"), train_full)?,
                qn: vecf_extra(src, &mut export_extras, &format!("{pre}self_attn.q_norm.weight"), &[shape.hd])?,
                kn: vecf_extra(src, &mut export_extras, &format!("{pre}self_attn.k_norm.weight"), &[shape.hd])?,
                base1: vecf_extra(src, &mut export_extras, &format!("{pre}attention_conv.base_kernel"), &[2, 2, d])?,
                base2: vecf_extra(src, &mut export_extras, &format!("{pre}mlp_conv.base_kernel"), &[2, 2, d])?,
                conv1,
                conv2,
                q,
                k,
                v,
                o,
                gu,
                dn,
            });
        }
        let hproj = if has_sel {
            let hq = find("candidate_selector.hidden_projection.weight");
            let pair = (view(&p, hq), view(&g, hq));
            rt.upload(&pair.0, &src.f32("candidate_selector.hidden_projection.weight", &[shape.sel_rank, d])?)?;
            Some(pair)
        } else {
            None
        };
        let hnorm = norm_param(src, &mut export_extras, "hidden_norm.weight", train_full && !projected)?;
        if (train_full || train_selector_only) && projected {
            let fc_bf16 = src.bf16("fc.weight", &[mats[0].1, mats[0].2])?;
            export_extras.push(("fc.weight".into(), vec![mats[0].1, mats[0].2], fc_bf16));
            if train_full {
                let hn_bf16 = src.bf16("hidden_norm.weight", &[d])?;
                export_extras.push(("hidden_norm.weight".into(), vec![d], hn_bf16));
            }
        }
        let fnorm = norm_param(src, &mut export_extras, "norm.weight", train_full)?;
        let mut succ_base_bf16: Option<Vec<u16>> = None;
        let (pred, succ, d_pred, d_succ) = if has_sel {
            if train_codebooks {
                let pred_f32 = src.f32("candidate_selector.predecessor_codebook", &[shape.v, shape.sel_rank])?;
                let pq = find("candidate_selector.predecessor_codebook");
                let (pw, pg) = (view(&p, pq), view(&g, pq));
                rt.upload(&pw, &pred_f32)?;

                let succ_f32_full = src.f32("candidate_selector.successor_codebook", &[shape.v, shape.sel_rank])?;
                let sq = find("candidate_selector.successor_codebook");
                let (sw, sg) = (view(&p, sq), view(&g, sq));
                if let Some(ref map) = d2t {
                    succ_base_bf16 = Some(src.bf16("candidate_selector.successor_codebook", &[shape.v, shape.sel_rank])?);
                    let mut gathered = Vec::with_capacity(head_vocab * shape.sel_rank);
                    for &tid in &map.d2t {
                        let r = tid as usize;
                        gathered.extend_from_slice(&succ_f32_full[r * shape.sel_rank..(r + 1) * shape.sel_rank]);
                    }
                    rt.upload(&sw, &gathered)?;
                } else {
                    rt.upload(&sw, &succ_f32_full)?;
                }
                (pw, sw, Some(pg), Some(sg))
            } else {
                let pred_raw = src.bf16("candidate_selector.predecessor_codebook", &[shape.v, shape.sel_rank])?;
                let succ_full = src.bf16("candidate_selector.successor_codebook", &[shape.v, shape.sel_rank])?;
                if train_full || (train_selector_only && freeze_codebooks) {
                    export_extras.push(("candidate_selector.predecessor_codebook".into(), vec![shape.v, shape.sel_rank], pred_raw.clone()));
                    export_extras.push(("candidate_selector.successor_codebook".into(), vec![shape.v, shape.sel_rank], succ_full.clone()));
                }
                let succ_dev = if let Some(ref map) = d2t {
                    let mut gathered = Vec::with_capacity(head_vocab * shape.sel_rank);
                    for &tid in &map.d2t {
                        let r = tid as usize;
                        gathered.extend_from_slice(&succ_full[r * shape.sel_rank..(r + 1) * shape.sel_rank]);
                    }
                    rt.from_slice(&gathered)?
                } else {
                    rt.from_slice(&succ_full)?
                };
                (rt.from_slice(&pred_raw)?, succ_dev, None, None)
            }
        } else {
            (dummy.clone(), dummy.clone(), None, None)
        };

        // Load LM head: full `[shape.v, d]` or compact `[head_vocab, d]` via `d2t`.
        let head = rt.alloc((head_vocab * d * 2) as u64)?;
        let slab = 8192usize;
        if let Some(ref map) = d2t {
            for lo in (0..head_vocab).step_by(slab) {
                let hi = (lo + slab).min(head_vocab);
                rt.upload(
                    &head.at((lo * d * 2) as u64, ((hi - lo) * d * 2) as u64),
                    &src.head_indexed(&map.d2t[lo..hi])?,
                )?;
            }
        } else {
            for lo in (0..head_vocab).step_by(slab) {
                let hi = (lo + slab).min(head_vocab);
                rt.upload(&head.at((lo * d * 2) as u64, ((hi - lo) * d * 2) as u64), &src.head(lo, hi)?)?;
            }
        }

        let (qd, kd, dy) = (shape.qdim(), shape.kvdim(), shape.dyn_dim());
        let tapes = (0..shape.layers)
            .map(|_| -> Result<Tape> {
                Ok(Tape {
                    x: rt.f32s(t * d)?,
                    n1: rt.f32s(t * d)?,
                    dyn1: rt.f32s(t * dy)?,
                    c1: rt.f32s(t * d)?,
                    q: rt.f32s(t * qd)?,
                    k: rt.f32s(t * kd)?,
                    qg: rt.f32s(t * qd)?,
                    kg: rt.f32s(t * kd)?,
                    vg: rt.f32s(t * kd)?,
                    kc: rt.f32s(l * kd)?,
                    kcg: rt.f32s(l * kd)?,
                    vcg: rt.f32s(l * kd)?,
                    og: rt.f32s(t * qd)?,
                    a: rt.f32s(t * qd)?,
                    o: rt.f32s(t * d)?,
                    x2: rt.f32s(t * d)?,
                    n2: rt.f32s(t * d)?,
                    dyn2: rt.f32s(t * dy)?,
                    c2: rt.f32s(t * d)?,
                    gu: rt.f32s(t * 2 * shape.h)?,
                    h: rt.f32s(t * shape.h)?,
                    dn: rt.f32s(t * d)?,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let score = shape.nkv * t * shape.hpg() * (l + shape.b);
        let lt = l.max(t);
        let sel_r = shape.sel_rank.max(1);
        let s = Scratch {
            taps: rt.alloc(if projected { 4 } else { (l * shape.taps.len() * d * 2) as u64 })?,
            cs_ctx: rt.f32s(l * shape.hd)?,
            cs_blk: rt.f32s(t * shape.hd)?,
            anc: rt.f32s(max_m)?,
            fc: rt.f32s(if projected { 1 } else { l * d })?,
            ctx: rt.f32s(l * d)?,
            vraw: rt.f32s(lt * kd)?,
            s: rt.f32s(score)?,
            g: rt.f32s(score)?,
            xf: rt.f32s(t * d)?,
            hf: rt.f32s(t * d)?,
            z: rt.f32s(t * head_vocab)?,
            hp: rt.f32s(if has_sel { t * shape.sel_rank } else { 1 })?,
            ci: rt.f32s(t * shape.sel_k)?,
            cv: rt.f32s(t * shape.sel_k)?,
            par: rt.f32s(t * 2)?,
            ti: rt.f32s(t * max_k)?,
            tp: rt.f32s(t * max_k)?,
            wt: rt.f32s(t)?,
            st: rt.f32s(t * 4)?,
            st2: rt.f32s(t * 4)?,
            dhp: rt.f32s(t * sel_r.max(shape.sel_k))?,
            sd_out: rt.f32s(if train_codebooks { t * shape.sel_k } else { 1 })?,
            dpred_row: rt.f32s(if train_codebooks { t * sel_r } else { 1 })?,
            gate_row: rt.f32s(if train_codebooks { t * sel_r } else { 1 })?,
            rinv: rt.f32s(lt)?,
            gx: rt.f32s(t * d)?,
            dhf: rt.f32s(t * d)?,
            dd: rt.f32s(t * d)?,
            ddyn: rt.f32s(t * dy)?,
            dh: rt.f32s(t * shape.h)?,
            dgu: rt.f32s(t * 2 * shape.h)?,
            dc: rt.f32s(t * d)?,
            dn: rt.f32s(t * d)?,
            da: rt.f32s(t * qd)?,
            dag: rt.f32s(t * qd)?,
            dqg: rt.f32s(t * qd)?,
            dkg: rt.f32s(t * kd)?,
            dvg: rt.f32s(t * kd)?,
            dkcg: rt.f32s(l * kd)?,
            dvcg: rt.f32s(l * kd)?,
            dq: rt.f32s(t * qd)?,
            dkv: rt.f32s(lt * kd)?,
            dctx: rt.f32s(if projected { 1 } else { l * d })?,
            dfc: rt.f32s(if projected { 1 } else { l * d })?,
            u: rt.f32s(2 * (lt * rank.max(1)).next_multiple_of(64))?,
            norm: rt.f32s(4096)?,
        };
        let init_flat: Vec<f32> = rt.download(&p, n_params)?;
        rt.upload(&p0, &init_flat)?;
        rt.wait()?;
        Ok(Drafter {
            shape,
            rank,
            train_full,
            train_selector_only,
            freeze_codebooks,
            d2t,
            head_vocab,
            params,
            n_params,
            n_wd_params,
            n_anchor_params,
            p,
            p0,
            g,
            am,
            av,
            avg,
            fc,
            hnorm,
            fnorm,
            layers,
            head,
            hproj,
            pred,
            succ,
            d_pred,
            d_succ,
            succ_base_bf16,
            orig_config_json: opts.orig_config_json,
            tapes,
            s,
            max_l,
            max_t: t,
            max_k,
            projected,
            b: std::cell::Cell::new(0),
            export_extras,
        })
    }

    #[inline]
    pub fn has_selector(&self) -> bool {
        self.hproj.is_some()
    }

    /// Active static loss scale (`LOSS_SCALE_F16` when running FP16 coopmat, `1.0` otherwise).
    #[inline]
    pub fn loss_scale(&self, rt: &Rt) -> f32 {
        if rt.cm_f16 {
            LOSS_SCALE_F16
        } else {
            1.0
        }
    }

    // ------------------------------------------------------------------ the pieces

    fn mm(&self, rt: &Rt, x: Mm) -> Result<()> {
        product(rt, x)
    }

    /// `y = x W^T` (full-weight F32) or `y = x W_bf16^T + (x A^T) B^T` (LoRA).
    fn lin(&self, rt: &Rt, w: &Lin, x: (&T, bool), rows: usize, y: &T) -> Result<()> {
        let one = (1, 0, 0, 0);
        if let Some((wf, _)) = &w.full {
            return self.mm(
                rt,
                Mm { a: x, b: (wf, false), c: y, ta: false, tb: false, acc: false, m: rows, n: w.o, k: w.i, lda: w.i, ldb: w.i, ldc: w.o, alpha: 1.0, batch: one },
            );
        }
        self.mm(rt, Mm { a: x, b: (&w.w, true), c: y, ta: false, tb: false, acc: false, m: rows, n: w.o, k: w.i, lda: w.i, ldb: w.i, ldc: w.o, alpha: 1.0, batch: one })?;
        let Some((a, b, _, _)) = &w.lora else { return Ok(()) };
        let r = self.rank;
        let u = &self.s.u;
        self.mm(rt, Mm { a: x, b: (a, false), c: u, ta: false, tb: false, acc: false, m: rows, n: r, k: w.i, lda: w.i, ldb: w.i, ldc: r, alpha: 1.0, batch: one })?;
        self.mm(rt, Mm { a: (u, false), b: (b, false), c: y, ta: false, tb: false, acc: true, m: rows, n: w.o, k: r, lda: r, ldb: r, ldc: w.o, alpha: 1.0, batch: one })
    }

    /// Gradients of `lin`: adds into flat gradient buffer (`dW` or `dA`/`dB`); `dx`, where wanted, adds into `dx`.
    fn lin_bwd(&self, rt: &Rt, w: &Lin, x: (&T, bool), rows: usize, dy: &T, dx: Option<&T>) -> Result<()> {
        let one = (1, 0, 0, 0);
        if let Some((wf, dwf)) = &w.full {
            if let Some(dx) = dx {
                self.mm(rt, Mm { a: (dy, false), b: (wf, false), c: dx, ta: false, tb: true, acc: true, m: rows, n: w.i, k: w.o, lda: w.o, ldb: w.i, ldc: w.i, alpha: 1.0, batch: one })?;
            }
            return self.mm(rt, Mm { a: (dy, false), b: x, c: dwf, ta: true, tb: true, acc: true, m: w.o, n: w.i, k: rows, lda: w.o, ldb: w.i, ldc: w.i, alpha: 1.0, batch: one });
        }
        if let Some(dx) = dx {
            self.mm(rt, Mm { a: (dy, false), b: (&w.w, true), c: dx, ta: false, tb: true, acc: true, m: rows, n: w.i, k: w.o, lda: w.o, ldb: w.i, ldc: w.i, alpha: 1.0, batch: one })?;
        }
        let Some((a, b, da, db)) = &w.lora else { return Ok(()) };
        let r = self.rank;
        let half = self.s.u.bytes / 2 / 256 * 256;
        let (u, du) = (self.s.u.at(0, half), self.s.u.at(half, half));
        self.mm(rt, Mm { a: x, b: (a, false), c: &u, ta: false, tb: false, acc: false, m: rows, n: r, k: w.i, lda: w.i, ldb: w.i, ldc: r, alpha: 1.0, batch: one })?;
        self.mm(rt, Mm { a: (dy, false), b: (&u, false), c: db, ta: true, tb: true, acc: true, m: w.o, n: r, k: rows, lda: w.o, ldb: r, ldc: r, alpha: 1.0, batch: one })?;
        self.mm(rt, Mm { a: (dy, false), b: (b, false), c: &du, ta: false, tb: true, acc: false, m: rows, n: r, k: w.o, lda: w.o, ldb: r, ldc: r, alpha: 1.0, batch: one })?;
        self.mm(rt, Mm { a: (&du, false), b: x, c: da, ta: true, tb: true, acc: true, m: r, n: w.i, k: rows, lda: r, ldb: w.i, ldc: w.i, alpha: 1.0, batch: one })?;
        if let Some(dx) = dx {
            self.mm(rt, Mm { a: (&du, false), b: (a, false), c: dx, ta: false, tb: true, acc: true, m: rows, n: w.i, k: r, lda: r, ldb: w.i, ldc: w.i, alpha: 1.0, batch: one })?;
        }
        Ok(())
    }

    fn rms(&self, rt: &Rt, x: &T, w: &NormParam, rows: usize, y: &T) -> Result<()> {
        rt.run(Sh::Rms, &[0, 0, 0], &[x, &w.w, x, y, &self.s.rinv], &[rows as u32, self.shape.d as u32, f(self.shape.eps)], [rows as u32, 1, 1])
    }

    fn rms_bwd(&self, rt: &Rt, x: &T, w: &NormParam, rows: usize, dy: &T, dx: &T, acc: bool) -> Result<()> {
        let save_r = w.dw.is_some() as u32;
        rt.run(Sh::Rms, &[1, acc as u32, save_r], &[x, &w.w, dy, dx, &self.s.rinv], &[rows as u32, self.shape.d as u32, f(self.shape.eps)], [rows as u32, 1, 1])?;
        if let Some(dw) = &w.dw {
            rt.run(
                Sh::RmsDw,
                &[],
                &[x, dy, &self.s.rinv, dw],
                &[rows as u32, self.shape.d as u32],
                [self.shape.d.div_ceil(256) as u32, 1, 1],
            )?;
        }
        Ok(())
    }

    fn conv(&self, rt: &Rt, x: &T, base: &T, dynk: &T, side: u32, t: usize, y: &T) -> Result<()> {
        self.conv_run(rt, 0, x, base, dynk, side, t, y)
    }

    fn conv_run(&self, rt: &Rt, mode: u32, x: &T, base: &T, dynk: &T, side: u32, t: usize, y: &T) -> Result<()> {
        let s = &self.shape;
        let n = if mode == 2 { s.d / s.group } else { s.d };
        rt.run(Sh::Conv, &[mode], &[x, base, dynk, y], &[t as u32, s.d as u32, s.group as u32, side, self.b.get() as u32], [n.div_ceil(64) as u32, t as u32, 1])
    }

    /// Heads out (mode 0), their gradient back (1), heads in (2). `norm`: the head norm and RoPE table to apply.
    #[allow(clippy::too_many_arguments)]
    fn heads(&self, rt: &Rt, mode: u32, x: &T, norm: Option<(&T, &T)>, dy: &T, rows: usize, nh: usize, y: &T) -> Result<()> {
        let s = &self.shape;
        let hpg = nh / s.nkv;
        let (w, cs) = norm.unwrap_or((x, x));
        rt.run(
            Sh::Qk,
            &[mode, norm.is_some() as u32, 0],
            &[x, w, cs, dy, y],
            &[rows as u32, nh as u32, hpg as u32, s.hd as u32, f(s.eps)],
            [nh as u32, rows as u32, 1],
        )
    }

    fn blk(&self, rt: &Rt, mode: u32, s: &T, y: &T, o: &T, l: usize, t: usize, scale: f32) -> Result<()> {
        let h = &self.shape;
        let x = if mode == 0 { t * h.hpg() } else { t };
        rt.run(Sh::Blk, &[mode], &[s, y, o], &[t as u32, h.hpg() as u32, h.hd as u32, l as u32, self.b.get() as u32, f(scale)], [x as u32, h.nkv as u32, 1])
    }

    fn axpy(&self, rt: &Rt, a: f32, x: &T, b: f32, y: &T, n: usize) -> Result<()> {
        let g = n.div_ceil(256);
        let gx = g.min(32768);
        rt.run(Sh::Axpy, &[], &[x, y], &[n as u32, f(a), f(b)], [gx as u32, g.div_ceil(gx) as u32, 1])
    }

    /// S = the attention weights of layer tape `tp`, over `[context | block]`.
    fn weights(&self, rt: &Rt, tp: &Tape, l: usize, t: usize) -> Result<()> {
        let (h, s) = (&self.shape, &self.s);
        let (r, n) = (t * h.hpg(), l + self.b.get());
        let scale = 1.0 / (h.hd as f32).sqrt();
        self.mm(rt, Mm { a: (&tp.qg, false), b: (&tp.kcg, false), c: &s.s, ta: false, tb: false, acc: false, m: r, n: l, k: h.hd, lda: h.hd, ldb: h.hd, ldc: n, alpha: scale, batch: (h.nkv, r * h.hd, l * h.hd, r * n) })?;
        rt.run(
            Sh::Soft,
            &[u32::from(h.is_causal)],
            &[&s.s, &tp.qg, &tp.kg, &s.anc],
            &[t as u32, h.hpg() as u32, h.hd as u32, l as u32, self.b.get() as u32, h.window as u32, f(scale)],
            [r as u32, h.nkv as u32, 1],
        )
    }

    // ------------------------------------------------------------------ a window through the drafter

    fn load(&self, rt: &Rt, w: &Window) -> Result<(usize, usize, Vec<f32>)> {
        let (h, s) = (&self.shape, &self.s);
        let (l, t) = (w.l, w.m * w.b);
        if l == 0 || l > self.max_l || t == 0 || t > self.max_t {
            bail!("window of {l} context rows and {t} block rows; the drafter was sized for {} and {}", self.max_l, self.max_t);
        }
        if w.b < 2 || w.b > h.b {
            bail!("a block of {} rows; this drafter's is {}", w.b, h.b);
        }
        self.b.set(w.b);
        let k = w.ti.len() / t;
        if k > self.max_k
            || w.ti.len() != t * k
            || w.tp.len() != t * k
            || w.taps.len() != if self.projected { 0 } else { l * h.taps.len() * h.d }
            || w.ctx.len() != if self.projected { l * h.d } else { 0 }
            || w.x0.len() != t * h.d
            || w.wt.len() != t
            || w.pairs.len() != 2 * t
        {
            bail!("window arrays do not match {l} context rows, {t} block rows, {k} teacher ids");
        }
        if w.anchors.iter().any(|a| *a as usize > l) {
            bail!("an anchor lies past the context");
        }
        let remapped = self.d2t.as_ref().map(|m| remap_window_d2t(w, m));
        let eff = remapped.as_ref().unwrap_or(w);
        if let Some((idx, &tok)) = eff.pairs.iter().enumerate().find(|(_, &id)| (id as usize) >= h.v) {
            bail!("window pairs[{idx}] = {tok} >= vocab {}", h.v);
        }
        // Validate every teacher token ID against head_vocab and coalesce duplicate IDs within a row
        // so df2_loss.comp has zero concurrent same-slot WAW races.
        let mut ti_clean = eff.ti.clone();
        let mut tp_clean = eff.tp.clone();
        for r in 0..t {
            let base = r * k;
            for j in 0..k {
                let id = ti_clean[base + j];
                if (id as usize) >= self.head_vocab {
                    bail!("window ti[{r}, {j}] = {id} >= head_vocab {}", self.head_vocab);
                }
                let p = tp_clean[base + j];
                if p <= 0.0 {
                    continue;
                }
                for prev in 0..j {
                    if tp_clean[base + prev] > 0.0 && ti_clean[base + prev] == id {
                        tp_clean[base + prev] += p;
                        tp_clean[base + j] = 0.0;
                        ti_clean[base + j] = 0;
                        break;
                    }
                }
            }
        }

        if self.projected {
            rt.upload(&s.ctx, &eff.ctx)?;
        } else {
            rt.upload(&s.taps, &eff.taps)?;
        }
        rt.upload(&s.anc, &eff.anchors)?;
        rt.upload(&self.tapes[0].x, &eff.x0)?;
        rt.upload(&s.par, &eff.pairs)?;
        rt.upload(&s.ti, &ti_clean)?;
        rt.upload(&s.tp, &tp_clean)?;
        rt.upload(&s.wt, &eff.wt)?;
        let half = h.hd / 2;
        let table = |ps: &mut dyn Iterator<Item = usize>| -> Vec<f32> {
            let mut v = Vec::new();
            for p in ps {
                for j in 0..half {
                    let a = p as f64 * h.theta.powf(-((2 * j) as f64) / h.hd as f64);
                    v.push(a.cos() as f32);
                    v.push(a.sin() as f32);
                }
            }
            v
        };
        rt.upload(&s.cs_ctx, &table(&mut (0..l).map(|i| eff.pos0 + i)))?;
        let anc = &eff.anchors;
        rt.upload(&s.cs_blk, &table(&mut (0..t).map(|i| eff.pos0 + anc[i / eff.b] as usize + i % eff.b)))?;
        Ok((l, t, eff.wt.clone()))
    }

    fn forward(&self, rt: &Rt, l: usize, t: usize) -> Result<()> {
        let (h, s) = (&self.shape, &self.s);
        rt.label.set("ctx");
        if let Some(fc) = &self.fc {
            self.lin(rt, fc, (&s.taps, true), l, &s.fc)?;
            self.rms(rt, &s.fc, &self.hnorm, l, &s.ctx)?;
        }
        for (i, (y, tp)) in self.layers.iter().zip(&self.tapes).enumerate() {
            rt.label.set("ctx kv");
            self.lin(rt, &y.k, (&s.ctx, false), l, &tp.kc)?;
            self.heads(rt, 0, &tp.kc, Some((&y.kn, &s.cs_ctx)), &tp.kc, l, h.nkv, &tp.kcg)?;
            self.lin(rt, &y.v, (&s.ctx, false), l, &s.vraw)?;
            self.heads(rt, 0, &s.vraw, None, &s.vraw, l, h.nkv, &tp.vcg)?;

            rt.label.set("attn");
            self.rms(rt, &tp.x, &y.ln1, t, &tp.n1)?;
            self.lin(rt, &y.conv1, (&tp.n1, false), t, &tp.dyn1)?;
            self.conv(rt, &tp.n1, &y.base1, &tp.dyn1, 0, t, &tp.c1)?;
            self.lin(rt, &y.q, (&tp.c1, false), t, &tp.q)?;
            self.heads(rt, 0, &tp.q, Some((&y.qn, &s.cs_blk)), &tp.q, t, h.nq, &tp.qg)?;
            self.lin(rt, &y.k, (&tp.c1, false), t, &tp.k)?;
            self.heads(rt, 0, &tp.k, Some((&y.kn, &s.cs_blk)), &tp.k, t, h.nkv, &tp.kg)?;
            self.lin(rt, &y.v, (&tp.c1, false), t, &s.vraw)?;
            self.heads(rt, 0, &s.vraw, None, &s.vraw, t, h.nkv, &tp.vg)?;
            self.weights(rt, tp, l, t)?;
            let (r, n) = (t * h.hpg(), l + self.b.get());
            self.mm(rt, Mm { a: (&s.s, false), b: (&tp.vcg, false), c: &tp.og, ta: false, tb: true, acc: false, m: r, n: h.hd, k: l, lda: n, ldb: h.hd, ldc: h.hd, alpha: 1.0, batch: (h.nkv, r * n, l * h.hd, r * h.hd) })?;
            self.blk(rt, 0, &s.s, &tp.vg, &tp.og, l, t, 1.0)?;
            self.heads(rt, 2, &tp.og, None, &tp.og, t, h.nq, &tp.a)?;
            self.lin(rt, &y.o, (&tp.a, false), t, &tp.o)?;
            self.conv(rt, &tp.o, &y.base1, &tp.dyn1, 1, t, &tp.x2)?;
            self.axpy(rt, 1.0, &tp.x, 1.0, &tp.x2, t * h.d)?;

            rt.label.set("mlp");
            self.rms(rt, &tp.x2, &y.ln2, t, &tp.n2)?;
            self.lin(rt, &y.conv2, (&tp.n2, false), t, &tp.dyn2)?;
            self.conv(rt, &tp.n2, &y.base2, &tp.dyn2, 0, t, &tp.c2)?;
            self.lin(rt, &y.gu, (&tp.c2, false), t, &tp.gu)?;
            rt.run(Sh::Swiglu, &[0], &[&tp.gu, &tp.gu, &tp.h], &[t as u32, h.h as u32], [h.h.div_ceil(256) as u32, t as u32, 1])?;
            self.lin(rt, &y.dn, (&tp.h, false), t, &tp.dn)?;
            let out = self.tapes.get(i + 1).map_or(&s.xf, |n| &n.x);
            self.conv(rt, &tp.dn, &y.base2, &tp.dyn2, 1, t, out)?;
            self.axpy(rt, 1.0, &tp.x2, 1.0, out, t * h.d)?;
        }
        rt.label.set("head");
        self.rms(rt, &s.xf, &self.fnorm, t, &s.hf)?;
        let one = (1, 0, 0, 0);
        self.mm(rt, Mm { a: (&s.hf, false), b: (&self.head, true), c: &s.z, ta: false, tb: false, acc: false, m: t, n: self.head_vocab, k: h.d, lda: h.d, ldb: h.d, ldc: self.head_vocab, alpha: 1.0, batch: one })?;
        if let Some((hp_w, _)) = &self.hproj {
            self.mm(rt, Mm { a: (&s.hf, false), b: (hp_w, false), c: &s.hp, ta: false, tb: false, acc: false, m: t, n: h.sel_rank, k: h.d, lda: h.d, ldb: h.d, ldc: h.sel_rank, alpha: 1.0, batch: one })?;
        }
        rt.run(Sh::TopK, &[], &[&s.z, &s.ci, &s.cv], &[self.head_vocab as u32, h.sel_k as u32], [t as u32, 1, 1])
    }

    fn losses(&self, rt: &Rt, t: usize, k: usize, mix: LossMix, seed: u32, grad: bool) -> Result<()> {
        let (h, s) = (&self.shape, &self.s);
        rt.label.set("loss");
        let head_grad = grad && !self.train_selector_only;
        rt.run(Sh::Loss, &[head_grad as u32], &[&s.z, &s.ti, &s.tp, &s.wt, &s.st], &[self.head_vocab as u32, k as u32, f(mix.ce), f(mix.tv)], [t as u32, 1, 1])?;
        if self.has_selector() {
            let cb_f32 = (self.train_selector_only && !self.freeze_codebooks) as u32;
            rt.run(
                Sh::Sel,
                &[grad as u32, cb_f32],
                &[&s.ci, &s.cv, &s.hp, &self.pred, &self.succ, &s.par, &s.ti, &s.tp, &s.wt, &s.z, &s.dhp, &s.st2, &s.sd_out, &s.dpred_row, &s.gate_row],
                &[self.head_vocab as u32, h.sel_k as u32, h.sel_rank as u32, k as u32, f(mix.sel_ce), f(mix.sel_tv), f(mix.edge), f(mix.sigma), seed, EDGE_DRAWS],
                [t as u32, 1, 1],
            )
        } else {
            rt.fill_zero(&s.st2)
        }
    }

    fn backward(&self, rt: &Rt, l: usize, t: usize) -> Result<()> {
        let (h, s) = (&self.shape, &self.s);
        let one = (1, 0, 0, 0);
        if self.train_selector_only {
            rt.label.set("sel bwd");
            if let Some((_, hp_g)) = &self.hproj {
                self.mm(
                    rt,
                    Mm {
                        a: (&s.dhp, false),
                        b: (&s.hf, false),
                        c: hp_g,
                        ta: true,
                        tb: true,
                        acc: true,
                        m: h.sel_rank,
                        n: h.d,
                        k: t,
                        lda: h.sel_rank,
                        ldb: h.d,
                        ldc: h.d,
                        alpha: 1.0,
                        batch: one,
                    },
                )?;
            }
            let buckets = 32u32;
            let wg_r = h.sel_rank.div_ceil(64) as u32;
            if let Some(d_pred) = &self.d_pred {
                rt.run(
                    Sh::SelCbBwd,
                    &[0],
                    &[&s.par, &s.dpred_row, &s.sd_out, &s.gate_row, d_pred],
                    &[t as u32, h.sel_k as u32, h.sel_rank as u32, buckets],
                    [wg_r, buckets, 1],
                )?;
            }
            if let Some(d_succ) = &self.d_succ {
                rt.run(
                    Sh::SelCbBwd,
                    &[1],
                    &[&s.ci, &s.dpred_row, &s.sd_out, &s.gate_row, d_succ],
                    &[t as u32, h.sel_k as u32, h.sel_rank as u32, buckets],
                    [wg_r, buckets, 1],
                )?;
            }
            return Ok(());
        }
        rt.label.set("head bwd");
        self.mm(rt, Mm { a: (&s.z, false), b: (&self.head, true), c: &s.dhf, ta: false, tb: true, acc: false, m: t, n: h.d, k: self.head_vocab, lda: self.head_vocab, ldb: h.d, ldc: h.d, alpha: 1.0, batch: one })?;
        if let Some((hp_w, hp_g)) = &self.hproj {
            self.mm(rt, Mm { a: (&s.dhp, false), b: (hp_w, false), c: &s.dhf, ta: false, tb: true, acc: true, m: t, n: h.d, k: h.sel_rank, lda: h.sel_rank, ldb: h.d, ldc: h.d, alpha: 1.0, batch: one })?;
            self.mm(rt, Mm { a: (&s.dhp, false), b: (&s.hf, false), c: hp_g, ta: true, tb: true, acc: true, m: h.sel_rank, n: h.d, k: t, lda: h.sel_rank, ldb: h.d, ldc: h.d, alpha: 1.0, batch: one })?;
        }
        self.rms_bwd(rt, &s.xf, &self.fnorm, t, &s.dhf, &s.gx, false)?;
        rt.fill_zero(&s.dctx)?;
        let dctx = (!self.projected).then_some(&s.dctx);
        for (y, tp) in self.layers.iter().zip(&self.tapes).rev() {
            rt.label.set("mlp bwd");
            rt.fill_zero(&s.ddyn)?;
            rt.fill_zero(&s.dh)?;
            rt.fill_zero(&s.dc)?;
            self.conv_run(rt, 1, &s.gx, &y.base2, &tp.dyn2, 1, t, &s.dd)?;
            self.conv_run(rt, 2, &tp.dn, &y.base2, &s.gx, 1, t, &s.ddyn)?;
            self.lin_bwd(rt, &y.dn, (&tp.h, false), t, &s.dd, Some(&s.dh))?;
            rt.run(Sh::Swiglu, &[1], &[&tp.gu, &s.dh, &s.dgu], &[t as u32, h.h as u32], [h.h.div_ceil(256) as u32, t as u32, 1])?;
            self.lin_bwd(rt, &y.gu, (&tp.c2, false), t, &s.dgu, Some(&s.dc))?;
            self.conv_run(rt, 1, &s.dc, &y.base2, &tp.dyn2, 0, t, &s.dn)?;
            self.conv_run(rt, 2, &tp.n2, &y.base2, &s.dc, 0, t, &s.ddyn)?;
            self.lin_bwd(rt, &y.conv2, (&tp.n2, false), t, &s.ddyn, Some(&s.dn))?;
            self.rms_bwd(rt, &tp.x2, &y.ln2, t, &s.dn, &s.gx, true)?;

            rt.label.set("attn bwd");
            for b in [&s.ddyn, &s.da, &s.dc, &s.dkg, &s.dvg] {
                rt.fill_zero(b)?;
            }
            self.conv_run(rt, 1, &s.gx, &y.base1, &tp.dyn1, 1, t, &s.dd)?;
            self.conv_run(rt, 2, &tp.o, &y.base1, &s.gx, 1, t, &s.ddyn)?;
            self.lin_bwd(rt, &y.o, (&tp.a, false), t, &s.dd, Some(&s.da))?;
            self.heads(rt, 0, &s.da, None, &s.da, t, h.nq, &s.dag)?;
            let (r, n, scale) = (t * h.hpg(), l + self.b.get(), 1.0 / (h.hd as f32).sqrt());
            let g = h.nkv;
            self.weights(rt, tp, l, t)?;
            self.mm(rt, Mm { a: (&s.dag, false), b: (&tp.vcg, false), c: &s.g, ta: false, tb: false, acc: false, m: r, n: l, k: h.hd, lda: h.hd, ldb: h.hd, ldc: n, alpha: 1.0, batch: (g, r * h.hd, l * h.hd, r * n) })?;
            rt.run(Sh::DSoft, &[], &[&s.g, &s.s, &s.dag, &tp.og, &tp.vg], &[t as u32, h.hpg() as u32, h.hd as u32, l as u32, self.b.get() as u32], [r as u32, g as u32, 1])?;
            self.mm(rt, Mm { a: (&s.g, false), b: (&tp.kcg, false), c: &s.dqg, ta: false, tb: true, acc: false, m: r, n: h.hd, k: l, lda: n, ldb: h.hd, ldc: h.hd, alpha: scale, batch: (g, r * n, l * h.hd, r * h.hd) })?;
            self.blk(rt, 0, &s.g, &tp.kg, &s.dqg, l, t, scale)?;
            self.mm(rt, Mm { a: (&s.g, false), b: (&tp.qg, false), c: &s.dkcg, ta: true, tb: true, acc: false, m: l, n: h.hd, k: r, lda: n, ldb: h.hd, ldc: h.hd, alpha: scale, batch: (g, r * n, r * h.hd, l * h.hd) })?;
            self.blk(rt, 1, &s.g, &tp.qg, &s.dkg, l, t, scale)?;
            self.mm(rt, Mm { a: (&s.s, false), b: (&s.dag, false), c: &s.dvcg, ta: true, tb: true, acc: false, m: l, n: h.hd, k: r, lda: n, ldb: h.hd, ldc: h.hd, alpha: 1.0, batch: (g, r * n, r * h.hd, l * h.hd) })?;
            self.blk(rt, 1, &s.s, &s.dag, &s.dvg, l, t, 1.0)?;

            self.heads(rt, 1, &tp.q, Some((&y.qn, &s.cs_blk)), &s.dqg, t, h.nq, &s.dq)?;
            self.lin_bwd(rt, &y.q, (&tp.c1, false), t, &s.dq, Some(&s.dc))?;
            self.heads(rt, 1, &tp.k, Some((&y.kn, &s.cs_blk)), &s.dkg, t, h.nkv, &s.dkv)?;
            self.lin_bwd(rt, &y.k, (&tp.c1, false), t, &s.dkv, Some(&s.dc))?;
            self.heads(rt, 1, &s.dvg, None, &s.dvg, t, h.nkv, &s.dkv)?;
            self.lin_bwd(rt, &y.v, (&tp.c1, false), t, &s.dkv, Some(&s.dc))?;
            self.conv_run(rt, 1, &s.dc, &y.base1, &tp.dyn1, 0, t, &s.dn)?;
            self.conv_run(rt, 2, &tp.n1, &y.base1, &s.dc, 0, t, &s.ddyn)?;
            self.lin_bwd(rt, &y.conv1, (&tp.n1, false), t, &s.ddyn, Some(&s.dn))?;
            self.rms_bwd(rt, &tp.x, &y.ln1, t, &s.dn, &s.gx, true)?;

            rt.label.set("ctx kv bwd");
            self.heads(rt, 1, &tp.kc, Some((&y.kn, &s.cs_ctx)), &s.dkcg, l, h.nkv, &s.dkv)?;
            self.lin_bwd(rt, &y.k, (&s.ctx, false), l, &s.dkv, dctx)?;
            self.heads(rt, 1, &s.dvcg, None, &s.dvcg, l, h.nkv, &s.dkv)?;
            self.lin_bwd(rt, &y.v, (&s.ctx, false), l, &s.dkv, dctx)?;
        }
        rt.label.set("ctx bwd");
        let Some(fc) = &self.fc else { return Ok(()) };
        self.rms_bwd(rt, &s.fc, &self.hnorm, l, &s.dctx, &s.dfc, false)?;
        self.lin_bwd(rt, fc, (&s.taps, true), l, &s.dfc, None)
    }

    fn stats(&self, rt: &Rt, t: usize) -> Result<Stats> {
        let four = |v: Vec<f32>| v.chunks_exact(4).map(|c| [c[0], c[1], c[2], c[3]]).collect();
        Ok(Stats { head: four(rt.download(&self.s.st, t * 4)?), sel: four(rt.download(&self.s.st2, t * 4)?) })
    }

    /// Forward, loss and backward over one window; gradients add into the flat buffer.
    /// When FP16 cooperative-matrix is active (`rt.cm_f16`), applies `LOSS_SCALE_F16` to the
    /// backward loss weights to prevent FP16 gradient underflow (transparently unscaled in
    /// `grad_norm`, `adamw`, and `get_grads`).
    pub fn learn(&self, rt: &Rt, w: &Window, mix: LossMix, seed: u32) -> Result<Stats> {
        let (l, t, eff_wt) = self.load(rt, w)?;
        self.forward(rt, l, t)?;
        let mut grad_wt = if mix.reach > 0.0 {
            self.losses(rt, t, w.ti.len() / t, mix, seed, false)?;
            let a: Vec<f32> = if self.has_selector() {
                let of = if mix.edge > 0.0 { 3 } else { 1 };
                rt.download::<f32>(&self.s.st2, t * 4)?.chunks_exact(4).map(|c| c[of]).collect()
            } else {
                rt.download::<f32>(&self.s.st, t * 4)?.chunks_exact(4).map(|c| c[2]).collect()
            };
            reach_weights(&a, &eff_wt, w.b, mix.reach)
        } else {
            eff_wt
        };
        let ls = self.loss_scale(rt);
        if ls != 1.0 {
            for x in &mut grad_wt {
                *x *= ls;
            }
            rt.upload(&self.s.wt, &grad_wt)?;
        } else if mix.reach > 0.0 {
            rt.upload(&self.s.wt, &grad_wt)?;
        }
        self.losses(rt, t, w.ti.len() / t, mix, seed, true)?;
        self.backward(rt, l, t)?;
        self.stats(rt, t)
    }

    /// Forward only: the losses, and what the tree builder reads (candidate IDs mapped back to target vocab when `d2t` is active).
    pub fn read(&self, rt: &Rt, w: &Window) -> Result<(Stats, Draft)> {
        let (h, s) = (&self.shape, &self.s);
        let (l, t, _) = self.load(rt, w)?;
        self.forward(rt, l, t)?;
        self.losses(rt, t, w.ti.len() / t, LossMix { ce: 1.0, tv: 1.0, sel_ce: 1.0, sel_tv: 1.0, edge: 1.0, sigma: 1.0, reach: 0.0 }, 1, false)?;
        let mut ids: Vec<u32> = rt.download(&s.ci, t * h.sel_k)?;
        if let Some(ref map) = self.d2t {
            for id in &mut ids {
                if let Some(tid) = map.draft_to_target(*id) {
                    *id = tid;
                }
            }
        }
        let gates = if self.has_selector() {
            rt.download(&s.hp, t * h.sel_rank)?
        } else {
            Vec::new()
        };
        let d = Draft { ids, vals: rt.download(&s.cv, t * h.sel_k)?, gates };
        Ok((self.stats(rt, t)?, d))
    }

    // ------------------------------------------------------------------ the optimizer

    pub fn zero_grad(&self, rt: &Rt) -> Result<()> {
        rt.fill_zero(&self.g)
    }

    pub fn grad_norm(&self, rt: &Rt) -> Result<f64> {
        let parts = self.n_params.div_ceil(256).min(1024);
        rt.label.set("optim");
        rt.run(Sh::SumSq, &[], &[&self.g, &self.s.norm], &[self.n_params as u32], [parts as u32, 1, 1])?;
        let raw = rt.download::<f32>(&self.s.norm, parts)?.iter().map(|x| f64::from(*x)).sum::<f64>().sqrt();
        Ok(raw / f64::from(self.loss_scale(rt)))
    }

    /// One AdamW step (0-based `step`) with the gradient scaled by `scale` (automatically unscaled by `loss_scale(rt)`).
    pub fn adamw(&self, rt: &Rt, step: usize, lr: f32, wd: f32, scale: f32) -> Result<()> {
        self.adamw_anchored(rt, step, lr, wd, 0.0, 1.0, scale)
    }

    /// One AdamW step with optional L2-SP prior anchor `l2_sp * (w - w0)` toward initial pretrained
    /// weights `p0` and differential learning-rate multiplier `cb_lr_scale` on sparse codebooks.
    #[allow(clippy::too_many_arguments)]
    pub fn adamw_anchored(
        &self,
        rt: &Rt,
        step: usize,
        lr: f32,
        wd: f32,
        l2_sp: f32,
        cb_lr_scale: f32,
        scale: f32,
    ) -> Result<()> {
        let (b1, b2) = (0.9f64, 0.99f64);
        let e = step as i32 + 1;
        let g = self.n_params.div_ceil(256);
        let gx = g.min(32768);
        let eff_scale = scale / self.loss_scale(rt);
        rt.label.set("optim");
        rt.run(
            Sh::AdamW,
            &[],
            &[&self.p, &self.g, &self.am, &self.av, &self.p0],
            &[
                self.n_params as u32,
                self.n_wd_params as u32,
                self.n_anchor_params as u32,
                f(eff_scale),
                f(lr),
                f(b1 as f32),
                f(b2 as f32),
                f((1.0 / (1.0 - b1.powi(e))) as f32),
                f((1.0 / (1.0 - b2.powi(e))) as f32),
                f(1e-8),
                f(wd),
                f(l2_sp),
                f(cb_lr_scale),
            ],
            [gx as u32, g.div_ceil(gx) as u32, 1],
        )
    }

    pub fn average_from_here(&self, rt: &Rt) -> Result<()> {
        self.axpy(rt, 1.0, &self.p, 0.0, &self.avg, self.n_params)
    }

    /// `avg = keep * avg + (1 - keep) * p`
    pub fn average(&self, rt: &Rt, keep: f32) -> Result<()> {
        rt.label.set("optim");
        self.axpy(rt, 1.0 - keep, &self.p, keep, &self.avg, self.n_params)
    }

    /// Swap active weights with running average.
    pub fn swap_average(&self, rt: &Rt) -> Result<()> {
        let (p, q) = (self.get_params(rt)?, rt.download::<f32>(&self.avg, self.n_params)?);
        rt.upload(&self.p, &q)?;
        rt.upload(&self.avg, &p)
    }

    /// Download the live selector codebooks in BF16 (scattering compact `d2t` successor rows back
    /// into full target vocabulary so tree evaluation matches exported serving weights bit-for-bit).
    pub fn live_codebooks(&self, rt: &Rt) -> Result<super::tree::Codebooks> {
        let r = self.shape.sel_rank;
        if r == 0 {
            return Ok(super::tree::Codebooks { pred: Vec::new(), succ: Vec::new(), rank: 0 });
        }
        if !self.train_selector_only || self.freeze_codebooks {
            bail!("live_codebooks requires train_selector_only with trainable codebooks");
        }
        let pred_f32: Vec<f32> = rt.download(&self.pred, self.shape.v * r)?;
        let pred: Vec<u16> = pred_f32.iter().map(|&x| bf16::from_f32(x).to_bits()).collect();
        let succ_f32: Vec<f32> = rt.download(&self.succ, self.head_vocab * r)?;
        let succ = if let (Some(ref map), Some(ref base)) = (&self.d2t, &self.succ_base_bf16) {
            let mut full = base.clone();
            for (did, &tid) in map.d2t.iter().enumerate() {
                let dst = tid as usize * r;
                let src = did * r;
                for j in 0..r {
                    full[dst + j] = bf16::from_f32(succ_f32[src + j]).to_bits();
                }
            }
            full
        } else {
            succ_f32.iter().map(|&x| bf16::from_f32(x).to_bits()).collect()
        };
        Ok(super::tree::Codebooks { pred, succ, rank: r })
    }

    /// Export a complete BF16 `model.safetensors` + `config.json` directory from a `--train-full`
    /// or `--train-selector-only` drafter.
    pub fn export_bf16_model_dir(&self, rt: &Rt, out_dir: &Path) -> Result<()> {
        if !self.train_full && !self.train_selector_only {
            bail!("export_bf16_model_dir requires a --train-full or --train-selector-only drafter");
        }
        std::fs::create_dir_all(out_dir)?;
        let flat = self.get_params(rt)?;
        let mut entries: BTreeMap<String, (Vec<usize>, Vec<u8>)> = BTreeMap::new();
        let to_bf16_bytes = |slice: &[f32]| -> Vec<u8> {
            slice.iter().flat_map(|&x| bf16::from_f32(x).to_le_bytes()).collect()
        };
        for q in &self.params {
            let slice = &flat[q.off..q.off + q.rows * q.cols];
            if q.name == "candidate_selector.successor_codebook" {
                if let (Some(ref map), Some(ref base)) = (&self.d2t, &self.succ_base_bf16) {
                    let r = self.shape.sel_rank;
                    let mut full = base.clone();
                    for (did, &tid) in map.d2t.iter().enumerate() {
                        let dst = tid as usize * r;
                        let src = did * r;
                        for j in 0..r {
                            full[dst + j] = bf16::from_f32(slice[src + j]).to_bits();
                        }
                    }
                    let bytes: Vec<u8> = full.iter().flat_map(|b| b.to_le_bytes()).collect();
                    entries.insert(q.name.clone(), (vec![self.shape.v, r], bytes));
                    continue;
                }
            }
            if let Some(stem) = q.name.strip_suffix("mlp.gate_up_proj.weight") {
                let half = (q.rows / 2) * q.cols;
                entries.insert(
                    format!("{stem}mlp.gate_proj.weight"),
                    (vec![q.rows / 2, q.cols], to_bf16_bytes(&slice[..half])),
                );
                entries.insert(
                    format!("{stem}mlp.up_proj.weight"),
                    (vec![q.rows / 2, q.cols], to_bf16_bytes(&slice[half..])),
                );
            } else if q.rows == 1 {
                entries.insert(q.name.clone(), (vec![q.cols], to_bf16_bytes(slice)));
            } else {
                entries.insert(q.name.clone(), (vec![q.rows, q.cols], to_bf16_bytes(slice)));
            }
        }
        for (name, dims, bits) in &self.export_extras {
            let bytes: Vec<u8> = bits.iter().flat_map(|b| b.to_le_bytes()).collect();
            entries.entry(name.clone()).or_insert((dims.clone(), bytes));
        }

        let mut header = serde_json::Map::new();
        let mut off = 0usize;
        for (name, (dims, bytes)) in &entries {
            header.insert(
                name.clone(),
                json!({"dtype": "BF16", "shape": dims, "data_offsets": [off, off + bytes.len()]}),
            );
            off += bytes.len();
        }
        let mut hdr_bytes = serde_json::to_vec(&header)?;
        while hdr_bytes.len() % 8 != 0 {
            hdr_bytes.push(b' ');
        }
        let tmp = out_dir.join("model.safetensors.part");
        let mut f = std::io::BufWriter::new(std::fs::File::create(&tmp)?);
        f.write_all(&(hdr_bytes.len() as u64).to_le_bytes())?;
        f.write_all(&hdr_bytes)?;
        for (_, (_, bytes)) in &entries {
            f.write_all(bytes)?;
        }
        f.into_inner().map_err(|e| anyhow!("{e}"))?.sync_all()?;
        std::fs::rename(&tmp, out_dir.join("model.safetensors"))?;
        let cfg_text = match &self.orig_config_json {
            Some(raw) => raw.clone(),
            None => serde_json::to_string_pretty(&self.shape.to_hf_config_json())?,
        };
        std::fs::write(out_dir.join("config.json"), cfg_text)?;
        Ok(())
    }

    /// The last window's context after the first projection and its norm, `[l, d]`.
    #[cfg(test)]
    pub fn context(&self, rt: &Rt, l: usize) -> Result<Vec<f32>> {
        rt.download(&self.s.ctx, l * self.shape.d)
    }

    pub fn get_params(&self, rt: &Rt) -> Result<Vec<f32>> {
        rt.download(&self.p, self.n_params)
    }
    pub fn set_params(&self, rt: &Rt, v: &[f32]) -> Result<()> {
        rt.upload(&self.p, v)
    }
    pub fn get_grads(&self, rt: &Rt) -> Result<Vec<f32>> {
        let mut g: Vec<f32> = rt.download(&self.g, self.n_params)?;
        let ls = self.loss_scale(rt);
        if ls != 1.0 {
            let inv = 1.0 / ls;
            for x in &mut g {
                *x *= inv;
            }
        }
        Ok(g)
    }
    pub fn get_moments(&self, rt: &Rt) -> Result<(Vec<f32>, Vec<f32>)> {
        Ok((rt.download(&self.am, self.n_params)?, rt.download(&self.av, self.n_params)?))
    }
    pub fn set_moments(&self, rt: &Rt, m: &[f32], v: &[f32]) -> Result<()> {
        rt.upload(&self.am, m)?;
        rt.upload(&self.av, v)
    }
}
