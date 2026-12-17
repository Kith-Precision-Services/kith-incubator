// SPDX-License-Identifier: Apache-2.0
//! Pure-Rust Rung-0 evaluation (exact NLL/PPL + per-pass KV-cached greedy decode)
//! and bounded healing sit driver (`LoopCtrls` at `10x` LR + `AttnOutputLora` + optional
//! `WideExpertBranch`) for depth-folded GPT-OSS bodies on CPU or Vulkan.

use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::{BufRead, BufReader, Write};
use std::path::Path;
use std::rc::Rc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

static SIT_TAPE_SEQ: AtomicU64 = AtomicU64::new(0);

fn uniq_name(prefix: &str) -> String {
    let n = SIT_TAPE_SEQ.fetch_add(1, Ordering::Relaxed);
    format!("{prefix}_{n}")
}

use anyhow::{anyhow, bail, Context, Result};
use serde::{Deserialize, Serialize};
use tokenizers::Tokenizer;

use crate::core::{DType, Device, MaskKind, Op, Tape, Tensor};
use crate::gpt_oss::body::{prepare_qk_htd, GptOssBody, GptOssLayer};
use crate::gpt_oss::config::{yarn_cos_sin, yarn_cos_sin_range, GptOssConfig};
use crate::loop_ctrl::{LayerCtrl, LayerGateStats, LoopCtrls};
use crate::loss::opd::clamped_advantage;
use crate::round::adamw::{clip_grad_norm, lr_at, AdamW};
use crate::vk::gtt::{mem_available, GttRead, DRM_ROOT, GIB, MEMINFO};

/// Minimum host `MemAvailable` headroom reserved for OS, SSH, and standing services (GiB).
pub const PREFLIGHT_HOST_MARGIN_GIB: f64 = 8.0;
/// Bounded host staging headroom required on discrete Vulkan cards (where weights live in VRAM).
pub const PREFLIGHT_DISCRETE_STAGING_GIB: f64 = 4.0;
/// Minimum free amdgpu GTT headroom reserved on UMA boxes above `persist + step` (GiB).
pub const PREFLIGHT_GTT_MARGIN_GIB: f64 = 4.0;
/// GTT total threshold for UMA classification when paired with small BIOS VRAM carveout.
const UMA_GTT_THRESHOLD_BYTES: u64 = 32u64 << 30;
/// Max BIOS VRAM carveout for a UMA APU (discrete GPUs carry >= 8-32 GiB dedicated VRAM).
const UMA_VRAM_MAX_BYTES: u64 = 4u64 << 30;

/// One card's dedicated VRAM pool from sysfs `mem_info_vram_{used,total}` (bytes).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct VramRead {
    pub card: String,
    pub used: u64,
    pub total: u64,
}

impl VramRead {
    pub fn free(&self) -> u64 {
        self.total.saturating_sub(self.used)
    }
}

fn read_sysfs_u64(path: &Path) -> Option<u64> {
    fs::read_to_string(path).ok()?.trim().parse().ok()
}

/// Read `MemTotal` from `/proc/meminfo` (bytes).
pub fn mem_total_at(meminfo: &Path) -> Option<u64> {
    let text = fs::read_to_string(meminfo).ok()?;
    text.lines().find_map(|l| {
        let rest = l.strip_prefix("MemTotal:")?;
        let kib: u64 = rest.split_whitespace().next()?.parse().ok()?;
        Some(kib * 1024)
    })
}

/// Read dedicated VRAM `{used, total}` for `card` (e.g. `"card0"`) under `drm_root`.
pub fn vram_read_for_card(drm_root: &Path, card: &str) -> Option<VramRead> {
    let dev = drm_root.join(card).join("device");
    let used = read_sysfs_u64(&dev.join("mem_info_vram_used"))?;
    let total = read_sysfs_u64(&dev.join("mem_info_vram_total"))?;
    Some(VramRead {
        card: card.to_string(),
        used,
        total,
    })
}

/// Scan all `card*/device` entries under `drm_root` and pick the preferred GPU's `(GttRead, VramRead)`:
/// prefers the card with the largest dedicated `mem_info_vram_total` (matching `select_preferred_gpu_index`
/// on dual-GPU boxes with an iGPU + discrete GPU), falling back to the first card with readable GTT.
pub fn read_preferred_drm_mem_at(drm_root: &Path) -> (Option<GttRead>, Option<VramRead>) {
    let mut cards: Vec<(String, std::path::PathBuf)> = fs::read_dir(drm_root)
        .into_iter()
        .flatten()
        .flatten()
        .filter_map(|e| {
            let name = e.file_name().to_string_lossy().into_owned();
            let is_card = name
                .strip_prefix("card")
                .is_some_and(|n| !n.is_empty() && n.chars().all(|c| c.is_ascii_digit()));
            let dev = e.path().join("device");
            (is_card && dev.is_dir()).then_some((name, dev))
        })
        .collect();
    cards.sort_by(|a, b| a.1.cmp(&b.1));

    let mut best_vram: Option<(GttRead, VramRead)> = None;
    let mut first_gtt: Option<GttRead> = None;
    for (card, dev) in cards {
        let gtt = match (
            read_sysfs_u64(&dev.join("mem_info_gtt_used")),
            read_sysfs_u64(&dev.join("mem_info_gtt_total")),
        ) {
            (Some(used), Some(total)) => Some(GttRead {
                card: card.clone(),
                used,
                total,
            }),
            _ => None,
        };
        if let Some(g) = gtt {
            if first_gtt.is_none() {
                first_gtt = Some(g.clone());
            }
            if let Some(v) = vram_read_for_card(drm_root, &card) {
                if best_vram.as_ref().is_none_or(|(_, bv)| v.total > bv.total) {
                    best_vram = Some((g, v));
                }
            }
        }
    }
    if let Some((g, v)) = best_vram {
        (Some(g), Some(v))
    } else {
        let v = first_gtt
            .as_ref()
            .and_then(|g| vram_read_for_card(drm_root, &g.card));
        (first_gtt, v)
    }
}

/// Classify whether a Vulkan card is a UMA APU (sharing system RAM through GTT) vs. a discrete GPU.
/// Avoids false UMA detection on discrete GPUs on >= 64 GiB hosts (where amdgpu sets GTT = 50% RAM).
pub fn is_uma_pool(gtt: Option<&GttRead>, vram: Option<&VramRead>, mem_total_bytes: Option<u64>) -> bool {
    let Some(g) = gtt else {
        return false;
    };
    if let Some(v) = vram {
        return v.total <= UMA_VRAM_MAX_BYTES && g.total >= UMA_GTT_THRESHOLD_BYTES;
    }
    if let Some(mt) = mem_total_bytes {
        return mt > 0 && (g.total as f64) > 0.65 * (mt as f64);
    }
    g.total >= UMA_GTT_THRESHOLD_BYTES
}

/// Pre-flight host-RAM, VRAM, and amdgpu GTT headroom snapshot returned by `preflight_memory_guard`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PreflightMemReport {
    pub is_vk: bool,
    pub is_uma: bool,
    pub persist_gib: u64,
    pub step_gib: u64,
    pub required_host_gib: f64,
    pub mem_available_gib: Option<f64>,
    pub vram_free_gib: Option<f64>,
    pub vram_total_gib: Option<f64>,
    pub gtt_free_gib: Option<f64>,
    pub gtt_total_gib: Option<f64>,
}

/// Pure testable pre-flight memory guard: fails closed with exact GiB numbers before allocating
/// any device arena or loading model weights:
/// - **Host OS margin**: `min(8.0 GiB, max(2.0 GiB, 20% of MemTotal))` when `MemTotal` is known
///   (preserves the full `8.0 GiB` margin on `>= 40 GiB` servers while scaling proportionately on
///   `16–32 GiB` workstations; defaults to `8.0 GiB` if `MemTotal` is unknown).
/// - **UMA Vulkan** (`is_vk && is_uma`): `MemAvailable >= (persist + step) + host_margin` AND
///   `gtt_free >= (persist + step) + 4 GiB`.
/// - **Discrete Vulkan** (`is_vk && !is_uma`): `MemAvailable >= required_host + host_margin`
///   where `required_host = min(cpu_est_gib, 4.0)` when `cpu_est_gib > 0` (else `4.0` GiB staging),
///   AND when dedicated VRAM sysfs confirms comfortable headroom (`vram_free >= persist + step + 1.0 GiB`),
///   tensors live on discrete VRAM so `host_margin` is capped at `min(2.0 GiB, 20% of MemTotal)` (keeping
///   a `4.0 GiB` floor for Nano sits while refusing genuinely OOM hosts). Always requires `vram_free >= persist + step`.
/// - **CPU** (`!is_vk`): `MemAvailable >= cpu_est_gib + host_margin` (where `cpu_est_gib` is estimated
///   from actual model footprint, never the Vulkan `--persist-gib` default!).
#[allow(clippy::too_many_arguments)]
pub fn preflight_memory_guard_with(
    context: &str,
    persist_gib: u64,
    step_gib: u64,
    is_vk: bool,
    cpu_est_gib: f64,
    mem_avail_bytes: Option<u64>,
    mem_total_bytes: Option<u64>,
    gtt: Option<&GttRead>,
    vram: Option<&VramRead>,
) -> Result<PreflightMemReport> {
    let arena_gib = (persist_gib.saturating_add(step_gib)) as f64;
    let is_uma = is_vk && is_uma_pool(gtt, vram, mem_total_bytes);
    let required_host_gib = if is_uma {
        arena_gib
    } else if is_vk {
        if cpu_est_gib.is_finite() && cpu_est_gib > 0.0 {
            cpu_est_gib.min(PREFLIGHT_DISCRETE_STAGING_GIB)
        } else {
            PREFLIGHT_DISCRETE_STAGING_GIB
        }
    } else {
        cpu_est_gib.max(0.0)
    };
    let mem_avail_gib = mem_avail_bytes.map(|b| b as f64 / GIB);
    let vram_free_gib = vram.map(|v| v.free() as f64 / GIB);
    let vram_total_gib = vram.map(|v| v.total as f64 / GIB);
    let gtt_free_gib = gtt.map(|g| g.free() as f64 / GIB);
    let gtt_total_gib = gtt.map(|g| g.total as f64 / GIB);

    let discrete_vram_ample = is_vk
        && !is_uma
        && vram_free_gib.is_some_and(|vf| vf >= arena_gib + 1.0);
    let host_margin_gib = if discrete_vram_ample {
        match mem_total_bytes {
            Some(mt) if mt > 0 => 2.0_f64.min((mt as f64 / GIB) * 0.20),
            _ => 2.0,
        }
    } else {
        match mem_total_bytes {
            Some(mt) if mt > 0 => PREFLIGHT_HOST_MARGIN_GIB.min((mt as f64 / GIB) * 0.20).max(2.0),
            _ => PREFLIGHT_HOST_MARGIN_GIB,
        }
    };

    if let Some(avail) = mem_avail_gib {
        let floor = required_host_gib + host_margin_gib;
        if avail < floor {
            bail!(
                "{context}: REFUSED by pre-flight host-RAM guard: MemAvailable={avail:.2} GiB < required {required_host_gib:.1} GiB + {host_margin_gib:.2} GiB margin = {floor:.2} GiB (persist={persist_gib} GiB, step={step_gib} GiB, vk={is_vk}, uma={is_uma})"
            );
        }
    }

    if is_vk && is_uma {
        if let Some(gf) = gtt_free_gib {
            let floor = arena_gib + PREFLIGHT_GTT_MARGIN_GIB;
            if gf < floor {
                bail!(
                    "{context}: REFUSED by pre-flight GTT guard: gtt_free={gf:.2} GiB < arena {arena_gib:.1} GiB + {PREFLIGHT_GTT_MARGIN_GIB:.1} GiB margin = {floor:.1} GiB (persist={persist_gib} GiB, step={step_gib} GiB)"
                );
            }
        }
    } else if is_vk && !is_uma {
        if let Some(vf) = vram_free_gib {
            if vf < arena_gib {
                bail!(
                    "{context}: REFUSED by pre-flight VRAM guard: vram_free={vf:.2} GiB < arena {arena_gib:.1} GiB (persist={persist_gib} GiB, step={step_gib} GiB)"
                );
            }
        }
    }

    Ok(PreflightMemReport {
        is_vk,
        is_uma,
        persist_gib,
        step_gib,
        required_host_gib,
        mem_available_gib: mem_avail_gib,
        vram_free_gib,
        vram_total_gib,
        gtt_free_gib,
        gtt_total_gib,
    })
}

/// Estimate F32 + MXFP4 body footprint in GiB for CPU pre-flight gating (avoids using Vulkan `--persist-gib`).
pub fn estimate_model_cpu_gib(cfg: &GptOssConfig, n_layers: usize, inter: usize) -> f64 {
    let h = cfg.hidden as f64;
    let vocab = cfg.vocab as f64;
    let ne = cfg.n_experts as f64;
    let qkv_o = ((cfg.n_heads + 2 * cfg.n_kv_heads) * cfg.head_dim) as f64 * h * 2.0; // approx F32 attn
    let exps_bytes = ne * (2.0 * (inter as f64) * (h / 32.0) + h * (inter as f64 / 32.0)) * 17.0;
    let shared_bytes = 2.0 * vocab * h * 4.0;
    let total_bytes = shared_bytes + (n_layers as f64) * (qkv_o * 4.0 + exps_bytes);
    total_bytes / GIB
}

/// Live pre-flight host-RAM (`MemAvailable`), dedicated VRAM, and amdgpu GTT check using `vk::gtt`.
pub fn preflight_memory_guard(
    context: &str,
    persist_gib: u64,
    step_gib: u64,
    is_vk: bool,
    cpu_est_gib: f64,
) -> Result<PreflightMemReport> {
    let (gtt, vram) = if is_vk {
        read_preferred_drm_mem_at(Path::new(DRM_ROOT))
    } else {
        (None, None)
    };
    preflight_memory_guard_with(
        context,
        persist_gib,
        step_gib,
        is_vk,
        cpu_est_gib,
        mem_available(),
        mem_total_at(Path::new(MEMINFO)),
        gtt.as_ref(),
        vram.as_ref(),
    )
}

use super::depth_fold::{
    forward_layer_adapted, forward_layer_adapted_core, load_adapters_safetensors,
    save_adapters_safetensors, select_topk, AttnOutputLora, WideExpertBranch, WideExpertLayer,
    DEPTH_FOLD_LOOP_END, DEPTH_FOLD_LOOP_LR_MULT, DEPTH_FOLD_LOOP_START,
};

/// Harmony chat special token IDs resolved from a model's `tokenizer.json`.
#[derive(Clone, Debug)]
pub struct HarmonyTokens {
    pub start: u32,
    pub message: u32,
    pub end: u32,
    pub channel: u32,
    pub ret: u32,
    pub eot: u32,
}

impl HarmonyTokens {
    pub fn from_tokenizer(tok: &Tokenizer) -> Option<Self> {
        Some(Self {
            start: tok.token_to_id("<|start|>")?,
            message: tok.token_to_id("<|message|>")?,
            end: tok.token_to_id("<|end|>")?,
            channel: tok.token_to_id("<|channel|>")?,
            ret: tok.token_to_id("<|return|>")?,
            eot: tok.token_to_id("<|endoftext|>").unwrap_or(199_999),
        })
    }

    pub fn is_stop(&self, id: u32) -> bool {
        id == self.ret || id == self.eot
    }
}

fn encode_plain(tok: &Tokenizer, s: &str) -> Result<Vec<u32>> {
    let enc = tok
        .encode(s, false)
        .map_err(|e| anyhow!("tokenizer encode failed: {e}"))?;
    Ok(enc.get_ids().to_vec())
}

/// Format a Harmony chat prompt (`system` + `user` + assistant opening).
/// When `open_final_channel` is `true`, appends `<|channel|>final<|message|>` so the model
/// emits the final answer directly (used for teacher-forced PPL over direct reference answers).
pub fn encode_harmony_prompt(
    tok: &Tokenizer,
    prompt: &str,
    effort: &str,
    open_final_channel: bool,
) -> Result<Vec<u32>> {
    if let Some(ht) = HarmonyTokens::from_tokenizer(tok) {
        let mut ids = Vec::with_capacity(prompt.len() / 3 + 48);
        ids.push(ht.start);
        ids.extend(encode_plain(tok, "system")?);
        ids.push(ht.message);
        ids.extend(encode_plain(
            tok,
            &format!("You are a helpful software engineering assistant.\nReasoning: {effort}"),
        )?);
        ids.push(ht.end);
        ids.push(ht.start);
        ids.extend(encode_plain(tok, "user")?);
        ids.push(ht.message);
        ids.extend(encode_plain(tok, prompt)?);
        ids.push(ht.end);
        ids.push(ht.start);
        ids.extend(encode_plain(tok, "assistant")?);
        if open_final_channel {
            ids.push(ht.channel);
            ids.extend(encode_plain(tok, "final")?);
            ids.push(ht.message);
        }
        Ok(ids)
    } else {
        let text = format!("User: {prompt}\nAssistant: ");
        encode_plain(tok, &text)
    }
}

/// Encode `(prompt, target_answer)` into `(full_ids, lo)` where `full_ids[lo..]` are the target tokens.
pub fn encode_harmony_pair(
    tok: &Tokenizer,
    prompt: &str,
    answer: &str,
    effort: &str,
    max_seq: usize,
) -> Result<(Vec<u32>, usize)> {
    let mut full = encode_harmony_prompt(tok, prompt, effort, true)?;
    let lo = full.len();
    if lo == 0 {
        bail!("encoded empty prompt (lo == 0)");
    }
    let mut tgt = encode_plain(tok, answer)?;
    if let Some(ht) = HarmonyTokens::from_tokenizer(tok) {
        tgt.push(ht.ret);
    }
    if tgt.is_empty() {
        bail!("encoded empty target answer");
    }
    if max_seq > 0 && lo + tgt.len() > max_seq {
        if lo + 1 >= max_seq {
            bail!("prompt length ({lo}) leaves no room under max_seq ({max_seq})");
        }
        tgt.truncate(max_seq - lo);
    }
    full.extend_from_slice(&tgt);
    Ok((full, lo))
}

/// One row from an evaluation board JSONL or raw healing corpus JSONL.
#[derive(Clone, Debug, Deserialize)]
pub struct Rung0Row {
    #[serde(default)]
    pub id: String,
    #[serde(default, alias = "domain")]
    pub category: String,
    #[serde(default)]
    pub prompt: String,
    /// Optional whole-turn reasoning trace (`<|content_thinking|>...`); preserved in Inkling Track-R framing.
    #[serde(default)]
    pub reasoning: Option<String>,
    /// Reference answer for board PPL or SFT (`String` or JSON object/array serialized compactly).
    #[serde(default, alias = "response", alias = "completion", alias = "answer")]
    pub reference_solution: Option<serde_json::Value>,
    /// Optional pre-tokenized prompt IDs (overrides text prompt if non-empty).
    #[serde(default)]
    pub prompt_ids: Vec<u32>,
    /// Optional pre-tokenized turn IDs (overrides `reference_solution` if non-empty).
    #[serde(default)]
    pub turn_ids: Vec<u32>,
    /// Optional pre-tokenized combined IDs with split offset `lo`.
    #[serde(default)]
    pub ids: Vec<u32>,
    #[serde(default)]
    pub lo: usize,
    /// Optional exact per-token teacher log-probs for clamped-at-zero OPD.
    #[serde(default)]
    pub teacher_lp: Option<Vec<f32>>,
    #[serde(default = "default_one_f32")]
    pub weight: f32,
}

fn default_one_f32() -> f32 {
    1.0
}

impl Rung0Row {
    pub fn answer_text(&self) -> Option<String> {
        match self.reference_solution.as_ref()? {
            serde_json::Value::String(s) => Some(s.clone()),
            serde_json::Value::Null => None,
            other => serde_json::to_string(other).ok(),
        }
    }

    pub fn resolve_ids(
        &self,
        tok: Option<&Tokenizer>,
        effort: &str,
        max_seq: usize,
    ) -> Result<(Vec<u32>, usize)> {
        if !self.ids.is_empty() && self.lo > 0 && self.lo < self.ids.len() {
            let mut full = self.ids.clone();
            if max_seq > 0 && full.len() > max_seq {
                if self.lo + 1 >= max_seq {
                    bail!("row {}: lo={} >= max_seq={}", self.id, self.lo, max_seq);
                }
                full.truncate(max_seq);
            }
            return Ok((full, self.lo));
        }
        if !self.prompt_ids.is_empty() && !self.turn_ids.is_empty() {
            let mut full = self.prompt_ids.clone();
            let lo = full.len();
            let mut turn = self.turn_ids.clone();
            if max_seq > 0 && lo + turn.len() > max_seq {
                if lo + 1 >= max_seq {
                    bail!("row {}: prompt_ids={} >= max_seq={}", self.id, lo, max_seq);
                }
                turn.truncate(max_seq - lo);
            }
            full.extend_from_slice(&turn);
            return Ok((full, lo));
        }
        let t = tok.ok_or_else(|| anyhow!("row {}: tokenizer required for text rows", self.id))?;
        let ans = self
            .answer_text()
            .ok_or_else(|| anyhow!("row {}: missing reference_solution/response", self.id))?;
        encode_harmony_pair(t, &self.prompt, &ans, effort, max_seq)
    }
}

pub fn load_rung0_rows(path: &Path) -> Result<Vec<Rung0Row>> {
    let f = File::open(path).with_context(|| format!("open {}", path.display()))?;
    let mut rows = Vec::new();
    for (idx, line) in BufReader::new(f).lines().enumerate() {
        let l = line.with_context(|| format!("read {}:{}", path.display(), idx + 1))?;
        if l.trim().is_empty() {
            continue;
        }
        let mut r: Rung0Row = serde_json::from_str(&l)
            .with_context(|| format!("parse {}:{}", path.display(), idx + 1))?;
        if r.id.is_empty() {
            r.id = format!("row_{idx:05}");
        }
        if r.category.is_empty() {
            r.category = "general".to_string();
        }
        rows.push(r);
    }
    if rows.is_empty() {
        bail!("loaded 0 rows from {}", path.display());
    }
    Ok(rows)
}

/// Compute `[pos_offset .. pos_offset + q_len)` of the YaRN RoPE `[cos, sin]` table directly in `O(q_len)`.
pub(crate) fn yarn_cos_sin_slice(pos_offset: usize, q_len: usize, cfg: &GptOssConfig) -> Vec<f64> {
    yarn_cos_sin_range(pos_offset, q_len, cfg)
}

/// Per-layer host-resident KV cache slot (`[nkv, cached_len, hd]` stored head-major).
#[derive(Clone, Default)]
pub struct LayerKv {
    pub len: usize,
    pub nkv: usize,
    pub hd: usize,
    /// `[nkv][len * hd]` so appending `q_len` positions per KV head is O(q_len * hd).
    pub k: Vec<Vec<f32>>,
    pub v: Vec<Vec<f32>>,
}

impl LayerKv {
    pub fn new(nkv: usize, hd: usize) -> Self {
        Self {
            len: 0,
            nkv,
            hd,
            k: vec![Vec::new(); nkv],
            v: vec![Vec::new(); nkv],
        }
    }

    /// Append `k_new` and `v_new` shaped `[nkv, q_len, hd]` (flattened head-major).
    pub fn append(&mut self, k_new: &[f64], v_new: &[f64], q_len: usize) {
        let stride = q_len * self.hd;
        for g in 0..self.nkv {
            let ks = &k_new[g * stride..(g + 1) * stride];
            let vs = &v_new[g * stride..(g + 1) * stride];
            self.k[g].extend(ks.iter().map(|&x| x as f32));
            self.v[g].extend(vs.iter().map(|&x| x as f32));
        }
        self.len += q_len;
    }

    /// Slice `[k_start..self.len]` for KV head `g` as `Vec<f64>` of length `(len - k_start) * hd`.
    pub fn slice_head_f64(&self, g: usize, k_start: usize) -> (Vec<f64>, Vec<f64>) {
        let off = k_start * self.hd;
        let ks = self.k[g][off..].iter().map(|&x| x as f64).collect();
        let vs = self.v[g][off..].iter().map(|&x| x as f64).collect();
        (ks, vs)
    }
}

/// Complete per-pass KV cache for a `GptOssBody` with optional middle loop `[loop_start, loop_end)`.
/// Because `LoopCtrls` mixes strictly across layers at the same token position, keeping separate
/// KV caches per loop pass is mathematically bit-exact vs. full-sequence forward.
pub struct LoopKvCache {
    pub prelude: Vec<LayerKv>,
    /// `loop_passes[pass_idx][il - loop_start]` for `pass_idx in 0..passes`.
    pub loop_passes: Vec<Vec<LayerKv>>,
    pub coda: Vec<LayerKv>,
    pub loop_start: usize,
    pub loop_end: usize,
    pub passes: usize,
    pub seq_len: usize,
}

impl LoopKvCache {
    pub fn new(cfg: &GptOssConfig, loop_start: usize, loop_end: usize, passes: usize) -> Self {
        let n_loop = loop_end.saturating_sub(loop_start);
        let mk = || LayerKv::new(cfg.n_kv_heads, cfg.head_dim);
        Self {
            prelude: (0..loop_start).map(|_| mk()).collect(),
            loop_passes: (0..passes).map(|_| (0..n_loop).map(|_| mk()).collect()).collect(),
            coda: (loop_end..cfg.n_layers).map(|_| mk()).collect(),
            loop_start,
            loop_end,
            passes,
            seq_len: 0,
        }
    }
}

pub(crate) fn rms_weighted<D: Device + 'static>(tape: &mut Tape<D>, x: &Tensor, w: &Tensor, eps: f64) -> Result<Tensor> {
    let xn = tape.op(Op::RmsNorm { eps }, &[x]).map_err(|e| anyhow!("{e}"))?;
    tape.op(Op::Mul, &[&xn, w]).map_err(|e| anyhow!("{e}"))
}

fn linear_bias<D: Device + 'static>(tape: &mut Tape<D>, x: &Tensor, w: &Tensor, b: &Tensor) -> Result<Tensor> {
    let mm = tape.op(Op::Matmul { ta: false, tb: true }, &[x, w]).map_err(|e| anyhow!("{e}"))?;
    tape.op(Op::Add, &[&mm, b]).map_err(|e| anyhow!("{e}"))
}

pub(crate) fn stack_norm_states<D: Device + 'static>(tape: &mut Tape<D>, outs: &[Tensor]) -> Result<Tensor> {
    let (t_len, h) = (outs[0].shape[0], outs[0].shape[1]);
    let flat_n = t_len * h;
    let mut rev: Vec<Tensor> = outs
        .iter()
        .rev()
        .map(|o| tape.op(Op::Reshape { shape: Rc::from(vec![1usize, flat_n]) }, &[o]).map_err(|e| anyhow!("{e}")))
        .collect::<Result<Vec<_>>>()?;
    let mut cat = rev.remove(0);
    for nxt in rev {
        cat = tape.op(Op::Concat, &[&cat, &nxt]).map_err(|e| anyhow!("{e}"))?;
    }
    let stacked = tape
        .op(Op::Reshape { shape: Rc::from(vec![outs.len(), t_len, h]) }, &[&cat])
        .map_err(|e| anyhow!("{e}"))?;
    tape.op(Op::RmsNorm { eps: 1e-6 }, &[&stacked]).map_err(|e| anyhow!("{e}"))
}

/// Forward one `GptOssLayer` incrementally using `kv` (prefill `q_len > 1` or decode `q_len == 1`),
/// with optional `LayerCtrl`, `AttnOutputLora`, and `WideExpertLayer` (no-grad inference path).
#[allow(clippy::too_many_arguments)]
pub(crate) fn forward_layer_kv<D: Device + 'static>(
    layer: &GptOssLayer,
    tape: &mut Tape<D>,
    x: &Tensor,
    cos_sin: &Tensor,
    cfg: &GptOssConfig,
    pos_offset: usize,
    kv: &mut LayerKv,
    ctrl: Option<&LayerCtrl>,
    states: Option<&Tensor>,
    lora: Option<&AttnOutputLora>,
    wide: Option<&WideExpertLayer>,
) -> Result<Tensor> {
    let q_len = x.shape[0];
    let (h, inter, nh, nkv, hd, ne, topk) = (
        cfg.hidden,
        cfg.moe_inter(),
        cfg.n_heads,
        cfg.n_kv_heads,
        cfg.head_dim,
        cfg.n_experts,
        cfg.top_k,
    );
    let rep = nh / nkv;

    let (xq, xk, xv, msg_ffn) = if let (Some(lc), Some(st)) = (ctrl, states) {
        let msgs = LoopCtrls::messages_layer(tape, lc, st).map_err(|e| anyhow!("{e}"))?;
        let q_in = LoopCtrls::control_layer(tape, lc, x, &msgs[0], 0).map_err(|e| anyhow!("{e}"))?;
        let k_in = LoopCtrls::control_layer(tape, lc, x, &msgs[1], 1).map_err(|e| anyhow!("{e}"))?;
        let v_in = LoopCtrls::control_layer(tape, lc, x, &msgs[2], 2).map_err(|e| anyhow!("{e}"))?;
        (q_in, k_in, v_in, Some(msgs[3].clone()))
    } else {
        (x.clone(), x.clone(), x.clone(), None)
    };

    let nq = rms_weighted(tape, &xq, &layer.attn_norm, cfg.rms_eps)?;
    let nk = if ctrl.is_some() { rms_weighted(tape, &xk, &layer.attn_norm, cfg.rms_eps)? } else { nq.clone() };
    let nv = if ctrl.is_some() { rms_weighted(tape, &xv, &layer.attn_norm, cfg.rms_eps)? } else { nq.clone() };
    let q_lin = linear_bias(tape, &nq, &layer.wq, &layer.bq)?;
    let k_lin = linear_bias(tape, &nk, &layer.wk, &layer.bk)?;
    let v_lin = linear_bias(tape, &nv, &layer.wv, &layer.bv)?;

    let q3 = tape.op(Op::Reshape { shape: Rc::from(vec![q_len, nh, hd]) }, &[&q_lin]).map_err(|e| anyhow!("{e}"))?;
    let k3 = tape.op(Op::Reshape { shape: Rc::from(vec![q_len, nkv, hd]) }, &[&k_lin]).map_err(|e| anyhow!("{e}"))?;
    let v3 = tape.op(Op::Reshape { shape: Rc::from(vec![q_len, nkv, hd]) }, &[&v_lin]).map_err(|e| anyhow!("{e}"))?;

    let (q_htd, k_khtd) = prepare_qk_htd(tape, &q3, &k3, cos_sin, cfg, layer.swa, pos_offset)
        .map_err(|e| anyhow!("{e}"))?;
    let v_khtd = tape.op(Op::Permute { perm: Rc::from(vec![1, 0, 2]) }, &[&v3]).map_err(|e| anyhow!("{e}"))?;

    let k_new = tape.read(&k_khtd).map_err(|e| anyhow!("{e}"))?;
    let v_new = tape.read(&v_khtd).map_err(|e| anyhow!("{e}"))?;
    kv.append(&k_new, &v_new, q_len);
    let total_len = kv.len;
    debug_assert_eq!(total_len, pos_offset + q_len);

    // For SWA layers (both single-token decode and chunked prefill), keys older than
    // `pos_offset - (swa_window - 1)` cannot be attended by any query in `[pos_offset .. total_len)`.
    let k_start = if layer.swa {
        pos_offset.saturating_sub(cfg.swa_window.saturating_sub(1))
    } else {
        0
    };
    let k_len = total_len - k_start;
    let rel_offset = pos_offset - k_start;

    let q_flat = tape.op(Op::Reshape { shape: Rc::from(vec![nh, q_len * hd]) }, &[&q_htd]).map_err(|e| anyhow!("{e}"))?;
    let sinks_col = tape.op(Op::Reshape { shape: Rc::from(vec![nh, 1]) }, &[&layer.sinks]).map_err(|e| anyhow!("{e}"))?;
    let scale = 1.0 / (hd as f64).sqrt();

    let mut ctx_acc: Option<Tensor> = None;
    for g in 0..nkv {
        let q_ids: Rc<[u32]> = Rc::from(((g * rep) as u32..((g + 1) * rep) as u32).collect::<Vec<_>>());
        let q_rows = tape.op(Op::GetRows { ids: q_ids.clone() }, &[&q_flat]).map_err(|e| anyhow!("{e}"))?;
        let s_rows = tape.op(Op::GetRows { ids: q_ids }, &[&sinks_col]).map_err(|e| anyhow!("{e}"))?;
        let q_g = tape.op(Op::Reshape { shape: Rc::from(vec![rep, q_len, hd]) }, &[&q_rows]).map_err(|e| anyhow!("{e}"))?;
        let s_g = tape.op(Op::Reshape { shape: Rc::from(vec![rep]) }, &[&s_rows]).map_err(|e| anyhow!("{e}"))?;

        let (k_g_vals, v_g_vals) = kv.slice_head_f64(g, k_start);
        let k_one = tape.input(&uniq_name("kv_k"), &[1, k_len * hd], DType::F32, &k_g_vals).map_err(|e| anyhow!("{e}"))?;
        let v_one = tape.input(&uniq_name("kv_v"), &[1, k_len * hd], DType::F32, &v_g_vals).map_err(|e| anyhow!("{e}"))?;
        let rep_ids: Rc<[u32]> = Rc::from(vec![0u32; rep]);
        let k_rep = tape.op(Op::GetRows { ids: rep_ids.clone() }, &[&k_one]).map_err(|e| anyhow!("{e}"))?;
        let v_rep = tape.op(Op::GetRows { ids: rep_ids }, &[&v_one]).map_err(|e| anyhow!("{e}"))?;
        let k_g = tape.op(Op::Reshape { shape: Rc::from(vec![rep, k_len, hd]) }, &[&k_rep]).map_err(|e| anyhow!("{e}"))?;
        let v_g = tape.op(Op::Reshape { shape: Rc::from(vec![rep, k_len, hd]) }, &[&v_rep]).map_err(|e| anyhow!("{e}"))?;

        let raw_s = tape.op(Op::Bmm { ta: false, tb: true }, &[&q_g, &k_g]).map_err(|e| anyhow!("{e}"))?;
        let scaled_s = tape.op(Op::Scale(scale), &[&raw_s]).map_err(|e| anyhow!("{e}"))?;
        let scores = if q_len > 1 {
            let kind = if layer.swa {
                MaskKind::Sliding { window: cfg.swa_window, offset: rel_offset }
            } else {
                MaskKind::Causal { offset: rel_offset }
            };
            tape.op(Op::Mask { kind }, &[&scaled_s]).map_err(|e| anyhow!("{e}"))?
        } else {
            scaled_s
        };
        let probs = tape.op(Op::SoftmaxSink, &[&scores, &s_g]).map_err(|e| anyhow!("{e}"))?;
        let ctx_htd = tape.op(Op::Bmm { ta: false, tb: false }, &[&probs, &v_g]).map_err(|e| anyhow!("{e}"))?;
        let ctx_thd = tape.op(Op::Permute { perm: Rc::from(vec![1, 0, 2]) }, &[&ctx_htd]).map_err(|e| anyhow!("{e}"))?;
        let ctx_g = tape.op(Op::Reshape { shape: Rc::from(vec![q_len, rep * hd]) }, &[&ctx_thd]).map_err(|e| anyhow!("{e}"))?;
        ctx_acc = Some(match ctx_acc {
            None => ctx_g,
            Some(prev) => tape.op(Op::Concat, &[&prev, &ctx_g]).map_err(|e| anyhow!("{e}"))?,
        });
    }
    let ctx = ctx_acc.expect("nkv >= 1");
    let mut attn_out = linear_bias(tape, &ctx, &layer.wo, &layer.bo)?;
    if let Some(la) = lora {
        if let Some(delta) = la.apply(tape, layer.il, &ctx)? {
            attn_out = tape.op(Op::Add, &[&attn_out, &delta]).map_err(|e| anyhow!("{e}"))?;
        }
    }
    let h_mid = tape.op(Op::Add, &[x, &attn_out]).map_err(|e| anyhow!("{e}"))?;

    let f_in = if let (Some(lc), Some(mf)) = (ctrl, msg_ffn.as_ref()) {
        LoopCtrls::control_layer(tape, lc, &h_mid, mf, 3).map_err(|e| anyhow!("{e}"))?
    } else {
        h_mid.clone()
    };
    let nf = rms_weighted(tape, &f_in, &layer.post_norm, cfg.rms_eps)?;

    let r_logits = linear_bias(tape, &nf, &layer.router, &layer.router_b)?;
    let r_vals = tape.read(&r_logits).map_err(|e| anyhow!("{e}"))?;
    let (exp_ids, flat_ids, tok_ids) = select_topk(&r_vals, q_len, ne, topk);
    let exp_rc: Rc<[u32]> = Rc::from(exp_ids.clone());
    let tok_rc: Rc<[u32]> = Rc::from(tok_ids.clone());

    let r_flat = tape.op(Op::Reshape { shape: Rc::from(vec![q_len * ne, 1]) }, &[&r_logits]).map_err(|e| anyhow!("{e}"))?;
    let r_top = tape.op(Op::GetRows { ids: Rc::from(flat_ids) }, &[&r_flat]).map_err(|e| anyhow!("{e}"))?;
    let r_tk = tape.op(Op::Reshape { shape: Rc::from(vec![q_len, topk]) }, &[&r_top]).map_err(|e| anyhow!("{e}"))?;
    let w_tk = tape.op(Op::SoftmaxSink, &[&r_tk]).map_err(|e| anyhow!("{e}"))?;
    let w_flat = tape.op(Op::Reshape { shape: Rc::from(vec![q_len * topk, 1]) }, &[&w_tk]).map_err(|e| anyhow!("{e}"))?;
    let w_scale = tape.op(Op::Reshape { shape: Rc::from(vec![q_len * topk, 1, 1]) }, &[&w_tk]).map_err(|e| anyhow!("{e}"))?;

    let x_exp = tape.op(Op::GetRows { ids: tok_rc.clone() }, &[&nf]).map_err(|e| anyhow!("{e}"))?;
    let g_mm = tape.op(Op::GroupedMatmulMxfp4 { ids: exp_rc.clone(), e: ne, n: inter, k: h }, &[&x_exp, &layer.exp_gate]).map_err(|e| anyhow!("{e}"))?;
    let gb = tape.op(Op::GetRows { ids: exp_rc.clone() }, &[&layer.exp_b_gate]).map_err(|e| anyhow!("{e}"))?;
    let g_pre = tape.op(Op::Add, &[&g_mm, &gb]).map_err(|e| anyhow!("{e}"))?;

    let u_mm = tape.op(Op::GroupedMatmulMxfp4 { ids: exp_rc.clone(), e: ne, n: inter, k: h }, &[&x_exp, &layer.exp_up]).map_err(|e| anyhow!("{e}"))?;
    let ub = tape.op(Op::GetRows { ids: exp_rc.clone() }, &[&layer.exp_b_up]).map_err(|e| anyhow!("{e}"))?;
    let u_pre = tape.op(Op::Add, &[&u_mm, &ub]).map_err(|e| anyhow!("{e}"))?;

    let act = tape
        .op(Op::ClampSwiGlu { gate_max: cfg.gate_max, up_lim: cfg.up_lim, alpha: cfg.swiglu_alpha }, &[&g_pre, &u_pre])
        .map_err(|e| anyhow!("{e}"))?;
    let d_mm = tape.op(Op::GroupedMatmulMxfp4 { ids: exp_rc.clone(), e: ne, n: h, k: inter }, &[&act, &layer.exp_down]).map_err(|e| anyhow!("{e}"))?;
    let db = tape.op(Op::GetRows { ids: exp_rc }, &[&layer.exp_b_down]).map_err(|e| anyhow!("{e}"))?;
    let d_out = tape.op(Op::Add, &[&d_mm, &db]).map_err(|e| anyhow!("{e}"))?;

    let d_3 = tape.op(Op::Reshape { shape: Rc::from(vec![q_len * topk, 1, h]) }, &[&d_out]).map_err(|e| anyhow!("{e}"))?;
    let w_d3 = tape.op(Op::Bmm { ta: false, tb: false }, &[&w_scale, &d_3]).map_err(|e| anyhow!("{e}"))?;
    let w_d = tape.op(Op::Reshape { shape: Rc::from(vec![q_len * topk, h]) }, &[&w_d3]).map_err(|e| anyhow!("{e}"))?;

    let mut out = tape.op(Op::ScatterAdd { ids: tok_rc }, &[&h_mid, &w_d]).map_err(|e| anyhow!("{e}"))?;

    if let Some(wb) = wide {
        let mut by_exp: Vec<Vec<(u32, u32)>> = vec![Vec::new(); ne];
        for (slot, (&e, &t)) in exp_ids.iter().zip(&tok_ids).enumerate() {
            by_exp[e as usize].push((t, slot as u32));
        }
        for (e, pairs) in by_exp.iter().enumerate() {
            if pairs.is_empty() {
                continue;
            }
            let n_e = pairs.len();
            let e_toks: Rc<[u32]> = Rc::from(pairs.iter().map(|&(t, _)| t).collect::<Vec<_>>());
            let e_slots: Rc<[u32]> = Rc::from(pairs.iter().map(|&(_, s)| s).collect::<Vec<_>>());
            let xe = tape.op(Op::GetRows { ids: e_toks.clone() }, &[&nf]).map_err(|err| anyhow!("{err}"))?;
            let ge = linear_bias(tape, &xe, &wb.w_gate[e], &wb.b_gate[e])?;
            let ue = linear_bias(tape, &xe, &wb.w_up[e], &wb.b_up[e])?;
            let ae = tape
                .op(Op::ClampSwiGlu { gate_max: cfg.gate_max, up_lim: cfg.up_lim, alpha: cfg.swiglu_alpha }, &[&ge, &ue])
                .map_err(|err| anyhow!("{err}"))?;
            let de = tape.op(Op::Matmul { ta: false, tb: true }, &[&ae, &wb.w_down[e]]).map_err(|err| anyhow!("{err}"))?;
            let we_col = tape.op(Op::GetRows { ids: e_slots }, &[&w_flat]).map_err(|err| anyhow!("{err}"))?;
            let we_3 = tape.op(Op::Reshape { shape: Rc::from(vec![n_e, 1, 1]) }, &[&we_col]).map_err(|err| anyhow!("{err}"))?;
            let de_3 = tape.op(Op::Reshape { shape: Rc::from(vec![n_e, 1, h]) }, &[&de]).map_err(|err| anyhow!("{err}"))?;
            let wde_3 = tape.op(Op::Bmm { ta: false, tb: false }, &[&we_3, &de_3]).map_err(|err| anyhow!("{err}"))?;
            let wde = tape.op(Op::Reshape { shape: Rc::from(vec![n_e, h]) }, &[&wde_3]).map_err(|err| anyhow!("{err}"))?;
            out = tape.op(Op::ScatterAdd { ids: e_toks }, &[&out, &wde]).map_err(|err| anyhow!("{err}"))?;
        }
    }

    Ok(out)
}

/// Advance `body` by `token_ids` (`q_len >= 1`) using `kv`, returning the final normalized hidden
/// state for the LAST token (`[1, H]` as `Vec<f64>`) and resetting the step arena after execution.
#[allow(clippy::too_many_arguments)]
pub fn step_kv_last_hidden<D: Device + 'static>(
    body: &GptOssBody,
    tape: &mut Tape<D>,
    token_ids: &[u32],
    kv: &mut LoopKvCache,
    ctrls: Option<&LoopCtrls>,
    lora: Option<&AttnOutputLora>,
    wide: Option<&WideExpertBranch>,
) -> Result<Vec<f64>> {
    let emb = body.embed.as_ref().ok_or_else(|| anyhow!("embed not loaded"))?;
    let on = body.out_norm.as_ref().ok_or_else(|| anyhow!("out_norm not loaded"))?;
    let q_len = token_ids.len();
    let pos_offset = kv.seq_len;
    let h = body.cfg.hidden;
    let cs_vals = yarn_cos_sin_slice(pos_offset, q_len, &body.cfg);
    let cs = tape
        .input(&uniq_name("kv_cs"), &[q_len, body.cfg.head_dim], DType::F32, &cs_vals)
        .map_err(|e| anyhow!("{e}"))?;

    // Prelude `0..loop_start`
    let mut x = tape
        .op(Op::GetRows { ids: Rc::from(token_ids.to_vec()) }, &[emb])
        .map_err(|e| anyhow!("{e}"))?;
    for il in 0..kv.loop_start {
        let wb = wide.and_then(|w| w.layers.get(&il));
        x = forward_layer_kv(
            &body.layers[&il],
            tape,
            &x,
            &cs,
            &body.cfg,
            pos_offset,
            &mut kv.prelude[il],
            None,
            None,
            lora,
            wb,
        )?;
    }

    // Looped core `loop_start..loop_end` across `1..=passes`
    let prelude_out = x;
    let mut prev_outs: Vec<Tensor> = Vec::new();
    let mut loop_final = prelude_out.clone();
    if kv.loop_end > kv.loop_start {
        for p in 1..=kv.passes {
            let states = if p > 1 { Some(stack_norm_states(tape, &prev_outs)?) } else { None };
            let mut cur = prelude_out.clone();
            let mut new_outs = Vec::with_capacity(kv.loop_end - kv.loop_start);
            for il in kv.loop_start..kv.loop_end {
                let lc = ctrls.filter(|_| p > 1).and_then(|c| c.layers.get(&il));
                let wb = wide.and_then(|w| w.layers.get(&il));
                cur = forward_layer_kv(
                    &body.layers[&il],
                    tape,
                    &cur,
                    &cs,
                    &body.cfg,
                    pos_offset,
                    &mut kv.loop_passes[p - 1][il - kv.loop_start],
                    lc,
                    states.as_ref(),
                    lora,
                    wb,
                )?;
                new_outs.push(cur.clone());
            }
            prev_outs = new_outs;
            loop_final = cur;
        }
    }

    // Coda `loop_end..n_layers`
    let mut y = loop_final;
    for il in kv.loop_end..body.cfg.n_layers {
        let wb = wide.and_then(|w| w.layers.get(&il));
        y = forward_layer_kv(
            &body.layers[&il],
            tape,
            &y,
            &cs,
            &body.cfg,
            pos_offset,
            &mut kv.coda[il - kv.loop_end],
            None,
            None,
            lora,
            wb,
        )?;
    }

    let last_row = tape
        .op(Op::GetRows { ids: Rc::from(vec![(q_len - 1) as u32]) }, &[&y])
        .map_err(|e| anyhow!("{e}"))?;
    let h_norm = rms_weighted(tape, &last_row, on, body.cfg.rms_eps)?;
    let h_vals = tape.read(&h_norm).map_err(|e| anyhow!("{e}"))?;
    debug_assert_eq!(h_vals.len(), h);
    tape.end_step().map_err(|e| anyhow!("{e}"))?;
    kv.seq_len += q_len;
    Ok(h_vals)
}

/// Greedy next token ID from final normalized hidden vector `[1, H]`.
fn greedy_next_token<D: Device + 'static>(
    body: &GptOssBody,
    tape: &mut Tape<D>,
    h_last: &[f64],
) -> Result<u32> {
    let head = body.lm_head.as_ref().ok_or_else(|| anyhow!("lm_head not loaded"))?;
    let h_t = tape
        .input(&uniq_name("dec_h"), &[1, body.cfg.hidden], DType::F32, h_last)
        .map_err(|e| anyhow!("{e}"))?;
    let logits_t = tape
        .op(Op::Matmul { ta: false, tb: true }, &[&h_t, head])
        .map_err(|e| anyhow!("{e}"))?;
    let logits = tape.read(&logits_t).map_err(|e| anyhow!("{e}"))?;
    tape.end_step().map_err(|e| anyhow!("{e}"))?;

    let mut best_id = 0usize;
    let mut best_val = f64::NEG_INFINITY;
    for (i, &v) in logits.iter().enumerate() {
        if v > best_val {
            best_val = v;
            best_id = i;
        }
    }
    Ok(best_id as u32)
}

/// Greedily generate up to `max_new_tokens` from `prompt_ids` using exact per-pass KV caching.
#[allow(clippy::too_many_arguments)]
pub fn greedy_generate_kv<D: Device + 'static>(
    body: &GptOssBody,
    tape: &mut Tape<D>,
    prompt_ids: &[u32],
    loop_start: usize,
    loop_end: usize,
    passes: usize,
    max_new_tokens: usize,
    stop_tokens: Option<&HarmonyTokens>,
    ctrls: Option<&LoopCtrls>,
    lora: Option<&AttnOutputLora>,
    wide: Option<&WideExpertBranch>,
) -> Result<Vec<u32>> {
    if prompt_ids.is_empty() {
        bail!("greedy_generate_kv: prompt_ids must be non-empty");
    }
    let mut kv = LoopKvCache::new(&body.cfg, loop_start, loop_end, passes);
    let mut h_last = step_kv_last_hidden(body, tape, prompt_ids, &mut kv, ctrls, lora, wide)?;
    let mut out = Vec::with_capacity(max_new_tokens);
    for _ in 0..max_new_tokens {
        let next = greedy_next_token(body, tape, &h_last)?;
        if stop_tokens.is_some_and(|st| st.is_stop(next)) {
            break;
        }
        out.push(next);
        if out.len() >= max_new_tokens {
            break;
        }
        h_last = step_kv_last_hidden(body, tape, &[next], &mut kv, ctrls, lora, wide)?;
    }
    Ok(out)
}

/// Full-sequence forward (`0..n_layers` + `out_norm`) returning `(pass_idx, h_norm)` for
/// `pass_idx in 1..=passes` (with optional checkpointing, `LoopCtrls`, `AttnOutputLora`, `WideExpertBranch`).
#[allow(clippy::too_many_arguments)]
pub fn forward_full_adapted<D: Device + 'static>(
    body: &GptOssBody,
    tape: &mut Tape<D>,
    token_ids: &[u32],
    loop_start: usize,
    loop_end: usize,
    passes: usize,
    ctrls: Option<&LoopCtrls>,
    lora: Option<&AttnOutputLora>,
    wide: Option<&WideExpertBranch>,
    checkpoint: bool,
    keep_passes: bool,
) -> Result<Vec<(usize, Tensor)>> {
    let emb = body.embed.as_ref().ok_or_else(|| anyhow!("embed not loaded"))?;
    let on = body.out_norm.as_ref().ok_or_else(|| anyhow!("out_norm not loaded"))?;
    let t_len = token_ids.len();
    let cs_vals = yarn_cos_sin(t_len, &body.cfg);
    let cs = tape
        .input(&uniq_name("full_cs"), &[t_len, body.cfg.head_dim], DType::F32, &cs_vals)
        .map_err(|e| anyhow!("{e}"))?;

    let mut x = tape
        .op(Op::GetRows { ids: Rc::from(token_ids.to_vec()) }, &[emb])
        .map_err(|e| anyhow!("{e}"))?;

    let run_lay = |tp: &mut Tape<D>,
                   lay: &GptOssLayer,
                   inp: &Tensor,
                   cs_t: &Tensor,
                   lc: Option<&LayerCtrl>,
                   st: Option<&Tensor>|
     -> Result<Tensor> {
        let wb = wide.and_then(|w| w.layers.get(&lay.il));
        let la_pair = lora.and_then(|la| la.layers.get(&lay.il).map(|l| (l, la.scale())));
        if checkpoint {
            let lay_c = lay.clone();
            let cfg_c = body.cfg.clone();
            let il = lay.il;
            let mut ins = vec![inp.clone(), cs_t.clone()];

            let has_ctrl = lc.is_some() && st.is_some();
            if let (Some(c_all), Some(st_ref)) = (ctrls.filter(|_| lc.is_some()), st) {
                ins.push(st_ref.clone());
                ins.extend(c_all.layer_inputs(il));
            }

            let lora_scale = la_pair.map(|(l, sc)| {
                ins.push(l.a.clone());
                ins.push(l.b.clone());
                sc
            });

            let wide_meta = wb.map(|w| {
                for e in 0..w.n_experts {
                    ins.push(w.w_gate[e].clone());
                    ins.push(w.w_up[e].clone());
                    ins.push(w.w_down[e].clone());
                    ins.push(w.b_gate[e].clone());
                    ins.push(w.b_up[e].clone());
                }
                (w.n_experts, w.delta_inter)
            });

            let out = tp
                .checkpoint(&ins, move |t2, i| {
                    let mut off = 2usize;
                    let (st2, lc2) = if has_ctrl {
                        let st_t = &i[off];
                        let lc_v = LoopCtrls::layer_from_inputs(il, &i[off + 1..off + 14]);
                        off += 14;
                        (Some(st_t), Some(lc_v))
                    } else {
                        (None, None)
                    };
                    let lora2 = lora_scale.map(|sc| {
                        let a = &i[off];
                        let b = &i[off + 1];
                        off += 2;
                        (a, b, sc)
                    });
                    let wide2 = wide_meta.map(|(ne, delta_inter)| {
                        let mut w_gate = Vec::with_capacity(ne);
                        let mut w_up = Vec::with_capacity(ne);
                        let mut w_down = Vec::with_capacity(ne);
                        let mut b_gate = Vec::with_capacity(ne);
                        let mut b_up = Vec::with_capacity(ne);
                        for _ in 0..ne {
                            w_gate.push(i[off].clone());
                            w_up.push(i[off + 1].clone());
                            w_down.push(i[off + 2].clone());
                            b_gate.push(i[off + 3].clone());
                            b_up.push(i[off + 4].clone());
                            off += 5;
                        }
                        WideExpertLayer {
                            layer: il,
                            n_experts: ne,
                            delta_inter,
                            w_gate,
                            w_up,
                            w_down,
                            b_gate,
                            b_up,
                        }
                    });
                    Ok(vec![forward_layer_adapted_core(
                        &lay_c,
                        t2,
                        &i[0],
                        &i[1],
                        &cfg_c,
                        lc2.as_ref(),
                        st2,
                        lora2,
                        wide2.as_ref(),
                    )?])
                })
                .map_err(|e| anyhow!("{e}"))?;
            return Ok(out[0].clone());
        }
        forward_layer_adapted(lay, tp, inp, cs_t, &body.cfg, lc, st, lora, wb)
    };

    for il in 0..loop_start {
        x = run_lay(tape, &body.layers[&il], &x, &cs, None, None)?;
    }

    let prelude_out = x;
    let mut prev_outs: Vec<Tensor> = Vec::new();
    let mut finals = Vec::new();

    if loop_end <= loop_start {
        let mut y = prelude_out;
        for il in loop_end..body.cfg.n_layers {
            y = run_lay(tape, &body.layers[&il], &y, &cs, None, None)?;
        }
        let h_norm = rms_weighted(tape, &y, on, body.cfg.rms_eps)?;
        finals.push((1, h_norm));
        return Ok(finals);
    }

    for p in 1..=passes {
        let states = if p > 1 { Some(stack_norm_states(tape, &prev_outs)?) } else { None };
        let mut cur = prelude_out.clone();
        let mut new_outs = Vec::with_capacity(loop_end - loop_start);
        for il in loop_start..loop_end {
            let lc = ctrls.filter(|_| p > 1).and_then(|c| c.layers.get(&il));
            cur = run_lay(tape, &body.layers[&il], &cur, &cs, lc, states.as_ref())?;
            new_outs.push(cur.clone());
        }
        prev_outs = new_outs;

        if keep_passes || p == passes {
            let mut y = cur;
            for il in loop_end..body.cfg.n_layers {
                y = run_lay(tape, &body.layers[&il], &y, &cs, None, None)?;
            }
            let h_norm = rms_weighted(tape, &y, on, body.cfg.rms_eps)?;
            finals.push((p, h_norm));
        }
    }
    Ok(finals)
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PassPplReport {
    pub pass: usize,
    pub mean_nll: f64,
    pub ppl: f64,
    pub tokens: usize,
    pub by_category_nll: BTreeMap<String, f64>,
    pub by_category_ppl: BTreeMap<String, f64>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Rung0EvalReport {
    pub rows: usize,
    pub n_layers: usize,
    pub moe_inter: usize,
    pub loop_start: usize,
    pub loop_end: usize,
    pub passes: Vec<PassPplReport>,
    pub ms_per_row: f64,
    pub generated_rows: usize,
    pub gen_ms_per_row: Option<f64>,
}

/// Evaluate teacher-forced NLL/PPL across `1..=passes` on `rows` (and optionally emit greedy
/// completions to `gen_out` for compiler-backed grading via the Python reference).
#[allow(clippy::too_many_arguments)]
pub fn eval_rung0_board<D: Device + 'static>(
    body: &GptOssBody,
    tape: &mut Tape<D>,
    rows: &[Rung0Row],
    tok: Option<&Tokenizer>,
    effort: &str,
    max_seq: usize,
    loop_start: usize,
    loop_end: usize,
    passes: usize,
    lean_head_chunk: usize,
    ctrls: Option<&LoopCtrls>,
    lora: Option<&AttnOutputLora>,
    wide: Option<&WideExpertBranch>,
    gen_out: Option<&Path>,
    max_new_tokens: usize,
    direct_final: bool,
) -> Result<Rung0EvalReport> {
    let eff_passes = if loop_end > loop_start { passes.max(1) } else { 1 };
    let mut sum_nll = vec![0.0f64; eff_passes];
    let mut sum_tok = vec![0usize; eff_passes];
    let mut cat_nll: Vec<BTreeMap<String, (f64, usize)>> = vec![BTreeMap::new(); eff_passes];

    let t0 = Instant::now();
    for r in rows {
        let (full, lo) = r.resolve_ids(tok, effort, max_seq)?;
        let tgt = &full[lo..];
        let fins = forward_full_adapted(
            body,
            tape,
            &full,
            loop_start,
            loop_end,
            eff_passes,
            ctrls,
            lora,
            wide,
            false,
            true,
        )?;
        for (idx, (_p, h_norm)) in fins.iter().enumerate() {
            let lp = body
                .turn_logprobs(tape, h_norm, lo, tgt, lean_head_chunk)
                .map_err(|e| anyhow!("{e}"))?;
            let vals = tape.read(&lp).map_err(|e| anyhow!("{e}"))?;
            let row_nll: f64 = -vals.iter().sum::<f64>();
            sum_nll[idx] += row_nll;
            sum_tok[idx] += vals.len();
            let ent = cat_nll[idx].entry(r.category.clone()).or_insert((0.0, 0));
            ent.0 += row_nll;
            ent.1 += vals.len();
        }
        tape.end_step().map_err(|e| anyhow!("{e}"))?;
    }
    let eval_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let mut pass_reports = Vec::with_capacity(eff_passes);
    for idx in 0..eff_passes {
        let mean_nll = sum_nll[idx] / (sum_tok[idx].max(1) as f64);
        let mut by_cat_nll = BTreeMap::new();
        let mut by_cat_ppl = BTreeMap::new();
        for (cat, (s, n)) in &cat_nll[idx] {
            let cn = *s / ((*n).max(1) as f64);
            by_cat_nll.insert(cat.clone(), cn);
            by_cat_ppl.insert(cat.clone(), cn.exp());
        }
        pass_reports.push(PassPplReport {
            pass: idx + 1,
            mean_nll,
            ppl: mean_nll.exp(),
            tokens: sum_tok[idx],
            by_category_nll: by_cat_nll,
            by_category_ppl: by_cat_ppl,
        });
    }

    let mut generated_rows = 0usize;
    let mut gen_ms_per_row = None;
    if let Some(out_path) = gen_out {
        let t_tok = tok.ok_or_else(|| anyhow!("--gen-out requires tokenizer.json"))?;
        let ht = HarmonyTokens::from_tokenizer(t_tok);
        if let Some(p) = out_path.parent() {
            fs::create_dir_all(p).with_context(|| format!("mkdir {}", p.display()))?;
        }
        let tmp = out_path.with_extension("jsonl.tmp");
        let mut f = File::create(&tmp).with_context(|| format!("create {}", tmp.display()))?;
        let tg = Instant::now();
        for r in rows {
            let prompt_ids = if !r.prompt_ids.is_empty() {
                r.prompt_ids.clone()
            } else {
                encode_harmony_prompt(t_tok, &r.prompt, effort, direct_final)?
            };
            let gen_ids = greedy_generate_kv(
                body,
                tape,
                &prompt_ids,
                loop_start,
                loop_end,
                eff_passes,
                max_new_tokens,
                ht.as_ref(),
                ctrls,
                lora,
                wide,
            )?;
            let decoded = t_tok
                .decode(&gen_ids, false)
                .map_err(|e| anyhow!("decode {}: {e}", r.id))?;
            let rec = serde_json::json!({
                "id": r.id,
                "category": r.category,
                "response": decoded,
                "gen_tokens": gen_ids.len(),
            });
            writeln!(f, "{}", serde_json::to_string(&rec).unwrap())?;
            generated_rows += 1;
        }
        drop(f);
        fs::rename(&tmp, out_path)?;
        gen_ms_per_row = Some(tg.elapsed().as_secs_f64() * 1000.0 / (generated_rows.max(1) as f64));
    }

    Ok(Rung0EvalReport {
        rows: rows.len(),
        n_layers: body.cfg.n_layers,
        moe_inter: body.cfg.moe_inter(),
        loop_start,
        loop_end,
        passes: pass_reports,
        ms_per_row: eval_ms / (rows.len().max(1) as f64),
        generated_rows,
        gen_ms_per_row,
    })
}

/// Hyperparameters for bounded pure-Rust Rung-0 healing sit.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Rung0SitConfig {
    pub loop_start: usize,
    pub loop_end: usize,
    pub passes_max: usize,
    pub gate_rank: usize,
    /// Base learning rate for `AttnOutputLora` and `WideExpertBranch`.
    pub lr_base: f64,
    /// Learning-rate multiplier applied to `LoopCtrls` (`lr_ctrl = lr_base * loop_lr_mult`, default `10.0`).
    pub loop_lr_mult: f64,
    pub wd: f64,
    pub grad_accum: usize,
    pub warmup_steps: u64,
    pub total_steps: u64,
    pub epochs: usize,
    pub max_grad_norm: f64,
    pub max_seq: usize,
    pub p1_weight: f64,
    pub p2_weight: f64,
    pub p3_weight: f64,
    pub lean_head_chunk: usize,
    pub eval_every_steps: u64,
    pub effort: String,
    pub checkpoint_layers: bool,
}

impl Default for Rung0SitConfig {
    fn default() -> Self {
        Self {
            loop_start: DEPTH_FOLD_LOOP_START,
            loop_end: DEPTH_FOLD_LOOP_END,
            passes_max: 3,
            gate_rank: 64,
            lr_base: 5e-5,
            loop_lr_mult: DEPTH_FOLD_LOOP_LR_MULT,
            wd: 0.01,
            grad_accum: 4,
            warmup_steps: 4,
            total_steps: 0,
            epochs: 1,
            max_grad_norm: 1.0,
            max_seq: 1024,
            p1_weight: 0.20,
            p2_weight: 0.30,
            p3_weight: 0.50,
            lean_head_chunk: 64,
            eval_every_steps: 10,
            effort: "low".to_string(),
            checkpoint_layers: true,
        }
    }
}

impl Rung0SitConfig {
    pub fn validate(&self) -> Result<()> {
        if !self.lr_base.is_finite() || self.lr_base <= 0.0 {
            bail!("lr_base must be finite > 0, got {}", self.lr_base);
        }
        if !self.loop_lr_mult.is_finite() || self.loop_lr_mult <= 0.0 {
            bail!("loop_lr_mult must be finite > 0, got {}", self.loop_lr_mult);
        }
        if !self.wd.is_finite() || self.wd < 0.0 {
            bail!("wd must be finite >= 0, got {}", self.wd);
        }
        if !self.max_grad_norm.is_finite() || self.max_grad_norm <= 0.0 {
            bail!("max_grad_norm must be finite > 0, got {}", self.max_grad_norm);
        }
        for (name, v) in [
            ("p1_weight", self.p1_weight),
            ("p2_weight", self.p2_weight),
            ("p3_weight", self.p3_weight),
        ] {
            if !v.is_finite() || v < 0.0 {
                bail!("{name} must be finite >= 0, got {v}");
            }
        }
        if self.p1_weight + self.p2_weight + self.p3_weight <= 0.0 {
            bail!("sum of pass weights (p1 + p2 + p3) must be > 0");
        }
        if self.passes_max >= 3 && self.p2_weight + self.p3_weight <= 0.0 {
            bail!("p2_weight + p3_weight must be > 0 when passes_max >= 3");
        }
        if self.passes_max == 2 && self.p1_weight > 1.0 {
            bail!("p1_weight ({}) must be <= 1.0 when passes_max == 2", self.p1_weight);
        }
        if self.passes_max == 0 || self.passes_max > 6 {
            bail!("passes_max must be in 1..=6, got {}", self.passes_max);
        }
        if self.grad_accum == 0 || self.epochs == 0 {
            bail!("grad_accum ({}) and epochs ({}) must be >= 1", self.grad_accum, self.epochs);
        }
        Ok(())
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Rung0SitCheckpoint {
    pub step: u64,
    pub rows_seen: usize,
    pub eval: Rung0EvalReport,
    pub gate_stats: Vec<LayerGateStats>,
    pub sidecar_path: String,
    pub adapters_path: Option<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Rung0SitSummary {
    pub total_steps: u64,
    pub best_step: u64,
    pub best_nll_p3: f64,
    pub best_ppl_p3: f64,
    pub checkpoints: Vec<Rung0SitCheckpoint>,
}

fn loss_seed(lp_student: &[f64], teacher_lp: Option<&[f32]>, scale: f64) -> (Vec<f64>, f64) {
    let n = lp_student.len().max(1) as f64;
    if let Some(tlp) = teacher_lp {
        let len = lp_student.len().min(tlp.len());
        let mut seed = vec![0.0f64; lp_student.len()];
        let mut loss = 0.0f64;
        for i in 0..len {
            let adv = clamped_advantage(tlp[i], lp_student[i] as f32) as f64;
            loss += -adv * lp_student[i] / (len.max(1) as f64);
            seed[i] = -scale * adv / (len.max(1) as f64);
        }
        (seed, loss)
    } else {
        let loss = -lp_student.iter().sum::<f64>() / n;
        (vec![-scale / n; lp_student.len()], loss)
    }
}

fn read_f32_vec<D: Device + 'static>(tape: &Tape<D>, ts: &[Tensor]) -> Result<Vec<Vec<f32>>> {
    ts.iter()
        .map(|t| {
            Ok(tape
                .read(t)
                .map_err(|e| anyhow!("{e}"))?
                .into_iter()
                .map(|v| v as f32)
                .collect())
        })
        .collect()
}

fn write_f32_vec<D: Device + 'static>(tape: &mut Tape<D>, ts: &[Tensor], vals: &[Vec<f32>]) -> Result<()> {
    for (t, v) in ts.iter().zip(vals) {
        let f64s: Vec<f64> = v.iter().map(|&x| x as f64).collect();
        tape.dev.upload(t, &f64s).map_err(|e| anyhow!("{e}"))?;
    }
    Ok(())
}

/// Run bounded pure-Rust Rung-0 healing sit with `10x` LR on `LoopCtrls` and `1x` LR on
/// `AttnOutputLora` + optional `WideExpertBranch`, saving periodic checkpoints and tracking best val PPL.
#[allow(clippy::too_many_arguments)]
pub fn run_rung0_sit<D: Device + 'static>(
    body: &GptOssBody,
    ctrls: &LoopCtrls,
    lora: Option<&AttnOutputLora>,
    wide: Option<&WideExpertBranch>,
    tape: &mut Tape<D>,
    train_rows: &[Rung0Row],
    val_rows: &[Rung0Row],
    tok: Option<&Tokenizer>,
    out_dir: &Path,
    cfg: &Rung0SitConfig,
) -> Result<Rung0SitSummary> {
    cfg.validate()?;
    if train_rows.is_empty() || val_rows.is_empty() {
        bail!("train_rows and val_rows must both be non-empty");
    }
    fs::create_dir_all(out_dir).with_context(|| format!("mkdir {}", out_dir.display()))?;

    // Parameter groups: Group 1 = LoopCtrls (10x LR), Group 2 = AttnOutputLora + WideExpertBranch (1x LR)
    let (ctrl_ts, query_ts) = ctrls.param_groups();
    let mut loop_params: Vec<Tensor> = Vec::with_capacity(ctrl_ts.len() + query_ts.len());
    loop_params.extend(ctrl_ts);
    loop_params.extend(query_ts);

    let mut base_params: Vec<Tensor> = Vec::new();
    if let Some(la) = lora {
        base_params.extend(la.params());
    }
    if let Some(wb) = wide {
        base_params.extend(wb.params());
    }

    let loop_sizes: Vec<usize> = loop_params.iter().map(|t| t.numel()).collect();
    let base_sizes: Vec<usize> = base_params.iter().map(|t| t.numel()).collect();
    let mut opt_loop = AdamW::with_weight_decay(&loop_sizes, cfg.wd);
    let mut opt_base = AdamW::with_weight_decay(&base_sizes, cfg.wd);

    let total_rows = train_rows.len() * cfg.epochs;
    let auto_steps = total_rows.div_ceil(cfg.grad_accum) as u64;
    let total_steps = if cfg.total_steps > 0 { cfg.total_steps } else { auto_steps.max(1) };
    let lr_loop_peak = cfg.lr_base * cfg.loop_lr_mult;

    let save_ckpt = |step: u64, rows_seen: usize, tape: &mut Tape<D>| -> Result<Rung0SitCheckpoint> {
        let ck_dir = out_dir.join(format!("ckpt-step-{step:05}"));
        fs::create_dir_all(&ck_dir)?;
        let sidecar = ck_dir.join(format!("loop-gated-{}-{}.gguf", cfg.loop_start, cfg.loop_end));
        ctrls
            .export_sidecar(tape, &sidecar, &body.cfg.arch, cfg.passes_max as u32, None, None)
            .map_err(|e| anyhow!("{e}"))?;
        let adapters_path = if lora.is_some() || wide.is_some() {
            let ap = ck_dir.join("adapters.safetensors");
            save_adapters_safetensors(tape, lora, wide, &ap)?;
            Some(ap.display().to_string())
        } else {
            None
        };
        let eval = eval_rung0_board(
            body,
            tape,
            val_rows,
            tok,
            &cfg.effort,
            cfg.max_seq,
            cfg.loop_start,
            cfg.loop_end,
            cfg.passes_max,
            cfg.lean_head_chunk,
            Some(ctrls),
            lora,
            wide,
            None,
            0,
            false,
        )?;
        let gate_stats = ctrls.stats(tape).map_err(|e| anyhow!("{e}"))?;
        let rec = Rung0SitCheckpoint {
            step,
            rows_seen,
            eval,
            gate_stats,
            sidecar_path: sidecar.display().to_string(),
            adapters_path,
        };
        fs::write(ck_dir.join("checkpoint.json"), serde_json::to_string_pretty(&rec).unwrap())?;
        Ok(rec)
    };

    // 1. Save(0) closed-init identity check
    let ck0 = save_ckpt(0, 0, tape)?;
    if ck0.eval.passes.len() >= 2 {
        let n1 = ck0.eval.passes[0].mean_nll;
        for pr in &ck0.eval.passes[1..] {
            if (pr.mean_nll - n1).abs() > 1e-4 {
                bail!(
                    "REFUSED save(0): closed-init pass {} nll ({:.6}) != pass 1 ({:.6})",
                    pr.pass,
                    pr.mean_nll,
                    n1
                );
            }
        }
    }
    let last_nll = |ck: &Rung0SitCheckpoint| -> f64 {
        ck.eval.passes.last().map(|p| p.mean_nll).unwrap_or(f64::INFINITY)
    };
    let copy_to_best = |ck: &Rung0SitCheckpoint| -> Result<()> {
        let best_dir = out_dir.join("best");
        fs::create_dir_all(&best_dir)?;
        let dst_sc = best_dir.join(format!("loop-gated-{}-{}.gguf", cfg.loop_start, cfg.loop_end));
        fs::copy(&ck.sidecar_path, &dst_sc)?;
        if let Some(ap) = ck.adapters_path.as_ref() {
            fs::copy(ap, best_dir.join("adapters.safetensors"))?;
        }
        Ok(())
    };
    // Seed `best/` with step-0 checkpoint so reloading `best_step == 0` restores exact initial weights
    copy_to_best(&ck0)?;
    let mut best_step = 0u64;
    let mut best_nll = last_nll(&ck0);
    let mut checkpoints = vec![ck0];

    let mut log_f = File::options()
        .create(true)
        .append(true)
        .open(out_dir.join("train.jsonl"))?;

    let mut acc_loop: Vec<Vec<f32>> = loop_sizes.iter().map(|&n| vec![0.0f32; n]).collect();
    let mut acc_base: Vec<Vec<f32>> = base_sizes.iter().map(|&n| vec![0.0f32; n]).collect();
    let mut in_accum = 0usize;
    let mut opt_step = 0u64;
    let mut rows_seen = 0usize;

    let pass_weights = |n_passes: usize, has_base: bool| -> Vec<f64> {
        match n_passes {
            1 => vec![1.0],
            2 => {
                if has_base {
                    vec![cfg.p1_weight, 1.0 - cfg.p1_weight]
                } else {
                    vec![0.0, 1.0]
                }
            }
            3 => {
                if has_base {
                    let s = cfg.p1_weight + cfg.p2_weight + cfg.p3_weight;
                    vec![cfg.p1_weight / s, cfg.p2_weight / s, cfg.p3_weight / s]
                } else {
                    let s = cfg.p2_weight + cfg.p3_weight;
                    vec![0.0, cfg.p2_weight / s, cfg.p3_weight / s]
                }
            }
            k => {
                let mut w = vec![0.0; k];
                if has_base {
                    w[0] = 0.2;
                    for item in w.iter_mut().skip(1) {
                        *item = 0.8 / ((k - 1) as f64);
                    }
                } else {
                    for item in w.iter_mut().skip(1) {
                        *item = 1.0 / ((k - 1) as f64);
                    }
                }
                w
            }
        }
    };
    let pw = pass_weights(cfg.passes_max, !base_params.is_empty());

    'outer: for _ep in 0..cfg.epochs {
        for r in train_rows {
            if opt_step >= total_steps {
                break 'outer;
            }
            if !r.weight.is_finite() || r.weight <= 0.0 {
                rows_seen += 1;
                continue;
            }
            let (full, lo) = r.resolve_ids(tok, &cfg.effort, cfg.max_seq)?;
            let tgt = &full[lo..];
            let fins = forward_full_adapted(
                body,
                tape,
                &full,
                cfg.loop_start,
                cfg.loop_end,
                cfg.passes_max,
                Some(ctrls),
                lora,
                wide,
                cfg.checkpoint_layers,
                true,
            )?;

            let mut row_loss = 0.0f64;
            let mut combined: Option<Tensor> = None;
            for (idx, (_p, h_norm)) in fins.iter().enumerate() {
                let w = pw[idx] * (r.weight as f64);
                if w <= 0.0 {
                    continue;
                }
                let lp = body
                    .turn_logprobs(tape, h_norm, lo, tgt, cfg.lean_head_chunk)
                    .map_err(|e| anyhow!("{e}"))?;
                let lp_vals = tape.read(&lp).map_err(|e| anyhow!("{e}"))?;
                let (seed, l_val) = loss_seed(&lp_vals, r.teacher_lp.as_deref(), w / (cfg.grad_accum as f64));
                row_loss += w * l_val;
                // Weight each pass logprob vector directly via elementwise multiply with its seed
                // so a single `tape.backward` accumulates gradients across all active passes.
                let seed_t = tape
                    .input(&uniq_name("lp_seed"), &[lp_vals.len()], DType::F32, &seed)
                    .map_err(|e| anyhow!("{e}"))?;
                let term = tape.op(Op::Mul, &[&lp, &seed_t]).map_err(|e| anyhow!("{e}"))?;
                combined = Some(match combined {
                    None => term,
                    Some(prev) => tape.op(Op::Add, &[&prev, &term]).map_err(|e| anyhow!("{e}"))?,
                });
            }

            if let Some(obj) = combined {
                let ones = vec![1.0f64; obj.numel()];
                tape.backward(&obj, Some(&ones)).map_err(|e| anyhow!("{e}"))?;
                for (acc, t) in acc_loop.iter_mut().zip(&loop_params) {
                    if let Some(g) = tape.grad(t) {
                        let gv = tape.read(&g).map_err(|e| anyhow!("{e}"))?;
                        for (a, &v) in acc.iter_mut().zip(&gv) {
                            *a += v as f32;
                        }
                    }
                }
                for (acc, t) in acc_base.iter_mut().zip(&base_params) {
                    if let Some(g) = tape.grad(t) {
                        let gv = tape.read(&g).map_err(|e| anyhow!("{e}"))?;
                        for (a, &v) in acc.iter_mut().zip(&gv) {
                            *a += v as f32;
                        }
                    }
                }
            }
            tape.end_step().map_err(|e| anyhow!("{e}"))?;

            rows_seen += 1;
            in_accum += 1;

            if in_accum >= cfg.grad_accum || (rows_seen == total_rows && in_accum > 0) {
                let all_finite = acc_loop.iter().flat_map(|v| v.iter()).all(|x| x.is_finite())
                    && acc_base.iter().flat_map(|v| v.iter()).all(|x| x.is_finite());
                if !all_finite {
                    eprintln!(
                        "small-rung0-sit: WARNING non-finite gradient detected at rows_seen={rows_seen}; skipping optimizer step to protect AdamW moments"
                    );
                    writeln!(
                        log_f,
                        "{}",
                        serde_json::json!({
                            "step": opt_step,
                            "rows_seen": rows_seen,
                            "skipped_non_finite_grad": true,
                        })
                    )?;
                    for g in &mut acc_loop {
                        g.fill(0.0);
                    }
                    for g in &mut acc_base {
                        g.fill(0.0);
                    }
                    in_accum = 0;
                    continue;
                }
                opt_step += 1;
                let gnorm_loop = {
                    let mut gs: Vec<&mut [f32]> = acc_loop.iter_mut().map(|v| v.as_mut_slice()).collect();
                    clip_grad_norm(&mut gs, cfg.max_grad_norm)
                };
                let gnorm_base = if !base_params.is_empty() {
                    let mut gs: Vec<&mut [f32]> = acc_base.iter_mut().map(|v| v.as_mut_slice()).collect();
                    clip_grad_norm(&mut gs, cfg.max_grad_norm)
                } else {
                    0.0
                };
                let lr_l = lr_at(opt_step, lr_loop_peak, cfg.warmup_steps, total_steps);
                let lr_b = lr_at(opt_step, cfg.lr_base, cfg.warmup_steps, total_steps);

                let mut w_loop = read_f32_vec(tape, &loop_params)?;
                {
                    let mut ps: Vec<&mut [f32]> = w_loop.iter_mut().map(|v| v.as_mut_slice()).collect();
                    let gs: Vec<&[f32]> = acc_loop.iter().map(|v| v.as_slice()).collect();
                    opt_loop.step(&mut ps, &gs, lr_l);
                }
                write_f32_vec(tape, &loop_params, &w_loop)?;

                if !base_params.is_empty() {
                    let mut w_base = read_f32_vec(tape, &base_params)?;
                    {
                        let mut ps: Vec<&mut [f32]> = w_base.iter_mut().map(|v| v.as_mut_slice()).collect();
                        let gs: Vec<&[f32]> = acc_base.iter().map(|v| v.as_slice()).collect();
                        opt_base.step(&mut ps, &gs, lr_b);
                    }
                    write_f32_vec(tape, &base_params, &w_base)?;
                }

                for g in &mut acc_loop {
                    g.fill(0.0);
                }
                for g in &mut acc_base {
                    g.fill(0.0);
                }
                in_accum = 0;

                writeln!(
                    log_f,
                    "{}",
                    serde_json::json!({
                        "step": opt_step,
                        "rows_seen": rows_seen,
                        "row_loss": row_loss,
                        "lr_loop": lr_l,
                        "lr_base": lr_b,
                        "gnorm_loop": gnorm_loop,
                        "gnorm_base": gnorm_base,
                    })
                )?;

                let should_eval = (cfg.eval_every_steps > 0 && opt_step % cfg.eval_every_steps == 0)
                    || opt_step == total_steps
                    || rows_seen == total_rows;
                if should_eval {
                    let ck = save_ckpt(opt_step, rows_seen, tape)?;
                    let nll_cur = last_nll(&ck);
                    if nll_cur < best_nll {
                        best_nll = nll_cur;
                        best_step = opt_step;
                        copy_to_best(&ck)?;
                    }
                    checkpoints.push(ck);
                }
            }
        }
    }

    // Reload best checkpoint whenever `best_step < opt_step` (including `best_step == 0`)
    if best_step < opt_step {
        let best_dir = out_dir.join("best");
        let sc = best_dir.join(format!("loop-gated-{}-{}.gguf", cfg.loop_start, cfg.loop_end));
        if sc.is_file() {
            ctrls.load_from_sidecar(tape, &sc).map_err(|e| anyhow!("{e}"))?;
        }
        let ap = best_dir.join("adapters.safetensors");
        if ap.is_file() && (lora.is_some() || wide.is_some()) {
            load_adapters_safetensors(tape, lora, wide, &ap)?;
        }
    }

    let summary = Rung0SitSummary {
        total_steps: opt_step,
        best_step,
        best_nll_p3: best_nll,
        best_ppl_p3: best_nll.exp(),
        checkpoints,
    };
    fs::write(
        out_dir.join("sit-summary.json"),
        serde_json::to_string_pretty(&summary).unwrap(),
    )?;
    Ok(summary)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cpu::CpuDevice;
    use crate::gpt_oss::body::synthetic_tiny;

    #[test]
    fn kv_cache_decode_matches_full_forward_bit_exact_k1_and_k3() {
        let cfg = GptOssConfig {
            n_layers: 6,
            ..GptOssConfig::tiny()
        };
        let mut tape = Tape::new(CpuDevice::<f32>::new());
        let body = synthetic_tiny(&cfg, 0, cfg.n_layers, &mut tape, 303).unwrap();
        let ctrls = LoopCtrls::init_closed(&mut tape, 2, 4, 8, cfg.hidden, 77).unwrap();

        // Open gain & forget non-trivially so pass 2 and pass 3 genuinely diverge from pass 1!
        for il in 2..4 {
            let lc = &ctrls.layers[&il];
            for c in 0..4 {
                let g: Vec<f64> = (0..lc.gain[c].numel()).map(|i| ((i as f64) * 0.17).sin() * 0.2).collect();
                let f: Vec<f64> = (0..lc.forget[c].numel()).map(|i| ((i as f64) * 0.23).cos() * 0.15).collect();
                tape.dev.upload(&lc.gain[c], &g).unwrap();
                tape.dev.upload(&lc.forget[c], &f).unwrap();
            }
            let q: Vec<f64> = (0..lc.query.numel()).map(|i| ((i as f64) * 0.11).sin() * 0.3).collect();
            tape.dev.upload(&lc.query, &q).unwrap();
        }

        let ids = vec![3u32, 17, 5, 29, 11, 42, 7, 19];
        for (passes, tag) in [(1usize, "K=1"), (3usize, "K=3-open-loop")] {
            // Full forward in one shot
            let fins = forward_full_adapted(&body, &mut tape, &ids, 2, 4, passes, Some(&ctrls), None, None, false, false).unwrap();
            let h_full_all = tape.read(&fins[0].1).unwrap();
            let h_full_last = h_full_all[(ids.len() - 1) * cfg.hidden..].to_vec();
            tape.end_step().unwrap();

            // Incremental KV cache: prefill first 5 tokens, then decode 1 token at a time
            let mut kv = LoopKvCache::new(&cfg, 2, 4, passes);
            let _ = step_kv_last_hidden(&body, &mut tape, &ids[..5], &mut kv, Some(&ctrls), None, None).unwrap();
            let mut h_kv_last = Vec::new();
            for &tok in &ids[5..] {
                h_kv_last = step_kv_last_hidden(&body, &mut tape, &[tok], &mut kv, Some(&ctrls), None, None).unwrap();
            }
            let max_d = h_full_last
                .iter()
                .zip(&h_kv_last)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f64, f64::max);
            assert!(
                max_d < 1e-5,
                "KV cache {tag} diverged from full forward: max_d={max_d}"
            );
        }
    }

    #[test]
    fn rung0_sit_10x_loop_lr_lowers_loss_and_saves_checkpoints() {
        let cfg = GptOssConfig {
            n_layers: 6,
            ..GptOssConfig::tiny()
        };
        let mut tape = Tape::new(CpuDevice::<f32>::new());
        let body = synthetic_tiny(&cfg, 0, cfg.n_layers, &mut tape, 505).unwrap();
        let ctrls = LoopCtrls::init_closed(&mut tape, 2, 4, 8, cfg.hidden, 88).unwrap();
        let lora = AttnOutputLora::init_zero(&mut tape, &[2, 3, 4, 5], cfg.hidden, cfg.n_heads * cfg.head_dim, 4, 8.0, 19).unwrap();

        let mk_row = |id: &str, ids: Vec<u32>| Rung0Row {
            id: id.to_string(),
            category: "rust".to_string(),
            prompt: String::new(),
            reasoning: None,
            reference_solution: None,
            prompt_ids: ids[..4].to_vec(),
            turn_ids: ids[4..].to_vec(),
            ids: Vec::new(),
            lo: 0,
            teacher_lp: None,
            weight: 1.0,
        };
        let train = vec![
            mk_row("t0", vec![1, 2, 3, 4, 5, 6, 7, 8]),
            mk_row("t1", vec![2, 3, 4, 5, 6, 7, 8, 9]),
            mk_row("t2", vec![1, 2, 3, 4, 5, 6, 7, 8]),
            mk_row("t3", vec![2, 3, 4, 5, 6, 7, 8, 9]),
        ];
        let val = vec![mk_row("v0", vec![1, 2, 3, 4, 5, 6, 7, 8])];

        let tmp = tempfile::tempdir().unwrap();
        let scfg = Rung0SitConfig {
            loop_start: 2,
            loop_end: 4,
            passes_max: 3,
            gate_rank: 8,
            lr_base: 5e-4,
            loop_lr_mult: 10.0,
            wd: 0.0,
            grad_accum: 2,
            warmup_steps: 1,
            total_steps: 4,
            epochs: 2,
            max_grad_norm: 1.0,
            max_seq: 32,
            p1_weight: 0.2,
            p2_weight: 0.3,
            p3_weight: 0.5,
            lean_head_chunk: 4,
            eval_every_steps: 2,
            effort: "low".to_string(),
            checkpoint_layers: true,
        };
        let summary = run_rung0_sit(&body, &ctrls, Some(&lora), None, &mut tape, &train, &val, None, tmp.path(), &scfg).unwrap();
        assert_eq!(summary.total_steps, 4);
        assert!(summary.checkpoints.len() >= 2);
        let nll0 = summary.checkpoints[0].eval.passes[2].mean_nll;
        assert!(
            summary.best_nll_p3 < nll0,
            "healing sit must lower pass-3 NLL (start={nll0:.4}, best={:.4})",
            summary.best_nll_p3
        );
        // Verify loop gates genuinely opened
        let last_gates = &summary.checkpoints.last().unwrap().gate_stats;
        let max_g: f64 = last_gates.iter().map(|g| g.gain_max.max(g.forget_max)).fold(0.0, f64::max);
        assert!(max_g > 1e-4, "LoopCtrls gates must open under 10x LR (max_g={max_g})");
    }

    #[test]
    fn checkpointed_adapted_forward_matches_uncheckpointed_outputs_and_grads() {
        // HIGH-1 regression: gradient checkpointing MUST remain active and exact with LoopCtrls + AttnOutputLora + WideExpertBranch
        let cfg = GptOssConfig {
            n_layers: 4,
            ..GptOssConfig::tiny()
        };
        let mut tape = Tape::new(CpuDevice::<f32>::new());
        let body = synthetic_tiny(&cfg, 0, cfg.n_layers, &mut tape, 707).unwrap();
        let ctrls = LoopCtrls::init_closed(&mut tape, 1, 3, 8, cfg.hidden, 71).unwrap();
        let lora = AttnOutputLora::init_zero(&mut tape, &[0, 1, 2, 3], cfg.hidden, cfg.n_heads * cfg.head_dim, 4, 8.0, 72).unwrap();
        let wide = WideExpertBranch::init_zero(&mut tape, &[1, 2], cfg.n_experts, cfg.hidden, 32, 73).unwrap();

        // Give non-zero initial weights to lora.b, wide.w_down, and ctrl gain/forget so grads flow everywhere
        for il in 0..4 {
            let bv: Vec<f64> = (0..lora.layers[&il].b.numel()).map(|i| ((i as f64) * 0.13).sin() * 0.05).collect();
            tape.dev.upload(&lora.layers[&il].b, &bv).unwrap();
        }
        for il in 1..3 {
            for e in 0..cfg.n_experts {
                let dv: Vec<f64> = (0..wide.layers[&il].w_down[e].numel()).map(|i| ((i as f64) * 0.19).cos() * 0.05).collect();
                tape.dev.upload(&wide.layers[&il].w_down[e], &dv).unwrap();
            }
            for c in 0..4 {
                let gv: Vec<f64> = (0..ctrls.layers[&il].gain[c].numel()).map(|i| ((i as f64) * 0.11).sin() * 0.05).collect();
                tape.dev.upload(&ctrls.layers[&il].gain[c], &gv).unwrap();
            }
        }

        let ids = vec![2u32, 5, 8, 11, 14, 17];
        let mut run = |ckpt: bool| -> (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>) {
            let fins = forward_full_adapted(&body, &mut tape, &ids, 1, 3, 2, Some(&ctrls), Some(&lora), Some(&wide), ckpt, false).unwrap();
            let lp = body.turn_logprobs(&mut tape, &fins[0].1, 3, &ids[3..], 4).unwrap();
            let lp_v = tape.read(&lp).unwrap();
            let seed = vec![-1.0 / 3.0; 3];
            tape.backward(&lp, Some(&seed)).unwrap();
            let dg_ctrl = tape.read(&tape.grad(&ctrls.layers[&1].gain[0]).unwrap()).unwrap();
            let dg_lora = tape.read(&tape.grad(&lora.layers[&1].b).unwrap()).unwrap();
            let dg_wide = tape.read(&tape.grad(&wide.layers[&1].w_down[0]).unwrap()).unwrap();
            tape.end_step().unwrap();
            (lp_v, dg_ctrl, dg_lora, dg_wide)
        };

        let (lp_no, dc_no, dl_no, dw_no) = run(false);
        let (lp_ck, dc_ck, dl_ck, dw_ck) = run(true);
        for (tag, a, b) in [
            ("logprobs", lp_no, lp_ck),
            ("d_ctrl_gain", dc_no, dc_ck),
            ("d_lora_b", dl_no, dl_ck),
            ("d_wide_down", dw_no, dw_ck),
        ] {
            let max_d = a.iter().zip(&b).map(|(x, y)| (x - y).abs()).fold(0.0f64, f64::max);
            assert!(max_d < 1e-5, "checkpointed vs uncheckpointed {tag} diverged: max_d={max_d}");
        }
    }

    #[test]
    fn kv_cache_swa_boundary_exact_past_window_k1_and_k3() {
        // LOW-5 regression: ids.len() = 10 > swa_window = 4, prefill 5 + decode 5 tokens
        let cfg = GptOssConfig {
            n_layers: 6,
            swa_window: 4,
            ..GptOssConfig::tiny()
        };
        let mut tape = Tape::new(CpuDevice::<f32>::new());
        let body = synthetic_tiny(&cfg, 0, cfg.n_layers, &mut tape, 808).unwrap();
        let ctrls = LoopCtrls::init_closed(&mut tape, 2, 4, 8, cfg.hidden, 81).unwrap();
        for il in 2..4 {
            let lc = &ctrls.layers[&il];
            for c in 0..4 {
                let g: Vec<f64> = (0..lc.gain[c].numel()).map(|i| ((i as f64) * 0.13).sin() * 0.2).collect();
                let f: Vec<f64> = (0..lc.forget[c].numel()).map(|i| ((i as f64) * 0.29).cos() * 0.15).collect();
                tape.dev.upload(&lc.gain[c], &g).unwrap();
                tape.dev.upload(&lc.forget[c], &f).unwrap();
            }
        }
        let ids = vec![1u32, 4, 9, 16, 25, 36, 49, 2, 7, 13];
        for passes in [1usize, 3usize] {
            let fins = forward_full_adapted(&body, &mut tape, &ids, 2, 4, passes, Some(&ctrls), None, None, false, false).unwrap();
            let h_all = tape.read(&fins[0].1).unwrap();
            let h_full = h_all[(ids.len() - 1) * cfg.hidden..].to_vec();
            tape.end_step().unwrap();

            let mut kv = LoopKvCache::new(&cfg, 2, 4, passes);
            let _ = step_kv_last_hidden(&body, &mut tape, &ids[..5], &mut kv, Some(&ctrls), None, None).unwrap();
            let mut h_kv = Vec::new();
            for &tok in &ids[5..] {
                h_kv = step_kv_last_hidden(&body, &mut tape, &[tok], &mut kv, Some(&ctrls), None, None).unwrap();
            }
            let max_d = h_full.iter().zip(&h_kv).map(|(a, b)| (a - b).abs()).fold(0.0f64, f64::max);
            assert!(max_d < 1e-5, "SWA boundary KV-cache (K={passes}) diverged: max_d={max_d}");
        }
    }

    #[test]
    fn sit_config_validation_refuses_bad_weights_and_grad_norm() {
        let mut bad = Rung0SitConfig::default();
        bad.max_grad_norm = 0.0;
        assert!(bad.validate().is_err());
        bad.max_grad_norm = f64::NAN;
        assert!(bad.validate().is_err());

        let mut bad_w = Rung0SitConfig::default();
        bad_w.p1_weight = -0.1;
        assert!(bad_w.validate().is_err());
        bad_w.p1_weight = 0.0;
        bad_w.p2_weight = 0.0;
        bad_w.p3_weight = 0.0;
        assert!(bad_w.validate().is_err());
    }

    #[test]
    fn preflight_memory_guard_enforces_host_ram_and_gtt_floors() {
        let gib = 1u64 << 30;
        let uma_idle = GttRead {
            card: "card0".to_string(),
            used: 1 * gib,
            total: 124 * gib,
        };
        let uma_busy = GttRead {
            card: "card0".to_string(),
            used: 96 * gib,
            total: 124 * gib,
        };
        let uma_vram = VramRead {
            card: "card0".to_string(),
            used: 1 * gib,
            total: 1 * gib,
        };
        let discrete_gtt_64g = GttRead {
            card: "card0".to_string(),
            used: 0,
            total: 32 * gib, // 50% of 64 GiB host RAM -> must NOT be misclassified as UMA!
        };
        let discrete_vram_32g = VramRead {
            card: "card0".to_string(),
            used: 1 * gib,
            total: 32 * gib,
        };
        let discrete_vram_busy = VramRead {
            card: "card0".to_string(),
            used: 20 * gib,
            total: 32 * gib,
        };

        // 1. Idle 128 GB UMA host passes cleanly (110 GiB avail >= 34 + 8, 123 GiB GTT >= 34 + 4)
        let ok = preflight_memory_guard_with(
            "eval",
            22,
            12,
            true,
            0.0,
            Some(110 * gib),
            Some(124 * gib),
            Some(&uma_idle),
            Some(&uma_vram),
        )
        .unwrap();
        assert!(ok.is_uma);
        assert_eq!(ok.required_host_gib, 34.0);

        // 2. Busy UMA host (96/124 GiB GTT used -> 28 GiB free) refused loudly before allocation
        let err_gtt = preflight_memory_guard_with(
            "eval",
            22,
            12,
            true,
            0.0,
            Some(60 * gib),
            Some(124 * gib),
            Some(&uma_busy),
            Some(&uma_vram),
        )
        .unwrap_err();
        assert!(err_gtt.to_string().contains("GTT guard"), "got: {err_gtt}");

        // 3. Busy UMA host with low MemAvailable refused by host-RAM guard
        let err_ram = preflight_memory_guard_with(
            "eval",
            22,
            12,
            true,
            0.0,
            Some(23 * gib),
            Some(124 * gib),
            Some(&uma_idle),
            Some(&uma_vram),
        )
        .unwrap_err();
        assert!(err_ram.to_string().contains("host-RAM guard"), "got: {err_ram}");

        // 4. HIGH-1 regression: 64 GiB host + 32 GiB discrete VRAM (gtt=32 GiB) MUST classify is_uma=false and PASS
        let ok_disc64 = preflight_memory_guard_with(
            "eval",
            20,
            6,
            true,
            0.0,
            Some(21 * gib),
            Some(64 * gib),
            Some(&discrete_gtt_64g),
            Some(&discrete_vram_32g),
        )
        .unwrap();
        assert!(!ok_disc64.is_uma, "discrete 32 GiB VRAM card must not be classified as UMA");
        assert_eq!(ok_disc64.required_host_gib, PREFLIGHT_DISCRETE_STAGING_GIB);

        // 5. Discrete card with insufficient VRAM (12 GiB free < 26 GiB arena) refused by VRAM guard
        let err_vram = preflight_memory_guard_with(
            "eval",
            20,
            6,
            true,
            0.0,
            Some(48 * gib),
            Some(64 * gib),
            Some(&discrete_gtt_64g),
            Some(&discrete_vram_busy),
        )
        .unwrap_err();
        assert!(err_vram.to_string().contains("VRAM guard"), "got: {err_vram}");

        // 6. Discrete card host-RAM scaling:
        //    - When dedicated VRAM sysfs is unavailable (`None`) on a 128 GiB server, full 8.0 GiB margin holds
        let err_disc_ram_srv_novram = preflight_memory_guard_with(
            "eval",
            20,
            6,
            true,
            0.0,
            Some(10 * gib),
            Some(128 * gib),
            Some(&discrete_gtt_64g),
            None,
        )
        .unwrap_err();
        assert!(err_disc_ram_srv_novram.to_string().contains("host-RAM guard"), "got: {err_disc_ram_srv_novram}");
        assert!(err_disc_ram_srv_novram.to_string().contains("8.00 GiB margin"), "got: {err_disc_ram_srv_novram}");

        //    - When ample dedicated discrete VRAM is confirmed (`vram_free >= arena + 1.0 GiB`):
        //      tensors live in discrete VRAM so host margin caps at min(2.0 GiB, 20% * MemTotal):
        //      - Small staging (cpu_est=0 -> 4.0 GiB + 2.0 GiB = 6.0 GiB) refused at 5.5 GiB
        let avail_5_5 = (5.5 * (gib as f64)) as u64;
        let err_disc_small28 = preflight_memory_guard_with(
            "eval",
            20,
            6,
            true,
            0.0,
            Some(avail_5_5),
            Some(28 * gib),
            Some(&discrete_gtt_64g),
            Some(&discrete_vram_32g),
        )
        .unwrap_err();
        assert!(err_disc_small28.to_string().contains("host-RAM guard"), "got: {err_disc_small28}");
        assert!(err_disc_small28.to_string().contains("2.00 GiB margin"), "got: {err_disc_small28}");

        //      - Nano sit on 28 GiB workstation with 31.8 GiB free discrete VRAM (cpu_est=2.0 -> floor=4.0 GiB):
        //        PASSES at 5.7 GiB MemAvailable, REFUSED at 3.5 GiB MemAvailable, REFUSED if VRAM < arena!
        let discrete_vram_31_8 = VramRead {
            card: "card1".into(),
            used: (0.2 * (gib as f64)) as u64,
            total: 32 * gib,
        };
        let avail_5_7 = (5.7 * (gib as f64)) as u64;
        let ok_disc_nano28 = preflight_memory_guard_with(
            "nano-choice-sit",
            8,
            6,
            true,
            2.0,
            Some(avail_5_7),
            Some(28 * gib),
            Some(&discrete_gtt_64g),
            Some(&discrete_vram_31_8),
        )
        .unwrap();
        assert!(!ok_disc_nano28.is_uma);
        assert_eq!(ok_disc_nano28.required_host_gib, 2.0);

        let avail_3_5 = (3.5 * (gib as f64)) as u64;
        let err_disc_nano28 = preflight_memory_guard_with(
            "nano-choice-sit",
            8,
            6,
            true,
            2.0,
            Some(avail_3_5),
            Some(28 * gib),
            Some(&discrete_gtt_64g),
            Some(&discrete_vram_31_8),
        )
        .unwrap_err();
        assert!(err_disc_nano28.to_string().contains("host-RAM guard"), "got: {err_disc_nano28}");
        assert!(err_disc_nano28.to_string().contains("2.00 GiB margin"), "got: {err_disc_nano28}");

        //      - Dual-GPU sysfs preference: card0 (512 MiB iGPU) + card1 (32 GiB discrete) -> picks card1!
        let fake_drm = tempfile::tempdir().unwrap();
        let c0 = fake_drm.path().join("card0/device");
        let c1 = fake_drm.path().join("card1/device");
        fs::create_dir_all(&c0).unwrap();
        fs::create_dir_all(&c1).unwrap();
        fs::write(c0.join("mem_info_gtt_used"), "0\n").unwrap();
        fs::write(c0.join("mem_info_gtt_total"), format!("{}\n", 14 * gib)).unwrap();
        fs::write(c0.join("mem_info_vram_used"), "0\n").unwrap();
        fs::write(c0.join("mem_info_vram_total"), format!("{}\n", 512 * (1u64 << 20))).unwrap();
        fs::write(c1.join("mem_info_gtt_used"), "0\n").unwrap();
        fs::write(c1.join("mem_info_gtt_total"), format!("{}\n", 14 * gib)).unwrap();
        fs::write(c1.join("mem_info_vram_used"), format!("{}\n", 200 * (1u64 << 20))).unwrap();
        fs::write(c1.join("mem_info_vram_total"), format!("{}\n", 32 * gib)).unwrap();
        let (pref_gtt, pref_vram) = read_preferred_drm_mem_at(fake_drm.path());
        assert_eq!(pref_gtt.as_ref().unwrap().card, "card1");
        assert_eq!(pref_vram.as_ref().unwrap().card, "card1");
        assert_eq!(pref_vram.as_ref().unwrap().total, 32 * gib);

        // 7. MEDIUM-2 regression: tiny CPU smoke run (cpu_est=0.01 GiB) passes on 16 GiB VM despite default persist=28
        let ok_cpu_tiny = preflight_memory_guard_with("eval", 28, 16, false, 0.01, Some(12 * gib), Some(16 * gib), None, None).unwrap();
        assert!(!ok_cpu_tiny.is_vk);
        assert!(preflight_memory_guard_with("eval", 28, 16, false, 18.0, Some(20 * gib), Some(28 * gib), None, None).is_err());
        assert!(preflight_memory_guard_with("eval", 28, 16, false, 18.0, None, None, None, None).is_ok());

        // 8. Zero-double-buffer `Tape::leaf_f32` parity AND wrong-length error cleanup (LOW-4)
        let mut tape = Tape::new(CpuDevice::<f32>::new());
        let src: Vec<f32> = vec![-1.5, 0.0, 0.25, 3.125, -42.5, 1e-6];
        let src_f64: Vec<f64> = src.iter().map(|&v| v as f64).collect();
        let t_f32 = tape.leaf_f32("w_f32", &[2, 3], &src, crate::core::Life::Persistent, false).unwrap();
        let t_f64 = tape.leaf("w_f64", &[2, 3], DType::F32, &src_f64, crate::core::Life::Persistent, false).unwrap();
        assert_eq!(tape.read(&t_f32).unwrap(), tape.read(&t_f64).unwrap());

        // Wrong-length leaf_f32 must release the claimed name and free the allocated buffer cleanly
        let before_bytes = tape.dev.arena().live_bytes();
        assert!(tape.leaf_f32("w_bad", &[2, 3], &[1.0f32, 2.0], crate::core::Life::Step, false).is_err());
        assert_eq!(tape.dev.arena().live_bytes(), before_bytes, "failed leaf_f32 leaked device bytes");
        // Reusing the same name after failure succeeds (proving `names` was cleaned up)
        let ok_reuse = tape.leaf_f32("w_bad", &[2, 3], &src, crate::core::Life::Step, false).unwrap();
        assert_eq!(tape.read(&ok_reuse).unwrap(), tape.read(&t_f64).unwrap());
    }

    #[test]
    fn kv_cache_drope_log_scaling_and_chunked_swa_bit_exact_k1_and_k3() {
        // Test BOTH Stage-2A Long-Context arms (Arm A: DroPE NoPE + log_scaling; Arm B: Decoupled RoPE + log_scaling)
        // AND configurable SWA windows (4 and 8) across K=1 and K=3 with both single-prefill+decode and chunked prefill!
        let ids = vec![1u32, 4, 9, 16, 25, 36, 49, 2, 7, 13, 21, 5]; // T = 12 > swa_window & log_scaling_n_floor
        for &(label, swa_w, nope_full, n_floor, alpha) in &[
            ("arm_a_drope_swa4", 4usize, true, 4usize, 0.25f64),
            ("arm_b_decoupled_swa4", 4usize, false, 4usize, 0.25f64),
            ("arm_a_drope_swa8", 8usize, true, 6usize, 0.20f64),
        ] {
            let cfg = GptOssConfig::tiny().with_long_context(swa_w, nope_full, n_floor, alpha);
            let mut tape = Tape::new(CpuDevice::<f32>::new());
            let body = synthetic_tiny(&cfg, 0, cfg.n_layers, &mut tape, 909).unwrap();
            let ctrls = LoopCtrls::init_closed(&mut tape, 2, 4, 8, cfg.hidden, 91).unwrap();
            for il in 2..4 {
                let lc = &ctrls.layers[&il];
                for c in 0..4 {
                    let g: Vec<f64> = (0..lc.gain[c].numel()).map(|i| ((i as f64) * 0.17).sin() * 0.2).collect();
                    let f: Vec<f64> = (0..lc.forget[c].numel()).map(|i| ((i as f64) * 0.23).cos() * 0.15).collect();
                    tape.dev.upload(&lc.gain[c], &g).unwrap();
                    tape.dev.upload(&lc.forget[c], &f).unwrap();
                }
            }

            for passes in [1usize, 3usize] {
                let fins = forward_full_adapted(&body, &mut tape, &ids, 2, 4, passes, Some(&ctrls), None, None, false, false).unwrap();
                let h_all = tape.read(&fins[0].1).unwrap();
                let h_full = h_all[(ids.len() - 1) * cfg.hidden..].to_vec();
                tape.end_step().unwrap();

                // Path 1: prefill 5 + single-token decode 7 (crossing n_floor and swa_window)
                let mut kv1 = LoopKvCache::new(&cfg, 2, 4, passes);
                let _ = step_kv_last_hidden(&body, &mut tape, &ids[..5], &mut kv1, Some(&ctrls), None, None).unwrap();
                let mut h_kv1 = Vec::new();
                for &tok in &ids[5..] {
                    h_kv1 = step_kv_last_hidden(&body, &mut tape, &[tok], &mut kv1, Some(&ctrls), None, None).unwrap();
                }
                let max_d1 = h_full.iter().zip(&h_kv1).map(|(a, b)| (a - b).abs()).fold(0.0f64, f64::max);
                assert!(max_d1 < 1e-5, "{label} K={passes} prefill+decode diverged: max_d={max_d1}");

                // Path 2: chunked prefill (4 + 4) + single-token decode 4 (exercises SWA k_start > 0 when q_len > 1!)
                let mut kv2 = LoopKvCache::new(&cfg, 2, 4, passes);
                let _ = step_kv_last_hidden(&body, &mut tape, &ids[..4], &mut kv2, Some(&ctrls), None, None).unwrap();
                let _ = step_kv_last_hidden(&body, &mut tape, &ids[4..8], &mut kv2, Some(&ctrls), None, None).unwrap();
                let mut h_kv2 = Vec::new();
                for &tok in &ids[8..] {
                    h_kv2 = step_kv_last_hidden(&body, &mut tape, &[tok], &mut kv2, Some(&ctrls), None, None).unwrap();
                }
                let max_d2 = h_full.iter().zip(&h_kv2).map(|(a, b)| (a - b).abs()).fold(0.0f64, f64::max);
                assert!(max_d2 < 1e-5, "{label} K={passes} chunked-prefill+decode diverged: max_d={max_d2}");
            }
        }
    }
}
