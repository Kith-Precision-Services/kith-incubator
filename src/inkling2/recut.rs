//! Ragged and looped Inkling-2 GGUF engine (`IQ2_XXS`/`IQ2_S`/`MXFP4` experts) on `Tape<D>` (CPU & Apple Metal).
//!
//! Designed for quantized MoE Inkling-2 models (48-layer non-looped or 24-layer 3-pass `inkling2_loop`, ragged
//! experts per layer, `attn_res` block size 6, SWA-1024 + global dynamic sconv, relative position bias, per-token
//! attention sinks, `SiTU(4, 25)` MoE, `softcap=30` unpadded `LeanHead`):
//! - **Layer-by-layer parity** (`forward_layerwise`): loads 1 layer at a time (`~4 GB` peak RAM) to verify exact
//!   top-K logits/logprobs against a reference serve before sitting a single step.
//! - **Layer-outer boundary cache** (`build_boundary_cache`): runs `0..start` (`L0..L35`) loading 1 layer at a time
//!   over all rows (`~4 GB` peak RAM) and saves exact `(h, blocks[0..start/block_size])` per row on disk.
//! - **Tail-resident LoRA sit** (`run_lora_sit`): loads `[start..n_layers)` + head (`~31 GB` for `L36..L47` + head),
//!   trains attention LoRA (`q,k,v,o`, `r64`, `a32`, `B=0`) with checkpointed per-layer backward, grad accumulation,
//!   AdamW + warmup + cosine decay, save(0) identity gate, and Annul GGUF sidecar export (`blk.{L}.attn_*.weight.lora_{a,b}`).

use std::cell::{Cell, RefCell};
use std::collections::{BTreeMap, HashMap};
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::rc::Rc;
use std::sync::atomic::{AtomicU64, Ordering};

use rand_chacha::rand_core::{Rng, SeedableRng};
use rand_chacha::ChaCha20Rng;
use serde::{Deserialize, Serialize};

use crate::lora::gguf::{self, TypedTensor, Value, TYPE_F32, TYPE_IQ2_S, TYPE_IQ2_XXS, TYPE_MXFP4};
use crate::core::{DType, Device, Life, MaskKind, Op, Result as CoreResult, Tape, Tensor};
use crate::gpt_oss::load::GgufPack;
use crate::gpt_oss::sit::SitRow;
use crate::loss::opd::clamped_advantage;
use crate::round::adamw::{clip_grad_norm, lr_at, AdamW};

pub const LOOP_CTRL_SITES: [&str; 4] = ["q", "k", "v", "ffn"];

/// Parsed Inkling-2 GGUF architecture configuration (supports ragged expert counts per layer).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RecutConfig {
    pub arch: String,
    pub n_layers: usize,
    pub hidden: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    pub d_rel: usize,
    pub rel_extent: usize,
    pub swa_window: usize,
    pub attn_res_block_size: usize,
    pub conv_k: usize,
    pub vocab_padded: usize,
    pub vocab_unpadded: usize,
    pub top_k: usize,
    pub moe_inter: usize,
    pub rms_eps: f64,
    pub qk_clip: f64,
    pub rel_clip: f64,
    pub log_scale_floor: usize,
    pub log_scale_alpha: f64,
    pub expert_weights_scale: f64,
    pub situ_beta: f64,
    pub situ_linear_beta: f64,
    pub final_logit_softcap: f64,
    pub is_swa: Vec<bool>,
    pub n_experts: Vec<usize>,
    /// Optional native loop parameters (`inkling2_loop`, e.g. Vellum `6..18 x 3`, rank `64`).
    /// For non-looped Inkling-2 Small (`recut`), `loop_count == 1` and `loop_start == loop_end == 0`.
    #[serde(default)]
    pub loop_start: usize,
    #[serde(default)]
    pub loop_end: usize,
    #[serde(default = "default_loop_count")]
    pub loop_count: usize,
    #[serde(default)]
    pub loop_gate_rank: usize,
}

fn default_loop_count() -> usize {
    1
}

fn kv_u32(info: &gguf::Info, key: &str) -> Result<usize, String> {
    match info.get(key) {
        Some(Value::U32(v)) => Ok(*v as usize),
        Some(Value::U64(v)) => Ok(*v as usize),
        _ => Err(format!("GGUF missing u32 key {key}")),
    }
}

fn kv_f32(info: &gguf::Info, key: &str, default: Option<f64>) -> Result<f64, String> {
    match info.get(key) {
        Some(Value::F32(v)) => Ok(*v as f64),
        _ => default.ok_or_else(|| format!("GGUF missing f32 key {key}")),
    }
}

impl RecutConfig {
    /// Parse `RecutConfig` directly from a GGUF file (inspecting both KV metadata and per-layer tensor shapes).
    pub fn from_gguf_path(path: &Path) -> Result<Self, String> {
        let f = File::open(path).map_err(|e| format!("open {}: {e}", path.display()))?;
        let map = unsafe { memmap2::Mmap::map(&f) }.map_err(|e| format!("mmap {}: {e}", path.display()))?;
        let info = gguf::decode_any(&map).map_err(|e| format!("decode {}: {e}", path.display()))?;
        Self::from_info(&info)
    }

    pub fn from_info(info: &gguf::Info) -> Result<Self, String> {
        let arch = info.get_str("general.architecture").unwrap_or("inkling2").to_string();
        let p = |suffix: &str| format!("{arch}.{suffix}");
        let n_layers = kv_u32(info, &p("block_count"))?;
        let hidden = kv_u32(info, &p("embedding_length"))?;
        let head_dim = kv_u32(info, &p("attention.key_length")).unwrap_or(128);
        let n_heads = kv_u32(info, &p("attention.head_count")).or_else(|_| {
            let t = info.tensor("blk.0.attn_q_clip.weight").ok_or_else(|| "missing blk.0.attn_q_clip.weight".to_string())?;
            t.ne.get(1).copied().map(|v| v as usize).ok_or_else(|| "bad blk.0.attn_q_clip.weight shape".to_string())
        })?;
        let n_kv_heads = kv_u32(info, &p("attention.head_count_kv")).or_else(|_| -> Result<usize, String> {
            let t = info.tensor("blk.0.attn_k.weight").ok_or_else(|| "missing blk.0.attn_k.weight".to_string())?;
            let cols = t.ne.get(1).copied().ok_or_else(|| "bad blk.0.attn_k.weight shape".to_string())? as usize;
            Ok(cols / head_dim)
        })?;
        let d_rel = kv_u32(info, &p("attention.relative_length"))?;
        let rel_extent = kv_u32(info, &p("attention.relative_extent"))?;
        let swa_window = kv_u32(info, &p("attention.sliding_window"))?;
        let attn_res_block_size = kv_u32(info, &p("attn_res.block_size"))?;
        let conv_k = kv_u32(info, &p("shortconv.l_cache"))?;
        let vocab_padded = kv_u32(info, &p("vocab_size"))?;
        let vocab_unpadded = kv_u32(info, &p("vocab_size_unpadded")).unwrap_or(vocab_padded);
        let top_k = kv_u32(info, &p("expert_used_count"))?;
        let moe_inter = kv_u32(info, &p("expert_feed_forward_length"))?;
        let rms_eps = kv_f32(info, &p("attention.layer_norm_rms_epsilon"), Some(1e-6))?;
        let qk_clip = kv_f32(info, &p("attention.qk_clip"), None)?;
        let rel_clip = kv_f32(info, &p("attention.relative_clip"), None)?;
        let log_scale_floor = kv_u32(info, &p("attention.log_scale_floor"))?;
        let log_scale_alpha = kv_f32(info, &p("attention.log_scale_alpha"), Some(0.1))?;
        let expert_weights_scale = kv_f32(info, &p("expert_weights_scale"), Some(1.0))?;
        let situ_beta = kv_f32(info, &p("activation.situ_beta"), Some(4.0))?;
        let situ_linear_beta = kv_f32(info, &p("activation.situ_linear_beta"), Some(25.0))?;
        let final_logit_softcap = kv_f32(info, &p("final_logit_softcapping"), Some(0.0))?;

        let mut is_swa = Vec::with_capacity(n_layers);
        let mut n_experts = Vec::with_capacity(n_layers);
        for il in 0..n_layers {
            let swa = info.tensor(&format!("blk.{il}.attn_norm.weight")).is_some();
            is_swa.push(swa);
            let rt = info
                .tensor(&format!("blk.{il}.ffn_gate_inp.weight"))
                .ok_or_else(|| format!("missing blk.{il}.ffn_gate_inp.weight"))?;
            let e_l = rt.ne.get(1).copied().ok_or_else(|| format!("bad shape on blk.{il}.ffn_gate_inp.weight"))? as usize;
            n_experts.push(e_l);
        }

        let loop_start = kv_u32(info, &p("loop.start")).unwrap_or(0);
        let loop_end = kv_u32(info, &p("loop.end")).unwrap_or(0);
        let loop_count = kv_u32(info, &p("loop.count")).unwrap_or(1);
        let loop_gate_rank = kv_u32(info, &p("loop.gate_rank")).unwrap_or(0);

        Ok(RecutConfig {
            arch,
            n_layers,
            hidden,
            n_heads,
            n_kv_heads,
            head_dim,
            d_rel,
            rel_extent,
            swa_window,
            attn_res_block_size,
            conv_k,
            vocab_padded,
            vocab_unpadded,
            top_k,
            moe_inter,
            rms_eps,
            qk_clip,
            rel_clip,
            log_scale_floor,
            log_scale_alpha,
            expert_weights_scale,
            situ_beta,
            situ_linear_beta,
            final_logit_softcap,
            is_swa,
            n_experts,
            loop_start,
            loop_end,
            loop_count,
            loop_gate_rank,
        })
    }

    pub fn is_looped(&self) -> bool {
        self.loop_count > 1 && self.loop_end > self.loop_start && self.loop_end <= self.n_layers
    }

    /// Canonical visit schedule `(layer, pass)` (`pass == 0` outside loop, `1..=loop_count` inside).
    pub fn visits(&self) -> Vec<(usize, usize)> {
        if !self.is_looped() {
            return (0..self.n_layers).map(|il| (il, 0)).collect();
        }
        let mut v = Vec::with_capacity(
            self.loop_start + (self.loop_end - self.loop_start) * self.loop_count + (self.n_layers - self.loop_end),
        );
        for il in 0..self.loop_start {
            v.push((il, 0));
        }
        for pass in 1..=self.loop_count {
            for il in self.loop_start..self.loop_end {
                v.push((il, pass));
            }
        }
        for il in self.loop_end..self.n_layers {
            v.push((il, 0));
        }
        v
    }

    /// Visits starting from boundary layer `start` (must not start strictly inside a looped block).
    pub fn visits_from(&self, start: usize) -> Result<Vec<(usize, usize)>, String> {
        if start > self.n_layers {
            return Err(format!("start {start} > n_layers {}", self.n_layers));
        }
        if self.is_looped() && start > self.loop_start && start < self.loop_end {
            return Err(format!(
                "boundary start {start} falls inside looped block {}..{}; use start <= {} or >= {}",
                self.loop_start, self.loop_end, self.loop_start, self.loop_end
            ));
        }
        if !self.is_looped() {
            return Ok((start..self.n_layers).map(|il| (il, 0)).collect());
        }
        let mut v = Vec::new();
        if start <= self.loop_start {
            for il in start..self.loop_start {
                v.push((il, 0));
            }
            for pass in 1..=self.loop_count {
                for il in self.loop_start..self.loop_end {
                    v.push((il, pass));
                }
            }
            for il in self.loop_end..self.n_layers {
                v.push((il, 0));
            }
        } else {
            for il in start..self.n_layers {
                v.push((il, 0));
            }
        }
        Ok(v)
    }

    /// Visits strictly before boundary layer `start` (for `build_boundary_cache`).
    pub fn visits_before(&self, start: usize) -> Result<Vec<(usize, usize)>, String> {
        let tail = self.visits_from(start)?;
        let all = self.visits();
        Ok(all[..all.len() - tail.len()].to_vec())
    }

    pub fn rel_extent_of(&self, il: usize) -> usize {
        if self.is_swa[il] { self.swa_window } else { self.rel_extent }
    }

    /// Number of `attn_res` block states already accumulated BEFORE entering layer `il`.
    pub fn blocks_before(&self, il: usize) -> usize {
        if il == 0 {
            0
        } else {
            ((il - 1) / self.attn_res_block_size) + 1
        }
    }
}

/// Expert storage: packed quantized IQ2_XXS/IQ2_S, packed MXFP4 (Vellum), or F32 (synthetic unit tests).
#[derive(Clone)]
pub enum ExpertWeights {
    Iq2 { gate_up: Tensor, down: Tensor },
    Mxfp4 { gate_up: Tensor, down: Tensor },
    F32 { gate_up: Tensor, down: Tensor },
}

/// Native frozen loop-controller weights on one looped layer (`blk.{il}.loop_*` in `inkling2_loop`).
#[derive(Clone)]
pub struct LoopCtrlWeights {
    /// `[4, H]` message-mixing query for sites `q, k, v, ffn`
    pub msg_query: Tensor,
    /// `[R, 2H]` bottleneck down-projection per site
    pub down: [Tensor; 4],
    /// `[H, R]` forget gate projection per site
    pub forget: [Tensor; 4],
    /// `[H, R]` gain gate projection per site
    pub gain: [Tensor; 4],
}

/// Zero-initialized trainable deltas on one looped layer's native loop controllers (`save(0) == bare`).
#[derive(Clone)]
pub struct LoopCtrlDeltaLayer {
    pub layer: usize,
    pub d_msg_query: Tensor,
    pub d_forget: [Tensor; 4],
    pub d_gain: [Tensor; 4],
}

/// Collection of zero-initialized trainable native loop-controller deltas across `[lo..hi)`.
#[derive(Clone)]
pub struct LoopCtrlDeltas {
    pub layers: BTreeMap<usize, LoopCtrlDeltaLayer>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct LoopDeltaStats {
    pub layer: usize,
    pub query_rms: f64,
    pub forget_rms: f64,
    pub forget_max: f64,
    pub gain_rms: f64,
    pub gain_max: f64,
}

impl LoopCtrlDeltas {
    pub fn empty() -> Self {
        Self { layers: BTreeMap::new() }
    }

    pub fn is_empty(&self) -> bool {
        self.layers.is_empty()
    }

    pub fn init_zero<D: Device + 'static>(tape: &mut Tape<D>, cfg: &RecutConfig, lo: usize, hi: usize) -> CoreResult<Self> {
        let mut layers = BTreeMap::new();
        if !cfg.is_looped() || cfg.loop_gate_rank == 0 || lo >= hi {
            return Ok(Self { layers });
        }
        let h = cfg.hidden;
        let r = cfg.loop_gate_rank;
        let z_q = vec![0.0f64; 4 * h];
        let z_g = vec![0.0f64; h * r];
        for il in lo.max(cfg.loop_start)..hi.min(cfg.loop_end) {
            let d_msg_query = tape.leaf(&format!("blk.{il}.loop_msg_query.weight.delta"), &[4, h], DType::F32, &z_q, Life::Persistent, true)?;
            let mut df = Vec::with_capacity(4);
            let mut dg = Vec::with_capacity(4);
            for &site in &LOOP_CTRL_SITES {
                df.push(tape.leaf(&format!("blk.{il}.loop_{site}_ctrl_forget.weight.delta"), &[h, r], DType::F32, &z_g, Life::Persistent, true)?);
                dg.push(tape.leaf(&format!("blk.{il}.loop_{site}_ctrl_gain.weight.delta"), &[h, r], DType::F32, &z_g, Life::Persistent, true)?);
            }
            layers.insert(
                il,
                LoopCtrlDeltaLayer {
                    layer: il,
                    d_msg_query,
                    d_forget: df.try_into().ok().unwrap(),
                    d_gain: dg.try_into().ok().unwrap(),
                },
            );
        }
        Ok(Self { layers })
    }

    pub fn layer(&self, il: usize) -> Option<&LoopCtrlDeltaLayer> {
        self.layers.get(&il)
    }

    pub fn param_tensors(&self) -> Vec<Tensor> {
        let mut out = Vec::with_capacity(self.layers.len() * 9);
        for l in self.layers.values() {
            out.push(l.d_msg_query.clone());
            for c in 0..4 {
                out.push(l.d_forget[c].clone());
                out.push(l.d_gain[c].clone());
            }
        }
        out
    }

    pub fn stats<D: Device + 'static>(&self, tape: &Tape<D>) -> Result<Vec<LoopDeltaStats>, String> {
        let rms_max = |vs: &[f64]| -> (f64, f64) {
            if vs.is_empty() {
                return (0.0, 0.0);
            }
            let ss: f64 = vs.iter().map(|v| v * v).sum();
            let mx: f64 = vs.iter().map(|v| v.abs()).fold(0.0, f64::max);
            ((ss / vs.len() as f64).sqrt(), mx)
        };
        let mut out = Vec::with_capacity(self.layers.len());
        for (&il, l) in &self.layers {
            let qv = tape.read(&l.d_msg_query).map_err(|e| e.to_string())?;
            let (q_rms, _) = rms_max(&qv);
            let mut fv = Vec::new();
            let mut gv = Vec::new();
            for c in 0..4 {
                fv.extend(tape.read(&l.d_forget[c]).map_err(|e| e.to_string())?);
                gv.extend(tape.read(&l.d_gain[c]).map_err(|e| e.to_string())?);
            }
            let (f_rms, f_max) = rms_max(&fv);
            let (g_rms, g_max) = rms_max(&gv);
            out.push(LoopDeltaStats {
                layer: il,
                query_rms: q_rms,
                forget_rms: f_rms,
                forget_max: f_max,
                gain_rms: g_rms,
                gain_max: g_max,
            });
        }
        Ok(out)
    }

    /// Export trained loop-controller deltas as a clean F32 GGUF v3 sidecar for exact F32 baking.
    pub fn export_gguf<D: Device + 'static>(&self, tape: &Tape<D>, arch: &str, path: &Path) -> Result<String, String> {
        let kv = vec![
            ("general.type".to_string(), Value::Str("adapter".into())),
            ("general.architecture".to_string(), Value::Str(arch.into())),
            ("adapter.type".to_string(), Value::Str("loop_ctrl_delta".into())),
        ];
        let mut tensors = Vec::with_capacity(self.layers.len() * 9);
        for (&il, l) in &self.layers {
            let qv: Vec<f32> = tape.read(&l.d_msg_query).map_err(|e| e.to_string())?.into_iter().map(|v| v as f32).collect();
            tensors.push(
                TypedTensor::from_shape(format!("blk.{il}.loop_msg_query.weight.delta"), &l.d_msg_query.shape, TYPE_F32, qv)
                    .map_err(|e| e.to_string())?,
            );
            for (c, &site) in LOOP_CTRL_SITES.iter().enumerate() {
                let fv: Vec<f32> = tape.read(&l.d_forget[c]).map_err(|e| e.to_string())?.into_iter().map(|v| v as f32).collect();
                let gv: Vec<f32> = tape.read(&l.d_gain[c]).map_err(|e| e.to_string())?.into_iter().map(|v| v as f32).collect();
                tensors.push(
                    TypedTensor::from_shape(format!("blk.{il}.loop_{site}_ctrl_forget.weight.delta"), &l.d_forget[c].shape, TYPE_F32, fv)
                        .map_err(|e| e.to_string())?,
                );
                tensors.push(
                    TypedTensor::from_shape(format!("blk.{il}.loop_{site}_ctrl_gain.weight.delta"), &l.d_gain[c].shape, TYPE_F32, gv)
                        .map_err(|e| e.to_string())?,
                );
            }
        }
        let bytes = gguf::encode_typed(&kv, &tensors);
        gguf::write_file_atomic(path, &bytes).map_err(|e| e.to_string())
    }
}

/// Zero-initialized trainable F32 delta on `output.weight` rows `[start..end)` (`save(0) == bare`).
/// Keeps all pretrained vocabulary rows outside `[start..end)` 100% frozen.
#[derive(Clone)]
pub struct SpecialHeadDelta {
    pub start: usize,
    pub end: usize,
    pub d_model: usize,
    /// `[end - start, d_model]` F32 leaf on `Tape<D>` (`None` when disabled / `start >= end`).
    pub delta: Option<Tensor>,
}

impl SpecialHeadDelta {
    pub fn empty() -> Self {
        Self { start: 0, end: 0, d_model: 0, delta: None }
    }

    pub fn is_empty(&self) -> bool {
        self.delta.is_none()
    }

    pub fn n_special(&self) -> usize {
        self.end.saturating_sub(self.start)
    }

    pub fn init_zero<D: Device + 'static>(
        tape: &mut Tape<D>,
        cfg: &RecutConfig,
        start: usize,
        end: usize,
    ) -> Result<Self, String> {
        if start >= end {
            return Ok(Self::empty());
        }
        if end > cfg.vocab_unpadded {
            return Err(format!(
                "special_head range {start}..{end} exceeds vocab_unpadded {}",
                cfg.vocab_unpadded
            ));
        }
        let n_special = end - start;
        let d_model = cfg.hidden;
        let zeros = vec![0.0f64; n_special * d_model];
        let delta = tape
            .leaf(gguf::SPECIAL_HEAD_TENSOR_NAME, &[n_special, d_model], DType::F32, &zeros, Life::Persistent, true)
            .map_err(|e| e.to_string())?;
        Ok(Self { start, end, d_model, delta: Some(delta) })
    }

    pub fn param_tensors(&self) -> Vec<Tensor> {
        match &self.delta {
            Some(t) => vec![t.clone()],
            None => Vec::new(),
        }
    }

    /// Return `(rms, max_abs)` of the special-head delta values (`(0.0, 0.0)` when disabled).
    pub fn stats<D: Device + 'static>(&self, tape: &Tape<D>) -> Result<(f64, f64), String> {
        let Some(t) = self.delta.as_ref() else {
            return Ok((0.0, 0.0));
        };
        let vs = tape.read(t).map_err(|e| e.to_string())?;
        if vs.is_empty() {
            return Ok((0.0, 0.0));
        }
        let ss: f64 = vs.iter().map(|v| v * v).sum();
        let mx: f64 = vs.iter().map(|v| v.abs()).fold(0.0, f64::max);
        Ok(((ss / vs.len() as f64).sqrt(), mx))
    }

    /// Export trained special-head deltas as an F32 GGUF v3 sidecar (`kps.special_head.{start,end}` +
    /// `output.weight.special_delta` with GGUF `ne = [d_model, n_special]`).
    pub fn export_gguf<D: Device + 'static>(&self, tape: &Tape<D>, arch: &str, path: &Path) -> Result<String, String> {
        let Some(t) = self.delta.as_ref() else {
            return Err("cannot export empty SpecialHeadDelta".into());
        };
        let n_special = self.n_special();
        let vals: Vec<f32> = tape
            .read(t)
            .map_err(|e| e.to_string())?
            .into_iter()
            .map(|v| v as f32)
            .collect();
        let kv = vec![
            ("general.type".to_string(), Value::Str("adapter".into())),
            ("general.architecture".to_string(), Value::Str(arch.into())),
            ("adapter.type".to_string(), Value::Str("special_head_delta".into())),
            (gguf::SPECIAL_HEAD_KV_START.to_string(), Value::U32(self.start as u32)),
            (gguf::SPECIAL_HEAD_KV_END.to_string(), Value::U32(self.end as u32)),
        ];
        let tensor = TypedTensor::from_shape(
            gguf::SPECIAL_HEAD_TENSOR_NAME,
            &[n_special, self.d_model],
            TYPE_F32,
            vals,
        )
        .map_err(|e| e.to_string())?;
        let bytes = gguf::encode_typed(&kv, &[tensor]);
        gguf::write_file_atomic(path, &bytes).map_err(|e| e.to_string())
    }
}

#[derive(Clone)]
pub enum LayerInNorm {
    Swa(Tensor),
    Global { q: Tensor, k: Tensor, v: Tensor },
}

#[derive(Clone)]
pub struct RecutLayer {
    pub il: usize,
    pub is_swa: bool,
    pub n_experts: usize,
    pub in_norm: LayerInNorm,
    pub attn_res_query: Option<Tensor>,
    pub wq: Tensor,
    pub wk: Tensor,
    pub wv: Tensor,
    pub wo: Tensor,
    pub wgate: Tensor,
    pub wrel: Tensor,
    pub wsink: Tensor,
    pub q_clip: Tensor,
    pub rel_clip: Tensor,
    /// `[rel_extent_of(il), d_rel]`
    pub rel_bias: Tensor,
    /// `[n_kv_heads * head_dim, conv_k]` oldest-first
    pub k_conv: Tensor,
    pub v_conv: Tensor,
    /// Only on global layers: `[n_kv_heads * conv_k, hidden]`
    pub k_conv_proj: Option<Tensor>,
    pub v_conv_proj: Option<Tensor>,
    /// `[hidden, conv_k]` oldest-first
    pub attn_post_conv: Tensor,
    pub ffn_post_conv: Tensor,
    pub ffn_res_query: Tensor,
    pub ffn_norm: Tensor,
    /// `[n_experts, hidden]`
    pub router: Tensor,
    /// Optional `[n_experts]` on CPU for exact routing bias
    pub router_bias: Vec<f64>,
    pub experts: ExpertWeights,
    /// Native loop-controller weights (populated iff `cfg.is_looped()` and `il in loop_start..loop_end`).
    pub loop_ctrl: Option<LoopCtrlWeights>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum LoraProj {
    Q,
    K,
    V,
    O,
    Rel,
    Gate,
    Sink,
}

impl LoraProj {
    pub const ALL_SOLOSPEC: [LoraProj; 7] = [
        LoraProj::Q,
        LoraProj::K,
        LoraProj::V,
        LoraProj::O,
        LoraProj::Rel,
        LoraProj::Gate,
        LoraProj::Sink,
    ];

    pub fn stem(self) -> &'static str {
        match self {
            LoraProj::Q => "attn_q",
            LoraProj::K => "attn_k",
            LoraProj::V => "attn_v",
            LoraProj::O => "attn_output",
            LoraProj::Rel => "attn_rel",
            LoraProj::Gate => "attn_gate",
            LoraProj::Sink => "attn_sink_proj",
        }
    }

    pub fn parse_list(s: &str) -> Result<Vec<LoraProj>, String> {
        let trimmed = s.trim().to_ascii_lowercase();
        if matches!(trimmed.as_str(), "solospec" | "all" | "attn_all") {
            return Ok(LoraProj::ALL_SOLOSPEC.to_vec());
        }
        if trimmed == "attn" {
            return Ok(vec![LoraProj::Q, LoraProj::K, LoraProj::V, LoraProj::O]);
        }
        let mut out = Vec::new();
        for tok in s.split(',').map(|x| x.trim().to_ascii_lowercase()).filter(|x| !x.is_empty()) {
            let p = match tok.as_str() {
                "q" | "q_proj" | "wq_du" | "attn_q" => LoraProj::Q,
                "k" | "k_proj" | "wk_dv" | "attn_k" => LoraProj::K,
                "v" | "v_proj" | "wv_dv" | "attn_v" => LoraProj::V,
                "o" | "o_proj" | "wo_ud" | "attn_output" => LoraProj::O,
                "r" | "rel" | "r_proj" | "wr_du" | "attn_rel" => LoraProj::Rel,
                "gate" | "gate_proj" | "gate_attn" | "attn_gate" => LoraProj::Gate,
                "sink" | "sink_proj" | "attn_sink_proj" => LoraProj::Sink,
                other => return Err(format!("unknown LoRA target {other:?} (want q,k,v,o,r,gate,sink)")),
            };
            if !out.contains(&p) {
                out.push(p);
            }
        }
        if out.is_empty() {
            return Err("empty LoRA targets".into());
        }
        Ok(out)
    }
}

/// One LoRA site (`y += scale * ((x @ A^T) @ B^T)`), `A: [r, in]`, `B: [out, r]`.
#[derive(Clone)]
pub struct LoraSite {
    pub layer: usize,
    pub proj: LoraProj,
    pub rank: usize,
    pub alpha: f64,
    pub a: Tensor,
    pub b: Tensor,
}

impl LoraSite {
    pub fn scale(&self) -> f64 {
        self.alpha / (self.rank as f64)
    }
}

/// Per-layer router calibration state (`d_router` trainable residual + live aux-loss-free `router_bias`).
#[derive(Clone)]
pub struct RouterCalibLayer {
    pub layer: usize,
    pub d_router: Tensor,
    pub router_bias: Vec<f64>,
}

/// Trainable router calibration across Inkling-2 layers (`d_router = 0` at step 0 -> bit-identical).
#[derive(Clone, Default)]
pub struct RouterCalib {
    pub layers: BTreeMap<usize, RouterCalibLayer>,
}

/// Per-layer expert selection counts collected during forward passes for aux-loss-free bias calibration.
#[derive(Clone, Debug, Default)]
pub struct RouterLoadStats {
    pub counts: BTreeMap<usize, Vec<u64>>,
    pub tokens: BTreeMap<usize, u64>,
}

impl RouterLoadStats {
    pub fn record(&mut self, il: usize, n_experts: usize, add: &[u64], toks: u64) {
        let entry = self.counts.entry(il).or_insert_with(|| vec![0u64; n_experts]);
        for (dst, &v) in entry.iter_mut().zip(add.iter()) {
            *dst += v;
        }
        *self.tokens.entry(il).or_insert(0) += toks;
    }

    pub fn clear(&mut self) {
        self.counts.clear();
        self.tokens.clear();
    }
}

impl RouterCalib {
    pub fn init_zero<D: Device + 'static>(
        tape: &mut Tape<D>,
        tail: &RecutTail,
        lo: usize,
        hi: usize,
        train_weights: bool,
    ) -> CoreResult<Self> {
        let h = tail.cfg.hidden;
        let mut layers = BTreeMap::new();
        for il in lo..hi {
            if let Some(lay) = tail.layers.get(&il) {
                let ne = lay.n_experts;
                let z = vec![0.0f32; ne * h];
                let d_router = tape.leaf_f32(
                    &format!("blk.{il}.router.delta"),
                    &[ne, h],
                    &z,
                    Life::Persistent,
                    train_weights,
                )?;
                layers.insert(
                    il,
                    RouterCalibLayer {
                        layer: il,
                        d_router,
                        router_bias: lay.router_bias.clone(),
                    },
                );
            }
        }
        Ok(Self { layers })
    }

    pub fn layer(&self, il: usize) -> Option<&RouterCalibLayer> {
        self.layers.get(&il)
    }

    pub fn param_tensors(&self) -> Vec<Tensor> {
        self.layers.values().map(|l| l.d_router.clone()).collect()
    }

    /// DeepSeek-V3 / Inkling-2 aux-loss-free load-balancing update on `router_bias`.
    /// Returns the number of layers updated.
    pub fn step_biases(&mut self, stats: &RouterLoadStats, top_k: usize, bias_lr: f64) -> usize {
        if !(bias_lr.is_finite() && bias_lr > 0.0) {
            return 0;
        }
        let mut updated = 0usize;
        for (&il, lay) in &mut self.layers {
            let Some(cnts) = stats.counts.get(&il) else { continue };
            let toks = stats.tokens.get(&il).copied().unwrap_or(0);
            let ne = lay.router_bias.len();
            if toks == 0 || ne == 0 || cnts.len() != ne {
                continue;
            }
            let c_bar = ((toks as f64) * (top_k as f64)) / (ne as f64);
            let denom = c_bar.max(1.0);
            for (b, &c) in lay.router_bias.iter_mut().zip(cnts.iter()) {
                let delta = ((c_bar - c as f64) / denom).clamp(-1.0, 1.0);
                let next = (*b + bias_lr * delta).clamp(-8.0, 8.0);
                if next.is_finite() {
                    *b = next;
                }
            }
            updated += 1;
        }
        updated
    }
}

/// Zero-initialized (`gu_b = 0`, `dn_b = 0`) grouped expert FFN LoRA across all `E` experts of one layer:
/// - `gu_a: [E, r, H]`, `gu_b: [E, 2*I, r]` (gate_up, contiguous `[0..I] = gate`, `[I..2*I] = up`)
/// - `dn_a: [E, r, I]`, `dn_b: [E, H, r]` (down)
#[derive(Clone)]
pub struct ExpertLoraLayer {
    pub layer: usize,
    pub n_experts: usize,
    pub rank: usize,
    pub alpha: f64,
    pub gu_a: Tensor,
    pub gu_b: Tensor,
    pub dn_a: Tensor,
    pub dn_b: Tensor,
}

impl ExpertLoraLayer {
    pub fn scale(&self) -> f64 {
        self.alpha / (self.rank as f64)
    }
}

/// Collection of trainable grouped expert FFN LoRA adapters across `[lo..hi)` (`save(0) == bare`).
#[derive(Clone, Default)]
pub struct ExpertLora {
    pub rank: usize,
    pub alpha: f64,
    pub layers: BTreeMap<usize, ExpertLoraLayer>,
}

impl ExpertLora {
    /// Initialize grouped expert LoRA with Kaiming-uniform `A` and exact zero `B` via `leaf_f32`.
    pub fn init_zero<D: Device + 'static>(
        tape: &mut Tape<D>,
        tail: &RecutTail,
        lo: usize,
        hi: usize,
        rank: usize,
        alpha: f64,
        seed: u64,
    ) -> CoreResult<Self> {
        if rank == 0 {
            return Err(crate::core::CoreError::Shape("ExpertLora rank must be >= 1".into()));
        }
        if !alpha.is_finite() || alpha <= 0.0 {
            return Err(crate::core::CoreError::Shape(format!(
                "ExpertLora alpha ({alpha}) must be finite and > 0"
            )));
        }
        let h = tail.cfg.hidden;
        let inter = tail.cfg.moe_inter;
        let mut rng = ChaCha20Rng::seed_from_u64(seed ^ 0x4558_504c_4f52_4131);
        let gu_bound = (1.0 / (h as f64)).sqrt();
        let dn_bound = (1.0 / (inter as f64)).sqrt();
        let mut layers = BTreeMap::new();
        for il in lo..hi {
            let Some(lay) = tail.layers.get(&il) else {
                continue;
            };
            let ne = lay.n_experts;
            let gu_a_vals: Vec<f32> = (0..ne * rank * h)
                .map(|_| {
                    let u = ((rng.next_u64() >> 11) as f64) / ((1u64 << 53) as f64);
                    ((u * 2.0 - 1.0) * gu_bound) as f32
                })
                .collect();
            let gu_b_vals = vec![0.0f32; ne * (2 * inter) * rank];
            let dn_a_vals: Vec<f32> = (0..ne * rank * inter)
                .map(|_| {
                    let u = ((rng.next_u64() >> 11) as f64) / ((1u64 << 53) as f64);
                    ((u * 2.0 - 1.0) * dn_bound) as f32
                })
                .collect();
            let dn_b_vals = vec![0.0f32; ne * h * rank];
            let gu_a = tape.leaf_f32(
                &format!("blk.{il}.expert_gate_up.lora_a"),
                &[ne, rank, h],
                &gu_a_vals,
                Life::Persistent,
                true,
            )?;
            let gu_b = tape.leaf_f32(
                &format!("blk.{il}.expert_gate_up.lora_b"),
                &[ne, 2 * inter, rank],
                &gu_b_vals,
                Life::Persistent,
                true,
            )?;
            let dn_a = tape.leaf_f32(
                &format!("blk.{il}.expert_down.lora_a"),
                &[ne, rank, inter],
                &dn_a_vals,
                Life::Persistent,
                true,
            )?;
            let dn_b = tape.leaf_f32(
                &format!("blk.{il}.expert_down.lora_b"),
                &[ne, h, rank],
                &dn_b_vals,
                Life::Persistent,
                true,
            )?;
            layers.insert(
                il,
                ExpertLoraLayer {
                    layer: il,
                    n_experts: ne,
                    rank,
                    alpha,
                    gu_a,
                    gu_b,
                    dn_a,
                    dn_b,
                },
            );
        }
        Ok(Self { rank, alpha, layers })
    }

    pub fn is_empty(&self) -> bool {
        self.layers.is_empty()
    }

    pub fn layer(&self, il: usize) -> Option<&ExpertLoraLayer> {
        self.layers.get(&il)
    }

    pub fn param_tensors(&self) -> Vec<Tensor> {
        let mut out = Vec::with_capacity(self.layers.len() * 4);
        for l in self.layers.values() {
            out.push(l.gu_a.clone());
            out.push(l.gu_b.clone());
            out.push(l.dn_a.clone());
            out.push(l.dn_b.clone());
        }
        out
    }
}

/// Collection of trainable LoRA sites across layers.
#[derive(Clone)]
pub struct RecutLora {
    pub rank: usize,
    pub alpha: f64,
    pub sites: Vec<LoraSite>,
}

impl RecutLora {
    /// Initialize LoRA sites with Kaiming-uniform `A` and exact zero `B` (save(0) == bare).
    pub fn init_zero<D: Device + 'static>(
        tape: &mut Tape<D>,
        cfg: &RecutConfig,
        lo: usize,
        hi: usize,
        projs: &[LoraProj],
        rank: usize,
        alpha: f64,
        seed: u64,
    ) -> CoreResult<Self> {
        let mut rng = ChaCha20Rng::seed_from_u64(seed);
        let mut sites = Vec::new();
        let (h, nh, nkv, hd) = (cfg.hidden, cfg.n_heads, cfg.n_kv_heads, cfg.head_dim);
        for il in lo..hi {
            for &proj in projs {
                let (out_d, in_d) = match proj {
                    LoraProj::Q => (nh * hd, h),
                    LoraProj::K | LoraProj::V => (nkv * hd, h),
                    LoraProj::O => (h, nh * hd),
                    LoraProj::Rel => (nh * cfg.d_rel, h),
                    LoraProj::Gate => (nh * hd, h),
                    LoraProj::Sink => (nh, h),
                };
                // Kaiming uniform bound for linear A: sqrt(1 / in_d)
                let bound = (1.0 / (in_d as f64)).sqrt();
                let a_vals: Vec<f64> = (0..rank * in_d)
                    .map(|_| {
                        let u = ((rng.next_u64() >> 11) as f64) / ((1u64 << 53) as f64);
                        (u * 2.0 - 1.0) * bound
                    })
                    .collect();
                let b_vals = vec![0.0f64; out_d * rank];
                let stem = format!("blk.{il}.{}.weight", proj.stem());
                let a = tape.leaf(&format!("{stem}.lora_a"), &[rank, in_d], DType::F32, &a_vals, Life::Persistent, true)?;
                let b = tape.leaf(&format!("{stem}.lora_b"), &[out_d, rank], DType::F32, &b_vals, Life::Persistent, true)?;
                sites.push(LoraSite { layer: il, proj, rank, alpha, a, b });
            }
        }
        Ok(RecutLora { rank, alpha, sites })
    }

    pub fn layer_sites(&self, il: usize) -> Vec<LoraSite> {
        self.sites.iter().filter(|s| s.layer == il).cloned().collect()
    }

    pub fn param_tensors(&self) -> Vec<Tensor> {
        let mut out = Vec::with_capacity(self.sites.len() * 2);
        for s in &self.sites {
            out.push(s.a.clone());
            out.push(s.b.clone());
        }
        out
    }

    /// Export LoRA weights as an Annul-native GGUF v3 adapter (`blk.{L}.attn_*.weight.lora_{a,b}`, F32).
    pub fn export_gguf<D: Device + 'static>(&self, tape: &Tape<D>, arch: &str, path: &Path) -> Result<String, String> {
        let kv = vec![
            ("general.type".to_string(), Value::Str("adapter".into())),
            ("general.architecture".to_string(), Value::Str(arch.into())),
            ("general.quantization_version".to_string(), Value::U32(2)),
            ("adapter.type".to_string(), Value::Str("lora".into())),
            ("adapter.lora.alpha".to_string(), Value::F32(self.alpha as f32)),
        ];
        let mut tensors = Vec::with_capacity(self.sites.len() * 2);
        for s in &self.sites {
            let av: Vec<f32> = tape.read(&s.a).map_err(|e| e.to_string())?.into_iter().map(|v| v as f32).collect();
            let bv: Vec<f32> = tape.read(&s.b).map_err(|e| e.to_string())?.into_iter().map(|v| v as f32).collect();
            let stem = format!("blk.{}.{}.weight", s.layer, s.proj.stem());
            tensors.push(
                TypedTensor::from_shape(format!("{stem}.lora_a"), &s.a.shape, TYPE_F32, av).map_err(|e| e.to_string())?,
            );
            tensors.push(
                TypedTensor::from_shape(format!("{stem}.lora_b"), &s.b.shape, TYPE_F32, bv).map_err(|e| e.to_string())?,
            );
        }
        let bytes = gguf::encode_typed(&kv, &tensors);
        gguf::write_file_atomic(path, &bytes).map_err(|e| e.to_string())
    }
}

/// Optional static worn LoRA GGUF loaded as folded deltas `(layer, stem) -> Vec<f32>` for parity verification.
pub type FoldedLora = HashMap<(usize, String), Vec<f32>>;

pub fn load_folded_lora(path: &Path, scale: f32) -> Result<FoldedLora, String> {
    let (deltas, _) = gguf::load_lora_deltas_f32(path, scale).map_err(|e| format!("lora {}: {e}", path.display()))?;
    let mut out: FoldedLora = HashMap::new();
    for (base_name, (_ne, vals)) in deltas {
        let parts: Vec<&str> = base_name.split('.').collect();
        if parts.len() < 3 || parts[0] != "blk" {
            continue;
        }
        let Ok(il) = parts[1].parse::<usize>() else { continue };
        out.insert((il, parts[2].to_string()), vals);
    }
    Ok(out)
}

fn upload_f32<D: Device + 'static>(tape: &mut Tape<D>, name: &str, shape: &[usize], vals: &[f32]) -> Result<Tensor, String> {
    let f64s: Vec<f64> = vals.iter().map(|&v| v as f64).collect();
    tape.leaf(name, shape, DType::F32, &f64s, Life::Persistent, false).map_err(|e| e.to_string())
}

/// Load one Inkling-2 layer `il` from `pack` onto `tape` (packed IQ2_XXS/IQ2_S experts kept compressed!).
pub fn load_layer<D: Device + 'static>(
    pack: &GgufPack,
    cfg: &RecutConfig,
    il: usize,
    folded: Option<&FoldedLora>,
    tape: &mut Tape<D>,
) -> Result<RecutLayer, String> {
    let (h, nh, nkv, hd, d_rel, k) = (cfg.hidden, cfg.n_heads, cfg.n_kv_heads, cfg.head_dim, cfg.d_rel, cfg.conv_k);
    let is_swa = cfg.is_swa[il];
    let ne = cfg.n_experts[il];
    let ext = cfg.rel_extent_of(il);

    let load_vec = |tape: &mut Tape<D>, suffix: &str, shape: &[usize]| -> Result<Tensor, String> {
        let name = format!("blk.{il}.{suffix}");
        let v = pack.dequant_f32(&name)?;
        upload_f32(tape, &name, shape, &v)
    };
    let load_lin = |tape: &mut Tape<D>, mod_name: &str, out_d: usize, in_d: usize| -> Result<Tensor, String> {
        let name = format!("blk.{il}.{mod_name}.weight");
        let mut v = pack.dequant_f32(&name)?;
        if let Some(dw) = folded.and_then(|f| f.get(&(il, mod_name.to_string()))) {
            if dw.len() != v.len() {
                return Err(format!("{name}: folded lora len {} != weight len {}", dw.len(), v.len()));
            }
            for (a, &b) in v.iter_mut().zip(dw) {
                *a += b;
            }
        }
        upload_f32(tape, &name, &[out_d, in_d], &v)
    };

    let in_norm = if is_swa {
        LayerInNorm::Swa(load_vec(tape, "attn_norm.weight", &[h])?)
    } else {
        LayerInNorm::Global {
            q: load_vec(tape, "attn_q_inp_norm.weight", &[h])?,
            k: load_vec(tape, "attn_k_inp_norm.weight", &[h])?,
            v: load_vec(tape, "attn_v_inp_norm.weight", &[h])?,
        }
    };

    let attn_res_query = if il > 0 {
        let nq = if is_swa { 1 } else { 3 };
        Some(load_vec(tape, "attn_res_query.weight", &[nq, h])?)
    } else {
        None
    };

    let (k_conv_proj, v_conv_proj) = if is_swa {
        (None, None)
    } else {
        (
            Some(load_lin(tape, "attn_k_conv_proj", nkv * k, h)?),
            Some(load_lin(tape, "attn_v_conv_proj", nkv * k, h)?),
        )
    };

    let router_bias = match pack.dequant_f32(&format!("blk.{il}.exp_probs_b.bias")) {
        Ok(v) => v.into_iter().map(|x| x as f64).collect(),
        Err(_) => vec![0.0f64; ne],
    };

    let gu_name = format!("blk.{il}.ffn_gate_up_exps.weight");
    let dn_name = format!("blk.{il}.ffn_down_exps.weight");
    let (gu_raw, gu_info) = pack.raw(&gu_name)?;
    let (dn_raw, dn_info) = pack.raw(&dn_name)?;
    let experts = if gu_info.dtype == TYPE_IQ2_XXS && dn_info.dtype == TYPE_IQ2_S {
        ExpertWeights::Iq2 {
            gate_up: tape.leaf_bytes(&gu_name, gu_raw, Life::Persistent).map_err(|e| e.to_string())?,
            down: tape.leaf_bytes(&dn_name, dn_raw, Life::Persistent).map_err(|e| e.to_string())?,
        }
    } else if gu_info.dtype == TYPE_MXFP4 && dn_info.dtype == TYPE_MXFP4 {
        ExpertWeights::Mxfp4 {
            gate_up: tape.leaf_bytes(&gu_name, gu_raw, Life::Persistent).map_err(|e| e.to_string())?,
            down: tape.leaf_bytes(&dn_name, dn_raw, Life::Persistent).map_err(|e| e.to_string())?,
        }
    } else {
        let gu_v = pack.dequant_f32(&gu_name)?;
        let dn_v = pack.dequant_f32(&dn_name)?;
        ExpertWeights::F32 {
            gate_up: upload_f32(tape, &gu_name, &[ne, 2 * cfg.moe_inter, h], &gu_v)?,
            down: upload_f32(tape, &dn_name, &[ne, h, cfg.moe_inter], &dn_v)?,
        }
    };

    let loop_ctrl = if cfg.is_looped() && il >= cfg.loop_start && il < cfg.loop_end {
        let r = cfg.loop_gate_rank;
        let msg_query = load_vec(tape, "loop_msg_query.weight", &[4, h])?;
        let mut down_v = Vec::with_capacity(4);
        let mut forget_v = Vec::with_capacity(4);
        let mut gain_v = Vec::with_capacity(4);
        for &site in &LOOP_CTRL_SITES {
            down_v.push(load_vec(tape, &format!("loop_{site}_ctrl_down.weight"), &[r, 2 * h])?);
            forget_v.push(load_vec(tape, &format!("loop_{site}_ctrl_forget.weight"), &[h, r])?);
            gain_v.push(load_vec(tape, &format!("loop_{site}_ctrl_gain.weight"), &[h, r])?);
        }
        Some(LoopCtrlWeights {
            msg_query,
            down: down_v.try_into().ok().unwrap(),
            forget: forget_v.try_into().ok().unwrap(),
            gain: gain_v.try_into().ok().unwrap(),
        })
    } else {
        None
    };

    Ok(RecutLayer {
        il,
        is_swa,
        n_experts: ne,
        in_norm,
        attn_res_query,
        wq: load_lin(tape, "attn_q", nh * hd, h)?,
        wk: load_lin(tape, "attn_k", nkv * hd, h)?,
        wv: load_lin(tape, "attn_v", nkv * hd, h)?,
        wo: load_lin(tape, "attn_output", h, nh * hd)?,
        wgate: load_lin(tape, "attn_gate", nh * hd, h)?,
        wrel: load_lin(tape, "attn_rel", nh * d_rel, h)?,
        wsink: load_lin(tape, "attn_sink_proj", nh, h)?,
        q_clip: load_vec(tape, "attn_q_clip.weight", &[nh, hd])?,
        rel_clip: load_vec(tape, "attn_rel_clip.weight", &[nh, d_rel])?,
        rel_bias: load_vec(tape, "attn_rel_bias.weight", &[ext, d_rel])?,
        k_conv: load_vec(tape, "attn_k_conv.weight", &[nkv * hd, k])?,
        v_conv: load_vec(tape, "attn_v_conv.weight", &[nkv * hd, k])?,
        k_conv_proj,
        v_conv_proj,
        attn_post_conv: load_vec(tape, "attn_post_conv.weight", &[h, k])?,
        ffn_post_conv: load_vec(tape, "ffn_post_conv.weight", &[h, k])?,
        ffn_res_query: load_vec(tape, "ffn_res_query.weight", &[1, h])?,
        ffn_norm: load_vec(tape, "ffn_norm.weight", &[h])?,
        router: load_vec(tape, "ffn_gate_inp.weight", &[ne, h])?,
        router_bias,
        experts,
        loop_ctrl,
    })
}

/// Tail of the body (`[start..n_layers)` + output mix/norm/head) held resident for LoRA sits.
pub struct RecutTail {
    pub cfg: RecutConfig,
    pub start: usize,
    pub layers: HashMap<usize, RecutLayer>,
    pub output_res_query: Tensor,
    pub output_norm: Tensor,
    /// `[vocab_unpadded, hidden]`
    pub lm_head: Tensor,
}

impl RecutTail {
    pub fn load<D: Device + 'static>(
        gguf_path: &Path,
        start: usize,
        folded: Option<&FoldedLora>,
        tape: &mut Tape<D>,
    ) -> Result<Self, String> {
        let cfg = RecutConfig::from_gguf_path(gguf_path)?;
        let pack = GgufPack::open(&[gguf_path.to_path_buf()])?;
        let mut layers = HashMap::new();
        for il in start..cfg.n_layers {
            layers.insert(il, load_layer(&pack, &cfg, il, folded, tape)?);
        }
        let orq = pack.dequant_f32("output_res_query.weight")?;
        let on = pack.dequant_f32("output_norm.weight")?;
        let mut head = pack.dequant_f32("output.weight")?;
        // Drop padded vocab rows [vocab_unpadded..vocab_padded] to match Annul `inkling2.cpp:466`
        head.truncate(cfg.vocab_unpadded * cfg.hidden);
        let output_res_query = upload_f32(tape, "output_res_query.weight", &[1, cfg.hidden], &orq)?;
        let output_norm = upload_f32(tape, "output_norm.weight", &[cfg.hidden], &on)?;
        let lm_head = upload_f32(tape, "output.weight", &[cfg.vocab_unpadded, cfg.hidden], &head)?;
        Ok(RecutTail { cfg, start, layers, output_res_query, output_norm, lm_head })
    }
}

// ---------- Core differentiable Inkling-2 ops on Tape<D> ----------

fn ids_rc(v: impl IntoIterator<Item = usize>) -> Rc<[u32]> {
    Rc::from(v.into_iter().map(|i| i as u32).collect::<Vec<_>>())
}

fn sh_rc(v: &[usize]) -> Rc<[usize]> {
    Rc::from(v.to_vec())
}

fn rms_opt<D: Device + 'static>(tape: &mut Tape<D>, x: &Tensor, w: Option<&Tensor>, eps: f64) -> CoreResult<Tensor> {
    let y = tape.op(Op::RmsNorm { eps }, &[x])?;
    match w {
        Some(wt) => tape.op(Op::Mul, &[&y, wt]),
        None => Ok(y),
    }
}

static INPUT_SEQ: AtomicU64 = AtomicU64::new(1);

fn unique_name(tag: &str) -> String {
    let n = INPUT_SEQ.fetch_add(1, Ordering::Relaxed);
    format!("{tag}.{n}")
}

fn unique_input<D: Device + 'static>(tape: &mut Tape<D>, tag: &str, shape: &[usize], data: &[f64]) -> CoreResult<Tensor> {
    tape.input(&unique_name(tag), shape, DType::F32, data)
}

fn zeros_t<D: Device + 'static>(tape: &mut Tape<D>, name: &str, shape: &[usize]) -> CoreResult<Tensor> {
    if shape.len() == 2 && shape[0] > 1 {
        let (rows, cols) = (shape[0], shape[1]);
        let row0 = tape.leaf_f32(&unique_name(name), &[1, cols], &vec![0.0f32; cols], Life::Step, false)?;
        return tape.op(Op::GetRows { ids: Rc::from(vec![0u32; rows]) }, &[&row0]);
    }
    let n: usize = shape.iter().product();
    tape.leaf_f32(&unique_name(name), shape, &vec![0.0f32; n], Life::Step, false)
}

/// Causal relative-position bias `[nh, T, T]` on any `Tape<D>`.
///
/// Computes `bias[h, i, j] = rel[h, i] . rel_proj[:, i - j]` when `j <= i && i - j < ext`, else `0.0`.
/// Slices `rel_proj` to `use_ext = t.min(ext)` and gives every query position `i` its own zero pad slot
/// (`[T * (use_ext + 1), nh]` indexed by a `T * T` gather), bounding `Op::GetRows` backward gather fan-in
/// to at most `T` per `(i, h)` thread instead of `nh * T * T / 2` onto a single shared pad row.
///
/// - `relh`: `[nh * t, d_rel]`
/// - `rel_proj`: `[ext, d_rel]` when `proj_transposed == true`, or `[d_rel, ext]` when `false`.
pub fn causal_rel_bias_on_tape<D: Device + 'static>(
    tape: &mut Tape<D>,
    relh: &Tensor,
    rel_proj: &Tensor,
    nh: usize,
    t: usize,
    ext: usize,
    proj_transposed: bool,
) -> CoreResult<Tensor> {
    let use_ext = t.min(ext);
    let table = if proj_transposed {
        let rb_slice = if use_ext < ext {
            tape.op(Op::GetRows { ids: ids_rc(0..use_ext) }, &[rel_proj])?
        } else {
            rel_proj.clone()
        };
        tape.op(Op::Matmul { ta: false, tb: true }, &[relh, &rb_slice])?
    } else if use_ext < ext {
        let rp_t = tape.op(Op::Permute { perm: sh_rc(&[1, 0]) }, &[rel_proj])?;
        let rb_slice = tape.op(Op::GetRows { ids: ids_rc(0..use_ext) }, &[&rp_t])?;
        tape.op(Op::Matmul { ta: false, tb: true }, &[relh, &rb_slice])?
    } else {
        tape.op(Op::Matmul { ta: false, tb: false }, &[relh, rel_proj])?
    };
    let z1 = tape.leaf_f32(&unique_name("rb_z1"), &[nh * t, 1], &vec![0.0f32; nh * t], Life::Step, false)?;
    let table = tape.op(Op::Concat, &[&table, &z1])?;
    let ext1 = use_ext + 1;
    let table = tape.op(Op::Reshape { shape: sh_rc(&[nh, t, ext1]) }, &[&table])?;
    let table = tape.op(Op::Permute { perm: sh_rc(&[1, 2, 0]) }, &[&table])?;
    let table = tape.op(Op::Reshape { shape: sh_rc(&[t * ext1, nh]) }, &[&table])?;
    let mut at = Vec::with_capacity(t * t);
    for i in 0..t {
        let row_base = i * ext1;
        for j in 0..t {
            if j <= i && i - j < use_ext {
                at.push((row_base + (i - j)) as u32);
            } else {
                at.push((row_base + use_ext) as u32);
            }
        }
    }
    let bias = tape.op(Op::GetRows { ids: Rc::from(at) }, &[&table])?;
    let bias = tape.op(Op::Reshape { shape: sh_rc(&[t, t, nh]) }, &[&bias])?;
    tape.op(Op::Permute { perm: sh_rc(&[2, 0, 1]) }, &[&bias])
}

/// Depthwise causal short conv `(ConvShort(x, w) + x) / sqrt(k + 1)` with `w [C, K]` oldest-first.
fn static_conv<D: Device + 'static>(tape: &mut Tape<D>, x: &Tensor, w: &Tensor, k: usize) -> CoreResult<Tensor> {
    let c = tape.op(Op::ConvShort, &[x, w])?;
    let y = tape.op(Op::Add, &[&c, x])?;
    tape.op(Op::Scale(1.0 / ((k + 1) as f64).sqrt()), &[&y])
}

fn shifted<D: Device + 'static>(tape: &mut Tape<D>, x: &Tensor, lag: usize) -> CoreResult<Tensor> {
    if lag == 0 {
        return Ok(x.clone());
    }
    let (t, c) = (x.shape[0], x.shape[1]);
    let z = zeros_t(tape, "sconv_z", &[t, c])?;
    let src = tape.op(Op::GetRows { ids: ids_rc(0..t - lag) }, &[x])?;
    tape.op(Op::ScatterAdd { ids: ids_rc(lag..t) }, &[&z, &src])
}

/// Global-layer dynamic short conv: `w [C, K]` is already oldest-first in GGUF; `proj` gives `[T, heads * K]` (lag 0..K).
fn dynamic_conv<D: Device + 'static>(
    tape: &mut Tape<D>,
    x: &Tensor,
    dyn_in: &Tensor,
    heads: usize,
    sw: &Tensor,
    proj: &Tensor,
    k: usize,
) -> CoreResult<Tensor> {
    let (t, c) = (x.shape[0], x.shape[1]);
    let per = c / heads;
    let dw = tape.op(Op::Matmul { ta: false, tb: true }, &[dyn_in, proj])?; // [T, heads * K]
    let mut y = tape.op(Op::ConvShort, &[x, sw])?;
    let dwt = tape.op(Op::Permute { perm: sh_rc(&[1, 0]) }, &[&dw])?; // [heads * K, T]
    for lag in 0..k.min(t) {
        let sh = shifted(tape, x, lag)?;
        let taps = tape.op(Op::GetRows { ids: ids_rc((0..c).map(|ch| (ch / per) * k + lag)) }, &[&dwt])?;
        let taps = tape.op(Op::Permute { perm: sh_rc(&[1, 0]) }, &[&taps])?; // [T, C]
        let term = tape.op(Op::Mul, &[&sh, &taps])?;
        y = tape.op(Op::Add, &[&y, &term])?;
    }
    let y = tape.op(Op::Add, &[&y, x])?;
    tape.op(Op::Scale(1.0 / ((2 * k + 1) as f64).sqrt()), &[&y])
}

/// `attn_res`: each row of `query [nq, H]` attends over `[norm(b_{n-1}), ..., norm(b_0), norm(cur)]`.
fn attn_res<D: Device + 'static>(
    tape: &mut Tape<D>,
    blocks: &[Tensor],
    cur: &Tensor,
    query: &Tensor,
    eps: f64,
) -> CoreResult<Vec<Tensor>> {
    let (t, h) = (cur.shape[0], cur.shape[1]);
    let nq = query.shape[0];
    let ns = blocks.len() + 1;
    // Match Annul `mix_stack`: [norm(b_{n-1}), ..., norm(b_0), norm(cur)]
    let mut srcs = Vec::with_capacity(ns);
    for b in blocks.iter().rev() {
        srcs.push(rms_opt(tape, b, None, eps)?);
    }
    srcs.push(rms_opt(tape, cur, None, eps)?);

    // Stack `[ns, T, H]` -> `[T, ns, H]`
    let mut flat_s = zeros_t(tape, "ar_stack", &[ns * t, h])?;
    for (si, s) in srcs.iter().enumerate() {
        flat_s = tape.op(Op::ScatterAdd { ids: ids_rc(si * t..(si + 1) * t) }, &[&flat_s, s])?;
    }
    let st3 = tape.op(Op::Reshape { shape: sh_rc(&[ns, t, h]) }, &[&flat_s])?;
    let st = tape.op(Op::Permute { perm: sh_rc(&[1, 0, 2]) }, &[&st3])?; // [T, ns, H]
    let st_flat = tape.op(Op::Reshape { shape: sh_rc(&[t * ns, h]) }, &[&st])?;
    let lg = tape.op(Op::Matmul { ta: false, tb: true }, &[&st_flat, query])?; // [T * ns, nq]
    let lg = tape.op(Op::Reshape { shape: sh_rc(&[t, ns, nq]) }, &[&lg])?;
    let lg = tape.op(Op::Permute { perm: sh_rc(&[0, 2, 1]) }, &[&lg])?; // [T, nq, ns]
    let lg = tape.op(Op::Scale((h as f64).powf(-0.5)), &[&lg])?;
    let lg = tape.op(Op::Reshape { shape: sh_rc(&[t * nq, ns]) }, &[&lg])?;
    let p = tape.op(Op::SoftmaxSink, &[&lg])?;
    let p = tape.op(Op::Reshape { shape: sh_rc(&[t, nq, ns]) }, &[&p])?;
    let o = tape.op(Op::Bmm { ta: false, tb: false }, &[&p, &st])?; // [T, nq, H]
    let o = tape.op(Op::Permute { perm: sh_rc(&[1, 0, 2]) }, &[&o])?; // [nq, T, H]
    let o = tape.op(Op::Reshape { shape: sh_rc(&[nq, t * h]) }, &[&o])?;
    let mut out = Vec::with_capacity(nq);
    for qi in 0..nq {
        let r = tape.op(Op::GetRows { ids: ids_rc([qi]) }, &[&o])?;
        out.push(tape.op(Op::Reshape { shape: sh_rc(&[t, h]) }, &[&r])?);
    }
    Ok(out)
}

fn head_norm<D: Device + 'static>(
    tape: &mut Tape<D>,
    x: &Tensor,
    heads: usize,
    d: usize,
    scale: Option<&Tensor>,
    thr: f64,
    log: Option<(f64, usize)>,
) -> CoreResult<Tensor> {
    let t = x.shape[0];
    let mut y = tape.op(Op::Reshape { shape: sh_rc(&[t, heads, d]) }, &[x])?;
    if let Some(sc) = scale {
        y = tape.op(Op::Mul, &[&y, sc])?;
    }
    y = tape.op(Op::L2Clip { thr, eps: 1e-6 }, &[&y])?;
    if let Some((alpha, floor)) = log {
        // Only multiply when any token position exceeds floor - 1 (for T <= 8192 tau == 1.0 identically!).
        if t > floor {
            let tau: Vec<f64> = (0..t)
                .flat_map(|ti| {
                    let ratio = ((ti + 1) as f64 / floor as f64).max(1.0);
                    std::iter::repeat_n(1.0 + alpha * ratio.ln(), heads * d)
                })
                .collect();
            let tt = unique_input(tape, "tau", &[t, heads, d], &tau)?;
            y = tape.op(Op::Mul, &[&y, &tt])?;
        }
    }
    tape.op(Op::Reshape { shape: sh_rc(&[t, heads * d]) }, &[&y])
}

fn to_heads<D: Device + 'static>(tape: &mut Tape<D>, x: &Tensor, heads: usize, d: usize, group: usize) -> CoreResult<Tensor> {
    let t = x.shape[0];
    let y = tape.op(Op::Reshape { shape: sh_rc(&[t, heads, d]) }, &[x])?;
    let y = tape.op(Op::Permute { perm: sh_rc(&[1, 0, 2]) }, &[&y])?; // [heads, T, d]
    if group == 1 {
        return Ok(y);
    }
    let y = tape.op(Op::Reshape { shape: sh_rc(&[heads, t * d]) }, &[&y])?;
    let y = tape.op(Op::GetRows { ids: ids_rc((0..heads * group).map(|hq| hq / group)) }, &[&y])?;
    tape.op(Op::Reshape { shape: sh_rc(&[heads * group, t, d]) }, &[&y])
}

fn linear_with_lora<D: Device + 'static>(
    tape: &mut Tape<D>,
    x: &Tensor,
    w: &Tensor,
    proj: LoraProj,
    loras: &[LoraSite],
) -> CoreResult<Tensor> {
    let mut y = tape.op(Op::Matmul { ta: false, tb: true }, &[x, w])?;
    for s in loras.iter().filter(|s| s.proj == proj) {
        let mid = tape.op(Op::Matmul { ta: false, tb: true }, &[x, &s.a])?; // [T, r]
        let d = tape.op(Op::Matmul { ta: false, tb: true }, &[&mid, &s.b])?; // [T, out]
        let ds = tape.op(Op::Scale(s.scale()), &[&d])?;
        y = tape.op(Op::Add, &[&y, &ds])?;
    }
    Ok(y)
}

/// Exact Inkling-2 loop message gate (`forward.rs:450-462`):
/// `low = [rms(x); rms(m)] @ down^T`; `out = x - tanh(low @ forget^T) * x + tanh(low @ gain^T) * m`.
#[allow(clippy::too_many_arguments)]
fn message_gate_op<D: Device + 'static>(
    tape: &mut Tape<D>,
    x: &Tensor,
    msg: &Tensor,
    down: &Tensor,
    forget: &Tensor,
    gain: &Tensor,
    d_forget: Option<&Tensor>,
    d_gain: Option<&Tensor>,
    eps: f64,
) -> CoreResult<Tensor> {
    let nx = rms_opt(tape, x, None, eps)?;
    let nm = rms_opt(tape, msg, None, eps)?;
    let cat = tape.op(Op::Concat, &[&nx, &nm])?;
    let low = tape.op(Op::Matmul { ta: false, tb: true }, &[&cat, down])?;
    let eff_f = match d_forget {
        Some(df) => tape.op(Op::Add, &[forget, df])?,
        None => forget.clone(),
    };
    let eff_g = match d_gain {
        Some(dg) => tape.op(Op::Add, &[gain, dg])?,
        None => gain.clone(),
    };
    let f_lin = tape.op(Op::Matmul { ta: false, tb: true }, &[&low, &eff_f])?;
    let g_lin = tape.op(Op::Matmul { ta: false, tb: true }, &[&low, &eff_g])?;
    let f_tanh = tape.op(Op::Softcap { cap: 1.0 }, &[&f_lin])?;
    let g_tanh = tape.op(Op::Softcap { cap: 1.0 }, &[&g_lin])?;
    let fx = tape.op(Op::Mul, &[&f_tanh, x])?;
    let neg_fx = tape.op(Op::Scale(-1.0), &[&fx])?;
    let gm = tape.op(Op::Mul, &[&g_tanh, msg])?;
    let x_plus_gm = tape.op(Op::Add, &[x, &gm])?;
    tape.op(Op::Add, &[&x_plus_gm, &neg_fx])
}

/// Per-layer expert REAP & SwiGLU channel saliency accumulators collected during forward walks.
#[derive(Clone, Debug)]
pub struct LayerSaliency {
    /// Per-expert REAP score: `sum(gate_weight_e * ||expert_out_e||_2)` (`[n_experts]`).
    pub expert_reap: Vec<f64>,
    /// Per-expert token-visit routing frequency (`[n_experts]`).
    pub expert_freq: Vec<u64>,
    /// Per-expert, per-channel SwiGLU saliency flattened `[n_experts * moe_inter]`:
    /// `sum(gate_weight_e * |SiTU(gate_c, up_c)| * ||down_col_{e,c}||_2)`.
    pub channel_saliency: Vec<f64>,
    /// Precomputed L2 norms of each down-projection column `down[e, :, c]` (`[n_experts * moe_inter]`).
    pub down_col_norm: Vec<f32>,
}

impl LayerSaliency {
    pub fn new(n_experts: usize, moe_inter: usize, down_col_norm: Vec<f32>) -> Result<Self, String> {
        let want = n_experts
            .checked_mul(moe_inter)
            .ok_or_else(|| "LayerSaliency shape overflow".to_string())?;
        if down_col_norm.len() != want {
            return Err(format!(
                "LayerSaliency down_col_norm len {} != n_experts*moe_inter ({want})",
                down_col_norm.len()
            ));
        }
        Ok(Self {
            expert_reap: vec![0.0; n_experts],
            expert_freq: vec![0; n_experts],
            channel_saliency: vec![0.0; want],
            down_col_norm,
        })
    }
}

impl RecutLayer {
    /// Forward pass of one Inkling-2 layer (`h [T, H]`, `blocks` prior block states) -> `h_out [T, H]`.
    pub fn forward<D: Device + 'static>(
        &self,
        tape: &mut Tape<D>,
        h: &Tensor,
        blocks: &[Tensor],
        cfg: &RecutConfig,
        loras: &[LoraSite],
    ) -> CoreResult<Tensor> {
        self.forward_with_msgs_saliency(tape, h, blocks, cfg, loras, None, None, None)
    }

    /// Forward pass with optional loop messages (`pass >= 2`) and optional trainable `LoopCtrlDeltaLayer`.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_with_msgs<D: Device + 'static>(
        &self,
        tape: &mut Tape<D>,
        h: &Tensor,
        blocks: &[Tensor],
        cfg: &RecutConfig,
        loras: &[LoraSite],
        msgs: Option<&[Tensor; 4]>,
        ctrl_delta: Option<&LoopCtrlDeltaLayer>,
    ) -> CoreResult<Tensor> {
        self.forward_with_msgs_saliency(tape, h, blocks, cfg, loras, msgs, ctrl_delta, None)
    }

    /// Forward pass with optional loop messages, optional loop-controller deltas, and optional
    /// per-expert REAP + SwiGLU channel saliency collection (zero extra matmuls).
    #[allow(clippy::too_many_arguments)]
    pub fn forward_with_msgs_saliency<D: Device + 'static>(
        &self,
        tape: &mut Tape<D>,
        h: &Tensor,
        blocks: &[Tensor],
        cfg: &RecutConfig,
        loras: &[LoraSite],
        msgs: Option<&[Tensor; 4]>,
        ctrl_delta: Option<&LoopCtrlDeltaLayer>,
        saliency: Option<&mut LayerSaliency>,
    ) -> CoreResult<Tensor> {
        self.forward_with_all(tape, h, blocks, cfg, loras, msgs, ctrl_delta, None, None, saliency, None)
    }

    /// Full layer forward supporting attention LoRA, loop messages/deltas, trainable router
    /// calibration (`d_router` + live `router_bias`), grouped expert FFN LoRA, optional REAP
    /// saliency, and optional per-expert routing count recording.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_with_all<D: Device + 'static>(
        &self,
        tape: &mut Tape<D>,
        h: &Tensor,
        blocks: &[Tensor],
        cfg: &RecutConfig,
        loras: &[LoraSite],
        msgs: Option<&[Tensor; 4]>,
        ctrl_delta: Option<&LoopCtrlDeltaLayer>,
        router_calib: Option<&RouterCalibLayer>,
        expert_lora: Option<&ExpertLoraLayer>,
        mut saliency: Option<&mut LayerSaliency>,
        mut router_counts: Option<&mut [u64]>,
    ) -> CoreResult<Tensor> {
        let (t, hidden) = (h.shape[0], cfg.hidden);
        let (nh, nkv, hd, d_rel, k) = (cfg.n_heads, cfg.n_kv_heads, cfg.head_dim, cfg.d_rel, cfg.conv_k);
        let eps = cfg.rms_eps;
        let log = (!self.is_swa).then_some((cfg.log_scale_alpha, cfg.log_scale_floor));
        let active_ctrl = msgs.and_then(|m| self.loop_ctrl.as_ref().map(|lc| (m, lc)));

        // 1. Input attn_res + optional loop message gate (pass >= 2) + norm
        let (q_in, k_in, v_in) = match &self.in_norm {
            LayerInNorm::Swa(w) => {
                let x = match &self.attn_res_query {
                    Some(q) => attn_res(tape, blocks, h, q, eps)?.swap_remove(0),
                    None => h.clone(),
                };
                if let Some((m, lc)) = active_ctrl {
                    let qx = message_gate_op(
                        tape, &x, &m[0], &lc.down[0], &lc.forget[0], &lc.gain[0],
                        ctrl_delta.map(|d| &d.d_forget[0]), ctrl_delta.map(|d| &d.d_gain[0]), eps,
                    )?;
                    let kx = message_gate_op(
                        tape, &x, &m[1], &lc.down[1], &lc.forget[1], &lc.gain[1],
                        ctrl_delta.map(|d| &d.d_forget[1]), ctrl_delta.map(|d| &d.d_gain[1]), eps,
                    )?;
                    let vx = message_gate_op(
                        tape, &x, &m[2], &lc.down[2], &lc.forget[2], &lc.gain[2],
                        ctrl_delta.map(|d| &d.d_forget[2]), ctrl_delta.map(|d| &d.d_gain[2]), eps,
                    )?;
                    (rms_opt(tape, &qx, Some(w), eps)?, rms_opt(tape, &kx, Some(w), eps)?, rms_opt(tape, &vx, Some(w), eps)?)
                } else {
                    let y = rms_opt(tape, &x, Some(w), eps)?;
                    (y.clone(), y.clone(), y)
                }
            }
            LayerInNorm::Global { q: wq, k: wk, v: wv } => {
                let (mut qh, mut kh, mut vh) = match &self.attn_res_query {
                    Some(rq) => {
                        let mut o = attn_res(tape, blocks, h, rq, eps)?;
                        let vh = o.pop().unwrap();
                        let kh = o.pop().unwrap();
                        (o.pop().unwrap(), kh, vh)
                    }
                    None => (h.clone(), h.clone(), h.clone()),
                };
                if let Some((m, lc)) = active_ctrl {
                    qh = message_gate_op(
                        tape, &qh, &m[0], &lc.down[0], &lc.forget[0], &lc.gain[0],
                        ctrl_delta.map(|d| &d.d_forget[0]), ctrl_delta.map(|d| &d.d_gain[0]), eps,
                    )?;
                    kh = message_gate_op(
                        tape, &kh, &m[1], &lc.down[1], &lc.forget[1], &lc.gain[1],
                        ctrl_delta.map(|d| &d.d_forget[1]), ctrl_delta.map(|d| &d.d_gain[1]), eps,
                    )?;
                    vh = message_gate_op(
                        tape, &vh, &m[2], &lc.down[2], &lc.forget[2], &lc.gain[2],
                        ctrl_delta.map(|d| &d.d_forget[2]), ctrl_delta.map(|d| &d.d_gain[2]), eps,
                    )?;
                }
                (
                    rms_opt(tape, &qh, Some(wq), eps)?,
                    rms_opt(tape, &kh, Some(wk), eps)?,
                    rms_opt(tape, &vh, Some(wv), eps)?,
                )
            }
        };

        // 2. Self-attention
        let q_raw = linear_with_lora(tape, &q_in, &self.wq, LoraProj::Q, loras)?;
        let q = head_norm(tape, &q_raw, nh, hd, Some(&self.q_clip), cfg.qk_clip, log)?;

        let k_raw = linear_with_lora(tape, &k_in, &self.wk, LoraProj::K, loras)?;
        let k_conv = match &self.k_conv_proj {
            Some(proj) => dynamic_conv(tape, &k_raw, &k_in, nkv, &self.k_conv, proj, k)?,
            None => static_conv(tape, &k_raw, &self.k_conv, k)?,
        };
        let kk = head_norm(tape, &k_conv, nkv, hd, None, cfg.qk_clip, None)?;

        let v_raw = linear_with_lora(tape, &v_in, &self.wv, LoraProj::V, loras)?;
        let v_conv = match &self.v_conv_proj {
            Some(proj) => dynamic_conv(tape, &v_raw, &v_in, nkv, &self.v_conv, proj, k)?,
            None => static_conv(tape, &v_raw, &self.v_conv, k)?,
        };
        let v_r = tape.op(Op::Reshape { shape: sh_rc(&[t * nkv, hd]) }, &[&v_conv])?;
        let v_n = rms_opt(tape, &v_r, None, eps)?;
        let vv = tape.op(Op::Reshape { shape: sh_rc(&[t, nkv * hd]) }, &[&v_n])?;

        let rel_raw = linear_with_lora(tape, &q_in, &self.wrel, LoraProj::Rel, loras)?;
        let rel = head_norm(tape, &rel_raw, nh, d_rel, Some(&self.rel_clip), cfg.rel_clip, log)?;
        let sinks = linear_with_lora(tape, &q_in, &self.wsink, LoraProj::Sink, loras)?; // [T, nh]

        // Attention scores + sliced relative bias + mask + per-row sink
        let group = nh / nkv;
        let qh = to_heads(tape, &q, nh, hd, 1)?;
        let kh = to_heads(tape, &kk, nkv, hd, group)?;
        let vh = to_heads(tape, &vv, nkv, hd, group)?;
        let s = tape.op(Op::Bmm { ta: false, tb: true }, &[&qh, &kh])?; // [nh, T, T]
        let s = tape.op(Op::Scale((hd as f64).powf(-0.5)), &[&s])?;

        let ext = cfg.rel_extent_of(self.il);
        let relh = to_heads(tape, &rel, nh, d_rel, 1)?;
        let relh = tape.op(Op::Reshape { shape: sh_rc(&[nh * t, d_rel]) }, &[&relh])?;
        let bias = causal_rel_bias_on_tape(tape, &relh, &self.rel_bias, nh, t, ext, true)?;
        let s = tape.op(Op::Add, &[&s, &bias])?;

        let kind = if self.is_swa {
            MaskKind::Sliding { window: cfg.swa_window, offset: 0 }
        } else {
            MaskKind::Causal { offset: 0 }
        };
        let s = tape.op(Op::Mask { kind }, &[&s])?;
        let s = tape.op(Op::Reshape { shape: sh_rc(&[nh * t, t]) }, &[&s])?;
        let sk = tape.op(Op::Permute { perm: sh_rc(&[1, 0]) }, &[&sinks])?; // [nh, T]
        let sk = tape.op(Op::Reshape { shape: sh_rc(&[nh * t]) }, &[&sk])?;
        let probs = tape.op(Op::SoftmaxSink, &[&s, &sk])?;
        let probs = tape.op(Op::Reshape { shape: sh_rc(&[nh, t, t]) }, &[&probs])?;
        let ctx = tape.op(Op::Bmm { ta: false, tb: false }, &[&probs, &vh])?; // [nh, T, hd]
        let ctx = tape.op(Op::Permute { perm: sh_rc(&[1, 0, 2]) }, &[&ctx])?;
        let ctx = tape.op(Op::Reshape { shape: sh_rc(&[t, nh * hd]) }, &[&ctx])?;

        let gate_lin = linear_with_lora(tape, &q_in, &self.wgate, LoraProj::Gate, loras)?;
        let gate = tape.op(Op::Sigmoid, &[&gate_lin])?;
        let gated = tape.op(Op::Mul, &[&ctx, &gate])?;
        let attn_o = linear_with_lora(tape, &gated, &self.wo, LoraProj::O, loras)?;
        let attn_o = static_conv(tape, &attn_o, &self.attn_post_conv, k)?;

        // 3. Block residual boundary (Annul `inkling2.cpp:400-405`)
        let mut own_blocks;
        let (eff_blocks, ffn_inp): (&[Tensor], Tensor) = if self.il.is_multiple_of(cfg.attn_res_block_size) {
            own_blocks = blocks.to_vec();
            own_blocks.push(h.clone());
            (&own_blocks, attn_o)
        } else {
            let res = tape.op(Op::Add, &[h, &attn_o])?;
            (blocks, res)
        };

        // 4. MoE FFN with optional loop message gate (pass >= 2) + sigmoid router + SiTU + IQ2/MXFP4 experts
        let mut m_mix = attn_res(tape, eff_blocks, &ffn_inp, &self.ffn_res_query, eps)?.swap_remove(0);
        if let Some((m, lc)) = active_ctrl {
            m_mix = message_gate_op(
                tape, &m_mix, &m[3], &lc.down[3], &lc.forget[3], &lc.gain[3],
                ctrl_delta.map(|d| &d.d_forget[3]), ctrl_delta.map(|d| &d.d_gain[3]), eps,
            )?;
        }
        let xn = rms_opt(tape, &m_mix, Some(&self.ffn_norm), eps)?;

        let eff_router = match router_calib {
            Some(rc) => tape.op(Op::Add, &[&self.router, &rc.d_router])?,
            None => self.router.clone(),
        };
        let r_bias: &[f64] = match router_calib {
            Some(rc) => &rc.router_bias,
            None => &self.router_bias,
        };
        let r_logits = tape.op(Op::Matmul { ta: false, tb: true }, &[&xn, &eff_router])?; // [T, E]
        let r_scores = tape.op(Op::Sigmoid, &[&r_logits])?;
        let sv = tape.read(&r_scores)?;
        let ne = self.n_experts;
        let topk = cfg.top_k;
        let mut exp_ids = Vec::with_capacity(t * topk);
        let mut flat_ids = Vec::with_capacity(t * topk);
        let mut tok_ids = Vec::with_capacity(t * topk);
        let mut order: Vec<usize> = (0..ne).collect();
        for ti in 0..t {
            order.sort_by(|&a, &b| {
                let ka = sv[ti * ne + a] + r_bias[a];
                let kb = sv[ti * ne + b] + r_bias[b];
                kb.total_cmp(&ka).then_with(|| a.cmp(&b))
            });
            for &ei in &order[..topk] {
                if let Some(cnts) = router_counts.as_deref_mut() {
                    cnts[ei] += 1;
                }
                exp_ids.push(ei as u32);
                flat_ids.push((ti * ne + ei) as u32);
                tok_ids.push(ti as u32);
            }
        }
        let exp_rc: Rc<[u32]> = Rc::from(exp_ids);
        let tok_rc: Rc<[u32]> = Rc::from(tok_ids);

        let r_flat = tape.op(Op::Reshape { shape: sh_rc(&[t * ne, 1]) }, &[&r_scores])?;
        let r_top = tape.op(Op::GetRows { ids: Rc::from(flat_ids) }, &[&r_flat])?;
        let r_tk = tape.op(Op::Reshape { shape: sh_rc(&[t, topk]) }, &[&r_top])?;
        let w_tk = tape.op(Op::SumNorm { eps: 1e-20 }, &[&r_tk])?;
        let w_tk = tape.op(Op::Scale(cfg.expert_weights_scale), &[&w_tk])?;
        let w_scale = tape.op(Op::Reshape { shape: sh_rc(&[t * topk, 1, 1]) }, &[&w_tk])?;

        let rows = t * topk;
        let inter = cfg.moe_inter;
        let x_exp = tape.op(Op::GetRows { ids: tok_rc.clone() }, &[&xn])?;
        let gu_base = match &self.experts {
            ExpertWeights::Iq2 { gate_up, .. } => tape.op(
                Op::GroupedMatmulIq2Xxs { ids: exp_rc.clone(), e: ne, n: 2 * inter, k: hidden },
                &[&x_exp, gate_up],
            )?,
            ExpertWeights::Mxfp4 { gate_up, .. } => tape.op(
                Op::GroupedMatmulMxfp4 { ids: exp_rc.clone(), e: ne, n: 2 * inter, k: hidden },
                &[&x_exp, gate_up],
            )?,
            ExpertWeights::F32 { gate_up, .. } => {
                tape.op(Op::GroupedMatmul { ids: exp_rc.clone(), tw: true }, &[&x_exp, gate_up])?
            }
        };
        let gu = if let Some(el) = expert_lora {
            let mid = tape.op(Op::GroupedMatmul { ids: exp_rc.clone(), tw: true }, &[&x_exp, &el.gu_a])?;
            let delta = tape.op(Op::GroupedMatmul { ids: exp_rc.clone(), tw: true }, &[&mid, &el.gu_b])?;
            let scaled = tape.op(Op::Scale(el.scale()), &[&delta])?;
            tape.op(Op::Add, &[&gu_base, &scaled])?
        } else {
            gu_base
        };
        // Contiguous halves: [0..inter] = gate, [inter..2*inter] = up
        let gu3 = tape.op(Op::Reshape { shape: sh_rc(&[rows, 2, inter]) }, &[&gu])?;
        let gu3 = tape.op(Op::Permute { perm: sh_rc(&[1, 0, 2]) }, &[&gu3])?;
        let gu2 = tape.op(Op::Reshape { shape: sh_rc(&[2, rows * inter]) }, &[&gu3])?;
        let g = tape.op(Op::GetRows { ids: ids_rc([0]) }, &[&gu2])?;
        let g = tape.op(Op::Reshape { shape: sh_rc(&[rows, inter]) }, &[&g])?;
        let u = tape.op(Op::GetRows { ids: ids_rc([1]) }, &[&gu2])?;
        let u = tape.op(Op::Reshape { shape: sh_rc(&[rows, inter]) }, &[&u])?;

        // SiTU(g, u) = (beta * tanh(g / beta) * sigmoid(g)) * (lb * tanh(u / lb))
        let gc = tape.op(Op::Softcap { cap: cfg.situ_beta }, &[&g])?;
        let gs = tape.op(Op::Sigmoid, &[&g])?;
        let uc = tape.op(Op::Softcap { cap: cfg.situ_linear_beta }, &[&u])?;
        let act = tape.op(Op::Mul, &[&gc, &gs])?;
        let act = tape.op(Op::Mul, &[&act, &uc])?;

        let d_out_base = match &self.experts {
            ExpertWeights::Iq2 { down, .. } => {
                tape.op(Op::GroupedMatmulIq2S { ids: exp_rc.clone(), e: ne, n: hidden, k: inter }, &[&act, down])?
            }
            ExpertWeights::Mxfp4 { down, .. } => {
                tape.op(Op::GroupedMatmulMxfp4 { ids: exp_rc.clone(), e: ne, n: hidden, k: inter }, &[&act, down])?
            }
            ExpertWeights::F32 { down, .. } => {
                tape.op(Op::GroupedMatmul { ids: exp_rc.clone(), tw: true }, &[&act, down])?
            }
        };
        let d_out = if let Some(el) = expert_lora {
            let mid = tape.op(Op::GroupedMatmul { ids: exp_rc.clone(), tw: true }, &[&act, &el.dn_a])?;
            let delta = tape.op(Op::GroupedMatmul { ids: exp_rc.clone(), tw: true }, &[&mid, &el.dn_b])?;
            let scaled = tape.op(Op::Scale(el.scale()), &[&delta])?;
            tape.op(Op::Add, &[&d_out_base, &scaled])?
        } else {
            d_out_base
        };

        if let Some(sal) = saliency.as_deref_mut() {
            let w_vals = tape.read(&w_tk)?;
            let act_vals = tape.read(&act)?;
            let d_vals = tape.read(&d_out)?;
            for ri in 0..rows {
                let ei = exp_rc[ri] as usize;
                let w = w_vals[ri];
                if !w.is_finite() {
                    continue;
                }
                let d_row = &d_vals[ri * hidden..(ri + 1) * hidden];
                let d_norm = d_row.iter().map(|&v| v * v).sum::<f64>().sqrt();
                if d_norm.is_finite() {
                    sal.expert_reap[ei] += w * d_norm;
                }
                sal.expert_freq[ei] += 1;
                let c_base = ei * inter;
                let a_row = &act_vals[ri * inter..(ri + 1) * inter];
                let norms = &sal.down_col_norm[c_base..c_base + inter];
                let dst = &mut sal.channel_saliency[c_base..c_base + inter];
                for c in 0..inter {
                    let contrib = w * a_row[c].abs() * (norms[c] as f64);
                    if contrib.is_finite() {
                        dst[c] += contrib;
                    }
                }
            }
        }

        let d_3 = tape.op(Op::Reshape { shape: sh_rc(&[rows, 1, hidden]) }, &[&d_out])?;
        let w_d3 = tape.op(Op::Bmm { ta: false, tb: false }, &[&w_scale, &d_3])?;
        let w_d = tape.op(Op::Reshape { shape: sh_rc(&[rows, hidden]) }, &[&w_d3])?;
        let z_moe = zeros_t(tape, "moe_z", &[t, hidden])?;
        let moe_out = tape.op(Op::ScatterAdd { ids: tok_rc }, &[&z_moe, &w_d])?;
        let ffn_o = static_conv(tape, &moe_out, &self.ffn_post_conv, k)?;
        tape.op(Op::Add, &[&ffn_inp, &ffn_o])
    }
}

impl RecutTail {
    /// Forward `[start..n_layers)` from cached `(h, blocks)` with optional `RecutLora` and per-layer checkpointing,
    /// returning final `output_norm(attn_res(blocks, h, output_res_query))` (`[T, hidden]`).
    pub fn forward_from_boundary<D: Device + 'static>(
        &self,
        tape: &mut Tape<D>,
        h_in: &Tensor,
        blocks_in: &[Tensor],
        lora: Option<&RecutLora>,
        checkpoint: bool,
    ) -> CoreResult<Tensor> {
        self.forward_from_boundary_with_loop(tape, h_in, blocks_in, lora, None, checkpoint)
    }

    /// Forward from cached `(h, blocks)` supporting BOTH non-looped and looped Inkling-2 (`6..18 x 3`),
    /// with optional `RecutLora`, optional `LoopCtrlDeltas`, and per-visit checkpointed recompute.
    pub fn forward_from_boundary_with_loop<D: Device + 'static>(
        &self,
        tape: &mut Tape<D>,
        h_in: &Tensor,
        blocks_in: &[Tensor],
        lora: Option<&RecutLora>,
        loop_deltas: Option<&LoopCtrlDeltas>,
        checkpoint: bool,
    ) -> CoreResult<Tensor> {
        self.forward_from_boundary_with_all(tape, h_in, blocks_in, lora, loop_deltas, None, None, None, checkpoint)
    }

    /// Full forward from cached `(h, blocks)` supporting `RecutLora`, `LoopCtrlDeltas`, trainable
    /// `RouterCalib` (`d_router` + live `router_bias`), grouped `ExpertLora`, optional
    /// `RouterLoadStats` collection (recorded once per forward visit, never double-counted on
    /// checkpoint replay), and per-visit `Tape::checkpoint`.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_from_boundary_with_all<D: Device + 'static>(
        &self,
        tape: &mut Tape<D>,
        h_in: &Tensor,
        blocks_in: &[Tensor],
        lora: Option<&RecutLora>,
        loop_deltas: Option<&LoopCtrlDeltas>,
        router_calib: Option<&RouterCalib>,
        expert_lora: Option<&ExpertLora>,
        mut router_stats: Option<&mut RouterLoadStats>,
        checkpoint: bool,
    ) -> CoreResult<Tensor> {
        let visits = self
            .cfg
            .visits_from(self.start)
            .map_err(crate::core::CoreError::Shape)?;
        let t_seq = h_in.shape[0] as u64;
        let mut h = h_in.clone();
        let mut blocks = blocks_in.to_vec();
        let mut pre_loop: Option<(Tensor, Vec<Tensor>)> = None;
        let mut prev: Option<(Tensor, Vec<Tensor>)> = None;

        for (il, pass) in visits {
            if pass >= 1 && il == self.cfg.loop_start {
                if pass == 1 {
                    pre_loop = Some((h.clone(), blocks.clone()));
                } else {
                    let (ph, pb) = pre_loop.clone().expect("pass 1 saves pre_loop");
                    let prev_blocks = blocks[pb.len() + 1..].to_vec();
                    prev = Some((std::mem::replace(&mut h, ph), prev_blocks));
                    blocks = pb;
                }
            }

            let lay = self.layers[&il].clone();
            let cfg = self.cfg.clone();
            let layer_loras = lora.map(|l| l.layer_sites(il)).unwrap_or_default();
            let layer_delta = loop_deltas.and_then(|d| d.layer(il)).cloned();
            let layer_rc = router_calib.and_then(|r| r.layer(il)).cloned();
            let layer_el = expert_lora.and_then(|e| e.layer(il)).cloned();

            let h_prev = h.clone();
            let want_counts = router_stats.is_some();
            let ne = lay.n_experts;
            h = if checkpoint {
                let nb = blocks.len();
                let has_prev = pass >= 2;
                let npb = if has_prev {
                    prev.as_ref().expect("pass >= 2 has prev pass states").1.len()
                } else {
                    0
                };
                let has_delta = has_prev && layer_delta.is_some();
                let has_rc = layer_rc.is_some();
                let has_el = layer_el.is_some();
                let n_lora = layer_loras.len();
                let mut ins = Vec::with_capacity(
                    1 + nb
                        + n_lora * 2
                        + if has_prev { 1 + npb } else { 0 }
                        + if has_delta { 9 } else { 0 }
                        + if has_rc { 1 } else { 0 }
                        + if has_el { 4 } else { 0 },
                );
                ins.push(h.clone());
                ins.extend(blocks.iter().cloned());
                for s in &layer_loras {
                    ins.push(s.a.clone());
                    ins.push(s.b.clone());
                }
                if has_prev {
                    let (prev_h, prev_blocks) = prev.as_ref().expect("pass >= 2 has prev pass states");
                    ins.push(prev_h.clone());
                    ins.extend(prev_blocks.iter().cloned());
                }
                if has_delta {
                    let d = layer_delta.as_ref().unwrap();
                    ins.push(d.d_msg_query.clone());
                    for c in 0..4 {
                        ins.push(d.d_forget[c].clone());
                        ins.push(d.d_gain[c].clone());
                    }
                }
                if let Some(rc) = &layer_rc {
                    ins.push(rc.d_router.clone());
                }
                if let Some(el) = &layer_el {
                    ins.push(el.gu_a.clone());
                    ins.push(el.gu_b.clone());
                    ins.push(el.dn_a.clone());
                    ins.push(el.dn_b.clone());
                }
                let metas: Vec<(usize, LoraProj, usize, f64)> =
                    layer_loras.iter().map(|s| (s.layer, s.proj, s.rank, s.alpha)).collect();
                let rc_bias = layer_rc.as_ref().map(|r| r.router_bias.clone());
                let el_meta = layer_el.as_ref().map(|e| (e.layer, e.n_experts, e.rank, e.alpha));
                let counted = Rc::new(Cell::new(false));
                let cnt_buf = Rc::new(RefCell::new(if want_counts { vec![0u64; ne] } else { Vec::new() }));
                let cnt_buf_c = Rc::clone(&cnt_buf);
                let counted_c = Rc::clone(&counted);
                let out = tape.checkpoint(&ins, move |tp, i| {
                    let h0 = &i[0];
                    let blks = &i[1..1 + nb];
                    let mut off = 1 + nb;
                    let mut ls = Vec::with_capacity(metas.len());
                    for &(layer, proj, rank, alpha) in &metas {
                        ls.push(LoraSite {
                            layer,
                            proj,
                            rank,
                            alpha,
                            a: i[off].clone(),
                            b: i[off + 1].clone(),
                        });
                        off += 2;
                    }
                    let prev_slice = if has_prev {
                        let ph = &i[off];
                        let pb = &i[off + 1..off + 1 + npb];
                        off += 1 + npb;
                        Some((ph, pb))
                    } else {
                        None
                    };
                    let cd_opt: Option<LoopCtrlDeltaLayer> = if has_delta {
                        let d_mq = i[off].clone();
                        off += 1;
                        let mut df = Vec::with_capacity(4);
                        let mut dg = Vec::with_capacity(4);
                        for _ in 0..4 {
                            df.push(i[off].clone());
                            dg.push(i[off + 1].clone());
                            off += 2;
                        }
                        Some(LoopCtrlDeltaLayer {
                            layer: il,
                            d_msg_query: d_mq,
                            d_forget: df.try_into().ok().unwrap(),
                            d_gain: dg.try_into().ok().unwrap(),
                        })
                    } else {
                        None
                    };
                    let ms_arr: Option<[Tensor; 4]> = if let Some((prev_h, prev_blks)) = prev_slice {
                        let base_mq = &lay.loop_ctrl.as_ref().expect("loop layer has loop_ctrl").msg_query;
                        let eff_mq = match &cd_opt {
                            Some(d) => tp.op(Op::Add, &[base_mq, &d.d_msg_query])?,
                            None => base_mq.clone(),
                        };
                        let mv = attn_res(tp, prev_blks, prev_h, &eff_mq, cfg.rms_eps)?;
                        Some(mv.try_into().ok().unwrap())
                    } else {
                        None
                    };
                    let rc_opt: Option<RouterCalibLayer> = if has_rc {
                        let dr = i[off].clone();
                        off += 1;
                        Some(RouterCalibLayer {
                            layer: il,
                            d_router: dr,
                            router_bias: rc_bias.clone().unwrap(),
                        })
                    } else {
                        None
                    };
                    let el_opt: Option<ExpertLoraLayer> = if let Some((layer, n_experts, rank, alpha)) = el_meta {
                        let gu_a = i[off].clone();
                        let gu_b = i[off + 1].clone();
                        let dn_a = i[off + 2].clone();
                        let dn_b = i[off + 3].clone();
                        Some(ExpertLoraLayer {
                            layer,
                            n_experts,
                            rank,
                            alpha,
                            gu_a,
                            gu_b,
                            dn_a,
                            dn_b,
                        })
                    } else {
                        None
                    };
                    let record_now = want_counts && !counted_c.replace(true);
                    let res = if record_now {
                        let mut b = cnt_buf_c.borrow_mut();
                        lay.forward_with_all(
                            tp,
                            h0,
                            blks,
                            &cfg,
                            &ls,
                            ms_arr.as_ref(),
                            cd_opt.as_ref(),
                            rc_opt.as_ref(),
                            el_opt.as_ref(),
                            None,
                            Some(b.as_mut_slice()),
                        )?
                    } else {
                        lay.forward_with_all(
                            tp,
                            h0,
                            blks,
                            &cfg,
                            &ls,
                            ms_arr.as_ref(),
                            cd_opt.as_ref(),
                            rc_opt.as_ref(),
                            el_opt.as_ref(),
                            None,
                            None,
                        )?
                    };
                    Ok(vec![res])
                })?;
                if let Some(rs) = router_stats.as_deref_mut() {
                    rs.record(il, ne, &cnt_buf.borrow(), t_seq);
                }
                out[0].clone()
            } else {
                let msgs: Option<[Tensor; 4]> = if pass >= 2 {
                    let (prev_h, prev_blocks) = prev.as_ref().expect("pass >= 2 has prev pass states");
                    let base_mq = &lay.loop_ctrl.as_ref().expect("loop layer has loop_ctrl").msg_query;
                    let eff_mq = match &layer_delta {
                        Some(d) => tape.op(Op::Add, &[base_mq, &d.d_msg_query])?,
                        None => base_mq.clone(),
                    };
                    let mv = attn_res(tape, prev_blocks, prev_h, &eff_mq, cfg.rms_eps)?;
                    Some(mv.try_into().ok().unwrap())
                } else {
                    None
                };
                let mut local_cnt = if want_counts { vec![0u64; ne] } else { Vec::new() };
                let out = lay.forward_with_all(
                    tape,
                    &h,
                    &blocks,
                    &cfg,
                    &layer_loras,
                    msgs.as_ref(),
                    layer_delta.as_ref(),
                    layer_rc.as_ref(),
                    layer_el.as_ref(),
                    None,
                    want_counts.then_some(local_cnt.as_mut_slice()),
                )?;
                if let Some(rs) = router_stats.as_deref_mut() {
                    rs.record(il, ne, &local_cnt, t_seq);
                }
                out
            };
            if il.is_multiple_of(self.cfg.attn_res_block_size) {
                blocks.push(h_prev);
            }
        }
        let mixed = attn_res(tape, &blocks, &h, &self.output_res_query, self.cfg.rms_eps)?.swap_remove(0);
        rms_opt(tape, &mixed, Some(&self.output_norm), self.cfg.rms_eps)
    }

    /// O(1)-VRAM per-visit inference forward with optional `RecutLora`, `LoopCtrlDeltas`,
    /// `RouterCalib`, `ExpertLora`, and `LayerSaliency`.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_from_boundary_eval_o1<D: Device + 'static>(
        &self,
        tape: &mut Tape<D>,
        h_in: &Tensor,
        blocks_in: &[Tensor],
        lora: Option<&RecutLora>,
        loop_deltas: Option<&LoopCtrlDeltas>,
        router_calib: Option<&RouterCalib>,
        expert_lora: Option<&ExpertLora>,
        mut saliency: Option<&mut [LayerSaliency]>,
    ) -> CoreResult<Tensor> {
        let visits = self
            .cfg
            .visits_from(self.start)
            .map_err(crate::core::CoreError::Shape)?;
        let (t, h_dim) = (h_in.shape[0], self.cfg.hidden);
        let mut h_vals: Vec<f32> = tape.read(h_in)?.into_iter().map(|v| v as f32).collect();
        let mut blocks_vals: Vec<Vec<f32>> = Vec::with_capacity(blocks_in.len());
        for b in blocks_in {
            blocks_vals.push(tape.read(b)?.into_iter().map(|v| v as f32).collect());
        }
        tape.end_step()?;

        let mut pre_loop: Option<(Vec<f32>, Vec<Vec<f32>>)> = None;
        let mut prev: Option<(Vec<f32>, Vec<Vec<f32>>)> = None;

        for (il, pass) in visits {
            if pass >= 1 && il == self.cfg.loop_start {
                if pass == 1 {
                    pre_loop = Some((h_vals.clone(), blocks_vals.clone()));
                } else {
                    let (ph, pb) = pre_loop.clone().expect("pass 1 saves pre_loop");
                    let prev_blocks = blocks_vals[pb.len() + 1..].to_vec();
                    prev = Some((std::mem::replace(&mut h_vals, ph), prev_blocks));
                    blocks_vals = pb;
                }
            }
            let h_t = tape.leaf_f32(&unique_name("h"), &[t, h_dim], &h_vals, Life::Step, false)?;
            let mut blk_ts = Vec::with_capacity(blocks_vals.len());
            for bv in &blocks_vals {
                blk_ts.push(tape.leaf_f32(&unique_name("b"), &[t, h_dim], bv, Life::Step, false)?);
            }
            let lay = &self.layers[&il];
            let layer_loras = lora.map(|l| l.layer_sites(il)).unwrap_or_default();
            let layer_delta = loop_deltas.and_then(|d| d.layer(il));
            let layer_rc = router_calib.and_then(|r| r.layer(il));
            let layer_el = expert_lora.and_then(|e| e.layer(il));
            let msgs: Option<[Tensor; 4]> = if pass >= 2 {
                let (prev_h_v, prev_b_vs) = prev.as_ref().expect("pass >= 2 has prev pass states");
                let prev_h_t = tape.leaf_f32(&unique_name("ph"), &[t, h_dim], prev_h_v, Life::Step, false)?;
                let mut pb_ts = Vec::with_capacity(prev_b_vs.len());
                for bv in prev_b_vs {
                    pb_ts.push(tape.leaf_f32(&unique_name("pb"), &[t, h_dim], bv, Life::Step, false)?);
                }
                let base_mq = &lay.loop_ctrl.as_ref().expect("loop layer has loop_ctrl").msg_query;
                let eff_mq = match layer_delta {
                    Some(d) => tape.op(Op::Add, &[base_mq, &d.d_msg_query])?,
                    None => base_mq.clone(),
                };
                let mv = attn_res(tape, &pb_ts, &prev_h_t, &eff_mq, self.cfg.rms_eps)?;
                Some(mv.try_into().ok().unwrap())
            } else {
                None
            };
            let layer_sal = saliency.as_deref_mut().and_then(|s| s.get_mut(il));
            let h_next = lay.forward_with_all(
                tape,
                &h_t,
                &blk_ts,
                &self.cfg,
                &layer_loras,
                msgs.as_ref(),
                layer_delta,
                layer_rc,
                layer_el,
                layer_sal,
                None,
            )?;
            let next_vals: Vec<f32> = tape.read(&h_next)?.into_iter().map(|v| v as f32).collect();
            tape.end_step()?;
            if il.is_multiple_of(self.cfg.attn_res_block_size) {
                blocks_vals.push(h_vals);
            }
            h_vals = next_vals;
        }
        let h_t = tape.leaf_f32(&unique_name("hf"), &[t, h_dim], &h_vals, Life::Step, false)?;
        let mut blk_ts = Vec::with_capacity(blocks_vals.len());
        for bv in &blocks_vals {
            blk_ts.push(tape.leaf_f32(&unique_name("bf"), &[t, h_dim], bv, Life::Step, false)?);
        }
        let mixed = attn_res(tape, &blk_ts, &h_t, &self.output_res_query, self.cfg.rms_eps)?.swap_remove(0);
        rms_opt(tape, &mixed, Some(&self.output_norm), self.cfg.rms_eps)
    }

    /// Forward from cached `(h, blocks)` accumulating optional per-layer REAP + SwiGLU channel
    /// saliency across every visit (including all loop passes).
    ///
    /// Frees step-arena intermediates after every layer visit via `tape.end_step()` while keeping
    /// all persistent layer weights resident, bounding peak step VRAM to O(1 layer visit).
    pub fn forward_from_boundary_with_saliency<D: Device + 'static>(
        &self,
        tape: &mut Tape<D>,
        h_in: &Tensor,
        blocks_in: &[Tensor],
        saliency: Option<&mut [LayerSaliency]>,
    ) -> CoreResult<Tensor> {
        self.forward_from_boundary_eval_o1(tape, h_in, blocks_in, None, None, None, None, saliency)
    }

    /// Forward frozen shared prefix `0 .. start_layer` (including the native middle loop for
    /// `loop_passes` passes) with O(1)-layer step VRAM (`tape.end_step()` per visit), returning
    /// `(h [T, H], blocks: Vec<[T, H]>)` right at the entrance of `start_layer`.
    pub fn forward_prefix_to_boundary<D: Device + 'static>(
        &self,
        tape: &mut Tape<D>,
        h_in: &Tensor,
        start_layer: usize,
        loop_passes: usize,
    ) -> CoreResult<(Vec<f32>, Vec<Vec<f32>>)> {
        if start_layer == 0 || start_layer > self.cfg.n_layers {
            return Err(crate::core::CoreError::Shape(format!(
                "forward_prefix_to_boundary: invalid start_layer {start_layer} for {} layers",
                self.cfg.n_layers
            )));
        }
        if loop_passes == 0 {
            return Err(crate::core::CoreError::Shape(
                "forward_prefix_to_boundary: loop_passes must be >= 1".into(),
            ));
        }
        if self.cfg.is_looped() && start_layer > self.cfg.loop_start && start_layer < self.cfg.loop_end {
            return Err(crate::core::CoreError::Shape(format!(
                "forward_prefix_to_boundary: start_layer {start_layer} splits looped block {}..{}",
                self.cfg.loop_start, self.cfg.loop_end
            )));
        }
        let mut visits = Vec::new();
        if self.cfg.is_looped() && start_layer >= self.cfg.loop_end {
            for il in 0..self.cfg.loop_start {
                visits.push((il, 0usize));
            }
            for pass in 1..=loop_passes {
                for il in self.cfg.loop_start..self.cfg.loop_end {
                    visits.push((il, pass));
                }
            }
            for il in self.cfg.loop_end..start_layer {
                visits.push((il, 0usize));
            }
        } else {
            for il in 0..start_layer {
                visits.push((il, 0usize));
            }
        }

        if h_in.shape.len() != 2 || h_in.shape[1] != self.cfg.hidden {
            return Err(crate::core::CoreError::Shape(format!(
                "forward_prefix_to_boundary: h_in shape {:?} != [T, {}]",
                h_in.shape, self.cfg.hidden
            )));
        }
        let (t, h_dim) = (h_in.shape[0], self.cfg.hidden);
        let mut h_vals: Vec<f32> = tape.read(h_in)?.into_iter().map(|v| v as f32).collect();
        let mut blocks_vals: Vec<Vec<f32>> = Vec::new();
        tape.end_step()?;

        let mut pre_loop: Option<(Vec<f32>, Vec<Vec<f32>>)> = None;
        let mut prev: Option<(Vec<f32>, Vec<Vec<f32>>)> = None;

        for (il, pass) in visits {
            if pass >= 1 && il == self.cfg.loop_start {
                if pass == 1 {
                    pre_loop = Some((h_vals.clone(), blocks_vals.clone()));
                } else {
                    let (ph, pb) = pre_loop.clone().expect("pass 1 saves pre_loop");
                    let prev_blocks = blocks_vals.get(pb.len() + 1..).unwrap_or(&[]).to_vec();
                    prev = Some((std::mem::replace(&mut h_vals, ph), prev_blocks));
                    blocks_vals = pb;
                }
            }
            let lay = self.layers.get(&il).ok_or_else(|| {
                crate::core::CoreError::Shape(format!("forward_prefix_to_boundary: missing layer {il}"))
            })?;
            let step_res: CoreResult<Vec<f32>> = (|| {
                let n = INPUT_SEQ.fetch_add(1, Ordering::Relaxed);
                let h_t = tape.leaf_f32(&format!("ph_in.{n}"), &[t, h_dim], &h_vals, Life::Step, false)?;
                let mut blk_ts = Vec::with_capacity(blocks_vals.len());
                for bv in &blocks_vals {
                    let bn = INPUT_SEQ.fetch_add(1, Ordering::Relaxed);
                    blk_ts.push(tape.leaf_f32(&format!("pb_in.{bn}"), &[t, h_dim], bv, Life::Step, false)?);
                }
                let msgs: Option<[Tensor; 4]> = if pass >= 2 {
                    let (prev_h_v, prev_b_vs) = prev.as_ref().expect("pass >= 2 has prev pass states");
                    let pn = INPUT_SEQ.fetch_add(1, Ordering::Relaxed);
                    let prev_h_t = tape.leaf_f32(&format!("pph.{pn}"), &[t, h_dim], prev_h_v, Life::Step, false)?;
                    let mut pb_ts = Vec::with_capacity(prev_b_vs.len());
                    for bv in prev_b_vs {
                        let pbn = INPUT_SEQ.fetch_add(1, Ordering::Relaxed);
                        pb_ts.push(tape.leaf_f32(&format!("ppb.{pbn}"), &[t, h_dim], bv, Life::Step, false)?);
                    }
                    let base_mq = &lay.loop_ctrl.as_ref().expect("loop layer has loop_ctrl").msg_query;
                    let mv = attn_res(tape, &pb_ts, &prev_h_t, base_mq, self.cfg.rms_eps)?;
                    Some(mv.try_into().ok().unwrap())
                } else {
                    None
                };
                let h_next = lay.forward_with_msgs_saliency(tape, &h_t, &blk_ts, &self.cfg, &[], msgs.as_ref(), None, None)?;
                Ok(tape.read(&h_next)?.into_iter().map(|v| v as f32).collect())
            })();
            let next_vals = match step_res {
                Ok(v) => {
                    tape.end_step()?;
                    v
                }
                Err(e) => {
                    let _ = tape.end_step();
                    return Err(e);
                }
            };
            if il.is_multiple_of(self.cfg.attn_res_block_size) {
                blocks_vals.push(h_vals);
            }
            h_vals = next_vals;
        }
        Ok((h_vals, blocks_vals))
    }

    /// Exact chunked per-token log-probs for `targets` at positions `lo - 1 .. lo - 1 + targets.len()` with `softcap`.
    pub fn turn_logprobs<D: Device + 'static>(
        &self,
        tape: &mut Tape<D>,
        h_norm: &Tensor,
        lo: usize,
        targets: &[u32],
        chunk: usize,
    ) -> CoreResult<Tensor> {
        self.turn_logprobs_with_special(tape, h_norm, lo, targets, chunk, None)
    }

    /// Exact chunked per-token log-probs with optional trainable `SpecialHeadDelta` on vocab rows `[start..end)`.
    pub fn turn_logprobs_with_special<D: Device + 'static>(
        &self,
        tape: &mut Tape<D>,
        h_norm: &Tensor,
        lo: usize,
        targets: &[u32],
        chunk: usize,
        special_head: Option<&SpecialHeadDelta>,
    ) -> CoreResult<Tensor> {
        let n_tgt = targets.len();
        let row_ids: Rc<[u32]> = Rc::from(((lo - 1) as u32..(lo - 1 + n_tgt) as u32).collect::<Vec<_>>());
        let h_slice = tape.op(Op::GetRows { ids: row_ids }, &[h_norm])?;
        let cap = (self.cfg.final_logit_softcap > 0.0).then_some(self.cfg.final_logit_softcap);
        if let Some(sh) = special_head {
            if let Some(delta_t) = sh.delta.as_ref() {
                return tape.op(
                    Op::LeanHeadSpecial {
                        targets: Rc::from(targets.to_vec()),
                        chunk,
                        cap,
                        special_start: sh.start,
                    },
                    &[&h_slice, &self.lm_head, delta_t],
                );
            }
        }
        tape.op(Op::LeanHead { targets: Rc::from(targets.to_vec()), chunk, cap }, &[&h_slice, &self.lm_head])
    }

    /// Exact chunked target log-probs AND optional top-`top_k` `(token_id, logprob)` sparse distribution
    /// per target position (`top_k == 0` fast-paths through `Op::LeanHead` with zero `[c, V]` readback).
    pub fn turn_topk_logprobs<D: Device + 'static>(
        &self,
        tape: &mut Tape<D>,
        h_norm: &Tensor,
        lo: usize,
        targets: &[u32],
        top_k: usize,
        chunk: usize,
    ) -> CoreResult<(Vec<f32>, Vec<Vec<u32>>, Vec<Vec<f32>>)> {
        if lo == 0 || targets.is_empty() {
            return Err(crate::core::CoreError::Shape(format!(
                "turn_topk_logprobs: invalid lo={lo} or empty targets (len={})",
                targets.len()
            )));
        }
        if h_norm.shape.is_empty() || lo - 1 + targets.len() > h_norm.shape[0] {
            return Err(crate::core::CoreError::Shape(format!(
                "turn_topk_logprobs: slice {}..{} exceeds h_norm rows ({:?})",
                lo - 1,
                lo - 1 + targets.len(),
                h_norm.shape
            )));
        }
        let vocab = self.cfg.vocab_unpadded;
        if let Some(&bad) = targets.iter().find(|&&t| (t as usize) >= vocab) {
            return Err(crate::core::CoreError::Shape(format!(
                "turn_topk_logprobs: target token {bad} >= vocab_unpadded ({vocab})"
            )));
        }
        if top_k == 0 {
            let lps_t = self.turn_logprobs(tape, h_norm, lo, targets, chunk.max(1))?;
            let lps: Vec<f32> = tape.read(&lps_t)?.into_iter().map(|v| v as f32).collect();
            return Ok((lps, Vec::new(), Vec::new()));
        }
        let n_tgt = targets.len();
        let k = top_k.min(vocab);
        let c_sz = chunk.clamp(1, 16);
        let cap = (self.cfg.final_logit_softcap > 0.0).then_some(self.cfg.final_logit_softcap);

        let mut target_lps = Vec::with_capacity(n_tgt);
        let mut topk_ids = Vec::with_capacity(n_tgt);
        let mut topk_lps = Vec::with_capacity(n_tgt);

        // Read h_norm slice once so each chunk can free its `[c, V]` logits step buffer cleanly!
        let h_dim = self.cfg.hidden;
        let row_ids: Rc<[u32]> = Rc::from(((lo - 1) as u32..(lo - 1 + n_tgt) as u32).collect::<Vec<_>>());
        let h_slice = tape.op(Op::GetRows { ids: row_ids }, &[h_norm])?;
        let h_vals: Vec<f32> = tape.read(&h_slice)?.into_iter().map(|v| v as f32).collect();
        tape.end_step()?;

        let mut pos = 0usize;
        while pos < n_tgt {
            let len = (n_tgt - pos).min(c_sz);
            let hc = tape.leaf_f32(
                &unique_name("tk_h"),
                &[len, h_dim],
                &h_vals[pos * h_dim..(pos + len) * h_dim],
                Life::Step,
                false,
            )?;
            let mut zt = tape.op(Op::Matmul { ta: false, tb: true }, &[&hc, &self.lm_head])?;
            if let Some(c) = cap {
                zt = tape.op(Op::Softcap { cap: c }, &[&zt])?;
            }
            let z = tape.read(&zt)?;
            tape.end_step()?;

            for bi in 0..len {
                let row = &z[bi * vocab..(bi + 1) * vocab];
                let mx = row.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                let lse = mx + row.iter().map(|&v| (v - mx).exp()).sum::<f64>().ln();
                let tgt = targets[pos + bi] as usize;
                target_lps.push((row[tgt] - lse) as f32);

                let mut top: Vec<(u32, f32)> = Vec::with_capacity(k + 1);
                for (vid, &v) in row.iter().enumerate() {
                    let lp = (v - lse) as f32;
                    if top.len() < k || lp > top[top.len() - 1].1 {
                        let ins_at = top.partition_point(|&(_, x)| x > lp);
                        top.insert(ins_at, (vid as u32, lp));
                        if top.len() > k {
                            top.pop();
                        }
                    }
                }
                topk_ids.push(top.iter().map(|&(id, _)| id).collect());
                topk_lps.push(top.iter().map(|&(_, lp)| lp).collect());
            }
            pos += len;
        }
        Ok((target_lps, topk_ids, topk_lps))
    }
}

// ---------- Layer-by-layer streaming parity & boundary cache ----------

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TopToken {
    pub id: u32,
    pub logit: f32,
    pub logprob: f32,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ParityResult {
    pub n_tokens: usize,
    pub topk: Vec<TopToken>,
}

/// Run ALL 48 layers + head loading ONE layer at a time (`~4 GB` peak RAM) and return top-K logits/logprobs at last token.
pub fn forward_layerwise_parity<D: Device + 'static, F: Fn() -> Result<D, String>>(
    gguf_path: &Path,
    token_ids: &[u32],
    lora_path: Option<&Path>,
    lora_scale: f32,
    top_k: usize,
    make_dev: F,
) -> Result<ParityResult, String> {
    let cfg = RecutConfig::from_gguf_path(gguf_path)?;
    let pack = GgufPack::open(&[gguf_path.to_path_buf()])?;
    let folded = match lora_path {
        Some(p) => Some(load_folded_lora(p, lora_scale)?),
        None => None,
    };
    let t = token_ids.len();
    let h_dim = cfg.hidden;

    // 1. Embed + token_embd_norm (then drop embedding table immediately!)
    let mut h_vals: Vec<f64> = {
        let mut tape = Tape::new(make_dev()?);
        let emb_raw = pack.dequant_f32("token_embd.weight")?;
        let norm_w = pack.dequant_f32("token_embd_norm.weight")?;
        let mut gathered = Vec::with_capacity(t * h_dim);
        for &tid in token_ids {
            let off = (tid as usize) * h_dim;
            if off + h_dim > emb_raw.len() {
                return Err(format!("token id {tid} out of vocab bounds"));
            }
            gathered.extend(emb_raw[off..off + h_dim].iter().map(|&v| v as f64));
        }
        let x0 = tape.input("emb", &[t, h_dim], DType::F32, &gathered).map_err(|e| e.to_string())?;
        let nw = upload_f32(&mut tape, "token_embd_norm.weight", &[h_dim], &norm_w)?;
        let xn = rms_opt(&mut tape, &x0, Some(&nw), cfg.rms_eps).map_err(|e| e.to_string())?;
        tape.read(&xn).map_err(|e| e.to_string())?
    };

    // 2. All visits (handles both 48L non-looped Inkwell AND 24L x 3-pass looped Vellum), 1 layer resident at a time
    let mut blocks_vals: Vec<Vec<f64>> = Vec::new();
    let mut pre_loop_vals: Option<(Vec<f64>, Vec<Vec<f64>>)> = None;
    let mut prev_vals: Option<(Vec<f64>, Vec<Vec<f64>>)> = None;
    for (il, pass) in cfg.visits() {
        if pass >= 1 && il == cfg.loop_start {
            if pass == 1 {
                pre_loop_vals = Some((h_vals.clone(), blocks_vals.clone()));
            } else {
                let (ph, pb) = pre_loop_vals.clone().expect("pass 1 saved pre_loop");
                let prev_b = blocks_vals[pb.len() + 1..].to_vec();
                prev_vals = Some((std::mem::replace(&mut h_vals, ph), prev_b));
                blocks_vals = pb;
            }
        }
        let mut tape = Tape::new(make_dev()?);
        let layer = load_layer(&pack, &cfg, il, folded.as_ref(), &mut tape)?;
        let h_t = tape.input("h", &[t, h_dim], DType::F32, &h_vals).map_err(|e| e.to_string())?;
        let mut blk_ts = Vec::with_capacity(blocks_vals.len());
        for (bi, bv) in blocks_vals.iter().enumerate() {
            blk_ts.push(tape.input(&format!("b{bi}"), &[t, h_dim], DType::F32, bv).map_err(|e| e.to_string())?);
        }
        let msgs: Option<[Tensor; 4]> = if pass >= 2 {
            let (prev_h_v, prev_b_vs) = prev_vals.as_ref().expect("pass >= 2 has prev");
            let prev_h_t = tape.input("ph", &[t, h_dim], DType::F32, prev_h_v).map_err(|e| e.to_string())?;
            let mut pb_ts = Vec::with_capacity(prev_b_vs.len());
            for (bi, bv) in prev_b_vs.iter().enumerate() {
                pb_ts.push(tape.input(&format!("pb{bi}"), &[t, h_dim], DType::F32, bv).map_err(|e| e.to_string())?);
            }
            let mq = &layer.loop_ctrl.as_ref().expect("loop layer has loop_ctrl").msg_query;
            let mv = attn_res(&mut tape, &pb_ts, &prev_h_t, mq, cfg.rms_eps).map_err(|e| e.to_string())?;
            Some(mv.try_into().ok().unwrap())
        } else {
            None
        };
        let h_next = layer
            .forward_with_msgs(&mut tape, &h_t, &blk_ts, &cfg, &[], msgs.as_ref(), None)
            .map_err(|e| e.to_string())?;
        let next_vals = tape.read(&h_next).map_err(|e| e.to_string())?;
        if il.is_multiple_of(cfg.attn_res_block_size) {
            blocks_vals.push(h_vals);
        }
        h_vals = next_vals;
    }

    // 3. Final output_res_query + output_norm + lm_head at last token only
    let logits: Vec<f32> = {
        let mut tape = Tape::new(make_dev()?);
        let h_t = tape.input("h", &[t, h_dim], DType::F32, &h_vals).map_err(|e| e.to_string())?;
        let mut blk_ts = Vec::with_capacity(blocks_vals.len());
        for (bi, bv) in blocks_vals.iter().enumerate() {
            blk_ts.push(tape.input(&format!("b{bi}"), &[t, h_dim], DType::F32, bv).map_err(|e| e.to_string())?);
        }
        let orq = upload_f32(&mut tape, "output_res_query.weight", &[1, h_dim], &pack.dequant_f32("output_res_query.weight")?)?;
        let on = upload_f32(&mut tape, "output_norm.weight", &[h_dim], &pack.dequant_f32("output_norm.weight")?)?;
        let mixed = attn_res(&mut tape, &blk_ts, &h_t, &orq, cfg.rms_eps).map_err(|e| e.to_string())?.swap_remove(0);
        let normed = rms_opt(&mut tape, &mixed, Some(&on), cfg.rms_eps).map_err(|e| e.to_string())?;
        let last = tape.op(Op::GetRows { ids: ids_rc([t - 1]) }, &[&normed]).map_err(|e| e.to_string())?;
        let mut head = pack.dequant_f32("output.weight")?;
        head.truncate(cfg.vocab_unpadded * h_dim);
        let head_t = upload_f32(&mut tape, "output.weight", &[cfg.vocab_unpadded, h_dim], &head)?;
        let z = tape.op(Op::Matmul { ta: false, tb: true }, &[&last, &head_t]).map_err(|e| e.to_string())?;
        let z = if cfg.final_logit_softcap > 0.0 {
            tape.op(Op::Softcap { cap: cfg.final_logit_softcap }, &[&z]).map_err(|e| e.to_string())?
        } else {
            z
        };
        tape.read(&z).map_err(|e| e.to_string())?.into_iter().map(|v| v as f32).collect()
    };

    // Exact log-softmax over unpadded vocab
    let max_l = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let lse = max_l + logits.iter().map(|&v| ((v - max_l) as f64).exp()).sum::<f64>().ln() as f32;
    let mut idx: Vec<usize> = (0..logits.len()).collect();
    idx.sort_by(|&a, &b| logits[b].total_cmp(&logits[a]));
    let topk = idx[..top_k.min(idx.len())]
        .iter()
        .map(|&i| TopToken { id: i as u32, logit: logits[i], logprob: logits[i] - lse })
        .collect();
    Ok(ParityResult { n_tokens: t, topk })
}

// ---------- Boundary cache file format (`[h, b0, ..., b_{nb-1}]` concatenated f32) ----------

pub fn boundary_cache_path(cache_dir: &Path, row_id: usize) -> PathBuf {
    cache_dir.join(format!("row-{row_id:06}.f32"))
}

pub fn save_boundary_f32(path: &Path, h: &[f32], blocks: &[Vec<f32>]) -> Result<(), String> {
    if let Some(p) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
        fs::create_dir_all(p).map_err(|e| e.to_string())?;
    }
    let tmp = path.with_extension("f32.tmp");
    {
        let f = File::create(&tmp).map_err(|e| e.to_string())?;
        let mut w = BufWriter::with_capacity(4 << 20, f);
        for v in h {
            w.write_all(&v.to_le_bytes()).map_err(|e| e.to_string())?;
        }
        for b in blocks {
            for v in b {
                w.write_all(&v.to_le_bytes()).map_err(|e| e.to_string())?;
            }
        }
        w.flush().map_err(|e| e.to_string())?;
        w.into_inner().map_err(|e| e.to_string())?.sync_all().map_err(|e| e.to_string())?;
    }
    fs::rename(&tmp, path).map_err(|e| e.to_string())
}

pub fn load_boundary_f64(path: &Path, t: usize, hidden: usize, n_blocks: usize) -> Result<(Vec<f64>, Vec<Vec<f64>>), String> {
    let bytes = fs::read(path).map_err(|e| format!("read cache {}: {e}", path.display()))?;
    let stride = t * hidden;
    let expected = (1 + n_blocks) * stride * 4;
    if bytes.len() != expected {
        return Err(format!("cache {}: {} bytes, expected {expected}", path.display(), bytes.len()));
    }
    let read_chunk = |idx: usize| -> Vec<f64> {
        let base = idx * stride * 4;
        bytes[base..base + stride * 4]
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]) as f64)
            .collect()
    };
    let h = read_chunk(0);
    let blocks = (0..n_blocks).map(|bi| read_chunk(1 + bi)).collect();
    Ok((h, blocks))
}

/// Layer-outer boundary cache builder for `0..start` (`~4 GB` peak RAM, reads each GGUF layer once).
pub fn build_boundary_cache<D: Device + 'static, F: Fn() -> Result<D, String>>(
    gguf_path: &Path,
    rows: &[SitRow],
    start: usize,
    cache_dir: &Path,
    make_dev: F,
) -> Result<usize, String> {
    let cfg = RecutConfig::from_gguf_path(gguf_path)?;
    let nb_final = cfg.blocks_before(start);
    fs::create_dir_all(cache_dir).map_err(|e| e.to_string())?;

    // Filter rows that still need caching
    let mut todo: Vec<(usize, Vec<u32>)> = Vec::new();
    for r in rows {
        let (full, _) = r.resolved()?;
        let p = boundary_cache_path(cache_dir, r.row);
        let want = (1 + nb_final) * full.len() * cfg.hidden * 4;
        if p.is_file() && fs::metadata(&p).map(|m| m.len() as usize).unwrap_or(0) == want {
            continue;
        }
        todo.push((r.row, full));
    }
    if todo.is_empty() {
        return Ok(0);
    }

    let pack = GgufPack::open(&[gguf_path.to_path_buf()])?;
    let h_dim = cfg.hidden;
    let total_toks: usize = todo.iter().map(|(_, ids)| ids.len()).sum();
    eprintln!(
        "[recut-cache] caching {} rows ({total_toks} tokens) through layers 0..{start} ({nb_final} attn_res blocks)...",
        todo.len()
    );

    // 1. Embed all todo rows (stream through token_embd.weight once, then drop)
    let mut states_h: Vec<Vec<f32>> = Vec::with_capacity(todo.len());
    let mut states_b: Vec<Vec<Vec<f32>>> = vec![Vec::with_capacity(nb_final); todo.len()];
    {
        let mut tape = Tape::new(make_dev()?);
        let emb_raw = pack.dequant_f32("token_embd.weight")?;
        let norm_w = upload_f32(&mut tape, "token_embd_norm.weight", &[h_dim], &pack.dequant_f32("token_embd_norm.weight")?)?;
        for (_, full) in &todo {
            let t = full.len();
            let mut g = Vec::with_capacity(t * h_dim);
            for &tid in full {
                let off = (tid as usize) * h_dim;
                if off + h_dim > emb_raw.len() {
                    return Err(format!("token id {tid} out of vocab bounds"));
                }
                g.extend(emb_raw[off..off + h_dim].iter().map(|&v| v as f64));
            }
            let x0 = tape.input("emb", &[t, h_dim], DType::F32, &g).map_err(|e| e.to_string())?;
            let xn = rms_opt(&mut tape, &x0, Some(&norm_w), cfg.rms_eps).map_err(|e| e.to_string())?;
            let vals: Vec<f32> = tape.read(&xn).map_err(|e| e.to_string())?.into_iter().map(|v| v as f32).collect();
            tape.end_step().map_err(|e| e.to_string())?;
            states_h.push(vals);
        }
    }

    // 2. Layer-outer: load 1 layer at a time, advance every row through `visits_before(start)`, drop layer
    let pre_visits = cfg.visits_before(start)?;
    let mut pre_loop_states: Vec<Option<(Vec<f32>, Vec<Vec<f32>>)>> = vec![None; todo.len()];
    let mut prev_states: Vec<Option<(Vec<f32>, Vec<Vec<f32>>)>> = vec![None; todo.len()];
    for (vi, &(il, pass)) in pre_visits.iter().enumerate() {
        let t0 = std::time::Instant::now();
        let mut tape = Tape::new(make_dev()?);
        let layer = load_layer(&pack, &cfg, il, None, &mut tape)?;
        for ri in 0..todo.len() {
            if pass >= 1 && il == cfg.loop_start {
                if pass == 1 {
                    pre_loop_states[ri] = Some((states_h[ri].clone(), states_b[ri].clone()));
                } else {
                    let (ph, pb) = pre_loop_states[ri].clone().expect("pass 1 saved pre_loop");
                    let prev_b = states_b[ri][pb.len() + 1..].to_vec();
                    prev_states[ri] = Some((std::mem::replace(&mut states_h[ri], ph), prev_b));
                    states_b[ri] = pb;
                }
            }
            let t = todo[ri].1.len();
            let h_f64: Vec<f64> = states_h[ri].iter().map(|&v| v as f64).collect();
            let h_t = tape.input("h", &[t, h_dim], DType::F32, &h_f64).map_err(|e| e.to_string())?;
            let mut blk_ts = Vec::with_capacity(states_b[ri].len());
            for (bi, bv) in states_b[ri].iter().enumerate() {
                let bf64: Vec<f64> = bv.iter().map(|&v| v as f64).collect();
                blk_ts.push(tape.input(&format!("b{bi}"), &[t, h_dim], DType::F32, &bf64).map_err(|e| e.to_string())?);
            }
            let msgs: Option<[Tensor; 4]> = if pass >= 2 {
                let (ph_v, pb_vs) = prev_states[ri].as_ref().expect("pass >= 2 has prev");
                let ph_f64: Vec<f64> = ph_v.iter().map(|&v| v as f64).collect();
                let ph_t = tape.input("ph", &[t, h_dim], DType::F32, &ph_f64).map_err(|e| e.to_string())?;
                let mut pb_ts = Vec::with_capacity(pb_vs.len());
                for (bi, bv) in pb_vs.iter().enumerate() {
                    let bf64: Vec<f64> = bv.iter().map(|&v| v as f64).collect();
                    pb_ts.push(tape.input(&format!("pb{bi}"), &[t, h_dim], DType::F32, &bf64).map_err(|e| e.to_string())?);
                }
                let mq = &layer.loop_ctrl.as_ref().expect("loop layer has loop_ctrl").msg_query;
                let mv = attn_res(&mut tape, &pb_ts, &ph_t, mq, cfg.rms_eps).map_err(|e| e.to_string())?;
                Some(mv.try_into().ok().unwrap())
            } else {
                None
            };
            let out = layer
                .forward_with_msgs(&mut tape, &h_t, &blk_ts, &cfg, &[], msgs.as_ref(), None)
                .map_err(|e| e.to_string())?;
            let next_h: Vec<f32> = tape.read(&out).map_err(|e| e.to_string())?.into_iter().map(|v| v as f32).collect();
            tape.end_step().map_err(|e| e.to_string())?;
            if il.is_multiple_of(cfg.attn_res_block_size) {
                states_b[ri].push(std::mem::replace(&mut states_h[ri], next_h));
            } else {
                states_h[ri] = next_h;
            }
        }
        eprintln!("[recut-cache] visit {:02}/{} (L{il:02} p{pass}) done in {:.1}s", vi + 1, pre_visits.len(), t0.elapsed().as_secs_f64());
    }

    // 3. Persist each row atomically
    for (ri, (row_id, _)) in todo.iter().enumerate() {
        save_boundary_f32(&boundary_cache_path(cache_dir, *row_id), &states_h[ri], &states_b[ri])?;
    }
    Ok(todo.len())
}

/// Summary from layer-outer exact teacher log-prob scoring (for clamped-at-zero OPD).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TeacherScoreSummary {
    pub rows: usize,
    pub turn_tokens: usize,
    pub mean_lp_teacher: f64,
    pub out_jsonl: String,
}

/// Score exact per-token teacher log-probs over every row's turn tokens using a frozen Inkling-2 teacher GGUF
/// Score exact per-token teacher log-probabilities on all rows using a frozen same-tokenizer teacher GGUF
/// layer-by-layer (`~4 GiB` peak RAM on Metal/CPU) and write `out_jsonl` with `teacher_lp` populated.
pub fn score_teacher_logprobs_layerwise<D: Device + 'static, F: Fn() -> Result<D, String>>(
    teacher_gguf: &Path,
    rows: &[SitRow],
    out_jsonl: &Path,
    lean_head_chunk: usize,
    make_dev: F,
) -> Result<TeacherScoreSummary, String> {
    let cfg = RecutConfig::from_gguf_path(teacher_gguf)?;
    let pack = GgufPack::open(&[teacher_gguf.to_path_buf()])?;
    let h_dim = cfg.hidden;
    let resolved: Vec<(Vec<u32>, usize)> = rows.iter().map(|r| r.resolved()).collect::<Result<_, _>>()?;
    let total_toks: usize = resolved.iter().map(|(f, _)| f.len()).sum();
    eprintln!(
        "[recut-score-teacher] scoring {} rows ({total_toks} tokens) through {} visits of {}...",
        rows.len(),
        cfg.visits().len(),
        teacher_gguf.display()
    );

    let mut states_h: Vec<Vec<f32>> = Vec::with_capacity(rows.len());
    let mut states_b: Vec<Vec<Vec<f32>>> = vec![Vec::new(); rows.len()];
    {
        let mut tape = Tape::new(make_dev()?);
        let emb_raw = pack.dequant_f32("token_embd.weight")?;
        let norm_w = upload_f32(&mut tape, "token_embd_norm.weight", &[h_dim], &pack.dequant_f32("token_embd_norm.weight")?)?;
        for (full, _) in &resolved {
            let t = full.len();
            let mut g = Vec::with_capacity(t * h_dim);
            for &tid in full {
                let off = (tid as usize) * h_dim;
                if off + h_dim > emb_raw.len() {
                    return Err(format!("token id {tid} out of vocab bounds"));
                }
                g.extend(emb_raw[off..off + h_dim].iter().map(|&v| v as f64));
            }
            let x0 = tape.input("emb", &[t, h_dim], DType::F32, &g).map_err(|e| e.to_string())?;
            let xn = rms_opt(&mut tape, &x0, Some(&norm_w), cfg.rms_eps).map_err(|e| e.to_string())?;
            let vals: Vec<f32> = tape.read(&xn).map_err(|e| e.to_string())?.into_iter().map(|v| v as f32).collect();
            tape.end_step().map_err(|e| e.to_string())?;
            states_h.push(vals);
        }
    }

    let visits = cfg.visits();
    let mut pre_loop_states: Vec<Option<(Vec<f32>, Vec<Vec<f32>>)>> = vec![None; rows.len()];
    let mut prev_states: Vec<Option<(Vec<f32>, Vec<Vec<f32>>)>> = vec![None; rows.len()];
    for (vi, &(il, pass)) in visits.iter().enumerate() {
        let t0 = std::time::Instant::now();
        let mut tape = Tape::new(make_dev()?);
        let layer = load_layer(&pack, &cfg, il, None, &mut tape)?;
        for ri in 0..rows.len() {
            if pass >= 1 && il == cfg.loop_start {
                if pass == 1 {
                    pre_loop_states[ri] = Some((states_h[ri].clone(), states_b[ri].clone()));
                } else {
                    let (ph, pb) = pre_loop_states[ri].clone().expect("pass 1 saved pre_loop");
                    let prev_b = states_b[ri][pb.len() + 1..].to_vec();
                    prev_states[ri] = Some((std::mem::replace(&mut states_h[ri], ph), prev_b));
                    states_b[ri] = pb;
                }
            }
            let t = resolved[ri].0.len();
            let h_f64: Vec<f64> = states_h[ri].iter().map(|&v| v as f64).collect();
            let h_t = tape.input("h", &[t, h_dim], DType::F32, &h_f64).map_err(|e| e.to_string())?;
            let mut blk_ts = Vec::with_capacity(states_b[ri].len());
            for (bi, bv) in states_b[ri].iter().enumerate() {
                let bf64: Vec<f64> = bv.iter().map(|&v| v as f64).collect();
                blk_ts.push(tape.input(&format!("b{bi}"), &[t, h_dim], DType::F32, &bf64).map_err(|e| e.to_string())?);
            }
            let msgs: Option<[Tensor; 4]> = if pass >= 2 {
                let (ph_v, pb_vs) = prev_states[ri].as_ref().expect("pass >= 2 has prev");
                let ph_f64: Vec<f64> = ph_v.iter().map(|&v| v as f64).collect();
                let ph_t = tape.input("ph", &[t, h_dim], DType::F32, &ph_f64).map_err(|e| e.to_string())?;
                let mut pb_ts = Vec::with_capacity(pb_vs.len());
                for (bi, bv) in pb_vs.iter().enumerate() {
                    let bf64: Vec<f64> = bv.iter().map(|&v| v as f64).collect();
                    pb_ts.push(tape.input(&format!("pb{bi}"), &[t, h_dim], DType::F32, &bf64).map_err(|e| e.to_string())?);
                }
                let mq = &layer.loop_ctrl.as_ref().expect("loop layer has loop_ctrl").msg_query;
                let mv = attn_res(&mut tape, &pb_ts, &ph_t, mq, cfg.rms_eps).map_err(|e| e.to_string())?;
                Some(mv.try_into().ok().unwrap())
            } else {
                None
            };
            let out = layer
                .forward_with_msgs(&mut tape, &h_t, &blk_ts, &cfg, &[], msgs.as_ref(), None)
                .map_err(|e| e.to_string())?;
            let next_h: Vec<f32> = tape.read(&out).map_err(|e| e.to_string())?.into_iter().map(|v| v as f32).collect();
            tape.end_step().map_err(|e| e.to_string())?;
            if il.is_multiple_of(cfg.attn_res_block_size) {
                states_b[ri].push(std::mem::replace(&mut states_h[ri], next_h));
            } else {
                states_h[ri] = next_h;
            }
        }
        if (vi + 1) % 6 == 0 || vi + 1 == visits.len() {
            eprintln!("[recut-score-teacher] visit {:02}/{} (L{il:02} p{pass}) done in {:.1}s", vi + 1, visits.len(), t0.elapsed().as_secs_f64());
        }
    }

    // Final output_res_query + output_norm + LeanHead per row
    if let Some(p) = out_jsonl.parent().filter(|p| !p.as_os_str().is_empty()) {
        fs::create_dir_all(p).map_err(|e| e.to_string())?;
    }
    let tmp = out_jsonl.with_extension("jsonl.tmp");
    let mut sum_lp = 0.0f64;
    let mut sum_toks = 0usize;
    {
        let mut tape = Tape::new(make_dev()?);
        let orq = upload_f32(&mut tape, "output_res_query.weight", &[1, h_dim], &pack.dequant_f32("output_res_query.weight")?)?;
        let on = upload_f32(&mut tape, "output_norm.weight", &[h_dim], &pack.dequant_f32("output_norm.weight")?)?;
        let mut head = pack.dequant_f32("output.weight")?;
        head.truncate(cfg.vocab_unpadded * h_dim);
        let head_t = upload_f32(&mut tape, "output.weight", &[cfg.vocab_unpadded, h_dim], &head)?;
        let cap = (cfg.final_logit_softcap > 0.0).then_some(cfg.final_logit_softcap);

        let f = File::create(&tmp).map_err(|e| e.to_string())?;
        let mut w = BufWriter::new(f);
        for (ri, r) in rows.iter().enumerate() {
            let (full, lo) = &resolved[ri];
            let tgt = &full[*lo..];
            let t = full.len();
            let h_f64: Vec<f64> = states_h[ri].iter().map(|&v| v as f64).collect();
            let h_t = tape.input("sh", &[t, h_dim], DType::F32, &h_f64).map_err(|e| e.to_string())?;
            let mut blk_ts = Vec::with_capacity(states_b[ri].len());
            for (bi, bv) in states_b[ri].iter().enumerate() {
                let bf64: Vec<f64> = bv.iter().map(|&v| v as f64).collect();
                blk_ts.push(tape.input(&format!("sb{bi}"), &[t, h_dim], DType::F32, &bf64).map_err(|e| e.to_string())?);
            }
            let mixed = attn_res(&mut tape, &blk_ts, &h_t, &orq, cfg.rms_eps).map_err(|e| e.to_string())?.swap_remove(0);
            let normed = rms_opt(&mut tape, &mixed, Some(&on), cfg.rms_eps).map_err(|e| e.to_string())?;
            let row_ids: Rc<[u32]> = Rc::from(((lo - 1) as u32..(lo - 1 + tgt.len()) as u32).collect::<Vec<_>>());
            let h_slice = tape.op(Op::GetRows { ids: row_ids }, &[&normed]).map_err(|e| e.to_string())?;
            let lp_t = tape
                .op(Op::LeanHead { targets: Rc::from(tgt.to_vec()), chunk: lean_head_chunk, cap }, &[&h_slice, &head_t])
                .map_err(|e| e.to_string())?;
            let lps: Vec<f32> = tape.read(&lp_t).map_err(|e| e.to_string())?.into_iter().map(|v| v as f32).collect();
            tape.end_step().map_err(|e| e.to_string())?;

            sum_lp += lps.iter().map(|&v| v as f64).sum::<f64>();
            sum_toks += lps.len();
            let mut r_out = r.clone();
            r_out.teacher_lp = Some(lps);
            writeln!(w, "{}", serde_json::to_string(&r_out).map_err(|e| e.to_string())?).map_err(|e| e.to_string())?;
        }
        w.flush().map_err(|e| e.to_string())?;
    }
    fs::rename(&tmp, out_jsonl).map_err(|e| e.to_string())?;
    Ok(TeacherScoreSummary {
        rows: rows.len(),
        turn_tokens: sum_toks,
        mean_lp_teacher: sum_lp / sum_toks.max(1) as f64,
        out_jsonl: out_jsonl.display().to_string(),
    })
}

// ---------- Tail-resident LoRA sit driver ----------

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RecutSitConfig {
    pub tail_start: usize,
    pub lora_start: usize,
    pub lora_end: usize,
    pub targets: String,
    pub rank: usize,
    pub alpha: f64,
    pub epochs: usize,
    pub grad_accum: usize,
    pub lr: f64,
    pub beta2: f64,
    pub constant_lr: bool,
    pub no_shuffle: bool,
    #[serde(rename = "clamp", alias = "weight_clip")]
    pub weight_clip: f32,
    pub warmup_steps: u64,
    pub max_grad_norm: f64,
    pub lean_head_chunk: usize,
    pub seed: u64,
    pub checkpoint_layers: bool,
    /// Clamped-at-zero OPD weight (`adv_t = max(lp_T - lp_S, 0)`) when `SitRow.teacher_lp` is present.
    #[serde(default)]
    pub opd_weight: f64,
    /// Direct CE anchor weight beside OPD (default `1.0`; e.g. `0.15` when `opd_weight = 1.0`).
    #[serde(default = "default_ce_weight")]
    pub ce_weight: f64,
    /// Optional native loop-controller delta range `[loop_ctrl_start..loop_ctrl_end)` (empty = disabled).
    #[serde(default)]
    pub loop_ctrl_start: usize,
    #[serde(default)]
    pub loop_ctrl_end: usize,
    /// Optional separate peak LR for `LoopCtrlDeltas` (`0.0` = same as `lr`).
    #[serde(default)]
    pub loop_lr: f64,
    /// Optional inclusive start vocab row for trainable `SpecialHeadDelta` (disabled when `start >= end`).
    #[serde(default)]
    pub special_head_start: usize,
    /// Optional exclusive end vocab row for trainable `SpecialHeadDelta` (`0` = disabled).
    #[serde(default)]
    pub special_head_end: usize,
    /// Optional separate peak LR for `SpecialHeadDelta` (`0.0` = same as `lr`).
    #[serde(default)]
    pub special_head_lr: f64,
}

fn default_ce_weight() -> f64 {
    1.0
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct EpochRecord {
    pub epoch: usize,
    pub opt_step: u64,
    pub train_ce: f64,
    pub val_ce: f64,
    #[serde(default)]
    pub val_opd_adv: f64,
    pub adapter_path: String,
    pub adapter_sha256: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub loop_deltas_path: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub loop_deltas_sha256: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub special_head_path: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub special_head_sha256: Option<String>,
}

#[allow(clippy::too_many_arguments)]
fn eval_metrics<D: Device + 'static>(
    tail: &RecutTail,
    lora: Option<&RecutLora>,
    loop_deltas: Option<&LoopCtrlDeltas>,
    special_head: Option<&SpecialHeadDelta>,
    tape: &mut Tape<D>,
    rows: &[SitRow],
    cache_dir: &Path,
    chunk: usize,
) -> Result<(f64, f64, bool), String> {
    if rows.is_empty() {
        return Ok((0.0, 0.0, false));
    }
    let nb = tail.cfg.blocks_before(tail.start);
    let mut sum_nll = 0.0f64;
    let mut sum_adv = 0.0f64;
    let mut sum_toks = 0usize;
    let mut sum_opd_toks = 0usize;
    for r in rows {
        let (full, lo) = r.resolved()?;
        let tgt = &full[lo..];
        let (h_v, b_vs) = load_boundary_f64(&boundary_cache_path(cache_dir, r.row), full.len(), tail.cfg.hidden, nb)?;
        let h_t = tape.input("ev_h", &[full.len(), tail.cfg.hidden], DType::F32, &h_v).map_err(|e| e.to_string())?;
        let mut b_ts = Vec::with_capacity(nb);
        for (bi, bv) in b_vs.iter().enumerate() {
            b_ts.push(tape.input(&format!("ev_b{bi}"), &[full.len(), tail.cfg.hidden], DType::F32, bv).map_err(|e| e.to_string())?);
        }
        let h_norm = tail
            .forward_from_boundary_with_loop(tape, &h_t, &b_ts, lora, loop_deltas, true)
            .map_err(|e| e.to_string())?;
        let lp_t = tail
            .turn_logprobs_with_special(tape, &h_norm, lo, tgt, chunk, special_head)
            .map_err(|e| e.to_string())?;
        let lps = tape.read(&lp_t).map_err(|e| e.to_string())?;
        sum_nll += -lps.iter().sum::<f64>();
        sum_toks += tgt.len();
        if let Some(tlp) = r.teacher_lp.as_ref() {
            if tlp.len() == tgt.len() {
                for (&ls, &lt) in lps.iter().zip(tlp.iter()) {
                    if !lt.is_finite() {
                        return Err(format!("row {}: non-finite teacher_lp {lt}", r.row));
                    }
                    sum_adv += clamped_advantage(lt, ls as f32) as f64;
                }
                sum_opd_toks += tgt.len();
            }
        }
        tape.end_step().map_err(|e| e.to_string())?;
    }
    Ok((
        sum_nll / sum_toks.max(1) as f64,
        if sum_opd_toks > 0 { sum_adv / sum_opd_toks as f64 } else { 0.0 },
        sum_opd_toks > 0,
    ))
}

/// Run multi-epoch LoRA sit on `tail` (`[tail_start..n_layers) + head`), returning all epoch checkpoints.
pub fn run_lora_sit<D: Device + 'static>(
    tail: &RecutTail,
    lora: &RecutLora,
    tape: &mut Tape<D>,
    train_rows: &[SitRow],
    val_rows: &[SitRow],
    cache_dir: &Path,
    out_dir: &Path,
    cfg: &RecutSitConfig,
) -> Result<Vec<EpochRecord>, String> {
    let empty_loop = LoopCtrlDeltas::empty();
    run_sit_with_loop(tail, lora, &empty_loop, tape, train_rows, val_rows, cache_dir, out_dir, cfg)
}

/// Unified sit driver supporting attention `RecutLora`, native `LoopCtrlDeltas`, and exact clamped-at-zero OPD (`teacher_lp`).
#[allow(clippy::too_many_arguments)]
pub fn run_sit_with_loop<D: Device + 'static>(
    tail: &RecutTail,
    lora: &RecutLora,
    loop_deltas: &LoopCtrlDeltas,
    tape: &mut Tape<D>,
    train_rows: &[SitRow],
    val_rows: &[SitRow],
    cache_dir: &Path,
    out_dir: &Path,
    cfg: &RecutSitConfig,
) -> Result<Vec<EpochRecord>, String> {
    let empty_special = SpecialHeadDelta::empty();
    run_sit_all(tail, lora, loop_deltas, &empty_special, tape, train_rows, val_rows, cache_dir, out_dir, cfg)
}

/// Unified sit driver supporting attention `RecutLora`, native `LoopCtrlDeltas`, trainable
/// `SpecialHeadDelta` (`output.weight` rows `[start..end)`), and exact clamped-at-zero OPD (`teacher_lp`).
#[allow(clippy::too_many_arguments)]
pub fn run_sit_all<D: Device + 'static>(
    tail: &RecutTail,
    lora: &RecutLora,
    loop_deltas: &LoopCtrlDeltas,
    special_head: &SpecialHeadDelta,
    tape: &mut Tape<D>,
    train_rows: &[SitRow],
    val_rows: &[SitRow],
    cache_dir: &Path,
    out_dir: &Path,
    cfg: &RecutSitConfig,
) -> Result<Vec<EpochRecord>, String> {
    fs::create_dir_all(out_dir).map_err(|e| e.to_string())?;
    let lora_params = lora.param_tensors();
    let loop_params = loop_deltas.param_tensors();
    let special_params = special_head.param_tensors();
    let n_lora_p = lora_params.len();
    let n_loop_p = loop_params.len();
    let n_special_p = special_params.len();
    if n_lora_p == 0 && n_loop_p == 0 && n_special_p == 0 {
        return Err("REFUSED run_sit_all: none of LoRA, LoopCtrlDeltas, or SpecialHeadDelta has trainable parameters".into());
    }
    let lora_sizes: Vec<usize> = lora_params.iter().map(|t| t.numel()).collect();
    let loop_sizes: Vec<usize> = loop_params.iter().map(|t| t.numel()).collect();
    let special_sizes: Vec<usize> = special_params.iter().map(|t| t.numel()).collect();
    let mut opt_lora = AdamW::new(&lora_sizes);
    opt_lora.b2 = cfg.beta2;
    let mut opt_loop = AdamW::new(&loop_sizes);
    opt_loop.b2 = cfg.beta2;
    let mut opt_special = AdamW::new(&special_sizes);
    opt_special.b2 = cfg.beta2;

    let mut params = Vec::with_capacity(n_lora_p + n_loop_p + n_special_p);
    params.extend(lora_params);
    params.extend(loop_params);
    params.extend(special_params);
    let sizes: Vec<usize> = params.iter().map(|t| t.numel()).collect();

    let nb = tail.cfg.blocks_before(tail.start);
    let accum = cfg.grad_accum.max(1);
    let steps_per_epoch = train_rows.len().div_ceil(accum) as u64;
    let total_steps = (steps_per_epoch * cfg.epochs as u64).max(1);
    let use_loop = !loop_deltas.is_empty();
    let use_lora = !lora.sites.is_empty();
    let use_special = !special_head.is_empty();
    let eff_loop_lr = if cfg.loop_lr > 0.0 { cfg.loop_lr } else { cfg.lr };
    let eff_special_lr = if cfg.special_head_lr > 0.0 { cfg.special_head_lr } else { cfg.lr };

    if !cfg.opd_weight.is_finite() || cfg.opd_weight < 0.0 || !cfg.ce_weight.is_finite() || cfg.ce_weight < 0.0 {
        return Err(format!("invalid loss weights: opd_weight={} ce_weight={}", cfg.opd_weight, cfg.ce_weight));
    }

    // 1. Save(0) identity gate: zero-init LoRA + zero-init LoopCtrlDeltas + zero-init SpecialHeadDelta MUST equal bare CE!
    let eval_set = if val_rows.is_empty() { &train_rows[..train_rows.len().min(8)] } else { val_rows };
    let (bare_ce, bare_adv, _) = eval_metrics(tail, None, None, None, tape, eval_set, cache_dir, cfg.lean_head_chunk)?;
    let (init_ce, init_adv, has_val_opd) = eval_metrics(
        tail,
        use_lora.then_some(lora),
        use_loop.then_some(loop_deltas),
        use_special.then_some(special_head),
        tape,
        eval_set,
        cache_dir,
        cfg.lean_head_chunk,
    )?;
    // Across 42+ looped Metal layer visits on high-CE raw bases, parallel FP32/MoE-tie jitter is ~2e-4 (~0.01%).
    let save0_tol = 1e-3_f64.max(bare_ce.abs() * 5e-4);
    if !bare_ce.is_finite() || !init_ce.is_finite() || (bare_ce - init_ce).abs() > save0_tol {
        return Err(format!("REFUSED save(0): init val CE ({init_ce:.6}) != bare ({bare_ce:.6}) (tol={save0_tol:.6})"));
    }
    let ck0_dir = out_dir.join("ckpt-epoch-00");
    fs::create_dir_all(&ck0_dir).map_err(|e| e.to_string())?;
    let (ck0_path_s, ck0_sha) = if use_lora {
        let p = ck0_dir.join("adapter.gguf");
        let s = lora.export_gguf(tape, &tail.cfg.arch, &p)?;
        (p.display().to_string(), s)
    } else {
        (String::new(), String::new())
    };
    let (ck0_lp, ck0_lsha) = if use_loop {
        let p = ck0_dir.join("loop_deltas.gguf");
        let s = loop_deltas.export_gguf(tape, &tail.cfg.arch, &p)?;
        (Some(p.display().to_string()), Some(s))
    } else {
        (None, None)
    };
    let (ck0_sp, ck0_ssha) = if use_special {
        let p = ck0_dir.join("special_head_deltas.gguf");
        let s = special_head.export_gguf(tape, &tail.cfg.arch, &p)?;
        (Some(p.display().to_string()), Some(s))
    } else {
        (None, None)
    };
    let rec0 = EpochRecord {
        epoch: 0,
        opt_step: 0,
        train_ce: init_ce,
        val_ce: init_ce,
        val_opd_adv: init_adv,
        adapter_path: ck0_path_s,
        adapter_sha256: ck0_sha,
        loop_deltas_path: ck0_lp,
        loop_deltas_sha256: ck0_lsha,
        special_head_path: ck0_sp,
        special_head_sha256: ck0_ssha,
    };
    eprintln!(
        "[recut-sit] save(0) PASS: bare_ce={bare_ce:.5} == init_ce={init_ce:.5} (val_opd_adv={bare_adv:.5}), lora_sites={} loop_layers={} special_head_rows={} opd_w={} ce_w={} total_steps={total_steps}",
        lora.sites.len(),
        loop_deltas.layers.len(),
        special_head.n_special(),
        cfg.opd_weight,
        cfg.ce_weight
    );
    let mut records = vec![rec0];
    let mut best_score = if cfg.opd_weight > 0.0 && has_val_opd {
        cfg.ce_weight * init_ce + cfg.opd_weight * init_adv
    } else {
        init_ce
    };

    let mut log_file = File::options()
        .create(true)
        .append(true)
        .open(out_dir.join("train.jsonl"))
        .map_err(|e| e.to_string())?;

    let mut acc_g: Vec<Vec<f32>> = sizes.iter().map(|&n| vec![0.0f32; n]).collect();
    let mut opt_step = 0u64;
    let mut rng = ChaCha20Rng::seed_from_u64(cfg.seed);

    for ep in 1..=cfg.epochs {
        let ep_t0 = std::time::Instant::now();
        let mut order: Vec<usize> = (0..train_rows.len()).collect();
        if !cfg.no_shuffle {
            for i in (1..order.len()).rev() {
                let j = (rng.next_u64() as usize) % (i + 1);
                order.swap(i, j);
            }
        }

        let mut in_accum = 0usize;
        let mut ep_nll = 0.0f64;
        let mut ep_toks = 0usize;
        let mut ep_adv = 0.0f64;
        let mut ep_lift_toks = 0usize;
        for g in &mut acc_g {
            g.fill(0.0);
        }

        for (step_i, &ri) in order.iter().enumerate() {
            let r = &train_rows[ri];
            let (full, lo) = r.resolved()?;
            let tgt = &full[lo..];
            let (h_v, b_vs) = load_boundary_f64(&boundary_cache_path(cache_dir, r.row), full.len(), tail.cfg.hidden, nb)?;
            let h_t = tape.input("tr_h", &[full.len(), tail.cfg.hidden], DType::F32, &h_v).map_err(|e| e.to_string())?;
            let mut b_ts = Vec::with_capacity(nb);
            for (bi, bv) in b_vs.iter().enumerate() {
                b_ts.push(tape.input(&format!("tr_b{bi}"), &[full.len(), tail.cfg.hidden], DType::F32, bv).map_err(|e| e.to_string())?);
            }
            let h_norm = tail
                .forward_from_boundary_with_loop(
                    tape,
                    &h_t,
                    &b_ts,
                    use_lora.then_some(lora),
                    use_loop.then_some(loop_deltas),
                    cfg.checkpoint_layers,
                )
                .map_err(|e| e.to_string())?;
            let lp_t = tail
                .turn_logprobs_with_special(
                    tape,
                    &h_norm,
                    lo,
                    tgt,
                    cfg.lean_head_chunk,
                    use_special.then_some(special_head),
                )
                .map_err(|e| e.to_string())?;
            let lps = tape.read(&lp_t).map_err(|e| e.to_string())?;
            let row_nll = -lps.iter().sum::<f64>();
            if !row_nll.is_finite() {
                return Err(format!("REFUSED non-finite loss at epoch {ep} row {} ({})", r.row, r.id));
            }
            ep_nll += row_nll;
            ep_toks += tgt.len();

            if !r.weight.is_finite() || r.weight < 0.0 {
                return Err(format!("row {}: invalid weight {}", r.row, r.weight));
            }
            let base_scale = (r.weight as f64) / ((accum as f64) * (tgt.len().max(1) as f64));
            let mut row_adv = 0.0f64;
            let mut row_lifted = 0usize;
            let seed: Vec<f64> = if cfg.opd_weight > 0.0 {
                if let Some(tlp) = r.teacher_lp.as_ref() {
                    if tlp.len() != tgt.len() {
                        return Err(format!("row {}: teacher_lp len {} != turn len {}", r.row, tlp.len(), tgt.len()));
                    }
                    let mut out = Vec::with_capacity(tgt.len());
                    for (&ls, &lt) in lps.iter().zip(tlp.iter()) {
                        if !lt.is_finite() {
                            return Err(format!("row {}: non-finite teacher_lp {lt}", r.row));
                        }
                        let adv = clamped_advantage(lt, ls as f32) as f64;
                        if adv > 0.0 {
                            row_lifted += 1;
                            row_adv += adv;
                        }
                        out.push(-base_scale * (cfg.ce_weight + cfg.opd_weight * adv));
                    }
                    out
                } else {
                    vec![-base_scale * cfg.ce_weight; tgt.len()]
                }
            } else {
                vec![-base_scale * cfg.ce_weight; tgt.len()]
            };
            ep_adv += row_adv;
            ep_lift_toks += row_lifted;

            tape.backward(&lp_t, Some(&seed)).map_err(|e| e.to_string())?;
            for (dst, pt) in acc_g.iter_mut().zip(&params) {
                if let Some(gt) = tape.grad(pt) {
                    let gv = tape.read(&gt).map_err(|e| e.to_string())?;
                    for (a, &b) in dst.iter_mut().zip(&gv) {
                        *a += b as f32;
                    }
                }
            }
            tape.end_step().map_err(|e| e.to_string())?;
            in_accum += 1;

            if in_accum == accum || step_i + 1 == order.len() {
                if in_accum < accum {
                    let fix = (accum as f32) / (in_accum as f32);
                    for g in &mut acc_g {
                        for x in g.iter_mut() {
                            *x *= fix;
                        }
                    }
                }
                let mut g_mut: Vec<&mut [f32]> = acc_g.iter_mut().map(|v| v.as_mut_slice()).collect();
                let gn = clip_grad_norm(&mut g_mut, cfg.max_grad_norm);
                if !gn.is_finite() {
                    return Err(format!("REFUSED non-finite grad_norm at epoch {ep} step {}", opt_step + 1));
                }
                opt_step += 1;
                let lr_lora = if cfg.constant_lr { cfg.lr } else { lr_at(opt_step, cfg.lr, cfg.warmup_steps, total_steps) };
                let lr_loop = if cfg.constant_lr { eff_loop_lr } else { lr_at(opt_step, eff_loop_lr, cfg.warmup_steps, total_steps) };
                let lr_special = if cfg.constant_lr { eff_special_lr } else { lr_at(opt_step, eff_special_lr, cfg.warmup_steps, total_steps) };

                let mut ps: Vec<Vec<f32>> = params
                    .iter()
                    .map(|t| Ok(tape.read(t)?.into_iter().map(|v| v as f32).collect()))
                    .collect::<CoreResult<Vec<_>>>()
                    .map_err(|e| e.to_string())?;
                let loop_end_idx = n_lora_p + n_loop_p;
                if n_lora_p > 0 {
                    let mut p_refs: Vec<&mut [f32]> = ps[..n_lora_p].iter_mut().map(|v| v.as_mut_slice()).collect();
                    let g_refs: Vec<&[f32]> = acc_g[..n_lora_p].iter().map(|v| v.as_slice()).collect();
                    opt_lora.step(&mut p_refs, &g_refs, lr_lora);
                }
                if n_loop_p > 0 {
                    let mut p_refs: Vec<&mut [f32]> = ps[n_lora_p..loop_end_idx].iter_mut().map(|v| v.as_mut_slice()).collect();
                    let g_refs: Vec<&[f32]> = acc_g[n_lora_p..loop_end_idx].iter().map(|v| v.as_slice()).collect();
                    opt_loop.step(&mut p_refs, &g_refs, lr_loop);
                }
                if n_special_p > 0 {
                    let mut p_refs: Vec<&mut [f32]> = ps[loop_end_idx..].iter_mut().map(|v| v.as_mut_slice()).collect();
                    let g_refs: Vec<&[f32]> = acc_g[loop_end_idx..].iter().map(|v| v.as_slice()).collect();
                    opt_special.step(&mut p_refs, &g_refs, lr_special);
                }
                if cfg.weight_clip > 0.0 {
                    let lim = cfg.weight_clip;
                    for pv in &mut ps {
                        for x in pv.iter_mut() {
                            *x = x.clamp(-lim, lim);
                        }
                    }
                }
                for (pt, pv) in params.iter().zip(&ps) {
                    let f64s: Vec<f64> = pv.iter().map(|&x| x as f64).collect();
                    tape.dev.upload(pt, &f64s).map_err(|e| e.to_string())?;
                }
                for g in &mut acc_g {
                    g.fill(0.0);
                }
                in_accum = 0;

                let loop_st = if use_loop { Some(loop_deltas.stats(tape)?) } else { None };
                let (spec_rms, spec_max) = if use_special { special_head.stats(tape)? } else { (0.0, 0.0) };
                let line = serde_json::json!({
                    "epoch": ep,
                    "row_in_epoch": step_i + 1,
                    "opt_step": opt_step,
                    "lr": lr_lora,
                    "loop_lr": lr_loop,
                    "special_head_lr": lr_special,
                    "grad_norm": gn,
                    "row_ce": row_nll / tgt.len().max(1) as f64,
                    "row_opd_adv": row_adv / tgt.len().max(1) as f64,
                    "row_opd_lift_frac": (row_lifted as f64) / (tgt.len().max(1) as f64),
                    "loop_stats": loop_st,
                    "special_head_rms": spec_rms,
                    "special_head_max": spec_max,
                });
                writeln!(log_file, "{line}").map_err(|e| e.to_string())?;
            }
        }

        let train_ce = ep_nll / ep_toks.max(1) as f64;
        let (val_ce, val_adv, val_has_opd) = eval_metrics(
            tail,
            use_lora.then_some(lora),
            use_loop.then_some(loop_deltas),
            use_special.then_some(special_head),
            tape,
            eval_set,
            cache_dir,
            cfg.lean_head_chunk,
        )?;
        let ck_dir = out_dir.join(format!("ckpt-epoch-{ep:02}"));
        fs::create_dir_all(&ck_dir).map_err(|e| e.to_string())?;
        let score = if cfg.opd_weight > 0.0 && val_has_opd {
            cfg.ce_weight * val_ce + cfg.opd_weight * val_adv
        } else {
            val_ce
        };
        let is_best = score < best_score;
        if is_best {
            best_score = score;
        }
        let (ck_path_s, sha) = if use_lora {
            let ck_path = ck_dir.join("adapter.gguf");
            let s = lora.export_gguf(tape, &tail.cfg.arch, &ck_path)?;
            let _ = lora.export_gguf(tape, &tail.cfg.arch, &out_dir.join("latest.gguf"))?;
            if is_best {
                let _ = lora.export_gguf(tape, &tail.cfg.arch, &out_dir.join("best.gguf"))?;
            }
            (ck_path.display().to_string(), s)
        } else {
            (String::new(), String::new())
        };
        let (lp_path_s, lp_sha) = if use_loop {
            let lp_path = ck_dir.join("loop_deltas.gguf");
            let s = loop_deltas.export_gguf(tape, &tail.cfg.arch, &lp_path)?;
            let _ = loop_deltas.export_gguf(tape, &tail.cfg.arch, &out_dir.join("latest_loop_deltas.gguf"))?;
            if is_best {
                let _ = loop_deltas.export_gguf(tape, &tail.cfg.arch, &out_dir.join("best_loop_deltas.gguf"))?;
            }
            (Some(lp_path.display().to_string()), Some(s))
        } else {
            (None, None)
        };
        let (sp_path_s, sp_sha) = if use_special {
            let sp_path = ck_dir.join("special_head_deltas.gguf");
            let s = special_head.export_gguf(tape, &tail.cfg.arch, &sp_path)?;
            let _ = special_head.export_gguf(tape, &tail.cfg.arch, &out_dir.join("latest_special_head_deltas.gguf"))?;
            if is_best {
                let _ = special_head.export_gguf(tape, &tail.cfg.arch, &out_dir.join("best_special_head_deltas.gguf"))?;
            }
            (Some(sp_path.display().to_string()), Some(s))
        } else {
            (None, None)
        };
        let rec = EpochRecord {
            epoch: ep,
            opt_step,
            train_ce,
            val_ce,
            val_opd_adv: val_adv,
            adapter_path: ck_path_s,
            adapter_sha256: sha,
            loop_deltas_path: lp_path_s,
            loop_deltas_sha256: lp_sha,
            special_head_path: sp_path_s,
            special_head_sha256: sp_sha,
        };
        fs::write(ck_dir.join("checkpoint.json"), serde_json::to_string_pretty(&rec).unwrap()).map_err(|e| e.to_string())?;
        eprintln!(
            "[recut-sit] epoch {ep:02}/{} done in {:.1}s | step={opt_step} train_ce={train_ce:.5} train_opd_adv={:.5} val_ce={val_ce:.5} val_opd_adv={val_adv:.5} ep_opd_lift={:.1}% best={best_score:.5}",
            cfg.epochs,
            ep_t0.elapsed().as_secs_f64(),
            ep_adv / ep_toks.max(1) as f64,
            100.0 * (ep_lift_toks as f64) / (ep_toks.max(1) as f64),
        );
        records.push(rec);
    }

    Ok(records)
}

/// Load a saved `adapter.gguf` onto `tape` with an optional multiplier `scale` applied to `alpha`.
pub fn load_lora_gguf<D: Device + 'static>(tape: &mut Tape<D>, path: &Path, scale: f64) -> Result<RecutLora, String> {
    let bytes = fs::read(path).map_err(|e| format!("read lora {}: {e}", path.display()))?;
    let info = gguf::decode_any(&bytes).map_err(|e| format!("decode lora {}: {e}", path.display()))?;
    let alpha = match info.get("adapter.lora.alpha") {
        Some(Value::F32(v)) => (*v as f64) * scale,
        _ => return Err(format!("lora {} missing f32 adapter.lora.alpha", path.display())),
    };
    let mut sites = Vec::new();
    let mut rank_out = 0usize;
    let seq = INPUT_SEQ.fetch_add(1, Ordering::Relaxed);
    for t in &info.tensors {
        let Some(stem) = t.name.strip_suffix(".lora_a") else { continue };
        let parts: Vec<&str> = stem.split('.').collect();
        if parts.len() < 3 || parts[0] != "blk" {
            continue;
        }
        let Ok(il) = parts[1].parse::<usize>() else { continue };
        let proj = match parts[2] {
            "attn_q" => LoraProj::Q,
            "attn_k" => LoraProj::K,
            "attn_v" => LoraProj::V,
            "attn_output" => LoraProj::O,
            _ => continue,
        };
        let b_name = format!("{stem}.lora_b");
        let b_info = info.tensor(&b_name).ok_or_else(|| format!("missing {b_name}"))?;
        if t.ne.len() < 2 || b_info.ne.len() < 2 {
            return Err(format!("lora {stem}: expected 2D tensors"));
        }
        let (in_d, rank) = (t.ne[0] as usize, t.ne[1] as usize);
        let out_d = b_info.ne[1] as usize;
        if rank == 0 || in_d == 0 || out_d == 0 {
            return Err(format!("lora {stem}: invalid zero dimension ({in_d}, {rank}, {out_d})"));
        }
        rank_out = rank;
        let av = info.dequant_f32(&bytes, &t.name).map_err(|e| e.to_string())?;
        let bv = info.dequant_f32(&bytes, &b_name).map_err(|e| e.to_string())?;
        let a = upload_f32(tape, &format!("ev{seq}_{stem}.lora_a"), &[rank, in_d], &av)?;
        let b = upload_f32(tape, &format!("ev{seq}_{stem}.lora_b"), &[out_d, rank], &bv)?;
        sites.push(LoraSite { layer: il, proj, rank, alpha, a, b });
    }
    Ok(RecutLora { rank: rank_out, alpha, sites })
}

/// Load a saved `loop_deltas.gguf` onto `tape`, scaled by `scale`.
pub fn load_loop_deltas_gguf<D: Device + 'static>(tape: &mut Tape<D>, path: &Path, scale: f64) -> Result<LoopCtrlDeltas, String> {
    let bytes = fs::read(path).map_err(|e| format!("read loop_deltas {}: {e}", path.display()))?;
    let info = gguf::decode_any(&bytes).map_err(|e| format!("decode loop_deltas {}: {e}", path.display()))?;
    let mut layer_ids: Vec<usize> = info
        .tensors
        .iter()
        .filter_map(|t| {
            let s = t.name.strip_prefix("blk.")?;
            let (num, rest) = s.split_once('.')?;
            if rest == "loop_msg_query.weight.delta" {
                num.parse::<usize>().ok()
            } else {
                None
            }
        })
        .collect();
    layer_ids.sort_unstable();
    let seq = INPUT_SEQ.fetch_add(1, Ordering::Relaxed);
    let mut layers = BTreeMap::new();
    for il in layer_ids {
        let qname = format!("blk.{il}.loop_msg_query.weight.delta");
        let qinfo = info.tensor(&qname).ok_or_else(|| format!("missing {qname}"))?;
        if qinfo.ne.len() < 2 {
            return Err(format!("{qname}: expected 2D tensor"));
        }
        let (h, nq) = (qinfo.ne[0] as usize, qinfo.ne[1] as usize);
        let qv: Vec<f32> = info
            .dequant_f32(&bytes, &qname)
            .map_err(|e| e.to_string())?
            .into_iter()
            .map(|v| (v as f64 * scale) as f32)
            .collect();
        let d_msg_query = upload_f32(tape, &format!("ev{seq}_{qname}"), &[nq, h], &qv)?;
        let mut df = Vec::with_capacity(4);
        let mut dg = Vec::with_capacity(4);
        for &site in &LOOP_CTRL_SITES {
            let fnm = format!("blk.{il}.loop_{site}_ctrl_forget.weight.delta");
            let gnm = format!("blk.{il}.loop_{site}_ctrl_gain.weight.delta");
            let fi = info.tensor(&fnm).ok_or_else(|| format!("missing {fnm}"))?;
            let gi = info.tensor(&gnm).ok_or_else(|| format!("missing {gnm}"))?;
            if fi.ne.len() < 2 || gi.ne != fi.ne {
                return Err(format!("{gnm}: shape {:?} != {fnm} shape {:?}", gi.ne, fi.ne));
            }
            let (r, oh) = (fi.ne[0] as usize, fi.ne[1] as usize);
            let fv: Vec<f32> = info
                .dequant_f32(&bytes, &fnm)
                .map_err(|e| e.to_string())?
                .into_iter()
                .map(|v| (v as f64 * scale) as f32)
                .collect();
            let gv: Vec<f32> = info
                .dequant_f32(&bytes, &gnm)
                .map_err(|e| e.to_string())?
                .into_iter()
                .map(|v| (v as f64 * scale) as f32)
                .collect();
            df.push(upload_f32(tape, &format!("ev{seq}_{fnm}"), &[oh, r], &fv)?);
            dg.push(upload_f32(tape, &format!("ev{seq}_{gnm}"), &[oh, r], &gv)?);
        }
        layers.insert(
            il,
            LoopCtrlDeltaLayer {
                layer: il,
                d_msg_query,
                d_forget: df.try_into().ok().unwrap(),
                d_gain: dg.try_into().ok().unwrap(),
            },
        );
    }
    Ok(LoopCtrlDeltas { layers })
}

/// Load a saved `special_head_deltas.gguf` onto `tape`, scaled by `scale`.
pub fn load_special_head_gguf<D: Device + 'static>(
    tape: &mut Tape<D>,
    cfg: &RecutConfig,
    path: &Path,
    scale: f64,
) -> Result<SpecialHeadDelta, String> {
    let data = gguf::load_special_head_delta_f32(path, scale as f32)
        .map_err(|e| format!("load special_head {}: {e}", path.display()))?;
    if data.d_model != cfg.hidden {
        return Err(format!(
            "special_head {}: d_model {} != model hidden {}",
            path.display(),
            data.d_model,
            cfg.hidden
        ));
    }
    if data.end > cfg.vocab_unpadded {
        return Err(format!(
            "special_head {}: end {} > model vocab_unpadded {}",
            path.display(),
            data.end,
            cfg.vocab_unpadded
        ));
    }
    let seq = INPUT_SEQ.fetch_add(1, Ordering::Relaxed);
    let n_special = data.end - data.start;
    let t = upload_f32(tape, &format!("ev{seq}_{}", gguf::SPECIAL_HEAD_TENSOR_NAME), &[n_special, data.d_model], &data.delta)?;
    Ok(SpecialHeadDelta { start: data.start, end: data.end, d_model: data.d_model, delta: Some(t) })
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ScaleEvalPoint {
    pub lora_scale: f64,
    pub loop_scale: f64,
    #[serde(default)]
    pub special_head_scale: f64,
    pub val_ce: f64,
    pub val_opd_adv: f64,
}

/// Evaluate held-out rows across a list of `(lora_scale, loop_scale)` pairs loading `RecutTail` once.
#[allow(clippy::too_many_arguments)]
pub fn eval_scale_sweep<D: Device + 'static>(
    tail: &RecutTail,
    tape: &mut Tape<D>,
    rows: &[SitRow],
    cache_dir: &Path,
    lora_path: Option<&Path>,
    loop_path: Option<&Path>,
    pairs: &[(f64, f64)],
    chunk: usize,
) -> Result<Vec<ScaleEvalPoint>, String> {
    let triples: Vec<(f64, f64, f64)> = pairs.iter().map(|&(a, b)| (a, b, 0.0)).collect();
    eval_scale_sweep_with_special(tail, tape, rows, cache_dir, lora_path, loop_path, None, &triples, chunk)
}

/// Evaluate held-out rows across `(lora_scale, loop_scale, special_head_scale)` triples loading `RecutTail` once.
#[allow(clippy::too_many_arguments)]
pub fn eval_scale_sweep_with_special<D: Device + 'static>(
    tail: &RecutTail,
    tape: &mut Tape<D>,
    rows: &[SitRow],
    cache_dir: &Path,
    lora_path: Option<&Path>,
    loop_path: Option<&Path>,
    special_head_path: Option<&Path>,
    triples: &[(f64, f64, f64)],
    chunk: usize,
) -> Result<Vec<ScaleEvalPoint>, String> {
    let mut out = Vec::with_capacity(triples.len());
    for &(ls, lps, sps) in triples {
        let lora = if ls != 0.0 {
            match lora_path {
                Some(p) => Some(load_lora_gguf(tape, p, ls)?),
                None => None,
            }
        } else {
            None
        };
        let ldelta = if lps != 0.0 {
            match loop_path {
                Some(p) => Some(load_loop_deltas_gguf(tape, p, lps)?),
                None => None,
            }
        } else {
            None
        };
        let sdelta = if sps != 0.0 {
            match special_head_path {
                Some(p) => Some(load_special_head_gguf(tape, &tail.cfg, p, sps)?),
                None => None,
            }
        } else {
            None
        };
        let (val_ce, val_opd_adv, _) =
            eval_metrics(tail, lora.as_ref(), ldelta.as_ref(), sdelta.as_ref(), tape, rows, cache_dir, chunk)?;
        eprintln!(
            "[recut-eval] lora={ls:.3} loop={lps:.3} special_head={sps:.3} -> val_ce={val_ce:.5} val_opd_adv={val_opd_adv:.5}"
        );
        out.push(ScaleEvalPoint {
            lora_scale: ls,
            loop_scale: lps,
            special_head_scale: sps,
            val_ce,
            val_opd_adv,
        });
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cpu::CpuDevice;

    fn rand_f64(rng: &mut ChaCha20Rng, n: usize, scale: f64) -> Vec<f64> {
        (0..n)
            .map(|_| {
                let u = ((rng.next_u64() >> 11) as f64) / ((1u64 << 53) as f64);
                (u * 2.0 - 1.0) * scale
            })
            .collect()
    }

    fn tiny_cfg() -> RecutConfig {
        RecutConfig {
            arch: "inkling2".into(),
            n_layers: 4,
            hidden: 16,
            n_heads: 4,
            n_kv_heads: 2,
            head_dim: 4,
            d_rel: 4,
            rel_extent: 8,
            swa_window: 4,
            attn_res_block_size: 2,
            conv_k: 4,
            vocab_padded: 32,
            vocab_unpadded: 29,
            top_k: 2,
            moe_inter: 8,
            rms_eps: 1e-6,
            qk_clip: 8.0,
            rel_clip: 4.0,
            log_scale_floor: 4,
            log_scale_alpha: 0.1,
            expert_weights_scale: 2.0,
            situ_beta: 4.0,
            situ_linear_beta: 25.0,
            final_logit_softcap: 30.0,
            is_swa: vec![true, false, true, false],
            n_experts: vec![4, 3, 5, 4], // ragged experts per layer!
            loop_start: 0,
            loop_end: 0,
            loop_count: 1,
            loop_gate_rank: 0,
        }
    }

    fn synthetic_tail<D: Device + 'static>(cfg: &RecutConfig, start: usize, tape: &mut Tape<D>, seed: u64) -> RecutTail {
        let mut rng = ChaCha20Rng::seed_from_u64(seed);
        let (h, nh, nkv, hd, d_rel, k) = (cfg.hidden, cfg.n_heads, cfg.n_kv_heads, cfg.head_dim, cfg.d_rel, cfg.conv_k);
        let ones = vec![1.0f64; h];
        let mut layers = HashMap::new();
        for il in start..cfg.n_layers {
            let is_swa = cfg.is_swa[il];
            let ne = cfg.n_experts[il];
            let ext = cfg.rel_extent_of(il);
            let sc = 0.25 / (h as f64).sqrt();
            let p = |s: &str| format!("blk.{il}.{s}");
            let in_norm = if is_swa {
                LayerInNorm::Swa(tape.leaf(&p("attn_norm"), &[h], DType::F32, &ones, Life::Persistent, false).unwrap())
            } else {
                LayerInNorm::Global {
                    q: tape.leaf(&p("qn"), &[h], DType::F32, &ones, Life::Persistent, false).unwrap(),
                    k: tape.leaf(&p("kn"), &[h], DType::F32, &ones, Life::Persistent, false).unwrap(),
                    v: tape.leaf(&p("vn"), &[h], DType::F32, &ones, Life::Persistent, false).unwrap(),
                }
            };
            let nq = if is_swa { 1 } else { 3 };
            let attn_res_query = (il > 0).then(|| {
                tape.leaf(&p("arq"), &[nq, h], DType::F32, &rand_f64(&mut rng, nq * h, 0.2), Life::Persistent, false).unwrap()
            });
            let (k_conv_proj, v_conv_proj) = if is_swa {
                (None, None)
            } else {
                (
                    Some(tape.leaf(&p("kcp"), &[nkv * k, h], DType::F32, &rand_f64(&mut rng, nkv * k * h, sc), Life::Persistent, false).unwrap()),
                    Some(tape.leaf(&p("vcp"), &[nkv * k, h], DType::F32, &rand_f64(&mut rng, nkv * k * h, sc), Life::Persistent, false).unwrap()),
                )
            };
            let lay = RecutLayer {
                il,
                is_swa,
                n_experts: ne,
                in_norm,
                attn_res_query,
                wq: tape.leaf(&p("wq"), &[nh * hd, h], DType::F32, &rand_f64(&mut rng, nh * hd * h, sc), Life::Persistent, false).unwrap(),
                wk: tape.leaf(&p("wk"), &[nkv * hd, h], DType::F32, &rand_f64(&mut rng, nkv * hd * h, sc), Life::Persistent, false).unwrap(),
                wv: tape.leaf(&p("wv"), &[nkv * hd, h], DType::F32, &rand_f64(&mut rng, nkv * hd * h, sc), Life::Persistent, false).unwrap(),
                wo: tape.leaf(&p("wo"), &[h, nh * hd], DType::F32, &rand_f64(&mut rng, h * nh * hd, sc), Life::Persistent, false).unwrap(),
                wgate: tape.leaf(&p("wg"), &[nh * hd, h], DType::F32, &rand_f64(&mut rng, nh * hd * h, sc), Life::Persistent, false).unwrap(),
                wrel: tape.leaf(&p("wr"), &[nh * d_rel, h], DType::F32, &rand_f64(&mut rng, nh * d_rel * h, sc), Life::Persistent, false).unwrap(),
                wsink: tape.leaf(&p("ws"), &[nh, h], DType::F32, &rand_f64(&mut rng, nh * h, sc), Life::Persistent, false).unwrap(),
                q_clip: tape.leaf(&p("qc"), &[nh, hd], DType::F32, &vec![1.0; nh * hd], Life::Persistent, false).unwrap(),
                rel_clip: tape.leaf(&p("rc"), &[nh, d_rel], DType::F32, &vec![1.0; nh * d_rel], Life::Persistent, false).unwrap(),
                rel_bias: tape.leaf(&p("rb"), &[ext, d_rel], DType::F32, &rand_f64(&mut rng, ext * d_rel, 0.2), Life::Persistent, false).unwrap(),
                k_conv: tape.leaf(&p("kc"), &[nkv * hd, k], DType::F32, &rand_f64(&mut rng, nkv * hd * k, 0.1), Life::Persistent, false).unwrap(),
                v_conv: tape.leaf(&p("vc"), &[nkv * hd, k], DType::F32, &rand_f64(&mut rng, nkv * hd * k, 0.1), Life::Persistent, false).unwrap(),
                k_conv_proj,
                v_conv_proj,
                attn_post_conv: tape.leaf(&p("apc"), &[h, k], DType::F32, &rand_f64(&mut rng, h * k, 0.1), Life::Persistent, false).unwrap(),
                ffn_post_conv: tape.leaf(&p("fpc"), &[h, k], DType::F32, &rand_f64(&mut rng, h * k, 0.1), Life::Persistent, false).unwrap(),
                ffn_res_query: tape.leaf(&p("frq"), &[1, h], DType::F32, &rand_f64(&mut rng, h, 0.2), Life::Persistent, false).unwrap(),
                ffn_norm: tape.leaf(&p("fn"), &[h], DType::F32, &ones, Life::Persistent, false).unwrap(),
                router: tape.leaf(&p("rt"), &[ne, h], DType::F32, &rand_f64(&mut rng, ne * h, sc), Life::Persistent, false).unwrap(),
                router_bias: rand_f64(&mut rng, ne, 0.05),
                experts: ExpertWeights::F32 {
                    gate_up: tape.leaf(&p("gu"), &[ne, 2 * cfg.moe_inter, h], DType::F32, &rand_f64(&mut rng, ne * 2 * cfg.moe_inter * h, sc), Life::Persistent, false).unwrap(),
                    down: tape.leaf(&p("dn"), &[ne, h, cfg.moe_inter], DType::F32, &rand_f64(&mut rng, ne * h * cfg.moe_inter, sc), Life::Persistent, false).unwrap(),
                },
                loop_ctrl: if cfg.is_looped() && il >= cfg.loop_start && il < cfg.loop_end {
                    let r = cfg.loop_gate_rank;
                    let mq = tape.leaf(&p("lmq"), &[4, h], DType::F32, &rand_f64(&mut rng, 4 * h, 0.2), Life::Persistent, false).unwrap();
                    let mut dn = Vec::with_capacity(4);
                    let mut fg = Vec::with_capacity(4);
                    let mut gn = Vec::with_capacity(4);
                    for c in 0..4 {
                        dn.push(tape.leaf(&p(&format!("ld{c}")), &[r, 2 * h], DType::F32, &rand_f64(&mut rng, r * 2 * h, sc), Life::Persistent, false).unwrap());
                        fg.push(tape.leaf(&p(&format!("lf{c}")), &[h, r], DType::F32, &rand_f64(&mut rng, h * r, 0.05), Life::Persistent, false).unwrap());
                        gn.push(tape.leaf(&p(&format!("lg{c}")), &[h, r], DType::F32, &rand_f64(&mut rng, h * r, 0.05), Life::Persistent, false).unwrap());
                    }
                    Some(LoopCtrlWeights {
                        msg_query: mq,
                        down: dn.try_into().ok().unwrap(),
                        forget: fg.try_into().ok().unwrap(),
                        gain: gn.try_into().ok().unwrap(),
                    })
                } else {
                    None
                },
            };
            layers.insert(il, lay);
        }
        let output_res_query = tape.leaf("orq", &[1, h], DType::F32, &rand_f64(&mut rng, h, 0.2), Life::Persistent, false).unwrap();
        let output_norm = tape.leaf("on", &[h], DType::F32, &ones, Life::Persistent, false).unwrap();
        let lm_head = tape.leaf("head", &[cfg.vocab_unpadded, h], DType::F32, &rand_f64(&mut rng, cfg.vocab_unpadded * h, 0.2), Life::Persistent, false).unwrap();
        RecutTail { cfg: cfg.clone(), start, layers, output_res_query, output_norm, lm_head }
    }

    #[test]
    fn recut_tiny_f64_checkpoint_and_lora_gradcheck() {
        let cfg = tiny_cfg();
        let mut tape = Tape::new(CpuDevice::<f64>::new());
        let tail = synthetic_tail(&cfg, 2, &mut tape, 2026);
        let lora = RecutLora::init_zero(&mut tape, &cfg, 2, 4, &[LoraProj::Q, LoraProj::K, LoraProj::V, LoraProj::O], 4, 8.0, 77).unwrap();
        // Perturb B slightly so both A and B carry non-zero gradient in finite-diff check
        let mut rng = ChaCha20Rng::seed_from_u64(99);
        for s in &lora.sites {
            let bv = rand_f64(&mut rng, s.b.numel(), 0.05);
            tape.dev.upload(&s.b, &bv).unwrap();
        }
        let t = 6usize;
        let h0 = rand_f64(&mut rng, t * cfg.hidden, 0.5);
        let b0 = rand_f64(&mut rng, t * cfg.hidden, 0.5);
        let tgts = [3u32, 11, 7];

        // Forward + checkpointed backward
        let ht = tape.input("h", &[t, cfg.hidden], DType::F32, &h0).unwrap();
        let bt = tape.input("b0", &[t, cfg.hidden], DType::F32, &b0).unwrap();
        let hn_plain = tail.forward_from_boundary(&mut tape, &ht, &[bt.clone()], Some(&lora), false).unwrap();
        let lp_plain = tail.turn_logprobs(&mut tape, &hn_plain, 3, &tgts, 2).unwrap();
        let lpv_plain = tape.read(&lp_plain).unwrap();
        tape.end_step().unwrap();

        let ht = tape.input("h", &[t, cfg.hidden], DType::F32, &h0).unwrap();
        let bt = tape.input("b0", &[t, cfg.hidden], DType::F32, &b0).unwrap();
        let hn_ckpt = tail.forward_from_boundary(&mut tape, &ht, &[bt], Some(&lora), true).unwrap();
        let lp_ckpt = tail.turn_logprobs(&mut tape, &hn_ckpt, 3, &tgts, 2).unwrap();
        let lpv_ckpt = tape.read(&lp_ckpt).unwrap();
        for (a, b) in lpv_plain.iter().zip(&lpv_ckpt) {
            assert!((a - b).abs() < 1e-10, "plain vs ckpt logprob mismatch: {a} vs {b}");
        }
        let seed = vec![-1.0 / tgts.len() as f64; tgts.len()];
        tape.backward(&lp_ckpt, Some(&seed)).unwrap();
        let ga0 = tape.read(&tape.grad(&lora.sites[0].a).unwrap()).unwrap();
        let gb0 = tape.read(&tape.grad(&lora.sites[0].b).unwrap()).unwrap();
        tape.end_step().unwrap();

        // Finite-difference check on Q.lora_a[0] and Q.lora_b[0] at L2 (flows through SWA L2, Global L3, attn_res, LeanHead!)
        let eps = 1e-6;
        for (label, param, analytic) in [("L2.Q.A[0]", &lora.sites[0].a, ga0[0]), ("L2.Q.B[0]", &lora.sites[0].b, gb0[0])] {
            let orig = tape.read(param).unwrap();
            let mut plus = orig.clone();
            plus[0] += eps;
            tape.dev.upload(param, &plus).unwrap();
            let ht = tape.input("h", &[t, cfg.hidden], DType::F32, &h0).unwrap();
            let bt = tape.input("b0", &[t, cfg.hidden], DType::F32, &b0).unwrap();
            let hn = tail.forward_from_boundary(&mut tape, &ht, &[bt], Some(&lora), false).unwrap();
            let lp = tail.turn_logprobs(&mut tape, &hn, 3, &tgts, 2).unwrap();
            let loss_p = -tape.read(&lp).unwrap().iter().sum::<f64>() / tgts.len() as f64;
            tape.end_step().unwrap();

            let mut minus = orig.clone();
            minus[0] -= eps;
            tape.dev.upload(param, &minus).unwrap();
            let ht = tape.input("h", &[t, cfg.hidden], DType::F32, &h0).unwrap();
            let bt = tape.input("b0", &[t, cfg.hidden], DType::F32, &b0).unwrap();
            let hn = tail.forward_from_boundary(&mut tape, &ht, &[bt], Some(&lora), false).unwrap();
            let lp = tail.turn_logprobs(&mut tape, &hn, 3, &tgts, 2).unwrap();
            let loss_m = -tape.read(&lp).unwrap().iter().sum::<f64>() / tgts.len() as f64;
            tape.end_step().unwrap();

            tape.dev.upload(param, &orig).unwrap();
            let num = (loss_p - loss_m) / (2.0 * eps);
            assert!((analytic - num).abs() < 1e-5, "{label}: analytic={analytic:.8} vs num={num:.8}");
        }
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn recut_tiny_metal_matches_cpu_fwd_and_lora_grads() {
        let cfg = tiny_cfg();
        let mut tc = Tape::new(CpuDevice::<f32>::new());
        let mut tm = Tape::new(crate::metal::MetalDevice::new().unwrap());
        let tail_c = synthetic_tail(&cfg, 2, &mut tc, 4242);
        let tail_m = synthetic_tail(&cfg, 2, &mut tm, 4242);
        let lora_c = RecutLora::init_zero(&mut tc, &cfg, 2, 4, &[LoraProj::Q, LoraProj::K, LoraProj::V, LoraProj::O], 4, 8.0, 77).unwrap();
        let lora_m = RecutLora::init_zero(&mut tm, &cfg, 2, 4, &[LoraProj::Q, LoraProj::K, LoraProj::V, LoraProj::O], 4, 8.0, 77).unwrap();
        let mut rng = ChaCha20Rng::seed_from_u64(99);
        for (sc, sm) in lora_c.sites.iter().zip(&lora_m.sites) {
            let bv = rand_f64(&mut rng, sc.b.numel(), 0.05);
            tc.dev.upload(&sc.b, &bv).unwrap();
            tm.dev.upload(&sm.b, &bv).unwrap();
        }
        let t = 6usize;
        let h0 = rand_f64(&mut rng, t * cfg.hidden, 0.5);
        let b0 = rand_f64(&mut rng, t * cfg.hidden, 0.5);
        let tgts = [3u32, 11, 7];
        let seed = vec![-1.0 / tgts.len() as f64; tgts.len()];

        fn run_one<D: Device + 'static>(
            tape: &mut Tape<D>,
            tail: &RecutTail,
            lora: &RecutLora,
            t: usize,
            hidden: usize,
            h0: &[f64],
            b0: &[f64],
            tgts: &[u32],
            seed: &[f64],
        ) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
            let ht = tape.input("h", &[t, hidden], DType::F32, h0).unwrap();
            let bt = tape.input("b0", &[t, hidden], DType::F32, b0).unwrap();
            let hn = tail.forward_from_boundary(tape, &ht, &[bt], Some(lora), true).unwrap();
            let lp = tail.turn_logprobs(tape, &hn, 3, tgts, 2).unwrap();
            let lpv = tape.read(&lp).unwrap();
            tape.backward(&lp, Some(seed)).unwrap();
            let ga = tape.read(&tape.grad(&lora.sites[0].a).unwrap()).unwrap();
            let gb = tape.read(&tape.grad(&lora.sites[0].b).unwrap()).unwrap();
            tape.end_step().unwrap();
            (lpv, ga, gb)
        }
        let (lpc, gac, gbc) = run_one(&mut tc, &tail_c, &lora_c, t, cfg.hidden, &h0, &b0, &tgts, &seed);
        let (lpm, gam, gbm) = run_one(&mut tm, &tail_m, &lora_m, t, cfg.hidden, &h0, &b0, &tgts, &seed);
        for (tag, a, b) in [("lp", lpc, lpm), ("dA", gac, gam), ("dB", gbc, gbm)] {
            let max_d = a.iter().zip(&b).map(|(x, y)| (x - y).abs()).fold(0.0f64, f64::max);
            assert!(max_d < 1e-4, "Metal vs CPU {tag}: max_d={max_d}");
        }
    }

    fn tiny_looped_cfg() -> RecutConfig {
        let mut c = tiny_cfg();
        c.arch = "inkling2_loop".into();
        c.n_layers = 6;
        c.is_swa = vec![true, false, true, false, true, false];
        c.n_experts = vec![4; 6];
        c.loop_start = 2;
        c.loop_end = 4;
        c.loop_count = 3;
        c.loop_gate_rank = 4;
        c
    }

    #[test]
    fn recut_looped_f64_gradcheck_loop_ctrl_and_lora() {
        let cfg = tiny_looped_cfg();
        assert!(cfg.is_looped());
        assert_eq!(cfg.visits().len(), 2 + 2 * 3 + 2);
        let mut tape = Tape::new(CpuDevice::<f64>::new());
        let tail = synthetic_tail(&cfg, 2, &mut tape, 20261209);
        let lora = RecutLora::init_zero(&mut tape, &cfg, 4, 6, &[LoraProj::O], 2, 4.0, 55).unwrap();
        let deltas = LoopCtrlDeltas::init_zero(&mut tape, &cfg, 2, 4).unwrap();

        let mut rng = ChaCha20Rng::seed_from_u64(314);
        let t = 5usize;
        let h0 = rand_f64(&mut rng, t * cfg.hidden, 0.4);
        let b0 = rand_f64(&mut rng, t * cfg.hidden, 0.4);
        let tgts = [5u32, 12, 9];
        let teacher_lp = [-0.05f32, -0.05, -0.05];

        // 1. Verify exact save(0) identity: zero deltas + B=0 LoRA == bare forward!
        let eval_lp = |tp: &mut Tape<CpuDevice<f64>>, use_ad: bool| -> Vec<f64> {
            let ht = tp.input("h", &[t, cfg.hidden], DType::F32, &h0).unwrap();
            let bt = tp.input("b0", &[t, cfg.hidden], DType::F32, &b0).unwrap();
            let hn = tail
                .forward_from_boundary_with_loop(
                    tp,
                    &ht,
                    &[bt],
                    use_ad.then_some(&lora),
                    use_ad.then_some(&deltas),
                    true,
                )
                .unwrap();
            let lp = tail.turn_logprobs(tp, &hn, 2, &tgts, 2).unwrap();
            let v = tp.read(&lp).unwrap();
            tp.end_step().unwrap();
            v
        };
        let lp_bare = eval_lp(&mut tape, false);
        let lp_zero = eval_lp(&mut tape, true);
        for (a, b) in lp_bare.iter().zip(&lp_zero) {
            assert!((a - b).abs() < 1e-12, "save(0) mismatch: {a} vs {b}");
        }

        // 2. Perturb deltas & LoRA B slightly, then finite-diff gradcheck d_msg_query, d_forget, d_gain, and LoRA B
        for l in deltas.layers.values() {
            let qv = rand_f64(&mut rng, l.d_msg_query.numel(), 0.02);
            tape.dev.upload(&l.d_msg_query, &qv).unwrap();
            for c in 0..4 {
                let fv = rand_f64(&mut rng, l.d_forget[c].numel(), 0.02);
                let gv = rand_f64(&mut rng, l.d_gain[c].numel(), 0.02);
                tape.dev.upload(&l.d_forget[c], &fv).unwrap();
                tape.dev.upload(&l.d_gain[c], &gv).unwrap();
            }
        }
        for s in &lora.sites {
            let bv = rand_f64(&mut rng, s.b.numel(), 0.03);
            tape.dev.upload(&s.b, &bv).unwrap();
        }

        // Compute OPD+CE seed at base point and analytical grads
        let ht = tape.input("h", &[t, cfg.hidden], DType::F32, &h0).unwrap();
        let bt = tape.input("b0", &[t, cfg.hidden], DType::F32, &b0).unwrap();
        let hn = tail
            .forward_from_boundary_with_loop(&mut tape, &ht, &[bt], Some(&lora), Some(&deltas), true)
            .unwrap();
        let lp = tail.turn_logprobs(&mut tape, &hn, 2, &tgts, 2).unwrap();
        let lpv = tape.read(&lp).unwrap();
        assert!(clamped_advantage(-0.5, -2.0) > 1.49 && clamped_advantage(-2.0, -0.5) == 0.0);
        let weights: Vec<f64> = lpv
            .iter()
            .zip(&teacher_lp)
            .map(|(&ls, &lt)| (0.2 + clamped_advantage(lt, ls as f32) as f64) / tgts.len() as f64)
            .collect();
        let seed: Vec<f64> = weights.iter().map(|&w| -w).collect();
        tape.backward(&lp, Some(&seed)).unwrap();

        let l2 = deltas.layer(2).unwrap();
        let checks = [
            ("d_msg_query", l2.d_msg_query.clone()),
            ("d_forget[0]", l2.d_forget[0].clone()),
            ("d_gain[3]", l2.d_gain[3].clone()),
            ("lora_b", lora.sites[0].b.clone()),
        ];
        let ana: Vec<Vec<f64>> = checks.iter().map(|(_, p)| tape.read(&tape.grad(p).unwrap()).unwrap()).collect();
        tape.end_step().unwrap();

        let eps = 1e-6;
        for ((name, p), ga) in checks.iter().zip(&ana) {
            let mut cur = tape.read(p).unwrap();
            for &idx in &[0usize, cur.len() / 2, cur.len() - 1] {
                let orig = cur[idx];
                cur[idx] = orig + eps;
                tape.dev.upload(p, &cur).unwrap();
                let lp_p = eval_lp(&mut tape, true);
                cur[idx] = orig - eps;
                tape.dev.upload(p, &cur).unwrap();
                let lp_m = eval_lp(&mut tape, true);
                cur[idx] = orig;
                tape.dev.upload(p, &cur).unwrap();
                let loss_p: f64 = lp_p.iter().zip(&weights).map(|(&l, &w)| -w * l).sum();
                let loss_m: f64 = lp_m.iter().zip(&weights).map(|(&l, &w)| -w * l).sum();
                let num = (loss_p - loss_m) / (2.0 * eps);
                let err = (ga[idx] - num).abs();
                let tol = 1e-5 * (1.0 + num.abs() + ga[idx].abs());
                assert!(err < tol, "gradcheck {name}[{idx}]: ana={} num={} err={err}", ga[idx], num);
            }
        }
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn recut_looped_metal_matches_cpu_fwd_and_loop_grads() {
        let cfg = tiny_looped_cfg();
        let mut tc = Tape::new(CpuDevice::<f32>::new());
        let mut tm = Tape::new(crate::metal::MetalDevice::new().expect("Metal device"));
        let tail_c = synthetic_tail(&cfg, 2, &mut tc, 20261209);
        let tail_m = synthetic_tail(&cfg, 2, &mut tm, 20261209);
        let lora_c = RecutLora::init_zero(&mut tc, &cfg, 4, 6, &[LoraProj::O], 2, 4.0, 55).unwrap();
        let lora_m = RecutLora::init_zero(&mut tm, &cfg, 4, 6, &[LoraProj::O], 2, 4.0, 55).unwrap();
        let dc = LoopCtrlDeltas::init_zero(&mut tc, &cfg, 2, 4).unwrap();
        let dm = LoopCtrlDeltas::init_zero(&mut tm, &cfg, 2, 4).unwrap();

        let mut rng = ChaCha20Rng::seed_from_u64(999);
        for (&il, lc) in &dc.layers {
            let lm = dm.layer(il).unwrap();
            let qv = rand_f64(&mut rng, lc.d_msg_query.numel(), 0.03);
            tc.dev.upload(&lc.d_msg_query, &qv).unwrap();
            tm.dev.upload(&lm.d_msg_query, &qv).unwrap();
            for c in 0..4 {
                let fv = rand_f64(&mut rng, lc.d_forget[c].numel(), 0.03);
                let gv = rand_f64(&mut rng, lc.d_gain[c].numel(), 0.03);
                tc.dev.upload(&lc.d_forget[c], &fv).unwrap();
                tm.dev.upload(&lm.d_forget[c], &fv).unwrap();
                tc.dev.upload(&lc.d_gain[c], &gv).unwrap();
                tm.dev.upload(&lm.d_gain[c], &gv).unwrap();
            }
        }
        let t = 5usize;
        let h0 = rand_f64(&mut rng, t * cfg.hidden, 0.4);
        let b0 = rand_f64(&mut rng, t * cfg.hidden, 0.4);
        let tgts = [5u32, 12, 9];
        let seed = vec![-1.0 / tgts.len() as f64; tgts.len()];

        fn run_loop<D: Device + 'static>(
            tape: &mut Tape<D>,
            tail: &RecutTail,
            lora: &RecutLora,
            deltas: &LoopCtrlDeltas,
            t: usize,
            hidden: usize,
            h0: &[f64],
            b0: &[f64],
            tgts: &[u32],
            seed: &[f64],
        ) -> (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>) {
            let ht = tape.input("h", &[t, hidden], DType::F32, h0).unwrap();
            let bt = tape.input("b0", &[t, hidden], DType::F32, b0).unwrap();
            let hn = tail
                .forward_from_boundary_with_loop(tape, &ht, &[bt], Some(lora), Some(deltas), true)
                .unwrap();
            let lp = tail.turn_logprobs(tape, &hn, 2, tgts, 2).unwrap();
            let lpv = tape.read(&lp).unwrap();
            tape.backward(&lp, Some(seed)).unwrap();
            let l2 = deltas.layer(2).unwrap();
            let gq = tape.read(&tape.grad(&l2.d_msg_query).unwrap()).unwrap();
            let gf = tape.read(&tape.grad(&l2.d_forget[0]).unwrap()).unwrap();
            let gg = tape.read(&tape.grad(&l2.d_gain[3]).unwrap()).unwrap();
            tape.end_step().unwrap();
            (lpv, gq, gf, gg)
        }
        let (lpc, gqc, gfc, ggc) = run_loop(&mut tc, &tail_c, &lora_c, &dc, t, cfg.hidden, &h0, &b0, &tgts, &seed);
        let (lpm, gqm, gfm, ggm) = run_loop(&mut tm, &tail_m, &lora_m, &dm, t, cfg.hidden, &h0, &b0, &tgts, &seed);
        for (tag, a, b) in [("lp", lpc, lpm), ("d_msg_query", gqc, gqm), ("d_forget", gfc, gfm), ("d_gain", ggc, ggm)] {
            let max_d = a.iter().zip(&b).map(|(x, y)| (x - y).abs()).fold(0.0f64, f64::max);
            assert!(max_d < 1e-4, "Looped Metal vs CPU {tag}: max_d={max_d}");
        }
    }

    #[test]
    fn recut_sit_lora_only_with_loop_ctrl_disabled_0_0() {
        let cfg = tiny_looped_cfg();
        assert!(cfg.is_looped());
        let tail_start = 4; // strictly after loop_end (4), e.g. L20..L24 on 24L looped body
        let mut tape = Tape::new(CpuDevice::<f32>::new());
        let tail = synthetic_tail(&cfg, tail_start, &mut tape, 20261212);
        let lora = RecutLora::init_zero(
            &mut tape,
            &cfg,
            tail_start,
            cfg.n_layers,
            &[LoraProj::Q, LoraProj::K, LoraProj::V, LoraProj::O],
            2,
            4.0,
            123,
        )
        .unwrap();
        let loop_deltas = LoopCtrlDeltas::init_zero(&mut tape, &cfg, 0, 0).unwrap();
        assert!(loop_deltas.is_empty(), "0..0 must allocate zero loop-controller deltas");
        assert!(loop_deltas.param_tensors().is_empty());

        let dir = tempfile::tempdir().unwrap();
        let cache_dir = dir.path().join("cache");
        let out_dir = dir.path().join("sit_out");
        let nb = cfg.blocks_before(tail_start);
        assert_eq!(nb, 2);

        let mut rng = ChaCha20Rng::seed_from_u64(808);
        let rows: Vec<SitRow> = (0..3)
            .map(|i| {
                let prompt = vec![1u32, 2, 3];
                let turn = vec![(4 + i) as u32, (7 + i) as u32];
                let t = prompt.len() + turn.len();
                let h: Vec<f32> = rand_f64(&mut rng, t * cfg.hidden, 0.3).into_iter().map(|v| v as f32).collect();
                let blks: Vec<Vec<f32>> = (0..nb)
                    .map(|_| rand_f64(&mut rng, t * cfg.hidden, 0.3).into_iter().map(|v| v as f32).collect())
                    .collect();
                save_boundary_f32(&boundary_cache_path(&cache_dir, i), &h, &blks).unwrap();
                SitRow {
                    row: i,
                    id: format!("r{i}"),
                    prompt_ids: prompt,
                    turn_ids: turn,
                    ids: Vec::new(),
                    lo: 0,
                    weight: 1.0,
                    teacher_lp: None,
                }
            })
            .collect();

        let scfg = RecutSitConfig {
            tail_start,
            lora_start: tail_start,
            lora_end: cfg.n_layers,
            targets: "q,k,v,o".into(),
            rank: 2,
            alpha: 4.0,
            epochs: 1,
            grad_accum: 2,
            lr: 1e-3,
            beta2: 0.999,
            constant_lr: true,
            no_shuffle: true,
            weight_clip: 0.0,
            warmup_steps: 0,
            max_grad_norm: 1.0,
            lean_head_chunk: 8,
            seed: 42,
            checkpoint_layers: true,
            opd_weight: 0.0,
            ce_weight: 1.0,
            loop_ctrl_start: 0,
            loop_ctrl_end: 0,
            loop_lr: 0.0,
            special_head_start: 0,
            special_head_end: 0,
            special_head_lr: 0.0,
        };

        let recs = run_sit_with_loop(
            &tail,
            &lora,
            &loop_deltas,
            &mut tape,
            &rows[..2],
            &rows[2..],
            &cache_dir,
            &out_dir,
            &scfg,
        )
        .unwrap();
        assert_eq!(recs.len(), 2, "epoch 0 + epoch 1");
        for r in &recs {
            assert!(r.loop_deltas_path.is_none(), "0..0 must not export loop_deltas.gguf");
            assert!(r.loop_deltas_sha256.is_none());
            assert!(Path::new(&r.adapter_path).is_file(), "must export adapter.gguf");
        }
        assert!(!out_dir.join("latest_loop_deltas.gguf").exists());
        assert!(out_dir.join("latest.gguf").is_file());
    }

    #[test]
    fn recut_special_head_f64_finite_diff_gradcheck_and_save0() {
        let mut cfg = tiny_cfg();
        // Use a tighter softcap so softcap derivative (1 - tanh^2) is strongly non-trivial
        cfg.final_logit_softcap = 3.0;
        let mut tape = Tape::new(CpuDevice::<f64>::new());
        let tail = synthetic_tail(&cfg, 2, &mut tape, 20261212);
        let lora = RecutLora::init_zero(&mut tape, &cfg, 2, 4, &[LoraProj::O], 2, 4.0, 77).unwrap();
        let spec_start = 22usize;
        let spec_end = 29usize;
        let special = SpecialHeadDelta::init_zero(&mut tape, &cfg, spec_start, spec_end).unwrap();

        let mut rng = ChaCha20Rng::seed_from_u64(404);
        let t = 6usize;
        let h0 = rand_f64(&mut rng, t * cfg.hidden, 0.7);
        let b0 = rand_f64(&mut rng, t * cfg.hidden, 0.7);
        // Mix of normal tokens (3, 11) and special tokens (23, 27)
        let tgts = [23u32, 11, 27, 3];

        let eval_lp = |tp: &mut Tape<CpuDevice<f64>>, use_special: bool| -> Vec<f64> {
            let ht = tp.input("h", &[t, cfg.hidden], DType::F32, &h0).unwrap();
            let bt = tp.input("b0", &[t, cfg.hidden], DType::F32, &b0).unwrap();
            let hn = tail.forward_from_boundary(tp, &ht, &[bt], Some(&lora), true).unwrap();
            let lp = tail
                .turn_logprobs_with_special(tp, &hn, 2, &tgts, 2, use_special.then_some(&special))
                .unwrap();
            let v = tp.read(&lp).unwrap();
            tp.end_step().unwrap();
            v
        };

        // 1. save(0) identity: delta == 0 MUST match bare exactly
        let lp_bare = eval_lp(&mut tape, false);
        let lp_zero = eval_lp(&mut tape, true);
        for (a, b) in lp_bare.iter().zip(&lp_zero) {
            assert!((a - b).abs() < 1e-12, "special_head save(0) mismatch: {a} vs {b}");
        }

        // 2. Perturb special_head.delta and LoRA B so both d_delta and d_h (via d_raw_spec @ delta) are active
        let sp_t = special.delta.as_ref().unwrap().clone();
        let sp_v = rand_f64(&mut rng, sp_t.numel(), 0.4);
        tape.dev.upload(&sp_t, &sp_v).unwrap();
        for s in &lora.sites {
            let bv = rand_f64(&mut rng, s.b.numel(), 0.08);
            tape.dev.upload(&s.b, &bv).unwrap();
        }

        let seed = vec![-1.0 / tgts.len() as f64; tgts.len()];
        let ht = tape.input("h", &[t, cfg.hidden], DType::F32, &h0).unwrap();
        let bt = tape.input("b0", &[t, cfg.hidden], DType::F32, &b0).unwrap();
        let hn = tail.forward_from_boundary(&mut tape, &ht, &[bt], Some(&lora), true).unwrap();
        let lp = tail.turn_logprobs_with_special(&mut tape, &hn, 2, &tgts, 2, Some(&special)).unwrap();
        tape.backward(&lp, Some(&seed)).unwrap();
        let g_spec = tape.read(&tape.grad(&sp_t).unwrap()).unwrap();
        let g_lora_b = tape.read(&tape.grad(&lora.sites[0].b).unwrap()).unwrap();
        tape.end_step().unwrap();

        let eps = 1e-6;
        let mut max_rel_err = 0.0f64;
        for (label, param, ga, idxs) in [
            ("special_head.delta", &sp_t, &g_spec, vec![0usize, 17, sp_t.numel() / 2, sp_t.numel() - 1]),
            ("lora.o.b", &lora.sites[0].b, &g_lora_b, vec![0usize, lora.sites[0].b.numel() - 1]),
        ] {
            let mut cur = tape.read(param).unwrap();
            for idx in idxs {
                let orig = cur[idx];
                cur[idx] = orig + eps;
                tape.dev.upload(param, &cur).unwrap();
                let loss_p = -eval_lp(&mut tape, true).iter().sum::<f64>() / tgts.len() as f64;
                cur[idx] = orig - eps;
                tape.dev.upload(param, &cur).unwrap();
                let loss_m = -eval_lp(&mut tape, true).iter().sum::<f64>() / tgts.len() as f64;
                cur[idx] = orig;
                tape.dev.upload(param, &cur).unwrap();
                let num = (loss_p - loss_m) / (2.0 * eps);
                let rel = (ga[idx] - num).abs() / (1e-8 + num.abs().max(ga[idx].abs()));
                max_rel_err = max_rel_err.max(rel);
                assert!(
                    rel < 1e-3,
                    "gradcheck {label}[{idx}]: analytic={} num={} rel_err={rel}",
                    ga[idx],
                    num
                );
            }
        }
        assert!(max_rel_err < 1e-4, "expected tight f64 finite-diff match, got max_rel_err={max_rel_err}");
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn recut_special_head_metal_matches_cpu_fwd_and_bwd() {
        let mut cfg = tiny_cfg();
        cfg.final_logit_softcap = 3.0;
        let mut tc = Tape::new(CpuDevice::<f32>::new());
        let mut tm = Tape::new(crate::metal::MetalDevice::new().expect("Metal device"));
        let tail_c = synthetic_tail(&cfg, 2, &mut tc, 7171);
        let tail_m = synthetic_tail(&cfg, 2, &mut tm, 7171);
        let lora_c = RecutLora::init_zero(&mut tc, &cfg, 2, 4, &[LoraProj::O], 2, 4.0, 77).unwrap();
        let lora_m = RecutLora::init_zero(&mut tm, &cfg, 2, 4, &[LoraProj::O], 2, 4.0, 77).unwrap();
        let sc = SpecialHeadDelta::init_zero(&mut tc, &cfg, 22, 29).unwrap();
        let sm = SpecialHeadDelta::init_zero(&mut tm, &cfg, 22, 29).unwrap();

        let mut rng = ChaCha20Rng::seed_from_u64(8181);
        let sp_v = rand_f64(&mut rng, sc.delta.as_ref().unwrap().numel(), 0.35);
        tc.dev.upload(sc.delta.as_ref().unwrap(), &sp_v).unwrap();
        tm.dev.upload(sm.delta.as_ref().unwrap(), &sp_v).unwrap();
        for (lc, lm) in lora_c.sites.iter().zip(&lora_m.sites) {
            let bv = rand_f64(&mut rng, lc.b.numel(), 0.08);
            tc.dev.upload(&lc.b, &bv).unwrap();
            tm.dev.upload(&lm.b, &bv).unwrap();
        }
        let t = 6usize;
        let h0 = rand_f64(&mut rng, t * cfg.hidden, 0.5);
        let b0 = rand_f64(&mut rng, t * cfg.hidden, 0.5);
        let tgts = [23u32, 11, 27, 3];
        let seed = vec![-1.0 / tgts.len() as f64; tgts.len()];

        fn run_one<D: Device + 'static>(
            tape: &mut Tape<D>,
            tail: &RecutTail,
            lora: &RecutLora,
            spec: &SpecialHeadDelta,
            t: usize,
            hidden: usize,
            h0: &[f64],
            b0: &[f64],
            tgts: &[u32],
            seed: &[f64],
        ) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
            let ht = tape.input("h", &[t, hidden], DType::F32, h0).unwrap();
            let bt = tape.input("b0", &[t, hidden], DType::F32, b0).unwrap();
            let hn = tail.forward_from_boundary(tape, &ht, &[bt], Some(lora), true).unwrap();
            let lp = tail.turn_logprobs_with_special(tape, &hn, 2, tgts, 2, Some(spec)).unwrap();
            let lpv = tape.read(&lp).unwrap();
            tape.backward(&lp, Some(seed)).unwrap();
            let gsp = tape.read(&tape.grad(spec.delta.as_ref().unwrap()).unwrap()).unwrap();
            let gb = tape.read(&tape.grad(&lora.sites[0].b).unwrap()).unwrap();
            tape.end_step().unwrap();
            (lpv, gsp, gb)
        }

        let (lpc, gspc, gbc) = run_one(&mut tc, &tail_c, &lora_c, &sc, t, cfg.hidden, &h0, &b0, &tgts, &seed);
        let (lpm, gspm, gbm) = run_one(&mut tm, &tail_m, &lora_m, &sm, t, cfg.hidden, &h0, &b0, &tgts, &seed);
        for (tag, a, b) in [("lp", lpc, lpm), ("d_special", gspc, gspm), ("d_lora_b", gbc, gbm)] {
            let max_d = a.iter().zip(&b).map(|(x, y)| (x - y).abs()).fold(0.0f64, f64::max);
            assert!(max_d < 1e-4, "SpecialHead Metal vs CPU {tag}: max_d={max_d}");
        }
    }

    fn run_tiny_special_head_sit_e2e<D: Device + 'static>(dev: D) {
        let cfg = tiny_cfg();
        let tail_start = 2;
        let spec_start = 22;
        let spec_end = 29;
        let mut tape = Tape::new(dev);
        let tail = synthetic_tail(&cfg, tail_start, &mut tape, 20261212);
        let lora = RecutLora::init_zero(
            &mut tape,
            &cfg,
            tail_start,
            cfg.n_layers,
            &[LoraProj::Q, LoraProj::O],
            2,
            4.0,
            123,
        )
        .unwrap();
        let loop_deltas = LoopCtrlDeltas::empty();
        let special_head = SpecialHeadDelta::init_zero(&mut tape, &cfg, spec_start, spec_end).unwrap();

        let dir = tempfile::tempdir().unwrap();
        let cache_dir = dir.path().join("cache");
        let out_dir = dir.path().join("sit_out");
        let nb = cfg.blocks_before(tail_start);

        let mut rng = ChaCha20Rng::seed_from_u64(909);
        let rows: Vec<SitRow> = (0..4)
            .map(|i| {
                let prompt = vec![1u32, 2, 3];
                let turn = vec![(22 + (i % 7)) as u32, (24 + (i % 5)) as u32, (5 + i) as u32];
                let t = prompt.len() + turn.len();
                let h: Vec<f32> = rand_f64(&mut rng, t * cfg.hidden, 0.4).into_iter().map(|v| v as f32).collect();
                let blks: Vec<Vec<f32>> = (0..nb)
                    .map(|_| rand_f64(&mut rng, t * cfg.hidden, 0.4).into_iter().map(|v| v as f32).collect())
                    .collect();
                save_boundary_f32(&boundary_cache_path(&cache_dir, i), &h, &blks).unwrap();
                SitRow {
                    row: i,
                    id: format!("r{i}"),
                    prompt_ids: prompt,
                    turn_ids: turn,
                    ids: Vec::new(),
                    lo: 0,
                    weight: 1.0,
                    teacher_lp: None,
                }
            })
            .collect();

        let scfg = RecutSitConfig {
            tail_start,
            lora_start: tail_start,
            lora_end: cfg.n_layers,
            targets: "q,o".into(),
            rank: 2,
            alpha: 4.0,
            epochs: 4,
            grad_accum: 2,
            lr: 5e-3,
            beta2: 0.999,
            constant_lr: false,
            no_shuffle: true,
            weight_clip: 0.0,
            warmup_steps: 1,
            max_grad_norm: 1.0,
            lean_head_chunk: 4,
            seed: 42,
            checkpoint_layers: true,
            opd_weight: 0.0,
            ce_weight: 1.0,
            loop_ctrl_start: 0,
            loop_ctrl_end: 0,
            loop_lr: 0.0,
            special_head_start: spec_start,
            special_head_end: spec_end,
            special_head_lr: 2e-2,
        };

        let recs = run_sit_all(
            &tail,
            &lora,
            &loop_deltas,
            &special_head,
            &mut tape,
            &rows[..3],
            &rows[..1],
            &cache_dir,
            &out_dir,
            &scfg,
        )
        .unwrap();
        assert_eq!(recs.len(), 5, "epoch 0 + 4 epochs");
        assert!(
            recs.last().unwrap().train_ce < recs[0].train_ce,
            "train_ce must decrease: init={} final={}",
            recs[0].train_ce,
            recs.last().unwrap().train_ce
        );
        assert!(
            recs.last().unwrap().val_ce < recs[0].val_ce,
            "val_ce must decrease so best checkpoint is written"
        );

        let latest_sp = out_dir.join("latest_special_head_deltas.gguf");
        let best_sp = out_dir.join("best_special_head_deltas.gguf");
        assert!(latest_sp.is_file(), "must write latest_special_head_deltas.gguf");
        assert!(best_sp.is_file(), "must write best_special_head_deltas.gguf");
        assert!(out_dir.join("ckpt-epoch-00/special_head_deltas.gguf").is_file());
        assert!(out_dir.join("ckpt-epoch-04/special_head_deltas.gguf").is_file());

        let loaded = gguf::load_special_head_delta_f32(&latest_sp, 1.0).unwrap();
        assert_eq!(loaded.start, spec_start);
        assert_eq!(loaded.end, spec_end);
        assert_eq!(loaded.d_model, cfg.hidden);
        let rms = (loaded.delta.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>()
            / loaded.delta.len() as f64)
            .sqrt();
        assert!(rms > 1e-4, "trained special_head delta must be non-zero, got rms={rms}");

        // Verify train.jsonl logged special_head_rms and special_head_max
        let log_txt = fs::read_to_string(out_dir.join("train.jsonl")).unwrap();
        let last_log: serde_json::Value = serde_json::from_str(log_txt.lines().last().unwrap()).unwrap();
        assert!(last_log["special_head_rms"].as_f64().unwrap() > 0.0);
        assert!(last_log["special_head_max"].as_f64().unwrap() > 0.0);

        // Verify recut-eval with --special-head reproduces final epoch val_ce
        let eval_pts = eval_scale_sweep_with_special(
            &tail,
            &mut tape,
            &rows[..1],
            &cache_dir,
            Some(&out_dir.join("latest.gguf")),
            None,
            Some(&latest_sp),
            &[(0.0, 0.0, 0.0), (1.0, 0.0, 1.0)],
            4,
        )
        .unwrap();
        assert!((eval_pts[0].val_ce - recs[0].val_ce).abs() < 1e-4);
        assert!((eval_pts[1].val_ce - recs.last().unwrap().val_ce).abs() < 1e-4);
    }

    #[test]
    fn recut_sit_special_head_e2e_cpu() {
        run_tiny_special_head_sit_e2e(CpuDevice::<f32>::new());
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn recut_sit_special_head_e2e_metal() {
        run_tiny_special_head_sit_e2e(crate::metal::MetalDevice::new().expect("Metal device"));
    }

    #[test]
    fn causal_rel_bias_on_tape_matches_reference_fwd_and_bwd() {
        for &(nh, t, ext, d_rel, proj_transposed) in &[
            (3usize, 5usize, 8usize, 4usize, true),
            (3, 5, 8, 4, false),
            (2, 7, 4, 3, true),
            (2, 7, 4, 3, false),
            (2, 4, 4, 3, false),
        ] {
            let mut tape = Tape::new(CpuDevice::<f32>::new());
            let relh_v: Vec<f32> = (0..nh * t * d_rel)
                .map(|i| ((i as f32 * 0.37).sin()) * 0.5)
                .collect();
            let proj_shape = if proj_transposed { [ext, d_rel] } else { [d_rel, ext] };
            let proj_v: Vec<f32> = (0..ext * d_rel)
                .map(|i| ((i as f32 * 0.53 + 1.0).cos()) * 0.4)
                .collect();
            let g_v: Vec<f32> = (0..nh * t * t)
                .map(|i| ((i as f32 * 0.19 - 0.7).sin()) * 0.6)
                .collect();

            let relh = tape.leaf_f32("relh", &[nh * t, d_rel], &relh_v, Life::Step, true).unwrap();
            let proj = tape.leaf_f32("proj", &proj_shape, &proj_v, Life::Step, true).unwrap();
            let bias = causal_rel_bias_on_tape(&mut tape, &relh, &proj, nh, t, ext, proj_transposed).unwrap();
            let g_seed: Vec<f64> = g_v.iter().map(|&v| v as f64).collect();
            tape.backward(&bias, Some(&g_seed)).unwrap();

            let got_bias = tape.read(&bias).unwrap();
            let g_relh_t = tape.grad(&relh).unwrap();
            let g_proj_t = tape.grad(&proj).unwrap();
            let got_g_relh = tape.read(&g_relh_t).unwrap();
            let got_g_proj = tape.read(&g_proj_t).unwrap();

            // Exact scalar reference for forward + backward
            let mut exp_bias = vec![0.0f64; nh * t * t];
            let mut exp_g_relh = vec![0.0f64; nh * t * d_rel];
            let mut exp_g_proj = vec![0.0f64; ext * d_rel];
            for h in 0..nh {
                for i in 0..t {
                    for j in 0..t {
                        let out_idx = (h * t + i) * t + j;
                        if j <= i && i - j < ext {
                            let dist = i - j;
                            let gv = g_v[out_idx] as f64;
                            let mut s = 0.0f64;
                            for r in 0..d_rel {
                                let ri = (h * t + i) * d_rel + r;
                                let pi = if proj_transposed { dist * d_rel + r } else { r * ext + dist };
                                s += (relh_v[ri] as f64) * (proj_v[pi] as f64);
                                exp_g_relh[ri] += gv * (proj_v[pi] as f64);
                                exp_g_proj[pi] += gv * (relh_v[ri] as f64);
                            }
                            exp_bias[out_idx] = s;
                        }
                    }
                }
            }
            for (k, (&a, &b)) in got_bias.iter().zip(&exp_bias).enumerate() {
                assert!((a - b).abs() < 1e-5, "bias[{k}] got={a} exp={b} ({nh},{t},{ext},{d_rel},{proj_transposed})");
            }
            for (k, (&a, &b)) in got_g_relh.iter().zip(&exp_g_relh).enumerate() {
                assert!((a - b).abs() < 1e-4, "g_relh[{k}] got={a} exp={b} ({nh},{t},{ext},{d_rel},{proj_transposed})");
            }
            for (k, (&a, &b)) in got_g_proj.iter().zip(&exp_g_proj).enumerate() {
                assert!((a - b).abs() < 1e-4, "g_proj[{k}] got={a} exp={b} ({nh},{t},{ext},{d_rel},{proj_transposed})");
            }
        }
    }
}
