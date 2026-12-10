//! Ragged LoopMoe-2 GGUF engine (`recut-t2d`, `IQ2_XXS`/`IQ2_S` experts) on `Tape<D>` (CPU & Apple Metal).
//!
//! Designed for 128 GB-class bodies (`small2-recut-t2d-xxs2s-f14.gguf`, 48 layers, ragged experts per layer,
//! `attn_res` block size 6, SWA-1024 + global dynamic sconv, relative position bias, per-token attention sinks,
//! `SiTU(4, 25)` MoE, `softcap=30` unpadded `LeanHead`):
//! - **Layer-by-layer parity** (`forward_layerwise`): loads 1 layer at a time (`~4 GB` peak RAM) to prove exact
//!   top-K logits/logprobs against a live Annul seat (`g14`) before sitting a single step.
//! - **Layer-outer boundary cache** (`build_boundary_cache`): runs `0..start` (`L0..L35`) loading 1 layer at a time
//!   over all rows (`~4 GB` peak RAM) and saves exact `(h, blocks[0..start/block_size])` per row on disk.
//! - **Tail-resident LoRA sit** (`run_lora_sit`): loads `[start..n_layers)` + head (`~31 GB` for `L36..L47` + head),
//!   trains attention LoRA (`q,k,v,o`, `r64`, `a32`, `B=0`) with checkpointed per-layer backward, grad accumulation,
//!   AdamW + warmup + cosine decay, save(0) identity gate, and Annul GGUF sidecar export (`blk.{L}.attn_*.weight.lora_{a,b}`).

use std::collections::HashMap;
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::rc::Rc;
use std::sync::atomic::{AtomicU64, Ordering};

use rand_chacha::rand_core::{Rng, SeedableRng};
use rand_chacha::ChaCha20Rng;
use serde::{Deserialize, Serialize};

use crate::lora::gguf::{self, TypedTensor, Value, TYPE_F32, TYPE_IQ2_S, TYPE_IQ2_XXS};
use crate::core::{DType, Device, Life, MaskKind, Op, Result as CoreResult, Tape, Tensor};
use crate::gpt_oss::load::GgufPack;
use crate::gpt_oss::sit::SitRow;
use crate::round::adamw::{clip_grad_norm, lr_at, AdamW};

/// Parsed LoopMoe-2 GGUF architecture configuration (supports ragged expert counts per layer).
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
        let arch = info.get_str("general.architecture").unwrap_or("loop_moe").to_string();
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
        })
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

/// Expert storage: packed quantized IQ2_XXS/IQ2_S bytes (real `recut-t2d` GGUF) or F32 (synthetic unit tests).
#[derive(Clone)]
pub enum ExpertWeights {
    Iq2 { gate_up: Tensor, down: Tensor },
    F32 { gate_up: Tensor, down: Tensor },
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
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum LoraProj {
    Q,
    K,
    V,
    O,
}

impl LoraProj {
    pub fn stem(self) -> &'static str {
        match self {
            LoraProj::Q => "attn_q",
            LoraProj::K => "attn_k",
            LoraProj::V => "attn_v",
            LoraProj::O => "attn_output",
        }
    }

    pub fn parse_list(s: &str) -> Result<Vec<LoraProj>, String> {
        let mut out = Vec::new();
        for tok in s.split(',').map(|x| x.trim().to_ascii_lowercase()).filter(|x| !x.is_empty()) {
            let p = match tok.as_str() {
                "q" | "attn_q" => LoraProj::Q,
                "k" | "attn_k" => LoraProj::K,
                "v" | "attn_v" => LoraProj::V,
                "o" | "o_proj" | "attn_output" => LoraProj::O,
                other => return Err(format!("unknown LoRA target {other:?} (want q,k,v,o)")),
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
    let bytes = fs::read(path).map_err(|e| format!("read lora {}: {e}", path.display()))?;
    let info = gguf::decode_any(&bytes).map_err(|e| format!("decode lora {}: {e}", path.display()))?;
    let alpha = match info.get("adapter.lora.alpha") {
        Some(Value::F32(v)) => *v,
        _ => return Err(format!("lora {} missing f32 adapter.lora.alpha", path.display())),
    };
    let mut out: FoldedLora = HashMap::new();
    for t in &info.tensors {
        let Some(stem) = t.name.strip_suffix(".lora_a") else { continue };
        let parts: Vec<&str> = stem.split('.').collect();
        if parts.len() < 3 || parts[0] != "blk" {
            continue;
        }
        let Ok(il) = parts[1].parse::<usize>() else { continue };
        let mod_name = parts[2].to_string();
        let b_name = format!("{stem}.lora_b");
        let a_vals = info.dequant_f32(&bytes, &t.name).map_err(|e| e.to_string())?;
        let b_vals = info.dequant_f32(&bytes, &b_name).map_err(|e| e.to_string())?;
        let b_info = info.tensor(&b_name).ok_or_else(|| format!("missing {b_name}"))?;
        let (in_d, rank) = (t.ne[0] as usize, t.ne[1] as usize);
        let out_d = b_info.ne[1] as usize;
        let mult = scale * alpha / rank as f32;
        let entry = out.entry((il, mod_name)).or_insert_with(|| vec![0.0f32; out_d * in_d]);
        for o in 0..out_d {
            for r in 0..rank {
                let bv = b_vals[o * rank + r] * mult;
                for i in 0..in_d {
                    entry[o * in_d + i] += bv * a_vals[r * in_d + i];
                }
            }
        }
    }
    Ok(out)
}

fn upload_f32<D: Device + 'static>(tape: &mut Tape<D>, name: &str, shape: &[usize], vals: &[f32]) -> Result<Tensor, String> {
    let f64s: Vec<f64> = vals.iter().map(|&v| v as f64).collect();
    tape.leaf(name, shape, DType::F32, &f64s, Life::Persistent, false).map_err(|e| e.to_string())
}

/// Load one LoopMoe-2 layer `il` from `pack` onto `tape` (packed IQ2_XXS/IQ2_S experts kept compressed!).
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
    } else {
        let gu_v = pack.dequant_f32(&gu_name)?;
        let dn_v = pack.dequant_f32(&dn_name)?;
        ExpertWeights::F32 {
            gate_up: upload_f32(tape, &gu_name, &[ne, 2 * cfg.moe_inter, h], &gu_v)?,
            down: upload_f32(tape, &dn_name, &[ne, h, cfg.moe_inter], &dn_v)?,
        }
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
        // Drop padded vocab rows [vocab_unpadded..vocab_padded] to match Annul `loop_moe.cpp:466`
        head.truncate(cfg.vocab_unpadded * cfg.hidden);
        let output_res_query = upload_f32(tape, "output_res_query.weight", &[1, cfg.hidden], &orq)?;
        let output_norm = upload_f32(tape, "output_norm.weight", &[cfg.hidden], &on)?;
        let lm_head = upload_f32(tape, "output.weight", &[cfg.vocab_unpadded, cfg.hidden], &head)?;
        Ok(RecutTail { cfg, start, layers, output_res_query, output_norm, lm_head })
    }
}

// ---------- Core differentiable LoopMoe-2 ops on Tape<D> ----------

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

fn unique_input<D: Device + 'static>(tape: &mut Tape<D>, tag: &str, shape: &[usize], data: &[f64]) -> CoreResult<Tensor> {
    let n = INPUT_SEQ.fetch_add(1, Ordering::Relaxed);
    tape.input(&format!("{tag}.{n}"), shape, DType::F32, data)
}

fn zeros_t<D: Device + 'static>(tape: &mut Tape<D>, name: &str, shape: &[usize]) -> CoreResult<Tensor> {
    let n: usize = shape.iter().product();
    unique_input(tape, name, shape, &vec![0.0f64; n])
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

impl RecutLayer {
    /// Forward pass of one LoopMoe-2 layer (`h [T, H]`, `blocks` prior block states) -> `h_out [T, H]`.
    /// Note: caller updates `blocks` with `if il % block_size == 0 { blocks.push(h.clone()); }` AFTER calling.
    pub fn forward<D: Device + 'static>(
        &self,
        tape: &mut Tape<D>,
        h: &Tensor,
        blocks: &[Tensor],
        cfg: &RecutConfig,
        loras: &[LoraSite],
    ) -> CoreResult<Tensor> {
        let (t, hidden) = (h.shape[0], cfg.hidden);
        let (nh, nkv, hd, d_rel, k) = (cfg.n_heads, cfg.n_kv_heads, cfg.head_dim, cfg.d_rel, cfg.conv_k);
        let eps = cfg.rms_eps;
        let log = (!self.is_swa).then_some((cfg.log_scale_alpha, cfg.log_scale_floor));

        // 1. Input attn_res + norm
        let (q_in, k_in, v_in) = match &self.in_norm {
            LayerInNorm::Swa(w) => {
                let x = match &self.attn_res_query {
                    Some(q) => attn_res(tape, blocks, h, q, eps)?.swap_remove(0),
                    None => h.clone(),
                };
                let y = rms_opt(tape, &x, Some(w), eps)?;
                (y.clone(), y.clone(), y)
            }
            LayerInNorm::Global { q: wq, k: wk, v: wv } => {
                let (qh, kh, vh) = match &self.attn_res_query {
                    Some(rq) => {
                        let mut o = attn_res(tape, blocks, h, rq, eps)?;
                        let vh = o.pop().unwrap();
                        let kh = o.pop().unwrap();
                        (o.pop().unwrap(), kh, vh)
                    }
                    None => (h.clone(), h.clone(), h.clone()),
                };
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

        let rel_raw = tape.op(Op::Matmul { ta: false, tb: true }, &[&q_in, &self.wrel])?;
        let rel = head_norm(tape, &rel_raw, nh, d_rel, Some(&self.rel_clip), cfg.rel_clip, log)?;
        let sinks = tape.op(Op::Matmul { ta: false, tb: true }, &[&q_in, &self.wsink])?; // [T, nh]

        // Attention scores + sliced relative bias + mask + per-row sink
        let group = nh / nkv;
        let qh = to_heads(tape, &q, nh, hd, 1)?;
        let kh = to_heads(tape, &kk, nkv, hd, group)?;
        let vh = to_heads(tape, &vv, nkv, hd, group)?;
        let s = tape.op(Op::Bmm { ta: false, tb: true }, &[&qh, &kh])?; // [nh, T, T]
        let s = tape.op(Op::Scale((hd as f64).powf(-0.5)), &[&s])?;

        // Slice rel_bias to `use_ext = min(T, ext)` since max valid causal distance is T - 1!
        let ext = cfg.rel_extent_of(self.il);
        let use_ext = t.min(ext);
        let rb_slice = if use_ext < ext {
            tape.op(Op::GetRows { ids: ids_rc(0..use_ext) }, &[&self.rel_bias])?
        } else {
            self.rel_bias.clone()
        };
        let relh = to_heads(tape, &rel, nh, d_rel, 1)?;
        let relh = tape.op(Op::Reshape { shape: sh_rc(&[nh * t, d_rel]) }, &[&relh])?;
        // rel_bias is [use_ext, d_rel] -> relh @ rb_slice^T = [nh * T, use_ext]
        // Append 1 zero column via Concat and transpose to [T * (use_ext + 1), nh] so `at` has length T*T (48x smaller!).
        let table = tape.op(Op::Matmul { ta: false, tb: true }, &[&relh, &rb_slice])?; // [nh * T, use_ext]
        let z1 = zeros_t(tape, "rb_z1", &[nh * t, 1])?;
        let table = tape.op(Op::Concat, &[&table, &z1])?; // [nh * T, use_ext + 1]
        let ext1 = use_ext + 1;
        let table = tape.op(Op::Reshape { shape: sh_rc(&[nh, t, ext1]) }, &[&table])?;
        let table = tape.op(Op::Permute { perm: sh_rc(&[1, 2, 0]) }, &[&table])?; // [T, ext1, nh]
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
        let bias = tape.op(Op::GetRows { ids: Rc::from(at) }, &[&table])?; // [T * T, nh]
        let bias = tape.op(Op::Reshape { shape: sh_rc(&[t, t, nh]) }, &[&bias])?;
        let bias = tape.op(Op::Permute { perm: sh_rc(&[2, 0, 1]) }, &[&bias])?; // [nh, T, T]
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

        let gate_lin = tape.op(Op::Matmul { ta: false, tb: true }, &[&q_in, &self.wgate])?;
        let gate = tape.op(Op::Sigmoid, &[&gate_lin])?;
        let gated = tape.op(Op::Mul, &[&ctx, &gate])?;
        let attn_o = linear_with_lora(tape, &gated, &self.wo, LoraProj::O, loras)?;
        let attn_o = static_conv(tape, &attn_o, &self.attn_post_conv, k)?;

        // 3. Block residual boundary (Annul `loop_moe.cpp:400-405`)
        let mut own_blocks;
        let (eff_blocks, ffn_inp): (&[Tensor], Tensor) = if self.il.is_multiple_of(cfg.attn_res_block_size) {
            own_blocks = blocks.to_vec();
            own_blocks.push(h.clone());
            (&own_blocks, attn_o)
        } else {
            let res = tape.op(Op::Add, &[h, &attn_o])?;
            (blocks, res)
        };

        // 4. MoE FFN with sigmoid router + SiTU(beta, linear_beta) + IQ2_XXS/IQ2_S experts
        let m_mix = attn_res(tape, eff_blocks, &ffn_inp, &self.ffn_res_query, eps)?.swap_remove(0);
        let xn = rms_opt(tape, &m_mix, Some(&self.ffn_norm), eps)?;

        let r_logits = tape.op(Op::Matmul { ta: false, tb: true }, &[&xn, &self.router])?; // [T, E]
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
                let ka = sv[ti * ne + a] + self.router_bias[a];
                let kb = sv[ti * ne + b] + self.router_bias[b];
                kb.total_cmp(&ka).then_with(|| a.cmp(&b))
            });
            for &ei in &order[..topk] {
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
        let gu = match &self.experts {
            ExpertWeights::Iq2 { gate_up, .. } => tape.op(
                Op::GroupedMatmulIq2Xxs { ids: exp_rc.clone(), e: ne, n: 2 * inter, k: hidden },
                &[&x_exp, gate_up],
            )?,
            ExpertWeights::F32 { gate_up, .. } => {
                tape.op(Op::GroupedMatmul { ids: exp_rc.clone(), tw: true }, &[&x_exp, gate_up])?
            }
        };
        // Contiguous halves: [0..inter] = gate, [inter..2*inter] = up (Annul `llama-graph.cpp:2622-2626`)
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

        let d_out = match &self.experts {
            ExpertWeights::Iq2 { down, .. } => {
                tape.op(Op::GroupedMatmulIq2S { ids: exp_rc, e: ne, n: hidden, k: inter }, &[&act, down])?
            }
            ExpertWeights::F32 { down, .. } => {
                tape.op(Op::GroupedMatmul { ids: exp_rc, tw: true }, &[&act, down])?
            }
        };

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
        let mut h = h_in.clone();
        let mut blocks = blocks_in.to_vec();
        for il in self.start..self.cfg.n_layers {
            let lay = self.layers[&il].clone();
            let cfg = self.cfg.clone();
            let layer_loras = lora.map(|l| l.layer_sites(il)).unwrap_or_default();
            let h_prev = h.clone();
            h = if checkpoint {
                let nb = blocks.len();
                let mut ins = Vec::with_capacity(1 + nb + layer_loras.len() * 2);
                ins.push(h.clone());
                ins.extend(blocks.iter().cloned());
                for s in &layer_loras {
                    ins.push(s.a.clone());
                    ins.push(s.b.clone());
                }
                let metas: Vec<(usize, LoraProj, usize, f64)> =
                    layer_loras.iter().map(|s| (s.layer, s.proj, s.rank, s.alpha)).collect();
                let out = tape.checkpoint(&ins, move |tp, i| {
                    let h0 = &i[0];
                    let blks = &i[1..1 + nb];
                    let mut ls = Vec::with_capacity(metas.len());
                    for (idx, &(layer, proj, rank, alpha)) in metas.iter().enumerate() {
                        ls.push(LoraSite {
                            layer,
                            proj,
                            rank,
                            alpha,
                            a: i[1 + nb + 2 * idx].clone(),
                            b: i[1 + nb + 2 * idx + 1].clone(),
                        });
                    }
                    Ok(vec![lay.forward(tp, h0, blks, &cfg, &ls)?])
                })?;
                out[0].clone()
            } else {
                lay.forward(tape, &h, &blocks, &cfg, &layer_loras)?
            };
            if il.is_multiple_of(self.cfg.attn_res_block_size) {
                blocks.push(h_prev);
            }
        }
        let mixed = attn_res(tape, &blocks, &h, &self.output_res_query, self.cfg.rms_eps)?.swap_remove(0);
        rms_opt(tape, &mixed, Some(&self.output_norm), self.cfg.rms_eps)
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
        let n_tgt = targets.len();
        let row_ids: Rc<[u32]> = Rc::from(((lo - 1) as u32..(lo - 1 + n_tgt) as u32).collect::<Vec<_>>());
        let h_slice = tape.op(Op::GetRows { ids: row_ids }, &[h_norm])?;
        let cap = (self.cfg.final_logit_softcap > 0.0).then_some(self.cfg.final_logit_softcap);
        tape.op(Op::LeanHead { targets: Rc::from(targets.to_vec()), chunk, cap }, &[&h_slice, &self.lm_head])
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

    // 2. Layers 0..n_layers, 1 layer resident at a time
    let mut blocks_vals: Vec<Vec<f64>> = Vec::new();
    for il in 0..cfg.n_layers {
        let mut tape = Tape::new(make_dev()?);
        let layer = load_layer(&pack, &cfg, il, folded.as_ref(), &mut tape)?;
        let h_t = tape.input("h", &[t, h_dim], DType::F32, &h_vals).map_err(|e| e.to_string())?;
        let mut blk_ts = Vec::with_capacity(blocks_vals.len());
        for (bi, bv) in blocks_vals.iter().enumerate() {
            blk_ts.push(tape.input(&format!("b{bi}"), &[t, h_dim], DType::F32, bv).map_err(|e| e.to_string())?);
        }
        let h_next = layer.forward(&mut tape, &h_t, &blk_ts, &cfg, &[]).map_err(|e| e.to_string())?;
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
    if let Some(p) = path.parent() {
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
                g.extend(emb_raw[off..off + h_dim].iter().map(|&v| v as f64));
            }
            let x0 = tape.input("emb", &[t, h_dim], DType::F32, &g).map_err(|e| e.to_string())?;
            let xn = rms_opt(&mut tape, &x0, Some(&norm_w), cfg.rms_eps).map_err(|e| e.to_string())?;
            let vals: Vec<f32> = tape.read(&xn).map_err(|e| e.to_string())?.into_iter().map(|v| v as f32).collect();
            tape.end_step().map_err(|e| e.to_string())?;
            states_h.push(vals);
        }
    }

    // 2. Layer-outer: load 1 layer at a time, advance every row, drop layer
    for il in 0..start {
        let t0 = std::time::Instant::now();
        let mut tape = Tape::new(make_dev()?);
        let layer = load_layer(&pack, &cfg, il, None, &mut tape)?;
        for ri in 0..todo.len() {
            let t = todo[ri].1.len();
            let h_f64: Vec<f64> = states_h[ri].iter().map(|&v| v as f64).collect();
            let h_t = tape.input("h", &[t, h_dim], DType::F32, &h_f64).map_err(|e| e.to_string())?;
            let mut blk_ts = Vec::with_capacity(states_b[ri].len());
            for (bi, bv) in states_b[ri].iter().enumerate() {
                let bf64: Vec<f64> = bv.iter().map(|&v| v as f64).collect();
                blk_ts.push(tape.input(&format!("b{bi}"), &[t, h_dim], DType::F32, &bf64).map_err(|e| e.to_string())?);
            }
            let out = layer.forward(&mut tape, &h_t, &blk_ts, &cfg, &[]).map_err(|e| e.to_string())?;
            let next_h: Vec<f32> = tape.read(&out).map_err(|e| e.to_string())?.into_iter().map(|v| v as f32).collect();
            tape.end_step().map_err(|e| e.to_string())?;
            if il.is_multiple_of(cfg.attn_res_block_size) {
                states_b[ri].push(std::mem::replace(&mut states_h[ri], next_h));
            } else {
                states_h[ri] = next_h;
            }
        }
        eprintln!("[recut-cache] layer {il:02}/{start} done in {:.1}s", t0.elapsed().as_secs_f64());
    }

    // 3. Persist each row atomically
    for (ri, (row_id, _)) in todo.iter().enumerate() {
        save_boundary_f32(&boundary_cache_path(cache_dir, *row_id), &states_h[ri], &states_b[ri])?;
    }
    Ok(todo.len())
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
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct EpochRecord {
    pub epoch: usize,
    pub opt_step: u64,
    pub train_ce: f64,
    pub val_ce: f64,
    pub adapter_path: String,
    pub adapter_sha256: String,
}

fn eval_ce<D: Device + 'static>(
    tail: &RecutTail,
    lora: Option<&RecutLora>,
    tape: &mut Tape<D>,
    rows: &[SitRow],
    cache_dir: &Path,
    chunk: usize,
) -> Result<f64, String> {
    if rows.is_empty() {
        return Ok(0.0);
    }
    let nb = tail.cfg.blocks_before(tail.start);
    let mut sum_nll = 0.0f64;
    let mut sum_toks = 0usize;
    for r in rows {
        let (full, lo) = r.resolved()?;
        let tgt = &full[lo..];
        let (h_v, b_vs) = load_boundary_f64(&boundary_cache_path(cache_dir, r.row), full.len(), tail.cfg.hidden, nb)?;
        let h_t = tape.input("ev_h", &[full.len(), tail.cfg.hidden], DType::F32, &h_v).map_err(|e| e.to_string())?;
        let mut b_ts = Vec::with_capacity(nb);
        for (bi, bv) in b_vs.iter().enumerate() {
            b_ts.push(tape.input(&format!("ev_b{bi}"), &[full.len(), tail.cfg.hidden], DType::F32, bv).map_err(|e| e.to_string())?);
        }
        let h_norm = tail.forward_from_boundary(tape, &h_t, &b_ts, lora, false).map_err(|e| e.to_string())?;
        let lp_t = tail.turn_logprobs(tape, &h_norm, lo, tgt, chunk).map_err(|e| e.to_string())?;
        let lps = tape.read(&lp_t).map_err(|e| e.to_string())?;
        sum_nll += -lps.iter().sum::<f64>();
        sum_toks += tgt.len();
        tape.end_step().map_err(|e| e.to_string())?;
    }
    Ok(sum_nll / sum_toks.max(1) as f64)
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
    fs::create_dir_all(out_dir).map_err(|e| e.to_string())?;
    let params = lora.param_tensors();
    let sizes: Vec<usize> = params.iter().map(|t| t.numel()).collect();
    let mut opt = AdamW::new(&sizes);
    opt.b2 = cfg.beta2;
    let nb = tail.cfg.blocks_before(tail.start);
    let accum = cfg.grad_accum.max(1);
    let steps_per_epoch = train_rows.len().div_ceil(accum) as u64;
    let total_steps = (steps_per_epoch * cfg.epochs as u64).max(1);

    // 1. Save(0) identity gate: B=0 LoRA MUST equal bare validation CE bit-for-bit!
    let eval_set = if val_rows.is_empty() { &train_rows[..train_rows.len().min(8)] } else { val_rows };
    let bare_ce = eval_ce(tail, None, tape, eval_set, cache_dir, cfg.lean_head_chunk)?;
    let init_ce = eval_ce(tail, Some(lora), tape, eval_set, cache_dir, cfg.lean_head_chunk)?;
    if (bare_ce - init_ce).abs() > 1e-4 {
        return Err(format!("REFUSED save(0): B=0 LoRA val CE ({init_ce:.6}) != bare ({bare_ce:.6})"));
    }
    let ck0_dir = out_dir.join("ckpt-epoch-00");
    fs::create_dir_all(&ck0_dir).map_err(|e| e.to_string())?;
    let ck0_path = ck0_dir.join("adapter.gguf");
    let ck0_sha = lora.export_gguf(tape, &tail.cfg.arch, &ck0_path)?;
    let rec0 = EpochRecord {
        epoch: 0,
        opt_step: 0,
        train_ce: init_ce,
        val_ce: init_ce,
        adapter_path: ck0_path.display().to_string(),
        adapter_sha256: ck0_sha,
    };
    eprintln!("[recut-sit] save(0) PASS: bare_ce={bare_ce:.5} == init_ce={init_ce:.5}, total_steps={total_steps}");
    let mut records = vec![rec0];
    let mut best_val = init_ce;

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
            // Fisher-Yates shuffle deterministically per epoch
            for i in (1..order.len()).rev() {
                let j = (rng.next_u64() as usize) % (i + 1);
                order.swap(i, j);
            }
        }

        let mut in_accum = 0usize;
        let mut ep_nll = 0.0f64;
        let mut ep_toks = 0usize;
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
                .forward_from_boundary(tape, &h_t, &b_ts, Some(lora), cfg.checkpoint_layers)
                .map_err(|e| e.to_string())?;
            let lp_t = tail.turn_logprobs(tape, &h_norm, lo, tgt, cfg.lean_head_chunk).map_err(|e| e.to_string())?;
            let lps = tape.read(&lp_t).map_err(|e| e.to_string())?;
            let row_nll = -lps.iter().sum::<f64>();
            if !row_nll.is_finite() {
                return Err(format!("REFUSED non-finite loss at epoch {ep} row {} ({})", r.row, r.id));
            }
            ep_nll += row_nll;
            ep_toks += tgt.len();

            let scale = (r.weight as f64) / ((accum as f64) * (tgt.len().max(1) as f64));
            let seed = vec![-scale; tgt.len()];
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
                let lr = if cfg.constant_lr { cfg.lr } else { lr_at(opt_step, cfg.lr, cfg.warmup_steps, total_steps) };

                let mut ps: Vec<Vec<f32>> = params
                    .iter()
                    .map(|t| Ok(tape.read(t)?.into_iter().map(|v| v as f32).collect()))
                    .collect::<CoreResult<Vec<_>>>()
                    .map_err(|e| e.to_string())?;
                let mut p_refs: Vec<&mut [f32]> = ps.iter_mut().map(|v| v.as_mut_slice()).collect();
                let g_refs: Vec<&[f32]> = acc_g.iter().map(|v| v.as_slice()).collect();
                opt.step(&mut p_refs, &g_refs, lr);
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

                let line = serde_json::json!({
                    "epoch": ep,
                    "row_in_epoch": step_i + 1,
                    "opt_step": opt_step,
                    "lr": lr,
                    "grad_norm": gn,
                    "row_ce": row_nll / tgt.len().max(1) as f64,
                });
                writeln!(log_file, "{line}").map_err(|e| e.to_string())?;
            }
        }

        let train_ce = ep_nll / ep_toks.max(1) as f64;
        let val_ce = eval_ce(tail, Some(lora), tape, eval_set, cache_dir, cfg.lean_head_chunk)?;
        let ck_dir = out_dir.join(format!("ckpt-epoch-{ep:02}"));
        fs::create_dir_all(&ck_dir).map_err(|e| e.to_string())?;
        let ck_path = ck_dir.join("adapter.gguf");
        let sha = lora.export_gguf(tape, &tail.cfg.arch, &ck_path)?;
        let _ = lora.export_gguf(tape, &tail.cfg.arch, &out_dir.join("latest.gguf"))?;
        if val_ce < best_val {
            best_val = val_ce;
            let _ = lora.export_gguf(tape, &tail.cfg.arch, &out_dir.join("best.gguf"))?;
        }
        let rec = EpochRecord {
            epoch: ep,
            opt_step,
            train_ce,
            val_ce,
            adapter_path: ck_path.display().to_string(),
            adapter_sha256: sha,
        };
        fs::write(ck_dir.join("checkpoint.json"), serde_json::to_string_pretty(&rec).unwrap()).map_err(|e| e.to_string())?;
        eprintln!(
            "[recut-sit] epoch {ep:02}/{} done in {:.1}s | step={opt_step} train_ce={train_ce:.5} val_ce={val_ce:.5} best={best_val:.5}",
            cfg.epochs,
            ep_t0.elapsed().as_secs_f64()
        );
        records.push(rec);
    }

    Ok(records)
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
            arch: "loop_moe".into(),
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
}
