//! Multi-shard GGUF loader for GPT-OSS bodies (Q8_0/F32 attention & head + packed MXFP4 experts + folded LoRA dress).

use std::collections::HashMap;
use std::fs::File;
use std::path::{Path, PathBuf};

use memmap2::Mmap;

use crate::lora::gguf::{self, Info, TensorInfo, Value, TYPE_MXFP4};
use crate::core::{DType, Device, Life, Tape, Tensor};

use super::body::{GptOssBody, GptOssLayer};
use super::config::GptOssConfig;

/// One static worn LoRA GGUF adapter folded into base linear projections at load time (`scale * (alpha / rank) * B @ A`).
#[derive(Clone, Debug)]
pub struct DressSpec {
    pub path: PathBuf,
    pub scale: f32,
}

/// Memory-mapped multi-shard GGUF pack (`00001-of-00002.gguf`, ...).
pub struct GgufPack {
    shards: Vec<(Mmap, Info)>,
    index: HashMap<String, usize>,
}

impl GgufPack {
    pub fn open(paths: &[PathBuf]) -> Result<Self, String> {
        if paths.is_empty() {
            return Err("gguf pack: no shard paths given".into());
        }
        let mut shards = Vec::with_capacity(paths.len());
        let mut index = HashMap::new();
        for (si, p) in paths.iter().enumerate() {
            let f = File::open(p).map_err(|e| format!("open {}: {e}", p.display()))?;
            // Safety: read-only memory mapping of sealed GGUF shard files.
            let map = unsafe { Mmap::map(&f) }.map_err(|e| format!("mmap {}: {e}", p.display()))?;
            let info = gguf::decode_any(&map).map_err(|e| format!("decode {}: {e}", p.display()))?;
            for t in &info.tensors {
                index.insert(t.name.clone(), si);
            }
            shards.push((map, info));
        }
        Ok(GgufPack { shards, index })
    }

    pub fn raw(&self, name: &str) -> Result<(&[u8], &TensorInfo), String> {
        let &si = self.index.get(name).ok_or_else(|| format!("missing GGUF tensor {name}"))?;
        let (map, info) = &self.shards[si];
        info.raw(map, name).map_err(|e| e.to_string())
    }

    pub fn dequant_f32(&self, name: &str) -> Result<Vec<f32>, String> {
        let &si = self.index.get(name).ok_or_else(|| format!("missing GGUF tensor {name}"))?;
        let (map, info) = &self.shards[si];
        info.dequant_f32(map, name).map_err(|e| e.to_string())
    }
}

/// Folded LoRA deltas per `(layer, mod_name)` (`attn_q`, `attn_k`, `attn_v`, `attn_output`) -> `(rows, cols, delta_f32)`.
type DressDeltas = HashMap<(usize, String), Vec<f32>>;

fn load_dress_deltas(specs: &[DressSpec], lo: usize, hi: usize) -> Result<DressDeltas, String> {
    let mut deltas: DressDeltas = HashMap::new();
    for spec in specs {
        if spec.scale == 0.0 {
            continue;
        }
        let bytes = std::fs::read(&spec.path).map_err(|e| format!("read dress {}: {e}", spec.path.display()))?;
        let info = gguf::decode_any(&bytes).map_err(|e| format!("decode dress {}: {e}", spec.path.display()))?;
        let alpha = match info.get("adapter.lora.alpha") {
            Some(Value::F32(v)) => *v,
            _ => return Err(format!("dress {} missing f32 adapter.lora.alpha", spec.path.display())),
        };
        for t in &info.tensors {
            let Some(stem) = t.name.strip_suffix(".lora_a") else { continue };
            let parts: Vec<&str> = stem.split('.').collect();
            if parts.len() < 3 || parts[0] != "blk" {
                continue;
            }
            let Ok(il) = parts[1].parse::<usize>() else { continue };
            if il < lo || il >= hi {
                continue;
            }
            let mod_name = parts[2].to_string();
            let b_name = format!("{stem}.lora_b");
            let a_vals = info.dequant_f32(&bytes, &t.name).map_err(|e| e.to_string())?;
            let b_vals = info.dequant_f32(&bytes, &b_name).map_err(|e| e.to_string())?;
            let b_info = info.tensor(&b_name).ok_or_else(|| format!("missing {b_name}"))?;
            // GGUF ne is reversed: lora_a numpy [rank, in] -> ne [in, rank]; lora_b numpy [out, rank] -> ne [rank, out]
            let (in_dim, rank) = (t.ne[0] as usize, t.ne[1] as usize);
            let out_dim = b_info.ne[1] as usize;
            let mult = spec.scale * alpha / rank as f32;
            let entry = deltas.entry((il, mod_name)).or_insert_with(|| vec![0.0f32; out_dim * in_dim]);
            for o in 0..out_dim {
                for r in 0..rank {
                    let bv = b_vals[o * rank + r] * mult;
                    for i in 0..in_dim {
                        entry[o * in_dim + i] += bv * a_vals[r * in_dim + i];
                    }
                }
            }
        }
    }
    Ok(deltas)
}

fn upload_f32<D: Device + 'static>(tape: &mut Tape<D>, name: &str, shape: &[usize], vals: &[f32]) -> Result<Tensor, String> {
    let f64s: Vec<f64> = vals.iter().map(|&v| v as f64).collect();
    tape.leaf(name, shape, DType::F32, &f64s, Life::Persistent, false).map_err(|e| e.to_string())
}

/// Load layers `[lo, hi)` (plus optional embed and/or lm_head) from GGUF shards onto `tape`.
pub fn load_body<D: Device + 'static>(
    shards: &[PathBuf],
    dress: &[DressSpec],
    cfg: &GptOssConfig,
    lo: usize,
    hi: usize,
    with_embed: bool,
    with_head: bool,
    tape: &mut Tape<D>,
) -> Result<GptOssBody, String> {
    let pack = GgufPack::open(shards)?;
    let deltas = load_dress_deltas(dress, lo, hi)?;
    let (h, nh, nkv, hd, ne) = (cfg.hidden, cfg.n_heads, cfg.n_kv_heads, cfg.head_dim, cfg.n_experts);

    let embed = if with_embed {
        let v = pack.dequant_f32("token_embd.weight")?;
        Some(upload_f32(tape, "token_embd.weight", &[cfg.vocab, h], &v)?)
    } else {
        None
    };

    let mut layers = HashMap::new();
    for il in lo..hi {
        let load_vec = |tape: &mut Tape<D>, suffix: &str, shape: &[usize]| -> Result<Tensor, String> {
            let tname = format!("blk.{il}.{suffix}");
            let v = pack.dequant_f32(&tname)?;
            upload_f32(tape, &tname, shape, &v)
        };
        let load_lin = |tape: &mut Tape<D>, mod_name: &str, out_d: usize, in_d: usize| -> Result<Tensor, String> {
            let tname = format!("blk.{il}.{mod_name}.weight");
            let mut w = pack.dequant_f32(&tname)?;
            if let Some(dw) = deltas.get(&(il, mod_name.to_string())) {
                for (a, &b) in w.iter_mut().zip(dw) {
                    *a += b;
                }
            }
            upload_f32(tape, &tname, &[out_d, in_d], &w)
        };
        let load_mxfp4 = |tape: &mut Tape<D>, kind: &str| -> Result<Tensor, String> {
            let tname = format!("blk.{il}.ffn_{kind}_exps.weight");
            let (raw, info) = pack.raw(&tname)?;
            if info.dtype != TYPE_MXFP4 {
                return Err(format!("{tname}: expected MXFP4 (type {TYPE_MXFP4}), got {}", info.dtype));
            }
            tape.leaf_bytes(&tname, raw, Life::Persistent).map_err(|e| e.to_string())
        };

        let layer = GptOssLayer {
            il,
            swa: cfg.is_swa(il),
            attn_norm: load_vec(tape, "attn_norm.weight", &[h])?,
            post_norm: load_vec(tape, "post_attention_norm.weight", &[h])?,
            wq: load_lin(tape, "attn_q", nh * hd, h)?,
            wk: load_lin(tape, "attn_k", nkv * hd, h)?,
            wv: load_lin(tape, "attn_v", nkv * hd, h)?,
            wo: load_lin(tape, "attn_output", h, nh * hd)?,
            bq: load_vec(tape, "attn_q.bias", &[nh * hd])?,
            bk: load_vec(tape, "attn_k.bias", &[nkv * hd])?,
            bv: load_vec(tape, "attn_v.bias", &[nkv * hd])?,
            bo: load_vec(tape, "attn_output.bias", &[h])?,
            sinks: load_vec(tape, "attn_sinks.weight", &[nh])?,
            router: load_vec(tape, "ffn_gate_inp.weight", &[ne, h])?,
            router_b: load_vec(tape, "ffn_gate_inp.bias", &[ne])?,
            exp_gate: load_mxfp4(tape, "gate")?,
            exp_up: load_mxfp4(tape, "up")?,
            exp_down: load_mxfp4(tape, "down")?,
            exp_b_gate: load_vec(tape, "ffn_gate_exps.bias", &[ne, h])?,
            exp_b_up: load_vec(tape, "ffn_up_exps.bias", &[ne, h])?,
            exp_b_down: load_vec(tape, "ffn_down_exps.bias", &[ne, h])?,
        };
        layers.insert(il, layer);
    }

    let (out_norm, lm_head) = if with_head {
        let on = pack.dequant_f32("output_norm.weight")?;
        let hd_w = pack.dequant_f32("output.weight")?;
        (
            Some(upload_f32(tape, "output_norm.weight", &[h], &on)?),
            Some(upload_f32(tape, "output.weight", &[cfg.vocab, h], &hd_w)?),
        )
    } else {
        (None, None)
    };

    Ok(GptOssBody { cfg: cfg.clone(), lo, hi, embed, layers, out_norm, lm_head })
}

/// Resolve a glob or comma-separated shard list into sorted paths.
pub fn resolve_shards(paths: &[PathBuf]) -> Result<Vec<PathBuf>, String> {
    let mut out = paths.to_vec();
    out.sort();
    for p in &out {
        if !Path::new(p).is_file() {
            return Err(format!("shard not found: {}", p.display()));
        }
    }
    Ok(out)
}
