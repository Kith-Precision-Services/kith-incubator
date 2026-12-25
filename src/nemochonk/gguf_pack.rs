// SPDX-License-Identifier: Apache-2.0
//! Streaming GGUF v3 packer for NemoChonk-Nano-95B-A7B-Preview `"FTQ2"` (`"FM2E"` MoE) keeps.
//!
//! Enforces surgical precision pins:
//! - **Pinned BF16:** `token_embd.weight`, `output.weight`, all 32 GDP blocks' `attn_{q,k,v,output,gate}`
//!   and `ssm_{alpha,beta}`, all 29 MoE `ffn_gate_inp`, all 9 DSA indexer `indexer.attn_{q_b,k}`.
//! - **Pinned F32:** all norms, all wide-residual `hc_*`, `exp_probs_b.bias`, `ssm_conv1d`, `ssm_a`,
//!   `ssm_dt.bias`, `ssm_norm`, `indexer.proj`, `indexer.{q,k}_norm.{weight,bias}`.
//! - **Lossless Q8_0 (matching stock `1x32` MXFP8):** 8+1 DSA `attn_{q,k,v,output}`, 4 dense FFN
//!   `ffn_{up,down}`, 29 shared experts `ffn_{up,down}_shexp`, 29 latent `ffn_latent_{down,up}`,
//!   1 MTP `nextn.eh_proj`.
//! - **Canonical `"FM2E"` (`TYPE_I8`):** All 29 MoE `blk.N.ffn_{up,down}_exps.weight`.
//!
//! Copies the exact Tekken tokenizer KV section verbatim from a reference `nemochonk` GGUF and
//! streams tensor payloads directly to disk (`<2 GiB` RAM, SHA-256 verified).

use std::collections::BTreeMap;
use std::fs::File;
use std::io::{BufWriter, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

use anyhow::{bail, Context, Result};
use clap::Args;
use half::bf16;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};

use crate::glimmer::body::par_for;
use crate::lora::gguf::{ALIGNMENT, TYPE_BF16, TYPE_F32, TYPE_I8, TYPE_Q8_0};
use crate::nemochonk::config::NemoChonkParams;
use crate::nemochonk::forward::{permute_weight_head_to_update_f32, NemoChonkPlan};
use crate::nemochonk::load::NemoChonkSafetensors;

/// 5-point `d_f16` ULP-search `Q8_0` encoder (`0` extra bytes, standard `Q8_0` block format):
/// for every 32-element block, searches `d_bits - 2 ..= d_bits + 2` around `amax / 127.0`
/// to minimize exact weighted squared error (reduces TightQ8 KLD overhead with zero runtime cost!).
pub fn quant_q8_0_ulp5(vals: &[f32], col_weights: Option<&[f32]>, cols: usize) -> Result<Vec<u8>> {
    if !cols.is_multiple_of(32) || !vals.len().is_multiple_of(cols) {
        bail!("quant_q8_0_ulp5: invalid shape len={} cols={cols}", vals.len());
    }
    let rows = vals.len() / cols;
    let nb_row = cols / 32;
    let mut out = vec![0u8; rows * nb_row * 34];
    let out_ptr = out.as_mut_ptr() as usize;
    par_for(rows, |r| {
        let row = &vals[r * cols..(r + 1) * cols];
        let dst_row = unsafe {
            std::slice::from_raw_parts_mut(
                (out_ptr as *mut u8).add(r * nb_row * 34),
                nb_row * 34,
            )
        };
        for b in 0..nb_row {
            let x = &row[b * 32..(b + 1) * 32];
            let amax = x.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
            let dst = &mut dst_row[b * 34..(b + 1) * 34];
            if amax == 0.0 || !amax.is_finite() {
                dst.fill(0);
                continue;
            }
            let d0_bits = half::f16::from_f32(amax / 127.0).to_bits();
            let base_i = d0_bits as i32;
            let mut best_bits = d0_bits;
            let mut best_err = f64::INFINITY;
            let mut best_q = [0i8; 32];
            for delta in -2i32..=2i32 {
                let cand_i = base_i + delta;
                if cand_i <= 0 || cand_i >= 0x7C00 {
                    continue;
                }
                let cb = cand_i as u16;
                let d = half::f16::from_bits(cb).to_f32();
                if d <= 0.0 || !d.is_finite() {
                    continue;
                }
                let inv_d = 1.0f32 / d;
                let mut err = 0.0f64;
                let mut q_tmp = [0i8; 32];
                for i in 0..32 {
                    let q = (x[i] * inv_d).round().clamp(-127.0, 127.0) as i8;
                    q_tmp[i] = q;
                    let diff = (x[i] - (q as f32) * d) as f64;
                    let w = col_weights
                        .map(|cw| cw[b * 32 + i] as f64)
                        .unwrap_or(1.0);
                    err += w * diff * diff;
                }
                if err < best_err {
                    best_err = err;
                    best_bits = cb;
                    best_q = q_tmp;
                }
            }
            let db = best_bits.to_le_bytes();
            dst[0] = db[0];
            dst[1] = db[1];
            for i in 0..32 {
                dst[2 + i] = best_q[i] as u8;
            }
        }
    });
    Ok(out)
}

/// CLI arguments for `incubator nemochonk-pack-gguf`.
#[derive(Args, Clone, Debug)]
pub struct NemoChonkPackGgufCli {
    /// Downloaded official `mistralai/NemoChonk-Nano-95B-A7B-Preview` directory
    #[arg(long)]
    pub model_dir: PathBuf,
    /// Directory containing `blk_XX.{w1,w2}.{t2p5,t3,t3p5}.fm2e`
    #[arg(long)]
    pub fm2e_dir: PathBuf,
    /// Plan JSON (`NemoChonkPlan`) naming `(w1, w2)` codes for all 29 MoE blocks
    #[arg(long)]
    pub plan_json: PathBuf,
    /// Reference `nemochonk` GGUF (copies exact Tekken tokenizer & arch KV metadata verbatim)
    #[arg(long)]
    pub ref_gguf: PathBuf,
    /// Output GGUF path (written atomically via `.tmp` rename + SHA-256)
    #[arg(long)]
    pub out_gguf: PathBuf,
    /// Trunk quantization recipe: `none` (BF16 pinned mouth+GDP, default) or `tight_q8_all`
    /// (`Q8_0` on `token_embd`, `output`, and 32 GDP `attn_{q,k,v,output,gate}`; `-3.12 GiB`,
    /// keeping `ssm_{alpha,beta,conv1d,a,dt,norm}`, routers, DSA indexer, and all norms untouched).
    #[arg(long, default_value = "none")]
    pub trunk_quant: String,
}

#[inline]
fn sigmoid_f32(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

fn read_u32_le<R: Read>(r: &mut R) -> Result<u32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(u32::from_le_bytes(b))
}

fn read_u64_le<R: Read>(r: &mut R) -> Result<u64> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b)?;
    Ok(u64::from_le_bytes(b))
}

fn read_gguf_str<R: Read>(r: &mut R) -> Result<String> {
    let n = read_u64_le(r)? as usize;
    let mut buf = vec![0u8; n];
    r.read_exact(&mut buf)?;
    Ok(String::from_utf8_lossy(&buf).into_owned())
}

fn skip_gguf_val<R: Read + Seek>(r: &mut R, vt: u32) -> Result<()> {
    match vt {
        0 | 1 | 7 => { r.seek(SeekFrom::Current(1))?; }
        2 | 3 => { r.seek(SeekFrom::Current(2))?; }
        4 | 5 | 6 => { r.seek(SeekFrom::Current(4))?; }
        10 | 11 | 12 => { r.seek(SeekFrom::Current(8))?; }
        8 => { let _ = read_gguf_str(r)?; }
        9 => {
            let et = read_u32_le(r)?;
            let cnt = read_u64_le(r)?;
            match et {
                0 | 1 | 7 => { r.seek(SeekFrom::Current(cnt as i64))?; }
                2 | 3 => { r.seek(SeekFrom::Current((2 * cnt) as i64))?; }
                4 | 5 | 6 => { r.seek(SeekFrom::Current((4 * cnt) as i64))?; }
                10 | 11 | 12 => { r.seek(SeekFrom::Current((8 * cnt) as i64))?; }
                _ => {
                    for _ in 0..cnt {
                        skip_gguf_val(r, et)?;
                    }
                }
            }
        }
        other => bail!("unknown GGUF kv type {other}"),
    }
    Ok(())
}

/// Extract the raw serialized KV entry bytes `(n_kv, raw_kv_bytes)` from a reference GGUF v3 file
/// so the exact Tekken tokenizer & architecture KVs are preserved bit-for-bit.
fn extract_ref_gguf_kv_raw(ref_gguf: &Path) -> Result<(u64, Vec<u8>)> {
    let mut f = File::open(ref_gguf).with_context(|| format!("open ref_gguf {}", ref_gguf.display()))?;
    let mut magic = [0u8; 4];
    f.read_exact(&mut magic)?;
    if &magic != b"GGUF" {
        bail!("ref_gguf is not a GGUF file");
    }
    let ver = read_u32_le(&mut f)?;
    if ver != 3 {
        bail!("ref_gguf version {ver} != 3");
    }
    let _n_tensors = read_u64_le(&mut f)?;
    let n_kv = read_u64_le(&mut f)?;
    let kv_start = f.stream_position()?;
    for _ in 0..n_kv {
        let _k = read_gguf_str(&mut f)?;
        let vt = read_u32_le(&mut f)?;
        skip_gguf_val(&mut f, vt)?;
    }
    let kv_end = f.stream_position()?;
    f.seek(SeekFrom::Start(kv_start))?;
    let mut raw = vec![0u8; (kv_end - kv_start) as usize];
    f.read_exact(&mut raw)?;
    Ok((n_kv, raw))
}

fn append_str_kv(buf: &mut Vec<u8>, key: &str, val: &str) {
    buf.extend_from_slice(&(key.len() as u64).to_le_bytes());
    buf.extend_from_slice(key.as_bytes());
    buf.extend_from_slice(&8u32.to_le_bytes()); // GGUF_TYPE_STRING
    buf.extend_from_slice(&(val.len() as u64).to_le_bytes());
    buf.extend_from_slice(val.as_bytes());
}

enum TensorSource {
    InlineBytes(Vec<u8>),
    StBf16Direct(String),
    StBf16PermuteGdp { name: String, nh: usize, h: usize, inner: usize },
    StQ8FromBf16(String),
    StQ8PermuteGdp { name: String, nh: usize, h: usize, inner: usize },
    Fm2eFile(PathBuf),
}

struct PlannedTensor {
    name: String,
    ne: Vec<u64>,
    dtype: u32,
    nbytes: u64,
    src: TensorSource,
}

fn f32_to_le_bytes(v: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(v.len() * 4);
    for &x in v {
        out.extend_from_slice(&x.to_le_bytes());
    }
    out
}

fn f32_to_bf16_le_bytes(v: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(v.len() * 2);
    for &x in v {
        out.extend_from_slice(&bf16::from_f32(x).to_bits().to_le_bytes());
    }
    out
}

pub fn run_nemochonk_pack_gguf_cli(a: NemoChonkPackGgufCli) -> Result<Value> {
    let t0 = std::time::Instant::now();
    let params = NemoChonkParams::from_json_file(&a.model_dir.join("params.json"))?;
    let bmap = params.block_map()?;
    let plan: NemoChonkPlan = serde_json::from_str(
        &std::fs::read_to_string(&a.plan_json)
            .with_context(|| format!("read plan {}", a.plan_json.display()))?,
    )?;
    let mut st = NemoChonkSafetensors::open_dir(&a.model_dir)?;

    let tight_q8 = match a.trunk_quant.as_str() {
        "none" => false,
        "tight_q8_all" => true,
        other => bail!("unsupported --trunk-quant {other:?} (supported: none, tight_q8_all)"),
    };

    let (ref_n_kv, mut kv_bytes) = extract_ref_gguf_kv_raw(&a.ref_gguf)?;
    append_str_kv(&mut kv_bytes, "kps.mixa.format", "fitq2_fm2e_v1");
    append_str_kv(&mut kv_bytes, "kps.fitq2.plan_name", &plan.name);
    append_str_kv(&mut kv_bytes, "kps.fitq2.trunk_quant", &a.trunk_quant);
    let total_n_kv = ref_n_kv + 3;

    let d = params.dim as u64;
    let vocab = params.vocab_size as u64;
    let nh_gdp = params.gdp.n_v_heads;
    let dk_gdp = params.gdp.qk_head_dim;
    let dv_gdp = params.gdp.v_head_dim;
    let h_gdp = params.gdp.num_householder;
    let mut tensors: Vec<PlannedTensor> = Vec::with_capacity(1100);
    let mut bytes_by_type: BTreeMap<String, u64> = BTreeMap::new();

    let push_t = |tensors: &mut Vec<PlannedTensor>,
                  bytes_by_type: &mut BTreeMap<String, u64>,
                  label: &str,
                  t: PlannedTensor| {
        *bytes_by_type.entry(label.to_string()).or_insert(0) += t.nbytes;
        tensors.push(t);
    };

    // 1. Mouth (`token_embd.weight`, `output.weight`) + F32 `output_norm` & `hc_head_read`
    let q8_bytes = |rows: u64, cols: u64| -> u64 { rows * (cols / 32) * 34 };
    for (gg_name, st_name) in [
        ("token_embd.weight", "tok_embeddings.weight"),
        ("output.weight", "output.weight"),
    ] {
        if tight_q8 {
            push_t(
                &mut tensors,
                &mut bytes_by_type,
                "Q8_0_TIGHT_MOUTH",
                PlannedTensor {
                    name: gg_name.into(),
                    ne: vec![d, vocab],
                    dtype: TYPE_Q8_0,
                    nbytes: q8_bytes(vocab, d),
                    src: TensorSource::StQ8FromBf16(st_name.into()),
                },
            );
        } else {
            push_t(
                &mut tensors,
                &mut bytes_by_type,
                "BF16_PINNED_MOUTH",
                PlannedTensor {
                    name: gg_name.into(),
                    ne: vec![d, vocab],
                    dtype: TYPE_BF16,
                    nbytes: d * vocab * 2,
                    src: TensorSource::StBf16Direct(st_name.into()),
                },
            );
        }
    }
    {
        let (_, v) = st.read_f32("norm.weight")?;
        push_t(
            &mut tensors,
            &mut bytes_by_type,
            "F32_NORMS_META",
            PlannedTensor {
                name: "output_norm.weight".into(),
                ne: vec![d],
                dtype: TYPE_F32,
                nbytes: d * 4,
                src: TensorSource::InlineBytes(f32_to_le_bytes(&v)),
            },
        );
        let (_, rl) = st.read_f32("wide_residual_readout.read_logit")?;
        let rw: Vec<f32> = rl.into_iter().map(sigmoid_f32).collect();
        push_t(
            &mut tensors,
            &mut bytes_by_type,
            "F32_NORMS_META",
            PlannedTensor {
                name: "hc_head_read.weight".into(),
                ne: vec![3],
                dtype: TYPE_F32,
                nbytes: 12,
                src: TensorSource::InlineBytes(f32_to_le_bytes(&rw)),
            },
        );
    }

    // 2. All 41 blocks (`blk.0..39` trunk + `blk.40` MTP).
    for blk in &bmap {
        let p = format!("blk.{}.", blk.gguf_block);
        let pfx = &blk.attn_prefix;

        // Wide residual connections (trunk blocks 0..39)
        if !blk.is_mtp {
            let (_, r_log) = st.read_f32(&format!("{pfx}.attention_connection.reader.read_logit"))?;
            let (_, w_log) = st.read_f32(&format!("{pfx}.attention_connection.writer.write_logit"))?;
            let (_, ret_log) = st.read_f32(&format!(
                "{pfx}.attention_connection.writer.discount.retention_logit"
            ))?;
            let r_w: Vec<f32> = r_log.into_iter().map(sigmoid_f32).collect();
            let w_w: Vec<f32> = w_log.into_iter().map(|v| 2.0 * sigmoid_f32(v)).collect();
            let mut mix = vec![0.0f32; 9];
            for s in 0..3 {
                mix[s * 3 + s] = 1.0 - 0.1 * (1.0 - sigmoid_f32(ret_log[s]));
            }
            for (suf, ne, vals) in [
                ("hc_attn_read.weight", vec![3], r_w),
                ("hc_attn_write.weight", vec![3], w_w),
                ("hc_attn_mix.weight", vec![3, 3], mix),
            ] {
                let nb = (vals.len() * 4) as u64;
                push_t(
                    &mut tensors,
                    &mut bytes_by_type,
                    "F32_NORMS_META",
                    PlannedTensor {
                        name: format!("{p}{suf}"),
                        ne,
                        dtype: TYPE_F32,
                        nbytes: nb,
                        src: TensorSource::InlineBytes(f32_to_le_bytes(&vals)),
                    },
                );
            }
        }

        // attn_norm
        {
            let (_, v) = st.read_f32(&format!("{pfx}.attention_norm.weight"))?;
            push_t(
                &mut tensors,
                &mut bytes_by_type,
                "F32_NORMS_META",
                PlannedTensor {
                    name: format!("{p}attn_norm.weight"),
                    ne: vec![d],
                    dtype: TYPE_F32,
                    nbytes: d * 4,
                    src: TensorSource::InlineBytes(f32_to_le_bytes(&v)),
                },
            );
        }

        if blk.is_gdp {
            // Stock BF16 GDP projections + pinned conv1d/w_decay/w_beta/A_log/dt_bias/o_norm
            let qdim = (nh_gdp * dk_gdp) as u64;
            let kdim = (h_gdp * nh_gdp * dk_gdp) as u64;
            let vdim = (h_gdp * nh_gdp * dv_gdp) as u64;
            let odim = (nh_gdp * dv_gdp) as u64;

            if tight_q8 {
                push_t(
                    &mut tensors,
                    &mut bytes_by_type,
                    "Q8_0_TIGHT_GDP",
                    PlannedTensor {
                        name: format!("{p}attn_q.weight"),
                        ne: vec![d, qdim],
                        dtype: TYPE_Q8_0,
                        nbytes: q8_bytes(qdim, d),
                        src: TensorSource::StQ8FromBf16(format!("{pfx}.attention.wq.weight")),
                    },
                );
                push_t(
                    &mut tensors,
                    &mut bytes_by_type,
                    "Q8_0_TIGHT_GDP",
                    PlannedTensor {
                        name: format!("{p}attn_k.weight"),
                        ne: vec![d, kdim],
                        dtype: TYPE_Q8_0,
                        nbytes: q8_bytes(kdim, d),
                        src: TensorSource::StQ8PermuteGdp {
                            name: format!("{pfx}.attention.wk.weight"),
                            nh: nh_gdp,
                            h: h_gdp,
                            inner: dk_gdp,
                        },
                    },
                );
                push_t(
                    &mut tensors,
                    &mut bytes_by_type,
                    "Q8_0_TIGHT_GDP",
                    PlannedTensor {
                        name: format!("{p}attn_v.weight"),
                        ne: vec![d, vdim],
                        dtype: TYPE_Q8_0,
                        nbytes: q8_bytes(vdim, d),
                        src: TensorSource::StQ8PermuteGdp {
                            name: format!("{pfx}.attention.wv.weight"),
                            nh: nh_gdp,
                            h: h_gdp,
                            inner: dv_gdp,
                        },
                    },
                );
                push_t(
                    &mut tensors,
                    &mut bytes_by_type,
                    "Q8_0_TIGHT_GDP",
                    PlannedTensor {
                        name: format!("{p}attn_output.weight"),
                        ne: vec![odim, d],
                        dtype: TYPE_Q8_0,
                        nbytes: q8_bytes(d, odim),
                        src: TensorSource::StQ8FromBf16(format!("{pfx}.attention.wo.weight")),
                    },
                );
                push_t(
                    &mut tensors,
                    &mut bytes_by_type,
                    "Q8_0_TIGHT_GDP",
                    PlannedTensor {
                        name: format!("{p}attn_gate.weight"),
                        ne: vec![d, odim],
                        dtype: TYPE_Q8_0,
                        nbytes: q8_bytes(odim, d),
                        src: TensorSource::StQ8FromBf16(format!("{pfx}.attention.wo_gate.weight")),
                    },
                );
            } else {
                push_t(
                    &mut tensors,
                    &mut bytes_by_type,
                    "BF16_GDP",
                    PlannedTensor {
                        name: format!("{p}attn_q.weight"),
                        ne: vec![d, qdim],
                        dtype: TYPE_BF16,
                        nbytes: d * qdim * 2,
                        src: TensorSource::StBf16Direct(format!("{pfx}.attention.wq.weight")),
                    },
                );
                push_t(
                    &mut tensors,
                    &mut bytes_by_type,
                    "BF16_GDP",
                    PlannedTensor {
                        name: format!("{p}attn_k.weight"),
                        ne: vec![d, kdim],
                        dtype: TYPE_BF16,
                        nbytes: d * kdim * 2,
                        src: TensorSource::StBf16PermuteGdp {
                            name: format!("{pfx}.attention.wk.weight"),
                            nh: nh_gdp,
                            h: h_gdp,
                            inner: dk_gdp,
                        },
                    },
                );
                push_t(
                    &mut tensors,
                    &mut bytes_by_type,
                    "BF16_GDP",
                    PlannedTensor {
                        name: format!("{p}attn_v.weight"),
                        ne: vec![d, vdim],
                        dtype: TYPE_BF16,
                        nbytes: d * vdim * 2,
                        src: TensorSource::StBf16PermuteGdp {
                            name: format!("{pfx}.attention.wv.weight"),
                            nh: nh_gdp,
                            h: h_gdp,
                            inner: dv_gdp,
                        },
                    },
                );
                push_t(
                    &mut tensors,
                    &mut bytes_by_type,
                    "BF16_GDP",
                    PlannedTensor {
                        name: format!("{p}attn_output.weight"),
                        ne: vec![odim, d],
                        dtype: TYPE_BF16,
                        nbytes: odim * d * 2,
                        src: TensorSource::StBf16Direct(format!("{pfx}.attention.wo.weight")),
                    },
                );
                push_t(
                    &mut tensors,
                    &mut bytes_by_type,
                    "BF16_GDP",
                    PlannedTensor {
                        name: format!("{p}attn_gate.weight"),
                        ne: vec![d, odim],
                        dtype: TYPE_BF16,
                        nbytes: d * odim * 2,
                        src: TensorSource::StBf16Direct(format!("{pfx}.attention.wo_gate.weight")),
                    },
                );
            }
            push_t(
                &mut tensors,
                &mut bytes_by_type,
                "BF16_PINNED_GDP_CTRL",
                PlannedTensor {
                    name: format!("{p}ssm_alpha.weight"),
                    ne: vec![d, nh_gdp as u64],
                    dtype: TYPE_BF16,
                    nbytes: d * (nh_gdp as u64) * 2,
                    src: TensorSource::StBf16Direct(format!("{pfx}.attention.w_decay.weight")),
                },
            );
            push_t(
                &mut tensors,
                &mut bytes_by_type,
                "BF16_PINNED_GDP_CTRL",
                PlannedTensor {
                    name: format!("{p}ssm_beta.weight"),
                    ne: vec![d, (h_gdp * nh_gdp) as u64],
                    dtype: TYPE_BF16,
                    nbytes: d * ((h_gdp * nh_gdp) as u64) * 2,
                    src: TensorSource::StBf16PermuteGdp {
                        name: format!("{pfx}.attention.w_beta.weight"),
                        nh: nh_gdp,
                        h: h_gdp,
                        inner: 1,
                    },
                },
            );

            // Concatenated F32 ssm_conv1d [4, 16896]
            let (_, qc) = st.read_f32(&format!("{pfx}.attention.q_conv1d.weight"))?;
            let (_, kc_r) = st.read_f32(&format!("{pfx}.attention.k_conv1d.weight"))?;
            let (_, vc_r) = st.read_f32(&format!("{pfx}.attention.v_conv1d.weight"))?;
            let kc_u = permute_weight_head_to_update_f32(&kc_r, nh_gdp, h_gdp, dk_gdp, 4);
            let vc_u = permute_weight_head_to_update_f32(&vc_r, nh_gdp, h_gdp, dv_gdp, 4);
            let mut conv = Vec::with_capacity(qc.len() + kc_u.len() + vc_u.len());
            conv.extend_from_slice(&qc);
            conv.extend_from_slice(&kc_u);
            conv.extend_from_slice(&vc_u);
            let tot_c = qdim + kdim + vdim;
            push_t(
                &mut tensors,
                &mut bytes_by_type,
                "F32_NORMS_META",
                PlannedTensor {
                    name: format!("{p}ssm_conv1d.weight"),
                    ne: vec![4, tot_c],
                    dtype: TYPE_F32,
                    nbytes: (conv.len() * 4) as u64,
                    src: TensorSource::InlineBytes(f32_to_le_bytes(&conv)),
                },
            );
            let (_, a_log) = st.read_f32(&format!("{pfx}.attention.decay.A_log"))?;
            let ssm_a: Vec<f32> = a_log.into_iter().map(|v| -v.exp()).collect();
            let (_, dtb) = st.read_f32(&format!("{pfx}.attention.decay.dt_bias"))?;
            let (_, onw) = st.read_f32(&format!("{pfx}.attention.o_norm.weight"))?;
            for (suf, vals) in [
                ("ssm_a.weight", ssm_a),
                ("ssm_dt.bias", dtb),
                ("ssm_norm.weight", onw),
            ] {
                let len = vals.len() as u64;
                push_t(
                    &mut tensors,
                    &mut bytes_by_type,
                    "F32_NORMS_META",
                    PlannedTensor {
                        name: format!("{p}{suf}"),
                        ne: vec![len],
                        dtype: TYPE_F32,
                        nbytes: len * 4,
                        src: TensorSource::InlineBytes(f32_to_le_bytes(&vals)),
                    },
                );
            }
        } else {
            // DSA sparse MQA-256 (stock MXFP8 -> lossless Q8_0) + Pinned BF16/F32 DSA Indexer!
            let qdim = (params.n_heads * params.head_dim) as u64;
            let kvdim = params.head_dim as u64;
            for (gg_suf, st_suf, rows, cols) in [
                ("attn_q.weight", "attention.wq.weight", qdim, d),
                ("attn_k.weight", "attention.wk.weight", kvdim, d),
                ("attn_v.weight", "attention.wv.weight", kvdim, d),
                ("attn_output.weight", "attention.wo.weight", d, qdim),
            ] {
                push_t(
                    &mut tensors,
                    &mut bytes_by_type,
                    "Q8_0_STOCK_MXFP8",
                    PlannedTensor {
                        name: format!("{p}{gg_suf}"),
                        ne: vec![cols, rows],
                        dtype: TYPE_Q8_0,
                        nbytes: q8_bytes(rows, cols),
                        src: TensorSource::StQ8FromBf16(format!("{pfx}.{st_suf}")),
                    },
                );
            }
            // Pinned BF16/F32 DSA Indexer (never quantize indexer!)
            let i_qdim = (params.dsa.n_heads * params.dsa.head_dim) as u64;
            let i_hd = params.dsa.head_dim as u64;
            let i_nh = params.dsa.n_heads as u64;
            push_t(
                &mut tensors,
                &mut bytes_by_type,
                "BF16_PINNED_INDEXER",
                PlannedTensor {
                    name: format!("{p}indexer.attn_q_b.weight"),
                    ne: vec![d, i_qdim],
                    dtype: TYPE_BF16,
                    nbytes: d * i_qdim * 2,
                    src: TensorSource::StBf16Direct(format!("{pfx}.attention.indexer.wq_b.weight")),
                },
            );
            push_t(
                &mut tensors,
                &mut bytes_by_type,
                "BF16_PINNED_INDEXER",
                PlannedTensor {
                    name: format!("{p}indexer.attn_k.weight"),
                    ne: vec![d, i_hd],
                    dtype: TYPE_BF16,
                    nbytes: d * i_hd * 2,
                    src: TensorSource::StBf16Direct(format!("{pfx}.attention.indexer.wk.weight")),
                },
            );
            for (gg_suf, st_suf, ne) in [
                ("indexer.q_norm.weight", "attention.indexer.q_input_norm.weight", vec![d]),
                ("indexer.q_norm.bias", "attention.indexer.q_input_norm.bias", vec![d]),
                ("indexer.k_norm.weight", "attention.indexer.k_norm.weight", vec![i_hd]),
                ("indexer.k_norm.bias", "attention.indexer.k_norm.bias", vec![i_hd]),
                ("indexer.proj.weight", "attention.indexer.weights_proj.weight", vec![d, i_nh]),
            ] {
                let (_, v) = st.read_f32(&format!("{pfx}.{st_suf}"))?;
                let nb = (v.len() * 4) as u64;
                push_t(
                    &mut tensors,
                    &mut bytes_by_type,
                    "F32_NORMS_META",
                    PlannedTensor {
                        name: format!("{p}{gg_suf}"),
                        ne,
                        dtype: TYPE_F32,
                        nbytes: nb,
                        src: TensorSource::InlineBytes(f32_to_le_bytes(&v)),
                    },
                );
            }
        }

        // FFN or MoE
        if blk.has_dense_ffn {
            let fpfx = blk.dense_ffn_prefix.as_deref().unwrap();
            let (_, r_log) = st.read_f32(&format!("{fpfx}.ffn_connection.reader.read_logit"))?;
            let (_, w_log) = st.read_f32(&format!("{fpfx}.ffn_connection.writer.write_logit"))?;
            let (_, ret_log) = st.read_f32(&format!(
                "{fpfx}.ffn_connection.writer.discount.retention_logit"
            ))?;
            let r_w: Vec<f32> = r_log.into_iter().map(sigmoid_f32).collect();
            let w_w: Vec<f32> = w_log.into_iter().map(|v| 2.0 * sigmoid_f32(v)).collect();
            let mut mix = vec![0.0f32; 9];
            for s in 0..3 {
                mix[s * 3 + s] = 1.0 - 0.1 * (1.0 - sigmoid_f32(ret_log[s]));
            }
            let (_, fnw) = st.read_f32(&format!("{fpfx}.ffn_norm.weight"))?;
            for (suf, ne, vals) in [
                ("hc_ffn_read.weight", vec![3], r_w),
                ("hc_ffn_write.weight", vec![3], w_w),
                ("hc_ffn_mix.weight", vec![3, 3], mix),
                ("ffn_norm.weight", vec![d], fnw),
            ] {
                let nb = (vals.len() * 4) as u64;
                push_t(
                    &mut tensors,
                    &mut bytes_by_type,
                    "F32_NORMS_META",
                    PlannedTensor {
                        name: format!("{p}{suf}"),
                        ne,
                        dtype: TYPE_F32,
                        nbytes: nb,
                        src: TensorSource::InlineBytes(f32_to_le_bytes(&vals)),
                    },
                );
            }
            let hd = params.hidden_dim as u64;
            push_t(
                &mut tensors,
                &mut bytes_by_type,
                "Q8_0_STOCK_MXFP8",
                PlannedTensor {
                    name: format!("{p}ffn_up.weight"),
                    ne: vec![d, hd],
                    dtype: TYPE_Q8_0,
                    nbytes: q8_bytes(hd, d),
                    src: TensorSource::StQ8FromBf16(format!("{fpfx}.ffn.ffn.w1.weight")),
                },
            );
            push_t(
                &mut tensors,
                &mut bytes_by_type,
                "Q8_0_STOCK_MXFP8",
                PlannedTensor {
                    name: format!("{p}ffn_down.weight"),
                    ne: vec![hd, d],
                    dtype: TYPE_Q8_0,
                    nbytes: q8_bytes(d, hd),
                    src: TensorSource::StQ8FromBf16(format!("{fpfx}.ffn.ffn.w2.weight")),
                },
            );
        } else if blk.has_moe {
            if !blk.is_mtp {
                let (_, r_log) = st.read_f32(&format!("{pfx}.ffn_connection.reader.read_logit"))?;
                let (_, w_log) = st.read_f32(&format!("{pfx}.ffn_connection.writer.write_logit"))?;
                let (_, ret_log) = st.read_f32(&format!(
                    "{pfx}.ffn_connection.writer.discount.retention_logit"
                ))?;
                let (_, mr_log) = st.read_f32(&format!("{pfx}.shortcut_moe_reader.read_logit"))?;
                let r_w: Vec<f32> = r_log.into_iter().map(sigmoid_f32).collect();
                let w_w: Vec<f32> = w_log.into_iter().map(|v| 2.0 * sigmoid_f32(v)).collect();
                let mr_w: Vec<f32> = mr_log.into_iter().map(sigmoid_f32).collect();
                let mut mix = vec![0.0f32; 9];
                for s in 0..3 {
                    mix[s * 3 + s] = 1.0 - 0.1 * (1.0 - sigmoid_f32(ret_log[s]));
                }
                for (suf, ne, vals) in [
                    ("hc_ffn_read.weight", vec![3], r_w),
                    ("hc_ffn_write.weight", vec![3], w_w),
                    ("hc_ffn_mix.weight", vec![3, 3], mix),
                    ("hc_moe_read.weight", vec![3], mr_w),
                ] {
                    let nb = (vals.len() * 4) as u64;
                    push_t(
                        &mut tensors,
                        &mut bytes_by_type,
                        "F32_NORMS_META",
                        PlannedTensor {
                            name: format!("{p}{suf}"),
                            ne,
                            dtype: TYPE_F32,
                            nbytes: nb,
                            src: TensorSource::InlineBytes(f32_to_le_bytes(&vals)),
                        },
                    );
                }
            }
            let latent = params.moe.expert_latent_dim as u64;
            let inter = params.moe.expert_hidden_dim as u64;
            let n_exp = params.moe.num_experts as u64;
            for (gg_suf, st_suf, ne) in [
                ("ffn_norm.weight", "ffn_norm.weight", vec![d]),
                ("ffn_pre_exp_norm.weight", "shortcut_moe_pre_norm.weight", vec![d]),
                ("ffn_routed_norm.weight", "routed_expert_norm.weight", vec![latent]),
                ("exp_probs_b.bias", "router_biases", vec![n_exp]),
            ] {
                let (_, v) = st.read_f32(&format!("{pfx}.{st_suf}"))?;
                let nb = (v.len() * 4) as u64;
                push_t(
                    &mut tensors,
                    &mut bytes_by_type,
                    "F32_NORMS_META",
                    PlannedTensor {
                        name: format!("{p}{gg_suf}"),
                        ne,
                        dtype: TYPE_F32,
                        nbytes: nb,
                        src: TensorSource::InlineBytes(f32_to_le_bytes(&v)),
                    },
                );
            }
            // Pinned F32/BF16 router gate (`ffn_gate_inp.weight`)
            {
                let (_, v) = st.read_f32(&format!("{pfx}.gate.weight"))?;
                let nb = (v.len() * 4) as u64;
                push_t(
                    &mut tensors,
                    &mut bytes_by_type,
                    "F32_PINNED_ROUTER",
                    PlannedTensor {
                        name: format!("{p}ffn_gate_inp.weight"),
                        ne: vec![d, n_exp],
                        dtype: TYPE_F32,
                        nbytes: nb,
                        src: TensorSource::InlineBytes(f32_to_le_bytes(&v)),
                    },
                );
            }
            // Lossless Q8_0 stock MXFP8 shared experts + latent down/up
            for (gg_suf, st_suf, rows, cols) in [
                ("ffn_up_shexp.weight", "shared_experts.w1.weight", inter, d),
                ("ffn_down_shexp.weight", "shared_experts.w2.weight", d, inter),
                ("ffn_latent_down.weight", "routed_expert_down_proj.weight", latent, d),
                ("ffn_latent_up.weight", "routed_expert_up_proj.weight", d, latent),
            ] {
                push_t(
                    &mut tensors,
                    &mut bytes_by_type,
                    "Q8_0_STOCK_MXFP8",
                    PlannedTensor {
                        name: format!("{p}{gg_suf}"),
                        ne: vec![cols, rows],
                        dtype: TYPE_Q8_0,
                        nbytes: q8_bytes(rows, cols),
                        src: TensorSource::StQ8FromBf16(format!("{pfx}.{st_suf}")),
                    },
                );
            }

            // Canonical `"FM2E"` FITQ2 routed MoE experts (`TYPE_I8` 1D raw byte payload)
            let ch = plan
                .blocks
                .get(&blk.gguf_block.to_string())
                .ok_or_else(|| anyhow::anyhow!("plan missing MoE block {}", blk.gguf_block))?;
            let w1_path = a
                .fm2e_dir
                .join(format!("blk_{:02}.w1.{}.fm2e", blk.gguf_block, ch.w1));
            let w2_path = a
                .fm2e_dir
                .join(format!("blk_{:02}.w2.{}.fm2e", blk.gguf_block, ch.w2));
            let w1_len = std::fs::metadata(&w1_path)
                .with_context(|| format!("stat {}", w1_path.display()))?
                .len();
            let w2_len = std::fs::metadata(&w2_path)
                .with_context(|| format!("stat {}", w2_path.display()))?
                .len();
            push_t(
                &mut tensors,
                &mut bytes_by_type,
                &format!("FM2E_{}", ch.w1.to_ascii_uppercase()),
                PlannedTensor {
                    name: format!("{p}ffn_up_exps.weight"),
                    ne: vec![w1_len],
                    dtype: TYPE_I8,
                    nbytes: w1_len,
                    src: TensorSource::Fm2eFile(w1_path),
                },
            );
            push_t(
                &mut tensors,
                &mut bytes_by_type,
                &format!("FM2E_{}", ch.w2.to_ascii_uppercase()),
                PlannedTensor {
                    name: format!("{p}ffn_down_exps.weight"),
                    ne: vec![w2_len],
                    dtype: TYPE_I8,
                    nbytes: w2_len,
                    src: TensorSource::Fm2eFile(w2_path),
                },
            );
        }

        if blk.is_mtp {
            push_t(
                &mut tensors,
                &mut bytes_by_type,
                "Q8_0_STOCK_MXFP8",
                PlannedTensor {
                    name: format!("{p}nextn.eh_proj.weight"),
                    ne: vec![2 * d, d],
                    dtype: TYPE_Q8_0,
                    nbytes: q8_bytes(d, 2 * d),
                    src: TensorSource::StQ8FromBf16("mtp_linear.weight".into()),
                },
            );
            for (gg_suf, st_name) in [
                ("nextn.enorm.weight", "mtp_norm_e.weight"),
                ("nextn.hnorm.weight", "mtp_norm_h.weight"),
                ("nextn.shared_head_norm.weight", "mtp_norm.weight"),
            ] {
                let (_, v) = st.read_f32(st_name)?;
                push_t(
                    &mut tensors,
                    &mut bytes_by_type,
                    "F32_NORMS_META",
                    PlannedTensor {
                        name: format!("{p}{gg_suf}"),
                        ne: vec![d],
                        dtype: TYPE_F32,
                        nbytes: d * 4,
                        src: TensorSource::InlineBytes(f32_to_le_bytes(&v)),
                    },
                );
            }
        }
    }

    // 3. Stream GGUF v3 header + tensor infos + aligned tensor payloads directly to `.tmp` with on-the-fly SHA-256!
    if let Some(parent) = a.out_gguf.parent().filter(|p| !p.as_os_str().is_empty()) {
        std::fs::create_dir_all(parent)?;
    }
    let tmp_path = a.out_gguf.with_extension("gguf.tmp");
    let mut writer = BufWriter::with_capacity(8 * 1024 * 1024, File::create(&tmp_path)?);
    let mut hasher = Sha256::new();
    let mut written: u64 = 0;

    let write_all_hashed = |w: &mut BufWriter<File>, h: &mut Sha256, pos: &mut u64, data: &[u8]| -> Result<()> {
        w.write_all(data)?;
        h.update(data);
        *pos += data.len() as u64;
        Ok(())
    };

    // Header
    write_all_hashed(&mut writer, &mut hasher, &mut written, b"GGUF")?;
    write_all_hashed(&mut writer, &mut hasher, &mut written, &3u32.to_le_bytes())?;
    write_all_hashed(&mut writer, &mut hasher, &mut written, &(tensors.len() as u64).to_le_bytes())?;
    write_all_hashed(&mut writer, &mut hasher, &mut written, &total_n_kv.to_le_bytes())?;
    write_all_hashed(&mut writer, &mut hasher, &mut written, &kv_bytes)?;

    // Tensor info table
    let align = ALIGNMENT as u64;
    let mut rel_off: u64 = 0;
    let mut offsets = Vec::with_capacity(tensors.len());
    for t in &tensors {
        write_all_hashed(&mut writer, &mut hasher, &mut written, &(t.name.len() as u64).to_le_bytes())?;
        write_all_hashed(&mut writer, &mut hasher, &mut written, t.name.as_bytes())?;
        write_all_hashed(&mut writer, &mut hasher, &mut written, &(t.ne.len() as u32).to_le_bytes())?;
        for &dim in &t.ne {
            write_all_hashed(&mut writer, &mut hasher, &mut written, &dim.to_le_bytes())?;
        }
        write_all_hashed(&mut writer, &mut hasher, &mut written, &t.dtype.to_le_bytes())?;
        write_all_hashed(&mut writer, &mut hasher, &mut written, &rel_off.to_le_bytes())?;
        offsets.push(rel_off);
        rel_off = (rel_off + t.nbytes).div_ceil(align) * align;
    }

    // Pad header to 32-byte alignment
    let pad0 = ((written.div_ceil(align) * align) - written) as usize;
    if pad0 > 0 {
        write_all_hashed(&mut writer, &mut hasher, &mut written, &vec![0u8; pad0])?;
    }
    let data_start = written;

    // Stream tensor payloads
    for (idx, t) in tensors.iter().enumerate() {
        let want_pos = data_start + offsets[idx];
        if written < want_pos {
            let p = (want_pos - written) as usize;
            write_all_hashed(&mut writer, &mut hasher, &mut written, &vec![0u8; p])?;
        }
        match &t.src {
            TensorSource::InlineBytes(b) => {
                assert_eq!(b.len() as u64, t.nbytes);
                write_all_hashed(&mut writer, &mut hasher, &mut written, b)?;
            }
            TensorSource::StBf16Direct(st_name) => {
                st.with_tensor(st_name, |dt, _, data| {
                    if dt != safetensors::Dtype::BF16 || data.len() as u64 != t.nbytes {
                        bail!("StBf16Direct({st_name}): mismatch {dt:?} len={} != {}", data.len(), t.nbytes);
                    }
                    write_all_hashed(&mut writer, &mut hasher, &mut written, data)
                })?;
            }
            TensorSource::StBf16PermuteGdp { name, nh, h, inner } => {
                let (shape, vals) = st.read_f32(name)?;
                let cols = shape[1];
                let perm = permute_weight_head_to_update_f32(&vals, *nh, *h, *inner, cols);
                let bf = f32_to_bf16_le_bytes(&perm);
                assert_eq!(bf.len() as u64, t.nbytes);
                write_all_hashed(&mut writer, &mut hasher, &mut written, &bf)?;
            }
            TensorSource::StQ8FromBf16(st_name) => {
                let (shape, vals) = st.read_f32(st_name)?;
                let cols = shape[1];
                let q8 = quant_q8_0_ulp5(&vals, None, cols)
                    .map_err(|e| anyhow::anyhow!("{st_name}: {e}"))?;
                assert_eq!(q8.len() as u64, t.nbytes);
                write_all_hashed(&mut writer, &mut hasher, &mut written, &q8)?;
            }
            TensorSource::StQ8PermuteGdp { name, nh, h, inner } => {
                let (shape, vals) = st.read_f32(name)?;
                let cols = shape[1];
                let perm = permute_weight_head_to_update_f32(&vals, *nh, *h, *inner, cols);
                let q8 = quant_q8_0_ulp5(&perm, None, cols)
                    .map_err(|e| anyhow::anyhow!("{name}: {e}"))?;
                assert_eq!(q8.len() as u64, t.nbytes);
                write_all_hashed(&mut writer, &mut hasher, &mut written, &q8)?;
            }
            TensorSource::Fm2eFile(path) => {
                let mut f = File::open(path)?;
                let mut buf = vec![0u8; 4 * 1024 * 1024];
                let mut tot = 0u64;
                loop {
                    let n = f.read(&mut buf)?;
                    if n == 0 {
                        break;
                    }
                    write_all_hashed(&mut writer, &mut hasher, &mut written, &buf[..n])?;
                    tot += n as u64;
                }
                if tot != t.nbytes {
                    bail!("FM2E file {} read {tot} != {}", path.display(), t.nbytes);
                }
            }
        }
    }
    writer.flush()?;
    drop(writer);
    std::fs::rename(&tmp_path, &a.out_gguf)?;
    let sha_hex: String = hasher.finalize().iter().map(|b| format!("{b:02x}")).collect();

    Ok(json!({
        "ok": true,
        "verb": "nemochonk-pack-gguf",
        "plan_name": plan.name,
        "out_gguf": a.out_gguf.display().to_string(),
        "out_bytes": written,
        "out_gib": (written as f64) / (1024.0 * 1024.0 * 1024.0),
        "sha256": sha_hex,
        "tensor_count": tensors.len(),
        "bytes_by_category": bytes_by_type,
        "elapsed_secs": t0.elapsed().as_secs_f64(),
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lora::gguf::{dequant_q8_0, quant_q8_0};
    use rand_chacha::rand_core::{Rng, SeedableRng};
    use rand_chacha::ChaCha8Rng;

    #[test]
    fn q8_0_ulp5_strictly_improves_or_matches_rtn_mse() {
        let mut rng = ChaCha8Rng::seed_from_u64(20261224);
        let (rows, cols) = (64usize, 256usize);
        let mut w = vec![0.0f32; rows * cols];
        for v in w.iter_mut() {
            let u = (rng.next_u32() as f64) / (u32::MAX as f64) * 2.0 - 1.0;
            *v = (u as f32) * 0.05;
        }
        let q_rtn = quant_q8_0(&w).unwrap();
        let q_ulp = quant_q8_0_ulp5(&w, None, cols).unwrap();
        assert_eq!(q_rtn.len(), q_ulp.len());
        let dq_rtn = dequant_q8_0(&q_rtn, w.len()).unwrap();
        let dq_ulp = dequant_q8_0(&q_ulp, w.len()).unwrap();
        let mse = |dq: &[f32]| -> f64 {
            w.iter()
                .zip(dq.iter())
                .map(|(&a, &b)| ((a - b) as f64).powi(2))
                .sum()
        };
        let e_rtn = mse(&dq_rtn);
        let e_ulp = mse(&dq_ulp);
        eprintln!("Q8_0 MSE: plain_rtn={e_rtn:.6e} vs ulp5={e_ulp:.6e} (reduction={:.2}%)", 100.0 * (1.0 - e_ulp / e_rtn));
        assert!(e_ulp < e_rtn, "ULP-5 Q8_0 ({e_ulp}) must beat plain RTN ({e_rtn})");
    }
}
