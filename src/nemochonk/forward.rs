// SPDX-License-Identifier: Apache-2.0
//! Streaming layer-by-layer NemoChonk-Nano forward pass, two-sided `phi_e` 512-expert Hessian
//! collector + mandatory counts audit, batched Metal FITQ2 code-bank cutter, and exact full-vocab
//! (`262,144`) teacher-vs-student KLD / Top-1 / PPL witness.
//!
//! 100% pure Rust + native Apple Silicon Metal (zero PyTorch).

use std::collections::BTreeMap;
use std::fs::File;
use std::io::{BufRead, BufReader};
#[cfg(target_os = "macos")]
use std::io::{BufWriter, Read, Write};
use std::path::{Path, PathBuf};

use anyhow::{bail, Context, Result};
use clap::Args;
#[cfg(target_os = "macos")]
use half::bf16;
use serde::{Deserialize, Serialize};
#[cfg(target_os = "macos")]
use serde_json::{json, Value};

use crate::nemochonk::par_for;
#[cfg(target_os = "macos")]
use crate::glimmer::fitq2::{dequantize_matrix_fitq2, Fitq2Code};
#[cfg(target_os = "macos")]
use crate::nemochonk::config::{BlockMap, NemoChonkParams};
#[cfg(target_os = "macos")]
use crate::nemochonk::fitq2_metal::{
    make_suh_signs, prep_experts_batch_fitq2, quantize_prepped_experts_fitq2_metal, HessianKind,
    MetalFitq2Encoder, PreppedExpert,
};
#[cfg(target_os = "macos")]
use crate::nemochonk::load::{dequant_mxfp4_matrix, Mxfp4Order, NemoChonkSafetensors};
#[cfg(target_os = "macos")]
use crate::nemochonk::metal_ops::NemoMetalOps;
#[cfg(target_os = "macos")]
use crate::nemochonk::prune::{
    pack_fm2e_layer_blob, parse_fm2e_layer_blob, prune_expert_w2_zero,
    prune_expert_w2_zero_with_lpt,
};

/// Solve `X * A = B` for `A` symmetric positive-definite `[n, n]` (`n = 128`) via Cholesky (`L L^T = A`),
/// returning `X = B A^{-1}` (`[rows, n]`). Used for `phi_e`-shrunk block-128 ridge error compensation.
#[cfg(target_os = "macos")]
pub(crate) fn solve_spd_right_blk(a_spd: &[f64], b_rhs: &[f64], rows: usize, n: usize) -> Option<Vec<f64>> {
    let mut l = vec![0.0f64; n * n];
    for i in 0..n {
        for j in 0..=i {
            let mut s = a_spd[i * n + j];
            for k in 0..j {
                s -= l[i * n + k] * l[j * n + k];
            }
            if i == j {
                if s <= 1e-18 || !s.is_finite() {
                    return None;
                }
                l[i * n + j] = s.sqrt();
            } else {
                l[i * n + j] = s / l[j * n + j];
            }
        }
    }
    // Solve A * x_col = b_row^T for each row of B (`X[r, :] = (A^{-1} B[r, :]^T)^T`).
    let mut x_out = vec![0.0f64; rows * n];
    let mut y = vec![0.0f64; n];
    for r in 0..rows {
        let br = &b_rhs[r * n..(r + 1) * n];
        for i in 0..n {
            let mut s = br[i];
            for k in 0..i {
                s -= l[i * n + k] * y[k];
            }
            y[i] = s / l[i * n + i];
        }
        let xr = &mut x_out[r * n..(r + 1) * n];
        for i in (0..n).rev() {
            let mut s = y[i];
            for k in (i + 1)..n {
                s -= l[k * n + i] * xr[k];
            }
            xr[i] = s / l[i * n + i];
        }
    }
    Some(x_out)
}

#[derive(Deserialize)]
struct TokenRow {
    tokens: Vec<u32>,
}

/// Load pre-tokenized JSONL (`{"tokens": [u32, ...]}`), truncating each sequence to `max_seq_len`
/// and returning `(flat_tokens, seq_offsets)` where sequence `s` spans `offsets[s]..offsets[s+1]`.
pub fn load_token_rows(
    path: &Path,
    max_rows: usize,
    max_seq_len: usize,
) -> Result<(Vec<u32>, Vec<usize>)> {
    let f = File::open(path).with_context(|| format!("open token rows {}", path.display()))?;
    let rdr = BufReader::new(f);
    let mut flat = Vec::new();
    let mut offsets = vec![0usize];
    for (idx, line) in rdr.lines().enumerate() {
        if max_rows > 0 && idx >= max_rows {
            break;
        }
        let line = line?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let row: TokenRow = serde_json::from_str(trimmed)
            .with_context(|| format!("parse token row {} in {}", idx, path.display()))?;
        let take = if max_seq_len > 0 {
            row.tokens.len().min(max_seq_len)
        } else {
            row.tokens.len()
        };
        if take >= 2 {
            flat.extend_from_slice(&row.tokens[..take]);
            offsets.push(flat.len());
        }
    }
    if flat.is_empty() {
        bail!("load_token_rows({}): loaded 0 tokens", path.display());
    }
    Ok((flat, offsets))
}

#[cfg(target_os = "macos")]
#[inline]
fn sigmoid_f32(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

#[cfg(target_os = "macos")]
#[inline]
fn silu_f32(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

#[inline]
pub fn clamped_relu2_f32(x: f32, clamp_scale: f32) -> f32 {
    if x <= 0.0 {
        0.0
    } else {
        clamp_scale * ((x * x) / clamp_scale).tanh()
    }
}

/// Read a BF16 tensor directly as raw `Vec<u8>` (`[rows, cols]` row-major u16 LE) for Metal GEMM.
#[cfg(target_os = "macos")]
fn read_bf16_raw(st: &mut NemoChonkSafetensors, name: &str) -> Result<(Vec<usize>, Vec<u8>)> {
    st.with_tensor(name, |dt, shape, data| {
        if dt != safetensors::Dtype::BF16 {
            bail!("read_bf16_raw({name}): expected BF16, got {dt:?}");
        }
        Ok((shape.to_vec(), data.to_vec()))
    })
}

/// Chunked BF16 matmul on Metal (`Y[T, N] = X[T, K] @ W_bf16[N, K]^T`) capping scratch memory.
#[cfg(target_os = "macos")]
fn mm_bf16_chunked(
    ops: &mut NemoMetalOps,
    x: &[f32],
    w_bf16: &[u8],
    t_total: usize,
    n: usize,
    k: usize,
) -> Result<Vec<f32>> {
    const CHUNK: usize = 4096;
    let mut y = vec![0.0f32; t_total * n];
    let mut off = 0usize;
    while off < t_total {
        let m = (t_total - off).min(CHUNK);
        let sub = ops.mm_bf16_t(&x[off * k..(off + m) * k], w_bf16, m, n, k)?;
        y[off * n..(off + m) * n].copy_from_slice(&sub);
        off += m;
    }
    Ok(y)
}

/// Permute head-major `[nh, H, inner]` rows into update-major `[H, nh, inner]` (matching GGUF / Annul).
pub fn permute_head_to_update_f32(src: &[f32], t: usize, nh: usize, h: usize, inner: usize) -> Vec<f32> {
    let row_dim = nh * h * inner;
    let mut dst = vec![0.0f32; t * row_dim];
    let dst_ptr = dst.as_mut_ptr() as usize;
    par_for(t, |m| {
        let srow = &src[m * row_dim..(m + 1) * row_dim];
        let drow = unsafe {
            std::slice::from_raw_parts_mut((dst_ptr as *mut f32).add(m * row_dim), row_dim)
        };
        for hi in 0..nh {
            for u in 0..h {
                let s0 = (hi * h + u) * inner;
                let d0 = (u * nh + hi) * inner;
                drow[d0..d0 + inner].copy_from_slice(&srow[s0..s0 + inner]);
            }
        }
    });
    dst
}

/// Permute head-major `[nh, H, inner, stride]` weight rows (e.g. `k_conv1d`, `v_conv1d`) to `[H, nh, inner, stride]`.
pub fn permute_weight_head_to_update_f32(
    src: &[f32],
    nh: usize,
    h: usize,
    inner: usize,
    stride: usize,
) -> Vec<f32> {
    let mut dst = vec![0.0f32; nh * h * inner * stride];
    for hi in 0..nh {
        for u in 0..h {
            let s0 = (hi * h + u) * inner * stride;
            let d0 = (u * nh + hi) * inner * stride;
            dst[d0..d0 + inner * stride].copy_from_slice(&src[s0..s0 + inner * stride]);
        }
    }
    dst
}

#[cfg(target_os = "macos")]
fn wide_read_rms_bf16_streams(
    streams_bf16: &[u16],
    t_total: usize,
    s_cnt: usize,
    dim: usize,
    read_weights: &[f32],
    norm_w: &[f32],
    eps: f32,
) -> Vec<f32> {
    let mut out = vec![0.0f32; t_total * dim];
    let out_ptr = out.as_mut_ptr() as usize;
    par_for(t_total, |m| {
        let dst = unsafe {
            std::slice::from_raw_parts_mut((out_ptr as *mut f32).add(m * dim), dim)
        };
        let mut ss = 0.0f64;
        for c in 0..dim {
            let mut v = 0.0f32;
            for s in 0..s_cnt {
                let bits = streams_bf16[(m * s_cnt + s) * dim + c];
                v += read_weights[s] * bf16::from_bits(bits).to_f32();
            }
            dst[c] = v;
            ss += (v as f64) * (v as f64);
        }
        let inv = 1.0f32 / (((ss / (dim as f64)) as f32) + eps).sqrt();
        for c in 0..dim {
            dst[c] = dst[c] * inv * norm_w[c];
        }
    });
    out
}

#[cfg(target_os = "macos")]
fn wide_write_bf16_streams(
    streams_bf16: &mut [u16],
    upd: &[f32],
    t_total: usize,
    s_cnt: usize,
    dim: usize,
    write_weights: &[f32],
    ret_diag: &[f32],
) {
    let st_ptr = streams_bf16.as_mut_ptr() as usize;
    par_for(t_total, |m| {
        let urow = &upd[m * dim..(m + 1) * dim];
        for s in 0..s_cnt {
            let ret = ret_diag[s];
            let ww = write_weights[s];
            let dst = unsafe {
                std::slice::from_raw_parts_mut(
                    (st_ptr as *mut u16).add((m * s_cnt + s) * dim),
                    dim,
                )
            };
            for c in 0..dim {
                let cur = bf16::from_bits(dst[c]).to_f32();
                let next = cur * ret + ww * urow[c];
                dst[c] = bf16::from_f32(next).to_bits();
            }
        }
    });
}

#[cfg(target_os = "macos")]
fn rms_norm_rows_f32(x: &[f32], w: &[f32], rows: usize, dim: usize, eps: f32) -> Vec<f32> {
    let mut out = vec![0.0f32; rows * dim];
    let out_ptr = out.as_mut_ptr() as usize;
    par_for(rows, |m| {
        let src = &x[m * dim..(m + 1) * dim];
        let dst = unsafe {
            std::slice::from_raw_parts_mut((out_ptr as *mut f32).add(m * dim), dim)
        };
        let mut ss = 0.0f64;
        for &v in src {
            ss += (v as f64) * (v as f64);
        }
        let inv = 1.0f32 / (((ss / (dim as f64)) as f32) + eps).sqrt();
        for c in 0..dim {
            dst[c] = src[c] * inv * w[c];
        }
    });
    out
}

/// Run exact 3-Householder GDP recurrence across all packed sequences in parallel (matching `nemochonk_aql_engine.hpp`).
#[allow(clippy::too_many_arguments)]
#[cfg(target_os = "macos")]
fn run_gdp_recurrence_sequences(
    q: &[f32],
    k_upd: &[f32],
    v_upd: &[f32],
    dec: &[f32],
    beta_upd: &[f32],
    gate: &[f32],
    conv_w: &[f32], // [tot_c, 4] = [q_conv; k_conv_upd; v_conv_upd]
    ssm_a: &[f32],  // -exp(A_log) [nh]
    dt_bias: &[f32],
    o_norm: &[f32],
    seq_offsets: &[usize],
    nh: usize,
    dk: usize,
    dv: usize,
    h_steps: usize,
    norm_eps: f32,
) -> Vec<f32> {
    let t_total = *seq_offsets.last().unwrap();
    let n_seq = seq_offsets.len() - 1;
    let qdim = nh * dk;
    let kdim = h_steps * nh * dk;
    let vdim = h_steps * nh * dv;
    let tot_c = qdim + kdim + vdim;
    let out_dim = nh * dv;
    let inv_sqrt_dk = 1.0f32 / (dk as f32).sqrt();

    let mut aout = vec![0.0f32; t_total * out_dim];
    let out_ptr = aout.as_mut_ptr() as usize;

    par_for(n_seq, |si| {
        let s0 = seq_offsets[si];
        let s1 = seq_offsets[si + 1];
        let slen = s1 - s0;
        let mut conv_hist = vec![0.0f32; 3 * tot_c];
        let mut ssm = vec![0.0f32; nh * dv * dk];
        let mut q_c = vec![0.0f32; qdim];
        let mut k_c = vec![0.0f32; kdim];
        let mut v_c = vec![0.0f32; vdim];
        let mut qh = vec![0.0f32; dk];
        let mut kh = vec![0.0f32; dk];
        let mut og = vec![0.0f32; dv];

        for local_m in 0..slen {
            let m = s0 + local_m;
            // Causal depthwise conv1d (k=4) + SiLU
            let qm = &q[m * qdim..(m + 1) * qdim];
            for ch in 0..qdim {
                let h0 = conv_hist[ch];
                let h1 = conv_hist[tot_c + ch];
                let h2 = conv_hist[2 * tot_c + ch];
                let cur = qm[ch];
                let cw = &conv_w[ch * 4..(ch + 1) * 4];
                let y = h0 * cw[0] + h1 * cw[1] + h2 * cw[2] + cur * cw[3];
                conv_hist[ch] = h1;
                conv_hist[tot_c + ch] = h2;
                conv_hist[2 * tot_c + ch] = cur;
                q_c[ch] = silu_f32(y);
            }
            let km = &k_upd[m * kdim..(m + 1) * kdim];
            for i in 0..kdim {
                let ch = qdim + i;
                let h0 = conv_hist[ch];
                let h1 = conv_hist[tot_c + ch];
                let h2 = conv_hist[2 * tot_c + ch];
                let cur = km[i];
                let cw = &conv_w[ch * 4..(ch + 1) * 4];
                let y = h0 * cw[0] + h1 * cw[1] + h2 * cw[2] + cur * cw[3];
                conv_hist[ch] = h1;
                conv_hist[tot_c + ch] = h2;
                conv_hist[2 * tot_c + ch] = cur;
                k_c[i] = silu_f32(y);
            }
            let vm = &v_upd[m * vdim..(m + 1) * vdim];
            for i in 0..vdim {
                let ch = qdim + kdim + i;
                let h0 = conv_hist[ch];
                let h1 = conv_hist[tot_c + ch];
                let h2 = conv_hist[2 * tot_c + ch];
                let cur = vm[i];
                let cw = &conv_w[ch * 4..(ch + 1) * 4];
                let y = h0 * cw[0] + h1 * cw[1] + h2 * cw[2] + cur * cw[3];
                conv_hist[ch] = h1;
                conv_hist[tot_c + ch] = h2;
                conv_hist[2 * tot_c + ch] = cur;
                v_c[i] = silu_f32(y);
            }

            let dst_m = unsafe {
                std::slice::from_raw_parts_mut((out_ptr as *mut f32).add(m * out_dim), out_dim)
            };
            for h in 0..nh {
                let sh = &mut ssm[h * dv * dk..(h + 1) * dv * dk];
                let qp = &q_c[h * dk..(h + 1) * dk];
                let mut sq = 0.0f64;
                for &x in qp {
                    sq += (x as f64) * (x as f64);
                }
                let iq = (1.0f32 / ((sq as f32) + 1e-6).sqrt()) * inv_sqrt_dk;
                for i in 0..dk {
                    qh[i] = qp[i] * iq;
                }
                let xd = dec[m * nh + h] + dt_bias[h];
                let sp = if xd > 20.0 { xd } else { xd.exp().ln_1p() };
                let gd = (ssm_a[h] * sp).exp();
                for x in sh.iter_mut() {
                    *x *= gd;
                }
                for u in 0..h_steps {
                    let bu = sigmoid_f32(beta_upd[m * h_steps * nh + u * nh + h]);
                    let kp = &k_c[(u * nh + h) * dk..(u * nh + h + 1) * dk];
                    let mut sk2 = 0.0f64;
                    for &x in kp {
                        sk2 += (x as f64) * (x as f64);
                    }
                    let ik = 1.0f32 / ((sk2 as f32) + 1e-6).sqrt();
                    for i in 0..dk {
                        kh[i] = kp[i] * ik;
                    }
                    let vp = &v_c[(u * nh + h) * dv..(u * nh + h + 1) * dv];
                    for r in 0..dv {
                        let srow = &mut sh[r * dk..(r + 1) * dk];
                        let mut dot = 0.0f32;
                        for i in 0..dk {
                            dot += srow[i] * kh[i];
                        }
                        let del = bu * (vp[r] - dot);
                        for i in 0..dk {
                            srow[i] += del * kh[i];
                        }
                    }
                }
                let mut oss = 0.0f64;
                for r in 0..dv {
                    let srow = &sh[r * dk..(r + 1) * dk];
                    let mut ov = 0.0f32;
                    for i in 0..dk {
                        ov += srow[i] * qh[i];
                    }
                    let gv = gate[m * out_dim + h * dv + r];
                    let val = ov * silu_f32(gv);
                    og[r] = val;
                    oss += (val as f64) * (val as f64);
                }
                let ir = 1.0f32 / (((oss / (dv as f64)) as f32) + norm_eps).sqrt();
                for r in 0..dv {
                    dst_m[h * dv + r] = og[r] * ir * o_norm[h * dv + r];
                }
            }
        }
    });
    aout
}

/// Exact causal MQA-256 NoPE attention for sequences `len <= dsa_topk (2048)`.
#[cfg(target_os = "macos")]
fn run_dsa_mqa_sequences(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    seq_offsets: &[usize],
    nh: usize,
    hd: usize,
) -> Vec<f32> {
    let t_total = *seq_offsets.last().unwrap();
    let n_seq = seq_offsets.len() - 1;
    let qdim = nh * hd;
    let sc = 1.0f32 / (hd as f32).sqrt();
    let mut aout = vec![0.0f32; t_total * qdim];
    let out_ptr = aout.as_mut_ptr() as usize;

    par_for(n_seq, |si| {
        let s0 = seq_offsets[si];
        let s1 = seq_offsets[si + 1];
        let slen = s1 - s0;
        let mut scs = vec![0.0f32; slen];
        for m in 0..slen {
            let gm = s0 + m;
            let dst_m = unsafe {
                std::slice::from_raw_parts_mut((out_ptr as *mut f32).add(gm * qdim), qdim)
            };
            dst_m.fill(0.0);
            for h in 0..nh {
                let qh = &q[gm * qdim + h * hd..gm * qdim + (h + 1) * hd];
                let mut mx = f32::NEG_INFINITY;
                for t in 0..=m {
                    let kt = &k[(s0 + t) * hd..(s0 + t + 1) * hd];
                    let mut d = 0.0f32;
                    for j in 0..hd {
                        d += qh[j] * kt[j];
                    }
                    let sv = d * sc;
                    scs[t] = sv;
                    if sv > mx {
                        mx = sv;
                    }
                }
                let mut sm = 0.0f32;
                for t in 0..=m {
                    let e = (scs[t] - mx).exp();
                    scs[t] = e;
                    sm += e;
                }
                let inv_sm = if sm > 0.0 { 1.0 / sm } else { 0.0 };
                let oh = &mut dst_m[h * hd..(h + 1) * hd];
                for t in 0..=m {
                    let p = scs[t] * inv_sm;
                    let vt = &v[(s0 + t) * hd..(s0 + t + 1) * hd];
                    for j in 0..hd {
                        oh[j] += p * vt[j];
                    }
                }
            }
        }
    });
    aout
}

#[cfg(target_os = "macos")]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum WeightSimQuant {
    None,
    Q8_0,
    Q6K,
    Q4_0,
}

#[cfg(target_os = "macos")]
#[derive(Clone, Copy, Debug)]
struct TrunkQuantSpec {
    emb_out: WeightSimQuant,
    gdp: WeightSimQuant,
    sh_dense: WeightSimQuant,
    dsa_lat: WeightSimQuant,
}

#[cfg(target_os = "macos")]
impl TrunkQuantSpec {
    fn from_name(s: &str) -> Result<Self> {
        use WeightSimQuant::*;
        Ok(match s {
            "none" | "bf16" | "" => Self { emb_out: None, gdp: None, sh_dense: None, dsa_lat: None },
            "emb_out_q8" => Self { emb_out: Q8_0, gdp: None, sh_dense: None, dsa_lat: None },
            "emb_out_q6k" => Self { emb_out: Q6K, gdp: None, sh_dense: None, dsa_lat: None },
            "gdp_q8" => Self { emb_out: None, gdp: Q8_0, sh_dense: None, dsa_lat: None },
            "gdp_q6k" => Self { emb_out: None, gdp: Q6K, sh_dense: None, dsa_lat: None },
            "gdp_q4_0" => Self { emb_out: None, gdp: Q4_0, sh_dense: None, dsa_lat: None },
            "sh_dense_q6k" => Self { emb_out: None, gdp: None, sh_dense: Q6K, dsa_lat: None },
            "tight_q8_all" => Self { emb_out: Q8_0, gdp: Q8_0, sh_dense: Q8_0, dsa_lat: Q8_0 },
            "tight_q8_gdp_q4_0" => Self { emb_out: Q8_0, gdp: Q4_0, sh_dense: Q8_0, dsa_lat: Q8_0 },
            "tight_q6k_combo" => Self { emb_out: Q6K, gdp: Q8_0, sh_dense: Q6K, dsa_lat: Q8_0 },
            "tight_q6k_full" => Self { emb_out: Q6K, gdp: Q6K, sh_dense: Q6K, dsa_lat: Q6K },
            "all_trunk_q4_0" => Self { emb_out: Q8_0, gdp: Q4_0, sh_dense: Q4_0, dsa_lat: Q4_0 },
            other => bail!("unknown --trunk-quant {other:?}"),
        })
    }
}

#[cfg(target_os = "macos")]
fn fake_quant_bf16_inplace(raw: &mut [u8], q: WeightSimQuant) {
    match q {
        WeightSimQuant::None => return,
        WeightSimQuant::Q8_0 => {
            let n = raw.len() / 2;
            let nblk = n / 32;
            let ptr = raw.as_mut_ptr() as usize;
            par_for(nblk, |b| {
                let sl = unsafe { std::slice::from_raw_parts_mut((ptr as *mut u8).add(b * 64), 64) };
                let mut vals = [0.0f32; 32];
                let mut amax = 0.0f32;
                for i in 0..32 {
                    let v = half::bf16::from_le_bytes([sl[2 * i], sl[2 * i + 1]]).to_f32();
                    vals[i] = v;
                    amax = amax.max(v.abs());
                }
                let d = half::f16::from_f32(amax / 127.0).to_f32();
                let inv = if d > 0.0 { 1.0 / d } else { 0.0 };
                for i in 0..32 {
                    let qi = (vals[i] * inv).round().clamp(-127.0, 127.0);
                    let b2 = half::bf16::from_f32(qi * d).to_le_bytes();
                    sl[2 * i] = b2[0];
                    sl[2 * i + 1] = b2[1];
                }
            });
        }
        WeightSimQuant::Q4_0 => {
            let n = raw.len() / 2;
            let nblk = n / 32;
            let ptr = raw.as_mut_ptr() as usize;
            par_for(nblk, |b| {
                let sl = unsafe { std::slice::from_raw_parts_mut((ptr as *mut u8).add(b * 64), 64) };
                let mut vals = [0.0f32; 32];
                let mut amax = 0.0f32;
                for i in 0..32 {
                    let v = half::bf16::from_le_bytes([sl[2 * i], sl[2 * i + 1]]).to_f32();
                    vals[i] = v;
                    amax = amax.max(v.abs());
                }
                let d = half::f16::from_f32(amax / 7.5).to_f32();
                let inv = if d > 0.0 { 1.0 / d } else { 0.0 };
                for i in 0..32 {
                    let qi = (vals[i] * inv).round().clamp(-8.0, 7.0);
                    let b2 = half::bf16::from_f32(qi * d).to_le_bytes();
                    sl[2 * i] = b2[0];
                    sl[2 * i + 1] = b2[1];
                }
            });
        }
        WeightSimQuant::Q6K => {
            let n = raw.len() / 2;
            let nsb = n / 256;
            let ptr = raw.as_mut_ptr() as usize;
            par_for(nsb, |sb| {
                let sl = unsafe { std::slice::from_raw_parts_mut((ptr as *mut u8).add(sb * 512), 512) };
                let mut vals = [0.0f32; 256];
                let mut sub_scales = [0.0f32; 16];
                let mut max_sc = 0.0f32;
                for b in 0..16 {
                    let mut amax = 0.0f32;
                    for i in 0..16 {
                        let idx = b * 16 + i;
                        let v = half::bf16::from_le_bytes([sl[2 * idx], sl[2 * idx + 1]]).to_f32();
                        vals[idx] = v;
                        amax = amax.max(v.abs());
                    }
                    let sc = amax / 31.5;
                    sub_scales[b] = sc;
                    max_sc = max_sc.max(sc);
                }
                let d = half::f16::from_f32(max_sc / 127.0).to_f32();
                let inv_d = if d > 0.0 { 1.0 / d } else { 0.0 };
                for b in 0..16 {
                    let sc_i = (sub_scales[b] * inv_d).round().clamp(-127.0, 127.0);
                    let eff_d = d * sc_i;
                    let inv_e = if eff_d > 0.0 { 1.0 / eff_d } else { 0.0 };
                    for i in 0..16 {
                        let idx = b * 16 + i;
                        let qi = (vals[idx] * inv_e).round().clamp(-32.0, 31.0);
                        let b2 = half::bf16::from_f32(qi * eff_d).to_le_bytes();
                        sl[2 * idx] = b2[0];
                        sl[2 * idx + 1] = b2[1];
                    }
                }
            });
        }
    }
}

/// Run attention sub-layer for block `blk` (either 3-Householder GDP or DSA NoPE MQA-256).
#[cfg(target_os = "macos")]
fn run_block_attention(
    ops: &mut NemoMetalOps,
    st: &mut NemoChonkSafetensors,
    params: &NemoChonkParams,
    blk: &BlockMap,
    norm1: &[f32],
    seq_offsets: &[usize],
    tq: TrunkQuantSpec,
) -> Result<Vec<f32>> {
    let t_total = *seq_offsets.last().unwrap();
    let d = params.dim;
    let pfx = &blk.attn_prefix;

    let (_, mut wq_bf16) = read_bf16_raw(st, &format!("{pfx}.attention.wq.weight"))?;
    let (_, mut wk_bf16) = read_bf16_raw(st, &format!("{pfx}.attention.wk.weight"))?;
    let (_, mut wv_bf16) = read_bf16_raw(st, &format!("{pfx}.attention.wv.weight"))?;
    let (_, mut wo_bf16) = read_bf16_raw(st, &format!("{pfx}.attention.wo.weight"))?;
    let aq = if blk.is_gdp { tq.gdp } else { tq.dsa_lat };
    fake_quant_bf16_inplace(&mut wq_bf16, aq);
    fake_quant_bf16_inplace(&mut wk_bf16, aq);
    fake_quant_bf16_inplace(&mut wv_bf16, aq);
    fake_quant_bf16_inplace(&mut wo_bf16, aq);

    if blk.is_gdp {
        let nh = params.gdp.n_v_heads;
        let dk = params.gdp.qk_head_dim;
        let dv = params.gdp.v_head_dim;
        let h_steps = params.gdp.num_householder;
        let qdim = nh * dk;
        let kdim = h_steps * nh * dk;
        let vdim = h_steps * nh * dv;

        let (_, w_dec_bf16) = read_bf16_raw(st, &format!("{pfx}.attention.w_decay.weight"))?;
        let (_, w_beta_bf16) = read_bf16_raw(st, &format!("{pfx}.attention.w_beta.weight"))?;
        let (_, mut w_gate_bf16) = read_bf16_raw(st, &format!("{pfx}.attention.wo_gate.weight"))?;
        fake_quant_bf16_inplace(&mut w_gate_bf16, tq.gdp);

        let q = mm_bf16_chunked(ops, norm1, &wq_bf16, t_total, qdim, d)?;
        let k_raw = mm_bf16_chunked(ops, norm1, &wk_bf16, t_total, kdim, d)?;
        let v_raw = mm_bf16_chunked(ops, norm1, &wv_bf16, t_total, vdim, d)?;
        let dec = mm_bf16_chunked(ops, norm1, &w_dec_bf16, t_total, nh, d)?;
        let beta_raw = mm_bf16_chunked(ops, norm1, &w_beta_bf16, t_total, h_steps * nh, d)?;
        let gate = mm_bf16_chunked(ops, norm1, &w_gate_bf16, t_total, nh * dv, d)?;

        let k_upd = permute_head_to_update_f32(&k_raw, t_total, nh, h_steps, dk);
        let v_upd = permute_head_to_update_f32(&v_raw, t_total, nh, h_steps, dv);
        let beta_upd = permute_head_to_update_f32(&beta_raw, t_total, nh, h_steps, 1);

        let (_, qc) = st.read_f32(&format!("{pfx}.attention.q_conv1d.weight"))?;
        let (_, kc_raw) = st.read_f32(&format!("{pfx}.attention.k_conv1d.weight"))?;
        let (_, vc_raw) = st.read_f32(&format!("{pfx}.attention.v_conv1d.weight"))?;
        let kc_upd = permute_weight_head_to_update_f32(&kc_raw, nh, h_steps, dk, 4);
        let vc_upd = permute_weight_head_to_update_f32(&vc_raw, nh, h_steps, dv, 4);
        let mut conv_w = Vec::with_capacity((qdim + kdim + vdim) * 4);
        conv_w.extend_from_slice(&qc);
        conv_w.extend_from_slice(&kc_upd);
        conv_w.extend_from_slice(&vc_upd);

        let (_, a_log) = st.read_f32(&format!("{pfx}.attention.decay.A_log"))?;
        let ssm_a: Vec<f32> = a_log.into_iter().map(|v| -v.exp()).collect();
        let (_, dt_bias) = st.read_f32(&format!("{pfx}.attention.decay.dt_bias"))?;
        let (_, o_norm) = st.read_f32(&format!("{pfx}.attention.o_norm.weight"))?;

        let aout = run_gdp_recurrence_sequences(
            &q,
            &k_upd,
            &v_upd,
            &dec,
            &beta_upd,
            &gate,
            &conv_w,
            &ssm_a,
            &dt_bias,
            &o_norm,
            seq_offsets,
            nh,
            dk,
            dv,
            h_steps,
            params.norm_eps,
        );
        mm_bf16_chunked(ops, &aout, &wo_bf16, t_total, d, nh * dv)
    } else {
        let nh = params.n_heads;
        let hd = params.head_dim;
        let q = mm_bf16_chunked(ops, norm1, &wq_bf16, t_total, nh * hd, d)?;
        let k = mm_bf16_chunked(ops, norm1, &wk_bf16, t_total, hd, d)?;
        let v = mm_bf16_chunked(ops, norm1, &wv_bf16, t_total, hd, d)?;
        let aout = run_dsa_mqa_sequences(&q, &k, &v, seq_offsets, nh, hd);
        mm_bf16_chunked(ops, &aout, &wo_bf16, t_total, d, nh * hd)
    }
}

/// Compute top-k routing buckets `buckets[e] = Vec<(tok_idx, weight)>` for a MoE block.
#[cfg(target_os = "macos")]
fn route_moe_tokens(
    rlog: &[f32],
    router_biases: &[f32],
    t_total: usize,
    n_experts: usize,
    top_k: usize,
    routed_scale: f32,
    bias_in_score_space: bool,
) -> Vec<Vec<(usize, f32)>> {
    let mut tok_picks: Vec<Vec<(usize, f32)>> = vec![Vec::new(); t_total];
    let tp_ptr = tok_picks.as_mut_ptr() as usize;
    par_for(t_total, |m| {
        let row = &rlog[m * n_experts..(m + 1) * n_experts];
        let mut scs = vec![0.0f32; n_experts];
        let mut keys: Vec<(f32, usize)> = Vec::with_capacity(n_experts);
        for e in 0..n_experts {
            let lg = row[e];
            let sc = sigmoid_f32(lg);
            scs[e] = sc;
            let k = if bias_in_score_space {
                sc + router_biases[e]
            } else {
                lg + router_biases[e]
            };
            keys.push((k, e));
        }
        keys.select_nth_unstable_by(top_k - 1, |a, b| {
            b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1))
        });
        keys.truncate(top_k);
        let wsum: f32 = keys.iter().map(|&(_, e)| scs[e]).sum();
        let inv = if wsum > 0.0 { routed_scale / wsum } else { 0.0 };
        let picks: Vec<(usize, f32)> = keys.iter().map(|&(_, e)| (e, scs[e] * inv)).collect();
        unsafe {
            *(tp_ptr as *mut Vec<(usize, f32)>).add(m) = picks;
        }
    });

    let mut buckets = vec![Vec::new(); n_experts];
    for (m, picks) in tok_picks.into_iter().enumerate() {
        for (e, w) in picks {
            buckets[e].push((m, w));
        }
    }
    buckets
}

/// CLI arguments for `incubator nemochonk-hessian-cut`.
#[derive(Args, Clone, Debug)]
pub struct NemoChonkHessianCutCli {
    /// Downloaded official `mistralai/NemoChonk-Nano-95B-A7B-Preview` directory
    #[arg(long)]
    pub model_dir: PathBuf,
    /// Fresh domain/reasoning tokenized JSONL (`{"tokens": [...]}`)
    #[arg(long)]
    pub fresh_rows: PathBuf,
    /// Broad prose tokenized JSONL (`{"tokens": [...]}`)
    #[arg(long)]
    pub broad_rows: PathBuf,
    /// Output directory for per-layer `"FM2E"` code banks + counts audit + SNR reports
    #[arg(long)]
    pub out_dir: PathBuf,
    /// Comma-separated FITQ2 codes to cut for every MoE layer (e.g. `t3,t3p5,t2p5`)
    #[arg(long, default_value = "t3,t3p5,t2p5")]
    pub codes: String,
    /// Empirical `phi_e` shrinkage pseudo-count `k` (default `192.0`)
    #[arg(long, default_value_t = 192.0)]
    pub phi_k: f64,
    /// LDLQ damping ridge fraction (default `0.025`)
    #[arg(long, default_value_t = 0.025)]
    pub damp: f64,
    /// Max fresh sequences (`0` = all)
    #[arg(long, default_value_t = 0)]
    pub max_fresh_rows: usize,
    /// Max broad sequences (`0` = all)
    #[arg(long, default_value_t = 0)]
    pub max_broad_rows: usize,
    /// Max tokens per sequence (must be `<= 2048` for exact NoPE DSA)
    #[arg(long, default_value_t = 1024)]
    pub max_seq_len: usize,
    /// Batch size of experts per Metal FITQ2 dispatch (default `16`)
    #[arg(long, default_value_t = 16)]
    pub expert_batch: usize,
    /// Optional inclusive MoE block range `start-end` (GGUF block indices, default all)
    #[arg(long)]
    pub cut_blocks: Option<String>,
    /// Optional beam keep override for `t3` (default 128; e.g. 64 for 2x speedup)
    #[arg(long)]
    pub keep_t3: Option<usize>,
    /// Optional beam keep override for `t3p5` (default 512; e.g. 256)
    #[arg(long)]
    pub keep_t3p5: Option<usize>,
    /// Optional beam keep override for `t2p5` (default 256; e.g. 128)
    #[arg(long)]
    pub keep_t2p5: Option<usize>,
    /// Optional beam keep override for `t2` (default 256; e.g. 128)
    #[arg(long)]
    pub keep_t2: Option<usize>,
    /// Which projections to cut: `both` (default), `w1`, or `w2`
    #[arg(long, default_value = "both")]
    pub projs: String,
    /// Enable zero-byte LPT gauge-invariant neuron stratification across 128-col `had128` blocks (default `true`)
    #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
    pub lpt_stratify: bool,
    /// Enable `phi_e`-shrunk `W1 -> W2` block-128 ridge error compensation canceling `crelu2` DC bias (default `true`)
    #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
    pub w1_w2_compensate: bool,
    /// Optional pre-LDLQ `SyAv` scale-coupling multiplier override (default `1.08` on `t2`/`t2p5`, `1.0` on `t3`/`t3p5`)
    #[arg(long)]
    pub syav_prescale: Option<f32>,
    /// Skip cutting and ONLY run forward + 512-expert counts audit (`--audit-only`)
    #[arg(long)]
    pub audit_only: bool,
}

#[cfg(target_os = "macos")]
fn parse_cut_blocks(spec: &Option<String>) -> Result<Option<(std::collections::HashSet<usize>, usize)>> {
    let Some(s) = spec.as_deref() else {
        return Ok(None);
    };
    let mut set = std::collections::HashSet::new();
    let mut hi = 0usize;
    for tok in s.split(',').map(|t| t.trim()).filter(|t| !t.is_empty()) {
        if let Some((a, b)) = tok.split_once('-') {
            let lo: usize = a.parse()?;
            let ub: usize = b.parse()?;
            for x in lo..=ub {
                set.insert(x);
                hi = hi.max(x);
            }
        } else {
            let x: usize = tok.parse()?;
            set.insert(x);
            hi = hi.max(x);
        }
    }
    if set.is_empty() {
        bail!("empty --cut-blocks {s:?}");
    }
    Ok(Some((set, hi)))
}

#[cfg(target_os = "macos")]
pub fn run_nemochonk_hessian_cut_cli(a: NemoChonkHessianCutCli) -> Result<Value> {
    let t0 = std::time::Instant::now();
    if a.max_seq_len > 2048 {
        bail!("--max-seq-len must be <= 2048 (DSA topk=2048 exact dense regime)");
    }
    std::fs::create_dir_all(&a.out_dir)?;

    let codes: Vec<Fitq2Code> = a
        .codes
        .split(',')
        .filter(|s| !s.trim().is_empty())
        .map(Fitq2Code::from_name)
        .collect::<Result<Vec<_>>>()?;
    let (cut_w1, cut_w2) = match a.projs.as_str() {
        "both" => (true, true),
        "w1" => (true, false),
        "w2" => (false, true),
        other => bail!("unsupported --projs {other:?} (supported: both, w1, w2)"),
    };
    let cut_blocks = parse_cut_blocks(&a.cut_blocks)?;
    let tq = TrunkQuantSpec::from_name("none")?;

    let params = NemoChonkParams::from_json_file(&a.model_dir.join("params.json"))?;
    let bmap = params.block_map()?;
    let mut st = NemoChonkSafetensors::open_dir(&a.model_dir)?;
    let mut ops = NemoMetalOps::new()?;
    let mut fitq_enc = if a.audit_only {
        None
    } else {
        Some(MetalFitq2Encoder::new()?)
    };

    let (fresh_toks, fresh_offs) = load_token_rows(&a.fresh_rows, a.max_fresh_rows, a.max_seq_len)?;
    let (broad_toks, broad_offs) = load_token_rows(&a.broad_rows, a.max_broad_rows, a.max_seq_len)?;
    let n_fresh_toks = fresh_toks.len();
    let n_broad_toks = broad_toks.len();
    let mut all_toks = Vec::with_capacity(n_fresh_toks + n_broad_toks);
    all_toks.extend_from_slice(&fresh_toks);
    all_toks.extend_from_slice(&broad_toks);
    let mut seq_offsets = fresh_offs.clone();
    for &o in broad_offs.iter().skip(1) {
        seq_offsets.push(n_fresh_toks + o);
    }
    let t_total = all_toks.len();
    let d = params.dim;
    let s_cnt = params.num_residuals();
    let n_exp = params.moe.num_experts;
    let latent = params.moe.expert_latent_dim;
    let orig_inter = params.moe.expert_hidden_dim;

    eprintln!(
        "nemochonk-hessian-cut: fresh={} toks ({} seqs) + broad={} toks ({} seqs) = {} total toks | codes={:?} | phi_k={}",
        n_fresh_toks,
        fresh_offs.len() - 1,
        n_broad_toks,
        broad_offs.len() - 1,
        t_total,
        codes.iter().map(|c| c.as_str()).collect::<Vec<_>>(),
        a.phi_k
    );

    // 1. Embed tokens into compact BF16 3-stream residual (`[T, 3, 3072]`).
    let mut streams_bf16 = vec![0u16; t_total * s_cnt * d];
    st.with_tensor("tok_embeddings.weight", |dt, shape, data| {
        if dt != safetensors::Dtype::BF16 || shape != [params.vocab_size, d] {
            bail!("unexpected tok_embeddings.weight {dt:?} {shape:?}");
        }
        let st_ptr = streams_bf16.as_mut_ptr() as usize;
        par_for(t_total, |m| {
            let tid = all_toks[m] as usize;
            let row_bytes = &data[tid * d * 2..(tid + 1) * d * 2];
            for s in 0..s_cnt {
                let dst = unsafe {
                    std::slice::from_raw_parts_mut(
                        (st_ptr as *mut u16).add((m * s_cnt + s) * d),
                        d,
                    )
                };
                for c in 0..d {
                    dst[c] = u16::from_le_bytes([row_bytes[2 * c], row_bytes[2 * c + 1]]);
                }
            }
        });
        Ok(())
    })?;
    eprintln!(
        "nemochonk-hessian-cut: embedded {} toks ({:.2} GiB BF16 streams) in {:.1}s",
        t_total,
        (streams_bf16.len() * 2) as f64 / (1024.0 * 1024.0 * 1024.0),
        t0.elapsed().as_secs_f64()
    );

    let mut audit_layers = Vec::new();
    let mut total_experts_zero = 0usize;
    let mut total_experts_below_k = 0usize;

    // 2. Stream trunk blocks 0..39 + MTP block 40.
    let mut final_h_trunk: Option<Vec<f32>> = None;

    for blk in &bmap {
        if let Some((_, hi)) = &cut_blocks {
            if !a.audit_only && blk.gguf_block > *hi {
                break;
            }
        }
        let bt0 = std::time::Instant::now();
        let pfx = &blk.attn_prefix;

        // MTP block 40 uses single-stream input `[rmsnorm(emb(tok_{t+1}), enorm), rmsnorm(final_h[t], hnorm)] @ mtp_linear^T`.
        let mut mtp_res: Vec<f32> = Vec::new();
        let (norm1, norm2) = if !blk.is_mtp {
            let (_, r_log) = st.read_f32(&format!("{pfx}.attention_connection.reader.read_logit"))?;
            let r_w: Vec<f32> = r_log.into_iter().map(sigmoid_f32).collect();
            let (_, anw) = st.read_f32(&format!("{pfx}.attention_norm.weight"))?;
            let n1 = wide_read_rms_bf16_streams(
                &streams_bf16,
                t_total,
                s_cnt,
                d,
                &r_w,
                &anw,
                params.norm_eps,
            );
            let n2 = if blk.has_moe {
                let (_, mr_log) = st.read_f32(&format!("{pfx}.shortcut_moe_reader.read_logit"))?;
                let mr_w: Vec<f32> = mr_log.into_iter().map(sigmoid_f32).collect();
                let (_, mnw) = st.read_f32(&format!("{pfx}.shortcut_moe_pre_norm.weight"))?;
                Some(wide_read_rms_bf16_streams(
                    &streams_bf16,
                    t_total,
                    s_cnt,
                    d,
                    &mr_w,
                    &mnw,
                    params.norm_eps,
                ))
            } else {
                None
            };
            (n1, n2)
        } else {
            // Compute final trunk readout right before MTP block 40.
            let (_, hr_log) = st.read_f32("wide_residual_readout.read_logit")?;
            let hr_w: Vec<f32> = hr_log.into_iter().map(sigmoid_f32).collect();
            let (_, onw) = st.read_f32("norm.weight")?;
            let fh = wide_read_rms_bf16_streams(
                &streams_bf16,
                t_total,
                s_cnt,
                d,
                &hr_w,
                &onw,
                params.norm_eps,
            );
            // Build MTP shifted inputs (within each sequence, position m predicts from (emb(tok[m+1]), fh[m])).
            let mut next_toks = vec![0u32; t_total];
            for si in 0..(seq_offsets.len() - 1) {
                let s0 = seq_offsets[si];
                let s1 = seq_offsets[si + 1];
                for m in s0..(s1 - 1) {
                    next_toks[m] = all_toks[m + 1];
                }
                next_toks[s1 - 1] = all_toks[s1 - 1];
            }
            let mut emb_next = vec![0.0f32; t_total * d];
            st.with_tensor("tok_embeddings.weight", |_, _, data| {
                let ep = emb_next.as_mut_ptr() as usize;
                par_for(t_total, |m| {
                    let tid = next_toks[m] as usize;
                    let row_b = &data[tid * d * 2..(tid + 1) * d * 2];
                    let dst = unsafe { std::slice::from_raw_parts_mut((ep as *mut f32).add(m * d), d) };
                    for c in 0..d {
                        dst[c] = bf16::from_bits(u16::from_le_bytes([row_b[2 * c], row_b[2 * c + 1]])).to_f32();
                    }
                });
                Ok(())
            })?;
            let (_, enorm) = st.read_f32("mtp_norm_e.weight")?;
            let (_, hnorm) = st.read_f32("mtp_norm_h.weight")?;
            let en = rms_norm_rows_f32(&emb_next, &enorm, t_total, d, params.norm_eps);
            let hn = rms_norm_rows_f32(&fh, &hnorm, t_total, d, params.norm_eps);
            let mut cat = vec![0.0f32; t_total * 2 * d];
            for m in 0..t_total {
                cat[m * 2 * d..m * 2 * d + d].copy_from_slice(&en[m * d..(m + 1) * d]);
                cat[m * 2 * d + d..(m + 1) * 2 * d].copy_from_slice(&hn[m * d..(m + 1) * d]);
            }
            let (_, eh_proj_bf16) = read_bf16_raw(&mut st, "mtp_linear.weight")?;
            mtp_res = mm_bf16_chunked(&mut ops, &cat, &eh_proj_bf16, t_total, d, 2 * d)?;
            final_h_trunk = Some(fh);

            let (_, anw) = st.read_f32(&format!("{pfx}.attention_norm.weight"))?;
            let n1 = rms_norm_rows_f32(&mtp_res, &anw, t_total, d, params.norm_eps);
            let (_, mnw) = st.read_f32(&format!("{pfx}.shortcut_moe_pre_norm.weight"))?;
            let n2 = rms_norm_rows_f32(&mtp_res, &mnw, t_total, d, params.norm_eps);
            (n1, Some(n2))
        };

        // Run attention.
        let attn_upd = run_block_attention(&mut ops, &mut st, &params, blk, &norm1, &seq_offsets, TrunkQuantSpec::from_name("none")?)?;
        if !blk.is_mtp {
            let (_, w_log) = st.read_f32(&format!("{pfx}.attention_connection.writer.write_logit"))?;
            let (_, ret_log) = st.read_f32(&format!(
                "{pfx}.attention_connection.writer.discount.retention_logit"
            ))?;
            let w_w: Vec<f32> = w_log.into_iter().map(|v| 2.0 * sigmoid_f32(v)).collect();
            let ret: Vec<f32> = ret_log
                .into_iter()
                .map(|v| 1.0 - 0.1 * (1.0 - sigmoid_f32(v)))
                .collect();
            wide_write_bf16_streams(&mut streams_bf16, &attn_upd, t_total, s_cnt, d, &w_w, &ret);
        } else {
            for (r, &u) in mtp_res.iter_mut().zip(attn_upd.iter()) {
                *r += u;
            }
        }

        // Run FFN or MoE.
        if blk.has_dense_ffn {
            let fpfx = blk.dense_ffn_prefix.as_deref().unwrap();
            let (_, r_log) = st.read_f32(&format!("{fpfx}.ffn_connection.reader.read_logit"))?;
            let r_w: Vec<f32> = r_log.into_iter().map(sigmoid_f32).collect();
            let (_, fnw) = st.read_f32(&format!("{fpfx}.ffn_norm.weight"))?;
            let fn_in = wide_read_rms_bf16_streams(
                &streams_bf16,
                t_total,
                s_cnt,
                d,
                &r_w,
                &fnw,
                params.norm_eps,
            );
            let (_, mut w1_bf16) = read_bf16_raw(&mut st, &format!("{fpfx}.ffn.ffn.w1.weight"))?;
            let (_, mut w2_bf16) = read_bf16_raw(&mut st, &format!("{fpfx}.ffn.ffn.w2.weight"))?;
            fake_quant_bf16_inplace(&mut w1_bf16, tq.sh_dense);
            fake_quant_bf16_inplace(&mut w2_bf16, tq.sh_dense);
            let mut fh = mm_bf16_chunked(&mut ops, &fn_in, &w1_bf16, t_total, params.hidden_dim, d)?;
            let cs = params.squared_relu_tanh_clamp_scale;
            for v in fh.iter_mut() {
                *v = clamped_relu2_f32(*v, cs);
            }
            let ffn_upd = mm_bf16_chunked(&mut ops, &fh, &w2_bf16, t_total, d, params.hidden_dim)?;
            let (_, w_log) = st.read_f32(&format!("{fpfx}.ffn_connection.writer.write_logit"))?;
            let (_, ret_log) = st.read_f32(&format!(
                "{fpfx}.ffn_connection.writer.discount.retention_logit"
            ))?;
            let w_w: Vec<f32> = w_log.into_iter().map(|v| 2.0 * sigmoid_f32(v)).collect();
            let ret: Vec<f32> = ret_log
                .into_iter()
                .map(|v| 1.0 - 0.1 * (1.0 - sigmoid_f32(v)))
                .collect();
            wide_write_bf16_streams(&mut streams_bf16, &ffn_upd, t_total, s_cnt, d, &w_w, &ret);
            eprintln!(
                "blk.{:02} ({:<12} GDP+DenseFFN) done in {:.1}s",
                blk.gguf_block,
                pfx,
                bt0.elapsed().as_secs_f64()
            );
        } else if blk.has_moe {
            let fn_in = if !blk.is_mtp {
                let (_, r_log) = st.read_f32(&format!("{pfx}.ffn_connection.reader.read_logit"))?;
                let r_w: Vec<f32> = r_log.into_iter().map(sigmoid_f32).collect();
                let (_, fnw) = st.read_f32(&format!("{pfx}.ffn_norm.weight"))?;
                wide_read_rms_bf16_streams(
                    &streams_bf16,
                    t_total,
                    s_cnt,
                    d,
                    &r_w,
                    &fnw,
                    params.norm_eps,
                )
            } else {
                let (_, fnw) = st.read_f32(&format!("{pfx}.ffn_norm.weight"))?;
                rms_norm_rows_f32(&mtp_res, &fnw, t_total, d, params.norm_eps)
            };

            // Shared expert
            let (_, mut sw1) = read_bf16_raw(&mut st, &format!("{pfx}.shared_experts.w1.weight"))?;
            let (_, mut sw2) = read_bf16_raw(&mut st, &format!("{pfx}.shared_experts.w2.weight"))?;
            fake_quant_bf16_inplace(&mut sw1, tq.sh_dense);
            fake_quant_bf16_inplace(&mut sw2, tq.sh_dense);
            let mut sh = mm_bf16_chunked(&mut ops, &fn_in, &sw1, t_total, orig_inter, d)?;
            let cs = params.squared_relu_tanh_clamp_scale;
            for v in sh.iter_mut() {
                *v = clamped_relu2_f32(*v, cs);
            }
            let mut ffn_upd = mm_bf16_chunked(&mut ops, &sh, &sw2, t_total, d, orig_inter)?;

            // Router + Latent Down
            let rin = norm2.as_deref().unwrap_or(&fn_in);
            let (_, gate_bf16) = read_bf16_raw(&mut st, &format!("{pfx}.gate.weight"))?;
            let (_, rb) = st.read_f32(&format!("{pfx}.router_biases"))?;
            let rlog = mm_bf16_chunked(&mut ops, rin, &gate_bf16, t_total, n_exp, d)?;
            let buckets = route_moe_tokens(
                &rlog,
                &rb,
                t_total,
                n_exp,
                params.moe.num_experts_per_tok,
                params.moe.routed_scale,
                params.moe.router_bias_space != "logit",
            );

            let (_, mut ldown_bf16) =
                read_bf16_raw(&mut st, &format!("{pfx}.routed_expert_down_proj.weight"))?;
            fake_quant_bf16_inplace(&mut ldown_bf16, tq.dsa_lat);
            let lin = mm_bf16_chunked(&mut ops, rin, &ldown_bf16, t_total, latent, d)?;

            // Mandatory 512-expert counts audit for this layer
            let mut c_fresh = vec![0usize; n_exp];
            let mut c_broad = vec![0usize; n_exp];
            let mut c_tot = vec![0usize; n_exp];
            for (e, bkt) in buckets.iter().enumerate() {
                let mut cf = 0usize;
                for &(m, _) in bkt {
                    if m < n_fresh_toks {
                        cf += 1;
                    }
                }
                c_fresh[e] = cf;
                c_broad[e] = bkt.len() - cf;
                c_tot[e] = bkt.len();
            }
            let min_c = *c_tot.iter().min().unwrap();
            let zero_c = c_tot.iter().filter(|&&c| c == 0).count();
            let below_k = c_tot.iter().filter(|&&c| (c as f64) < a.phi_k).count();
            let mut sorted_c = c_tot.clone();
            sorted_c.sort_unstable();
            let med_c = sorted_c[n_exp / 2];
            total_experts_zero += zero_c;
            total_experts_below_k += below_k;

            let do_cut = !a.audit_only
                && cut_blocks
                    .as_ref()
                    .map(|(set, _)| set.contains(&blk.gguf_block))
                    .unwrap_or(true);

            // Accumulate per-expert two-sided `phi_e` Hessians + advance `lout`!
            let mut lout = vec![0.0f32; t_total * latent];
            let mut h_w1_all: Vec<Vec<f64>> = if do_cut {
                vec![vec![0.0f64; latent * latent]; n_exp]
            } else {
                Vec::new()
            };
            let mut h_w2_blk_all: Vec<Vec<f64>> = if do_cut {
                Vec::with_capacity(n_exp)
            } else {
                Vec::new()
            };
            let mut prune_masks: Vec<(Vec<u16>, usize)> = if do_cut {
                Vec::with_capacity(n_exp)
            } else {
                Vec::new()
            };
            let mut pruned_w1: Vec<(usize, usize, Vec<f32>)> = if do_cut {
                Vec::with_capacity(n_exp)
            } else {
                Vec::new()
            };
            let mut pruned_w2: Vec<(usize, usize, Vec<f32>)> = if do_cut {
                Vec::with_capacity(n_exp)
            } else {
                Vec::new()
            };
            let mut h_w1_layer_mean = vec![0.0f64; latent * latent];
            let mut w1_mean_den = 0.0f64;

            // T2.3: Process 512 experts in chunks of 64 with 28-core parallel MXFP4 dequant/LPT/ReLU^2
            // and batched `MtlBatch` GPU command buffers (32 commits/layer instead of 3,072 sync stalls!).
            const FWD_CHUNK: usize = 64;
            let mut e0 = 0usize;
            while e0 < n_exp {
                let e1 = (e0 + FWD_CHUNK).min(n_exp);
                let clen = e1 - e0;

                // 1. Read raw MXFP4 weights for the 64-expert chunk (single physical read per expert).
                let mut raw_chunk: Vec<(Vec<u8>, Vec<u8>, Vec<u8>, Vec<u8>)> = Vec::with_capacity(clen);
                for e in e0..e1 {
                    let w1_n = format!("{pfx}.experts.{e}.w1.weight");
                    let s1_n = format!("{pfx}.experts.{e}.w1.weight_scale");
                    let w2_n = format!("{pfx}.experts.{e}.w2.weight");
                    let s2_n = format!("{pfx}.experts.{e}.w2.weight_scale");
                    let (_, _, w1_raw, s1_raw) = st.read_expert_mxfp4_raw(&w1_n, &s1_n)?;
                    let (_, _, w2_raw, s2_raw) = st.read_expert_mxfp4_raw(&w2_n, &s2_n)?;
                    raw_chunk.push((w1_raw, s1_raw, w2_raw, s2_raw));
                }

                // 2. Parallel CPU: dequant + LPT-prune + gather `x_e` and `x_e_wk` across all 64 experts!
                struct ChunkPrep {
                    pruned: Option<(usize, usize, Vec<f32>, Vec<f32>, Vec<u16>)>,
                    x_e: Vec<f32>,
                    x_e_wk: Vec<f32>,
                    sum_wk2_f: f64,
                    sum_wk2_b: f64,
                }
                let mut preps: Vec<Option<Result<ChunkPrep>>> = (0..clen).map(|_| None).collect();
                let preps_ptr = preps.as_mut_ptr() as usize;
                let lin_ref = &lin;
                let buckets_ref = &buckets;
                let c_fresh_ref = &c_fresh;
                let raw_ref = &raw_chunk;
                let lpt_flag = a.lpt_stratify;
                crate::glimmer::body::par_for(clen, |ci| {
                    let e = e0 + ci;
                    let (w1_raw, s1_raw, w2_raw, s2_raw) = &raw_ref[ci];
                    let res = (|| -> Result<ChunkPrep> {
                        let pruned = if do_cut {
                            let w1_f32 = dequant_mxfp4_matrix(
                                w1_raw, s1_raw, orig_inter, latent, Mxfp4Order::InterleavedLoHi,
                            )?;
                            let w2_f32 = dequant_mxfp4_matrix(
                                w2_raw, s2_raw, latent, orig_inter, Mxfp4Order::InterleavedLoHi,
                            )?;
                            let (mask, w1_p, w2_p) = prune_expert_w2_zero_with_lpt(
                                &w1_f32, &w2_f32, orig_inter, latent, lpt_flag, None,
                            )?;
                            Some((mask.live_count, mask.padded_inter, w1_p, w2_p, mask.live_indices))
                        } else {
                            None
                        };
                        let bkt = &buckets_ref[e];
                        let m_e = bkt.len();
                        let mut x_e = vec![0.0f32; m_e * latent];
                        let mut x_e_wk = if do_cut && m_e > 0 { vec![0.0f32; m_e * latent] } else { Vec::new() };
                        let mut sum_wk2_f = 0.0f64;
                        let mut sum_wk2_b = 0.0f64;
                        let nf = c_fresh_ref[e];
                        for (i, &(tok_m, wk)) in bkt.iter().enumerate() {
                            let src = &lin_ref[tok_m * latent..(tok_m + 1) * latent];
                            x_e[i * latent..(i + 1) * latent].copy_from_slice(src);
                            if do_cut {
                                let dst_w = &mut x_e_wk[i * latent..(i + 1) * latent];
                                for c in 0..latent {
                                    dst_w[c] = src[c] * wk;
                                }
                                let wk2 = (wk as f64) * (wk as f64);
                                if i < nf {
                                    sum_wk2_f += wk2;
                                } else {
                                    sum_wk2_b += wk2;
                                }
                            }
                        }
                        Ok(ChunkPrep { pruned, x_e, x_e_wk, sum_wk2_f, sum_wk2_b })
                    })();
                    unsafe {
                        *(preps_ptr as *mut Option<Result<ChunkPrep>>).add(ci) = Some(res);
                    }
                });
                let mut chunk_preps: Vec<ChunkPrep> = Vec::with_capacity(clen);
                for slot in preps {
                    chunk_preps.push(slot.unwrap()?);
                }
                if do_cut {
                    for cp in chunk_preps.iter_mut() {
                        let (lc, pi, w1_p, w2_p, live_idx) = cp.pruned.take().unwrap();
                        pruned_w1.push((lc, pi, w1_p));
                        pruned_w2.push((lc, pi, w2_p));
                        prune_masks.push((live_idx, pi));
                    }
                }

                // 3. Batched Metal `xtx_f32` for all fresh + broad `x_e_wk` in the 64-expert chunk (1 commit!).
                if do_cut {
                    let mut xtx_items: Vec<(&[f32], usize, usize)> = Vec::with_capacity(clen * 2);
                    let mut xtx_meta: Vec<(usize, f64)> = Vec::with_capacity(clen * 2);
                    for ci in 0..clen {
                        let e = e0 + ci;
                        let m_e = buckets[e].len();
                        if m_e == 0 {
                            continue;
                        }
                        let nf = c_fresh[e];
                        let nb = c_broad[e];
                        let sf = chunk_preps[ci].sum_wk2_f;
                        let sb = chunk_preps[ci].sum_wk2_b;
                        let wf = if nf > 0 && nb > 0 && sf > 0.0 { 0.5 / sf } else if nf > 0 && sf > 0.0 { 1.0 / sf } else { 0.0 };
                        let wb = if nf > 0 && nb > 0 && sb > 0.0 { 0.5 / sb } else if nb > 0 && sb > 0.0 { 1.0 / sb } else { 0.0 };
                        if nf > 0 && wf > 0.0 {
                            xtx_items.push((&chunk_preps[ci].x_e_wk[..nf * latent], nf, latent));
                            xtx_meta.push((e, wf));
                        }
                        if nb > 0 && wb > 0.0 {
                            xtx_items.push((&chunk_preps[ci].x_e_wk[nf * latent..], nb, latent));
                            xtx_meta.push((e, wb));
                        }
                    }
                    let xtx_res = ops.batch_xtx_f32(&xtx_items)?;
                    for ((e, w_fac), h_mat) in xtx_meta.into_iter().zip(xtx_res.into_iter()) {
                        let he = &mut h_w1_all[e];
                        for (dst, &v) in he.iter_mut().zip(h_mat.iter()) {
                            *dst += (v as f64) * w_fac;
                        }
                    }
                    for ci in 0..clen {
                        let e = e0 + ci;
                        if buckets[e].is_empty() {
                            continue;
                        }
                        let w_exp = (chunk_preps[ci].sum_wk2_f + chunk_preps[ci].sum_wk2_b).max(1e-12);
                        for (m_dst, &v) in h_w1_layer_mean.iter_mut().zip(h_w1_all[e].iter()) {
                            *m_dst += v * w_exp;
                        }
                        w1_mean_den += w_exp;
                    }
                }

                // 4. Batched Metal `mm_mxfp4_t` for w1 across all 64 experts (1 commit!).
                let w1_items: Vec<(&[f32], &[u8], &[u8], usize, usize, usize)> = (0..clen)
                    .map(|ci| {
                        let e = e0 + ci;
                        (
                            chunk_preps[ci].x_e.as_slice(),
                            raw_chunk[ci].0.as_slice(),
                            raw_chunk[ci].1.as_slice(),
                            buckets[e].len(),
                            orig_inter,
                            latent,
                        )
                    })
                    .collect();
                let mut h_acts = ops.batch_mxfp4_mm_t(&w1_items)?;

                // 5. Parallel CPU: clamped ReLU^2 + gather pruned `h_pr` for w2 Hessians across 64 experts!
                let mut h_prs: Vec<Vec<f32>> = (0..clen).map(|_| Vec::new()).collect();
                let h_acts_ptr = h_acts.as_mut_ptr() as usize;
                let h_prs_ptr = h_prs.as_mut_ptr() as usize;
                let pm_ref = &prune_masks;
                crate::glimmer::body::par_for(clen, |ci| {
                    let e = e0 + ci;
                    let bkt = &buckets_ref[e];
                    let m_e = bkt.len();
                    if m_e == 0 {
                        return;
                    }
                    let h_act = unsafe { &mut *(h_acts_ptr as *mut Vec<f32>).add(ci) };
                    for v in h_act.iter_mut() {
                        *v = clamped_relu2_f32(*v, cs);
                    }
                    if do_cut {
                        let (live_idx, pi) = &pm_ref[e];
                        let pi = *pi;
                        let mut h_pr = vec![0.0f32; m_e * pi];
                        for (i, &(_, wk)) in bkt.iter().enumerate() {
                            let src = &h_act[i * orig_inter..(i + 1) * orig_inter];
                            let dst = &mut h_pr[i * pi..(i + 1) * pi];
                            for (nj, &oj) in live_idx.iter().enumerate() {
                                dst[nj] = src[oj as usize] * wk;
                            }
                        }
                        unsafe {
                            *(h_prs_ptr as *mut Vec<f32>).add(ci) = h_pr;
                        }
                    }
                });

                // 6. Batched Metal `xtx_blk128_f32` for w2 Hessians across 64 experts (1 commit!).
                if do_cut {
                    let mut h2_chunk: Vec<Vec<f64>> = (0..clen)
                        .map(|ci| vec![0.0f64; (prune_masks[e0 + ci].1 / 128) * 16384])
                        .collect();
                    let mut blk_items: Vec<(&[f32], usize, usize)> = Vec::with_capacity(clen * 2);
                    let mut blk_meta: Vec<(usize, f64)> = Vec::with_capacity(clen * 2);
                    for ci in 0..clen {
                        let e = e0 + ci;
                        if buckets[e].is_empty() {
                            continue;
                        }
                        let pi = prune_masks[e].1;
                        let nf = c_fresh[e];
                        let nb = c_broad[e];
                        let sf = chunk_preps[ci].sum_wk2_f;
                        let sb = chunk_preps[ci].sum_wk2_b;
                        let wf = if nf > 0 && nb > 0 && sf > 0.0 { 0.5 / sf } else if nf > 0 && sf > 0.0 { 1.0 / sf } else { 0.0 };
                        let wb = if nf > 0 && nb > 0 && sb > 0.0 { 0.5 / sb } else if nb > 0 && sb > 0.0 { 1.0 / sb } else { 0.0 };
                        if nf > 0 && wf > 0.0 {
                            blk_items.push((&h_prs[ci][..nf * pi], nf, pi));
                            blk_meta.push((ci, wf));
                        }
                        if nb > 0 && wb > 0.0 {
                            blk_items.push((&h_prs[ci][nf * pi..], nb, pi));
                            blk_meta.push((ci, wb));
                        }
                    }
                    let blk_res = ops.batch_xtx_blk128_f32(&blk_items)?;
                    for ((ci, w_fac), h_mat) in blk_meta.into_iter().zip(blk_res.into_iter()) {
                        for (dst, &v) in h2_chunk[ci].iter_mut().zip(h_mat.iter()) {
                            *dst += (v as f64) * w_fac;
                        }
                    }
                    h_w2_blk_all.extend(h2_chunk);
                }

                // 7. Batched Metal `mm_mxfp4_t` for w2 across all 64 experts (1 commit!) + scatter to `lout`.
                let w2_items: Vec<(&[f32], &[u8], &[u8], usize, usize, usize)> = (0..clen)
                    .map(|ci| {
                        let e = e0 + ci;
                        (
                            h_acts[ci].as_slice(),
                            raw_chunk[ci].2.as_slice(),
                            raw_chunk[ci].3.as_slice(),
                            buckets[e].len(),
                            latent,
                            orig_inter,
                        )
                    })
                    .collect();
                let y_es = ops.batch_mxfp4_mm_t(&w2_items)?;
                for ci in 0..clen {
                    let e = e0 + ci;
                    let bkt = &buckets[e];
                    if bkt.is_empty() {
                        continue;
                    }
                    let y_e = &y_es[ci];
                    for (i, &(tok_m, wk)) in bkt.iter().enumerate() {
                        let src = &y_e[i * latent..(i + 1) * latent];
                        let dst = &mut lout[tok_m * latent..(tok_m + 1) * latent];
                        for c in 0..latent {
                            dst[c] += wk * src[c];
                        }
                    }
                }
                e0 = e1;
            }

            // Finish MoE block residual write (skip if MTP block 40 since it's the final block!)
            if !blk.is_mtp {
                let (_, rnw) = st.read_f32(&format!("{pfx}.routed_expert_norm.weight"))?;
                let lnorm = rms_norm_rows_f32(&lout, &rnw, t_total, latent, params.norm_eps);
                let (_, lup_bf16) =
                    read_bf16_raw(&mut st, &format!("{pfx}.routed_expert_up_proj.weight"))?;
                let rup = mm_bf16_chunked(&mut ops, &lnorm, &lup_bf16, t_total, d, latent)?;
                for (a_v, &b_v) in ffn_upd.iter_mut().zip(rup.iter()) {
                    *a_v += b_v;
                }
                let (_, w_log) = st.read_f32(&format!("{pfx}.ffn_connection.writer.write_logit"))?;
                let (_, ret_log) = st.read_f32(&format!(
                    "{pfx}.ffn_connection.writer.discount.retention_logit"
                ))?;
                let w_w: Vec<f32> = w_log.into_iter().map(|v| 2.0 * sigmoid_f32(v)).collect();
                let ret: Vec<f32> = ret_log
                    .into_iter()
                    .map(|v| 1.0 - 0.1 * (1.0 - sigmoid_f32(v)))
                    .collect();
                wide_write_bf16_streams(&mut streams_bf16, &ffn_upd, t_total, s_cnt, d, &w_w, &ret);
            }

            let fwd_dt = bt0.elapsed().as_secs_f64();
            eprintln!(
                "blk.{:02} ({:<12} moe#{:02} {}) fwd+hess={:.1}s | counts: min={} med={} zero={} below_k={}",
                blk.gguf_block,
                pfx,
                blk.moe_idx.unwrap(),
                if blk.is_mtp { "MTP" } else if blk.is_dsa_moe { "DSA" } else { "GDP" },
                fwd_dt,
                min_c,
                med_c,
                zero_c,
                below_k
            );

            // Apply phi_e shrinkage toward layer-mean H_w1 for rare experts, then cut requested codes!
            let mut cut_snrs = BTreeMap::new();
            if do_cut {
                if w1_mean_den > 0.0 {
                    for v in h_w1_layer_mean.iter_mut() {
                        *v /= w1_mean_den;
                    }
                }
                for e in 0..n_exp {
                    let ce = c_tot[e] as f64;
                    let alpha_s = ce / (ce + a.phi_k);
                    let beta_s = 1.0 - alpha_s;
                    for (dst, &m) in h_w1_all[e].iter_mut().zip(h_w1_layer_mean.iter()) {
                        *dst = alpha_s * (*dst) + beta_s * m;
                    }
                    // Also apply phi_e shrinkage to block-128 w2 Hessians toward each block's mean diagonal
                    // so rare experts (ce << phi_k) never overfit a rank-deficient 128x128 Hessian!
                    if c_tot[e] > 0 {
                        let h2 = &mut h_w2_blk_all[e];
                        let nblk = h2.len() / 16384;
                        for b in 0..nblk {
                            let blk = &mut h2[b * 16384..(b + 1) * 16384];
                            let mut dsum = 0.0f64;
                            for i in 0..128 {
                                dsum += blk[i * 128 + i].max(0.0);
                            }
                            let mdiag = (dsum / 128.0).max(1e-12);
                            for v in blk.iter_mut() {
                                *v *= alpha_s;
                            }
                            for i in 0..128 {
                                blk[i * 128 + i] += beta_s * mdiag;
                            }
                        }
                    }
                }

                // Shared layer-wide suh_w1 (rotates 768-dim latent ONCE per token at inference!)
                let (suh_w1_signs, suh_w1_bits) =
                    make_suh_signs(latent, 0x5EED_0001_u64 + (blk.gguf_block as u64) * 17);
                let (suh_w2_full_signs, suh_w2_full_bits) =
                    make_suh_signs(orig_inter, 0x5EED_0002_u64 + (blk.gguf_block as u64) * 17);

                // T1.5: Hoist rate-invariant Hadamard + Cholesky LDLQ prep ONCE outside `for &code`!
                let need_any_w1 = cut_w1
                    && codes.iter().any(|c| {
                        !a.out_dir
                            .join(format!("blk_{:02}.w1.{}.fm2e", blk.gguf_block, c.as_str()))
                            .is_file()
                    });
                let prepped_w1_all: Vec<PreppedExpert> = if need_any_w1 {
                    let all_in: Vec<(&[f32], usize, HessianKind<'_>)> = (0..n_exp)
                        .map(|e| {
                            (
                                pruned_w1[e].2.as_slice(),
                                pruned_w1[e].1,
                                HessianKind::Full(h_w1_all[e].as_slice()),
                            )
                        })
                        .collect();
                    prep_experts_batch_fitq2(&all_in, latent, &suh_w1_signs, a.damp)?
                } else {
                    Vec::new()
                };

                let need_any_w2_uncomp = cut_w2
                    && !a.w1_w2_compensate
                    && codes.iter().any(|c| {
                        !a.out_dir
                            .join(format!("blk_{:02}.w2.{}.fm2e", blk.gguf_block, c.as_str()))
                            .is_file()
                    });
                let mut prepped_w2_by_cols: BTreeMap<usize, (Vec<usize>, Vec<PreppedExpert>)> =
                    BTreeMap::new();
                if need_any_w2_uncomp {
                    let mut by_cols: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
                    for (e, (_, pi, _)) in pruned_w2.iter().enumerate() {
                        by_cols.entry(*pi).or_default().push(e);
                    }
                    for (pi, eids) in by_cols {
                        let suh_s = &suh_w2_full_signs[..pi];
                        let batch_in: Vec<(&[f32], usize, HessianKind<'_>)> = eids
                            .iter()
                            .map(|&e| {
                                let hk = if c_tot[e] > 0 {
                                    HessianKind::Block128(h_w2_blk_all[e].as_slice())
                                } else {
                                    HessianKind::Identity
                                };
                                (pruned_w2[e].2.as_slice(), latent, hk)
                            })
                            .collect();
                        let prep = prep_experts_batch_fitq2(&batch_in, pi, suh_s, a.damp)?;
                        prepped_w2_by_cols.insert(pi, (eids, prep));
                    }
                }

                let enc = fitq_enc.as_mut().unwrap();
                for &code in &codes {
                    let ct0 = std::time::Instant::now();
                    let w1_path = a
                        .out_dir
                        .join(format!("blk_{:02}.w1.{}.fm2e", blk.gguf_block, code.as_str()));
                    let w2_path = a
                        .out_dir
                        .join(format!("blk_{:02}.w2.{}.fm2e", blk.gguf_block, code.as_str()));
                    if (!cut_w1 || w1_path.is_file()) && (!cut_w2 || w2_path.is_file()) {
                        eprintln!(
                            "  [resume] blk.{:02} {} ({}) already exists on disk, skipping",
                            blk.gguf_block,
                            code.as_str(),
                            a.projs
                        );
                        continue;
                    }

                    let keep_ov = match code {
                        Fitq2Code::T3 => a.keep_t3,
                        Fitq2Code::T3p5 => a.keep_t3p5,
                        Fitq2Code::T2p5 => a.keep_t2p5,
                        Fitq2Code::T2 => a.keep_t2,
                        Fitq2Code::T1p5 => a.keep_t2,
                    };
                    // Cut w1 in batches of `expert_batch` (reusing hoisted PreppedExpert!).
                    // T1.4: When w2 compensation will run on this code, keep w1_hat in RAM directly!
                    let want_w1_hat_ram = cut_w2 && a.w1_w2_compensate && !w2_path.is_file();
                    let mut w1_hat_ram: Vec<Option<Vec<f32>>> = Vec::new();
                    let mut w1_snr_sum = 0.0f64;
                    let w1_bytes_len = if !cut_w1 {
                        0usize
                    } else if w1_path.is_file() {
                        eprintln!("  [resume] blk.{:02} w1 {} already on disk", blk.gguf_block, code.as_str());
                        std::fs::metadata(&w1_path)?.len() as usize
                    } else {
                        let w1_t0 = std::time::Instant::now();
                        let mut w1_blobs: Vec<(u32, Vec<u8>)> = Vec::with_capacity(n_exp);
                        if want_w1_hat_ram {
                            w1_hat_ram = vec![None; n_exp];
                        }
                        let mut e0 = 0usize;
                        while e0 < n_exp {
                            let e1 = (e0 + a.expert_batch).min(n_exp);
                            let refs: Vec<&PreppedExpert> = (e0..e1).map(|e| &prepped_w1_all[e]).collect();
                            let res = quantize_prepped_experts_fitq2_metal(
                                enc,
                                Some(&mut ops),
                                &refs,
                                latent,
                                code,
                                &suh_w1_signs,
                                &suh_w1_bits,
                                keep_ov,
                                a.syav_prescale,
                                want_w1_hat_ram,
                            )?;
                            for (i, (r, dq_opt)) in res.into_iter().enumerate() {
                                w1_snr_sum += r.snr_fitq2_db;
                                w1_blobs.push((pruned_w1[e0 + i].0 as u32, r.blob));
                                if want_w1_hat_ram {
                                    w1_hat_ram[e0 + i] = dq_opt;
                                }
                            }
                            e0 = e1;
                        }
                        let fm2e_w1 = pack_fm2e_layer_blob(&w1_blobs)?;
                        std::fs::write(&w1_path, &fm2e_w1)?;
                        eprintln!(
                            "    blk.{:02} w1 {:4} done in {:.1}s | mean={:.2} dB ({:.3} GiB)",
                            blk.gguf_block,
                            code.as_str(),
                            w1_t0.elapsed().as_secs_f64(),
                            w1_snr_sum / (n_exp as f64),
                            fm2e_w1.len() as f64 / (1024.0 * 1024.0 * 1024.0)
                        );
                        fm2e_w1.len()
                    };

                    // T1.4: Metal-accelerated `phi_e`-shrunk `W1 -> W2` block-128 ridge compensation:
                    // uses in-RAM `w1_hat_ram` (fallback to disk only on resume) + Metal `xtx_blk128_f32`
                    // and `xty_blk128_f32` instead of scalar CPU f64 loops!
                    let w2_comp_storage: Vec<Vec<f32>> = if cut_w2 && a.w1_w2_compensate && !w2_path.is_file() && (w1_hat_ram.len() == n_exp || w1_path.is_file()) {
                        let t_comp0 = std::time::Instant::now();
                        let disk_fallback = if w1_hat_ram.len() == n_exp {
                            None
                        } else {
                            let raw_fm2e_w1 = std::fs::read(&w1_path)?;
                            let ents_w1 = parse_fm2e_layer_blob(&raw_fm2e_w1)?;
                            Some((raw_fm2e_w1, ents_w1))
                        };
                        let mut comp_all: Vec<Vec<f32>> = (0..n_exp).map(|_| Vec::new()).collect();
                        let chunk_sz = 64usize;
                        let mut c0_exp = 0usize;
                        while c0_exp < n_exp {
                            let c1_exp = (c0_exp + chunk_sz).min(n_exp);
                            let clen = c1_exp - c0_exp;
                            // 1) Parallel x_e pack (+ disk dequant only on resume fallback).
                            let mut x_and_w1: Vec<Option<Result<(Vec<f32>, Option<Vec<f32>>)>>> =
                                (0..clen).map(|_| None).collect();
                            let xw_ptr = x_and_w1.as_mut_ptr() as usize;
                            crate::nemochonk::par_for(clen, |ci| {
                                let e = c0_exp + ci;
                                let bkt = &buckets[e];
                                let m_e = bkt.len();
                                if m_e == 0 {
                                    return;
                                }
                                let mut x_e = vec![0.0f32; m_e * latent];
                                for (i, &(tok_m, _)) in bkt.iter().enumerate() {
                                    x_e[i * latent..(i + 1) * latent]
                                        .copy_from_slice(&lin[tok_m * latent..(tok_m + 1) * latent]);
                                }
                                let res = if let Some((ref raw_fm2e_w1, ref ents_w1)) = disk_fallback {
                                    if e >= ents_w1.len() {
                                        return;
                                    }
                                    let ent = ents_w1[e];
                                    let off = ent.byte_offset as usize;
                                    let len = ent.byte_len as usize;
                                    dequantize_matrix_fitq2(&raw_fm2e_w1[off..off + len])
                                        .map(|(_, _, w1_hat)| (x_e, Some(w1_hat)))
                                } else {
                                    Ok((x_e, None))
                                };
                                unsafe {
                                    *(xw_ptr as *mut Option<Result<(Vec<f32>, Option<Vec<f32>>)>>).add(ci) = Some(res);
                                }
                            });

                            // 2) Fast Metal GEMM for a_t & a_q, then parallel activation + diff, then Metal xtx + xty!
                            let mut raw_acts: Vec<Option<(Vec<f32>, Vec<f32>)>> = Vec::with_capacity(clen);
                            for (ci, opt) in x_and_w1.into_iter().enumerate() {
                                let e = c0_exp + ci;
                                let pi = pruned_w2[e].1;
                                let m_e = buckets[e].len();
                                if let Some(res) = opt {
                                    let (x_e, w1_disk_opt) = res?;
                                    let w1_hat_slice: &[f32] = match w1_disk_opt.as_deref() {
                                        Some(s) => s,
                                        None => w1_hat_ram[e].as_deref().unwrap(),
                                    };
                                    let a_t = ops.mm_f32_t(&x_e, &pruned_w1[e].2, m_e, pi, latent)?;
                                    let a_q = ops.mm_f32_t(&x_e, w1_hat_slice, m_e, pi, latent)?;
                                    raw_acts.push(Some((a_t, a_q)));
                                } else {
                                    raw_acts.push(None);
                                }
                            }
                            // 2b) Parallel clamped_relu2 * wk -> in-place (diff = a_t - a_q, a_q)
                            let ra_ptr = raw_acts.as_mut_ptr() as usize;
                            crate::nemochonk::par_for(clen, |ci| {
                                let e = c0_exp + ci;
                                let slot = unsafe {
                                    &mut *(ra_ptr as *mut Option<(Vec<f32>, Vec<f32>)>).add(ci)
                                };
                                if let Some((ref mut a_t, ref mut a_q)) = slot {
                                    let (live_cnt, pi, _) = pruned_w2[e];
                                    let bkt = &buckets[e];
                                    for (i, &(_, wk)) in bkt.iter().enumerate() {
                                        let rt = &mut a_t[i * pi..(i + 1) * pi];
                                        let rq = &mut a_q[i * pi..(i + 1) * pi];
                                        for j in 0..live_cnt {
                                            let tv = clamped_relu2_f32(rt[j], cs) * wk;
                                            let qv = clamped_relu2_f32(rq[j], cs) * wk;
                                            rt[j] = tv - qv; // diff = a_t - a_q
                                            rq[j] = qv;
                                        }
                                        for j in live_cnt..pi {
                                            rt[j] = 0.0;
                                            rq[j] = 0.0;
                                        }
                                    }
                                }
                            });
                            // 2c) Metal block-128 Gram matrices: H_hat = A_q^T A_q, D_cross = Diff^T A_q
                            let mut grams_chunk: Vec<Option<(Vec<f32>, Vec<f32>)>> = Vec::with_capacity(clen);
                            for (ci, act_opt) in raw_acts.into_iter().enumerate() {
                                let e = c0_exp + ci;
                                let pi = pruned_w2[e].1;
                                let m_e = buckets[e].len();
                                if let Some((diff, a_q)) = act_opt {
                                    let h_hat_f32 = ops.xtx_blk128_f32(&a_q, m_e, pi)?;
                                    let d_cross_f32 = ops.xty_blk128_f32(&diff, &a_q, m_e, pi)?;
                                    grams_chunk.push(Some((h_hat_f32, d_cross_f32)));
                                } else {
                                    grams_chunk.push(None);
                                }
                            }
                            // 3) Parallel 128x128 ridge solve & W2* update across all CPU cores!
                            let comp_ptr = comp_all.as_mut_ptr() as usize;
                            crate::nemochonk::par_for(clen, |ci| {
                                let e = c0_exp + ci;
                                let (_live_cnt, pi, ref w2_orig_p) = pruned_w2[e];
                                let mut w2_star = w2_orig_p.clone();
                                if let Some((ref h_hat_all, ref d_cross_all)) = grams_chunk[ci] {
                                    let m_e = buckets[e].len();
                                    let nblk = pi / 128;
                                    let shrink = (m_e as f64) / ((m_e as f64) + a.phi_k);
                                    let mut h_hat = vec![0.0f64; 128 * 128];
                                    let mut d_cross = vec![0.0f64; 128 * 128];
                                    for b in 0..nblk {
                                        let c0 = b * 128;
                                        let hb_src = &h_hat_all[b * 16384..(b + 1) * 16384];
                                        let db_src = &d_cross_all[b * 16384..(b + 1) * 16384];
                                        for i in 0..16384 {
                                            h_hat[i] = hb_src[i] as f64;
                                            d_cross[i] = db_src[i] as f64;
                                        }
                                        let mdiag: f64 =
                                            (0..128).map(|i| h_hat[i * 128 + i]).sum::<f64>() / 128.0;
                                        if mdiag <= 1e-12 {
                                            continue;
                                        }
                                        let lam = (a.damp.max(0.05)) * mdiag;
                                        for i in 0..128 {
                                            h_hat[i * 128 + i] += lam;
                                        }
                                        if let Some(s_mat) = solve_spd_right_blk(&h_hat, &d_cross, 128, 128) {
                                            let s_f32: Vec<f32> =
                                                s_mat.iter().map(|&v| (shrink * v) as f32).collect();
                                            for r in 0..latent {
                                                let w_row = &w2_orig_p[r * pi + c0..r * pi + c0 + 128];
                                                let d_row = &mut w2_star[r * pi + c0..r * pi + c0 + 128];
                                                for p in 0..128 {
                                                    let wp = w_row[p];
                                                    let srow = &s_f32[p * 128..(p + 1) * 128];
                                                    for q in 0..128 {
                                                        d_row[q] += wp * srow[q];
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                                unsafe {
                                    *(comp_ptr as *mut Vec<f32>).add(e) = w2_star;
                                }
                            });
                            c0_exp = c1_exp;
                        }
                        if std::env::var("FITQ2_PROFILE").is_ok() {
                            eprintln!(
                                "    [prof-w1w2-comp] blk.{:02} {} done in {:.2}s",
                                blk.gguf_block,
                                code.as_str(),
                                t_comp0.elapsed().as_secs_f64()
                            );
                        }
                        comp_all
                    } else {
                        Vec::new()
                    };

                    // Cut w2 grouped by padded_inter (reusing hoisted PreppedExpert when uncompensated!)
                    let mut w2_snr_sum = 0.0f64;
                    let w2_bytes_len = if !cut_w2 {
                        0usize
                    } else if w2_path.is_file() {
                        eprintln!("  [resume] blk.{:02} w2 {} already on disk", blk.gguf_block, code.as_str());
                        std::fs::metadata(&w2_path)?.len() as usize
                    } else {
                        let w2_t0 = std::time::Instant::now();
                        let mut w2_blobs: Vec<Option<(u32, Vec<u8>)>> = vec![None; n_exp];
                        if !prepped_w2_by_cols.is_empty() && w2_comp_storage.is_empty() {
                            for (&pi, (eids, prepped_vec)) in &prepped_w2_by_cols {
                                let suh_s = &suh_w2_full_signs[..pi];
                                let suh_b = &suh_w2_full_bits[..pi / 8];
                                let mut i0 = 0usize;
                                while i0 < eids.len() {
                                    let i1 = (i0 + a.expert_batch).min(eids.len());
                                    let refs: Vec<&PreppedExpert> =
                                        (i0..i1).map(|k| &prepped_vec[k]).collect();
                                    let res = quantize_prepped_experts_fitq2_metal(
                                        enc,
                                        Some(&mut ops),
                                        &refs,
                                        pi,
                                        code,
                                        suh_s,
                                        suh_b,
                                        keep_ov,
                                        a.syav_prescale,
                                        false,
                                    )?;
                                    for (k, (r, _)) in res.into_iter().enumerate() {
                                        let e = eids[i0 + k];
                                        w2_snr_sum += r.snr_fitq2_db;
                                        w2_blobs[e] = Some((pruned_w2[e].0 as u32, r.blob));
                                    }
                                    i0 = i1;
                                }
                            }
                        } else {
                            let mut by_cols: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
                            for (e, (_, pi, _)) in pruned_w2.iter().enumerate() {
                                by_cols.entry(*pi).or_default().push(e);
                            }
                            for (pi, eids) in by_cols {
                                let suh_s = &suh_w2_full_signs[..pi];
                                let suh_b = &suh_w2_full_bits[..pi / 8];
                                let mut i0 = 0usize;
                                while i0 < eids.len() {
                                    let i1 = (i0 + a.expert_batch).min(eids.len());
                                    let batch_in: Vec<(&[f32], usize, HessianKind<'_>)> = (i0..i1)
                                        .map(|k| {
                                            let e = eids[k];
                                            let hk = if c_tot[e] > 0 {
                                                HessianKind::Block128(h_w2_blk_all[e].as_slice())
                                            } else {
                                                HessianKind::Identity
                                            };
                                            let w2_slice = if !w2_comp_storage.is_empty() {
                                                w2_comp_storage[e].as_slice()
                                            } else {
                                                pruned_w2[e].2.as_slice()
                                            };
                                            (w2_slice, latent, hk)
                                        })
                                        .collect();
                                    let prep = prep_experts_batch_fitq2(&batch_in, pi, suh_s, a.damp)?;
                                    let refs: Vec<&PreppedExpert> = prep.iter().collect();
                                    let res = quantize_prepped_experts_fitq2_metal(
                                        enc,
                                        Some(&mut ops),
                                        &refs,
                                        pi,
                                        code,
                                        suh_s,
                                        suh_b,
                                        keep_ov,
                                        a.syav_prescale,
                                        false,
                                    )?;
                                    for (k, (r, _)) in res.into_iter().enumerate() {
                                        let e = eids[i0 + k];
                                        w2_snr_sum += r.snr_fitq2_db;
                                        w2_blobs[e] = Some((pruned_w2[e].0 as u32, r.blob));
                                    }
                                    i0 = i1;
                                }
                            }
                        }
                        let w2_final: Vec<(u32, Vec<u8>)> =
                            w2_blobs.into_iter().map(|o| o.unwrap()).collect();
                        let fm2e_w2 = pack_fm2e_layer_blob(&w2_final)?;
                        std::fs::write(&w2_path, &fm2e_w2)?;
                        eprintln!(
                            "    blk.{:02} w2 {:4} done in {:.1}s | mean={:.2} dB ({:.3} GiB)",
                            blk.gguf_block,
                            code.as_str(),
                            w2_t0.elapsed().as_secs_f64(),
                            w2_snr_sum / (n_exp as f64),
                            fm2e_w2.len() as f64 / (1024.0 * 1024.0 * 1024.0)
                        );
                        fm2e_w2.len()
                    };

                    let mean_w1_db = w1_snr_sum / (n_exp as f64);
                    let mean_w2_db = w2_snr_sum / (n_exp as f64);
                    eprintln!(
                        "  blk.{:02} {:4} done in {:.1}s | w1={:.2} dB ({:.3} GiB) | w2={:.2} dB ({:.3} GiB)",
                        blk.gguf_block,
                        code.as_str(),
                        ct0.elapsed().as_secs_f64(),
                        mean_w1_db,
                        w1_bytes_len as f64 / (1024.0 * 1024.0 * 1024.0),
                        mean_w2_db,
                        w2_bytes_len as f64 / (1024.0 * 1024.0 * 1024.0),
                    );
                    cut_snrs.insert(
                        code.as_str().to_string(),
                        json!({
                            "w1_mean_snr_db": mean_w1_db,
                            "w2_mean_snr_db": mean_w2_db,
                            "w1_bytes": w1_bytes_len,
                            "w2_bytes": w2_bytes_len,
                        }),
                    );
                }
            }

            audit_layers.push(json!({
                "gguf_block": blk.gguf_block,
                "attn_prefix": pfx,
                "moe_idx": blk.moe_idx,
                "kind": if blk.is_mtp { "MTP" } else if blk.is_dsa_moe { "DSA" } else { "GDP" },
                "min_count": min_c,
                "median_count": med_c,
                "experts_zero": zero_c,
                "experts_below_k": below_k,
                "cut_snrs": cut_snrs,
            }));
        } else {
            eprintln!(
                "blk.{:02} ({:<12} GDP-only) done in {:.1}s",
                blk.gguf_block,
                pfx,
                bt0.elapsed().as_secs_f64()
            );
        }
    }
    let _ = final_h_trunk;

    let report = json!({
        "ok": true,
        "verb": "nemochonk-hessian-cut",
        "fresh_tokens": n_fresh_toks,
        "broad_tokens": n_broad_toks,
        "total_tokens": t_total,
        "phi_k": a.phi_k,
        "total_experts_zero": total_experts_zero,
        "total_experts_below_k": total_experts_below_k,
        "elapsed_secs": t0.elapsed().as_secs_f64(),
        "layers": audit_layers,
    });
    std::fs::write(
        a.out_dir.join("HESSIAN_CUT_REPORT.json"),
        serde_json::to_string_pretty(&report)?,
    )?;
    Ok(report)
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct LayerCodeChoice {
    pub w1: String,
    pub w2: String,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct NemoChonkPlan {
    pub name: String,
    /// Map of GGUF block index (e.g. `"3"`, `"4"`, ..., `"40"`) -> `{"w1": "t3", "w2": "t3p5"}`.
    /// Omitted blocks run stock MXFP4 teacher (useful for single-layer discovery ablations!).
    pub blocks: BTreeMap<String, LayerCodeChoice>,
}

/// CLI arguments for `incubator nemochonk-witness`.
#[derive(Args, Clone, Debug)]
pub struct NemoChonkWitnessCli {
    /// Downloaded official `mistralai/NemoChonk-Nano-95B-A7B-Preview` directory
    #[arg(long)]
    pub model_dir: PathBuf,
    /// Held-out tokenized JSONL (`{"tokens": [...]}`)
    #[arg(long)]
    pub eval_rows: PathBuf,
    /// Path to save or read cached lossless teacher final hidden states (`[T, 3072]` F32)
    #[arg(long)]
    pub teacher_h_bin: PathBuf,
    /// Directory containing `blk_XX.{w1,w2}.{t2p5,t3,t3p5}.fm2e`
    #[arg(long)]
    pub fm2e_dir: Option<PathBuf>,
    /// Optional JSON plan (`NemoChonkPlan`) to evaluate as student against cached teacher
    #[arg(long)]
    pub plan_json: Option<PathBuf>,
    /// Max eval rows (`0` = all)
    #[arg(long, default_value_t = 0)]
    pub max_rows: usize,
    /// Max seq len (`<= 2048`)
    #[arg(long, default_value_t = 1024)]
    pub max_seq_len: usize,
    /// Optional JSON output path
    #[arg(long)]
    pub out_json: Option<PathBuf>,
    /// Optional non-expert trunk fake-quant mode (none|emb_out_q8|emb_out_q6k|gdp_q8|gdp_q6k|sh_dense_q6k|tight_q8_all|tight_q6k_combo|tight_q6k_full)
    #[arg(long, default_value = "none")]
    pub trunk_quant: String,
}

#[cfg(target_os = "macos")]
fn eval_full_vocab_kld_top1_ppl(
    ops: &mut NemoMetalOps,
    st: &mut NemoChonkSafetensors,
    params: &NemoChonkParams,
    teacher_h: &[f32],
    student_h: &[f32],
    tokens: &[u32],
    seq_offsets: &[usize],
    student_lm_head_q: WeightSimQuant,
) -> Result<Value> {
    let t_total = tokens.len();
    let d = params.dim;
    let vocab = params.vocab_size;

    // Predict token m+1 from hidden state at position m (excluding last token of each sequence).
    let mut eval_pos = Vec::with_capacity(t_total);
    let mut eval_tgt = Vec::with_capacity(t_total);
    for si in 0..(seq_offsets.len() - 1) {
        let s0 = seq_offsets[si];
        let s1 = seq_offsets[si + 1];
        for m in s0..(s1 - 1) {
            eval_pos.push(m);
            eval_tgt.push(tokens[m + 1] as usize);
        }
    }
    let n_eval = eval_pos.len();
    let mut th_eval = vec![0.0f32; n_eval * d];
    let mut sh_eval = vec![0.0f32; n_eval * d];
    for (i, &p) in eval_pos.iter().enumerate() {
        th_eval[i * d..(i + 1) * d].copy_from_slice(&teacher_h[p * d..(p + 1) * d]);
        sh_eval[i * d..(i + 1) * d].copy_from_slice(&student_h[p * d..(p + 1) * d]);
    }

    let (_, lm_head_bf16) = read_bf16_raw(st, "output.weight")?;
    let student_lm_head_buf = if student_lm_head_q != WeightSimQuant::None {
        let mut s = lm_head_bf16.clone();
        fake_quant_bf16_inplace(&mut s, student_lm_head_q);
        Some(s)
    } else {
        None
    };
    let lm_head_s: &[u8] = student_lm_head_buf.as_deref().unwrap_or(&lm_head_bf16);
    const VCHUNK: usize = 16384;
    const TCHUNK: usize = 256;

    let mut sum_kld = 0.0f64;
    let mut sum_nll_t = 0.0f64;
    let mut sum_nll_s = 0.0f64;
    let mut top1_match = 0usize;

    let mut t0_i = 0usize;
    while t0_i < n_eval {
        let tm = (n_eval - t0_i).min(TCHUNK);
        let th_c = &th_eval[t0_i * d..(t0_i + tm) * d];
        let sh_c = &sh_eval[t0_i * d..(t0_i + tm) * d];

        // Pass 1 over vocab chunks: exact max + log-sum-exp + argmax + target logit
        let mut t_max = vec![f64::NEG_INFINITY; tm];
        let mut s_max = vec![f64::NEG_INFINITY; tm];
        let mut t_arg = vec![0usize; tm];
        let mut s_arg = vec![0usize; tm];
        let mut t_tgt_l = vec![0.0f64; tm];
        let mut s_tgt_l = vec![0.0f64; tm];

        let mut v0 = 0usize;
        while v0 < vocab {
            let vn = (vocab - v0).min(VCHUNK);
            let w_slice_t = &lm_head_bf16[v0 * d * 2..(v0 + vn) * d * 2];
            let w_slice_s = &lm_head_s[v0 * d * 2..(v0 + vn) * d * 2];
            let lt = ops.mm_bf16_t(th_c, w_slice_t, tm, vn, d)?;
            let ls = ops.mm_bf16_t(sh_c, w_slice_s, tm, vn, d)?;
            for i in 0..tm {
                let tgt = eval_tgt[t0_i + i];
                if tgt >= v0 && tgt < v0 + vn {
                    t_tgt_l[i] = lt[i * vn + (tgt - v0)] as f64;
                    s_tgt_l[i] = ls[i * vn + (tgt - v0)] as f64;
                }
                let r_t = &lt[i * vn..(i + 1) * vn];
                let r_s = &ls[i * vn..(i + 1) * vn];
                for j in 0..vn {
                    let vt = r_t[j] as f64;
                    if vt > t_max[i] {
                        t_max[i] = vt;
                        t_arg[i] = v0 + j;
                    }
                    let vs = r_s[j] as f64;
                    if vs > s_max[i] {
                        s_max[i] = vs;
                        s_arg[i] = v0 + j;
                    }
                }
            }
            v0 += vn;
        }

        // Pass 2: sum exp & exact KL = sum_v p_t * (log p_t - log p_s)
        let mut t_z = vec![0.0f64; tm];
        let mut s_z = vec![0.0f64; tm];
        let mut dot_p_diff = vec![0.0f64; tm]; // sum_v exp(lt - t_max) * ((lt - t_max) - (ls - s_max))

        v0 = 0;
        while v0 < vocab {
            let vn = (vocab - v0).min(VCHUNK);
            let w_slice_t = &lm_head_bf16[v0 * d * 2..(v0 + vn) * d * 2];
            let w_slice_s = &lm_head_s[v0 * d * 2..(v0 + vn) * d * 2];
            let lt = ops.mm_bf16_t(th_c, w_slice_t, tm, vn, d)?;
            let ls = ops.mm_bf16_t(sh_c, w_slice_s, tm, vn, d)?;
            for i in 0..tm {
                let mt = t_max[i];
                let ms = s_max[i];
                let r_t = &lt[i * vn..(i + 1) * vn];
                let r_s = &ls[i * vn..(i + 1) * vn];
                let mut zt = 0.0f64;
                let mut zs = 0.0f64;
                let mut dp = 0.0f64;
                for j in 0..vn {
                    let dt = (r_t[j] as f64) - mt;
                    let ds = (r_s[j] as f64) - ms;
                    let et = dt.exp();
                    let es = ds.exp();
                    zt += et;
                    zs += es;
                    dp += et * (dt - ds);
                }
                t_z[i] += zt;
                s_z[i] += zs;
                dot_p_diff[i] += dp;
            }
            v0 += vn;
        }

        for i in 0..tm {
            let lse_t = t_max[i] + t_z[i].ln();
            let lse_s = s_max[i] + s_z[i].ln();
            let kld = (dot_p_diff[i] / t_z[i]) + (s_z[i].ln() - t_z[i].ln());
            sum_kld += kld.max(0.0);
            sum_nll_t += lse_t - t_tgt_l[i];
            sum_nll_s += lse_s - s_tgt_l[i];
            if t_arg[i] == s_arg[i] {
                top1_match += 1;
            }
        }
        t0_i += tm;
    }

    let mean_kld = sum_kld / (n_eval as f64);
    let top1_pct = 100.0 * (top1_match as f64) / (n_eval as f64);
    let teacher_ppl = (sum_nll_t / (n_eval as f64)).exp();
    let student_ppl = (sum_nll_s / (n_eval as f64)).exp();
    let ppl_delta_pct = 100.0 * (student_ppl - teacher_ppl) / teacher_ppl;

    Ok(json!({
        "eval_tokens": n_eval,
        "mean_kld": mean_kld,
        "top1_pct": top1_pct,
        "top1_match": top1_match,
        "teacher_ppl": teacher_ppl,
        "student_ppl": student_ppl,
        "ppl_delta_pct": ppl_delta_pct,
    }))
}

#[cfg(target_os = "macos")]
pub fn run_nemochonk_witness_cli(a: NemoChonkWitnessCli) -> Result<Value> {
    let t0 = std::time::Instant::now();
    let params = NemoChonkParams::from_json_file(&a.model_dir.join("params.json"))?;
    let bmap = params.block_map()?;
    let mut st = NemoChonkSafetensors::open_dir(&a.model_dir)?;
    let mut ops = NemoMetalOps::new()?;

    let (all_toks, seq_offsets) = load_token_rows(&a.eval_rows, a.max_rows, a.max_seq_len)?;
    let t_total = all_toks.len();
    let d = params.dim;
    let s_cnt = params.num_residuals();
    let n_exp = params.moe.num_experts;
    let latent = params.moe.expert_latent_dim;
    let orig_inter = params.moe.expert_hidden_dim;

    let plan: Option<NemoChonkPlan> = match &a.plan_json {
        Some(p) => Some(serde_json::from_str(&std::fs::read_to_string(p)?)?),
        None => None,
    };

    let tq = TrunkQuantSpec::from_name(&a.trunk_quant)?;

    // Embed into BF16 streams (fake-quantizing accessed rows if emb_out quant requested!)
    let mut streams_bf16 = vec![0u16; t_total * s_cnt * d];
    st.with_tensor("tok_embeddings.weight", |_, _, data| {
        let st_ptr = streams_bf16.as_mut_ptr() as usize;
        par_for(t_total, |m| {
            let tid = all_toks[m] as usize;
            let mut row = data[tid * d * 2..(tid + 1) * d * 2].to_vec();
            fake_quant_bf16_inplace(&mut row, tq.emb_out);
            for s in 0..s_cnt {
                let dst = unsafe {
                    std::slice::from_raw_parts_mut(
                        (st_ptr as *mut u16).add((m * s_cnt + s) * d),
                        d,
                    )
                };
                for c in 0..d {
                    dst[c] = u16::from_le_bytes([row[2 * c], row[2 * c + 1]]);
                }
            }
        });
        Ok(())
    })?;

    for blk in bmap.iter().filter(|b| !b.is_mtp) {
        let pfx = &blk.attn_prefix;
        let (_, r_log) = st.read_f32(&format!("{pfx}.attention_connection.reader.read_logit"))?;
        let r_w: Vec<f32> = r_log.into_iter().map(sigmoid_f32).collect();
        let (_, anw) = st.read_f32(&format!("{pfx}.attention_norm.weight"))?;
        let norm1 = wide_read_rms_bf16_streams(
            &streams_bf16,
            t_total,
            s_cnt,
            d,
            &r_w,
            &anw,
            params.norm_eps,
        );
        let norm2 = if blk.has_moe {
            let (_, mr_log) = st.read_f32(&format!("{pfx}.shortcut_moe_reader.read_logit"))?;
            let mr_w: Vec<f32> = mr_log.into_iter().map(sigmoid_f32).collect();
            let (_, mnw) = st.read_f32(&format!("{pfx}.shortcut_moe_pre_norm.weight"))?;
            Some(wide_read_rms_bf16_streams(
                &streams_bf16,
                t_total,
                s_cnt,
                d,
                &mr_w,
                &mnw,
                params.norm_eps,
            ))
        } else {
            None
        };

        let attn_upd = run_block_attention(&mut ops, &mut st, &params, blk, &norm1, &seq_offsets, tq)?;
        let (_, w_log) = st.read_f32(&format!("{pfx}.attention_connection.writer.write_logit"))?;
        let (_, ret_log) = st.read_f32(&format!(
            "{pfx}.attention_connection.writer.discount.retention_logit"
        ))?;
        let w_w: Vec<f32> = w_log.into_iter().map(|v| 2.0 * sigmoid_f32(v)).collect();
        let ret: Vec<f32> = ret_log
            .into_iter()
            .map(|v| 1.0 - 0.1 * (1.0 - sigmoid_f32(v)))
            .collect();
        wide_write_bf16_streams(&mut streams_bf16, &attn_upd, t_total, s_cnt, d, &w_w, &ret);

        if blk.has_dense_ffn {
            let fpfx = blk.dense_ffn_prefix.as_deref().unwrap();
            let (_, r_log) = st.read_f32(&format!("{fpfx}.ffn_connection.reader.read_logit"))?;
            let r_w: Vec<f32> = r_log.into_iter().map(sigmoid_f32).collect();
            let (_, fnw) = st.read_f32(&format!("{fpfx}.ffn_norm.weight"))?;
            let fn_in = wide_read_rms_bf16_streams(
                &streams_bf16,
                t_total,
                s_cnt,
                d,
                &r_w,
                &fnw,
                params.norm_eps,
            );
            let (_, mut w1_bf16) = read_bf16_raw(&mut st, &format!("{fpfx}.ffn.ffn.w1.weight"))?;
            let (_, mut w2_bf16) = read_bf16_raw(&mut st, &format!("{fpfx}.ffn.ffn.w2.weight"))?;
            fake_quant_bf16_inplace(&mut w1_bf16, tq.sh_dense);
            fake_quant_bf16_inplace(&mut w2_bf16, tq.sh_dense);
            let mut fh = mm_bf16_chunked(&mut ops, &fn_in, &w1_bf16, t_total, params.hidden_dim, d)?;
            let cs = params.squared_relu_tanh_clamp_scale;
            for v in fh.iter_mut() {
                *v = clamped_relu2_f32(*v, cs);
            }
            let ffn_upd = mm_bf16_chunked(&mut ops, &fh, &w2_bf16, t_total, d, params.hidden_dim)?;
            let (_, w_log) = st.read_f32(&format!("{fpfx}.ffn_connection.writer.write_logit"))?;
            let (_, ret_log) = st.read_f32(&format!(
                "{fpfx}.ffn_connection.writer.discount.retention_logit"
            ))?;
            let w_w: Vec<f32> = w_log.into_iter().map(|v| 2.0 * sigmoid_f32(v)).collect();
            let ret: Vec<f32> = ret_log
                .into_iter()
                .map(|v| 1.0 - 0.1 * (1.0 - sigmoid_f32(v)))
                .collect();
            wide_write_bf16_streams(&mut streams_bf16, &ffn_upd, t_total, s_cnt, d, &w_w, &ret);
        } else if blk.has_moe {
            let (_, r_log) = st.read_f32(&format!("{pfx}.ffn_connection.reader.read_logit"))?;
            let r_w: Vec<f32> = r_log.into_iter().map(sigmoid_f32).collect();
            let (_, fnw) = st.read_f32(&format!("{pfx}.ffn_norm.weight"))?;
            let fn_in = wide_read_rms_bf16_streams(
                &streams_bf16,
                t_total,
                s_cnt,
                d,
                &r_w,
                &fnw,
                params.norm_eps,
            );

            let (_, mut sw1) = read_bf16_raw(&mut st, &format!("{pfx}.shared_experts.w1.weight"))?;
            let (_, mut sw2) = read_bf16_raw(&mut st, &format!("{pfx}.shared_experts.w2.weight"))?;
            fake_quant_bf16_inplace(&mut sw1, tq.sh_dense);
            fake_quant_bf16_inplace(&mut sw2, tq.sh_dense);
            let mut sh = mm_bf16_chunked(&mut ops, &fn_in, &sw1, t_total, orig_inter, d)?;
            let cs = params.squared_relu_tanh_clamp_scale;
            for v in sh.iter_mut() {
                *v = clamped_relu2_f32(*v, cs);
            }
            let mut ffn_upd = mm_bf16_chunked(&mut ops, &sh, &sw2, t_total, d, orig_inter)?;

            let rin = norm2.as_deref().unwrap_or(&fn_in);
            let (_, gate_bf16) = read_bf16_raw(&mut st, &format!("{pfx}.gate.weight"))?;
            let (_, rb) = st.read_f32(&format!("{pfx}.router_biases"))?;
            let rlog = mm_bf16_chunked(&mut ops, rin, &gate_bf16, t_total, n_exp, d)?;
            let buckets = route_moe_tokens(
                &rlog,
                &rb,
                t_total,
                n_exp,
                params.moe.num_experts_per_tok,
                params.moe.routed_scale,
                params.moe.router_bias_space != "logit",
            );
            let (_, mut ldown_bf16) =
                read_bf16_raw(&mut st, &format!("{pfx}.routed_expert_down_proj.weight"))?;
            fake_quant_bf16_inplace(&mut ldown_bf16, tq.dsa_lat);
            let lin = mm_bf16_chunked(&mut ops, rin, &ldown_bf16, t_total, latent, d)?;
            let mut lout = vec![0.0f32; t_total * latent];

            let choice = plan
                .as_ref()
                .and_then(|pl| pl.blocks.get(&blk.gguf_block.to_string()));
            if let (Some(ch), Some(fdir)) = (choice, a.fm2e_dir.as_deref()) {
                let use_fm1 = ch.w1 != "stock";
                let use_fm2 = ch.w2 != "stock";
                let b1 = if use_fm1 {
                    Some(std::fs::read(fdir.join(format!("blk_{:02}.w1.{}.fm2e", blk.gguf_block, ch.w1)))?)
                } else {
                    None
                };
                let b2 = if use_fm2 {
                    Some(std::fs::read(fdir.join(format!("blk_{:02}.w2.{}.fm2e", blk.gguf_block, ch.w2)))?)
                } else {
                    None
                };
                let e1 = b1.as_deref().map(parse_fm2e_layer_blob).transpose()?;
                let e2 = b2.as_deref().map(parse_fm2e_layer_blob).transpose()?;
                for e in 0..n_exp {
                    let bkt = &buckets[e];
                    if bkt.is_empty() {
                        continue;
                    }
                    let m_e = bkt.len();
                    let mut x_e = vec![0.0f32; m_e * latent];
                    for (i, &(tm, _)) in bkt.iter().enumerate() {
                        x_e[i * latent..(i + 1) * latent]
                            .copy_from_slice(&lin[tm * latent..(tm + 1) * latent]);
                    }
                    let (r1, live, w1_f32, w2_f32) = if use_fm1 && use_fm2 {
                        let b1r = b1.as_ref().unwrap();
                        let b2r = b2.as_ref().unwrap();
                        let e1r = &e1.as_ref().unwrap()[e];
                        let e2r = &e2.as_ref().unwrap()[e];
                        let s1 = &b1r[e1r.byte_offset as usize..(e1r.byte_offset as usize + e1r.byte_len as usize)];
                        let s2 = &b2r[e2r.byte_offset as usize..(e2r.byte_offset as usize + e2r.byte_len as usize)];
                        let (r1, c1, w1) = dequantize_matrix_fitq2(s1)?;
                        let (r2, c2, w2) = dequantize_matrix_fitq2(s2)?;
                        assert_eq!(c1, latent);
                        assert_eq!(r2, latent);
                        assert_eq!(r1, c2);
                        (r1, e1r.live_dim as usize, w1, w2)
                    } else {
                        let (_, _, w1_st) = st.read_expert_mxfp4_f32(
                            &format!("{pfx}.experts.{e}.w1.weight"),
                            &format!("{pfx}.experts.{e}.w1.weight_scale"),
                            Mxfp4Order::InterleavedLoHi,
                        )?;
                        let (_, _, w2_st) = st.read_expert_mxfp4_f32(
                            &format!("{pfx}.experts.{e}.w2.weight"),
                            &format!("{pfx}.experts.{e}.w2.weight_scale"),
                            Mxfp4Order::InterleavedLoHi,
                        )?;
                        let (mask, w1_pr, w2_pr) =
                            prune_expert_w2_zero(&w1_st, &w2_st, orig_inter, latent)?;
                        let w1_use = if let (Some(b1r), Some(e1v)) = (&b1, &e1) {
                            let e1r = &e1v[e];
                            let s1 = &b1r[e1r.byte_offset as usize..(e1r.byte_offset as usize + e1r.byte_len as usize)];
                            dequantize_matrix_fitq2(s1)?.2
                        } else {
                            w1_pr
                        };
                        let w2_use = if let (Some(b2r), Some(e2v)) = (&b2, &e2) {
                            let e2r = &e2v[e];
                            let s2 = &b2r[e2r.byte_offset as usize..(e2r.byte_offset as usize + e2r.byte_len as usize)];
                            dequantize_matrix_fitq2(s2)?.2
                        } else {
                            w2_pr
                        };
                        (mask.padded_inter, mask.live_count, w1_use, w2_use)
                    };
                    let mut h_act = ops.mm_f32_t(&x_e, &w1_f32, m_e, r1, latent)?;
                    // Mask zero-padded tail neurons beyond `live_dim` strictly to 0.0
                    for i in 0..m_e {
                        let row = &mut h_act[i * r1..(i + 1) * r1];
                        for j in 0..live {
                            row[j] = clamped_relu2_f32(row[j], cs);
                        }
                        for j in live..r1 {
                            row[j] = 0.0;
                        }
                    }
                    let y_e = ops.mm_f32_t(&h_act, &w2_f32, m_e, latent, r1)?;
                    for (i, &(tm, wk)) in bkt.iter().enumerate() {
                        let src = &y_e[i * latent..(i + 1) * latent];
                        let dst = &mut lout[tm * latent..(tm + 1) * latent];
                        for c in 0..latent {
                            dst[c] += wk * src[c];
                        }
                    }
                }
            } else {
                for e in 0..n_exp {
                    let bkt = &buckets[e];
                    if bkt.is_empty() {
                        continue;
                    }
                    let m_e = bkt.len();
                    let mut x_e = vec![0.0f32; m_e * latent];
                    for (i, &(tm, _)) in bkt.iter().enumerate() {
                        x_e[i * latent..(i + 1) * latent]
                            .copy_from_slice(&lin[tm * latent..(tm + 1) * latent]);
                    }
                    let (_, _, w1_raw, s1_raw) = st.read_expert_mxfp4_raw(
                        &format!("{pfx}.experts.{e}.w1.weight"),
                        &format!("{pfx}.experts.{e}.w1.weight_scale"),
                    )?;
                    let (_, _, w2_raw, s2_raw) = st.read_expert_mxfp4_raw(
                        &format!("{pfx}.experts.{e}.w2.weight"),
                        &format!("{pfx}.experts.{e}.w2.weight_scale"),
                    )?;
                    let mut h_act = ops.mm_mxfp4_t(&x_e, &w1_raw, &s1_raw, m_e, orig_inter, latent)?;
                    for v in h_act.iter_mut() {
                        *v = clamped_relu2_f32(*v, cs);
                    }
                    let y_e = ops.mm_mxfp4_t(&h_act, &w2_raw, &s2_raw, m_e, latent, orig_inter)?;
                    for (i, &(tm, wk)) in bkt.iter().enumerate() {
                        let src = &y_e[i * latent..(i + 1) * latent];
                        let dst = &mut lout[tm * latent..(tm + 1) * latent];
                        for c in 0..latent {
                            dst[c] += wk * src[c];
                        }
                    }
                }
            }

            let (_, rnw) = st.read_f32(&format!("{pfx}.routed_expert_norm.weight"))?;
            let lnorm = rms_norm_rows_f32(&lout, &rnw, t_total, latent, params.norm_eps);
            let (_, mut lup_bf16) =
                read_bf16_raw(&mut st, &format!("{pfx}.routed_expert_up_proj.weight"))?;
            fake_quant_bf16_inplace(&mut lup_bf16, tq.dsa_lat);
            let rup = mm_bf16_chunked(&mut ops, &lnorm, &lup_bf16, t_total, d, latent)?;
            for (a_v, &b_v) in ffn_upd.iter_mut().zip(rup.iter()) {
                *a_v += b_v;
            }
            let (_, w_log) = st.read_f32(&format!("{pfx}.ffn_connection.writer.write_logit"))?;
            let (_, ret_log) = st.read_f32(&format!(
                "{pfx}.ffn_connection.writer.discount.retention_logit"
            ))?;
            let w_w: Vec<f32> = w_log.into_iter().map(|v| 2.0 * sigmoid_f32(v)).collect();
            let ret: Vec<f32> = ret_log
                .into_iter()
                .map(|v| 1.0 - 0.1 * (1.0 - sigmoid_f32(v)))
                .collect();
            wide_write_bf16_streams(&mut streams_bf16, &ffn_upd, t_total, s_cnt, d, &w_w, &ret);
        }
    }

    let (_, hr_log) = st.read_f32("wide_residual_readout.read_logit")?;
    let hr_w: Vec<f32> = hr_log.into_iter().map(sigmoid_f32).collect();
    let (_, onw) = st.read_f32("norm.weight")?;
    let final_h = wide_read_rms_bf16_streams(
        &streams_bf16,
        t_total,
        s_cnt,
        d,
        &hr_w,
        &onw,
        params.norm_eps,
    );

    if plan.is_none() {
        if let Some(p) = a.teacher_h_bin.parent().filter(|p| !p.as_os_str().is_empty()) {
            std::fs::create_dir_all(p)?;
        }
        let mut bw = BufWriter::new(File::create(&a.teacher_h_bin)?);
        for &v in &final_h {
            bw.write_all(&v.to_le_bytes())?;
        }
        bw.flush()?;
        let self_check = eval_full_vocab_kld_top1_ppl(
            &mut ops,
            &mut st,
            &params,
            &final_h,
            &final_h,
            &all_toks,
            &seq_offsets,
            WeightSimQuant::None,
        )?;
        let out = json!({
            "ok": true,
            "mode": "teacher_cache",
            "teacher_h_bin": a.teacher_h_bin.display().to_string(),
            "tokens": t_total,
            "self_check": self_check,
            "elapsed_secs": t0.elapsed().as_secs_f64(),
        });
        if let Some(oj) = &a.out_json {
            std::fs::write(oj, serde_json::to_string_pretty(&out)?)?;
        }
        return Ok(out);
    }

    let mut raw_t = Vec::new();
    File::open(&a.teacher_h_bin)
        .with_context(|| format!("open cached teacher_h {}", a.teacher_h_bin.display()))?
        .read_to_end(&mut raw_t)?;
    if raw_t.len() != final_h.len() * 4 {
        bail!(
            "teacher_h_bin size {} != expected {}",
            raw_t.len(),
            final_h.len() * 4
        );
    }
    let teacher_h: Vec<f32> = raw_t
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();

    let metrics = eval_full_vocab_kld_top1_ppl(
        &mut ops,
        &mut st,
        &params,
        &teacher_h,
        &final_h,
        &all_toks,
        &seq_offsets,
        tq.emb_out,
    )?;
    let out = json!({
        "ok": true,
        "mode": "student_witness",
        "plan_name": plan.as_ref().unwrap().name,
        "trunk_quant": a.trunk_quant,
        "metrics": metrics,
        "elapsed_secs": t0.elapsed().as_secs_f64(),
    });
    if let Some(oj) = &a.out_json {
        std::fs::write(oj, serde_json::to_string_pretty(&out)?)?;
    }
    Ok(out)
}
