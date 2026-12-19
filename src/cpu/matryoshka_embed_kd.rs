// SPDX-License-Identifier: Apache-2.0
//! Pure-Rust CPU reference module for Matryoshka multi-dimension embedding knowledge
//! distillation losses (InfoNCE + KL + pairwise Margin-MSE), symmetric row-wise INT8
//! quantization, 1-bit sign-projection Hamming prefiltering, NDCG@K parity gating, and
//! zero-pickle SHA-256-verified OPME01 binary weight packs.
//!
//! Zero external crates required. Compiles cleanly with:
//!   `rustc --edition 2021 --test -D warnings src/matryoshka_embed_kd.rs`
//!   `cargo test --lib`

#![forbid(unsafe_code)]

use std::collections::BTreeMap;
use std::fmt;

/// Canonical 8-byte little-endian magic header for zero-pickle OPME01 weight packs.
pub const OPME_MAGIC: &[u8; 8] = b"OPME01\0\0";

/// Fixed header length in bytes: 8 (magic) + 4 (dim) + 4 (vocab_count) + 32 (sha256).
pub const OPME_HEADER_BYTES: usize = 48;

/// Fixed-point quantization scale for token projection weights ([-3.96875, +3.96875]).
pub const OPME_WEIGHT_SCALE: f32 = 32.0;

/// Errors returned while serializing, deserializing, or verifying an OPME01 pack.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum OpmeError {
    InvalidDim(u32),
    TokenTooLong(usize),
    InvalidHeader,
    ChecksumMismatch,
    TruncatedPayload,
    InvalidUtf8,
    TrailingBytes(usize),
}

impl fmt::Display for OpmeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidDim(d) => write!(f, "invalid OPME01 dimension: {d}"),
            Self::TokenTooLong(n) => write!(f, "token UTF-8 length exceeds u16::MAX: {n}"),
            Self::InvalidHeader => write!(f, "invalid OPME01 magic or truncated header"),
            Self::ChecksumMismatch => write!(f, "OPME01 SHA-256 integrity verification failed"),
            Self::TruncatedPayload => write!(f, "truncated OPME01 token payload"),
            Self::InvalidUtf8 => write!(f, "invalid UTF-8 token in OPME01 payload"),
            Self::TrailingBytes(n) => write!(f, "unexpected trailing bytes in OPME01 payload: {n}"),
        }
    }
}

impl std::error::Error for OpmeError {}

/// Decoded and SHA-256-verified OPME01 weight pack.
#[derive(Debug, Clone, PartialEq)]
pub struct OpmePack {
    pub dim: u32,
    pub weights: BTreeMap<String, (u16, f32)>,
    pub sha256: [u8; 32],
}

/// Loss breakdown for Matryoshka multi-dimension knowledge distillation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KdLossBreakdown {
    pub infonce: f32,
    pub kl: f32,
    pub margin_mse: f32,
    pub total: f32,
}

/// FP32 vs symmetric row-wise INT8 retrieval parity report.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ParityReport {
    pub fp32_ndcg: f32,
    pub int8_ndcg: f32,
    pub parity_drop: f32,
    pub pass: bool,
}

/// L2-normalize the first `prefix_dim` components of `vec`.
pub fn l2_normalize_prefix(vec: &[f32], prefix_dim: usize) -> Vec<f32> {
    let d = prefix_dim.min(vec.len());
    let norm_sq: f64 = vec[..d].iter().map(|&x| (x as f64) * (x as f64)).sum();
    if norm_sq <= 0.0 || !norm_sq.is_finite() {
        return vec![0.0; d];
    }
    let inv = 1.0 / norm_sq.sqrt();
    vec[..d].iter().map(|&x| ((x as f64) * inv) as f32).collect()
}

/// Cosine similarity between the first `prefix_dim` dimensions of `a` and `b`.
pub fn cosine_fp32_prefix(a: &[f32], b: &[f32], prefix_dim: usize) -> f32 {
    let d = prefix_dim.min(a.len()).min(b.len());
    let mut dot = 0.0_f64;
    let mut na = 0.0_f64;
    let mut nb = 0.0_f64;
    for i in 0..d {
        let xa = a[i] as f64;
        let xb = b[i] as f64;
        dot += xa * xb;
        na += xa * xa;
        nb += xb * xb;
    }
    if na <= 0.0 || nb <= 0.0 {
        return 0.0;
    }
    (dot / (na * nb).sqrt()) as f32
}

fn log_softmax(logits: &[f32]) -> Vec<f32> {
    if logits.is_empty() {
        return Vec::new();
    }
    let max_v = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
    let sum_exp: f64 = logits.iter().map(|&x| ((x as f64) - max_v).exp()).sum();
    let log_denom = max_v + sum_exp.ln();
    logits.iter().map(|&x| ((x as f64) - log_denom) as f32).collect()
}

fn softmax(logits: &[f32]) -> Vec<f32> {
    if logits.is_empty() {
        return Vec::new();
    }
    let max_v = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
    let exps: Vec<f64> = logits.iter().map(|&x| ((x as f64) - max_v).exp()).collect();
    let denom: f64 = exps.iter().sum();
    exps.into_iter().map(|e| (e / denom) as f32).collect()
}

fn canonical_matryoshka_dims(full_dim: usize, matryoshka_dims: &[usize]) -> Vec<usize> {
    let mut dims: Vec<usize> = matryoshka_dims
        .iter()
        .copied()
        .filter(|&d| d >= 1 && d <= full_dim)
        .collect();
    if !dims.contains(&full_dim) && full_dim > 0 {
        dims.push(full_dim);
    }
    dims.sort_unstable();
    dims.dedup();
    dims
}

/// Multi-scale Matryoshka InfoNCE cross-entropy loss across configured prefix dimensions.
pub fn matryoshka_infonce_loss(
    queries: &[Vec<f32>],
    docs: &[Vec<f32>],
    targets: &[usize],
    matryoshka_dims: &[usize],
    temperature: f32,
) -> f32 {
    if queries.is_empty() || docs.is_empty() || queries.len() != targets.len() {
        return 0.0;
    }
    let full_dim = queries[0].len();
    let dims = canonical_matryoshka_dims(full_dim, matryoshka_dims);
    let mut total = 0.0_f64;

    for &d in &dims {
        let mut scale_loss = 0.0_f64;
        for (qi, q) in queries.iter().enumerate() {
            let logits: Vec<f32> = docs
                .iter()
                .map(|doc| cosine_fp32_prefix(q, doc, d) * temperature)
                .collect();
            let lsm = log_softmax(&logits);
            scale_loss += -(lsm[targets[qi]] as f64);
        }
        total += scale_loss / (queries.len() as f64);
    }
    (total / (dims.len() as f64)) as f32
}

/// Batch-mean KL divergence `KL(softmax(teacher * teacher_temp) || softmax(student_logits))`.
pub fn kl_divergence_loss(
    student_logits: &[Vec<f32>],
    teacher_scores: &[Vec<f32>],
    teacher_temp: f32,
) -> f32 {
    if student_logits.is_empty() || student_logits.len() != teacher_scores.len() {
        return 0.0;
    }
    let mut total = 0.0_f64;
    for (s_row, t_row) in student_logits.iter().zip(teacher_scores.iter()) {
        let log_q = log_softmax(s_row);
        let scaled_t: Vec<f32> = t_row.iter().map(|&v| v * teacher_temp).collect();
        let p = softmax(&scaled_t);
        let log_p = log_softmax(&scaled_t);
        let row_kl: f64 = p
            .iter()
            .zip(log_p.iter().zip(log_q.iter()))
            .map(|(&pi, (&lpi, &lqi))| (pi as f64) * ((lpi as f64) - (lqi as f64)))
            .sum();
        total += row_kl;
    }
    (total / (student_logits.len() as f64)) as f32
}

/// Multi-scale Matryoshka pairwise Margin-MSE distillation loss.
pub fn matryoshka_margin_mse_loss(
    queries: &[Vec<f32>],
    docs: &[Vec<f32>],
    teacher_scores: &[Vec<f32>],
    targets: &[usize],
    matryoshka_dims: &[usize],
) -> f32 {
    if queries.is_empty() || docs.is_empty() || queries.len() != targets.len() {
        return 0.0;
    }
    let full_dim = queries[0].len();
    let dims = canonical_matryoshka_dims(full_dim, matryoshka_dims);
    let mut total = 0.0_f64;

    for &d in &dims {
        let mut sq_err = 0.0_f64;
        let mut count = 0_usize;
        for (qi, q) in queries.iter().enumerate() {
            let tgt = targets[qi];
            let s_pos = cosine_fp32_prefix(q, &docs[tgt], d) as f64;
            let t_pos = teacher_scores[qi][tgt] as f64;
            for (di, doc) in docs.iter().enumerate() {
                let s_margin = s_pos - (cosine_fp32_prefix(q, doc, d) as f64);
                let t_margin = t_pos - (teacher_scores[qi][di] as f64);
                let diff = s_margin - t_margin;
                sq_err += diff * diff;
                count += 1;
            }
        }
        if count > 0 {
            total += sq_err / (count as f64);
        }
    }
    (total / (dims.len() as f64)) as f32
}

/// Combined Matryoshka InfoNCE + KL + Margin-MSE distillation loss.
#[allow(clippy::too_many_arguments)]
pub fn matryoshka_kd_loss(
    queries: &[Vec<f32>],
    docs: &[Vec<f32>],
    teacher_scores: &[Vec<f32>],
    targets: &[usize],
    matryoshka_dims: &[usize],
    temperature: f32,
    teacher_temp: f32,
    kl_weight: f32,
    margin_mse_weight: f32,
) -> KdLossBreakdown {
    let infonce = matryoshka_infonce_loss(queries, docs, targets, matryoshka_dims, temperature);
    let margin_mse = matryoshka_margin_mse_loss(queries, docs, teacher_scores, targets, matryoshka_dims);
    let full_dim = queries.first().map_or(0, Vec::len);
    let full_logits: Vec<Vec<f32>> = queries
        .iter()
        .map(|q| {
            docs.iter()
                .map(|doc| cosine_fp32_prefix(q, doc, full_dim) * temperature)
                .collect()
        })
        .collect();
    let kl = kl_divergence_loss(&full_logits, teacher_scores, teacher_temp);
    let total = infonce + kl_weight * kl + margin_mse_weight * margin_mse;
    KdLossBreakdown {
        infonce,
        kl,
        margin_mse,
        total,
    }
}

/// Exact analytical gradient of `matryoshka_infonce_loss` with respect to query embeddings.
pub fn matryoshka_infonce_grad_queries(
    queries: &[Vec<f32>],
    docs: &[Vec<f32>],
    targets: &[usize],
    matryoshka_dims: &[usize],
    temperature: f32,
) -> Vec<Vec<f32>> {
    let nq = queries.len();
    if nq == 0 || docs.is_empty() {
        return Vec::new();
    }
    let full_dim = queries[0].len();
    let dims = canonical_matryoshka_dims(full_dim, matryoshka_dims);
    let scale_factor = 1.0_f64 / ((nq * dims.len()) as f64);
    let mut grads = vec![vec![0.0_f32; full_dim]; nq];

    for &d in &dims {
        let doc_norms: Vec<Vec<f32>> = docs.iter().map(|doc| l2_normalize_prefix(doc, d)).collect();
        for (qi, q) in queries.iter().enumerate() {
            let norm_sq: f64 = q[..d].iter().map(|&x| (x as f64) * (x as f64)).sum();
            if norm_sq <= 1e-18 {
                continue;
            }
            let norm = norm_sq.sqrt();
            let q_hat: Vec<f64> = q[..d].iter().map(|&x| (x as f64) / norm).collect();

            let logits: Vec<f32> = doc_norms
                .iter()
                .map(|dn| {
                    let dot: f64 = q_hat
                        .iter()
                        .zip(dn.iter())
                        .map(|(&a, &b)| a * (b as f64))
                        .sum();
                    (dot as f32) * temperature
                })
                .collect();
            let probs = softmax(&logits);

            // dL/dq_hat = scale_factor * temperature * sum_j (probs[j] - 1_{j == target}) * d_hat[j]
            let mut g_hat = vec![0.0_f64; d];
            for (di, dn) in doc_norms.iter().enumerate() {
                let coeff = ((probs[di] as f64) - if di == targets[qi] { 1.0 } else { 0.0 })
                    * (temperature as f64)
                    * scale_factor;
                for k in 0..d {
                    g_hat[k] += coeff * (dn[k] as f64);
                }
            }

            // Jacobian of unit-L2 normalization: (I - q_hat q_hat^T) / ||q||
            let proj: f64 = g_hat.iter().zip(q_hat.iter()).map(|(&g, &u)| g * u).sum();
            for k in 0..d {
                grads[qi][k] += ((g_hat[k] - q_hat[k] * proj) / norm) as f32;
            }
        }
    }
    grads
}

/// Symmetric row-wise INT8 embedding quantization onto `[-127, 127]`.
pub fn quantize_row_i8(vec: &[f32]) -> (Vec<i8>, f32) {
    if vec.is_empty() {
        return (Vec::new(), 0.0);
    }
    let max_abs = vec
        .iter()
        .copied()
        .map(f32::abs)
        .fold(0.0_f32, f32::max);
    if max_abs <= 0.0 || !max_abs.is_finite() {
        return (vec![0_i8; vec.len()], 0.0);
    }
    let scale = max_abs / 127.0;
    let inv = 127.0 / max_abs;
    let quantized = vec
        .iter()
        .map(|&x| (x * inv).round().clamp(-127.0, 127.0) as i8)
        .collect();
    (quantized, scale)
}

/// Dequantize a symmetric row-wise INT8 vector back to FP32 values.
pub fn dequantize_row_i8(q_vec: &[i8], scale: f32) -> Vec<f32> {
    q_vec.iter().map(|&q| (q as f32) * scale).collect()
}

/// Exact integer inner product over equal-length INT8 vectors.
pub fn dot_i8(a: &[i8], b: &[i8]) -> i32 {
    assert_eq!(a.len(), b.len(), "dot_i8 requires equal-length vectors");
    a.iter()
        .zip(b.iter())
        .map(|(&x, &y)| (x as i32) * (y as i32))
        .sum()
}

/// Exact cosine similarity over equal-length INT8 vectors.
pub fn cosine_i8(a: &[i8], b: &[i8]) -> f32 {
    assert_eq!(a.len(), b.len(), "cosine_i8 requires equal-length vectors");
    let mut dot = 0_i64;
    let mut na = 0_i64;
    let mut nb = 0_i64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let xi = x as i64;
        let yi = y as i64;
        dot += xi * yi;
        na += xi * xi;
        nb += yi * yi;
    }
    if na == 0 || nb == 0 {
        return 0.0;
    }
    ((dot as f64) / ((na as f64) * (nb as f64)).sqrt()) as f32
}

/// Pack 1-bit sign projections (`v >= 0.0 -> 1`, `v < 0.0 -> 0`) into 64-bit words.
pub fn quantize_1bit_u64(vec: &[f32]) -> Vec<u64> {
    let n_words = vec.len().div_ceil(64);
    let mut words = vec![0_u64; n_words];
    for (i, &v) in vec.iter().enumerate() {
        if v >= 0.0 {
            words[i / 64] |= 1_u64 << (i % 64);
        }
    }
    words
}

/// Bitwise Hamming distance across equal-length packed 64-bit sign-bit slices.
pub fn hamming_u64(a: &[u64], b: &[u64]) -> u32 {
    assert_eq!(a.len(), b.len(), "hamming_u64 requires equal word counts");
    a.iter().zip(b.iter()).map(|(&x, &y)| (x ^ y).count_ones()).sum()
}

/// Single-target NDCG@K score for retrieval ranking verification.
pub fn ndcg_at_k(ranked_indices: &[usize], target_idx: usize, k: usize) -> f32 {
    for (pos, &idx) in ranked_indices.iter().take(k).enumerate() {
        if idx == target_idx {
            return (1.0_f64 / ((pos + 2) as f64).log2()) as f32;
        }
    }
    0.0
}

/// Evaluate FP32 vs symmetric row-wise INT8 NDCG@K parity gate.
pub fn evaluate_int8_parity(
    queries: &[Vec<f32>],
    docs: &[Vec<f32>],
    targets: &[usize],
    k: usize,
    max_drop: f32,
) -> ParityReport {
    assert!(!queries.is_empty() && !docs.is_empty() && queries.len() == targets.len());
    let full_dim = queries[0].len();
    let q_i8: Vec<Vec<i8>> = queries.iter().map(|q| quantize_row_i8(q).0).collect();
    let d_i8: Vec<Vec<i8>> = docs.iter().map(|d| quantize_row_i8(d).0).collect();

    let mut fp_sum = 0.0_f64;
    let mut i8_sum = 0.0_f64;
    for (qi, &tgt) in targets.iter().enumerate() {
        let mut fp_rank: Vec<usize> = (0..docs.len()).collect();
        fp_rank.sort_by(|&a, &b| {
            let sa = cosine_fp32_prefix(&queries[qi], &docs[a], full_dim);
            let sb = cosine_fp32_prefix(&queries[qi], &docs[b], full_dim);
            sb.total_cmp(&sa)
        });
        let mut i8_rank: Vec<usize> = (0..docs.len()).collect();
        i8_rank.sort_by(|&a, &b| {
            let sa = cosine_i8(&q_i8[qi], &d_i8[a]);
            let sb = cosine_i8(&q_i8[qi], &d_i8[b]);
            sb.total_cmp(&sa)
        });
        fp_sum += ndcg_at_k(&fp_rank, tgt, k) as f64;
        i8_sum += ndcg_at_k(&i8_rank, tgt, k) as f64;
    }

    let n = queries.len() as f64;
    let fp32_ndcg = (fp_sum / n) as f32;
    let int8_ndcg = (i8_sum / n) as f32;
    let parity_drop = (fp32_ndcg - int8_ndcg).abs();
    ParityReport {
        fp32_ndcg,
        int8_ndcg,
        parity_drop,
        pass: parity_drop <= max_drop,
    }
}

/// Pure-Rust RFC 6234 SHA-256 implementation (zero external crates).
pub fn sha256(data: &[u8]) -> [u8; 32] {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
        0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
        0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
        0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
        0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
        0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
        0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
    ];
    let mut h: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
        0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
    ];

    let bit_len = (data.len() as u64).wrapping_mul(8);
    let mut msg = Vec::with_capacity(data.len() + 72);
    msg.extend_from_slice(data);
    msg.push(0x80);
    while (msg.len() % 64) != 56 {
        msg.push(0);
    }
    msg.extend_from_slice(&bit_len.to_be_bytes());

    for chunk in msg.chunks_exact(64) {
        let mut w = [0_u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([
                chunk[4 * i],
                chunk[4 * i + 1],
                chunk[4 * i + 2],
                chunk[4 * i + 3],
            ]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }

        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = h;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let temp1 = hh
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = s0.wrapping_add(maj);

            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(temp1);
            d = c;
            c = b;
            b = a;
            a = temp1.wrapping_add(temp2);
        }
        h[0] = h[0].wrapping_add(a);
        h[1] = h[1].wrapping_add(b);
        h[2] = h[2].wrapping_add(c);
        h[3] = h[3].wrapping_add(d);
        h[4] = h[4].wrapping_add(e);
        h[5] = h[5].wrapping_add(f);
        h[6] = h[6].wrapping_add(g);
        h[7] = h[7].wrapping_add(hh);
    }

    let mut out = [0_u8; 32];
    for (i, word) in h.iter().enumerate() {
        out[4 * i..4 * i + 4].copy_from_slice(&word.to_be_bytes());
    }
    out
}

/// Format a 32-byte SHA-256 digest as lowercase hexadecimal.
pub fn hex_encode(bytes: &[u8; 32]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut s = String::with_capacity(64);
    for &b in bytes {
        s.push(HEX[(b >> 4) as usize] as char);
        s.push(HEX[(b & 0x0f) as usize] as char);
    }
    s
}

/// Serialize a sorted token->(bucket, weight) table to zero-pickle OPME01 binary bytes.
pub fn serialize_opme01(
    dim: u32,
    weights: &BTreeMap<String, (u16, f32)>,
) -> Result<(Vec<u8>, [u8; 32]), OpmeError> {
    if dim == 0 || dim > u16::MAX as u32 {
        return Err(OpmeError::InvalidDim(dim));
    }
    let mut payload = Vec::new();
    for (tok, &(bucket, weight)) in weights {
        let tb = tok.as_bytes();
        if tb.len() > u16::MAX as usize {
            return Err(OpmeError::TokenTooLong(tb.len()));
        }
        let q = (weight * OPME_WEIGHT_SCALE).round().clamp(-127.0, 127.0) as i8;
        let mod_bucket = ((bucket as u32) % dim) as u16;
        payload.extend_from_slice(&(tb.len() as u16).to_le_bytes());
        payload.extend_from_slice(tb);
        payload.extend_from_slice(&mod_bucket.to_le_bytes());
        payload.push(q as u8);
    }
    let digest = sha256(&payload);
    let mut raw = Vec::with_capacity(OPME_HEADER_BYTES + payload.len());
    raw.extend_from_slice(OPME_MAGIC);
    raw.extend_from_slice(&dim.to_le_bytes());
    raw.extend_from_slice(&(weights.len() as u32).to_le_bytes());
    raw.extend_from_slice(&digest);
    raw.extend_from_slice(&payload);
    Ok((raw, digest))
}

/// Verify SHA-256 integrity and decode an OPME01 binary weight pack.
pub fn deserialize_opme01(raw: &[u8]) -> Result<OpmePack, OpmeError> {
    if raw.len() < OPME_HEADER_BYTES || &raw[..8] != OPME_MAGIC {
        return Err(OpmeError::InvalidHeader);
    }
    let dim = u32::from_le_bytes([raw[8], raw[9], raw[10], raw[11]]);
    if dim == 0 {
        return Err(OpmeError::InvalidDim(dim));
    }
    let vocab_count = u32::from_le_bytes([raw[12], raw[13], raw[14], raw[15]]) as usize;
    let mut expected_sha = [0_u8; 32];
    expected_sha.copy_from_slice(&raw[16..48]);
    let payload = &raw[48..];
    let actual_sha = sha256(payload);
    if actual_sha != expected_sha {
        return Err(OpmeError::ChecksumMismatch);
    }

    let mut offset = 0_usize;
    let mut weights = BTreeMap::new();
    for _ in 0..vocab_count {
        if offset + 2 > payload.len() {
            return Err(OpmeError::TruncatedPayload);
        }
        let tlen = u16::from_le_bytes([payload[offset], payload[offset + 1]]) as usize;
        offset += 2;
        if offset + tlen + 3 > payload.len() {
            return Err(OpmeError::TruncatedPayload);
        }
        let tok = std::str::from_utf8(&payload[offset..offset + tlen])
            .map_err(|_| OpmeError::InvalidUtf8)?
            .to_owned();
        offset += tlen;
        let bucket = u16::from_le_bytes([payload[offset], payload[offset + 1]]);
        let w_q = payload[offset + 2] as i8;
        offset += 3;
        let mod_bucket = ((bucket as u32) % dim) as u16;
        weights.insert(tok, (mod_bucket, (w_q as f32) / OPME_WEIGHT_SCALE));
    }
    if offset != payload.len() {
        return Err(OpmeError::TrailingBytes(payload.len() - offset));
    }
    Ok(OpmePack {
        dim,
        weights,
        sha256: actual_sha,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_sha256_nist_vectors() {
        assert_eq!(
            hex_encode(&sha256(b"")),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            hex_encode(&sha256(b"abc")),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
    }

    #[test]
    fn test_opme01_roundtrip_and_tamper_rejection() {
        let mut weights = BTreeMap::new();
        weights.insert("alpha".to_owned(), (1_u16, 1.0_f32));
        weights.insert("beta".to_owned(), (2_u16, -0.5_f32));

        let (raw, sha) = serialize_opme01(64, &weights).expect("serialize should succeed");
        assert_eq!(raw.len(), 67);
        assert_eq!(
            hex_encode(&sha),
            "8954d4a97f14430e13cb68aa0301feae1e9bc79e6f7763b5fda11eba234f58a2"
        );
        assert_eq!(&raw[..8], OPME_MAGIC);

        let pack = deserialize_opme01(&raw).expect("deserialize should succeed");
        assert_eq!(pack.dim, 64);
        assert_eq!(pack.sha256, sha);
        assert_eq!(pack.weights.get("alpha"), Some(&(1_u16, 1.0_f32)));
        assert_eq!(pack.weights.get("beta"), Some(&(2_u16, -0.5_f32)));

        // Single-bit payload flip -> ChecksumMismatch
        let mut bad = raw.clone();
        let last = bad.len() - 1;
        bad[last] ^= 0x01;
        assert_eq!(deserialize_opme01(&bad), Err(OpmeError::ChecksumMismatch));

        // Bad magic -> InvalidHeader
        let mut bad_magic = raw.clone();
        bad_magic[0] = b'X';
        assert_eq!(deserialize_opme01(&bad_magic), Err(OpmeError::InvalidHeader));
    }

    #[test]
    fn test_int8_quantize_dequantize_and_1bit_hamming() {
        let v1: Vec<f32> = (0..128).map(|i| ((i as f32) * 0.37).sin()).collect();
        let v2: Vec<f32> = (0..128)
            .map(|i| ((i as f32) * 0.37).sin() + 0.04 * (i as f32).cos())
            .collect();
        let v_opp: Vec<f32> = v1.iter().map(|&x| -x).collect();

        let (q1, s1) = quantize_row_i8(&v1);
        let (q2, _) = quantize_row_i8(&v2);
        let (q_opp, _) = quantize_row_i8(&v_opp);

        let recon = dequantize_row_i8(&q1, s1);
        for (&orig, &rec) in v1.iter().zip(recon.iter()) {
            assert!((orig - rec).abs() <= s1 * 0.55);
        }

        assert!((cosine_i8(&q1, &q1) - 1.0).abs() < 1e-6);
        assert!(cosine_i8(&q1, &q2) > 0.99);
        assert!(cosine_i8(&q1, &q_opp) < -0.99);
        assert_eq!(dot_i8(&q1, &q_opp), -dot_i8(&q1, &q1));

        let b1 = quantize_1bit_u64(&v1);
        let b2 = quantize_1bit_u64(&v2);
        let b_opp = quantize_1bit_u64(&v_opp);
        assert_eq!(hamming_u64(&b1, &b1), 0);
        assert!(hamming_u64(&b1, &b2) < hamming_u64(&b1, &b_opp));

        // Zero-vector edge case
        let (qz, sz) = quantize_row_i8(&[0.0; 16]);
        assert_eq!(qz, vec![0_i8; 16]);
        assert_eq!(sz, 0.0);
        assert_eq!(cosine_i8(&qz, &qz), 0.0);
    }

    #[test]
    fn test_matryoshka_infonce_finite_difference_gradient_parity() {
        let mut queries = vec![
            vec![0.4, -0.2, 0.7, 0.1, -0.5, 0.3, 0.2, -0.6],
            vec![-0.3, 0.8, 0.1, -0.4, 0.6, -0.2, 0.5, 0.3],
        ];
        let docs = vec![
            vec![0.5, -0.1, 0.6, 0.2, -0.4, 0.2, 0.3, -0.5],
            vec![-0.4, 0.7, 0.2, -0.3, 0.5, -0.1, 0.4, 0.4],
            vec![0.1, 0.1, -0.8, 0.5, 0.2, 0.7, -0.2, 0.1],
        ];
        let targets = vec![0_usize, 1_usize];
        let dims = [4_usize, 8_usize];
        let temp = 6.0_f32;

        let grads = matryoshka_infonce_grad_queries(&queries, &docs, &targets, &dims, temp);
        let eps = 1e-3_f32;
        for qi in 0..queries.len() {
            for k in 0..queries[qi].len() {
                let orig = queries[qi][k];
                queries[qi][k] = orig + eps;
                let lp = matryoshka_infonce_loss(&queries, &docs, &targets, &dims, temp);
                queries[qi][k] = orig - eps;
                let lm = matryoshka_infonce_loss(&queries, &docs, &targets, &dims, temp);
                queries[qi][k] = orig;
                let num_g = (lp - lm) / (2.0 * eps);
                assert!(
                    (grads[qi][k] - num_g).abs() < 2e-3,
                    "grad mismatch at [{qi}][{k}]: analytic={} numeric={}",
                    grads[qi][k],
                    num_g
                );
            }
        }
    }

    #[test]
    fn test_matryoshka_kd_gradient_descent_reduces_loss() {
        let mut queries = vec![
            vec![0.1, 0.9, -0.2, 0.3, 0.4, -0.5, 0.2, 0.1],
            vec![0.8, -0.1, 0.5, -0.2, -0.3, 0.6, -0.1, 0.4],
        ];
        let docs = vec![
            vec![0.9, 0.1, 0.2, -0.1, 0.8, 0.2, -0.2, 0.3],
            vec![-0.2, 0.8, 0.6, 0.3, -0.5, 0.7, 0.4, -0.1],
        ];
        let teacher_scores = vec![vec![0.95, 0.10], vec![0.12, 0.94]];
        let targets = vec![0_usize, 1_usize];
        let dims = [4_usize, 8_usize];

        let before = matryoshka_kd_loss(
            &queries,
            &docs,
            &teacher_scores,
            &targets,
            &dims,
            8.0,
            4.0,
            0.6,
            0.35,
        );
        for _ in 0..25 {
            let grads = matryoshka_infonce_grad_queries(&queries, &docs, &targets, &dims, 8.0);
            for (q, g) in queries.iter_mut().zip(grads.iter()) {
                for (x, &gx) in q.iter_mut().zip(g.iter()) {
                    *x -= 0.15 * gx;
                }
            }
        }
        let after = matryoshka_kd_loss(
            &queries,
            &docs,
            &teacher_scores,
            &targets,
            &dims,
            8.0,
            4.0,
            0.6,
            0.35,
        );
        assert!(
            after.infonce < before.infonce * 0.25,
            "expected InfoNCE drop: before={} after={}",
            before.infonce,
            after.infonce
        );
        assert!(after.total < before.total);
    }

    #[test]
    fn test_fp32_vs_int8_ndcg_parity_gate() {
        let docs: Vec<Vec<f32>> = (0..8)
            .map(|i| (0..16).map(|j| if i == j { 1.0 } else { 0.05 }).collect())
            .collect();
        let queries: Vec<Vec<f32>> = (0..8)
            .map(|i| (0..16).map(|j| if i == j { 0.92 } else { 0.03 }).collect())
            .collect();
        let targets: Vec<usize> = (0..8).collect();
        let report = evaluate_int8_parity(&queries, &docs, &targets, 10, 0.015);
        assert!((report.fp32_ndcg - 1.0).abs() < 1e-6);
        assert!((report.int8_ndcg - 1.0).abs() < 1e-6);
        assert_eq!(report.parity_drop, 0.0);
        assert!(report.pass);
    }
}
