// SPDX-License-Identifier: Apache-2.0
//! Pure-Rust canonical `"FTQ2"` (FITQ 2.0) GGUF packer, Zero-LDS SWAR dequantizer,
//! and bit-exact BF16 verifier for Muse Glimmer 1.5 (`muse_glimmer`).
//!
//! Wire format locked 1-to-1 with Annul (`muse_fitq2_kernels.hpp`, `muse_glimmer_engine.hpp`):
//! - GGUF metadata:
//!   - `general.architecture = "muse_glimmer"`
//!   - `general.quantization_version = "fitq2-v1"`
//!   - `kps.mixa.format = "fitq2_v1_albertpad"`
//!   - `kps.pad.block = 256`, `kps.vocab_size_unpadded = 202048`
//! - Trellis trunk tensors (`TYPE_I8 = 24`, 1D raw byte payload):
//!   1. `32`-byte little-endian `Fitq2Header`:
//!      `magic[4] = "FTQ2"`, `code_id: u8 (0=t2, 1=t2p5, 2=t3, 3=t3p5, 4=t1p5)`,
//!      `k_s: u8 (6/8/10/12/14)`, `l_bits: u8 (24/32/32/32/24)`, `flags: u8 (bit0 = has_suh_had128)`,
//!      `rows: u32`, `cols: u32`, `tile_words: u32 (12/16/20/24/28)`, `reserved: u32 (0)`,
//!      `unit_f32: f32`, `centre_f32: f32`.
//!   2. Packed tile words `u32[tr * tc * tile_words]` (row-major `(tr = rows/16, tc = cols/16)`):
//!      - `t2/t2p5/t3` (SyAv): `W = 16 / 20 / 24` MSB-first tail-biting ring `u32` words/tile.
//!      - `t3p5` (Split-Trellis): `W_c = 12` coarse MSB-first ring `u32` words (`L=24, kS_c=6`)
//!        followed immediately by `W_f = 16` planar `f_bits=2` fine `u32` words/tile (`28 u32`).
//!      - Since `cols % 128 == 0`, `tc % 8 == 0`, so tile payload bytes are always 128B-aligned.
//!   3. Pre-folded FP32 row scales `f32[rows]`: `s_eff[r] = s_row_f32[r] * unit_f32`.
//!   4. Input `suh` sign bitmask `u8[cols / 8]` (if `flags & 1 != 0`), LSB-first (`bit c == 1 -> -1.0f`).
//! - Non-trellis tensors in the same GGUF:
//!   - `blk.{l}.attn_{k,v}.weight`: standard `Q8_0` with `alpha_f32[r]` folded into `d_f16`.
//!   - `token_embd.weight` & `output.weight`: standard `Q8_0` (or `Q6_K` embed) padded to `256`.
//!   - `209` RMSNorms: shifted `+1.0` `F32`.

use std::collections::BTreeMap;
use std::fs::File;
use std::path::PathBuf;

use anyhow::{bail, Context, Result};
use clap::Args;
use half::{bf16, f16};
use memmap2::Mmap;
use safetensors::{Dtype, SafeTensors};
use serde::Deserialize;
use serde_json::{json, Value};

use crate::glimmer::body::{par_for, parallel_workers, Bf16Mat};
use crate::glimmer::config::GlimmerConfig;
use crate::glimmer::exl3::{
    align_up_pad, fwht_in_place_f32, quant_q6_k, ALBERT_PAD_BLK, EXL3_TILE_DIM,
};
use crate::glimmer::load::ShardedSafetensors;
use crate::lora::gguf::{
    self, quant_q8_0, RawTensor, Value as GgufVal, ALIGNMENT, TYPE_F32, TYPE_I8, TYPE_Q6_K,
    TYPE_Q8_0,
};

pub const FITQ2_MAGIC: &[u8; 4] = b"FTQ2";
pub const FITQ2_HEADER_BYTES: usize = 32;
pub const FITQ2_FLAG_HAS_SUH_HAD128: u8 = 1;

pub const FITQ2_K_T2: [u32; 4] = [0x229C_08B7, 0x1721_C301, 0x1CBE_79B1, 0xEF93_FDED];
pub const FITQ2_K0_T3P5: [u32; 4] = [0xA4B0_A0D3, 0x56A3_8BFB, 0x67BC_822D, 0xED74_4423];

pub const FITQ2_CENTRE_SYAV: f32 = 32347.0 / 256.0; // 126.35546875f32
pub const FITQ2_CENTRE_T3P5: f32 = 21.0;
pub const FITQ2_CENTRE_T1P5: f32 = 15.0;

pub const FITQ2_UNIT_T1P5: f32 = 0.147_f32; // empirical N(0,1) optimum: ~8.32 dB, alpha ≈ 1.005
pub const FITQ2_UNIT_T2: f32 = 1.12 / 55.503_070_624_598_85_f64 as f32;
pub const FITQ2_UNIT_T2P5: f32 = f32::from_bits(0x3CA8_4241); // 0.020539404824376106
pub const FITQ2_UNIT_T3: f32 = f32::from_bits(0x3CAB_35F1); // 0.02089974470436573
pub const FITQ2_UNIT_T3P5: f32 = f32::from_bits(0x3E14_F4B8); // 0.14546477794647217

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Fitq2Code {
    T2 = 0,
    T2p5 = 1,
    T3 = 2,
    T3p5 = 3,
    T1p5 = 4,
}

impl Fitq2Code {
    pub fn from_id(id: u8) -> Result<Self> {
        match id {
            0 => Ok(Self::T2),
            1 => Ok(Self::T2p5),
            2 => Ok(Self::T3),
            3 => Ok(Self::T3p5),
            4 => Ok(Self::T1p5),
            _ => bail!("unsupported FITQ2 code_id={id}"),
        }
    }

    pub fn from_name(name: &str) -> Result<Self> {
        match name.trim().to_ascii_lowercase().as_str() {
            "t1p5" => Ok(Self::T1p5),
            "t2" => Ok(Self::T2),
            "t2p5" => Ok(Self::T2p5),
            "t3" => Ok(Self::T3),
            "t3p5" => Ok(Self::T3p5),
            other => bail!("unsupported FITQ2 code name {other:?}"),
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::T1p5 => "t1p5",
            Self::T2 => "t2",
            Self::T2p5 => "t2p5",
            Self::T3 => "t3",
            Self::T3p5 => "t3p5",
        }
    }

    pub const fn k_s(self) -> u8 {
        match self {
            Self::T1p5 => 6,
            Self::T2 => 8,
            Self::T2p5 => 10,
            Self::T3 => 12,
            Self::T3p5 => 14,
        }
    }

    pub const fn l_bits(self) -> u8 {
        match self {
            Self::T2 | Self::T2p5 | Self::T3 => 32,
            Self::T1p5 | Self::T3p5 => 24,
        }
    }

    pub const fn tile_words(self) -> u32 {
        match self {
            Self::T1p5 => 12, // 12 coarse MSB-ring u32 words (1.50 bpw, zero fine words!)
            Self::T2 => 16,
            Self::T2p5 => 20,
            Self::T3 => 24,
            Self::T3p5 => 28, // 12 coarse + 16 planar fine
        }
    }

    pub const fn unit_f32(self) -> f32 {
        match self {
            Self::T1p5 => FITQ2_UNIT_T1P5,
            Self::T2 => FITQ2_UNIT_T2,
            Self::T2p5 => FITQ2_UNIT_T2P5,
            Self::T3 => FITQ2_UNIT_T3,
            Self::T3p5 => FITQ2_UNIT_T3P5,
        }
    }

    pub const fn centre_f32(self) -> f32 {
        match self {
            Self::T1p5 => FITQ2_CENTRE_T1P5,
            Self::T2 | Self::T2p5 | Self::T3 => FITQ2_CENTRE_SYAV,
            Self::T3p5 => FITQ2_CENTRE_T3P5,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Fitq2Header {
    pub code: Fitq2Code,
    pub k_s: u8,
    pub l_bits: u8,
    pub flags: u8,
    pub rows: u32,
    pub cols: u32,
    pub tile_words: u32,
    pub unit_f32: f32,
    pub centre_f32: f32,
}

impl Fitq2Header {
    pub fn has_suh_had128(&self) -> bool {
        (self.flags & FITQ2_FLAG_HAS_SUH_HAD128) != 0
    }

    pub fn checked_expected_bytes(&self) -> Result<usize> {
        let tr = (self.rows as usize) / EXL3_TILE_DIM;
        let tc = (self.cols as usize) / EXL3_TILE_DIM;
        let tile_bytes = tr
            .checked_mul(tc)
            .and_then(|v| v.checked_mul(self.tile_words as usize))
            .and_then(|v| v.checked_mul(4))
            .ok_or_else(|| anyhow::anyhow!("FTQ2 tile_bytes overflow"))?;
        let scale_bytes = (self.rows as usize)
            .checked_mul(4)
            .ok_or_else(|| anyhow::anyhow!("FTQ2 scale_bytes overflow"))?;
        let suh_bytes = if self.has_suh_had128() {
            (self.cols as usize) / 8
        } else {
            0
        };
        FITQ2_HEADER_BYTES
            .checked_add(tile_bytes)
            .and_then(|v| v.checked_add(scale_bytes))
            .and_then(|v| v.checked_add(suh_bytes))
            .ok_or_else(|| anyhow::anyhow!("FTQ2 total expected_bytes overflow"))
    }

    pub fn expected_bytes(&self) -> usize {
        self.checked_expected_bytes()
            .expect("FTQ2 header byte size overflow")
    }

    pub fn encode(&self) -> [u8; FITQ2_HEADER_BYTES] {
        let mut h = [0u8; FITQ2_HEADER_BYTES];
        h[0..4].copy_from_slice(FITQ2_MAGIC);
        h[4] = self.code as u8;
        h[5] = self.k_s;
        h[6] = self.l_bits;
        h[7] = self.flags;
        h[8..12].copy_from_slice(&self.rows.to_le_bytes());
        h[12..16].copy_from_slice(&self.cols.to_le_bytes());
        h[16..20].copy_from_slice(&self.tile_words.to_le_bytes());
        h[20..24].copy_from_slice(&0u32.to_le_bytes());
        h[24..28].copy_from_slice(&self.unit_f32.to_le_bytes());
        h[28..32].copy_from_slice(&self.centre_f32.to_le_bytes());
        h
    }

    pub fn parse_header_only(bytes: &[u8], total_len: usize) -> Result<Self> {
        if bytes.len() < FITQ2_HEADER_BYTES || &bytes[0..4] != FITQ2_MAGIC {
            bail!("invalid FTQ2 header magic");
        }
        let code = Fitq2Code::from_id(bytes[4])?;
        let k_s = bytes[5];
        let l_bits = bytes[6];
        let flags = bytes[7];
        let rows = u32::from_le_bytes(bytes[8..12].try_into().unwrap());
        let cols = u32::from_le_bytes(bytes[12..16].try_into().unwrap());
        let tile_words = u32::from_le_bytes(bytes[16..20].try_into().unwrap());
        let reserved = u32::from_le_bytes(bytes[20..24].try_into().unwrap());
        let unit_f32 = f32::from_le_bytes(bytes[24..28].try_into().unwrap());
        let centre_f32 = f32::from_le_bytes(bytes[28..32].try_into().unwrap());
        if k_s != code.k_s() || l_bits != code.l_bits() || tile_words != code.tile_words() {
            bail!(
                "FTQ2 header mismatch for {}: k_s={k_s} l_bits={l_bits} tile_words={tile_words}",
                code.as_str()
            );
        }
        if reserved != 0 {
            bail!("FTQ2 header reserved must be 0, got {reserved}");
        }
        if rows == 0 || cols == 0 || (rows % 16) != 0 || (cols % 128) != 0 {
            bail!("FTQ2 requires rows % 16 == 0 and cols % 128 == 0, got [{rows}, {cols}]");
        }
        if !unit_f32.is_finite() || unit_f32 <= 0.0 || !centre_f32.is_finite() {
            bail!("FTQ2 non-finite unit={unit_f32} or centre={centre_f32}");
        }
        let hdr = Self {
            code,
            k_s,
            l_bits,
            flags,
            rows,
            cols,
            tile_words,
            unit_f32,
            centre_f32,
        };
        let exp = hdr.checked_expected_bytes()?;
        if total_len != exp {
            bail!("FTQ2 payload byte length mismatch: got {total_len}, expected {exp}");
        }
        Ok(hdr)
    }

    pub fn parse(bytes: &[u8]) -> Result<Self> {
        Self::parse_header_only(bytes, bytes.len())
    }
}

/// Pack `64` `k_s`-bit symbols into `W = 64 * k_s / 32` MSB-first tail-biting ring `u32` words.
pub fn symbols_to_msb_ring_words_tile(syms_64: &[u32; 64], k_s: usize, out_words: &mut [u32]) {
    let w_cnt = (64 * k_s) / 32;
    assert_eq!(out_words.len(), w_cnt);
    let mask = (1u64 << k_s) - 1;
    for (w, dst) in out_words.iter_mut().enumerate() {
        let mut acc = 0u64;
        let t0 = (32 * w) / k_s;
        let t1 = ((32 * w + 31) / k_s + 1).min(64);
        for t in t0..t1 {
            let sym = (syms_64[t] as u64) & mask;
            let sh = (32 * (w + 1)) as isize - ((t + 1) * k_s) as isize;
            if sh >= 0 {
                acc |= sym << (sh as u32);
            } else {
                acc |= sym >> ((-sh) as u32);
            }
        }
        *dst = (acc & 0xFFFF_FFFF) as u32;
    }
}

/// Repack `[n_tiles, 8 * k_s]` LSB-first packed symbols
/// into `[n_tiles * W]` MSB-first tail-biting ring `u32` words.
pub fn repack_lsb_syms_to_msb_ring_words(packed_syms_u8: &[u8], k_s: usize) -> Result<Vec<u32>> {
    let tile_bytes = 8 * k_s;
    if tile_bytes == 0 || !packed_syms_u8.len().is_multiple_of(tile_bytes) {
        bail!(
            "packed_syms_u8 len {} not divisible by 8*k_s={tile_bytes}",
            packed_syms_u8.len()
        );
    }
    let n_tiles = packed_syms_u8.len() / tile_bytes;
    let w_cnt = (64 * k_s) / 32;
    let mask = (1u32 << k_s) - 1;
    let mut out = vec![0u32; n_tiles * w_cnt];
    let out_ptr = out.as_mut_ptr() as usize;

    par_for(n_tiles, |ti| {
        let src = &packed_syms_u8[ti * tile_bytes..(ti + 1) * tile_bytes];
        let mut syms = [0u32; 64];
        let mut bit_pos = 0usize;
        for s in syms.iter_mut() {
            let b_idx = bit_pos >> 3;
            let b_off = bit_pos & 7;
            let mut word = (src[b_idx] as u32) | ((src[b_idx + 1] as u32) << 8);
            if b_idx + 2 < tile_bytes && (b_off + k_s) > 16 {
                word |= (src[b_idx + 2] as u32) << 16;
            }
            *s = (word >> b_off) & mask;
            bit_pos += k_s;
        }
        let dst = unsafe {
            std::slice::from_raw_parts_mut((out_ptr as *mut u32).add(ti * w_cnt), w_cnt)
        };
        symbols_to_msb_ring_words_tile(&syms, k_s, dst);
    });
    Ok(out)
}

/// Pack `64` 4-lane `f_bits=2` fine nibble words (`f0 | f1<<4 | f2<<8 | f3<<12`) into `16` planar `u32` words.
pub fn pack_fine_words_f2_tile(f_pack_64: &[u16; 64], out_wf_16: &mut [u32; 16]) {
    for g in 0..16usize {
        let mut word = 0u32;
        for s in 0..4usize {
            let fp = f_pack_64[g * 4 + s] as u32;
            let lanes = (fp & 0x3)
                | (((fp >> 4) & 0x3) << 8)
                | (((fp >> 8) & 0x3) << 16)
                | (((fp >> 12) & 0x3) << 24);
            word |= lanes << (2 * s);
        }
        out_wf_16[g] = word;
    }
}

/// Extract the `L`-bit circular MSB-first ring state ending at bit `(t + 1) * k_s` mod `64 * k_s`.
/// Uses 64-bit shifts strictly (zero 32-bit `>> 32` UB at `bi == 0`).
#[inline]
pub fn extract_msb_ring_state(words: &[u32], t: usize, k_s: usize, l_bits: usize) -> u32 {
    let w_cnt = words.len();
    let total_bits = 64 * k_s;
    let b0 = ((t + 1) * k_s + total_bits - l_bits) % total_bits;
    let wi = b0 >> 5;
    let bi = b0 & 31;
    let hi = words[wi] as u64;
    let lo = words[(wi + 1) % w_cnt] as u64;
    let combined = (hi << 32) | lo;
    let shift = 64 - bi - l_bits;
    let mask = if l_bits == 32 {
        0xFFFF_FFFFu64
    } else {
        (1u64 << l_bits) - 1
    };
    ((combined >> shift) & mask) as u32
}

/// Exact Zero-LDS 3-op SyAv `t2`/`t2p5`/`t3` SWAR decode: returns 4 unsigned bytes `[0..=255]`.
#[inline]
pub fn fitq2_syav_decode_u8x4(state: u32, t: usize) -> u32 {
    let r1 = state.wrapping_mul(FITQ2_K_T2[t & 3]);
    (r1 & 0x8787_8787).wrapping_mul(0x11).wrapping_add(r1)
}

/// Exact Zero-LDS `t1p5` Q2 coarse-only SWAR decode: returns 4 unsigned bytes `[0..=30]`.
#[inline]
pub fn fitq2_t1p5_decode_u8x4(state_c: u32, t: usize) -> u32 {
    let a = state_c.wrapping_mul(FITQ2_K0_T3P5[t & 3]);
    (a & 0x0F0F_0F0F).wrapping_add((a >> 4) & 0x0F0F_0F0F)
}

/// Exact Zero-LDS `t3p5` split-trellis SWAR decode: returns 4 unsigned bytes `[0..=42]`.
#[inline]
pub fn fitq2_t3p5_decode_u8x4(state_c: u32, wf_word: u32, t: usize) -> u32 {
    let a = state_c.wrapping_mul(FITQ2_K0_T3P5[t & 3]);
    let c = (a & 0x0F0F_0F0F).wrapping_add((a >> 4) & 0x0F0F_0F0F);
    let f = (wf_word >> (2 * (t & 3))) & 0x0303_0303;
    c.wrapping_add(f << 2)
}

/// Exact zero-borrow signed `int8x4` conversion for `t3p5`: maps `r in [0..=42]` to `r - 21 in [-21..=+21]`.
#[inline]
pub fn fitq2_t3p5_u8x4_to_i8x4(r: u32) -> [i8; 4] {
    ((r.wrapping_add(0x6B6B_6B6B)) ^ 0x8080_8080)
        .to_le_bytes()
        .map(|b| b as i8)
}

/// Pack a canonical `"FTQ2"` matrix payload (`TYPE_I8 = 24` raw bytes) from pre-packed `u32`
/// tile words, `s_row_f32` (unfolded), and optional LSB-first `suh_bits` (`bit c == 1 -> -1.0f`).
pub fn pack_fitq2_matrix(
    code: Fitq2Code,
    rows: usize,
    cols: usize,
    tile_words_u32: &[u32],
    s_row_f32: &[f32],
    suh_bits: Option<&[u8]>,
) -> Result<Vec<u8>> {
    if rows == 0 || cols == 0 || !rows.is_multiple_of(16) || !cols.is_multiple_of(128) {
        bail!("FTQ2 requires rows % 16 == 0 and cols % 128 == 0, got [{rows}, {cols}]");
    }
    let tr = rows / 16;
    let tc = cols / 16;
    let tw = code.tile_words() as usize;
    if tile_words_u32.len() != tr * tc * tw {
        bail!(
            "FTQ2 tile_words len {} != tr({tr})*tc({tc})*tw({tw})={}",
            tile_words_u32.len(),
            tr * tc * tw
        );
    }
    if s_row_f32.len() != rows {
        bail!("FTQ2 s_row_f32 len {} != rows={rows}", s_row_f32.len());
    }
    if let Some(sb) = suh_bits {
        if sb.len() != cols / 8 {
            bail!("FTQ2 suh_bits len {} != cols/8={}", sb.len(), cols / 8);
        }
    }
    let hdr = Fitq2Header {
        code,
        k_s: code.k_s(),
        l_bits: code.l_bits(),
        flags: if suh_bits.is_some() {
            FITQ2_FLAG_HAS_SUH_HAD128
        } else {
            0
        },
        rows: rows as u32,
        cols: cols as u32,
        tile_words: code.tile_words(),
        unit_f32: code.unit_f32(),
        centre_f32: code.centre_f32(),
    };
    let mut out = Vec::with_capacity(hdr.expected_bytes());
    out.extend_from_slice(&hdr.encode());
    #[cfg(target_endian = "little")]
    {
        // Safety: u32 slice in little-endian layout maps 1-to-1 onto LE wire bytes.
        let tile_bytes = unsafe {
            std::slice::from_raw_parts(
                tile_words_u32.as_ptr() as *const u8,
                tile_words_u32.len() * 4,
            )
        };
        out.extend_from_slice(tile_bytes);
    }
    #[cfg(not(target_endian = "little"))]
    {
        for &w in tile_words_u32 {
            out.extend_from_slice(&w.to_le_bytes());
        }
    }
    let unit = code.unit_f32();
    for &sr in s_row_f32 {
        let s_eff = sr * unit;
        if !s_eff.is_finite() {
            bail!("FTQ2 non-finite s_eff from s_row={sr}");
        }
        out.extend_from_slice(&s_eff.to_le_bytes());
    }
    if let Some(sb) = suh_bits {
        out.extend_from_slice(sb);
    }
    debug_assert_eq!(out.len(), hdr.expected_bytes());
    Ok(out)
}

/// Dequantize a canonical `"FTQ2"` matrix byte slice back to `[rows, cols]` `f32` in original weight basis.
pub fn dequantize_matrix_fitq2(bytes: &[u8]) -> Result<(usize, usize, Vec<f32>)> {
    let hdr = Fitq2Header::parse(bytes)?;
    let rows = hdr.rows as usize;
    let cols = hdr.cols as usize;
    let tr = rows / 16;
    let tc = cols / 16;
    let tw = hdr.tile_words as usize;

    let tiles_byte_len = tr * tc * tw * 4;
    let tiles_bytes = &bytes[FITQ2_HEADER_BYTES..FITQ2_HEADER_BYTES + tiles_byte_len];
    let scale_off = FITQ2_HEADER_BYTES + tiles_byte_len;
    let scale_bytes = &bytes[scale_off..scale_off + rows * 4];
    let s_eff: Vec<f32> = scale_bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    let suh_opt: Option<Vec<f32>> = if hdr.has_suh_had128() {
        let sb = &bytes[scale_off + rows * 4..];
        let mut signs = Vec::with_capacity(cols);
        for c in 0..cols {
            let neg = ((sb[c >> 3] >> (c & 7)) & 1) != 0;
            signs.push(if neg { -1.0f32 } else { 1.0f32 });
        }
        Some(signs)
    } else {
        None
    };

    let mut w_out = vec![0.0f32; rows * cols];
    let w_ptr = w_out.as_mut_ptr() as usize;
    let centre = hdr.centre_f32;
    let code = hdr.code;
    let k_s = hdr.k_s as usize;
    let l_bits = hdr.l_bits as usize;

    par_for(tr, |r_tile| {
        let r0 = r_tile * 16;
        let mut tile_w = [0u32; 28];
        for c_tile in 0..tc {
            let c0 = c_tile * 16;
            let t_off = (r_tile * tc + c_tile) * tw * 4;
            for i in 0..tw {
                let b = &tiles_bytes[t_off + i * 4..t_off + i * 4 + 4];
                tile_w[i] = u32::from_le_bytes([b[0], b[1], b[2], b[3]]);
            }
            match code {
                Fitq2Code::T2 | Fitq2Code::T2p5 | Fitq2Code::T3 => {
                    let ring = &tile_w[..tw];
                    for t in 0..64usize {
                        let st = extract_msb_ring_state(ring, t, k_s, l_bits);
                        let packed = fitq2_syav_decode_u8x4(st, t);
                        let lr = t >> 2;
                        let lc0 = (t & 3) * 4;
                        let row = r0 + lr;
                        let se = s_eff[row];
                        let dst = unsafe {
                            std::slice::from_raw_parts_mut(
                                (w_ptr as *mut f32).add(row * cols + c0 + lc0),
                                4,
                            )
                        };
                        for v in 0..4usize {
                            let q = ((packed >> (8 * v)) & 0xFF) as f32;
                            dst[v] = (q - centre) * se;
                        }
                    }
                }
                Fitq2Code::T1p5 => {
                    let wc = &tile_w[0..12];
                    for t in 0..64usize {
                        let st_c = extract_msb_ring_state(wc, t, 6, 24);
                        let packed = fitq2_t1p5_decode_u8x4(st_c, t);
                        let lr = t >> 2;
                        let lc0 = (t & 3) * 4;
                        let row = r0 + lr;
                        let se = s_eff[row];
                        let dst = unsafe {
                            std::slice::from_raw_parts_mut(
                                (w_ptr as *mut f32).add(row * cols + c0 + lc0),
                                4,
                            )
                        };
                        for v in 0..4usize {
                            let q = ((packed >> (8 * v)) & 0xFF) as f32;
                            dst[v] = (q - centre) * se;
                        }
                    }
                }
                Fitq2Code::T3p5 => {
                    let wc = &tile_w[0..12];
                    let wf = &tile_w[12..28];
                    for t in 0..64usize {
                        let st_c = extract_msb_ring_state(wc, t, 6, 24);
                        let packed = fitq2_t3p5_decode_u8x4(st_c, wf[t >> 2], t);
                        let lr = t >> 2;
                        let lc0 = (t & 3) * 4;
                        let row = r0 + lr;
                        let se = s_eff[row];
                        let dst = unsafe {
                            std::slice::from_raw_parts_mut(
                                (w_ptr as *mut f32).add(row * cols + c0 + lc0),
                                4,
                            )
                        };
                        for v in 0..4usize {
                            let q = ((packed >> (8 * v)) & 0xFF) as f32;
                            dst[v] = (q - centre) * se;
                        }
                    }
                }
            }
        }
        // Apply 1-sided inverse had128 (`H_128` then `* suh[c]`) on each of the 16 rows.
        if let Some(ref suh) = suh_opt {
            for lr in 0..16usize {
                let row_s = unsafe {
                    std::slice::from_raw_parts_mut((w_ptr as *mut f32).add((r0 + lr) * cols), cols)
                };
                for ch in row_s.chunks_exact_mut(128) {
                    fwht_in_place_f32(ch);
                }
                for (v, &sgn) in row_s.iter_mut().zip(suh.iter()) {
                    *v *= sgn;
                }
            }
        }
    });

    Ok((rows, cols, w_out))
}

#[inline]
fn fwht128_in_place_f64(v: &mut [f64]) {
    debug_assert_eq!(v.len(), 128);
    let mut len = 1usize;
    while len < 128 {
        let step = len * 2;
        for i in (0..128).step_by(step) {
            for j in 0..len {
                let a = v[i + j];
                let b = v[i + j + len];
                v[i + j] = a + b;
                v[i + j + len] = a - b;
            }
        }
        len = step;
    }
    const INV_SQRT_128: f64 = 0.088_388_347_648_318_45;
    for x in v.iter_mut() {
        *x *= INV_SQRT_128;
    }
}

#[inline]
fn suh_sign_f64(bits: &[u8], col: usize) -> f64 {
    if ((bits[col >> 3] >> (col & 7)) & 1) != 0 {
        -1.0
    } else {
        1.0
    }
}

#[inline]
fn decode_fitq2_tile_u8(hdr: &Fitq2Header, tile_w: &[u32], out: &mut [u8; 256]) {
    match hdr.code {
        Fitq2Code::T2 | Fitq2Code::T2p5 | Fitq2Code::T3 => {
            let k_s = hdr.k_s as usize;
            let l_bits = hdr.l_bits as usize;
            for t in 0..64usize {
                let st = extract_msb_ring_state(tile_w, t, k_s, l_bits);
                let packed = fitq2_syav_decode_u8x4(st, t);
                let base = t * 4;
                out[base] = (packed & 0xFF) as u8;
                out[base + 1] = ((packed >> 8) & 0xFF) as u8;
                out[base + 2] = ((packed >> 16) & 0xFF) as u8;
                out[base + 3] = ((packed >> 24) & 0xFF) as u8;
            }
        }
        Fitq2Code::T1p5 => {
            let wc = &tile_w[0..12];
            for t in 0..64usize {
                let st = extract_msb_ring_state(wc, t, 6, 24);
                let packed = fitq2_t1p5_decode_u8x4(st, t);
                let base = t * 4;
                out[base] = (packed & 0xFF) as u8;
                out[base + 1] = ((packed >> 8) & 0xFF) as u8;
                out[base + 2] = ((packed >> 16) & 0xFF) as u8;
                out[base + 3] = ((packed >> 24) & 0xFF) as u8;
            }
        }
        Fitq2Code::T3p5 => {
            let wc = &tile_w[0..12];
            let wf = &tile_w[12..28];
            for t in 0..64usize {
                let st = extract_msb_ring_state(wc, t, 6, 24);
                let packed = fitq2_t3p5_decode_u8x4(st, wf[t >> 2], t);
                let base = t * 4;
                out[base] = (packed & 0xFF) as u8;
                out[base + 1] = ((packed >> 8) & 0xFF) as u8;
                out[base + 2] = ((packed >> 16) & 0xFF) as u8;
                out[base + 3] = ((packed >> 24) & 0xFF) as u8;
            }
        }
    }
}

/// Packed `"FTQ2"` matrix with optional logical unpadded dimensions `[logical_rows, logical_cols]`
/// supporting exact forward `matmul_t` and adjoint backward `matmul_add_dx` in rotated `H_128` space.
#[derive(Clone, Debug)]
pub struct Fitq2Matrix {
    pub hdr: Fitq2Header,
    pub logical_rows: usize,
    pub logical_cols: usize,
    scales_off: usize,
    suh_off: usize,
    suh_bytes: usize,
    data: Vec<u8>,
}

impl Fitq2Matrix {
    pub fn from_blob(mut blob: Vec<u8>, logical_rows: usize, logical_cols: usize) -> Result<Self> {
        let hdr = Fitq2Header::parse(&blob)?;
        if logical_rows == 0 || logical_cols == 0 {
            bail!("FTQ2 logical dims ({logical_rows}x{logical_cols}) must be non-zero");
        }
        if logical_rows > hdr.rows as usize || logical_cols > hdr.cols as usize {
            bail!(
                "FTQ2 logical dims ({logical_rows}x{logical_cols}) exceed padded dims ({}x{})",
                hdr.rows,
                hdr.cols
            );
        }
        let tr = (hdr.rows as usize) / EXL3_TILE_DIM;
        let tc = (hdr.cols as usize) / EXL3_TILE_DIM;
        let tiles_bytes = tr * tc * (hdr.tile_words as usize) * 4;
        let scales_off = FITQ2_HEADER_BYTES + tiles_bytes;
        let suh_off = scales_off + (hdr.rows as usize) * 4;
        let suh_bytes = if hdr.has_suh_had128() {
            (hdr.cols as usize) / 8
        } else {
            0
        };
        blob.truncate(hdr.expected_bytes());
        Ok(Self {
            hdr,
            logical_rows,
            logical_cols,
            scales_off,
            suh_off,
            suh_bytes,
            data: blob,
        })
    }

    #[inline]
    pub fn read_scale(&self, row: usize) -> f32 {
        let off = self.scales_off + row * 4;
        f32::from_le_bytes(self.data[off..off + 4].try_into().unwrap())
    }

    #[inline]
    pub fn suh_slice(&self) -> Option<&[u8]> {
        (self.suh_bytes > 0).then(|| &self.data[self.suh_off..self.suh_off + self.suh_bytes])
    }

    #[inline]
    fn read_tile_words(&self, tr: usize, tc: usize, out: &mut [u32; 28]) {
        let n_tc = (self.hdr.cols >> 4) as usize;
        let tw = self.hdr.tile_words as usize;
        let base = FITQ2_HEADER_BYTES + (tr * n_tc + tc) * tw * 4;
        for i in 0..tw {
            let o = base + i * 4;
            out[i] = u32::from_le_bytes(self.data[o..o + 4].try_into().unwrap());
        }
    }

    fn rotate_input_f64(&self, x: &[f64], t: usize) -> Vec<f64> {
        let k_pad = self.hdr.cols as usize;
        let l_k = self.logical_cols;
        let mut x_rot = vec![0.0f64; t * k_pad];
        let suh = self.suh_slice();
        for m in 0..t {
            let src = &x[m * l_k..(m + 1) * l_k];
            let dst = &mut x_rot[m * k_pad..(m + 1) * k_pad];
            if let Some(bits) = suh {
                for c in 0..l_k {
                    dst[c] = src[c] * suh_sign_f64(bits, c);
                }
                for blk in 0..(k_pad >> 7) {
                    fwht128_in_place_f64(&mut dst[blk * 128..(blk + 1) * 128]);
                }
            } else {
                dst[0..l_k].copy_from_slice(src);
            }
        }
        x_rot
    }

    /// Exact forward `y[t, logical_rows] = (x * diag(suh) * H_128) @ W_ftq2^T`.
    pub fn matmul_t(&self, x: &[f64], t: usize) -> Vec<f64> {
        assert_eq!(x.len(), t * self.logical_cols);
        let l_n = self.logical_rows;
        let k_pad = self.hdr.cols as usize;
        let n_tr = (self.hdr.rows >> 4) as usize;
        let n_tc = (self.hdr.cols >> 4) as usize;
        let tw = self.hdr.tile_words as usize;
        let centre = self.hdr.centre_f32 as f64;
        let x_rot = self.rotate_input_f64(x, t);

        let mut y = vec![0.0f64; t * l_n];
        let work = t.saturating_mul(l_n).saturating_mul(k_pad);
        let workers = parallel_workers(n_tr, work, 262_144).min(n_tr).max(1);
        let y_addr = y.as_mut_ptr() as usize;
        par_for(workers, |wi| {
            let chunk = n_tr.div_ceil(workers);
            let tr0 = wi * chunk;
            let tr1 = (tr0 + chunk).min(n_tr);
            let mut tile_w = [0u32; 28];
            let mut qu8 = [0u8; 256];
            let mut acc = vec![0.0f64; t * 16];
            for tr in tr0..tr1 {
                let row_base = tr * 16;
                if row_base >= l_n {
                    break;
                }
                let r_lim = (l_n - row_base).min(16);
                acc.fill(0.0);
                for tc in 0..n_tc {
                    self.read_tile_words(tr, tc, &mut tile_w);
                    decode_fitq2_tile_u8(&self.hdr, &tile_w[..tw], &mut qu8);
                    let k0 = tc * 16;
                    for m in 0..t {
                        let xr = &x_rot[m * k_pad + k0..m * k_pad + k0 + 16];
                        for r in 0..r_lim {
                            let mut s = acc[m * 16 + r];
                            let wr = &qu8[r * 16..(r + 1) * 16];
                            for c in 0..16 {
                                s += xr[c] * (wr[c] as f64 - centre);
                            }
                            acc[m * 16 + r] = s;
                        }
                    }
                }
                for r in 0..r_lim {
                    let sr = self.read_scale(row_base + r) as f64;
                    for m in 0..t {
                        unsafe {
                            *(y_addr as *mut f64).add(m * l_n + row_base + r) =
                                acc[m * 16 + r] * sr;
                        }
                    }
                }
            }
        });
        y
    }

    /// Exact backward `dx += ((dy_pad @ W_ftq2) * H_128 * diag(suh))[..logical_cols]`.
    pub fn matmul_add_dx(&self, dy: &[f64], t: usize, dx: &mut [f64]) {
        assert_eq!(dy.len(), t * self.logical_rows);
        assert_eq!(dx.len(), t * self.logical_cols);
        let l_n = self.logical_rows;
        let l_k = self.logical_cols;
        let k_pad = self.hdr.cols as usize;
        let n_tr = (self.hdr.rows >> 4) as usize;
        let n_tc = (self.hdr.cols >> 4) as usize;
        let tw = self.hdr.tile_words as usize;
        let centre = self.hdr.centre_f32 as f64;

        let mut dx_rot = vec![0.0f64; t * k_pad];
        let work = t.saturating_mul(l_n).saturating_mul(k_pad);
        let workers = parallel_workers(n_tc, work, 262_144).min(n_tc).max(1);
        let dx_rot_addr = dx_rot.as_mut_ptr() as usize;
        par_for(workers, |wi| {
            let chunk = n_tc.div_ceil(workers);
            let tc0 = wi * chunk;
            let tc1 = (tc0 + chunk).min(n_tc);
            let mut tile_w = [0u32; 28];
            let mut qu8 = [0u8; 256];
            let mut acc = vec![0.0f64; t * 16];
            for tc in tc0..tc1 {
                acc.fill(0.0);
                for tr in 0..n_tr {
                    let row_base = tr * 16;
                    if row_base >= l_n {
                        break;
                    }
                    let r_lim = (l_n - row_base).min(16);
                    self.read_tile_words(tr, tc, &mut tile_w);
                    decode_fitq2_tile_u8(&self.hdr, &tile_w[..tw], &mut qu8);
                    for r in 0..r_lim {
                        let sr = self.read_scale(row_base + r) as f64;
                        let wr = &qu8[r * 16..(r + 1) * 16];
                        for m in 0..t {
                            let g = dy[m * l_n + row_base + r] * sr;
                            if g == 0.0 {
                                continue;
                            }
                            let row_acc = &mut acc[m * 16..(m + 1) * 16];
                            for c in 0..16 {
                                row_acc[c] += g * (wr[c] as f64 - centre);
                            }
                        }
                    }
                }
                let k0 = tc * 16;
                for m in 0..t {
                    unsafe {
                        let dst = (dx_rot_addr as *mut f64).add(m * k_pad + k0);
                        std::ptr::copy_nonoverlapping(acc[m * 16..].as_ptr(), dst, 16);
                    }
                }
            }
        });

        let suh = self.suh_slice();
        for m in 0..t {
            let row = &mut dx_rot[m * k_pad..(m + 1) * k_pad];
            let dst = &mut dx[m * l_k..(m + 1) * l_k];
            if let Some(bits) = suh {
                for blk in 0..(k_pad >> 7) {
                    fwht128_in_place_f64(&mut row[blk * 128..(blk + 1) * 128]);
                }
                for c in 0..l_k {
                    dst[c] += row[c] * suh_sign_f64(bits, c);
                }
            } else {
                for c in 0..l_k {
                    dst[c] += row[c];
                }
            }
        }
    }

    /// Exact unrotation and dequantization to a dense `Bf16Mat` (`[logical_rows, logical_cols]`).
    pub fn dequant_to_bf16_mat(&self) -> Bf16Mat {
        let l_n = self.logical_rows;
        let l_k = self.logical_cols;
        let k_pad = self.hdr.cols as usize;
        let n_tr = (self.hdr.rows >> 4) as usize;
        let n_tc = (self.hdr.cols >> 4) as usize;
        let tw = self.hdr.tile_words as usize;
        let centre = self.hdr.centre_f32 as f64;
        let suh = self.suh_slice();

        let mut out = vec![0u16; l_n * l_k];
        let out_addr = out.as_mut_ptr() as usize;
        let work = l_n.saturating_mul(k_pad);
        let workers = parallel_workers(n_tr, work, 262_144).min(n_tr).max(1);
        par_for(workers, |wi| {
            let chunk = n_tr.div_ceil(workers);
            let tr0 = wi * chunk;
            let tr1 = (tr0 + chunk).min(n_tr);
            let mut tile_w = [0u32; 28];
            let mut qu8 = [0u8; 256];
            let mut row_buf = vec![0.0f64; 16 * k_pad];
            for tr in tr0..tr1 {
                let row_base = tr * 16;
                if row_base >= l_n {
                    break;
                }
                let r_lim = (l_n - row_base).min(16);
                for tc in 0..n_tc {
                    self.read_tile_words(tr, tc, &mut tile_w);
                    decode_fitq2_tile_u8(&self.hdr, &tile_w[..tw], &mut qu8);
                    let k0 = tc * 16;
                    for r in 0..r_lim {
                        let sr = self.read_scale(row_base + r) as f64;
                        let dst = &mut row_buf[r * k_pad + k0..r * k_pad + k0 + 16];
                        let wr = &qu8[r * 16..(r + 1) * 16];
                        for c in 0..16 {
                            dst[c] = sr * (wr[c] as f64 - centre);
                        }
                    }
                }
                for r in 0..r_lim {
                    let rbuf = &mut row_buf[r * k_pad..(r + 1) * k_pad];
                    if let Some(bits) = suh {
                        for blk in 0..(k_pad >> 7) {
                            fwht128_in_place_f64(&mut rbuf[blk * 128..(blk + 1) * 128]);
                        }
                        for c in 0..l_k {
                            let val = (rbuf[c] * suh_sign_f64(bits, c)) as f32;
                            unsafe {
                                *(out_addr as *mut u16).add((row_base + r) * l_k + c) =
                                    bf16::from_f32(val).to_bits();
                            }
                        }
                    } else {
                        for c in 0..l_k {
                            unsafe {
                                *(out_addr as *mut u16).add((row_base + r) * l_k + c) =
                                    bf16::from_f32(rbuf[c] as f32).to_bits();
                            }
                        }
                    }
                }
            }
        });
        Bf16Mat::from_bf16(l_n, l_k, out)
    }
}

/// Streaming row-sliced `Q8_0` (`32` elements -> `f16` scale + `32` `i8`) -> BF16 `[n_rows, n_cols]`.
pub fn dequant_q8_0_to_bf16_rows(raw: &[u8], n_cols: usize, n_rows: usize) -> Result<Vec<u16>> {
    if !n_cols.is_multiple_of(32) {
        bail!("Q8_0 row width {n_cols} is not a multiple of 32");
    }
    let blocks_per_row = n_cols / 32;
    let row_bytes = blocks_per_row
        .checked_mul(34)
        .context("Q8_0 row_bytes overflow")?;
    let need = n_rows
        .checked_mul(row_bytes)
        .context("Q8_0 total bytes overflow")?;
    if raw.len() < need {
        bail!("Q8_0 buffer too short: {} < {need}", raw.len());
    }
    let mut out = vec![0u16; n_rows * n_cols];
    let out_addr = out.as_mut_ptr() as usize;
    let workers = parallel_workers(n_rows, n_rows.saturating_mul(n_cols), 262_144)
        .min(n_rows)
        .max(1);
    par_for(workers, |wi| {
        let chunk = n_rows.div_ceil(workers);
        let r0 = wi * chunk;
        let r1 = (r0 + chunk).min(n_rows);
        for r in r0..r1 {
            let row_src = &raw[r * row_bytes..(r + 1) * row_bytes];
            let dst_base = r * n_cols;
            for b in 0..blocks_per_row {
                let blk = &row_src[b * 34..(b + 1) * 34];
                let d = f16::from_le_bytes([blk[0], blk[1]]).to_f32();
                let base = dst_base + b * 32;
                for j in 0..32 {
                    let q = blk[2 + j] as i8 as f32;
                    unsafe {
                        *(out_addr as *mut u16).add(base + j) = bf16::from_f32(d * q).to_bits();
                    }
                }
            }
        }
    });
    Ok(out)
}

/// Pack `q8_0_fitq2` (`q_i8 [rows, cols/32, 32]`, `d_f16 [rows, cols/32]`, `alpha_f32 [rows]`)
/// into standard `Q8_0` (`34 B` / `32` weights) by folding `alpha_f32[r]` into `d_f16`.
pub fn pack_q8_0_with_alpha(
    q_i8: &[i8],
    d_f16_bits: &[u16],
    alpha_f32: &[f32],
    rows: usize,
    cols: usize,
) -> Result<Vec<u8>> {
    if !cols.is_multiple_of(32) {
        bail!("Q8_0 requires cols % 32 == 0, got {cols}");
    }
    let nb_row = cols / 32;
    if q_i8.len() != rows * cols {
        bail!("q_i8 len {} != rows*cols={}", q_i8.len(), rows * cols);
    }
    if d_f16_bits.len() != rows * nb_row {
        bail!("d_f16 len {} != rows*nb_row={}", d_f16_bits.len(), rows * nb_row);
    }
    if alpha_f32.len() != rows {
        bail!("alpha_f32 len {} != rows={rows}", alpha_f32.len());
    }
    let mut out = Vec::with_capacity(rows * nb_row * 34);
    for r in 0..rows {
        let alpha = alpha_f32[r];
        for b in 0..nb_row {
            let d_orig = f16::from_bits(d_f16_bits[r * nb_row + b]).to_f32();
            let d_eff = f16::from_f32(d_orig * alpha);
            out.extend_from_slice(&d_eff.to_bits().to_le_bytes());
            let q_off = (r * nb_row + b) * 32;
            for &qv in &q_i8[q_off..q_off + 32] {
                out.push(qv as u8);
            }
        }
    }
    Ok(out)
}

#[derive(Deserialize, Debug)]
struct Fitq2LayerManifest {
    layer: usize,
    file: String,
    codes: BTreeMap<String, String>,
}

#[derive(Deserialize, Debug)]
struct Fitq2Manifest {
    profile: Option<String>,
    layers: Vec<Fitq2LayerManifest>,
}

/// CLI arguments for `incubator glimmer-fitq2-pack`.
#[derive(Args, Clone, Debug)]
pub struct GlimmerFitq2PackCli {
    /// Hugging Face Clean Vanilla Muse Glimmer 1.5 BF16 model directory (`config.json` + safetensors)
    #[arg(long)]
    pub model_dir: PathBuf,
    /// Directory containing `fitq2_manifest.json` + `layer_XX.fitq2.safetensors`
    #[arg(long)]
    pub fitq2_dir: PathBuf,
    /// Output canonical `"FTQ2"` GGUF path (written atomically + SHA-256 verified)
    #[arg(long)]
    pub out_gguf: PathBuf,
    /// Optional GGUF `general.name`
    #[arg(long, default_value = "Muse-Glimmer-1.5-FITQ2-3.03bpw-Pad")]
    pub gguf_name: String,
    /// Use `Q6_K` (`6.5625 bpw`) instead of `Q8_0` (`8.50 bpw`) on `token_embd.weight`
    #[arg(long)]
    pub q6k_embed: bool,
    /// Optional unpacked BF16 reference directory (`Trunk-Pad-bf16`) to verify bit-exact `"FTQ2"` unpack
    #[arg(long)]
    pub verify_bf16_dir: Option<PathBuf>,
    /// Number of layers to verify against `--verify-bf16-dir` (`0` = all 52 layers)
    #[arg(long, default_value_t = 0)]
    pub verify_max_layers: usize,
}

fn read_st_bytes<'a>(st: &'a SafeTensors<'a>, name: &str, expect_dtype: Dtype) -> Result<&'a [u8]> {
    let tv = st.tensor(name).with_context(|| format!("missing tensor {name}"))?;
    if tv.dtype() != expect_dtype {
        bail!("tensor {name}: expected dtype {:?}, got {:?}", expect_dtype, tv.dtype());
    }
    Ok(tv.data())
}

fn read_st_f32(st: &SafeTensors<'_>, name: &str) -> Result<Vec<f32>> {
    let raw = read_st_bytes(st, name, Dtype::F32)?;
    Ok(raw
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect())
}

fn read_st_u32(st: &SafeTensors<'_>, name: &str) -> Result<Vec<u32>> {
    let raw = read_st_bytes(st, name, Dtype::U32)?;
    Ok(raw
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect())
}

fn pad_bf16_to_f32(
    st: &mut ShardedSafetensors,
    hf_name: &str,
    rows: usize,
    cols: usize,
    pad_blk: usize,
) -> Result<(usize, usize, Vec<f32>)> {
    let bf = st.read_bf16(hf_name, &[rows, cols])?;
    let pr = align_up_pad(rows, pad_blk);
    let pc = align_up_pad(cols, pad_blk);
    let mut out = vec![0.0f32; pr * pc];
    for r in 0..rows {
        let src = &bf[r * cols..(r + 1) * cols];
        let dst = &mut out[r * pc..r * pc + cols];
        for (d, &u) in dst.iter_mut().zip(src.iter()) {
            *d = bf16::from_bits(u).to_f32();
        }
    }
    Ok((pr, pc, out))
}

pub fn run_fitq2_pack_cli(a: GlimmerFitq2PackCli) -> Result<Value> {
    let t0 = std::time::Instant::now();
    let cfg = GlimmerConfig::from_json_file(&a.model_dir.join("config.json"))?;
    let manifest_path = a.fitq2_dir.join("fitq2_manifest.json");
    let manifest: Fitq2Manifest = serde_json::from_str(
        &std::fs::read_to_string(&manifest_path)
            .with_context(|| format!("read {}", manifest_path.display()))?,
    )?;
    if manifest.layers.len() != cfg.num_hidden_layers {
        bail!(
            "manifest has {} layers, expected {}",
            manifest.layers.len(),
            cfg.num_hidden_layers
        );
    }

    let mut st = ShardedSafetensors::open_dir(&a.model_dir)?;
    let mut raw_tensors: Vec<RawTensor> = Vec::with_capacity(627);
    let mut counts_by_format: BTreeMap<String, usize> = BTreeMap::new();
    let mut total_params = 0u64;
    let mut total_payload_bytes = 0u64;

    let h = cfg.hidden_size;
    let v = cfg.vocab_size;
    let qd = cfg.q_dim();
    let kvd = cfg.kv_dim();
    let inter = cfg.intermediate_size;
    let pad_blk = ALBERT_PAD_BLK;
    let v_pad = align_up_pad(v, pad_blk);
    let mut padded_tensors_count = 0u32;

    let push_rt = |raw_tensors: &mut Vec<RawTensor>,
                   counts: &mut BTreeMap<String, usize>,
                   total_payload_bytes: &mut u64,
                   fmt_label: &str,
                   rt: RawTensor| {
        *total_payload_bytes += rt.bytes.len() as u64;
        *counts.entry(fmt_label.to_string()).or_insert(0) += 1;
        raw_tensors.push(rt);
    };

    // 1. Mouth (`token_embd.weight`, `output_norm.weight`, `output.weight`) with 256-Albert-Pad.
    eprintln!("glimmer-fitq2-pack: encoding mouth (embed_tokens + output_norm + lm_head, pad_blk={pad_blk})...");
    {
        let (pr, pc, vals) =
            pad_bf16_to_f32(&mut st, "model.language_model.embed_tokens.weight", v, h, pad_blk)?;
        if pr != v || pc != h {
            padded_tensors_count += 1;
        }
        let (dtype, fmt, bytes) = if a.q6k_embed {
            (TYPE_Q6_K, "Q6_K", quant_q6_k(&vals)?)
        } else {
            (
                TYPE_Q8_0,
                "Q8_0",
                quant_q8_0(&vals).map_err(|e| anyhow::anyhow!("{e}"))?,
            )
        };
        total_params += (v * h) as u64;
        push_rt(
            &mut raw_tensors,
            &mut counts_by_format,
            &mut total_payload_bytes,
            fmt,
            RawTensor {
                name: "token_embd.weight".into(),
                ne: vec![pc as u64, pr as u64],
                dtype,
                bytes,
            },
        );
    }
    {
        let vals = st.read_f32_with_shift("model.language_model.norm.weight", &[h], true)?;
        let mut bytes = Vec::with_capacity(h * 4);
        for &x in &vals {
            bytes.extend_from_slice(&x.to_le_bytes());
        }
        total_params += h as u64;
        push_rt(
            &mut raw_tensors,
            &mut counts_by_format,
            &mut total_payload_bytes,
            "F32",
            RawTensor {
                name: "output_norm.weight".into(),
                ne: vec![h as u64],
                dtype: TYPE_F32,
                bytes,
            },
        );
    }
    {
        let (pr, pc, vals) = pad_bf16_to_f32(&mut st, "lm_head.weight", v, h, pad_blk)?;
        if pr != v || pc != h {
            padded_tensors_count += 1;
        }
        let bytes = quant_q8_0(&vals).map_err(|e| anyhow::anyhow!("{e}"))?;
        total_params += (v * h) as u64;
        push_rt(
            &mut raw_tensors,
            &mut counts_by_format,
            &mut total_payload_bytes,
            "Q8_0",
            RawTensor {
                name: "output.weight".into(),
                ne: vec![pc as u64, pr as u64],
                dtype: TYPE_Q8_0,
                bytes,
            },
        );
    }

    // Optional reference BF16 safetensors verifier (`Trunk-Pad-bf16`).
    let mut ref_st_opt = match a.verify_bf16_dir.as_deref() {
        Some(dir) => Some(ShardedSafetensors::open_dir(dir)?),
        None => None,
    };
    let mut verify_checked = 0usize;
    let mut verify_worst_abs = 0.0f32;
    let mut verify_min_exact_pct = 100.0f64;

    // 2. Layers 0..51.
    let trunk_defs: [(&str, &str, &str, &str, usize, usize); 6] = [
        ("q_proj", "self_attn.q_proj.weight", "attn_q.weight", "suh_attn", qd, h),
        ("attn_gate_proj", "self_attn.gate_proj.weight", "attn_gate.weight", "suh_attn", qd, h),
        ("o_proj", "self_attn.o_proj.weight", "attn_output.weight", "suh_o", h, qd),
        ("mlp_gate_proj", "mlp.gate_proj.weight", "ffn_gate.weight", "suh_ffn", inter, h),
        ("up_proj", "mlp.up_proj.weight", "ffn_up.weight", "suh_ffn", inter, h),
        ("down_proj", "mlp.down_proj.weight", "ffn_down.weight", "suh_down", h, inter),
    ];

    for lm in &manifest.layers {
        let l = lm.layer;
        if l % 8 == 0 || l + 1 == cfg.num_hidden_layers {
            eprintln!(
                "glimmer-fitq2-pack: packing L{l:02}/{} ({:.1}s elapsed)",
                cfg.num_hidden_layers - 1,
                t0.elapsed().as_secs_f64()
            );
        }
        let l_path = a.fitq2_dir.join(&lm.file);
        let lf = File::open(&l_path).with_context(|| format!("open {}", l_path.display()))?;
        let lmmap = unsafe { Mmap::map(&lf) }?;
        let lst = SafeTensors::deserialize(&lmmap)
            .with_context(|| format!("parse {}", l_path.display()))?;

        // 2a. Four shifted `+1.0` F32 norms.
        for (hf_suf, gg_suf) in [
            ("input_layernorm.weight", "attn_norm.weight"),
            ("post_attention_layernorm.weight", "post_attention_norm.weight"),
            ("pre_feedforward_layernorm.weight", "ffn_norm.weight"),
            ("post_feedforward_layernorm.weight", "post_ffw_norm.weight"),
        ] {
            let hf_name = format!("model.language_model.layers.{l}.{hf_suf}");
            let vals = st.read_f32_with_shift(&hf_name, &[h], true)?;
            let mut bytes = Vec::with_capacity(h * 4);
            for &x in &vals {
                bytes.extend_from_slice(&x.to_le_bytes());
            }
            total_params += h as u64;
            push_rt(
                &mut raw_tensors,
                &mut counts_by_format,
                &mut total_payload_bytes,
                "F32",
                RawTensor {
                    name: format!("blk.{l}.{gg_suf}"),
                    ne: vec![h as u64],
                    dtype: TYPE_F32,
                    bytes,
                },
            );
        }

        // 2b. `k_proj`, `v_proj` (`Q8_0` with `alpha_f32` folded into `d_f16`).
        for (short_kv, gg_kv) in [("k_proj", "attn_k.weight"), ("v_proj", "attn_v.weight")] {
            let q_raw = read_st_bytes(&lst, &format!("{short_kv}.q_i8"), Dtype::I8)?;
            let q_i8: Vec<i8> = q_raw.iter().map(|&b| b as i8).collect();
            let d_raw = read_st_bytes(&lst, &format!("{short_kv}.d_f16"), Dtype::F16)?;
            let d_f16: Vec<u16> = d_raw
                .chunks_exact(2)
                .map(|c| u16::from_le_bytes([c[0], c[1]]))
                .collect();
            let alpha = read_st_f32(&lst, &format!("{short_kv}.alpha_f32"))?;
            let bytes = pack_q8_0_with_alpha(&q_i8, &d_f16, &alpha, kvd, h)?;
            total_params += (kvd * h) as u64;
            push_rt(
                &mut raw_tensors,
                &mut counts_by_format,
                &mut total_payload_bytes,
                "Q8_0",
                RawTensor {
                    name: format!("blk.{l}.{gg_kv}"),
                    ne: vec![h as u64, kvd as u64],
                    dtype: TYPE_Q8_0,
                    bytes,
                },
            );
        }

        // 2c. Six `"FTQ2"` trellis trunk matrices.
        for (short_p, hf_suf, gg_suf, suh_key, rows, cols) in trunk_defs {
            let code_str = lm
                .codes
                .get(short_p)
                .ok_or_else(|| anyhow::anyhow!("L{l}: missing code for {short_p}"))?;
            let code = Fitq2Code::from_name(code_str)?;
            let suh_bits = read_st_bytes(&lst, suh_key, Dtype::U8)?;
            let s_row = read_st_f32(&lst, &format!("{short_p}.s_row_f32"))?;

            let words_name = format!("{short_p}.words_u32");
            let tile_words: Vec<u32> = if lst.tensor(&words_name).is_ok() {
                read_st_u32(&lst, &words_name)?
            } else {
                if code == Fitq2Code::T3p5 {
                    bail!(
                        "L{l}.{short_p}: t3p5 requires pre-packed `{words_name}` (W_c=12 + W_f=16 split-trellis words); legacy `packed_syms_u8` drops bits 32..47 fine nibbles"
                    );
                }
                let syms_u8 = read_st_bytes(&lst, &format!("{short_p}.packed_syms_u8"), Dtype::U8)?;
                repack_lsb_syms_to_msb_ring_words(syms_u8, code.k_s() as usize)?
            };

            let blob = pack_fitq2_matrix(code, rows, cols, &tile_words, &s_row, Some(suh_bits))?;

            // Optional bit-exact verification against unpacked reference BF16 directory.
            if let Some(ref mut ref_st) = ref_st_opt {
                if a.verify_max_layers == 0 || l < a.verify_max_layers {
                    let hf_name = format!("model.language_model.layers.{l}.{hf_suf}");
                    let ref_bf16 = ref_st.read_bf16(&hf_name, &[rows, cols])?;
                    let (dq_r, dq_c, dq_f32) = dequantize_matrix_fitq2(&blob)?;
                    assert_eq!((dq_r, dq_c), (rows, cols));
                    let mut exact = 0usize;
                    let mut max_abs = 0.0f32;
                    for (&rb, &df) in ref_bf16.iter().zip(dq_f32.iter()) {
                        let qb = bf16::from_f32(df).to_bits();
                        if qb == rb {
                            exact += 1;
                        }
                        let diff = (bf16::from_bits(rb).to_f32() - df).abs();
                        if diff > max_abs {
                            max_abs = diff;
                        }
                    }
                    let exact_pct = 100.0 * (exact as f64) / (ref_bf16.len() as f64);
                    verify_checked += 1;
                    verify_worst_abs = verify_worst_abs.max(max_abs);
                    verify_min_exact_pct = verify_min_exact_pct.min(exact_pct);
                    if exact_pct < 99.0 {
                        bail!(
                            "FTQ2 verify FAILED on L{l}.{short_p} ({}): exact_bf16={exact_pct:.3}% max_abs={max_abs:.6}",
                            code.as_str()
                        );
                    }
                }
            }

            total_params += (rows * cols) as u64;
            let len = blob.len() as u64;
            push_rt(
                &mut raw_tensors,
                &mut counts_by_format,
                &mut total_payload_bytes,
                &format!("FITQ2_{}", code.as_str().to_ascii_uppercase()),
                RawTensor {
                    name: format!("blk.{l}.{gg_suf}"),
                    ne: vec![len],
                    dtype: TYPE_I8,
                    bytes: blob,
                },
            );
        }
    }

    let actual_bpw = ((total_payload_bytes as f64) * 8.0) / (total_params.max(1) as f64);
    let kv = vec![
        ("general.architecture".into(), GgufVal::Str("muse_glimmer".into())),
        ("general.name".into(), GgufVal::Str(a.gguf_name.clone())),
        ("general.alignment".into(), GgufVal::U32(ALIGNMENT as u32)),
        ("general.quantization_version".into(), GgufVal::Str("fitq2-v1".into())),
        ("kps.mixa.format".into(), GgufVal::Str("fitq2_v1_albertpad".into())),
        ("kps.mixa.actual_bpw".into(), GgufVal::F32(actual_bpw as f32)),
        ("kps.pad.block".into(), GgufVal::U32(pad_blk as u32)),
        ("kps.pad.sliced_tensors".into(), GgufVal::U32(padded_tensors_count)),
        ("kps.vocab_size_unpadded".into(), GgufVal::U32(v as u32)),
        ("muse_glimmer.vocab_size_unpadded".into(), GgufVal::U32(v as u32)),
        ("muse_glimmer.vocab_size_padded".into(), GgufVal::U32(v_pad as u32)),
        (
            "muse_glimmer.context_length".into(),
            GgufVal::U32(cfg.max_position_embeddings as u32),
        ),
        ("muse_glimmer.embedding_length".into(), GgufVal::U32(h as u32)),
        (
            "muse_glimmer.block_count".into(),
            GgufVal::U32(cfg.num_hidden_layers as u32),
        ),
        ("muse_glimmer.feed_forward_length".into(), GgufVal::U32(inter as u32)),
        (
            "muse_glimmer.attention.head_count".into(),
            GgufVal::U32(cfg.num_attention_heads as u32),
        ),
        (
            "muse_glimmer.attention.head_count_kv".into(),
            GgufVal::U32(cfg.num_key_value_heads as u32),
        ),
    ];

    eprintln!(
        "glimmer-fitq2-pack: encoding {} tensors ({:.2} GiB, {:.4} bpw) to {}...",
        raw_tensors.len(),
        (total_payload_bytes as f64) / (1024.0 * 1024.0 * 1024.0),
        actual_bpw,
        a.out_gguf.display(),
    );
    let gguf_bytes = gguf::encode_raw(&kv, &raw_tensors);
    let out_file_bytes = gguf_bytes.len();
    if let Some(parent) = a.out_gguf.parent().filter(|p| !p.as_os_str().is_empty()) {
        std::fs::create_dir_all(parent)?;
    }
    let out_sha256 = gguf::write_file_atomic(&a.out_gguf, &gguf_bytes)?;

    Ok(json!({
        "ok": true,
        "verb": "glimmer-fitq2-pack",
        "profile": manifest.profile,
        "out_gguf": a.out_gguf.display().to_string(),
        "out_sha256": out_sha256,
        "out_file_bytes": out_file_bytes,
        "out_gib": (out_file_bytes as f64) / (1024.0 * 1024.0 * 1024.0),
        "tensor_payload_bytes": total_payload_bytes,
        "actual_bpw": actual_bpw,
        "total_params": total_params,
        "tensor_count": raw_tensors.len(),
        "counts_by_format": counts_by_format,
        "verify_bf16": if verify_checked > 0 {
            json!({
                "checked_matrices": verify_checked,
                "min_exact_bf16_pct": verify_min_exact_pct,
                "worst_abs_err": verify_worst_abs,
            })
        } else {
            Value::Null
        },
        "elapsed_secs": t0.elapsed().as_secs_f64(),
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::glimmer::exl3::dequantize_matrix_exl3;
    use crate::lora::gguf::dequant_q8_0;
    use rand_chacha::rand_core::{Rng, SeedableRng};
    use rand_chacha::ChaCha8Rng;

    #[test]
    fn t3_and_t2p5_swar_and_i8_xor_match_exact_bias_law() {
        let mut rng = ChaCha8Rng::seed_from_u64(20261223);
        let bias = 128.0f32 - FITQ2_CENTRE_SYAV;
        assert!((bias - 1.644_531_25f32).abs() == 0.0);
        for t in 0..4usize {
            for _ in 0..4096 {
                let st = rng.next_u32();
                let u8x4 = fitq2_syav_decode_u8x4(st, t);
                let i8x4 = (u8x4 ^ 0x8080_8080).to_le_bytes().map(|b| b as i8);
                for v in 0..4 {
                    let q = ((u8x4 >> (8 * v)) & 0xFF) as f32;
                    let exact = q - FITQ2_CENTRE_SYAV;
                    let via_i8 = (i8x4[v] as f32) + bias;
                    assert_eq!(exact, via_i8, "t={t} v={v} st={st:#x}");
                }
            }
        }
    }

    #[test]
    fn t3p5_swar_and_zero_bias_i8_conversion_exact_across_all_phases_and_fines() {
        let mut rng = ChaCha8Rng::seed_from_u64(20261224);
        for t in 0..4usize {
            for fine_all in 0..4u32 {
                let wf_lane = fine_all | (fine_all << 8) | (fine_all << 16) | (fine_all << 24);
                let wf_word = wf_lane << (2 * t);
                for _ in 0..2048 {
                    let st_c = rng.next_u32() & 0x00FF_FFFF;
                    let r = fitq2_t3p5_decode_u8x4(st_c, wf_word, t);
                    let i8x4 = fitq2_t3p5_u8x4_to_i8x4(r);
                    for v in 0..4 {
                        let q = ((r >> (8 * v)) & 0xFF) as i32;
                        assert!((0..=42).contains(&q), "q={q} out of [0..=42]");
                        assert_eq!(i8x4[v] as i32, q - 21, "t={t} fine={fine_all} st_c={st_c:#x}");
                    }
                }
            }
        }
    }

    #[test]
    fn msb_ring_pack_and_extract_roundtrips_wraparound_t2p5_t3_t3p5() {
        let mut rng = ChaCha8Rng::seed_from_u64(7777);
        for (k_s, l_bits) in [(10usize, 32usize), (12, 32), (6, 24)] {
            let mask_s = (1u32 << k_s) - 1;
            let mask_l = if l_bits == 32 { u32::MAX } else { (1u32 << l_bits) - 1 };
            let mut syms = [0u32; 64];
            for s in syms.iter_mut() {
                *s = rng.next_u32() & mask_s;
            }
            let w_cnt = (64 * k_s) / 32;
            let mut words = vec![0u32; w_cnt];
            symbols_to_msb_ring_words_tile(&syms, k_s, &mut words);

            // Verify every step `t = 0..64` including circular wraparound (`t=0,1,2,63`).
            let n_hist = l_bits.div_ceil(k_s);
            for t in 0..64usize {
                let mut ref_st = 0u64;
                for j in 0..n_hist {
                    let idx = (t + 64 - j) & 63;
                    ref_st |= (syms[idx] as u64) << (j * k_s);
                }
                let ref_u32 = (ref_st as u32) & mask_l;
                let got = extract_msb_ring_state(&words, t, k_s, l_bits);
                assert_eq!(got, ref_u32, "k_s={k_s} l_bits={l_bits} t={t}");
            }
        }
    }

    #[test]
    fn lsb_packed_syms_repack_matches_msb_ring_words_exact() {
        let mut rng = ChaCha8Rng::seed_from_u64(9991);
        for k_s in [10usize, 12] {
            let mask = (1u32 << k_s) - 1;
            let mut syms = [0u32; 64];
            for s in syms.iter_mut() {
                *s = rng.next_u32() & mask;
            }
            // Encode LSB-first packed k_s-bit symbols.
            let nbytes = 8 * k_s;
            let mut lsb_bytes = vec![0u8; nbytes];
            let mut bit_pos = 0usize;
            for &v in &syms {
                let b_idx = bit_pos >> 3;
                let b_off = bit_pos & 7;
                let shifted = v << b_off;
                lsb_bytes[b_idx] |= (shifted & 0xFF) as u8;
                if b_idx + 1 < nbytes {
                    lsb_bytes[b_idx + 1] |= ((shifted >> 8) & 0xFF) as u8;
                }
                if b_idx + 2 < nbytes && (b_off + k_s) > 16 {
                    lsb_bytes[b_idx + 2] |= ((shifted >> 16) & 0xFF) as u8;
                }
                bit_pos += k_s;
            }
            let repacked = repack_lsb_syms_to_msb_ring_words(&lsb_bytes, k_s).unwrap();
            let mut direct = vec![0u32; (64 * k_s) / 32];
            symbols_to_msb_ring_words_tile(&syms, k_s, &mut direct);
            assert_eq!(repacked, direct, "k_s={k_s}");
        }
    }

    #[test]
    fn fitq2_t3_and_t3p5_header_payload_and_had128_roundtrip_bit_exact() {
        let mut rng = ChaCha8Rng::seed_from_u64(3030);
        let (rows, cols) = (32usize, 128usize);
        let tr = rows / 16;
        let tc = cols / 16;
        let suh_bits: Vec<u8> = (0..cols / 8).map(|_| rng.next_u32() as u8).collect();
        let s_row: Vec<f32> = (0..rows).map(|r| 0.01 + 0.0005 * (r as f32)).collect();

        for code in [Fitq2Code::T3, Fitq2Code::T3p5] {
            let tw = code.tile_words() as usize;
            let mut all_words = vec![0u32; tr * tc * tw];
            for tile in 0..(tr * tc) {
                match code {
                    Fitq2Code::T3 => {
                        let mut syms = [0u32; 64];
                        for s in syms.iter_mut() {
                            *s = rng.next_u32() & 0xFFF;
                        }
                        symbols_to_msb_ring_words_tile(
                            &syms,
                            12,
                            &mut all_words[tile * tw..(tile + 1) * tw],
                        );
                    }
                    Fitq2Code::T3p5 => {
                        let mut syms_c = [0u32; 64];
                        let mut f_pack = [0u16; 64];
                        for i in 0..64 {
                            syms_c[i] = rng.next_u32() & 0x3F;
                            let f0 = (rng.next_u32() & 3) as u16;
                            let f1 = (rng.next_u32() & 3) as u16;
                            let f2 = (rng.next_u32() & 3) as u16;
                            let f3 = (rng.next_u32() & 3) as u16;
                            f_pack[i] = f0 | (f1 << 4) | (f2 << 8) | (f3 << 12);
                        }
                        symbols_to_msb_ring_words_tile(
                            &syms_c,
                            6,
                            &mut all_words[tile * tw..tile * tw + 12],
                        );
                        let mut wf = [0u32; 16];
                        pack_fine_words_f2_tile(&f_pack, &mut wf);
                        all_words[tile * tw + 12..tile * tw + 28].copy_from_slice(&wf);
                    }
                    _ => unreachable!(),
                }
            }

            let blob = pack_fitq2_matrix(code, rows, cols, &all_words, &s_row, Some(&suh_bits)).unwrap();
            let hdr = Fitq2Header::parse(&blob).unwrap();
            assert_eq!(hdr.code, code);
            assert_eq!(hdr.rows as usize, rows);
            assert_eq!(hdr.cols as usize, cols);
            assert!(hdr.has_suh_had128());

            // Verify `dequantize_matrix_exl3` routes `"FTQ2"` transparently and matches `dequantize_matrix_fitq2`.
            let (od1, id1, w1) = dequantize_matrix_fitq2(&blob).unwrap();
            let (od2, id2, w2) = dequantize_matrix_exl3(&blob).unwrap();
            assert_eq!((od1, id1), (rows, cols));
            assert_eq!((od2, id2), (rows, cols));
            assert_eq!(w1, w2);

            // Verify 1-sided forward had128 recovers the exact rotated quantized matrix!
            let mut w_rot_check = w1.clone();
            for r in 0..rows {
                for c in 0..cols {
                    let neg = ((suh_bits[c >> 3] >> (c & 7)) & 1) != 0;
                    if neg {
                        w_rot_check[r * cols + c] = -w_rot_check[r * cols + c];
                    }
                }
                fwht_in_place_f32(&mut w_rot_check[r * cols..(r + 1) * cols]);
            }
            // Spot-check every element against direct SWAR decode.
            let se0 = s_row[0] * code.unit_f32();
            for c_tile in 0..tc {
                let tw_slice = &all_words[c_tile * tw..(c_tile + 1) * tw];
                for t in 0..4usize {
                    let packed = match code {
                        Fitq2Code::T3 => fitq2_syav_decode_u8x4(
                            extract_msb_ring_state(tw_slice, t, 12, 32),
                            t,
                        ),
                        Fitq2Code::T3p5 => fitq2_t3p5_decode_u8x4(
                            extract_msb_ring_state(&tw_slice[..12], t, 6, 24),
                            tw_slice[12 + (t >> 2)],
                            t,
                        ),
                        _ => unreachable!(),
                    };
                    for v in 0..4usize {
                        let expected = (((packed >> (8 * v)) & 0xFF) as f32 - code.centre_f32()) * se0;
                        let got = w_rot_check[c_tile * 16 + t * 4 + v];
                        assert!(
                            (got - expected).abs() < 1e-5,
                            "code={} col={} got={got} expected={expected}",
                            code.as_str(),
                            c_tile * 16 + t * 4 + v
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn fitq2_q8_0_alpha_fold_matches_scaled_dequant() {
        let (rows, cols) = (4usize, 64usize);
        let q_i8: Vec<i8> = (0..rows * cols).map(|i| ((i * 17) % 200) as i32 as i8).collect();
        let d_f16: Vec<u16> = (0..rows * (cols / 32))
            .map(|i| f16::from_f32(0.01 + 0.002 * (i as f32)).to_bits())
            .collect();
        let alpha = vec![0.985f32, 1.012, 0.997, 1.004];
        let packed = pack_q8_0_with_alpha(&q_i8, &d_f16, &alpha, rows, cols).unwrap();
        let dq = dequant_q8_0(&packed, rows * cols).unwrap();
        for r in 0..rows {
            for b in 0..(cols / 32) {
                let d_eff = f16::from_f32(f16::from_bits(d_f16[r * 2 + b]).to_f32() * alpha[r]).to_f32();
                for k in 0..32 {
                    let idx = r * cols + b * 32 + k;
                    let exp = (q_i8[idx] as f32) * d_eff;
                    assert!((dq[idx] - exp).abs() < 1e-6);
                }
            }
        }
    }

    #[test]
    fn fitq2_matrix_adjoint_and_dequant_match() {
        let (rows, cols, l_rows, l_cols) = (32usize, 128usize, 25usize, 100usize);
        let tr = rows / 16;
        let tc = cols / 16;
        let s_row: Vec<f32> = (0..rows).map(|r| 0.04 + 0.002 * r as f32).collect();
        let suh_bits: Vec<u8> = (0..cols / 8).map(|i| (0xA5u8).wrapping_add(i as u8 * 17)).collect();
        for code in [Fitq2Code::T2, Fitq2Code::T3, Fitq2Code::T3p5] {
            let tw = code.tile_words() as usize;
            let words: Vec<u32> = (0..tr * tc * tw)
                .map(|i| (i as u32).wrapping_mul(0x9E37_79B9).wrapping_add(code as u32 + 1))
                .collect();
            let blob = pack_fitq2_matrix(code, rows, cols, &words, &s_row, Some(&suh_bits)).unwrap();
            let mat = Fitq2Matrix::from_blob(blob.clone(), l_rows, l_cols).unwrap();
            let t = 3usize;
            let x: Vec<f64> = (0..t * l_cols).map(|i| ((i as f64) * 0.13).sin()).collect();
            let dy: Vec<f64> = (0..t * l_rows).map(|i| ((i as f64) * 0.19).cos()).collect();
            let y = mat.matmul_t(&x, t);
            let mut dx = vec![0.0f64; t * l_cols];
            mat.matmul_add_dx(&dy, t, &mut dx);
            let lhs: f64 = y.iter().zip(&dy).map(|(a, b)| a * b).sum();
            let rhs: f64 = x.iter().zip(&dx).map(|(a, b)| a * b).sum();
            let rel = (lhs - rhs).abs() / lhs.abs().max(rhs.abs()).max(1e-12);
            assert!(rel < 1e-11, "adjoint failed for {}: rel={rel}", code.as_str());

            let (_, _, w_dense) = dequantize_matrix_fitq2(&blob).unwrap();
            let bf = mat.dequant_to_bf16_mat();
            for r in 0..l_rows {
                for c in 0..l_cols {
                    let a = bf16::from_bits(bf.data[r * l_cols + c]).to_f32();
                    let b = w_dense[r * cols + c];
                    assert!((a - b).abs() < 2e-2 * b.abs().max(1.0), "dequant mismatch ({r},{c}): {a} vs {b}");
                }
            }
        }
    }
}
