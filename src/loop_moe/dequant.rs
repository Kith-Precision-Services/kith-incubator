//! Its routed experts as TML released them, dequantized as its door does on load (transformers 5.24.1
//! `LoopMoeLoopDequantizeExperts`, then `Interleave(dim=1)` for gate_up), to bf16, the parameter dtype it is held in:
//!
//! * NVFP4 (`amax` present): two E2M1 codes a byte (even element in the low nibble), one F8_E4M3 scale per 16 values,
//!   and a per-expert factor `amax / outer_scale_denominator`: `(code * scale) * factor` in f32.
//! * MXFP8: F8_E4M3 values with one power-of-two scale `2 ** (scale - 127)` (U8) per 32 values.

use half::bf16;

use super::BodyError;

pub const E2M1: [f32; 16] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0];

/// F8_E4M3 (the `fn` variant torch names float8_e4m3fn): bias 7, no infinities, S.1111.111 is NaN.
pub fn f8_e4m3(b: u8) -> f32 {
    let sign = if b & 0x80 != 0 { -1.0 } else { 1.0 };
    let e = ((b >> 3) & 0x0f) as i32;
    let m = (b & 0x07) as f32;
    if e == 0x0f && (b & 0x07) == 0x07 {
        return f32::NAN;
    }
    if e == 0 {
        sign * (m / 8.0) * 2f32.powi(-6)
    } else {
        sign * (1.0 + m / 8.0) * 2f32.powi(e - 7)
    }
}

/// NVFP4 codes `[experts, rows, cols / 2]` -> bf16 bits `[experts, rows, cols]`. The outer factor is `amax[e] /
/// denominator`, the denominator one per expert or one for all (its real body stores `[1]`, as the Python reference reads it).
pub fn nvfp4(
    codes: &[u8],
    scale: &[u8],
    amax: &[f32],
    denominator: &[f32],
    experts: usize,
    rows: usize,
    cols: usize,
) -> Result<Vec<u16>, BodyError> {
    if !cols.is_multiple_of(16)
        || codes.len() != experts * rows * cols / 2
        || scale.len() != experts * rows * cols / 16
        || amax.len() != experts
        || !(denominator.len() == experts || denominator.len() == 1)
    {
        return Err(BodyError::Load(format!("NVFP4 experts: shapes disagree for [{experts}, {rows}, {cols}]")));
    }
    let mut out = vec![0u16; experts * rows * cols];
    for e in 0..experts {
        let factor = amax[e] / denominator[if denominator.len() == 1 { 0 } else { e }];
        for r in 0..rows {
            let base = (e * rows + r) * cols;
            for c in 0..cols {
                let byte = codes[base / 2 + c / 2];
                let code = if c % 2 == 0 { byte & 0x0f } else { byte >> 4 };
                let s = f8_e4m3(scale[base / 16 + c / 16]);
                let v = (E2M1[code as usize] * s) * factor;
                out[base + c] = bf16::from_f32(v).to_bits();
            }
        }
    }
    Ok(out)
}

/// MXFP8 values `[experts, rows, cols]` (F8_E4M3) with U8 exponents `[experts, rows, cols / 32]` -> bf16 bits.
pub fn mxfp8(values: &[u8], scale: &[u8], experts: usize, rows: usize, cols: usize) -> Result<Vec<u16>, BodyError> {
    if !cols.is_multiple_of(32) || values.len() != experts * rows * cols || scale.len() != experts * rows * cols / 32 {
        return Err(BodyError::Load(format!("MXFP8 experts: shapes disagree for [{experts}, {rows}, {cols}]")));
    }
    Ok(values
        .iter()
        .enumerate()
        .map(|(i, &b)| {
            let s = (scale[i / 32] as f32 - 127.0).exp2();
            bf16::from_f32(f8_e4m3(b) * s).to_bits()
        })
        .collect())
}

/// reference's MXFP4 block (its seat's GGUF experts; L7, architecture spec T7): 17 bytes a block of 32 values, an E8M0 scale byte
/// `e`, then 16 bytes of E2M1 codes, element `j` the low nibble of byte `j` and element `j + 16` its high nibble.
pub const MXFP4_BLOCK_BYTES: usize = 17;

/// reference's E2M1 values doubled (`kvalues_mxfp4`, src/vk/shaders/types.glsl); the block's scale is halved to match.
pub const MXFP4_KVALUES: [i8; 16] = [0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12];

/// `2^(e - 127) / 2` as reference makes it (`e8m0_to_fp32_half`): built from the float's bits, so e 0 and 1 are f32 subnormals
/// read exactly.
pub fn e8m0_half(e: u8) -> f32 {
    f32::from_bits(if e < 2 { 0x0020_0000u32 << e } else { ((e as u32) - 1) << 23 })
}

/// MXFP4 blocks (`n / 32` of them, 17 bytes each) -> `n` f32 values, each `kvalue * e8m0_half(e)` in f32 (a scale past f32's
/// range reads infinite, as reference's does). The CPU reference L7's device read is held to; GGUF v3 own dequant is its witness
/// (tests/fixtures/loop_moe/mxfp4.json).
pub fn mxfp4(blocks: &[u8], n: usize) -> Result<Vec<f32>, BodyError> {
    if !n.is_multiple_of(32) || blocks.len() != n / 32 * MXFP4_BLOCK_BYTES {
        return Err(BodyError::Load(format!("MXFP4: {} bytes for {n} values (want {} a block of 32)", blocks.len(), MXFP4_BLOCK_BYTES)));
    }
    let mut out = vec![0f32; n];
    for (b, blk) in blocks.chunks_exact(MXFP4_BLOCK_BYTES).enumerate() {
        let d = e8m0_half(blk[0]);
        for j in 0..16 {
            let q = blk[1 + j];
            out[b * 32 + j] = MXFP4_KVALUES[(q & 0x0f) as usize] as f32 * d;
            out[b * 32 + j + 16] = MXFP4_KVALUES[(q >> 4) as usize] as f32 * d;
        }
    }
    Ok(out)
}

/// transformers `Interleave(dim=1)` on `[experts, 2 * inter, cols]`: rows `[g0, u0, g1, u1, ...]` become
/// `[g0, g1, ..., u0, u1, ...]`, so the first half of gate_up is the gate and the second the up.
pub fn deinterleave_rows<T: Copy>(x: &[T], experts: usize, rows: usize, cols: usize) -> Vec<T> {
    let half = rows / 2;
    let mut out = Vec::with_capacity(x.len());
    for e in 0..experts {
        for j in 0..rows {
            let src = 2 * (j % half) + j / half;
            let at = (e * rows + src) * cols;
            out.extend_from_slice(&x[at..at + cols]);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn one_denominator_for_all_experts_is_her_real_shape() {
        // two experts, one row of 16: each expert's factor amax[e] / the one denominator, as per-expert [d, d] gives
        let codes = vec![0x21u8; 2 * 16 / 2];
        let scale = vec![0x38u8; 2 * 16 / 16]; // F8_E4M3 1.0
        let amax = [2.0f32, 6.0];
        let one = nvfp4(&codes, &scale, &amax, &[4.0], 2, 1, 16).unwrap();
        assert_eq!(one, nvfp4(&codes, &scale, &amax, &[4.0, 4.0], 2, 1, 16).unwrap());
        assert_ne!(one[..16], one[16..], "each expert keeps its own amax");
        assert!(nvfp4(&codes, &scale, &amax, &[4.0, 4.0, 4.0], 2, 1, 16).is_err());
    }
}
