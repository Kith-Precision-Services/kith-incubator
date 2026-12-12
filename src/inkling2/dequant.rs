//! Its routed experts as TML released them, dequantized as its door does on load (transformers 5.24.1
//! `Inkling2LoopDequantizeExperts`, then `Interleave(dim=1)` for gate_up), to bf16, the parameter dtype it is held in:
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

/// Precomputed 256-entry lookup table for `f8_e4m3`.
pub fn f8_e4m3_table() -> [f32; 256] {
    std::array::from_fn(|i| f8_e4m3(i as u8))
}

/// Precomputed 256-entry lookup table for OCP UE8M0 power-of-two scales `2^(e - 127)` (`0xFF` is NaN per OCP MX v1.0).
pub fn ue8m0_table() -> [f32; 256] {
    std::array::from_fn(|i| if i == 0xFF { f32::NAN } else { (i as f32 - 127.0).exp2() })
}

/// Compute and validate the per-expert NVFP4 outer scale factor `amax / denom`.
pub fn nvfp4_factor(amax: f32, denom: f32) -> Result<f32, String> {
    if !amax.is_finite() || amax < 0.0 {
        return Err(format!("NVFP4 invalid amax {amax} (must be finite and >= 0)"));
    }
    if !denom.is_finite() || denom <= 0.0 {
        return Err(format!("NVFP4 invalid outer_scale_denominator {denom} (must be finite and > 0)"));
    }
    let factor = amax / denom;
    if !factor.is_finite() {
        return Err(format!("NVFP4 non-finite outer scale factor {amax} / {denom} = {factor}"));
    }
    Ok(factor)
}

#[inline]
fn is_f8_e4m3_nan(b: u8) -> bool {
    b == 0x7F || b == 0xFF
}

/// Source row index for destination row `dst_r` when deinterleaving `[g0, u0, g1, u1, ...] -> [g0.., u0..]`.
#[inline]
fn deinterleave_src_row(dst_r: usize, rows: usize, deinterleave: bool) -> usize {
    if deinterleave {
        let half = rows / 2;
        2 * (dst_r % half) + (dst_r / half)
    } else {
        dst_r
    }
}

/// Dequantize a single NVFP4 expert (`codes: [rows, cols / 2]`, `scale: [rows, cols / 16]`) into
/// little-endian BF16 bytes (`out: [rows * cols * 2]`), optionally deinterleaving even/odd rows.
pub fn nvfp4_expert_bf16_bytes(
    codes: &[u8],
    scale: &[u8],
    factor: f32,
    rows: usize,
    cols: usize,
    deinterleave: bool,
    f8_lut: &[f32; 256],
    out: &mut [u8],
) -> Result<(), String> {
    if !factor.is_finite() || factor < 0.0 {
        return Err(format!("NVFP4 invalid outer scale factor {factor} (must be finite and >= 0)"));
    }
    if rows == 0 || cols == 0 {
        return Err(format!("NVFP4 invalid expert shape [{rows}, {cols}] (zero dimension)"));
    }
    if deinterleave && (rows < 2 || !rows.is_multiple_of(2)) {
        return Err(format!("NVFP4 deinterleave requires even rows >= 2, got {rows}"));
    }
    if !cols.is_multiple_of(16) {
        return Err(format!("NVFP4 cols={cols} must be a multiple of 16"));
    }
    let row_code_bytes = cols / 2;
    let row_scale_bytes = cols / 16;
    let row_out_bytes = cols
        .checked_mul(2)
        .ok_or_else(|| format!("NVFP4 row_out_bytes overflow for cols={cols}"))?;
    let want_codes = rows
        .checked_mul(row_code_bytes)
        .ok_or_else(|| format!("NVFP4 codes size overflow for [{rows}, {cols}]"))?;
    let want_scale = rows
        .checked_mul(row_scale_bytes)
        .ok_or_else(|| format!("NVFP4 scale size overflow for [{rows}, {cols}]"))?;
    let want_out = rows
        .checked_mul(row_out_bytes)
        .ok_or_else(|| format!("NVFP4 output size overflow for [{rows}, {cols}]"))?;
    if codes.len() != want_codes || scale.len() != want_scale || out.len() != want_out {
        return Err(format!(
            "NVFP4 slice length mismatch for [{rows}, {cols}]: codes={} (want {want_codes}), scale={} (want {want_scale}), out={} (want {want_out})",
            codes.len(),
            scale.len(),
            out.len()
        ));
    }

    let blocks = cols / 16;
    for dst_r in 0..rows {
        let src_r = deinterleave_src_row(dst_r, rows, deinterleave);
        let c_row = &codes[src_r * row_code_bytes..(src_r + 1) * row_code_bytes];
        let s_row = &scale[src_r * row_scale_bytes..(src_r + 1) * row_scale_bytes];
        let o_row = &mut out[dst_r * row_out_bytes..(dst_r + 1) * row_out_bytes];
        for blk in 0..blocks {
            let sb = s_row[blk];
            if is_f8_e4m3_nan(sb) {
                return Err(format!("NVFP4 NaN F8_E4M3 scale byte 0x{sb:02X} at row {src_r} block {blk}"));
            }
            let s = f8_lut[sb as usize];
            if !s.is_finite() {
                return Err(format!("NVFP4 non-finite scale {s} at row {src_r} block {blk}"));
            }
            let c_blk = &c_row[blk * 8..(blk + 1) * 8];
            let o_blk = &mut o_row[blk * 32..(blk + 1) * 32];
            for j in 0..8 {
                let byte = c_blk[j];
                let v0 = (E2M1[(byte & 0x0f) as usize] * s) * factor;
                let v1 = (E2M1[(byte >> 4) as usize] * s) * factor;
                if !v0.is_finite() || !v1.is_finite() {
                    return Err(format!(
                        "NVFP4 non-finite dequantized value ({v0}, {v1}) at row {src_r} block {blk} byte {j}"
                    ));
                }
                let bf0 = bf16::from_f32(v0);
                let bf1 = bf16::from_f32(v1);
                if !bf0.is_finite() || !bf1.is_finite() {
                    return Err(format!(
                        "NVFP4 non-finite BF16 value ({v0}, {v1}) at row {src_r} block {blk} byte {j}"
                    ));
                }
                let b0 = bf0.to_le_bytes();
                let b1 = bf1.to_le_bytes();
                o_blk[j * 4] = b0[0];
                o_blk[j * 4 + 1] = b0[1];
                o_blk[j * 4 + 2] = b1[0];
                o_blk[j * 4 + 3] = b1[1];
            }
        }
    }
    Ok(())
}

/// Dequantize a single MXFP8 expert (`values: [rows, cols]` F8_E4M3, `scale: [rows, cols / 32]` UE8M0)
/// into little-endian BF16 bytes (`out: [rows * cols * 2]`), optionally deinterleaving even/odd rows.
pub fn mxfp8_expert_bf16_bytes(
    values: &[u8],
    scale: &[u8],
    rows: usize,
    cols: usize,
    deinterleave: bool,
    f8_lut: &[f32; 256],
    ue8m0_lut: &[f32; 256],
    out: &mut [u8],
) -> Result<(), String> {
    if rows == 0 || cols == 0 {
        return Err(format!("MXFP8 invalid expert shape [{rows}, {cols}] (zero dimension)"));
    }
    if deinterleave && (rows < 2 || !rows.is_multiple_of(2)) {
        return Err(format!("MXFP8 deinterleave requires even rows >= 2, got {rows}"));
    }
    if !cols.is_multiple_of(32) {
        return Err(format!("MXFP8 cols={cols} must be a multiple of 32"));
    }
    let row_scale_bytes = cols / 32;
    let row_out_bytes = cols
        .checked_mul(2)
        .ok_or_else(|| format!("MXFP8 row_out_bytes overflow for cols={cols}"))?;
    let want_values = rows
        .checked_mul(cols)
        .ok_or_else(|| format!("MXFP8 values size overflow for [{rows}, {cols}]"))?;
    let want_scale = rows
        .checked_mul(row_scale_bytes)
        .ok_or_else(|| format!("MXFP8 scale size overflow for [{rows}, {cols}]"))?;
    let want_out = rows
        .checked_mul(row_out_bytes)
        .ok_or_else(|| format!("MXFP8 output size overflow for [{rows}, {cols}]"))?;
    if values.len() != want_values || scale.len() != want_scale || out.len() != want_out {
        return Err(format!(
            "MXFP8 slice length mismatch for [{rows}, {cols}]: values={} (want {want_values}), scale={} (want {want_scale}), out={} (want {want_out})",
            values.len(),
            scale.len(),
            out.len()
        ));
    }

    let blocks = cols / 32;
    for dst_r in 0..rows {
        let src_r = deinterleave_src_row(dst_r, rows, deinterleave);
        let v_row = &values[src_r * cols..(src_r + 1) * cols];
        let s_row = &scale[src_r * row_scale_bytes..(src_r + 1) * row_scale_bytes];
        let o_row = &mut out[dst_r * row_out_bytes..(dst_r + 1) * row_out_bytes];
        for blk in 0..blocks {
            let sb = s_row[blk];
            if sb == 0xFF {
                return Err(format!("MXFP8 NaN UE8M0 scale byte 0xFF at row {src_r} block {blk}"));
            }
            let s = ue8m0_lut[sb as usize];
            if !s.is_finite() {
                return Err(format!("MXFP8 non-finite UE8M0 scale {s} (0x{sb:02X}) at row {src_r} block {blk}"));
            }
            let v_blk = &v_row[blk * 32..(blk + 1) * 32];
            let o_blk = &mut o_row[blk * 64..(blk + 1) * 64];
            for j in 0..32 {
                let vb = v_blk[j];
                if is_f8_e4m3_nan(vb) {
                    return Err(format!(
                        "MXFP8 NaN F8_E4M3 value byte 0x{vb:02X} at row {src_r} block {blk} elem {j}"
                    ));
                }
                let v = f8_lut[vb as usize] * s;
                if !v.is_finite() {
                    return Err(format!(
                        "MXFP8 non-finite dequantized value {v} at row {src_r} block {blk} elem {j}"
                    ));
                }
                let bf = bf16::from_f32(v);
                if !bf.is_finite() {
                    return Err(format!(
                        "MXFP8 non-finite BF16 value {v} at row {src_r} block {blk} elem {j}"
                    ));
                }
                let b = bf.to_le_bytes();
                o_blk[j * 2] = b[0];
                o_blk[j * 2 + 1] = b[1];
            }
        }
    }
    Ok(())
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
    if experts > 0 && (rows == 0 || cols == 0) {
        return Err(BodyError::Load(format!("NVFP4 experts: zero dim in [{experts}, {rows}, {cols}]")));
    }
    let total = experts
        .checked_mul(rows)
        .and_then(|n| n.checked_mul(cols))
        .ok_or_else(|| BodyError::Load(format!("NVFP4 experts: shape overflow [{experts}, {rows}, {cols}]")))?;
    if !cols.is_multiple_of(16)
        || codes.len() != total / 2
        || scale.len() != total / 16
        || amax.len() != experts
        || !(denominator.len() == experts || denominator.len() == 1)
    {
        return Err(BodyError::Load(format!("NVFP4 experts: shapes disagree for [{experts}, {rows}, {cols}]")));
    }
    let f8_lut = f8_e4m3_table();
    let mut out = vec![0u16; total];
    for e in 0..experts {
        let factor = nvfp4_factor(amax[e], denominator[if denominator.len() == 1 { 0 } else { e }])
            .map_err(BodyError::Load)?;
        for r in 0..rows {
            let base = (e * rows + r) * cols;
            for c in 0..cols {
                let byte = codes[base / 2 + c / 2];
                let code = if c % 2 == 0 { byte & 0x0f } else { byte >> 4 };
                let sb = scale[base / 16 + c / 16];
                if is_f8_e4m3_nan(sb) {
                    return Err(BodyError::Load(format!("NVFP4 NaN scale byte 0x{sb:02X} in expert {e} row {r}")));
                }
                let s = f8_lut[sb as usize];
                let v = (E2M1[code as usize] * s) * factor;
                if !v.is_finite() {
                    return Err(BodyError::Load(format!("NVFP4 non-finite value {v} in expert {e} row {r} col {c}")));
                }
                let bf = bf16::from_f32(v);
                if !bf.is_finite() {
                    return Err(BodyError::Load(format!("NVFP4 non-finite BF16 value {v} in expert {e} row {r} col {c}")));
                }
                out[base + c] = bf.to_bits();
            }
        }
    }
    Ok(out)
}

/// MXFP8 values `[experts, rows, cols]` (F8_E4M3) with U8 exponents `[experts, rows, cols / 32]` -> bf16 bits.
pub fn mxfp8(values: &[u8], scale: &[u8], experts: usize, rows: usize, cols: usize) -> Result<Vec<u16>, BodyError> {
    if experts > 0 && (rows == 0 || cols == 0) {
        return Err(BodyError::Load(format!("MXFP8 experts: zero dim in [{experts}, {rows}, {cols}]")));
    }
    let total = experts
        .checked_mul(rows)
        .and_then(|n| n.checked_mul(cols))
        .ok_or_else(|| BodyError::Load(format!("MXFP8 experts: shape overflow [{experts}, {rows}, {cols}]")))?;
    if !cols.is_multiple_of(32) || values.len() != total || scale.len() != total / 32 {
        return Err(BodyError::Load(format!("MXFP8 experts: shapes disagree for [{experts}, {rows}, {cols}]")));
    }
    let f8_lut = f8_e4m3_table();
    let ue8m0_lut = ue8m0_table();
    let mut out = Vec::with_capacity(total);
    for (i, &b) in values.iter().enumerate() {
        let sb = scale[i / 32];
        if sb == 0xFF {
            return Err(BodyError::Load(format!("MXFP8 NaN UE8M0 scale byte 0xFF at element {i}")));
        }
        if is_f8_e4m3_nan(b) {
            return Err(BodyError::Load(format!("MXFP8 NaN F8_E4M3 value byte 0x{b:02X} at element {i}")));
        }
        let v = f8_lut[b as usize] * ue8m0_lut[sb as usize];
        if !v.is_finite() {
            return Err(BodyError::Load(format!("MXFP8 non-finite value {v} at element {i}")));
        }
        let bf = bf16::from_f32(v);
        if !bf.is_finite() {
            return Err(BodyError::Load(format!("MXFP8 non-finite BF16 value {v} at element {i}")));
        }
        out.push(bf.to_bits());
    }
    Ok(out)
}

/// reference's MXFP4 block (its seat's GGUF experts; L7): 17 bytes a block of 32 values, an E8M0 scale byte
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
/// (tests/fixtures/inkling2/mxfp4.json).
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
    assert!(rows == 0 || (rows >= 2 && rows.is_multiple_of(2)), "deinterleave_rows requires even rows >= 2, got {rows}");
    if rows == 0 || experts == 0 || cols == 0 {
        return Vec::new();
    }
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
    fn one_denominator_for_all_experts_is_its_real_shape() {
        // two experts, one row of 16: each expert's factor amax[e] / the one denominator, as per-expert [d, d] gives
        let codes = vec![0x21u8; 2 * 16 / 2];
        let scale = vec![0x38u8; 2 * 16 / 16]; // F8_E4M3 1.0
        let amax = [2.0f32, 6.0];
        let one = nvfp4(&codes, &scale, &amax, &[4.0], 2, 1, 16).unwrap();
        assert_eq!(one, nvfp4(&codes, &scale, &amax, &[4.0, 4.0], 2, 1, 16).unwrap());
        assert_ne!(one[..16], one[16..], "each expert keeps its own amax");
        assert!(nvfp4(&codes, &scale, &amax, &[4.0, 4.0, 4.0], 2, 1, 16).is_err());
    }

    #[test]
    fn dequant_refuses_bad_scales_zero_denom_nan_ue8m0_and_odd_deinterleave() {
        let f8_lut = f8_e4m3_table();
        let ue8m0_lut = ue8m0_table();
        assert!(ue8m0_lut[0xFF].is_nan(), "UE8M0 0xFF must be NaN per OCP MX v1.0");
        assert!(ue8m0_lut[0xFE].is_finite(), "UE8M0 0xFE must remain finite (2^127)");

        // NVFP4 zero / negative / NaN denominator & negative / NaN amax
        assert!(nvfp4_factor(1.0, 0.0).is_err());
        assert!(nvfp4_factor(1.0, -1.0).is_err());
        assert!(nvfp4_factor(1.0, f32::NAN).is_err());
        assert!(nvfp4_factor(-0.5, 2.0).is_err());
        assert!(nvfp4_factor(f32::NAN, 2.0).is_err());
        assert!(nvfp4_factor(f32::INFINITY, 2.0).is_err());

        let codes = vec![0x21u8; 3 * 8];
        let scale = vec![0x38u8; 3];
        let mut out = vec![0u8; 3 * 16 * 2];
        // Odd rows with deinterleave=true must return Err (never panic)
        let err = nvfp4_expert_bf16_bytes(&codes, &scale, 1.0, 3, 16, true, &f8_lut, &mut out).unwrap_err();
        assert!(err.contains("even rows"), "{err}");

        // Zero rows or cols refused
        let mut empty = Vec::new();
        assert!(nvfp4_expert_bf16_bytes(&[], &[], 1.0, 0, 16, false, &f8_lut, &mut empty).is_err());
        assert!(nvfp4_expert_bf16_bytes(&[], &[], 1.0, 2, 0, false, &f8_lut, &mut empty).is_err());

        // Non-finite factor & NaN F8_E4M3 scale byte (0x7F and 0xFF) refused
        let codes2 = vec![0x21u8; 2 * 8];
        let mut out2 = vec![0u8; 2 * 16 * 2];
        assert!(nvfp4_expert_bf16_bytes(&codes2, &[0x38, 0x38], f32::NAN, 2, 16, false, &f8_lut, &mut out2).is_err());
        assert!(nvfp4_expert_bf16_bytes(&codes2, &[0x7F, 0x38], 1.0, 2, 16, false, &f8_lut, &mut out2).is_err());
        assert!(nvfp4_expert_bf16_bytes(&codes2, &[0x38, 0xFF], 1.0, 2, 16, false, &f8_lut, &mut out2).is_err());

        // MXFP8: UE8M0 0xFF NaN scale byte, E4M3 0x7F/0xFF value byte, and odd deinterleave rows refused
        let mvals = vec![0x38u8; 2 * 32];
        let mut mout = vec![0u8; 2 * 32 * 2];
        let err = mxfp8_expert_bf16_bytes(&mvals, &[0xFF, 127], 2, 32, false, &f8_lut, &ue8m0_lut, &mut mout).unwrap_err();
        assert!(err.contains("0xFF"), "{err}");
        let mut bad_vals = mvals.clone();
        bad_vals[5] = 0x7F;
        assert!(mxfp8_expert_bf16_bytes(&bad_vals, &[127, 127], 2, 32, false, &f8_lut, &ue8m0_lut, &mut mout).is_err());
        let odd_vals = vec![0x38u8; 3 * 32];
        let mut odd_out = vec![0u8; 3 * 32 * 2];
        let err = mxfp8_expert_bf16_bytes(&odd_vals, &[127, 127, 127], 3, 32, true, &f8_lut, &ue8m0_lut, &mut odd_out).unwrap_err();
        assert!(err.contains("even rows"), "{err}");
        assert!(mxfp8(&mvals, &[0xFF, 127], 1, 2, 32).is_err());
    }
}
