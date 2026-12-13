// SPDX-License-Identifier: Apache-2.0
//! Clean-room pure-Rust block-32 MXFP4 quantizer & packer matching `inkling2::dequant::mxfp4`.
//!
//! Block format (`17` bytes per `32` f32 values):
//! - Byte `0`: shared `E8M0` scale byte `e` (`d = e8m0_half(e) = 2^(e - 127) / 2`, exact subnormals for `e < 2`).
//! - Bytes `1..17`: 16 packed `E2M1` nibble pairs; element `j` (`0..16`) in low nibble,
//!   element `j + 16` (`16..32`) in high nibble.
//! - Each nibble indexes `MXFP4_KVALUES = [0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12]`,
//!   so `dequant(code, e) = MXFP4_KVALUES[code] * e8m0_half(e)`.

use anyhow::{bail, Result};

use crate::inkling2::dequant::{e8m0_half, MXFP4_BLOCK_BYTES, MXFP4_KVALUES};

/// Number of scalar elements per MXFP4 block.
pub const MXFP4_BLOCK_ELEMS: usize = 32;

/// Positive `MXFP4_KVALUES` magnitudes (codes `0..=7`).
const POS_KVALUES: [f32; 8] = [0.0, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0];

/// Returns `true` for tensors that must stay in high precision (BF16/F32) rather than MXFP4:
/// norms, biases, router gates, attention sinks, and touched `attn_output` projections.
pub fn keep_high_precision_tensor(name: &str) -> bool {
    name.contains("_norm")
        || name.ends_with(".bias")
        || name.contains("ffn_gate_inp")
        || name.contains("attn_sinks")
        || name.contains("attn_output")
        || name.starts_with("output_norm")
}

/// Choose the smallest `E8M0` byte `e in 0..=252` such that `12 * e8m0_half(e) >= amax`
/// (with exact handling of IEEE-754 subnormals down to `2^-149`).
/// Clamped at `252` because `e >= 253` overflows `12 * e8m0_half(e)` to `f32::INFINITY`.
#[inline]
fn choose_e8m0(amax: f32) -> u8 {
    if amax <= 0.0 {
        return 0;
    }
    // Maximum representable finite magnitude for exponent `e` is `12.0 * e8m0_half(e) = 6.0 * 2^(e - 127)`.
    // Solve `6.0 * 2^(e - 127) >= amax` => `e >= ceil(log2(amax / 6.0)) + 127` in f64 (no subnormal underflow).
    let ratio = (amax as f64) / 6.0;
    let exp = ratio.log2().ceil() as i32 + 127;
    exp.clamp(0, 252) as u8
}

/// Quantize a single scaled value `u = x / e8m0_half(e)` to a 4-bit E2M1 code (`0..16`)
/// using round-to-nearest-even tie-breaking on exact midpoints (even code bit wins).
#[inline]
fn quantize_e2m1_code(u: f32) -> u8 {
    let neg = u.is_sign_negative();
    let mag = u.abs();
    // Midpoints between [0, 1, 2, 3, 4, 6, 8, 12] are [0.5, 1.5, 2.5, 3.5, 5.0, 7.0, 10.0].
    // Tie-to-even (LSB of code == 0 wins):
    //   0.5 -> code 0 (0.0), 1.5 -> code 2 (2.0), 2.5 -> code 2 (2.0), 3.5 -> code 4 (4.0),
    //   5.0 -> code 4 (4.0), 7.0 -> code 6 (8.0), 10.0 -> code 6 (8.0).
    let code: u8 = if mag <= 0.5 {
        0
    } else if mag < 1.5 {
        1
    } else if mag <= 2.5 {
        2
    } else if mag < 3.5 {
        3
    } else if mag <= 5.0 {
        4
    } else if mag < 7.0 {
        5
    } else if mag <= 10.0 {
        6
    } else {
        7
    };
    if code == 0 {
        0 // canonical +0 (avoid -0 nibble)
    } else if neg {
        code | 0x08
    } else {
        code
    }
}

/// Pack one 32-element f32 block into 17 MXFP4 bytes (`[E8M0, 16 nibble pairs]`).
pub fn pack_block(xs: &[f32; MXFP4_BLOCK_ELEMS]) -> Result<[u8; MXFP4_BLOCK_BYTES]> {
    let mut amax = 0.0f32;
    for &v in xs {
        if !v.is_finite() {
            bail!("pack_mxfp4: non-finite input value {v}");
        }
        amax = amax.max(v.abs());
    }
    let mut out = [0u8; MXFP4_BLOCK_BYTES];
    if amax == 0.0 {
        return Ok(out);
    }
    let e = choose_e8m0(amax);
    let d = e8m0_half(e);
    out[0] = e;
    for j in 0..16 {
        let lo = quantize_e2m1_code(xs[j] / d);
        let hi = quantize_e2m1_code(xs[j + 16] / d);
        out[1 + j] = (lo & 0x0f) | ((hi & 0x0f) << 4);
    }
    Ok(out)
}

/// Quantize and pack `vals` (`vals.len() % 32 == 0`) into contiguous block-32 MXFP4 bytes.
pub fn pack_mxfp4(vals: &[f32]) -> Result<Vec<u8>> {
    if !vals.len().is_multiple_of(MXFP4_BLOCK_ELEMS) {
        bail!(
            "pack_mxfp4: length {} is not a multiple of {MXFP4_BLOCK_ELEMS}",
            vals.len()
        );
    }
    let n_blocks = vals.len() / MXFP4_BLOCK_ELEMS;
    let mut out = Vec::with_capacity(n_blocks * MXFP4_BLOCK_BYTES);
    for chunk in vals.chunks_exact(MXFP4_BLOCK_ELEMS) {
        let arr: &[f32; MXFP4_BLOCK_ELEMS] = chunk.try_into().expect("chunk len 32");
        out.extend_from_slice(&pack_block(arr)?);
    }
    Ok(out)
}

/// Convenience helper: dequantize a single packed MXFP4 block back to 32 f32 values.
pub fn unpack_block(blk: &[u8; MXFP4_BLOCK_BYTES]) -> [f32; MXFP4_BLOCK_ELEMS] {
    let d = e8m0_half(blk[0]);
    let mut out = [0.0f32; MXFP4_BLOCK_ELEMS];
    for j in 0..16 {
        let q = blk[1 + j];
        out[j] = MXFP4_KVALUES[(q & 0x0f) as usize] as f32 * d;
        out[j + 16] = MXFP4_KVALUES[(q >> 4) as usize] as f32 * d;
    }
    out
}

/// Sanity check helper for tests: positive magnitude table matches `MXFP4_KVALUES[0..8]`.
#[allow(dead_code)]
fn _kvalues_consistent() -> bool {
    (0..8).all(|i| POS_KVALUES[i] == MXFP4_KVALUES[i] as f32)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::inkling2::dequant::mxfp4;

    #[test]
    fn roundtrip_matches_dequant_mxfp4_and_subnormals() {
        assert!(_kvalues_consistent());

        // 1. Exact roundtrip of every E2M1 code across normal & subnormal E8M0 scales (e = 0, 1, 2, 127, 128, 200)
        for e in [0u8, 1, 2, 64, 127, 128, 200] {
            let d = e8m0_half(e);
            let mut blk_in = [0.0f32; 32];
            for i in 0..16 {
                blk_in[i] = MXFP4_KVALUES[i] as f32 * d;
                blk_in[i + 16] = MXFP4_KVALUES[15 - i] as f32 * d;
            }
            let packed = pack_mxfp4(&blk_in).unwrap();
            assert_eq!(packed.len(), MXFP4_BLOCK_BYTES);
            assert_eq!(packed[0], e, "exponent mismatch for e={e}");
            let deq = mxfp4(&packed, 32).unwrap();
            assert_eq!(deq.len(), 32);
            for i in 0..32 {
                assert_eq!(
                    deq[i], blk_in[i],
                    "exact roundtrip mismatch at e={e}, i={i}: got {} want {}",
                    deq[i], blk_in[i]
                );
            }
            let single = unpack_block(packed.as_slice().try_into().unwrap());
            assert_eq!(single.as_slice(), deq.as_slice());
        }

        // 2. All-zero block (including -0.0) packs to exact zeros
        let mut zeros = [0.0f32; 32];
        zeros[5] = -0.0;
        let pz = pack_mxfp4(&zeros).unwrap();
        assert_eq!(pz, vec![0u8; MXFP4_BLOCK_BYTES]);
        assert_eq!(mxfp4(&pz, 32).unwrap(), vec![0.0f32; 32]);

        // 3. Round-to-nearest-even tie-breaking at exact midpoints (with e=128 => d=1.0, max=12.0)
        let mut ties = [0.0f32; 32];
        ties[0] = 12.0; // pins e=128 (d=1.0)
        ties[1] = 0.5;  // -> 0.0 (even code 0)
        ties[2] = 1.5;  // -> 2.0 (even code 2)
        ties[3] = 2.5;  // -> 2.0 (even code 2)
        ties[4] = 3.5;  // -> 4.0 (even code 4)
        ties[5] = 5.0;  // -> 4.0 (even code 4)
        ties[6] = 7.0;  // -> 8.0 (even code 6)
        ties[7] = 10.0; // -> 8.0 (even code 6)
        ties[8] = -5.0; // -> -4.0 (even code 4 + sign)
        let pt = pack_mxfp4(&ties).unwrap();
        let dt = mxfp4(&pt, 32).unwrap();
        assert_eq!(&dt[0..9], &[12.0, 0.0, 2.0, 2.0, 4.0, 4.0, 8.0, 8.0, -4.0]);

        // 4. Multi-block quantization RMSE bound on smooth wave weights
        let vals: Vec<f32> = (0..256).map(|i| ((i as f32) * 0.37).sin() * 2.5).collect();
        let packed = pack_mxfp4(&vals).unwrap();
        let deq = mxfp4(&packed, vals.len()).unwrap();
        let mse: f64 = vals.iter().zip(&deq).map(|(a, b)| ((*a - *b) as f64).powi(2)).sum::<f64>() / vals.len() as f64;
        let rms_ref: f64 = (vals.iter().map(|a| (*a as f64).powi(2)).sum::<f64>() / vals.len() as f64).sqrt();
        let rel_rmse = mse.sqrt() / rms_ref;
        assert!(rel_rmse < 0.16, "relative RMSE {rel_rmse:.4} exceeded MXFP4 bound");

        // 5. Reject invalid lengths and NaN/Inf cleanly
        assert!(pack_mxfp4(&[1.0; 31]).is_err());
        let mut nan_blk = [0.0f32; 32];
        nan_blk[7] = f32::NAN;
        assert!(pack_mxfp4(&nan_blk).is_err());
        nan_blk[7] = f32::INFINITY;
        assert!(pack_mxfp4(&nan_blk).is_err());

        // 6. Extreme finite values (f32::MAX / -f32::MAX / 3.0e38) clamp at e=252 and stay finite
        let mut huge = [0.0f32; 32];
        huge[0] = f32::MAX;
        huge[1] = -f32::MAX;
        huge[2] = 3.0e38;
        huge[3] = -3.0e38;
        let ph = pack_mxfp4(&huge).unwrap();
        assert_eq!(ph[0], 252, "e8m0 exponent must clamp at 252 to avoid f32 overflow");
        let dh = mxfp4(&ph, 32).unwrap();
        assert!(dh.iter().all(|v| v.is_finite()), "dequantized f32::MAX block must stay finite");
        assert!(dh[0] > 2.5e38 && dh[1] < -2.5e38);

        // 7. High-precision tensor preservation policy
        assert!(keep_high_precision_tensor("blk.11.reasoning.attn_norm.weight"));
        assert!(keep_high_precision_tensor("blk.11.deterministic.attn_output.weight"));
        assert!(keep_high_precision_tensor("output_norm.deterministic.weight"));
        assert!(keep_high_precision_tensor("blk.4.ffn_gate_exps.bias"));
        assert!(!keep_high_precision_tensor("blk.4.ffn_gate_exps.weight"));
    }
}
