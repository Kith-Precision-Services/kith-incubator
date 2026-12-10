// SPDX-License-Identifier: Apache-2.0
//! Clean-room Vulkan test/benchmark utilities (deterministic seeding, tolerance compare, SHA-256, timing).

use serde::Serialize;
use sha2::{Digest, Sha256};

/// Standard SPIR-V binary magic word.
pub const SPIRV_MAGIC: u32 = 0x0723_0203;

/// Process exit code when a device capability check refuses a run.
pub const EXIT_REFUSED: u8 = 2;

/// Kernel family tag for benchmark metadata.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub enum Family {
    MulMm,
}

/// Deterministic seeded f32 vector in [-1, 1) (LCG, identical on every host).
pub fn seeded(n: usize, seed: u64) -> Vec<f32> {
    let mut s = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
    (0..n)
        .map(|_| {
            s = s.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
            ((s >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
        })
        .collect()
}

/// Hex-encoded SHA-256 digest of a byte slice.
pub fn sha256_hex(bytes: &[u8]) -> String {
    Sha256::digest(bytes).iter().map(|b| format!("{b:02x}")).collect()
}

/// Numeric comparison summary between a device output and a CPU reference.
#[derive(Debug, Clone, Serialize)]
pub struct ParityRow {
    pub op: String,
    pub family: Family,
    pub case: String,
    pub shape: String,
    pub n: usize,
    pub max_abs: f64,
    pub max_rel: f64,
    pub tol_rel: f64,
    pub rel_floor: f64,
    pub ok: bool,
    pub spirv_sha256: String,
    pub tile: serde_json::Value,
}

/// (max |d - r|, max |d - r| / max(|r|, floor)) over the output, floor = `floor_frac` * max |r|.
pub fn compare(dev: &[f32], reference: &[f64], floor_frac: f64) -> (f64, f64) {
    if dev.len() != reference.len() {
        return (f64::INFINITY, f64::INFINITY);
    }
    let scale = reference.iter().filter(|r| r.is_finite()).fold(0.0f64, |m, r| m.max(r.abs()));
    let floor = (floor_frac * scale).max(1e-12);
    dev.iter().zip(reference).fold((0.0f64, 0.0f64), |(ma, mr), (d, r)| {
        let d = *d as f64;
        if !d.is_finite() || !r.is_finite() {
            return (f64::INFINITY, f64::INFINITY);
        }
        let a = (d - r).abs();
        (ma.max(a), mr.max(a / r.abs().max(floor)))
    })
}
