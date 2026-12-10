//! matmul_bf16u16_f32: the microbenchmark inner kernel matched to gpu-host's silicon.
//!
//! RADV on GFX1151 does not advertise VK_KHR_shader_bfloat16, so the bf16 kernel (matmul_bf16_fp32) keeps its
//! refusal there (bench::dtype_refusal). This kernel reads its bf16 weights as a uint16 storage buffer, widens each value
//! exactly to f32 (`uintBitsToFloat(uint(x) << 16)`), and accumulates FMA in f32. It needs only storageBuffer16BitAccess,
//! and is refused by name where that is absent. Its GLSL is our own (src/vk/shaders).
//!
//! Three things live here, each defined once: `kernel_select` (device features -> kernel, pure), the CPU f32 reference
//! (the same FMA order as the shader, so parity is read at 1e-6 relative), and `bench`, the microbenchmark microbench at its
//! real shapes, which proves parity on the device it times before it times anything. A timing is read on RADV only; a
//! MoltenVK run is `--local-shape`, labelled shape-only, and never stands as the number.

use super::arena::{DeviceArena, Residency};
use super::util::EXIT_REFUSED;
use super::device::{Gpu, VkRes};
use super::gtt::{gtt_read, GttPeak, DRM_ROOT};
use super::util::{sha256_hex, Family};
use super::util::{compare, seeded, ParityRow};
use super::pipeline::{Kernel, KernelSpec};
use super::probe::{silicon_caps, SiliconCaps};
use super::timestamp::GpuTimer;
use crate::core::Life;
use serde::Serialize;
use serde_json::{json, Value};
use std::path::Path;
use std::time::Instant;

/// The kernel's name in the build's SPIR-V table (build.rs).
pub const KERNEL: &str = "matmul_bf16u16_f32";
/// The bf16 kernel: chosen only where the silicon carries bf16, refused elsewhere.
pub const PINNED_BF16: &str = "matmul_bf16_fp32";
/// Push {M, N, K, batches}, four u32.
pub const PUSH_BYTES: u32 = 16;
/// Outputs a workgroup in M and in N (local 16 x 16, 4 x 4 a thread).
pub const TILE: u32 = 64;
/// The parity bound: relative, per element, against the CPU f32 reference.
pub const TOL_REL: f64 = 1e-6;

/// What `kernel_select` chose, and why, in words a reader can check against the device's own read.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct Selected {
    pub kernel: &'static str,
    pub why: String,
}

/// The one selection of its bf16 matmul kernel: device features -> kernel. Pure, so every feature set is a test.
///
/// - VK_KHR_shader_bfloat16 with shaderBFloat16Type: the matmul_bf16_fp32.
/// - else storageBuffer16BitAccess: matmul_bf16u16_f32 (RADV GFX1151 and MoltenVK both land here).
/// - else neither: refused, both refusals named. Nothing falls back silently.
pub fn kernel_select(caps: &SiliconCaps) -> Result<Selected, String> {
    let bf16 = caps.bf16_refusal();
    if bf16.is_none() {
        return Ok(Selected { kernel: PINNED_BF16, why: format!("{} advertises VK_KHR_shader_bfloat16 and shaderBFloat16Type", caps.device) });
    }
    match caps.storage16_refusal() {
        None => Ok(Selected {
            kernel: KERNEL,
            why: format!(
                "{} has no bf16 type (VK_KHR_shader_bfloat16 {}) and advertises storageBuffer16BitAccess: bf16 read as uint16, widened exactly, FMA in f32",
                caps.device,
                if caps.bf16_extension { "present without shaderBFloat16Type" } else { "absent" }
            ),
        }),
        Some(s16) => Err(format!("{KERNEL} refused: {s16}; {PINNED_BF16} refused: {}", bf16.unwrap_or_default())),
    }
}

/// The exact widening the shader does: bf16's bits are f32's high half.
pub fn widen(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

/// The push block, std430: M, N, K, batches.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct Dims {
    pub m: u32,
    pub n: u32,
    pub k: u32,
    pub batches: u32,
}

impl Dims {
    pub fn push(&self) -> Vec<u8> {
        [self.m, self.n, self.k, self.batches].iter().flat_map(|x| x.to_le_bytes()).collect()
    }

    pub fn groups(&self) -> [u32; 3] {
        [self.m.div_ceil(TILE), self.n.div_ceil(TILE), self.batches]
    }

    /// 2 M N K a batch: one multiply and one add an FMA.
    pub fn flops(&self) -> f64 {
        2.0 * self.m as f64 * self.n as f64 * self.k as f64 * self.batches as f64
    }
}

/// The CPU f32 reference, in the shader's order: D[b, n, m] = fma over k ascending from 0, of widen(A[b, m, k]) and
/// B[b, n, k], each FMA fused (`f32::mul_add`).
pub fn reference(a_bits: &[u16], b: &[f32], d: Dims) -> Vec<f32> {
    let (m, n, k) = (d.m as usize, d.n as usize, d.k as usize);
    let mut out = vec![0f32; d.batches as usize * m * n];
    for bt in 0..d.batches as usize {
        let (a, bb) = (&a_bits[bt * m * k..(bt + 1) * m * k], &b[bt * n * k..(bt + 1) * n * k]);
        for row in 0..n {
            for col in 0..m {
                let mut acc = 0f32;
                for kk in 0..k {
                    acc = widen(a[col * k + kk]).mul_add(bb[row * k + kk], acc);
                }
                out[bt * m * n + row * m + col] = acc;
            }
        }
    }
    out
}

/// The kernel's SPIR-V and its pipeline description.
pub fn spec() -> Result<(KernelSpec, String), String> {
    let bytes = super::spv::MATMUL_BF16U16_F32;
    let words: Vec<u32> = bytes.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
    Ok((
        KernelSpec {
            name: KERNEL.into(),
            spirv: words,
            entry: "main".into(),
            bindings: 3,
            push_size: PUSH_BYTES,
            spec: Vec::new(),
            required_subgroup: 0,
            full_subgroups: false,
        },
        sha256_hex(bytes),
    ))
}

/// The open device may build this kernel: storageBuffer16BitAccess enabled, else the named refusal.
pub fn device_refusal(gpu: &Gpu) -> Option<String> {
    (!gpu.storage_buffer16).then(|| format!("{KERNEL} refused: {} has no storageBuffer16BitAccess enabled (VK_KHR_16bit_storage)", gpu.name))
}

fn u16_bytes(v: &[u16]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn f32_bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

/// One dispatch on the device: A's bits, B, the dims; the output read back. The output is NaN-filled first, so an
/// unwritten entry reads as a miss.
pub fn run_device(gpu: &Gpu, a_bits: &[u16], b: &[f32], d: Dims) -> VkRes<Vec<f32>> {
    if let Some(why) = device_refusal(gpu) {
        return Err(why);
    }
    let (s, _) = spec()?;
    let k = Kernel::new(gpu, &s)?;
    let out_bytes = (d.batches * d.m * d.n) as u64 * 4;
    let need = (a_bits.len() * 2 + b.len() * 4) as u64 + out_bytes + 3 * 1024;
    let mut arena = DeviceArena::new(gpu, "matmul_bf16u16_f32", need.max(1 << 16))?;
    let ab = arena.upload("a", &u16_bytes(a_bits))?;
    let bb = arena.upload("b", &f32_bytes(b))?;
    let db = arena.alloc("d", out_bytes, Life::Step)?;
    arena.write_bytes(&db, &vec![0xFFu8; out_bytes as usize]);
    let r = k.dispatch(&[&ab, &bb, &db], &d.push(), d.groups());
    let dev = r.map(|_| arena.read_f32(&db, out_bytes as usize / 4));
    for buf in [ab, bb, db] {
        arena.free(buf)?;
    }
    dev
}

/// The parity fixtures: the R-fixture shapes the f32 matmul walks (parity.rs: ragged, batched, a 64-multiple, an
/// unaligned K), then slices of its own layers at their true K (o_proj 3072, gate_up 2304, down 1152) and a few rows.
pub const FIXTURES: [(&str, Dims); 7] = [
    ("s-tile ragged", Dims { m: 37, n: 21, k: 45, batches: 1 }),
    ("batched", Dims { m: 64, n: 40, k: 96, batches: 2 }),
    ("m-tile ragged", Dims { m: 130, n: 70, k: 72, batches: 1 }),
    ("aligned", Dims { m: 64, n: 33, k: 128, batches: 1 }),
    ("o_proj slice (K 3072)", Dims { m: 2304, n: 7, k: 3072, batches: 1 }),
    ("gate_up slice (K 2304)", Dims { m: 2304, n: 5, k: 2304, batches: 1 }),
    ("down slice (K 1152)", Dims { m: 2304, n: 9, k: 1152, batches: 1 }),
];

/// bf16's edges (signed zeros, the smallest and largest subnormals, the smallest normal, the largest finite, a value
/// with every mantissa bit), the fixture under tests/fixtures/, and the pin it is held to there.
pub const EDGES_FILE: &str = "bf16u16_edges.txt";
pub const EDGES_FIXTURE: &str = "# bf16's edges, written into A of every matmul_bf16u16_f32 parity fixture (vk::bf16u16::fixture_a), so the exact widening\n# uintBitsToFloat(uint(x) << 16) is read at its edges on the device as well as on the CPU. One bf16 bit pattern a line,\n# hex, then what it is. Pinned in SHA256SUMS beside it; the kernel test refuses a file that does not match its pin.\n0x0000 +0\n0x8000 -0\n0x0001 smallest positive subnormal (2^-133)\n0x8001 smallest negative subnormal\n0x007f largest positive subnormal\n0x807f largest negative subnormal\n0x0080 smallest positive normal (2^-126)\n0x7f7f largest finite\n0x3fff every mantissa bit (1.9921875)\n0xbf80 -1\n";
pub const FIXTURE_SUMS: &str = "8a24d2cfc0c892bf0dc30da0f67a98ce341fb07202fc61b9fd6bc48916891822  bf16u16_edges.txt\n";

/// The pinned sha256 of `file` in a SHA256SUMS text (`<hex>  <name>`), or None when it is not pinned.
pub fn pinned_sha(sums: &str, file: &str) -> Option<String> {
    sums.lines().find_map(|l| {
        let (sha, name) = l.trim().split_once(char::is_whitespace)?;
        (name.trim().trim_start_matches('*') == file).then(|| sha.to_ascii_lowercase())
    })
}

/// The edge fixture's bit patterns, read only when the fixture matches its pin; any other line is refused by name.
pub fn edges_from(text: &str, sums: &str) -> Result<Vec<u16>, String> {
    let pin = pinned_sha(sums, EDGES_FILE).ok_or_else(|| format!("{EDGES_FILE} is not pinned in SHA256SUMS"))?;
    let got = sha256_hex(text.as_bytes());
    if got != pin {
        return Err(format!("{EDGES_FILE}: sha256 {got} is not its pin {pin} (SHA256SUMS)"));
    }
    let mut out = Vec::new();
    for l in text.lines().map(str::trim).filter(|l| !l.is_empty() && !l.starts_with('#')) {
        let hex = l.split_whitespace().next().unwrap_or_default();
        let bits = hex.strip_prefix("0x").and_then(|h| u16::from_str_radix(h, 16).ok()).ok_or_else(|| format!("{EDGES_FILE}: \"{l}\" is not a bf16 bit pattern"))?;
        out.push(bits);
    }
    if out.is_empty() {
        return Err(format!("{EDGES_FILE}: no edge"));
    }
    Ok(out)
}

/// A's bits for a fixture: its values through bf16, with the pinned edge fixture written in (one every 13 entries), so
/// the widening is read at its edges on the device too.
pub fn fixture_a(n: usize, seed: u64) -> Result<Vec<u16>, String> {
    let mut a: Vec<u16> = seeded(n, seed).iter().map(|x| half::bf16::from_f32(*x).to_bits()).collect();
    for (i, edge) in edges_from(EDGES_FIXTURE, FIXTURE_SUMS)?.iter().enumerate() {
        if i * 13 < a.len() {
            a[i * 13] = *edge;
        }
    }
    Ok(a)
}

fn parity_row(case: &str, d: Dims, dev: &[f32], want: &[f64], sha: &str) -> ParityRow {
    // rel against each entry itself (floor 1e-12 absolute): nothing is read against the output's scale.
    let (max_abs, max_rel) = compare(dev, want, 0.0);
    ParityRow {
        op: KERNEL.into(),
        family: Family::MulMm,
        case: case.into(),
        shape: format!("M{} N{} K{} B{}", d.m, d.n, d.k, d.batches),
        n: dev.len(),
        max_abs,
        max_rel,
        tol_rel: TOL_REL,
        rel_floor: 0.0,
        ok: max_rel <= TOL_REL,
        spirv_sha256: sha.into(),
        tile: json!({"local": [16, 16, 1], "tile": [TILE, TILE], "bk": 16, "per_thread": [4, 4]}),
    }
}

/// Parity on the open device, every fixture against the CPU f32 reference; a NaN or infinity on either side is a miss.
pub fn parity(gpu: &Gpu) -> VkRes<Vec<ParityRow>> {
    let (_, sha) = spec()?;
    let mut rows = Vec::new();
    for (case, d) in FIXTURES {
        let a = fixture_a((d.batches * d.m * d.k) as usize, 101 + d.m as u64)?;
        let b = seeded((d.batches * d.n * d.k) as usize, 211 + d.n as u64);
        let dev = run_device(gpu, &a, &b, d)?;
        let want: Vec<f64> = reference(&a, &b, d).iter().map(|x| *x as f64).collect();
        rows.push(parity_row(case, d, &dev, &want, &sha));
    }
    Ok(rows)
}

/// M1's dX parity on the open device: the kernel on transpose_bits(A) against reference_dx, read off A untransposed.
pub fn parity_dx(gpu: &Gpu) -> VkRes<Vec<ParityRow>> {
    let (_, sha) = spec()?;
    let mut rows = Vec::new();
    for (case, f) in DX_FIXTURES {
        let a = fixture_a((f.batches * f.m * f.k) as usize, 307 + f.k as u64)?;
        let dy = seeded((f.batches * f.n * f.m) as usize, 401 + f.n as u64);
        let dev = run_device(gpu, &transpose_bits(&a, f), &dy, dx_dims(f))?;
        let want: Vec<f64> = reference_dx(&a, &dy, f).iter().map(|x| *x as f64).collect();
        rows.push(parity_row(case, dx_dims(f), &dev, &want, &sha));
    }
    Ok(rows)
}

/// One timed shape, at its real dims.
#[derive(Debug, Clone, Copy, Serialize, PartialEq, Eq)]
pub struct Shape {
    pub label: &'static str,
    /// What the rows are: T tokens through o_proj, or the rows one expert sees (the mean 8T/128, or the cap T).
    pub rows: &'static str,
    pub dims: Dims,
}

const fn shape(label: &'static str, rows: &'static str, m: u32, n: u32, k: u32) -> Shape {
    Shape { label, rows, dims: Dims { m, n, k, batches: 1 } }
}

/// Its real shapes (reference spec "Its shape"; architecture spec M1), never small. o_proj (wo_ud) is
/// [hidden 2304, 24 heads x 128 = 3072]; an expert's gate_up is [2304, 2304] and down [2304, 1152]. T = 512, 2k and 8k
/// (M1's T). Top-8 of 128 routed: an expert sees 8T/128 rows on the mean, and at the routed-row cap it sees T (every
/// token's top-8 holds it once). The cap is benched, not the mean alone (bench at the real size).
pub const PLAN: [Shape; 10] = [
    shape("o_proj T512", "T = 512 tokens", 2304, 512, 3072),
    shape("o_proj T2k", "T = 2048 tokens", 2304, 2048, 3072),
    shape("o_proj T8k", "T = 8192 tokens", 2304, 8192, 3072),
    shape("gate_up mean T8k", "8T/128 = 512 rows (mean, T 8k)", 2304, 512, 2304),
    shape("gate_up cap T2k", "T = 2048 rows (routed-row cap)", 2304, 2048, 2304),
    shape("gate_up cap T8k", "T = 8192 rows (routed-row cap)", 2304, 8192, 2304),
    shape("down mean T8k", "8T/128 = 512 rows (mean, T 8k)", 2304, 512, 1152),
    shape("down cap T2k", "T = 2048 rows (routed-row cap)", 2304, 2048, 1152),
    shape("down cap T8k", "T = 8192 rows (routed-row cap)", 2304, 8192, 1152),
    // the dense mean block one MoE layer runs at T 8k: 8 experts' mean rows through gate_up, as one tall matmul
    shape("gate_up 8 x mean T8k", "8 x 512 = 4096 rows (a layer's top-8 mean, stacked)", 2304, 4096, 2304),
];

/// Which plan `kernel-bench` times: M0's (the default and unchanged) or M1's expert pass.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Plan {
    M0,
    M1,
}

impl Plan {
    /// `--plan`'s word; any other is refused by name.
    pub fn parse(word: &str) -> Result<Plan, String> {
        match word {
            "m0" => Ok(Plan::M0),
            "m1" => Ok(Plan::M1),
            other => Err(format!("kernel-bench --plan {other}: the plans are m0 and m1")),
        }
    }

    pub fn shapes(self) -> &'static [Shape] {
        match self {
            Plan::M0 => &PLAN,
            Plan::M1 => &M1_PLAN,
        }
    }
}

/// M1's experts: 128, top-8 routed. Its expert weights are [E, out, in]: gate_up [128, 2304, 2304], down [128, 2304, 1152].
pub const M1_EXPERTS: u32 = 128;
pub const M1_TOP_K: u32 = 8;
/// M1's T (architecture spec M1).
pub const M1_T: [u32; 3] = [512, 2048, 8192];

/// What M1 does not bench, said by name in every M1 read: the 3-D expert LoRA's dA and dB.
pub const M1_OWED: &str = "M1 OWED: expert LoRA dA/dB (expert LoRA off until the witness, P5a)";

const fn m1(label: &'static str, rows: &'static str, m: u32, k: u32, t: u32) -> Shape {
    // 8 x T routed rows spread over the 128 experts, batched: each expert's matmul sees 8T/128 rows
    Shape { label, rows, dims: Dims { m, n: M1_TOP_K * t / M1_EXPERTS, k, batches: M1_EXPERTS } }
}

/// The backward's dX for a forward D[n, m] = B[n, k] . A[m, k]^T: dX[n, k] = dY[n, m] . A[m, k], which is the same
/// kernel on the transposed operand (A^T, [k, m]): M and K swap, the rows and the batches stay.
pub const fn dx_dims(fwd: Dims) -> Dims {
    Dims { m: fwd.k, n: fwd.n, k: fwd.m, batches: fwd.batches }
}

const fn m1_dx(label: &'static str, rows: &'static str, m: u32, k: u32, t: u32) -> Shape {
    let f = m1(label, rows, m, k, t);
    Shape { label, rows, dims: dx_dims(f.dims) }
}

/// M1's shapes: 8 x T routed rows through gate_up [128, 2304, 2304] and down [128, 2304, 1152], at T =
/// 512, 2k and 8k, the forward and the dX backward (the same kernel on the transposed operand), batched over the 128
/// experts, 8T/128 rows each.
pub const M1_PLAN: [Shape; 12] = [
    m1("m1 gate_up fwd T512", "8T = 4096 routed rows, 32 an expert x 128", 2304, 2304, 512),
    m1_dx("m1 gate_up dX T512", "8T = 4096 routed rows, 32 an expert x 128 (A transposed)", 2304, 2304, 512),
    m1("m1 down fwd T512", "8T = 4096 routed rows, 32 an expert x 128", 2304, 1152, 512),
    m1_dx("m1 down dX T512", "8T = 4096 routed rows, 32 an expert x 128 (A transposed)", 2304, 1152, 512),
    m1("m1 gate_up fwd T2k", "8T = 16384 routed rows, 128 an expert x 128", 2304, 2304, 2048),
    m1_dx("m1 gate_up dX T2k", "8T = 16384 routed rows, 128 an expert x 128 (A transposed)", 2304, 2304, 2048),
    m1("m1 down fwd T2k", "8T = 16384 routed rows, 128 an expert x 128", 2304, 1152, 2048),
    m1_dx("m1 down dX T2k", "8T = 16384 routed rows, 128 an expert x 128 (A transposed)", 2304, 1152, 2048),
    m1("m1 gate_up fwd T8k", "8T = 65536 routed rows, 512 an expert x 128", 2304, 2304, 8192),
    m1_dx("m1 gate_up dX T8k", "8T = 65536 routed rows, 512 an expert x 128 (A transposed)", 2304, 2304, 8192),
    m1("m1 down fwd T8k", "8T = 65536 routed rows, 512 an expert x 128", 2304, 1152, 8192),
    m1_dx("m1 down dX T8k", "8T = 65536 routed rows, 512 an expert x 128 (A transposed)", 2304, 1152, 8192),
];

/// A's bits transposed per batch: A[b, m, k] -> A^T[b, k, m], for the dX backward on the same kernel.
pub fn transpose_bits(a: &[u16], fwd: Dims) -> Vec<u16> {
    let (m, k) = (fwd.m as usize, fwd.k as usize);
    let mut out = vec![0u16; a.len()];
    for bt in 0..fwd.batches as usize {
        let (src, dst) = (&a[bt * m * k..(bt + 1) * m * k], &mut out[bt * m * k..(bt + 1) * m * k]);
        for row in 0..m {
            for col in 0..k {
                dst[col * m + row] = src[row * k + col];
            }
        }
    }
    out
}

/// The CPU dX reference, read straight off the forward's A (no transpose): dX[b, n, i] = fma over o ascending of
/// widen(A[b, o, i]) and dY[b, n, o]. The kernel on transpose_bits(A) must read it exactly.
pub fn reference_dx(a_bits: &[u16], dy: &[f32], fwd: Dims) -> Vec<f32> {
    let (m, n, k) = (fwd.m as usize, fwd.n as usize, fwd.k as usize);
    let mut out = vec![0f32; fwd.batches as usize * n * k];
    for bt in 0..fwd.batches as usize {
        let (a, g) = (&a_bits[bt * m * k..(bt + 1) * m * k], &dy[bt * n * m..(bt + 1) * n * m]);
        for row in 0..n {
            for i in 0..k {
                let mut acc = 0f32;
                for o in 0..m {
                    acc = widen(a[o * k + i]).mul_add(g[row * m + o], acc);
                }
                out[bt * n * k + row * k + i] = acc;
            }
        }
    }
    out
}

/// The dX parity fixtures, as forward dims: a batched ragged case and slices of its expert layers at their true dims.
pub const DX_FIXTURES: [(&str, Dims); 3] = [
    ("dX batched ragged", Dims { m: 96, n: 7, k: 80, batches: 3 }),
    ("dX gate_up slice (out 2304, in 2304)", Dims { m: 2304, n: 3, k: 2304, batches: 1 }),
    ("dX down slice (out 2304, in 1152)", Dims { m: 2304, n: 5, k: 1152, batches: 1 }),
];

/// The bytes a timed shape holds: A (bf16), B and D (f32), each over every batch.
pub fn shape_bytes(d: Dims) -> (u64, u64, u64) {
    let b = d.batches as u64;
    (b * (d.m * d.k) as u64 * 2, b * (d.n * d.k) as u64 * 4, b * (d.m * d.n) as u64 * 4)
}

pub const WARMUP: usize = 3;
pub const REPS: usize = 20;
/// After a shape is timed and its held read taken, its buffers stay held this long before they are freed, so the on-box
/// watchdog (a sample every 0.1 s) samples every shape while its buffers are on the card. Outside the timed reps: it moves
/// no number.
pub const WATCH_DWELL_MS: u64 = 400;
// the dwell outlasts at least three of the watchdog's 0.1 s polls
const _: () = assert!(WATCH_DWELL_MS >= 300);

/// The torch rocm baseline beside each shape, where the run plan holds one. It holds none at a single kernel's shape: its
/// M2 baseline is its whole step (105.9 s a group of 8, peak 107.9 GiB, L3 torch rocm), and M1 reads torch on the same
/// box. Said beside every number, never invented.
pub const BASELINE_NOTE: &str = "The run plan holds no torch rocm number at a single kernel's shape (its M2 baseline is its whole step: 105.9 s a group of 8, peak 107.9 GiB, L3); none is invented here; M1 reads torch 2.14.1+rocm7.2 on the same box";

/// What a shape's number is timed by: the device's clock (vkCmdWriteTimestamp x timestampPeriod).
pub const TIMER: &str = "gpu_timestamp";

#[derive(Debug, Clone, Serialize)]
pub struct Read {
    pub shape: Shape,
    pub flops: f64,
    pub reps: usize,
    /// TIMER: the number is the GPU timestamp read, the host wall is printed beside it.
    pub timer: &'static str,
    /// One dispatch by GPU timestamps, sorted: the number.
    pub gpu_ms: Vec<f64>,
    pub median_ms: f64,
    pub min_ms: f64,
    /// flops / median GPU time.
    pub gflops_median: f64,
    pub gflops_best: f64,
    /// Wall of the same dispatches with their submit and fence wait, sorted: beside the number, never the number.
    pub wall_ms: Vec<f64>,
    pub wall_median_ms: f64,
    pub wall_min_ms: f64,
    pub buffers_bytes: u64,
    /// Where those buffers lived while this process held them, and what the card's memory grew by.
    pub held: Held,
    pub torch_rocm_baseline: Option<f64>,
}

fn median(sorted: &[f64]) -> f64 {
    let n = sorted.len();
    match n {
        0 => f64::NAN,
        _ if n % 2 == 1 => sorted[n / 2],
        _ => (sorted[n / 2 - 1] + sorted[n / 2]) / 2.0,
    }
}

/// The card's VRAM and GTT used, read from sysfs (the card the GTT read finds), or None off amdgpu (the Mac).
fn card_used() -> Option<(String, u64, u64)> {
    let g = gtt_read()?;
    let vram = std::fs::read_to_string(Path::new(DRM_ROOT).join(&g.card).join("device/mem_info_vram_used")).ok()?.trim().parse().ok()?;
    Some((g.card, vram, g.used))
}

/// Where a timed shape's buffers lived, read by this process while it held them (microbenchmark, by process): the arena's
/// residency (on gpu-host heap 1, VRAM: RADV's DEVICE_LOCAL heap through a DEVICE_LOCAL | HOST_VISIBLE | HOST_COHERENT type,
/// counted in mem_info_vram_used), and the card's VRAM + GTT used at the bench's baseline (before this process allocated
/// anything) and with this shape's buffers held, every one of them touched by the timed dispatches. VRAM is where they
/// live; GTT is read beside it as the overflow. A previous shape's
/// arena the driver has not finished freeing can only add to the held read, so a true run is never failed by it.
#[derive(Debug, Clone, Serialize)]
pub struct Held {
    pub heap: u32,
    pub heap_size: u64,
    /// The heap is DEVICE_LOCAL (VRAM), from the arena's residency plan.
    pub vram: bool,
    /// The residency in words: "heap 1 VRAM (...); GTT read as the overflow: ...".
    pub residency: String,
    pub heap_flags: String,
    pub memory_flags: String,
    pub card: Option<String>,
    pub vram_before: Option<u64>,
    pub gtt_before: Option<u64>,
    pub vram_held: Option<u64>,
    pub gtt_held: Option<u64>,
    /// (VRAM + GTT) held minus the baseline: what the card carried for this process while it held the buffers.
    pub grew_bytes: Option<i64>,
    /// VRAM held minus its baseline: where the buffers live.
    pub vram_grew_bytes: Option<i64>,
    /// GTT held minus its baseline: the overflow, read.
    pub gtt_overflow_bytes: Option<i64>,
}

fn held(gpu: &Gpu, r: &Residency, before: &Option<(String, u64, u64)>, now: Option<(String, u64, u64)>) -> Held {
    let mt = gpu.memory.memory_types[r.memory_type as usize];
    let heap = gpu.memory.memory_heaps[r.heap as usize];
    let diff = |f: fn(&(String, u64, u64)) -> u64| match (before, &now) {
        (Some(b), Some(n)) => Some(f(n) as i64 - f(b) as i64),
        _ => None,
    };
    Held {
        heap: r.heap,
        heap_size: heap.size,
        vram: r.vram,
        residency: r.describe(),
        vram_grew_bytes: diff(|c| c.1),
        gtt_overflow_bytes: diff(|c| c.2),
        heap_flags: format!("{:?}", heap.flags),
        memory_flags: format!("{:?}", mt.property_flags),
        card: now.as_ref().map(|c| c.0.clone()),
        vram_before: before.as_ref().map(|c| c.1),
        gtt_before: before.as_ref().map(|c| c.2),
        vram_held: now.as_ref().map(|c| c.1),
        gtt_held: now.as_ref().map(|c| c.2),
        grew_bytes: diff(|c| c.1 + c.2),
    }
}

/// The device's whole memory table, heaps and types, as the driver reports it: the residency plan read beside it.
fn memory_table(gpu: &Gpu) -> Value {
    let m = &gpu.memory;
    json!({
        "heaps": m.memory_heaps[..m.memory_heap_count as usize].iter().enumerate()
            .map(|(i, h)| json!({"heap": i, "size": h.size, "flags": format!("{:?}", h.flags)})).collect::<Vec<_>>(),
        "types": m.memory_types[..m.memory_type_count as usize].iter().enumerate()
            .map(|(i, t)| json!({"type": i, "heap": t.heap_index, "flags": format!("{:?}", t.property_flags)})).collect::<Vec<_>>(),
    })
}

fn time_shape(gpu: &Gpu, k: &Kernel, timer: &GpuTimer, s: Shape, baseline: &Option<(String, u64, u64)>) -> VkRes<Read> {
    let d = s.dims;
    let (a_bytes, b_bytes, d_bytes) = shape_bytes(d);
    let total = a_bytes + b_bytes + d_bytes;
    let mut arena = DeviceArena::new(gpu, "kernel-bench", total + (1 << 16))?;
    // bf16 1.0 (0x3f80) and f32 1.0: the values do not move a timing
    let a = arena.alloc("a", a_bytes, Life::Step)?;
    arena.write_bytes(&a, &[0x80, 0x3f].repeat((a_bytes / 2) as usize));
    let b = arena.alloc("b", b_bytes, Life::Step)?;
    arena.write_bytes(&b, &1f32.to_le_bytes().repeat((b_bytes / 4) as usize));
    let o = arena.alloc("d", d_bytes, Life::Step)?;
    let (mut wall, mut gpu_ms) = (Vec::with_capacity(REPS), Vec::with_capacity(REPS));
    let mut fell = None;
    for i in 0..WARMUP + REPS {
        let t = Instant::now();
        match k.dispatch_timed(&[&a, &b, &o], &d.push(), d.groups(), timer) {
            Err(e) => {
                fell = Some(e);
                break;
            }
            Ok(g) if i >= WARMUP => {
                wall.push(t.elapsed().as_secs_f64() * 1e3);
                gpu_ms.push(g);
            }
            Ok(_) => {}
        }
    }
    // every entry is K (1.0 x 1.0, K times): a timing on a kernel that wrote nothing is not read
    let probe = arena.read_f32(&o, 1)[0];
    let held = held(gpu, &arena.residency, baseline, card_used());
    std::thread::sleep(std::time::Duration::from_millis(WATCH_DWELL_MS));
    for buf in [a, b, o] {
        arena.free(buf)?;
    }
    if let Some(e) = fell {
        return Err(e);
    }
    if probe != d.k as f32 {
        return Err(format!("{}: D[0] read {probe}, not K = {}; the timing is not read", s.label, d.k));
    }
    if let Some(bad) = gpu_ms.iter().find(|g| !(g.is_finite() && **g > 0.0)) {
        return Err(format!("{}: a GPU timestamp read {bad} ms; the timing is not read", s.label));
    }
    wall.sort_by(|x, y| x.total_cmp(y));
    gpu_ms.sort_by(|x, y| x.total_cmp(y));
    let (med, min) = (median(&gpu_ms), gpu_ms[0]);
    let flops = d.flops();
    Ok(Read {
        shape: s,
        flops,
        reps: REPS,
        timer: TIMER,
        median_ms: med,
        min_ms: min,
        gflops_median: flops / (med * 1e-3) / 1e9,
        gflops_best: flops / (min * 1e-3) / 1e9,
        gpu_ms,
        wall_median_ms: median(&wall),
        wall_min_ms: wall[0],
        wall_ms: wall,
        buffers_bytes: total,
        held,
        torch_rocm_baseline: None,
    })
}

pub fn plan_json() -> Value {
    json!({
        "verb": "kernel-bench",
        "milestone": "M0, microbenchmark",
        "kernel": KERNEL,
        "shapes": PLAN,
        "warmup": WARMUP,
        "reps": REPS,
        "watch_dwell_ms": WATCH_DWELL_MS,
        "timer": "every shape by GPU timestamps (vkCmdWriteTimestamp before and after the dispatch, x timestampPeriod); the host wall (submit + fence wait) printed beside, never the number",
        "parity_first": {"fixtures": FIXTURES.iter().map(|(c, d)| json!({"case": c, "dims": d})).collect::<Vec<_>>(), "tol_rel": TOL_REL},
        "guards": [
            "Vulkan BF16 microbenchmark plan",
            "the device is RADV (driverID MESA_RADV, driverName radv); any other driver only with --local-shape, labelled shape-only",
            "storageBuffer16BitAccess (else the named refusal, exit 3)",
            "timestampComputeAndGraphics and timestamp bits on the compute queue (else the named refusal, exit 3)",
            "parity on this device within 1e-6 relative on every fixture before any timing (else exit 1, nothing timed)",
        ],
        "by_process": "the device and driver this process opened, its pid, and the card memory carrying each shape's buffers while held, against the baseline before it allocated anything: on gpu-host the arena is heap 1 VRAM (RADV's DEVICE_LOCAL heap, counted in mem_info_vram_used), GTT read beside it as the overflow",
        "residency": "heap 1 VRAM on gpu-host (vk::arena::residency: DEVICE_LOCAL | HOST_VISIBLE | HOST_COHERENT first), GTT read as the overflow",
        "baseline": BASELINE_NOTE,
    })
}

/// The plan JSON at a plan: M0's as it always was; M1's with its shapes, its dX parity and the OWED line.
pub fn plan_json_for(plan: Plan) -> Value {
    let mut p = plan_json();
    if plan == Plan::M1 {
        p["milestone"] = json!("M1, the expert pass");
        p["plan"] = json!(plan);
        p["shapes"] = json!(M1_PLAN);
        p["parity_dx"] = json!({"fixtures": DX_FIXTURES.iter().map(|(c, d)| json!({"case": c, "forward": d, "dx": dx_dims(*d)})).collect::<Vec<_>>(), "tol_rel": TOL_REL});
        p["owed"] = json!(M1_OWED);
    }
    p
}

/// The binary's own refusals before anything loads, as one pure fn (a fake device walks it): the driver must be RADV
/// unless `local_shape` names an off-box shape read; the device must carry and have enabled storageBuffer16BitAccess.
/// gpu-host's gate (RELEASED, the heavy lock, MemAvailable) is the bench script's and is not restated here: inside
/// the walk's container the RELEASED pin is not mounted, and the gate has one definition (H3).
/// A device without GPU timestamps (`timestamp`, Gpu::timestamp_refusal) is refused by name: no shape is read by host
/// wall time alone.
pub fn pre_time_guard(
    driver_refusal: Option<String>,
    caps: &SiliconCaps,
    device_storage16: bool,
    device: &str,
    local_shape: bool,
    timestamp: Option<String>,
) -> Option<String> {
    if let Some(why) = driver_refusal {
        if !local_shape {
            return Some(format!("{why}; a timing is read on RADV only (an off-box shape read names --local-shape)"));
        }
    }
    caps.storage16_refusal()
        .or_else(|| (!device_storage16).then(|| format!("{KERNEL} refused: {device} has no storageBuffer16BitAccess enabled (VK_KHR_16bit_storage)")))
        .or(timestamp)
}

/// The terminal mark the bench writes after its last shape: it holds no buffers, so the watchdog leaves it out of its
/// shape count (benchmark shape monitor TERMINAL, pinned by the shape-mark test).
pub const DONE_MARK: &str = "done";

/// The line the on-box watchdog reads (the bench script m0_watch): the stage the bench enters, on stderr, so the watchdog
/// samples per shape and kills a shape past its cap by name.
pub fn shape_mark(label: &str) -> String {
    format!("M0_SHAPE {label}")
}

fn mark_shape(label: &str) {
    eprintln!("{}", shape_mark(label));
}

/// The bench: guards, then parity on the device, then every shape. Returns (exit code, the JSON written to stdout).
pub fn bench(local_shape: bool) -> (u8, Value) {
    bench_plan(local_shape, Plan::M0)
}

/// The bench at a plan: M0 as it always was; M1 adds the dX parity before any timing and says what it owes by name.
pub fn bench_plan(local_shape: bool, plan: Plan) -> (u8, Value) {
    let run = || -> Result<(u8, Value), String> {
        let gpu = Gpu::open()?;
        let caps = silicon_caps(&gpu);
        let driver = format!("{:?}", gpu.driver_id);
        let selected = kernel_select(&caps);
        if let Some(why) = pre_time_guard(gpu.driver_refusal(), &caps, gpu.storage_buffer16, &gpu.name, local_shape, gpu.timestamp_refusal()) {
            return Ok((EXIT_REFUSED, json!({"verb": "kernel-bench", "ok": false, "device": gpu.name, "driver": driver, "refused": why, "silicon": caps})));
        }
        let shape_only = local_shape || gpu.driver_refusal().is_some();
        let gtt_before = gtt_read();
        let baseline = card_used();
        let mut peak = GttPeak::start();
        mark_shape("parity");
        let mut rows = parity(&gpu)?;
        if plan == Plan::M1 {
            rows.extend(parity_dx(&gpu)?);
        }
        let parity_ok = rows.iter().all(|r| r.ok);
        if !parity_ok {
            peak.stop();
            return Ok((1, json!({"verb": "kernel-bench", "ok": false, "device": gpu.name, "driver": driver, "error": "parity missed: nothing is timed on a kernel that is wrong", "parity": rows})));
        }
        let (s, sha) = spec()?;
        let k = Kernel::new(&gpu, &s)?;
        let timer = GpuTimer::new(&gpu)?;
        let mut reads = Vec::new();
        for &sh in plan.shapes() {
            mark_shape(sh.label);
            reads.push(time_shape(&gpu, &k, &timer, sh, &baseline)?);
        }
        mark_shape(DONE_MARK);
        peak.stop();
        let mut v = json!({
                "verb": "kernel-bench", "ok": true, "kernel": KERNEL, "spirv_sha256": sha,
                "label": if shape_only { "SHAPE-ONLY: not RADV, never the microbenchmark number" } else { "the microbenchmark number, RADV" },
                "shape_only": shape_only,
                "selected": selected,
                "by_process": {
                    "pid": std::process::id(), "device": gpu.name, "driver": driver, "driver_name": gpu.driver_name,
                    "vendor_id": format!("{:#06x}", gpu.props.vendor_id), "device_id": format!("{:#06x}", gpu.props.device_id),
                    "subgroup": gpu.subgroup_size, "gtt_used_before": gtt_before.map(|g| g.used),
                    "timestamp_period_ns": timer.period_ns, "timestamp_valid_bits": timer.valid_bits,
                    "memory_heaps": memory_table(&gpu),
                    "gtt_peak_bytes": peak.peak_bytes(),
                    "card_baseline": baseline.as_ref().map(|c| json!({"card": c.0, "vram_used": c.1, "gtt_used": c.2})),
                },
                "silicon": caps, "parity": rows, "reads": reads, "baseline": BASELINE_NOTE,
                "binary": crate::VERSION_LINE,
            });
        if plan == Plan::M1 {
            v["plan"] = json!(plan);
            v["owed"] = json!(M1_OWED);
        }
        Ok((0, v))
    };
    run().unwrap_or_else(|e| (1, json!({"verb": "kernel-bench", "ok": false, "error": e})))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The device JSON the probe writes, as the RADV GFX1151 read on gpu-host (no
    /// VK_KHR_shader_bfloat16, 16-bit storage, coopmat f16) and as the Mac's MoltenVK 1.4.2 read on the Apple M5 Pro
    /// (no bf16, no coopmat, 16-bit storage).
    fn radv_gfx1151() -> SiliconCaps {
        SiliconCaps::from_device_json(&json!({
            "name": "AMD Radeon 8060S Graphics (RADV GFX1151)",
            "cooperative_matrix": {"extension": true, "feature": true, "types": [
                {"m": 16, "n": 16, "k": 16, "a": "float16", "b": "float16", "c": "float32", "result": "float32", "scope": "subgroup"}]},
            "shader_bfloat16": {"extension": false, "type": false, "dot_product": false, "cooperative_matrix": false},
            "shader_float16": true,
            "storage_buffer_16bit": true,
        }))
    }

    fn moltenvk() -> SiliconCaps {
        SiliconCaps::from_device_json(&json!({
            "name": "Apple M5 Pro",
            "cooperative_matrix": {"extension": false, "feature": false, "types": []},
            "shader_bfloat16": {"extension": false, "type": false, "dot_product": false, "cooperative_matrix": false},
            "shader_float16": true,
            "storage_buffer_16bit": true,
        }))
    }

    #[test]
    fn kernel_select_radv_gfx1151_takes_bf16u16() {
        let s = kernel_select(&radv_gfx1151()).unwrap();
        assert_eq!(s.kernel, KERNEL);
        assert!(s.why.contains("RADV GFX1151") && s.why.contains("storageBuffer16BitAccess"), "{}", s.why);
    }

    #[test]
    fn kernel_select_moltenvk_takes_bf16u16() {
        assert_eq!(kernel_select(&moltenvk()).unwrap().kernel, KERNEL);
    }

    #[test]
    fn kernel_select_bf16_silicon_takes_the_pins_kernel() {
        let mut c = radv_gfx1151();
        c.bf16_extension = true;
        c.bf16_type = true;
        assert_eq!(kernel_select(&c).unwrap().kernel, PINNED_BF16);
        // the extension without its type feature is not bf16 silicon
        c.bf16_type = false;
        let s = kernel_select(&c).unwrap();
        assert_eq!(s.kernel, KERNEL);
        assert!(s.why.contains("present without shaderBFloat16Type"), "{}", s.why);
    }

    #[test]
    fn kernel_select_refuses_by_name_without_16bit_storage() {
        let mut c = radv_gfx1151();
        c.storage_buffer_16bit = false;
        let why = kernel_select(&c).unwrap_err();
        assert!(why.contains(KERNEL) && why.contains("storageBuffer16BitAccess") && why.contains(PINNED_BF16), "{why}");
        // a device that says nothing is refused (fail closed)
        assert!(kernel_select(&SiliconCaps::from_device_json(&json!({}))).is_err());
    }


    #[test]
    fn matmul_bf16u16_f32_widening_is_exact_for_every_bf16() {
        for bits in 0..=u16::MAX {
            let want = half::bf16::from_bits(bits).to_f32();
            let got = widen(bits);
            if want.is_nan() {
                assert!(got.is_nan(), "{bits:#06x}");
            } else {
                assert_eq!(got.to_bits(), want.to_bits(), "{bits:#06x}");
            }
        }
    }

    #[test]
    fn matmul_bf16u16_f32_reference_is_fma_in_k_order() {
        // a hand case, batched: D[b, n, m] = sum_k A[b, m, k] B[b, n, k]
        let a: Vec<u16> = [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0, -1.0, 0.5].iter().map(|x| half::bf16::from_f32(*x).to_bits()).collect();
        let b = [1.0f32, 1.0, 2.0, -1.0];
        let d = Dims { m: 2, n: 1, k: 2, batches: 2 };
        assert_eq!(reference(&a, &b, d), vec![3.0, 7.0, 4.0, -2.5]);
        // the order is k ascending, as the shader walks it: 1e8, then -1e8 (0), then 1 reads 1; any other order reads 0
        let ones: Vec<u16> = vec![0x3f80; 3];
        assert_eq!(reference(&ones, &[1e8, -1e8, 1.0], Dims { m: 1, n: 1, k: 3, batches: 1 })[0], 1.0);
        assert_eq!(reference(&ones, &[1.0, -1e8, 1e8], Dims { m: 1, n: 1, k: 3, batches: 1 })[0], 0.0);
    }



    #[test]
    fn matmul_bf16u16_f32_push_and_groups() {
        let d = Dims { m: 130, n: 70, k: 72, batches: 2 };
        assert_eq!(d.push().len() as u32, PUSH_BYTES);
        assert_eq!(&d.push()[..8], &[130, 0, 0, 0, 70, 0, 0, 0]);
        assert_eq!(d.groups(), [3, 2, 2]);
        assert_eq!(Dims { m: 2304, n: 8192, k: 3072, batches: 1 }.flops(), 2.0 * 2304.0 * 8192.0 * 3072.0);
        let (s, sha) = spec().unwrap();
        assert_eq!((s.bindings, s.push_size, s.spirv[0], sha.len()), (3, PUSH_BYTES, crate::vk::util::SPIRV_MAGIC, 64));
    }

    #[test]
    fn matmul_bf16u16_f32_fixtures_carry_bf16s_edges() {
        let a = fixture_a(200, 7).unwrap();
        for e in [0x0000u16, 0x8000, 0x0001, 0x8001, 0x007f, 0x807f, 0x0080, 0x7f7f] {
            assert!(a.contains(&e), "{e:#06x}");
        }
        assert!(a.iter().all(|b| !half::bf16::from_bits(*b).is_nan()));
    }


    #[test]
    fn matmul_bf16u16_f32_bench_guard_radv_only_and_16bit_storage() {
        let radv = crate::vk::device::radv_refusal("MESA_RADV", "radv");
        let mvk = crate::vk::device::radv_refusal("MOLTENVK", "MoltenVK");
        assert!(pre_time_guard(radv.clone(), &radv_gfx1151(), true, "gfx1151", false, None).is_none(), "RADV GFX1151 times");
        let why = pre_time_guard(mvk.clone(), &moltenvk(), true, "m5", false, None).expect("MoltenVK without --local-shape: refused");
        assert!(why.contains("RADV only") && why.contains("--local-shape"), "{why}");
        assert!(pre_time_guard(mvk, &moltenvk(), true, "m5", true, None).is_none(), "an off-box shape read passes, labelled shape-only");
        let mut c = radv_gfx1151();
        c.storage_buffer_16bit = false;
        assert!(pre_time_guard(radv.clone(), &c, true, "gfx1151", false, None).unwrap().contains("storageBuffer16BitAccess"));
        assert!(pre_time_guard(radv.clone(), &radv_gfx1151(), false, "gfx1151", false, None).unwrap().contains("enabled"), "advertised but not enabled");
    }

    #[test]
    fn matmul_bf16u16_f32_bench_guard_refuses_by_name_without_gpu_timestamps() {
        let radv = crate::vk::device::radv_refusal("MESA_RADV", "radv");
        let ts = crate::vk::timestamp::timestamp_refusal("AMD Radeon 8060S Graphics (RADV GFX1151)", false, 64, 10.0);
        let why = pre_time_guard(radv, &radv_gfx1151(), true, "gfx1151", false, ts).expect("no timestamps: refused");
        assert!(why.contains("timestampComputeAndGraphics") && why.contains("RADV GFX1151"), "{why}");
        let p = plan_json();
        assert!(p["timer"].as_str().unwrap().contains("vkCmdWriteTimestamp"));
        assert!(p["guards"].as_array().unwrap().iter().any(|g| g.as_str().unwrap().contains("timestampComputeAndGraphics")));
    }

    #[test]
    fn matmul_bf16u16_f32_m1_plan_is_r_m1_shapes() {
        assert_eq!(M1_PLAN.len(), 4 * M1_T.len());
        for t in M1_T {
            let per = M1_TOP_K * t / M1_EXPERTS;
            for (op, fwd_k) in [("gate_up", 2304), ("down", 1152)] {
                let fwd = M1_PLAN.iter().find(|s| s.label.contains(op) && s.label.contains("fwd") && s.dims.n == per).expect("fwd");
                let dx = M1_PLAN.iter().find(|s| s.label.contains(op) && s.label.contains("dX") && s.dims.n == per).expect("dX");
                assert_eq!(fwd.dims, Dims { m: 2304, n: per, k: fwd_k, batches: 128 }, "{}", fwd.label);
                assert_eq!(dx.dims, dx_dims(fwd.dims), "{}: the same kernel on the transposed operand", dx.label);
                assert_eq!(per * M1_EXPERTS, 8 * t, "8 x T routed rows");
            }
        }
        let labels: std::collections::BTreeSet<_> = M1_PLAN.iter().map(|s| s.label).collect();
        assert_eq!(labels.len(), M1_PLAN.len(), "every label is its own (the watchdog marks by label)");
        // M0's plan is untouched by --plan
        assert_eq!(Plan::parse("m0").unwrap().shapes(), &PLAN[..]);
        assert_eq!(Plan::parse("m1").unwrap().shapes(), &M1_PLAN[..]);
        assert!(Plan::parse("m2").unwrap_err().contains("m0 and m1"));
        assert_eq!(plan_json_for(Plan::M0), plan_json(), "m0's plan JSON is unchanged");
        let p = plan_json_for(Plan::M1);
        assert_eq!(p["owed"], json!(M1_OWED));
        assert!(M1_OWED.starts_with("M1 OWED: expert LoRA dA/dB") && M1_OWED.contains("P5a"));
        assert_eq!(p["shapes"].as_array().unwrap().len(), 12);
    }

    #[test]
    fn matmul_bf16u16_f32_shape_bytes_count_every_batch() {
        assert_eq!(shape_bytes(Dims { m: 2304, n: 512, k: 3072, batches: 1 }), (2304 * 3072 * 2, 512 * 3072 * 4, 2304 * 512 * 4));
        let d = M1_PLAN[8].dims;
        assert_eq!(shape_bytes(d).0, 128 * 2304 * 2304 * 2, "its 128 experts' gate_up, bf16");
    }

    #[test]
    fn matmul_bf16u16_f32_dx_on_the_transposed_operand_reads_the_cpu_reference() {
        // hand case: A [2 out, 3 in], dY [1, 2 out]: dX = dY . A
        let a: Vec<u16> = [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0].iter().map(|x| half::bf16::from_f32(*x).to_bits()).collect();
        let f = Dims { m: 2, n: 1, k: 3, batches: 1 };
        assert_eq!(reference_dx(&a, &[1.0, -1.0], f), vec![-3.0, -3.0, -3.0]);
        assert_eq!(transpose_bits(&a, f), [1.0f32, 4.0, 2.0, 5.0, 3.0, 6.0].iter().map(|x| half::bf16::from_f32(*x).to_bits()).collect::<Vec<_>>());
        // the kernel's CPU reference on the transposed operand is bit-exact against the dX read straight off A, at every
        // dX fixture (the same FMA order: the forward's out dim ascending)
        for (case, f) in DX_FIXTURES {
            let a = fixture_a((f.batches * f.m * f.k) as usize, 307 + f.k as u64).unwrap();
            let dy = seeded((f.batches * f.n * f.m) as usize, 401 + f.n as u64);
            let via_kernel = reference(&transpose_bits(&a, f), &dy, dx_dims(f));
            let straight = reference_dx(&a, &dy, f);
            assert_eq!(via_kernel.len(), straight.len(), "{case}");
            assert!(via_kernel.iter().zip(&straight).all(|(x, y)| x.to_bits() == y.to_bits()), "{case}");
        }
        // transposing twice is the identity
        let f = DX_FIXTURES[0].1;
        let a = fixture_a((f.batches * f.m * f.k) as usize, 9).unwrap();
        assert_eq!(transpose_bits(&transpose_bits(&a, f), dx_dims(f)), a);
    }

    #[test]
    #[ignore = "SKIPPED (not run): opens a Vulkan device; run with -- --include-ignored where one is present"]
    fn matmul_bf16u16_f32_device_dx_parity_on_the_transposed_operand() {
        let gpu = Gpu::open().expect("asked to run, but the device did not open");
        let rows = parity_dx(&gpu).expect("dX parity ran");
        for r in &rows {
            println!("{} {} {}: max_abs {:e} max_rel {:e} ok {}", gpu.name, r.case, r.shape, r.max_abs, r.max_rel, r.ok);
        }
        assert!(rows.iter().all(|r| r.ok), "{rows:#?}");
    }

    #[test]
    #[ignore = "SKIPPED (not run): opens a Vulkan device; run with -- --include-ignored where one is present"]
    fn matmul_bf16u16_f32_device_parity_on_the_r_fixtures() {
        let gpu = Gpu::open().expect("asked to run, but the device did not open");
        let rows = parity(&gpu).expect("parity ran");
        for r in &rows {
            println!("{} {} {}: max_abs {:e} max_rel {:e} ok {}", gpu.name, r.case, r.shape, r.max_abs, r.max_rel, r.ok);
        }
        assert!(rows.iter().all(|r| r.ok), "{rows:#?}");
    }
}
