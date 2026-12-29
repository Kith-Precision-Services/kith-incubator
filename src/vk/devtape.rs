// SPDX-License-Identifier: Apache-2.0

//! The tape on the device: `VkDevice` implements `core::Device`, so the
//! tape runs unchanged over Vulkan. Every op goes to a kernel through one map (`forward` / `backward` below); an op with no
//! kernel, or a tensor the device does not hold (f32 only, today), is refused by name — never run on the host instead
//! ("nothing falls back to the host silently").
//!
//! ```text
//!   buffers ...... two vk::arena blocks on the residency rule (VRAM where the device maps it): params (Persistent) and the
//!                  step's buffers (Step), the step block reset when its last buffer frees (the tape's end_step). A buffer is
//!                  zeroed when made (acc.comp), as Device::alloc promises
//!   kernels ...... mm.comp (Matmul, Bmm: every transpose, forward and both grads) · elt.comp (Add, Mul, Scale, Silu, Sigmoid,
//!                  Mask, Reshape, Permute) · rows.comp (RmsNorm, SoftmaxSink without a sink, LogSoftmax, GatherTarget,
//!                  GetRows, L2Clip, SumNorm, ScatterAdd) · elt.comp also Softcap · grouped_mm.comp (GroupedMatmul forward and dX, a
//!                  tiled GEMM) · grouped.comp (its dW, L7's MXFP4 read) · head.comp (LeanHead: never a [T, V]; its backward a [64, V] chunk at a time) · nano_ops.comp (LayerNorm, Gelu, Abs, Concat, MeanRows) · acc.comp (zero, +=)
//!   a backward ... each wanted input's contribution into a step buffer of its own, then gin += it (acc.comp), as the CPU
//!                  device adds a contribution into the grad
//!   submits ...... one a dispatch (the first form; read 55 us a submit): the recorded form comes after the
//!                  ladder holds
//!   the device ... opened once and held for the process's life (`&'static Gpu`): the tape asks its device to be 'static
//! ```

use std::collections::HashMap;

use ash::vk;

use super::arena::{DeviceArena, DeviceBuffer};
use super::device::Gpu;
use super::pipeline::{Kernel, KernelSpec};
use crate::core::op::mm_dims;
use crate::core::{numel, Arena, BufId, CoreError, DType, Device, Life, MaskKind, Op, Result, Tensor};

fn err(m: String) -> CoreError {
    CoreError::Device(m)
}

/// One of our devtape shaders: its SPIR-V, its bindings and its push block.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Shader {
    Mm,
    /// mm.comp at another tile: TM x TN outputs a lane (spec constants; Mm is 4 x 4)
    MmTile(u8, u8),
    /// Mixed-precision F32 x F16^T -> F32 inference GEMV/GEMM (`mm_f16.comp`, core GLSL `unpackHalf2x16`)
    MmF16,
    Elt,
    Rows,
    NanoOps,
    Acc,
    SitStep,
    Skinny,
    Thin,
    /// f32 -> bf16 (cvt16.comp: as is, or transposed), E3's L4
    Cvt16,
    /// Clean-room bf16 cooperative-matrix matmul (mm_cm_bf16.comp: bf16 operands, f32 accumulate, WM x WN 16x16 tiles per subgroup)
    MmCmBf16(u8, u8),
    /// E3's L3, Nano's form (core::Op::Attention): attn_tile.comp (the forward, and the backward's row stats) and
    /// attn_tile_bwd.comp (dq, then dk and dv), by tiles of 16, never [H, T, T]
    AttnTile,
    AttnTileBwd,
    /// E3's L3 on L4: attn_cm.comp (the forward) and attn_cm_bwd.comp (dq, dk and dv), q k^T and p v on bf16 cooperative
    /// matrices, the softmax in f32; taken where the device opened bf16 coopmat (INCUBATOR_LIFT_F16_COOPMAT) and
    /// INCUBATOR_VK_ATTN_CM is not 0
    AttnCm,
    AttnCmBwd,
    Grouped,
    GroupedMm,
    GroupedDw,
    Head,
    ExpertFold,
}

impl Shader {
    /// (name, SPIR-V, bindings, push bytes); `dp` the variant that keeps f32 subnormals (shaders/denorm.glsl)
    fn spec(self, dp: bool) -> (&'static str, &'static [u8], u32, u32) {
        use super::spv;
        match self {
            Shader::Mm | Shader::MmTile(..) => ("mm", if dp { spv::MM_DP } else { spv::MM }, 3, 28),
            Shader::MmF16 => ("mm_f16", if dp { spv::MM_F16_DP } else { spv::MM_F16 }, 3, 16),
            Shader::Elt => ("elt", if dp { spv::ELT_DP } else { spv::ELT }, 4, 40),
            Shader::Rows => ("rows", if dp { spv::ROWS_DP } else { spv::ROWS }, 4, 40),
            Shader::NanoOps => ("nano_ops", if dp { spv::NANO_OPS_DP } else { spv::NANO_OPS }, 4, 24),
            Shader::Acc => ("acc", if dp { spv::ACC_DP } else { spv::ACC }, 2, 12),
            Shader::SitStep => ("sitstep", if dp { spv::SITSTEP_DP } else { spv::SITSTEP }, 7, 64),
            Shader::Skinny => ("skinny", if dp { spv::SKINNY_DP } else { spv::SKINNY }, 3, 16),
            Shader::Thin => ("thin", if dp { spv::THIN_DP } else { spv::THIN }, 3, 20),
            Shader::Cvt16 => ("cvt16", spv::CVT16, 2, 12),
            Shader::AttnTile => ("attn_tile", if dp { spv::ATTN_TILE_DP } else { spv::ATTN_TILE }, 6, 20),
            Shader::AttnTileBwd => ("attn_tile_bwd", if dp { spv::ATTN_TILE_BWD_DP } else { spv::ATTN_TILE_BWD }, 7, 20),
            Shader::AttnCm => ("attn_cm", spv::ATTN_CM, 6, 20),
            Shader::AttnCmBwd => ("attn_cm_bwd", spv::ATTN_CM_BWD, 7, 20),
            Shader::MmCmBf16(..) => ("mm_cm_bf16", spv::MM_CM_BF16, 3, 16),
            Shader::Grouped => ("grouped", if dp { spv::GROUPED_DP } else { spv::GROUPED }, 4, 40),
            Shader::GroupedMm => ("grouped_mm", if dp { spv::GROUPED_MM_DP } else { spv::GROUPED_MM }, 4, 40),
            Shader::GroupedDw => ("grouped_dw", if dp { spv::GROUPED_DW_DP } else { spv::GROUPED_DW }, 4, 40),
            Shader::Head => ("head", if dp { spv::HEAD_DP } else { spv::HEAD }, 7, 40),
            Shader::ExpertFold => ("expert_fold", if dp { spv::EXPERT_FOLD_DP } else { spv::EXPERT_FOLD }, 8, 40),
        }
    }
}

/// elt.comp's and rows.comp's push: mode n a b c d e f (u32), s t (f32).
#[derive(Clone, Copy, Debug, Default)]
pub struct P {
    pub mode: u32,
    pub n: u32,
    pub a: u32,
    pub b: u32,
    pub c: u32,
    pub d: u32,
    pub e: u32,
    pub f: u32,
    pub s: f32,
    pub t: f32,
}

impl P {
    fn bytes(&self) -> Vec<u8> {
        let mut v: Vec<u8> = [self.mode, self.n, self.a, self.b, self.c, self.d, self.e, self.f].iter().flat_map(|w| w.to_le_bytes()).collect();
        v.extend(self.s.to_le_bytes());
        v.extend(self.t.to_le_bytes());
        v
    }
}

/// The elt.comp and rows.comp modes, named once (their meaning is written in each shader's header).
pub mod mode {
    pub const COPY: u32 = 0;
    pub const ADD: u32 = 1;
    pub const MUL: u32 = 2;
    pub const MUL_BACK_A: u32 = 3;
    pub const REDUCE: u32 = 4;
    pub const SCALE: u32 = 5;
    pub const SILU: u32 = 6;
    pub const SILU_BACK: u32 = 7;
    pub const SIGMOID: u32 = 8;
    pub const SIGMOID_BACK: u32 = 9;
    pub const MASK: u32 = 10;
    pub const MASK_BACK: u32 = 11;
    pub const PERMUTE: u32 = 12;
    pub const RMS: u32 = 0;
    pub const RMS_BACK: u32 = 1;
    pub const SOFTMAX: u32 = 2;
    pub const SOFTMAX_BACK: u32 = 3;
    pub const LOGSOFTMAX: u32 = 4;
    pub const LOGSOFTMAX_BACK: u32 = 5;
    pub const GATHER: u32 = 6;
    pub const GATHER_BACK: u32 = 7;
    pub const GET_ROWS: u32 = 8;
    pub const GET_ROWS_BACK: u32 = 9;
    pub const L2CLIP: u32 = 10;
    pub const L2CLIP_BACK: u32 = 11;
    pub const SCATTER_ADD: u32 = 12;
    pub const SUMNORM: u32 = 13;
    pub const SUMNORM_BACK: u32 = 14;
    pub const SOFTMAX_SINK_BACK: u32 = 15;
    pub const SOFTCAP: u32 = 13;
    pub const SOFTCAP_BACK: u32 = 14;
    pub const CLAMP_SWIGLU: u32 = 15;
    pub const CLAMP_SWIGLU_DG: u32 = 16;
    pub const CLAMP_SWIGLU_DU: u32 = 17;
    pub const ROPE_TABLE_FWD: u32 = 18;
    pub const ROPE_TABLE_BWD: u32 = 19;
    pub const GROUPED_FWD: u32 = 0;
    pub const GROUPED_DW: u32 = 1;
    pub const GROUPED_FWD_MXFP4: u32 = 2;
}

/// head.comp's vocabulary span a workgroup folds (`SPAN`) and its chunk of positions (one 64-row tile)
const HEAD_SPAN: usize = 1024;
const HEAD_CHUNK: usize = 64;

/// head.comp's modes (its header says each)
pub mod head_mode {
    pub const PART: u32 = 0;
    pub const COMB: u32 = 1;
    pub const DA: u32 = 2;
    pub const DH: u32 = 3;
    pub const DW: u32 = 4;
}

/// expert_fold.comp's modes (its header says each)
pub mod fold_mode {
    pub const TU: u32 = 0;
    pub const FWD: u32 = 1;
    pub const DX: u32 = 2;
    pub const DA: u32 = 3;
    pub const DB: u32 = 4;
}

/// L5's fold's shape: K in, N out, the rank, the experts
#[allow(dead_code)] // L5's door: reached by its test until a witness of its experts wires its expert LoRA's step
#[derive(Clone, Copy, Debug)]
pub(crate) struct FoldDims {
    pub k: usize,
    pub n: usize,
    pub r: usize,
    pub e: usize,
}

/// L5's fold's reads: y, and with a seed dx, dA, dB
#[allow(dead_code)] // as FoldDims
#[derive(Clone, Debug)]
pub(crate) struct FoldOut {
    pub y: Vec<f64>,
    pub dx: Option<Vec<f64>>,
    pub da: Option<Vec<f64>>,
    pub db: Option<Vec<f64>>,
}

/// grouped.comp's tile height (`TR`): rows of one expert a workgroup stages together
const GROUPED_TR: usize = 16;

/// grouped.comp's words from a GroupedMatmul's ids over `e` experts: perm (rows sorted by expert, stable), off[e + 1], then
/// the tiles (expert, start into perm, count <= GROUPED_TR); and the tile count. An id past `e` is refused by name.
fn grouped_words(ids: &[u32], e: usize) -> Result<(Vec<u32>, usize)> {
    grouped_words_tiled(ids, e, GROUPED_TR)
}

/// grouped_mm.comp's tile height: up to 64 rows of one expert a workgroup (its 64 x 64 C tile)
const GROUPED_MM_TR: usize = 64;

/// Maximum experts per `grouped_dw.comp` Vulkan dispatch: keeps each submission well below amdgpu's
/// 10s ring timeout even on full-F32 MoE backward (`E=48, N=K=2304`) sharing a GPU with live inference.
const GROUPED_DW_EXPERT_CHUNK: usize = 4;

/// Maximum in-flight `grouped_dw.comp` chunk submissions before draining so the GPU ring yields smoothly.
const GROUPED_DW_MAX_INFLIGHT: usize = 2;

/// Partition `0..e` experts into contiguous `(e_off, e_cnt)` slabs of at most `chunk` experts.
pub(crate) fn grouped_dw_expert_chunks(e: usize, chunk: usize) -> Vec<(usize, usize)> {
    let step = chunk.max(1);
    let mut out = Vec::with_capacity(e.div_ceil(step));
    let mut off = 0usize;
    while off < e {
        let cnt = (e - off).min(step);
        out.push((off, cnt));
        off += cnt;
    }
    out
}

/// `grouped_words` with tiles of up to `tr` rows of one expert
fn grouped_words_tiled(ids: &[u32], e: usize, tr: usize) -> Result<(Vec<u32>, usize)> {
    if let Some(bad) = ids.iter().find(|&&i| i as usize >= e) {
        return Err(err(format!("grouped_matmul: expert id {bad} past the weight's {e} experts")));
    }
    let mut perm: Vec<u32> = (0..ids.len() as u32).collect();
    perm.sort_by_key(|&r| ids[r as usize]);
    let mut off = vec![0u32; e + 1];
    for &i in ids {
        off[i as usize + 1] += 1;
    }
    for j in 0..e {
        off[j + 1] += off[j];
    }
    let mut tiles = Vec::new();
    for j in 0..e {
        let (a, b) = (off[j] as usize, off[j + 1] as usize);
        for st in (a..b).step_by(tr) {
            tiles.extend([j as u32, st as u32, (b - st).min(tr) as u32]);
        }
    }
    let nt = tiles.len() / 3;
    let mut w = perm;
    w.extend(off);
    w.extend(tiles);
    Ok((w, nt))
}

/// ScatterAdd's words over `b` target rows: off[b + 1], then the src rows by target (each target's in src's order)
fn scatter_words(ids: &[u32], b: usize) -> Result<Vec<u32>> {
    if let Some(bad) = ids.iter().find(|&&i| i as usize >= b) {
        return Err(err(format!("scatter_add: row id {bad} past the base's {b} rows")));
    }
    let mut off = vec![0u32; b + 1];
    for &i in ids {
        off[i as usize + 1] += 1;
    }
    for j in 0..b {
        off[j + 1] += off[j];
    }
    let mut at = off.clone();
    let mut rl = vec![0u32; ids.len()];
    for (r, &i) in ids.iter().enumerate() {
        rl[at[i as usize] as usize] = r as u32;
        at[i as usize] += 1;
    }
    off.extend(rl);
    Ok(off)
}

/// A one-thread-an-element grid for `n` threads past one axis's 65535: [x, y, 1] with x the row width the shader reads as `f`
fn grid2(n: usize) -> [u32; 3] {
    let g = n.max(1).div_ceil(64);
    let x = g.min(65_535);
    [x as u32, g.div_ceil(x) as u32, 1]
}

fn groups(threads: usize) -> [u32; 3] {
    [(threads.max(1)).div_ceil(64) as u32, 1, 1]
}

fn nano_push(mode: u32, rows: usize, d: usize, d2: usize, t: usize, eps: f32) -> Vec<u8> {
    let mut v: Vec<u8> = [mode, rows as u32, d as u32, d2 as u32, t as u32].iter().flat_map(|w| w.to_le_bytes()).collect();
    v.extend(eps.to_le_bytes());
    v
}

/// E2's target grid (INCUBATOR_VK_SPLITK_WANT, 256: read best on the discrete GPU), or 0 when INCUBATOR_VK_SPLITK=0 turns the split off
fn splitk_want() -> u32 {
    if std::env::var("INCUBATOR_VK_SPLITK").as_deref() == Ok("0") {
        return 0;
    }
    std::env::var("INCUBATOR_VK_SPLITK_WANT").ok().and_then(|v| v.parse().ok()).unwrap_or(256)
}

/// The grid a forward's tile should reach (INCUBATOR_VK_TILE_WANT, 64: one workgroup a CU on the discrete GPU)
fn tile_want() -> u32 {
    std::env::var("INCUBATOR_VK_TILE_WANT").ok().and_then(|v| v.parse().ok()).unwrap_or(64)
}

/// mm.comp's plan for one matmul (the kernel at its tile, the grid, split-K's slice width or 0). E2: a backward whose grid
/// leaves the card's compute units idle (its dX at small T: 24 tiles on 64 CUs) parts K, each slice's partial into a step slab,
/// then acc.comp sums the slabs in slice order (one dispatch more). The forward is never split (its sums stay mm.comp's).
/// INCUBATOR_VK_SPLITK=0 turns the split off, INCUBATOR_VK_SPLITK_WANT names the workgroups a grid should reach (128: two a
/// CU on the discrete GPU's 64). Item 4: a small M takes a smaller tile first (more workgroups, the same sums bit for bit).
pub(crate) fn mm_plan(d: super::mm::Dims, split: bool) -> (Shader, [u32; 3], u32) {
    // read on the discrete GPU (mm_tile_microbench / mm_split_k_microbench): a backward small enough to split is
    // fastest at the 4x4 tile split to ~256 workgroups (its qkv dX at T 64: 0.84 -> 0.20 ms); a forward is fastest at the
    // largest tile whose grid reaches one workgroup a CU (64; o and down at T 64: 0.23 -> 0.14, 0.66 -> 0.35 ms)
    let ks = if split { d.split_for(splitk_want()) } else { 0 };
    if ks > 0 {
        return (Shader::Mm, d.groups_tile(4, 4, ks), ks);
    }
    let (tm, tn) = d.tile_for(tile_want(), mm_tile_floor());
    let sh = if (tm, tn) == (4, 4) { Shader::Mm } else { Shader::MmTile(tm as u8, tn as u8) };
    (sh, d.groups_tile(tm, tn, 0), 0)
}

/// The matmul a Matmul/Bmm backward runs for input `i`: (m, n, k, ta, tb) of C = op(A) op(B), as `backward` calls `mm`
/// (C = A' B': dA' = g B'^T, dB' = A'^T g, each read back into its stored layout)
pub(crate) fn mm_grad_dims(xs: &[usize], bs: &[usize], ta: bool, tb: bool, i: usize) -> (usize, usize, usize, bool, bool) {
    let (m, k, _, nn) = mm_dims(xs, ta, bs, tb);
    match (i, ta, tb) {
        (0, false, tb) => (m, k, nn, false, !tb),
        (0, true, tb) => (k, m, nn, tb, true),
        (_, ta, false) => (k, nn, m, !ta, false),
        (_, ta, true) => (nn, k, m, true, ta),
    }
}

/// E3/L4's K-split for a coopmat grid of `grid` workgroups over K: (slices, k_split). Split when the grid is under one workgroup
/// a CU (64) and K holds two slices of 256 or more; k_split a multiple of 256 (the loads' alignment); 1 slice otherwise.
/// INCUBATOR_VK_SPLITK=0 turns it off with E2's.
fn bf16_k_split(grid: u32, k: usize) -> (usize, usize) {
    if grid >= 64 || k < 512 || splitk_want() == 0 {
        return (1, k);
    }
    let want = (128u32.div_ceil(grid) as usize).min(k / 256).max(1);
    let k_split = k.div_ceil(want).div_ceil(256) * 256;
    (k.div_ceil(k_split), k_split)
}

/// The smallest tile the matmul takes (INCUBATOR_VK_MM_TILE, "2x2" by default; "4x4" keeps mm.comp's one tile)
fn mm_tile_floor() -> (u32, u32) {
    std::env::var("INCUBATOR_VK_MM_TILE")
        .ok()
        .and_then(|v| v.split_once('x').and_then(|(a, b)| Some((a.parse().ok()?, b.parse().ok()?))))
        .unwrap_or((2, 2))
}

/// The shared bytes the tile shaders hold at a widest head `maxd` and a head chunk `dc` (attn_tile_common.glsl): attn_tile.comp
/// two [dc][64] chunks, 16 vec4 rows of the head padded by one vec4, and the probabilities [64][65]; attn_tile_bwd.comp four
/// chunks, the 16 rows, the probabilities and the 64 row stats twice. The larger of the two.
pub fn attn_shared_bytes(maxd: usize, dc: usize) -> usize {
    let (chunk, rows, ps) = (dc * 64 * 4, 16 * (maxd / 4 + 1) * 16, 64 * 65 * 4);
    let fwd = 2 * chunk + rows + ps;
    let bwd = 4 * chunk + rows + ps + 2 * 64 * 4;
    fwd.max(bwd)
}

/// The tile shaders' widest head (their spec constant MAXD): the widest of 128 (Nano's), 64, 32 whose shared bytes the device
/// holds at a chunk of 8 (attn_shared_bytes: 33.0 KB at 128, the discrete GPU holds 64 KB; 29.0 KB at 64, MoltenVK's 32 KB). A wider
/// head is refused by name, never cut. The 16 lanes of a row meet by subgroup shuffle, so a subgroup under 16 lanes is refused
/// too (attn_tile_fits).
pub fn attn_maxd(shared_bytes: u32) -> usize {
    [128, 64, 32].into_iter().find(|&m| attn_shared_bytes(m, 8) <= shared_bytes as usize).unwrap_or(0)
}

/// The head chunk of a dot (spec constant DC): 16 (half the chunk barriers, mm.comp's slab) where the shared bytes at the widest
/// head still fit (41.0 KB at 128 on the discrete GPU), else 8. The sum is d ascending either way.
pub fn attn_dc(shared_bytes: u32) -> usize {
    if attn_shared_bytes(attn_maxd(shared_bytes), 16) <= shared_bytes as usize {
        16
    } else {
        8
    }
}

/// attn_tile.comp's and attn_tile_bwd.comp's push: H T D mode (u32), scale (f32); modes 0 fwd, 1 stats, 2 dq, 3 dkv.
fn attn_push(h: usize, t: usize, d: usize, mode: u32, scale: f64) -> Vec<u8> {
    let mut v: Vec<u8> = [h as u32, t as u32, d as u32, mode].iter().flat_map(|w| w.to_le_bytes()).collect();
    v.extend((scale as f32).to_le_bytes());
    v
}

/// thin.comp's K split: a short M spreads its K over more workgroups (about 256 in all), each range at least 512 of K; a long M
/// (256 rows and past) writes C in one pass. INCUBATOR_VK_THIN_SPLIT=<s> pins it (1 is the one-pass kernel).
pub(crate) fn thin_splits(m: usize, k: usize) -> usize {
    if let Some(s) = std::env::var("INCUBATOR_VK_THIN_SPLIT").ok().and_then(|v| v.parse::<usize>().ok()).filter(|&s| s >= 1) {
        return s.min(k.div_ceil(16));
    }
    (256 / m.max(1)).clamp(1, (k / 512).max(1))
}

/// The tile grid: a workgroup for each 64 rows of each head (the owned block of every mode).
fn attn_grid(h: usize, t: usize) -> [u32; 3] {
    [t.div_ceil(64) as u32, h as u32, 1]
}

/// Guard for `VkDevice::download`: refuses non-`F32` tensors so `F16`/`U8` buffers never over-read.
pub(crate) fn check_vk_download_dtype(t: &Tensor) -> Result<()> {
    if t.dtype != DType::F32 {
        return Err(err(format!(
            "download: the device tape downloads F32 only; buffer {} is {:?}",
            t.id, t.dtype
        )));
    }
    Ok(())
}

/// The 32-bit words a tensor's device buffer holds (`U8` packs 4/word, `F16`/`BF16` packs 2/word), at least one.
fn words_n(n: usize, dtype: DType) -> usize {
    (n.saturating_mul(dtype.size())).div_ceil(4).max(1)
}

fn tensor_words(t: &Tensor) -> usize {
    words_n(t.numel(), t.dtype)
}

fn last(s: &[usize]) -> usize {
    s[s.len() - 1]
}

/// The profiler's label of one dispatch (vk::profile): a matmul by its shape, an elementwise or rows op by its mode, a zero or
/// an accumulate by name. Pure, so it is a test.
pub fn label(s: Shader, push: &[u8], g: [u32; 3]) -> String {
    let w = |i: usize| push.get(4 * i..4 * i + 4).map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]])).unwrap_or(0);
    const ELT: [&str; 13] = ["copy", "add", "mul", "mul_back_a", "reduce", "scale", "silu", "silu_back", "sigmoid", "sigmoid_back", "mask", "mask_back", "permute"];
    const ROWS: [&str; 10] = ["rms", "rms_back", "softmax", "softmax_back", "logsoftmax", "logsoftmax_back", "gather", "gather_back", "get_rows", "get_rows_back"];
    match s {
        Shader::Mm | Shader::MmTile(..) => format!(
            "mm{} {}x{}x{} b{} t{}{}{} grid {}",
            if let Shader::MmTile(tm, tn) = s { format!("@{tm}x{tn}") } else { String::new() },
            w(0), w(1), w(2), w(3), w(4), w(5),
            if w(6) > 0 { format!(" ks{}", w(6)) } else { String::new() },
            g[0] * g[1] * g[2]
        ),
        Shader::MmF16 => format!("mm_f16 {}x{}x{} m{} grid {}", w(0), w(1), w(2), w(3), g[0] * g[1] * g[2]),
        Shader::Skinny => format!("skinny {}x{}x{} tb{}", w(0), w(1), w(2), w(3)),
        Shader::Thin => format!("thin {}x{}x{} tb{}{}", w(0), w(1), w(2), w(3), if w(4) > 1 { format!(" ks{}", w(4)) } else { String::new() }),
        Shader::Elt => format!("elt {}", ELT.get(w(0) as usize).copied().unwrap_or("?")),
        Shader::Rows => format!("rows {}", ROWS.get(w(0) as usize).copied().unwrap_or("?")),
        Shader::NanoOps => format!("nano_ops mode {}", w(0)),
        Shader::Grouped | Shader::GroupedMm | Shader::GroupedDw | Shader::Head | Shader::ExpertFold => format!("{} mode {}", s.spec(false).0, w(0)),
        Shader::Acc => match w(0) {
            0 => "acc +=".to_string(),
            1 => "acc zero".to_string(),
            3 => "acc nan".to_string(),
            _ => format!("acc slabs {}", w(2)),
        },
        Shader::SitStep => format!("sitstep mode {}", w(0)),
        Shader::Cvt16 => format!("cvt16 {}", if w(0) == 1 { "transposed" } else { "as is" }),
        Shader::MmCmBf16(wm, wn) => format!("bf16 coopmat {}x{} {}x{}x{}", 32 * wm as u32, 32 * wn as u32, w(0), w(1), w(2)),
        Shader::AttnCm | Shader::AttnCmBwd | Shader::AttnTile | Shader::AttnTileBwd => format!(
            "attn {} {} h{} t{} d{}",
            if matches!(s, Shader::AttnCm | Shader::AttnCmBwd) { "cm" } else { "tiles" },
            ["fwd", "stats", "dq", "dkv", "delta", "delta16"].get(w(3) as usize).copied().unwrap_or("?"),
            w(0), w(1), w(2)
        ),
    }
}

/// The dynamic net under `red_the_map_has_no_host_path`'s text scan (red on regression: a scan misses a fn pointer, a macro, a
/// helper in another module, a field's method, a closure in a field, a method on a rebinding). While a forward or backward of
/// the map runs, every host copy of a buffer's bytes through the arena (`arena::host_copies`, the mapped memory's only two
/// doors, whatever route reaches them) is counted; op params (ids, permute words) uploaded by `temp_params` (their own door: ids, tiles, shapes) are counted apart,
/// being the op's and not a tensor's. `values` is the copies less the params: the map's tests assert it stays 0.
#[derive(Debug, Default)]
pub struct HostTouches {
    in_map: std::cell::Cell<bool>,
    pub values: std::cell::Cell<u64>,
    pub params: std::cell::Cell<u64>,
}

/// The map running, for its life (a forward or backward, whatever path it returns by): the arena's copies and the params
/// counted at entry, the difference added to `values` at the end.
struct InMap(std::rc::Rc<HostTouches>, u64, u64);

impl InMap {
    fn enter(t: &std::rc::Rc<HostTouches>) -> InMap {
        t.in_map.set(true);
        InMap(std::rc::Rc::clone(t), super::arena::host_copies(), t.params.get())
    }
}

impl Drop for InMap {
    fn drop(&mut self) {
        let t = &self.0;
        t.in_map.set(false);
        let copies = super::arena::host_copies() - self.1;
        let params = t.params.get() - self.2;
        t.values.set(t.values.get() + copies.saturating_sub(params));
    }
}

/// The arc-2 lifts a device carries, fixed when it opens: from the process (`from_process`, each flag as crate::lift reads
/// it) or handed in (`VkDevice::open_with`; a test device is `ALL_ON`, never the ambient env).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DeviceLifts {
    pub fused_head: bool,
    pub expert_fold: bool,
    pub mxfp4_experts: bool,
}

impl DeviceLifts {
    pub const ALL_ON: DeviceLifts = DeviceLifts { fused_head: true, expert_fold: true, mxfp4_experts: true };

    pub fn from_process() -> std::result::Result<DeviceLifts, String> {
        use crate::lift::{on, Lift};
        let r = |l| on(l).map_err(|e| e.to_string());
        Ok(DeviceLifts { fused_head: r(Lift::FusedHead)?, expert_fold: r(Lift::ExpertFold)?, mxfp4_experts: r(Lift::Mxfp4Experts)? })
    }
}

/// The tape's device on Vulkan.
pub struct VkDevice {
    pub gpu: &'static Gpu,
    /// host touches of buffer values, counted while the map runs (`HostTouches`)
    pub touches: std::rc::Rc<HostTouches>,
    accounts: Arena,
    persist: DeviceArena<'static>,
    step: DeviceArena<'static>,
    bufs: HashMap<BufId, (DeviceBuffer, Life)>,
    kernels: HashMap<Shader, Kernel<'static>>,
    dummy: Option<DeviceBuffer>,
    seq: u64,
    /// every dispatch this device made (one submit each in this form)
    pub dispatches: u64,
    /// A read of a buffer of STAGE_MIN bytes or more is copied into host-cached staging first, when the arena's own memory is not
    /// host-cached (a discrete card's mapped VRAM). On by default there; INCUBATOR_VK_STAGE=0 turns it off by word.
    pub stage_reads: bool,
    stage: std::cell::RefCell<Option<DeviceArena<'static>>>,
    /// The kernels keep f32 subnormals (their _dp variants), as torch does, where the device supports it (on by default
    /// there; INCUBATOR_VK_DENORMS=flush runs the driver's own float mode, by word, for a read beside it).
    pub keep_subnormals: bool,
    /// L2 (INCUBATOR_LIFT_FUSED_HEAD, read once when the device opens): the lean head on the device (head.comp). Off, LeanHead is
    /// refused by name as before; a test device (`for_test`) turns it on, and the off path is read by its own test.
    pub fused_head: bool,
    /// L5 (INCUBATOR_LIFT_EXPERT_FOLD, read once when the device opens): the expert LoRA folded into the grouped matmul
    /// (expert_fold.comp). Off, `expert_fold` refuses by name; a test device turns it on, the off path read by its own test.
    /// Worn only on a witness of its experts, whatever the flag says.
    pub expert_fold: bool,
    /// L7 (INCUBATOR_LIFT_MXFP4_EXPERTS, fixed when the device opens): its seat's MXFP4 experts read in the grouped matmul. Off,
    /// `grouped_mxfp4` refuses by name; worn only on design's word and a weight manifest (opt-in), whatever the flag says.
    pub mxfp4_experts: bool,
    /// Record dispatches into one command buffer, a compute barrier between each, submitted at the first host read or write
    /// that needs them (DEVICE-TAPE: 5.6 us a dispatch recorded against 125 us submitted alone). Off by default; a walk turns it on.
    pub record: bool,
    pending: std::cell::RefCell<Vec<Pending>>,
    /// buffers freed while dispatches that may read them are pending: their handles and their block space are held until the
    /// next flush settles them, so nothing recorded reads a buffer gone or reused
    deferred: Vec<(DeviceBuffer, Life)>,
    deferred_bytes: u64,
    /// LAZY ZERO: a buffer the tape made is zero by contract, but the zero is paid only when something
    /// reads it before a kernel writes it whole. An op's output is written whole by its kernel (no zero), and a grad's first
    /// contribution lands in it directly (no temp, no +=); any other use pays the zero first (`buf`). INCUBATOR_VK_LAZY_ZERO=0
    /// zeroes at birth, by word; INCUBATOR_VK_POISON=1 fills a skipped zero with NaN, so a kernel that leaves an element
    /// unwritten reads red in the op slate.
    owed: std::collections::HashSet<BufId>,
    pub lazy_zero: bool,
    /// RESHAPE AS A VIEW (E3's small-op cuts): a Reshape's output is its input's own buffer, no copy dispatched (its block made 10
    /// copies a block forward, 160 a row: 0.78 ms of 20.65 at T 64). A buffer more than one tensor holds is
    /// counted in `held`; it is released with its last holder. Its grads are never views. INCUBATOR_VK_VIEWS=0 copies, by word.
    pub views: bool,
    held: HashMap<ash::vk::Buffer, usize>,
    /// E3's L3: each attention forward's row lse (st [2 H T], attn_tile.comp FWD writes its even words) kept by its inputs (q, k,
    /// v) until its backward reads it, so the backward needs no forward again (it sums delta from the forward's own output, DELTA);
    /// `attn_out` finds an entry by its output, which drops it when freed first (a held block, a forward with no backward). A
    /// backward that finds none recomputes (STATS).
    attn_cache: HashMap<(BufId, BufId, BufId), (BufId, DeviceBuffer)>,
    attn_out: HashMap<BufId, (BufId, BufId, BufId)>,
    /// the cache above on (INCUBATOR_VK_ATTN_KEEP=0 recomputes the stats every backward, by word, for a read beside it)
    pub attn_keep: bool,
    /// E3's L3 on L4: the attention's matmuls on bf16 cooperative matrices where the device opened them (INCUBATOR_VK_ATTN_CM=0
    /// keeps the f32 tiles under L4, by word, for a read beside it)
    pub attn_cm: bool,
    pub poison: bool,
    /// E3's L4 (INCUBATOR_LIFT_F16_COOPMAT, on a device with bf16 cooperative matrices): a frozen weight given a bf16 shadow
    /// (`shadow_bf16`: W and W^T in bf16) has its x . W^T and its dX = g . W run on our clean-room
    /// `mm_cm_bf16.comp`, the activation or grad rounded to bf16 on the way in, f32 accumulate and out. Keyed by the weight's id:
    /// (W [N, K], W^T [K, N], N, K)
    shadows: HashMap<BufId, (DeviceBuffer, DeviceBuffer, usize, usize)>,
    /// submits made by flushes (the recorder's own count beside `dispatches`)
    pub flushes: std::cell::Cell<u64>,
    /// the flushes' wall: recording the sets (host) and the submit and its wait (the device's work and the submit's own cost)
    pub flush_prep_secs: std::cell::Cell<f64>,
    pub flush_wait_secs: std::cell::Cell<f64>,
    /// microbenchmark inside the recorder (vk::profile): when on, every recorded dispatch is timed on the device's clock and bucketed
    /// by its label (`label`) under the phase the walk names. Off by default; INCUBATOR_VK_PROFILE=1 or `profile_on`.
    profiler: std::cell::RefCell<Option<super::profile::Profiler>>,
    /// CHUNKED RECORDING (item 4): every `chunk` recorded dispatches (INCUBATOR_VK_CHUNK, 64: main's bound on one submission; 0 never) go to the queue at once,
    /// unwaited, so the card works while the host records what comes next; a host read or write waits for them all (`flush`).
    /// Each command buffer opens with a compute barrier, so its dispatches are ordered after every earlier submission's, and
    /// a buffer freed under them is held (main's deferred frees) until the wait gives its space back. Off under the profiler.
    pub chunk: usize,
    inflight: std::cell::RefCell<Vec<(vk::CommandBuffer, vk::Fence, vk::DescriptorPool)>>,
    /// The Gpu `gpu` borrows, owned here and declared last so it is dropped after every arena, kernel and buffer above (a
    /// struct's fields drop in declaration order). Each VkDevice once leaked its Gpu (its instance, device, command pool and
    /// its fd to the driver) for the process's life: a slate opening a device a test left every one of them standing.
    _owner: GpuOwner,
}

/// A Gpu owned by one VkDevice, freed when it drops (after `VkDevice::drop` settles and returns its buffers).
struct GpuOwner(*mut Gpu);

impl Drop for GpuOwner {
    fn drop(&mut self) {
        // SAFETY: made by Box::into_raw in VkDevice::open and dropped once, after every borrower declared before it
        unsafe { drop(Box::from_raw(self.0)) };
    }
}

/// One dispatch recorded and not yet submitted.
struct Pending {
    s: Shader,
    /// (buffer, byte offset, byte range): a whole buffer is (b, 0, WHOLE_SIZE); a view (`dispatch_views`) a part of one
    bufs: Vec<(vk::Buffer, u64, u64)>,
    push: Vec<u8>,
    g: [u32; 3],
}

/// Fail closed before `settle()` destroys deferred `vk::Buffer` handles if any queued or in-flight
/// work remains unsubmitted/unwaited.
fn ensure_settled_empty(pending_len: usize, inflight_len: usize) -> Result<()> {
    if pending_len > 0 || inflight_len > 0 {
        return Err(err(format!(
            "settle invariant violated: pending={pending_len} inflight={inflight_len} still non-empty before freeing deferred buffers"
        )));
    }
    Ok(())
}

/// Fail closed before `vkUpdateDescriptorSets` if any queued `vk::Buffer` handle is null or no
/// longer owned as a live allocation, naming the exact dispatch, shader, binding, and handle.
fn validate_pending_buffers(list: &[Pending], is_live: impl Fn(vk::Buffer) -> bool) -> Result<()> {
    for (di, p) in list.iter().enumerate() {
        for (bi, &(b, _, _)) in p.bufs.iter().enumerate() {
            if b == vk::Buffer::null() || !is_live(b) {
                return Err(err(format!(
                    "recorder submit refused stale/unknown vk::Buffer {b:?} at dispatch {di}/{} ({:?}) binding {bi}/{}",
                    list.len(),
                    p.s,
                    p.bufs.len(),
                )));
            }
        }
    }
    Ok(())
}

/// The least read worth a copy through staging (a submit costs ~50 us; a small read of mapped VRAM costs less).
pub const STAGE_MIN: usize = 1 << 16;

impl VkDevice {
    /// The device opened (INCUBATOR_VK_LOADER, INCUBATOR_VK_DEVICE as vk::Gpu reads them) and held for the process's life, with
    /// `persist_bytes` for params and `step_bytes` for a step's buffers.
    pub fn open(persist_bytes: u64, step_bytes: u64) -> std::result::Result<VkDevice, String> {
        let lifts = DeviceLifts::from_process()?;
        Self::open_with(persist_bytes, step_bytes, lifts)
    }

    /// Open a specific Vulkan physical device index (or default auto-pick when `None`).
    pub fn open_on(explicit: Option<usize>, persist_bytes: u64, step_bytes: u64) -> std::result::Result<VkDevice, String> {
        let lifts = DeviceLifts::from_process()?;
        Self::open_with_gpu(Gpu::open_index(explicit)?, persist_bytes, step_bytes, lifts)
    }

    /// `open` with the arc-2 lifts handed in rather than read from the process (a test names its own: red on regression).
    pub fn open_with(persist_bytes: u64, step_bytes: u64, lifts: DeviceLifts) -> std::result::Result<VkDevice, String> {
        Self::open_with_gpu(Gpu::open()?, persist_bytes, step_bytes, lifts)
    }

    fn open_with_gpu(gpu_owned: Gpu, persist_bytes: u64, step_bytes: u64, lifts: DeviceLifts) -> std::result::Result<VkDevice, String> {
        // the Gpu is this device's own, released last (GpuOwner below): a local declared first is dropped last, so a refusal
        // after it frees what was made before it, then the Gpu
        let owner = GpuOwner(Box::into_raw(Box::new(gpu_owned)));
        let gpu: &'static Gpu = unsafe { &*owner.0 };
        let mut persist = DeviceArena::new(gpu, "devtape-params", persist_bytes.max(1 << 16))?;
        let step = DeviceArena::new(gpu, "devtape-step", step_bytes.max(1 << 16))?;
        let dummy = persist.upload("devtape-dummy", &[0u8; 16])?;
        let stage_reads = !persist.host_cached() && std::env::var("INCUBATOR_VK_STAGE").as_deref() != Ok("0");
        let keep_subnormals = gpu.denorm_preserve_f32 && std::env::var("INCUBATOR_VK_DENORMS").as_deref() != Ok("flush");
        let DeviceLifts { fused_head, expert_fold, mxfp4_experts } = lifts;
        Ok(VkDevice {
            gpu,
            accounts: Arena::new(),
            persist,
            step,
            bufs: HashMap::new(),
            kernels: HashMap::new(),
            dummy: Some(dummy),
            seq: 0,
            dispatches: 0,
            stage_reads,
            stage: std::cell::RefCell::new(None),
            keep_subnormals,
            fused_head,
            expert_fold,
            mxfp4_experts,
            record: false,
            pending: std::cell::RefCell::new(Vec::new()),
            deferred: Vec::new(),
            deferred_bytes: 0,
            owed: std::collections::HashSet::new(),
            lazy_zero: std::env::var("INCUBATOR_VK_LAZY_ZERO").as_deref() != Ok("0"),
            views: std::env::var("INCUBATOR_VK_VIEWS").as_deref() != Ok("0"),
            held: HashMap::new(),
            attn_cache: HashMap::new(),
            attn_out: HashMap::new(),
            attn_keep: std::env::var("INCUBATOR_VK_ATTN_KEEP").as_deref() != Ok("0"),
            attn_cm: std::env::var("INCUBATOR_VK_ATTN_CM").as_deref() != Ok("0"),
            shadows: HashMap::new(),
            poison: std::env::var("INCUBATOR_VK_POISON").as_deref() == Ok("1"),
            flushes: std::cell::Cell::new(0),
            flush_prep_secs: std::cell::Cell::new(0.0),
            flush_wait_secs: std::cell::Cell::new(0.0),
            profiler: std::cell::RefCell::new(None),
            chunk: std::env::var("INCUBATOR_VK_CHUNK").ok().and_then(|v| v.parse().ok()).unwrap_or(64),
            inflight: std::cell::RefCell::new(Vec::new()),
            touches: std::rc::Rc::new(HostTouches::default()),
            _owner: owner,
        })
        .and_then(|mut d| {
            if std::env::var("INCUBATOR_VK_PROFILE").as_deref() == Ok("1") {
                d.profile_on()?;
            }
            Ok(d)
        })
    }

    /// Turn the recorder's profiler on (refused by name where the device has no timestamps); it reads recorded dispatches only.
    pub fn profile_on(&mut self) -> std::result::Result<(), String> {
        if self.profiler.borrow().is_none() {
            *self.profiler.borrow_mut() = Some(super::profile::Profiler::new(self.gpu)?);
        }
        Ok(())
    }

    /// E3's L4: a bf16 shadow of frozen weight `w` ([N, K], Persistent): W and W^T in bf16 on the device, so its matmuls run on
    /// bf16 cooperative matrices. Refused by name unless the device was opened with the lift and has bf16 coopmat.
    pub fn shadow_bf16(&mut self, w: &Tensor) -> Result<()> {
        if !self.gpu.coopmat_bf16 {
            return Err(err("shadow_bf16: L4 needs INCUBATOR_LIFT_F16_COOPMAT=1 on a device with bf16 cooperative matrices".into()));
        }
        let (n, k) = match w.shape[..] {
            [n, k] => (n, k),
            _ => return Err(err(format!("shadow_bf16: a weight is [N, K], got {:?}", w.shape))),
        };
        // a shadow is for its frozen body: a step's buffer is not a weight, and a weight that takes a grad is refused at its grad
        // (backward, by name); a device-side write to a shadowed weight reshadows it (reshadow)
        match self.bufs.get(&w.id) {
            Some((_, Life::Persistent)) => {}
            Some(_) => return Err(err(format!("shadow_bf16: buffer {} is a step's, not a frozen weight", w.id))),
            None => return Err(err(format!("shadow_bf16: no device buffer {}", w.id))),
        }
        if self.shadows.contains_key(&w.id) {
            return self.reshadow(w);
        }
        let src = self.buf(w)?.clone();
        let bytes = (n * k).div_ceil(2) as u64 * 4;
        self.seq += 1;
        let w16 = self.persist.alloc(&format!("devtape-bf16-{}", self.seq), bytes, Life::Persistent).map_err(err)?;
        let wt16 = self.persist.alloc(&format!("devtape-bf16t-{}", self.seq), bytes, Life::Persistent).map_err(err)?;
        self.cvt16(&src, &w16, n, k, false)?;
        self.cvt16(&src, &wt16, n, k, true)?;
        self.shadows.insert(w.id, (w16, wt16, n, k));
        Ok(())
    }

    /// A weight's two bf16 shadows as bytes (as is, transposed), the device settled first; None where it has none (a test's read)
    #[cfg(test)]
    #[allow(dead_code)]
    pub(crate) fn shadow_bytes(&self, id: BufId) -> Option<(Vec<u8>, Vec<u8>)> {
        let (w16, wt16, n, k) = self.shadows.get(&id)?.clone();
        let len = (n * k).div_ceil(2) * 4;
        Some((self.persist.read_bytes(&w16, len), self.persist.read_bytes(&wt16, len)))
    }

    /// A weight written again after its bf16 shadow was made (by the host: upload, upload_words; on the device: sit_adamw,
    /// zero_tensor): the shadow made again from it, so its L4 matmuls never read the old weight (green on regression: an upload after
    /// shadow_bf16 read the stale shadow; red's low on regression: the AdamW kernel's write too). Nothing where it has none.
    fn reshadow(&mut self, t: &Tensor) -> Result<()> {
        let Some((w16, wt16, n, k)) = self.shadows.get(&t.id).cloned() else { return Ok(()) };
        let src = self.buf(t)?.clone();
        self.cvt16(&src, &w16, n, k, false)?;
        self.cvt16(&src, &wt16, n, k, true)
    }

    /// cvt16.comp: `src` [r, c] f32 into `dst` as bf16, as is or transposed ([c, r])
    fn cvt16(&mut self, src: &DeviceBuffer, dst: &DeviceBuffer, r: usize, c: usize, transposed: bool) -> Result<()> {
        let push: Vec<u8> = [transposed as u32, r as u32, c as u32].iter().flat_map(|w| w.to_le_bytes()).collect();
        let g = ((r * c).div_ceil(2) as u32).div_ceil(64);
        self.dispatch(Shader::Cvt16, &[src, dst], &push, [g.min(65_535), g.div_ceil(65_535), 1])
    }

    /// A [rows, cols] f32 view of `b` starting `byte` bytes in: whole when it is the whole buffer from 0
    fn view(b: &DeviceBuffer, byte: u64, rows: usize, cols: usize) -> (DeviceBuffer, u64, u64) {
        (b.clone(), byte, (rows * cols * 4) as u64)
    }

    /// C [m, n] f32 = x [m, k] (f32, rounded to bf16 here) . W16^T, W16 [n, k] bf16: clean-room mm_cm_bf16.comp
    fn mm_bf16(&mut self, x: &DeviceBuffer, w16: &DeviceBuffer, c: &DeviceBuffer, m: usize, n: usize, k: usize) -> Result<()> {
        self.mm_bf16_at((x, 0), w16, (c, 0), m, n, k)
    }

    /// `mm_bf16` on views: x's rows from byte `x.1`, C's from byte `c.1` (grouped rows / expert slices). Under one workgroup
    /// a CU at the smallest coopmat tile, K is split across Z slices (each slice's partial into a step slab, acc.comp mode 2
    /// sums the slabs in slice order).
    fn mm_bf16_at(&mut self, x: (&DeviceBuffer, u64), w16: &DeviceBuffer, c: (&DeviceBuffer, u64), m: usize, n: usize, k: usize) -> Result<()> {
        let xw = self.temp((m * k).div_ceil(2))?;
        let (xv, cv) = (Self::view(x.0, x.1, m, k), Self::view(c.0, c.1, m, n));
        let r = (|| -> Result<()> {
            let push_cvt: Vec<u8> = [0u32, m as u32, k as u32].iter().flat_map(|w| w.to_le_bytes()).collect();
            let g_cvt = ((m * k).div_ceil(2) as u32).div_ceil(64);
            self.dispatch_views(Shader::Cvt16, &[(&xv.0, xv.1, xv.2), (&xw, 0, xw.size)], &push_cvt, [g_cvt.min(65_535), g_cvt.div_ceil(65_535), 1])?;
            // Pick the largest coopmat tile whose grid reaches one workgroup per CU (64):
            // (4,4) -> 128x128 for large M > 256, (2,2) -> 64x64 medium, (1,2) -> 32x64 small.
            let grid_for = |wm: u8, wn: u8| -> [u32; 3] {
                [(n as u32).div_ceil(32 * wn as u32), (m as u32).div_ceil(32 * wm as u32), 1]
            };
            let (wm, wn) = if m > 256 && grid_for(4, 4)[0] * grid_for(4, 4)[1] >= 64 {
                (4u8, 4u8)
            } else if grid_for(2, 2)[0] * grid_for(2, 2)[1] >= 64 {
                (2u8, 2u8)
            } else {
                (1u8, 2u8)
            };
            let g = grid_for(wm, wn);
            let (slices, k_split) = bf16_k_split(g[0] * g[1], k);
            let ks = if slices <= 1 { 0u32 } else { k_split as u32 };
            let push: Vec<u8> = [m as u32, n as u32, k as u32, ks].iter().flat_map(|w| w.to_le_bytes()).collect();
            let sh = Shader::MmCmBf16(wm, wn);
            if slices <= 1 {
                return self.dispatch_views(sh, &[(&xw, 0, xw.size), (w16, 0, w16.size), (&cv.0, cv.1, cv.2)], &push, g);
            }
            let slab = self.temp(slices * m * n)?;
            let r = self
                .dispatch_views(sh, &[(&xw, 0, xw.size), (w16, 0, w16.size), (&slab, 0, slab.size)], &push, [g[0], g[1], slices as u32])
                .and_then(|_| {
                    let n_out = m * n;
                    let push_acc: Vec<u8> = [2u32, n_out as u32, slices as u32].iter().flat_map(|w| w.to_le_bytes()).collect();
                    self.dispatch_views(Shader::Acc, &[(&slab, 0, slab.size), (&cv.0, cv.1, cv.2)], &push_acc, groups(n_out))
                });
            self.drop_temp(slab)?;
            r
        })();
        self.drop_temp(xw)?;
        r
    }

    /// Public door for a grouped or sliced matmul on L4 (incubator-v2-e4's composition): rows [x_row, x_row + m) of `x` ([*, K]
    /// f32) times frozen weight `w`'s bf16 shadow transposed ([N, K]; `transposed` reads its W^T, i.e. g . W) into rows [c_row,
    /// c_row + m) of `c` ([*, N] f32, written whole there). Recorded only; each row offset's bytes on the storage alignment.
    #[allow(clippy::too_many_arguments)]
    pub fn mm_bf16_rows(&mut self, x: &Tensor, x_row: usize, w: &Tensor, transposed: bool, c: &Tensor, c_row: usize, m: usize) -> Result<()> {
        let (w16, wt16, n, k) = self.shadows.get(&w.id).cloned().ok_or_else(|| err("mm_bf16_rows: the weight has no bf16 shadow (shadow_bf16)".into()))?;
        let (wq, n, k) = if transposed { (wt16, k, n) } else { (w16, n, k) };
        if *x.shape.last().unwrap_or(&0) != k || *c.shape.last().unwrap_or(&0) != n {
            return Err(err(format!("mm_bf16_rows: x {:?} and c {:?} against W's [{n}, {k}]", x.shape, c.shape)));
        }
        if (x_row + m) * k > x.numel() || (c_row + m) * n > c.numel() {
            return Err(err(format!("mm_bf16_rows: rows {x_row}+{m} of x or {c_row}+{m} of c past their tensors")));
        }
        let bx = self.buf(x)?.clone();
        let bc = self.buf(c)?.clone();
        self.mm_bf16_at((&bx, (x_row * k * 4) as u64), &wq, (&bc, (c_row * n * 4) as u64), m, n, k)
    }

    /// Turn the profiler off (its buckets go with it): a timed run reads the recorder without the timestamps between dispatches.
    pub fn profile_off(&mut self) {
        *self.profiler.borrow_mut() = None;
    }

    /// The phase the next flushed dispatches are bucketed under (a walk's "fwd", "bwd", "step").
    pub fn profile_phase(&self, phase: &str) {
        if let Some(p) = self.profiler.borrow_mut().as_mut() {
            p.phase = phase.to_string();
        }
    }

    /// The profiler's buckets, heaviest first, and its rollup by phase and kernel; empty when it is off. Clears the buckets.
    pub fn profile_take(&self) -> Vec<(String, String, super::profile::Bucket)> {
        match self.profiler.borrow_mut().as_mut() {
            Some(p) => {
                let r = p.report();
                p.clear();
                r
            }
            None => Vec::new(),
        }
    }

    /// For a test (every arc-2 kernel it holds on, named here and never read from the process's env; each lift's off path
    /// is read by its own test, which turns its field off): the device, or None after saying SKIPPED (INCUBATOR_VK=1 makes a missing device a failure, 0 skips by word).
    pub fn for_test(test: &str, persist_bytes: u64, step_bytes: u64) -> Option<VkDevice> {
        match std::env::var("INCUBATOR_VK").ok().as_deref() {
            Some("0") => {
                println!("SKIPPED: {test}: INCUBATOR_VK=0");
                None
            }
            Some("1") => Some(VkDevice::open_with(persist_bytes, step_bytes, DeviceLifts::ALL_ON).unwrap_or_else(|e| panic!("INCUBATOR_VK=1 asked for a device: {e}"))),
            _ => match VkDevice::open_with(persist_bytes, step_bytes, DeviceLifts::ALL_ON) {
                Ok(d) => Some(d),
                Err(e) => {
                    println!("SKIPPED: {test}: no Vulkan device opened ({e}); INCUBATOR_VK=1 makes that a failure");
                    None
                }
            },
        }
    }

    /// the step block's high water (bytes) and its capacity: a step's buffers are bumped and the block resets only when it
    /// empties (end_step), so this is one step's whole footprint
    pub fn step_high_water(&self) -> (u64, u64) {
        (self.step.plan.high_water, self.step.plan.capacity)
    }

    /// Lower the step block's high water to what stands now (its top), so the next steps' peak reads alone (microbenchmark's
    /// footprint of one op against another, read in one process)
    pub fn step_high_water_reset(&mut self) {
        self.step.plan.high_water = self.step.plan.top;
    }

    pub fn name(&self) -> &str {
        &self.gpu.name
    }

    /// A replay held to torch's tape needs f32 subnormals kept as torch keeps them (a device flushing them parted 1.weight's
    /// masked count by exactly 2175, regression): refused on a device without shaderDenormPreserveFloat32 unless
    /// INCUBATOR_VK_DENORMS=flush names the flush, so a flushed read is never taken for a kept one.
    pub fn refuse_flushed_subnormals(&self, what: &str) -> Result<()> {
        if self.gpu.denorm_preserve_f32 || std::env::var("INCUBATOR_VK_DENORMS").as_deref() == Ok("flush") {
            return Ok(());
        }
        Err(err(format!(
            "{what}: {} cannot keep f32 subnormals (no shaderDenormPreserveFloat32) and torch keeps them; INCUBATOR_VK_DENORMS=flush names the flush to walk anyway",
            self.gpu.name
        )))
    }

    /// `n` f32 of `b` read through host-cached staging: one copy on the queue (the compute writes before it made visible to the
    /// transfer, the transfer to the host), then a cached read. The staging block grows to the largest read and is reused.
    fn read_staged(&self, b: &DeviceBuffer, n: usize) -> Result<Vec<f32>> {
        let bytes = (n * 4) as u64;
        let mut slot = self.stage.borrow_mut();
        if slot.as_ref().is_none_or(|a| a.plan.capacity < bytes) {
            slot.take();
            *slot = Some(DeviceArena::new_host_cached(self.gpu, "devtape-stage", bytes.next_power_of_two().max(1 << 20)).map_err(err)?);
        }
        let arena = slot.as_mut().unwrap();
        let dst = arena.alloc("devtape-stage-read", bytes, Life::Step).map_err(err)?;
        let d = &self.gpu.device;
        let (src, dstb) = (b.buffer, dst.buffer);
        let copied = self.gpu.submit_once(|cb| unsafe {
            let before = [vk::MemoryBarrier::default().src_access_mask(vk::AccessFlags::SHADER_WRITE).dst_access_mask(vk::AccessFlags::TRANSFER_READ)];
            d.cmd_pipeline_barrier(cb, vk::PipelineStageFlags::COMPUTE_SHADER, vk::PipelineStageFlags::TRANSFER, vk::DependencyFlags::empty(), &before, &[], &[]);
            d.cmd_copy_buffer(cb, src, dstb, &[vk::BufferCopy { src_offset: 0, dst_offset: 0, size: bytes }]);
            let after = [vk::MemoryBarrier::default().src_access_mask(vk::AccessFlags::TRANSFER_WRITE).dst_access_mask(vk::AccessFlags::HOST_READ)];
            d.cmd_pipeline_barrier(cb, vk::PipelineStageFlags::TRANSFER, vk::PipelineStageFlags::HOST, vk::DependencyFlags::empty(), &after, &[], &[]);
        });
        let out = copied.map(|_| arena.read_f32(&dst, n));
        arena.free(dst).map_err(err)?;
        arena.reset().map_err(err)?;
        out.map_err(err)
    }

    fn kernel(&mut self, s: Shader) -> Result<()> {
        if !self.kernels.contains_key(&s) {
            let (name, spv, bindings, push) = s.spec(self.keep_subnormals);
            if spv.is_empty() {
                return Err(err(format!("{name}: this build's glslc could not compile it (bf16 cooperative matrices need GL_EXT_bfloat16)")));
            }
            let spirv = spv.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
            let spec = match s {
                Shader::MmTile(tm, tn) => vec![(0, super::pipeline::SpecValue::U32(tm as u32)), (1, super::pipeline::SpecValue::U32(tn as u32))],
                Shader::AttnCm | Shader::AttnCmBwd => vec![(0, super::pipeline::SpecValue::U32(4 * self.gpu.subgroup_size))],
                Shader::MmCmBf16(wm, wn) => vec![
                    (0, super::pipeline::SpecValue::U32(4 * self.gpu.subgroup_size)),
                    (1, super::pipeline::SpecValue::U32(wm as u32)),
                    (2, super::pipeline::SpecValue::U32(wn as u32)),
                ],
                Shader::AttnTile | Shader::AttnTileBwd => {
                    let sh = self.gpu.limits().max_compute_shared_memory_size;
                    vec![(0, super::pipeline::SpecValue::U32(attn_maxd(sh) as u32)), (1, super::pipeline::SpecValue::U32(attn_dc(sh) as u32))]
                }
                _ => vec![],
            };
            // the coopmat tiles are written for four whole subgroups of the device's size
            let cm = matches!(s, Shader::AttnCm | Shader::AttnCmBwd | Shader::MmCmBf16(..));
            let ks = KernelSpec {
                name: name.into(),
                spirv,
                entry: "main".into(),
                bindings,
                push_size: push,
                spec,
                required_subgroup: if cm { self.gpu.subgroup_size } else { 0 },
                full_subgroups: cm,
            };
            let k = Kernel::new(self.gpu, &ks).map_err(err)?;
            self.kernels.insert(s, k);
        }
        Ok(())
    }

    fn dispatch(&mut self, s: Shader, bufs: &[&DeviceBuffer], push: &[u8], g: [u32; 3]) -> Result<()> {
        // a grid past the device's own count would be cut short by the driver without a word (Vulkan only promises 65535 an
        // axis; the red team read MoltenVK's 2^30): refused by name instead
        let max = self.gpu.limits().max_compute_work_group_count;
        if (0..3).any(|i| g[i] > max[i]) {
            return Err(err(format!("{:?}: a grid of {g:?} workgroups past this device's {max:?}", s)));
        }
        self.kernel(s)?;
        if self.record {
            self.pending.borrow_mut().push(Pending { s, bufs: bufs.iter().map(|b| (b.buffer, 0, vk::WHOLE_SIZE)).collect(), push: push.to_vec(), g });
            self.recorded_one()?;
        } else {
            self.kernels[&s].dispatch(bufs, push, g).map_err(err)?;
        }
        self.dispatches += 1;
        Ok(())
    }

    /// After a dispatch is recorded: the frees held under recorded work past 512 MiB settle it all (their space back); else a
    /// full chunk goes to the queue unwaited; with chunks off or under the profiler, 64 recorded dispatches settle. Either way no
    /// one command buffer holds more than its bound, so a submission stays well under amdgpu's lockup timeout.
    fn recorded_one(&mut self) -> Result<()> {
        let n = self.pending.borrow().len();
        if self.deferred_bytes >= (512 << 20) {
            self.settle()
        } else if self.chunk > 0 && self.profiler.borrow().is_none() {
            if n >= self.chunk { self.submit(false) } else { Ok(()) }
        } else if n >= 64 {
            self.settle()
        } else {
            Ok(())
        }
    }

    /// A dispatch over views (buffer, byte offset, byte length): recorded only (a view is a descriptor's offset and range); each
    /// offset a multiple of minStorageBufferOffsetAlignment, refused by name otherwise
    fn dispatch_views(&mut self, s: Shader, views: &[(&DeviceBuffer, u64, u64)], push: &[u8], g: [u32; 3]) -> Result<()> {
        if !self.record {
            // unrecorded, only whole buffers (Kernel::dispatch binds each whole)
            if views.iter().all(|(b, off, len)| *off == 0 && *len >= b.size) {
                let bufs: Vec<&DeviceBuffer> = views.iter().map(|v| v.0).collect();
                return self.dispatch(s, &bufs, push, g);
            }
            return Err(err(format!("{s:?}: a dispatch over part of a buffer needs the recorder (record on)")));
        }
        let align = self.gpu.limits().min_storage_buffer_offset_alignment.max(1);
        if let Some((_, off, _)) = views.iter().find(|(_, off, _)| off % align != 0) {
            return Err(err(format!("{s:?}: a view at byte {off} is off this device's storage offset alignment ({align})")));
        }
        if let Some((b, off, len)) = views.iter().find(|(b, off, len)| off + len > b.size) {
            return Err(err(format!("{s:?}: a view [{off}, {}) past its buffer's {} bytes", off + len, b.size)));
        }
        let max = self.gpu.limits().max_compute_work_group_count;
        if (0..3).any(|i| g[i] > max[i]) {
            return Err(err(format!("{:?}: a grid of {g:?} workgroups past this device's {max:?}", s)));
        }
        self.kernel(s)?;
        self.pending.borrow_mut().push(Pending { s, bufs: views.iter().map(|(b, off, len)| (b.buffer, *off, *len)).collect(), push: push.to_vec(), g });
        self.recorded_one()?;
        self.dispatches += 1;
        Ok(())
    }

    /// Submit every recorded dispatch (Vk::run's shape: a set each from one pool, a compute barrier between dispatches, a host
    /// barrier at the end) and wait for it and every chunk before it.
    pub fn flush(&self) -> Result<()> {
        self.submit(true)
    }

    /// Wait for every chunk in flight and free what each held
    fn drain(&self) -> Result<()> {
        let t_wait = std::time::Instant::now();
        let mut first = None;
        for (cb, fence, dpool) in std::mem::take(&mut *self.inflight.borrow_mut()) {
            let r = self.gpu.finish(cb, fence);
            unsafe { self.gpu.device.destroy_descriptor_pool(dpool, None) };
            if let (Err(e), None) = (r, &first) {
                first = Some(e);
            }
        }
        self.flush_wait_secs.set(self.flush_wait_secs.get() + t_wait.elapsed().as_secs_f64());
        first.map_or(Ok(()), |e| Err(err(e)))
    }

    /// The recorded dispatches to the queue: one command buffer, waited for (with every chunk before it) when `wait`, else left
    /// in flight (a chunk; never under the profiler, which reads each dispatch's timestamps after its own wait)
    fn submit(&self, wait: bool) -> Result<()> {
        let list = std::mem::take(&mut *self.pending.borrow_mut());
        if list.is_empty() {
            return if wait { self.drain() } else { Ok(()) };
        }
        if let Err(e) = validate_pending_buffers(&list, |b| {
            self.persist.contains_vk_buffer(b)
                || self.step.contains_vk_buffer(b)
                || self.stage.borrow().as_ref().is_some_and(|a| a.contains_vk_buffer(b))
        }) {
            let _ = self.drain();
            return Err(e);
        }
        let t_prep = std::time::Instant::now();
        let d = &self.gpu.device;
        let n: u32 = list.iter().map(|x| x.bufs.len() as u32).sum();
        let sizes = [vk::DescriptorPoolSize { ty: vk::DescriptorType::STORAGE_BUFFER, descriptor_count: n.max(1) }];
        let dpool = unsafe { d.create_descriptor_pool(&vk::DescriptorPoolCreateInfo::default().max_sets(list.len() as u32).pool_sizes(&sizes), None) }
            .map_err(|e| err(format!("recorder descriptor pool: {e:?}")))?;
        let mut sets = Vec::with_capacity(list.len());
        for x in &list {
            let k = &self.kernels[&x.s];
            let dsls = [k.set_layout()];
            let ds = unsafe { d.allocate_descriptor_sets(&vk::DescriptorSetAllocateInfo::default().descriptor_pool(dpool).set_layouts(&dsls)) }
                .map_err(|e| err(format!("recorder descriptor set: {e:?}")))?[0];
            let infos: Vec<[vk::DescriptorBufferInfo; 1]> = x.bufs.iter().map(|&(b, offset, range)| [vk::DescriptorBufferInfo { buffer: b, offset, range }]).collect();
            let writes: Vec<_> = infos
                .iter()
                .enumerate()
                .map(|(bi, inf)| vk::WriteDescriptorSet::default().dst_set(ds).dst_binding(bi as u32).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).buffer_info(inf))
                .collect();
            unsafe { d.update_descriptor_sets(&writes, &[]) };
            sets.push(ds);
        }
        self.flush_prep_secs.set(self.flush_prep_secs.get() + t_prep.elapsed().as_secs_f64());
        if self.profiler.borrow().is_none() {
            let rec = |cb: vk::CommandBuffer| unsafe {
                // ordered after every earlier submission (a chunk still in flight)
                let mb = [vk::MemoryBarrier::default()
                    .src_access_mask(vk::AccessFlags::SHADER_WRITE | vk::AccessFlags::SHADER_READ | vk::AccessFlags::TRANSFER_WRITE)
                    .dst_access_mask(vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE)];
                d.cmd_pipeline_barrier(cb, vk::PipelineStageFlags::COMPUTE_SHADER | vk::PipelineStageFlags::TRANSFER, vk::PipelineStageFlags::COMPUTE_SHADER, vk::DependencyFlags::empty(), &mb, &[], &[]);
                for (i, (x, ds)) in list.iter().zip(&sets).enumerate() {
                    if i > 0 {
                        let mb = [vk::MemoryBarrier::default()
                            .src_access_mask(vk::AccessFlags::SHADER_WRITE | vk::AccessFlags::SHADER_READ)
                            .dst_access_mask(vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE)];
                        d.cmd_pipeline_barrier(cb, vk::PipelineStageFlags::COMPUTE_SHADER, vk::PipelineStageFlags::COMPUTE_SHADER, vk::DependencyFlags::empty(), &mb, &[], &[]);
                    }
                    let (pipeline, layout) = self.kernels[&x.s].bind_handles();
                    d.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, pipeline);
                    d.cmd_bind_descriptor_sets(cb, vk::PipelineBindPoint::COMPUTE, layout, 0, &[*ds], &[]);
                    if !x.push.is_empty() {
                        d.cmd_push_constants(cb, layout, vk::ShaderStageFlags::COMPUTE, 0, &x.push);
                    }
                    d.cmd_dispatch(cb, x.g[0], x.g[1], x.g[2]);
                }
                let host = [vk::MemoryBarrier::default().src_access_mask(vk::AccessFlags::SHADER_WRITE).dst_access_mask(vk::AccessFlags::HOST_READ | vk::AccessFlags::TRANSFER_READ)];
                d.cmd_pipeline_barrier(cb, vk::PipelineStageFlags::COMPUTE_SHADER, vk::PipelineStageFlags::HOST | vk::PipelineStageFlags::TRANSFER, vk::DependencyFlags::empty(), &host, &[], &[]);
            };
            match self.gpu.submit_async(rec) {
                Ok((cb, fence)) => self.inflight.borrow_mut().push((cb, fence, dpool)),
                Err(e) => {
                    unsafe { d.destroy_descriptor_pool(dpool, None) };
                    let _ = self.drain();
                    return Err(err(e));
                }
            }
            self.flushes.set(self.flushes.get() + 1);
            return if wait { self.drain() } else { Ok(()) };
        }
        // the profiler's path: every chunk before it waited first, then this one alone, its timestamps read after its wait
        self.drain()?;
        let mut prof = self.profiler.borrow_mut();
        if let Some(p) = prof.as_mut() {
            p.prepare(list.len()).map_err(err)?;
        }
        let t_wait = std::time::Instant::now();
        let done = self.gpu.submit_once(|cb| unsafe {
            if let Some(p) = prof.as_ref() {
                p.record_begin(cb, list.len());
            }
            for (i, (x, ds)) in list.iter().zip(&sets).enumerate() {
                if i > 0 {
                    let mb = [vk::MemoryBarrier::default()
                        .src_access_mask(vk::AccessFlags::SHADER_WRITE | vk::AccessFlags::SHADER_READ)
                        .dst_access_mask(vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE)];
                    d.cmd_pipeline_barrier(cb, vk::PipelineStageFlags::COMPUTE_SHADER, vk::PipelineStageFlags::COMPUTE_SHADER, vk::DependencyFlags::empty(), &mb, &[], &[]);
                }
                let (pipeline, layout) = self.kernels[&x.s].bind_handles();
                d.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, pipeline);
                d.cmd_bind_descriptor_sets(cb, vk::PipelineBindPoint::COMPUTE, layout, 0, &[*ds], &[]);
                if !x.push.is_empty() {
                    d.cmd_push_constants(cb, layout, vk::ShaderStageFlags::COMPUTE, 0, &x.push);
                }
                d.cmd_dispatch(cb, x.g[0], x.g[1], x.g[2]);
                if let Some(p) = prof.as_ref() {
                    p.record_after(cb, i);
                }
            }
            let host = [vk::MemoryBarrier::default().src_access_mask(vk::AccessFlags::SHADER_WRITE).dst_access_mask(vk::AccessFlags::HOST_READ | vk::AccessFlags::TRANSFER_READ)];
            d.cmd_pipeline_barrier(cb, vk::PipelineStageFlags::COMPUTE_SHADER, vk::PipelineStageFlags::HOST | vk::PipelineStageFlags::TRANSFER, vk::DependencyFlags::empty(), &host, &[], &[]);
        });
        self.flush_wait_secs.set(self.flush_wait_secs.get() + t_wait.elapsed().as_secs_f64());
        unsafe { d.destroy_descriptor_pool(dpool, None) };
        self.flushes.set(self.flushes.get() + 1);
        done.map_err(err)?;
        if let Some(p) = prof.as_mut() {
            let labels: Vec<String> = list.iter().map(|x| label(x.s, &x.push, x.g)).collect();
            p.harvest(&labels).map_err(err)?;
        }
        Ok(())
    }

    /// Flush, then free what was freed under it (its handles and block space), the step block reset when it empties. A walk
    /// settles at the end of each row and step (its step buffers all freed there), so the step block resets as it did before
    /// the recorder: a buffer allocated before the settle would keep it from emptying.
    pub fn settle(&mut self) -> Result<()> {
        self.submit(true)?;
        ensure_settled_empty(self.pending.borrow().len(), self.inflight.borrow().len())?;
        self.deferred_bytes = 0;
        for (b, life) in std::mem::take(&mut self.deferred) {
            match life {
                Life::Persistent => self.persist.free(b).map_err(err)?,
                Life::Step => self.step.free(b).map_err(err)?,
            }
        }
        self.reset_step_if_empty()
    }

    /// Release a buffer: at once with nothing recorded, else held until the flush that may still read it.
    fn release(&mut self, b: DeviceBuffer, life: Life) -> Result<()> {
        if self.pending.borrow().is_empty() && self.inflight.borrow().is_empty() && self.deferred.is_empty() {
            match life {
                Life::Persistent => self.persist.free(b).map_err(err)?,
                Life::Step => {
                    self.step.free(b).map_err(err)?;
                    self.reset_step_if_empty()?;
                }
            }
        } else {
            self.deferred_bytes += b.size;
            self.deferred.push((b, life));
        }
        Ok(())
    }

    /// A tensor's buffer for any use; a zero it still owes is paid first (lazy zero).
    fn buf(&mut self, t: &Tensor) -> Result<&DeviceBuffer> {
        if self.owed.remove(&t.id) {
            let b = self.bufs.get(&t.id).map(|b| b.0.clone()).ok_or_else(|| err(format!("no device buffer {}", t.id)))?;
            self.zero(&b, tensor_words(t))?;
        }
        self.bufs.get(&t.id).map(|b| &b.0).ok_or_else(|| err(format!("no device buffer {}", t.id)))
    }

    /// A tensor's buffer about to be written whole by one kernel: its owed zero is dropped, never paid (NaN-filled under poison).
    fn buf_whole(&mut self, t: &Tensor) -> Result<DeviceBuffer> {
        let b = self.bufs.get(&t.id).map(|b| b.0.clone()).ok_or_else(|| err(format!("no device buffer {}", t.id)))?;
        if self.owed.remove(&t.id) && self.poison {
            self.fill_nan(&b, tensor_words(t))?;
        }
        Ok(b)
    }

    fn fill_nan(&mut self, b: &DeviceBuffer, n: usize) -> Result<()> {
        let push: Vec<u8> = [3u32, n as u32, 0].iter().flat_map(|w| w.to_le_bytes()).collect();
        let d = self.dummy.take().expect("the dummy buffer");
        let r = self.dispatch(Shader::Acc, &[&d, b], &push, groups(n));
        self.dummy = Some(d);
        r
    }

    fn f32_only(op: &Op, ts: &[&Tensor]) -> Result<()> {
        match ts.iter().find(|t| t.dtype != DType::F32) {
            Some(t) => Err(err(format!("{}: the device tape holds f32 only today; buffer {} is {:?}", op.name(), t.id, t.dtype))),
            None => Ok(()),
        }
    }

    /// Allocate a step buffer, settling pending recorded dispatches + deferred frees if the step arena is full.
    fn step_alloc(&mut self, name: &str, bytes: u64) -> Result<DeviceBuffer> {
        match self.step.alloc(name, bytes, Life::Step) {
            Ok(b) => Ok(b),
            Err(_) if !self.deferred.is_empty() => {
                self.settle()?;
                self.step.alloc(name, bytes, Life::Step).map_err(err)
            }
            Err(e) => Err(err(e)),
        }
    }

    /// A step buffer of `n` f32 values the map uses for itself (a backward's contribution, ids, a permute's words).
    fn temp(&mut self, n: usize) -> Result<DeviceBuffer> {
        self.seq += 1;
        let tag = format!("devtape-tmp{}", self.seq);
        self.step_alloc(&tag, (n.max(1) * 4) as u64)
    }

    /// An op's params (ids, perm and tile words, shapes): the one upload the map may make, counted apart from value copies
    /// (HostTouches::params). Never a tensor's values: those go through `temp_values` and count as host touches in the map.
    fn temp_params(&mut self, w: &[u32]) -> Result<DeviceBuffer> {
        self.touches.params.set(self.touches.params.get() + u64::from(self.touches.in_map.get()));
        self.upload_words_step(w)
    }

    /// Values handed in from the host (a door that reads its own buffers: expert_fold, grouped_mxfp4): an upload of values,
    /// so inside the map it counts as a host touch (red on regression: never subtracted as a param).
    fn temp_values(&mut self, w: &[u32]) -> Result<DeviceBuffer> {
        self.upload_words_step(w)
    }

    fn upload_words_step(&mut self, w: &[u32]) -> Result<DeviceBuffer> {
        self.seq += 1;
        let bytes: Vec<u8> = w.iter().flat_map(|x| x.to_le_bytes()).collect();
        let tag = format!("devtape-words{}", self.seq);
        match self.step.upload(&tag, &bytes) {
            Ok(b) => Ok(b),
            Err(_) if !self.deferred.is_empty() => {
                self.settle()?;
                self.step.upload(&tag, &bytes).map_err(err)
            }
            Err(e) => Err(err(e)),
        }
    }

    fn drop_temp(&mut self, b: DeviceBuffer) -> Result<()> {
        self.release(b, Life::Step)
    }

    fn reset_step_if_empty(&mut self) -> Result<()> {
        if self.step.accounts.live_count() == 0 {
            self.step.reset().map_err(err)?;
        }
        Ok(())
    }

    fn zero(&mut self, b: &DeviceBuffer, n: usize) -> Result<()> {
        let push: Vec<u8> = [1u32, n as u32, 0].iter().flat_map(|w| w.to_le_bytes()).collect();
        let d = self.dummy.take().expect("the dummy buffer");
        let r = self.dispatch(Shader::Acc, &[&d, b], &push, groups(n));
        self.dummy = Some(d);
        r
    }

    fn accumulate(&mut self, dst: &DeviceBuffer, src: &DeviceBuffer, n: usize) -> Result<()> {
        let push: Vec<u8> = [0u32, n as u32, 0].iter().flat_map(|w| w.to_le_bytes()).collect();
        self.dispatch(Shader::Acc, &[src, dst], &push, groups(n))
    }

    /// The lean head's forward on the device (head.comp PART then COMB): its aux block (zt, lse, the spans' partials) handed
    /// back for a backward to read, and `lp` written into `out` when given. Never a [T, V].
    #[allow(clippy::too_many_arguments)]
    fn head_lse(&mut self, h: &DeviceBuffer, w: &DeviceBuffer, targets: &[u32], hs: &[usize], ws: &[usize], cap: Option<f64>, out: Option<&DeviceBuffer>) -> Result<DeviceBuffer> {
        let (t, d, v) = (hs[0], hs[1], ws[0]);
        let spans = v.div_ceil(HEAD_SPAN);
        let aux = self.temp(2 * t + 2 * t * spans)?;
        let tg = self.temp_params(targets)?;
        let lp = match out {
            Some(o) => o.clone(),
            None => self.temp(t)?,
        };
        let p = |mode| P { mode, n: t as u32, a: v as u32, b: d as u32, c: spans as u32, s: cap.unwrap_or(0.0) as f32, ..P::default() };
        let dm = self.dummy.take().expect("the dummy buffer");
        let r = self
            .dispatch(Shader::Head, &[h, w, &tg, &dm, &aux, &lp, &dm], &p(head_mode::PART).bytes(), [spans as u32, t.div_ceil(64) as u32, 1])
            .and_then(|_| self.dispatch(Shader::Head, &[h, w, &tg, &dm, &aux, &lp, &dm], &p(head_mode::COMB).bytes(), [t.div_ceil(256) as u32, 1, 1]));
        self.dummy = Some(dm);
        self.drop_temp(tg)?;
        if out.is_none() {
            self.drop_temp(lp)?;
        }
        r.map(|_| aux)
    }

    /// The lean head's backward (head.comp): the forward's lse recomputed (a backward is a function of its inputs alone), then
    /// a [64, V] chunk of the logits' grad at a time, from which dh's rows (DH) and dW's sum (DW, the chunks added in order).
    #[allow(clippy::too_many_arguments)]
    fn head_backward(&mut self, h: &DeviceBuffer, w: &DeviceBuffer, g: &DeviceBuffer, targets: &[u32], hs: &[usize], ws: &[usize], cap: Option<f64>, gins: &[Option<&Tensor>]) -> Result<()> {
        let (t, d, v) = (hs[0], hs[1], ws[0]);
        let aux = self.head_lse(h, w, targets, hs, ws, cap, None)?;
        let tg = self.temp_params(targets)?;
        let sc = self.temp(HEAD_CHUNK * v)?;
        let dh = if gins[0].is_some() { Some(self.temp(t * d)?) } else { None };
        let dw = if gins.get(1).copied().flatten().is_some() { Some(self.temp(v * d)?) } else { None };
        let p = |mode, c0: usize, first: bool| P { mode, n: t as u32, a: v as u32, b: d as u32, d: c0 as u32, e: first as u32, s: cap.unwrap_or(0.0) as f32, ..P::default() };
        let dm = self.dummy.take().expect("the dummy buffer");
        let mut r = Ok(());
        for c0 in (0..t).step_by(HEAD_CHUNK) {
            r = r.and_then(|_| self.dispatch(Shader::Head, &[h, w, &tg, g, &aux, &dm, &sc], &p(head_mode::DA, c0, false).bytes(), [v.div_ceil(64) as u32, 1, 1]));
            if let Some(o) = &dh {
                r = r.and_then(|_| self.dispatch(Shader::Head, &[h, w, &tg, g, &aux, o, &sc], &p(head_mode::DH, c0, false).bytes(), [d.div_ceil(64) as u32, 1, 1]));
            }
            if let Some(o) = &dw {
                r = r.and_then(|_| self.dispatch(Shader::Head, &[h, w, &tg, g, &aux, o, &sc], &p(head_mode::DW, c0, c0 == 0).bytes(), [d.div_ceil(64) as u32, v.div_ceil(64) as u32, 1]));
            }
        }
        self.dummy = Some(dm);
        for (gi, tmp) in [(gins[0], dh), (gins.get(1).copied().flatten(), dw)] {
            if let (Some(gi), Some(tmp)) = (gi, tmp) {
                if r.is_ok() {
                    let dst = self.buf(gi)?.clone();
                    r = self.accumulate(&dst, &tmp, gi.numel());
                }
                self.drop_temp(tmp)?;
            }
        }
        self.drop_temp(sc)?;
        self.drop_temp(tg)?;
        self.drop_temp(aux)?;
        r
    }

    /// L7's read (INCUBATOR_LIFT_MXFP4_EXPERTS, off; enabled only with an explicit weight manifest, opt-in): `x [R, K]` through its
    /// seat's MXFP4 experts `[E, N, K]` (`blocks`, GGUF 17-byte MXFP4 blocks along K) by `ids`, dequantized in-register inside the
    /// grouped matmul: y [R, N] (`dx`: false), or the dX pass `g [R, N] -> [R, K]` over the same blocks (`dx`: true). Not on the
    /// tape yet: an MXFP4 weight is no tape dtype until explicitly enabled, so this reads its own buffers and hands the values back.
    #[allow(clippy::too_many_arguments)]
    #[allow(dead_code)] // L7's door: enabled only with an explicit weight manifest (opt-in); its test reads it now
    pub(crate) fn grouped_mxfp4(&mut self, x: &Tensor, blocks: &[u8], ids: &[u32], e: usize, n: usize, k: usize, dx: bool) -> Result<Vec<f64>> {
        if !self.mxfp4_experts {
            return Err(err(format!("grouped_mxfp4: L7 is off until {}=1", crate::lift::Lift::Mxfp4Experts.env())));
        }
        if !k.is_multiple_of(32) || blocks.len() != e * n * k / 32 * crate::inkling2::dequant::MXFP4_BLOCK_BYTES {
            return Err(err(format!("grouped_mxfp4: {} bytes for [{e}, {n}, {k}] (K a whole number of 32-blocks)", blocks.len())));
        }
        let r = ids.len();
        let (kin, nout) = if dx { (n, k) } else { (k, n) };
        if x.shape != [r, kin] {
            return Err(err(format!("grouped_mxfp4: x {:?} for {r} rows of {kin}", x.shape)));
        }
        let words: Vec<u32> = blocks.chunks(4).map(|c| c.iter().enumerate().fold(0u32, |w, (i, &b)| w | (b as u32) << (8 * i))).collect();
        let wb = self.temp_values(&words)?;
        let (gw, nt) = grouped_words_tiled(ids, e, GROUPED_MM_TR)?;
        let gwb = self.temp_params(&gw)?;
        let out = self.temp(r * nout)?;
        let bx = self.buf(x)?.clone();
        // grouped_mm.comp mode 1: the tiled GEMM with its MXFP4 bytes dequantized as each slab's tile loads (along K)
        let p = P { mode: 1, n: r as u32, a: kin as u32, b: nout as u32, c: (!dx) as u32, d: nt as u32, e: e as u32, ..P::default() };
        let res = if nt == 0 { Ok(()) } else { self.run4(Shader::GroupedMm, Some(&bx), Some(&gwb), Some(&wb), &out, p, [nout.div_ceil(64) as u32, nt as u32, 1]) };
        let v = res.and_then(|_| {
            self.flush()?;
            Ok(self.step.read_f32(&out, r * nout).into_iter().map(|v| v as f64).collect())
        });
        self.drop_temp(out)?;
        self.drop_temp(gwb)?;
        self.drop_temp(wb)?;
        v
    }

    /// L5's fold (expert_fold.comp) over host values: `x [R, K]` through its experts `w [E, N, K]` by `ids`, the lit experts'
    /// pairs `a [L, r, K]`, `b [L, N, r]` (`slot[e]` = l, or None where the witness did not light e) at scale `s`:
    /// y = x W_e^T + s (x A_l^T) B_l^T. With `g [R, N]` also dx, dA [L, r, K] and dB [L, N, r] (its experts frozen: no dW).
    /// Refused by name while L5 is off. Not on the tape: the expert LoRA's step is P14's, off until the witness.
    #[allow(clippy::too_many_arguments)]
    #[allow(dead_code)] // as FoldDims: worn on a witness, its test reads it now
    pub(crate) fn expert_fold(&mut self, x: &[f64], w: &[f64], a: &[f64], b: &[f64], g: Option<&[f64]>, ids: &[u32], slot: &[Option<usize>], dims: FoldDims, s: f32) -> Result<FoldOut> {
        if !self.expert_fold {
            return Err(err(format!("expert_fold: L5 is off until {}=1", crate::lift::Lift::ExpertFold.env())));
        }
        let FoldDims { k, n, r: rk, e } = dims;
        let rows = ids.len();
        let lit = slot.iter().flatten().count();
        let bad = slot.len() != e
            || x.len() != rows * k
            || w.len() != e * n * k
            || a.len() != lit * rk * k
            || b.len() != lit * n * rk
            || g.is_some_and(|g| g.len() != rows * n)
            || slot.iter().flatten().any(|&l| l >= lit)
            || {
                // a slot two experts share leaves another unread: DA/DB find each slot's expert by search
                let mut ls: Vec<usize> = slot.iter().flatten().copied().collect();
                ls.sort_unstable();
                ls.windows(2).any(|w| w[0] == w[1])
            };
        if rk > 16 {
            return Err(err(format!("expert_fold: rank {rk} past the fold's 16")));
        }
        if bad {
            return Err(err(format!("expert_fold: shapes disagree (R {rows}, K {k}, N {n}, r {rk}, E {e}, {lit} lit)")));
        }
        let (gw, nt) = grouped_words(ids, e)?;
        let mut words = gw;
        words.extend(slot.iter().map(|s| s.map_or(u32::MAX, |l| l as u32)));
        words.extend(ids.iter().copied());
        let f32s = |v: &[f64]| -> Vec<u32> { v.iter().map(|x| (*x as f32).to_bits()).collect() };
        let bwd = self.temp_params(&words)?;
        let bx = self.temp_values(&f32s(x))?;
        let bw = self.temp_values(&f32s(w))?;
        let ba = self.temp_values(&f32s(a))?;
        let bb = self.temp_values(&f32s(b))?;
        let bg = match g {
            Some(g) => self.temp_values(&f32s(g))?,
            None => self.temp(1)?,
        };
        let scr = self.temp(2 * rows * rk)?;
        let y = self.temp(rows * n)?;
        let dx = self.temp(rows * k)?;
        let da = self.temp((lit * rk * k).max(1))?;
        let db = self.temp((lit * n * rk).max(1))?;
        let p = |mode: u32, f: u32, t: f32| P { mode, n: rows as u32, a: k as u32, b: n as u32, c: rk as u32, d: nt as u32, e: e as u32, f, s, t };
        let gr = grid2(rows * rk);
        let bufs = |o: &DeviceBuffer| -> [DeviceBuffer; 8] { [bx.clone(), bwd.clone(), bw.clone(), ba.clone(), bb.clone(), bg.clone(), scr.clone(), o.clone()] };
        let run = |dev: &mut Self, mode: u32, o: &DeviceBuffer, gr: [u32; 3], t: f32| -> Result<()> {
            let bs = bufs(o);
            let refs: Vec<&DeviceBuffer> = bs.iter().collect();
            dev.dispatch(Shader::ExpertFold, &refs, &p(mode, gr[0], t).bytes(), gr)
        };
        let has_g = g.is_some();
        let mut r = run(self, fold_mode::TU, &y, gr, if has_g { 1.0 } else { 0.0 });
        if nt > 0 {
            r = r.and_then(|_| run(self, fold_mode::FWD, &y, [n.div_ceil(64) as u32, nt as u32, 1], 0.0));
        }
        if has_g {
            if nt > 0 {
                r = r.and_then(|_| run(self, fold_mode::DX, &dx, [k.div_ceil(64) as u32, nt as u32, 1], 0.0));
            }
            if lit > 0 {
                r = r.and_then(|_| run(self, fold_mode::DA, &da, [k.div_ceil(64) as u32, 1, lit as u32], lit as f32));
                r = r.and_then(|_| run(self, fold_mode::DB, &db, [n.div_ceil(64) as u32, 1, lit as u32], lit as f32));
            }
        }
        let read = |dev: &Self, b: &DeviceBuffer, len: usize| -> Vec<f64> { dev.step.read_f32(b, len).into_iter().map(|v| v as f64).collect() };
        let out = r.and_then(|_| {
            self.flush()?;
            Ok(FoldOut {
                y: read(self, &y, rows * n),
                dx: has_g.then(|| read(self, &dx, rows * k)),
                da: has_g.then(|| read(self, &da, lit * rk * k)),
                db: has_g.then(|| read(self, &db, lit * n * rk)),
            })
        });
        for t in [bwd, bx, bw, ba, bb, bg, scr, y, dx, da, db] {
            self.drop_temp(t)?;
        }
        out
    }

    /// one elt/rows dispatch into `out`: x, y, g (None reads the dummy)
    fn run4(&mut self, s: Shader, x: Option<&DeviceBuffer>, y: Option<&DeviceBuffer>, g: Option<&DeviceBuffer>, out: &DeviceBuffer, p: P, gr: [u32; 3]) -> Result<()> {
        let d = self.dummy.take().expect("the dummy buffer");
        let r = self.dispatch(s, &[x.unwrap_or(&d), y.unwrap_or(&d), g.unwrap_or(&d), out], &p.bytes(), gr);
        self.dummy = Some(d);
        r
    }

    fn nano(&mut self, x: Option<&DeviceBuffer>, b: Option<&DeviceBuffer>, g: Option<&DeviceBuffer>, out: &DeviceBuffer, push: Vec<u8>, gr: [u32; 3]) -> Result<()> {
        let d = self.dummy.take().expect("the dummy buffer");
        let r = self.dispatch(Shader::NanoOps, &[x.unwrap_or(&d), b.unwrap_or(&d), g.unwrap_or(&d), out], &push, gr);
        self.dummy = Some(d);
        r
    }

    #[allow(clippy::too_many_arguments)]
    fn mm(&mut self, a: &DeviceBuffer, b: &DeviceBuffer, c: &DeviceBuffer, m: usize, n: usize, k: usize, batches: usize, ta: bool, tb: bool, split: bool) -> Result<()> {
        // a short A (a route row's menu) takes the skinny kernel: mm.comp's 64-row tile walks K alone there (INCUBATOR_VK_SKINNY=0: mm)
        if m <= 8 && batches == 1 && !ta && n <= 65_535 * 16 && std::env::var("INCUBATOR_VK_SKINNY").as_deref() != Ok("0") {
            let push: Vec<u8> = [m as u32, n as u32, k as u32, tb as u32].iter().flat_map(|w| w.to_le_bytes()).collect();
            let g = [(n as u32).div_ceil(16), 1, 1];
            return self.dispatch(Shader::Skinny, &[a, b, c], &push, g);
        }
        // a thin C over a long K (lora_well's rank-16 matmuls: x . A^T, g . B) takes the thin kernel: mm.comp's one column of 64 x 64
        // tiles walks K alone there (INCUBATOR_VK_THIN=0: mm). Its sum order is its own (shaders/thin.comp), held at the matmul bar
        if (2..=16).contains(&n) && k >= 256 && batches == 1 && !ta && std::env::var("INCUBATOR_VK_THIN").as_deref() != Ok("0") {
            let sp = thin_splits(m, k);
            let push: Vec<u8> = [m as u32, n as u32, k as u32, tb as u32, sp as u32].iter().flat_map(|w| w.to_le_bytes()).collect();
            let g = [(m as u32).min(65_535), (m as u32).div_ceil(65_535), sp as u32];
            if sp == 1 {
                return self.dispatch(Shader::Thin, &[a, b, c], &push, g);
            }
            let n_out = m * n;
            let slab = self.temp(n_out * sp)?;
            let r = self.dispatch(Shader::Thin, &[a, b, &slab], &push, g).and_then(|_| {
                let push: Vec<u8> = [2u32, n_out as u32, sp as u32].iter().flat_map(|w| w.to_le_bytes()).collect();
                self.dispatch(Shader::Acc, &[&slab, c], &push, groups(n_out))
            });
            self.drop_temp(slab)?;
            return r;
        }
        let d = super::mm::Dims { m: m as u32, n: n as u32, k: k as u32, batches: batches as u32, ta, tb };
        let (sh, g, ks) = mm_plan(d, split);
        if ks == 0 {
            return self.dispatch(sh, &[a, b, c], &d.push(), g);
        }
        let slices = d.slices(ks);
        let n_out = (d.batches * d.m * d.n) as usize;
        let slab = self.temp(n_out * slices as usize)?;
        let r = self.dispatch(sh, &[a, b, &slab], &d.push_split(ks), g).and_then(|_| {
            let push: Vec<u8> = [2u32, n_out as u32, slices].iter().flat_map(|w| w.to_le_bytes()).collect();
            self.dispatch(Shader::Acc, &[&slab, c], &push, groups(n_out))
        });
        self.drop_temp(slab)?;
        r
    }

    /// Permute's words for elt.comp: [r, shape0..3, perm0..3]
    fn perm_words(shape: &[usize], perm: &[usize]) -> Result<Vec<u32>> {
        if shape.len() > 4 {
            return Err(err(format!("permute: rank {} past the device's 4", shape.len())));
        }
        let mut w = vec![shape.len() as u32];
        for i in 0..4 {
            w.push(*shape.get(i).unwrap_or(&1) as u32);
        }
        for i in 0..4 {
            w.push(*perm.get(i).unwrap_or(&i) as u32);
        }
        Ok(w)
    }

    fn refuse(op: &Op) -> CoreError {
        err(format!("{}: no device kernel for this op; the tape refuses it here rather than run it on the host", op.name()))
    }
}

/// sitstep.comp's push: mode n a b shift prefix pmask pad (u32), f0..f7 (f32).
#[derive(Clone, Copy, Debug, Default)]
struct SP {
    mode: u32,
    n: u32,
    a: u32,
    b: u32,
    shift: u32,
    prefix: u32,
    pmask: u32,
    f: [f32; 8],
}

impl SP {
    fn bytes(&self) -> Vec<u8> {
        let mut v: Vec<u8> = [self.mode, self.n, self.a, self.b, self.shift, self.prefix, self.pmask, 0].iter().flat_map(|w| w.to_le_bytes()).collect();
        v.extend(self.f.iter().flat_map(|x| x.to_le_bytes()));
        v
    }
}

fn groups256(n: usize) -> [u32; 3] {
    [(n.max(1)).div_ceil(256) as u32, 1, 1]
}

/// The device step's reads of one tensor: keep_unless_new's cut (None: no cut made), our claimed elements near it, torch's
/// recorded decisions not already ours, and the recorded ones near our cut.
#[derive(Clone, Copy, Debug, Default)]
pub struct MaskRead {
    pub cut: Option<f32>,
    pub near: u32,
    pub flipped: u32,
    pub rec_near: u32,
}

/// The sit's step on the device (sitstep.comp): nano::pair's device step reads these, never the grads whole.
impl VkDevice {
    fn sit(&mut self, bufs: [Option<&DeviceBuffer>; 6], sp: SP, g: [u32; 3]) -> Result<()> {
        self.sit7([bufs[0], bufs[1], bufs[2], bufs[3], bufs[4], bufs[5], None], sp, g)
    }

    fn sit7(&mut self, bufs: [Option<&DeviceBuffer>; 7], sp: SP, g: [u32; 3]) -> Result<()> {
        let d = self.dummy.take().expect("the dummy buffer");
        let all: Vec<&DeviceBuffer> = bufs.iter().map(|b| b.unwrap_or(&d)).collect();
        let r = self.dispatch(Shader::SitStep, &all, &sp.bytes(), g);
        self.dummy = Some(d);
        r
    }

    /// A persistent upload (its weights at load, an adapter at birth, a claim's bits) written and held by `vk::land`: read back once
    /// as a download reads it (staged through host-cached memory where the block is uncached BAR), written again up to three times,
    /// then refused by name. A step's inputs never come here, so no step pays the read.
    fn land_persistent(&mut self, id: &str, b: &DeviceBuffer, bytes: &[u8], n: usize) -> Result<()> {
        let staged = self.stage_reads && n * 4 >= STAGE_MIN;
        let what = format!("devtape: upload of {id} ({} bytes)", bytes.len());
        let me = std::cell::RefCell::new(self);
        let put = |_: usize| me.borrow_mut().persist.write_bytes(b, bytes);
        let back = || {
            let me = me.borrow();
            if staged {
                Ok(me.read_staged(b, n).map_err(|e| e.to_string())?.iter().flat_map(|v| v.to_le_bytes()).collect())
            } else {
                Ok(me.persist.read_bytes(b, n * 4))
            }
        };
        super::land(&what, bytes, put, back).map_err(err)
    }

    fn words_of(&self, b: &DeviceBuffer, n: usize) -> Result<Vec<u32>> {
        self.flush()?;
        Ok(self.step.read_bytes(b, n * 4).chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect())
    }

    /// Shared host-to-device write tail for `upload` and `upload_f32` (clears owed zero, settles, writes, reshadows).
    fn write_f32_bytes(&mut self, t: &Tensor, bytes: &[u8]) -> Result<()> {
        self.owed.remove(&t.id);
        self.settle()?;
        let (b, life) = self.bufs.get(&t.id).ok_or_else(|| err(format!("no device buffer {}", t.id)))?;
        let b = b.clone();
        match life {
            Life::Step => self.step.write_bytes(&b, bytes),
            Life::Persistent => self.land_persistent(&t.id.to_string(), &b, bytes, t.numel())?,
        }
        self.reshadow(t)
    }

    /// Raw words into a buffer (a claim's bits, a tie record): no rounding through f32.
    pub fn upload_words(&mut self, t: &Tensor, w: &[u32]) -> Result<()> {
        // a partial write over an owed zero: the zero is recorded, then the settle runs it, then the host writes
        self.buf(t)?;
        self.settle()?;
        if w.len() > t.numel() {
            return Err(err(format!("upload_words: {} words into {}", w.len(), t.numel())));
        }
        let bytes: Vec<u8> = w.iter().flat_map(|x| x.to_le_bytes()).collect();
        let (b, life) = self.bufs.get(&t.id).ok_or_else(|| err(format!("no device buffer {}", t.id)))?;
        let b = b.clone();
        match life {
            // a claim's bits (the sit mask's keep) are held as its weights are: a lost word would free a coordinate the keep holds
            Life::Persistent => self.land_persistent(&t.id.to_string(), &b, &bytes, w.len())?,
            Life::Step => self.step.write_bytes(&b, &bytes),
        }
        self.reshadow(t)
    }

    /// Zero a buffer on the device (a grad sum after its step).
    pub fn zero_tensor(&mut self, t: &Tensor) -> Result<()> {
        self.owed.remove(&t.id);
        let b = self.bufs.get(&t.id).map(|b| b.0.clone()).ok_or_else(|| err(format!("no device buffer {}", t.id)))?;
        self.zero(&b, t.numel())?;
        self.reshadow(t)
    }

    /// The k-th largest |g| exactly (radix select over the float bits, four passes of 8), and the largest |g|.
    pub fn kth_abs(&mut self, g: &Tensor, k: usize) -> Result<(f32, f32)> {
        let n = g.numel();
        if k == 0 || k > n {
            return Err(err(format!("kth_abs: k {k} of {n}")));
        }
        let bg = self.buf(g)?.clone();
        let hist = self.temp(257)?;
        let (mut prefix, mut pmask, mut rem, mut max) = (0u32, 0u32, k as u32, 0u32);
        for shift in [24u32, 16, 8, 0] {
            self.zero(&hist, 257)?;
            self.sit([Some(&bg), None, None, None, None, Some(&hist)], SP { mode: 0, n: n as u32, shift, prefix, pmask, ..SP::default() }, groups256(n))?;
            let h = self.words_of(&hist, 257)?;
            if pmask == 0 {
                max = h[256];
            }
            let mut pick = None;
            for b in (0..256usize).rev() {
                if h[b] >= rem {
                    pick = Some(b as u32);
                    break;
                }
                rem -= h[b];
            }
            let b = pick.ok_or_else(|| err(format!("kth_abs: the histogram at shift {shift} holds fewer than {rem}")))?;
            prefix |= b << shift;
            pmask |= 255 << shift;
        }
        self.drop_temp(hist)?;
        Ok((f32::from_bits(prefix), f32::from_bits(max)))
    }

    /// keep_unless_new on the device: st = g, then zeroed where claimed and |g| under `cut` (None: no claim, st = g). Our
    /// claimed elements within `band` of the cut are counted.
    pub fn sit_mask(&mut self, g: &Tensor, st: &Tensor, claim_bits: Option<&Tensor>, cut: f32, band: f32) -> Result<u32> {
        let n = g.numel();
        let (bg, bs) = (self.buf(g)?.clone(), self.buf(st)?.clone());
        let bc = match claim_bits {
            Some(c) => Some(self.buf(c)?.clone()),
            None => None,
        };
        let cnt = self.temp(4)?;
        self.zero(&cnt, 4)?;
        let mut f = [0.0f32; 8];
        f[0] = band;
        f[1] = cut;
        self.sit([Some(&bg), Some(&bs), None, None, bc.as_ref(), Some(&cnt)], SP { mode: 1, n: n as u32, a: bc.is_some() as u32, b: cut.to_bits() & 0x7fff_ffff, f, ..SP::default() }, groups256(n))?;
        let near = self.words_of(&cnt, 1)?[0];
        self.drop_temp(cnt)?;
        Ok(near)
    }

    /// torch's recorded decisions adopted: st[i] = kept ? g[i] : 0 for each (i, kept). (flipped, recorded near our cut).
    pub fn sit_adopt(&mut self, g: &Tensor, st: &Tensor, ties: &[(usize, bool)], cut: f32, band: f32) -> Result<(u32, u32)> {
        if ties.is_empty() {
            return Ok((0, 0));
        }
        let (bg, bs) = (self.buf(g)?.clone(), self.buf(st)?.clone());
        let words: Vec<u32> = ties.iter().flat_map(|&(i, k)| [i as u32, k as u32]).collect();
        let tw = self.temp_params(&words)?;
        let cnt = self.temp(4)?;
        self.zero(&cnt, 4)?;
        let mut f = [0.0f32; 8];
        f[0] = band;
        f[1] = cut;
        self.sit([Some(&bg), Some(&bs), None, None, Some(&tw), Some(&cnt)], SP { mode: 2, n: ties.len() as u32, f, ..SP::default() }, groups256(ties.len()))?;
        let w = self.words_of(&cnt, 3)?;
        self.drop_temp(cnt)?;
        self.drop_temp(tw)?;
        Ok((w[1], w[2]))
    }

    /// The k-th largest |g| on the device, recorded (no host read): four radix passes, each a histogram (HIST, its prefix
    /// the state's) and a one-workgroup SELECT writing the state [prefix, rem, max key, cut key] into `state`.
    pub fn rs_kth(&mut self, g: &Tensor, k: usize, hist: &Tensor, state: &Tensor) -> Result<()> {
        let n = g.numel();
        if k == 0 || k > n {
            return Err(err(format!("rs_kth: k {k} of {n}")));
        }
        let (bg, bh, bs) = (self.buf(g)?.clone(), self.buf(hist)?.clone(), self.buf(state)?.clone());
        let mut pmask = 0u32;
        for (pass, shift) in [24u32, 16, 8, 0].into_iter().enumerate() {
            self.zero(&bh, 257)?;
            self.sit7([Some(&bg), None, None, None, None, Some(&bh), Some(&bs)], SP { mode: 0, n: n as u32, b: 1, shift, pmask, ..SP::default() }, groups256(n))?;
            let first = (pass == 0) as u32;
            self.sit7([None, None, None, None, None, Some(&bh), Some(&bs)], SP { mode: 5, n: k as u32, a: first, shift, ..SP::default() }, [1, 1, 1])?;
            pmask |= 255 << shift;
        }
        Ok(())
    }

    /// keep_unless_new on the device with the cut from `state` (rs_kth's), recorded; claimed elements near it counted at
    /// counters[at].
    pub fn rs_mask(&mut self, g: &Tensor, st: &Tensor, claim_bits: Option<&Tensor>, state: &Tensor, counters: &Tensor, at: u32, band: f32) -> Result<()> {
        let n = g.numel();
        let bufs = [g, st, state, counters].map(|t| self.buf(t).cloned());
        let [bg, bst, bs, bw] = bufs;
        let (bg, bst, bs, bw) = (bg?, bst?, bs?, bw?);
        let bc = match claim_bits {
            Some(c) => Some(self.buf(c)?.clone()),
            None => None,
        };
        let mut f = [0.0f32; 8];
        f[0] = band;
        self.sit7([Some(&bg), Some(&bst), None, None, bc.as_ref(), Some(&bw), Some(&bs)], SP { mode: 1, n: n as u32, a: bc.is_some() as u32, shift: at, pmask: 1, f, ..SP::default() }, groups256(n))
    }

    /// torch's recorded decisions adopted at the cut in `state`, recorded; flips and recorded-near counted at counters[at + 1, + 2].
    pub fn rs_adopt(&mut self, g: &Tensor, st: &Tensor, ties: &[(usize, bool)], state: &Tensor, counters: &Tensor, at: u32, band: f32) -> Result<()> {
        if ties.is_empty() {
            return Ok(());
        }
        let bufs = [g, st, state, counters].map(|t| self.buf(t).cloned());
        let [bg, bst, bs, bw] = bufs;
        let (bg, bst, bs, bw) = (bg?, bst?, bs?, bw?);
        let words: Vec<u32> = ties.iter().flat_map(|&(i, k)| [i as u32, k as u32]).collect();
        let tw = self.temp_params(&words)?;
        let mut f = [0.0f32; 8];
        f[0] = band;
        let r = self.sit7([Some(&bg), Some(&bst), None, None, Some(&tw), Some(&bw), Some(&bs)], SP { mode: 2, n: ties.len() as u32, shift: at, pmask: 1, f, ..SP::default() }, groups256(ties.len()));
        self.drop_temp(tw)?;
        r
    }

    /// A tensor's fingerprint and its zeroed count reduced on the device into readout[at..at + 4] (sum, sum of squares,
    /// max |x|, zeroed), recorded: FP's workgroup partials into `part` and `zc`, then FPRED.
    pub fn rs_fingerprint(&mut self, x: &Tensor, st: Option<&Tensor>, part: &Tensor, zc: &Tensor, readout: &Tensor, at: u32) -> Result<()> {
        let n = x.numel();
        let ng = n.div_ceil(256);
        let (bx, bp, bz, bo) = (self.buf(x)?.clone(), self.buf(part)?.clone(), self.buf(zc)?.clone(), self.buf(readout)?.clone());
        let bst = match st {
            Some(t) => Some(self.buf(t)?.clone()),
            None => None,
        };
        self.sit7([Some(&bx), bst.as_ref(), Some(&bp), None, None, Some(&bz), None], SP { mode: 4, n: n as u32, a: bst.is_some() as u32, ..SP::default() }, groups256(n))?;
        self.sit7([None, None, Some(&bp), Some(&bo), None, Some(&bz), None], SP { mode: 6, n: ng as u32, shift: at, ..SP::default() }, [1, 1, 1])
    }

    /// Words of a tensor read home (a state or counters buffer): after one flush.
    pub fn read_words(&self, t: &Tensor) -> Result<Vec<u32>> {
        if self.owed.contains(&t.id) {
            return Ok(vec![0; t.numel()]);
        }
        self.flush()?;
        let (b, life) = self.bufs.get(&t.id).ok_or_else(|| err(format!("no device buffer {}", t.id)))?;
        let bytes = match life {
            Life::Persistent => self.persist.read_bytes(b, t.numel() * 4),
            Life::Step => self.step.read_bytes(b, t.numel() * 4),
        };
        Ok(bytes.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect())
    }

    /// AdamW's step on one tensor: p, m and v moved on the device by the grad the step reads.
    pub fn sit_adamw(&mut self, st: &Tensor, p: &Tensor, m: &Tensor, v: &Tensor, c: crate::round::adamw::StepConsts) -> Result<()> {
        let n = p.numel();
        let bufs = [st, p, m, v].map(|t| self.buf(t).cloned());
        let [bs, bp, bm, bv] = bufs;
        let (bs, bp, bm, bv) = (bs?, bp?, bm?, bv?);
        let f = [c.decay.unwrap_or(1.0), c.om1, c.b2, c.eps, c.bc2_sqrt, c.step_size, c.om2, 0.0];
        let rocm = (c.form == crate::round::adamw::Form::Rocm) as u32;
        self.sit([Some(&bs), Some(&bp), Some(&bm), Some(&bv), None, None], SP { mode: 3, n: n as u32, a: c.decay.is_some() as u32, b: rocm, f, ..SP::default() }, groups256(n))?;
        self.reshadow(p)
    }

    /// [sum, sum of squares, max |x|] in f64 over the workgroups' f32 partials, and how many have x != 0 and st == 0.
    pub fn fingerprint(&mut self, x: &Tensor, st: Option<&Tensor>) -> Result<([f64; 3], usize)> {
        let n = x.numel();
        let ng = n.div_ceil(256);
        let bx = self.buf(x)?.clone();
        let bs = match st {
            Some(s) => Some(self.buf(s)?.clone()),
            None => None,
        };
        let part = self.temp(3 * ng)?;
        let zc = self.temp(ng)?;
        self.sit([Some(&bx), bs.as_ref(), Some(&part), None, None, Some(&zc)], SP { mode: 4, n: n as u32, a: bs.is_some() as u32, ..SP::default() }, groups256(n))?;
        self.flush()?;
        let pv = if self.stage_reads && 3 * ng * 4 >= STAGE_MIN { self.read_staged(&part, 3 * ng)? } else { self.step.read_f32(&part, 3 * ng) };
        let z: usize = self.words_of(&zc, ng)?.iter().map(|&w| w as usize).sum();
        self.drop_temp(zc)?;
        self.drop_temp(part)?;
        let mut fp = [0.0f64, 0.0, 0.0];
        for c in pv.chunks_exact(3) {
            fp[0] += c[0] as f64;
            fp[1] += c[1] as f64;
            fp[2] = fp[2].max(c[2] as f64);
        }
        Ok((fp, z))
    }
}

/// Decrement the alias holder count for `key`. Returns `true` iff this was the last
/// holder and the caller must release the underlying device buffer.
fn release_ref<K: Eq + std::hash::Hash>(held: &mut HashMap<K, usize>, key: &K) -> bool {
    match held.get_mut(key) {
        Some(n) if *n > 2 => {
            *n -= 1;
            false
        }
        Some(_) => {
            held.remove(key);
            false
        }
        None => true,
    }
}

/// Drain `bufs` and clear `held`, returning each unique underlying buffer at most once
/// (keyed by `key_of`, tracking already-freed keys in `freed`). Prevents `VkDevice::drop`
/// from double-freeing `reshape_view` aliases when dropping after an early error or unwind.
fn drain_unique_handles<Id, B, K, F>(
    bufs: &mut HashMap<Id, (B, Life)>,
    held: &mut HashMap<vk::Buffer, usize>,
    freed: &mut std::collections::HashSet<K>,
    mut key_of: F,
) -> Vec<(B, Life)>
where
    K: Eq + std::hash::Hash,
    F: FnMut(&B) -> K,
{
    held.clear();
    let mut out = Vec::with_capacity(bufs.len());
    for (_, (b, life)) in bufs.drain() {
        if freed.insert(key_of(&b)) {
            out.push((b, life));
        }
    }
    out
}

impl Drop for VkDevice {
    fn drop(&mut self) {
        let mut freed: std::collections::HashSet<vk::Buffer> = std::collections::HashSet::new();
        if self.settle().is_err() {
            // If flush failed (e.g. device lost), wait idle before releasing remaining deferred
            // buffers so nothing stays pending for DeviceArena::drop.
            unsafe { let _ = self.gpu.device.device_wait_idle(); }
            self.deferred_bytes = 0;
            for (b, life) in std::mem::take(&mut self.deferred) {
                if freed.insert(b.buffer) {
                    let _ = match life {
                        Life::Persistent => self.persist.free(b),
                        Life::Step => self.step.free(b),
                    };
                }
            }
        }
        // the buffers go back to their blocks once per unique underlying handle (deduplicating
        // live `reshape_view` aliases); the arenas, kernels and then the Gpu drop after (field order)
        for (b, life) in drain_unique_handles(&mut self.bufs, &mut self.held, &mut freed, |b| b.buffer) {
            let _ = match life {
                Life::Persistent => self.persist.free(b),
                Life::Step => self.step.free(b),
            };
        }
        self.attn_out.clear();
        for (_, (_, st)) in std::mem::take(&mut self.attn_cache) {
            if freed.insert(st.buffer) {
                let _ = self.step.free(st);
            }
        }
        if let Some(d) = self.dummy.take() {
            if freed.insert(d.buffer) {
                let _ = self.persist.free(d);
            }
        }
        for (_, (w16, wt16, _, _)) in std::mem::take(&mut self.shadows) {
            if freed.insert(w16.buffer) {
                let _ = self.persist.free(w16);
            }
            if freed.insert(wt16.buffer) {
                let _ = self.persist.free(wt16);
            }
        }
    }
}

impl Device for VkDevice {
    fn arena(&self) -> &Arena {
        &self.accounts
    }

    fn arena_mut(&mut self) -> &mut Arena {
        &mut self.accounts
    }

    fn alloc(&mut self, name: &str, shape: &[usize], dtype: DType, life: Life) -> Result<Tensor> {
        let n = numel(shape);
        let id = self.accounts.alloc(name, n * dtype.size(), life)?;
        let tag = format!("t{id}");
        let words = words_n(n, dtype);
        let made = match life {
            Life::Persistent => self.persist.alloc(&tag, (words * 4) as u64, life).map_err(err),
            Life::Step => self.step_alloc(&tag, (words * 4) as u64),
        };
        let b = match made {
            Ok(b) => b,
            Err(e) => {
                self.accounts.free(id)?;
                return Err(e);
            }
        };
        if self.lazy_zero {
            self.owed.insert(id);
        } else {
            self.zero(&b, words)?;
        }
        self.bufs.insert(id, (b, life));
        Ok(Tensor { id, shape: shape.to_vec(), dtype })
    }

    fn free(&mut self, id: BufId) -> Result<()> {
        self.accounts.free(id)?;
        if let Some(key) = self.attn_out.remove(&id) {
            if let Some((_, st)) = self.attn_cache.remove(&key) {
                self.drop_temp(st)?;
            }
        }
        self.owed.remove(&id);
        // a weight's bf16 shadow (L4) goes with it, so a later buffer taking its id is never read through a stale shadow
        if let Some((w16, wt16, _, _)) = self.shadows.remove(&id) {
            self.release(w16, Life::Persistent)?;
            self.release(wt16, Life::Persistent)?;
        }
        if let Some((b, life)) = self.bufs.remove(&id) {
            // a buffer another tensor still holds (a reshape's view) waits for its last holder
            if release_ref(&mut self.held, &b.buffer) {
                self.release(b, life)?;
            }
        }
        Ok(())
    }

    fn upload(&mut self, t: &Tensor, data: &[f64]) -> Result<()> {
        if t.dtype != DType::F32 {
            return Err(err(format!("upload: the device tape holds f32 only today; buffer {} is {:?}", t.id, t.dtype)));
        }
        if data.len() != t.numel() {
            return Err(err(format!("upload of {} values into {}", data.len(), t.numel())));
        }
        let bytes: Vec<u8> = data.iter().flat_map(|v| (*v as f32).to_le_bytes()).collect();
        self.write_f32_bytes(t, &bytes)
    }

    fn upload_f32(&mut self, t: &Tensor, data: &[f32]) -> Result<()> {
        if t.dtype != DType::F32 {
            return Err(err(format!("upload_f32: buffer {} is {:?}, not F32", t.id, t.dtype)));
        }
        if data.len() != t.numel() {
            return Err(err(format!("upload_f32 of {} values into {}", data.len(), t.numel())));
        }
        #[cfg(target_endian = "little")]
        let bytes: &[u8] = unsafe { std::slice::from_raw_parts(data.as_ptr() as *const u8, data.len() * 4) };
        #[cfg(not(target_endian = "little"))]
        let bytes_owned: Vec<u8> = data.iter().flat_map(|v| v.to_le_bytes()).collect();
        #[cfg(not(target_endian = "little"))]
        let bytes: &[u8] = &bytes_owned;
        self.write_f32_bytes(t, bytes)
    }

    fn upload_bytes(&mut self, t: &Tensor, data: &[u8]) -> Result<()> {
        if !matches!(t.dtype, DType::U8 | DType::F16) {
            return Err(err(format!("upload_bytes requires U8 or F16 buffer, got {:?}", t.dtype)));
        }
        let want_bytes = t.numel().saturating_mul(t.dtype.size());
        if data.len() != want_bytes {
            return Err(err(format!("upload_bytes of {} bytes into {}", data.len(), want_bytes)));
        }
        let words = data.len().div_ceil(4).max(1);
        let mut padded = vec![0u8; words * 4];
        padded[..data.len()].copy_from_slice(data);
        // written whole by the host (padded to its words): no zero owed
        self.owed.remove(&t.id);
        self.settle()?;
        let (b, life) = self.bufs.get(&t.id).ok_or_else(|| err(format!("no device buffer {}", t.id)))?;
        let b = b.clone();
        match life {
            Life::Step => self.step.write_bytes(&b, &padded),
            Life::Persistent => self.land_persistent(&t.id.to_string(), &b, &padded, words)?,
        }
        Ok(())
    }

    fn download(&self, t: &Tensor) -> Result<Vec<f64>> {
        check_vk_download_dtype(t)?;
        if self.owed.contains(&t.id) {
            return Ok(vec![0.0; t.numel()]);
        }
        self.flush()?;
        let (b, life) = self.bufs.get(&t.id).ok_or_else(|| err(format!("no device buffer {}", t.id)))?;
        let v = if self.stage_reads && t.numel() * 4 >= STAGE_MIN {
            self.read_staged(b, t.numel())?
        } else {
            match life {
                Life::Persistent => self.persist.read_f32(b, t.numel()),
                Life::Step => self.step.read_f32(b, t.numel()),
            }
        };
        Ok(v.into_iter().map(|x| x as f64).collect())
    }

    fn flush(&mut self) -> Result<()> {
        self.submit(true)
    }

    fn forward(&mut self, op: &Op, ins: &[&Tensor], out: &Tensor) -> Result<()> {
        let _map = InMap::enter(&self.touches);
        if matches!(op, Op::GroupedMatmulMxfp4 { .. }) {
            Self::f32_only(op, &[ins[0], out])?;
            if ins[1].dtype != DType::U8 {
                return Err(err(format!("{}: blocks buffer {} must be U8, got {:?}", op.name(), ins[1].id, ins[1].dtype)));
            }
        } else if matches!(op, Op::Matmul { ta: false, tb: true }) && ins[1].dtype == DType::F16 {
            Self::f32_only(op, &[ins[0], out])?;
        } else {
            let mut all: Vec<&Tensor> = ins.to_vec();
            all.push(out);
            Self::f32_only(op, &all)?;
        }
        if matches!(op, Op::Reshape { .. }) && self.views {
            return self.reshape_view(ins[0], out);
        }
        let (x, xs) = (ins[0], ins[0].shape.as_slice());
        let n = out.numel();
        // a clone of each handle (a DeviceBuffer is a small record) so the map can borrow self mutably to dispatch
        let bx = self.buf(x)?.clone();
        let b1 = if ins.len() > 1 { Some(self.buf(ins[1])?.clone()) } else { None };
        // every forward kernel writes its whole output (INCUBATOR_VK_POISON=1 proves it in the op slate)
        let bo = self.buf_whole(out)?;
        match op {
            Op::Matmul { ta: false, tb: true } if ins[1].dtype == DType::F16 => {
                let bs = ins[1].shape.as_slice();
                let (m, k, _, nn) = mm_dims(xs, false, bs, true);
                if k % 2 != 0 {
                    return Err(err(format!("mm_f16 requires even K, got {k}")));
                }
                if m == 0 || nn == 0 || k == 0 {
                    return Ok(());
                }
                let mode: u32 = if m == 1 { 0 } else { 1 };
                let grid = if mode == 0 {
                    [nn.div_ceil(8) as u32, 1, 1]
                } else {
                    [nn.div_ceil(64) as u32, m.div_ceil(64) as u32, 1]
                };
                let push: Vec<u8> = [m as u32, nn as u32, k as u32, mode]
                    .iter()
                    .flat_map(|w| w.to_le_bytes())
                    .collect();
                self.dispatch(Shader::MmF16, &[&bx, b1.as_ref().unwrap(), &bo], &push, grid)
            }
            Op::Matmul { ta: false, tb: true } if xs[0] > 8 && self.shadows.contains_key(&ins[1].id) => {
                let (w16, _, n, k) = self.shadows[&ins[1].id].clone();
                self.mm_bf16(&bx, &w16, &bo, xs[0], n, k)
            }
            Op::Matmul { ta, tb } | Op::Bmm { ta, tb } => {
                let bs = ins[1].shape.as_slice();
                let (m, k, _, nn) = mm_dims(xs, *ta, bs, *tb);
                let batches = if matches!(op, Op::Bmm { .. }) { xs[0] } else { 1 };
                self.mm(&bx, b1.as_ref().unwrap(), &bo, m, nn, k, batches, *ta, *tb, false)
            }
            Op::Add | Op::Mul => {
                let md = if matches!(op, Op::Add) { mode::ADD } else { mode::MUL };
                self.run4(Shader::Elt, Some(&bx), b1.as_ref(), None, &bo, P { mode: md, n: n as u32, a: ins[1].numel() as u32, ..P::default() }, groups(n))
            }
            Op::Scale(s) => self.run4(Shader::Elt, Some(&bx), None, None, &bo, P { mode: mode::SCALE, n: n as u32, s: *s as f32, ..P::default() }, groups(n)),
            Op::Silu => self.run4(Shader::Elt, Some(&bx), None, None, &bo, P { mode: mode::SILU, n: n as u32, ..P::default() }, groups(n)),
            Op::Sigmoid => self.run4(Shader::Elt, Some(&bx), None, None, &bo, P { mode: mode::SIGMOID, n: n as u32, ..P::default() }, groups(n)),
            Op::Mask { kind } => {
                let p = mask_push(op, kind, xs, n, mode::MASK)?;
                self.run4(Shader::Elt, Some(&bx), None, None, &bo, p, groups(n))
            }
            Op::Reshape { .. } => self.run4(Shader::Elt, Some(&bx), None, None, &bo, P { mode: mode::COPY, n: n as u32, ..P::default() }, groups(n)),
            Op::Permute { perm } => {
                let w = self.temp_params(&Self::perm_words(xs, perm)?)?;
                let r = self.run4(Shader::Elt, Some(&bx), Some(&w), None, &bo, P { mode: mode::PERMUTE, n: n as u32, ..P::default() }, groups(n));
                self.drop_temp(w)?;
                r
            }
            Op::RmsNorm { eps } => {
                let (rows, d) = (n / last(xs), last(xs));
                self.run4(Shader::Rows, Some(&bx), None, None, &bo, P { mode: mode::RMS, n: rows as u32, a: d as u32, s: *eps as f32, ..P::default() }, [rows as u32, 1, 1])
            }
            Op::LeanHead { .. } if !self.fused_head => Err(err(format!(
                "{}: the device's lean head is L2's kernel, off until {}=1",
                op.name(),
                crate::lift::Lift::FusedHead.env()
            ))),
            Op::LeanHead { targets, cap, .. } => {
                let bw = b1.clone().expect("lean_head has two inputs");
                let aux = self.head_lse(&bx, &bw, targets, xs, &ins[1].shape, *cap, Some(&bo))?;
                self.drop_temp(aux)
            }
            Op::GroupedMatmul { ids, tw } => {
                let ws = ins[1].shape.as_slice();
                let (r, k, e, nn) = (xs[0], xs[1], ws[0], if *tw { ws[1] } else { ws[2] });
                let (words, nt) = grouped_words_tiled(ids, e, GROUPED_MM_TR)?;
                if nt == 0 {
                    // no rows routed: its zeros are written here, owed explicitly (lazy zero drops an output's birth zero, red on
                    // regression: this branch relied on it)
                    return self.zero(&bo, n);
                }
                let w = self.temp_params(&words)?;
                let p = P { n: r as u32, a: k as u32, b: nn as u32, c: *tw as u32, d: nt as u32, e: e as u32, ..P::default() };
                let res = self.run4(Shader::GroupedMm, Some(&bx), Some(&w), b1.as_ref(), &bo, p, [nn.div_ceil(64) as u32, nt as u32, 1]);
                self.drop_temp(w)?;
                res
            }
            Op::ScatterAdd { ids } => {
                let (b, d) = (xs[0], xs[1]);
                let w = self.temp_params(&scatter_words(ids, b)?)?;
                let res = self.run4(Shader::Rows, Some(&bx), Some(&w), b1.as_ref(), &bo, P { mode: mode::SCATTER_ADD, n: ids.len() as u32, a: d as u32, b: b as u32, ..P::default() }, groups(n));
                self.drop_temp(w)?;
                res
            }
            Op::SumNorm { eps } => {
                let (rows, d) = (n / last(xs), last(xs));
                self.run4(Shader::Rows, Some(&bx), None, None, &bo, P { mode: mode::SUMNORM, n: rows as u32, a: d as u32, s: *eps as f32, ..P::default() }, [rows as u32, 1, 1])
            }
            Op::Softcap { cap } => self.run4(Shader::Elt, Some(&bx), None, None, &bo, P { mode: mode::SOFTCAP, n: n as u32, s: *cap as f32, ..P::default() }, groups(n)),
            Op::L2Clip { thr, eps } => {
                let (rows, d) = (n / last(xs), last(xs));
                self.run4(Shader::Rows, Some(&bx), None, None, &bo, P { mode: mode::L2CLIP, n: rows as u32, a: d as u32, s: *thr as f32, t: *eps as f32, ..P::default() }, [rows as u32, 1, 1])
            }
            Op::SoftmaxSink => {
                let (rows, d) = (n / last(xs), last(xs));
                let (has_sink, rph) = if ins.len() == 2 { (1u32, (rows / ins[1].shape[0]) as u32) } else { (0u32, 1u32) };
                self.run4(Shader::Rows, Some(&bx), b1.as_ref(), None, &bo, P { mode: mode::SOFTMAX, n: rows as u32, a: d as u32, b: rph, c: has_sink, ..P::default() }, [rows as u32, 1, 1])
            }
            Op::ClampSwiGlu { gate_max, up_lim, alpha } => self.run4(
                Shader::Elt,
                Some(&bx),
                b1.as_ref(),
                None,
                &bo,
                P { mode: mode::CLAMP_SWIGLU, n: n as u32, a: (*alpha as f32).to_bits(), s: *gate_max as f32, t: *up_lim as f32, ..P::default() },
                groups(n),
            ),
            Op::RopeTable => self.run4(
                Shader::Elt,
                Some(&bx),
                b1.as_ref(),
                None,
                &bo,
                P { mode: mode::ROPE_TABLE_FWD, n: n as u32, a: xs[2] as u32, b: xs[1] as u32, ..P::default() },
                groups(n),
            ),
            Op::GroupedMatmulMxfp4 { ids, e, n: nn, k } => {
                let (words, nt) = grouped_words_tiled(ids, *e, GROUPED_MM_TR)?;
                if nt == 0 {
                    return Ok(());
                }
                let w = self.temp_params(&words)?;
                let p = P { mode: 1, n: xs[0] as u32, a: *k as u32, b: *nn as u32, c: 1, d: nt as u32, e: *e as u32, ..P::default() };
                let res = self.run4(Shader::GroupedMm, Some(&bx), Some(&w), b1.as_ref(), &bo, p, [nn.div_ceil(64) as u32, nt as u32, 1]);
                self.drop_temp(w)?;
                res
            }
            Op::LogSoftmax { .. } => {
                let (rows, d) = (n / last(xs), last(xs));
                self.run4(Shader::Rows, Some(&bx), None, None, &bo, P { mode: mode::LOGSOFTMAX, n: rows as u32, a: d as u32, ..P::default() }, [rows as u32, 1, 1])
            }
            Op::GatherTarget { ids } => {
                let w = self.temp_params(ids)?;
                let r = self.run4(Shader::Rows, Some(&bx), Some(&w), None, &bo, P { mode: mode::GATHER, n: xs[0] as u32, a: xs[1] as u32, ..P::default() }, groups(xs[0]));
                self.drop_temp(w)?;
                r
            }
            Op::GetRows { ids } => {
                let w = self.temp_params(ids)?;
                let r = self.run4(Shader::Rows, Some(&bx), Some(&w), None, &bo, P { mode: mode::GET_ROWS, n: ids.len() as u32, a: xs[1] as u32, ..P::default() }, groups(n));
                self.drop_temp(w)?;
                r
            }
            Op::LayerNorm { eps } => {
                let (rows, d) = (n / last(xs), last(xs));
                self.nano(Some(&bx), None, None, &bo, nano_push(0, rows, d, 0, 0, *eps as f32), [rows as u32, 1, 1])
            }
            Op::Gelu => self.nano(Some(&bx), None, None, &bo, nano_push(2, 1, n, 0, 0, 0.0), groups(n)),
            Op::Abs => self.nano(Some(&bx), None, None, &bo, nano_push(4, 1, n, 0, 0, 0.0), groups(n)),
            Op::Concat => {
                let (da, db) = (last(xs), last(&ins[1].shape));
                let rows = x.numel() / da;
                self.nano(Some(&bx), b1.as_ref(), None, &bo, nano_push(6, rows, da, db, 0, 0.0), groups(n))
            }
            Op::MeanRows => {
                let (t, d) = (xs[xs.len() - 2], last(xs));
                let outer = x.numel() / (t * d);
                self.nano(Some(&bx), None, None, &bo, nano_push(9, outer, d, 0, t, 0.0), groups(n))
            }
            Op::ConvShort => {
                let (t, c, k) = (xs[0], xs[1], ins[1].shape[1]);
                self.nano(Some(&bx), b1.as_ref(), None, &bo, nano_push(11, t, c, 0, k, 0.0), groups(n))
            }
            Op::Attention { scale } => {
                let (h, t, d) = (xs[0], xs[1], xs[2]);
                self.attn_tile_fits(op, d)?;
                let bv = self.buf(ins[2])?.clone();
                let du = self.dummy.clone().expect("the dummy buffer");
                let bk = b1.clone().expect("attention's k");
                let st = self.temp(2 * h * t)?;
                let fwd = if self.attn_cm_on(d) { Shader::AttnCm } else { Shader::AttnTile };
                if let Err(e) = self.dispatch(fwd, &[&bx, &bk, &bv, &du, &bo, &st], &attn_push(h, t, d, 0, *scale), attn_grid(h, t)) {
                    self.drop_temp(st)?;
                    return Err(e);
                }
                if !self.attn_keep {
                    return self.drop_temp(st);
                }
                let key = (ins[0].id, ins[1].id, ins[2].id);
                if let Some((old, st0)) = self.attn_cache.insert(key, (out.id, st)) {
                    self.attn_out.remove(&old);
                    self.drop_temp(st0)?;
                }
                self.attn_out.insert(out.id, key);
                Ok(())
            }
            _ => Err(Self::refuse(op)),
        }
    }

    fn backward(&mut self, op: &Op, ins: &[&Tensor], gout: &Tensor, gins: &[Option<&Tensor>]) -> Result<()> {
        let _map = InMap::enter(&self.touches);
        if matches!(op, Op::GroupedMatmulMxfp4 { .. }) {
            let mut f32s: Vec<&Tensor> = vec![ins[0], gout];
            f32s.extend(gins.iter().flatten());
            Self::f32_only(op, &f32s)?;
            if ins[1].dtype != DType::U8 {
                return Err(err(format!("{}: blocks buffer {} must be U8, got {:?}", op.name(), ins[1].id, ins[1].dtype)));
            }
        } else {
            let mut all: Vec<&Tensor> = ins.to_vec();
            all.push(gout);
            all.extend(gins.iter().flatten());
            Self::f32_only(op, &all)?;
        }
        // L4: a shadowed weight is its frozen body; its grad is refused by name (a step would leave its shadow stale)
        if matches!(op, Op::Matmul { .. }) && gins.get(1).is_some_and(Option::is_some) && self.shadows.contains_key(&ins[1].id) {
            return Err(err(format!("{}: buffer {} has a bf16 shadow (L4, its frozen body) and was asked for a grad", op.name(), ins[1].id)));
        }
        if let Op::Attention { scale } = op {
            return self.attention_back(op, ins, gout, gins, *scale);
        }
        let (x, xs) = (ins[0], ins[0].shape.as_slice());
        let bx = self.buf(x)?.clone();
        let bg = self.buf(gout)?.clone();
        let b1 = if ins.len() > 1 { Some(self.buf(ins[1])?.clone()) } else { None };
        let gn = gout.numel();
        if let (Op::LeanHead { targets, cap, .. }, true) = (op, self.fused_head) {
            let bw = b1.clone().expect("lean_head has two inputs");
            return self.head_backward(&bx, &bw, &bg, targets, xs, &ins[1].shape, *cap, gins);
        }
        for (i, gi) in gins.iter().enumerate() {
            let Some(gi) = gi else { continue };
            let n = gi.numel();
            // a grad still owing its zero takes its first contribution whole, in place (0 + v is v; a -0.0 stays -0.0, as torch's
            // first grad is assigned, never added): no temp, no +=
            let direct = self.owed.contains(&gi.id);
            let tmp = if direct { self.buf_whole(gi)? } else { self.temp(n)? };
            let r: Result<()> = match op {
                // L4: dX = g . W through W's bf16 shadow (W^T [K, N] as transposed weight matrix): [M, N] . [K, N]^T
                Op::Matmul { ta: false, tb: true } if i == 0 && xs[0] > 8 && self.shadows.contains_key(&ins[1].id) => {
                    let (_, wt16, n, k) = self.shadows[&ins[1].id].clone();
                    self.mm_bf16(&bg, &wt16, &tmp, xs[0], k, n)
                }
                Op::Matmul { ta, tb } | Op::Bmm { ta, tb } => {
                    let bs = ins[1].shape.as_slice();
                    let bt = if matches!(op, Op::Bmm { .. }) { xs[0] } else { 1 };
                    let bb = b1.as_ref().unwrap();
                    // C = A' B' (A' = op(A), B' = op(B)): dA' = g B'^T, dB' = A'^T g, each read back into its stored layout
                    let (m2, n2, k2, ta2, tb2) = mm_grad_dims(xs, bs, *ta, *tb, i);
                    match (i, *ta) {
                        (0, false) => self.mm(&bg, bb, &tmp, m2, n2, k2, bt, ta2, tb2, true),
                        (0, true) => self.mm(bb, &bg, &tmp, m2, n2, k2, bt, ta2, tb2, true),
                        (_, _) if !*tb => self.mm(&bx, &bg, &tmp, m2, n2, k2, bt, ta2, tb2, true),
                        _ => self.mm(&bg, &bx, &tmp, m2, n2, k2, bt, ta2, tb2, true),
                    }
                }
                Op::Add => {
                    if i == 0 {
                        self.run4(Shader::Elt, Some(&bg), None, None, &tmp, P { mode: mode::COPY, n: gn as u32, ..P::default() }, groups(gn))
                    } else {
                        self.run4(Shader::Elt, None, None, Some(&bg), &tmp, P { mode: mode::REDUCE, n: gn as u32, a: n as u32, b: 0, ..P::default() }, groups(n))
                    }
                }
                Op::Mul => {
                    if i == 0 {
                        self.run4(Shader::Elt, None, b1.as_ref(), Some(&bg), &tmp, P { mode: mode::MUL_BACK_A, n: gn as u32, a: ins[1].numel() as u32, ..P::default() }, groups(gn))
                    } else {
                        self.run4(Shader::Elt, Some(&bx), None, Some(&bg), &tmp, P { mode: mode::REDUCE, n: gn as u32, a: n as u32, b: 1, ..P::default() }, groups(n))
                    }
                }
                Op::Scale(s) => self.run4(Shader::Elt, Some(&bg), None, None, &tmp, P { mode: mode::SCALE, n: n as u32, s: *s as f32, ..P::default() }, groups(n)),
                Op::Silu => self.run4(Shader::Elt, Some(&bx), None, Some(&bg), &tmp, P { mode: mode::SILU_BACK, n: n as u32, ..P::default() }, groups(n)),
                Op::Sigmoid => self.run4(Shader::Elt, Some(&bx), None, Some(&bg), &tmp, P { mode: mode::SIGMOID_BACK, n: n as u32, ..P::default() }, groups(n)),
                Op::Mask { kind } => match mask_push(op, kind, xs, n, mode::MASK_BACK) {
                    Ok(p) => self.run4(Shader::Elt, None, None, Some(&bg), &tmp, p, groups(n)),
                    Err(e) => Err(e),
                },
                Op::Reshape { .. } => self.run4(Shader::Elt, Some(&bg), None, None, &tmp, P { mode: mode::COPY, n: n as u32, ..P::default() }, groups(n)),
                Op::Permute { perm } => {
                    // the grad comes back through the inverse permutation, read off the output's shape
                    let mut inv = vec![0usize; perm.len()];
                    for (k, &p) in perm.iter().enumerate() {
                        inv[p] = k;
                    }
                    match Self::perm_words(&gout.shape, &inv) {
                        Ok(w) => {
                            let w = self.temp_params(&w)?;
                            let r = self.run4(Shader::Elt, Some(&bg), Some(&w), None, &tmp, P { mode: mode::PERMUTE, n: n as u32, ..P::default() }, groups(n));
                            self.drop_temp(w)?;
                            r
                        }
                        Err(e) => Err(e),
                    }
                }
                Op::RmsNorm { eps } => {
                    let (rows, d) = (n / last(xs), last(xs));
                    self.run4(Shader::Rows, Some(&bx), None, Some(&bg), &tmp, P { mode: mode::RMS_BACK, n: rows as u32, a: d as u32, s: *eps as f32, ..P::default() }, [rows as u32, 1, 1])
                }
                Op::GroupedMatmul { ids, tw } => {
                    let ws = ins[1].shape.as_slice();
                    let (r, k, e, nn) = (xs[0], xs[1], ws[0], if *tw { ws[1] } else { ws[2] });
                    let (words, nt) = if i == 0 { grouped_words_tiled(ids, e, GROUPED_MM_TR)? } else { grouped_words(ids, e)? };
                    let w = self.temp_params(&words)?;
                    let res = if i == 0 {
                        // dx[r] = g[r] . W_e^T: the tiled GEMM over the output's grad, the transpose flipped, (K, N) swapped
                        let p = P { n: r as u32, a: nn as u32, b: k as u32, c: (!*tw) as u32, d: nt as u32, e: e as u32, ..P::default() };
                        if nt == 0 { Ok(()) } else { self.run4(Shader::GroupedMm, Some(&bg), Some(&w), b1.as_ref(), &tmp, p, [k.div_ceil(64) as u32, nt as u32, 1]) }
                    } else {
                        // dW per expert as a tiled GEMM (grouped_dw.comp): g_e^T . x_e over the expert's rows in perm's order.
                        // Chunk across experts (`p.f = e_off`) and submit each chunk separately so a large full-F32 MoE dW
                        // (`E=48, N=K=2304`) stays well below amdgpu's 10s ring timeout even when sharing a GPU.
                        let chunks = grouped_dw_expert_chunks(e, GROUPED_DW_EXPERT_CHUNK);
                        let multi = chunks.len() > 1;
                        let mut r_dw: Result<()> = Ok(());
                        if multi && self.record && self.profiler.borrow().is_none() && !self.pending.borrow().is_empty() {
                            r_dw = self.submit(false);
                        }
                        for (e_off, e_cnt) in chunks {
                            if r_dw.is_err() {
                                break;
                            }
                            let p = P {
                                n: r as u32,
                                a: k as u32,
                                b: nn as u32,
                                c: *tw as u32,
                                e: e as u32,
                                f: e_off as u32,
                                ..P::default()
                            };
                            r_dw = self.run4(
                                Shader::GroupedDw,
                                Some(&bx),
                                Some(&w),
                                Some(&bg),
                                &tmp,
                                p,
                                [k.div_ceil(64) as u32, nn.div_ceil(64) as u32, e_cnt as u32],
                            );
                            if r_dw.is_ok() && multi && self.record && self.profiler.borrow().is_none() {
                                r_dw = self.submit(false);
                                if r_dw.is_ok() && self.inflight.borrow().len() >= GROUPED_DW_MAX_INFLIGHT {
                                    r_dw = self.drain();
                                }
                            }
                        }
                        r_dw
                    };
                    self.drop_temp(w)?;
                    res
                }
                Op::ScatterAdd { ids } => {
                    if i == 0 {
                        self.run4(Shader::Elt, Some(&bg), None, None, &tmp, P { mode: mode::COPY, n: n as u32, ..P::default() }, groups(n))
                    } else {
                        let w = self.temp_params(ids)?;
                        let res = self.run4(Shader::Rows, Some(&bg), Some(&w), None, &tmp, P { mode: mode::GET_ROWS, n: ids.len() as u32, a: xs[1] as u32, ..P::default() }, groups(n));
                        self.drop_temp(w)?;
                        res
                    }
                }
                Op::SumNorm { eps } => {
                    let (rows, d) = (n / last(xs), last(xs));
                    self.run4(Shader::Rows, Some(&bx), None, Some(&bg), &tmp, P { mode: mode::SUMNORM_BACK, n: rows as u32, a: d as u32, s: *eps as f32, ..P::default() }, [rows as u32, 1, 1])
                }
                Op::Softcap { cap } => self.run4(Shader::Elt, Some(&bx), None, Some(&bg), &tmp, P { mode: mode::SOFTCAP_BACK, n: n as u32, s: *cap as f32, ..P::default() }, groups(n)),
                Op::L2Clip { thr, eps } => {
                    let (rows, d) = (n / last(xs), last(xs));
                    self.run4(Shader::Rows, Some(&bx), None, Some(&bg), &tmp, P { mode: mode::L2CLIP_BACK, n: rows as u32, a: d as u32, s: *thr as f32, t: *eps as f32, ..P::default() }, [rows as u32, 1, 1])
                }
                Op::SoftmaxSink => {
                    let (rows, d) = (x.numel() / last(xs), last(xs));
                    if i == 0 {
                        let (has_sink, rph) = if ins.len() == 2 { (1u32, (rows / ins[1].shape[0]) as u32) } else { (0u32, 1u32) };
                        self.run4(Shader::Rows, Some(&bx), b1.as_ref(), Some(&bg), &tmp, P { mode: mode::SOFTMAX_BACK, n: rows as u32, a: d as u32, b: rph, c: has_sink, ..P::default() }, [rows as u32, 1, 1])
                    } else if i == 1 && ins.len() == 2 {
                        let n_sinks = ins[1].shape[0];
                        if n_sinks == 0 || !rows.is_multiple_of(n_sinks) {
                            Err(err(format!("softmax_sink: rows ({rows}) not divisible by n_sinks ({n_sinks})")))
                        } else {
                            let rph = (rows / n_sinks) as u32;
                            self.run4(Shader::Rows, Some(&bx), b1.as_ref(), Some(&bg), &tmp, P { mode: mode::SOFTMAX_SINK_BACK, n: n_sinks as u32, a: d as u32, b: rph, ..P::default() }, [n_sinks as u32, 1, 1])
                        }
                    } else {
                        Err(Self::refuse(op))
                    }
                }
                Op::ClampSwiGlu { gate_max, up_lim, alpha } => {
                    let md = if i == 0 { mode::CLAMP_SWIGLU_DG } else { mode::CLAMP_SWIGLU_DU };
                    self.run4(
                        Shader::Elt,
                        Some(&bx),
                        b1.as_ref(),
                        Some(&bg),
                        &tmp,
                        P { mode: md, n: n as u32, a: (*alpha as f32).to_bits(), s: *gate_max as f32, t: *up_lim as f32, ..P::default() },
                        groups(n),
                    )
                }
                Op::RopeTable if i == 0 => self.run4(
                    Shader::Elt,
                    Some(&bg),
                    b1.as_ref(),
                    None,
                    &tmp,
                    P { mode: mode::ROPE_TABLE_BWD, n: n as u32, a: xs[2] as u32, b: xs[1] as u32, ..P::default() },
                    groups(n),
                ),
                Op::GroupedMatmulMxfp4 { ids, e, n: nn, k } if i == 0 => {
                    let (words, nt) = grouped_words_tiled(ids, *e, GROUPED_MM_TR)?;
                    if nt == 0 {
                        Ok(())
                    } else {
                        let w = self.temp_params(&words)?;
                        let p = P { mode: 1, n: xs[0] as u32, a: *nn as u32, b: *k as u32, c: 0, d: nt as u32, e: *e as u32, ..P::default() };
                        let res = self.run4(Shader::GroupedMm, Some(&bg), Some(&w), b1.as_ref(), &tmp, p, [k.div_ceil(64) as u32, nt as u32, 1]);
                        self.drop_temp(w)?;
                        res
                    }
                }
                Op::LogSoftmax { .. } => {
                    let (rows, d) = (n / last(xs), last(xs));
                    self.run4(Shader::Rows, Some(&bx), None, Some(&bg), &tmp, P { mode: mode::LOGSOFTMAX_BACK, n: rows as u32, a: d as u32, ..P::default() }, [rows as u32, 1, 1])
                }
                Op::GatherTarget { ids } => {
                    let w = self.temp_params(ids)?;
                    let r = self.run4(Shader::Rows, None, Some(&w), Some(&bg), &tmp, P { mode: mode::GATHER_BACK, n: xs[0] as u32, a: xs[1] as u32, ..P::default() }, groups(n));
                    self.drop_temp(w)?;
                    r
                }
                Op::GetRows { ids } => {
                    let w = self.temp_params(&scatter_words(ids, xs[0])?)?;
                    let r = self.run4(Shader::Rows, None, Some(&w), Some(&bg), &tmp, P { mode: mode::GET_ROWS_BACK, n: ids.len() as u32, a: xs[1] as u32, b: xs[0] as u32, ..P::default() }, groups(n));
                    self.drop_temp(w)?;
                    r
                }
                Op::LayerNorm { eps } => {
                    let (rows, d) = (n / last(xs), last(xs));
                    self.nano(Some(&bx), None, Some(&bg), &tmp, nano_push(1, rows, d, 0, 0, *eps as f32), [rows as u32, 1, 1])
                }
                Op::Gelu => self.nano(Some(&bx), None, Some(&bg), &tmp, nano_push(3, 1, n, 0, 0, 0.0), groups(n)),
                Op::Abs => self.nano(Some(&bx), None, Some(&bg), &tmp, nano_push(5, 1, n, 0, 0, 0.0), groups(n)),
                Op::Concat => {
                    let (da, db) = (last(xs), last(&ins[1].shape));
                    let rows = x.numel() / da;
                    let md = if i == 0 { 7 } else { 8 };
                    self.nano(None, None, Some(&bg), &tmp, nano_push(md, rows, da, db, 0, 0.0), groups(n))
                }
                Op::MeanRows => {
                    let (t, d) = (xs[xs.len() - 2], last(xs));
                    let outer = x.numel() / (t * d);
                    self.nano(None, None, Some(&bg), &tmp, nano_push(10, outer, d, 0, t, 0.0), groups(n))
                }
                Op::ConvShort => {
                    let (t, c, k) = (xs[0], xs[1], ins[1].shape[1]);
                    if i == 0 {
                        self.nano(None, b1.as_ref(), Some(&bg), &tmp, nano_push(12, t, c, 0, k, 0.0), groups(n))
                    } else {
                        self.nano(Some(&bx), None, Some(&bg), &tmp, nano_push(13, t, c, 0, k, 0.0), groups(n))
                    }
                }
                _ => Err(Self::refuse(op)),
            };
            if direct {
                r?;
                continue;
            }
            let r = r.and_then(|_| {
                let dst = self.buf(gi)?.clone();
                self.accumulate(&dst, &tmp, n)
            });
            self.drop_temp(tmp)?;
            r?;
        }
        Ok(())
    }
}

impl VkDevice {
    /// Reshape as a view: `out` gives back the buffer it was made with and holds `x`'s (x's owed zero paid first), so nothing is
    /// dispatched and the two read the same bytes. `held` counts the buffer's holders; `free` releases it with the last.
    fn reshape_view(&mut self, x: &Tensor, out: &Tensor) -> Result<()> {
        if x.id == out.id {
            self.buf(x)?;
            return Ok(());
        }
        let xb = self.buf(x)?.clone();
        let xlife = self.bufs.get(&x.id).map(|b| b.1).ok_or_else(|| err(format!("no device buffer {}", x.id)))?;
        let (own, life) = self.bufs.remove(&out.id).ok_or_else(|| err(format!("no device buffer {}", out.id)))?;
        self.owed.remove(&out.id);
        if release_ref(&mut self.held, &own.buffer) {
            self.release(own, life)?;
        }
        *self.held.entry(xb.buffer).or_insert(1) += 1;
        self.bufs.insert(out.id, (xb, xlife));
        Ok(())
    }

    /// The attention takes the coopmat tiles: bf16 cooperative matrices opened (L4), not refused by word, a head of at most 128
    /// and a subgroup of at least 16 (four whole subgroups a workgroup).
    pub fn attn_cm_on(&self, d: usize) -> bool {
        self.gpu.coopmat_bf16 && self.attn_cm && d <= 128 && self.gpu.subgroup_size >= 16
    }

    /// This device's widest tile head (attn_maxd of its shared memory).
    pub fn attn_maxd(&self) -> usize {
        attn_maxd(self.gpu.limits().max_compute_shared_memory_size)
    }

    /// The tile shaders hold a head of at most attn_maxd in shared rows: a wider one is refused by name before a dispatch.
    fn attn_tile_fits(&self, op: &Op, d: usize) -> Result<()> {
        if self.gpu.subgroup_size < 16 {
            return Err(err(format!("{}: the tiles' rows meet by a 16-lane shuffle; this device's subgroup is {}", op.name(), self.gpu.subgroup_size)));
        }
        let max = self.attn_maxd();
        if d > max {
            return Err(err(format!("{}: a head of {d} past the tile shaders' {max} on this device", op.name())));
        }
        Ok(())
    }

    /// Op::Attention's backward (E3's L3): the row stats (lse, delta) recomputed by tiles, then dq by query blocks and dk, dv
    /// by key blocks. An owed grad takes its contribution whole, in place; a live one takes it through a temp and +=, as the
    /// map's other backwards do. dk and dv come from one kernel, so the one not wanted is written to a temp and dropped.
    fn attention_back(&mut self, op: &Op, ins: &[&Tensor], gout: &Tensor, gins: &[Option<&Tensor>], scale: f64) -> Result<()> {
        let (h, t, d) = (ins[0].shape[0], ins[0].shape[1], ins[0].shape[2]);
        self.attn_tile_fits(op, d)?;
        if gins.iter().all(Option::is_none) {
            return Ok(());
        }
        let n = h * t * d;
        let bq = self.buf(ins[0])?.clone();
        let bk = self.buf(ins[1])?.clone();
        let bv = self.buf(ins[2])?.clone();
        let bg = self.buf(gout)?.clone();
        let du = self.dummy.clone().expect("the dummy buffer");
        // the forward's lse and its output where the forward is still held (the cache), else the stats recomputed
        let key = (ins[0].id, ins[1].id, ins[2].id);
        let kept = match self.attn_cache.remove(&key) {
            Some((out_id, st)) => {
                self.attn_out.remove(&out_id);
                match self.bufs.get(&out_id).map(|b| b.0.clone()) {
                    Some(bo) => Some((bo, st)),
                    None => {
                        self.drop_temp(st)?;
                        None
                    }
                }
            }
            None => None,
        };
        let cm = self.attn_cm_on(d);
        let (st, bo) = match kept {
            Some((bo, st)) => (st, Some(bo)),
            None => (self.temp(2 * h * t)?, None),
        };
        // on the coopmat route a missed forward runs again into a temp output (its lse is the bf16 scores', which the backward's
        // p reads; the f32 STATS would not match them)
        let (bo, o_tmp) = match (bo, cm) {
            (None, true) => {
                let o = self.temp(n)?;
                (Some(o.clone()), Some(o))
            }
            (b, _) => (b, None),
        };
        // each grad's target: the owed grad itself (written whole), a temp added into a live grad, a spare temp (dk or dv
        // not wanted while its twin is), or nothing (dq not wanted is never run)
        enum Tg {
            Whole(DeviceBuffer),
            Add(DeviceBuffer, Tensor),
            Spare(DeviceBuffer),
            Unrun,
        }
        let kv = gins.get(1).is_some_and(Option::is_some) || gins.get(2).is_some_and(Option::is_some);
        let mut tg: Vec<Tg> = Vec::with_capacity(3);
        let mut r: Result<()> = Ok(());
        for i in 0..3 {
            let made = match gins.get(i).copied().flatten() {
                Some(gi) if self.owed.contains(&gi.id) => self.buf_whole(gi).map(Tg::Whole),
                Some(gi) => self.temp(n).map(|b| Tg::Add(b, gi.clone())),
                None if i > 0 && kv => self.temp(n).map(Tg::Spare),
                None => Ok(Tg::Unrun),
            };
            match made {
                Ok(m) => tg.push(m),
                Err(e) => {
                    r = Err(e);
                    break;
                }
            }
        }
        let at = |t: &Tg| match t {
            Tg::Whole(b) | Tg::Add(b, _) | Tg::Spare(b) => b.clone(),
            Tg::Unrun => du.clone(),
        };
        let grid = attn_grid(h, t);
        if r.is_ok() {
            if let Some(o) = &o_tmp {
                r = self.dispatch(Shader::AttnCm, &[&bq, &bk, &bv, &du, o, &st], &attn_push(h, t, d, 0, scale), grid);
            }
        }
        if r.is_ok() {
            r = match &bo {
                // DELTA (f32 tiles) · DELTA16 on the coopmat route, in attn_cm.comp's own bf16 conversion
                Some(bo) if cm => self.dispatch(Shader::AttnCm, &[&bq, &bk, &bv, &bg, bo, &st], &attn_push(h, t, d, 5, scale), grid),
                Some(bo) => self.dispatch(Shader::AttnTile, &[&bq, &bk, &bv, &bg, bo, &st], &attn_push(h, t, d, 4, scale), grid),
                None => self.dispatch(Shader::AttnTile, &[&bq, &bk, &bv, &bg, &du, &st], &attn_push(h, t, d, 1, scale), grid),
            };
        }
        if r.is_ok() && !matches!(tg[0], Tg::Unrun) {
            let dq = at(&tg[0]);
            let sh = if cm { Shader::AttnCmBwd } else { Shader::AttnTileBwd };
            r = self.dispatch(sh, &[&bq, &bk, &bv, &bg, &st, &dq, &du], &attn_push(h, t, d, 2, scale), grid);
        }
        if r.is_ok() && kv {
            let (dk, dv) = (at(&tg[1]), at(&tg[2]));
            let sh = if cm { Shader::AttnCmBwd } else { Shader::AttnTileBwd };
            r = self.dispatch(sh, &[&bq, &bk, &bv, &bg, &st, &dk, &dv], &attn_push(h, t, d, 3, scale), grid);
        }
        // the temps' contributions added into their live grads, then every temp given back (on a refusal too)
        for x in tg {
            match x {
                Tg::Add(b, gi) => {
                    if r.is_ok() {
                        r = self.buf(&gi).cloned().and_then(|dst| self.accumulate(&dst, &b, n));
                    }
                    let dr = self.drop_temp(b);
                    r = r.and(dr);
                }
                Tg::Spare(b) => {
                    let dr = self.drop_temp(b);
                    r = r.and(dr);
                }
                Tg::Whole(_) | Tg::Unrun => {}
            }
        }
        if let Some(o) = o_tmp {
            let dr = self.drop_temp(o);
            r = r.and(dr);
        }
        let dr = self.drop_temp(st);
        r.and(dr)
    }
}

/// elt.comp's MASK / MASK_BACK push for a mask kind; an explicit keep-bit mask is not built on the device
fn mask_push(op: &Op, kind: &MaskKind, xs: &[usize], n: usize, md: u32) -> Result<P> {
    let (tq, tk) = (xs[xs.len() - 2] as u32, xs[xs.len() - 1] as u32);
    let (c, d, e) = match kind {
        MaskKind::Causal { offset } => (0, *offset as u32, 0),
        MaskKind::Sliding { window, offset } => (1, *offset as u32, *window as u32),
        MaskKind::Keep(_) => return Err(err(format!("{}: an explicit keep-bit mask on the device is not built", op.name()))),
    };
    Ok(P { mode: md, n: n as u32, a: tq, b: tk, c, d, e, ..P::default() })
}

#[cfg(test)]
#[path = "devtape_tests.rs"]
pub(crate) mod tests;

#[cfg(test)]
#[path = "devtape_red.rs"]
mod red;

#[cfg(test)]
#[path = "attn_tile_tests.rs"]
mod attn_tile_tests;
