// SPDX-License-Identifier: Apache-2.0

//! The device tape held to the CPU tape: every op the map routes, forward and every input's grad, the
//! same tape calls on CpuDevice<f32> and on VkDevice, at tile seams and at Nano's widths; and the refusals (an op with no
//! kernel, a tensor the device does not hold) said by name, never run on the host. The red team's devtape_red.rs holds what
//! this file could not see: each op's own dispatches (an alloc's zeroing dispatched too, so a count here proved nothing), no
//! host path in the map, grads that add into a live grad, the mask's backward under a live seed, eps at short rows.

use std::rc::Rc;

use super::VkDevice;
use crate::core::{DType, Device, Life, MaskKind, Op, Tape, Tensor};
use crate::cpu::CpuDevice;
use crate::vk::util::seeded;

fn ids(v: &[u32]) -> Rc<[u32]> {
    Rc::from(v.to_vec())
}

/// (op, its input shapes, a scale for its inputs' values); every Nano op at a seam and at its widths
pub fn cases() -> Vec<(&'static str, Op, Vec<Vec<usize>>, f64)> {
    let mut c: Vec<(&'static str, Op, Vec<Vec<usize>>, f64)> = Vec::new();
    for (ta, tb) in [(false, false), (false, true), (true, false), (true, true)] {
        let (a, b) = (if ta { vec![7, 5] } else { vec![5, 7] }, if tb { vec![9, 7] } else { vec![7, 9] });
        c.push(("matmul", Op::Matmul { ta, tb }, vec![a, b], 1.0));
        let (a, b) = (if ta { vec![3, 70, 66] } else { vec![3, 66, 70] }, if tb { vec![3, 65, 70] } else { vec![3, 70, 65] });
        c.push(("bmm", Op::Bmm { ta, tb }, vec![a, b], 1.0));
    }
    c.push(("matmul its qkv", Op::Matmul { ta: false, tb: true }, vec![vec![37, 1536], vec![4608, 1536]], 1.0));
    // lora_well's rank-16 matmuls (nano/lora.rs) at its widths: x A^T (K the room's in), then (x A^T) B^T (K = r), each grad
    // the thin kernel's seams (shaders/thin.comp: 2 <= N <= 16, K >= 256, M past skinny's 8): odd N, K off a slice, both B forms
    c.push(("matmul thin seam tb", Op::Matmul { ta: false, tb: true }, vec![vec![9, 301], vec![5, 301]], 1.0));
    c.push(("matmul thin seam", Op::Matmul { ta: false, tb: false }, vec![vec![9, 301], vec![301, 2]], 1.0));
    // the thin kernel's K split (vk::devtape thin_splits): two ranges of whole 16-blocks, the last cut short of a block, both B forms
    c.push(("matmul thin split seam", Op::Matmul { ta: false, tb: false }, vec![vec![20, 1301], vec![1301, 7]], 1.0));
    c.push(("matmul thin split seam tb", Op::Matmul { ta: false, tb: true }, vec![vec![20, 1301], vec![7, 1301]], 1.0));
    for (fin, fout) in [(1536, 4608), (1536, 1536), (1536, 4096), (4096, 1536)] {
        c.push(("matmul lora x.A^T", Op::Matmul { ta: false, tb: true }, vec![vec![37, fin], vec![16, fin]], 1.0));
        c.push(("matmul lora xa.B^T", Op::Matmul { ta: false, tb: true }, vec![vec![37, 16], vec![fout, 16]], 1.0));
    }
    c.push(("add suffix", Op::Add, vec![vec![3, 65], vec![65]], 1.0));
    c.push(("add whole", Op::Add, vec![vec![2, 3, 4], vec![2, 3, 4]], 1.0));
    c.push(("mul suffix", Op::Mul, vec![vec![4, 3, 70], vec![3, 70]], 1.0));
    c.push(("mul its norm weight", Op::Mul, vec![vec![37, 1536], vec![1536]], 1.0));
    c.push(("scale", Op::Scale(0.0883883476), vec![vec![130]], 2.0));
    c.push(("silu", Op::Silu, vec![vec![3, 70]], 4.0));
    c.push(("sigmoid", Op::Sigmoid, vec![vec![3, 70]], 4.0));
    c.push(("mask causal", Op::Mask { kind: MaskKind::Causal { offset: 0 } }, vec![vec![2, 5, 5]], 1.0));
    c.push(("mask causal offset", Op::Mask { kind: MaskKind::Causal { offset: 2 } }, vec![vec![3, 7]], 1.0));
    c.push(("mask sliding", Op::Mask { kind: MaskKind::Sliding { window: 3, offset: 1 } }, vec![vec![2, 6, 7]], 1.0));
    c.push(("reshape", Op::Reshape { shape: Rc::from(vec![6usize, 35]) }, vec![vec![3, 70]], 1.0));
    for perm in [vec![1usize, 0, 2], vec![2, 0, 1], vec![1, 2, 0, 3], vec![0, 2, 1, 3]] {
        let shape = if perm.len() == 3 { vec![3, 5, 7] } else { vec![3, 2, 4, 5] };
        c.push(("permute", Op::Permute { perm: Rc::from(perm) }, vec![shape], 1.0));
    }
    c.push(("permute its qkv", Op::Permute { perm: Rc::from(vec![1usize, 2, 0, 3]) }, vec![vec![9, 3, 12, 128]], 1.0));
    c.push(("rms_norm", Op::RmsNorm { eps: 1e-5 }, vec![vec![3, 70]], 1.0));
    c.push(("rms_norm its width", Op::RmsNorm { eps: 1e-5 }, vec![vec![4, 1536]], 3.0));
    c.push(("softmax", Op::SoftmaxSink, vec![vec![4, 70]], 4.0));
    c.push(("softmax its scores", Op::SoftmaxSink, vec![vec![12, 9, 9]], 4.0));
    c.push(("log_softmax", Op::LogSoftmax { chunk: 2 }, vec![vec![4, 9]], 3.0));
    c.push(("gather_target", Op::GatherTarget { ids: ids(&[2, 0, 8, 8]) }, vec![vec![4, 9]], 1.0));
    c.push(("get_rows", Op::GetRows { ids: ids(&[2, 2, 0, 5, 1]) }, vec![vec![6, 70]], 1.0));
    c.push(("get_rows its qkv part", Op::GetRows { ids: ids(&[1]) }, vec![vec![3, 4608]], 1.0));
    c.push(("layer_norm", Op::LayerNorm { eps: 1e-5 }, vec![vec![3, 70]], 2.0));
    c.push(("layer_norm its pair", Op::LayerNorm { eps: 1e-5 }, vec![vec![4, 4608]], 2.0));
    c.push(("gelu", Op::Gelu, vec![vec![3, 70]], 5.0));
    c.push(("abs", Op::Abs, vec![vec![3, 70]], 1.0));
    c.push(("concat", Op::Concat, vec![vec![3, 5], vec![3, 9]], 1.0));
    c.push(("mean_rows", Op::MeanRows, vec![vec![2, 7, 65]], 1.0));
    // Inkling's L2 clip (its q, k at 128 a head, its relative heads): rows that clip and rows that pass, at a seam (70) and its
    // head width; a threshold over every row's norm (nothing clips, the grad is g); one under every row's (all clip)
    c.push(("l2_clip mixed", Op::L2Clip { thr: 4.6, eps: 1e-6 }, vec![vec![6, 70]], 1.0));
    c.push(("l2_clip its head", Op::L2Clip { thr: 8.0, eps: 1e-6 }, vec![vec![12, 128]], 1.5));
    c.push(("l2_clip none clip", Op::L2Clip { thr: 1e3, eps: 1e-6 }, vec![vec![3, 70]], 1.0));
    c.push(("l2_clip all clip", Op::L2Clip { thr: 0.5, eps: 0.0 }, vec![vec![3, 70]], 1.0));
    // E3's L3 (Op::Attention by tiles: blocks of 32 rows, key tiles of 32 forward and 16 backward): T = 1; T under, on and past
    // a tile (15, 16, 17, 31, 32, 33) so the causal diagonal falls at a seam; T 65 (a third block of one row); a head not a
    // multiple of 4 or 16 (5, 65), a head of 40 (its second output column past the head) and of 64; its head (128) at its heads
    // (12) and a brief of 37; values large enough that a row's max matters
    for (h, t, d) in [
        (2usize, 1usize, 8usize),
        (2, 15, 8),
        (1, 16, 16),
        (3, 17, 5),
        (2, 31, 64),
        (1, 32, 64),
        (2, 33, 65),
        (2, 65, 40),
        (12, 37, 128),
        (1, 70, 128),
    ] {
        c.push(("attention tiles", Op::Attention { scale: (d as f64).powf(-0.5) }, vec![vec![h, t, d]; 3], 3.0));
    }
    // Inkling's MoE on the device: rows through their expert, an expert past one tile (16 rows), an expert no row reaches, K and
    // N off a 64 seam, both weight layouts; then at a wider shape (K 576, N 288) as its experts' tiles see it
    let grouped_ids: Vec<u32> = (0..37u32).map(|r| if r % 2 == 0 { 2 } else { [0, 4, 1][(r as usize / 2) % 3] }).collect();
    c.push(("grouped", Op::GroupedMatmul { ids: ids(&grouped_ids), tw: false }, vec![vec![37, 70], vec![5, 70, 65]], 1.0));
    c.push(("grouped tw", Op::GroupedMatmul { ids: ids(&grouped_ids), tw: true }, vec![vec![37, 70], vec![5, 65, 70]], 1.0));
    // grouped_mm.comp's own seam: one expert past a 64-row tile (100 rows of expert 2), both layouts
    let deep_ids: Vec<u32> = (0..150u32).map(|i| if i % 3 == 0 { 0 } else { 2 }).collect();
    c.push(("grouped past a 64 tile tw", Op::GroupedMatmul { ids: ids(&deep_ids), tw: true }, vec![vec![150, 70], vec![3, 65, 70]], 1.0));
    c.push(("grouped past a 64 tile", Op::GroupedMatmul { ids: ids(&deep_ids), tw: false }, vec![vec![150, 70], vec![3, 70, 65]], 1.0));
    let wide_ids: Vec<u32> = (0..40u32).map(|r| (r * 7 + r / 5) % 4).collect();
    c.push(("grouped wide tw", Op::GroupedMatmul { ids: ids(&wide_ids), tw: true }, vec![vec![40, 576], vec![4, 288, 576]], 1.0));
    // Multi-chunk GroupedDw seam (`E=13` across 4 chunks of 4 + tail 1, with unreached experts 3 and 11), both layouts
    let chunked_ids: Vec<u32> = (0..52u32)
        .map(|r| [0, 1, 2, 4, 5, 6, 7, 8, 9, 10, 12][(r as usize * 3 + 1) % 11])
        .collect();
    c.push(("grouped chunked E13 tw", Op::GroupedMatmul { ids: ids(&chunked_ids), tw: true }, vec![vec![52, 70], vec![13, 65, 70]], 1.0));
    c.push(("grouped chunked E13", Op::GroupedMatmul { ids: ids(&chunked_ids), tw: false }, vec![vec![52, 70], vec![13, 70, 65]], 1.0));
    c.push(("scatter_add", Op::ScatterAdd { ids: ids(&[0, 2, 2, 5, 0, 0, 3, 2, 5]) }, vec![vec![6, 70], vec![9, 70]], 1.0));
    c.push(("sum_norm its route", Op::SumNorm { eps: 1e-20 }, vec![vec![37, 8]], 1.0));
    c.push(("sum_norm seam", Op::SumNorm { eps: 0.0 }, vec![vec![3, 70]], 1.0));
    c.push(("softcap its head", Op::Softcap { cap: 30.0 }, vec![vec![4, 70]], 60.0));
    c.push(("softcap its gate", Op::Softcap { cap: 4.0 }, vec![vec![4, 70]], 30.0));
    c.push(("softcap past the clamp", Op::Softcap { cap: 1.0 }, vec![vec![3, 70]], 40.0));
    // its lean head (L2's kernel): two vocabulary spans (V past 1024) and two backward chunks (T past 64), D off the slab seam;
    // its softcap of 30 and none; a target in every span
    let tg: Vec<u32> = (0..70u32).map(|t| (t * 37 + 5) % 1100).collect();
    c.push(("lean_head its softcap", Op::LeanHead { targets: ids(&tg), chunk: 70, cap: Some(30.0) }, vec![vec![70, 90], vec![1100, 90]], 1.0));
    c.push(("lean_head no cap", Op::LeanHead { targets: ids(&[3, 0, 69, 12, 12]), chunk: 2, cap: None }, vec![vec![5, 40], vec![70, 40]], 2.0));
    c
}

/// A case's inputs shaped as its op reads them, defined once for this file and the red team's: the softmax case's row every
/// key of which is unseen (the CPU reads it 0, and its grad 0, never NaN); SumNorm's rows positive, as its router's chosen
/// sigmoid scores are (a row summing near zero is ill-conditioned in f32 on any device, and a zero one refused)
pub fn shaped(label: &str, op: &Op, data: &mut [Vec<f64>]) {
    if matches!(op, Op::SoftmaxSink) && label == "softmax" {
        for v in data[0][70..140].iter_mut() {
            *v = f64::NEG_INFINITY;
        }
    }
    if matches!(op, Op::SumNorm { .. }) {
        for v in data[0].iter_mut() {
            *v = v.abs() + 0.05;
        }
    }
}

/// The dispatches an op's own map owes (red_each_op_dispatches_its_own_kernels): one kernel forward and kernel + acc a wanted
/// grad, except the lean head, which owns its walk: PART and COMB forward; backward the two again, then per 64-row chunk DA and
/// one kernel a wanted grad, then an acc a wanted grad
/// Owed (forward, backward) dispatches for one op given which inputs want gradients (`want[i]`).
pub fn owed_dispatches(op: &Op, shapes: &[Vec<usize>], want: &[bool]) -> (u64, u64) {
    let wanted = want.iter().filter(|&&w| w).count() as u64;
    match op {
        Op::LeanHead { .. } => {
            let chunks = shapes[0][0].div_ceil(64) as u64;
            (2, 2 + chunks * (1 + wanted) + wanted)
        }
        Op::GroupedMatmul { .. } => {
            let dx = u64::from(want.first().copied().unwrap_or(false)) * 2;
            let dw = if want.get(1).copied().unwrap_or(false) {
                super::grouped_dw_expert_chunks(shapes[1][0], super::GROUPED_DW_EXPERT_CHUNK).len() as u64 + 1
            } else {
                0
            };
            (1, dx + dw)
        }
        _ => (1, 2 * wanted),
    }
}

/// (y, each input's grad) of one op on a tape over `dev`, the backward seeded by `seed` (zero where y is not finite)
pub fn walk<D: Device + 'static>(t: &mut Tape<D>, op: &Op, shapes: &[Vec<usize>], data: &[Vec<f64>]) -> crate::core::Result<(Vec<f64>, Vec<Vec<f64>>)> {
    let ins: Vec<Tensor> = shapes
        .iter()
        .zip(data)
        .enumerate()
        .map(|(i, (s, d))| t.leaf(&format!("in{i}"), s, DType::F32, d, Life::Step, true))
        .collect::<crate::core::Result<_>>()?;
    let refs: Vec<&Tensor> = ins.iter().collect();
    let y = t.op(op.clone(), &refs)?;
    let yv = t.read(&y)?;
    let seed: Vec<f64> = seeded(yv.len(), 7).iter().zip(&yv).map(|(r, v)| if v.is_finite() { *r as f64 } else { 0.0 }).collect();
    t.backward(&y, Some(&seed))?;
    let gs = ins.iter().map(|x| t.read(&t.grad(x).expect("a grad for every input"))).collect::<crate::core::Result<_>>()?;
    t.end_step()?;
    Ok((yv, gs))
}

/// max |a - b| over the reference's largest finite value (floor 1e-6); a -inf where the reference has -inf agrees, any other
/// non-finite is a miss
pub fn rel(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    let scale = b.iter().filter(|v| v.is_finite()).fold(1e-6f64, |m, v| m.max(v.abs()));
    let mut w = 0.0f64;
    for (x, y) in a.iter().zip(b) {
        if !y.is_finite() || !x.is_finite() {
            if x != y {
                return f64::INFINITY;
            }
            continue;
        }
        w = w.max((x - y).abs());
    }
    w / scale
}

/// the bar for an op's read: f32 against f32 (1e-5), a K-term sum's 2 K u where the op is a matmul
pub fn bar(op: &Op, shapes: &[Vec<usize>]) -> f64 {
    match op {
        Op::Matmul { .. } | Op::Bmm { .. } | Op::GroupedMatmul { .. } | Op::LeanHead { .. } => {
            let k = shapes[0].iter().chain(shapes[1].iter()).copied().max().unwrap_or(1) as f64;
            (2.0 * k / 16_777_216.0).max(1e-5)
        }
        _ => 1e-5,
    }
}

#[test]
#[ignore = "SKIPPED (not run): opens a Vulkan device; run with -- --include-ignored where one is present"]
fn devtape_every_op_reads_as_the_cpu_tape() {
    let Some(dev) = VkDevice::for_test("devtape_every_op_reads_as_the_cpu_tape", 1 << 26, 1 << 28) else { return };
    let name = dev.name().to_string();
    let mut vt = Tape::new(dev);
    let mut lines = Vec::new();
    let mut red = Vec::new();
    for (i, (label, op, shapes, scale)) in cases().into_iter().enumerate() {
        let mut data: Vec<Vec<f64>> = shapes.iter().enumerate().map(|(j, s)| seeded(s.iter().product(), 31 + 7 * i as u64 + j as u64).iter().map(|v| *v as f64 * scale).collect()).collect();
        shaped(label, &op, &mut data);
        let before = vt.dev.dispatches;
        let mut ct = Tape::new(CpuDevice::<f32>::new());
        let (cy, cg) = walk(&mut ct, &op, &shapes, &data).unwrap();
        let (vy, vg) = match walk(&mut vt, &op, &shapes, &data) {
            Ok(r) => r,
            Err(e) => {
                red.push(format!("{label} ({}): the device refused: {e}", op.name()));
                let _ = vt.end_step();
                continue;
            }
        };
        let b = bar(&op, &shapes);
        // the dynamic net (HostTouches): no host copy of a buffer's values while the map ran this op, forward or backward
        let touched = vt.dev.touches.values.replace(0);
        if touched != 0 {
            red.push(format!("{label} ({}): the map copied buffer values on the host {touched} times", op.name()));
        }
        let ry = rel(&vy, &cy);
        let rg: Vec<f64> = vg.iter().zip(&cg).map(|(v, c)| rel(v, c)).collect();
        let worst = rg.iter().copied().fold(ry, f64::max);
        lines.push(format!("{label} ({}) {shapes:?}: y {ry:e}, grads {rg:?} (bar {b:e}, {} dispatches)", op.name(), vt.dev.dispatches - before));
        if !(worst <= b) {
            red.push(format!("{label} ({}) {shapes:?}: y {ry:e}, grads {rg:?} over {b:e}", op.name()));
        }
    }
    for l in &lines {
        println!("devtape on {name}: {l}");
    }
    assert!(red.is_empty(), "devtape on {name}:\n{}", red.join("\n"));
}

#[test]
#[ignore = "SKIPPED (not run): opens a Vulkan device; run with -- --include-ignored where one is present"]
fn devtape_refuses_by_name_and_never_runs_on_the_host() {
    let Some(dev) = VkDevice::for_test("devtape_refuses_by_name_and_never_runs_on_the_host", 1 << 20, 1 << 22) else { return };
    let mut t = Tape::new(dev);
    // an op the map does not route: refused at the op, by name
    let x = t.leaf("x", &[2, 2, 4], DType::F32, &seeded(16, 1).iter().map(|v| *v as f64).collect::<Vec<_>>(), Life::Step, true).unwrap();
    let e = t.op(Op::Rope { pos: Rc::from(vec![0i64, 1]), theta: 1e4, neox: true }, &[&x]).unwrap_err().to_string();
    assert!(e.contains("rope") && e.contains("no device kernel"), "{e}");
    // RopeTable backward w.r.t. the frozen cos/sin table (i == 1) has no device kernel and is refused by name
    let rx = t.leaf("rx", &[2, 2, 4], DType::F32, &seeded(16, 2).iter().map(|v| *v as f64).collect::<Vec<_>>(), Life::Step, false).unwrap();
    let rt = t.leaf("rt", &[2, 4], DType::F32, &seeded(8, 3).iter().map(|v| *v as f64).collect::<Vec<_>>(), Life::Step, true).unwrap();
    let ry = t.op(Op::RopeTable, &[&rx, &rt]).unwrap();
    let e = t.backward(&ry, Some(&vec![1.0; 16])).unwrap_err().to_string();
    assert!(e.contains("rope_table") && e.contains("no device kernel"), "{e}");
    t.end_step().unwrap();
    // SumNorm over a row whose sum reads zero: the CPU refuses it by name; the device writes that row NaN (loud, the step's
    // NaN stop), never a finite share; its refusal by name is OWED (a status word read at the next sync)
    let z = t.leaf("z", &[2, 2], DType::F32, &[1.0, -1.0, 0.5, 0.5], Life::Step, true).unwrap();
    let zy = t.op(Op::SumNorm { eps: 0.0 }, &[&z]).unwrap();
    let zv = t.read(&zy).unwrap();
    assert!(zv[0].is_nan() && zv[1].is_nan() && (zv[2] - 0.5).abs() < 1e-7, "{zv:?}");
    // a grouped matmul whose id names an expert the weight does not hold: refused, never read past the weight
    let gx = t.leaf("gx", &[2, 4], DType::F32, &seeded(8, 3).iter().map(|v| *v as f64).collect::<Vec<_>>(), Life::Step, true).unwrap();
    let gw = t.leaf("gw", &[2, 4, 3], DType::F32, &seeded(24, 4).iter().map(|v| *v as f64).collect::<Vec<_>>(), Life::Step, true).unwrap();
    assert!(t.op(Op::GroupedMatmul { ids: ids(&[0, 2]), tw: false }, &[&gx, &gw]).is_err());
    t.end_step().unwrap();
    // a tensor the device does not hold (bf16 today): refused at its upload
    let e = t.leaf("b", &[4], DType::BF16, &[1.0, 2.0, 3.0, 4.0], Life::Step, false).unwrap_err().to_string();
    assert!(e.contains("f32 only"), "{e}");
}

/// microbenchmark's microbench for a read: its route tie head's widest tensor (1536 x 4608 f32, 28 MB) read back direct (a host read
/// of the arena's own memory) and through host-cached staging, each timed, the two byte for byte; and a step's grad summed on
/// the device by Add's backward reads as the host's sum, bit for bit.
#[test]
#[ignore = "SKIPPED (not run): opens a Vulkan device; run with -- --include-ignored where one is present"]
fn devtape_readback_direct_and_staged() {
    let Some(mut dev) = VkDevice::for_test("devtape_readback_direct_and_staged", 1 << 28, 1 << 28) else { return };
    let n = 1536 * 4608;
    let v: Vec<f64> = seeded(n, 7).iter().map(|&x| x as f32 as f64).collect();
    let t = dev.alloc("bench.w", &[1536, 4608], DType::F32, Life::Persistent).unwrap();
    dev.upload(&t, &v).unwrap();
    let staged_default = dev.stage_reads;
    let read = |dev: &mut VkDevice, staged: bool| {
        dev.stage_reads = staged;
        let _ = dev.download(&t).unwrap();
        let t0 = std::time::Instant::now();
        let k = 5;
        let mut out = Vec::new();
        for _ in 0..k {
            out = dev.download(&t).unwrap();
        }
        let s = t0.elapsed().as_secs_f64() / k as f64;
        println!("readback {}: {:.1} ms a read, {:.0} MB/s", if staged { "staged" } else { "direct" }, s * 1e3, (n * 4) as f64 / s / 1e6);
        out
    };
    let direct = read(&mut dev, false);
    let staged = read(&mut dev, true);
    println!("readback: the arena's memory is host-cached: {}; staging on by default: {staged_default}", !staged_default);
    assert_eq!(direct, v, "the direct read is the upload");
    assert_eq!(staged, v, "the staged read is the upload");
    // the walk's grad sum: a zeroed sum, two grads added by Add's backward, against the host's f32 sum in the same order
    let (a, b) = (seeded(n, 8), seeded(n, 9));
    let sum = dev.alloc("bench.sum", &[1536, 4608], DType::F32, Life::Persistent).unwrap();
    for (i, g) in [&a, &b].into_iter().enumerate() {
        let gt = dev.alloc(&format!("bench.g{i}"), &[1536, 4608], DType::F32, Life::Persistent).unwrap();
        dev.upload(&gt, &g.iter().map(|&x| x as f64).collect::<Vec<_>>()).unwrap();
        dev.backward(&Op::Add, &[&sum, &gt], &gt, &[Some(&sum), None]).unwrap();
    }
    let host: Vec<f64> = a.iter().zip(&b).map(|(x, y)| ((0.0f32 + *x) + *y) as f64).collect();
    assert_eq!(dev.download(&sum).unwrap(), host, "the device's grad sum is the host's, bit for bit");
}

/// microbenchmark's microbench for the sit's step: keep_unless_new (the k-th largest |g|, the mask) and AdamW over its widest tie
/// tensor (7M), on the host as nano::sit_mask and round::adamw take it, then on the device (sitstep.comp). The cut is exact,
/// the mask bit for bit; AdamW within f32's own rounding (the device's sqrt and divide are not the host's).
#[test]
#[ignore = "SKIPPED (not run): opens a Vulkan device; run with -- --include-ignored where one is present"]
fn devtape_sit_step_on_the_device_reads_as_the_host() {
    use crate::nano::sit_mask::{self, Mode};
    use crate::round::adamw::AdamW;
    let Some(mut dev) = VkDevice::for_test("devtape_sit_step_on_the_device_reads_as_the_host", 1 << 30, 1 << 28) else { return };
    let n = 1536 * 4608;
    let g: Vec<f32> = seeded(n, 11).iter().map(|x| x * 1e-3).collect();
    let claim: Vec<bool> = seeded(n, 12).iter().map(|x| *x > 0.0).collect();
    let w0: Vec<f32> = seeded(n, 13).iter().map(|x| x * 0.02).collect();
    let mode = Mode::KeepUnlessNew { keep: 0.5, new: 0.5 };
    // the host, timed
    let t0 = std::time::Instant::now();
    let mut st_h = g.clone();
    let cut_h = sit_mask::apply(&mode, &claim, &mut st_h).unwrap();
    let t_mask = t0.elapsed().as_secs_f64();
    let mut w_h = w0.clone();
    let mut opt = AdamW::with_weight_decay(&[n], 1e-2);
    let t1 = std::time::Instant::now();
    opt.step(&mut [w_h.as_mut_slice()], &[st_h.as_slice()], 3e-4);
    let t_adam = t1.elapsed().as_secs_f64();
    println!("sit step host: mask {:.1} ms, adamw {:.1} ms", t_mask * 1e3, t_adam * 1e3);
    // the device
    let up = |dev: &mut VkDevice, name: &str, v: &[f32]| {
        let t = dev.alloc(name, &[n], DType::F32, Life::Persistent).unwrap();
        dev.upload(&t, &v.iter().map(|&x| x as f64).collect::<Vec<_>>()).unwrap();
        t
    };
    let gt = up(&mut dev, "ss.g", &g);
    let st = up(&mut dev, "ss.st", &vec![0.0; n]);
    let pt = up(&mut dev, "ss.p", &w0);
    let mt = up(&mut dev, "ss.m", &vec![0.0; n]);
    let vt = up(&mut dev, "ss.v", &vec![0.0; n]);
    let words: Vec<u32> = claim.chunks(32).map(|ch| ch.iter().enumerate().fold(0u32, |w, (b, &x)| w | ((x as u32) << b))).collect();
    let ct = dev.alloc("ss.claim", &[words.len()], DType::F32, Life::Persistent).unwrap();
    dev.upload_words(&ct, &words).unwrap();
    let t2 = std::time::Instant::now();
    let (cut_d, _) = dev.kth_abs(&gt, sit_mask::top_k(0.5, n)).unwrap();
    dev.sit_mask(&gt, &st, Some(&ct), cut_d, 1e-3).unwrap();
    let t_dmask = t2.elapsed().as_secs_f64();
    let c = AdamW::with_weight_decay(&[n], 1e-2).next_consts(3e-4);
    let t3 = std::time::Instant::now();
    dev.sit_adamw(&st, &pt, &mt, &vt, c).unwrap();
    let (_, _) = dev.fingerprint(&pt, None).unwrap();
    let t_dadam = t3.elapsed().as_secs_f64();
    println!("sit step device: cut+mask {:.1} ms, adamw+fingerprint {:.1} ms", t_dmask * 1e3, t_dadam * 1e3);
    assert_eq!(cut_d.to_bits(), cut_h.to_bits(), "the k-th largest |g| is exact");
    let st_d: Vec<f32> = dev.download(&st).unwrap().iter().map(|&x| x as f32).collect();
    assert!(st_d.iter().zip(&st_h).all(|(a, b)| a.to_bits() == b.to_bits()), "the mask is the host's bit for bit");
    let w_d: Vec<f32> = dev.download(&pt).unwrap().iter().map(|&x| x as f32).collect();
    let worst = w_d.iter().zip(&w_h).fold(0.0f64, |m, (a, b)| m.max((a - b).abs() as f64));
    let ulps = w_d.iter().zip(&w_h).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
    println!("sit step adamw: worst |device - host| {worst:e} ({ulps} of {n} not bit-equal)");
    assert!(worst <= 1e-8, "AdamW on the device within f32 rounding of the host's");
    let (fpd, z) = dev.fingerprint(&gt, Some(&st)).unwrap();
    let fph = g.iter().fold([0.0f64, 0.0, 0.0], |[s, q, m], &x| [s + x as f64, q + (x as f64) * (x as f64), m.max(x.abs() as f64)]);
    let zh = g.iter().zip(&st_h).filter(|(a, b)| **a != 0.0 && **b == 0.0).count();
    assert_eq!(z, zh, "the zeroed count");
    assert!((fpd[0] - fph[0]).abs() / fph[1].sqrt() < 1e-5 && (fpd[1] - fph[1]).abs() / fph[1] < 1e-5 && fpd[2] == fph[2], "fingerprint {fpd:?} vs {fph:?}");
}

/// microbenchmark's microbench for the route head's row (E1-SPEED): each matmul at its tie head's own shapes, and the 7M grad
/// accumulate, on the device's clock (vk::mm::time_ms, the median of 9 after 3), with what each reads in bytes over its time.
/// Menu M = 5 (its rows run 2 to 6), h 1536, 3h 4608.
#[test]
#[ignore = "SKIPPED (not run): opens a Vulkan device; run with -- --include-ignored where one is present"]
fn devtape_route_row_microbench() {
    use super::super::mm::{time_ms, Dims};
    use super::super::timestamp::GpuTimer;
    use super::Shader;
    let Some(mut dev) = VkDevice::for_test("devtape_route_row_microbench", 1 << 29, 1 << 26) else { return };
    let timer = match GpuTimer::new(dev.gpu) {
        Ok(t) => t,
        Err(e) => {
            println!("SKIPPED: devtape_route_row_microbench: no GPU timer ({e})");
            return;
        }
    };
    dev.kernel(Shader::Mm).unwrap();
    dev.kernel(Shader::Acc).unwrap();
    dev.kernel(Shader::Skinny).unwrap();
    let (m, h, h3) = (5u32, 1536u32, 4608u32);
    let buf = |dev: &mut VkDevice, name: &str, n: u32| dev.persist.alloc(name, (n as u64) * 4, Life::Persistent).unwrap();
    let a = buf(&mut dev, "mb.a", m * h3);
    let w = buf(&mut dev, "mb.w", h * h3);
    let c = buf(&mut dev, "mb.c", h * h3);
    let shapes = [
        ("fwd  x . W1^T     [5,4608]x[1536,4608]^T", Dims { m, n: h, k: h3, batches: 1, ta: false, tb: true }, (m * h3 + h * h3 + m * h) as f64),
        ("fwd  y . W2^T     [5,1536]x[1,1536]^T", Dims { m, n: 1, k: h, batches: 1, ta: false, tb: true }, (m * h + h + m) as f64),
        ("bwd  dy . W1      [5,1536]x[1536,4608]", Dims { m, n: h3, k: h, batches: 1, ta: false, tb: false }, (m * h + h * h3 + m * h3) as f64),
        ("bwd  dy^T . x     [1536,5]^T... dW1", Dims { m: h, n: h3, k: m, batches: 1, ta: true, tb: false }, (m * h + m * h3 + h * h3) as f64),
    ];
    for (name, d, floats) in shapes {
        let ms = time_ms(&dev.kernels[&Shader::Mm], &[&a, &w, &c], &d.push(), d.groups(), &timer, 3, 9).unwrap();
        println!("microbench {name}: {ms:.3} ms on the device ({:.0} GB/s of its bytes, grid {:?})", floats * 4.0 / (ms * 1e-3) / 1e9, d.groups());
        if d.m <= 8 && !d.ta {
            let push: Vec<u8> = [d.m, d.n, d.k, d.tb as u32].iter().flat_map(|x| x.to_le_bytes()).collect();
            let g = [d.n.div_ceil(16), 1, 1];
            let ms2 = time_ms(&dev.kernels[&Shader::Skinny], &[&a, &w, &c], &push, g, &timer, 3, 9).unwrap();
            println!("microbench {name}: skinny {ms2:.3} ms ({:.0} GB/s, {:.1}x)", floats * 4.0 / (ms2 * 1e-3) / 1e9, ms / ms2);
            // the same sums: mm.comp's order kept, so its C bit for bit
            let am: usize = (d.m * d.k) as usize;
            let bm: usize = (d.n * d.k) as usize;
            dev.persist.write_bytes(&a, &seeded(am, 21).iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>());
            dev.persist.write_bytes(&w, &seeded(bm, 22).iter().flat_map(|x| (x * 0.02).to_le_bytes()).collect::<Vec<u8>>());
            dev.kernels[&Shader::Mm].dispatch(&[&a, &w, &c], &d.push(), d.groups()).unwrap();
            let by_mm = dev.persist.read_f32(&c, (d.m * d.n) as usize);
            dev.kernels[&Shader::Skinny].dispatch(&[&a, &w, &c], &push, g).unwrap();
            let by_skinny = dev.persist.read_f32(&c, (d.m * d.n) as usize);
            let same = by_mm.iter().zip(&by_skinny).filter(|(x, y)| x.to_bits() == y.to_bits()).count();
            println!("microbench {name}: skinny equals mm.comp bit for bit on {same} of {}", by_mm.len());
            assert_eq!(same, by_mm.len(), "{name}: the skinny kernel keeps mm.comp's order");
        }
    }
    let n = h * h3;
    let push: Vec<u8> = [0u32, n, 0].iter().flat_map(|x| x.to_le_bytes()).collect();
    let ms = time_ms(&dev.kernels[&Shader::Acc], &[&w, &c], &push, [n.div_ceil(64), 1, 1], &timer, 3, 9).unwrap();
    println!("microbench acc  dst += src      7,077,888: {ms:.3} ms ({:.0} GB/s)", 3.0 * n as f64 * 4.0 / (ms * 1e-3) / 1e9);
    for b in [a, w, c] {
        dev.persist.free(b).unwrap();
    }
}

/// The device's own radix select and mask (E1-SPEED's recorded step: HIST + SELECT, MASK reading the cut from the state),
/// held to the host's keep_unless_new (nano::sit_mask::apply: the k-th largest |g| by selection, `>=` keeps every tie) on the
/// shapes a cut can be fooled by: every value equal, k inside a run of equal values, values parting only in the low byte, signed
/// zeros and both signs of one magnitude, k at 1 and at n, and a grad whose max is under 1e-12 (the whole claim zeroed). The cut
/// key exact, the mask bit for bit.
#[test]
#[ignore = "SKIPPED (not run): opens a Vulkan device; run with -- --include-ignored where one is present"]
fn devtape_radix_select_holds_the_hosts_cut_at_ties() {
    use crate::nano::sit_mask::{self, Mode};
    let Some(mut dev) = VkDevice::for_test("devtape_radix_select_holds_the_hosts_cut_at_ties", 1 << 26, 1 << 24) else { return };
    let n = 4099usize;
    let base = seeded(n, 31);
    let low = |i: usize| f32::from_bits(0x3a80_0000 | (i as u32 & 0xff));
    let cases: Vec<(&str, Vec<f32>, f64)> = vec![
        ("all equal", vec![1e-3; n], 0.5),
        ("k inside a run", (0..n).map(|i| if i % 3 == 0 { 2e-3 } else if i % 3 == 1 { 1e-3 } else { 5e-4 }).collect(), 0.5),
        ("the low byte", (0..n).map(low).collect(), 0.5),
        ("signs and zeros", (0..n).map(|i| match i % 4 { 0 => 0.0, 1 => -0.0, 2 => 1e-4, _ => -1e-4 }).collect(), 0.5),
        ("k = 1", base.clone(), 0.0),
        ("k = n", base.clone(), 1.0),
        ("seeded", base.iter().map(|x| x * 1e-3).collect(), 0.5),
        ("dead (max under 1e-12)", base.iter().map(|x| x * 1e-13).collect(), 0.5),
    ];
    let claim: Vec<bool> = seeded(n, 32).iter().map(|x| *x > 0.0).collect();
    let words: Vec<u32> = claim.chunks(32).map(|ch| ch.iter().enumerate().fold(0u32, |w, (b, &x)| w | ((x as u32) << b))).collect();
    let ct = dev.alloc("rs.claim", &[words.len()], DType::F32, Life::Persistent).unwrap();
    dev.upload_words(&ct, &words).unwrap();
    let hist = dev.alloc("rs.hist", &[257], DType::F32, Life::Persistent).unwrap();
    let state = dev.alloc("rs.state", &[4], DType::F32, Life::Persistent).unwrap();
    let counters = dev.alloc("rs.counters", &[4], DType::F32, Life::Persistent).unwrap();
    let gt = dev.alloc("rs.g", &[n], DType::F32, Life::Persistent).unwrap();
    let st = dev.alloc("rs.st", &[n], DType::F32, Life::Persistent).unwrap();
    for (name, g, d) in cases {
        let mode = Mode::KeepUnlessNew { keep: 0.5, new: d };
        let mut st_h = g.clone();
        let cut_h = sit_mask::apply(&mode, &claim, &mut st_h);
        dev.upload_words(&gt, &g.iter().map(|x| x.to_bits()).collect::<Vec<_>>()).unwrap();
        dev.rs_kth(&gt, sit_mask::top_k(d, n), &hist, &state).unwrap();
        dev.rs_mask(&gt, &st, Some(&ct), &state, &counters, 0, 1e-3).unwrap();
        let s = dev.read_words(&state).unwrap();
        let st_d: Vec<u32> = dev.read_words(&st).unwrap();
        if let Some(c) = cut_h {
            assert_eq!(s[3], c.to_bits() & 0x7fff_ffff, "{name}: the k-th largest |g| (k {})", sit_mask::top_k(d, n));
        }
        let bad = st_d.iter().zip(&st_h).filter(|(a, b)| **a != b.to_bits()).count();
        assert_eq!(bad, 0, "{name}: the mask is the host's bit for bit ({bad} of {n} differ)");
        println!("radix select {name}: cut {:?}, mask bit for bit", cut_h);
    }
}

/// skinny.comp keeps mm.comp's sums bit for bit (E1-SPEED's claim) on every short A the walk can hand it, not only the route
/// row's M = 5 at K a multiple of its 128-wide chunk: M 1 to 8, K with a chunk's tail and an 8-product tail (7, 130, 1000,
/// 1536), N off a 16-column workgroup (1, 17, 1536), B both ways (tb 1: x . W^T, tb 0: dy . W).
#[test]
#[ignore = "SKIPPED (not run): opens a Vulkan device; run with -- --include-ignored where one is present"]
fn devtape_skinny_is_mm_bit_for_bit_on_every_short_shape() {
    use super::super::mm::Dims;
    use super::Shader;
    let Some(mut dev) = VkDevice::for_test("devtape_skinny_is_mm_bit_for_bit_on_every_short_shape", 1 << 26, 1 << 24) else { return };
    dev.kernel(Shader::Mm).unwrap();
    dev.kernel(Shader::Skinny).unwrap();
    let (mk, kk, nk) = (8u32, 1536u32, 1536u32);
    let a = dev.persist.alloc("sk.a", (mk * kk) as u64 * 4, Life::Persistent).unwrap();
    let b = dev.persist.alloc("sk.b", (nk * kk) as u64 * 4, Life::Persistent).unwrap();
    let c = dev.persist.alloc("sk.c", (mk * nk) as u64 * 4, Life::Persistent).unwrap();
    let mut shapes = 0usize;
    for tb in [true, false] {
        for m in 1..=8u32 {
            for k in [7u32, 130, 1000, 1536] {
                for n in [1u32, 17, 1536] {
                    let d = Dims { m, n, k, batches: 1, ta: false, tb };
                    dev.persist.write_bytes(&a, &seeded((m * k) as usize, 41 + m as u64).iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>());
                    dev.persist.write_bytes(&b, &seeded((n * k) as usize, 51 + k as u64).iter().flat_map(|x| (x * 0.02).to_le_bytes()).collect::<Vec<u8>>());
                    dev.kernels[&Shader::Mm].dispatch(&[&a, &b, &c], &d.push(), d.groups()).unwrap();
                    let by_mm = dev.persist.read_f32(&c, (m * n) as usize);
                    let push: Vec<u8> = [m, n, k, tb as u32].iter().flat_map(|x| x.to_le_bytes()).collect();
                    dev.kernels[&Shader::Skinny].dispatch(&[&a, &b, &c], &push, [n.div_ceil(16), 1, 1]).unwrap();
                    let by_sk = dev.persist.read_f32(&c, (m * n) as usize);
                    let bad = by_mm.iter().zip(&by_sk).filter(|(x, y)| x.to_bits() != y.to_bits()).count();
                    assert_eq!(bad, 0, "M {m} K {k} N {n} tb {tb}: {bad} of {} sums part from mm.comp's", by_mm.len());
                    shapes += 1;
                }
            }
        }
    }
    println!("skinny equals mm.comp bit for bit on {shapes} shapes");
    for x in [a, b, c] {
        dev.persist.free(x).unwrap();
    }
}

/// microbenchmark for lora_well (nano/lora.rs, the body sit's adapter): its six rank-16 matmuls per room at its qkv shape on the
/// device's clock, forward and backward, beside the body's own qkv forward they ride on (NANO_LORA_BENCH_T, default 64..512)
#[test]
#[ignore = "SKIPPED (not run): opens a Vulkan device; run with -- --include-ignored where one is present"]
pub(crate) fn devtape_lora_well_mm_microbench() {
    use crate::vk::mm::{time_ms, Dims};
    use crate::vk::timestamp::GpuTimer;
    use super::Shader;
    let ts = crate::nano::lora::bench_ts();
    {
        let Some(mut dev) = VkDevice::for_test("devtape_lora_well_mm_microbench", 1 << 29, 1 << 26) else { return };
        let timer = match GpuTimer::new(dev.gpu) {
            Ok(t) => t,
            Err(e) => {
                println!("SKIPPED: no GPU timer ({e})");
                return;
            }
        };
        dev.kernel(Shader::Mm).unwrap();
        dev.kernel(Shader::Thin).unwrap();
        dev.kernel(Shader::Acc).unwrap();
        let buf = |dev: &mut VkDevice, name: &str, n: usize| dev.persist.alloc(name, (n as u64) * 4, crate::core::Life::Persistent).unwrap();
        let (h, q, r) = (1536u32, 4608u32, 16u32);
        let a = buf(&mut dev, "mb.a", 512 * 4608);
        let b = buf(&mut dev, "mb.b", 4608 * 1536);
        let c = buf(&mut dev, "mb.c", 512 * 4608);
        for &t in &ts {
            let t = t as u32;
            let base = Dims { m: t, n: q, k: h, batches: 1, ta: false, tb: true };
            let shapes = [
                ("x . A^T      [T,1536]x[16,1536]^T", Dims { m: t, n: r, k: h, batches: 1, ta: false, tb: true }),
                ("xa . B^T     [T,16]x[4608,16]^T", Dims { m: t, n: q, k: r, batches: 1, ta: false, tb: true }),
                ("dxa = g . B  [T,4608]x[4608,16]", Dims { m: t, n: r, k: q, batches: 1, ta: false, tb: false }),
                ("dB = g^T xa  [T,4608]^T x[T,16]", Dims { m: q, n: r, k: t, batches: 1, ta: true, tb: false }),
                ("dA = dxa^T x [T,16]^T x[T,1536]", Dims { m: r, n: h, k: t, batches: 1, ta: true, tb: false }),
                ("dx = dxa . A [T,16]x[16,1536]", Dims { m: t, n: h, k: r, batches: 1, ta: false, tb: false }),
            ];
            let bms = time_ms(&dev.kernels[&Shader::Mm], &[&a, &b, &c], &base.push(), base.groups(), &timer, 3, 9).unwrap();
            let mut sum = 0.0;
            for (name, d) in shapes {
                // the route the tape takes (VkDevice::mm): a thin C over a long K goes to thin.comp, the rest to mm.comp
                let thin = (2..=16).contains(&d.n) && d.k >= 256 && !d.ta;
                let ms = time_ms(&dev.kernels[&Shader::Mm], &[&a, &b, &c], &d.push(), d.groups(), &timer, 3, 9).unwrap();
                let route = if thin {
                    let push1: Vec<u8> = [d.m, d.n, d.k, d.tb as u32, 1].iter().flat_map(|x| x.to_le_bytes()).collect();
                    let th1 = time_ms(&dev.kernels[&Shader::Thin], &[&a, &b, &c], &push1, [d.m, 1, 1], &timer, 3, 9).unwrap();
                    // the split the tape takes (thin_splits), its slabs into c's room (the bench's c holds 512 x 4608) and the
                    // reduce timed beside it
                    let sp = super::thin_splits(d.m as usize, d.k as usize) as u32;
                    let push: Vec<u8> = [d.m, d.n, d.k, d.tb as u32, sp].iter().flat_map(|x| x.to_le_bytes()).collect();
                    let th = time_ms(&dev.kernels[&Shader::Thin], &[&a, &b, &c], &push, [d.m, 1, sp], &timer, 3, 9).unwrap();
                    let red_push: Vec<u8> = [2u32, d.m * d.n, sp].iter().flat_map(|x| x.to_le_bytes()).collect();
                    let rd = if sp > 1 { time_ms(&dev.kernels[&Shader::Acc], &[&c, &a], &red_push, [(d.m * d.n).div_ceil(64), 1, 1], &timer, 3, 9).unwrap() } else { 0.0 };
                    println!(
                        "microbench T {t:4} lora qkv {name}: mm.comp {ms:.4} ms, thin.comp one pass {th1:.4} ms, split {sp} {th:.4} + reduce {rd:.4} ms on the clock ({:.1}x the one pass)",
                        th1 / (th + rd)
                    );
                    th + rd
                } else {
                    println!("microbench T {t:4} lora qkv {name}: {ms:.4} ms on the clock");
                    ms
                };
                sum += route;
            }
            println!("microbench T {t:4} lora qkv: its six matmuls (the tape's routes) {sum:.4} ms beside the qkv forward x.W^T {bms:.4} ms ({:.2}x)", sum / bms);
        }
        for x in [a, b, c] {
            dev.persist.free(x).unwrap();
        }
    }
}

/// A neighbour for the layer_norm' tear's instrument (vk::nano_ops::tests::nano_ops_layer_norm_back_beside_a_neighbour): one
/// device context walking `which` op cases on the device tape, forward and grads, until `stop`: "lora" the rank-16 cases at
/// its widths, "big_mm" one plain matmul at its qkv width and T 512, "all" every case. Returns the walks made.
#[allow(dead_code)]
pub(crate) fn neighbour_walks(which: &str, stop: &std::sync::atomic::AtomicBool) -> usize {
    let Some(dev) = VkDevice::for_test("neighbour_walks", 1 << 28, 1 << 29) else { return 0 };
    let mut vt = Tape::new(dev);
    let picked: Vec<(&'static str, Op, Vec<Vec<usize>>, f64)> = match which {
        "big_mm" => vec![("big mm", Op::Matmul { ta: false, tb: true }, vec![vec![512, 1536], vec![4608, 1536]], 1.0)],
        "lora" => cases().into_iter().filter(|c| c.0.starts_with("matmul lora")).collect(),
        _ => cases(),
    };
    let data: Vec<Vec<Vec<f64>>> = picked
        .iter()
        .enumerate()
        .map(|(i, (_, _, shapes, scale))| shapes.iter().enumerate().map(|(j, s)| seeded(s.iter().product(), 31 + 7 * i as u64 + j as u64).iter().map(|v| *v as f64 * scale).collect()).collect())
        .collect();
    let mut n = 0;
    while !stop.load(std::sync::atomic::Ordering::Relaxed) {
        for ((_, op, shapes, _), d) in picked.iter().zip(&data) {
            if walk(&mut vt, op, shapes, d).is_err() {
                let _ = vt.end_step();
            }
            n += 1;
        }
    }
    n
}

/// VkDevice releases its own Gpu (instance, device, command pool, the driver's fd): opening and dropping many holds the
/// process's open fds to the driver flat (Linux: /proc/self/fd); the card's VRAM used is said beside it.
#[test]
#[ignore = "SKIPPED (not run): opens a Vulkan device; run with -- --include-ignored where one is present"]
fn devtape_open_and_drop_holds_the_process_flat() {
    // the read is the process's own (its fds, the card's VRAM), so it runs alone: in a slate this test re-runs itself in a child
    // process of its own (DEVTAPE_FLAT_CHILD), where no other test opens or drops a device beside it, and holds the child's verdict
    if std::env::var("DEVTAPE_FLAT_CHILD").is_err() {
        let out = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["vk::devtape::tests::devtape_open_and_drop_holds_the_process_flat", "--exact", "--include-ignored", "--nocapture", "--test-threads", "1"])
            .env("DEVTAPE_FLAT_CHILD", "1")
            .output()
            .expect("the test binary runs itself");
        let text = String::from_utf8_lossy(&out.stdout);
        for l in text.lines().filter(|l| l.starts_with("open and drop") || l.starts_with("SKIPPED")) {
            println!("{l}");
        }
        assert!(out.status.success(), "the child read red:\n{text}\n{}", String::from_utf8_lossy(&out.stderr));
        return;
    }
    let fds = || std::fs::read_dir("/proc/self/fd").map(|d| d.filter_map(|e| e.ok()).filter(|e| std::fs::read_link(e.path()).map(|p| p.starts_with("/dev/dri")).unwrap_or(false)).count());
    let vram = || std::fs::read_dir("/sys/class/drm").ok().map(|d| d.filter_map(|e| e.ok()).filter_map(|e| std::fs::read_to_string(e.path().join("device/mem_info_vram_used")).ok()).filter_map(|v| v.trim().parse::<u64>().ok()).sum::<u64>());
    {
        let Some(_warm) = VkDevice::for_test("devtape_open_and_drop_holds_the_process_flat", 1 << 26, 1 << 26) else { return };
    }
    let (f0, v0) = (fds(), vram());
    for i in 0..40 {
        let mut dev = VkDevice::for_test("devtape_open_and_drop_holds_the_process_flat", 1 << 28, 1 << 26).expect("a device opened once opens again");
        let mut t = Tape::new(std::mem::replace(&mut dev, VkDevice::for_test("devtape_open_and_drop_holds_the_process_flat", 1 << 16, 1 << 16).unwrap()));
        let x = t.leaf("x", &[64, 64], DType::F32, &seeded(4096, i).iter().map(|v| *v as f64).collect::<Vec<_>>(), Life::Step, false).unwrap();
        let y = t.op(Op::Scale(2.0), &[&x]).unwrap();
        let _ = t.read(&y).unwrap();
        t.end_step().unwrap();
    }
    let (f1, v1) = (fds(), vram());
    println!("open and drop x80: driver fds {f0:?} -> {f1:?}, VRAM used {v0:?} -> {v1:?}");
    if let (Ok(a), Ok(b)) = (f0, f1) {
        assert_eq!(a, b, "every VkDevice gives its driver fds back");
    }
    // VRAM used is the card's, not this process's (the slate's other tests and Nano's seat move it beside the child): said, not held
}

/// L2 off (INCUBATOR_LIFT_FUSED_HEAD unset): the device refuses the lean head by name, as it did before the lift, never run on
/// the host.
#[test]
#[ignore = "SKIPPED (not run): opens a Vulkan device; run with -- --include-ignored where one is present"]
fn devtape_lean_head_off_is_refused_by_name() {
    let Some(mut dev) = VkDevice::for_test("devtape_lean_head_off_is_refused_by_name", 1 << 20, 1 << 22) else { return };
    dev.fused_head = false;
    let mut t = Tape::new(dev);
    let h = t.leaf("h", &[2, 4], DType::F32, &seeded(8, 1).iter().map(|v| *v as f64).collect::<Vec<_>>(), Life::Step, true).unwrap();
    let w = t.leaf("w", &[5, 4], DType::F32, &seeded(20, 2).iter().map(|v| *v as f64).collect::<Vec<_>>(), Life::Step, false).unwrap();
    let e = t.op(Op::LeanHead { targets: ids(&[1, 4]), chunk: 2, cap: Some(30.0) }, &[&h, &w]).unwrap_err().to_string();
    assert!(e.contains("lean_head") && e.contains("INCUBATOR_LIFT_FUSED_HEAD"), "{e}");
}

/// L2's T4b on the device: a confident target (its margin past f32's cliff, ~16.6) keeps its digits. Its head at cap 30; each
/// position t reads its own direction (h[t] = e_t, W[tgt[t]] = a e_t, every other row 0 along it), so its target's logit is
/// 30 tanh(a / 30) and the other 99 read 0: nll = ln(1 + 99 e^-z). At a = 25 (z = 20.4) nll is about 1.4e-7: in f32 the
/// plain lse - z_t reads 0 there (lse's ulp at 20.4 is 1.9e-6); the device's softplus(ln so + m - z_t) reads it to 1e-4 of the
/// CPU tape's f64 and of the hand value. Position 2 (a = 2) is an ordinary token beside it. The gradients read as the CPU's.
#[test]
#[ignore = "SKIPPED (not run): opens a Vulkan device; run with -- --include-ignored where one is present"]
fn devtape_lean_head_keeps_a_confident_token() {
    let Some(dev) = VkDevice::for_test("devtape_lean_head_keeps_a_confident_token", 1 << 22, 1 << 24) else { return };
    let (tt, d, v) = (3usize, 8usize, 100usize);
    let tg = [7u32, 63, 42];
    let a = [25.0f64, 25.0, 2.0];
    let mut h = vec![0.0f64; tt * d];
    let mut w = vec![0.0f64; v * d];
    for t in 0..tt {
        h[t * d + t] = 1.0;
        w[tg[t] as usize * d + t] = a[t];
    }
    let op = Op::LeanHead { targets: ids(&tg), chunk: 3, cap: Some(30.0) };
    let shapes = vec![vec![tt, d], vec![v, d]];
    let data = vec![h, w];
    let mut ct = Tape::new(CpuDevice::<f64>::new());
    let (cy, cg) = walk(&mut ct, &op, &shapes, &data).unwrap();
    let mut vt = Tape::new(dev);
    let (vy, vg) = walk(&mut vt, &op, &shapes, &data).unwrap();
    for t in 0..tt {
        let z = 30.0 * (a[t] / 30.0).tanh();
        let hand = (1.0 + 99.0 * (-z).exp()).ln();
        let (rc, rv) = (((-cy[t]) - hand).abs() / hand, ((-vy[t]) - hand).abs() / hand);
        println!("position {t} (z {z:.4}): nll by hand {hand:e}, cpu f64 {:e} ({rc:e}), device {:e} ({rv:e})", -cy[t], -vy[t]);
        assert!(rc < 1e-6, "position {t}: the CPU tape's f64 is the hand value ({rc:e})");
        assert!(rv < 1e-4, "position {t}: the device keeps the digits ({rv:e})");
    }
    for (i, (x, y)) in vg.iter().zip(&cg).enumerate() {
        let r = rel(x, y);
        assert!(r < 1e-4, "grad {i}: {r:e}");
    }
}

/// L7's device read (flag off; enabled only explicitly): its seat's MXFP4 experts dequantized in-register inside the grouped
/// matmul, forward and the dX pass, against the CPU tape's GroupedMatmul over the CPU reference's dequant
/// (inkling2::dequant::mxfp4, itself bit for bit with gguf-py). Synthetic blocks: scales 2^-8 .. 2^3, every code, three
/// experts at its layout [E, N, K] (K the quantized axis, 3 blocks), an expert past one tile and ids out of order.
#[test]
#[ignore = "SKIPPED (not run): opens a Vulkan device; run with -- --include-ignored where one is present"]
fn devtape_grouped_mxfp4_reads_as_the_cpu_dequant() {
    let Some(dev) = VkDevice::for_test("devtape_grouped_mxfp4_reads_as_the_cpu_dequant", 1 << 22, 1 << 24) else { return };
    let (e, n, k, r) = (3usize, 40usize, 96usize, 37usize);
    let nb = e * n * k / 32;
    let mut s = 0x9e37_79b9u32;
    let mut next = || {
        s ^= s << 13;
        s ^= s >> 17;
        s ^= s << 5;
        s
    };
    let mut blocks = Vec::with_capacity(nb * 17);
    for _ in 0..nb {
        blocks.push(118 + (next() % 12) as u8);
        for _ in 0..16 {
            blocks.push((next() & 0xff) as u8);
        }
    }
    let w: Vec<f64> = crate::inkling2::dequant::mxfp4(&blocks, e * n * k).unwrap().into_iter().map(|v| v as f64).collect();
    let ids_v: Vec<u32> = (0..r as u32).map(|i| if i % 3 == 0 { 1 } else { (i * 7 % 5 % 3) as u32 }).collect();
    let xv: Vec<f64> = seeded(r * k, 5).iter().map(|v| *v as f64).collect();
    let gv: Vec<f64> = seeded(r * n, 6).iter().map(|v| *v as f64).collect();
    let mut ct = Tape::new(CpuDevice::<f32>::new());
    let cx = ct.leaf("x", &[r, k], DType::F32, &xv, Life::Step, false).unwrap();
    let cg = ct.leaf("g", &[r, n], DType::F32, &gv, Life::Step, false).unwrap();
    let cw = ct.leaf("w", &[e, n, k], DType::F32, &w, Life::Step, false).unwrap();
    let cy = ct.op(Op::GroupedMatmul { ids: ids(&ids_v), tw: true }, &[&cx, &cw]).unwrap();
    let cdx = ct.op(Op::GroupedMatmul { ids: ids(&ids_v), tw: false }, &[&cg, &cw]).unwrap();
    let (cy, cdx) = (ct.read(&cy).unwrap(), ct.read(&cdx).unwrap());
    let mut vt = Tape::new(dev);
    let vx = vt.leaf("x", &[r, k], DType::F32, &xv, Life::Step, false).unwrap();
    let vg = vt.leaf("g", &[r, n], DType::F32, &gv, Life::Step, false).unwrap();
    let vy = vt.dev.grouped_mxfp4(&vx, &blocks, &ids_v, e, n, k, false).unwrap();
    let vdx = vt.dev.grouped_mxfp4(&vg, &blocks, &ids_v, e, n, k, true).unwrap();
    let b = 2.0 * k.max(n) as f64 / 16_777_216.0;
    let (ry, rdx) = (rel(&vy, &cy), rel(&vdx, &cdx));
    println!("grouped mxfp4 on {}: y {ry:e}, dx {rdx:e} (bar {b:e})", vt.dev.name());
    assert!(ry <= b && rdx <= b, "y {ry:e} dx {rdx:e} over {b:e}");
    // a weight that is not whole blocks is refused by name
    let e2 = vt.dev.grouped_mxfp4(&vx, &blocks[1..], &ids_v, e, n, k, false).unwrap_err().to_string();
    assert!(e2.contains("grouped_mxfp4"), "{e2}");
    // L7 off: refused by name (red on regression), never read
    vt.dev.mxfp4_experts = false;
    let off = vt.dev.grouped_mxfp4(&vx, &blocks, &ids_v, e, n, k, false).unwrap_err().to_string();
    assert!(off.contains("INCUBATOR_LIFT_MXFP4_EXPERTS"), "{off}");
}

/// L5's fold against the separated path (P5a: lora::LoraLinear's own lora_out and backward, expert by expert on its routed rows,
/// added to the base grouped matmul on the CPU tape), at the golden pair (r 8, alpha 16) on 3 of 6 experts, one expert
/// past a tile and one no row reaches: y and dx within 1e-5 (f32; bf16 rounding is the arc's bar, ~4e-3), dA and dB per lit
/// expert within 1e-5 (the arc's bar). Off (L5 unset) the fold is refused by name, and the separated path is untouched (it is
/// this file's own reference).
#[test]
#[ignore = "SKIPPED (not run): opens a Vulkan device; run with -- --include-ignored where one is present"]
fn devtape_expert_fold_reads_as_the_separated_path() {
    use super::FoldDims;
    use crate::lora::{LoraLinear, Mat};
    let Some(mut dev) = VkDevice::for_test("devtape_expert_fold_reads_as_the_separated_path", 1 << 22, 1 << 26) else { return };
    let (e, n, k, rk, rows) = (6usize, 72usize, 136usize, 8usize, 41usize);
    let ids_v: Vec<u32> = (0..rows as u32).map(|i| if i % 2 == 0 { 2 } else { [0, 5, 1, 3][(i as usize / 2) % 4] }).collect();
    let slot: Vec<Option<usize>> = vec![Some(1), None, Some(0), None, None, Some(2)]; // experts 0, 2, 5 lit; 4 has no rows
    let lit_e = [2usize, 0, 5]; // slot l -> expert
    let f = |nn: usize, seed: u64, sc: f64| -> Vec<f64> { seeded(nn, seed).iter().map(|v| *v as f64 * sc).collect() };
    let x = f(rows * k, 11, 1.0);
    let w = f(e * n * k, 12, 0.1);
    let g = f(rows * n, 13, 1.0);
    let a = f(3 * rk * k, 14, 0.2);
    let b = f(3 * n * rk, 15, 0.2);
    let pairs: Vec<LoraLinear> = (0..3)
        .map(|l| {
            let am = Mat { rows: rk, cols: k, data: a[l * rk * k..(l + 1) * rk * k].iter().map(|v| *v as f32).collect() };
            let bm = Mat { rows: n, cols: rk, data: b[l * n * rk..(l + 1) * n * rk].iter().map(|v| *v as f32).collect() };
            LoraLinear::from_factors(format!("e{}", lit_e[l]), am, bm, 16.0).unwrap()
        })
        .collect();
    let s = pairs[0].scale();
    assert_eq!(s, 2.0, "r 8 alpha 16");
    // the separated path: the base on the CPU tape, then each lit expert's pair over its rows
    let mut ct = Tape::new(CpuDevice::<f32>::new());
    let cx = ct.leaf("x", &[rows, k], DType::F32, &x, Life::Step, false).unwrap();
    let cg = ct.leaf("g", &[rows, n], DType::F32, &g, Life::Step, false).unwrap();
    let cw = ct.leaf("w", &[e, n, k], DType::F32, &w, Life::Step, false).unwrap();
    let ty = ct.op(Op::GroupedMatmul { ids: ids(&ids_v), tw: true }, &[&cx, &cw]).unwrap();
    let tdx = ct.op(Op::GroupedMatmul { ids: ids(&ids_v), tw: false }, &[&cg, &cw]).unwrap();
    let mut y = ct.read(&ty).unwrap();
    let mut dx = ct.read(&tdx).unwrap();
    let (mut da, mut db) = (Vec::new(), Vec::new());
    for (l, pair) in pairs.iter().enumerate() {
        let mine: Vec<usize> = (0..rows).filter(|&r| ids_v[r] as usize == lit_e[l]).collect();
        let xm = Mat { rows: mine.len(), cols: k, data: mine.iter().flat_map(|&r| x[r * k..(r + 1) * k].iter().map(|v| *v as f32)).collect() };
        let gm = Mat { rows: mine.len(), cols: n, data: mine.iter().flat_map(|&r| g[r * n..(r + 1) * n].iter().map(|v| *v as f32)).collect() };
        let lo = pair.lora_out(&xm);
        let gr = pair.backward(&xm, &gm);
        for (i, &r) in mine.iter().enumerate() {
            for j in 0..n {
                y[r * n + j] += lo.data[i * n + j] as f64;
            }
            for j in 0..k {
                dx[r * k + j] += gr.dx.data[i * k + j] as f64;
            }
        }
        da.extend(gr.da.data.iter().map(|v| *v as f64));
        db.extend(gr.db.data.iter().map(|v| *v as f64));
    }
    let out = dev.expert_fold(&x, &w, &a, &b, Some(g.as_slice()), &ids_v, &slot, FoldDims { k, n, r: rk, e }, s).unwrap();
    let (ry, rdx, rda, rdb) = (rel(&out.y, &y), rel(out.dx.as_ref().unwrap(), &dx), rel(out.da.as_ref().unwrap(), &da), rel(out.db.as_ref().unwrap(), &db));
    println!("expert fold on {}: y {ry:e}, dx {rdx:e}, dA {rda:e}, dB {rdb:e} (bar 1e-5)", dev.name());
    assert!(ry <= 1e-5 && rdx <= 1e-5 && rda <= 1e-5 && rdb <= 1e-5);
    // the forward alone (no seed) reads the same y
    let fwd = dev.expert_fold(&x, &w, &a, &b, None, &ids_v, &slot, FoldDims { k, n, r: rk, e }, s).unwrap();
    assert_eq!(fwd.y, out.y, "the forward with no seed is the forward");
    // a slot two experts share (expert 0 and 2 both on pair 1, pair 0 then read by none): refused, never a silent wrong dA
    let dup: Vec<Option<usize>> = vec![Some(1), None, Some(1), None, None, Some(2)];
    let why = dev.expert_fold(&x, &w, &a, &b, None, &ids_v, &dup, FoldDims { k, n, r: rk, e }, s).unwrap_err().to_string();
    assert!(why.contains("shapes disagree"), "{why}");
    // off: refused by name
    dev.expert_fold = false;
    let why = dev.expert_fold(&x, &w, &a, &b, None, &ids_v, &slot, FoldDims { k, n, r: rk, e }, s).unwrap_err().to_string();
    assert!(why.contains("INCUBATOR_LIFT_EXPERT_FOLD"), "{why}");
}

/// microbenchmark for arc 2's device kernels at Inkling's real shapes (its head V 200,058 x D 2304 at its softcap; its routed experts'
/// gate_up, 128 x [2304, 2304], top-8 so R = 8 T rows), each kernel on the device's clock (GpuTimer, median of 9 after 3), on
/// synthetic values: L2's head (PART + COMB forward; the backward as the recompute plus T / 64 chunks of DA + DH) and the
/// grouped matmul (forward and dX). ARC2_BENCH_T names the T (512,2048). Its torch twin is the Python reference; walked by
/// the bench script only after the kernels hold against the CPU tape. Claims no number of its own: it prints them.
#[test]
#[ignore = "SKIPPED (not run): opens a Vulkan device; run with -- --include-ignored where one is present"]
pub(crate) fn devtape_arc2_microbench() {
    use super::{head_mode, mode, Shader, P, HEAD_CHUNK, HEAD_SPAN};
    use crate::vk::mm::time_ms;
    use crate::vk::timestamp::GpuTimer;
    let ts: Vec<usize> = std::env::var("ARC2_BENCH_T").ok().map(|v| v.split(',').filter_map(|x| x.parse().ok()).collect()).unwrap_or(vec![512, 2048]);
    let tmax = *ts.iter().max().unwrap();
    let fill = |n: usize, seed: u64, s: f32| -> Vec<u8> { seeded(n, seed).iter().flat_map(|v| (v * s).to_le_bytes()).collect() };
    let words = |w: &[u32]| -> Vec<u8> { w.iter().flat_map(|x| x.to_le_bytes()).collect() };
    {
        let (d, v) = (2304usize, 200_058usize);
        let Some(mut dev) = VkDevice::for_test("devtape_arc2_microbench head", 3 << 30, 1 << 26) else { return };
        let Ok(timer) = GpuTimer::new(dev.gpu) else { println!("SKIPPED: no GPU timer"); return };
        dev.kernel(Shader::Head).unwrap();
        let spans = v.div_ceil(HEAD_SPAN);
        let h = dev.persist.upload("mb.h", &fill(tmax * d, 1, 0.05)).unwrap();
        let w = dev.persist.upload("mb.w", &fill(v * d, 2, 0.05)).unwrap();
        let tg = dev.persist.upload("mb.tg", &words(&(0..tmax as u32).map(|t| t * 7919 % v as u32).collect::<Vec<_>>())).unwrap();
        let g = dev.persist.upload("mb.g", &fill(tmax, 3, 1.0)).unwrap();
        let aux = dev.persist.alloc("mb.aux", ((2 * tmax + 2 * tmax * spans) * 4) as u64, crate::core::Life::Persistent).unwrap();
        let out = dev.persist.alloc("mb.out", (tmax * d * 4) as u64, crate::core::Life::Persistent).unwrap();
        let sc = dev.persist.alloc("mb.sc", (HEAD_CHUNK * v * 4) as u64, crate::core::Life::Persistent).unwrap();
        for &t in &ts {
            let p = |m: u32| P { mode: m, n: t as u32, a: v as u32, b: d as u32, c: spans as u32, s: 30.0, ..P::default() }.bytes();
            let k = &dev.kernels[&Shader::Head];
            let bufs = [&h, &w, &tg, &g, &aux, &out, &sc];
            let part = time_ms(k, &bufs, &p(head_mode::PART), [spans as u32, t.div_ceil(64) as u32, 1], &timer, 3, 9).unwrap();
            let comb = time_ms(k, &bufs, &p(head_mode::COMB), [t.div_ceil(256) as u32, 1, 1], &timer, 3, 9).unwrap();
            let da = time_ms(k, &bufs, &p(head_mode::DA), [v.div_ceil(64) as u32, 1, 1], &timer, 3, 9).unwrap();
            let dh = time_ms(k, &bufs, &p(head_mode::DH), [d.div_ceil(64) as u32, 1, 1], &timer, 3, 9).unwrap();
            let chunks = t.div_ceil(HEAD_CHUNK) as f64;
            let fwd = part + comb;
            let bwd = fwd + chunks * (da + dh);
            let tf = 2.0 * (t * v * d) as f64 / (part * 1e-3) / 1e12;
            println!(
                "microbench arc2 head T {t:5} V {v} D {d}: PART {part:.2} ms ({tf:.2} TFLOP/s) COMB {comb:.3} ms -> forward {fwd:.2} ms; \
                 a chunk DA {da:.2} + DH {dh:.2} ms -> backward (recompute + {chunks} chunks) {bwd:.1} ms; held: forward {:.1} MB, backward + {:.1} MB",
                (2 * t + 2 * t * spans) as f64 * 4e-6,
                (HEAD_CHUNK * v) as f64 * 4e-6
            );
        }
    }
    {
        let (e, k, n) = (128usize, 2304usize, 2304usize);
        let Some(mut dev) = VkDevice::for_test("devtape_arc2_microbench grouped", 3 << 30, 1 << 26) else { return };
        let Ok(timer) = GpuTimer::new(dev.gpu) else { println!("SKIPPED: no GPU timer"); return };
        dev.kernel(Shader::GroupedMm).unwrap();
        let rmax = 8 * tmax;
        let x = dev.persist.upload("mb.x", &fill(rmax * k, 4, 0.05)).unwrap();
        let w = dev.persist.upload("mb.w", &fill(e * n * k, 5, 0.05)).unwrap();
        let y = dev.persist.alloc("mb.y", (rmax * n.max(k) * 4) as u64, crate::core::Life::Persistent).unwrap();
        for &t in &ts {
            let r = 8 * t;
            let ids: Vec<u32> = (0..r as u32).map(|i| (i * 37 + i / 8) % e as u32).collect();
            let (gw, nt) = super::grouped_words_tiled(&ids, e, super::GROUPED_MM_TR).unwrap();
            let wb = dev.persist.upload(&format!("mb.ids{t}"), &words(&gw)).unwrap();
            let kk = &dev.kernels[&Shader::GroupedMm];
            let pf = P { mode: mode::GROUPED_FWD, n: r as u32, a: k as u32, b: n as u32, c: 1, d: nt as u32, e: e as u32, ..P::default() }.bytes();
            let px = P { mode: mode::GROUPED_FWD, n: r as u32, a: n as u32, b: k as u32, c: 0, d: nt as u32, e: e as u32, ..P::default() }.bytes();
            let f = time_ms(kk, &[&x, &wb, &w, &y], &pf, [n.div_ceil(64) as u32, nt as u32, 1], &timer, 3, 9).unwrap();
            let dx = time_ms(kk, &[&x, &wb, &w, &y], &px, [k.div_ceil(64) as u32, nt as u32, 1], &timer, 3, 9).unwrap();
            let tf = |ms: f64| 2.0 * (r * k * n) as f64 / (ms * 1e-3) / 1e12;
            println!("microbench arc2 grouped T {t:5} R {r} E {e} [{n}, {k}]: forward {f:.2} ms ({:.2} TFLOP/s), dX {dx:.2} ms ({:.2} TFLOP/s)", tf(f), tf(dx));
        }
    }
    {
        // dW per expert (grouped_dw.comp) in a scope of its own: dW alone is E N K f32 (2.7 GB at its gate_up); it reads no W
        let (e, k, n) = (128usize, 2304usize, 2304usize);
        let Some(mut dev) = VkDevice::for_test("devtape_arc2_microbench grouped dW", 3 << 30, 1 << 26) else { return };
        let Ok(timer) = GpuTimer::new(dev.gpu) else { println!("SKIPPED: no GPU timer"); return };
        dev.kernel(Shader::GroupedDw).unwrap();
        let rmax = 8 * tmax;
        let x = dev.persist.upload("mb.x", &fill(rmax * k, 6, 0.05)).unwrap();
        let g = dev.persist.upload("mb.g", &fill(rmax * n, 7, 0.05)).unwrap();
        let dw = dev.persist.alloc("mb.dw", (e * n * k * 4) as u64, crate::core::Life::Persistent).unwrap();
        for &t in &ts {
            let r = 8 * t;
            let ids: Vec<u32> = (0..r as u32).map(|i| (i * 37 + i / 8) % e as u32).collect();
            let (gw, _) = super::grouped_words(&ids, e).unwrap();
            let wb = dev.persist.upload(&format!("mb.dwids{t}"), &words(&gw)).unwrap();
            let kk = &dev.kernels[&Shader::GroupedDw];
            let pd = P { n: r as u32, a: k as u32, b: n as u32, c: 1, e: e as u32, ..P::default() }.bytes();
            let ms = time_ms(kk, &[&x, &wb, &g, &dw], &pd, [k.div_ceil(64) as u32, n.div_ceil(64) as u32, e as u32], &timer, 3, 9).unwrap();
            let tfl = 2.0 * (r * k * n) as f64 / (ms * 1e-3) / 1e12;
            println!("microbench arc2 grouped dW T {t:5} R {r} E {e} [{n}, {k}]: {ms:.2} ms ({tfl:.2} TFLOP/s)");
        }
    }
    {
        // L5's dA and dB (expert_fold.comp DA, DB) at its gate_up, r 8, 16 and 128 lit experts, the TU scratch given
        use super::fold_mode;
        let (e, k, n, rk) = (128usize, 2304usize, 2304usize, 8usize);
        let Some(mut dev) = VkDevice::for_test("devtape_arc2_microbench fold dA dB", 1 << 30, 1 << 26) else { return };
        let Ok(timer) = GpuTimer::new(dev.gpu) else { println!("SKIPPED: no GPU timer"); return };
        dev.kernel(Shader::ExpertFold).unwrap();
        let rmax = 8 * tmax;
        let x = dev.persist.upload("mb.x", &fill(rmax * k, 8, 0.05)).unwrap();
        let g = dev.persist.upload("mb.g", &fill(rmax * n, 9, 0.05)).unwrap();
        let scr = dev.persist.upload("mb.scr", &fill(2 * rmax * rk, 10, 0.5)).unwrap();
        let ab = dev.persist.upload("mb.ab", &fill(e * n * rk, 11, 0.1)).unwrap();
        let out = dev.persist.alloc("mb.out", (e * n.max(k) * rk * 4) as u64, crate::core::Life::Persistent).unwrap();
        for &t in &ts {
            let r = 8 * t;
            let ids: Vec<u32> = (0..r as u32).map(|i| (i * 37 + i / 8) % e as u32).collect();
            for lit in [16usize, 128] {
                let (mut gw, nt) = super::grouped_words(&ids, e).unwrap();
                gw.extend((0..e).map(|q| if q < lit { q as u32 } else { u32::MAX }));
                gw.extend(ids.iter().copied());
                let wb = dev.persist.upload(&format!("mb.fw{t}.{lit}"), &words(&gw)).unwrap();
                let kk = &dev.kernels[&Shader::ExpertFold];
                let bufs = [&x, &wb, &ab, &ab, &ab, &g, &scr, &out];
                let pp = |m: u32| P { mode: m, n: r as u32, a: k as u32, b: n as u32, c: rk as u32, d: nt as u32, e: e as u32, s: 2.0, t: lit as f32, ..P::default() }.bytes();
                let da = time_ms(kk, &bufs, &pp(fold_mode::DA), [k.div_ceil(64) as u32, 1, lit as u32], &timer, 3, 9).unwrap();
                let db = time_ms(kk, &bufs, &pp(fold_mode::DB), [n.div_ceil(64) as u32, 1, lit as u32], &timer, 3, 9).unwrap();
                println!("microbench arc2 fold T {t:5} R {r} lit {lit} r {rk} [{n}, {k}]: dA {da:.3} ms, dB {db:.3} ms");
            }
        }
    }
}

/// The dynamic net (red on regression, beside red_the_map_has_no_host_path's text scan): a host read of a buffer's bytes made while
/// the map runs is counted by whatever route it came (here the arena's own read, as a helper in another module would reach
/// it); one made outside the map, and an op's params uploaded inside it, are not.
#[test]
#[ignore = "SKIPPED (not run): opens a Vulkan device; run with -- --include-ignored where one is present"]
fn devtape_host_touch_net_counts_a_host_read_in_the_map() {
    let Some(mut dev) = VkDevice::for_test("devtape_host_touch_net_counts_a_host_read_in_the_map", 1 << 20, 1 << 22) else { return };
    let b = dev.temp(16).unwrap();
    let _ = dev.step.read_bytes(&b, 64); // outside the map: not counted
    assert_eq!(dev.touches.values.get(), 0);
    {
        let _map = super::InMap::enter(&dev.touches);
        let w = dev.temp_params(&[1, 2, 3]).unwrap(); // an op's params: counted apart
        let _ = dev.step.read_bytes(&b, 64); // a host read inside the map
        let v = dev.temp_values(&[7, 8]).unwrap(); // values uploaded in the map: a host touch, never a param (red on regression)
        dev.drop_temp(w).unwrap();
        dev.drop_temp(v).unwrap();
    }
    assert_eq!((dev.touches.values.get(), dev.touches.params.get()), (2, 1), "a value read and a value upload counted, one param upload apart");
    dev.drop_temp(b).unwrap();
}


/// Reshape as a view (VkDevice::views): no dispatch, the input's bytes; a view of a view; a view outliving its base (the base
/// freed first, the buffer held until the view goes) and a base outliving its view; a view of a leaf whose zero is still owed;
/// grads through a chain of views read as the CPU's; the step block empties when every holder is gone.
#[test]
#[ignore = "SKIPPED (not run): opens a Vulkan device; run with -- --include-ignored where one is present"]
fn devtape_reshape_views_hold_their_bytes() {
    let Some(mut dev) = VkDevice::for_test("devtape_reshape_views_hold_their_bytes", 1 << 22, 1 << 24) else { return };
    dev.record = true;
    assert!(dev.views, "views are on by default (INCUBATOR_VK_VIEWS=0 turns them off)");
    let mut t = Tape::new(dev);
    let xs: Vec<f64> = seeded(24, 5).iter().map(|v| *v as f64).collect();
    let x = t.leaf("x", &[4, 6], DType::F32, &xs, Life::Step, true).unwrap();
    let before = t.dev.dispatches;
    let a = t.op(Op::Reshape { shape: Rc::from(vec![2usize, 12]) }, &[&x]).unwrap();
    let b = t.op(Op::Reshape { shape: Rc::from(vec![24usize]) }, &[&a]).unwrap();
    assert_eq!(t.dev.dispatches, before, "a view dispatches nothing");
    assert_eq!(t.read(&b).unwrap(), xs, "a view of a view reads its base's bytes");
    // grads through the chain: y = sum(b * w), so dx = w reshaped back
    let ws: Vec<f64> = seeded(24, 6).iter().map(|v| *v as f64).collect();
    let w = t.leaf("w", &[24], DType::F32, &ws, Life::Step, false).unwrap();
    let y = t.op(Op::Mul, &[&b, &w]).unwrap();
    t.backward(&y, Some(&vec![1.0; 24])).unwrap();
    let gx = t.read(&t.grad(&x).unwrap()).unwrap();
    let wr: Vec<f64> = ws.iter().map(|v| *v as f32 as f64).collect();
    assert_eq!(gx, wr, "dx through two views");
    t.end_step().unwrap();
    assert_eq!(t.dev.step.plan.top, 0, "the step block empties when every holder is gone");
    // on the device alone (the tape frees in its own order): a base freed before its view, the view still reads (the buffer
    // held), then freed with the view; a view freed before its base
    let d = &mut t.dev;
    for base_first in [true, false] {
        let x = d.alloc("x2", &[3, 4], DType::F32, Life::Step).unwrap();
        d.upload(&x, &xs[..12]).unwrap();
        let v = d.alloc("v2", &[12], DType::F32, Life::Step).unwrap();
        d.forward(&Op::Reshape { shape: Rc::from(vec![12usize]) }, &[&x], &v).unwrap();
        let xb = d.bufs[&x.id].0.buffer;
        assert_eq!(d.held.get(&xb), Some(&2), "two holders counted");
        let (first, last) = if base_first { (&x, &v) } else { (&v, &x) };
        d.free(first.id).unwrap();
        assert_eq!(d.held.get(&xb), None, "one holder left: no count");
        assert_eq!(d.download(last).unwrap(), xs[..12].to_vec(), "the last holder reads (base first {base_first})");
        d.free(last.id).unwrap();
        d.flush().unwrap();
        d.settle().unwrap();
        assert_eq!(d.step.plan.top, 0, "the step block empties with the last holder (base first {base_first})");
    }
    // a view of a buffer whose zero is owed (lazy zero): the zero is paid before the view takes the buffer
    let z = d.alloc("z", &[2, 3], DType::F32, Life::Step).unwrap();
    let vz = d.alloc("vz", &[6], DType::F32, Life::Step).unwrap();
    d.forward(&Op::Reshape { shape: Rc::from(vec![6usize]) }, &[&z], &vz).unwrap();
    assert_eq!(d.download(&vz).unwrap(), vec![0.0; 6], "an owed zero is paid before the view");
    d.free(z.id).unwrap();
    d.free(vz.id).unwrap();
    d.flush().unwrap();
    d.settle().unwrap();
    assert_eq!(d.step.plan.top, 0, "the step block empties after them all");
}

/// Pure unit test (runs without a Vulkan device): proves `drain_unique_handles` and `release_ref`
/// deduplicate live `reshape_view` aliases so teardown/rebind never double-frees a shared handle.
#[test]
fn devtape_alias_drop_dedup_and_release_ref_never_double_free() {
    use std::collections::{HashMap, HashSet};
    use ash::vk::{self, Handle};
    use super::{drain_unique_handles, release_ref};
    use crate::core::BufId;

    // 1. Multi-hop reshape_view aliases (base + view + view-of-view) + persistent alias + unique buf
    let mut bufs: HashMap<BufId, (vk::Buffer, Life)> = HashMap::new();
    let mut held: HashMap<vk::Buffer, usize> = HashMap::new();
    let shared_step = vk::Buffer::from_raw(0x10);
    let shared_persist = vk::Buffer::from_raw(0x20);
    let unique_step = vk::Buffer::from_raw(0x30);

    // Three tensor IDs aliasing shared_step (base -> view1 -> view2)
    bufs.insert(100, (shared_step, Life::Step));
    bufs.insert(101, (shared_step, Life::Step));
    bufs.insert(102, (shared_step, Life::Step));
    held.insert(shared_step, 3);

    // Two tensor IDs aliasing shared_persist
    bufs.insert(200, (shared_persist, Life::Persistent));
    bufs.insert(201, (shared_persist, Life::Persistent));
    held.insert(shared_persist, 2);

    // One unaliased buffer
    bufs.insert(300, (unique_step, Life::Step));

    // Pre-mark an already-freed deferred handle to ensure cross-collection dedup holds too
    let already_deferred = vk::Buffer::from_raw(0x40);
    bufs.insert(400, (already_deferred, Life::Step));
    let mut freed: HashSet<vk::Buffer> = HashSet::from([already_deferred]);

    let drained = drain_unique_handles(&mut bufs, &mut held, &mut freed, |b| *b);
    assert!(bufs.is_empty(), "all bufs entries drained");
    assert!(held.is_empty(), "held map cleared on drop");
    assert_eq!(drained.len(), 3, "each unique live underlying handle freed exactly once");

    let mut seen = HashSet::new();
    for (handle, _) in &drained {
        assert!(seen.insert(*handle), "duplicate free detected for {handle:?}");
    }
    assert!(seen.contains(&shared_step));
    assert!(seen.contains(&shared_persist));
    assert!(seen.contains(&unique_step));
    assert!(!seen.contains(&already_deferred), "already-freed deferred handle skipped");

    // 2. release_ref tracks 3 -> 2 -> 1 -> free, and handles view rebind without premature free
    let mut refs: HashMap<u64, usize> = HashMap::new();
    refs.insert(0xAA, 3);
    assert!(!release_ref(&mut refs, &0xAA), "3 -> 2 holders: must not free");
    assert_eq!(refs.get(&0xAA), Some(&2));
    assert!(!release_ref(&mut refs, &0xAA), "2 -> 1 holder: removes entry, must not free");
    assert_eq!(refs.get(&0xAA), None);
    assert!(release_ref(&mut refs, &0xAA), "last holder: must free exactly once");

    // Unaliased single holder frees immediately
    assert!(release_ref(&mut refs, &0xBB), "unaliased buffer frees on first release");
}

/// Pure unit test (runs without a Vulkan device): proves `validate_pending_buffers` accepts live
/// handles and fails closed with exact shader/dispatch/binding/handle details on freed or null handles.
#[test]
fn devtape_submit_guard_rejects_freed_or_null_vk_buffer() {
    use std::collections::HashSet;
    use ash::vk::{self, Handle};
    use super::{validate_pending_buffers, Pending, Shader};

    let b_live0 = vk::Buffer::from_raw(0x1010);
    let b_live1 = vk::Buffer::from_raw(0x2020);
    let b_freed = vk::Buffer::from_raw(0x3030);
    let live: HashSet<vk::Buffer> = HashSet::from([b_live0, b_live1]);

    let ok_list = vec![
        Pending {
            s: Shader::Mm,
            bufs: vec![(b_live0, 0, vk::WHOLE_SIZE), (b_live1, 0, vk::WHOLE_SIZE), (b_live0, 0, vk::WHOLE_SIZE)],
            push: vec![],
            g: [1, 1, 1],
        },
    ];
    validate_pending_buffers(&ok_list, |b| live.contains(&b)).expect("all live handles must pass");

    let stale_list = vec![
        Pending {
            s: Shader::Mm,
            bufs: vec![(b_live0, 0, vk::WHOLE_SIZE), (b_live1, 0, vk::WHOLE_SIZE), (b_live0, 0, vk::WHOLE_SIZE)],
            push: vec![],
            g: [1, 1, 1],
        },
        Pending {
            s: Shader::Elt,
            bufs: vec![
                (b_live0, 0, vk::WHOLE_SIZE),
                (b_live1, 0, vk::WHOLE_SIZE),
                (b_freed, 0, vk::WHOLE_SIZE),
                (b_live0, 0, vk::WHOLE_SIZE),
            ],
            push: vec![],
            g: [1, 1, 1],
        },
    ];
    let msg = validate_pending_buffers(&stale_list, |b| live.contains(&b))
        .unwrap_err()
        .to_string();
    assert!(msg.contains("dispatch 1/2"), "expected dispatch index in error: {msg}");
    assert!(msg.contains("Elt"), "expected shader name in error: {msg}");
    assert!(msg.contains("binding 2/4"), "expected binding index in error: {msg}");
    assert!(msg.contains("3030"), "expected stale buffer handle in error: {msg}");

    let null_list = vec![Pending {
        s: Shader::Rows,
        bufs: vec![(vk::Buffer::null(), 0, vk::WHOLE_SIZE)],
        push: vec![],
        g: [1, 1, 1],
    }];
    let null_msg = validate_pending_buffers(&null_list, |_| true)
        .unwrap_err()
        .to_string();
    assert!(null_msg.contains("Rows") && null_msg.contains("binding 0/1"), "null handle must fail closed: {null_msg}");
}

/// Pure unit test (runs without a Vulkan device): proves `ensure_settled_empty` refuses freeing
/// deferred buffers whenever `pending` or `inflight` is still non-empty.
#[test]
fn devtape_settle_invariant_refuses_unflushed_pending_or_inflight() {
    use super::ensure_settled_empty;
    ensure_settled_empty(0, 0).expect("empty pending + inflight must pass");
    let e_p = ensure_settled_empty(3, 0).unwrap_err().to_string();
    assert!(e_p.contains("pending=3") && e_p.contains("inflight=0"), "{e_p}");
    let e_i = ensure_settled_empty(0, 2).unwrap_err().to_string();
    assert!(e_i.contains("pending=0") && e_i.contains("inflight=2"), "{e_i}");
}

/// Pure unit test (runs without a Vulkan device): verifies F16 buffer sizing is strictly half of F32,
/// and `mm_f16` / `mm_f16_dp` compiled cleanly to valid SPIR-V with expected push/binding layout.
#[test]
fn devtape_mm_f16_words_and_spirv_ready() {
    use super::{check_vk_download_dtype, label, words_n, Shader};
    use crate::core::Tensor;
    assert_eq!(words_n(1024, DType::F32), 1024);
    assert_eq!(words_n(1024, DType::F16), 512);
    assert_eq!(words_n(1024, DType::U8), 256);
    assert_eq!(words_n(1, DType::F16), 1);

    // HIGH-2: VkDevice::download must fail closed on non-F32 tensors (F16/U8/BF16)
    let mk = |dtype| Tensor { id: 1, shape: vec![4, 4], dtype };
    check_vk_download_dtype(&mk(DType::F32)).expect("F32 download must succeed");
    assert!(check_vk_download_dtype(&mk(DType::F16)).is_err(), "F16 download must fail closed");
    assert!(check_vk_download_dtype(&mk(DType::U8)).is_err(), "U8 download must fail closed");
    assert!(check_vk_download_dtype(&mk(DType::BF16)).is_err(), "BF16 download must fail closed");

    for dp in [false, true] {
        let (name, spv, bindings, push_bytes) = Shader::MmF16.spec(dp);
        assert_eq!(name, "mm_f16");
        assert_eq!(bindings, 3);
        assert_eq!(push_bytes, 16);
        assert!(spv.len() >= 20 && spv.len() % 4 == 0, "mm_f16 dp={dp} SPIR-V must be non-empty");
        let magic = u32::from_le_bytes([spv[0], spv[1], spv[2], spv[3]]);
        assert_eq!(magic, 0x0723_0203, "mm_f16 dp={dp} invalid SPIR-V magic");
    }
    let push: Vec<u8> = [1u32, 1536, 6144, 0].iter().flat_map(|w| w.to_le_bytes()).collect();
    assert_eq!(label(Shader::MmF16, &push, [192, 1, 1]), "mm_f16 1x1536x6144 m0 grid 192");

    // GroupedMatmul dW expert-chunk dispatch accounting matches GROUPED_DW_EXPERT_CHUNK
    let gm = Op::GroupedMatmul { ids: Rc::from(vec![0u32]), tw: false };
    assert_eq!(owed_dispatches(&gm, &[vec![4, 8], vec![2, 8, 8]], &[true, true]), (1, 4));
    assert_eq!(owed_dispatches(&gm, &[vec![4, 8], vec![5, 8, 8]], &[true, true]), (1, 5));
    assert_eq!(owed_dispatches(&gm, &[vec![4, 8], vec![13, 8, 8]], &[true, true]), (1, 7));
    assert_eq!(owed_dispatches(&gm, &[vec![4, 8], vec![13, 8, 8]], &[true, false]), (1, 2));
    assert_eq!(owed_dispatches(&gm, &[vec![4, 8], vec![13, 8, 8]], &[false, true]), (1, 5));
}

/// Vulkan regression test for the `Device::flush(&mut self)` shadow bug: proves that calling
/// `<VkDevice as Device>::flush(&mut dev)` flushes recorded dispatches (never a silent no-op),
/// and that `VkDevice::settle()` / `recorded_one()` (`chunk = 0` at 64 dispatches and `chunk = 4`
/// across mid-step `settle()`) never frees deferred `vk::Buffer`s while still referenced in `pending`.
#[test]
#[ignore = "SKIPPED (not run): opens a Vulkan device; run with -- --include-ignored where one is present"]
fn devtape_device_flush_and_settle_flush_pending_before_freeing_deferred() {
    let Some(mut dev) = VkDevice::for_test("devtape_device_flush_and_settle", 1 << 22, 1 << 24) else { return };
    dev.record = true;
    dev.chunk = 0;

    // 1. `<VkDevice as Device>::flush(&mut dev)` MUST submit pending dispatches and drain inflight.
    let table = dev.alloc("tbl", &[4, 8], DType::F32, Life::Persistent).unwrap();
    let table_vals: Vec<f64> = (0..32).map(|i| i as f64 + 1.0).collect();
    dev.upload(&table, &table_vals).unwrap();
    let out0 = dev.alloc("out0", &[2, 8], DType::F32, Life::Step).unwrap();
    dev.forward(&Op::GetRows { ids: Rc::from(vec![1u32, 3]) }, &[&table], &out0).unwrap();
    assert_eq!(dev.pending.borrow().len(), 1, "recorded GetRows must sit in pending");
    assert!(!dev.deferred.is_empty(), "GetRows temp ids buffer must sit in deferred while pending");
    <VkDevice as Device>::flush(&mut dev).unwrap();
    assert!(dev.pending.borrow().is_empty(), "Device::flush must empty pending on VkDevice");
    assert!(dev.inflight.borrow().is_empty(), "Device::flush must drain inflight on VkDevice");

    // 2. Exceed the 64-dispatch `chunk = 0` settle boundary with temp-buffer ops (`GetRows` + `Add`):
    //    previously `settle()` called no-op `Device::flush`, destroying deferred `w` buffers while
    //    `pending` kept growing past 64 and later crashed/failed `validate_pending_buffers`!
    let mut cur = out0;
    for i in 0..80usize {
        let next = dev.alloc(&format!("r_{i}"), &[2, 8], DType::F32, Life::Step).unwrap();
        dev.forward(&Op::GetRows { ids: Rc::from(vec![0u32, 2]) }, &[&table], &next).unwrap();
        let sum = dev.alloc(&format!("s_{i}"), &[2, 8], DType::F32, Life::Step).unwrap();
        dev.forward(&Op::Add, &[&cur, &next], &sum).unwrap();
        dev.free(cur.id).unwrap();
        dev.free(next.id).unwrap();
        cur = sum;
    }
    dev.settle().unwrap();
    assert!(dev.pending.borrow().is_empty());
    assert!(dev.inflight.borrow().is_empty());
    assert!(dev.deferred.is_empty());

    // Verify exact numeric result: row 0 = (table[1] + 80 * table[0]), row 1 = (table[3] + 80 * table[2])
    let got = dev.download(&cur).unwrap();
    for j in 0..8 {
        let want0 = table_vals[8 + j] + 80.0 * table_vals[j];
        let want1 = table_vals[24 + j] + 80.0 * table_vals[16 + j];
        assert!((got[j] - want0).abs() < 1e-3, "row0[{j}]: got {} want {want0}", got[j]);
        assert!((got[8 + j] - want1).abs() < 1e-3, "row1[{j}]: got {} want {want1}", got[8 + j]);
    }
    dev.free(cur.id).unwrap();
    dev.settle().unwrap();
}

/// Vulkan regression test: dropping a `VkDevice` while live `reshape_view` aliases exist
/// (e.g. after an early step `Err`) must cleanly deduplicate and never panic with "buffer used after free".
#[test]
#[ignore = "SKIPPED (not run): opens a Vulkan device; run with -- --include-ignored where one is present"]
fn devtape_drop_with_live_reshape_views_does_not_double_free() {
    let Some(mut dev) = VkDevice::for_test("devtape_drop_with_live_reshape_views", 1 << 22, 1 << 24) else { return };
    dev.record = true;
    let x = dev.alloc("x", &[4, 6], DType::F32, Life::Step).unwrap();
    let v1 = dev.alloc("v1", &[2, 12], DType::F32, Life::Step).unwrap();
    let v2 = dev.alloc("v2", &[24], DType::F32, Life::Step).unwrap();
    dev.forward(&Op::Reshape { shape: Rc::from(vec![2usize, 12]) }, &[&x], &v1).unwrap();
    dev.forward(&Op::Reshape { shape: Rc::from(vec![24usize]) }, &[&v1], &v2).unwrap();
    // Rebind v2 onto x (re-aliasing an already-aliased target) and in-place self-reshape x -> x
    dev.forward(&Op::Reshape { shape: Rc::from(vec![24usize]) }, &[&x], &v2).unwrap();
    dev.forward(&Op::Reshape { shape: Rc::from(vec![4usize, 6]) }, &[&x], &x).unwrap();
    // Drop `dev` directly with x, v1, v2 all still live in `dev.bufs` (simulates early Err unwind)
    drop(dev);
}

/// E3's L3: the backward that reads its forward's kept lse and output (DELTA) and the one that recomputes the stats (STATS,
/// attn_keep off) are one sum: values and every grad bit for bit, at T 1, a tile seam and past a block; and the cache is empty
/// after each step (an entry goes with its backward, or with its output where no backward came).
#[test]
#[ignore = "SKIPPED (not run): opens a Vulkan device; run with -- --include-ignored where one is present"]
fn devtape_attention_kept_stats_read_as_recomputed() {
    let Some(dev) = VkDevice::for_test("devtape_attention_kept_stats_read_as_recomputed", 1 << 24, 1 << 26) else { return };
    let d = 8usize.max(dev.attn_maxd().min(32));
    let mut t = Tape::new(dev);
    for (h, tt) in [(2usize, 1usize), (3, 33), (1, 70)] {
        let shapes = vec![vec![h, tt, d]; 3];
        let data: Vec<Vec<f64>> = (0..3).map(|i| seeded(h * tt * d, 90 + i).iter().map(|v| *v as f64 * 2.0).collect()).collect();
        let op = Op::Attention { scale: (d as f64).powf(-0.5) };
        t.dev.attn_keep = true;
        let kept = walk(&mut t, &op, &shapes, &data).unwrap();
        assert!(t.dev.attn_cache.is_empty() && t.dev.attn_out.is_empty(), "an entry outlived its step");
        t.dev.attn_keep = false;
        let again = walk(&mut t, &op, &shapes, &data).unwrap();
        assert_eq!(kept, again, "[{h}, {tt}, {d}]: the kept stats and the recomputed part");
        // a forward with no backward: its entry goes with its output at the step's end
        t.dev.attn_keep = true;
        let ins: Vec<Tensor> = (0..3).map(|i| t.leaf(&format!("f{i}"), &shapes[i], DType::F32, &data[i], Life::Step, false).unwrap()).collect();
        let _y = t.op(op.clone(), &[&ins[0], &ins[1], &ins[2]]).unwrap();
        assert_eq!(t.dev.attn_cache.len(), 1);
        t.end_step().unwrap();
        assert!(t.dev.attn_cache.is_empty() && t.dev.attn_out.is_empty(), "a forward's entry outlived its output");
    }
}
/// A test device names its lifts (red on regression): for_test opens with DeviceLifts::ALL_ON, never reading the process's env, so
/// an ambient INCUBATOR_LIFT_* can neither turn a test's kernel off nor fail its open.
#[test]
fn for_test_names_its_lifts_and_never_reads_the_env() {
    let src = include_str!("devtape.rs");
    let at = src.find("pub fn for_test(").expect("for_test");
    let body = &src[at..at + src[at..].find("\n    }\n").expect("its end")];
    assert!(body.contains("open_with(") && body.contains("DeviceLifts::ALL_ON"), "{body}");
    assert!(!body.contains("VkDevice::open(") && !body.contains("lift::on"), "{body}");
}

#[test]
#[ignore = "SKIPPED (not run): opens a Vulkan device; run with -- --include-ignored where one is present"]
fn devtape_gpt_oss_ops_match_cpu() {
    let Some(dev) = VkDevice::for_test("devtape_gpt_oss_ops_match_cpu", 1 << 24, 1 << 24) else { return };
    let mut vt = Tape::new(dev);
    let mut ct = Tape::new(CpuDevice::<f32>::new());
    let sf64 = |n, s, sc: f64| seeded(n, s).into_iter().map(|v| v as f64 * sc).collect::<Vec<f64>>();

    // 1. ClampSwiGlu (both inside and past clamp edges)
    let g_in: Vec<f64> = (0..128).map(|i| -9.0 + (i as f64) * 0.15).collect();
    let u_in: Vec<f64> = (0..128).map(|i| -8.5 + (i as f64) * 0.14).collect();
    let seed = sf64(128, 701, 1.0);
    let op = Op::ClampSwiGlu { gate_max: 7.0, up_lim: 7.0, alpha: 1.702 };
    let cg = ct.leaf("cg", &[4, 32], DType::F32, &g_in, Life::Step, true).unwrap();
    let cu = ct.leaf("cu", &[4, 32], DType::F32, &u_in, Life::Step, true).unwrap();
    let cy = ct.op(op.clone(), &[&cg, &cu]).unwrap();
    ct.backward(&cy, Some(&seed)).unwrap();
    let vg = vt.leaf("vg", &[4, 32], DType::F32, &g_in, Life::Step, true).unwrap();
    let vu = vt.leaf("vu", &[4, 32], DType::F32, &u_in, Life::Step, true).unwrap();
    let vy = vt.op(op, &[&vg, &vu]).unwrap();
    vt.backward(&vy, Some(&seed)).unwrap();
    for (tag, a, b) in [
        ("clamp_swiglu fwd", ct.read(&cy).unwrap(), vt.read(&vy).unwrap()),
        ("clamp_swiglu dg", ct.read(&ct.grad(&cg).unwrap()).unwrap(), vt.read(&vt.grad(&vg).unwrap()).unwrap()),
        ("clamp_swiglu du", ct.read(&ct.grad(&cu).unwrap()).unwrap(), vt.read(&vt.grad(&vu).unwrap()).unwrap()),
    ] {
        let max_d = a.iter().zip(&b).map(|(x, y)| (x - y).abs()).fold(0.0f64, f64::max);
        assert!(max_d < 1e-4, "{tag}: max |d| = {max_d}");
    }
    ct.end_step().unwrap();
    vt.end_step().unwrap();

    // 2. RopeTable (fwd + dx)
    let rx = sf64(5 * 4 * 64, 702, 1.0);
    let rcs = sf64(5 * 64, 703, 1.0);
    let rseed = sf64(5 * 4 * 64, 704, 1.0);
    let cx = ct.leaf("rx", &[5, 4, 64], DType::F32, &rx, Life::Step, true).unwrap();
    let ccs = ct.input("rcs", &[5, 64], DType::F32, &rcs).unwrap();
    let cy = ct.op(Op::RopeTable, &[&cx, &ccs]).unwrap();
    ct.backward(&cy, Some(&rseed)).unwrap();
    let vx = vt.leaf("rx", &[5, 4, 64], DType::F32, &rx, Life::Step, true).unwrap();
    let vcs = vt.input("rcs", &[5, 64], DType::F32, &rcs).unwrap();
    let vy = vt.op(Op::RopeTable, &[&vx, &vcs]).unwrap();
    vt.backward(&vy, Some(&rseed)).unwrap();
    for (tag, a, b) in [
        ("rope_table fwd", ct.read(&cy).unwrap(), vt.read(&vy).unwrap()),
        ("rope_table dx", ct.read(&ct.grad(&cx).unwrap()).unwrap(), vt.read(&vt.grad(&vx).unwrap()).unwrap()),
    ] {
        let max_d = a.iter().zip(&b).map(|(x, y)| (x - y).abs()).fold(0.0f64, f64::max);
        assert!(max_d < 1e-5, "{tag}: max |d| = {max_d}");
    }
    ct.end_step().unwrap();
    vt.end_step().unwrap();

    // 3. SoftmaxSink with per-head sink (rph = 6) AND per-row sink (rph = 1) — fwd + dx + ds!
    let sx = sf64(4 * 6 * 6, 705, 2.0);
    let sinks: Vec<f64> = vec![-1.5, 0.4, 2.2, -0.3];
    let sseed = sf64(4 * 6 * 6, 706, 1.0);
    let csx = ct.leaf("sx", &[4, 6, 6], DType::F32, &sx, Life::Step, true).unwrap();
    let csk = ct.leaf("sk", &[4], DType::F32, &sinks, Life::Step, true).unwrap();
    let cy = ct.op(Op::SoftmaxSink, &[&csx, &csk]).unwrap();
    ct.backward(&cy, Some(&sseed)).unwrap();
    let vsx = vt.leaf("sx", &[4, 6, 6], DType::F32, &sx, Life::Step, true).unwrap();
    let vsk = vt.leaf("sk", &[4], DType::F32, &sinks, Life::Step, true).unwrap();
    let vy = vt.op(Op::SoftmaxSink, &[&vsx, &vsk]).unwrap();
    vt.backward(&vy, Some(&sseed)).unwrap();
    for (tag, a, b) in [
        ("softmax_sink fwd", ct.read(&cy).unwrap(), vt.read(&vy).unwrap()),
        ("softmax_sink dx", ct.read(&ct.grad(&csx).unwrap()).unwrap(), vt.read(&vt.grad(&vsx).unwrap()).unwrap()),
        ("softmax_sink ds (per-head)", ct.read(&ct.grad(&csk).unwrap()).unwrap(), vt.read(&vt.grad(&vsk).unwrap()).unwrap()),
    ] {
        let max_d = a.iter().zip(&b).map(|(x, y)| (x - y).abs()).fold(0.0f64, f64::max);
        assert!(max_d < 1e-5, "{tag}: max |d| = {max_d}");
    }
    ct.end_step().unwrap();
    vt.end_step().unwrap();

    // 3b. SoftmaxSink with per-row sink (rph = 1, Inkling-2 attention layout) + all-masked (-inf) row
    let mut sx_r = sf64(24 * 6, 711, 2.0);
    for j in 0..6 {
        sx_r[j] = f64::NEG_INFINITY;
    }
    let mut sinks_r = sf64(24, 712, 1.5);
    sinks_r[0] = f64::NEG_INFINITY;
    let sseed_r = sf64(24 * 6, 713, 1.0);
    let csxr = ct.leaf("sxr", &[24, 6], DType::F32, &sx_r, Life::Step, true).unwrap();
    let cskr = ct.leaf("skr", &[24], DType::F32, &sinks_r, Life::Step, true).unwrap();
    let cyr = ct.op(Op::SoftmaxSink, &[&csxr, &cskr]).unwrap();
    ct.backward(&cyr, Some(&sseed_r)).unwrap();
    let vsxr = vt.leaf("sxr", &[24, 6], DType::F32, &sx_r, Life::Step, true).unwrap();
    let vskr = vt.leaf("skr", &[24], DType::F32, &sinks_r, Life::Step, true).unwrap();
    let vyr = vt.op(Op::SoftmaxSink, &[&vsxr, &vskr]).unwrap();
    vt.backward(&vyr, Some(&sseed_r)).unwrap();
    for (tag, a, b) in [
        ("softmax_sink rph=1 fwd", ct.read(&cyr).unwrap(), vt.read(&vyr).unwrap()),
        ("softmax_sink rph=1 dx", ct.read(&ct.grad(&csxr).unwrap()).unwrap(), vt.read(&vt.grad(&vsxr).unwrap()).unwrap()),
        ("softmax_sink rph=1 ds", ct.read(&ct.grad(&cskr).unwrap()).unwrap(), vt.read(&vt.grad(&vskr).unwrap()).unwrap()),
    ] {
        let max_d = a.iter().zip(&b).map(|(x, y)| (x - y).abs()).fold(0.0f64, f64::max);
        assert!(max_d < 1e-5, "{tag}: max |d| = {max_d}");
    }
    ct.end_step().unwrap();
    vt.end_step().unwrap();

    // 3c. Large-table GetRows backward via CSR index (O(T) instead of O(V*T) — Inkling rel_bias layout)
    let (gr_v, gr_t, gr_d) = (8192usize, 4096usize, 2usize);
    let gr_tbl = sf64(gr_v * gr_d, 721, 1.0);
    let gr_ids: Vec<u32> = (0..gr_t).map(|k| ((k * 37 + 11) % gr_v) as u32).collect();
    let gr_seed = sf64(gr_t * gr_d, 722, 1.0);
    let cgt = ct.leaf("grt", &[gr_v, gr_d], DType::F32, &gr_tbl, Life::Step, true).unwrap();
    let cgy = ct.op(Op::GetRows { ids: ids(&gr_ids) }, &[&cgt]).unwrap();
    ct.backward(&cgy, Some(&gr_seed)).unwrap();
    let vgt = vt.leaf("grt", &[gr_v, gr_d], DType::F32, &gr_tbl, Life::Step, true).unwrap();
    let vgy = vt.op(Op::GetRows { ids: ids(&gr_ids) }, &[&vgt]).unwrap();
    vt.backward(&vgy, Some(&gr_seed)).unwrap();
    let cg_dx = ct.read(&ct.grad(&cgt).unwrap()).unwrap();
    let vg_dx = vt.read(&vt.grad(&vgt).unwrap()).unwrap();
    let max_gr = cg_dx.iter().zip(&vg_dx).map(|(x, y)| (x - y).abs()).fold(0.0f64, f64::max);
    assert!(max_gr < 1e-5, "get_rows CSR backward max |d| = {max_gr}");
    ct.end_step().unwrap();
    vt.end_step().unwrap();

    // 4. GroupedMatmulMxfp4 on persistent U8 packed blocks (fwd + dx)
    let (e, n, k, r) = (4usize, 70usize, 64usize, 25usize);
    let mut blocks = vec![0u8; e * n * (k / 32) * crate::inkling2::dequant::MXFP4_BLOCK_BYTES];
    for (i, b) in blocks.iter_mut().enumerate() {
        *b = if i % 17 == 0 { 126 } else { ((i * 53 + 7) & 0xff) as u8 };
    }
    let eids: Vec<u32> = (0..r as u32).map(|i| (i * 3 + 1) % e as u32).collect();
    let mx = sf64(r * k, 707, 1.0);
    let mseed = sf64(r * n, 708, 1.0);
    let mop = Op::GroupedMatmulMxfp4 { ids: ids(&eids), e, n, k };
    let cmx = ct.leaf("mx", &[r, k], DType::F32, &mx, Life::Step, true).unwrap();
    let cmw = ct.leaf_bytes("mw", &blocks, Life::Persistent).unwrap();
    let cmy = ct.op(mop.clone(), &[&cmx, &cmw]).unwrap();
    ct.backward(&cmy, Some(&mseed)).unwrap();
    let vmx = vt.leaf("mx", &[r, k], DType::F32, &mx, Life::Step, true).unwrap();
    let vmw = vt.leaf_bytes("mw", &blocks, Life::Persistent).unwrap();
    let vmy = vt.op(mop, &[&vmx, &vmw]).unwrap();
    vt.backward(&vmy, Some(&mseed)).unwrap();
    for (tag, a, b) in [
        ("mxfp4 fwd", ct.read(&cmy).unwrap(), vt.read(&vmy).unwrap()),
        ("mxfp4 dx", ct.read(&ct.grad(&cmx).unwrap()).unwrap(), vt.read(&vt.grad(&vmx).unwrap()).unwrap()),
    ] {
        let max_d = a.iter().zip(&b).map(|(x, y)| (x - y).abs()).fold(0.0f64, f64::max);
        assert!(max_d < 1e-4, "{tag}: max |d| = {max_d}");
    }
    ct.end_step().unwrap();
    vt.end_step().unwrap();
}

#[test]
fn grouped_dw_expert_chunks_covers_exact_range_and_handles_edges() {
    assert_eq!(super::grouped_dw_expert_chunks(0, 4), Vec::<(usize, usize)>::new());
    assert_eq!(super::grouped_dw_expert_chunks(3, 4), vec![(0, 3)]);
    assert_eq!(super::grouped_dw_expert_chunks(4, 4), vec![(0, 4)]);
    assert_eq!(super::grouped_dw_expert_chunks(13, 4), vec![(0, 4), (4, 4), (8, 4), (12, 1)]);
    assert_eq!(super::grouped_dw_expert_chunks(48, 4).len(), 12);
    let mut covered = Vec::new();
    for (off, cnt) in super::grouped_dw_expert_chunks(48, 4) {
        assert!((1..=4).contains(&cnt));
        covered.extend(off..off + cnt);
    }
    assert_eq!(covered, (0..48).collect::<Vec<_>>());
    // chunk == 0 clamps safely to 1 (no infinite loop)
    assert_eq!(super::grouped_dw_expert_chunks(2, 0), vec![(0, 1), (1, 1)]);
}

