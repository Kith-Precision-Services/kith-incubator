// SPDX-License-Identifier: Apache-2.0

//! E3's L3 on the device (Op::Attention by tiles, Nano's form), microbenchmark first: the op alone at its heads (12 x 128), forward and
//! every input's grad, the tiles against the composed ops (Bmm, Scale, Mask, SoftmaxSink, Bmm) on the same device and against
//! the CPU tape in f32 where the CPU can hold [H, T, T]; each timed (the median of 5 after 1 unread) and its step's footprint read.
//! NANO_ATTN_T names the T (comma-separated; 1,17,35,91,256,512,1008,2048 by default, to 256 unoptimised); the CPU reads up to
//! NANO_ATTN_CPU_T (512; 91 unoptimised).

use super::tests::rel;
use super::VkDevice;
use crate::core::{DType, Life, MaskKind, Op, Tape, Tensor};
use crate::cpu::CpuDevice;
use crate::vk::util::seeded;

/// The attention's output and every input's grad on `tape`, by tiles or composed; and the seconds from the first op to the
/// device's flush after the backward (the inputs uploaded before, the reads after).
fn attend<D: crate::core::Device + 'static>(
    tape: &mut Tape<D>,
    tiles: bool,
    shape: &[usize],
    data: &[Vec<f64>],
    seed: &[f64],
    flush: &dyn Fn(&mut Tape<D>) -> crate::core::Result<()>,
    read: bool,
) -> crate::core::Result<(f64, Vec<Vec<f64>>)> {
    let scale = (shape[2] as f64).powf(-0.5);
    let ins: Vec<Tensor> = (0..3).map(|i| tape.leaf(&format!("in{i}"), shape, DType::F32, &data[i], Life::Step, true)).collect::<crate::core::Result<_>>()?;
    flush(tape)?;
    let t0 = std::time::Instant::now();
    let y = if tiles {
        tape.op(Op::Attention { scale }, &[&ins[0], &ins[1], &ins[2]])?
    } else {
        let s = tape.op(Op::Bmm { ta: false, tb: true }, &[&ins[0], &ins[1]])?;
        let s = tape.op(Op::Scale(scale), &[&s])?;
        let s = tape.op(Op::Mask { kind: MaskKind::Causal { offset: 0 } }, &[&s])?;
        let p = tape.op(Op::SoftmaxSink, &[&s])?;
        tape.op(Op::Bmm { ta: false, tb: false }, &[&p, &ins[2]])?
    };
    tape.backward(&y, Some(seed))?;
    flush(tape)?;
    let secs = t0.elapsed().as_secs_f64();
    let mut out = Vec::new();
    if read {
        out.push(tape.read(&y)?);
        for x in &ins {
            out.push(tape.read(&tape.grad(x).expect("a grad for every input"))?);
        }
    }
    tape.end_step()?;
    Ok((secs, out))
}

/// cosine of a against b, and the largest |a - b|
fn cos_max(a: &[f64], b: &[f64]) -> (f64, f64) {
    let (mut d, mut na, mut nb, mut mx) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
    for (x, y) in a.iter().zip(b) {
        d += x * y;
        na += x * x;
        nb += y * y;
        mx = mx.max((x - y).abs());
    }
    let c = if na == 0.0 && nb == 0.0 { 1.0 } else { d / (na.sqrt() * nb.sqrt()).max(1e-300) };
    (c, mx)
}

/// The bar of the coopmat route (E3's L3 on L4, bf16 operands): each of y, dq, dk, dv at cosine >= this against f32
pub(crate) const CM_COS_BAR: f64 = 0.9995;

/// Where the reference is all zeros (dq, dk of a one-key row), the coopmat route's grad is read by max-abs: at most this
pub(crate) const CM_ZERO_ABS: f64 = 1e-4;

fn sci(r: &[f64]) -> String {
    r.iter().map(|v| format!("{v:.1e}")).collect::<Vec<_>>().join("/")
}

fn attn_ts() -> Vec<usize> {
    std::env::var("NANO_ATTN_T").ok().map(|v| v.split(',').filter_map(|x| x.trim().parse().ok()).collect()).unwrap_or(if cfg!(debug_assertions) { vec![1, 17, 35, 91, 256] } else { vec![1, 17, 35, 91, 256, 512, 1008, 2048] })
}

#[test]
#[ignore = "SKIPPED (not run): opens a Vulkan device; run with -- --include-ignored where one is present"]
fn l3_attention_tiles_hold_and_microbench_its_heads() {
    // an unoptimised build (the device slate's own `cargo test`) reads the shorter list: the CPU's [H, T, T] at T 512 is a minute there
    let cpu_t: usize = std::env::var("NANO_ATTN_CPU_T").ok().and_then(|v| v.parse().ok()).unwrap_or(if cfg!(debug_assertions) { 91 } else { 512 });
    let Some(mut dev) = VkDevice::for_test("l3_attention_tiles_hold_and_microbench_its_heads", 1 << 26, 3_500_000_000) else { return };
    dev.record = true;
    let maxd = dev.attn_maxd();
    let name = dev.name().to_string();
    let cm = dev.attn_cm_on(128);
    let (h, d) = (12usize, if cm { 128 } else { 128usize.min(maxd) });
    println!("l3 route: {}", if cm { "bf16 cooperative matrices (L4 on)" } else { "f32 tiles" });
    println!("l3 on {name}: heads {h} x {d} (the tiles' widest head here {maxd})");
    let mut tape = Tape::new(dev);
    let flush = |t: &mut Tape<VkDevice>| -> crate::core::Result<()> {
        t.dev.flush()?;
        t.dev.settle()
    };
    let none = |_: &mut Tape<CpuDevice<f32>>| -> crate::core::Result<()> { Ok(()) };
    let mut red = Vec::new();
    for t in attn_ts() {
        let shape = [h, t, d];
        let n = h * t * d;
        // q, k at the size its rows reach (scores of a few units), v and the seed at one
        let data: Vec<Vec<f64>> = (0..3).map(|i| seeded(n, 300 + i as u64 + t as u64).iter().map(|v| *v as f64 * if i < 2 { 2.0 } else { 1.0 }).collect()).collect();
        let seed: Vec<f64> = seeded(n, 77 + t as u64).iter().map(|v| *v as f64).collect();
        let mut line = format!("l3 T {t:5}:");
        let mut reads = Vec::new();
        for tiles in [true, false] {
            let mut walls = Vec::new();
            let mut got = None;
            tape.dev.step_high_water_reset();
            for rep in 0..6 {
                match attend(&mut tape, tiles, &shape, &data, &seed, &flush, rep == 0) {
                    Ok((s, o)) => {
                        if rep == 0 {
                            got = Some(o);
                        } else {
                            walls.push(s * 1e3);
                        }
                    }
                    Err(e) => {
                        let _ = tape.end_step();
                        let _ = tape.dev.settle();
                        line += &format!(" {} OWED ({})", if tiles { "tiles" } else { "composed" }, e.to_string().chars().take(120).collect::<String>());
                        break;
                    }
                }
            }
            let (hw, _) = tape.dev.step_high_water();
            if walls.is_empty() {
                continue;
            }
            walls.sort_by(|a, b| a.total_cmp(b));
            line += &format!(" {} {:.3} ms (step high water {:.1} MB)", if tiles { "tiles" } else { "composed" }, walls[walls.len() / 2], hw as f64 / 1e6);
            reads.push((tiles, got.unwrap()));
        }
        // the tiles held to the composed ops on the device, and to the CPU tape where it can hold [H, T, T]
        if let (Some((true, a)), Some((false, b))) = (reads.first(), reads.get(1)) {
            if cm {
                // bf16 operands against the composed f32: cosine and max-abs, each of y, dq, dk, dv
                let cr: Vec<(f64, f64)> = a.iter().zip(b).map(|(x, y)| cos_max(x, y)).collect();
                line += &format!(" · cm vs composed f32 y/q/k/v cos {} max-abs {}", cr.iter().map(|c| format!("{:.6}", c.0)).collect::<Vec<_>>().join("/"), sci(&cr.iter().map(|c| c.1).collect::<Vec<_>>()));
                // a reference of all zeros (a one-key row's dq and dk) has no cosine: read by its max-abs instead
                let zero: Vec<bool> = b.iter().map(|v| v.iter().all(|x| *x == 0.0)).collect();
                if cr.iter().zip(&zero).any(|(c, z)| if *z { !(c.1 <= CM_ZERO_ABS) } else { !(c.0 >= CM_COS_BAR) }) {
                    red.push(format!("T {t}: cm vs composed cos {cr:?} under {CM_COS_BAR}"));
                }
            } else {
                let r: Vec<f64> = a.iter().zip(b).map(|(x, y)| rel(x, y)).collect();
                line += &format!(" · tiles vs composed y/q/k/v {}", sci(&r));
                if r.iter().any(|v| !(*v <= 1e-5)) {
                    red.push(format!("T {t}: tiles vs composed {r:?} over 1e-5"));
                }
            }
        }
        if t <= cpu_t && !cm {
            if let Some((true, a)) = reads.first() {
                let mut ct = Tape::new(CpuDevice::<f32>::new());
                let (_, c) = attend(&mut ct, true, &shape, &data, &seed, &none, true).unwrap();
                let r: Vec<f64> = a.iter().zip(&c).map(|(x, y)| rel(x, y)).collect();
                line += &format!(" · tiles vs CPU f32 {}", sci(&r));
                if r.iter().any(|v| !(*v <= 1e-5)) {
                    red.push(format!("T {t}: tiles vs CPU f32 {r:?} over 1e-5"));
                }
            }
        }
        println!("{line}");
    }
    assert!(red.is_empty(), "l3 on {name}:\n{}", red.join("\n"));
}

/// microbenchmark's inner kernels: each of the tiles' four dispatches (fwd, stats, dq, dkv) on the device's clock at its heads, beside
/// the composed forward's two Bmm on mm.comp's route at the same shapes (NANO_ATTN_T as above).
#[test]
#[ignore = "SKIPPED (not run): opens a Vulkan device; run with -- --include-ignored where one is present"]
fn l3_attention_tile_kernels_on_the_clock() {
    use super::{attn_grid, attn_push, Shader};
    use crate::vk::mm::time_ms;
    use crate::vk::timestamp::GpuTimer;
    let Some(mut dev) = VkDevice::for_test("l3_attention_tile_kernels_on_the_clock", 1 << 30, 1 << 20) else { return };
    let timer = match GpuTimer::new(dev.gpu) {
        Ok(t) => t,
        Err(e) => {
            println!("SKIPPED: no GPU timer ({e})");
            return;
        }
    };
    let (h, d) = (12usize, 128usize.min(dev.attn_maxd()));
    dev.kernel(Shader::AttnTile).unwrap();
    dev.kernel(Shader::AttnTileBwd).unwrap();
    let cm = dev.attn_cm_on(d);
    if cm {
        dev.kernel(Shader::AttnCm).unwrap();
        dev.kernel(Shader::AttnCmBwd).unwrap();
    }
    dev.kernel(Shader::Mm).unwrap();
    let tmax = attn_ts().into_iter().max().unwrap();
    let n = h * tmax * d;
    let buf = |dev: &mut VkDevice, name: &str, n: usize| dev.persist.alloc(name, (n as u64) * 4, crate::core::Life::Persistent).unwrap();
    let bs: Vec<_> = ["q", "k", "v", "do", "o", "dq", "dk", "dv"].iter().map(|s| buf(&mut dev, s, n)).collect();
    let st = buf(&mut dev, "st", 2 * h * tmax);
    let s = buf(&mut dev, "s", h * tmax * tmax.min(2048));
    let vals: Vec<u8> = seeded(n, 9).iter().flat_map(|v| v.to_le_bytes()).collect();
    for b in &bs[..4] {
        dev.persist.write_bytes(b, &vals);
    }
    let k = &dev.kernels;
    for t in attn_ts() {
        let g = attn_grid(h, t);
        let scale = (d as f64).powf(-0.5);
        let ms = |kern: Shader, bufs: &[&crate::vk::arena::DeviceBuffer], mode: u32| time_ms(&k[&kern], bufs, &attn_push(h, t, d, mode, scale), g, &timer, 2, 7).unwrap();
        let fwd = ms(Shader::AttnTile, &[&bs[0], &bs[1], &bs[2], &bs[3], &bs[4], &st], 0);
        let stats = ms(Shader::AttnTile, &[&bs[0], &bs[1], &bs[2], &bs[3], &bs[4], &st], 1);
        let dq = ms(Shader::AttnTileBwd, &[&bs[0], &bs[1], &bs[2], &bs[3], &st, &bs[5], &bs[6]], 2);
        let dkv = ms(Shader::AttnTileBwd, &[&bs[0], &bs[1], &bs[2], &bs[3], &st, &bs[6], &bs[7]], 3);
        // the composed forward's two Bmm at these shapes (q k^T and p v; the scale, mask and softmax beside them not timed here)
        let d1 = crate::vk::mm::Dims { m: t as u32, n: t as u32, k: d as u32, batches: h as u32, ta: false, tb: true };
        let d2 = crate::vk::mm::Dims { m: t as u32, n: d as u32, k: t as u32, batches: h as u32, ta: false, tb: false };
        let mm1 = time_ms(&k[&Shader::Mm], &[&bs[0], &bs[1], &s], &d1.push(), d1.groups(), &timer, 2, 7).unwrap();
        let mm2 = time_ms(&k[&Shader::Mm], &[&s, &bs[2], &bs[4]], &d2.push(), d2.groups(), &timer, 2, 7).unwrap();
        let delta = ms(Shader::AttnTile, &[&bs[0], &bs[1], &bs[2], &bs[3], &bs[4], &st], 4);
        println!(
            "l3 kernels T {t:5}: f32 tiles fwd {fwd:.4} · stats {stats:.4} · delta {delta:.4} · dq {dq:.4} · dkv {dkv:.4} ms (fwd + delta + dq + dkv {:.4}) · the composed forward's two Bmm {:.4} ms",
            fwd + delta + dq + dkv,
            mm1 + mm2
        );
        if cm {
            let cf = ms(Shader::AttnCm, &[&bs[0], &bs[1], &bs[2], &bs[3], &bs[4], &st], 0);
            let cq = ms(Shader::AttnCmBwd, &[&bs[0], &bs[1], &bs[2], &bs[3], &st, &bs[5], &bs[6]], 2);
            let ckv = ms(Shader::AttnCmBwd, &[&bs[0], &bs[1], &bs[2], &bs[3], &st, &bs[6], &bs[7]], 3);
            println!("l3 kernels T {t:5}: cm fwd {cf:.4} · dq {cq:.4} · dkv {ckv:.4} ms (fwd + delta + dq + dkv {:.4})", cf + delta + cq + ckv);
        }
    }
    for b in bs.into_iter().chain([st, s]) {
        dev.persist.free(b).unwrap();
    }
}
