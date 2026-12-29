// SPDX-License-Identifier: Apache-2.0

//! Our matmul on Vulkan (shaders/mm.comp): the tape's Matmul and Bmm in all four transposes, f32, held to the CPU
//! reference on every shape.
//!
//! Buffers come from vk::arena (the residency rule: VRAM where the device maps it, a unified-memory APU's heap 1 and a discrete GPU's BAR), never
//! a host-visible staging buffer, so a timing reads the kernel on device memory.

use super::arena::DeviceArena;
use super::device::{Gpu, VkRes};
use super::pipeline::{Kernel, KernelSpec};
use super::timestamp::GpuTimer;
use crate::core::Life;

/// The 8x8 and 4x8 tiles (a lane's 64 or 32 outputs, 128-wide tiles) offered to the plan: INCUBATOR_VK_MM_BIG=1, off until the
/// discrete GPU's clock reads them faster than the 4x4
pub fn big_tiles() -> bool {
    std::env::var("INCUBATOR_VK_MM_BIG").as_deref() == Ok("1")
}

/// One matmul's shape: C[batches][m, n] = op(A)[m, k] . op(B)[k, n].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Dims {
    pub m: u32,
    pub n: u32,
    pub k: u32,
    pub batches: u32,
    pub ta: bool,
    pub tb: bool,
}

impl Dims {
    /// mm.comp's push, the whole K in one pass (ks 0)
    pub fn push(&self) -> Vec<u8> {
        self.push_split(0)
    }

    /// mm.comp's push with K parted into slices of `ks` (E2's split-K; 0 the whole K): C is then [slices][batches][M, N]
    pub fn push_split(&self, ks: u32) -> Vec<u8> {
        [self.m, self.n, self.k, self.batches, self.ta as u32, self.tb as u32, ks].iter().flat_map(|w| w.to_le_bytes()).collect()
    }

    /// 64 x 64 tiles of C: x over N, y over M, z the batch
    pub fn groups(&self) -> [u32; 3] {
        [self.n.div_ceil(64), self.m.div_ceil(64), self.batches]
    }

    /// K's slices of `ks` (1 for ks 0)
    pub fn slices(&self, ks: u32) -> u32 {
        if ks == 0 {
            1
        } else {
            self.k.div_ceil(ks)
        }
    }

    /// The split grid: z = batches x slices
    pub fn groups_split(&self, ks: u32) -> [u32; 3] {
        [self.n.div_ceil(64), self.m.div_ceil(64), self.batches * self.slices(ks)]
    }

    /// 16 TM x 16 TN tiles of C (mm.comp's spec constants)
    pub fn groups_tile(&self, tm: u32, tn: u32, ks: u32) -> [u32; 3] {
        [self.n.div_ceil(16 * tn), self.m.div_ceil(16 * tm), self.batches * self.slices(ks)]
    }

    /// The tile a grid takes (item 4): the largest of 8x8, 4x8 (INCUBATOR_VK_MM_BIG=1 until the clock rules them), 4x4, 2x4, 2x2 (rows x columns a lane; the floor `min`, 2x2 by default)
    /// whose grid reaches `want` workgroups, else the floor. Every tile sums each output k ascending, so the choice moves no bit.
    pub fn tile_for(&self, want: u32, min: (u32, u32)) -> (u32, u32) {
        let order = [(8u32, 8u32), (4, 8), (4, 4), (2, 4), (2, 2), (1, 2), (1, 1)];
        let floor = order.iter().position(|&t| t == min).unwrap_or(4);
        let top = if big_tiles() { 0 } else { 2 };
        for &(tm, tn) in &order[top..=floor] {
            let g = self.groups_tile(tm, tn, 0);
            if g[0] * g[1] * g[2] >= want {
                return (tm, tn);
            }
        }
        order[floor]
    }

    /// E2's split for a grid that leaves the device's compute units idle: a slice width `ks` (a multiple of 64, at least 256 of K
    /// a slice) so the grid reaches `want` workgroups, or 0 (no split) where the grid already does or K is too short to part.
    pub fn split_for(&self, want: u32) -> u32 {
        let tiles = self.n.div_ceil(64) * self.m.div_ceil(64) * self.batches;
        if tiles >= want || self.k < 512 {
            return 0;
        }
        let slices = want.div_ceil(tiles).min(self.k / 256).max(1);
        if slices <= 1 {
            return 0;
        }
        self.k.div_ceil(slices).div_ceil(64) * 64
    }

    pub fn flops(&self) -> f64 {
        2.0 * self.m as f64 * self.n as f64 * self.k as f64 * self.batches as f64
    }
}

pub struct Mm<'g> {
    pub kernel: Kernel<'g>,
    /// acc.comp: mode 2 sums split-K's slabs (E2)
    pub acc: Kernel<'g>,
    pub tile: (u32, u32),
}

fn words(spv: &[u8]) -> Vec<u32> {
    spv.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
}

fn f32_bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

impl<'g> Mm<'g> {
    pub fn new(gpu: &'g Gpu) -> VkRes<Self> {
        Self::with_tile(gpu, 4, 4)
    }

    /// mm.comp at a TM x TN lane tile (item 4; 4 x 4 is `new`)
    pub fn with_tile(gpu: &'g Gpu, tm: u32, tn: u32) -> VkRes<Self> {
        use super::pipeline::SpecValue;
        let spec = KernelSpec {
            name: "mm".into(),
            spirv: words(super::spv::MM),
            entry: "main".into(),
            bindings: 3,
            push_size: 28,
            spec: vec![(0, SpecValue::U32(tm)), (1, SpecValue::U32(tn))],
            required_subgroup: 0,
            full_subgroups: false,
        };
        let acc = KernelSpec {
            name: "acc".into(),
            spirv: words(super::spv::ACC),
            entry: "main".into(),
            bindings: 2,
            push_size: 12,
            spec: vec![],
            required_subgroup: 0,
            full_subgroups: false,
        };
        Ok(Mm { kernel: Kernel::new(gpu, &spec)?, acc: Kernel::new(gpu, &acc)?, tile: (tm, tn) })
    }

    /// C through split-K (E2): K parted into slices of `ks`, each slice's partial into a slab, the slabs summed in slice order
    /// (acc.comp mode 2). `ks` 0 is `matmul`.
    pub fn matmul_split(&self, gpu: &Gpu, a: &[f32], b: &[f32], d: Dims, ks: u32) -> VkRes<Vec<f32>> {
        if ks == 0 {
            return self.matmul(gpu, a, b, d);
        }
        let n_out = (d.batches * d.m * d.n) as usize;
        let slices = d.slices(ks) as usize;
        let need = ((a.len() + b.len() + n_out * (slices + 1)) * 4 + 4 * 4096) as u64;
        let mut arena = DeviceArena::new(gpu, "mm-split", need.max(1 << 16))?;
        let (ba, bb) = (arena.upload("a", &f32_bytes(a))?, arena.upload("b", &f32_bytes(b))?);
        let slab = arena.alloc("slab", (n_out * slices * 4) as u64, Life::Step)?;
        let bc = arena.alloc("c", (n_out * 4) as u64, Life::Step)?;
        arena.write_bytes(&bc, &vec![0xFFu8; n_out * 4]);
        self.kernel.dispatch(&[&ba, &bb, &slab], &d.push_split(ks), d.groups_tile(self.tile.0, self.tile.1, ks))?;
        let push: Vec<u8> = [2u32, n_out as u32, slices as u32].iter().flat_map(|w| w.to_le_bytes()).collect();
        self.acc.dispatch(&[&slab, &bc], &push, [(n_out as u32).div_ceil(64), 1, 1])?;
        let out = arena.read_f32(&bc, n_out);
        for x in [ba, bb, slab, bc] {
            arena.free(x)?;
        }
        Ok(out)
    }

    /// C for host operands, through an arena of its own (a test's door; the tape will hold its buffers in its own arena).
    pub fn matmul(&self, gpu: &Gpu, a: &[f32], b: &[f32], d: Dims) -> VkRes<Vec<f32>> {
        let n_out = (d.batches * d.m * d.n) as usize;
        let need = ((a.len() + b.len() + n_out) * 4 + 3 * 4096) as u64;
        let mut arena = DeviceArena::new(gpu, "mm", need.max(1 << 16))?;
        let (ba, bb) = (arena.upload("a", &f32_bytes(a))?, arena.upload("b", &f32_bytes(b))?);
        let bc = arena.alloc("c", (n_out * 4) as u64, Life::Step)?;
        arena.write_bytes(&bc, &vec![0xFFu8; n_out * 4]); // NaN-filled: an unwritten output reads as a miss
        self.kernel.dispatch(&[&ba, &bb, &bc], &d.push(), d.groups_tile(self.tile.0, self.tile.1, 0))?;
        let out = arena.read_f32(&bc, n_out);
        for x in [ba, bb, bc] {
            arena.free(x)?;
        }
        Ok(out)
    }
}



/// The milliseconds one dispatch reads on the device's clock, the median of `reps` after `warm` unread ones.
pub fn time_ms(kernel: &Kernel, bufs: &[&super::arena::DeviceBuffer], push: &[u8], groups: [u32; 3], timer: &GpuTimer, warm: usize, reps: usize) -> VkRes<f64> {
    for _ in 0..warm {
        kernel.dispatch(bufs, push, groups)?;
    }
    let mut t = Vec::with_capacity(reps);
    for _ in 0..reps {
        t.push(kernel.dispatch_timed(bufs, push, groups, timer)?);
    }
    t.sort_by(|a, b| a.total_cmp(b));
    Ok(t[reps / 2])
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::Op;
    use crate::cpu::kernels;
    use crate::vk::util::seeded;
    use crate::vk::test_device;
    use crate::vk::timestamp::GpuTimer;

    /// max |a - b| over the reference's largest value; the bar is the crate's for a K-term f32 sum: 2 K u (u = 2^-24), floor 1e-6
    fn read(ours: &[f32], want: &[f32], k: u32) -> (f64, f64) {
        let scale = want.iter().fold(1e-6f64, |m, v| m.max(v.abs() as f64));
        let d = ours.iter().zip(want).fold(0.0f64, |m, (x, y)| if x.is_nan() { f64::INFINITY } else { m.max((*x as f64 - *y as f64).abs()) });
        (d / scale, (2.0 * k as f64 * (1.0 / 16_777_216.0)).max(1e-6))
    }


    #[test]
    fn tile_for_shrinks_a_small_ms_tile_to_the_floor() {
        let fwd = |m: u32, n: u32| Dims { m, n, k: 1536, batches: 1, ta: false, tb: true };
        assert_eq!(fwd(512, 4608).tile_for(128, (2, 2)), (4, 4), "a full grid keeps the big tile");
        assert_eq!(fwd(64, 4608).tile_for(128, (2, 2)), (2, 4), "72 tiles at 4x4 -> 144 at 2x4");
        assert_eq!(fwd(64, 1536).tile_for(128, (2, 2)), (2, 2), "24 -> 48 -> 96: the floor");
        assert_eq!(fwd(64, 1536).tile_for(128, (1, 1)), (1, 2), "a lower floor goes on: 192 at 1x2");
        assert_eq!(fwd(64, 1536).tile_for(128, (4, 4)), (4, 4), "floor 4x4: the tile as it always was");
        assert_eq!(fwd(64, 1536).groups_tile(2, 2, 0), [48, 2, 1]);
    }

    #[test]
    fn split_for_reaches_the_grid_and_never_parts_a_full_one() {
        // its dX at T 64: [64,4608] . [4608,1536] fills 24 tiles; 128 wanted -> 6 slices of 768
        let dx = Dims { m: 64, n: 1536, k: 4608, batches: 1, ta: false, tb: false };
        assert_eq!(dx.split_for(128), 768);
        assert_eq!(dx.slices(768), 6);
        assert_eq!(dx.groups_split(768), [24, 1, 6]);
        // a grid already full, a K too short, and the split off (want 0) take no split
        assert_eq!(Dims { m: 512, n: 1536, k: 4608, batches: 1, ta: false, tb: false }.split_for(128), 0);
        assert_eq!(Dims { m: 64, n: 1536, k: 300, batches: 1, ta: false, tb: false }.split_for(128), 0);
        assert_eq!(dx.split_for(0), 0);
        // never more slices than K / 256, each a multiple of 64
        let short = Dims { m: 8, n: 64, k: 1024, batches: 1, ta: false, tb: false };
        assert_eq!(short.split_for(128), 256);
        assert_eq!(short.slices(256), 4);
        assert_eq!(dx.push_split(768).len(), 28);
        assert_eq!(dx.push().len(), 28);
    }

    #[test]
    #[ignore = "SKIPPED (not run): opens a Vulkan device; run with -- --include-ignored where one is present"]
    fn mm_split_k_holds_the_cpu_reference_on_every_transpose_and_its_dx() {
        let Some(vk) = test_device("mm_split_k_holds_the_cpu_reference_on_every_transpose_and_its_dx") else { return };
        let mm = Mm::new(&vk.gpu).unwrap();
        let mut cases: Vec<(&str, Dims, u32)> = Vec::new();
        for (ta, tb) in [(false, false), (false, true), (true, false), (true, true)] {
            cases.push(("ragged", Dims { m: 65, n: 130, k: 1000, batches: 1, ta, tb }, 320));
            cases.push(("batched", Dims { m: 33, n: 17, k: 777, batches: 3, ta, tb }, 256));
            // green's awkward shapes: M 1 and N 1, K neither a slice's nor a slab's multiple (the last slice 257 of 320, and
            // a K of 513 whose last slice is 1), as split_for plans them
            for d in [Dims { m: 1, n: 1, k: 4097, batches: 1, ta, tb }, Dims { m: 1, n: 1536, k: 4097, batches: 1, ta, tb }, Dims { m: 130, n: 1, k: 513, batches: 1, ta, tb }] {
                let ks = d.split_for(256);
                assert!(ks > 0, "{d:?}: split_for plans no split");
                cases.push(("awkward", d, ks));
            }
            cases.push(("last-slice-1", Dims { m: 1, n: 3, k: 513, batches: 2, ta, tb }, 256));
        }
        for t in [37u32, 64, 128] {
            for (name, out, inn) in [("qkv", 4608u32, 1536u32), ("o", 1536, 1536), ("down", 1536, 4096), ("gate", 4096, 1536)] {
                let d = Dims { m: t, n: inn, k: out, batches: 1, ta: false, tb: false }; // dX = g . W
                let ks = d.split_for(128);
                if ks > 0 {
                    cases.push((name, d, ks));
                }
            }
        }
        for (name, d, ks) in cases {
            let (ra, ca) = if d.ta { (d.k, d.m) } else { (d.m, d.k) };
            let (rb, cb) = if d.tb { (d.n, d.k) } else { (d.k, d.n) };
            let a = seeded((d.batches * ra * ca) as usize, 61 + d.m as u64);
            let b = seeded((d.batches * rb * cb) as usize, 67 + d.n as u64);
            let split = mm.matmul_split(&vk.gpu, &a, &b, d, ks).unwrap();
            let op = if d.batches == 1 { Op::Matmul { ta: d.ta, tb: d.tb } } else { Op::Bmm { ta: d.ta, tb: d.tb } };
            let (sa, sb, so): (Vec<usize>, Vec<usize>, Vec<usize>) = if d.batches == 1 {
                (vec![ra as usize, ca as usize], vec![rb as usize, cb as usize], vec![d.m as usize, d.n as usize])
            } else {
                let bt = d.batches as usize;
                (vec![bt, ra as usize, ca as usize], vec![bt, rb as usize, cb as usize], vec![bt, d.m as usize, d.n as usize])
            };
            let want = kernels::forward::<f32>(&op, &[(&a, &sa), (&b, &sb)], &so, None);
            let (r, bar) = read(&split, &want, d.k);
            println!("mm split-K {name} {d:?} ks {ks} ({} slices): vs cpu {r:e} (bar {bar:e})", d.slices(ks));
            assert!(r <= bar, "split-K {name} {d:?} ks {ks}: rel {r:e} over {bar:e}");
        }
    }

    /// Every tile sums each output k ascending, so every tile reads bit for bit as mm.comp's 4 x 4, on every transpose, ragged
    /// seams, batches and its widths at small T, and split-K's slabs too
    #[test]
    #[ignore = "SKIPPED (not run): opens a Vulkan device; run with -- --include-ignored where one is present"]
    fn mm_every_tile_is_the_4x4_bit_for_bit() {
        let Some(vk) = test_device("mm_every_tile_is_the_4x4_bit_for_bit") else { return };
        let base = Mm::new(&vk.gpu).unwrap();
        let tiles: Vec<Mm> = [(8, 8), (4, 8), (8, 4), (2, 4), (2, 2), (1, 2), (1, 1), (4, 2)].iter().map(|&(a, b)| Mm::with_tile(&vk.gpu, a, b).unwrap()).collect();
        let mut cases = Vec::new();
        for (ta, tb) in [(false, false), (false, true), (true, false), (true, true)] {
            cases.push(Dims { m: 65, n: 130, k: 47, batches: 1, ta, tb });
            cases.push(Dims { m: 33, n: 17, k: 64, batches: 3, ta, tb });
            // green's awkward shapes: one output, M 1, N 1, a K of 1 and of 17, and a long K split (the 4x4's split read too)
            cases.push(Dims { m: 1, n: 1, k: 1, batches: 1, ta, tb });
            cases.push(Dims { m: 1, n: 130, k: 17, batches: 1, ta, tb });
            cases.push(Dims { m: 65, n: 1, k: 4097, batches: 1, ta, tb });
        }
        for t in [37u32, 64] {
            cases.push(Dims { m: t, n: 4608, k: 1536, batches: 1, ta: false, tb: true });
            cases.push(Dims { m: t, n: 1536, k: 4096, batches: 1, ta: false, tb: true });
            cases.push(Dims { m: t, n: 1536, k: 4608, batches: 1, ta: false, tb: false });
        }
        let mut n = 0;
        for d in cases {
            let (ra, ca) = if d.ta { (d.k, d.m) } else { (d.m, d.k) };
            let (rb, cb) = if d.tb { (d.n, d.k) } else { (d.k, d.n) };
            let a = seeded((d.batches * ra * ca) as usize, 71 + d.m as u64);
            let b = seeded((d.batches * rb * cb) as usize, 73 + d.n as u64);
            let want = base.matmul(&vk.gpu, &a, &b, d).unwrap();
            let ks = d.split_for(128);
            let want_split = if ks > 0 { Some(base.matmul_split(&vk.gpu, &a, &b, d, ks).unwrap()) } else { None };
            for t in &tiles {
                let got = t.matmul(&vk.gpu, &a, &b, d).unwrap();
                let bad = got.iter().zip(&want).filter(|(x, y)| x.to_bits() != y.to_bits()).count();
                assert_eq!(bad, 0, "tile {:?} {d:?}: {bad} of {} part from the 4x4", t.tile, want.len());
                if let Some(ws) = &want_split {
                    let gs = t.matmul_split(&vk.gpu, &a, &b, d, ks).unwrap();
                    let bad = gs.iter().zip(ws).filter(|(x, y)| x.to_bits() != y.to_bits()).count();
                    assert_eq!(bad, 0, "tile {:?} {d:?} ks {ks}: {bad} part from the 4x4's split", t.tile);
                }
                n += 1;
            }
        }
        println!("mm tiles: {n} (tile, shape) pairs bit for bit as the 4x4");
    }

    /// microbenchmark for item 4's tiles: its forward and dX at T 32..256 on the device's clock at each tile
    #[test]
    #[ignore = "SKIPPED (not run): opens a Vulkan device; run with -- --include-ignored where one is present"]
    fn mm_tile_microbench_its_shapes() {
        let Some(vk) = test_device("mm_tile_microbench_its_shapes") else { return };
        let Ok(timer) = GpuTimer::new(&vk.gpu) else {
            println!("SKIPPED: no GPU timer");
            return;
        };
        let tiles: Vec<Mm> = [(8, 8), (4, 8), (4, 4), (2, 4), (2, 2), (1, 2)].iter().map(|&(a, b)| Mm::with_tile(&vk.gpu, a, b).unwrap()).collect();
        let mut arena = DeviceArena::new(&vk.gpu, "mm-tile-bench", 1 << 29).unwrap();
        let a = arena.alloc("a", 2048 * 4608 * 4, Life::Step).unwrap();
        let b = arena.alloc("b", 4608 * 4096 * 4, Life::Step).unwrap();
        let c = arena.alloc("c", 2048 * 4608 * 4, Life::Step).unwrap();
        for t in [32u32, 64, 128, 256, 512, 1024, 2048] {
            for (name, d) in [
                ("fwd qkv ", Dims { m: t, n: 4608, k: 1536, batches: 1, ta: false, tb: true }),
                ("fwd o   ", Dims { m: t, n: 1536, k: 1536, batches: 1, ta: false, tb: true }),
                ("fwd gate", Dims { m: t, n: 4096, k: 1536, batches: 1, ta: false, tb: true }),
                ("fwd down", Dims { m: t, n: 1536, k: 4096, batches: 1, ta: false, tb: true }),
                ("dX qkv  ", Dims { m: t, n: 1536, k: 4608, batches: 1, ta: false, tb: false }),
                ("dX gate ", Dims { m: t, n: 1536, k: 4096, batches: 1, ta: false, tb: false }),
            ] {
                let mut line = format!("microbench tile T {t:4} {name}");
                for m in &tiles {
                    let g = d.groups_tile(m.tile.0, m.tile.1, 0);
                    let ms = time_ms(&m.kernel, &[&a, &b, &c], &d.push(), g, &timer, 3, 9).unwrap();
                    line += &format!(" | {}x{} {:.4} ms {:.1} TF/s", m.tile.0, m.tile.1, ms, d.flops() / (ms * 1e-3) / 1e12);
                }
                println!("{line}");
            }
        }
        for x in [a, b, c] {
            arena.free(x).unwrap();
        }
    }

    /// microbenchmark for E2: its backward dX at T 32..256 (and its forward beside it) on the device's clock, whole K against split-K
    #[test]
    #[ignore = "SKIPPED (not run): opens a Vulkan device; run with -- --include-ignored where one is present"]
    fn mm_split_k_microbench_its_dx() {
        let Some(vk) = test_device("mm_split_k_microbench_its_dx") else { return };
        let timer = match GpuTimer::new(&vk.gpu) {
            Ok(t) => t,
            Err(e) => {
                println!("SKIPPED: no GPU timer ({e})");
                return;
            }
        };
        let mm = Mm::new(&vk.gpu).unwrap();
        let mut arena = DeviceArena::new(&vk.gpu, "mm-split-bench", 1 << 29).unwrap();
        let a = arena.alloc("a", 2048 * 4608 * 4, Life::Step).unwrap();
        let b = arena.alloc("b", 4608 * 4096 * 4, Life::Step).unwrap();
        let slab = arena.alloc("slab", 16 * 256 * 4608 * 4, Life::Step).unwrap();
        let c = arena.alloc("c", 2048 * 4608 * 4, Life::Step).unwrap();
        for want in [64u32, 128, 256] {
            for t in [32u32, 64, 128, 256] {
                for (name, out, inn) in [("qkv", 4608u32, 1536u32), ("o", 1536, 1536), ("gate", 4096, 1536), ("down", 1536, 4096)] {
                    let d = Dims { m: t, n: inn, k: out, batches: 1, ta: false, tb: false };
                    let whole = time_ms(&mm.kernel, &[&a, &b, &c], &d.push(), d.groups(), &timer, 3, 9).unwrap();
                    let ks = d.split_for(want);
                    if ks == 0 {
                        println!("microbench E2 want {want} T {t:4} dX {name:4} [{t},{out}].[{out},{inn}]: {whole:.4} ms whole (grid {:?}, no split)", d.groups());
                        continue;
                    }
                    let s = d.slices(ks);
                    let part = time_ms(&mm.kernel, &[&a, &b, &slab], &d.push_split(ks), d.groups_split(ks), &timer, 3, 9).unwrap();
                    let n_out = t * inn;
                    let push: Vec<u8> = [2u32, n_out, s].iter().flat_map(|w| w.to_le_bytes()).collect();
                    let sum = time_ms(&mm.acc, &[&slab, &c], &push, [n_out.div_ceil(64), 1, 1], &timer, 3, 9).unwrap();
                    println!(
                        "microbench E2 want {want} T {t:4} dX {name:4} [{t},{out}].[{out},{inn}]: {whole:.4} ms whole (grid {:?}), split {s} x {ks}: {part:.4} + sum {sum:.4} = {:.4} ms ({:.2}x)",
                        d.groups(),
                        part + sum,
                        whole / (part + sum)
                    );
                }
            }
        }
        for x in [a, b, slab, c] {
            arena.free(x).unwrap();
        }
    }
}
