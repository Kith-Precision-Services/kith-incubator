// SPDX-License-Identifier: Apache-2.0

//! The red team behind the device tape's proof.
//! Each test is an attack on devtape_tests.rs's proof: a place its shapes, data or counts could not tell a wrong map from the
//! right one. A test here that reads red names a hole the executor's owner heals; it is never weakened to green.
//!
//! ```text
//!   live grads ..... every routed op's backward called on the Device directly, its grads already holding values and its
//!                    output grad live everywhere (masked keys too): a `=` where the CPU adds, or a mask back that passes g
//!                    through, reads red here, where the tape walk (fresh zero grads, a seed zeroed where y is -inf) is blind
//!   one wanted ..... each two-input op with only its first, and only its second, input wanting a grad
//!   own dispatches . the dispatches of the op itself (forward 1, each wanted grad 2: kernel + acc), never the allocs' zeroing
//!   two consumers .. one tensor feeding several ops, and both sides of one op, through the tape
//!   seams .......... rows of 1 and past 64 lanes, T = 1, a batch of 1, M = N = K = 1, last row and last column ids, rank 1
//!   workgroups ..... an elementwise op past 65535 x 64 elements and a row op past 65535 rows (a 1-D dispatch's floor)
//!   steps .......... a param read across many steps over a dirtied step block; a long step on a small block
//!   the map ........ no host read or host write in forward / backward (the source, read)
//! ```

use std::rc::Rc;

use super::tests::{bar, cases, owed_dispatches, rel, walk};
use super::VkDevice;
use crate::core::{DType, Device, Life, MaskKind, Op, Tape, Tensor};
use crate::cpu::CpuDevice;
use crate::vk::util::seeded;

fn sv(n: usize, seed: u64, scale: f64) -> Vec<f64> {
    seeded(n, seed).iter().map(|v| *v as f64 * scale).collect()
}

fn ids(v: &[u32]) -> Rc<[u32]> {
    Rc::from(v.to_vec())
}

/// One op on a Device directly: inputs uploaded, forward, the output grad `g` uploaded whole, each wanted grad pre-filled with
/// `init`, backward. Returns (y, each wanted grad after, forward's dispatches, backward's dispatches) where `count` reads them.
#[allow(clippy::type_complexity)]
fn direct<D: Device>(
    dev: &mut D,
    count: fn(&D) -> u64,
    op: &Op,
    shapes: &[Vec<usize>],
    data: &[Vec<f64>],
    g: &[f64],
    init: &[Option<Vec<f64>>],
) -> crate::core::Result<(Vec<f64>, Vec<Option<Vec<f64>>>, u64, u64)> {
    let mut made: Vec<Tensor> = Vec::new();
    let ins: Vec<Tensor> = shapes
        .iter()
        .zip(data)
        .enumerate()
        .map(|(i, (s, d))| {
            let t = dev.alloc(&format!("red-in{i}"), s, DType::F32, Life::Step)?;
            dev.upload(&t, d)?;
            Ok(t)
        })
        .collect::<crate::core::Result<_>>()?;
    made.extend(ins.iter().cloned());
    let sh: Vec<&[usize]> = shapes.iter().map(|s| s.as_slice()).collect();
    let oshape = op.out_shape(&sh)?;
    let out = dev.alloc("red-out", &oshape, DType::F32, Life::Step)?;
    made.push(out.clone());
    let gout = dev.alloc("red-gout", &oshape, DType::F32, Life::Step)?;
    dev.upload(&gout, g)?;
    made.push(gout.clone());
    let mut gins: Vec<Option<Tensor>> = Vec::new();
    for (i, w) in init.iter().enumerate() {
        gins.push(match w {
            Some(v) => {
                let t = dev.alloc(&format!("red-gin{i}"), &shapes[i], DType::F32, Life::Step)?;
                dev.upload(&t, v)?;
                made.push(t.clone());
                Some(t)
            }
            None => None,
        });
    }
    let refs: Vec<&Tensor> = ins.iter().collect();
    let c0 = count(dev);
    let r = dev.forward(op, &refs, &out);
    let c1 = count(dev);
    let r = r.and_then(|_| {
        let grefs: Vec<Option<&Tensor>> = gins.iter().map(|g| g.as_ref()).collect();
        dev.backward(op, &refs, &gout, &grefs)
    });
    let c2 = count(dev);
    let res = r.and_then(|_| {
        let y = dev.download(&out)?;
        let gs = gins.iter().map(|g| g.as_ref().map(|t| dev.download(t)).transpose()).collect::<crate::core::Result<_>>()?;
        Ok((y, gs, c1 - c0, c2 - c1))
    });
    for t in made {
        dev.free(t.id)?;
    }
    res
}

/// each case's inputs as devtape_tests builds them (`tests::shaped`, the one definition)
fn case_data(i: usize, label: &str, op: &Op, shapes: &[Vec<usize>], scale: f64) -> Vec<Vec<f64>> {
    let mut data: Vec<Vec<f64>> = shapes.iter().enumerate().map(|(j, s)| sv(s.iter().product(), 31 + 7 * i as u64 + j as u64, scale)).collect();
    super::tests::shaped(label, op, &mut data);
    data
}

fn vk_count(d: &VkDevice) -> u64 {
    d.dispatches
}

fn cpu_count(_: &CpuDevice<f32>) -> u64 {
    0
}

/// every routed op against the CPU device with its grads live, for each want pattern; returns the reds
fn live_grads(vk: &mut VkDevice, wants: &[&[bool]], only_two: bool, check_counts: bool) -> (Vec<String>, Vec<String>) {
    let (mut lines, mut red) = (Vec::new(), Vec::new());
    for (i, (label, op, shapes, scale)) in cases().into_iter().enumerate() {
        if only_two && shapes.len() < 2 {
            continue;
        }
        let data = case_data(i, label, &op, &shapes, scale);
        let sh: Vec<&[usize]> = shapes.iter().map(|s| s.as_slice()).collect();
        let on: usize = op.out_shape(&sh).unwrap().iter().product();
        let g = sv(on, 101 + i as u64, 1.0);
        for want in wants {
            let init: Vec<Option<Vec<f64>>> = shapes
                .iter()
                .enumerate()
                .map(|(j, s)| want.get(j).copied().unwrap_or(true).then(|| sv(s.iter().product(), 211 + 13 * i as u64 + j as u64, 0.5)))
                .collect();
            let mut cpu = CpuDevice::<f32>::new();
            let (cy, cg, _, _) = direct(&mut cpu, cpu_count, &op, &shapes, &data, &g, &init).unwrap();
            let (vy, vg, fd, bd) = match direct(vk, vk_count, &op, &shapes, &data, &g, &init) {
                Ok(r) => r,
                Err(e) => {
                    red.push(format!("{label} ({}) want {want:?}: the device refused: {e}", op.name()));
                    continue;
                }
            };
            let b = bar(&op, &shapes);
            let touched = vk.touches.values.replace(0);
            if touched != 0 {
                red.push(format!("{label} ({}) want {want:?}: the map copied buffer values on the host {touched} times (HostTouches)", op.name()));
            }
            let ry = rel(&vy, &cy);
            let rg: Vec<f64> = vg.iter().zip(&cg).map(|(v, c)| match (v, c) { (Some(v), Some(c)) => rel(v, c), _ => 0.0 }).collect();
            let worst = rg.iter().copied().fold(ry, f64::max);
            let want_flags: Vec<bool> = init.iter().map(Option::is_some).collect();
            lines.push(format!("{label} ({}) want {want:?}: y {ry:e}, grads {rg:?} (bar {b:e}; dispatches fwd {fd} bwd {bd})", op.name()));
            if !(worst <= b) {
                red.push(format!("{label} ({}) {shapes:?} want {want:?}: y {ry:e}, grads {rg:?} over {b:e}", op.name()));
            }
            // a matmul's grad that E2 splits owes one dispatch more (the slab sum, its own kernel: devtape::mm_plan)
            let split_more: u64 = match &op {
                Op::Matmul { ta, tb } | Op::Bmm { ta, tb } if shapes.len() == 2 => (0..2)
                    .filter(|&j| init[j].is_some())
                    .filter(|&j| {
                        let (m, n, k, ta2, tb2) = super::mm_grad_dims(&shapes[0], &shapes[1], *ta, *tb, j);
                        let bt = if matches!(op, Op::Bmm { .. }) { shapes[0][0] } else { 1 };
                        // the routes in VkDevice::mm's order: skinny (one pass), thin (a slab sum when its K is split:
                        // devtape::thin_splits), else mm.comp's plan
                        let skinny = m <= 8 && bt == 1 && !ta2;
                        let thin = (2..=16).contains(&n) && k >= 256 && bt == 1 && !ta2;
                        let d = crate::vk::mm::Dims { m: m as u32, n: n as u32, k: k as u32, batches: bt as u32, ta: ta2, tb: tb2 };
                        if skinny {
                            false
                        } else if thin {
                            super::thin_splits(m, k) > 1
                        } else {
                            super::mm_plan(d, true).2 > 0
                        }
                    })
                    .count() as u64,
                _ => 0,
            };
            let (of, ob) = owed_dispatches(&op, &shapes, &want_flags);
            // a forward on the thin kernel with its K split owes its slab sum too (devtape::thin_splits); a reshape is a view of
            // its input's buffer (VkDevice::views): nothing dispatched, no buffer made, so no poison fill either
            let (of, fill) = match &op {
                Op::Matmul { ta: false, tb } if shapes.len() == 2 => {
                    let (m, k, _, n) = crate::core::op::mm_dims(&shapes[0], false, &shapes[1], *tb);
                    (of + u64::from(m > 8 && (2..=16).contains(&n) && k >= 256 && super::thin_splits(m, k) > 1), 1)
                }
                Op::Reshape { .. } if vk.views => (0, 0),
                _ => (of, 1),
            };
            // under INCUBATOR_VK_POISON=1 a forward's dropped owed zero is filled with NaN by a dispatch of its own (the poison
            // proves the kernel writes its whole output; the fill is the instrument's, owed beside the kernel's one)
            let of = of + fill * vk.poison as u64;
            let ob = ob + split_more;
            if check_counts && (fd != of || bd != ob) {
                red.push(format!("{label} ({}) want {want:?}: forward made {fd} dispatches ({of} owed), backward {bd} ({ob} owed, a slab sum a split grad)", op.name()));
            }
        }
    }
    (lines, red)
}

/// Attack 3 (and 1's mask): every backward ADDS into a grad that already holds values, with its output grad live everywhere.
#[test]
#[ignore = "SKIPPED (not run): opens a Vulkan device; run with -- --include-ignored where one is present"]
fn red_every_backward_adds_into_a_live_grad() {
    let Some(mut vk) = VkDevice::for_test("red_every_backward_adds_into_a_live_grad", 1 << 26, 1 << 28) else { return };
    let (lines, red) = live_grads(&mut vk, &[&[true, true]], false, false);
    for l in &lines {
        println!("red live grads: {l}");
    }
    assert!(red.is_empty(), "live grads:\n{}", red.join("\n"));
}

/// Attack 3: a two-input op with only one input wanting its grad (the map's `i` must be the input's, not the wanted one's).
#[test]
#[ignore = "SKIPPED (not run): opens a Vulkan device; run with -- --include-ignored where one is present"]
fn red_one_input_wanted_of_two() {
    let Some(mut vk) = VkDevice::for_test("red_one_input_wanted_of_two", 1 << 26, 1 << 28) else { return };
    let (lines, red) = live_grads(&mut vk, &[&[true, false], &[false, true]], true, false);
    for l in &lines {
        println!("red one wanted: {l}");
    }
    assert!(red.is_empty(), "one wanted:\n{}", red.join("\n"));
}

/// Attack 2: the dispatches the op itself made. devtape_tests counts across the whole walk, where every leaf's alloc zeroes
/// its buffer by a dispatch, so its "no dispatch" line can never fire; here the count is read around forward and backward alone.
#[test]
#[ignore = "SKIPPED (not run): opens a Vulkan device; run with -- --include-ignored where one is present"]
fn red_each_op_dispatches_its_own_kernels() {
    let Some(mut vk) = VkDevice::for_test("red_each_op_dispatches_its_own_kernels", 1 << 26, 1 << 28) else { return };
    let (lines, red) = live_grads(&mut vk, &[&[true, true]], false, true);
    for l in &lines {
        println!("red own dispatches: {l}");
    }
    assert!(red.is_empty(), "own dispatches:\n{}", red.join("\n"));
}

/// The words a host read or write of a tensor's values is made of: the map's forward and backward hold none of them.
const HOST_WORDS: [&str; 8] = ["download(", "read_f32", "read_bytes", "write_bytes", "self.upload(", "Device::upload", "cpu::", "kernels::"];

/// Every `fn <name>` body in `src` (the text from `fn` to its matching close brace), in source order.
fn fn_bodies<'s>(src: &'s str, name: &str) -> Vec<(usize, &'s str)> {
    let b = src.as_bytes();
    let pat = format!("fn {name}");
    let mut out = Vec::new();
    let mut from = 0;
    while let Some(i) = src[from..].find(&pat).map(|i| i + from) {
        from = i + pat.len();
        if !matches!(b.get(from), Some(b'(') | Some(b'<')) {
            continue;
        }
        let Some(open) = src[from..].find('{').map(|o| o + from) else { break };
        let mut depth = 0usize;
        for (j, &c) in b.iter().enumerate().skip(open) {
            match c {
                b'{' => depth += 1,
                b'}' => {
                    depth -= 1;
                    if depth == 0 {
                        out.push((i, &src[i..=j]));
                        break;
                    }
                }
                _ => {}
            }
        }
    }
    out
}

/// The names `text` calls as `self.name(` or a bare `name(` (never `x.name(` or `a::name(`: those are another's methods).
fn called(text: &str) -> Vec<&str> {
    let b = text.as_bytes();
    let mut out = Vec::new();
    for (p, _) in text.match_indices('(') {
        let mut s = p;
        while s > 0 && (b[s - 1].is_ascii_alphanumeric() || b[s - 1] == b'_') {
            s -= 1;
        }
        if s == p || b[s].is_ascii_digit() {
            continue;
        }
        let own = s == 0 || !matches!(b[s - 1], b'.' | b':') || text[..s].ends_with("self.");
        if own {
            out.push(&text[s..p]);
        }
    }
    out
}

/// Each host word reached from the map: the forward and backward's own text, then every helper of `src` they call, followed
/// to its end (a helper's helper too). A word found names the fn it stands in.
fn host_path(src: &str) -> Vec<String> {
    let lo = src.find("fn forward(&mut self, op: &Op").expect("the forward");
    let hi = src.find("fn mask_push(").expect("mask_push");
    let mut seen = std::collections::HashSet::new();
    let mut walk: Vec<(String, &str)> = vec![("forward/backward".to_string(), &src[lo..hi])];
    let mut found = Vec::new();
    while let Some((name, text)) = walk.pop() {
        for w in HOST_WORDS.iter().filter(|w| text.contains(*w)) {
            found.push(format!("{name}: {w}"));
        }
        for c in called(text) {
            if seen.insert(c.to_string()) {
                walk.extend(fn_bodies(src, c).into_iter().filter(|(at, _)| !(lo..hi).contains(at)).map(|(_, t)| (format!("fn {c}"), t)));
            }
        }
    }
    found
}

/// Attack 2: the map's forward and backward never read or write a tensor's values on the host (a dispatch count cannot see a
/// host value copied in beside an unrelated dispatch; the source can), nor does any helper they reach (`host_path` follows
/// each call to its end). The ids and permute words are op params, uploaded by temp_params (`self.step.upload`, not a host word).
#[test]
fn red_the_map_has_no_host_path() {
    let found = host_path(include_str!("devtape.rs"));
    assert!(found.is_empty(), "the map's forward/backward reach values on the host: {found:?}");
}

/// The guard bites a host read two helpers down from the map, and a bare helper's, and passes another object's own method.
#[test]
fn red_the_host_path_guard_follows_helpers() {
    let src = "fn forward(&mut self, op: &Op) { self.lean(1); grid(2); self.dev.download(3); }
fn mask_push() {}
fn lean(&mut self, n: usize) -> R { self.deep(n) }
fn deep(&mut self, n: usize) -> R { let v = self.download(&t); v }
fn grid<T>(n: usize) -> R { read_f32(n) }
fn unrelated() { self.upload(0) }
";
    let found = host_path(src);
    assert!(found.iter().any(|f| f == "fn deep: download("), "{found:?}");
    assert!(found.iter().any(|f| f == "fn grid: read_f32"), "{found:?}");
    assert!(found.iter().any(|f| f == "forward/backward: download("), "the map's own text is still read: {found:?}");
    assert!(!found.iter().any(|f| f.starts_with("fn unrelated")), "a fn the map never calls is not followed: {found:?}");
}

/// Attack 3: one tensor feeding several ops, and both sides of one op, through the tape (the grad adds, as the CPU's does).
#[test]
#[ignore = "SKIPPED (not run): opens a Vulkan device; run with -- --include-ignored where one is present"]
fn red_one_tensor_feeds_many() {
    let Some(vk) = VkDevice::for_test("red_one_tensor_feeds_many", 1 << 24, 1 << 26) else { return };
    fn run<D: Device + 'static>(t: &mut Tape<D>) -> crate::core::Result<Vec<Vec<f64>>> {
        let x = t.leaf("x", &[5, 70], DType::F32, &sv(350, 3, 1.0), Life::Step, true)?;
        let w = t.leaf("w", &[70], DType::F32, &sv(70, 4, 1.0), Life::Step, true)?;
        let b = t.leaf("b", &[5, 70], DType::F32, &sv(350, 5, 1.0), Life::Step, true)?;
        let y1 = t.op(Op::Mul, &[&x, &w])?;
        let y2 = t.op(Op::Add, &[&x, &b])?;
        let y3 = t.op(Op::Mul, &[&x, &x])?;
        let y4 = t.op(Op::Add, &[&x, &x])?;
        let y5 = t.op(Op::Silu, &[&x])?;
        let s = t.op(Op::Add, &[&y1, &y2])?;
        let s = t.op(Op::Add, &[&s, &y3])?;
        let s = t.op(Op::Add, &[&s, &y4])?;
        let s = t.op(Op::Add, &[&s, &y5])?;
        let xx = t.op(Op::Matmul { ta: false, tb: true }, &[&x, &x])?; // [5, 5], x on both sides
        let r = t.op(Op::Reshape { shape: Rc::from(vec![350usize]) }, &[&s])?;
        let q = t.op(Op::Reshape { shape: Rc::from(vec![25usize]) }, &[&xx])?;
        let r = t.op(Op::Concat, &[&r, &q])?;
        t.backward(&r, Some(&sv(375, 9, 1.0)))?;
        let out = vec![t.read(&r)?, t.read(&t.grad(&x).unwrap())?, t.read(&t.grad(&w).unwrap())?, t.read(&t.grad(&b).unwrap())?];
        t.end_step()?;
        Ok(out)
    }
    let mut vt = Tape::new(vk);
    let mut ct = Tape::new(CpuDevice::<f32>::new());
    let c = run(&mut ct).unwrap();
    let v = run(&mut vt).unwrap();
    let names = ["y", "grad x (six consumers)", "grad w", "grad b"];
    let mut red = Vec::new();
    for ((n, a), b) in names.iter().zip(&v).zip(&c) {
        let r = rel(a, b);
        println!("red many consumers: {n}: {r:e}");
        if !(r <= 1e-4) {
            red.push(format!("{n}: {r:e} over 1e-4"));
        }
    }
    assert!(red.is_empty(), "one tensor feeds many:\n{}", red.join("\n"));
}

/// the seams devtape_tests does not walk
fn seam_cases() -> Vec<(&'static str, Op, Vec<Vec<usize>>, f64)> {
    let mut c: Vec<(&'static str, Op, Vec<Vec<usize>>, f64)> = Vec::new();
    for (ta, tb) in [(false, false), (false, true), (true, false), (true, true)] {
        c.push(("matmul 1x1x1", Op::Matmul { ta, tb }, vec![vec![1, 1], vec![1, 1]], 1.0));
        let (a, b) = (if ta { vec![130, 1] } else { vec![1, 130] }, if tb { vec![1, 130] } else { vec![130, 1] });
        c.push(("matmul M=N=1 K=130", Op::Matmul { ta, tb }, vec![a, b], 1.0));
        let (a, b) = (if ta { vec![1, 130] } else { vec![130, 1] }, if tb { vec![129, 1] } else { vec![1, 129] });
        c.push(("matmul K=1 outer", Op::Matmul { ta, tb }, vec![a, b], 1.0));
        c.push(("matmul square M=N=K=64", Op::Matmul { ta, tb }, vec![vec![64, 64], vec![64, 64]], 1.0));
        let (a, b) = (if ta { vec![1, 70, 66] } else { vec![1, 66, 70] }, if tb { vec![1, 65, 70] } else { vec![1, 70, 65] });
        c.push(("bmm batch of one", Op::Bmm { ta, tb }, vec![a, b], 1.0));
    }
    c.push(("mul whole", Op::Mul, vec![vec![2, 3, 4], vec![2, 3, 4]], 1.0));
    c.push(("add rank-1 whole", Op::Add, vec![vec![70], vec![70]], 1.0));
    c.push(("add one value", Op::Add, vec![vec![3, 1], vec![1]], 1.0));
    c.push(("mul suffix past many groups", Op::Mul, vec![vec![300, 70], vec![70]], 1.0));
    c.push(("rms_norm row of 1", Op::RmsNorm { eps: 1e-5 }, vec![vec![4, 1]], 1.0));
    c.push(("rms_norm row of 5", Op::RmsNorm { eps: 1e-5 }, vec![vec![4, 5]], 1.0));
    c.push(("rms_norm long row", Op::RmsNorm { eps: 1e-5 }, vec![vec![2, 5000]], 1.0));
    c.push(("rms_norm tiny row (eps live)", Op::RmsNorm { eps: 1e-3 }, vec![vec![3, 70]], 0.01));
    c.push(("layer_norm row of 1", Op::LayerNorm { eps: 1e-5 }, vec![vec![4, 1]], 1.0));
    c.push(("layer_norm row of 5", Op::LayerNorm { eps: 1e-5 }, vec![vec![4, 5]], 1.0));
    c.push(("layer_norm long row", Op::LayerNorm { eps: 1e-5 }, vec![vec![2, 5000]], 1.0));
    c.push(("layer_norm tiny row (eps live)", Op::LayerNorm { eps: 1e-3 }, vec![vec![3, 70]], 0.01));
    c.push(("softmax row of 1", Op::SoftmaxSink, vec![vec![3, 1]], 1.0));
    c.push(("softmax long row", Op::SoftmaxSink, vec![vec![2, 5000]], 4.0));
    c.push(("log_softmax row of 1", Op::LogSoftmax { chunk: 1 }, vec![vec![3, 1]], 1.0));
    c.push(("log_softmax long row", Op::LogSoftmax { chunk: 7 }, vec![vec![2, 5000]], 4.0));
    c.push(("mean_rows T=1", Op::MeanRows, vec![vec![2, 1, 65]], 1.0));
    c.push(("mean_rows rank 2", Op::MeanRows, vec![vec![130, 3]], 1.0));
    c.push(("mask causal 1x1", Op::Mask { kind: MaskKind::Causal { offset: 0 } }, vec![vec![1, 1]], 1.0));
    c.push(("mask causal Tq>Tk", Op::Mask { kind: MaskKind::Causal { offset: 0 } }, vec![vec![7, 3]], 1.0));
    c.push(("mask sliding window 1", Op::Mask { kind: MaskKind::Sliding { window: 1, offset: 0 } }, vec![vec![2, 5, 5]], 1.0));
    c.push(("mask sliding window past Tk", Op::Mask { kind: MaskKind::Sliding { window: 9, offset: 2 } }, vec![vec![3, 4, 6]], 1.0));
    c.push(("gather_target 130 rows, last column", Op::GatherTarget { ids: ids(&(0..130u32).map(|t| if t % 3 == 0 { 69 } else { t % 70 }).collect::<Vec<_>>()) }, vec![vec![130, 70]], 1.0));
    c.push(("get_rows last row repeated", Op::GetRows { ids: ids(&[5, 5, 5, 0, 5]) }, vec![vec![6, 70]], 1.0));
    c.push(("get_rows nothing taken", Op::GetRows { ids: ids(&[]) }, vec![vec![6, 70]], 1.0));
    c.push(("concat 1 and 1", Op::Concat, vec![vec![1, 1], vec![1, 1]], 1.0));
    c.push(("concat rank 3", Op::Concat, vec![vec![2, 3, 5], vec![2, 3, 70]], 1.0));
    c.push(("permute rank 1", Op::Permute { perm: Rc::from(vec![0usize]) }, vec![vec![70]], 1.0));
    c.push(("permute rank 2", Op::Permute { perm: Rc::from(vec![1usize, 0]) }, vec![vec![66, 70]], 1.0));
    c.push(("permute rank 4 reversed", Op::Permute { perm: Rc::from(vec![3usize, 2, 1, 0]) }, vec![vec![2, 3, 4, 5]], 1.0));
    c.push(("silu wide", Op::Silu, vec![vec![3, 70]], 30.0));
    c.push(("sigmoid wide", Op::Sigmoid, vec![vec![3, 70]], 30.0));
    c.push(("abs through zero", Op::Abs, vec![vec![1]], 0.0));
    // L2Clip (rows.comp modes 10/11) at the row seams RmsNorm walks: a row of 1 and of 5 (fewer values than the 64 lanes), a
    // long row (each lane many values), a zero row (nrm 0: never clipped, its grad g, eps 0 and eps live), and rows that clip
    c.push(("l2_clip row of 1", Op::L2Clip { thr: 0.3, eps: 1e-6 }, vec![vec![4, 1]], 1.0));
    c.push(("l2_clip row of 5", Op::L2Clip { thr: 0.8, eps: 1e-6 }, vec![vec![4, 5]], 1.0));
    c.push(("l2_clip long row", Op::L2Clip { thr: 20.0, eps: 1e-6 }, vec![vec![2, 5000]], 1.0));
    c.push(("l2_clip zero row eps 0", Op::L2Clip { thr: 1.0, eps: 0.0 }, vec![vec![3, 70]], 0.0));
    c.push(("l2_clip zero row eps live", Op::L2Clip { thr: 1.0, eps: 1e-6 }, vec![vec![3, 70]], 0.0));
    c.push(("l2_clip 130 rows", Op::L2Clip { thr: 4.0, eps: 1e-6 }, vec![vec![130, 66]], 1.0));
    // Inkling's MoE ops (grouped.comp, rows.comp 12-14, elt.comp 13-14) at their seams: one row; one expert past two tiles with
    // a 1-row tail and K = 1; N = 1 under a K past two slabs (both layouts); eight experts, one reached; a scatter onto one
    // target many times; a scatter of nothing; sum_norm's row of 1 and its long row; softcap's small end (tanh near 0)
    c.push(("grouped one row", Op::GroupedMatmul { ids: ids(&[1]), tw: false }, vec![vec![1, 70], vec![3, 70, 65]], 1.0));
    c.push(("grouped one row tw", Op::GroupedMatmul { ids: ids(&[2]), tw: true }, vec![vec![1, 70], vec![3, 65, 70]], 1.0));
    c.push(("grouped one expert 33 rows K=1", Op::GroupedMatmul { ids: ids(&[0; 33]), tw: false }, vec![vec![33, 1], vec![2, 1, 129]], 1.0));
    let mixed: Vec<u32> = (0..20u32).map(|r| r % 3).collect();
    c.push(("grouped N=1 K=130", Op::GroupedMatmul { ids: ids(&mixed), tw: false }, vec![vec![20, 130], vec![3, 130, 1]], 1.0));
    c.push(("grouped N=1 K=130 tw", Op::GroupedMatmul { ids: ids(&mixed), tw: true }, vec![vec![20, 130], vec![3, 1, 130]], 1.0));
    c.push(("grouped 8 experts one reached", Op::GroupedMatmul { ids: ids(&[5; 17]), tw: true }, vec![vec![17, 66], vec![8, 64, 66]], 1.0));
    c.push(("scatter_add one target 20 times", Op::ScatterAdd { ids: ids(&[3; 20]) }, vec![vec![5, 66], vec![20, 66]], 1.0));
    c.push(("scatter_add nothing", Op::ScatterAdd { ids: ids(&[]) }, vec![vec![4, 70], vec![0, 70]], 1.0));
    // (a row of 1 reads y = 1, its grad eps / z^2 ~ 0 as 1/z - x/z^2: pure cancellation, both f32 tapes noise; a row of 3 is
    // the short row)
    c.push(("sum_norm row of 3", Op::SumNorm { eps: 1e-20 }, vec![vec![4, 3]], 1.0));
    c.push(("sum_norm long row", Op::SumNorm { eps: 1e-20 }, vec![vec![2, 5000]], 1.0));
    c.push(("softcap small end", Op::Softcap { cap: 30.0 }, vec![vec![3, 70]], 1e-3));
    c.push(("softcap one value", Op::Softcap { cap: 4.0 }, vec![vec![1]], 1.0));
    // its lean head (head.comp) at its seams: one position over a vocabulary under one tile, its target the last; a vocabulary
    // of the target alone (nll 0); V exactly one span with T a chunk and a 1-row tail; V one past a span (a span of one); D = 1
    c.push(("lean_head T=1 V=5", Op::LeanHead { targets: ids(&[4]), chunk: 1, cap: Some(30.0) }, vec![vec![1, 3], vec![5, 3]], 2.0));
    c.push(("lean_head V=1", Op::LeanHead { targets: ids(&[0, 0]), chunk: 2, cap: None }, vec![vec![2, 7], vec![1, 7]], 1.0));
    let t65: Vec<u32> = (0..65u32).map(|t| if t % 2 == 0 { 1023 } else { (t * 131) % 1024 }).collect();
    c.push(("lean_head V=1024 T=65", Op::LeanHead { targets: ids(&t65), chunk: 65, cap: Some(30.0) }, vec![vec![65, 17], vec![1024, 17]], 1.0));
    let t64: Vec<u32> = (0..64u32).map(|t| if t % 3 == 0 { 1024 } else { (t * 97) % 1025 }).collect();
    c.push(("lean_head V=1025 T=64", Op::LeanHead { targets: ids(&t64), chunk: 64, cap: None }, vec![vec![64, 16], vec![1025, 16]], 1.0));
    c.push(("lean_head small logits", Op::LeanHead { targets: ids(&[3, 40, 69]), chunk: 3, cap: Some(30.0) }, vec![vec![3, 16], vec![70, 16]], 0.02));
    c.push(("lean_head D=1", Op::LeanHead { targets: ids(&[0, 69, 33]), chunk: 3, cap: Some(4.0) }, vec![vec![3, 1], vec![70, 1]], 3.0));
    c
}

fn walk_all(vt: &mut Tape<VkDevice>, cs: Vec<(&'static str, Op, Vec<Vec<usize>>, f64)>, seed0: u64, tag: &str) -> Vec<String> {
    let mut red = Vec::new();
    for (i, (label, op, shapes, scale)) in cs.into_iter().enumerate() {
        let mut data: Vec<Vec<f64>> = shapes.iter().enumerate().map(|(j, s)| sv(s.iter().product(), seed0 + 7 * i as u64 + j as u64, scale)).collect();
        super::tests::shaped(label, &op, &mut data);
        let mut ct = Tape::new(CpuDevice::<f32>::new());
        let (cy, cg) = match walk(&mut ct, &op, &shapes, &data) {
            Ok(r) => r,
            Err(e) => {
                println!("red {tag}: {label}: the CPU tape refused ({e}); not a device read");
                continue;
            }
        };
        let (vy, vg) = match walk(vt, &op, &shapes, &data) {
            Ok(r) => r,
            Err(e) => {
                red.push(format!("{label} ({}): the device refused: {e}", op.name()));
                let _ = vt.end_step();
                continue;
            }
        };
        let b = bar(&op, &shapes);
        let ry = rel(&vy, &cy);
        let rg: Vec<f64> = vg.iter().zip(&cg).map(|(v, c)| rel(v, c)).collect();
        let worst = rg.iter().copied().fold(ry, f64::max);
        println!("red {tag}: {label} ({}) {shapes:?}: y {ry:e}, grads {rg:?} (bar {b:e})", op.name());
        if !(worst <= b) {
            // over the f32-against-f32 bar: read both against the truth (the CPU tape in f64). The device is torn only where it
            // stands farther from the truth than the CPU's own f32 does (an ill-conditioned seam moves both; a wrong map moves one)
            let mut t64 = Tape::new(CpuDevice::<f64>::new());
            let (ty, tg) = walk(&mut t64, &op, &shapes, &data).unwrap();
            let dv: Vec<f64> = std::iter::once(rel(&vy, &ty)).chain(vg.iter().zip(&tg).map(|(v, t)| rel(v, t))).collect();
            let cv: Vec<f64> = std::iter::once(rel(&cy, &ty)).chain(cg.iter().zip(&tg).map(|(c, t)| rel(c, t))).collect();
            let torn = dv.iter().zip(&cv).any(|(d, c)| *d > b.max(2.0 * c));
            println!("red {tag}: {label}: against the f64 truth, device {dv:?}, cpu f32 {cv:?}: {}", if torn { "the device is farther: TORN" } else { "both f32 alike: an ill-conditioned seam, not a tear" });
            if torn {
                red.push(format!("{label} ({}) {shapes:?}: y {ry:e}, grads {rg:?} over {b:e}; against f64 the device reads {dv:?}, the CPU f32 {cv:?}", op.name()));
            }
        }
    }
    red
}

/// Attack 4 recorded: every case and every seam walked with the recorder on (the form a live walk runs: dispatches in one
/// command buffer, a barrier between each, temps freed while their dispatches are still pending), each read as the CPU tape.
#[test]
#[ignore = "SKIPPED (not run): opens a Vulkan device; run with -- --include-ignored where one is present"]
fn red_every_case_recorded() {
    let Some(mut vk) = VkDevice::for_test("red_every_case_recorded", 1 << 26, 1 << 28) else { return };
    vk.record = true;
    let mut vt = Tape::new(vk);
    let mut red = walk_all(&mut vt, cases(), 31, "recorded cases");
    red.extend(walk_all(&mut vt, seam_cases(), 401, "recorded seams"));
    println!("red recorded: {} flushes", vt.dev.flushes.get());
    assert!(red.is_empty(), "recorded:\n{}", red.join("\n"));
}

/// Attack 4: shapes and seams.
#[test]
#[ignore = "SKIPPED (not run): opens a Vulkan device; run with -- --include-ignored where one is present"]
fn red_seams() {
    let Some(vk) = VkDevice::for_test("red_seams", 1 << 26, 1 << 28) else { return };
    let mut vt = Tape::new(vk);
    let red = walk_all(&mut vt, seam_cases(), 401, "seams");
    assert!(red.is_empty(), "seams:\n{}", red.join("\n"));
}

/// Attack 4: a 1-D dispatch past 65535 workgroups (Vulkan's guaranteed floor for maxComputeWorkGroupCount[0]): an elementwise
/// op of 5,000,000 values (78,125 groups) and a row op of 70,000 rows (one workgroup a row).
#[test]
#[ignore = "SKIPPED (not run): opens a Vulkan device; run with -- --include-ignored where one is present"]
fn red_past_the_workgroup_count() {
    let Some(vk) = VkDevice::for_test("red_past_the_workgroup_count", 1 << 26, 1 << 29) else { return };
    println!("red workgroups: {} reports maxComputeWorkGroupCount {:?}", vk.name(), vk.gpu.limits().max_compute_work_group_count);
    let mut vt = Tape::new(vk);
    let cs = vec![
        ("scale 5,000,000", Op::Scale(0.5), vec![vec![5_000_000]], 1.0),
        ("rms_norm 70,000 rows", Op::RmsNorm { eps: 1e-5 }, vec![vec![70_000, 4]], 1.0),
    ];
    let red = walk_all(&mut vt, cs, 777, "workgroups");
    assert!(red.is_empty(), "past the workgroup count:\n{}", red.join("\n"));
}

/// Attack 5: a param written once, read across many steps over a step block dirtied by a large op between them; its grad is a
/// fresh zero every step (never the last step's), and an input with no grad gets none.
#[test]
#[ignore = "SKIPPED (not run): opens a Vulkan device; run with -- --include-ignored where one is present"]
fn red_a_param_across_steps_over_a_dirty_block() {
    let Some(vk) = VkDevice::for_test("red_a_param_across_steps_over_a_dirty_block", 1 << 24, 1 << 26) else { return };
    fn steps<D: Device + 'static>(t: &mut Tape<D>) -> crate::core::Result<Vec<Vec<f64>>> {
        let p0 = sv(210, 17, 1.0);
        let p = t.param("p", &[3, 70], DType::F32, &p0)?;
        let mut out = Vec::new();
        for s in 0..20u64 {
            if s % 3 == 0 {
                // dirty the step block: a large op whose buffers hold non-zero values, freed at its end_step
                let d = t.leaf("dirt", &[64, 1536], DType::F32, &sv(64 * 1536, 900 + s, 7.0), Life::Step, true)?;
                let e = t.op(Op::Scale(3.0), &[&d])?;
                t.backward(&e, Some(&sv(64 * 1536, 950 + s, 5.0)))?;
                t.end_step()?;
            }
            let x = t.input("x", &[3, 70], DType::F32, &sv(210, 100 + s, 1.0))?;
            let y = t.op(Op::Mul, &[&x, &p])?;
            let y = t.op(Op::Add, &[&y, &p])?;
            t.backward(&y, Some(&sv(210, 300 + s, 1.0)))?;
            if t.grad(&x).is_some() {
                return Err(crate::core::CoreError::Tape("an input with no grad got one".into()));
            }
            out.push(t.read(&y)?);
            out.push(t.read(&t.grad(&p).unwrap())?);
            t.end_step()?;
        }
        out.push(t.read(&p)?);
        Ok(out)
    }
    let mut vt = Tape::new(vk);
    let mut ct = Tape::new(CpuDevice::<f32>::new());
    let c = steps(&mut ct).unwrap();
    let v = steps(&mut vt).unwrap();
    let mut red = Vec::new();
    for (k, (a, b)) in v.iter().zip(&c).enumerate() {
        let r = rel(a, b);
        if !(r <= 1e-5) {
            red.push(format!("read {k} (step {}, {}): {r:e}", k / 2, if k == v.len() - 1 { "p itself" } else if k % 2 == 0 { "y" } else { "grad p" }));
        }
    }
    println!("red steps: {} reads, {} red", v.len(), red.len());
    assert!(red.is_empty(), "a param across steps:\n{}", red.join("\n"));
}

/// Attack 5: a long step on a small step block. The block is a bump plan reset only when every step buffer is free, so each
/// backward's contribution temp keeps its space until end_step. A step that runs out must say so (an Err), never panic or
/// read wrong; when it fits it reads as the CPU.
#[test]
#[ignore = "SKIPPED (not run): opens a Vulkan device; run with -- --include-ignored where one is present"]
fn red_a_long_step_on_a_small_block() {
    let Some(vk) = VkDevice::for_test("red_a_long_step_on_a_small_block", 1 << 20, 1 << 21) else { return };
    fn chain<D: Device + 'static>(t: &mut Tape<D>, n: usize) -> crate::core::Result<Vec<f64>> {
        let x = t.leaf("x", &[32, 64], DType::F32, &sv(2048, 5, 1.0), Life::Step, true)?;
        let mut y = x.clone();
        for _ in 0..n {
            y = t.op(Op::Scale(1.01), &[&y])?;
        }
        t.backward(&y, None)?;
        let g = t.read(&t.grad(&x).unwrap())?;
        t.end_step()?;
        Ok(g)
    }
    let mut vt = Tape::new(vk);
    let mut ct = Tape::new(CpuDevice::<f32>::new());
    // live at once at the end: n activations + their grads, 8 KiB each; a 2 MiB block holds ~256 buffers before temps
    for n in [16usize, 64, 100, 200] {
        let c = chain(&mut ct, n).unwrap();
        match chain(&mut vt, n) {
            Ok(v) => {
                let r = rel(&v, &c);
                println!("red long step: {n} ops read {r:e}");
                assert!(r <= 1e-4, "{n} ops: {r:e}");
            }
            Err(e) => {
                println!("red long step: {n} ops refused by name: {e}");
                let _ = vt.end_step();
            }
        }
    }
}

/// Attack 4: an empty last dim the op's shape rule admits (Concat's first side `[3, 0]`, MeanRows' `[2, 3, 0]`). The CPU tape
/// admits them; the device must read them as the CPU does, or refuse by name, never panic (the map divides by that dim).
#[test]
#[ignore = "SKIPPED (not run): opens a Vulkan device; run with -- --include-ignored where one is present"]
fn red_an_empty_last_dim_never_panics() {
    let Some(vk) = VkDevice::for_test("red_an_empty_last_dim_never_panics", 1 << 20, 1 << 22) else { return };
    let mut vt = Tape::new(vk);
    let cs: Vec<(&'static str, Op, Vec<Vec<usize>>)> = vec![
        ("concat an empty first side", Op::Concat, vec![vec![3, 0], vec![3, 5]]),
        ("concat an empty second side", Op::Concat, vec![vec![3, 5], vec![3, 0]]),
        ("mean_rows an empty row", Op::MeanRows, vec![vec![2, 3, 0]]),
    ];
    let mut red = Vec::new();
    for (label, op, shapes) in cs {
        let data: Vec<Vec<f64>> = shapes.iter().map(|s| sv(s.iter().product(), 61, 1.0)).collect();
        let mut ct = Tape::new(CpuDevice::<f32>::new());
        let c = match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| walk(&mut ct, &op, &shapes, &data))) {
            Ok(c) => c,
            Err(_) => {
                // the CPU reference panics too: the shape rule (core::op out_shape) admits a shape no device reads
                red.push(format!("{label} {shapes:?}: the CPU tape PANICKED as well (core::op admits a last dim of 0 here)"));
                Err(crate::core::CoreError::Tape("cpu panicked".into()))
            }
        };
        let v = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| walk(&mut vt, &op, &shapes, &data)));
        match (&c, v) {
            (_, Err(p)) => {
                let m = p.downcast_ref::<String>().cloned().or_else(|| p.downcast_ref::<&str>().map(|s| s.to_string())).unwrap_or_default();
                red.push(format!("{label} {shapes:?}: the device PANICKED ({m}); the CPU tape {}", if c.is_ok() { "read it" } else { "refused or panicked" }));
                vt = Tape::new(VkDevice::open(1 << 20, 1 << 22).unwrap());
            }
            (Ok((cy, cg)), Ok(Ok((vy, vg)))) => {
                let r = vg.iter().zip(cg).map(|(a, b)| rel(a, b)).fold(rel(&vy, cy), f64::max);
                println!("red empty dim: {label}: {r:e}");
                if !(r <= 1e-5) {
                    red.push(format!("{label}: {r:e}"));
                }
            }
            (_, Ok(r)) => {
                println!("red empty dim: {label}: cpu {:?}, device {:?}", c.as_ref().err(), r.as_ref().err());
                let _ = vt.end_step();
            }
        }
    }
    assert!(red.is_empty(), "an empty last dim:\n{}", red.join("\n"));
}
