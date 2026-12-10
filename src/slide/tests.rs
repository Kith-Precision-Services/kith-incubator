//! Five of this file's fourteen tests are tabled here: the four the Python reference analogs
//! (the Python reference) and the one cache test that stands beside them. The other nine (the panic,
//! prefetch, segment floor, stats row, overlap, step-before-bring, release, half module and layer order tests) are read by their
//! own names, not tabled:
//!
//!   slid_equals_held_bit_for_bit ................................................... same output and same gradients whether released, held, or never slid
//!   a_call_brings_one_module_and_the_backward_brings_it_again ...................... nothing of its experts on the device between calls; the backward brings them again
//!   expert_cache_is_proven_against_her_loaded_bytes_and_a_wrong_one_is_rewritten ... a right cache proven, a wrong one rewritten, never worn unproven
//!   expert_cache_is_not_kept_beside_her_loaded_copy_and_a_bad_tensor_is_refused .... one copy of its experts worn; a bad tensor refused
//!   her_experts_are_found_by_name_and_shape_and_none_found_is_refused .............. only its 3-D gate_up_proj / down_proj slide (the transformers-class test's analog)
//!
//! Renamed in P13-r3, so `cargo test expert_cache` reads the cache's tests (it read none):
//!
//!   a_kept_cache_is_proven_against_her_loaded_bytes_and_a_wrong_one_is_rewritten ... now expert_cache_is_proven_...
//!   her_loaded_copy_is_not_kept_beside_the_cache_and_a_bad_tensor_is_refused ....... now expert_cache_is_not_kept_beside_...
//!
//! The same four walked again against torch's own numbers for the Python reference's body, in `parity`, through P3's ops
//! (the parity tests; the fifth is a mutant that proves the walk can fail):
//!
//!   slid_equals_held_bit_for_bit_grads_too_against_torch_through_p3_ops ................... output and gradients against torch's numbers, through P3's ops
//!   p3_ops_between_calls_only_the_map_is_held_and_the_backward_brings_them_again .......... only the map held between calls, P3's tape bringing them again
//!   p3_ops_expert_cache_is_proven_against_her_loaded_bytes_and_a_wrong_one_is_rewritten ... the cache proof, walked on P3's tape
//!   p3_ops_her_own_experts_are_found_by_name_and_3d_shape ................................. its own 3-D experts found by name, on P3's tape
//!   p3_ops_experts_out_of_place_read_other_numbers_than_torch ............................. a mutant (experts out of place) reads other numbers than torch: the parity can fail
//!
//! The test body is NOT its model: a small MoE layer (a trained matrix, a frozen router, top-2 BF16 experts read as it reads
//! them: gate_up chunked, silu gate, down) with its hand backward, enough that the expert bytes reach the output and the
//! gradients.

use half::bf16;

use super::*;

const D: usize = 16;
const E: usize = 6;
const F: usize = 12;
const T: usize = 9;

struct Lcg(u64);

impl Lcg {
    fn next(&mut self) -> f32 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((self.0 >> 33) as f32 / (1u64 << 31) as f32) * 2.0 - 1.0
    }
}

fn bf16_bytes(n: usize, rng: &mut Lcg, scale: f32) -> Vec<u8> {
    (0..n).flat_map(|_| bf16::from_f32(rng.next() * scale).to_le_bytes()).collect()
}

fn decode(bytes: &[u8]) -> Vec<f32> {
    bytes.chunks_exact(2).map(|c| bf16::from_le_bytes([c[0], c[1]]).to_f32()).collect()
}

struct LayerW {
    q: Vec<f32>,
    router: Vec<f32>,
}

fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

fn dsilu(x: f32) -> f32 {
    let s = 1.0 / (1.0 + (-x).exp());
    s * (1.0 + x * (1.0 - s))
}

fn matvec(w: &[f32], rows: usize, cols: usize, x: &[f32]) -> Vec<f32> {
    (0..rows).map(|r| (0..cols).map(|c| w[r * cols + c] * x[c]).sum()).collect()
}

fn route(lw: &LayerW, h1: &[f32]) -> Vec<(usize, f32)> {
    let logits = matvec(&lw.router, E, D, h1);
    let m = logits.iter().cloned().fold(f32::MIN, f32::max);
    let ex: Vec<f32> = logits.iter().map(|l| (l - m).exp()).collect();
    let z: f32 = ex.iter().sum();
    let mut idx: Vec<usize> = (0..E).collect();
    idx.sort_by(|&a, &b| ex[b].partial_cmp(&ex[a]).unwrap().then(a.cmp(&b)));
    idx[..2].iter().map(|&e| (e, ex[e] / z)).collect()
}

/// one row through one layer; `gu` [E, 2F, D], `dn` [E, D, F]
fn row_forward(lw: &LayerW, gu: &[f32], dn: &[f32], h: &[f32]) -> Vec<f32> {
    let qh = matvec(&lw.q, D, D, h);
    let h1: Vec<f32> = h.iter().zip(&qh).map(|(a, b)| a + b).collect();
    let mut out = h1.clone();
    for (e, w) in route(lw, &h1) {
        let gue = &gu[e * 2 * F * D..(e + 1) * 2 * F * D];
        let gv = matvec(&gue[..F * D], F, D, &h1);
        let uv = matvec(&gue[F * D..], F, D, &h1);
        let z: Vec<f32> = gv.iter().zip(&uv).map(|(g, u)| silu(*g) * u).collect();
        let y = matvec(&dn[e * D * F..(e + 1) * D * F], D, F, &z);
        for i in 0..D {
            out[i] += w * y[i];
        }
    }
    out
}

/// the row's backward from its input: gradient of its input; the trained matrix's gradient added to `dq`. The routing
/// weights are held as constants (the router is frozen and this body is a harness, not it).
fn row_backward(lw: &LayerW, gu: &[f32], dn: &[f32], h: &[f32], dy: &[f32], dq: &mut [f32]) -> Vec<f32> {
    let qh = matvec(&lw.q, D, D, h);
    let h1: Vec<f32> = h.iter().zip(&qh).map(|(a, b)| a + b).collect();
    let mut dh1 = dy.to_vec();
    for (e, w) in route(lw, &h1) {
        let gue = &gu[e * 2 * F * D..(e + 1) * 2 * F * D];
        let gv = matvec(&gue[..F * D], F, D, &h1);
        let uv = matvec(&gue[F * D..], F, D, &h1);
        let dne = &dn[e * D * F..(e + 1) * D * F];
        let mut dz = [0.0f32; F];
        for i in 0..D {
            for j in 0..F {
                dz[j] += dne[i * F + j] * w * dy[i];
            }
        }
        for j in 0..F {
            let dg = dz[j] * uv[j] * dsilu(gv[j]);
            let du = dz[j] * silu(gv[j]);
            for c in 0..D {
                dh1[c] += gue[j * D + c] * dg + gue[(F + j) * D + c] * du;
            }
        }
    }
    let mut dh = dh1.clone();
    for i in 0..D {
        for j in 0..D {
            dq[i * D + j] += dh1[i] * h[j];
            dh[j] += lw.q[i * D + j] * dh1[i];
        }
    }
    dh
}

struct Body {
    layers: Vec<LayerW>,
    dq: Vec<Vec<f32>>,
    forwards: usize,
    backwards: usize,
}

impl Body {
    fn new(n: usize) -> Body {
        Body::damped(n, 4.0)
    }

    /// a deeper body keeps its activations finite with a smaller trained matrix
    fn damped(n: usize, by: f32) -> Body {
        let mut rng = Lcg(5);
        let layers = (0..n)
            .map(|_| LayerW { q: (0..D * D).map(|_| rng.next() / by).collect(), router: (0..E * D).map(|_| rng.next()).collect() })
            .collect();
        Body { layers, dq: vec![vec![0.0; D * D]; n], forwards: 0, backwards: 0 }
    }

    fn zero(&mut self) {
        for g in &mut self.dq {
            g.iter_mut().for_each(|v| *v = 0.0);
        }
        self.forwards = 0;
        self.backwards = 0;
    }
}

fn from_experts(e: &Experts<'_, CpuBuf>) -> (Vec<f32>, Vec<f32>) {
    let (gu, gs, gd) = e.get("gate_up_proj").unwrap();
    let (dn, ds, _) = e.get("down_proj").unwrap();
    assert_eq!((gs, ds, gd), (&[E, 2 * F, D][..], &[E, D, F][..], Dtype::Bf16));
    (decode(gu.as_bytes()), decode(dn.as_bytes()))
}

impl Layered<CpuBuf> for Body {
    type Act = Vec<f32>;

    fn layers(&self) -> usize {
        self.layers.len()
    }

    fn forward(&mut self, l: usize, x: &Vec<f32>, e: &Experts<'_, CpuBuf>) -> Vec<f32> {
        self.forwards += 1;
        let (gu, dn) = from_experts(e);
        x.chunks(D).flat_map(|r| row_forward(&self.layers[l], &gu, &dn, r)).collect()
    }

    fn backward(&mut self, l: usize, x: &Vec<f32>, dy: &Vec<f32>, e: &Experts<'_, CpuBuf>) -> Vec<f32> {
        self.backwards += 1;
        let (gu, dn) = from_experts(e);
        let mut dx = Vec::with_capacity(x.len());
        for (r, g) in x.chunks(D).zip(dy.chunks(D)) {
            dx.extend(row_backward(&self.layers[l], &gu, &dn, r, g, &mut self.dq[l]));
        }
        dx
    }
}

/// its loaded experts for n layers, as its loader would hand them (BF16 bytes)
fn loaded(n: usize) -> Vec<LoadedTensor> {
    let mut rng = Lcg(77);
    let mut v = Vec::new();
    for l in 0..n {
        let m = format!("layers.{l}.experts");
        v.push(LoadedTensor { module: m.clone(), name: "gate_up_proj".into(), shape: vec![E, 2 * F, D], dtype: Dtype::Bf16, bytes: bf16_bytes(E * 2 * F * D, &mut rng, 0.5) });
        v.push(LoadedTensor { module: m, name: "down_proj".into(), shape: vec![E, D, F], dtype: Dtype::Bf16, bytes: bf16_bytes(E * D * F, &mut rng, 0.5) });
    }
    v
}

fn clone_loaded(v: &[LoadedTensor]) -> Vec<LoadedTensor> {
    v.iter().map(|t| LoadedTensor { module: t.module.clone(), name: t.name.clone(), shape: t.shape.clone(), dtype: t.dtype, bytes: t.bytes.clone() }).collect()
}

fn input(seed: u64) -> Vec<f32> {
    let mut r = Lcg(seed);
    (0..T * D).map(|_| r.next()).collect()
}

/// the loss gradient of mean(y^2) up to the constant: dy = 2y / N
fn seed(y: &[f32]) -> Vec<f32> {
    y.iter().map(|v| 2.0 * v / y.len() as f32).collect()
}

type Run = (Vec<f32>, Vec<f32>, Vec<Vec<f32>>);

fn same(a: &Run, b: &Run) -> bool {
    let eq = |x: &[f32], y: &[f32]| x.len() == y.len() && x.iter().zip(y).all(|(p, q)| p.to_bits() == q.to_bits());
    eq(&a.0, &b.0) && eq(&a.1, &b.1) && a.2.iter().zip(&b.2).all(|(p, q)| eq(p, q))
}

/// its held body: the experts straight from its loaded bytes, never through a slide
fn reference(body: &mut Body, loaded: &[LoadedTensor], x: &[f32]) -> Run {
    body.zero();
    let n = body.layers.len();
    let ex = |l: usize| {
        let g = loaded.iter().find(|t| t.module == format!("layers.{l}.experts") && t.name == "gate_up_proj").unwrap();
        let d = loaded.iter().find(|t| t.module == format!("layers.{l}.experts") && t.name == "down_proj").unwrap();
        (decode(&g.bytes), decode(&d.bytes))
    };
    let mut ins = Vec::new();
    let mut h = x.to_vec();
    for l in 0..n {
        let (gu, dn) = ex(l);
        let next: Vec<f32> = h.chunks(D).flat_map(|r| row_forward(&body.layers[l], &gu, &dn, r)).collect();
        ins.push(std::mem::replace(&mut h, next));
    }
    let mut dy = seed(&h);
    for l in (0..n).rev() {
        let (gu, dn) = ex(l);
        let mut dx = Vec::new();
        for (r, g) in ins[l].chunks(D).zip(dy.chunks(D)) {
            dx.extend(row_backward(&body.layers[l], &gu, &dn, r, g, &mut body.dq[l]));
        }
        dy = dx;
    }
    (h, dy, body.dq.clone())
}

/// the plan for this test body's experts, in the slide's present mode, with nothing else on the box
pub(super) fn tiny_plan(layers: usize, experts: usize, hidden: usize, inter: usize, dtype: Dtype, mode: ExpertMode) -> Plan {
    let shape = plan::StepShape {
        experts: plan::ExpertsShape { layers, experts, hidden, inter, dtype },
        resident_bytes: 0,
        adapter_params: 0,
        kv_bytes: 0,
        activation_bytes: 0,
        head_chunk_bytes: 0,
        resident_modules: 1,
        prefetched_modules: 1,
    };
    shape.plan(mode, 0, 0, None)
}

fn mode_of<D: Device>(s: &Slide<D>) -> ExpertMode {
    if s.is_held() {
        ExpertMode::Held
    } else {
        ExpertMode::Released
    }
}

fn plenty() -> Option<u64> {
    Some(64 * plan::GIB)
}

fn run(slide: &mut Slide<CpuDevice>, body: &mut Body, x: &[f32]) -> Run {
    body.zero();
    let plan = tiny_plan(body.layers.len(), E, D, F, Dtype::Bf16, mode_of(slide));
    let step = Step { plan: &plan, free: &plenty };
    let (y, dx) = slide.forward_backward(body, x.to_vec(), |y| seed(y), &step).unwrap();
    (y, dx, body.dq.clone())
}

const N: usize = 3;

#[test]
fn slid_equals_held_bit_for_bit() {
    let dir = tempfile::tempdir().unwrap();
    let ld = loaded(N);
    let x = input(1);
    let mut body = Body::new(N);
    let want = reference(&mut body, &ld, &x);

    let (mut slide, rep) = Slide::build(CpuDevice::new(), &dir.path().join("cache"), clone_loaded(&ld)).unwrap();
    assert_eq!((rep.modules, rep.tensors, rep.wrote, rep.proven), (N, 2 * N, 2 * N, 0));
    assert!(!slide.is_held());

    // released: each module brought for its call, the backward's recompute brings it again
    assert!(same(&run(&mut slide, &mut body, &x), &want), "slid reads and grads other bits than its held body");
    // held: the whole block on the device
    slide
        .held(plenty, |s| {
            assert!(s.is_held());
            assert!(same(&run(s, &mut body, &x), &want), "held through the slide reads other bits");
            Ok(())
        })
        .unwrap();
    assert!(!slide.is_held());
    // and slid again after a held block
    assert!(same(&run(&mut slide, &mut body, &x), &want));
    // the gradients are real: the trained matrices got something
    assert!(want.2.iter().all(|g| g.iter().any(|v| *v != 0.0)));
}

#[test]
fn a_call_brings_one_module_and_the_backward_brings_it_again() {
    let dir = tempfile::tempdir().unwrap();
    let ld = loaded(N);
    let one_layer = ld.iter().take(2).map(|t| t.bytes.len() as u64).sum::<u64>();
    let total = ld.iter().map(|t| t.bytes.len() as u64).sum::<u64>();
    let (mut slide, _) = Slide::build(CpuDevice::new(), dir.path(), clone_loaded(&ld)).unwrap();
    let mut body = Body::new(N);
    assert_eq!(slide.device().live_bytes(), 0, "after build only the map holds its experts");

    run(&mut slide, &mut body, &input(2));
    let st = slide.stats();
    assert_eq!(st.fetches, 2 * N as u64, "the forward, then the backward's recompute");
    assert_eq!((body.forwards, body.backwards), (N, N));
    assert_eq!(st.most_out, 1, "never more than one module's copy out");
    assert_eq!(slide.device().most_live, one_layer, "the device never held more than one layer's experts");
    assert_eq!(slide.device().live_bytes(), 0, "between calls nothing of them is on the device");
    slide.settle();

    // held: all brought once, no per-call bring, freed whole when the block ends
    let n = slide.stats().fetches;
    slide
        .held(plenty, |s| {
            assert_eq!(s.device().live_bytes(), total);
            run(s, &mut body, &input(3));
            assert_eq!(s.stats().fetches, n, "held: no per-call bring");
            Ok(())
        })
        .unwrap();
    assert_eq!(slide.device().live_bytes(), 0);

    // an Annul seat's phase: a held block releases for it and holds again after
    slide.hold(None).unwrap();
    slide
        .released(plenty, |s| {
            assert_eq!(s.device().live_bytes(), 0);
            run(s, &mut body, &input(4));
            Ok(())
        })
        .unwrap();
    assert!(slide.is_held());
    assert_eq!(slide.device().live_bytes(), total);
    slide.release();
    assert_eq!(slide.device().live_bytes(), 0);
}

#[test]
fn a_panic_in_a_call_still_gives_the_copies_back() {
    let dir = tempfile::tempdir().unwrap();
    let (mut slide, _) = Slide::build(CpuDevice::new(), dir.path(), loaded(N)).unwrap();
    let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let _ = slide.call(1, |_| panic!("a kernel fell"));
    }));
    assert!(r.is_err());
    assert_eq!(slide.device().live_bytes(), 0);
    assert_eq!(slide.out_now(), 0, "the count of modules out comes down on the unwind too");
    // and the next calls count from zero: never two out at once
    slide.call(0, |_| ()).unwrap();
    assert_eq!((slide.out_now(), slide.stats().most_out), (0, 1));
}

#[test]
fn expert_cache_is_proven_against_her_loaded_bytes_and_a_wrong_one_is_rewritten() {
    let dir = tempfile::tempdir().unwrap();
    let ld = loaded(N);
    let x = input(7);
    let want = reference(&mut Body::new(N), &ld, &x);

    let cache = dir.path().join("c");
    Slide::build(CpuDevice::new(), &cache, clone_loaded(&ld)).unwrap();
    // the files are its loaded bytes
    for t in &ld {
        assert_eq!(std::fs::read(cache.join(format!("{}.{}.bin", t.module, t.name))).unwrap(), t.bytes);
    }
    let (s2, rep) = Slide::build(CpuDevice::new(), &cache, clone_loaded(&ld)).unwrap();
    assert_eq!((rep.proven, rep.wrote), (2 * N, 0));
    assert_eq!(s2.stats().fetches, 0);
    drop(s2);

    // one flipped byte in a kept file: it is not worn, it is rewritten from its bytes
    let f = cache.join("layers.1.experts.down_proj.bin");
    let mut raw = std::fs::read(&f).unwrap();
    raw[10] ^= 0xFF;
    std::fs::write(&f, raw).unwrap();
    let (mut s3, rep) = Slide::build(CpuDevice::new(), &cache, clone_loaded(&ld)).unwrap();
    assert_eq!((rep.proven, rep.wrote), (2 * N - 1, 1));
    let mut body = Body::new(N);
    assert!(same(&run(&mut s3, &mut body, &x), &want));
    drop(s3);

    // a file cut short, and a manifest that says another shape, are rewritten the same way
    let f0 = cache.join("layers.0.experts.gate_up_proj.bin");
    let raw = std::fs::read(&f0).unwrap();
    std::fs::write(&f0, &raw[..raw.len() - 2]).unwrap();
    let mut other = clone_loaded(&ld);
    other[2].shape = vec![E, F, 2 * D]; // layer 1's gate_up: same bytes, another shape than the manifest holds
    let (_, rep) = Slide::build(CpuDevice::new(), &cache, other).unwrap();
    assert_eq!((rep.proven, rep.wrote), (2 * N - 2, 2));
}

#[test]
fn expert_cache_is_not_kept_beside_her_loaded_copy_and_a_bad_tensor_is_refused() {
    let dir = tempfile::tempdir().unwrap();
    let mut bad = loaded(1);
    bad[0].bytes.pop();
    let e = Slide::<CpuDevice>::build(CpuDevice::new(), dir.path(), bad).err().unwrap();
    assert!(matches!(e, SlideError::BadTensor(_)), "{e}");
    let mut named = loaded(1);
    named[0].module = "../escape".into();
    assert!(matches!(Slide::<CpuDevice>::build(CpuDevice::new(), dir.path(), named).err().unwrap(), SlideError::BadName(_)));
    let mut twice = loaded(1);
    twice.extend(loaded(1));
    assert!(matches!(Slide::<CpuDevice>::build(CpuDevice::new(), dir.path(), twice).err().unwrap(), SlideError::BadName(_)));
    assert!(matches!(Slide::<CpuDevice>::build(CpuDevice::new(), dir.path(), Vec::new()).err().unwrap(), SlideError::NoExperts(_)));
}

#[test]
fn her_experts_are_found_by_name_and_shape_and_none_found_is_refused() {
    let mk = |module: &str, name: &str, shape: Vec<usize>| {
        let n: usize = shape.iter().product();
        LoadedTensor { module: module.into(), name: name.into(), shape, dtype: Dtype::Bf16, bytes: vec![0; n * 2] }
    };
    let all = vec![
        mk("layers.0.experts", "gate_up_proj", vec![2, 4, 3]),
        mk("layers.0.experts", "down_proj", vec![2, 3, 2]),
        mk("layers.0.attn.q", "weight", vec![3, 3]),
        mk("layers.0.misc", "gate_up_proj", vec![4, 3]), // 2-D: not the model's
        mk("layers.0.misc", "table", vec![2, 2, 2]),     // 3-D under another name
    ];
    let got = select_experts(all).unwrap();
    assert_eq!(got.iter().map(|t| format!("{}.{}", t.module, t.name)).collect::<Vec<_>>(), ["layers.0.experts.gate_up_proj", "layers.0.experts.down_proj"]);
    let e = select_experts(vec![mk("a", "weight", vec![2, 2])]).err().unwrap();
    assert_eq!(e.to_string(), "no expert module with a 3-D parameter named gate_up_proj, down_proj");
}

#[test]
fn the_next_layer_is_prefetched_while_this_one_computes() {
    let dir = tempfile::tempdir().unwrap();
    let n = 4;
    let (mut slide, _) = Slide::build(CpuDevice::new(), dir.path(), loaded(n)).unwrap();
    let mut body = Body::new(n);
    run(&mut slide, &mut body, &input(9));
    let st = slide.stats();
    // forward: layer 0 cold, layers 1.. find their pages asked for; backward: the last layer cold, the rest asked for
    assert_eq!(st.prefetch_issued, 2 * (n as u64 - 1));
    assert_eq!(st.prefetch_hits, 2 * (n as u64 - 1));
    assert!(st.prefetch_overlapped <= st.prefetch_hits);
    // held: nothing to prefetch
    slide.hold(None).unwrap();
    let issued = slide.stats().prefetch_issued;
    run(&mut slide, &mut body, &input(9));
    assert_eq!(slide.stats().prefetch_issued, issued);
}

#[test]
fn a_hold_under_the_segment_floor_is_refused_and_a_module_out_of_range_is_named() {
    let dir = tempfile::tempdir().unwrap();
    let (mut slide, _) = Slide::build(CpuDevice::new(), dir.path(), loaded(2)).unwrap();
    let e = slide.hold(Some(plan::SEGMENT_FLOOR_BYTES - 1)).unwrap_err();
    assert!(matches!(e, SlideError::Plan(PlanError::UnderFloor { .. })), "{e}");
    assert!(!slide.is_held());
    assert_eq!(slide.device().live_bytes(), 0);
    let e = slide.call(5, |_| ()).err().unwrap();
    assert!(matches!(e, SlideError::NoModule(5, 2)));
    slide.hold(Some(plan::SEGMENT_FLOOR_BYTES)).unwrap();
}

#[test]
fn the_stats_are_a_telem_row() {
    let dir = tempfile::tempdir().unwrap();
    let (mut slide, _) = Slide::build(CpuDevice::new(), dir.path(), loaded(2)).unwrap();
    slide.call(0, |_| ()).unwrap();
    let j = serde_json::to_value(slide.stats()).unwrap();
    for k in ["held", "fetches", "most_out", "fetch_s", "fetch_gib", "prefetch_issued", "prefetch_hits"] {
        assert!(j.get(k).is_some(), "{k}");
    }
}

/// a body whose every layer takes a while to compute, so the read ahead has a compute to overlap
struct Slow(Body, std::time::Duration);

impl Layered<CpuBuf> for Slow {
    type Act = Vec<f32>;

    fn layers(&self) -> usize {
        self.0.layers()
    }

    fn forward(&mut self, l: usize, x: &Vec<f32>, e: &Experts<'_, CpuBuf>) -> Vec<f32> {
        std::thread::sleep(self.1);
        self.0.forward(l, x, e)
    }

    fn backward(&mut self, l: usize, x: &Vec<f32>, dy: &Vec<f32>, e: &Experts<'_, CpuBuf>) -> Vec<f32> {
        std::thread::sleep(self.1);
        self.0.backward(l, x, dy, e)
    }
}

#[test]
fn the_overlap_is_proven_from_timestamps_not_from_a_hit() {
    use std::time::Duration;
    let dir = tempfile::tempdir().unwrap();
    let n = 4;
    let (mut slide, _) = Slide::build(CpuDevice::new(), dir.path(), loaded(n)).unwrap();

    // a hit that overlapped nothing: the pages read ahead, the read done, then the call. Joined (a hit), never beside a compute
    slide.prefetch(1);
    std::thread::sleep(Duration::from_millis(20));
    slide.call(1, |_| ()).unwrap();
    let st = slide.stats();
    assert_eq!((st.prefetch_hits, st.prefetch_overlapped, st.prefetch_overlap_s), (1, 0, 0.0), "a hit is not an overlap");

    // a walk whose reads take 10 ms and whose layers compute 30 ms: every read ahead met the compute beside it, and the
    // overlap is the intersection of the windows, so it is at most the read and well above zero
    slide.pace_prefetch(Some(Duration::from_millis(10)));
    let mut body = Slow(Body::new(n), Duration::from_millis(30));
    let plan = tiny_plan(n, E, D, F, Dtype::Bf16, ExpertMode::Released);
    let t0 = std::time::Instant::now();
    slide.forward_backward(&mut body, input(3), |y| seed(y), &Step { plan: &plan, free: &plenty }).unwrap();
    let wall_s = t0.elapsed().as_secs_f64();
    let st = slide.stats();
    let walk = 2 * (n as u64 - 1);
    assert_eq!(st.prefetch_issued, 1 + walk);
    assert_eq!(st.prefetch_overlapped, walk, "{st:?}");
    assert!(st.prefetch_overlap_s >= 0.005 * walk as f64, "{st:?}");
    assert!(st.prefetch_overlap_s <= wall_s + 1e-5, "{st:?} wall_s={wall_s:.6}");

    // a plan that counts no prefetched module reads nothing ahead
    let mut flat = plan.clone();
    flat.prefetched_modules = 0;
    let issued = slide.stats().prefetch_issued;
    slide.forward_backward(&mut body, input(3), |y| seed(y), &Step { plan: &flat, free: &plenty }).unwrap();
    assert_eq!(slide.stats().prefetch_issued, issued);
}

#[test]
fn the_step_refuses_before_any_bring() {
    let dir = tempfile::tempdir().unwrap();
    let (mut slide, _) = Slide::build(CpuDevice::new(), dir.path(), loaded(N)).unwrap();
    let released = tiny_plan(N, E, D, F, Dtype::Bf16, ExpertMode::Released);
    let held = tiny_plan(N, E, D, F, Dtype::Bf16, ExpertMode::Held);
    let x = input(5);
    let fetches = |s: &Slide<CpuDevice>| s.stats().fetches;

    // the body's layer count is the cache's, never the shorter of the two
    let mut short = Body::new(N - 1);
    let e = slide.forward_backward(&mut short, x.clone(), |y| seed(y), &Step { plan: &released, free: &plenty }).unwrap_err();
    assert!(matches!(e, SlideError::LayerCount { body: 2, cache: 3 }), "{e}");
    let mut long = Body::new(N + 1);
    assert!(matches!(
        slide.forward_backward(&mut long, x.clone(), |y| seed(y), &Step { plan: &released, free: &plenty }).unwrap_err(),
        SlideError::LayerCount { body: 4, cache: 3 }
    ));

    let mut body = Body::new(N);
    // a plan for held experts while the slide is released, and the reverse
    let e = slide.forward_backward(&mut body, x.clone(), |y| seed(y), &Step { plan: &held, free: &plenty }).unwrap_err();
    assert!(matches!(e, SlideError::ModeMismatch { plan: ExpertMode::Held, held: false }), "{e}");

    // a plan over its limit (§4c): the seat's peak leaves less than the plan needs
    let mut over = released.clone();
    over.seat_peak = plan::POOL_BYTES - over.peak() + 1;
    let e = slide.forward_backward(&mut body, x.clone(), |y| seed(y), &Step { plan: &over, free: &plenty }).unwrap_err();
    assert!(matches!(e, SlideError::Plan(PlanError::OverLimit { .. })), "{e}");

    // a plan that counts fewer expert bytes than the cache's modules need (one module counted, two out with the read ahead)
    let mut under = released.clone();
    under.experts_bytes = slide.module_bytes(0).unwrap();
    let e = slide.forward_backward(&mut body, x.clone(), |y| seed(y), &Step { plan: &under, free: &plenty }).unwrap_err();
    assert!(matches!(e, SlideError::PlanUndercounts { .. }), "{e}");
    assert!(e.to_string().contains("1 resident + 1 prefetched"), "{e}");
    assert_eq!(fetches(&slide), 0, "nothing was brought for a refused step");

    // the floor (R19): under 8 GiB free at the forward, nothing brought; at the backward, the step stops whole there
    let low = || Some(plan::SEGMENT_FLOOR_BYTES - 1);
    let e = slide.forward_backward(&mut body, x.clone(), |y| seed(y), &Step { plan: &released, free: &low }).unwrap_err();
    assert!(matches!(e, SlideError::Plan(PlanError::UnderFloor { ref at, .. }) if at == "forward"), "{e}");
    assert_eq!(fetches(&slide), 0);
    assert_eq!(slide.take_marks(), vec![Mark { at: "forward", free: low() }]);
    let reads = std::cell::Cell::new(0u32);
    let falls = || {
        reads.set(reads.get() + 1);
        if reads.get() == 1 {
            plenty()
        } else {
            low()
        }
    };
    let e = slide.forward_backward(&mut body, x.clone(), |y| seed(y), &Step { plan: &released, free: &falls }).unwrap_err();
    assert!(matches!(e, SlideError::Plan(PlanError::UnderFloor { ref at, .. }) if at == "backward"), "{e}");
    assert_eq!(fetches(&slide), N as u64, "the forward ran, the backward was refused at its segment");
    assert_eq!((slide.device().live_bytes(), slide.out_now()), (0, 0));
    assert_eq!(slide.take_marks().iter().map(|m| m.at).collect::<Vec<_>>(), ["forward", "backward"]);

    // and the same slide, the same plan, room on the box: the step runs and marks both segments
    slide.forward_backward(&mut body, x, |y| seed(y), &Step { plan: &released, free: &plenty }).unwrap();
    assert_eq!(slide.take_marks().len(), 2);
}

#[test]
fn released_reads_free_again_before_it_holds_again() {
    let dir = tempfile::tempdir().unwrap();
    let (mut slide, _) = Slide::build(CpuDevice::new(), dir.path(), loaded(2)).unwrap();
    slide.hold(plenty()).unwrap();
    // the seat took the box while the block ran: the read after it is under the floor, so the hold is refused
    let seat_up = std::cell::Cell::new(false);
    let free = || if seat_up.get() { Some(plan::SEGMENT_FLOOR_BYTES - 1) } else { plenty() };
    let e = slide
        .released(free, |s| {
            assert!(!s.is_held());
            seat_up.set(true);
            Ok(())
        })
        .unwrap_err();
    assert!(matches!(e, SlideError::Plan(PlanError::UnderFloor { .. })), "{e}");
    assert!(!slide.is_held());
    assert_eq!(slide.device().live_bytes(), 0);
    // the seat let go: the next read finds room and the hold is made
    seat_up.set(false);
    slide.held(free, |s| {
        assert!(s.is_held());
        Ok(())
    })
    .unwrap();
}

#[test]
fn a_half_module_is_refused() {
    let dir = tempfile::tempdir().unwrap();
    let mut half = loaded(3);
    half.remove(3); // layer 1's down_proj
    let e = Slide::<CpuDevice>::build(CpuDevice::new(), dir.path(), half).err().unwrap();
    assert!(matches!(&e, SlideError::HalfModule(m, t) if m == "layers.1.experts" && t == "down_proj"), "{e}");
    // a tensor of another name in an expert module is not the model's to slide
    let mut other = loaded(1);
    other[0].name = "up_proj".into();
    assert!(matches!(Slide::<CpuDevice>::build(CpuDevice::new(), dir.path(), other).err().unwrap(), SlideError::BadName(_)));
}

#[test]
fn layer_order_by_number_sorted_keys_map_to_their_layers() {
    let dir = tempfile::tempdir().unwrap();
    let n = 12;
    let ld = loaded(n);
    let x = input(13);
    let mut body = Body::damped(n, 64.0);
    let want = reference(&mut body, &ld, &x);

    // the loader hands them in the order a sorted name list has them: layers.0, layers.1, layers.10, layers.11, layers.2 ..
    let mut sorted = clone_loaded(&ld);
    sorted.sort_by(|a, b| format!("{}.{}", a.module, a.name).cmp(&format!("{}.{}", b.module, b.name)));
    assert_eq!(sorted[4].module, "layers.10.experts", "the hand-in order is the string order");
    let (mut slide, _) = Slide::build(CpuDevice::new(), dir.path(), sorted).unwrap();
    for l in 0..n {
        assert_eq!(slide.module_name(l), Some(format!("layers.{l}.experts").as_str()));
    }
    // every layer's experts differ, so a module out of place would read other bits
    assert!(want.0.iter().all(|v| v.is_finite()) && want.2.iter().all(|g| g.iter().any(|v| *v != 0.0)));
    assert!(same(&run(&mut slide, &mut body, &x), &want), "module l is not layer l");

    assert_eq!(layer_of("layers.10.experts"), Some(10));
    assert_eq!(layer_of("model.layers.2.mlp.experts"), Some(2));
    assert_eq!(layer_of("layers.x.experts"), None);
    assert_eq!(layer_of("layers.01.experts"), None);
    assert_eq!(layer_of("experts"), None);

    // a layer missing, a name with no layer, two modules claiming one layer: refused
    let gap: Vec<_> = clone_loaded(&ld).into_iter().filter(|t| t.module != "layers.4.experts").collect();
    let e = Slide::<CpuDevice>::build(CpuDevice::new(), &dir.path().join("gap"), gap).err().unwrap();
    assert!(e.to_string().contains("layer 4 has no expert module"), "{e}");
    let mut nameless = loaded(1);
    for t in &mut nameless {
        t.module = "experts".into();
    }
    assert!(matches!(Slide::<CpuDevice>::build(CpuDevice::new(), &dir.path().join("nl"), nameless).err().unwrap(), SlideError::BadName(_)));
    let mut twice = loaded(1);
    let mut again = loaded(1);
    for t in &mut again {
        t.module = "model.layers.0.experts".into();
    }
    twice.extend(again);
    let e = Slide::<CpuDevice>::build(CpuDevice::new(), &dir.path().join("tw"), twice).err().unwrap();
    assert!(e.to_string().contains("both claim layer 0"), "{e}");
}
