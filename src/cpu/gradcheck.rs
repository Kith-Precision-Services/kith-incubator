//! Finite-difference gradient checks for every op of the fixed set, on the f64 reference through the tape,
//! plus the f32 reference read against f64 and the storage dtypes read for rounding.
//!
//! The loss is `L = sum_i r_i y_i` over the finite `y_i`, for a fixed random `r` seeded whole through
//! `Tape::backward` (every position, the masked ones too, so a grad leaking through an unseen position shows);
//! each wanted input's analytic grad is read against central differences in f64, element by element:
//! `|a - n| <= RTOL * max(|a|, |n|) + ATOL`.

use std::rc::Rc;

use crate::core::{DType, Device, Life, MaskKind, Op, Tape, Tensor};

use super::device::CpuDevice;

/// Per-element relative bar; central differences at h = 1e-6 in f64 read ~1e-9 true.
const RTOL: f64 = 1e-5;
/// The floor under it, so an element whose true grad is ~0 is read absolutely.
const ATOL: f64 = 1e-7;

pub(crate) fn vals(n: usize, seed: u64) -> Vec<f64> {
    let mut s = seed
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407)
        | 1;
    (0..n)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            (s % 2001) as f64 / 1000.0 - 1.0
        })
        .collect()
}

/// Forward on the f64 reference; returns `(y, grads)` with grads for the wanted inputs when `seed` is given.
fn eval(
    op: &Op,
    shapes: &[Vec<usize>],
    data: &[Vec<f64>],
    want: &[bool],
    seed: Option<&[f64]>,
) -> (Vec<f64>, Vec<Option<Vec<f64>>>) {
    let mut t = Tape::new(CpuDevice::<f64>::new());
    let ins: Vec<Tensor> = shapes
        .iter()
        .zip(data)
        .zip(want)
        .enumerate()
        .map(|(i, ((s, d), &w))| {
            t.leaf(&format!("in{i}"), s, DType::F32, d, Life::Step, w)
                .unwrap()
        })
        .collect();
    let refs: Vec<&Tensor> = ins.iter().collect();
    let y = t.op(op.clone(), &refs).unwrap();
    let yv = t.read(&y).unwrap();
    let mut grads = vec![None; ins.len()];
    if let Some(seed) = seed {
        t.backward(&y, Some(seed)).unwrap();
        for (i, x) in ins.iter().enumerate() {
            if want[i] {
                grads[i] = Some(t.read(&t.grad(x).unwrap()).unwrap());
            }
        }
    }
    t.end_step().unwrap();
    assert_eq!(
        t.dev.arena().live_bytes(),
        0,
        "{} left bytes live",
        op.name()
    );
    (yv, grads)
}

fn loss(y: &[f64], r: &[f64]) -> f64 {
    // a masked -inf is a constant of the input, so it carries no term (never r * -inf)
    y.iter()
        .zip(r)
        .filter(|(y, _)| y.is_finite())
        .map(|(a, b)| a * b)
        .sum()
}

/// Check every wanted input of `op` at `data` (random when `None`); `Err` names the first element off the bar.
pub(crate) fn try_check(
    op: &Op,
    shapes: &[Vec<usize>],
    want: &[bool],
    data: Option<Vec<Vec<f64>>>,
) -> Result<(), String> {
    let data = data.unwrap_or_else(|| {
        shapes
            .iter()
            .enumerate()
            .map(|(i, s)| vals(s.iter().product(), 11 + i as u64))
            .collect()
    });
    let (y0, _) = eval(op, shapes, &data, want, None);
    let r = vals(y0.len(), 97);
    let (_, grads) = eval(op, shapes, &data, want, Some(&r));
    let h = 1e-6;
    for (i, g) in grads.iter().enumerate() {
        let Some(g) = g else { continue };
        if g.iter().any(|v| !v.is_finite()) {
            return Err(format!("{} input {i}: grad not finite {g:?}", op.name()));
        }
        if !g.iter().any(|v| *v != 0.0) {
            return Err(format!("{} input {i}: grad all zero", op.name()));
        }
        for j in 0..g.len() {
            let mut dp = data.clone();
            dp[i][j] += h;
            let lp = loss(&eval(op, shapes, &dp, want, None).0, &r);
            let mut dm = data.clone();
            dm[i][j] -= h;
            let lm = loss(&eval(op, shapes, &dm, want, None).0, &r);
            let num = (lp - lm) / (2.0 * h);
            let bar = RTOL * g[j].abs().max(num.abs()) + ATOL;
            if (g[j] - num).abs() > bar {
                return Err(format!(
                    "{} input {i} element {j}: analytic {:e} numeric {num:e} (bar {bar:e})",
                    op.name(),
                    g[j]
                ));
            }
        }
    }
    Ok(())
}

fn check(op: Op, shapes: &[Vec<usize>], want: &[bool], data: Option<Vec<Vec<f64>>>) {
    if let Err(e) = try_check(&op, shapes, want, data) {
        panic!("{e}");
    }
}

fn ids(v: &[u32]) -> Rc<[u32]> {
    Rc::from(v.to_vec())
}

#[test]
fn grad_matmul_all_transposes() {
    for (ta, tb) in [(false, false), (true, false), (false, true), (true, true)] {
        let a = if ta { vec![4, 3] } else { vec![3, 4] };
        let b = if tb { vec![5, 4] } else { vec![4, 5] };
        check(Op::Matmul { ta, tb }, &[a, b], &[true, true], None);
    }
}

#[test]
fn grad_bmm() {
    check(
        Op::Bmm {
            ta: false,
            tb: true,
        },
        &[vec![2, 3, 4], vec![2, 5, 4]],
        &[true, true],
        None,
    );
    check(
        Op::Bmm {
            ta: true,
            tb: false,
        },
        &[vec![2, 4, 3], vec![2, 4, 2]],
        &[true, true],
        None,
    );
}

#[test]
fn grad_grouped_matmul() {
    let e = ids(&[2, 0, 2, 1, 0]);
    check(
        Op::GroupedMatmul {
            ids: e.clone(),
            tw: false,
        },
        &[vec![5, 3], vec![3, 3, 4]],
        &[true, true],
        None,
    );
    check(
        Op::GroupedMatmul { ids: e, tw: true },
        &[vec![5, 3], vec![3, 4, 3]],
        &[true, true],
        None,
    );
}

#[test]
fn grad_add_mul_broadcast() {
    check(Op::Add, &[vec![2, 3, 4], vec![3, 4]], &[true, true], None);
    check(Op::Mul, &[vec![2, 3, 4], vec![4]], &[true, true], None);
    check(Op::Mul, &[vec![3, 4], vec![3, 4]], &[true, true], None);
}

#[test]
fn grad_scale_silu_softcap() {
    check(Op::Scale(-0.75), &[vec![3, 4]], &[true], None);
    check(
        Op::Silu,
        &[vec![3, 4]],
        &[true],
        Some(vec![vals(12, 3).iter().map(|v| v * 4.0).collect()]),
    );
    check(
        Op::Softcap { cap: 1.5 },
        &[vec![3, 4]],
        &[true],
        Some(vec![vals(12, 4).iter().map(|v| v * 3.0).collect()]),
    );
}

#[test]
fn grad_l2_clip() {
    // rows of norm about 1.2 to 3.5 against a threshold of 2: some clipped, some passed through whole
    let x: Vec<f64> = vals(24, 5).iter().enumerate().map(|(i, v)| v * (1.0 + (i / 6) as f64)).collect();
    check(Op::L2Clip { thr: 2.0, eps: 1e-6 }, &[vec![4, 6]], &[true], Some(vec![x]));
}

#[test]
fn grad_sum_norm() {
    // positive rows, as its sigmoid scores are
    let s: Vec<f64> = vals(12, 6).iter().map(|v| 1.1 + v).collect();
    check(Op::SumNorm { eps: 1e-20 }, &[vec![3, 4]], &[true], Some(vec![s]));
}

#[test]
fn l2_clip_reads_as_its_definition() {
    let mut t = Tape::new(CpuDevice::<f64>::new());
    let x = t.input("x", &[3, 2], DType::F32, &[3.0, 4.0, 0.3, 0.4, 0.6, 0.8]).unwrap();
    let y = t.op(Op::L2Clip { thr: 1.0, eps: 0.0 }, &[&x]).unwrap();
    // row 0 has norm 5: scaled to norm 1; row 1 has norm 0.5: untouched; row 2 sits at the threshold: untouched
    let near = |a: Vec<f64>, b: &[f64]| a.iter().zip(b).all(|(x, y)| (x - y).abs() < 1e-15);
    assert!(near(t.read(&y).unwrap(), &[0.6, 0.8, 0.3, 0.4, 0.6, 0.8]));
    t.end_step().unwrap();
}

#[test]
fn l2_clip_leaves_a_zero_row_whole() {
    let mut t = Tape::new(CpuDevice::<f64>::new());
    let x = t.input("x", &[1, 3], DType::F32, &[0.0, 0.0, 0.0]).unwrap();
    let y = t.op(Op::L2Clip { thr: 1.0, eps: 1e-6 }, &[&x]).unwrap();
    assert_eq!(t.read(&y).unwrap(), vec![0.0, 0.0, 0.0]);
    t.end_step().unwrap();
}

#[test]
fn l2_clip_zero_row_backward_finite() {
    // through the tape: a zero row among clipped rows keeps its grad whole and finite
    let mut t = Tape::new(CpuDevice::<f64>::new());
    let x = t
        .leaf(
            "x",
            &[2, 3],
            DType::F32,
            &[0.0, 0.0, 0.0, 3.0, 4.0, 0.0],
            Life::Step,
            true,
        )
        .unwrap();
    let y = t.op(Op::L2Clip { thr: 1.0, eps: 1e-6 }, &[&x]).unwrap();
    t.backward(&y, Some(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0])).unwrap();
    let g = t.read(&t.grad(&x).unwrap()).unwrap();
    t.end_step().unwrap();
    assert!(g.iter().all(|v| v.is_finite()), "{g:?}");
    assert_eq!(&g[..3], &[1.0, 2.0, 3.0]);
    // past the tape's validator, the kernel itself still never reads a zero norm as a divisor
    for (thr, eps) in [(1.0, 1e-6), (1e-6, 1e-6), (1e-7, 1e-6), (1.0, 0.0)] {
        let op = Op::L2Clip { thr, eps };
        let g = super::kernels::backward::<f64>(
            &op,
            &[(&[0.0, 0.0, 0.0, 0.0][..], &[2, 2][..])],
            &[1.0, 2.0, 3.0, 4.0],
            &[true],
            None,
        );
        let dx = g[0].as_ref().unwrap();
        assert!(dx.iter().all(|v| v.is_finite()), "thr {thr} eps {eps}: {dx:?}");
    }
}

#[test]
fn sum_norm_reads_as_its_definition() {
    let mut t = Tape::new(CpuDevice::<f64>::new());
    let s = t.input("s", &[1, 4], DType::F32, &[1.0, 2.0, 3.0, 4.0]).unwrap();
    let z = t.op(Op::SumNorm { eps: 0.0 }, &[&s]).unwrap();
    let near = |a: Vec<f64>, b: &[f64]| a.iter().zip(b).all(|(x, y)| (x - y).abs() < 1e-15);
    assert!(near(t.read(&z).unwrap(), &[0.1, 0.2, 0.3, 0.4]));
    t.end_step().unwrap();
}

#[test]
fn sum_norm_zero_row_guarded() {
    // a row that sums to -eps divides by zero: the device names it, forward and backward, and writes nothing
    let rows = [
        (vec![0.0, 0.0, 0.0], 0.0),
        (vec![1.0, -1.0, 0.0], 0.0),
        (vec![0.25, -0.75, 0.0], 0.5),
        (vec![f64::NAN, 1.0, 2.0], 1e-2),
    ];
    for (row, eps) in rows {
        let mut t = Tape::new(CpuDevice::<f64>::new());
        let x = t.leaf("x", &[1, 3], DType::F32, &row, Life::Step, true).unwrap();
        let err = t.op(Op::SumNorm { eps }, &[&x]).expect_err("a zero divisor must be refused");
        let why = err.to_string();
        assert!(why.contains("sum_norm") && why.contains("row 0"), "{why}");
    }
    // a good row beside the bad one: the bad row is still named by its index
    let mut t = Tape::new(CpuDevice::<f64>::new());
    let x = t.input("x", &[2, 2], DType::F32, &[1.0, 3.0, 2.0, -2.0]).unwrap();
    let why = t.op(Op::SumNorm { eps: 0.0 }, &[&x]).unwrap_err().to_string();
    assert!(why.contains("row 1"), "{why}");
    // the one check the device runs before forward and backward alike reads the rows as the kernels would
    let ins = [(&[1.0, -1.0][..], &[1, 2][..])];
    assert!(super::kernels::check_inputs::<f64>(&Op::SumNorm { eps: 0.0 }, &ins).is_err());
    // positive rows pass untouched
    let ok = [(&[1.0, 3.0][..], &[1, 2][..])];
    assert!(super::kernels::check_inputs::<f64>(&Op::SumNorm { eps: 0.0 }, &ok).is_ok());
    assert!(super::kernels::check_inputs::<f64>(&Op::L2Clip { thr: 1.0, eps: 0.0 }, &ins).is_ok());
}

#[test]
fn l2_clip_and_sum_norm_refuse_an_empty_last_dim() {
    let mut t = Tape::new(CpuDevice::<f64>::new());
    let x = t.input("x", &[2, 0], DType::F32, &[]).unwrap();
    assert!(t.op(Op::L2Clip { thr: 1.0, eps: 1e-6 }, &[&x]).is_err());
    assert!(t.op(Op::SumNorm { eps: 1e-20 }, &[&x]).is_err());
}

#[test]
fn grad_rms_norm() {
    check(Op::RmsNorm { eps: 1e-5 }, &[vec![3, 6]], &[true], None);
}

#[test]
fn grad_softmax_sink() {
    check(Op::SoftmaxSink, &[vec![2, 3, 5]], &[true], None);
    check(
        Op::SoftmaxSink,
        &[vec![2, 3, 5], vec![2]],
        &[true, true],
        None,
    );
}

#[test]
fn grad_rope() {
    let pos: Rc<[i64]> = Rc::from(vec![0i64, 3, 7]);
    check(
        Op::Rope {
            pos: pos.clone(),
            theta: 10000.0,
            neox: true,
        },
        &[vec![3, 2, 6]],
        &[true],
        None,
    );
    check(
        Op::Rope {
            pos,
            theta: 500.0,
            neox: false,
        },
        &[vec![3, 2, 6]],
        &[true],
        None,
    );
}

#[test]
fn grad_get_rows_scatter_add() {
    let r = ids(&[3, 0, 3, 1]);
    check(Op::GetRows { ids: r.clone() }, &[vec![5, 3]], &[true], None);
    check(
        Op::ScatterAdd { ids: r },
        &[vec![5, 3], vec![4, 3]],
        &[true, true],
        None,
    );
}

#[test]
fn grad_conv_short() {
    check(
        Op::ConvShort,
        &[vec![6, 3], vec![3, 4]],
        &[true, true],
        None,
    );
}

#[test]
fn grad_log_softmax_chunked() {
    check(Op::LogSoftmax { chunk: 2 }, &[vec![5, 7]], &[true], None);
}

#[test]
fn grad_mask_kinds() {
    check(
        Op::Mask {
            kind: MaskKind::Causal { offset: 1 },
        },
        &[vec![2, 3, 4]],
        &[true],
        None,
    );
    check(
        Op::Mask {
            kind: MaskKind::Sliding {
                window: 2,
                offset: 0,
            },
        },
        &[vec![4, 4]],
        &[true],
        None,
    );
    let (op, shapes) = mask_keep_case();
    check(op, &shapes, &[true], None);
}

pub(crate) fn mask_keep_case() -> (Op, Vec<Vec<usize>>) {
    let bits: Rc<[bool]> = Rc::from((0..12).map(|i| i % 3 != 1).collect::<Vec<_>>());
    (
        Op::Mask {
            kind: MaskKind::Keep(bits),
        },
        vec![vec![3, 4]],
    )
}

pub(crate) fn lean_head_case(cap: Option<f64>) -> (Op, Vec<Vec<usize>>) {
    (
        Op::LeanHead {
            targets: ids(&[6, 0, 3, 3, 1]),
            chunk: 2,
            cap,
        },
        vec![vec![5, 3], vec![7, 3]],
    )
}

pub(crate) fn gather_case() -> (Op, Vec<Vec<usize>>) {
    (
        Op::GatherTarget {
            ids: ids(&[5, 0, 2, 2]),
        },
        vec![vec![4, 6]],
    )
}

#[test]
fn grad_reshape_permute() {
    check(
        Op::Reshape {
            shape: Rc::from(vec![4usize, 3, 2]),
        },
        &[vec![2, 3, 4]],
        &[true],
        None,
    );
    for perm in [vec![2usize, 0, 1], vec![1, 0, 2], vec![0, 2, 1]] {
        check(
            Op::Permute {
                perm: Rc::from(perm),
            },
            &[vec![2, 3, 4]],
            &[true],
            None,
        );
    }
}

#[test]
fn grad_sigmoid_gather_target() {
    check(
        Op::Sigmoid,
        &[vec![3, 4]],
        &[true],
        Some(vec![vals(12, 9).iter().map(|v| v * 4.0).collect()]),
    );
    let (op, shapes) = gather_case();
    check(op, &shapes, &[true], None);
}

#[test]
fn grad_layer_norm_gelu_abs() {
    check(Op::LayerNorm { eps: 1e-5 }, &[vec![3, 5]], &[true], None);
    // GELU over its whole bend, -4 .. 4
    check(
        Op::Gelu,
        &[vec![3, 4]],
        &[true],
        Some(vec![vals(12, 41).iter().map(|v| v * 4.0).collect()]),
    );
    check(Op::Abs, &[vec![3, 4]], &[true], None);
}

#[test]
fn grad_concat_mean_rows() {
    check(Op::Concat, &[vec![2, 3, 2], vec![2, 3, 4]], &[true, true], None);
    check(Op::MeanRows, &[vec![2, 3, 4]], &[true], None);
    check(Op::MeanRows, &[vec![5, 3]], &[true], None);
}

/// E3's L3: causal attention as one op, every input's grad, at T = 1 and at an odd T; and read bit for bit against the
/// composition it stands for (Bmm, Scale, Mask(Causal 0), SoftmaxSink, Bmm) on the f32 and f64 references, values and grads.
#[test]
fn grad_attention_and_it_reads_as_its_composition() {
    let scale = 0.35;
    check(Op::Attention { scale }, &vec![vec![2, 5, 3]; 3], &[true, true, true], None);
    // T = 1: one key, p = 1, so q and k take no grad (all zero is the truth there); v takes the whole of g
    check(Op::Attention { scale }, &vec![vec![3, 1, 4]; 3], &[false, false, true], None);
    check(Op::Attention { scale }, &vec![vec![1, 6, 2]; 3], &[false, true, false], None);
    for (h, t, d) in [(2usize, 7usize, 5usize), (3, 1, 4), (1, 33, 8)] {
        let data: Vec<Vec<f64>> = (0..3).map(|i| vals(h * t * d, 70 + i).iter().map(|v| v * 2.0).collect()).collect();
        let seed = vals(h * t * d, 9);
        macro_rules! both {
            ($r:ty) => {{
                let run = |fused: bool| {
                    let mut tp = Tape::new(CpuDevice::<$r>::new());
                    let ins: Vec<Tensor> = (0..3).map(|i| tp.leaf(&format!("in{i}"), &[h, t, d], DType::F32, &data[i], Life::Step, true).unwrap()).collect();
                    let y = if fused {
                        tp.op(Op::Attention { scale }, &[&ins[0], &ins[1], &ins[2]]).unwrap()
                    } else {
                        let s = tp.op(Op::Bmm { ta: false, tb: true }, &[&ins[0], &ins[1]]).unwrap();
                        let s = tp.op(Op::Scale(scale), &[&s]).unwrap();
                        let s = tp.op(Op::Mask { kind: MaskKind::Causal { offset: 0 } }, &[&s]).unwrap();
                        let p = tp.op(Op::SoftmaxSink, &[&s]).unwrap();
                        tp.op(Op::Bmm { ta: false, tb: false }, &[&p, &ins[2]]).unwrap()
                    };
                    let yv = tp.read(&y).unwrap();
                    tp.backward(&y, Some(&seed)).unwrap();
                    let gs: Vec<Vec<f64>> = ins.iter().map(|x| tp.read(&tp.grad(x).unwrap()).unwrap()).collect();
                    (yv, gs)
                };
                let (a, b) = (run(true), run(false));
                assert_eq!(a.0, b.0, "{} attention [{h},{t},{d}]: values", stringify!($r));
                for i in 0..3 {
                    assert_eq!(a.1[i], b.1[i], "{} attention [{h},{t},{d}]: grad {i}", stringify!($r));
                }
            }};
        }
        both!(f32);
        both!(f64);
    }
    // refusals: a bad scale, unequal shapes, a rank that is not 3, an empty T, two inputs
    let (a, b, r2, e): (&[usize], &[usize], &[usize], &[usize]) = (&[1, 2, 3], &[1, 3, 3], &[2, 3], &[1, 0, 3]);
    assert!(Op::Attention { scale: 0.0 }.out_shape(&[a, a, a]).is_err());
    assert!(Op::Attention { scale: f64::NAN }.out_shape(&[a, a, a]).is_err());
    assert!(Op::Attention { scale: 1.0 }.out_shape(&[a, b, a]).is_err());
    assert!(Op::Attention { scale: 1.0 }.out_shape(&[r2, r2, r2]).is_err());
    assert!(Op::Attention { scale: 1.0 }.out_shape(&[e, e, e]).is_err());
    assert!(Op::Attention { scale: 1.0 }.out_shape(&[a, a]).is_err());
    assert_eq!(Op::Attention { scale: 1.0 }.out_shape(&[a, a, a]).unwrap(), vec![1, 2, 3]);
}

/// erf against Python's math.erf (libm), on both sides of the series/fraction seam at 2 and in both tails.
#[test]
fn erf_reads_libm() {
    let pts = [
        (0.0f64, 0.0f64),
        (1e-08f64, 1.1283791670955126e-08f64),
        (0.3f64, 0.32862675945912734f64),
        (0.5f64, 0.5204998778130465f64),
        (1.0f64, 0.8427007929497148f64),
        (1.5f64, 0.9661051464753108f64),
        (2.0f64, 0.9953222650189527f64),
        (2.9999f64, 0.9999778955735179f64),
        (1.9999f64, 0.9953201979070294f64),
        (2.0001f64, 0.9953243313041966f64),
        (2.5f64, 0.999593047982555f64),
        (3.0f64, 0.9999779095030015f64),
        (3.5f64, 0.9999992569016276f64),
        (4.0f64, 0.9999999845827421f64),
        (5.5f64, 0.9999999999999927f64),
        (-0.7f64, -0.6778011938374184f64),
        (-3.2f64, -0.9999939742388482f64),
        (27.0f64, 1.0f64),
    ];
    for (x, want) in pts {
        let got = crate::cpu::kernels::erf(x);
        assert!((got - want).abs() <= 2e-15 * (1.0 + want.abs()), "erf({x}) = {got}, libm {want}");
    }
}

/// The pieces read as their definitions: LayerNorm is a zero-mean unit-variance row, Concat keeps every value in
/// place, MeanRows is the plain mean, Abs is |x|.
#[test]
fn nano_ops_read_as_their_definitions() {
    let mut t = Tape::new(CpuDevice::<f64>::new());
    let xv = [1.0, -2.0, 0.5, 4.0, 3.0, 3.0, -1.0, 0.0];
    let x = t.leaf("x", &[2, 4], DType::F32, &xv, Life::Step, true).unwrap();
    let ln_t = t.op(Op::LayerNorm { eps: 0.0 }, &[&x]).unwrap();
    let ln = t.read(&ln_t).unwrap();
    for row in ln.chunks(4) {
        let m: f64 = row.iter().sum::<f64>() / 4.0;
        let v: f64 = row.iter().map(|a| (a - m) * (a - m)).sum::<f64>() / 4.0;
        assert!(m.abs() < 1e-12 && (v - 1.0).abs() < 1e-12, "layer_norm row {row:?}");
    }
    let y = t.leaf("y", &[2, 1], DType::F32, &[7.0, 8.0], Life::Step, true).unwrap();
    let c_t = t.op(Op::Concat, &[&x, &y]).unwrap();
    let c = t.read(&c_t).unwrap();
    assert_eq!(c, vec![1.0, -2.0, 0.5, 4.0, 7.0, 3.0, 3.0, -1.0, 0.0, 8.0]);
    let m_t = t.op(Op::MeanRows, &[&x]).unwrap();
    let m = t.read(&m_t).unwrap();
    assert_eq!(m, vec![2.0, 0.5, -0.25, 2.0]);
    let a_t = t.op(Op::Abs, &[&x]).unwrap();
    let a = t.read(&a_t).unwrap();
    assert_eq!(a, xv.iter().map(|v: &f64| v.abs()).collect::<Vec<_>>());
    assert!(Op::Concat.out_shape(&[&[2, 4], &[3, 1]]).is_err());
    assert!(Op::MeanRows.out_shape(&[&[4]]).is_err());
    assert!(Op::MeanRows.out_shape(&[&[2, 3, 0]]).is_err(), "an empty row is refused");
    assert!(Op::Concat.out_shape(&[&[3, 0], &[3, 5]]).is_err() && Op::Concat.out_shape(&[&[3, 5], &[3, 0]]).is_err(), "an empty side is refused");
    assert!(Op::LayerNorm { eps: -1.0 }.out_shape(&[&[2, 4]]).is_err());
}

#[test]
fn grad_lean_head() {
    for cap in [None, Some(1.5)] {
        let (op, shapes) = lean_head_case(cap);
        check(op, &shapes, &[true, true], None);
    }
    // the chunk walks the head a slab at a time and never changes a bit
    let read = |chunk: usize| {
        let mut t = Tape::new(CpuDevice::<f32>::new());
        let h = t
            .leaf("h", &[5, 3], DType::F32, &vals(15, 1), Life::Step, true)
            .unwrap();
        let w = t
            .leaf("w", &[7, 3], DType::F32, &vals(21, 2), Life::Step, true)
            .unwrap();
        let op = Op::LeanHead {
            targets: ids(&[6, 0, 3, 3, 1]),
            chunk,
            cap: Some(1.5),
        };
        let y = t.op(op, &[&h, &w]).unwrap();
        t.backward(&y, Some(&vals(5, 3))).unwrap();
        (
            t.read(&y).unwrap(),
            t.read(&t.grad(&h).unwrap()).unwrap(),
            t.read(&t.grad(&w).unwrap()).unwrap(),
        )
    };
    let whole = read(5);
    for c in [1, 2, 3, 100] {
        assert_eq!(read(c), whole, "chunk {c}");
    }
}

/// The lean head reads as its parts: matmul (w transposed), softcap, log-softmax, gather; value and grads.
#[test]
fn lean_head_reads_as_its_parts() {
    let (h, w) = (vals(15, 4), vals(21, 5));
    let seed = vals(5, 6);
    let tg = ids(&[6, 0, 3, 3, 1]);
    let mut t = Tape::new(CpuDevice::<f64>::new());
    let ht = t
        .leaf("h", &[5, 3], DType::F32, &h, Life::Step, true)
        .unwrap();
    let wt = t
        .leaf("w", &[7, 3], DType::F32, &w, Life::Step, true)
        .unwrap();
    let a = t
        .op(
            Op::Matmul {
                ta: false,
                tb: true,
            },
            &[&ht, &wt],
        )
        .unwrap();
    let c = t.op(Op::Softcap { cap: 1.5 }, &[&a]).unwrap();
    let l = t.op(Op::LogSoftmax { chunk: 5 }, &[&c]).unwrap();
    let y = t.op(Op::GatherTarget { ids: tg.clone() }, &[&l]).unwrap();
    t.backward(&y, Some(&seed)).unwrap();
    let parts = (
        t.read(&y).unwrap(),
        t.read(&t.grad(&ht).unwrap()).unwrap(),
        t.read(&t.grad(&wt).unwrap()).unwrap(),
    );
    let mut t = Tape::new(CpuDevice::<f64>::new());
    let ht = t
        .leaf("h", &[5, 3], DType::F32, &h, Life::Step, true)
        .unwrap();
    let wt = t
        .leaf("w", &[7, 3], DType::F32, &w, Life::Step, true)
        .unwrap();
    let op = Op::LeanHead {
        targets: tg,
        chunk: 2,
        cap: Some(1.5),
    };
    let y = t.op(op, &[&ht, &wt]).unwrap();
    t.backward(&y, Some(&seed)).unwrap();
    let lean = (
        t.read(&y).unwrap(),
        t.read(&t.grad(&ht).unwrap()).unwrap(),
        t.read(&t.grad(&wt).unwrap()).unwrap(),
    );
    let close = |a: &[f64], b: &[f64]| a.iter().zip(b).all(|(x, y)| (x - y).abs() <= 1e-12);
    assert!(close(&parts.0, &lean.0), "value");
    assert!(close(&parts.1, &lean.1), "dh");
    assert!(close(&parts.2, &lean.2), "dw");
}

#[test]
fn grad_masked_attention_scores_through_sink() {
    // mask then the sink softmax: the -inf positions read zero and stay zero in the grad
    let shapes = [vec![2, 3, 3]];
    let data = [vals(18, 5)];
    let mut t = Tape::new(CpuDevice::<f64>::new());
    let x = t
        .leaf("x", &shapes[0], DType::F32, &data[0], Life::Step, true)
        .unwrap();
    let s = t
        .leaf("s", &[2], DType::F32, &[0.3, -0.2], Life::Step, true)
        .unwrap();
    let m = t
        .op(
            Op::Mask {
                kind: MaskKind::Causal { offset: 0 },
            },
            &[&x],
        )
        .unwrap();
    let p = t.op(Op::SoftmaxSink, &[&m, &s]).unwrap();
    let pv = t.read(&p).unwrap();
    assert!(pv.iter().all(|v| v.is_finite()));
    assert_eq!(pv[1], 0.0);
    t.backward(&p, Some(&vals(18, 6))).unwrap();
    let gx = t.read(&t.grad(&x).unwrap()).unwrap();
    assert_eq!(gx[1], 0.0);
    assert!(t
        .read(&t.grad(&s).unwrap())
        .unwrap()
        .iter()
        .all(|v| *v != 0.0));
    t.end_step().unwrap();
    assert_eq!(t.dev.arena().live_bytes(), 0);
}

/// The f32 reference reads the f64 one within f32 rounding, forward and backward, for every op.
#[test]
fn f32_reference_reads_f64() {
    let cases: Vec<(Op, Vec<Vec<usize>>)> = vec![
        (
            Op::Matmul { ta: true, tb: true },
            vec![vec![4, 3], vec![5, 4]],
        ),
        (
            Op::Bmm {
                ta: false,
                tb: false,
            },
            vec![vec![2, 3, 4], vec![2, 4, 2]],
        ),
        (
            Op::GroupedMatmul {
                ids: ids(&[1, 0, 1]),
                tw: false,
            },
            vec![vec![3, 4], vec![2, 4, 3]],
        ),
        (Op::Add, vec![vec![3, 4], vec![4]]),
        (Op::Mul, vec![vec![3, 4], vec![4]]),
        (Op::Scale(2.5), vec![vec![3, 4]]),
        (Op::RmsNorm { eps: 1e-6 }, vec![vec![3, 4]]),
        (Op::Silu, vec![vec![3, 4]]),
        (Op::SoftmaxSink, vec![vec![4, 5], vec![2]]),
        (
            Op::Rope {
                pos: Rc::from(vec![1i64, 5]),
                theta: 1e4,
                neox: true,
            },
            vec![vec![2, 2, 4]],
        ),
        (
            Op::GetRows {
                ids: ids(&[2, 2, 0]),
            },
            vec![vec![3, 4]],
        ),
        (
            Op::ScatterAdd { ids: ids(&[1, 1]) },
            vec![vec![3, 4], vec![2, 4]],
        ),
        (Op::ConvShort, vec![vec![5, 3], vec![3, 3]]),
        (Op::Softcap { cap: 2.0 }, vec![vec![3, 4]]),
        (Op::LogSoftmax { chunk: 3 }, vec![vec![4, 6]]),
        (
            Op::Mask {
                kind: MaskKind::Causal { offset: 0 },
            },
            vec![vec![3, 3]],
        ),
        (
            Op::Reshape {
                shape: Rc::from(vec![2usize, 6]),
            },
            vec![vec![3, 4]],
        ),
        (
            Op::Permute {
                perm: Rc::from(vec![1usize, 2, 0]),
            },
            vec![vec![2, 3, 4]],
        ),
        (Op::Sigmoid, vec![vec![3, 4]]),
        (Op::L2Clip { thr: 0.8, eps: 1e-6 }, vec![vec![3, 4]]),
        (Op::SumNorm { eps: 1e-20 }, vec![vec![3, 4]]),
        (Op::LayerNorm { eps: 1e-5 }, vec![vec![3, 4]]),
        (Op::Gelu, vec![vec![3, 4]]),
        (Op::Abs, vec![vec![3, 4]]),
        (Op::Concat, vec![vec![3, 2], vec![3, 4]]),
        (Op::MeanRows, vec![vec![2, 3, 4]]),
        (Op::Attention { scale: 0.5 }, vec![vec![2, 4, 3]; 3]),
        gather_case(),
        lean_head_case(Some(30.0)),
    ];
    for (op, shapes) in cases {
        let data: Vec<Vec<f64>> = shapes
            .iter()
            .enumerate()
            .map(|(i, s)| vals(s.iter().product(), 31 + i as u64))
            .collect();
        let run = |f64ref: bool| -> (Vec<f64>, Vec<Vec<f64>>) {
            macro_rules! go {
                ($r:ty) => {{
                    let mut t = Tape::new(CpuDevice::<$r>::new());
                    let ins: Vec<Tensor> = shapes
                        .iter()
                        .zip(&data)
                        .enumerate()
                        .map(|(i, (s, d))| {
                            t.leaf(&format!("in{i}"), s, DType::F32, d, Life::Step, true)
                                .unwrap()
                        })
                        .collect();
                    let refs: Vec<&Tensor> = ins.iter().collect();
                    let y = t.op(op.clone(), &refs).unwrap();
                    let yv = t.read(&y).unwrap();
                    let seed: Vec<f64> = vals(yv.len(), 3)
                        .iter()
                        .zip(&yv)
                        .map(|(r, y)| if y.is_finite() { *r } else { 0.0 })
                        .collect();
                    t.backward(&y, Some(&seed)).unwrap();
                    let gs = ins
                        .iter()
                        .map(|x| t.read(&t.grad(x).unwrap()).unwrap())
                        .collect();
                    (yv, gs)
                }};
            }
            if f64ref {
                go!(f64)
            } else {
                go!(f32)
            }
        };
        let (y32, g32) = run(false);
        let (y64, g64) = run(true);
        let close = |a: &[f64], b: &[f64]| {
            a.iter()
                .zip(b)
                .all(|(x, y)| (x == y) || (x - y).abs() <= 1e-5 * (1.0 + y.abs()))
        };
        assert!(close(&y32, &y64), "{} forward", op.name());
        for (a, b) in g32.iter().zip(&g64) {
            assert!(close(a, b), "{} backward", op.name());
        }
    }
}

/// bf16 and f16 storage: each value reads back as its nearest representable, compute stays f32.
#[test]
fn storage_dtypes_round_on_write() {
    let mut t = Tape::new(CpuDevice::<f32>::new());
    let v = [1.0 + 1.0 / 512.0, 1.23456, -2.0e-3, 65504.0];
    let b = t.input("b", &[4], DType::BF16, &v).unwrap();
    let h = t.input("h", &[4], DType::F16, &v).unwrap();
    let f = t.input("f", &[4], DType::F32, &v).unwrap();
    let bv = t.read(&b).unwrap();
    let hv = t.read(&h).unwrap();
    for (i, &x) in v.iter().enumerate() {
        assert_eq!(bv[i], half::bf16::from_f64(x).to_f64());
        assert_eq!(hv[i], half::f16::from_f64(x).to_f64());
    }
    assert_eq!(t.read(&f).unwrap()[1], 1.23456f32 as f64);
    // a bf16 op output is rounded to bf16 on write; the arena counts 2 bytes an element
    let y = t.op(Op::Scale(1.0 / 3.0), &[&b]).unwrap();
    for (o, x) in t.read(&y).unwrap().iter().zip(&bv) {
        assert_eq!(
            *o,
            half::bf16::from_f32((*x as f32) * (1.0f32 / 3.0)).to_f64()
        );
    }
    assert_eq!(t.dev.arena().info(y.id).unwrap().bytes, 8);
    t.end_step().unwrap();
    assert_eq!(t.dev.arena().live_bytes(), 0);
}

/// The chunk walks the head a slab at a time and never changes a bit.
#[test]
fn log_softmax_chunk_changes_no_bit() {
    let data = vals(7 * 9, 21);
    let read = |chunk: usize| {
        let mut t = Tape::new(CpuDevice::<f32>::new());
        let x = t
            .leaf("x", &[7, 9], DType::F32, &data, Life::Step, true)
            .unwrap();
        let y = t.op(Op::LogSoftmax { chunk }, &[&x]).unwrap();
        t.backward(&y, Some(&vals(63, 22))).unwrap();
        (t.read(&y).unwrap(), t.read(&t.grad(&x).unwrap()).unwrap())
    };
    let whole = read(7);
    for c in [1, 2, 3, 100] {
        assert_eq!(read(c), whole);
    }
}

#[test]
fn gpt_oss_ops_gradcheck() {
    // ClampSwiGlu: values inside clamp AND beyond clamp edges (avoiding non-differentiable exact kink points)
    check(
        Op::ClampSwiGlu { gate_max: 7.0, up_lim: 7.0, alpha: 1.702 },
        &[vec![3, 7], vec![3, 7]],
        &[true, true],
        None,
    );
    // RopeTable: [T, H, D] with [T, D] cos_sin
    check(Op::RopeTable, &[vec![4, 3, 6], vec![4, 6]], &[true, true], None);
    // GroupedMatmulMxfp4: finite-diff dX against packed MXFP4 blocks
    let (e, n, k) = (3usize, 4usize, 32usize);
    let mut blocks = vec![0u8; e * n * (k / 32) * crate::inkling2::dequant::MXFP4_BLOCK_BYTES];
    for (i, b) in blocks.iter_mut().enumerate() {
        *b = if i % 17 == 0 { 126 } else { ((i * 37 + 11) & 0xff) as u8 };
    }
    let op = Op::GroupedMatmulMxfp4 { ids: ids(&[2, 0, 1, 2]), e, n, k };
    let xdata = vals(4 * k, 91);
    let seed = vals(4 * n, 92);
    let eval = |xv: &[f64]| -> f64 {
        let mut t = Tape::new(CpuDevice::<f64>::new());
        let x = t.input("x", &[4, k], DType::F32, xv).unwrap();
        let w = t.leaf_bytes("w", &blocks, Life::Persistent).unwrap();
        let y = t.op(op.clone(), &[&x, &w]).unwrap();
        t.read(&y).unwrap().iter().zip(&seed).map(|(a, b)| a * b).sum()
    };
    let mut t = Tape::new(CpuDevice::<f64>::new());
    let x = t.leaf("x", &[4, k], DType::F32, &xdata, Life::Step, true).unwrap();
    let w = t.leaf_bytes("w", &blocks, Life::Persistent).unwrap();
    let y = t.op(op.clone(), &[&x, &w]).unwrap();
    t.backward(&y, Some(&seed)).unwrap();
    let dx = t.read(&t.grad(&x).unwrap()).unwrap();
    let eps = 1e-6;
    for idx in 0..xdata.len() {
        let mut p = xdata.clone();
        p[idx] += eps;
        let mut m = xdata.clone();
        m[idx] -= eps;
        let num = (eval(&p) - eval(&m)) / (2.0 * eps);
        assert!((dx[idx] - num).abs() < 1e-6, "mxfp4 dx[{idx}]: {} vs {num}", dx[idx]);
    }
}
