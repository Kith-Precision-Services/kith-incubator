//! Forwards read against an independent oracle: `oracle_fixtures.rs`, generated in plain Python `math` from the
//! op definitions (the Python reference), never from these kernels. A grad check is
//! self-consistent (a wrong constant in forward and backward alike passes it); this is the read that is not.

use std::rc::Rc;

use crate::core::{DType, Device, Life, Op, Tape, Tensor};

use super::device::CpuDevice;
use super::oracle_fixtures as fx;

/// f64 reference against f64 Python: only summation order differs.
const TOL: f64 = 1e-12;

pub(crate) struct Case {
    pub name: &'static str,
    pub op: Op,
    pub shapes: Vec<Vec<usize>>,
    pub data: Vec<&'static [f64]>,
    pub want: &'static [f64],
}

fn case(
    name: &'static str,
    op: Op,
    shapes: Vec<Vec<usize>>,
    data: Vec<&'static [f64]>,
    want: &'static [f64],
) -> Case {
    Case {
        name,
        op,
        shapes,
        data,
        want,
    }
}

pub(crate) fn cases() -> Vec<Case> {
    vec![
        case(
            "rope_neox",
            Op::Rope {
                pos: Rc::from(fx::ROPE_NEOX_POS.to_vec()),
                theta: 10000.0,
                neox: true,
            },
            vec![vec![3, 2, 8]],
            vec![fx::ROPE_NEOX_X],
            fx::ROPE_NEOX_Y,
        ),
        case(
            "rope_adjacent",
            Op::Rope {
                pos: Rc::from(fx::ROPE_ADJ_POS.to_vec()),
                theta: 500.0,
                neox: false,
            },
            vec![vec![2, 1, 6]],
            vec![fx::ROPE_ADJ_X],
            fx::ROPE_ADJ_Y,
        ),
        case(
            "rms_norm",
            Op::RmsNorm { eps: 1e-2 },
            vec![vec![3, 4]],
            vec![fx::RMS_X],
            fx::RMS_Y,
        ),
        case(
            "softmax_sink",
            Op::SoftmaxSink,
            vec![vec![4, 3], vec![2]],
            vec![fx::SINK_X, fx::SINK_S],
            fx::SINK_Y,
        ),
        case(
            "softmax_fully_masked_row",
            Op::SoftmaxSink,
            vec![vec![3, 3]],
            vec![fx::SOFTMAX_MASKED_X],
            fx::SOFTMAX_MASKED_Y,
        ),
        case("silu", Op::Silu, vec![vec![8]], vec![fx::ELT_X], fx::SILU_Y),
        case(
            "sigmoid",
            Op::Sigmoid,
            vec![vec![8]],
            vec![fx::ELT_X],
            fx::SIGMOID_Y,
        ),
        case(
            "softcap",
            Op::Softcap { cap: 2.0 },
            vec![vec![8]],
            vec![fx::ELT_X],
            fx::SOFTCAP2_Y,
        ),
        case(
            "log_softmax",
            Op::LogSoftmax { chunk: 2 },
            vec![vec![3, 5]],
            vec![fx::LSM_X],
            fx::LSM_Y,
        ),
        case(
            "conv_short",
            Op::ConvShort,
            vec![vec![5, 2], vec![2, 3]],
            vec![fx::CONV_X, fx::CONV_W],
            fx::CONV_Y,
        ),
        case(
            "gather_target",
            Op::GatherTarget {
                ids: Rc::from(fx::GATHER_IDS.to_vec()),
            },
            vec![vec![4, 6]],
            vec![fx::GATHER_X],
            fx::GATHER_Y,
        ),
        case(
            "permute",
            Op::Permute {
                perm: Rc::from(vec![2usize, 0, 1]),
            },
            vec![vec![2, 3, 4]],
            vec![fx::PERMUTE_X],
            fx::PERMUTE_Y,
        ),
        case(
            "lean_head",
            Op::LeanHead {
                targets: Rc::from(fx::LEAN_TARGETS.to_vec()),
                chunk: 2,
                cap: Some(1.5),
            },
            vec![vec![5, 3], vec![7, 3]],
            vec![fx::LEAN_H, fx::LEAN_W],
            fx::LEAN_Y,
        ),
        case(
            "l2_clip",
            Op::L2Clip { thr: 1.0, eps: 1e-2 },
            vec![vec![3, 4]],
            vec![fx::L2CLIP_X],
            fx::L2CLIP_Y,
        ),
        case(
            "sum_norm",
            Op::SumNorm { eps: 1e-2 },
            vec![vec![3, 4]],
            vec![fx::SUMNORM_X],
            fx::SUMNORM_Y,
        ),
    ]
}

/// The f64 reference's forward of `c`, read against the oracle; `Err` names the first element off.
pub(crate) fn try_read(c: &Case) -> Result<(), String> {
    let mut t = Tape::new(CpuDevice::<f64>::new());
    let ins: Vec<Tensor> = c
        .shapes
        .iter()
        .zip(&c.data)
        .enumerate()
        .map(|(i, (s, d))| {
            t.leaf(&format!("in{i}"), s, DType::F32, d, Life::Step, false)
                .map_err(|e| e.to_string())
        })
        .collect::<Result<_, _>>()?;
    let refs: Vec<&Tensor> = ins.iter().collect();
    let y = t.op(c.op.clone(), &refs).map_err(|e| e.to_string())?;
    let got = t.read(&y).map_err(|e| e.to_string())?;
    t.end_step().map_err(|e| e.to_string())?;
    assert_eq!(t.dev.arena().live_bytes(), 0);
    if got.len() != c.want.len() {
        return Err(format!(
            "{}: {} values, oracle {}",
            c.name,
            got.len(),
            c.want.len()
        ));
    }
    for (j, (g, w)) in got.iter().zip(c.want).enumerate() {
        if (g - w).abs() > TOL * (1.0 + w.abs()) || g.is_nan() {
            return Err(format!("{} element {j}: {g:e}, oracle {w:e}", c.name));
        }
    }
    Ok(())
}

pub(crate) fn find(name: &str) -> Case {
    cases()
        .into_iter()
        .find(|c| c.name == name)
        .unwrap_or_else(|| panic!("no oracle case {name}"))
}

#[test]
fn oracle_forwards_read_true() {
    let all = cases();
    assert_eq!(all.len(), 15);
    for c in &all {
        if let Err(e) = try_read(c) {
            panic!("{e}");
        }
    }
}
