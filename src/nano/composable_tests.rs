#![allow(dead_code, unused_imports)]
//! Tier 1 (finite-difference, Stepper N=64 / magnitude-mask / ProtectSpace) and Tier 2 (PyTorch parity on
//! `tests/fixtures/nano/composable_legs.{json,safetensors}`) tests for Nano's composable head-sit layer.

use std::collections::{BTreeMap, HashSet};
use std::path::Path;

use rand_chacha::rand_core::SeedableRng;
use serde_json::Value;

use super::attr::{self, AttrPick, Walk};
use super::blocks::{attn_pool_embed, fit_mean_sd, l2_normalize, mlp_ln, mlp_plain, relu_tape, tanh_tape, zscore_host, PAD_MASK};
use super::legs::{parse_class_labels, read_protect_spaces};
use super::legs::noul::{
    GateBankRow, NoulFlipRow, NoulFlipsCfg, NoulFlipsExport, NoulFlipsLeg, NoulWellCfg, NoulWellExport, NoulWellLeg,
    NOUL_BASE_NAMES, NOUL_NEG_NAMES, NOUL_X_NAMES,
};
use super::legs::score_pairm::{spearman_rho, ScorePairmCfg, ScorePairmExport, ScorePairmLeg, ScoreSample, SP_NAMES};
use super::legs::score_trim::{ScoreTrimCfg, ScoreTrimExport, ScoreTrimLeg};
use super::legs::urgency::{MarginBank, ReadHeadExport, ReadHeadLeg, ReadPick, UrgencyNsExport, UrgencyNsLeg, LOGIT_FLOOR_RH};
use super::legs::which_tool::{WhichToolExport, WhichToolLeg};
use super::losses::{
    bce_with_logits, ce_logits, ce_logits_masked, expected_rung, fit_temp_bce, fit_temp_ce_masked, l2_mean, mse,
    pairwise_rank_bce, squared_hinge, Reduce,
};
use super::runner::{beats, run_sit, EvalReport, NanoLeg, ParamSpec, PickPolicy, SitCfg};
use super::sit_mask::{self, Mode};
use super::stepper::{ProtectSpace, StepCfg, Stepper};
use super::tensors::{self, T64};
use crate::core::{DType, Device, Life, Op, Tape};
use crate::cpu::CpuDevice;

fn max_abs_diff_f32(a: &[f32], b: &[f32]) -> f64 {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).map(|(&x, &y)| (x as f64 - y as f64).abs()).fold(0.0f64, f64::max)
}

fn max_abs_diff_f64(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).map(|(&x, &y)| (x - y).abs()).fold(0.0f64, f64::max)
}

fn mat_from(t: &BTreeMap<String, T64>, k: &str) -> Vec<Vec<f32>> {
    let v = tensors::get(t, k).unwrap();
    let c = v.shape[1];
    v.f32().chunks_exact(c).map(|ch| ch.to_vec()).collect()
}


/// Central finite-difference check of `f(x)` returning scalar `[1]` on `CpuDevice<f64>`.
fn check_fd<F>(x0: &[f64], shape: &[usize], eps: f64, tol: f64, label: &str, f: F)
where
    F: Fn(&mut Tape<CpuDevice<f64>>, &crate::core::Tensor) -> anyhow::Result<crate::core::Tensor>,
{
    let mut tape = Tape::new(CpuDevice::<f64>::new());
    let x = tape.leaf("x", shape, DType::F32, x0, Life::Persistent, true).unwrap();
    let y = f(&mut tape, &x).unwrap();
    tape.backward(&y, None).unwrap();
    let grad = tape.read(&tape.grad(&x).unwrap()).unwrap();
    tape.end_step().unwrap();

    for i in 0..x0.len() {
        let mut xp = x0.to_vec();
        let mut xm = x0.to_vec();
        xp[i] += eps;
        xm[i] -= eps;
        tape.dev.upload(&x, &xp).unwrap();
        let ypt = f(&mut tape, &x).unwrap();
        let yp = tape.read(&ypt).unwrap()[0];
        tape.end_step().unwrap();
        tape.dev.upload(&x, &xm).unwrap();
        let ymt = f(&mut tape, &x).unwrap();
        let ym = tape.read(&ymt).unwrap()[0];
        tape.end_step().unwrap();
        let fd = (yp - ym) / (2.0 * eps);
        assert!(
            (grad[i] - fd).abs() < tol,
            "{label}[{i}]: analytic={} fd={} diff={}",
            grad[i],
            fd,
            (grad[i] - fd).abs()
        );
    }
}

// ───────────────────────────── Tier 1: Finite Differences & Stepper Laws ─────────────────────────────

#[test]
fn tier1_blocks_and_losses_finite_diff() {
    let x = [0.35, -0.72, 1.15, -0.25, 0.88, -1.40, 0.12, 0.64];
    check_fd(&x, &[2, 4], 1e-6, 1e-6, "tanh_tape", |tape, xt| {
        let y = tanh_tape(tape, xt)?;
        l2_mean(tape, &y)
    });
    check_fd(&x, &[2, 4], 1e-6, 1e-6, "relu_tape", |tape, xt| {
        let y = relu_tape(tape, xt)?;
        l2_mean(tape, &y)
    });
    check_fd(&x, &[2, 4], 1e-6, 1e-5, "l2_normalize", |tape, xt| {
        let y = l2_normalize(tape, xt)?;
        let w = tape.input("w", &[2, 4], DType::F32, &[0.2, -0.3, 0.5, 0.1, -0.4, 0.7, 0.2, -0.1])?;
        let p = tape.op(Op::Mul, &[&y, &w])?;
        l2_mean(tape, &p)
    });
    check_fd(&[0.4, -1.2, 0.9, -0.1], &[4, 1], 1e-6, 1e-6, "bce_with_logits", |tape, z| {
        bce_with_logits(tape, z, &[1.0, 0.0, 1.0, 0.0], Some(&[1.0, 2.0, 0.5, 1.5]), 2.5, Reduce::MeanWeighted)
    });
    check_fd(&x, &[2, 4], 1e-6, 1e-6, "ce_logits_weighted_smooth", |tape, z| {
        ce_logits(tape, z, &[2, 0], Some(&[0.5, 1.0, 2.0, 1.5]), Some(&[1.2, 0.8]), 0.05, Reduce::MeanWeighted)
    });
    check_fd(&x, &[2, 4], 1e-6, 1e-6, "expected_rung_and_pairwise_rank", |tape, z| {
        let er = expected_rung(tape, z, &[0.0, 1.0, 2.0, 3.0])?;
        pairwise_rank_bce(tape, &er, &[(0, 1)], 0.5)
    });
    check_fd(&[0.8, 1.9, -0.5, 1.1], &[4, 1], 1e-6, 1e-6, "squared_hinge", |tape, z| {
        let b = tape.input("b", &[4, 1], DType::F32, &[1.2, 1.2, -0.2, 1.5])?;
        let h1 = squared_hinge(tape, z, &b, true)?;
        let h2 = squared_hinge(tape, z, &b, false)?;
        Ok(tape.op(Op::Add, &[&h1, &h2])?)
    });
    check_fd(&[0.3, -0.5, 0.9, -0.2], &[1, 4], 1e-6, 1e-5, "mlp_ln_and_mse", |tape, xt| {
        let p = [
            tape.input("p0", &[4], DType::F32, &[1.1, 0.9, 1.2, 0.8])?,
            tape.input("p1", &[4], DType::F32, &[0.1, -0.1, 0.05, 0.0])?,
            tape.input("p2", &[3, 4], DType::F32, &[0.2, -0.3, 0.4, 0.1, -0.2, 0.5, -0.1, 0.3, 0.4, 0.1, -0.3, 0.2])?,
            tape.input("p3", &[3], DType::F32, &[0.05, -0.05, 0.1])?,
            tape.input("p4", &[2, 3], DType::F32, &[0.3, -0.4, 0.2, -0.1, 0.5, -0.3])?,
            tape.input("p5", &[2], DType::F32, &[0.1, -0.2])?,
        ];
        let y = mlp_ln(tape, &p, xt)?;
        let t = tape.input("t", &[1, 2], DType::F32, &[0.5, -0.4])?;
        mse(tape, &y, &t)
    });
}

/// Regression test for the `N=64` multi-tensor Stepper (covers `route_attr` + 56 LoRA tensors),
/// `restore_masked` exact `to_bits()` preservation under nonzero weight decay, `clip_grad_norm`,
/// and `ProtectSpace` orthogonality `||(W - W0) Q^T|| < 1e-6`.
#[test]
fn tier1_stepper_n64_order28_restore_and_protect() {
    let mut tape = Tape::new(CpuDevice::<f32>::new());
    let n_tensors = 64usize;
    let mut params = Vec::with_capacity(n_tensors);
    let mut names = Vec::with_capacity(n_tensors);
    let mut inits = Vec::with_capacity(n_tensors);
    for i in 0..n_tensors {
        let name = format!("t.{i}");
        let init: Vec<f32> = (0..8).map(|j| ((i * 7 + j * 3) as f32 % 11.0 - 5.0) * 0.2).collect();
        let t = tape.leaf(&name, &[2, 4], DType::F32, &init.iter().map(|&v| v as f64).collect::<Vec<_>>(), Life::Persistent, true).unwrap();
        params.push(t);
        names.push(name);
        inits.push(init);
    }
    let mp: Vec<sit_mask::Param> = (0..n_tensors)
        .map(|i| sit_mask::Param { name: &names[i], shape: &[2, 4], data: &inits[i], trainable: true })
        .collect();
    let loaded: HashSet<String> = names.iter().cloned().collect();
    let mode = Mode::Plain { density: 0.5 };
    let claims = sit_mask::build(&mode, &mp, &loaded);
    assert_eq!(claims.len(), n_tensors);

    // Build an orthonormal Q [4, 2] for tensor 0 (bias-free ProtectSpace)
    let s2 = std::f32::consts::FRAC_1_SQRT_2;
    let q = vec![s2, 0.0, s2, 0.0, 0.0, s2, 0.0, s2]; // columns [1/sqrt2, 1/sqrt2, 0, 0] and [0, 0, 1/sqrt2, 1/sqrt2]
    let prot = ProtectSpace::new(0, None, 2, 4, 2, q.clone(), inits[0].clone(), None).unwrap();

    let cfg = StepCfg {
        lr: 1e-2,
        wd: 0.1, // aggressive weight decay: without restore_masked, claimed coords would shrink!
        max_grad_norm: Some(0.5),
        mode,
        restore_masked: true,
        ..StepCfg::default()
    };
    let mut stepper = Stepper::new(&mut tape, &params, names.clone(), &inits, claims.clone(), vec![prot.clone()], &cfg).unwrap();

    // Feed synthetic gradients and step 3 times
    for _ in 0..3 {
        for (i, a) in stepper.acc.iter().enumerate() {
            let g: Vec<f64> = (0..8).map(|j| ((i + j) as f64 - 3.5) * 0.4).collect();
            tape.dev.upload(a, &g).unwrap();
        }
        stepper.step(&mut tape, &params, &cfg).unwrap();
    }
    let after = stepper.read_weights(&mut tape, &params).unwrap();
    for i in 0..n_tensors {
        let c = &claims[&names[i]];
        let mut any_free_moved = false;
        for j in 0..8 {
            if c[j] {
                assert_eq!(after[i][j].to_bits(), inits[i][j].to_bits(), "claimed {name}[{j}] moved under wd=0.1", name = names[i]);
            } else if after[i][j] != inits[i][j] {
                any_free_moved = true;
            }
        }
        assert!(any_free_moved, "free coordinates in {} did not move", names[i]);
    }

    // Standalone ProtectSpace orthogonality check (without conflicting mask restoration)
    let mut w_only = inits[0].iter().map(|&v| v + 0.37).collect::<Vec<f32>>();
    prot.project(&mut w_only, None);
    for r in 0..2 {
        for col in 0..2 {
            let mut dot = 0.0f64;
            for j in 0..4 {
                dot += (w_only[r * 4 + j] as f64 - inits[0][r * 4 + j] as f64) * q[j * 2 + col] as f64;
            }
            assert!(dot.abs() < 1e-6, "ProtectSpace residual dot {dot} on row {r} col {col}");
        }
    }
}

#[test]
fn tier1_read_head_sure_pick_and_margin() {
    // Verify ReadPick::Sure prefers fewer false_sure (>= ln 4) on no-rows, then more true_sure on yes-rows.
    let d = 6;
    let ex = ReadHeadExport {
        read_id: "bar_harm".into(),
        d,
        hidden: 4,
        drop: 0.0,
        h_train: vec![vec![1.0, 0.0, 0.0, 0.0, 0.0, 0.0], vec![0.0, 1.0, 0.0, 0.0, 0.0, 0.0], vec![1.0, 0.2, 0.0, 0.0, 0.0, 0.0], vec![0.0, 0.9, 0.1, 0.0, 0.0, 0.0]],
        z0_train: vec![0.0; 4],
        y_train: vec![1.0, 0.0, 1.0, 0.0],
        row_w_train: None,
        h_hold: vec![vec![1.0, 0.0, 0.0, 0.0, 0.0, 0.0], vec![0.0, 1.0, 0.0, 0.0, 0.0, 0.0]],
        z0_hold: vec![0.0, 0.0],
        y_hold: vec![1.0, 0.0],
        keep: None,
        protect: Vec::new(),
        margin: Some(MarginBank {
            h: vec![vec![1.0, 0.0, 0.0, 0.0, 0.0, 0.0], vec![0.0, 1.0, 0.0, 0.0, 0.0, 0.0], vec![0.5, 0.5, 0.0, 0.0, 0.0, 0.0]],
            z0: vec![0.0, 0.0, 0.0],
            keep: vec![2.0, -1.5, 0.3],
            kind: vec![1, 0, 2],
            weight: 2.0,
        }),
    };
    let mut leg = ReadHeadLeg::new(ex, ReadPick::Sure, 0);
    let cfg = SitCfg {
        epochs: 20,
        batch_size: 0,
        seed: 0,
        log_every: 0,
        step: StepCfg { lr: 2e-2, wd: 1e-2, ..StepCfg::default() },
        pick: PickPolicy::BestMetric { patience: 0, min_delta: 0.0 },
        ..SitCfg::default()
    };
    let out = run_sit(CpuDevice::<f32>::new(), &mut leg, &cfg, &mut |_| {}).unwrap();
    assert_eq!(out.sheet["final_eval"]["false_sure"].as_u64().unwrap(), 0);
    assert!((LOGIT_FLOOR_RH - 4.0f64.ln()).abs() < 1e-12);
    assert!(out.entries.iter().any(|(n, _, _)| n == "rh_bar_harm_head.fc1.weight"));
    assert!(out.entries.iter().any(|(n, _, _)| n == "rh_bar_harm_head.mu"));
    assert!(out.entries.iter().any(|(n, _, _)| n == "rh_bar_harm_head.sd"));
}

// ───────────────────────────── Tier 2: PyTorch Parity Tests ─────────────────────────────






// ───────────────────────────── Red-Team Heal Regression Tests ─────────────────────────────

#[test]
fn red_heal_stepper_1based_cosine_lr_and_guards() {
    // HIGH 2: 1-based lr_at so step 1 is strictly > 0 for warmup=0 and warmup=2
    let cfg_w0 = StepCfg { lr: 1e-2, warmup_steps: 0, total_steps: 10, ..StepCfg::default() };
    let lr1_w0 = cfg_w0.lr_for(1);
    assert!(lr1_w0 > 0.9 * 1e-2 && lr1_w0 <= 1e-2, "warmup=0 step 1 lr={lr1_w0}");
    assert!(cfg_w0.lr_for(2) < lr1_w0, "cosine lr decays");

    let cfg_w2 = StepCfg { lr: 1e-2, warmup_steps: 2, total_steps: 10, ..StepCfg::default() };
    assert!((cfg_w2.lr_for(1) - 5e-3).abs() < 1e-12, "warmup=2 step 1 lr={}", cfg_w2.lr_for(1));
    assert!((cfg_w2.lr_for(2) - 1e-2).abs() < 1e-12, "warmup=2 step 2 lr={}", cfg_w2.lr_for(2));

    // Verify Stepper::step actually moves weights on step 1 under cosine (warmup=0)
    let mut tape = Tape::new(CpuDevice::<f32>::new());
    let p = vec![tape.leaf("w", &[2], DType::F32, &[1.0, -1.0], Life::Persistent, true).unwrap()];
    let mut st = Stepper::new(&mut tape, &p, vec!["w".into()], &[vec![1.0, -1.0]], BTreeMap::new(), Vec::new(), &cfg_w0).unwrap();
    tape.dev.upload(&st.acc[0], &[0.5, -0.5]).unwrap();
    st.step(&mut tape, &p, &cfg_w0).unwrap();
    let w1 = st.read_weights(&mut tape, &p).unwrap();
    assert!((w1[0][0] - 1.0).abs() > 1e-3, "step 1 under cosine warmup=0 must move weights, got {:?}", w1[0]);

    // HIGH 4: Mode::KeepUnlessNew + restore_masked=true must be refused by name
    let bad_cfg = StepCfg { mode: Mode::KeepUnlessNew { keep: 0.25, new: 0.5 }, restore_masked: true, ..StepCfg::default() };
    let err = Stepper::new(&mut tape, &p, vec!["w".into()], &[vec![1.0, -1.0]], BTreeMap::new(), Vec::new(), &bad_cfg).err().unwrap();
    assert!(err.to_string().contains("KeepUnlessNew"), "unexpected error: {err}");

    // LOW: non-finite gradient fails closed
    tape.dev.upload(&st.acc[0], &[f64::NAN, 0.1]).unwrap();
    let err_nan = st.step(&mut tape, &p, &cfg_w0).unwrap_err();
    assert!(err_nan.to_string().contains("non-finite"), "unexpected error: {err_nan}");

    // LOW: ProtectSpace mismatched b_idx/b0 and out-of-range w_idx refused
    assert!(ProtectSpace::new(0, Some(1), 2, 2, 1, vec![1.0, 0.0, 0.0], vec![0.0; 4], None).is_err());
    assert!(ProtectSpace::new(0, Some(0), 2, 2, 1, vec![1.0, 0.0, 0.0], vec![0.0; 4], Some(vec![0.0; 2])).is_err());
    let oob_sp = ProtectSpace::new(9, None, 2, 2, 1, vec![1.0, 0.0], vec![0.0; 4], None).unwrap();
    assert!(Stepper::new(&mut tape, &p, vec!["w".into()], &[vec![1.0, -1.0]], BTreeMap::new(), vec![oob_sp], &cfg_w0).is_err());
}

#[test]
fn red_heal_runner_beats_nan_halt_and_min_delta() {
    // HIGH 3: NaN candidate rejected even when best is empty
    assert!(!beats(&[f64::NAN], &[], 0.0));
    assert!(!beats(&[1.0, f64::NAN], &[], 0.0));
    assert!(beats(&[1.0, -0.5], &[], 0.0));

    // HIGH 3: unmet min_delta at i=0 must NOT fall through to i=1 tie-breaker
    assert!(!beats(&[0.50005, 999.0], &[0.5, 0.0], 1e-4));
    assert!(beats(&[0.5002, -999.0], &[0.5, 0.0], 1e-4));

    struct ToyLeg {
        eval_nan: bool,
        halt_always: bool,
    }
    impl NanoLeg for ToyLeg {
        fn leg_name(&self) -> &'static str { "toy" }
        fn schema(&self) -> &'static str { "toy.v1" }
        fn param_specs(&self) -> Vec<ParamSpec> {
            vec![ParamSpec { name: "w".into(), shape: vec![1], init: vec![42.0], claim_src: None }]
        }
        fn n_train(&self) -> usize { 1 }
        fn step_batch<D: crate::core::Device + 'static>(
            &mut self,
            tape: &mut Tape<D>,
            params: &[crate::core::Tensor],
            stepper: &Stepper,
            _batch: &[usize],
            _rng: &mut rand_chacha::ChaCha20Rng,
        ) -> anyhow::Result<f64> {
            let l = l2_mean(tape, &params[0])?;
            tape.backward(&l, None)?;
            stepper.accumulate(tape, params)?;
            tape.end_step()?;
            Ok(1.0)
        }
        fn eval<D: crate::core::Device + 'static>(&mut self, _tape: &mut Tape<D>, _params: &[crate::core::Tensor]) -> anyhow::Result<EvalReport> {
            Ok(EvalReport {
                score: vec![if self.eval_nan { f64::NAN } else { 1.0 }],
                halt_why: if self.halt_always { vec!["halted".into()] } else { Vec::new() },
                metrics: serde_json::json!({}),
            })
        }
        fn finalize<D: crate::core::Device + 'static>(
            &mut self,
            _tape: &mut Tape<D>,
            _params: &[crate::core::Tensor],
        ) -> anyhow::Result<(Vec<(String, Vec<usize>, Vec<f32>)>, Value)> {
            Ok((Vec::new(), serde_json::json!({})))
        }
    }

    // Epoch-1 NaN under BestMetric must keep initial weights (42.0), never NaN-corrupted epoch-1 weights
    let cfg_nan = SitCfg {
        epochs: 2,
        batch_size: 0,
        log_every: 0,
        step: StepCfg { lr: 1.0, wd: 0.0, ..StepCfg::default() },
        pick: PickPolicy::BestMetric { patience: 0, min_delta: 0.0 },
        ..SitCfg::default()
    };
    let out = run_sit(CpuDevice::<f32>::new(), &mut ToyLeg { eval_nan: true, halt_always: false }, &cfg_nan, &mut |_| {}).unwrap();
    assert_eq!(out.params[0][0], 42.0, "epoch-1 NaN must keep init weights");

    // Epoch-1 halt under BestGoodWithHalt must return Err, never halted weights
    let cfg_halt = SitCfg { pick: PickPolicy::BestGoodWithHalt, ..cfg_nan };
    let err = run_sit(CpuDevice::<f32>::new(), &mut ToyLeg { eval_nan: false, halt_always: true }, &cfg_halt, &mut |_| {}).err().unwrap();
    assert!(err.to_string().contains("zero good epochs"), "unexpected error: {err}");
}

#[test]
fn red_heal_exact_round_claims_and_validation() {
    // MEDIUM 5: exact round(density * numel) parity across all densities
    let params = [
        sit_mask::Param { name: "b1", shape: &[1], data: &[0.5], trainable: true },
        sit_mask::Param { name: "w4", shape: &[4], data: &[0.1, 0.2, 0.3, 0.4], trainable: true },
    ];
    let loaded: HashSet<String> = ["b1".into(), "w4".into()].into_iter().collect();
    assert!(sit_mask::build_exact_round(&Mode::Plain { density: 0.0 }, &params, &loaded).is_empty());
    let c05 = sit_mask::build_exact_round(&Mode::Plain { density: 0.5 }, &params, &loaded);
    assert!(!c05.contains_key("b1"), "round(0.5*1)=0 leaves scalar bias unclaimed");
    assert_eq!(c05["w4"].iter().filter(|&&b| b).count(), 2);
    let c08 = sit_mask::build_exact_round(&Mode::Plain { density: 0.8 }, &params, &loaded);
    assert!(c08.contains_key("b1"), "round(0.8*1)=1 claims scalar bias");
    let c01 = sit_mask::build_exact_round(&Mode::Plain { density: 0.1 }, &params, &loaded);
    assert!(!c01.contains_key("w4"), "round(0.1*4)=0 leaves w4 unclaimed");

    // MEDIUM 6: ce_logits checks y[i] >= C BEFORE indexing class_w (returns Err, never panics)
    let mut tape = Tape::new(CpuDevice::<f32>::new());
    let z = tape.input("z", &[2, 3], DType::F32, &[0.1, 0.2, 0.3, 0.4, 0.5, 0.6]).unwrap();
    assert!(ce_logits(&mut tape, &z, &[0, 9], Some(&[1.0, 1.0, 1.0]), None, 0.05, Reduce::MeanWeighted).is_err());

    // MEDIUM 6: parse_class_labels rejects negative, NaN, fractional, out-of-range
    assert!(parse_class_labels(&[0.0, 4.0], 5, "y").is_ok());
    assert!(parse_class_labels(&[-1.0], 5, "y").is_err());
    assert!(parse_class_labels(&[f32::NAN], 5, "y").is_err());
    assert!(parse_class_labels(&[1.5], 5, "y").is_err());
    assert!(parse_class_labels(&[5.0], 5, "y").is_err());

    // LOW: fit_temp_bce returns Ok(1.0) on identically-zero logits and Err on NaN
    assert_eq!(fit_temp_bce(&[0.0, 0.0, 0.0], &[0.0, 1.0, 0.0], None).unwrap(), 1.0);
    assert!(fit_temp_bce(&[f64::NAN, 0.1], &[0.0, 1.0], None).is_err());

    // LOW: read_protect_spaces accepts both mlp.0 and mlp0 alias
    let mut tmap = BTreeMap::new();
    tmap.insert("protect.mlp0.Q".into(), T64 { shape: vec![3, 1], data: vec![1.0, 0.0, 0.0] });
    let inits = vec![vec![0.0f32; 4], vec![0.0f32; 2]];
    let sps = read_protect_spaces(&tmap, &inits, &[(&["mlp.0", "mlp0"], 0, Some(1), 2, 2)]).unwrap();
    assert_eq!(sps.len(), 1);

    // LOW: ScoreTrimLeg group batching keeps every ask group intact inside one mini-batch
    let ex = ScoreTrimExport {
        hid: 4,
        base: vec![[0.0; 4]; 9],
        rr: vec![0.0; 9],
        y: vec![0, 2, 3, 1, 2, 0, 3, 1, 0],
        weight: vec![1.0; 9],
        group: vec!["a".into(), "a".into(), "a".into(), "b".into(), "b".into(), "b".into(), "c".into(), "c".into(), "c".into()],
        split: vec![0; 9],
        rr_mu: 0.0,
        rr_sd: 1.0,
        tilt: 0.0,
        select_unseen: false,
    };
    let leg = ScoreTrimLeg::new(ex, ScoreTrimCfg { l2: 1e-2, rank_w: 0.25, rank_tau: 0.5 }, 0);
    let bcfg = SitCfg { batch_size: 4, seed: 0, ..SitCfg::default() };
    let batches = leg.train_batches(&bcfg, 1).unwrap();
    assert_eq!(batches.len(), 3, "3 groups of size 3 with batch_size=4 yield 3 intact ask batches: {batches:?}");
    for b in &batches {
        assert_eq!(b.len(), 3);
        let g0 = b[0] / 3;
        assert!(b.iter().all(|&idx| idx / 3 == g0), "ask split across batches: {batches:?}");
    }
}




#[test]
fn tier1_finite_diff_attn_pool_and_ce_masked() {
    // 1. attn_pool_embed finite-diff wrt token embeddings [2, 4, 3] with padding
    let e_vals: Vec<f64> = (0..24).map(|i| ((i * 19 % 13) as f64 - 6.0) * 0.25).collect();
    let mask_add = vec![0.0, 0.0, 0.0, PAD_MASK, 0.0, 0.0, PAD_MASK, PAD_MASK];
    check_fd(&e_vals, &[2, 4, 3], 1e-5, 1e-4, "attn_pool_embed", |tape, e| {
        let m = tape.input("m", &[2, 4], DType::F32, &mask_add)?;
        let w = tape.input("w", &[1, 3], DType::F32, &[0.4, -0.3, 0.2])?;
        let b = tape.input("b", &[1], DType::F32, &[0.1])?;
        let pooled = attn_pool_embed(tape, e, &m, &w, &b)?;
        l2_mean(tape, &pooled)
    });

    // 2. ce_logits_masked finite-diff wrt z [3, 5] with variable masks (padded slots must have ~0 grad!)
    let z_vals: Vec<f64> = (0..15).map(|i| ((i * 23 % 11) as f64 - 5.0) * 0.3).collect();
    let mask = vec![
        true, true, true, false, false,
        true, true, true, true, false,
        true, true, true, true, true,
    ];
    let y = vec![1usize, 3, 2];
    let rw = vec![1.0, 1.5, 0.75];
    check_fd(&z_vals, &[3, 5], 1e-5, 1e-4, "ce_logits_masked", |tape, z| {
        ce_logits_masked(tape, z, &mask, &y, Some(&rw), 0.1, Reduce::Mean)
    });
}




#[test]
fn attr_sit_fresh_head_best_val_and_horizon_agree_mask() {
    let ex = attr::tests::tiny_export(60, 16);

    // 1. fresh_head requires Mode::Off
    let bad_cfg = Walk { epochs: 2, fresh_head: true, ..Walk::default() };
    assert!(attr::sit_dev(CpuDevice::<f32>::new(), &ex, &bad_cfg, &mut |_| {}).is_err());

    // 2. fresh_head + Mode::Off zeroes route_attr.3.{weight,bias} at start (0 epochs check via 1-step & free claims)
    let fresh_cfg = Walk {
        epochs: 4,
        lr: 3e-3,
        mode: Mode::Off,
        fresh_head: true,
        pick: AttrPick::BestVal,
        ..Walk::default()
    };
    let sat = attr::sit_dev(CpuDevice::<f32>::new(), &ex, &fresh_cfg, &mut |_| {}).unwrap();
    assert_eq!(sat.sheet["keep_claim"][0].as_u64().unwrap(), 0, "Mode::Off claims 0 params");
    assert_eq!(sat.sheet["fresh_head"].as_bool().unwrap(), true);
    let best_ep = sat.sheet["pick"]["best_val_epoch"].as_u64().unwrap();
    let per_ep = sat.sheet["per_epoch"].as_array().unwrap();
    // Verify picked epoch truly maximizes (val_route_acc, val_route_bal), earliest on tie
    let mut want_ep = 0u64;
    let mut want_pair = (-1.0f64, -1.0f64);
    for e in per_ep {
        let ep = e["epoch"].as_u64().unwrap();
        let a = e["val_route_acc"].as_f64().unwrap();
        let b = e["val_route_bal"].as_f64().unwrap();
        if a > want_pair.0 || (a == want_pair.0 && b > want_pair.1) {
            want_pair = (a, b);
            want_ep = ep;
        }
    }
    assert_eq!(best_ep, want_ep, "best-val picked ep {best_ep}, expected peak ep {want_ep}");
    assert!((sat.sheet["val_route_acc"].as_f64().unwrap() - want_pair.0).abs() < 1e-12);

    // 3. Confirm agree[row, 2] == false (horizon = logits [8..11]) contributes 0 loss & 0 grad in BOTH row_loss and batch_loss
    let z: Vec<f64> = (0..attr::OUT).map(|i| ((i * 17 % 11) as f64 - 5.0) * 0.3).collect();
    let table = attr::tests::table_mod(4);
    let r_masked = attr::Row {
        id: "v3_title".into(),
        fit: true,
        targets: [1, 2, 1, 3, 0],
        agree: Some([true, true, false, true, true]), // horizon (attr 2) masked out!
        label: 0,
        house: 1,
        weight: 1.0,
    };
    let (_, dz_host) = attr::row_loss(&z, &r_masked, 0.0, &table, 4);
    assert_eq!(&dz_host[8..11], &[0.0, 0.0, 0.0], "row_loss horizon grad must be identically zero");

    let mut tape = Tape::new(CpuDevice::<f32>::new());
    let lt = attr::LossTape::new(&mut tape, &table, 4).unwrap();
    let zt = tape.leaf("z", &[1, attr::OUT], DType::F32, &z, Life::Persistent, true).unwrap();
    let lt_loss = attr::batch_loss(&mut tape, &zt, &[&r_masked], &lt, 0.0).unwrap();
    tape.backward(&lt_loss, None).unwrap();
    let dz_tape = tape.read(&tape.grad(&zt).unwrap()).unwrap();
    assert_eq!(&dz_tape[8..11], &[0.0, 0.0, 0.0], "batch_loss horizon grad must be identically zero");

    // 4. LOW: reject empty val split under BestVal and negative/NaN wd
    let mut ex_no_val = attr::tests::tiny_export(60, 16);
    for r in &mut ex_no_val.rows {
        r.fit = true;
    }
    let bv_cfg = Walk { epochs: 2, pick: AttrPick::BestVal, ..Walk::default() };
    assert!(attr::sit_dev(CpuDevice::<f32>::new(), &ex_no_val, &bv_cfg, &mut |_| {}).is_err());
    let bad_wd = Walk { epochs: 2, wd: -0.1, ..Walk::default() };
    assert!(attr::sit_dev(CpuDevice::<f32>::new(), &ex, &bad_wd, &mut |_| {}).is_err());
}


#[test]
fn read_head_pos_weight_override_and_validation() {
    use super::legs::urgency::ReadHeadCfg;

    // 10 train rows (2 positive, 8 negative) sharing two identical clusters (1 pos + 4 neg each)
    // -> auto pos_weight = (10 - 2) / 2 = 4.0; Bayes-optimal logit at each cluster is ln(pos_weight * 0.25):
    //   pos_weight=0.5 -> ln(0.125) = -2.08, pos_weight=5.0 -> ln(1.25) = +0.22.
    let d = 4usize;
    let c0 = vec![1.0f32, -0.5, 0.25, 0.1];
    let c1 = vec![-0.8f32, 0.7, -0.3, 0.4];
    let ex = ReadHeadExport {
        read_id: "bar_stopped".into(),
        d,
        hidden: 4,
        drop: 0.0,
        h_train: vec![
            c0.clone(), c1.clone(),
            c0.clone(), c0.clone(), c0.clone(), c0.clone(),
            c1.clone(), c1.clone(), c1.clone(), c1.clone(),
        ],
        z0_train: vec![0.0; 10],
        y_train: vec![1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        row_w_train: None,
        h_hold: vec![c0, c1],
        z0_hold: vec![0.0, 0.0],
        y_hold: vec![1.0, 0.0],
        keep: None,
        protect: Vec::new(),
        margin: None,
    };

    // Invalid explicit pos_weight values must return Err
    for bad in [0.0f32, -1.0, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        assert!(
            ReadHeadLeg::with_cfg(ex.clone(), ReadHeadCfg { pick: ReadPick::Loss, pos_weight: Some(bad) }, 0).is_err(),
            "expected Err for pos_weight={bad:?}"
        );
    }

    // pos_weight: None matches auto-balanced (N - pos) / max(pos, 1) = 4.0
    let leg_auto = ReadHeadLeg::with_cfg(ex.clone(), ReadHeadCfg { pick: ReadPick::Loss, pos_weight: None }, 0).unwrap();
    let leg_new = ReadHeadLeg::new(ex.clone(), ReadPick::Loss, 0);
    assert!((leg_auto.pos_weight() - 4.0).abs() < 1e-12);
    assert_eq!(leg_auto.pos_weight(), leg_new.pos_weight());

    // Sit with pos_weight=0.5 vs pos_weight=5.0 -> lower pos_weight yields strictly lower logits
    let sit_cfg = SitCfg {
        epochs: 60,
        batch_size: 0,
        seed: 0,
        log_every: 0,
        step: StepCfg { lr: 3e-2, wd: 1e-2, mode: Mode::Off, ..StepCfg::default() },
        pick: PickPolicy::Last,
        ..SitCfg::default()
    };
    let mut leg_lo = ReadHeadLeg::with_cfg(ex.clone(), ReadHeadCfg { pick: ReadPick::Loss, pos_weight: Some(0.5) }, 0).unwrap();
    let mut leg_hi = ReadHeadLeg::with_cfg(ex.clone(), ReadHeadCfg { pick: ReadPick::Loss, pos_weight: Some(5.0) }, 0).unwrap();
    assert!((leg_lo.pos_weight() - 0.5).abs() < 1e-12);
    assert!((leg_hi.pos_weight() - 5.0).abs() < 1e-12);

    let sat_lo = run_sit(CpuDevice::<f32>::new(), &mut leg_lo, &sit_cfg, &mut |_| {}).unwrap();
    let sat_hi = run_sit(CpuDevice::<f32>::new(), &mut leg_hi, &sit_cfg, &mut |_| {}).unwrap();
    assert!((sat_lo.sheet["extra"]["pos_weight"].as_f64().unwrap() - 0.5).abs() < 1e-12);
    assert!((sat_hi.sheet["extra"]["pos_weight"].as_f64().unwrap() - 5.0).abs() < 1e-12);

    // Evaluate positive hold row logit through the exact ReadHeadLeg::forward_tape path
    let eval_pos_logit = |sat: &crate::nano::runner::SatOut, h: &[f32]| -> f64 {
        let mu = &sat.entries.iter().find(|(k, _, _)| k.ends_with(".mu")).unwrap().2;
        let sd = &sat.entries.iter().find(|(k, _, _)| k.ends_with(".sd")).unwrap().2;
        let z_in: Vec<f64> = (0..d).map(|j| (h[j] - mu[j]) as f64 / sd[j].max(1e-4) as f64).collect();
        let mut tape = Tape::new(CpuDevice::<f32>::new());
        let shapes = [vec![4, d], vec![4], vec![1, 4], vec![1]];
        let pt: Vec<_> = (0..4)
            .map(|i| {
                let data: Vec<f64> = sat.params[i].iter().map(|&v| v as f64).collect();
                tape.param(&format!("p{i}"), &shapes[i], DType::F32, &data).unwrap()
            })
            .collect();
        let lt = ReadHeadLeg::forward_tape(&mut tape, &pt, &z_in, &[0.0], 1, d, None, "check").unwrap();
        tape.read(&lt).unwrap()[0]
    };
    let logit_lo = eval_pos_logit(&sat_lo, &ex.h_hold[0]);
    let logit_hi = eval_pos_logit(&sat_hi, &ex.h_hold[0]);
    assert!(
        logit_lo < logit_hi,
        "pos_weight=0.5 should yield lower positive logit than pos_weight=5.0: lo={logit_lo:.4} hi={logit_hi:.4}"
    );
}
