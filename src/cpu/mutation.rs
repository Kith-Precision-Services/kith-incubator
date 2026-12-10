//! Each seeded fault in [`super::mutant`] dies against the check that guards it, and the same check is green on
//! the true kernels (so a death is the fault's, never a check that fails everything).

use super::gradcheck::{gather_case, lean_head_case, mask_keep_case, try_check};
use super::mutant::{with, Mutant};
use super::oracle::{find, try_read};

fn dies(m: Mutant, name: &str, check: impl Fn() -> Result<(), String>) {
    check().unwrap_or_else(|e| panic!("{name}: the true kernel fails its own check: {e}"));
    match with(m, &check) {
        Err(e) => println!("{m:?} killed by {name}: {e}"),
        Ok(()) => panic!("{m:?} survives {name}"),
    }
}

/// M6: a mask whose backward leaks the grad through unseen positions. The grad check seeds every position, so
/// the leak reads against a numeric zero.
#[test]
fn mutation_m6_mask_grad_dies() {
    let (op, shapes) = mask_keep_case();
    dies(
        Mutant::MaskGradPassThrough,
        "grad check (mask keep)",
        || try_check(&op, &shapes, &[true], None),
    );
}

/// Rope's frequency wrong in forward and backward alike: the grad check is blind to it, the oracle is not.
#[test]
fn mutation_rope_theta_dies() {
    for name in ["rope_neox", "rope_adjacent"] {
        let c = find(name);
        dies(Mutant::RopeTheta, name, || try_read(&c));
    }
}

/// RmsNorm's eps dropped in forward and backward alike: the oracle reads it (eps 1e-2 against mean x^2 ~ 5e-3).
#[test]
fn mutation_rms_eps_dies() {
    let c = find("rms_norm");
    dies(Mutant::RmsEps, "rms_norm", || try_read(&c));
}

/// SumNorm's eps dropped in forward and backward alike: the oracle reads it (eps 1e-2 against row sums ~ 5).
#[test]
fn mutant_sum_norm_eps_dies() {
    let c = find("sum_norm");
    dies(Mutant::SumNormEps, "sum_norm", || try_read(&c));
}

/// L2Clip's eps dropped in forward and backward alike: the oracle reads it (eps 1e-2, and a row at norm 0.995 that
/// is clipped only because eps counts).
#[test]
fn mutant_l2_clip_eps_dies() {
    let c = find("l2_clip");
    dies(Mutant::L2ClipEps, "l2_clip", || try_read(&c));
}

/// L2Clip's threshold with its sign flipped: every row is scaled by a negative factor.
#[test]
fn mutant_l2_clip_thr_sign_dies() {
    let c = find("l2_clip");
    dies(Mutant::L2ClipThrSign, "l2_clip", || try_read(&c));
}

#[test]
fn mutation_lean_head_cap_grad_dies() {
    let (op, shapes) = lean_head_case(Some(1.5));
    dies(Mutant::LeanHeadCapGrad, "grad check (lean head)", || {
        try_check(&op, &shapes, &[true, true], None)
    });
}

#[test]
fn mutation_gather_target_grad_dies() {
    let (op, shapes) = gather_case();
    dies(
        Mutant::GatherTargetGrad,
        "grad check (gather target)",
        || try_check(&op, &shapes, &[true], None),
    );
}

/// The grad check alone does not see a fault shared by forward and backward; that is why the oracle stands.
#[test]
fn mutation_rope_theta_is_blind_to_the_grad_check() {
    use crate::core::Op;
    use std::rc::Rc;
    let op = Op::Rope {
        pos: Rc::from(vec![0i64, 3, 7]),
        theta: 10000.0,
        neox: true,
    };
    let shapes = vec![vec![3, 2, 6]];
    assert!(with(Mutant::RopeTheta, || try_check(&op, &shapes, &[true], None)).is_ok());
}
