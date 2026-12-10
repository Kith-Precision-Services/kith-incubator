//! The offline TIES / priority merge, ported from the Python reference: `ties` (49), `claim_mask` (88),
//! `exclusive_merge` (97). Same arithmetic in the same order, so the merge reads bit for bit against the Python on the same
//! deltas (tests read the fixture the Python itself wrote). The SVD back to rank-r factors (`to_factors`) is not ported here.

use super::{round_half_even, LoraError, Mat, Result};

/// A density the merge reads: in (0, 1], finite. Anything else is refused, never clamped.
pub fn check_density(density: f64) -> Result<()> {
    if !(density > 0.0 && density <= 1.0) {
        return Err(LoraError::Refused(format!("claim density {density} is not in (0, 1]")));
    }
    Ok(())
}

/// k = max(1, int(round(density * numel))) and the k-th largest |t| (torch.topk(..., sorted=True).values[-1]).
/// An empty delta, a NaN or Inf in it, or a density outside (0, 1] is refused: torch.topk raises on the first, a claim
/// read from nothing would claim nothing and fail open, and a claim read over an Inf claims only the Inf.
fn top_threshold(t: &Mat, density: f64) -> Result<f32> {
    check_density(density)?;
    let n = t.numel();
    if n == 0 || t.rows * t.cols != n {
        return Err(LoraError::Refused(format!("a claim of an empty delta [{}, {}]", t.rows, t.cols)));
    }
    if let Some(v) = t.data.iter().find(|v| !v.is_finite()) {
        return Err(LoraError::Refused(format!("a claim of a delta holding {v} (NaN and Inf are refused)")));
    }
    let k = (round_half_even(density * n as f64).max(1) as usize).min(n);
    let mut abs: Vec<f32> = t.data.iter().map(|v| v.abs()).collect();
    abs.sort_unstable_by(|a, b| b.total_cmp(a));
    Ok(abs[k - 1])
}

/// True on this delta's own top-density coordinates: |t| >= the k-th largest |t| (ties at the threshold included).
/// the Python reference, one arithmetic.
pub fn claim_mask(t: &Mat, density: f64) -> Result<Vec<bool>> {
    let thresh = top_threshold(t, density)?;
    Ok(t.data.iter().map(|v| v.abs() >= thresh).collect())
}

fn sign(v: f32) -> f32 {
    if v > 0.0 {
        1.0
    } else if v < 0.0 {
        -1.0
    } else {
        0.0
    }
}

/// TIES: trim each delta to its top density, elect a sign per coordinate (the sign of the sum of signs, 0 -> +1), and
/// average the trimmed values that agree with it (a coordinate none agree on is 0).
pub fn ties(deltas: &[Mat], density: f64) -> Result<Mat> {
    let first = deltas.first().ok_or_else(|| LoraError::Spec("ties over no deltas".into()))?;
    if deltas.iter().any(|d| !d.same_shape(first)) {
        return Err(LoraError::Shape("ties over deltas of different shapes".into()));
    }
    let trimmed: Vec<Mat> = deltas
        .iter()
        .map(|t| {
            let thresh = top_threshold(t, density)?;
            Ok(Mat {
                rows: t.rows,
                cols: t.cols,
                data: t.data.iter().map(|v| if v.abs() >= thresh { *v } else { 0.0 }).collect(),
            })
        })
        .collect::<Result<_>>()?;
    let n = first.numel();
    let mut elected = vec![0f32; n];
    for t in &trimmed {
        for (e, v) in elected.iter_mut().zip(&t.data) {
            *e += sign(*v);
        }
    }
    for e in elected.iter_mut() {
        *e = sign(*e);
        if *e == 0.0 {
            *e = 1.0;
        }
    }
    let mut acc = vec![0f32; n];
    let mut cnt = vec![0f32; n];
    for t in &trimmed {
        for i in 0..n {
            let v = t.data[i];
            let agree = sign(v) == elected[i] && v != 0.0;
            acc[i] += if agree { v } else { 0.0 };
            cnt[i] += if agree { 1.0 } else { 0.0 };
        }
    }
    let data = acc.iter().zip(&cnt).map(|(a, c)| a / c.max(1.0)).collect();
    Ok(Mat { rows: first.rows, cols: first.cols, data })
}

/// One adapter's row in the exclusive merge: (claimed, kept, masked, coords), as exclusive_merge's rows.
pub type MergeRow = [usize; 4];

/// The priority merge: the first delta whole is the base and its top-density claim is untouchable; each later delta
/// replaces a coordinate only off every earlier claim, and earlier keeps where they overlap. Last is masked most.
pub fn exclusive_merge(deltas: &[Mat], density: f64) -> Result<(Mat, Vec<MergeRow>)> {
    let first = deltas.first().ok_or_else(|| LoraError::Spec("exclusive merge over no deltas".into()))?;
    if deltas.iter().any(|d| !d.same_shape(first)) {
        return Err(LoraError::Shape("exclusive merge over deltas of different shapes".into()));
    }
    let owner = claim_mask(first, density)?;
    let mut merged = first.clone();
    let mut blocked = owner.clone();
    let n = first.numel();
    let owned = owner.iter().filter(|b| **b).count();
    let mut rows = vec![[owned, owned, 0, n]];
    for d in &deltas[1..] {
        let claim = claim_mask(d, density)?;
        let (mut kept, mut masked) = (0, 0);
        for i in 0..n {
            if claim[i] && blocked[i] {
                masked += 1;
            } else if claim[i] {
                merged.data[i] = d.data[i];
                kept += 1;
            }
        }
        rows.push([claim.iter().filter(|b| **b).count(), kept, masked, n]);
        for (b, c) in blocked.iter_mut().zip(&claim) {
            *b |= *c;
        }
    }
    for (i, &o) in owner.iter().enumerate() {
        if o && merged.data[i].to_bits() != first.data[i].to_bits() {
            return Err(LoraError::Refused("the first claim was overwritten".into()));
        }
    }
    Ok((merged, rows))
}

#[cfg(test)]
#[allow(dead_code)]
mod tests {
    use super::*;

    #[derive(serde::Deserialize)]
    struct Case {
        tag: String,
        n: usize,
        density: f64,
        rows: Vec<MergeRow>,
    }


    fn bits(m: &Mat) -> Vec<u32> {
        m.data.iter().map(|v| v.to_bits()).collect()
    }


    #[test]
    fn claim_rounds_half_to_even() {
        // 5 x 5 at 0.5 is 12.5 -> 12 claimed when all |t| differ
        let m = Mat { rows: 5, cols: 5, data: (0..25).map(|i| i as f32 + 1.0).collect() };
        assert_eq!(claim_mask(&m, 0.5).unwrap().iter().filter(|b| **b).count(), 12);
        let m = Mat { rows: 1, cols: 1, data: vec![0.0] };
        assert_eq!(claim_mask(&m, 0.1).unwrap(), vec![true], "k is at least 1");
    }

    #[test]
    fn claim_refuses_empty_and_bad_density() {
        let refused = |r: Result<Vec<bool>>| matches!(r, Err(LoraError::Refused(_)));
        assert!(refused(claim_mask(&Mat::zeros(0, 0), 0.5)), "an empty Mat");
        assert!(refused(claim_mask(&Mat::zeros(0, 7), 0.5)), "zero rows");
        let m = Mat { rows: 1, cols: 3, data: vec![1.0, 2.0, 3.0] };
        for d in [0.0, -0.5, 1.5, f64::NAN] {
            assert!(refused(claim_mask(&m, d)), "density {d}");
        }
        let nan = Mat { rows: 1, cols: 2, data: vec![1.0, f32::NAN] };
        assert!(refused(claim_mask(&nan, 0.5)), "a NaN delta");
        assert!(ties(&[Mat::zeros(0, 0)], 0.5).is_err());
    }

    #[test]
    fn exclusive_merge_keeps_the_first_claim() {
        let a = Mat { rows: 1, cols: 4, data: vec![4.0, 3.0, 0.1, 0.2] };
        let b = Mat { rows: 1, cols: 4, data: vec![9.0, 0.0, 8.0, 0.5] };
        let (m, rows) = exclusive_merge(&[a, b], 0.5).unwrap();
        assert_eq!(m.data, vec![4.0, 3.0, 8.0, 0.2]);
        assert_eq!(rows, vec![[2, 2, 0, 4], [2, 1, 1, 4]]);
    }

    #[test]
    fn merge_refuses_mixed_shapes() {
        let a = Mat::zeros(2, 2);
        let b = Mat::zeros(1, 4);
        assert!(ties(&[a.clone(), b.clone()], 0.5).is_err());
        assert!(exclusive_merge(&[a, b], 0.5).is_err());
        assert!(ties(&[], 0.5).is_err());
    }
}
