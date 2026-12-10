//! Composable Nano legs plugged into `runner::run_sit`.
//!
//! Each leg is a pure declarative recipe (param specs, forward+loss on the tape, validation read, finalize buffers) —
//! zero duplicated sit loops, zero duplicated AdamW/mask code.

pub mod noul;
pub mod score_pairm;
pub mod score_trim;
pub mod urgency;
pub mod which_tool;

use std::collections::BTreeMap;

use anyhow::{bail, Context, Result};

use super::stepper::ProtectSpace;
use super::tensors::{self, T64};

/// Read a 2D `[rows, cols]` f32 matrix from safetensors `t` by `name`.
pub fn read_mat_f32(t: &BTreeMap<String, T64>, name: &str) -> Result<(Vec<Vec<f32>>, usize)> {
    let v = tensors::get(t, name)?;
    if v.shape.len() != 2 {
        bail!("{name}: expected 2D tensor, got {:?}", v.shape);
    }
    let c = v.shape[1];
    let f = v.f32();
    Ok((f.chunks_exact(c).map(|ch| ch.to_vec()).collect(), c))
}

/// Read a 1D f32 vector from safetensors `t` by `name`.
pub fn read_vec_f32(t: &BTreeMap<String, T64>, name: &str) -> Result<Vec<f32>> {
    let v = tensors::get(t, name)?;
    if v.shape.len() != 1 {
        bail!("{name}: expected 1D tensor, got {:?}", v.shape);
    }
    Ok(v.f32())
}

/// Read a named tensor from safetensors `t`, asserting its exact `want` shape, returning f32 values.
pub fn read_shaped_f32(t: &BTreeMap<String, T64>, name: &str, want: &[usize]) -> Result<Vec<f32>> {
    let v = tensors::get(t, name)?;
    if v.shape != want {
        bail!("{name}: shape {:?} != expected {want:?}", v.shape);
    }
    Ok(v.f32())
}

/// Validate float-encoded integer class labels are finite, integer-valued, and in `0..n_classes`.
pub fn parse_class_labels(vals: &[f32], n_classes: usize, name: &str) -> Result<Vec<usize>> {
    let mut out = Vec::with_capacity(vals.len());
    for (i, &v) in vals.iter().enumerate() {
        if !v.is_finite() || v < 0.0 || (v - v.round()).abs() > 1e-4 {
            bail!("{name}[{i}]={v} is not a non-negative integer class label");
        }
        let c = v.round() as usize;
        if c >= n_classes {
            bail!("{name}[{i}]={c} out of range 0..{n_classes}");
        }
        out.push(c);
    }
    Ok(out)
}

/// Optional orthogonal span projection matrices `protect.<alias>.Q` (`[d, k]`) from safetensors.
/// `layers` maps `(aliases, w_idx, b_idx, out_dim, in_dim)` — first matching alias wins.
pub fn read_protect_spaces(
    t: &BTreeMap<String, T64>,
    inits: &[Vec<f32>],
    layers: &[(&[&str], usize, Option<usize>, usize, usize)],
) -> Result<Vec<ProtectSpace>> {
    let mut out = Vec::new();
    for &(aliases, wi, bi, out_d, in_d) in layers {
        let found = aliases.iter().find_map(|key| {
            let qname = format!("protect.{key}.Q");
            t.get(&qname).map(|qv| (qname, qv))
        });
        let Some((qname, qv)) = found else { continue };
        if qv.shape.len() != 2 {
            bail!("{qname}: expected [d, k], got {:?}", qv.shape);
        }
        let (d, k) = (qv.shape[0], qv.shape[1]);
        let want_d = in_d + usize::from(bi.is_some());
        if d != want_d {
            bail!("{qname}: d={d} != expected {want_d} (in_dim={in_d}, bias={})", bi.is_some());
        }
        let b0 = bi.map(|i| inits[i].clone());
        out.push(ProtectSpace::new(wi, bi, out_d, in_d, k, qv.f32(), inits[wi].clone(), b0)
            .with_context(|| format!("build ProtectSpace for {qname}"))?);
    }
    Ok(out)
}
